"""Comprehensive tests for Open Amity v0.4.0 Step 08:
Three-Beat Sleep Consolidation (Adding Beat 3: Empirically Calibrated Remote-Bridge Recombination).

Covers all Section 6 acceptance criteria + Section 7.1 (2026-12-02) refinements:
1. Pre-Beat-3 ordering, distant cross-session novelty filter, zero re-embedding,
   fading-drawer `+0.10` boost, Step 7 open high-weight `contradicts` extraction,
   and non-PII empirical novelty-score distribution logging in `telemetry.db`.
2. Tier 0 `ConsolidationBeat` discovery (`beat_1_factual`, `beat_2_empathy_cone`,
   `beat_3_remote_recombination`) + Autonomous Sleep Cycle sync & full-sleep scoping
   (at most once per full/circadian sleep; skips rapid mid-day fatigue resets &
   emergency 100%-fatigue recovery resets when `beat3_on_emergency=False`).
3. Silent `sleep_exempt=True` enforcement, frozen fatigue, frozen `session_cache.json`,
   and zero `Speaker_*` invocation during Beat 3.
4. `low-token-mode`, Step 5 household budget `conserve`/`cap_reached`, and emergency skip.
5. Partial-failure & fail-closed semantics:
   - Beat 1/2 error -> fail-closed rollback (cache + fatigue preserved, STM compaction skipped).
   - Pre-Beat-3 graph pass error -> Beat 3 skipped, Beat 1/2 intact, clean wake.
   - Beat 3 error/timeout or Tier 2 Beat 3 exception -> Beat 1/2 intact, clean wake with
     1-line `[Sleep Beat 3 skipped due to error/timeout]` trace.
6. Fixed STM compaction order (`compact_short_term_for_sleep(max_active=5)` before Beat 3),
   protected `waking_intuition` STM slot survival even with 5 operational STM items,
   and explicit anti-performance null-pass with zero writes.
7. Custom Tier 2 `ConsolidationBeat` isolation, `sleep_exempt` confinement, and cross-agent sovereignty.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
import threading
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from config import paths
from core.cerebrum import Cerebrum
from core.cognitive_organ import CognitiveOrganHost, ConsolidationBeat
from core.engram_manager import EngramManager
from core.events import Signal
from core.mempalace_manager import MemPalaceManager
from core.morphological_layer import DecayDeltaSummary, MorphologicalMemoryLayer
from core.orchestrator import AmityOrchestrator
from core.pulse_engine import PulseEngine
from core.session_cache import load_session_cache, save_session_cache
from core.settings_manager import SettingsManager
from core.sleep_coordinator import (
    RecombinationPayload,
    SleepContext,
    SleepCycleCoordinator,
    classify_full_sleep,
    format_beat3_wake_trace,
    score_bridge_novelty,
)
from core.telemetry_store import TelemetryStore


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    data_dir = str(tmp_path / "data")
    cache_dir = str(tmp_path / "cache")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    monkeypatch.setenv("XDG_DATA_HOME", data_dir)
    monkeypatch.setenv("XDG_CACHE_HOME", cache_dir)
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: data_dir)
    if hasattr(paths, "get_app_cache_dir"):
        monkeypatch.setattr(paths, "get_app_cache_dir", lambda: cache_dir)
    SettingsManager._instances.clear()
    yield {"data_dir": data_dir, "cache_dir": cache_dir, "tmp_path": tmp_path}
    SettingsManager._instances.clear()


class _FakeStoredCollection:
    """In-memory Chroma-like collection storing precomputed embeddings (forbids any re-embedding)."""

    def __init__(self, rows):
        self._rows = list(rows)
        self.embed_calls = 0
        self.get_calls = 0

    def count(self):
        return len(self._rows)

    def get(self, include=None, limit=None, offset=0, ids=None):
        self.get_calls += 1
        items = self._rows
        if ids is not None:
            id_set = set(ids)
            items = [r for r in items if r["id"] in id_set]
        else:
            start = int(offset or 0)
            end = start + int(limit) if limit is not None else len(items)
            items = items[start:end]
        return {
            "ids": [r["id"] for r in items],
            "embeddings": [r["embedding"] for r in items],
            "metadatas": [r["metadata"] for r in items],
            "documents": [r["document"] for r in items],
        }

    def query(self, *args, **kwargs):
        self.embed_calls += 1
        raise AssertionError("Pre-Beat-3 must NOT call query() or re-embed drawers!")


def _write_tier2_beat_engram(
    engrams_root: str,
    engram_id: str,
    *,
    code: str,
    entrypoint: str,
    required_capabilities=None,
):
    eng_dir = os.path.join(engrams_root, engram_id)
    os.makedirs(os.path.join(eng_dir, "engram"), exist_ok=True)
    with open(os.path.join(eng_dir, "engram", "__init__.py"), "w", encoding="utf-8") as fh:
        fh.write("")
    with open(os.path.join(eng_dir, "engram", "organ.py"), "w", encoding="utf-8") as fh:
        fh.write(textwrap.dedent(code).lstrip())
    manifest = {
        "manifest_version": 1,
        "engram_id": engram_id,
        "version": "1.0.0",
        "min_core_version": "0.4.0",
        "trust_tier": "agent_private",
        "system_protected": False,
        "author_uid": "test_agent",
        "ed25519_signature": "",
        "display_name": engram_id,
        "description": f"Tier 2 beat {engram_id}",
        "required_capabilities": list(required_capabilities or ["memory_read", "memory_write"]),
        "vendored_wheels": [],
        "settings_schema": {},
        "pillars": {
            "cognitive_workers": [],
            "tools": [],
            "voice_workers": [],
            "media_workers": [],
            "gui": [],
            "agents": [],
            "cognitive_organs": [entrypoint],
        },
    }
    with open(os.path.join(eng_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return eng_dir


def _build_real_mempalace(agent_id: str, palace_dir: str, fake_col=None) -> MemPalaceManager:
    os.makedirs(palace_dir, exist_ok=True)
    mp = MemPalaceManager.__new__(MemPalaceManager)
    mp.agent_id = agent_id
    mp.palace_path = palace_dir
    mp._cache_lock = threading.RLock()
    mp._corpus_revision = 0
    mp._short_term_cache = None
    mp._mirrors_cache = None
    mp._morpho_enabled = True
    mp._morpho_settings = {}
    mp._turn_touched = set()
    mp.morpho_layer = MorphologicalMemoryLayer(palace_dir)
    mp.morpho_layer.migrate_v3(dry_run=False, pre_snapshot=False)
    mp._fake_col = fake_col
    mp._get_collection = lambda create=False: mp._fake_col
    mp.fts_index = None
    mp.initialize_short_term_memory()
    return mp


def _build_orchestrator(
    agent_id: str,
    agent_dir: str,
    *,
    mempalace_manager=None,
    settings_overrides=None,
    mount_organs: bool = True,
    engram_manager: EngramManager | None = None,
):
    os.makedirs(agent_dir, exist_ok=True)
    sm = SettingsManager(agent_id=agent_id)
    if settings_overrides:
        for k, v in settings_overrides.items():
            sm.set(k, v)
        sm.save()

    em = engram_manager or EngramManager(auto_reap=False)
    ts = TelemetryStore(agent_id=agent_id)

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.agent_dir = agent_dir
    orch.settings_manager = sm
    orch.engram_manager = em
    orch.telemetry_store = ts
    orch.is_paused = False
    orch._pausing_in_progress = False
    orch._shutdown_flag = False
    orch.is_busy = False
    orch.is_thinking = False
    orch._is_sleep_cycle = False
    orch._sleep_cycle_error = False
    orch._sleep_phase = None
    orch._active_sleep_context = None
    orch._sleep_beat3_writes = 0
    orch._sleep_coordinator = None
    orch._active_sleep_beat_ids = []
    orch._hard_fatigue_limit_hit = False
    orch._last_notified_fatigue_threshold = 0
    orch._last_sleep_attempt_ts = 0.0
    orch.session_fatigue_tokens = 0
    orch.current_task_weight = 0
    orch.session_started_at = time.time() - (8 * 3600)
    orch.session_episodes = 5
    orch._sleep_latch = None
    orch._milestone_eased = False
    orch._draft_has_text = False
    orch._draft_last_edited_at = 0.0
    orch._overnight_sleep_pending = False
    orch._overnight_sleep_reason = ""
    orch._boot_grace_until = 0.0
    orch._restored_session_messages = None
    orch._in_flight_prompt = None
    orch._is_executing_tools = False
    orch._speaker_invoked_in_cycle = False
    orch._user_turn_nudged = False
    orch._fake_tool_turn_nudged = False
    orch.current_loop_count = 0
    orch.duplicate_command_count = 0
    orch.last_executed_command = None
    orch.last_action_result = None
    orch.accumulated_thoughts = ""
    orch.system_prompt = "Static prefix\n[OPENAMITY_MEMORY_BEGIN]\nDynamic\n[OPENAMITY_MEMORY_END]"
    orch.speech_queue = []
    orch.event_queue = []
    orch.recent_history = []
    orch.active_subagents = {}
    orch.tts_worker = None
    orch.audio_service = None
    orch._pending_interjections = []
    orch._interjection_lock = threading.Lock()
    orch.budget_lock = threading.Lock()
    orch._thought_card_lock = threading.RLock()
    orch._active_thought_card_id = None
    orch._active_thought_entries = []
    orch._fallback_thought_card_seq = -1
    orch._burn_velocity_ewma = 0.0
    orch._last_relational_turn_utc = None
    orch._solitary_pulse_streak = 0
    orch._instrument_errors = {}
    orch.active_substrate = None

    orch.on_somatic_state_changed = Signal()
    orch.on_tool_started = MagicMock()
    orch.on_tool_finished = MagicMock()
    orch.on_message_appended = MagicMock()
    orch.on_pause_pending = MagicMock()
    orch.on_paused_state_changed = MagicMock()
    orch.set_busy_state = MagicMock()
    orch.speak = MagicMock()
    orch.build_system_prompt = MagicMock()

    appended = []
    orch.append_to_conversation = lambda s, t, message_type="": appended.append((s, t)) or {"id": None}
    orch._appended_messages = appended

    orch.mempalace_manager = mempalace_manager or _build_real_mempalace(
        agent_id, os.path.join(agent_dir, "mempalace")
    )

    orch.gemini_worker = MagicMock()
    orch.gemini_worker.running = True
    orch.gemini_worker.available = True
    orch.gemini_worker.is_processing = False
    orch.gemini_worker.get_session_history.return_value = [
        {"role": "user", "content": "Working on a project"},
        {"role": "assistant", "content": "Noted."},
    ]

    orch.cerebrum = MagicMock()
    orch.cerebrum.tools = {}
    orch.cerebrum.get_all_tool_declarations.return_value = []
    orch.cerebrum.is_tool_call_sleep_exempt.side_effect = lambda fn: (
        fn.startswith("MemPalace_")
        or fn.startswith("Trajectory_")
        or fn.startswith("Pulse_")
        or fn in ("System_contemplate", "System_read_manual")
    )

    pe = PulseEngine.__new__(PulseEngine)
    pe.orchestrator = orch
    pe.agent_id = agent_id
    pe.db_path = os.path.join(agent_dir, "pulses.db")
    pe.settings_manager = sm
    pe.last_interaction_time = time.time()
    pe._prev_wall_time = time.time()
    pe._prev_mono_time = time.monotonic()
    pe.trigger_pulse = MagicMock()
    pe.fire_pulse = MagicMock(side_effect=lambda title, ctx_txt, ptype: orch.process_pulse(ctx_txt, purpose="Memory consolidation cycle"))
    orch.pulse_engine = pe

    orch.organ_host = CognitiveOrganHost(
        agent_id=agent_id,
        engram_manager=em,
        settings_manager=sm,
        orchestrator=orch,
        telemetry_store=ts,
    )
    if mount_organs:
        orch.organ_host.mount_all()

    return orch


# ---------------------------------------------------------------------------
# 1. Pre-Beat-3 Ordering, Distant Cross-Session Novelty Filter, Zero Re-Embedding,
#    Fading-Drawer +0.10 Boost, Step 7 Contradictions & Telemetry Logging
# ---------------------------------------------------------------------------
def test_pre_beat3_novelty_filter_fading_boost_zero_reembedding_and_telemetry(isolated_env):
    agent_id = "step08_pre_beat3"
    agent_dir = paths.get_base_dir_for(agent_id)
    palace_dir = os.path.join(agent_dir, "mempalace")

    # Orthogonal unit-ish embedding families so cosine similarities are exact & deterministic
    vec_distant = [1.0, 0.0, 0.0, 0.0]
    vec_distant_b = [0.92, 0.3919, 0.0, 0.0]  # cos_sim ~ 0.92

    vec_same_sess = [0.0, 1.0, 0.0, 0.0]
    vec_same_sess_b = [0.0, 0.99, 0.141, 0.0]  # cos_sim ~ 0.99, SAME source_file -> excluded!

    vec_hebb = [0.0, 0.0, 1.0, 0.0]
    vec_hebb_b = [0.0, 0.0, 0.95, 0.3122]  # cos_sim ~ 0.95, HAS direct Hebbian edge -> penalized 0.35x!

    # Fading rescue pair: cos_sim ~ 0.70, 14 days apart, SAME wing, no Hebbian edge
    # Base novelty = 0.70 * 1.0 * 1.0 = 0.70 (< 0.75); with +0.10 fading boost = 0.80 (>= 0.75)!
    vec_fade_a = [0.0, 0.0, 0.0, 1.0, 0.0]
    vec_fade_b = [0.0, 0.0, 0.0, 0.70, 0.71414284]
    # Pad first 6 vectors to 5D so all embeddings share dimension
    vec_distant += [0.0]
    vec_distant_b += [0.0]
    vec_same_sess += [0.0]
    vec_same_sess_b += [0.0]
    vec_hebb += [0.0]
    vec_hebb_b += [0.0]

    rows = [
        {
            "id": "drawer_old_a",
            "embedding": vec_distant,
            "metadata": {
                "wing": "sanctuary",
                "room": "people",
                "source_file": "session_2026_10_10.md",
                "filed_at": "2026-10-10T10:00:00+00:00",
            },
            "document": "Andrew mentioned appreciating unhurried evening reflections.",
        },
        {
            "id": "drawer_new_b",
            "embedding": vec_distant_b,
            "metadata": {
                "wing": "default",
                "room": "research",
                "source_file": "session_2026_11_26.md",
                "filed_at": "2026-11-26T10:00:00+00:00",
            },
            "document": "Long-horizon creative breakthroughs happen outside rushed task loops.",
        },
        {
            "id": "drawer_same_1",
            "embedding": vec_same_sess,
            "metadata": {
                "wing": "default",
                "room": "general",
                "source_file": "session_2026_11_26.md",
                "filed_at": "2026-11-26T09:00:00+00:00",
            },
            "document": "Same-session note one about groceries.",
        },
        {
            "id": "drawer_same_2",
            "embedding": vec_same_sess_b,
            "metadata": {
                "wing": "default",
                "room": "general",
                "source_file": "session_2026_11_26.md",
                "filed_at": "2026-11-26T09:05:00+00:00",
            },
            "document": "Same-session note two about groceries.",
        },
        {
            "id": "drawer_hebb_a",
            "embedding": vec_hebb,
            "metadata": {
                "wing": "default",
                "room": "general",
                "source_file": "session_2026_10_01.md",
                "filed_at": "2026-10-01T10:00:00+00:00",
            },
            "document": "Frequently co-activated memory A.",
        },
        {
            "id": "drawer_hebb_b",
            "embedding": vec_hebb_b,
            "metadata": {
                "wing": "default",
                "room": "general",
                "source_file": "session_2026_11_20.md",
                "filed_at": "2026-11-20T10:00:00+00:00",
            },
            "document": "Frequently co-activated memory B.",
        },
        {
            "id": "drawer_fade_a",
            "embedding": vec_fade_a,
            "metadata": {
                "wing": "default",
                "room": "notes",
                "source_file": "session_2026_11_01.md",
                "filed_at": "2026-11-01T10:00:00+00:00",
            },
            "document": "Fading architectural note about modular boundaries.",
        },
        {
            "id": "drawer_fade_b",
            "embedding": vec_fade_b,
            "metadata": {
                "wing": "default",
                "room": "notes",
                "source_file": "session_2026_11_20.md",
                "filed_at": "2026-11-20T10:00:00+00:00",
            },
            "document": "Recent reflection on sovereign cognitive isolation.",
        },
    ]
    fake_col = _FakeStoredCollection(rows)
    mp = _build_real_mempalace(agent_id, palace_dir, fake_col=fake_col)

    # Seed pre-existing direct Hebbian edge between drawer_hebb_a and drawer_hebb_b
    mp.morpho_layer.register_drawer("drawer_hebb_a", wing="default", room="general")
    mp.morpho_layer.register_drawer("drawer_hebb_b", wing="default", room="general")
    mp.morpho_layer.record_coactivation(["drawer_hebb_a", "drawer_hebb_b"], eta=2.0)

    # Seed Step 7 open high-weight contradiction (>= 0.70) AND a low-weight/resolved one
    mp.morpho_layer.register_drawer("drawer_old_a", wing="sanctuary", room="people")
    mp.morpho_layer.register_drawer("drawer_new_b", wing="default", room="research")
    mp.morpho_layer.register_drawer("drawer_same_1", wing="default", room="general")
    mp.morpho_layer.register_drawer("drawer_same_2", wing="default", room="general")
    mp.morpho_layer.link_dialectic(
        "drawer_old_a", "drawer_new_b", relation="contradicts", weight=0.85,
        rationale="Pacing tension between rapid delivery and unhurried reflection"
    )
    mp.morpho_layer.link_dialectic(
        "drawer_same_1", "drawer_same_2", relation="contradicts", weight=0.40,
        rationale="Minor low-weight tension"
    )

    # Mock step_temporal_decay to report drawer_fade_a as a fading drawer
    mp.step_temporal_decay = lambda elapsed_minutes=None: DecayDeltaSummary(
        elapsed_minutes=840.0,
        weakened_edges=2,
        pruned_edges=3,
        total_weight_lost=0.45,
        top_faded_drawers=[("drawer_fade_a", "default", "notes")],
    )

    sm = SettingsManager(agent_id=agent_id)
    ts = TelemetryStore(agent_id=agent_id)
    coord = SleepCycleCoordinator(
        agent_id=agent_id,
        settings_manager=sm,
        mempalace_manager=mp,
        telemetry_store=ts,
        agent_dir=agent_dir,
    )
    ctx = coord.create_context(trigger_source="autonomic_overnight", fatigue_ratio=0.65)
    payload = coord.run_pre_beat3_graph_pass(ctx)

    # Zero re-embedding calls (stored ChromaDB embeddings only)
    assert fake_col.embed_calls == 0
    assert fake_col.get_calls >= 1

    # Verify extracted novel bridges: ONLY distant pair AND fading-rescued pair!
    pairs = {(b["drawer_a"], b["drawer_b"]) for b in payload.novel_bridges}
    assert ("drawer_new_b", "drawer_old_a") in pairs
    assert ("drawer_fade_a", "drawer_fade_b") in pairs
    # Same-session pair strictly excluded
    assert ("drawer_same_1", "drawer_same_2") not in pairs
    # Pre-existing Hebbian pair penalized to ~0.33 < 0.75 -> excluded
    assert ("drawer_hebb_a", "drawer_hebb_b") not in pairs

    # Verify fading boost applied accurately (+0.10)
    fade_bridge = next(b for b in payload.novel_bridges if b["drawer_a"] == "drawer_fade_a")
    assert fade_bridge["connected_to_fading_drawer"] is True
    assert fade_bridge["novelty_score"] == pytest.approx(0.80, abs=0.01)

    # Verify Step 7 high-weight contradiction pulled (and low-weight excluded)
    assert len(payload.dialectical_tensions) == 1
    assert payload.dialectical_tensions[0]["weight"] == pytest.approx(0.85, abs=0.01)
    assert "14.0h elapsed" in payload.decay_headline

    # Verify empirical novelty distribution logged to telemetry.db with ZERO PII
    nov_summary = ts.get_bridge_novelty_summary()
    assert nov_summary["total_passes"] == 1
    assert nov_summary["total_candidates"] == 3  # distant, hebbian, fading (same-session excluded)
    assert nov_summary["total_above_threshold"] == 2
    assert nov_summary["latest"]["threshold_used"] == pytest.approx(0.75)
    with open(ts.db_path, "rb") as fh:
        raw_db = fh.read()
    assert b"Andrew" not in raw_db
    assert b"drawer_old_a" not in raw_db
    assert b"groceries" not in raw_db


def test_novelty_formula_exact_values():
    # Direct formula verification
    assert score_bridge_novelty(
        cosine_sim=0.85, had_direct_hebbian_edge=False, age_gap_days=14.0,
        wing_a="default", wing_b="default", connected_to_fading_drawer=False
    ) == pytest.approx(0.85, abs=1e-4)

    # Direct Hebbian edge penalizes by 0.35
    assert score_bridge_novelty(
        cosine_sim=0.85, had_direct_hebbian_edge=True, age_gap_days=14.0,
        wing_a="default", wing_b="default", connected_to_fading_drawer=False
    ) == pytest.approx(0.85 * 0.35, abs=1e-4)

    # Distinct wings add +0.30 to distance factor (clamped to 1.0)
    assert score_bridge_novelty(
        cosine_sim=0.80, had_direct_hebbian_edge=False, age_gap_days=7.0,
        wing_a="sanctuary", wing_b="default", connected_to_fading_drawer=False
    ) == pytest.approx(0.80 * (0.5 + 0.3), abs=1e-4)

    # Fading drawer boost adds +0.10 (clamped to 1.0)
    assert score_bridge_novelty(
        cosine_sim=0.70, had_direct_hebbian_edge=False, age_gap_days=14.0,
        wing_a="default", wing_b="default", connected_to_fading_drawer=True
    ) == pytest.approx(0.80, abs=1e-4)


# ---------------------------------------------------------------------------
# 2. Tier 0 Discovery, Full-Sleep Scoping & Once-Per-Full-Sleep Gate
# ---------------------------------------------------------------------------
def test_tier0_sleep_beats_discovery_and_full_sleep_scoping(isolated_env):
    em = EngramManager(auto_reap=False)
    sm = SettingsManager(agent_id="scope_agent")
    host = CognitiveOrganHost(agent_id="scope_agent", engram_manager=em, settings_manager=sm)
    host.mount_all()

    beats = host.get_consolidation_beats()
    beat_ids = [b.organ_id for b in beats]
    assert beat_ids[:3] == ["beat_1_factual", "beat_2_empathy_cone", "beat_3_remote_recombination"]
    assert beats[0].resolved.manifest["system_protected"] is False
    assert beats[1].resolved.manifest["system_protected"] is False
    assert beats[2].resolved.manifest["system_protected"] is False
    assert beats[2].organ.low_token_behavior == "skip"

    # Full-sleep classification checks (Refinement 7.1 #5)
    assert classify_full_sleep(trigger_source="autonomic_overnight") == (False, True)
    assert classify_full_sleep(trigger_source="agent_deferred") == (False, True)
    assert classify_full_sleep(trigger_source="agent_explicit") == (False, True)
    assert classify_full_sleep(trigger_source="manual_gui") == (False, True)
    assert classify_full_sleep(
        trigger_source="autonomic_pressure", in_quiet_hours=True, fatigue_ratio=0.80, wake_hours=2.0
    ) == (False, True)
    # Rapid mid-day fatigue reset outside quiet hours -> NOT full sleep!
    assert classify_full_sleep(
        trigger_source="autonomic_pressure", in_quiet_hours=False, fatigue_ratio=0.80, wake_hours=2.5
    ) == (False, False)
    # Emergency 100%-fatigue reset -> emergency, not full sleep
    assert classify_full_sleep(trigger_source="hard_limit", fatigue_ratio=1.0) == (True, False)
    # Pre-pause sleep -> not full sleep
    assert classify_full_sleep(trigger_source="pause", fatigue_ratio=0.4) == (False, False)

    # Beat 3 should_run enforces full-sleep & at-most-once scoping
    b3 = beats[2].organ
    rich_payload = RecombinationPayload(
        novel_bridges=[{"drawer_a": "a", "drawer_b": "b", "novelty_score": 0.90, "cosine_sim": 0.90}]
    )
    coord = SleepCycleCoordinator(agent_id="scope_agent", organ_host=host, settings_manager=sm)

    # Circadian sleep -> RUNS
    ctx_full = coord.create_context(trigger_source="autonomic_overnight", fatigue_ratio=0.6)
    ctx_full.recombination_payload = rich_payload
    assert b3.should_run(ctx_full) is True

    # Already ran once this sleep -> SKIPS
    ctx_full.beat3_already_ran_this_sleep = True
    assert b3.should_run(ctx_full) is False

    # Rapid mid-day fatigue reset -> SKIPS
    ctx_midday = coord.create_context(
        trigger_source="autonomic_pressure", in_quiet_hours=False, fatigue_ratio=0.82, wake_hours=2.0
    )
    ctx_midday.recombination_payload = rich_payload
    assert b3.should_run(ctx_midday) is False

    # Emergency 100%-fatigue with beat3_on_emergency=False -> SKIPS
    ctx_emerg = coord.create_context(trigger_source="hard_limit", fatigue_ratio=1.0)
    ctx_emerg.recombination_payload = rich_payload
    assert b3.should_run(ctx_emerg) is False

    # Emergency 100%-fatigue with beat3_on_emergency=True -> RUNS
    ctx_emerg.sleep_settings["beat3_on_emergency"] = True
    assert b3.should_run(ctx_emerg) is True

    # Master disable flag core.sleep.beat3_enabled=False -> SKIPS
    ctx_disabled = coord.create_context(trigger_source="autonomic_overnight", fatigue_ratio=0.5)
    ctx_disabled.sleep_settings["beat3_enabled"] = False
    ctx_disabled.recombination_payload = rich_payload
    assert b3.should_run(ctx_disabled) is False


# ---------------------------------------------------------------------------
# 3. Silent sleep_exempt Enforcement, Frozen Fatigue & Synthesized Wake Trace
# ---------------------------------------------------------------------------
def test_beat3_silent_sleep_exempt_enforcement_and_frozen_fatigue(isolated_env):
    agent_id = "step08_silent"
    agent_dir = paths.get_base_dir_for(agent_id)
    palace_dir = os.path.join(agent_dir, "mempalace")

    fake_col = _FakeStoredCollection([
        {
            "id": "d_alpha",
            "embedding": [1.0, 0.0, 0.0],
            "metadata": {"wing": "sanctuary", "room": "people", "source_file": "s1.md", "filed_at": "2026-10-01T10:00:00Z"},
            "document": "Early reflection on patience.",
        },
        {
            "id": "d_beta",
            "embedding": [0.95, 0.3122, 0.0],
            "metadata": {"wing": "default", "room": "research", "source_file": "s2.md", "filed_at": "2026-11-25T10:00:00Z"},
            "document": "Recent note on iterative synthesis.",
        },
    ])
    mp = _build_real_mempalace(agent_id, palace_dir, fake_col=fake_col)
    orch = _build_orchestrator(agent_id, agent_dir, mempalace_manager=mp)

    # Seed pre-sleep fatigue and session_cache.json
    orch.session_fatigue_tokens = 120000
    orch.save_session_state()
    cache_before = load_session_cache(agent_id)
    assert cache_before is not None

    # 1. Trigger sleep cycle -> enters Phase 1 (Beat 1 & 2)
    assert orch.trigger_sleep_cycle(reason="Evening rest", trigger_source="autonomic_overnight") is True
    assert orch._is_sleep_cycle is True
    assert orch._sleep_phase == "core_beats"
    assert orch.gemini_worker.send_prompt.call_count == 1

    # 2. Phase 1 completes -> STM compacts -> Pre-Beat-3 runs -> Beat 3 dispatches!
    orch.is_thinking = False
    orch.check_cycle_completion()
    assert orch._is_sleep_cycle is True
    assert orch._sleep_phase == "beat3"
    assert orch.gemini_worker.send_prompt.call_count == 2
    beat3_prompt = orch.gemini_worker.send_prompt.call_args[0][0]
    assert "If none is genuinely illuminating, pass silently without writing anything." in beat3_prompt
    assert "d_alpha" in beat3_prompt and "d_beta" in beat3_prompt

    # 3. During Beat 3: fatigue is frozen & session_cache.json is frozen
    orch.add_fatigue(50000)
    assert orch.session_fatigue_tokens == 120000
    orch.gemini_worker.get_session_history.return_value = [{"role": "user", "content": "SHOULD NOT BE SAVED"}]
    orch.save_session_state()
    assert load_session_cache(agent_id)["messages"] == cache_before["messages"]

    # 4. During Beat 3: Speaker_* and Terminal_* are HARD-BLOCKED by Cerebrum sleep_exempt check
    class _Call:
        def __init__(self, name, args):
            self.name = name
            self.args = args

    orch.cerebrum.execute_tool_call.reset_mock()
    orch.cerebrum.execute_tool_call.return_value = "Success"
    orch._async_tool_execution(
        [
            _Call("Speaker_speak_aloud", {"text": "Waking you up!"}),
            _Call("Terminal_run", {"command": "echo hi"}),
            _Call("MemPalace_add_memory", {"wing": "sanctuary", "room": "synthesis", "content": "Real insight"}),
        ],
        current_weight=120000,
    )
    # Only MemPalace_add_memory executed; Speaker & Terminal blocked!
    assert orch.cerebrum.execute_tool_call.call_count == 1
    assert orch.cerebrum.execute_tool_call.call_args[0][0] == "MemPalace_add_memory"
    sent_resps = orch.gemini_worker.send_function_responses.call_args[0][0]
    assert "disabled during Sleep Cycle" in sent_resps[0][1]["result"]
    assert "disabled during Sleep Cycle" in sent_resps[1][1]["result"]
    assert orch._sleep_beat3_writes == 1

    # 5. Beat 3 finishes cleanly -> resets fatigue, clears cache, emits 1-line trace, Speaker silent!
    orch.is_thinking = False
    orch.check_cycle_completion()
    assert orch._is_sleep_cycle is False
    assert orch._sleep_phase is None
    assert orch.session_fatigue_tokens == 0
    assert load_session_cache(agent_id) is None
    assert not orch.speak.called
    assert "[Sleep Beat 3: synthesized 1 bridge]" in orch.last_action_result
    assert any("[Sleep Beat 3: synthesized 1 bridge]" in msg for _, msg in orch._appended_messages)


# ---------------------------------------------------------------------------
# 4. low-token-mode, Household Budget conserve/cap_reached & Emergency Skip
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "scenario,settings_ov,trigger_src,fatigue_tok",
    [
        ("low_token", {"core.low-token-mode": True}, "autonomic_overnight", 80000),
        ("budget_conserve", {"core.budget.posture": "conserve"}, "autonomic_overnight", 80000),
        ("budget_cap", {"core.budget.posture": "cap_reached"}, "autonomic_overnight", 80000),
        ("emergency_100pct", {"core.sleep.beat3_on_emergency": False}, "hard_limit", 400000),
    ],
)
def test_beat3_skips_cleanly_on_low_token_budget_and_emergency(
    isolated_env, scenario, settings_ov, trigger_src, fatigue_tok
):
    agent_id = f"step08_skip_{scenario}"
    agent_dir = paths.get_base_dir_for(agent_id)
    palace_dir = os.path.join(agent_dir, "mempalace")

    fake_col = _FakeStoredCollection([
        {
            "id": "sk_a",
            "embedding": [1.0, 0.0, 0.0],
            "metadata": {"wing": "sanctuary", "room": "people", "source_file": "s1.md", "filed_at": "2026-10-01T10:00:00Z"},
            "document": "Memory A",
        },
        {
            "id": "sk_b",
            "embedding": [0.96, 0.28, 0.0],
            "metadata": {"wing": "default", "room": "research", "source_file": "s2.md", "filed_at": "2026-11-25T10:00:00Z"},
            "document": "Memory B",
        },
    ])
    mp = _build_real_mempalace(agent_id, palace_dir, fake_col=fake_col)
    orch = _build_orchestrator(agent_id, agent_dir, mempalace_manager=mp, settings_overrides=settings_overrides_or(settings_ov))
    orch.session_fatigue_tokens = fatigue_tok
    if trigger_src == "hard_limit":
        orch._hard_fatigue_limit_hit = True

    assert orch.trigger_sleep_cycle(reason=f"Test {scenario}", trigger_source=trigger_src) is True
    assert orch.gemini_worker.send_prompt.call_count == 1  # Phase 1 only

    # Phase 1 finishes -> Pre-Beat-3 graph pass STILL updates semantic bridges, Beat 3 skipped (0 extra LLM turns!)
    orch.is_thinking = False
    orch.check_cycle_completion()

    assert orch._is_sleep_cycle is False
    assert orch.gemini_worker.send_prompt.call_count == 1  # Zero extra LLM turns for Beat 3!
    assert orch.session_fatigue_tokens == 0
    assert "[Sleep Beat 3: skipped]" in orch.last_action_result

    # Confirm 0-token Pre-Beat-3 graph pass STILL ran and created semantic_bridge edges!
    with mp.morpho_layer._get_conn() as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM morpho_edges WHERE edge_type = 'semantic_bridge'").fetchone()[0]
    assert cnt >= 2


def settings_overrides_or(d):
    return dict(d or {})


# ---------------------------------------------------------------------------
# 5. Fail-Closed Beat 1/2 Rollback vs Clean-Wake Beat 3 Error/Timeout
# ---------------------------------------------------------------------------
def test_beat12_fail_closed_vs_beat3_clean_wake_recovery(isolated_env):
    # --- Case A: Beat 1/2 API Error -> Fail-Closed Rollback ---
    agent_a = "step08_err_b12"
    dir_a = paths.get_base_dir_for(agent_a)
    mp_a = _build_real_mempalace(agent_a, os.path.join(dir_a, "mempalace"))
    initial_stm_count = len(mp_a._load_short_term_memories())
    for i in range(7):
        mp_a.add_short_term_memory(f"Operational STM item #{i}")
    orch_a = _build_orchestrator(agent_a, dir_a, mempalace_manager=mp_a)
    orch_a.session_fatigue_tokens = 200000
    orch_a.save_session_state()

    orch_a.trigger_sleep_cycle(reason="Night sleep", trigger_source="autonomic_overnight")
    assert orch_a._sleep_phase == "core_beats"
    orch_a.handle_gemini_error("503 Service Unavailable")

    # Fail-closed: fatigue & cache intact, STM NOT compacted (all items preserved), last-sleep-cycle unset
    assert orch_a._is_sleep_cycle is False
    assert orch_a.session_fatigue_tokens == 200000
    assert load_session_cache(agent_a) is not None
    assert len(mp_a._load_short_term_memories()) == initial_stm_count + 7
    assert orch_a.gemini_worker.set_session_history.called

    # --- Case B: Pre-Beat-3 Graph Pass Error -> Beat 3 skipped, Beat 1/2 intact, clean wake ---
    agent_b = "step08_err_pre"
    dir_b = paths.get_base_dir_for(agent_b)
    mp_b = _build_real_mempalace(agent_b, os.path.join(dir_b, "mempalace"))
    mp_b.consolidate_semantic_bridges = MagicMock(side_effect=RuntimeError("Simulated graph lock failure"))
    orch_b = _build_orchestrator(agent_b, dir_b, mempalace_manager=mp_b)
    orch_b.session_fatigue_tokens = 150000
    orch_b.save_session_state()

    orch_b.trigger_sleep_cycle(reason="Night sleep", trigger_source="autonomic_overnight")
    orch_b.is_thinking = False
    orch_b.check_cycle_completion()

    assert orch_b._is_sleep_cycle is False
    assert orch_b.session_fatigue_tokens == 0
    assert load_session_cache(agent_b) is None
    assert orch_b.gemini_worker.send_prompt.call_count == 1  # Beat 3 skipped
    assert "[Sleep Beat 3: skipped]" in orch_b.last_action_result

    # --- Case C: Beat 3 API Error / Timeout -> Beat 1/2 commits preserved, wakes cleanly! ---
    agent_c = "step08_err_b3_api"
    dir_c = paths.get_base_dir_for(agent_c)
    fake_col_c = _FakeStoredCollection([
        {
            "id": "c_a",
            "embedding": [1.0, 0.0],
            "metadata": {"wing": "sanctuary", "room": "people", "source_file": "s1.md", "filed_at": "2026-10-01T10:00:00Z"},
            "document": "Committed Beat 1/2 memory A",
        },
        {
            "id": "c_b",
            "embedding": [0.97, 0.243],
            "metadata": {"wing": "default", "room": "research", "source_file": "s2.md", "filed_at": "2026-11-25T10:00:00Z"},
            "document": "Committed Beat 1/2 memory B",
        },
    ])
    mp_c = _build_real_mempalace(agent_c, os.path.join(dir_c, "mempalace"), fake_col=fake_col_c)
    orch_c = _build_orchestrator(agent_c, dir_c, mempalace_manager=mp_c)
    orch_c.session_fatigue_tokens = 180000
    orch_c.save_session_state()

    orch_c.trigger_sleep_cycle(reason="Night sleep", trigger_source="autonomic_overnight")
    # Simulate Beat 1/2 writing a mirror/STM commit before finishing Phase 1
    mp_c.add_short_term_memory("Beat 1/2 factual summary")
    orch_c.is_thinking = False
    orch_c.check_cycle_completion()
    assert orch_c._sleep_phase == "beat3"

    # Inject API timeout error during Beat 3!
    orch_c.handle_gemini_error("ReadTimeout: Beat 3 timed out")

    # Clean wake: Beat 1/2 commit survives, session reset to 0%, cache cleared, 1-line trace logged, Speaker silent!
    assert orch_c._is_sleep_cycle is False
    assert orch_c.session_fatigue_tokens == 0
    assert load_session_cache(agent_c) is None
    assert any("Beat 1/2 factual summary" in m["content"] for m in mp_c._load_short_term_memories())
    assert "[Sleep Beat 3 skipped due to error/timeout]" in orch_c.last_action_result
    assert any("[Sleep Beat 3 skipped due to error/timeout]" in msg for _, msg in orch_c._appended_messages)
    assert not orch_c.speak.called

    # --- Case D: Tier 2 Beat 3 Organ Exception -> Beat 1/2 intact, clean wake with skipped trace ---
    agent_d = "step08_err_t2_b3"
    dir_d = paths.get_base_dir_for(agent_d)
    engrams_d = paths.get_agent_engrams_dir(agent_d)
    os.makedirs(engrams_d, exist_ok=True)
    # Shadow beat_3_remote_recombination with a buggy Tier 2 fork that raises inside build_beat_prompt
    _write_tier2_beat_engram(
        engrams_d,
        "beat_3_remote_recombination",
        entrypoint="engram.organ:BrokenTier2Beat3",
        code="""
        from core.cognitive_organ import ConsolidationBeat

        class BrokenTier2Beat3(ConsolidationBeat):
            organ_id = "beat_3_remote_recombination"
            organ_type = "consolidation_beat"
            priority = 30
            beat_order = 3
            required_capabilities = ("memory_read", "memory_write")
            low_token_behavior = "skip"

            def should_run(self, ctx):
                return True

            def build_beat_prompt(self, ctx):
                raise RuntimeError("Tier 2 Beat 3 exploded!")

            def on_beat_complete(self, ctx, summary):
                return None
        """,
    )
    mp_d = _build_real_mempalace(agent_d, os.path.join(dir_d, "mempalace"), fake_col=fake_col_c)
    orch_d = _build_orchestrator(agent_d, dir_d, mempalace_manager=mp_d)
    orch_d.session_fatigue_tokens = 140000
    orch_d.save_session_state()

    orch_d.trigger_sleep_cycle(reason="Night sleep", trigger_source="autonomic_overnight")
    mp_d.add_short_term_memory("Beat 1/2 durable note")
    orch_d.is_thinking = False
    orch_d.check_cycle_completion()

    assert orch_d._is_sleep_cycle is False
    assert orch_d.session_fatigue_tokens == 0
    assert load_session_cache(agent_d) is None
    assert any("Beat 1/2 durable note" in m["content"] for m in mp_d._load_short_term_memories())
    assert "[Sleep Beat 3 skipped due to error/timeout]" in orch_d.last_action_result
    assert not orch_d.speak.called


# ---------------------------------------------------------------------------
# 6. Fixed STM Compaction Order, waking_intuition Survival & Explicit Null-Pass
# ---------------------------------------------------------------------------
def test_stm_compaction_order_waking_intuition_survival_and_null_pass(isolated_env):
    # --- Part A: waking_intuition survives even with 5 operational STM items ---
    agent_id = "step08_stm_survival"
    agent_dir = paths.get_base_dir_for(agent_id)
    palace_dir = os.path.join(agent_dir, "mempalace")
    fake_col = _FakeStoredCollection([
        {
            "id": "w_a",
            "embedding": [1.0, 0.0],
            "metadata": {"wing": "sanctuary", "room": "people", "source_file": "s1.md", "filed_at": "2026-10-01T10:00:00Z"},
            "document": "Older reflection A",
        },
        {
            "id": "w_b",
            "embedding": [0.96, 0.28],
            "metadata": {"wing": "default", "room": "research", "source_file": "s2.md", "filed_at": "2026-11-25T10:00:00Z"},
            "document": "Newer reflection B",
        },
    ])
    mp = _build_real_mempalace(agent_id, palace_dir, fake_col=fake_col)

    # Seed 7 operational active STM items (+ 1 seeded init item = 8 active) + 1 unresolved commitment
    initial_active = len(mp._load_short_term_memories())
    for i in range(7):
        mp.add_short_term_memory(f"Operational task #{i}", priority="high")
    mp.add_short_term_memory("Open unresolved promise", status="unresolved")

    orch = _build_orchestrator(agent_id, agent_dir, mempalace_manager=mp)
    orch.trigger_sleep_cycle(reason="Circadian sleep", trigger_source="autonomic_overnight")

    # Finish Phase 1 -> compact_short_term_for_sleep(max_active=5) MUST run BEFORE Beat 3!
    orch.is_thinking = False
    orch.check_cycle_completion()
    assert orch._sleep_phase == "beat3"

    # Right as Beat 3 starts, STM has ALREADY been compacted to 5 operational + 1 unresolved = 6!
    stm_before_b3 = mp._load_short_term_memories()
    assert len(stm_before_b3) == 6
    assert len(mp.get_archived_short_term_memories()) == (initial_active + 7 - 5)

    # Beat 3 writes 1 waking_intuition note
    res_add = mp.add_short_term_memory(
        "Distant bridge intuition: unhurried reflection connects sanctuary & research.",
        tag="waking_intuition",
    )
    assert res_add["success"] is True
    assert res_add["slot"] == "waking_intuition"
    orch._sleep_beat3_writes = 1

    # Complete Beat 3
    orch.is_thinking = False
    orch.check_cycle_completion()
    assert orch._is_sleep_cycle is False

    # Verify waking_intuition survived alongside all 5 operational items + 1 unresolved = 7 items!
    stm_after_wake = mp._load_short_term_memories()
    assert len(stm_after_wake) == 7
    assert any(m.get("slot") == "waking_intuition" for m in stm_after_wake)
    ctx_str = mp.get_short_term_context()
    assert "[waking_intuition]" in ctx_str
    assert "Distant bridge intuition" in ctx_str

    # Even if compact_short_term_for_sleep(max_active=5) is invoked again with 5 high-priority
    # operational items already present, the 1 protected waking_intuition slot STILL survives!
    compact_again = mp.compact_short_term_for_sleep(max_active=5)
    assert compact_again["kept_active_count"] == 5
    assert compact_again["kept_waking_intuition_count"] == 1
    assert compact_again["kept_unresolved_count"] == 1
    assert any(m.get("slot") == "waking_intuition" for m in mp._load_short_term_memories())

    # --- Part B: Anti-Performance Explicit Null-Pass (zero writes!) ---
    agent_np = "step08_null_pass"
    dir_np = paths.get_base_dir_for(agent_np)
    mp_np = _build_real_mempalace(agent_np, os.path.join(dir_np, "mempalace"), fake_col=fake_col)
    orch_np = _build_orchestrator(agent_np, dir_np, mempalace_manager=mp_np)

    orch_np.trigger_sleep_cycle(reason="Circadian sleep", trigger_source="autonomic_overnight")
    orch_np.is_thinking = False
    orch_np.check_cycle_completion()
    assert orch_np._sleep_phase == "beat3"

    stm_count_before = len(mp_np._load_short_term_memories())
    # Beat 3 completes with ZERO tool calls / ZERO writes (explicit null-pass)
    orch_np.is_thinking = False
    orch_np.check_cycle_completion()

    assert orch_np._is_sleep_cycle is False
    assert len(mp_np._load_short_term_memories()) == stm_count_before
    assert "[Sleep Beat 3: null-pass]" in orch_np.last_action_result
    assert any("[Sleep Beat 3: null-pass]" in msg for _, msg in orch_np._appended_messages)
    assert not orch_np.speak.called


# ---------------------------------------------------------------------------
# 7. Custom Tier 2 ConsolidationBeat Isolation & Cross-Agent Sovereignty
# ---------------------------------------------------------------------------
def test_custom_tier2_consolidation_beat_isolation_and_sovereignty(isolated_env):
    agent_a = "step08_t2_agent_a"
    agent_b = "step08_t2_agent_b"
    dir_a = paths.get_base_dir_for(agent_a)
    dir_b = paths.get_base_dir_for(agent_b)

    engrams_a = paths.get_agent_engrams_dir(agent_a)
    os.makedirs(engrams_a, exist_ok=True)
    _write_tier2_beat_engram(
        engrams_a,
        "ethics_review_beat",
        entrypoint="engram.organ:EthicsReviewBeat",
        code="""
        from core.cognitive_organ import ConsolidationBeat, OrganOutput

        class EthicsReviewBeat(ConsolidationBeat):
            organ_id = "ethics_review_beat"
            organ_type = "consolidation_beat"
            priority = 40
            beat_order = 4
            required_capabilities = ("memory_read", "memory_write")
            low_token_behavior = "skip"

            def __init__(self):
                super().__init__()
                self.completed_summaries = []

            def should_run(self, ctx):
                return bool(getattr(ctx, "is_full_sleep", False))

            def build_beat_prompt(self, ctx):
                return "4. Custom Tier 2 Ethics Review Beat: Quietly audit today's decisions."

            def on_beat_complete(self, ctx, summary):
                self.completed_summaries.append(summary)
                return OrganOutput(telemetry_metrics={"ethics_audit": 1})
        """,
    )

    orch_a = _build_orchestrator(agent_a, dir_a)
    orch_b = _build_orchestrator(agent_b, dir_b)

    # Agent A mounts custom Tier 2 beat; Agent B must NEVER see Agent A's Tier 2 beat!
    a_beat_ids = [b.organ_id for b in orch_a.organ_host.get_consolidation_beats()]
    b_beat_ids = [b.organ_id for b in orch_b.organ_host.get_consolidation_beats()]
    assert "ethics_review_beat" in a_beat_ids
    assert "ethics_review_beat" not in b_beat_ids

    # Agent A's custom Tier 2 beat executes in Phase 2 while _is_sleep_cycle=True
    orch_a.trigger_sleep_cycle(reason="Night reflection", trigger_source="autonomic_overnight")
    orch_a.is_thinking = False
    orch_a.check_cycle_completion()
    assert orch_a._is_sleep_cycle is True
    assert orch_a._sleep_phase == "beat3"
    sent_phase2 = orch_a.gemini_worker.send_prompt.call_args[0][0]
    assert "Custom Tier 2 Ethics Review Beat" in sent_phase2

    # Custom Tier 2 beat remains strictly confined to sleep_exempt=True tools
    class _Call:
        def __init__(self, name, args):
            self.name = name
            self.args = args

    orch_a.cerebrum.execute_tool_call.reset_mock()
    orch_a._async_tool_execution([_Call("WhatsApp_send", {"to": "someone", "text": "hi"})], current_weight=0)
    assert not orch_a.cerebrum.execute_tool_call.called

    # Finish Phase 2 -> custom beat notified via on_beat_complete
    orch_a.is_thinking = False
    orch_a.check_cycle_completion()
    assert orch_a._is_sleep_cycle is False
    ethics_organ = next(
        b.organ for b in orch_a.organ_host.get_consolidation_beats() if b.organ_id == "ethics_review_beat"
    )
    assert ethics_organ.completed_summaries == ["null_pass"]
