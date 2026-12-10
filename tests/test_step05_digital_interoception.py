"""Comprehensive test suite for Open Amity v0.4.0 Step 05:
Multi-Dimensional Digital Interoception Engine.

Covers all Section 6 acceptance criteria and Section 7.1 refinements (2026-12-02):
1. Deterministic, zero-randomness 6-dimension computation + neutral relational cadence.
2. Healthy `inferred` Mirrors with clear `epistemic_boundary` NOT penalized as tension.
3. Exact `DecayDeltaSummary` matching SQL deletions, `morpho_meta` persistence, and bearings display.
4. Anomaly-only waking hygiene: nominal -> 0 waking lines; anomalous -> bounded 1-line summary
   strictly inside `[OPENAMITY_MEMORY_BEGIN]...[OPENAMITY_MEMORY_END]` (+ `low-token-mode` compact).
5. `somatic_state.json` v2 backward compatibility, `atomic_json_write` + `state_barrier`,
   and `EXCLUDED_FILE_NAMES` preservation.
6. KV-cache static-prefix SHA-256 invariance across dramatic shifts in all 6 dimensions.
7. Rolling household budget (`TelemetryStore`) gating `System_contemplate` (`conserve`/`cap_reached`)
   and `evaluate_auto_sleep_gate()`.
8. Live sync with 30 Nov Autonomous Sleep Cycle (quiet hours + deferred idle sleep latch).
9. `.oaa` restore cadence derivation from `mirrors.json`/`chat_history.db` with 0% fatigue reset.
10. Cross-agent isolation & Tier 2 `InteroceptionProvider` fault isolation.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import sqlite3
import sys
import textwrap
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")


from config import paths
from core.backup_manager import EXCLUDED_FILE_NAMES
from core.cognitive_organ import CognitiveOrganHost, OrganContext
from core.engram_manager import EngramManager
from core.interoception import (
    compute_epistemic_tension_dimension,
    compute_household_budget_dimension,
    compute_stagnation_dimension,
    derive_last_relational_turn_utc,
    format_bearings_interoception_block,
    render_anomaly_wake_summary,
)
from core.morphological_layer import DecayDeltaSummary, MorphologicalMemoryLayer
from core.oap_archive import build_default_manifest
from core.orchestrator import AmityOrchestrator
from core.prompt_context import (
    MEMORY_BEGIN,
    MEMORY_END,
    split_system_prompt_for_caching,
)
from core.settings_manager import SettingsManager
from core.telemetry_store import TelemetryStore


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    SettingsManager.clear_instances()
    app_data = str(tmp_path / "data")
    app_cache = str(tmp_path / "cache")
    os.makedirs(app_data, exist_ok=True)
    os.makedirs(app_cache, exist_ok=True)

    monkeypatch.setenv("XDG_DATA_HOME", app_data)
    monkeypatch.setenv("XDG_CACHE_HOME", app_cache)
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: app_data)
    monkeypatch.setattr(paths, "get_app_cache_dir", lambda: app_cache)

    yield {"root": str(tmp_path), "app_data": app_data, "app_cache": app_cache}
    SettingsManager.clear_instances()


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_orchestrator_stub(
    agent_id: str,
    *,
    mirrors: dict | None = None,
    stm: list | None = None,
    morpho_layer: MorphologicalMemoryLayer | None = None,
    telemetry: TelemetryStore | None = None,
    settings_overrides: dict | None = None,
    mount_organs: bool = True,
):
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.uid", f"+OA-TEST-{agent_id[:4].upper()}")
    sm.set("core.tools.chatroom", False)
    if settings_overrides:
        for k, v in settings_overrides.items():
            sm.set(k, v)
    sm.save()

    tel = telemetry or TelemetryStore(agent_id=agent_id)
    em = EngramManager(auto_reap=False)

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.telemetry_store = tel
    orch.engram_manager = em
    orch.on_somatic_state_changed = MagicMock()
    orch._system_notifications = []
    orch.last_action_result = ""
    orch._last_prospective_context = None
    orch._is_sleep_cycle = False
    orch._is_user_interaction = True
    orch.is_paused = False
    orch._pausing_in_progress = False
    orch.session_fatigue_tokens = 0
    orch.current_task_weight = 0
    orch.session_started_at = time.time() - 1800.0
    orch.session_episodes = 2
    orch._sleep_latch = None
    orch._milestone_eased = False
    orch._burn_velocity_ewma = 0.0
    orch._last_relational_turn_utc = datetime.now(timezone.utc).isoformat()
    orch._solitary_pulse_streak = 0
    orch._instrument_errors = {}
    orch.duplicate_command_count = 0
    orch.cognitive_worker = None
    orch.gemini_worker = None
    orch.active_subagents = {}
    orch.event_queue = []
    orch._draft_has_text = False
    orch._draft_last_edited_at = 0.0
    orch._last_sleep_attempt_ts = 0.0
    orch.pulse_engine = SimpleNamespace(last_interaction_time=time.time() - 600.0)

    mirrors_store = mirrors if mirrors is not None else {}
    stm_store = stm if stm is not None else []

    class _FakeMemPalace:
        def __init__(self):
            self.morpho_layer = morpho_layer
            self._mirrors = mirrors_store
            self._stm = stm_store

        def _load_mirrors(self):
            return dict(self._mirrors)

        def load_mirrors(self):
            return dict(self._mirrors)

        def _load_short_term_memories(self):
            return list(self._stm)

        def load_short_term(self):
            return list(self._stm)

        def get_last_decay_delta(self):
            if self.morpho_layer is not None:
                return self.morpho_layer.get_last_decay_delta()
            return None

        def mark_decay_delta_observed(self):
            if self.morpho_layer is not None:
                return self.morpho_layer.mark_decay_delta_observed()
            return None

        def count_open_contradictions(self):
            if self.morpho_layer is not None:
                return self.morpho_layer.count_open_contradictions()
            return 0

        def get_self_perception(self, limit=24):
            return "--- Layer 2 Sanctuary / Concentric Mirrors ---\n[S1:Self] Grounded."

        def get_l0_identity(self):
            return "Core Identity: Amity\nCore Values:\n - Honesty\n - Curiosity"

        def wake_up_dynamic(self):
            return (
                f"{MEMORY_BEGIN}\n\n"
                "[Wake Context: Current Date & Time is Wednesday, 2026-12-02 10:00:00 (UTC)]\n\n"
                "--- Layer 2 Sanctuary / Concentric Mirrors ---\n"
                "[S1:Self] Grounded reflective identity.\n"
                "[S2:Immediate] Andrew — trusted human partner.\n\n"
                "--- Morphological Memory (Prospective Attractors) ---\n"
                "- [Drawer #d1] Attractor alpha\n"
                f"{MEMORY_END}"
            )

    orch.mempalace_manager = _FakeMemPalace()

    mock_cerebrum = MagicMock()
    mock_cerebrum.tools = {}
    mock_cerebrum.get_agent_manual.return_value = "# Agent Manual\nStatic core invariants."
    mock_cerebrum.get_all_tool_declarations.return_value = []
    orch.cerebrum = mock_cerebrum

    orch.organ_host = CognitiveOrganHost(
        agent_id=agent_id,
        engram_manager=em,
        settings_manager=sm,
        orchestrator=orch,
        telemetry_store=tel,
    )
    if mount_organs:
        orch.organ_host.mount_all()
    return orch


# ---------------------------------------------------------------------------
# 1. DecayDeltaSummary Accuracy & Persistence
# ---------------------------------------------------------------------------
def test_decay_delta_summary_matches_sql_deletions_and_persists(isolated_env, tmp_path):
    palace_dir = str(tmp_path / "palace_decay")
    layer = MorphologicalMemoryLayer(palace_path=palace_dir, decay_rate=0.002)

    layer.register_drawer("d_people_1", wing="sanctuary", room="people")
    layer.register_drawer("d_people_2", wing="sanctuary", room="people")
    layer.register_drawer("d_work_1", wing="work", room="roadmap")
    layer.register_drawer("d_work_2", wing="work", room="roadmap")

    # Strong edge (weight=4.0) between d_work_1 <-> d_work_2; weak edge (weight=0.5) between d_people_1 <-> d_people_2
    layer.record_coactivation(["d_people_1", "d_people_2"], eta=1.0)
    layer.record_coactivation(["d_work_1", "d_work_2"], eta=1.0)
    layer.record_coactivation(["d_work_1", "d_work_2"], eta=3.0)

    with layer._get_conn() as conn:
        conn.execute(
            "UPDATE morpho_edges SET weight = 0.30 WHERE source_id IN ('d_people_1','d_people_2')"
        )
        pre_edges = conn.execute("SELECT source_id, target_id, weight FROM morpho_edges").fetchall()
        pre_count = len(pre_edges)
        pre_weight_sum = sum(float(r["weight"]) for r in pre_edges)

    # Simulate 24h (1440 min): sanctuary/people has half_life_multiplier=1.5 -> (1 - 0.002/1.5)^1440 ≈ 0.1464
    # 0.30 * 0.1464 ≈ 0.0439 < 0.05 -> pruned (2 directed rows deleted!)
    # work/roadmap has half_life_multiplier=1.0 -> 4.00 * (0.998)^1440 ≈ 0.224 >= 0.05 -> weakened (2 survive!)
    summary = layer.apply_decay(elapsed_minutes=1440.0)
    assert isinstance(summary, DecayDeltaSummary)

    with layer._get_conn() as conn:
        post_edges = conn.execute("SELECT source_id, target_id, weight FROM morpho_edges").fetchall()
        post_count = len(post_edges)
        post_weight_sum = sum(float(r["weight"]) for r in post_edges)

    assert summary.elapsed_minutes == pytest.approx(1440.0)
    assert summary.pruned_edges == pre_count - post_count == 2
    assert summary.weakened_edges == post_count == 2
    assert summary.total_weight_lost == pytest.approx(pre_weight_sum - post_weight_sum, abs=1e-4)
    assert summary.observed_at_wake is False
    assert 1 <= len(summary.top_faded_drawers) <= 3
    # Highest weight lost was on d_work_1 & d_work_2 (~3.776 per edge * 2 = ~7.55 each)
    top_ids = [t[0] for t in summary.top_faded_drawers]
    assert "d_work_1" in top_ids and "d_work_2" in top_ids
    assert all(len(t) == 3 for t in summary.top_faded_drawers)

    # Verify morpho_meta['last_decay_delta_json'] persistence & mark_decay_delta_observed()
    loaded = layer.get_last_decay_delta()
    assert loaded is not None
    assert loaded.pruned_edges == 2
    assert loaded.weakened_edges == 2
    assert loaded.observed_at_wake is False

    marked = layer.mark_decay_delta_observed()
    assert marked is not None and marked.observed_at_wake is True
    assert layer.get_last_decay_delta().observed_at_wake is True


# ---------------------------------------------------------------------------
# 2. Deterministic Signal Integrity & Healthy Inferred Mirror Exemption
# ---------------------------------------------------------------------------
def test_deterministic_scoring_and_healthy_inferred_mirror_not_penalized(isolated_env):
    healthy_mirrors = {
        "Self": {
            "sphere_level": 1,
            "confidence": 0.92,
            "provenance": "observed",
            "epistemic_boundary": "Self-report calibrated against logs.",
        },
        "Andrew": {
            "sphere_level": 2,
            "confidence": 0.40,  # Below 0.50, BUT provenance='inferred' with clear epistemic_boundary!
            "provenance": "inferred",
            "epistemic_boundary": "Inferred from brief text exchanges; never directly confirmed.",
            "contradicted_by": [],
            "prediction_error_note": "",
        },
        "CommunityMember": {
            "sphere_level": 4,
            "confidence": 0.30,  # Outer sphere (S4 > S3)
            "provenance": "inferred",
            "epistemic_boundary": "",
        },
    }
    res1 = compute_epistemic_tension_dimension(mirrors=healthy_mirrors)
    res2 = compute_epistemic_tension_dimension(mirrors=healthy_mirrors)
    assert res1 == res2
    assert res1["score"] == 0.0
    assert res1["tension_count"] == 0
    assert res1["low_conf_inner"] == 0
    assert res1["band"] == "nominal"

    # Now add genuine contradictions, prediction error, unverified low-conf inner claim, & graph contradicts
    tense_mirrors = dict(healthy_mirrors)
    tense_mirrors["Partner"] = {
        "sphere_level": 2,
        "confidence": 0.35,
        "provenance": "assumed",
        "epistemic_boundary": "",
        "contradicted_by": ["drawer_99"],
        "prediction_error_note": "Expected brief reply but received deep concern.",
    }
    res_t1 = compute_epistemic_tension_dimension(mirrors=tense_mirrors, open_graph_contradictions=1)
    res_t2 = compute_epistemic_tension_dimension(mirrors=tense_mirrors, open_graph_contradictions=1)
    assert res_t1 == res_t2
    assert res_t1["contradictions"] == 2  # 1 mirror + 1 graph edge
    assert res_t1["pred_errors"] == 1
    assert res_t1["low_conf_inner"] == 1
    assert res_t1["tension_count"] == 4
    assert 0.0 < res_t1["score"] <= 1.0
    assert any("Partner" in c for c in res_t1["culprits"])


# ---------------------------------------------------------------------------
# 3. Anomaly-Only Waking Hygiene & Neutral Relational Cadence
# ---------------------------------------------------------------------------
def test_anomaly_only_waking_hygiene_nominal_zero_lines_and_bounded_anomalies(isolated_env, tmp_path):
    orch = _make_orchestrator_stub("agent_wake")
    # Even with a long neutral solitary cadence (96h, streak=15), nominal dimensions MUST yield 0 waking lines!
    orch._last_relational_turn_utc = (datetime.now(timezone.utc) - timedelta(hours=96)).isoformat()
    orch._solitary_pulse_streak = 15

    orch.build_system_prompt()
    assert "[Interoception:" not in orch.system_prompt

    # Verify via direct organ render_wake_summary as well
    snap_nom = orch.collect_interoception_state("wake_up")
    assert snap_nom["anomalies"] == []
    assert snap_nom["relational_cadence"]["solitary_pulse_streak"] == 15
    assert snap_nom["relational_cadence"]["hours_since_relational"] >= 95.9
    assert "score" not in snap_nom["relational_cadence"]
    assert render_anomaly_wake_summary(snap_nom, compact=False) == ""

    # Now introduce anomalies: fatigue >= 50%, mirror contradiction, decay delta, degraded sensor, budget conserve
    palace_dir = os.path.join(paths.get_agent_data_dir("agent_wake"), "mempalace")
    layer = MorphologicalMemoryLayer(palace_path=palace_dir, decay_rate=0.002)
    layer.register_drawer("d_a", wing="sanctuary", room="people")
    layer.register_drawer("d_b", wing="sanctuary", room="people")
    layer.record_coactivation(["d_a", "d_b"], eta=1.0)
    with layer._get_conn() as conn:
        conn.execute("UPDATE morpho_edges SET weight = 0.4")
    layer.apply_decay(elapsed_minutes=1440.0)
    orch.mempalace_manager.morpho_layer = layer

    orch.session_fatigue_tokens = 240000  # 60% of 400k
    orch._burn_velocity_ewma = 2400.0
    orch.mempalace_manager._mirrors = {
        "Alex": {
            "sphere_level": 2,
            "confidence": 0.7,
            "contradicted_by": ["note_1"],
            "prediction_error_note": "Miscalibrated preference",
        }
    }
    orch._instrument_errors = {"email": "IMAP auth timeout"}
    orch.settings_manager.set("core.budget.rolling_weekly_token_cap", 100000)
    orch.telemetry_store.record_token_consumption(tokens=85000, turn_kind="user", provider_id="openrouter")

    orch.build_system_prompt()
    static_part, dynamic_part = split_system_prompt_for_caching(orch.system_prompt)
    assert "[Interoception:" not in static_part
    assert "[Interoception:" in dynamic_part

    intero_lines = [ln for ln in dynamic_part.splitlines() if ln.startswith("[Interoception:")]
    assert len(intero_lines) == 1
    wake_line = intero_lines[0]
    assert len(wake_line) <= 320
    assert "Budget conserve" in wake_line
    assert "Fatigue 60%" in wake_line
    assert "Sensors degraded" in wake_line
    assert "Tension" in wake_line
    assert "Decay" in wake_line

    # Wake consumption must have marked decay delta as observed!
    assert layer.get_last_decay_delta().observed_at_wake is True

    # Verify compact mode under low-token-mode respects tighter character cap
    snap_anom = orch.collect_interoception_state("wake_up")
    compact_line = render_anomaly_wake_summary(snap_anom, compact=True, max_chars=240)
    assert compact_line.startswith("[Interoception:")
    assert compact_line.endswith("]")
    assert len(compact_line) <= 120
    assert "\n" not in compact_line


# ---------------------------------------------------------------------------
# 4. KV-Cache Static-Prefix SHA-256 Invariance Across All 6 Dimensions
# ---------------------------------------------------------------------------
def test_kv_cache_prefix_sha256_invariance_across_dramatic_shifts(isolated_env):
    orch = _make_orchestrator_stub("agent_kv5")
    orch.build_system_prompt()
    static_before, _ = split_system_prompt_for_caching(orch.system_prompt)
    sha_before = _sha256(static_before)

    # Dramatically shift ALL 6 dimensions simultaneously
    orch.session_fatigue_tokens = 360000
    orch._burn_velocity_ewma = 8500.0
    orch.duplicate_command_count = 3
    orch._instrument_errors = {"email": "sync timeout", "whatsapp": "daemon exited"}
    orch.mempalace_manager._mirrors = {
        "Peer": {"sphere_level": 2, "confidence": 0.2, "contradicted_by": ["x"], "prediction_error_note": "err"}
    }
    orch.mempalace_manager._stm = [
        {"status": "unresolved", "content": "Old commitment", "timestamp": (datetime.now(timezone.utc) - timedelta(hours=120)).isoformat()}
    ]
    orch.settings_manager.set("core.budget.rolling_daily_token_cap", 50000)
    orch.telemetry_store.record_token_consumption(tokens=60000, turn_kind="user")

    orch.build_system_prompt()
    static_after, dynamic_after = split_system_prompt_for_caching(orch.system_prompt)
    assert _sha256(static_after) == sha_before
    assert "[Interoception:" in dynamic_after
    assert "[Interoception:" not in static_after


# ---------------------------------------------------------------------------
# 5. somatic_state.json v2, atomic_json_write, state_barrier & EXCLUDED_FILE_NAMES
# ---------------------------------------------------------------------------
def test_somatic_state_v2_atomic_write_state_barrier_and_backup_exclusion(isolated_env):
    assert "somatic_state.json" in EXCLUDED_FILE_NAMES

    orch = _make_orchestrator_stub("agent_som2")
    orch.session_fatigue_tokens = 80000
    orch.add_fatigue(10000)  # -> 90000 tokens, EWMA burn velocity = 10000.0
    orch.add_fatigue(20000)  # -> 110000 tokens, EWMA = 0.35*20000 + 0.65*10000 = 13500.0

    barrier_calls = []
    atomic_calls = []

    from core import file_utils, state_barrier as sb_mod
    real_atomic = file_utils.atomic_json_write
    real_barrier = sb_mod.state_barrier

    def _spy_atomic(path, data, *args, **kwargs):
        atomic_calls.append(path)
        return real_atomic(path, data, *args, **kwargs)

    from contextlib import contextmanager
    @contextmanager
    def _spy_barrier(root):
        barrier_calls.append(root)
        with real_barrier(root):
            yield

    with patch.object(file_utils, "atomic_json_write", side_effect=_spy_atomic), \
         patch.object(sb_mod, "state_barrier", side_effect=_spy_barrier):
        orch._write_somatic_state()

    base_dir = paths.get_base_dir_for("agent_som2")
    state_path = os.path.join(base_dir, "somatic_state.json")
    assert state_path in atomic_calls
    assert base_dir in barrier_calls

    with open(state_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    assert data["schema_version"] == 2
    # Legacy top-level keys preserved
    for key in (
        "session_fatigue_tokens",
        "token_usage_limit",
        "token_limit",
        "fatigue",
        "percent",
        "current_task_weight",
        "max_weight",
        "cognitive_budget",
        "last_updated",
    ):
        assert key in data
    assert data["session_fatigue_tokens"] == 110000
    assert data["dimensions"]["token_fatigue"]["burn_velocity_tok_per_turn"] == pytest.approx(13500.0)
    assert set(data["dimensions"].keys()) == {
        "token_fatigue",
        "epistemic_tension",
        "decay_delta",
        "stagnation_pressure",
        "instrument_health",
        "household_budget",
    }
    assert "relational_cadence" in data
    assert "last_decay_delta" in data
    assert "cadence" in data
    assert "sleep_cycle" in data
    assert "custom_organ_signals" in data

    # When core.interoception.enabled = False, legacy fields still write cleanly without dimensions
    orch.settings_manager.set("core.interoception.enabled", False)
    orch._write_somatic_state()
    with open(state_path, "r", encoding="utf-8") as fh:
        disabled_data = json.load(fh)
    assert disabled_data["schema_version"] == 2
    assert disabled_data["interoception_enabled"] is False
    assert disabled_data["session_fatigue_tokens"] == 110000
    assert "dimensions" not in disabled_data


# ---------------------------------------------------------------------------
# 6. Rolling Household Budget Gating System_contemplate & Auto-Sleep Gate
# ---------------------------------------------------------------------------
def test_household_budget_posture_gates_system_contemplate_and_auto_sleep(isolated_env):
    from tools.system_tool import SystemTool

    orch = _make_orchestrator_stub("agent_bud")
    fake_worker = SimpleNamespace(_override=None)
    def _set_override(d):
        fake_worker._override = d
        return d
    fake_worker.set_turn_effort_override = _set_override
    orch.cognitive_worker = fake_worker
    orch.gemini_worker = fake_worker

    sys_tool = SystemTool(orchestrator=orch)

    # 1. Unbounded (cap=0) -> 'high' allowed
    assert orch.get_household_budget_posture() == "unbounded"
    res_unb = sys_tool.execute("contemplate", depth="high", focus="explore")
    assert "escalated to 'high'" in res_unb
    assert fake_worker._override == "high"

    # 2. Comfortable (40% of weekly cap) -> 'high' allowed
    orch.settings_manager.set("core.budget.rolling_weekly_token_cap", 100000)
    orch.telemetry_store.record_token_consumption(tokens=40000, turn_kind="user")
    assert orch.get_household_budget_posture() == "comfortable"
    res_comf = sys_tool.execute("contemplate", depth="high")
    assert "escalated to 'high'" in res_comf

    # 3. Conserve (>= 80% of weekly cap) -> 'high' & 'max' clamped to 'low' even at 0% session fatigue!
    orch.telemetry_store.record_token_consumption(tokens=45000, turn_kind="user")  # 85,000 / 100,000 = 85%
    assert orch.session_fatigue_tokens == 0
    assert orch.get_household_budget_posture() == "conserve"
    res_cons_h = sys_tool.execute("contemplate", depth="high")
    assert "clamped from 'high' to 'low'" in res_cons_h
    assert "conserve" in res_cons_h
    assert fake_worker._override == "low"
    res_cons_m = sys_tool.execute("contemplate", depth="max")
    assert "clamped from 'max' to 'low'" in res_cons_m
    assert fake_worker._override == "low"

    # 4. Cap reached (>= 100%) -> 'medium', 'high', 'max' all clamped to 'low' AND auto-sleep gate blocks < 90% fatigue
    orch.telemetry_store.record_token_consumption(tokens=20000, turn_kind="user")  # 105,000 / 100,000
    assert orch.get_household_budget_posture() == "cap_reached"
    res_cap = sys_tool.execute("contemplate", depth="medium")
    assert "clamped from 'medium' to 'low'" in res_cap
    assert "cap_reached" in res_cap
    assert fake_worker._override == "low"

    orch._is_truly_busy = lambda: False
    allowed, reason = orch.evaluate_auto_sleep_gate()
    assert allowed is False
    assert reason == "household_budget_cap"


# ---------------------------------------------------------------------------
# 7. Sync with Live 30 Nov Autonomous Sleep Cycle & Trajectory_get_bearings
# ---------------------------------------------------------------------------
def test_autonomous_sleep_sync_and_full_bearings_breakdown(isolated_env, tmp_path):
    from tools.trajectory_tool import TrajectoryTool

    palace_dir = os.path.join(paths.get_agent_data_dir("agent_bear"), "mempalace")
    layer = MorphologicalMemoryLayer(palace_path=palace_dir, decay_rate=0.002)
    layer.register_drawer("drawer_alpha", wing="sanctuary", room="people")
    layer.register_drawer("drawer_beta", wing="sanctuary", room="people")
    layer.record_coactivation(["drawer_alpha", "drawer_beta"], eta=1.0)
    with layer._get_conn() as conn:
        conn.execute("UPDATE morpho_edges SET weight = 0.40")
    layer.apply_decay(elapsed_minutes=1440.0)

    orch = _make_orchestrator_stub(
        "agent_bear",
        morpho_layer=layer,
        mirrors={
            "Alex": {
                "sphere_level": 2,
                "confidence": 0.6,
                "contradicted_by": ["log_42"],
                "prediction_error_note": "Thought Alex preferred mornings",
            }
        },
        stm=[
            {
                "status": "unresolved",
                "content": "Follow up on greenhouse sensors",
                "timestamp": (datetime.now(timezone.utc) - timedelta(hours=90)).isoformat(),
            }
        ],
        settings_overrides={
            "core.somatic.quiet-hours-enabled": True,
            "core.somatic.quiet-hours-start": "21:30",
            "core.somatic.quiet-hours-end": "06:30",
            "core.budget.rolling_weekly_token_cap": 200000,
        },
    )
    orch.telemetry_store.record_token_consumption(tokens=50000, turn_kind="user")
    orch.arm_deferred_sleep(after_idle_minutes=25.0, reason="post-milestone rest")

    # Seed trajectory with a deferred task (>= 2) and an orphaned goal
    traj_tool = TrajectoryTool(orchestrator=orch, agent_id="agent_bear")
    traj_data = {
        "last_reflection": {"timestamp": datetime.now().isoformat(), "summary": "Steady", "perceived_state": "Calm"},
        "aspirations": {
            "short_term": [
                {"id": "goal_1", "description": "Active goal", "status": "active", "priority": 1, "sphere_level": 2},
                {"id": "goal_orphan", "description": "Unplanned goal", "status": "active", "priority": 2, "sphere_level": 3},
            ],
            "medium_term": [],
            "long_term": [],
        },
        "tasks": [
            {
                "id": "tsk_def",
                "aspiration_id": "goal_1",
                "description": "Deferred task item",
                "status": "pending",
                "deferral_count": 2,
            }
        ],
    }
    traj_tool._save_data(traj_data)

    bearings = traj_tool.execute("get_bearings")
    assert "--- Somatic (Physiological) Feedback ---" in bearings
    assert "--- Digital Interoception ---" in bearings
    assert "1. Token Fatigue:" in bearings
    assert "2. Epistemic Tension:" in bearings
    assert "Alex" in bearings
    assert "3. Temporal Decay Delta:" in bearings
    assert "drawer_alpha (sanctuary/people)" in bearings
    assert "4. Stagnation Pressure:" in bearings
    assert "tsk_def" in bearings
    assert "goal_orphan" in bearings
    assert "stale_stm=1" in bearings
    assert "5. Instrument Health:" in bearings
    assert "6. Household Budget: comfortable" in bearings
    assert "Relational Cadence (neutral):" in bearings
    assert "Autonomous Sleep Sync:" in bearings
    assert "21:30-06:30" in bearings
    assert "armed (25m idle)" in bearings
    assert "post-milestone rest" in bearings


# ---------------------------------------------------------------------------
# 8. .oaa Restore Cadence Derivation & Fatigue Reset
# ---------------------------------------------------------------------------
def test_oaa_restore_derives_relational_cadence_and_resets_fatigue(isolated_env):
    agent_id = "agent_restored"
    base_dir = paths.get_base_dir_for(agent_id)
    os.makedirs(base_dir, exist_ok=True)

    # Confirm no somatic_state.json exists (as excluded from .oaa backups)
    state_path = os.path.join(base_dir, "somatic_state.json")
    assert not os.path.exists(state_path)

    # Seed chat_history.db with a past User message (6h ago) and mirrors.json with an older timestamp (12h ago)
    t_chat = (datetime.now(timezone.utc) - timedelta(hours=6)).replace(microsecond=0)
    t_mirror = (datetime.now(timezone.utc) - timedelta(hours=12)).replace(microsecond=0)

    chat_db = os.path.join(base_dir, "chat_history.db")
    conn = sqlite3.connect(chat_db)
    conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, sender TEXT, text TEXT, timestamp TEXT)")
    conn.execute("INSERT INTO messages (sender, text, timestamp) VALUES (?, ?, ?)", ("User", "Hello!", t_chat.isoformat()))
    conn.commit()
    conn.close()

    mirrors = {
        "Self": {"sphere_level": 1, "timestamp": datetime.now(timezone.utc).isoformat()},
        "Andrew": {"sphere_level": 2, "timestamp": t_mirror.isoformat()},
    }

    derived = derive_last_relational_turn_utc(mirrors=mirrors, chat_history_db_path=chat_db)
    assert derived == t_chat.isoformat()

    orch = _make_orchestrator_stub(agent_id, mirrors=mirrors)
    orch._last_relational_turn_utc = None
    orch.session_fatigue_tokens = 0
    orch._init_interoception_cadence()
    orch._write_somatic_state()

    with open(state_path, "r", encoding="utf-8") as fh:
        restored = json.load(fh)
    assert restored["fatigue"] == 0.0
    assert restored["percent"] == 0.0
    assert restored["cadence"]["last_relational_turn_utc"] == t_chat.isoformat()
    assert 5.9 <= restored["relational_cadence"]["hours_since_relational"] <= 6.2

    # Solitary pulses increment streak; relational turn resets it
    orch.record_solitary_pulse()
    orch.record_solitary_pulse()
    assert orch.get_relational_cadence()["solitary_pulse_streak"] == 2
    orch.record_relational_turn()
    assert orch.get_relational_cadence()["solitary_pulse_streak"] == 0


# ---------------------------------------------------------------------------
# 9. Cross-Agent & Tier 2 InteroceptionProvider Fault Isolation
# ---------------------------------------------------------------------------
def test_cross_agent_and_tier2_interoception_fault_isolation(isolated_env):
    em = EngramManager(auto_reap=False)

    # Plant an exception-throwing Tier 2 InteroceptionProvider AND a healthy custom Tier 2 provider on agent_a
    agent_a_engrams = paths.get_agent_engrams_dir("agent_iso_a")
    os.makedirs(agent_a_engrams, exist_ok=True)

    for engram_id, code, cls_name in (
        (
            "broken_intero",
            """
            from core.cognitive_organ import InteroceptionProvider
            class BrokenIntero(InteroceptionProvider):
                organ_id = "broken_intero"
                priority = 20
                required_capabilities = ("interoception",)
                def sample_signals(self, ctx):
                    raise RuntimeError("broken tier2 interoception boom")
                def render_wake_summary(self, signals, compact):
                    return "[Broken]"
            """,
            "BrokenIntero",
        ),
        (
            "custom_intero",
            """
            from core.cognitive_organ import InteroceptionProvider
            class CustomIntero(InteroceptionProvider):
                organ_id = "custom_intero"
                priority = 25
                required_capabilities = ("interoception",)
                def sample_signals(self, ctx):
                    return {"curiosity_pulse": 0.77}
                def render_wake_summary(self, signals, compact):
                    return ""
            """,
            "CustomIntero",
        ),
    ):
        eng_dir = os.path.join(agent_a_engrams, engram_id)
        os.makedirs(os.path.join(eng_dir, "engram"), exist_ok=True)
        with open(os.path.join(eng_dir, "engram", "__init__.py"), "w", encoding="utf-8") as fh:
            fh.write("")
        with open(os.path.join(eng_dir, "engram", "organ.py"), "w", encoding="utf-8") as fh:
            fh.write(textwrap.dedent(code))
        manifest = build_default_manifest(
            engram_id,
            version="1.0.0",
            trust_tier="agent_private",
            required_capabilities=["interoception"],
            pillars={"cognitive_organs": [f"engram.organ:{cls_name}"]},
        )
        with open(os.path.join(eng_dir, "manifest.json"), "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)

    orch_a = _make_orchestrator_stub("agent_iso_a")
    orch_b = _make_orchestrator_stub("agent_iso_b")

    # Agent A collects interoception cleanly despite BrokenIntero throwing!
    snap_a = orch_a.collect_interoception_state("user")
    assert isinstance(snap_a.get("dimensions"), dict)
    assert "token_fatigue" in snap_a["dimensions"]
    assert snap_a["custom_organ_signals"] == {"custom_intero": {"curiosity_pulse": 0.77}}

    # Trigger 2 more faults so broken_intero auto-quarantines on Agent A
    orch_a.collect_interoception_state("user")
    orch_a.collect_interoception_state("user")
    state_a = em.load_agent_state("agent_iso_a")
    assert "broken_intero" in state_a["quarantined"]
    assert any(m.engram_id == "digital_interoception" for m in orch_a.organ_host.get_mounted_organs())

    # Agent B must remain 100% unaffected and never see Agent A's Tier 2 organs
    mounted_b_ids = [m.engram_id for m in orch_b.organ_host.get_mounted_organs()]
    assert "digital_interoception" in mounted_b_ids
    assert "broken_intero" not in mounted_b_ids
    assert "custom_intero" not in mounted_b_ids
    snap_b = orch_b.collect_interoception_state("user")
    assert snap_b["custom_organ_signals"] == {}


# ---------------------------------------------------------------------------
# 10. Chatroom Sensor Inspection Regression Tests
# ---------------------------------------------------------------------------
def test_instrument_health_chatroom_watched_rooms_and_missing_db_readonly(isolated_env):
    from core.chatroom_manager import ChatroomManager

    ChatroomManager.reset_instance()
    try:
        orch = _make_orchestrator_stub(
            "agent_cr_watched",
            settings_overrides={"core.tools.chatroom": True},
        )
        agent_uid = orch.settings_manager.get("core.agent.uid")
        assert agent_uid and agent_uid != orch.agent_id

        cr_db = paths.get_chatroom_db_path()
        assert not os.path.exists(cr_db)

        # Missing DB must stay strictly read-only (no DB created, no sync errors)
        health_no_db = orch.get_instrument_health_snapshot()
        assert health_no_db["sync_errors"] == 0
        assert not os.path.exists(cr_db)

        # Create real temporary ChatroomManager SQLite DB with a watched room for agent_uid
        cm = ChatroomManager(db_path=cr_db)
        assert os.path.isfile(cr_db)
        cm.create_chatroom(
            name="Studio",
            members=[{"agent_uid": agent_uid, "watch": True}],
            purpose="Watched team room",
        )

        health = orch.get_instrument_health_snapshot()
        assert health["sync_errors"] == 0
        assert health["mention_only_channels"] == 0
        assert "chatroom" in health["observed_empty"]
        assert health["anomalies"] == []
        assert health["unobserved_or_filtered"] == []
    finally:
        ChatroomManager.reset_instance()


def test_instrument_health_chatroom_unwatched_rooms_report_anomaly(isolated_env):
    from core.chatroom_manager import ChatroomManager

    ChatroomManager.reset_instance()
    try:
        orch = _make_orchestrator_stub(
            "agent_cr_unwatched",
            settings_overrides={"core.tools.chatroom": True},
        )
        agent_uid = orch.settings_manager.get("core.agent.uid")
        assert agent_uid and agent_uid != orch.agent_id

        cr_db = paths.get_chatroom_db_path()
        cm = ChatroomManager(db_path=cr_db)
        cm.create_chatroom(
            name="Studio",
            members=[{"agent_uid": agent_uid, "watch": True}],
            purpose="Watched room",
        )
        cm.create_chatroom(
            name="Quiet Lounge",
            members=[{"agent_uid": agent_uid, "watch": False}],
            purpose="Unwatched room",
        )

        health = orch.get_instrument_health_snapshot()
        assert health["sync_errors"] == 0
        assert health["mention_only_channels"] >= 1
        assert "chatroom" not in health["observed_empty"]
        assert any(
            "unwatched" in a.lower() and "Quiet Lounge" in a
            for a in health["anomalies"]
        )
        assert any(
            item.get("channel") == "chatroom"
            and item.get("status") == "mention_only"
            and "Quiet Lounge" in item.get("detail", "")
            for item in health["unobserved_or_filtered"]
        )
    finally:
        ChatroomManager.reset_instance()


# ---------------------------------------------------------------------------
# 11. Epistemic Tension Prediction-Error Filtering, Aging & Mirror Clearing
# ---------------------------------------------------------------------------
def test_epistemic_tension_ignores_resolved_and_aged_out_pred_errors(isolated_env):
    ref_now = datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc)
    fresh_ts = (ref_now - timedelta(days=2)).isoformat()
    stale_ts = (ref_now - timedelta(days=10)).isoformat()
    very_old_ts = (ref_now - timedelta(days=26)).isoformat()

    mirrors = {
        "ResolvedExact": {
            "sphere_level": 2,
            "confidence": 0.9,
            "prediction_error_note": "Resolved",
            "updated_at": fresh_ts,
        },
        "ResolvedNone": {
            "sphere_level": 2,
            "confidence": 0.9,
            "prediction_error_note": "none",
            "updated_at": fresh_ts,
        },
        "ResolvedNA": {
            "sphere_level": 2,
            "confidence": 0.9,
            "prediction_error_note": "N/A",
            "updated_at": fresh_ts,
        },
        "ResolvedDash": {
            "sphere_level": 2,
            "confidence": 0.9,
            "prediction_error_note": "-",
            "updated_at": fresh_ts,
        },
        "ResolvedPrefix": {
            "sphere_level": 2,
            "confidence": 0.9,
            "prediction_error_note": "Resolved: clarified in later chat",
            "updated_at": fresh_ts,
        },
        "ClearedPrefix": {
            "sphere_level": 2,
            "confidence": 0.9,
            "prediction_error_note": "Cleared after follow-up check",
            "updated_at": fresh_ts,
        },
        "NoPredErrPrefix": {
            "sphere_level": 2,
            "confidence": 0.9,
            "prediction_error_note": "No prediction error observed.",
            "updated_at": fresh_ts,
        },
        "NoContradictionPrefix": {
            "sphere_level": 2,
            "confidence": 0.9,
            "prediction_error_note": "No contradiction remaining.",
            "updated_at": fresh_ts,
        },
        "AgedOutUpdatedAt": {
            "sphere_level": 2,
            "confidence": 0.9,
            "prediction_error_note": "Expected earlier reply.",
            "updated_at": very_old_ts,
        },
        "AgedOutLastUpdated": {
            "sphere_level": 2,
            "confidence": 0.9,
            "prediction_error_note": "Misread priority last week.",
            "last_updated": stale_ts,
        },
        "AgedOutTimestamp": {
            "sphere_level": 2,
            "confidence": 0.9,
            "prediction_error_note": "Old assumption from 10d ago.",
            "timestamp": stale_ts,
        },
    }

    res_clean = compute_epistemic_tension_dimension(
        mirrors=mirrors,
        now_utc=ref_now,
        pred_error_max_age_days=7.0,
    )
    assert res_clean["pred_errors"] == 0
    assert res_clean["tension_count"] == 0
    assert res_clean["score"] == 0.0
    assert res_clean["band"] == "nominal"

    # Fresh (<7d) and timestamp-less active prediction errors MUST still count
    mirrors["FreshActive"] = {
        "sphere_level": 2,
        "confidence": 0.9,
        "prediction_error_note": "Expected brief reply but received detailed concern.",
        "updated_at": fresh_ts,
    }
    mirrors["NoTimestampActive"] = {
        "sphere_level": 2,
        "confidence": 0.9,
        "prediction_error_note": "Minimal fixture note without timestamp.",
    }
    res_active = compute_epistemic_tension_dimension(
        mirrors=mirrors,
        now_utc=ref_now,
        pred_error_max_age_days=7.0,
    )
    assert res_active["pred_errors"] == 2
    assert res_active["tension_count"] == 2
    assert any("FreshActive" in c for c in res_active["culprits"])
    assert any("NoTimestampActive" in c for c in res_active["culprits"])

    # Tighter max_age_days (1.0d) ages out the 2-day-old FreshActive note while keeping timestamp-less
    res_tight = compute_epistemic_tension_dimension(
        mirrors=mirrors,
        now_utc=ref_now,
        pred_error_max_age_days=1.0,
    )
    assert res_tight["pred_errors"] == 1
    assert any("NoTimestampActive" in c for c in res_tight["culprits"])


def test_update_mirror_clears_prediction_error_note_and_contradicted_by(isolated_env, tmp_path):
    import threading
    from core.mempalace_manager import MemPalaceManager

    palace_dir = os.path.join(str(tmp_path), "mirror_clear_palace")
    mgr = MemPalaceManager.__new__(MemPalaceManager)
    mgr.palace_path = palace_dir
    os.makedirs(palace_dir, exist_ok=True)
    mgr._cache_lock = threading.RLock()
    mgr._mirrors_cache = None
    mgr._mirrors_mtime = None
    mgr._increment_corpus_revision = lambda: None

    # 1. Seed a mirror with active prediction_error_note and contradicted_by
    created = mgr.update_mirror(
        perspective="Andrew",
        subjective_view="Collaborates closely on v0.4.0.",
        sphere_level=2,
        confidence=0.9,
        prediction_error_note="Misread target release date.",
        contradicted_by=["drawer_123"],
    )
    assert created["entry"]["prediction_error_note"] == "Misread target release date."
    assert created["entry"]["contradicted_by"] == ["drawer_123"]

    # 2. Partial update omitting both (None) preserves them
    preserved = mgr.update_mirror(
        perspective="Andrew",
        ripple_notes="Steady collaboration rhythm.",
    )
    assert preserved["entry"]["prediction_error_note"] == "Misread target release date."
    assert preserved["entry"]["contradicted_by"] == ["drawer_123"]

    # 3. Explicitly passing "" and [] clears both fields cleanly
    cleared = mgr.update_mirror(
        perspective="Andrew",
        prediction_error_note="",
        contradicted_by=[],
    )
    assert cleared["entry"]["prediction_error_note"] == ""
    assert cleared["entry"]["contradicted_by"] == []

    # 4. Reload from disk to confirm atomic persistence & zero epistemic tension
    reloaded = mgr._load_mirrors()
    assert reloaded["Andrew"]["prediction_error_note"] == ""
    assert reloaded["Andrew"]["contradicted_by"] == []
    tension = compute_epistemic_tension_dimension(mirrors=reloaded)
    assert tension["pred_errors"] == 0
    assert tension["contradictions"] == 0
    assert tension["tension_count"] == 0


# ---------------------------------------------------------------------------
# 11. Graph-Size-Invariant Temporal Decay Delta Normalization (Bug 2)
# ---------------------------------------------------------------------------
def test_temporal_decay_delta_large_graph_1m_silent_vs_8h_anomalous(isolated_env, tmp_path):
    """772-edge graph losing 0.504 weight in 1m must stay mild/silent; 8h overnight must be significant/anomalous."""
    from core.interoception import compute_decay_delta_dimension, is_decay_anomalous

    # 1. 772-edge graph, 1m decay with new total_decayable_edges & pre_decay_weight fields
    dim_1m, _ = compute_decay_delta_dimension({
        "elapsed_minutes": 1.0,
        "weakened_edges": 772,
        "pruned_edges": 0,
        "total_weight_lost": 0.504,
        "total_decayable_edges": 772,
        "pre_decay_weight": 393.67,
        "observed_at_wake": False,
    })
    assert dim_1m["score"] < 0.02
    assert dim_1m["band"] == "mild"
    assert is_decay_anomalous(dim_1m) is False

    # 2. Legacy persisted payload (without total_decayable_edges / pre_decay_weight) still stays mild/silent at 1m
    dim_1m_legacy, _ = compute_decay_delta_dimension({
        "elapsed_minutes": 1.0,
        "weakened_edges": 772,
        "pruned_edges": 0,
        "total_weight_lost": 0.504,
        "observed_at_wake": False,
    })
    assert dim_1m_legacy["score"] < 0.02
    assert dim_1m_legacy["band"] == "mild"
    assert is_decay_anomalous(dim_1m_legacy) is False

    # 3. 772-edge graph, 8h overnight decay (40 pruned, 165.0 weight lost) -> significant & anomalous
    dim_8h, _ = compute_decay_delta_dimension({
        "elapsed_minutes": 480.0,
        "weakened_edges": 732,
        "pruned_edges": 40,
        "total_weight_lost": 165.0,
        "total_decayable_edges": 772,
        "pre_decay_weight": 393.67,
        "observed_at_wake": False,
    })
    assert dim_8h["score"] >= 0.45
    assert dim_8h["band"] == "significant"
    assert is_decay_anomalous(dim_8h) is True

    # 4. Small legacy graph (pruned=1, weakened=2, weight_lost=0.45) stays noticeable & anomalous
    dim_small, _ = compute_decay_delta_dimension({
        "elapsed_minutes": 720.0,
        "weakened_edges": 2,
        "pruned_edges": 1,
        "total_weight_lost": 0.45,
        "observed_at_wake": False,
    })
    assert dim_small["band"] == "noticeable"
    assert is_decay_anomalous(dim_small) is True

    # 5. DecayDeltaSummary.from_dict() backward compatibility & apply_decay() populates new fields + clobber guard
    legacy_summary = DecayDeltaSummary.from_dict({
        "elapsed_minutes": 10.0,
        "weakened_edges": 5,
        "pruned_edges": 0,
        "total_weight_lost": 0.05,
        "observed_at_wake": False,
    })
    assert legacy_summary is not None
    assert legacy_summary.total_decayable_edges == 0
    assert legacy_summary.pre_decay_weight == 0.0

    palace_dir = str(tmp_path / "palace_decay_norm")
    layer = MorphologicalMemoryLayer(palace_path=palace_dir, decay_rate=0.002)
    # Seed 50 associative edges (~50.0 pre-decay weight) so sub-minute fractional loss < 0.01
    # even though raw weight_lost > 0.01 (50 * 0.002 * 0.5 = 0.05 > 0.01)
    for i in range(51):
        layer.register_drawer(f"d_{i}", wing="default", room="general")
    for i in range(50):
        layer.record_coactivation([f"d_{i}", f"d_{i+1}"])

    # Run a significant 12h decay first (unobserved)
    big_summary = layer.apply_decay(elapsed_minutes=720.0)
    assert big_summary.total_decayable_edges == 100  # 50 bidirectional pairs
    assert big_summary.pre_decay_weight > 0.0

    # Set last_decay_utc to 30 seconds ago and invoke wall-clock apply_decay() (elapsed_minutes=None)
    # Fractional loss is ~0.001 < 0.01, so the unobserved 12h decay summary must NOT be clobbered!
    thirty_sec_ago = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
    with layer._get_conn() as conn:
        conn.execute(
            "INSERT INTO morpho_meta (key, value) VALUES ('last_decay_utc', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = ?",
            (thirty_sec_ago, thirty_sec_ago),
        )
    submin_summary = layer.apply_decay()
    assert submin_summary.elapsed_minutes < 1.0
    assert submin_summary.total_decayable_edges == 100
    persisted = layer.get_last_decay_delta()
    assert persisted is not None
    assert persisted.elapsed_minutes == pytest.approx(720.0, rel=1e-3)


