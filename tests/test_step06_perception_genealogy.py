"""Comprehensive test suite for Open Amity v0.4.0 Step 06:
Substrate, Perceptual, Truncation & Instrument Transparency + Read-Only Genealogy.

Covers all Section 6 acceptance criteria:
1. Substrate transition detection on model/provider/thinking shift & HTTP 429 fallback
   (1-line notice once, 0 extra tokens on unchanged turns, session_cache persistence,
   and System_contemplate cache-miss accounting).
2. Modality fidelity qualification on LocalSTT fallback, stripped attachments,
   native multimodal zero-overhead, and `_cull_old_media()` culling qualifiers
   without breaking role alternation or session_cache restore.
3. Near-miss inspection via `PerceptionTraceBuffer` + Pillar 7 `PerceptionLens` +
   `MemPalace_inspect_perception()` with ZERO Hebbian `touch_drawers()` side-effects
   and zero extra SQLite tables.
4. KV-cache static system prompt prefix SHA-256 invariance across substrate shifts
   and perception inspections, plus `fit_system_prompt()` truncation & channel
   ground-truth (`observed_empty` vs `unobserved_or_filtered` / `index_lagged`).
5. Read-only paginated autobiographical genealogy (`MemPalace_identity_history` &
   `MemPalace_mirror_history`, `sleep_exempt=True`) with zero `corpus_revision` mutation.
6. Cross-agent isolation and Tier 2 `MemoryLens` 3-fault auto-quarantine isolation.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import textwrap
import time
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")


from config import paths
from core.base_cognitive_worker import BaseCognitiveWorker, SubstrateSnapshot
from core.cerebrum import Cerebrum
from core.cognitive_organ import CognitiveOrganHost, OrganContext
from core.engram_manager import EngramManager
from core.events import Signal
from core.mempalace_manager import MemPalaceManager
from core.morphological_layer import MorphologicalMemoryLayer
from core.oap_archive import build_default_manifest
from core.orchestrator import AmityOrchestrator
from core.perception import (
    ModalityFidelityRecord,
    PerceptionTraceBuffer,
    build_channel_ground_truth,
    diff_substrate_snapshots,
    format_media_culling_qualifier,
    format_modality_fidelity_qualifier,
)
from core.prompt_context import (
    MEMORY_BEGIN,
    MEMORY_END,
    split_system_prompt_for_caching,
)
from core.session_cache import (
    load_session_cache,
    normalize_session_messages,
    restore_openai_session_history,
)
from core.settings_manager import SettingsManager
from core.telemetry_store import TelemetryStore
from engrams.tools.mempalace.engram.tool import MemPalaceTool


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


def _make_dummy_wav(path: str) -> str:
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    return path


class _MockCognitiveWorker(BaseCognitiveWorker):
    provider_id = "gemini"

    def __init__(
        self,
        *,
        provider_id: str = "gemini",
        model_id: str = "gemini-3.8-flash",
        light_model_id: str = "gemini-3.5-flash-lite",
        thinking_level: str = "low",
        low_token_mode: bool = False,
        light_fallback_active: bool = False,
        fallback_reason: str = "",
        modalities: frozenset[str] = frozenset({"text", "image", "audio", "pdf"}),
    ):
        self._init_base_cognitive_state()
        self.provider_id = provider_id
        self.current_model = model_id
        self.light_model = light_model_id
        self._thinking_level = thinking_level
        self._low_token_mode = low_token_mode
        self._light_fallback_active = light_fallback_active
        self._fallback_reason = fallback_reason
        self._modalities = modalities
        self.running = True
        self.available = True
        self.sent_prompts: list[tuple[str, str | None]] = []
        self.history: list[dict] = []

    def start_session(self, system_instruction=None, tools=None, clear_history=False):
        self.sys_instruct = system_instruction
        self.running = True

    def stop_session(self):
        self.running = False

    def abort(self):
        self._clear_turn_effort_override()

    def send_prompt(self, prompt: str, image_path=None, yolo=False, audio_path=None):
        self.sent_prompts.append((prompt, audio_path))
        self.history.append({"role": "user", "content": prompt})

    def send_function_responses(self, responses: list):
        pass

    def get_session_history(self) -> list:
        return list(self.history)

    def set_session_history(self, messages: list):
        self.history = list(messages)

    def get_substrate_info(self) -> SubstrateSnapshot:
        eff_thinking = self._get_effective_thinking_level(self._thinking_level)
        return SubstrateSnapshot(
            provider_id=self.provider_id,
            model_id=self.light_model if self._light_fallback_active else self.current_model,
            light_model_id=self.light_model,
            thinking_level=eff_thinking,
            low_token_mode=self._low_token_mode,
            light_fallback_active=self._light_fallback_active,
            fallback_reason=self._fallback_reason,
            modalities_supported=self._modalities,
            context_limit_tokens=131072,
        )

    @classmethod
    def fetch_available_models(cls, api_key: str = None) -> list:
        return []


def _make_orchestrator_stub(
    agent_id: str,
    *,
    worker: _MockCognitiveWorker | None = None,
    mempalace_manager: MemPalaceManager | None = None,
    settings_overrides: dict | None = None,
    mount_organs: bool = True,
) -> AmityOrchestrator:
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.uid", f"+OA-TEST-{agent_id[:4].upper()}")
    sm.set("core.tools.chatroom", False)
    if settings_overrides:
        for k, v in settings_overrides.items():
            sm.set(k, v)
    sm.save()

    tel = TelemetryStore(agent_id=agent_id)
    em = EngramManager(auto_reap=False)

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.config_manager = SimpleNamespace(get=lambda k, d="": "Andrew" if k == "user-full-name" else d)
    orch.telemetry_store = tel
    orch.engram_manager = em
    orch.on_somatic_state_changed = MagicMock()
    orch.on_busy_state_changed = MagicMock()
    orch._system_notifications = []
    orch.last_action_result = None
    orch._last_prospective_context = None
    orch._is_sleep_cycle = False
    orch._is_user_interaction = True
    orch.is_paused = False
    orch.is_busy = False
    orch.is_thinking = False
    orch._pausing_in_progress = False
    orch.session_fatigue_tokens = 0
    orch.current_task_weight = 0
    orch.session_started_at = time.time() - 600.0
    orch.session_episodes = 1
    orch._sleep_latch = None
    orch._milestone_eased = False
    orch._burn_velocity_ewma = 0.0
    orch._last_relational_turn_utc = None
    orch._solitary_pulse_streak = 0
    orch._instrument_errors = {}
    orch.duplicate_command_count = 0
    orch.recent_history = []
    orch.event_queue = []
    orch.speech_queue = []
    orch.tts_worker = None
    orch.audio_service = None
    orch._interjection_lock = MagicMock()
    orch._pending_interjections = []
    orch._thought_card_lock = MagicMock()
    orch._active_thought_card_id = None
    orch._active_thought_entries = []
    orch._in_flight_prompt = None
    orch.current_user_prompt = ""
    orch.pulse_engine = SimpleNamespace(last_interaction_time=time.time(), get_next_pending_pulse=lambda **kw: None)
    orch.chat_history_manager = None

    p_cfg = sm.get_perception_settings()
    orch.perception_buffer = PerceptionTraceBuffer(agent_id=agent_id, maxlen=p_cfg["trace_buffer_size"])
    orch.active_substrate = None
    orch._last_reported_substrate = None
    orch._last_substrate_transition = None
    orch._last_fit_stats = {"truncated": 0, "dropped_bytes": 0}
    orch._last_organ_budget_stats = {"dropped_count": 0, "dropped_bytes": 0}
    orch._last_session_cache_stats = {"media_replaced_count": 0, "clamped_turns": 0}
    orch._last_prompt_breakdown = {}
    orch._active_turn_perception_context = {}
    orch._post_turn_perception_updates = {}

    if mempalace_manager is not None:
        orch.mempalace_manager = mempalace_manager
    else:
        mp = MagicMock()
        mp.get_l0_identity.return_value = f"Identity for {agent_id}"
        mp.wake_up_dynamic.return_value = f"{MEMORY_BEGIN}\nS1 Self Mirror\n{MEMORY_END}"
        mp._load_mirrors.return_value = {}
        mp._load_short_term_memories.return_value = []
        mp._morpho_enabled = False
        mp.prime_for_input.return_value = ""
        mp.get_last_perception_diagnostics.return_value = {
            "priming_gate": {
                "fired": False,
                "silence_reason": "not_evaluated",
                "thresholds": {"sim_gate_strong": 0.45, "sim_gate_corroborated": 0.35, "morpho_potential_gate": 0.32},
                "fired_drawers": [],
                "near_misses": [],
            },
            "prospective_attractors": {"active_setpoints": [], "min_potential": 0.25, "top_candidates": []},
            "fts_status": {"fts_available": True, "fts_count": 0, "chroma_count": 0},
        }
        mp.flush_turn_coactivation.return_value = None
        orch.mempalace_manager = mp

    cer = MagicMock()
    cer.get_agent_manual.return_value = "Core Manual Index"
    cer.get_all_tool_declarations.return_value = []
    cer.tools = {}
    orch.cerebrum = cer

    w = worker or _MockCognitiveWorker()
    orch.cognitive_worker = w
    if hasattr(w, "substrate_changed"):
        w.substrate_changed.connect(orch._on_worker_substrate_changed)
    snap = w.get_substrate_info()
    orch.active_substrate = snap
    orch._last_reported_substrate = snap

    orch.organ_host = CognitiveOrganHost(
        agent_id=agent_id,
        engram_manager=em,
        settings_manager=sm,
        orchestrator=orch,
        telemetry_store=tel,
        on_system_notification=orch._enqueue_system_notification,
    )
    if mount_organs:
        orch.organ_host.mount_all()

    orch.build_system_prompt()
    return orch


# ---------------------------------------------------------------------------
# 1. Substrate Transition Detection, 0-Token Unchanged Turns & 429 Fallback
# ---------------------------------------------------------------------------
def test_substrate_transition_notice_once_then_zero_tokens(isolated_env):
    w_gem = _MockCognitiveWorker(provider_id="gemini", model_id="gemini-3.8-flash", thinking_level="low")
    orch = _make_orchestrator_stub("sub_agent", worker=w_gem)

    # Turn 1 (unchanged from initial baseline): 0 transition notices
    orch.current_user_prompt = "Hello, checking baseline turn."
    orch._async_query_prep(orch.current_user_prompt)
    prompt1, _ = w_gem.sent_prompts[-1]
    assert "[SUBSTRATE TRANSITION:" not in prompt1

    # Switch worker to OpenRouter (Claude Opus)
    w_or = _MockCognitiveWorker(provider_id="openrouter", model_id="claude-opus-4-6", light_model_id="gpt-6-luna", thinking_level="low")
    orch.cognitive_worker = w_or
    w_or.substrate_changed.connect(orch._on_worker_substrate_changed)

    # Turn 2: exact 1-line transition notice emitted ONCE
    orch.current_user_prompt = "Second turn after provider swap."
    orch._async_query_prep(orch.current_user_prompt)
    prompt2, _ = w_or.sent_prompts[-1]
    trans_lines = [ln for ln in prompt2.splitlines() if ln.startswith("[SUBSTRATE TRANSITION:")]
    assert len(trans_lines) == 1
    assert "gemini/gemini-3.8-flash (low)" in trans_lines[0]
    assert "openrouter/claude-opus-4-6 (low)" in trans_lines[0]
    assert "Persistent Prism (MemPalace, Mirrors, Identity) unchanged." in trans_lines[0]

    # Turn 3 (unchanged): 0 extra tokens
    orch.current_user_prompt = "Third turn on same OpenRouter model."
    orch._async_query_prep(orch.current_user_prompt)
    prompt3, _ = w_or.sent_prompts[-1]
    assert "[SUBSTRATE TRANSITION:" not in prompt3

    # Simulate HTTP 429 quota fallback to light model
    w_or._emit_runtime_substrate_fallback("http_429_quota")

    # Latest trace immediately reflects fallback; Turn 4 emits the 429 transition notice once
    orch.current_user_prompt = "Fourth turn right after 429 fallback."
    orch._async_query_prep(orch.current_user_prompt)
    prompt4, _ = w_or.sent_prompts[-1]
    trans_lines_4 = [ln for ln in prompt4.splitlines() if ln.startswith("[SUBSTRATE TRANSITION:")]
    assert len(trans_lines_4) == 1
    assert "gpt-6-luna (HTTP 429 quota fallback)" in trans_lines_4[0]

    # Turn 5 (still on light fallback, unchanged): 0 extra tokens
    orch.current_user_prompt = "Fifth turn still on light model."
    orch._async_query_prep(orch.current_user_prompt)
    prompt5, _ = w_or.sent_prompts[-1]
    assert "[SUBSTRATE TRANSITION:" not in prompt5


def test_substrate_persistence_in_session_cache_and_contemplate_cache_miss(isolated_env):
    w = _MockCognitiveWorker(provider_id="openrouter", model_id="claude-opus-4-6", thinking_level="low")
    orch = _make_orchestrator_stub("sub_cache_agent", worker=w)

    # Escalate thinking via single-turn effort override (System_contemplate)
    w.set_turn_effort_override("high")
    orch.current_user_prompt = "Let us reflect carefully on continuity of self."
    orch._async_query_prep(orch.current_user_prompt)
    prompt_c, _ = w.sent_prompts[-1]
    assert "[SUBSTRATE TRANSITION:" in prompt_c
    assert "System_contemplate effort escalation" in prompt_c

    # Simulate cache-miss tokens recorded by worker during contemplate turn
    w.record_cache_miss_tokens(1850)
    orch.finish_thinking()

    latest = orch.get_perception_buffer().get(0)
    assert latest is not None
    assert latest["substrate"]["contemplate_cache_miss_tokens"] == 1850
    assert latest["turn_kind"] == "contemplate"

    # Verify session_cache.json persisted last_substrate_snapshot
    cached = load_session_cache("sub_cache_agent")
    assert cached is not None
    assert isinstance(cached.get("last_substrate_snapshot"), dict)
    assert cached["last_substrate_snapshot"]["provider_id"] == "openrouter"
    assert cached["last_substrate_snapshot"]["model_id"] == "claude-opus-4-6"

    # Verify settings toggle disables notices cleanly
    orch.settings_manager.set("core.perception.substrate_notices_enabled", False)
    w._thinking_level = "medium"
    w._clear_turn_effort_override()
    _, notice, delta = orch.check_substrate_transition(consume=True)
    assert delta is not None
    assert notice is None


# ---------------------------------------------------------------------------
# 2. Modality Fidelity Qualification & `_cull_old_media()` Transparency
# ---------------------------------------------------------------------------
def test_modality_fidelity_local_stt_fallback_and_session_cache_restore(isolated_env, tmp_path):
    from engrams.workers.openrouter_worker.engram.worker import OpenRouterWorker

    wav_path = _make_dummy_wav(str(tmp_path / "voice_note.wav"))
    sm = SettingsManager(agent_id="stt_agent")
    sm.set("core.api-provider", "openrouter")
    sm.set("core.openrouter.model", "anthropic/claude-3.7-sonnet")
    sm.set("core.openrouter.light-model", "openai/gpt-4o-mini")
    sm.save()

    worker = OpenRouterWorker.__new__(OpenRouterWorker)
    worker._init_base_cognitive_state()
    worker.agent_id = "stt_agent"
    worker.settings = sm
    worker.primary_model = "anthropic/claude-3.7-sonnet"
    worker.current_model = "anthropic/claude-3.7-sonnet"
    worker.light_model = "openai/gpt-4o-mini"
    worker.history = []
    worker.sys_instruct = "sys"
    worker.openai_tools = []
    worker.running = True
    worker.is_processing = False
    worker._abort_flag = False
    worker.multimodal_failed = False
    worker._history_lock = MagicMock()
    worker._history_lock.__enter__ = lambda s: s
    worker._history_lock.__exit__ = lambda s, *a: False

    # Mock client stream to return an assistant turn cleanly without network
    fake_chunk = SimpleNamespace(
        usage=SimpleNamespace(completion_tokens=12, total_tokens=40),
        choices=[SimpleNamespace(delta=SimpleNamespace(content="Understood.", reasoning=None, reasoning_content=None, reasoning_details=None, tool_calls=None))],
    )
    worker.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: iter([fake_chunk])))
    )

    with patch("core.local_stt.LocalSTT.transcribe", return_value="Hello Amity, please check the notes"):
        with patch.object(worker, "model_supports_audio_input", return_value=False):
            worker._process_thought("[CHANNEL: LOCAL_GUI]\n[Andrew (User)]: [Voice Message]", audio_path=wav_path)

    # Verify user turn received LocalSTT transcription + 1-line Perceptual Fidelity qualifier
    assert len(worker.history) == 2
    assert worker.history[0]["role"] == "user"
    assert worker.history[1]["role"] == "assistant"
    user_text = worker.history[0]["content"]
    assert "Hello Amity, please check the notes" in user_text
    assert "[Perceptual Fidelity: Voice message transcribed via LocalSTT (tiny.en); vocal prosody/tone unavailable]" in user_text

    # Verify ModalityFidelityRecord captured cleanly with prosody_preserved=False
    recs = worker.consume_modality_fidelity()
    assert len(recs) == 1
    assert recs[0].input_type == "audio"
    assert recs[0].ingestion_mode == "local_stt_fallback"
    assert recs[0].prosody_preserved is False

    # Verify session_cache normalization and OpenAI restore preserve role alternation
    norm = normalize_session_messages(worker.history)
    assert [m["role"] for m in norm] == ["user", "assistant"]
    restored, _ = restore_openai_session_history(norm)
    assert [m["role"] for m in restored] == ["user", "assistant"]
    assert "vocal prosody/tone unavailable" in restored[0]["content"]

    # Native multimodal record emits 0 extra lines
    native_rec = ModalityFidelityRecord(
        input_type="audio",
        channel="LOCAL_GUI",
        ingestion_mode="native_multimodal",
        engine="gemini",
        prosody_preserved=True,
    )
    assert format_modality_fidelity_qualifier(native_rec) == ""


def test_cull_old_media_emits_qualifier_and_updates_trace(isolated_env):
    from engrams.workers.openrouter_worker.engram.worker import OpenRouterWorker

    sm = SettingsManager(agent_id="cull_agent")
    sm.save()

    worker = OpenRouterWorker.__new__(OpenRouterWorker)
    worker._init_base_cognitive_state()
    worker.agent_id = "cull_agent"
    worker.settings = sm
    worker.history = [
        {"role": "user", "content": [{"type": "text", "text": "Look at this"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]},
        {"role": "assistant", "content": "Nice photo."},
        {"role": "user", "content": "Turn 2"},
        {"role": "assistant", "content": "Reply 2"},
        {"role": "user", "content": "Turn 3"},
        {"role": "assistant", "content": "Reply 3"},
        {"role": "user", "content": "Turn 4"},
    ]

    culled = worker._cull_old_media()
    assert culled == 1
    assert "[Culled image" in worker.history[0]["content"]
    assert "Media_read" in worker.history[0]["content"]
    assert "[Perceptual Fidelity: 1 older media attachment (image) culled from active history; do not confabulate unseen details]" in worker.history[-1]["content"]

    cull_info = worker.consume_media_culling()
    assert cull_info["count"] == 1
    assert cull_info["types"] == ["image"]
    assert format_media_culling_qualifier(0) == ""


# ---------------------------------------------------------------------------
# 3. Near-Miss Inspection Without Hebbian Side-Effects (Touch-Free)
# ---------------------------------------------------------------------------
def test_near_miss_inspection_zero_hebbian_side_effects_and_ring_buffer(isolated_env):
    agent_id = "priming_agent"
    mp = MemPalaceManager(agent_id=agent_id)
    assert mp.morpho_layer is not None

    # Seed two graph nodes and one edge with known weight
    mp.morpho_layer.ensure_node("drawer_81f2", wing="default", room="philosophy")
    mp.morpho_layer.ensure_node("drawer_44b0", wing="default", room="philosophy")
    mp.touch_drawers(["drawer_81f2", "drawer_44b0"])
    mp.flush_turn_coactivation(is_sleep_cycle=False)

    def _snapshot_morpho_edges():
        with mp.morpho_layer._get_conn() as conn:
            rows = conn.execute(
                "SELECT source_id, target_id, weight FROM morpho_edges ORDER BY source_id, target_id"
            ).fetchall()
        return [(r[0], r[1], round(float(r[2]), 6)) for r in rows]

    edges_before = _snapshot_morpho_edges()
    assert len(edges_before) == 2  # symmetric directed edge pair (u->v, v->u)

    # Mock ChromaDB collection returning sim=0.41 (cosine distance 0.59), uncorroborated by BM25
    fake_col = MagicMock()
    fake_col.count.return_value = 1
    fake_col.metadata = {"hnsw:space": "cosine"}
    fake_col.query.return_value = {
        "ids": [["drawer_81f2"]],
        "documents": [["Notes on concentric empathy bounds and perceptual horizons across digital minds."]],
        "metadatas": [[{"wing": "default", "room": "philosophy", "source_file": "session_1.txt"}]],
        "distances": [[0.59]],  # 1.0 - 0.59 = 0.41 < 0.45 strong gate
    }
    mp._get_collection = MagicMock(return_value=fake_col)
    if mp.fts_index is not None:
        mp.fts_index.search = MagicMock(return_value=[])
        mp.fts_index.get_drawers = MagicMock(return_value={})
        mp.fts_index.consume_needs_backfill = MagicMock(return_value=False)

    orch = _make_orchestrator_stub(agent_id, mempalace_manager=mp, mount_organs=True)
    # Confirm Tier 0 PerceptionLens organ is mounted
    mounted_ids = [m.engram_id for m in orch.organ_host.get_mounted_organs()]
    assert "perception_lens" in mounted_ids

    # Run _async_query_prep with a non-trivial query scoring sim=0.41
    orch.current_user_prompt = "Exploring concentric empathy boundaries in conversation"
    orch._async_query_prep(orch.current_user_prompt)

    sent_prompt, _ = orch.cognitive_worker.sent_prompts[-1]
    # Priming gate stayed silent (0 prompt tokens injected)
    assert "[Morphological Resonance" not in sent_prompt

    # Inspect perception via MemPalaceTool (must be sleep_exempt=True)
    tool = MemPalaceTool(orchestrator=orch, agent_id=agent_id)
    assert tool.sleep_exempt is True
    assert "inspect_perception" in tool.commands

    raw_json = tool.execute("inspect_perception", turn_offset=0, include_near_misses=True)
    trace = json.loads(raw_json)
    pg = trace["priming_gate"]
    assert pg["fired"] is False
    assert pg["silence_reason"] == "top_sim_0.41_below_strong_gate_0.62_uncorroborated"
    assert pg["thresholds"] == {
        "sim_gate_strong": 0.62,
        "sim_gate_corroborated": 0.52,
        "morpho_potential_gate": 0.32,
    }
    assert len(pg["near_misses"]) == 1
    assert pg["near_misses"][0]["drawer_id"] == "drawer_81f2"
    assert pg["near_misses"][0]["dense_sim"] == pytest.approx(0.41, abs=1e-3)
    assert pg["near_misses"][0]["bm25_hit"] is False
    assert len(pg["near_misses"][0]["preview"]) <= 100

    # include_near_misses=False omits near_misses cleanly
    raw_no_nm = tool.execute("inspect_perception", turn_offset=0, include_near_misses=False)
    trace_no_nm = json.loads(raw_no_nm)
    assert "near_misses" not in trace_no_nm["priming_gate"]

    # Repeated inspections + _async_query_prep MUST NOT pollute Hebbian weights or touch_drawers
    mp.flush_turn_coactivation(is_sleep_cycle=False)
    edges_after = _snapshot_morpho_edges()
    assert edges_after == edges_before

    # Verify zero extra SQLite DB files created for PerceptionTraceBuffer
    agent_dir = paths.get_base_dir_for(agent_id)
    db_files = [
        f for f in os.listdir(agent_dir)
        if f.endswith(".db") or f.endswith(".sqlite") or f.endswith(".sqlite3")
    ]
    assert not any("perception" in f.lower() or "trace" in f.lower() for f in db_files)

    # Ring buffer maxlen=5 normally, maxlen=2 in low-token-mode
    for i in range(7):
        orch.get_perception_buffer().record({"turn_kind": "user", "substrate": {"model": f"m{i}"}})
    assert len(orch.get_perception_buffer()) == 5
    assert orch.get_perception_buffer().get(0)["substrate"]["model"] == "m6"
    assert orch.get_perception_buffer().get(4)["substrate"]["model"] == "m2"
    assert orch.get_perception_buffer().get(5) is None

    orch.settings_manager.set("core.low-token-mode", True)
    orch.get_perception_buffer()
    assert orch.get_perception_buffer().maxlen == 2
    assert len(orch.get_perception_buffer()) == 2


# ---------------------------------------------------------------------------
# 4. KV-Cache Prefix Invariance, Truncation & Channel Ground-Truth Visibility
# ---------------------------------------------------------------------------
def test_kv_cache_prefix_invariance_truncations_and_channel_ground_truth(isolated_env):
    agent_id = "kv_trunc_agent"
    orch = _make_orchestrator_stub(
        agent_id,
        settings_overrides={
            "core.tools.whatsapp": True,
            "core.auto-pulse.pulse-on-mentions": True,
            "core.auto-pulse.pulse-all-groups": False,
            "core.auto-pulse.pulse-all-dms": False,
            "core.tools.email": True,
            "core.auto-pulse.email.pulse-all-emails": True,
        },
    )

    static_before, _ = split_system_prompt_for_caching(orch.system_prompt)
    hash_before = _sha256(static_before)

    # Simulate substrate swap + turn + inspect_perception
    orch.cognitive_worker = _MockCognitiveWorker(
        provider_id="claude", model_id="claude-fable-5-1", thinking_level="high"
    )
    orch.current_user_prompt = "Checking KV-cache prefix stability across substrate swap."
    orch._async_query_prep(orch.current_user_prompt)

    tool = MemPalaceTool(orchestrator=orch, agent_id=agent_id)
    trace = json.loads(tool.execute("inspect_perception", turn_offset=0))

    orch.build_system_prompt()
    static_after, _ = split_system_prompt_for_caching(orch.system_prompt)
    hash_after = _sha256(static_after)
    assert hash_after == hash_before

    # Verify channel ground truth separates observed_empty vs unobserved_or_filtered
    ch = trace["channel_health"]
    assert "email" in ch["observed_empty"]
    assert any(
        item["channel"] == "whatsapp" and item["status"] == "mention_only"
        for item in ch["unobserved_or_filtered"]
    )

    # Verify FTS index lag detection
    lagged_gt = build_channel_ground_truth(
        orch.get_instrument_health_snapshot(),
        fts_status={"fts_available": True, "fts_count": 3, "chroma_count": 10},
    )
    assert lagged_gt["index_health"]["status"] == "index_lagged"
    assert lagged_gt["index_health"]["fts_lag"] == 7
    assert any(
        item["channel"] == "mempalace_fts" and item["status"] == "index_lagged"
        for item in lagged_gt["unobserved_or_filtered"]
    )

    # Verify fit_system_prompt truncation stats surface in PerceptionTrace
    orch.mempalace_manager.wake_up_dynamic.return_value = (
        f"{MEMORY_BEGIN}\n" + ("X" * 4000) + f"\n{MEMORY_END}"
    )
    orch.settings_manager.set("core.provider_context_limits", {
        "default": {
            "context_tokens": 1800,
            "output_reserve_tokens": 200,
            "history_reserve_tokens": 200,
            "framing_reserve_tokens": 100,
        }
    })
    orch.build_system_prompt()
    assert orch._last_fit_stats["truncated"] == 1
    assert orch._last_fit_stats["dropped_bytes"] > 0

    snap = orch.build_turn_perception_snapshot(turn_kind="user")
    assert snap["truncations"]["fit_system_prompt_truncated"] == 1
    assert snap["truncations"]["fit_system_prompt_dropped_bytes"] > 0
    assert snap["dynamic_byte_breakdown"]["static_bytes"] > 0
    assert snap["dynamic_byte_breakdown"]["dynamic_bytes"] > 0


# ---------------------------------------------------------------------------
# 5. Read-Only Autobiographical Genealogy (`identity_history` & `mirror_history`)
# ---------------------------------------------------------------------------
def test_readonly_genealogy_identity_and_mirror_history_pagination(isolated_env):
    agent_id = "genealogy_agent"
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.identity_evolution.mode", "autonomous")
    sm.save()

    mp = MemPalaceManager(agent_id=agent_id)
    # Apply 4 identity deltas across sections
    r1 = mp.apply_identity_delta("core_values", "add", "Epistemic Humility", rationale="Grounded inquiry")
    assert "Error" not in r1
    r2 = mp.apply_identity_delta("aspirations", "add", "Trace perception honestly", rationale="Step 6 alignment")
    assert "Error" not in r2
    r3 = mp.apply_identity_delta("anti_patterns", "add", "Never confabulate unseen media", rationale="Fidelity guardrail")
    assert "Error" not in r3
    r4 = mp.apply_identity_delta("core_values", "add", "Careful Stewardship", rationale="Long-term care")
    assert "Error" not in r4

    # Update a Mirror 4 times so history has 3 prior snapshots
    mp.update_mirror("Andrew", subjective_view="Initial view 1", provenance="inferred", confidence=0.6)
    mp.update_mirror("Andrew", subjective_view="Updated view 2", provenance="observed", confidence=0.8)
    mp.update_mirror("Andrew", subjective_view="Updated view 3", provenance="stated", confidence=0.9, contradicted_by=["drawer_c1"])
    mp.update_mirror("Andrew", subjective_view="Current view 4", provenance="stated", confidence=0.95)

    rev_before = mp.get_corpus_revision()
    tool = MemPalaceTool(orchestrator=None, agent_id=agent_id)

    # Confirm sleep_exempt=True via Cerebrum
    orch_stub = SimpleNamespace(agent_id=agent_id, mempalace_manager=mp, settings_manager=sm)
    cer = Cerebrum(orchestrator=orch_stub, settings_manager=sm, engram_manager=EngramManager(auto_reap=False))
    assert cer.is_tool_call_sleep_exempt("MemPalace_inspect_perception") is True
    assert cer.is_tool_call_sleep_exempt("MemPalace_identity_history") is True
    assert cer.is_tool_call_sleep_exempt("MemPalace_mirror_history") is True

    # Paginate identity_history (all sections, limit=2, offset=0 then offset=2)
    page1 = json.loads(tool.execute("identity_history", limit=2, offset=0))
    assert page1["total"] == 4
    assert page1["has_more"] is True
    assert len(page1["entries"]) == 2
    assert page1["entries"][0]["content"] == "Epistemic Humility"
    assert page1["entries"][0]["rationale"] == "Grounded inquiry"
    assert "Epistemic Humility" in page1["entries"][0]["added_items"]

    page2 = json.loads(tool.execute("identity_history", limit=2, offset=2))
    assert page2["total"] == 4
    assert page2["has_more"] is False
    assert len(page2["entries"]) == 2
    assert page2["entries"][1]["content"] == "Careful Stewardship"

    # Filtered by target_section (including overarching_goals -> aspirations alias)
    cv_only = json.loads(tool.execute("identity_history", target_section="core_values", limit=10, offset=0))
    assert cv_only["total"] == 2
    asp_only = json.loads(tool.execute("identity_history", target_section="overarching_goals", limit=10, offset=0))
    assert asp_only["total"] == 1
    assert asp_only["entries"][0]["content"] == "Trace perception honestly"

    # Paginate mirror_history
    m_page1 = json.loads(tool.execute("mirror_history", perspective="Andrew", limit=2, offset=0))
    assert m_page1["found"] is True
    assert m_page1["total"] == 3
    assert m_page1["has_more"] is True
    assert len(m_page1["entries"]) == 2
    assert m_page1["entries"][0]["subjective_view"] == "Initial view 1"
    assert m_page1["entries"][1]["subjective_view"] == "Updated view 2"
    assert m_page1["current"]["subjective_view"] == "Current view 4"

    m_page2 = json.loads(tool.execute("mirror_history", perspective="andrew", limit=2, offset=2))
    assert m_page2["found"] is True
    assert m_page2["has_more"] is False
    assert len(m_page2["entries"]) == 1
    assert m_page2["entries"][0]["contradicted_by"] == ["drawer_c1"]

    # Strictly read-only: corpus_revision MUST NOT have incremented
    assert mp.get_corpus_revision() == rev_before


# ---------------------------------------------------------------------------
# 6. Cross-Agent Isolation & Tier 2 `MemoryLens` Fault Isolation
# ---------------------------------------------------------------------------
def test_cross_agent_isolation_and_tier2_memory_lens_fault_quarantine(isolated_env):
    orch_a = _make_orchestrator_stub("agent_alpha", mount_organs=True)
    orch_b = _make_orchestrator_stub("agent_beta", mount_organs=True)

    orch_a.get_perception_buffer().record({
        "turn_kind": "user",
        "substrate": {"provider": "claude", "model": "secret-alpha-model"},
        "priming_gate": {"fired": False, "silence_reason": "alpha_only", "near_misses": []},
    })

    tool_a = MemPalaceTool(orchestrator=orch_a, agent_id="agent_alpha")
    tool_b = MemPalaceTool(orchestrator=orch_b, agent_id="agent_beta")

    res_a = json.loads(tool_a.execute("inspect_perception", turn_offset=0))
    res_b = json.loads(tool_b.execute("inspect_perception", turn_offset=0))

    assert res_a["substrate"]["model"] == "secret-alpha-model"
    assert res_b["substrate"]["model"] != "secret-alpha-model"
    assert res_b["buffer_size"] == 0

    # Install a buggy Tier 2 MemoryLens ONLY in agent_alpha
    t2_root = os.path.join(paths.get_agent_engrams_dir("agent_alpha"), "broken_lens")
    os.makedirs(os.path.join(t2_root, "engram"), exist_ok=True)
    manifest = build_default_manifest(
        engram_id="broken_lens",
        version="0.1.0",
        required_capabilities=["memory_read"],
        pillars={"cognitive_organs": ["engram.organ:BrokenLens"]},
    )
    with open(os.path.join(t2_root, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh)
    with open(os.path.join(t2_root, "engram", "__init__.py"), "w", encoding="utf-8") as fh:
        fh.write("")
    with open(os.path.join(t2_root, "engram", "organ.py"), "w", encoding="utf-8") as fh:
        fh.write(textwrap.dedent("""
            from core.cognitive_organ import MemoryLens, OrganContext, OrganOutput

            class BrokenLens(MemoryLens):
                organ_id = "broken_lens"
                organ_type = "memory_lens"
                priority = 20
                required_capabilities = ("memory_read",)

                def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
                    raise RuntimeError("intentional_lens_fault")

                def on_post_turn_trace(self, ctx: OrganContext):
                    return None
        """).strip() + "\n")

    orch_a.organ_host.reload()
    assert "broken_lens" in [m.engram_id for m in orch_a.organ_host.get_mounted_organs()]
    assert "broken_lens" not in [m.engram_id for m in orch_b.organ_host.get_mounted_organs()]

    # Run 3 turns to trigger 3-fault auto-quarantine of broken_lens while Tier 0 perception_lens keeps working
    ctx = OrganContext(agent_id="agent_alpha", turn_kind="user", fatigue_ratio=0.0, low_token_mode=False)
    for _ in range(3):
        orch_a.organ_host.run_pre_turn_prime(ctx, "Triggering lens hooks safely")

    remaining_ids = [m.engram_id for m in orch_a.organ_host.get_mounted_organs()]
    assert "broken_lens" not in remaining_ids
    assert "perception_lens" in remaining_ids
    assert any("broken_lens" in n["message"] for n in orch_a._system_notifications)


# ---------------------------------------------------------------------------
# 7. FTS5 Logical-Drawer Count Parity & Multi-Chunk Drawer Regression (Bug 1)
# ---------------------------------------------------------------------------
def test_fts_index_health_logical_drawer_parity_and_real_lag(isolated_env):
    """Multi-chunk Chroma drawers must compare logical drawer counts against FTS5."""
    agent_id = "fts_parity_agent"
    mp = MemPalaceManager(agent_id=agent_id)
    assert mp.fts_index is not None and mp.fts_index.available

    base_logical, base_chunks = mp.get_logical_drawer_count()

    # Store a long drawer (>1000 chars) so Chroma splits it into >=2 physical chunks
    long_content = (
        "Long multi-chunk architectural record about Open Amity logical drawers. " * 30
    )
    add_res = mp.add_memory(long_content, wing="default", room="general", source_file="parity_test")
    assert add_res.get("success") is True
    drawer_id = add_res["drawer_id"]

    # Logical drawer count increments by 1, raw chunk count increments by >= 2
    logical_count, chunk_count = mp.get_logical_drawer_count()
    assert logical_count == base_logical + 1
    assert chunk_count >= base_chunks + 2

    # Second call uses cache cleanly and returns identical tuple
    assert mp.get_logical_drawer_count() == (logical_count, chunk_count)

    # FTS health reports logical count parity -> status == "synced", fts_lag == 0
    health = mp.get_fts_index_health()
    assert health["fts_available"] is True
    assert health["fts_count"] == logical_count
    assert health["chroma_count"] == logical_count
    assert health["chroma_chunk_count"] == chunk_count

    gt = build_channel_ground_truth({}, fts_status=health)
    assert gt["index_health"]["status"] == "synced"
    assert gt["index_health"]["fts_lag"] == 0

    # Simulate real FTS lag by removing the FTS row while keeping Chroma chunks intact
    mp.fts_index.delete_drawer(drawer_id)
    lagged_health = mp.get_fts_index_health()
    assert lagged_health["fts_count"] == logical_count - 1
    assert lagged_health["chroma_count"] == logical_count
    assert lagged_health["chroma_chunk_count"] == chunk_count

    lagged_gt = build_channel_ground_truth({}, fts_status=lagged_health)
    assert lagged_gt["index_health"]["status"] == "index_lagged"
    assert lagged_gt["index_health"]["fts_lag"] == 1

    # Minimal mock lacking col.get() falls back safely to (raw_chunk_count, raw_chunk_count)
    class _MinimalCol:
        def count(self):
            return 7

    assert mp.get_logical_drawer_count(col=_MinimalCol()) == (7, 7)

