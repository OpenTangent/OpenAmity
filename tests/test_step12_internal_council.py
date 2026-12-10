"""Step 12 Tests — Cross-Substrate Internal Council Polyphony & Endogenous Effort Polish.

100% offline, deterministic, loopback-guarded tests in `tmp_path` verifying:
1. Single-turn effort escalation (`System_contemplate`), `contemplate_max_depth`, auto-revert
   (including after worker exception & `stop_all_processing()`), and non-PII telemetry.
2. Fatigue, low-token-mode, rolling household budget (`conserve`/`cap_reached`), `council_enabled`,
   and sleep-cycle guards blocking `Council_convene` with zero stance execution.
3. Zero side-effect tool exposure (`tools=[]`), zero raw `chat_history.db` / sibling leakage,
   bounded InquiryLedger brief assembly, and `depth = 1` recursion cap rejecting nested councils.
4. Honest total-token fatigue billing (`prompt + completion + reasoning` -> `add_fatigue()` ->
   `somatic_state.json`), hanging/crashing stance timeout isolation without deadlocking or
   corrupting `session_cache.json`, and cooperative abort via `stop_all_processing()`.
5. Cross-substrate attribution via mocked `OpenRouterWorker.run_ephemeral_deliberation`
   reporting distinct `SubstrateSnapshot` model slugs and `<= 1200`-char briefs without
   mutating parent primary model or history; safe homogeneous fallback when disabled.
6. Sovereign synthesis (no majority voting), bounded transient dissent ring buffer (max 10)
   feeding automatically into Step 11 `ShadowMirrorAudit`, KV-cache `static_prefix` invariance,
   capability-scoped facade invariant, Tier 0 discovery (45 built-ins), dynamic `"council"`
   manual topic, and strictly non-PII `telemetry.db` `deliberation_events`.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")

from config import paths
from core.cerebrum import Cerebrum, create_engram_facade
from core.chat_history_manager import ChatHistoryManager
from core.cognitive_organ import CognitiveOrganHost, OrganContext
from core.engram_manager import EngramManager
from core.inquiry_ledger import InquiryLedgerManager
from core.internal_council import (
    DEFAULT_COUNCIL_STANCES,
    MAX_STANCE_BRIEF_CHARS,
    check_council_eligibility,
    run_internal_council,
)
from core.mempalace_manager import MemPalaceManager
from core.orchestrator import AmityOrchestrator
from core.prompt_context import split_system_prompt_for_caching
from core.runtime_governance import EngramTier
from core.settings_manager import SettingsManager
from core.telemetry_store import TelemetryStore
from tools.council_tool import CouncilTool as ShimCouncilTool


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    data_dir = tmp_path / "xdg_data"
    cache_dir = tmp_path / "xdg_cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("XDG_DATA_HOME", str(data_dir))
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_dir))
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: str(data_dir / "OpenAmity"))
    monkeypatch.setattr(paths, "get_app_cache_dir", lambda: str(cache_dir / "OpenAmity"))

    SettingsManager._instances.clear()
    ChatHistoryManager._instances.clear()
    yield tmp_path
    SettingsManager._instances.clear()
    ChatHistoryManager._instances.clear()


def _make_settings(agent_id: str, overrides: dict | None = None) -> SettingsManager:
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.first-run", False)
    sm.set("core.low-token-mode", False)
    sm.set("core.agent.name", "AmityTest")
    sm.set("core.agent.uid", "+OA-CNCL-0001")
    sm.set("core.agent.core-values", [
        "Honesty over comfort (Never invent unseen evidence or flatter the user)",
        "Relational respect (Honor epistemic boundaries across S2..S10)",
    ])
    sm.set("core.somatic.token-usage-limit", 100000)
    if overrides:
        for k, v in overrides.items():
            sm.set(k, v)
    sm.save()
    return sm


def _make_orchestrator_stub(
    agent_id: str,
    sm: SettingsManager,
    *,
    worker=None,
    with_organ_host: bool = True,
) -> AmityOrchestrator:
    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.telemetry_store = TelemetryStore(agent_id)
    orch.mempalace_manager = MemPalaceManager(agent_id=agent_id)
    orch.engram_manager = EngramManager(auto_reap=False)
    orch.session_fatigue_tokens = 0
    orch.current_task_weight = 0
    orch.session_episodes = 0
    orch.session_started_at = time.time()
    orch._is_sleep_cycle = False
    orch._is_user_interaction = True
    orch.is_paused = False
    orch.is_busy = False
    orch.is_thinking = False
    orch.event_queue = []
    orch.speech_queue = []
    orch._pending_interjections = []
    orch._interjection_lock = threading.Lock()
    orch._council_lock = threading.RLock()
    orch._active_council_cancel_event = None
    orch._recent_council_dissents = []
    orch._burn_velocity_ewma = 0.0
    orch.audio_service = None
    orch.tts_worker = None
    orch.pulse_engine = None
    orch.on_busy_state_changed = SimpleNamespace(emit=lambda *a, **kw: None)
    orch.cognitive_worker = worker
    orch.stop_speech = lambda **kw: None
    orch._collapse_active_thought_card = lambda: None
    orch.save_session_state = lambda: None

    if with_organ_host:
        orch.organ_host = CognitiveOrganHost(
            agent_id=agent_id,
            engram_manager=orch.engram_manager,
            settings_manager=sm,
            orchestrator=orch,
            telemetry_store=orch.telemetry_store,
        )
        orch.organ_host.mount_all()
    else:
        orch.organ_host = None

    orch.cerebrum = Cerebrum(
        orchestrator=orch,
        settings_manager=sm,
        engram_manager=orch.engram_manager,
        agent_id=agent_id,
    )
    return orch


# ---------------------------------------------------------------------------
# 1. Single-Turn Effort Escalation, contemplate_max_depth & Auto-Revert
# ---------------------------------------------------------------------------

def test_system_contemplate_max_depth_auto_revert_and_telemetry(isolated_env, monkeypatch, caplog):
    from core.openrouter_worker import OpenRouterWorker
    import core.openrouter_worker as ow_mod
    from tools.system_tool import SystemTool

    agent_id = "step12_contemplate_agent"
    sm = _make_settings(agent_id, {
        "core.deliberation.contemplate_max_depth": "medium",
    })
    sm.set_env("OPENROUTER_API_KEY", "sk-or-test")

    call_state = {"fail": False}
    fake_client = MagicMock()

    def _fake_create(**kwargs):
        if call_state["fail"]:
            raise RuntimeError("simulated upstream failure")
        chunk = MagicMock()
        chunk.usage = MagicMock(completion_tokens=120, total_tokens=200)
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta = MagicMock(content="contemplated output", reasoning_content="thought", tool_calls=None)
        return [chunk]

    fake_client.chat.completions.create.side_effect = _fake_create
    monkeypatch.setattr(ow_mod, "openai", SimpleNamespace(OpenAI=lambda **kw: fake_client))

    worker = OpenRouterWorker(agent_id=agent_id)
    worker.start_session("sys", tools=[])
    orch = _make_orchestrator_stub(agent_id, sm, worker=worker, with_organ_host=False)
    sys_tool = SystemTool(orchestrator=orch)

    # 1. contemplate_max_depth="medium" clamps requested "high" and "max" to "medium"
    with caplog.at_level(logging.INFO, logger="tool.System"):
        res_clamped = sys_tool.execute("contemplate", depth="high", focus="value collision")
    assert "clamped from 'high' to 'medium'" in res_clamped
    assert "contemplate_max_depth" in res_clamped
    assert worker.get_turn_effort_override() == "medium"
    assert any("[Contemplate escalated:" in rec.message for rec in caplog.records)

    # 2. Lift contemplate_max_depth to "max" -> "high" escalates for 1 turn and auto-reverts after execution
    sm.set("core.deliberation.contemplate_max_depth", "max")
    res_high = sys_tool.execute("contemplate", depth="high", focus="deep ethics check")
    assert "escalated to 'high'" in res_high
    assert worker.get_turn_effort_override() == "high"
    worker._process_thought(prompt="Proceed")
    assert worker.get_turn_effort_override() is None

    # 3. Auto-reverts cleanly after simulated worker exception
    sys_tool.execute("contemplate", depth="max", focus="exception resilience")
    assert worker.get_turn_effort_override() == "max"
    call_state["fail"] = True
    worker._process_thought(prompt="Trigger error")
    assert worker.get_turn_effort_override() is None
    call_state["fail"] = False

    # 4. Auto-reverts cleanly on user stop_all_processing() even before next turn runs
    sys_tool.execute("contemplate", depth="high", focus="user stop check")
    assert worker.get_turn_effort_override() == "high"
    orch.stop_all_processing()
    assert worker.get_turn_effort_override() is None

    # 5. Verify strictly non-PII deliberation_events rows recorded in telemetry.db
    delib_summary = orch.telemetry_store.get_deliberation_summary()
    assert delib_summary["count"] == 4
    assert delib_summary["contemplate_count"] == 4
    assert delib_summary["council_count"] == 0
    with sqlite3.connect(orch.telemetry_store.db_path) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(deliberation_events)").fetchall()}
        assert cols == {
            "id", "ts", "day_utc", "kind", "effort_depth",
            "stance_count", "tokens_spent", "cross_model_used",
            "elapsed_ms", "aborted", "skipped_reason",
        }
        # Confirm focus strings / PII never appear in deliberation_events
        rows_dump = str(conn.execute("SELECT * FROM deliberation_events").fetchall())
        assert "value collision" not in rows_dump
        assert "deep ethics check" not in rows_dump


# ---------------------------------------------------------------------------
# 2. Fatigue, Low-Token, Household Budget, Disabled & Sleep Guards
# ---------------------------------------------------------------------------

def test_council_preflight_guards_block_with_zero_execution(isolated_env):
    agent_id = "step12_guards_agent"
    sm = _make_settings(agent_id)
    orch = _make_orchestrator_stub(agent_id, sm, worker=None, with_organ_host=False)

    executed = {"count": 0}

    def _counting_runner(**kwargs):
        executed["count"] += 1
        return {"text": "should not run", "tokens": 50, "model": "stub"}

    # A. low-token-mode=True blocks
    sm.set("core.low-token-mode", True)
    res_ltm = orch.convene_council("Test low token", stance_runner=_counting_runner)
    assert res_ltm["skipped_reason"] == "low_token_mode"
    assert "low-token-mode" in res_ltm["formatted_output"].lower()
    assert executed["count"] == 0
    sm.set("core.low-token-mode", False)

    # B. fatigue >= 0.70 blocks
    orch.session_fatigue_tokens = 72000  # 72% of 100,000
    res_fat = orch.convene_council("Test high fatigue", stance_runner=_counting_runner)
    assert res_fat["skipped_reason"] == "fatigue_cutoff"
    assert "72%" in res_fat["formatted_output"]
    assert executed["count"] == 0
    orch.session_fatigue_tokens = 0

    # C. Rolling household budget posture 'conserve' and 'cap_reached' block even at 0% fatigue
    sm.set("core.budget.rolling_weekly_token_cap", 100000)
    orch.telemetry_store.record_token_consumption(tokens=85000, turn_kind="user")
    assert orch.get_household_budget_posture() == "conserve"
    res_cons = orch.convene_council("Test conserve budget", stance_runner=_counting_runner)
    assert res_cons["skipped_reason"] == "budget_posture"
    assert "conserve" in res_cons["formatted_output"]
    assert executed["count"] == 0

    orch.telemetry_store.record_token_consumption(tokens=20000, turn_kind="user")
    assert orch.get_household_budget_posture() == "cap_reached"
    res_cap = orch.convene_council("Test cap reached", stance_runner=_counting_runner)
    assert res_cap["skipped_reason"] == "budget_posture"
    assert "cap_reached" in res_cap["formatted_output"]
    assert executed["count"] == 0
    sm.set("core.budget.rolling_weekly_token_cap", 0)

    # D. council_enabled=False blocks
    sm.set("core.deliberation.council_enabled", False)
    res_dis = orch.convene_council("Test disabled", stance_runner=_counting_runner)
    assert res_dis["skipped_reason"] == "disabled"
    assert "disabled" in res_dis["formatted_output"].lower()
    assert executed["count"] == 0
    sm.set("core.deliberation.council_enabled", True)

    # E. _is_sleep_cycle=True blocks both directly and through Cerebrum sleep_exempt=False gate
    orch._is_sleep_cycle = True
    res_sleep = orch.convene_council("Test sleep", stance_runner=_counting_runner)
    assert res_sleep["skipped_reason"] == "sleep_cycle"
    assert executed["count"] == 0

    cer_sleep_out = orch.cerebrum.execute_tool_call("Council_convene", {"topic": "sleep test"})
    assert "disabled during Sleep Cycle" in cer_sleep_out
    assert orch.cerebrum.is_tool_call_sleep_exempt("Council_convene") is False
    orch._is_sleep_cycle = False


# ---------------------------------------------------------------------------
# 3. Zero Side-Effect Tools, No Chat/Sibling Leakage & Depth=1 Recursion Cap
# ---------------------------------------------------------------------------

def test_zero_side_effect_tools_bounded_brief_and_recursion_cap(isolated_env):
    agent_id = "step12_isolation_agent"
    sibling_id = "step12_sibling_secret_agent"
    sm = _make_settings(agent_id)
    _make_settings(sibling_id)

    # Seed private 1-on-1 chat history and sibling data that MUST NEVER enter Council briefs
    chat_self = ChatHistoryManager(agent_id=agent_id)
    chat_self.add_message("User", "PRIVATE_CHAT_SECRET_TOKEN_9911")
    chat_sib = ChatHistoryManager(agent_id=sibling_id)
    chat_sib.add_message("User", "SIBLING_AGENT_SECRET_TOKEN_8822")

    # Seed an InquiryLedger item that SHOULD appear bounded in the brief when inquiry_id is passed
    ledger = InquiryLedgerManager(agent_id=agent_id, settings_manager=sm)
    inq = ledger.open_inquiry(
        question="Should I disclose uncertainty proactively to the household?",
        domain="ethics",
        sphere_level=3,
        working_theses=["Proactive disclosure preserves trust."],
        falsifiers=["If disclosure breaches third-party epistemic_boundary."],
    )

    orch = _make_orchestrator_stub(agent_id, sm, worker=None)

    captured_calls = []
    nested_result_box = {}

    def _inspecting_runner(**kwargs):
        captured_calls.append(dict(kwargs))
        # Attempt illegal nested Council_convene from inside stance thread (must be rejected at depth=1!)
        if kwargs["stance"].stance_id == "falsifier_steelman_against":
            nested_res = run_internal_council(
                "Illegal nested council attempt",
                settings_manager=sm,
                stance_runner=lambda **kw: {"text": "SHOULD NOT RUN", "tokens": 999},
            )
            nested_result_box["res"] = nested_res
        return {
            "text": f"Concrete audit from {kwargs['stance'].label}: potential boundary risk if assumptions go unverified.",
            "prompt_tokens": 40,
            "completion_tokens": 30,
            "reasoning_tokens": 10,
            "model": "test/model-a",
            "provider": "openrouter",
        }

    res = orch.convene_council(
        "Evaluating disclosure trade-off",
        inquiry_id=inq["id"],
        stance_runner=_inspecting_runner,
    )

    assert res["skipped_reason"] == ""
    assert len(captured_calls) == 3

    # Verify structural epistemic stances (not theatrical character personas)
    stance_ids = {c["stance"].stance_id for c in captured_calls}
    assert stance_ids == {s.stance_id for s in DEFAULT_COUNCIL_STANCES}

    # Verify ZERO side-effect tools passed to every stance
    forbidden_tools = (
        "Speaker_", "Terminal_", "Browser_", "WhatsApp_", "Email_",
        "Mastodon_", "Moltbook_", "MemPalace_", "Trajectory_", "Council_convene",
    )
    for call in captured_calls:
        assert call["tools"] == []
        user_p = call["user_prompt"]
        # Inquiry excerpt included, raw chat_history & sibling secrets strictly excluded
        assert inq["id"] in user_p
        assert "Proactive disclosure preserves trust" in user_p
        assert "PRIVATE_CHAT_SECRET_TOKEN_9911" not in user_p
        assert "SIBLING_AGENT_SECRET_TOKEN_8822" not in user_p
        for bad_tool in forbidden_tools:
            assert bad_tool not in str(call["tools"])

    # Verify nested Council_convene was rejected via depth=1 recursion cap
    assert "res" in nested_result_box
    assert nested_result_box["res"].skipped_reason == "recursion_blocked"
    assert "recursion cap" in nested_result_box["res"].formatted_output.lower()
    assert nested_result_box["res"].total_tokens == 0


# ---------------------------------------------------------------------------
# 4. Honest Fatigue Billing, Timeout Isolation & User-Stop Cooperative Abort
# ---------------------------------------------------------------------------

def test_honest_fatigue_billing_timeout_isolation_and_user_stop_abort(isolated_env):
    agent_id = "step12_billing_timeout_agent"
    sm = _make_settings(agent_id)
    orch = _make_orchestrator_stub(agent_id, sm, worker=None)

    # Create a clean session_cache.json on disk to confirm zero corruption across errors/timeouts
    cache_path = os.path.join(paths.get_base_dir_for(agent_id), "session_cache.json")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    initial_cache = {"messages": [{"role": "user", "content": "hello"}], "fatigue_tokens": 0}
    with open(cache_path, "w", encoding="utf-8") as fh:
        json.dump(initial_cache, fh)

    # A. Exact prompt + completion + reasoning billing -> add_fatigue() -> somatic_state.json
    def _billed_runner(**kwargs):
        return {
            "text": f"Objection from {kwargs['stance'].stance_id}: unverified premise requires falsifier check.",
            "prompt_tokens": 110,
            "completion_tokens": 90,
            "reasoning_tokens": 50,  # 250 tokens per stance * 3 stances = 750 total
            "model": "test/model-std",
            "provider": "openrouter",
        }

    res_ok = orch.convene_council("Billing accuracy check", stance_runner=_billed_runner)
    assert res_ok["total_tokens"] == 750
    assert orch.session_fatigue_tokens == 750

    somatic_path = os.path.join(paths.get_base_dir_for(agent_id), "somatic_state.json")
    assert os.path.isfile(somatic_path)
    with open(somatic_path, "r", encoding="utf-8") as fh:
        somatic = json.load(fh)
    assert somatic["session_fatigue_tokens"] == 750

    # B. Hanging stance + crashing stance: times out cleanly without deadlocking, bills completed stance!
    release_hang = threading.Event()

    def _mixed_fault_runner(**kwargs):
        sid = kwargs["stance"].stance_id
        if sid == "falsifier_steelman_against":
            return {
                "text": "Fast stance completed cleanly with objection: premature certainty risk.",
                "prompt_tokens": 60,
                "completion_tokens": 40,
                "reasoning_tokens": 20,  # 120 tokens
                "model": "test/model-fast",
            }
        if sid == "outer_sphere_ripple_check":
            raise RuntimeError("simulated provider crash")
        # Hanging stance: wait until timeout or release
        release_hang.wait(timeout=5.0)
        return {"text": "late", "tokens": 999}

    t0 = time.monotonic()
    res_fault = orch.convene_council(
        "Timeout and crash isolation test",
        timeout_s=0.18,
        stance_runner=_mixed_fault_runner,
    )
    elapsed = time.monotonic() - t0
    release_hang.set()

    assert elapsed < 1.5  # Did NOT deadlock waiting for 5s hang!
    assert res_fault["total_tokens"] == 120
    assert orch.session_fatigue_tokens == 750 + 120
    by_id = {s["stance_id"]: s for s in res_fault["stances"]}
    assert by_id["falsifier_steelman_against"]["error"] == ""
    assert "simulated provider crash" in by_id["outer_sphere_ripple_check"]["error"]
    assert by_id["evidence_constraint_auditor"]["timed_out"] is True

    # Confirm session_cache.json remains valid JSON and uncorrupted
    with open(cache_path, "r", encoding="utf-8") as fh:
        assert json.load(fh) == initial_cache

    # C. Cooperative abort via AmityOrchestrator.stop_all_processing()
    started_ev = threading.Event()

    def _abortable_runner(**kwargs):
        started_ev.set()
        cancel_ev = kwargs["cancel_event"]
        cancel_ev.wait(timeout=5.0)
        return {"text": "", "tokens": 0, "error": "aborted"}

    result_holder = {}

    def _run_in_bg():
        result_holder["res"] = orch.convene_council(
            "Abortable deliberation",
            timeout_s=5.0,
            stance_runner=_abortable_runner,
        )

    bg = threading.Thread(target=_run_in_bg, daemon=True)
    bg.start()
    assert started_ev.wait(timeout=2.0)
    t_abort = time.monotonic()
    orch.stop_all_processing()
    bg.join(timeout=2.0)
    assert not bg.is_alive()
    assert (time.monotonic() - t_abort) < 1.5
    assert result_holder["res"]["aborted"] is True


# ---------------------------------------------------------------------------
# 5. Cross-Substrate Attribution (Mocked OpenRouter) & Safe Fallback
# ---------------------------------------------------------------------------

def test_cross_substrate_attribution_and_homogeneous_fallback(isolated_env, monkeypatch):
    from core.openrouter_worker import OpenRouterWorker
    import core.openrouter_worker as ow_mod

    agent_id = "step12_cross_model_agent"
    het_models = [
        "anthropic/claude-3.7-sonnet",
        "openai/gpt-6-astra",
        "deepseek/deepseek-r1",
    ]
    sm = _make_settings(agent_id, {
        "core.api-provider": "openrouter",
        "core.openrouter.model": "xiaomi/mimo-v2.6-pro",
        "core.deliberation.council_allow_heterogeneous_substrates": True,
        "core.deliberation.council_heterogeneous_models": het_models,
    })
    sm.set_env("OPENROUTER_API_KEY", "sk-or-test-key")

    api_calls = []

    def _fake_create(**kwargs):
        api_calls.append(dict(kwargs))
        model_used = kwargs["model"]
        # Return oversized > 1200 char response for one model to test clamping
        long_tail = (" extra detail" * 150) if model_used == het_models[0] else ""
        msg = SimpleNamespace(
            content=f"Cross-substrate audit from {model_used}: potential contradiction in framing.{long_tail}"
        )
        usage = SimpleNamespace(
            prompt_tokens=80,
            completion_tokens=70,
            reasoning_tokens=30,
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = _fake_create
    monkeypatch.setattr(ow_mod, "openai", SimpleNamespace(OpenAI=lambda **kw: fake_client))

    worker = OpenRouterWorker(agent_id=agent_id)
    worker.start_session("static system prefix", tools=[{"name": "Speaker_output_text", "description": "speak"}])
    worker.history = [{"role": "user", "content": "existing conversation turn"}]
    primary_before = worker.primary_model
    current_before = worker.current_model
    history_before = list(worker.history)

    orch = _make_orchestrator_stub(agent_id, sm, worker=worker)

    # A. Cross-model enabled -> distinct SubstrateSnapshot model slugs & <= 1200 char briefs
    res_het = orch.convene_council("Test cross-substrate polyphony", cross_model=True)
    assert res_het["skipped_reason"] == ""
    assert res_het["cross_model_used"] is True
    assert set(res_het["models_used"]) == set(het_models)
    assert res_het["total_tokens"] == 3 * (80 + 70 + 30)  # 540
    assert orch.session_fatigue_tokens == 540

    for st in res_het["stances"]:
        assert len(st["brief"]) <= MAX_STANCE_BRIEF_CHARS
        assert st["substrate_snapshot"]["model_id"] == st["model"]
        assert st["model"] in res_het["formatted_output"]

    # Confirm ZERO tools passed to OpenRouter API and parent worker state is 100% unmutated!
    assert len(api_calls) == 3
    for req in api_calls:
        assert "tools" not in req or req["tools"] == []
    assert worker.primary_model == primary_before
    assert worker.current_model == current_before
    assert worker.history == history_before
    assert worker.get_turn_effort_override() is None

    # B. Heterogeneous disabled -> falls back cleanly to homogeneous with explicit note
    api_calls.clear()
    sm.set("core.deliberation.council_allow_heterogeneous_substrates", False)
    res_fb = orch.convene_council("Test heterogeneous fallback", cross_model=True)
    assert res_fb["cross_model_used"] is False
    assert "heterogeneous substrates are disabled" in res_fb["formatted_output"].lower()
    assert len(api_calls) == 3
    assert all(req["model"] == "xiaomi/mimo-v2.6-pro" for req in api_calls)


# ---------------------------------------------------------------------------
# 6. Step 11 Dissent Coupling, KV-Cache Invariance, Governance & Telemetry
# ---------------------------------------------------------------------------

def test_step11_dissent_coupling_kv_invariance_governance_and_telemetry(isolated_env):
    agent_id = "step12_coupling_agent"
    sm = _make_settings(agent_id)
    orch = _make_orchestrator_stub(agent_id, sm, worker=None)

    # 1. Verify Tier 0 discovery (49 built-in Engrams, internal_council forkable, capabilities exact)
    em = orch.engram_manager
    t0 = em.discover_tier(EngramTier.SYSTEM)
    assert "internal_council" in t0
    assert len(t0) == 49
    manifest = t0["internal_council"][1]
    assert manifest["version"] == "0.4.1"
    assert manifest["system_protected"] is False
    assert set(manifest["required_capabilities"]) == {"deliberation", "memory_read"}
    assert em.load_entrypoint(agent_id, "internal_council", "engram.tool:CouncilTool") is ShimCouncilTool

    # 2. Verify Capability-Scoped Facade Invariant on CouncilTool & restricted EngramFacade
    council_tool = orch.cerebrum.tools["Council"]
    assert council_tool.orchestrator is None
    assert council_tool.facade is not None
    assert council_tool.sleep_exempt is False

    restricted_facade = create_engram_facade(
        orchestrator=orch,
        settings_manager=sm,
        agent_id=agent_id,
        tier=EngramTier.AGENT_PRIVATE,
        granted_capabilities=("memory_read",),
    )
    with pytest.raises(PermissionError):
        restricted_facade.convene_council(topic="unauthorized")

    # 3. Verify dynamic Tier 4 manual topic 'council' registered cleanly (including System_read_manual enum)
    index_text = orch.cerebrum.read_manual("index")
    assert "`council`" in index_text
    council_manual = orch.cerebrum.read_manual("council")
    assert "Council_convene" in council_manual
    assert "falsifier_steelman_against" in council_manual
    sys_decls = orch.cerebrum.tools["System"].get_tool_declarations()
    read_man_decl = next(d for d in sys_decls if d["name"] == "System_read_manual")
    assert "council" in read_man_decl["parameters"]["properties"]["topic"]["enum"]

    # 4. Verify KV-cache static_prefix invariance and 0 waking chars from CouncilOrgan
    orch.build_system_prompt()
    static_before, _ = split_system_prompt_for_caching(orch.system_prompt)
    council_organ = orch.get_council_organ()
    assert council_organ is not None
    assert council_organ.max_wake_chars == 0
    assert council_organ.prepare_deliberation(
        OrganContext(agent_id=agent_id, turn_kind="user", fatigue_ratio=0.1, low_token_mode=False),
        focus="casual greeting",
        depth="low",
    ) == ""

    # 5. Run council with high-severity objection -> verify NO majority voting & transient dissent digest
    def _dissenting_runner(**kwargs):
        return {
            "text": (
                f"{kwargs['stance'].label}: critical contradiction detected — "
                "proposed claim relies on unverified leap violating epistemic_boundary."
            ),
            "prompt_tokens": 50,
            "completion_tokens": 50,
            "reasoning_tokens": 25,
            "model": "test/council-model",
            "provider": "openrouter",
        }

    res = orch.convene_council("High-stakes value trade-off", stance_runner=_dissenting_runner)
    assert "No Majority Voting" in res["formatted_output"]
    assert "S1:Self remains the sole decision-maker" in res["formatted_output"]
    assert isinstance(res["dissent_digest"], dict)
    assert res["dissent_digest"]["severity"] == "high"
    assert res["dissent_digest"]["status"] == "open"
    assert res["dissent_digest"]["counter_evidence"] == ""

    # Verify static_prefix remained 100% invariant after Council_convene
    orch.build_system_prompt()
    static_after, _ = split_system_prompt_for_caching(orch.system_prompt)
    assert static_after == static_before

    # Verify raw stance transcripts were NOT written into chat_history.db
    chat = ChatHistoryManager(agent_id=agent_id)
    assert chat.get_messages(limit=20) == []

    # 6. Verify Step 12 -> Step 11 ShadowMirrorAudit closed loop!
    # Dismissing the high-severity dissent WITHOUT counter-evidence triggers high-severity finding
    council_organ.update_dissent_status(-1, status="dismissed", counter_evidence="")
    audit_dismissed = orch.run_shadow_audit()
    dissent_hits = [
        f for f in audit_dismissed["findings"]
        if f["falsifier_id"] == "redemption_arc_self_exoneration" and f["source"] == "council_dissent"
    ]
    assert len(dissent_hits) == 1
    assert dissent_hits[0]["severity"] == "high"

    # Logging concrete counter-evidence clears the dismissed-without-evidence finding
    council_organ.update_dissent_status(
        -1,
        status="dismissed",
        counter_evidence="Verified against primary source log; boundary preserved.",
    )
    audit_verified = orch.run_shadow_audit()
    dissent_hits_after = [
        f for f in audit_verified["findings"]
        if f["falsifier_id"] == "redemption_arc_self_exoneration" and f["source"] == "council_dissent"
    ]
    assert dissent_hits_after == []

    # 7. Verify bounded transient dissent ring buffer caps at 10 entries
    for idx in range(15):
        council_organ.record_dissent({
            "topic": f"topic_{idx}",
            "summary": f"summary_{idx}",
            "core_objections": [f"obj_{idx}"],
            "models_used": ["m1"],
            "severity": "medium",
            "status": "open",
            "counter_evidence": "",
            "timestamp": "2026-12-07T00:00:00+00:00",
        })
    assert len(council_organ.get_recent_dissents()) == 10
    assert council_organ.get_recent_dissents()[-1]["topic"] == "topic_14"

    # 8. Verify non-PII deliberation_events telemetry & diagnostic report 1-line summary
    delib_sum = orch.telemetry_store.get_deliberation_summary()
    assert delib_sum["council_count"] == 1
    assert delib_sum["total_tokens_spent"] == 375
    report = orch.telemetry_store.format_diagnostic_report(days=7)
    assert "Deliberation: count=1 contemplate=0 council=1 tokens=375" in report
    assert "High-stakes value trade-off" not in report


def test_council_tool_end_to_end_via_cerebrum_and_organ_reminder(isolated_env, monkeypatch):
    from core.openrouter_worker import OpenRouterWorker
    import core.openrouter_worker as ow_mod

    agent_id = "step12_e2e_cerebrum_agent"
    sm = _make_settings(agent_id, {
        "core.api-provider": "openrouter",
        "core.openrouter.model": "xiaomi/mimo-v2.6-pro",
    })
    sm.set_env("OPENROUTER_API_KEY", "sk-or-e2e")

    def _fake_create(**kwargs):
        msg = SimpleNamespace(
            content="Structural check: unverified assumption risks boundary breach if left unchecked."
        )
        usage = SimpleNamespace(prompt_tokens=30, completion_tokens=40, reasoning_tokens=10)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = _fake_create
    monkeypatch.setattr(ow_mod, "openai", SimpleNamespace(OpenAI=lambda **kw: fake_client))

    worker = OpenRouterWorker(agent_id=agent_id)
    worker.start_session("sys", tools=[])
    orch = _make_orchestrator_stub(agent_id, sm, worker=worker)

    # Execute end-to-end through Cerebrum.execute_tool_call (CouncilTool -> EngramFacade -> Orchestrator)
    output = orch.cerebrum.execute_tool_call(
        "Council_convene",
        {"topic": "Should we adopt a new community norm?", "stances": ["falsifier", "outer_sphere"]},
    )
    assert "[Internal Council Deliberation" in output
    assert "Falsifier / Steelman-Against" in output
    assert "Outer-Sphere Ripple Check (S2..S10)" in output
    assert "No Majority Voting" in output
    assert orch.session_fatigue_tokens == 2 * (30 + 40 + 10)  # 160 tokens across 2 stances

    # CouncilOrgan surfaces open dissent reminder ONLY on explicit council/audit focus
    organ = orch.get_council_organ()
    assert organ is not None
    ctx = OrganContext(agent_id=agent_id, turn_kind="contemplate", fatigue_ratio=0.1, low_token_mode=False)
    assert organ.prepare_deliberation(ctx, focus="daily weather", depth="medium") == ""
    reminder = organ.prepare_deliberation(ctx, focus="review council dissent", depth="medium")
    assert "Open Dissent Reminder" in reminder.turn_priming_fragment
    stats = organ.get_telemetry_summary()
    assert stats["council_runs"] == 1
    assert stats["total_tokens_spent"] == 160
    assert stats["open_dissents_count"] == 1

