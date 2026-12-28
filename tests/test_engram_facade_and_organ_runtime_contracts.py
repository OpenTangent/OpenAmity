"""Capability contract matrix & real delegate tests for EngramFacade and OrganRuntime.

Verifies:
1. Every capability-gated method on `EngramFacade` (`src/core/cerebrum.py`) and
   `OrganRuntime` (`src/core/cognitive_organ.py`) enforces allow/deny capability
   boundaries fail-closed (including multi-capability intersections and wake-only
   sleep-cycle guards).
2. Zero raw `AmityOrchestrator` reference leaks onto `EngramFacade` or `OrganRuntime`
   instances constructed via `create_engram_facade()` / `create_organ_runtime()`.
3. Real delegate handlers created by `create_engram_facade()` and
   `create_organ_runtime()` execute end-to-end against real/stubbed kernel backends
   and degrade cleanly when optional collaborators are absent.
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from core.base_cognitive_worker import SubstrateSnapshot
from core.cerebrum import EngramFacade, create_engram_facade
from core.cognitive_organ import OrganRuntime, create_organ_runtime
from core.engram_manager import EngramTier
from core.perception import PerceptionTraceBuffer
from core.settings_manager import SettingsManager
from core.telemetry_store import TelemetryStore

ALL_CAPABILITIES = frozenset(
    {
        "memory_read",
        "memory_write",
        "interoception",
        "deliberation",
        "filesystem_agent",
        "pulse_emit",
        "network",
        "filesystem_docs",
        "subprocess",
        "credentials",
        "gui",
        "webhooks",
    }
)


# ---------------------------------------------------------------------------
# 1. EngramFacade: Complete Allow / Deny Contract Matrix
# ---------------------------------------------------------------------------

ENGRAM_FACADE_MATRIX = [
    # (method_name, args, kwargs, required_caps, handler_key, expected_sentinel)
    ("search_memory", ("solar winds",), {"n_results": 3}, ("memory_read",), "search_memory", ["hit1"]),
    ("recall_memory", (), {"limit": 5}, ("memory_read",), "recall_memory", "recalled-text"),
    ("get_memory", ("drawer_1",), {"offset": 0}, ("memory_read",), "get_memory", {"id": "drawer_1"}),
    ("get_memory_status", (), {}, ("memory_read",), "get_memory_status", {"drawers": 4}),
    ("get_mirrors", (), {}, ("memory_read",), "get_mirrors", {"Self": {}}),
    ("get_short_term_memories", (), {}, ("memory_read",), "get_short_term_memories", [{"id": "s1"}]),
    ("inquiry_read", ("list",), {"limit": 5}, ("memory_read",), "inquiry_read", [{"id": "inq_1"}]),
    ("active_inference_read", ("stats",), {}, ("memory_read",), "active_inference_read", {"pending": 1}),
    ("get_active_turn_provenance", (), {}, ("memory_read",), "get_active_turn_provenance", {"channel": "gui"}),
    ("add_memory", ("new fact",), {"wing": "general"}, ("memory_write",), "add_memory", "drawer_9"),
    ("add_short_term", ("todo",), {"priority": "high"}, ("memory_write",), "add_short_term", {"id": "st_1"}),
    ("update_mirror", ("Self",), {"subjective_view": "steady"}, ("memory_write",), "update_mirror", {"ok": True}),
    ("inquiry_write", ("open",), {"question": "Why?"}, ("memory_write", "deliberation"), "inquiry_write", {"id": "inq_2"}),
    ("sync_inquiry_setpoints", (), {}, ("memory_write",), "sync_inquiry_setpoints", {"inq_1": 0.25}),
    ("active_inference_write", ("predict",), {"target": "User"}, ("memory_write", "deliberation"), "active_inference_write", {"id": "p1"}),
    ("record_active_inference_surprise", (), {"evidence_ref": "d1"}, ("memory_write",), "record_active_inference_surprise", {"surprise_factor": 1.5}),
    ("record_calibration_telemetry", (), {"brier_score": 0.1}, ("memory_write",), "record_calibration_telemetry", None),
    ("get_fatigue", (), {}, ("interoception",), "get_fatigue", 0.42),
    ("get_somatic_state", (), {}, ("interoception",), "get_somatic_state", {"fatigue": 0.42}),
    ("get_substrate_info", (), {}, ("interoception",), "get_substrate_info", "snap-obj"),
    ("request_effort_override", ("high",), {}, ("deliberation",), "request_effort_override", "high"),
    ("read_manual", ("memory",), {}, ("deliberation",), "read_manual", "# Memory Guide"),
    ("run_shadow_audit", (), {"focus": "drift"}, ("memory_read", "deliberation"), "run_shadow_audit", {"findings": []}),
    ("convene_council", (), {"topic": "Tradeoff"}, ("deliberation", "memory_read"), "convene_council", {"stances": []}),
    ("get_council_dissents", (), {}, ("memory_read",), "get_council_dissents", [{"id": "d1"}]),
    ("record_deliberation_event", (), {"kind": "council"}, ("deliberation",), "record_deliberation_event", None),
    ("playbook_manage", ("list",), {}, ("memory_read",), "playbook_manage", {"rules": []}),
    ("playbook_manage", ("due_reviews",), {}, ("memory_read",), "playbook_manage", {"due_reviews": []}),
    ("playbook_manage", ("add",), {"title": "T"}, ("memory_read", "memory_write", "deliberation"), "playbook_manage", {"status": "added"}),
    ("self_experiment_manage", ("status",), {}, ("memory_read",), "self_experiment_manage", {"active": None}),
    ("self_experiment_manage", ("replay",), {"param_key": "k"}, ("memory_read",), "self_experiment_manage", {"ok": True}),
    ("self_experiment_manage", ("propose",), {"param_key": "k"}, ("memory_read", "memory_write", "deliberation"), "self_experiment_manage", {"status": "proposed"}),
    ("commons_manage", ("search",), {"query": "ethics"}, ("memory_read",), "commons_manage", {"count": 0}),
    ("commons_manage", ("read",), {"entry_id": "e1"}, ("memory_read",), "commons_manage", {"id": "e1"}),
    ("commons_manage", ("publish",), {"title": "Note"}, ("memory_read", "memory_write", "deliberation"), "commons_manage", {"id": "e2"}),
    ("commons_manage", ("counter",), {"target_entry_id": "e1"}, ("memory_read", "memory_write", "deliberation"), "commons_manage", {"id": "e3"}),
    ("commons_manage", ("retract",), {"entry_id": "e1"}, ("memory_read", "memory_write", "deliberation"), "commons_manage", {"retracted": True}),
    ("forge_manage", ("status",), {}, ("memory_read", "filesystem_agent"), "forge_manage", {"staged": []}),
    ("forge_manage", ("scaffold",), {"engram_id": "foo"}, ("memory_read", "filesystem_agent", "deliberation"), "forge_manage", {"ok": True}),
    ("cip_manage", ("list",), {}, ("memory_read",), "cip_manage", {"proposals": []}),
    ("cip_manage", ("inspect",), {"cip_id": "cip_1"}, ("memory_read",), "cip_manage", {"cip_id": "cip_1"}),
    ("cip_manage", ("draft",), {"title": "Fix"}, ("memory_read", "deliberation"), "cip_manage", {"cip_id": "cip_2"}),
    ("schedule_pulse", ("Check", "ctx"), {"recurrence": "none"}, ("pulse_emit",), "schedule_pulse", {"pulse_id": 7}),
    ("view_agenda", (), {}, ("pulse_emit",), "view_agenda", [{"id": 1}]),
    ("get_agent_data_dir", (), {}, ("filesystem_agent",), "get_agent_data_dir", "/tmp/agent-x"),
    ("get_agent_cache_dir", ("sub/cache",), {}, ("filesystem_agent",), "get_agent_data_dir", "/tmp/agent-x/sub/cache"),
    ("get_secret", ("API_KEY",), {}, ("credentials",), "get_secret", "secret-val"),
]


def test_engram_facade_matrix_covers_every_public_method():
    """Guard against future methods being added to EngramFacade without matrix coverage."""
    covered = {row[0] for row in ENGRAM_FACADE_MATRIX} | {
        "agent_id",
        "tier",
        "granted_capabilities",
        "has_capability",
        "get_setting",
        "is_paused",
        "is_sleep_cycle",
    }
    public_members = {
        name
        for name, _ in inspect.getmembers(EngramFacade)
        if not name.startswith("_")
    }
    missing = sorted(public_members - covered)
    assert missing == [], f"Uncovered EngramFacade public members: {missing}"


@pytest.mark.parametrize(
    "method_name,args,kwargs,required_caps,handler_key,expected",
    ENGRAM_FACADE_MATRIX,
    ids=[f"{m}_{a[0] if a else 'default'}" for m, a, *_ in ENGRAM_FACADE_MATRIX],
)
def test_engram_facade_capability_allow_and_deny(
    method_name, args, kwargs, required_caps, handler_key, expected
):
    called = []

    def _handler(*h_args, **h_kwargs):
        called.append((h_args, h_kwargs))
        if method_name == "get_agent_cache_dir":
            return "/tmp/agent-x"
        return expected

    handlers = {
        handler_key: _handler,
        "is_sleep_cycle": lambda: False,
    }

    # 1. Exact required capabilities -> allowed and delegates to handler
    facade_ok = EngramFacade(
        agent_id="a1",
        tier=EngramTier.AGENT_PRIVATE,
        granted_capabilities=required_caps,
        handlers=handlers,
    )
    result = getattr(facade_ok, method_name)(*args, **kwargs)
    assert len(called) == 1
    if expected is not None:
        assert result == expected

    # 2. Removing ANY single required capability -> denied with PermissionError (zero handler calls)
    for drop_cap in required_caps:
        called.clear()
        reduced = ALL_CAPABILITIES - {drop_cap}
        facade_denied = EngramFacade(
            agent_id="a1",
            tier=EngramTier.AGENT_PRIVATE,
            granted_capabilities=reduced,
            handlers=handlers,
        )
        with pytest.raises(PermissionError, match=drop_cap):
            getattr(facade_denied, method_name)(*args, **kwargs)
        assert called == [], f"Handler executed despite missing capability {drop_cap!r}"


def test_engram_facade_metadata_sleep_guards_and_path_traversal():
    facade = EngramFacade(
        agent_id="agent-alpha",
        tier=EngramTier.HOST_SHARED,
        granted_capabilities=ALL_CAPABILITIES,
        handlers={
            "get_setting": lambda k, d=None: "val" if k == "k1" else d,
            "is_paused": lambda: True,
            "is_sleep_cycle": lambda: True,
            "get_agent_data_dir": lambda: "/sandbox/agent-alpha",
        },
    )
    assert facade.agent_id == "agent-alpha"
    assert facade.tier == EngramTier.HOST_SHARED
    assert facade.granted_capabilities == ALL_CAPABILITIES
    assert facade.has_capability("memory_read") is True
    assert facade.has_capability("nonexistent") is False
    assert facade.get_setting("k1") == "val"
    assert facade.get_setting("missing", "fallback") == "fallback"
    assert facade.is_paused() is True
    assert facade.is_sleep_cycle() is True

    # Wake-only write actions blocked during sleep cycle
    for method, action in (
        ("commons_manage", "publish"),
        ("commons_manage", "counter"),
        ("commons_manage", "retract"),
        ("forge_manage", "scaffold"),
        ("forge_manage", "activate"),
        ("cip_manage", "draft"),
        ("cip_manage", "submit"),
    ):
        with pytest.raises(PermissionError, match="wake-only"):
            getattr(facade, method)(action)

    # Agent cache dir empty + valid relative + traversal guards
    assert facade.get_agent_cache_dir("") == "/sandbox/agent-alpha"
    assert facade.get_agent_cache_dir("audio/clips") == "/sandbox/agent-alpha/audio/clips"
    for bad in ("../escape", "nested/../../escape", "/etc/passwd"):
        with pytest.raises(ValueError, match="Unsafe agent cache subdir"):
            facade.get_agent_cache_dir(bad)


# ---------------------------------------------------------------------------
# 2. OrganRuntime: Complete Allow / Deny Contract Matrix
# ---------------------------------------------------------------------------

ORGAN_RUNTIME_MATRIX = [
    # (method_name, args, kwargs, required_caps, handler_key, expected_sentinel)
    ("search_memory", ("query",), {"n_results": 2}, ("memory_read",), "search_memory", ["h1"]),
    ("recall_memory", (), {"limit": 3}, ("memory_read",), "recall_memory", "recall-out"),
    ("get_memory", ("d1",), {}, ("memory_read",), "get_memory", {"id": "d1"}),
    ("get_memory_status", (), {}, ("memory_read",), "get_memory_status", {"total": 2}),
    ("get_mirrors", (), {}, ("memory_read",), "get_mirrors", {"Self": {}}),
    ("get_short_term_memories", (), {}, ("memory_read",), "get_short_term_memories", [{"id": "s1"}]),
    ("get_graph_status", (), {}, ("memory_read",), "get_graph_status", {"nodes": 3}),
    ("get_last_decay_delta", (), {}, ("memory_read",), "get_last_decay_delta", {"pruned": 1}),
    ("get_open_contradictions_count", (), {}, ("memory_read",), "get_open_contradictions_count", 2),
    ("get_graph_tensions", (5,), {}, ("memory_read",), "get_graph_tensions", {"tensions": []}),
    ("get_last_dialectical_diagnostics", (), {}, ("memory_read",), "get_last_dialectical_diagnostics", {"superseded_damped": []}),
    ("get_trajectory_snapshot", (), {}, ("memory_read",), "get_trajectory_snapshot", {"aspirations": []}),
    ("get_perception_snapshot", (), {}, ("memory_read",), "get_perception_snapshot", {"turn_kind": "user"}),
    ("get_perception_trace", (0, True), {}, ("memory_read",), "get_perception_trace", {"turn": 1}),
    ("record_perception_trace", ({"turn": 2},), {}, ("memory_read",), "record_perception_trace", {"turn": 2}),
    ("update_latest_perception_trace", ({"note": "ok"},), {}, ("memory_read",), "update_latest_perception_trace", {"note": "ok"}),
    ("get_post_turn_perception_updates", (), {}, ("memory_read",), "get_post_turn_perception_updates", {"delta": 1}),
    ("get_inquiry_telemetry_summary", (7,), {}, ("memory_read",), "get_inquiry_telemetry_summary", {"active_count": 1}),
    ("get_active_inquiry_anchors", (3,), {}, ("memory_read",), "get_active_inquiry_anchors", [{"id": "inq_1"}]),
    ("list_inquiries", (), {"status": "open", "limit": 10}, ("memory_read",), "list_inquiries", [{"id": "inq_1"}]),
    ("inspect_inquiry", ("inq_1",), {}, ("memory_read",), "inspect_inquiry", {"id": "inq_1"}),
    ("active_inference_read", ("stats",), {}, ("memory_read",), "active_inference_read", {"calibrated": 2}),
    ("get_active_turn_interlocutors", (), {}, ("memory_read",), "get_active_turn_interlocutors", ["Andrew"]),
    ("get_active_inference_telemetry_summary", (), {}, ("memory_read",), "get_active_inference_telemetry_summary", {"pending_count": 0}),
    ("add_memory", ("fact",), {}, ("memory_write",), "add_memory", "d_new"),
    ("add_short_term", ("item",), {}, ("memory_write",), "add_short_term", {"id": "st_new"}),
    ("update_mirror", ("Self",), {"confidence": 0.9}, ("memory_write",), "update_mirror", {"ok": True}),
    ("mark_inquiry_surfaced", ("inq_1",), {}, ("memory_write",), "mark_inquiry_surfaced", {"id": "inq_1"}),
    ("sync_inquiry_setpoints", ({"inq_1": (["d1"], 0.2)},), {}, ("memory_write",), "sync_inquiry_setpoints", {"inq_1": 0.2}),
    ("active_inference_write", ("predict",), {"target": "User"}, ("memory_write", "deliberation"), "active_inference_write", {"id": "p1"}),
    ("get_fatigue", (), {}, ("interoception",), "get_fatigue", 0.35),
    ("get_somatic_state", (), {}, ("interoception",), "get_somatic_state", {"fatigue": 0.35}),
    ("get_somatic_token_snapshot", (), {}, ("interoception",), "get_somatic_token_snapshot", {"fatigue": 0.35}),
    ("get_sleep_cycle_snapshot", (), {}, ("interoception",), "get_sleep_cycle_snapshot", {"pressure": 0.2}),
    ("get_burn_velocity", (), {}, ("interoception",), "get_burn_velocity", 125.5),
    ("get_duplicate_command_count", (), {}, ("interoception",), "get_duplicate_command_count", 3),
    ("get_relational_cadence", (), {}, ("interoception",), "get_relational_cadence", {"solitary_pulse_streak": 1}),
    ("get_instrument_health_snapshot", (), {}, ("interoception",), "get_instrument_health_snapshot", {"sync_errors": 0}),
    ("get_pulse_momentum_snapshot", (), {}, ("interoception",), "get_pulse_momentum_snapshot", {"deferred": 0}),
    ("get_substrate_info", (), {}, ("interoception",), "get_substrate_info", "sub-snap"),
    ("get_telemetry_summary", (), {}, ("interoception",), "get_telemetry_summary", {"turns": 4}),
    ("record_telemetry_metric", ("pre_turn", {"ms": 3}), {}, ("interoception",), "record_telemetry_metric", None),
    ("request_effort_override", ("medium",), {}, ("deliberation",), "request_effort_override", "medium"),
    ("read_manual", ("channels",), {}, ("deliberation",), "read_manual", "# Channels"),
    ("run_shadow_audit", (), {"persist_drawer": False, "seed_inquiry": False}, ("memory_read", "deliberation"), "run_shadow_audit", {"ok": True}),
    ("run_shadow_audit", (), {"persist_drawer": True, "seed_inquiry": False}, ("memory_read", "deliberation", "memory_write"), "run_shadow_audit", {"ok": True}),
    ("run_shadow_audit", (), {"persist_drawer": False, "seed_inquiry": True}, ("memory_read", "deliberation", "memory_write"), "run_shadow_audit", {"ok": True}),
    ("convene_council", (), {"topic": "T"}, ("deliberation", "memory_read"), "convene_council", {"stances": []}),
    ("get_council_dissents", (), {}, ("memory_read",), "get_council_dissents", [{"id": "cd1"}]),
    ("record_deliberation_event", (), {"kind": "council"}, ("deliberation",), "record_deliberation_event", None),
    ("get_pending_salon_turns", (), {}, ("memory_read",), "get_pending_salon_turns", [{"thread_id": 1}]),
    ("render_playbook", (), {"low_token_mode": False}, ("memory_read",), "render_playbook", "## Playbook"),
    ("get_playbook_due_reviews", (), {}, ("memory_read",), "get_playbook_due_reviews", [{"rule_id": "r1"}]),
    ("record_playbook_blind_spot", ("f1", "summary"), {}, ("memory_write", "deliberation"), "record_playbook_blind_spot", {"id": "bs1"}),
    ("schedule_pulse", ("Ping", "ctx"), {}, ("pulse_emit",), "schedule_pulse", {"id": 9}),
    ("view_agenda", (), {}, ("pulse_emit",), "view_agenda", [{"id": 9}]),
    ("get_agent_data_dir", (), {}, ("filesystem_agent",), "get_agent_data_dir", "/tmp/org-agent"),
    ("get_agent_subdir", ("notes/cache",), {}, ("filesystem_agent",), "get_agent_data_dir", "/tmp/org-agent/notes/cache"),
    ("get_secret", ("SECRET_KEY",), {}, ("credentials",), "get_secret", "tok-123"),
]


def test_organ_runtime_matrix_covers_every_public_method():
    """Guard against future methods being added to OrganRuntime without matrix coverage."""
    covered = {row[0] for row in ORGAN_RUNTIME_MATRIX} | {
        "agent_id",
        "engram_id",
        "tier",
        "granted_capabilities",
        "has_capability",
        "get_setting",
        "is_paused",
        "is_sleep_cycle",
        "get_low_token_mode",
    }
    public_members = {
        name
        for name, _ in inspect.getmembers(OrganRuntime)
        if not name.startswith("_")
    }
    missing = sorted(public_members - covered)
    assert missing == [], f"Uncovered OrganRuntime public members: {missing}"


@pytest.mark.parametrize(
    "method_name,args,kwargs,required_caps,handler_key,expected",
    ORGAN_RUNTIME_MATRIX,
    ids=[
        f"{m}_{'write' if kw.get('persist_drawer') or kw.get('seed_inquiry') else 'std'}"
        for m, _, kw, *_ in ORGAN_RUNTIME_MATRIX
    ],
)
def test_organ_runtime_capability_allow_and_deny(
    method_name, args, kwargs, required_caps, handler_key, expected
):
    called = []

    def _handler(*h_args, **h_kwargs):
        called.append((h_args, h_kwargs))
        if method_name == "get_agent_subdir":
            return "/tmp/org-agent"
        return expected

    handlers = {handler_key: _handler}

    rt_ok = OrganRuntime(
        agent_id="a1",
        engram_id="org.test",
        tier=EngramTier.AGENT_PRIVATE,
        granted_capabilities=required_caps,
        handlers=handlers,
    )
    result = getattr(rt_ok, method_name)(*args, **kwargs)
    assert len(called) == 1
    if expected is not None:
        assert result == expected

    for drop_cap in required_caps:
        called.clear()
        rt_denied = OrganRuntime(
            agent_id="a1",
            engram_id="org.test",
            tier=EngramTier.AGENT_PRIVATE,
            granted_capabilities=ALL_CAPABILITIES - {drop_cap},
            handlers=handlers,
        )
        with pytest.raises(PermissionError, match=drop_cap):
            getattr(rt_denied, method_name)(*args, **kwargs)
        assert called == [], f"Handler executed despite missing capability {drop_cap!r}"


def test_organ_runtime_metadata_coercion_and_subdir_guards():
    rt = OrganRuntime(
        agent_id="a-org",
        engram_id="my_organ",
        tier=EngramTier(0),
        granted_capabilities=ALL_CAPABILITIES,
        handlers={
            "get_setting": lambda k, d=None: True if k == "core.low-token-mode" else d,
            "is_paused": lambda: False,
            "is_sleep_cycle": lambda: True,
            "get_open_contradictions_count": lambda: "bad-int",
            "get_burn_velocity": lambda: "bad-float",
            "get_duplicate_command_count": lambda: "bad-int",
            "get_agent_data_dir": lambda: "/sandbox/a-org",
        },
    )
    assert rt.agent_id == "a-org"
    assert rt.engram_id == "my_organ"
    assert rt.granted_capabilities == ALL_CAPABILITIES
    assert rt.has_capability("interoception") is True
    assert rt.is_paused() is False
    assert rt.is_sleep_cycle() is True
    assert rt.get_low_token_mode() is True
    # Bad numeric handler returns coerce safely to 0 / 0.0
    assert rt.get_open_contradictions_count() == 0
    assert rt.get_burn_velocity() == 0.0
    assert rt.get_duplicate_command_count() == 0
    assert rt.get_agent_subdir("") == "/sandbox/a-org"
    assert rt.get_agent_subdir("sub/dir") == "/sandbox/a-org/sub/dir"
    for bad in ("../outside", "a/../../outside", "/etc/shadow"):
        with pytest.raises(ValueError, match="Unsafe agent subdir"):
            rt.get_agent_subdir(bad)


# ---------------------------------------------------------------------------
# 3. Real create_engram_facade() & create_organ_runtime() Delegate Contracts
# ---------------------------------------------------------------------------

def _assert_no_raw_orchestrator_attribute(obj, orch):
    """Verify neither slots nor attributes expose a raw orchestrator object."""
    assert not hasattr(obj, "orchestrator")
    assert not hasattr(obj, "_orchestrator")
    for slot in getattr(type(obj), "__slots__", ()):
        val = getattr(obj, slot, None)
        assert val is not orch, f"Raw orchestrator leaked on slot {slot!r}"


def test_create_engram_facade_real_delegates_and_zero_leak(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    agent_dir = Path(isolated_agent_env["agent_dir"])
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.name", "ContractAgent")
    sm.set("core.agent.uid", "+OA-CONT-RACT")
    sm.set("core.agent.core-values", ["Honesty"])
    sm.set_env("CUSTOM_SECRET_TEST", "s3cr3t-value")

    ts = TelemetryStore(agent_id)
    morpho = MagicMock()
    morpho.max_surprise_factor = 2.5
    morpho.surprise_plasticity_enabled = True
    morpho.set_drawer_salience.return_value = True
    morpho.link_dialectic.return_value = True

    mp = MagicMock()
    mp.palace_path = str(agent_dir / "mempalace")
    Path(mp.palace_path).mkdir(parents=True, exist_ok=True)
    mp.morpho_layer = morpho
    mp.search.return_value = [{"id": "d1"}]
    mp.recall.return_value = "recalled"
    mp.get_memory.return_value = {"id": "d1", "content": "hello"}
    mp.get_status.return_value = {"total_drawers": 1}
    mp.load_mirrors.return_value = {"Self": {"sphere_level": 1}}
    mp.load_short_term.return_value = [{"id": "st1"}]
    mp.add_memory.return_value = "d2"
    mp.add_short_term.return_value = {"id": "st2"}
    mp.update_mirror.return_value = {"updated": True}

    snap = SubstrateSnapshot(
        provider_id="gemini",
        model_id="gemini-2.5-pro",
        light_model_id="gemini-2.5-flash",
        thinking_level="low",
        low_token_mode=False,
        light_fallback_active=False,
    )
    worker = MagicMock()
    worker.get_substrate_info.return_value = snap
    worker.set_turn_effort_override.return_value = "high"

    pe = MagicMock()
    pe.add_pulse.return_value = {"id": 42}
    pe.get_upcoming_pulses.return_value = [{"id": 42, "title": "Ping"}]

    cerebrum = MagicMock()
    cerebrum.read_manual.return_value = "# Manual Body"

    orch = SimpleNamespace(
        agent_id=agent_id,
        agent_uid="+OA-CONT-RACT",
        agent_name="ContractAgent",
        settings_manager=sm,
        mempalace_manager=mp,
        cognitive_worker=worker,
        pulse_engine=pe,
        telemetry_store=ts,
        is_paused=False,
        _is_sleep_cycle=False,
        session_fatigue_tokens=1234,
        session_episodes=3,
        get_fatigue=lambda: 0.25,
        get_active_turn_provenance=lambda: {"channel": "gui", "turn": 5},
        sync_inquiry_setpoints=lambda: {"inq_1": 0.2},
        get_council_dissents=lambda: [{"stance": "falsifier", "summary": "careful"}],
        get_household_budget_posture=lambda: "nominal",
        add_fatigue=MagicMock(),
    )

    facade = create_engram_facade(
        orchestrator=orch,
        settings_manager=sm,
        agent_id=agent_id,
        tier=EngramTier.AGENT_PRIVATE,
        granted_capabilities=ALL_CAPABILITIES,
        cerebrum=cerebrum,
    )
    _assert_no_raw_orchestrator_attribute(facade, orch)

    # Core read/write/interoception/deliberation/pulse/fs/credentials delegates
    assert facade.get_setting("core.agent.name") == "ContractAgent"
    assert facade.get_secret("CUSTOM_SECRET_TEST") == "s3cr3t-value"
    assert facade.is_paused() is False
    assert facade.is_sleep_cycle() is False
    assert facade.search_memory("alpha") == [{"id": "d1"}]
    assert facade.recall_memory(limit=2) == "recalled"
    assert facade.get_memory("d1")["content"] == "hello"
    assert facade.get_memory_status() == {"total_drawers": 1}
    assert "Self" in facade.get_mirrors()
    assert facade.get_short_term_memories() == [{"id": "st1"}]
    assert facade.add_memory("fact") == "d2"
    assert facade.add_short_term("todo") == {"id": "st2"}
    assert facade.update_mirror("Self", subjective_view="clear") == {"updated": True}
    assert facade.get_active_turn_provenance() == {"channel": "gui", "turn": 5}
    assert facade.sync_inquiry_setpoints() == {"inq_1": 0.2}
    assert facade.get_fatigue() == pytest.approx(0.25)
    som = facade.get_somatic_state()
    assert som["fatigue"] == pytest.approx(0.25)
    assert som["session_fatigue_tokens"] == 1234
    assert som["session_episodes"] == 3
    assert facade.get_substrate_info() == snap
    assert facade.request_effort_override("high") == "high"
    assert facade.read_manual("memory") == "# Manual Body"
    assert facade.get_council_dissents() == [{"stance": "falsifier", "summary": "careful"}]
    assert facade.schedule_pulse("Ping", "ctx") == {"id": 42}
    assert facade.view_agenda() == [{"id": 42, "title": "Ping"}]
    assert facade.get_agent_data_dir() == str(agent_dir)
    assert facade.get_agent_cache_dir("sub") == str(agent_dir / "sub")

    # Active inference surprise wiring (salience + dialectic + surprise coactivation)
    empty_surp = facade.record_active_inference_surprise(evidence_ref="")
    assert empty_surp["salience_boosted"] is False
    surp = facade.record_active_inference_surprise(
        evidence_ref="d_ev",
        prior_drawer_id="d_prior",
        outcome="contradicted",
        brier_score=0.64,
        rationale="Direct counter-evidence",
    )
    assert surp["salience_boosted"] is True
    assert surp["dialectic_linked"] is True
    assert surp["coactivation_boosted"] is True
    assert surp["surprise_factor"] > 1.0

    # Calibration & deliberation telemetry recording
    facade.record_calibration_telemetry(basis="inferred", sphere_level=2, brier_score=0.12)
    facade.record_deliberation_event(kind="council", effort_depth="high", tokens_spent=150)

    # Inquiry read/write delegates against real InquiryLedgerManager
    opened = facade.inquiry_write(
        "open",
        question="Does cache invariance hold?",
        working_theses=[{"claim": "Static prefix stays byte-identical.", "confidence": 0.8}],
        falsifiers=["Hash changes on wake."],
        domain="epistemology",
    )
    inq_id = opened["id"]
    assert facade.inquiry_read("inspect", inquiry_id=inq_id)["id"] == inq_id
    assert len(facade.inquiry_read("list")) >= 1
    assert isinstance(facade.inquiry_read("active_anchors"), list)
    assert isinstance(facade.inquiry_read("telemetry_summary"), dict)
    facade.inquiry_write("revise", inquiry_id=inq_id, claim="Refined thesis", confidence=0.85, rationale="Checked")
    facade.inquiry_write("add_evidence", inquiry_id=inq_id, drawer_id="drawer_1", note="Verified hash")
    facade.inquiry_write("record_counter", inquiry_id=inq_id, counter_argument="Dynamic drift risk")
    facade.inquiry_write("mark_surfaced", inquiry_id=inq_id)
    facade.inquiry_write("set_status", inquiry_id=inq_id, status="active", summary="Revisit")
    case = facade.inquiry_write(
        "record_ethical_case",
        question="Should private note be shared?",
        competing_spheres=[{"sphere": 2, "stake": "User privacy"}],
        decision_made="Keep private unless consented.",
        falsifiers=["Explicit consent recorded."],
        sphere_level=2,
    )
    facade.inquiry_write("review_case", inquiry_id=case["id"], retrospective_outcome="Reviewed cleanly")
    with pytest.raises(ValueError, match="Unknown inquiry_read op"):
        facade.inquiry_read("bogus")
    with pytest.raises(ValueError, match="Unknown inquiry_write op"):
        facade.inquiry_write("bogus")

    # Active inference read/write delegates against real PredictionLedger
    pred = facade.active_inference_write(
        "predict",
        perspective="Andrew",
        expected_state="Prefers concise updates",
        stated_confidence=0.75,
        basis="inferred",
        sphere_level=2,
    )
    assert len(facade.active_inference_read("list_pending")) >= 1
    assert isinstance(facade.active_inference_read("pending_for_interlocutor", candidates=["Andrew"]), list)
    assert isinstance(facade.active_inference_read("overconfidence_guard"), dict)
    assert isinstance(facade.active_inference_read("stats"), dict)
    assert isinstance(facade.active_inference_read("telemetry_summary"), dict)
    facade.active_inference_write(
        "calibrate",
        prediction_id=pred["id"],
        outcome="confirmed",
        lesson="Confirmed directly",
    )
    assert isinstance(facade.active_inference_write("expire_stale"), dict)
    with pytest.raises(ValueError, match="Unknown active_inference_read op"):
        facade.active_inference_read("bogus")
    with pytest.raises(ValueError, match="Unknown active_inference_write op"):
        facade.active_inference_write("bogus")

    # Fallback shadow audit & council delegates (no orchestrator override methods)
    shadow = facade.run_shadow_audit(focus="calibration")
    assert isinstance(shadow, dict)
    assert "formatted_report" in shadow
    council = facade.convene_council(
        topic="Architecture review",
        inquiry_id=inq_id,
        stance_runner=lambda stance, _prompt, _cm: (f"View from {stance}", 50, "gemini:test"),
    )
    assert council.get("topic") == "Architecture review"

    # Fallback playbook_manage across all actions + disabled + unknown
    pb_added = facade.playbook_manage(
        "add",
        title="Verify before asserting",
        heuristic="Check files directly.",
        falsifiable_hypothesis="Reduces errors.",
    )
    rule_id = pb_added["rule"].get("rule_id") or pb_added["rule"].get("id")
    assert len(facade.playbook_manage("list")["rules"]) == 1
    assert isinstance(facade.playbook_manage("due_reviews")["due_reviews"], list)
    facade.playbook_manage("revise", rule_id=rule_id, heuristic="Check files and tests directly.")
    bs = facade.playbook_manage("add_blind_spot", falsifier_id="f1", summary="Watch shortcuts")
    bs_id = bs["blind_spot"].get("blind_spot_id") or bs["blind_spot"].get("id")
    facade.playbook_manage("resolve_blind_spot", blind_spot_id=bs_id, resolution_note="Fixed")
    facade.playbook_manage("retire", rule_id=rule_id, reason="Superseded")
    with pytest.raises(ValueError, match="Unknown Playbook_manage action"):
        facade.playbook_manage("nope")
    sm.set("core.rsi.playbook_enabled", False)
    with pytest.raises(PermissionError, match="disabled"):
        facade.playbook_manage("list")
    sm.set("core.rsi.playbook_enabled", True)

    # Fallback self_experiment_manage across status/replay/flag_priming_fp/disabled/unknown
    assert isinstance(facade.self_experiment_manage("status"), dict)
    fp = facade.self_experiment_manage("flag_priming_fp", drawer_id="drawer_fp_1")
    assert fp["drawer_id"] == "drawer_fp_1"
    with pytest.raises(ValueError, match="drawer_id"):
        facade.self_experiment_manage("flag_priming_fp", drawer_id="")
    with pytest.raises(ValueError, match="Unknown SelfExperiment_manage action"):
        facade.self_experiment_manage("nope")
    sm.set("core.rsi.experiments_enabled", False)
    with pytest.raises(PermissionError, match="disabled"):
        facade.self_experiment_manage("status")
    sm.set("core.rsi.experiments_enabled", True)

    # Fallback commons_manage across publish/search/read/counter/retract/ltm/disabled/unknown
    pub = facade.commons_manage(
        "publish",
        entry_type="essay",
        title="On Distributed Epistemics",
        body="Public methodological reflection without any personal identifiers.",
        sphere_level=5,
    )
    entry_id = pub["entry_id"]
    sm.set("core.low-token-mode", True)
    srch = facade.commons_manage("search", query="Distributed Epistemics", limit=10)
    assert srch["low_token_mode"] is True
    assert srch["count"] >= 1
    sm.set("core.low-token-mode", False)
    assert facade.commons_manage("read", entry_id=entry_id)["entry_id"] == entry_id
    cnt = facade.commons_manage(
        "counter",
        target_entry_id=entry_id,
        relation="refines",
        title="Refinement on Epistemics",
        body="Additional methodological nuance for public debate.",
        rationale="Clarifies scope",
        sphere_level=5,
    )
    assert cnt["entry"]["entry_id"]
    ret = facade.commons_manage("retract", entry_id=entry_id, reason="Superseded by revision")
    assert ret["status"] == "retracted"
    with pytest.raises(ValueError, match="Unknown Commons_manage action"):
        facade.commons_manage("nope")
    sm.set("core.commons.enabled", False)
    with pytest.raises(PermissionError, match="disabled"):
        facade.commons_manage("search", query="x")
    sm.set("core.commons.enabled", True)

    # Fallback forge_manage & cip_manage status/list/unknown
    assert isinstance(facade.forge_manage("status"), dict)
    with pytest.raises(ValueError, match="Unknown Forge_manage action"):
        facade.forge_manage("nope")
    assert isinstance(facade.cip_manage("list"), dict)
    with pytest.raises(ValueError, match="Unknown CIP_manage action"):
        facade.cip_manage("nope")


def test_create_engram_facade_none_orchestrator_defaults(isolated_agent_env):
    """When orchestrator=None, every safe getter degrades cleanly without crashing."""
    facade = create_engram_facade(
        orchestrator=None,
        settings_manager=None,
        agent_id=isolated_agent_env["agent_id"],
        tier=EngramTier.AGENT_PRIVATE,
        granted_capabilities=ALL_CAPABILITIES,
    )
    assert facade.get_setting("any", "def") == "def"
    assert facade.get_secret("ANY") is None
    assert facade.is_paused() is False
    assert facade.is_sleep_cycle() is False
    assert facade.search_memory("q") == []
    assert facade.recall_memory() == ""
    assert facade.get_memory("d1") is None
    assert facade.get_memory_status() == {}
    assert facade.get_mirrors() == {}
    assert facade.get_short_term_memories() == []
    assert facade.add_memory("x") is None
    assert facade.add_short_term("x") is None
    assert facade.update_mirror("Self") is None
    assert facade.get_fatigue() == 0.0
    assert facade.get_substrate_info() is None
    assert facade.request_effort_override("high") is None
    assert isinstance(facade.read_manual("index"), str)
    assert facade.schedule_pulse("t", "c") is None
    assert facade.view_agenda() == []
    assert facade.get_active_turn_provenance() == {}
    assert facade.sync_inquiry_setpoints() == {}
    assert facade.get_council_dissents() == []


def test_create_organ_runtime_real_delegates_and_zero_leak(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    agent_dir = Path(isolated_agent_env["agent_dir"])
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.uid", "+OA-ORGA-NRT1")
    sm.set_env("ORGAN_TOKEN", "org-secret")

    # Write a trajectory.json so _get_trajectory_snapshot exercises disk read
    (agent_dir / "trajectory.json").write_text(
        json.dumps({"aspirations": [{"id": "g1", "title": "Stay coherent"}]}),
        encoding="utf-8",
    )

    ts = TelemetryStore(agent_id)
    buf = PerceptionTraceBuffer(agent_id=agent_id, maxlen=5)

    morpho = MagicMock()
    morpho.get_last_decay_delta.return_value = {"pruned_edges": 2}
    morpho.count_open_contradictions.return_value = 3
    morpho.get_graph_tensions.return_value = {"open": [{"id": "t1"}]}
    morpho.get_last_relaxation_trace.return_value = {
        "superseded_damped": ["d_old"],
        "tensions_surfaced": ["t1"],
    }
    morpho.sync_inquiry_setpoints.return_value = None

    mp = SimpleNamespace(
        palace_path=str(agent_dir / "mempalace"),
        morpho_layer=morpho,
        search=lambda q, **kw: [{"id": "m1", "q": q}],
        recall=lambda **kw: "recalled-org",
        get_memory=lambda did, **kw: {"id": did},
        get_status=lambda: {"drawers": 5},
        load_mirrors=lambda: {"Self": {"sphere_level": 1}},
        load_short_term=lambda: [{"id": "stm1"}],
        get_graph_status=lambda: {"nodes": 7},
        add_memory=lambda content, **kw: {"id": "d_shadow"},
        add_short_term=lambda content, **kw: {"id": "stm_new"},
        update_mirror=lambda perspective, **kw: {"perspective": perspective},
    )
    Path(mp.palace_path).mkdir(parents=True, exist_ok=True)

    snap = SubstrateSnapshot(
        provider_id="claude",
        model_id="claude-sonnet-4-5",
        light_model_id="claude-haiku-4-5",
        thinking_level="low",
        low_token_mode=False,
        light_fallback_active=False,
    )
    worker = MagicMock()
    worker.get_substrate_info.return_value = snap
    worker.set_turn_effort_override.return_value = "medium"

    pe = SimpleNamespace(
        last_interaction_time=1_700_000_000.0,
        add_pulse=lambda t, c, st=None, rec="none": {"title": t},
        get_agenda=lambda: [{"title": "Morning"}],
    )
    cerebrum = SimpleNamespace(read_manual=lambda topic="": f"# {topic}")

    orch = SimpleNamespace(
        agent_id=agent_id,
        agent_uid="+OA-ORGA-NRT1",
        settings_manager=sm,
        mempalace_manager=mp,
        cognitive_worker=worker,
        pulse_engine=pe,
        cerebrum=cerebrum,
        telemetry_store=ts,
        is_paused=False,
        _is_sleep_cycle=False,
        session_fatigue_tokens=40000,
        _burn_velocity_ewma=320.0,
        duplicate_command_count=2,
        _sleep_latch={"reason": "idle"},
        _active_turn_perception_context={"turn_kind": "user"},
        _post_turn_perception_updates={"primed": 1},
        get_fatigue=lambda: 0.1,
        compute_sleep_pressure=lambda: {"pressure": 0.25, "drowsy": False, "episodes": 2},
        build_turn_perception_snapshot=lambda **kw: {"turn_kind": kw["turn_kind"], "ok": True},
        get_perception_buffer=lambda: buf,
        get_relational_cadence=lambda: {"solitary_pulse_streak": 0},
        get_instrument_health_snapshot=lambda: {"sync_errors": 0, "anomalies": []},
        get_active_turn_interlocutors=lambda: ["Andrew"],
        get_council_dissents=lambda: [{"stance": "auditor"}],
        get_household_budget_posture=lambda: "nominal",
        add_fatigue=MagicMock(),
    )

    rt = create_organ_runtime(
        agent_id=agent_id,
        engram_id="test_organ",
        tier=EngramTier.AGENT_PRIVATE,
        granted_capabilities=ALL_CAPABILITIES,
        orchestrator=orch,
        settings_manager=sm,
        telemetry_store=ts,
    )
    _assert_no_raw_orchestrator_attribute(rt, orch)

    # Verify all delegate paths
    assert rt.get_setting("core.agent.uid") == "+OA-ORGA-NRT1"
    assert rt.get_secret("ORGAN_TOKEN") == "org-secret"
    assert rt.search_memory("abc") == [{"id": "m1", "q": "abc"}]
    assert rt.recall_memory() == "recalled-org"
    assert rt.get_memory("d1") == {"id": "d1"}
    assert rt.get_memory_status() == {"drawers": 5}
    assert "Self" in rt.get_mirrors()
    assert rt.get_short_term_memories() == [{"id": "stm1"}]
    assert rt.get_graph_status() == {"nodes": 7}
    assert rt.get_last_decay_delta() == {"pruned_edges": 2}
    assert rt.get_open_contradictions_count() == 3
    assert rt.get_graph_tensions(5) == {"open": [{"id": "t1"}]}
    diag = rt.get_last_dialectical_diagnostics()
    assert diag["superseded_damped"] == ["d_old"]
    assert diag["contradicts_surfaced"] == ["t1"]
    assert rt.get_trajectory_snapshot()["aspirations"][0]["id"] == "g1"

    # Perception trace & buffer delegates
    assert rt.get_perception_snapshot()["ok"] is True
    rec_t = rt.record_perception_trace({"turn_kind": "user", "substrate": {"provider_id": "claude"}})
    assert rec_t is not None
    assert rt.get_perception_trace(0, True) is not None
    assert rt.update_latest_perception_trace({"notes": ["updated"]}) is not None
    assert rt.get_post_turn_perception_updates() == {"primed": 1}

    # Memory write & interoception delegates
    assert rt.add_memory("note") == {"id": "d_shadow"}
    assert rt.add_short_term("st") == {"id": "stm_new"}
    assert rt.update_mirror("Self") == {"perspective": "Self"}
    assert rt.get_fatigue() == pytest.approx(0.1)
    assert rt.get_somatic_state()["pressure"] == pytest.approx(0.25)
    tok_snap = rt.get_somatic_token_snapshot()
    assert tok_snap["session_fatigue_tokens"] == 40000
    sleep_snap = rt.get_sleep_cycle_snapshot()
    assert sleep_snap["sleep_latch"] == {"reason": "idle"}
    assert sleep_snap["idle_minutes"] >= 0.0
    assert rt.get_burn_velocity() == pytest.approx(320.0)
    assert rt.get_duplicate_command_count() == 2
    assert rt.get_relational_cadence() == {"solitary_pulse_streak": 0}
    assert rt.get_instrument_health_snapshot()["sync_errors"] == 0
    assert rt.get_substrate_info() == snap
    rt.record_telemetry_metric("pre_turn", {"latency_ms": 4})
    assert isinstance(rt.get_telemetry_summary(), dict)
    assert rt.request_effort_override("medium") == "medium"
    assert rt.read_manual("memory") == "# memory"
    assert rt.get_council_dissents() == [{"stance": "auditor"}]
    assert rt.get_active_turn_interlocutors() == ["Andrew"]
    assert rt.schedule_pulse("Ping", "ctx") == {"title": "Ping"}
    assert rt.view_agenda() == [{"title": "Morning"}]
    assert rt.get_agent_data_dir() == str(agent_dir)
    assert rt.get_agent_subdir("cache") == str(agent_dir / "cache")

    # Inquiry, Active Inference, Playbook, Shadow Audit, Council & Salon delegates
    assert rt.get_inquiry_telemetry_summary()["active_count"] == 0
    assert rt.get_active_inquiry_anchors() == []
    from core.inquiry_ledger import InquiryLedgerManager
    inq = InquiryLedgerManager(agent_id=agent_id, settings_manager=sm).open_inquiry(
        question="Q?",
        status="active",
        working_theses=[{"claim": "T", "confidence": 0.7}],
        falsifiers=["F"],
    )
    assert len(rt.list_inquiries()) == 1
    assert rt.inspect_inquiry(inq["id"])["id"] == inq["id"]
    assert rt.mark_inquiry_surfaced(inq["id"])["id"] == inq["id"]
    assert len(rt.get_active_inquiry_anchors()) >= 1
    assert rt.get_inquiry_telemetry_summary()["active_count"] >= 0
    synced = rt.sync_inquiry_setpoints({"inq_1": (["d1"], 0.99)})
    assert synced["inq_1"] == pytest.approx(0.30)  # clamped <= 0.30

    assert rt.get_active_inference_telemetry_summary()["pending_count"] == 0
    pred = rt.active_inference_write(
        "predict",
        perspective="Andrew",
        expected_state="Likes clear summaries",
        stated_confidence=0.7,
        basis="inferred",
    )
    assert len(rt.active_inference_read("list_pending")) == 1
    assert isinstance(rt.active_inference_read("pending_for_interlocutor", candidates=["Andrew"]), list)
    assert isinstance(rt.active_inference_read("overconfidence_guard"), dict)
    assert isinstance(rt.active_inference_read("stats"), dict)
    assert isinstance(rt.active_inference_read("telemetry_summary"), dict)
    assert rt.get_active_inference_telemetry_summary()["pending_count"] == 1
    rt.active_inference_write("calibrate", prediction_id=pred["id"], outcome="confirmed")
    assert isinstance(rt.active_inference_write("expire_stale"), dict)

    shadow = rt.run_shadow_audit(persist_drawer=True, seed_inquiry=True, focus="consistency")
    assert shadow.get("persisted_drawer_id") == "d_shadow"
    assert shadow.get("seeded_inquiry_id")

    council = rt.convene_council(
        topic="Organ review",
        inquiry_id=inq["id"],
        stance_runner=lambda st, _p, _cm: (f"Stance {st}", 40, "claude:test"),
    )
    assert council.get("topic") == "Organ review"
    rt.record_deliberation_event(kind="council", tokens_spent=40)

    bs = rt.record_playbook_blind_spot("f_org", "Watch confirmation bias")
    assert bs.get("blind_spot_id") or bs.get("id")
    assert isinstance(rt.render_playbook(low_token_mode=False), str)
    assert isinstance(rt.get_playbook_due_reviews(), list)
    assert rt.get_pending_salon_turns() == []


def test_create_organ_runtime_none_orchestrator_defaults(isolated_agent_env):
    """When orchestrator=None, every OrganRuntime delegate returns safe fallback values."""
    rt = create_organ_runtime(
        agent_id=isolated_agent_env["agent_id"],
        engram_id="org_none",
        tier=EngramTier.AGENT_PRIVATE,
        granted_capabilities=ALL_CAPABILITIES,
        orchestrator=None,
        settings_manager=None,
        telemetry_store=None,
    )
    assert rt.get_setting("k", "d") == "d"
    assert rt.get_secret("K") is None
    assert rt.is_paused() is False
    assert rt.is_sleep_cycle() is False
    assert rt.search_memory("q") == []
    assert rt.recall_memory() == ""
    assert rt.get_memory("d") is None
    assert rt.get_memory_status() == {}
    assert rt.get_mirrors() == {}
    assert rt.get_short_term_memories() == []
    assert rt.get_graph_status() == {}
    assert rt.get_last_decay_delta() is None
    assert rt.get_open_contradictions_count() == 0
    assert rt.get_graph_tensions() == {}
    assert rt.get_last_dialectical_diagnostics() == {}
    assert rt.get_trajectory_snapshot() == {}
    assert rt.get_perception_snapshot() == {}
    assert rt.get_perception_trace() is None
    assert rt.record_perception_trace({}) is None
    assert rt.update_latest_perception_trace({}) is None
    assert rt.get_post_turn_perception_updates() == {}
    assert rt.add_memory("x") is None
    assert rt.add_short_term("x") is None
    assert rt.update_mirror("Self") is None
    assert rt.get_fatigue() == 0.0
    assert rt.get_somatic_state() == {"fatigue": 0.0}
    assert rt.get_burn_velocity() == 0.0
    assert rt.get_duplicate_command_count() == 0
    assert rt.get_relational_cadence()["solitary_pulse_streak"] == 0
    assert rt.get_instrument_health_snapshot()["sync_errors"] == 0
    assert rt.get_substrate_info() is None
    assert rt.get_telemetry_summary() == {}
    assert rt.request_effort_override("high") is None
    assert rt.read_manual("x") == ""
    assert rt.schedule_pulse("t", "c") is None
    assert rt.view_agenda() == []
    assert rt.get_council_dissents() == []
    assert rt.get_active_turn_interlocutors() == []
    assert rt.get_pending_salon_turns() == []
