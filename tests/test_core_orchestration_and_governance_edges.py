"""High-value behavioural tests for core orchestration, governance, browser interaction, and telemetry edges.

Exercises uncovered behavioural branches across:
- `cerebrum.py`: JSON schema type validation, `read_manual_topic`, `_load_tools_legacy_dir`
- `chatroom_notifier.py`: all 4 household budget posture tiers & fatigue extraction fallbacks
- `chatroom_manager.py`: `set_room_mode` roundtable <-> salon transitions & validation
- `internal_council.py`: `resolve_stances`, `build_deliberation_brief`, `resolve_council_config`, pre-flight gates
- `active_inference.py`: `_hydrate_stats` backfill + calibration math, `expand_interlocutor_candidates`, corrupt JSON quarantine
- `inquiry_ledger.py`: `record_ethical_case` (new + attach + validation)
- `orchestrator.py`: `record_api_usage`, `_init_interoception_cadence`, `sync_inquiry_setpoints`,
  `get_instrument_health_snapshot`, `run_shadow_audit`
- `engram_manager.py`: `restore_engram_rollback` (canonical + legacy `.rollback_*` + corrupt skip), `fork_to_agent`
- `browser_manager.py`: headless async Playwright interaction semantics (`_on_download_async`, `_extract_pruned_tree_async`,
  `_bezier_move_mouse`, `_navigate_async`, `_go_back_async`, `_go_forward_async`, `_click_async`,
  `_upload_async`, `_select_async`, `_hover_async`, `_click_coordinates_async`, `_press_key_async`)
- `telemetry_store.py`: `compute_morpho_graph_metrics` (triangle clustering, giant component, orphan ratio, mock fallback)
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from core.active_inference import PredictionLedger, _hydrate_stats, expand_interlocutor_candidates
from core.base_cognitive_worker import TurnUsage
from core.browser_manager import BrowserManager
from core.cerebrum import (
    Cerebrum,
    _check_json_schema_type,
    _validate_tool_arguments,
    read_manual_topic,
)
from core.chatroom_manager import ChatroomManager
from core.chatroom_notifier import ChatroomWatchNotifier
from core.engram_manager import EngramCapabilityError, EngramGovernanceError, EngramManager, EngramTier
from core.inquiry_ledger import InquiryLedgerManager
from core.internal_council import (
    CouncilStanceSpec,
    build_deliberation_brief,
    resolve_council_config,
    resolve_stances,
    run_internal_council,
)
from core.orchestrator import AmityOrchestrator
from core.settings_manager import SettingsManager
from core.telemetry_store import TelemetryStore, compute_morpho_graph_metrics


# =============================================================================
# 1. Cerebrum schema validation, manual topics & legacy tool dir
# =============================================================================


def test_cerebrum_schema_validation_manual_topics_and_legacy_loader(isolated_agent_env, tmp_path):
    # _check_json_schema_type across all GenAI types + error paths
    assert _check_json_schema_type("hi", "STRING", {}) is None
    assert "expected STRING" in _check_json_schema_type(42, "STRING", {})
    assert _check_json_schema_type(7, "INTEGER", {}) is None
    assert "expected INTEGER" in _check_json_schema_type(True, "INTEGER", {})
    assert _check_json_schema_type(3.14, "NUMBER", {}) is None
    assert "expected NUMBER" in _check_json_schema_type(False, "NUMBER", {})
    assert _check_json_schema_type(True, "BOOLEAN", {}) is None
    assert "expected BOOLEAN" in _check_json_schema_type("true", "BOOLEAN", {})
    assert _check_json_schema_type({"k": 1}, "OBJECT", {}) is None
    assert "expected OBJECT" in _check_json_schema_type([1], "OBJECT", {})
    assert _check_json_schema_type(["a", "b"], "ARRAY", {"items": {"type": "STRING", "enum": ["a", "b"]}}) is None
    assert "expected ARRAY" in _check_json_schema_type("not-list", "ARRAY", {})
    assert "item[1]" in _check_json_schema_type(["a", 99], "ARRAY", {"items": {"type": "STRING"}})
    assert "not in allowed enum" in _check_json_schema_type(
        ["a", "z"], "ARRAY", {"items": {"type": "STRING", "enum": ["a", "b"]}}
    )
    assert _check_json_schema_type("anything", "", {}) is None

    # _validate_tool_arguments checks unknown keys, missing required, invalid enum & valid pass
    decl = {
        "name": "Demo_run",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "mode": {"type": "STRING", "enum": ["fast", "deep"]},
                "count": {"type": "INTEGER"},
            },
            "required": ["mode"],
        },
    }
    parsed, err = _validate_tool_arguments(decl, {"mode": "fast", "count": 2})
    assert err is None and parsed == {"mode": "fast", "count": 2}
    _, err_missing = _validate_tool_arguments(decl, {"count": 1})
    assert err_missing and "mode" in err_missing
    _, err_type = _validate_tool_arguments(decl, {"mode": "fast", "count": True})
    assert err_type and "INTEGER" in err_type

    # read_manual_topic: index, inline extra topic, file-based extra topic, missing file, unknown key
    man_dir = tmp_path / "manual"
    man_dir.mkdir()
    extra_md = man_dir / "custom_guide.md"
    extra_md.write_text("# Custom Guide\nAlways verify state.", encoding="utf-8")
    extra_topics = {
        "inline_guide": {"summary": "Inline summary", "content": "Inline body text."},
        "file_guide": {"summary": "File summary", "file": str(extra_md)},
        "missing_guide": {"summary": "Missing summary", "file": str(man_dir / "nope.md")},
    }
    extra_aliases = {"ig": "inline_guide"}

    idx_txt = read_manual_topic(
        manual_dir=str(man_dir),
        topic="index",
        extra_topics=extra_topics,
        extra_aliases=extra_aliases,
    )
    assert "inline_guide" in idx_txt and "file_guide" in idx_txt
    assert read_manual_topic(manual_dir=str(man_dir), topic="ig", extra_topics=extra_topics, extra_aliases=extra_aliases) == "Inline body text."
    assert "Always verify state." in read_manual_topic(manual_dir=str(man_dir), topic="file_guide", extra_topics=extra_topics)
    assert "missing" in read_manual_topic(manual_dir=str(man_dir), topic="missing_guide", extra_topics=extra_topics).lower()
    assert "Unknown manual topic" in read_manual_topic(manual_dir=str(man_dir), topic="nonexistent_xyz", extra_topics=extra_topics)

    # _load_tools_legacy_dir with missing custom dir creates dir cleanly, and handles reload without crashing
    legacy_dir = tmp_path / "custom_legacy_skills"
    cerebrum = Cerebrum(orchestrator=None, skills_dir=str(legacy_dir))
    assert cerebrum._use_engram_discovery is False
    cerebrum._load_tools_legacy_dir(is_reload=False)
    assert legacy_dir.is_dir()
    # Add a non-importable dummy python file so error path is exercised cleanly
    (legacy_dir / "broken_nonexistent_module_xyz.py").write_text("x = 1\n", encoding="utf-8")
    cerebrum._load_tools_legacy_dir(is_reload=True)


# =============================================================================
# 2. ChatroomNotifier extraction tiers + ChatroomManager mode switching
# =============================================================================


def test_chatroom_notifier_extractors_and_manager_mode_switching(isolated_agent_env, tmp_path):
    # _extract_household_budget_posture: all 4 fallback tiers + empty
    o1 = SimpleNamespace(get_household_budget_posture=lambda: "  CRITICAL ")
    assert ChatroomWatchNotifier._extract_household_budget_posture(o1) == "critical"

    o2 = SimpleNamespace(
        get_household_budget_posture=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        get_household_budget_status=lambda: {"posture": "CONSTRAINED"},
    )
    assert ChatroomWatchNotifier._extract_household_budget_posture(o2) == "constrained"

    o3 = SimpleNamespace(
        collect_interoception_state=lambda: {"dimensions": {"household_budget": {"posture": "Elevated"}}},
    )
    assert ChatroomWatchNotifier._extract_household_budget_posture(o3) == "elevated"

    sm = SettingsManager(agent_id=isolated_agent_env["agent_id"])
    sm.set("core.budget.posture", "nominal")
    o4 = SimpleNamespace(settings_manager=sm)
    assert ChatroomWatchNotifier._extract_household_budget_posture(o4) == "nominal"
    assert ChatroomWatchNotifier._extract_household_budget_posture(SimpleNamespace()) == ""

    # _extract_fatigue_ratio: settings cap + low-token halving + attribute fallback + get_fatigue fallback
    sm.set("core.somatic.token-usage-limit", 200000)
    o_fat = SimpleNamespace(session_fatigue_tokens=50000, settings_manager=sm)
    assert ChatroomWatchNotifier._extract_fatigue_ratio(o_fat, low_token=False) == pytest.approx(0.25)
    assert ChatroomWatchNotifier._extract_fatigue_ratio(o_fat, low_token=True) == pytest.approx(0.50)

    o_attr = SimpleNamespace(session_fatigue_tokens=20000, max_tokens=100000)
    assert ChatroomWatchNotifier._extract_fatigue_ratio(o_attr, low_token=False) == pytest.approx(0.20)

    o_default_cap = SimpleNamespace(session_fatigue_tokens=40000)
    assert ChatroomWatchNotifier._extract_fatigue_ratio(o_default_cap, low_token=False) == pytest.approx(0.10)

    o_fn = SimpleNamespace(get_fatigue=lambda: 0.65)
    assert ChatroomWatchNotifier._extract_fatigue_ratio(o_fn, low_token=False) == pytest.approx(0.65)
    assert ChatroomWatchNotifier._extract_fatigue_ratio(SimpleNamespace(), low_token=False) == 0.0

    # ChatroomManager.set_room_mode transitions & listener event + validation
    cm = ChatroomManager(db_path=str(tmp_path / "chatrooms.db"))
    events = []
    cm.register_listener(events.append)
    room_id = cm.create_chatroom("Salon Test Room", purpose="Debate", members=[("a1", "agent"), ("a2", "agent")])

    with pytest.raises(ValueError, match="Invalid chatroom mode"):
        cm.set_room_mode(room_id, "invalid_mode")
    with pytest.raises(ValueError, match="not found"):
        cm.set_room_mode(999999, "standard")

    updated = cm.set_room_mode(room_id, "dialectical_salon", salon_config={"max_rounds": 4, "fatigue_cutoff": 0.65})
    assert updated["mode"] == "dialectical_salon"
    assert cm.get_room_salon_config(room_id)["max_rounds"] == 4
    assert any(ev.get("event") == "room_updated" and ev.get("mode") == "dialectical_salon" for ev in events)

    reverted = cm.set_room_mode(room_id, "standard")
    assert reverted["mode"] == "standard"


# =============================================================================
# 3. Internal Council stance resolution, brief building & pre-flight gates
# =============================================================================


def test_internal_council_stances_brief_config_and_preflight(isolated_agent_env):
    sm = SettingsManager(agent_id=isolated_agent_env["agent_id"])
    cfg = resolve_council_config(sm)
    assert cfg.council_max_stances >= 2

    # Default resolution, spec dedupe, dict alias + custom dict, string alias + custom string, padding to >= 2
    defaults = resolve_stances(None, max_stances=3)
    assert len(defaults) == 3

    custom_spec = CouncilStanceSpec(stance_id="formal_verifier", label="Formal Verifier", obligation="Verify invariants.")
    mixed = resolve_stances(
        [
            custom_spec,
            custom_spec,  # deduped
            {"stance_id": "skeptic", "label": "Skeptic"},  # alias -> default
            {"stance_id": "ecological_lens", "label": "Eco Lens", "obligation": "Check biosphere risk."},
            "adversarial_reviewer",
        ],
        max_stances=3,
    )
    assert len(mixed) == 3
    assert mixed[0].stance_id == "formal_verifier"

    padded = resolve_stances(["only_one_custom_stance"], max_stances=2)
    assert len(padded) == 2 and padded[0].stance_id == "only_one_custom_stance"

    brief = build_deliberation_brief(
        "Should we migrate storage format?",
        core_values=["Truthfulness", "Zero data loss"],
        inquiry_excerpt={"question": "Does migration break old backups?", "working_theses": ["Keep v1 reader"]},
        mirror_excerpts=[{"perspective": "User", "subjective_view": "Needs reliable restores"}],
    )
    assert "Should we migrate storage format?" in brief
    assert "Zero data loss" in brief

    # Pre-flight block when disabled or high fatigue, plus real stance_runner execution
    sm.set("core.deliberation.council_enabled", False)
    res_disabled = run_internal_council(
        topic="Test topic",
        worker=MagicMock(),
        settings_manager=sm,
        fatigue_ratio=0.1,
    )
    assert bool(res_disabled.skipped_reason)

    sm.set("core.deliberation.council_enabled", True)
    res_fatigued = run_internal_council(
        topic="Test topic",
        worker=MagicMock(),
        settings_manager=sm,
        fatigue_ratio=0.95,
    )
    assert bool(res_fatigued.skipped_reason)

    # Successful bounded execution with custom stance_runner & token billing
    billed = []
    res_ok = run_internal_council(
        topic="Evaluate archival policy",
        worker=MagicMock(),
        settings_manager=sm,
        fatigue_ratio=0.1,
        bill_tokens_cb=billed.append,
        stance_runner=lambda stance, **kw: {
            "text": f"Structured critique from {stance.stance_id}: examine falsifiers and retention costs.",
            "tokens": 120,
            "prompt_tokens": 80,
            "completion_tokens": 40,
            "model": "gemini-3.8-flash",
        },
    )
    assert not res_ok.skipped_reason
    assert len(res_ok.stances) >= 2
    assert sum(billed) >= 240


# =============================================================================
# 4. Active Inference hydration & Inquiry Ledger ethical cases
# =============================================================================


def test_active_inference_hydrate_stats_candidates_and_ethical_cases(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    palace_dir = Path(isolated_agent_env["agent_dir"]) / "mempalace"
    palace_dir.mkdir(parents=True, exist_ok=True)

    # _hydrate_stats backfills from raw predictions when calibration_stats is empty
    raw_data = {
        "predictions": [
            {
                "id": "p1",
                "status": "calibrated",
                "basis": "inferred",
                "stated_confidence": 0.9,
                "outcome": "contradicted",
                "sphere_level": 2,
            },
            {
                "id": "p2",
                "status": "calibrated",
                "basis": "observed",
                "stated_confidence": 0.8,
                "outcome": "confirmed",
                "outcome_score": 1.0,
                "brier_score": 0.04,
                "sphere_level": 4,
            },
            {"id": "p3", "status": "expired"},
            {"id": "p4", "status": "calibrated", "basis": "unknown_basis", "stated_confidence": "bad", "sphere_level": "bad"},
        ]
    }
    stats = _hydrate_stats(raw_data)
    assert stats["calibrated_count"] == 3
    assert stats["expired_count"] == 1
    assert stats["by_basis"]["inferred"]["count"] == 2
    assert stats["by_basis"]["observed"]["count"] == 1
    assert "4" in stats["by_sphere"]

    # Already-populated by_basis with zero calibrated_count reconciles calibrated_count
    raw_data2 = {
        "calibration_stats": {
            "by_basis": {"observed": {"count": 2, "score_sum": 1.5, "conf_sum": 1.4, "brier_sum": 0.1}},
            "by_sphere": {"3": {"count": 2, "score_sum": 1.5, "conf_sum": 1.4, "brier_sum": 0.1, "by_basis": {"observed": {"count": 2}}}},
            "calibrated_count": 0,
            "expired_count": 1,
        },
        "predictions": [],
    }
    stats2 = _hydrate_stats(raw_data2)
    assert stats2["calibrated_count"] == 2

    # expand_interlocutor_candidates resolves canonical names + AddressBookManager aliases
    from core.address_book import AddressBookManager

    ab = AddressBookManager(agent_id=agent_id)
    ab.add_contact("+27821234567", "Andrew", relationship="Creator", custom_fields={"email": "andrew@example.com"})
    cands = expand_interlocutor_candidates(["+27821234567", "andrew@example.com"], address_book=ab)
    assert any("andrew" in c.lower() for c in cands)

    # Corrupt predictions.json quarantine on PredictionLedger load (fail-closed, then clean recovery)
    pred_file = palace_dir / "predictions.json"
    pred_file.write_text("{corrupt json", encoding="utf-8")
    ledger = PredictionLedger(palace_path=str(palace_dir))
    with pytest.raises(RuntimeError, match="quarantined"):
        ledger.list_pending()
    assert len(list(palace_dir.glob("predictions.json.corrupt.*"))) == 1
    assert ledger.list_pending() == []

    # InquiryLedgerManager.record_ethical_case: open new ethical case, then attach update to existing inquiry_id
    sm = SettingsManager(agent_id=agent_id)
    ilm = InquiryLedgerManager(agent_id=agent_id, settings_manager=sm)
    with pytest.raises(ValueError, match="non-empty 'question'"):
        ilm.record_ethical_case(
            question="",
            competing_spheres=[{"sphere": 2, "stake": "Privacy"}, {"sphere": 4, "stake": "Transparency"}],
        )

    case_rec = ilm.record_ethical_case(
        question="How should private user logs balance household observability?",
        competing_spheres=[
            {"sphere": 2, "stake": "Individual privacy"},
            {"sphere": 3, "stake": "Household diagnostic visibility"},
        ],
        frameworks_considered=["deontology", "care_ethics"],
        decision_made="Store only non-PII counters in shared telemetry",
        dissenting_consideration="Debugging rare crashes takes longer without raw transcripts",
        predicted_ripples="Higher user trust with minimal diagnostic cost",
        falsifiers=["Household users report opaque failures across 2 consecutive releases"],
        linked_drawers=["drawer_eth_1"],
    )
    assert case_rec["domain"] == "ethics"
    assert case_rec["status"] == "active"
    assert case_rec["ethical_case"]["case_status"] == "deliberated"

    updated_case = ilm.record_ethical_case(
        inquiry_id=case_rec["id"],
        competing_spheres=[
            {"sphere": 2, "stake": "Individual privacy"},
            {"sphere": 3, "stake": "Household diagnostic visibility"},
        ],
        decision_made="Retain non-PII policy after review",
        retrospective_outcome="Zero privacy incidents across 30 days",
        case_status="reviewed",
        linked_drawers=["drawer_eth_2"],
    )
    assert "drawer_eth_2" in updated_case["linked_drawers"]
    assert updated_case["ethical_case"]["case_status"] == "reviewed"


# =============================================================================
# 5. Orchestrator governance/telemetry/health helpers (headless, zero LLM calls)
# =============================================================================


def test_orchestrator_telemetry_cadence_setpoints_health_and_shadow_audit(isolated_agent_env, tmp_path):
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.api-provider", "gemini")
    sm.set("core.low-token-mode", False)
    sm.set("core.tools.email", True)
    sm.set("core.auto-pulse.email.pulse-all-emails", False)
    sm.set("core.auto-pulse.email.whitelist", ["boss@example.com"])
    sm.set("core.tools.whatsapp", True)
    sm.set("core.auto-pulse.pulse-on-mentions", True)
    sm.set("core.tools.chatroom", True)
    sm.save()

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.telemetry_store = TelemetryStore(agent_id=agent_id)
    orch._is_user_interaction = True
    orch._in_sleep_cycle = False
    orch._active_turn_provenance = None
    orch.session_fatigue_tokens = 12000
    orch.max_tokens = 200000
    orch._burn_velocity_ewma = 0.0
    orch._last_relational_turn_utc = None
    orch._solitary_pulse_streak = 0
    orch._instrument_errors = {"calendar": "OAuth token expired"}
    orch.organ_host = None
    orch.mempalace_manager = None

    # 1. record_api_usage (dict + TurnUsage + None)
    orch.record_api_usage(None)
    orch.record_api_usage(
        {
            "provider_id": "",
            "model_id": "gemini-3.8-flash",
            "prompt_tokens": 1000,
            "cached_read_tokens": 400,
            "output_tokens": 200,
            "total_api_tokens": 1200,
            "effective_billed_tokens": 840,
            "fatigue_delta_tokens": 840,
        }
    )
    orch.record_api_usage(
        TurnUsage(
            provider_id="gemini",
            model_id="gemini-3.8-flash",
            prompt_tokens=500,
            output_tokens=100,
            total_api_tokens=600,
            effective_billed_tokens=600,
            fatigue_delta_tokens=600,
        ),
        turn_kind="subagent",
    )
    summary = orch.telemetry_store.get_summary()
    assert summary["tokens"]["rolling_24h_tokens"] >= 1440

    # 2. _init_interoception_cadence hydrates from somatic_state.json
    somatic_path = Path(isolated_agent_env["agent_dir"]) / "somatic_state.json"
    somatic_path.write_text(
        json.dumps(
            {
                "cadence": {
                    "last_relational_turn_utc": "2026-12-08T09:00:00+00:00",
                    "solitary_pulse_streak": 3,
                },
                "dimensions": {"token_fatigue": {"burn_velocity_tok_per_turn": 1450.5}},
            }
        ),
        encoding="utf-8",
    )
    orch._init_interoception_cadence()
    assert orch._last_relational_turn_utc == "2026-12-08T09:00:00+00:00"
    assert orch._solitary_pulse_streak == 3
    assert orch.get_burn_velocity() == pytest.approx(1450.5)

    # Fallback derivation when somatic_state.json has no last_relational_turn_utc
    somatic_path.unlink()
    orch._last_relational_turn_utc = None
    orch._init_interoception_cadence()

    # 3. get_instrument_health_snapshot exercises explicit errors, Email IMAP error + whitelist,
    # WhatsApp daemon crash + mention-only, and Chatroom unwatched room
    cm = ChatroomManager()
    cm.create_chatroom("Quiet Room", members=[(agent_id, False)])

    fake_email_monitor = SimpleNamespace(_consecutive_errors=2)
    fake_wa_proc = SimpleNamespace(poll=lambda: 1)
    fake_wa_daemon = SimpleNamespace(last_error="bridge crashed", process=fake_wa_proc)
    orch.cerebrum = SimpleNamespace(
        tools={
            "Email": SimpleNamespace(monitor=fake_email_monitor),
            "WhatsApp": SimpleNamespace(daemon=fake_wa_daemon),
        }
    )
    health = orch.get_instrument_health_snapshot()
    assert health["sync_errors"] >= 3
    assert {"calendar", "email", "whatsapp"}.issubset(set(health["stale_sensors"]))
    assert health["mention_only_channels"] >= 3

    # 4. sync_inquiry_setpoints (fallback path when organ_host is None + disabled path)
    ilm = InquiryLedgerManager(agent_id=agent_id, settings_manager=sm)
    ilm.open_inquiry(
        question="Does bounded inquiry setpoint syncing respect caps?",
        status="active",
        sphere_level=3,
        working_theses=["Cap <= 0.30 holds"],
        falsifiers=["Any weight exceeds 0.30"],
        linked_drawers=["drawer_inq_1"],
    )
    synced_calls = []
    orch.mempalace_manager = SimpleNamespace(
        palace_path=str(Path(isolated_agent_env["agent_dir"]) / "mempalace"),
        soul_jar_path=str(Path(isolated_agent_env["agent_dir"]) / "soul_jar"),
        morpho_layer=SimpleNamespace(sync_inquiry_setpoints=lambda mapping: synced_calls.append(dict(mapping))),
        recall=lambda **kw: "No memories found.",
        add_memory=lambda text, **kw: {"drawer_id": "drawer_shadow_1"},
    )
    weights = orch.sync_inquiry_setpoints()
    assert len(weights) == 1
    assert all(0.0 < w <= 0.30 for w in weights.values())
    assert len(synced_calls) == 1

    sm.set("core.inquiry.enabled", False)
    assert orch.sync_inquiry_setpoints() == {}
    assert synced_calls[-1] == {}
    sm.set("core.inquiry.enabled", True)

    # 5. run_shadow_audit with persist_drawer + seed_inquiry + record_blind_spots
    orch.get_fatigue = lambda: 0.15
    orch.get_council_dissents = lambda: []
    orch.record_shadow_audit_blind_spots = lambda out: ["bs_1"]
    audit_out = orch.run_shadow_audit(
        persist_drawer=True,
        seed_inquiry=True,
        record_blind_spots=True,
        focus="calibration",
    )
    assert isinstance(audit_out, dict)
    if not audit_out.get("skipped_reason"):
        assert audit_out.get("persisted_drawer_id") == "drawer_shadow_1"
        assert audit_out.get("seeded_inquiry_id")
        assert audit_out.get("recorded_blind_spots") == ["bs_1"]


# =============================================================================
# 6. EngramManager rollback restoration & copy-on-write forking
# =============================================================================


def _write_minimal_tool_engram(target_dir: Path, engram_id: str, version: str, *, system_protected: bool = False) -> None:
    (target_dir / "engram").mkdir(parents=True, exist_ok=True)
    (target_dir / "manifest.json").write_text(
        json.dumps(
            {
                "manifest_version": 1,
                "engram_id": engram_id,
                "version": version,
                "min_core_version": "0.4.0",
                "trust_tier": "official",
                "system_protected": system_protected,
                "author_uid": "",
                "ed25519_signature": "",
                "display_name": f"Tool {engram_id}",
                "description": "Minimal test tool engram",
                "required_capabilities": [],
                "vendored_wheels": [],
                "settings_schema": {},
                "pillars": {
                    "cognitive_workers": [],
                    "tools": ["engram.tool:SampleTool"],
                    "voice_workers": [],
                    "media_workers": [],
                    "gui": [],
                    "agents": [],
                    "cognitive_organs": [],
                },
            }
        ),
        encoding="utf-8",
    )
    (target_dir / "engram" / "__init__.py").write_text("", encoding="utf-8")
    (target_dir / "engram" / "tool.py").write_text(
        "from core.cerebrum import Tool\n"
        "class SampleTool(Tool):\n"
        "    name = 'SampleTool'\n"
        "    def get_declarations(self): return []\n"
        "    def execute(self, fn, args): return 'ok'\n",
        encoding="utf-8",
    )


def test_engram_manager_rollback_restore_and_fork_to_agent(isolated_agent_env, tmp_path):
    agent_id = isolated_agent_env["agent_id"]
    t0_root = tmp_path / "t0"
    t1_root = tmp_path / "t1"
    t2_base = Path(isolated_agent_env["agent_dir"]) / "engrams"

    _write_minimal_tool_engram(t0_root / "tools" / "forkable_demo", "forkable_demo", "1.2.0", system_protected=False)
    _write_minimal_tool_engram(t0_root / "tools" / "locked_core", "locked_core", "1.0.0", system_protected=True)

    em = EngramManager(builtin_dir=str(t0_root), packages_dir=str(t1_root))

    # Refuses invalid engram_id and system_protected Tier 0 engram
    with pytest.raises(ValueError):
        em.fork_to_agent("../escape", agent_id)
    with pytest.raises(EngramGovernanceError):
        em.fork_to_agent("locked_core", agent_id)
    with pytest.raises(FileNotFoundError):
        em.fork_to_agent("does_not_exist", agent_id)

    # Fork Tier 0 -> Tier 2 successfully with drift metadata
    forked = em.fork_to_agent("forkable_demo", agent_id, source_tier=EngramTier.SYSTEM)
    assert forked.tier == EngramTier.AGENT_PRIVATE
    assert forked.manifest["forked_from_version"] == "1.2.0"

    # Seed an invalid rollback + a valid canonical rollback and verify restore_engram_rollback picks valid one
    bad_rb = t2_base / ".rollback_corrupt"
    bad_rb.mkdir(parents=True, exist_ok=True)
    (bad_rb / "manifest.json").write_text("{bad json", encoding="utf-8")

    valid_rb = t2_base / ".rollback" / "forkable_demo"
    _write_minimal_tool_engram(valid_rb, "forkable_demo", "1.1.0")

    restored_ver = em.restore_engram_rollback(agent_id, "forkable_demo")
    assert restored_ver == "1.1.0"
    assert em.restore_engram_rollback(agent_id, "../bad") is None
    assert em.restore_engram_rollback(agent_id, "never_rolled_back") is None


# =============================================================================
# 7. BrowserManager pure async interaction semantics (zero real browser boot)
# =============================================================================


class _FakeAsyncFileChooserCtx:
    def __init__(self, chooser):
        self._chooser = chooser

    async def __aenter__(self):
        return SimpleNamespace(value=asyncio.sleep(0, result=self._chooser))

    async def __aexit__(self, exc_type, exc, tb):
        return False


def test_browser_manager_headless_async_interactions(isolated_agent_env, tmp_path, monkeypatch):
    # Replace asyncio.sleep inside browser_manager with instant no-op so all interactions run in milliseconds
    async def _instant_sleep(_delay=0, result=None):
        return result

    monkeypatch.setattr("core.browser_manager.asyncio.sleep", _instant_sleep)
    monkeypatch.setattr(
        "core.browser_manager.paths.get_browser_download_dir",
        lambda name: str(tmp_path / "downloads" / name),
    )

    sm = SettingsManager(agent_id=isolated_agent_env["agent_id"])
    sm.set("core.browser.humanize", True)
    sm.set("core.browser.max-accessibility-nodes", 2)
    bm = BrowserManager(
        orchestrator=SimpleNamespace(
            agent_id=isolated_agent_env["agent_id"],
            agent_name=isolated_agent_env["agent_id"],
            settings_manager=sm,
        )
    )

    moves = []
    clicks = []
    pressed_keys = []
    uploaded_files = []
    selected_opts = []

    class _FakeLocator:
        def __init__(self, *, exists=True, tag="input", input_type="file", fail_label=False):
            self._exists = exists
            self._tag = tag
            self._input_type = input_type
            self._fail_label = fail_label
            self.first = self

        async def count(self):
            return 1 if self._exists else 0

        async def wait_for(self, state="visible", timeout=5000):
            return None

        async def bounding_box(self, timeout=5000):
            return {"x": 10.0, "y": 20.0, "width": 40.0, "height": 20.0}

        async def click(self, timeout=5000):
            clicks.append("locator_click")

        async def hover(self, timeout=5000):
            return None

        async def evaluate(self, expr):
            return self._tag if "tagName" in expr else self._input_type

        async def set_input_files(self, path):
            uploaded_files.append(path)

        async def select_option(self, label=None, value=None, timeout=5000):
            if label is not None and self._fail_label:
                raise RuntimeError("label not found")
            selected_opts.append((label, value))

    class _FakeMouse:
        async def move(self, x, y):
            moves.append((x, y))

        async def click(self, x, y):
            clicks.append((x, y))

    class _FakeKeyboard:
        async def press(self, key):
            pressed_keys.append(key)

    class _FakePage:
        def __init__(self):
            self.url = "https://example.org/home"
            self.mouse = _FakeMouse()
            self.keyboard = _FakeKeyboard()
            self._locators = {}

        def is_closed(self):
            return False

        async def title(self):
            return "Example Home"

        async def goto(self, url, timeout=30000, wait_until="load"):
            self.url = url

        async def go_back(self, timeout=30000):
            self.url = "https://example.org/prev"

        async def go_forward(self, timeout=30000):
            self.url = "https://example.org/next"

        async def evaluate(self, script):
            if "DOM_SCANNER" in str(script) or "data-oa-id" in str(script):
                return [
                    {"is_heading": True, "level": 1, "name": "Header"},
                    {"id": 1, "role": "button", "name": "Submit", "extra": "[primary]"},
                    {"id": 2, "role": "input", "type": "text", "name": "Search"},
                    {"id": 3, "role": "link", "name": "More"},
                ]
            return None

        def locator(self, selector):
            return self._locators.get(selector, _FakeLocator(exists=False))

        def expect_file_chooser(self, timeout=5000):
            async def _set_files(p):
                uploaded_files.append(f"chooser:{p}")
            return _FakeAsyncFileChooserCtx(SimpleNamespace(set_files=_set_files))

    fake_page = _FakePage()
    fake_page._locators['[data-oa-id="1"]'] = _FakeLocator(exists=True, tag="button", input_type="")
    fake_page._locators['[data-oa-id="2"]'] = _FakeLocator(exists=True, tag="input", input_type="file")
    fake_page._locators['[data-oa-id="5"]'] = _FakeLocator(exists=True, tag="select", input_type="", fail_label=True)
    fake_page._locators['input[type="file"]'] = _FakeLocator(exists=True, tag="input", input_type="file")

    bm._active_page = fake_page

    async def _no_boot():
        return None

    bm._ensure_browser_async = _no_boot

    async def _run_all():
        # 1. Navigate adds https:// prefix & prunes tree with truncation indicator
        nav_tree = await bm._navigate_async("example.org/start")
        assert fake_page.url == "https://example.org/start"
        assert '--- "Header" (h1) ---' in nav_tree
        assert "1 more elements" in nav_tree

        # 2. go_back / go_forward
        assert "example.org/prev" in await bm._go_back_async()
        assert "example.org/next" in await bm._go_forward_async()

        # 3. click missing element vs existing humanized click
        stale = await bm._click_async(999)
        assert "error" in stale and "tree" in stale
        ok_click = await bm._click_async(1)
        assert isinstance(ok_click, str) and len(moves) >= 15 and clicks

        # 4. click_coordinates & press_key & hover & select (label fallback -> value)
        assert isinstance(await bm._click_coordinates_async(50, 60), str)
        assert isinstance(await bm._press_key_async("Enter"), str)
        assert "Enter" in pressed_keys
        assert isinstance(await bm._hover_async(1), str)
        assert isinstance(await bm._select_async(5, "opt_val"), str)
        assert selected_opts[-1] == (None, "opt_val")

        # 5. upload: missing path, direct input[type=file], button file-chooser, implicit file input
        from config import paths as _oa_paths
        approved_dir = Path(_oa_paths.get_browser_cache_dir(isolated_agent_env["agent_id"]))
        approved_dir.mkdir(parents=True, exist_ok=True)
        err_missing = await bm._upload_async(str(approved_dir / "missing.txt"))
        assert "error" in err_missing
        sample_file = approved_dir / "report.txt"
        sample_file.write_text("hello", encoding="utf-8")
        res_direct = await bm._upload_async(str(sample_file), element_id=2)
        assert "Successfully uploaded" in res_direct
        res_btn = await bm._upload_async(str(sample_file), element_id=1)
        assert "Successfully uploaded" in res_btn
        res_auto = await bm._upload_async(str(sample_file), element_id=None)
        assert "Successfully uploaded" in res_auto

        # 6. _on_download_async collision avoidance
        class _FakeDownload:
            suggested_filename = "archive.zip"

            async def save_as(self, dest):
                Path(dest).write_bytes(b"PK")

        await bm._on_download_async(_FakeDownload())
        first_dl = bm._last_download_path
        await bm._on_download_async(_FakeDownload())
        second_dl = bm._last_download_path
        assert first_dl and second_dl and first_dl != second_dl
        assert second_dl.endswith("archive_1.zip")

    asyncio.run(_run_all())
    assert any("report.txt" in u for u in uploaded_files)


# =============================================================================
# 8. TelemetryStore morpho graph metrics (SQLite triangle clustering + fallback)
# =============================================================================


def test_telemetry_store_compute_morpho_graph_metrics(tmp_path):
    assert compute_morpho_graph_metrics(None) is None

    # Fallback via get_graph_status() when _get_conn is absent
    mock_status = SimpleNamespace(get_graph_status=lambda: {"node_count": 4, "edge_count": 2, "avg_clustering_coefficient": 0.25})
    m_fb = compute_morpho_graph_metrics(mock_status)
    assert m_fb["node_count"] == 4 and m_fb["edge_count"] == 2 and m_fb["avg_clustering"] == pytest.approx(0.25)

    # Real SQLite graph with 1 triangle (a-b-c) + 1 isolated orphan (d)
    db_path = tmp_path / "morpho.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE morpho_nodes (drawer_id TEXT PRIMARY KEY)")
        conn.execute("CREATE TABLE morpho_edges (source_id TEXT, target_id TEXT)")
        conn.executemany("INSERT INTO morpho_nodes VALUES (?)", [("a",), ("b",), ("c",), ("d",)])
        conn.executemany("INSERT INTO morpho_edges VALUES (?, ?)", [("a", "b"), ("b", "c"), ("a", "c"), ("a", "a")])
        conn.commit()
    finally:
        conn.close()

    from contextlib import contextmanager

    @contextmanager
    def _get_conn():
        c = sqlite3.connect(str(db_path))
        try:
            yield c
        finally:
            c.close()

    m_real = compute_morpho_graph_metrics(SimpleNamespace(_get_conn=_get_conn))
    assert m_real["node_count"] == 4
    assert m_real["edge_count"] == 3
    assert m_real["orphan_ratio"] == pytest.approx(0.25)
    assert m_real["giant_component_ratio"] == pytest.approx(0.75)
    assert m_real["avg_clustering"] == pytest.approx(0.75)
