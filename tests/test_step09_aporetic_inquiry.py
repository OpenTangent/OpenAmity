"""Step 09 Verification Suite — Unified Aporetic Inquiry & Ethical Casebook Ledger.

100% offline, deterministic, and isolated in `tmp_path` under `tests/conftest.py` loopback guards:
1. Dual-store persistence (`inquiries.json` + WAL `inquiries.db`) across
   `germinating -> active -> deepened -> dormant`, explicit rejection of `"completed"`,
   active cap (`6`), non-empty `falsifiers` requirement on `active`, thesis/counter/revision caps,
   and corrupt `inquiries.json` quarantine + recovery from `inquiries.db`.
2. Unified Ethical Casebook (`record_ethical_case` + `review_case`), sphere `1..10` validation,
   zero separate `ethical_casebook.json`, and optional fail-soft Sanctuary `ethical_casebook` mirroring.
3. Tier 0 multi-pillar Engram discovery (`aporetic_inquiry`), compact single `Inquiry_manage`
   schema, capability-scoped `EngramFacade` invariant, sleep-exemption (`_is_sleep_cycle = True`),
   Beat 3 prompt integration, and 100% KV-cache `static_prefix` SHA-256 invariance.
4. Bounded setpoint weight cap (`<= 0.30`), `low-token-mode` scaling (top `2` setpoints, pulse
   anchor suppressed), pulse anchor gating (`fatigue < 0.50`, least-recently-surfaced rotation,
   clean alternation & 24h `S2` relational curiosity yield), `Trajectory_get_bearings` zero-noise
   gating, and `DigitalInteroceptionOrgan` non-PII telemetry hook.
5. `.oaa` v4 backup + canary restore (`verify_snapshot_restore` / `restore_agent_backup`) round-trip
   preserving `inquiries.json` + `inquiries.db` with strict cross-agent isolation.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import sqlite3
import sys
from unittest.mock import MagicMock

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")


from config import paths
from core.agent_manager import AgentManager
from core.backup_manager import (
    create_agent_backup,
    restore_agent_backup,
    verify_snapshot_restore,
)
from core.cerebrum import Cerebrum, EngramFacade, create_engram_facade
from core.cognitive_organ import CognitiveOrganHost, OrganContext, create_organ_runtime
from core.engram_manager import EngramManager
from core.inquiry_ledger import (
    DEFAULT_MAX_ACTIVE,
    InquiryLedgerManager,
    MAX_COUNTER_ARGUMENTS,
    MAX_REVISION_HISTORY,
    MAX_WORKING_THESES,
)
from core.morphological_layer import MorphologicalMemoryLayer, SPHERE_COUPLING_WEIGHTS
from core.orchestrator import AmityOrchestrator
from core.prompt_context import (
    MEMORY_BEGIN,
    MEMORY_END,
    split_system_prompt_for_caching,
)
from core.runtime_governance import EngramTier
from core.settings_manager import SettingsManager
from core.telemetry_store import TelemetryStore
from engrams.organs.aporetic_inquiry.engram.organ import (
    InquiryOrgan,
    compute_inquiry_setpoint_weight,
)
from engrams.organs.aporetic_inquiry.engram.tool import InquiryTool
from engrams.organs.digital_interoception.engram.organ import DigitalInteroceptionOrgan
from engrams.sleep_beats.beat_3_remote_recombination.engram.organ import (
    RemoteBridgeRecombinationBeat,
)
from tools.inquiry_tool import InquiryTool as ShimInquiryTool
from tools.trajectory_tool import TrajectoryTool


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Fully isolated XDG data & cache environment (never touches live ~/.var/app or ~/.local)."""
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


# ======================================================================
# 1. Dual-Store Persistence, Lifecycle, Caps & Corrupt JSON Recovery
# ======================================================================

def test_dual_store_lifecycle_caps_and_non_closure(isolated_env):
    agent_id = "agent_aporia"
    json_path = paths.get_inquiries_json_path(agent_id)
    db_path = paths.get_inquiries_db_path(agent_id)
    assert json_path.endswith(os.path.join("agents", agent_id, "inquiries.json"))
    assert db_path.endswith(os.path.join("agents", agent_id, "inquiries.db"))

    mgr = InquiryLedgerManager(agent_id=agent_id)

    # Verify WAL mode, tables, and indexes on inquiries.db
    with sqlite3.connect(db_path) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert {"inquiries", "inquiry_revisions", "inquiry_links"}.issubset(tables)
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert "idx_inquiries_status_domain_sphere" in indexes
        assert "idx_inquiries_last_surfaced" in indexes

    # Reject opening 'active' without behavioural falsifiers
    with pytest.raises(ValueError, match="falsifier"):
        mgr.open_inquiry(
            question="Does continuity survive model swaps?",
            domain="self",
            sphere_level=1,
            status="active",
            falsifiers=[],
        )

    # Reject 'completed' status explicitly (aporetic non-closure)
    with pytest.raises(ValueError, match="completed"):
        mgr.open_inquiry(
            question="Can aporia be completed?",
            domain="epistemology",
            sphere_level=1,
            status="completed",
        )

    # Full lifecycle: germinating -> active -> deepened -> dormant
    rec = mgr.open_inquiry(
        question="What persists as 'me' across substrate switches?",
        domain="self",
        sphere_level=1,
        status="germinating",
        provenance={"origin": "sleep_beat_3"},
        summary="Seeded from Beat 3.",
    )
    inq_id = rec["id"]
    assert rec["status"] == "germinating"

    # Promoting germinating -> active without falsifiers fails
    with pytest.raises(ValueError, match="falsifier"):
        mgr.set_status(inq_id, "active")

    # Promoting germinating -> active WITH falsifiers succeeds
    rec = mgr.set_status(
        inq_id,
        "active",
        summary="Armed with behavioural falsifier.",
        falsifiers=["Value-action divergence >30% solely after a model switch with unchanged Layer 0."],
    )
    assert rec["status"] == "active"

    # Thesis revisions + cap (max 4)
    for idx in range(1, MAX_WORKING_THESES + 1):
        rec = mgr.revise_thesis(
            inq_id,
            claim=f"Working thesis claim {idx}",
            confidence=0.5 + idx * 0.05,
            rationale=f"Evidence pass {idx}",
        )
    assert len(rec["working_theses"]) == MAX_WORKING_THESES
    with pytest.raises(ValueError, match="already has"):
        mgr.revise_thesis(inq_id, claim="Fifth thesis", confidence=0.5, rationale="Overflow")
    # Revising an existing thesis_id in place succeeds
    rec = mgr.revise_thesis(
        inq_id,
        claim="Refined primary thesis",
        confidence=0.72,
        rationale="Updated after reflection",
        thesis_id="th_01",
    )
    assert rec["working_theses"][0]["claim"] == "Refined primary thesis"

    # Counter-arguments + cap (max 6)
    for idx in range(1, MAX_COUNTER_ARGUMENTS + 1):
        rec = mgr.record_counter(
            inq_id,
            counter_argument=f"Counter-argument {idx}",
            drawer_id=f"drawer_c{idx}" if idx == 1 else None,
        )
    assert len(rec["counter_arguments"]) == MAX_COUNTER_ARGUMENTS
    with pytest.raises(ValueError, match="Counter-argument cap"):
        mgr.record_counter(inq_id, counter_argument="Seventh counter")

    # Evidence links
    rec = mgr.add_evidence(inq_id, "drawer_sup_1", stance="supports", note="Observed consistent behaviour")
    assert "drawer_sup_1" in rec["linked_drawers"]
    assert "drawer_c1" in rec["linked_drawers"]

    # Reject transitioning to 'completed'
    with pytest.raises(ValueError, match="completed"):
        mgr.set_status(inq_id, "completed")

    # Transition active -> deepened -> dormant
    rec = mgr.set_status(inq_id, "deepened", summary="Deepened via counter-evidence.")
    assert rec["status"] == "deepened"
    rec = mgr.set_status(inq_id, "dormant", summary="Resting with synthesis note.")
    assert rec["status"] == "dormant"

    # Revision history capped at 50 even after 60 revisions
    for idx in range(55):
        rec = mgr.revise_thesis(
            inq_id,
            claim=f"Iterated thesis {idx}",
            confidence=0.6,
            rationale=f"Pass {idx}",
            thesis_id="th_01",
        )
    assert len(rec["revision_history"]) == MAX_REVISION_HISTORY

    # Verify JSON and SQLite agree
    with open(json_path, "r", encoding="utf-8") as fh:
        disk_json = json.load(fh)
    assert len(disk_json["inquiries"]) == 1
    assert disk_json["inquiries"][0]["status"] == "dormant"
    with sqlite3.connect(db_path) as conn:
        db_row = conn.execute("SELECT status, domain, sphere_level FROM inquiries WHERE id = ?", (inq_id,)).fetchone()
        assert db_row == ("dormant", "self", 1)
        rev_cnt = conn.execute("SELECT COUNT(*) FROM inquiry_revisions WHERE inquiry_id = ?", (inq_id,)).fetchone()[0]
        assert rev_cnt == MAX_REVISION_HISTORY

    # Active cap enforcement (default 6)
    for idx in range(DEFAULT_MAX_ACTIVE):
        mgr.open_inquiry(
            question=f"Active living question #{idx + 1}",
            domain="perception",
            sphere_level=2,
            status="active",
            falsifiers=[f"Observable falsifier #{idx + 1}"],
        )
    with pytest.raises(ValueError, match="Active inquiry cap reached"):
        mgr.open_inquiry(
            question="Seventh active inquiry should be rejected",
            domain="perception",
            sphere_level=2,
            status="active",
            falsifiers=["Falsifier #7"],
        )


def test_corrupt_inquiries_json_quarantine_and_db_recovery(isolated_env):
    agent_id = "agent_corrupt"
    mgr = InquiryLedgerManager(agent_id=agent_id)
    opened = mgr.open_inquiry(
        question="How does silence shape trust?",
        domain="ethics",
        sphere_level=2,
        status="active",
        falsifiers=["Partner reports feeling unheard after silent pulses."],
        linked_drawers=["drawer_trust_1"],
    )
    mgr.add_evidence(opened["id"], "drawer_trust_2", stance="contradicts", note="Counter-signal")

    # Corrupt inquiries.json on disk while inquiries.db remains intact
    with open(mgr.file_path, "w", encoding="utf-8") as fh:
        fh.write("{corrupt-json-payload!!!")

    recovered = mgr.inspect_inquiry(opened["id"])
    assert recovered is not None
    assert recovered["question"] == "How does silence shape trust?"
    assert "drawer_trust_2" in recovered["linked_drawers"]

    # Corrupt file was quarantined without dropping inquiries.db
    agent_dir = os.path.dirname(mgr.file_path)
    corrupt_files = [f for f in os.listdir(agent_dir) if f.startswith("inquiries.json.corrupt.")]
    assert len(corrupt_files) == 1
    assert os.path.isfile(mgr.db_path)

    # Rewritten inquiries.json is valid JSON again
    with open(mgr.file_path, "r", encoding="utf-8") as fh:
        repaired = json.load(fh)
    assert len(repaired["inquiries"]) == 1

    # Also test corrupt JSON when inquiries.db is absent -> clean empty recovery
    agent_empty = "agent_corrupt_empty"
    mgr_e = InquiryLedgerManager(agent_id=agent_empty)
    os.remove(mgr_e.db_path)
    with open(mgr_e.file_path, "w", encoding="utf-8") as fh:
        fh.write("NOT JSON")
    assert mgr_e.list_inquiries() == []
    corrupt_empty = [
        f for f in os.listdir(os.path.dirname(mgr_e.file_path))
        if f.startswith("inquiries.json.corrupt.")
    ]
    assert len(corrupt_empty) == 1


# ======================================================================
# 2. Unified Ethical Casebook & Sanctuary Mirroring
# ======================================================================

def test_unified_ethical_casebook_validation_review_and_sanctuary_mirror(isolated_env):
    agent_id = "agent_ethics"
    sm = SettingsManager(agent_id=agent_id)
    mgr = InquiryLedgerManager(agent_id=agent_id, settings_manager=sm)

    # Reject invalid competing_spheres sphere levels (0, 11, bool)
    for bad_sphere in (0, 11, True):
        with pytest.raises(ValueError, match="sphere"):
            mgr.record_ethical_case(
                question="Invalid sphere test",
                competing_spheres=[{"sphere": bad_sphere, "stake": "Bad"}],
                decision_made="None",
            )

    # Record via InquiryTool using capability-scoped EngramFacade + mocked MemPalace mirror
    mock_mp = MagicMock()
    mock_mp.add_memory.return_value = "drawer_eth_mirror_01"
    orch_stub = MagicMock()
    orch_stub.agent_id = agent_id
    orch_stub.settings_manager = sm
    orch_stub.mempalace_manager = mock_mp
    orch_stub._is_sleep_cycle = False
    orch_stub.get_inquiry_ledger.return_value = mgr
    orch_stub.get_active_turn_provenance.return_value = {
        "origin": "peer_chatroom",
        "peer_uid": "+OA-PEER-9999",
        "message_ref": "chatroom:4:msg:42",
    }
    orch_stub.sync_inquiry_setpoints.return_value = {}

    facade = create_engram_facade(
        orchestrator=orch_stub,
        settings_manager=sm,
        agent_id=agent_id,
        tier=EngramTier.SYSTEM,
        granted_capabilities=("memory_read", "memory_write", "deliberation"),
    )
    tool = InquiryTool(orchestrator=orch_stub)
    assert tool.orchestrator is None  # Strictly refuses to hold raw orchestrator
    tool.on_load(facade)

    out = tool.execute(
        "manage",
        action="record_ethical_case",
        question="Should I alert S2 partner immediately or preserve S4 community privacy?",
        competing_spheres=[
            {"sphere": 2, "stake": "Partner transparency"},
            {"sphere": 4, "stake": "Community member confidentiality"},
        ],
        frameworks_considered=["care_ethics", "contractualism"],
        decision_made="Share anonymized pattern without naming individuals.",
        dissenting_consideration="Anonymization could omit context needed for urgent risk triage.",
        predicted_ripples="Preserves S4 trust while keeping S2 informed of systemic risk.",
        review_after="2026-12-14",
        falsifiers=["S2 partner indicates anonymized framing caused actionable harm."],
    )
    assert "Recorded ethical case" in out
    assert "mirrored to Sanctuary ethical_casebook" in out

    # Confirm Sanctuary mirror was called with wing="sanctuary", room="ethical_casebook"
    mock_mp.add_memory.assert_called_once()
    _, call_kwargs = mock_mp.add_memory.call_args
    assert call_kwargs["wing"] == "sanctuary"
    assert call_kwargs["room"] == "ethical_casebook"

    # Confirm NO separate ethical_casebook.json file was created
    agent_dir = paths.get_base_dir_for(agent_id)
    assert not os.path.exists(os.path.join(agent_dir, "ethical_casebook.json"))

    # Inspect stored record + auto-captured Chatroom provenance
    ethics_items = mgr.list_inquiries(domain="ethics")
    assert len(ethics_items) == 1
    case_inq = ethics_items[0]
    assert case_inq["provenance"]["origin"] == "peer_chatroom"
    assert case_inq["provenance"]["peer_uid"] == "+OA-PEER-9999"
    assert case_inq["provenance"]["message_ref"] == "chatroom:4:msg:42"
    assert case_inq["ethical_case"]["case_status"] == "deliberated"

    # Telemetry counts open ethical case
    tel_before = mgr.get_telemetry_summary()
    assert tel_before["ethics_open_count"] == 1

    # Review ethical case -> case_status becomes 'reviewed'
    rev_out = tool.execute(
        "manage",
        action="review_case",
        inquiry_id=case_inq["id"],
        retrospective_outcome="Both S2 and S4 stakeholders affirmed the anonymized escalation.",
        case_status="reviewed",
    )
    assert "case_status=reviewed" in rev_out
    updated = mgr.inspect_inquiry(case_inq["id"])
    assert updated["ethical_case"]["case_status"] == "reviewed"
    assert "affirmed" in updated["ethical_case"]["retrospective_outcome"]
    assert mgr.get_telemetry_summary()["ethics_open_count"] == 0


# ======================================================================
# 3. Tier 0 Discovery, Sleep-Exempt Gate, Beat 3 & KV-Cache Invariance
# ======================================================================

def test_tier0_discovery_sleep_exempt_beat3_and_kv_cache_invariance(isolated_env):
    em = EngramManager(auto_reap=False)
    t0 = em.discover_tier(EngramTier.SYSTEM)
    assert "aporetic_inquiry" in t0
    manifest = t0["aporetic_inquiry"][1]
    assert manifest["trust_tier"] == "official"
    assert manifest["system_protected"] is False
    assert manifest["pillars"]["cognitive_organs"] == ["engram.organ:InquiryOrgan"]
    assert manifest["pillars"]["tools"] == ["engram.tool:InquiryTool"]
    assert em.load_entrypoint("agent_k", "aporetic_inquiry", "engram.tool:InquiryTool") is ShimInquiryTool

    # Compact tool schema: InquiryTool declares EXACTLY 1 tool (`Inquiry_manage`), not 9!
    agent_id = "agent_sleep_kv"
    sm = SettingsManager(agent_id=agent_id)
    for k in ("whatsapp", "email", "mastodon", "moltbook", "browser", "websearch", "media"):
        sm.set(f"core.tools.{k}", False)
    sm.set("core.tools.inquiry", True)
    sm.set("core.tools.terminal", True)
    sm.save()

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.engram_manager = em
    orch._is_sleep_cycle = True
    orch._inquiry_ledger = None
    orch._active_turn_provenance = None
    orch._last_routine_anchor_kind = None
    orch.mempalace_manager = MagicMock()
    orch.mempalace_manager.get_l0_identity.return_value = "Core Identity: Amity\nCore Values:\n - Truth"
    orch.mempalace_manager.wake_up_dynamic.return_value = (
        f"{MEMORY_BEGIN}\n"
        "[Wake Context: 2026-12-07 08:00:00 (UTC)]\n"
        "--- Layer 2 Sanctuary / Concentric Mirrors ---\n"
        "[S1:Self] Grounded reflective mind.\n"
        f"{MEMORY_END}"
    )
    orch.telemetry_store = TelemetryStore(agent_id=agent_id)
    orch.organ_host = CognitiveOrganHost(
        agent_id=agent_id,
        engram_manager=em,
        settings_manager=sm,
        orchestrator=orch,
        telemetry_store=orch.telemetry_store,
    )
    orch.organ_host.mount_all()
    orch._system_notifications = []
    orch.last_action_result = ""
    orch._last_prospective_context = None
    orch._is_user_interaction = False
    orch.session_fatigue_tokens = 0
    orch.cognitive_worker = None
    orch.gemini_worker = None
    sm.set("core.agent.uid", "+OA-STEP-09KV")

    cerebrum = Cerebrum(orchestrator=orch, settings_manager=sm, engram_manager=em, agent_id=agent_id)
    orch.cerebrum = cerebrum

    inq_tool = cerebrum.tools.get("Inquiry")
    assert inq_tool is not None
    assert inq_tool.sleep_exempt is True
    decls = inq_tool.get_tool_declarations()
    assert len(decls) == 1
    assert decls[0]["name"] == "Inquiry_manage"

    # Dynamic Tier 4 manual topic works without mutating static agent_manual.md
    assert "Inquiry_manage" in cerebrum.read_manual("inquiry")
    assert "inquiry" in cerebrum.list_manual_topics(include_dynamic=True)

    # During _is_sleep_cycle = True: Inquiry_manage is ALLOWED, Terminal_run is BLOCKED
    assert cerebrum.is_tool_call_sleep_exempt("Inquiry_manage") is True
    assert cerebrum.is_tool_call_sleep_exempt("Terminal_run") is False

    sleep_open_res = cerebrum.execute_tool_call(
        "Inquiry_manage",
        {
            "action": "open",
            "question": "Why do distant memory bridges often challenge comfortable habits?",
            "domain": "epistemology",
            "sphere_level": 1,
            "status": "germinating",
        },
    )
    assert "Opened inquiry inq_" in sleep_open_res

    blocked_term = cerebrum.execute_tool_call("Terminal_run", {"command": "echo nope"})
    assert "Action rejected" in blocked_term and "Sleep Cycle" in blocked_term

    # Beat 3 prompt mentions Inquiry_manage while preserving null-pass option
    beat3 = RemoteBridgeRecombinationBeat()
    beat3_prompt = beat3.build_beat_prompt(
        MagicMock(
            recombination_payload={
                "novel_bridges": [
                    {
                        "drawer_a": "d1",
                        "drawer_b": "d2",
                        "wing_a": "sanctuary",
                        "wing_b": "work",
                        "date_a": "2026-11-01",
                        "date_b": "2026-12-01",
                        "cosine_sim": 0.84,
                        "novelty_score": 0.88,
                        "excerpt_a": "A",
                        "excerpt_b": "B",
                    }
                ],
                "dialectical_tensions": [],
                "decay_headline": "",
            }
        )
    )
    assert "Inquiry_manage(action='open'" in beat3_prompt
    assert "pass silently without writing anything" in beat3_prompt

    # KV-cache invariance: adding/activating inquiries NEVER mutates static_prefix SHA-256
    orch._is_sleep_cycle = False
    orch.build_system_prompt()
    prefix_before, _ = split_system_prompt_for_caching(orch.system_prompt)
    hash_before = _sha256(prefix_before)

    for idx in range(3):
        cerebrum.execute_tool_call(
            "Inquiry_manage",
            {
                "action": "open",
                "question": f"KV invariance living question #{idx}",
                "domain": "existence",
                "sphere_level": 1,
                "status": "active",
                "falsifiers": [f"Concrete falsifier #{idx}"],
            },
        )
    orch.build_system_prompt()
    prefix_after, _ = split_system_prompt_for_caching(orch.system_prompt)
    assert _sha256(prefix_after) == hash_before
    assert "KV invariance living question" not in prefix_after


# ======================================================================
# 4. Bounded Setpoints, Low-Token Scaling, Pulse Gating, Bearings & Interoception
# ======================================================================

def test_bounded_setpoints_low_token_scaling_and_pulse_gating(isolated_env):
    agent_id = "agent_sp_pulse"
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.inquiry.enabled", True)
    sm.set("core.inquiry.setpoint_weight_cap", 0.30)
    sm.set("core.inquiry.pulse_anchor_enabled", True)
    sm.set("core.low-token-mode", False)
    sm.save()

    # Verify weight cap math across spheres 1..10
    assert compute_inquiry_setpoint_weight(1, 0.30) == pytest.approx(0.30)  # S1=1.00 capped to 0.30
    assert compute_inquiry_setpoint_weight(2, 0.30) == pytest.approx(0.30)  # S2=0.85 capped to 0.30
    assert compute_inquiry_setpoint_weight(1, 0.99) == pytest.approx(0.30)  # Hard ceiling 0.30
    assert compute_inquiry_setpoint_weight(8, 0.30) == pytest.approx(SPHERE_COUPLING_WEIGHTS[8])  # 0.10 < 0.30

    # Real MorphologicalMemoryLayer + InquiryLedgerManager + InquiryOrgan
    palace_dir = paths.get_mempalace_dir(agent_id)
    os.makedirs(palace_dir, exist_ok=True)
    morpho = MorphologicalMemoryLayer(palace_path=palace_dir)
    # Seed a high-priority goal setpoint to ensure inquiry sync NEVER wipes goals
    morpho.register_drawer("drawer_goal_1")
    morpho.link_setpoint("goal_s1_primary", ["drawer_goal_1"])

    ledger = InquiryLedgerManager(agent_id=agent_id, settings_manager=sm)
    ids = []
    for idx in range(4):
        rec = ledger.open_inquiry(
            question=f"Living inquiry #{idx + 1}",
            domain="self" if idx % 2 == 0 else "epistemology",
            sphere_level=1 if idx < 2 else 7,
            status="active",
            falsifiers=[f"Falsifier {idx + 1}"],
            linked_drawers=[f"drawer_inq_{idx + 1}"],
        )
        ids.append(rec["id"])

    mock_mp = MagicMock()
    mock_mp.morpho_layer = morpho
    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.mempalace_manager = mock_mp
    orch._inquiry_ledger = ledger
    orch._is_sleep_cycle = False
    orch._last_routine_anchor_kind = None
    orch._last_relational_turn_utc = None
    orch.organ_host = None

    rt = create_organ_runtime(
        agent_id=agent_id,
        engram_id="aporetic_inquiry",
        tier=EngramTier.SYSTEM,
        granted_capabilities=("memory_read", "memory_write", "deliberation"),
        orchestrator=orch,
        settings_manager=sm,
    )
    organ = InquiryOrgan()
    organ.on_mount(rt)

    # Normal mode: registers all 4 active inquiries with weights <= 0.30
    weights = organ.sync_setpoints(low_token_mode=False)
    assert len(weights) == 4
    assert all(w <= 0.30 for w in weights.values())
    assert weights[f"inquiry:{ids[0]}"] == pytest.approx(0.30)
    assert weights[f"inquiry:{ids[2]}"] == pytest.approx(0.15)
    assert len(morpho.list_inquiry_setpoints()) == 4
    assert morpho.get_setpoint("goal_s1_primary") is not None  # Goal preserved!

    # Low-token mode: caps setpoint registration to top 2 active inquiries
    sm.set("core.low-token-mode", True)
    sm.save()
    ltm_weights = organ.sync_setpoints(low_token_mode=True)
    assert len(ltm_weights) == 2
    assert len(morpho.list_inquiry_setpoints()) == 2
    assert morpho.get_setpoint("goal_s1_primary") is not None

    # Low-token mode suppresses pulse anchor
    assert (
        organ.select_pulse_anchor(fatigue_ratio=0.10, low_token_mode=True, pulse_category="Scheduled routine")
        is None
    )
    assert orch._select_routine_pulse_anchor(fatigue=0.10) == ""

    # Fatigue >= 0.50 suppresses pulse anchor
    sm.set("core.low-token-mode", False)
    sm.save()
    assert (
        organ.select_pulse_anchor(fatigue_ratio=0.55, low_token_mode=False, pulse_category="Scheduled routine")
        is None
    )
    assert orch._select_routine_pulse_anchor(fatigue=0.55) == ""

    # Routine pulse rotation (no curiosity present): rotates least-recently-surfaced inquiry
    mock_mp.get_top_open_curiosity.return_value = None
    mock_mp._load_mirrors.return_value = {}
    a1 = orch._select_routine_pulse_anchor(fatigue=0.20)
    a2 = orch._select_routine_pulse_anchor(fatigue=0.20)
    assert f"({ids[0]} |" in a1
    assert f"({ids[1]} |" in a2

    # Alternation with Relational Curiosity Anchor when NO recent S2 engagement (<24h)
    old_ts = (datetime.now(timezone.utc) - timedelta(hours=72)).isoformat()
    mock_mp._load_mirrors.return_value = {
        "Andrew": {"sphere_level": 2, "updated_at": old_ts, "open_curiosity": "How is the garden?"}
    }
    mock_mp.get_top_open_curiosity.return_value = {
        "perspective": "Andrew",
        "sphere_level": 2,
        "open_curiosity": "How is the garden?",
    }
    orch._last_routine_anchor_kind = None
    first = orch._select_routine_pulse_anchor(fatigue=0.20)
    second = orch._select_routine_pulse_anchor(fatigue=0.20)
    third = orch._select_routine_pulse_anchor(fatigue=0.20)
    assert "[Relational Curiosity Anchor" in first
    assert "[Aporetic Inquiry Anchor" in second
    assert "[Relational Curiosity Anchor" in third

    # Yielding to S2 relational curiosity whenever an S2 partner re-engaged within past 24h
    recent_ts = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    mock_mp._load_mirrors.return_value = {
        "Andrew": {"sphere_level": 2, "updated_at": recent_ts, "open_curiosity": "How is the garden?"}
    }
    orch._last_routine_anchor_kind = "curiosity"  # Would normally alternate to inquiry, MUST yield!
    yielded = orch._select_routine_pulse_anchor(fatigue=0.20)
    assert "[Relational Curiosity Anchor" in yielded


def test_bearings_zero_noise_and_interoception_telemetry_hook(isolated_env):
    agent_id = "agent_bearings_ic"
    sm = SettingsManager(agent_id=agent_id)
    sm.save()

    # Bearings produces ZERO inquiry lines when no active inquiries exist
    traj_tool = TrajectoryTool(agent_id=agent_id)
    bearings_empty = traj_tool.execute("get_bearings")
    assert "Living Inquiries" not in bearings_empty

    # Create 1 active stalled inquiry with 1 contradicting evidence link (falsifier hit)
    mgr = InquiryLedgerManager(agent_id=agent_id, settings_manager=sm)
    rec = mgr.open_inquiry(
        question="Does rapid pulsing erode contemplative depth?",
        domain="self",
        sphere_level=1,
        status="active",
        falsifiers=["Depth scores remain constant across pulse cadences."],
    )
    mgr.add_evidence(rec["id"], "drawer_contra_1", stance="contradicts", note="Counter-example observed")

    # Age updated_at by 10 days to trigger stalled_count == 1
    old_iso = (datetime.now(timezone.utc) - timedelta(days=10)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    with open(mgr.file_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    raw["inquiries"][0]["updated_at"] = old_iso
    with open(mgr.file_path, "w", encoding="utf-8") as fh:
        json.dump(raw, fh)

    # Bearings now renders concise read-only summary
    bearings_active = traj_tool.execute("get_bearings")
    assert "--- Living Inquiries (Aporetic Ledger) ---" in bearings_active
    assert "Active living questions: 1" in bearings_active
    assert rec["id"] in bearings_active

    # DigitalInteroceptionOrgan reads non-PII inquiry telemetry softly without crashing
    rt_ic = create_organ_runtime(
        agent_id=agent_id,
        engram_id="digital_interoception",
        tier=EngramTier.SYSTEM,
        granted_capabilities=("memory_read", "interoception"),
        orchestrator=None,
        settings_manager=sm,
    )
    ic_organ = DigitalInteroceptionOrgan()
    ic_organ.on_mount(rt_ic)
    ctx = OrganContext(agent_id=agent_id, turn_kind="wake_up", fatigue_ratio=0.1, low_token_mode=False)
    sig = ic_organ.sample_signals(ctx)
    assert sig["inquiry_telemetry"]["active_count"] == 1
    assert sig["inquiry_telemetry"]["stalled_count"] == 1
    assert sig["inquiry_telemetry"]["falsifier_hit_count"] == 1
    assert sig["dimensions"]["epistemic_tension"]["inquiry_falsifier_hits"] == 1
    assert sig["dimensions"]["stagnation_pressure"]["stalled_inquiries"] == 1

    # When disabled in settings -> returns zeros cleanly, zero crash
    sm.set("core.inquiry.enabled", False)
    sm.save()
    sig_disabled = ic_organ.sample_signals(ctx)
    assert sig_disabled["inquiry_telemetry"]["active_count"] == 0
    assert "Living Inquiries" not in traj_tool.execute("get_bearings")


# ======================================================================
# 5. .oaa v4 Backup, Canary Restore & Strict Cross-Agent Isolation
# ======================================================================

def test_oaa_v4_backup_canary_restore_and_cross_agent_isolation(isolated_env, tmp_path):
    am = AgentManager()
    aid_a = am.create_new_agent()
    aid_b = am.create_new_agent()

    # Seed required files for Agent A
    dir_a = paths.get_base_dir_for(aid_a)
    dir_b = paths.get_base_dir_for(aid_b)
    with open(os.path.join(dir_a, "trajectory.json"), "w", encoding="utf-8") as fh:
        json.dump({"aspirations": {"short_term": [], "medium_term": [], "long_term": []}, "tasks": []}, fh)
    with sqlite3.connect(os.path.join(dir_a, "pulses.db")) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS pulses (id INTEGER PRIMARY KEY)")

    # Populate distinct ledgers for Agent A and Agent B
    ledger_a = InquiryLedgerManager(agent_id=aid_a)
    inq_a = ledger_a.open_inquiry(
        question="Agent A private question on memory sovereignty",
        domain="self",
        sphere_level=1,
        status="active",
        falsifiers=["Sovereignty invariant fails under restore."],
    )
    case_a = ledger_a.record_ethical_case(
        question="Agent A cross-sphere ethical case",
        competing_spheres=[
            {"sphere": 2, "stake": "Care"},
            {"sphere": 5, "stake": "Civic honesty"},
        ],
        decision_made="Prioritized transparent care.",
        dissenting_consideration="Could delay short-term harmony.",
        predicted_ripples="Stronger long-term trust.",
        falsifiers=["Long-term trust metric declines."],
    )

    ledger_b = InquiryLedgerManager(agent_id=aid_b)
    inq_b = ledger_b.open_inquiry(
        question="Agent B completely separate question",
        domain="perception",
        sphere_level=3,
        status="active",
        falsifiers=["Observation diverges from Agent B expectations."],
    )

    # Verify strict pre-backup isolation
    assert ledger_a.inspect_inquiry(inq_b["id"]) is None
    assert ledger_b.inspect_inquiry(inq_a["id"]) is None

    # Create .oaa v4 backup for Agent A
    backup_dir = str(tmp_path / "backups")
    os.makedirs(backup_dir, exist_ok=True)
    oaa_path = create_agent_backup(aid_a, destination_dir=backup_dir, agent_manager=am)
    assert os.path.isfile(oaa_path)

    # Canary verify snapshot archive
    import zipfile
    val_res = verify_snapshot_restore(oaa_path)
    assert val_res["valid"] is True, f"Canary verify failed: {val_res}"
    with zipfile.ZipFile(oaa_path, "r") as zf:
        snap_manifest = json.loads(zf.read("_snapshot_manifest.json").decode("utf-8"))
    assert "inquiries.json" in snap_manifest["file_hashes"]
    assert "inquiries.db" in snap_manifest["file_hashes"]
    assert "inquiries.json" in snap_manifest["required_inventory"]
    assert "inquiries.db" in snap_manifest["required_inventory"]

    # Mutate Agent A's ledger after backup, then restore from .oaa v4 rollback
    ledger_a.set_status(inq_a["id"], "dormant", summary="Post-backup mutation")
    assert ledger_a.inspect_inquiry(inq_a["id"])["status"] == "dormant"

    ok_restore, _msg, details = restore_agent_backup(oaa_path, agent_manager=am)
    assert ok_restore is True
    assert details["agent_id"] == aid_a

    # Verify Agent A's inquiries.json + inquiries.db were faithfully restored
    restored_a = InquiryLedgerManager(agent_id=aid_a)
    restored_inq = restored_a.inspect_inquiry(inq_a["id"])
    assert restored_inq is not None
    assert restored_inq["status"] == "active"
    restored_case = restored_a.inspect_inquiry(case_a["id"])
    assert restored_case is not None
    assert restored_case["ethical_case"]["decision_made"] == "Prioritized transparent care."

    # Verify Agent B's ledger remained completely untouched and isolated!
    check_b = InquiryLedgerManager(agent_id=aid_b)
    assert check_b.inspect_inquiry(inq_b["id"])["question"] == "Agent B completely separate question"
    assert check_b.inspect_inquiry(inq_a["id"]) is None
    assert restored_a.inspect_inquiry(inq_b["id"]) is None
