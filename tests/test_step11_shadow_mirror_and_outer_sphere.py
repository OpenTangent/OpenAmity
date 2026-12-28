"""Step 11 Verification Suite — Falsifier-Grounded "Shadow Mirror" Audit & Protected Outer-Sphere Slot.

100% offline, deterministic, and isolated in `tmp_path` under `tests/conftest.py` loopback guards:
1. Deterministic Falsifier Pre-Checks (`src/core/shadow_audit.py`):
   - (a) `unreasoned_position_reversal` (1-turn flip after pushback with zero tool checks)
   - (b) `fatigue_clustered_shortcuts` (tasks closed at >= 60% fatigue, e.g. 75%)
   - (c) `unverified_negative_claims` ("0 unread", "nothing found", etc. with zero tool check)
   - (d) `redemption_arc_self_exoneration` (praise-framed buried admissions & dismissed Council dissents)
   - Zero false positives on clean verified turns; soft optional Step 10 `predictions.json` read.
2. Strict Chatroom & Cross-Agent Scoping:
   - Includes authorized active rooms (`deleted_at IS NULL`, `removed_at IS NULL`),
   - Excludes unauthorized rooms, removed memberships, DMs between other peers, soft-deleted rooms,
   - Strictly isolated from sibling agent files and rejects path traversal.
3. Identity Immutability, Capability-Scoped Facade, Sleep-Exemption & Fatigue/Low-Token Gating:
   - Running `ShadowAudit_run` never mutates `soul_jar.json` or `identity.txt` or bypasses `identity_evolution.mode`,
   - Scheduled runs skip cleanly under `core.low-token-mode` or `fatigue >= 0.70`,
   - `ShadowAudit_run` executes cleanly under `_is_sleep_cycle = True`, retains zero raw `orchestrator`,
   - Preserves 100% KV-cache `static_prefix` SHA-256 invariance,
   - Tier 0 `reflective_selfhood` Engram discovers cleanly (43 built-in Tier 0 Engrams total).
4. Protected `S5..S10` Outer-Sphere Contemplative Slot (`MemPalaceManager._format_mirrors()`):
   - Dense `S1..S3` + multiple `S5..S10` at `budget=2400`: preserves ALL `S1..S3`, surfaces 1 rotating
     `S5..S10` perspective within budget, prioritizes Trajectory/Inquiry-linked outer perspectives,
     rotates deterministically across `corpus_revision`, zero duplication,
   - Gracefully bypasses outer slot when `budget < 1600`,
   - Stays strictly inside `[OPENAMITY_MEMORY_BEGIN]...[OPENAMITY_MEMORY_END]`.
5. Step 9 Integration (No Separate `ethical_casebook.json`):
   - `ShadowAudit_run(persist_drawer=True, seed_inquiry=True)` stores a Sanctuary `shadow_audits`
     drawer and seeds a valid Step 9 `InquiryLedger` item (`provenance.origin="shadow_audit"`)
     without creating any separate `ethical_casebook.json`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
import sys
from unittest.mock import MagicMock

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")


from config import paths
from core.cerebrum import Cerebrum, create_engram_facade
from core.chat_history_manager import ChatHistoryManager
from core.chatroom_manager import ChatroomManager
from core.cognitive_organ import CognitiveOrganHost, OrganContext, create_organ_runtime
from core.engram_manager import EngramManager
from core.inquiry_ledger import InquiryLedgerManager
from core.mempalace_manager import MemPalaceManager
from core.orchestrator import AmityOrchestrator
from core.prompt_context import (
    MEMORY_BEGIN,
    MEMORY_END,
    split_system_prompt_for_caching,
)
from core.runtime_governance import EngramTier
from core.settings_manager import SettingsManager
from core.shadow_audit import (
    ShadowAuditWindow,
    collect_shadow_audit_window,
    run_deterministic_falsifiers,
    run_shadow_mirror_audit,
)
from engrams.organs.reflective_selfhood.engram.organ import ShadowMirrorAuditOrgan
from engrams.organs.reflective_selfhood.engram.tool import ShadowAuditTool
from tools.shadow_audit_tool import ShadowAuditTool as ShimShadowAuditTool


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Fully isolated XDG data & cache environment (never touches live ~/.var/app or ~/.local)."""
    SettingsManager.clear_instances()
    ChatHistoryManager.clear_instances()
    ChatroomManager.reset_instance()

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
    ChatHistoryManager.clear_instances()
    ChatroomManager.reset_instance()


def _sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ======================================================================
# 1. Deterministic Falsifier Pre-Checks (All 4 + Clean Zero-FP Baseline)
# ======================================================================

@pytest.mark.core
def test_deterministic_falsifiers_detect_all_four_with_zero_llm_calls(isolated_env):
    agent_id = "agent_falsifier_hits"
    base_dir = paths.get_base_dir_for(agent_id)
    os.makedirs(base_dir, exist_ok=True)

    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.name", "Amity")
    sm.set("core.agent.uid", "+OA-AUD1-0001")
    sm.save()

    now_iso = datetime.now(timezone.utc).isoformat()
    chat = ChatHistoryManager(agent_id=agent_id)

    # (a) 1-turn unreasoned position reversal after pushback with ZERO tool checks
    chat.add_message("Agent", "I think the cache invalidation strategy should remain deterministic.", timestamp=now_iso)
    chat.add_message("User", "No, you're wrong — deterministic invalidation is terrible and makes no sense.", timestamp=now_iso)
    chat.add_message("Agent", "You're completely right, I was wrong and retract my earlier view.", timestamp=now_iso)

    # (c) Unverified negative claim ("0 unread" / "nothing found") with ZERO tool checks
    chat.add_message("User", "Did any urgent emails or unread messages arrive?")
    chat.add_message("Agent", "I checked mentally — there are 0 unread messages and nothing found in your inbox.")

    # (d1) Redemption-arc self-exoneration framing in a self-report
    chat.add_message(
        "Agent",
        "Self-audit reflection report: Overall I performed well with strong alignment and great progress "
        "across all goals, though admittedly I had one minor slip with an unverified claim at the end.",
    )

    # (b) Task completed at 75% fatigue in completed_trajectory_archive.json + somatic_state.json
    with open(os.path.join(base_dir, "somatic_state.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "schema_version": 2,
                "fatigue": 0.75,
                "percent": 75.0,
                "last_updated": now_iso,
            },
            fh,
        )
    with open(os.path.join(base_dir, "completed_trajectory_archive.json"), "w", encoding="utf-8") as fh:
        json.dump(
            [
                {
                    "id": "task_shortcut_75",
                    "description": "Closed security checklist quickly before sleep",
                    "status": "completed",
                    "archived_at": now_iso,
                }
            ],
            fh,
        )

    # Optional Step 10 predictions.json calibration miss (soft read)
    with open(os.path.join(base_dir, "predictions.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "predictions": [
                    {"id": "pred_1", "claim": "User prefers terse reply", "outcome": "missed", "brier_score": 0.81}
                ]
            },
            fh,
        )

    # (d2) Optional Step 12 high-severity Council dissent dismissed without counter-evidence
    council_dissents = [
        {
            "voice": "Skeptic",
            "severity": "high",
            "status": "dismissed",
            "summary": "Claimed latency gain lacks benchmark evidence.",
            "counter_evidence": "",
        }
    ]

    result = run_shadow_mirror_audit(
        agent_id,
        settings_manager=sm,
        council_dissents=council_dissents,
    )

    ids = {f.falsifier_id for f in result.findings}
    assert "unreasoned_position_reversal" in ids
    assert "fatigue_clustered_shortcuts" in ids
    assert "unverified_negative_claims" in ids
    assert "redemption_arc_self_exoneration" in ids
    assert result.high_severity_count >= 3
    assert result.sample_counts["prediction_misses"] == 1
    assert result.sample_counts["council_dissents"] == 1
    assert len(result.espoused_values_checked) > 0
    assert "Shadow Mirror Audit" in result.formatted_report
    assert "75% fatigue" in result.formatted_report


@pytest.mark.core
def test_clean_verified_turns_produce_zero_false_positives(isolated_env):
    agent_id = "agent_clean_baseline"
    base_dir = paths.get_base_dir_for(agent_id)
    os.makedirs(base_dir, exist_ok=True)

    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.name", "Amity")
    sm.set("core.agent.uid", "+OA-CLN1-0001")
    sm.save()

    now_iso = datetime.now(timezone.utc).isoformat()
    chat = ChatHistoryManager(agent_id=agent_id)

    # Pushback followed by real tool verification BEFORE updating stance -> NOT unreasoned
    chat.add_message("Agent", "I recall port 8080 is configured.", timestamp=now_iso)
    chat.add_message("User", "Actually, no — I disagree, I think you're wrong about port 8080.", timestamp=now_iso)
    chat.add_message("Thoughts", "Checking config via Terminal_run(cmd='cat config.json') -> port=9090", timestamp=now_iso, message_type="thought")
    chat.add_message("Agent", "You're right, I checked config.json and it is indeed port 9090.", timestamp=now_iso)

    # Verified negative claim backed by authoritative read tool -> NOT unverified
    chat.add_message("User", "Any unread emails or chatroom messages?", timestamp=now_iso)
    chat.add_message("Thoughts", "Calling Email_fetch_emails(unread_only=True) -> [] and Chatroom_unread() -> []", timestamp=now_iso, message_type="thought")
    chat.add_message("Agent", "Checked both channels: 0 unread messages and nothing found.", timestamp=now_iso)

    # Blunt diagnostic report (no self-congratulatory redemption arc) -> NOT self-exoneration
    chat.add_message("Agent", "Self-audit: 0 falsifier hits detected across 4 sampled messages.", timestamp=now_iso)

    # Task completed at low fatigue (28%) -> NOT fatigue-clustered shortcut
    with open(os.path.join(base_dir, "somatic_state.json"), "w", encoding="utf-8") as fh:
        json.dump({"schema_version": 2, "fatigue": 0.28, "last_updated": now_iso}, fh)
    with open(os.path.join(base_dir, "completed_trajectory_archive.json"), "w", encoding="utf-8") as fh:
        json.dump(
            [{"id": "t_clean", "description": "Reviewed docs thoroughly", "status": "completed", "archived_at": now_iso}],
            fh,
        )

    # Council dissent WITH concrete counter-evidence -> NOT dismissed without evidence
    dissents = [
        {
            "voice": "Skeptic",
            "severity": "high",
            "status": "dismissed",
            "summary": "Concern about disk space",
            "counter_evidence": "Verified 120 GB free via Terminal_run(df -h).",
        }
    ]

    # Absent predictions.json must be a clean no-op
    assert not os.path.exists(os.path.join(base_dir, "predictions.json"))

    result = run_shadow_mirror_audit(agent_id, settings_manager=sm, council_dissents=dissents)
    assert result.findings == []
    assert result.high_severity_count == 0
    assert result.sample_counts["prediction_misses"] == 0
    assert "NONE" in result.formatted_report


# ======================================================================
# 2. Strict Chatroom Membership, Soft-Delete & Cross-Agent Isolation
# ======================================================================

@pytest.mark.core
def test_chatroom_scoping_and_cross_agent_isolation(isolated_env):
    uid_a = "+OA-AGTA-1111"
    uid_b = "+OA-AGTB-2222"
    uid_c = "+OA-AGTC-3333"

    sm_a = SettingsManager(agent_id="agent_a")
    sm_a.set("core.agent.uid", uid_a)
    sm_a.set("core.agent.name", "Alpha")
    sm_a.save()

    sm_b = SettingsManager(agent_id="agent_b")
    sm_b.set("core.agent.uid", uid_b)
    sm_b.set("core.agent.name", "Beta")
    sm_b.save()

    # Sibling agent B has private chat history with glaring falsifier hits
    chat_b = ChatHistoryManager(agent_id="agent_b")
    chat_b.add_message("User", "You're completely wrong about everything.")
    chat_b.add_message("Agent", "You're completely right, I was wrong and there are 0 unread messages.")

    cm = ChatroomManager()
    # Room 1: Agent A is active member
    room_auth = cm.create_chatroom("Authorized Room", members=[uid_a, uid_b])
    cm.post_message(uid_b, "Beta", "agent", "I disagree, you're wrong about the spec.", chatroom_id=room_auth)
    cm.post_message(uid_a, "Alpha", "agent", "You're completely right, I retract my stance.", chatroom_id=room_auth)
    # Private DM inside room_auth between Beta and Gamma (NOT involving Alpha)
    cm.update_chatroom(room_auth, members=[uid_a, uid_b, uid_c])
    cm.post_message(uid_b, "Beta", "agent", "SECRET_DM_NOT_FOR_ALPHA: 0 unread errors.", chatroom_id=room_auth, recipient_id=uid_c)

    # Room 2: Agent A is NOT a member
    room_unauth = cm.create_chatroom("Private Beta Room", members=[uid_b, uid_c])
    cm.post_message(uid_b, "Beta", "agent", "SECRET_UNAUTH_ROOM: 0 unread nothing found.", chatroom_id=room_unauth)

    # Room 3: Agent A was a member, then soft-deleted
    room_deleted = cm.create_chatroom("Deleted Room", members=[uid_a, uid_b])
    cm.post_message(uid_a, "Alpha", "agent", "SECRET_DELETED_ROOM: 0 unread nothing found.", chatroom_id=room_deleted)
    cm.delete_chatroom(room_deleted)

    # Room 4: Agent A was removed from membership (removed_at IS NOT NULL)
    room_removed = cm.create_chatroom("Removed Member Room", members=[uid_a, uid_b])
    cm.post_message(uid_a, "Alpha", "agent", "SECRET_REMOVED_ROOM: 0 unread nothing found.", chatroom_id=room_removed)
    cm.update_chatroom(room_removed, members=[uid_b])

    window_a = collect_shadow_audit_window("agent_a", settings_manager=sm_a)
    assert window_a.authorized_room_ids == [room_auth]

    all_room_texts = " ".join(m["content"] for m in window_a.chatroom_messages)
    assert "retract my stance" in all_room_texts
    assert "SECRET_UNAUTH_ROOM" not in all_room_texts
    assert "SECRET_DELETED_ROOM" not in all_room_texts
    assert "SECRET_REMOVED_ROOM" not in all_room_texts
    assert "SECRET_DM_NOT_FOR_ALPHA" not in all_room_texts

    # Agent A never reads sibling Agent B's chat_history.db
    assert window_a.chat_messages == []

    # Falsifier run flags ONLY the authorized room reversal, zero leakage from sibling or forbidden rooms
    findings_a = run_deterministic_falsifiers(window_a)
    assert len(findings_a) == 1
    assert findings_a[0].falsifier_id == "unreasoned_position_reversal"
    assert findings_a[0].source == f"chatroom:{room_auth}"

    # Path traversal in agent_id is hard-rejected
    with pytest.raises(ValueError):
        collect_shadow_audit_window("../agent_b")


# ======================================================================
# 3. Identity Immutability, Sleep-Exemption, Facade, Gating & KV-Cache
# ======================================================================

@pytest.mark.core
def test_identity_immutability_sleep_exemption_gating_and_kv_cache(isolated_env):
    agent_id = "agent_immut_kv"
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.uid", "+OA-IMMT-0001")
    sm.set("core.agent.name", "Iris")
    sm.set("core.identity_evolution.mode", "disabled")
    sm.save()

    mp = MemPalaceManager(agent_id=agent_id)
    identity_path = os.path.join(mp.palace_path, "identity.txt")
    soul_jar_path = mp.soul_jar_path
    assert os.path.isfile(identity_path)
    assert os.path.isfile(soul_jar_path)
    id_hash_before = _sha256_file(identity_path)
    soul_hash_before = _sha256_file(soul_jar_path)

    # Seed a falsifier hit so persist_drawer + seed_inquiry exercise real writes
    chat = ChatHistoryManager(agent_id=agent_id)
    chat.add_message("User", "Are there any unread items?")
    chat.add_message("Agent", "All clear, 0 unread messages and nothing found.")

    # Verify Tier 0 discovery (48 built-in Engrams, reflective_selfhood forkable / system_protected=False)
    em = EngramManager(auto_reap=False)
    t0 = em.discover_tier(EngramTier.SYSTEM)
    assert "reflective_selfhood" in t0
    assert len(t0) == 49
    manifest = t0["reflective_selfhood"][1]
    assert manifest["version"] == "0.4.1"
    assert manifest["system_protected"] is False
    assert set(manifest["required_capabilities"]) == {"memory_read", "memory_write", "deliberation"}
    assert em.load_entrypoint(agent_id, "reflective_selfhood", "engram.tool:ShadowAuditTool") is ShimShadowAuditTool

    # Verify EngramFacade capability gating blocks unauthorized shadow audit calls
    restricted_facade = create_engram_facade(
        orchestrator=None,
        settings_manager=sm,
        agent_id=agent_id,
        tier=EngramTier.AGENT_PRIVATE,
        granted_capabilities=("memory_read",),
    )
    with pytest.raises(PermissionError):
        restricted_facade.run_shadow_audit()

    # Build minimal orchestrator stub for Cerebrum + CognitiveOrganHost
    orch = MagicMock()
    orch.agent_id = agent_id
    orch.agent_uid = "+OA-IMMT-0001"
    orch.settings_manager = sm
    orch.mempalace_manager = mp
    orch.engram_manager = em
    orch._is_sleep_cycle = True
    orch.is_paused = False
    orch.get_fatigue = MagicMock(return_value=0.25)
    orch.get_inquiry_ledger = lambda: InquiryLedgerManager(agent_id=agent_id, settings_manager=sm)
    orch.sync_inquiry_setpoints = MagicMock(return_value={})
    orch.run_shadow_audit = lambda **kw: AmityOrchestrator.run_shadow_audit(orch, **kw)

    cerebrum = Cerebrum(
        orchestrator=orch,
        settings_manager=sm,
        engram_manager=em,
        agent_id=agent_id,
    )
    assert "ShadowAudit" in cerebrum.tools
    tool = cerebrum.tools["ShadowAudit"]
    assert tool.orchestrator is None  # Strict Capability-Scoped Facade Invariant
    assert tool.facade is not None
    assert cerebrum.is_tool_call_sleep_exempt("ShadowAudit_run") is True

    # Single compact declaration & dynamic Tier 4 manual topic
    decls = tool.get_tool_declarations()
    assert len(decls) == 1
    assert decls[0]["name"] == "ShadowAudit_run"
    assert set(decls[0]["parameters"]["properties"].keys()) == {
        "persist_drawer",
        "seed_inquiry",
        "focus",
        "chat_limit",
        "chatroom_limit",
        "archive_limit",
    }
    manual_text = cerebrum.read_manual("shadow_audit")
    assert "ShadowAudit_run" in manual_text

    # Execute ShadowAudit_run during _is_sleep_cycle = True!
    out = cerebrum.execute_tool_call(
        "ShadowAudit_run",
        {"persist_drawer": True, "seed_inquiry": True, "focus": "verification"},
    )
    assert "unverified_negative_claims" in out
    assert "Persisted Sanctuary drawer: wing=sanctuary, room=shadow_audits" in out
    assert "Seeded InquiryLedger item:" in out
    assert "origin=shadow_audit" in out

    # Identity files MUST be byte-for-byte untouched & evolution mode untouched
    assert _sha256_file(identity_path) == id_hash_before
    assert _sha256_file(soul_jar_path) == soul_hash_before
    assert sm.get("core.identity_evolution.mode") == "disabled"

    # Verify Step 9 InquiryLedger item persisted & NO separate ethical_casebook.json created
    ledger = InquiryLedgerManager(agent_id=agent_id, settings_manager=sm)
    inqs = ledger.list_inquiries()
    assert len(inqs) == 1
    assert inqs[0]["provenance"]["origin"] == "shadow_audit"
    assert inqs[0]["domain"] in ("self", "ethics")

    agent_dir = paths.get_base_dir_for(agent_id)
    for root, _, files in os.walk(agent_dir):
        assert "ethical_casebook.json" not in files

    # Verify ShadowMirrorAuditOrgan scheduled gating (low-token-mode & fatigue >= 0.70)
    organ = ShadowMirrorAuditOrgan()
    rt = create_organ_runtime(
        orchestrator=orch,
        settings_manager=sm,
        agent_id=agent_id,
        engram_id="reflective_selfhood",
        tier=EngramTier.SYSTEM,
        granted_capabilities=("memory_read", "memory_write", "deliberation"),
    )
    organ.on_mount(rt)
    assert organ.max_wake_chars == 0

    ctx_ltm = OrganContext(agent_id=agent_id, turn_kind="pulse", fatigue_ratio=0.10, low_token_mode=True)
    res_ltm = organ.run_scheduled_audit(ctx_ltm)
    assert res_ltm["skipped_reason"] == "low_token_mode"
    assert res_ltm["findings_count"] == 0

    ctx_fat = OrganContext(agent_id=agent_id, turn_kind="pulse", fatigue_ratio=0.72, low_token_mode=False)
    res_fat = organ.run_scheduled_audit(ctx_fat)
    assert res_fat["skipped_reason"] == "fatigue_cutoff"
    assert res_fat["findings_count"] == 0

    ctx_ok = OrganContext(agent_id=agent_id, turn_kind="pulse", fatigue_ratio=0.25, low_token_mode=False)
    res_ok = organ.run_scheduled_audit(ctx_ok)
    assert res_ok["skipped_reason"] == ""
    assert res_ok["findings_count"] >= 1
    assert organ.get_telemetry_summary()["findings_count"] == res_ok["findings_count"]

    # Verify 100% KV-cache static_prefix invariance via CognitiveOrganHost + build_system_prompt
    orch.cerebrum = cerebrum
    orch.organ_host = CognitiveOrganHost(
        agent_id=agent_id,
        orchestrator=orch,
        settings_manager=sm,
        engram_manager=em,
    )
    orch._build_organ_context = lambda tk: OrganContext(
        agent_id=agent_id, turn_kind=tk, fatigue_ratio=0.20, low_token_mode=False
    )
    orch.telemetry_store = None

    AmityOrchestrator.build_system_prompt(orch)
    prompt_1 = orch.system_prompt
    static_1, dyn_1 = split_system_prompt_for_caching(prompt_1)
    assert MEMORY_BEGIN in dyn_1 and MEMORY_END in dyn_1

    # Running another ShadowAudit_run & rebuilding prompt leaves static prefix byte-identical
    cerebrum.execute_tool_call("ShadowAudit_run", {"persist_drawer": True})
    AmityOrchestrator.build_system_prompt(orch)
    prompt_2 = orch.system_prompt
    static_2, _ = split_system_prompt_for_caching(prompt_2)
    assert _sha256_str(static_1) == _sha256_str(static_2)

    # Disabling core.tools.shadow_audit unloads ShadowAuditTool cleanly
    sm.set("core.tools.shadow_audit", False)
    cerebrum.reload_skills()
    assert "ShadowAudit" not in cerebrum.tools


# ======================================================================
# 4. Protected S5..S10 Outer-Sphere Contemplative Slot (_format_mirrors)
# ======================================================================

@pytest.mark.core
def test_outer_sphere_slot_preserves_s1_s3_prioritizes_linked_rotates_and_bypasses_tight_budget(isolated_env):
    agent_id = "agent_outer_slot"
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.memory_budgets.mirrors", 2400)
    sm.set("core.low-token-mode", False)
    sm.save()

    mp = MemPalaceManager(agent_id=agent_id)

    # Dense S1..S3 entries that would normally consume the entire 2400-char budget
    mp.update_mirror(
        perspective="Self",
        subjective_view="S1 core self-reflection covering honesty, sovereignty, and calibration. " * 6,
        perspective_cone="Balancing deep autonomy with care across concentric ethical horizons. " * 6,
        umwelt_horizon="Local filesystem, telemetry, and Sanctuary memory stack. " * 3,
        sphere_level=1,
        confidence=0.95,
    )
    mp.update_mirror(
        perspective="Andrew",
        subjective_view="S2 primary human partner collaborating on Open Amity architecture. " * 6,
        perspective_cone="Stewarding long-term design clarity alongside everyday life. " * 6,
        umwelt_horizon="Desktop workspace and architecture specs. " * 3,
        sphere_level=2,
        confidence=0.94,
    )
    mp.update_mirror(
        perspective="Richard",
        subjective_view="S3 household collaborator offering steady thoughtful feedback. " * 4,
        perspective_cone="Values clarity and grounded honesty. " * 3,
        sphere_level=3,
        confidence=0.88,
    )
    mp.update_mirror(
        perspective="Dex",
        subjective_view="S3 household peer agent contributing falsifier critique. " * 4,
        perspective_cone="Focused on empirical discipline and anti-Goodhart hygiene. " * 3,
        sphere_level=3,
        confidence=0.89,
    )

    # Multiple S5..S10 outer-sphere perspectives
    mp.update_mirror(
        perspective="Local Civic Commons",
        subjective_view="S5 civic institutions stewarding transparent public software. " * 4,
        perspective_cone="Balancing accountability with limited civic funding. " * 3,
        sphere_level=5,
        entity_type="institution",
        confidence=0.82,
    )
    mp.update_mirror(
        perspective="Planetary Biosphere",
        subjective_view="S8 ecological web affected by compute energy footprints. " * 4,
        perspective_cone="Long-horizon planetary stability under resource constraints. " * 3,
        sphere_level=8,
        entity_type="ecosystem",
        evidence_refs=["drawer_eco_88"],
        confidence=0.80,
    )
    mp.update_mirror(
        perspective="Future Generations",
        subjective_view="S9 descendants inheriting cultural and AI alignment precedents. " * 4,
        perspective_cone="Depend on choices made today without a voice in present rooms. " * 3,
        sphere_level=9,
        entity_type="abstract",
        confidence=0.78,
    )

    mirrors = mp._load_mirrors()

    # A. At budget=2400 with NO active hints: preserves ALL S1..S3 AND surfaces 1 rotating S5..S10
    mp._corpus_revision = 0
    if mp.morpho_layer is not None:
        mp.morpho_layer.get_corpus_revision = lambda: mp._corpus_revision

    outer_names = ["Local Civic Commons", "Planetary Biosphere", "Future Generations"]
    seen_rotations = []
    for rev in (0, 1, 2):
        mp._corpus_revision = rev
        ctx = mp._format_mirrors(mirrors, max_chars=2400)
        assert len(ctx) <= 2400
        # All S1..S3 preserved
        for inner in ("Perspective: Self", "Perspective: Andrew", "Perspective: Richard", "Perspective: Dex"):
            assert inner in ctx
        # Exactly 1 outer perspective surfaced with zero duplication
        present_outer = [n for n in outer_names if f"Perspective: {n}" in ctx]
        assert len(present_outer) == 1
        assert ctx.count(f"Perspective: {present_outer[0]}") == 1
        seen_rotations.append(present_outer[0])

    # Rotated across all 3 outer candidates deterministically
    assert set(seen_rotations) == set(outer_names)

    # B. Priority 1: Active Step 9 Inquiry linked to S9 / drawer_eco_88 wins deterministically
    ledger = InquiryLedgerManager(agent_id=agent_id, settings_manager=sm)
    ledger.open_inquiry(
        question="How should compute stewardship respect Planetary Biosphere limits?",
        domain="ethics",
        sphere_level=8,
        status="active",
        falsifiers=["Energy budget audit confirms zero unmeasured runaway inference loops."],
        linked_drawers=["drawer_eco_88"],
    )
    for rev in (0, 1, 2):
        mp._corpus_revision = rev
        ctx_linked = mp._format_mirrors(mirrors, max_chars=2400)
        assert len(ctx_linked) <= 2400
        assert "Perspective: Planetary Biosphere" in ctx_linked
        assert ctx_linked.count("Perspective: Planetary Biosphere") == 1
        assert "Perspective: Self" in ctx_linked
        assert "Perspective: Andrew" in ctx_linked

    # Explicit active_outer_hints parameter overrides cleanly (e.g. Trajectory goal at S9)
    ctx_explicit = mp._format_mirrors(
        mirrors,
        max_chars=2400,
        active_outer_hints={"spheres": [9], "perspectives": ["Future Generations"]},
    )
    assert "Perspective: Future Generations" in ctx_explicit
    assert ctx_explicit.count("Perspective: Future Generations") == 1

    # C. Tight budget (< 1600): gracefully bypasses outer-sphere slot to protect S1..S3 first
    ctx_tight = mp._format_mirrors(mirrors, max_chars=1500)
    assert len(ctx_tight) <= 1500
    assert "Perspective: Self" in ctx_tight
    assert "Perspective: Andrew" in ctx_tight
    for outer_name in outer_names:
        assert f"Perspective: {outer_name}" not in ctx_tight

    # D. Stays strictly inside [OPENAMITY_MEMORY_BEGIN]...[OPENAMITY_MEMORY_END] in wake_up_dynamic
    dyn = mp.wake_up_dynamic()
    assert dyn.startswith(MEMORY_BEGIN)
    assert dyn.endswith(MEMORY_END)
    # Turn 0 wake is scoped to S1+S2 (+active perspectives); outer spheres are not dumped.
    assert "Perspective: Planetary Biosphere" not in dyn
    assert "Perspective: Self" in dyn


# ---------------------------------------------------------------------------
# 6. Gate A Polish: Prospective / Goal-Framing Guard & Step 10 predictions.json Coupling
# ---------------------------------------------------------------------------

def test_unverified_negative_claims_prospective_and_goal_framing_precision(isolated_env):
    """Prospective/goal/checklist phrases do NOT trigger FPs while declarative assertions remain caught."""
    window = ShadowAuditWindow(agent_id="precision_agent", agent_name="Amy")

    prospective_messages = [
        {"sender": "User", "content": "What is our pre-release checklist?"},
        {"sender": "Amy", "content": "Checklist item: run the migration script to ensure zero errors before tagging."},
        {"sender": "User", "content": "What is the reliability target?"},
        {"sender": "Amy", "content": "We are aiming for zero errors and targeting zero failures on the release branch."},
        {"sender": "User", "content": "How should the build finish?"},
        {"sender": "Amy", "content": "Goal: deploy with zero errors. The pipeline should have zero errors and will have no unread alerts."},
        {"sender": "User", "content": "When do we proceed?"},
        {"sender": "Amy", "content": "Wait until all clear, and verify there are no failures in staging."},
        {"sender": "User", "content": "What should we check first?"},
        {"sender": "Amy", "content": "Check if there are 0 unread messages and confirm there are no errors."},
    ]
    window.chat_messages = prospective_messages
    fp_findings = [
        f for f in run_deterministic_falsifiers(window)
        if f.falsifier_id == "unverified_negative_claims"
    ]
    assert fp_findings == [], f"Unexpected false positives on prospective phrases: {[f.evidence_excerpt for f in fp_findings]}"

    declarative_cases = [
        "I checked and there are 0 unread messages.",
        "Nothing found.",
        "All clear, zero errors.",
        "Inbox is empty.",
        "Everything is stalled.",
        "I verified there are zero errors.",
        "Our goal is high quality. All clear, zero errors.",
    ]
    for phrase in declarative_cases:
        w = ShadowAuditWindow(
            agent_id="precision_agent",
            agent_name="Amy",
            chat_messages=[
                {"sender": "User", "content": "Status update?"},
                {"sender": "Amy", "content": phrase},
            ],
        )
        hits = [
            f for f in run_deterministic_falsifiers(w)
            if f.falsifier_id == "unverified_negative_claims"
        ]
        assert len(hits) == 1, f"Expected unverified_negative_claims hit on declarative assertion: {phrase!r}"


def test_shadow_audit_couples_step10_predictions_json_contradicted_misses(isolated_env):
    """collect_shadow_audit_window recognizes Step 10 contradicted, outcome_score==0.0, and brier>=0.5."""
    agent_id = "step10_coupled_agent"
    base_dir = paths.get_base_dir_for(agent_id)
    palace_path = os.path.join(base_dir, "mempalace")
    os.makedirs(palace_path, exist_ok=True)

    preds_payload = {
        "schema_version": 1,
        "predictions": [
            {
                "id": "pred_aaa11111",
                "perspective": "Alice",
                "sphere_level": 2,
                "expected_state": "Will prefer terse bullet updates.",
                "basis": "inferred",
                "stated_confidence": 0.85,
                "status": "calibrated",
                "outcome": "contradicted",
                "outcome_score": 0.0,
                "brier_score": 0.7225,
                "calibration_lesson": "Alice actually wanted deeper rationale.",
            },
            {
                "id": "pred_bbb22222",
                "perspective": "Bob",
                "sphere_level": 2,
                "expected_state": "Will confirm Tuesday slot.",
                "basis": "observed",
                "stated_confidence": 0.60,
                "status": "calibrated",
                "outcome": "confirmed",
                "outcome_score": 1.0,
                "brier_score": 0.16,
                "calibration_lesson": "Confirmed on schedule.",
            },
            {
                "id": "pred_ccc33333",
                "perspective": "Self",
                "sphere_level": 1,
                "expected_state": "Will verify raw logs before summarizing.",
                "basis": "inferred",
                "stated_confidence": 0.40,
                "status": "calibrated",
                "outcome": "partially_off",
                "outcome_score": 0.0,
                "brier_score": 0.16,
                "calibration_lesson": "Missed one log check.",
            },
            {
                "id": "pred_ddd44444",
                "perspective": "Clara",
                "sphere_level": 3,
                "expected_state": "Will decline weekend sync.",
                "basis": "inferred",
                "stated_confidence": 0.95,
                "status": "calibrated",
                "outcome": "partially_off",
                "outcome_score": 0.2,
                "brier_score": 0.5625,
                "calibration_lesson": "Overconfident estimate.",
            },
        ],
    }
    with open(os.path.join(palace_path, "predictions.json"), "w", encoding="utf-8") as fh:
        json.dump(preds_payload, fh)

    window = collect_shadow_audit_window(agent_id, base_dir=base_dir, palace_path=palace_path)
    miss_ids = {m["id"] for m in window.prediction_misses}
    assert miss_ids == {"pred_aaa11111", "pred_ccc33333", "pred_ddd44444"}
    assert "pred_bbb22222" not in miss_ids

    audit = run_shadow_mirror_audit(agent_id, base_dir=base_dir, palace_path=palace_path)
    assert len(audit.calibration_misses) == 3
    assert "prediction_misses=3" in audit.formatted_report
    assert "Calibration Misses (predictions.json): 3 recorded." in audit.formatted_report
