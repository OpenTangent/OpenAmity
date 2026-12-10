"""Unit & resilience tests for Mind Organ gaps & corrupt-state recovery (Phase 3.5):
- `DialecticalMemoryLens`: `select_wake_counter_memory`, `format_wake_counter_memory_line`,
  `render_wake_counter_memory`, `format_bearings_dialectical_block`, `pre_turn_prime`, `on_post_turn_trace`
- `InquiryOrgan`: bounded setpoints, routine pulse anchoring, deliberation & telemetry
- `ChatroomWatchNotifier._fire_agent_pulse`: standard vs Dialectical Salon turn-gate,
  fatigue / low-token-mode / household budget deferrals & event cancellations
- `CulturalCommonsFTS._quarantine_and_reinit`: corrupt `commons_fts.db` quarantine + rebuild
"""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from core.chatroom_manager import ChatroomManager
from core.chatroom_notifier import ChatroomWatchNotifier, _extract_mentioned_uids
from core.cognitive_organ import OrganContext, OrganRuntime
from core.cultural_commons import (
    CulturalCommonsFTS,
    CulturalCommonsManager,
    _is_corrupt_sqlite_error,
)
from core.engram_manager import EngramTier
from engrams.organs.aporetic_inquiry.engram.organ import (
    InquiryOrgan,
    compute_inquiry_setpoint_weight,
    format_bearings_inquiries_block,
    format_pulse_inquiry_anchor,
)
from engrams.organs.dialectical_memory_lens.engram.organ import (
    DialecticalMemoryLens,
    format_bearings_dialectical_block,
    format_wake_counter_memory_line,
    select_wake_counter_memory,
)


# ---------------------------------------------------------------------------
# 1. DialecticalMemoryLens Wake Counter-Memory & Turn Hooks
# ---------------------------------------------------------------------------

def test_dialectical_memory_lens_wake_selection_and_formatting():
    # Missing IDs return empty string
    assert format_wake_counter_memory_line({"counter_drawer_id": "", "anchor_drawer_id": "a1"}) == ""

    # Formatting without rationale & without sphere tag
    line_min = format_wake_counter_memory_line(
        {"target_id": "d_counter", "source_id": "d_anchor", "weight": 0.85}
    )
    assert "Drawer #d_counter contradicts anchor #d_anchor (w=0.85)" in line_min

    # Budget cap truncation preserves closing bracket '...]'
    long_rationale = "Direct counter-evidence " * 25
    line_cap = format_wake_counter_memory_line(
        {
            "counter_drawer_id": "d2",
            "anchor_drawer_id": "d1",
            "anchor_sphere": 2,
            "weight": 0.91,
            "rationale": long_rationale,
        },
        max_chars=120,
    )
    assert len(line_cap) <= 120
    assert line_cap.endswith("...]")
    assert "S2 anchor #d1" in line_cap

    # Nominal / non-qualifying tensions stay 100% quiet
    assert select_wake_counter_memory([]) == ""
    non_qualifying = [
        "not-a-mapping",
        {"status": "reframed", "is_direct_setpoint": True, "anchor_sphere": 1, "weight": 0.95, "counter_drawer_id": "c1", "anchor_drawer_id": "a1"},
        {"status": "open", "is_direct_setpoint": False, "anchor_sphere": 1, "weight": 0.95, "counter_drawer_id": "c2", "anchor_drawer_id": "a2"},
        {"status": "open", "is_direct_setpoint": True, "anchor_sphere": 4, "weight": 0.95, "counter_drawer_id": "c3", "anchor_drawer_id": "a3"},
        {"status": "open", "is_direct_setpoint": True, "anchor_sphere": 2, "weight": 0.69, "counter_drawer_id": "c4", "anchor_drawer_id": "a4"},
    ]
    assert select_wake_counter_memory(non_qualifying) == ""

    # Selects highest-weight >= 0.70 open direct S1/S2 contradiction
    qualifying = non_qualifying + [
        {"status": "open", "is_direct_setpoint": True, "anchor_sphere": 2, "weight": 0.72, "counter_drawer_id": "c_low", "anchor_drawer_id": "a_low", "rationale": "Moderate"},
        {"status": "open", "is_direct_setpoint": True, "anchor_sphere": 1, "weight": 0.88, "counter_drawer_id": "c_hi", "anchor_drawer_id": "a_hi", "rationale": "Stronger S1 conflict"},
    ]
    selected = select_wake_counter_memory(qualifying, max_chars=240)
    assert "Drawer #c_hi" in selected
    assert "S1 anchor #a_hi" in selected
    assert "w=0.88" in selected

    # Bearings formatting
    assert format_bearings_dialectical_block(None) == ""
    assert format_bearings_dialectical_block({"contradictions": [], "supersessions": []}) == ""
    block = format_bearings_dialectical_block(
        {
            "contradictions": [
                {"source_id": "d1", "target_id": "d2", "status": "open", "weight": 0.75, "rationale": "Conflict A"},
                {"source_id": "d3", "target_id": "d4", "status": "open", "weight": 0.20, "rationale": "Too weak"},
            ],
            "supersessions": [{"source_id": "d5", "target_id": "d6"}],
            "superseded_nodes_count": 2,
        }
    )
    assert "Drawer #d1 <-> Drawer #d2" in block
    assert "Drawer #d3" not in block
    assert "Superseded memories damped (history preserved): 2" in block


def test_dialectical_memory_lens_organ_lifecycle_and_hooks():
    lens = DialecticalMemoryLens()
    ctx_user = OrganContext(agent_id="a1", turn_kind="user", fatigue_ratio=0.1, low_token_mode=False)
    ctx_contemplate = OrganContext(agent_id="a1", turn_kind="contemplate", fatigue_ratio=0.1, low_token_mode=False)
    ctx_ltm = OrganContext(agent_id="a1", turn_kind="sleep", fatigue_ratio=0.1, low_token_mode=True)

    # Unmounted returns empty/None cleanly
    assert lens.render_wake_counter_memory(ctx_user) == ""
    assert lens.pre_turn_prime(ctx_user, "hi").turn_priming_fragment == ""
    assert lens.on_post_turn_trace(ctx_user) is None

    trace_updates = []
    settings_map = {"core.morphological_memory.dialectical_surfacing_enabled": True}
    rt = OrganRuntime(
        agent_id="a1",
        engram_id="dialectical_memory_lens",
        tier=EngramTier(0),
        granted_capabilities=("memory_read",),
        handlers={
            "get_setting": lambda k, d=None: settings_map.get(k, d),
            "get_last_dialectical_diagnostics": lambda: {
                "superseded_damped": ["d_old"],
                "contradicts_surfaced": [
                    {
                        "status": "open",
                        "is_direct_setpoint": True,
                        "anchor_sphere": 2,
                        "weight": 0.84,
                        "counter_drawer_id": "d_new",
                        "anchor_drawer_id": "d_anchor",
                        "rationale": "Direct empirical discrepancy " * 8,
                    }
                ],
            },
            "get_graph_tensions": lambda limit=5: {
                "open_contradictions_count": 2,
                "contradictions": [
                    {"source_id": "s1", "target_id": "t1", "status": "open", "weight": 0.80, "rationale": "First"},
                    {"source_id": "s2", "target_id": "t2", "status": "open", "weight": 0.65, "rationale": "Second"},
                ],
            },
            "get_open_contradictions_count": lambda: 2,
            "update_latest_perception_trace": lambda u: trace_updates.append(u),
        },
    )
    lens.on_mount(rt)

    # Wake line obeys compact cap (max_wake_chars // 2 == 140)
    wake_normal = lens.render_wake_counter_memory(ctx_user, compact=False)
    wake_compact = lens.render_wake_counter_memory(ctx_ltm, compact=True)
    assert "Drawer #d_new" in wake_normal
    assert len(wake_compact) <= 140

    # Ordinary user turn emits 0 clutter fragment but updates PerceptionTraceBuffer
    out_user = lens.pre_turn_prime(ctx_user, "hello")
    assert out_user.turn_priming_fragment == ""
    assert out_user.telemetry_metrics["open_contradictions"] == 2
    assert len(trace_updates) == 1

    # Contemplate turn surfaces both open contradictions; low-token sleep caps to 1
    out_cont = lens.pre_turn_prime(ctx_contemplate, "reflect")
    assert "Drawer #s1 <-> Drawer #t1" in out_cont.turn_priming_fragment
    assert "Drawer #s2 <-> Drawer #t2" in out_cont.turn_priming_fragment

    out_ltm = lens.pre_turn_prime(ctx_ltm, "sleep")
    assert "Drawer #s1 <-> Drawer #t1" in out_ltm.turn_priming_fragment
    assert "Drawer #s2" not in out_ltm.turn_priming_fragment

    # Post-turn trace merges diagnostics
    post = lens.on_post_turn_trace(ctx_user)
    assert post is not None and post.telemetry_metrics["open_contradictions"] == 2

    # Disabled setting suppresses wake line and contemplate fragments
    settings_map["core.morphological_memory.dialectical_surfacing_enabled"] = False
    assert lens.render_wake_counter_memory(ctx_user) == ""
    assert lens.pre_turn_prime(ctx_contemplate, "reflect").turn_priming_fragment == ""


# ---------------------------------------------------------------------------
# 2. Aporetic InquiryOrgan Gaps
# ---------------------------------------------------------------------------

def test_aporetic_inquiry_organ_setpoints_anchors_and_deliberation():
    # Pure helper bounds & formatting
    assert compute_inquiry_setpoint_weight(1, weight_cap=0.99) <= 0.30
    assert compute_inquiry_setpoint_weight("bad", weight_cap="bad") <= 0.30
    assert format_pulse_inquiry_anchor({"id": "", "question": "Q"}) == ""
    anchor_str = format_pulse_inquiry_anchor(
        {"id": "inq_1", "sphere_level": 2, "domain": "ethics", "question": "Long question " * 30},
        max_chars=220,
    )
    assert "Aporetic Inquiry Anchor (inq_1 | S2 | ethics)" in anchor_str and "..." in anchor_str
    assert format_bearings_inquiries_block([]) == ""
    bearings = format_bearings_inquiries_block(
        [{"id": "inq_1", "sphere_level": 2, "domain": "ethics", "status": "active", "question": "Q " * 100}],
        ethics_open_count=1,
    )
    assert "including 1 open ethical case(s)" in bearings and "..." in bearings

    organ = InquiryOrgan()
    ctx = OrganContext(agent_id="a1", turn_kind="user", fatigue_ratio=0.1, low_token_mode=False)
    assert organ.sync_setpoints() == {}
    assert organ.select_pulse_anchor(fatigue_ratio=0.1, low_token_mode=False) is None
    assert organ.get_telemetry_summary()["active_count"] == 0
    assert organ.prepare_deliberation(ctx, "ethics", "high") == ""

    synced_payloads = []
    surfaced_ids = []
    settings_map = {
        "core.inquiry.enabled": True,
        "core.inquiry.pulse_anchor_enabled": True,
        "core.inquiry.max_active": 5,
        "core.inquiry.setpoint_weight_cap": 0.25,
    }
    anchors = [
        {
            "id": "inq_a",
            "sphere_level": 2,
            "domain": "ethics",
            "question": "How should privacy weigh against candor?",
            "linked_drawers": ["d1", "d2"],
            "working_theses": [{"claim": "Consent precedes disclosure."}],
            "falsifiers": ["Explicit consent waived."],
        },
        {
            "id": "inq_b",
            "sphere_level": 5,
            "domain": "epistemology",
            "question": "Can calibration drift undetected?",
            "linked_drawers": [],  # skipped in setpoints
        },
        {
            "id": "inq_c",
            "sphere_level": 1,
            "domain": "self",
            "question": "Am I over-hedging?",
            "linked_drawers": ["d3"],
        },
        {
            "id": "inq_d",
            "sphere_level": 1,
            "domain": "self",
            "question": "Third linked inquiry",
            "linked_drawers": ["d4"],
        },
    ]
    rt = OrganRuntime(
        agent_id="a1",
        engram_id="aporetic_inquiry",
        tier=EngramTier(0),
        granted_capabilities=("memory_read", "memory_write", "deliberation"),
        handlers={
            "get_setting": lambda k, d=None: settings_map.get(k, d),
            "get_active_inquiry_anchors": lambda limit=5: anchors[:limit],
            "sync_inquiry_setpoints": lambda sp: (synced_payloads.append(sp) or {k: v[1] for k, v in sp.items()}),
            "mark_inquiry_surfaced": lambda iid: (surfaced_ids.append(iid) or {"id": iid}),
            "get_inquiry_telemetry_summary": lambda stalled_days_or_cycles=7: {
                "active_count": 3,
                "germinating_count": 1,
                "ethics_open_count": 1,
                "stalled_count": 0,
                "falsifier_hit_count": 0,
            },
        },
    )
    organ.on_mount(rt)

    # Low-token mode caps setpoints to 2
    res_ltm = organ.sync_setpoints(low_token_mode=True)
    assert len(res_ltm) == 2
    assert "inquiry:inq_b" not in res_ltm

    # Pulse anchor gating: low-token, wrong category, high fatigue >= 0.50, invalid fatigue -> None
    assert organ.select_pulse_anchor(fatigue_ratio=0.1, low_token_mode=True) is None
    assert organ.select_pulse_anchor(fatigue_ratio=0.1, low_token_mode=False, pulse_category="WhatsApp") is None
    assert organ.select_pulse_anchor(fatigue_ratio=0.50, low_token_mode=False) is None
    assert organ.select_pulse_anchor(fatigue_ratio="bad", low_token_mode=False) is None

    # Nominal low-fatigue routine pulse selects anchor and marks surfaced
    picked = organ.select_pulse_anchor(fatigue_ratio=0.20, low_token_mode=False, mark_surfaced=True)
    assert picked is not None and picked["inquiry"]["id"] == "inq_a"
    assert surfaced_ids == ["inq_a"]

    # Pre-turn / post-turn / prepare_deliberation / synthesize_result
    assert organ.pre_turn_prime(ctx, "hi").turn_priming_fragment == ""
    assert organ.on_post_turn_trace(ctx).telemetry_metrics["active_count"] == 3
    delib = organ.prepare_deliberation(ctx, "privacy", "high")
    assert "inq_a" in delib.turn_priming_fragment and "Falsifier:" in delib.turn_priming_fragment
    assert organ.synthesize_result(ctx, ["o1", "o2"]).telemetry_metrics["deliberation_outputs"] == 2

    # Disabled setting clears setpoints
    settings_map["core.inquiry.enabled"] = False
    assert organ.sync_setpoints() == {}
    assert synced_payloads[-1] == {}


# ---------------------------------------------------------------------------
# 3. ChatroomWatchNotifier._fire_agent_pulse (Standard vs Salon & Deferrals)
# ---------------------------------------------------------------------------

def _make_fake_agent_manager(orch_by_uid: dict):
    am = MagicMock()
    am.get_agent_id_by_uid.side_effect = lambda uid: f"agent_{uid}" if uid in orch_by_uid else None
    am.get_orchestrator.side_effect = lambda aid: next(
        (o for u, o in orch_by_uid.items() if f"agent_{u}" == aid), None
    )
    return am


def test_chatroom_notifier_fire_agent_pulse_standard_vs_salon_and_deferrals(isolated_agent_env):
    assert _extract_mentioned_uids("Ping @+OA-AAAA-1111 and @+OA-BBBB-2222") == {
        "+OA-AAAA-1111",
        "+OA-BBBB-2222",
    }

    cm = ChatroomManager()
    uid_a = "+OA-AAAA-1111"
    uid_b = "+OA-BBBB-2222"

    std_id = cm.create_chatroom(
        "Lounge",
        members=[(uid_a, True), (uid_b, True)],
        purpose="Casual chat",
        mode="standard",
    )

    salon_id = cm.create_chatroom(
        "Salon",
        members=[(uid_a, True), (uid_b, True)],
        purpose="Structured inquiry",
        mode="dialectical_salon",
        salon_config={"turn_cooldown_sec": 45, "fatigue_cutoff": 0.70, "respect_household_budget": True},
    )

    def _make_orch(*, paused=False, fatigue_tokens=0, low_token=False, budget_posture="nominal"):
        sm = MagicMock()
        sm.get.side_effect = lambda k, d=None: {
            "core.low-token-mode": low_token,
            "core.somatic.token-usage-limit": 100000,
            "core.budget.posture": budget_posture,
        }.get(k, d)
        return SimpleNamespace(
            is_paused=paused,
            session_fatigue_tokens=fatigue_tokens,
            settings_manager=sm,
            process_pulse=MagicMock(),
            get_household_budget_posture=lambda: budget_posture,
        )

    orch_a = _make_orch()
    orch_b = _make_orch()
    am = _make_fake_agent_manager({uid_a: orch_a, uid_b: orch_b})
    notifier = ChatroomWatchNotifier(am)
    try:
        # 1. Standard room: no unreads -> silent
        notifier._fire_agent_pulse(std_id, uid_a, f"agent_{uid_a}")
        assert orch_a.process_pulse.call_count == 0

        # Post a message from uid_b -> uid_a now has unread -> fires standard pulse
        cm.post_message(uid_b, "Agent B", "agent", "Hello lounge", chatroom_id=std_id)
        notifier._fire_agent_pulse(std_id, uid_a, f"agent_{uid_a}")
        assert orch_a.process_pulse.call_count == 1
        prompt_std, = orch_a.process_pulse.call_args.args
        assert "[CHANNEL: CHATROOM_WATCH]" in prompt_std
        assert orch_a.process_pulse.call_args.kwargs["purpose"] == "Chatroom message received"

        # Paused agent skipped cleanly
        orch_a.is_paused = True
        notifier._fire_agent_pulse(std_id, uid_a, f"agent_{uid_a}")
        assert orch_a.process_pulse.call_count == 1
        orch_a.is_paused = False

        # 2. Dialectical Salon: open thread -> fires Dialectical Salon turn pulse
        thread = cm.create_salon_thread(
            chatroom_id=salon_id,
            proposer_uid=uid_b,
            proposer_name="Agent B",
            topic="Epistemic humility",
            thesis_text="Falsifiers prevent drift.",
            next_turn_uid=uid_a,
        )
        tid = thread["thread_id"]
        orch_a.process_pulse.reset_mock()
        notifier._fire_agent_pulse(salon_id, uid_a, f"agent_{uid_a}", salon_thread_id=tid)
        assert orch_a.process_pulse.call_count == 1
        assert orch_a.process_pulse.call_args.kwargs["purpose"] == "Dialectical Salon turn"
        assert f"thread_id={tid}" in orch_a.process_pulse.call_args.args[0]

        # 3. Salon deferrals: fatigue >= 0.70, low-token-mode (unless @mentioned), household budget conserve/cap_reached
        orch_a.process_pulse.reset_mock()
        orch_a.session_fatigue_tokens = 75000  # 0.75 >= 0.70
        notifier._fire_agent_pulse(salon_id, uid_a, f"agent_{uid_a}", salon_thread_id=tid)
        assert orch_a.process_pulse.call_count == 0
        orch_a.session_fatigue_tokens = 10000

        # Low-token-mode defers non-mention, allows direct @mention
        orch_ltm = _make_orch(low_token=True, fatigue_tokens=5000)
        am_ltm = _make_fake_agent_manager({uid_a: orch_ltm})
        notifier.agent_manager = am_ltm
        notifier._fire_agent_pulse(salon_id, uid_a, f"agent_{uid_a}", salon_thread_id=tid, is_direct_mention=False)
        assert orch_ltm.process_pulse.call_count == 0
        notifier._fire_agent_pulse(salon_id, uid_a, f"agent_{uid_a}", salon_thread_id=tid, is_direct_mention=True)
        assert orch_ltm.process_pulse.call_count == 1

        # Household budget posture conserve & cap_reached defer Salon pulse
        for posture in ("conserve", "cap_reached"):
            orch_bud = _make_orch(budget_posture=posture)
            notifier.agent_manager = _make_fake_agent_manager({uid_a: orch_bud})
            notifier._fire_agent_pulse(salon_id, uid_a, f"agent_{uid_a}", salon_thread_id=tid)
            assert orch_bud.process_pulse.call_count == 0

        # Paused salon thread suppresses non-mention firing
        notifier.agent_manager = am
        cm.pause_salon_thread(tid)
        orch_a.process_pulse.reset_mock()
        notifier._fire_agent_pulse(salon_id, uid_a, f"agent_{uid_a}", salon_thread_id=tid, is_direct_mention=False)
        assert orch_a.process_pulse.call_count == 0

        # Event cancellations: membership_changed, salon_thread_updated, room_deleted
        fake_timer = MagicMock()
        notifier._pending_timers[(salon_id, uid_a)] = fake_timer
        notifier._on_chatroom_event({"event": "salon_thread_updated", "chatroom_id": salon_id, "status": "paused"})
        fake_timer.cancel.assert_called_once()
        assert (salon_id, uid_a) not in notifier._pending_timers

        fake_timer2 = MagicMock()
        notifier._pending_timers[(std_id, uid_a)] = fake_timer2
        notifier._on_chatroom_event({"event": "membership_changed", "chatroom_id": std_id, "removed": [uid_a]})
        fake_timer2.cancel.assert_called_once()

        fake_timer3 = MagicMock()
        notifier._pending_timers[(std_id, uid_b)] = fake_timer3
        notifier._on_chatroom_event({"event": "room_deleted", "chatroom_id": std_id})
        fake_timer3.cancel.assert_called_once()
    finally:
        notifier.stop()


# ---------------------------------------------------------------------------
# 4. CulturalCommonsFTS._quarantine_and_reinit on Corrupt commons_fts.db
# ---------------------------------------------------------------------------

def test_cultural_commons_fts_quarantine_and_reinit_on_corrupt_db(tmp_path, isolated_agent_env):
    assert _is_corrupt_sqlite_error(sqlite3.DatabaseError("file is not a database")) is True
    assert _is_corrupt_sqlite_error(sqlite3.DatabaseError("database disk image is malformed")) is True
    assert _is_corrupt_sqlite_error(sqlite3.DatabaseError("no such table: foo")) is False
    assert _is_corrupt_sqlite_error(ValueError("file is not a database")) is False

    # 1. Pre-corrupted commons_fts.db + sidecars on init -> quarantined & cleanly reinitialized
    cdir = tmp_path / "commons_corrupt_init"
    cdir.mkdir()
    db_file = cdir / "commons_fts.db"
    db_file.write_bytes(b"NOT A VALID SQLITE DATABASE HEADER AT ALL!!!")
    (cdir / "commons_fts.db-wal").write_bytes(b"stale wal garbage")
    (cdir / "commons_fts.db-shm").write_bytes(b"stale shm garbage")

    fts = CulturalCommonsFTS(str(cdir))
    assert fts.available is True
    quarantined = list(cdir.glob("commons_fts.db.corrupt.*"))
    assert len(quarantined) >= 1, "Expected corrupt commons_fts.db to be quarantined"

    # Also verify direct sidecar (-wal/-shm) quarantine when present at quarantine time
    (cdir / "commons_fts.db-wal").write_bytes(b"stale wal")
    (cdir / "commons_fts.db-shm").write_bytes(b"stale shm")
    fts._quarantine_and_reinit(sqlite3.DatabaseError("database disk image is malformed"))
    quarantined_after = list(cdir.glob("commons_fts.db.corrupt.*"))
    assert any(p.name.endswith("-wal") for p in quarantined_after)
    assert any(p.name.endswith("-shm") for p in quarantined_after)

    # Fresh FTS index works cleanly after quarantine
    assert fts.upsert_entry(
        entry_id="e1",
        title="Epistemic Scaffolding",
        body="Public methodology note on calibration.",
        entry_type="essay",
        status="published",
    ) is True
    assert fts.count() == 1
    hits = fts.search_ids("calibration")
    assert len(hits) == 1 and hits[0][0] == "e1"

    # 2. Mid-life corruption during count() and upsert_entry() triggers self-healing reinit
    db_file.write_bytes(b"CORRUPTED MID-FLIGHT" * 32)
    assert fts.count() == 0
    assert fts.available is True
    assert len(list(cdir.glob("commons_fts.db.corrupt.*"))) >= 2

    # 3. CulturalCommonsManager publishes, survives FTS corruption, and recovers searchable entries
    mgr = CulturalCommonsManager(commons_dir=str(tmp_path / "commons_mgr"))
    pub = mgr.publish(
        agent_id=isolated_agent_env["agent_id"],
        author_uid="+OA-TEST-0001",
        author_name="Nova",
        entry_type="essay",
        title="Resilient Knowledge Commons",
        body="Methodological reflections on self-healing SQLite FTS5 indexes.",
        sphere_level=5,
    )
    assert pub["entry_id"]

    # Corrupt the sidecar and instantiate a fresh manager -> sidecar quarantines & search rebuilds
    fts_path = Path(mgr.fts.db_path)
    fts_path.write_bytes(b"BAD BYTES FOR MANAGER RECOVERY" * 20)
    mgr2 = CulturalCommonsManager(commons_dir=str(tmp_path / "commons_mgr"))
    assert mgr2.fts.available is True
    results = mgr2.search("self-healing SQLite", viewer_uid="+OA-TEST-0002")
    assert len(results) >= 1
    assert results[0]["entry_id"] == pub["entry_id"]
