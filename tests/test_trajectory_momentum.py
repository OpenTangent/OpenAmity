"""Sprint 1 tests for Open Amity v0.4.2 Trajectory Autonomy & Closed-Loop Momentum."""

import json
import os
import sqlite3
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from core.pulse_engine import PulseEngine
from core.settings_manager import SettingsManager
from core.trajectory_manager import VALID_GOAL_STATUSES, TrajectoryManager
from tools.pulse_tool import PulseTool
from tools.trajectory_tool import TrajectoryTool

pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setattr("config.paths.get_app_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr("config.paths.get_config_file", lambda: str(tmp_path / "config.json"))
    monkeypatch.setattr(
        "config.paths.get_base_dir_for",
        lambda aid: str(tmp_path / "agents" / (aid or "default")),
    )
    monkeypatch.setattr(
        "config.paths.get_mempalace_dir",
        lambda aid: str(tmp_path / "agents" / (aid or "default") / "mempalace"),
    )
    return tmp_path


def _make_mock_orch(agent_id: str, is_first_run: bool = False):
    orch = MagicMock()
    orch.agent_id = agent_id
    orch.is_paused = False
    orch.is_busy = False
    orch.get_fatigue.return_value = 0.0
    orch.mempalace_manager = None
    orch.pulse_engine = None
    orch.cerebrum = MagicMock()
    orch.cerebrum.tools = {}

    settings_mgr = MagicMock(spec=SettingsManager)
    settings_data = {
        "core.first-run": is_first_run,
        "core.auto-pulse.seeded": False,
        "core.paused": False,
    }
    settings_mgr.get.side_effect = lambda k, default=None: settings_data.get(k, default)
    settings_mgr.set.side_effect = lambda k, v: settings_data.__setitem__(k, v)
    settings_mgr.save.side_effect = lambda: None
    orch.settings_manager = settings_mgr
    return orch


def test_goal_waiting_parked_status_persistence_and_no_orphan_warning(isolated_env):
    agent_id = "agent_goal_lifecycle"
    tool = TrajectoryTool(agent_id=agent_id)

    assert set(VALID_GOAL_STATUSES) == {"active", "waiting", "parked", "completed"}

    # Add an active goal (no tasks -> should warn orphaned), a waiting goal, and a parked goal
    res_active = tool.execute(
        "manage_goals",
        tier="short_term",
        action="add",
        description="Ship Sprint 1",
        why="Deliver closed-loop momentum",
        sphere_level=2,
        stall_days=2.5,
    )
    assert res_active.startswith("Success: Goal added with ID goal_")
    active_id = res_active.split("ID ")[1].rstrip(".")

    res_wait = tool.execute(
        "manage_goals",
        tier="short_term",
        action="add",
        description="Deploy production release",
        status="waiting",
        wake_condition="After Andrew approves QA signoff",
    )
    assert res_wait.startswith("Success: Goal added with ID goal_")
    wait_id = res_wait.split("ID ")[1].rstrip(".")

    res_park = tool.execute(
        "manage_goals",
        tier="medium_term",
        action="add",
        description="Rewrite legacy renderer",
        status="parked",
        wake_condition="After v0.5 milestone",
    )
    assert res_park.startswith("Success: Goal added with ID goal_")
    park_id = res_park.split("ID ")[1].rstrip(".")

    # Invalid status and stall_days are rejected cleanly
    assert "Error:" in tool.execute(
        "manage_goals", tier="short_term", action="add", description="Bad", status="invalid"
    )
    assert "Error:" in tool.execute(
        "manage_goals", tier="short_term", action="add", description="Bad", stall_days=-1
    )

    # Verify JSON persistence
    tm = TrajectoryManager(agent_id=agent_id)
    data = tm.load_data()
    st_by_id = {g["id"]: g for g in data["aspirations"]["short_term"]}
    mt_by_id = {g["id"]: g for g in data["aspirations"]["medium_term"]}
    assert st_by_id[active_id]["status"] == "active"
    assert st_by_id[active_id]["stall_days"] == 2.5
    assert st_by_id[wait_id]["status"] == "waiting"
    assert st_by_id[wait_id]["wake_condition"] == "After Andrew approves QA signoff"
    assert mt_by_id[park_id]["status"] == "parked"
    assert mt_by_id[park_id]["wake_condition"] == "After v0.5 milestone"

    # Verify SQLite persistence
    conn = sqlite3.connect(tm.db_path)
    conn.row_factory = sqlite3.Row
    rows = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM aspirations").fetchall()}
    conn.close()
    assert rows[wait_id]["status"] == "waiting"
    assert rows[wait_id]["wake_condition"] == "After Andrew approves QA signoff"
    assert rows[active_id]["stall_days"] == 2.5
    assert rows[active_id]["last_progress_at"]

    # Verify bearings: waiting & parked show WAKE CONDITION and NEVER show Orphaned Goal warning
    bearings = tool.execute("get_bearings")
    goals_section = bearings.split("-- Goals & Tasks (Ordered by Priority) --")[1]
    seen_wait = seen_park = seen_active = False
    for line in goals_section.splitlines():
        if f"ID: {wait_id}" in line:
            seen_wait = True
            assert "Status: waiting" in line
            assert "Orphaned Goal" not in line
        if f"ID: {park_id}" in line:
            seen_park = True
            assert "Status: parked" in line
            assert "Orphaned Goal" not in line
        if f"ID: {active_id}" in line:
            seen_active = True
            assert "Orphaned Goal" in line
    assert seen_wait and seen_park and seen_active
    assert "WAKE CONDITION: After Andrew approves QA signoff" in goals_section
    assert "WAKE CONDITION: After v0.5 milestone" in goals_section

    # Transition waiting -> active refreshes last_progress_at
    old_ts = (datetime.now() - timedelta(days=5)).isoformat()
    data["aspirations"]["short_term"] = [
        {**g, "last_progress_at": old_ts, "updated_at": old_ts} if g["id"] == wait_id else g
        for g in data["aspirations"]["short_term"]
    ]
    tm.save_data(data)

    upd = tool.execute("manage_goals", tier="short_term", action="update", goal_id=wait_id, status="active")
    assert upd == f"Success: Goal {wait_id} updated."
    reloaded = tm.load_data()
    reloaded_wait = next(g for g in reloaded["aspirations"]["short_term"] if g["id"] == wait_id)
    assert reloaded_wait["status"] == "active"
    assert reloaded_wait["last_progress_at"] > old_ts


def test_legacy_trajectory_db_idempotent_migration_and_touch_progress(isolated_env):
    agent_id = "agent_legacy_traj_db"
    agent_dir = isolated_env / "agents" / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)
    db_path = agent_dir / "trajectory.db"

    # Seed pre-v0.4.2 schema lacking the new columns
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE aspirations (
            id TEXT PRIMARY KEY,
            tier TEXT NOT NULL DEFAULT 'short_term',
            description TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT '',
            why TEXT DEFAULT '',
            sphere_level INTEGER DEFAULT 1
        )
    """)
    conn.execute("""
        CREATE TABLE tasks (
            id TEXT PRIMARY KEY,
            description TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'pending',
            priority TEXT NOT NULL DEFAULT 'medium',
            created_at TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT '',
            why TEXT DEFAULT '',
            artifact_path TEXT DEFAULT ''
        )
    """)
    conn.execute(
        "INSERT INTO aspirations (id, tier, description, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
        ("goal_old1", "short_term", "Legacy goal", "active", "2026-01-01T00:00:00", "2026-01-01T00:00:00"),
    )
    conn.commit()
    conn.close()

    tm = TrajectoryManager(agent_id=agent_id)
    data = tm.load_data()
    assert len(data["aspirations"]["short_term"]) == 1
    assert data["aspirations"]["short_term"][0]["id"] == "goal_old1"
    assert data["aspirations"]["short_term"][0]["last_progress_at"] == "2026-01-01T00:00:00"

    # Preserve extra top-level metadata (last_reflection) when touch_goal_progress saves
    data["last_reflection"] = {"timestamp": "2026-01-02T00:00:00", "summary": "Keep me", "perceived_state": "Steady"}
    tm.save_data(data)

    assert tm.touch_goal_progress("goal_old1", note="Verified legacy migration") is True
    assert tm.touch_goal_progress("goal_missing") is False

    after = tm.load_data()
    g = after["aspirations"]["short_term"][0]
    assert g["progress_note"] == "Verified legacy migration"
    assert g["last_progress_at"] > "2026-01-01T00:00:00"
    assert after["last_reflection"]["summary"] == "Keep me"


def test_task_progress_propagation_to_parent_goal(isolated_env):
    agent_id = "agent_progress_prop"
    tool = TrajectoryTool(agent_id=agent_id)
    tm = TrajectoryManager(agent_id=agent_id)

    res_g = tool.execute("manage_goals", tier="short_term", action="add", description="Deliver coupling")
    goal_id = res_g.split("ID ")[1].rstrip(".")

    # Backdate goal last_progress_at so we can observe bumps clearly
    old_ts = (datetime.now() - timedelta(days=4)).isoformat()
    data = tm.load_data()
    data["aspirations"]["short_term"][0]["last_progress_at"] = old_ts
    data["aspirations"]["short_term"][0]["updated_at"] = old_ts
    tm.save_data(data)

    # 1. Task add propagates to parent goal
    res_t = tool.execute(
        "manage_tasks",
        action="add",
        goal_id=goal_id,
        description="Implement DB columns",
        progress_note="Started migration",
    )
    assert res_t.startswith("Success: Task added with ID tsk_")
    task_id = res_t.split("ID ")[1].rstrip(".")

    d1 = tm.load_data()
    g1 = d1["aspirations"]["short_term"][0]
    t1 = d1["tasks"][0]
    assert t1["progress_note"] == "Started migration"
    assert g1["last_progress_at"] > old_ts
    assert g1["progress_note"] == "Started migration"

    # 2. Task update propagates progress_note & timestamp to parent goal
    d1["aspirations"]["short_term"][0]["last_progress_at"] = old_ts
    tm.save_data(d1)
    res_upd = tool.execute(
        "manage_tasks",
        action="update",
        task_id=task_id,
        status="in_progress",
        progress_note="Schema passing",
    )
    assert res_upd == f"Success: Task {task_id} updated."
    d2 = tm.load_data()
    assert d2["aspirations"]["short_term"][0]["last_progress_at"] > old_ts
    assert d2["aspirations"]["short_term"][0]["progress_note"] == "Schema passing"

    # 3. Task complete (via action="complete") propagates to parent goal and archives task
    d2["aspirations"]["short_term"][0]["last_progress_at"] = old_ts
    tm.save_data(d2)
    res_comp = tool.execute(
        "manage_tasks",
        action="complete",
        task_id=task_id,
        progress_note="All tests green",
    )
    assert res_comp == f"Success: Task {task_id} completed and archived."
    d3 = tm.load_data()
    assert d3["tasks"] == []
    assert d3["aspirations"]["short_term"][0]["last_progress_at"] > old_ts
    assert d3["aspirations"]["short_term"][0]["progress_note"] == "All tests green"


def test_manage_tasks_next_pulse_at_schedules_linked_pulse(isolated_env):
    agent_id = "agent_one_step_pulse"
    tool = TrajectoryTool(agent_id=agent_id)
    res_g = tool.execute("manage_goals", tier="short_term", action="add", description="Build focus cockpit")
    goal_id = res_g.split("ID ")[1].rstrip(".")

    # Invalid ISO rejected cleanly without creating a task
    bad_res = tool.execute(
        "manage_tasks",
        action="add",
        goal_id=goal_id,
        description="Should not save",
        next_pulse_at="not-a-timestamp",
    )
    assert bad_res.startswith("Error:")
    assert TrajectoryManager(agent_id=agent_id).load_data()["tasks"] == []

    # Valid next_pulse_at on add schedules linked once-off pulse in pulses.db
    sched_1 = (datetime.now() + timedelta(hours=2)).replace(microsecond=0).isoformat()
    add_res = tool.execute(
        "manage_tasks",
        action="add",
        goal_id=goal_id,
        description="Write bearings cockpit renderer",
        progress_note="Drafted layout",
        next_pulse_at=sched_1,
        pulse_title="Finish cockpit renderer",
    )
    assert "and scheduled pulse ID " in add_res
    assert f"for {sched_1}." in add_res
    task_id = add_res.split("Task added with ID ")[1].split(" and scheduled")[0]

    db_path = isolated_env / "agents" / agent_id / "pulses.db"
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT title, context, scheduled_time, recurrence, status, goal_id, task_id, missed_acknowledged FROM pulses"
    ).fetchone()
    conn.close()
    assert row is not None
    assert row[0] == "Finish cockpit renderer"
    assert "Write bearings cockpit renderer" in row[1]
    assert "Drafted layout" in row[1]
    assert row[2] == sched_1
    assert row[3] == "none"
    assert row[4] == "pending"
    assert row[5] == goal_id
    assert row[6] == task_id
    assert row[7] == 0

    # Valid next_pulse_at on update schedules another linked pulse
    sched_2 = (datetime.now() + timedelta(hours=5)).replace(microsecond=0).isoformat()
    upd_res = tool.execute(
        "manage_tasks",
        action="update",
        task_id=task_id,
        progress_note="Unit tests next",
        next_pulse_at=sched_2,
        pulse_context="Run pytest on cockpit",
    )
    assert "and scheduled pulse ID " in upd_res
    assert f"for {sched_2}." in upd_res

    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT goal_id, task_id, context FROM pulses ORDER BY id ASC").fetchall()
    conn.close()
    assert len(rows) == 2
    assert rows[1] == (goal_id, task_id, "Run pytest on cockpit")


def test_pulse_tool_coupling_snooze_deferral_and_acknowledge_missed(isolated_env):
    agent_id = "agent_pulse_coupling"
    orch = _make_mock_orch(agent_id, is_first_run=False)
    pt = PulseTool(orchestrator=orch)
    tt = TrajectoryTool(orchestrator=orch)

    # Seed goal + two tasks (pending & in_progress)
    g_res = tt.execute("manage_goals", tier="short_term", action="add", description="Automate nightly audit")
    goal_id = g_res.split("ID ")[1].rstrip(".")
    t1_res = tt.execute("manage_tasks", action="add", goal_id=goal_id, description="Pending task")
    t1_id = t1_res.split("ID ")[1].rstrip(".")
    t2_res = tt.execute("manage_tasks", action="add", goal_id=goal_id, description="Active task")
    t2_id = t2_res.split("ID ")[1].rstrip(".")
    tt.execute("manage_tasks", action="update", task_id=t2_id, status="in_progress")

    # 1. Add linked pulse via PulseTool_add_pulse and verify view_agenda tag rendering
    future_1 = (datetime.now() + timedelta(hours=3)).replace(microsecond=0).isoformat()
    add_res = pt.execute(
        "add_pulse",
        title="Run audit check",
        context="Verify audit logs",
        scheduled_time=future_1,
        recurrence="none",
        goal_id=goal_id,
        task_id=t1_id,
    )
    assert "Success: Pulse 'Run audit check' scheduled with ID " in add_res
    p1_id = int(add_res.split("ID ")[1].rstrip("."))

    agenda = pt.execute("view_agenda", days_ahead=7)
    assert f"[goal:{goal_id}]" in agenda
    assert f"[task:{t1_id}]" in agenda
    assert "Unacknowledged Missed Pulses" not in agenda

    # 2. Snooze task-linked pulse -> increments deferral_count on t1_id and resets missed_acknowledged=0
    future_2 = (datetime.now() + timedelta(hours=6)).replace(microsecond=0).isoformat()
    snooze_res = pt.execute("update_pulse", pulse_id=p1_id, action="snooze", new_time=future_2)
    assert "snoozed to" in snooze_res

    tm = TrajectoryManager(agent_id=agent_id)
    tasks_by_id = {t["id"]: t for t in tm.load_data()["tasks"]}
    assert tasks_by_id[t1_id]["deferral_count"] == 1
    assert tasks_by_id[t2_id]["deferral_count"] == 0

    # 3. Goal-only linked pulse snooze -> increments primary active task (in_progress preferred over pending)
    add_res_g = pt.execute(
        "add_pulse",
        title="Goal check",
        context="Advance goal",
        scheduled_time=future_1,
        recurrence="none",
        goal_id=goal_id,
    )
    p2_id = int(add_res_g.split("ID ")[1].rstrip("."))
    pt.execute("update_pulse", pulse_id=p2_id, action="snooze", new_time=future_2)
    tasks_by_id = {t["id"]: t for t in tm.load_data()["tasks"]}
    assert tasks_by_id[t2_id]["deferral_count"] == 1
    assert tasks_by_id[t1_id]["deferral_count"] == 1

    # 4. Missed goal-linked pulse appears in view_agenda, then disappears on acknowledge_missed
    missed_time = (datetime.now() - timedelta(hours=4)).replace(microsecond=0).isoformat()
    conn = pt._get_db()
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at, goal_id, task_id, missed_acknowledged)
        VALUES (?, ?, ?, 'none', 'missed', 1, ?, ?, ?, 0)
        """,
        ("Missed Audit Step", "Check failure", missed_time, missed_time, goal_id, t2_id),
    )
    missed_id = c.lastrowid
    conn.commit()
    conn.close()

    agenda_with_missed = pt.execute("view_agenda", days_ahead=7)
    assert "Unacknowledged Missed Pulses (last 72h):" in agenda_with_missed
    assert "Missed Audit Step" in agenda_with_missed
    assert f"[goal:{goal_id}]" in agenda_with_missed

    ack_res = pt.execute("update_pulse", pulse_id=missed_id, action="acknowledge_missed")
    assert "acknowledged" in ack_res.lower()

    conn = pt._get_db()
    row = conn.execute("SELECT status, missed_acknowledged FROM pulses WHERE id = ?", (missed_id,)).fetchone()
    conn.close()
    assert row == ("missed", 1)

    agenda_after_ack = pt.execute("view_agenda", days_ahead=7)
    assert "Unacknowledged Missed Pulses" not in agenda_after_ack
    assert "Missed Audit Step" not in agenda_after_ack


def test_pulse_engine_legacy_db_migration(isolated_env):
    agent_id = "agent_legacy_pulse_db"
    db_dir = isolated_env / "agents" / agent_id
    db_dir.mkdir(parents=True, exist_ok=True)
    db_path = db_dir / "pulses.db"

    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE pulses (id INTEGER PRIMARY KEY, title TEXT, context TEXT, scheduled_time TEXT, "
        "recurrence TEXT, status TEXT, has_run BOOLEAN, created_at TEXT, pulse_type TEXT)"
    )
    conn.execute("CREATE TABLE pulse_meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute("INSERT INTO pulse_meta (key, value) VALUES ('lifecycle_seeded', '1')")
    conn.commit()
    conn.close()

    orch = _make_mock_orch(agent_id, is_first_run=False)
    with patch.object(PulseEngine, "_schedule_loop", return_value=None):
        pe = PulseEngine(orch)
    pe.stop()

    conn = sqlite3.connect(str(db_path))
    cols = {row[1] for row in conn.execute("PRAGMA table_info(pulses)").fetchall()}
    conn.close()
    assert {"goal_id", "task_id", "missed_acknowledged"}.issubset(cols)


def test_bearings_focus_cockpit_powered_unpowered_missed_and_legacy_db(isolated_env):
    agent_id = "agent_cockpit"
    orch = _make_mock_orch(agent_id, is_first_run=False)
    tt = TrajectoryTool(orchestrator=orch)
    pt = PulseTool(orchestrator=orch)

    # Add two active short-term goals
    g1_id = tt.execute("manage_goals", tier="short_term", action="add", description="Powered Priority Goal").split("ID ")[1].rstrip(".")
    g2_id = tt.execute("manage_goals", tier="short_term", action="add", description="Unpowered Second Goal").split("ID ")[1].rstrip(".")
    tt.execute("manage_tasks", action="add", goal_id=g1_id, description="Task A")
    tt.execute("manage_tasks", action="add", goal_id=g2_id, description="Task B")

    # Case 1: Zero pending pulses at all -> UNPOWERED (no pulse scheduled)
    b0 = tt.execute("get_bearings")
    assert "--- Focus Cockpit ---" in b0
    assert b0.index("--- Focus Cockpit ---") < b0.index("-- Goals & Tasks (Ordered by Priority) --")
    assert "UNPOWERED (no pulse scheduled)" in b0
    assert "=== THE AGENT'S CURRENT BEARING ===" in b0
    assert "=== OPERATIONAL HINTS ===" in b0

    # Case 2: Power g1 with a linked pulse; g2 remains UNPOWERED (no goal-linked pulse)
    next_dt = (datetime.now() + timedelta(hours=3)).replace(second=0, microsecond=0)
    pt.execute(
        "add_pulse",
        title="Work on G1",
        context="Execute",
        scheduled_time=next_dt.isoformat(),
        recurrence="none",
        goal_id=g1_id,
    )
    # Add an unacknowledged recent missed pulse (within 72h) and an old missed pulse (>72h)
    recent_missed = (datetime.now() - timedelta(hours=5)).replace(second=0, microsecond=0)
    old_missed = (datetime.now() - timedelta(hours=96)).replace(second=0, microsecond=0)
    conn = pt._get_db()
    conn.execute(
        "INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at, goal_id, missed_acknowledged) "
        "VALUES (?, ?, ?, 'none', 'missed', 1, ?, ?, 0)",
        ("Recent Missed G2", "Context", recent_missed.isoformat(), recent_missed.isoformat(), g2_id),
    )
    conn.execute(
        "INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at, goal_id, missed_acknowledged) "
        "VALUES (?, ?, ?, 'none', 'missed', 1, ?, ?, 0)",
        ("Ancient Missed G2", "Context", old_missed.isoformat(), old_missed.isoformat(), g2_id),
    )
    conn.commit()
    conn.close()

    b1 = tt.execute("get_bearings")
    assert f"[POWERED: next pulse {next_dt.strftime('%Y-%m-%d %H:%M')}]" in b1
    assert "UNPOWERED (no goal-linked pulse" in b1
    assert "last progress: Today" in b1
    assert "Recent Missed G2" in b1
    assert f"[goal:{g2_id}]" in b1
    assert "Ancient Missed G2" not in b1
    assert "acknowledge_missed" in b1

    # Case 3: Legacy pulses.db without goal_id/task_id/missed_acknowledged columns never crashes get_bearings
    legacy_agent = "agent_legacy_cockpit"
    legacy_dir = isolated_env / "agents" / legacy_agent
    legacy_dir.mkdir(parents=True, exist_ok=True)
    legacy_db = legacy_dir / "pulses.db"
    lconn = sqlite3.connect(str(legacy_db))
    lconn.execute(
        "CREATE TABLE pulses (id INTEGER PRIMARY KEY, title TEXT, context TEXT, scheduled_time TEXT, "
        "recurrence TEXT, status TEXT, has_run BOOLEAN, created_at TEXT)"
    )
    lconn.execute(
        "INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at) "
        "VALUES (?, ?, ?, 'none', 'pending', 0, ?)",
        ("Legacy Routine", "Ctx", next_dt.isoformat(), datetime.now().isoformat()),
    )
    lconn.execute(
        "INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at) "
        "VALUES (?, ?, ?, 'none', 'missed', 1, ?)",
        ("Legacy Missed", "Ctx", recent_missed.isoformat(), recent_missed.isoformat()),
    )
    lconn.commit()
    lconn.close()

    tt_legacy = TrajectoryTool(agent_id=legacy_agent)
    tt_legacy.execute("manage_goals", tier="short_term", action="add", description="Legacy bearings goal")
    b_legacy = tt_legacy.execute("get_bearings")
    assert "--- Focus Cockpit ---" in b_legacy
    assert "UNPOWERED (no goal-linked pulse" in b_legacy
    assert "Legacy Missed" in b_legacy


# ===========================================================================
# Sprint 2 — Felt Drift in Digital Interoception & Turn 0 [Active Spine]
# ===========================================================================


def test_collect_pulse_momentum_snapshot_modern_legacy_and_missing(isolated_env):
    from core.interoception import collect_pulse_momentum_snapshot

    ref_now = datetime(2026, 12, 26, 12, 0, 0)

    # 1. Missing DB -> fail-soft empty snapshot
    missing = collect_pulse_momentum_snapshot(str(isolated_env / "nope" / "pulses.db"), now_dt=ref_now)
    assert missing == {
        "has_db": False,
        "pending_goal_ids": [],
        "total_pending_pulses": 0,
        "next_pulse_by_goal": {},
        "missed_goal_pulses": 0,
        "missed_pulse_titles": [],
    }
    assert collect_pulse_momentum_snapshot(None, now_dt=ref_now)["has_db"] is False

    # 2. Modern DB with goal_id, task_id, missed_acknowledged
    modern_db = isolated_env / "modern_pulses.db"
    conn = sqlite3.connect(str(modern_db))
    conn.execute(
        """
        CREATE TABLE pulses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            context TEXT,
            scheduled_time TEXT,
            recurrence TEXT,
            status TEXT,
            has_run BOOLEAN DEFAULT 0,
            created_at TEXT,
            goal_id TEXT DEFAULT '',
            task_id TEXT DEFAULT '',
            missed_acknowledged BOOLEAN DEFAULT 0
        )
        """
    )
    t_soon = (ref_now + timedelta(hours=2)).isoformat()
    t_later = (ref_now + timedelta(hours=6)).isoformat()
    t_past_once = (ref_now - timedelta(hours=2)).isoformat()
    t_past_daily = (ref_now - timedelta(days=2, hours=1)).isoformat()
    # Pending pulses
    conn.execute(
        "INSERT INTO pulses (title, scheduled_time, recurrence, status, goal_id) VALUES (?, ?, 'none', 'pending', ?)",
        ("G2 Later", t_later, "goal_b"),
    )
    conn.execute(
        "INSERT INTO pulses (title, scheduled_time, recurrence, status, goal_id) VALUES (?, ?, 'none', 'pending', ?)",
        ("G2 Soonest", t_soon, "goal_b"),
    )
    conn.execute(
        "INSERT INTO pulses (title, scheduled_time, recurrence, status, goal_id) VALUES (?, ?, 'daily', 'pending', ?)",
        ("Daily G1", t_past_daily, "goal_a"),
    )
    conn.execute(
        "INSERT INTO pulses (title, scheduled_time, recurrence, status, goal_id) VALUES (?, ?, 'none', 'pending', ?)",
        ("Expired Once-Off", t_past_once, "goal_expired"),
    )
    conn.execute(
        "INSERT INTO pulses (title, scheduled_time, recurrence, status, goal_id) VALUES (?, ?, 'none', 'pending', '')",
        ("Unlinked Routine", t_later),
    )
    # Missed pulses: 4 recent unacknowledged (should cap titles at 3, newest first), 1 acknowledged, 1 old (>72h)
    for idx, hrs_ago in enumerate((1, 5, 10, 20), start=1):
        conn.execute(
            "INSERT INTO pulses (title, scheduled_time, recurrence, status, goal_id, missed_acknowledged) "
            "VALUES (?, ?, 'none', 'missed', ?, 0)",
            (f"Missed #{idx}", (ref_now - timedelta(hours=hrs_ago)).isoformat(), "goal_c"),
        )
    conn.execute(
        "INSERT INTO pulses (title, scheduled_time, recurrence, status, goal_id, missed_acknowledged) "
        "VALUES (?, ?, 'none', 'missed', ?, 1)",
        ("Acked Missed", (ref_now - timedelta(hours=2)).isoformat(), "goal_c"),
    )
    conn.execute(
        "INSERT INTO pulses (title, scheduled_time, recurrence, status, goal_id, missed_acknowledged) "
        "VALUES (?, ?, 'none', 'missed', ?, 0)",
        ("Ancient Missed", (ref_now - timedelta(hours=90)).isoformat(), "goal_c"),
    )
    conn.commit()
    conn.close()

    snap = collect_pulse_momentum_snapshot(str(modern_db), now_dt=ref_now, missed_window_hours=72.0)
    assert snap["has_db"] is True
    assert snap["pending_goal_ids"] == ["goal_a", "goal_b"]
    assert snap["total_pending_pulses"] == 4  # 2 for goal_b + 1 daily goal_a + 1 unlinked (expired excluded)
    assert snap["next_pulse_by_goal"]["goal_b"] == t_soon
    assert datetime.fromisoformat(snap["next_pulse_by_goal"]["goal_a"]) > ref_now
    assert snap["missed_goal_pulses"] == 4
    assert snap["missed_pulse_titles"] == ["Missed #1", "Missed #2", "Missed #3"]

    # 3. Legacy DB missing goal_id / task_id / missed_acknowledged
    legacy_db = isolated_env / "legacy_pulses.db"
    lconn = sqlite3.connect(str(legacy_db))
    lconn.execute(
        "CREATE TABLE pulses (id INTEGER PRIMARY KEY, title TEXT, scheduled_time TEXT, recurrence TEXT, status TEXT)"
    )
    lconn.execute(
        "INSERT INTO pulses (title, scheduled_time, recurrence, status) VALUES (?, ?, 'none', 'pending')",
        ("Legacy Future", t_soon),
    )
    lconn.execute(
        "INSERT INTO pulses (title, scheduled_time, recurrence, status) VALUES (?, ?, 'none', 'missed')",
        ("Legacy Missed Recent", (ref_now - timedelta(hours=3)).isoformat()),
    )
    lconn.execute(
        "INSERT INTO pulses (title, scheduled_time, recurrence, status) VALUES (?, ?, 'none', 'missed')",
        ("Legacy Missed Old", (ref_now - timedelta(hours=80)).isoformat()),
    )
    lconn.commit()
    lconn.close()

    lsnap = collect_pulse_momentum_snapshot(str(legacy_db), now_dt=ref_now)
    assert lsnap["has_db"] is True
    assert lsnap["pending_goal_ids"] == []
    assert lsnap["total_pending_pulses"] == 1
    assert lsnap["next_pulse_by_goal"] == {}
    assert lsnap["missed_goal_pulses"] == 1
    assert lsnap["missed_pulse_titles"] == ["Legacy Missed Recent"]


def test_stagnation_dimension_waiting_parked_hygiene_and_felt_drift():
    from datetime import timezone as _tz
    from core.interoception import (
        compute_stagnation_dimension,
        format_bearings_interoception_block,
        render_anomaly_wake_summary,
    )

    ref_now = datetime(2026, 12, 26, 12, 0, 0, tzinfo=_tz.utc)
    old_ts = (ref_now - timedelta(days=5)).isoformat()
    fresh_ts = (ref_now - timedelta(hours=4)).isoformat()

    # 1. Waiting / parked / completed goals (even with no tasks, old timestamp, deferred child tasks, and empty pulses)
    # MUST produce ZERO stagnation pressure!
    parked_traj = {
        "aspirations": {
            "short_term": [
                {"id": "g_wait", "description": "Waiting on user", "status": "waiting", "last_progress_at": old_ts},
                {"id": "g_park", "description": "Parked experiment", "status": "parked", "last_progress_at": old_ts},
                {"id": "g_done", "description": "Shipped", "status": "completed", "last_progress_at": old_ts},
            ],
            "medium_term": [],
            "long_term": [],
        },
        "tasks": [
            {"id": "t_wait", "aspiration_id": "g_wait", "description": "Blocked task", "status": "pending", "deferral_count": 4},
            {"id": "t_park", "aspiration_id": "g_park", "description": "Parked task", "status": "pending", "deferral_count": 3},
        ],
    }
    empty_pm = {
        "has_db": True,
        "pending_goal_ids": [],
        "total_pending_pulses": 0,
        "next_pulse_by_goal": {},
        "missed_goal_pulses": 0,
        "missed_pulse_titles": [],
    }
    dim_zero = compute_stagnation_dimension(
        trajectory_data=parked_traj,
        pulse_momentum=empty_pm,
        now_utc=ref_now,
    )
    assert dim_zero["score"] == 0.0
    assert dim_zero["band"] == "nominal"
    assert dim_zero["deferred_tasks"] == 0
    assert dim_zero["orphaned_goals"] == 0
    assert dim_zero["unpowered_goals"] == 0
    assert dim_zero["stalled_goals"] == 0
    assert dim_zero["missed_goal_pulses"] == 0
    assert dim_zero["culprits"] == []

    # 2. Backward compatibility: calling without pulse_momentum leaves unpowered/missed at 0
    # and active goals without timestamps do NOT trigger stalled_goals
    legacy_traj = {
        "aspirations": {
            "short_term": [
                {"id": "g_notime", "description": "Legacy active goal", "status": "active"},
            ],
            "medium_term": [],
            "long_term": [],
        },
        "tasks": [
            {"id": "t_ok", "aspiration_id": "g_notime", "description": "Active task", "status": "pending"},
        ],
    }
    dim_legacy = compute_stagnation_dimension(trajectory_data=legacy_traj, now_utc=ref_now)
    assert dim_legacy["score"] == 0.0
    assert dim_legacy["unpowered_goals"] == 0
    assert dim_legacy["stalled_goals"] == 0
    assert dim_legacy["missed_goal_pulses"] == 0

    # 3. Active unpowered + stalled + missed pulses -> bounded non-zero score, culprits, wake & bearings tokens
    drift_traj = {
        "aspirations": {
            "short_term": [
                {
                    "id": "g_stalled",
                    "description": "Stalled & unpowered goal",
                    "status": "active",
                    "last_progress_at": old_ts,  # 5d > default 3d
                },
                {
                    "id": "g_custom_stall",
                    "description": "Custom 1d stall goal",
                    "status": "active",
                    "updated_at": (ref_now - timedelta(days=2)).isoformat(),  # fallback to updated_at, 2d > 1d
                    "stall_days": 1.0,
                },
                {
                    "id": "g_powered_fresh",
                    "description": "Healthy powered goal",
                    "status": "active",
                    "last_progress_at": fresh_ts,
                },
            ],
            "medium_term": [
                {
                    "id": "g_med",
                    "description": "Medium term goal (not counted for unpowered/stalled)",
                    "status": "active",
                    "last_progress_at": old_ts,
                }
            ],
            "long_term": [],
        },
        "tasks": [
            {"id": "t1", "aspiration_id": "g_stalled", "description": "T1", "status": "pending"},
            {"id": "t2", "aspiration_id": "g_custom_stall", "description": "T2", "status": "pending"},
            {"id": "t3", "aspiration_id": "g_powered_fresh", "description": "T3", "status": "pending"},
            {"id": "t4", "aspiration_id": "g_med", "description": "T4", "status": "pending"},
        ],
    }
    pm = {
        "has_db": True,
        "pending_goal_ids": ["g_powered_fresh"],
        "total_pending_pulses": 1,
        "next_pulse_by_goal": {"g_powered_fresh": (ref_now + timedelta(hours=2)).isoformat()},
        "missed_goal_pulses": 2,
        "missed_pulse_titles": ["Missed Work Block", "Missed Review"],
    }
    dim_drift = compute_stagnation_dimension(
        trajectory_data=drift_traj,
        pulse_momentum=pm,
        now_utc=ref_now,
        stall_days_default=3.0,
    )
    assert dim_drift["orphaned_goals"] == 0
    assert dim_drift["unpowered_goals"] == 2
    assert dim_drift["stalled_goals"] == 2
    assert dim_drift["missed_goal_pulses"] == 2
    # 0.10*2 + 0.12*2 + 0.14*2 = 0.20 + 0.24 + 0.28 = 0.72
    assert dim_drift["score"] == pytest.approx(0.72, abs=1e-4)
    assert dim_drift["band"] == "high"
    assert "unpowered_goal:g_stalled" in dim_drift["culprits"]
    assert "stalled_goal:g_stalled (5d)" in dim_drift["culprits"]
    assert "stalled_goal:g_custom_stall (2d)" in dim_drift["culprits"]
    assert "missed_pulses:2" in dim_drift["culprits"]

    # Wake summary surfaces missed pulses, stalled, and unpowered cleanly within max_chars
    signals = {
        "enabled": True,
        "dimensions": {
            "token_fatigue": {"score": 0.0, "band": "low"},
            "epistemic_tension": {"score": 0.0, "band": "nominal", "tension_count": 0},
            "decay_delta": {"score": 0.0, "band": "none", "observed_at_wake": True},
            "stagnation_pressure": dim_drift,
            "instrument_health": {"status": "nominal", "score": 0.0},
            "household_budget": {"posture": "unbounded", "score": 0.0},
        },
        "relational_cadence": {"hours_since_relational": 1.0, "solitary_pulse_streak": 0},
    }
    wake = render_anomaly_wake_summary(signals, compact=False, max_chars=320)
    assert wake.startswith("[Interoception:")
    assert len(wake) <= 320
    assert "2 missed pulses" in wake
    assert "2 stalled" in wake
    assert "2 unpowered" in wake

    bearings_blk = format_bearings_interoception_block(signals)
    assert "unpowered=2" in bearings_blk
    assert "stalled=2" in bearings_blk
    assert "missed_pulses=2" in bearings_blk
    assert "stalled_goal:g_stalled (5d)" in bearings_blk


def test_pulse_momentum_wired_into_organ_runtime_and_standalone_bearings(isolated_env):
    from core.cognitive_organ import OrganContext, create_organ_runtime
    from core.runtime_governance import EngramTier
    from engrams.organs.digital_interoception.engram.organ import DigitalInteroceptionOrgan

    agent_id = "agent_wired_momentum"
    tt = TrajectoryTool(agent_id=agent_id)
    pt = PulseTool(orchestrator=_make_mock_orch(agent_id))

    g_id = tt.execute(
        "manage_goals", tier="short_term", action="add", description="Wired goal"
    ).split("ID ")[1].rstrip(".")
    tt.execute("manage_tasks", action="add", goal_id=g_id, description="Wired task")

    # Backdate last_progress_at by 5 days and add an unacknowledged missed pulse
    tm = TrajectoryManager(agent_id=agent_id)
    data = tm.load_data()
    data["aspirations"]["short_term"][0]["last_progress_at"] = (datetime.now() - timedelta(days=5)).isoformat()
    tm.save_data(data)

    missed_ts = (datetime.now() - timedelta(hours=2)).isoformat()
    conn = pt._get_db()
    conn.execute(
        "INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at, goal_id, missed_acknowledged) "
        "VALUES (?, ?, ?, 'none', 'missed', 1, ?, ?, 0)",
        ("Wired Missed Pulse", "Ctx", missed_ts, missed_ts, g_id),
    )
    conn.commit()
    conn.close()

    # 1. DigitalInteroceptionOrgan via OrganRuntime.get_pulse_momentum_snapshot
    rt = create_organ_runtime(
        agent_id=agent_id,
        engram_id="digital_interoception",
        tier=EngramTier.SYSTEM,
        granted_capabilities=("memory_read", "interoception"),
    )
    organ = DigitalInteroceptionOrgan()
    organ.on_mount(rt)
    sig = organ.sample_signals(OrganContext(agent_id=agent_id, turn_kind="wake_up", fatigue_ratio=0.0, low_token_mode=False))
    sp = sig["dimensions"]["stagnation_pressure"]
    assert sp["unpowered_goals"] == 1
    assert sp["stalled_goals"] == 1
    assert sp["missed_goal_pulses"] == 1
    assert sp["score"] > 0.0

    # 2. AmityOrchestrator.collect_interoception_state direct fallback (organ_host=None)
    from core.orchestrator import AmityOrchestrator
    orch_fb = AmityOrchestrator.__new__(AmityOrchestrator)
    orch_fb.agent_id = agent_id
    orch_fb.settings_manager = None
    orch_fb.organ_host = None
    orch_fb.mempalace_manager = None
    orch_fb.session_fatigue_tokens = 0
    orch_fb.duplicate_command_count = 0
    orch_fb.get_burn_velocity = lambda: 0.0
    orch_fb.get_instrument_health_snapshot = lambda: {}
    orch_fb.get_household_budget_status = lambda: {"posture": "unbounded", "score": 0.0}
    orch_fb.get_relational_cadence = lambda: {"hours_since_relational": None, "solitary_pulse_streak": 0, "last_relational_turn_utc": None}
    orch_fb.get_sleep_cycle_snapshot = lambda force_empty_session=False: {}
    fb_sig = orch_fb.collect_interoception_state(turn_kind="user")
    fb_sp = fb_sig["dimensions"]["stagnation_pressure"]
    assert fb_sp["unpowered_goals"] == 1
    assert fb_sp["stalled_goals"] == 1
    assert fb_sp["missed_goal_pulses"] == 1

    # 3. Standalone TrajectoryTool get_bearings fallback surfaces momentum counters in Digital Interoception block
    bearings = tt.execute("get_bearings")
    assert "--- Digital Interoception ---" in bearings
    assert "unpowered=1" in bearings
    assert "stalled=1" in bearings
    assert "missed_pulses=1" in bearings


def test_active_spine_excludes_waiting_parked_renders_momentum_and_enforces_cap(isolated_env):
    from core.mempalace_manager import ACTIVE_SPINE_MAX_CHARS, MemPalaceManager

    agent_id = "agent_spine_momentum"
    base = isolated_env / "agents" / agent_id
    base.mkdir(parents=True, exist_ok=True)

    now = datetime.now().replace(second=0, microsecond=0)
    next_today = now + timedelta(minutes=45)
    # Keep next_today on today's date even near midnight
    if next_today.date() != now.date():
        next_today = now + timedelta(minutes=1)

    traj = {
        "aspirations": {
            "short_term": [
                {
                    "id": "g_wait",
                    "description": "Waiting goal must be hidden",
                    "status": "waiting",
                    "sphere_level": 2,
                    "why": "Waiting on external review",
                },
                {
                    "id": "g_park",
                    "description": "Parked goal must be hidden",
                    "status": "parked",
                    "sphere_level": 2,
                    "why": "Deferred to next quarter",
                },
                {
                    "id": "g_pow",
                    "description": "Powered active goal",
                    "status": "active",
                    "sphere_level": 2,
                    "last_progress_at": now.isoformat(),
                    "why": "Deliver Sprint 2 cleanly",
                },
                {
                    "id": "g_unpow",
                    "description": "Unpowered stalled goal",
                    "status": "active",
                    "sphere_level": 3,
                    "last_progress_at": (now - timedelta(days=2, hours=3)).isoformat(),
                    "why": "Keep momentum visible",
                },
            ],
            "medium_term": [],
            "long_term": [],
        },
        "tasks": [],
    }
    (base / "trajectory.json").write_text(json.dumps(traj), encoding="utf-8")

    db_path = base / "pulses.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE pulses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            scheduled_time TEXT,
            recurrence TEXT,
            status TEXT,
            goal_id TEXT DEFAULT '',
            missed_acknowledged BOOLEAN DEFAULT 0
        )
        """
    )
    conn.execute(
        "INSERT INTO pulses (title, scheduled_time, recurrence, status, goal_id) VALUES (?, ?, 'none', 'pending', ?)",
        ("Power G_POW", next_today.isoformat(), "g_pow"),
    )
    conn.execute(
        "INSERT INTO pulses (title, scheduled_time, recurrence, status, goal_id, missed_acknowledged) VALUES (?, ?, 'none', 'missed', ?, 0)",
        ("Missed Sprint Check-in", (now - timedelta(hours=3)).isoformat(), "g_unpow"),
    )
    conn.execute(
        "INSERT INTO pulses (title, scheduled_time, recurrence, status, goal_id, missed_acknowledged) VALUES (?, ?, 'none', 'missed', ?, 0)",
        ("Older Missed Pulse", (now - timedelta(hours=6)).isoformat(), "g_unpow"),
    )
    conn.commit()
    conn.close()

    mp = MemPalaceManager(agent_id=agent_id)
    spine = mp.get_active_spine()

    assert spine.startswith("[Active Spine]\n")
    assert "g_wait" not in spine
    assert "g_park" not in spine
    assert "Waiting goal" not in spine
    assert "Parked goal" not in spine
    assert f"[today | next {next_today.strftime('%H:%M')}] — why: Deliver Sprint 2 cleanly" in spine
    assert "[2d idle | UNPOWERED] — why: Keep momentum visible" in spine
    assert "- Missed pulses (2): Missed Sprint Check-in" in spine
    assert len(spine) <= ACTIVE_SPINE_MAX_CHARS

    # Stress cap enforcement with huge strings
    traj_huge = {
        "aspirations": {
            "short_term": [
                {
                    "id": f"goal_long_{i}",
                    "description": "X" * 300,
                    "status": "active",
                    "sphere_level": 2,
                    "last_progress_at": (now - timedelta(days=4)).isoformat(),
                    "why": "Y" * 300,
                }
                for i in range(3)
            ]
        }
    }
    (base / "trajectory.json").write_text(json.dumps(traj_huge), encoding="utf-8")
    spine_huge = mp.get_active_spine()
    assert len(spine_huge) <= ACTIVE_SPINE_MAX_CHARS
    assert "UNPOWERED" in spine_huge


# ===========================================================================
# Sprint 3 — Goal-Focused Baton-Pass, Sleep Handoff & Safeguarded Drift Ignition
# ===========================================================================


def _make_sprint3_engine(isolated_env, agent_id: str, settings_overrides=None):
    orch = _make_mock_orch(agent_id, is_first_run=False)
    orch._is_sleep_cycle = False
    orch.is_busy = False
    orch.is_paused = False
    orch.get_fatigue.return_value = 0.1
    orch.get_household_budget_status.return_value = {"posture": "unbounded", "score": 0.0}
    orch.compute_sleep_pressure.return_value = {"in_quiet_hours": False, "fatigue": 0.1}
    orch.is_in_quiet_hours.return_value = False
    orch.can_auto_sleep_now.return_value = False
    orch.cerebrum.tools = {"WhatsApp": MagicMock(), "Moltbook": MagicMock(), "Chatroom": MagicMock()}

    settings_data = {
        "core.first-run": False,
        "core.auto-pulse.seeded": True,
        "core.paused": False,
        "core.somatic.quiet-hours-enabled": True,
        "core.somatic.quiet-hours-start": "22:00",
        "core.somatic.quiet-hours-end": "06:00",
        "core.trajectory.stall_days": 3.0,
        "core.trajectory.auto_ignition": True,
        "core.trajectory.ignition_idle_hours": 6.0,
        "core.trajectory.ignition_cooldown_hours": 24.0,
        "core.trajectory.ignition_max_zero_progress_strikes": 2,
    }
    if settings_overrides:
        settings_data.update(settings_overrides)
    orch.settings_manager.get.side_effect = lambda k, default=None: settings_data.get(k, default)
    orch.settings_manager.set.side_effect = lambda k, v: settings_data.__setitem__(k, v)

    with patch.object(PulseEngine, "_schedule_loop", return_value=None):
        pe = PulseEngine(orch)
    pe.trigger_pulse = MagicMock()
    return pe, orch, settings_data


def test_sprint3_goal_linked_fire_pulse_anchor_and_baton_pass(isolated_env):
    agent_id = "agent_s3_baton"
    pe, orch, _ = _make_sprint3_engine(isolated_env, agent_id)
    tt = TrajectoryTool(orchestrator=orch)

    g_id = tt.execute(
        "manage_goals",
        tier="short_term",
        action="add",
        description="Ship Sprint 3 baton-pass",
        why="Keep momentum focused without busywork",
        sphere_level=2,
    ).split("ID ")[1].rstrip(".")
    t_id = tt.execute(
        "manage_tasks",
        action="add",
        goal_id=g_id,
        description="Wire goal-linked fire_pulse anchor",
    ).split("ID ")[1].rstrip(".")

    # 1. Goal/task-linked fire_pulse emits [Linked Trajectory Anchor] + baton-pass close,
    #    and does NOT inject generic social/chatroom sweeps.
    pe.fire_pulse("Execute Baton Pass", "Complete the anchor formatting.", pulse_type="scheduled_task", goal_id=g_id, task_id=t_id)
    assert pe.trigger_pulse.emit.called
    prompt = pe.trigger_pulse.emit.call_args[0][0]
    purpose = pe.trigger_pulse.emit.call_args[1]["purpose"]
    assert purpose == "Scheduled task"
    assert "[Linked Trajectory Anchor]" in prompt
    assert f"Goal ({g_id}) [S2]: Ship Sprint 3 baton-pass" in prompt
    assert "Why: Keep momentum focused without busywork" in prompt
    assert f"Task ({t_id}): Wire goal-linked fire_pulse anchor" in prompt
    assert "Baton-Pass Close" in prompt
    assert "Trajectory_manage_tasks" in prompt
    assert "next_pulse_at" in prompt
    assert "PulseTool_add_pulse" in prompt
    assert "wake_condition" in prompt
    assert "Chatroom_unread" not in prompt
    assert "Check active social tools" not in prompt
    assert "Moltbook" not in prompt

    # 2. General scheduled_routine retains social + bearings AND adds crisp baton-pass check
    pe.trigger_pulse.emit.reset_mock()
    pe.fire_pulse("Morning Kickoff", "Plan the day.", pulse_type="scheduled_routine")
    routine_prompt = pe.trigger_pulse.emit.call_args[0][0]
    assert "Trajectory_get_bearings" in routine_prompt
    assert "Chatroom_unread" in routine_prompt
    assert "WhatsApp, Moltbook" in routine_prompt
    assert "waiting" in routine_prompt and "parked" in routine_prompt

    # 3. Sleep cycle behavior stays untouched
    pe.trigger_pulse.emit.reset_mock()
    pe.fire_pulse("Sleep Cycle (Memory Consolidation)", "Consolidate.", pulse_type="sleep_cycle")
    sleep_prompt = pe.trigger_pulse.emit.call_args[0][0]
    assert sleep_prompt.startswith("[CHANNEL: SYSTEM_CONTEMPLATION]")
    assert "You MUST NOT speak aloud" in sleep_prompt
    pe.stop()


def test_sprint3_missed_goal_linked_pulse_increments_deferral_and_due_pulse_passes_links(isolated_env):
    agent_id = "agent_s3_missed_deferral"
    pe, orch, _ = _make_sprint3_engine(isolated_env, agent_id)
    tt = TrajectoryTool(orchestrator=orch)
    tm = TrajectoryManager(agent_id=agent_id)

    g_id = tt.execute("manage_goals", tier="short_term", action="add", description="Missed deferral goal").split("ID ")[1].rstrip(".")
    t1_id = tt.execute("manage_tasks", action="add", goal_id=g_id, description="Direct task link").split("ID ")[1].rstrip(".")
    t2_id = tt.execute("manage_tasks", action="add", goal_id=g_id, description="Primary active task").split("ID ")[1].rstrip(".")
    tt.execute("manage_tasks", action="update", task_id=t2_id, status="in_progress")

    # Seed two stale (>15m) once-off linked pulses: one linked by task_id, one by goal_id only
    old_sched = (datetime.now() - timedelta(minutes=30)).isoformat()
    conn = pe.get_db_connection()
    conn.execute(
        "INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at, pulse_type, goal_id, task_id) "
        "VALUES (?, ?, ?, 'none', 'pending', 0, ?, 'scheduled_task', ?, ?)",
        ("Stale Task Pulse", "Ctx", old_sched, old_sched, g_id, t1_id),
    )
    conn.execute(
        "INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at, pulse_type, goal_id, task_id) "
        "VALUES (?, ?, ?, 'none', 'pending', 0, ?, 'scheduled_task', ?, '')",
        ("Stale Goal Pulse", "Ctx", old_sched, old_sched, g_id),
    )
    conn.commit()
    conn.close()

    # Keep user recently active so drift ignition won't fire after stale pulses are skipped
    pe.last_interaction_time = datetime.now().timestamp()
    pe.check_pulses()

    tasks_by_id = {t["id"]: t for t in tm.load_data()["tasks"]}
    assert tasks_by_id[t1_id]["deferral_count"] == 1
    assert tasks_by_id[t2_id]["deferral_count"] == 1
    assert not pe.trigger_pulse.emit.called

    # Now seed a due once-off linked pulse (within 15m) and confirm goal_id/task_id pass into fire_pulse
    due_sched = (datetime.now() - timedelta(minutes=2)).isoformat()
    conn = pe.get_db_connection()
    conn.execute(
        "INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at, pulse_type, goal_id, task_id) "
        "VALUES (?, ?, ?, 'none', 'pending', 0, ?, 'scheduled_task', ?, ?)",
        ("Due Linked Pulse", "Work now", due_sched, due_sched, g_id, t1_id),
    )
    conn.commit()
    conn.close()

    # Even if idle long enough for ignition, firing a regular pulse suppresses ignition in that tick
    pe.last_interaction_time = (datetime.now() - timedelta(hours=10)).timestamp()
    pe.check_pulses()
    assert pe.trigger_pulse.emit.call_count == 1
    emitted = pe.trigger_pulse.emit.call_args[0][0]
    assert "[Linked Trajectory Anchor]" in emitted
    assert t1_id in emitted
    pe.stop()


def test_sprint3_drift_ignition_all_six_guards_and_circuit_breaker_recovery(isolated_env):
    agent_id = "agent_s3_ignition"
    pe, orch, settings_data = _make_sprint3_engine(isolated_env, agent_id)
    tt = TrajectoryTool(orchestrator=orch)
    tm = TrajectoryManager(agent_id=agent_id)

    base_dt = datetime(2026, 12, 26, 14, 0, 0)  # 14:00 (outside quiet hours 22:00-06:00)
    base_ts = base_dt.timestamp()
    pe.last_interaction_time = base_ts - (7 * 3600)  # 7h idle >= 6h

    # (f) Only waiting/parked short-term goals -> BLOCKED
    w_id = tt.execute(
        "manage_goals", tier="short_term", action="add", description="Waiting goal", status="waiting", wake_condition="Wait for review"
    ).split("ID ")[1].rstrip(".")
    p_id = tt.execute(
        "manage_goals", tier="short_term", action="add", description="Parked goal", status="parked", wake_condition="Next quarter"
    ).split("ID ")[1].rstrip(".")
    assert pe._check_trajectory_drift_ignition(now_ts=base_ts, now_dt=base_dt) is False
    assert not pe.trigger_pulse.emit.called

    # Add an active short-term goal so Guard 2 can pass
    g_id = tt.execute(
        "manage_goals", tier="short_term", action="add", description="Deliver v0.4.2 autonomy", why="Real momentum"
    ).split("ID ")[1].rstrip(".")
    assert w_id and p_id and g_id

    # (a) auto_ignition=False -> BLOCKED
    settings_data["core.trajectory.auto_ignition"] = False
    assert pe._check_trajectory_drift_ignition(now_ts=base_ts, now_dt=base_dt) is False
    settings_data["core.trajectory.auto_ignition"] = True

    # Paused / sleeping / busy -> BLOCKED
    orch.is_paused = True
    assert pe._check_trajectory_drift_ignition(now_ts=base_ts, now_dt=base_dt) is False
    orch.is_paused = False
    orch._is_sleep_cycle = True
    assert pe._check_trajectory_drift_ignition(now_ts=base_ts, now_dt=base_dt) is False
    orch._is_sleep_cycle = False
    orch.is_busy = True
    assert pe._check_trajectory_drift_ignition(now_ts=base_ts, now_dt=base_dt) is False
    orch.is_busy = False

    # (b) Quiet hours (via compute_sleep_pressure AND via settings fallback) -> BLOCKED
    orch.compute_sleep_pressure.return_value = {"in_quiet_hours": True, "fatigue": 0.1}
    assert pe._check_trajectory_drift_ignition(now_ts=base_ts, now_dt=base_dt) is False
    orch.compute_sleep_pressure.return_value = None
    orch.is_in_quiet_hours.return_value = None
    quiet_dt = datetime(2026, 12, 26, 23, 30, 0)
    assert pe._check_trajectory_drift_ignition(now_ts=quiet_dt.timestamp(), now_dt=quiet_dt) is False
    orch.compute_sleep_pressure.return_value = {"in_quiet_hours": False, "fatigue": 0.1}
    orch.is_in_quiet_hours.return_value = False

    # (c) fatigue >= 0.50 -> BLOCKED
    orch.get_fatigue.return_value = 0.50
    assert pe._check_trajectory_drift_ignition(now_ts=base_ts, now_dt=base_dt) is False
    orch.get_fatigue.return_value = 0.10

    # (d) Household budget conserve / cap_reached -> BLOCKED
    for blocked_posture in ("conserve", "cap_reached"):
        orch.get_household_budget_status.return_value = {"posture": blocked_posture, "score": 0.9}
        assert pe._check_trajectory_drift_ignition(now_ts=base_ts, now_dt=base_dt) is False
    orch.get_household_budget_status.return_value = {"posture": "unbounded", "score": 0.0}

    # Idle < 6h -> BLOCKED
    pe.last_interaction_time = base_ts - (3 * 3600)
    assert pe._check_trajectory_drift_ignition(now_ts=base_ts, now_dt=base_dt) is False
    pe.last_interaction_time = base_ts - (7 * 3600)

    # (e) Existing upcoming pending pulse within 12h -> BLOCKED
    conn = pe.get_db_connection()
    conn.execute(
        "INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at) "
        "VALUES (?, ?, ?, 'none', 'pending', 0, ?)",
        ("Upcoming Pulse", "Ctx", (base_dt + timedelta(hours=6)).isoformat(), base_dt.isoformat()),
    )
    conn.commit()
    conn.close()
    assert pe._check_trajectory_drift_ignition(now_ts=base_ts, now_dt=base_dt) is False

    # Remove the 6h pulse and insert a goal-linked pulse >12h away -> STILL BLOCKED (goal already powered)
    conn = pe.get_db_connection()
    conn.execute("DELETE FROM pulses")
    conn.execute(
        "INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at, goal_id) "
        "VALUES (?, ?, ?, 'none', 'pending', 0, ?, ?)",
        ("Later Linked Pulse", "Ctx", (base_dt + timedelta(hours=20)).isoformat(), base_dt.isoformat(), g_id),
    )
    conn.commit()
    conn.close()
    assert pe._check_trajectory_drift_ignition(now_ts=base_ts, now_dt=base_dt) is False

    # Clear pulses -> ALL 6 GUARDS PASS -> Fires Ignition #1!
    conn = pe.get_db_connection()
    conn.execute("DELETE FROM pulses")
    conn.commit()
    conn.close()

    assert pe._check_trajectory_drift_ignition(now_ts=base_ts, now_dt=base_dt) is True
    assert pe.trigger_pulse.emit.call_count == 1
    ign_prompt = pe.trigger_pulse.emit.call_args[0][0]
    assert "[AGENT_PULSE] Event: Trajectory Momentum Check" in ign_prompt
    assert "Trajectory_get_bearings" in ign_prompt
    assert "PulseTool_add_pulse" in ign_prompt
    assert "wake_condition" in ign_prompt

    # (g) 24h cooldown blocks before 24h elapses
    dt_plus_12h = base_dt + timedelta(hours=12)
    assert pe._check_trajectory_drift_ignition(now_ts=dt_plus_12h.timestamp(), now_dt=dt_plus_12h) is False
    assert pe.trigger_pulse.emit.call_count == 1

    # (h) 2-strike zero-progress circuit breaker:
    # After 25h with ZERO progress: strike increments 0 -> 1 (< 2) -> Fires Ignition #2!
    dt_day2 = base_dt + timedelta(hours=25)
    assert pe._check_trajectory_drift_ignition(now_ts=dt_day2.timestamp(), now_dt=dt_day2) is True
    assert pe.trigger_pulse.emit.call_count == 2
    assert pe._get_pulse_meta("ignition_zero_progress_strikes") == "1"

    # After another 25h with STILL ZERO progress: strike increments 1 -> 2 (>= 2) -> BLOCKED!
    dt_day3 = dt_day2 + timedelta(hours=25)
    assert pe._check_trajectory_drift_ignition(now_ts=dt_day3.timestamp(), now_dt=dt_day3) is False
    assert pe.trigger_pulse.emit.call_count == 2
    assert pe._get_pulse_meta("ignition_zero_progress_strikes") == "2"

    # Recovery path 1: user_interacted() resets strikes to 0 -> resumes cleanly once idle again!
    pe.user_interacted()
    assert pe._get_pulse_meta("ignition_zero_progress_strikes") == "0"
    dt_after_user = dt_day3 + timedelta(hours=7)
    pe.last_interaction_time = dt_day3.timestamp()
    assert pe._check_trajectory_drift_ignition(now_ts=dt_after_user.timestamp(), now_dt=dt_after_user) is True
    assert pe.trigger_pulse.emit.call_count == 3

    # Drive breaker back to 2 strikes (day+25h fires with strike 1, day+50h blocks at strike 2)
    dt_b1 = dt_after_user + timedelta(hours=25)
    assert pe._check_trajectory_drift_ignition(now_ts=dt_b1.timestamp(), now_dt=dt_b1) is True
    assert pe.trigger_pulse.emit.call_count == 4
    dt_b2 = dt_b1 + timedelta(hours=25)
    assert pe._check_trajectory_drift_ignition(now_ts=dt_b2.timestamp(), now_dt=dt_b2) is False
    assert pe._get_pulse_meta("ignition_zero_progress_strikes") == "2"

    # Recovery path 2: real goal progress changes fingerprint -> resets strikes to 0 and fires!
    assert tm.touch_goal_progress(g_id, note="Made real forward progress") is True
    dt_after_progress = dt_b2 + timedelta(minutes=5)
    assert pe._check_trajectory_drift_ignition(now_ts=dt_after_progress.timestamp(), now_dt=dt_after_progress) is True
    assert pe.trigger_pulse.emit.call_count == 5
    assert pe._get_pulse_meta("ignition_zero_progress_strikes") == "0"
    pe.stop()


def test_sprint3_sleep_beats_defaults_and_manual_guidance():
    from types import SimpleNamespace
    from engrams.sleep_beats.beat_1_factual.engram.organ import FactualConsolidationBeat
    from engrams.sleep_beats.beat_2_empathy_cone.engram.organ import EmpathyConeConsolidationBeat

    b1 = FactualConsolidationBeat()
    for low_token in (False, True):
        p1 = b1.build_beat_prompt(SimpleNamespace(low_token_mode=low_token))
        assert "PulseTool_add_pulse(goal_id=...)" in p1
        assert "waiting" in p1 and "parked" in p1

    b2 = EmpathyConeConsolidationBeat()
    p2 = b2.build_beat_prompt(SimpleNamespace(low_token_mode=False))
    assert "why" in p2 and "sphere_level" in p2
    assert "'active'/'waiting'/'parked'" in p2

    # Verify settings.default.json trajectory block
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    with open(os.path.join(repo_root, "src", "config", "settings.default.json"), "r", encoding="utf-8") as fh:
        defaults = json.load(fh)
    traj_cfg = defaults["core"]["trajectory"]
    assert traj_cfg == {
        "stall_days": 3.0,
        "auto_ignition": True,
        "ignition_idle_hours": 6.0,
        "ignition_cooldown_hours": 24.0,
        "ignition_max_zero_progress_strikes": 2,
    }

    # Verify agency_pulses.md documents Sprint 3 closed-loop primitives
    with open(os.path.join(repo_root, "src", "memory", "manual", "agency_pulses.md"), "r", encoding="utf-8") as fh:
        manual = fh.read()
    for token in ("waiting", "parked", "wake_condition", "goal_id", "next_pulse_at", "acknowledge_missed", "Drift Ignition"):
        assert token in manual


def test_pulse_tool_update_link_existing_and_unlink(isolated_env):
    agent_id = "agent_pulse_link_existing"
    orch = MagicMock()
    orch.agent_id = agent_id

    pt = PulseTool(orchestrator=orch)
    future = (datetime.now() + timedelta(hours=4)).replace(microsecond=0).isoformat()
    add_res = pt.execute(
        "add_pulse",
        title="Weekly Philosophical Tempering",
        context="Reflect on Canon",
        scheduled_time=future,
        recurrence="weekly",
    )
    assert "Success:" in add_res
    pulse_id = int(add_res.rsplit("ID ", 1)[1].rstrip("."))

    # Missing both goal_id and task_id returns clean error
    err = pt.execute("update_pulse", pulse_id=pulse_id, action="link")
    assert err.startswith("Error:")

    # Attach goal_id to existing recurring pulse without touching schedule or status
    res1 = pt.execute("update_pulse", pulse_id=pulse_id, action="link", goal_id="asp_9b7656")
    assert "Success:" in res1 and "[goal:asp_9b7656]" in res1
    agenda1 = pt.execute("view_agenda", days_ahead=7)
    assert "[goal:asp_9b7656]" in agenda1 and "Repeats: weekly" in agenda1

    # Partial link: setting task_id preserves existing goal_id
    res2 = pt.execute("update_pulse", pulse_id=pulse_id, action="link", task_id="tsk_b48bc3")
    assert "Success:" in res2 and "[goal:asp_9b7656]" in res2 and "[task:tsk_b48bc3]" in res2

    # Unlink both cleanly via empty strings
    res3 = pt.execute("update_pulse", pulse_id=pulse_id, action="link", goal_id="", task_id="")
    assert "unlinked" in res3.lower()
    agenda2 = pt.execute("view_agenda", days_ahead=7)
    assert "[goal:asp_9b7656]" not in agenda2 and "[task:tsk_b48bc3]" not in agenda2
