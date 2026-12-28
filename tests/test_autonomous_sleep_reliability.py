import json
import os
import sqlite3
import sys
import threading
import time
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")


from core.orchestrator import AmityOrchestrator
from core.prompt_context import MEMORY_BEGIN, MEMORY_END, split_system_prompt_for_caching
from core.pulse_engine import PulseEngine
from core.session_cache import load_session_cache, save_session_cache
from tools.system_tool import SystemTool
from tools.trajectory_tool import TrajectoryTool


def _build_orchestrator(tmp_path, settings_overrides=None):
    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = "sleep_rel_agent"
    orch.agent_dir = str(tmp_path)
    orch.is_paused = False
    orch._pausing_in_progress = False
    orch.is_busy = False
    orch.is_thinking = False
    orch._is_sleep_cycle = False
    orch._sleep_cycle_error = False
    orch._hard_fatigue_limit_hit = False
    orch._last_notified_fatigue_threshold = 0
    orch._last_sleep_attempt_ts = 0.0
    orch.session_fatigue_tokens = 0
    orch.current_task_weight = 0
    orch.session_started_at = None
    orch.session_episodes = 0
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

    from core.events import Signal
    orch.on_somatic_state_changed = Signal()
    orch.on_tool_started = MagicMock()
    orch.on_tool_finished = MagicMock()
    orch.on_message_appended = MagicMock()
    orch.on_pause_pending = MagicMock()
    orch.on_paused_state_changed = MagicMock()
    orch.set_busy_state = MagicMock()
    orch.build_system_prompt = MagicMock()
    orch.mempalace_manager = MagicMock()
    orch.mempalace_manager.compact_short_term_for_sleep.return_value = {}
    orch.gemini_worker = MagicMock()
    orch.gemini_worker.running = True
    orch.gemini_worker.available = True
    orch.gemini_worker.is_processing = False
    orch.gemini_worker.get_session_history.return_value = []

    orch.cerebrum = MagicMock()
    orch.cerebrum.tools = {}
    orch.cerebrum.get_all_tool_declarations.return_value = []

    store = {
        "core.somatic.token-usage-limit": 400000,
        "core.low-token-mode": False,
        "core.somatic.quiet-hours-enabled": True,
        "core.somatic.quiet-hours-start": "22:00",
        "core.somatic.quiet-hours-end": "06:00",
        "core.somatic.sleep-episodes-threshold": 20,
        "core.somatic.sleep-messages-threshold": 180,
        "core.somatic.sleep-wake-hours-threshold": 14.0,
        "core.auto-pulse.last-sleep-cycle": 0,
    }
    if settings_overrides:
        store.update(settings_overrides)

    sm = MagicMock()
    sm.get.side_effect = lambda k, default=None: store.get(k, default)
    sm.set.side_effect = lambda k, v: store.__setitem__(k, v)
    sm._store = store
    orch.settings_manager = sm

    appended = []
    orch.append_to_conversation = lambda s, t, message_type="": appended.append((s, t)) or {"id": None}
    orch._appended_messages = appended

    pe = PulseEngine.__new__(PulseEngine)
    pe.orchestrator = orch
    pe.agent_id = orch.agent_id
    pe.db_path = os.path.join(str(tmp_path), "pulses.db")
    pe.settings_manager = sm
    pe.last_interaction_time = time.time()
    pe._prev_wall_time = time.time()
    pe._prev_mono_time = time.monotonic()
    pe.trigger_pulse = MagicMock()
    orch.pulse_engine = pe

    return orch, pe, store


def _create_empty_pulses_db(db_path):
    conn = sqlite3.connect(db_path)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS pulses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT, context TEXT, scheduled_time TEXT,
            recurrence TEXT, status TEXT, has_run BOOLEAN DEFAULT 0,
            created_at TEXT, pulse_type TEXT DEFAULT 'silent'
        )"""
    )
    conn.commit()
    conn.close()


def test_ac1_low_fatigue_limbo_eliminated(tmp_path):
    """AC1: Low-fatigue session (3%) with >=20 episodes, >=4h awake, and >=35m idle triggers silent sleep."""
    with patch("config.paths.get_base_dir_for", return_value=str(tmp_path)):
        orch, pe, _ = _build_orchestrator(tmp_path)
        _create_empty_pulses_db(pe.db_path)

        now_dt = datetime(2026, 11, 30, 14, 0, 0)  # Outside quiet hours (22:00-06:00)
        now_ts = now_dt.timestamp()
        orch.session_fatigue_tokens = 12000  # 3% of 400,000
        orch.session_episodes = 21
        orch.session_started_at = now_ts - (4.5 * 3600)
        pe.last_interaction_time = now_ts - (35 * 60)

        fired = pe._check_autonomic_sleep(now_ts=now_ts, now_dt=now_dt)
        assert fired is True
        assert pe.trigger_pulse.emit.called
        assert pe.trigger_pulse.emit.call_args[1]["purpose"] == "Memory consolidation cycle"


def test_daytime_tool_burst_low_fatigue_does_not_sleep_prematurely(tmp_path):
    """Short low-fatigue tool-call bursts must NOT fire daytime autonomic sleep, while high fatigue / long wake / quiet hours still do."""
    with patch("config.paths.get_base_dir_for", return_value=str(tmp_path)):
        orch, pe, _ = _build_orchestrator(tmp_path)
        _create_empty_pulses_db(pe.db_path)

        day_dt = datetime(2026, 12, 3, 14, 0, 0)  # Daytime, outside quiet hours
        day_ts = day_dt.timestamp()

        # 1. Short coding burst: 8.4% fatigue, 220 raw messages (>180), 4 episodes, 1h awake, 40m idle -> NO sleep
        orch.session_fatigue_tokens = int(400000 * 0.084)
        orch.session_episodes = 4
        orch.session_started_at = day_ts - (1.0 * 3600)
        orch.gemini_worker.get_session_history.return_value = [{"role": "user", "content": "tool"}] * 220
        pe.last_interaction_time = day_ts - (40 * 60)
        assert pe._check_autonomic_sleep(now_ts=day_ts, now_dt=day_dt) is False
        assert not pe.trigger_pulse.emit.called

        # 2. Same burst at 24% fatigue & 3h awake -> still NO sleep (<25% fatigue and <4h awake)
        orch.session_fatigue_tokens = int(400000 * 0.24)
        orch.session_started_at = day_ts - (3.0 * 3600)
        assert pe._check_autonomic_sleep(now_ts=day_ts, now_dt=day_dt) is False

        # 3. Moderate 36% fatigue with <180 messages & 2h awake after 50m idle -> NO sleep (mild tier raised to 40%)
        orch.session_fatigue_tokens = int(400000 * 0.36)
        orch.session_episodes = 8
        orch.session_started_at = day_ts - (2.0 * 3600)
        orch.gemini_worker.get_session_history.return_value = [{"role": "user", "content": "msg"}] * 90
        pe.last_interaction_time = day_ts - (50 * 60)
        assert pe._check_autonomic_sleep(now_ts=day_ts, now_dt=day_dt) is False

        # 4. At 40% fatigue after 45m idle -> DOES trigger mild daytime tier
        orch.session_fatigue_tokens = int(400000 * 0.40)
        assert pe._check_autonomic_sleep(now_ts=day_ts, now_dt=day_dt) is True
        assert pe.trigger_pulse.emit.called

        # 5. Reset & verify high fatigue (50% after 30m idle) triggers
        orch._is_sleep_cycle = False
        orch._last_sleep_attempt_ts = 0.0
        pe.trigger_pulse.emit.reset_mock()
        orch.session_fatigue_tokens = int(400000 * 0.50)
        orch.session_episodes = 5
        orch.session_started_at = day_ts - (1.0 * 3600)
        pe.last_interaction_time = day_ts - (31 * 60)
        assert pe._check_autonomic_sleep(now_ts=day_ts, now_dt=day_dt) is True

        # 6. Reset & verify long wake (>=14h after 30m idle) triggers even at low fatigue
        orch._is_sleep_cycle = False
        orch._last_sleep_attempt_ts = 0.0
        pe.trigger_pulse.emit.reset_mock()
        orch.session_fatigue_tokens = int(400000 * 0.10)
        orch.session_episodes = 3
        orch.session_started_at = day_ts - (14.5 * 3600)
        pe.last_interaction_time = day_ts - (31 * 60)
        assert pe._check_autonomic_sleep(now_ts=day_ts, now_dt=day_dt) is True

        # 7. Reset & verify circadian quiet hours still trigger even on short low-fatigue session
        orch._is_sleep_cycle = False
        orch._last_sleep_attempt_ts = 0.0
        pe.trigger_pulse.emit.reset_mock()
        quiet_dt = datetime(2026, 12, 3, 23, 0, 0)
        quiet_ts = quiet_dt.timestamp()
        orch.session_fatigue_tokens = int(400000 * 0.08)
        orch.session_episodes = 2
        orch.session_started_at = quiet_ts - (0.5 * 3600)
        orch.gemini_worker.get_session_history.return_value = [{"role": "user", "content": "msg"}] * 6
        pe.last_interaction_time = quiet_ts - (26 * 60)
        assert pe._check_autonomic_sleep(now_ts=quiet_ts, now_dt=quiet_dt) is True


def test_ac2_zero_empty_overnight_loops(tmp_path):
    """AC2: Empty session (0 episodes, 0 msgs, 0% fatigue) inside quiet hours never triggers sleep."""
    with patch("config.paths.get_base_dir_for", return_value=str(tmp_path)):
        orch, pe, _ = _build_orchestrator(tmp_path)
        _create_empty_pulses_db(pe.db_path)

        quiet_dt = datetime(2026, 11, 30, 23, 30, 0)
        quiet_ts = quiet_dt.timestamp()
        pe.last_interaction_time = quiet_ts - (4 * 3600)

        allowed, reason = orch.evaluate_auto_sleep_gate(now_ts=quiet_ts, now_dt=quiet_dt)
        assert allowed is False
        assert reason == "empty_session"
        assert pe._check_autonomic_sleep(now_ts=quiet_ts, now_dt=quiet_dt) is False
        assert not pe.trigger_pulse.emit.called


def test_ac3_active_work_and_multi_channel_protection(tmp_path):
    """AC3: High sleep pressure defers on subagents, async terminal tasks, drafts, channel activity, and <10m pulse."""
    with patch("config.paths.get_base_dir_for", return_value=str(tmp_path)):
        orch, pe, _ = _build_orchestrator(tmp_path)
        _create_empty_pulses_db(pe.db_path)

        now_dt = datetime(2026, 11, 30, 14, 0, 0)
        now_ts = now_dt.timestamp()
        orch.session_fatigue_tokens = 240000  # 60%
        orch.session_episodes = 20
        orch.session_started_at = now_ts - (5 * 3600)
        pe.last_interaction_time = now_ts - (40 * 60)

        # (a) Active subagent blocks sleep
        orch.active_subagents = {"sub_1": MagicMock()}
        assert orch.evaluate_auto_sleep_gate(now_ts=now_ts, now_dt=now_dt) == (False, "active_work")
        orch.active_subagents = {}

        # (b) Running Terminal_run_async process blocks sleep
        running_proc = MagicMock()
        running_proc.poll.return_value = None
        term_tool = MagicMock()
        term_tool.tasks = {"t1": {"process": running_proc}}
        orch.cerebrum.tools = {"Terminal": term_tool}
        assert orch.evaluate_auto_sleep_gate(now_ts=now_ts, now_dt=now_dt) == (False, "active_work")
        running_proc.poll.return_value = 0

        # (c) Active non-empty GUI draft blocks sleep (without mutating last_interaction_time)
        before_lit = pe.last_interaction_time
        orch.notify_draft_activity(True)
        orch._draft_last_edited_at = now_ts - 30.0  # Edited 30s prior to now_ts
        assert pe.last_interaction_time == before_lit
        assert orch.evaluate_auto_sleep_gate(now_ts=now_ts, now_dt=now_dt) == (False, "user_drafting")
        orch.notify_draft_activity(False)

        # (d) Imminent scheduled pulse (< 10m) at fatigue < 0.70 blocks sleep
        conn = sqlite3.connect(pe.db_path)
        soon = (now_dt + timedelta(minutes=5)).isoformat()
        conn.execute(
            "INSERT INTO pulses (title, context, scheduled_time, recurrence, status) VALUES (?, ?, ?, ?, ?)",
            ("Soon Task", "Run check", soon, "none", "pending"),
        )
        conn.commit()
        conn.close()
        assert orch.evaluate_auto_sleep_gate(now_ts=now_ts, now_dt=now_dt) == (False, "imminent_pulse")

        # At fatigue >= 0.70, imminent pulse does NOT block sleep (wake refreshed instead of hitting 100%)
        orch.session_fatigue_tokens = 300000  # 75%
        assert orch.evaluate_auto_sleep_gate(now_ts=now_ts, now_dt=now_dt) == (True, "ok")

        # (e) WhatsApp / Email / Chatroom activity resets idle timer and protects active external conversation
        orch.session_fatigue_tokens = 240000  # 60%
        conn = sqlite3.connect(pe.db_path)
        conn.execute("DELETE FROM pulses")
        conn.commit()
        conn.close()
        orch.process_pulse("[CHANNEL: SYSTEM_SCHEDULE]\n[AGENT_PULSE] Event: WhatsApp Message\n", purpose="WhatsApp message received")
        assert pe._check_autonomic_sleep(now_ts=time.time(), now_dt=datetime.now()) is False


def test_ac4_fail_closed_retry_semantics(tmp_path):
    """AC4: API error during sleep preserves cache, does NOT bump last-sleep-cycle, and retries after 15m backoff."""
    with patch("config.paths.get_base_dir_for", return_value=str(tmp_path)):
        orch, pe, store = _build_orchestrator(tmp_path)
        _create_empty_pulses_db(pe.db_path)

        orch.session_fatigue_tokens = 260000
        orch.session_episodes = 18
        orch.session_started_at = time.time() - 7200
        orch.gemini_worker.get_session_history.return_value = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        orch.save_session_state()
        cache_path = os.path.join(str(tmp_path), "session_cache.json")
        assert os.path.exists(cache_path)

        # Dispatch autonomic sleep
        t0 = time.time()
        pe.last_interaction_time = t0 - 3600
        assert pe._check_autonomic_sleep(now_ts=t0, now_dt=datetime.fromtimestamp(t0)) is True
        assert store["core.auto-pulse.last-sleep-cycle"] == 0

        # Simulate API error aborting sleep
        orch._is_sleep_cycle = True
        orch._sleep_cycle_error = True
        orch.is_thinking = False
        orch.check_cycle_completion()

        # Session cache and fatigue remain intact; last-sleep-cycle still 0
        assert os.path.exists(cache_path)
        assert orch.session_fatigue_tokens == 260000
        assert store["core.auto-pulse.last-sleep-cycle"] == 0

        # Within 15m backoff -> suppressed
        assert orch.evaluate_auto_sleep_gate(now_ts=t0 + 600, now_dt=datetime.fromtimestamp(t0 + 600)) == (False, "retry_backoff")

        # After 15m backoff -> retries cleanly
        pe.trigger_pulse.emit.reset_mock()
        t_retry = t0 + 960
        assert pe._check_autonomic_sleep(now_ts=t_retry, now_dt=datetime.fromtimestamp(t_retry)) is True
        assert pe.trigger_pulse.emit.called

        # Clean completion stamps last-sleep-cycle and clears cache
        orch._is_sleep_cycle = True
        orch._sleep_cycle_error = False
        orch.is_thinking = False
        orch.check_cycle_completion()
        assert store["core.auto-pulse.last-sleep-cycle"] > 0
        assert not os.path.exists(cache_path)
        assert orch.session_episodes == 0
        assert orch.session_started_at is None


def test_ac5_deferred_auto_sliding_latch(tmp_path):
    """AC5: System_sleep(after_idle_minutes=15) completes active turn, slides on reply, fires on silence, and cancels cleanly."""
    with patch("config.paths.get_base_dir_for", return_value=str(tmp_path)):
        orch, pe, _ = _build_orchestrator(tmp_path)
        _create_empty_pulses_db(pe.db_path)

        sys_tool = SystemTool(orchestrator=orch)
        res = sys_tool.execute("sleep", reason="Milestone complete", after_idle_minutes=15)
        assert "Deferred sleep latch armed for 15 minutes" in res
        assert isinstance(orch._sleep_latch, dict)

        # Same-turn completion alongside Speaker_speak_aloud must NOT break active turn
        orch.is_thinking = True
        orch.on_tool_execution_finished(
            [
                ("Speaker_speak_aloud", {"result": "Speech queued."}),
                ("System_sleep", {"result": res}),
            ],
            ["Speaker_speak_aloud()", "System_sleep()"],
        )
        assert orch.gemini_worker.send_function_responses.called
        assert not pe.trigger_pulse.emit.called

        # Persisted in session_cache.json
        loaded = load_session_cache(orch.agent_id)
        assert loaded is not None and loaded["sleep_latch"]["after_idle_minutes"] == 15.0

        # Simulate episode context & reply at t+10m sliding the latch target to t+25m
        t_arm = orch._sleep_latch["armed_at"]
        orch.session_episodes = 3
        orch.session_started_at = t_arm - 600
        pe.last_interaction_time = t_arm + 600  # User replied at t+10m

        assert pe._check_autonomic_sleep(now_ts=t_arm + 900, now_dt=datetime.fromtimestamp(t_arm + 900)) is False
        assert pe._check_autonomic_sleep(now_ts=t_arm + 1500, now_dt=datetime.fromtimestamp(t_arm + 1500)) is True
        assert pe.trigger_pulse.emit.called

        # Cancellation clears latch
        sys_tool.execute("sleep", reason="Another latch", after_idle_minutes=20)
        assert orch._sleep_latch is not None
        cancel_res = sys_tool.execute("sleep", cancel_deferred=True)
        assert "cancelled" in cancel_res.lower()
        assert orch._sleep_latch is None


def test_ac6_suspend_resume_and_boot_grace(tmp_path):
    """AC6: Wall-vs-monotonic clock drift schedules 150s grace, cancels on user activity, or fires once elapsed."""
    with patch("config.paths.get_base_dir_for", return_value=str(tmp_path)):
        orch, pe, _ = _build_orchestrator(tmp_path)
        _create_empty_pulses_db(pe.db_path)

        orch.session_episodes = 2
        orch.session_started_at = time.time() - 7200
        t_base = 1_800_000_000.0
        pe._prev_wall_time = t_base
        pe._prev_mono_time = 100.0

        # Simulate 1 hour OS suspend while only 5s monotonic elapsed -> drift = 3595s > 1800s
        with patch("core.orchestrator.time.time", return_value=t_base + 3600.0):
            drift = pe.detect_suspend_resume(wall_now=t_base + 3600.0, mono_now=105.0)
        assert drift == pytest.approx(3595.0)
        assert orch._overnight_sleep_pending is True

        # Before 150s grace expires -> does NOT fire
        pe.last_interaction_time = t_base
        assert pe._check_autonomic_sleep(now_ts=t_base + 3660.0, now_dt=datetime(2026, 11, 30, 12, 0)) is False

        # After 150s grace expires unattended -> fires cleanly
        assert pe._check_autonomic_sleep(now_ts=t_base + 3760.0, now_dt=datetime(2026, 11, 30, 12, 2)) is True
        assert pe.trigger_pulse.emit.called

        # User activity during grace cancels pending overnight sleep
        orch._is_sleep_cycle = False
        orch._last_sleep_attempt_ts = 0.0
        orch.schedule_overnight_grace_sleep(grace_seconds=150.0, reason="Resume check")
        assert orch._overnight_sleep_pending is True
        orch.record_activity(source="gui")
        assert orch._overnight_sleep_pending is False


def test_ac7_kv_cache_prefix_invariance(tmp_path):
    """AC7: Static system prompt prefix stays byte-identical across pulse stamps, fatigue shifts, and latches."""
    with patch("config.paths.get_base_dir_for", return_value=str(tmp_path)):
        orch, pe, _ = _build_orchestrator(tmp_path)
        _create_empty_pulses_db(pe.db_path)

        sys_prompt = (
            "I am Amity.\n[AGENT_UID: +OA-TEST-0001]\nManual text\n"
            f"{MEMORY_BEGIN}\nDynamic memory block\n{MEMORY_END}"
        )
        prefix_before, _ = split_system_prompt_for_caching(sys_prompt)

        orch.system_prompt = sys_prompt
        orch.session_fatigue_tokens = 180000
        orch.session_episodes = 12
        orch.session_started_at = time.time() - 3600
        orch.arm_deferred_sleep(15, reason="Wind down")
        orch.process_pulse("[CHANNEL: SYSTEM_SCHEDULE]\n[AGENT_PULSE] Event: Check\n", purpose="Scheduled routine")

        prefix_after, _ = split_system_prompt_for_caching(orch.system_prompt)
        assert prefix_before == prefix_after
        # Stamp went strictly into user-role prompt payload
        sent_prompt = orch.gemini_worker.send_prompt.call_args[0][0]
        assert "[Somatic:" in sent_prompt


def test_parity_pause_milestone_bearings_budget_and_quiet_wraparound(tmp_path):
    """Verify set_paused low-fatigue parity, milestone easing, bearings telemetry, budget cap, and quiet hours."""
    with patch("config.paths.get_base_dir_for", return_value=str(tmp_path)):
        orch, pe, store = _build_orchestrator(tmp_path)
        _create_empty_pulses_db(pe.db_path)

        # Quiet hours wraparound (22:00 - 06:00)
        assert orch.is_in_quiet_hours(datetime(2026, 11, 30, 23, 15)) is True
        assert orch.is_in_quiet_hours(datetime(2026, 11, 30, 5, 45)) is True
        assert orch.is_in_quiet_hours(datetime(2026, 11, 30, 14, 0)) is False

        # Low-fatigue session with 2 episodes triggers pre-pause consolidation
        orch.session_fatigue_tokens = 2000  # 0.5% (< 2%)
        orch.session_episodes = 2
        with patch("core.orchestrator.threading.Timer"):
            orch.set_paused(True)
        assert pe.trigger_pulse.emit.called
        assert orch._pausing_in_progress is True

        # Reset for bearings & milestone checks
        orch._pausing_in_progress = False
        orch._is_sleep_cycle = False
        orch._last_sleep_attempt_ts = 0.0
        orch.session_fatigue_tokens = 160000  # 40%
        orch.session_episodes = 11
        orch.session_started_at = time.time() - (3 * 3600)
        orch._write_somatic_state()

        # Milestone completion eases idle wait
        traj_tool = TrajectoryTool(orchestrator=orch, agent_id=orch.agent_id)
        add_g = traj_tool.execute(
            "manage_goals", action="add", tier="short_term",
            description="Ship sleep reliability", why="Keep context clean", sphere_level=2,
        )
        gid = add_g.split("ID ")[1].rstrip(".")
        traj_tool.execute("manage_goals", action="complete", tier="short_term", goal_id=gid)
        assert orch._milestone_eased is True

        # Add a future pulse and check Trajectory_get_bearings
        conn = sqlite3.connect(pe.db_path)
        future = (datetime.now() + timedelta(hours=2, minutes=15)).isoformat()
        conn.execute(
            "INSERT INTO pulses (title, context, scheduled_time, recurrence, status) VALUES (?, ?, ?, ?, ?)",
            ("Afternoon Sync", "Check updates", future, "none", "pending"),
        )
        conn.commit()
        conn.close()

        bearings = traj_tool.execute("get_bearings")
        assert "Waking session:" in bearings
        assert "11 episodes" in bearings
        assert "Next scheduled pulse: Afternoon Sync in" in bearings

        # Step 5 household budget posture cap_reached suppresses low-fatigue auto-sleep (< 90%)
        store["core.budget.posture"] = "cap_reached"
        assert orch.evaluate_auto_sleep_gate(now_ts=time.time(), now_dt=datetime(2026, 11, 30, 23, 30)) == (
            False, "household_budget_cap"
        )
        orch.session_fatigue_tokens = 370000  # 92.5% -> allowed even under cap_reached
        assert orch.evaluate_auto_sleep_gate(now_ts=time.time(), now_dt=datetime(2026, 11, 30, 23, 30)) == (
            True, "ok"
        )


def test_gui_quiet_hours_sidebar_drowsy_and_consolidate_menu(qapp, settings_panel, tmp_path, monkeypatch):
    """Verify GUI Quiet Hours controls, SidebarAgentButton drowsy cue + constant width, and Consolidate & Sleep."""
    from core.agent_manager import AgentManager
    from core.chat_history_manager import ChatHistoryManager
    from core.chatroom_manager import ChatroomManager
    from core.events import Signal as CoreSignal
    from core.settings_manager import SettingsManager
    from gui.chatroom_sidebar import SidebarAgentButton
    from gui.main_window import MainWindow

    ChatroomManager._instance = None
    monkeypatch.setattr("config.paths.get_app_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(
        "config.paths.get_base_dir_for",
        lambda aid: os.path.join(str(tmp_path), "agents", aid) if aid else os.path.join(str(tmp_path), "agents", "default"),
    )
    monkeypatch.setattr(
        "config.paths.get_mempalace_dir",
        lambda aid: os.path.join(str(tmp_path), "agents", aid, "mempalace") if aid else os.path.join(str(tmp_path), "agents", "default", "mempalace"),
    )
    monkeypatch.setattr("config.paths.get_chatroom_dir", lambda: os.path.join(str(tmp_path), "chatroom"))
    monkeypatch.setattr(AgentManager, "start_hook_server", lambda self: None)

    class _LightSleepOrch:
        def __init__(self, agent_id):
            self.agent_id = agent_id
            self.settings_manager = SettingsManager(agent_id=agent_id)
            self.chat_history_manager = ChatHistoryManager(agent_id=agent_id)
            self.is_paused = False
            self.is_busy = False
            self.is_thinking = False
            self.pulse_engine = None
            for sig in (
                "on_message_appended", "on_message_record_appended", "on_thought_card_updated",
                "on_busy_state_changed", "on_amplitude_emitted", "on_waveform_emitted",
                "on_paused_state_changed", "on_pause_pending", "on_tool_started",
                "on_tool_finished", "on_listening_state_changed", "on_somatic_state_changed",
                "on_shutdown_complete",
            ):
                setattr(self, sig, CoreSignal())

        def compute_sleep_pressure(self):
            return {"is_drowsy": False, "tooltip": "Fatigue: 0%", "sleep_pressure": 0.0}

        def reload_settings(self, *args, **kwargs):
            pass

        def shutdown(self, force_sleep=False):
            self.on_shutdown_complete.emit()

    _fast_sleep_orch = lambda self, aid: self.orchestrators.setdefault(aid, _LightSleepOrch(aid))
    monkeypatch.setattr(AgentManager, "get_orchestrator", _fast_sleep_orch)
    monkeypatch.setattr(AgentManager, "start_agent", _fast_sleep_orch)

    # 1. SidebarAgentButton drowsy cue preserves sizeHint width
    btn = SidebarAgentButton("aid_1", "Amity")
    w_normal = btn.sizeHint().width()
    btn.set_somatic_status(True, "Fatigue: 80% · Awake: 12h · 18 episodes\nDrowsy — ready to consolidate")
    assert btn.is_drowsy is True
    assert "Drowsy" in btn.toolTip()
    assert btn.sizeHint().width() == w_normal

    # 2. MainWindow Quiet Hours settings + Consolidate & Sleep menu action
    agent_mgr = AgentManager()
    aid = agent_mgr.create_new_agent()
    with patch("gui.main_window.SpellCheckHighlighter"), patch(
        "gui.settings_panel.SettingsPanelWidget", return_value=settings_panel
    ):
        window = MainWindow(agent_mgr)

    try:
        window.switch_to_agent(aid)
        window.show_settings_section(7)  # Other Agent Settings
        panel = window.settings_panel
        assert panel.ui_quiet_hours_enabled.isChecked() is True
        assert panel.ui_quiet_hours_start.time().toString("HH:mm") == "22:00"
        assert panel.ui_quiet_hours_end.time().toString("HH:mm") == "06:00"

        from PySide6.QtCore import QTime
        panel.ui_quiet_hours_start.setTime(QTime(23, 30))
        panel.ui_quiet_hours_end.setTime(QTime(7, 15))
        panel.save_settings()
        sm = window.agent_views[aid].settings_manager
        assert sm.get("core.somatic.quiet-hours-start") == "23:30"
        assert sm.get("core.somatic.quiet-hours-end") == "07:15"

        orch = window.agent_views[aid].orchestrator
        orch.trigger_sleep_cycle = MagicMock(return_value=True)
        window.chatroom_sidebar.agent_consolidate_sleep_requested.emit(aid)
        orch.trigger_sleep_cycle.assert_called_once_with(
            reason="Manual consolidation initiated by user",
            trigger_source="manual_gui",
        )
    finally:
        window.stacked_layout.removeWidget(settings_panel)
        settings_panel.setParent(None)
        window.close()
        ChatroomManager._instance = None


def test_gui_drowsy_glyph_updates_across_sleep_cycle(qapp, tmp_path, monkeypatch):
    """Verify sidebar drowsy glyph & tooltip update on buildup, sleep start, clean completion, and error recovery."""
    from PySide6.QtCore import Signal as QtSignal
    from PySide6.QtWidgets import QWidget
    from core.agent_manager import AgentManager
    from core.chatroom_manager import ChatroomManager
    from core.events import Signal as CoreSignal
    from gui.main_window import MainWindow

    ChatroomManager._instance = None
    monkeypatch.setattr("config.paths.get_app_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(
        "config.paths.get_base_dir_for",
        lambda aid: os.path.join(str(tmp_path), "agents", aid) if aid else os.path.join(str(tmp_path), "agents", "default"),
    )
    monkeypatch.setattr(
        "config.paths.get_mempalace_dir",
        lambda aid: os.path.join(str(tmp_path), "agents", aid, "mempalace") if aid else os.path.join(str(tmp_path), "agents", "default", "mempalace"),
    )
    monkeypatch.setattr("config.paths.get_chatroom_dir", lambda: os.path.join(str(tmp_path), "chatroom"))
    monkeypatch.setattr(AgentManager, "start_hook_server", lambda self: None)

    class _StubSettingsPanel(QWidget):
        close_requested = QtSignal()
        wizard_finished = QtSignal()
        settings_saved = QtSignal(object)
        agent_restored = QtSignal(str)
        def __init__(self, parent=None):
            super().__init__(parent)
            self.agent_manager = None
            self.wizard_mode = False
        def set_wizard_mode(self, enabled: bool):
            self.wizard_mode = bool(enabled)
        def set_section(self, idx: int):
            self.current_section_index = idx
        def load_settings(self, sm):
            self.settings = sm
        def set_agent_settings(self, sm):
            self.settings = sm
        def load_agent_settings(self, sm):
            self.settings = sm
        def load_system_config(self): pass
        def save_settings(self): pass

    class _StubPulseEngine:
        def __init__(self, orch):
            self.trigger_pulse = CoreSignal()
            self.last_interaction_time = time.time()
            self.db_path = os.path.join(str(tmp_path), "agents", orch.agent_id, "pulses.db")
        def stop(self): pass
        def notify_paused(self): pass
        def notify_unpaused(self): pass
        def notify_external_pulse(self): pass

    class _StubAudioService:
        def __init__(self, agent_id=None):
            self.initialized = CoreSignal()
            self.listening_started = CoreSignal()
            self.listening_stopped = CoreSignal()
            self.audio_prompt_ready = CoreSignal()
            self.error_occurred = CoreSignal()
            self.is_recording = False
        def start_initialization(self): pass
        def stop_recording(self): pass

    class _StubMemPalace:
        def __init__(self, agent_id=None, **kwargs):
            self.agent_id = agent_id
            self.palace_path = os.path.join(str(tmp_path), "agents", agent_id or "default", "mempalace")
            os.makedirs(self.palace_path, exist_ok=True)
            self.morpho_layer = None
            self.fts_index = None
        def wake_up(self, **kwargs): return ""
        def get_mirrors(self): return {}
        def get_short_term_memories(self): return []
        def compact_short_term_for_sleep(self, **kwargs): return {"archived": 0}
        def step_temporal_decay(self): return None
        def flush_turn_coactivation(self, **kwargs): return None

    class _StubCerebrum:
        def __init__(self, orchestrator=None, **kwargs):
            self.orchestrator = orchestrator
            self.tools = {}
        def register_pulse_triggers(self, pe): pass
        def get_agent_manual(self, **kwargs): return ""
        def get_all_tool_declarations(self, **kwargs): return []
        def shutdown(self): pass

    agent_mgr = AgentManager()
    aid = agent_mgr.create_new_agent()
    with (
        patch("gui.main_window.SpellCheckHighlighter"),
        patch("gui.settings_panel.SettingsPanelWidget", _StubSettingsPanel),
        patch("core.orchestrator.MemPalaceManager", _StubMemPalace),
        patch("core.orchestrator.Cerebrum", _StubCerebrum),
        patch("core.orchestrator.PulseEngine", _StubPulseEngine),
        patch("core.orchestrator.AudioService", _StubAudioService),
    ):
        window = MainWindow(agent_mgr)

    orch = window.agent_views[aid].orchestrator
    sidebar_btn = window.chatroom_sidebar.agent_buttons[aid]
    assert sidebar_btn.is_drowsy is False

    # 1. Idle buildup crosses drowsy threshold via refresh_somatic_ui_state()
    orch.session_episodes = 16
    orch.session_started_at = time.time() - (2 * 3600)
    orch.gemini_worker = MagicMock()
    orch.gemini_worker.running = True
    orch.gemini_worker.available = True
    orch.gemini_worker.get_session_history.return_value = [{"role": "user", "content": "hi"}] * 100
    orch.refresh_somatic_ui_state()
    qapp.processEvents()
    assert sidebar_btn.is_drowsy is True
    assert "Drowsy" in sidebar_btn.toolTip()

    # 2. Entering a sleep cycle clears the drowsy cue and shows sleeping status in tooltip
    orch.process_pulse("[CHANNEL: SYSTEM_CONTEMPLATION]\n[AGENT_PULSE] Event: Sleep Cycle (Memory Consolidation)\n", purpose="Memory consolidation cycle")
    qapp.processEvents()
    assert sidebar_btn.is_drowsy is False
    assert "Consolidating memories" in sidebar_btn.toolTip()

    # 3. Failed sleep cycle restores preserved drowsy state in GUI
    orch._sleep_cycle_error = True
    orch.is_thinking = False
    orch.check_cycle_completion()
    qapp.processEvents()
    assert sidebar_btn.is_drowsy is True
    assert "Drowsy" in sidebar_btn.toolTip()

    # 4. Clean sleep completion clears drowsy glyph, raw_messages, and sleep_pressure (even if worker mock still holds history)
    orch._is_sleep_cycle = True
    orch._sleep_cycle_error = False
    orch.session_fatigue_tokens = 250000
    orch.is_thinking = False
    orch.check_cycle_completion()
    qapp.processEvents()

    assert sidebar_btn.is_drowsy is False
    assert "Fatigue: 0%" in sidebar_btn.toolTip()
    assert "0 episodes" in sidebar_btn.toolTip()
    assert "Drowsy" not in sidebar_btn.toolTip()

    somatic_path = os.path.join(str(tmp_path), "agents", aid, "somatic_state.json")
    with open(somatic_path, "r", encoding="utf-8") as f:
        somatic_disk = json.load(f)
    assert somatic_disk["raw_messages"] == 0
    assert somatic_disk["episodes_since_sleep"] == 0
    assert somatic_disk["sleep_pressure"] == 0.0

    window.close()
    ChatroomManager._instance = None


def test_sleep_cycle_substring_false_positive_regression(tmp_path):
    """Part B regression: mentioning 'Sleep Cycle' in terminal/WhatsApp/Chatroom/task payloads must NOT trigger sleep."""
    with patch("config.paths.get_base_dir_for", return_value=str(tmp_path)):
        orch, pe, _ = _build_orchestrator(tmp_path)
        _create_empty_pulses_db(pe.db_path)

        orch.session_fatigue_tokens = 120000
        orch.session_episodes = 5
        orch.session_started_at = time.time() - 1800
        orch.gemini_worker.get_session_history.return_value = [
            {"role": "user", "content": "Investigate logs"},
            {"role": "assistant", "content": "Checking..."},
        ]
        orch.save_session_state()
        cache_path = os.path.join(str(tmp_path), "session_cache.json")
        assert os.path.exists(cache_path)

        # 1. Non-sleep pulses whose text/title contains "Sleep Cycle" MUST NOT set _is_sleep_cycle
        false_positive_cases = [
            (
                "Terminal command completed",
                "[SYSTEM_NOTIFICATION] Background Task #12 completed.\nOutput:\nFixed Sleep Cycle bug in orchestrator.py",
            ),
            (
                "Terminal command in progress",
                "[SYSTEM_NOTIFICATION] Background Task #12 still running.\nTail: running pytest Sleep Cycle tests...",
            ),
            (
                "WhatsApp message received",
                "[CHANNEL: WHATSAPP]\n[AGENT_PULSE] Event: WhatsApp Message\nUser asked about Sleep Cycle logs.",
            ),
            (
                "Chatroom message received",
                "[CHANNEL: CHATROOM_WATCH]\nUnread message in room chatroom_id=1 mentioning Sleep Cycle.",
            ),
            (
                "Scheduled task",
                "[CHANNEL: SYSTEM_SCHEDULE]\n[AGENT_PULSE] Event: Audit Sleep Cycle hardening\nContext:\nCheck logs.",
            ),
            (
                "Email received",
                "[CHANNEL: SYSTEM_SCHEDULE]\n[AGENT_PULSE] Event: New emails\nSubject notes Sleep Cycle metrics.",
            ),
            # Even with unknown/custom purpose, arbitrary body substring "Sleep Cycle" must NOT classify as sleep!
            (
                "Background task finished",
                "[SYSTEM_NOTIFICATION] Background Task output: Sleep Cycle substring inside stdout",
            ),
        ]

        for purpose, text in false_positive_cases:
            orch._is_sleep_cycle = False
            orch.is_thinking = False
            orch.process_pulse(text, purpose=purpose)
            assert orch._is_sleep_cycle is False, f"False positive sleep cycle on purpose={purpose!r}"
            # Completing the turn must NOT wipe session_cache.json or reset fatigue
            orch.is_thinking = False
            orch.check_cycle_completion()
            assert os.path.exists(cache_path), f"Session cache wiped by false positive on purpose={purpose!r}"
            assert orch.session_fatigue_tokens == 120000

        # 2. Waking tools remain permitted (not blocked as sleep cycle)
        fake_term = MagicMock()
        fake_term.icon = "💻"
        fake_term.color = "#F39C12"
        fake_term.is_command_async.return_value = False
        orch.cerebrum.tools = {"Terminal": fake_term}
        orch.cerebrum.is_tool_call_sleep_exempt = MagicMock(return_value=False)
        orch.cerebrum.execute_tool_call = MagicMock(return_value="ok")
        orch._is_aborted = MagicMock(return_value=False)
        orch.on_tool_execution_finished = MagicMock()
        orch._append_to_thought_card = MagicMock()
        from types import SimpleNamespace
        orch._async_tool_execution(
            [SimpleNamespace(name="Terminal_run", args={"command": "echo hi"})],
            0.0,
        )
        orch.cerebrum.execute_tool_call.assert_called_once()

        # 3. has_queued_user_or_sleep_event() ignores arbitrary "Sleep Cycle" substring in non-sleep events
        orch.event_queue = [
            {
                "type": "pulse",
                "purpose": "Terminal command completed",
                "text": "[SYSTEM_NOTIFICATION] Background Task output: Sleep Cycle test passed",
            }
        ]
        assert orch.has_queued_user_or_sleep_event() is False

        # Real sleep event in queue IS detected
        orch.event_queue = [
            {
                "type": "pulse",
                "purpose": "Memory consolidation cycle",
                "text": "Consolidate",
            }
        ]
        assert orch.has_queued_user_or_sleep_event() is True

        orch.event_queue = [
            {
                "type": "pulse",
                "purpose": "Scheduled routine",
                "text": "[CHANNEL: SYSTEM_CONTEMPLATION]\n[AGENT_PULSE] Event: Sleep Cycle (Memory Consolidation)",
            }
        ]
        assert orch.has_queued_user_or_sleep_event() is True

        # 4. PulseEngine.fire_pulse() does NOT treat scheduled tasks mentioning "Sleep Cycle" as sleep consolidation
        pe.trigger_pulse.emit.reset_mock()
        pe.fire_pulse("Review Sleep Cycle hardening notes", "Check logs.", pulse_type="scheduled_task")
        assert pe.trigger_pulse.emit.called
        emitted_text = pe.trigger_pulse.emit.call_args[0][0]
        emitted_purpose = pe.trigger_pulse.emit.call_args[1]["purpose"]
        assert emitted_purpose == "Scheduled task"
        assert emitted_text.startswith("[CHANNEL: SYSTEM_SCHEDULE]")
        assert "[CHANNEL: SYSTEM_CONTEMPLATION]" not in emitted_text

        # 5. Real sleep triggers STILL classify as sleep cycle and execute identically
        pe.trigger_pulse.emit.reset_mock()
        pe.fire_pulse("Sleep Cycle (Memory Consolidation)", "Consolidate memories.", pulse_type="sleep_cycle")
        sleep_text = pe.trigger_pulse.emit.call_args[0][0]
        sleep_purpose = pe.trigger_pulse.emit.call_args[1]["purpose"]
        assert sleep_purpose == "Memory consolidation cycle"
        assert sleep_text.startswith("[CHANNEL: SYSTEM_CONTEMPLATION]")

        orch._is_sleep_cycle = False
        orch.process_pulse(sleep_text, purpose=sleep_purpose)
        assert orch._is_sleep_cycle is True

        # Also works via [CHANNEL: SYSTEM_CONTEMPLATION] header even without explicit purpose
        orch._is_sleep_cycle = False
        orch.process_pulse("[CHANNEL: SYSTEM_CONTEMPLATION]\nConsolidate now.", purpose="custom")
        assert orch._is_sleep_cycle is True

        # Also works via exact canonical title in fire_pulse without pulse_type
        pe.trigger_pulse.emit.reset_mock()
        pe.fire_pulse("Sleep Cycle (Memory Consolidation)", "Consolidate memories.")
        assert pe.trigger_pulse.emit.call_args[1]["purpose"] == "Memory consolidation cycle"
        assert pe.trigger_pulse.emit.call_args[0][0].startswith("[CHANNEL: SYSTEM_CONTEMPLATION]")


