import json
import math
import os
import sqlite3
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Any, Optional, Tuple
from core.cerebrum import Tool
from core.file_utils import atomic_json_write

MAX_TASK_DESCRIPTION_CHARS = 280


def _utc_now_iso() -> str:
    """Timezone-aware UTC ISO-8601 timestamp for all persisted trajectory fields."""
    return datetime.now(timezone.utc).isoformat()


class TrajectoryTool(Tool):
    # NOTE ON TERMINOLOGY MISMATCH:
    # Trajectory items are exposed to users and agents as "Goals" (Trajectory_manage_goals,
    # goal_id, goal_* IDs), distinct from Layer 0 "Aspirations". On disk (trajectory.json /
    # trajectory.db), they remain stored under the legacy "aspirations" and "aspiration_id"
    # keys/table for backward compatibility with live agents, existing asp_* IDs, and .oaa backups.
    name = "Trajectory"
    icon = "🧭"
    color = "#1ABC9C"
    async_commands = []
    sleep_exempt = True
    required_capabilities = ('memory_read', 'memory_write', 'interoception')
    MAX_TASK_DESCRIPTION_CHARS = MAX_TASK_DESCRIPTION_CHARS
    description = "Manage the agent's self-reflection, hierarchical goals (using short-term goals as milestones for long-term ones), and tasks."
    commands = ["get_bearings", "reflect_and_update_state",
                "manage_goals", "manage_tasks"]

    def __init__(self, orchestrator=None, agent_id=None):
        super().__init__(orchestrator)
        self._explicit_agent_id = agent_id

    def _get_agent_id(self):
        agent_id = getattr(self, "_explicit_agent_id", None) or (
            getattr(self.orchestrator, "agent_id", None) if self.orchestrator else None
        )
        if agent_id and not isinstance(agent_id, str):
            agent_id = str(agent_id)
        return agent_id

    def _get_trajectory_paths(self):
        from config import paths
        agent_id = self._get_agent_id()
        d = paths.get_base_dir_for(agent_id)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, "trajectory.json"), os.path.join(d, "completed_trajectory_archive.json")

    def _get_trajectory_manager(self):
        from core.trajectory_manager import TrajectoryManager
        traj_file, _ = self._get_trajectory_paths()
        return TrajectoryManager(agent_id=self._get_agent_id(), data_dir=os.path.dirname(traj_file))

    @staticmethod
    def _format_compact_duration(seconds: float) -> str:
        total_min = max(0, int(round(seconds / 60.0)))
        if total_min >= 60:
            hrs = total_min // 60
            mins = total_min % 60
            return f"{hrs}h {mins:02d}m" if mins else f"{hrs}h"
        return f"{total_min}m"

    def _get_next_pending_pulse(self, agent_dir: str) -> Optional[Tuple[datetime, str]]:
        pe = getattr(self.orchestrator, "pulse_engine", None) if self.orchestrator is not None else None
        if pe is not None and hasattr(pe, "get_next_pending_pulse") and callable(pe.get_next_pending_pulse):
            try:
                nxt = pe.get_next_pending_pulse()
                if isinstance(nxt, tuple) and len(nxt) == 2 and isinstance(nxt[0], datetime):
                    return (nxt[0], str(nxt[1] or "Scheduled pulse"))
            except Exception:
                pass
        db_path = os.path.join(agent_dir, "pulses.db")
        if not os.path.exists(db_path):
            return None
        now = datetime.now()
        soonest: Optional[Tuple[datetime, str]] = None
        conn = None
        try:
            conn = sqlite3.connect(db_path)
            c = conn.cursor()
            c.execute('SELECT title, scheduled_time, recurrence FROM pulses WHERE status="pending"')
            for title, sched_str, recurrence in c.fetchall():
                try:
                    sched = datetime.fromisoformat(sched_str)
                    if sched.tzinfo is not None:
                        sched = sched.astimezone().replace(tzinfo=None)
                except Exception:
                    continue
                delta = (now - sched).total_seconds()
                if recurrence == "none" and delta > 900:
                    continue
                if recurrence != "none" and delta > 900:
                    while sched <= now:
                        sched += timedelta(days=7 if recurrence == "weekly" else (30 if recurrence == "monthly" else 1))
                if soonest is None or sched < soonest[0]:
                    soonest = (sched, str(title or "Scheduled pulse"))
        except Exception:
            return None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        return soonest

    def _read_pulse_cockpit_state(self, agent_dir: str) -> Dict[str, Any]:
        """Reads pending and unacknowledged recent missed pulses from pulses.db (fail-soft & legacy-safe)."""
        state: Dict[str, Any] = {
            "pending_by_goal": {},
            "total_pending": 0,
            "next_any_pulse": None,
            "missed_pulses": [],
        }
        db_path = os.path.join(agent_dir, "pulses.db")
        if not os.path.exists(db_path):
            return state
        now = datetime.now()
        missed_cutoff = now - timedelta(hours=72)
        conn = None
        try:
            conn = sqlite3.connect(db_path)
            c = conn.cursor()
            cols = {row[1] for row in c.execute("PRAGMA table_info(pulses)").fetchall()}
            if not cols:
                return state
            goal_expr = "COALESCE(goal_id, '')" if "goal_id" in cols else "''"
            task_expr = "COALESCE(task_id, '')" if "task_id" in cols else "''"
            ack_clause = "AND COALESCE(missed_acknowledged, 0) = 0" if "missed_acknowledged" in cols else ""

            c.execute(
                f"SELECT id, title, scheduled_time, recurrence, {goal_expr}, {task_expr} "
                f"FROM pulses WHERE status='pending'"
            )
            for _pid, title, sched_str, recurrence, goal_id, _task_id in c.fetchall():
                try:
                    sched = datetime.fromisoformat(sched_str)
                    if sched.tzinfo is not None:
                        sched = sched.astimezone().replace(tzinfo=None)
                except Exception:
                    continue
                delta = (now - sched).total_seconds()
                if recurrence == "none" and delta > 900:
                    continue
                if recurrence != "none" and delta > 900:
                    while sched <= now:
                        sched += timedelta(days=7 if recurrence == "weekly" else (30 if recurrence == "monthly" else 1))
                state["total_pending"] += 1
                if state["next_any_pulse"] is None or sched < state["next_any_pulse"][0]:
                    state["next_any_pulse"] = (sched, str(title or "Scheduled pulse"))
                g_id = str(goal_id or "").strip()
                if g_id:
                    prev_dt = state["pending_by_goal"].get(g_id)
                    if prev_dt is None or sched < prev_dt:
                        state["pending_by_goal"][g_id] = sched

            c.execute(
                f"SELECT id, title, scheduled_time, {goal_expr}, {task_expr} "
                f"FROM pulses WHERE status='missed' {ack_clause}"
            )
            missed = []
            for p_id, title, sched_str, goal_id, task_id in c.fetchall():
                try:
                    sched = datetime.fromisoformat(sched_str)
                    if sched.tzinfo is not None:
                        sched = sched.astimezone().replace(tzinfo=None)
                except Exception:
                    continue
                if sched >= missed_cutoff:
                    missed.append({
                        "id": p_id,
                        "title": str(title or "Missed pulse"),
                        "scheduled_dt": sched,
                        "goal_id": str(goal_id or "").strip(),
                        "task_id": str(task_id or "").strip(),
                    })
            missed.sort(key=lambda m: (m["scheduled_dt"], m["id"]), reverse=True)
            state["missed_pulses"] = missed
        except Exception:
            return state
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        return state

    def _schedule_linked_pulse(
        self,
        scheduled_iso: str,
        goal_id: str,
        task_id: str,
        title: str,
        context: str,
    ) -> int:
        """Creates a once-off goal/task-linked pulse in the agent's pulses.db."""
        traj_file, _ = self._get_trajectory_paths()
        agent_dir = os.path.dirname(traj_file)
        os.makedirs(agent_dir, exist_ok=True)
        db_path = os.path.join(agent_dir, "pulses.db")
        conn = sqlite3.connect(db_path)
        try:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS pulses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT,
                    context TEXT,
                    scheduled_time TEXT,
                    recurrence TEXT,
                    status TEXT,
                    has_run BOOLEAN DEFAULT 0,
                    created_at TEXT,
                    pulse_type TEXT DEFAULT 'standard',
                    goal_id TEXT DEFAULT '',
                    task_id TEXT DEFAULT '',
                    missed_acknowledged BOOLEAN DEFAULT 0
                )
            ''')
            cols = {row[1] for row in conn.execute("PRAGMA table_info(pulses)").fetchall()}
            for col, col_def in (
                ("goal_id", "TEXT DEFAULT ''"),
                ("task_id", "TEXT DEFAULT ''"),
                ("missed_acknowledged", "BOOLEAN DEFAULT 0"),
            ):
                if col not in cols:
                    try:
                        conn.execute(f"ALTER TABLE pulses ADD COLUMN {col} {col_def}")
                    except Exception:
                        pass
            c = conn.cursor()
            c.execute(
                '''
                INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at, goal_id, task_id, missed_acknowledged)
                VALUES (?, ?, ?, 'none', 'pending', 0, ?, ?, ?, 0)
                ''',
                (
                    title,
                    context,
                    scheduled_iso,
                    datetime.now().isoformat(),
                    str(goal_id or "").strip(),
                    str(task_id or "").strip(),
                ),
            )
            conn.commit()
            pulse_id = int(c.lastrowid)
        finally:
            conn.close()

        pe = getattr(self.orchestrator, "pulse_engine", None) if self.orchestrator is not None else None
        if pe is not None and hasattr(pe, "notify_external_pulse") and callable(pe.notify_external_pulse):
            try:
                pe.notify_external_pulse()
            except Exception:
                pass
        return pulse_id

    @staticmethod
    def _bump_parent_goal_progress(
        data: Dict[str, Any],
        parent_goal_id: str,
        now_iso: str,
        note: Optional[str] = None,
    ) -> None:
        if not parent_goal_id:
            return
        note_clean = str(note).strip() if note is not None else ""
        for tier in ("short_term", "medium_term", "long_term"):
            for asp in data.get("aspirations", {}).get(tier, []):
                if asp.get("id") == parent_goal_id:
                    asp["last_progress_at"] = now_iso
                    asp["updated_at"] = now_iso
                    if note_clean:
                        asp["progress_note"] = note_clean
                    return

    def _get_base_structure(self) -> Dict[str, Any]:
        # 'aspirations' is the legacy on-disk JSON key storing user/agent-facing Trajectory 'Goals'.
        return {
            "last_reflection": {
                "timestamp": _utc_now_iso(),
                "summary": "None",
                "perceived_state": "Unknown"
            },
            "aspirations": {
                "short_term": [],
                "medium_term": [],
                "long_term": []
            },
            "tasks": []
        }

    def _ensure_file_exists(self):
        traj_file, _ = self._get_trajectory_paths()
        if not os.path.exists(traj_file):
            now = _utc_now_iso()
            goal_id = f"goal_{uuid.uuid4().hex[:6]}"
            default_data = self._get_base_structure()
            default_data["last_reflection"]["summary"] = "System initialized. I need to hit the ground running."
            default_data["last_reflection"]["perceived_state"] = "Proactive"
            default_data["aspirations"]["short_term"].append({
                "id": goal_id,
                "description": "Understand the user's primary goals and how I can fit into their workflow.",
                "status": "active",
                "created_at": now,
                "priority": 1,
                "why": "Establish foundational Sphere 2 partnership and mutual understanding.",
                "sphere_level": 2
            })
            default_data["tasks"].append({
                "id": f"tsk_{uuid.uuid4().hex[:6]}",
                "aspiration_id": goal_id,  # legacy on-disk field name for parent goal_id
                "description": "Proactively communicate with the user to discover their immediate needs and map out our shared goals.",
                "status": "pending",
                "created_at": now,
                "depends_on": []
            })
            atomic_json_write(traj_file, default_data)
            try:
                self._get_trajectory_manager()._sync_to_db(default_data)
            except Exception:
                pass

    def _deep_merge(self, dict1: Dict[str, Any], dict2: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively merge dict2 into dict1."""
        for k, v in dict2.items():
            if k in dict1 and isinstance(dict1[k], dict) and isinstance(v, dict):
                self._deep_merge(dict1[k], v)
            else:
                dict1[k] = v
        return dict1

    def _load_data(self) -> Dict[str, Any]:
        """Loads trajectory state via TrajectoryManager (corrupt JSON -> quarantine + SQLite recovery)."""
        tm = self._get_trajectory_manager()
        loaded = tm.load_data()
        merged = self._deep_merge(self._get_base_structure(), loaded)

        # Only back-fill missing structural keys (e.g. last_reflection); never persist after a
        # degraded read, so a transient failure can never overwrite healthy state with defaults.
        if merged != loaded and not getattr(tm, "read_degraded", False):
            try:
                tm.save_data(merged)
            except Exception:
                pass
        return merged

    def _save_data(self, data: Dict[str, Any]):
        self._get_trajectory_manager().save_data(data)

    def _archive_aspiration(self, asp: Dict[str, Any], tier: str):
        _, arch_file = self._get_trajectory_paths()
        archive = []
        if os.path.exists(arch_file):
            try:
                with open(arch_file, 'r', encoding='utf-8') as f:
                    archive = json.load(f)
            except Exception:
                archive = []

        asp['archived_at'] = _utc_now_iso()
        asp['tier'] = tier
        archive.append(asp)
        atomic_json_write(arch_file, archive)

    def _archive_task(self, task: Dict[str, Any]):
        _, arch_file = self._get_trajectory_paths()
        archive = []
        if os.path.exists(arch_file):
            try:
                with open(arch_file, 'r', encoding='utf-8') as f:
                    archive = json.load(f)
            except Exception:
                archive = []

        task['archived_at'] = _utc_now_iso()
        task['type'] = 'task'
        archive.append(task)
        atomic_json_write(arch_file, archive)

    def execute(self, command: str, *args, **kwargs) -> str:
        if args and isinstance(args[0], dict):
            merged_kw = dict(args[0])
            merged_kw.update(kwargs)
            kwargs = merged_kw
        clean_kwargs = {k: v for k, v in kwargs.items() if not k.startswith("_")}
        if command == "get_bearings":
            return self._get_bearings(**clean_kwargs)
        elif command == "reflect_and_update_state":
            return self._reflect_and_update_state(**clean_kwargs)
        elif command in ("manage_goals", "manage_aspirations"):
            # 'manage_aspirations' retained as a hidden backward-compatible alias for restored sessions/callers.
            return self._manage_goals(**clean_kwargs)
        elif command == "manage_tasks":
            return self._manage_tasks(**clean_kwargs)
        return f"Unknown command: {command}"

    def _format_time_elapsed(self, iso_str: str) -> str:
        if not iso_str:
            return "Unknown"
        try:
            dt = datetime.fromisoformat(iso_str)
            if dt.tzinfo is not None:
                dt = dt.astimezone().replace(tzinfo=None)
            days = (datetime.now() - dt).days
            if days <= 0:
                return "Today"
            elif days == 1:
                return "1 day ago"
            return f"{days} days ago"
        except Exception:
            return "Unknown"

    def _format_compact_age(self, iso_str: str) -> str:
        if not iso_str:
            return "Unknown"
        try:
            dt = datetime.fromisoformat(iso_str)
            if dt.tzinfo is not None:
                dt = dt.astimezone().replace(tzinfo=None)
            days = (datetime.now() - dt).days
            if days <= 0:
                return "Today"
            return f"{days}d ago"
        except Exception:
            return "Unknown"

    def _get_bearings(self, **kwargs) -> str:
        try:
            from core.config_manager import ConfigManager
            cfg = getattr(self.orchestrator, 'config_manager', None) if self.orchestrator else None
            if not cfg:
                cfg = ConfigManager()
            user_name = cfg.get("user-full-name", "") or "System Administrator"
            user_phone = cfg.get("user-phone-number", "") or "Not configured"
            user_email = cfg.get("user-email", "") or "Not configured"
            user_details_text = f"--- User Details ---\nName: {user_name}\nPhone: {user_phone}\nEmail: {user_email}\n"
        except Exception as e:
            user_details_text = f"--- User Details ---\n(Could not load User Details: {e})\n"

        mp = None
        try:
            from core.mempalace_manager import MemPalaceManager
            mp = getattr(self.orchestrator, 'mempalace_manager', None) if self.orchestrator else None
            if not isinstance(mp, MemPalaceManager):
                mp = MemPalaceManager(agent_id=self._get_agent_id())
        except Exception:
            mp = None

        data = self._load_data()

        # Read Somatic State & Low-Token Mode for Sphere 1 Horizon Guard
        somatic_state_text = ""
        try:
            traj_file, _ = self._get_trajectory_paths()
            agent_dir = os.path.dirname(traj_file)
            state_path = os.path.join(agent_dir, "somatic_state.json")
            session_tokens = 0
            token_limit = 400000
            percent = None
            somatic: Dict[str, Any] = {}
            has_somatic_file = os.path.exists(state_path)

            if has_somatic_file:
                with open(state_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, dict):
                        somatic = loaded
                if "fatigue" in somatic and isinstance(somatic["fatigue"], (int, float)) and not isinstance(somatic["fatigue"], bool):
                    raw_f = float(somatic["fatigue"])
                    percent = raw_f * 100.0 if raw_f <= 1.0 else raw_f
                    session_tokens = int(somatic.get("session_fatigue_tokens", int((percent / 100.0) * token_limit)))
                else:
                    session_tokens = int(somatic.get("session_fatigue_tokens", somatic.get("current_task_weight", 0)))
                    token_limit = int(somatic.get("token_limit", somatic.get("max_weight", 400000)))
                    percent = (session_tokens / token_limit) * 100.0 if token_limit else 0.0

            # Also check orchestrator fatigue if explicitly provided as a number
            if percent is None and self.orchestrator is not None:
                orch_fatigue = None
                if hasattr(self.orchestrator, "get_fatigue") and callable(self.orchestrator.get_fatigue):
                    try:
                        val = self.orchestrator.get_fatigue()
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            orch_fatigue = float(val)
                    except Exception:
                        pass
                if orch_fatigue is None and hasattr(self.orchestrator, "fatigue"):
                    val = getattr(self.orchestrator, "fatigue", None)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        orch_fatigue = float(val)
                if orch_fatigue is not None:
                    percent = orch_fatigue * 100.0 if orch_fatigue <= 1.0 else orch_fatigue
                    session_tokens = int((percent / 100.0) * token_limit)

            # Extract wake duration, episode/message count, and deferred latch
            session_started_at = somatic.get("session_started_at")
            if session_started_at is None and self.orchestrator is not None:
                cand = getattr(self.orchestrator, "session_started_at", None)
                if isinstance(cand, (int, float)) and not isinstance(cand, bool):
                    session_started_at = float(cand)
            episodes_since_sleep = somatic.get("episodes_since_sleep")
            if episodes_since_sleep is None and self.orchestrator is not None:
                cand_ep = getattr(self.orchestrator, "session_episodes", 0)
                if isinstance(cand_ep, int) and not isinstance(cand_ep, bool):
                    episodes_since_sleep = cand_ep
            episodes_val = int(episodes_since_sleep) if isinstance(episodes_since_sleep, (int, float)) and not isinstance(episodes_since_sleep, bool) else 0

            raw_msgs = somatic.get("raw_messages")
            if raw_msgs is None and self.orchestrator is not None and hasattr(self.orchestrator, "get_session_raw_message_count"):
                try:
                    cand_m = self.orchestrator.get_session_raw_message_count()
                    if isinstance(cand_m, int) and not isinstance(cand_m, bool):
                        raw_msgs = cand_m
                except Exception:
                    pass
            raw_msgs_val = int(raw_msgs) if isinstance(raw_msgs, (int, float)) and not isinstance(raw_msgs, bool) else 0

            sleep_latch = somatic.get("sleep_latch")
            if sleep_latch is None and self.orchestrator is not None:
                cand_l = getattr(self.orchestrator, "_sleep_latch", None)
                if isinstance(cand_l, dict):
                    sleep_latch = cand_l

            next_pulse = self._get_next_pending_pulse(agent_dir)

            is_low_token = False
            try:
                from core.settings_manager import SettingsManager
                sm = SettingsManager(agent_id=self._get_agent_id())
                is_low_token = bool(sm.get("core.low_token_mode", False) or sm.get("core.low-token-mode", False))
            except Exception:
                pass

            if percent is not None or is_low_token or episodes_val > 0 or next_pulse is not None:
                eff_percent = percent if percent is not None else 0.0
                if eff_percent >= 90:
                    state_desc = "Critical (Near Absolute Limit - Must End Cognition & Sleep)"
                elif eff_percent >= 50:
                    state_desc = "High (Fatigued - Consider Deferring Work via Scheduled Pulses)"
                elif eff_percent >= 25:
                    state_desc = "Moderate (Noticeable Fatigue Accumulating)"
                else:
                    state_desc = "Low (Refreshed & Energetic)"

                wake_str = self._format_compact_duration(time.time() - float(session_started_at)) if isinstance(session_started_at, (int, float)) and not isinstance(session_started_at, bool) and session_started_at > 0 else "0m"
                if isinstance(sleep_latch, dict) and sleep_latch.get("after_idle_minutes"):
                    latch_str = f"armed ({float(sleep_latch['after_idle_minutes']):g}m idle)"
                else:
                    latch_str = "none"

                if next_pulse is not None:
                    np_dt, np_title = next_pulse
                    runway_s = max(0.0, (np_dt - datetime.now()).total_seconds())
                    runway_line = f"Next scheduled pulse: {np_title} in {self._format_compact_duration(runway_s)}"
                else:
                    runway_line = "Next scheduled pulse: None scheduled"

                somatic_lines = [
                    "--- Somatic (Physiological) Feedback ---",
                    f"Fatigue: {session_tokens:,}/{token_limit:,} tokens ({eff_percent:.1f}%)",
                    f"Current State: {state_desc}",
                    f"Waking session: {wake_str} | {episodes_val} episodes ({raw_msgs_val} msgs) since last sleep | Sleep latch: {latch_str}",
                    runway_line,
                ]
                if eff_percent >= 50.0 or is_low_token:
                    somatic_lines.append(
                        "Sphere 1 Horizon Guard: Elevated cognitive load — resist short-term box-ticking "
                        "('the YOLO trap'); prioritise S1 integrity and S2 horizons over outer-sphere volume."
                    )
                somatic_state_text = "\n" + "\n".join(somatic_lines) + "\n"
        except Exception:
            pass

        # Multi-Dimensional Digital Interoception breakdown (Step 05 — full 6-dimension + neutral cadence + sleep sync)
        interoception_text = ""
        try:
            from core.interoception import (
                DEFAULT_GOAL_STALL_DAYS,
                DEFAULT_PRED_ERROR_MAX_AGE_DAYS,
                DEFAULT_STALE_STM_HOURS,
                collect_pulse_momentum_snapshot,
                compute_decay_delta_dimension,
                compute_epistemic_tension_dimension,
                compute_household_budget_dimension,
                compute_instrument_health_dimension,
                compute_relational_cadence,
                compute_stagnation_dimension,
                compute_token_fatigue_dimension,
                derive_last_relational_turn_utc,
                format_bearings_interoception_block,
            )

            sm_ic = None
            try:
                cand_sm = getattr(self.orchestrator, "settings_manager", None) if self.orchestrator is not None else None
                from core.settings_manager import SettingsManager
                if isinstance(cand_sm, SettingsManager):
                    sm_ic = cand_sm
                else:
                    sm_ic = SettingsManager(agent_id=self._get_agent_id())
            except Exception:
                sm_ic = None

            intero_enabled = bool(sm_ic.get("core.interoception.enabled", True)) if sm_ic is not None else True
            if intero_enabled:
                signals: Optional[Dict[str, Any]] = None
                if self.orchestrator is not None and hasattr(self.orchestrator, "collect_interoception_state"):
                    try:
                        cand_sig = self.orchestrator.collect_interoception_state(turn_kind="user")
                        if isinstance(cand_sig, dict) and isinstance(cand_sig.get("dimensions"), dict):
                            signals = cand_sig
                    except Exception:
                        signals = None

                if signals is None:
                    # Standalone / file-backed computation so Trajectory_get_bearings works with or without live orchestrator
                    traj_file_ic, _ = self._get_trajectory_paths()
                    agent_dir_ic = os.path.dirname(traj_file_ic)
                    state_path_ic = os.path.join(agent_dir_ic, "somatic_state.json")
                    disk_somatic: Dict[str, Any] = {}
                    if os.path.isfile(state_path_ic):
                        try:
                            with open(state_path_ic, "r", encoding="utf-8") as fh:
                                loaded_s = json.load(fh)
                            if isinstance(loaded_s, dict):
                                disk_somatic = loaded_s
                        except Exception:
                            disk_somatic = {}

                    sess_tok_ic = int(disk_somatic.get("session_fatigue_tokens", 0) or 0)
                    tok_lim_ic = int(disk_somatic.get("token_usage_limit", disk_somatic.get("token_limit", 400000)) or 400000)
                    burn_vel_ic = 0.0
                    disk_dims = disk_somatic.get("dimensions") if isinstance(disk_somatic.get("dimensions"), dict) else {}
                    if isinstance(disk_dims.get("token_fatigue"), dict):
                        burn_vel_ic = float(disk_dims["token_fatigue"].get("burn_velocity_tok_per_turn", 0.0) or 0.0)
                    fat_override_ic = None
                    if "fatigue" in disk_somatic and isinstance(disk_somatic["fatigue"], (int, float)) and not isinstance(disk_somatic["fatigue"], bool):
                        raw_fv = float(disk_somatic["fatigue"])
                        fat_override_ic = raw_fv if raw_fv <= 1.0 else (raw_fv / 100.0)
                    dim_fat = compute_token_fatigue_dimension(
                        session_tokens=sess_tok_ic,
                        token_limit=tok_lim_ic,
                        burn_velocity_tok_per_turn=burn_vel_ic,
                        fatigue_ratio_override=fat_override_ic,
                    )

                    mirrors_ic: Dict[str, Any] = {}
                    stm_ic: List[Dict[str, Any]] = []
                    raw_decay_ic = None
                    open_contra_ic = 0
                    if mp is not None:
                        try:
                            if hasattr(mp, "_load_mirrors"):
                                mirrors_ic = mp._load_mirrors() or {}
                        except Exception:
                            mirrors_ic = {}
                        try:
                            if hasattr(mp, "_load_short_term_memories"):
                                stm_ic = mp._load_short_term_memories() or []
                        except Exception:
                            stm_ic = []
                        try:
                            if hasattr(mp, "get_last_decay_delta"):
                                d_obj = mp.get_last_decay_delta()
                                raw_decay_ic = d_obj.to_dict() if hasattr(d_obj, "to_dict") else (d_obj if isinstance(d_obj, dict) else None)
                        except Exception:
                            raw_decay_ic = None
                        try:
                            if hasattr(mp, "count_open_contradictions"):
                                open_contra_ic = int(mp.count_open_contradictions() or 0)
                        except Exception:
                            open_contra_ic = 0
                    if raw_decay_ic is None and isinstance(disk_somatic.get("last_decay_delta"), dict):
                        raw_decay_ic = disk_somatic["last_decay_delta"]

                    raw_pe_age_ic = (
                        sm_ic.get("core.interoception.pred_error_max_age_days", DEFAULT_PRED_ERROR_MAX_AGE_DAYS)
                        if sm_ic is not None
                        else DEFAULT_PRED_ERROR_MAX_AGE_DAYS
                    )
                    try:
                        pe_max_age_ic = float(
                            DEFAULT_PRED_ERROR_MAX_AGE_DAYS if raw_pe_age_ic is None else raw_pe_age_ic
                        )
                    except (TypeError, ValueError):
                        pe_max_age_ic = DEFAULT_PRED_ERROR_MAX_AGE_DAYS
                    dim_tens = compute_epistemic_tension_dimension(
                        mirrors=mirrors_ic if isinstance(mirrors_ic, dict) else {},
                        open_graph_contradictions=open_contra_ic,
                        pred_error_max_age_days=pe_max_age_ic,
                    )
                    dim_dec, last_dec_blk = compute_decay_delta_dimension(raw_decay_ic)

                    stale_h_ic = float(sm_ic.get("core.interoception.stale_stm_hours", DEFAULT_STALE_STM_HOURS) or DEFAULT_STALE_STM_HOURS) if sm_ic is not None else DEFAULT_STALE_STM_HOURS
                    dup_cmds_ic = int(getattr(self.orchestrator, "duplicate_command_count", 0) or 0) if self.orchestrator is not None else 0
                    if dup_cmds_ic == 0 and isinstance(disk_dims.get("stagnation_pressure"), dict):
                        dup_cmds_ic = int(disk_dims["stagnation_pressure"].get("dup_cmds", 0) or 0)
                    pulse_momentum_ic = collect_pulse_momentum_snapshot(
                        os.path.join(agent_dir_ic, "pulses.db")
                    )
                    raw_stall_ic = (
                        sm_ic.get("core.trajectory.stall_days", DEFAULT_GOAL_STALL_DAYS)
                        if sm_ic is not None
                        else DEFAULT_GOAL_STALL_DAYS
                    )
                    try:
                        stall_days_ic = float(
                            DEFAULT_GOAL_STALL_DAYS if raw_stall_ic is None else raw_stall_ic
                        )
                    except (TypeError, ValueError):
                        stall_days_ic = DEFAULT_GOAL_STALL_DAYS
                    dim_stag = compute_stagnation_dimension(
                        duplicate_command_count=dup_cmds_ic,
                        trajectory_data=data,
                        short_term_memories=stm_ic if isinstance(stm_ic, list) else [],
                        stale_stm_hours=stale_h_ic,
                        pulse_momentum=pulse_momentum_ic,
                        stall_days_default=stall_days_ic,
                    )

                    if isinstance(disk_dims.get("instrument_health"), dict):
                        dim_inst = compute_instrument_health_dimension(disk_dims["instrument_health"])
                    else:
                        dim_inst = compute_instrument_health_dimension({})

                    token_usage_ic: Dict[str, Any] = {}
                    tel_path = os.path.join(agent_dir_ic, "telemetry.db")
                    if os.path.isfile(tel_path):
                        try:
                            from core.telemetry_store import TelemetryStore
                            ts_ic = TelemetryStore(agent_id=self._get_agent_id() or "default", db_path=tel_path)
                            token_usage_ic = ts_ic.get_rolling_token_usage()
                        except Exception:
                            token_usage_ic = {}
                    d_cap_ic = int(sm_ic.get("core.budget.rolling_daily_token_cap", 0) or 0) if sm_ic is not None else 0
                    w_cap_ic = int(sm_ic.get("core.budget.rolling_weekly_token_cap", 0) or 0) if sm_ic is not None else 0
                    exp_post_ic = sm_ic.get("core.budget.posture", None) if sm_ic is not None else None
                    dim_bud = compute_household_budget_dimension(
                        token_usage=token_usage_ic,
                        rolling_daily_token_cap=d_cap_ic,
                        rolling_weekly_token_cap=w_cap_ic,
                        explicit_posture_override=str(exp_post_ic) if exp_post_ic else None,
                    )

                    cad_disk = disk_somatic.get("cadence") if isinstance(disk_somatic.get("cadence"), dict) else {}
                    last_rel_ic = cad_disk.get("last_relational_turn_utc")
                    if not last_rel_ic:
                        last_rel_ic = derive_last_relational_turn_utc(
                            mirrors=mirrors_ic if isinstance(mirrors_ic, dict) else {},
                            chat_history_db_path=os.path.join(agent_dir_ic, "chat_history.db"),
                        )
                    streak_ic = int(cad_disk.get("solitary_pulse_streak", 0) or 0)
                    cad_info = compute_relational_cadence(
                        last_relational_turn_utc=last_rel_ic,
                        solitary_pulse_streak=streak_ic,
                    )

                    sleep_sync_ic = disk_somatic.get("sleep_cycle") if isinstance(disk_somatic.get("sleep_cycle"), dict) else {}
                    if not sleep_sync_ic:
                        qh_start_ic = str(sm_ic.get("core.somatic.quiet-hours-start", "22:00") or "22:00") if sm_ic is not None else "22:00"
                        qh_end_ic = str(sm_ic.get("core.somatic.quiet-hours-end", "06:00") or "06:00") if sm_ic is not None else "06:00"
                        sleep_sync_ic = {
                            "pressure": float(disk_somatic.get("sleep_pressure", 0.0) or 0.0),
                            "in_quiet_hours": False,
                            "quiet_hours_window": f"{qh_start_ic}-{qh_end_ic}",
                            "sleep_latch": disk_somatic.get("sleep_latch"),
                            "idle_minutes": 0.0,
                        }

                    signals = {
                        "enabled": True,
                        "dimensions": {
                            "token_fatigue": dim_fat,
                            "epistemic_tension": dim_tens,
                            "decay_delta": dim_dec,
                            "stagnation_pressure": dim_stag,
                            "instrument_health": dim_inst,
                            "household_budget": dim_bud,
                        },
                        "relational_cadence": {
                            "hours_since_relational": cad_info["hours_since_relational"],
                            "solitary_pulse_streak": cad_info["solitary_pulse_streak"],
                        },
                        "last_decay_delta": last_dec_blk,
                        "sleep_cycle": sleep_sync_ic,
                        "custom_organ_signals": disk_somatic.get("custom_organ_signals") or {},
                    }

                rendered_ic = ""
                organ_host_ic = getattr(self.orchestrator, "organ_host", None) if self.orchestrator is not None else None
                if organ_host_ic is not None and hasattr(organ_host_ic, "format_interoception_bearings"):
                    try:
                        cand_ren = organ_host_ic.format_interoception_bearings(signals)
                        if isinstance(cand_ren, str) and cand_ren.strip():
                            rendered_ic = cand_ren
                    except Exception:
                        rendered_ic = ""
                if not rendered_ic:
                    rendered_ic = format_bearings_interoception_block(signals)
                if isinstance(rendered_ic, str) and rendered_ic.strip():
                    interoception_text = rendered_ic.strip()
        except Exception:
            interoception_text = ""

        # Step 07: Surface open dialectical tensions concisely inside Trajectory_get_bearings
        dialectical_tensions_text = ""
        try:
            if mp is not None and hasattr(mp, "get_graph_tensions"):
                dial_enabled = True
                dial_min_w = 0.40
                try:
                    morpho_cfg = getattr(mp, "_morpho_settings", None) or {}
                    dial_enabled = bool(morpho_cfg.get("dialectical_surfacing_enabled", True))
                    dial_min_w = float(morpho_cfg.get("dialectical_min_weight", 0.40) or 0.40)
                except Exception:
                    pass
                if dial_enabled:
                    from engrams.organs.dialectical_memory_lens.engram.organ import (
                        format_bearings_dialectical_block,
                    )
                    tensions_payload = mp.get_graph_tensions(limit=5)
                    rendered_dial = format_bearings_dialectical_block(
                        tensions_payload,
                        limit=5,
                        min_weight=dial_min_w,
                    )
                    if rendered_dial:
                        dialectical_tensions_text = rendered_dial.strip()
        except Exception:
            dialectical_tensions_text = ""

        # Step 09: Concise read-only Living Inquiries summary ONLY when active inquiries exist (0 noise when empty)
        inquiries_text = ""
        try:
            inq_enabled_b = True
            try:
                from core.settings_manager import SettingsManager
                sm_b = getattr(self.orchestrator, "settings_manager", None) if self.orchestrator is not None else None
                if not isinstance(sm_b, SettingsManager):
                    sm_b = SettingsManager(agent_id=self._get_agent_id())
                inq_enabled_b = bool(sm_b.get("core.inquiry.enabled", True))
            except Exception:
                inq_enabled_b = True
            if inq_enabled_b:
                traj_file_inq, _ = self._get_trajectory_paths()
                agent_dir_inq = os.path.dirname(traj_file_inq)
                if (
                    os.path.exists(os.path.join(agent_dir_inq, "inquiries.json"))
                    or os.path.exists(os.path.join(agent_dir_inq, "inquiries.db"))
                ):
                    from core.inquiry_ledger import InquiryLedgerManager
                    from engrams.organs.aporetic_inquiry.engram.organ import (
                        format_bearings_inquiries_block,
                    )
                    ledger_b = (
                        self.orchestrator.get_inquiry_ledger()
                        if (self.orchestrator is not None and hasattr(self.orchestrator, "get_inquiry_ledger"))
                        else InquiryLedgerManager(agent_id=self._get_agent_id(), data_dir=agent_dir_inq)
                    )
                    active_inqs_b = ledger_b.get_active_anchors(limit=6)
                    if active_inqs_b:
                        tel_b = ledger_b.get_telemetry_summary()
                        inquiries_text = format_bearings_inquiries_block(
                            active_inqs_b,
                            ethics_open_count=int(tel_b.get("ethics_open_count", 0) or 0),
                            limit=3,
                        ).strip()
        except Exception:
            inquiries_text = ""

        now = datetime.now().astimezone()
        tz_str = f" ({now.tzname()})" if now.tzname() else ""
        datetime_str = f"{now.strftime('%A, %Y-%m-%d %H:%M:%S')}{tz_str}"

        lines = ["=== THE AGENT'S CURRENT BEARING ==="]
        lines.append(f"Current Date & Time: {datetime_str}\n")
        if user_details_text:
            lines.append(user_details_text.strip())
            lines.append("")
        if somatic_state_text:
            lines.append(somatic_state_text.strip())
            lines.append("")
        if interoception_text:
            lines.append(interoception_text)
            lines.append("")
        if dialectical_tensions_text:
            lines.append(dialectical_tensions_text)
            lines.append("")
        if inquiries_text:
            lines.append(inquiries_text)
            lines.append("")
        lines.append(
            "(S1/S2 Mirrors are in your wake memory block; outer spheres via MemPalace_search / MemPalace_recall.)"
        )
        lines.append("")

        lines.append(
            f"Last Reflection: {data['last_reflection']['timestamp']}")
        lines.append(f"State: {data['last_reflection']['perceived_state']}")
        lines.append(f"Summary: {data['last_reflection']['summary']}")

        traj_file_cp, _ = self._get_trajectory_paths()
        pulse_cockpit = self._read_pulse_cockpit_state(os.path.dirname(traj_file_cp))
        pending_by_goal: Dict[str, datetime] = pulse_cockpit["pending_by_goal"]
        total_pending: int = pulse_cockpit["total_pending"]
        next_any_pulse = pulse_cockpit["next_any_pulse"]
        missed_pulses = pulse_cockpit["missed_pulses"]

        active_short_term = [
            a for a in data["aspirations"].get("short_term", [])
            if str(a.get("status", "active") or "active").lower() == "active"
        ]
        active_short_term.sort(key=lambda x: x.get("priority", 999))

        lines.append("\n--- Focus Cockpit ---")
        if active_short_term:
            for asp in active_short_term[:2]:
                g_id = asp["id"]
                desc = str(asp.get("description", "") or "").strip()
                desc_short = (desc[:80] + "...") if len(desc) > 83 else desc
                prog_age = self._format_compact_age(
                    asp.get("last_progress_at") or asp.get("updated_at") or asp.get("created_at")
                )
                if g_id in pending_by_goal:
                    pulse_status = f"[POWERED: next pulse {pending_by_goal[g_id].strftime('%Y-%m-%d %H:%M')}]"
                elif total_pending == 0:
                    pulse_status = "UNPOWERED (no pulse scheduled)"
                else:
                    next_gen = (
                        f"; next general pulse {next_any_pulse[0].strftime('%Y-%m-%d %H:%M')}"
                        if next_any_pulse is not None
                        else ""
                    )
                    pulse_status = f"UNPOWERED (no goal-linked pulse{next_gen})"
                lines.append(
                    f"  - {g_id}: {desc_short} | {pulse_status} | last progress: {prog_age}"
                )
        else:
            lines.append("  No active short-term goals.")

        if missed_pulses:
            lines.append("  Unacknowledged Missed Pulses (last 72h):")
            for m in missed_pulses[:3]:
                g_suffix = f" [goal:{m['goal_id']}]" if m["goal_id"] else ""
                lines.append(
                    f"    - [{m['id']}] {m['scheduled_dt'].strftime('%Y-%m-%d %H:%M')} | {m['title']}{g_suffix}"
                )
            lines.append(
                "    Hint: reschedule with PulseTool_update_pulse (action='snooze') or dismiss (action='acknowledge_missed')."
            )

        lines.append("\n-- Goals & Tasks (Ordered by Priority) --")
        tasks = data.get("tasks", [])
        task_dict = {t["id"]: t for t in tasks}
        tasks_by_asp = {}
        for t in tasks:
            # 'aspiration_id' on disk corresponds to agent-facing 'goal_id'.
            tasks_by_asp.setdefault(t.get("aspiration_id"), []).append(t)

        for tier in ["short_term", "medium_term", "long_term"]:
            lines.append(f"[{tier.upper()}]:")
            aspirations = data["aspirations"].get(tier, [])
            aspirations.sort(key=lambda x: x.get('priority', 999))
            if not aspirations:
                lines.append("  None.")
            for asp in aspirations:
                created = self._format_time_elapsed(asp.get("created_at"))
                last_prog = self._format_time_elapsed(
                    asp.get("last_progress_at") or asp.get("updated_at") or asp.get("created_at")
                )
                asp_tasks = tasks_by_asp.get(asp['id'], [])
                active_asp_tasks = [
                    t for t in asp_tasks if t.get("status") != "completed"]
                goal_status = str(asp.get("status", "active") or "active").lower()
                orphan_warning = (
                    " (WARNING: Orphaned Goal. No active tasks exist to advance this. Add tasks or delete it.)"
                    if (goal_status == "active" and not active_asp_tasks)
                    else ""
                )
                power_tag = ""
                if tier == "short_term" and goal_status == "active":
                    if asp["id"] in pending_by_goal:
                        power_tag = f" [POWERED: {pending_by_goal[asp['id']].strftime('%Y-%m-%d %H:%M')}]"
                    else:
                        power_tag = " [UNPOWERED]"
                sphere_lvl = asp.get("sphere_level", 1) or 1
                why_text = str(asp.get("why", "") or "").strip()
                wake_cond = str(asp.get("wake_condition", "") or "").strip()
                prog_note = str(asp.get("progress_note", "") or "").strip()

                lines.append(
                    f"  {asp.get('priority', '-')}. [S{sphere_lvl}] ID: {asp['id']} | Status: {asp['status']} | Created: {created} | Last progress: {last_prog}{power_tag}{orphan_warning} | {asp['description']}")
                if goal_status in ("waiting", "parked") and wake_cond:
                    lines.append(f"    WAKE CONDITION: {wake_cond}")
                if prog_note:
                    lines.append(f"    Progress Note: {prog_note}")
                if why_text:
                    lines.append(f"    WHY / TO WHOM: {why_text}")

                # Render coupled morphological setpoint anchor snippets if linked
                if mp is not None and getattr(mp, "morpho_layer", None) is not None:
                    try:
                        sp = mp.morpho_layer.get_setpoint(asp["id"])
                        if sp:
                            linked_ids = list(dict.fromkeys(
                                (sp.get("explicit_drawers") or []) + (sp.get("target_drawers") or [])
                            ))
                            for did in linked_ids[:2]:
                                snippet = ""
                                try:
                                    rec_res = mp.get_memory_record(did, offset=0, limit=120)
                                    if getattr(rec_res, "success", False) and getattr(rec_res, "record", None):
                                        snippet = rec_res.record.content.strip().replace("\n", " ")
                                except Exception:
                                    snippet = ""
                                if snippet:
                                    lines.append(f"    -> Coupled Anchor [{did}]: {snippet}")
                                else:
                                    lines.append(f"    -> Coupled Anchor [{did}]")
                    except Exception:
                        pass

                if not asp_tasks:
                    lines.append("    (No tasks plotted for this goal)")
                else:
                    for task in asp_tasks:
                        task_created = self._format_time_elapsed(
                            task.get("created_at"))
                        deps = task.get("depends_on", [])
                        blocked_by = [d for d in deps if d in task_dict]
                        status_display = task['status']
                        if blocked_by:
                            status_display += f" (BLOCKED BY: {', '.join(blocked_by)})"

                        deferral_count = task.get("deferral_count", 0)
                        deferral_warning = " (WARNING: Repeatedly deferred. Consider breaking this down or removing it.)" if deferral_count >= 3 else ""
                        raw_desc = str(task.get("description", "") or "")
                        display_desc = (
                            raw_desc[:MAX_TASK_DESCRIPTION_CHARS - 3]
                            + "... [legacy verbose task; condense & move notes to artifact_path]"
                            if len(raw_desc) > MAX_TASK_DESCRIPTION_CHARS
                            else raw_desc
                        )
                        lines.append(
                            f"    -> Task {task['id']} | Status: {status_display} | Created: {task_created}{deferral_warning} | {display_desc}")
                        task_why = str(task.get("why", "") or "").strip()
                        if task_why:
                            lines.append(f"      WHY: {task_why}")
                        task_artifact = str(task.get("artifact_path", "") or "").strip()
                        if task_artifact:
                            lines.append(f"      Artifact: {task_artifact}")
                        task_prog_note = str(task.get("progress_note", "") or "").strip()
                        if task_prog_note:
                            lines.append(f"      Progress: {task_prog_note}")

        all_asp_ids = {a['id'] for tier in ["short_term", "medium_term",
                                            "long_term"] for a in data["aspirations"].get(tier, [])}
        orphaned = [t for t in tasks if t.get(
            "aspiration_id") not in all_asp_ids]
        if orphaned:
            lines.append("\n[ORPHANED TASKS]:")
            for task in orphaned:
                task_created = self._format_time_elapsed(
                    task.get("created_at"))
                deps = task.get("depends_on", [])
                blocked_by = [d for d in deps if d in task_dict]
                status_display = task['status']
                if blocked_by:
                    status_display += f" (BLOCKED BY: {', '.join(blocked_by)})"
                raw_desc = str(task.get("description", "") or "")
                display_desc = (
                    raw_desc[:MAX_TASK_DESCRIPTION_CHARS - 3]
                    + "... [legacy verbose task; condense & move notes to artifact_path]"
                    if len(raw_desc) > MAX_TASK_DESCRIPTION_CHARS
                    else raw_desc
                )
                lines.append(
                    f"  Task {task['id']} (for unknown Goal: {task.get('aspiration_id')}) | Status: {status_display} | Created: {task_created} | {display_desc}")
                task_why = str(task.get("why", "") or "").strip()
                if task_why:
                    lines.append(f"    WHY: {task_why}")
                task_artifact = str(task.get("artifact_path", "") or "").strip()
                if task_artifact:
                    lines.append(f"    Artifact: {task_artifact}")

        lines.append("\n=== OPERATIONAL HINTS ===")
        lines.append(
            "- Operational Protocols: Follow your Layer 0 Soul Jar protocols across memory, Mirrors, and trajectory.")
        lines.append(
            "- Pacing: When fatigue rises or work spans sessions, schedule follow-ups via PulseTool_add_pulse.")
        lines.append(
            "- Milestones: Record completed goals in MemPalace (wing='default' facts; wing='sanctuary' reflections) and use short-term goals as milestones for longer horizons.")

        return "\n".join(lines)

    def _reflect_and_update_state(self, summary: str, perceived_state: str, **kwargs) -> str:
        data = self._load_data()
        data["last_reflection"] = {
            "timestamp": _utc_now_iso(),
            "summary": summary,
            "perceived_state": perceived_state
        }
        self._save_data(data)
        return "Success: Reflection state updated."

    def _update_priorities(self, aspirations: List[Dict[str, Any]], updated_asp: Dict[str, Any], new_priority: int) -> List[Dict[str, Any]]:
        remaining = [a for a in aspirations if a['id'] != updated_asp['id']]
        remaining.sort(key=lambda x: x.get('priority', 999))

        pos = max(0, new_priority - 1)
        remaining.insert(pos, updated_asp)

        for i, asp in enumerate(remaining):
            asp['priority'] = i + 1

        return remaining

    def _manage_aspirations(self, *args, **kwargs) -> str:
        """Backward-compatible forwarding alias for _manage_goals."""
        return self._manage_goals(*args, **kwargs)

    def _manage_goals(
        self,
        tier: str = None,
        action: str = None,
        description: str = None,
        goal_id: str = None,
        priority: int = None,
        why: str = None,
        sphere_level: int = None,
        status: str = None,
        wake_condition: str = None,
        stall_days: float = None,
        progress_note: str = None,
        horizon: str = None,
        operation: str = None,
        aspiration_id: str = None,
        **kwargs,
    ) -> str:
        tier = tier or horizon
        action = action or operation
        # Accept legacy 'aspiration_id' alongside primary 'goal_id'.
        goal_id = goal_id or aspiration_id
        if tier not in ["short_term", "medium_term", "long_term"]:
            return "Error: tier must be 'short_term', 'medium_term', or 'long_term'."

        from core.trajectory_manager import _clamp_sphere_level
        if sphere_level is not None:
            try:
                sphere_level = _clamp_sphere_level(sphere_level, default=1)
            except ValueError as ve:
                return f"Error: {ve}"

        status_clean: Optional[str] = None
        if status is not None and action in ("add", "update"):
            status_clean = str(status).strip().lower()
            if status_clean not in ("active", "waiting", "parked"):
                return "Error: status must be 'active', 'waiting', or 'parked'."

        parsed_stall_days: Optional[float] = None
        if stall_days is not None and action in ("add", "update"):
            if isinstance(stall_days, bool):
                return "Error: stall_days must be a positive number."
            try:
                f_stall = float(stall_days)
                if not math.isfinite(f_stall) or f_stall <= 0.0:
                    return "Error: stall_days must be a positive number."
                parsed_stall_days = f_stall
            except (ValueError, TypeError):
                return "Error: stall_days must be a positive number."

        data = self._load_data()
        # Note: Trajectory 'Goals' read/write under the legacy 'aspirations' key on disk.
        goals = data["aspirations"].get(tier, [])

        if action == "add":
            if not description:
                return "Error: description is required to add a goal."
            now_iso = _utc_now_iso()
            new_id = f"goal_{uuid.uuid4().hex[:6]}"
            new_goal = {
                "id": new_id,
                "description": description,
                "status": status_clean or "active",
                "created_at": now_iso,
                "updated_at": now_iso,
                "last_progress_at": now_iso,
                "why": str(why).strip() if why is not None else "",
                "sphere_level": sphere_level if sphere_level is not None else 1,
                "wake_condition": str(wake_condition).strip() if wake_condition is not None else "",
                "progress_note": str(progress_note).strip() if progress_note is not None else "",
                "stall_days": parsed_stall_days,
            }
            if priority is not None:
                goals = self._update_priorities(
                    goals, new_goal, priority)
            else:
                new_goal["priority"] = len(goals) + 1
                goals.append(new_goal)

            data["aspirations"][tier] = goals
            self._save_data(data)
            return f"Success: Goal added with ID {new_id}."

        elif action == "update":
            if not goal_id:
                return "Error: goal_id is required to update."
            target_goal = next(
                (a for a in goals if a["id"] == goal_id), None)
            if not target_goal:
                return f"Error: Goal {goal_id} not found in {tier}."

            now_iso = _utc_now_iso()
            prev_status = str(target_goal.get("status", "active") or "active").lower()
            target_goal["updated_at"] = now_iso
            made_progress = False

            if description:
                target_goal["description"] = description
                made_progress = True
            if why is not None:
                target_goal["why"] = str(why).strip()
            if sphere_level is not None:
                target_goal["sphere_level"] = sphere_level
            if status_clean is not None:
                target_goal["status"] = status_clean
                if status_clean == "active" and prev_status != "active":
                    made_progress = True
            if wake_condition is not None:
                target_goal["wake_condition"] = str(wake_condition).strip()
            if parsed_stall_days is not None:
                target_goal["stall_days"] = parsed_stall_days
            if progress_note is not None:
                target_goal["progress_note"] = str(progress_note).strip()
                made_progress = True

            if made_progress:
                target_goal["last_progress_at"] = now_iso

            if priority is not None:
                goals = self._update_priorities(
                    goals, target_goal, priority)

            data["aspirations"][tier] = goals
            self._save_data(data)
            return f"Success: Goal {goal_id} updated."

        elif action == "delete":
            if not goal_id:
                return "Error: goal_id is required to delete."
            original_len = len(goals)
            goals = [a for a in goals if a["id"] != goal_id]
            if len(goals) == original_len:
                return f"Error: Goal {goal_id} not found in {tier}."

            # Reshuffle
            for i, a in enumerate(goals):
                a['priority'] = i + 1
            data["aspirations"][tier] = goals

            # Also clean up any tasks associated with this goal (stored under legacy 'aspiration_id')
            tasks = data.get("tasks", [])
            data["tasks"] = [t for t in tasks if t.get("aspiration_id") != goal_id]

            self._save_data(data)
            return f"Success: Goal {goal_id} deleted."

        elif action == "complete":
            if not goal_id:
                return "Error: goal_id is required to complete."
            target_goal = next(
                (a for a in goals if a["id"] == goal_id), None)
            if not target_goal:
                return f"Error: Goal {goal_id} not found in {tier}."

            target_goal["status"] = "completed"
            self._archive_aspiration(target_goal, tier)

            goals = [a for a in goals if a["id"] != goal_id]
            for i, a in enumerate(goals):
                a['priority'] = i + 1
            data["aspirations"][tier] = goals

            # Update any non-completed tasks linked to this goal (legacy 'aspiration_id') to status="completed"
            tasks = data.get("tasks", [])
            for t in tasks:
                if t.get("aspiration_id") == goal_id and t.get("status") != "completed":
                    t["status"] = "completed"
            data["tasks"] = tasks

            self._save_data(data)
            if self.orchestrator and hasattr(self.orchestrator, "notify_milestone_completed"):
                try:
                    self.orchestrator.notify_milestone_completed(kind="goal", item_id=goal_id)
                except Exception:
                    pass
            return f"Success: Goal {goal_id} marked as completed and archived."

        return f"Error: Unknown action '{action}' for goals."

    def _manage_tasks(
        self,
        action: str,
        goal_id: str = None,
        task_id: str = None,
        description: str = None,
        status: str = None,
        depends_on: List[str] = None,
        why: str = None,
        artifact_path: str = None,
        aspiration_id: str = None,
        progress_note: str = None,
        next_pulse_at: str = None,
        pulse_title: str = None,
        pulse_context: str = None,
    ) -> str:
        # Accept legacy 'aspiration_id' alongside primary 'goal_id'.
        parent_goal_id = goal_id or aspiration_id
        if action in ("add", "update") and description is not None:
            desc_clean = str(description).strip()
            if len(desc_clean) > MAX_TASK_DESCRIPTION_CHARS:
                return (
                    f"Error: Task description exceeds {MAX_TASK_DESCRIPTION_CHARS} characters "
                    f"({len(desc_clean)} chars). Keep task descriptions concise and forward-looking "
                    f"(<= {MAX_TASK_DESCRIPTION_CHARS} chars), put teleological purpose in 'why', "
                    "and offload detailed audit logs, hashes, or notes to a Markdown file referenced via 'artifact_path'."
                )
        else:
            desc_clean = None

        normalized_pulse_at: Optional[str] = None
        if action in ("add", "update") and next_pulse_at is not None and str(next_pulse_at).strip():
            try:
                parsed_dt = datetime.fromisoformat(str(next_pulse_at).strip())
                if parsed_dt.tzinfo is not None:
                    normalized_pulse_at = parsed_dt.astimezone().replace(tzinfo=None).isoformat()
                else:
                    normalized_pulse_at = parsed_dt.isoformat()
            except (ValueError, TypeError):
                return "Error: next_pulse_at must be a valid ISO format string."

        data = self._load_data()
        tasks = data.get("tasks", [])

        if action == "add":
            if not parent_goal_id or not desc_clean:
                return "Error: goal_id and description are required to add a task."
            now_iso = _utc_now_iso()
            new_id = f"tsk_{uuid.uuid4().hex[:6]}"
            prog_note_clean = str(progress_note).strip() if progress_note is not None else ""
            new_task = {
                "id": new_id,
                # Legacy on-disk field name 'aspiration_id' stores the parent goal_id.
                "aspiration_id": parent_goal_id,
                "description": desc_clean,
                "status": "pending",
                "created_at": now_iso,
                "updated_at": now_iso,
                "last_progress_at": now_iso,
                "progress_note": prog_note_clean,
                "deferral_count": 0,
                "depends_on": depends_on or [],
                "why": str(why).strip() if why is not None else "",
                "artifact_path": str(artifact_path).strip() if artifact_path is not None else "",
            }
            tasks.append(new_task)
            data["tasks"] = tasks
            self._bump_parent_goal_progress(data, parent_goal_id, now_iso, note=progress_note)
            self._save_data(data)

            if normalized_pulse_at:
                p_title = (str(pulse_title).strip() if pulse_title and str(pulse_title).strip() else desc_clean[:80])
                p_context = (
                    str(pulse_context).strip()
                    if pulse_context and str(pulse_context).strip()
                    else (f"{desc_clean}\nProgress: {prog_note_clean}" if prog_note_clean else desc_clean)
                )
                pulse_id = self._schedule_linked_pulse(
                    scheduled_iso=normalized_pulse_at,
                    goal_id=parent_goal_id,
                    task_id=new_id,
                    title=p_title,
                    context=p_context,
                )
                return f"Success: Task added with ID {new_id} and scheduled pulse ID {pulse_id} for {normalized_pulse_at}."
            return f"Success: Task added with ID {new_id}."

        elif action == "update":
            if not task_id:
                return "Error: task_id is required to update."
            target = next((t for t in tasks if t["id"] == task_id), None)
            if not target:
                return f"Error: Task {task_id} not found."

            if (
                desc_clean is None
                and depends_on is None
                and why is None
                and artifact_path is None
                and progress_note is None
                and normalized_pulse_at is None
                and not status
            ):
                return (
                    f"Error: No fields provided to update for task {task_id}. "
                    "Provide at least one of description, status, depends_on, why, artifact_path, progress_note, or next_pulse_at."
                )

            now_iso = _utc_now_iso()
            if desc_clean:
                target["description"] = desc_clean
            if depends_on is not None:
                target["depends_on"] = depends_on
            if why is not None:
                target["why"] = str(why).strip()
            if artifact_path is not None:
                target["artifact_path"] = str(artifact_path).strip()
            if progress_note is not None:
                target["progress_note"] = str(progress_note).strip()

            target["updated_at"] = now_iso
            target["last_progress_at"] = now_iso
            linked_goal_id = str(target.get("aspiration_id") or parent_goal_id or "").strip()
            self._bump_parent_goal_progress(data, linked_goal_id, now_iso, note=progress_note)

            if status:
                target["status"] = status
                if status == "completed":
                    self._archive_task(target)
                    # Archive and remove from active tasks
                    tasks = [t for t in tasks if t["id"] != task_id]
                    data["tasks"] = tasks
                    self._save_data(data)
                    if self.orchestrator and hasattr(self.orchestrator, "notify_milestone_completed"):
                        try:
                            self.orchestrator.notify_milestone_completed(kind="task", item_id=task_id)
                        except Exception:
                            pass
                    if normalized_pulse_at:
                        t_desc = str(target.get("description") or "").strip()
                        t_note = str(target.get("progress_note") or "").strip()
                        p_title = (str(pulse_title).strip() if pulse_title and str(pulse_title).strip() else t_desc[:80])
                        p_context = (
                            str(pulse_context).strip()
                            if pulse_context and str(pulse_context).strip()
                            else (f"{t_desc}\nProgress: {t_note}" if t_note else t_desc)
                        )
                        pulse_id = self._schedule_linked_pulse(
                            scheduled_iso=normalized_pulse_at,
                            goal_id=linked_goal_id,
                            task_id=task_id,
                            title=p_title,
                            context=p_context,
                        )
                        return f"Success: Task {task_id} completed and archived and scheduled pulse ID {pulse_id} for {normalized_pulse_at}."
                    return f"Success: Task {task_id} completed and archived."

            data["tasks"] = tasks
            self._save_data(data)

            if normalized_pulse_at:
                t_desc = str(target.get("description") or "").strip()
                t_note = str(target.get("progress_note") or "").strip()
                p_title = (str(pulse_title).strip() if pulse_title and str(pulse_title).strip() else t_desc[:80])
                p_context = (
                    str(pulse_context).strip()
                    if pulse_context and str(pulse_context).strip()
                    else (f"{t_desc}\nProgress: {t_note}" if t_note else t_desc)
                )
                pulse_id = self._schedule_linked_pulse(
                    scheduled_iso=normalized_pulse_at,
                    goal_id=linked_goal_id,
                    task_id=task_id,
                    title=p_title,
                    context=p_context,
                )
                return f"Success: Task {task_id} updated and scheduled pulse ID {pulse_id} for {normalized_pulse_at}."
            return f"Success: Task {task_id} updated."

        elif action == "complete":
            if not task_id:
                return "Error: task_id is required to complete."
            target = next((t for t in tasks if t["id"] == task_id), None)
            if not target:
                return f"Error: Task {task_id} not found."

            now_iso = _utc_now_iso()
            target["status"] = "completed"
            target["updated_at"] = now_iso
            target["last_progress_at"] = now_iso
            if progress_note is not None:
                target["progress_note"] = str(progress_note).strip()
            linked_goal_id = str(target.get("aspiration_id") or parent_goal_id or "").strip()
            self._bump_parent_goal_progress(data, linked_goal_id, now_iso, note=progress_note)
            self._archive_task(target)
            tasks = [t for t in tasks if t["id"] != task_id]
            data["tasks"] = tasks
            self._save_data(data)
            if self.orchestrator and hasattr(self.orchestrator, "notify_milestone_completed"):
                try:
                    self.orchestrator.notify_milestone_completed(kind="task", item_id=task_id)
                except Exception:
                    pass
            return f"Success: Task {task_id} completed and archived."

        elif action == "delete":
            if not task_id:
                return "Error: task_id is required to delete."
            original_len = len(tasks)
            tasks = [t for t in tasks if t["id"] != task_id]
            if len(tasks) == original_len:
                return f"Error: Task {task_id} not found."
            data["tasks"] = tasks
            self._save_data(data)
            return f"Success: Task {task_id} deleted."

        return f"Error: Unknown action '{action}' for tasks."

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "Trajectory_get_bearings",
                "description": "Read date/time, user details, fatigue/Horizon Guard, Mirrors, goals, anchors, and tasks.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {}
                }
            },
            {
                "name": "Trajectory_reflect_and_update_state",
                "description": "Record reflection summary and perceived state.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "summary": {
                            "type": "STRING",
                            "description": "Focus summary."
                        },
                        "perceived_state": {
                            "type": "STRING",
                            "description": "State label."
                        }
                    },
                    "required": ["summary", "perceived_state"]
                }
            },
            {
                "name": "Trajectory_manage_goals",
                "description": "Manage goals anchored to sphere_level (1..10) and 'why' (complete archives).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "tier": {
                            "type": "STRING",
                            "description": "'short_term'|'medium_term'|'long_term'."
                        },
                        "action": {
                            "type": "STRING",
                            "description": "'add'|'update'|'delete'|'complete'."
                        },
                        "description": {
                            "type": "STRING",
                            "description": "Text ('add'/'update')."
                        },
                        "goal_id": {
                            "type": "STRING",
                            "description": "ID ('update'/'delete'/'complete')."
                        },
                        "priority": {
                            "type": "INTEGER",
                            "description": "1-based rank."
                        },
                        "why": {
                            "type": "STRING",
                            "description": "Why/to whom it matters."
                        },
                        "sphere_level": {
                            "type": "INTEGER",
                            "description": "1 (Self)..10 (Universal) (default 1)."
                        },
                        "status": {
                            "type": "STRING",
                            "description": "'active'|'waiting'|'parked'."
                        },
                        "wake_condition": {
                            "type": "STRING",
                            "description": "Resume condition (waiting/parked)."
                        },
                        "stall_days": {
                            "type": "NUMBER",
                            "description": "Stall threshold (days)."
                        }
                    },
                    "required": ["tier", "action"]
                }
            },
            {
                "name": "Trajectory_manage_tasks",
                "description": "Manage tasks under a goal (completed tasks archive).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "action": {
                            "type": "STRING",
                            "description": "'add'|'update'|'complete'|'delete'."
                        },
                        "goal_id": {
                            "type": "STRING",
                            "description": "Goal ID ('add')."
                        },
                        "task_id": {
                            "type": "STRING",
                            "description": "Task ID ('update'/'complete'/'delete')."
                        },
                        "description": {
                            "type": "STRING",
                            "description": "<= 280 chars ('add'); long notes go to artifact_path."
                        },
                        "status": {
                            "type": "STRING",
                            "description": "'pending'|'in_progress'|'completed'."
                        },
                        "depends_on": {
                            "type": "ARRAY",
                            "items": {
                                "type": "STRING"
                            },
                            "description": "Blocking Task IDs."
                        },
                        "why": {
                            "type": "STRING",
                            "description": "Purpose."
                        },
                        "artifact_path": {
                            "type": "STRING",
                            "description": "Detail/log file path."
                        },
                        "progress_note": {
                            "type": "STRING",
                            "description": "Progress note."
                        },
                        "next_pulse_at": {
                            "type": "STRING",
                            "description": "ISO time for linked pulse."
                        },
                        "pulse_title": {
                            "type": "STRING",
                            "description": "Linked pulse title."
                        },
                        "pulse_context": {
                            "type": "STRING",
                            "description": "Linked pulse context."
                        }
                    },
                    "required": ["action"]
                }
            }
        ]
