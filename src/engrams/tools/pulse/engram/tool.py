import sqlite3
import os
import calendar
from datetime import datetime, timedelta
from typing import List, Dict, Any
from core.cerebrum import Tool


class PulseTool(Tool):
    name = "Pulse"
    icon = "🫀"
    color = "#673AB7"
    async_commands = []
    sleep_exempt = True
    required_capabilities = ('pulse_emit',)
    description = "Allows you to manage your own Autonomy Pulses (your scheduled tasks and routines)."
    commands = ["add_pulse", "update_pulse", "view_agenda"]

    def __init__(self, orchestrator=None):
        super().__init__(orchestrator)

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "PulseTool_add_pulse",
                "description": "Schedule an Autonomy Pulse.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "title": {
                            "type": "STRING",
                            "description": "Brief title."
                        },
                        "context": {
                            "type": "STRING",
                            "description": "Trigger instructions."
                        },
                        "scheduled_time": {
                            "type": "STRING",
                            "description": "ISO time (e.g. '2026-06-23T15:00:00')."
                        },
                        "recurrence": {
                            "type": "STRING",
                            "description": "'none'|'daily'|'weekly'|'monthly'."
                        },
                        "goal_id": {
                            "type": "STRING",
                            "description": "Linked goal ID."
                        },
                        "task_id": {
                            "type": "STRING",
                            "description": "Linked task ID."
                        }
                    },
                    "required": ["title", "context", "scheduled_time", "recurrence"]
                }
            },
            {
                "name": "PulseTool_update_pulse",
                "description": "Update, link, or acknowledge a pulse.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "pulse_id": {
                            "type": "INTEGER",
                            "description": "Pulse ID."
                        },
                        "action": {
                            "type": "STRING",
                            "description": "'complete'|'cancel'|'snooze'|'delete'|'link'|'acknowledge_missed'."
                        },
                        "new_time": {
                            "type": "STRING",
                            "description": "ISO time ('snooze')."
                        },
                        "goal_id": {
                            "type": "STRING",
                            "description": "Goal ID ('link'; '' clears)."
                        },
                        "task_id": {
                            "type": "STRING",
                            "description": "Task ID ('link'; '' clears)."
                        }
                    },
                    "required": ["pulse_id", "action"]
                }
            },
            {
                "name": "PulseTool_view_agenda",
                "description": "List upcoming scheduled pulses.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "days_ahead": {
                            "type": "INTEGER",
                            "description": "Days ahead (default 7)."
                        }
                    }
                }
            }
        ]

    def _get_db(self):
        from config import paths
        agent_id = self.orchestrator.agent_id if self.orchestrator else None
        db_dir = paths.get_base_dir_for(agent_id)
        os.makedirs(db_dir, exist_ok=True)
        db_path = os.path.join(db_dir, "pulses.db")
        conn = sqlite3.connect(db_path)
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
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(pulses)").fetchall()
        }
        for col, col_def in (
            ("goal_id", "TEXT DEFAULT ''"),
            ("task_id", "TEXT DEFAULT ''"),
            ("missed_acknowledged", "BOOLEAN DEFAULT 0"),
        ):
            if col not in existing_cols:
                try:
                    conn.execute(f"ALTER TABLE pulses ADD COLUMN {col} {col_def}")
                except Exception:
                    pass
        return conn

    def execute(self, command: str, *args, **kwargs) -> str:
        clean_kwargs = {k: v for k, v in kwargs.items() if not k.startswith("_")}
        if command == "add_pulse":
            return self._add_pulse(**clean_kwargs)
        elif command in ["update_pulse", "manage_pulse"]:
            return self._update_pulse(**clean_kwargs)
        elif command == "view_agenda":
            return self._view_agenda(**clean_kwargs)
        return f"Unknown command: {command}"

    def _add_pulse(
        self,
        title: str,
        context: str,
        scheduled_time: str,
        recurrence: str,
        goal_id: str = "",
        task_id: str = "",
        **kwargs,
    ) -> str:
        try:
            parsed_dt = datetime.fromisoformat(scheduled_time)
            if parsed_dt.tzinfo is not None:
                scheduled_time = parsed_dt.astimezone().replace(tzinfo=None).isoformat()
        except ValueError:
            return "Error: scheduled_time must be a valid ISO format string."

        if recurrence not in ['none', 'daily', 'weekly', 'monthly']:
            return "Error: recurrence must be one of 'none', 'daily', 'weekly', 'monthly'."

        goal_id_clean = str(goal_id or "").strip()
        task_id_clean = str(task_id or "").strip()

        conn = self._get_db()
        try:
            c = conn.cursor()
            c.execute('''
                INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at, goal_id, task_id, missed_acknowledged)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            ''', (title, context, scheduled_time, recurrence, "pending", 0, datetime.now().isoformat(), goal_id_clean, task_id_clean))
            conn.commit()
            pulse_id = c.lastrowid
        finally:
            conn.close()

        return f"Success: Pulse '{title}' scheduled with ID {pulse_id}."

    def _update_pulse(
        self,
        pulse_id: int,
        action: str,
        new_time: str = None,
        goal_id: str = None,
        task_id: str = None,
    ) -> str:
        if action not in ['complete', 'cancel', 'snooze', 'delete', 'link', 'acknowledge_missed']:
            return "Error: action must be 'complete', 'cancel', 'snooze', 'delete', 'link', or 'acknowledge_missed'."

        if action == 'snooze' and not new_time:
            return "Error: new_time is required when snoozing."

        if action == 'link' and goal_id is None and task_id is None:
            return "Error: Provide at least one of goal_id or task_id when linking."

        linked_goal_id = ""
        linked_task_id = ""
        conn = self._get_db()
        try:
            c = conn.cursor()

            c.execute("SELECT recurrence, COALESCE(goal_id, ''), COALESCE(task_id, '') FROM pulses WHERE id = ?", (pulse_id,))
            row = c.fetchone()
            if not row:
                return f"Error: Pulse ID {pulse_id} not found."

            recurrence, linked_goal_id, linked_task_id = row[0], str(row[1] or "").strip(), str(row[2] or "").strip()

            if action == 'delete':
                if recurrence == 'none':
                    c.execute(
                        'UPDATE pulses SET status="deleted", missed_acknowledged=1 WHERE id=?', (pulse_id,))
                    cutoff = (datetime.now() - timedelta(days=30)).isoformat()
                    c.execute(
                        'DELETE FROM pulses WHERE status="deleted" AND scheduled_time < ?', (cutoff,))
                    msg = f"Success: Once-off Pulse ID {pulse_id} flagged as deleted."
                else:
                    c.execute('DELETE FROM pulses WHERE id=?', (pulse_id,))
                    msg = f"Success: Recurring Pulse ID {pulse_id} permanently removed."
            elif action == 'snooze':
                try:
                    parsed_dt = datetime.fromisoformat(new_time)
                    if parsed_dt.tzinfo is not None:
                        new_time = parsed_dt.astimezone().replace(tzinfo=None).isoformat()
                except ValueError:
                    return "Error: new_time must be a valid ISO format string."
                c.execute(
                    'UPDATE pulses SET scheduled_time=?, status="pending", has_run=0, missed_acknowledged=0 WHERE id=?',
                    (new_time, pulse_id),
                )
                msg = f"Success: Pulse ID {pulse_id} snoozed to {new_time}."
            elif action == 'link':
                new_goal_id = linked_goal_id if goal_id is None else str(goal_id).strip()
                new_task_id = linked_task_id if task_id is None else str(task_id).strip()
                c.execute(
                    'UPDATE pulses SET goal_id=?, task_id=? WHERE id=?',
                    (new_goal_id, new_task_id, pulse_id),
                )
                link_suffix = self._format_link_suffix(new_goal_id, new_task_id).strip()
                if link_suffix:
                    msg = f"Success: Pulse ID {pulse_id} linked to {link_suffix}."
                else:
                    msg = f"Success: Pulse ID {pulse_id} unlinked from Trajectory goals/tasks."
            elif action == 'acknowledge_missed':
                c.execute('UPDATE pulses SET missed_acknowledged=1 WHERE id=?', (pulse_id,))
                msg = f"Success: Missed Pulse ID {pulse_id} acknowledged."
            elif action in ['cancel', 'cancelled']:
                c.execute('UPDATE pulses SET status="cancelled", missed_acknowledged=1 WHERE id=?',
                          (pulse_id,))
                msg = f"Success: Pulse ID {pulse_id} marked as cancelled."
            else:
                # complete
                c.execute('UPDATE pulses SET status=?, missed_acknowledged=1 WHERE id=?',
                          (action, pulse_id))
                msg = f"Success: Pulse ID {pulse_id} marked as {action}."

            conn.commit()
        finally:
            conn.close()

        if action == 'snooze' and (linked_goal_id or linked_task_id):
            try:
                from core.trajectory_manager import TrajectoryManager
                agent_id = self.orchestrator.agent_id if self.orchestrator else None
                TrajectoryManager(agent_id=agent_id).increment_deferral_for_link(
                    goal_id=linked_goal_id,
                    task_id=linked_task_id,
                )
            except Exception:
                pass

        return msg

    _manage_pulse = _update_pulse

    @staticmethod
    def _next_recurrence_dt(dt: datetime, recurrence: str, target_day: int) -> datetime:
        if recurrence == 'daily':
            return dt + timedelta(days=1)
        elif recurrence == 'weekly':
            return dt + timedelta(days=7)
        elif recurrence == 'monthly':
            month = dt.month % 12 + 1
            year = dt.year + (dt.month // 12)
            max_days = calendar.monthrange(year, month)[1]
            d = min(target_day, max_days)
            return dt.replace(year=year, month=month, day=d)
        else:
            return dt + timedelta(days=1)

    @staticmethod
    def _format_link_suffix(goal_id: str, task_id: str) -> str:
        parts = []
        if goal_id:
            parts.append(f"[goal:{goal_id}]")
        if task_id:
            parts.append(f"[task:{task_id}]")
        return (" " + " ".join(parts)) if parts else ""

    def _view_agenda(self, days_ahead: int = 7, include_missed: bool = False, **kwargs) -> str:
        try:
            days_ahead = int(days_ahead)
        except (ValueError, TypeError):
            days_ahead = 7

        now = datetime.now()
        end_date = now + timedelta(days=days_ahead)
        missed_cutoff = now - timedelta(hours=72)

        conn = self._get_db()
        try:
            c = conn.cursor()
            c.execute('''
                SELECT id, title, scheduled_time, recurrence, status,
                       COALESCE(goal_id, ''), COALESCE(task_id, '')
                FROM pulses 
                WHERE status NOT IN ('deleted', 'missed', 'cancel', 'cancelled') AND scheduled_time <= ?
                ORDER BY scheduled_time ASC
            ''', (end_date.isoformat(),))
            rows = c.fetchall()

            c.execute('''
                SELECT id, title, scheduled_time, COALESCE(goal_id, ''), COALESCE(task_id, '')
                FROM pulses
                WHERE status = 'missed' AND COALESCE(missed_acknowledged, 0) = 0
                ORDER BY scheduled_time DESC
            ''')
            missed_rows = c.fetchall()
        finally:
            conn.close()

        items = []
        for row in rows:
            p_id, title, sched, rec, status, goal_id, task_id = row
            goal_id = str(goal_id or "").strip()
            task_id = str(task_id or "").strip()
            try:
                dt = datetime.fromisoformat(sched)
                if dt.tzinfo is not None:
                    dt = dt.astimezone().replace(tzinfo=None)
            except Exception:
                continue

            if rec == 'none':
                if (status == 'pending' and dt <= end_date) or (status in ('completed', 'complete') and now - timedelta(minutes=15) <= dt <= end_date):
                    items.append((dt, p_id, title, status, rec, goal_id, task_id))
            else:
                if status != 'pending':
                    continue

                target_day = dt.day
                curr = dt

                # If curr is in the past, advance it toward the horizon
                while curr < now - timedelta(minutes=15) and curr < end_date:
                    next_curr = self._next_recurrence_dt(curr, rec, target_day)
                    if next_curr <= curr:
                        break
                    curr = next_curr

                # Project occurrences up to end_date
                counter = 0
                while curr <= end_date and counter < 1000:
                    if curr >= now - timedelta(minutes=15) or curr == dt:
                        items.append((curr, p_id, title, status, rec, goal_id, task_id))
                    next_curr = self._next_recurrence_dt(curr, rec, target_day)
                    if next_curr <= curr:
                        break
                    curr = next_curr
                    counter += 1

        missed_items = []
        for m_row in missed_rows:
            m_id, m_title, m_sched, m_goal_id, m_task_id = m_row
            m_goal_id = str(m_goal_id or "").strip()
            m_task_id = str(m_task_id or "").strip()
            # Keep unlinked missed pulses out of default agenda to preserve existing clean-agenda
            # contract (e.g. test_view_agenda_filters_cancelled_and_missed_pulses); surface all
            # goal/task-linked unacknowledged missed pulses automatically, or all when include_missed=True.
            if not include_missed and not (m_goal_id or m_task_id):
                continue
            try:
                m_dt = datetime.fromisoformat(m_sched)
                if m_dt.tzinfo is not None:
                    m_dt = m_dt.astimezone().replace(tzinfo=None)
            except Exception:
                continue
            if m_dt >= missed_cutoff:
                missed_items.append((m_dt, m_id, m_title, m_goal_id, m_task_id))

        missed_items.sort(key=lambda x: (x[0], x[1]), reverse=True)

        if not items:
            agenda = [f"Your agenda is clear for the next {days_ahead} days."]
        else:
            # Chronological sort: by occurrence datetime, then pulse ID
            items.sort(key=lambda x: (x[0], x[1]))

            agenda = [f"Upcoming Agenda (Next {days_ahead} days):"]
            for dt, p_id, title, status, rec, goal_id, task_id in items:
                sched_display = dt.strftime("%Y-%m-%d %H:%M")
                rec_str = f" (Repeats: {rec})" if rec != 'none' else ""
                link_str = self._format_link_suffix(goal_id, task_id)
                agenda.append(
                    f"[{p_id}] {sched_display} | {title} | Status: {status}{rec_str}{link_str}")

        if missed_items:
            agenda.append("")
            agenda.append("Unacknowledged Missed Pulses (last 72h):")
            for m_dt, m_id, m_title, m_goal_id, m_task_id in missed_items:
                sched_display = m_dt.strftime("%Y-%m-%d %H:%M")
                link_str = self._format_link_suffix(m_goal_id, m_task_id)
                agenda.append(f"[{m_id}] {sched_display} | {m_title} | Status: missed{link_str}")

        return "\n".join(agenda)
