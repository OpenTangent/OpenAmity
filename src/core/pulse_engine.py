import time
import threading
import logging
import sqlite3
import os
import re
import calendar
import email.utils
import weakref
from datetime import datetime, timedelta
from typing import Optional, Tuple
from .events import Signal
try:
    from core.settings_manager import SettingsManager
    from core.address_book import AddressBookManager
    from core.whatsapp_daemon import (
        WHATSAPP_NON_MESSAGE_TYPES,
        WHATSAPP_REVOKE_SUBTYPES,
        extract_whatsapp_stanza_id,
    )
except ImportError:
    from .settings_manager import SettingsManager
    from .address_book import AddressBookManager
    from .whatsapp_daemon import (
        WHATSAPP_NON_MESSAGE_TYPES,
        WHATSAPP_REVOKE_SUBTYPES,
        extract_whatsapp_stanza_id,
    )

from config import paths


class PulseEngine:
    _live_instances: "weakref.WeakSet[PulseEngine]" = weakref.WeakSet()

    def __init__(self, orchestrator):
        PulseEngine._live_instances.add(self)
        self.trigger_pulse = Signal()
        self.orchestrator = orchestrator
        self.agent_id = getattr(orchestrator, 'agent_id', None)

        self.db_path = os.path.join(
            paths.get_base_dir_for(self.agent_id), "pulses.db")

        if hasattr(orchestrator, 'settings_manager') and orchestrator.settings_manager:
            self.settings_manager = orchestrator.settings_manager
        else:
            self.settings_manager = SettingsManager(agent_id=self.agent_id)
        self.address_book_manager = AddressBookManager(agent_id=self.agent_id)
        self.last_interaction_time = time.time()
        self._last_unpause_time = 0.0
        self._prev_wall_time = time.time()
        self._prev_mono_time = time.monotonic()

        if hasattr(self.orchestrator, 'on_paused_state_changed'):
            try:
                self.orchestrator.on_paused_state_changed.connect(
                    lambda is_paused: self.notify_paused() if is_paused else self.notify_unpaused())
            except Exception:
                pass

        self.init_db()

        # WhatsApp state
        self._wa_lock = threading.Lock()
        self._wa_extra_delay = 0.0
        self._wa_last_pulse_time = 0.0
        self.whatsapp_timer = None
        self.pending_whatsapp_senders = set()
        self._pending_whatsapp_messages = []
        self._pending_whatsapp_chats = set()
        self._wa_has_untracked_pending = False
        self.whatsapp_visible_unread_checker = None

        # Email auto-pulse state
        self._email_lock = threading.Lock()
        self._email_extra_delay = 0.0
        self._email_last_pulse_time = 0.0
        self.email_timer = None
        self._pending_email_messages = []
        self._email_has_untracked_pending = False
        self.email_unread_checker = None

        # Wakeup event for instant trigger
        self._wakeup_event = threading.Event()

        # Timer for time-based checking
        self.is_running = True
        self.schedule_thread = threading.Thread(
            target=self._schedule_loop, daemon=True)
        self.schedule_thread.start()

    def notify_paused(self):
        self.cancel_pending_whatsapp_pulse()
        self.cancel_pending_email_pulse()

    def notify_unpaused(self):
        self._last_unpause_time = time.time()
        self.notify_external_pulse()

    def notify_external_pulse(self):
        """Notifies the background schedule loop of an injected pulse for immediate evaluation."""
        self._wakeup_event.set()

    @property
    def last_pulse_time(self):
        return self._wa_last_pulse_time

    @last_pulse_time.setter
    def last_pulse_time(self, val):
        self._wa_last_pulse_time = float(val or 0.0)

    @property
    def pending_whatsapp_sender(self):
        if not self.pending_whatsapp_senders:
            return None
        return ", ".join(sorted(self.pending_whatsapp_senders))

    @pending_whatsapp_sender.setter
    def pending_whatsapp_sender(self, val):
        if val is None:
            self.pending_whatsapp_senders.clear()
        else:
            self.pending_whatsapp_senders = {val}

    def reset_whatsapp_slowdown(self):
        """Resets the cumulative WhatsApp buffer delay back to 0.0."""
        with self._wa_lock:
            self._wa_extra_delay = 0.0
            self._wa_last_pulse_time = 0.0
            logging.debug("PulseEngine: WhatsApp cumulative slow-down reset to 0.")

    def _clear_pending_whatsapp_batch_locked(self):
        self._pending_whatsapp_messages.clear()
        self._pending_whatsapp_chats.clear()
        self._wa_has_untracked_pending = False

    def cancel_pending_whatsapp_pulse(self):
        """Cancels any pending WhatsApp pulse debounce timer and clears queued WhatsApp items."""
        with self._wa_lock:
            if self.whatsapp_timer:
                self.whatsapp_timer.cancel()
                self.whatsapp_timer = None
            self._clear_pending_whatsapp_batch_locked()

    def _clear_pending_email_batch_locked(self):
        self._pending_email_messages.clear()
        self._email_has_untracked_pending = False

    def cancel_pending_email_pulse(self):
        """Cancels any pending email pulse debounce timer and clears queued email items."""
        with self._email_lock:
            if self.email_timer:
                self.email_timer.cancel()
                self.email_timer = None
            self._clear_pending_email_batch_locked()

    def reset_email_slowdown(self, cancel_if_disabled: bool = False):
        """Resets the cumulative Email buffer delay back to 0.0 (and optionally cancels pending timer if disabled)."""
        with self._email_lock:
            self._email_extra_delay = 0.0
            self._email_last_pulse_time = 0.0
            if cancel_if_disabled:
                email_cfg = self.settings_manager.get("core.auto-pulse.email", {}) or {}
                pulse_all = bool(email_cfg.get("pulse-all-emails", False))
                whitelist = [
                    str(w).strip()
                    for w in (email_cfg.get("whitelist") or [])
                    if str(w or "").strip()
                ]
                email_enabled = bool(self.settings_manager.get("core.tools.email", False))
                if not email_enabled or (not pulse_all and not whitelist):
                    if self.email_timer:
                        self.email_timer.cancel()
                        self.email_timer = None
                    self._clear_pending_email_batch_locked()
            logging.debug("PulseEngine: Email cumulative slow-down reset to 0.")

    def stop(self):
        self.is_running = False
        self._wakeup_event.set()
        PulseEngine._live_instances.discard(self)
        with self._wa_lock:
            if self.whatsapp_timer:
                self.whatsapp_timer.cancel()
                self.whatsapp_timer = None
            self._clear_pending_whatsapp_batch_locked()
        with self._email_lock:
            if self.email_timer:
                self.email_timer.cancel()
                self.email_timer = None
            self._clear_pending_email_batch_locked()

    def _schedule_loop(self):
        from core.logger_config import agent_id_var
        agent_id_var.set(self.agent_id)
        # Do an immediate check on boot (with a slight delay to let UI load),
        # using _wakeup_event so stop() exits immediately without sleeping 1s.
        if self._wakeup_event.wait(timeout=5.0):
            self._wakeup_event.clear()
        if not self.is_running:
            return
        try:
            self.check_pulses()
        except Exception as e:
            logging.error(f"PulseEngine: Error in check_pulses: {e}", exc_info=True)

        while self.is_running:
            self._wakeup_event.wait(timeout=60)
            self._wakeup_event.clear()
            if not self.is_running:
                return
            try:
                self.detect_suspend_resume()
                self.check_pulses()
            except Exception as e:
                logging.error(f"PulseEngine: Error in check_pulses: {e}", exc_info=True)

    def get_db_connection(self):
        return sqlite3.connect(self.db_path)

    def init_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = self.get_db_connection()
        c = conn.cursor()

        c.execute('''
            CREATE TABLE IF NOT EXISTS pulses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT,
                context TEXT,
                scheduled_time TEXT,
                recurrence TEXT,
                status TEXT,
                has_run BOOLEAN DEFAULT 0,
                created_at TEXT,
                pulse_type TEXT DEFAULT 'silent'
            )
        ''')

        c.execute(
            'CREATE INDEX IF NOT EXISTS idx_status_time ON pulses (status, scheduled_time)')

        c.execute('''
            CREATE TABLE IF NOT EXISTS pulse_meta (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        ''')

        self._migrate_db(c)

        # Check if initial lifecycle pulses have already been seeded
        c.execute("SELECT value FROM pulse_meta WHERE key = 'lifecycle_seeded'")
        meta_row = c.fetchone()
        already_seeded = (meta_row is not None and meta_row[0] == "1") or self.settings_manager.get("core.auto-pulse.seeded", False)

        c.execute('SELECT COUNT(*) FROM pulses')
        pulse_count = c.fetchone()[0]

        is_first_run = self.settings_manager.get("core.first-run", True)

        if not already_seeded:
            if pulse_count == 0 and is_first_run:
                logging.info(
                    "PulseEngine: Fresh agent detected. Migrating initial lifecycle pulses.")
                now = datetime.now()

                pulses_to_seed = [
                    (
                        "Morning Kickoff",
                        "Get the ball rolling. Think about what needs to be done today to advance your trajectory. Divide the work into manageable chunks and use the PulseTool to schedule targeted pulses for them. If you lack context on the user's goals, make it your priority to find out.",
                        now.replace(hour=9, minute=0, second=0, microsecond=0)
                    ),
                    (
                        "Mid-Day Check-In",
                        "Review your trajectory data and recent short-term memories. Ensure that your current goals and tasks are actively moving you towards your intended targets. Course-correct if you have drifted or gotten distracted.",
                        now.replace(hour=13, minute=0, second=0, microsecond=0)
                    ),
                    (
                        "Evening Reflection",
                        "Reflect on what has been achieved today. Critically evaluate not just what was done, but how you reasoned. Update your Trajectory reflection state and record any meaningful lessons. Crucially, use MemPalace_update_mirror across your Concentric Spheres of Consciousness (S1:Self, S2:Immediate, S3..S10) to update both subjective_view (how they perceive you) and perspective_cone (how they experience their own world, pressures, umwelt_horizon, epistemic_boundary, ripple_notes, and prediction_error_note).",
                        now.replace(hour=17, minute=0, second=0, microsecond=0)
                    )
                ]

                for title, context, sched in pulses_to_seed:
                    c.execute('''
                        INSERT INTO pulses (title, context, scheduled_time, recurrence, status, has_run, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    ''', (title, context, sched.isoformat(), "daily", "pending", 0, now.isoformat()))
            else:
                logging.info(
                    f"PulseEngine: Existing agent detected (pulses={pulse_count}, first_run={is_first_run}). Marking lifecycle as seeded without recreating pulses.")

            c.execute("INSERT OR REPLACE INTO pulse_meta (key, value) VALUES ('lifecycle_seeded', '1')")
            self.settings_manager.set("core.auto-pulse.seeded", True)
            self.settings_manager.save()

        conn.commit()
        conn.close()

    def _migrate_db(self, cursor):
        cursor.execute("PRAGMA table_info(pulses)")
        existing_columns = {info[1] for info in cursor.fetchall()}

        expected_columns = {
            "id": "INTEGER PRIMARY KEY AUTOINCREMENT",
            "title": "TEXT",
            "context": "TEXT",
            "scheduled_time": "TEXT",
            "recurrence": "TEXT",
            "status": "TEXT",
            "has_run": "BOOLEAN DEFAULT 0",
            "created_at": "TEXT",
            "pulse_type": "TEXT DEFAULT 'silent'"
        }

        for col, col_def in expected_columns.items():
            if col not in existing_columns:
                logging.info(
                    f"PulseEngine: Migrating DB, adding missing column '{col}'")
                try:
                    cursor.execute(
                        f"ALTER TABLE pulses ADD COLUMN {col} {col_def}")
                except Exception as e:
                    logging.error(
                        f"PulseEngine: Failed to add column '{col}': {e}")

    def user_interacted(self):
        self.last_interaction_time = time.time()

    def detect_suspend_resume(
        self,
        wall_now: Optional[float] = None,
        mono_now: Optional[float] = None,
        threshold_seconds: float = 1800.0,
    ) -> float:
        """Detects OS suspend/resume jumps via wall vs monotonic clock drift (zero Flatpak permissions)."""
        w_now = time.time() if wall_now is None else float(wall_now)
        m_now = time.monotonic() if mono_now is None else float(mono_now)
        prev_w = getattr(self, "_prev_wall_time", None)
        prev_m = getattr(self, "_prev_mono_time", None)
        if not isinstance(prev_w, (int, float)) or not isinstance(prev_m, (int, float)):
            self._prev_wall_time = w_now
            self._prev_mono_time = m_now
            return 0.0

        drift = (w_now - float(prev_w)) - (m_now - float(prev_m))
        self._prev_wall_time = w_now
        self._prev_mono_time = m_now

        if drift > threshold_seconds:
            orch = getattr(self, "orchestrator", None)
            if (
                orch is not None
                and not getattr(orch, "is_paused", False)
                and hasattr(orch, "has_unconsolidated_session")
                and callable(orch.has_unconsolidated_session)
                and orch.has_unconsolidated_session(min_episodes=1, min_messages=2) is True
                and hasattr(orch, "schedule_overnight_grace_sleep")
            ):
                mins = max(1, int(drift // 60))
                orch.schedule_overnight_grace_sleep(
                    grace_seconds=150.0,
                    reason=f"System resumed after {mins}m suspend",
                )
        return drift

    def get_next_pending_pulse(self, now: Optional[datetime] = None) -> Optional[Tuple[datetime, str]]:
        """Returns (scheduled_dt, title) for the soonest upcoming pending pulse, or None."""
        db_path = getattr(self, "db_path", None)
        if not db_path or not os.path.exists(db_path):
            return None
        ref_now = now or datetime.now()
        if ref_now.tzinfo is not None:
            ref_now = ref_now.astimezone().replace(tzinfo=None)
        conn = None
        soonest: Optional[Tuple[datetime, str]] = None
        try:
            conn = self.get_db_connection()
            c = conn.cursor()
            c.execute('SELECT title, scheduled_time, recurrence FROM pulses WHERE status="pending"')
            for title, sched_str, recurrence in c.fetchall():
                try:
                    sched = datetime.fromisoformat(sched_str)
                    if sched.tzinfo is not None:
                        sched = sched.astimezone().replace(tzinfo=None)
                except Exception:
                    continue
                delta = (ref_now - sched).total_seconds()
                if recurrence == "none":
                    if delta > 900:
                        continue
                    candidate = sched
                else:
                    if delta > 900:
                        candidate = self.calculate_next_recurrence(
                            sched, recurrence, ref_now, target_day=sched.day
                        )
                    else:
                        candidate = sched
                if soonest is None or candidate < soonest[0]:
                    soonest = (candidate, str(title or "Scheduled pulse"))
        except Exception:
            return None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        return soonest

    def _check_autonomic_sleep(
        self,
        now_ts: Optional[float] = None,
        now_dt: Optional[datetime] = None,
    ) -> bool:
        """Evaluates Two-Process sleep pressure, overnight grace, and deferred agent latches."""
        orch = getattr(self, "orchestrator", None)
        if orch is None:
            return False
        if not hasattr(orch, "can_auto_sleep_now") or not callable(orch.can_auto_sleep_now):
            return False

        now = time.time() if now_ts is None else float(now_ts)
        dt = now_dt or datetime.now()
        if orch.can_auto_sleep_now(now_ts=now, now_dt=dt) is not True:
            return False

        if not hasattr(orch, "compute_sleep_pressure") or not callable(orch.compute_sleep_pressure):
            return False
        info = orch.compute_sleep_pressure(now_ts=now, now_dt=dt)
        if not isinstance(info, dict):
            return False

        last_inter = float(getattr(self, "last_interaction_time", now) or now)
        idle_seconds = max(0.0, now - last_inter)
        fatigue = float(info.get("fatigue", 0.0) or 0.0)
        episodes = int(info.get("episodes", 0) or 0)
        raw_messages = int(info.get("raw_messages", 0) or 0)
        wake_hours = float(info.get("wake_hours", 0.0) or 0.0)
        ep_thresh = int(info.get("episodes_threshold", 20) or 20)
        msg_thresh = int(info.get("messages_threshold", 180) or 180)
        wake_thresh = float(info.get("wake_hours_threshold", 14.0) or 14.0)
        in_quiet = bool(info.get("in_quiet_hours", False))
        milestone_eased = bool(info.get("milestone_eased", False))

        # 1. Emergency 100% fatigue
        if fatigue >= 1.0:
            return bool(orch.trigger_sleep_cycle(
                reason="100% context fatigue reached",
                trigger_source="hard_limit",
            ))

        # 2. Overnight / suspend-resume grace window (hold other autonomic triggers during grace)
        if getattr(orch, "_overnight_sleep_pending", False) is True:
            grace_until = float(getattr(orch, "_boot_grace_until", 0.0) or 0.0)
            if now >= grace_until:
                reason = getattr(orch, "_overnight_sleep_reason", "") or "Overnight consolidation"
                orch._overnight_sleep_pending = False
                return bool(orch.trigger_sleep_cycle(
                    reason=reason,
                    trigger_source="autonomic_overnight",
                ))
            return False

        # 3. Deferred auto-sliding agent latch
        latch = getattr(orch, "_sleep_latch", None)
        if isinstance(latch, dict) and latch.get("after_idle_minutes"):
            delay_min = float(latch["after_idle_minutes"])
            armed_at = float(latch.get("armed_at", 0.0) or 0.0)
            anchor = max(last_inter, armed_at)
            if (now - anchor) >= (delay_min * 60.0):
                reason = latch.get("reason") or f"Deferred sleep latch elapsed ({delay_min:g}m idle)"
                return bool(orch.trigger_sleep_cycle(
                    reason=reason,
                    trigger_source="agent_deferred",
                ))

        # 4. Circadian quiet hours (non-empty + active-work already enforced by can_auto_sleep_now)
        if in_quiet:
            req_s = 900.0 if fatigue >= 0.75 else 1500.0
            if idle_seconds >= req_s:
                return bool(orch.trigger_sleep_cycle(
                    reason=f"Circadian quiet-hours consolidation ({int(idle_seconds // 60)}m idle)",
                    trigger_source="autonomic_pressure",
                ))

        # 5. Homeostatic pressure & prior local calendar day rollover
        started_at = getattr(orch, "session_started_at", None)
        prior_day = (
            isinstance(started_at, (int, float))
            and not isinstance(started_at, bool)
            and started_at > 0
            and datetime.fromtimestamp(float(started_at)).date() < dt.date()
        )
        req_s: Optional[float] = None
        if fatigue >= 0.75:
            req_s = 900.0
        elif (
            fatigue >= 0.50
            or wake_hours >= wake_thresh
            or prior_day
            or (
                (episodes >= ep_thresh or raw_messages >= msg_thresh)
                and (fatigue >= 0.25 or wake_hours >= 4.0)
            )
        ):
            req_s = 1800.0
        elif fatigue >= 0.40 or wake_hours >= 10.0:
            req_s = 2700.0

        if req_s is not None:
            if milestone_eased:
                req_s = max(1200.0, req_s / 2.0)
            if idle_seconds >= req_s:
                return bool(orch.trigger_sleep_cycle(
                    reason=(
                        f"Autonomic sleep pressure ({int(fatigue * 100)}% fatigue, "
                        f"{episodes} episodes, {wake_hours:.1f}h awake, {int(idle_seconds // 60)}m idle)"
                    ),
                    trigger_source="autonomic_pressure",
                ))

        return False

    def calculate_next_recurrence(self, current_sched, recurrence, now, target_day=None):
        target_day = target_day if target_day is not None else current_sched.day
        next_time = current_sched
        if next_time.tzinfo is not None:
            next_time = next_time.astimezone().replace(tzinfo=None)
        if now.tzinfo is not None:
            now = now.astimezone().replace(tzinfo=None)
        while next_time <= now:
            if recurrence == 'daily':
                next_time += timedelta(days=1)
            elif recurrence == 'weekly':
                next_time += timedelta(days=7)
            elif recurrence == 'monthly':
                month = next_time.month % 12 + 1
                year = next_time.year + (next_time.month // 12)
                max_days = calendar.monthrange(year, month)[1]
                d = min(target_day, max_days)
                next_time = next_time.replace(
                    year=year, month=month, day=d)
            else:
                next_time += timedelta(days=1)
        return next_time

    def check_pulses(self):
        if getattr(self.orchestrator, 'is_paused', False):
            return

        # Step morphological temporal decay on heartbeat (§4.2, §6.1.5, §9.5)
        if hasattr(self.orchestrator, 'mempalace_manager') and self.orchestrator.mempalace_manager:
            try:
                self.orchestrator.mempalace_manager.step_temporal_decay()
            except Exception as e:
                logging.warning(f"PulseEngine: Error stepping temporal decay: {e}")

        if hasattr(self.orchestrator, 'refresh_somatic_ui_state') and callable(self.orchestrator.refresh_somatic_ui_state):
            try:
                self.orchestrator.refresh_somatic_ui_state()
            except Exception:
                pass

        # Periodically prune expired caches (once every hour)
        if time.time() - getattr(self, "_last_cache_prune_time", 0.0) >= 3600.0:
            self._last_cache_prune_time = time.time()
            if hasattr(self.orchestrator, "prune_expired_caches"):
                try:
                    self.orchestrator.prune_expired_caches(max_age_days=1.0)
                except Exception as e:
                    logging.warning(f"PulseEngine: Error pruning expired caches: {e}")

        # Allow pulses to enter the event queue normally regardless of idle/busy state

        # Check for autonomic sleep cycle (Two-Process pressure, overnight grace, deferred latch)
        if self._check_autonomic_sleep():
            return  # Give sleep cycle priority

        now = datetime.now()
        conn = self.get_db_connection()
        try:
            c = conn.cursor()

            # Fetch pending pulses scheduled in the past
            c.execute('SELECT id, title, context, scheduled_time, recurrence, has_run, pulse_type FROM pulses WHERE status="pending" AND scheduled_time <= ?', (now.isoformat(),))
            pending = c.fetchall()

            for p in pending:
                p_id, title, context, sched_str, recurrence, has_run, p_type = p
                sched = datetime.fromisoformat(sched_str)
                if sched.tzinfo is not None:
                    sched = sched.astimezone().replace(tzinfo=None)

                delta = (now - sched).total_seconds()

                if recurrence == 'none':
                    if delta > 900:  # Older than 15 minutes: completely ignore and mark missed
                        logging.info(
                            f"PulseEngine: Skipped missed once-off pulse '{title}' (was scheduled for {sched_str}, delta {delta:.0f}s > 900s)")
                        c.execute(
                            'UPDATE pulses SET has_run=1, status="missed" WHERE id=?', (p_id,))
                        conn.commit()
                        continue
                    else:
                        # Within 15-minute leniency period: fire it
                        active_type = p_type if p_type in ["external_hook", "sleep_cycle", "whatsapp", "email"] else "scheduled_task"
                        self.fire_pulse(title, context, pulse_type=active_type)
                        c.execute(
                            'UPDATE pulses SET has_run=1, status="completed" WHERE id=?', (p_id,))
                        conn.commit()
                        break  # Process one pulse at a time to prevent cognitive overload
                else:
                    # It's a recurring pulse
                    next_sched = self.calculate_next_recurrence(
                        sched, recurrence, now, target_day=sched.day)

                    if delta > 900:  # Older than 15 minutes: completely ignore and advance recurrence
                        logging.info(
                            f"PulseEngine: Skipped missed recurring pulse '{title}' (was scheduled for {sched_str}, delta {delta:.0f}s > 900s)")
                        c.execute('UPDATE pulses SET scheduled_time=? WHERE id=?',
                                  (next_sched.isoformat(), p_id))
                        conn.commit()
                        continue
                    else:
                        # Within 15-minute leniency period: fire it
                        active_type = p_type if p_type == "external_hook" else "scheduled_routine"
                        self.fire_pulse(title, context, pulse_type=active_type)
                        c.execute('UPDATE pulses SET scheduled_time=? WHERE id=?',
                                  (next_sched.isoformat(), p_id))
                        conn.commit()
                        break
        finally:
            conn.close()

    def fire_pulse(self, title, context, pulse_type=None):
        is_sleep_cycle = (
            pulse_type == "sleep_cycle"
            or (title or "").strip() == "Sleep Cycle (Memory Consolidation)"
        )
        if is_sleep_cycle:
            purpose = "Memory consolidation cycle"
        elif pulse_type == "whatsapp" or "WhatsApp Message" in (title or ""):
            purpose = "WhatsApp message received"
        elif pulse_type == "email" or "New emails" in (title or ""):
            purpose = "Email received"
        elif pulse_type == "external_hook" or "External Pulse" in (title or "") or "External pulse" in (title or ""):
            purpose = "External pulse received"
        elif pulse_type == "scheduled_task":
            purpose = "Scheduled task"
        elif pulse_type == "scheduled_routine":
            purpose = "Scheduled routine"
        else:
            purpose = "Scheduled routine"

        if is_sleep_cycle:
            prompt = (
                f"[CHANNEL: SYSTEM_CONTEMPLATION]\n"
                f"[AGENT_PULSE] Event: {title}\n"
                f"Context:\n{context}\n"
                f"[Directive]: This is a Memory Consolidation (Sleep Cycle). You MUST NOT speak aloud or invoke the Speaker tool. "
                f"Perform all memory synthesis, updates, and reflections completely silently."
            )
            self.trigger_pulse.emit(prompt, purpose=purpose)
            return

        available_social = []
        if self.orchestrator and hasattr(self.orchestrator, 'cerebrum') and hasattr(self.orchestrator.cerebrum, 'tools'):
            for tool_name in ["WhatsApp", "Moltbook", "Mastodon", "Email"]:
                if tool_name in self.orchestrator.cerebrum.tools:
                    available_social.append(tool_name)

        if available_social:
            social_instruction = f"Check active social tools ({', '.join(available_social)}) for updates."
        else:
            social_instruction = "Check any other social tools (WhatsApp, Moltbook, etc.) if available in your tool declarations."

        prompt = (
            f"[CHANNEL: SYSTEM_SCHEDULE]\n"
            f"[AGENT_PULSE] Event: {title}\n"
            f"Context:\n{context}\n\n"
            f"[Operational Protocol]:\n"
            f"1. Complete the pulse task, check Trajectory_get_bearings and Chatroom_unread / Chatroom_unread_mentions. {social_instruction}\n"
            f"2. Avoid unnecessary text output: pulses run silently by default; use Speaker_output_text only when genuinely warranted.\n"
            f"3. Speaker_speak_aloud should only be used when responding to user prompts; you are strongly dissuaded from speaking aloud during pulses unless urgent."
        )
        self.trigger_pulse.emit(prompt, purpose=purpose)

    # --- WhatsApp Message Handling & Pulse Management ---
    def _matches_phone_whitelist(self, clean_sender: str, sender_name: str, contact: dict, whitelist: list) -> bool:
        for w_item in whitelist:
            if not w_item:
                continue
            w_item_str = str(w_item).strip()

            # 1. Clean phone number comparison
            w_clean = re.sub(r"[^\d]", "", w_item_str)
            if w_clean and clean_sender.isdigit():
                if clean_sender == w_clean:
                    return True
                # Suffix matching for international / national number differences
                if len(w_clean) >= 7 and len(clean_sender) >= 7:
                    if clean_sender.endswith(w_clean) or w_clean.endswith(clean_sender):
                        return True
                    # Strip leading zeros for national prefix match (e.g. 083... vs 2783...)
                    w_no_zero = w_clean.lstrip("0")
                    sender_no_zero = clean_sender.lstrip("0")
                    if len(w_no_zero) >= 7 and len(sender_no_zero) >= 7:
                        if sender_no_zero.endswith(w_no_zero) or w_no_zero.endswith(sender_no_zero):
                            return True

            # 2. Name / String comparison
            w_lower = w_item_str.lower()
            if sender_name and (sender_name.lower() == w_lower or w_lower in sender_name.lower()):
                return True
            if contact:
                c_name = contact.get("name", "").lower()
                c_rel = contact.get("relationship", "").lower()
                if (c_name and (c_name == w_lower or w_lower in c_name)) or (c_rel and (c_rel == w_lower or w_lower in c_rel)):
                    return True
        return False

    def _matches_group_whitelist(self, group_name: str, group_whitelist: list) -> bool:
        if not group_name or not group_whitelist:
            return False
        clean_target = group_name.strip().lower()
        for g_item in group_whitelist:
            if g_item and str(g_item).strip().lower() == clean_target:
                return True
        return False

    def handle_whatsapp_message(
        self,
        sender_id,
        sender_name="",
        is_group=None,
        group_name="",
        mentioned=False,
        msg_id="",
        msg_stanza_id="",
        msg_type="",
        raw_chat_id="",
        subtype="",
        is_notification=False,
        is_revoked=False,
        is_visible=True,
        **kwargs,
    ):
        if getattr(self.orchestrator, 'is_paused', False):
            return
        if not sender_id:
            return
        clean_raw_chat_id = str(raw_chat_id or "").strip()
        if (
            "@broadcast" in sender_id
            or sender_id.endswith("@newsletter")
            or "@broadcast" in clean_raw_chat_id
            or clean_raw_chat_id.endswith("@newsletter")
        ):
            return

        normalized_type = str(msg_type or "").strip().lower()
        normalized_subtype = str(subtype or "").strip().lower()
        if (
            is_visible is False
            or is_notification
            or is_revoked
            or kwargs.get("is_unread_type") is False
            or (normalized_type and normalized_type in WHATSAPP_NON_MESSAGE_TYPES)
            or (normalized_subtype and normalized_subtype in WHATSAPP_REVOKE_SUBTYPES)
        ):
            logging.debug(
                f"PulseEngine: Ignoring non-message/invisible WhatsApp event "
                f"(sender_id='{sender_id}', msg_type='{normalized_type}', subtype='{normalized_subtype}', "
                f"is_notification={bool(is_notification)}, is_revoked={bool(is_revoked)}, is_visible={is_visible})."
            )
            return

        if is_group is None:
            is_group = sender_id.endswith("@g.us")

        sys_settings = self.settings_manager.get("core.auto-pulse", {})
        pulse_on_mentions = bool(sys_settings.get("pulse-on-mentions", False))
        pulse_all_dms = bool(sys_settings.get("pulse-all-dms", False))
        pulse_all_groups = bool(sys_settings.get("pulse-all-groups", False))

        qualifies = False
        trigger_source = ""

        # 1. Pulse on Mentions check (applies to both DMs and groups)
        if pulse_on_mentions and mentioned:
            qualifies = True
            mention_reason = str(kwargs.get("mention_reason", "") or "").strip()
            trigger_source = f"mention:{mention_reason}" if mention_reason else "mention"
        elif is_group:
            # 2. Group message check
            if pulse_all_groups:
                qualifies = True
                trigger_source = "all_groups"
            else:
                group_whitelist = sys_settings.get("group-whitelist", [])
                if self._matches_group_whitelist(group_name, group_whitelist):
                    qualifies = True
                    trigger_source = "group_whitelist"
        else:
            # 3. Direct Message check
            if pulse_all_dms:
                qualifies = True
                trigger_source = "all_dms"
            else:
                clean_sender = sender_id.replace(
                    "@c.us", "").replace("@g.us", "").replace("@lid", "").replace("+", "").strip()
                contact = self.address_book_manager.lookup_by_number(clean_sender)
                resolved_name = sender_name
                if contact:
                    rel = f" ({contact['relationship']})" if contact.get("relationship") else ""
                    resolved_name = f"{contact['name']}{rel}"
                whitelist = sys_settings.get("whitelist", [])
                if self._matches_phone_whitelist(clean_sender, resolved_name, contact, whitelist):
                    qualifies = True
                    trigger_source = "dm_whitelist"

        if not qualifies:
            logging.debug(
                f"PulseEngine: WhatsApp message ignored (sender_id='{sender_id}', name='{sender_name}', group='{group_name}', is_group={is_group}, mentioned={mentioned}).")
            return

        clean_msg_id = str(msg_id or "").strip()
        clean_stanza = str(msg_stanza_id or "").strip() or extract_whatsapp_stanza_id(clean_msg_id)
        self._schedule_whatsapp_pulse(
            chat_id=str(sender_id).strip(),
            raw_chat_id=clean_raw_chat_id,
            msg_id=clean_msg_id,
            stanza_id=clean_stanza,
            trigger_source=trigger_source,
        )

    def _schedule_whatsapp_pulse(self, chat_id="", raw_chat_id="", msg_id="", stanza_id="", trigger_source=""):
        with self._wa_lock:
            if chat_id:
                self._pending_whatsapp_chats.add(chat_id)
            if raw_chat_id:
                self._pending_whatsapp_chats.add(raw_chat_id)

            if msg_id or stanza_id:
                already_tracked = any(
                    (msg_id and entry["msg_id"] == msg_id)
                    or (stanza_id and entry["stanza_id"] == stanza_id)
                    for entry in self._pending_whatsapp_messages
                )
                if not already_tracked:
                    self._pending_whatsapp_messages.append({
                        "msg_id": msg_id,
                        "stanza_id": stanza_id,
                        "chat_id": chat_id,
                        "raw_chat_id": raw_chat_id,
                    })
            else:
                self._wa_has_untracked_pending = True

            if self.whatsapp_timer is not None:
                logging.debug("PulseEngine: WhatsApp pulse timer already running; message joined pending batch.")
                return

            now = time.time()
            if self._wa_last_pulse_time > 0 and (now - self._wa_last_pulse_time) >= 1800.0:
                self._wa_extra_delay = 0.0
                logging.debug("PulseEngine: WhatsApp buffer extra delay reset to 0 after 30 minutes of silence.")

            sys_settings = self.settings_manager.get("core.auto-pulse", {})
            raw_buffer = sys_settings.get("buffer-seconds", 30)
            try:
                buffer_seconds = float(30 if raw_buffer is None else raw_buffer)
            except (TypeError, ValueError):
                buffer_seconds = 30.0
            delay = max(0.0, buffer_seconds + self._wa_extra_delay)

            self.whatsapp_timer = threading.Timer(delay, self.execute_whatsapp_pulse)
            self.whatsapp_timer.daemon = True
            self.whatsapp_timer.start()
            source_note = f", trigger={trigger_source}" if trigger_source else ""
            logging.debug(f"PulseEngine: WhatsApp pulse scheduled in {delay}s (base={buffer_seconds}s, extra={self._wa_extra_delay}s{source_note}).")

    def handle_whatsapp_message_revoked(self, msg_id="", msg_stanza_id="", chat_id="", revoke_type="revoke", **kwargs):
        clean_msg_id = str(msg_id or "").strip()
        clean_stanza = str(msg_stanza_id or "").strip() or extract_whatsapp_stanza_id(clean_msg_id)
        if not clean_msg_id and not clean_stanza:
            return

        with self._wa_lock:
            if not self._pending_whatsapp_messages:
                return

            remaining = [
                entry for entry in self._pending_whatsapp_messages
                if not (
                    (clean_msg_id and entry["msg_id"] == clean_msg_id)
                    or (clean_stanza and entry["stanza_id"] == clean_stanza)
                )
            ]
            if len(remaining) == len(self._pending_whatsapp_messages):
                return

            self._pending_whatsapp_messages = remaining
            if not self._wa_has_untracked_pending:
                rebuilt_chats = set()
                for entry in remaining:
                    if entry["chat_id"]:
                        rebuilt_chats.add(entry["chat_id"])
                    if entry["raw_chat_id"]:
                        rebuilt_chats.add(entry["raw_chat_id"])
                self._pending_whatsapp_chats = rebuilt_chats

                if not remaining and self.whatsapp_timer is not None:
                    self.whatsapp_timer.cancel()
                    self.whatsapp_timer = None
                    self._clear_pending_whatsapp_batch_locked()
                    logging.info(
                        f"PulseEngine: Cancelled pending WhatsApp pulse countdown because all triggering messages were deleted/revoked ({revoke_type})."
                    )

    def execute_whatsapp_pulse(self, *args, **kwargs):
        from core.logger_config import agent_id_var
        agent_id_var.set(self.agent_id)

        with self._wa_lock:
            if self.whatsapp_timer is not None and threading.current_thread() is not self.whatsapp_timer:
                self.whatsapp_timer.cancel()
            self.whatsapp_timer = None
            pending_messages = list(self._pending_whatsapp_messages)
            pending_chats = sorted(self._pending_whatsapp_chats)
            has_untracked = self._wa_has_untracked_pending
            self._clear_pending_whatsapp_batch_locked()

        if getattr(self.orchestrator, 'is_paused', False):
            return

        if hasattr(self.orchestrator, "has_queued_pulse") and self.orchestrator.has_queued_pulse("WhatsApp message received") is True:
            logging.info("PulseEngine: WhatsApp pulse already queued in orchestrator; coalescing.")
            return

        checker = getattr(self, "whatsapp_visible_unread_checker", None)
        if callable(checker):
            msg_ids = [m["msg_id"] for m in pending_messages if m.get("msg_id")]
            stanza_ids = [m["stanza_id"] for m in pending_messages if m.get("stanza_id")]
            try:
                try:
                    visible_count = checker(
                        chat_ids=pending_chats,
                        msg_ids=msg_ids,
                        stanza_ids=stanza_ids,
                        has_untracked=has_untracked,
                    )
                except TypeError:
                    visible_count = checker()
            except Exception as e:
                logging.warning(f"PulseEngine: Failed to verify visible WhatsApp unread count; skipping pulse: {e}")
                visible_count = 0

            if not isinstance(visible_count, (int, float)) or isinstance(visible_count, bool) or visible_count <= 0:
                logging.info(
                    f"PulseEngine: Skipping WhatsApp pulse because visible unread message count is {visible_count!r} (<= 0)."
                )
                return

        title = "New WhatsApp messages"
        context = "You have new unread WhatsApp messages. Check your unread messages (WhatsApp_unread) and reply if appropriate."
        self.fire_pulse(title, context, pulse_type="whatsapp")

        with self._wa_lock:
            self._wa_extra_delay += 10.0
            self._wa_last_pulse_time = time.time()
            logging.debug(f"PulseEngine: WhatsApp pulse generated; cumulative delay increased to +{self._wa_extra_delay}s.")

    # --- Email Message Handling & Pulse Management ---
    @staticmethod
    def _normalize_email_address(raw_sender: str) -> str:
        if not raw_sender:
            return ""
        _, addr = email.utils.parseaddr(str(raw_sender).strip())
        return (addr or "").strip().lower()

    def _matches_email_whitelist(self, sender_email: str, whitelist: list) -> bool:
        clean_sender = self._normalize_email_address(sender_email)
        if not clean_sender or "@" not in clean_sender:
            return False
        sender_domain = clean_sender.rsplit("@", 1)[1]

        for item in (whitelist or []):
            if not item:
                continue
            entry = str(item).strip().lower()
            if not entry:
                continue
            if entry.startswith("*@"):
                domain = entry[2:].strip()
                if domain and sender_domain == domain:
                    return True
            elif entry.startswith("@"):
                domain = entry[1:].strip()
                if domain and sender_domain == domain:
                    return True
            else:
                norm_entry = self._normalize_email_address(entry) or entry
                if norm_entry == clean_sender:
                    return True
        return False

    def handle_email_message(
        self,
        sender_email: str,
        sender_name: str = "",
        uid: str = "",
        message_id: str = "",
        folder: str = "INBOX",
        **kwargs,
    ):
        if getattr(self.orchestrator, "is_paused", False):
            return
        clean_sender = self._normalize_email_address(sender_email)
        if not clean_sender or "@" not in clean_sender:
            return

        email_settings = self.settings_manager.get("core.auto-pulse.email", {}) or {}
        if not isinstance(email_settings, dict):
            email_settings = {}
        pulse_all = bool(email_settings.get("pulse-all-emails", False))

        qualifies = False
        trigger_source = ""
        if pulse_all:
            qualifies = True
            trigger_source = "all_emails"
        else:
            whitelist = email_settings.get("whitelist", []) or []
            if self._matches_email_whitelist(clean_sender, whitelist):
                qualifies = True
                trigger_source = "email_whitelist"

        if not qualifies:
            logging.debug(
                f"PulseEngine: Email ignored (sender='{clean_sender}', folder='{folder}')."
            )
            return

        self._schedule_email_pulse(
            uid=str(uid or "").strip(),
            message_id=str(message_id or "").strip(),
            folder=str(folder or "INBOX").strip() or "INBOX",
            trigger_source=trigger_source,
        )

    def _schedule_email_pulse(self, uid: str = "", message_id: str = "", folder: str = "INBOX", trigger_source: str = ""):
        with self._email_lock:
            if uid or message_id:
                already_tracked = any(
                    (uid and entry["uid"] == uid and entry["folder"] == folder)
                    or (message_id and entry["message_id"] == message_id)
                    for entry in self._pending_email_messages
                )
                if not already_tracked:
                    self._pending_email_messages.append({
                        "uid": uid,
                        "message_id": message_id,
                        "folder": folder,
                    })
            else:
                self._email_has_untracked_pending = True

            if self.email_timer is not None:
                logging.debug("PulseEngine: Email pulse timer already running; email joined pending batch.")
                return

            now = time.time()
            if self._email_last_pulse_time > 0 and (now - self._email_last_pulse_time) >= 1800.0:
                self._email_extra_delay = 0.0
                logging.debug("PulseEngine: Email buffer extra delay reset to 0 after 30 minutes of silence.")

            email_settings = self.settings_manager.get("core.auto-pulse.email", {}) or {}
            raw_buffer = email_settings.get("buffer-seconds", 30) if isinstance(email_settings, dict) else 30
            try:
                buffer_seconds = float(30 if raw_buffer is None else raw_buffer)
            except (TypeError, ValueError):
                buffer_seconds = 30.0
            delay = max(0.0, buffer_seconds + self._email_extra_delay)

            self.email_timer = threading.Timer(delay, self.execute_email_pulse)
            self.email_timer.daemon = True
            self.email_timer.start()
            source_note = f", trigger={trigger_source}" if trigger_source else ""
            logging.debug(
                f"PulseEngine: Email pulse scheduled in {delay}s (base={buffer_seconds}s, extra={self._email_extra_delay}s{source_note})."
            )

    def execute_email_pulse(self, *args, **kwargs):
        from core.logger_config import agent_id_var
        agent_id_var.set(self.agent_id)

        with self._email_lock:
            if self.email_timer is not None and threading.current_thread() is not self.email_timer:
                self.email_timer.cancel()
            self.email_timer = None
            pending_emails = list(self._pending_email_messages)
            has_untracked = self._email_has_untracked_pending
            self._clear_pending_email_batch_locked()

        if getattr(self.orchestrator, "is_paused", False):
            return

        if hasattr(self.orchestrator, "has_queued_pulse") and self.orchestrator.has_queued_pulse("Email received") is True:
            logging.info("PulseEngine: Email pulse already queued in orchestrator; coalescing.")
            return

        checker = getattr(self, "email_unread_checker", None)
        if callable(checker):
            try:
                try:
                    has_unread = checker(pending_emails=pending_emails, has_untracked=has_untracked)
                except TypeError:
                    has_unread = checker()
            except Exception as e:
                logging.warning(f"PulseEngine: Failed to verify pending unread email status; continuing with pulse: {e}")
                has_unread = True

            if has_unread is False:
                logging.info(
                    "PulseEngine: Skipping email pulse because all pending triggering emails have already been read."
                )
                return

        title = "New emails received"
        context = (
            "You have new unread emails. Check your inbox "
            "(Email_fetch_emails with unread_only=True), read relevant messages with Email_read_email, "
            "reply if appropriate, and explicitly mark handled emails as read with Email_mark_as_read."
        )
        self.fire_pulse(title, context, pulse_type="email")

        with self._email_lock:
            self._email_extra_delay += 10.0
            self._email_last_pulse_time = time.time()
            logging.debug(f"PulseEngine: Email pulse generated; cumulative delay increased to +{self._email_extra_delay}s.")
