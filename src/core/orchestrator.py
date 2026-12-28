import logging
import math
import re
import threading
import json
import time
import weakref
from datetime import datetime, timezone
from typing import Optional, Tuple, Dict, Any, List, Mapping
from .events import Signal

try:
    from core.base_cognitive_worker import CognitiveWorkerRegistry
    from core.cognitive_organ import CognitiveOrganHost, OrganContext
    from core.engram_manager import EngramManager
    from core.telemetry_store import TelemetryStore
    from core.audio_input import AudioService
    from core.audio_output import (
        TTSWorker,
        SpeechPlaybackController,
        build_speech_cache_key,
        get_speech_cache_path,
        get_valid_cached_speech_path,
    )
    from core.mempalace_manager import MemPalaceManager
    from core.cerebrum import Cerebrum
    from core.pulse_engine import PulseEngine
    from core.settings_manager import SettingsManager
    from core.subagent_worker import (
        SubagentWorker,
        SUBAGENT_ALLOWED_CEREBRUM_TOOLS,
        is_subagent_cerebrum_command_allowed,
    )
    from core.subagent_file_tools import SubagentFilePolicy, SubagentFileToolset
    from core.config_manager import ConfigManager
except ImportError:
    from .base_cognitive_worker import CognitiveWorkerRegistry
    from .cognitive_organ import CognitiveOrganHost, OrganContext
    from .engram_manager import EngramManager
    from .telemetry_store import TelemetryStore
    from .audio_input import AudioService
    from .audio_output import (
        TTSWorker,
        SpeechPlaybackController,
        build_speech_cache_key,
        get_speech_cache_path,
        get_valid_cached_speech_path,
    )
    from .mempalace_manager import MemPalaceManager
    from .cerebrum import Cerebrum
    from .pulse_engine import PulseEngine
    from .settings_manager import SettingsManager
    from .subagent_worker import (
        SubagentWorker,
        SUBAGENT_ALLOWED_CEREBRUM_TOOLS,
        is_subagent_cerebrum_command_allowed,
    )
    from .subagent_file_tools import SubagentFilePolicy, SubagentFileToolset
    from .config_manager import ConfigManager


def with_agent_context(func):
    def wrapper(self, *args, **kwargs):
        from core.logger_config import agent_id_var
        if hasattr(self, 'agent_id'):
            agent_id_var.set(self.agent_id)
        return func(self, *args, **kwargs)
    return wrapper


class AmityOrchestrator:
    _live_instances: "weakref.WeakSet[AmityOrchestrator]" = weakref.WeakSet()

    def __init__(self, agent_id=None):
        self.agent_id = agent_id
        self._shutdown_event = threading.Event()
        AmityOrchestrator._live_instances.add(self)
        from core.logger_config import agent_id_var
        agent_id_var.set(self.agent_id)

        self.on_message_appended = Signal()  # sender, text
        self.on_message_record_appended = Signal()  # full persisted message dict
        self.on_thought_card_updated = Signal()  # card_id, content, is_collapsed
        self.on_busy_state_changed = Signal()  # is_busy, is_speaking
        self.on_amplitude_emitted = Signal()  # float
        self.on_waveform_emitted = Signal()  # list[list[float]]
        self.on_paused_state_changed = Signal()  # is_paused (bool)
        self.on_pause_pending = Signal()  # is_pending (bool)
        self.on_tool_started = Signal()  # call_id, tool_name, icon, color, call_text, is_async
        self.on_tool_finished = Signal()  # call_id
        self.on_listening_state_changed = Signal()  # is_listening (bool)
        self.on_somatic_state_changed = Signal()  # somatic summary dict
        self.on_cognitive_tier_changed = Signal()  # tier str ('powerful'|'balanced'|'light')
        self.subagent_call_ids = {}

        self.settings_manager = SettingsManager(agent_id=self.agent_id)
        self.config_manager = ConfigManager()
        self.engram_manager = EngramManager()
        self.worker_registry = CognitiveWorkerRegistry(engram_manager=self.engram_manager)
        self.mempalace_manager = MemPalaceManager(agent_id=self.agent_id)
        from core.chat_history_manager import ChatHistoryManager
        self.chat_history_manager = ChatHistoryManager(agent_id=self.agent_id)
        self._system_notifications = []
        self._sleep_trigger_source = ""
        self._sleep_started_ts = 0.0
        self._sleep_fatigue_at_start = 0.0
        self._active_sleep_beat_ids = []
        try:
            self.telemetry_store = TelemetryStore(agent_id=self.agent_id)
        except Exception as _tel_err:
            logging.debug(f"TelemetryStore init warning for Agent {self.agent_id}: {_tel_err}")
            self.telemetry_store = None
        self.cerebrum = Cerebrum(
            orchestrator=self,
            settings_manager=self.settings_manager,
            engram_manager=self.engram_manager,
        )
        raw_fault_thresh = self.settings_manager.get("core.forge.fault_quarantine_threshold", 3)
        try:
            fault_thresh = max(1, int(raw_fault_thresh or 3))
        except (TypeError, ValueError):
            fault_thresh = 3
        self.organ_host = CognitiveOrganHost(
            agent_id=self.agent_id or "default",
            engram_manager=self.engram_manager,
            settings_manager=self.settings_manager,
            orchestrator=self,
            telemetry_store=self.telemetry_store,
            on_system_notification=self._enqueue_system_notification,
            fault_threshold=fault_thresh,
        )

        # State
        self.is_paused = self.settings_manager.get("core.paused", False)
        self._pausing_in_progress = False
        self.is_busy = False
        self.is_thinking = False
        self._pending_settings_reload = False
        self._pending_engram_reload = False
        self._is_sleep_cycle = False
        self._sleep_cycle_error = False
        self._sleep_phase = None
        self._active_sleep_context = None
        self._sleep_beat3_writes = 0
        self._sleep_coordinator = None
        self._in_flight_prompt = None
        self._last_prospective_context = None
        self._pending_prospective_refresh = None
        self._active_turn_priming = None

        from core.session_cache import load_session_cache, normalize_sleep_latch
        self._session_cache_data = load_session_cache(self.agent_id) if not self.is_paused else None

        now = datetime.now().astimezone()
        tz_str = f" ({now.tzname()})" if now.tzname() else ""
        now_str = f"{now.strftime('%A, %Y-%m-%d %H:%M:%S')}{tz_str}"

        self.on_shutdown_complete = Signal()
        self.budget_lock = threading.Lock()
        self._last_sleep_attempt_ts = 0.0
        self._draft_has_text = False
        self._draft_last_edited_at = 0.0
        self._overnight_sleep_pending = False
        self._overnight_sleep_reason = ""
        self._boot_grace_until = 0.0
        self._burn_velocity_ewma = 0.0
        self._last_relational_turn_utc = None
        self._solitary_pulse_streak = 0
        self._instrument_errors = {}

        # Step 6: Substrate, Perceptual, Truncation & Instrument Transparency state (in-memory)
        from core.perception import (
            PerceptionTraceBuffer,
            substrate_snapshot_from_dict,
        )
        p_cfg = (
            self.settings_manager.get_perception_settings()
            if hasattr(self.settings_manager, "get_perception_settings")
            else {"trace_buffer_size": 5}
        )
        self.perception_buffer = PerceptionTraceBuffer(
            agent_id=self.agent_id or "default",
            maxlen=int(p_cfg.get("trace_buffer_size", 5)),
        )
        self.active_substrate = None
        self._last_reported_substrate = None
        self._last_substrate_transition = None
        self._last_fit_stats = {"truncated": 0, "dropped_bytes": 0}
        self._last_organ_budget_stats = {"dropped_count": 0, "dropped_bytes": 0}
        self._last_session_cache_stats = {"media_replaced_count": 0, "clamped_turns": 0}
        self._last_prompt_breakdown = {}
        self._active_turn_perception_context = {}
        self._post_turn_perception_updates = {}
        self._inquiry_ledger = None
        self._active_turn_provenance = None
        self._last_routine_anchor_kind = None

        if self._session_cache_data:
            restored_sub = substrate_snapshot_from_dict(
                self._session_cache_data.get("last_substrate_snapshot")
            )
            if restored_sub is not None:
                self._last_reported_substrate = restored_sub
                self.active_substrate = restored_sub
            norm_stats = self._session_cache_data.get("normalization_stats")
            if isinstance(norm_stats, dict):
                self._last_session_cache_stats = {
                    "media_replaced_count": int(norm_stats.get("media_replaced_count", 0) or 0),
                    "clamped_turns": int(norm_stats.get("clamped_turns", 0) or 0),
                }
            self.session_fatigue_tokens = int(self._session_cache_data.get("session_fatigue_tokens", 0))
            self._last_notified_fatigue_threshold = int(self._session_cache_data.get("last_notified_fatigue_threshold", 0))
            self._hard_fatigue_limit_hit = bool(self._session_cache_data.get("hard_fatigue_limit_hit", False))
            self.current_task_weight = self.session_fatigue_tokens
            cached_recent = self._session_cache_data.get("recent_history")
            if isinstance(cached_recent, list) and cached_recent:
                self.recent_history = [tuple(item) for item in cached_recent]
            else:
                self.recent_history = []
            self._restored_session_messages = self._session_cache_data.get("messages", [])
            raw_msgs = self._restored_session_messages if isinstance(self._restored_session_messages, list) else []
            raw_started = self._session_cache_data.get("session_started_at")
            if isinstance(raw_started, (int, float)) and not isinstance(raw_started, bool) and raw_started > 0:
                self.session_started_at = float(raw_started)
            elif len(raw_msgs) > 0:
                pulse_ts = (self._session_cache_data.get("pulse_state") or {}).get("last_interaction_time")
                fallback_ts = self._session_cache_data.get("updated_at") or pulse_ts or time.time()
                self.session_started_at = float(fallback_ts)
            else:
                self.session_started_at = None

            raw_episodes = self._session_cache_data.get("session_episodes")
            if isinstance(raw_episodes, int) and not isinstance(raw_episodes, bool) and raw_episodes >= 0:
                self.session_episodes = raw_episodes
            elif len(raw_msgs) > 0:
                self.session_episodes = max(1, len(raw_msgs) // 4)
            else:
                self.session_episodes = 0

            self._sleep_latch = normalize_sleep_latch(self._session_cache_data.get("sleep_latch"))
            self._milestone_eased = bool(self._session_cache_data.get("milestone_eased", False))

            fatigue_pct = self.get_fatigue() * 100.0
            num_turns = len(raw_msgs)
            self.last_action_result = (
                f"[LIFECYCLE EVENT: Current time: {now_str}. "
                f"Application restarted; your active session context ({num_turns} turns, fatigue: {fatigue_pct:.1f}%) "
                "was seamlessly restored from disk cache. "
                "Orient yourself with Trajectory_get_bearings before taking action.]"
            )
        else:
            self.session_fatigue_tokens = 0
            self._last_notified_fatigue_threshold = 0
            self._hard_fatigue_limit_hit = False
            self.current_task_weight = 0
            self.recent_history = []
            self._restored_session_messages = None
            self.session_started_at = None
            self.session_episodes = 0
            self._sleep_latch = None
            self._milestone_eased = False
            self.last_action_result = (
                f"[LIFECYCLE EVENT: Current time: {now_str}. "
                "Open Amity initialized and ready. "
                "Orient yourself with Trajectory_get_bearings before taking action.]"
            )

        # Surface any queued waking [SYSTEM_NOTIFICATION] (e.g. offline Tier 1 Engrams after .oaa v4 restore)
        try:
            from core.backup_manager import consume_pending_system_notifications
            pending_notices = consume_pending_system_notifications(self.agent_id)
            if pending_notices:
                joined = "\n".join(pending_notices)
                if self.last_action_result:
                    self.last_action_result = f"{self.last_action_result}\n{joined}"
                else:
                    self.last_action_result = joined
        except Exception:
            pass

        self._init_interoception_cadence()
        self._write_somatic_state()
        self.current_user_prompt = ""
        self._is_user_interaction = False
        self._speaker_invoked_in_cycle = False
        self._user_turn_nudged = False
        self._fake_tool_turn_nudged = False

        self._last_notified_weight_threshold = 0  # Compatibility
        self.current_loop_count = 0
        self.last_executed_command = None
        self.duplicate_command_count = 0
        self.accumulated_thoughts = ""
        self._thought_card_lock = threading.RLock()
        self._active_thought_card_id = None
        self._active_thought_entries = []
        self._fallback_thought_card_seq = -1
        self.speech_queue = []
        self.event_queue = []
        self._pending_interjections = []
        self._interjection_lock = threading.Lock()
        self._council_lock = threading.RLock()
        self._active_council_cancel_event = None
        self._recent_council_dissents = []
        self._audio_interjection_in_progress = False
        self._audio_interjection_event = None
        self.active_subagents = {}
        self.subagent_last_activity = {}
        self._shutdown_flag = False
        self._start_subagent_gc()

        # Proactively prune expired audio cache files (>24h), generated media (>24h), browser cache & screenshots (>24h)
        try:
            from core.cache_manager import CacheManager
            CacheManager.clear_all_agent_expired_caches(self.agent_id, max_age_days=1.0)
        except Exception:
            pass

        try:
            self.organ_host.mount_all()
        except Exception as _org_err:
            logging.warning(f"CognitiveOrganHost mount warning for Agent {self.agent_id}: {_org_err}")

        self.build_system_prompt()
        self._write_somatic_state()

        self.pulse_engine = PulseEngine(self)
        self.pulse_engine.trigger_pulse.connect(self.process_pulse)
        if self._session_cache_data:
            pulse_state = self._session_cache_data.get("pulse_state")
            if isinstance(pulse_state, dict) and "last_interaction_time" in pulse_state:
                self.pulse_engine.last_interaction_time = float(pulse_state["last_interaction_time"])
            if not self.is_paused and self.has_unconsolidated_session(min_episodes=1, min_messages=2):
                now_ts = time.time()
                prior_day = (
                    self.session_started_at is not None
                    and datetime.fromtimestamp(self.session_started_at).date() < datetime.now().date()
                )
                idle_stale = (now_ts - float(getattr(self.pulse_engine, "last_interaction_time", now_ts))) >= (6 * 3600)
                if prior_day or idle_stale:
                    self.schedule_overnight_grace_sleep(
                        grace_seconds=150.0,
                        reason="Prior-day or stale session restored on launch",
                    )

        self.cerebrum.register_pulse_triggers(self.pulse_engine)

        self.cognitive_worker = None
        self.audio_service = None

        is_first_run = self.settings_manager.get("core.first-run", True)
        if not is_first_run:
            self.init_worker()

        self.audio_service = AudioService(agent_id=self.agent_id)
        self.audio_service.initialized.connect(self.on_audio_initialized)
        self.audio_service.listening_started.connect(self.on_listening_start)
        self.audio_service.listening_stopped.connect(self.on_listening_stop)
        self.audio_service.audio_prompt_ready.connect(
            self.on_audio_prompt_ready)
        self.audio_service.error_occurred.connect(self.on_audio_error)

        self.tts_worker = None
        self._speech_lock = threading.RLock()
        self._active_speech_card_key = None
        self._active_speech_is_replay = False
        SpeechPlaybackController.instance().register_orchestrator(self)
        self.audio_service.start_initialization()

    def _get_worker_registry(self) -> CognitiveWorkerRegistry:
        registry = getattr(self, "worker_registry", None)
        if registry is None:
            em = getattr(self, "engram_manager", None)
            registry = CognitiveWorkerRegistry(engram_manager=em)
            self.worker_registry = registry
        return registry

    def init_worker(self):
        if self.cognitive_worker is not None:
            return

        provider = self.settings_manager.get("core.api-provider", "gemini")
        registry = self._get_worker_registry()
        self.cognitive_worker = registry.create_worker(
            provider,
            agent_id=self.agent_id,
            settings_manager=self.settings_manager,
        )

        self.cognitive_worker.thought_received.connect(self.handle_gemini_thought)
        if hasattr(self.cognitive_worker, 'usage_reported'):
            self.cognitive_worker.usage_reported.connect(self.record_api_usage)
        if hasattr(self.cognitive_worker, 'tokens_consumed'):
            self.cognitive_worker.tokens_consumed.connect(self.add_fatigue)
        if hasattr(self.cognitive_worker, 'speech_received'):
            self.cognitive_worker.speech_received.connect(
                self.handle_gemini_speech)
        if hasattr(self.cognitive_worker, 'substrate_changed'):
            self.cognitive_worker.substrate_changed.connect(
                self._on_worker_substrate_changed)
        self.cognitive_worker.error_occurred.connect(self.handle_gemini_error)

        if not getattr(self, 'is_paused', False) and getattr(self.cognitive_worker, 'available', False):
            tools = self.cerebrum.get_all_tool_declarations()
            self.cognitive_worker.start_session(self.system_prompt, tools=tools)
            if getattr(self, '_restored_session_messages', None) and hasattr(self.cognitive_worker, 'set_session_history'):
                try:
                    self.cognitive_worker.set_session_history(self._restored_session_messages)
                    logging.info(
                        f"Restored {len(self._restored_session_messages)} session turns into cognitive worker for Agent {self.agent_id}")
                except Exception as e:
                    logging.warning(
                        f"Failed to restore cached session turns into worker for Agent {self.agent_id}: {e}")
                self._restored_session_messages = None
        if hasattr(self.cognitive_worker, "get_substrate_info"):
            try:
                snap = self.cognitive_worker.get_substrate_info()
                self.active_substrate = snap
                if getattr(self, "_last_reported_substrate", None) is None:
                    self._last_reported_substrate = snap
            except Exception:
                pass

    def _get_interjection_lock(self):
        if not hasattr(self, '_interjection_lock') or self._interjection_lock is None:
            self._interjection_lock = threading.Lock()
        return self._interjection_lock

    def _get_pending_interjections(self):
        if not hasattr(self, '_pending_interjections') or self._pending_interjections is None:
            self._pending_interjections = []
        return self._pending_interjections

    def _get_thought_card_lock(self):
        if not hasattr(self, '_thought_card_lock') or self._thought_card_lock is None:
            self._thought_card_lock = threading.RLock()
        return self._thought_card_lock

    def _get_speech_lock(self):
        if not hasattr(self, '_speech_lock') or self._speech_lock is None:
            self._speech_lock = threading.RLock()
        return self._speech_lock

    def _append_to_thought_card(self, entry_text: str):
        """Appends a thought or tool execution line to the active thoughts card."""
        clean_entry = entry_text.strip() if entry_text else ""
        if not clean_entry:
            return
        with self._get_thought_card_lock():
            entries = getattr(self, '_active_thought_entries', None)
            if entries is None:
                entries = []
                self._active_thought_entries = entries
            entries.append(clean_entry)
            combined = "\n\n".join(entries)

            card_id = getattr(self, '_active_thought_card_id', None)
            history_mgr = getattr(self, 'chat_history_manager', None)
            if card_id is None:
                if history_mgr:
                    try:
                        record = history_mgr.add_message(sender="Thoughts", content=combined)
                        card_id = record.get("id")
                    except Exception as e:
                        logging.error(f"Failed to persist thoughts card: {e}", exc_info=True)
                if card_id is None:
                    seq = getattr(self, '_fallback_thought_card_seq', -1)
                    card_id = seq
                    self._fallback_thought_card_seq = seq - 1
                self._active_thought_card_id = card_id
            else:
                if history_mgr and isinstance(card_id, int) and card_id > 0:
                    try:
                        history_mgr.update_message(card_id, content=combined)
                    except Exception as e:
                        logging.error(f"Failed to update thoughts card: {e}", exc_info=True)

            sig = getattr(self, 'on_thought_card_updated', None)
            if sig is not None:
                sig.emit(card_id, combined, False)

    def _collapse_active_thought_card(self):
        """Collapses and seals the currently active thoughts card, if one is open."""
        with self._get_thought_card_lock():
            card_id = getattr(self, '_active_thought_card_id', None)
            if card_id is None:
                return
            entries = getattr(self, '_active_thought_entries', None) or []
            combined = "\n\n".join(entries)
            self._active_thought_card_id = None
            self._active_thought_entries = []

            sig = getattr(self, 'on_thought_card_updated', None)
            if sig is not None:
                sig.emit(card_id, combined, True)

    def _dispatch_speaker_payload(self, name: str, result_str: str):
        """Processes Speaker speak_aloud/output_text JSON payload immediately, returning replacement text."""
        if not name.startswith("Speaker_") or not isinstance(result_str, str):
            return None
        stripped = result_str.lstrip()
        if not stripped.startswith("{"):
            return None
        try:
            payload = json.loads(stripped)
        except Exception as e:
            logging.debug(
                f"Expected valid JSON from Speaker tool but failed to parse: {e}")
            return None

        action = payload.get("action")
        if action == "trigger_speak_aloud":
            self._speaker_invoked_in_cycle = True
            self._collapse_active_thought_card()
            self.handle_gemini_speech(payload.get("text", ""))
            return "Speech queued."
        if action == "trigger_output_text":
            self._speaker_invoked_in_cycle = True
            self._collapse_active_thought_card()
            self.append_to_conversation("Agent", payload.get("text", ""), message_type="text")
            return "Text output to GUI."
        return None

    def _format_interjection_payload(self, text: str) -> str:
        return (
            f"[USER INTERJECTION]\n"
            f"{text}\n\n"
            f"[CRITICAL CONTINUITY DIRECTIVE: This is a user interjection submitted while you were working. "
            f"Address or incorporate this interjection cleanly (if answering a question, reply briefly and resume; "
            f"if given a parameter correction such as filename/path/number, apply it to your next calls). "
            f"Do NOT let this interjection derail your ongoing thought process, active task, or intended actions "
            f"unless the user explicitly instructed you to stop, cancel, or switch tasks. "
            f"If tool calls were paused, re-invoke them immediately with updated arguments unless cancelled.]"
        )

    @property
    def agent_uid(self) -> str:
        from core.uid_generator import generate_agent_uid, is_valid_agent_uid
        uid = self.settings_manager.get("core.agent.uid", "")
        if not uid or not is_valid_agent_uid(uid):
            uid = generate_agent_uid()
            self.settings_manager.set("core.agent.uid", uid)
            self.settings_manager.save()
        return uid

    def _extract_prospective_block(self, prompt: str) -> Optional[str]:
        from core.prompt_context import MEMORY_BEGIN, MEMORY_END
        text = prompt or ""
        m_begin = text.find(MEMORY_BEGIN)
        if m_begin < 0:
            return None
        m_end = text.find(MEMORY_END, m_begin)
        if m_end < 0:
            return None
        dynamic_slice = text[m_begin + len(MEMORY_BEGIN):m_end]
        prosp_idx = dynamic_slice.find("--- Morphological Memory (Prospective Attractors")
        if prosp_idx < 0:
            return None
        extracted = dynamic_slice[prosp_idx:].strip()
        return extracted or None

    def _enqueue_system_notification(self, message: str, metadata: Optional[Dict[str, Any]] = None):
        """Queues a structured `[SYSTEM_NOTIFICATION]` for delivery on the agent's next turn."""
        if not isinstance(message, str) or not message.strip():
            return
        clean = message.strip()
        q = getattr(self, "_system_notifications", None)
        if not isinstance(q, list):
            q = []
            self._system_notifications = q
        q.append({"message": clean, "metadata": dict(metadata or {})})
        existing = getattr(self, "last_action_result", None) or ""
        if clean not in existing:
            self.last_action_result = f"{existing}\n{clean}".strip() if existing else clean

    def _build_organ_context(self, turn_kind: str = "user") -> OrganContext:
        """Builds an immutable `OrganContext` snapshot for Pillar 7 Mind Organ hooks."""
        fatigue = 0.0
        try:
            if hasattr(self, "get_fatigue"):
                fatigue = float(self.get_fatigue())
        except Exception:
            fatigue = 0.0
        low_token = False
        sm = getattr(self, "settings_manager", None)
        if sm is not None and hasattr(sm, "get"):
            try:
                low_token = bool(sm.get("core.low-token-mode", False))
            except Exception:
                low_token = False
        substrate = None
        worker = getattr(self, "cognitive_worker", None) or getattr(self, "gemini_worker", None)
        if worker is not None and hasattr(worker, "get_substrate_info"):
            try:
                substrate = worker.get_substrate_info()
            except Exception:
                substrate = None
        valid_kind = turn_kind if turn_kind in ("wake_up", "user", "pulse", "sleep", "contemplate") else "user"
        return OrganContext(
            agent_id=str(getattr(self, "agent_id", None) or "default"),
            turn_kind=valid_kind,  # type: ignore[arg-type]
            fatigue_ratio=fatigue,
            low_token_mode=low_token,
            active_substrate=substrate,
        )

    def build_system_prompt(self):
        from core.prompt_context import (
            MEMORY_BEGIN,
            compute_prompt_byte_breakdown,
            fit_system_prompt_with_stats,
            format_prompt_footprint,
            inject_organ_fragments_into_memory_block,
            prompt_byte_limit,
            split_system_prompt_for_caching,
        )

        parts = []
        dynamic_memory = ""
        if hasattr(self.mempalace_manager, "get_l0_identity") and hasattr(self.mempalace_manager, "wake_up_dynamic"):
            l0 = self.mempalace_manager.get_l0_identity()
            if l0:
                parts.append(l0)
            dynamic_memory = self.mempalace_manager.wake_up_dynamic()
        else:
            wake_text = self.mempalace_manager.wake_up()
            idx = wake_text.find(MEMORY_BEGIN)
            if idx >= 0:
                head = wake_text[:idx].rstrip()
                if head:
                    parts.append(head)
                dynamic_memory = wake_text[idx:]
            elif wake_text:
                parts.append(wake_text)

        # NOTE: [AGENT IDENTIFIER] is intentionally NOT in the static prefix (KV-cache invariance
        # across channels); it is injected into CHATROOM turn context instead.
        manual = self.cerebrum.get_agent_manual()
        if manual:
            parts.append(manual.rstrip())
        if self.settings_manager.get("core.low-token-mode", False):
            parts.append(
                "[SYSTEM STATE: LOW TOKEN MODE IS ACTIVE]\n"
                "- Keep spoken and text responses brief.\n"
                "- Multimodal processing is disabled (text-only LLM mode).\n"
                "- Fatigue limit is halved and subagents are disabled; keep cycles short."
            )
        if dynamic_memory:
            parts.append(dynamic_memory)

        assembled_prompt = "\n\n".join(parts)
        tools = self.cerebrum.get_all_tool_declarations()

        # Priority-arbitrated Pillar 7 Mind Organ injection strictly inside MEMORY_BEGIN..MEMORY_END
        inj_stats = {"interoception_bytes": 0, "playbook_bytes": 0, "dropped_count": 0, "dropped_bytes": 0}
        total_limit = None
        try:
            total_limit = prompt_byte_limit(self.settings_manager, tools)
        except Exception:
            total_limit = None
        organ_host = getattr(self, "organ_host", None)
        if organ_host is not None and MEMORY_BEGIN in assembled_prompt:
            try:
                static_part, _ = split_system_prompt_for_caching(assembled_prompt)
                max_dynamic_bytes = (
                    max(0, total_limit - len(static_part.encode("utf-8")) - 64)
                    if isinstance(total_limit, int)
                    else None
                )
                wake_ctx = self._build_organ_context("wake_up")
                wake_bundle = organ_host.collect_wake_fragments(wake_ctx)
                # Mark elapsed morphological decay delta as observed after wake consumption
                mp_mgr = getattr(self, "mempalace_manager", None)
                if mp_mgr is not None and hasattr(mp_mgr, "mark_decay_delta_observed"):
                    try:
                        mp_mgr.mark_decay_delta_observed()
                    except Exception:
                        pass
                if wake_bundle.interoception_fragments or wake_bundle.playbook_fragments:
                    assembled_prompt, inj_stats = inject_organ_fragments_into_memory_block(
                        assembled_prompt,
                        interoception_fragments=wake_bundle.interoception_fragments,
                        playbook_fragments=wake_bundle.playbook_fragments,
                        max_dynamic_bytes=max_dynamic_bytes,
                    )
                    ts = getattr(self, "telemetry_store", None)
                    if ts is not None and inj_stats.get("dropped_count", 0) > 0:
                        ts.record_truncation(
                            category="organ_budget",
                            dropped_count=inj_stats["dropped_count"],
                            dropped_bytes=inj_stats["dropped_bytes"],
                        )
            except Exception as _org_wake_err:
                logging.warning(f"CognitiveOrganHost wake injection warning: {_org_wake_err}")

        # Deterministic Active Inference expiry sweep on wake-up (fail-soft; never blocks startup)
        try:
            self.sweep_expired_predictions()
        except Exception as _ai_wake_err:
            logging.warning(f"Active Inference wake expiry sweep warning: {_ai_wake_err}")

        self.system_prompt, fit_stats = fit_system_prompt_with_stats(
            assembled_prompt, self.settings_manager, tools
        )
        self._last_fit_stats = dict(fit_stats)
        self._last_organ_budget_stats = dict(inj_stats)
        self._last_prompt_breakdown = compute_prompt_byte_breakdown(
            self.system_prompt,
            tools,
            budget_limit=total_limit,
            organ_stats=inj_stats,
        )
        ts = getattr(self, "telemetry_store", None)
        if ts is not None and fit_stats.get("truncated", 0) > 0:
            ts.record_truncation(
                category="system_prompt",
                dropped_count=1,
                dropped_bytes=fit_stats.get("dropped_bytes", 0),
            )
        self._last_prospective_context = self._extract_prospective_block(self.system_prompt)
        self._pending_prospective_refresh = None
        logging.info(f"Built system prompt: {format_prompt_footprint(self.system_prompt, tools)}")

    def _format_prospective_refresh_delta(self, context: str) -> str:
        """Format and bound a prospective attractor delta for dynamic turn-level injection."""
        norm_ctx = (context or "").strip()
        if not norm_ctx:
            return ""
        max_chars = 2400
        mp = getattr(self, "mempalace_manager", None)
        if mp is not None and hasattr(mp, "_get_budget") and callable(mp._get_budget):
            try:
                raw_budget = mp._get_budget("prospective_max_chars", 900)
                if isinstance(raw_budget, int) and not isinstance(raw_budget, bool) and raw_budget > 0:
                    max_chars = raw_budget
            except Exception:
                max_chars = 2400
        else:
            sm = getattr(self, "settings_manager", None)
            if sm is not None:
                try:
                    if bool(sm.get("core.low-token-mode", False)):
                        max_chars = 1200
                except Exception:
                    pass
        max_chars = max(100, max_chars)
        header = "[Prospective Memory Refresh — Updated Attractors (Supersedes earlier prospective anchors)]:"
        if norm_ctx.startswith("[Prospective Memory Refresh"):
            formatted = norm_ctx
        else:
            formatted = f"{header}\n{norm_ctx}"
        if len(formatted) > max_chars:
            formatted = formatted[: max(0, max_chars - 3)].rstrip() + "..."
        return formatted

    def consume_pending_prospective_refresh(self) -> str:
        """Pop and return any queued prospective attractor delta for dynamic turn injection."""
        pending = getattr(self, "_pending_prospective_refresh", None)
        self._pending_prospective_refresh = None
        return pending.strip() if isinstance(pending, str) and pending.strip() else ""

    def deliver_memory_refresh(self, context) -> str:
        """Queue a KV-cache-safe turn-level prospective memory refresh delta.

        Avoids mutating `system_prompt` or calling `worker.update_system_instruction()`
        mid-session so static+dynamic system prefixes and rolling conversation history
        prompt caches remain immutable across the waking session.
        """
        norm_ctx = (context or "").strip()
        if not norm_ctx:
            return ""
        if norm_ctx == getattr(self, "_last_prospective_context", None):
            return ""
        delta = self._format_prospective_refresh_delta(norm_ctx)
        self._pending_prospective_refresh = delta
        self._last_prospective_context = norm_ctx
        return delta

    def _teardown_worker(self):
        if self.gemini_worker:
            try:
                if hasattr(self.gemini_worker, 'abort'):
                    self.gemini_worker.abort()
                if hasattr(self.gemini_worker, 'stop_session'):
                    self.gemini_worker.stop_session()
                if hasattr(self.gemini_worker, 'thought_received'):
                    try:
                        self.gemini_worker.thought_received.disconnect(self.handle_gemini_thought)
                    except Exception:
                        pass
                if hasattr(self.gemini_worker, 'usage_reported'):
                    try:
                        self.gemini_worker.usage_reported.disconnect(self.record_api_usage)
                    except Exception:
                        pass
                if hasattr(self.gemini_worker, 'tokens_consumed'):
                    try:
                        self.gemini_worker.tokens_consumed.disconnect(self.add_fatigue)
                    except Exception:
                        pass
                if hasattr(self.gemini_worker, 'speech_received'):
                    try:
                        self.gemini_worker.speech_received.disconnect(self.handle_gemini_speech)
                    except Exception:
                        pass
                if hasattr(self.gemini_worker, 'substrate_changed'):
                    try:
                        self.gemini_worker.substrate_changed.disconnect(self._on_worker_substrate_changed)
                    except Exception:
                        pass
                if hasattr(self.gemini_worker, 'error_occurred'):
                    try:
                        self.gemini_worker.error_occurred.disconnect(self.handle_gemini_error)
                    except Exception:
                        pass
            except Exception as e:
                logging.debug(f"Error during worker cleanup: {e}")
            self.gemini_worker = None

    def reload_engrams(self) -> bool:
        """Per-agent Tier 2 Engram hot-reload (Pillar 2 tools + Pillar 7 Mind Organs), deferred if thinking."""
        if getattr(self, "is_thinking", False) or (
            getattr(self, "gemini_worker", None)
            and getattr(self.gemini_worker, "is_processing", False)
        ):
            logging.info(
                f"Agent {self.agent_id} is actively thinking. Deferring Engram reload until thought completion."
            )
            self._pending_engram_reload = True
            return False

        cerebrum = getattr(self, "cerebrum", None)
        if cerebrum is not None and hasattr(cerebrum, "reload_skills"):
            try:
                cerebrum.reload_skills()
            except Exception as _tool_reload_err:
                logging.warning(f"Cerebrum reload_skills warning during Engram reload: {_tool_reload_err}")

        organ_host = getattr(self, "organ_host", None)
        if organ_host is not None and hasattr(organ_host, "reload"):
            try:
                organ_host.reload()
            except Exception as _org_reload_err:
                logging.warning(f"CognitiveOrganHost reload warning during Engram reload: {_org_reload_err}")

        pulse_engine = getattr(self, "pulse_engine", None)
        if cerebrum is not None and pulse_engine is not None and hasattr(cerebrum, "register_pulse_triggers"):
            try:
                cerebrum.register_pulse_triggers(pulse_engine)
            except Exception as _pulse_reload_err:
                logging.warning(f"Pulse trigger refresh warning during Engram reload: {_pulse_reload_err}")

        if getattr(self, "mempalace_manager", None) is not None and hasattr(self, "build_system_prompt"):
            try:
                self.build_system_prompt()
            except Exception as _prompt_reload_err:
                logging.warning(f"System prompt rebuild warning during Engram reload: {_prompt_reload_err}")

        worker = getattr(self, "cognitive_worker", None) or getattr(self, "gemini_worker", None)
        if (
            not getattr(self, "is_paused", False)
            and worker is not None
            and getattr(worker, "available", False)
            and hasattr(worker, "start_session")
            and cerebrum is not None
        ):
            try:
                tools = cerebrum.get_all_tool_declarations()
                worker.start_session(getattr(self, "system_prompt", ""), tools=tools, clear_history=False)
            except Exception as _worker_reload_err:
                logging.warning(f"Worker session refresh warning during Engram reload: {_worker_reload_err}")

        return True

    def restart_worker(self):
        if self.is_thinking or (self.gemini_worker and getattr(self.gemini_worker, 'is_processing', False)):
            logging.info(
                f"Agent {self.agent_id} is actively thinking. Deferring worker restart until thought process completes.")
            self._pending_settings_reload = True
            return
        self.reload_settings()

    def reload_settings(self):
        if self.is_thinking or (self.gemini_worker and getattr(self.gemini_worker, 'is_processing', False)):
            logging.info(
                f"Agent {self.agent_id} is actively thinking. Deferring settings reload until thought process completes.")
            self._pending_settings_reload = True
            return

        self.settings_manager.settings = self.settings_manager.load_settings()
        self.is_paused = self.settings_manager.get("core.paused", False)
        self.mempalace_manager.reload_settings()
        try:
            self.get_perception_buffer()
        except Exception:
            pass
        organ_host = getattr(self, "organ_host", None)
        if organ_host is not None:
            try:
                organ_host.reload()
            except Exception as _org_reload_err:
                logging.warning(f"CognitiveOrganHost reload warning: {_org_reload_err}")
        self.build_system_prompt()
        self.cerebrum.reload_skills()
        if hasattr(self, 'pulse_engine') and self.pulse_engine:
            self.cerebrum.register_pulse_triggers(self.pulse_engine)
            if hasattr(self.pulse_engine, 'reset_whatsapp_slowdown'):
                self.pulse_engine.reset_whatsapp_slowdown()
            if hasattr(self.pulse_engine, 'reset_email_slowdown'):
                self.pulse_engine.reset_email_slowdown(cancel_if_disabled=True)

        provider = self.settings_manager.get("core.api-provider", "gemini")
        registry = self._get_worker_registry()
        expected_cls = registry.resolve_worker_class(
            provider,
            agent_id=self.agent_id,
            settings_manager=self.settings_manager,
        )

        worker_mismatch = False
        if self.cognitive_worker is None:
            worker_mismatch = True
        elif type(self.cognitive_worker) is not expected_cls:
            worker_mismatch = True
        elif not getattr(self.cognitive_worker, 'available', False):
            worker_mismatch = True
        elif hasattr(self.cognitive_worker, 'matches_api_key') and not self.cognitive_worker.matches_api_key(self.settings_manager):
            worker_mismatch = True

        if worker_mismatch:
            history = None
            if self.cognitive_worker and hasattr(self.cognitive_worker, 'get_session_history'):
                try:
                    history = self.cognitive_worker.get_session_history()
                except Exception as e:
                    logging.warning(f"Error exporting session history before worker swap: {e}")
            self._teardown_worker()
            self.init_worker()
            if history and self.cognitive_worker and hasattr(self.cognitive_worker, 'set_session_history'):
                try:
                    self.cognitive_worker.set_session_history(history)
                except Exception as e:
                    logging.warning(f"Error restoring session history after worker swap: {e}")
        else:
            if not self.is_paused and self.cognitive_worker and getattr(self.cognitive_worker, 'available', False):
                tools = self.cerebrum.get_all_tool_declarations()
                self.cognitive_worker.start_session(self.system_prompt, tools=tools, clear_history=False)

        try:
            from core.cognitive_tiers import resolve_active_tier
            self.on_cognitive_tier_changed.emit(resolve_active_tier(self.settings_manager))
        except Exception:
            pass

    def get_cognitive_tier(self) -> str:
        from core.cognitive_tiers import resolve_active_tier
        return resolve_active_tier(self.settings_manager)

    def set_cognitive_tier(self, tier: str) -> str:
        """Switches the active cognitive tier ('powerful', 'balanced', or 'light') cleanly."""
        from core.cognitive_tiers import normalize_cognitive_tier
        target_tier = normalize_cognitive_tier(tier)
        self.settings_manager.set("core.cognitive-tier", target_tier)
        if target_tier in ("powerful", "balanced") and self.settings_manager.get("core.low-token-mode", False):
            self.settings_manager.set("core.low-token-mode", False)
        self.settings_manager.save()
        self.on_cognitive_tier_changed.emit(target_tier)
        self.reload_settings()
        return target_tier

    def set_busy_state(self, busy: bool, speaking: bool = False):
        self.is_busy = busy
        self.on_busy_state_changed.emit(busy, speaking)

    def _get_usage_telemetry_lock(self):
        lock = getattr(self, "_usage_telemetry_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._usage_telemetry_lock = lock
        return lock

    def _resolve_turn_kind_for_telemetry(self) -> str:
        if bool(getattr(self, "_is_sleep_cycle", False)):
            return "sleep"
        worker = getattr(self, "cognitive_worker", None) or getattr(self, "gemini_worker", None)
        if worker is not None and hasattr(worker, "get_turn_effort_override"):
            try:
                if worker.get_turn_effort_override() is not None:
                    return "contemplate"
            except Exception:
                pass
        return "user" if getattr(self, "_is_user_interaction", False) else "pulse"

    def record_api_usage(self, usage, *, turn_kind: str = None) -> None:
        """Records structured real API & prompt-cache telemetry from `worker.usage_reported`.

        Writes the rich row to `telemetry_store.token_consumption` and marks the matching
        `fatigue_delta_tokens` so the immediately following `tokens_consumed -> add_fatigue()`
        signal does not double-record a fallback row.
        """
        if usage is None:
            return
        try:
            if isinstance(usage, dict):
                provider_id = str(usage.get("provider_id", "") or "")
                model_id = str(usage.get("model_id", "") or "")
                prompt_tokens = max(0, int(usage.get("prompt_tokens", 0) or 0))
                cached_read_tokens = max(0, int(usage.get("cached_read_tokens", 0) or 0))
                cache_write_tokens = max(0, int(usage.get("cache_write_tokens", 0) or 0))
                output_tokens = max(0, int(usage.get("output_tokens", 0) or 0))
                thoughts_tokens = max(0, int(usage.get("thoughts_tokens", 0) or 0))
                total_api_tokens = max(0, int(usage.get("total_api_tokens", 0) or 0))
                effective_billed_tokens = max(0, int(usage.get("effective_billed_tokens", 0) or 0))
                fatigue_delta = max(0, int(usage.get("fatigue_delta_tokens", 0) or 0))
            else:
                provider_id = str(getattr(usage, "provider_id", "") or "")
                model_id = str(getattr(usage, "model_id", "") or "")
                prompt_tokens = max(0, int(getattr(usage, "prompt_tokens", 0) or 0))
                cached_read_tokens = max(0, int(getattr(usage, "cached_read_tokens", 0) or 0))
                cache_write_tokens = max(0, int(getattr(usage, "cache_write_tokens", 0) or 0))
                output_tokens = max(0, int(getattr(usage, "output_tokens", 0) or 0))
                thoughts_tokens = max(0, int(getattr(usage, "thoughts_tokens", 0) or 0))
                total_api_tokens = max(0, int(getattr(usage, "total_api_tokens", 0) or 0))
                effective_billed_tokens = max(0, int(getattr(usage, "effective_billed_tokens", 0) or 0))
                fatigue_delta = max(0, int(getattr(usage, "fatigue_delta_tokens", 0) or 0))
        except Exception:
            return

        sm = getattr(self, "settings_manager", None)
        if not provider_id and sm is not None:
            try:
                provider_id = str(sm.get("core.api-provider", "") or "")
            except Exception:
                provider_id = ""
        low_token = False
        if sm is not None:
            try:
                low_token = bool(sm.get("core.low-token-mode", False))
            except Exception:
                low_token = False

        eff_turn_kind = turn_kind or self._resolve_turn_kind_for_telemetry()
        ts = getattr(self, "telemetry_store", None)
        recorded = False
        if ts is not None and (
            fatigue_delta > 0
            or total_api_tokens > 0
            or effective_billed_tokens > 0
            or prompt_tokens > 0
            or output_tokens > 0
        ):
            try:
                ts.record_token_consumption(
                    tokens=fatigue_delta if fatigue_delta > 0 else (effective_billed_tokens or total_api_tokens),
                    turn_kind=eff_turn_kind,
                    provider_id=provider_id,
                    low_token_mode=low_token,
                    prompt_tokens=prompt_tokens,
                    cached_read_tokens=cached_read_tokens,
                    cache_write_tokens=cache_write_tokens,
                    output_tokens=output_tokens,
                    thoughts_tokens=thoughts_tokens,
                    total_api_tokens=total_api_tokens,
                    effective_billed_tokens=effective_billed_tokens,
                    model_id=model_id,
                )
                recorded = True
            except Exception:
                recorded = False

        if recorded and fatigue_delta > 0 and eff_turn_kind != "subagent":
            now_m = time.monotonic()
            tid = threading.get_ident()
            with self._get_usage_telemetry_lock():
                pending = getattr(self, "_pending_usage_telemetry_deltas", None)
                if pending is None:
                    pending = []
                    self._pending_usage_telemetry_deltas = pending
                pending[:] = [item for item in pending if (now_m - item[2]) <= 5.0]
                pending.append((tid, fatigue_delta, now_m))

    def add_fatigue(self, tokens: int):
        tok_val = int(tokens) if isinstance(tokens, (int, float)) and not isinstance(tokens, bool) else 0
        already_recorded = False
        if tok_val > 0:
            now_m = time.monotonic()
            tid = threading.get_ident()
            with self._get_usage_telemetry_lock():
                pending = getattr(self, "_pending_usage_telemetry_deltas", None)
                if pending:
                    pending[:] = [item for item in pending if (now_m - item[2]) <= 5.0]
                    for idx, (p_tid, p_delta, _p_ts) in enumerate(pending):
                        if p_tid == tid and p_delta == tok_val:
                            pending.pop(idx)
                            already_recorded = True
                            break
                    if not already_recorded:
                        for idx, (_p_tid, p_delta, _p_ts) in enumerate(pending):
                            if p_delta == tok_val:
                                pending.pop(idx)
                                already_recorded = True
                                break

        ts = getattr(self, "telemetry_store", None)
        if ts is not None and tok_val > 0 and not already_recorded:
            try:
                is_sleep = bool(getattr(self, "_is_sleep_cycle", False))
                turn_kind = "sleep" if is_sleep else ("user" if getattr(self, "_is_user_interaction", False) else "pulse")
                sm = getattr(self, "settings_manager", None)
                provider = str(sm.get("core.api-provider", "") or "") if sm is not None else ""
                low_token = bool(sm.get("core.low-token-mode", False)) if sm is not None else False
                ts.record_token_consumption(
                    tokens=tok_val,
                    turn_kind=turn_kind,
                    provider_id=provider,
                    low_token_mode=low_token,
                )
            except Exception:
                pass
        if getattr(self, '_is_sleep_cycle', False):
            return
        tok_delta = int(tokens or 0)
        if tok_delta > 0:
            prev_burn = float(getattr(self, "_burn_velocity_ewma", 0.0) or 0.0)
            if prev_burn <= 0.0:
                self._burn_velocity_ewma = float(tok_delta)
            else:
                self._burn_velocity_ewma = (0.35 * float(tok_delta)) + (0.65 * prev_burn)
        self.session_fatigue_tokens = getattr(self, 'session_fatigue_tokens', 0) + tokens
        self.current_task_weight = self.session_fatigue_tokens
        self._write_somatic_state()
        self.save_session_state()

    def get_fatigue(self) -> float:
        limit = self.settings_manager.get("core.somatic.token-usage-limit") if hasattr(self, 'settings_manager') and self.settings_manager else None
        if limit is None and hasattr(self, 'settings_manager') and self.settings_manager:
            limit = self.settings_manager.get("core.somatic.session-token-cap", 400000.0)
        limit = float(limit or 400000.0)
        is_low_token = self.settings_manager.get("core.low-token-mode", False) if hasattr(self, 'settings_manager') and self.settings_manager else False
        max_tokens = (limit / 2.0) if is_low_token else limit
        if max_tokens <= 0:
            return 0.0
        return min(getattr(self, 'session_fatigue_tokens', 0) / max_tokens, 1.0)

    def _get_numeric_somatic_setting(self, key: str, default: float, min_val: float = 1.0) -> float:
        sm = getattr(self, "settings_manager", None)
        if not sm:
            return default
        try:
            val = sm.get(key, default)
        except Exception:
            return default
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return default
        val_f = float(val)
        return val_f if val_f >= min_val else default

    def get_session_raw_message_count(self) -> int:
        worker = getattr(self, "gemini_worker", None)
        if worker and hasattr(worker, "get_session_history"):
            try:
                hist = worker.get_session_history()
                if isinstance(hist, list):
                    return len(hist)
            except Exception:
                pass
        restored = getattr(self, "_restored_session_messages", None)
        if isinstance(restored, list):
            return len(restored)
        return 0

    def has_unconsolidated_session(
        self,
        min_fatigue: float = 0.0,
        min_episodes: int = 1,
        min_messages: int = 2,
    ) -> bool:
        raw_ep = getattr(self, "session_episodes", 0)
        episodes = int(raw_ep) if isinstance(raw_ep, (int, float)) and not isinstance(raw_ep, bool) else 0
        raw_msgs = self.get_session_raw_message_count()
        if episodes >= min_episodes or raw_msgs >= min_messages:
            return True
        if min_fatigue > 0.0:
            try:
                if self.get_fatigue() >= min_fatigue:
                    return True
            except Exception:
                pass
        return False

    def has_active_background_work(self) -> bool:
        if self._is_truly_busy():
            return True
        subagents = getattr(self, "active_subagents", None)
        if isinstance(subagents, dict) and len(subagents) > 0:
            return True
        cerebrum = getattr(self, "cerebrum", None)
        tools = getattr(cerebrum, "tools", None) if cerebrum is not None else None
        if isinstance(tools, dict):
            term_tool = tools.get("Terminal")
            term_tasks = getattr(term_tool, "tasks", None) if term_tool is not None else None
            if isinstance(term_tasks, dict):
                for task in term_tasks.values():
                    if isinstance(task, dict):
                        proc = task.get("process")
                        if proc is not None and hasattr(proc, "poll") and proc.poll() is None:
                            return True
            sys_tool = tools.get("System")
            backup_mgr = getattr(sys_tool, "backup_manager", None) if sys_tool is not None else None
            backup_tasks = getattr(backup_mgr, "tasks", None) if backup_mgr is not None else None
            if isinstance(backup_tasks, dict):
                for bt in backup_tasks.values():
                    if getattr(bt, "status", None) == "running":
                        return True
        return False

    def is_user_drafting(self, window_seconds: float = 240.0, now_ts: Optional[float] = None) -> bool:
        if not bool(getattr(self, "_draft_has_text", False)):
            return False
        edited_at = getattr(self, "_draft_last_edited_at", 0.0)
        if not isinstance(edited_at, (int, float)) or isinstance(edited_at, bool) or edited_at <= 0:
            return False
        now = time.time() if now_ts is None else now_ts
        return (now - float(edited_at)) < window_seconds

    @staticmethod
    def _is_sleep_channel_header(text: Any) -> bool:
        """Return True strictly when `text` starts with the system sleep channel header."""
        s = str(text or "").lstrip()
        return s.startswith("[CHANNEL: SYSTEM_CONTEMPLATION]")

    def has_queued_user_or_sleep_event(self) -> bool:
        queue = getattr(self, "event_queue", None)
        if not isinstance(queue, list):
            return False
        for ev in list(queue):
            if not isinstance(ev, dict):
                continue
            if ev.get("type") == "input":
                return True
            ev_purpose = str(ev.get("purpose", "") or "")
            ev_purpose_lower = ev_purpose.lower()
            if (
                ev_purpose == "Memory consolidation cycle"
                or "memory consolidation" in ev_purpose_lower
                or "sleep cycle" in ev_purpose_lower
                or self._is_sleep_channel_header(ev.get("text", ""))
            ):
                return True
        return False

    @staticmethod
    def _parse_hhmm_minutes(raw_val: Any, default_minutes: int) -> int:
        if not isinstance(raw_val, str) or ":" not in raw_val:
            return default_minutes
        try:
            hh_s, mm_s = raw_val.strip().split(":", 1)
            hh = int(hh_s)
            mm = int(mm_s)
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                return hh * 60 + mm
        except (ValueError, TypeError):
            pass
        return default_minutes

    def is_in_quiet_hours(self, now_dt: Optional[datetime] = None) -> bool:
        sm = getattr(self, "settings_manager", None)
        enabled = True
        start_raw = "22:00"
        end_raw = "06:00"
        if sm:
            try:
                cfg_enabled = sm.get("core.somatic.quiet-hours-enabled", True)
                if isinstance(cfg_enabled, bool):
                    enabled = cfg_enabled
                elif cfg_enabled is not None:
                    enabled = bool(cfg_enabled)
                start_raw = sm.get("core.somatic.quiet-hours-start", "22:00")
                end_raw = sm.get("core.somatic.quiet-hours-end", "06:00")
            except Exception:
                pass
        if not enabled:
            return False
        dt = now_dt or datetime.now()
        now_m = dt.hour * 60 + dt.minute
        start_m = self._parse_hhmm_minutes(start_raw, 22 * 60)
        end_m = self._parse_hhmm_minutes(end_raw, 6 * 60)
        if start_m == end_m:
            return False
        if start_m < end_m:
            return start_m <= now_m < end_m
        return now_m >= start_m or now_m < end_m

    def compute_sleep_pressure(
        self,
        now_ts: Optional[float] = None,
        now_dt: Optional[datetime] = None,
        raw_messages_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        now = time.time() if now_ts is None else now_ts
        dt = now_dt or datetime.now()
        try:
            fatigue = float(self.get_fatigue())
        except Exception:
            fatigue = 0.0
        raw_ep = getattr(self, "session_episodes", 0)
        episodes = int(raw_ep) if isinstance(raw_ep, (int, float)) and not isinstance(raw_ep, bool) else 0
        raw_messages = (
            int(raw_messages_override)
            if raw_messages_override is not None
            else self.get_session_raw_message_count()
        )
        started_at = getattr(self, "session_started_at", None)
        if isinstance(started_at, (int, float)) and not isinstance(started_at, bool) and started_at > 0:
            wake_hours = max(0.0, (now - float(started_at)) / 3600.0)
        else:
            wake_hours = 0.0

        ep_thresh = int(self._get_numeric_somatic_setting("core.somatic.sleep-episodes-threshold", 20.0, min_val=1.0))
        msg_thresh = int(self._get_numeric_somatic_setting("core.somatic.sleep-messages-threshold", 180.0, min_val=2.0))
        wake_thresh = float(self._get_numeric_somatic_setting("core.somatic.sleep-wake-hours-threshold", 14.0, min_val=1.0))
        in_quiet = self.is_in_quiet_hours(now_dt=dt)
        milestone_eased = bool(getattr(self, "_milestone_eased", False))

        p_fatigue = min(1.0, fatigue / 0.75)
        p_episodes = min(1.0, episodes / float(ep_thresh))
        p_messages = min(1.0, raw_messages / float(msg_thresh))
        p_wake = min(1.0, wake_hours / wake_thresh)
        homeostatic = max(p_fatigue, p_episodes, p_messages, p_wake)
        non_empty = (episodes >= 1 or raw_messages >= 2)
        circadian_boost = 0.25 if (in_quiet and non_empty) else 0.0
        pressure = min(1.0, homeostatic + circadian_boost)
        drowsy = bool(non_empty and pressure >= 0.70)

        return {
            "pressure": round(pressure, 4),
            "fatigue": round(fatigue, 4),
            "episodes": episodes,
            "raw_messages": raw_messages,
            "wake_hours": round(wake_hours, 4),
            "in_quiet_hours": in_quiet,
            "milestone_eased": milestone_eased,
            "drowsy": drowsy,
            "episodes_threshold": ep_thresh,
            "messages_threshold": msg_thresh,
            "wake_hours_threshold": wake_thresh,
            "factors": {
                "fatigue": round(p_fatigue, 4),
                "episodes": round(p_episodes, 4),
                "messages": round(p_messages, 4),
                "wake_hours": round(p_wake, 4),
                "circadian_boost": circadian_boost,
            },
        }

    def evaluate_auto_sleep_gate(
        self,
        now_ts: Optional[float] = None,
        now_dt: Optional[datetime] = None,
    ) -> Tuple[bool, str]:
        now = time.time() if now_ts is None else now_ts
        dt = now_dt or datetime.now()
        if getattr(self, "is_paused", False) or getattr(self, "_pausing_in_progress", False):
            return False, "paused"
        if getattr(self, "_is_sleep_cycle", False):
            return False, "already_sleeping"
        if self.has_queued_user_or_sleep_event():
            return False, "queued_event"
        if self.has_active_background_work():
            return False, "active_work"
        if self.is_user_drafting(now_ts=now):
            return False, "user_drafting"

        fatigue = float(self.get_fatigue())
        if fatigue < 1.0 and not self.has_unconsolidated_session(min_episodes=1, min_messages=2):
            return False, "empty_session"

        last_attempt = getattr(self, "_last_sleep_attempt_ts", 0.0)
        if (
            fatigue < 1.0
            and isinstance(last_attempt, (int, float))
            and not isinstance(last_attempt, bool)
            and last_attempt > 0
            and (now - float(last_attempt)) < 900.0
        ):
            return False, "retry_backoff"

        pe = getattr(self, "pulse_engine", None)
        if pe and hasattr(pe, "get_next_pending_pulse") and callable(pe.get_next_pending_pulse):
            try:
                nxt = pe.get_next_pending_pulse(now=dt)
                if isinstance(nxt, tuple) and len(nxt) == 2 and isinstance(nxt[0], datetime):
                    delta_s = (nxt[0] - dt).total_seconds()
                    if 0.0 <= delta_s < 600.0 and fatigue < 0.70:
                        return False, "imminent_pulse"
            except Exception:
                pass

        try:
            if self.get_household_budget_posture() == "cap_reached" and fatigue < 0.90:
                return False, "household_budget_cap"
        except Exception:
            pass

        return True, "ok"

    def can_auto_sleep_now(
        self,
        now_ts: Optional[float] = None,
        now_dt: Optional[datetime] = None,
    ) -> bool:
        allowed, _ = self.evaluate_auto_sleep_gate(now_ts=now_ts, now_dt=now_dt)
        return allowed

    def _build_somatic_ui_payload(
        self,
        sleeping: Optional[bool] = None,
        force_empty_session: bool = False,
        pressure_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        info = pressure_info or self.compute_sleep_pressure(
            raw_messages_override=(0 if force_empty_session else None)
        )
        is_sleeping = bool(getattr(self, "_is_sleep_cycle", False)) if sleeping is None else bool(sleeping)
        sleep_latch = getattr(self, "_sleep_latch", None)
        if not isinstance(sleep_latch, dict):
            sleep_latch = None
        drowsy = False if is_sleeping else bool(info.get("drowsy", False))
        return {
            "fatigue_pct": float(info.get("fatigue", 0.0) or 0.0) * 100.0,
            "wake_hours": float(info.get("wake_hours", 0.0) or 0.0),
            "episodes": int(info.get("episodes", 0) or 0),
            "raw_messages": int(info.get("raw_messages", 0) or 0),
            "sleep_pressure": float(info.get("pressure", 0.0) or 0.0),
            "drowsy": drowsy,
            "sleeping": is_sleeping,
            "sleep_latch": sleep_latch,
        }

    def emit_somatic_state(
        self,
        sleeping: Optional[bool] = None,
        force_empty_session: bool = False,
        pressure_info: Optional[Dict[str, Any]] = None,
    ):
        sig = getattr(self, "on_somatic_state_changed", None)
        if sig is None or not hasattr(sig, "emit"):
            return
        try:
            payload = self._build_somatic_ui_payload(
                sleeping=sleeping,
                force_empty_session=force_empty_session,
                pressure_info=pressure_info,
            )
            self._last_emitted_somatic_key = (
                payload["drowsy"],
                payload["sleeping"],
                round(payload["fatigue_pct"]),
                int(payload["wake_hours"] * 60),
                payload["episodes"],
                bool(payload["sleep_latch"]),
            )
            sig.emit(payload)
        except Exception:
            pass

    def refresh_somatic_ui_state(self):
        """Refreshes GUI somatic state on heartbeats/episodes only when visible telemetry changed."""
        sig = getattr(self, "on_somatic_state_changed", None)
        if sig is None or not hasattr(sig, "emit"):
            return
        try:
            payload = self._build_somatic_ui_payload()
            key = (
                payload["drowsy"],
                payload["sleeping"],
                round(payload["fatigue_pct"]),
                int(payload["wake_hours"] * 60),
                payload["episodes"],
                bool(payload["sleep_latch"]),
            )
            if key != getattr(self, "_last_emitted_somatic_key", None):
                self._last_emitted_somatic_key = key
                sig.emit(payload)
        except Exception:
            pass

    def _init_interoception_cadence(self):
        """Hydrates neutral relational cadence from existing somatic_state.json or derives from mirrors/chat_history."""
        from config import paths
        import os
        from core.interoception import derive_last_relational_turn_utc

        base_dir = paths.get_base_dir_for(self.agent_id)
        state_path = os.path.join(base_dir, "somatic_state.json")
        if os.path.isfile(state_path):
            try:
                with open(state_path, "r", encoding="utf-8") as fh:
                    existing = json.load(fh)
                if isinstance(existing, dict):
                    cad = existing.get("cadence")
                    if isinstance(cad, dict):
                        if cad.get("last_relational_turn_utc"):
                            self._last_relational_turn_utc = str(cad["last_relational_turn_utc"])
                        if isinstance(cad.get("solitary_pulse_streak"), int):
                            self._solitary_pulse_streak = max(0, cad["solitary_pulse_streak"])
                    if getattr(self, "session_fatigue_tokens", 0) > 0:
                        dims = existing.get("dimensions")
                        if isinstance(dims, dict) and isinstance(dims.get("token_fatigue"), dict):
                            burn = dims["token_fatigue"].get("burn_velocity_tok_per_turn")
                            if isinstance(burn, (int, float)) and not isinstance(burn, bool) and burn >= 0:
                                self._burn_velocity_ewma = float(burn)
            except Exception:
                pass

        # On fresh start or .oaa restore (where somatic_state.json is excluded), derive from mirrors/chat_history
        if not getattr(self, "_last_relational_turn_utc", None):
            mirrors = {}
            mp = getattr(self, "mempalace_manager", None)
            if mp is not None:
                try:
                    if hasattr(mp, "_load_mirrors"):
                        mirrors = mp._load_mirrors() or {}
                    elif hasattr(mp, "load_mirrors"):
                        mirrors = mp.load_mirrors() or {}
                except Exception:
                    mirrors = {}
            chat_db = os.path.join(base_dir, "chat_history.db")
            self._last_relational_turn_utc = derive_last_relational_turn_utc(
                mirrors=mirrors,
                chat_history_db_path=chat_db,
            )

    def get_burn_velocity(self) -> float:
        val = getattr(self, "_burn_velocity_ewma", 0.0)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
            return float(val)
        return 0.0

    def record_relational_turn(self, now_utc: Optional[datetime] = None) -> None:
        dt = now_utc or datetime.now(timezone.utc)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        self._last_relational_turn_utc = dt.astimezone(timezone.utc).isoformat()
        self._solitary_pulse_streak = 0

    def record_solitary_pulse(self) -> None:
        cur = getattr(self, "_solitary_pulse_streak", 0)
        self._solitary_pulse_streak = max(0, int(cur or 0)) + 1

    def get_relational_cadence(self) -> Dict[str, Any]:
        from core.interoception import compute_relational_cadence, derive_last_relational_turn_utc
        from config import paths
        import os

        last_rel = getattr(self, "_last_relational_turn_utc", None)
        if not last_rel:
            mirrors = {}
            mp = getattr(self, "mempalace_manager", None)
            if mp is not None:
                try:
                    if hasattr(mp, "_load_mirrors"):
                        mirrors = mp._load_mirrors() or {}
                    elif hasattr(mp, "load_mirrors"):
                        mirrors = mp.load_mirrors() or {}
                except Exception:
                    mirrors = {}
            try:
                base_dir = paths.get_base_dir_for(self.agent_id)
                chat_db = os.path.join(base_dir, "chat_history.db")
            except Exception:
                chat_db = None
            derived = derive_last_relational_turn_utc(mirrors=mirrors, chat_history_db_path=chat_db)
            if derived:
                self._last_relational_turn_utc = derived
                last_rel = derived
        streak = int(getattr(self, "_solitary_pulse_streak", 0) or 0)
        return compute_relational_cadence(
            last_relational_turn_utc=last_rel,
            solitary_pulse_streak=streak,
        )

    def get_sleep_cycle_snapshot(
        self,
        now_ts: Optional[float] = None,
        now_dt: Optional[datetime] = None,
        force_empty_session: bool = False,
    ) -> Dict[str, Any]:
        """Directly observes live Autonomous Sleep Cycle state without a duplicate idle tracker."""
        now = time.time() if now_ts is None else now_ts
        info = self.compute_sleep_pressure(
            now_ts=now,
            now_dt=now_dt,
            raw_messages_override=(0 if force_empty_session else None),
        )
        sm = getattr(self, "settings_manager", None)
        qh_enabled = True
        qh_start = "22:00"
        qh_end = "06:00"
        if sm is not None:
            try:
                qh_enabled = bool(sm.get("core.somatic.quiet-hours-enabled", True))
                qh_start = str(sm.get("core.somatic.quiet-hours-start", "22:00") or "22:00")
                qh_end = str(sm.get("core.somatic.quiet-hours-end", "06:00") or "06:00")
            except Exception:
                pass
        sleep_latch = getattr(self, "_sleep_latch", None)
        if not isinstance(sleep_latch, dict):
            sleep_latch = None

        idle_minutes = 0.0
        pe = getattr(self, "pulse_engine", None)
        if pe is not None:
            last_int = getattr(pe, "last_interaction_time", None)
            if isinstance(last_int, (int, float)) and not isinstance(last_int, bool) and last_int > 0:
                idle_minutes = round(max(0.0, (now - float(last_int)) / 60.0), 1)

        return {
            "pressure": info["pressure"],
            "drowsy": info["drowsy"],
            "wake_hours": info["wake_hours"],
            "episodes": info["episodes"],
            "raw_messages": info["raw_messages"],
            "in_quiet_hours": info["in_quiet_hours"],
            "quiet_hours_enabled": qh_enabled,
            "quiet_hours_window": f"{qh_start}-{qh_end}",
            "milestone_eased": info["milestone_eased"],
            "sleep_latch": dict(sleep_latch) if sleep_latch is not None else None,
            "idle_minutes": idle_minutes,
        }

    def get_perception_buffer(self):
        """Returns this orchestrator's strictly in-memory `PerceptionTraceBuffer` (synced with settings)."""
        from core.perception import PerceptionTraceBuffer
        sm = getattr(self, "settings_manager", None)
        if sm is not None and hasattr(sm, "get_perception_settings"):
            p_cfg = sm.get_perception_settings()
            target_len = int(p_cfg.get("trace_buffer_size", 5))
        else:
            target_len = 5
        buf = getattr(self, "perception_buffer", None)
        if buf is None:
            buf = PerceptionTraceBuffer(agent_id=str(getattr(self, "agent_id", None) or "default"), maxlen=target_len)
            self.perception_buffer = buf
        else:
            buf.set_maxlen(target_len)
        return buf

    def _on_worker_substrate_changed(self, snapshot):
        """Handles runtime HTTP 429 light-model fallback emitted mid-turn by a worker."""
        from core.perception import diff_substrate_snapshots
        prev = getattr(self, "_last_reported_substrate", None) or getattr(self, "active_substrate", None)
        self.active_substrate = snapshot
        delta = diff_substrate_snapshots(prev, snapshot)
        if delta is not None:
            self._last_substrate_transition = delta
            buf = self.get_perception_buffer()
            if len(buf) > 0:
                buf.update_latest(
                    substrate={
                        "provider": snapshot.provider_id,
                        "model": snapshot.model_id,
                        "thinking": snapshot.thinking_level,
                        "is_light_fallback": bool(snapshot.light_fallback_active),
                        "fallback_reason": str(snapshot.fallback_reason or ""),
                        "low_token_mode": bool(snapshot.low_token_mode),
                        "transition": delta["notice"],
                    }
                )

    def check_substrate_transition(
        self,
        *,
        consume: bool = True,
        reason_override: str = "",
    ):
        """Diffs active worker substrate against `_last_reported_substrate`.

        Returns `(current_snapshot, notice_or_none, delta_or_none)`.
        Unchanged turns return `(current_snapshot, None, None)` -> 0 extra tokens.
        """
        from core.perception import diff_substrate_snapshots
        worker = getattr(self, "cognitive_worker", None) or getattr(self, "gemini_worker", None)
        if worker is None or not hasattr(worker, "get_substrate_info"):
            return getattr(self, "active_substrate", None), None, None
        try:
            curr = worker.get_substrate_info()
        except Exception:
            return getattr(self, "active_substrate", None), None, None

        self.active_substrate = curr
        prev = getattr(self, "_last_reported_substrate", None)
        if prev is None:
            if consume:
                self._last_reported_substrate = curr
            return curr, None, None

        delta = diff_substrate_snapshots(prev, curr, reason_override=reason_override)
        if delta is None:
            return curr, None, None

        self._last_substrate_transition = delta
        if consume:
            self._last_reported_substrate = curr

        sm = getattr(self, "settings_manager", None)
        notices_enabled = True
        if sm is not None and hasattr(sm, "get"):
            try:
                notices_enabled = bool(sm.get("core.perception.substrate_notices_enabled", True))
            except Exception:
                notices_enabled = True
        return curr, (delta["notice"] if notices_enabled else None), delta

    def build_turn_perception_snapshot(
        self,
        *,
        turn_kind: str = "user",
        transition_notice: Optional[str] = None,
        modality_records=None,
    ) -> Dict[str, Any]:
        """Builds a strictly read-only Unified Turn Mind-Trace snapshot (zero touch_drawers, zero DB writes)."""
        from core.perception import (
            DEFAULT_PRIMING_THRESHOLDS,
            ModalityFidelityRecord,
            build_channel_ground_truth,
        )

        worker = getattr(self, "cognitive_worker", None) or getattr(self, "gemini_worker", None)
        snap = getattr(self, "active_substrate", None)
        if snap is None and worker is not None and hasattr(worker, "get_substrate_info"):
            try:
                snap = worker.get_substrate_info()
                self.active_substrate = snap
            except Exception:
                snap = None

        substrate_dict: Dict[str, Any] = {
            "provider": snap.provider_id if snap is not None else "",
            "model": snap.model_id if snap is not None else "",
            "thinking": snap.thinking_level if snap is not None else "low",
            "is_light_fallback": bool(snap.light_fallback_active) if snap is not None else False,
            "fallback_reason": str(snap.fallback_reason or "") if snap is not None else "",
            "low_token_mode": bool(snap.low_token_mode) if snap is not None else False,
            "transition": transition_notice,
            "contemplate_cache_miss_tokens": 0,
        }

        mod_list = []
        for rec in (modality_records or []):
            if isinstance(rec, ModalityFidelityRecord):
                mod_list.append(rec.to_dict())
            elif isinstance(rec, dict):
                mod_list.append(dict(rec))

        mp = getattr(self, "mempalace_manager", None)
        if mp is not None and hasattr(mp, "get_last_perception_diagnostics"):
            try:
                mp_diag = mp.get_last_perception_diagnostics()
            except Exception:
                mp_diag = {}
        else:
            mp_diag = {}

        priming_gate = mp_diag.get("priming_gate") or {
            "fired": False,
            "silence_reason": "not_evaluated",
            "thresholds": dict(DEFAULT_PRIMING_THRESHOLDS),
            "fired_drawers": [],
            "near_misses": [],
        }
        prospective_attractors = mp_diag.get("prospective_attractors") or {
            "active_setpoints": [],
            "min_potential": 0.25,
            "top_candidates": [],
        }

        active_organs = []
        organ_host = getattr(self, "organ_host", None)
        if organ_host is not None and hasattr(organ_host, "get_mounted_organs"):
            try:
                for mounted in organ_host.get_mounted_organs():
                    active_organs.append({
                        "organ_id": mounted.organ_id,
                        "engram_id": mounted.engram_id,
                        "organ_type": str(getattr(mounted.organ, "organ_type", "")),
                        "tier": str(mounted.resolved.tier.value if hasattr(mounted.resolved.tier, "value") else mounted.resolved.tier),
                    })
            except Exception:
                pass

        fit_stats = getattr(self, "_last_fit_stats", None) or {}
        org_stats = getattr(self, "_last_organ_budget_stats", None) or {}
        sc_stats = getattr(self, "_last_session_cache_stats", None) or {}
        truncations = {
            "fit_system_prompt_truncated": int(fit_stats.get("truncated", 0) or 0),
            "fit_system_prompt_dropped_bytes": int(fit_stats.get("dropped_bytes", 0) or 0),
            "organ_budget_dropped_count": int(org_stats.get("dropped_count", 0) or 0),
            "organ_budget_dropped_bytes": int(org_stats.get("dropped_bytes", 0) or 0),
            "media_culled_count": 0,
            "media_stripped_count": sum(
                1 for r in mod_list if r.get("ingestion_mode") == "stripped_unsupported"
            ),
            "session_cache_media_replaced_count": int(sc_stats.get("media_replaced_count", 0) or 0),
            "session_cache_clamped_turns": int(sc_stats.get("clamped_turns", 0) or 0),
        }

        inst_snap = self.get_instrument_health_snapshot()
        channel_health = build_channel_ground_truth(
            inst_snap,
            fts_status=mp_diag.get("fts_status"),
        )

        return {
            "turn_kind": str(turn_kind or "user"),
            "substrate": substrate_dict,
            "modality_fidelity": mod_list,
            "priming_gate": priming_gate,
            "prospective_attractors": prospective_attractors,
            "dialectical_memory": mp_diag.get("dialectical_memory") or {
                "superseded_damped": [],
                "contradicts_surfaced": [],
            },
            "active_organs": active_organs,
            "dynamic_byte_breakdown": dict(getattr(self, "_last_prompt_breakdown", None) or {}),
            "truncations": truncations,
            "channel_health": channel_health,
        }

    def get_instrument_health_snapshot(self) -> Dict[str, Any]:
        """Collects read-only instrument & channel health (zero network calls)."""
        sync_errors = 0
        stale_sensors = []
        mention_only_channels = 0
        anomalies = []
        observed_empty = []
        unobserved_or_filtered = []

        # 1. Explicit recorded instrument errors
        explicit_errs = getattr(self, "_instrument_errors", None)
        if isinstance(explicit_errs, dict):
            for sensor_name, err_msg in sorted(explicit_errs.items()):
                if err_msg:
                    sync_errors += 1
                    stale_sensors.append(str(sensor_name))
                    anomalies.append(f"{sensor_name}: {str(err_msg)[:120]}")
                    unobserved_or_filtered.append({
                        "channel": str(sensor_name),
                        "status": "sync_degraded",
                        "detail": str(err_msg)[:140],
                    })

        sm = getattr(self, "settings_manager", None)
        cerebrum = getattr(self, "cerebrum", None)
        tools_map = getattr(cerebrum, "tools", None) if cerebrum is not None else None
        if not isinstance(tools_map, dict):
            tools_map = {}

        # 2. Email sensor inspection (strictly when enabled)
        if sm is not None and bool(sm.get("core.tools.email", False)):
            email_tool = tools_map.get("Email")
            monitor = getattr(email_tool, "monitor", None) or getattr(self, "email_monitor", None)
            email_degraded = False
            if monitor is not None:
                c_err = int(getattr(monitor, "_consecutive_errors", 0) or 0)
                if c_err > 0:
                    email_degraded = True
                    sync_errors += 1
                    stale_sensors.append("email")
                    anomalies.append(f"Email IMAP sync error ({c_err} consecutive failure(s))")
                    unobserved_or_filtered.append({
                        "channel": "email",
                        "status": "sync_degraded",
                        "detail": f"Email IMAP sync error ({c_err} consecutive failure(s))",
                    })
            pulse_all_email = bool(sm.get("core.auto-pulse.email.pulse-all-emails", False))
            email_wl = sm.get("core.auto-pulse.email.whitelist", []) or []
            if not pulse_all_email and isinstance(email_wl, list) and len(email_wl) > 0:
                mention_only_channels += 1
                anomalies.append(f"Email auto-pulse filtered to whitelist ({len(email_wl)} rule(s))")
                unobserved_or_filtered.append({
                    "channel": "email",
                    "status": "filtered",
                    "detail": f"Email auto-pulse filtered to whitelist ({len(email_wl)} rule(s))",
                })
            elif not email_degraded:
                if pulse_all_email:
                    observed_empty.append("email")
                else:
                    unobserved_or_filtered.append({
                        "channel": "email",
                        "status": "unobserved",
                        "detail": "Email auto-pulse dormant (neither pulse-all-emails nor whitelist active)",
                    })

        # 3. WhatsApp sensor inspection (strictly when enabled)
        if sm is not None and bool(sm.get("core.tools.whatsapp", False)):
            wa_tool = tools_map.get("WhatsApp")
            daemon = getattr(wa_tool, "daemon", None) or getattr(self, "whatsapp_daemon", None)
            wa_degraded = False
            if daemon is not None:
                last_err = getattr(daemon, "last_error", None)
                proc = getattr(daemon, "process", None)
                proc_dead = proc is not None and hasattr(proc, "poll") and proc.poll() not in (None, 0)
                if last_err or proc_dead:
                    wa_degraded = True
                    sync_errors += 1
                    stale_sensors.append("whatsapp")
                    anomalies.append(f"WhatsApp bridge degraded ({last_err or 'daemon exited'})")
                    unobserved_or_filtered.append({
                        "channel": "whatsapp",
                        "status": "sync_degraded",
                        "detail": f"WhatsApp bridge degraded ({last_err or 'daemon exited'})",
                    })
            pulse_mentions = bool(sm.get("core.auto-pulse.pulse-on-mentions", False))
            pulse_all_grp = bool(sm.get("core.auto-pulse.pulse-all-groups", False))
            pulse_all_dm = bool(sm.get("core.auto-pulse.pulse-all-dms", False))
            if pulse_mentions and not (pulse_all_grp and pulse_all_dm):
                mention_only_channels += 1
                anomalies.append("WhatsApp auto-pulse restricted to mentions/whitelists")
                unobserved_or_filtered.append({
                    "channel": "whatsapp",
                    "status": "mention_only",
                    "detail": "WhatsApp auto-pulse restricted to mentions/whitelists",
                })
            elif not wa_degraded:
                if pulse_all_grp and pulse_all_dm:
                    observed_empty.append("whatsapp")
                else:
                    unobserved_or_filtered.append({
                        "channel": "whatsapp",
                        "status": "filtered",
                        "detail": "WhatsApp auto-pulse filtered to configured whitelists",
                    })

        # 4. Chatroom sensor inspection (strictly read-only when DB exists)
        if sm is not None and bool(sm.get("core.tools.chatroom", True)):
            try:
                from config import paths
                import os
                cr_db = paths.get_chatroom_db_path()
                if os.path.isfile(cr_db):
                    from core.chatroom_manager import ChatroomManager
                    cm = ChatroomManager(db_path=cr_db)
                    agent_uid = sm.get("core.agent.uid") or self.agent_id
                    rooms = cm.get_agent_chatrooms(agent_uid)
                    unwatched = [
                        r.get("name", "room")
                        for r in (rooms or [])
                        if isinstance(r, dict) and r.get("you_watch") is False
                    ]
                    if unwatched:
                        mention_only_channels += len(unwatched)
                        anomalies.append(f"Chatroom unwatched room(s): {', '.join(unwatched[:3])}")
                        unobserved_or_filtered.append({
                            "channel": "chatroom",
                            "status": "mention_only",
                            "detail": f"Chatroom unwatched room(s): {', '.join(unwatched[:3])}",
                        })
                    else:
                        observed_empty.append("chatroom")
            except Exception as cr_err:
                sync_errors += 1
                stale_sensors.append("chatroom")
                anomalies.append(f"Chatroom bus read error: {str(cr_err)[:80]}")
                unobserved_or_filtered.append({
                    "channel": "chatroom",
                    "status": "sync_degraded",
                    "detail": f"Chatroom bus read error: {str(cr_err)[:80]}",
                })

        return {
            "sync_errors": sync_errors,
            "stale_sensors": sorted(set(stale_sensors)),
            "mention_only_channels": mention_only_channels,
            "anomalies": anomalies[:8],
            "observed_empty": sorted(set(observed_empty)),
            "unobserved_or_filtered": unobserved_or_filtered[:12],
        }

    def get_household_budget_status(self) -> Dict[str, Any]:
        """Computes rolling household budget posture from `TelemetryStore` + `core.budget.*` settings."""
        from core.interoception import compute_household_budget_dimension
        sm = getattr(self, "settings_manager", None)
        daily_cap = 0
        weekly_cap = 0
        explicit_posture = None
        if sm is not None:
            try:
                daily_cap = int(sm.get("core.budget.rolling_daily_token_cap", 0) or 0)
                weekly_cap = int(sm.get("core.budget.rolling_weekly_token_cap", 0) or 0)
                explicit_posture = sm.get("core.budget.posture", None)
            except Exception:
                pass
        ts = getattr(self, "telemetry_store", None)
        usage = ts.get_rolling_token_usage() if ts is not None else {}
        return compute_household_budget_dimension(
            token_usage=usage,
            rolling_daily_token_cap=daily_cap,
            rolling_weekly_token_cap=weekly_cap,
            explicit_posture_override=str(explicit_posture) if explicit_posture else None,
        )

    def get_inquiry_ledger(self):
        """Lazily returns this agent's isolated InquiryLedgerManager (never shared across agents)."""
        ledger = getattr(self, "_inquiry_ledger", None)
        if ledger is None:
            from core.inquiry_ledger import InquiryLedgerManager
            ledger = InquiryLedgerManager(
                agent_id=self.agent_id,
                settings_manager=getattr(self, "settings_manager", None),
            )
            self._inquiry_ledger = ledger
        return ledger

    @property
    def inquiry_ledger(self):
        return self.get_inquiry_ledger()

    def record_chatroom_turn_provenance(
        self,
        peer_uid: Optional[str] = None,
        message_ref: Optional[str] = None,
        room_id: Optional[Any] = None,
    ) -> None:
        """Records Chatroom peer provenance for inquiries opened during the active turn."""
        ref = str(message_ref).strip() if message_ref else (f"chatroom:{room_id}" if room_id is not None else None)
        self._active_turn_provenance = {
            "origin": "peer_chatroom",
            "peer_uid": str(peer_uid).strip() if peer_uid else None,
            "message_ref": ref,
        }

    def get_active_turn_provenance(self) -> Dict[str, Any]:
        """Returns structured provenance for the active turn without exposing raw orchestrator."""
        if getattr(self, "_is_sleep_cycle", False):
            return {"origin": "sleep_beat_3", "peer_uid": None, "message_ref": None}
        active = getattr(self, "_active_turn_provenance", None)
        if isinstance(active, dict) and active:
            return dict(active)
        if getattr(self, "_is_user_interaction", False):
            return {"origin": "human_dialogue", "peer_uid": None, "message_ref": None}
        return {}

    def sync_inquiry_setpoints(self) -> Dict[str, float]:
        """Synchronizes bounded active inquiry setpoints (`<= 0.30`) into MorphologicalMemoryLayer."""
        sm = getattr(self, "settings_manager", None)
        is_ltm = bool(sm.get("core.low-token-mode", False)) if sm is not None else False
        organ_host = getattr(self, "organ_host", None)
        if organ_host is not None and hasattr(organ_host, "get_mounted_organs"):
            for entry in organ_host.get_mounted_organs():
                if entry.engram_id == "aporetic_inquiry" and hasattr(entry.organ, "sync_setpoints"):
                    try:
                        return dict(entry.organ.sync_setpoints(low_token_mode=is_ltm) or {})
                    except Exception:
                        pass
        if sm is not None and not bool(sm.get("core.inquiry.enabled", True)):
            mp = getattr(self, "mempalace_manager", None)
            ml = getattr(mp, "morpho_layer", None) if mp is not None else None
            if ml is not None and hasattr(ml, "sync_inquiry_setpoints"):
                ml.sync_inquiry_setpoints({})
            return {}
        from engrams.organs.aporetic_inquiry.engram.organ import (
            LOW_TOKEN_MAX_SETPOINTS,
            compute_inquiry_setpoint_weight,
        )
        weight_cap = sm.get("core.inquiry.setpoint_weight_cap", 0.30) if sm is not None else 0.30
        max_active = int(sm.get("core.inquiry.max_active", 6) or 6) if sm is not None else 6
        cap_count = LOW_TOKEN_MAX_SETPOINTS if is_ltm else max(1, max_active)
        anchors = self.get_inquiry_ledger().get_active_anchors(limit=max(cap_count, max_active))
        drawers_by_key: Dict[str, list] = {}
        weights_out: Dict[str, float] = {}
        for inq in anchors:
            if len(drawers_by_key) >= cap_count:
                break
            drawers = [str(d).strip() for d in (inq.get("linked_drawers") or []) if str(d or "").strip()]
            if not drawers:
                continue
            g_key = f"inquiry:{inq['id']}"
            drawers_by_key[g_key] = drawers
            weights_out[g_key] = compute_inquiry_setpoint_weight(inq.get("sphere_level", 1), weight_cap)
        mp = getattr(self, "mempalace_manager", None)
        ml = getattr(mp, "morpho_layer", None) if mp is not None else None
        if ml is not None and hasattr(ml, "sync_inquiry_setpoints"):
            ml.sync_inquiry_setpoints(drawers_by_key)
        return weights_out

    def get_prediction_ledger(self):
        """Returns agent-private `PredictionLedger` bound to `<palace_path>/predictions.json`."""
        import os as _os
        from pathlib import Path as _Path
        cached = getattr(self, "_prediction_ledger", None)
        mp = getattr(self, "mempalace_manager", None)
        raw_palace_p = getattr(mp, "palace_path", None) if mp is not None else None
        palace_p = str(raw_palace_p) if isinstance(raw_palace_p, (str, _Path)) else None
        if cached is not None and (not palace_p or _os.path.abspath(palace_p) == cached.palace_path):
            return cached
        from core.active_inference import PredictionLedger
        ledger = PredictionLedger(
            palace_path=palace_p,
            agent_id=self.agent_id,
            settings_manager=getattr(self, "settings_manager", None),
        )
        self._prediction_ledger = ledger
        return ledger

    def sweep_expired_predictions(self, now_utc=None) -> Dict[str, Any]:
        """Deterministically sweeps expired pending predictions on wake-up and post-sleep."""
        sm = getattr(self, "settings_manager", None)
        if sm is not None and hasattr(sm, "get"):
            if not bool(sm.get("core.empathy.active_inference_enabled", True)):
                return {"expired_now": 0, "expired_ids": [], "pending_remaining": 0}
        organ_host = getattr(self, "organ_host", None)
        if organ_host is not None and hasattr(organ_host, "get_organs"):
            try:
                for org in organ_host.get_organs() or []:
                    if hasattr(org, "sweep_expired") and callable(org.sweep_expired):
                        return org.sweep_expired(now_utc=now_utc)
            except Exception as exc:
                logging.debug(f"ActiveInferenceOrgan.sweep_expired fallback: {exc}")
        return self.get_prediction_ledger().expire_stale_predictions(now_utc=now_utc)

    def extract_turn_interlocutors(
        self,
        *,
        channel: str = "LOCAL_GUI",
        sender: str = "",
        text: str = "",
        extra_candidates: Optional[Any] = None,
    ) -> List[str]:
        """Extracts normalized interlocutor candidates for private pre-turn calibration surfacing.

        Strictly scopes to the active turn's interlocutor(s) + matching AddressBook aliases
        without bleeding unrelated entities.
        """
        from core.active_inference import expand_interlocutor_candidates

        raw_cands: List[str] = []
        ch_norm = str(channel or "LOCAL_GUI").strip().upper()
        sender_clean = str(sender or "").strip()

        if ch_norm == "LOCAL_GUI":
            cfg = getattr(self, "config_manager", None)
            if cfg is not None and hasattr(cfg, "get"):
                try:
                    user_full = str(cfg.get("user-full-name", "") or "").strip()
                    if user_full and user_full.lower() != "user":
                        raw_cands.append(user_full)
                except Exception:
                    pass
            if sender_clean and sender_clean.lower() != "user":
                raw_cands.append(sender_clean)
        else:
            if sender_clean and sender_clean.lower() not in ("user", "system"):
                raw_cands.append(sender_clean)
            if text:
                # Extract +OA-XXXX-XXXX agent UIDs (excluding self)
                own_uid = str(getattr(self, "agent_uid", "") or "").strip().lower()
                for uid_m in re.findall(r"\+OA-[A-Za-z0-9]{4}-[A-Za-z0-9]{4}", text):
                    if uid_m.lower() != own_uid:
                        raw_cands.append(uid_m)
                # Extract structured sender headers in channel pulses
                for hdr_m in re.findall(
                    r"(?:^|\n|\|)\s*(?:Sender|From|Author|User|Contact)\s*[:=]\s*([^\n\]\|,]{2,64})",
                    text,
                    flags=re.IGNORECASE,
                ):
                    val = hdr_m.strip().strip("\"'")
                    if val and val.lower() not in ("user", "system"):
                        raw_cands.append(val)
                # Extract @handles or email addresses
                for email_m in re.findall(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b", text):
                    raw_cands.append(email_m)
                for handle_m in re.findall(r"(?<![A-Za-z0-9._%+\-])@([A-Za-z0-9_.\-]{2,40})", text):
                    raw_cands.append(f"@{handle_m}")

        if extra_candidates:
            for item in extra_candidates:
                s = str(item or "").strip()
                if s and s.lower() not in ("user", "system"):
                    raw_cands.append(s)

        if not raw_cands:
            return []

        ab = getattr(self, "address_book_manager", None)
        if ab is None:
            try:
                import os as _os
                from config import paths as _paths
                from core.address_book import AddressBookManager
                ab_path = _os.path.join(_paths.get_base_dir_for(self.agent_id), "address_book.json")
                if _os.path.isfile(ab_path):
                    ab = AddressBookManager(agent_id=self.agent_id, filepath=ab_path)
            except Exception:
                ab = None

        return expand_interlocutor_candidates(raw_cands, address_book=ab)

    def get_active_turn_interlocutors(self) -> List[str]:
        return list(getattr(self, "_active_turn_interlocutors", []) or [])

    def run_shadow_audit(
        self,
        *,
        chat_limit: int = 30,
        chatroom_limit: int = 20,
        archive_limit: int = 10,
        fatigue_ratio_override: Optional[float] = None,
        low_token_mode: Optional[bool] = None,
        fatigue_cutoff: Optional[float] = None,
        scheduled: bool = False,
        focus: str = "",
        persist_drawer: bool = False,
        seed_inquiry: bool = False,
        record_blind_spots: bool = False,
        council_dissents: Optional[Any] = None,
        prior_audits: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Runs a strictly agent-local Shadow Mirror Audit without exposing raw orchestrator or sibling agents."""
        from core.shadow_audit import run_shadow_mirror_audit

        sm = getattr(self, "settings_manager", None)
        mp = getattr(self, "mempalace_manager", None)
        palace_p = getattr(mp, "palace_path", None) if mp is not None else None
        soul_p = getattr(mp, "soul_jar_path", None) if mp is not None else None

        eff_fatigue = fatigue_ratio_override
        if eff_fatigue is None and hasattr(self, "get_fatigue"):
            try:
                eff_fatigue = float(self.get_fatigue())
            except Exception:
                eff_fatigue = None

        eff_prior_audits = prior_audits
        if eff_prior_audits is None and mp is not None and hasattr(mp, "recall"):
            try:
                recalled = mp.recall(wing="sanctuary", room="shadow_audits", limit=5)
                if isinstance(recalled, str) and recalled.strip() and "No memories found" not in recalled:
                    eff_prior_audits = [{"content": recalled}]
            except Exception:
                eff_prior_audits = None

        eff_dissents = (
            council_dissents
            if council_dissents is not None
            else self.get_council_dissents()
        )

        audit = run_shadow_mirror_audit(
            agent_id=self.agent_id,
            agent_uid=getattr(self, "agent_uid", None),
            palace_path=palace_p,
            soul_jar_path=soul_p,
            settings_manager=sm,
            chat_limit=chat_limit,
            chatroom_limit=chatroom_limit,
            archive_limit=archive_limit,
            fatigue_ratio_override=eff_fatigue,
            low_token_mode=low_token_mode,
            fatigue_cutoff=fatigue_cutoff,
            scheduled=scheduled,
            focus=focus,
            council_dissents=eff_dissents,
            prior_audits=eff_prior_audits,
        )
        out = audit.to_dict()

        if not out.get("skipped_reason"):
            drawer_id: Optional[str] = None
            if persist_drawer and mp is not None and hasattr(mp, "add_memory"):
                add_res = mp.add_memory(
                    out["formatted_report"],
                    wing="sanctuary",
                    room="shadow_audits",
                )
                if isinstance(add_res, dict):
                    drawer_id = str(add_res.get("id") or add_res.get("drawer_id") or "").strip() or None
                elif isinstance(add_res, str) and add_res.strip():
                    drawer_id = add_res.strip()
                out["persisted_drawer_id"] = drawer_id

            if seed_inquiry:
                from engrams.organs.reflective_selfhood.engram.tool import _build_inquiry_payload
                payload = _build_inquiry_payload(out, focus=focus, drawer_id=drawer_id)
                rec = self.get_inquiry_ledger().open_inquiry(**payload)
                if isinstance(rec, dict) and rec.get("id"):
                    out["seeded_inquiry_id"] = rec["id"]
                    try:
                        self.sync_inquiry_setpoints()
                    except Exception:
                        pass
            if record_blind_spots:
                try:
                    added_bs = self.record_shadow_audit_blind_spots(out)
                    if added_bs:
                        out["recorded_blind_spots"] = added_bs
                except Exception as _bs_err:
                    logging.debug(f"Shadow audit blind-spot feed warning: {_bs_err}")
        return out

    # ------------------------------------------------------------------
    # Step 15: RSI Loop 3 — Agent Engram Forge (Tier 2 Authoring & Peer Sharing)
    # ------------------------------------------------------------------
    def get_engram_forge(self):
        """Returns the per-agent Tier 2 EngramForge instance (lazy-initialized)."""
        forge = getattr(self, "_engram_forge", None)
        if forge is None:
            from core.engram_forge import EngramForge
            sm = getattr(self, "settings_manager", None)
            em = getattr(self, "engram_manager", None)
            uid = str(getattr(self, "agent_uid", "") or "").strip()
            if not uid and sm is not None and hasattr(sm, "get"):
                uid = str(sm.get("core.agent.uid", "") or "").strip()
            forge = EngramForge(
                self.agent_id,
                engram_manager=em,
                settings_manager=sm,
                orchestrator=self,
                author_uid=uid,
            )
            self._engram_forge = forge
        return forge

    # ------------------------------------------------------------------
    # Step 16b: RSI Loop 4 — Source-Only Core Improvement Proposals (CIP)
    # ------------------------------------------------------------------
    def get_core_proposal_manager(self):
        """Returns the CoreProposalManager instance (lazy-initialized).

        In RuntimeMode.FLATPAK every API method on CoreProposalManager
        immediately raises PermissionError (POLICY_FLATPAK_IMMUTABLE).
        """
        mgr = getattr(self, "_core_proposal_manager", None)
        if mgr is None:
            from core.core_proposals import CoreProposalManager
            em = getattr(self, "engram_manager", None)
            gov = getattr(em, "governance", None) if em is not None else None
            mgr = CoreProposalManager(governance=gov)
            self._core_proposal_manager = mgr
        return mgr

    # ------------------------------------------------------------------
    # Step 14: Layer 0.5 Cognitive Playbook & Loop 2 Self-Experiments
    # ------------------------------------------------------------------
    def get_cognitive_playbook(self):
        """Returns the per-agent Layer 0.5 CognitivePlaybookManager (lazy-initialized)."""
        pb = getattr(self, "_cognitive_playbook", None)
        if pb is None:
            from core.cognitive_playbook import CognitivePlaybookManager
            sm = getattr(self, "settings_manager", None)
            raw_cap = sm.get("core.rsi.playbook_max_bytes", 2048) if sm is not None else 2048
            try:
                cap = int(raw_cap or 2048)
            except (TypeError, ValueError):
                cap = 2048
            pb = CognitivePlaybookManager(self.agent_id, max_bytes=cap)
            self._cognitive_playbook = pb
        return pb

    def get_self_experiment_engine(self):
        """Returns the per-agent Loop 2 SelfExperimentEngine (lazy-initialized)."""
        eng = getattr(self, "_self_experiment_engine", None)
        if eng is None:
            from core.self_experiment import SelfExperimentEngine
            mp = getattr(self, "mempalace_manager", None)
            palace_p = getattr(mp, "palace_path", None) if mp is not None else None
            eng = SelfExperimentEngine(
                self.agent_id,
                settings_manager=getattr(self, "settings_manager", None),
                telemetry_store=getattr(self, "telemetry_store", None),
                palace_path=palace_p,
            )
            self._self_experiment_engine = eng
        return eng

    def record_shadow_audit_blind_spots(
        self,
        audit_result: Mapping[str, Any],
        *,
        min_severity: str = "high",
    ) -> List[Dict[str, Any]]:
        """Feeds high-severity Step 11 Shadow Audit hits into Layer 0.5 Active Epistemic Blind Spots."""
        sm = getattr(self, "settings_manager", None)
        if sm is not None and not bool(sm.get("core.rsi.playbook_enabled", True)):
            return []
        is_ltm = bool(sm.get("core.low-token-mode", False)) if sm is not None else False
        return self.get_cognitive_playbook().record_blind_spots_from_shadow_audit(
            audit_result,
            min_severity=min_severity,
            low_token_mode=is_ltm,
            caller_agent_id=self.agent_id,
        )

    def playbook_manage(self, *, action: str, **kwargs: Any) -> Any:
        """Executes a Layer 0.5 Cognitive Playbook action strictly scoped to this agent."""
        sm = getattr(self, "settings_manager", None)
        if sm is not None and not bool(sm.get("core.rsi.playbook_enabled", True)):
            raise PermissionError("Layer 0.5 Cognitive Playbook is disabled (core.rsi.playbook_enabled=false).")
        is_ltm = bool(sm.get("core.low-token-mode", False)) if sm is not None else False
        pb = self.get_cognitive_playbook()
        act = str(action or "").strip().lower()
        if act == "list":
            inc_ret = bool(kwargs.get("include_retired", False))
            return {
                "rules": pb.list_rules(include_retired=inc_ret, caller_agent_id=self.agent_id),
                "blind_spots": pb.list_blind_spots(include_resolved=inc_ret, caller_agent_id=self.agent_id),
                "budget": pb.get_budget_status(low_token_mode=is_ltm, caller_agent_id=self.agent_id),
                "rendered": pb.render_playbook(low_token_mode=is_ltm, caller_agent_id=self.agent_id),
            }
        if act == "due_reviews":
            return {"due_reviews": pb.get_due_reviews(caller_agent_id=self.agent_id)}
        if act == "add":
            rec = pb.add_rule(
                title=str(kwargs.get("title") or ""),
                heuristic=str(kwargs.get("heuristic") or ""),
                domain=str(kwargs.get("domain") or "general"),
                falsifiable_hypothesis=str(kwargs.get("falsifiable_hypothesis") or ""),
                evidence_refs=kwargs.get("evidence_refs"),
                review_after_cycles=int(kwargs.get("review_after_cycles") or 7),
                low_token_mode=is_ltm,
                caller_agent_id=self.agent_id,
            )
            return {
                "status": "added",
                "rule": rec,
                "budget": pb.get_budget_status(low_token_mode=is_ltm, caller_agent_id=self.agent_id),
            }
        if act == "revise":
            rec = pb.revise_rule(
                str(kwargs.get("rule_id") or ""),
                title=kwargs.get("title"),
                heuristic=kwargs.get("heuristic"),
                domain=kwargs.get("domain"),
                falsifiable_hypothesis=kwargs.get("falsifiable_hypothesis"),
                evidence_refs=kwargs.get("evidence_refs"),
                review_after_cycles=kwargs.get("review_after_cycles"),
                low_token_mode=is_ltm,
                caller_agent_id=self.agent_id,
            )
            return {
                "status": "revised",
                "rule": rec,
                "budget": pb.get_budget_status(low_token_mode=is_ltm, caller_agent_id=self.agent_id),
            }
        if act == "retire":
            rec = pb.retire_rule(
                str(kwargs.get("rule_id") or ""),
                reason=str(kwargs.get("reason") or ""),
                caller_agent_id=self.agent_id,
            )
            return {
                "status": "retired",
                "rule": rec,
                "budget": pb.get_budget_status(low_token_mode=is_ltm, caller_agent_id=self.agent_id),
            }
        if act == "add_blind_spot":
            rec = pb.record_blind_spot(
                str(kwargs.get("falsifier_id") or ""),
                str(kwargs.get("summary") or ""),
                source=str(kwargs.get("source") or "shadow_audit"),
                low_token_mode=is_ltm,
                caller_agent_id=self.agent_id,
            )
            return {
                "status": "recorded",
                "blind_spot": rec,
                "budget": pb.get_budget_status(low_token_mode=is_ltm, caller_agent_id=self.agent_id),
            }
        if act == "resolve_blind_spot":
            rec = pb.resolve_blind_spot(
                str(kwargs.get("blind_spot_id") or ""),
                resolution_note=str(kwargs.get("resolution_note") or ""),
                caller_agent_id=self.agent_id,
            )
            return {
                "status": "resolved",
                "blind_spot": rec,
                "budget": pb.get_budget_status(low_token_mode=is_ltm, caller_agent_id=self.agent_id),
            }
        raise ValueError(
            f"Unknown Playbook_manage action '{act}'. "
            "Valid: list, add, revise, retire, add_blind_spot, resolve_blind_spot, due_reviews."
        )

    def self_experiment_manage(self, *, action: str, **kwargs: Any) -> Any:
        """Executes a Loop 2 SelfExperiment action strictly scoped to this agent."""
        sm = getattr(self, "settings_manager", None)
        if sm is not None and not bool(sm.get("core.rsi.experiments_enabled", True)):
            raise PermissionError("Self-Experiments are disabled (core.rsi.experiments_enabled=false).")
        eng = self.get_self_experiment_engine()
        mp = getattr(self, "mempalace_manager", None)
        morpho = getattr(mp, "morpho_layer", None) if mp is not None else None
        act = str(action or "").strip().lower()
        if act == "status":
            return eng.get_status(caller_agent_id=self.agent_id)
        if act == "replay":
            return eng.run_offline_replay(
                str(kwargs.get("param_key") or ""),
                kwargs.get("candidate_value"),
                caller_agent_id=self.agent_id,
            )
        if act == "propose":
            return eng.propose_experiment(
                param_key=str(kwargs.get("param_key") or ""),
                candidate_value=kwargs.get("candidate_value"),
                hypothesis=str(kwargs.get("hypothesis") or ""),
                horizon_sleep_cycles=int(kwargs.get("horizon_sleep_cycles") or 5),
                caller_agent_id=self.agent_id,
            )
        if act == "conclude":
            return eng.conclude_experiment(
                lesson=str(kwargs.get("lesson") or ""),
                morpho_layer=morpho,
                caller_agent_id=self.agent_id,
            )
        if act == "abort":
            return eng.abort_experiment(
                reason=str(kwargs.get("reason") or ""),
                caller_agent_id=self.agent_id,
            )
        if act == "flag_priming_fp":
            did = str(kwargs.get("drawer_id") or "").strip()
            if not did:
                raise ValueError("flag_priming_fp requires a non-empty 'drawer_id'.")
            ts = getattr(self, "telemetry_store", None)
            flagged = ts.mark_priming_false_positive(did) if ts is not None else False
            return {
                "action": "flag_priming_fp",
                "drawer_id": did,
                "flagged": bool(flagged),
            }
        raise ValueError(
            f"Unknown SelfExperiment_manage action '{act}'. "
            "Valid: status, replay, propose, conclude, abort, flag_priming_fp."
        )

    def _get_council_lock(self) -> threading.RLock:
        lock = getattr(self, "_council_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._council_lock = lock
        return lock

    def get_council_organ(self):
        """Returns the mounted Pillar 7 `internal_council` organ, if present."""
        organ_host = getattr(self, "organ_host", None)
        if organ_host is not None and hasattr(organ_host, "get_mounted_organs"):
            try:
                for entry in organ_host.get_mounted_organs():
                    if entry.engram_id == "internal_council" or entry.organ_id == "internal_council":
                        return entry.organ
            except Exception:
                pass
        return None

    def get_cultural_commons_manager(self):
        """Returns a shared CulturalCommonsManager bound to paths.get_cultural_commons_dir()."""
        from core.cultural_commons import CulturalCommonsManager
        return CulturalCommonsManager()

    def get_council_dissents(self) -> List[Dict[str, Any]]:
        """Returns transient Step 12 Council dissent digests (max 10) for Step 11 Shadow Audit."""
        organ = self.get_council_organ()
        if organ is not None and hasattr(organ, "get_recent_dissents"):
            try:
                org_dissents = organ.get_recent_dissents()
                if org_dissents:
                    return list(org_dissents)
            except Exception:
                pass
        with self._get_council_lock():
            raw = getattr(self, "_recent_council_dissents", None)
            if isinstance(raw, list):
                return [dict(d) for d in raw if isinstance(d, dict)]
        return []

    def record_council_dissent(
        self,
        digest: Dict[str, Any],
        *,
        tokens_spent: int = 0,
        cross_model_used: bool = False,
    ) -> None:
        """Retains a compact transient dissent digest in memory (max 10) without writing raw transcripts to chat_history."""
        if not isinstance(digest, dict):
            return
        organ = self.get_council_organ()
        if organ is not None and hasattr(organ, "record_run"):
            try:
                organ.record_run(
                    tokens_spent=tokens_spent,
                    cross_model_used=cross_model_used,
                    dissent_digest=digest,
                )
            except Exception:
                pass
        with self._get_council_lock():
            buf = getattr(self, "_recent_council_dissents", None)
            if not isinstance(buf, list):
                buf = []
                self._recent_council_dissents = buf
            buf.append(dict(digest))
            if len(buf) > 10:
                del buf[:-10]

    def convene_council(
        self,
        topic: str,
        *,
        inquiry_id: str = "",
        case_id: str = "",
        stances: Optional[Any] = None,
        cross_model: bool = False,
        timeout_s: Optional[float] = None,
        stance_runner: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Executes a bounded, isolated Internal Council deliberation with honest fatigue billing and cooperative abort."""
        from core.internal_council import run_internal_council

        sm = getattr(self, "settings_manager", None)
        mp = getattr(self, "mempalace_manager", None)

        # Bounded Inquiry / Casebook excerpt
        inq_excerpt = None
        target_inq_id = str(inquiry_id or case_id or "").strip()
        if target_inq_id and hasattr(self, "get_inquiry_ledger"):
            try:
                inq_excerpt = self.get_inquiry_ledger().inspect_inquiry(target_inq_id)
            except Exception:
                inq_excerpt = None

        # Bounded Layer 0 core values (strictly non-chat, strictly agent-local)
        core_values: List[str] = []
        if sm is not None and hasattr(sm, "get"):
            raw_vals = sm.get("core.agent.core-values", [])
            if isinstance(raw_vals, list):
                core_values = [str(v) for v in raw_vals if str(v or "").strip()]

        # Bounded Sanctuary Mirror excerpts (top S1..S4 only, never raw chat_history dumps)
        mirror_excerpts: List[Dict[str, Any]] = []
        if mp is not None:
            try:
                mirrors = None
                if hasattr(mp, "load_mirrors"):
                    mirrors = mp.load_mirrors()
                elif hasattr(mp, "_load_mirrors"):
                    mirrors = mp._load_mirrors()
                if isinstance(mirrors, dict):
                    sortable = []
                    for persp, entry in mirrors.items():
                        if not isinstance(entry, dict):
                            continue
                        try:
                            sp = int(entry.get("sphere_level", 2) or 2)
                        except (TypeError, ValueError):
                            sp = 2
                        if sp <= 4:
                            sortable.append((sp, str(persp), entry))
                    sortable.sort(key=lambda x: (x[0], x[1].lower()))
                    for sp, persp, entry in sortable[:4]:
                        mirror_excerpts.append({
                            "perspective": persp,
                            "sphere_level": sp,
                            "perspective_cone": entry.get("perspective_cone", ""),
                            "subjective_view": entry.get("subjective_view", ""),
                            "epistemic_boundary": entry.get("epistemic_boundary", ""),
                        })
            except Exception:
                mirror_excerpts = []

        worker = getattr(self, "cognitive_worker", None) or getattr(self, "gemini_worker", None)
        fatigue = 0.0
        if hasattr(self, "get_fatigue"):
            try:
                fatigue = float(self.get_fatigue())
            except Exception:
                fatigue = 0.0
        budget_posture = ""
        if hasattr(self, "get_household_budget_posture"):
            try:
                budget_posture = str(self.get_household_budget_posture() or "")
            except Exception:
                budget_posture = ""
        elif sm is not None and hasattr(sm, "get"):
            budget_posture = str(sm.get("core.budget.posture", "") or "")

        cancel_event = threading.Event()
        with self._get_council_lock():
            self._active_council_cancel_event = cancel_event

        def _bill_tokens(toks: int) -> None:
            if toks > 0 and hasattr(self, "add_fatigue"):
                self.add_fatigue(int(toks))

        try:
            res = run_internal_council(
                topic,
                settings_manager=sm,
                worker=worker,
                stances=stances,
                cross_model=bool(cross_model),
                inquiry_excerpt=inq_excerpt,
                mirror_excerpts=mirror_excerpts,
                core_values=core_values,
                fatigue_ratio=fatigue,
                budget_posture=budget_posture,
                is_sleep_cycle=bool(getattr(self, "_is_sleep_cycle", False)),
                timeout_s=timeout_s,
                cancel_event=cancel_event,
                bill_tokens_cb=_bill_tokens,
                stance_runner=stance_runner,
            )
        finally:
            with self._get_council_lock():
                if getattr(self, "_active_council_cancel_event", None) is cancel_event:
                    self._active_council_cancel_event = None

        out = res.to_dict()
        if not out.get("skipped_reason") and isinstance(out.get("dissent_digest"), dict):
            self.record_council_dissent(
                out["dissent_digest"],
                tokens_spent=int(out.get("total_tokens", 0) or 0),
                cross_model_used=bool(out.get("cross_model_used", False)),
            )

        # Record strictly non-PII deliberation event in telemetry.db
        ts = getattr(self, "telemetry_store", None)
        if ts is not None and hasattr(ts, "record_deliberation_event"):
            try:
                ts.record_deliberation_event(
                    kind="council",
                    effort_depth="council",
                    stance_count=len(out.get("stances") or []),
                    tokens_spent=int(out.get("total_tokens", 0) or 0),
                    cross_model_used=bool(out.get("cross_model_used", False)),
                    elapsed_ms=int(out.get("elapsed_ms", 0) or 0),
                    aborted=bool(out.get("aborted", False)),
                    skipped_reason=str(out.get("skipped_reason") or ""),
                )
            except Exception:
                pass

        # Concise local trace (never polluting Speaker_*)
        if out.get("skipped_reason"):
            logging.info(f"[Council skipped: reason={out.get('skipped_reason')}]")
        else:
            logging.info(
                f"[Council convened: stances={len(out.get('stances') or [])}, "
                f"tokens={int(out.get('total_tokens', 0) or 0)}, "
                f"cross_model={bool(out.get('cross_model_used', False))}, "
                f"aborted={bool(out.get('aborted', False))}, "
                f"elapsed_ms={int(out.get('elapsed_ms', 0) or 0)}]"
            )
        return out

    def _has_recent_s2_engagement(self, within_hours: float = 24.0) -> bool:
        """Returns True if an S2 relational partner re-engaged within the past `within_hours`."""
        from core.interoception import parse_utc_timestamp
        now = datetime.now(timezone.utc)
        cutoff_secs = max(0.0, float(within_hours) * 3600.0)

        mp = getattr(self, "mempalace_manager", None)
        if mp is not None:
            mirrors = {}
            try:
                if hasattr(mp, "_load_mirrors"):
                    mirrors = mp._load_mirrors() or {}
                elif hasattr(mp, "load_mirrors"):
                    mirrors = mp.load_mirrors() or {}
            except Exception:
                mirrors = {}
            if isinstance(mirrors, dict):
                for name, entry in mirrors.items():
                    if not isinstance(entry, dict):
                        continue
                    if str(name or "").strip().lower() == "self":
                        continue
                    try:
                        sphere = int(entry.get("sphere_level", 2))
                    except (TypeError, ValueError):
                        sphere = 2
                    if sphere != 2:
                        continue
                    for ts_key in ("updated_at", "last_updated", "timestamp"):
                        dt = parse_utc_timestamp(entry.get(ts_key))
                        if dt is not None:
                            delta = (now - dt).total_seconds()
                            if 0.0 <= delta <= cutoff_secs:
                                return True
                            break

        last_rel = getattr(self, "_last_relational_turn_utc", None)
        if last_rel:
            dt = parse_utc_timestamp(last_rel)
            if dt is not None:
                delta = (now - dt).total_seconds()
                if 0.0 <= delta <= cutoff_secs:
                    return True
        return False

    def _select_routine_pulse_anchor(self, fatigue: float) -> str:
        """Selects at most 1 dynamic routine-pulse anchor, alternating curiosity vs inquiry and yielding to recent S2."""
        if not isinstance(fatigue, (int, float)) or isinstance(fatigue, bool) or fatigue >= 0.50:
            return ""
        sm = getattr(self, "settings_manager", None)
        is_low_token = bool(sm.get("core.low-token-mode", False)) if sm is not None else False

        cur = None
        mp = getattr(self, "mempalace_manager", None)
        if mp is not None and hasattr(mp, "get_top_open_curiosity"):
            try:
                cand = mp.get_top_open_curiosity()
                if isinstance(cand, dict) and cand.get("perspective") and cand.get("open_curiosity"):
                    cur = cand
            except Exception as e:
                logging.debug(f"Relational curiosity lookup skipped: {e}")

        inq_candidate = None
        inq_enabled = bool(sm.get("core.inquiry.enabled", True)) if sm is not None else True
        pulse_anchor_enabled = bool(sm.get("core.inquiry.pulse_anchor_enabled", True)) if sm is not None else True
        if not is_low_token and inq_enabled and pulse_anchor_enabled:
            try:
                organ_host = getattr(self, "organ_host", None)
                if organ_host is not None and hasattr(organ_host, "get_mounted_organs"):
                    for entry in organ_host.get_mounted_organs():
                        if entry.engram_id == "aporetic_inquiry" and hasattr(entry.organ, "select_pulse_anchor"):
                            inq_candidate = entry.organ.select_pulse_anchor(
                                fatigue_ratio=fatigue,
                                low_token_mode=is_low_token,
                                pulse_category="Scheduled routine",
                                mark_surfaced=False,
                            )
                            break
                if inq_candidate is None:
                    from config import paths as _paths
                    import os as _os
                    agent_dir = _paths.get_base_dir_for(self.agent_id)
                    if (
                        _os.path.exists(_os.path.join(agent_dir, "inquiries.json"))
                        or _os.path.exists(_os.path.join(agent_dir, "inquiries.db"))
                    ):
                        from engrams.organs.aporetic_inquiry.engram.organ import format_pulse_inquiry_anchor
                        anchors = self.get_inquiry_ledger().get_active_anchors(limit=1)
                        if anchors:
                            atext = format_pulse_inquiry_anchor(anchors[0])
                            if atext:
                                inq_candidate = {"inquiry": anchors[0], "anchor_text": atext}
            except Exception as e:
                logging.debug(f"Aporetic inquiry anchor lookup skipped: {e}")

        choice = None
        if cur is not None and inq_candidate is not None:
            cur_sphere = int(cur.get("sphere_level", 2) or 2)
            if cur_sphere == 2 and self._has_recent_s2_engagement(within_hours=24.0):
                choice = "curiosity"
            elif getattr(self, "_last_routine_anchor_kind", None) == "curiosity":
                choice = "inquiry"
            else:
                choice = "curiosity"
        elif inq_candidate is not None:
            choice = "inquiry"
        elif cur is not None:
            choice = "curiosity"

        if choice == "inquiry" and inq_candidate is not None:
            try:
                inq_id = inq_candidate["inquiry"]["id"]
                self.get_inquiry_ledger().mark_surfaced(inq_id)
            except Exception:
                pass
            self._last_routine_anchor_kind = "inquiry"
            return f"\n{inq_candidate['anchor_text']}"

        if choice == "curiosity" and cur is not None:
            self._last_routine_anchor_kind = "curiosity"
            return (
                f"\n[Relational Curiosity Anchor ({cur['perspective']} [S{cur['sphere_level']}]): "
                f"{cur['open_curiosity']} — hold in mind if a natural opening arises; "
                "remain silent on routine checks if unneeded.]"
            )
        return ""

    def get_household_budget_posture(self) -> str:
        return str(self.get_household_budget_status().get("posture", "unbounded"))

    def collect_interoception_state(
        self,
        turn_kind: str = "user",
        *,
        force_empty_session: bool = False,
    ) -> Dict[str, Any]:
        """Collects structured 6-dimension interoception telemetry via mounted organs or direct fallback."""
        sm = getattr(self, "settings_manager", None)
        enabled = bool(sm.get("core.interoception.enabled", True)) if sm is not None else True
        if not enabled:
            return {"enabled": False}

        organ_host = getattr(self, "organ_host", None)
        if organ_host is not None and hasattr(organ_host, "collect_interoception_snapshot"):
            try:
                mounted = organ_host.get_organs("interoception") if hasattr(organ_host, "get_organs") else []
                if mounted:
                    ctx = self._build_organ_context(turn_kind)
                    snap = organ_host.collect_interoception_snapshot(ctx)
                    if isinstance(snap, dict) and isinstance(snap.get("dimensions"), dict):
                        return snap
            except Exception as _ic_err:
                logging.debug(f"Interoception organ collection fallback: {_ic_err}")

        # Direct deterministic fallback when organ_host is unmounted or mocked
        from config import paths
        import os
        from core.interoception import (
            DEFAULT_GOAL_STALL_DAYS,
            DEFAULT_PRED_ERROR_MAX_AGE_DAYS,
            DEFAULT_STALE_STM_HOURS,
            DEFAULT_WAKE_LINE_MAX_CHARS,
            collect_anomalies,
            collect_pulse_momentum_snapshot,
            compute_decay_delta_dimension,
            compute_epistemic_tension_dimension,
            compute_instrument_health_dimension,
            compute_stagnation_dimension,
            compute_token_fatigue_dimension,
        )

        limit = sm.get("core.somatic.token-usage-limit") if sm is not None else None
        if limit is None and sm is not None:
            limit = sm.get("core.somatic.session-token-cap", 400000.0)
        limit = float(limit or 400000.0)
        is_ltm = bool(sm.get("core.low-token-mode", False)) if sm is not None else False
        max_tokens = int((limit / 2.0) if is_ltm else limit)
        sess_tokens = int(getattr(self, "session_fatigue_tokens", 0) or 0)

        dim_fatigue = compute_token_fatigue_dimension(
            session_tokens=sess_tokens,
            token_limit=max_tokens,
            burn_velocity_tok_per_turn=self.get_burn_velocity(),
        )

        mp = getattr(self, "mempalace_manager", None)
        mirrors = {}
        stm_items = []
        raw_decay = None
        open_contra = 0
        if mp is not None:
            try:
                if hasattr(mp, "_load_mirrors"):
                    mirrors = mp._load_mirrors() or {}
                elif hasattr(mp, "load_mirrors"):
                    mirrors = mp.load_mirrors() or {}
            except Exception:
                mirrors = {}
            try:
                if hasattr(mp, "_load_short_term_memories"):
                    stm_items = mp._load_short_term_memories() or []
                elif hasattr(mp, "load_short_term"):
                    stm_items = mp.load_short_term() or []
            except Exception:
                stm_items = []
            try:
                if hasattr(mp, "get_last_decay_delta"):
                    d_obj = mp.get_last_decay_delta()
                    raw_decay = d_obj.to_dict() if hasattr(d_obj, "to_dict") else (d_obj if isinstance(d_obj, dict) else None)
            except Exception:
                raw_decay = None
            try:
                if hasattr(mp, "count_open_contradictions"):
                    open_contra = int(mp.count_open_contradictions() or 0)
            except Exception:
                open_contra = 0

        raw_pe_age = (
            sm.get("core.interoception.pred_error_max_age_days", DEFAULT_PRED_ERROR_MAX_AGE_DAYS)
            if sm is not None
            else DEFAULT_PRED_ERROR_MAX_AGE_DAYS
        )
        try:
            pe_max_age_days = float(
                DEFAULT_PRED_ERROR_MAX_AGE_DAYS if raw_pe_age is None else raw_pe_age
            )
        except (TypeError, ValueError):
            pe_max_age_days = DEFAULT_PRED_ERROR_MAX_AGE_DAYS
        inq_telemetry = {
            "active_count": 0,
            "germinating_count": 0,
            "ethics_open_count": 0,
            "stalled_count": 0,
            "falsifier_hit_count": 0,
        }
        try:
            if sm is None or bool(sm.get("core.inquiry.enabled", True)):
                inq_dir = paths.get_base_dir_for(self.agent_id)
                if (
                    os.path.exists(os.path.join(inq_dir, "inquiries.json"))
                    or os.path.exists(os.path.join(inq_dir, "inquiries.db"))
                ):
                    raw_tel = self.get_inquiry_ledger().get_telemetry_summary()
                    if isinstance(raw_tel, dict):
                        for k in inq_telemetry:
                            inq_telemetry[k] = max(0, int(raw_tel.get(k, 0) or 0))
        except Exception:
            pass

        dim_tension = compute_epistemic_tension_dimension(
            mirrors=mirrors if isinstance(mirrors, dict) else {},
            open_graph_contradictions=open_contra,
            inquiry_falsifier_hits=inq_telemetry["falsifier_hit_count"],
            pred_error_max_age_days=pe_max_age_days,
        )
        dim_decay, last_decay_block = compute_decay_delta_dimension(raw_decay)

        traj_data = {}
        try:
            traj_path = os.path.join(paths.get_base_dir_for(self.agent_id), "trajectory.json")
            if os.path.isfile(traj_path):
                with open(traj_path, "r", encoding="utf-8") as fh:
                    loaded_t = json.load(fh)
                if isinstance(loaded_t, dict):
                    traj_data = loaded_t
        except Exception:
            traj_data = {}

        stale_h = float(sm.get("core.interoception.stale_stm_hours", DEFAULT_STALE_STM_HOURS) or DEFAULT_STALE_STM_HOURS) if sm is not None else DEFAULT_STALE_STM_HOURS
        wake_max = int(sm.get("core.interoception.wake_line_max_chars", DEFAULT_WAKE_LINE_MAX_CHARS) or DEFAULT_WAKE_LINE_MAX_CHARS) if sm is not None else DEFAULT_WAKE_LINE_MAX_CHARS
        pulse_momentum = collect_pulse_momentum_snapshot(
            os.path.join(paths.get_base_dir_for(self.agent_id), "pulses.db")
        )
        raw_stall_days = (
            sm.get("core.trajectory.stall_days", DEFAULT_GOAL_STALL_DAYS)
            if sm is not None
            else DEFAULT_GOAL_STALL_DAYS
        )
        try:
            stall_days_default = float(
                DEFAULT_GOAL_STALL_DAYS if raw_stall_days is None else raw_stall_days
            )
        except (TypeError, ValueError):
            stall_days_default = DEFAULT_GOAL_STALL_DAYS

        dim_stagnation = compute_stagnation_dimension(
            duplicate_command_count=int(getattr(self, "duplicate_command_count", 0) or 0),
            trajectory_data=traj_data,
            short_term_memories=stm_items if isinstance(stm_items, list) else [],
            stale_stm_hours=stale_h,
            stalled_inquiries=inq_telemetry["stalled_count"],
            pulse_momentum=pulse_momentum,
            stall_days_default=stall_days_default,
        )
        dim_instrument = compute_instrument_health_dimension(self.get_instrument_health_snapshot())
        dim_budget = self.get_household_budget_status()
        cadence_info = self.get_relational_cadence()
        sleep_sync = self.get_sleep_cycle_snapshot(force_empty_session=force_empty_session)

        dimensions = {
            "token_fatigue": dim_fatigue,
            "epistemic_tension": dim_tension,
            "decay_delta": dim_decay,
            "stagnation_pressure": dim_stagnation,
            "instrument_health": dim_instrument,
            "household_budget": dim_budget,
        }
        return {
            "enabled": True,
            "wake_line_max_chars": wake_max,
            "dimensions": dimensions,
            "anomalies": collect_anomalies(dimensions),
            "relational_cadence": {
                "hours_since_relational": cadence_info["hours_since_relational"],
                "solitary_pulse_streak": cadence_info["solitary_pulse_streak"],
            },
            "cadence": {
                "last_relational_turn_utc": cadence_info["last_relational_turn_utc"],
                "solitary_pulse_streak": cadence_info["solitary_pulse_streak"],
            },
            "last_decay_delta": last_decay_block,
            "sleep_cycle": sleep_sync,
            "inquiry_telemetry": inq_telemetry,
            "custom_organ_signals": {},
        }

    def _write_somatic_state(
        self,
        force_empty_session: bool = False,
        interoception_snapshot: Optional[Dict[str, Any]] = None,
    ):
        try:
            from config import paths
            from core.file_utils import atomic_json_write
            from core.state_barrier import state_barrier
            import os

            sm = getattr(self, "settings_manager", None)
            limit = sm.get("core.somatic.token-usage-limit") if sm is not None else None
            if limit is None and sm is not None:
                limit = sm.get("core.somatic.session-token-cap", 400000.0)
            limit = float(limit or 400000.0)
            is_low_token = bool(sm.get("core.low-token-mode", False)) if sm is not None else False
            max_tokens = (limit / 2.0) if is_low_token else limit
            tokens = int(getattr(self, "session_fatigue_tokens", 0) or 0)
            fatigue = min(tokens / max_tokens, 1.0) if max_tokens > 0 else 0.0
            percent = fatigue * 100.0
            pressure_info = self.compute_sleep_pressure(
                raw_messages_override=(0 if force_empty_session else None)
            )
            sleep_latch = getattr(self, "_sleep_latch", None)
            if not isinstance(sleep_latch, dict):
                sleep_latch = None

            intero_enabled = bool(sm.get("core.interoception.enabled", True)) if sm is not None else True
            snap = interoception_snapshot
            if snap is None and intero_enabled:
                try:
                    snap = self.collect_interoception_state(
                        turn_kind="sleep" if getattr(self, "_is_sleep_cycle", False) else "user",
                        force_empty_session=force_empty_session,
                    )
                except Exception:
                    snap = None

            payload: Dict[str, Any] = {
                "schema_version": 2,
                "interoception_enabled": intero_enabled,
                "session_fatigue_tokens": tokens,
                "token_usage_limit": int(max_tokens),
                "token_limit": int(max_tokens),
                "fatigue": fatigue,
                "percent": percent,
                "last_updated": time.time(),
                "session_started_at": getattr(self, "session_started_at", None),
                "episodes_since_sleep": pressure_info["episodes"],
                "raw_messages": pressure_info["raw_messages"],
                "sleep_pressure": pressure_info["pressure"],
                "sleep_pressure_factors": pressure_info["factors"],
                "sleep_latch": sleep_latch,
                "milestone_eased": pressure_info["milestone_eased"],
                # Backward compatibility aliases
                "current_task_weight": tokens,
                "max_weight": int(max_tokens),
                "cognitive_budget": int(max_tokens),
            }

            if isinstance(snap, dict) and snap.get("enabled", True) is not False and isinstance(snap.get("dimensions"), dict):
                payload["dimensions"] = snap["dimensions"]
                payload["relational_cadence"] = snap.get("relational_cadence") or {
                    "hours_since_relational": None,
                    "solitary_pulse_streak": int(getattr(self, "_solitary_pulse_streak", 0) or 0),
                }
                payload["last_decay_delta"] = snap.get("last_decay_delta") or {
                    "elapsed_minutes": 0.0,
                    "weakened_edges": 0,
                    "pruned_edges": 0,
                    "total_weight_lost": 0.0,
                    "top_faded_drawers": [],
                    "observed_at_wake": True,
                }
                payload["cadence"] = snap.get("cadence") or {
                    "last_relational_turn_utc": getattr(self, "_last_relational_turn_utc", None),
                    "solitary_pulse_streak": int(getattr(self, "_solitary_pulse_streak", 0) or 0),
                }
                payload["sleep_cycle"] = snap.get("sleep_cycle") or self.get_sleep_cycle_snapshot(
                    force_empty_session=force_empty_session
                )
                payload["anomalies"] = list(snap.get("anomalies") or [])
                payload["custom_organ_signals"] = dict(snap.get("custom_organ_signals") or {})

            base_dir = paths.get_base_dir_for(self.agent_id)
            state_path = os.path.join(base_dir, "somatic_state.json")
            with state_barrier(base_dir):
                atomic_json_write(state_path, payload)

            self.emit_somatic_state(
                force_empty_session=force_empty_session,
                pressure_info=pressure_info,
            )
        except Exception as e:
            logging.debug(f"Failed to write somatic state: {e}")

    def save_session_state(self):
        """Atomically persists active session messages and somatic/pulse state to session_cache.json."""
        if getattr(self, 'is_paused', False) or getattr(self, '_is_sleep_cycle', False):
            return
        if not hasattr(self, 'agent_id') or not self.agent_id:
            return

        try:
            messages = []
            if self.gemini_worker and hasattr(self.gemini_worker, 'get_session_history'):
                try:
                    messages = self.gemini_worker.get_session_history() or []
                except Exception as e:
                    logging.debug(f"Error fetching session history from worker: {e}")

            from core.session_cache import (
                normalize_session_messages_with_stats,
                normalize_substrate_snapshot,
                save_session_cache,
            )
            from core.perception import substrate_snapshot_to_dict
            in_flight = getattr(self, '_in_flight_prompt', None)
            norm_messages, norm_stats = normalize_session_messages_with_stats(
                messages, in_flight_prompt=in_flight
            )
            self._last_session_cache_stats = dict(norm_stats)

            last_interaction = getattr(self.pulse_engine, 'last_interaction_time', time.time()) if hasattr(self, 'pulse_engine') and self.pulse_engine else time.time()
            sleep_latch = getattr(self, '_sleep_latch', None)
            if not isinstance(sleep_latch, dict):
                sleep_latch = None

            sub_snap = getattr(self, "active_substrate", None)
            if sub_snap is None and self.gemini_worker and hasattr(self.gemini_worker, "get_substrate_info"):
                try:
                    sub_snap = self.gemini_worker.get_substrate_info()
                except Exception:
                    sub_snap = None
            persisted_substrate = normalize_substrate_snapshot(substrate_snapshot_to_dict(sub_snap))

            data = {
                "messages": norm_messages,
                "session_fatigue_tokens": getattr(self, 'session_fatigue_tokens', 0),
                "last_notified_fatigue_threshold": getattr(self, '_last_notified_fatigue_threshold', 0),
                "hard_fatigue_limit_hit": getattr(self, '_hard_fatigue_limit_hit', False),
                "current_task_weight": getattr(self, 'current_task_weight', 0),
                "recent_history": getattr(self, 'recent_history', []),
                "session_started_at": getattr(self, 'session_started_at', None),
                "session_episodes": int(getattr(self, 'session_episodes', 0) or 0),
                "sleep_latch": sleep_latch,
                "milestone_eased": bool(getattr(self, '_milestone_eased', False)),
                "last_substrate_snapshot": persisted_substrate,
                "normalization_stats": norm_stats,
                "pulse_state": {
                    "last_interaction_time": last_interaction,
                    "last_activity_at": last_interaction,
                }
            }
            save_session_cache(self.agent_id, data)
        except Exception as e:
            logging.debug(f"Error in save_session_state for agent {self.agent_id}: {e}")

    def clear_session_state(self):
        """Deletes session_cache.json when memory consolidation has succeeded."""
        try:
            from core.session_cache import clear_session_cache
            clear_session_cache(self.agent_id)
        except Exception as e:
            logging.debug(f"Error clearing session cache for agent {self.agent_id}: {e}")

    def record_activity(self, source: str = "gui"):
        """Records genuine interactive activity across channels and cancels any overnight/boot grace."""
        pe = getattr(self, "pulse_engine", None)
        if pe is not None and hasattr(pe, "user_interacted"):
            pe.user_interacted()
        self._overnight_sleep_pending = False
        self._overnight_sleep_reason = ""
        self._boot_grace_until = 0.0

    def notify_draft_activity(self, has_text: bool):
        """Tracks active GUI input drafting without resetting the multi-channel interaction clock."""
        has_draft = bool(has_text)
        self._draft_has_text = has_draft
        self._draft_last_edited_at = time.time() if has_draft else 0.0

    def _record_episode_start(self):
        if getattr(self, "session_started_at", None) is None:
            self.session_started_at = time.time()
        raw_ep = getattr(self, "session_episodes", 0)
        episodes = int(raw_ep) if isinstance(raw_ep, (int, float)) and not isinstance(raw_ep, bool) else 0
        self.session_episodes = episodes + 1
        self.refresh_somatic_ui_state()

    def arm_deferred_sleep(self, after_idle_minutes: float, reason: Optional[str] = None) -> Dict[str, Any]:
        """Arms an auto-sliding deferred sleep latch without ending the active turn."""
        delay = max(1.0, min(240.0, float(after_idle_minutes)))
        latch = {
            "armed_at": time.time(),
            "after_idle_minutes": delay,
            "reason": str(reason or "").strip(),
        }
        self._sleep_latch = latch
        self._write_somatic_state()
        self.save_session_state()
        return dict(latch)

    def cancel_deferred_sleep(self) -> bool:
        """Cancels any armed deferred sleep latch."""
        had_latch = isinstance(getattr(self, "_sleep_latch", None), dict)
        self._sleep_latch = None
        self._write_somatic_state()
        self.save_session_state()
        return had_latch

    def notify_milestone_completed(self, kind: str = "task", item_id: str = "") -> bool:
        """Applies one-cycle idle easing after substantive milestone completion."""
        if getattr(self, "_is_sleep_cycle", False):
            return False
        info = self.compute_sleep_pressure()
        if info["wake_hours"] >= 2.0 or info["episodes"] >= 10:
            self._milestone_eased = True
            self._write_somatic_state()
            self.save_session_state()
            return True
        return False

    def schedule_overnight_grace_sleep(self, grace_seconds: float = 150.0, reason: str = ""):
        """Schedules silent consolidation after a short grace window on launch or OS resume."""
        self._overnight_sleep_pending = True
        self._overnight_sleep_reason = reason or "Overnight or post-resume consolidation"
        self._boot_grace_until = time.time() + max(0.0, float(grace_seconds))

    def user_interacted(self):
        self.record_activity(source="legacy")

    def toggle_mic(self):
        if self.is_paused:
            return
        self.record_activity(source="voice")

        if hasattr(self, 'audio_service') and self.audio_service and getattr(self.audio_service, 'running', False):
            # User clicked mic while recording -> finish recording immediately
            self.audio_service.finish_listening()
            return

        # If TTS is speaking, interrupt immediately
        self.stop_speech(update_busy_state=False, notify_controller=True)

        # If agent is busy thinking or executing tools, mark audio interjection in progress
        if getattr(self, 'is_busy', False):
            self._audio_interjection_in_progress = True
            self._audio_interjection_event = threading.Event()

        if hasattr(self, 'audio_service') and self.audio_service:
            self.audio_service.start_listening()

    @with_agent_context
    def stop_all_processing(self):
        # Abort any in-flight Internal Council stances immediately & cooperatively
        with self._get_council_lock():
            council_ev = getattr(self, "_active_council_cancel_event", None)
            if council_ev is not None:
                try:
                    council_ev.set()
                except Exception:
                    pass
        if hasattr(self, 'audio_service') and self.audio_service and getattr(self.audio_service, 'running', False):
            self.audio_service.stop_listening()
        if self.gemini_worker and hasattr(self.gemini_worker, 'is_processing') and self.gemini_worker.is_processing:
            self.gemini_worker.abort()
        elif self.gemini_worker and hasattr(self.gemini_worker, 'set_turn_effort_override'):
            try:
                self.gemini_worker.set_turn_effort_override(None)
            except Exception:
                pass
        self.stop_speech(update_busy_state=False, notify_controller=True)

        self._audio_interjection_in_progress = False
        with self._get_interjection_lock():
            self._get_pending_interjections().clear()

        self.event_queue.clear()
        self.is_thinking = False
        self._collapse_active_thought_card()
        logging.info("System: Processing aborted by user.")
        self.set_busy_state(False)

    def toggle_pause(self):
        if getattr(self, '_pausing_in_progress', False):
            return
        self.set_paused(not self.is_paused)

    def set_paused(self, paused: bool):
        if getattr(self, '_pausing_in_progress', False):
            return

        if paused:
            if self.is_paused:
                return

            if self.has_unconsolidated_session(min_fatigue=0.02, min_episodes=2):
                logging.info(f"System: Initiating memory consolidation prior to pausing agent {self.agent_id}...")
                self._pausing_in_progress = True
                self.on_pause_pending.emit(True)
                self.append_to_conversation(
                    "System", "Consolidating memories before pausing... please wait.")

                if self.is_busy:
                    self.stop_all_processing()

                self.trigger_sleep_cycle(reason="Agent pausing", trigger_source="pause")

                def check_busy():
                    if not self.is_busy and not self.is_thinking:
                        self._finalize_pause()
                    else:
                        threading.Timer(1.0, check_busy).start()

                threading.Timer(2.0, check_busy).start()
                return

            self._finalize_pause()
        else:
            if not self.is_paused:
                return
            self._resume_agent()

    def _finalize_pause(self):
        logging.info(f"System: Pausing agent {self.agent_id} (offline)...")
        self._pausing_in_progress = False
        self.is_paused = True
        self.settings_manager.set("core.paused", True)
        self.settings_manager.save()

        for sid in list(self.active_subagents.keys()):
            try:
                self.dispose_subagent(sid)
            except Exception as e:
                logging.debug(f"Error disposing subagent {sid} on pause: {e}")

        self.stop_all_processing()

        if self.gemini_worker and hasattr(self.gemini_worker, 'stop_session'):
            try:
                self.gemini_worker.stop_session()
            except Exception as e:
                logging.debug(f"Error stopping worker session on pause: {e}")

        self.session_fatigue_tokens = 0
        self.session_started_at = None
        self.session_episodes = 0
        self._restored_session_messages = None
        self._sleep_latch = None
        self._milestone_eased = False
        self._overnight_sleep_pending = False
        self._overnight_sleep_reason = ""
        self._boot_grace_until = 0.0
        self._burn_velocity_ewma = 0.0
        self.clear_session_state()
        self._write_somatic_state(force_empty_session=True)
        if hasattr(self, "cerebrum") and self.cerebrum and hasattr(self.cerebrum, "notify_agent_pause"):
            self.cerebrum.notify_agent_pause()
        self.set_busy_state(False)
        self.on_paused_state_changed.emit(True)
        self.append_to_conversation(
            "System", "[Agent Paused - Autonomy and background processing offline]")

    def _resume_agent(self):
        logging.info(f"System: Resuming agent {self.agent_id} (online)...")
        self.is_paused = False
        self.settings_manager.set("core.paused", False)
        self.settings_manager.save()

        self.build_system_prompt()
        if self.cognitive_worker and getattr(self.cognitive_worker, 'available', False):
            tools = self.cerebrum.get_all_tool_declarations()
            self.cognitive_worker.start_session(self.system_prompt, tools=tools)

        if self.pulse_engine:
            self.pulse_engine.last_interaction_time = time.time()
        if hasattr(self, "cerebrum") and self.cerebrum:
            if hasattr(self.cerebrum, "notify_agent_resume"):
                self.cerebrum.notify_agent_resume()
            if self.pulse_engine and hasattr(self.cerebrum, "register_pulse_triggers"):
                self.cerebrum.register_pulse_triggers(self.pulse_engine)

        now = datetime.now().astimezone()
        tz_str = f" ({now.tzname()})" if now.tzname() else ""
        now_str = f"{now.strftime('%A, %Y-%m-%d %H:%M:%S')}{tz_str}"
        self.last_action_result = (
            f"[LIFECYCLE EVENT: Current time: {now_str}. "
            "You have been unpaused and resumed operations. "
            "Orient yourself with Trajectory_get_bearings if needed.]"
        )

        self.on_paused_state_changed.emit(False)
        self.append_to_conversation(
            "System", "[Agent Resumed - Autonomy online]")

    def get_sleep_coordinator(self):
        """Returns the per-agent `SleepCycleCoordinator` synced with live subsystems."""
        from core.sleep_coordinator import SleepCycleCoordinator

        coord = getattr(self, "_sleep_coordinator", None)
        if coord is None:
            coord = SleepCycleCoordinator(
                agent_id=self.agent_id or "default",
                organ_host=getattr(self, "organ_host", None),
                settings_manager=getattr(self, "settings_manager", None),
                mempalace_manager=getattr(self, "mempalace_manager", None),
                telemetry_store=getattr(self, "telemetry_store", None),
                agent_dir=getattr(self, "agent_dir", None),
            )
            self._sleep_coordinator = coord
        else:
            coord.organ_host = getattr(self, "organ_host", None)
            coord.settings_manager = getattr(self, "settings_manager", None)
            coord.mempalace_manager = getattr(self, "mempalace_manager", None)
            coord.telemetry_store = getattr(self, "telemetry_store", None)
            coord.agent_dir = getattr(self, "agent_dir", None)
        return coord

    def _build_sleep_context(
        self,
        *,
        reason: Optional[str] = None,
        trigger_source: Optional[str] = None,
    ):
        """Constructs a `SleepContext` synced with the live 30 Nov Autonomous Sleep Cycle."""
        coord = self.get_sleep_coordinator()
        eff_source = str(trigger_source or getattr(self, "_sleep_trigger_source", None) or "agent_explicit")
        eff_reason = str(reason or getattr(self, "_sleep_reason", None) or "")
        try:
            fatigue = float(self.get_fatigue()) if hasattr(self, "get_fatigue") else 0.0
        except Exception:
            fatigue = 0.0

        is_low_token = False
        sm = getattr(self, "settings_manager", None)
        if sm is not None and hasattr(sm, "get"):
            try:
                is_low_token = bool(sm.get("core.low-token-mode", False))
            except Exception:
                is_low_token = False

        in_quiet = False
        wake_hours = 0.0
        episodes = int(getattr(self, "session_episodes", 0) or 0)
        if hasattr(self, "compute_sleep_pressure") and callable(self.compute_sleep_pressure):
            try:
                pinfo = self.compute_sleep_pressure()
                if isinstance(pinfo, dict):
                    in_quiet = bool(pinfo.get("in_quiet_hours", False))
                    wake_hours = float(pinfo.get("wake_hours", 0.0) or 0.0)
                    episodes = int(pinfo.get("episodes", episodes) or episodes)
            except Exception:
                pass
        elif hasattr(self, "is_in_quiet_hours") and callable(self.is_in_quiet_hours):
            try:
                in_quiet = bool(self.is_in_quiet_hours())
            except Exception:
                in_quiet = False

        budget_posture = "unbounded"
        if hasattr(self, "get_household_budget_posture") and callable(self.get_household_budget_posture):
            try:
                budget_posture = str(self.get_household_budget_posture() or "unbounded")
            except Exception:
                budget_posture = "unbounded"

        active_sub = getattr(self, "active_substrate", None)
        if active_sub is None:
            worker = getattr(self, "cognitive_worker", None) or getattr(self, "gemini_worker", None)
            if worker is not None and hasattr(worker, "get_substrate_info"):
                try:
                    sub = worker.get_substrate_info()
                    from core.base_cognitive_worker import SubstrateSnapshot
                    if isinstance(sub, SubstrateSnapshot):
                        active_sub = sub
                except Exception:
                    active_sub = None

        is_emerg_override = True if (getattr(self, "_hard_fatigue_limit_hit", False) or eff_source == "hard_limit") else None
        return coord.create_context(
            trigger_source=eff_source,
            reason=eff_reason,
            fatigue_ratio=fatigue,
            low_token_mode=is_low_token,
            active_substrate=active_sub,
            in_quiet_hours=in_quiet,
            budget_posture=budget_posture,
            wake_hours=wake_hours,
            session_episodes=episodes,
            is_emergency_override=is_emerg_override,
        )

    def _build_sleep_cycle_prompt(
        self,
        reason: Optional[str] = None,
        trigger_source: str = "agent_explicit",
    ) -> Tuple[str, str]:
        """Builds the canonical Phase 1 (Beat 1 & Beat 2) consolidation prompt via SleepCycleCoordinator."""
        self._sleep_reason = str(reason or "")
        coord = self.get_sleep_coordinator()
        ctx = self._build_sleep_context(reason=reason, trigger_source=trigger_source)
        self._active_sleep_context = ctx
        self._sleep_phase = "core_beats"
        self._sleep_beat3_writes = 0
        title, prompt, phase1_ids = coord.build_phase1_prompt(ctx)
        self._active_sleep_beat_ids = list(phase1_ids)
        return title, prompt

    def trigger_sleep_cycle(
        self,
        reason: Optional[str] = None,
        trigger_source: str = "agent_explicit",
    ) -> bool:
        """
        Triggers an autonomous Memory Consolidation (Sleep Cycle) for the agent.
        Can be invoked explicitly via SystemTool (System_sleep) or autonomically by PulseEngine.
        """
        if getattr(self, '_is_sleep_cycle', False):
            logging.warning("trigger_sleep_cycle called while sleep cycle already in progress.")
            return False
        if getattr(self, 'is_paused', False) and trigger_source != "pause":
            logging.warning("trigger_sleep_cycle called while agent is paused.")
            return False

        self._sleep_trigger_source = str(trigger_source or "agent_explicit")
        self._sleep_started_ts = time.time()
        try:
            self._sleep_fatigue_at_start = float(self.get_fatigue()) if hasattr(self, "get_fatigue") else 0.0
        except Exception:
            self._sleep_fatigue_at_start = 0.0

        title, context = self._build_sleep_cycle_prompt(reason=reason, trigger_source=trigger_source)
        pe = getattr(self, 'pulse_engine', None)
        if pe is not None:
            self._last_sleep_attempt_ts = time.time()
            pe.fire_pulse(title, context, "sleep_cycle")
            return True
        return False

    def _is_truly_busy(self) -> bool:
        worker_busy = bool(self.gemini_worker and getattr(self.gemini_worker, 'is_processing', False))
        speaking_busy = bool((self.tts_worker and self.tts_worker.is_alive()) or len(self.speech_queue) > 0)
        tool_busy = getattr(self, '_is_executing_tools', False)
        audio_busy = bool(hasattr(self, 'audio_service') and self.audio_service and getattr(self.audio_service, 'running', False))
        return worker_busy or speaking_busy or tool_busy or audio_busy

    def process_text_input(self, text, audio_path=None):
        if not text or self.is_paused:
            return
        self.record_activity(source="gui")
        if self.is_busy and not self._is_truly_busy():
            logging.warning(
                f"Agent {self.agent_id} detected in stale busy state during process_text_input. "
                "Recovering to idle state."
            )
            self.is_thinking = False
            self.set_busy_state(False)
            self.event_queue.clear()

        # If sleep cycle consolidation is active, queue normally so it runs right after wake
        if getattr(self, '_is_sleep_cycle', False):
            self.append_to_conversation("User", text)
            self.event_queue.append({"type": "input", "text": text, "audio_path": audio_path})
            return

        worker_busy = bool(self.gemini_worker and getattr(self.gemini_worker, 'is_processing', False))
        tool_busy = getattr(self, '_is_executing_tools', False)

        if worker_busy or tool_busy:
            # Immediate TTS Interruption
            self.stop_speech(update_busy_state=False, notify_controller=True)

            # Immediate UI log display with "User (Interjection)"
            self.append_to_conversation("User (Interjection)", text)
            self._record_episode_start()

            # Store in thread-safe pending interjections queue
            with self._get_interjection_lock():
                self._get_pending_interjections().append((text, audio_path))

            logging.info(f"Queued User Interjection during active cycle: '{text}' (audio: {bool(audio_path)})")
        else:
            self.stop_speech(update_busy_state=False, notify_controller=True)
            self.process_input(text, audio_path=audio_path)

    @with_agent_context
    def finish_thinking(self):
        logging.debug("finish_thinking called")
        self.is_thinking = False
        self._in_flight_prompt = None
        self._collapse_active_thought_card()

        # Drain any pending interjections that arrived right as thinking was finishing
        interjections = []
        with self._get_interjection_lock():
            q = self._get_pending_interjections()
            if q:
                interjections = list(q)
                q.clear()

        for t, a in interjections:
            self.event_queue.append({"type": "input", "text": t, "audio_path": a})

        if hasattr(self, 'mempalace_manager') and self.mempalace_manager:
            try:
                is_sleep = getattr(self, '_is_sleep_cycle', False)
                self.mempalace_manager.flush_turn_coactivation(is_sleep_cycle=is_sleep)
            except Exception as e:
                logging.warning(f"Error flushing turn coactivation in finish_thinking: {e}")

        # Drain post-turn worker perception telemetry (modality fidelity, media culling, cache-miss tokens)
        worker = getattr(self, "cognitive_worker", None) or getattr(self, "gemini_worker", None)
        post_updates: Dict[str, Any] = {}
        if worker is not None:
            try:
                w_mods = worker.consume_modality_fidelity() if hasattr(worker, "consume_modality_fidelity") else []
                if w_mods:
                    post_updates["modality_fidelity"] = [
                        r.to_dict() if hasattr(r, "to_dict") else dict(r)
                        for r in w_mods
                        if hasattr(r, "to_dict") or isinstance(r, dict)
                    ]
                    stripped_n = sum(1 for r in post_updates["modality_fidelity"] if r.get("ingestion_mode") == "stripped_unsupported")
                    if stripped_n > 0:
                        post_updates.setdefault("truncations", {})["media_stripped_count"] = stripped_n
            except Exception:
                pass
            try:
                cull_info = worker.consume_media_culling() if hasattr(worker, "consume_media_culling") else {"count": 0}
                culled_n = int((cull_info or {}).get("count", 0) or 0)
                culled_bytes = max(0, int((cull_info or {}).get("dropped_bytes", 0) or 0))
                if culled_n > 0:
                    post_updates.setdefault("truncations", {})["media_culled_count"] = culled_n
                    if culled_bytes > 0:
                        post_updates.setdefault("truncations", {})["media_culled_bytes"] = culled_bytes
                    ts = getattr(self, "telemetry_store", None)
                    if ts is not None:
                        ts.record_truncation(
                            category="media_culling",
                            dropped_count=culled_n,
                            dropped_bytes=culled_bytes,
                        )
            except Exception:
                pass
            try:
                cache_miss = int(worker.consume_cache_miss_tokens() or 0) if hasattr(worker, "consume_cache_miss_tokens") else 0
                if cache_miss > 0:
                    post_updates.setdefault("substrate", {})["contemplate_cache_miss_tokens"] = cache_miss
                    ts = getattr(self, "telemetry_store", None)
                    if ts is not None:
                        ts.record_organ_metrics(
                            organ_id="perception_lens",
                            hook_name="contemplate_cache",
                            succeeded=True,
                            metrics={"cache_miss_tokens": cache_miss},
                        )
            except Exception:
                pass
        self._post_turn_perception_updates = post_updates

        organ_host = getattr(self, "organ_host", None)
        ran_perception_lens = False
        if organ_host is not None:
            try:
                is_sleep = bool(getattr(self, "_is_sleep_cycle", False))
                trace_kind = "sleep" if is_sleep else ("user" if getattr(self, "_is_user_interaction", False) else "pulse")
                collected = organ_host.run_post_turn_trace(self._build_organ_context(trace_kind))
                ran_perception_lens = "perception_lens" in (collected or {})
            except Exception as _trace_err:
                logging.debug(f"CognitiveOrganHost post-turn trace warning: {_trace_err}")

        if post_updates and not ran_perception_lens:
            try:
                buf = self.get_perception_buffer()
                if len(buf) > 0:
                    buf.update_latest(**post_updates)
            except Exception:
                pass
        self._post_turn_perception_updates = {}
        self._active_turn_priming = None
        self._active_turn_provenance = None

        if not getattr(self, "_is_sleep_cycle", False):
            self._write_somatic_state()
        self.save_session_state()
        self.check_cycle_completion()

    @with_agent_context
    def check_cycle_completion(self):
        is_speaking = (self.tts_worker and self.tts_worker.is_alive()) or len(
            self.speech_queue) > 0
        if getattr(self, 'is_paused', False):
            self.set_busy_state(False, speaking=bool(is_speaking))
            return
        logging.debug(
            f"check_cycle_completion evaluated is_speaking: {is_speaking}, is_thinking: {self.is_thinking}")
        if not self.is_thinking and not is_speaking:
            logging.debug(
                "check_cycle_completion calling set_busy_state(False)")

            if getattr(self, '_is_sleep_cycle', False):
                coord = self.get_sleep_coordinator()
                sleep_phase = getattr(self, "_sleep_phase", None) or "core_beats"
                sleep_ctx = getattr(self, "_active_sleep_context", None)
                if sleep_ctx is None:
                    sleep_ctx = self._build_sleep_context()
                    self._active_sleep_context = sleep_ctx

                # Branch A: Phase 1 (Beat 1/2) failed -> strict fail-closed rollback
                if sleep_phase != "beat3" and getattr(self, '_sleep_cycle_error', False):
                    self._is_sleep_cycle = False
                    self._sleep_cycle_error = False
                    self._sleep_phase = None
                    self._active_sleep_context = None
                    self._active_sleep_beat_ids = []
                    self._sleep_beat3_writes = 0
                    logging.warning(
                        "System: Memory consolidation (Sleep Cycle) failed due to an error. "
                        "Preserving active session context and fatigue for retry."
                    )
                    ts = getattr(self, "telemetry_store", None)
                    if ts is not None:
                        try:
                            dur_ms = int(max(0.0, (time.time() - float(getattr(self, "_sleep_started_ts", 0.0) or time.time())) * 1000.0))
                            fat_at_sleep = float(getattr(self, "_sleep_fatigue_at_start", 0.0) or self.get_fatigue())
                            ts.record_sleep_completion(
                                trigger_source=str(getattr(self, "_sleep_trigger_source", "") or "unknown"),
                                fatigue_at_sleep=fat_at_sleep,
                                beats_completed=0,
                                beats_attempted=max(2, len(sleep_ctx.phase1_beat_ids)),
                                succeeded=False,
                                duration_ms=dur_ms,
                            )
                        except Exception:
                            pass
                    if self.gemini_worker and hasattr(self.gemini_worker, 'set_session_history'):
                        from core.session_cache import load_session_cache
                        cache_data = load_session_cache(self.agent_id)
                        if cache_data and "messages" in cache_data:
                            try:
                                self.gemini_worker.set_session_history(cache_data["messages"])
                            except Exception as e:
                                logging.warning(f"Error restoring cached session turns after failed sleep cycle: {e}")
                    self._write_somatic_state()

                # Branch B: Phase 1 (Beat 1/2) succeeded -> STM compaction -> Pre-Beat-3 -> optional Beat 3
                elif sleep_phase != "beat3":
                    coord.complete_phase1_beats(sleep_ctx, summary="phase1_committed")

                    # Fixed STM Compaction Order: compact operational STM *before* Beat 3
                    coord.run_pre_beat3_stm_compaction(sleep_ctx, max_active=5)

                    # Pre-Beat-3 0-token Graph Consolidation Pass under state_barrier
                    coord.run_pre_beat3_graph_pass(sleep_ctx)

                    # Evaluate Phase 2 (Beat 3 + custom Tier 2 post-graph ConsolidationBeats)
                    phase2_prompt, phase2_ids, _ = coord.prepare_phase2_prompt(sleep_ctx)
                    can_dispatch_beat3 = (
                        bool(phase2_prompt)
                        and self.gemini_worker is not None
                        and hasattr(self.gemini_worker, "send_prompt")
                        and not getattr(self, "_pausing_in_progress", False)
                        and not getattr(self, "_shutdown_flag", False)
                    )
                    if can_dispatch_beat3:
                        self._sleep_phase = "beat3"
                        self._sleep_beat3_writes = 0
                        self._sleep_cycle_error = False
                        self._is_sleep_cycle = True
                        self.is_thinking = True
                        self.set_busy_state(True)
                        try:
                            self.gemini_worker.send_prompt(phase2_prompt)
                            return
                        except Exception as b3_err:
                            logging.warning(
                                f"System: Beat 3 dispatch failed ({b3_err}); preserving Beat 1/2 commits and waking cleanly."
                            )
                            self.is_thinking = False
                            coord.complete_phase2_beats(
                                sleep_ctx,
                                phase2_ids,
                                succeeded=False,
                                error_msg=str(b3_err),
                            )
                    self._finalize_sleep_cycle(sleep_ctx)

                # Branch C: Phase 2 (Beat 3) finished (success, null-pass, or error/timeout -> ALWAYS wake cleanly!)
                else:
                    if getattr(self, "_sleep_cycle_error", False):
                        self._sleep_cycle_error = False
                        logging.warning(
                            "System: Sleep Beat 3 encountered an error/timeout; preserving Beat 1/2 commits and waking cleanly."
                        )
                        coord.complete_phase2_beats(
                            sleep_ctx,
                            succeeded=False,
                            error_msg="error/timeout",
                        )
                    else:
                        writes = int(getattr(self, "_sleep_beat3_writes", 0) or 0)
                        coord.complete_phase2_beats(
                            sleep_ctx,
                            succeeded=True,
                            writes_count=writes,
                        )
                    self._finalize_sleep_cycle(sleep_ctx)

            if getattr(self, '_pending_settings_reload', False):
                self._pending_settings_reload = False
                self._pending_engram_reload = False
                logging.info(
                    f"Applying deferred settings reload for Agent {self.agent_id} after thought completion.")
                self.reload_settings()
            elif getattr(self, '_pending_engram_reload', False):
                self._pending_engram_reload = False
                logging.info(
                    f"Applying deferred Tier 2 Engram hot-reload for Agent {self.agent_id} after thought completion.")
                self.reload_engrams()

            self.set_busy_state(False)
            if self.event_queue:
                logging.debug(
                    "check_cycle_completion popping next event from queue")
                next_event = self.event_queue.pop(0)
                if next_event["type"] == "input":
                    self.process_input(next_event["text"], audio_path=next_event.get("audio_path"))
                elif next_event["type"] == "pulse":
                    self.process_pulse(next_event["text"], purpose=next_event.get("purpose"))
        else:
            is_replay_only = (
                getattr(self, '_active_speech_is_replay', False)
                and not self.is_thinking
                and not getattr(self, '_is_executing_tools', False)
            )
            busy_flag = False if is_replay_only else True
            logging.debug(
                f"check_cycle_completion calling set_busy_state({busy_flag}, speaking={is_speaking})")
            self.set_busy_state(busy_flag, speaking=is_speaking)

    def _finalize_sleep_cycle(self, sleep_ctx) -> None:
        """Post-Sleep Finalizer: resets fatigue/session, logs telemetry & 1-line Beat 3 wake trace, rebuilds prompt."""
        from core.sleep_coordinator import format_beat3_wake_trace

        logging.info("System: Memory consolidation complete. Resetting active session context...")
        pre_sleep_fatigue = float(
            getattr(self, "_sleep_fatigue_at_start", 0.0)
            or (getattr(sleep_ctx, "fatigue_ratio", 0.0) if sleep_ctx is not None else 0.0)
            or (self.get_fatigue() if hasattr(self, "get_fatigue") else 0.0)
        )
        sleep_trigger_src = str(
            getattr(sleep_ctx, "trigger_source", None)
            or getattr(self, "_sleep_trigger_source", None)
            or "unknown"
        )
        sleep_started = float(
            getattr(self, "_sleep_started_ts", 0.0)
            or (getattr(sleep_ctx, "sleep_started_ts", 0.0) if sleep_ctx is not None else 0.0)
            or 0.0
        )
        sleep_dur_ms = int(max(0.0, (time.time() - sleep_started) * 1000.0)) if sleep_started > 0 else 0

        self._is_sleep_cycle = False
        self._sleep_cycle_error = False
        self._sleep_phase = None
        self._active_sleep_context = None
        self._active_sleep_beat_ids = []
        self._sleep_beat3_writes = 0

        self.session_fatigue_tokens = 0
        self._last_notified_fatigue_threshold = 0
        self.current_task_weight = 0
        self._burn_velocity_ewma = 0.0
        self.session_started_at = None
        self.session_episodes = 0
        self._restored_session_messages = None
        self._sleep_latch = None
        self._milestone_eased = False
        self._overnight_sleep_pending = False
        self._overnight_sleep_reason = ""
        self._boot_grace_until = 0.0
        self._last_sleep_attempt_ts = 0.0

        sm = getattr(self, "settings_manager", None)
        if sm is not None:
            try:
                sm.set("core.auto-pulse.last-sleep-cycle", time.time())
                sm.save()
            except Exception as e:
                logging.warning(f"Post-sleep timestamp update warning: {e}")

        self.clear_session_state()
        try:
            from core.cache_manager import CacheManager
            CacheManager.clear_all_agent_expired_caches(self.agent_id, max_age_days=1.0)
        except Exception:
            pass

        # Safety net: operational STM compaction normally ran BEFORE Beat 3
        if (
            sleep_ctx is not None
            and not getattr(sleep_ctx, "stm_compacted", False)
            and hasattr(self, "mempalace_manager")
            and self.mempalace_manager
            and hasattr(self.mempalace_manager, "compact_short_term_for_sleep")
        ):
            try:
                self.mempalace_manager.compact_short_term_for_sleep(max_active=5)
                sleep_ctx.stm_compacted = True
            except Exception as e:
                logging.warning(f"Post-sleep STM compaction warning: {e}")

        # Telemetry: sleep completion & graph health snapshot
        beats_completed = max(2, len(getattr(sleep_ctx, "completed_beats", []) or []))
        beats_attempted = max(
            beats_completed,
            len(getattr(sleep_ctx, "phase1_beat_ids", []) or [])
            + len(getattr(sleep_ctx, "phase2_beat_ids", []) or []),
            2,
        )
        ts = getattr(self, "telemetry_store", None)
        if ts is not None:
            try:
                ts.record_sleep_completion(
                    trigger_source=sleep_trigger_src,
                    fatigue_at_sleep=pre_sleep_fatigue,
                    beats_completed=beats_completed,
                    beats_attempted=beats_attempted,
                    succeeded=True,
                    duration_ms=sleep_dur_ms,
                )
                morpho = getattr(getattr(self, "mempalace_manager", None), "morpho_layer", None)
                if morpho is not None:
                    ts.record_graph_health_from_morpho(morpho)
            except Exception as _tel_sleep_err:
                logging.debug(f"TelemetryStore sleep metrics warning: {_tel_sleep_err}")

        # Deterministic Active Inference expiry sweep post-sleep
        try:
            self.sweep_expired_predictions()
        except Exception as _ai_sleep_err:
            logging.warning(f"Post-sleep Active Inference expiry sweep warning: {_ai_sleep_err}")

        # Step 14 post-sleep hooks: advance Layer 0.5 Playbook review cycles & evaluate Loop 2 tripwires
        playbook_due_count = 0
        try:
            if sm is None or bool(sm.get("core.rsi.playbook_enabled", True)):
                due_rules = self.get_cognitive_playbook().advance_sleep_cycle(caller_agent_id=self.agent_id)
                playbook_due_count = len(due_rules)
        except Exception as _pb_sleep_err:
            logging.warning(f"Post-sleep Playbook review advancement warning: {_pb_sleep_err}")

        try:
            if sm is None or bool(sm.get("core.rsi.experiments_enabled", True)):
                morpho_live = getattr(getattr(self, "mempalace_manager", None), "morpho_layer", None)
                self.get_self_experiment_engine().evaluate_live_tripwires(
                    morpho_layer=morpho_live,
                    telemetry_store=ts,
                    advance_cycle=True,
                    caller_agent_id=self.agent_id,
                )
        except Exception as _exp_sleep_err:
            logging.warning(f"Post-sleep SelfExperiment tripwire evaluation warning: {_exp_sleep_err}")

        if ts is not None and hasattr(ts, "record_sleep_metric"):
            try:
                ts.record_sleep_metric(
                    fatigue_at_sleep=pre_sleep_fatigue,
                    beats_completed=beats_completed,
                    stm_archived_count=0,
                    stm_spillover_ratio=0.0,
                    playbook_due_count=playbook_due_count,
                )
            except Exception as _sm_err:
                logging.debug(f"TelemetryStore sleep_metric warning: {_sm_err}")

        # Rebuild system prompt so any Beat 3 waking_intuition STM note is visible on wake
        self.build_system_prompt()

        beat3_trace = format_beat3_wake_trace(sleep_ctx)
        self._last_beat3_wake_trace = beat3_trace
        # Local system/thought trace only (Speaker_* remains strictly silent!)
        if hasattr(self, "append_to_conversation") and callable(self.append_to_conversation):
            try:
                self.append_to_conversation("System", beat3_trace)
            except Exception:
                pass

        now = datetime.now().astimezone()
        tz_str = f" ({now.tzname()})" if now.tzname() else ""
        now_str = f"{now.strftime('%A, %Y-%m-%d %H:%M:%S')}{tz_str}"

        if getattr(self, '_hard_fatigue_limit_hit', False):
            self.last_action_result = (
                f"[LIFECYCLE EVENT: Current time: {now_str}. "
                "Completed emergency consolidation at 100% token capacity; Beat 3 skipped for rapid recovery. "
                f"{beat3_trace} "
                "Your Layer 1 short-term continuity and mirrors have been synthesized, and your fatigue has been restored to 0%. "
                "Orient yourself with Trajectory_get_bearings before taking new action.]"
            )
            self._hard_fatigue_limit_hit = False
        else:
            self.last_action_result = (
                f"[LIFECYCLE EVENT: Current time: {now_str}. "
                "You have completed memory consolidation and awoken to a new waking cycle. "
                f"{beat3_trace} "
                "Your Layer 1 short-term continuity and mirrors have been synthesized, and your fatigue has been restored to 0%. "
                "Orient yourself with Trajectory_get_bearings before taking new action.]"
            )

        if self.gemini_worker:
            tools = self.cerebrum.get_all_tool_declarations()
            if hasattr(self.gemini_worker, 'stop_session'):
                self.gemini_worker.stop_session()
            if hasattr(self.gemini_worker, 'start_session'):
                if not getattr(self, '_pausing_in_progress', False) and not getattr(self, '_shutdown_flag', False):
                    self.gemini_worker.start_session(self.system_prompt, tools=tools, clear_history=True)

        self._write_somatic_state(force_empty_session=True)

    def prune_expired_caches(self, max_age_days: float = 1.0) -> None:
        """Prunes all temporary cache files (audio, media, browser screenshots/cache) older than max_age_days."""
        try:
            from core.cache_manager import CacheManager
            CacheManager.clear_all_agent_expired_caches(self.agent_id, max_age_days=max_age_days)
        except Exception as e:
            logging.warning(f"Orchestrator: Failed to prune expired caches: {e}")

    def _is_worker_mismatch(self) -> bool:
        """Checks via CognitiveWorkerRegistry whether the active worker matches provider & API key."""
        provider = self.settings_manager.get("core.api-provider", "gemini")
        registry = self._get_worker_registry()
        expected_cls = registry.resolve_worker_class(
            provider,
            agent_id=self.agent_id,
            settings_manager=self.settings_manager,
        )
        worker = self.cognitive_worker
        if worker is None:
            return True
        if type(worker) is not expected_cls:
            return True
        if hasattr(worker, "matches_api_key") and not worker.matches_api_key(self.settings_manager):
            return True
        return False

    @with_agent_context
    def process_input(self, text, audio_path=None, sender="User"):
        if self.is_paused:
            logging.debug(f"Input rejected: Agent {self.agent_id} is paused.")
            return

        if self._is_worker_mismatch():
            logging.info(
                "System: Settings or API Key change detected. Hot-reloading Worker...")
            self.reload_settings()

        if not self.cognitive_worker or not getattr(self.cognitive_worker, 'available', False):
            logging.error(
                "System: The Cognitive Worker failed to initialise (worker is None or unavailable).")
            self.append_to_conversation(
                "System", "The Cognitive Worker failed to initialise")
            self.set_busy_state(False)
            return

        if not self.cognitive_worker.running:
            logging.info("System: Brain offline. Starting session...")
            self.build_system_prompt()
            tools = self.cerebrum.get_all_tool_declarations()
            logging.debug("Calling self.gemini_worker.start_session...")
            self.gemini_worker.start_session(self.system_prompt, tools=tools)
            logging.debug("start_session returned.")

        if sender:
            self.append_to_conversation(sender, text)
        self.record_activity(source="gui")
        self.record_relational_turn()
        self._record_episode_start()
        self._write_somatic_state()
        self.is_thinking = True
        self.set_busy_state(True)
        self.current_user_prompt = text
        self._is_sleep_cycle = False
        self._sleep_phase = None
        self._active_sleep_context = None
        self._sleep_beat3_writes = 0
        self._active_turn_provenance = None
        self._is_user_interaction = True
        self._speaker_invoked_in_cycle = False
        self._user_turn_nudged = False
        self._fake_tool_turn_nudged = False

        with self.budget_lock:
            self.current_task_weight = self.session_fatigue_tokens
            self.current_loop_count = 0
            self._last_notified_weight_threshold = 0
            self.last_executed_command = None
            self.duplicate_command_count = 0
            self.accumulated_thoughts = ""

        threading.Thread(target=self._async_query_prep, args=(
            text, None, audio_path), daemon=True).start()

    def _async_query_prep(self, text, history=None, audio_path=None):
        try:
            from core.logger_config import agent_id_var
            agent_id_var.set(self.agent_id)
            logging.debug("_async_query_prep started.")

            user_name = "User"
            if hasattr(self, 'config_manager') and self.config_manager:
                configured_name = self.config_manager.get("user-full-name", "").strip()
                if configured_name:
                    user_name = configured_name

            worker = getattr(self, "cognitive_worker", None) or getattr(self, "gemini_worker", None)
            is_contemplate = bool(
                worker is not None
                and hasattr(worker, "get_turn_effort_override")
                and worker.get_turn_effort_override() in ("medium", "high", "max")
            )
            _, sub_notice, _ = self.check_substrate_transition(
                consume=True,
                reason_override=("System_contemplate effort escalation" if is_contemplate else ""),
            )

            prompt = "[CHANNEL: LOCAL_GUI]\n"
            if sub_notice:
                prompt += f"{sub_notice}\n\n"
            if self.last_action_result:
                prompt += f"[System Feedback from previous turn]: {self.last_action_result}\n\n"
                self.last_action_result = None

            turn_modality_records = []
            if audio_path:
                audio_svc = getattr(self, "audio_service", None)
                svc_rec = getattr(audio_svc, "last_modality_fidelity", None) if audio_svc is not None else None
                if svc_rec is not None:
                    turn_modality_records.append(svc_rec)
                    audio_svc.last_modality_fidelity = None
                    if getattr(svc_rec, "ingestion_mode", "") != "native_multimodal":
                        sm_p = getattr(self, "settings_manager", None)
                        fidelity_on = bool(sm_p.get("core.perception.modality_fidelity_notices", True)) if sm_p is not None else True
                        if fidelity_on:
                            from core.perception import format_modality_fidelity_qualifier
                            qual = format_modality_fidelity_qualifier(svc_rec)
                            if qual and qual not in prompt:
                                prompt += f"{qual}\n\n"

            matched = []
            recalled_drawer_ids = set()
            if hasattr(self, 'mempalace_manager') and self.mempalace_manager and text:
                try:
                    mirrors = self.mempalace_manager._load_mirrors()
                    known_entities = [k for k in mirrors.keys() if isinstance(k, str) and k.lower() != "self" and len(k) > 2]
                    matched = [ent for ent in known_entities if ent.lower() in text.lower()]
                    if matched:
                        ctx = self.mempalace_manager.get_entity_context(matched[:2])
                        if ctx:
                            prompt += f"[Proactive Memory Recall for {', '.join(matched[:2])}]:\n{ctx}\n\n"
                            recalled_drawer_ids = set(re.findall(r"\[Drawer #([^\]]+)\]", ctx))
                except Exception as e:
                    logging.debug(f"Proactive entity recall check error: {e}")

            if (
                hasattr(self, "mempalace_manager")
                and self.mempalace_manager
                and getattr(self.mempalace_manager, "_morpho_enabled", False) is True
                and hasattr(self.mempalace_manager, "_get_prospective_memory_context")
            ):
                try:
                    active_perspectives = list(dict.fromkeys([p for p in ([user_name] + matched[:2]) if p]))
                    prosp_ctx = self.mempalace_manager._get_prospective_memory_context(
                        active_perspectives=active_perspectives
                    )
                    if isinstance(prosp_ctx, str) and prosp_ctx.strip():
                        norm_prosp = prosp_ctx.strip()
                        if norm_prosp != getattr(self, "_last_prospective_context", None):
                            if hasattr(self, "deliver_memory_refresh"):
                                self.deliver_memory_refresh(prosp_ctx)
                            else:
                                self._pending_prospective_refresh = self._format_prospective_refresh_delta(prosp_ctx)
                            self._last_prospective_context = norm_prosp
                except Exception as e:
                    logging.debug(f"Interlocutor prospective memory refresh error: {e}")

            prospective_delta = self.consume_pending_prospective_refresh()
            if prospective_delta:
                prompt += f"{prospective_delta}\n\n"

            self._active_turn_priming = None
            if (
                hasattr(self, "mempalace_manager")
                and self.mempalace_manager
                and text
                and hasattr(self.mempalace_manager, "prime_for_input")
            ):
                try:
                    if recalled_drawer_ids:
                        try:
                            priming_hint = self.mempalace_manager.prime_for_input(
                                text, exclude_drawer_ids=recalled_drawer_ids
                            )
                        except TypeError:
                            priming_hint = self.mempalace_manager.prime_for_input(text)
                            if isinstance(priming_hint, str) and priming_hint.strip():
                                kept_lines = []
                                bullet_count = 0
                                for ln in priming_hint.splitlines():
                                    m_did = re.search(r"- \[Drawer #([^\]]+)\]", ln)
                                    if m_did:
                                        if m_did.group(1) in recalled_drawer_ids:
                                            continue
                                        bullet_count += 1
                                    kept_lines.append(ln)
                                priming_hint = "\n".join(kept_lines) if bullet_count > 0 else ""
                    else:
                        priming_hint = self.mempalace_manager.prime_for_input(text)
                    if isinstance(priming_hint, str) and priming_hint.strip():
                        prompt += f"{priming_hint.strip()}\n\n"
                        primed_drawer_ids = {
                            d.strip()
                            for d in re.findall(r"- \[Drawer #([^\]]+)\]", priming_hint)
                            if isinstance(d, str) and d.strip()
                        }
                        ts = getattr(self, "telemetry_store", None)
                        priming_event_id = None
                        if ts is not None:
                            cue_count = len(primed_drawer_ids) or len(re.findall(r"- \[Drawer #", priming_hint)) or 1
                            mp_trace = getattr(self.mempalace_manager, "_last_priming_trace", None)
                            max_sim, max_pot = self._extract_priming_trace_scores(
                                mp_trace,
                                priming_hint=priming_hint,
                                fired=True,
                            )
                            priming_event_id = ts.record_priming_event(
                                fired=True,
                                used=False,
                                cue_count=cue_count,
                                char_count=len(priming_hint.strip()),
                                organ_id="core_mempalace",
                                max_similarity=max_sim,
                                max_potential=max_pot,
                                drawer_ids=sorted(primed_drawer_ids),
                            )
                        if (
                            isinstance(priming_event_id, int)
                            and not isinstance(priming_event_id, bool)
                            and primed_drawer_ids
                        ):
                            self._active_turn_priming = {
                                "event_id": priming_event_id,
                                "drawer_ids": primed_drawer_ids,
                                "marked_used": False,
                            }
                    else:
                        ts = getattr(self, "telemetry_store", None)
                        if ts is not None:
                            mp_trace = getattr(self.mempalace_manager, "_last_priming_trace", None)
                            max_sim, max_pot = self._extract_priming_trace_scores(
                                mp_trace,
                                priming_hint="",
                                fired=False,
                            )
                            ts.record_priming_event(
                                fired=False,
                                used=False,
                                cue_count=0,
                                char_count=0,
                                organ_id="core_mempalace",
                                max_similarity=max_sim,
                                max_potential=max_pot,
                            )
                except Exception as e:
                    logging.debug(f"Perturbation prospective priming skipped: {e}")

            organ_host = getattr(self, "organ_host", None)
            self._active_turn_interlocutors = self.extract_turn_interlocutors(
                channel="LOCAL_GUI",
                sender=user_name,
                text=text or "",
            )
            self._active_turn_perception_context = {
                "turn_kind": "contemplate" if is_contemplate else "user",
                "transition_notice": sub_notice,
                "modality_records": turn_modality_records,
            }
            recorded_by_lens = False
            try:
                if organ_host is not None and text:
                    try:
                        prime_ctx = self._build_organ_context("contemplate" if is_contemplate else "user")
                        organ_prime = organ_host.run_pre_turn_prime(prime_ctx, text)
                        if organ_prime and organ_prime.turn_priming_fragment:
                            prompt += f"{organ_prime.turn_priming_fragment}\n\n"
                        if organ_prime and isinstance(organ_prime.telemetry_metrics, dict) and "perception_lens" in organ_prime.telemetry_metrics:
                            recorded_by_lens = True
                    except Exception as _org_prime_err:
                        logging.debug(f"CognitiveOrganHost pre_turn_prime skipped: {_org_prime_err}")
                elif self._active_turn_interlocutors:
                    try:
                        sm_ai = getattr(self, "settings_manager", None)
                        ai_on = bool(sm_ai.get("core.empathy.active_inference_enabled", True)) if sm_ai is not None else True
                        ltm_ai = bool(sm_ai.get("core.low-token-mode", False)) if sm_ai is not None else False
                        if ai_on:
                            ledger = self.get_prediction_ledger()
                            matched_preds = ledger.get_pending_for_interlocutor(
                                self._active_turn_interlocutors,
                                limit=(1 if ltm_ai else 2),
                            )
                            if matched_preds:
                                cue_lines = ["[Private Calibration Cue — DO NOT quote externally]"]
                                for mp_item in matched_preds:
                                    cue_lines.append(
                                        f"- [{mp_item['id']} | {mp_item['perspective']} | S{mp_item['sphere_level']} | "
                                        f"{mp_item['basis']} | conf={float(mp_item['stated_confidence']):.2f} | "
                                        f"exp={str(mp_item.get('expires_at', ''))[:10]}] {str(mp_item.get('expected_state', ''))[:150]}"
                                    )
                                prompt += "\n".join(cue_lines) + "\n\n"
                    except Exception as _ai_cue_err:
                        logging.debug(f"Direct Active Inference pre-turn cue skipped: {_ai_cue_err}")
            finally:
                self._active_turn_interlocutors = []
            if not recorded_by_lens:
                try:
                    buf = self.get_perception_buffer()
                    snap_payload = self.build_turn_perception_snapshot(
                        turn_kind="contemplate" if is_contemplate else "user",
                        transition_notice=sub_notice,
                        modality_records=turn_modality_records,
                    )
                    buf.record(snap_payload)
                except Exception as _pb_err:
                    logging.debug(f"PerceptionTraceBuffer fallback record warning: {_pb_err}")
            self._active_turn_perception_context = {}

            prompt += f"[{user_name} (User)]: {self.current_user_prompt}"
            self._in_flight_prompt = prompt
            self.save_session_state()
            logging.debug(
                f"Calling gemini_worker.send_prompt with prompt length {len(prompt)}...")
            self.gemini_worker.send_prompt(prompt, audio_path=audio_path)
            logging.debug("gemini_worker.send_prompt returned.")
        except Exception as e:
            self._in_flight_prompt = None
            logging.error(f"Error in _async_query_prep: {e}", exc_info=True)
            self.append_to_conversation("System Warning", f"Query preparation failed: {e}")
            self.finish_thinking()
            self.set_busy_state(False)

    def has_queued_pulse(self, purpose: str) -> bool:
        """Checks if a pulse with the specified purpose is currently waiting in the event queue."""
        return any(
            isinstance(e, dict) and e.get("type") == "pulse" and e.get("purpose") == purpose
            for e in list(self.event_queue)
        )

    @staticmethod
    def _format_duration_compact(seconds: float) -> str:
        total_min = max(0, int(round(seconds / 60.0)))
        if total_min >= 60:
            hrs = total_min // 60
            mins = total_min % 60
            return f"{hrs}h {mins:02d}m" if mins else f"{hrs}h"
        return f"{total_min}m"

    def _format_pulse_somatic_stamp(self) -> str:
        info = self.compute_sleep_pressure()
        pct = info["fatigue"] * 100.0
        wake_s = info["wake_hours"] * 3600.0
        wake_str = self._format_duration_compact(wake_s) if getattr(self, "session_started_at", None) else "0m"
        runway_str = "none"
        pe = getattr(self, "pulse_engine", None)
        if pe and hasattr(pe, "get_next_pending_pulse") and callable(pe.get_next_pending_pulse):
            try:
                now_dt = datetime.now()
                nxt = pe.get_next_pending_pulse(now=now_dt)
                if isinstance(nxt, tuple) and len(nxt) == 2 and isinstance(nxt[0], datetime):
                    delta_s = max(0.0, (nxt[0] - now_dt).total_seconds())
                    runway_str = self._format_duration_compact(delta_s)
            except Exception:
                pass
        return (
            f"[Somatic: {pct:.0f}% fatigue | {wake_str} awake | "
            f"{info['episodes']} episodes | next pulse {runway_str}]"
        )

    @with_agent_context
    def process_pulse(self, text="Autonomy Pulse", purpose=None):
        if self.is_paused:
            logging.debug(f"Pulse dropped: Agent {self.agent_id} is paused.")
            return

        if self.is_busy and not self._is_truly_busy():
            logging.warning(
                f"Agent {self.agent_id} detected in stale busy state during process_pulse (is_thinking={self.is_thinking}, is_busy={self.is_busy}). "
                "Worker, speech, and tools are idle. Recovering to idle state."
            )
            self.is_thinking = False
            self.set_busy_state(False)
            self.event_queue.clear()

        if self.is_busy:
            if purpose in ("WhatsApp message received", "Email received") and self.has_queued_pulse(purpose):
                logging.debug(f"{purpose} pulse already queued while busy; coalescing.")
                return
            self.event_queue.append({"type": "pulse", "text": text, "purpose": purpose})
            return

        if not self.gemini_worker or not getattr(self.gemini_worker, 'available', False):
            if self.settings_manager.get("core.first-run", True):
                logging.debug(
                    "System: Pulse aborted. Agent is still in first-run setup.")
            else:
                logging.error(
                    "System: Pulse aborted. The Gemini Worker failed to initialise (worker is None or unavailable).")
            return

        if not self.gemini_worker.running:
            self.build_system_prompt()
            tools = self.cerebrum.get_all_tool_declarations()
            self.gemini_worker.start_session(self.system_prompt, tools=tools)

        PREWRITTEN_PULSE_CATEGORIES = {
            "Terminal command completed",
            "Terminal command in progress",
            "Browser engine ready",
            "Browser engine download failed",
            "WhatsApp message received",
            "Email received",
            "Subagent task completed",
            "Subagent task error",
            "Memory consolidation cycle",
            "Scheduled routine",
            "Scheduled task",
            "Autonomous routine",
            "External pulse received",
            "Chatroom message received",
        }

        category = purpose
        if category not in PREWRITTEN_PULSE_CATEGORIES:
            cat_lower = str(category).lower() if category else ""
            if "chatroom" in cat_lower or "CHATROOM_WATCH" in text:
                category = "Chatroom message received"
            elif "memory consolidation" in cat_lower or "sleep cycle" in cat_lower or self._is_sleep_channel_header(text):
                category = "Memory consolidation cycle"
            elif "whatsapp" in cat_lower or "whatsapp" in text.lower():
                category = "WhatsApp message received"
            elif "email" in cat_lower or "[AGENT_PULSE] Event: New emails" in text:
                category = "Email received"
            elif "external" in cat_lower or "hook" in cat_lower:
                category = "External pulse received"
            elif "still running" in text or "in progress" in cat_lower:
                category = "Terminal command in progress"
            elif "[SYSTEM_NOTIFICATION] Background Task" in text or "terminal" in cat_lower or "background task" in cat_lower:
                category = "Terminal command completed"
            elif "[System Feedback: Subagent" in text or ("subagent" in cat_lower and "finish" in cat_lower):
                category = "Subagent task completed"
            elif "[System Warning: Subagent" in text or ("subagent" in cat_lower and ("error" in cat_lower or "fail" in cat_lower)):
                category = "Subagent task error"
            elif cat_lower == "scheduled task" or "task" in cat_lower:
                category = "Scheduled task"
            elif "[AGENT_PULSE]" in text or "routine" in cat_lower:
                category = "Scheduled routine"
            else:
                category = "Scheduled routine"

        self._is_sleep_cycle = (
            category == "Memory consolidation cycle"
            or self._is_sleep_channel_header(text)
        )
        if self._is_sleep_cycle:
            self._sleep_cycle_error = False
            if getattr(self, "_sleep_phase", None) is None:
                self._sleep_phase = "core_beats"
            self._sleep_beat3_writes = 0
            self.emit_somatic_state(sleeping=True)
        else:
            self._record_episode_start()
            if category in ("WhatsApp message received", "Email received", "Chatroom message received"):
                self.record_activity(source=category)
                self.record_relational_turn()
            else:
                self.record_solitary_pulse()
            self._write_somatic_state()
        if category == "Chatroom message received":
            room_match = re.search(r"chatroom_id\s*=\s*(\d+)", text or "")
            msg_ref = f"chatroom:{room_match.group(1)}" if room_match else None
            self._active_turn_provenance = {
                "origin": "peer_chatroom",
                "peer_uid": None,
                "message_ref": msg_ref,
            }
        else:
            self._active_turn_provenance = None

        if not self._is_sleep_cycle and category == "Scheduled routine":
            try:
                fatigue = self.get_fatigue() if hasattr(self, "get_fatigue") else 0.0
                anchor_suffix = self._select_routine_pulse_anchor(fatigue)
                if anchor_suffix:
                    text += anchor_suffix
            except Exception as e:
                logging.debug(f"Routine pulse anchor skipped: {e}")
        if "You are shutting down." not in text:
            self.append_to_conversation("System", f"[Autonomy Pulse: {category}]")
        self.is_thinking = True
        self.set_busy_state(True)
        self.current_user_prompt = text
        self._is_user_interaction = False
        self._speaker_invoked_in_cycle = False
        self._user_turn_nudged = False
        self._fake_tool_turn_nudged = False

        with self.budget_lock:
            self.current_task_weight = getattr(self, 'session_fatigue_tokens', 0)

        self.current_loop_count = 0
        self._last_notified_weight_threshold = 0
        self.last_executed_command = None
        self.duplicate_command_count = 0
        self.accumulated_thoughts = ""

        prompt_payload = text
        if not self._is_sleep_cycle:
            _, pulse_sub_notice, _ = self.check_substrate_transition(consume=True)
            if pulse_sub_notice:
                prompt_payload = f"{pulse_sub_notice}\n\n{prompt_payload}"
            try:
                buf = self.get_perception_buffer()
                buf.record(self.build_turn_perception_snapshot(
                    turn_kind="pulse",
                    transition_notice=pulse_sub_notice,
                ))
            except Exception:
                pass
        if getattr(self, "last_action_result", None):
            prompt_payload = f"[System Feedback from previous turn]: {self.last_action_result}\n\n{prompt_payload}"
            self.last_action_result = None

        if not self._is_sleep_cycle:
            is_low_token = False
            if hasattr(self, "settings_manager") and self.settings_manager:
                try:
                    is_low_token = bool(self.settings_manager.get("core.low-token-mode", False))
                except Exception:
                    is_low_token = False
            if category in (
                "Chatroom message received",
                "WhatsApp message received",
                "Email received",
                "External pulse received",
            ):
                try:
                    ch_tag = category.split()[0].upper()
                    cands = self.extract_turn_interlocutors(channel=ch_tag, text=text or "")
                    if cands:
                        self._active_turn_interlocutors = cands
                        cue = ""
                        organ_host = getattr(self, "organ_host", None)
                        if organ_host is not None and hasattr(organ_host, "get_organs"):
                            for org in organ_host.get_organs() or []:
                                if hasattr(org, "format_interlocutor_calibration_cue"):
                                    cue = org.format_interlocutor_calibration_cue(
                                        cands,
                                        low_token_mode=is_low_token,
                                    )
                                    break
                        if cue:
                            prompt_payload = f"{cue}\n\n{prompt_payload}"
                except Exception as _ai_pulse_err:
                    logging.debug(f"Pulse Active Inference calibration cue skipped: {_ai_pulse_err}")
                finally:
                    self._active_turn_interlocutors = []
            prospective_delta = self.consume_pending_prospective_refresh()
            if prospective_delta:
                prompt_payload = f"{prospective_delta}\n\n{prompt_payload}"
            if not is_low_token and ("[AGENT_PULSE]" in text or "[CHANNEL:" in text):
                try:
                    prompt_payload = f"{prompt_payload}\n{self._format_pulse_somatic_stamp()}"
                except Exception:
                    pass
            self._in_flight_prompt = prompt_payload
            self.save_session_state()

        try:
            self.gemini_worker.send_prompt(prompt_payload)
        except Exception as e:
            self._in_flight_prompt = None
            logging.error(f"Failed to dispatch prompt to worker in process_pulse: {e}", exc_info=True)
            self.append_to_conversation("System Warning", f"Pulse prompt dispatch failed: {e}")
            self.finish_thinking()
            self.set_busy_state(False)

    def append_to_conversation(self, sender, text, message_type: str = "") -> dict:
        self._collapse_active_thought_card()
        msg_type = str(message_type or "").strip()
        record = None
        if hasattr(self, 'chat_history_manager') and self.chat_history_manager:
            try:
                record = self.chat_history_manager.add_message(
                    sender=sender, content=text, message_type=msg_type
                )
            except Exception as e:
                logging.error(f"Failed to persist chat message: {e}", exc_info=True)
        if not isinstance(record, dict):
            record = {
                "id": None,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "sender": sender,
                "content": text,
                "message_type": msg_type,
            }
        self.recent_history.append((sender, text))
        max_history = 6 if self.settings_manager.get(
            "core.low-token-mode", False) else 10
        while len(self.recent_history) > max_history:
            self.recent_history.pop(0)
        self.on_message_appended.emit(sender, text)
        rec_sig = getattr(self, 'on_message_record_appended', None)
        if rec_sig is not None:
            rec_sig.emit(record)
        return record

    def on_audio_initialized(self):
        logging.info("System: Ready.")
        if not self.is_paused and self.gemini_worker and getattr(self.gemini_worker, 'available', False):
            if not getattr(self.gemini_worker, 'running', False):
                tools = self.cerebrum.get_all_tool_declarations()
                self.gemini_worker.start_session(self.system_prompt, tools=tools)

    def on_listening_start(self):
        if hasattr(self, 'on_listening_state_changed'):
            self.on_listening_state_changed.emit(True)
        if not getattr(self, 'is_busy', False):
            self.is_thinking = True
            self.set_busy_state(True)

    def on_listening_stop(self):
        if hasattr(self, 'on_listening_state_changed'):
            self.on_listening_state_changed.emit(False)

    def on_audio_prompt_ready(self, text, audio_path):
        if getattr(self, '_audio_interjection_in_progress', False):
            self._audio_interjection_in_progress = False
            if text:
                self.record_activity(source="voice")
                self.process_text_input(text, audio_path=audio_path)
            else:
                logging.info("Audio interjection canceled or empty.")
            return

        if text:
            self.record_activity(source="voice")
            self.process_input(text, audio_path=audio_path)
        else:
            self.finish_thinking()

    def on_audio_error(self, error):
        logging.error(f"Audio Error: {error}")
        self.append_to_conversation("System Warning", f"Audio Error: {error}")
        self._audio_interjection_in_progress = False
        if hasattr(self, 'on_listening_state_changed'):
            self.on_listening_state_changed.emit(False)
        if not getattr(self, 'is_busy', False):
            self.finish_thinking()
            self.set_busy_state(False)

    @staticmethod
    def _extract_priming_trace_scores(
        mp_trace: Any,
        *,
        priming_hint: str = "",
        fired: bool = True,
    ) -> Tuple[float, float]:
        """Extracts `(max_similarity, max_potential)` from a priming trace dict.

        Supports `prime_for_input_with_trace()` (`fired_drawers` / `near_misses` with
        `dense_sim` & `potential`), legacy `surfaced` / `sim` / `similarity` keys,
        and a defensive regex fallback over `priming_hint` on fired turns.
        """
        max_sim = 0.0
        max_pot = 0.0

        def _coerce_pos(val: Any) -> float:
            if val is None or isinstance(val, bool):
                return 0.0
            try:
                fval = float(val)
                return fval if math.isfinite(fval) and fval > 0.0 else 0.0
            except (TypeError, ValueError):
                return 0.0

        if isinstance(mp_trace, dict):
            if fired:
                items = mp_trace.get("fired_drawers") or mp_trace.get("surfaced") or []
            else:
                items = mp_trace.get("near_misses") or []
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    sim_val = 0.0
                    for key in ("dense_sim", "sim", "similarity"):
                        sim_val = max(sim_val, _coerce_pos(item.get(key)))
                    max_sim = max(max_sim, sim_val)
                    max_pot = max(max_pot, _coerce_pos(item.get("potential")))

        if fired and isinstance(priming_hint, str) and priming_hint:
            if max_sim <= 0.0:
                for match in re.findall(r"\bsim=([0-9]+(?:\.[0-9]+)?)", priming_hint):
                    max_sim = max(max_sim, _coerce_pos(match))
            if max_pot <= 0.0:
                for match in re.findall(r"\bV=([0-9]+(?:\.[0-9]+)?)", priming_hint):
                    max_pot = max(max_pot, _coerce_pos(match))

        return max_sim, max_pot

    def _check_priming_usage(
        self,
        *,
        text: Optional[str] = None,
        function_name: Optional[str] = None,
        args: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Attributes priming usage (`used=1`) at most once when a primed drawer is fetched or cited."""
        state = getattr(self, "_active_turn_priming", None)
        if not isinstance(state, dict) or state.get("marked_used"):
            return False
        event_id = state.get("event_id")
        drawer_ids = state.get("drawer_ids")
        if (
            isinstance(event_id, bool)
            or not isinstance(event_id, int)
            or event_id <= 0
            or not drawer_ids
        ):
            return False

        matched = False
        if function_name == "MemPalace_get_memory" and isinstance(args, dict):
            did = args.get("drawer_id")
            if isinstance(did, str) and did.strip() in drawer_ids:
                matched = True

        if not matched and args:
            try:
                args_blob = json.dumps(args, default=str) if isinstance(args, dict) else str(args)
            except Exception:
                args_blob = str(args)
            if any(did in args_blob for did in drawer_ids):
                matched = True

        if not matched and isinstance(text, str) and text:
            if any(did in text for did in drawer_ids):
                matched = True

        if not matched:
            return False

        state["marked_used"] = True
        ts = getattr(self, "telemetry_store", None)
        if ts is not None and hasattr(ts, "mark_priming_used"):
            try:
                return bool(ts.mark_priming_used(event_id))
            except Exception as exc:
                logging.debug(f"Priming usage attribution failed softly: {exc}")
                return False
        return True

    def _worker_last_turn_was_refused(self) -> bool:
        """Returns True if the active worker's last turn ended in a provider refusal/content_filter/error."""
        worker = getattr(self, "cognitive_worker", None) or getattr(self, "gemini_worker", None)
        if worker is None:
            return False
        if getattr(worker, "last_turn_refused", False) is True:
            return True
        fr = getattr(worker, "last_finish_reason", None)
        if isinstance(fr, str) and fr.strip().lower() in ("content_filter", "error"):
            return True
        nfr = getattr(worker, "last_native_finish_reason", None)
        if isinstance(nfr, str) and nfr.strip().lower() in ("refusal", "content_filter"):
            return True
        ref = getattr(worker, "last_refusal_text", None)
        if isinstance(ref, str) and ref.strip():
            return True
        return False

    @with_agent_context
    def handle_gemini_thought(self, text: str, function_calls: list):
        self._in_flight_prompt = None
        logging.debug(
            f"handle_gemini_thought called with text length: {len(text)}, function_calls count: {len(function_calls) if function_calls else 0}")

        clean_text = text.strip() if text else ""
        if clean_text:
            self._check_priming_usage(text=clean_text)
        if function_calls:
            for call in function_calls:
                try:
                    self._check_priming_usage(
                        function_name=getattr(call, "name", None),
                        args=getattr(call, "args", None) or {},
                    )
                except Exception:
                    pass
        if clean_text:
            logging.debug(
                "handle_gemini_thought logging agent thought to info")
            provider = self.settings_manager.get("core.api-provider", "gemini")
            if provider == "claude":
                worker_type = "claudeworker"
            elif provider in ["chatgpt", "openai"]:
                worker_type = "chatgptworker"
            elif provider == "deepseek":
                worker_type = "deepseekworker"
            elif provider == "openrouter":
                worker_type = "openrouterworker"
            else:
                worker_type = "geminiworker"
            logging.getLogger(f"{worker_type}.Thoughts").info(clean_text)
            self.accumulated_thoughts += clean_text + "\n"
            self._append_to_thought_card(clean_text)

        # Check for pending interjections arrived during thought generation
        interjections = []
        with self._get_interjection_lock():
            q = self._get_pending_interjections()
            if q:
                interjections = list(q)
                q.clear()

        if interjections:
            combined_interjection = "\n\n".join(self._format_interjection_payload(t) for t, _ in interjections)
            audio_paths = [a for _, a in interjections if a]
            first_audio = audio_paths[0] if audio_paths else None

            if not function_calls:
                logging.info(f"Injecting user interjection at turn boundary: '{combined_interjection[:80]}...'")
                self.gemini_worker.send_prompt(combined_interjection, audio_path=first_audio)
                return
            else:
                logging.info(f"Holding {len(function_calls)} unexecuted tool calls for user interjection.")
                paused_responses = []
                for call in function_calls:
                    fn_name = call.name
                    paused_msg = (
                        f"[Tool execution paused for User Interjection]: Tool '{fn_name}' was not executed yet. "
                        "A user interjection arrived. Review the user's interjection below before taking any actions. "
                        "If this tool call remains valid and appropriate, re-invoke it immediately with any updated parameters."
                    )
                    paused_responses.append((fn_name, {"result": paused_msg}))

                # Attach interjection text and optional media to last paused response
                last_name, last_resp = paused_responses[-1]
                last_resp["result"] = f"{last_resp['result']}\n\n{combined_interjection}"
                if first_audio:
                    last_resp["media"] = [first_audio]
                paused_responses[-1] = (last_name, last_resp)

                self.on_tool_execution_finished(paused_responses, [f"{c.name}()" for c in function_calls])
                return

        if not function_calls:
            if self._worker_last_turn_was_refused():
                logging.info(
                    f"Agent {self.agent_id} last turn ended in provider refusal/content_filter. Skipping auto-nudge."
                )
                self.finish_thinking()
                return

            from core.session_cache import has_fake_tool_invocation_text

            if (
                has_fake_tool_invocation_text(clean_text)
                and not getattr(self, '_fake_tool_turn_nudged', False)
                and not getattr(self, 'is_paused', False)
                and not getattr(self, '_shutdown_flag', False)
                and self.gemini_worker
                and getattr(self.gemini_worker, 'running', False)
            ):
                self._fake_tool_turn_nudged = True
                needs_speaker = (
                    getattr(self, '_is_user_interaction', False)
                    and not getattr(self, '_speaker_invoked_in_cycle', False)
                )
                if needs_speaker:
                    self._user_turn_nudged = True
                speaker_clause = (
                    " (including Speaker_speak_aloud or Speaker_output_text to respond to the user)"
                    if needs_speaker else ""
                )
                nudge_text = (
                    "[System Error: ZERO native tool calls were received by the API because you wrote "
                    "'[Tool invocation: ...]' or tool names as literal plain text inside your monologue instead of "
                    "using the provider's native structured function-calling API. Plain-text tool strings are never executed. "
                    f"Re-invoke your intended tool(s){speaker_clause} now as native structured tool calls.]"
                )
                logging.warning(
                    f"Agent {self.agent_id} emitted plain-text tool imitation with 0 native function calls. Triggering corrective auto-nudge."
                )
                self.gemini_worker.send_prompt(nudge_text)
                return

            if (
                getattr(self, '_is_user_interaction', False)
                and not getattr(self, '_speaker_invoked_in_cycle', False)
                and not getattr(self, '_user_turn_nudged', False)
                and not getattr(self, 'is_paused', False)
                and not getattr(self, '_shutdown_flag', False)
                and self.gemini_worker
                and getattr(self.gemini_worker, 'running', False)
            ):
                self._user_turn_nudged = True
                nudge_text = "[System Notice: You have not responded to the user. Please invoke Speaker_speak_aloud or Speaker_output_text to respond now.]"
                logging.info(
                    f"Agent {self.agent_id} completed turn without speaking to user. Triggering auto-nudge.")
                self.gemini_worker.send_prompt(nudge_text)
                return

            logging.debug(
                "handle_gemini_thought found no function calls, calling finish_thinking")
            self.finish_thinking()
            return

        self._fake_tool_turn_nudged = False
        logging.debug(
            "handle_gemini_thought starting _async_tool_execution thread")
        threading.Thread(target=self._async_tool_execution, args=(
            function_calls, self.current_task_weight), daemon=True).start()

    _DESKTOP_MUTATING_SCREENSHOT_COMMANDS = frozenset(
        {
            "Desktop_click",
            "Desktop_drag",
            "Desktop_drag_path",
            "Desktop_scroll",
            "Desktop_type",
            "Desktop_key",
            "Desktop_act",
        }
    )
    _DESKTOP_FOLLOWUP_SCREENSHOT_COMMANDS = frozenset(
        {
            "Desktop_look",
            "Desktop_zoom",
            "Desktop_act",
            "Desktop_click",
            "Desktop_drag",
            "Desktop_drag_path",
            "Desktop_scroll",
            "Desktop_type",
            "Desktop_key",
        }
    )

    @staticmethod
    def _resolve_desktop_call_target(function_name: str, args: Any) -> str:
        if function_name == "Tools_invoke" and isinstance(args, Mapping):
            return str(args.get("tool_name", "") or "").strip()
        return str(function_name or "").strip()

    @classmethod
    def _maybe_suppress_desktop_screenshot(
        cls,
        function_calls,
        call_idx: int,
        function_name: str,
        args: Any,
    ) -> Any:
        """Auto-suppress intermediate Desktop_* screenshots when another screenshot-producing Desktop call follows."""
        if not isinstance(args, Mapping):
            return args
        target = cls._resolve_desktop_call_target(function_name, args)
        if target not in cls._DESKTOP_MUTATING_SCREENSHOT_COMMANDS:
            return args

        has_followup_desktop = False
        for next_call in function_calls[call_idx + 1 :]:
            if getattr(next_call, "parse_error", None):
                continue
            next_name = getattr(next_call, "name", "")
            next_args = getattr(next_call, "args", None) or {}
            next_target = cls._resolve_desktop_call_target(next_name, next_args)
            if next_target in cls._DESKTOP_FOLLOWUP_SCREENSHOT_COMMANDS:
                has_followup_desktop = True
                break

        if not has_followup_desktop:
            return args

        if function_name == "Tools_invoke":
            raw_inner = args.get("arguments")
            if raw_inner is None:
                inner_dict: Dict[str, Any] = {}
            elif isinstance(raw_inner, Mapping):
                inner_dict = dict(raw_inner)
            elif isinstance(raw_inner, str):
                stripped = raw_inner.strip()
                if not stripped:
                    inner_dict = {}
                else:
                    try:
                        parsed = json.loads(stripped)
                    except Exception:
                        return args
                    if not isinstance(parsed, dict):
                        return args
                    inner_dict = dict(parsed)
            else:
                return args

            if inner_dict.get("screenshot") is True:
                return args
            inner_dict["screenshot"] = False
            updated = dict(args)
            updated["arguments"] = inner_dict
            logging.debug(
                "Auto-suppressing intermediate screenshot for %s (via Tools_invoke) — later Desktop call follows in same turn.",
                target,
            )
            return updated

        if args.get("screenshot") is True:
            return args
        updated = dict(args)
        updated["screenshot"] = False
        logging.debug(
            "Auto-suppressing intermediate screenshot for %s — later Desktop call follows in same turn.",
            target,
        )
        return updated

    def _async_tool_execution(self, function_calls, current_weight):
        self._is_executing_tools = True
        try:
            from core.logger_config import agent_id_var
            agent_id_var.set(self.agent_id)
            function_responses = []
            executed_tools = []

            for call_idx, call in enumerate(function_calls):
                # Check for interjection arrived during previous tool execution
                interjections = []
                with self._get_interjection_lock():
                    q = self._get_pending_interjections()
                    if q:
                        interjections = list(q)
                        q.clear()

                if interjections:
                    logging.info(f"User interjection arrived during multi-tool execution. Pausing remaining {len(function_calls) - call_idx} tool(s).")
                    combined_interjection = "\n\n".join(self._format_interjection_payload(t) for t, _ in interjections)
                    audio_paths = [a for _, a in interjections if a]
                    first_audio = audio_paths[0] if audio_paths else None

                    # Pause remaining unexecuted tools
                    for remaining_call in function_calls[call_idx:]:
                        rem_name = remaining_call.name
                        paused_msg = (
                            f"[Tool execution paused for User Interjection]: Tool '{rem_name}' was not executed yet. "
                            "A user interjection arrived. Review the user's interjection below before taking any actions. "
                            "If this tool call remains valid and appropriate, re-invoke it immediately with any updated parameters."
                        )
                        function_responses.append((rem_name, {"result": paused_msg}))
                        executed_tools.append(f"{rem_name}()")

                    last_name, last_resp = function_responses[-1]
                    last_resp["result"] = f"{last_resp['result']}\n\n{combined_interjection}"
                    if first_audio:
                        last_resp["media"] = [first_audio]
                    function_responses[-1] = (last_name, last_resp)
                    break

                function_name = call.name
                tool_name = function_name.split(
                    "_")[0] if "_" in function_name else function_name
                command_name = function_name.split(
                    "_", 1)[1] if "_" in function_name else ""
                args = call.args or {}
                self._check_priming_usage(function_name=function_name, args=args)

                if len(args) == 1 and "text" in args:
                    args_str = str(args["text"])
                elif args:
                    args_str = ", ".join(f"{k}='{v}'" for k, v in args.items())
                else:
                    args_str = "()"

                fatigue_pct = self.get_fatigue() * 100.0
                if args_str == "()":
                    log_msg = f"[Fatigue: {fatigue_pct:.1f}%] {function_name}()"
                    raw_call_text = f"{function_name}()"
                else:
                    log_msg = f"[Fatigue: {fatigue_pct:.1f}%] {function_name}: {args_str}"
                    raw_call_text = f"{function_name}: {args_str}"

                logging.getLogger(f"tool.{tool_name}").info(log_msg)

                # Determine icon, color, and async status from tool object
                tool_obj = self.cerebrum.tools.get(tool_name)
                if not tool_obj:
                    from core.cerebrum import Tool
                    tool_cls = Tool.get_tool_class(tool_name, agent_id=getattr(self, "agent_id", None))
                    icon = getattr(tool_cls, "icon", "🔧") if tool_cls else "🔧"
                    color = getattr(tool_cls, "color", "#888888") if tool_cls else "#888888"
                    is_async = False
                else:
                    icon = getattr(tool_obj, "icon", "🔧")
                    color = getattr(tool_obj, "color", "#888888")
                    is_async = tool_obj.is_command_async(command_name, args)

                # Unwrap Tools_invoke target for accurate async pip & Beat 3 write tracking
                invoked_target_fn = ""
                if function_name == "Tools_invoke":
                    invoked_target_fn = str((args or {}).get("tool_name", "") or "").strip()
                    if "_" in invoked_target_fn:
                        t_skill, t_cmd = invoked_target_fn.split("_", 1)
                        t_obj = (
                            self.cerebrum._find_tool(t_skill)
                            if hasattr(self.cerebrum, "_find_tool")
                            else self.cerebrum.tools.get(t_skill)
                        )
                        if t_obj is not None and hasattr(t_obj, "is_command_async"):
                            inner_args = (args or {}).get("arguments")
                            is_async = bool(
                                t_obj.is_command_async(
                                    t_cmd, inner_args if isinstance(inner_args, dict) else {}
                                )
                            )

                import uuid
                call_id = str(uuid.uuid4())[:8]

                self.on_tool_started.emit(call_id, tool_name, icon, color, raw_call_text, is_async)

                if getattr(self, '_is_sleep_cycle', False):
                    is_allowed = None
                    if function_name == "Tools_discover":
                        is_allowed = True
                    elif function_name == "Tools_invoke":
                        # Outer Tools_invoke passes into Cerebrum dispatch ONLY so Cerebrum enforces
                        # `is_tool_call_sleep_exempt(target)` on the inner `tool_name`.
                        if hasattr(self.cerebrum, "_execute_tools_invoke"):
                            is_allowed = True
                        else:
                            checker = getattr(self.cerebrum, "is_tool_call_sleep_exempt", None)
                            is_allowed = bool(checker(invoked_target_fn)) if (callable(checker) and invoked_target_fn) else False
                    else:
                        checker = getattr(self.cerebrum, "is_tool_call_sleep_exempt", None)
                        if callable(checker):
                            res = checker(function_name)
                            if isinstance(res, bool):
                                is_allowed = res
                    if is_allowed is None:
                        from core.cerebrum import Tool
                        t_cls = Tool.get_tool_class(tool_name, agent_id=getattr(self, "agent_id", None))
                        if tool_obj is not None and isinstance(getattr(tool_obj, "sleep_exempt", None), bool):
                            is_allowed = bool(
                                tool_obj.sleep_exempt
                                or command_name in getattr(tool_obj, "sleep_exempt_commands", ())
                            )
                        elif t_cls is not None:
                            is_allowed = bool(
                                getattr(t_cls, "sleep_exempt", False)
                                or command_name in getattr(t_cls, "sleep_exempt_commands", ())
                            )
                        else:
                            is_allowed = False
                    if not is_allowed:
                        logging.warning(f"System: Disallowed tool '{function_name}' invoked during Sleep Cycle. Intercepting.")
                        msg = (
                            f"Action rejected: Tool '{function_name}' is disabled during Sleep Cycle (Memory Consolidation). "
                            "Sleep cycles are strictly dedicated to internal reflection and memory consolidation. "
                            "Use only sleep-exempt memory, trajectory, pulse, or deliberation tools, then conclude."
                        )
                        function_responses.append((function_name, {"result": msg}))
                        executed_tool_sig = f"{function_name}({json.dumps(args, sort_keys=True)})"
                        executed_tools.append(executed_tool_sig)
                        if is_async:
                            self.on_tool_finished.emit(call_id)
                        continue

                executed_tool_sig = f"{function_name}({json.dumps(args, sort_keys=True)})"
                executed_tools.append(executed_tool_sig)
                is_speaker_output = function_name in ("Speaker_speak_aloud", "Speaker_output_text")
                if not is_speaker_output:
                    thought_call_text = f"{icon} {raw_call_text}" if icon else raw_call_text
                    self._append_to_thought_card(thought_call_text)
                parse_error = getattr(call, "parse_error", None)
                if parse_error:
                    logging.warning(f"System: Rejecting tool '{function_name}' due to malformed arguments: {parse_error}")
                    function_responses.append((function_name, {"result": str(parse_error)}))
                    if is_async:
                        self.on_tool_finished.emit(call_id)
                    continue
                try:
                    exec_args = self._maybe_suppress_desktop_screenshot(
                        function_calls, call_idx, function_name, args
                    )
                    skill_result = self.cerebrum.execute_tool_call(function_name, exec_args, call_id=call_id)
                    if is_speaker_output and isinstance(skill_result, str):
                        dispatched = self._dispatch_speaker_payload(function_name, skill_result)
                        if dispatched is not None:
                            function_responses.append((function_name, {"result": dispatched}))
                        else:
                            function_responses.append((function_name, {"result": str(skill_result)}))
                    elif isinstance(skill_result, dict):
                        function_responses.append((function_name, skill_result))
                    else:
                        function_responses.append(
                            (function_name, {"result": str(skill_result)}))

                    # Track Beat 3 synthesis writes (for synthesized N vs null-pass wake trace)
                    eff_fn = invoked_target_fn if function_name == "Tools_invoke" and invoked_target_fn else function_name
                    eff_args = (args or {}).get("arguments") if function_name == "Tools_invoke" else args
                    if not isinstance(eff_args, dict):
                        eff_args = {}
                    if (
                        getattr(self, "_is_sleep_cycle", False)
                        and getattr(self, "_sleep_phase", None) == "beat3"
                        and (
                            eff_fn in (
                                "MemPalace_add_memory",
                                "MemPalace_add_short_term",
                                "MemPalace_link_dialectic",
                                "MemPalace_update_mirror",
                            )
                            or (
                                eff_fn == "Inquiry_manage"
                                and str(eff_args.get("action", "")).strip().lower() not in ("list", "inspect", "")
                            )
                        )
                    ):
                        res_ok = True
                        if isinstance(skill_result, dict) and skill_result.get("success") is False:
                            res_ok = False
                        elif isinstance(skill_result, str) and skill_result.strip().startswith("Error"):
                            res_ok = False
                        if res_ok:
                            self._sleep_beat3_writes = int(getattr(self, "_sleep_beat3_writes", 0) or 0) + 1

                    if (
                        not getattr(self, "_is_sleep_cycle", False)
                        and function_name in (
                            "WhatsApp_send",
                            "WhatsApp_send_voice",
                            "WhatsApp_send_location",
                            "WhatsApp_send_contact",
                            "WhatsApp_vote_poll",
                            "WhatsApp_react",
                            "Email_send_email",
                            "Chatroom_send",
                            "Chatroom_send_dm",
                        )
                    ):
                        self.record_activity(source=tool_name.lower())

                    # If async tool returned an immediate error, dismiss the pip
                    if is_async:
                        result_str = str(skill_result)
                        if result_str.startswith("Error:"):
                            self.on_tool_finished.emit(call_id)
                except Exception as e:
                    function_responses.append((function_name, {"error": str(e)}))
                    if is_async:
                        self.on_tool_finished.emit(call_id)

            self.on_tool_execution_finished(function_responses, executed_tools)
        except Exception as e:
            logging.error(f"Error in _async_tool_execution: {e}", exc_info=True)
            self.append_to_conversation("System Warning", f"Tool execution failed: {e}")
            self.finish_thinking()
            self.set_busy_state(False)
        finally:
            self._is_executing_tools = False

    def on_tool_execution_finished(self, function_responses, executed_tools):
        if len(executed_tools) == 0:
            return

        for i, (name, resp) in enumerate(function_responses):
            if name.startswith("Speaker_"):
                self._speaker_invoked_in_cycle = True
                dispatched = self._dispatch_speaker_payload(name, resp.get("result", ""))
                if dispatched is not None:
                    resp["result"] = dispatched
                    function_responses[i] = (name, resp)

        fatigue = self.get_fatigue()
        percent = fatigue * 100.0

        if hasattr(self, 'budget_lock'):
            with self.budget_lock:
                self.current_loop_count = getattr(self, 'current_loop_count', 0) + 1
                self.current_task_weight = getattr(self, 'session_fatigue_tokens', 0)
                if hasattr(self, '_write_somatic_state'):
                    self._write_somatic_state()

        current_batch = ", ".join(executed_tools)
        if current_batch == getattr(self, 'last_executed_command', None):
            self.duplicate_command_count = getattr(self, 'duplicate_command_count', 0) + 1
            if self.duplicate_command_count >= 3:
                logging.warning(
                    "System: Duplicate Action Detected. Breaking loop.")
                self.handle_gemini_speech(
                    "I'm sorry, I seem to be stuck in a loop trying to figure this out. I'll stop here.")
                self.finish_thinking()
                return
        else:
            self.duplicate_command_count = 0

        is_sleep = getattr(self, '_is_sleep_cycle', False)

        # 100% Hard Circuit Breaker: emergency halt & immediate sleep cycle
        if fatigue >= 1.0 and not is_sleep:
            logging.warning("System: 100% fatigue limit reached. Breaking active loop for emergency sleep cycle.")
            self._hard_fatigue_limit_hit = True
            self.append_to_conversation(
                "System",
                "[SYSTEM NOTICE: Fatigue limit reached (100%). Active cognition halted immediately for autonomous Memory Consolidation (Sleep Cycle).]"
            )
            if hasattr(self, "trigger_sleep_cycle") and callable(self.trigger_sleep_cycle):
                self.trigger_sleep_cycle(reason="100% context fatigue reached", trigger_source="hard_limit")
            self.finish_thinking()
            return

        # Check if agent explicitly initiated an immediate sleep cycle via System_sleep
        has_immediate_sleep = any(
            name in ("System_sleep", "System_sleep_cycle")
            and isinstance(resp, dict)
            and "Sleep cycle initiated" in str(resp.get("result", ""))
            for name, resp in function_responses
        )
        if has_immediate_sleep and not is_sleep:
            logging.info("System: Agent explicitly invoked sleep cycle. Breaking active turn to begin Memory Consolidation.")
            self.append_to_conversation(
                "System",
                "[SYSTEM NOTICE: Memory consolidation (Sleep Cycle) explicitly initiated by agent.]"
            )
            self.finish_thinking()
            return

        self.last_executed_command = current_batch
        budget_alert = ""
        limit = self.settings_manager.get("core.somatic.token-usage-limit")
        if limit is None:
            limit = self.settings_manager.get("core.somatic.session-token-cap", 400000.0)
        limit = float(limit)
        is_low_token = self.settings_manager.get("core.low-token-mode", False)
        max_tokens = (limit / 2.0) if is_low_token else limit

        if not is_sleep:
            tokens = getattr(self, 'session_fatigue_tokens', 0)
            last_alerted = getattr(self, '_last_notified_fatigue_threshold', 0)
            if percent >= 90 and last_alerted < 90:
                self._last_notified_fatigue_threshold = 90
                budget_alert = (
                    f"\n[Somatic notice: {percent:.0f}% token capacity reached ({tokens:,}/{int(max_tokens):,} tokens); "
                    "wrap up active tool chain or arm System_sleep.]"
                )

        # Check if user interjections arrived while tools were executing
        interjections = []
        with self._get_interjection_lock():
            q = self._get_pending_interjections()
            if q:
                interjections = list(q)
                q.clear()

        if interjections and function_responses:
            logging.info(f"Attaching {len(interjections)} pending user interjection(s) to tool responses.")
            combined_interjection = "\n\n".join(self._format_interjection_payload(t) for t, _ in interjections)
            audio_paths = [a for _, a in interjections if a]
            first_audio = audio_paths[0] if audio_paths else None
            last_name, last_resp = function_responses[-1]
            last_resp["result"] = f"{last_resp.get('result', '')}\n\n{combined_interjection}"
            if first_audio:
                existing_media = last_resp.get("media", [])
                if isinstance(existing_media, list):
                    last_resp["media"] = existing_media + [first_audio]
                else:
                    last_resp["media"] = [first_audio]
            function_responses[-1] = (last_name, last_resp)

        if function_responses:
            if budget_alert:
                last_name, last_resp = function_responses[-1]
                last_resp["result"] = f"{last_resp['result']}{budget_alert}"
                function_responses[-1] = (last_name, last_resp)
            self.gemini_worker.send_function_responses(function_responses)
            self.save_session_state()

        # Flush turn co-activation in morphological memory layer (§9.3)
        if hasattr(self, 'mempalace_manager') and self.mempalace_manager:
            try:
                is_sleep = getattr(self, '_is_sleep_cycle', False)
                self.mempalace_manager.flush_turn_coactivation(is_sleep_cycle=is_sleep)
            except Exception as e:
                logging.warning(f"Error flushing turn coactivation in orchestrator: {e}")

    @property
    def cognitive_worker(self):
        """Canonical provider-agnostic Pillar 1 cognitive worker reference."""
        return getattr(self, "_cognitive_worker", None)

    @cognitive_worker.setter
    def cognitive_worker(self, val):
        self._cognitive_worker = val

    @property
    def gemini_worker(self):
        """Backward-compatible property alias for `self.cognitive_worker`."""
        return getattr(self, "_cognitive_worker", None)

    @gemini_worker.setter
    def gemini_worker(self, val):
        self._cognitive_worker = val

    @property
    def worker(self):
        """Provider-agnostic cognitive worker alias."""
        return self.cognitive_worker

    @worker.setter
    def worker(self, val):
        self.cognitive_worker = val

    def handle_thought(self, text: str, function_calls=None):
        return self.handle_gemini_thought(text, function_calls)

    def handle_speech(self, text: str):
        return self.handle_gemini_speech(text)

    def handle_error(self, text: str):
        return self.handle_gemini_error(text)

    @with_agent_context
    def handle_gemini_speech(self, text: str):
        clean_text = text.strip()
        record = self.append_to_conversation("Agent", clean_text, message_type="speech")
        if clean_text:
            msg_id = record.get("id") if isinstance(record, dict) else None
            self.speak(clean_text, message_id=msg_id)

    @with_agent_context
    def handle_gemini_error(self, text):
        logging.warning(f"Gemini API Event: {text}")
        if getattr(self, '_is_sleep_cycle', False):
            self._sleep_cycle_error = True
            logging.warning("System: Memory consolidation sleep cycle encountered an API error. Preserving active session context for retry.")
        self.append_to_conversation("System Warning", text)
        self.finish_thinking()
        if not self._is_truly_busy():
            self.set_busy_state(False)

    def speak(
        self,
        text,
        message_id=None,
        card_key: Optional[str] = None,
        bypass_mute: bool = False,
        is_replay: bool = False,
    ):
        resolved_key = card_key or build_speech_cache_key(message_id=message_id, text=text)
        with self._get_speech_lock():
            if self.speech_queue is None:
                self.speech_queue = []
            self.speech_queue.append(
                {
                    "text": text,
                    "message_id": message_id,
                    "card_key": resolved_key,
                    "bypass_mute": bool(bypass_mute),
                    "is_replay": bool(is_replay),
                }
            )
        self.process_speech_queue()

    @with_agent_context
    def replay_transcript(
        self,
        text: str,
        message_id=None,
        card_key: Optional[str] = None,
    ) -> bool:
        clean_text = str(text or "").strip()
        if not clean_text:
            return False
        if SpeechPlaybackController.instance().is_any_speech_active():
            return False
        resolved_key = card_key or build_speech_cache_key(message_id=message_id, text=clean_text)
        self.speak(
            clean_text,
            message_id=message_id,
            card_key=resolved_key,
            bypass_mute=True,
            is_replay=True,
        )
        return True

    def stop_speech(self, update_busy_state: bool = True, notify_controller: bool = True):
        with self._get_speech_lock():
            if getattr(self, 'speech_queue', None) is not None:
                self.speech_queue.clear()
            worker = getattr(self, 'tts_worker', None)
            self.tts_worker = None
            self._active_speech_card_key = None
            self._active_speech_is_replay = False

        if worker is not None:
            try:
                worker.stop()
            except Exception:
                pass

        if notify_controller:
            SpeechPlaybackController.instance().mark_idle(worker=worker)

        if update_busy_state and hasattr(self, 'set_busy_state'):
            if getattr(self, 'is_paused', False):
                self.set_busy_state(False, speaking=False)
            elif getattr(self, 'is_thinking', False) or getattr(self, '_is_executing_tools', False):
                self.set_busy_state(True, speaking=False)
            elif hasattr(self, 'check_cycle_completion'):
                self.check_cycle_completion()
            else:
                self.set_busy_state(False, speaking=False)

    def process_speech_queue(self, finished_worker=None):
        worker_to_start = None
        cached_file = None
        card_key = None
        queued_count = 0
        no_more_items = False

        with self._get_speech_lock():
            if self.tts_worker and self.tts_worker.is_alive():
                return

            if getattr(self, 'speech_queue', None) is None:
                self.speech_queue = []

            selected_item = None
            is_muted = bool(self.settings_manager.get("core.mute", False)) if getattr(self, 'settings_manager', None) else False
            while self.speech_queue:
                raw_item = self.speech_queue.pop(0)
                if isinstance(raw_item, dict):
                    item_text = str(raw_item.get("text") or "")
                    item_msg_id = raw_item.get("message_id")
                    item_card_key = raw_item.get("card_key") or build_speech_cache_key(item_msg_id, item_text)
                    bypass_mute = bool(raw_item.get("bypass_mute", False))
                    is_replay = bool(raw_item.get("is_replay", False))
                else:
                    item_text = str(raw_item or "")
                    item_msg_id = None
                    item_card_key = build_speech_cache_key(None, item_text)
                    bypass_mute = False
                    is_replay = False

                if not item_text.strip():
                    continue
                if is_muted and not bypass_mute:
                    continue

                selected_item = (item_text, item_msg_id, item_card_key, is_replay)
                break

            if selected_item is None:
                self._active_speech_card_key = None
                self._active_speech_is_replay = False
                no_more_items = True
            else:
                next_text, msg_id, card_key, is_replay = selected_item
                cache_key = build_speech_cache_key(message_id=msg_id, text=next_text)
                cache_path = get_speech_cache_path(self.agent_id, cache_key)
                cached_file = get_valid_cached_speech_path(self.agent_id, cache_key) if is_replay else None

                worker_to_start = TTSWorker(
                    next_text,
                    agent_id=self.agent_id,
                    cache_path=cache_path,
                    use_cached_file=cached_file,
                    card_key=card_key,
                )
                self.tts_worker = worker_to_start
                self._active_speech_card_key = card_key
                self._active_speech_is_replay = bool(is_replay)
                queued_count = len(self.speech_queue)

                worker_to_start.started_playback.connect(
                    lambda w=worker_to_start, ck=card_key: self._on_started_playback(w, ck)
                )
                worker_to_start.amplitude_emitted.connect(self.on_amplitude_emitted.emit)
                if hasattr(worker_to_start, "waveform_emitted") and hasattr(self, "on_waveform_emitted"):
                    worker_to_start.waveform_emitted.connect(self.on_waveform_emitted.emit)
                worker_to_start.status_emitted.connect(
                    lambda msg: self.append_to_conversation("System", msg)
                )
                worker_to_start.error_occurred.connect(
                    lambda msg, w=worker_to_start: self._on_tts_error(msg, w)
                )
                worker_to_start.on_finished.connect(
                    lambda w=worker_to_start: self.on_tts_finished(w)
                )

        if no_more_items:
            SpeechPlaybackController.instance().mark_idle(worker=finished_worker)
            self.check_cycle_completion()
            return

        controller = SpeechPlaybackController.instance()
        if cached_file:
            controller.mark_playing(
                self.agent_id,
                card_key,
                worker=worker_to_start,
                queued_count=queued_count,
            )
        else:
            controller.mark_generating(
                self.agent_id,
                card_key,
                worker=worker_to_start,
                queued_count=queued_count,
            )
        worker_to_start.start()

    def _on_tts_error(self, message: str, worker=None):
        if worker is not None and (getattr(worker, "_is_stopped", False) or getattr(self, "tts_worker", None) is not worker):
            return
        self.append_to_conversation("System", message)
        self.on_tts_finished(worker=worker)

    def on_tts_finished(self, worker=None):
        with self._get_speech_lock():
            if worker is not None and getattr(self, "tts_worker", None) is not worker:
                return
            self.tts_worker = None
            self._active_speech_card_key = None
            self._active_speech_is_replay = False
        self.process_speech_queue(finished_worker=worker)

    def _on_started_playback(self, worker=None, card_key: Optional[str] = None):
        with self._get_speech_lock():
            if worker is not None and (getattr(worker, "_is_stopped", False) or getattr(self, "tts_worker", None) is not worker):
                return
            active_key = card_key or getattr(self, "_active_speech_card_key", None)
            queued_count = len(getattr(self, "speech_queue", None) or [])
            is_replay_only = (
                getattr(self, "_active_speech_is_replay", False)
                and not getattr(self, "is_thinking", False)
                and not getattr(self, "_is_executing_tools", False)
            )
        SpeechPlaybackController.instance().mark_playing(
            getattr(self, "agent_id", None),
            active_key,
            worker=worker,
            queued_count=queued_count,
        )
        busy_flag = False if is_replay_only else bool(getattr(self, "is_busy", False))
        self.set_busy_state(busy_flag, speaking=True)

    def shutdown(self, force_sleep=False):
        self._finalize_shutdown()

    def _finalize_shutdown(self):
        logging.info("System: Shutting down orchestrator...")
        self._shutdown_flag = True
        shutdown_event = getattr(self, "_shutdown_event", None)
        if shutdown_event is not None:
            shutdown_event.set()
        organ_host = getattr(self, "organ_host", None)
        if organ_host is not None:
            try:
                organ_host.unmount_all()
            except Exception as e:
                logging.debug(f"Error unmounting CognitiveOrganHost on shutdown: {e}")
        if not getattr(self, 'is_paused', False) and not getattr(self, '_is_sleep_cycle', False):
            self.save_session_state()
        for sid in list(self.active_subagents.keys()):
            try:
                self.dispose_subagent(sid)
            except Exception as e:
                logging.debug(f"Error disposing subagent {sid} on shutdown: {e}")
        if self.pulse_engine:
            self.pulse_engine.stop()
        self.stop_all_processing()
        SpeechPlaybackController.instance().unregister_orchestrator(self)
        if self.gemini_worker and hasattr(self.gemini_worker, 'stop_session'):
            self.gemini_worker.stop_session()
        if self.cerebrum:
            self.cerebrum.shutdown()
        if hasattr(self, 'settings_manager') and self.settings_manager:
            self.settings_manager.set("core.paused", getattr(self, 'is_paused', False))
            self.settings_manager.save()
        if hasattr(self, 'on_shutdown_complete'):
            self.on_shutdown_complete.emit()

    def _start_subagent_gc(self):
        AmityOrchestrator._live_instances.add(self)
        if getattr(self, "_shutdown_event", None) is None:
            self._shutdown_event = threading.Event()

        def gc_loop():
            shutdown_event = self._shutdown_event
            while not getattr(self, '_shutdown_flag', False):
                if shutdown_event.wait(60):
                    break
                if getattr(self, '_shutdown_flag', False):
                    break
                now = time.time()
                to_dispose = []
                for sid, last_active in list(self.subagent_last_activity.items()):
                    if now - last_active > 300:
                        to_dispose.append(sid)
                for sid in to_dispose:
                    logging.info(f"System: Auto-disposing idle subagent {sid}")
                    self.dispose_subagent(sid)
        self._subagent_gc_thread = threading.Thread(
            target=gc_loop,
            daemon=True,
            name=f"AmityGC-{getattr(self, 'agent_id', None) or 'default'}",
        )
        self._subagent_gc_thread.start()

    def _register_subagent_call_id(self, sid, call_id):
        if not call_id:
            return
        existing = self.subagent_call_ids.get(sid)
        if isinstance(existing, list):
            existing.append(call_id)
        elif existing:
            self.subagent_call_ids[sid] = [existing, call_id]
        else:
            self.subagent_call_ids[sid] = [call_id]

    def _pop_next_subagent_call_id(self, sid):
        existing = self.subagent_call_ids.get(sid)
        if isinstance(existing, list):
            if not existing:
                self.subagent_call_ids.pop(sid, None)
                return None
            cid = existing.pop(0)
            if not existing:
                self.subagent_call_ids.pop(sid, None)
            return cid
        return self.subagent_call_ids.pop(sid, None)

    def _pop_all_subagent_call_ids(self, sid):
        existing = self.subagent_call_ids.pop(sid, None)
        if isinstance(existing, list):
            return [cid for cid in existing if cid]
        return [existing] if existing else []

    def spawn_subagent(self, task_description, model_tier="light", call_id=None, allowed_files=None):
        if self.is_paused:
            return "Error: Agent is currently paused."
        if len(self.active_subagents) >= 6:
            return "Error: Maximum concurrent subagents (6) reached."

        try:
            file_policy = SubagentFilePolicy.from_paths(allowed_files)
        except (TypeError, ValueError) as e:
            return f"Error: {e}"

        import uuid
        sid = str(uuid.uuid4())[:8]
        worker = SubagentWorker(sid, self, model_tier, file_policy=file_policy)

        worker.thought_received.connect(
            lambda text, funcs, s=sid: self.handle_subagent_thought(s, text, funcs))
        worker.error_occurred.connect(
            lambda err, s=sid: self.handle_subagent_error(s, err))

        self.active_subagents[sid] = worker
        self.subagent_last_activity[sid] = time.time()
        self._register_subagent_call_id(sid, call_id)

        worker.send_prompt(task_description)
        if file_policy.has_permissions:
            return f"Subagent {sid} spawned (permitted files: {file_policy.summary()})."
        return f"Subagent {sid} spawned."

    def message_subagent(self, sid, message, call_id=None):
        if sid not in self.active_subagents:
            return f"Error: Subagent {sid} not found."

        self.subagent_last_activity[sid] = time.time()
        self._register_subagent_call_id(sid, call_id)
        self.active_subagents[sid].send_prompt(message)
        return f"Message sent to Subagent {sid}."

    def dispose_subagent(self, sid):
        if sid in self.active_subagents:
            self.active_subagents[sid].abort()
            del self.active_subagents[sid]
            if sid in self.subagent_last_activity:
                del self.subagent_last_activity[sid]
            for cid in self._pop_all_subagent_call_ids(sid):
                self.on_tool_finished.emit(cid)
            return f"Subagent {sid} disposed."
        return f"Error: Subagent {sid} not found."

    def list_subagents(self):
        if not self.active_subagents:
            return "No active subagents."
        entries = []
        for sid, worker in self.active_subagents.items():
            policy = getattr(worker, "file_policy", None)
            if policy is not None and policy.has_permissions:
                entries.append(f"{sid} (files: {policy.summary()})")
            else:
                entries.append(f"{sid} (no file access)")
        return "Active subagents: " + "; ".join(entries)

    def _is_subagent_cerebrum_tool_allowed(self, function_name: str) -> bool:
        return is_subagent_cerebrum_command_allowed(function_name)

    @with_agent_context
    def handle_subagent_thought(self, sid, text, function_calls):
        if sid not in self.active_subagents:
            return
        self.subagent_last_activity[sid] = time.time()

        if function_calls:
            threading.Thread(target=self._async_subagent_tool_execution, args=(
                sid, function_calls), daemon=True).start()
            return

        cid = self._pop_next_subagent_call_id(sid)
        if cid:
            self.on_tool_finished.emit(cid)
        if text:
            self.event_queue.append(
                {"type": "pulse", "text": f"[System Feedback: Subagent {sid} finished - {text}]", "purpose": "Subagent task completed"})
            self.check_cycle_completion()

    def _async_subagent_tool_execution(self, sid, function_calls):
        from core.logger_config import agent_id_var
        if hasattr(self, 'agent_id'):
            agent_id_var.set(self.agent_id)

        subagent = self.active_subagents.get(sid)
        if subagent is None:
            return

        function_responses = []
        for call in function_calls:
            function_name = call.name
            args = call.args or {}
            parse_error = getattr(call, "parse_error", None)
            if parse_error:
                logging.warning(f"[Subagent {sid}] Rejecting tool '{function_name}' due to malformed arguments: {parse_error}")
                function_responses.append((function_name, {"result": str(parse_error)}))
                continue
            try:
                if function_name in SubagentFileToolset.TOOL_NAMES:
                    file_toolset = getattr(subagent, "file_toolset", None)
                    if not isinstance(file_toolset, SubagentFileToolset):
                        file_toolset = SubagentFileToolset(
                            SubagentFilePolicy(),
                            orchestrator=self,
                            subagent_id=sid,
                        )
                    skill_result = file_toolset.execute_tool_call(function_name, args)
                elif self._is_subagent_cerebrum_tool_allowed(function_name):
                    skill_result = self.cerebrum.execute_tool_call(
                        function_name, args)
                else:
                    logging.warning(
                        f"[Subagent {sid}] Blocked disallowed tool call: {function_name}"
                    )
                    function_responses.append(
                        (
                            function_name,
                            {"error": f"Permission denied: Tool '{function_name}' is not available to subagents."},
                        )
                    )
                    continue

                if isinstance(skill_result, dict):
                    function_responses.append((function_name, skill_result))
                else:
                    function_responses.append(
                        (function_name, {"result": str(skill_result)}))
            except Exception as e:
                function_responses.append((function_name, {"error": str(e)}))

        subagent.send_function_responses(function_responses)

    @with_agent_context
    def handle_subagent_error(self, sid, error):
        cid = self._pop_next_subagent_call_id(sid)
        if cid:
            self.on_tool_finished.emit(cid)
        self.event_queue.append(
            {"type": "pulse", "text": f"[System Warning: Subagent {sid} encountered an error: {error}]", "purpose": "Subagent task error"})
        self.check_cycle_completion()
