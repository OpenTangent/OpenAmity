"""DesktopManager: session lifecycle, safe human override, and GUI-use dispatch."""

from __future__ import annotations

import datetime
import io
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from PIL import Image, features as pil_features

from config import paths
from core.cache_manager import CacheManager

from .atspi_grounding import AtSpiGrounder
from .dbus_client import DBusError
from .keysyms import (
    modifier_to_keysym,
    normalize_modifiers,
    parse_key_combo,
    resolve_key,
    resolve_mouse_button,
    text_to_keysyms,
)
from .overlay import OverlayElement, render_desktop_overlay, render_zoom_crop
from .path_sampler import (
    DEFAULT_SAMPLE_HZ,
    clamp_norm,
    logical_to_norm,
    norm_to_logical,
    sample_drag_path,
    sample_linear_drag,
    sample_move,
)
from .pipewire_capture import PipeWireCaptureError, PipeWireFrameGrabber
from .portal_backend import (
    AXIS_HORIZONTAL,
    AXIS_VERTICAL,
    TARGET_SOURCE_TYPES,
    GlobalShortcutWatcher,
    PortalCancelledError,
    PortalDesktopBackend,
    PortalError,
)
from .x11_fallback import X11FallbackBackend, X11FallbackError, is_x11_fallback_available

logger = logging.getLogger(__name__)

DEFAULT_OVERRIDE_SHORTCUT = "CTRL+SHIFT+Escape"
DEFAULT_SCREENSHOT_MAX_DIM = 854
CACHE_PRUNE_INTERVAL_S = 600.0
MAX_BATCH_ACTIONS = 25
MAX_WAIT_MS = 5000
MAX_DURATION_MS = 15_000
MAX_HOLD_MS = 5_000
MAX_TYPE_INTERVAL_MS = 500
MAX_TYPE_TEXT_LEN = 10_000
MAX_SCROLL_DISCRETE_STEPS = 100
MAX_SCROLL_SMOOTH_DELTA = 10_000.0
MAX_DRAG_PATH_TOTAL_APPROACH_MS = 1_500
MAX_DRAG_PATH_TOTAL_DWELL_MS = 4_000
FAST_DISTANCE_THRESHOLD_NORM = 2.0
FAST_WARP_MOVE_THRESHOLD_NORM = 1.0
FAST_WARP_SETTLE_S = 0.018
ACT_CLICK_FOCUS_SETTLE_S = 0.030
REPEATED_KEY_MIN_INTERVAL_S = 0.012
SCREEN_CHANGE_THUMB_SIZE = (64, 36)
SCREEN_CHANGE_THRESHOLD = 1.5 / 255.0
SCREEN_CHANGE_NOISE_FLOOR = 3
SCREEN_CHANGE_PIXEL_DELTA = 14
SCREEN_CHANGE_MIN_PIXELS = 12
DEFAULT_SCROLL_STEPS = 3
SCROLL_DIRECTIONS = frozenset({"down", "up", "left", "right"})
SCREEN_UNCHANGED_NOTE = (
    "[Note: Screen pixels unchanged after sequence — click/focus may not have registered.]"
)
CACHE_TTL_NOTE = (
    "Temporary desktop inspection screenshots auto-delete after 24 hours; "
    "pass save_path to Desktop_look or Desktop_zoom for persistent copies."
)
USER_INTERRUPT_MESSAGE = (
    "[USER_INTERRUPT] Desktop control was interrupted by the user. "
    "All held mouse buttons and modifier keys were released and the current action was aborted cleanly. "
    "Do not resume desktop control until the user explicitly asks you to continue; "
    "when they do, call Desktop_start() explicitly to clear the pause latch."
)


_DESKTOP_OWNER_LOCK = threading.Lock()
_ACTIVE_DESKTOP_OWNER: DesktopManager | None = None


def get_active_desktop_owner() -> DesktopManager | None:
    """Return the currently active DesktopManager holding the host desktop, if any."""
    global _ACTIVE_DESKTOP_OWNER
    with _DESKTOP_OWNER_LOCK:
        if _ACTIVE_DESKTOP_OWNER is not None and not _ACTIVE_DESKTOP_OWNER.is_active:
            _ACTIVE_DESKTOP_OWNER = None
        return _ACTIVE_DESKTOP_OWNER


class _DesktopSessionAbortedError(RuntimeError):
    """Internal signal that the desktop session was stopped or interrupted mid-action."""


class DesktopManager:
    """Manages desktop capture, input injection, 24h screenshot cache, and human override."""

    def __init__(
        self,
        orchestrator: Any = None,
        *,
        settings_manager: Any = None,
        agent_id: str | None = None,
        agent_name: str | None = None,
        portal_backend_factory: Callable[..., Any] | None = None,
        x11_backend_factory: Callable[..., Any] | None = None,
        grabber_factory: Callable[..., Any] | None = None,
        grounder: AtSpiGrounder | None = None,
        shortcut_watcher_factory: Callable[..., Any] | None = None,
        env: Mapping[str, str] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        cache_dir: str | None = None,
        pictures_dir: str | None = None,
        invert_scroll: bool | None = None,
        platform: str | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.settings_manager = (
            settings_manager
            if settings_manager is not None
            else getattr(orchestrator, "settings_manager", None)
        )
        self.agent_id = (
            agent_id
            if agent_id is not None
            else getattr(orchestrator, "agent_id", None)
        )
        self._explicit_agent_name: str | None = (
            str(agent_name).strip() if agent_name is not None and str(agent_name).strip() else None
        )
        self._trigger_description: str | None = None

        self._portal_backend_factory = portal_backend_factory or PortalDesktopBackend
        self._x11_backend_factory = x11_backend_factory or X11FallbackBackend
        self._grabber_factory = grabber_factory or PipeWireFrameGrabber
        self._grounder = grounder if grounder is not None else AtSpiGrounder()
        self._owns_grounder = grounder is None
        self._shortcut_watcher_factory = shortcut_watcher_factory or GlobalShortcutWatcher
        self._env = os.environ if env is None else env
        self._sleep_fn = sleep_fn
        self._explicit_cache_dir = cache_dir
        self._explicit_pictures_dir = pictures_dir
        self._explicit_invert_scroll: bool | None = (
            bool(invert_scroll) if invert_scroll is not None else None
        )
        self._platform: str = sys.platform if platform is None else str(platform)
        self._detected_invert_scroll: bool | None = None

        self._lifecycle_lock = threading.RLock()
        self._input_lock = threading.Lock()
        self._listener_lock = threading.Lock()

        self._backend: Any = None
        self._backend_kind: str | None = None  # "portal" | "x11"
        self._grabber: Any = None
        self._shortcut_watcher: Any = None
        self._target: str | None = None
        self._logical_size: tuple[int, int] = (1920, 1080)
        self._stream_origin: tuple[int, int] = (0, 0)
        self._clipboard_enabled: bool = False
        self._som_available: bool = False
        self._global_shortcut_active: bool = False
        self._cursor_norm: tuple[float, float] = (500.0, 500.0)
        self._cursor_known: bool = False
        self._last_elements: list[OverlayElement] = []
        self._last_cache_prune_monotonic: float | None = None
        self._last_raw_thumb: bytes | None = None

        self._pressed_buttons: set[int] = set()
        self._pressed_keysyms: set[int] = set()

        self._interrupt_event = threading.Event()
        self._interrupted_by_user: bool = False
        self._last_interrupt_trigger: str | None = None
        self._closing: bool = False

        self._idle_timer: threading.Timer | None = None
        self._state_listeners: list[Callable[[dict[str, Any]], None]] = []

    # ------------------------------------------------------------------
    # Settings & Paths
    # ------------------------------------------------------------------

    @property
    def agent_name(self) -> str:
        if self._explicit_agent_name:
            return self._explicit_agent_name
        orch_name = getattr(self.orchestrator, "agent_name", None)
        if orch_name and str(orch_name).strip():
            return str(orch_name).strip()
        cfg_name = self._get_setting("core.agent.name", "")
        if cfg_name and str(cfg_name).strip():
            return str(cfg_name).strip()
        if self.agent_id and str(self.agent_id).strip():
            return str(self.agent_id).strip()
        return "Agent"

    @agent_name.setter
    def agent_name(self, value: str | None) -> None:
        self._explicit_agent_name = str(value).strip() if value is not None and str(value).strip() else None

    def _get_setting(self, key: str, default: Any = None) -> Any:
        if self.settings_manager is None:
            return default
        try:
            return self.settings_manager.get(key, default)
        except Exception:
            return default

    @property
    def allow_interactions(self) -> bool:
        return bool(self._get_setting("core.desktop.allow_interactions", True))

    @property
    def persist_session(self) -> bool:
        return bool(self._get_setting("core.desktop.persist_session", True))

    @property
    def screenshot_max_dim(self) -> int:
        try:
            val = int(
                self._get_setting(
                    "core.desktop.screenshot_max_dimension",
                    DEFAULT_SCREENSHOT_MAX_DIM,
                )
            )
            return max(128, val)
        except (TypeError, ValueError):
            return DEFAULT_SCREENSHOT_MAX_DIM

    @property
    def idle_timeout_minutes(self) -> float:
        try:
            val = float(self._get_setting("core.desktop.idle_timeout_minutes", 10))
            return max(0.0, val)
        except (TypeError, ValueError):
            return 10.0

    @property
    def override_shortcut(self) -> str:
        val = self._get_setting("core.desktop.override_shortcut", DEFAULT_OVERRIDE_SHORTCUT)
        return str(val).strip() or DEFAULT_OVERRIDE_SHORTCUT

    @property
    def is_low_token_mode(self) -> bool:
        return bool(self._get_setting("core.low-token-mode", False))

    @staticmethod
    def _parse_optional_bool(value: Any) -> bool | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        text = str(value).strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off"):
            return False
        return None

    def _detect_host_invert_scroll(self) -> bool:
        """Detect whether the host OS inverts synthetic wheel deltas (e.g. macOS natural scroll).

        Linux Wayland RemoteDesktop Portal and X11 Button 4/5 both use canonical
        +dy=down / -dy=up regardless of touchpad natural-scroll, so Linux defaults
        to ``False``. On macOS (``darwin``), Apple natural scroll is enabled by
        default and inverts wheel polarity unless ``com.apple.swipescrolldirection``
        is explicitly ``0``.
        """
        if self._detected_invert_scroll is not None:
            return self._detected_invert_scroll
        detected = False
        if self._platform.startswith("darwin"):
            detected = True
            try:
                proc = subprocess.run(
                    ["defaults", "read", "-g", "com.apple.swipescrolldirection"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                if proc.returncode == 0:
                    parsed = self._parse_optional_bool(proc.stdout)
                    if parsed is not None:
                        detected = parsed
            except Exception:
                detected = True
        self._detected_invert_scroll = detected
        return detected

    @property
    def invert_scroll(self) -> bool:
        """Whether to negate emitted scroll vectors for swapped-scroll hosts."""
        if self._explicit_invert_scroll is not None:
            return self._explicit_invert_scroll
        setting_val = self._parse_optional_bool(
            self._get_setting("core.desktop.invert_scroll", None)
        )
        if setting_val is not None:
            return setting_val
        env_val = self._parse_optional_bool(self._env.get("OPENAMITY_DESKTOP_INVERT_SCROLL"))
        if env_val is not None:
            return env_val
        return self._detect_host_invert_scroll()

    @property
    def is_active(self) -> bool:
        if self._backend is None or not bool(getattr(self._backend, "is_active", False)):
            return False
        if self._grabber is not None and not bool(getattr(self._grabber, "is_running", True)):
            return False
        return True

    @property
    def interrupted_by_user(self) -> bool:
        return self._interrupted_by_user

    def _get_cache_dir(self) -> str:
        if self._explicit_cache_dir:
            os.makedirs(self._explicit_cache_dir, exist_ok=True)
            return self._explicit_cache_dir
        base_dir = (
            paths.get_base_dir_for(self.agent_id)
            if self.agent_id
            else paths.get_app_data_dir()
        )
        cache_dir = os.path.join(base_dir, "desktop_cache")
        os.makedirs(cache_dir, exist_ok=True)
        return cache_dir

    def clear_expired_cache(self, max_age_days: float = 1.0) -> None:
        """Prune desktop cache screenshots older than ``max_age_days`` (default 24h)."""
        try:
            cache_dir = self._get_cache_dir()
            if os.path.exists(cache_dir):
                CacheManager.clear_expired(cache_dir, max_age_days=max_age_days)
            self._last_cache_prune_monotonic = time.monotonic()
        except Exception as exc:
            logger.warning("DesktopManager: Failed to prune expired cache: %s", exc)

    def _maybe_prune_cache(self, *, force: bool = False) -> bool:
        """Run ``clear_expired_cache`` on start or at most once every 10 minutes."""
        now = time.monotonic()
        if (
            force
            or self._last_cache_prune_monotonic is None
            or (now - self._last_cache_prune_monotonic) >= CACHE_PRUNE_INTERVAL_S
        ):
            self.clear_expired_cache(max_age_days=1.0)
            return True
        return False

    # ------------------------------------------------------------------
    # State Listeners (for Sprint 4 GUI Stop Pill)
    # ------------------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        """Return lightweight status snapshot for GUI Desktop Control Bar & diagnostics."""
        return {
            "active": self.is_active,
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "target": self._target,
            "allow_interactions": self.allow_interactions,
            "global_shortcut_active": self._global_shortcut_active,
            "trigger_description": self._trigger_description or self.override_shortcut,
            "interrupted": self._interrupted_by_user,
        }

    def add_state_listener(self, listener: Callable[[dict[str, Any]], None]) -> None:
        with self._listener_lock:
            if listener not in self._state_listeners:
                self._state_listeners.append(listener)

    def remove_state_listener(self, listener: Callable[[dict[str, Any]], None]) -> None:
        with self._listener_lock:
            self._state_listeners = [fn for fn in self._state_listeners if fn is not listener]

    def _notify_state_listeners(self) -> None:
        with self._listener_lock:
            listeners = list(self._state_listeners)
        if not listeners:
            return
        status = self.get_status()
        for fn in listeners:
            try:
                fn(dict(status))
            except Exception:
                logger.exception("DesktopManager state listener failed")

    # ------------------------------------------------------------------
    # Idle Watchdog & Notification Helpers
    # ------------------------------------------------------------------

    def _cancel_idle_watchdog(self) -> None:
        timer = self._idle_timer
        self._idle_timer = None
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

    def _reset_idle_watchdog(self) -> None:
        self._cancel_idle_watchdog()
        if not self.is_active:
            return
        minutes = self.idle_timeout_minutes
        if minutes <= 0:
            return
        timer = threading.Timer(minutes * 60.0, self._on_idle_timeout)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _on_idle_timeout(self) -> None:
        logger.info("DesktopManager: Idle timeout reached; stopping desktop session.")
        try:
            self.stop()
        except Exception as exc:
            logger.debug("DesktopManager: Error during idle stop: %s", exc)

    @staticmethod
    def _emit_gui_notice(orchestrator: Any, message: str) -> None:
        if not orchestrator:
            return
        try:
            if hasattr(orchestrator, "append_to_conversation"):
                orchestrator.append_to_conversation("System", message)
            elif hasattr(orchestrator, "on_message_appended"):
                orchestrator.on_message_appended.emit("System", message)
        except Exception as exc:
            logger.debug("Could not emit desktop system notice: %s", exc)

    @staticmethod
    def _emit_agent_pulse(orchestrator: Any, prompt: str, purpose: str) -> None:
        if not orchestrator:
            return
        pulse_engine = getattr(orchestrator, "pulse_engine", None)
        if pulse_engine is None or not hasattr(pulse_engine, "trigger_pulse"):
            return
        try:
            pulse_engine.trigger_pulse.emit(prompt, purpose=purpose)
        except Exception as exc:
            logger.debug("Could not emit desktop interrupt pulse: %s", exc)

    # ------------------------------------------------------------------
    # Restore Token & Backend Interrupt Callbacks
    # ------------------------------------------------------------------

    def _on_restore_token(self, new_token: str) -> None:
        if not new_token or not self.persist_session or self.settings_manager is None:
            return
        try:
            self.settings_manager.set("core.desktop.restore_token", str(new_token))
            if hasattr(self.settings_manager, "save"):
                self.settings_manager.save()
        except Exception as exc:
            logger.warning("DesktopManager: Failed to persist rotated restore_token: %s", exc)

    def _on_backend_interrupt(self, trigger: str) -> None:
        self.interrupt_by_user(trigger=trigger)

    # ------------------------------------------------------------------
    # Session Lifecycle
    # ------------------------------------------------------------------

    def start(
        self,
        target: str = "monitor",
        restore_session: bool = True,
    ) -> dict[str, Any]:
        """Start or restore a desktop control session (portal primary, X11 fallback)."""
        norm_target = str(target or "monitor").strip().lower()
        if norm_target not in TARGET_SOURCE_TYPES:
            return {
                "error": (
                    f"Invalid target {target!r}. Expected one of: "
                    f"{', '.join(sorted(TARGET_SOURCE_TYPES))}."
                )
            }

        global _ACTIVE_DESKTOP_OWNER
        with self._lifecycle_lock:
            with _DESKTOP_OWNER_LOCK:
                owner = _ACTIVE_DESKTOP_OWNER
                if owner is not None and owner is not self:
                    if owner.is_active:
                        owner_target = owner._target or "monitor"
                        return {
                            "error": (
                                f"Desktop is currently in use by agent '{owner.agent_name}' "
                                f"(target={owner_target}). Wait until they finish or coordinate "
                                "before taking control."
                            ),
                            "in_use_by": owner.agent_name,
                            "in_use_by_agent_id": owner.agent_id,
                            "in_use_target": owner_target,
                        }
                    _ACTIVE_DESKTOP_OWNER = None

            if self.is_active or self._backend is not None or self._grabber is not None:
                self._teardown_session(notify_listeners=False)

            self._interrupted_by_user = False
            self._last_interrupt_trigger = None
            self._interrupt_event.clear()
            with self._input_lock:
                self._closing = False
            self._cursor_known = False

            persist = self.persist_session
            saved_token = str(self._get_setting("core.desktop.restore_token", "") or "")
            token_to_use = saved_token if (persist and restore_session and saved_token) else None

            portal_error: Exception | None = None
            backend: Any = None
            grabber: Any = None
            watcher: Any = None
            pw_fd: int | None = None
            try:
                backend = self._portal_backend_factory(
                    on_restore_token=self._on_restore_token,
                    on_user_interrupt=self._on_backend_interrupt,
                )
                info = backend.start(
                    target=norm_target,
                    persist_session=persist,
                    restore_token=token_to_use,
                )
                pw_fd = getattr(info, "pipewire_fd", None)
                stream = info.primary_stream
                logical_size = stream.logical_size
                if logical_size[0] <= 0 or logical_size[1] <= 0:
                    logical_size = stream.size if (stream.size[0] > 0 and stream.size[1] > 0) else (1920, 1080)

                grabber = self._grabber_factory(info.pipewire_fd, stream.node_id)
                grabber.start()

                shortcut_active = False
                try:
                    watcher = self._shortcut_watcher_factory(
                        preferred_trigger=self.override_shortcut,
                        on_user_interrupt=self._on_backend_interrupt,
                    )
                    shortcut_active = bool(watcher.start())
                except Exception as exc:
                    logger.debug("GlobalShortcutWatcher unavailable/degraded: %s", exc)
                    if watcher is not None:
                        try:
                            watcher.stop()
                        except Exception:
                            pass
                        watcher = None

                self._backend = backend
                self._backend_kind = "portal"
                self._grabber = grabber
                self._shortcut_watcher = watcher if shortcut_active else None
                self._target = norm_target
                self._logical_size = logical_size
                self._stream_origin = stream.position
                self._clipboard_enabled = bool(info.clipboard_enabled)
                self._global_shortcut_active = shortcut_active
                self._trigger_description = (
                    getattr(watcher, "trigger_description", None)
                    if shortcut_active and watcher is not None
                    else self.override_shortcut
                )
            except PortalCancelledError as exc:
                self._cleanup_partial_portal_start(backend, grabber, watcher, pw_fd)
                return {"error": f"Desktop permission dialog cancelled by user: {exc}"}
            except (PortalError, DBusError, PipeWireCaptureError, OSError, TimeoutError) as exc:
                self._cleanup_partial_portal_start(backend, grabber, watcher, pw_fd)
                portal_error = exc
                logger.info("Portal desktop backend unavailable (%s); checking X11 fallback.", exc)
            except Exception:
                self._cleanup_partial_portal_start(backend, grabber, watcher, pw_fd)
                raise

            if portal_error is not None:
                if not is_x11_fallback_available(env=self._env):
                    return {"error": f"Failed to start desktop session: {portal_error}"}
                try:
                    x11 = self._x11_backend_factory(env=self._env)
                    w, h = x11.start()
                    self._backend = x11
                    self._backend_kind = "x11"
                    self._grabber = None
                    self._shortcut_watcher = None
                    self._target = norm_target
                    self._logical_size = (w, h)
                    self._stream_origin = (0, 0)
                    self._clipboard_enabled = False
                    self._global_shortcut_active = False
                    self._trigger_description = self.override_shortcut
                except Exception as x11_exc:
                    return {
                        "error": (
                            f"Failed to start desktop session (portal: {portal_error}; "
                            f"x11 fallback: {x11_exc})"
                        )
                    }

            try:
                self._som_available = bool(self._grounder.is_available())
            except Exception:
                self._som_available = False

            with _DESKTOP_OWNER_LOCK:
                _ACTIVE_DESKTOP_OWNER = self

            self._maybe_prune_cache(force=True)
            self._reset_idle_watchdog()
            self._notify_state_listeners()

            return {
                "status": "started",
                "backend": self._backend_kind,
                "target": self._target,
                "logical_size": list(self._logical_size),
                "som_available": self._som_available,
                "clipboard_enabled": self._clipboard_enabled,
                "allow_interactions": self.allow_interactions,
                "global_shortcut_active": self._global_shortcut_active,
                "trigger_description": self._trigger_description or self.override_shortcut,
                "cache_note": CACHE_TTL_NOTE,
            }

    @staticmethod
    def _cleanup_partial_portal_start(
        backend: Any,
        grabber: Any,
        watcher: Any,
        pw_fd: int | None,
    ) -> None:
        """Release any partially initialized portal session, grabber, watcher, or PipeWire FD."""
        if watcher is not None:
            try:
                watcher.stop()
            except Exception:
                pass
        fd_closed_by_grabber = False
        if grabber is not None:
            try:
                grabber.stop()
                fd_closed_by_grabber = bool(getattr(grabber, "_fd_closed", False))
            except Exception:
                pass
        if not fd_closed_by_grabber and isinstance(pw_fd, int) and pw_fd >= 3:
            try:
                os.close(pw_fd)
            except OSError:
                pass
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass

    def _teardown_session(self, *, notify_listeners: bool = True) -> None:
        self._cancel_idle_watchdog()
        with self._input_lock:
            self._closing = True
        self._release_all_held_inputs()

        watcher = self._shortcut_watcher
        self._shortcut_watcher = None
        if watcher is not None:
            try:
                watcher.stop()
            except Exception:
                pass

        grabber = self._grabber
        self._grabber = None
        if grabber is not None:
            try:
                grabber.stop()
            except Exception:
                pass

        # Re-release any inputs that may have been pressed right before _closing was set.
        self._release_all_held_inputs()

        with self._input_lock:
            backend = self._backend
            self._backend = None
            self._backend_kind = None
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass

        global _ACTIVE_DESKTOP_OWNER
        with _DESKTOP_OWNER_LOCK:
            if _ACTIVE_DESKTOP_OWNER is self:
                _ACTIVE_DESKTOP_OWNER = None

        self._target = None
        self._clipboard_enabled = False
        self._global_shortcut_active = False
        self._trigger_description = None
        self._cursor_known = False
        self._last_elements = []
        self._last_raw_thumb = None

        if notify_listeners:
            self._notify_state_listeners()

    def stop(self) -> dict[str, Any]:
        """Cleanly release held keys/buttons, stop capture, and close the session."""
        self._interrupt_event.set()
        with self._input_lock:
            self._closing = True
        with self._lifecycle_lock:
            was_active = self.is_active or self._backend is not None
            self._teardown_session(notify_listeners=True)
        return {
            "status": "stopped" if was_active else "already_stopped",
            "message": "Desktop control session stopped cleanly.",
        }

    def shutdown(self) -> None:
        """Stop active session and close owned grounder resources."""
        try:
            self.stop()
        finally:
            if self._owns_grounder and self._grounder is not None:
                try:
                    self._grounder.close()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Human Override & Held-Input Safety
    # ------------------------------------------------------------------

    @staticmethod
    def _interrupt_payload(trigger: str | None = None) -> dict[str, Any]:
        return {
            "interrupted": True,
            "reason": "user_override",
            "trigger": trigger or "user_override",
            "message": USER_INTERRUPT_MESSAGE,
        }

    def _is_aborted(self) -> bool:
        return self._closing or self._interrupt_event.is_set() or self._interrupted_by_user

    def _aborted_payload(self) -> dict[str, Any]:
        if self._interrupted_by_user:
            return self._interrupt_payload(self._last_interrupt_trigger)
        return {
            "error": "Desktop control session was stopped during action.",
            "stopped": True,
        }

    def interrupt_by_user(self, trigger: str = "global_shortcut") -> dict[str, Any]:
        """Immediately abort active control, release all held inputs, and notify agent."""
        self._interrupt_event.set()
        with self._input_lock:
            self._closing = True
        with self._lifecycle_lock:
            already_interrupted = self._interrupted_by_user
            self._interrupted_by_user = True
            self._last_interrupt_trigger = trigger
            self._teardown_session(notify_listeners=True)

        if not already_interrupted:
            self._emit_gui_notice(
                self.orchestrator,
                f"[System: Desktop control interrupted by user ({trigger}).]",
            )
            prompt = (
                f"[SYSTEM_NOTIFICATION] Desktop control was interrupted by the user "
                f"(trigger: {trigger}). All held mouse buttons and modifier keys were released "
                f"and the desktop session was paused.\n"
                f"Do not resume desktop control until the user explicitly asks you to continue."
            )
            self._emit_agent_pulse(
                self.orchestrator,
                prompt,
                purpose="Desktop control interrupted by user",
            )

        return self._interrupt_payload(trigger)

    def _ensure_session(self) -> dict[str, Any] | None:
        """Lazily start monitor session unless latched by user interrupt."""
        if self._interrupted_by_user:
            return self._interrupt_payload(self._last_interrupt_trigger)
        if not self.is_active:
            res = self.start(target="monitor", restore_session=True)
            if "error" in res:
                return res
        self._reset_idle_watchdog()
        return None

    def _check_interactions_allowed(self) -> dict[str, Any] | None:
        """Return a view-only error payload if desktop input interactions are disabled."""
        if not self.allow_interactions:
            return {
                "error": (
                    "Desktop interactions are disabled for this agent (view-only mode). "
                    "You can still observe the screen with Desktop_look, Desktop_zoom, and "
                    "Desktop_windows, but mouse and keyboard control is not permitted."
                ),
                "view_only": True,
            }
        return None

    def _sleep_interruptible(self, seconds: float) -> bool:
        """Sleep up to ``seconds``; return ``True`` if interrupted or closing."""
        if self._is_aborted():
            return True
        if seconds <= 0:
            return False
        if self._sleep_fn is not None:
            self._sleep_fn(seconds)
            return self._is_aborted()
        return self._interrupt_event.wait(timeout=seconds) or self._is_aborted()

    def _button_down(self, button_code: int) -> None:
        with self._input_lock:
            if self._closing or self._interrupt_event.is_set() or self._interrupted_by_user:
                raise _DesktopSessionAbortedError("Desktop session interrupted or closing")
            backend = self._backend
            if backend is None:
                raise _DesktopSessionAbortedError("No active desktop backend")
            backend.notify_pointer_button(int(button_code), True)
            self._pressed_buttons.add(int(button_code))

    def _button_up(self, button_code: int) -> None:
        with self._input_lock:
            self._pressed_buttons.discard(int(button_code))
            backend = self._backend
            if backend is not None:
                backend.notify_pointer_button(int(button_code), False)

    def _key_down(self, keysym: int) -> None:
        with self._input_lock:
            if self._closing or self._interrupt_event.is_set() or self._interrupted_by_user:
                raise _DesktopSessionAbortedError("Desktop session interrupted or closing")
            backend = self._backend
            if backend is None:
                raise _DesktopSessionAbortedError("No active desktop backend")
            backend.notify_keyboard_keysym(int(keysym), True)
            self._pressed_keysyms.add(int(keysym))

    def _key_up(self, keysym: int) -> None:
        with self._input_lock:
            self._pressed_keysyms.discard(int(keysym))
            backend = self._backend
            if backend is not None:
                backend.notify_keyboard_keysym(int(keysym), False)

    def _release_all_held_inputs(self) -> None:
        """Guarantee release of all currently tracked mouse buttons and keysyms."""
        with self._input_lock:
            buttons = list(self._pressed_buttons)
            keysyms = list(self._pressed_keysyms)
            self._pressed_buttons.clear()
            self._pressed_keysyms.clear()
            backend = self._backend

        if backend is None:
            return
        for btn in buttons:
            try:
                backend.notify_pointer_button(btn, False)
            except Exception as exc:
                logger.debug("Failed releasing mouse button %s: %s", btn, exc)
        for ks in reversed(keysyms):
            try:
                backend.notify_keyboard_keysym(ks, False)
            except Exception as exc:
                logger.debug("Failed releasing keysym %s: %s", ks, exc)

    def _move_pointer_norm(self, nx: float, ny: float) -> None:
        cx, cy = clamp_norm(nx, ny)
        lx, ly = norm_to_logical(cx, cy, self._logical_size[0], self._logical_size[1])
        with self._input_lock:
            if self._closing or self._interrupt_event.is_set() or self._interrupted_by_user:
                raise _DesktopSessionAbortedError("Desktop session interrupted or closing")
            backend = self._backend
            if backend is None:
                raise _DesktopSessionAbortedError("No active desktop backend")
            backend.notify_pointer_motion_absolute(lx, ly)
        self._cursor_norm = (cx, cy)
        self._cursor_known = True

    def _approach_pointer(
        self,
        target_x: float,
        target_y: float,
        *,
        duration_ms: int,
        fast: bool = False,
    ) -> bool:
        """Move pointer to ``(target_x, target_y)``, skipping glide when ``fast`` or within 2.0 norm units."""
        tx, ty = clamp_norm(target_x, target_y)
        was_known = self._cursor_known
        dist = math.hypot(tx - self._cursor_norm[0], ty - self._cursor_norm[1])
        if fast or dist <= FAST_DISTANCE_THRESHOLD_NORM or duration_ms <= 0:
            if self._is_aborted():
                return True
            self._move_pointer_norm(tx, ty)
            if fast and (not was_known or dist > FAST_WARP_MOVE_THRESHOLD_NORM):
                if self._sleep_interruptible(FAST_WARP_SETTLE_S):
                    return True
            return self._is_aborted()
        pts = sample_move(self._cursor_norm, (tx, ty), duration_ms=duration_ms)
        return self._pace_points(pts, duration_ms)

    def _pace_points(self, points: Sequence[tuple[float, float]], duration_ms: int) -> bool:
        """Move through ``points`` checking ``interrupt_event`` before every step.

        Returns ``True`` if interrupted mid-motion, ``False`` if completed.
        """
        if not points:
            return self._is_aborted()
        step_s = (max(0, int(duration_ms)) / 1000.0) / max(1, len(points) - 1)
        for idx, (px, py) in enumerate(points):
            if self._is_aborted():
                return True
            self._move_pointer_norm(px, py)
            if idx < len(points) - 1 and step_s > 0:
                if self._sleep_interruptible(step_s):
                    return True
        return self._is_aborted()

    # ------------------------------------------------------------------
    # Frame Capture & Multimodal Return Contract
    # ------------------------------------------------------------------

    def _current_frame_seq(self) -> int:
        if self._grabber is None:
            return 0
        try:
            return int(getattr(self._grabber, "frame_seq", 0))
        except Exception:
            return 0

    def _grab_raw_image(
        self,
        *,
        after_seq: int | None = None,
        fresh_timeout: float = 0.45,
    ):
        if self._backend_kind == "x11" and self._backend is not None:
            return self._backend.capture_image()
        if self._grabber is not None:
            if not bool(getattr(self._grabber, "is_running", True)):
                err_detail = (
                    getattr(self._grabber, "error", None)
                    or "PipeWire capture pipeline is no longer running"
                )
                raise PipeWireCaptureError(str(err_detail))
            if after_seq is not None and hasattr(self._grabber, "get_fresh_image"):
                return self._grabber.get_fresh_image(after_seq=after_seq, timeout=fresh_timeout)
            return self._grabber.get_latest_image(timeout=3.0)
        raise RuntimeError("No active frame capture source")

    def _resolve_resolution(self, resolution: str | None = "low") -> tuple[str, int, int]:
        """Map resolution tier to ``(canonical_tier, look_max_dim, zoom_target_size)``."""
        tier = str(resolution or "low").strip().lower()
        if tier in ("low", "fast", "auto"):
            return ("low", self.screenshot_max_dim, 768)
        if tier == "high":
            return ("high", max(1280, self.screenshot_max_dim), 1024)
        if tier == "full":
            return ("full", 1920, 1024)
        raise ValueError(
            f"Invalid resolution {resolution!r}; expected low, high, or full."
        )

    @staticmethod
    def _compute_gray_thumb(image: Any) -> bytes | None:
        """Build a lightweight 64x36 grayscale thumbnail buffer for screen-change checks."""
        if image is None:
            return None
        try:
            return (
                image.convert("L")
                .resize(SCREEN_CHANGE_THUMB_SIZE, Image.Resampling.BILINEAR)
                .tobytes()
            )
        except Exception:
            return None

    def _peek_current_thumb(self) -> bytes | None:
        """Capture a 64x36 grayscale thumb from the latest available frame without blocking."""
        if self._backend_kind != "x11" and self._grabber is not None:
            try:
                if hasattr(self._grabber, "get_latest_jpeg"):
                    jpeg_bytes = self._grabber.get_latest_jpeg()
                    if jpeg_bytes:
                        with Image.open(io.BytesIO(jpeg_bytes)) as img:
                            thumb = self._compute_gray_thumb(img)
                            if thumb is not None:
                                return thumb
                elif hasattr(self._grabber, "get_latest_image"):
                    img = self._grabber.get_latest_image(timeout=0.0)
                    thumb = self._compute_gray_thumb(img)
                    if thumb is not None:
                        return thumb
            except Exception:
                pass
        return self._last_raw_thumb

    @staticmethod
    def _screen_diff_metrics(
        before: bytes | None,
        after: bytes | None,
    ) -> tuple[bool | None, float | None]:
        """Compare two 64x36 grayscale thumbnails; return ``(screen_changed, screen_diff_fraction)``.

        Hybrid global + localized check: ignores per-pixel diffs within
        ``SCREEN_CHANGE_NOISE_FLOOR`` (±3) to resist JPEG/WebP quantization noise.
        ``screen_diff_fraction`` is the continuous fraction (``0.0..1.0``) of thumbnail
        pixels differing by more than ``SCREEN_CHANGE_NOISE_FLOOR``.
        ``screen_changed`` returns ``True`` when either at least ``SCREEN_CHANGE_MIN_PIXELS``
        pixels differ by ``>= SCREEN_CHANGE_PIXEL_DELTA`` (localized strokes/sliders/swatches)
        or the noise-gated global mean diff meets ``SCREEN_CHANGE_THRESHOLD``.
        """
        if before is None or after is None or len(before) != len(after) or not before:
            return None, None
        total_diff = 0
        changed_pixels = 0
        local_changed = 0
        noise_floor = SCREEN_CHANGE_NOISE_FLOOR
        pixel_delta = SCREEN_CHANGE_PIXEL_DELTA
        for a, b in zip(before, after):
            diff = a - b if a >= b else b - a
            if diff > noise_floor:
                total_diff += diff
                changed_pixels += 1
                if diff >= pixel_delta:
                    local_changed += 1
        n_pixels = len(before)
        diff_fraction = round(changed_pixels / float(n_pixels), 6)
        if local_changed >= SCREEN_CHANGE_MIN_PIXELS:
            return True, diff_fraction
        mean_diff = total_diff / (n_pixels * 255.0)
        return mean_diff >= SCREEN_CHANGE_THRESHOLD, diff_fraction

    @staticmethod
    def _screen_changed(before: bytes | None, after: bytes | None) -> bool | None:
        """Compare two 64x36 grayscale thumbnails; return ``None`` if unavailable."""
        changed, _ = DesktopManager._screen_diff_metrics(before, after)
        return changed

    @staticmethod
    def _screen_diff_fraction(before: bytes | None, after: bytes | None) -> float | None:
        """Return continuous fraction (``0.0..1.0``) of changed thumbnail pixels above noise floor."""
        _, diff_fraction = DesktopManager._screen_diff_metrics(before, after)
        return diff_fraction

    def _post_action_look(
        self,
        overlay: str = "auto",
        settle_s: float = 0.15,
        resolution: str = "low",
        *,
        before_thumb: bytes | None = None,
        check_change: bool = True,
    ) -> dict[str, Any]:
        """Allow desktop apps/compositor to finish repainting, then capture a settled frame."""
        action_end_seq = self._current_frame_seq()
        if settle_s > 0:
            if self._sleep_interruptible(settle_s):
                return self._aborted_payload()
        # If fresh frames already arrived during the settle window, take the latest settled
        # frame immediately instead of stalling on get_fresh_image; otherwise wait briefly.
        after_seq = None if self._current_frame_seq() > action_end_seq else action_end_seq
        frame_res = self.look(overlay=overlay, resolution=resolution, _after_seq=after_seq)

        if (
            not check_change
            or before_thumb is None
            or not isinstance(frame_res, dict)
            or frame_res.get("interrupted")
            or "error" in frame_res
        ):
            return frame_res

        changed, diff_fraction = self._screen_diff_metrics(before_thumb, self._last_raw_thumb)
        # Adaptive single re-check: ONLY when pixels still look unchanged, wait for one
        # fresher frame (e.g. a trailing Wayland repaint flushed by keepalive). Zero
        # latency overhead when the first captured frame already changed.
        if (
            changed is False
            and self._grabber is not None
            and not (self._interrupt_event.is_set() or self._interrupted_by_user)
        ):
            recheck_seq = self._current_frame_seq()
            retry_res = self.look(
                overlay=overlay,
                resolution=resolution,
                _after_seq=recheck_seq,
                _fresh_timeout=0.25,
            )
            if isinstance(retry_res, dict):
                if retry_res.get("interrupted"):
                    return retry_res
                if "error" not in retry_res:
                    frame_res = retry_res
                    changed, diff_fraction = self._screen_diff_metrics(
                        before_thumb, self._last_raw_thumb
                    )

        frame_res["screen_changed"] = changed
        frame_res["screen_diff_fraction"] = diff_fraction
        if changed is False:
            frame_res["result"] = f"{SCREEN_UNCHANGED_NOTE}\n{frame_res.get('result', '')}"
        return frame_res

    def _save_temp_image(self, image: Any, prefix: str) -> str:
        cache_dir = self._get_cache_dir()
        self._maybe_prune_cache(force=False)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if pil_features.check("webp"):
            file_path = os.path.join(cache_dir, f"{prefix}_{ts}.webp")
            image.save(file_path, format="WEBP", quality=80, method=4)
            return file_path
        file_path = os.path.join(cache_dir, f"{prefix}_{ts}.jpg")
        img_rgb = image if getattr(image, "mode", None) == "RGB" else image.convert("RGB")
        img_rgb.save(file_path, format="JPEG", quality=80, optimize=True)
        return file_path

    @staticmethod
    def _sanitize_agent_dirname(name: str) -> str:
        """Sanitize ``agent_name`` into a single safe directory component."""
        raw = str(name or "").replace("\x00", "").strip()
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw)
        cleaned = re.sub(r"\.{2,}", ".", cleaned).strip("._-")
        if not cleaned or cleaned in (".", ".."):
            return "Agent"
        return cleaned[:64]

    def _get_pictures_root(self) -> str:
        """Return the canonical sandbox root directory for persistent screenshot saves."""
        if self._explicit_pictures_dir:
            base = os.path.abspath(os.path.expanduser(str(self._explicit_pictures_dir)))
            if os.path.islink(base):
                raise ValueError("Configured pictures directory cannot be a symlink.")
            return os.path.realpath(base)
        pictures_parent = os.path.realpath(os.path.expanduser("~/Pictures"))
        safe_name = self._sanitize_agent_dirname(self.agent_name)
        candidate = os.path.join(pictures_parent, safe_name)
        if os.path.islink(candidate):
            raise ValueError("Agent pictures directory cannot be a symlink.")
        return candidate

    def _resolve_save_path(self, save_path: str) -> str:
        raw = str(save_path or "").strip()
        if not raw:
            raise ValueError("save_path cannot be empty.")
        if "\x00" in raw:
            raise ValueError("save_path cannot contain NUL bytes.")

        root_real = os.path.realpath(self._get_pictures_root())
        expanded = os.path.expanduser(raw)
        if not os.path.isabs(expanded):
            candidate = os.path.join(root_real, expanded)
        else:
            candidate = expanded

        normalized = os.path.abspath(candidate)
        _, ext = os.path.splitext(normalized)
        if ext.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            normalized = f"{normalized}.png"

        try:
            contained = os.path.commonpath([root_real, normalized]) == root_real
        except ValueError:
            contained = False
        if not contained:
            raise ValueError(
                f"save_path must stay inside {root_real}; refusing path outside pictures directory."
            )
        if normalized == root_real:
            raise ValueError("save_path must specify a file inside the pictures directory.")

        # Reject symlinks at every path component below root_real (including the target file).
        rel_parts = os.path.relpath(normalized, root_real).split(os.sep)
        cur = root_real
        for part in rel_parts:
            if part in ("", ".", ".."):
                raise ValueError("Invalid path component in save_path.")
            cur = os.path.join(cur, part)
            if os.path.islink(cur):
                raise ValueError(f"Refusing to write through symlink: {cur}")

        parent_real = os.path.realpath(os.path.dirname(normalized))
        target_real = os.path.realpath(normalized)
        try:
            parent_ok = os.path.commonpath([root_real, parent_real]) == root_real
            target_ok = os.path.commonpath([root_real, target_real]) == root_real
        except ValueError:
            parent_ok = False
            target_ok = False
        if not (parent_ok and target_ok):
            raise ValueError(
                f"Resolved save_path escapes allowed pictures directory {root_real}."
            )
        if os.path.isdir(target_real):
            raise ValueError(f"save_path points to an existing directory: {target_real}")
        return target_real

    def _save_persistent_image(self, image: Any, save_path: str) -> str:
        root_real = os.path.realpath(self._get_pictures_root())
        target = self._resolve_save_path(save_path)
        parent = os.path.dirname(target)

        # Create root and parent directories safely, rejecting any symlink encountered.
        os.makedirs(root_real, exist_ok=True)
        if os.path.islink(root_real):
            raise ValueError("Agent pictures directory cannot be a symlink.")
        rel_parent = os.path.relpath(parent, root_real)
        if rel_parent not in (".", ""):
            cur = root_real
            for part in rel_parent.split(os.sep):
                cur = os.path.join(cur, part)
                if os.path.islink(cur):
                    raise ValueError(f"Refusing to traverse symlink directory: {cur}")
                os.makedirs(cur, exist_ok=True)

        parent_real = os.path.realpath(parent)
        if os.path.commonpath([root_real, parent_real]) != root_real:
            raise ValueError(f"Target directory escapes {root_real}.")
        if os.path.islink(target):
            raise ValueError(f"Refusing to overwrite symlink: {target}")

        ext = os.path.splitext(target)[1].lower()
        fmt = "JPEG" if ext in (".jpg", ".jpeg") else ("WEBP" if ext == ".webp" else "PNG")
        img_to_save = image.convert("RGB") if fmt == "JPEG" else image

        fd, tmp_path = tempfile.mkstemp(prefix=".openamity_save_", suffix=ext, dir=parent_real)
        try:
            with os.fdopen(fd, "wb") as fp:
                img_to_save.save(fp, fmt)
            if os.path.islink(target):
                raise ValueError(f"Refusing to overwrite symlink: {target}")
            os.replace(tmp_path, target)
            return target
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def _format_visual_response(
        self,
        text: str,
        file_path: str,
        *,
        saved_path: str | None = None,
    ) -> dict[str, Any]:
        persist_note = (
            f"\nSaved persistent screenshot to {saved_path} (will not auto-delete; ready to share or attach)."
            if saved_path
            else ""
        )
        if self.is_low_token_mode:
            payload: dict[str, Any] = {
                "result": (
                    f"{text}{persist_note}\n"
                    f"Preview cached at {file_path} (Low Token Mode active, media attachment omitted)."
                )
            }
        else:
            payload = {
                "result": f"{text}{persist_note}\nFrame: {file_path}",
                "media": [file_path],
            }
        if saved_path:
            payload["saved_path"] = saved_path
        return payload

    # ------------------------------------------------------------------
    # Tool Actions (Spec §5 & §7)
    # ------------------------------------------------------------------

    def look(
        self,
        overlay: str = "auto",
        save_path: str | None = None,
        resolution: str = "low",
        *,
        _after_seq: int | None = None,
        _fresh_timeout: float = 0.45,
    ) -> dict[str, Any]:
        """Capture latest frame with ``auto`` | ``som`` | ``grid`` | ``clean`` overlay.

        ``resolution`` selects ``'low'`` (default 480p / ``screenshot_max_dim``),
        ``'high'`` (720p / ``max(1280, screenshot_max_dim)``), or ``'full'`` (1080p cap).
        When ``save_path`` is provided, saves a persistent full-resolution clean screenshot
        (or the explicitly requested ``grid``/``som`` overlay) to ``save_path`` (relative
        paths resolve under ``~/Pictures/<AgentName>/``).
        """
        has_save = save_path is not None and bool(str(save_path).strip())
        if has_save and not self.allow_interactions:
            return {
                "error": (
                    "Saving persistent screenshots via save_path is disabled in view-only mode "
                    "(allow_interactions=False)."
                ),
                "view_only": True,
            }

        err = self._ensure_session()
        if err is not None:
            return err

        mode_req = str(overlay or "auto").strip().lower()
        if mode_req not in ("auto", "som", "grid", "clean"):
            return {"error": f"Invalid overlay mode {overlay!r}; expected auto, som, grid, or clean."}

        try:
            res_tier, max_dim, _ = self._resolve_resolution(resolution)
        except ValueError as exc:
            return {"error": str(exc)}

        try:
            raw_img = self._grab_raw_image(after_seq=_after_seq, fresh_timeout=_fresh_timeout)
        except Exception as exc:
            return {"error": f"Failed to capture desktop frame: {exc}"}

        self._last_raw_thumb = self._compute_gray_thumb(raw_img)

        elements: list[OverlayElement] = []
        if mode_req in ("auto", "som"):
            try:
                elements = self._grounder.extract_active_window_elements(
                    stream_origin=self._stream_origin,
                    stream_size=self._logical_size,
                    use_backoff=(mode_req == "auto"),
                )
            except Exception as exc:
                logger.debug("AT-SPI2 grounding failed; falling back to grid: %s", exc)
                elements = []

        self._last_elements = list(elements)
        resolved_mode = (
            ("som" if len(elements) >= 3 else "grid")
            if mode_req == "auto"
            else mode_req
        )

        rendered = render_desktop_overlay(
            raw_img,
            mode=resolved_mode,
            elements=elements if resolved_mode == "som" else None,
            cursor_norm=(self._cursor_norm if self._cursor_known else None),
            max_dim=max_dim,
        )
        file_path = self._save_temp_image(rendered, "desktop_screenshot")

        persisted_path: str | None = None
        if save_path is not None and str(save_path).strip():
            try:
                # Default to clean full-res image unless caller explicitly requested grid/som.
                export_img = raw_img.convert("RGB") if mode_req in ("auto", "clean") else rendered
                persisted_path = self._save_persistent_image(export_img, str(save_path))
            except Exception as exc:
                return {"error": f"Failed to save screenshot to {save_path!r}: {exc}"}

        lw, lh = self._logical_size
        aspect_suffix = f" (aspect={lw / lh:.2f})" if lh > 0 else ""
        cursor_desc = (
            f"({self._cursor_norm[0]:.1f}, {self._cursor_norm[1]:.1f})"
            if self._cursor_known
            else "unknown"
        )
        lines = [
            (
                f"Desktop frame ({self._backend_kind}, target={self._target}, "
                f"logical_size={lw}x{lh}{aspect_suffix}, "
                f"cursor={cursor_desc}, "
                f"overlay={resolved_mode}, resolution={res_tier})"
            )
        ]
        if resolved_mode == "som" and elements:
            lines.append(f"Interactive elements ({len(elements)}):")
            for el in elements:
                cx = (el.x1 + el.x2) / 2.0
                cy = (el.y1 + el.y2) / 2.0
                lines.append(f"  [{el.id}] {el.label} @({cx:.0f}, {cy:.0f})")

        return self._format_visual_response("\n".join(lines), file_path, saved_path=persisted_path)

    def zoom(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        overlay: str = "auto",
        save_path: str | None = None,
        resolution: str = "low",
    ) -> dict[str, Any]:
        """High-resolution crop of normalized box ``(x1, y1)..(x2, y2)``.

        ``overlay`` may be ``'auto'`` (``'clean'`` when ``save_path`` is set, else ``'grid'``),
        ``'grid'``, or ``'clean'``. ``resolution`` selects target crop scaling (``'low'``: 768px;
        ``'high'``/``'full'``: 1024px). When ``save_path`` is given, saves a persistent native-res
        crop (relative paths resolve under ``~/Pictures/<AgentName>/``).
        """
        has_save = save_path is not None and bool(str(save_path).strip())
        if has_save and not self.allow_interactions:
            return {
                "error": (
                    "Saving persistent screenshots via save_path is disabled in view-only mode "
                    "(allow_interactions=False)."
                ),
                "view_only": True,
            }

        err = self._ensure_session()
        if err is not None:
            return err
        mode_req = str(overlay or "auto").strip().lower()
        if mode_req not in ("auto", "grid", "clean"):
            return {"error": f"Invalid zoom overlay mode {overlay!r}; expected auto, grid, or clean."}

        try:
            _, _, zoom_target_size = self._resolve_resolution(resolution)
        except ValueError as exc:
            return {"error": str(exc)}

        is_clean = (mode_req == "clean") or (mode_req == "auto" and has_save)

        try:
            raw_img = self._grab_raw_image()
            self._last_raw_thumb = self._compute_gray_thumb(raw_img)
            cropped = render_zoom_crop(
                raw_img,
                float(x1),
                float(y1),
                float(x2),
                float(y2),
                cursor_norm=(self._cursor_norm if self._cursor_known else None),
                target_size=zoom_target_size,
                clean=is_clean,
            )
            file_path = self._save_temp_image(cropped, "desktop_zoom")
            persisted_path: str | None = None
            if has_save:
                export_img = (
                    render_zoom_crop(
                        raw_img,
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2),
                        cursor_norm=None,
                        target_size=None,
                        clean=True,
                    )
                    if is_clean
                    else cropped
                )
                persisted_path = self._save_persistent_image(export_img, str(save_path))
        except Exception as exc:
            return {"error": f"Desktop zoom failed: {exc}"}

        mode_desc = "clean unannotated crop" if is_clean else "with global 0..1000 coordinate sub-grid"
        summary = (
            f"Zoomed region ({float(x1):.0f}, {float(y1):.0f})..({float(x2):.0f}, {float(y2):.0f}) "
            f"({mode_desc})."
        )
        return self._format_visual_response(summary, file_path, saved_path=persisted_path)

    def move(
        self,
        x: float | None = None,
        y: float | None = None,
        duration_ms: int = 150,
        points: Sequence[Sequence[float]] | None = None,
        svg_path: str | None = None,
        smooth: bool = False,
        coord_space: str = "normalized",
    ) -> dict[str, Any]:
        """Smoothly hover pointer to ``(x, y)`` or along a waypoint/spline/SVG vector path."""
        view_err = self._check_interactions_allowed()
        if view_err is not None:
            return view_err
        err = self._ensure_session()
        if err is not None:
            return err
        try:
            if points is not None or svg_path is not None:
                clamped_duration = max(50, min(MAX_DURATION_MS, int(duration_ms)))
                coerced_pts = (
                    [(float(p[0]), float(p[1])) for p in points]
                    if points is not None
                    else None
                )
                strokes = sample_drag_path(
                    points=coerced_pts,
                    svg_path=svg_path,
                    smooth=bool(smooth),
                    duration_ms=clamped_duration,
                    coord_space=coord_space,
                    logical_size=self._logical_size,
                )
                total_steps = sum(max(1, len(s) - 1) for s in strokes)
                for stroke in strokes:
                    if not stroke:
                        continue
                    if self._is_aborted():
                        return self._aborted_payload()
                    stroke_ms = max(
                        20,
                        int(round(clamped_duration * (max(1, len(stroke) - 1) / max(1, total_steps)))),
                    )
                    if self._pace_points(stroke, stroke_ms):
                        return self._aborted_payload()
                return {
                    "status": "ok",
                    "cursor": [round(self._cursor_norm[0], 1), round(self._cursor_norm[1], 1)],
                    "strokes": len(strokes),
                    "duration_ms": clamped_duration,
                }

            if x is None or y is None:
                return {"error": "Provide either ('x' and 'y'), 'points', or 'svg_path'."}

            space = coord_space.strip().lower() if isinstance(coord_space, str) else ""
            if space == "pixels":
                target_pt = logical_to_norm(
                    float(x), float(y), self._logical_size[0], self._logical_size[1]
                )
            elif space == "normalized":
                target_pt = (float(x), float(y))
            else:
                raise ValueError(
                    f"Unsupported coord_space {coord_space!r}; expected 'normalized' or 'pixels'"
                )

            clamped_duration = max(0, min(MAX_DURATION_MS, int(duration_ms)))
            pts = sample_move(
                self._cursor_norm,
                target_pt,
                duration_ms=clamped_duration,
                hz=DEFAULT_SAMPLE_HZ,
            )
            if self._pace_points(pts, clamped_duration):
                return self._aborted_payload()
            return {
                "status": "ok",
                "cursor": [round(self._cursor_norm[0], 1), round(self._cursor_norm[1], 1)],
            }
        except _DesktopSessionAbortedError:
            return self._aborted_payload()
        except Exception as exc:
            if self._is_aborted():
                return self._aborted_payload()
            return {"error": f"Desktop move failed: {exc}"}

    def click(
        self,
        x: float | None = None,
        y: float | None = None,
        element_id: int | None = None,
        button: str = "left",
        clicks: int = 1,
        modifiers: Sequence[str] | None = None,
        screenshot: bool = True,
        fast: bool = False,
    ) -> dict[str, Any]:
        """Click at normalized ``(x, y)`` or AT-SPI2 ``element_id``."""
        view_err = self._check_interactions_allowed()
        if view_err is not None:
            return view_err
        err = self._ensure_session()
        if err is not None:
            return err

        if element_id is not None:
            eid = int(element_id)
            match = next((el for el in self._last_elements if el.id == eid), None)
            if match is None:
                return {
                    "error": (
                        f"Element ID [{eid}] not found in last Desktop_look() snapshot. "
                        "Call Desktop_look() to refresh elements or pass explicit (x, y) coordinates."
                    )
                }
            target_x = (match.x1 + match.x2) / 2.0
            target_y = (match.y1 + match.y2) / 2.0
        elif x is not None and y is not None:
            target_x, target_y = clamp_norm(float(x), float(y))
        else:
            return {"error": "Provide either 'element_id' or both 'x' and 'y'."}

        try:
            btn_code = resolve_mouse_button(button)
            mod_names = normalize_modifiers(modifiers)
            mod_keysyms = [modifier_to_keysym(m) for m in mod_names]
            click_count = max(1, min(3, int(clicks)))
        except Exception as exc:
            return {"error": f"Invalid click parameters: {exc}"}

        before_thumb = self._peek_current_thumb() if screenshot else None
        pressed_mods: list[int] = []
        button_held = False
        try:
            if self._approach_pointer(target_x, target_y, duration_ms=100, fast=fast):
                return self._aborted_payload()

            for ks in mod_keysyms:
                if self._is_aborted():
                    return self._aborted_payload()
                self._key_down(ks)
                pressed_mods.append(ks)

            for i in range(click_count):
                if self._is_aborted():
                    return self._aborted_payload()
                self._button_down(btn_code)
                button_held = True
                if self._sleep_interruptible(0.02):
                    return self._aborted_payload()
                self._button_up(btn_code)
                button_held = False
                if i < click_count - 1 and self._sleep_interruptible(0.06):
                    return self._aborted_payload()
        except _DesktopSessionAbortedError:
            return self._aborted_payload()
        except (RuntimeError, PortalError, DBusError, X11FallbackError, OSError) as exc:
            if self._is_aborted():
                return self._aborted_payload()
            return {"error": f"Desktop click failed: {exc}"}
        finally:
            if button_held:
                try:
                    self._button_up(btn_code)
                except Exception:
                    pass
            for ks in reversed(pressed_mods):
                try:
                    self._key_up(ks)
                except Exception:
                    pass

        if self._is_aborted():
            return self._aborted_payload()

        if screenshot:
            return self._post_action_look(
                overlay="auto", settle_s=0.15, before_thumb=before_thumb
            )
        return {
            "status": "ok",
            "clicked": [round(target_x, 1), round(target_y, 1)],
            "button": button,
            "clicks": click_count,
        }

    def drag(
        self,
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        button: str = "left",
        duration_ms: int = 350,
        hold_start_ms: int = 60,
        hold_end_ms: int = 60,
        modifiers: Sequence[str] | None = None,
        screenshot: bool = True,
        fast: bool = False,
    ) -> dict[str, Any]:
        """Time-paced straight-line drag with start/end dwell and guaranteed release."""
        view_err = self._check_interactions_allowed()
        if view_err is not None:
            return view_err
        err = self._ensure_session()
        if err is not None:
            return err

        try:
            clamped_duration = max(0, min(MAX_DURATION_MS, int(duration_ms)))
            clamped_hold_start_ms = max(0, min(MAX_HOLD_MS, int(hold_start_ms)))
            clamped_hold_end_ms = max(0, min(MAX_HOLD_MS, int(hold_end_ms)))
            btn_code = resolve_mouse_button(button)
            mod_names = normalize_modifiers(modifiers)
            mod_keysyms = [modifier_to_keysym(m) for m in mod_names]
            sx, sy = clamp_norm(float(start_x), float(start_y))
            ex, ey = clamp_norm(float(end_x), float(end_y))
            drag_pts = sample_linear_drag((sx, sy), (ex, ey), duration_ms=clamped_duration)
        except Exception as exc:
            return {"error": f"Invalid drag parameters: {exc}"}

        before_thumb = self._peek_current_thumb() if screenshot else None
        pressed_mods: list[int] = []
        button_held = False
        try:
            if self._approach_pointer(sx, sy, duration_ms=100, fast=fast):
                return self._aborted_payload()

            for ks in mod_keysyms:
                if self._is_aborted():
                    return self._aborted_payload()
                self._key_down(ks)
                pressed_mods.append(ks)

            if self._is_aborted():
                return self._aborted_payload()
            self._button_down(btn_code)
            button_held = True

            if clamped_hold_start_ms > 0 and self._sleep_interruptible(
                clamped_hold_start_ms / 1000.0
            ):
                return self._aborted_payload()

            if self._pace_points(drag_pts[1:], clamped_duration):
                return self._aborted_payload()

            if clamped_hold_end_ms > 0 and self._sleep_interruptible(
                clamped_hold_end_ms / 1000.0
            ):
                return self._aborted_payload()
        except _DesktopSessionAbortedError:
            return self._aborted_payload()
        except (RuntimeError, PortalError, DBusError, X11FallbackError, OSError) as exc:
            if self._is_aborted():
                return self._aborted_payload()
            return {"error": f"Desktop drag failed: {exc}"}
        finally:
            if button_held:
                try:
                    self._button_up(btn_code)
                except Exception:
                    pass
            for ks in reversed(pressed_mods):
                try:
                    self._key_up(ks)
                except Exception:
                    pass

        if self._is_aborted():
            return self._aborted_payload()

        if screenshot:
            return self._post_action_look(
                overlay="auto", settle_s=0.20, before_thumb=before_thumb
            )
        return {"status": "ok", "from": [sx, sy], "to": [ex, ey], "button": button}

    def drag_path(
        self,
        points: Sequence[Sequence[float]] | None = None,
        svg_path: str | None = None,
        smooth: bool = False,
        button: str = "left",
        duration_ms: int = 600,
        modifiers: Sequence[str] | None = None,
        screenshot: bool = True,
        coord_space: str = "normalized",
        hold_start_ms: int = 20,
        hold_end_ms: int = 35,
    ) -> dict[str, Any]:
        """Time-paced waypoint polyline/spline or multi-subpath SVG ``d`` vector drag."""
        view_err = self._check_interactions_allowed()
        if view_err is not None:
            return view_err
        err = self._ensure_session()
        if err is not None:
            return err

        try:
            clamped_duration = max(100, min(10000, int(duration_ms)))
            clamped_hold_start_ms = max(0, min(2000, int(hold_start_ms)))
            clamped_hold_end_ms = max(0, min(2000, int(hold_end_ms)))
            btn_code = resolve_mouse_button(button)
            mod_names = normalize_modifiers(modifiers)
            mod_keysyms = [modifier_to_keysym(m) for m in mod_names]
            coerced_pts = (
                [(float(p[0]), float(p[1])) for p in points]
                if points is not None
                else None
            )
            strokes = sample_drag_path(
                points=coerced_pts,
                svg_path=svg_path,
                smooth=bool(smooth),
                duration_ms=clamped_duration,
                coord_space=coord_space,
                logical_size=self._logical_size,
            )
        except Exception as exc:
            return {"error": f"Invalid drag_path parameters: {exc}"}

        before_thumb = self._peek_current_thumb() if screenshot else None
        non_empty_strokes = [s for s in strokes if s]
        n_strokes = max(1, len(non_empty_strokes))
        per_stroke_approach_ms = min(60, MAX_DRAG_PATH_TOTAL_APPROACH_MS // n_strokes)
        per_stroke_dwell_sum = clamped_hold_start_ms + clamped_hold_end_ms
        if per_stroke_dwell_sum > 0 and n_strokes * per_stroke_dwell_sum > MAX_DRAG_PATH_TOTAL_DWELL_MS:
            scale = MAX_DRAG_PATH_TOTAL_DWELL_MS / float(n_strokes * per_stroke_dwell_sum)
            eff_hold_start_ms = int(round(clamped_hold_start_ms * scale))
            eff_hold_end_ms = int(round(clamped_hold_end_ms * scale))
        else:
            eff_hold_start_ms = clamped_hold_start_ms
            eff_hold_end_ms = clamped_hold_end_ms
        min_stroke_ms = min(40, max(1, clamped_duration // n_strokes))

        total_steps = sum(max(1, len(s) - 1) for s in non_empty_strokes)
        pressed_mods: list[int] = []
        try:
            for ks in mod_keysyms:
                if self._is_aborted():
                    return self._aborted_payload()
                self._key_down(ks)
                pressed_mods.append(ks)

            for stroke in non_empty_strokes:
                if self._is_aborted():
                    return self._aborted_payload()

                approach = sample_move(
                    self._cursor_norm, stroke[0], duration_ms=per_stroke_approach_ms
                )
                if self._pace_points(approach, per_stroke_approach_ms):
                    return self._aborted_payload()

                stroke_ms = max(
                    min_stroke_ms,
                    int(round(clamped_duration * (max(1, len(stroke) - 1) / max(1, total_steps)))),
                )
                button_held = False
                try:
                    if self._is_aborted():
                        return self._aborted_payload()
                    self._button_down(btn_code)
                    button_held = True
                    if eff_hold_start_ms > 0 and self._sleep_interruptible(
                        eff_hold_start_ms / 1000.0
                    ):
                        return self._aborted_payload()
                    if self._pace_points(stroke[1:], stroke_ms):
                        return self._aborted_payload()
                    if eff_hold_end_ms > 0 and self._sleep_interruptible(
                        eff_hold_end_ms / 1000.0
                    ):
                        return self._aborted_payload()
                finally:
                    if button_held:
                        try:
                            self._button_up(btn_code)
                        except Exception:
                            pass
        except _DesktopSessionAbortedError:
            return self._aborted_payload()
        except (RuntimeError, PortalError, DBusError, X11FallbackError, OSError) as exc:
            if self._is_aborted():
                return self._aborted_payload()
            return {"error": f"Desktop drag_path failed: {exc}"}
        finally:
            for ks in reversed(pressed_mods):
                try:
                    self._key_up(ks)
                except Exception:
                    pass

        if self._is_aborted():
            return self._aborted_payload()

        if screenshot:
            return self._post_action_look(
                overlay="auto", settle_s=0.30, before_thumb=before_thumb
            )
        return {"status": "ok", "strokes": len(strokes), "button": button}

    @staticmethod
    def _resolve_scroll_deltas(
        *,
        dx: int | float | None,
        dy: int | float | None,
        direction: str | None,
        steps: int | float | None,
    ) -> tuple[float, float]:
        """Resolve scroll parameters into canonical content-direction deltas.

        Canonical convention: ``dy > 0`` scrolls down (revealing lower content),
        ``dy < 0`` scrolls up, ``dx > 0`` scrolls right, ``dx < 0`` scrolls left.
        """
        if direction is not None and str(direction).strip():
            norm_dir = str(direction).strip().lower()
            if norm_dir not in SCROLL_DIRECTIONS:
                raise ValueError(
                    f"Invalid scroll direction {direction!r}; expected one of 'down', 'up', 'left', 'right'."
                )
            if steps is not None:
                mag = abs(float(steps))
            elif norm_dir in ("down", "up") and dy is not None:
                mag = abs(float(dy))
            elif norm_dir in ("left", "right") and dx is not None:
                mag = abs(float(dx))
            else:
                mag = float(DEFAULT_SCROLL_STEPS)
            if not math.isfinite(mag):
                raise ValueError(f"Scroll steps must be finite, got {mag!r}.")
            if norm_dir == "down":
                return (0.0, mag)
            if norm_dir == "up":
                return (0.0, -mag)
            if norm_dir == "right":
                return (mag, 0.0)
            return (-mag, 0.0)

        eff_dx = 0.0 if dx is None else float(dx)
        if dy is None:
            eff_dy = float(DEFAULT_SCROLL_STEPS) if eff_dx == 0.0 else 0.0
        else:
            eff_dy = float(dy)
        if not (math.isfinite(eff_dx) and math.isfinite(eff_dy)):
            raise ValueError(f"Scroll deltas must be finite, got dx={dx!r}, dy={dy!r}.")
        return (eff_dx, eff_dy)

    def scroll(
        self,
        x: float | None = None,
        y: float | None = None,
        dx: int | float | None = None,
        dy: int | float | None = None,
        smooth: bool = False,
        screenshot: bool = True,
        fast: bool = False,
        direction: str | None = None,
        steps: int | float | None = None,
    ) -> dict[str, Any]:
        """Scroll vertically/horizontally at ``(x, y)`` or current cursor.

        Canonical sign convention: ``dy > 0`` scrolls down, ``dy < 0`` scrolls up,
        ``dx > 0`` scrolls right, ``dx < 0`` scrolls left (default: down 3 steps).
        Alternatively pass semantic ``direction`` (``'down'|'up'|'left'|'right'``)
        with optional ``steps``. Automatically adapts when ``invert_scroll`` is active.
        """
        view_err = self._check_interactions_allowed()
        if view_err is not None:
            return view_err
        err = self._ensure_session()
        if err is not None:
            return err

        try:
            eff_dx, eff_dy = self._resolve_scroll_deltas(
                dx=dx, dy=dy, direction=direction, steps=steps
            )
        except Exception as exc:
            return {"error": f"Invalid scroll parameters: {exc}"}

        if smooth:
            eff_dx = max(-MAX_SCROLL_SMOOTH_DELTA, min(MAX_SCROLL_SMOOTH_DELTA, eff_dx))
            eff_dy = max(-MAX_SCROLL_SMOOTH_DELTA, min(MAX_SCROLL_SMOOTH_DELTA, eff_dy))
        else:
            eff_dx = max(-float(MAX_SCROLL_DISCRETE_STEPS), min(float(MAX_SCROLL_DISCRETE_STEPS), eff_dx))
            eff_dy = max(-float(MAX_SCROLL_DISCRETE_STEPS), min(float(MAX_SCROLL_DISCRETE_STEPS), eff_dy))

        inverted = self.invert_scroll
        emit_dx = -eff_dx if inverted else eff_dx
        emit_dy = -eff_dy if inverted else eff_dy

        before_thumb = self._peek_current_thumb() if screenshot else None
        try:
            if x is not None and y is not None:
                if self._approach_pointer(float(x), float(y), duration_ms=80, fast=fast):
                    return self._aborted_payload()

            with self._input_lock:
                if self._is_aborted():
                    raise _DesktopSessionAbortedError("Desktop session interrupted or closing")
                backend = self._backend
                if backend is None:
                    raise _DesktopSessionAbortedError("No active desktop backend")
                if smooth and hasattr(backend, "notify_pointer_axis"):
                    backend.notify_pointer_axis(float(emit_dx), float(emit_dy), finish=True)
                else:
                    if int(round(emit_dy)) != 0:
                        backend.notify_pointer_axis_discrete(AXIS_VERTICAL, int(round(emit_dy)))
                    if int(round(emit_dx)) != 0:
                        backend.notify_pointer_axis_discrete(AXIS_HORIZONTAL, int(round(emit_dx)))
        except _DesktopSessionAbortedError:
            return self._aborted_payload()
        except Exception as exc:
            if self._is_aborted():
                return self._aborted_payload()
            return {"error": f"Desktop scroll failed: {exc}"}

        if screenshot:
            return self._post_action_look(
                overlay="auto", settle_s=0.12, before_thumb=before_thumb
            )
        return {"status": "ok", "dx": eff_dx, "dy": eff_dy, "inverted": inverted}

    def type_text(
        self,
        text: str,
        paste: bool = False,
        submit: bool = False,
        interval_ms: int = 3,
        screenshot: bool = True,
    ) -> dict[str, Any]:
        """Type Unicode text via keysyms or portal clipboard paste."""
        view_err = self._check_interactions_allowed()
        if view_err is not None:
            return view_err
        err = self._ensure_session()
        if err is not None:
            return err
        if not isinstance(text, str):
            return {"error": "Parameter 'text' must be a string."}
        if len(text) > MAX_TYPE_TEXT_LEN:
            return {
                "error": (
                    f"Text length ({len(text)}) exceeds maximum allowed "
                    f"({MAX_TYPE_TEXT_LEN} characters)."
                )
            }

        before_thumb = self._peek_current_thumb() if screenshot else None
        used_paste = False
        should_paste = bool(paste) or (len(text) > 40 and self._clipboard_enabled)
        backend_for_paste = self._backend
        if should_paste and backend_for_paste is not None and hasattr(backend_for_paste, "set_clipboard_text"):
            try:
                if backend_for_paste.set_clipboard_text(text):
                    paste_res = self.press_key("Ctrl+v", screenshot=False)
                    if paste_res.get("interrupted") or paste_res.get("stopped"):
                        return paste_res
                    if "error" not in paste_res:
                        used_paste = True
            except Exception:
                used_paste = False

        if not used_paste:
            try:
                keysyms = text_to_keysyms(text)
            except Exception as exc:
                return {"error": f"Failed to encode text keysyms: {exc}"}

            clamped_interval_ms = max(0, min(MAX_TYPE_INTERVAL_MS, int(interval_ms)))
            delay_s = clamped_interval_ms / 1000.0
            prev_ks: int | None = None
            try:
                for idx, ks in enumerate(keysyms):
                    if self._is_aborted():
                        return self._aborted_payload()
                    if idx > 0:
                        gap_s = (
                            max(delay_s, REPEATED_KEY_MIN_INTERVAL_S)
                            if ks == prev_ks
                            else delay_s
                        )
                        if gap_s > 0 and self._sleep_interruptible(gap_s):
                            return self._aborted_payload()
                    held = False
                    try:
                        self._key_down(ks)
                        held = True
                        self._key_up(ks)
                        held = False
                    finally:
                        if held:
                            try:
                                self._key_up(ks)
                            except Exception:
                                pass
                    prev_ks = ks
            except _DesktopSessionAbortedError:
                return self._aborted_payload()
            except (RuntimeError, PortalError, DBusError, X11FallbackError, OSError) as exc:
                if self._is_aborted():
                    return self._aborted_payload()
                return {"error": f"Desktop type failed: {exc}"}

        if submit:
            ret_res = self.press_key("Return", screenshot=False)
            if ret_res.get("interrupted") or ret_res.get("stopped"):
                return ret_res
            if "error" in ret_res:
                return ret_res

        if self._is_aborted():
            return self._aborted_payload()

        if screenshot:
            return self._post_action_look(
                overlay="auto", settle_s=0.12, before_thumb=before_thumb
            )
        return {"status": "ok", "chars": len(text), "paste": used_paste, "submit": submit}

    def press_key(
        self,
        combo: str,
        hold_ms: int = 0,
        screenshot: bool = True,
    ) -> dict[str, Any]:
        """Send a key or modifier chord (e.g. ``'Ctrl+Shift+P'``, ``'Return'``)."""
        view_err = self._check_interactions_allowed()
        if view_err is not None:
            return view_err
        err = self._ensure_session()
        if err is not None:
            return err

        try:
            parsed = parse_key_combo(combo)
            clamped_hold_ms = max(0, min(MAX_HOLD_MS, int(hold_ms)))
        except Exception as exc:
            return {"error": f"Invalid key combo {combo!r}: {exc}"}

        before_thumb = self._peek_current_thumb() if screenshot else None
        pressed: list[int] = []
        try:
            for mod_ks in parsed.modifiers:
                if self._is_aborted():
                    return self._aborted_payload()
                self._key_down(mod_ks)
                pressed.append(mod_ks)

            if self._is_aborted():
                return self._aborted_payload()
            self._key_down(parsed.key)
            pressed.append(parsed.key)

            if clamped_hold_ms > 0 and self._sleep_interruptible(clamped_hold_ms / 1000.0):
                return self._aborted_payload()
        except _DesktopSessionAbortedError:
            return self._aborted_payload()
        except (RuntimeError, PortalError, DBusError, X11FallbackError, OSError) as exc:
            if self._is_aborted():
                return self._aborted_payload()
            return {"error": f"Desktop press_key failed: {exc}"}
        finally:
            for ks in reversed(pressed):
                try:
                    self._key_up(ks)
                except Exception:
                    pass

        if self._is_aborted():
            return self._aborted_payload()

        if screenshot:
            return self._post_action_look(
                overlay="auto", settle_s=0.15, before_thumb=before_thumb
            )
        return {"status": "ok", "combo": combo}

    def act(
        self,
        actions: Sequence[Mapping[str, Any]],
        screenshot: bool = True,
        overlay: str = "auto",
        resolution: str = "low",
        fast: bool = True,
        settle_ms: int | None = None,
        stop_on_error: bool = True,
    ) -> dict[str, Any]:
        """Execute a clustered sequence of desktop actions and capture one settled frame."""
        view_err = self._check_interactions_allowed()
        if view_err is not None:
            return view_err

        if not isinstance(actions, (list, tuple)) or len(actions) == 0:
            return {"error": "Parameter 'actions' must be a non-empty list of action objects."}
        if len(actions) > MAX_BATCH_ACTIONS:
            return {
                "error": (
                    f"Action sequence too long ({len(actions)} steps); "
                    f"maximum is {MAX_BATCH_ACTIONS} steps per Desktop_act call."
                )
            }

        mode_req = str(overlay or "auto").strip().lower()
        if mode_req not in ("auto", "som", "grid", "clean"):
            return {"error": f"Invalid overlay mode {overlay!r}; expected auto, som, grid, or clean."}

        try:
            self._resolve_resolution(resolution)
        except ValueError as exc:
            return {"error": str(exc)}

        parsed_settle_s: float | None = None
        if settle_ms is not None:
            try:
                parsed_settle_s = max(0.0, min(float(MAX_WAIT_MS), float(settle_ms))) / 1000.0
            except (TypeError, ValueError):
                return {"error": f"Invalid settle_ms value {settle_ms!r}; expected integer milliseconds."}

        err = self._ensure_session()
        if err is not None:
            return err

        before_thumb = self._peek_current_thumb()
        total_steps = len(actions)
        completed_steps = 0
        last_action_name = ""
        collected_errors: list[dict[str, Any]] = []

        for idx, raw_step in enumerate(actions):
            if self._is_aborted():
                self._release_all_held_inputs()
                return self._aborted_payload()

            if not isinstance(raw_step, Mapping):
                step_err = f"Step {idx} must be an object, got {type(raw_step).__name__}."
                action_name = "invalid"
                step_res: dict[str, Any] = {"error": step_err}
            else:
                action_name = str(raw_step.get("action") or "").strip().lower()
                if last_action_name == "click" and action_name in ("key", "type"):
                    if self._sleep_interruptible(ACT_CLICK_FOCUS_SETTLE_S):
                        self._release_all_held_inputs()
                        return self._aborted_payload()
                try:
                    step_res = self._execute_batch_step(raw_step, action_name, fast=bool(fast))
                except _DesktopSessionAbortedError:
                    self._release_all_held_inputs()
                    return self._aborted_payload()
                except Exception as exc:
                    if self._is_aborted():
                        self._release_all_held_inputs()
                        return self._aborted_payload()
                    step_res = {"error": f"Desktop action {action_name!r} failed: {exc}"}

            if isinstance(step_res, dict) and (step_res.get("interrupted") or step_res.get("stopped")):
                self._release_all_held_inputs()
                return step_res

            if isinstance(step_res, dict) and "error" in step_res:
                step_err_text = str(step_res["error"])
                if stop_on_error:
                    err_payload: dict[str, Any] = {
                        "error": f"Action batch failed at step {idx} ({action_name}): {step_err_text}",
                        "completed_steps": completed_steps,
                        "total_steps": total_steps,
                        "failed_step_index": idx,
                        "step_error": step_err_text,
                    }
                    if screenshot and not (self._interrupt_event.is_set() or self._interrupted_by_user):
                        fail_frame = self._post_action_look(
                            overlay=mode_req,
                            settle_s=0.10,
                            resolution=resolution,
                            before_thumb=before_thumb,
                            check_change=False,
                        )
                        if isinstance(fail_frame, dict) and not fail_frame.get("interrupted") and "error" not in fail_frame:
                            changed, diff_fraction = self._screen_diff_metrics(
                                before_thumb, self._last_raw_thumb
                            )
                            err_payload["screen_changed"] = changed
                            err_payload["screen_diff_fraction"] = diff_fraction
                            if "media" in fail_frame:
                                err_payload["media"] = fail_frame["media"]
                            err_payload["result"] = (
                                f"{err_payload['error']}\n{fail_frame.get('result', '')}"
                            )
                    return err_payload

                collected_errors.append(
                    {"step": idx, "action": action_name, "error": step_err_text}
                )
                continue

            completed_steps += 1
            last_action_name = action_name

        if self._is_aborted():
            self._release_all_held_inputs()
            return self._aborted_payload()

        if not screenshot:
            resp: dict[str, Any] = {
                "status": "ok" if not collected_errors else "partial_error",
                "completed_steps": completed_steps,
                "total_steps": total_steps,
                "cursor": [round(self._cursor_norm[0], 1), round(self._cursor_norm[1], 1)],
            }
            if collected_errors:
                first_err = collected_errors[0]
                resp["failed_step_index"] = first_err["step"]
                resp["errors"] = collected_errors
                resp["error"] = (
                    f"{len(collected_errors)} step(s) failed; first at step "
                    f"{first_err['step']} ({first_err['action']}): {first_err['error']}"
                )
            return resp

        if parsed_settle_s is not None:
            settle_s = parsed_settle_s
        elif last_action_name == "wait":
            settle_s = 0.0
        elif last_action_name == "drag":
            settle_s = 0.20
        elif last_action_name in ("click", "key"):
            settle_s = 0.15
        elif last_action_name == "move":
            settle_s = 0.08
        else:
            settle_s = 0.12

        frame_res = self._post_action_look(
            overlay=mode_req,
            settle_s=settle_s,
            resolution=resolution,
            before_thumb=before_thumb,
        )
        if frame_res.get("interrupted"):
            return frame_res
        if "error" in frame_res:
            frame_res["completed_steps"] = completed_steps
            frame_res["total_steps"] = total_steps
            return frame_res

        changed = frame_res.get("screen_changed")
        diff_fraction = frame_res.get("screen_diff_fraction")
        if changed is None and before_thumb is not None:
            changed, diff_fraction = self._screen_diff_metrics(
                before_thumb, self._last_raw_thumb
            )

        header_lines: list[str] = [f"Executed {completed_steps}/{total_steps} desktop action(s)."]
        if collected_errors:
            first_err = collected_errors[0]
            err_summary = (
                f"{len(collected_errors)} step(s) failed; first at step "
                f"{first_err['step']} ({first_err['action']}): {first_err['error']}"
            )
            header_lines.append(f"Errors: {err_summary}")
            frame_res["error"] = err_summary
            frame_res["failed_step_index"] = first_err["step"]
            frame_res["errors"] = collected_errors

        frame_res["completed_steps"] = completed_steps
        frame_res["total_steps"] = total_steps
        frame_res["screen_changed"] = changed
        frame_res["screen_diff_fraction"] = diff_fraction
        body = frame_res.get("result", "")
        if changed is False and SCREEN_UNCHANGED_NOTE not in body:
            header_lines.insert(0, SCREEN_UNCHANGED_NOTE)
        frame_res["result"] = "\n".join(header_lines) + "\n" + body
        return frame_res

    def _execute_batch_step(
        self,
        step: Mapping[str, Any],
        action_name: str,
        *,
        fast: bool,
    ) -> dict[str, Any]:
        """Dispatch a single step inside ``act()`` with ``screenshot=False``."""
        if action_name == "click":
            return self.click(
                x=step.get("x"),
                y=step.get("y"),
                element_id=step.get("element_id"),
                button=step.get("button") or "left",
                clicks=1 if step.get("clicks") is None else step.get("clicks"),
                modifiers=step.get("modifiers"),
                screenshot=False,
                fast=fast,
            )
        if action_name == "type":
            if step.get("text") is None:
                return {"error": "Missing required parameter 'text' for action 'type'."}
            try:
                interval_ms = 3 if step.get("interval_ms") is None else int(step.get("interval_ms"))
            except (TypeError, ValueError):
                return {"error": f"Invalid interval_ms {step.get('interval_ms')!r}."}
            return self.type_text(
                text=str(step["text"]),
                paste=bool(step.get("paste")),
                submit=bool(step.get("submit")),
                interval_ms=interval_ms,
                screenshot=False,
            )
        if action_name == "key":
            combo = step.get("combo")
            if not combo:
                return {"error": "Missing required parameter 'combo' for action 'key'."}
            try:
                hold_ms = 0 if step.get("hold_ms") is None else int(step.get("hold_ms"))
            except (TypeError, ValueError):
                return {"error": f"Invalid hold_ms {step.get('hold_ms')!r}."}
            return self.press_key(
                combo=str(combo),
                hold_ms=hold_ms,
                screenshot=False,
            )
        if action_name == "scroll":
            return self.scroll(
                x=step.get("x"),
                y=step.get("y"),
                dx=step.get("dx"),
                dy=step.get("dy"),
                direction=step.get("direction"),
                steps=step.get("steps"),
                smooth=bool(step.get("smooth")),
                screenshot=False,
                fast=fast,
            )
        if action_name == "move":
            points = step.get("points")
            svg_path = step.get("svg_path")
            x = step.get("x")
            y = step.get("y")
            if points is None and svg_path is None and (x is None or y is None):
                return {"error": "Action 'move' requires ('x' and 'y'), 'points', or 'svg_path'."}
            raw_dur = step.get("duration_ms")
            if raw_dur is None:
                dur = 600 if (points is not None or svg_path is not None) else (0 if fast else 150)
            else:
                try:
                    dur = int(raw_dur)
                except (TypeError, ValueError):
                    return {"error": f"Invalid duration_ms {raw_dur!r}."}
            return self.move(
                x=x,
                y=y,
                duration_ms=dur,
                points=points,
                svg_path=svg_path,
                smooth=bool(step.get("smooth")),
                coord_space=step.get("coord_space", "normalized"),
            )
        if action_name == "drag":
            sx = step.get("start_x")
            sy = step.get("start_y")
            ex = step.get("end_x")
            ey = step.get("end_y")
            if None in (sx, sy, ex, ey):
                return {
                    "error": "Action 'drag' requires start_x, start_y, end_x, and end_y."
                }
            try:
                dur = 350 if step.get("duration_ms") is None else int(step.get("duration_ms"))
                hold_start = 60 if step.get("hold_start_ms") is None else int(step.get("hold_start_ms"))
                hold_end = 60 if step.get("hold_end_ms") is None else int(step.get("hold_end_ms"))
            except (TypeError, ValueError) as exc:
                return {"error": f"Invalid drag timing parameter: {exc}"}
            return self.drag(
                sx,
                sy,
                ex,
                ey,
                button=step.get("button") or "left",
                duration_ms=dur,
                hold_start_ms=hold_start,
                hold_end_ms=hold_end,
                modifiers=step.get("modifiers"),
                screenshot=False,
                fast=fast,
            )
        if action_name == "wait":
            raw_ms = step.get("ms", 0)
            if raw_ms is None:
                raw_ms = 0
            try:
                clamped_ms = min(MAX_WAIT_MS, max(0, int(round(float(raw_ms)))))
            except (TypeError, ValueError):
                return {"error": f"Invalid wait duration ms={raw_ms!r}."}
            if clamped_ms > 0 and self._sleep_interruptible(clamped_ms / 1000.0):
                return self._aborted_payload()
            return {"status": "ok", "waited_ms": clamped_ms}

        return {
            "error": (
                f"Unknown action {action_name!r}; expected one of: "
                "click, type, key, scroll, move, drag, wait."
            )
        }

    def list_windows(self) -> dict[str, Any]:
        """List open desktop windows via AT-SPI2 (best-effort, read-only)."""
        try:
            windows = self._grounder.list_open_windows()
        except Exception as exc:
            return {"windows": [], "available": False, "message": f"AT-SPI2 unavailable: {exc}"}

        if not windows:
            available = False
            try:
                available = bool(self._grounder.is_available())
            except Exception:
                available = False
            return {
                "windows": [],
                "available": available,
                "message": (
                    "No open windows reported."
                    if available
                    else "AT-SPI2 accessibility bus is unavailable in this environment."
                ),
            }

        return {
            "available": True,
            "windows": [
                {
                    "app_name": w.app_name,
                    "title": w.title,
                    "active": w.active,
                    "role": w.role,
                }
                for w in windows
            ],
        }
