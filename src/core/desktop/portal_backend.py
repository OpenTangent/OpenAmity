"""XDG Desktop Portal backend for RemoteDesktop v2, ScreenCast v5, Clipboard & GlobalShortcuts.

Uses the pure-Python stdlib ``DBusClient`` (``src/core/desktop/dbus_client.py``)
instead of ``PySide6.QtDBus`` because PySide6 6.11's Shiboken6 bindings cannot
unpack received ``QDBusArgument`` containers (``a{sv}``, ``a(ua{sv})``) or
reliably marshal explicit ``uint32`` / ``a(sa{sv})`` structures, and because a
transient ``gdbus`` CLI subprocess cannot hold a persistent XDG Portal
``Session`` (which is bound to the caller's unique D-Bus bus name).

Works identically in both ``.venv`` and ``org.kde.Platform//6.11`` Flatpak with
zero external dependencies (no ``gi``/``PyGObject``, ``dbus-python``, or ``libei``).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import select
import sys
import threading
import time
import uuid
from typing import Any, Callable, Mapping, Protocol, Sequence

from .dbus_client import (
    DBusClient,
    DBusError,
    DBusMessage,
    DBusObjectPath,
    DBusVariant,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# XDG Portal D-Bus constants
# ---------------------------------------------------------------------------

PORTAL_BUS_NAME = "org.freedesktop.portal.Desktop"
PORTAL_OBJECT_PATH = "/org/freedesktop/portal/desktop"

IFACE_REMOTE_DESKTOP = "org.freedesktop.portal.RemoteDesktop"
IFACE_SCREENCAST = "org.freedesktop.portal.ScreenCast"
IFACE_CLIPBOARD = "org.freedesktop.portal.Clipboard"
IFACE_GLOBAL_SHORTCUTS = "org.freedesktop.portal.GlobalShortcuts"
IFACE_HOST_REGISTRY = "org.freedesktop.host.portal.Registry"
DEFAULT_HOST_APP_IDS: tuple[str, ...] = (
    "com.openamity.OpenAmity",
    "com.openamity.OpenAmity.Devel",
)
IFACE_REQUEST = "org.freedesktop.portal.Request"
IFACE_SESSION = "org.freedesktop.portal.Session"

# Device bitmasks (RemoteDesktop)
DEVICE_KEYBOARD = 1
DEVICE_POINTER = 2
DEVICES_KEYBOARD_POINTER = DEVICE_KEYBOARD | DEVICE_POINTER  # 3

# Source bitmasks (ScreenCast)
SOURCE_MONITOR = 1
SOURCE_WINDOW = 2
SOURCE_VIRTUAL = 4

TARGET_SOURCE_TYPES: dict[str, int] = {
    "monitor": SOURCE_MONITOR,
    "window": SOURCE_WINDOW,
    "virtual": SOURCE_VIRTUAL,
}

# Cursor modes (ScreenCast)
CURSOR_HIDDEN = 1
CURSOR_EMBEDDED = 2
CURSOR_METADATA = 4

# Persist modes (RemoteDesktop.SelectDevices)
PERSIST_NONE = 0
PERSIST_TRANSIENT = 1
PERSIST_REVOKE = 2

# Axis identifiers (RemoteDesktop.NotifyPointerAxisDiscrete)
AXIS_VERTICAL = 0
AXIS_HORIZONTAL = 1

# Request::Response codes
RESPONSE_SUCCESS = 0
RESPONSE_CANCELLED = 1
RESPONSE_OTHER = 2

DEFAULT_CLIPBOARD_WRITE_TIMEOUT_S = 2.0
MAX_PORTAL_AXIS_DISCRETE_STEPS = 1000


class PortalError(RuntimeError):
    """Raised when an XDG Desktop Portal call fails."""


class PortalCancelledError(PortalError):
    """Raised when the user cancels the XDG Desktop Portal permission dialog."""


class DBusClientProtocol(Protocol):
    """Minimal D-Bus client interface required by portal backends."""

    unique_name: str

    def call(
        self,
        destination: str,
        path: str,
        interface: str,
        member: str,
        signature: str = "",
        args: Sequence[Any] = (),
        *,
        timeout: float = 15.0,
    ) -> list[Any]: ...

    def add_signal_handler(
        self,
        callback: Callable[[DBusMessage], None],
        *,
        sender: str | None = None,
        interface: str | None = None,
        member: str | None = None,
        path: str | None = None,
    ) -> int: ...

    def remove_signal_handler(self, sub_id: int) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class StreamInfo:
    """Metadata for a single PipeWire stream returned by RemoteDesktop.Start."""

    node_id: int
    size: tuple[int, int]
    logical_size: tuple[int, int]
    position: tuple[int, int] = (0, 0)
    source_type: int = SOURCE_MONITOR


@dataclass(frozen=True)
class PortalSessionInfo:
    """Active combined RemoteDesktop + ScreenCast session state."""

    session_handle: str
    devices: int
    streams: tuple[StreamInfo, ...]
    clipboard_enabled: bool
    restore_token: str | None
    pipewire_fd: int

    @property
    def primary_stream(self) -> StreamInfo:
        """Return the primary (first) stream in the session."""
        if not self.streams:
            raise PortalError("Portal session has no active streams")
        return self.streams[0]


def _new_token(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _sender_token(unique_name: str) -> str:
    return unique_name.lstrip(":").replace(".", "_")


def _predict_request_path(unique_name: str, handle_token: str) -> str:
    return f"/org/freedesktop/portal/desktop/request/{_sender_token(unique_name)}/{handle_token}"


def _as_int_pair(raw: Any, default: tuple[int, int] = (0, 0)) -> tuple[int, int]:
    if isinstance(raw, (tuple, list)) and len(raw) >= 2:
        return (int(raw[0]), int(raw[1]))
    return default


def _parse_streams(raw_streams: Any) -> tuple[StreamInfo, ...]:
    if not raw_streams:
        return ()
    streams: list[StreamInfo] = []
    for entry in raw_streams:
        if not isinstance(entry, (tuple, list)) or len(entry) < 2:
            continue
        node_id = int(entry[0])
        props_raw = entry[1] if isinstance(entry[1], Mapping) else {}
        props = {
            k: (v.value if isinstance(v, DBusVariant) else v)
            for k, v in props_raw.items()
        }
        size = _as_int_pair(props.get("size"), (0, 0))
        logical_raw = props.get("logical_size")
        logical_size = _as_int_pair(logical_raw, size) if logical_raw is not None else size
        if logical_size[0] <= 0 or logical_size[1] <= 0:
            logical_size = size
        position = _as_int_pair(props.get("position"), (0, 0))
        source_type = int(props.get("source_type", SOURCE_MONITOR))
        streams.append(
            StreamInfo(
                node_id=node_id,
                size=size,
                logical_size=logical_size,
                position=position,
                source_type=source_type,
            )
        )
    return tuple(streams)


def _portal_request(
    bus: DBusClientProtocol,
    interface: str,
    member: str,
    signature: str,
    args: Sequence[Any],
    handle_token: str,
    *,
    timeout: float,
) -> tuple[int, dict[str, Any]]:
    """Invoke a portal Request-returning method and wait for ``Request::Response``."""
    predicted_path = _predict_request_path(bus.unique_name, handle_token)
    actual_path_holder: list[str] = [predicted_path]
    result_holder: list[tuple[int, dict[str, Any]]] = []
    ev = threading.Event()
    lock = threading.Lock()

    def _on_response(msg: DBusMessage) -> None:
        with lock:
            target = actual_path_holder[0]
            if msg.path != target and msg.path != predicted_path:
                return
            if result_holder:
                return
            code = int(msg.body[0]) if msg.body else RESPONSE_OTHER
            results = dict(msg.body[1]) if len(msg.body) > 1 and isinstance(msg.body[1], Mapping) else {}
            result_holder.append((code, results))
            ev.set()

    sub_id = bus.add_signal_handler(
        _on_response,
        sender=PORTAL_BUS_NAME,
        interface=IFACE_REQUEST,
        member="Response",
    )
    try:
        reply = bus.call(
            PORTAL_BUS_NAME,
            PORTAL_OBJECT_PATH,
            interface,
            member,
            signature,
            args,
            timeout=min(timeout, 30.0),
        )
        if reply:
            ret_obj = reply[0]
            ret_path = ret_obj.path if isinstance(ret_obj, DBusObjectPath) else str(ret_obj)
            with lock:
                actual_path_holder[0] = ret_path
        if not ev.wait(timeout=timeout):
            raise TimeoutError(f"Timed out waiting for {interface}.{member} Request::Response")
        return result_holder[0]
    finally:
        bus.remove_signal_handler(sub_id)


# ---------------------------------------------------------------------------
# Combined RemoteDesktop + ScreenCast backend
# ---------------------------------------------------------------------------


class PortalDesktopBackend:
    """Combined ``RemoteDesktop`` v2 + ``ScreenCast`` v5 + ``Clipboard`` portal backend."""

    def __init__(
        self,
        *,
        dbus_client: DBusClientProtocol | None = None,
        on_restore_token: Callable[[str], None] | None = None,
        on_user_interrupt: Callable[[str], None] | None = None,
        request_timeout: float = 120.0,
    ) -> None:
        self._owns_bus = dbus_client is None
        self._bus: DBusClientProtocol | None = dbus_client
        self._on_restore_token = on_restore_token
        self._on_user_interrupt = on_user_interrupt
        self._request_timeout = request_timeout
        self._clipboard_write_timeout = DEFAULT_CLIPBOARD_WRITE_TIMEOUT_S

        self._session_info: PortalSessionInfo | None = None
        self._session_closed_sub: int | None = None
        self._clipboard_sub: int | None = None
        self._pending_clipboard_text: str = ""
        self._active = False
        self._lock = threading.Lock()

    @property
    def is_active(self) -> bool:
        return self._active and self._session_info is not None

    @property
    def session_info(self) -> PortalSessionInfo | None:
        return self._session_info

    def _ensure_bus(self) -> DBusClientProtocol:
        if self._bus is None:
            self._bus = DBusClient.session_bus()
            self._owns_bus = True
        return self._bus

    def start(
        self,
        *,
        target: str = "monitor",
        persist_session: bool = True,
        restore_token: str | None = None,
        parent_window: str = "",
        enable_clipboard: bool = True,
    ) -> PortalSessionInfo:
        """Open a combined RemoteDesktop + ScreenCast portal session."""
        if target not in TARGET_SOURCE_TYPES:
            raise ValueError(
                f"Invalid portal target {target!r}; expected one of {sorted(TARGET_SOURCE_TYPES)}"
            )
        if self.is_active:
            self.close()

        bus = self._ensure_bus()
        source_types = TARGET_SOURCE_TYPES[target]

        # 1. RemoteDesktop.CreateSession
        create_token = _new_token("amity_create")
        sess_token = _new_token("amity_sess")
        code, res = _portal_request(
            bus,
            IFACE_REMOTE_DESKTOP,
            "CreateSession",
            "a{sv}",
            [
                {
                    "handle_token": DBusVariant("s", create_token),
                    "session_handle_token": DBusVariant("s", sess_token),
                }
            ],
            create_token,
            timeout=self._request_timeout,
        )
        if code == RESPONSE_CANCELLED:
            raise PortalCancelledError("User cancelled RemoteDesktop.CreateSession")
        if code != RESPONSE_SUCCESS:
            raise PortalError(f"RemoteDesktop.CreateSession failed with response={code}")

        session_handle_raw = res.get("session_handle")
        if not session_handle_raw:
            raise PortalError("RemoteDesktop.CreateSession did not return session_handle")
        session_handle = (
            session_handle_raw.path
            if isinstance(session_handle_raw, DBusObjectPath)
            else str(session_handle_raw)
        )
        session_obj = DBusObjectPath(session_handle)

        # Subscribe to Session.Closed immediately so OS "Stop Sharing" is never missed.
        self._session_closed_sub = bus.add_signal_handler(
            self._handle_session_closed,
            sender=PORTAL_BUS_NAME,
            interface=IFACE_SESSION,
            member="Closed",
            path=session_handle,
        )

        pw_fd: int | None = None
        try:
            # 2. RemoteDesktop.SelectDevices
            # Critical portal rule: persist_mode & restore_token ONLY here!
            dev_token = _new_token("amity_dev")
            dev_opts: dict[str, Any] = {
                "handle_token": DBusVariant("s", dev_token),
                "types": DBusVariant("u", DEVICES_KEYBOARD_POINTER),
                "persist_mode": DBusVariant(
                    "u", PERSIST_REVOKE if persist_session else PERSIST_NONE
                ),
            }
            if persist_session and restore_token:
                dev_opts["restore_token"] = DBusVariant("s", str(restore_token))

            code, _ = _portal_request(
                bus,
                IFACE_REMOTE_DESKTOP,
                "SelectDevices",
                "oa{sv}",
                [session_obj, dev_opts],
                dev_token,
                timeout=self._request_timeout,
            )
            if code == RESPONSE_CANCELLED:
                raise PortalCancelledError("User cancelled RemoteDesktop.SelectDevices")
            if code != RESPONSE_SUCCESS:
                raise PortalError(f"RemoteDesktop.SelectDevices failed with response={code}")

            # 3. ScreenCast.SelectSources (NEVER pass persist_mode or restore_token here)
            src_token = _new_token("amity_src")
            src_opts: dict[str, Any] = {
                "handle_token": DBusVariant("s", src_token),
                "types": DBusVariant("u", source_types),
                "multiple": DBusVariant("b", False),
                "cursor_mode": DBusVariant("u", CURSOR_EMBEDDED),
            }
            code, _ = _portal_request(
                bus,
                IFACE_SCREENCAST,
                "SelectSources",
                "oa{sv}",
                [session_obj, src_opts],
                src_token,
                timeout=self._request_timeout,
            )
            if code == RESPONSE_CANCELLED:
                raise PortalCancelledError("User cancelled ScreenCast.SelectSources")
            if code != RESPONSE_SUCCESS:
                raise PortalError(f"ScreenCast.SelectSources failed with response={code}")

            # 4. Optional Clipboard.RequestClipboard (best-effort)
            if enable_clipboard:
                try:
                    bus.call(
                        PORTAL_BUS_NAME,
                        PORTAL_OBJECT_PATH,
                        IFACE_CLIPBOARD,
                        "RequestClipboard",
                        "oa{sv}",
                        [session_obj, {}],
                        timeout=5.0,
                    )
                except Exception as exc:
                    logger.debug("Clipboard.RequestClipboard unavailable/ignored: %s", exc)

            # 5. RemoteDesktop.Start
            start_token = _new_token("amity_start")
            code, start_res = _portal_request(
                bus,
                IFACE_REMOTE_DESKTOP,
                "Start",
                "osa{sv}",
                [
                    session_obj,
                    parent_window,
                    {"handle_token": DBusVariant("s", start_token)},
                ],
                start_token,
                timeout=self._request_timeout,
            )
            if code == RESPONSE_CANCELLED:
                raise PortalCancelledError("User cancelled RemoteDesktop.Start")
            if code != RESPONSE_SUCCESS:
                raise PortalError(f"RemoteDesktop.Start failed with response={code}")

            devices = int(start_res.get("devices", 0))
            streams = _parse_streams(start_res.get("streams"))
            if not streams:
                raise PortalError("RemoteDesktop.Start succeeded but returned no PipeWire streams")
            clipboard_enabled = bool(start_res.get("clipboard_enabled", False))
            new_token_raw = start_res.get("restore_token")
            new_restore_token = str(new_token_raw) if new_token_raw else None

            # Single-use token rotation: notify caller immediately on Start() success.
            if new_restore_token and self._on_restore_token is not None:
                try:
                    self._on_restore_token(new_restore_token)
                except Exception:
                    logger.exception("on_restore_token callback failed")

            # 6. ScreenCast.OpenPipeWireRemote -> integer fd
            pw_reply = bus.call(
                PORTAL_BUS_NAME,
                PORTAL_OBJECT_PATH,
                IFACE_SCREENCAST,
                "OpenPipeWireRemote",
                "oa{sv}",
                [session_obj, {}],
                timeout=10.0,
            )
            if not pw_reply:
                raise PortalError("ScreenCast.OpenPipeWireRemote returned no file descriptor")
            pw_fd = int(pw_reply[0])

            if clipboard_enabled:
                self._clipboard_sub = bus.add_signal_handler(
                    self._handle_selection_transfer,
                    sender=PORTAL_BUS_NAME,
                    interface=IFACE_CLIPBOARD,
                    member="SelectionTransfer",
                    path=PORTAL_OBJECT_PATH,
                )

            info = PortalSessionInfo(
                session_handle=session_handle,
                devices=devices,
                streams=streams,
                clipboard_enabled=clipboard_enabled,
                restore_token=new_restore_token,
                pipewire_fd=pw_fd,
            )
            self._session_info = info
            self._active = True
            return info
        except Exception:
            if pw_fd is not None and self._session_info is None and pw_fd >= 3:
                try:
                    os.close(pw_fd)
                except OSError:
                    pass
            self._cleanup_session_handles(session_handle)
            raise

    def _handle_session_closed(self, msg: DBusMessage) -> None:
        if not self._active:
            return
        self._active = False
        if self._on_user_interrupt is not None:
            try:
                self._on_user_interrupt("portal_session_closed")
            except Exception:
                logger.exception("on_user_interrupt callback failed on Session.Closed")

    def _handle_selection_transfer(self, msg: DBusMessage) -> None:
        info = self._session_info
        bus = self._bus
        if not self._active or info is None or bus is None or len(msg.body) < 3:
            return
        sess = msg.body[0]
        sess_path = sess.path if isinstance(sess, DBusObjectPath) else str(sess)
        if sess_path != info.session_handle:
            return
        serial = int(msg.body[2])
        success = False
        try:
            reply = bus.call(
                PORTAL_BUS_NAME,
                PORTAL_OBJECT_PATH,
                IFACE_CLIPBOARD,
                "SelectionWrite",
                "ou",
                [DBusObjectPath(info.session_handle), serial],
                timeout=5.0,
            )
            if reply:
                fd = int(reply[0])
                try:
                    try:
                        os.set_blocking(fd, False)
                    except OSError:
                        pass
                    data = self._pending_clipboard_text.encode("utf-8")
                    view = memoryview(data)
                    deadline = time.monotonic() + max(0.05, float(self._clipboard_write_timeout))
                    write_ok = True
                    while len(view) > 0:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            write_ok = False
                            break
                        _, writable, _ = select.select([], [fd], [], remaining)
                        if not writable:
                            write_ok = False
                            break
                        try:
                            written = os.write(fd, view)
                        except BlockingIOError:
                            continue
                        if written <= 0:
                            write_ok = False
                            break
                        view = view[written:]
                    success = write_ok
                finally:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        except Exception:
            success = False
        try:
            bus.call(
                PORTAL_BUS_NAME,
                PORTAL_OBJECT_PATH,
                IFACE_CLIPBOARD,
                "SelectionWriteDone",
                "oub",
                [DBusObjectPath(info.session_handle), serial, success],
                timeout=5.0,
            )
        except Exception:
            pass

    def _require_active(self) -> tuple[DBusClientProtocol, PortalSessionInfo]:
        if not self._active or self._session_info is None or self._bus is None:
            raise PortalError("Portal session is not active")
        return self._bus, self._session_info

    @staticmethod
    def _call_noreply(
        bus: DBusClientProtocol,
        destination: str,
        path: str,
        interface: str,
        member: str,
        signature: str = "",
        args: Sequence[Any] = (),
    ) -> None:
        """Use ``bus.call_noreply`` when supported, falling back to synchronous ``bus.call``."""
        fn = getattr(bus, "call_noreply", None)
        if callable(fn):
            fn(destination, path, interface, member, signature, args)
        else:
            bus.call(destination, path, interface, member, signature, args)

    # ------------------------------------------------------------------
    # RemoteDesktop Notify* input methods
    # ------------------------------------------------------------------

    def notify_pointer_motion_absolute(
        self,
        logical_x: float,
        logical_y: float,
        *,
        stream_node_id: int | None = None,
    ) -> None:
        """Move pointer to ``(logical_x, logical_y)`` in the stream's logical coordinates."""
        bus, info = self._require_active()
        node_id = info.primary_stream.node_id if stream_node_id is None else int(stream_node_id)
        self._call_noreply(
            bus,
            PORTAL_BUS_NAME,
            PORTAL_OBJECT_PATH,
            IFACE_REMOTE_DESKTOP,
            "NotifyPointerMotionAbsolute",
            "oa{sv}udd",
            [
                DBusObjectPath(info.session_handle),
                {},
                node_id,
                float(logical_x),
                float(logical_y),
            ],
        )

    def notify_pointer_button(self, button_code: int, pressed: bool) -> None:
        """Press (``pressed=True``) or release (``pressed=False``) an evdev mouse button."""
        bus, info = self._require_active()
        bus.call(
            PORTAL_BUS_NAME,
            PORTAL_OBJECT_PATH,
            IFACE_REMOTE_DESKTOP,
            "NotifyPointerButton",
            "oa{sv}iu",
            [
                DBusObjectPath(info.session_handle),
                {},
                int(button_code),
                1 if pressed else 0,
            ],
        )

    def notify_pointer_axis_discrete(self, axis: int, steps: int) -> None:
        """Emit discrete scroll wheel steps along ``AXIS_VERTICAL`` (0) or ``AXIS_HORIZONTAL`` (1)."""
        bus, info = self._require_active()
        clamped_steps = max(-MAX_PORTAL_AXIS_DISCRETE_STEPS, min(MAX_PORTAL_AXIS_DISCRETE_STEPS, int(steps)))
        bus.call(
            PORTAL_BUS_NAME,
            PORTAL_OBJECT_PATH,
            IFACE_REMOTE_DESKTOP,
            "NotifyPointerAxisDiscrete",
            "oa{sv}ui",
            [
                DBusObjectPath(info.session_handle),
                {},
                int(axis),
                clamped_steps,
            ],
        )

    def notify_pointer_axis(self, dx: float, dy: float, *, finish: bool = False) -> None:
        """Emit smooth scroll axis motion; set ``finish=True`` to terminate a scroll gesture."""
        bus, info = self._require_active()
        opts: dict[str, Any] = {}
        if finish:
            opts["finish"] = DBusVariant("b", True)
        bus.call(
            PORTAL_BUS_NAME,
            PORTAL_OBJECT_PATH,
            IFACE_REMOTE_DESKTOP,
            "NotifyPointerAxis",
            "oa{sv}dd",
            [
                DBusObjectPath(info.session_handle),
                opts,
                float(dx),
                float(dy),
            ],
        )

    def notify_keyboard_keysym(self, keysym: int, pressed: bool) -> None:
        """Press or release a key by X11 keysym."""
        bus, info = self._require_active()
        self._call_noreply(
            bus,
            PORTAL_BUS_NAME,
            PORTAL_OBJECT_PATH,
            IFACE_REMOTE_DESKTOP,
            "NotifyKeyboardKeysym",
            "oa{sv}iu",
            [
                DBusObjectPath(info.session_handle),
                {},
                int(keysym),
                1 if pressed else 0,
            ],
        )

    def notify_keyboard_keycode(self, keycode: int, pressed: bool) -> None:
        """Press or release a key by Linux evdev keycode."""
        bus, info = self._require_active()
        bus.call(
            PORTAL_BUS_NAME,
            PORTAL_OBJECT_PATH,
            IFACE_REMOTE_DESKTOP,
            "NotifyKeyboardKeycode",
            "oa{sv}iu",
            [
                DBusObjectPath(info.session_handle),
                {},
                int(keycode),
                1 if pressed else 0,
            ],
        )

    def set_clipboard_text(self, text: str) -> bool:
        """Advertise UTF-8 clipboard text via ``org.freedesktop.portal.Clipboard.SetSelection``."""
        bus, info = self._require_active()
        if not info.clipboard_enabled:
            return False
        self._pending_clipboard_text = text
        try:
            bus.call(
                PORTAL_BUS_NAME,
                PORTAL_OBJECT_PATH,
                IFACE_CLIPBOARD,
                "SetSelection",
                "oa{sv}",
                [
                    DBusObjectPath(info.session_handle),
                    {"mime_types": DBusVariant("as", ["text/plain;charset=utf-8", "text/plain"])},
                ],
                timeout=5.0,
            )
            return True
        except Exception as exc:
            logger.debug("Clipboard.SetSelection failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------

    def _cleanup_session_handles(self, session_handle: str | None) -> None:
        bus = self._bus
        if bus is not None:
            if self._session_closed_sub is not None:
                try:
                    bus.remove_signal_handler(self._session_closed_sub)
                except Exception:
                    pass
                self._session_closed_sub = None
            if self._clipboard_sub is not None:
                try:
                    bus.remove_signal_handler(self._clipboard_sub)
                except Exception:
                    pass
                self._clipboard_sub = None
            if session_handle:
                try:
                    bus.call(
                        PORTAL_BUS_NAME,
                        session_handle,
                        IFACE_SESSION,
                        "Close",
                        timeout=2.0,
                    )
                except Exception:
                    pass

    def close(self) -> None:
        """Close the portal session and any owned D-Bus connection."""
        with self._lock:
            info = self._session_info
            self._active = False
            self._session_info = None
            self._cleanup_session_handles(info.session_handle if info else None)
            if self._owns_bus and self._bus is not None:
                try:
                    self._bus.close()
                except Exception:
                    pass
                self._bus = None

    def __enter__(self) -> PortalDesktopBackend:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# GlobalShortcuts watcher
# ---------------------------------------------------------------------------


class GlobalShortcutWatcher:
    """Best-effort ``org.freedesktop.portal.GlobalShortcuts`` override watcher."""

    def __init__(
        self,
        *,
        dbus_client: DBusClientProtocol | None = None,
        shortcut_id: str = "amity_desktop_stop",
        description: str = "Stop Open Amity desktop control",
        preferred_trigger: str = "CTRL+SHIFT+Escape",
        on_user_interrupt: Callable[[str], None] | None = None,
        request_timeout: float = 15.0,
        app_ids: Sequence[str] | None = None,
    ) -> None:
        self._owns_bus = dbus_client is None
        self._bus: DBusClientProtocol | None = dbus_client
        self._shortcut_id = shortcut_id
        self._description = description
        self._preferred_trigger = preferred_trigger
        self._trigger_description = preferred_trigger
        self._on_user_interrupt = on_user_interrupt
        self._request_timeout = request_timeout
        self._app_ids: tuple[str, ...] = (
            tuple(str(a).strip() for a in app_ids if str(a).strip())
            if app_ids is not None
            else DEFAULT_HOST_APP_IDS
        )

        self._session_handle: str | None = None
        self._activated_sub: int | None = None
        self._active = False
        self._lock = threading.Lock()

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def trigger_description(self) -> str:
        return self._trigger_description

    def _register_host_app_id(self, bus: DBusClientProtocol) -> str | None:
        """Register a host .desktop app ID when running unsandboxed (non-Flatpak).

        ``org.freedesktop.portal.GlobalShortcuts`` rejects unsandboxed clients
        with ``NotAllowed: An app id is required`` unless the bus connection
        calls ``org.freedesktop.host.portal.Registry.Register`` first.
        """
        if os.path.exists("/.flatpak-info"):
            return None
        candidates: list[str] = []
        try:
            qt_widgets = sys.modules.get("PySide6.QtWidgets")
            if qt_widgets is not None:
                app = qt_widgets.QApplication.instance()
                if app is not None:
                    desktop_name = str(app.desktopFileName() or "").strip()
                    if desktop_name:
                        if desktop_name.endswith(".desktop"):
                            desktop_name = desktop_name[:-8]
                        candidates.append(desktop_name)
        except Exception:
            pass
        for app_id in self._app_ids:
            if app_id not in candidates:
                candidates.append(app_id)
        for app_id in candidates:
            try:
                bus.call(
                    PORTAL_BUS_NAME,
                    PORTAL_OBJECT_PATH,
                    IFACE_HOST_REGISTRY,
                    "Register",
                    "sa{sv}",
                    [app_id, {}],
                    timeout=3.0,
                )
                return app_id
            except Exception as exc:
                logger.debug("Host portal Registry.Register(%r) skipped: %s", app_id, exc)
        return None

    def start(self, *, parent_window: str = "") -> bool:
        """Register the global override shortcut; returns ``False`` if unavailable."""
        if self._active:
            return True
        try:
            if self._bus is None:
                self._bus = DBusClient.session_bus()
                self._owns_bus = True
            bus = self._bus

            self._register_host_app_id(bus)

            create_token = _new_token("amity_gs_create")
            sess_token = _new_token("amity_gs_sess")
            code, res = _portal_request(
                bus,
                IFACE_GLOBAL_SHORTCUTS,
                "CreateSession",
                "a{sv}",
                [
                    {
                        "handle_token": DBusVariant("s", create_token),
                        "session_handle_token": DBusVariant("s", sess_token),
                    }
                ],
                create_token,
                timeout=self._request_timeout,
            )
            if code != RESPONSE_SUCCESS or "session_handle" not in res:
                return False

            sh_raw = res["session_handle"]
            session_handle = sh_raw.path if isinstance(sh_raw, DBusObjectPath) else str(sh_raw)
            self._session_handle = session_handle

            self._activated_sub = bus.add_signal_handler(
                self._handle_activated,
                sender=PORTAL_BUS_NAME,
                interface=IFACE_GLOBAL_SHORTCUTS,
                member="Activated",
                path=PORTAL_OBJECT_PATH,
            )

            bind_token = _new_token("amity_gs_bind")
            shortcuts = [
                (
                    self._shortcut_id,
                    {
                        "description": DBusVariant("s", self._description),
                        "preferred_trigger": DBusVariant("s", self._preferred_trigger),
                    },
                )
            ]
            code, bind_res = _portal_request(
                bus,
                IFACE_GLOBAL_SHORTCUTS,
                "BindShortcuts",
                "oa(sa{sv})sa{sv}",
                [
                    DBusObjectPath(session_handle),
                    shortcuts,
                    parent_window,
                    {"handle_token": DBusVariant("s", bind_token)},
                ],
                bind_token,
                timeout=max(self._request_timeout, 30.0) if self._owns_bus else self._request_timeout,
            )
            if code != RESPONSE_SUCCESS:
                self.stop()
                return False

            bound_shortcuts = bind_res.get("shortcuts")
            if isinstance(bound_shortcuts, (list, tuple)):
                for entry in bound_shortcuts:
                    if isinstance(entry, (list, tuple)) and len(entry) >= 2 and str(entry[0]) == self._shortcut_id:
                        props = entry[1] if isinstance(entry[1], Mapping) else {}
                        td = props.get("trigger_description")
                        if isinstance(td, DBusVariant):
                            td = td.value
                        if td:
                            self._trigger_description = str(td)
                        break

            self._active = True
            return True
        except (DBusError, PortalError, OSError, TimeoutError) as exc:
            logger.debug("GlobalShortcuts unavailable/degraded: %s", exc)
            self.stop()
            return False

    def _handle_activated(self, msg: DBusMessage) -> None:
        if not self._active or not self._session_handle or len(msg.body) < 2:
            return
        sh_raw = msg.body[0]
        sh = sh_raw.path if isinstance(sh_raw, DBusObjectPath) else str(sh_raw)
        sid = str(msg.body[1])
        if sh == self._session_handle and sid == self._shortcut_id:
            if self._on_user_interrupt is not None:
                try:
                    self._on_user_interrupt("global_shortcut")
                except Exception:
                    logger.exception("on_user_interrupt callback failed on GlobalShortcuts.Activated")

    def stop(self) -> None:
        """Close the GlobalShortcuts session and clean up subscriptions."""
        with self._lock:
            self._active = False
            bus = self._bus
            sub_id = self._activated_sub
            self._activated_sub = None
            session_handle = self._session_handle
            self._session_handle = None
            owns_bus = self._owns_bus
            if owns_bus:
                self._bus = None
        if bus is not None:
            if sub_id is not None:
                try:
                    bus.remove_signal_handler(sub_id)
                except Exception:
                    pass
            if session_handle:
                try:
                    bus.call(
                        PORTAL_BUS_NAME,
                        session_handle,
                        IFACE_SESSION,
                        "Close",
                        timeout=2.0,
                    )
                except Exception:
                    pass
            if owns_bus:
                try:
                    bus.close()
                except Exception:
                    pass

    def __enter__(self) -> GlobalShortcutWatcher:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
