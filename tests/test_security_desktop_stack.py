"""Security & stability regression tests for the Desktop Control Stack (WS6-01 .. WS6-07)."""

from __future__ import annotations

import array
import errno
import io
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Any

import pytest
from PIL import Image

from core.desktop.dbus_client import (
    HEADER_DESTINATION,
    HEADER_INTERFACE,
    HEADER_MEMBER,
    HEADER_PATH,
    HEADER_REPLY_SERIAL,
    HEADER_SENDER,
    HEADER_SIGNATURE,
    HEADER_UNIX_FDS,
    MSG_TYPE_METHOD_CALL,
    MSG_TYPE_METHOD_RETURN,
    MSG_TYPE_SIGNAL,
    DBusClient,
    DBusError,
    DBusMessage,
    DBusObjectPath,
    DBusSignature,
    DBusVariant,
    encode_message,
    marshal_body,
    try_decode_message,
    unmarshal_body,
)
from core.desktop.keysyms import BTN_LEFT, BTN_RIGHT
from core.desktop.manager import (
    MAX_DRAG_PATH_TOTAL_APPROACH_MS,
    MAX_DRAG_PATH_TOTAL_DWELL_MS,
    MAX_DURATION_MS,
    MAX_HOLD_MS,
    MAX_SCROLL_DISCRETE_STEPS,
    MAX_TYPE_INTERVAL_MS,
    MAX_TYPE_TEXT_LEN,
    DesktopManager,
    _DesktopSessionAbortedError,
)
from core.desktop.path_sampler import (
    MAX_SAMPLE_COUNT,
    MAX_SVG_COMMANDS,
    MAX_SVG_PATH_LENGTH,
    MAX_SVG_SUBPATHS,
    MAX_TOTAL_SVG_SAMPLES,
    _sample_count,
    parse_svg_path_to_polylines,
    sample_move,
    sample_svg_path,
)
from core.desktop.pipewire_capture import PipeWireCaptureError, PipeWireFrameGrabber
from core.desktop.portal_backend import (
    AXIS_VERTICAL,
    IFACE_CLIPBOARD,
    IFACE_GLOBAL_SHORTCUTS,
    IFACE_SESSION,
    IFACE_REMOTE_DESKTOP,
    IFACE_SCREENCAST,
    MAX_PORTAL_AXIS_DISCRETE_STEPS,
    PORTAL_BUS_NAME,
    PORTAL_OBJECT_PATH,
    GlobalShortcutWatcher,
    PortalDesktopBackend,
    PortalSessionInfo,
    StreamInfo,
)
from core.desktop.x11_fallback import (
    MAX_X11_SCROLL_REPEAT,
    X11FallbackBackend,
    X11FallbackError,
)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _make_jpeg_bytes(color: tuple[int, int, int] = (40, 120, 200), size: tuple[int, int] = (32, 24)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _is_fd_closed(fd: int) -> bool:
    try:
        os.fstat(fd)
        return False
    except OSError as exc:
        return exc.errno == errno.EBADF


def _send_dbus_raw(sock: socket.socket, data: bytes, fds: list[int] | None = None) -> None:
    if fds:
        cmsg = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds).tobytes())]
        sock.sendmsg([data], cmsg)
    else:
        sock.sendall(data)


def _encode_method_return(
    serial: int,
    reply_serial: int,
    sig: str = "",
    args: list[Any] | None = None,
    unix_fds: int = 0,
) -> bytes:
    args = args or []
    body = marshal_body(sig, args)[0] if sig else b""
    fields: list[tuple[int, DBusVariant]] = [
        (HEADER_REPLY_SERIAL, DBusVariant("u", reply_serial)),
        (HEADER_SENDER, DBusVariant("s", ":1.99")),
    ]
    if sig:
        fields.append((HEADER_SIGNATURE, DBusVariant("g", DBusSignature(sig))))
    if unix_fds > 0:
        fields.append((HEADER_UNIX_FDS, DBusVariant("u", unix_fds)))
    _hf = marshal_body("a(yv)", [fields])[0]; header_fields = _hf[:4] + _hf[8:]
    fixed = struct.pack("<BBBBIII", ord("l"), MSG_TYPE_METHOD_RETURN, 0, 1, len(body), serial, 0)
    # Build standard D-Bus header: fixed 12 bytes + a(yv) padded to 8-byte boundary + body
    hdr_prefix = struct.pack("<BBBBII", ord("l"), MSG_TYPE_METHOD_RETURN, 0, 1, len(body), serial)
    hdr = hdr_prefix + header_fields
    pad = (8 - (len(hdr) % 8)) % 8
    return hdr + (b"\x00" * pad) + body


def _encode_signal(
    serial: int,
    path: str,
    interface: str,
    member: str,
    sig: str = "",
    args: list[Any] | None = None,
) -> bytes:
    args = args or []
    body = marshal_body(sig, args)[0] if sig else b""
    fields: list[tuple[int, DBusVariant]] = [
        (HEADER_PATH, DBusVariant("o", DBusObjectPath(path))),
        (HEADER_INTERFACE, DBusVariant("s", interface)),
        (HEADER_MEMBER, DBusVariant("s", member)),
        (HEADER_SENDER, DBusVariant("s", ":1.99")),
    ]
    if sig:
        fields.append((HEADER_SIGNATURE, DBusVariant("g", DBusSignature(sig))))
    _hf = marshal_body("a(yv)", [fields])[0]; header_fields = _hf[:4] + _hf[8:]
    hdr_prefix = struct.pack("<BBBBII", ord("l"), MSG_TYPE_SIGNAL, 0, 1, len(body), serial)
    hdr = hdr_prefix + header_fields
    pad = (8 - (len(hdr) % 8)) % 8
    return hdr + (b"\x00" * pad) + body


class _FakeSettings:
    def __init__(self, data: dict[str, Any] | None = None) -> None:
        self._data = dict(data or {})

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value


class _FakeGrounder:
    def is_available(self) -> bool:
        return False

    def extract_active_window_elements(self, **_kw: Any) -> list[Any]:
        return []

    def list_open_windows(self) -> list[Any]:
        return []

    def close(self) -> None:
        pass


class _FakeShortcutWatcher:
    def __init__(self, **_kw: Any) -> None:
        self.active = False
        self.stopped = False

    def start(self) -> bool:
        self.active = True
        return True

    def stop(self) -> None:
        self.active = False
        self.stopped = True


class _FakeGrabber:
    def __init__(self, pw_fd: int = 0, node_id: int = 1, **_kw: Any) -> None:
        self.pw_fd = pw_fd
        self.node_id = node_id
        self.frame_seq = 1
        self.is_running = True
        self.error: str | None = None
        self.stopped = False

    def start(self) -> None:
        self.is_running = True

    def stop(self) -> None:
        self.stopped = True
        self.is_running = False

    def get_latest_image(self, timeout: float = 3.0) -> Image.Image:
        return Image.new("RGB", (320, 200), (30, 60, 90))

    def get_fresh_image(self, after_seq: int = 0, timeout: float = 0.45) -> Image.Image:
        return self.get_latest_image(timeout=timeout)


class _RecordingPortalBackend:
    def __init__(self, *, pw_fd: int = 99, on_restore_token=None, on_user_interrupt=None) -> None:
        self.pw_fd = pw_fd
        self.on_restore_token = on_restore_token
        self.on_user_interrupt = on_user_interrupt
        self.is_active = False
        self.closed = False
        self.events: list[tuple[Any, ...]] = []
        self.held_buttons: set[int] = set()
        self.held_keys: set[int] = set()

    def start(self, target: str = "monitor", persist_session: bool = True, restore_token=None) -> PortalSessionInfo:
        self.is_active = True
        return PortalSessionInfo(
            session_handle="/org/freedesktop/portal/desktop/session/1_1/s1",
            devices=3,
            streams=[StreamInfo(node_id=7, size=(1000, 1000), logical_size=(1000, 1000))],
            pipewire_fd=self.pw_fd,
            restore_token=None,
            clipboard_enabled=False,
        )

    def notify_pointer_motion_absolute(self, lx: float, ly: float) -> None:
        self.events.append(("motion", lx, ly))

    def notify_pointer_button(self, code: int, pressed: bool) -> None:
        self.events.append(("button", code, pressed))
        if pressed:
            self.held_buttons.add(code)
        else:
            self.held_buttons.discard(code)

    def notify_pointer_axis_discrete(self, axis: int, steps: int) -> None:
        self.events.append(("scroll_discrete", axis, steps))

    def notify_pointer_axis(self, dx: float, dy: float, finish: bool = True) -> None:
        self.events.append(("scroll_smooth", dx, dy, finish))

    def notify_keyboard_keysym(self, ks: int, pressed: bool) -> None:
        self.events.append(("key", ks, pressed))
        if pressed:
            self.held_keys.add(ks)
        else:
            self.held_keys.discard(ks)

    def close(self) -> None:
        self.closed = True
        self.is_active = False


def _start_mock_dbus_peer(server_sock: socket.socket, on_call):
    """Run a tiny D-Bus server thread over a Unix socketpair for real DBusClient tests."""
    stop_ev = threading.Event()
    rx_buf = bytearray()
    rx_fds: deque[int] = deque()
    next_serial = [1000]

    def _serve() -> None:
        server_sock.settimeout(0.05)
        try:
            # DBusClient(sock=...) speaks D-Bus framing directly without SASL

            while not stop_ev.is_set():
                try:
                    data, ancdata, _, _ = server_sock.recvmsg(65536, socket.CMSG_SPACE(16 * 4))
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not data:
                    break
                for level, ctype, cdata in ancdata:
                    if level == socket.SOL_SOCKET and ctype == socket.SCM_RIGHTS:
                        arr = array.array("i")
                        arr.frombytes(cdata[: len(cdata) - (len(cdata) % arr.itemsize)])
                        rx_fds.extend(arr)
                rx_buf.extend(data)
                while True:
                    msg = try_decode_message(rx_buf, rx_fds)
                    if msg is None:
                        break
                    next_serial[0] += 1
                    ser = next_serial[0]
                    if msg.member == "Hello":
                        _send_dbus_raw(
                            server_sock,
                            _encode_method_return(ser, msg.serial, "s", [":1.42"]),
                        )
                    else:
                        on_call(server_sock, msg, ser)
        finally:
            while rx_fds:
                try:
                    os.close(rx_fds.popleft())
                except OSError:
                    pass

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    return stop_ev, t


# ---------------------------------------------------------------------------
# WS6-01 — D-Bus Reader-Thread Self-Deadlock, Unmatched FD Leak, Clipboard Timeout
# ---------------------------------------------------------------------------


def test_ws6_01_dbus_signal_callback_can_make_sync_call_without_deadlock():
    """Signal callbacks run on a worker thread so sync bus.call() inside them never deadlocks."""
    client_sock, server_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    received_calls: list[str] = []
    callback_result: dict[str, Any] = {}
    callback_done = threading.Event()

    def on_call(sock: socket.socket, msg: DBusMessage, ser: int) -> None:
        received_calls.append(msg.member)
        if msg.member == "AddMatch":
            _send_dbus_raw(sock, _encode_method_return(ser, msg.serial))
        elif msg.member == "PingFromSignal":
            _send_dbus_raw(sock, _encode_method_return(ser, msg.serial, "s", ["pong"]))
        elif msg.member == "RemoveMatch":
            _send_dbus_raw(sock, _encode_method_return(ser, msg.serial))

    stop_ev, peer_thread = _start_mock_dbus_peer(server_sock, on_call)
    client = DBusClient(sock=client_sock)
    try:

        def on_signal(msg: DBusMessage) -> None:
            try:
                reply = client.call(
                    "org.example.Test",
                    "/org/example/Test",
                    "org.example.Test",
                    "PingFromSignal",
                    timeout=1.5,
                )
                callback_result["reply"] = reply
            except Exception as exc:
                callback_result["error"] = exc
            finally:
                callback_done.set()

        sub_id = client.add_signal_handler(
            on_signal, interface="org.example.Test", member="Triggered", path="/org/example/Test"
        )
        t0 = time.monotonic()
        _send_dbus_raw(
            server_sock,
            _encode_signal(9001, "/org/example/Test", "org.example.Test", "Triggered"),
        )
        assert callback_done.wait(timeout=2.0), "Signal callback deadlocked on DBusClient.call()"
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5
        assert callback_result == {"reply": ["pong"]}
        assert "PingFromSignal" in received_calls
        client.remove_signal_handler(sub_id)
    finally:
        client.close()
        stop_ev.set()
        try:
            server_sock.close()
        except OSError:
            pass
        peer_thread.join(timeout=1.0)


def test_ws6_01_dbus_call_from_reader_thread_raises_immediately():
    """Calling DBusClient.call() directly on _reader_thread raises immediately instead of deadlocking."""
    s1, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    client = DBusClient(sock=s1)
    try:
        client._reader_thread = threading.current_thread()
        with pytest.raises(RuntimeError, match="reader thread"):
            client.call("org.example.Test", "/p", "org.example.I", "M", timeout=5.0)
    finally:
        client.close()
        s2.close()


def test_ws6_01_unmatched_method_return_closes_passed_fds():
    """Late/unmatched METHOD_RETURN replies with UNIX FDs must close those FDs instead of leaking."""
    s1, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    client = DBusClient(sock=s1)
    r_fd, w_fd = os.pipe()
    try:
        orphan_msg = DBusMessage(
            msg_type=MSG_TYPE_METHOD_RETURN,
            flags=0,
            serial=77,
            headers={HEADER_REPLY_SERIAL: 999999},
            fds=[r_fd],
        )
        client._dispatch_message(orphan_msg)
        assert _is_fd_closed(r_fd), "Unmatched METHOD_RETURN leaked UNIX FD"
    finally:
        client.close()
        s2.close()
        for fd in (r_fd, w_fd):
            if not _is_fd_closed(fd):
                os.close(fd)


def test_ws6_01_clipboard_transfer_nonblocking_timeout_on_stalled_reader():
    """Writing >64 KiB clipboard payload to an unresponsive consumer times out cleanly without hanging."""
    r_fd, w_fd = os.pipe()
    write_done_calls: list[tuple[Any, ...]] = []

    class _MockBus:
        def call(self, dest, path, iface, member, sig="", args=(), timeout=5.0):
            if member == "SelectionWrite":
                return [w_fd]
            if member == "SelectionWriteDone":
                write_done_calls.append(tuple(args))
                return []
            return []

    try:
        backend = PortalDesktopBackend(dbus_client=_MockBus())
        _sh = "/org/freedesktop/portal/desktop/session/1_1/s1"
        backend._active = True
        backend._session_info = PortalSessionInfo(session_handle=_sh, devices=3, streams=[], pipewire_fd=None, restore_token=None, clipboard_enabled=True)
        backend._pending_clipboard_text = "X" * (256 * 1024)  # 256 KiB > 64 KiB Linux pipe buffer
        backend._clipboard_write_timeout = 0.15

        msg = DBusMessage(
            msg_type=MSG_TYPE_SIGNAL,
            flags=0,
            serial=1,
            headers={HEADER_INTERFACE: IFACE_CLIPBOARD, HEADER_MEMBER: "SelectionTransfer"},
            body=[DBusObjectPath(_sh), "text/plain;charset=utf-8", 42],
        )

        t0 = time.monotonic()
        backend._handle_selection_transfer(msg)
        elapsed = time.monotonic() - t0

        assert elapsed < 1.5, f"Clipboard transfer blocked for {elapsed:.2f}s"
        assert _is_fd_closed(w_fd), "Clipboard write FD was not closed"
        assert len(write_done_calls) == 1
        assert write_done_calls[0][1] == 42
        assert write_done_calls[0][2] is False
    finally:
        if not _is_fd_closed(r_fd):
            os.close(r_fd)
        if not _is_fd_closed(w_fd):
            os.close(w_fd)


def test_ws6_01_portal_selection_transfer_and_shortcut_stop_over_real_dbus():
    """End-to-end: SelectionTransfer & GlobalShortcuts.Activated run over real DBusClient without deadlock."""
    client_sock, server_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    r_pipe, w_pipe = os.pipe()
    write_done_ev = threading.Event()
    write_done_ok: list[bool] = []
    shortcut_closed_ev = threading.Event()
    session_path = "/org/freedesktop/portal/desktop/session/1_42/test"

    def on_call(sock: socket.socket, msg: DBusMessage, ser: int) -> None:
        if msg.member in ("AddMatch", "RemoveMatch"):
            _send_dbus_raw(sock, _encode_method_return(ser, msg.serial))
        elif msg.member == "SelectionWrite":
            _send_dbus_raw(
                sock,
                _encode_method_return(ser, msg.serial, "h", [0], unix_fds=1),
                fds=[w_pipe],
            )
            os.close(w_pipe)
        elif msg.member == "SelectionWriteDone":
            write_done_ok.append(bool(msg.body[2]))
            _send_dbus_raw(sock, _encode_method_return(ser, msg.serial))
            write_done_ev.set()
        elif msg.member == "Close":
            _send_dbus_raw(sock, _encode_method_return(ser, msg.serial))
            shortcut_closed_ev.set()

    stop_ev, peer_thread = _start_mock_dbus_peer(server_sock, on_call)
    client = DBusClient(sock=client_sock)
    try:
        backend = PortalDesktopBackend(dbus_client=client)
        backend._active = True
        backend._session_info = PortalSessionInfo(session_handle=session_path, devices=3, streams=[], pipewire_fd=None, restore_token=None, clipboard_enabled=True)
        backend._pending_clipboard_text = "hello wayland clipboard"
        client.add_signal_handler(
            backend._handle_selection_transfer, interface=IFACE_CLIPBOARD, member="SelectionTransfer", path=PORTAL_OBJECT_PATH
        )

        # Trigger SelectionTransfer from mock portal
        _send_dbus_raw(
            server_sock,
            _encode_signal(
                5001,
                PORTAL_OBJECT_PATH,
                IFACE_CLIPBOARD,
                "SelectionTransfer",
                "osu",
                [DBusObjectPath(session_path), "text/plain;charset=utf-8", 7],
            ),
        )
        assert write_done_ev.wait(timeout=2.0), "SelectionTransfer deadlocked!"
        assert write_done_ok == [True]
        transferred = os.read(r_pipe, 1024)
        assert transferred == b"hello wayland clipboard"

        # Now test GlobalShortcutWatcher._handle_activated calling watcher.stop() on same bus
        gs_session = "/org/freedesktop/portal/desktop/session/1_42/gs"
        watcher_holder: list[GlobalShortcutWatcher] = []

        def on_interrupt(_trigger: str) -> None:
            watcher_holder[0].stop()

        watcher = GlobalShortcutWatcher(dbus_client=client, on_user_interrupt=on_interrupt)
        watcher._session_handle = gs_session
        watcher._active = True
        watcher._activated_sub = client.add_signal_handler(
            watcher._handle_activated,
            interface=IFACE_GLOBAL_SHORTCUTS,
            member="Activated",
            path=PORTAL_OBJECT_PATH,
        )
        watcher_holder.append(watcher)

        t0 = time.monotonic()
        _send_dbus_raw(
            server_sock,
            _encode_signal(
                5002,
                PORTAL_OBJECT_PATH,
                IFACE_GLOBAL_SHORTCUTS,
                "Activated",
                "osta{sv}",
                [DBusObjectPath(gs_session), "amity_desktop_stop", 123, {}],
            ),
        )
        assert shortcut_closed_ev.wait(timeout=2.0), "GlobalShortcutWatcher.stop() stalled!"
        assert time.monotonic() - t0 < 1.5
        assert watcher.is_active is False
    finally:
        client.close()
        stop_ev.set()
        for fd in (r_pipe, w_pipe):
            if not _is_fd_closed(fd):
                os.close(fd)
        try:
            server_sock.close()
        except OSError:
            pass
        peer_thread.join(timeout=1.0)


# ---------------------------------------------------------------------------
# WS6-02 — save_path Traversal, Symlink Escape, Unsanitized agent_name, View-Only
# ---------------------------------------------------------------------------


def _make_test_manager(
    tmp_path,
    *,
    allow_interactions: bool = True,
    agent_name: str = "Amity",
    pictures_dir: str | None = None,
    sleep_fn=None,
    backend_holder: list[_RecordingPortalBackend] | None = None,
) -> DesktopManager:
    settings = _FakeSettings(
        {
            "core.agent.name": agent_name,
            "core.desktop.allow_interactions": allow_interactions,
        }
    )

    def make_backend(**kw):
        b = _RecordingPortalBackend(**kw)
        if backend_holder is not None:
            backend_holder.append(b)
        return b

    return DesktopManager(
        settings_manager=settings,
        agent_name=agent_name,
        portal_backend_factory=make_backend,
        grabber_factory=_FakeGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path / "cache"),
        pictures_dir=pictures_dir,
        sleep_fn=sleep_fn or (lambda _s: None),
    )


def test_ws6_02_save_path_rejects_traversal_and_outside_absolute_paths(tmp_path):
    sandbox = tmp_path / "sandbox_pics"
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "existing.png"
    victim.write_bytes(b"ORIGINAL_CONTENT")

    mgr = _make_test_manager(tmp_path, pictures_dir=str(sandbox))
    try:
        # Relative traversal escape
        res_trav = mgr.look(save_path="../outside/escaped.png")
        assert "error" in res_trav
        assert not (outside / "escaped.png").exists()

        # Arbitrary absolute overwrite outside sandbox
        res_abs = mgr.look(save_path=str(victim))
        assert "error" in res_abs
        assert victim.read_bytes() == b"ORIGINAL_CONTENT"

        # Zoom traversal escape
        res_zoom = mgr.zoom(0, 0, 500, 500, save_path="../../outside/z.jpg")
        assert "error" in res_zoom
        assert not (outside / "z.jpg").exists()

        # Valid path inside sandbox works
        res_ok = mgr.look(save_path="nested/valid_shot")
        assert "error" not in res_ok
        expected = sandbox / "nested" / "valid_shot.png"
        assert res_ok["saved_path"] == str(expected)
        assert expected.is_file()
    finally:
        mgr.shutdown()


def test_ws6_02_save_path_rejects_file_and_dir_symlinks(tmp_path):
    sandbox = tmp_path / "sandbox_pics"
    sandbox.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / ".bashrc"
    secret.write_text("export SECRET=1\n", encoding="utf-8")

    # Symlink file with allowed .png suffix pointing to sensitive file
    link_file = sandbox / "innocent.png"
    os.symlink(secret, link_file)

    # Symlink intermediate directory pointing outside sandbox
    link_dir = sandbox / "linked"
    os.symlink(outside, link_dir)

    mgr = _make_test_manager(tmp_path, pictures_dir=str(sandbox))
    try:
        res_file = mgr.look(save_path="innocent.png")
        assert "error" in res_file
        assert "symlink" in res_file["error"].lower()
        assert secret.read_text(encoding="utf-8") == "export SECRET=1\n"

        res_dir = mgr.look(save_path="linked/pwned.png")
        assert "error" in res_dir
        assert not (outside / "pwned.png").exists()
    finally:
        mgr.shutdown()


def test_ws6_02_save_path_blocked_in_view_only_mode(tmp_path):
    sandbox = tmp_path / "sandbox_pics"
    mgr = _make_test_manager(tmp_path, allow_interactions=False, pictures_dir=str(sandbox))
    try:
        res_look = mgr.look(save_path="shot.png")
        assert res_look.get("view_only") is True
        assert "error" in res_look
        assert not (sandbox / "shot.png").exists()

        res_zoom = mgr.zoom(0, 0, 500, 500, save_path="crop.png")
        assert res_zoom.get("view_only") is True
        assert "error" in res_zoom
        assert not (sandbox / "crop.png").exists()

        # Observation without save_path still works in view-only mode
        res_obs = mgr.look(overlay="grid")
        assert "error" not in res_obs
        assert "saved_path" not in res_obs
    finally:
        mgr.shutdown()


def test_ws6_02_unsanitized_agent_name_cannot_escape_pictures_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    mgr = _make_test_manager(tmp_path, agent_name="../../evil/../agent")
    try:
        resolved = mgr._resolve_save_path("shot.png")
        pictures_root = os.path.realpath(str(tmp_path / "Pictures"))
        assert os.path.commonpath([pictures_root, resolved]) == pictures_root
        assert ".." not in os.path.relpath(resolved, pictures_root).split(os.sep)
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------------------
# WS6-03 — Infinite Loop & DoS Limits in SVG Path Parser
# ---------------------------------------------------------------------------


def test_ws6_03_svg_parser_does_not_hang_after_z_command():
    with pytest.raises(ValueError):
        parse_svg_path_to_polylines("M 0 0 L 10 10 Z 5 5")

    with pytest.raises(ValueError):
        parse_svg_path_to_polylines("M 100 100 Z 0")

    with pytest.raises(ValueError):
        sample_svg_path("M 0 0 L 10 10 z 5 5")

    # Valid multi-subpath SVG with Z/z still parses properly
    strokes = parse_svg_path_to_polylines("M 0 0 L 10 0 L 10 10 Z M 20 20 L 30 30 z")
    assert len(strokes) == 2
    assert strokes[0][-1] == (0.0, 0.0)
    assert strokes[1][-1] == (20.0, 20.0)


def test_ws6_03_svg_parser_enforces_length_command_and_subpath_limits():
    with pytest.raises(ValueError, match="maximum"):
        parse_svg_path_to_polylines("M 0 0 " + ("L 1 1 " * (MAX_SVG_PATH_LENGTH // 5)))

    with pytest.raises(ValueError, match="commands"):
        parse_svg_path_to_polylines("M 0 0 " + ("l 1 0 " * (MAX_SVG_COMMANDS + 5)))

    with pytest.raises(ValueError, match="subpaths"):
        parse_svg_path_to_polylines("M 1 1 L 2 2 " * (MAX_SVG_SUBPATHS + 2))


# ---------------------------------------------------------------------------
# WS6-04 — Teardown / Interrupt Race & X11 Stuck Inputs
# ---------------------------------------------------------------------------


def test_ws6_04_x11_fallback_close_releases_all_held_buttons_and_keys():
    cmds: list[list[str]] = []

    def fake_run(argv, **_kw):
        cmds.append(list(argv))
        if argv[:2] == ["xdotool", "getdisplaygeometry"]:
            return subprocess.CompletedProcess(argv, 0, stdout="1920 1080\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    backend = X11FallbackBackend(
        env={"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"},
        which=lambda name: f"/usr/bin/{name}",
        run_cmd=fake_run,
    )
    backend.start()
    backend.notify_pointer_button(BTN_LEFT, True)
    backend.notify_pointer_button(BTN_RIGHT, True)
    backend.notify_keyboard_keysym(0xFFE3, True)  # Control_L

    backend.close()
    assert backend.is_active is False
    assert ["xdotool", "mouseup", "1"] in cmds
    assert ["xdotool", "mouseup", "3"] in cmds
    assert ["xdotool", "keyup", "0xffe3"] in cmds

    with pytest.raises(X11FallbackError):
        backend.notify_pointer_button(BTN_LEFT, True)


def test_ws6_04_concurrent_stop_during_drag_and_press_key_leaves_no_stuck_inputs(tmp_path):
    backends: list[_RecordingPortalBackend] = []
    mgr_holder: list[DesktopManager] = []
    stop_triggered = [False]

    def sleep_and_stop(_s: float) -> None:
        if not stop_triggered[0]:
            stop_triggered[0] = True
            mgr_holder[0].stop()

    mgr = _make_test_manager(tmp_path, sleep_fn=sleep_and_stop, backend_holder=backends)
    mgr_holder.append(mgr)
    try:
        mgr.start()
        res_drag = mgr.drag(100, 100, 500, 500, duration_ms=300, modifiers=["ctrl"], screenshot=False)
        assert res_drag.get("stopped") is True
        assert "error" in res_drag
        assert backends[-1].held_buttons == set()
        assert backends[-1].held_keys == set()

        # Re-start and test stop mid press_key
        stop_triggered[0] = False
        mgr.start()
        res_key = mgr.press_key("Ctrl+a", hold_ms=200, screenshot=False)
        assert res_key.get("stopped") is True
        assert backends[-1].held_keys == set()

        # Re-start and test stop mid act()
        stop_triggered[0] = False
        mgr.start()
        res_act = mgr.act(
            [{"action": "drag", "start_x": 100, "start_y": 100, "end_x": 400, "end_y": 400}],
            screenshot=False,
        )
        assert res_act.get("stopped") is True
        assert backends[-1].held_buttons == set()
    finally:
        mgr.shutdown()


def test_ws6_04_teardown_blocks_late_button_down_race(tmp_path):
    """During teardown, _closing=True prevents late _button_down/_key_down before _backend is cleared."""
    backends: list[_RecordingPortalBackend] = []
    mgr = _make_test_manager(tmp_path, backend_holder=backends)
    try:
        mgr.start()
        in_watcher_stop = threading.Event()
        resume_watcher_stop = threading.Event()

        class _SlowWatcher:
            def stop(self) -> None:
                in_watcher_stop.set()
                resume_watcher_stop.wait(timeout=2.0)

        mgr._shortcut_watcher = _SlowWatcher()

        t_stop = threading.Thread(target=mgr.stop, daemon=True)
        t_stop.start()
        assert in_watcher_stop.wait(timeout=2.0)

        # At this exact point, _backend is still non-None while watcher.stop() is running,
        # but _closing is True so _button_down/_key_down MUST reject immediately.
        with pytest.raises(_DesktopSessionAbortedError):
            mgr._button_down(BTN_LEFT)
        with pytest.raises(_DesktopSessionAbortedError):
            mgr._key_down(0xFFE3)
        assert backends[-1].held_buttons == set()
        assert backends[-1].held_keys == set()

        resume_watcher_stop.set()
        t_stop.join(timeout=2.0)
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------------------
# WS6-05 — PipeWire stderr Deadlock & Silent Frozen-Frame After Crash
# ---------------------------------------------------------------------------


def test_ws6_05_pipewire_drains_large_stderr_without_deadlock():
    """Child writing >128 KiB to stderr (exceeding 64 KiB OS pipe buffer) must not deadlock grabber."""
    jpeg_bytes = _make_jpeg_bytes((15, 220, 45), (32, 24))
    pw_r, pw_w = os.pipe()
    os.close(pw_w)

    # Real Python child writes 192 KiB to stderr, then writes a JPEG frame to stdout and stays alive briefly.
    child_script = (
        "import sys, time\n"
        "sys.stderr.buffer.write(b'W' * (192 * 1024))\n"
        "sys.stderr.buffer.flush()\n"
        f"sys.stdout.buffer.write({jpeg_bytes!r})\n"
        "sys.stdout.buffer.flush()\n"
        "time.sleep(5)\n"
    )

    def spawn_real_child(_cmd, stdout=None, stderr=None, pass_fds=()):
        return subprocess.Popen(
            [sys.executable, "-c", child_script],
            stdout=stdout,
            stderr=stderr,
            pass_fds=pass_fds,
        )

    grabber = PipeWireFrameGrabber(pw_r, 1, popen_factory=spawn_real_child)
    try:
        grabber.start()
        img = grabber.get_latest_image(timeout=4.0)
        assert img.size == (32, 24)
        assert grabber.is_running is True
    finally:
        grabber.stop()


def test_ws6_05_pipewire_crash_after_first_frame_raises_instead_of_frozen_frame(tmp_path):
    """If gst-launch-1.0 exits after frame 1, grabber surfaces PipeWireCaptureError instead of frozen frames."""
    jpeg_bytes = _make_jpeg_bytes((200, 30, 30), (32, 24))
    pw_r, pw_w = os.pipe()
    os.close(pw_w)
    crash_ev = threading.Event()

    class _CrashingStdout:
        def __init__(self) -> None:
            self._sent = False

        def read1(self, _n: int) -> bytes:
            if not self._sent:
                self._sent = True
                return jpeg_bytes
            crash_ev.wait(timeout=3.0)
            return b""

        def close(self) -> None:
            crash_ev.set()

    class _CrashingStderr:
        def __init__(self) -> None:
            self._sent = False

        def read1(self, _n: int) -> bytes:
            crash_ev.wait(timeout=3.0)
            if not self._sent:
                self._sent = True
                return b"ERROR: pipewiresrc disconnected after hotplug\n"
            return b""

        def close(self) -> None:
            crash_ev.set()

    class _CrashingPopen:
        def __init__(self, _cmd, stdout=None, stderr=None, pass_fds=()):
            self.stdout = _CrashingStdout()
            self.stderr = _CrashingStderr()
            self._rc: int | None = None

        def poll(self):
            return 1 if crash_ev.is_set() else self._rc

        def wait(self, timeout=None):
            self._rc = 1
            return 1

        def terminate(self):
            crash_ev.set()
            self._rc = 0

        def kill(self):
            crash_ev.set()
            self._rc = -9

    grabber = PipeWireFrameGrabber(pw_r, 42, popen_factory=_CrashingPopen)
    try:
        grabber.start()
        img1 = grabber.get_latest_image(timeout=2.0)
        assert img1.size == (32, 24)
        assert grabber.is_running is True

        # Start waiting for a fresh frame, then crash the pipeline
        fresh_err: list[Exception] = []

        def _wait_fresh() -> None:
            try:
                grabber.get_fresh_image(after_seq=grabber.frame_seq, timeout=5.0)
            except Exception as exc:
                fresh_err.append(exc)

        t = threading.Thread(target=_wait_fresh, daemon=True)
        t.start()
        time.sleep(0.05)

        t0 = time.monotonic()
        crash_ev.set()
        t.join(timeout=2.0)
        assert not t.is_alive(), "get_fresh_image did not wake on pipeline crash"
        assert time.monotonic() - t0 < 1.5
        assert len(fresh_err) == 1 and isinstance(fresh_err[0], PipeWireCaptureError)
        assert "hotplug" in str(fresh_err[0])

        assert grabber.is_running is False
        assert grabber.error is not None
        with pytest.raises(PipeWireCaptureError):
            grabber.get_latest_image(timeout=1.0)

        # DesktopManager also reflects dead grabber via is_active=False and _grab_raw_image error
        mgr = _make_test_manager(tmp_path)
        mgr._backend = _RecordingPortalBackend()
        mgr._backend.is_active = True
        mgr._backend_kind = "portal"
        mgr._grabber = grabber
        assert mgr.is_active is False
        with pytest.raises(PipeWireCaptureError):
            mgr._grab_raw_image()
    finally:
        grabber.stop()


# ---------------------------------------------------------------------------
# WS6-06 — Bounded Input, Timing, Scroll, Text Length, Multi-Subpath SVG
# ---------------------------------------------------------------------------


def test_ws6_06_sample_count_and_move_drag_clamp_huge_duration(tmp_path):
    assert _sample_count(10**11, 60.0) == MAX_SAMPLE_COUNT
    assert _sample_count(10**300, 60.0) == MAX_SAMPLE_COUNT
    pts = sample_move((0, 0), (1000, 1000), duration_ms=10**11)
    assert len(pts) <= MAX_SAMPLE_COUNT

    sleeps: list[float] = []
    mgr = _make_test_manager(tmp_path, sleep_fn=sleeps.append)
    try:
        res_move = mgr.move(500, 500, duration_ms=10**11)
        assert res_move.get("status") == "ok"
        assert sum(sleeps) <= (MAX_DURATION_MS / 1000.0) + 0.5

        sleeps.clear()
        res_drag = mgr.drag(
            10, 10, 900, 900,
            duration_ms=10**11,
            hold_start_ms=86_400_000,
            hold_end_ms=86_400_000,
            screenshot=False,
        )
        assert res_drag.get("status") == "ok"
        max_drag_s = (MAX_DURATION_MS + 2 * MAX_HOLD_MS + 500) / 1000.0
        assert sum(sleeps) <= max_drag_s
    finally:
        mgr.shutdown()


def test_ws6_06_press_key_type_text_scroll_and_drag_path_bounds(tmp_path):
    sleeps: list[float] = []
    backends: list[_RecordingPortalBackend] = []
    mgr = _make_test_manager(tmp_path, sleep_fn=sleeps.append, backend_holder=backends)
    try:
        # press_key hold_ms clamped
        res_key = mgr.press_key("Shift_L", hold_ms=86_400_000, screenshot=False)
        assert res_key.get("status") == "ok"
        assert sum(sleeps) <= (MAX_HOLD_MS / 1000.0) + 0.01

        # type_text length limit & interval_ms clamp
        res_too_long = mgr.type_text("a" * (MAX_TYPE_TEXT_LEN + 1), screenshot=False)
        assert "error" in res_too_long

        sleeps.clear()
        res_type = mgr.type_text("ab", interval_ms=86_400_000, screenshot=False)
        assert res_type.get("status") == "ok"
        assert sum(sleeps) <= (MAX_TYPE_INTERVAL_MS / 1000.0) + 0.05

        # scroll discrete steps clamped in manager
        res_scroll = mgr.scroll(direction="down", steps=10**9, screenshot=False)
        assert res_scroll.get("status") == "ok"
        scroll_ev = [e for e in backends[-1].events if e[0] == "scroll_discrete"][-1]
        assert scroll_ev[2] == MAX_SCROLL_DISCRETE_STEPS

        # multi-subpath SVG drag_path bounds approach + dwell + stroke time and total samples
        svg_40 = " ".join(f"M {i * 10} {i * 10} L {i * 10 + 5} {i * 10 + 5}" for i in range(40))
        strokes = sample_svg_path(svg_40, duration_ms=10_000)
        assert sum(len(s) for s in strokes) <= MAX_TOTAL_SVG_SAMPLES

        sleeps.clear()
        res_dp = mgr.drag_path(
            svg_path=svg_40,
            duration_ms=10_000,
            hold_start_ms=2000,
            hold_end_ms=2000,
            screenshot=False,
        )
        assert res_dp.get("status") == "ok"
        max_dp_s = (10_000 + MAX_DRAG_PATH_TOTAL_APPROACH_MS + MAX_DRAG_PATH_TOTAL_DWELL_MS) / 1000.0 + 1.0
        assert sum(sleeps) <= max_dp_s
    finally:
        mgr.shutdown()

    # Backend-level clamps: X11 --repeat and Portal int32 discrete axis steps
    x11_cmds: list[list[str]] = []

    def fake_x11_run(argv, **_kw):
        x11_cmds.append(list(argv))
        if argv[:2] == ["xdotool", "getdisplaygeometry"]:
            return subprocess.CompletedProcess(argv, 0, stdout="1920 1080\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    x11 = X11FallbackBackend(
        env={"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"},
        which=lambda name: f"/usr/bin/{name}",
        run_cmd=fake_x11_run,
    )
    x11.start()
    x11.notify_pointer_axis_discrete(AXIS_VERTICAL, 10**9)
    assert ["xdotool", "click", "--repeat", str(MAX_X11_SCROLL_REPEAT), "5"] in x11_cmds
    x11.close()

    portal_calls: list[Any] = []

    class _PortalBus:
        def call(self, dest, path, iface, member, sig="", args=(), **kwargs):
            portal_calls.append((member, sig, list(args)))
            return []
        def call_noreply(self, dest, path, iface, member, sig="", args=()):
            portal_calls.append((member, sig, list(args)))

    pb = PortalDesktopBackend(dbus_client=_PortalBus())
    pb._active = True
    pb._session_info = PortalSessionInfo(session_handle="/s/1", devices=3, streams=[], pipewire_fd=None, restore_token=None, clipboard_enabled=False)
    pb.notify_pointer_axis_discrete(AXIS_VERTICAL, 10**12)
    assert portal_calls[-1][2][3] == MAX_PORTAL_AXIS_DISCRETE_STEPS


# ---------------------------------------------------------------------------
# WS6-07 — Portal Session & FD Leaks, PipeWireCaptureError Fallback, Safe "h" Unmarshal
# ---------------------------------------------------------------------------


def test_ws6_07_manager_start_catches_pipewire_error_closes_fd_and_falls_back_to_x11(tmp_path, monkeypatch):
    pw_r, pw_w = os.pipe()
    os.close(pw_w)
    portal_backends: list[_RecordingPortalBackend] = []

    class _FailingGrabber:
        def __init__(self, pw_fd: int, node_id: int) -> None:
            self.pw_fd = pw_fd
            self.node_id = node_id
            self._fd_closed = False

        def start(self) -> None:
            raise PipeWireCaptureError("GStreamer binary not found: 'gst-launch-1.0'")

        def stop(self) -> None:
            pass

    class _FakeX11:
        def __init__(self, **_kw: Any) -> None:
            self.is_active = False

        def start(self) -> tuple[int, int]:
            self.is_active = True
            return (1280, 720)

        def close(self) -> None:
            self.is_active = False

    monkeypatch.setattr("core.desktop.manager.is_x11_fallback_available", lambda **_kw: True)

    mgr = DesktopManager(
        portal_backend_factory=lambda **kw: (
            portal_backends.append(_RecordingPortalBackend(pw_fd=pw_r, **kw)) or portal_backends[-1]
        ),
        x11_backend_factory=_FakeX11,
        grabber_factory=_FailingGrabber,
        grounder=_FakeGrounder(),
        shortcut_watcher_factory=_FakeShortcutWatcher,
        cache_dir=str(tmp_path / "cache"),
        env={"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"},
    )
    try:
        res = mgr.start(target="monitor")
        assert res.get("status") == "started"
        assert res.get("backend") == "x11"
        assert len(portal_backends) == 1
        assert portal_backends[0].closed is True, "Portal backend was leaked on PipeWireCaptureError"
        assert _is_fd_closed(pw_r), "PipeWire FD was leaked on PipeWireCaptureError"
    finally:
        mgr.shutdown()
        if not _is_fd_closed(pw_r):
            os.close(pw_r)


def test_ws6_07_portal_backend_start_closes_pw_fd_on_signal_handler_error():
    pw_r, pw_w = os.pipe()
    os.close(pw_w)
    closed_sessions: list[str] = []

    class _FailingSignalBus:
        def __init__(self) -> None:
            self.unique_name = ":1.42"
            self._handlers: dict[int, tuple[str, str, Any]] = {}
            self._next_id = 1

        def add_signal_handler(self, cb, *, sender=None, interface=None, member=None, path=None):
            if interface == IFACE_CLIPBOARD and member == "SelectionTransfer":
                raise DBusError("org.example.Fail", "simulated AddMatch failure")
            sub_id = self._next_id
            self._next_id += 1
            self._handlers[sub_id] = (interface, member, cb)
            return sub_id

        def remove_signal_handler(self, sub_id: int) -> None:
            self._handlers.pop(sub_id, None)

        def _emit_response(self, req_path: str, results: dict[str, Any]) -> None:
            msg = DBusMessage(
                msg_type=MSG_TYPE_SIGNAL,
                flags=0,
                serial=1,
                headers={
                    HEADER_PATH: req_path,
                    HEADER_INTERFACE: "org.freedesktop.portal.Request",
                    HEADER_MEMBER: "Response",
                },
                body=[0, results],
            )
            for _iface, _member, cb in list(self._handlers.values()):
                cb(msg)

        def call(self, dest, path, iface, member, sig="", args=(), timeout=5.0):
            if member == "CreateSession":
                tok = args[0]["handle_token"].value
                req_path = f"/org/freedesktop/portal/desktop/request/1_42/{tok}"
                threading.Timer(
                    0.005,
                    lambda: self._emit_response(
                        req_path, {"session_handle": "/s/leak_test"}
                    ),
                ).start()
                return [DBusObjectPath(req_path)]
            if member in ("SelectDevices", "SelectSources"):
                tok = args[1]["handle_token"].value
                req_path = f"/org/freedesktop/portal/desktop/request/1_42/{tok}"
                threading.Timer(0.005, lambda: self._emit_response(req_path, {})).start()
                return [DBusObjectPath(req_path)]
            if member == "Start":
                tok = args[2]["handle_token"].value
                req_path = f"/org/freedesktop/portal/desktop/request/1_42/{tok}"
                threading.Timer(
                    0.005,
                    lambda: self._emit_response(
                        req_path,
                        {
                            "streams": [(7, {"size": (1920, 1080)})], "clipboard_enabled": True
                        },
                    ),
                ).start()
                return [DBusObjectPath(req_path)]
            if iface == IFACE_SCREENCAST and member == "OpenPipeWireRemote":
                return [pw_r]
            if iface == IFACE_SESSION and member == "Close":
                closed_sessions.append(path)
                return []
            return []

    backend = PortalDesktopBackend(dbus_client=_FailingSignalBus(), request_timeout=2.0)
    try:
        with pytest.raises(DBusError):
            backend.start(target="monitor", enable_clipboard=True)
        assert _is_fd_closed(pw_r), "PortalDesktopBackend.start() leaked pw_fd on failure"
        assert closed_sessions == ["/s/leak_test"]
    finally:
        if not _is_fd_closed(pw_r):
            os.close(pw_r)


def test_ws6_07_dbus_unmarshal_fd_index_out_of_range_raises_value_error():
    body, _ = marshal_body("h", [0])
    with pytest.raises(ValueError, match="UNIX FD index"):
        unmarshal_body("h", body, endian="<", fds=[])

    # Valid FD index returns the mapped FD
    assert unmarshal_body("h", body, endian="<", fds=[42]) == [42]


def test_ws6_07_try_decode_message_closes_fds_when_body_unmarshal_fails():
    r_fd, w_fd = os.pipe()
    os.close(w_fd)
    try:
        # Build a message declaring UNIX_FDS=1 and signature "s", but with a truncated/invalid string body
        bad_body = struct.pack("<I", 9999)  # declares 9999-byte string with 0 bytes following
        fields = [
            (HEADER_REPLY_SERIAL, DBusVariant("u", 1)),
            (HEADER_SIGNATURE, DBusVariant("g", DBusSignature("s"))),
            (HEADER_UNIX_FDS, DBusVariant("u", 1)),
        ]
        _hf = marshal_body("a(yv)", [fields])[0]; header_fields = _hf[:4] + _hf[8:]
        hdr_prefix = struct.pack("<BBBBII", ord("l"), MSG_TYPE_METHOD_RETURN, 0, 1, len(bad_body), 2)
        hdr = hdr_prefix + header_fields
        pad = (8 - (len(hdr) % 8)) % 8
        raw = bytearray(hdr + (b"\x00" * pad) + bad_body)

        fds_queue: deque[int] = deque([r_fd])
        with pytest.raises((ValueError, struct.error)):
            try_decode_message(raw, fds_queue)
        assert _is_fd_closed(r_fd), "try_decode_message leaked msg_fds when unmarshal_body raised"
    finally:
        if not _is_fd_closed(r_fd):
            os.close(r_fd)
