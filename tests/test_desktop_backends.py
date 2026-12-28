"""Comprehensive offline unit tests for Sprint 2 desktop backends."""

from __future__ import annotations

from collections import deque
import io
import os
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Sequence

from PIL import Image
import pytest

from core.desktop import (
    AXIS_HORIZONTAL,
    AXIS_VERTICAL,
    BTN_LEFT,
    BTN_MIDDLE,
    BTN_RIGHT,
    CURSOR_EMBEDDED,
    DEVICES_KEYBOARD_POINTER,
    PERSIST_NONE,
    PERSIST_REVOKE,
    SOURCE_MONITOR,
    SOURCE_VIRTUAL,
    SOURCE_WINDOW,
    AtSpiGrounder,
    DBusError,
    DBusMessage,
    DBusObjectPath,
    DBusVariant,
    GlobalShortcutWatcher,
    JpegStreamParser,
    PipeWireCaptureError,
    PipeWireFrameGrabber,
    PortalCancelledError,
    PortalDesktopBackend,
    X11FallbackBackend,
    X11FallbackError,
    is_x11_fallback_available,
    keysym_to_xdotool_arg,
    map_screen_rect_to_stream_norm,
    render_desktop_overlay,
)
from core.desktop.atspi_grounding import (
    ATSPI_REGISTRY_SERVICE,
    DEFAULT_TIME_BUDGET_MS,
    STATE_ACTIVE,
    STATE_SENSITIVE,
    STATE_SHOWING,
    STATE_VISIBLE,
)
from core.desktop.dbus_client import (
    DBusClient,
    HEADER_INTERFACE,
    HEADER_MEMBER,
    HEADER_PATH,
    MSG_TYPE_METHOD_CALL,
    NO_REPLY_EXPECTED,
    encode_message,
    marshal_body,
    split_signature,
    try_decode_message,
    unmarshal_body,
)


# ---------------------------------------------------------------------------
# Helpers & Fakes
# ---------------------------------------------------------------------------


def _make_jpeg_bytes(color: tuple[int, int, int] = (20, 120, 220), size: tuple[int, int] = (32, 24)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class FakeDBusClient:
    """In-memory fake D-Bus client for offline portal & AT-SPI2 tests."""

    def __init__(self, unique_name: str = ":1.42") -> None:
        self.unique_name = unique_name
        self.calls: list[tuple[str, str, str, str, str, list[Any]]] = []
        self._handlers: dict[int, tuple[dict[str, str | None], Callable[[DBusMessage], None]]] = {}
        self._next_sub_id = 1
        self._call_handler: Callable[[str, str, str, str, str, list[Any]], list[Any]] | None = None
        self.closed = False

    def set_call_handler(
        self, fn: Callable[[str, str, str, str, str, list[Any]], list[Any]]
    ) -> None:
        self._call_handler = fn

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
    ) -> list[Any]:
        arg_list = list(args)
        self.calls.append((destination, path, interface, member, signature, arg_list))
        if self._call_handler is None:
            return []
        return self._call_handler(destination, path, interface, member, signature, arg_list)

    def add_signal_handler(
        self,
        callback: Callable[[DBusMessage], None],
        *,
        sender: str | None = None,
        interface: str | None = None,
        member: str | None = None,
        path: str | None = None,
    ) -> int:
        sub_id = self._next_sub_id
        self._next_sub_id += 1
        self._handlers[sub_id] = (
            {"sender": sender, "interface": interface, "member": member, "path": path},
            callback,
        )
        return sub_id

    def remove_signal_handler(self, sub_id: int) -> None:
        self._handlers.pop(sub_id, None)

    def emit_signal(
        self,
        *,
        path: str,
        interface: str,
        member: str,
        body: list[Any],
        sender: str = "org.freedesktop.portal.Desktop",
    ) -> None:
        msg = DBusMessage(
            msg_type=4,
            flags=0,
            serial=1,
            headers={
                HEADER_PATH: DBusObjectPath(path),
                HEADER_INTERFACE: interface,
                HEADER_MEMBER: member,
            },
            body=body,
        )
        for filt, cb in list(self._handlers.values()):
            if filt["interface"] and filt["interface"] != interface:
                continue
            if filt["member"] and filt["member"] != member:
                continue
            if filt["path"] and filt["path"] != path:
                continue
            cb(msg)

    def close(self) -> None:
        self.closed = True
        self._handlers.clear()


# ---------------------------------------------------------------------------
# 1. dbus_client.py wire codec tests
# ---------------------------------------------------------------------------


def test_dbus_split_signature_and_roundtrips():
    assert split_signature("oa(sa{sv})sa{sv}") == ["o", "a(sa{sv})", "s", "a{sv}"]
    assert split_signature("a(ua{sv})") == ["a(ua{sv})"]
    assert split_signature("(iiii)") == ["(iiii)"]

    # Complex a{sv} + a(ua{sv}) + a(sa{sv}) + a(so) + (iiii) + au
    sig = "a{sv}a(ua{sv})a(sa{sv})a(so)(iiii)au"
    args = [
        {
            "types": DBusVariant("u", 3),
            "multiple": DBusVariant("b", False),
            "restore_token": DBusVariant("s", "tok-123"),
        },
        [
            (
                99,
                {
                    "size": DBusVariant("(ii)", (1920, 1080)),
                    "logical_size": DBusVariant("(ii)", (1280, 720)),
                    "source_type": DBusVariant("u", 4),
                },
            )
        ],
        [
            (
                "amity_desktop_stop",
                {
                    "description": DBusVariant("s", "Stop control"),
                    "preferred_trigger": DBusVariant("s", "CTRL+SHIFT+Escape"),
                },
            )
        ],
        [
            (":1.5", DBusObjectPath("/org/a11y/atspi/accessible/1")),
        ],
        (10, 20, 300, 400),
        [0x11000002, 0x01800000],
    ]
    raw, fds = marshal_body(sig, args)
    assert fds == []
    unpacked = unmarshal_body(sig, raw)
    assert unpacked[0] == {"types": 3, "multiple": False, "restore_token": "tok-123"}
    assert unpacked[1] == [(99, {"size": (1920, 1080), "logical_size": (1280, 720), "source_type": 4})]
    assert unpacked[2] == [("amity_desktop_stop", {"description": "Stop control", "preferred_trigger": "CTRL+SHIFT+Escape"})]
    assert unpacked[3] == [(":1.5", DBusObjectPath("/org/a11y/atspi/accessible/1"))]
    assert unpacked[4] == (10, 20, 300, 400)
    assert unpacked[5] == [0x11000002, 0x01800000]


def test_dbus_empty_struct_array_alignment_and_fd_message_roundtrip():
    # Empty a(ua{sv}) followed by u must align to 8 bytes after array length.
    raw, _ = marshal_body("a(ua{sv})u", [[], 77])
    assert unmarshal_body("a(ua{sv})u", raw) == [[], 77]

    # Full message encode/decode with UNIX_FDS header & FD index resolution.
    payload, fds = encode_message(
        MSG_TYPE_METHOD_CALL,
        7,
        headers={HEADER_PATH: DBusObjectPath("/test"), HEADER_MEMBER: "Open"},
        signature="h",
        args=[42],
    )
    assert fds == [42]
    buf = bytearray(payload[:10])
    assert try_decode_message(buf, deque([105])) is None
    buf.extend(payload[10:])
    msg = try_decode_message(buf, deque([105]))
    assert msg is not None
    assert msg.body == [105]
    assert msg.fds == [105]
    assert len(buf) == 0


# ---------------------------------------------------------------------------
# 2. PortalDesktopBackend tests
# ---------------------------------------------------------------------------


def _wire_portal_bus(
    bus: FakeDBusClient,
    *,
    streams: list[tuple[int, dict[str, Any]]] | None = None,
    new_restore_token: str | None = "rotated-token-2",
    clipboard_enabled: bool = True,
    clipboard_supported: bool = True,
    start_response_code: int = 0,
    pw_fd: int = 17,
) -> None:
    session_path = "/org/freedesktop/portal/desktop/session/1_42/amity_sess"
    stream_payload = (
        [
            (
                88,
                {
                    "size": (2560, 1440),
                    "logical_size": (1280, 720),
                    "position": (0, 0),
                    "source_type": SOURCE_MONITOR,
                },
            )
        ]
        if streams is None
        else streams
    )

    def handle(dest, path, iface, member, sig, args):
        if iface == "org.freedesktop.portal.RemoteDesktop" and member == "CreateSession":
            opts = args[0]
            tok = opts["handle_token"].value
            req_path = f"/org/freedesktop/portal/desktop/request/1_42/{tok}"
            threading.Timer(
                0.005,
                lambda: bus.emit_signal(
                    path=req_path,
                    interface="org.freedesktop.portal.Request",
                    member="Response",
                    body=[0, {"session_handle": DBusObjectPath(session_path)}],
                ),
            ).start()
            return [DBusObjectPath(req_path)]

        if iface == "org.freedesktop.portal.RemoteDesktop" and member == "SelectDevices":
            opts = args[1]
            tok = opts["handle_token"].value
            req_path = f"/org/freedesktop/portal/desktop/request/1_42/{tok}"
            threading.Timer(
                0.005,
                lambda: bus.emit_signal(
                    path=req_path,
                    interface="org.freedesktop.portal.Request",
                    member="Response",
                    body=[0, {}],
                ),
            ).start()
            return [DBusObjectPath(req_path)]

        if iface == "org.freedesktop.portal.ScreenCast" and member == "SelectSources":
            opts = args[1]
            tok = opts["handle_token"].value
            req_path = f"/org/freedesktop/portal/desktop/request/1_42/{tok}"
            threading.Timer(
                0.005,
                lambda: bus.emit_signal(
                    path=req_path,
                    interface="org.freedesktop.portal.Request",
                    member="Response",
                    body=[0, {}],
                ),
            ).start()
            return [DBusObjectPath(req_path)]

        if iface == "org.freedesktop.portal.Clipboard" and member == "RequestClipboard":
            if not clipboard_supported:
                raise DBusError("org.freedesktop.DBus.Error.UnknownMethod", "No clipboard")
            return []

        if iface == "org.freedesktop.portal.RemoteDesktop" and member == "Start":
            opts = args[2]
            tok = opts["handle_token"].value
            req_path = f"/org/freedesktop/portal/desktop/request/1_42/{tok}"
            res_map: dict[str, Any] = {
                "devices": DEVICES_KEYBOARD_POINTER,
                "streams": stream_payload,
                "clipboard_enabled": clipboard_enabled,
            }
            if new_restore_token:
                res_map["restore_token"] = new_restore_token
            threading.Timer(
                0.005,
                lambda: bus.emit_signal(
                    path=req_path,
                    interface="org.freedesktop.portal.Request",
                    member="Response",
                    body=[start_response_code, res_map],
                ),
            ).start()
            return [DBusObjectPath(req_path)]

        if iface == "org.freedesktop.portal.ScreenCast" and member == "OpenPipeWireRemote":
            return [pw_fd]

        return []

    bus.set_call_handler(handle)


def test_portal_combined_lifecycle_persist_and_token_rotation():
    bus = FakeDBusClient()
    _wire_portal_bus(bus, new_restore_token="rotated-tok-99")
    rotated: list[str] = []
    interrupts: list[str] = []

    backend = PortalDesktopBackend(
        dbus_client=bus,
        on_restore_token=rotated.append,
        on_user_interrupt=interrupts.append,
        request_timeout=2.0,
    )
    info = backend.start(
        target="monitor",
        persist_session=True,
        restore_token="old-tok-1",
    )

    assert info.pipewire_fd == 17
    assert info.devices == DEVICES_KEYBOARD_POINTER
    assert info.clipboard_enabled is True
    assert info.restore_token == "rotated-tok-99"
    assert rotated == ["rotated-tok-99"]
    assert info.primary_stream.node_id == 88
    assert info.primary_stream.size == (2560, 1440)
    assert info.primary_stream.logical_size == (1280, 720)

    # Verify exact portal call ordering.
    method_order = [(iface, member) for _, _, iface, member, _, _ in bus.calls]
    assert method_order == [
        ("org.freedesktop.portal.RemoteDesktop", "CreateSession"),
        ("org.freedesktop.portal.RemoteDesktop", "SelectDevices"),
        ("org.freedesktop.portal.ScreenCast", "SelectSources"),
        ("org.freedesktop.portal.Clipboard", "RequestClipboard"),
        ("org.freedesktop.portal.RemoteDesktop", "Start"),
        ("org.freedesktop.portal.ScreenCast", "OpenPipeWireRemote"),
    ]

    # Verify persist_mode & restore_token are strictly on SelectDevices, NEVER SelectSources.
    dev_opts = bus.calls[1][5][1]
    assert dev_opts["types"] == DBusVariant("u", DEVICES_KEYBOARD_POINTER)
    assert dev_opts["persist_mode"] == DBusVariant("u", PERSIST_REVOKE)
    assert dev_opts["restore_token"] == DBusVariant("s", "old-tok-1")

    src_opts = bus.calls[2][5][1]
    assert src_opts["types"] == DBusVariant("u", SOURCE_MONITOR)
    assert src_opts["multiple"] == DBusVariant("b", False)
    assert src_opts["cursor_mode"] == DBusVariant("u", CURSOR_EMBEDDED)
    assert "persist_mode" not in src_opts
    assert "restore_token" not in src_opts

    # Session.Closed triggers user interrupt callback.
    bus.emit_signal(
        path=info.session_handle,
        interface="org.freedesktop.portal.Session",
        member="Closed",
        body=[],
    )
    assert interrupts == ["portal_session_closed"]
    assert backend.is_active is False


@pytest.mark.parametrize(
    "target,expected_bitmask",
    [
        ("monitor", SOURCE_MONITOR),
        ("window", SOURCE_WINDOW),
        ("virtual", SOURCE_VIRTUAL),
    ],
)
def test_portal_target_bitmasks_and_no_persist(target: str, expected_bitmask: int):
    bus = FakeDBusClient()
    # Omit logical_size to verify fallback to physical size.
    _wire_portal_bus(
        bus,
        streams=[(55, {"size": (1920, 1080), "source_type": expected_bitmask})],
        new_restore_token=None,
        clipboard_supported=False,
        clipboard_enabled=False,
    )
    backend = PortalDesktopBackend(dbus_client=bus, request_timeout=2.0)
    info = backend.start(target=target, persist_session=False, restore_token="ignored-tok")

    dev_opts = bus.calls[1][5][1]
    assert dev_opts["persist_mode"] == DBusVariant("u", PERSIST_NONE)
    assert "restore_token" not in dev_opts

    src_opts = bus.calls[2][5][1]
    assert src_opts["types"] == DBusVariant("u", expected_bitmask)
    assert info.primary_stream.logical_size == (1920, 1080)
    assert info.clipboard_enabled is False


def test_portal_cancelled_and_input_methods():
    bus = FakeDBusClient()
    _wire_portal_bus(bus, start_response_code=1)
    backend = PortalDesktopBackend(dbus_client=bus, request_timeout=2.0)
    with pytest.raises(PortalCancelledError):
        backend.start(target="monitor")

    # Now start succeeding session and verify all Notify* & clipboard calls.
    bus2 = FakeDBusClient()
    _wire_portal_bus(bus2)
    backend2 = PortalDesktopBackend(dbus_client=bus2, request_timeout=2.0)
    backend2.start(target="virtual")
    bus2.calls.clear()

    backend2.notify_pointer_motion_absolute(640.5, 360.25)
    backend2.notify_pointer_button(BTN_LEFT, True)
    backend2.notify_pointer_button(BTN_LEFT, False)
    backend2.notify_pointer_axis_discrete(AXIS_VERTICAL, -3)
    backend2.notify_pointer_axis(0.0, 12.5, finish=True)
    backend2.notify_keyboard_keysym(0xFF0D, True)
    backend2.notify_keyboard_keycode(28, False)
    assert backend2.set_clipboard_text("hello world") is True

    members = [(c[3], c[4], c[5]) for c in bus2.calls]
    assert members[0][0] == "NotifyPointerMotionAbsolute"
    assert members[0][1] == "oa{sv}udd"
    assert members[0][2][2:] == [88, 640.5, 360.25]

    assert members[1][0] == "NotifyPointerButton"
    assert members[1][2][2:] == [BTN_LEFT, 1]
    assert members[2][2][2:] == [BTN_LEFT, 0]

    assert members[3][0] == "NotifyPointerAxisDiscrete"
    assert members[3][2][2:] == [AXIS_VERTICAL, -3]

    assert members[4][0] == "NotifyPointerAxis"
    assert members[4][2][1] == {"finish": DBusVariant("b", True)}
    assert members[4][2][2:] == [0.0, 12.5]

    assert members[5][0] == "NotifyKeyboardKeysym"
    assert members[5][2][2:] == [0xFF0D, 1]

    assert members[6][0] == "NotifyKeyboardKeycode"
    assert members[6][2][2:] == [28, 0]

    assert members[7][0] == "SetSelection"
    backend2.close()
    assert any(c[3] == "Close" for c in bus2.calls)


# ---------------------------------------------------------------------------
# 3. GlobalShortcutWatcher tests
# ---------------------------------------------------------------------------


def test_global_shortcut_watcher_bind_and_activate():
    bus = FakeDBusClient()
    gs_session = "/org/freedesktop/portal/desktop/session/1_42/gs_1"

    def handle(dest, path, iface, member, sig, args):
        if iface == "org.freedesktop.portal.GlobalShortcuts" and member == "CreateSession":
            tok = args[0]["handle_token"].value
            req_path = f"/org/freedesktop/portal/desktop/request/1_42/{tok}"
            threading.Timer(
                0.005,
                lambda: bus.emit_signal(
                    path=req_path,
                    interface="org.freedesktop.portal.Request",
                    member="Response",
                    body=[0, {"session_handle": DBusObjectPath(gs_session)}],
                ),
            ).start()
            return [DBusObjectPath(req_path)]
        if iface == "org.freedesktop.portal.GlobalShortcuts" and member == "BindShortcuts":
            tok = args[3]["handle_token"].value
            req_path = f"/org/freedesktop/portal/desktop/request/1_42/{tok}"
            threading.Timer(
                0.005,
                lambda: bus.emit_signal(
                    path=req_path,
                    interface="org.freedesktop.portal.Request",
                    member="Response",
                    body=[0, {}],
                ),
            ).start()
            return [DBusObjectPath(req_path)]
        return []

    bus.set_call_handler(handle)
    interrupts: list[str] = []
    watcher = GlobalShortcutWatcher(
        dbus_client=bus,
        on_user_interrupt=interrupts.append,
        request_timeout=2.0,
    )
    assert watcher.start() is True
    assert watcher.is_active is True

    bind_call = [c for c in bus.calls if c[3] == "BindShortcuts"][0]
    assert bind_call[4] == "oa(sa{sv})sa{sv}"
    shortcuts_arg = bind_call[5][1]
    assert shortcuts_arg[0][0] == "amity_desktop_stop"
    assert shortcuts_arg[0][1]["preferred_trigger"] == DBusVariant("s", "CTRL+SHIFT+Escape")

    bus.emit_signal(
        path="/org/freedesktop/portal/desktop",
        interface="org.freedesktop.portal.GlobalShortcuts",
        member="Activated",
        body=[DBusObjectPath(gs_session), "amity_desktop_stop", 12345, {}],
    )
    assert interrupts == ["global_shortcut"]
    watcher.stop()
    assert watcher.is_active is False


def test_global_shortcut_watcher_degrades_gracefully():
    bus = FakeDBusClient()
    bus.set_call_handler(
        lambda *_: (_ for _ in ()).throw(
            DBusError("org.freedesktop.DBus.Error.UnknownInterface", "Unsupported")
        )
    )
    watcher = GlobalShortcutWatcher(dbus_client=bus, request_timeout=1.0)
    assert watcher.start() is False
    assert watcher.is_active is False


# ---------------------------------------------------------------------------
# 4. PipeWireFrameGrabber & JpegStreamParser tests
# ---------------------------------------------------------------------------


def test_jpeg_stream_parser_chunked_multiframe_and_corrupt_prefix():
    f1 = _make_jpeg_bytes((255, 0, 0), (16, 16))
    f2 = _make_jpeg_bytes((0, 255, 0), (24, 24))
    assert f1.startswith(b"\xff\xd8") and f1.endswith(b"\xff\xd9")

    parser = JpegStreamParser()
    # Corrupt prefix + split SOI (\xff | \xd8) + split EOI (\xff | \xd9) + second frame.
    stream = b"\x00\x11\x22\xff" + b"\x99garbage" + f1 + f2
    out: list[bytes] = []
    for idx in range(0, len(stream), 7):
        out.extend(parser.feed(stream[idx : idx + 7]))
    assert out == [f1, f2]
    assert parser.buffered_bytes == 0


def test_jpeg_stream_parser_split_soi_marker_and_overflow_reset():
    f1 = _make_jpeg_bytes((10, 20, 30))
    parser = JpegStreamParser(max_buffer_bytes=64)
    assert parser.feed(b"abc\xff") == []
    assert parser.buffered_bytes == 1  # trailing 0xFF preserved
    assert parser.feed(b"\xd8" + f1[2:]) == [f1]

    # Oversized incomplete frame resets cleanly without OOM.
    assert parser.feed(b"\xff\xd8" + b"A" * 80) == []
    assert parser.buffered_bytes == 0


def test_pipewire_frame_grabber_command_image_and_stop_reaps_fd():
    r_fd, w_fd = os.pipe()
    os.close(w_fd)  # Keep r_fd open so grabber.stop() closes it.

    jpeg_frame = _make_jpeg_bytes((12, 180, 90), (40, 30))
    spawned: dict[str, Any] = {}

    class FakePipe:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = deque(chunks)
            self._closed_event = threading.Event()
            self.closed = False

        def read1(self, _n: int) -> bytes:
            if self._chunks:
                time.sleep(0.005)
                return self._chunks.popleft()
            self._closed_event.wait(timeout=5.0)
            return b""

        def close(self) -> None:
            self.closed = True
            self._closed_event.set()

    class FakePopen:
        def __init__(self, cmd, stdout=None, stderr=None, pass_fds=()):
            spawned["cmd"] = cmd
            spawned["pass_fds"] = pass_fds
            self.stdout = FakePipe([jpeg_frame[:20], jpeg_frame[20:]])
            self.stderr = io.BytesIO(b"")
            self.terminated = False
            self.waited = False
            self._rc: int | None = None

        def poll(self):
            return self._rc

        def terminate(self):
            self.terminated = True
            self._rc = 0
            self.stdout.close()

        def wait(self, timeout=None):
            self.waited = True
            if self._rc is None:
                self._rc = 0
            return self._rc

        def kill(self):
            self._rc = -9
            self.stdout.close()

    grabber = PipeWireFrameGrabber(
        r_fd,
        123,
        max_rate=4,
        jpeg_quality=90,
        popen_factory=FakePopen,
    )
    assert grabber.build_command() == [
        "gst-launch-1.0",
        "-q",
        "pipewiresrc",
        f"fd={r_fd}",
        "path=123",
        "do-timestamp=true",
        "keepalive-time=150",
        "!",
        "videoconvert",
        "!",
        "videorate",
        "drop-only=true",
        "max-rate=4",
        "!",
        "jpegenc",
        "quality=90",
        "!",
        "fdsink",
        "fd=1",
    ]

    default_grabber = PipeWireFrameGrabber(
        r_fd,
        123,
        close_fd_on_stop=False,
        popen_factory=FakePopen,
    )
    assert default_grabber.max_rate == 12
    assert default_grabber.build_command() == [
        "gst-launch-1.0",
        "-q",
        "pipewiresrc",
        f"fd={r_fd}",
        "path=123",
        "do-timestamp=true",
        "keepalive-time=150",
        "!",
        "videoconvert",
        "!",
        "videorate",
        "drop-only=true",
        "max-rate=12",
        "!",
        "jpegenc",
        "quality=90",
        "!",
        "fdsink",
        "fd=1",
    ]

    grabber.start()
    assert spawned["pass_fds"] == (r_fd,)
    img = grabber.get_latest_image(timeout=2.0)
    assert img.size == (40, 30)
    assert img.mode == "RGB"

    grabber.stop()
    # Verify pw_fd was closed by stop().
    with pytest.raises(OSError):
        os.fstat(r_fd)


def test_pipewire_frame_grabber_early_exit_raises():
    class DeadPopen:
        def __init__(self, *_a, **_kw):
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"pipewiresrc failed")

        def poll(self):
            return 1

        def wait(self, timeout=None):
            return 1

        def terminate(self):
            pass

    grabber = PipeWireFrameGrabber(
        99,
        1,
        close_fd_on_stop=False,
        popen_factory=DeadPopen,
    )
    grabber.start()
    with pytest.raises(PipeWireCaptureError, match="pipewiresrc failed"):
        grabber.wait_for_frame(timeout=1.0)
    grabber.stop()


# ---------------------------------------------------------------------------
# 5. AtSpiGrounder tests
# ---------------------------------------------------------------------------


def test_atspi_grounder_unavailable_returns_empty():
    session_bus = FakeDBusClient()
    session_bus.set_call_handler(
        lambda *_: (_ for _ in ()).throw(
            DBusError("org.freedesktop.DBus.Error.ServiceUnknown", "No org.a11y.Bus")
        )
    )
    grounder = AtSpiGrounder(session_bus=session_bus)
    assert grounder.is_available() is False
    assert grounder.list_open_windows() == []
    assert grounder.extract_active_window_elements() == []


def test_atspi_grounder_extracts_active_window_and_maps_coords():
    def state_mask(*bits: int) -> list[int]:
        w0 = 0
        for b in bits:
            w0 |= 1 << b
        return [w0, 0]

    visible_active = state_mask(STATE_ACTIVE, STATE_VISIBLE, STATE_SHOWING, STATE_SENSITIVE)
    visible_interactive = state_mask(STATE_VISIBLE, STATE_SHOWING, STATE_SENSITIVE)
    hidden_widget = state_mask(STATE_SENSITIVE)

    tree: dict[tuple[str, str], dict[str, Any]] = {
        ("org.a11y.atspi.Registry", "/org/a11y/atspi/accessible/root"): {
            "children": [(":1.9", "/app/1")],
        },
        (":1.9", "/app/1"): {
            "name": "Files",
            "children": [(":1.9", "/win/1")],
        },
        (":1.9", "/win/1"): {
            "name": "Home",
            "role": "frame",
            "state": visible_active,
            "children": [
                (":1.9", "/btn/open"),
                (":1.9", "/btn/hidden"),
                (":1.9", "/btn/offscreen"),
                (":1.9", "/panel/box"),
            ],
        },
        (":1.9", "/btn/open"): {
            "name": "Open",
            "role": "push button",
            "state": visible_interactive,
            "extents": (1100, 100, 100, 50),  # inside stream origin (1000, 0) 1000x500 -> (100, 200)-(200, 300)
            "children": [],
        },
        (":1.9", "/btn/hidden"): {
            "name": "Hidden",
            "role": "push button",
            "state": hidden_widget,
            "extents": (1100, 100, 50, 20),
            "children": [],
        },
        (":1.9", "/btn/offscreen"): {
            "name": "OtherMonitor",
            "role": "push button",
            "state": visible_interactive,
            "extents": (100, 100, 50, 20),
            "children": [],
        },
        (":1.9", "/panel/box"): {
            "name": "Container",
            "role": "panel",
            "state": visible_interactive,
            "children": [(":1.9", "/entry/search")],
        },
        (":1.9", "/entry/search"): {
            "name": "Search",
            "role": "entry",
            "state": visible_interactive,
            "extents": (1500, 250, 250, 50),  # -> (500, 500)-(750, 600)
            "children": [],
        },
    }

    a11y_bus = FakeDBusClient()

    def a11y_call(dest, path, iface, member, sig, args):
        node = tree[(dest, path)]
        if member == "GetChildren":
            return [[(b, DBusObjectPath(p)) for b, p in node.get("children", [])]]
        if member == "GetRoleName":
            return [node.get("role", "")]
        if member == "GetState":
            return [node.get("state", [0, 0])]
        if member == "Get":
            return [node.get("name", "")]
        if member == "GetExtents":
            return [node["extents"]]
        return []

    a11y_bus.set_call_handler(a11y_call)
    grounder = AtSpiGrounder(a11y_bus=a11y_bus, max_elements=80, max_depth=12)

    windows = grounder.list_open_windows()
    assert len(windows) == 1
    assert windows[0].app_name == "Files"
    assert windows[0].title == "Home"
    assert windows[0].active is True

    elements = grounder.extract_active_window_elements(
        stream_origin=(1000, 0),
        stream_size=(1000, 500),
    )
    assert len(elements) == 2
    assert elements[0].id == 1
    assert elements[0].label == "push button: Open"
    assert (elements[0].x1, elements[0].y1, elements[0].x2, elements[0].y2) == (100.0, 200.0, 200.0, 300.0)
    assert elements[1].id == 2
    assert elements[1].label == "entry: Search"
    assert (elements[1].x1, elements[1].y1, elements[1].x2, elements[1].y2) == (500.0, 500.0, 750.0, 600.0)

    # Compatible with Sprint 1 overlay renderer.
    rendered = render_desktop_overlay(Image.new("RGB", (400, 200)), mode="som", elements=elements)
    assert rendered.size == (400, 200)
    assert map_screen_rect_to_stream_norm(0, 0, 0, 10, (0, 0), (1000, 1000)) is None


# ---------------------------------------------------------------------------
# 6. X11FallbackBackend tests
# ---------------------------------------------------------------------------


def test_x11_fallback_availability_and_operations():
    which_ok = lambda name: f"/usr/bin/{name}" if name in ("xdotool", "scrot") else None
    which_missing = lambda name: None

    assert is_x11_fallback_available(env={"XDG_SESSION_TYPE": "wayland", "DISPLAY": ":0"}, which=which_ok) is False
    assert is_x11_fallback_available(env={"XDG_SESSION_TYPE": "x11", "DISPLAY": ""}, which=which_ok) is False
    assert is_x11_fallback_available(env={"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"}, which=which_missing) is False
    assert is_x11_fallback_available(env={"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"}, which=which_ok) is True

    recorded: list[list[str]] = []

    def fake_run(argv, capture_output=True, text=True, timeout=5.0, check=False):
        recorded.append(argv)
        if argv[:2] == ["xdotool", "getdisplaygeometry"]:
            return SimpleNamespace(returncode=0, stdout="1920 1080\n", stderr="")
        if argv[0] == "scrot":
            Image.new("RGB", (64, 48), (90, 90, 90)).save(argv[2], format="PNG")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    x11 = X11FallbackBackend(
        env={"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"},
        which=which_ok,
        run_cmd=fake_run,
    )
    assert x11.start() == (1920, 1080)
    img = x11.capture_image()
    assert img.size == (64, 48)

    x11.notify_pointer_motion_absolute(120.4, 340.6)
    x11.notify_pointer_button(BTN_LEFT, True)
    x11.notify_pointer_button(BTN_RIGHT, False)
    x11.notify_pointer_button(BTN_MIDDLE, True)
    x11.notify_pointer_axis_discrete(AXIS_VERTICAL, -2)
    x11.notify_pointer_axis_discrete(AXIS_HORIZONTAL, 3)
    x11.notify_keyboard_keysym(0xFF0D, True)
    x11.notify_keyboard_keysym(0x01000000 | ord("€"), False)

    assert keysym_to_xdotool_arg(0xFF0D) == "0xff0d"
    assert keysym_to_xdotool_arg(0x01000000 | ord("€")) == "U20AC"
    assert ["xdotool", "mousemove", "120", "341"] in recorded
    assert ["xdotool", "mousedown", "1"] in recorded
    assert ["xdotool", "mouseup", "3"] in recorded
    assert ["xdotool", "mousedown", "2"] in recorded
    assert ["xdotool", "click", "--repeat", "2", "4"] in recorded
    assert ["xdotool", "click", "--repeat", "3", "7"] in recorded
    assert ["xdotool", "keydown", "0xff0d"] in recorded
    assert ["xdotool", "keyup", "U20AC"] in recorded

    x11.close()
    with pytest.raises(X11FallbackError):
        x11.notify_pointer_motion_absolute(0, 0)


def test_global_shortcut_watcher_registers_host_app_id_and_reads_trigger(monkeypatch):
    monkeypatch.setattr("os.path.exists", lambda p: False if p == "/.flatpak-info" else True)
    bus = FakeDBusClient()
    gs_session = "/org/freedesktop/portal/desktop/session/1_42/gs_host"
    registered_ids: list[str] = []

    def handle(dest, path, iface, member, sig, args):
        if iface == "org.freedesktop.host.portal.Registry" and member == "Register":
            registered_ids.append(args[0])
            if args[0] == "com.openamity.OpenAmity":
                raise DBusError("org.freedesktop.portal.Error.Failed", "App info not found")
            return []
        if iface == "org.freedesktop.portal.GlobalShortcuts" and member == "CreateSession":
            tok = args[0]["handle_token"].value
            req_path = f"/org/freedesktop/portal/desktop/request/1_42/{tok}"
            threading.Timer(
                0.005,
                lambda: bus.emit_signal(
                    path=req_path,
                    interface="org.freedesktop.portal.Request",
                    member="Response",
                    body=[0, {"session_handle": DBusObjectPath(gs_session)}],
                ),
            ).start()
            return [DBusObjectPath(req_path)]
        if iface == "org.freedesktop.portal.GlobalShortcuts" and member == "BindShortcuts":
            tok = args[3]["handle_token"].value
            req_path = f"/org/freedesktop/portal/desktop/request/1_42/{tok}"
            threading.Timer(
                0.005,
                lambda: bus.emit_signal(
                    path=req_path,
                    interface="org.freedesktop.portal.Request",
                    member="Response",
                    body=[
                        0,
                        {
                            "shortcuts": [
                                (
                                    "amity_desktop_stop",
                                    {"trigger_description": DBusVariant("s", "Ctrl+Shift+Escape")},
                                )
                            ]
                        },
                    ],
                ),
            ).start()
            return [DBusObjectPath(req_path)]
        return []

    bus.set_call_handler(handle)
    watcher = GlobalShortcutWatcher(dbus_client=bus, request_timeout=2.0)
    assert watcher.start() is True
    assert registered_ids == ["com.openamity.OpenAmity", "com.openamity.OpenAmity.Devel"]
    assert watcher.trigger_description == "Ctrl+Shift+Escape"
    watcher.stop()


def test_atspi_grounder_skips_gnome_shell_main_stage():
    from core.desktop.atspi_grounding import WindowInfo

    class _MockAtSpiBus:
        def call(self, dest, path, iface, member, sig="", args=(), timeout=1.0):
            if member == "GetChildren":
                if path == "/win/nautilus":
                    return [[("org.gnome.Nautilus", DBusObjectPath("/btn/1"))]]
                return [[]]
            if member == "GetState":
                return [[(1 << STATE_VISIBLE) | (1 << STATE_SHOWING) | (1 << STATE_SENSITIVE)]]
            if member == "GetRoleName":
                return ["push button"]
            if member == "GetExtents":
                return [(100, 100, 80, 40)]
            if member == "Get" and args == ["org.a11y.atspi.Accessible", "Name"]:
                return ["Downloads"]
            return []

        def close(self):
            pass

    grounder = AtSpiGrounder(a11y_bus=_MockAtSpiBus())
    grounder.list_open_windows = lambda **kw: [
        WindowInfo("gnome-shell", "Main stage", True, "window", ":1.1", "/shell/stage"),
        WindowInfo("org.gnome.Nautilus", "Downloads", True, "window", "org.gnome.Nautilus", "/win/nautilus"),
    ]
    els = grounder.extract_active_window_elements(stream_size=(1920, 1080))
    assert len(els) == 1
    assert els[0].label == "push button: Downloads"


def test_pipewire_frame_grabber_get_fresh_image_waits_for_next_seq():
    f1 = _make_jpeg_bytes((255, 0, 0), (16, 16))
    f2 = _make_jpeg_bytes((0, 255, 0), (16, 16))
    r_fd, w_fd = os.pipe()
    pw_r, pw_w = os.pipe()
    os.close(pw_w)

    class _FakeProc:
        def __init__(self):
            self.stdout = os.fdopen(r_fd, "rb", buffering=0)
            self.stderr = io.BytesIO(b"")
            self._rc = None

        def poll(self):
            return self._rc

        def terminate(self):
            self._rc = 0

        def wait(self, timeout=None):
            self._rc = 0
            return 0

    grabber = PipeWireFrameGrabber(
        pw_fd=pw_r,
        node_id=7,
        popen_factory=lambda *a, **kw: _FakeProc(),
    )
    grabber.start()
    try:
        os.write(w_fd, f1)
        img1 = grabber.get_latest_image(timeout=1.0)
        assert img1.getpixel((8, 8))[0] > 200
        seq1 = grabber.frame_seq
        assert seq1 >= 1

        # Push frame 2 slightly later on a background thread
        threading.Timer(0.04, lambda: os.write(w_fd, f2)).start()
        img2 = grabber.get_fresh_image(after_seq=seq1, timeout=1.0)
        assert img2.getpixel((8, 8))[1] > 200
        assert grabber.frame_seq > seq1
    finally:
        try:
            os.close(w_fd)
        except OSError:
            pass
        grabber.stop()


# ---------------------------------------------------------------------------
# 7. Phase 2: Local Backend Latency Optimisations
# ---------------------------------------------------------------------------


def test_dbus_client_call_noreply_wire_flag_and_no_blocking():
    import socket

    assert NO_REPLY_EXPECTED == 0x01
    client_sock, server_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    server_sock.settimeout(2.0)
    client = DBusClient(client_sock, unix_fd_enabled=False)
    try:
        # Must return immediately without waiting for any reply from server_sock.
        client.call_noreply(
            "org.freedesktop.portal.Desktop",
            "/org/freedesktop/portal/desktop",
            "org.freedesktop.portal.RemoteDesktop",
            "NotifyPointerMotionAbsolute",
            "oa{sv}udd",
            [DBusObjectPath("/org/freedesktop/portal/desktop/session/s1"), {}, 88, 320.5, 180.25],
        )
        assert client._pending == {}

        raw = server_sock.recv(65536)
        buf = bytearray(raw)
        msg = try_decode_message(buf, deque())
        assert msg is not None
        assert msg.msg_type == MSG_TYPE_METHOD_CALL
        assert msg.flags == NO_REPLY_EXPECTED
        assert msg.member == "NotifyPointerMotionAbsolute"
        assert msg.interface == "org.freedesktop.portal.RemoteDesktop"
        assert msg.body == [
            DBusObjectPath("/org/freedesktop/portal/desktop/session/s1"),
            {},
            88,
            320.5,
            180.25,
        ]
    finally:
        client.close()
        server_sock.close()

    with pytest.raises(ConnectionError):
        client.call_noreply("a.b", "/a", "a.b", "Ping")


def test_portal_backend_uses_call_noreply_for_motion_and_keysym_and_sync_for_others():
    class _NoReplyFakeBus(FakeDBusClient):
        def __init__(self) -> None:
            super().__init__()
            self.noreply_calls: list[tuple[str, str, str, str, str, list[Any]]] = []

        def call_noreply(
            self,
            destination: str,
            path: str,
            interface: str,
            member: str,
            signature: str = "",
            args: Sequence[Any] = (),
        ) -> None:
            self.noreply_calls.append(
                (destination, path, interface, member, signature, list(args))
            )

    bus = _NoReplyFakeBus()
    _wire_portal_bus(bus)
    backend = PortalDesktopBackend(dbus_client=bus, request_timeout=2.0)
    backend.start(target="monitor")

    # Session lifecycle calls must stay synchronous.
    assert bus.noreply_calls == []
    bus.calls.clear()

    backend.notify_pointer_motion_absolute(512.0, 256.0)
    backend.notify_keyboard_keysym(0xFF0D, True)
    backend.notify_keyboard_keysym(0xFF0D, False)
    backend.notify_pointer_button(BTN_LEFT, True)
    backend.notify_pointer_button(BTN_LEFT, False)
    backend.notify_pointer_axis_discrete(AXIS_VERTICAL, -3)
    backend.notify_pointer_axis(0.0, 10.0, finish=True)
    backend.notify_keyboard_keycode(28, True)
    assert backend.set_clipboard_text("fast-path") is True

    assert [c[3] for c in bus.noreply_calls] == [
        "NotifyPointerMotionAbsolute",
        "NotifyKeyboardKeysym",
        "NotifyKeyboardKeysym",
    ]
    assert bus.noreply_calls[0][5][2:] == [88, 512.0, 256.0]
    assert bus.noreply_calls[1][5][2:] == [0xFF0D, 1]
    assert bus.noreply_calls[2][5][2:] == [0xFF0D, 0]

    assert [c[3] for c in bus.calls] == [
        "NotifyPointerButton",
        "NotifyPointerButton",
        "NotifyPointerAxisDiscrete",
        "NotifyPointerAxis",
        "NotifyKeyboardKeycode",
        "SetSelection",
    ]

    backend.close()
    assert bus.calls[-1][3] == "Close"


def test_atspi_grounder_active_window_cache_state_first_early_exit_and_budget():
    assert DEFAULT_TIME_BUDGET_MS == 200
    assert AtSpiGrounder().time_budget_ms == 200

    def state_mask(*bits: int) -> list[int]:
        w0 = 0
        for b in bits:
            w0 |= 1 << b
        return [w0, 0]

    active_vis = state_mask(STATE_ACTIVE, STATE_VISIBLE, STATE_SHOWING, STATE_SENSITIVE)
    inactive_vis = state_mask(STATE_VISIBLE, STATE_SHOWING, STATE_SENSITIVE)

    tree: dict[tuple[str, str], dict[str, Any]] = {
        (ATSPI_REGISTRY_SERVICE, "/org/a11y/atspi/accessible/root"): {
            "children": [
                (":1.shell", "/app/shell"),
                (":1.bg", "/app/bg"),
                (":1.ed", "/app/ed"),
                (":1.late", "/app/late"),
            ],
        },
        (":1.shell", "/app/shell"): {"name": "gnome-shell", "children": [(":1.shell", "/win/stage")]},
        (":1.shell", "/win/stage"): {
            "name": "Main stage",
            "role": "window",
            "state": active_vis,
            "children": [],
        },
        (":1.bg", "/app/bg"): {"name": "BackgroundApp", "children": [(":1.bg", "/win/bg")]},
        (":1.bg", "/win/bg"): {
            "name": "Hidden Window",
            "role": "frame",
            "state": inactive_vis,
            "children": [],
        },
        (":1.ed", "/app/ed"): {"name": "Editor", "children": [(":1.ed", "/win/ed")]},
        (":1.ed", "/win/ed"): {
            "name": "notes.md",
            "role": "frame",
            "state": active_vis,
            "children": [(":1.ed", "/b1"), (":1.ed", "/b2"), (":1.ed", "/b3")],
        },
        (":1.ed", "/b1"): {
            "name": "Save",
            "role": "push button",
            "state": inactive_vis,
            "extents": (10, 10, 80, 30),
            "children": [],
        },
        (":1.ed", "/b2"): {
            "name": "Open",
            "role": "push button",
            "state": inactive_vis,
            "extents": (100, 10, 80, 30),
            "children": [],
        },
        (":1.ed", "/b3"): {
            "name": "Close",
            "role": "push button",
            "state": inactive_vis,
            "extents": (200, 10, 80, 30),
            "children": [],
        },
        (":1.late", "/app/late"): {"name": "LaterApp", "children": [(":1.late", "/win/late")]},
        (":1.late", "/win/late"): {
            "name": "Browser",
            "role": "frame",
            "state": inactive_vis,
            "children": [(":1.late", "/l1"), (":1.late", "/l2"), (":1.late", "/l3")],
        },
        (":1.late", "/l1"): {
            "name": "Back",
            "role": "push button",
            "state": inactive_vis,
            "extents": (10, 10, 40, 30),
            "children": [],
        },
        (":1.late", "/l2"): {
            "name": "Forward",
            "role": "push button",
            "state": inactive_vis,
            "extents": (60, 10, 40, 30),
            "children": [],
        },
        (":1.late", "/l3"): {
            "name": "Reload",
            "role": "push button",
            "state": inactive_vis,
            "extents": (110, 10, 40, 30),
            "children": [],
        },
    }

    a11y_bus = FakeDBusClient()

    def a11y_call(dest, path, iface, member, sig, args):
        node = tree[(dest, path)]
        if member == "GetChildren":
            return [[(b, DBusObjectPath(p)) for b, p in node.get("children", [])]]
        if member == "GetRoleName":
            return [node.get("role", "")]
        if member == "GetState":
            return [node.get("state", [0, 0])]
        if member == "Get":
            return [node.get("name", "")]
        if member == "GetExtents":
            return [node["extents"]]
        return []

    a11y_bus.set_call_handler(a11y_call)
    grounder = AtSpiGrounder(a11y_bus=a11y_bus)

    # Call 1: state-first scan skips inactive window role/name and early-exits before LaterApp.
    els1 = grounder.extract_active_window_elements(stream_size=(1000, 1000))
    assert len(els1) == 3
    assert [e.label for e in els1] == [
        "push button: Save",
        "push button: Open",
        "push button: Close",
    ]
    # BackgroundApp window checked GetState ONLY (no GetRoleName, no Get Name).
    bg_calls = [(p, m) for d, p, _i, m, _s, _a in a11y_bus.calls if d == ":1.bg"]
    assert ("/win/bg", "GetState") in bg_calls
    assert not any(m in ("GetRoleName", "Get") for _p, m in bg_calls)
    # Early-exit before LaterApp.
    assert not any(d == ":1.late" for d, *_ in a11y_bus.calls)
    # Editor window checked GetState BEFORE GetRoleName and Get Name.
    ed_win_members = [m for d, p, _i, m, _s, _a in a11y_bus.calls if d == ":1.ed" and p == "/win/ed"]
    assert ed_win_members.index("GetState") < ed_win_members.index("GetRoleName")
    assert ed_win_members.index("GetState") < ed_win_members.index("Get")

    # Call 2: cached active window fast path probes STATE_ACTIVE in 1 call (zero registry scan).
    a11y_bus.calls.clear()
    els2 = grounder.extract_active_window_elements(stream_size=(1000, 1000))
    assert len(els2) == 3
    assert a11y_bus.calls[0][0] == ":1.ed"
    assert a11y_bus.calls[0][1] == "/win/ed"
    assert a11y_bus.calls[0][3] == "GetState"
    assert not any(d == ATSPI_REGISTRY_SERVICE for d, *_ in a11y_bus.calls)

    # Call 3: focus switches from Editor to LaterApp -> cache misses, scans registry, finds LaterApp.
    tree[(":1.ed", "/win/ed")]["state"] = inactive_vis
    tree[(":1.late", "/win/late")]["state"] = active_vis
    a11y_bus.calls.clear()
    els3 = grounder.extract_active_window_elements(stream_size=(1000, 1000))
    assert [e.label for e in els3] == [
        "push button: Back",
        "push button: Forward",
        "push button: Reload",
    ]
    # First probed cached Editor, then scanned registry.
    assert a11y_bus.calls[0][0] == ":1.ed" and a11y_bus.calls[0][3] == "GetState"
    assert any(d == ATSPI_REGISTRY_SERVICE for d, *_ in a11y_bus.calls)


def test_atspi_grounder_negative_ttl_backoff_and_bypass(monkeypatch):
    fake_now = [100.0]
    monkeypatch.setattr("core.desktop.atspi_grounding.time.monotonic", lambda: fake_now[0])

    def state_mask(*bits: int) -> list[int]:
        w0 = 0
        for b in bits:
            w0 |= 1 << b
        return [w0, 0]

    active_vis = state_mask(STATE_ACTIVE, STATE_VISIBLE, STATE_SHOWING, STATE_SENSITIVE)
    inactive_vis = state_mask(STATE_VISIBLE, STATE_SHOWING, STATE_SENSITIVE)

    tree: dict[tuple[str, str], dict[str, Any]] = {
        (ATSPI_REGISTRY_SERVICE, "/org/a11y/atspi/accessible/root"): {
            "children": [(":1.canvas", "/app/canvas"), (":1.rich", "/app/rich")],
        },
        (":1.canvas", "/app/canvas"): {"name": "CanvasApp", "children": [(":1.canvas", "/win/canvas")]},
        (":1.canvas", "/win/canvas"): {
            "name": "Blank Canvas",
            "role": "frame",
            "state": active_vis,
            "children": [(":1.canvas", "/only_btn")],
        },
        (":1.canvas", "/only_btn"): {
            "name": "Menu",
            "role": "push button",
            "state": inactive_vis,
            "extents": (10, 10, 50, 30),
            "children": [],
        },
        (":1.rich", "/app/rich"): {"name": "RichApp", "children": [(":1.rich", "/win/rich")]},
        (":1.rich", "/win/rich"): {
            "name": "Toolbar",
            "role": "frame",
            "state": inactive_vis,
            "children": [(":1.rich", "/r1"), (":1.rich", "/r2"), (":1.rich", "/r3")],
        },
        (":1.rich", "/r1"): {
            "name": "One",
            "role": "push button",
            "state": inactive_vis,
            "extents": (10, 10, 50, 30),
            "children": [],
        },
        (":1.rich", "/r2"): {
            "name": "Two",
            "role": "push button",
            "state": inactive_vis,
            "extents": (70, 10, 50, 30),
            "children": [],
        },
        (":1.rich", "/r3"): {
            "name": "Three",
            "role": "push button",
            "state": inactive_vis,
            "extents": (130, 10, 50, 30),
            "children": [],
        },
    }

    a11y_bus = FakeDBusClient()

    def a11y_call(dest, path, iface, member, sig, args):
        node = tree[(dest, path)]
        if member == "GetChildren":
            return [[(b, DBusObjectPath(p)) for b, p in node.get("children", [])]]
        if member == "GetRoleName":
            return [node.get("role", "")]
        if member == "GetState":
            return [node.get("state", [0, 0])]
        if member == "Get":
            return [node.get("name", "")]
        if member == "GetExtents":
            return [node["extents"]]
        return []

    a11y_bus.set_call_handler(a11y_call)
    grounder = AtSpiGrounder(a11y_bus=a11y_bus)

    # Call 1 (t=100): < 3 elements -> returns 1 element and records 10s negative TTL backoff.
    els1 = grounder.extract_active_window_elements(stream_size=(1000, 1000), use_backoff=True)
    assert len(els1) == 1

    # Call 2 (t=102): within 10s backoff -> 1-call STATE_ACTIVE probe only, zero tree walk.
    fake_now[0] = 102.0
    a11y_bus.calls.clear()
    els2 = grounder.extract_active_window_elements(stream_size=(1000, 1000), use_backoff=True)
    assert els2 == []
    assert len(a11y_bus.calls) == 1
    assert a11y_bus.calls[0][1] == "/win/canvas" and a11y_bus.calls[0][3] == "GetState"

    # Call 3 (t=103): use_backoff=False (explicit overlay='som') bypasses backoff and walks tree.
    fake_now[0] = 103.0
    a11y_bus.calls.clear()
    els3 = grounder.extract_active_window_elements(stream_size=(1000, 1000), use_backoff=False)
    assert len(els3) == 1
    assert any(m == "GetChildren" and p == "/win/canvas" for _d, p, _i, m, _s, _a in a11y_bus.calls)

    # Call 4 (t=104): use_backoff=True is still suppressed until t=110.0.
    fake_now[0] = 104.0
    a11y_bus.calls.clear()
    assert grounder.extract_active_window_elements(stream_size=(1000, 1000), use_backoff=True) == []
    assert len(a11y_bus.calls) == 1

    # Call 5 (t=110.5): after 10s TTL expires, tree is walked again.
    fake_now[0] = 110.5
    a11y_bus.calls.clear()
    els5 = grounder.extract_active_window_elements(stream_size=(1000, 1000), use_backoff=True)
    assert len(els5) == 1
    assert any(m == "GetChildren" and p == "/win/canvas" for _d, p, _i, m, _s, _a in a11y_bus.calls)

    # Call 6 (t=111.0): switching active window to RichApp immediately extracts without waiting for CanvasApp TTL.
    fake_now[0] = 111.0
    tree[(":1.canvas", "/win/canvas")]["state"] = inactive_vis
    tree[(":1.rich", "/win/rich")]["state"] = active_vis
    els6 = grounder.extract_active_window_elements(stream_size=(1000, 1000), use_backoff=True)
    assert len(els6) == 3
