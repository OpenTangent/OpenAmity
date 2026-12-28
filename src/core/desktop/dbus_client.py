"""Pure-Python stdlib D-Bus wire-protocol client over AF_UNIX.

Used by ``portal_backend.py`` and ``atspi_grounding.py`` so desktop backends
work identically in both ``.venv`` and ``org.kde.Platform//6.11`` Flatpak
without ``gi``/``PyGObject``, ``dbus-python``, or ``PySide6.QtDBus`` container
unpacking/marshalling limitations.
"""

from __future__ import annotations

import array
from collections import deque
from dataclasses import dataclass, field
import os
import queue
import socket
import struct
import threading
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import unquote

# ---------------------------------------------------------------------------
# D-Bus protocol constants
# ---------------------------------------------------------------------------

MSG_TYPE_METHOD_CALL = 1
MSG_TYPE_METHOD_RETURN = 2
MSG_TYPE_ERROR = 3
MSG_TYPE_SIGNAL = 4

# D-Bus header flags
NO_REPLY_EXPECTED = 0x01

HEADER_PATH = 1
HEADER_INTERFACE = 2
HEADER_MEMBER = 3
HEADER_ERROR_NAME = 4
HEADER_REPLY_SERIAL = 5
HEADER_DESTINATION = 6
HEADER_SENDER = 7
HEADER_SIGNATURE = 8
HEADER_UNIX_FDS = 9

DBUS_SERVICE = "org.freedesktop.DBus"
DBUS_PATH = "/org/freedesktop/DBus"
DBUS_INTERFACE = "org.freedesktop.DBus"

_MAX_ARRAY_BYTES = 64 * 1024 * 1024
_MAX_FDS_PER_RECV = 16


class DBusError(RuntimeError):
    """Error returned by a remote D-Bus service."""

    def __init__(self, error_name: str, message: str = "") -> None:
        self.error_name = error_name
        self.message = message
        detail = f"{error_name}: {message}" if message else error_name
        super().__init__(detail)


@dataclass(frozen=True)
class DBusVariant:
    """Explicitly typed D-Bus variant wrapper."""

    signature: str
    value: Any


@dataclass(frozen=True)
class DBusObjectPath:
    """D-Bus object path (wire type ``o``)."""

    path: str

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.startswith("/"):
            raise ValueError(f"Invalid D-Bus object path: {self.path!r}")


@dataclass(frozen=True)
class DBusSignature:
    """D-Bus signature string (wire type ``g``)."""

    signature: str


@dataclass(frozen=True)
class DBusMessage:
    """Decoded D-Bus wire message."""

    msg_type: int
    flags: int
    serial: int
    headers: dict[int, Any]
    body: list[Any] = field(default_factory=list)
    fds: list[int] = field(default_factory=list)

    @property
    def path(self) -> str | None:
        val = self.headers.get(HEADER_PATH)
        return val.path if isinstance(val, DBusObjectPath) else val

    @property
    def interface(self) -> str | None:
        return self.headers.get(HEADER_INTERFACE)

    @property
    def member(self) -> str | None:
        return self.headers.get(HEADER_MEMBER)

    @property
    def error_name(self) -> str | None:
        return self.headers.get(HEADER_ERROR_NAME)

    @property
    def reply_serial(self) -> int | None:
        return self.headers.get(HEADER_REPLY_SERIAL)

    @property
    def sender(self) -> str | None:
        return self.headers.get(HEADER_SENDER)


# ---------------------------------------------------------------------------
# Signature parsing & alignment helpers
# ---------------------------------------------------------------------------

_BASIC_ALIGN: dict[str, int] = {
    "y": 1,
    "b": 4,
    "n": 2,
    "q": 2,
    "i": 4,
    "u": 4,
    "x": 8,
    "t": 8,
    "d": 8,
    "s": 4,
    "o": 4,
    "g": 1,
    "h": 4,
    "v": 1,
}

_STRUCT_PACK: dict[str, str] = {
    "y": "B",
    "b": "I",
    "n": "h",
    "q": "H",
    "i": "i",
    "u": "I",
    "x": "q",
    "t": "Q",
    "d": "d",
    "h": "I",
}


def split_signature(sig: str) -> list[str]:
    """Split a D-Bus signature into a list of complete single-type tokens."""
    tokens: list[str] = []
    i = 0
    n = len(sig)
    while i < n:
        ch = sig[i]
        if ch == "a":
            start = i
            i += 1
            while i < n and sig[i] == "a":
                i += 1
            if i >= n:
                raise ValueError(f"Incomplete array signature: {sig!r}")
            if sig[i] in ("(", "{"):
                open_c, close_c = sig[i], (")" if sig[i] == "(" else "}")
                depth = 1
                i += 1
                while i < n and depth > 0:
                    if sig[i] == open_c:
                        depth += 1
                    elif sig[i] == close_c:
                        depth -= 1
                    i += 1
                if depth != 0:
                    raise ValueError(f"Unbalanced container in signature: {sig!r}")
            else:
                i += 1
            tokens.append(sig[start:i])
        elif ch in ("(", "{"):
            open_c, close_c = ch, (")" if ch == "(" else "}")
            start = i
            depth = 1
            i += 1
            while i < n and depth > 0:
                if sig[i] == open_c:
                    depth += 1
                elif sig[i] == close_c:
                    depth -= 1
                i += 1
            if depth != 0:
                raise ValueError(f"Unbalanced container in signature: {sig!r}")
            tokens.append(sig[start:i])
        else:
            if ch not in _BASIC_ALIGN:
                raise ValueError(f"Unsupported D-Bus type {ch!r} in {sig!r}")
            tokens.append(ch)
            i += 1
    return tokens


def _type_alignment(token: str) -> int:
    head = token[0]
    if head in _BASIC_ALIGN:
        return _BASIC_ALIGN[head]
    if head == "a":
        return 4
    if head in ("(", "{"):
        return 8
    raise ValueError(f"Unknown D-Bus type token: {token!r}")


def _pad_buf(buf: bytearray, align: int) -> None:
    if align > 1:
        rem = len(buf) % align
        if rem:
            buf.extend(b"\x00" * (align - rem))


def _align_pos(pos: int, align: int) -> int:
    if align > 1:
        rem = pos % align
        if rem:
            return pos + (align - rem)
    return pos


def _auto_variant(val: Any) -> DBusVariant:
    if isinstance(val, DBusVariant):
        return val
    if isinstance(val, bool):
        return DBusVariant("b", val)
    if isinstance(val, int):
        return DBusVariant("i", val)
    if isinstance(val, float):
        return DBusVariant("d", val)
    if isinstance(val, str):
        return DBusVariant("s", val)
    if isinstance(val, DBusObjectPath):
        return DBusVariant("o", val)
    if isinstance(val, DBusSignature):
        return DBusVariant("g", val)
    if isinstance(val, (list, tuple)):
        if all(isinstance(x, str) for x in val):
            return DBusVariant("as", list(val))
        return DBusVariant("av", [_auto_variant(x) for x in val])
    if isinstance(val, Mapping):
        return DBusVariant("a{sv}", dict(val))
    raise TypeError(f"Cannot auto-wrap {type(val).__name__} as D-Bus variant")


# ---------------------------------------------------------------------------
# Wire marshalling / unmarshalling
# ---------------------------------------------------------------------------


def _marshal_value(buf: bytearray, token: str, val: Any, fds: list[int]) -> None:
    head = token[0]
    if head in _STRUCT_PACK:
        _pad_buf(buf, _BASIC_ALIGN[head])
        if head == "b":
            buf.extend(struct.pack("<I", 1 if val else 0))
        elif head == "h":
            fd_int = int(val)
            fds.append(fd_int)
            buf.extend(struct.pack("<I", len(fds) - 1))
        else:
            buf.extend(struct.pack("<" + _STRUCT_PACK[head], val))
        return

    if head in ("s", "o"):
        s = val.path if isinstance(val, DBusObjectPath) else str(val)
        encoded = s.encode("utf-8")
        _pad_buf(buf, 4)
        buf.extend(struct.pack("<I", len(encoded)))
        buf.extend(encoded)
        buf.append(0)
        return

    if head == "g":
        s = val.signature if isinstance(val, DBusSignature) else str(val)
        encoded = s.encode("ascii")
        if len(encoded) > 255:
            raise ValueError(f"D-Bus signature too long: {s!r}")
        buf.append(len(encoded))
        buf.extend(encoded)
        buf.append(0)
        return

    if head == "v":
        variant = _auto_variant(val)
        _marshal_value(buf, "g", variant.signature, fds)
        inner_tokens = split_signature(variant.signature)
        if len(inner_tokens) != 1:
            raise ValueError(f"Variant signature must be single type, got {variant.signature!r}")
        _marshal_value(buf, inner_tokens[0], variant.value, fds)
        return

    if head == "a":
        elem_token = token[1:]
        _pad_buf(buf, 4)
        len_pos = len(buf)
        buf.extend(b"\x00\x00\x00\x00")
        # D-Bus spec: array payload is ALWAYS aligned to element alignment,
        # even when the array is empty (byte length == 0).
        _pad_buf(buf, _type_alignment(elem_token))
        start_pos = len(buf)
        if elem_token.startswith("{"):
            items = val.items() if isinstance(val, Mapping) else val
            for k, v in items:
                _marshal_value(buf, elem_token, (k, v), fds)
        else:
            for item in val:
                _marshal_value(buf, elem_token, item, fds)
        byte_len = len(buf) - start_pos
        struct.pack_into("<I", buf, len_pos, byte_len)
        return

    if head in ("(", "{"):
        inner = token[1:-1]
        field_tokens = split_signature(inner)
        if len(field_tokens) != len(val):
            raise ValueError(
                f"Struct {token!r} expects {len(field_tokens)} fields, got {len(val)}"
            )
        _pad_buf(buf, 8)
        for ft, fv in zip(field_tokens, val):
            _marshal_value(buf, ft, fv, fds)
        return

    raise ValueError(f"Unsupported D-Bus type token: {token!r}")


def marshal_body(signature: str, args: Sequence[Any]) -> tuple[bytes, list[int]]:
    """Marshal ``args`` according to D-Bus ``signature`` (little-endian)."""
    if not signature:
        if args:
            raise ValueError("Non-empty args with empty signature")
        return b"", []
    tokens = split_signature(signature)
    if len(tokens) != len(args):
        raise ValueError(f"Signature {signature!r} expects {len(tokens)} args, got {len(args)}")
    buf = bytearray()
    fds: list[int] = []
    for tok, arg in zip(tokens, args):
        _marshal_value(buf, tok, arg, fds)
    return bytes(buf), fds


def _unmarshal_value(
    data: bytes | memoryview,
    pos: int,
    token: str,
    endian: str,
    fds: Sequence[int],
) -> tuple[Any, int]:
    head = token[0]
    if head in _STRUCT_PACK:
        pos = _align_pos(pos, _BASIC_ALIGN[head])
        fmt = endian + _STRUCT_PACK[head]
        size = struct.calcsize(fmt)
        (raw,) = struct.unpack_from(fmt, data, pos)
        pos += size
        if head == "b":
            return bool(raw), pos
        if head == "h":
            idx = int(raw)
            if not (0 <= idx < len(fds)):
                raise ValueError(
                    f"D-Bus UNIX FD index {idx} out of range (received {len(fds)} FDs)"
                )
            return fds[idx], pos
        return raw, pos

    if head in ("s", "o"):
        pos = _align_pos(pos, 4)
        (slen,) = struct.unpack_from(endian + "I", data, pos)
        pos += 4
        if pos + slen + 1 > len(data):
            raise ValueError(f"Truncated D-Bus string (need {slen + 1} bytes, have {len(data) - pos})")
        text = bytes(data[pos : pos + slen]).decode("utf-8")
        pos += slen + 1  # skip trailing NUL
        if head == "o":
            return DBusObjectPath(text), pos
        return text, pos

    if head == "g":
        if pos >= len(data):
            raise ValueError("Truncated D-Bus signature length")
        slen = data[pos]
        pos += 1
        if pos + slen + 1 > len(data):
            raise ValueError(f"Truncated D-Bus signature (need {slen + 1} bytes, have {len(data) - pos})")
        sig = bytes(data[pos : pos + slen]).decode("ascii")
        pos += slen + 1
        return DBusSignature(sig), pos

    if head == "v":
        sig_obj, pos = _unmarshal_value(data, pos, "g", endian, fds)
        inner_tokens = split_signature(sig_obj.signature)
        if len(inner_tokens) != 1:
            raise ValueError(f"Invalid variant signature: {sig_obj.signature!r}")
        val, pos = _unmarshal_value(data, pos, inner_tokens[0], endian, fds)
        return val, pos

    if head == "a":
        elem_token = token[1:]
        pos = _align_pos(pos, 4)
        (byte_len,) = struct.unpack_from(endian + "I", data, pos)
        pos += 4
        if byte_len > _MAX_ARRAY_BYTES:
            raise ValueError(f"D-Bus array exceeds max size: {byte_len}")
        pos = _align_pos(pos, _type_alignment(elem_token))
        end_pos = pos + byte_len
        if end_pos > len(data):
            raise ValueError(f"Truncated D-Bus array (need {byte_len} bytes, have {len(data) - pos})")
        if elem_token.startswith("{"):
            out_dict: dict[Any, Any] = {}
            while pos < end_pos:
                pair, pos = _unmarshal_value(data, pos, elem_token, endian, fds)
                out_dict[pair[0]] = pair[1]
            return out_dict, pos
        out_list: list[Any] = []
        while pos < end_pos:
            item, pos = _unmarshal_value(data, pos, elem_token, endian, fds)
            out_list.append(item)
        return out_list, pos

    if head in ("(", "{"):
        inner = token[1:-1]
        field_tokens = split_signature(inner)
        pos = _align_pos(pos, 8)
        items: list[Any] = []
        for ft in field_tokens:
            item, pos = _unmarshal_value(data, pos, ft, endian, fds)
            items.append(item)
        return tuple(items), pos

    raise ValueError(f"Unsupported D-Bus type token: {token!r}")


def unmarshal_body(
    signature: str,
    data: bytes | memoryview,
    *,
    endian: str = "<",
    fds: Sequence[int] = (),
) -> list[Any]:
    """Unmarshal a D-Bus message body according to ``signature``."""
    if not signature:
        return []
    tokens = split_signature(signature)
    pos = 0
    out: list[Any] = []
    for tok in tokens:
        val, pos = _unmarshal_value(data, pos, tok, endian, fds)
        out.append(val)
    return out


def encode_message(
    msg_type: int,
    serial: int,
    *,
    flags: int = 0,
    headers: Mapping[int, Any] | None = None,
    signature: str = "",
    args: Sequence[Any] = (),
) -> tuple[bytes, list[int]]:
    """Encode a complete D-Bus wire message (little-endian)."""
    body_bytes, fds = marshal_body(signature, args)
    hdr_entries: list[tuple[int, DBusVariant]] = []
    if headers:
        for code, val in headers.items():
            hdr_entries.append((int(code), _auto_variant(val)))
    if signature:
        hdr_entries.append((HEADER_SIGNATURE, DBusVariant("g", DBusSignature(signature))))
    if fds:
        hdr_entries.append((HEADER_UNIX_FDS, DBusVariant("u", len(fds))))

    hdr_buf = bytearray(struct.pack("<BBBBII", ord("l"), msg_type, flags, 1, len(body_bytes), serial))
    _marshal_value(hdr_buf, "a(yv)", hdr_entries, fds)
    _pad_buf(hdr_buf, 8)
    hdr_buf.extend(body_bytes)
    return bytes(hdr_buf), fds


def try_decode_message(
    buffer: bytearray,
    pending_fds: deque[int],
) -> DBusMessage | None:
    """Decode one D-Bus message from ``buffer`` if complete, else return ``None``."""
    if len(buffer) < 16:
        return None
    endian_byte = buffer[0]
    if endian_byte == ord("l"):
        endian = "<"
    elif endian_byte == ord("B"):
        endian = ">"
    else:
        raise ValueError(f"Invalid D-Bus endianness byte: {endian_byte!r}")

    _, msg_type, flags, version, body_len, serial, hdr_array_len = struct.unpack_from(
        endian + "BBBBIII", buffer, 0
    )
    if version != 1:
        raise ValueError(f"Unsupported D-Bus protocol version: {version}")

    hdr_total = _align_pos(16 + hdr_array_len, 8)
    total_len = hdr_total + body_len
    if len(buffer) < total_len:
        return None

    raw = bytes(buffer[:total_len])
    del buffer[:total_len]

    hdr_entries, _ = _unmarshal_value(raw, 12, "a(yv)", endian, ())
    headers: dict[int, Any] = {int(code): val for code, val in hdr_entries}

    fd_count = max(0, int(headers.get(HEADER_UNIX_FDS, 0)))
    msg_fds: list[int] = []
    for _ in range(fd_count):
        if pending_fds:
            msg_fds.append(pending_fds.popleft())

    sig_obj = headers.get(HEADER_SIGNATURE)
    sig = sig_obj.signature if isinstance(sig_obj, DBusSignature) else (sig_obj or "")
    body_view = memoryview(raw)[hdr_total:total_len]
    try:
        body = unmarshal_body(sig, body_view, endian=endian, fds=msg_fds)
    except Exception:
        _close_fds(msg_fds)
        raise
    return DBusMessage(
        msg_type=msg_type,
        flags=flags,
        serial=serial,
        headers=headers,
        body=body,
        fds=msg_fds,
    )


def _close_fds(fds: Sequence[int]) -> None:
    """Close a sequence of UNIX file descriptors, ignoring already-closed errors."""
    for fd in fds:
        try:
            os.close(int(fd))
        except OSError:
            pass


# ---------------------------------------------------------------------------
# D-Bus address & AF_UNIX client
# ---------------------------------------------------------------------------


def parse_dbus_address(address: str) -> tuple[str, str]:
    """Parse a D-Bus ``unix:`` address into ``('path' | 'abstract', target)``."""
    for entry in address.split(";"):
        entry = entry.strip()
        if not entry.startswith("unix:"):
            continue
        kv: dict[str, str] = {}
        for part in entry[5:].split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k.strip()] = unquote(v.strip())
        if "path" in kv:
            return ("path", kv["path"])
        if "abstract" in kv:
            return ("abstract", "\x00" + kv["abstract"])
    raise ValueError(f"Unsupported D-Bus address (expected unix:path or unix:abstract): {address!r}")


def _build_match_rule(
    *,
    sender: str | None = None,
    interface: str | None = None,
    member: str | None = None,
    path: str | None = None,
) -> str:
    parts = ["type='signal'"]
    if sender:
        parts.append(f"sender='{sender}'")
    if interface:
        parts.append(f"interface='{interface}'")
    if member:
        parts.append(f"member='{member}'")
    if path:
        parts.append(f"path='{path}'")
    return ",".join(parts)


@dataclass
class _SignalSubscription:
    sub_id: int
    callback: Callable[[DBusMessage], None]
    sender: str | None
    interface: str | None
    member: str | None
    path: str | None
    match_rule: str


class DBusClient:
    """Thread-safe pure-Python D-Bus client over ``AF_UNIX``."""

    def __init__(self, sock: socket.socket, *, unix_fd_enabled: bool = True) -> None:
        self._sock = sock
        self._unix_fd_enabled = unix_fd_enabled
        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._next_serial = 1
        self._next_sub_id = 1
        self._pending: dict[int, tuple[threading.Event, list[DBusMessage | BaseException]]] = {}
        self._signals: dict[int, _SignalSubscription] = {}
        self._signal_queue: queue.Queue[
            tuple[Callable[[DBusMessage], None], DBusMessage] | None
        ] = queue.Queue()
        self._closed = False
        self.unique_name: str = ""
        self._signal_thread = threading.Thread(
            target=self._signal_loop,
            name="openamity-dbus-signals",
            daemon=True,
        )
        self._signal_thread.start()
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="openamity-dbus-reader",
            daemon=True,
        )
        self._reader_thread.start()

    @classmethod
    def session_bus(cls) -> DBusClient:
        """Connect to the current user's D-Bus session bus and perform Hello."""
        addr = os.environ.get("DBUS_SESSION_BUS_ADDRESS")
        if not addr:
            addr = f"unix:path=/run/user/{os.getuid()}/bus"
        return cls.connect(addr)

    @classmethod
    def connect(cls, address: str) -> DBusClient:
        """Connect to a D-Bus daemon at ``address``, authenticate, and call Hello."""
        kind, target = parse_dbus_address(address)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(target)
            uid_hex = str(os.getuid()).encode("ascii").hex().encode("ascii")
            sock.sendall(b"\x00AUTH EXTERNAL " + uid_hex + b"\r\n")
            auth_line = _recv_line(sock)
            if not auth_line.startswith(b"OK"):
                raise ConnectionError(f"D-Bus SASL EXTERNAL auth failed: {auth_line!r}")

            sock.sendall(b"NEGOTIATE_UNIX_FD\r\n")
            fd_line = _recv_line(sock)
            unix_fd_ok = fd_line.startswith(b"AGREE_UNIX_FD")
            sock.sendall(b"BEGIN\r\n")
        except Exception:
            sock.close()
            raise

        client = cls(sock, unix_fd_enabled=unix_fd_ok)
        try:
            reply = client.call(DBUS_SERVICE, DBUS_PATH, DBUS_INTERFACE, "Hello", timeout=5.0)
            client.unique_name = str(reply[0]) if reply else ""
        except Exception:
            client.close()
            raise
        return client

    def _alloc_serial(self) -> int:
        with self._state_lock:
            s = self._next_serial
            self._next_serial += 1
            return s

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
        """Invoke a D-Bus method synchronously and return unpacked body values."""
        if self._closed:
            raise ConnectionError("D-Bus client is closed")
        if threading.current_thread() is self._reader_thread:
            raise RuntimeError(
                f"Cannot invoke synchronous DBusClient.call({interface}.{member}) from the D-Bus reader thread"
            )
        serial = self._alloc_serial()
        headers: dict[int, Any] = {
            HEADER_PATH: DBusObjectPath(path),
            HEADER_DESTINATION: destination,
            HEADER_INTERFACE: interface,
            HEADER_MEMBER: member,
        }
        payload, fds = encode_message(
            MSG_TYPE_METHOD_CALL,
            serial,
            headers=headers,
            signature=signature,
            args=args,
        )
        ev = threading.Event()
        slot: list[DBusMessage | BaseException] = []
        with self._state_lock:
            if self._closed:
                raise ConnectionError("D-Bus client is closed")
            self._pending[serial] = (ev, slot)

        aborted = True
        try:
            self._send_raw(payload, fds)
            if not ev.wait(timeout=timeout):
                raise TimeoutError(f"D-Bus call {interface}.{member} timed out after {timeout}s")
            aborted = False
        finally:
            with self._state_lock:
                self._pending.pop(serial, None)
                if aborted and slot:
                    orphaned = slot[0]
                    if isinstance(orphaned, DBusMessage) and orphaned.fds:
                        _close_fds(orphaned.fds)

        if not slot:
            raise ConnectionError("D-Bus connection closed before reply")
        item = slot[0]
        if isinstance(item, BaseException):
            raise item
        if item.msg_type == MSG_TYPE_ERROR:
            if item.fds:
                _close_fds(item.fds)
            err_name = item.error_name or "org.freedesktop.DBus.Error.Failed"
            err_msg = str(item.body[0]) if item.body else ""
            raise DBusError(err_name, err_msg)
        return item.body

    def call_noreply(
        self,
        destination: str,
        path: str,
        interface: str,
        member: str,
        signature: str = "",
        args: Sequence[Any] = (),
    ) -> None:
        """Send a fire-and-forget D-Bus method call with ``NO_REPLY_EXPECTED``."""
        if self._closed:
            raise ConnectionError("D-Bus client is closed")
        serial = self._alloc_serial()
        headers: dict[int, Any] = {
            HEADER_PATH: DBusObjectPath(path),
            HEADER_DESTINATION: destination,
            HEADER_INTERFACE: interface,
            HEADER_MEMBER: member,
        }
        payload, fds = encode_message(
            MSG_TYPE_METHOD_CALL,
            serial,
            flags=NO_REPLY_EXPECTED,
            headers=headers,
            signature=signature,
            args=args,
        )
        self._send_raw(payload, fds)

    def add_signal_handler(
        self,
        callback: Callable[[DBusMessage], None],
        *,
        sender: str | None = None,
        interface: str | None = None,
        member: str | None = None,
        path: str | None = None,
    ) -> int:
        """Subscribe to matching D-Bus signals and return a subscription ID."""
        rule = _build_match_rule(sender=sender, interface=interface, member=member, path=path)
        with self._state_lock:
            sub_id = self._next_sub_id
            self._next_sub_id += 1
            self._signals[sub_id] = _SignalSubscription(
                sub_id=sub_id,
                callback=callback,
                sender=sender,
                interface=interface,
                member=member,
                path=path,
                match_rule=rule,
            )
        try:
            self.call(DBUS_SERVICE, DBUS_PATH, DBUS_INTERFACE, "AddMatch", "s", [rule], timeout=5.0)
        except Exception:
            with self._state_lock:
                self._signals.pop(sub_id, None)
            raise
        return sub_id

    def remove_signal_handler(self, sub_id: int) -> None:
        """Unsubscribe a previously registered signal handler."""
        with self._state_lock:
            sub = self._signals.pop(sub_id, None)
        if sub is not None and not self._closed:
            try:
                if threading.current_thread() is self._reader_thread:
                    self.call_noreply(
                        DBUS_SERVICE,
                        DBUS_PATH,
                        DBUS_INTERFACE,
                        "RemoveMatch",
                        "s",
                        [sub.match_rule],
                    )
                else:
                    self.call(
                        DBUS_SERVICE,
                        DBUS_PATH,
                        DBUS_INTERFACE,
                        "RemoveMatch",
                        "s",
                        [sub.match_rule],
                        timeout=2.0,
                    )
            except Exception:
                pass

    def _send_raw(self, payload: bytes, fds: Sequence[int]) -> None:
        with self._send_lock:
            if fds:
                if not self._unix_fd_enabled:
                    raise RuntimeError("UNIX FD passing was not negotiated on this D-Bus connection")
                ancdata = [
                    (socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))
                ]
                sent = self._sock.sendmsg([payload], ancdata)
                view = memoryview(payload)[sent:]
                while len(view) > 0:
                    sent = self._sock.send(view)
                    if sent <= 0:
                        raise ConnectionError("Socket closed during send")
                    view = view[sent:]
            else:
                self._sock.sendall(payload)

    def _reader_loop(self) -> None:
        buf = bytearray()
        pending_fds: deque[int] = deque()
        try:
            while not self._closed:
                try:
                    data, ancdata, _, _ = self._sock.recvmsg(
                        65536, socket.CMSG_SPACE(_MAX_FDS_PER_RECV * 4)
                    )
                except OSError:
                    break
                if not data:
                    break
                for cmsg_level, cmsg_type, cmsg_data in ancdata:
                    if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                        arr = array.array("i")
                        arr.frombytes(
                            cmsg_data[: len(cmsg_data) - (len(cmsg_data) % arr.itemsize)]
                        )
                        pending_fds.extend(arr)
                buf.extend(data)
                while True:
                    msg = try_decode_message(buf, pending_fds)
                    if msg is None:
                        break
                    self._dispatch_message(msg)
        finally:
            for fd in pending_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fail_pending(ConnectionError("D-Bus connection closed"))

    def _signal_loop(self) -> None:
        while True:
            item = self._signal_queue.get()
            if item is None:
                break
            cb, msg = item
            if self._closed:
                continue
            try:
                cb(msg)
            except Exception:
                pass

    def _dispatch_message(self, msg: DBusMessage) -> None:
        if msg.msg_type in (MSG_TYPE_METHOD_RETURN, MSG_TYPE_ERROR):
            reply_serial = msg.reply_serial
            delivered = False
            if reply_serial is not None:
                with self._state_lock:
                    entry = self._pending.get(reply_serial)
                    if entry is not None:
                        ev, slot = entry
                        slot.append(msg)
                        ev.set()
                        delivered = True
            if not delivered and msg.fds:
                _close_fds(msg.fds)
            return

        if msg.msg_type == MSG_TYPE_SIGNAL:
            with self._state_lock:
                if self._closed:
                    if msg.fds:
                        _close_fds(msg.fds)
                    return
                subs = list(self._signals.values())
            matched: list[Callable[[DBusMessage], None]] = []
            for sub in subs:
                if sub.interface and msg.interface != sub.interface:
                    continue
                if sub.member and msg.member != sub.member:
                    continue
                if sub.path and msg.path != sub.path:
                    continue
                matched.append(sub.callback)
            if not matched:
                if msg.fds:
                    _close_fds(msg.fds)
                return
            for cb in matched:
                self._signal_queue.put((cb, msg))
            return

        if msg.fds:
            _close_fds(msg.fds)

    def _fail_pending(self, exc: BaseException) -> None:
        with self._state_lock:
            entries = list(self._pending.values())
            self._pending.clear()
        for ev, slot in entries:
            slot.append(exc)
            ev.set()

    def close(self) -> None:
        """Close the D-Bus socket and stop the background reader and signal threads."""
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            self._signals.clear()
        self._signal_queue.put(None)
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass
        self._fail_pending(ConnectionError("D-Bus client closed"))
        if threading.current_thread() is not self._reader_thread:
            self._reader_thread.join(timeout=2.0)
        if threading.current_thread() is not self._signal_thread:
            self._signal_thread.join(timeout=2.0)

    def __enter__(self) -> DBusClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _recv_line(sock: socket.socket) -> bytes:
    buf = bytearray()
    while True:
        chunk = sock.recv(1)
        if not chunk:
            raise ConnectionError("Unexpected EOF during D-Bus SASL handshake")
        buf.extend(chunk)
        if buf.endswith(b"\r\n"):
            return bytes(buf)
