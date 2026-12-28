"""Optional source-only X11 fallback backend using ``xdotool`` and ``scrot``.

Activated ONLY when ``XDG_SESSION_TYPE=x11``, ``DISPLAY`` is set,
``org.freedesktop.portal.RemoteDesktop`` is unavailable, and both ``xdotool``
and ``scrot`` are installed on the host.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Callable, Mapping

from PIL import Image

from .keysyms import BTN_EXTRA, BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, BTN_SIDE
from .portal_backend import AXIS_HORIZONTAL, AXIS_VERTICAL

MAX_X11_SCROLL_REPEAT = 100

_EVDEV_TO_X11_BUTTON: dict[int, int] = {
    BTN_LEFT: 1,
    BTN_MIDDLE: 2,
    BTN_RIGHT: 3,
    BTN_SIDE: 8,
    BTN_EXTRA: 9,
}


class X11FallbackError(RuntimeError):
    """Raised when an X11 fallback command fails or is unavailable."""


def is_x11_fallback_available(
    *,
    env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> bool:
    """Return ``True`` only on an X11 session with ``xdotool`` and ``scrot`` installed."""
    environ = os.environ if env is None else env
    if environ.get("XDG_SESSION_TYPE", "").strip().lower() != "x11":
        return False
    if not environ.get("DISPLAY", "").strip():
        return False
    return bool(which("xdotool") and which("scrot"))


def keysym_to_xdotool_arg(keysym: int) -> str:
    """Format an X11 keysym (or ``0x01000000 | cp`` Unicode keysym) for ``xdotool``."""
    ks = int(keysym)
    if ks & 0xFF000000 == 0x01000000:
        cp = ks & 0x00FFFFFF
        return f"U{cp:04X}"
    return f"0x{ks:x}"


class X11FallbackBackend:
    """Minimal-WM X11 input and screenshot backend via ``xdotool`` + ``scrot``."""

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        which: Callable[[str], str | None] = shutil.which,
        run_cmd: Callable[..., Any] = subprocess.run,
    ) -> None:
        self._env = os.environ if env is None else env
        self._which = which
        self._run_cmd = run_cmd
        self._screen_size: tuple[int, int] | None = None
        self._active = False
        self._input_lock = threading.Lock()
        self._pressed_buttons: set[int] = set()
        self._pressed_keysyms: set[int] = set()

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def screen_size(self) -> tuple[int, int] | None:
        return self._screen_size

    def _run(self, argv: list[str], *, timeout: float = 5.0) -> str:
        try:
            proc = self._run_cmd(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except Exception as exc:
            raise X11FallbackError(f"Failed to execute {argv[0]}: {exc}") from exc
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise X11FallbackError(f"{argv[0]} exited with {proc.returncode}: {err}")
        return (proc.stdout or "").strip()

    def start(self) -> tuple[int, int]:
        """Verify X11 fallback availability and query screen geometry."""
        if not is_x11_fallback_available(env=self._env, which=self._which):
            raise X11FallbackError(
                "X11 fallback requires XDG_SESSION_TYPE=x11, DISPLAY, xdotool, and scrot"
            )
        out = self._run(["xdotool", "getdisplaygeometry"])
        parts = out.split()
        if len(parts) < 2:
            raise X11FallbackError(f"Unexpected xdotool getdisplaygeometry output: {out!r}")
        try:
            w, h = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise X11FallbackError(f"Invalid display geometry: {out!r}") from exc
        if w <= 0 or h <= 0:
            raise X11FallbackError(f"Non-positive display geometry: {(w, h)}")
        self._screen_size = (w, h)
        self._active = True
        return self._screen_size

    def capture_image(self) -> Image.Image:
        """Capture the X11 root screen via ``scrot`` into an RGB ``PIL.Image.Image``."""
        if not self._active:
            raise X11FallbackError("X11FallbackBackend is not active")
        fd, tmp_path = tempfile.mkstemp(prefix="openamity_x11_", suffix=".png")
        os.close(fd)
        try:
            self._run(["scrot", "-o", tmp_path], timeout=10.0)
            with Image.open(tmp_path) as img:
                return img.convert("RGB")
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def notify_pointer_motion_absolute(self, logical_x: float, logical_y: float) -> None:
        if not self._active:
            raise X11FallbackError("X11FallbackBackend is not active")
        x = int(round(logical_x))
        y = int(round(logical_y))
        self._run(["xdotool", "mousemove", str(x), str(y)])

    def notify_pointer_button(self, button_code: int, pressed: bool) -> None:
        x_btn = _EVDEV_TO_X11_BUTTON.get(int(button_code))
        if x_btn is None:
            raise ValueError(f"Unsupported evdev button code for X11 fallback: {button_code}")
        cmd = "mousedown" if pressed else "mouseup"
        with self._input_lock:
            if not self._active:
                raise X11FallbackError("X11FallbackBackend is not active")
            self._run(["xdotool", cmd, str(x_btn)])
            if pressed:
                self._pressed_buttons.add(x_btn)
            else:
                self._pressed_buttons.discard(x_btn)

    def notify_pointer_axis_discrete(self, axis: int, steps: int) -> None:
        if not self._active:
            raise X11FallbackError("X11FallbackBackend is not active")
        if steps == 0:
            return
        if axis == AXIS_VERTICAL:
            x_btn = 4 if steps < 0 else 5
        elif axis == AXIS_HORIZONTAL:
            x_btn = 6 if steps < 0 else 7
        else:
            raise ValueError(f"Unsupported axis {axis!r}")
        repeat = min(MAX_X11_SCROLL_REPEAT, abs(int(steps)))
        self._run(["xdotool", "click", "--repeat", str(repeat), str(x_btn)])

    def notify_keyboard_keysym(self, keysym: int, pressed: bool) -> None:
        ks = int(keysym)
        cmd = "keydown" if pressed else "keyup"
        with self._input_lock:
            if not self._active:
                raise X11FallbackError("X11FallbackBackend is not active")
            self._run(["xdotool", cmd, keysym_to_xdotool_arg(ks)])
            if pressed:
                self._pressed_keysyms.add(ks)
            else:
                self._pressed_keysyms.discard(ks)

    def close(self) -> None:
        with self._input_lock:
            was_active = self._active
            self._active = False
            buttons = sorted(self._pressed_buttons)
            keysyms = sorted(self._pressed_keysyms)
            self._pressed_buttons.clear()
            self._pressed_keysyms.clear()
            self._screen_size = None

        if was_active:
            for x_btn in buttons:
                try:
                    self._run(["xdotool", "mouseup", str(x_btn)], timeout=2.0)
                except Exception:
                    pass
            for ks in keysyms:
                try:
                    self._run(["xdotool", "keyup", keysym_to_xdotool_arg(ks)], timeout=2.0)
                except Exception:
                    pass

    def __enter__(self) -> X11FallbackBackend:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
