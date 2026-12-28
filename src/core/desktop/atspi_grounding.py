"""Best-effort AT-SPI2 active-window accessibility extractor for Set-of-Marks.

Probes ``org.a11y.Bus`` via ``DBusClient``. In sandboxed Flatpak builds where
``org.a11y.Bus`` is not reachable, ``is_available()`` returns ``False`` and
extraction/window-listing methods return ``[]`` cleanly without raising.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import time
from typing import Any, Callable, Sequence

from .dbus_client import DBusClient, DBusError, DBusObjectPath
from .overlay import OverlayElement
from .path_sampler import NORM_MAX, NORM_MIN

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AT-SPI2 D-Bus constants
# ---------------------------------------------------------------------------

ATSPI_BUS_SERVICE = "org.a11y.Bus"
ATSPI_BUS_PATH = "/org/a11y/bus"
ATSPI_BUS_IFACE = "org.a11y.Bus"

ATSPI_REGISTRY_SERVICE = "org.a11y.atspi.Registry"
ATSPI_ROOT_PATH = "/org/a11y/atspi/accessible/root"
ATSPI_ACCESSIBLE_IFACE = "org.a11y.atspi.Accessible"
ATSPI_COMPONENT_IFACE = "org.a11y.atspi.Component"
DBUS_PROPS_IFACE = "org.freedesktop.DBus.Properties"

# Component.GetExtents coordinate type
ATSPI_COORD_TYPE_SCREEN = 0

# AT-SPI2 state bit indices (AtspiStateType)
STATE_ACTIVE = 1
STATE_FOCUSED = 11
STATE_SENSITIVE = 23
STATE_SHOWING = 24
STATE_VISIBLE = 28

INTERACTIVE_ROLES: frozenset[str] = frozenset(
    {
        "push button",
        "toggle button",
        "check box",
        "radio button",
        "menu item",
        "check menu item",
        "radio menu item",
        "text",
        "entry",
        "password text",
        "combo box",
        "link",
        "page tab",
        "slider",
        "spin button",
        "list item",
        "tree item",
        "icon",
        "switch",
    }
)

WINDOW_ROLES: frozenset[str] = frozenset(
    {
        "frame",
        "dialog",
        "window",
        "alert",
        "file chooser",
        "color chooser",
        "font chooser",
    }
)

# Desktop-shell compositor chrome windows that report active=True alongside real app windows
_SHELL_CHROME_APPS: frozenset[str] = frozenset(
    {"gnome-shell", "gjs", "plasmashell", "kwin_wayland"}
)
_SHELL_CHROME_TITLES: frozenset[str] = frozenset({"main stage"})

DEFAULT_TIME_BUDGET_MS = 200
DEFAULT_MAX_DEPTH = 12
DEFAULT_MAX_ELEMENTS = 80
DEFAULT_NEGATIVE_BACKOFF_S = 10.0
MIN_INTERACTIVE_ELEMENTS_FOR_SOM = 3


def _is_shell_chrome(app_name: str, title: str) -> bool:
    return (
        app_name.strip().lower() in _SHELL_CHROME_APPS
        or title.strip().lower() in _SHELL_CHROME_TITLES
    )


@dataclass(frozen=True)
class WindowInfo:
    """Metadata for an open desktop window discovered via AT-SPI2."""

    app_name: str
    title: str
    active: bool
    role: str
    bus_name: str = ""
    object_path: str = ""


def has_atspi_state(states: Sequence[int], bit: int) -> bool:
    """Return ``True`` if AT-SPI2 state bit ``bit`` is set in ``states`` (``au``)."""
    word_idx = bit >> 5
    if word_idx < 0 or word_idx >= len(states):
        return False
    return bool(int(states[word_idx]) & (1 << (bit & 31)))


def map_screen_rect_to_stream_norm(
    bx: int,
    by: int,
    bw: int,
    bh: int,
    stream_origin: tuple[int, int],
    stream_size: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    """Map screen rect ``(bx, by, bw, bh)`` into normalized ``0..1000`` stream coords.

    Returns ``None`` if the box has non-positive dimensions or lies completely
    outside the active stream rectangle.
    """
    sw, sh = stream_size
    if bw <= 0 or bh <= 0 or sw <= 0 or sh <= 0:
        return None
    ox, oy = stream_origin
    rx1 = max(0.0, float(bx - ox))
    ry1 = max(0.0, float(by - oy))
    rx2 = min(float(sw), float(bx + bw - ox))
    ry2 = min(float(sh), float(by + bh - oy))
    if rx2 <= rx1 or ry2 <= ry1:
        return None

    nx1 = max(NORM_MIN, min(NORM_MAX, (rx1 / float(sw)) * NORM_MAX))
    ny1 = max(NORM_MIN, min(NORM_MAX, (ry1 / float(sh)) * NORM_MAX))
    nx2 = max(NORM_MIN, min(NORM_MAX, (rx2 / float(sw)) * NORM_MAX))
    ny2 = max(NORM_MIN, min(NORM_MAX, (ry2 / float(sh)) * NORM_MAX))
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return (nx1, ny1, nx2, ny2)


def _extract_obj_ref(raw: Any) -> tuple[str, str] | None:
    if not isinstance(raw, (tuple, list)) or len(raw) < 2:
        return None
    bus_name = str(raw[0])
    path_raw = raw[1]
    obj_path = path_raw.path if isinstance(path_raw, DBusObjectPath) else str(path_raw)
    if not bus_name or not obj_path.startswith("/"):
        return None
    return (bus_name, obj_path)


class AtSpiGrounder:
    """Time- and depth-bounded AT-SPI2 active-window element extractor."""

    def __init__(
        self,
        *,
        session_bus: Any = None,
        a11y_bus: Any = None,
        a11y_connector: Callable[[str], Any] = DBusClient.connect,
        time_budget_ms: int = DEFAULT_TIME_BUDGET_MS,
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_elements: int = DEFAULT_MAX_ELEMENTS,
        negative_backoff_s: float = DEFAULT_NEGATIVE_BACKOFF_S,
    ) -> None:
        self._owns_session_bus = session_bus is None
        self._session_bus = session_bus
        self._owns_a11y_bus = a11y_bus is None
        self._a11y_bus = a11y_bus
        self._a11y_connector = a11y_connector

        self.time_budget_ms = max(10, int(time_budget_ms))
        self.max_depth = max(1, int(max_depth))
        self.max_elements = max(1, min(DEFAULT_MAX_ELEMENTS, int(max_elements)))
        self.negative_backoff_s = max(0.0, float(negative_backoff_s))

        # Cached last active non-shell-chrome window: (bus_name, object_path, app_name, title)
        self._last_active_window: tuple[str, str, str, str] | None = None
        # Per-window negative backoff expiry (monotonic timestamp) when < 3 interactive elements found
        self._negative_backoff_until: dict[tuple[str, str], float] = {}

    def _ensure_a11y_bus(self) -> Any | None:
        if self._a11y_bus is not None:
            return self._a11y_bus
        try:
            if self._session_bus is None:
                self._session_bus = DBusClient.session_bus()
                self._owns_session_bus = True
            reply = self._session_bus.call(
                ATSPI_BUS_SERVICE,
                ATSPI_BUS_PATH,
                ATSPI_BUS_IFACE,
                "GetAddress",
                timeout=1.0,
            )
            if not reply or not reply[0]:
                return None
            addr = str(reply[0]).strip()
            if not addr:
                return None
            self._a11y_bus = self._a11y_connector(addr)
            self._owns_a11y_bus = True
            return self._a11y_bus
        except (DBusError, OSError, TimeoutError, ValueError) as exc:
            logger.debug("AT-SPI2 bus unavailable: %s", exc)
            return None

    def is_available(self) -> bool:
        """Return ``True`` if ``org.a11y.Bus`` is reachable."""
        return self._ensure_a11y_bus() is not None

    def _get_children(self, bus: Any, bus_name: str, obj_path: str) -> list[tuple[str, str]]:
        try:
            res = bus.call(
                bus_name, obj_path, ATSPI_ACCESSIBLE_IFACE, "GetChildren", timeout=0.25
            )
        except Exception:
            return []
        if not res or not isinstance(res[0], (list, tuple)):
            return []
        out: list[tuple[str, str]] = []
        for item in res[0]:
            ref = _extract_obj_ref(item)
            if ref is not None:
                out.append(ref)
        return out

    def _get_role(self, bus: Any, bus_name: str, obj_path: str) -> str:
        try:
            res = bus.call(
                bus_name, obj_path, ATSPI_ACCESSIBLE_IFACE, "GetRoleName", timeout=0.2
            )
            return str(res[0]).strip().lower() if res else ""
        except Exception:
            return ""

    def _get_state(self, bus: Any, bus_name: str, obj_path: str) -> list[int]:
        try:
            res = bus.call(
                bus_name, obj_path, ATSPI_ACCESSIBLE_IFACE, "GetState", timeout=0.2
            )
            if res and isinstance(res[0], (list, tuple)):
                return [int(x) for x in res[0]]
        except Exception:
            pass
        return []

    def _get_name(self, bus: Any, bus_name: str, obj_path: str) -> str:
        try:
            res = bus.call(
                bus_name,
                obj_path,
                DBUS_PROPS_IFACE,
                "Get",
                "ss",
                [ATSPI_ACCESSIBLE_IFACE, "Name"],
                timeout=0.2,
            )
            return str(res[0]).strip() if res else ""
        except Exception:
            return ""

    def _get_extents(
        self, bus: Any, bus_name: str, obj_path: str
    ) -> tuple[int, int, int, int] | None:
        try:
            res = bus.call(
                bus_name,
                obj_path,
                ATSPI_COMPONENT_IFACE,
                "GetExtents",
                "u",
                [ATSPI_COORD_TYPE_SCREEN],
                timeout=0.2,
            )
            if res and isinstance(res[0], (tuple, list)) and len(res[0]) >= 4:
                bx, by, bw, bh = res[0][:4]
                return (int(bx), int(by), int(bw), int(bh))
        except Exception:
            pass
        return None

    def list_open_windows(self, *, time_budget_ms: int | None = None) -> list[WindowInfo]:
        """List open windows via AT-SPI2 registry, or ``[]`` when unavailable."""
        bus = self._ensure_a11y_bus()
        if bus is None:
            return []

        budget_s = max(0.01, (time_budget_ms or self.time_budget_ms) / 1000.0)
        deadline = time.monotonic() + budget_s
        windows: list[WindowInfo] = []

        for app_bus, app_path in self._get_children(bus, ATSPI_REGISTRY_SERVICE, ATSPI_ROOT_PATH):
            if time.monotonic() >= deadline:
                break
            app_name: str | None = None
            for win_bus, win_path in self._get_children(bus, app_bus, app_path):
                if time.monotonic() >= deadline:
                    break
                states = self._get_state(bus, win_bus, win_path)
                if not (has_atspi_state(states, STATE_VISIBLE) or has_atspi_state(states, STATE_SHOWING)):
                    continue
                role = self._get_role(bus, win_bus, win_path)
                if role and role not in WINDOW_ROLES:
                    continue
                if app_name is None:
                    app_name = self._get_name(bus, app_bus, app_path)
                title = self._get_name(bus, win_bus, win_path)
                active = has_atspi_state(states, STATE_ACTIVE) or has_atspi_state(
                    states, STATE_FOCUSED
                )
                windows.append(
                    WindowInfo(
                        app_name=app_name,
                        title=title,
                        active=active,
                        role=role or "window",
                        bus_name=win_bus,
                        object_path=win_path,
                    )
                )
        return windows

    def _find_active_window(self, bus: Any, deadline: float) -> WindowInfo | None:
        """Locate the active non-shell-chrome window via 1-call cache probe or state-first scan."""
        # 1. Fast path: probe cached active window's STATE_ACTIVE in a single D-Bus call.
        cached = self._last_active_window
        if cached is not None:
            c_bus, c_path, c_app, c_title = cached
            if not _is_shell_chrome(c_app, c_title):
                states = self._get_state(bus, c_bus, c_path)
                if has_atspi_state(states, STATE_ACTIVE):
                    return WindowInfo(
                        app_name=c_app,
                        title=c_title,
                        active=True,
                        role="window",
                        bus_name=c_bus,
                        object_path=c_path,
                    )
            self._last_active_window = None

        # 2. Honour overridden/monkeypatched list_open_windows (e.g. test doubles).
        if (
            "list_open_windows" in self.__dict__
            or type(self).list_open_windows is not AtSpiGrounder.list_open_windows
        ):
            windows = self.list_open_windows(
                time_budget_ms=max(20, int((deadline - time.monotonic()) * 500))
            )
            active_candidates = [w for w in windows if w.active]
            active_win = next(
                (w for w in active_candidates if not _is_shell_chrome(w.app_name, w.title)),
                active_candidates[0] if active_candidates else None,
            )
            if (
                active_win is not None
                and active_win.bus_name
                and active_win.object_path
                and not _is_shell_chrome(active_win.app_name, active_win.title)
            ):
                self._last_active_window = (
                    active_win.bus_name,
                    active_win.object_path,
                    active_win.app_name,
                    active_win.title,
                )
            return active_win

        # 3. State-first registry scan with early exit on first active non-shell-chrome window.
        scan_deadline = min(
            deadline,
            time.monotonic() + max(0.02, (deadline - time.monotonic()) * 0.5),
        )
        fallback_chrome: WindowInfo | None = None
        for app_bus, app_path in self._get_children(bus, ATSPI_REGISTRY_SERVICE, ATSPI_ROOT_PATH):
            if time.monotonic() >= scan_deadline:
                break
            app_name: str | None = None
            for win_bus, win_path in self._get_children(bus, app_bus, app_path):
                if time.monotonic() >= scan_deadline:
                    break
                states = self._get_state(bus, win_bus, win_path)
                if not (
                    has_atspi_state(states, STATE_ACTIVE)
                    or has_atspi_state(states, STATE_FOCUSED)
                ):
                    continue
                if not (
                    has_atspi_state(states, STATE_VISIBLE)
                    or has_atspi_state(states, STATE_SHOWING)
                ):
                    continue
                role = self._get_role(bus, win_bus, win_path)
                if role and role not in WINDOW_ROLES:
                    continue
                if app_name is None:
                    app_name = self._get_name(bus, app_bus, app_path)
                title = self._get_name(bus, win_bus, win_path)
                win = WindowInfo(
                    app_name=app_name,
                    title=title,
                    active=True,
                    role=role or "window",
                    bus_name=win_bus,
                    object_path=win_path,
                )
                if not _is_shell_chrome(app_name, title):
                    self._last_active_window = (win_bus, win_path, app_name, title)
                    return win
                if fallback_chrome is None:
                    fallback_chrome = win

        return fallback_chrome

    def extract_active_window_elements(
        self,
        *,
        stream_origin: tuple[int, int] = (0, 0),
        stream_size: tuple[int, int] = (1920, 1080),
        time_budget_ms: int | None = None,
        max_depth: int | None = None,
        max_elements: int | None = None,
        use_backoff: bool = True,
    ) -> list[OverlayElement]:
        """Extract visible, sensitive interactive widgets from the active window.

        Returns normalized ``OverlayElement`` objects (0..1000 stream coords),
        capped at ``<= 80`` elements, or ``[]`` when AT-SPI2 is unavailable or
        when negative TTL backoff is active for an opaque/canvas window.
        """
        bus = self._ensure_a11y_bus()
        if bus is None:
            return []

        budget_s = max(0.01, (time_budget_ms or self.time_budget_ms) / 1000.0)
        deadline = time.monotonic() + budget_s
        depth_limit = max(1, int(max_depth)) if max_depth is not None else self.max_depth
        elem_limit = (
            max(1, min(DEFAULT_MAX_ELEMENTS, int(max_elements)))
            if max_elements is not None
            else self.max_elements
        )

        # Find the active/focused window via fast 1-call cache probe or state-first scan.
        active_win = self._find_active_window(bus, deadline)
        if active_win is None or not active_win.bus_name or not active_win.object_path:
            return []

        win_key = (active_win.bus_name, active_win.object_path)
        if use_backoff and self.negative_backoff_s > 0.0:
            expiry = self._negative_backoff_until.get(win_key)
            if expiry is not None:
                if time.monotonic() < expiry:
                    return []
                self._negative_backoff_until.pop(win_key, None)

        elements: list[OverlayElement] = []
        queue: deque[tuple[str, str, int]] = deque(
            [(active_win.bus_name, active_win.object_path, 0)]
        )
        visited: set[tuple[str, str]] = {win_key}

        while queue and len(elements) < elem_limit and time.monotonic() < deadline:
            node_bus, node_path, depth = queue.popleft()
            if depth > 0:
                states = self._get_state(bus, node_bus, node_path)
                visible = has_atspi_state(states, STATE_VISIBLE)
                showing = has_atspi_state(states, STATE_SHOWING)
                sensitive = has_atspi_state(states, STATE_SENSITIVE)
                if not (visible and showing):
                    continue

                if sensitive:
                    role = self._get_role(bus, node_bus, node_path)
                    if role in INTERACTIVE_ROLES:
                        extents = self._get_extents(bus, node_bus, node_path)
                        if extents is not None:
                            mapped = map_screen_rect_to_stream_norm(
                                *extents,
                                stream_origin=stream_origin,
                                stream_size=stream_size,
                            )
                            if mapped is not None:
                                name = self._get_name(bus, node_bus, node_path)
                                label = f"{role}: {name}" if name else role
                                elements.append(
                                    OverlayElement(
                                        id=len(elements) + 1,
                                        x1=mapped[0],
                                        y1=mapped[1],
                                        x2=mapped[2],
                                        y2=mapped[3],
                                        label=label,
                                    )
                                )
                                if len(elements) >= elem_limit:
                                    break

            if depth < depth_limit and time.monotonic() < deadline:
                for child_bus, child_path in self._get_children(bus, node_bus, node_path):
                    key = (child_bus, child_path)
                    if key not in visited:
                        visited.add(key)
                        queue.append((child_bus, child_path, depth + 1))

        if len(elements) < MIN_INTERACTIVE_ELEMENTS_FOR_SOM:
            if use_backoff and self.negative_backoff_s > 0.0:
                self._negative_backoff_until[win_key] = time.monotonic() + self.negative_backoff_s
        else:
            self._negative_backoff_until.pop(win_key, None)

        return elements

    def close(self) -> None:
        """Close any internally opened D-Bus connections."""
        self._last_active_window = None
        self._negative_backoff_until.clear()
        if self._owns_a11y_bus and self._a11y_bus is not None:
            try:
                self._a11y_bus.close()
            except Exception:
                pass
            self._a11y_bus = None
        if self._owns_session_bus and self._session_bus is not None:
            try:
                self._session_bus.close()
            except Exception:
                pass
            self._session_bus = None

    def __enter__(self) -> AtSpiGrounder:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
