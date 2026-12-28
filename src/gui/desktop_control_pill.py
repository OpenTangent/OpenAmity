"""Docked Desktop Control status banner and thread-safe Qt signal bridge."""

from __future__ import annotations

import logging
from typing import Any, Callable

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)

try:
    from gui.theme import PRIMARY_ACCENT_COLOR
except ImportError:
    PRIMARY_ACCENT_COLOR = "#a12924"

logger = logging.getLogger(__name__)

_SHORTCUT_TOKEN_MAP = {
    "ctrl": "Ctrl",
    "control": "Ctrl",
    "shift": "Shift",
    "alt": "Alt",
    "super": "Super",
    "meta": "Super",
    "escape": "Esc",
    "esc": "Esc",
}


def _format_shortcut_hint(shortcut: str | None) -> str:
    """Format a portal trigger string (e.g. 'CTRL+SHIFT+Escape' or 'Press <Shift><Control>Escape')."""
    import re

    raw = str(shortcut or "").strip()
    if not raw:
        return "Ctrl+Shift+Esc"
    if raw.lower().startswith("press "):
        raw = raw[6:].strip()
    if "<" in raw and ">" in raw:
        mods = re.findall(r"<([^>]+)>", raw)
        tail = re.sub(r"<[^>]+>", "", raw).strip()
        parts = [m.strip() for m in mods if m.strip()]
        if tail:
            parts.append(tail)
    else:
        parts = [p.strip() for p in raw.split("+") if p.strip()]
    if not parts:
        return "Ctrl+Shift+Esc"
    mod_order = {"Ctrl": 0, "Shift": 1, "Alt": 2, "Super": 3}
    formatted = [_SHORTCUT_TOKEN_MAP.get(p.lower(), p) for p in parts]
    if len(formatted) > 1:
        key = formatted[-1]
        ordered_mods = sorted(formatted[:-1], key=lambda m: (mod_order.get(m, 99), m))
        formatted = ordered_mods + [key]
    return "+".join(formatted)


class DesktopStatusBridge(QObject):
    """Thread-safe Qt signal bridge from DesktopManager listeners to the Qt main thread."""

    status_changed = Signal(dict, object)

    def emit_status(self, status: dict[str, Any], manager: Any = None) -> None:
        self.status_changed.emit(dict(status or {}), manager)

    def make_listener(self, manager: Any) -> Callable[[dict[str, Any]], None]:
        def _listener(status: dict[str, Any]) -> None:
            self.status_changed.emit(dict(status or {}), manager)

        return _listener


class DesktopControlPill(QWidget):
    """Universal docked Desktop Control banner shown at the top of Open Amity while active.

    Visible across all agent views, chatrooms, and panels while any agent holds an
    active desktop session. Automatically collapses to zero height when idle.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        manager: Any = None,
        bridge: DesktopStatusBridge | None = None,
    ) -> None:
        super().__init__(parent)
        self._docked = parent is not None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setObjectName("desktopControlPill")

        self.bridge = bridge if bridge is not None else DesktopStatusBridge(self)
        self.bridge.status_changed.connect(self.update_status)

        self._attached_listeners: dict[int, tuple[Any, Callable[[dict[str, Any]], None]]] = {}
        self._active_sessions: dict[int, tuple[Any, dict[str, Any]]] = {}
        self._default_manager = manager
        self._is_active: bool = False

        outer_layout = QHBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        self._frame = QFrame(self)
        self._frame.setObjectName("desktopControlPillFrame")
        self._frame.setStyleSheet(
            """
            QFrame#desktopControlPillFrame {
                background-color: #202326;
                border-bottom: 1px solid #34393f;
            }
            """
        )
        outer_layout.addWidget(self._frame)

        row = QHBoxLayout(self._frame)
        row.setContentsMargins(14, 6, 12, 6)
        row.setSpacing(10)

        self._dot_label = QLabel("●", self._frame)
        self._dot_label.setStyleSheet(
            "color: #10B981; font-size: 12px; background-color: transparent;"
        )
        row.addWidget(self._dot_label)

        self.info_label = QLabel("Agent · Desktop (monitor)", self._frame)
        self.info_label.setStyleSheet(
            "color: #EEEEEE; font-size: 13px; font-weight: 600; background-color: transparent;"
        )
        row.addWidget(self.info_label)

        row.addStretch(1)

        self.shortcut_label = QLabel("Ctrl+Shift+Esc", self._frame)
        self.shortcut_label.setStyleSheet(
            "color: #B8B8BE; font-size: 11px; background-color: #2B2B2F; "
            "border: 1px solid #44444A; border-radius: 6px; padding: 2px 7px;"
        )
        row.addWidget(self.shortcut_label)

        self.stop_button = QPushButton("Stop (Esc)", self._frame)
        self.stop_button.setCursor(Qt.PointingHandCursor)
        self.stop_button.setFocusPolicy(Qt.NoFocus)
        self.stop_button.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {PRIMARY_ACCENT_COLOR};
                color: #FFFFFF;
                border: none;
                border-radius: 10px;
                padding: 4px 12px;
                font-size: 12px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: #b8332d;
            }}
            QPushButton:pressed {{
                background-color: #841f1b;
            }}
            """
        )
        self.stop_button.clicked.connect(self.trigger_stop)
        row.addWidget(self.stop_button)

        self.hide()

        if manager is not None:
            self.attach_manager(manager)

    @property
    def is_docked(self) -> bool:
        return self._docked

    @property
    def is_desktop_active(self) -> bool:
        return bool(self._is_active or self._active_sessions)

    @property
    def active_manager(self) -> Any:
        if self._active_sessions:
            _, (mgr, _) = next(reversed(self._active_sessions.items()))
            return mgr
        if self._is_active:
            return self._default_manager
        return None

    def attach_manager(self, manager: Any) -> None:
        if manager is None:
            return
        mgr_id = id(manager)
        if mgr_id not in self._attached_listeners:
            listener = self.bridge.make_listener(manager)
            manager.add_state_listener(listener)
            self._attached_listeners[mgr_id] = (manager, listener)
        if getattr(manager, "is_active", False):
            try:
                status = manager.get_status()
            except Exception:
                status = {"active": True}
            self.update_status(status, manager)

    def detach_manager(self, manager: Any) -> None:
        if manager is None:
            return
        mgr_id = id(manager)
        entry = self._attached_listeners.pop(mgr_id, None)
        if entry is not None:
            mgr, listener = entry
            try:
                mgr.remove_state_listener(listener)
            except Exception:
                logger.debug("DesktopControlPill: failed removing state listener", exc_info=True)
        self._active_sessions.pop(mgr_id, None)
        self._refresh_display()

    def detach_all(self) -> None:
        for mgr, listener in list(self._attached_listeners.values()):
            try:
                mgr.remove_state_listener(listener)
            except Exception:
                logger.debug("DesktopControlPill: failed removing state listener", exc_info=True)
        self._attached_listeners.clear()
        self._active_sessions.clear()
        self._is_active = False
        self.hide()

    def _apply_status_labels(self, status: dict[str, Any]) -> None:
        agent_name = str(status.get("agent_name") or "Agent").strip() or "Agent"
        target = str(status.get("target") or "").strip()
        view_only = status.get("allow_interactions") is False
        if target and view_only:
            self.info_label.setText(f"{agent_name} · Desktop ({target} · view-only)")
        elif target:
            self.info_label.setText(f"{agent_name} · Desktop ({target})")
        elif view_only:
            self.info_label.setText(f"{agent_name} · Desktop (view-only)")
        else:
            self.info_label.setText(f"{agent_name} · Desktop")

        global_active = status.get("global_shortcut_active", True)
        hint = _format_shortcut_hint(status.get("trigger_description"))
        self.shortcut_label.setText(hint)
        if global_active is False:
            self.shortcut_label.setVisible(False)
            self.stop_button.setToolTip(
                "Stop desktop control (global shortcut unavailable on this session)"
            )
        else:
            self.shortcut_label.setVisible(True)
            self.shortcut_label.setToolTip(f"Global emergency stop shortcut: {hint}")
            self.stop_button.setToolTip(f"Stop desktop control ({hint} or Esc in Open Amity)")

    def _refresh_display(self) -> None:
        if self._active_sessions:
            _, (_, active_status) = next(reversed(self._active_sessions.items()))
            self._is_active = True
            self._apply_status_labels(active_status)
            self.show()
        else:
            self._is_active = False
            self.hide()

    def update_status(self, status: dict[str, Any], manager: Any = None) -> None:
        status_dict = dict(status or {})
        mgr = manager if manager is not None else self._default_manager
        active = bool(status_dict.get("active", False))

        if mgr is not None:
            mgr_id = id(mgr)
            self._active_sessions.pop(mgr_id, None)
            if active:
                self._active_sessions[mgr_id] = (mgr, status_dict)
            self._refresh_display()
            return

        if active:
            self._is_active = True
            self._apply_status_labels(status_dict)
            self.show()
        else:
            self._is_active = False
            self.hide()

    def reposition(self) -> None:
        """No-op for docked banner (kept for compatibility)."""
        return

    def trigger_stop(
        self,
        checked: bool = False,
        *,
        trigger: str = "gui_stop_button",
    ) -> bool:
        del checked
        targets: list[Any] = [mgr for mgr, _ in self._active_sessions.values()]
        if not targets and self._default_manager is not None:
            targets.append(self._default_manager)

        interrupted = False
        for mgr in targets:
            try:
                mgr.interrupt_by_user(trigger=trigger)
                interrupted = True
            except Exception:
                logger.exception("DesktopControlPill: interrupt_by_user failed")
        return interrupted

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if (
            event.key() == Qt.Key_Escape
            and event.modifiers() == Qt.NoModifier
            and self.is_desktop_active
        ):
            self.trigger_stop(trigger="gui_stop_button")
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        self.hide()
        event.accept()
