"""Open Amity Settings sidebar panel."""
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

try:
    from gui.theme import PRIMARY_ACCENT_COLOR, MODERN_SCROLLBAR_STYLE
except ImportError:  # pragma: no cover
    PRIMARY_ACCENT_COLOR = "#a12924"
    MODERN_SCROLLBAR_STYLE = ""

_FONT_FAMILY = "Ubuntu, 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif"

AGENT_SECTION_LABELS: List[Tuple[str, str, Any]] = [
    # (kind, label, payload)
    ("section", "Cognitive Provider", 1),
    ("section", "Basic Agent Settings", 2),
    ("section", "Agent Values and Aspirations", 3),
    ("section", "Agent Voice", 4),
    ("section", "Media Provider", 5),
    ("section", "Social Accounts", 6),
    ("section", "Other Agent Settings", 7),
    ("engram", "Engram Manager", None),
    ("delete", "Delete Agent", None),
]
CHATROOM_ITEM_LABELS = [("edit", "Edit Chatroom"), ("delete", "Delete Chatroom")]
LAST_AGENT_TOOLTIP = "Cannot delete the last remaining agent"


class SettingsExpandableRowButton(QPushButton):
    """Agent / chatroom row: elided label + right-aligned ▸ / ▾ chevron."""

    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self.is_expanded = False
        self._is_hovered = False
        self.setFixedHeight(36)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        font = self.font()
        font.setFamily(_FONT_FAMILY)
        font.setPointSize(10)
        self.setFont(font)
        self.setToolTip(text)

    def set_expanded(self, expanded: bool):
        expanded = bool(expanded)
        if self.is_expanded != expanded:
            self.is_expanded = expanded
            self.update()

    def enterEvent(self, event):
        self._is_hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._is_hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        draw_rect = self.rect().adjusted(4, 2, -4, -2)
        if self.is_expanded:
            bg, fg = QColor("#3a3a3a"), QColor("#FFFFFF")
        elif self._is_hovered:
            bg, fg = QColor("#313131"), QColor("#EEEEEE")
        else:
            bg, fg = QColor("#292929"), QColor("#BBBBBB")
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(bg))
        painter.drawRoundedRect(draw_rect, 4, 4)

        painter.setFont(self.font())
        painter.setPen(fg)
        chevron_w = 22
        chevron_rect = draw_rect.adjusted(0, 0, -8, 0)
        painter.drawText(
            chevron_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            "▾" if self.is_expanded else "▸",
        )
        text_rect = draw_rect.adjusted(12, 0, -(chevron_w + 8), 0)
        elided = painter.fontMetrics().elidedText(
            self.text(), Qt.TextElideMode.ElideRight, max(0, text_rect.width())
        )
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)


class SettingsSubItemButton(QPushButton):
    """Indented sub-item with #383838 vertical guide rail."""

    RAIL_X = 12

    def __init__(self, text: str, destructive: bool = False, parent=None):
        super().__init__(text, parent)
        self.destructive = destructive
        self.is_active = False
        self._is_hovered = False
        self.setFixedHeight(28)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        font = self.font()
        font.setFamily(_FONT_FAMILY)
        font.setPointSize(9)
        self.setFont(font)
        self.setToolTip(text)

    def set_active(self, active: bool):
        active = bool(active)
        if self.is_active != active:
            self.is_active = active
            self.update()

    def enterEvent(self, event):
        self._is_hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._is_hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        rect = self.rect()

        # Vertical guide rail
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor("#383838")))
        painter.drawRect(self.RAIL_X, 0, 1, rect.height())

        draw_rect = rect.adjusted(18, 1, -4, -1)
        enabled = self.isEnabled()
        hovered = self._is_hovered and enabled
        if self.is_active:
            bg, fg = QColor("#3a3a3a"), QColor("#FFFFFF")
        elif hovered and self.destructive:
            bg, fg = QColor("#3a2020"), QColor("#ff6b66")
        elif hovered:
            bg, fg = QColor("#313131"), QColor("#EEEEEE")
        elif not enabled:
            bg, fg = QColor(0, 0, 0, 0), QColor("#5a5a5a")
        elif self.destructive:
            bg, fg = QColor("#292929"), QColor("#c27c78")
        else:
            bg, fg = QColor("#292929"), QColor("#BBBBBB")
        painter.setBrush(QBrush(bg))
        painter.drawRoundedRect(draw_rect, 4, 4)

        if self.is_active:
            accent = draw_rect.adjusted(0, 0, 0, 0)
            accent.setWidth(3)
            painter.setBrush(QBrush(QColor(PRIMARY_ACCENT_COLOR)))
            painter.drawRoundedRect(accent, 1.5, 1.5)

        painter.setFont(self.font())
        painter.setPen(fg)
        text_rect = draw_rect.adjusted(10, 0, -6, 0)
        elided = painter.fontMetrics().elidedText(
            self.text(), Qt.TextElideMode.ElideRight, max(0, text_rect.width())
        )
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)


class SettingsGeneralItemButton(QPushButton):
    """Top-level General Settings item (System Settings / Exit)."""

    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self.is_active = False
        self._is_hovered = False
        self.setFixedHeight(34)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        font = self.font()
        font.setFamily(_FONT_FAMILY)
        font.setPointSize(10)
        self.setFont(font)
        self.setToolTip(text)

    def set_active(self, active: bool):
        active = bool(active)
        if self.is_active != active:
            self.is_active = active
            self.update()

    def enterEvent(self, event):
        self._is_hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._is_hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        draw_rect = self.rect().adjusted(4, 2, -4, -2)
        if self.is_active:
            bg, fg = QColor("#3a3a3a"), QColor("#FFFFFF")
        elif self._is_hovered:
            bg, fg = QColor("#313131"), QColor("#EEEEEE")
        else:
            bg, fg = QColor("#292929"), QColor("#BBBBBB")
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(bg))
        painter.drawRoundedRect(draw_rect, 4, 4)
        if self.is_active:
            accent = draw_rect.adjusted(0, 0, 0, 0)
            accent.setWidth(3)
            painter.setBrush(QBrush(QColor(PRIMARY_ACCENT_COLOR)))
            painter.drawRoundedRect(accent, 1.5, 1.5)
        painter.setFont(self.font())
        painter.setPen(fg)
        text_rect = draw_rect.adjusted(12, 0, -8, 0)
        elided = painter.fontMetrics().elidedText(
            self.text(), Qt.TextElideMode.ElideRight, max(0, text_rect.width())
        )
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)


class _StaticSectionLabel(QLabel):
    """Non-collapsible section header matching sidebar section typography (no chevron)."""

    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self.setFixedHeight(38)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.setStyleSheet(
            f"color: #949494; font-weight: bold; font-size: 13px; padding-left: 8px;"
            f" font-family: {_FONT_FAMILY}; background: transparent;"
        )


class OpenAmitySettingsSidebarPanel(QWidget):
    close_requested = Signal()
    agent_section_requested = Signal(str, int)
    agent_engram_manager_requested = Signal(str)
    agent_consolidate_sleep_requested = Signal(str)
    agent_delete_requested = Signal(str)
    chatroom_edit_requested = Signal(int)
    chatroom_delete_requested = Signal(int)
    system_settings_requested = Signal()
    exit_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._agents: List[Tuple[str, str]] = []
        self._chatrooms: List[Tuple[int, str, str]] = []
        self._expanded_target: Optional[Tuple[str, Any]] = None
        self._active_item: Optional[tuple] = None

        self._agent_rows: Dict[str, SettingsExpandableRowButton] = {}
        self._agent_subs: Dict[str, QWidget] = {}
        self._agent_sub_buttons: Dict[str, Dict[tuple, SettingsSubItemButton]] = {}
        self._room_rows: Dict[int, SettingsExpandableRowButton] = {}
        self._room_subs: Dict[int, QWidget] = {}
        self._room_sub_buttons: Dict[int, Dict[tuple, SettingsSubItemButton]] = {}

        self.setObjectName("openAmitySettingsPanel")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Pinned header
        self.header_bar = QWidget(self)
        self.header_bar.setObjectName("settingsPanelHeader")
        self.header_bar.setFixedHeight(40)
        self.header_bar.setStyleSheet(
            "QWidget#settingsPanelHeader { background: transparent; border-bottom: 1px solid #333333; }"
        )
        header_layout = QHBoxLayout(self.header_bar)
        header_layout.setContentsMargins(10, 0, 6, 0)
        header_layout.setSpacing(4)
        self.lbl_title = QLabel("Open Amity Settings", self.header_bar)
        self.lbl_title.setMinimumWidth(0)
        self.lbl_title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.lbl_title.setToolTip("Open Amity Settings")
        self.lbl_title.setStyleSheet(
            f"color: #EEEEEE; font-weight: bold; font-size: 13px; background: transparent; border: none;"
            f" font-family: {_FONT_FAMILY};"
        )
        header_layout.addWidget(self.lbl_title, 1)
        self.btn_close_settings = QPushButton("✕", self.header_bar)
        self.btn_close_settings.setObjectName("btn_close_settings")
        self.btn_close_settings.setFixedSize(28, 28)
        self.btn_close_settings.setCursor(Qt.PointingHandCursor)
        self.btn_close_settings.setToolTip("Close Open Amity Settings")
        self.btn_close_settings.setStyleSheet("""
            QPushButton { background: transparent; color: #AAAAAA; border: none; border-radius: 4px; font-size: 14px; }
            QPushButton:hover { background-color: #333333; color: #FFFFFF; }
        """)
        self.btn_close_settings.clicked.connect(self.close_requested.emit)
        header_layout.addWidget(self.btn_close_settings)
        outer.addWidget(self.header_bar)

        # Scrollable content
        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QScrollArea.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll_area.setStyleSheet(
            "QScrollArea { background: transparent; border: none; padding-right: 4px; }"
            " QScrollArea > QWidget > QWidget { background: transparent; }" + MODERN_SCROLLBAR_STYLE
        )
        self.scroll_content = QWidget()
        self.scroll_layout = QVBoxLayout(self.scroll_content)
        self.scroll_layout.setContentsMargins(6, 6, 6, 6)
        self.scroll_layout.setSpacing(4)
        self.scroll_layout.setAlignment(Qt.AlignTop)

        # 1. Agent Settings (non-collapsible section header)
        self.lbl_agents_header = _StaticSectionLabel("✦ Agent Settings", self.scroll_content)
        self.scroll_layout.addWidget(self.lbl_agents_header)
        self.agents_container = QWidget(self.scroll_content)
        self.agents_layout = QVBoxLayout(self.agents_container)
        self.agents_layout.setContentsMargins(0, 0, 0, 0)
        self.agents_layout.setSpacing(2)
        self.agents_layout.setAlignment(Qt.AlignTop)
        self.scroll_layout.addWidget(self.agents_container)

        # 2. Chatroom Settings (non-collapsible section header)
        self.scroll_layout.addSpacing(10)
        self.lbl_chatrooms_header = _StaticSectionLabel("🗫 Chatroom Settings", self.scroll_content)
        self.scroll_layout.addWidget(self.lbl_chatrooms_header)
        self.rooms_container = QWidget(self.scroll_content)
        self.rooms_layout = QVBoxLayout(self.rooms_container)
        self.rooms_layout.setContentsMargins(0, 0, 0, 0)
        self.rooms_layout.setSpacing(2)
        self.rooms_layout.setAlignment(Qt.AlignTop)
        self.scroll_layout.addWidget(self.rooms_container)

        # 3. General Settings (always expanded)
        self.scroll_layout.addSpacing(10)
        self.lbl_general_header = _StaticSectionLabel("General Settings", self.scroll_content)
        self.scroll_layout.addWidget(self.lbl_general_header)
        self.general_container = QWidget(self.scroll_content)
        general_layout = QVBoxLayout(self.general_container)
        general_layout.setContentsMargins(0, 0, 0, 0)
        general_layout.setSpacing(2)
        self.btn_system_settings = SettingsGeneralItemButton("System Settings", self.general_container)
        self.btn_system_settings.clicked.connect(self.system_settings_requested.emit)
        general_layout.addWidget(self.btn_system_settings)
        self.btn_exit = SettingsGeneralItemButton("Exit", self.general_container)
        self.btn_exit.clicked.connect(self.exit_requested.emit)
        general_layout.addWidget(self.btn_exit)
        self.scroll_layout.addWidget(self.general_container)
        self.scroll_layout.addStretch(1)

        self.scroll_area.setWidget(self.scroll_content)
        outer.addWidget(self.scroll_area, 1)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _clear_layout(layout):
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                # Hide and deleteLater without detaching parent (setParent(None) promotes
                # a child widget to an orphaned top-level window on Qt6/Wayland, triggering
                # GNOME Mutter's 15s xdg-activation busy cursor).
                w.hide()
                w.deleteLater()

    @staticmethod
    def _room_label(name: str) -> str:
        return name if name.startswith("#") else f"#{name}"

    def _apply_expansion(self):
        t = self._expanded_target
        for aid, row in self._agent_rows.items():
            exp = t == ("agent", aid)
            row.set_expanded(exp)
            self._agent_subs[aid].setVisible(exp)
        for rid, row in self._room_rows.items():
            exp = t == ("chatroom", rid)
            row.set_expanded(exp)
            self._room_subs[rid].setVisible(exp)

    def _apply_active(self):
        key = self._active_item
        for btns in self._agent_sub_buttons.values():
            for k, b in btns.items():
                b.set_active(k == key)
        for btns in self._room_sub_buttons.values():
            for k, b in btns.items():
                b.set_active(k == key)
        self.btn_system_settings.set_active(key == ("system_settings",))

    def _update_delete_state(self):
        can_delete = len(self._agents) > 1
        for btns in self._agent_sub_buttons.values():
            for k, b in btns.items():
                if k[0] == "agent_delete":
                    b.setEnabled(can_delete)
                    b.setToolTip("Delete Agent" if can_delete else LAST_AGENT_TOOLTIP)
                    b.update()

    def _on_row_clicked(self, target: Tuple[str, Any]):
        self._expanded_target = None if self._expanded_target == target else target
        self._apply_expansion()

    # --------------------------------------------------------------- public API
    def set_agents(self, agents: List[Tuple[str, str]]):
        self._agents = [(str(a), str(n)) for a, n in agents]
        self._clear_layout(self.agents_layout)
        self._agent_rows.clear()
        self._agent_subs.clear()
        self._agent_sub_buttons.clear()
        for aid, name in self._agents:
            wrapper = QWidget(self.agents_container)
            wl = QVBoxLayout(wrapper)
            wl.setContentsMargins(0, 0, 0, 0)
            wl.setSpacing(2)
            row = SettingsExpandableRowButton(name, wrapper)
            row.clicked.connect(lambda checked=False, a=aid: self._on_row_clicked(("agent", a)))
            wl.addWidget(row)
            sub = QWidget(wrapper)
            sl = QVBoxLayout(sub)
            sl.setContentsMargins(0, 0, 0, 2)
            sl.setSpacing(2)
            btns: Dict[tuple, SettingsSubItemButton] = {}
            for kind, label, payload in AGENT_SECTION_LABELS:
                b = SettingsSubItemButton(label, destructive=(kind == "delete"), parent=sub)
                if kind == "section":
                    key = ("agent_section", aid, payload)
                    b.clicked.connect(lambda checked=False, a=aid, i=payload: self.agent_section_requested.emit(a, i))
                elif kind == "engram":
                    key = ("agent_engram", aid)
                    b.clicked.connect(lambda checked=False, a=aid: self.agent_engram_manager_requested.emit(a))
                else:
                    key = ("agent_delete", aid)
                    b.clicked.connect(lambda checked=False, a=aid: self.agent_delete_requested.emit(a))
                btns[key] = b
                sl.addWidget(b)
            sub.hide()
            wl.addWidget(sub)
            self.agents_layout.addWidget(wrapper)
            self._agent_rows[aid] = row
            self._agent_subs[aid] = sub
            self._agent_sub_buttons[aid] = btns
        if self._expanded_target and self._expanded_target[0] == "agent" and self._expanded_target[1] not in self._agent_rows:
            self._expanded_target = None
        self._update_delete_state()
        self._validate_active()
        self._apply_expansion()
        self._apply_active()

    def set_chatrooms(self, chatrooms: List[Tuple[int, str, str]]):
        self._chatrooms = [(int(r), str(n), str(p)) for r, n, p in chatrooms]
        self._clear_layout(self.rooms_layout)
        self._room_rows.clear()
        self._room_subs.clear()
        self._room_sub_buttons.clear()
        for rid, name, purpose in self._chatrooms:
            wrapper = QWidget(self.rooms_container)
            wl = QVBoxLayout(wrapper)
            wl.setContentsMargins(0, 0, 0, 0)
            wl.setSpacing(2)
            label = self._room_label(name)
            row = SettingsExpandableRowButton(label, wrapper)
            row.setToolTip(label + (f"\n{purpose}" if purpose else ""))
            row.clicked.connect(lambda checked=False, r=rid: self._on_row_clicked(("chatroom", r)))
            wl.addWidget(row)
            sub = QWidget(wrapper)
            sl = QVBoxLayout(sub)
            sl.setContentsMargins(0, 0, 0, 2)
            sl.setSpacing(2)
            btns: Dict[tuple, SettingsSubItemButton] = {}
            for kind, text in CHATROOM_ITEM_LABELS:
                b = SettingsSubItemButton(text, destructive=(kind == "delete"), parent=sub)
                if kind == "edit":
                    key = ("chatroom_edit", rid)
                    b.clicked.connect(lambda checked=False, r=rid: self.chatroom_edit_requested.emit(r))
                else:
                    key = ("chatroom_delete", rid)
                    b.clicked.connect(lambda checked=False, r=rid: self.chatroom_delete_requested.emit(r))
                btns[key] = b
                sl.addWidget(b)
            sub.hide()
            wl.addWidget(sub)
            self.rooms_layout.addWidget(wrapper)
            self._room_rows[rid] = row
            self._room_subs[rid] = sub
            self._room_sub_buttons[rid] = btns
        if self._expanded_target and self._expanded_target[0] == "chatroom" and self._expanded_target[1] not in self._room_rows:
            self._expanded_target = None
        self._validate_active()
        self._apply_expansion()
        self._apply_active()

    def _validate_active(self):
        key = self._active_item
        if key is None or key == ("system_settings",):
            return
        kind = key[0]
        if kind.startswith("agent") and key[1] not in self._agent_rows:
            self._active_item = None
        elif kind.startswith("chatroom") and key[1] not in self._room_rows:
            self._active_item = None

    def expand_target(self, target_type: str, target_id: Any):
        if target_type == "agent":
            target_id = str(target_id)
            if target_id not in self._agent_rows:
                return
            row = self._agent_rows[target_id]
        elif target_type == "chatroom":
            try:
                target_id = int(target_id)
            except (TypeError, ValueError):
                return
            if target_id not in self._room_rows:
                return
            row = self._room_rows[target_id]
        else:
            return
        self._expanded_target = (target_type, target_id)
        self._apply_expansion()
        self.scroll_area.ensureWidgetVisible(row)

    def collapse_all(self):
        self._expanded_target = None
        self._apply_expansion()

    def expanded_target(self) -> Optional[Tuple[str, Any]]:
        return self._expanded_target

    def set_active_item(self, item_key: Optional[tuple]):
        self._active_item = tuple(item_key) if item_key else None
        self._apply_active()

    def clear_active_item(self):
        self.set_active_item(None)

    def active_item(self) -> Optional[tuple]:
        return self._active_item
