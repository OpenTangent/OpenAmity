import sys
import logging
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QTextEdit, QStackedLayout,
                               QStackedWidget, QMessageBox)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent, QShortcut, QKeySequence

from gui.spellcheck import SpellCheckHighlighter
from gui.logger_formatter import QtLoggingHandler, StreamLogger
from gui.agent_view import AgentView
from gui.chatroom_view import ChatroomView
from gui.chatroom_sidebar import ChatroomSidebar, SidebarAgentButton as AgentTabButton
from gui.chatroom_editor_panel import ChatroomEditorPanel
from gui.desktop_control_pill import DesktopControlPill
from gui.engram_manager_panel import EngramManagerPanel
from core.chatroom_manager import ChatroomManager

try:
    from gui.theme import MODERN_SCROLLBAR_STYLE
except ImportError:
    MODERN_SCROLLBAR_STYLE = ""


class PromptTextEdit(QTextEdit):
    returnPressed = Signal()
    MIN_HEIGHT = 45
    MAX_HEIGHT = 240

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setPlaceholderText("Type a message...")
        self.setAcceptRichText(False)
        self.setStyleSheet(f"""
            QTextEdit {{
                background-color: #111;
                color: #FFF;
                border: 1px solid #444;
                padding: 10px;
                border-radius: 5px;
                font-size: 14px;
            }}
            {MODERN_SCROLLBAR_STYLE}
        """)
        self.setFixedHeight(self.MIN_HEIGHT)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.textChanged.connect(self.adjust_height)

        self.highlighter = SpellCheckHighlighter(self.document())

    def adjust_height(self):
        doc_height = int(self.document().size().height()) + 20
        max_height = self.MAX_HEIGHT
        new_height = min(doc_height, max_height)
        new_height = max(self.MIN_HEIGHT, new_height)
        self.setFixedHeight(new_height)

        if doc_height > max_height:
            self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        else:
            self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

    def keyPressEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key_Return or event.key() == Qt.Key_Enter:
            if event.modifiers() == Qt.ShiftModifier:
                super().keyPressEvent(event)
            else:
                self.returnPressed.emit()
        else:
            super().keyPressEvent(event)


class MainWindow(QMainWindow):
    ui_shutdown_complete = Signal()
    ui_agent_busy_state_changed = Signal(str, bool, bool)
    ui_agent_async_tool_started = Signal(str, str)
    ui_agent_async_tool_finished = Signal(str, str)
    ui_agent_paused_state_changed = Signal(str, bool)
    ui_agent_somatic_state_changed = Signal(str, bool, str)

    def __init__(self, agent_manager):
        super().__init__()
        self.setWindowTitle("Open Amity")
        self.resize(1000, 600)
        self.agent_manager = agent_manager
        self.chatroom_manager = ChatroomManager()
        self.agent_views = {}  # dict of agent_id -> AgentView
        self._agent_busy_states = {}  # dict[str, tuple[bool, bool]] -> (busy, speaking)
        self._agent_async_tasks = {}  # dict[str, set[str]] -> active async call_ids
        self.current_agent_id = None
        self.current_chatroom_id = None
        self.last_dm_agent_id = None
        self.current_context = ("all", None)  # ("all", None) or ("room", chatroom_id)
        self._shutting_down = False
        self.agents_pending_shutdown = 0
        self._desktop_managers = {}
        self.desktop_control_pill = None

        self.ui_agent_busy_state_changed.connect(
            self._on_agent_busy_state_changed)
        self.ui_agent_async_tool_started.connect(
            self._on_agent_async_tool_started)
        self.ui_agent_async_tool_finished.connect(
            self._on_agent_async_tool_finished)
        self.ui_agent_paused_state_changed.connect(
            self._on_agent_paused_state_changed)
        self.ui_agent_somatic_state_changed.connect(
            self._on_agent_somatic_state_changed)

        # Setup sys.stdout and sys.stderr redirection
        self.stdout_logger = StreamLogger(sys.stdout)
        self.stderr_logger = StreamLogger(sys.stderr)
        sys.stdout = self.stdout_logger
        sys.stderr = self.stderr_logger
        self.stdout_logger.new_message.connect(self.append_to_agent_console)
        self.stderr_logger.new_message.connect(self.append_to_agent_console)

        from core.logger_config import VerbosityFilter, ConsoleLogFilter
        self.qt_logger = QtLoggingHandler()
        self.qt_logger.setLevel(logging.INFO)
        self.qt_logger.addFilter(VerbosityFilter())
        self.qt_logger.addFilter(ConsoleLogFilter())

        self.qt_logger.signals.new_message.connect(
            self.append_to_agent_console)
        logging.getLogger().addHandler(self.qt_logger)

        # Central layout (docked Desktop Control banner above full workspace)
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        self.root_vlayout = QVBoxLayout(self.central_widget)
        self.root_vlayout.setContentsMargins(0, 0, 0, 0)
        self.root_vlayout.setSpacing(0)

        self.desktop_control_pill = DesktopControlPill(parent=self.central_widget)
        self.root_vlayout.addWidget(self.desktop_control_pill)

        self.main_hlayout = QHBoxLayout()
        self.main_hlayout.setContentsMargins(0, 0, 0, 0)
        self.main_hlayout.setSpacing(0)
        self.root_vlayout.addLayout(self.main_hlayout, 1)

        # Unified Navigation Sidebar (runs full height down the left side)
        self.chatroom_sidebar = ChatroomSidebar(self.agent_manager, self)
        self.chatroom_sidebar.agent_selected.connect(self.on_agent_tab_clicked)
        self.chatroom_sidebar.new_agent_requested.connect(self.add_new_agent)
        self.chatroom_sidebar.agent_consolidate_sleep_requested.connect(self.consolidate_sleep_agent)
        self.chatroom_sidebar.agent_delete_requested.connect(self.delete_agent)
        self.chatroom_sidebar.chatroom_selected.connect(self._on_sidebar_chatroom_selected)
        self.chatroom_sidebar.new_chatroom_requested.connect(self.open_new_chatroom)
        self.chatroom_sidebar.edit_chatroom_requested.connect(self.open_edit_chatroom)
        self.chatroom_sidebar.chatroom_delete_requested.connect(self.delete_chatroom)
        self.main_hlayout.addWidget(self.chatroom_sidebar)

        self.left_container = QWidget()
        self.main_vlayout = QVBoxLayout(self.left_container)
        self.main_vlayout.setContentsMargins(0, 0, 0, 0)
        self.main_vlayout.setSpacing(0)
        self.main_hlayout.addWidget(self.left_container, 2)

        self.consoles_stack = QStackedWidget()
        self.consoles_stack.hide()
        self.main_hlayout.addWidget(self.consoles_stack, 1)

        # Open Amity Settings sidebar panel (cog button docked in sidebar bottom bar)
        self.btn_open_amity_settings = self.chatroom_sidebar.btn_open_amity_settings
        self.chatroom_sidebar.set_settings_lock_predicate(
            lambda: bool(getattr(self.settings_panel, 'wizard_mode', False)))
        self.chatroom_sidebar.settings_close_requested.connect(self.close_open_amity_settings)
        self.chatroom_sidebar.settings_agent_section_requested.connect(
            lambda aid, idx: self.show_settings_section(idx, agent_id=aid))
        self.chatroom_sidebar.settings_agent_engram_manager_requested.connect(
            lambda aid: self.show_engram_manager(agent_id=aid))
        self.chatroom_sidebar.settings_agent_consolidate_sleep_requested.connect(
            self.consolidate_sleep_agent)
        self.chatroom_sidebar.settings_agent_delete_requested.connect(self.delete_agent)
        self.chatroom_sidebar.settings_chatroom_edit_requested.connect(self.open_edit_chatroom)
        self.chatroom_sidebar.settings_chatroom_delete_requested.connect(self.delete_chatroom)
        self.chatroom_sidebar.settings_system_settings_requested.connect(
            lambda: self.show_settings_section(8))
        self.chatroom_sidebar.settings_exit_requested.connect(lambda: self.close())
        self.btn_add_agent = self.chatroom_sidebar.btn_add_agent

        self.sidebar_toggle_shortcut = QShortcut(QKeySequence("Ctrl+B"), self)
        self.sidebar_toggle_shortcut.activated.connect(self.chatroom_sidebar.toggle_collapsed)

        self.settings_toggle_shortcut = QShortcut(QKeySequence("Ctrl+,"), self)
        self.settings_toggle_shortcut.activated.connect(self.toggle_open_amity_settings)

        # Content Area (Stacked: Views vs Settings vs Chatroom Editor)
        self.content_container = QWidget()
        self.stacked_layout = QStackedLayout(self.content_container)
        self.stacked_layout.setContentsMargins(0, 0, 0, 0)
        self.main_vlayout.addWidget(self.content_container, 1)

        self.agents_stack = QStackedWidget()
        self.stacked_layout.addWidget(self.agents_stack)

        # Persistent Chatroom View
        self.chatroom_view = ChatroomView(self.agent_manager, self)
        self.chatroom_view.agent_tab_requested.connect(
            self.navigate_to_agent_by_uid_or_id)
        self.agents_stack.addWidget(self.chatroom_view)
        self.consoles_stack.addWidget(self.chatroom_view.console_log)

        from gui.settings_panel import SettingsPanelWidget
        self.settings_panel = SettingsPanelWidget()
        self.settings_panel.agent_manager = self.agent_manager
        self._wizard_creating_agent_id = None
        self._wizard_return_context = None
        self.settings_panel.close_requested.connect(self.hide_settings)
        self.settings_panel.wizard_finished.connect(self.on_wizard_finished)
        if hasattr(self.settings_panel, "wizard_cancelled"):
            self.settings_panel.wizard_cancelled.connect(self.on_wizard_cancelled)
        self.settings_panel.settings_saved.connect(self.on_settings_saved)
        self.settings_panel.agent_restored.connect(self.on_agent_restored)
        self.stacked_layout.addWidget(self.settings_panel)

        self.chatroom_editor_panel = ChatroomEditorPanel(self.agent_manager, self)
        self.chatroom_editor_panel.close_requested.connect(self.hide_chatroom_editor)
        self.chatroom_editor_panel.saved.connect(self.on_chatroom_saved)
        self.chatroom_editor_panel.new_agent_requested.connect(self._on_editor_new_agent_requested)
        self.stacked_layout.addWidget(self.chatroom_editor_panel)

        self.engram_manager_panel = EngramManagerPanel(self.agent_manager, parent=self)
        self.engram_manager_panel.close_requested.connect(self.hide_engram_manager)
        self.engram_manager_panel.engrams_changed.connect(self._on_engrams_changed)
        self.stacked_layout.addWidget(self.engram_manager_panel)

        self.ui_shutdown_complete.connect(self.close)

        self.setStyleSheet("""
            QMainWindow { background-color: #1a1a1a; color: #FFF; }
        """)

        # Initialize existing agents
        agent_ids = self.agent_manager.get_all_agents()
        if not agent_ids:
            self.agent_manager.create_agent("default")
            agent_ids = ["default"]

        for aid in agent_ids:
            self.add_agent_tab(aid)

        # Start on "All Agents" showing the oldest agent
        agents_by_age = self.agent_manager.get_agents_by_age()
        initial_aid = agents_by_age[0] if agents_by_age else agent_ids[0]
        self.switch_to_all_agents(target_agent_id=initial_aid)

        # Flush early logs
        from core.logger_config import EARLY_LOG_BUFFER, early_buffer_handler
        for record in EARLY_LOG_BUFFER:
            if record.levelno >= self.qt_logger.level:
                self.qt_logger.handle(record)
        logging.getLogger().removeHandler(early_buffer_handler)
        EARLY_LOG_BUFFER.clear()

        # Check first run for current agent
        self.check_first_launch()

    @property
    def tab_buttons(self):
        """Returns mapping of agent_id -> SidebarAgentButton managed by the sidebar."""
        return self.chatroom_sidebar.agent_buttons

    def update_chatroom_tab_visibility(self):
        """Refreshes sidebar agents and rooms."""
        if hasattr(self, 'chatroom_sidebar'):
            self.chatroom_sidebar.refresh_agents()
            self.chatroom_sidebar.refresh_rooms()

    def _on_sidebar_chatroom_selected(self, room_id: int):
        self.switch_to_chatroom(room_id)

    def on_agent_tab_clicked(self, agent_id: str):
        self.switch_to_all_agents(target_agent_id=agent_id)

    def switch_to_agent(self, agent_id: str):
        self.switch_to_all_agents(target_agent_id=agent_id)

    def switch_to_all_agents(self, target_agent_id: str = None):
        was_showing_engram_manager = (self.stacked_layout.currentIndex() == 3)
        if self.stacked_layout.currentIndex() == 1 and not getattr(self.settings_panel, 'wizard_mode', False):
            self.settings_panel.save_settings()
        elif self.stacked_layout.currentIndex() == 2:
            self.hide_chatroom_editor()

        if not target_agent_id:
            target_agent_id = self.last_dm_agent_id
        if not target_agent_id or target_agent_id not in self.agent_views:
            agents_by_age = self.agent_manager.get_agents_by_age()
            target_agent_id = agents_by_age[0] if agents_by_age else (list(self.agent_views.keys())[0] if self.agent_views else None)

        if not target_agent_id or target_agent_id not in self.agent_views:
            return

        self.current_context = ("all", None)
        self.current_chatroom_id = None
        self.current_agent_id = target_agent_id
        self.last_dm_agent_id = target_agent_id

        self.agents_stack.setCurrentWidget(self.agent_views[target_agent_id])
        self.consoles_stack.setCurrentWidget(
            self.agent_views[target_agent_id].console_log)


        # Update sidebar selection (deselects chatrooms, collapses room member lists, selects agent)
        self.chatroom_sidebar.set_selected_agent(target_agent_id)

        # Update tool pip active states across agent views
        for aid, v in self.agent_views.items():
            if hasattr(v, 'set_active_tab'):
                v.set_active_tab(aid == target_agent_id)

        # Point settings panel and local Engram manager to this agent
        # (never overwrite the active wizard's target settings while a creation wizard is in progress)
        if not getattr(self.settings_panel, 'wizard_mode', False):
            orchestrator = self.agent_views[target_agent_id].orchestrator
            self.settings_panel.load_settings(orchestrator.settings_manager)
            self.engram_manager_panel.set_agent_id(target_agent_id)
            if was_showing_engram_manager:
                self.stacked_layout.setCurrentIndex(3)
            else:
                self.hide_settings()

    def switch_to_chatroom(self, chatroom_id: int = None):
        if self.stacked_layout.currentIndex() == 1 and not getattr(self.settings_panel, 'wizard_mode', False):
            self.settings_panel.save_settings()
        elif self.stacked_layout.currentIndex() == 2:
            self.hide_chatroom_editor()
        elif self.stacked_layout.currentIndex() == 3:
            self.hide_engram_manager()

        if chatroom_id is None:
            active_rooms = self.chatroom_manager.list_chatrooms(include_deleted=False)
            if active_rooms:
                chatroom_id = active_rooms[0]["id"]
            else:
                chatroom_id = 1

        self.current_context = ("room", chatroom_id)
        self.current_chatroom_id = chatroom_id
        self.current_agent_id = "__chatroom__"

        self.chatroom_view.set_chatroom(chatroom_id)
        self.agents_stack.setCurrentWidget(self.chatroom_view)
        self.consoles_stack.setCurrentWidget(self.chatroom_view.console_log)


        # Update sidebar selection (selects room and expands only its member agents)
        self.chatroom_sidebar.set_selected_chatroom(chatroom_id)

        # Deactivate tool pips on all agent views while viewing chatroom
        for aid, view in self.agent_views.items():
            if hasattr(view, 'set_active_tab'):
                view.set_active_tab(False)

        if not getattr(self.settings_panel, 'wizard_mode', False):
            self.hide_settings()

    def open_new_chatroom(self):
        if self.stacked_layout.currentIndex() == 1 and not getattr(self.settings_panel, 'wizard_mode', False):
            self.settings_panel.save_settings()
        self.chatroom_editor_panel.load_new_chatroom()
        self.stacked_layout.setCurrentIndex(2)

    def open_edit_chatroom(self, chatroom_id: int):
        if self.stacked_layout.currentIndex() == 1 and not getattr(self.settings_panel, 'wizard_mode', False):
            self.settings_panel.save_settings()
        self.chatroom_editor_panel.load_edit_chatroom(chatroom_id)
        self.chatroom_sidebar.set_active_settings_item(("chatroom_edit", chatroom_id))
        self.stacked_layout.setCurrentIndex(2)

    def hide_chatroom_editor(self):
        self.stacked_layout.setCurrentIndex(0)
        self.chatroom_sidebar.close_settings_panel()
        self.chatroom_sidebar.refresh_selected_room_members()

    def _autosave_open_settings(self):
        if self.stacked_layout.currentIndex() == 1 and not getattr(self.settings_panel, 'wizard_mode', False):
            self.settings_panel.save_settings()

    def show_engram_manager(self, agent_id: str = None):
        self._autosave_open_settings()
        if self.stacked_layout.currentIndex() == 2:
            self.stacked_layout.setCurrentIndex(0)

        if agent_id is not None and agent_id in self.agent_views:
            target_aid = agent_id
        else:
            target_aid = (
                self.current_agent_id
                if self.current_agent_id in self.agent_views
                else (
                    self.last_dm_agent_id
                    if self.last_dm_agent_id in self.agent_views
                    else (list(self.agent_views.keys())[0] if self.agent_views else None)
                )
            )
        if not target_aid:
            return
        self.engram_manager_panel.set_agent_id(target_aid)
        self.chatroom_sidebar.set_active_settings_item(("agent_engram", target_aid))
        self.stacked_layout.setCurrentIndex(3)

    def hide_engram_manager(self):
        self.stacked_layout.setCurrentIndex(0)
        self.chatroom_sidebar.close_settings_panel()

    def _on_engrams_changed(self, agent_id: str):
        if agent_id in self.agent_views:
            orch = self.agent_views[agent_id].orchestrator
            organ_host = getattr(orch, "organ_host", None)
            if organ_host is not None and hasattr(organ_host, "reload"):
                try:
                    organ_host.reload()
                except Exception as exc:
                    logging.debug(f"MainWindow: Non-fatal organ_host reload warning for '{agent_id}': {exc}")
            self._attach_desktop_manager(agent_id, orch)

    def on_chatroom_saved(self, chatroom_id: int):
        self.chatroom_sidebar.refresh_rooms()
        self.switch_to_chatroom(chatroom_id)
        self.chatroom_sidebar.close_settings_panel()

    def _on_editor_new_agent_requested(self):
        self.add_new_agent()

    def delete_current_chatroom(self):
        if self.current_context[0] != "room" or self.current_chatroom_id is None:
            return
        self.delete_chatroom(self.current_chatroom_id)

    def delete_chatroom(self, chatroom_id: int):
        room = self.chatroom_manager.get_chatroom(chatroom_id)
        if not room or room.get("deleted_at") is not None:
            return
        room_name = room["name"]
        reply = QMessageBox.question(
            self,
            "Confirm Chatroom Deletion",
            f"Are you sure you want to delete chatroom '{room_name}'?\nThis will hide the room from all agents.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return
        was_in_editor = (
            self.stacked_layout.currentIndex() == 2
            and getattr(self.chatroom_editor_panel, "current_chatroom_id", None) == chatroom_id
        )
        was_active = (self.current_context[0] == "room" and self.current_chatroom_id == chatroom_id)
        self.chatroom_manager.delete_chatroom(chatroom_id)
        if was_in_editor:
            self.stacked_layout.setCurrentIndex(0)
            self.chatroom_sidebar.set_active_settings_item(None)
        if was_active:
            self.switch_to_all_agents()
        self.chatroom_sidebar.refresh_rooms()
        if was_in_editor:
            self.chatroom_sidebar.close_settings_panel()

    def _update_agent_activity_state(self, agent_id: str):
        busy, speaking = self._agent_busy_states.get(agent_id, (False, False))
        has_async = bool(self._agent_async_tasks.get(agent_id))
        if speaking:
            state = "speaking"
        elif busy:
            state = "thinking"
        elif has_async:
            state = "async"
        else:
            state = "idle"
        self.chatroom_sidebar.set_agent_activity_state(agent_id, state)

    def _on_agent_busy_state_changed(self, agent_id: str, busy: bool, speaking: bool):
        self._agent_busy_states[agent_id] = (bool(busy), bool(speaking))
        self._update_agent_activity_state(agent_id)

    def _on_agent_async_tool_started(self, agent_id: str, call_id: str):
        if not call_id:
            return
        self._agent_async_tasks.setdefault(agent_id, set()).add(call_id)
        self._update_agent_activity_state(agent_id)

    def _on_agent_async_tool_finished(self, agent_id: str, call_id: str):
        if not call_id:
            return
        tasks = self._agent_async_tasks.get(agent_id)
        if tasks is not None:
            tasks.discard(call_id)
        self._update_agent_activity_state(agent_id)

    def _on_agent_paused_state_changed(self, agent_id: str, paused: bool):
        self.chatroom_sidebar.set_agent_paused(agent_id, paused)
        if not paused:
            self._update_agent_activity_state(agent_id)
            orch = self.agent_manager.get_orchestrator(agent_id)
            if orch and hasattr(orch, 'pulse_engine') and hasattr(orch.pulse_engine, 'notify_unpaused'):
                orch.pulse_engine.notify_unpaused()

    def _on_agent_somatic_state_changed(self, agent_id: str, drowsy: bool, tooltip: str):
        self.chatroom_sidebar.set_agent_somatic_status(agent_id, drowsy, tooltip)

    @staticmethod
    def _format_agent_somatic_tooltip(info: dict) -> str:
        if not isinstance(info, dict):
            return ""
        fatigue_pct = float(info.get("fatigue_pct", float(info.get("fatigue", 0.0)) * 100.0) or 0.0)
        wake_hours = float(info.get("wake_hours", 0.0) or 0.0)
        episodes = int(info.get("episodes", 0) or 0)
        if wake_hours >= 1.0:
            hrs = int(wake_hours)
            mins = int(round((wake_hours - hrs) * 60))
            wake_str = f"{hrs}h {mins:02d}m" if mins else f"{hrs}h"
        else:
            wake_str = f"{max(0, int(round(wake_hours * 60)))}m"
        parts = [f"Fatigue: {fatigue_pct:.0f}%", f"Awake: {wake_str}", f"{episodes} episodes"]
        line1 = " · ".join(parts)
        extras = []
        latch = info.get("sleep_latch")
        if isinstance(latch, dict) and latch.get("after_idle_minutes"):
            extras.append(f"Sleep latch armed ({float(latch['after_idle_minutes']):g}m idle)")
        if info.get("sleeping"):
            extras.append("Consolidating memories (Sleep Cycle)...")
        elif info.get("drowsy"):
            extras.append("Drowsy — ready to consolidate")
        if extras:
            return line1 + "\n" + " | ".join(extras)
        return line1

    def _emit_agent_somatic_state(self, agent_id: str, info: dict):
        drowsy = False if (isinstance(info, dict) and info.get("sleeping")) else (
            bool(info.get("drowsy", False)) if isinstance(info, dict) else False
        )
        tooltip = self._format_agent_somatic_tooltip(info)
        self.ui_agent_somatic_state_changed.emit(agent_id, drowsy, tooltip)

    def _connect_orchestrator_signals(self, agent_id: str, orchestrator):
        self._agent_busy_states[agent_id] = (False, False)
        self._agent_async_tasks[agent_id] = set()
        self._update_agent_activity_state(agent_id)

        def _is_current_orch(aid=agent_id, orch=orchestrator):
            return self.agent_manager.get_orchestrator(aid) is orch

        orchestrator.on_shutdown_complete.connect(self.check_all_shutdown)
        orchestrator.on_busy_state_changed.connect(
            lambda busy, speaking, aid=agent_id, check=_is_current_orch: (
                self.ui_agent_busy_state_changed.emit(aid, busy, speaking) if check() else None
            )
        )
        if hasattr(orchestrator, "on_tool_started"):
            orchestrator.on_tool_started.connect(
                lambda call_id, _tool_name, _icon, _color, _call_text, is_async, aid=agent_id, check=_is_current_orch: (
                    self.ui_agent_async_tool_started.emit(aid, str(call_id))
                    if is_async and call_id and check()
                    else None
                )
            )
        if hasattr(orchestrator, "on_tool_finished"):
            orchestrator.on_tool_finished.connect(
                lambda call_id, aid=agent_id, check=_is_current_orch: (
                    self.ui_agent_async_tool_finished.emit(aid, str(call_id))
                    if call_id and check()
                    else None
                )
            )
        orchestrator.on_paused_state_changed.connect(
            lambda paused, aid=agent_id, check=_is_current_orch: (
                self.ui_agent_paused_state_changed.emit(aid, paused) if check() else None
            )
        )
        if hasattr(orchestrator, "on_somatic_state_changed"):
            orchestrator.on_somatic_state_changed.connect(
                lambda info, aid=agent_id: self._emit_agent_somatic_state(aid, info)
            )
        if hasattr(orchestrator, "compute_sleep_pressure"):
            try:
                p_info = orchestrator.compute_sleep_pressure()
                p_info["fatigue_pct"] = p_info.get("fatigue", 0.0) * 100.0
                p_info["sleep_latch"] = getattr(orchestrator, "_sleep_latch", None)
                self._on_agent_somatic_state_changed(
                    agent_id,
                    bool(p_info.get("drowsy", False)),
                    self._format_agent_somatic_tooltip(p_info),
                )
            except Exception:
                pass

    def consolidate_sleep_current_agent(self):
        if not self.current_agent_id or self.current_agent_id not in self.agent_views:
            return
        self.consolidate_sleep_agent(self.current_agent_id)

    def consolidate_sleep_agent(self, agent_id: str):
        if not agent_id or agent_id not in self.agent_views:
            return
        self._autosave_open_settings()
        orch = self.agent_views[agent_id].orchestrator
        if getattr(orch, "is_paused", False):
            QMessageBox.information(self, "Agent Paused", "Unpause the agent before running a sleep cycle.")
            return
        if getattr(orch, "_is_sleep_cycle", False):
            QMessageBox.information(self, "Sleep In Progress", "A memory consolidation sleep cycle is already running.")
            return
        if hasattr(orch, "trigger_sleep_cycle"):
            orch.trigger_sleep_cycle(
                reason="Manual consolidation initiated by user",
                trigger_source="manual_gui",
            )
            if self.stacked_layout.currentIndex() in (1, 2, 3) and not getattr(self.settings_panel, 'wizard_mode', False):
                self.stacked_layout.setCurrentIndex(0)
            self.chatroom_sidebar.close_settings_panel()

    def navigate_to_agent_by_uid_or_id(self, target: str):
        if not target:
            return
        if target in self.agent_views:
            self.chatroom_sidebar.set_agents_collapsed(False)
            self.switch_to_all_agents(target_agent_id=target)
            return
        aid = self.agent_manager.get_agent_id_by_uid(target)
        if aid and aid in self.agent_views:
            self.chatroom_sidebar.set_agents_collapsed(False)
            self.switch_to_all_agents(target_agent_id=aid)

    @staticmethod
    def _get_desktop_manager(orchestrator):
        cerebrum = getattr(orchestrator, "cerebrum", None)
        tools = getattr(cerebrum, "tools", None)
        if not isinstance(tools, dict):
            return None
        desktop_tool = tools.get("Desktop")
        if desktop_tool is None:
            return None
        return getattr(desktop_tool, "manager", None)

    def _attach_desktop_manager(self, agent_id: str, orchestrator):
        manager = self._get_desktop_manager(orchestrator)
        prev = self._desktop_managers.get(agent_id)
        if prev is manager:
            return
        if prev is not None:
            self.desktop_control_pill.detach_manager(prev)
            self._desktop_managers.pop(agent_id, None)
        if manager is not None:
            self.desktop_control_pill.attach_manager(manager)
            self._desktop_managers[agent_id] = manager

    def _detach_desktop_manager(self, agent_id: str):
        manager = self._desktop_managers.pop(agent_id, None)
        if manager is not None:
            self.desktop_control_pill.detach_manager(manager)

    def _detach_all_desktop_managers(self):
        if hasattr(self, "_desktop_managers") and self._desktop_managers is not None:
            self._desktop_managers.clear()
        if hasattr(self, "desktop_control_pill") and self.desktop_control_pill is not None:
            self.desktop_control_pill.detach_all()

    def _has_active_desktop_session(self) -> bool:
        if hasattr(self, "desktop_control_pill") and self.desktop_control_pill is not None:
            if self.desktop_control_pill.is_desktop_active:
                return True
        managers = getattr(self, "_desktop_managers", None) or {}
        return any(bool(getattr(m, "is_active", False)) for m in managers.values())

    def _interrupt_active_desktop_sessions(self, trigger: str = "gui_stop_button") -> bool:
        interrupted = False
        if hasattr(self, "desktop_control_pill") and self.desktop_control_pill is not None:
            interrupted = self.desktop_control_pill.trigger_stop(trigger=trigger)
        if not interrupted:
            managers = getattr(self, "_desktop_managers", None) or {}
            for mgr in list(managers.values()):
                if getattr(mgr, "is_active", False):
                    try:
                        mgr.interrupt_by_user(trigger=trigger)
                        interrupted = True
                    except Exception:
                        logging.exception("MainWindow: failed interrupting DesktopManager")
        return interrupted

    def add_agent_tab(self, agent_id):
        # Create orchestrator for agent
        orchestrator = self.agent_manager.get_orchestrator(agent_id)
        if not orchestrator:
            orchestrator = self.agent_manager.start_agent(agent_id)

        view = AgentView(orchestrator, self)
        self.agent_views[agent_id] = view
        view.set_active_tab(agent_id == self.current_agent_id)
        self.agents_stack.addWidget(view)
        self.consoles_stack.addWidget(view.console_log)

        self._connect_orchestrator_signals(agent_id, orchestrator)
        self._attach_desktop_manager(agent_id, orchestrator)
        self.chatroom_sidebar.refresh_agents()
        self.chatroom_sidebar.set_agent_paused(agent_id, orchestrator.is_paused)

    def _set_settings_wizard_mode(self, enabled: bool, allow_cancel: bool = False):
        try:
            self.settings_panel.set_wizard_mode(enabled, allow_cancel=allow_cancel)
        except TypeError:
            self.settings_panel.set_wizard_mode(enabled)

    def add_new_agent(self):
        if getattr(self.settings_panel, 'wizard_mode', False):
            return
        if (
            self.current_context
            and self.current_context[0] == "room"
            and self.current_chatroom_id is not None
        ):
            self._wizard_return_context = ("room", self.current_chatroom_id)
        elif self.current_agent_id and self.current_agent_id in self.agent_views:
            self._wizard_return_context = ("agent", self.current_agent_id)
        else:
            self._wizard_return_context = None

        new_id = self.agent_manager.create_new_agent()
        self._wizard_creating_agent_id = new_id
        self.add_agent_tab(new_id)
        self.switch_to_all_agents(target_agent_id=new_id)
        # Start wizard
        self.settings_panel.settings.set("core.first-run", True)
        self.settings_panel.settings.save()
        self.check_first_launch()

    def delete_current_agent(self):
        self.delete_agent(self.current_agent_id)

    def delete_agent(self, aid: str):
        if aid not in self.agent_views:
            return
        if len(self.agent_views) <= 1:
            QMessageBox.warning(self, "Cannot Delete",
                                "You cannot delete the last remaining agent.")
            return

        agent_name = self.agent_manager.get_agent_name(aid)
        reply = QMessageBox.question(self, 'Confirm Deletion',
                                     f"Are you sure you want to permanently delete agent '{agent_name}'?\nThis will remove all their memory and state.",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)

        if reply == QMessageBox.Yes:
            idx = self.stacked_layout.currentIndex()
            was_open = (
                (idx == 1 and getattr(self.settings_panel.settings, 'agent_id', None) == aid)
                or (idx == 3 and getattr(self.engram_manager_panel, 'agent_id', None) == aid)
            )
            if was_open:
                self.stacked_layout.setCurrentIndex(0)
                self.chatroom_sidebar.set_active_settings_item(None)

            # Switch away first (only if the deleted agent is the active chat view)
            if aid == self.current_agent_id:
                other_ids = [k for k in self.agent_views.keys() if k != aid]
                self.switch_to_all_agents(target_agent_id=other_ids[0])
            if self.last_dm_agent_id == aid:
                self.last_dm_agent_id = next(k for k in self.agent_views if k != aid)

            # Disconnect shutdown signal so deleting an individual agent does not trigger app shutdown
            orch = self.agent_manager.get_orchestrator(aid)
            if orch and hasattr(orch, 'on_shutdown_complete'):
                try:
                    orch.on_shutdown_complete.disconnect(self.check_all_shutdown)
                except Exception:
                    pass

            # Remove UI elements
            self._detach_desktop_manager(aid)
            self._agent_busy_states.pop(aid, None)
            self._agent_async_tasks.pop(aid, None)
            view = self.agent_views.pop(aid)
            self.agents_stack.removeWidget(view)
            self.consoles_stack.removeWidget(view.console_log)
            view.cleanup()
            view.deleteLater()

            # Delete data
            self.agent_manager.delete_agent(aid)
            self.chatroom_sidebar.remove_agent(aid)
            self.chatroom_sidebar.refresh_agents()
            self.chatroom_sidebar.refresh_rooms()
            if was_open:
                self.chatroom_sidebar.close_settings_panel()

    def append_to_agent_console(self, agent_id, text):
        if agent_id == "global":
            if hasattr(self, 'chatroom_view'):
                self.chatroom_view.append_to_console(text)
            for view in self.agent_views.values():
                view.append_to_console(text)
        elif agent_id in self.agent_views:
            self.agent_views[agent_id].append_to_console(text)

    def check_first_launch(self):
        target_aid = self.current_agent_id if self.current_agent_id in self.agent_views else (list(self.agent_views.keys())[0] if self.agent_views else None)
        if not target_aid:
            return
        settings = self.agent_views[target_aid].settings_manager
        if settings.get("core.first-run", False):
            allow_cancel = len(self.agent_views) > 1
            self.settings_panel.load_settings(settings)
            self._set_settings_wizard_mode(True, allow_cancel=allow_cancel)
            self.settings_panel.set_section(0)
            self.chatroom_sidebar.close_settings_panel()
            self.chatroom_sidebar.set_settings_locked(True)
            self.stacked_layout.setCurrentIndex(1)

    def show_settings_section(self, index: int, agent_id: str = None):
        self._autosave_open_settings()
        if self.stacked_layout.currentIndex() == 2:
            self.stacked_layout.setCurrentIndex(0)
        if agent_id is not None and agent_id in self.agent_views:
            target_aid = agent_id
        else:
            target_aid = self.current_agent_id if self.current_agent_id in self.agent_views else (list(self.agent_views.keys())[0] if self.agent_views else None)
        if target_aid and target_aid in self.agent_views:
            settings = self.agent_views[target_aid].settings_manager
            self.settings_panel.load_settings(settings)
        else:
            self.settings_panel.load_system_config()
        self._set_settings_wizard_mode(False, allow_cancel=False)
        self.settings_panel.set_section(index)
        if index == 8:
            self.chatroom_sidebar.set_active_settings_item(("system_settings",))
        elif target_aid:
            self.chatroom_sidebar.set_active_settings_item(("agent_section", target_aid, index))
        self.stacked_layout.setCurrentIndex(1)

    def open_open_amity_settings(self):
        if getattr(self.settings_panel, 'wizard_mode', False):
            return
        self.chatroom_sidebar.open_settings_panel(preexpand_current=True)

    def toggle_open_amity_settings(self):
        if getattr(self.settings_panel, 'wizard_mode', False):
            return
        self.chatroom_sidebar.toggle_settings_panel()
        # toggle emits settings_close_requested when closing; nothing else needed

    def close_open_amity_settings(self):
        """Close the Settings sidebar and return the main pane to the conversation view."""
        self._autosave_open_settings()
        if self.stacked_layout.currentIndex() in (1, 2, 3) and not getattr(self.settings_panel, 'wizard_mode', False):
            self.stacked_layout.setCurrentIndex(0)
            self.update_tab_names()
        self.chatroom_sidebar.close_settings_panel()

    def hide_settings(self):
        self.stacked_layout.setCurrentIndex(0)
        self.chatroom_sidebar.set_settings_locked(bool(getattr(self.settings_panel, 'wizard_mode', False)))
        self.chatroom_sidebar.close_settings_panel()
        self.update_tab_names()

    def update_tab_names(self):
        self.chatroom_sidebar.update_agent_names()

    def on_wizard_finished(self):
        self._wizard_creating_agent_id = None
        self._wizard_return_context = None
        self._set_settings_wizard_mode(False, allow_cancel=False)
        self.chatroom_sidebar.set_settings_locked(False)
        self.hide_settings()
        self.update_tab_names()

    def on_wizard_cancelled(self):
        if not getattr(self.settings_panel, 'wizard_mode', False):
            return
        aid = self._wizard_creating_agent_id or getattr(
            getattr(self.settings_panel, 'settings', None), 'agent_id', None
        )
        if not aid or aid not in self.agent_views:
            return
        if len(self.agent_views) <= 1:
            return
        is_creating = (aid == self._wizard_creating_agent_id)
        is_first_run = bool(self.agent_views[aid].settings_manager.get("core.first-run", False))
        if not (is_creating or is_first_run):
            return

        return_ctx = self._wizard_return_context
        self._wizard_creating_agent_id = None
        self._wizard_return_context = None

        # Exit wizard mode and leave settings view BEFORE switching so no auto-save recreates files
        self.stacked_layout.setCurrentIndex(0)
        self._set_settings_wizard_mode(False, allow_cancel=False)
        self.settings_panel.settings = None
        self.chatroom_sidebar.set_settings_locked(False)
        self.chatroom_sidebar.set_active_settings_item(None)

        other_ids = [k for k in self.agent_views.keys() if k != aid]
        fallback_aid = other_ids[0]
        if self.last_dm_agent_id == aid:
            self.last_dm_agent_id = fallback_aid

        if return_ctx and return_ctx[0] == "room":
            room_id = return_ctx[1]
            self.settings_panel.load_settings(self.agent_views[fallback_aid].settings_manager)
            self.engram_manager_panel.set_agent_id(fallback_aid)
            self.switch_to_chatroom(room_id)
        else:
            target_aid = (
                return_ctx[1]
                if (
                    return_ctx
                    and return_ctx[0] == "agent"
                    and return_ctx[1] in self.agent_views
                    and return_ctx[1] != aid
                )
                else fallback_aid
            )
            self.switch_to_all_agents(target_agent_id=target_aid)

        # Disconnect shutdown signal so removing the cancelled agent does not trigger app shutdown
        orch = self.agent_manager.get_orchestrator(aid)
        if orch and hasattr(orch, 'on_shutdown_complete'):
            try:
                orch.on_shutdown_complete.disconnect(self.check_all_shutdown)
            except Exception:
                pass

        # Remove UI elements for the cancelled agent only
        self._detach_desktop_manager(aid)
        self._agent_busy_states.pop(aid, None)
        self._agent_async_tasks.pop(aid, None)
        view = self.agent_views.pop(aid)
        self.agents_stack.removeWidget(view)
        self.consoles_stack.removeWidget(view.console_log)
        view.cleanup()
        view.deleteLater()

        # Remove all created files and state for the cancelled agent only
        self.agent_manager.delete_agent(aid)
        self.chatroom_sidebar.remove_agent(aid)
        self.chatroom_sidebar.refresh_agents()
        self.chatroom_sidebar.refresh_rooms()
        self.chatroom_sidebar.close_settings_panel()
        self.update_tab_names()

    def on_settings_saved(self):
        target_aid = getattr(self.settings_panel.settings, 'agent_id', None) or (self.current_agent_id if self.current_agent_id in self.agent_views else (list(self.agent_views.keys())[0] if self.agent_views else None))
        if target_aid and target_aid in self.agent_views:
            view = self.agent_views[target_aid]
            orch = view.orchestrator
            orch.restart_worker()
            self._attach_desktop_manager(target_aid, orch)
            if hasattr(view, "refresh_tier_selector"):
                view.refresh_tier_selector()
        self.update_tab_names()

    def on_agent_restored(self, agent_id: str, is_rollback: bool):
        self.hide_settings()
        if is_rollback:
            self._detach_desktop_manager(agent_id)
            if agent_id in self.agent_views:
                old_view = self.agent_views.pop(agent_id)
                self.agents_stack.removeWidget(old_view)
                self.consoles_stack.removeWidget(old_view.console_log)
                old_view.cleanup()
                old_view.deleteLater()

            # Start fresh orchestrator for restored agent
            new_orch = self.agent_manager.start_agent(agent_id)
            view = AgentView(new_orch, self)
            self.agent_views[agent_id] = view
            self.agents_stack.addWidget(view)
            self.consoles_stack.addWidget(view.console_log)
            self._connect_orchestrator_signals(agent_id, new_orch)
            self._attach_desktop_manager(agent_id, new_orch)
            if not getattr(new_orch, 'is_paused', False):
                if hasattr(new_orch, 'pulse_engine') and hasattr(new_orch.pulse_engine, 'notify_unpaused'):
                    new_orch.pulse_engine.notify_unpaused()

            self.chatroom_sidebar.set_agent_paused(agent_id, getattr(new_orch, 'is_paused', False))
            self.update_tab_names()
            self.switch_to_agent(agent_id)
        else:
            self.add_agent_tab(agent_id)
            self.switch_to_agent(agent_id)
            self.update_chatroom_tab_visibility()
            self.update_tab_names()

    def closeEvent(self, event):
        if self._shutting_down:
            self._detach_all_desktop_managers()
            if hasattr(self, 'chatroom_sidebar') and self.chatroom_sidebar:
                self.chatroom_sidebar.close()
            if getattr(self, 'qt_logger', None) is not None:
                logging.getLogger().removeHandler(self.qt_logger)
            if getattr(self, 'stdout_logger', None) is not None and sys.stdout is self.stdout_logger:
                sys.stdout = self.stdout_logger.stream
            if getattr(self, 'stderr_logger', None) is not None and sys.stderr is self.stderr_logger:
                sys.stderr = self.stderr_logger.stream
            event.accept()
            return

        if self.stacked_layout.currentIndex() == 1 and not getattr(self.settings_panel, 'wizard_mode', False):
            self.settings_panel.save_settings()
        elif self.stacked_layout.currentIndex() == 2 and getattr(self.chatroom_editor_panel, 'is_edit_mode', False):
            self.chatroom_editor_panel._save_changes()

        logging.info("System: Shutting down all agents gracefully...")
        self._detach_all_desktop_managers()
        self._shutting_down = True
        event.ignore()

        self.agents_pending_shutdown = len(self.agent_views)
        if self.agents_pending_shutdown == 0:
            self.ui_shutdown_complete.emit()
            return

        for aid, view in self.agent_views.items():
            orch = view.orchestrator
            orch.shutdown(force_sleep=False)

    def check_all_shutdown(self):
        if not self._shutting_down:
            return
        self.agents_pending_shutdown -= 1
        if self.agents_pending_shutdown <= 0:
            if hasattr(self.agent_manager, 'stop_hook_server'):
                self.agent_manager.stop_hook_server()
            if hasattr(self.agent_manager, 'stop_chatroom_notifier'):
                self.agent_manager.stop_chatroom_notifier()
            self.ui_shutdown_complete.emit()

    def keyPressEvent(self, event: QKeyEvent):
        if (
            event.key() == Qt.Key_Escape
            and event.modifiers() == Qt.NoModifier
            and self._has_active_desktop_session()
        ):
            self._interrupt_active_desktop_sessions(trigger="gui_stop_button")
            event.accept()
            return
        if event.key() == Qt.Key_QuoteLeft or event.key() == Qt.Key_AsciiTilde:
            if self.current_agent_id and self.current_agent_id in self.agent_views:
                view = self.agent_views[self.current_agent_id]
                if view.text_input.hasFocus():
                    super().keyPressEvent(event)
                    return
            elif self.current_agent_id == "__chatroom__":
                if self.chatroom_view.text_input.hasFocus():
                    super().keyPressEvent(event)
                    return
            self.consoles_stack.setVisible(
                not self.consoles_stack.isVisible())
        else:
            super().keyPressEvent(event)

