import os
import sys
import tempfile
import shutil
import pytest
from unittest.mock import MagicMock, patch


from PySide6.QtWidgets import QMessageBox, QWidget
from PySide6.QtCore import Signal as QtSignal
from core.agent_manager import AgentManager
from core.chat_history_manager import ChatHistoryManager
from core.events import Signal as CoreSignal
from core.settings_manager import SettingsManager
from gui.main_window import MainWindow


class _LightweightOrchestrator:
    """Fast orchestrator stub with real SettingsManager, ChatHistoryManager, and Signals."""

    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.settings_manager = SettingsManager(agent_id=agent_id)
        self.chat_history_manager = ChatHistoryManager(agent_id=agent_id)
        self.is_paused = bool(self.settings_manager.get("core.paused", False))
        self.is_busy = False
        self.is_thinking = False
        self.pulse_engine = None
        self.on_message_appended = CoreSignal()
        self.on_message_record_appended = CoreSignal()
        self.on_thought_card_updated = CoreSignal()
        self.on_busy_state_changed = CoreSignal()
        self.on_amplitude_emitted = CoreSignal()
        self.on_waveform_emitted = CoreSignal()
        self.on_paused_state_changed = CoreSignal()
        self.on_pause_pending = CoreSignal()
        self.on_tool_started = CoreSignal()
        self.on_tool_finished = CoreSignal()
        self.on_listening_state_changed = CoreSignal()
        self.on_somatic_state_changed = CoreSignal()
        self.on_shutdown_complete = CoreSignal()

    def get_somatic_ui_summary(self):
        return {"is_drowsy": False, "tooltip": "Fatigue: 0%", "sleep_pressure": 0.0}

    def compute_sleep_pressure(self):
        return {"is_drowsy": False, "tooltip": "Fatigue: 0%", "sleep_pressure": 0.0}

    def reload_settings(self, *args, **kwargs):
        pass

    def shutdown(self, force_sleep=False):
        self.on_shutdown_complete.emit()


class _LightweightSettingsPanel(QWidget):
    """Fast SettingsPanelWidget stand-in for MainWindow layout/menu/sidebar tests."""

    close_requested = QtSignal()
    wizard_finished = QtSignal()
    settings_saved = QtSignal(object)
    agent_restored = QtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.agent_manager = None
        self.wizard_mode = False
        self.settings = None
        self.current_section_index = 0

    def set_wizard_mode(self, enabled: bool):
        self.wizard_mode = bool(enabled)

    def load_settings(self, settings_manager):
        self.settings = settings_manager

    def set_agent_settings(self, settings_manager):
        self.settings = settings_manager

    def load_agent_settings(self, settings_manager):
        self.settings = settings_manager

    def load_system_config(self):
        pass

    def set_section(self, idx: int):
        self.current_section_index = idx

    def show_section(self, idx: int):
        self.current_section_index = idx

    def save_settings(self):
        self.settings_saved.emit(self.settings)


class _LightweightEngramPanel(QWidget):
    """Fast EngramManagerPanel stand-in for MainWindow layout/menu/sidebar tests."""

    close_requested = QtSignal()
    engrams_changed = QtSignal(str)

    def __init__(self, agent_manager, parent=None):
        super().__init__(parent)
        self.agent_manager = agent_manager

    def set_agent(self, agent_id: str):
        pass

    def set_agent_id(self, agent_id: str):
        pass

    def refresh(self):
        pass


@pytest.fixture
def temp_environment(monkeypatch):
    from core.chatroom_manager import ChatroomManager
    ChatroomManager._instance = None

    temp_dir = tempfile.mkdtemp(prefix="openamity_menu_test_")
    monkeypatch.setattr("config.paths.get_app_data_dir", lambda: temp_dir)
    monkeypatch.setattr("config.paths.get_base_dir_for",
                        lambda aid: os.path.join(temp_dir, "agents", aid) if aid else os.path.join(temp_dir, "agents", "default"))
    monkeypatch.setattr("config.paths.get_mempalace_dir",
                        lambda aid: os.path.join(temp_dir, "agents", aid, "mempalace") if aid else os.path.join(temp_dir, "agents", "default", "mempalace"))
    monkeypatch.setattr("config.paths.get_chatroom_dir", lambda: os.path.join(temp_dir, "chatroom"))

    # Avoid booting heavy backend services (ChromaDB/ONNX/Cerebrum/PulseEngine/HookServer)
    # when exercising MainWindow menu, sidebar, and tab-switching behavior.
    monkeypatch.setattr(AgentManager, "start_hook_server", lambda self: None)
    monkeypatch.setattr("gui.main_window.EngramManagerPanel", _LightweightEngramPanel)

    def _fast_get_orchestrator(self, agent_id):
        if agent_id not in self.orchestrators:
            self.orchestrators[agent_id] = _LightweightOrchestrator(agent_id)
        return self.orchestrators[agent_id]

    monkeypatch.setattr(AgentManager, "get_orchestrator", _fast_get_orchestrator)
    monkeypatch.setattr(AgentManager, "start_agent", _fast_get_orchestrator)

    yield temp_dir

    ChatroomManager._instance = None
    shutil.rmtree(temp_dir, ignore_errors=True)


def test_hamburger_menu_partitioning_and_chatroom_visibility(qapp, temp_environment):
    agent_manager = AgentManager()
    aid1 = agent_manager.create_new_agent()
    aid2 = agent_manager.create_new_agent()

    with patch("gui.main_window.SpellCheckHighlighter"), patch("gui.settings_panel.SettingsPanelWidget", _LightweightSettingsPanel):
        window = MainWindow(agent_manager)

    actions = window.hamburger_menu.actions()

    # Verify action sequence:
    # 7 agent sections + 1 Engram Manager + 1 Consolidate & Sleep + 1 Delete Agent + 2 Chatroom sections + 1 Separator + 1 System Settings + 1 Exit = 15 items
    assert len(actions) == 15

    expected_agent_titles = [
        "Cognitive Provider",
        "Basic Agent Settings",
        "Agent Values and Aspirations",
        "Agent Voice",
        "Media Provider",
        "Social Accounts",
        "Other Agent Settings",
        "Engram Manager",
        "Consolidate & Sleep",
        "Delete Agent"
    ]

    for idx, title in enumerate(expected_agent_titles):
        assert actions[idx].text() == title
        assert not actions[idx].isSeparator()

    # Verify chatroom actions
    assert actions[10].text() == "Edit Chatroom"
    assert actions[11].text() == "Delete Chatroom"

    # Verify partition separator is at index 12
    assert actions[12].isSeparator()

    # Verify system sections below the partition line
    assert actions[13].text() == "System Settings"
    assert not actions[13].isSeparator()
    assert actions[14].text() == "Exit"
    assert not actions[14].isSeparator()

    # Test Agent View State
    window.switch_to_agent(aid1)
    assert window.hamburger_btn.parentWidget() is window.chatroom_sidebar.settings_bar
    assert not window.chatroom_sidebar.settings_bar.isHidden()
    assert not window.hamburger_btn.isHidden()
    for action in window.agent_menu_actions:
        assert action.isVisible()
    for action in window.chatroom_menu_actions:
        assert not action.isVisible()
    assert window.menu_separator.isVisible()
    assert actions[13].isVisible()  # System Settings
    assert actions[14].isVisible()  # Exit

    visible_in_agent_view = [a.text() for a in actions if not a.isSeparator() and a.isVisible()]
    assert visible_in_agent_view == [
        "Cognitive Provider",
        "Basic Agent Settings",
        "Agent Values and Aspirations",
        "Agent Voice",
        "Media Provider",
        "Social Accounts",
        "Other Agent Settings",
        "Engram Manager",
        "Consolidate & Sleep",
        "Delete Agent",
        "System Settings",
        "Exit"
    ]

    # Test Chatroom View State
    window.switch_to_chatroom()
    assert not window.hamburger_btn.isHidden()
    for action in window.agent_menu_actions:
        assert not action.isVisible()
    for action in window.chatroom_menu_actions:
        assert action.isVisible()
    assert window.menu_separator.isVisible()
    assert actions[13].isVisible()  # System Settings
    assert actions[14].isVisible()  # Exit

    visible_in_chatroom = [a.text() for a in actions if not a.isSeparator() and a.isVisible()]
    assert visible_in_chatroom == ["Edit Chatroom", "Delete Chatroom", "System Settings", "Exit"]

    # Collapsing sidebar hides settings bar and hamburger button completely
    window.chatroom_sidebar.set_collapsed(True)
    assert window.chatroom_sidebar.settings_bar.isHidden()
    window.chatroom_sidebar.set_collapsed(False)
    assert not window.chatroom_sidebar.settings_bar.isHidden()

    # Test switching back to Agent View
    window.switch_to_agent(aid2)
    assert not window.hamburger_btn.isHidden()
    for action in window.agent_menu_actions:
        assert action.isVisible()
    for action in window.chatroom_menu_actions:
        assert not action.isVisible()
    assert window.menu_separator.isVisible()
    assert actions[13].isVisible()
    assert actions[14].isVisible()

    window.close()


def test_dynamic_agent_tabs_and_context_switching(qapp, temp_environment):
    from core.chatroom_manager import ChatroomManager
    agent_manager = AgentManager()
    aid1 = agent_manager.create_new_agent()
    aid2 = agent_manager.create_new_agent()
    uid1 = agent_manager.get_agent_uid(aid1)

    cm = ChatroomManager()
    # Create room with only aid1 access
    room_id = cm.create_chatroom("Alpha Room", members=[{"agent_uid": uid1, "watch": False}])

    with patch("gui.main_window.SpellCheckHighlighter"), patch("gui.settings_panel.SettingsPanelWidget", _LightweightSettingsPanel):
        window = MainWindow(agent_manager)

    # Top agent tab bar has been removed
    assert not hasattr(window, "header_widget")
    assert not hasattr(window, "tabs_layout")

    # Initially in Agent DM view with all agents in sidebar and + New Agent last
    assert window.current_context == ("all", None)
    sidebar = window.chatroom_sidebar
    agents_layout = sidebar.agents_layout
    sidebar_agent_ids = [
        agents_layout.itemAt(i).widget().agent_id
        for i in range(agents_layout.count() - 1)
    ]
    assert aid1 in sidebar_agent_ids
    assert aid2 in sidebar_agent_ids
    assert agents_layout.itemAt(agents_layout.count() - 1).widget() is sidebar.btn_add_agent

    # Switch to room
    window.switch_to_chatroom(room_id)
    assert window.current_context == ("room", room_id)
    assert list(sidebar.room_member_buttons.keys()) == [aid1]
    assert room_id in sidebar.room_edit_buttons

    # Clicking + Edit Room opens ChatroomEditorPanel
    sidebar.room_edit_buttons[room_id].click()
    assert window.stacked_layout.currentIndex() == 2
    window.hide_chatroom_editor()
    assert window.stacked_layout.currentIndex() == 0

    # Collapse Agents header, then click sub-listed agent -> opens DM and auto-expands Agents
    sidebar.set_agents_collapsed(True)
    assert sidebar.agents_container.isHidden()
    sidebar.room_member_buttons[aid1].click()
    assert window.current_context == ("all", None)
    assert window.current_agent_id == aid1
    assert not sidebar.agents_container.isHidden()
    assert len(sidebar.room_member_buttons) == 0

    window.close()


def test_tab_change_hides_settings_panel_except_wizard(qapp, temp_environment):
    agent_manager = AgentManager()
    aid1 = agent_manager.create_new_agent()
    aid2 = agent_manager.create_new_agent()

    with patch("gui.main_window.SpellCheckHighlighter"), patch("gui.settings_panel.SettingsPanelWidget", _LightweightSettingsPanel):
        window = MainWindow(agent_manager)

    # 1. Open normal settings panel (section 0)
    window.show_settings_section(0)
    assert window.stacked_layout.currentIndex() == 1
    assert not window.settings_panel.wizard_mode

    # Switch tabs to another agent -> settings should hide (stacked_layout index 0)
    window.switch_to_agent(aid2)
    assert window.stacked_layout.currentIndex() == 0

    # Open system settings (section 6)
    window.show_settings_section(6)
    assert window.stacked_layout.currentIndex() == 1

    # Switch tabs to chatroom -> settings should hide
    window.switch_to_chatroom()
    assert window.stacked_layout.currentIndex() == 0

    # 2. Wizard mode (first-run)
    window.settings_panel.set_wizard_mode(True)
    window.stacked_layout.setCurrentIndex(1)

    # Switch tab while in wizard mode -> settings should remain visible
    window.switch_to_agent(aid1)
    assert window.stacked_layout.currentIndex() == 1

    window.close()


def test_tab_widths_remain_constant_on_selection(qapp, temp_environment):
    from core.chatroom_manager import ChatroomManager

    agent_manager = AgentManager()
    aid1 = agent_manager.create_new_agent()
    aid2 = agent_manager.create_new_agent()
    uid1 = agent_manager.get_agent_uid(aid1)

    cm = ChatroomManager()
    rid = cm.create_chatroom("Width Room", members=[{"agent_uid": uid1, "watch": False}])

    with patch("gui.main_window.SpellCheckHighlighter"), patch("gui.settings_panel.SettingsPanelWidget", _LightweightSettingsPanel):
        window = MainWindow(agent_manager)

    # 1. Check Chatroom SidebarTabButton sizeHint when unselected vs selected
    room_btn = window.chatroom_sidebar.room_buttons[rid]
    window.switch_to_agent(aid1)
    chatroom_unselected_size = room_btn.sizeHint()

    window.switch_to_chatroom(rid)
    chatroom_selected_size = room_btn.sizeHint()

    assert chatroom_unselected_size.width() == chatroom_selected_size.width()

    # 2. Check SidebarAgentButton sizeHint when unselected vs selected vs different states
    agent_btn = window.tab_buttons[aid1]

    agent_btn.set_selected(False)
    agent_unselected_width = agent_btn.sizeHint().width()

    agent_btn.set_selected(True)
    agent_selected_width = agent_btn.sizeHint().width()

    assert agent_unselected_width == agent_selected_width

    # 3. Check SidebarAgentButton sizeHint across activity states (thinking, speaking, idle)
    agent_btn.set_activity_state("thinking")
    assert agent_btn.sizeHint().width() == agent_unselected_width

    agent_btn.set_activity_state("speaking")
    assert agent_btn.sizeHint().width() == agent_unselected_width

    agent_btn.set_activity_state("idle")
    assert agent_btn.sizeHint().width() == agent_unselected_width

    window.close()


def test_switching_away_from_open_settings_commits_settings(qapp, settings_panel, temp_environment):
    agent_manager = AgentManager()
    aid1 = agent_manager.create_new_agent()
    aid2 = agent_manager.create_new_agent()

    with patch("gui.main_window.SpellCheckHighlighter"), patch(
        "gui.settings_panel.SettingsPanelWidget", return_value=settings_panel
    ):
        window = MainWindow(agent_manager)

    try:
        window.switch_to_agent(aid1)
        # Open settings section 1 (Values and Aspirations)
        window.show_settings_section(1)
        assert window.stacked_layout.currentIndex() == 1

        # Modify values in the panel
        window.settings_panel.ui_core_values.add_item("Courage")

        # Settings should not be committed yet
        sm1 = window.agent_views[aid1].settings_manager
        assert "Courage" not in sm1.get("core.agent.core-values", [])

        # Switch to aid2
        window.switch_to_agent(aid2)

        # Panel should be closed and aid1's settings committed
        assert window.stacked_layout.currentIndex() == 0
        assert "Courage" in sm1.get("core.agent.core-values", [])
    finally:
        window.stacked_layout.removeWidget(settings_panel)
        settings_panel.setParent(None)
        window.close()


def test_delete_current_chatroom(qapp, temp_environment):
    from core.chatroom_manager import ChatroomManager
    agent_manager = AgentManager()
    aid1 = agent_manager.create_new_agent()
    uid1 = agent_manager.get_agent_uid(aid1)

    cm = ChatroomManager()
    rid = cm.create_chatroom("Project Delta", members=[{"agent_uid": uid1, "watch": False}])

    with patch("gui.main_window.SpellCheckHighlighter"), patch("gui.settings_panel.SettingsPanelWidget", _LightweightSettingsPanel):
        window = MainWindow(agent_manager)

    # Switch to the created room
    window.switch_to_chatroom(rid)
    assert window.current_context == ("room", rid)
    assert window.current_chatroom_id == rid

    # Test cancel deletion (QMessageBox.No)
    with patch.object(QMessageBox, "question", return_value=QMessageBox.No):
        window.delete_current_chatroom()
        # Room should still exist and context unchanged
        assert cm.get_chatroom(rid)["deleted_at"] is None
        assert window.current_context == ("room", rid)

    # Test confirm deletion (QMessageBox.Yes)
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
        window.delete_current_chatroom()
        # Room should be deleted and window switched to All Agents
        assert cm.get_chatroom(rid)["deleted_at"] is not None
        assert window.current_context == ("all", None)
        assert rid not in [r["id"] for r in cm.list_chatrooms()]

    window.close()


def test_background_speaking_agent_and_shortcut_collapse_and_menu_popup(qapp, temp_environment):
    agent_manager = AgentManager()
    aid1 = agent_manager.create_new_agent()
    aid2 = agent_manager.create_new_agent()

    with patch("gui.main_window.SpellCheckHighlighter"), patch("gui.settings_panel.SettingsPanelWidget", _LightweightSettingsPanel):
        window = MainWindow(agent_manager)

    window.switch_to_agent(aid1)

    # Upward hamburger menu popup opens cleanly when expanded
    window.chatroom_sidebar._show_hamburger_menu()
    qapp.processEvents()
    window.hamburger_menu.close()

    # Toggle collapse via Ctrl+B shortcut signal
    assert window.chatroom_sidebar.is_collapsed() is False
    window.sidebar_toggle_shortcut.activated.emit()
    assert window.chatroom_sidebar.is_collapsed() is True

    # Background agent aid2 starts speaking while selected agent aid1 is thinking
    window.ui_agent_busy_state_changed.emit(aid1, True, False)
    window.ui_agent_busy_state_changed.emit(aid2, True, True)
    qapp.processEvents()

    # Selected agent's visualizer stays hidden; background agent view is not shown; collapsed rail prioritizes speaking
    assert window.agent_views[aid1].visualizer.isHidden() is True
    assert window.agent_views[aid2].isVisible() is False
    assert window.chatroom_sidebar.collapsed_strip.activity_state == "speaking"

    # Toggle back via shortcut
    window.sidebar_toggle_shortcut.activated.emit()
    assert window.chatroom_sidebar.is_collapsed() is False

    window.close()


def test_mainwindow_async_task_glow_priority_and_lifecycle(qapp, temp_environment):
    """Verify 3-tier priority (speaking > thinking > async > idle) via MainWindow orchestrator signals."""
    agent_manager = AgentManager()
    aid1 = agent_manager.create_new_agent()
    aid2 = agent_manager.create_new_agent()

    with patch("gui.main_window.SpellCheckHighlighter"), patch("gui.settings_panel.SettingsPanelWidget", _LightweightSettingsPanel):
        window = MainWindow(agent_manager)

    try:
        window.switch_to_agent(aid1)
        orch1 = agent_manager.get_orchestrator(aid1)
        btn1 = window.tab_buttons[aid1]
        view1 = window.agent_views[aid1]

        # 1. Synchronous tool call does NOT trigger 'async' glow
        orch1.on_tool_started.emit("sync_1", "WebSearch", "🔍", "#00BCD4", "WebSearch_search: q='hi'", False)
        qapp.processEvents()
        assert btn1.activity_state == "idle"

        # 2. Async tool starts while working and speaking -> speaking (1) takes precedence
        orch1.on_busy_state_changed.emit(True, True)
        orch1.on_tool_started.emit("async_1", "Terminal", "💻", "#F39C12", "Terminal_run_async: command_str='sleep 5'", True)
        qapp.processEvents()
        assert btn1.activity_state == "speaking"

        # 3. Speaking stops while still thinking/working and async task runs -> thinking (2) takes precedence
        orch1.on_busy_state_changed.emit(True, False)
        qapp.processEvents()
        assert btn1.activity_state == "thinking"

        # 4. Thinking/working stops while async task is still running -> muted grey 'async' (3)
        orch1.on_busy_state_changed.emit(False, False)
        qapp.processEvents()
        assert btn1.activity_state == "async"
        # AgentView input controls remain in normal idle mode (not Stop/Interject)
        assert view1.btn_pause.text() == "❚❚"
        assert view1.loading_bar.isHidden() is True

        # 5. Multiple concurrent async tasks: finishing one keeps 'async'; duplicate finish is idempotent
        orch1.on_tool_started.emit("async_2", "Subagent", "🤖", "#E040FB", "Subagent_spawn: task='research'", True)
        qapp.processEvents()
        assert btn1.activity_state == "async"

        orch1.on_tool_finished.emit("async_1")
        orch1.on_tool_finished.emit("async_1")  # duplicate finish
        qapp.processEvents()
        assert btn1.activity_state == "async"

        # 6. Pausing overrides 'async' to 'idle'; unpausing while async_2 is still tracked restores 'async'
        orch1.on_paused_state_changed.emit(True)
        qapp.processEvents()
        assert btn1.is_paused is True
        assert btn1.activity_state == "idle"

        orch1.on_paused_state_changed.emit(False)
        qapp.processEvents()
        assert btn1.is_paused is False
        assert btn1.activity_state == "async"

        # 7. Collapsed rail reflects 'async' for aid1, overridden by aid2 thinking/speaking
        window.chatroom_sidebar.set_collapsed(True)
        qapp.processEvents()
        assert window.chatroom_sidebar.collapsed_strip.activity_state == "async"

        orch2 = agent_manager.get_orchestrator(aid2)
        orch2.on_busy_state_changed.emit(True, False)
        qapp.processEvents()
        assert window.chatroom_sidebar.collapsed_strip.activity_state == "thinking"

        orch2.on_busy_state_changed.emit(False, False)
        qapp.processEvents()
        assert window.chatroom_sidebar.collapsed_strip.activity_state == "async"

        # 8. Final async task finishes -> returns to 'idle'
        orch1.on_tool_finished.emit("async_2")
        qapp.processEvents()
        assert btn1.activity_state == "idle"
        assert window.chatroom_sidebar.collapsed_strip.activity_state == "idle"
    finally:
        window.close()
        qapp.processEvents()


