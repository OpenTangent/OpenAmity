import os
import sys
import tempfile
import shutil
import pytest
from unittest.mock import MagicMock, patch


from PySide6.QtCore import Qt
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
    wizard_cancelled = QtSignal()
    settings_saved = QtSignal(object)
    agent_restored = QtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.agent_manager = None
        self.wizard_mode = False
        self.wizard_cancel_allowed = False
        self.settings = None
        self.current_section_index = 0

    def set_wizard_mode(self, enabled: bool, allow_cancel: bool = False):
        self.wizard_mode = bool(enabled)
        self.wizard_cancel_allowed = bool(enabled and allow_cancel)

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
        self.agent_id = agent_id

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


def _make_window(temp_environment, n_agents=2):
    agent_manager = AgentManager()
    aids = [agent_manager.create_new_agent() for _ in range(n_agents)]
    with patch("gui.main_window.SpellCheckHighlighter"), patch("gui.settings_panel.SettingsPanelWidget", _LightweightSettingsPanel):
        window = MainWindow(agent_manager)
    # New agents boot into the first-run wizard (which locks Settings); finish it.
    window.settings_panel.set_wizard_mode(False)
    window.on_wizard_finished()
    return window, agent_manager, aids


AGENT_SUB_LABELS = [
    "Cognitive Provider",
    "Basic Agent Settings",
    "Agent Values and Aspirations",
    "Agent Voice",
    "Media Provider",
    "Social Accounts",
    "Other Agent Settings",
    "Engram Manager",
    "Delete Agent",
]


def test_cog_button_icon_and_legacy_menu_removed(qapp, temp_environment):
    window, _, aids = _make_window(temp_environment)
    sb = window.chatroom_sidebar
    assert window.btn_open_amity_settings is sb.btn_open_amity_settings
    assert window.btn_open_amity_settings.parentWidget() is sb.settings_bar
    assert not window.btn_open_amity_settings.icon().isNull()
    assert window.btn_open_amity_settings.text() in ("", None)
    assert window.btn_open_amity_settings.toolTip() == "Open Amity Settings (Ctrl+,)"
    for name in ("ham" + "burger_menu", "ham" + "burger_btn", "agent_menu_actions", "chatroom_menu_actions",
                 "action_engram_manager", "action_consolidate_sleep", "action_delete_agent",
                 "action_edit_chatroom", "action_delete_chatroom", "menu_separator"):
        assert not hasattr(window, name), name
    # Visible in both agent and chatroom views; hidden only when collapsed
    window.switch_to_agent(aids[0])
    assert not window.btn_open_amity_settings.isHidden()
    window.switch_to_chatroom()
    assert not window.btn_open_amity_settings.isHidden()
    sb.set_collapsed(True)
    assert sb.settings_bar.isHidden()
    sb.set_collapsed(False)
    assert not sb.settings_bar.isHidden()
    window.close()


def test_cog_ctrl_comma_and_close_button_switch_panels(qapp, temp_environment):
    window, _, aids = _make_window(temp_environment)
    sb = window.chatroom_sidebar
    panel = sb.open_amity_settings_panel
    assert sb.sidebar_panels_stack.currentIndex() == 0

    window.btn_open_amity_settings.click()
    assert sb.sidebar_panels_stack.currentIndex() == 1
    assert sb.is_settings_panel_open()
    assert window.btn_open_amity_settings.toolTip() == "Close Open Amity Settings (Ctrl+,)"
    window.btn_open_amity_settings.click()
    assert sb.sidebar_panels_stack.currentIndex() == 0
    assert window.btn_open_amity_settings.toolTip() == "Open Amity Settings (Ctrl+,)"

    assert window.settings_toggle_shortcut.key().toString() == "Ctrl+,"
    window.settings_toggle_shortcut.activated.emit()
    assert sb.is_settings_panel_open()
    panel.btn_close_settings.click()
    assert not sb.is_settings_panel_open()
    window.settings_toggle_shortcut.activated.emit()
    window.settings_toggle_shortcut.activated.emit()
    assert not sb.is_settings_panel_open()

    # Collapse / expand preserves the open panel
    window.btn_open_amity_settings.click()
    sb.set_collapsed(True)
    sb.set_collapsed(False)
    assert sb.is_settings_panel_open()
    window.close()


def test_preexpansion_active_agent_vs_chatroom(qapp, temp_environment):
    from core.chatroom_manager import ChatroomManager
    window, am, aids = _make_window(temp_environment)
    uid = am.get_agent_uid(aids[0])
    rid = ChatroomManager().create_chatroom("Pre Room", members=[{"agent_uid": uid, "watch": False}])
    window.chatroom_sidebar.refresh_rooms()
    panel = window.chatroom_sidebar.open_amity_settings_panel

    window.switch_to_agent(aids[1])
    window.toggle_open_amity_settings()
    assert panel.expanded_target() == ("agent", aids[1])
    window.toggle_open_amity_settings()
    assert panel.expanded_target() is None

    window.switch_to_chatroom(rid)
    window.toggle_open_amity_settings()
    assert panel.expanded_target() == ("chatroom", rid)
    window.close()


def test_single_expansion_accordion_across_agents_and_chatrooms(qapp, temp_environment):
    from core.chatroom_manager import ChatroomManager
    window, am, aids = _make_window(temp_environment)
    uid = am.get_agent_uid(aids[0])
    cm = ChatroomManager()
    r1 = cm.create_chatroom("One", members=[{"agent_uid": uid, "watch": False}])
    r2 = cm.create_chatroom("Two", members=[{"agent_uid": uid, "watch": False}])
    window.chatroom_sidebar.refresh_rooms()
    window.btn_open_amity_settings.click()
    panel = window.chatroom_sidebar.open_amity_settings_panel
    panel.collapse_all()

    panel._agent_rows[aids[0]].click()
    assert panel.expanded_target() == ("agent", aids[0])
    panel._agent_rows[aids[1]].click()
    assert panel.expanded_target() == ("agent", aids[1])
    assert not panel._agent_subs[aids[0]].isHidden() is True or panel._agent_subs[aids[0]].isHidden()
    assert panel._agent_subs[aids[0]].isHidden()
    panel._room_rows[r1].click()
    assert panel.expanded_target() == ("chatroom", r1)
    assert panel._agent_subs[aids[1]].isHidden()
    panel._room_rows[r2].click()
    assert panel.expanded_target() == ("chatroom", r2)
    assert panel._room_subs[r1].isHidden()
    panel._room_rows[r2].click()
    assert panel.expanded_target() is None
    window.close()


def test_sub_item_counts_labels_and_general_settings(qapp, temp_environment):
    from core.chatroom_manager import ChatroomManager
    window, am, aids = _make_window(temp_environment)
    uid = am.get_agent_uid(aids[0])
    rid = ChatroomManager().create_chatroom("Lbl", members=[{"agent_uid": uid, "watch": False}])
    window.chatroom_sidebar.refresh_rooms()
    panel = window.chatroom_sidebar.open_amity_settings_panel
    for aid in aids:
        btns = panel._agent_sub_buttons[aid]
        labels = [b.text() for b in btns.values()]
        assert len(btns) == 9
        assert labels == AGENT_SUB_LABELS
        assert "Consolidate & Sleep" not in labels
        assert "Delete Agent" in labels
    assert [b.text() for b in panel._room_sub_buttons[rid].values()] == ["Edit Chatroom", "Delete Chatroom"]
    assert panel.btn_system_settings.text() == "System Settings"
    assert panel.btn_exit.text() == "Exit"
    # All three section headers are static (non-collapsible QLabels, no chevrons)
    from PySide6.QtWidgets import QLabel
    for attr, expected_text in (
        ("lbl_agents_header", "✦ Agent Settings"),
        ("lbl_chatrooms_header", "🗫 Chatroom Settings"),
        ("lbl_general_header", "General Settings"),
    ):
        hdr = getattr(panel, attr)
        assert isinstance(hdr, QLabel)
        assert hdr.text() == expected_text
        assert not hasattr(hdr, "is_collapsed")
    assert not hasattr(panel, "btn_agents_header")
    assert not hasattr(panel, "btn_chatrooms_header")
    # All section containers and General settings stay visible regardless of accordion state
    panel.collapse_all()
    assert not panel.agents_container.isHidden()
    assert not panel.rooms_container.isHidden()
    assert not panel.btn_system_settings.isHidden()
    assert not panel.btn_exit.isHidden()
    window.close()


def test_agent_section_routing_highlight_and_autosave(qapp, temp_environment):
    window, _, aids = _make_window(temp_environment)
    window.switch_to_agent(aids[0])
    window.btn_open_amity_settings.click()
    sb = window.chatroom_sidebar
    panel = sb.open_amity_settings_panel

    # Target a non-active agent
    panel.agent_section_requested.emit(aids[1], 3)
    assert window.stacked_layout.currentIndex() == 1
    assert window.settings_panel.current_section_index == 3
    assert window.settings_panel.settings is window.agent_views[aids[1]].settings_manager
    assert panel.active_item() == ("agent_section", aids[1], 3)
    assert window.current_agent_id == aids[0]  # conversation view unchanged

    # Switching sections auto-saves the open page
    saved = []
    window.settings_panel.settings_saved.connect(lambda *_: saved.append(1))
    panel.agent_section_requested.emit(aids[0], 1)
    assert saved
    assert panel.active_item() == ("agent_section", aids[0], 1)
    assert window.settings_panel.settings is window.agent_views[aids[0]].settings_manager

    # System settings
    saved.clear()
    panel.btn_system_settings.click()
    assert saved
    assert window.settings_panel.current_section_index == 8
    assert panel.active_item() == ("system_settings",)
    assert window.stacked_layout.currentIndex() == 1

    # Closing via the X auto-saves, returns to index 0 and highlights clear
    saved.clear()
    panel.btn_close_settings.click()
    assert saved
    assert window.stacked_layout.currentIndex() == 0
    assert not sb.is_settings_panel_open()
    assert panel.active_item() is None
    window.close()


def test_engram_manager_targets_non_active_agent(qapp, temp_environment):
    window, _, aids = _make_window(temp_environment)
    window.switch_to_agent(aids[0])
    seen = []
    window.engram_manager_panel.set_agent_id = lambda aid: seen.append(aid)
    window.btn_open_amity_settings.click()
    panel = window.chatroom_sidebar.open_amity_settings_panel
    panel._agent_sub_buttons[aids[1]][("agent_engram", aids[1])].click()
    assert window.stacked_layout.currentIndex() == 3
    assert seen[-1] == aids[1]
    assert panel.active_item() == ("agent_engram", aids[1])
    assert window.current_agent_id == aids[0]
    # Closing the engram pane closes the Settings sidebar too
    window.hide_engram_manager()
    assert window.stacked_layout.currentIndex() == 0
    assert not window.chatroom_sidebar.is_settings_panel_open()
    window.close()


def test_consolidate_sleep_targets_non_active_agent(qapp, temp_environment):
    window, _, aids = _make_window(temp_environment)
    window.switch_to_agent(aids[0])
    for aid in aids:
        orch = window.agent_views[aid].orchestrator
        orch.trigger_sleep_cycle = MagicMock()
    window.btn_open_amity_settings.click()
    panel = window.chatroom_sidebar.open_amity_settings_panel
    assert ("agent_sleep", aids[1]) not in panel._agent_sub_buttons[aids[1]]
    panel.agent_section_requested.emit(aids[1], 2)
    assert window.stacked_layout.currentIndex() == 1

    # Trigger Consolidate Memories from the right-click context menu for non-active agent
    menu = window.chatroom_sidebar.create_agent_context_menu(aids[1])
    actions = {a.text(): a for a in menu.actions() if not a.isSeparator()}
    actions["Consolidate Memories"].trigger()
    menu.deleteLater()

    window.agent_views[aids[1]].orchestrator.trigger_sleep_cycle.assert_called_once()
    window.agent_views[aids[0]].orchestrator.trigger_sleep_cycle.assert_not_called()
    assert window.stacked_layout.currentIndex() == 0
    assert not window.chatroom_sidebar.is_settings_panel_open()

    # Wrapper delegates to the active agent
    window.consolidate_sleep_current_agent()
    window.agent_views[aids[0]].orchestrator.trigger_sleep_cycle.assert_called_once()
    window.close()


def test_agent_context_menu_actions_targeting_and_last_agent_guard(qapp, temp_environment):
    from PySide6.QtCore import QPoint
    from core.chatroom_manager import ChatroomManager
    from gui.settings_sidebar_panel import LAST_AGENT_TOOLTIP

    window, am, aids = _make_window(temp_environment, n_agents=2)
    uid0 = am.get_agent_uid(aids[0])
    rid = ChatroomManager().create_chatroom("Ctx Room", members=[{"agent_uid": uid0, "watch": True}])
    sb = window.chatroom_sidebar
    sb.refresh_rooms()
    panel = sb.open_amity_settings_panel

    window.switch_to_agent(aids[0])
    for aid in aids:
        window.agent_views[aid].orchestrator.trigger_sleep_cycle = MagicMock()

    # Context menu policy is enabled on top-level agent buttons and room-member agent buttons
    assert sb.agent_buttons[aids[0]].contextMenuPolicy() == Qt.CustomContextMenu
    assert sb.agent_buttons[aids[1]].contextMenuPolicy() == Qt.CustomContextMenu

    # Verify right-click signal invokes _show_agent_context_menu with the clicked agent_id
    with patch.object(sb, "_show_agent_context_menu") as mock_show:
        sb.agent_buttons[aids[1]].customContextMenuRequested.emit(QPoint(5, 5))
        mock_show.assert_called_once()
        assert mock_show.call_args.args[0] == aids[1]

    window.switch_to_chatroom(rid)
    assert sb.room_member_buttons[aids[0]].contextMenuPolicy() == Qt.CustomContextMenu
    with patch.object(sb, "_show_agent_context_menu") as mock_show:
        sb.room_member_buttons[aids[0]].customContextMenuRequested.emit(QPoint(5, 5))
        mock_show.assert_called_once()
        assert mock_show.call_args.args[0] == aids[0]
    window.switch_to_agent(aids[0])

    # Inspect menu structure and exact order for non-active agent aids[1]
    menu = sb.create_agent_context_menu(aids[1])
    non_sep = [a for a in menu.actions() if not a.isSeparator()]
    assert [a.text() for a in non_sep] == [
        "Consolidate Memories",
        "Agent Settings",
        "Delete Agent",
    ]
    assert any(a.isSeparator() for a in menu.actions())
    assert all(a.isEnabled() for a in non_sep)

    # 1. Consolidate Memories -> triggers consolidate_sleep_agent(aids[1])
    non_sep[0].trigger()
    window.agent_views[aids[1]].orchestrator.trigger_sleep_cycle.assert_called_once()
    window.agent_views[aids[0]].orchestrator.trigger_sleep_cycle.assert_not_called()

    # 2. Agent Settings -> opens Settings sidebar with ("agent", aids[1]) expanded
    assert not sb.is_settings_panel_open()
    non_sep[1].trigger()
    assert sb.is_settings_panel_open()
    assert panel.expanded_target() == ("agent", aids[1])
    assert not panel._agent_subs[aids[1]].isHidden()
    assert panel._agent_subs[aids[0]].isHidden()
    sb.close_settings_panel()

    # 3. Delete Agent -> cancels on No, deletes on Yes
    with patch.object(QMessageBox, "question", return_value=QMessageBox.No):
        non_sep[2].trigger()
    assert aids[1] in window.agent_views

    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
        non_sep[2].trigger()
    assert aids[1] not in window.agent_views
    menu.deleteLater()

    # With only 1 agent remaining, Delete Agent is disabled with LAST_AGENT_TOOLTIP
    menu_last = sb.create_agent_context_menu(aids[0])
    last_actions = {a.text(): a for a in menu_last.actions() if not a.isSeparator()}
    assert last_actions["Consolidate Memories"].isEnabled()
    assert last_actions["Agent Settings"].isEnabled()
    assert not last_actions["Delete Agent"].isEnabled()
    assert last_actions["Delete Agent"].toolTip() == LAST_AGENT_TOOLTIP
    menu_last.deleteLater()
    window.close()


def test_chatroom_context_menu_actions_and_targeting(qapp, temp_environment):
    from PySide6.QtCore import QPoint
    from core.chatroom_manager import ChatroomManager

    window, am, aids = _make_window(temp_environment, n_agents=2)
    uid0 = am.get_agent_uid(aids[0])
    cm = ChatroomManager()
    r1 = cm.create_chatroom("Room One", members=[{"agent_uid": uid0, "watch": False}])
    r2 = cm.create_chatroom("Room Two", members=[{"agent_uid": uid0, "watch": False}])
    sb = window.chatroom_sidebar
    sb.refresh_rooms()
    panel = sb.open_amity_settings_panel

    window.switch_to_agent(aids[0])
    assert sb.room_buttons[r2].contextMenuPolicy() == Qt.CustomContextMenu

    with patch.object(sb, "_show_chatroom_context_menu") as mock_show:
        sb.room_buttons[r2].customContextMenuRequested.emit(QPoint(5, 5))
        mock_show.assert_called_once()
        assert mock_show.call_args.args[0] == r2

    menu = sb.create_chatroom_context_menu(r2)
    non_sep = [a for a in menu.actions() if not a.isSeparator()]
    assert [a.text() for a in non_sep] == ["Edit Chatroom", "Delete Chatroom"]
    assert any(a.isSeparator() for a in menu.actions())
    assert all(a.isEnabled() for a in non_sep)

    # 1. Edit Chatroom -> opens Settings sidebar with ("chatroom", r2) expanded
    assert not sb.is_settings_panel_open()
    non_sep[0].trigger()
    assert sb.is_settings_panel_open()
    assert panel.expanded_target() == ("chatroom", r2)
    assert not panel._room_subs[r2].isHidden()
    assert panel._room_subs[r1].isHidden()
    sb.close_settings_panel()

    # 2. Delete Chatroom -> cancels on No, deletes on Yes
    with patch.object(QMessageBox, "question", return_value=QMessageBox.No):
        non_sep[1].trigger()
    assert cm.get_chatroom(r2)["deleted_at"] is None

    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
        non_sep[1].trigger()
    assert cm.get_chatroom(r2)["deleted_at"] is not None
    assert r2 not in sb.room_buttons
    menu.deleteLater()
    window.close()


def test_context_menus_respect_wizard_mode_settings_lock(qapp, temp_environment):
    from core.chatroom_manager import ChatroomManager

    window, am, aids = _make_window(temp_environment, n_agents=2)
    uid0 = am.get_agent_uid(aids[0])
    rid = ChatroomManager().create_chatroom("Locked Room", members=[{"agent_uid": uid0, "watch": False}])
    sb = window.chatroom_sidebar
    sb.refresh_rooms()

    # Enable wizard mode -> settings-opening context menu items disabled and guarded
    window.settings_panel.set_wizard_mode(True)

    agent_menu = sb.create_agent_context_menu(aids[1])
    agent_actions = {a.text(): a for a in agent_menu.actions() if not a.isSeparator()}
    assert not agent_actions["Agent Settings"].isEnabled()
    assert agent_actions["Agent Settings"].toolTip() == "Complete agent setup first"
    agent_actions["Agent Settings"].trigger()
    assert not sb.is_settings_panel_open()
    sb.open_settings_panel(expanded_target=("agent", aids[1]))
    assert not sb.is_settings_panel_open()
    agent_menu.deleteLater()

    room_menu = sb.create_chatroom_context_menu(rid)
    room_actions = {a.text(): a for a in room_menu.actions() if not a.isSeparator()}
    assert not room_actions["Edit Chatroom"].isEnabled()
    assert room_actions["Edit Chatroom"].toolTip() == "Complete agent setup first"
    room_actions["Edit Chatroom"].trigger()
    assert not sb.is_settings_panel_open()
    sb.open_settings_panel(expanded_target=("chatroom", rid))
    assert not sb.is_settings_panel_open()
    room_menu.deleteLater()

    # Disable wizard mode -> settings-opening actions re-enable and expand exact targets
    window.settings_panel.set_wizard_mode(False)

    agent_menu2 = sb.create_agent_context_menu(aids[1])
    agent_actions2 = {a.text(): a for a in agent_menu2.actions() if not a.isSeparator()}
    assert agent_actions2["Agent Settings"].isEnabled()
    agent_actions2["Agent Settings"].trigger()
    assert sb.is_settings_panel_open()
    assert sb.open_amity_settings_panel.expanded_target() == ("agent", aids[1])
    agent_menu2.deleteLater()

    room_menu2 = sb.create_chatroom_context_menu(rid)
    room_actions2 = {a.text(): a for a in room_menu2.actions() if not a.isSeparator()}
    assert room_actions2["Edit Chatroom"].isEnabled()
    room_actions2["Edit Chatroom"].trigger()
    assert sb.is_settings_panel_open()
    assert sb.open_amity_settings_panel.expanded_target() == ("chatroom", rid)
    room_menu2.deleteLater()
    window.close()


def test_delete_agent_non_active_and_last_agent_disabled(qapp, temp_environment):
    window, _, aids = _make_window(temp_environment, n_agents=2)
    window.switch_to_agent(aids[0])
    window.btn_open_amity_settings.click()
    panel = window.chatroom_sidebar.open_amity_settings_panel

    # Right-hand view open on the agent that will be deleted
    panel.agent_section_requested.emit(aids[1], 1)
    assert window.stacked_layout.currentIndex() == 1
    with patch.object(QMessageBox, "question", return_value=QMessageBox.No):
        panel._agent_sub_buttons[aids[1]][("agent_delete", aids[1])].click()
    assert aids[1] in window.agent_views

    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
        panel._agent_sub_buttons[aids[1]][("agent_delete", aids[1])].click()
    assert aids[1] not in window.agent_views
    assert window.current_agent_id == aids[0]  # active chat view not switched
    assert window.stacked_layout.currentIndex() == 0
    assert aids[1] not in panel._agent_rows
    assert aids[1] not in window.chatroom_sidebar.agent_buttons

    # Last remaining agent: Delete disabled with tooltip
    btn = panel._agent_sub_buttons[aids[0]][("agent_delete", aids[0])]
    assert not btn.isEnabled()
    assert btn.toolTip() == "Cannot delete the last remaining agent"
    window.close()


def test_delete_active_agent_switches_view_and_wrapper(qapp, temp_environment):
    window, _, aids = _make_window(temp_environment, n_agents=3)
    window.switch_to_agent(aids[1])
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
        window.delete_current_agent()
    assert aids[1] not in window.agent_views
    assert window.current_agent_id in window.agent_views
    assert window.current_context == ("all", None)
    window.close()


def test_chatroom_edit_and_delete_targeting(qapp, temp_environment):
    from core.chatroom_manager import ChatroomManager
    window, am, aids = _make_window(temp_environment)
    uid = am.get_agent_uid(aids[0])
    cm = ChatroomManager()
    r1 = cm.create_chatroom("Active", members=[{"agent_uid": uid, "watch": False}])
    r2 = cm.create_chatroom("Other", members=[{"agent_uid": uid, "watch": False}])
    window.chatroom_sidebar.refresh_rooms()
    window.switch_to_chatroom(r1)
    window.btn_open_amity_settings.click()
    panel = window.chatroom_sidebar.open_amity_settings_panel

    panel._room_sub_buttons[r2][("chatroom_edit", r2)].click()
    assert window.stacked_layout.currentIndex() == 2
    assert window.chatroom_editor_panel.current_chatroom_id == r2
    assert panel.active_item() == ("chatroom_edit", r2)
    assert window.current_chatroom_id == r1

    # Deleting the room open in the editor closes the editor, keeps the active conversation
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
        panel._room_sub_buttons[r2][("chatroom_delete", r2)].click()
    assert cm.get_chatroom(r2)["deleted_at"] is not None
    assert window.stacked_layout.currentIndex() == 0
    assert window.current_context == ("room", r1)
    assert r2 not in panel._room_rows
    assert r2 not in window.chatroom_sidebar.room_buttons
    assert not window.chatroom_sidebar.is_settings_panel_open()

    # Deleting the active room switches back to agents
    window.btn_open_amity_settings.click()
    with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
        window.chatroom_sidebar.open_amity_settings_panel.chatroom_delete_requested.emit(r1)
    assert window.current_context == ("all", None)
    window.close()


def test_sidebar_main_pane_consistency(qapp, temp_environment):
    window, _, aids = _make_window(temp_environment)
    sb = window.chatroom_sidebar
    panel = sb.open_amity_settings_panel

    # hide_settings (X inside SettingsPanel) closes the sidebar too
    window.btn_open_amity_settings.click()
    panel.agent_section_requested.emit(aids[0], 1)
    window.hide_settings()
    assert window.stacked_layout.currentIndex() == 0 and not sb.is_settings_panel_open()

    # Chatroom editor close
    window.btn_open_amity_settings.click()
    window.open_new_chatroom()
    window.hide_chatroom_editor()
    assert window.stacked_layout.currentIndex() == 0 and not sb.is_settings_panel_open()

    # Chatroom saved
    window.btn_open_amity_settings.click()
    window.open_new_chatroom()
    window.on_chatroom_saved(1)
    assert window.stacked_layout.currentIndex() == 0 and not sb.is_settings_panel_open()

    # Cog closes main pane right-hand view
    window.btn_open_amity_settings.click()
    panel.agent_section_requested.emit(aids[0], 1)
    window.btn_open_amity_settings.click()
    assert window.stacked_layout.currentIndex() == 0 and not sb.is_settings_panel_open()
    window.close()


def test_live_agent_and_room_sync(qapp, temp_environment):
    from core.chatroom_manager import ChatroomManager
    window, am, aids = _make_window(temp_environment)
    panel = window.chatroom_sidebar.open_amity_settings_panel
    assert set(panel._agent_rows) == set(aids)
    new_id = am.create_new_agent()
    window.add_agent_tab(new_id)
    assert new_id in panel._agent_rows
    uid = am.get_agent_uid(aids[0])
    rid = ChatroomManager().create_chatroom("Live", members=[{"agent_uid": uid, "watch": False}])
    window.chatroom_sidebar.refresh_rooms()
    assert rid in panel._room_rows
    # Expanded target is preserved across refreshes
    panel.expand_target("agent", aids[0])
    window.chatroom_sidebar.refresh_agents()
    assert panel.expanded_target() == ("agent", aids[0])
    window.close()


def test_wizard_mode_locks_settings(qapp, temp_environment):
    window, _, aids = _make_window(temp_environment)
    sb = window.chatroom_sidebar
    # Toggling wizard mode directly on the panel (no set_settings_locked call) still locks
    window.settings_panel.set_wizard_mode(True)
    window.btn_open_amity_settings.click()
    assert not sb.is_settings_panel_open()
    window.settings_toggle_shortcut.activated.emit()
    assert not sb.is_settings_panel_open()
    window.open_open_amity_settings()
    assert not sb.is_settings_panel_open()
    assert window.btn_open_amity_settings.toolTip() == "Complete agent setup first"
    assert window.btn_open_amity_settings.cursor().shape() == Qt.ArrowCursor

    window.settings_panel.set_wizard_mode(False)
    window.btn_open_amity_settings.click()
    assert sb.is_settings_panel_open()
    assert window.btn_open_amity_settings.cursor().shape() == Qt.PointingHandCursor
    window.close()


def test_wizard_flow_sets_and_clears_lock(qapp, temp_environment):
    window, _, aids = _make_window(temp_environment)
    sb = window.chatroom_sidebar
    window.btn_open_amity_settings.click()
    window.agent_views[aids[0]].settings_manager.set("core.first-run", True)
    window.current_agent_id = aids[0]
    window.check_first_launch()
    assert window.settings_panel.wizard_mode is True
    assert sb._settings_locked is True
    assert not sb.is_settings_panel_open()
    assert window.stacked_layout.currentIndex() == 1
    window.settings_panel.set_wizard_mode(False)
    window.on_wizard_finished()
    assert sb._settings_locked is False
    assert window.stacked_layout.currentIndex() == 0
    window.close()


def test_settings_exit_closes_window(qapp, temp_environment):
    window, _, _ = _make_window(temp_environment)
    with patch.object(MainWindow, "close") as mock_close:
        window.chatroom_sidebar.settings_exit_requested.emit()
        mock_close.assert_called()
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


def test_background_speaking_agent_and_shortcut_collapse_and_settings_panel(qapp, temp_environment):
    agent_manager = AgentManager()
    aid1 = agent_manager.create_new_agent()
    aid2 = agent_manager.create_new_agent()

    with patch("gui.main_window.SpellCheckHighlighter"), patch("gui.settings_panel.SettingsPanelWidget", _LightweightSettingsPanel):
        window = MainWindow(agent_manager)

    window.settings_panel.set_wizard_mode(False)
    window.on_wizard_finished()
    window.switch_to_agent(aid1)

    # Open Amity Settings panel opens cleanly when expanded
    window.btn_open_amity_settings.click()
    qapp.processEvents()
    assert window.chatroom_sidebar.is_settings_panel_open()
    window.btn_open_amity_settings.click()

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



def test_settings_save_close_and_panel_teardown_emit_no_orphan_toplevel_shows(qapp, temp_environment):
    """Regression guard against GNOME Mutter 15s Wayland busy cursor caused by
    detaching visible child widgets via setParent(None) before deleteLater()."""
    from PySide6.QtCore import QEvent, QObject
    from gui.engram_manager_panel import EngramManagerPanel

    agent_manager = AgentManager()
    aid1 = agent_manager.create_new_agent()
    aid2 = agent_manager.create_new_agent()
    caught = []

    class _OrphanTopLevelCatcher(QObject):
        def eventFilter(self, obj, ev):
            if ev.type() == QEvent.Show and isinstance(obj, QWidget):
                if obj.isWindow() and not isinstance(obj, MainWindow):
                    caught.append((type(obj).__name__, obj.objectName()))
            return False

    catcher = _OrphanTopLevelCatcher()
    qapp.installEventFilter(catcher)
    with patch("gui.main_window.SpellCheckHighlighter"), patch("gui.settings_panel.SettingsPanelWidget", _LightweightSettingsPanel):
        window = MainWindow(agent_manager)
    engram_panel = EngramManagerPanel(agent_manager, parent=window)
    try:
        window.show()
        qapp.processEvents()

        # Open Settings sidebar, visit a section, save, and close via both paths
        window.open_open_amity_settings()
        window.show_settings_section(1, agent_id=aid1)
        qapp.processEvents()
        window.settings_panel.save_settings()
        window.hide_settings()
        qapp.processEvents()

        window.open_open_amity_settings()
        window.show_settings_section(5, agent_id=aid2)
        qapp.processEvents()
        window.close_open_amity_settings()
        qapp.processEvents()

        # Rebuild Engram Manager cards across agents
        engram_panel.set_agent_id(aid1)
        engram_panel.show()
        qapp.processEvents()
        engram_panel.set_agent_id(aid2)
        qapp.processEvents()
        engram_panel.hide()
        qapp.processEvents()

        # Rebuild Chatroom Editor roster twice
        window.open_new_chatroom()
        qapp.processEvents()
        window.open_new_chatroom()
        qapp.processEvents()
        window.hide_chatroom_editor()
        qapp.processEvents()

        assert caught == [], f"Orphan top-level Show events triggered Wayland busy cursor: {caught}"
    finally:
        qapp.removeEventFilter(catcher)
        window.close()
        qapp.processEvents()


def test_first_agent_wizard_hides_cancel_button_real_panel(qapp, temp_environment):
    """Very first agent onboarding wizard must NOT show the Cancel button."""
    agent_manager = AgentManager()
    with patch("gui.main_window.SpellCheckHighlighter"):
        window = MainWindow(agent_manager)
    try:
        window.show()
        qapp.processEvents()
        assert len(window.agent_views) == 1
        assert window.settings_panel.wizard_mode is True
        assert window.settings_panel.wizard_cancel_allowed is False
        assert window.stacked_layout.currentIndex() == 1
        for step in range(7):
            window.settings_panel.set_section(step)
            assert not any(btn.isVisible() for btn in window.settings_panel.cancel_buttons)
        # Programmatic cancel must also be ignored for the sole agent
        window.on_wizard_cancelled()
        assert len(window.agent_views) == 1
        assert len(agent_manager.get_all_agents()) == 1
    finally:
        window.close()
        qapp.processEvents()


def test_new_agent_wizard_cancel_removes_only_new_agent_and_preserves_existing(qapp, temp_environment):
    """Cancelling new agent creation deletes only the new agent's files & UI, preserving all existing agents."""
    import os
    from pathlib import Path

    agent_manager = AgentManager()
    aid1 = agent_manager.create_new_agent()
    aid2 = agent_manager.create_new_agent()
    for aid, name in ((aid1, "Alpha"), (aid2, "Beta")):
        sm = SettingsManager(agent_id=aid)
        sm.set("core.agent.name", name)
        sm.set("core.first-run", False)
        sm.save()

    sentinel1 = Path(agent_manager.agents_dir) / aid1 / "sentinel_alpha.txt"
    sentinel2 = Path(agent_manager.agents_dir) / aid2 / "sentinel_beta.txt"
    sentinel1.write_text("keep-alpha")
    sentinel2.write_text("keep-beta")

    with patch("gui.main_window.SpellCheckHighlighter"):
        window = MainWindow(agent_manager)
    try:
        window.show()
        window.switch_to_agent(aid2)
        qapp.processEvents()

        # 1. Editing an existing agent's settings panel must NOT show Cancel
        window.show_settings_section(2, agent_id=aid2)
        qapp.processEvents()
        assert window.settings_panel.wizard_mode is False
        assert not any(btn.isVisible() for btn in window.settings_panel.cancel_buttons)
        window.hide_settings()

        # 2. Start New Agent creation wizard -> Cancel button IS visible across steps 0..6
        window.add_new_agent()
        qapp.processEvents()
        new_ids = [aid for aid in window.agent_views if aid not in (aid1, aid2)]
        assert len(new_ids) == 1
        new_id = new_ids[0]
        new_dir = Path(agent_manager.agents_dir) / new_id
        assert new_dir.is_dir()
        assert (new_dir / "settings.json").exists()

        assert window.settings_panel.wizard_mode is True
        assert window.settings_panel.wizard_cancel_allowed is True
        assert window.stacked_layout.currentIndex() == 1
        assert window.settings_panel.cancel_buttons[0].isVisible() is True
        assert window.settings_panel.back_buttons[0].isVisible() is False

        # Step forward to step 2 -> both Cancel and Back are visible
        window.settings_panel.on_save_clicked()
        window.settings_panel.on_save_clicked()
        qapp.processEvents()
        assert window.settings_panel.current_section_index == 2
        assert window.settings_panel.cancel_buttons[2].isVisible() is True
        assert window.settings_panel.back_buttons[2].isVisible() is True

        # Clicking another existing agent mid-wizard must NOT redirect wizard cancellation to it
        window.switch_to_agent(aid1)
        qapp.processEvents()
        assert window.settings_panel.settings.agent_id == new_id

        # 3. Click Cancel -> removes ONLY new_id & its directory, keeps aid1 & aid2 completely intact
        window.settings_panel.cancel_buttons[2].click()
        qapp.processEvents()

        assert window.settings_panel.wizard_mode is False
        assert window.settings_panel.wizard_cancel_allowed is False
        assert window.stacked_layout.currentIndex() == 0
        assert window.chatroom_sidebar._settings_locked is False
        assert new_id not in window.agent_views
        assert new_id not in agent_manager.get_all_agents()
        assert not new_dir.exists()

        # Existing agents and their files must remain completely untouched
        assert set(window.agent_views.keys()) == {aid1, aid2}
        assert set(agent_manager.get_all_agents()) == {aid1, aid2}
        assert sentinel1.read_text() == "keep-alpha"
        assert sentinel2.read_text() == "keep-beta"
        assert window.current_agent_id == aid2

        # Defensive check: invalid agent IDs never touch agents_dir
        agent_manager.delete_agent("")
        agent_manager.delete_agent("..")
        assert set(agent_manager.get_all_agents()) == {aid1, aid2}
        assert sentinel1.exists() and sentinel2.exists()
    finally:
        window.close()
        qapp.processEvents()


def test_new_agent_wizard_cancel_from_chatroom_restores_chatroom(qapp, temp_environment):
    """Cancelling new agent wizard started while viewing a chatroom returns to that chatroom cleanly."""
    from pathlib import Path
    from core.chatroom_manager import ChatroomManager

    agent_manager = AgentManager()
    aid1 = agent_manager.create_new_agent()
    sm1 = SettingsManager(agent_id=aid1)
    sm1.set("core.agent.name", "Amity")
    sm1.set("core.first-run", False)
    sm1.save()
    uid1 = agent_manager.get_agent_uid(aid1)

    cm = ChatroomManager()
    rid = cm.create_chatroom("Salon", members=[{"agent_uid": uid1, "watch": False}])

    with patch("gui.main_window.SpellCheckHighlighter"), patch(
        "gui.settings_panel.SettingsPanelWidget", _LightweightSettingsPanel
    ):
        window = MainWindow(agent_manager)
    try:
        window.switch_to_chatroom(rid)
        qapp.processEvents()
        assert window.current_context == ("room", rid)

        window.add_new_agent()
        qapp.processEvents()
        new_ids = [aid for aid in window.agent_views if aid != aid1]
        assert len(new_ids) == 1
        new_id = new_ids[0]
        new_dir = Path(agent_manager.agents_dir) / new_id
        assert new_dir.is_dir()
        assert window.settings_panel.wizard_cancel_allowed is True

        window.settings_panel.wizard_cancelled.emit()
        qapp.processEvents()

        assert not new_dir.exists()
        assert list(window.agent_views.keys()) == [aid1]
        assert window.current_context == ("room", rid)
        assert window.stacked_layout.currentIndex() == 0
        assert window.settings_panel.settings.agent_id == aid1
    finally:
        window.close()
        qapp.processEvents()
