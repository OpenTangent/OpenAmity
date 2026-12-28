"""GUI tests for DesktopControlPill, DesktopStatusBridge, MainWindow Escape hook, and Desktop settings."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QWidget

from core.agent_manager import AgentManager
from core.chat_history_manager import ChatHistoryManager
from core.events import Signal as CoreSignal
from core.settings_manager import SettingsManager
from gui.desktop_control_pill import DesktopControlPill, DesktopStatusBridge
from gui.main_window import MainWindow

pytestmark = pytest.mark.gui


class _FakeDesktopManager:
    """Minimal DesktopManager double supporting state listeners and user interrupts."""

    def __init__(self, agent_id: str = "agent_1", agent_name: str = "Amity") -> None:
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.is_active = False
        self.target: str | None = None
        self.override_shortcut = "CTRL+SHIFT+Escape"
        self.interrupted_by_user = False
        self.listeners: list = []
        self.interrupt_calls: list[str] = []

    def get_status(self) -> dict:
        return {
            "active": self.is_active,
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "target": self.target,
            "trigger_description": self.override_shortcut,
            "interrupted": self.interrupted_by_user,
        }

    def add_state_listener(self, listener) -> None:
        if listener not in self.listeners:
            self.listeners.append(listener)

    def remove_state_listener(self, listener) -> None:
        self.listeners = [fn for fn in self.listeners if fn is not listener]

    def emit_state(self, *, active: bool, target: str | None = "monitor") -> None:
        self.is_active = active
        self.target = target if active else None
        status = self.get_status()
        for fn in list(self.listeners):
            fn(dict(status))

    def interrupt_by_user(self, trigger: str = "global_shortcut") -> dict:
        self.interrupt_calls.append(trigger)
        self.interrupted_by_user = True
        self.emit_state(active=False, target=None)
        return {"interrupted": True, "trigger": trigger}


def _pump_until(qapp, predicate, timeout: float = 1.5) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    qapp.processEvents()
    return bool(predicate())


def test_desktop_pill_docked_and_thread_safe_show_hide(qapp):
    manager = _FakeDesktopManager(agent_name="Amity")
    host = QWidget()
    host.show()
    pill = DesktopControlPill(parent=host)
    try:
        assert pill.is_docked is True
        assert not pill.isVisible()

        pill.attach_manager(manager)

        # Emit active=True from a background thread to verify Qt signal marshaling
        t_show = threading.Thread(
            target=lambda: manager.emit_state(active=True, target="monitor"),
            daemon=True,
        )
        t_show.start()
        t_show.join(timeout=1.0)

        assert _pump_until(qapp, pill.isVisible)
        assert "Amity" in pill.info_label.text()
        assert "monitor" in pill.info_label.text()
        assert pill.shortcut_label.text() == "Ctrl+Shift+Esc"
        from gui.desktop_control_pill import _format_shortcut_hint
        assert _format_shortcut_hint("Press <Shift><Control>Escape") == "Ctrl+Shift+Esc"
        assert not pill.shortcut_label.isHidden()
        assert pill.is_desktop_active

        # When global_shortcut_active is explicitly False, shortcut badge hides honestly
        pill.update_status(
            {
                "active": True,
                "agent_name": "Amity",
                "target": "monitor",
                "global_shortcut_active": False,
                "trigger_description": "CTRL+SHIFT+Escape",
            },
            manager,
        )
        assert pill.shortcut_label.isHidden()

        # When allow_interactions is False, banner indicates view-only mode
        pill.update_status(
            {
                "active": True,
                "agent_name": "Amity",
                "target": "monitor",
                "allow_interactions": False,
                "global_shortcut_active": True,
            },
            manager,
        )
        assert "view-only" in pill.info_label.text()

        # Emit active=False from a background thread
        t_hide = threading.Thread(
            target=lambda: manager.emit_state(active=False, target=None),
            daemon=True,
        )
        t_hide.start()
        t_hide.join(timeout=1.0)

        assert _pump_until(qapp, lambda: not pill.isVisible())
        assert not pill.is_desktop_active
    finally:
        pill.detach_all()
        host.close()


def test_desktop_pill_stop_button_and_escape_key(qapp):
    manager = _FakeDesktopManager(agent_name="Nova")
    pill = DesktopControlPill(manager=manager)
    try:
        # Inactive Escape should be a no-op
        esc_inactive = QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
        pill.keyPressEvent(esc_inactive)
        assert manager.interrupt_calls == []
        assert not esc_inactive.isAccepted()

        # Activate via listener
        manager.emit_state(active=True, target="window")
        assert _pump_until(qapp, pill.isVisible)

        # Stop button triggers interrupt_by_user(trigger="gui_stop_button") and hides pill
        pill.stop_button.click()
        assert _pump_until(qapp, lambda: not pill.isVisible())
        assert manager.interrupt_calls == ["gui_stop_button"]

        # Re-activate and test bare Escape while pill is active
        manager.emit_state(active=True, target="virtual")
        assert _pump_until(qapp, pill.isVisible)
        esc_active = QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
        pill.keyPressEvent(esc_active)
        assert esc_active.isAccepted()
        assert _pump_until(qapp, lambda: not pill.isVisible())
        assert manager.interrupt_calls == ["gui_stop_button", "gui_stop_button"]
    finally:
        pill.detach_all()
        pill.close()


class _StubOrchestrator:
    def __init__(self, agent_id: str, desktop_manager: _FakeDesktopManager) -> None:
        self.agent_id = agent_id
        self.settings_manager = SettingsManager(agent_id=agent_id)
        self.chat_history_manager = ChatHistoryManager(agent_id=agent_id)
        self.is_paused = False
        self.is_busy = False
        self.is_thinking = False
        self.pulse_engine = None
        self.cerebrum = SimpleNamespace(
            tools={"Desktop": SimpleNamespace(manager=desktop_manager)}
        )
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

    def compute_sleep_pressure(self):
        return {"is_drowsy": False, "tooltip": "Fatigue: 0%", "sleep_pressure": 0.0}

    def reload_settings(self, *args, **kwargs):
        pass

    def shutdown(self, force_sleep=False):
        self.on_shutdown_complete.emit()


class _StubSettingsPanel(QWidget):
    from PySide6.QtCore import Signal as QtSignal

    close_requested = QtSignal()
    wizard_finished = QtSignal()
    settings_saved = QtSignal()
    agent_restored = QtSignal(str, bool)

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

    def load_system_config(self):
        pass

    def set_section(self, idx: int):
        self.current_section_index = idx

    def save_settings(self):
        pass


class _StubEngramPanel(QWidget):
    from PySide6.QtCore import Signal as QtSignal

    close_requested = QtSignal()
    engrams_changed = QtSignal(str)

    def __init__(self, agent_manager, parent=None):
        super().__init__(parent)
        self.agent_manager = agent_manager

    def set_agent_id(self, agent_id: str):
        pass


def test_main_window_desktop_pill_lifecycle_and_escape_hook(qapp, monkeypatch):
    from core.chatroom_manager import ChatroomManager

    ChatroomManager._instance = None
    temp_dir = tempfile.mkdtemp(prefix="openamity_desktop_mw_")
    try:
        monkeypatch.setattr("config.paths.get_app_data_dir", lambda: temp_dir)
        monkeypatch.setattr(
            "config.paths.get_base_dir_for",
            lambda aid: os.path.join(temp_dir, "agents", aid or "default"),
        )
        monkeypatch.setattr(
            "config.paths.get_mempalace_dir",
            lambda aid: os.path.join(temp_dir, "agents", aid or "default", "mempalace"),
        )
        monkeypatch.setattr(
            "config.paths.get_chatroom_dir",
            lambda: os.path.join(temp_dir, "chatroom"),
        )
        monkeypatch.setattr(AgentManager, "start_hook_server", lambda self: None)
        monkeypatch.setattr("gui.main_window.EngramManagerPanel", _StubEngramPanel)

        fake_mgr = _FakeDesktopManager(agent_id="default", agent_name="Amity")

        def _fast_get_orch(self, aid):
            if aid not in self.orchestrators:
                self.orchestrators[aid] = _StubOrchestrator(aid, fake_mgr)
            return self.orchestrators[aid]

        monkeypatch.setattr(AgentManager, "get_orchestrator", _fast_get_orch)
        monkeypatch.setattr(AgentManager, "start_agent", _fast_get_orch)

        agent_manager = AgentManager()
        with (
            patch("gui.main_window.SpellCheckHighlighter"),
            patch("gui.settings_panel.SettingsPanelWidget", _StubSettingsPanel),
        ):
            window = MainWindow(agent_manager)

        try:
            # Docked at top of MainWindow central widget (visible across all views/chatrooms)
            assert window.desktop_control_pill.parentWidget() is window.central_widget
            assert window.desktop_control_pill.is_docked is True
            assert window.root_vlayout.itemAt(0).widget() is window.desktop_control_pill
            window.show()
            qapp.processEvents()

            # Listener attached to DesktopManager
            assert len(fake_mgr.listeners) == 1
            assert not window.desktop_control_pill.isVisible()

            # Bare Escape when idle must NOT trigger desktop interrupt
            esc_idle = QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
            window.keyPressEvent(esc_idle)
            assert fake_mgr.interrupt_calls == []
            assert not esc_idle.isAccepted()

            # Activate desktop session -> docked bar shows; Escape in MainWindow interrupts it
            fake_mgr.emit_state(active=True, target="monitor")
            assert _pump_until(qapp, window.desktop_control_pill.isVisible)

            esc_active = QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
            window.keyPressEvent(esc_active)
            assert esc_active.isAccepted()
            assert fake_mgr.interrupt_calls == ["gui_stop_button"]
            assert _pump_until(qapp, lambda: not window.desktop_control_pill.isVisible())
        finally:
            window.close()
            qapp.processEvents()
            assert fake_mgr.listeners == []
    finally:
        ChatroomManager._instance = None
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_settings_panel_desktop_keys_and_reset_token(settings_panel, monkeypatch):
    temp_dir = tempfile.mkdtemp(prefix="openamity_desktop_settings_")
    try:
        agent_dir = os.path.join(temp_dir, "agents", "test_agent")
        os.makedirs(agent_dir, exist_ok=True)
        config_file = os.path.join(temp_dir, "config.json")
        monkeypatch.setattr("config.paths.get_app_data_dir", lambda: temp_dir)
        monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: agent_dir)
        monkeypatch.setattr("config.paths.get_config_file", lambda: config_file)

        sm = SettingsManager(agent_id="test_agent")
        settings_panel.load_settings(sm)

        # Verify defaults
        assert settings_panel.ui_use_desktop.isChecked() is True
        assert settings_panel.ui_desktop_persist_session.isChecked() is True
        assert settings_panel.ui_desktop_override_shortcut.text() == "CTRL+SHIFT+Escape"
        assert settings_panel.ui_desktop_screenshot_max_dim.value() == 854
        assert settings_panel.ui_desktop_idle_timeout.value() == 10

        # Modify and save
        settings_panel.ui_use_desktop.setChecked(False)
        settings_panel.ui_desktop_persist_session.setChecked(False)
        settings_panel.ui_desktop_override_shortcut.setText("CTRL+ALT+Backspace")
        settings_panel.ui_desktop_screenshot_max_dim.setValue(1600)
        settings_panel.ui_desktop_idle_timeout.setValue(25)
        settings_panel.save_settings()

        sm_reloaded = SettingsManager(agent_id="test_agent")
        assert sm_reloaded.get("core.desktop.allow_interactions") is False
        assert sm_reloaded.get("core.desktop.persist_session") is False
        assert sm_reloaded.get("core.desktop.override_shortcut") == "CTRL+ALT+Backspace"
        assert sm_reloaded.get("core.desktop.screenshot_max_dimension") == 1600
        assert sm_reloaded.get("core.desktop.idle_timeout_minutes") == 25

        # Reset Saved Screen Permission clears core.desktop.restore_token (with desktop tool enabled)
        sm_reloaded.set("core.desktop.allow_interactions", True)
        sm_reloaded.set("core.desktop.restore_token", "tok_secret_abc")
        sm_reloaded.save()
        settings_panel.load_settings(sm_reloaded)
        assert "active" in settings_panel.ui_desktop_token_status.text().lower()

        settings_panel.ui_desktop_reset_token_btn.click()
        sm_after_reset = SettingsManager(agent_id="test_agent")
        assert sm_after_reset.get("core.desktop.restore_token") == ""
        assert "cleared" in settings_panel.ui_desktop_token_status.text().lower()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_settings_panel_desktop_checkbox_disabled_when_engram_deactivated(settings_panel, monkeypatch):
    import json

    temp_dir = tempfile.mkdtemp(prefix="openamity_desktop_engram_gate_")
    try:
        agent_dir = os.path.join(temp_dir, "agents", "test_agent")
        engrams_dir = os.path.join(agent_dir, "engrams")
        os.makedirs(engrams_dir, exist_ok=True)
        config_file = os.path.join(temp_dir, "config.json")
        monkeypatch.setattr("config.paths.get_app_data_dir", lambda: temp_dir)
        monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: agent_dir)
        monkeypatch.setattr("config.paths.get_config_file", lambda: config_file)

        sm = SettingsManager(agent_id="test_agent")
        settings_panel.load_settings(sm)
        assert settings_panel.ui_use_desktop.text() == "Allow desktop interactions"
        assert settings_panel.ui_use_desktop.isEnabled() is True
        assert settings_panel.ui_desktop_engram_notice.isHidden() is True

        # Deactivate the 'desktop' Engram for this agent
        with open(os.path.join(engrams_dir, "engram_state.json"), "w", encoding="utf-8") as fh:
            json.dump({"state_version": 1, "agent_id": "test_agent", "disabled_engrams": ["desktop"]}, fh)

        settings_panel.load_settings(sm)
        assert settings_panel.ui_use_desktop.isEnabled() is False
        assert settings_panel.ui_desktop_persist_session.isEnabled() is False
        assert settings_panel.ui_desktop_override_shortcut.isEnabled() is False
        assert settings_panel.ui_desktop_engram_notice.isHidden() is False
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
