import math
import os
import shutil
import tempfile
import time
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtWidgets import QLineEdit

from conftest import reset_settings_panel
from core.events import Signal
from core.settings_manager import SettingsManager
from gui.agent_view import AgentView
from gui.visualizer import SoundWaveVisualizer


@pytest.fixture
def temp_agent_dir(monkeypatch):
    temp_dir = tempfile.mkdtemp()
    from config import paths
    monkeypatch.setattr(paths, "get_base_dir_for", lambda aid=None: temp_dir)
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


def test_agent_voice_gui_components(settings_panel, temp_agent_dir):
    panel = settings_panel
    sm = SettingsManager()
    panel.load_settings(sm)

    assert hasattr(panel, "ui_use_piper_tts")
    assert hasattr(panel, "ui_use_gemini_tts")
    assert hasattr(panel, "tts_button_group")
    assert hasattr(panel, "ui_gemini_tts_api_key")
    assert hasattr(panel, "ui_fallback_voice")
    assert hasattr(panel, "ui_voice")
    assert hasattr(panel, "ui_voice_prompt")

    assert panel.ui_gemini_tts_api_key.echoMode() == QLineEdit.Password

    # Default should be Piper
    assert panel.ui_use_piper_tts.isChecked()
    assert not panel.ui_use_gemini_tts.isChecked()

    # Toggle to Gemini
    panel.ui_use_gemini_tts.setChecked(True)
    assert panel.ui_use_gemini_tts.isChecked()
    assert not panel.ui_use_piper_tts.isChecked()

    # Toggle back to Piper
    panel.ui_use_piper_tts.setChecked(True)
    assert panel.ui_use_piper_tts.isChecked()
    assert not panel.ui_use_gemini_tts.isChecked()


def test_settings_panel_load_and_save_tts(settings_panel, temp_agent_dir):
    panel = settings_panel
    sm = SettingsManager()
    panel.load_settings(sm)

    # Initial state should be Piper
    assert panel.ui_use_piper_tts.isChecked()

    # Switch to Gemini TTS and input a dedicated TTS key
    panel.ui_use_gemini_tts.setChecked(True)
    panel.ui_gemini_tts_api_key.setText("test-gemini-tts-key-12345")
    panel.save_settings()

    # Verify settings persisted
    assert sm.get("core.tts.provider") == "gemini"
    assert sm.get("core.tts.piper.prefer-piper") is False
    assert sm.get_env("GEMINI_TTS_API_KEY") == "test-gemini-tts-key-12345"

    # Reload into a freshly-reset panel and check
    reset_settings_panel(panel)
    panel.load_settings(sm)
    assert panel.ui_use_gemini_tts.isChecked()
    assert panel.ui_gemini_tts_api_key.text() == "test-gemini-tts-key-12345"

    # Switch back to Piper
    panel.ui_use_piper_tts.setChecked(True)
    panel.save_settings()
    assert sm.get("core.tts.provider") == "piper"
    assert sm.get("core.tts.piper.prefer-piper") is True


def test_gemini_key_fallback_prefill(settings_panel, temp_agent_dir):
    sm = SettingsManager()
    # Set only GEMINI_API_KEY (simulating provider setup or existing agent)
    sm.set_env("GEMINI_API_KEY", "general-gemini-key-abc")

    panel = settings_panel
    panel.load_settings(sm)

    # In Agent Voice step, it should fallback/prefill from GEMINI_API_KEY if GEMINI_TTS_API_KEY is empty
    assert panel.ui_gemini_tts_api_key.text() == "general-gemini-key-abc"


def test_settings_panel_voice_character_load_save(settings_panel, temp_agent_dir):
    panel = settings_panel
    sm = SettingsManager()
    panel.load_settings(sm)

    assert hasattr(panel, "ui_tts_gender")
    assert hasattr(panel, "ui_tts_age")
    assert hasattr(panel, "ui_tts_accent")
    assert hasattr(panel, "ui_tts_custom_accent")
    assert hasattr(panel, "ui_tts_style")
    assert hasattr(panel, "ui_tts_custom_style")
    assert hasattr(panel, "ui_tts_allow_agent_override")

    # Set parameters via UI
    g_idx = panel.ui_tts_gender.findText("Female")
    panel.ui_tts_gender.setCurrentIndex(g_idx)

    ac_idx = panel.ui_tts_accent.findText("British (RP / Standard)")
    panel.ui_tts_accent.setCurrentIndex(ac_idx)

    st_idx = panel.ui_tts_style.findText("Warm & Empathetic")
    panel.ui_tts_style.setCurrentIndex(st_idx)

    panel.ui_tts_allow_agent_override.setChecked(True)
    panel.save_settings()

    assert sm.get("core.tts.gemini.gender") == "Female"
    assert sm.get("core.tts.gemini.accent") == "British (RP / Standard)"
    assert sm.get("core.tts.gemini.style") == "Warm & Empathetic"
    assert sm.get("core.tts.gemini.model-name") == "Sulafat"
    assert sm.get("core.tts.gemini.allow-agent-override") is True
    assert sm.get("core.tts.gemini.override-prompt") is False


def test_settings_panel_gemini_38_voice_selector_and_custom_id(settings_panel, temp_agent_dir):
    panel = settings_panel
    sm = SettingsManager()
    panel.load_settings(sm)

    assert hasattr(panel, "ui_tts_base_voice")
    assert hasattr(panel, "ui_tts_play_sample_btn")
    assert hasattr(panel, "ui_tts_custom_voice_id")

    # Check that selector contains "auto", all 30 prebuilts, and "custom_voice_id" (total 32 items)
    assert panel.ui_tts_base_voice.count() == 32
    assert panel.ui_tts_base_voice.itemData(0) == "auto"
    assert panel.ui_tts_base_voice.itemData(panel.ui_tts_base_voice.count() - 1) == "custom_voice_id"

    # Selecting custom_voice_id makes custom ID line edit unhidden
    custom_idx = panel.ui_tts_base_voice.findData("custom_voice_id")
    panel.ui_tts_base_voice.setCurrentIndex(custom_idx)
    assert not panel.ui_tts_custom_voice_id.isHidden()

    panel.ui_tts_custom_voice_id.setText("voice_test_design_xyz")
    panel.save_settings()

    assert sm.get("core.tts.gemini.voice-selection-mode") == "custom_voice_id"
    assert sm.get("core.tts.gemini.custom-voice-id") == "voice_test_design_xyz"
    assert sm.get("core.tts.gemini.model-name") == "voice_test_design_xyz"

    # Reload into freshly-reset panel and check state
    reset_settings_panel(panel)
    panel.load_settings(sm)
    assert panel.ui_tts_base_voice.currentData() == "custom_voice_id"
    assert panel.ui_tts_custom_voice_id.text() == "voice_test_design_xyz"
    assert not panel.ui_tts_custom_voice_id.isHidden()

    # Switch to prebuilt voice
    puck_idx = panel.ui_tts_base_voice.findData("Puck")
    panel.ui_tts_base_voice.setCurrentIndex(puck_idx)
    assert panel.ui_tts_custom_voice_id.isHidden()

    # Prebuilt selection automatically synchronizes character profile fields
    assert panel.ui_tts_gender.currentText() == "Male"
    assert "Young Adult" in panel.ui_tts_age.currentText()
    assert panel.ui_tts_style.currentText() == "Cheerful & Energetic"

    panel.save_settings()

    assert sm.get("core.tts.gemini.voice-selection-mode") == "prebuilt"
    assert sm.get("core.tts.gemini.model-name") == "Puck"
    assert sm.get("core.tts.gemini.gender") == "Male"
    assert sm.get("core.tts.gemini.style") == "Cheerful & Energetic"


def test_settings_panel_prebuilt_voice_sync(settings_panel, temp_agent_dir):
    panel = settings_panel
    sm = SettingsManager()
    panel.load_settings(sm)

    # Select Leda -> female youthful cheerful
    leda_idx = panel.ui_tts_base_voice.findData("Leda")
    panel.ui_tts_base_voice.setCurrentIndex(leda_idx)
    assert panel.ui_tts_gender.currentText() == "Female"
    assert "Youthful" in panel.ui_tts_age.currentText()
    assert panel.ui_tts_style.currentText() == "Cheerful & Energetic"

    # Select Gacrux -> male mature
    gacrux_idx = panel.ui_tts_base_voice.findData("Gacrux")
    panel.ui_tts_base_voice.setCurrentIndex(gacrux_idx)
    assert panel.ui_tts_gender.currentText() == "Male"
    assert "Mature" in panel.ui_tts_age.currentText()

    # Select Algieba -> non-binary / neutral gentle & serene
    algieba_idx = panel.ui_tts_base_voice.findData("Algieba")
    panel.ui_tts_base_voice.setCurrentIndex(algieba_idx)
    assert panel.ui_tts_gender.currentText() == "Non-binary / Neutral"
    assert panel.ui_tts_style.currentText() == "Gentle & Serene"


def test_voice_sample_preview_threading_and_signals(qapp, settings_panel, temp_agent_dir):
    panel = settings_panel
    sm = SettingsManager()
    sm.set_env("GEMINI_API_KEY", "mock-api-key")
    panel.load_settings(sm)

    # Mock synthesize_voice_sample
    fake_wav_data = b"RIFFmockwavheaderanddata"
    ready_called = []
    failed_called = []

    on_ready = lambda p: ready_called.append(p)
    on_failed = lambda: failed_called.append(True)
    panel.sample_synth_ready.connect(on_ready)
    panel.sample_synth_failed.connect(on_failed)

    try:
        with patch("core.audio_output.synthesize_voice_sample", return_value=fake_wav_data), \
             patch.object(panel, "_play_temp_sample_file") as mock_play:

            auto_idx = panel.ui_tts_base_voice.findData("auto")
            panel.ui_tts_base_voice.setCurrentIndex(auto_idx)
            panel._on_play_voice_sample()

            # Wait briefly for thread to emit signal
            for _ in range(50):
                qapp.processEvents()
                if ready_called:
                    break
                time.sleep(0.02)

            assert len(ready_called) == 1
            assert os.path.exists(ready_called[0])
            # Verify cleanup works
            panel._cleanup_temp_samples()
            assert not os.path.exists(ready_called[0])
    finally:
        panel.sample_synth_ready.disconnect(on_ready)
        panel.sample_synth_failed.disconnect(on_failed)


def test_voice_sample_preview_failure_resets_button(qapp, settings_panel, temp_agent_dir):
    panel = settings_panel
    sm = SettingsManager()
    sm.set_env("GEMINI_API_KEY", "mock-api-key")
    panel.load_settings(sm)

    failed_called = []
    on_failed = lambda: failed_called.append(True)
    panel.sample_synth_failed.connect(on_failed)

    try:
        with patch("core.audio_output.synthesize_voice_sample", side_effect=RuntimeError("API quota exceeded")):
            auto_idx = panel.ui_tts_base_voice.findData("auto")
            panel.ui_tts_base_voice.setCurrentIndex(auto_idx)
            panel._on_play_voice_sample()

            for _ in range(50):
                qapp.processEvents()
                if failed_called:
                    break
                time.sleep(0.02)

            assert len(failed_called) == 1
            assert panel.ui_tts_play_sample_btn.text() == "▶ Play Sample"
            assert panel.ui_tts_play_sample_btn.isEnabled()
    finally:
        panel.sample_synth_failed.disconnect(on_failed)


def test_oscilloscope_visualizer_and_agent_view_bottom_placement(qapp, temp_agent_dir):
    orch = MagicMock()
    orch.agent_id = "test_osc_agent"
    orch.is_paused = False
    orch.is_busy = False
    orch.is_thinking = False
    orch.settings_manager = SettingsManager(agent_id="test_osc_agent")
    orch.on_message_appended = Signal()
    orch.on_busy_state_changed = Signal()
    orch.on_amplitude_emitted = Signal()
    orch.on_waveform_emitted = Signal()
    orch.on_paused_state_changed = Signal()
    orch.on_pause_pending = Signal()
    orch.on_tool_started = Signal()
    orch.on_tool_finished = Signal()
    orch.on_listening_state_changed = Signal()

    with patch("gui.main_window.SpellCheckHighlighter"):
        view = AgentView(orch)

    view.resize(700, 500)
    view.show()
    qapp.processEvents()

    # 1. Verify visualizer height is 100px and placed below conversation_log, just above footer_widget
    assert isinstance(view.visualizer, SoundWaveVisualizer)
    assert view.visualizer.height() == 100

    layout_widgets = [
        view.main_layout.itemAt(i).widget()
        for i in range(view.main_layout.count())
        if view.main_layout.itemAt(i).widget() is not None
    ]
    log_idx = layout_widgets.index(view.conversation_log)
    vis_idx = layout_widgets.index(view.visualizer)
    footer_idx = layout_widgets.index(view.footer_widget)
    assert log_idx < vis_idx < footer_idx

    # 2. Populate conversation log so it has vertical scroll range and is scrolled to bottom
    for i in range(30):
        view.append_to_conversation("Agent", f"Line {i}: Speaking test paragraph to fill vertical viewport height.")
    qapp.processEvents()

    scroll_bar = view.conversation_log.verticalScrollBar()
    assert scroll_bar.maximum() > 0
    assert scroll_bar.value() == scroll_bar.maximum()

    # 3. Trigger speaking state: oscilloscope appears and pushes chat log upward while keeping it scrolled to bottom
    view.set_busy_state(True, speaking=True)
    qapp.processEvents()

    assert view.visualizer.isVisible() is True
    assert view.visualizer.is_active is True
    assert scroll_bar.value() == scroll_bar.maximum()

    # 4. Feed waveform frames and trigger animation/paint
    sample_frame = [math.sin(2 * math.pi * i / 24.0) * 0.75 for i in range(96)]
    orch.on_waveform_emitted.emit([sample_frame])
    qapp.processEvents()
    view.visualizer.update_animation()
    view.visualizer.repaint()
    assert any(abs(v) > 0.1 for v in view.visualizer.current_waveform)

    # 5. Stop speaking: visualizer resets and hides
    view.set_busy_state(False, speaking=False)
    qapp.processEvents()
    assert view.visualizer.isVisible() is False
    assert view.visualizer.is_active is False
    view.close()
