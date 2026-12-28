import json
import os
import sys
from unittest.mock import patch

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QStyle, QStyleOptionComboBox

from config import paths
from conftest import reset_settings_panel
from core.settings_manager import SettingsManager
from gui.settings_panel import SettingsPanelWidget


def test_openrouter_settings_panel_load_and_save(settings_panel, monkeypatch, tmp_path):
    agent_dir = tmp_path / "agents" / "test_openrouter_gui_agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(agent_dir))

    sm = SettingsManager(agent_id="test_openrouter_gui_agent")
    sm.set("core.api-provider", "openrouter")
    sm.set("core.openrouter.model", "MiMo-V2.6-Pro")
    sm.set("core.openrouter.light-model", "gpt-6-luna")
    sm.set_env("OPENROUTER_API_KEY", "sk-or-ui-test-key")

    panel = settings_panel
    panel.load_settings(settings_manager=sm)

    assert panel.ui_use_openrouter_api.isChecked()
    assert panel.ui_openrouter_api_key.text() == "sk-or-ui-test-key"
    assert panel.ui_openrouter_model.currentText().lower() in ("mimo-v2.6-pro",)
    assert panel.ui_openrouter_light_model.currentText().lower() in ("gpt-6-luna",)
    assert panel._get_openrouter_current_value("model") == "xiaomi/mimo-v2.6-pro"
    assert panel._get_openrouter_current_value("light_model") == "openai/gpt-6-luna"

    # Modify and save
    panel.ui_openrouter_api_key.setText("sk-or-updated-key")
    panel.save_settings()

    assert sm.get("core.api-provider") == "openrouter"
    assert sm.get_env("OPENROUTER_API_KEY") == "sk-or-updated-key"


def test_settings_panel_fetch_openrouter_models_success(qapp, settings_panel, monkeypatch, tmp_path):
    test_default_file = tmp_path / "openrouter_models_default.json"
    test_cache_file = tmp_path / "openrouter_models_cache.json"
    monkeypatch.setattr("config.paths.get_default_openrouter_models_file", lambda: str(test_default_file))
    monkeypatch.setattr("config.paths.get_openrouter_models_cache_file", lambda: str(test_cache_file))
    if "paths" in sys.modules:
        monkeypatch.setattr("paths.get_default_openrouter_models_file", lambda: str(test_default_file))
        monkeypatch.setattr("paths.get_openrouter_models_cache_file", lambda: str(test_cache_file))

    panel = settings_panel
    fake_models = [
        "anthropic/claude-3.7-sonnet",
        "openai/gpt-4o",
        "xiaomi/mimo-v2.6-pro",
    ]

    with patch("core.openrouter_worker.OpenRouterWorker.fetch_available_models", return_value=fake_models):
        t = panel._fetch_openrouter_models()
        assert panel.ui_openrouter_fetch_btn.isEnabled() is False
        assert panel.ui_openrouter_fetch_btn.text() == "⏳"
        assert "Fetching models..." in panel.ui_openrouter_fetch_status.text()

        if t:
            t.join(timeout=2.0)
        qapp.processEvents()

        assert panel.ui_openrouter_fetch_btn.isEnabled() is True
        assert panel.ui_openrouter_fetch_btn.text() == "🔄"
        assert "✓ Fetched 3 models" in panel.ui_openrouter_fetch_status.text()
        assert panel.ui_openrouter_provider.findText("xiaomi") >= 0
        assert panel.ui_openrouter_provider.findText("anthropic") >= 0
        assert panel.ui_openrouter_provider.findText("openai") >= 0
        assert panel.ui_openrouter_model.findText("mimo-v2.6-pro") >= 0 or panel.ui_openrouter_model.findText("MiMo-V2.6-Pro") >= 0
        assert panel.ui_openrouter_model.findText("Custom...") >= 0

        # Verify permanent caching on successful discovery
        assert test_cache_file.exists()
        assert test_default_file.exists()
        with open(test_cache_file, "r") as f:
            assert json.load(f) == fake_models
        with open(test_default_file, "r") as f:
            assert json.load(f) == fake_models


def test_settings_panel_fetch_openrouter_models_error(qapp, settings_panel, monkeypatch, tmp_path):
    test_default_file = tmp_path / "openrouter_models_default_err.json"
    test_cache_file = tmp_path / "openrouter_models_cache_err.json"
    monkeypatch.setattr("config.paths.get_default_openrouter_models_file", lambda: str(test_default_file))
    monkeypatch.setattr("config.paths.get_openrouter_models_cache_file", lambda: str(test_cache_file))
    if "paths" in sys.modules:
        monkeypatch.setattr("paths.get_default_openrouter_models_file", lambda: str(test_default_file))
        monkeypatch.setattr("paths.get_openrouter_models_cache_file", lambda: str(test_cache_file))

    panel = settings_panel

    with patch("core.openrouter_worker.OpenRouterWorker.fetch_available_models", side_effect=RuntimeError("Connection timed out")):
        t = panel._fetch_openrouter_models()
        assert panel.ui_openrouter_fetch_btn.isEnabled() is False

        if t:
            t.join(timeout=2.0)
        qapp.processEvents()

        assert panel.ui_openrouter_fetch_btn.isEnabled() is True
        assert panel.ui_openrouter_fetch_btn.text() == "🔄"
        assert "❌ Error: Connection timed out" in panel.ui_openrouter_fetch_status.text()

        # Verify files were NOT written on error
        assert not test_cache_file.exists()
        assert not test_default_file.exists()


def test_openrouter_provider_and_model_dropdown_filter(settings_panel, monkeypatch, tmp_path):
    agent_dir = tmp_path / "agents" / "test_filter_agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(agent_dir))

    panel = settings_panel
    sm = SettingsManager(agent_id="test_filter_agent")
    panel.settings = sm

    cached_models = SettingsPanelWidget._load_cached_openrouter_models()
    expected_google = [m.split("/", 1)[1] for m in cached_models if m.startswith("google/")]
    expected_anthropic = [m.split("/", 1)[1] for m in cached_models if m.startswith("anthropic/")]
    assert len(expected_google) >= 2
    assert len(expected_anthropic) >= 1
    target_google = "gemini-4-neon" if "gemini-4-neon" in expected_google else expected_google[0]

    # 1. Filter primary model by switching provider to google
    panel.ui_openrouter_provider.setCurrentText("google")
    google_models = [panel.ui_openrouter_model.itemText(i) for i in range(panel.ui_openrouter_model.count())]
    assert target_google in google_models
    assert expected_google[0] in google_models
    assert "claude-3.7-sonnet" not in google_models
    assert "Custom..." in google_models

    # Select target Google model
    panel.ui_openrouter_model.setCurrentText(target_google)
    assert panel.ui_openrouter_custom_model.isHidden()

    # 2. Filter light model by switching provider to anthropic
    panel.ui_openrouter_light_provider.setCurrentText("anthropic")
    anthropic_lights = [panel.ui_openrouter_light_model.itemText(i) for i in range(panel.ui_openrouter_light_model.count())]
    target_light = "claude-haiku-4.5" if "claude-haiku-4.5" in anthropic_lights else expected_anthropic[0]
    assert target_light in anthropic_lights
    assert "gpt-4o-mini" not in anthropic_lights
    assert "Custom..." in anthropic_lights

    # Select anthropic light model
    panel.ui_openrouter_light_model.setCurrentText(target_light)
    assert panel.ui_openrouter_custom_light_model.isHidden()

    # Save settings and verify full slugs are persisted
    panel._save_openrouter_model_controls()
    assert sm.get("core.openrouter.model") == f"google/{target_google}"
    assert sm.get("core.openrouter.light-model") == f"anthropic/{target_light}"

    # Reload into a freshly-reset panel and verify both dropdowns restore correctly
    reset_settings_panel(panel)
    panel.settings = sm
    panel._load_openrouter_model_controls()

    assert panel.ui_openrouter_provider.currentText() == "google"
    assert panel.ui_openrouter_model.currentText() == target_google
    assert panel.ui_openrouter_light_provider.currentText() == "anthropic"
    assert panel.ui_openrouter_light_model.currentText() == target_light


def test_openrouter_dropdown_max_visible_items_and_scrollbars(settings_panel):
    panel = settings_panel
    combos = [
        panel.ui_openrouter_provider,
        panel.ui_openrouter_model,
        panel.ui_openrouter_thinking_level,
        panel.ui_openrouter_light_provider,
        panel.ui_openrouter_light_model,
    ]

    for cb in combos:
        assert cb.maxVisibleItems() == 25
        assert cb.view().maximumHeight() <= 650
        v_sb = cb.view().verticalScrollBar()
        assert v_sb is not None
        # Verify scrollbar width matches modern 8px minimal scrollbar
        assert v_sb.sizeHint().width() == 8


def test_prepopulated_openrouter_models_cache():
    # Verify default models file exists and is populated
    default_file = paths.get_default_openrouter_models_file()
    assert os.path.exists(default_file)

    cached_models = SettingsPanelWidget._load_cached_openrouter_models()
    assert isinstance(cached_models, list)
    assert len(cached_models) >= 400
    assert "xiaomi/mimo-v2.6-pro" in cached_models
    assert "openai/gpt-6-luna" in cached_models


def test_openrouter_dropdown_no_scroller_buttons_and_scrollbar_policy(settings_panel):
    panel = settings_panel
    cb = panel.ui_openrouter_model

    # 1. Verify application proxy style forces SH_ComboBox_Popup to 0
    opt = QStyleOptionComboBox()
    cb.initStyleOption(opt)
    assert cb.style().styleHint(QStyle.SH_ComboBox_Popup, opt, cb) == 0

    # 2. Verify scrollbar policy is ScrollBarAsNeeded (not ScrollBarAlwaysOff)
    assert cb.view().verticalScrollBarPolicy() == Qt.ScrollBarAsNeeded

    # 3. Verify no QComboBoxPrivateScroller widgets exist in the container
    container = cb.view().parent()
    if container:
        scroller_widgets = [
            c for c in container.children()
            if c.isWidgetType() and c is not cb.view() and c.metaObject().className() == "QComboBoxPrivateScroller"
        ]
        assert len(scroller_widgets) == 0
