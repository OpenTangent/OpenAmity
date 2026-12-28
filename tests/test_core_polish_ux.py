import json
import sys
from unittest.mock import MagicMock, patch

import pytest

from core.cognitive_tiers import (
    COGNITIVE_TIERS,
    resolve_active_tier,
    resolve_provider_tier_config,
)
from core.events import Signal as CoreSignal
from core.settings_manager import SettingsManager
from engrams.media.gemini_media.engram.worker import GeminiMediaWorker
from engrams.voice.gemini_tts.engram.worker import (
    GeminiTTSWorker,
    resolve_gemini_voice_models,
)
from engrams.voice.piper_tts.engram.worker import PiperTTSWorker


def test_cognitive_tiers_resolution_and_legacy_compatibility(tmp_path, monkeypatch):
    agent_dir = tmp_path / "tier_agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(agent_dir))

    sm = SettingsManager(agent_id="tier_agent")
    sm.set("core.gemini.powerful-model", "gemini-3.1-pro-preview")
    sm.set("core.gemini.powerful-thinking-level", "max")
    sm.set("core.gemini.model", "gemini-3.8-flash")
    sm.set("core.gemini.thinking-level", "medium")
    sm.set("core.gemini.light-model", "gemini-3.5-flash-lite")
    sm.set("core.gemini.light-thinking-level", "low")

    # Default tier is balanced
    assert resolve_active_tier(sm) == "balanced"
    bal = resolve_provider_tier_config(sm, "gemini")
    assert bal["tier"] == "balanced"
    assert bal["model"] == "gemini-3.8-flash"
    assert bal["thinking_level"] == "medium"

    # Powerful tier
    sm.set("core.cognitive-tier", "powerful")
    pow_cfg = resolve_provider_tier_config(sm, "gemini")
    assert pow_cfg["tier"] == "powerful"
    assert pow_cfg["model"] == "gemini-3.1-pro-preview"
    assert pow_cfg["thinking_level"] == "max"
    assert pow_cfg["light_model"] == "gemini-3.5-flash-lite"

    # Light tier
    sm.set("core.cognitive-tier", "light")
    lig_cfg = resolve_provider_tier_config(sm, "gemini")
    assert lig_cfg["tier"] == "light"
    assert lig_cfg["model"] == "gemini-3.5-flash-lite"
    assert lig_cfg["thinking_level"] == "low"
    assert lig_cfg["is_light_tier"] is True
    assert lig_cfg["is_low_token"] is False

    # Low-token-mode overrides powerful -> light
    sm.set("core.cognitive-tier", "powerful")
    sm.set("core.low-token-mode", True)
    assert resolve_active_tier(sm) == "light"
    ltm_cfg = resolve_provider_tier_config(sm, "gemini")
    assert ltm_cfg["model"] == "gemini-3.5-flash-lite"
    assert ltm_cfg["is_low_token"] is True


def test_openrouter_worker_respects_all_three_tiers(tmp_path, monkeypatch):
    agent_dir = tmp_path / "or_tier_worker"
    agent_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(agent_dir))

    sm = SettingsManager(agent_id="or_tier_worker")
    sm.set("core.api-provider", "openrouter")
    sm.set("core.openrouter.powerful-model", "anthropic/claude-3.7-sonnet")
    sm.set("core.openrouter.powerful-thinking-level", "high")
    sm.set("core.openrouter.model", "xiaomi/mimo-v2.6-pro")
    sm.set("core.openrouter.thinking-level", "medium")
    sm.set("core.openrouter.light-model", "openai/gpt-6-luna")
    sm.set("core.openrouter.light-thinking-level", "low")
    sm.set_env("OPENROUTER_API_KEY", "sk-or-test-key")
    sm.save()

    from core.openrouter_worker import OpenRouterWorker

    worker = OpenRouterWorker(agent_id="or_tier_worker")
    worker.start_session(system_instruction="Hello")
    assert worker.current_model == "xiaomi/mimo-v2.6-pro"
    assert worker.get_substrate_info().thinking_level == "medium"

    sm.set("core.cognitive-tier", "powerful")
    worker.start_session(system_instruction="Hello", clear_history=False)
    assert worker.current_model == "anthropic/claude-3.7-sonnet"
    assert worker.get_substrate_info().thinking_level == "high"

    sm.set("core.cognitive-tier", "light")
    worker.start_session(system_instruction="Hello", clear_history=False)
    assert worker.current_model == "openai/gpt-6-luna"
    assert worker.get_substrate_info().thinking_level == "low"


def test_settings_panel_three_tiers_controls_load_save_and_refresh(qapp, settings_panel, tmp_path, monkeypatch):
    agent_dir = tmp_path / "three_tier_gui"
    agent_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(agent_dir))
    monkeypatch.setattr("config.paths.get_app_data_dir", lambda: str(tmp_path))

    sm = SettingsManager(agent_id="three_tier_gui")
    sm.set("core.gemini.powerful-model", "gemini-3.1-pro-preview")
    sm.set("core.gemini.powerful-thinking-level", "max")
    sm.set("core.gemini.model", "gemini-3.8-flash")
    sm.set("core.gemini.thinking-level", "medium")
    sm.set("core.gemini.light-model", "gemini-3.5-flash-lite")
    sm.set("core.gemini.light-thinking-level", "low")

    sm.set("core.openrouter.powerful-model", "anthropic/claude-3.7-sonnet")
    sm.set("core.openrouter.powerful-thinking-level", "high")
    sm.set("core.openrouter.model", "google/gemini-2.5-flash")
    sm.set("core.openrouter.thinking-level", "medium")
    sm.set("core.openrouter.light-model", "openai/gpt-6-luna")
    sm.set("core.openrouter.light-thinking-level", "low")
    sm.save()

    panel = settings_panel
    panel.load_settings(settings_manager=sm)

    for prov in ("gemini", "claude", "chatgpt", "deepseek", "openrouter"):
        assert getattr(panel, f"ui_{prov}_powerful_model", None) is not None
        assert getattr(panel, f"ui_{prov}_powerful_thinking_level", None) is not None
        assert getattr(panel, f"ui_{prov}_balanced_model", None) is getattr(panel, f"ui_{prov}_model", None)
        assert getattr(panel, f"ui_{prov}_balanced_thinking_level", None) is getattr(panel, f"ui_{prov}_thinking_level", None)
        assert getattr(panel, f"ui_{prov}_light_model", None) is not None
        assert getattr(panel, f"ui_{prov}_light_thinking_level", None) is not None

    assert panel.ui_gemini_powerful_model.currentText() == "gemini-3.1-pro-preview"
    assert panel.ui_gemini_powerful_thinking_level.currentText() == "max"
    assert panel.ui_gemini_model.currentText() == "gemini-3.8-flash"
    assert panel.ui_gemini_thinking_level.currentText() == "medium"
    assert panel.ui_gemini_light_model.currentText() == "gemini-3.5-flash-lite"
    assert panel.ui_gemini_light_thinking_level.currentText() == "low"

    # Verify OpenRouter 3-tier load
    assert panel._get_openrouter_current_value("powerful_model") == "anthropic/claude-3.7-sonnet"
    assert panel.ui_openrouter_powerful_thinking_level.currentText() == "high"
    assert panel._get_openrouter_current_value("model") == "google/gemini-2.5-flash"
    assert panel.ui_openrouter_thinking_level.currentText() == "medium"
    assert panel._get_openrouter_current_value("light_model") == "openai/gpt-6-luna"
    assert panel.ui_openrouter_light_thinking_level.currentText() == "low"

    # Mutate all 3 Gemini tiers & save
    panel.ui_gemini_powerful_model.setCurrentText("gemini-2.5-pro")
    panel.ui_gemini_powerful_thinking_level.setCurrentText("high")
    panel.ui_gemini_model.setCurrentText("gemini-2.5-flash")
    panel.ui_gemini_thinking_level.setCurrentText("low")
    panel.ui_gemini_light_model.setCurrentText("gemini-3.1-flash-lite")
    panel.ui_gemini_light_thinking_level.setCurrentText("medium")
    panel.save_settings()

    assert sm.get("core.gemini.powerful-model") == "gemini-2.5-pro"
    assert sm.get("core.gemini.powerful-thinking-level") == "high"
    assert sm.get("core.gemini.model") == "gemini-2.5-flash"
    assert sm.get("core.gemini.balanced-model") == "gemini-2.5-flash"
    assert sm.get("core.gemini.thinking-level") == "low"
    assert sm.get("core.gemini.light-model") == "gemini-3.1-flash-lite"
    assert sm.get("core.gemini.light-thinking-level") == "medium"

    # Refresh updates all 3 Gemini tier dropdowns cleanly
    panel._on_provider_models_fetched("gemini", ["gemini-4.2-ultra", "gemini-4.2-flash", "gemini-4.2-lite"], None)
    assert panel.ui_gemini_powerful_model.findText("gemini-4.2-ultra") >= 0
    assert panel.ui_gemini_model.findText("gemini-4.2-flash") >= 0
    assert panel.ui_gemini_light_model.findText("gemini-4.2-lite") >= 0


def test_media_and_voice_refresh_buttons_styling_and_fetching(qapp, settings_panel, tmp_path, monkeypatch):
    agent_dir = tmp_path / "mv_refresh_agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(agent_dir))
    monkeypatch.setattr("config.paths.get_app_data_dir", lambda: str(tmp_path))

    sm = SettingsManager(agent_id="mv_refresh_agent")
    panel = settings_panel
    panel.load_settings(settings_manager=sm)

    # All media & voice refresh buttons match cognitive provider iconBtn style
    for attr in (
        "ui_media_openrouter_fetch_btn",
        "ui_media_gemini_fetch_btn",
        "ui_voice_gemini_fetch_btn",
        "ui_voice_piper_fetch_btn",
    ):
        btn = getattr(panel, attr, None)
        assert btn is not None, f"Missing {attr}"
        assert btn.text() == "🔄"
        assert btn.objectName() == "iconBtn"
        assert btn.width() == 32 and btn.height() == 32
        assert "Fetch and refresh" in btn.toolTip()

    # Missing key shows inline warning for Gemini Media & Gemini Voice
    panel.ui_media_gemini_api_key.clear()
    panel.ui_gemini_api_key.clear()
    panel.ui_gemini_tts_api_key.clear()
    panel._fetch_gemini_image_models()
    assert "Please enter an API key first" in panel.ui_media_gemini_fetch_status.text()
    panel._fetch_gemini_voice_models()
    assert "Please enter an API key first" in panel.ui_voice_gemini_fetch_status.text()

    # Mocked Gemini Media fetch updates combo & caches
    panel.ui_media_gemini_api_key.setText("AIza-test-media-key")
    with patch.object(
        GeminiMediaWorker,
        "fetch_available_models",
        return_value=["gemini-4.0-flash-image", "imagen-4.0-generate"],
    ):
        t = panel._fetch_gemini_image_models()
        if t:
            t.join(timeout=2.0)
        qapp.processEvents()
    assert panel.ui_media_gemini_model.findText("gemini-4.0-flash-image") >= 0
    assert panel.ui_media_gemini_model.findText("imagen-4.0-generate") >= 0
    assert "✓ Fetched 2 image models." in panel.ui_media_gemini_fetch_status.text()

    # Mocked Gemini Voice fetch updates combo & saves chosen TTS model
    panel.ui_gemini_tts_api_key.setText("AIza-test-voice-key")
    with patch.object(
        GeminiTTSWorker,
        "fetch_available_models",
        return_value=["gemini-4.0-flash-tts", "gemini-3.8-flash-tts"],
    ):
        t = panel._fetch_gemini_voice_models()
        if t:
            t.join(timeout=2.0)
        qapp.processEvents()
    assert panel.ui_voice_gemini_model.findText("gemini-4.0-flash-tts") >= 0
    assert "✓ Fetched 2 voice models." in panel.ui_voice_gemini_fetch_status.text()

    panel.ui_voice_gemini_model.setCurrentText("gemini-4.0-flash-tts")
    panel.save_settings()
    assert sm.get("core.tts.gemini.tts-model") == "gemini-4.0-flash-tts"
    resolved_tts = resolve_gemini_voice_models(sm)
    assert resolved_tts[0] == "gemini-4.0-flash-tts"
    assert "gemini-3.8-flash-tts" in resolved_tts

    # Mocked Piper Voice fetch updates combo & stays synced with ui_fallback_voice
    with patch.object(
        PiperTTSWorker,
        "fetch_available_models",
        return_value=["en_GB-cori-high", "en_US-amy-medium", "en_ZA-custom-high"],
    ):
        t = panel._fetch_piper_voice_models()
        if t:
            t.join(timeout=2.0)
        qapp.processEvents()
    assert panel.ui_voice_piper_model.findText("en_US-amy-medium") >= 0
    assert "✓ Fetched 3 voice models." in panel.ui_voice_piper_fetch_status.text()
    panel.ui_voice_piper_model.setCurrentText("en_US-amy-medium")
    assert panel.ui_fallback_voice.text() == "en_US-amy-medium"


def test_agent_view_seamless_footer_tier_switcher(qapp, tmp_path, monkeypatch):
    from gui.agent_view import AgentView

    agent_dir = tmp_path / "footer_agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(agent_dir))

    sm = SettingsManager(agent_id="footer_agent")
    sm.set("core.api-provider", "gemini")
    sm.set("core.gemini.powerful-model", "gemini-3.1-pro-preview")
    sm.set("core.gemini.powerful-thinking-level", "high")
    sm.set("core.gemini.model", "gemini-3.8-flash")
    sm.set("core.gemini.thinking-level", "low")
    sm.set("core.gemini.light-model", "gemini-3.5-flash-lite")
    sm.set("core.gemini.light-thinking-level", "low")
    sm.set("core.cognitive-tier", "balanced")
    sm.save()

    orch = MagicMock()
    orch.agent_id = "footer_agent"
    orch.settings_manager = sm
    orch.chat_history_manager = None
    orch.is_paused = False
    orch.on_message_record_appended = CoreSignal()
    orch.on_thought_card_updated = CoreSignal()
    orch.on_busy_state_changed = CoreSignal()
    orch.on_amplitude_emitted = CoreSignal()
    orch.on_waveform_emitted = CoreSignal()
    orch.on_paused_state_changed = CoreSignal()
    orch.on_pause_pending = CoreSignal()
    orch.on_tool_started = CoreSignal()
    orch.on_tool_finished = CoreSignal()
    orch.on_listening_state_changed = CoreSignal()
    orch.on_cognitive_tier_changed = CoreSignal()

    switched_tiers = []
    def fake_set_tier(t):
        switched_tiers.append(t)
        sm.set("core.cognitive-tier", t)
        return t
    orch.set_cognitive_tier.side_effect = fake_set_tier

    view = AgentView(orch)
    try:
        # Seamless cognitive tier bar sits directly above user controls footer_widget
        idx_controls = view.main_layout.indexOf(view.footer_widget)
        idx_tier_bar = view.main_layout.indexOf(view.tier_footer_bar)
        assert idx_controls >= 0
        assert idx_tier_bar == idx_controls - 1

        # Selector offers Powerful, Balanced, Light and starts on Balanced
        items = [(view.tier_selector.itemText(i), view.tier_selector.itemData(i)) for i in range(view.tier_selector.count())]
        assert items == [("Powerful", "powerful"), ("Balanced", "balanced"), ("Light", "light")]
        assert view.tier_selector.currentData() == "balanced"
        assert "gemini-3.8-flash" in view.tier_model_label.text()
        assert "low effort" in view.tier_model_label.text()

        # Switch to Powerful
        pow_idx = view.tier_selector.findData("powerful")
        view.tier_selector.setCurrentIndex(pow_idx)
        assert switched_tiers == ["powerful"]
        assert "gemini-3.1-pro-preview" in view.tier_model_label.text()
        assert "high effort" in view.tier_model_label.text()

        # Switch to Light
        lig_idx = view.tier_selector.findData("light")
        view.tier_selector.setCurrentIndex(lig_idx)
        assert switched_tiers == ["powerful", "light"]
        assert "gemini-3.5-flash-lite" in view.tier_model_label.text()

        # External tier signal updates UI cleanly without re-calling set_cognitive_tier
        sm.set("core.cognitive-tier", "balanced")
        orch.on_cognitive_tier_changed.emit("balanced")
        qapp.processEvents()
        assert view.tier_selector.currentData() == "balanced"
        assert switched_tiers == ["powerful", "light"]
    finally:
        view.cleanup()
        view.deleteLater()


def test_gemini_media_fetch_available_models_includes_nano_banana(monkeypatch):
    from types import SimpleNamespace
    from engrams.media.gemini_media.engram import worker as gm_worker

    fake_models = [
        SimpleNamespace(name="models/gemini-4-neon", display_name="Gemini 4 Neon", description="Text and multimodal reasoning."),
        SimpleNamespace(name="models/gemini-3.1-flash-image", display_name="Nano Banana 2", description="Gemini 3.1 Flash Image."),
        SimpleNamespace(name="models/gemini-nano-banana-2.1", display_name="Nano Banana 2.1", description="Gemini Nano Banana 2.1."),
        SimpleNamespace(name="models/gemini-nano-banana-3", display_name="Nano Banana 3", description="Gemini Nano Banana 3."),
        SimpleNamespace(name="models/imagen-4.0-generate", display_name="Imagen 4", description="Image generation."),
        SimpleNamespace(name="models/lyria-4", display_name="Lyria 4", description="Music generation."),
        SimpleNamespace(name="models/gemini-embedding-2", display_name="Gemini Embedding 2", description="Embeddings."),
    ]

    class _FakeModels:
        def list(self):
            return fake_models

    class _FakeClient:
        def __init__(self, api_key=None):
            self.models = _FakeModels()

    monkeypatch.setattr(gm_worker.genai, "Client", _FakeClient)
    fetched = GeminiMediaWorker.fetch_available_models(api_key="AIza-test")
    assert fetched == [
        "gemini-3.1-flash-image",
        "gemini-nano-banana-2.1",
        "gemini-nano-banana-3",
        "imagen-4.0-generate",
    ]
