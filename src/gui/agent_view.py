import os
from datetime import datetime, timezone
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                               QPushButton, QTextEdit, QTextBrowser, QProgressBar,
                               QComboBox, QLabel)
from PySide6.QtCore import Signal, Qt, QTimer, QUrl
from PySide6.QtGui import QTextCursor, QTextBlockFormat, QDesktopServices, QTextTable

from gui.visualizer import SoundWaveVisualizer
from gui.chat_formatter import (
    setup_chat_browser,
    render_markdown_to_html,
    render_user_message_content,
    render_thought_card_html,
    thought_card_id_at_viewport_pos,
    wrap_in_isolated_container,
    insert_message_into_log,
    SpeechCardBlockData,
)
from gui.speech_card_controls import SpeechCardButtonManager
from core.audio_output import SpeechPlaybackController, build_speech_cache_key
from core.events import Signal as CoreSignal
from core.orchestrator import AmityOrchestrator
from core.config_manager import ConfigManager
from gui.tool_pips import ToolPipManager

try:
    from gui.theme import PRIMARY_ACCENT_COLOR, SECONDARY_ACCENT_COLOR, MODERN_SCROLLBAR_STYLE
except ImportError:
    PRIMARY_ACCENT_COLOR = "#a12924"
    SECONDARY_ACCENT_COLOR = "#f7e3a5"
    MODERN_SCROLLBAR_STYLE = ""


class ThoughtCardBrowser(QTextBrowser):
    """QTextBrowser making entire Thoughts cards clickable while preserving drag-to-select."""

    thought_card_clicked = Signal(str)
    viewport_layout_changed = Signal()
    _SELECTION_JITTER_PX = 4

    def scrollContentsBy(self, dx: int, dy: int):
        super().scrollContentsBy(dx, dy)
        self.viewport_layout_changed.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.viewport_layout_changed.emit()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._press_pos = None
        self._press_card_id = None
        self._dragged = False
        self._saw_dblclick = False
        self._hovering_thought_card = False
        self._thought_toggle_seq = 0
        self.anchorClicked.connect(self._on_internal_anchor_clicked)

    def _on_internal_anchor_clicked(self, url: QUrl):
        if url.toString().startswith("thought:toggle:"):
            self._thought_toggle_seq += 1

    def _drag_distance(self, pos) -> int:
        if self._press_pos is None:
            return 0
        return (pos - self._press_pos).manhattanLength()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            pos = event.position().toPoint()
            self._press_pos = pos
            self._press_card_id = thought_card_id_at_viewport_pos(self, pos)
            self._dragged = False
            self._saw_dblclick = False
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._saw_dblclick = True
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        if (event.buttons() & Qt.LeftButton) and self._press_pos is not None:
            if self._drag_distance(pos) > QApplication.startDragDistance():
                self._dragged = True

        super().mouseMoveEvent(event)

        if event.buttons() & Qt.LeftButton:
            if self._hovering_thought_card:
                self.viewport().setCursor(Qt.IBeamCursor)
            return

        if thought_card_id_at_viewport_pos(self, pos) is not None:
            self.viewport().setCursor(Qt.PointingHandCursor)
            self._hovering_thought_card = True
        elif self._hovering_thought_card:
            self._hovering_thought_card = False
            if not self.anchorAt(pos):
                self.viewport().unsetCursor()

    def leaveEvent(self, event):
        if self._hovering_thought_card:
            self._hovering_thought_card = False
            self.viewport().unsetCursor()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event):
        press_pos = self._press_pos
        press_card_id = self._press_card_id
        dragged = self._dragged
        saw_dblclick = self._saw_dblclick
        if event.button() == Qt.LeftButton:
            self._press_pos = None
            self._press_card_id = None
            self._dragged = False
            self._saw_dblclick = False

        seq_before = self._thought_toggle_seq
        super().mouseReleaseEvent(event)

        if event.button() != Qt.LeftButton:
            return
        if self._thought_toggle_seq != seq_before:
            return
        if saw_dblclick or dragged or press_card_id is None:
            return

        release_pos = event.position().toPoint()
        dist = (release_pos - press_pos).manhattanLength() if press_pos is not None else 0
        if dist > QApplication.startDragDistance():
            return

        cursor = self.textCursor()
        if cursor.hasSelection() and (dist > self._SELECTION_JITTER_PX or len(cursor.selectedText()) > 1):
            return
        if self.anchorAt(release_pos):
            return

        release_card_id = thought_card_id_at_viewport_pos(self, release_pos)
        if release_card_id is not None and release_card_id == press_card_id:
            self.thought_card_clicked.emit(release_card_id)


class AgentView(QWidget):
    ui_message_appended = Signal(str, str)
    ui_message_record_appended = Signal(object)
    ui_thought_card_updated = Signal(object, str, bool)
    ui_busy_state_changed = Signal(bool, bool)
    ui_amplitude_emitted = Signal(float)
    ui_waveform_emitted = Signal(object)
    ui_paused_state_changed = Signal(bool)
    ui_pause_pending_changed = Signal(bool)
    ui_tool_started = Signal(str, str, str, str, str, bool)
    ui_tool_finished = Signal(str)
    ui_listening_state_changed = Signal(bool)
    ui_speech_playback_state_changed = Signal(object)
    ui_cognitive_tier_changed = Signal(str)
    BATCH_SIZE = 50
    MAX_GUI_MESSAGES = 150

    def __init__(self, orchestrator: AmityOrchestrator, parent=None):
        super().__init__(parent)
        self.orchestrator = orchestrator
        self.settings_manager = orchestrator.settings_manager
        self.config_manager = ConfigManager()
        self._cached_user_display_name = None
        self._cached_config_stat = None
        self._cached_hide_tool_pips = None
        self._cached_tool_pips_stat = None
        self.chat_history_manager = getattr(orchestrator, 'chat_history_manager', None)
        self._loaded_messages = []
        self._expanded_thought_cards = set()
        self._has_more_history = True
        self._is_loading_history = False
        self._at_bottom = True
        self._local_speech_card_seq = 0

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        # Top indicators
        self.loading_bar = QProgressBar()
        self.loading_bar.setMaximumHeight(3)
        self.loading_bar.setTextVisible(False)
        self.loading_bar.setRange(0, 0)
        self.loading_bar.hide()
        self.loading_bar.setStyleSheet(f"""
            QProgressBar {{ border: none; background-color: transparent; }}
            QProgressBar::chunk {{ background-color: {PRIMARY_ACCENT_COLOR}; }}
        """)
        self.main_layout.addWidget(self.loading_bar)

        # Conversation Log
        self.conversation_log = ThoughtCardBrowser()
        self.conversation_log._auto_scroll_on_range_change = False
        setup_chat_browser(self.conversation_log)
        self.conversation_log.setOpenExternalLinks(False)
        self.conversation_log.setOpenLinks(False)
        self.conversation_log.anchorClicked.connect(self.on_anchor_clicked)
        self.conversation_log.thought_card_clicked.connect(self.toggle_thought_card)
        self.conversation_log.verticalScrollBar().valueChanged.connect(self._on_scroll_value_changed)
        self.conversation_log.verticalScrollBar().rangeChanged.connect(self._on_scroll_range_changed)
        self.main_layout.addWidget(self.conversation_log, 1)

        # Oscilloscope Voice Visualizer (positioned at the bottom of the chat log, just above the user input footer)
        self.visualizer = SoundWaveVisualizer()
        self.visualizer.hide()
        self.main_layout.addWidget(self.visualizer)

        # Floating Tool-Call Pip Manager
        self.pip_manager = ToolPipManager(
            self.conversation_log,
            self,
            hide_sync_pips=self._should_hide_tool_pips(),
        )

        # Speech Transcript Play/Stop Button Manager
        self.speech_button_manager = SpeechCardButtonManager(
            self.conversation_log,
            agent_id=getattr(orchestrator, "agent_id", None),
            parent=self,
        )
        self.conversation_log.viewport_layout_changed.connect(self.speech_button_manager.sync_buttons)
        self.conversation_log.document().documentLayout().documentSizeChanged.connect(
            self._on_document_size_changed
        )
        self.speech_button_manager.play_requested.connect(self._on_speech_card_play_requested)
        self.speech_button_manager.stop_requested.connect(self._on_speech_card_stop_requested)

        # Console Log (limited to 1,000 blocks for memory conservation)
        self.console_log = QTextEdit()
        self.console_log.setReadOnly(True)
        self.console_log.document().setMaximumBlockCount(1000)
        self.console_log.setStyleSheet(f"""
            QTextEdit {{
                background-color: #000;
                color: #0F0;
                border: none;
                font-family: 'Ubuntu Mono';
                font-size: 12px;
                padding: 10px;
            }}
            {MODERN_SCROLLBAR_STYLE}
        """)
        self.console_log.hide()

        # Seamless cognitive tier bar directly above the user input bar
        self.tier_footer_bar = QWidget()
        self.tier_footer_bar.setObjectName("tierFooterBar")
        self.tier_footer_bar.setFixedHeight(28)
        self.tier_footer_bar.setStyleSheet(f"""
            QWidget#tierFooterBar {{
                background-color: #1e1e1e;
                border-top: 1px solid #333;
            }}
            QLabel#tierFooterLabel {{
                color: #8a8a8a;
                font-size: 11px;
                background-color: transparent;
            }}
            QLabel#tierModelLabel {{
                color: #777777;
                font-size: 11px;
                background-color: transparent;
            }}
            QComboBox#tierSelector {{
                background-color: #2a2a2a;
                color: #e0e0e0;
                border: 1px solid #3a3a3a;
                border-radius: 4px;
                padding: 1px 18px 1px 8px;
                font-size: 11px;
                min-height: 20px;
                max-height: 22px;
            }}
            QComboBox#tierSelector:hover {{
                border-color: {PRIMARY_ACCENT_COLOR};
                background-color: #323232;
            }}
            QComboBox#tierSelector::drop-down {{
                border: none;
                width: 16px;
            }}
            QComboBox#tierSelector QAbstractItemView {{
                background-color: #252525;
                color: #e0e0e0;
                selection-background-color: {PRIMARY_ACCENT_COLOR};
                border: 1px solid #444;
                font-size: 11px;
            }}
        """)
        self.tier_footer_layout = QHBoxLayout(self.tier_footer_bar)
        self.tier_footer_layout.setContentsMargins(20, 3, 20, 2)
        self.tier_footer_layout.setSpacing(8)

        self.tier_footer_label = QLabel("Model:")
        self.tier_footer_label.setObjectName("tierFooterLabel")
        self.tier_footer_layout.addWidget(self.tier_footer_label)

        self.tier_selector = QComboBox()
        self.tier_selector.setObjectName("tierSelector")
        self.tier_selector.setCursor(Qt.PointingHandCursor)
        self.tier_selector.addItem("Powerful", "powerful")
        self.tier_selector.addItem("Balanced", "balanced")
        self.tier_selector.addItem("Light", "light")
        self.tier_selector.currentIndexChanged.connect(self._on_tier_selector_changed)
        self.tier_footer_layout.addWidget(self.tier_selector)

        self.tier_model_label = QLabel("")
        self.tier_model_label.setObjectName("tierModelLabel")
        self.tier_footer_layout.addWidget(self.tier_model_label)
        self.tier_footer_layout.addStretch(1)

        self.main_layout.addWidget(self.tier_footer_bar)

        # Footer
        self.footer_widget = QWidget()
        self.footer_widget.setObjectName("footerWidget")
        self.footer_widget.setStyleSheet(
            "QWidget#footerWidget { background-color: #222; border-top: 1px solid #2b2b2b; }")
        self.footer_layout = QHBoxLayout(self.footer_widget)
        self.footer_layout.setContentsMargins(20, 10, 20, 10)
        self.footer_layout.setSpacing(10)

        # Pause/Play Button (placed to the left of the user input textbox)
        self.btn_pause = QPushButton()
        self.btn_pause.setFixedSize(40, 40)
        self.btn_pause.setCursor(Qt.PointingHandCursor)
        self.btn_pause.clicked.connect(self.on_pause_button_clicked)
        self.footer_layout.addWidget(self.btn_pause)

        from gui.main_window import PromptTextEdit
        self.text_input = PromptTextEdit()
        self.text_input.returnPressed.connect(self.send_text_prompt)
        self.text_input.textChanged.connect(self._on_draft_text_changed)
        self.footer_layout.addWidget(self.text_input, 1)

        self.btn_send = QPushButton("⌯⌲")
        self.btn_send.setToolTip("Send")
        self.btn_send.setMinimumSize(80, 40)
        self.btn_send.clicked.connect(self.send_text_prompt)
        self.btn_send.setStyleSheet(
            "QPushButton { background-color: #333; color: #FFF; border: 1px solid #555; border-radius: 5px; font-size: 18px; font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif; padding-bottom: 4px; } QPushButton:hover { background-color: #444; }")
        self.footer_layout.addWidget(self.btn_send)

        self.btn_mic = QPushButton("⏺")
        self.btn_mic.setToolTip("Mic")
        self.btn_mic.setFixedSize(40, 40)
        self.btn_mic.clicked.connect(self.toggle_mic)
        self.btn_mic.setStyleSheet(
            "QPushButton { background-color: #333; color: #FFF; border: 1px solid #555; border-radius: 5px; font-size: 16px; font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif; padding-top: 4px; } QPushButton:hover { background-color: #444; }")
        self.footer_layout.addWidget(self.btn_mic)

        self.btn_mute = QPushButton()
        self.btn_mute.setFixedSize(40, 40)
        self.btn_mute.setCheckable(True)
        self.btn_mute.clicked.connect(self.toggle_mute)
        is_muted = bool(self.settings_manager.get("core.mute", False))
        self.btn_mute.setChecked(is_muted)
        if is_muted:
            self.btn_mute.setText("🔇︎")
            self.btn_mute.setToolTip("Unmute Agent")
            self.btn_mute.setStyleSheet(
                "QPushButton { background-color: #1a1a1a; color: #FFF; border: 1px inset #555; border-radius: 5px; font-size: 16px; font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif; padding-top: 5px; } QPushButton:hover { background-color: #2a2a2a; }")
        else:
            self.btn_mute.setText("🔊︎")
            self.btn_mute.setToolTip("Mute Agent")
            self.btn_mute.setStyleSheet(
                "QPushButton { background-color: #333; color: #FFF; border: 1px solid #555; border-radius: 5px; font-size: 16px; font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif; padding-top: 5px; } QPushButton:hover { background-color: #444; }")
        self.footer_layout.addWidget(self.btn_mute)

        self.main_layout.addWidget(self.footer_widget)

        # Connect signals through PySide6 thread-safe signals
        if isinstance(getattr(self.orchestrator, 'on_message_record_appended', None), CoreSignal):
            self.ui_message_record_appended.connect(self.append_message_record)
            self.orchestrator.on_message_record_appended.connect(self.ui_message_record_appended.emit)
        else:
            self.ui_message_appended.connect(self.append_to_conversation)
            self.orchestrator.on_message_appended.connect(self.ui_message_appended.emit)

        self.ui_speech_playback_state_changed.connect(self._on_speech_playback_state_changed)
        SpeechPlaybackController.instance().playback_state_changed.connect(
            self.ui_speech_playback_state_changed.emit
        )
        self._on_speech_playback_state_changed(SpeechPlaybackController.instance().get_state())

        self.ui_thought_card_updated.connect(self.update_thought_card)
        if hasattr(self.orchestrator, 'on_thought_card_updated'):
            self.orchestrator.on_thought_card_updated.connect(self.ui_thought_card_updated.emit)

        self.ui_busy_state_changed.connect(self.set_busy_state)
        self.orchestrator.on_busy_state_changed.connect(self.ui_busy_state_changed.emit)

        self.ui_amplitude_emitted.connect(self.visualizer.set_amplitude)
        self.orchestrator.on_amplitude_emitted.connect(self.ui_amplitude_emitted.emit)

        self.ui_waveform_emitted.connect(self.visualizer.enqueue_waveform_frames)
        if hasattr(self.orchestrator, 'on_waveform_emitted'):
            self.orchestrator.on_waveform_emitted.connect(self.ui_waveform_emitted.emit)

        self.ui_paused_state_changed.connect(self.set_paused_state)
        self.orchestrator.on_paused_state_changed.connect(self.ui_paused_state_changed.emit)

        self.ui_pause_pending_changed.connect(self.set_pause_pending)
        self.orchestrator.on_pause_pending.connect(self.ui_pause_pending_changed.emit)

        self.ui_tool_started.connect(self._on_tool_started)
        self.orchestrator.on_tool_started.connect(self.ui_tool_started.emit)

        self.ui_tool_finished.connect(self.pip_manager.complete_async_pip)
        self.orchestrator.on_tool_finished.connect(self.ui_tool_finished.emit)

        self.ui_listening_state_changed.connect(self.set_listening_state)
        if hasattr(self.orchestrator, 'on_listening_state_changed'):
            self.orchestrator.on_listening_state_changed.connect(self.ui_listening_state_changed.emit)

        self.ui_cognitive_tier_changed.connect(self._on_orchestrator_tier_changed)
        if isinstance(getattr(self.orchestrator, 'on_cognitive_tier_changed', None), CoreSignal):
            self.orchestrator.on_cognitive_tier_changed.connect(self.ui_cognitive_tier_changed.emit)

        self.refresh_tier_selector()
        self.set_paused_state(self.orchestrator.is_paused)
        self.load_history()

    def cleanup(self):
        def _safe_disconnect(signal_obj, slot):
            if signal_obj is None:
                return
            try:
                signal_obj.disconnect(slot)
            except Exception:
                pass

        if isinstance(getattr(self.orchestrator, 'on_message_record_appended', None), CoreSignal):
            _safe_disconnect(self.orchestrator.on_message_record_appended, self.ui_message_record_appended.emit)
        else:
            _safe_disconnect(getattr(self.orchestrator, 'on_message_appended', None), self.ui_message_appended.emit)

        _safe_disconnect(
            SpeechPlaybackController.instance().playback_state_changed,
            self.ui_speech_playback_state_changed.emit,
        )
        _safe_disconnect(getattr(self.orchestrator, 'on_thought_card_updated', None), self.ui_thought_card_updated.emit)
        _safe_disconnect(getattr(self.orchestrator, 'on_busy_state_changed', None), self.ui_busy_state_changed.emit)
        _safe_disconnect(getattr(self.orchestrator, 'on_amplitude_emitted', None), self.ui_amplitude_emitted.emit)
        _safe_disconnect(getattr(self.orchestrator, 'on_waveform_emitted', None), self.ui_waveform_emitted.emit)
        _safe_disconnect(getattr(self.orchestrator, 'on_paused_state_changed', None), self.ui_paused_state_changed.emit)
        _safe_disconnect(getattr(self.orchestrator, 'on_pause_pending', None), self.ui_pause_pending_changed.emit)
        _safe_disconnect(getattr(self.orchestrator, 'on_tool_started', None), self.ui_tool_started.emit)
        _safe_disconnect(getattr(self.orchestrator, 'on_tool_finished', None), self.ui_tool_finished.emit)
        _safe_disconnect(getattr(self.orchestrator, 'on_listening_state_changed', None), self.ui_listening_state_changed.emit)
        _safe_disconnect(getattr(self.orchestrator, 'on_cognitive_tier_changed', None), self.ui_cognitive_tier_changed.emit)

        if hasattr(self, 'speech_button_manager') and self.speech_button_manager:
            self.speech_button_manager.cleanup()
        if hasattr(self, 'pip_manager') and self.pip_manager:
            self.pip_manager.clear()

    def refresh_tier_selector(self, tier_override: str = None):
        """Synchronises the seamless 1-on-1 footer tier selector & active model readout with settings."""
        if not hasattr(self, "tier_selector"):
            return
        from core.cognitive_tiers import (
            COGNITIVE_TIER_LABELS,
            COGNITIVE_TIERS,
            resolve_active_tier,
            resolve_provider_tier_config,
        )
        sm = self.settings_manager
        provider = sm.get("core.api-provider", "gemini") if sm is not None else "gemini"
        active_tier = tier_override or resolve_active_tier(sm)
        cfg = resolve_provider_tier_config(sm, provider, tier=active_tier)

        self.tier_selector.blockSignals(True)
        try:
            idx = self.tier_selector.findData(active_tier)
            if idx >= 0:
                self.tier_selector.setCurrentIndex(idx)
        finally:
            self.tier_selector.blockSignals(False)

        model_name = cfg.get("model", "")
        effort = cfg.get("thinking_level", "low")
        if hasattr(self, "tier_model_label"):
            self.tier_model_label.setText(f"{model_name} · {effort} effort" if model_name else "")

        tooltip_lines = [f"Switch active cognitive model tier ({cfg.get('provider', provider)}):"]
        for t in COGNITIVE_TIERS:
            t_cfg = resolve_provider_tier_config(sm, provider, tier=t)
            tooltip_lines.append(
                f"• {COGNITIVE_TIER_LABELS[t]}: {t_cfg['model']} ({t_cfg['thinking_level']} effort)"
            )
        self.tier_selector.setToolTip("\n".join(tooltip_lines))

    def _on_orchestrator_tier_changed(self, tier: str):
        self.refresh_tier_selector(tier_override=tier)

    def _on_tier_selector_changed(self, index: int):
        if index < 0 or not hasattr(self, "tier_selector"):
            return
        tier_key = self.tier_selector.itemData(index)
        if not tier_key:
            return
        if hasattr(self.orchestrator, "set_cognitive_tier") and callable(self.orchestrator.set_cognitive_tier):
            self.orchestrator.set_cognitive_tier(str(tier_key))
        elif self.settings_manager is not None:
            self.settings_manager.set("core.cognitive-tier", str(tier_key))
            if str(tier_key) in ("powerful", "balanced") and self.settings_manager.get("core.low-token-mode", False):
                self.settings_manager.set("core.low-token-mode", False)
            try:
                self.settings_manager.save()
            except Exception:
                pass
        self.refresh_tier_selector(tier_override=str(tier_key))

    def _should_hide_tool_pips(self, force_refresh: bool = False) -> bool:
        """Returns whether chat-pane tool pips should be hidden per global config.json (default True)."""
        try:
            config_file = getattr(self.config_manager, "config_file", None)
            stat_sig = None
            if isinstance(config_file, (str, os.PathLike)):
                try:
                    st = os.stat(config_file)
                    stat_sig = (st.st_mtime_ns, st.st_size)
                except OSError:
                    stat_sig = None
            if (
                not force_refresh
                and self._cached_hide_tool_pips is not None
                and stat_sig is not None
                and stat_sig == self._cached_tool_pips_stat
            ):
                return self._cached_hide_tool_pips
            raw_val = self.config_manager.get("ui.hide-tool-pips", True)
            if isinstance(raw_val, bool):
                hide = raw_val
            elif isinstance(raw_val, str):
                lowered = raw_val.strip().lower()
                if lowered in ("false", "0", "no", "off"):
                    hide = False
                elif lowered in ("true", "1", "yes", "on"):
                    hide = True
                else:
                    hide = True
            elif isinstance(raw_val, (int, float)):
                hide = bool(raw_val)
            else:
                hide = True
            self._cached_hide_tool_pips = hide
            self._cached_tool_pips_stat = stat_sig
            return hide
        except Exception:
            return True if self._cached_hide_tool_pips is None else self._cached_hide_tool_pips

    def _on_tool_started(
        self,
        call_id: str,
        tool_name: str,
        icon: str,
        color: str,
        call_text: str,
        is_async: bool,
    ):
        if not hasattr(self, 'pip_manager') or not self.pip_manager:
            return
        hide_sync = self._should_hide_tool_pips()
        if self.pip_manager.hide_sync_pips != hide_sync:
            self.pip_manager.set_hide_sync_pips(hide_sync)
        self.pip_manager.add_pip(call_id, tool_name, icon, color, call_text, is_async)

    def set_active_tab(self, is_selected: bool):
        """Notifies pip manager of active tab selection state."""
        if hasattr(self, 'pip_manager') and self.pip_manager:
            self.pip_manager.set_active(is_selected)

    def on_pause_button_clicked(self):
        if getattr(self.orchestrator, 'is_paused', False):
            self.toggle_pause()
        elif getattr(self.orchestrator, 'is_busy', False):
            self.orchestrator.stop_all_processing()
        else:
            self.toggle_pause()

    def toggle_pause(self):
        was_paused = getattr(self.orchestrator, 'is_paused', False)
        self.orchestrator.toggle_pause()
        if was_paused and hasattr(self.orchestrator, 'pulse_engine') and hasattr(self.orchestrator.pulse_engine, 'notify_unpaused'):
            self.orchestrator.pulse_engine.notify_unpaused()

    def set_pause_pending(self, pending: bool):
        if pending:
            self.btn_pause.setEnabled(False)
            self.text_input.setEnabled(False)
            self.btn_send.setEnabled(False)
            self.btn_mic.setEnabled(False)
            self.text_input.setPlaceholderText("Consolidating memory before pausing...")

    def set_paused_state(self, is_paused: bool):
        self.btn_pause.setEnabled(True)
        if is_paused:
            self.btn_pause.setText("▶")
            self.btn_pause.setToolTip("Resume Agent")
            self.btn_pause.setStyleSheet(
                "QPushButton { background-color: #1b3820; color: #81c784; border: 1px solid #2e7d32; border-radius: 5px; font-size: 16px; font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif; padding-bottom: 4px; } QPushButton:hover { background-color: #244b2a; border: 1px solid #388e3c; color: #a5d6a7; }"
            )
            self.text_input.setEnabled(False)
            self.text_input.setPlaceholderText("Agent is paused...")
            self.btn_send.setEnabled(False)
            self.btn_send.setToolTip("Send")
            self.btn_mic.setEnabled(False)
            playback_state = SpeechPlaybackController.instance().get_state()
            is_this_agent_playing = (
                bool(playback_state.get("is_active"))
                and playback_state.get("agent_id") == getattr(self.orchestrator, "agent_id", None)
                and playback_state.get("phase") == "playing"
            )
            self.loading_bar.hide()
            if not is_this_agent_playing:
                self.visualizer.set_active(False)
                self.visualizer.hide()
        else:
            self.text_input.setEnabled(True)
            self.btn_send.setEnabled(True)
            self.btn_mic.setEnabled(True)
            if getattr(self.orchestrator, 'is_busy', False) is True or getattr(self.orchestrator, 'is_thinking', False) is True:
                self.set_busy_state(True)
            else:
                self.set_busy_state(False)

    def _scroll_conversation_to_bottom(self):
        self._at_bottom = True
        self.main_layout.activate()
        scroll_bar = self.conversation_log.verticalScrollBar()
        if scroll_bar:
            scroll_bar.setValue(scroll_bar.maximum())

    def _set_visualizer_visible(self, visible: bool):
        if visible:
            was_at_bottom = self._at_bottom
            self.loading_bar.hide()
            self.visualizer.show()
            self.visualizer.set_active(True)
            if was_at_bottom:
                self._scroll_conversation_to_bottom()
                QTimer.singleShot(0, self, self._scroll_conversation_to_bottom)
        else:
            self.visualizer.set_active(False)
            self.visualizer.hide()
        QTimer.singleShot(0, self, self.speech_button_manager.sync_buttons)

    def set_busy_state(self, busy: bool, speaking: bool = False):
        if self.orchestrator.is_paused:
            self.loading_bar.hide()
            self._set_visualizer_visible(bool(speaking))
            return

        if busy:
            # When busy, pause button becomes Stop Agent (⏹) in red
            self.btn_pause.setText("⏹")
            self.btn_pause.setToolTip("Stop Agent")
            self.btn_pause.setStyleSheet(
                "QPushButton { background-color: #AA0000; color: #FFF; border: 1px solid #FF5555; border-radius: 5px; font-size: 16px; font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif; } QPushButton:hover { background-color: #CC0000; }"
            )

            self.text_input.setEnabled(True)
            self.text_input.setPlaceholderText("Interject while agent is working...")
            self.btn_send.setEnabled(True)
            self.btn_send.setToolTip("Interject")

            if not getattr(self, '_is_listening', False):
                self.btn_mic.setText("⏺")
                self.btn_mic.setToolTip("Voice Interject")
                self.btn_mic.setStyleSheet(
                    "QPushButton { background-color: #333; color: #FFF; border: 1px solid #555; border-radius: 5px; font-size: 16px; font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif; padding-top: 4px; } QPushButton:hover { background-color: #444; }"
                )

            if speaking:
                self._set_visualizer_visible(True)
            else:
                self._set_visualizer_visible(False)
                self.loading_bar.show()
        else:
            # When idle, pause button is Pause Agent (❚❚)
            self.btn_pause.setText("❚❚")
            self.btn_pause.setToolTip("Pause Agent")
            self.btn_pause.setStyleSheet(
                "QPushButton { background-color: #333; color: #FFF; border: 1px solid #555; border-radius: 5px; font-size: 10px; font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif; } QPushButton:hover { background-color: #444; }"
            )

            self.text_input.setEnabled(True)
            self.text_input.setPlaceholderText("Type a message...")
            self.btn_send.setEnabled(True)
            self.btn_send.setToolTip("Send")

            if not getattr(self, '_is_listening', False):
                self.btn_mic.setText("⏺")
                self.btn_mic.setToolTip("Mic")
                self.btn_mic.setStyleSheet(
                    "QPushButton { background-color: #333; color: #FFF; border: 1px solid #555; border-radius: 5px; font-size: 16px; font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif; padding-top: 4px; } QPushButton:hover { background-color: #444; }"
                )

            self.loading_bar.hide()
            self._set_visualizer_visible(bool(speaking))

    def set_listening_state(self, is_listening: bool):
        self._is_listening = is_listening
        if is_listening:
            self.btn_mic.setText("⏹")
            self.btn_mic.setToolTip("Finish Recording")
            self.btn_mic.setStyleSheet(
                "QPushButton { background-color: #AA0000; color: #FFF; border: 1px solid #FF5555; border-radius: 5px; font-size: 16px; font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif; padding-top: 4px; } QPushButton:hover { background-color: #CC0000; }"
            )
        else:
            is_busy = getattr(self.orchestrator, 'is_busy', False)
            self.btn_mic.setText("⏺")
            self.btn_mic.setToolTip("Voice Interject" if is_busy else "Mic")
            self.btn_mic.setStyleSheet(
                "QPushButton { background-color: #333; color: #FFF; border: 1px solid #555; border-radius: 5px; font-size: 16px; font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif; padding-top: 4px; } QPushButton:hover { background-color: #444; }"
            )

    def toggle_mic(self):
        if self.orchestrator.is_paused:
            return
        self.orchestrator.toggle_mic()

    def toggle_mute(self, checked):
        self.settings_manager.set("core.mute", checked)
        self.settings_manager.save()
        if checked:
            self.btn_mute.setText("🔇︎")
            self.btn_mute.setToolTip("Unmute Agent")
            self.btn_mute.setStyleSheet(
                "QPushButton { background-color: #1a1a1a; color: #FFF; border: 1px inset #555; border-radius: 5px; font-size: 16px; font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif; padding-top: 5px; } QPushButton:hover { background-color: #2a2a2a; }")
        else:
            self.btn_mute.setText("🔊︎")
            self.btn_mute.setToolTip("Mute Agent")
            self.btn_mute.setStyleSheet(
                "QPushButton { background-color: #333; color: #FFF; border: 1px solid #555; border-radius: 5px; font-size: 16px; font-family: 'Ubuntu', 'DejaVu Sans', 'Noto Sans Symbols', 'Noto Sans Symbols2', 'FreeSans', sans-serif; padding-top: 5px; } QPushButton:hover { background-color: #444; }")

    def _on_draft_text_changed(self):
        if hasattr(self.orchestrator, "notify_draft_activity"):
            has_text = bool(self.text_input.toPlainText().strip())
            self.orchestrator.notify_draft_activity(has_text)

    def send_text_prompt(self):
        if self.orchestrator.is_paused:
            return
        text = self.text_input.toPlainText().strip()
        if not text:
            return
        self.text_input.clear()
        self.orchestrator.process_text_input(text)

    def append_to_console(self, text):
        self.console_log.append(text)
        scroll_bar = self.console_log.verticalScrollBar()
        scroll_bar.setValue(scroll_bar.maximum())

    def _on_scroll_value_changed(self, value: int):
        scroll_bar = self.conversation_log.verticalScrollBar()
        if scroll_bar and not self._is_loading_history:
            self._at_bottom = (scroll_bar.maximum() - value) <= 60
        if value <= 5 and self._has_more_history and not self._is_loading_history and self._loaded_messages:
            self.load_older_messages()

    def _on_scroll_range_changed(self, min_val: int, max_val: int):
        if not self._is_loading_history and getattr(self, '_at_bottom', True):
            scroll_bar = self.conversation_log.verticalScrollBar()
            if scroll_bar:
                scroll_bar.setValue(max_val)

    def load_history(self):
        if not self.chat_history_manager:
            return
        self._is_loading_history = True
        try:
            self._loaded_messages = []
            self._has_more_history = True
            messages = self.chat_history_manager.get_messages(limit=self.BATCH_SIZE)
            if len(messages) < self.BATCH_SIZE:
                self._has_more_history = False

            self._loaded_messages = messages
            self._render_all_loaded_messages()

            scroll_bar = self.conversation_log.verticalScrollBar()
            if scroll_bar:
                scroll_bar.setValue(scroll_bar.maximum())
            self._at_bottom = True
        finally:
            self._is_loading_history = False

    def load_older_messages(self):
        if not self._loaded_messages or not self._has_more_history or self._is_loading_history or not self.chat_history_manager:
            return
        self._is_loading_history = True
        try:
            oldest_id = None
            for m in self._loaded_messages:
                if m.get("id") is not None:
                    oldest_id = m["id"]
                    break

            if oldest_id is None:
                self._has_more_history = False
                return

            older_msgs = self.chat_history_manager.get_messages(
                limit=self.BATCH_SIZE,
                before_id=oldest_id
            )
            if not older_msgs:
                self._has_more_history = False
                return
            if len(older_msgs) < self.BATCH_SIZE:
                self._has_more_history = False

            scroll_bar = self.conversation_log.verticalScrollBar()
            old_max = scroll_bar.maximum() if scroll_bar else 0
            old_val = scroll_bar.value() if scroll_bar else 0

            self._loaded_messages = older_msgs + self._loaded_messages
            self._render_all_loaded_messages()

            if scroll_bar:
                new_max = scroll_bar.maximum()
                scroll_bar.setValue(old_val + (new_max - old_max))
        finally:
            self._is_loading_history = False

    def _on_document_size_changed(self, _size=None):
        self.speech_button_manager.sync_buttons()

    def _on_speech_playback_state_changed(self, state):
        self.speech_button_manager.set_playback_state(state)

    def _on_speech_card_play_requested(self, card_key: str, message_id, transcript_text: str):
        if hasattr(self.orchestrator, "replay_transcript"):
            self.orchestrator.replay_transcript(
                transcript_text,
                message_id=message_id,
                card_key=card_key,
            )

    def _on_speech_card_stop_requested(self):
        SpeechPlaybackController.instance().stop_all_speech()

    def _get_user_display_name(self, force_refresh: bool = False) -> str:
        try:
            config_file = getattr(self.config_manager, "config_file", None)
            stat_sig = None
            if config_file:
                try:
                    st = os.stat(config_file)
                    stat_sig = (st.st_mtime_ns, st.st_size)
                except OSError:
                    stat_sig = None
            if (
                not force_refresh
                and self._cached_user_display_name is not None
                and stat_sig == self._cached_config_stat
            ):
                return self._cached_user_display_name
            name = (self.config_manager.get("user-full-name", "") or "").strip() or "User"
            self._cached_user_display_name = name
            self._cached_config_stat = stat_sig
            return name
        except Exception:
            return self._cached_user_display_name or "User"

    def _classify_sender(self, sender: str, user_name: str) -> str:
        if sender == "Thoughts":
            return "thoughts"
        if sender in ("User (Interjection)", f"{user_name} (Interjection)") or sender.endswith("(Interjection)"):
            return "interjection"
        if sender in ("User", user_name):
            return "user"
        if sender.startswith("System"):
            return "system"
        return "agent"

    def _is_speech_transcript_message(self, m: dict, user_name: str = None) -> bool:
        if not isinstance(m, dict):
            return False
        sender = m.get("sender", "Agent")
        content = (m.get("content") or "").strip()
        if not content:
            return False
        if user_name is None:
            user_name = self._get_user_display_name()
        if self._classify_sender(sender, user_name) != "agent":
            return False
        msg_type = (m.get("message_type") or "").strip().lower()
        return msg_type != "text"

    def _render_all_loaded_messages(self):
        self.conversation_log.clear()
        for m in self._loaded_messages:
            self._render_message(m)
        self.speech_button_manager.sync_buttons()

    def _rerender_messages(self, scroll_to_bottom: bool = False):
        scroll_bar = self.conversation_log.verticalScrollBar()
        old_val = scroll_bar.value() if scroll_bar else 0
        prev_loading = self._is_loading_history
        self._is_loading_history = True
        try:
            self._render_all_loaded_messages()
            if scroll_bar:
                if scroll_to_bottom:
                    self._at_bottom = True
                    scroll_bar.setValue(scroll_bar.maximum())
                else:
                    target_val = min(old_val, scroll_bar.maximum())
                    scroll_bar.setValue(target_val)
                    self._at_bottom = (scroll_bar.maximum() - target_val) <= 60
        finally:
            self._is_loading_history = prev_loading

    def on_anchor_clicked(self, url: QUrl):
        url_str = url.toString()
        if url_str.startswith("thought:toggle:"):
            card_id_str = url_str[len("thought:toggle:"):]
            self.toggle_thought_card(card_id_str)
            return
        if url.scheme() in ("http", "https", "mailto"):
            QDesktopServices.openUrl(url)

    def toggle_thought_card(self, card_id_str: str):
        for m in self._loaded_messages:
            if m.get("sender") == "Thoughts" and m.get("id") is not None and str(m.get("id")) == str(card_id_str):
                currently_collapsed = m.get("collapsed", str(m.get("id")) not in self._expanded_thought_cards)
                new_collapsed = not currently_collapsed
                m["collapsed"] = new_collapsed
                key = str(m.get("id"))
                if new_collapsed:
                    self._expanded_thought_cards.discard(key)
                else:
                    self._expanded_thought_cards.add(key)
                self._rerender_messages(scroll_to_bottom=False)
                return

    def update_thought_card(self, card_id, content: str, is_collapsed: bool):
        key = str(card_id)
        if is_collapsed:
            self._expanded_thought_cards.discard(key)
        else:
            self._expanded_thought_cards.add(key)

        scroll_bar = self.conversation_log.verticalScrollBar()
        was_at_bottom = True
        old_val = 0
        if scroll_bar:
            old_val = scroll_bar.value()
            was_at_bottom = (scroll_bar.maximum() - old_val) <= 60
        self._at_bottom = was_at_bottom

        existing = None
        for m in reversed(self._loaded_messages):
            if m.get("sender") == "Thoughts" and m.get("id") is not None and str(m.get("id")) == key:
                existing = m
                break

        if existing is not None:
            existing["content"] = content
            existing["collapsed"] = is_collapsed
            self._rerender_messages(scroll_to_bottom=was_at_bottom)
            return

        if not content:
            return

        msg = {
            "id": card_id,
            "sender": "Thoughts",
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "collapsed": is_collapsed,
        }
        self._loaded_messages.append(msg)
        if len(self._loaded_messages) > self.MAX_GUI_MESSAGES:
            self._loaded_messages = self._loaded_messages[-self.MAX_GUI_MESSAGES:]
            self._has_more_history = True
            self._rerender_messages(scroll_to_bottom=was_at_bottom)
        else:
            self._render_message(msg)
            if scroll_bar:
                if was_at_bottom:
                    self._at_bottom = True
                    scroll_bar.setValue(scroll_bar.maximum())
                else:
                    scroll_bar.setValue(min(old_val, scroll_bar.maximum()))

    def _render_message(self, m: dict):
        sender = m.get("sender", "Agent")
        text = m.get("content", "")
        timestamp_str = m.get("timestamp", "")

        if sender == "Thoughts":
            card_id = m.get("id")
            if "collapsed" in m:
                collapsed = bool(m["collapsed"])
            else:
                collapsed = card_id is None or str(card_id) not in self._expanded_thought_cards
            tools_map = getattr(getattr(self.orchestrator, "cerebrum", None), "tools", None)
            tool_colors = (
                {
                    k: v.color
                    for k, v in tools_map.items()
                    if isinstance(getattr(v, "color", None), str) and v.color
                }
                if isinstance(tools_map, dict)
                else None
            )
            isolated_html = render_thought_card_html(
                card_id=card_id,
                content=text,
                collapsed=collapsed,
                tool_colors=tool_colors,
            )
            insert_message_into_log(self.conversation_log, isolated_html)
            return

        user_name = self._get_user_display_name()
        role = self._classify_sender(sender, user_name)
        is_speech_card = self._is_speech_transcript_message(m, user_name=user_name)

        if role == "interjection":
            display_name = f"{user_name} (Interjection)"
            name_color = PRIMARY_ACCENT_COLOR
            text_color = "#888888"
            bg_color = "#1f1818"
            border_color = "#422424"
            formatted_text = render_user_message_content(text)
        elif role == "user":
            display_name = user_name
            name_color = PRIMARY_ACCENT_COLOR
            text_color = "#888888"
            bg_color = "#19191b"
            border_color = "#28282c"
            formatted_text = render_user_message_content(text)
        elif role == "system":
            display_name = sender
            name_color = "#666666"
            text_color = "#777777"
            bg_color = "#171718"
            border_color = "#242426"
            formatted_text = render_markdown_to_html(text)
        else:
            display_name = self.settings_manager.get(
                "core.agent.name", "Agent")
            name_color = SECONDARY_ACCENT_COLOR
            text_color = "#FFFFFF"
            bg_color = "#222225"
            border_color = "#36363b"
            formatted_text = render_markdown_to_html(text)

        time_display = ""
        if timestamp_str:
            try:
                dt = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
                now_dt = datetime.now().astimezone()
                local_dt = dt.astimezone()
                if local_dt.date() == now_dt.date():
                    time_display = local_dt.strftime("%H:%M")
                else:
                    time_display = local_dt.strftime("%Y-%m-%d %H:%M")
            except Exception:
                time_display = timestamp_str[:16].replace("T", " ")
        else:
            time_display = datetime.now().strftime("%H:%M")

        header_pad = " padding-right: 28px;" if is_speech_card else ""
        inner_html = f"""
        <div style="margin-bottom: 4px; text-align: left;{header_pad}">
            <span style="color: {name_color}; font-weight: bold; font-size: 14px;">{display_name}</span>
        </div>
        <div style="color: {text_color}; font-size: 18px; line-height: 1.65;">
            {formatted_text}
        </div>
        <div style="text-align: right; color: #555555; font-size: 11px; margin-top: 6px;">
            {time_display}
        </div>
        """
        isolated_html = wrap_in_isolated_container(
            inner_html,
            margin_bottom=14,
            bg_color=bg_color,
            border_color=border_color,
            border_radius=8,
            padding="12px 18px",
        )
        insert_message_into_log(self.conversation_log, isolated_html)

        if is_speech_card:
            if m.get("id") is not None:
                card_key = build_speech_cache_key(message_id=m.get("id"), text=text)
            else:
                if "_ui_card_key" not in m:
                    self._local_speech_card_seq += 1
                    m["_ui_card_key"] = f"local_{self._local_speech_card_seq}"
                card_key = m["_ui_card_key"]

            root_tables = [
                frame
                for frame in self.conversation_log.document().rootFrame().childFrames()
                if isinstance(frame, QTextTable) and frame.rows() >= 1 and frame.columns() >= 1
            ]
            if root_tables:
                first_block = root_tables[-1].cellAt(0, 0).firstCursorPosition().block()
                if first_block.isValid():
                    first_block.setUserData(
                        SpeechCardBlockData(
                            card_key=card_key,
                            message_id=m.get("id"),
                            transcript_text=text,
                        )
                    )

    def append_message_record(self, record: dict):
        if not isinstance(record, dict):
            return
        msg = dict(record)
        if not msg.get("timestamp"):
            msg["timestamp"] = datetime.now(timezone.utc).isoformat()
        self._append_message_dict(msg)

    def append_to_conversation(self, sender, text, message_id=None, message_type: str = ""):
        msg = {
            "sender": sender,
            "content": text,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "message_type": message_type,
        }
        if message_id is not None:
            msg["id"] = message_id
        self._append_message_dict(msg)

    def _append_message_dict(self, msg: dict):
        scroll_bar = self.conversation_log.verticalScrollBar()
        was_at_bottom = True
        old_val = 0
        if scroll_bar:
            old_val = scroll_bar.value()
            was_at_bottom = (scroll_bar.maximum() - old_val) <= 60
        self._at_bottom = was_at_bottom

        self._loaded_messages.append(msg)
        if len(self._loaded_messages) > self.MAX_GUI_MESSAGES:
            self._loaded_messages = self._loaded_messages[-self.MAX_GUI_MESSAGES:]
            self._has_more_history = True
            self._rerender_messages(scroll_to_bottom=was_at_bottom)
        else:
            self._render_message(msg)
            self.speech_button_manager.sync_buttons()
            if scroll_bar:
                if was_at_bottom:
                    self._at_bottom = True
                    scroll_bar.setValue(scroll_bar.maximum())
                else:
                    scroll_bar.setValue(min(old_val, scroll_bar.maximum()))

