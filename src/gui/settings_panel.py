import requests
import io
import os
import threading
import logging
import qrcode
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton,
                               QLabel, QLineEdit, QTextEdit, QComboBox, QCheckBox,
                               QRadioButton, QButtonGroup, QStackedWidget, QListWidget, QInputDialog, QSlider,
                               QSpinBox, QTimeEdit, QScrollArea, QFrame, QFileDialog, QMessageBox, QDialog,
                               QProgressBar)
from PySide6.QtCore import Qt, Signal, QObject, QEvent, QTimer, QThread, QUrl, QTime
from PySide6.QtGui import QPixmap, QImage
try:
    from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
    HAS_QT_MULTIMEDIA = True
except ImportError:
    HAS_QT_MULTIMEDIA = False

import smtplib
import imaplib
import ssl
import json

from core.email_auth import execute_desktop_oauth_flow, exchange_authorization_code
from core.config_manager import ConfigManager

try:
    from config.presets import AGENT_PRESETS, get_preset, list_presets
except ImportError:
    from presets import AGENT_PRESETS, get_preset, list_presets

try:
    from gui.editable_list_widget import EditableItemListWidget
except ImportError:
    from editable_list_widget import EditableItemListWidget

try:
    from gui.theme import (PRIMARY_ACCENT_COLOR, SECONDARY_ACCENT_COLOR,
                           BG_DARK, BG_CARD, BG_CARD_DISABLED, BG_INPUT, BG_INPUT_FOCUS,
                           BG_BUTTON, BG_BUTTON_HOVER, BG_BUTTON_PRESSED,
                           BORDER_COLOR, BORDER_COLOR_DISABLED, BORDER_INPUT, BORDER_BUTTON,
                           TEXT_PRIMARY, TEXT_SECONDARY, TEXT_MUTED, TEXT_DISABLED,
                           MODERN_SCROLLBAR_STYLE, get_icon_css)
except ImportError:
    PRIMARY_ACCENT_COLOR = "#a12924"
    SECONDARY_ACCENT_COLOR = "#f7e3a5"
    BG_DARK = "#1a1a1a"
    BG_CARD = "#242424"
    BG_CARD_DISABLED = "#1a1a1a"
    BG_INPUT = "#383838"
    BG_INPUT_FOCUS = "#404040"
    BG_BUTTON = "#484848"
    BG_BUTTON_HOVER = "#585858"
    BG_BUTTON_PRESSED = "#383838"
    BORDER_COLOR = "#3c3c3c"
    BORDER_COLOR_DISABLED = "#2e2e2e"
    BORDER_INPUT = "#585858"
    BORDER_BUTTON = "#666666"
    TEXT_PRIMARY = "#eeeeee"
    TEXT_SECONDARY = "#cccccc"
    TEXT_MUTED = "#aaaaaa"
    TEXT_DISABLED = "#777777"
    MODERN_SCROLLBAR_STYLE = ""

    def get_icon_css(icon_filename: str) -> str:
        icon_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "assets", "icons", icon_filename,
        )
        if os.path.exists(icon_path):
            normalized = icon_path.replace("\\", "/")
            return f'image: url("{normalized}");'
        return ""


THINKING_LEVELS = ["low", "medium", "high", "max"]

PROVIDER_MODELS = {
    "gemini": {
        "models": [
            "gemini-3.8-flash",
            "gemini-3.1-pro-preview",
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-flash-latest",
            "Custom..."
        ],
        "light_models": [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-flash-lite-latest",
            "Custom..."
        ],
        "default_powerful_model": "gemini-3.1-pro-preview",
        "default_model": "gemini-3.8-flash",
        "default_light_model": "gemini-3.5-flash-lite"
    },
    "claude": {
        "models": [
            "claude-fable-5-1",
            "claude-opus-5-5",
            "claude-sonnet-5",
            "Custom..."
        ],
        "light_models": [
            "claude-haiku-4-5",
            "claude-sonnet-5",
            "Custom..."
        ],
        "default_powerful_model": "claude-opus-5-5",
        "default_model": "claude-fable-5-1",
        "default_light_model": "claude-haiku-4-5"
    },
    "chatgpt": {
        "models": [
            "gpt-6-astra",
            "gpt-6-sol",
            "gpt-5.6-terra",
            "gpt-5.6-sol",
            "Custom..."
        ],
        "light_models": [
            "gpt-6-luna",
            "gpt-5.6-luna",
            "Custom..."
        ],
        "default_powerful_model": "gpt-6-astra",
        "default_model": "gpt-6-astra",
        "default_light_model": "gpt-6-luna"
    },
    "deepseek": {
        "models": [
            "deepseek-v4-pro",
            "deepseek-flash",
            "deepseek-reasoner",
            "deepseek-chat",
            "Custom..."
        ],
        "light_models": [
            "deepseek-flash",
            "deepseek-chat",
            "Custom..."
        ],
        "default_powerful_model": "deepseek-v4-pro",
        "default_model": "deepseek-v4-pro",
        "default_light_model": "deepseek-flash"
    },
    "openrouter": {
        "models": [
            "MiMo-V2.6-Pro",
            "xiaomi/mimo-v2.6-pro",
            "openai/gpt-6-astra",
            "anthropic/claude-3.7-sonnet",
            "anthropic/claude-3.5-sonnet",
            "openai/gpt-4o",
            "openai/o3-mini",
            "deepseek/deepseek-r1",
            "deepseek/deepseek-chat",
            "google/gemini-2.5-pro",
            "google/gemini-2.5-flash",
            "meta-llama/llama-3.3-70b-instruct",
            "qwen/qwen-2.5-72b-instruct",
            "openrouter/auto",
            "Custom..."
        ],
        "light_models": [
            "gpt-6-luna",
            "openai/gpt-6-luna",
            "openai/gpt-4o-mini",
            "anthropic/claude-3.5-haiku",
            "google/gemini-2.5-flash",
            "deepseek/deepseek-chat",
            "meta-llama/llama-3.1-8b-instruct",
            "qwen/qwen-2.5-7b-instruct",
            "openrouter/free",
            "Custom..."
        ],
        "default_powerful_model": "anthropic/claude-3.7-sonnet",
        "default_model": "MiMo-V2.6-Pro",
        "default_light_model": "gpt-6-luna"
    }
}


EMAIL_PRESETS = {
    "Gmail / Google Workspace": {
        "imap_host": "imap.gmail.com",
        "imap_port": "993",
        "imap_sec": "SSL/TLS",
        "smtp_host": "smtp.gmail.com",
        "smtp_port": "465",
        "smtp_sec": "SSL/TLS",
        "tip": "Use a 16-character Google App Password (from <a href='https://myaccount.google.com/apppasswords'>myaccount.google.com/apppasswords</a>) or OAuth 2.0."
    },
    "Outlook / Microsoft 365": {
        "imap_host": "outlook.office365.com",
        "imap_port": "993",
        "imap_sec": "SSL/TLS",
        "smtp_host": "smtp.office365.com",
        "smtp_port": "587",
        "smtp_sec": "STARTTLS",
        "tip": "For Microsoft accounts with 2FA, create an App Password in your Microsoft Account Security settings."
    },
    "Yahoo Mail": {
        "imap_host": "imap.mail.yahoo.com",
        "imap_port": "993",
        "imap_sec": "SSL/TLS",
        "smtp_host": "smtp.mail.yahoo.com",
        "smtp_port": "465",
        "smtp_sec": "SSL/TLS",
        "tip": "Generate an App Password in Yahoo Account Security to authenticate."
    },
    "iCloud Mail": {
        "imap_host": "imap.mail.me.com",
        "imap_port": "993",
        "imap_sec": "SSL/TLS",
        "smtp_host": "smtp.mail.me.com",
        "smtp_port": "587",
        "smtp_sec": "STARTTLS",
        "tip": "Generate an app-specific password at <a href='https://appleid.apple.com'>appleid.apple.com</a> to connect."
    },
    "Fastmail": {
        "imap_host": "imap.fastmail.com",
        "imap_port": "993",
        "imap_sec": "SSL/TLS",
        "smtp_host": "smtp.fastmail.com",
        "smtp_port": "465",
        "smtp_sec": "SSL/TLS",
        "tip": "Create an App Password with Mail access in Fastmail Settings > Password & Security."
    },
    "Custom (IMAP / SMTP)": {
        "imap_host": "",
        "imap_port": "993",
        "imap_sec": "SSL/TLS",
        "smtp_host": "",
        "smtp_port": "587",
        "smtp_sec": "STARTTLS",
        "tip": "Configure standard IMAP and SMTP server settings below."
    }
}


def detect_provider_from_email(email_str: str) -> str:
    email_str = email_str.strip().lower()
    if "@gmail.com" in email_str or "@googlemail.com" in email_str:
        return "Gmail / Google Workspace"
    elif any(d in email_str for d in ["@outlook.", "@hotmail.", "@live.", "@msn."]):
        return "Outlook / Microsoft 365"
    elif "@yahoo." in email_str or "@ymail.com" in email_str:
        return "Yahoo Mail"
    elif any(d in email_str for d in ["@icloud.com", "@me.com", "@mac.com"]):
        return "iCloud Mail"
    elif "@fastmail." in email_str:
        return "Fastmail"
    return "Custom (IMAP / SMTP)"


class EmailConnectionTestWorker(QThread):
    finished_signal = Signal(bool, str)

    def __init__(self, host_imap, port_imap, sec_imap, host_smtp, port_smtp, sec_smtp, username, password, auth_type="password", client_id="", client_secret="", refresh_token="", custom_user="", parent=None):
        super().__init__(parent)
        self.host_imap = str(host_imap).strip()
        self.port_imap = str(port_imap).strip()
        self.sec_imap = str(sec_imap).strip()
        self.host_smtp = str(host_smtp).strip()
        self.port_smtp = str(port_smtp).strip()
        self.sec_smtp = str(sec_smtp).strip()
        self.email_address = str(username).strip()
        self.auth_user = str(custom_user).strip() if str(custom_user).strip() else self.email_address
        self.password = password
        self.auth_type = str(auth_type).strip().lower()
        self.client_id = str(client_id).strip()
        self.client_secret = str(client_secret).strip()
        self.refresh_token = str(refresh_token).strip()

    def run(self):
        if not self.email_address:
            self.finished_signal.emit(False, "Please enter an Email Address first.")
            return

        if not self.host_imap or not self.host_smtp:
            self.finished_signal.emit(False, "IMAP and SMTP server hosts cannot be empty.")
            return

        xoauth2_str_raw = None
        xoauth2_str_b64 = None
        if self.auth_type == "oauth2":
            if not self.client_id or not self.client_secret or not self.refresh_token:
                self.finished_signal.emit(False, "OAuth 2.0 requires Client ID, Client Secret, and Refresh Token.")
                return
            try:
                from core.email_auth import OAuth2TokenManager, build_xoauth2_string
                token_mgr = OAuth2TokenManager()
                ok, access_token_or_err = token_mgr.get_access_token(
                    self.client_id, self.client_secret, self.refresh_token)
                if not ok:
                    self.finished_signal.emit(False, f"OAuth Token Refresh Failed: {access_token_or_err}")
                    return
                xoauth2_str_raw = build_xoauth2_string(self.email_address, access_token_or_err, as_base64=False)
                xoauth2_str_b64 = build_xoauth2_string(self.email_address, access_token_or_err, as_base64=True)
            except Exception as e:
                self.finished_signal.emit(False, f"OAuth Error: {str(e)}")
                return
        else:
            if not self.password:
                self.finished_signal.emit(False, "Please enter a Password or App Password.")
                return

        # 1. Test IMAP
        try:
            port_imap = int(self.port_imap) if self.port_imap else 993
            if self.sec_imap == "SSL/TLS":
                context = ssl.create_default_context()
                imap = imaplib.IMAP4_SSL(self.host_imap, port_imap, ssl_context=context)
            else:
                imap = imaplib.IMAP4(self.host_imap, port_imap)
                if self.sec_imap == "STARTTLS":
                    context = ssl.create_default_context()
                    imap.starttls(ssl_context=context)

            if self.auth_type == "oauth2":
                imap.authenticate("XOAUTH2", lambda x: xoauth2_str_raw)
            else:
                imap.login(self.auth_user, self.password)

            imap.noop()
            try:
                imap.logout()
            except Exception:
                pass
        except Exception as e:
            self.finished_signal.emit(False, f"IMAP Error: {str(e)}")
            return

        # 2. Test SMTP
        try:
            port_smtp = int(self.port_smtp) if self.port_smtp else 465
            if self.sec_smtp == "SSL/TLS":
                context = ssl.create_default_context()
                smtp = smtplib.SMTP_SSL(self.host_smtp, port_smtp, context=context, timeout=10)
            else:
                smtp = smtplib.SMTP(self.host_smtp, port_smtp, timeout=10)
                if self.sec_smtp == "STARTTLS":
                    context = ssl.create_default_context()
                    smtp.starttls(context=context)

            smtp.ehlo()
            if self.auth_type == "oauth2":
                smtp.docmd("AUTH", f"XOAUTH2 {xoauth2_str_b64}")
            else:
                smtp.login(self.auth_user, self.password)

            try:
                smtp.quit()
            except Exception:
                pass
        except Exception as e:
            self.finished_signal.emit(False, f"IMAP connected OK, but SMTP Error: {str(e)}")
            return

        self.finished_signal.emit(True, "IMAP & SMTP connected and authenticated successfully!")


class BackupWorkerThread(QThread):
    progress_changed = Signal(int, int, str)  # current_step, total_steps, message
    backup_completed = Signal(list, list)     # created_paths, errors

    def __init__(self, agent_ids, dest_dir, agent_manager, parent=None):
        super().__init__(parent)
        self.agent_ids = agent_ids
        self.dest_dir = dest_dir
        self.agent_manager = agent_manager
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()

    def run(self):
        from core.backup_manager import create_agent_backup
        created = []
        failed = []
        total = len(self.agent_ids)

        for idx, aid in enumerate(self.agent_ids):
            if self.cancel_event.is_set():
                failed.append("Backup cancelled by user.")
                break

            agent_name = "Agent"
            if self.agent_manager and hasattr(self.agent_manager, 'get_agent_name'):
                agent_name = self.agent_manager.get_agent_name(aid)

            self.progress_changed.emit(idx, total, f"Backing up '{agent_name}' ({idx + 1}/{total})...")

            try:
                def file_cb(fname, f_idx, f_tot):
                    self.progress_changed.emit(idx, total, f"Backing up '{agent_name}': {fname} ({f_idx}/{f_tot})")

                path = create_agent_backup(
                    aid,
                    destination_dir=self.dest_dir,
                    agent_manager=self.agent_manager,
                    progress_callback=file_cb,
                    cancel_event=self.cancel_event
                )
                created.append(path)
            except InterruptedError:
                failed.append(f"{agent_name}: Backup cancelled by user.")
                break
            except Exception as e:
                failed.append(f"{agent_name}: {str(e)}")

        if self.cancel_event.is_set():
            self.progress_changed.emit(total, total, "Backup cancelled.")
        else:
            self.progress_changed.emit(total, total, "Backup process complete!")
        self.backup_completed.emit(created, failed)


class AgentBackupSelectionDialog(QDialog):
    def __init__(self, agent_manager, dest_dir=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Create Agent Backups")
        self.resize(460, 380)
        self.agent_manager = agent_manager
        self.dest_dir = dest_dir or "~/Documents/OpenAmity/Backups"
        self.selected_agent_ids = []
        self.created_backups = []
        self.failed_backups = []
        self.checkboxes = {}
        self.worker_thread = None

        chk_img_css = get_icon_css("checkmark.svg")

        self.setStyleSheet(f"""
            QDialog {{ background-color: {BG_CARD}; color: {TEXT_PRIMARY}; }}
            QLabel {{ color: {TEXT_PRIMARY}; font-size: 14px; background-color: transparent; }}
            QCheckBox {{ color: {TEXT_PRIMARY}; font-size: 14px; spacing: 8px; background-color: transparent; }}
            QCheckBox:hover {{ color: #FFF; }}
            QCheckBox::indicator {{
                width: 18px;
                height: 18px;
                border: 1px solid {BORDER_INPUT};
                border-radius: 4px;
                background-color: {BG_INPUT};
            }}
            QCheckBox::indicator:hover {{
                border-color: #888888;
                background-color: #444444;
            }}
            QCheckBox::indicator:checked {{
                background-color: {PRIMARY_ACCENT_COLOR};
                border-color: {PRIMARY_ACCENT_COLOR};
                {chk_img_css}
            }}
            QPushButton {{ background-color: {BG_BUTTON}; color: {TEXT_PRIMARY}; border: 1px solid #666; border-radius: 5px; padding: 8px 16px; }}
            QPushButton:hover {{ background-color: #555; }}
            QProgressBar {{
                border: 1px solid #555;
                border-radius: 5px;
                text-align: center;
                background-color: #333;
                color: #FFF;
                font-size: 12px;
                font-weight: bold;
                height: 20px;
            }}
            QProgressBar::chunk {{
                background-color: {PRIMARY_ACCENT_COLOR};
                border-radius: 4px;
            }}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        lbl = QLabel("<b>Select which agents to backup:</b>")
        layout.addWidget(lbl)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(f"QScrollArea {{ background-color: #2a2a2a; border: 1px solid #444; border-radius: 5px; }} {MODERN_SCROLLBAR_STYLE}")
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(15, 15, 15, 15)
        scroll_layout.setSpacing(10)

        agent_ids = self.agent_manager.get_all_agents() if self.agent_manager else []
        for aid in agent_ids:
            name = self.agent_manager.get_agent_name(aid)
            uid = self.agent_manager.get_agent_uid(aid)
            cb = QCheckBox(f"{name} ({uid})")
            cb.setChecked(True)
            self.checkboxes[aid] = cb
            scroll_layout.addWidget(cb)

        scroll_layout.addStretch()
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll, 1)

        # Progress Area
        self.progress_container = QWidget()
        progress_layout = QVBoxLayout(self.progress_container)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        progress_layout.setSpacing(6)

        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color: #AAA; font-size: 12px;")
        progress_layout.addWidget(self.lbl_status)

        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        progress_layout.addWidget(self.progress_bar)

        self.progress_container.hide()
        layout.addWidget(self.progress_container)

        # Bottom buttons
        btn_layout = QHBoxLayout()
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)

        self.btn_backup = QPushButton("Backup")
        self.btn_backup.setStyleSheet(
            f"background-color: {PRIMARY_ACCENT_COLOR}; color: #FFF; font-weight: bold; border-radius: 5px; padding: 8px 20px;")
        self.btn_backup.clicked.connect(self.on_start_backup)

        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_cancel)
        btn_layout.addWidget(self.btn_backup)
        layout.addLayout(btn_layout)

    def on_start_backup(self):
        self.selected_agent_ids = [aid for aid, cb in self.checkboxes.items() if cb.isChecked()]
        if not self.selected_agent_ids:
            QMessageBox.warning(self, "No Agents Selected", "Please select at least one agent to backup.")
            return

        for cb in self.checkboxes.values():
            cb.setEnabled(False)
        self.btn_backup.setEnabled(False)
        self.btn_cancel.setText("Cancel Backup")
        self.btn_cancel.setEnabled(True)
        try:
            self.btn_cancel.clicked.disconnect()
        except Exception:
            pass
        self.btn_cancel.clicked.connect(self.on_cancel_backup)

        total = len(self.selected_agent_ids)
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(0)
        self.lbl_status.setText("Initializing backup...")
        self.progress_container.show()

        self.worker_thread = BackupWorkerThread(
            self.selected_agent_ids,
            self.dest_dir,
            self.agent_manager,
            parent=self
        )
        self.worker_thread.progress_changed.connect(self._on_progress_changed)
        self.worker_thread.backup_completed.connect(self._on_backup_completed)
        self.worker_thread.start()

    def on_cancel_backup(self):
        if hasattr(self, 'worker_thread') and self.worker_thread and self.worker_thread.isRunning():
            self.lbl_status.setText("Cancelling backup...")
            self.btn_cancel.setEnabled(False)
            self.worker_thread.cancel()

    def _on_progress_changed(self, current, total, message):
        self.lbl_status.setText(message)
        self.progress_bar.setValue(current)

    def _on_backup_completed(self, created, failed):
        self.created_backups = created
        self.failed_backups = failed

        self.progress_bar.setValue(len(self.selected_agent_ids))
        self.lbl_status.setText("Backup process finished.")

        try:
            self.btn_cancel.clicked.disconnect()
        except Exception:
            pass
        self.btn_cancel.setText("Close")
        self.btn_cancel.clicked.connect(self.accept if created else self.reject)
        self.btn_cancel.setEnabled(True)

        if created:
            msg = f"Successfully created {len(created)} backup(s) in:\n{os.path.expanduser(self.dest_dir)}\n\n"
            msg += "\n".join([f"• {os.path.basename(p)}" for p in created])
            if failed:
                msg += "\n\nErrors / Warnings:\n" + "\n".join(failed)
            QMessageBox.information(self, "Backups Created", msg)
            self.accept()
        else:
            QMessageBox.critical(self, "Backup Failed", "Failed to create backups:\n" + "\n".join(failed))
            for cb in self.checkboxes.values():
                cb.setEnabled(True)
            self.btn_backup.setEnabled(True)
            self.btn_cancel.setText("Cancel")
            try:
                self.btn_cancel.clicked.disconnect()
            except Exception:
                pass
            self.btn_cancel.clicked.connect(self.reject)

    def closeEvent(self, event):
        if hasattr(self, 'worker_thread') and self.worker_thread and self.worker_thread.isRunning():
            reply = QMessageBox.question(
                self,
                "Cancel Backup?",
                "A backup is currently in progress. Would you like to cancel it and close?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self.worker_thread.cancel()
                self.worker_thread.wait(2000)
                event.accept()
            else:
                event.ignore()
            return
        super().closeEvent(event)


BackupProgressDialog = AgentBackupSelectionDialog


class FocusOutFilter(QObject):
    def __init__(self, callback, parent=None):
        super().__init__(parent)
        self.callback = callback

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.FocusOut:
            self.callback()
        return super().eventFilter(obj, event)


class PresetCardWidget(QFrame):
    clicked = Signal(str)

    def __init__(self, preset: dict, parent=None):
        super().__init__(parent)
        self.preset_id = preset["id"]
        self.is_selected = False
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setObjectName("presetCard")
        self.setMinimumHeight(155)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        # Top row: Icon + Name + Archetype + Selected Badge
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        name_lbl = QLabel(f"{preset.get('icon', '')} <b>{preset.get('name', '')}</b>")
        name_lbl.setStyleSheet("font-size: 16px; color: #FFF; font-weight: bold; background-color: transparent;")
        top_row.addWidget(name_lbl)

        archetype_lbl = QLabel(f"— {preset.get('archetype', '')}")
        archetype_lbl.setStyleSheet("font-size: 13px; color: #BBB; background-color: transparent;")
        top_row.addWidget(archetype_lbl, 1)

        self.badge = QLabel("✓ Selected")
        self.badge.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.badge.setStyleSheet(
            "background-color: #1b3820; "
            "border: 1px solid #2e7d32; "
            "color: #81c784; "
            "border-radius: 4px; "
            "padding: 2px 8px; "
            "font-weight: bold; "
            "font-size: 12px;"
        )
        sp = self.badge.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        self.badge.setSizePolicy(sp)
        self.badge.setVisible(False)
        top_row.addWidget(self.badge)

        layout.addLayout(top_row)

        # Tagline / Description
        tagline_lbl = QLabel(preset.get("tagline", ""))
        tagline_lbl.setWordWrap(True)
        tagline_lbl.setStyleSheet("font-size: 13px; color: #AAA; background-color: transparent; line-height: 1.4;")
        layout.addWidget(tagline_lbl)

        # Badges row
        badge_row = QHBoxLayout()
        badge_row.setSpacing(8)

        focus_badge = QLabel(f"🎯 {preset.get('focus_badge', '')}")
        focus_badge.setStyleSheet(
            f"background-color: #2a2a2a; color: {SECONDARY_ACCENT_COLOR}; font-size: 11px; padding: 3px 8px; border-radius: 4px; border: 1px solid #444;"
        )
        badge_row.addWidget(focus_badge)

        voice_badge = QLabel(f"🎙️ {preset.get('voice_badge', '')}")
        voice_badge.setStyleSheet(
            "background-color: #2a2a2a; color: #BBB; font-size: 11px; padding: 3px 8px; border-radius: 4px; border: 1px solid #444;"
        )
        badge_row.addWidget(voice_badge)
        badge_row.addStretch()

        layout.addLayout(badge_row)
        self._update_appearance()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.preset_id)
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.clicked.emit(self.preset_id)
            event.accept()
        else:
            super().keyPressEvent(event)

    def set_selected(self, selected: bool):
        self.is_selected = selected
        self.badge.setVisible(selected)
        self._update_appearance()

    def _update_appearance(self):
        if self.is_selected:
            self.setStyleSheet(f"""
                QFrame#presetCard {{
                    background-color: {BG_CARD};
                    border: 1px solid #2e7d32;
                    border-radius: 8px;
                }}
                QFrame#presetCard:hover {{
                    background-color: #2c2c2c;
                    border: 1px solid #2e7d32;
                }}
            """)
        else:
            self.setStyleSheet(f"""
                QFrame#presetCard {{
                    background-color: {BG_CARD};
                    border: 1px solid {BORDER_COLOR};
                    border-radius: 8px;
                }}
                QFrame#presetCard:hover {{
                    background-color: #2c2c2c;
                    border: 1px solid #4a4a4a;
                }}
            """)


class AccordionHeaderWidget(QWidget):
    clicked = Signal()

    def __init__(self, title: str, parent=None, badge_text: str = "✓ Selected"):
        super().__init__(parent)
        self.setObjectName("settingsAccordionHeader")
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.chevron = QLabel("▶")
        self.chevron.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.chevron.setStyleSheet(
            "color: #888888; font-size: 11px; font-weight: bold; background-color: transparent;"
        )
        layout.addWidget(self.chevron)

        self.title_label = QLabel(title)
        self.title_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.title_label.setStyleSheet(
            "font-size: 15px; font-weight: bold; color: #CCCCCC; background-color: transparent;"
        )
        layout.addWidget(self.title_label)

        layout.addStretch()

        self.badge = QLabel(badge_text)
        self.badge.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.badge.setStyleSheet(
            "background-color: #1b3820; "
            "border: 1px solid #2e7d32; "
            "color: #81c784; "
            "border-radius: 4px; "
            "padding: 2px 8px; "
            "font-weight: bold; "
            "font-size: 12px;"
        )
        self.badge.setVisible(False)
        layout.addWidget(self.badge)

    def set_expanded(self, expanded: bool):
        self.chevron.setText("▼" if expanded else "▶")
        self.chevron.setStyleSheet(
            "color: #CCCCCC; font-size: 11px; font-weight: bold; background-color: transparent;"
            if expanded else
            "color: #888888; font-size: 11px; font-weight: bold; background-color: transparent;"
        )
        self.title_label.setStyleSheet(
            "font-size: 15px; font-weight: bold; color: #FFFFFF; background-color: transparent;"
            if expanded else
            "font-size: 15px; font-weight: bold; color: #CCCCCC; background-color: transparent;"
        )
        self.badge.setVisible(expanded)
        self.setCursor(Qt.ArrowCursor if expanded else Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
            event.accept()
        else:
            super().mousePressEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.clicked.emit()
            event.accept()
        else:
            super().keyPressEvent(event)


class AccordionCard(QFrame):
    clicked = Signal()

    def __init__(self, card_id: str, title: str, parent=None, badge_text: str = "✓ Selected"):
        super().__init__(parent)
        self.card_id = card_id
        self.provider_id = card_id
        self.title_text = title
        self._is_expanded = False
        self.setObjectName("settingsCard")

        self.outer_layout = QVBoxLayout(self)
        self.outer_layout.setContentsMargins(15, 10, 15, 10)
        self.outer_layout.setSpacing(10)

        # Header Row (Always visible as a single line)
        self.header_widget = AccordionHeaderWidget(title, self, badge_text=badge_text)
        self.header_widget.clicked.connect(self._on_header_clicked)
        self.outer_layout.addWidget(self.header_widget)

        # Body Container (Holds guides, inputs, model controls; hidden when collapsed)
        self.body_widget = QWidget(self)
        self.body_widget.setObjectName("settingsCardBody")
        self.body_layout = QVBoxLayout(self.body_widget)
        self.body_layout.setContentsMargins(0, 5, 0, 0)
        self.body_layout.setSpacing(10)
        self.outer_layout.addWidget(self.body_widget)

        self.set_expanded(False)

    @property
    def is_expanded(self) -> bool:
        return self._is_expanded

    def _on_header_clicked(self):
        self.clicked.emit()

    def set_expanded(self, expanded: bool):
        self._is_expanded = expanded
        self.header_widget.set_expanded(expanded)
        self.body_widget.setVisible(expanded)

        if expanded:
            self.outer_layout.setContentsMargins(15, 14, 15, 15)
            self.setProperty("cardState", "selected")
            self.setCursor(Qt.ArrowCursor)
            self.setToolTip("")
        else:
            self.outer_layout.setContentsMargins(15, 10, 15, 10)
            self.setProperty("cardState", "collapsed")
            self.setCursor(Qt.PointingHandCursor)
            self.setToolTip(f"Click to select {self.title_text}")

        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            if not self._is_expanded:
                self.clicked.emit()
                event.accept()
                return
            pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
            if self.header_widget.geometry().contains(pos):
                self.clicked.emit()
                event.accept()
                return
        super().mousePressEvent(event)


class ProviderAccordionCard(AccordionCard):
    """Accordion card representing an AI model provider configuration."""

    def __init__(self, provider_id: str, title: str, parent=None):
        super().__init__(card_id=provider_id, title=title, parent=parent)


class VoiceAccordionCard(AccordionCard):
    """Accordion card representing a TTS voice engine configuration."""

    def __init__(self, voice_provider_id: str, title: str, parent=None):
        super().__init__(card_id=voice_provider_id, title=title, parent=parent)


class SocialAccordionCard(AccordionCard):
    """Accordion card representing a toggleable social account configuration."""

    def __init__(self, tool_id: str, title: str, parent=None):
        super().__init__(card_id=tool_id, title=title, parent=parent, badge_text="✓ Active")
        self.checkbox = QCheckBox(title, self)
        self.checkbox.setVisible(False)
        self.checkbox.setChecked(False)
        self.checkbox.toggled.connect(self._on_checkbox_toggled)
        self.clicked.connect(self.toggle)

    def toggle(self):
        self.checkbox.setChecked(not self.checkbox.isChecked())

    def _on_checkbox_toggled(self, checked: bool):
        if self._is_expanded != checked:
            self.set_expanded(checked)

    def set_expanded(self, expanded: bool):
        super().set_expanded(expanded)
        self.header_widget.setCursor(Qt.PointingHandCursor)
        if hasattr(self, "checkbox") and self.checkbox.isChecked() != expanded:
            self.checkbox.setChecked(expanded)
        if expanded:
            self.header_widget.setToolTip(f"Click to deactivate and collapse {self.title_text}")
        else:
            self.setToolTip(f"Click to activate {self.title_text}")
            self.header_widget.setToolTip(f"Click to activate {self.title_text}")


class MediaAccordionCard(AccordionCard):
    """Accordion card representing an image/media provider configuration with zero-or-one selection."""

    def __init__(self, media_provider_id: str, title: str, parent=None):
        super().__init__(card_id=media_provider_id, title=title, parent=parent, badge_text="✓ Selected")

    def set_expanded(self, expanded: bool):
        super().set_expanded(expanded)
        self.header_widget.setCursor(Qt.PointingHandCursor)
        if expanded:
            self.header_widget.setToolTip(f"Click header to deselect {self.title_text}")
        else:
            self.setToolTip(f"Click to select {self.title_text}")
            self.header_widget.setToolTip(f"Click to select {self.title_text}")


class SettingsPanelWidget(QWidget):
    close_requested = Signal()
    wizard_finished = Signal()
    wizard_cancelled = Signal()
    settings_saved = Signal()
    oauth_finished = Signal(bool, str, str)
    agent_restored = Signal(str, bool)
    whatsapp_status_updated = Signal(str, str)
    sample_synth_ready = Signal(str)
    sample_synth_failed = Signal()
    openrouter_models_fetched = Signal(object, object)
    provider_models_fetched = Signal(str, object, object)
    openrouter_image_models_fetched = Signal(object, object)
    gemini_image_models_fetched = Signal(object, object)
    gemini_voice_models_fetched = Signal(object, object)
    piper_voice_models_fetched = Signal(object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.wizard_mode = False
        self.wizard_cancel_allowed = False
        self.oauth_finished.connect(self._handle_oauth_result)
        self.whatsapp_status_updated.connect(self._on_whatsapp_status_updated)
        self.sample_synth_ready.connect(self._play_temp_sample_file)
        self.sample_synth_failed.connect(self._reset_play_sample_btn)
        self.openrouter_models_fetched.connect(self._on_openrouter_models_fetched)
        self.provider_models_fetched.connect(self._on_provider_models_fetched)
        self.openrouter_image_models_fetched.connect(self._on_openrouter_image_models_fetched)
        self.gemini_image_models_fetched.connect(self._on_gemini_image_models_fetched)
        self.gemini_voice_models_fetched.connect(self._on_gemini_voice_models_fetched)
        self.piper_voice_models_fetched.connect(self._on_piper_voice_models_fetched)
        self._openrouter_models_list = self._load_cached_openrouter_models()
        self._openrouter_powerful_models_list = list(self._openrouter_models_list)
        self._openrouter_light_models_list = list(self._openrouter_models_list)
        self._openrouter_image_models_list = self._load_cached_openrouter_image_models()
        self._temp_sample_files = []
        self._whatsapp_polling = False
        self.current_section_index = 0
        self.settings = None
        self.config = ConfigManager()
        self.agent_manager = None
        self._is_loading = False

        self.save_buttons = []
        self.close_buttons = []
        self.back_buttons = []
        self.cancel_buttons = []
        self.preset_cards = {}
        self.voice_cards = {}
        self.media_cards = {}
        self.social_cards = {}
        self.selected_preset_id = "amy"
        self.selected_media_provider = ""
        self._last_synced_gemini_voice_key = ""
        self._last_synced_gemini_key = ""
        self._last_synced_openrouter_key = ""

        self.whatsapp_timer = QTimer(self)
        self.whatsapp_timer.timeout.connect(self.poll_whatsapp_status)
        self.whatsapp_timer.start(2000)

        self.init_ui()
        self.load_system_config()

    def _on_whatsapp_status_updated(self, status: str, payload: str):
        if not hasattr(self, 'ui_qr_code') or self.ui_qr_code is None:
            return
        if status == "disabled":
            self.ui_qr_code.setText("[WhatsApp Disabled]")
            self.ui_qr_code.setPixmap(QPixmap())
        elif status == "ready":
            self.ui_qr_code.setPixmap(QPixmap())
            self.ui_qr_code.setText("✓ WhatsApp Authenticated")
        elif status == "qr":
            try:
                qr_img = qrcode.make(payload)
                buf = io.BytesIO()
                qr_img.save(buf, format="PNG")
                img = QImage.fromData(buf.getvalue())
                pixmap = QPixmap.fromImage(img)
                self.ui_qr_code.setPixmap(
                    pixmap.scaled(200, 200, Qt.KeepAspectRatio))
            except Exception:
                self.ui_qr_code.setPixmap(QPixmap())
                self.ui_qr_code.setText("[Error Rendering QR]")
        elif status == "downloading":
            self.ui_qr_code.setPixmap(QPixmap())
            self.ui_qr_code.setText("[Downloading WhatsApp\nBrowser Engine...]")
        elif status == "waiting":
            self.ui_qr_code.setPixmap(QPixmap())
            self.ui_qr_code.setText("[Waiting for QR...]")
        elif status == "autostart":
            # WS7-06: Mutate settings & reload skills strictly on the Qt main thread
            try:
                from core.whatsapp_daemon import WhatsAppDaemon
                aid = payload or (self.settings.agent_id if hasattr(self, "settings") and self.settings else None)
                if self.agent_manager and aid:
                    orch = self.agent_manager.get_orchestrator(aid)
                    if orch and hasattr(orch, "cerebrum") and "WhatsApp" not in orch.cerebrum.tools:
                        if self.settings:
                            self.settings.set("core.tools.whatsapp", True)
                        orch.cerebrum.reload_skills()
                    daemon = WhatsAppDaemon.get_instance(aid)
                    if daemon and getattr(daemon, "is_downloading_chrome", False):
                        self.ui_qr_code.setPixmap(QPixmap())
                        self.ui_qr_code.setText("[Downloading WhatsApp\nBrowser Engine...]")
                        return
                self.ui_qr_code.setPixmap(QPixmap())
                self.ui_qr_code.setText("[Waiting for QR...]")
            except Exception:
                self.ui_qr_code.setPixmap(QPixmap())
                self.ui_qr_code.setText("[WhatsApp Bridge Not Running]")
        elif status == "offline":
            self.ui_qr_code.setPixmap(QPixmap())
            self.ui_qr_code.setText("[WhatsApp Bridge Not Running]")

    def poll_whatsapp_status(self):
        # Only poll if the current tab is Social Accounts (index 6)
        if self.stack.currentIndex() != 6:
            return

        if not hasattr(self, 'ui_use_whatsapp') or not self.ui_use_whatsapp.isChecked():
            self._on_whatsapp_status_updated("disabled", "")
            return

        if getattr(self, '_whatsapp_polling', False):
            return

        self._whatsapp_polling = True
        agent_id = self.settings.agent_id if hasattr(self, 'settings') and self.settings else None

        def _worker():
            try:
                from core.whatsapp_daemon import WhatsAppDaemon
                daemon = WhatsAppDaemon.get_instance(agent_id)
                if daemon and getattr(daemon, "is_downloading_chrome", False):
                    self.whatsapp_status_updated.emit("downloading", "")
                    return

                port = WhatsAppDaemon.get_port_for_agent(agent_id)
                headers = WhatsAppDaemon.get_auth_headers(agent_id)
                res = requests.get(
                    f"http://localhost:{port}/status",
                    headers=headers,
                    timeout=1,
                )
                if res.status_code == 200:
                    data = res.json()
                    if data.get("ready"):
                        self.whatsapp_status_updated.emit("ready", "")
                    elif data.get("qr"):
                        self.whatsapp_status_updated.emit("qr", data["qr"])
                    else:
                        self.whatsapp_status_updated.emit("waiting", "")
                else:
                    self.whatsapp_status_updated.emit("offline", "")
            except Exception:
                # If the user just toggled WhatsApp on in the Social Accounts panel and the bridge
                # hasn't been started yet, auto-start it via the agent's orchestrator so the QR code appears.
                try:
                    if self.agent_manager and agent_id:
                        orch = self.agent_manager.get_orchestrator(agent_id)
                        if orch and hasattr(orch, "cerebrum") and "WhatsApp" not in orch.cerebrum.tools:
                            # WS7-06: Defer settings mutation & reload_skills() to the Qt main thread
                            self.whatsapp_status_updated.emit("autostart", str(agent_id))
                            return
                except Exception:
                    pass
                self.whatsapp_status_updated.emit("offline", "")
            finally:
                self._whatsapp_polling = False

        threading.Thread(target=_worker, daemon=True).start()

    check_whatsapp_status = poll_whatsapp_status

    def init_ui(self):
        chk_img_css = get_icon_css("checkmark.svg")
        radio_img_css = get_icon_css("radio_dot.svg")

        self.setStyleSheet(f"""
            QWidget {{
                background-color: {BG_DARK};
                color: {TEXT_PRIMARY};
                font-size: 14px;
            }}
            QFrame#settingsCard {{
                background-color: {BG_CARD};
                border: 1px solid {BORDER_COLOR};
                border-radius: 8px;
            }}
            QFrame#settingsCard[cardState="disabled"] {{
                background-color: {BG_CARD_DISABLED};
                border: 1px solid {BORDER_COLOR_DISABLED};
            }}
            QFrame#settingsCard[cardState="selected"] {{
                background-color: {BG_CARD};
                border: 1px solid #2e7d32;
            }}
            QFrame#settingsCard[cardState="collapsed"] {{
                background-color: #202020;
                border: 1px solid #333333;
            }}
            QFrame#settingsCard[cardState="collapsed"]:hover {{
                background-color: #272727;
                border: 1px solid #4a4a4a;
            }}
            QWidget#settingsAccordionHeader {{
                background-color: transparent;
            }}
            QWidget#settingsCardBody, QWidget#settingsSubContainer {{
                background-color: transparent;
            }}
            QLineEdit, QTextEdit, QListWidget, QComboBox, QSpinBox {{
                background-color: {BG_INPUT};
                color: #FFF;
                border: 1px solid {BORDER_INPUT};
                border-radius: 5px;
                padding: 7px 10px;
            }}
            QLineEdit:focus, QTextEdit:focus, QComboBox:focus, QSpinBox:focus, QListWidget:focus {{
                border: 1px solid {PRIMARY_ACCENT_COLOR};
                background-color: {BG_INPUT_FOCUS};
            }}
            QListWidget::item {{
                padding: 5px 8px;
                border-radius: 3px;
                color: {TEXT_PRIMARY};
            }}
            QListWidget::item:hover {{
                background-color: rgba(255, 255, 255, 0.08);
            }}
            QListWidget::item:selected {{
                background-color: {PRIMARY_ACCENT_COLOR};
                color: #FFFFFF;
            }}
            QPushButton {{
                background-color: {BG_BUTTON};
                color: #FFF;
                border: 1px solid {BORDER_BUTTON};
                border-radius: 5px;
                padding: 8px 14px;
            }}
            QPushButton:hover {{
                background-color: {BG_BUTTON_HOVER};
                border-color: #888;
            }}
            QPushButton:pressed {{
                background-color: {BG_BUTTON_PRESSED};
            }}
            QPushButton#settingsCloseBtn {{
                background-color: transparent;
                color: #AAA;
                border: none;
                font-size: 18px;
                font-weight: bold;
                padding: 0px;
                margin: 0px;
                border-radius: 15px;
            }}
            QPushButton#settingsCloseBtn:hover {{
                color: #FFF;
                background-color: #383838;
            }}
            QPushButton#iconBtn {{
                padding: 0px;
                font-size: 16px;
            }}
            QLabel {{
                color: {TEXT_SECONDARY};
                background-color: transparent;
            }}
            QCheckBox {{
                color: {TEXT_PRIMARY};
                spacing: 8px;
                background-color: transparent;
            }}
            QCheckBox:hover {{
                color: #FFF;
            }}
            QCheckBox::indicator {{
                width: 18px;
                height: 18px;
                border: 1px solid {BORDER_INPUT};
                border-radius: 4px;
                background-color: {BG_INPUT};
            }}
            QCheckBox::indicator:hover {{
                border-color: #888888;
                background-color: #444444;
            }}
            QCheckBox::indicator:checked {{
                background-color: {PRIMARY_ACCENT_COLOR};
                border-color: {PRIMARY_ACCENT_COLOR};
                {chk_img_css}
            }}
            QCheckBox::indicator:checked:hover {{
                background-color: #b52e28;
                border-color: #b52e28;
            }}
            QCheckBox::indicator:disabled {{
                border-color: {BORDER_COLOR_DISABLED};
                background-color: #222222;
            }}
            QCheckBox:disabled {{
                color: {TEXT_DISABLED};
            }}
            QRadioButton {{
                color: {TEXT_PRIMARY};
                spacing: 8px;
                background-color: transparent;
            }}
            QRadioButton:hover {{
                color: #FFF;
            }}
            QRadioButton::indicator {{
                width: 16px;
                height: 16px;
                border: 1px solid {BORDER_INPUT};
                border-radius: 9px;
                background-color: {BG_INPUT};
            }}
            QRadioButton::indicator:hover {{
                border-color: #888888;
                background-color: #444444;
            }}
            QRadioButton::indicator:checked {{
                background-color: {PRIMARY_ACCENT_COLOR};
                border-color: {PRIMARY_ACCENT_COLOR};
                {radio_img_css}
            }}
            QRadioButton::indicator:disabled {{
                border-color: {BORDER_COLOR_DISABLED};
                background-color: #222222;
            }}
            QRadioButton:disabled {{
                color: {TEXT_DISABLED};
            }}
            QScrollArea, QScrollArea > QWidget > QWidget {{
                background-color: transparent;
                border: none;
            }}
            QComboBox QAbstractItemView {{
                background-color: #303030;
                color: #FFF;
                selection-background-color: #4a4a4a;
                border: 1px solid #555;
                max-height: 650px;
            }}
            QComboBoxPrivateScroller {{
                height: 0px;
                min-height: 0px;
                max-height: 0px;
                width: 0px;
                border: none;
                background: transparent;
            }}
            {MODERN_SCROLLBAR_STYLE}
        """)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Content Area
        self.stack = QStackedWidget()
        main_layout.addWidget(self.stack, 1)

        # Build Panels
        self.build_agent_presets()
        self.build_cognitive_provider()
        self.build_basic_agent_settings()
        self.build_agent_values_goals()
        self.build_agent_voice()
        self.build_media_provider()
        self.build_social_accounts()
        self.build_other_agent_settings()
        self.build_system_settings()

        # Disable mouse scroll on input controls so mouse wheel scrolls page only
        self.disable_scroll_wheel_recursively(self)

        # Select initial default preset
        self.select_preset(self.selected_preset_id, populate_ui=True)

    def configure_combobox(self, combo):
        """Ensures combobox popups display ~25 items max and use modern minimal scrollbars without hover-scroll buttons."""
        if not combo:
            return
        combo.setMaxVisibleItems(25)
        if combo.view():
            combo.view().setMaximumHeight(650)
            combo.view().setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            combo.view().setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            if combo.view().verticalScrollBar():
                combo.view().verticalScrollBar().setStyleSheet(MODERN_SCROLLBAR_STYLE)
            if combo.view().horizontalScrollBar():
                combo.view().horizontalScrollBar().setStyleSheet(MODERN_SCROLLBAR_STYLE)

    def disable_scroll_wheel_recursively(self, widget):
        from PySide6.QtWidgets import QComboBox, QSpinBox, QSlider
        for w_type in (QComboBox, QSpinBox, QSlider):
            for child in widget.findChildren(w_type):
                child.wheelEvent = lambda event: event.ignore()
                child.setFocusPolicy(Qt.StrongFocus)
                if isinstance(child, QComboBox):
                    self.configure_combobox(child)

    def create_panel_container(self, title):
        container = QWidget()
        container.setObjectName("settingsPanelContainer")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(30, 20, 30, 20)
        layout.setSpacing(15)

        header_layout = QHBoxLayout()
        lbl = QLabel(title)
        lbl.setStyleSheet(
            "font-size: 22px; font-weight: bold; color: #FFF; margin-bottom: 10px; background-color: transparent;")
        header_layout.addWidget(lbl)
        header_layout.addStretch()

        close_btn = QPushButton("✕")
        close_btn.setObjectName("settingsCloseBtn")
        close_btn.setFixedSize(30, 30)
        close_btn.setCursor(Qt.PointingHandCursor)
        close_btn.clicked.connect(self.request_close)
        header_layout.addWidget(close_btn)
        self.close_buttons.append(close_btn)
        layout.addLayout(header_layout)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setAlignment(Qt.AlignTop)
        scroll.setWidget(scroll_content)

        layout.addWidget(scroll, 1)

        btn_layout = QHBoxLayout()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("settingsCancelBtn")
        cancel_btn.setMinimumWidth(100)
        cancel_btn.clicked.connect(self.on_cancel_clicked)
        cancel_btn.setVisible(False)
        btn_layout.addWidget(cancel_btn)

        back_btn = QPushButton("Back")
        back_btn.setObjectName("settingsBackBtn")
        back_btn.setMinimumWidth(100)
        back_btn.clicked.connect(self.on_back_clicked)
        back_btn.setVisible(False)
        btn_layout.addWidget(back_btn)

        btn_layout.addStretch()
        save_btn = QPushButton("Save")
        save_btn.setMinimumWidth(100)
        save_btn.clicked.connect(self.on_save_clicked)
        btn_layout.addWidget(save_btn)
        layout.addLayout(btn_layout)

        self.cancel_buttons.append(cancel_btn)
        self.back_buttons.append(back_btn)
        self.save_buttons.append(save_btn)

        return container, scroll_layout, save_btn

    def create_card_container(self):
        card = QFrame()
        card.setObjectName("settingsCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(10)
        return card, layout

    def create_toggleable_card_container(self, title, is_checked=False):
        clean_title = str(title).replace("<b>", "").replace("</b>", "")
        tool_id = clean_title.lower().split()[0]
        card = SocialAccordionCard(tool_id, clean_title, self)
        card.checkbox.setChecked(is_checked)
        return card, card.body_layout, card.checkbox

    def build_agent_presets(self):
        panel, layout, _ = self.create_panel_container("Agent Presets")

        guide = QLabel(
            "Select an agent preset archetype to begin. Selecting a preset pre-populates your agent's "
            "name, personality, core values, aspirations, and voice profile. You can customize "
            "any of these settings in the following wizard steps."
        )
        guide.setWordWrap(True)
        guide.setStyleSheet("color: #AAA; font-size: 13px; line-height: 1.4; margin-bottom: 10px; background-color: transparent;")
        layout.addWidget(guide)
        layout.setSpacing(14)
        self.preset_cards = {}
        presets = list_presets()
        for p in presets:
            card = PresetCardWidget(p)
            card.clicked.connect(self.select_preset)
            self.preset_cards[p["id"]] = card
            layout.addWidget(card)

        self.stack.addWidget(panel)

    def select_preset(self, preset_id: str, populate_ui: bool = True):
        clean_id = preset_id.lower()
        if clean_id not in AGENT_PRESETS:
            clean_id = "amy"
        self.selected_preset_id = clean_id

        for pid, card in self.preset_cards.items():
            card.set_selected(pid == self.selected_preset_id)

        if populate_ui:
            self.apply_preset_to_ui(self.selected_preset_id)

    def apply_preset_to_ui(self, preset_id: str):
        preset = get_preset(preset_id)
        if not preset:
            return

        # Basic Agent Settings
        if hasattr(self, 'ui_agent_name'):
            self.ui_agent_name.setText(preset.get("name", ""))
        if hasattr(self, 'ui_gender'):
            idx = self.ui_gender.findText(preset.get("gender", "Female"))
            if idx >= 0:
                self.ui_gender.setCurrentIndex(idx)
        if hasattr(self, 'ui_archetype'):
            self.ui_archetype.setText(preset.get("archetype", ""))
        if hasattr(self, 'ui_base_personality'):
            self.ui_base_personality.setPlainText(preset.get("base_personality", ""))

        # Values & Aspirations (legacy preset key 'overarching_goals' and attribute 'ui_overarching_goals' retained for backward compatibility)
        if hasattr(self, 'ui_core_values'):
            self.ui_core_values.set_items(preset.get("core_values", []))
        if hasattr(self, 'ui_overarching_goals'):
            self.ui_overarching_goals.set_items(preset.get("overarching_goals", []))

        # Voice Settings
        voice = preset.get("voice", {})
        if hasattr(self, 'ui_fallback_voice'):
            self.ui_fallback_voice.setText(voice.get("piper_model", "en_GB-cori-high"))

        if hasattr(self, 'ui_tts_gender'):
            g_idx = self.ui_tts_gender.findText(voice.get("gemini_gender", "Female"))
            if g_idx >= 0:
                self.ui_tts_gender.setCurrentIndex(g_idx)

        if hasattr(self, 'ui_tts_age'):
            age_str = voice.get("gemini_age", "")
            for i in range(self.ui_tts_age.count()):
                if age_str.lower() in self.ui_tts_age.itemText(i).lower():
                    self.ui_tts_age.setCurrentIndex(i)
                    break

        if hasattr(self, 'ui_tts_accent'):
            acc_str = voice.get("gemini_accent", "")
            a_idx = self.ui_tts_accent.findText(acc_str)
            if a_idx >= 0:
                self.ui_tts_accent.setCurrentIndex(a_idx)
                if hasattr(self, 'ui_tts_custom_accent'):
                    self.ui_tts_custom_accent.setText("")
                    self.ui_tts_custom_accent.setVisible(False)

        if hasattr(self, 'ui_tts_style'):
            style_str = voice.get("gemini_style", "")
            s_idx = self.ui_tts_style.findText(style_str)
            if s_idx >= 0:
                self.ui_tts_style.setCurrentIndex(s_idx)
                if hasattr(self, 'ui_tts_custom_style'):
                    self.ui_tts_custom_style.setText("")
                    self.ui_tts_custom_style.setVisible(False)

        if hasattr(self, 'ui_voice_prompt'):
            self.ui_voice_prompt.setPlainText(voice.get("gemini_prompt_profile", ""))

        if hasattr(self, 'ui_voice'):
            self.ui_voice.setText(voice.get("gemini_model_name", "Sulafat"))

        if hasattr(self, 'ui_tts_base_voice'):
            for i in range(self.ui_tts_base_voice.count()):
                if self.ui_tts_base_voice.itemData(i) == "auto":
                    self.ui_tts_base_voice.setCurrentIndex(i)
                    break
        if hasattr(self, 'ui_tts_custom_voice_id'):
            self.ui_tts_custom_voice_id.setText("")
            self.ui_tts_custom_voice_id.setVisible(False)

        # Other Agent Settings
        if hasattr(self, 'ui_agency_limit'):
            limit = preset.get("token_usage_limit", preset.get("cognitive_budget", 400000))
            self.ui_agency_limit.setValue(limit)
            if hasattr(self, 'ui_agency_limit_val'):
                self.ui_agency_limit_val.setText(f"{limit:,} tokens")

        if hasattr(self, 'ui_max_memories'):
            self.ui_max_memories.setValue(preset.get("max_memories", 24))

        if hasattr(self, 'ui_low_token_mode'):
            self.ui_low_token_mode.setChecked(preset.get("low_token_mode", False))

        if self.settings:
            self.settings.set("core.agent.preset", preset_id)

    def build_basic_agent_settings(self):
        panel, layout, _ = self.create_panel_container("Basic Agent Settings")

        layout.addWidget(QLabel("Agent's Name:"))
        self.ui_agent_name = QLineEdit()
        layout.addWidget(self.ui_agent_name)

        layout.addWidget(QLabel("Agent's Gender:"))
        self.ui_gender = QComboBox()
        self.ui_gender.addItems(["Female", "Male", "Nonbinary"])
        layout.addWidget(self.ui_gender)

        layout.addWidget(QLabel("Agent's Archetype:"))
        self.ui_archetype = QLineEdit()
        layout.addWidget(self.ui_archetype)
        layout.addWidget(self.create_tip(
            "e.g. Researcher, Concierge, Knowledge Shepherd, Scrum Master, Systems Architect, Critic, etc."))

        layout.addWidget(QLabel("Base Personality:"))
        self.ui_base_personality = QTextEdit()
        self.ui_base_personality.setFixedHeight(120)
        layout.addWidget(self.ui_base_personality)
        layout.addWidget(self.create_tip(
            "The base personality must be written in the first person because the agent will read it as if they wrote it themselves. This helps with subjectivity."))

        self.stack.addWidget(panel)

    def build_agent_values_goals(self):
        panel, main_layout, _ = self.create_panel_container(
            "Agent Values and Aspirations")

        # 1. Core Values Card
        card_values, layout_values = self.create_card_container()

        self.lbl_values_header = QLabel("<b>Core Values</b>")
        self.lbl_values_header.setStyleSheet(
            "background-color: transparent; font-size: 16px;")
        layout_values.addWidget(self.lbl_values_header)

        guide_values = QLabel(
            "The foundational moral and behavioral principles guiding your agent's tone, ethics, and judgment.<br>"
            "<i>Recommended: 3–5 core values for optimal prompt focus and adherence.</i>")
        guide_values.setTextFormat(Qt.RichText)
        guide_values.setWordWrap(True)
        guide_values.setStyleSheet(
            "background-color: transparent; color: #AAA; font-size: 13px;")
        layout_values.addWidget(guide_values)

        self.ui_core_values = EditableItemListWidget(
            add_button_text="+ Add Value",
            placeholder_text="e.g. Inclusivity (Actively seek out quiet voices and ensure low-friction connection)",
            empty_message="No core values defined yet. Click '+ Add Value' below to add one.")
        layout_values.addWidget(self.ui_core_values)
        main_layout.addWidget(card_values)

        main_layout.addSpacing(10)

        # 2. Aspirations Card (persisted under legacy 'core.agent.overarching-goals' key for backward compatibility)
        card_goals, layout_goals = self.create_card_container()

        self.lbl_goals_header = QLabel("<b>Aspirations</b>")
        self.lbl_goals_header.setStyleSheet(
            "background-color: transparent; font-size: 16px;")
        layout_goals.addWidget(self.lbl_goals_header)

        guide_goals = QLabel(
            "The persistent long-term missions and guiding aspirations your agent proactively strives toward.<br>"
            "<i>Recommended: 2–4 aspirations for sustained agency across conversations and autonomy pulses.</i>")
        guide_goals.setTextFormat(Qt.RichText)
        guide_goals.setWordWrap(True)
        guide_goals.setStyleSheet(
            "background-color: transparent; color: #AAA; font-size: 13px;")
        layout_goals.addWidget(guide_goals)

        self.ui_overarching_goals = EditableItemListWidget(
            add_button_text="+ Add Aspiration",
            placeholder_text="e.g. Eradicate Communication Silos (Proactively bridge gaps between isolated groups)",
            empty_message="No aspirations defined yet. Click '+ Add Aspiration' below to add one.")
        layout_goals.addWidget(self.ui_overarching_goals)
        main_layout.addWidget(card_goals)

        # Connect dynamic count updates to headers
        def update_values_header(count):
            self.lbl_values_header.setText(
                f"<b>Core Values</b> <span style='color: #888; font-size: 14px;'>({count})</span>")

        def update_goals_header(count):
            self.lbl_goals_header.setText(
                f"<b>Aspirations</b> <span style='color: #888; font-size: 14px;'>({count})</span>")

        self.ui_core_values.count_changed.connect(update_values_header)
        self.ui_overarching_goals.count_changed.connect(update_goals_header)
        self.stack.addWidget(panel)

    def build_agent_voice(self):
        panel, main_layout, _ = self.create_panel_container("Agent Voice")

        # Compatibility radio buttons (kept hidden from layout, grouped for exclusivity)
        self.ui_use_piper_tts = QRadioButton("Use Piper TTS (Local)", self)
        self.ui_use_gemini_tts = QRadioButton("Use Gemini TTS (Cloud)", self)
        self.ui_use_piper_tts.setVisible(False)
        self.ui_use_gemini_tts.setVisible(False)

        self.tts_button_group = QButtonGroup(self)
        self.tts_button_group.addButton(self.ui_use_piper_tts)
        self.tts_button_group.addButton(self.ui_use_gemini_tts)

        self.ui_use_piper_tts.toggled.connect(
            lambda checked: self._on_voice_radio_toggled("piper", checked))
        self.ui_use_gemini_tts.toggled.connect(
            lambda checked: self._on_voice_radio_toggled("gemini", checked))

        self.voice_cards = {}

        # 1. Piper TTS (Local)
        card_piper = VoiceAccordionCard("piper", "Piper TTS Setup (Local)", self)
        guide_piper = QLabel(
            "Fully local, offline neural text-to-speech engine running on CPU using ONNX models.<br>"
            "No API key required, zero latency overhead, completely private, and zero cloud token cost.")
        guide_piper.setTextFormat(Qt.RichText)
        guide_piper.setWordWrap(True)
        guide_piper.setStyleSheet("background-color: transparent;")
        card_piper.body_layout.addWidget(guide_piper)

        card_piper.body_layout.addWidget(QLabel("Piper Voice Model:"))
        piper_model_row = QHBoxLayout()
        piper_model_row.setSpacing(6)
        self.ui_voice_piper_model = QComboBox()
        self.configure_combobox(self.ui_voice_piper_model)
        self.ui_voice_piper_model.addItems(self._load_cached_piper_voice_models())
        piper_model_row.addWidget(self.ui_voice_piper_model, 1)

        self.ui_voice_piper_fetch_btn = QPushButton("🔄")
        self.ui_voice_piper_fetch_btn.setObjectName("iconBtn")
        self.ui_voice_piper_fetch_btn.setFixedSize(32, 32)
        self.ui_voice_piper_fetch_btn.setCursor(Qt.PointingHandCursor)
        self.ui_voice_piper_fetch_btn.setToolTip("Fetch and refresh the list of available voice models from Piper")
        self.ui_voice_piper_fetch_btn.clicked.connect(self._fetch_piper_voice_models)
        piper_model_row.addWidget(self.ui_voice_piper_fetch_btn)
        card_piper.body_layout.addLayout(piper_model_row)

        self.ui_voice_piper_fetch_status = QLabel("")
        self.ui_voice_piper_fetch_status.setStyleSheet("color: #888888; font-size: 11px;")
        card_piper.body_layout.addWidget(self.ui_voice_piper_fetch_status)

        self.ui_fallback_voice = QLineEdit()
        self.ui_fallback_voice.setPlaceholderText("Enter custom Piper voice model identifier (e.g. en_GB-cori-high)...")
        self.ui_fallback_voice.setVisible(False)
        card_piper.body_layout.addWidget(self.ui_fallback_voice)
        self._syncing_piper_voice = False
        self.ui_voice_piper_model.currentTextChanged.connect(self._on_piper_model_combo_changed)
        self.ui_fallback_voice.textChanged.connect(self._on_piper_fallback_text_changed)
        card_piper.body_layout.addWidget(self.create_tip(
            "To find more Piper TTS voice model strings go to: <a href='https://rhasspy.github.io/piper-samples/#en_GB-cori-high'>Piper Samples</a>"))
        card_piper.clicked.connect(lambda: self._select_voice_provider("piper"))
        self.voice_cards["piper"] = card_piper
        main_layout.addWidget(card_piper)

        main_layout.addSpacing(6)

        # 2. Gemini TTS (Cloud)
        card_gemini = VoiceAccordionCard("gemini", "Gemini TTS Setup (Cloud)", self)

        # 1. API Key is the FIRST field on the card
        card_gemini.body_layout.addWidget(QLabel("Gemini API Key (for TTS):"))
        self.ui_gemini_tts_api_key = QLineEdit()
        self.ui_gemini_tts_api_key.setEchoMode(QLineEdit.Password)
        self.ui_gemini_tts_api_key.setPlaceholderText("Paste Gemini API Key for TTS...")
        self.ui_gemini_tts_api_key.textChanged.connect(self._sync_gemini_key_to_media)
        card_gemini.body_layout.addWidget(self.ui_gemini_tts_api_key)

        guide_gemini = QLabel(
            "Powered by <b>Gemini 3.8 Flash TTS</b> (High Fidelity). "
            "Get an API key from <a href='https://aistudio.google.com/'>Google AI Studio</a>.<br>"
            "<i>Note: This Gemini API key is dedicated to speech synthesis. Any cognitive worker "
            "(OpenRouter, Gemini, Claude, ChatGPT, or DeepSeek) can vocalize using high-quality Gemini TTS when configured here.</i>")
        guide_gemini.setTextFormat(Qt.RichText)
        guide_gemini.setTextInteractionFlags(Qt.TextBrowserInteraction)
        guide_gemini.setOpenExternalLinks(True)
        guide_gemini.setWordWrap(True)
        guide_gemini.setStyleSheet("background-color: transparent;")
        card_gemini.body_layout.addWidget(guide_gemini)

        card_gemini.body_layout.addSpacing(6)
        card_gemini.body_layout.addWidget(QLabel("Gemini TTS Model:"))
        gemini_tts_model_row = QHBoxLayout()
        gemini_tts_model_row.setSpacing(6)
        self.ui_voice_gemini_model = QComboBox()
        self.configure_combobox(self.ui_voice_gemini_model)
        self.ui_voice_gemini_model.addItems(self._load_cached_gemini_voice_models())
        gemini_tts_model_row.addWidget(self.ui_voice_gemini_model, 1)

        self.ui_voice_gemini_fetch_btn = QPushButton("🔄")
        self.ui_voice_gemini_fetch_btn.setObjectName("iconBtn")
        self.ui_voice_gemini_fetch_btn.setFixedSize(32, 32)
        self.ui_voice_gemini_fetch_btn.setCursor(Qt.PointingHandCursor)
        self.ui_voice_gemini_fetch_btn.setToolTip("Fetch and refresh the list of available voice models from Gemini")
        self.ui_voice_gemini_fetch_btn.clicked.connect(self._fetch_gemini_voice_models)
        gemini_tts_model_row.addWidget(self.ui_voice_gemini_fetch_btn)
        card_gemini.body_layout.addLayout(gemini_tts_model_row)

        self.ui_voice_gemini_fetch_status = QLabel("")
        self.ui_voice_gemini_fetch_status.setStyleSheet("color: #888888; font-size: 11px;")
        card_gemini.body_layout.addWidget(self.ui_voice_gemini_fetch_status)

        self.ui_voice_gemini_custom_model = QLineEdit()
        self.ui_voice_gemini_custom_model.setPlaceholderText("Enter custom Gemini TTS model identifier (e.g. gemini-3.8-flash-tts)...")
        self.ui_voice_gemini_custom_model.setVisible(False)
        self.ui_voice_gemini_model.currentTextChanged.connect(
            lambda text: self.ui_voice_gemini_custom_model.setVisible(text == "Custom..."))
        card_gemini.body_layout.addWidget(self.ui_voice_gemini_custom_model)

        card_gemini.body_layout.addSpacing(6)

        # 2. Voice Selection with Play Sample Button
        lbl_voice_sec = QLabel("<b>Voice Selection & Audition</b>")
        lbl_voice_sec.setStyleSheet("background-color: transparent; font-size: 14px;")
        card_gemini.body_layout.addWidget(lbl_voice_sec)

        voice_row = QHBoxLayout()
        self.ui_tts_base_voice = QComboBox()
        self.ui_tts_base_voice.addItem("Auto-match from Character Profile (Recommended)", "auto")

        from core.audio_output import GEMINI_VOICES
        for v_name, v_info in GEMINI_VOICES.items():
            g = v_info.get("gender", "")
            d = v_info.get("description", "")
            self.ui_tts_base_voice.addItem(f"{v_name} ({g}, {d})", v_name)
        self.ui_tts_base_voice.addItem("Custom Voice ID (Google AI Studio)...", "custom_voice_id")
        voice_row.addWidget(self.ui_tts_base_voice, stretch=1)

        self.ui_tts_play_sample_btn = QPushButton("▶ Play Sample")
        self.ui_tts_play_sample_btn.setToolTip("Listen to an audio preview of this voice")
        self.ui_tts_play_sample_btn.setFixedWidth(130)
        voice_row.addWidget(self.ui_tts_play_sample_btn)
        card_gemini.body_layout.addLayout(voice_row)

        self.ui_tts_custom_voice_id = QLineEdit()
        self.ui_tts_custom_voice_id.setPlaceholderText("Enter Custom Voice Design or Replication ID (e.g. voice_abc123)...")
        self.ui_tts_custom_voice_id.setVisible(False)
        card_gemini.body_layout.addWidget(self.ui_tts_custom_voice_id)

        card_gemini.body_layout.addSpacing(6)

        # 3. Voice Character Configuration: Gender, Age, Accent, Style
        lbl_char = QLabel("<b>Voice Character Configuration</b>")
        lbl_char.setStyleSheet("background-color: transparent; font-size: 14px;")
        card_gemini.body_layout.addWidget(lbl_char)

        card_gemini.body_layout.addWidget(QLabel("Gender:"))
        self.ui_tts_gender = QComboBox()
        self.ui_tts_gender.addItems(["Female", "Male", "Non-binary / Neutral"])
        card_gemini.body_layout.addWidget(self.ui_tts_gender)

        card_gemini.body_layout.addWidget(QLabel("Age:"))
        self.ui_tts_age = QComboBox()
        self.ui_tts_age.addItems(["Young Adult (20s - 30s)", "Youthful (18 - 25)", "Adult (30s - 50s)", "Mature / Senior (50+)"])
        card_gemini.body_layout.addWidget(self.ui_tts_age)

        card_gemini.body_layout.addWidget(QLabel("Accent:"))
        self.ui_tts_accent = QComboBox()
        self.ui_tts_accent.addItems([
            "South African",
            "American (General)",
            "British (RP / Standard)",
            "British (London / Modern)",
            "Australian",
            "Irish",
            "Scottish",
            "Canadian",
            "Indian",
            "French-accented English",
            "Spanish-accented English",
            "German-accented English",
            "Japanese-accented English",
            "Custom..."
        ])
        card_gemini.body_layout.addWidget(self.ui_tts_accent)

        self.ui_tts_custom_accent = QLineEdit()
        self.ui_tts_custom_accent.setPlaceholderText("Enter custom regional accent (e.g., Nigerian, Jamaican, Texan)...")
        self.ui_tts_custom_accent.setVisible(False)
        card_gemini.body_layout.addWidget(self.ui_tts_custom_accent)

        card_gemini.body_layout.addWidget(QLabel("Style (Personality):"))
        self.ui_tts_style = QComboBox()
        self.ui_tts_style.addItems([
            "Warm & Empathetic",
            "Calm & Analytical",
            "Cheerful & Energetic",
            "Casual & Playful",
            "Professional & Informative",
            "Vibrant & Sassy",
            "Gentle & Serene",
            "Custom..."
        ])
        card_gemini.body_layout.addWidget(self.ui_tts_style)

        self.ui_tts_custom_style = QLineEdit()
        self.ui_tts_custom_style.setPlaceholderText("Enter custom personality/style (e.g., Dry wit and sarcastic)...")
        self.ui_tts_custom_style.setVisible(False)
        card_gemini.body_layout.addWidget(self.ui_tts_custom_style)

        card_gemini.body_layout.addSpacing(6)

        card_gemini.body_layout.addWidget(self.create_tip(
            "<b>Expressive Acting Cues:</b> Gemini 3.8 Flash TTS natively responds to conversational acting cues! "
            "Agents can use inline angle-bracket tags like <code>&lt;laugh&gt;</code>, <code>&lt;sigh&gt;</code>, "
            "<code>&lt;gasp&gt;</code>, <code>&lt;cough&gt;</code>, <code>&lt;whisper&gt;</code>, and <code>&lt;short pause&gt;</code>."
        ))

        self.ui_tts_allow_agent_override = QCheckBox("Allow agent to set their own voice")
        self.ui_tts_allow_agent_override.setChecked(True)
        card_gemini.body_layout.addWidget(self.ui_tts_allow_agent_override)
        card_gemini.body_layout.addWidget(self.create_tip(
            "Enables the agent to autonomously update their delivery style and base voice using the System tool."
        ))

        card_gemini.body_layout.addWidget(self.create_tip(
            "Explore Gemini's 30 prebuilt voices or design custom voices at: <a href='https://aistudio.google.com/generate-speech'>Google AI Studio Voice Library</a>. "
            "For full directorial script control, toggle override-prompt in settings.json."
        ))

        # Backwards compatibility widgets (kept hidden so existing code/tests access without error)
        self.ui_voice = QLineEdit()
        self.ui_voice.setVisible(False)
        card_gemini.body_layout.addWidget(self.ui_voice)

        self.ui_voice_prompt = QTextEdit()
        self.ui_voice_prompt.setVisible(False)
        card_gemini.body_layout.addWidget(self.ui_voice_prompt)

        card_gemini.clicked.connect(lambda: self._select_voice_provider("gemini"))
        self.voice_cards["gemini"] = card_gemini
        main_layout.addWidget(card_gemini)

        # Backwards compatibility alias
        self.ui_prefer_local_tts = self.ui_use_piper_tts

        self.ui_tts_accent.currentTextChanged.connect(self._on_tts_accent_changed)
        self.ui_tts_style.currentTextChanged.connect(self._on_tts_style_changed)
        self.ui_tts_base_voice.currentIndexChanged.connect(self._on_tts_base_voice_changed)
        self.ui_tts_play_sample_btn.clicked.connect(self._on_play_voice_sample)

        main_layout.addStretch()

        # Default initial selection
        self.ui_use_piper_tts.setChecked(True)
        self._update_voice_accordion("piper")

        self.stack.addWidget(panel)

    def _on_tts_accent_changed(self, text):
        self.ui_tts_custom_accent.setVisible(text == "Custom...")

    def _on_tts_style_changed(self, text):
        self.ui_tts_custom_style.setVisible(text == "Custom...")

    def _init_audio_sample_player(self):
        try:
            from core.audio_output import silence_ffmpeg_logs
            silence_ffmpeg_logs()
        except Exception:
            pass

        if not hasattr(self, '_sample_player'):
            self._sample_player = None
            self._audio_output = None
            self._is_preview_playing = False
        if not hasattr(self, '_temp_sample_files'):
            self._temp_sample_files = []
        if HAS_QT_MULTIMEDIA and self._sample_player is None:
            try:
                self._sample_player = QMediaPlayer(self)
                self._audio_output = QAudioOutput(self)
                self._audio_output.setVolume(1.0)
                self._sample_player.setAudioOutput(self._audio_output)
                self._sample_player.playbackStateChanged.connect(self._on_sample_playback_state_changed)
            except Exception as e:
                import logging
                logging.getLogger("gui.SettingsPanel").warning(f"Could not initialize QMediaPlayer: {e}")

    def _on_sample_playback_state_changed(self, state):
        if hasattr(self, 'ui_tts_play_sample_btn'):
            if HAS_QT_MULTIMEDIA and state == QMediaPlayer.StoppedState:
                self.ui_tts_play_sample_btn.setText("▶ Play Sample")
                self._is_preview_playing = False
                self._cleanup_temp_samples()

    def _cleanup_temp_samples(self):
        if hasattr(self, '_temp_sample_files') and self._temp_sample_files:
            import os
            remaining = []
            for path in self._temp_sample_files:
                try:
                    if os.path.exists(path):
                        os.unlink(path)
                except Exception:
                    remaining.append(path)
            self._temp_sample_files = remaining

    def _play_sample_url(self, url):
        self._init_audio_sample_player()
        if self._sample_player:
            self._sample_player.setSource(url)
            self._sample_player.play()
            self._is_preview_playing = True
            self.ui_tts_play_sample_btn.setText("⏹ Stop")
            self.ui_tts_play_sample_btn.setEnabled(True)
        else:
            try:
                import subprocess
                subprocess.Popen(["ffplay", "-nodisp", "-autoexit", url.toLocalFile()],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.ui_tts_play_sample_btn.setText("⏹ Stop")
                self._is_preview_playing = True
                QTimer.singleShot(3000, self, self._reset_play_sample_btn)
            except Exception:
                self._reset_play_sample_btn()

    def _play_temp_sample_file(self, tmp_path):
        self._play_sample_url(QUrl.fromLocalFile(tmp_path))

    def _reset_play_sample_btn(self):
        if hasattr(self, 'ui_tts_play_sample_btn'):
            self.ui_tts_play_sample_btn.setText("▶ Play Sample")
            self.ui_tts_play_sample_btn.setEnabled(True)
        self._is_preview_playing = False

    def _on_tts_base_voice_changed(self, index):
        if hasattr(self, 'ui_tts_base_voice') and hasattr(self, 'ui_tts_custom_voice_id'):
            choice = self.ui_tts_base_voice.currentData()
            self.ui_tts_custom_voice_id.setVisible(choice == "custom_voice_id")
            if getattr(self, '_is_preview_playing', False) and getattr(self, '_sample_player', None):
                self._sample_player.stop()
                self._reset_play_sample_btn()

            from core.audio_output import GEMINI_VOICES, voice_to_character_profile
            if not getattr(self, '_is_loading', False) and choice and choice in GEMINI_VOICES:
                prof = voice_to_character_profile(choice)
                if prof:
                    if hasattr(self, 'ui_tts_gender') and "gender" in prof:
                        g_idx = self.ui_tts_gender.findText(prof["gender"])
                        if g_idx >= 0:
                            self.ui_tts_gender.setCurrentIndex(g_idx)
                    if hasattr(self, 'ui_tts_age') and "age" in prof:
                        a_idx = self.ui_tts_age.findText(prof["age"])
                        if a_idx >= 0:
                            self.ui_tts_age.setCurrentIndex(a_idx)
                    if hasattr(self, 'ui_tts_style') and "style" in prof:
                        s_idx = self.ui_tts_style.findText(prof["style"])
                        if s_idx >= 0:
                            self.ui_tts_style.setCurrentIndex(s_idx)
                        if hasattr(self, 'ui_tts_custom_style'):
                            self.ui_tts_custom_style.setVisible(False)
                            self.ui_tts_custom_style.clear()
                    if hasattr(self, 'ui_voice'):
                        self.ui_voice.setText(choice)

    def _on_play_voice_sample(self):
        self._init_audio_sample_player()
        if getattr(self, '_is_preview_playing', False):
            if getattr(self, '_sample_player', None):
                self._sample_player.stop()
            self._reset_play_sample_btn()
            return

        choice = self.ui_tts_base_voice.currentData()
        from pathlib import Path
        assets_dir = Path(__file__).resolve().parent.parent / "assets" / "audio" / "voices"

        if choice and choice not in ("auto", "custom_voice_id"):
            sample_file = assets_dir / f"{choice}.ogg"
            if sample_file.exists():
                self._play_sample_url(QUrl.fromLocalFile(str(sample_file)))
                return

        api_key = self.ui_gemini_tts_api_key.text().strip()
        if not api_key and hasattr(self, 'settings') and self.settings:
            api_key = self.settings.get_env("GEMINI_TTS_API_KEY") or self.settings.get_env("GEMINI_API_KEY")

        if not api_key:
            if choice == "custom_voice_id":
                QMessageBox.information(self, "API Key Required", "Please enter a Gemini API Key above to audition a custom voice ID.")
            else:
                QMessageBox.information(self, "API Key Required", "Please enter a Gemini API Key above to audition your auto-matched character profile.")
            return

        if choice == "custom_voice_id":
            target_voice = self.ui_tts_custom_voice_id.text().strip()
            if not target_voice:
                QMessageBox.information(self, "Custom Voice ID Required", "Please enter a valid Voice Design or Replication ID (e.g. voice_abc123).")
                return
            style_str = "warm and natural"
        elif choice == "auto":
            from core.audio_output import resolve_base_voice
            gender_txt = self.ui_tts_gender.currentText()
            gender_val = "Female" if "Female" in gender_txt else ("Male" if "Male" in gender_txt else "Non-binary")
            age_val = self.ui_tts_age.currentText().split("(")[0].strip()
            style_val = self.ui_tts_custom_style.text().strip() if self.ui_tts_style.currentText() == "Custom..." else self.ui_tts_style.currentText()
            accent_val = self.ui_tts_custom_accent.text().strip() if self.ui_tts_accent.currentText() == "Custom..." else self.ui_tts_accent.currentText()
            target_voice = resolve_base_voice(gender_val, age_val, style_val)
            style_str = f"natural {accent_val} accent, {style_val.lower()} tone with clear articulation and natural pacing"
        else:
            target_voice = choice
            style_str = "warm and clear"

        self.ui_tts_play_sample_btn.setText("⏳ Loading...")
        self.ui_tts_play_sample_btn.setEnabled(False)

        def synth_worker():
            from core.audio_output import synthesize_voice_sample
            try:
                audio_bytes = synthesize_voice_sample(
                    api_key=api_key,
                    voice_name=target_voice,
                    style=style_str,
                    text=f"Hello, this is a preview of the {target_voice} voice."
                )
                if audio_bytes:
                    import tempfile
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                        tmp.write(audio_bytes)
                        tmp_path = tmp.name
                    if hasattr(self, '_temp_sample_files'):
                        self._temp_sample_files.append(tmp_path)
                    self.sample_synth_ready.emit(tmp_path)
                else:
                    self.sample_synth_failed.emit()
            except Exception as e:
                import logging
                logging.getLogger("gui.SettingsPanel").warning(f"Voice preview failed: {e}")
                self.sample_synth_failed.emit()

        t = threading.Thread(target=synth_worker, daemon=True)
        t.start()

    def build_cognitive_provider(self):
        panel, main_layout, _ = self.create_panel_container("Cognitive Provider")

        # Compatibility radio buttons (kept hidden from layout, grouped for exclusivity)
        self.ui_use_gemini_api = QRadioButton("Use Gemini API", self)
        self.ui_use_claude_api = QRadioButton("Use Claude API", self)
        self.ui_use_chatgpt_api = QRadioButton("Use ChatGPT API", self)
        self.ui_use_deepseek_api = QRadioButton("Use DeepSeek API", self)
        self.ui_use_openrouter_api = QRadioButton("Use OpenRouter API", self)

        self.ui_use_gemini_api.setVisible(False)
        self.ui_use_claude_api.setVisible(False)
        self.ui_use_chatgpt_api.setVisible(False)
        self.ui_use_deepseek_api.setVisible(False)
        self.ui_use_openrouter_api.setVisible(False)

        self.provider_button_group = QButtonGroup(self)
        self.provider_button_group.addButton(self.ui_use_gemini_api)
        self.provider_button_group.addButton(self.ui_use_claude_api)
        self.provider_button_group.addButton(self.ui_use_chatgpt_api)
        self.provider_button_group.addButton(self.ui_use_deepseek_api)
        self.provider_button_group.addButton(self.ui_use_openrouter_api)

        self.ui_use_gemini_api.toggled.connect(
            lambda checked: self._on_provider_radio_toggled("gemini", checked))
        self.ui_use_claude_api.toggled.connect(
            lambda checked: self._on_provider_radio_toggled("claude", checked))
        self.ui_use_chatgpt_api.toggled.connect(
            lambda checked: self._on_provider_radio_toggled("chatgpt", checked))
        self.ui_use_deepseek_api.toggled.connect(
            lambda checked: self._on_provider_radio_toggled("deepseek", checked))
        self.ui_use_openrouter_api.toggled.connect(
            lambda checked: self._on_provider_radio_toggled("openrouter", checked))

        self.provider_cards = {}

        # 1. OpenRouter
        card_openrouter = ProviderAccordionCard("openrouter", "OpenRouter API Setup", self)
        guide_openrouter = QLabel(
            "1. Go to <a href='https://openrouter.ai/keys'>OpenRouter API Keys</a>.<br>"
            "2. Sign in and create a new API key.<br>"
            "3. Paste your key below to access 450+ AI models (Xiaomi MiMo, OpenAI GPT-6, Claude, DeepSeek, Gemini, Meta Llama, and more) with a single key.<br><br>"
            "<i>Note: OpenRouter normalizes reasoning and tool execution across providers. Speech is generated using the engine "
            "selected in Agent Voice.</i>"
        )
        guide_openrouter.setTextFormat(Qt.RichText)
        guide_openrouter.setTextInteractionFlags(Qt.TextBrowserInteraction)
        guide_openrouter.setOpenExternalLinks(True)
        guide_openrouter.setWordWrap(True)
        guide_openrouter.setStyleSheet("background-color: transparent;")
        card_openrouter.body_layout.addWidget(guide_openrouter)

        card_openrouter.body_layout.addWidget(QLabel("OpenRouter API Key:"))
        self.ui_openrouter_api_key = QLineEdit()
        self.ui_openrouter_api_key.setEchoMode(QLineEdit.Password)
        self.ui_openrouter_api_key.textChanged.connect(self._sync_openrouter_key_to_media)
        card_openrouter.body_layout.addWidget(self.ui_openrouter_api_key)

        self._setup_provider_model_controls("openrouter", card_openrouter.body_layout)

        card_openrouter.clicked.connect(lambda: self._select_provider("openrouter"))
        self.provider_cards["openrouter"] = card_openrouter
        main_layout.addWidget(card_openrouter)

        main_layout.addSpacing(6)

        # 2. Gemini
        card_gemini = ProviderAccordionCard("gemini", "Gemini API Setup", self)
        guide_gemini = QLabel(
            "1. Go to <a href='https://aistudio.google.com/'>AI Studio</a>.<br>"
            "2. Sign in with your Google Account.<br>"
            "3. Click 'Get API key' and create a new key."
        )
        guide_gemini.setTextFormat(Qt.RichText)
        guide_gemini.setTextInteractionFlags(Qt.TextBrowserInteraction)
        guide_gemini.setOpenExternalLinks(True)
        guide_gemini.setWordWrap(True)
        guide_gemini.setStyleSheet("background-color: transparent;")
        card_gemini.body_layout.addWidget(guide_gemini)

        card_gemini.body_layout.addWidget(QLabel("Gemini API Key:"))
        self.ui_gemini_api_key = QLineEdit()
        self.ui_gemini_api_key.setEchoMode(QLineEdit.Password)
        self.ui_gemini_api_key.textChanged.connect(self._sync_gemini_key_to_voice)
        self.ui_gemini_api_key.textChanged.connect(self._sync_gemini_key_to_media)
        card_gemini.body_layout.addWidget(self.ui_gemini_api_key)

        self._setup_provider_model_controls("gemini", card_gemini.body_layout)
        card_gemini.clicked.connect(lambda: self._select_provider("gemini"))
        self.provider_cards["gemini"] = card_gemini
        main_layout.addWidget(card_gemini)

        main_layout.addSpacing(6)

        # 3. Claude
        card_claude = ProviderAccordionCard("claude", "Claude API Setup", self)
        guide_claude = QLabel(
            "1. Go to <a href='https://console.anthropic.com/'>Anthropic Console</a>.<br>"
            "2. Sign in with your account.<br>"
            "3. Click 'Get API key' and create a new key.<br><br>"
            "<i>Note: Claude API handles reasoning and tool execution. Speech is generated using the engine "
            "selected in Agent Voice (Piper TTS locally by default, or Gemini TTS if a key is provided).</i>"
        )
        guide_claude.setTextFormat(Qt.RichText)
        guide_claude.setTextInteractionFlags(Qt.TextBrowserInteraction)
        guide_claude.setOpenExternalLinks(True)
        guide_claude.setWordWrap(True)
        guide_claude.setStyleSheet("background-color: transparent;")
        card_claude.body_layout.addWidget(guide_claude)

        card_claude.body_layout.addWidget(QLabel("Claude API Key:"))
        self.ui_claude_api_key = QLineEdit()
        self.ui_claude_api_key.setEchoMode(QLineEdit.Password)
        card_claude.body_layout.addWidget(self.ui_claude_api_key)

        self._setup_provider_model_controls("claude", card_claude.body_layout)
        card_claude.clicked.connect(lambda: self._select_provider("claude"))
        self.provider_cards["claude"] = card_claude
        main_layout.addWidget(card_claude)

        main_layout.addSpacing(6)

        # 4. ChatGPT
        card_chatgpt = ProviderAccordionCard("chatgpt", "ChatGPT API Setup", self)
        guide_chatgpt = QLabel(
            "1. Go to <a href='https://platform.openai.com/api-keys'>OpenAI Platform</a>.<br>"
            "2. Sign in with your account.<br>"
            "3. Click 'Create new secret key' and paste it below.<br><br>"
            "<i>Note: OpenAI API handles reasoning and tool execution. Speech is generated using the engine "
            "selected in Agent Voice (Piper TTS locally by default, or Gemini TTS if a key is provided).</i>"
        )
        guide_chatgpt.setTextFormat(Qt.RichText)
        guide_chatgpt.setTextInteractionFlags(Qt.TextBrowserInteraction)
        guide_chatgpt.setOpenExternalLinks(True)
        guide_chatgpt.setWordWrap(True)
        guide_chatgpt.setStyleSheet("background-color: transparent;")
        card_chatgpt.body_layout.addWidget(guide_chatgpt)

        card_chatgpt.body_layout.addWidget(QLabel("OpenAI API Key:"))
        self.ui_chatgpt_api_key = QLineEdit()
        self.ui_chatgpt_api_key.setEchoMode(QLineEdit.Password)
        card_chatgpt.body_layout.addWidget(self.ui_chatgpt_api_key)

        self._setup_provider_model_controls("chatgpt", card_chatgpt.body_layout)
        card_chatgpt.clicked.connect(lambda: self._select_provider("chatgpt"))
        self.provider_cards["chatgpt"] = card_chatgpt
        main_layout.addWidget(card_chatgpt)

        main_layout.addSpacing(6)

        # 5. DeepSeek
        card_deepseek = ProviderAccordionCard("deepseek", "DeepSeek API Setup", self)
        guide_deepseek = QLabel(
            "1. Go to <a href='https://platform.deepseek.com/'>DeepSeek Platform</a>.<br>"
            "2. Sign in and create a new API key.<br>"
            "3. Paste your key below.<br><br>"
            "<i>Note: DeepSeek uses OpenAI-compatible endpoints with support for multimodal inputs on "
            "<code>deepseek-flash</code> (DeepSeek-V4.1-Flash). Speech is generated using the engine "
            "selected in Agent Voice.</i>"
        )
        guide_deepseek.setTextFormat(Qt.RichText)
        guide_deepseek.setTextInteractionFlags(Qt.TextBrowserInteraction)
        guide_deepseek.setOpenExternalLinks(True)
        guide_deepseek.setWordWrap(True)
        guide_deepseek.setStyleSheet("background-color: transparent;")
        card_deepseek.body_layout.addWidget(guide_deepseek)

        card_deepseek.body_layout.addWidget(QLabel("DeepSeek API Key:"))
        self.ui_deepseek_api_key = QLineEdit()
        self.ui_deepseek_api_key.setEchoMode(QLineEdit.Password)
        card_deepseek.body_layout.addWidget(self.ui_deepseek_api_key)

        self._setup_provider_model_controls("deepseek", card_deepseek.body_layout)
        card_deepseek.clicked.connect(lambda: self._select_provider("deepseek"))
        self.provider_cards["deepseek"] = card_deepseek
        main_layout.addWidget(card_deepseek)

        main_layout.addStretch()

        # Default initial selection
        self.ui_use_gemini_api.setChecked(True)
        self._update_provider_accordion("gemini")

        self.stack.addWidget(panel)
    build_provider_setup = build_cognitive_provider

    def build_media_provider(self):
        panel, main_layout, _ = self.create_panel_container("Media Provider")

        guide_top = QLabel(
            "Configure an image generation provider for your agent. An agent can have zero or one "
            "image generation provider active at a time.<br><br>"
            "<b>Tip:</b> Click on a provider card to select and expand it. Click the header of the "
            "selected provider to collapse the card and effectively select no image provider."
        )
        guide_top.setTextFormat(Qt.RichText)
        guide_top.setWordWrap(True)
        guide_top.setStyleSheet("color: #CCCCCC; font-size: 13px; line-height: 1.4; margin-bottom: 10px; background-color: transparent;")
        main_layout.addWidget(guide_top)

        self.media_cards = {}

        # 1. OpenRouter Media Setup
        card_openrouter = MediaAccordionCard("openrouter", "OpenRouter Media Setup", self)
        guide_openrouter = QLabel(
            "1. Go to <a href='https://openrouter.ai/keys'>OpenRouter API Keys</a>.<br>"
            "2. Sign in and create a new API key.<br>"
            "3. Paste your key below to generate images using OpenRouter's image generation models (Seedream, FLUX, Stable Diffusion, Imagen, and more).<br><br>"
            "<i>Note: If you have already set up an OpenRouter API key in Cognitive Provider, it is automatically filled below.</i>"
        )
        guide_openrouter.setTextFormat(Qt.RichText)
        guide_openrouter.setTextInteractionFlags(Qt.TextBrowserInteraction)
        guide_openrouter.setOpenExternalLinks(True)
        guide_openrouter.setWordWrap(True)
        guide_openrouter.setStyleSheet("background-color: transparent;")
        card_openrouter.body_layout.addWidget(guide_openrouter)

        card_openrouter.body_layout.addWidget(QLabel("OpenRouter API Key:"))
        self.ui_media_openrouter_api_key = QLineEdit()
        self.ui_media_openrouter_api_key.setEchoMode(QLineEdit.Password)
        card_openrouter.body_layout.addWidget(self.ui_media_openrouter_api_key)

        # OpenRouter Image Model controls (includes inline refresh button & status label)
        self._setup_openrouter_image_model_controls(card_openrouter.body_layout)

        card_openrouter.clicked.connect(lambda: self._select_media_provider("openrouter"))
        self.media_cards["openrouter"] = card_openrouter
        main_layout.addWidget(card_openrouter)

        main_layout.addSpacing(6)

        # 2. Gemini Media Setup
        card_gemini = MediaAccordionCard("gemini", "Gemini Media Setup", self)
        guide_gemini = QLabel(
            "1. Go to <a href='https://aistudio.google.com/'>AI Studio</a>.<br>"
            "2. Sign in with your Google Account.<br>"
            "3. Click 'Get API key' and create a new key.<br><br>"
            "<i>Note: If you have already set up a Gemini API key in Cognitive Provider, it is automatically filled below.</i>"
        )
        guide_gemini.setTextFormat(Qt.RichText)
        guide_gemini.setTextInteractionFlags(Qt.TextBrowserInteraction)
        guide_gemini.setOpenExternalLinks(True)
        guide_gemini.setWordWrap(True)
        guide_gemini.setStyleSheet("background-color: transparent;")
        card_gemini.body_layout.addWidget(guide_gemini)

        card_gemini.body_layout.addWidget(QLabel("Gemini API Key:"))
        self.ui_media_gemini_api_key = QLineEdit()
        self.ui_media_gemini_api_key.setEchoMode(QLineEdit.Password)
        card_gemini.body_layout.addWidget(self.ui_media_gemini_api_key)

        card_gemini.body_layout.addSpacing(6)
        card_gemini.body_layout.addWidget(QLabel("Image Generation Model:"))
        gemini_media_row = QHBoxLayout()
        gemini_media_row.setSpacing(6)
        self.ui_media_gemini_model = QComboBox()
        self.configure_combobox(self.ui_media_gemini_model)
        gemini_image_models = self._load_cached_gemini_image_models()
        self.ui_media_gemini_model.addItems(gemini_image_models)
        gemini_media_row.addWidget(self.ui_media_gemini_model, 1)

        self.ui_media_gemini_fetch_btn = QPushButton("🔄")
        self.ui_media_gemini_fetch_btn.setObjectName("iconBtn")
        self.ui_media_gemini_fetch_btn.setFixedSize(32, 32)
        self.ui_media_gemini_fetch_btn.setCursor(Qt.PointingHandCursor)
        self.ui_media_gemini_fetch_btn.setToolTip("Fetch and refresh the list of available image models from Gemini")
        self.ui_media_gemini_fetch_btn.clicked.connect(self._fetch_gemini_image_models)
        gemini_media_row.addWidget(self.ui_media_gemini_fetch_btn)
        card_gemini.body_layout.addLayout(gemini_media_row)

        self.ui_media_gemini_fetch_status = QLabel("")
        self.ui_media_gemini_fetch_status.setStyleSheet("color: #888888; font-size: 11px;")
        card_gemini.body_layout.addWidget(self.ui_media_gemini_fetch_status)

        self.ui_media_gemini_custom_model = QLineEdit()
        self.ui_media_gemini_custom_model.setPlaceholderText("Enter custom model identifier (e.g. gemini-3.1-flash-image)...")
        self.ui_media_gemini_custom_model.setVisible(False)
        self.ui_media_gemini_model.currentTextChanged.connect(
            lambda text: self.ui_media_gemini_custom_model.setVisible(text == "Custom..."))
        card_gemini.body_layout.addWidget(self.ui_media_gemini_custom_model)

        card_gemini.clicked.connect(lambda: self._select_media_provider("gemini"))
        self.media_cards["gemini"] = card_gemini
        main_layout.addWidget(card_gemini)

        main_layout.addStretch()

        # Initial state: no provider selected (both collapsed)
        self.selected_media_provider = ""
        self._update_media_accordion("")

        self.stack.addWidget(panel)

    def build_social_accounts(self):
        panel, main_layout, _ = self.create_panel_container("Social Accounts")

        self.social_cards = {}

        # 1. Email Section (First Section)
        card_email, layout_email, self.ui_use_email = self.create_toggleable_card_container(
            "Email Account", is_checked=False)
        self.social_cards["email"] = card_email

        # 1. 2-Column Info Row: Email Address & Display Name (First Row)
        info_row = QHBoxLayout()
        info_row.setSpacing(12)

        col_email = QVBoxLayout()
        col_email.addWidget(QLabel("Email Address:"))
        self.ui_email_address = QLineEdit()
        self.ui_email_address.setPlaceholderText("agent@example.com")
        col_email.addWidget(self.ui_email_address)
        info_row.addLayout(col_email, 1)

        col_disp = QVBoxLayout()
        col_disp.addWidget(QLabel("Display Name (Optional):"))
        self.ui_email_display_name = QLineEdit()
        self.ui_email_display_name.setPlaceholderText("Agent Name")
        col_disp.addWidget(self.ui_email_display_name)
        info_row.addLayout(col_disp, 1)

        layout_email.addLayout(info_row)

        # 2. Provider Preset Row (Second Row)
        preset_row = QHBoxLayout()
        preset_lbl = QLabel("Provider Preset:")
        preset_lbl.setStyleSheet("color: #CCC; font-size: 13px;")
        preset_lbl.setFixedWidth(120)
        self.ui_email_provider = QComboBox()
        self.ui_email_provider.addItems(list(EMAIL_PRESETS.keys()))
        preset_row.addWidget(preset_lbl)
        preset_row.addWidget(self.ui_email_provider, 1)
        layout_email.addLayout(preset_row)

        # Authentication Method Row (Radio buttons)
        auth_choice_row = QHBoxLayout()
        auth_lbl = QLabel("Authentication:")
        auth_lbl.setStyleSheet("color: #CCC; font-size: 13px;")
        auth_lbl.setFixedWidth(120)
        self.ui_email_auth_password_radio = QRadioButton("Password")
        self.ui_email_auth_oauth_radio = QRadioButton("OAuth 2.0 (Gmail / XOAUTH2)")
        self.ui_email_auth_password_radio.setChecked(True)
        auth_choice_row.addWidget(auth_lbl)
        auth_choice_row.addWidget(self.ui_email_auth_password_radio)
        auth_choice_row.addWidget(self.ui_email_auth_oauth_radio)
        auth_choice_row.addStretch()
        layout_email.addLayout(auth_choice_row)

        # Password Container
        self.ui_email_password_container = QWidget()
        self.ui_email_password_container.setObjectName("settingsSubContainer")
        pass_layout = QVBoxLayout(self.ui_email_password_container)
        pass_layout.setContentsMargins(0, 0, 0, 0)
        pass_layout.setSpacing(6)

        pass_input_row = QHBoxLayout()
        pass_input_row.setSpacing(6)
        self.ui_email_password = QLineEdit()
        self.ui_email_password.setEchoMode(QLineEdit.Password)
        self.ui_email_password.setPlaceholderText("Enter password")
        self.ui_email_pass_toggle_btn = QPushButton("👁")
        self.ui_email_pass_toggle_btn.setObjectName("iconBtn")
        self.ui_email_pass_toggle_btn.setFixedSize(36, 32)
        self.ui_email_pass_toggle_btn.setToolTip("Show/Hide password")
        self.ui_email_pass_toggle_btn.clicked.connect(self._toggle_email_password_visibility)
        pass_input_row.addWidget(self.ui_email_password, 1)
        pass_input_row.addWidget(self.ui_email_pass_toggle_btn)
        pass_layout.addLayout(pass_input_row)

        self.ui_email_auth_tip = self.create_tip(
            "Use your email password or an App Password if 2FA is enabled.")
        pass_layout.addWidget(self.ui_email_auth_tip)
        layout_email.addWidget(self.ui_email_password_container)

        # OAuth 2.0 Container
        self.ui_email_oauth_container = QWidget()
        self.ui_email_oauth_container.setObjectName("settingsSubContainer")
        oauth_layout = QVBoxLayout(self.ui_email_oauth_container)
        oauth_layout.setContentsMargins(0, 0, 0, 0)
        oauth_layout.setSpacing(8)

        oauth_fields_row = QHBoxLayout()
        oauth_fields_row.setSpacing(12)

        col_cid = QVBoxLayout()
        col_cid.addWidget(QLabel("OAuth 2.0 Client ID:"))
        self.ui_email_oauth_client_id = QLineEdit()
        self.ui_email_oauth_client_id.setPlaceholderText("Client ID from Developer Console")
        col_cid.addWidget(self.ui_email_oauth_client_id)
        oauth_fields_row.addLayout(col_cid, 1)

        col_sec = QVBoxLayout()
        col_sec.addWidget(QLabel("OAuth 2.0 Client Secret:"))
        self.ui_email_oauth_client_secret = QLineEdit()
        self.ui_email_oauth_client_secret.setEchoMode(QLineEdit.Password)
        self.ui_email_oauth_client_secret.setPlaceholderText("Client Secret")
        col_sec.addWidget(self.ui_email_oauth_client_secret)
        oauth_fields_row.addLayout(col_sec, 1)
        oauth_layout.addLayout(oauth_fields_row)

        oauth_btn_row = QHBoxLayout()
        self.ui_email_oauth_btn = QPushButton("Authorize via Browser (One-Click Setup)")
        self.ui_email_oauth_paste_btn = QPushButton("Paste Code / URL")
        oauth_btn_row.addWidget(self.ui_email_oauth_btn, 2)
        oauth_btn_row.addWidget(self.ui_email_oauth_paste_btn, 1)
        oauth_layout.addLayout(oauth_btn_row)

        self.ui_email_oauth_status = QLabel("")
        self.ui_email_oauth_status.setStyleSheet("background-color: transparent; font-size: 12px;")
        oauth_layout.addWidget(self.ui_email_oauth_status)

        rt_col = QVBoxLayout()
        rt_col.addWidget(QLabel("OAuth 2.0 Refresh Token:"))
        self.ui_email_oauth_refresh_token = QLineEdit()
        self.ui_email_oauth_refresh_token.setEchoMode(QLineEdit.Password)
        self.ui_email_oauth_refresh_token.setPlaceholderText("OAuth Refresh Token (auto-filled on authorization)")
        rt_col.addWidget(self.ui_email_oauth_refresh_token)
        oauth_layout.addLayout(rt_col)

        self.ui_email_oauth_container.setVisible(False)
        layout_email.addWidget(self.ui_email_oauth_container)

        # Advanced Server Settings Accordion
        self.ui_email_adv_toggle_btn = QPushButton("▶ Advanced Server Settings (imap.gmail.com:993 • smtp.gmail.com:465)")
        self.ui_email_adv_toggle_btn.setStyleSheet("""
            QPushButton {
                background-color: #2e2e2e;
                color: #CCC;
                text-align: left;
                padding: 7px 12px;
                border: 1px solid #444;
                border-radius: 5px;
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #383838;
                color: #FFF;
                border-color: #555;
            }
        """)
        self.ui_email_adv_toggle_btn.clicked.connect(self._toggle_advanced_email_settings)
        layout_email.addWidget(self.ui_email_adv_toggle_btn)

        self.ui_email_adv_container = QFrame()
        self.ui_email_adv_container.setStyleSheet("""
            QFrame {
                background-color: #1e1e1e;
                border: 1px solid #353535;
                border-radius: 6px;
            }
            QLabel {
                background-color: transparent;
                font-size: 12px;
            }
        """)
        adv_layout = QVBoxLayout(self.ui_email_adv_container)
        adv_layout.setContentsMargins(12, 10, 12, 10)
        adv_layout.setSpacing(10)

        # IMAP Server Row
        imap_row = QHBoxLayout()
        imap_host_col = QVBoxLayout()
        imap_host_col.addWidget(QLabel("IMAP Server Host:"))
        self.ui_email_imap_host = QLineEdit()
        imap_host_col.addWidget(self.ui_email_imap_host)
        imap_row.addLayout(imap_host_col, 3)

        imap_port_col = QVBoxLayout()
        imap_port_col.addWidget(QLabel("IMAP Port:"))
        self.ui_email_imap_port = QLineEdit()
        self.ui_email_imap_port.setText("993")
        imap_port_col.addWidget(self.ui_email_imap_port)
        imap_row.addLayout(imap_port_col, 1)

        imap_sec_col = QVBoxLayout()
        imap_sec_col.addWidget(QLabel("IMAP Security:"))
        self.ui_email_imap_security = QComboBox()
        self.ui_email_imap_security.addItems(["SSL/TLS", "STARTTLS", "None"])
        imap_sec_col.addWidget(self.ui_email_imap_security)
        imap_row.addLayout(imap_sec_col, 1)
        adv_layout.addLayout(imap_row)

        # SMTP Server Row
        smtp_row = QHBoxLayout()
        smtp_host_col = QVBoxLayout()
        smtp_host_col.addWidget(QLabel("SMTP Server Host:"))
        self.ui_email_smtp_host = QLineEdit()
        smtp_host_col.addWidget(self.ui_email_smtp_host)
        smtp_row.addLayout(smtp_host_col, 3)

        smtp_port_col = QVBoxLayout()
        smtp_port_col.addWidget(QLabel("SMTP Port:"))
        self.ui_email_smtp_port = QLineEdit()
        self.ui_email_smtp_port.setText("465")
        smtp_port_col.addWidget(self.ui_email_smtp_port)
        smtp_row.addLayout(smtp_port_col, 1)

        smtp_sec_col = QVBoxLayout()
        smtp_sec_col.addWidget(QLabel("SMTP Security:"))
        self.ui_email_smtp_security = QComboBox()
        self.ui_email_smtp_security.addItems(["SSL/TLS", "STARTTLS", "None"])
        smtp_sec_col.addWidget(self.ui_email_smtp_security)
        smtp_row.addLayout(smtp_sec_col, 1)
        adv_layout.addLayout(smtp_row)

        # Custom Username Row
        adv_user_row = QVBoxLayout()
        adv_user_row.addWidget(QLabel("Username (Optional, defaults to Email Address):"))
        self.ui_email_username = QLineEdit()
        self.ui_email_username.setPlaceholderText("Leave blank to use Email Address")
        adv_user_row.addWidget(self.ui_email_username)
        adv_layout.addLayout(adv_user_row)

        # Local Archive Checkbox
        self.ui_email_archive_local = QCheckBox("Save retrieved emails to local archive (enables fast offline search and storage)")
        self.ui_email_archive_local.setChecked(True)
        self.ui_email_archive_local.setStyleSheet("color: #DDD; font-size: 12px; margin-top: 4px;")
        adv_layout.addWidget(self.ui_email_archive_local)

        # Delete from Server Checkbox
        self.ui_email_delete_from_server = QCheckBox("Delete retrieved emails from server (recommended for standard IMAP to prevent mailbox quota exhaustion)")
        init_is_cloud = self.ui_email_provider.currentText() in ["Gmail / Google Workspace", "Outlook / Microsoft 365"]
        self.ui_email_delete_from_server.setChecked(not init_is_cloud)
        self.ui_email_delete_from_server.setStyleSheet("color: #DDD; font-size: 12px; margin-top: 2px;")
        adv_layout.addWidget(self.ui_email_delete_from_server)

        self.ui_email_archive_tip = self.create_tip(
            "For standard IMAP webmail servers, deleting retrieved emails keeps the server mailbox empty so quota limits are never reached. Google and large cloud providers can keep a copy on their servers."
        )
        adv_layout.addWidget(self.ui_email_archive_tip)

        self.ui_email_adv_container.setVisible(False)
        layout_email.addWidget(self.ui_email_adv_container)

        # Live Test Connection Row
        test_row = QHBoxLayout()
        test_row.setSpacing(10)
        self.ui_email_test_btn = QPushButton("Test Connection")
        self.ui_email_test_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: #484848;
                color: #FFF;
                border: 1px solid #666;
                border-radius: 5px;
                padding: 8px 16px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: #585858;
                border-color: #888;
            }}
        """)
        self.ui_email_test_btn.clicked.connect(self._on_test_email_connection)
        test_row.addWidget(self.ui_email_test_btn)

        self.ui_email_test_status = QLabel("")
        self.ui_email_test_status.setStyleSheet("background-color: transparent; font-size: 12px;")
        self.ui_email_test_status.setWordWrap(True)
        test_row.addWidget(self.ui_email_test_status, 1)
        layout_email.addLayout(test_row)

        layout_email.addSpacing(10)

        # Advanced Email Settings Accordion (Auto-Pulse controls, matching Advanced Whatsapp Settings)
        self.ui_email_pulse_adv_toggle_btn = QPushButton("▶ Advanced Email Settings")
        self.ui_email_pulse_adv_toggle_btn.setObjectName("emailAdvToggleBtn")
        self.ui_email_pulse_adv_toggle_btn.setCursor(Qt.PointingHandCursor)
        self.ui_email_pulse_adv_toggle_btn.setStyleSheet("""
            QPushButton#emailAdvToggleBtn {
                background-color: transparent;
                color: #CCCCCC;
                text-align: left;
                padding: 6px 0px;
                border: none;
                font-size: 13px;
                font-weight: bold;
            }
            QPushButton#emailAdvToggleBtn:hover {
                color: #FFFFFF;
                background-color: transparent;
            }
            QPushButton#emailAdvToggleBtn:focus {
                outline: none;
            }
        """)
        self.ui_email_pulse_adv_toggle_btn.clicked.connect(self._toggle_advanced_email_pulse_settings)
        layout_email.addWidget(self.ui_email_pulse_adv_toggle_btn)

        self.ui_email_pulse_adv_container = QWidget()
        self.ui_email_pulse_adv_container.setObjectName("settingsSubContainer")
        email_pulse_layout = QVBoxLayout(self.ui_email_pulse_adv_container)
        email_pulse_layout.setContentsMargins(0, 4, 0, 0)
        email_pulse_layout.setSpacing(8)

        email_pulse_layout.addWidget(QLabel("Email Check Interval (seconds):"))
        self.ui_email_check_interval = QSpinBox()
        self.ui_email_check_interval.setFocusPolicy(Qt.StrongFocus)
        self.ui_email_check_interval.wheelEvent = lambda event: event.ignore()
        self.ui_email_check_interval.setRange(15, 3600)
        self.ui_email_check_interval.setValue(60)
        email_pulse_layout.addWidget(self.ui_email_check_interval)
        email_pulse_layout.addWidget(self.create_tip(
            "How frequently to check the IMAP server for new emails when email auto-pulsing is enabled (minimum 15 seconds). No background checks run unless 'Pulse on all emails' is enabled or at least one address is whitelisted."))

        email_pulse_layout.addWidget(QLabel("Email Auto-response Buffer (seconds):"))
        self.ui_email_buffer = QSpinBox()
        self.ui_email_buffer.setFocusPolicy(Qt.StrongFocus)
        self.ui_email_buffer.wheelEvent = lambda event: event.ignore()
        self.ui_email_buffer.setRange(0, 3600)
        self.ui_email_buffer.setValue(30)
        email_pulse_layout.addWidget(self.ui_email_buffer)
        email_pulse_layout.addWidget(self.create_tip(
            "The time to wait after detecting a qualifying email before the agent is notified. Each notification adds 10s to the next wait, resetting after 30 minutes of silence."))

        self.ui_email_pulse_all = QCheckBox("Pulse on all emails")
        self.ui_email_pulse_all.setCursor(Qt.PointingHandCursor)
        self.ui_email_pulse_all.setChecked(False)
        email_pulse_layout.addWidget(self.ui_email_pulse_all)
        email_pulse_layout.addWidget(self.create_tip(
            "When enabled, any newly received email generates a notification pulse after the buffer timeout."))

        self.ui_email_whitelist_container = QWidget()
        self.ui_email_whitelist_container.setStyleSheet("background-color: transparent;")
        email_wl_layout = QVBoxLayout(self.ui_email_whitelist_container)
        email_wl_layout.setContentsMargins(0, 0, 0, 0)
        email_wl_layout.setSpacing(6)

        email_wl_layout.addWidget(QLabel("Email Address Whitelist:"))
        self.ui_email_whitelist = QListWidget()
        self.ui_email_whitelist.setFixedHeight(100)
        email_wl_layout.addWidget(self.ui_email_whitelist)
        email_wl_layout.addLayout(self.create_list_controls(
            self.ui_email_whitelist, "Add Email",
            dialog_title="Add Email Address",
            dialog_prompt="Enter email address or domain (e.g. alice@example.com or @company.com):"))
        email_wl_layout.addWidget(self.create_tip(
            "Emails received from these addresses or domains will trigger an automatic pulse. Use full addresses (alice@example.com) or domain entries (@company.com)."))
        email_pulse_layout.addWidget(self.ui_email_whitelist_container)

        self.ui_email_pulse_all.toggled.connect(
            lambda checked: self.ui_email_whitelist_container.setHidden(checked))

        self.ui_email_pulse_adv_container.setVisible(False)
        layout_email.addWidget(self.ui_email_pulse_adv_container)

        main_layout.addWidget(card_email)
        main_layout.addSpacing(6)

        # 2. WhatsApp Section
        card_wa, layout_wa, self.ui_use_whatsapp = self.create_toggleable_card_container(
            "WhatsApp Account", is_checked=False)
        self.social_cards["whatsapp"] = card_wa
        w_guide = QLabel(
            "This will be the agent's own WhatsApp account. Do not link your personal WhatsApp account here, rather set up a dedicated account for the agent.")
        w_guide.setWordWrap(True)
        w_guide.setStyleSheet("background-color: transparent; color: #AAA; font-size: 13px;")
        layout_wa.addWidget(w_guide)

        self.ui_qr_code = QLabel("[QR Code Placeholder]")
        self.ui_qr_code.setAlignment(Qt.AlignCenter)
        self.ui_qr_code.setFixedSize(200, 200)
        self.ui_qr_code.setStyleSheet(
            "background-color: #000; border: 1px solid #555; border-radius: 4px;")
        layout_wa.addWidget(self.ui_qr_code, 0, Qt.AlignCenter)

        layout_wa.addSpacing(10)

        # Advanced Whatsapp Settings Accordion
        self.ui_whatsapp_adv_toggle_btn = QPushButton("▶ Advanced Whatsapp Settings")
        self.ui_whatsapp_adv_toggle_btn.setObjectName("waAdvToggleBtn")
        self.ui_whatsapp_adv_toggle_btn.setCursor(Qt.PointingHandCursor)
        self.ui_whatsapp_adv_toggle_btn.setStyleSheet("""
            QPushButton#waAdvToggleBtn {
                background-color: transparent;
                color: #CCCCCC;
                text-align: left;
                padding: 6px 0px;
                border: none;
                font-size: 13px;
                font-weight: bold;
            }
            QPushButton#waAdvToggleBtn:hover {
                color: #FFFFFF;
                background-color: transparent;
            }
            QPushButton#waAdvToggleBtn:focus {
                outline: none;
            }
        """)
        self.ui_whatsapp_adv_toggle_btn.clicked.connect(self._toggle_advanced_whatsapp_settings)
        layout_wa.addWidget(self.ui_whatsapp_adv_toggle_btn)

        self.ui_whatsapp_adv_container = QWidget()
        self.ui_whatsapp_adv_container.setObjectName("settingsSubContainer")
        wa_adv_layout = QVBoxLayout(self.ui_whatsapp_adv_container)
        wa_adv_layout.setContentsMargins(0, 4, 0, 0)
        wa_adv_layout.setSpacing(8)

        wa_adv_layout.addWidget(QLabel("Whatsapp Auto-response Buffer (seconds):"))
        self.ui_wa_buffer = QSpinBox()
        self.ui_wa_buffer.setFocusPolicy(Qt.StrongFocus)
        self.ui_wa_buffer.wheelEvent = lambda event: event.ignore()
        self.ui_wa_buffer.setRange(0, 3600)
        self.ui_wa_buffer.setValue(30)
        wa_adv_layout.addWidget(self.ui_wa_buffer)
        wa_adv_layout.addWidget(self.create_tip(
            "The time to wait after receiving a message before the agent is notified. Each notification adds 10s to the next wait, resetting after 30 minutes of silence."))

        self.ui_wa_pulse_all_dms = QCheckBox("Pulse on all DMs")
        self.ui_wa_pulse_all_dms.setCursor(Qt.PointingHandCursor)
        self.ui_wa_pulse_all_dms.setChecked(False)
        wa_adv_layout.addWidget(self.ui_wa_pulse_all_dms)
        wa_adv_layout.addWidget(self.create_tip(
            "When enabled, any one-on-one direct message generates a notification pulse after the buffer timeout."))

        self.ui_wa_number_whitelist_container = QWidget()
        self.ui_wa_number_whitelist_container.setStyleSheet("background-color: transparent;")
        phone_wl_layout = QVBoxLayout(self.ui_wa_number_whitelist_container)
        phone_wl_layout.setContentsMargins(0, 0, 0, 0)
        phone_wl_layout.setSpacing(6)

        phone_wl_layout.addWidget(QLabel("Phone Number Whitelist:"))
        self.ui_whatsapp_whitelist = QListWidget()
        self.ui_whatsapp_whitelist.setFixedHeight(100)
        phone_wl_layout.addWidget(self.ui_whatsapp_whitelist)
        phone_wl_layout.addLayout(self.create_list_controls(
            self.ui_whatsapp_whitelist, "Add Number",
            dialog_title="Add Phone Number",
            dialog_prompt="Enter phone number (include international dialling code):"))
        phone_wl_layout.addWidget(self.create_tip(
            "This is a list of phone numbers that will trigger an automatic pulse when the agent receives a direct message from them. Must include international dialling code."))
        wa_adv_layout.addWidget(self.ui_wa_number_whitelist_container)

        self.ui_wa_pulse_all_dms.toggled.connect(
            lambda checked: self.ui_wa_number_whitelist_container.setHidden(checked))

        self.ui_wa_pulse_all_groups = QCheckBox("Pulse on all group messages")
        self.ui_wa_pulse_all_groups.setCursor(Qt.PointingHandCursor)
        self.ui_wa_pulse_all_groups.setChecked(False)
        wa_adv_layout.addWidget(self.ui_wa_pulse_all_groups)
        wa_adv_layout.addWidget(self.create_tip(
            "When enabled, messages received in any group chat generate a notification pulse after the buffer timeout."))

        self.ui_wa_group_whitelist_container = QWidget()
        self.ui_wa_group_whitelist_container.setStyleSheet("background-color: transparent;")
        group_wl_layout = QVBoxLayout(self.ui_wa_group_whitelist_container)
        group_wl_layout.setContentsMargins(0, 0, 0, 0)
        group_wl_layout.setSpacing(6)

        group_wl_layout.addWidget(QLabel("Group Whitelist:"))
        self.ui_whatsapp_group_whitelist = QListWidget()
        self.ui_whatsapp_group_whitelist.setFixedHeight(100)
        group_wl_layout.addWidget(self.ui_whatsapp_group_whitelist)
        group_wl_layout.addLayout(self.create_list_controls(
            self.ui_whatsapp_group_whitelist, "Add Group",
            dialog_title="Add Group",
            dialog_prompt="Enter group name (exact):"))
        group_wl_layout.addWidget(self.create_tip(
            "This is a list of group names that must be matched verbatim to trigger an automatic pulse when messages are received in that group."))
        wa_adv_layout.addWidget(self.ui_wa_group_whitelist_container)

        self.ui_wa_pulse_all_groups.toggled.connect(
            lambda checked: self.ui_wa_group_whitelist_container.setHidden(checked))

        self.ui_wa_pulse_on_mentions = QCheckBox("Pulse on Mentions")
        self.ui_wa_pulse_on_mentions.setCursor(Qt.PointingHandCursor)
        self.ui_wa_pulse_on_mentions.setChecked(False)
        wa_adv_layout.addWidget(self.ui_wa_pulse_on_mentions)
        wa_adv_layout.addWidget(self.create_tip(
            "When enabled, generates a notification pulse whenever the agent is mentioned or replied to in any group or DM."))

        self.ui_whatsapp_adv_container.setVisible(False)
        layout_wa.addWidget(self.ui_whatsapp_adv_container)

        main_layout.addWidget(card_wa)

        main_layout.addSpacing(6)

        # 3. Moltbook Section
        card_mb, layout_mb, self.ui_use_moltbook = self.create_toggleable_card_container(
            "Moltbook Account", is_checked=False)
        self.social_cards["moltbook"] = card_mb
        mb_guide = QLabel(
            "<b>Setup Guide:</b><br>"
            "1. To set up Moltbook, simply ask your agent in chat to register an account for itself!<br>"
            "2. The agent will handle the registration and provide you with a claim URL.<br>"
            "3. Visit the claim URL to verify the account and paste the API key below.")
        mb_guide.setTextFormat(Qt.RichText)
        mb_guide.setTextInteractionFlags(Qt.TextBrowserInteraction)
        mb_guide.setOpenExternalLinks(True)
        mb_guide.setWordWrap(True)
        mb_guide.setStyleSheet("background-color: transparent; color: #AAA; font-size: 13px;")
        layout_mb.addWidget(mb_guide)

        layout_mb.addWidget(QLabel("Moltbook API Key:"))
        self.ui_moltbook_api_key = QLineEdit()
        self.ui_moltbook_api_key.setEchoMode(QLineEdit.Password)
        self.ui_moltbook_api_key.setPlaceholderText("moltbook_sk_...")
        layout_mb.addWidget(self.ui_moltbook_api_key)
        main_layout.addWidget(card_mb)

        main_layout.addSpacing(6)

        # 4. Mastodon Section
        card_mastodon, layout_mastodon, self.ui_use_mastodon = self.create_toggleable_card_container(
            "Mastodon Account", is_checked=False)
        self.social_cards["mastodon"] = card_mastodon
        m_guide = QLabel(
            "<b>Setup Guide:</b><br>"
            "1. Create an account for your agent on <a href='https://mastodon.bot'>mastodon.bot</a>.<br>"
            "2. Once approved go to Preferences > Development > New Application.<br>"
            "3. Give it a name, submit, and copy the 'Your access token' value.<br><br>"
            "<i>Note: Most bot accounts should be registered on mastodon.bot, other servers generally do not allow AI-generated content. Additionally you must use the bot flag for the agent and specify that it is an AI agent in the profile bio. You also need to include your name or organisation in the agent's profile bio. Lastly, your agent must strictly adhere to the <a href='https://explore.mastodon.bot/rules#rules-for-bots'>rules for bots</a>.</i>")
        m_guide.setTextFormat(Qt.RichText)
        m_guide.setTextInteractionFlags(Qt.TextBrowserInteraction)
        m_guide.setOpenExternalLinks(True)
        m_guide.setWordWrap(True)
        m_guide.setStyleSheet("background-color: transparent; color: #AAA; font-size: 13px;")
        layout_mastodon.addWidget(m_guide)

        mastodon_row = QHBoxLayout()
        mastodon_row.setSpacing(12)

        col_m_url = QVBoxLayout()
        col_m_url.addWidget(QLabel("Mastodon API Base URL:"))
        self.ui_mastodon_url = QLineEdit()
        self.ui_mastodon_url.setPlaceholderText("https://mastodon.social")
        col_m_url.addWidget(self.ui_mastodon_url)
        mastodon_row.addLayout(col_m_url, 1)

        col_m_tok = QVBoxLayout()
        col_m_tok.addWidget(QLabel("Mastodon Access Token:"))
        self.ui_mastodon_token = QLineEdit()
        self.ui_mastodon_token.setEchoMode(QLineEdit.Password)
        self.ui_mastodon_token.setPlaceholderText("Bearer token")
        col_m_tok.addWidget(self.ui_mastodon_token)
        mastodon_row.addLayout(col_m_tok, 1)

        layout_mastodon.addLayout(mastodon_row)
        main_layout.addWidget(card_mastodon)

        # Signal Connections for Email
        self.ui_email_provider.currentIndexChanged.connect(self._on_email_preset_changed)
        self.ui_email_address.editingFinished.connect(self._on_email_address_changed)
        self.ui_email_auth_password_radio.toggled.connect(self._on_email_auth_type_radio_changed)
        self.ui_email_auth_oauth_radio.toggled.connect(self._on_email_auth_type_radio_changed)
        self.ui_email_oauth_btn.clicked.connect(self._on_start_email_oauth)
        self.ui_email_oauth_paste_btn.clicked.connect(self._on_paste_email_oauth_code)
        self.ui_email_imap_host.editingFinished.connect(self._on_custom_server_field_edited)
        self.ui_email_imap_port.editingFinished.connect(self._on_custom_server_field_edited)
        self.ui_email_imap_security.currentIndexChanged.connect(self._on_custom_server_field_edited)
        self.ui_email_smtp_host.editingFinished.connect(self._on_custom_server_field_edited)
        self.ui_email_smtp_port.editingFinished.connect(self._on_custom_server_field_edited)
        self.ui_email_smtp_security.currentIndexChanged.connect(self._on_custom_server_field_edited)

        main_layout.addStretch()

        self.stack.addWidget(panel)

    def build_other_agent_settings(self):
        panel, main_layout, _ = self.create_panel_container("Other Agent Settings")

        # Agent Setup Card
        card1, layout1 = self.create_card_container()
        lbl_agent_setup = QLabel("<b>Agent Setup</b>")
        lbl_agent_setup.setStyleSheet(
            "background-color: transparent; font-size: 16px;")
        layout1.addWidget(lbl_agent_setup)

        self.ui_low_token_mode = QCheckBox("Low Token Mode")
        layout1.addWidget(self.ui_low_token_mode)
        layout1.addWidget(self.create_tip(
            "Use Low Token Mode when using a free-tier Gemini API key for best results. It disables high quality voice and multimodal input, it uses the cheaper Gemini Lite model, and it reduces token expenditure in general where possible."))

        layout1.addWidget(QLabel("Maximum Short-Term Memories:"))
        self.ui_max_memories = QSpinBox()
        self.ui_max_memories.setFocusPolicy(Qt.StrongFocus)
        self.ui_max_memories.wheelEvent = lambda event: event.ignore()
        self.ui_max_memories.setRange(1, 1000)
        self.ui_max_memories.setValue(24)
        layout1.addWidget(self.ui_max_memories)
        layout1.addWidget(self.create_tip(
            "This increases token use and can potentially cause context bloat."))

        layout1.addWidget(QLabel("Fatigue Limit (Token Usage Limit):"))
        self.ui_agency_limit_val = QLabel("400,000 tokens")
        layout1.addWidget(self.ui_agency_limit_val)
        self.ui_agency_limit = QSlider(Qt.Horizontal)
        self.ui_agency_limit.setFocusPolicy(Qt.StrongFocus)
        self.ui_agency_limit.wheelEvent = lambda event: event.ignore()
        self.ui_agency_limit.setRange(50000, 2000000)
        self.ui_agency_limit.setSingleStep(25000)
        self.ui_agency_limit.setPageStep(25000)
        self.ui_agency_limit.setValue(400000)
        self.ui_agency_limit.valueChanged.connect(
            lambda v: self.ui_agency_limit_val.setText(f"{v - (v % 25000):,} tokens"))
        layout1.addWidget(self.ui_agency_limit)
        layout1.addWidget(self.create_tip(
            "Sets the maximum token consumption before the agent becomes fully fatigued and must execute an autonomous sleep cycle to consolidate memories and reset context. Default: 400,000 tokens.<br><i>Tip: Most modern models support 500k to 1M+ tokens, but some models or providers have smaller context windows. Ensure your limit leaves enough room in your model's context window for a sleep cycle to run without interruption.</i>"))

        self.ui_quiet_hours_enabled = QCheckBox("Enable Circadian Quiet Hours (Overnight Auto-Sleep)")
        self.ui_quiet_hours_enabled.setChecked(True)
        layout1.addWidget(self.ui_quiet_hours_enabled)

        qh_row = QHBoxLayout()
        qh_row.addWidget(QLabel("Quiet Hours Window:"))
        self.ui_quiet_hours_start = QTimeEdit()
        self.ui_quiet_hours_start.setDisplayFormat("HH:mm")
        self.ui_quiet_hours_start.setTime(QTime(22, 0))
        qh_row.addWidget(self.ui_quiet_hours_start)
        qh_row.addWidget(QLabel("to"))
        self.ui_quiet_hours_end = QTimeEdit()
        self.ui_quiet_hours_end.setDisplayFormat("HH:mm")
        self.ui_quiet_hours_end.setTime(QTime(6, 0))
        qh_row.addWidget(self.ui_quiet_hours_end)
        qh_row.addStretch()
        layout1.addLayout(qh_row)

        def _sync_quiet_hours_inputs(checked: bool):
            self.ui_quiet_hours_start.setEnabled(bool(checked))
            self.ui_quiet_hours_end.setEnabled(bool(checked))

        self.ui_quiet_hours_enabled.toggled.connect(_sync_quiet_hours_inputs)
        layout1.addWidget(self.create_tip(
            "During quiet hours, unattended non-empty sessions automatically consolidate after ~25 minutes of inactivity so agents wake up refreshed each morning without interrupting active chats."))

        main_layout.addWidget(card1)

        # Desktop Control Card
        card_desktop, layout_desktop = self.create_card_container()
        lbl_desktop = QLabel("<b>Desktop Control (GUI Automation)</b>")
        lbl_desktop.setStyleSheet(
            "background-color: transparent; font-size: 16px;")
        layout_desktop.addWidget(lbl_desktop)

        self._desktop_engram_active = True
        self.ui_use_desktop = QCheckBox("Allow desktop interactions")
        self.ui_use_desktop.setChecked(True)
        layout_desktop.addWidget(self.ui_use_desktop)
        self.ui_desktop_engram_notice = QLabel(
            "Desktop Engram is deactivated for this agent in Engram Manager."
        )
        self.ui_desktop_engram_notice.setWordWrap(True)
        self.ui_desktop_engram_notice.setStyleSheet(
            "color: #E09F3E; font-size: 12px; background-color: transparent;"
        )
        self.ui_desktop_engram_notice.hide()
        layout_desktop.addWidget(self.ui_desktop_engram_notice)
        layout_desktop.addWidget(self.create_tip(
            "When checked, this agent can click, drag, scroll, and type on your desktop. "
            "When unticked, the Desktop tool remains active in view-only mode (screen viewing only—no mouse or keyboard control). "
            "To completely remove Desktop access for this agent, deactivate the Desktop Engram in Engram Manager."))

        self.ui_desktop_persist_session = QCheckBox("Remember Screen & Input Permission (Persist Session)")
        self.ui_desktop_persist_session.setChecked(True)
        layout_desktop.addWidget(self.ui_desktop_persist_session)

        layout_desktop.addWidget(QLabel("Global Override Shortcut:"))
        self.ui_desktop_override_shortcut = QLineEdit("CTRL+SHIFT+Escape")
        layout_desktop.addWidget(self.ui_desktop_override_shortcut)
        layout_desktop.addWidget(self.create_tip(
            "System-wide emergency stop shortcut registered with the desktop portal (default: CTRL+SHIFT+Escape)."))

        desktop_nums_row = QHBoxLayout()
        desktop_nums_row.addWidget(QLabel("Screenshot Max Dimension (px):"))
        self.ui_desktop_screenshot_max_dim = QSpinBox()
        self.ui_desktop_screenshot_max_dim.setFocusPolicy(Qt.StrongFocus)
        self.ui_desktop_screenshot_max_dim.wheelEvent = lambda event: event.ignore()
        self.ui_desktop_screenshot_max_dim.setRange(256, 4096)
        self.ui_desktop_screenshot_max_dim.setSingleStep(64)
        self.ui_desktop_screenshot_max_dim.setValue(854)
        desktop_nums_row.addWidget(self.ui_desktop_screenshot_max_dim)

        desktop_nums_row.addWidget(QLabel("Idle Timeout:"))
        self.ui_desktop_idle_timeout = QSpinBox()
        self.ui_desktop_idle_timeout.setFocusPolicy(Qt.StrongFocus)
        self.ui_desktop_idle_timeout.wheelEvent = lambda event: event.ignore()
        self.ui_desktop_idle_timeout.setRange(0, 120)
        self.ui_desktop_idle_timeout.setSuffix(" min")
        self.ui_desktop_idle_timeout.setValue(10)
        desktop_nums_row.addWidget(self.ui_desktop_idle_timeout)
        desktop_nums_row.addStretch()
        layout_desktop.addLayout(desktop_nums_row)

        desktop_token_row = QHBoxLayout()
        self.ui_desktop_reset_token_btn = QPushButton("Reset Saved Screen Permission")
        self.ui_desktop_reset_token_btn.clicked.connect(self.on_reset_desktop_restore_token)
        desktop_token_row.addWidget(self.ui_desktop_reset_token_btn)
        self.ui_desktop_token_status = QLabel("")
        self.ui_desktop_token_status.setStyleSheet("color: #AAA; font-size: 12px; background-color: transparent;")
        desktop_token_row.addWidget(self.ui_desktop_token_status, 1)
        layout_desktop.addLayout(desktop_token_row)

        def _sync_desktop_inputs(checked: bool = True):
            del checked
            engram_active = bool(getattr(self, "_desktop_engram_active", True))
            self.ui_use_desktop.setEnabled(engram_active)
            if hasattr(self, "ui_desktop_engram_notice"):
                self.ui_desktop_engram_notice.setVisible(not engram_active)
            self.ui_desktop_persist_session.setEnabled(engram_active)
            self.ui_desktop_override_shortcut.setEnabled(engram_active)
            self.ui_desktop_screenshot_max_dim.setEnabled(engram_active)
            self.ui_desktop_idle_timeout.setEnabled(engram_active)
            self.ui_desktop_reset_token_btn.setEnabled(engram_active)

        self._sync_desktop_inputs = _sync_desktop_inputs
        self.ui_use_desktop.toggled.connect(_sync_desktop_inputs)
        main_layout.addWidget(card_desktop)

        main_layout.addStretch()

        self.stack.addWidget(panel)

    def build_system_settings(self):
        panel, main_layout, _ = self.create_panel_container("System Settings")

        # Global User Profile Card
        card, layout = self.create_card_container()
        lbl_user_info = QLabel("<b>User Profile</b>")
        lbl_user_info.setStyleSheet(
            "background-color: transparent; font-size: 16px;")
        layout.addWidget(lbl_user_info)

        layout.addWidget(QLabel("User Full Name:"))
        self.ui_user_full_name = QLineEdit()
        layout.addWidget(self.ui_user_full_name)
        layout.addWidget(self.create_tip(
            "The primary user or system administrator name for Open Amity."))

        layout.addWidget(QLabel("User Phone Number:"))
        self.ui_user_phone_number = QLineEdit()
        layout.addWidget(self.ui_user_phone_number)
        layout.addWidget(self.create_tip(
            "The user's contact phone number including international dialling code."))

        layout.addWidget(QLabel("User Email:"))
        self.ui_user_email = QLineEdit()
        layout.addWidget(self.ui_user_email)
        layout.addWidget(self.create_tip(
            "The primary user email address for notifications and contact."))

        main_layout.addWidget(card)

        # Backup & Restore Card
        card_backup, layout_backup = self.create_card_container()
        lbl_backup_info = QLabel("<b>Backup & Restore</b>")
        lbl_backup_info.setStyleSheet(
            "background-color: transparent; font-size: 16px;")
        layout_backup.addWidget(lbl_backup_info)

        layout_backup.addWidget(QLabel("Backup Location:"))
        backup_loc_layout = QHBoxLayout()
        self.ui_backup_location = QLineEdit()
        btn_browse_backup = QPushButton("Browse...")
        btn_browse_backup.clicked.connect(self.on_browse_backup_location)
        backup_loc_layout.addWidget(self.ui_backup_location, 1)
        backup_loc_layout.addWidget(btn_browse_backup)
        layout_backup.addLayout(backup_loc_layout)
        layout_backup.addWidget(self.create_tip(
            "Default directory for storing Open Amity Agent (.oaa) snapshot backups."))

        btns_layout = QHBoxLayout()
        btn_create_backups = QPushButton("Create Backups")
        btn_create_backups.setStyleSheet(
            f"background-color: {PRIMARY_ACCENT_COLOR}; color: #FFF; font-weight: bold; border-radius: 5px; padding: 8px 16px;")
        btn_create_backups.clicked.connect(self.on_create_backups_clicked)

        btn_restore_agent = QPushButton("Restore Agent")
        btn_restore_agent.setStyleSheet(
            "background-color: #444; color: #FFF; font-weight: bold; border-radius: 5px; padding: 8px 16px;")
        btn_restore_agent.clicked.connect(self.on_restore_agent_clicked)

        btns_layout.addWidget(btn_create_backups)
        btns_layout.addWidget(btn_restore_agent)
        btns_layout.addStretch()
        layout_backup.addLayout(btns_layout)

        main_layout.addWidget(card_backup)

        # Pulse Hook Server Card
        card_hooks, layout_hooks = self.create_card_container()
        lbl_hooks_info = QLabel("<b>Pulse Hook Server (External Integrations)</b>")
        lbl_hooks_info.setStyleSheet(
            "background-color: transparent; font-size: 16px;")
        layout_hooks.addWidget(lbl_hooks_info)

        self.ui_hooks_enabled = QCheckBox("Enable Pulse Hook HTTP Server")
        self.ui_hooks_enabled.setStyleSheet("QCheckBox { color: #DDD; font-size: 13px; font-weight: bold; }")
        layout_hooks.addWidget(self.ui_hooks_enabled)
        layout_hooks.addWidget(self.create_tip(
            "Allows third-party apps, Home Assistant, webhooks, and IoT services to securely inject pulses into agent pulse databases."))

        hooks_net_layout = QHBoxLayout()
        hooks_net_layout.addWidget(QLabel("Listen Host:"))
        self.ui_hooks_host = QLineEdit()
        hooks_net_layout.addWidget(self.ui_hooks_host, 2)

        hooks_net_layout.addWidget(QLabel("Port:"))
        self.ui_hooks_port = QLineEdit()
        hooks_net_layout.addWidget(self.ui_hooks_port, 1)

        layout_hooks.addLayout(hooks_net_layout)
        layout_hooks.addWidget(self.create_tip(
            "Default is 127.0.0.1 on port 7965. Endpoints: POST /api/v1/agents/<UID>/pulses, GET /api/v1/health."))

        main_layout.addWidget(card_hooks)
        main_layout.addStretch()

        self.stack.addWidget(panel)

    def _is_desktop_engram_enabled_for_current_agent(self) -> bool:
        agent_id = getattr(self.settings, "agent_id", None) if self.settings is not None else None
        if not agent_id:
            return True
        try:
            from core.engram_manager import EngramManager
            em = EngramManager()
            state = em.load_agent_state(agent_id)
            disabled = set(state.get("disabled_engrams", []) or [])
            return "desktop" not in disabled
        except Exception:
            return True

    def on_reset_desktop_restore_token(self):
        if self.settings is not None:
            self.settings.set("core.desktop.restore_token", "")
            self.settings.save()
        if hasattr(self, "ui_desktop_token_status"):
            self.ui_desktop_token_status.setText("Saved screen permission cleared.")

    def on_browse_backup_location(self):
        current_loc = self.ui_backup_location.text().strip() or "~/Documents/OpenAmity/Backups"
        start_dir = os.path.expanduser(current_loc)
        if not os.path.exists(start_dir):
            start_dir = os.path.expanduser("~")

        selected_dir = QFileDialog.getExistingDirectory(self, "Select Backup Location", start_dir)
        if selected_dir:
            self.ui_backup_location.setText(selected_dir)

    def on_create_backups_clicked(self):
        if not self.agent_manager:
            from core.agent_manager import AgentManager
            self.agent_manager = AgentManager()

        dest_dir = self.ui_backup_location.text().strip() or "~/Documents/OpenAmity/Backups"
        dialog = AgentBackupSelectionDialog(self.agent_manager, dest_dir=dest_dir, parent=self)
        dialog.exec()

    def on_restore_agent_clicked(self):
        dest_dir = self.ui_backup_location.text().strip() or "~/Documents/OpenAmity/Backups"
        start_dir = os.path.expanduser(dest_dir)
        if not os.path.exists(start_dir):
            start_dir = os.path.expanduser("~")

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Open Amity Agent Backup",
            start_dir,
            "Open Amity Agent (*.oaa);;All Files (*)"
        )

        if not file_path:
            return

        from core.backup_manager import inspect_backup, restore_agent_backup
        info = inspect_backup(file_path)
        if not info.get("valid"):
            QMessageBox.critical(self, "Invalid Backup", f"Cannot restore backup file:\n{info.get('error')}")
            return

        uid = info.get("uid")

        if not self.agent_manager:
            from core.agent_manager import AgentManager
            self.agent_manager = AgentManager()

        existing_aid = self.agent_manager.get_agent_id_by_uid(uid)
        if existing_aid:
            existing_name = self.agent_manager.get_agent_name(existing_aid)
            reply = QMessageBox.warning(
                self,
                "Confirm Overwrite / Rollback",
                f"An agent with UID '{uid}' ('{existing_name}') already exists in Open Amity.\n\n"
                f"Restoring this backup will completely overwrite and replace the existing agent, "
                f"permanently deleting all of its current state and memories.\n\n"
                f"Are you sure you want to proceed?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return

        success, msg, details = restore_agent_backup(file_path, agent_manager=self.agent_manager)
        if success:
            QMessageBox.information(self, "Agent Restored", msg)
            self.agent_restored.emit(details["agent_id"], details["is_rollback"])
        else:
            QMessageBox.critical(self, "Restore Failed", msg)

    def _on_email_preset_changed(self):
        if self._is_loading:
            return
        preset_name = self.ui_email_provider.currentText()
        preset = EMAIL_PRESETS.get(preset_name)
        if not preset:
            return

        if preset_name != "Custom (IMAP / SMTP)":
            self.ui_email_imap_host.setText(preset["imap_host"])
            self.ui_email_imap_port.setText(preset["imap_port"])
            idx_i = self.ui_email_imap_security.findText(preset["imap_sec"])
            if idx_i >= 0:
                self.ui_email_imap_security.setCurrentIndex(idx_i)

            self.ui_email_smtp_host.setText(preset["smtp_host"])
            self.ui_email_smtp_port.setText(preset["smtp_port"])
            idx_s = self.ui_email_smtp_security.findText(preset["smtp_sec"])
            if idx_s >= 0:
                self.ui_email_smtp_security.setCurrentIndex(idx_s)

        tip_text = preset.get("tip", "Configure standard IMAP and SMTP server settings below.")
        self.ui_email_auth_tip.setText(f"<i>Tip: {tip_text}</i>")

        if hasattr(self, 'ui_email_delete_from_server'):
            is_cloud = preset_name in ["Gmail / Google Workspace", "Outlook / Microsoft 365"]
            self.ui_email_delete_from_server.setChecked(not is_cloud)

        self._update_advanced_summary()

    def _on_email_address_changed(self):
        if self._is_loading:
            return
        email_val = self.ui_email_address.text().strip()
        if email_val:
            detected = detect_provider_from_email(email_val)
            current_preset = self.ui_email_provider.currentText()
            if current_preset in ["Custom (IMAP / SMTP)", "Gmail / Google Workspace"]:
                p_idx = self.ui_email_provider.findText(detected)
                if p_idx >= 0 and p_idx != self.ui_email_provider.currentIndex():
                    self.ui_email_provider.setCurrentIndex(p_idx)

    def _toggle_email_password_visibility(self):
        if self.ui_email_password.echoMode() == QLineEdit.Password:
            self.ui_email_password.setEchoMode(QLineEdit.Normal)
            self.ui_email_pass_toggle_btn.setText("🔒")
        else:
            self.ui_email_password.setEchoMode(QLineEdit.Password)
            self.ui_email_pass_toggle_btn.setText("👁")

    def _on_email_auth_type_radio_changed(self):
        is_oauth = self.ui_email_auth_oauth_radio.isChecked()
        self.ui_email_password_container.setVisible(not is_oauth)
        self.ui_email_oauth_container.setVisible(is_oauth)

    def _toggle_advanced_email_settings(self):
        is_visible = self.ui_email_adv_container.isHidden()
        self.ui_email_adv_container.setVisible(is_visible)
        self._update_advanced_summary()

    def _toggle_advanced_email_pulse_settings(self):
        is_visible = self.ui_email_pulse_adv_container.isHidden()
        self.ui_email_pulse_adv_container.setVisible(is_visible)
        arrow = "▼" if is_visible else "▶"
        self.ui_email_pulse_adv_toggle_btn.setText(f"{arrow} Advanced Email Settings")

    def _toggle_advanced_whatsapp_settings(self):
        is_visible = self.ui_whatsapp_adv_container.isHidden()
        self.ui_whatsapp_adv_container.setVisible(is_visible)
        arrow = "▼" if is_visible else "▶"
        self.ui_whatsapp_adv_toggle_btn.setText(f"{arrow} Advanced Whatsapp Settings")

    def _update_advanced_summary(self):
        imap_h = self.ui_email_imap_host.text().strip() or "host"
        imap_p = self.ui_email_imap_port.text().strip() or "993"
        smtp_h = self.ui_email_smtp_host.text().strip() or "host"
        smtp_p = self.ui_email_smtp_port.text().strip() or "465"
        arrow = "▶" if self.ui_email_adv_container.isHidden() else "▼"
        self.ui_email_adv_toggle_btn.setText(f"{arrow} Advanced Server Settings ({imap_h}:{imap_p} • {smtp_h}:{smtp_p})")

    def _on_custom_server_field_edited(self):
        self._update_advanced_summary()

    def _on_test_email_connection(self):
        self.ui_email_test_btn.setEnabled(False)
        self.ui_email_test_status.setText("<font color='#FFA500'>🔄 Testing IMAP and SMTP connections...</font>")

        auth_type = "oauth2" if self.ui_email_auth_oauth_radio.isChecked() else "password"
        self._email_test_worker = EmailConnectionTestWorker(
            host_imap=self.ui_email_imap_host.text(),
            port_imap=self.ui_email_imap_port.text(),
            sec_imap=self.ui_email_imap_security.currentText(),
            host_smtp=self.ui_email_smtp_host.text(),
            port_smtp=self.ui_email_smtp_port.text(),
            sec_smtp=self.ui_email_smtp_security.currentText(),
            username=self.ui_email_address.text(),
            password=self.ui_email_password.text(),
            auth_type=auth_type,
            client_id=self.ui_email_oauth_client_id.text(),
            client_secret=self.ui_email_oauth_client_secret.text(),
            refresh_token=self.ui_email_oauth_refresh_token.text(),
            custom_user=self.ui_email_username.text(),
            parent=self
        )
        self._email_test_worker.finished_signal.connect(self._handle_email_test_result)
        self._email_test_worker.start()

    def _handle_email_test_result(self, success, msg):
        self.ui_email_test_btn.setEnabled(True)
        if success:
            self.ui_email_test_status.setText(f"<font color='#4CAF50'><b>✓ Connection Verified:</b> {msg}</font>")
        else:
            self.ui_email_test_status.setText(f"<font color='#F44336'><b>✗ Connection Failed:</b> {msg}</font>")

    def _on_start_email_oauth(self):
        client_id = self.ui_email_oauth_client_id.text().strip()
        client_secret = self.ui_email_oauth_client_secret.text().strip()
        if not client_id or not client_secret:
            self.ui_email_oauth_status.setText(
                "<font color='#F44336'>Please enter both OAuth 2.0 Client ID and Client Secret first.</font>")
            return

        self.ui_email_oauth_btn.setEnabled(False)
        self.ui_email_oauth_status.setText(
            "<font color='#FFA500'>Opening browser for authorization... Please complete login.</font>")

        def run():
            success, data = execute_desktop_oauth_flow(client_id, client_secret)
            if success:
                token = data.get("refresh_token") or data.get("access_token", "")
                self.oauth_finished.emit(True, "Authorization successful!", token)
            else:
                err = data.get("error", "Authorization failed.")
                self.oauth_finished.emit(False, str(err), "")

        threading.Thread(target=run, daemon=True).start()

    def _on_paste_email_oauth_code(self):
        client_id = self.ui_email_oauth_client_id.text().strip()
        client_secret = self.ui_email_oauth_client_secret.text().strip()
        if not client_id or not client_secret:
            self.ui_email_oauth_status.setText(
                "<font color='#F44336'>Please enter both OAuth 2.0 Client ID and Client Secret first.</font>")
            return

        text, ok = QInputDialog.getText(
            self, "Paste OAuth Code or URL",
            "Paste the redirect URL (http://localhost:8080/callback?code=...) or authorization code:")
        if not ok or not text.strip():
            return

        self.ui_email_oauth_status.setText("<font color='#FFA500'>Exchanging code for tokens...</font>")
        success, data = exchange_authorization_code(client_id, client_secret, text.strip())
        if success:
            token = data.get("refresh_token") or data.get("access_token", "")
            self._handle_oauth_result(True, "Authorization code exchanged successfully!", token)
        else:
            err = data.get("error", "Code exchange failed.")
            self._handle_oauth_result(False, str(err), "")

    def _handle_oauth_result(self, success, msg, token):
        self.ui_email_oauth_btn.setEnabled(True)
        if success:
            if token:
                self.ui_email_oauth_refresh_token.setText(token)
            self.ui_email_oauth_status.setText(
                f"<font color='#4CAF50'>{msg}</font>")
        else:
            self.ui_email_oauth_status.setText(
                f"<font color='#F44336'>{msg}</font>")

    def create_tip(self, text):
        lbl = QLabel(f"<i>Tip: {text}</i>")
        lbl.setStyleSheet(
            "color: #888; font-size: 12px; margin-bottom: 10px; background-color: transparent;")
        lbl.setTextFormat(Qt.RichText)
        lbl.setTextInteractionFlags(Qt.TextBrowserInteraction)
        lbl.setOpenExternalLinks(True)
        lbl.setWordWrap(True)
        return lbl

    def create_list_controls(self, list_widget, add_text, dialog_title=None, dialog_prompt=None):
        layout = QHBoxLayout()
        btn_label = f"+ {add_text}" if not add_text.startswith("+") else add_text
        add_btn = QPushButton(btn_label)
        rem_btn = QPushButton("Remove Selected")

        add_btn.setCursor(Qt.PointingHandCursor)
        rem_btn.setCursor(Qt.PointingHandCursor)

        add_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {BG_BUTTON};
                color: #FFFFFF;
                border: 1px solid {BORDER_BUTTON};
                border-radius: 5px;
                padding: 6px 14px;
                font-size: 13px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {BG_BUTTON_HOVER};
                border-color: {PRIMARY_ACCENT_COLOR};
                color: #FFFFFF;
            }}
            QPushButton:pressed {{
                background-color: {BG_BUTTON_PRESSED};
            }}
        """)

        rem_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: transparent;
                color: {TEXT_MUTED};
                border: 1px solid {BORDER_COLOR};
                border-radius: 5px;
                padding: 6px 14px;
                font-size: 13px;
            }}
            QPushButton:hover {{
                background-color: {BG_BUTTON};
                border-color: {BORDER_BUTTON};
                color: {TEXT_PRIMARY};
            }}
            QPushButton:pressed {{
                background-color: {BG_BUTTON_PRESSED};
            }}
        """)

        add_btn.clicked.connect(lambda: self.add_to_list(list_widget, dialog_title, dialog_prompt))
        rem_btn.clicked.connect(lambda: self.remove_from_list(list_widget))

        layout.addWidget(add_btn)
        layout.addWidget(rem_btn)
        layout.addStretch()
        return layout

    def add_to_list(self, list_widget, dialog_title=None, dialog_prompt=None):
        title = dialog_title or "Add Item"
        prompt = dialog_prompt or "Enter new item:"
        text, ok = QInputDialog.getText(self, title, prompt)
        if ok and text and text.strip():
            list_widget.addItem(text.strip())

    def remove_from_list(self, list_widget):
        for item in list_widget.selectedItems():
            list_widget.takeItem(list_widget.row(item))

    def set_wizard_mode(self, enabled, allow_cancel=False):
        self.wizard_mode = bool(enabled)
        self.wizard_cancel_allowed = bool(enabled and allow_cancel)
        for btn in self.close_buttons:
            btn.setVisible(not self.wizard_mode)
        if self.wizard_mode:
            for i, btn in enumerate(self.save_buttons):
                if i < 6:
                    btn.setText("Next")
                elif i == 6:
                    btn.setText("Finish")
                else:
                    btn.setText("Save")
            self._update_wizard_nav_buttons()
        else:
            for btn in self.save_buttons:
                btn.setText("Save")
            for btn in self.back_buttons:
                btn.setVisible(False)
            for btn in self.cancel_buttons:
                btn.setVisible(False)

    def _update_wizard_nav_buttons(self):
        for i, btn in enumerate(self.back_buttons):
            if self.wizard_mode and self.current_section_index == i:
                btn.setVisible(1 <= i <= 6)
            else:
                btn.setVisible(False)
        for i, btn in enumerate(self.cancel_buttons):
            if self.wizard_mode and self.wizard_cancel_allowed and self.current_section_index == i:
                btn.setVisible(0 <= i <= 6)
            else:
                btn.setVisible(False)

    def on_cancel_clicked(self):
        if not (self.wizard_mode and self.wizard_cancel_allowed):
            return
        if hasattr(self, '_sample_player') and self._sample_player:
            try:
                self._sample_player.stop()
            except Exception:
                pass
        self._cleanup_temp_samples()
        self.wizard_cancelled.emit()

    def on_back_clicked(self):
        if self.wizard_mode and self.current_section_index > 0:
            self.set_section(self.current_section_index - 1)

    def set_section(self, index):
        if 0 <= index < self.stack.count():
            self.current_section_index = index
            self.stack.setCurrentIndex(index)
            # Copy Gemini key to Agent Voice (index 4) if empty
            if index == 4:
                if hasattr(self, 'ui_gemini_tts_api_key') and not self.ui_gemini_tts_api_key.text().strip():
                    g_key = ""
                    if hasattr(self, 'ui_gemini_api_key'):
                        g_key = self.ui_gemini_api_key.text().strip()
                    if not g_key and hasattr(self, 'settings') and self.settings:
                        g_key = self.settings.get_env("GEMINI_API_KEY", "")
                    if g_key:
                        self.ui_gemini_tts_api_key.setText(g_key)
                        self._last_synced_gemini_voice_key = g_key
            # Auto-fill media provider keys from Cognitive Provider / Agent Voice / settings if empty when entering Media Provider (index 5)
            elif index == 5:
                if hasattr(self, 'ui_media_gemini_api_key') and not self.ui_media_gemini_api_key.text().strip():
                    g_key = ""
                    if hasattr(self, 'ui_gemini_api_key'):
                        g_key = self.ui_gemini_api_key.text().strip()
                    if not g_key and hasattr(self, 'ui_gemini_tts_api_key'):
                        g_key = self.ui_gemini_tts_api_key.text().strip()
                    if not g_key and hasattr(self, 'settings') and self.settings:
                        g_key = self.settings.get_env("GEMINI_API_KEY", "") or self.settings.get_env("GEMINI_TTS_API_KEY", "")
                    if g_key:
                        self.ui_media_gemini_api_key.setText(g_key)
                        self._last_synced_gemini_key = g_key
                if hasattr(self, 'ui_media_openrouter_api_key') and not self.ui_media_openrouter_api_key.text().strip():
                    o_key = ""
                    if hasattr(self, 'ui_openrouter_api_key'):
                        o_key = self.ui_openrouter_api_key.text().strip()
                    if not o_key and hasattr(self, 'settings') and self.settings:
                        o_key = self.settings.get_env("OPENROUTER_API_KEY", "")
                    if o_key:
                        self.ui_media_openrouter_api_key.setText(o_key)
                        self._last_synced_openrouter_key = o_key
            if self.wizard_mode:
                self._update_wizard_nav_buttons()

    def request_close(self):
        if hasattr(self, '_sample_player') and self._sample_player:
            try:
                self._sample_player.stop()
            except Exception:
                pass
        self._cleanup_temp_samples()
        if not self.wizard_mode:
            self.save_settings()
            self.close_requested.emit()

    def _get_provider_radio(self, provider_id: str):
        radio_map = {
            "gemini": getattr(self, "ui_use_gemini_api", None),
            "claude": getattr(self, "ui_use_claude_api", None),
            "chatgpt": getattr(self, "ui_use_chatgpt_api", None),
            "deepseek": getattr(self, "ui_use_deepseek_api", None),
            "openrouter": getattr(self, "ui_use_openrouter_api", None),
        }
        return radio_map.get(provider_id)

    def _select_provider(self, provider_id: str):
        target_radio = self._get_provider_radio(provider_id)
        if target_radio and not target_radio.isChecked():
            target_radio.setChecked(True)
        self._update_provider_accordion(provider_id)

    def _on_provider_radio_toggled(self, provider_id: str, checked: bool):
        if checked:
            self._update_provider_accordion(provider_id)

    def _update_provider_accordion(self, selected_provider_id: str):
        if not hasattr(self, "provider_cards"):
            return
        for pid, card in self.provider_cards.items():
            card.set_expanded(pid == selected_provider_id)

    def _sync_gemini_key_to_voice(self, text: str):
        if not hasattr(self, 'ui_gemini_tts_api_key'):
            return
        old_val = getattr(self, '_last_synced_gemini_voice_key', '')
        current_voice = self.ui_gemini_tts_api_key.text()
        if not current_voice or current_voice == old_val:
            self.ui_gemini_tts_api_key.setText(text)
            self._last_synced_gemini_voice_key = text

    def _sync_gemini_key_to_media(self, text: str):
        if not hasattr(self, 'ui_media_gemini_api_key'):
            return
        old_val = getattr(self, '_last_synced_gemini_key', '')
        current_media = self.ui_media_gemini_api_key.text()
        if not current_media or current_media == old_val:
            self.ui_media_gemini_api_key.setText(text)
            self._last_synced_gemini_key = text

    def _sync_openrouter_key_to_media(self, text: str):
        if not hasattr(self, 'ui_media_openrouter_api_key'):
            return
        old_val = getattr(self, '_last_synced_openrouter_key', '')
        current_media = self.ui_media_openrouter_api_key.text()
        if not current_media or current_media == old_val:
            self.ui_media_openrouter_api_key.setText(text)
            self._last_synced_openrouter_key = text

    def _select_media_provider(self, provider_id: str = None):
        if provider_id == self.selected_media_provider:
            # User clicked the header of the selected provider to collapse it and select no provider
            self.selected_media_provider = ""
        else:
            self.selected_media_provider = provider_id or ""
        self._update_media_accordion(self.selected_media_provider)

    def _update_media_accordion(self, selected_provider_id: str):
        if not hasattr(self, "media_cards"):
            return
        for pid, card in self.media_cards.items():
            card.set_expanded(pid == selected_provider_id)


    @staticmethod
    def _load_cached_openrouter_models() -> list:
        try:
            from config import paths
        except ImportError:
            import paths
        cache_file = paths.get_openrouter_models_cache_file()
        default_file = paths.get_default_openrouter_models_file()

        for target in (cache_file, default_file):
            if target and os.path.exists(target):
                try:
                    with open(target, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    models = data.get("models", []) if isinstance(data, dict) else data
                    if isinstance(models, list) and models:
                        if target == default_file and cache_file and not os.path.exists(cache_file):
                            SettingsPanelWidget._save_cached_openrouter_models(models)
                        return models
                except Exception as e:
                    logging.getLogger("gui.SettingsPanel").warning(
                        f"Error loading OpenRouter models from {target}: {e}")

        # Fallback to hardcoded list
        cfg = PROVIDER_MODELS.get("openrouter", {})
        return list(cfg.get("models", []))

    @staticmethod
    def _save_cached_openrouter_models(models: list) -> bool:
        if not models or not isinstance(models, list):
            return False
        try:
            from config import paths
        except ImportError:
            import paths
        try:
            from core.file_utils import atomic_json_write
        except ImportError:
            from file_utils import atomic_json_write

        saved = False

        # 1. Save to writable user cache directory
        try:
            cache_file = paths.get_openrouter_models_cache_file()
            atomic_json_write(cache_file, models, indent=2)
            saved = True
            logging.getLogger("gui.SettingsPanel").info(
                f"Successfully cached {len(models)} OpenRouter models to {cache_file}")
        except Exception as e:
            logging.getLogger("gui.SettingsPanel").warning(
                f"Failed to save OpenRouter models to user cache: {e}")

        # 2. Overwrite the shipped default list if writable
        try:
            default_file = paths.get_default_openrouter_models_file()
            if default_file:
                atomic_json_write(default_file, models, indent=2)
                saved = True
                logging.getLogger("gui.SettingsPanel").info(
                    f"Successfully overwrote shipped OpenRouter models in {default_file}")
        except Exception as e:
            # Expected on read-only environments (e.g., Flatpak /app)
            logging.getLogger("gui.SettingsPanel").debug(
                f"Could not overwrite default OpenRouter models file: {e}")

        return saved

    def _fetch_openrouter_models(self):
        if not hasattr(self, 'ui_openrouter_fetch_btn'):
            return
        self.ui_openrouter_fetch_btn.setEnabled(False)
        self.ui_openrouter_fetch_btn.setText("⏳")
        if hasattr(self, 'ui_openrouter_fetch_status'):
            self.ui_openrouter_fetch_status.setText("Fetching models...")

        api_key = self.ui_openrouter_api_key.text().strip() if hasattr(self, 'ui_openrouter_api_key') else ""
        from core.openrouter_worker import OpenRouterWorker

        def worker():
            try:
                models = OpenRouterWorker.fetch_available_models(api_key=api_key or None)
                self.openrouter_models_fetched.emit(models, None)
            except Exception as e:
                logging.getLogger("gui.SettingsPanel").warning(f"Failed to fetch OpenRouter models: {e}")
                self.openrouter_models_fetched.emit([], str(e))

        t = threading.Thread(target=worker, daemon=True)
        self._fetch_models_thread = t
        t.start()
        return t

    def _on_openrouter_models_fetched(self, models: list, error: str = None):
        if hasattr(self, 'ui_openrouter_fetch_btn'):
            self.ui_openrouter_fetch_btn.setEnabled(True)
            self.ui_openrouter_fetch_btn.setText("🔄")

        if error:
            if hasattr(self, 'ui_openrouter_fetch_status'):
                self.ui_openrouter_fetch_status.setText(f"❌ Error: {error}")
            return

        if not models:
            if hasattr(self, 'ui_openrouter_fetch_status'):
                self.ui_openrouter_fetch_status.setText("No models found.")
            return

        # Permanently cache the fetched models, overwriting the provided list
        self._save_cached_openrouter_models(models)

        cur_pow_model = self._get_openrouter_current_value("powerful_model")
        cur_p_model = self._get_openrouter_current_value("model")
        cur_l_model = self._get_openrouter_current_value("light_model")

        self._openrouter_powerful_models_list = list(models)
        self._openrouter_models_list = list(models)
        self._openrouter_light_models_list = list(models)

        self._refresh_openrouter_provider_dropdowns()

        if cur_pow_model:
            self._select_openrouter_model_by_slug("powerful_model", cur_pow_model)
        if cur_p_model:
            self._select_openrouter_model_by_slug("model", cur_p_model)
        if cur_l_model:
            self._select_openrouter_model_by_slug("light_model", cur_l_model)

        providers_count = max(0, len(self._get_openrouter_providers(models)) - 1)
        if hasattr(self, 'ui_openrouter_fetch_status'):
            self.ui_openrouter_fetch_status.setText(f"✓ Fetched {len(models)} models across {providers_count} providers.")

    def _load_cached_provider_models(self, provider_id: str) -> list:
        if provider_id == "openrouter":
            return self._load_cached_openrouter_models()
        try:
            from config import paths
        except ImportError:
            import paths
        cache_file = paths.get_provider_models_cache_file(provider_id)
        if cache_file and os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                loaded = data.get("models", []) if isinstance(data, dict) else data
                if isinstance(loaded, list) and loaded:
                    result = [m for m in loaded if m != "Custom..."]
                    result.append("Custom...")
                    return result
            except Exception as e:
                logging.getLogger("gui.SettingsPanel").warning(
                    f"Error loading cached {provider_id} models from {cache_file}: {e}")

        cfg = PROVIDER_MODELS.get(provider_id, {})
        return list(cfg.get("models", ["Custom..."]))

    def _save_cached_provider_models(self, provider_id: str, models: list) -> bool:
        if provider_id == "openrouter":
            return self._save_cached_openrouter_models(models)
        if not models or not isinstance(models, list):
            return False
        try:
            from config import paths
        except ImportError:
            import paths
        try:
            from core.file_utils import atomic_json_write
        except ImportError:
            from file_utils import atomic_json_write

        try:
            cache_file = paths.get_provider_models_cache_file(provider_id)
            clean_models = [m for m in models if m != "Custom..."]
            atomic_json_write(cache_file, clean_models, indent=2)
            logging.getLogger("gui.SettingsPanel").info(
                f"Successfully cached {len(clean_models)} {provider_id} models to {cache_file}")
            return True
        except Exception as e:
            logging.getLogger("gui.SettingsPanel").warning(
                f"Failed to save {provider_id} models to cache: {e}")
            return False

    def _fetch_provider_models(self, provider_id: str):
        if provider_id == "openrouter":
            return self._fetch_openrouter_models()

        btn = getattr(self, f"ui_{provider_id}_fetch_btn", None)
        status = getattr(self, f"ui_{provider_id}_fetch_status", None)
        if btn:
            btn.setEnabled(False)
            btn.setText("⏳")
        if status:
            status.setText("Fetching available models...")

        api_key_input = getattr(self, f"ui_{provider_id}_api_key", None)
        api_key = api_key_input.text().strip() if api_key_input else ""
        if not api_key and self.settings:
            env_map = {
                "gemini": "GEMINI_API_KEY",
                "claude": "ANTHROPIC_API_KEY",
                "chatgpt": "OPENAI_API_KEY",
                "deepseek": "DEEPSEEK_API_KEY",
            }
            env_var = env_map.get(provider_id, "")
            if env_var:
                api_key = self.settings.get_env(env_var, "")
            if not api_key and provider_id == "claude":
                api_key = self.settings.get_env("CLAUDE_API_KEY", "")

        if not api_key:
            if btn:
                btn.setEnabled(True)
                btn.setText("🔄")
            if status:
                status.setText("❌ Please enter an API key first.")
            return

        def worker():
            try:
                if provider_id == "gemini":
                    from core.gemini_worker import GeminiWorker
                    models = GeminiWorker.fetch_available_models(api_key=api_key)
                elif provider_id == "claude":
                    from core.claude_worker import ClaudeWorker
                    models = ClaudeWorker.fetch_available_models(api_key=api_key)
                elif provider_id == "chatgpt":
                    from core.chatgpt_worker import ChatGptWorker
                    models = ChatGptWorker.fetch_available_models(api_key=api_key)
                elif provider_id == "deepseek":
                    from core.deepseek_worker import DeepSeekWorker
                    models = DeepSeekWorker.fetch_available_models(api_key=api_key)
                else:
                    models = []
                self.provider_models_fetched.emit(provider_id, models, None)
            except Exception as e:
                logging.getLogger("gui.SettingsPanel").warning(
                    f"Failed to fetch {provider_id} models: {e}")
                self.provider_models_fetched.emit(provider_id, [], str(e))

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        return t

    def _on_provider_models_fetched(self, provider_id: str, models: list, error: str = None):
        if provider_id == "openrouter":
            self._on_openrouter_models_fetched(models, error)
            return

        btn = getattr(self, f"ui_{provider_id}_fetch_btn", None)
        status = getattr(self, f"ui_{provider_id}_fetch_status", None)
        if btn:
            btn.setEnabled(True)
            btn.setText("🔄")

        if error:
            if status:
                status.setText(f"❌ Error: {error}")
            return

        if not models:
            if status:
                status.setText("No models found.")
            return

        unique_models = []
        for m in models:
            if m and m != "Custom..." and m not in unique_models:
                unique_models.append(m)
        unique_models.append("Custom...")

        self._save_cached_provider_models(provider_id, unique_models)

        for tier_suffix, merge_existing in (("powerful_model", False), ("model", False), ("light_model", True)):
            combo = getattr(self, f"ui_{provider_id}_{tier_suffix}", None)
            custom = getattr(self, f"ui_{provider_id}_custom_{tier_suffix}", None)
            if not combo:
                continue
            cur_text = custom.text().strip() if (combo.currentText() == "Custom..." and custom) else combo.currentText()
            if merge_existing:
                existing_items = [combo.itemText(i) for i in range(combo.count()) if combo.itemText(i) != "Custom..."]
                items_to_set = list(dict.fromkeys(existing_items + [m for m in unique_models if m != "Custom..."]))
                items_to_set.append("Custom...")
            else:
                items_to_set = list(unique_models)
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items_to_set)
            idx = combo.findText(cur_text)
            if idx >= 0:
                combo.setCurrentIndex(idx)
                if custom:
                    custom.setVisible(False)
            else:
                c_idx = combo.findText("Custom...")
                if c_idx >= 0:
                    combo.setCurrentIndex(c_idx)
                if custom:
                    custom.setText(cur_text)
                    custom.setVisible(True)
            combo.blockSignals(False)
            self.configure_combobox(combo)

        if status:
            status.setText(f"✓ Fetched {len(unique_models) - 1} models.")

    def _parse_openrouter_model_slug(self, slug: str) -> tuple:
        if not slug or slug == "Custom...":
            return ("", slug or "")
        if "/" in slug:
            parts = slug.split("/", 1)
            return (parts[0], parts[1])
        from core.openrouter_worker import OpenRouterWorker
        norm = OpenRouterWorker._normalize_model_name(slug)
        if "/" in norm:
            parts = norm.split("/", 1)
            return (parts[0], slug)
        return ("other", slug)

    def _get_openrouter_providers(self, model_list: list) -> list:
        providers = set()
        for item in model_list:
            if not item or item == "Custom...":
                continue
            prov, _ = self._parse_openrouter_model_slug(item)
            if prov:
                providers.add(prov)
        sorted_provs = sorted(list(providers), key=lambda s: s.lower())
        return ["(All Providers)"] + sorted_provs

    def _openrouter_role_provider_attr(self, role: str) -> str:
        if role == "powerful_model":
            return "ui_openrouter_powerful_provider"
        if role == "light_model":
            return "ui_openrouter_light_provider"
        return "ui_openrouter_provider"

    def _refresh_openrouter_provider_dropdowns(self):
        role_specs = (
            ("powerful_model", "ui_openrouter_powerful_provider", "_openrouter_powerful_models_list", "anthropic"),
            ("model", "ui_openrouter_provider", "_openrouter_models_list", "xiaomi"),
            ("light_model", "ui_openrouter_light_provider", "_openrouter_light_models_list", "openai"),
        )
        for role, combo_attr, list_attr, pref_prov in role_specs:
            models_src = getattr(self, list_attr, None) or getattr(self, "_openrouter_models_list", [])
            provs = self._get_openrouter_providers(models_src)
            combo = getattr(self, combo_attr, None)
            if not combo:
                continue
            cur = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(provs)
            idx = combo.findText(cur)
            if idx >= 0:
                combo.setCurrentIndex(idx)
            elif pref_prov in provs:
                combo.setCurrentIndex(combo.findText(pref_prov))
            elif len(provs) > 1:
                combo.setCurrentIndex(1)
            combo.blockSignals(False)
            self.configure_combobox(combo)
            self._populate_openrouter_models_for_provider(role, combo.currentText())

    def _populate_openrouter_models_for_provider(self, role: str, selected_provider: str):
        combo_model = getattr(self, f"ui_openrouter_{role}", None)
        custom_model = getattr(self, f"ui_openrouter_custom_{role}", None)
        if not combo_model:
            return

        current_sel_text = combo_model.currentText()
        current_sel_data = combo_model.currentData()
        current_slug = current_sel_data or current_sel_text

        raw_list = getattr(self, f"_openrouter_{role}s_list", None) or getattr(self, "_openrouter_models_list", [])

        from core.openrouter_worker import OpenRouterWorker

        filtered_models = []  # list of (display_text, full_slug)
        seen_texts = set()
        for item in raw_list:
            if not item or item == "Custom...":
                continue
            prov, m_name = self._parse_openrouter_model_slug(item)
            full_slug = item if "/" in item else OpenRouterWorker._normalize_model_name(item)

            if selected_provider == "(All Providers)":
                d_text = item
            elif prov == selected_provider:
                d_text = m_name
            else:
                continue

            if d_text not in seen_texts:
                seen_texts.add(d_text)
                filtered_models.append((d_text, full_slug))

        combo_model.blockSignals(True)
        combo_model.clear()

        # Add models with (display_text, userData=full_slug)
        for d_text, slug in filtered_models:
            combo_model.addItem(d_text, slug)

        # Add Custom...
        combo_model.addItem("Custom...", "Custom...")

        # Restore selection
        target_idx = -1
        if current_slug and current_slug != "Custom...":
            for i in range(combo_model.count()):
                if combo_model.itemData(i) == current_slug or combo_model.itemText(i) in (current_sel_text, current_slug):
                    target_idx = i
                    break

        if target_idx >= 0:
            combo_model.setCurrentIndex(target_idx)
        else:
            if combo_model.count() > 1:
                combo_model.setCurrentIndex(0)
            else:
                c_idx = combo_model.findText("Custom...")
                if c_idx >= 0:
                    combo_model.setCurrentIndex(c_idx)

        combo_model.blockSignals(False)
        self.configure_combobox(combo_model)

        if custom_model:
            custom_model.setVisible(combo_model.currentText() == "Custom...")

    def _select_openrouter_model_by_slug(self, role: str, slug: str):
        combo_prov = getattr(self, self._openrouter_role_provider_attr(role), None)
        combo_model = getattr(self, f"ui_openrouter_{role}", None)
        custom_model = getattr(self, f"ui_openrouter_custom_{role}", None)
        if not combo_prov or not combo_model:
            return

        prov, m_name = self._parse_openrouter_model_slug(slug)
        from core.openrouter_worker import OpenRouterWorker
        full_slug = slug if "/" in slug else OpenRouterWorker._normalize_model_name(slug)

        prov_idx = combo_prov.findText(prov)
        if prov_idx >= 0:
            combo_prov.setCurrentIndex(prov_idx)
            m_idx = -1
            for i in range(combo_model.count()):
                if combo_model.itemData(i) == full_slug or combo_model.itemText(i) in (m_name, slug):
                    m_idx = i
                    break
            if m_idx >= 0:
                combo_model.setCurrentIndex(m_idx)
                if custom_model:
                    custom_model.setText("")
                    custom_model.setVisible(False)
            else:
                c_idx = combo_model.findText("Custom...")
                if c_idx >= 0:
                    combo_model.setCurrentIndex(c_idx)
                if custom_model:
                    custom_model.setText(slug)
                    custom_model.setVisible(True)
        else:
            all_idx = combo_prov.findText("(All Providers)")
            if all_idx >= 0:
                combo_prov.setCurrentIndex(all_idx)
                m_idx = -1
                for i in range(combo_model.count()):
                    if combo_model.itemData(i) == full_slug or combo_model.itemText(i) in (m_name, slug):
                        m_idx = i
                        break
                if m_idx >= 0:
                    combo_model.setCurrentIndex(m_idx)
                    if custom_model:
                        custom_model.setText("")
                        custom_model.setVisible(False)
                    return
            c_idx = combo_model.findText("Custom...")
            if c_idx >= 0:
                combo_model.setCurrentIndex(c_idx)
            if custom_model:
                custom_model.setText(slug)
                custom_model.setVisible(True)

    def _get_openrouter_current_value(self, role: str) -> str:
        combo_model = getattr(self, f"ui_openrouter_{role}", None)
        custom_model = getattr(self, f"ui_openrouter_custom_{role}", None)
        combo_prov = getattr(self, self._openrouter_role_provider_attr(role), None)
        if not combo_model:
            return ""
        if combo_model.currentText() == "Custom...":
            return custom_model.text().strip() if custom_model else ""
        data = combo_model.currentData()
        if data and data != "Custom...":
            return data
        text = combo_model.currentText().strip()
        prov = combo_prov.currentText().strip() if combo_prov else ""
        if prov and prov != "(All Providers)" and "/" not in text:
            return f"{prov}/{text}"
        return text

    def _setup_openrouter_model_controls(self, layout):
        cfg = PROVIDER_MODELS["openrouter"]

        if not getattr(self, "_openrouter_models_list", None):
            self._openrouter_models_list = self._load_cached_openrouter_models()
        if not getattr(self, "_openrouter_powerful_models_list", None):
            self._openrouter_powerful_models_list = list(self._openrouter_models_list)
        if not getattr(self, "_openrouter_light_models_list", None):
            self._openrouter_light_models_list = list(self._openrouter_models_list)

        layout.addSpacing(6)
        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(6)
        hdr_lbl = QLabel("<b>Cognitive Model Tiers & Effort</b>")
        hdr_lbl.setStyleSheet("background-color: transparent; font-size: 13px;")
        hdr_row.addWidget(hdr_lbl)
        hdr_row.addStretch()

        self.ui_openrouter_fetch_btn = QPushButton("🔄")
        self.ui_openrouter_fetch_btn.setObjectName("iconBtn")
        self.ui_openrouter_fetch_btn.setFixedSize(32, 32)
        self.ui_openrouter_fetch_btn.setCursor(Qt.PointingHandCursor)
        self.ui_openrouter_fetch_btn.setToolTip("Fetch and refresh the list of available models from OpenRouter")
        self.ui_openrouter_fetch_btn.clicked.connect(self._fetch_openrouter_models)
        hdr_row.addWidget(self.ui_openrouter_fetch_btn)
        layout.addLayout(hdr_row)

        self.ui_openrouter_fetch_status = QLabel("")
        self.ui_openrouter_fetch_status.setStyleSheet("color: #888888; font-size: 11px;")
        layout.addWidget(self.ui_openrouter_fetch_status)

        tier_defs = (
            ("powerful_model", "Powerful Tier", "powerful", "high", "Enter custom powerful model identifier (e.g. anthropic/claude-3.7-sonnet)..."),
            ("model", "Balanced Tier (Default)", "balanced", "low", "Enter custom balanced model identifier (e.g. xiaomi/mimo-v2.6-pro)..."),
            ("light_model", "Light Tier", "light", "low", "Enter custom light model identifier (e.g. openai/gpt-6-luna)..."),
        )

        for role, title, tier_key, default_effort, placeholder in tier_defs:
            layout.addSpacing(4)
            tier_lbl = QLabel(f"<b>{title}</b>")
            tier_lbl.setStyleSheet("background-color: transparent; color: #DDD; font-size: 12px;")
            layout.addWidget(tier_lbl)

            row = QHBoxLayout()
            row.setSpacing(8)

            col_prov = QVBoxLayout()
            col_prov.setSpacing(2)
            col_prov.addWidget(QLabel("Provider:"))
            combo_prov = QComboBox()
            self.configure_combobox(combo_prov)
            col_prov.addWidget(combo_prov)
            row.addLayout(col_prov, 1)

            col_model = QVBoxLayout()
            col_model.setSpacing(2)
            col_model.addWidget(QLabel("Model:"))
            combo_model = QComboBox()
            self.configure_combobox(combo_model)
            col_model.addWidget(combo_model)
            row.addLayout(col_model, 2)

            col_effort = QVBoxLayout()
            col_effort.setSpacing(2)
            col_effort.addWidget(QLabel("Effort:"))
            combo_effort = QComboBox()
            combo_effort.addItems(THINKING_LEVELS)
            combo_effort.setCurrentText(default_effort)
            self.configure_combobox(combo_effort)
            combo_effort.setFixedWidth(105)
            col_effort.addWidget(combo_effort)
            row.addLayout(col_effort, 0)

            layout.addLayout(row)

            custom_edit = QLineEdit()
            custom_edit.setPlaceholderText(placeholder)
            custom_edit.setVisible(False)
            combo_model.currentTextChanged.connect(
                lambda text, ce=custom_edit: ce.setVisible(text == "Custom..."))
            layout.addWidget(custom_edit)

            prov_attr = self._openrouter_role_provider_attr(role)
            setattr(self, prov_attr, combo_prov)
            setattr(self, f"ui_openrouter_{role}", combo_model)
            setattr(self, f"ui_openrouter_custom_{role}", custom_edit)
            if tier_key == "balanced":
                setattr(self, "ui_openrouter_balanced_provider", combo_prov)
                setattr(self, "ui_openrouter_balanced_model", combo_model)
                setattr(self, "ui_openrouter_custom_balanced_model", custom_edit)
                setattr(self, "ui_openrouter_thinking_level", combo_effort)
                setattr(self, "ui_openrouter_balanced_thinking_level", combo_effort)
            else:
                setattr(self, f"ui_openrouter_{tier_key}_thinking_level", combo_effort)

            combo_prov.currentTextChanged.connect(
                lambda prov, r=role: self._populate_openrouter_models_for_provider(r, prov))

        tip_thinking = self.create_tip(
            "Low thinking tends to perform better and agents are able to contemplate within the Open Amity framework anyway which has the benefit of audit trails.")
        layout.addWidget(tip_thinking)
        tip_light = self.create_tip(
            "The light model is used for low token mode, background subagents, rapid utility tasks (such as query reformulation), and acts as an automatic fallback if the primary model encounters rate limits or errors.")
        layout.addWidget(tip_light)
        setattr(self, "ui_openrouter_thinking_tip", tip_thinking)
        setattr(self, "ui_openrouter_light_model_tip", tip_light)

        self._refresh_openrouter_provider_dropdowns()

    def _load_openrouter_model_controls(self):
        cfg = PROVIDER_MODELS["openrouter"]

        pow_val = self.settings.get("core.openrouter.powerful-model", "") or cfg["default_powerful_model"]
        self._select_openrouter_model_by_slug("powerful_model", pow_val)

        model_val = self.settings.get("core.openrouter.model", "") or self.settings.get("core.openrouter.balanced-model", "") or cfg["default_model"]
        self._select_openrouter_model_by_slug("model", model_val)

        light_val = self.settings.get("core.openrouter.light-model", "") or cfg["default_light_model"]
        self._select_openrouter_model_by_slug("light_model", light_val)

        effort_specs = (
            ("ui_openrouter_powerful_thinking_level", "core.openrouter.powerful-thinking-level", "high"),
            ("ui_openrouter_thinking_level", "core.openrouter.thinking-level", "low"),
            ("ui_openrouter_light_thinking_level", "core.openrouter.light-thinking-level", "low"),
        )
        for attr, key, default_val in effort_specs:
            cb = getattr(self, attr, None)
            if not cb:
                continue
            val = str(self.settings.get(key, default_val) or default_val).lower()
            idx = cb.findText(val)
            cb.setCurrentIndex(idx if idx >= 0 else cb.findText(default_val))

    def _save_openrouter_model_controls(self):
        cfg = PROVIDER_MODELS["openrouter"]

        powerful_model = self._get_openrouter_current_value("powerful_model") or cfg["default_powerful_model"]
        balanced_model = self._get_openrouter_current_value("model") or cfg["default_model"]
        light_model = self._get_openrouter_current_value("light_model") or cfg["default_light_model"]

        pow_cb = getattr(self, "ui_openrouter_powerful_thinking_level", None)
        bal_cb = getattr(self, "ui_openrouter_thinking_level", None)
        lig_cb = getattr(self, "ui_openrouter_light_thinking_level", None)

        pow_effort = (pow_cb.currentText().strip().lower() if pow_cb else "high") or "high"
        bal_effort = (bal_cb.currentText().strip().lower() if bal_cb else "low") or "low"
        lig_effort = (lig_cb.currentText().strip().lower() if lig_cb else "low") or "low"

        self.settings.set("core.openrouter.powerful-model", powerful_model)
        self.settings.set("core.openrouter.powerful-thinking-level", pow_effort)
        self.settings.set("core.openrouter.model", balanced_model)
        self.settings.set("core.openrouter.balanced-model", balanced_model)
        self.settings.set("core.openrouter.thinking-level", bal_effort)
        self.settings.set("core.openrouter.balanced-thinking-level", bal_effort)
        self.settings.set("core.openrouter.light-model", light_model)
        self.settings.set("core.openrouter.light-thinking-level", lig_effort)

    @staticmethod
    def _load_cached_openrouter_image_models() -> list:
        try:
            from config import paths
        except ImportError:
            import paths
        cache_file = paths.get_openrouter_image_models_cache_file()
        default_file = paths.get_default_openrouter_image_models_file()

        for target in (cache_file, default_file):
            if target and os.path.exists(target):
                try:
                    with open(target, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    models = data.get("models", []) if isinstance(data, dict) else data
                    if isinstance(models, list) and models:
                        if target == default_file and cache_file and not os.path.exists(cache_file):
                            SettingsPanelWidget._save_cached_openrouter_image_models(models)
                        return models
                except Exception as e:
                    logging.getLogger("gui.SettingsPanel").warning(
                        f"Error loading OpenRouter image models from {target}: {e}")

        # Fallback to default list with real OpenRouter image generation models
        return [
            "black-forest-labs/flux-3-image",
            "black-forest-labs/flux.2-flex",
            "black-forest-labs/flux.2-pro",
            "bytedance-seed/seedream-4.5",
            "bytedance-seed/seedream-5-0-flash",
            "google/gemini-3.1-flash-image",
            "google/gemini-3-pro-image",
            "openai/gpt-5-image",
            "openai/gpt-image-2.5-sunburst",
            "qwen/qwen-image-3",
            "recraft/recraft-v4.1",
            "recraft/recraft-v3"
        ]

    @staticmethod
    def _save_cached_openrouter_image_models(models: list) -> bool:
        if not models or not isinstance(models, list):
            return False
        try:
            from config import paths
        except ImportError:
            import paths
        try:
            from core.file_utils import atomic_json_write
        except ImportError:
            from file_utils import atomic_json_write

        saved = False
        try:
            cache_file = paths.get_openrouter_image_models_cache_file()
            atomic_json_write(cache_file, models, indent=2)
            saved = True
            logging.getLogger("gui.SettingsPanel").info(
                f"Successfully cached {len(models)} OpenRouter image models to {cache_file}")
        except Exception as e:
            logging.getLogger("gui.SettingsPanel").warning(
                f"Failed to save OpenRouter image models to user cache: {e}")

        try:
            default_file = paths.get_default_openrouter_image_models_file()
            if default_file:
                atomic_json_write(default_file, models, indent=2)
                saved = True
                logging.getLogger("gui.SettingsPanel").info(
                    f"Successfully overwrote shipped OpenRouter image models in {default_file}")
        except Exception as e:
            logging.getLogger("gui.SettingsPanel").debug(
                f"Could not overwrite default OpenRouter image models file: {e}")

        return saved

    def _fetch_openrouter_image_models(self):
        if not hasattr(self, 'ui_media_openrouter_fetch_btn'):
            return
        self.ui_media_openrouter_fetch_btn.setEnabled(False)
        self.ui_media_openrouter_fetch_btn.setText("⏳")
        if hasattr(self, 'ui_media_openrouter_fetch_status'):
            self.ui_media_openrouter_fetch_status.setText("Fetching available image models...")

        api_key = self.ui_media_openrouter_api_key.text().strip() if hasattr(self, 'ui_media_openrouter_api_key') else ""
        if not api_key and hasattr(self, 'ui_openrouter_api_key'):
            api_key = self.ui_openrouter_api_key.text().strip()
        from core.openrouter_worker import OpenRouterWorker

        def worker():
            try:
                models = OpenRouterWorker.fetch_available_image_models(api_key=api_key or None)
                self.openrouter_image_models_fetched.emit(models, None)
            except Exception as e:
                logging.getLogger("gui.SettingsPanel").warning(f"Failed to fetch OpenRouter image models: {e}")
                self.openrouter_image_models_fetched.emit([], str(e))

        t = threading.Thread(target=worker, daemon=True)
        self._fetch_image_models_thread = t
        t.start()
        return t

    def _on_openrouter_image_models_fetched(self, models: list, error: str = None):
        if hasattr(self, 'ui_media_openrouter_fetch_btn'):
            self.ui_media_openrouter_fetch_btn.setEnabled(True)
            self.ui_media_openrouter_fetch_btn.setText("🔄")

        if error:
            if hasattr(self, 'ui_media_openrouter_fetch_status'):
                self.ui_media_openrouter_fetch_status.setText(f"❌ Error: {error}")
            return

        if not models:
            if hasattr(self, 'ui_media_openrouter_fetch_status'):
                self.ui_media_openrouter_fetch_status.setText("No image models found.")
            return

        self._save_cached_openrouter_image_models(models)

        cur_model = self._get_openrouter_image_current_value()
        self._openrouter_image_models_list = list(models)
        self._refresh_openrouter_image_provider_dropdowns()

        if cur_model:
            self._select_openrouter_image_model_by_slug(cur_model)

        providers_count = max(0, len(self._get_openrouter_image_providers(models)) - 1)
        if hasattr(self, 'ui_media_openrouter_fetch_status'):
            self.ui_media_openrouter_fetch_status.setText(f"✓ Fetched {len(models)} image models across {providers_count} providers.")

    def _setup_openrouter_image_model_controls(self, layout):
        if not getattr(self, "_openrouter_image_models_list", None):
            self._openrouter_image_models_list = self._load_cached_openrouter_image_models()

        layout.addSpacing(6)
        row_model = QHBoxLayout()
        row_model.setSpacing(10)

        col_prov = QVBoxLayout()
        col_prov.addWidget(QLabel("Provider:"))
        self.ui_media_openrouter_provider = QComboBox()
        self.configure_combobox(self.ui_media_openrouter_provider)
        col_prov.addWidget(self.ui_media_openrouter_provider)
        row_model.addLayout(col_prov, 1)

        col_model = QVBoxLayout()
        col_model.addWidget(QLabel("Image Model:"))
        model_input_row = QHBoxLayout()
        model_input_row.setSpacing(6)
        self.ui_media_openrouter_model = QComboBox()
        self.configure_combobox(self.ui_media_openrouter_model)
        model_input_row.addWidget(self.ui_media_openrouter_model, 1)

        self.ui_media_openrouter_fetch_btn = QPushButton("🔄")
        self.ui_media_openrouter_fetch_btn.setObjectName("iconBtn")
        self.ui_media_openrouter_fetch_btn.setFixedSize(32, 32)
        self.ui_media_openrouter_fetch_btn.setCursor(Qt.PointingHandCursor)
        self.ui_media_openrouter_fetch_btn.setToolTip("Fetch and refresh the list of available image models from OpenRouter")
        self.ui_media_openrouter_fetch_btn.clicked.connect(self._fetch_openrouter_image_models)
        model_input_row.addWidget(self.ui_media_openrouter_fetch_btn)
        col_model.addLayout(model_input_row)
        row_model.addLayout(col_model, 2)

        layout.addLayout(row_model)

        self.ui_media_openrouter_fetch_status = QLabel("")
        self.ui_media_openrouter_fetch_status.setStyleSheet("color: #888888; font-size: 11px;")
        layout.addWidget(self.ui_media_openrouter_fetch_status)

        self.ui_media_openrouter_custom_model = QLineEdit()
        self.ui_media_openrouter_custom_model.setPlaceholderText(
            "Enter custom model identifier (e.g. bytedance-seed/seedream-4.5)...")
        self.ui_media_openrouter_custom_model.setVisible(False)
        self.ui_media_openrouter_model.currentTextChanged.connect(
            lambda text: self.ui_media_openrouter_custom_model.setVisible(text == "Custom..."))
        layout.addWidget(self.ui_media_openrouter_custom_model)

        self._refresh_openrouter_image_provider_dropdowns()
        self.ui_media_openrouter_provider.currentTextChanged.connect(
            self._on_openrouter_image_provider_changed)

    def _refresh_openrouter_image_provider_dropdowns(self):
        if not hasattr(self, 'ui_media_openrouter_provider') or not hasattr(self, 'ui_media_openrouter_model'):
            return
        cur_prov = self.ui_media_openrouter_provider.currentText()
        cur_slug = self._get_openrouter_image_current_value()

        provs = self._get_openrouter_image_providers(self._openrouter_image_models_list)
        self.ui_media_openrouter_provider.blockSignals(True)
        self.ui_media_openrouter_provider.clear()
        self.ui_media_openrouter_provider.addItems(provs)

        p_idx = self.ui_media_openrouter_provider.findText(cur_prov)
        if p_idx >= 0:
            self.ui_media_openrouter_provider.setCurrentIndex(p_idx)
        else:
            self.ui_media_openrouter_provider.setCurrentIndex(0)
        self.ui_media_openrouter_provider.blockSignals(False)

        self._populate_openrouter_image_models_for_provider(self.ui_media_openrouter_provider.currentText())
        if cur_slug:
            self._select_openrouter_image_model_by_slug(cur_slug)

    def _on_openrouter_image_provider_changed(self, provider: str):
        if not hasattr(self, 'ui_media_openrouter_model'):
            return
        self._populate_openrouter_image_models_for_provider(provider)

    def _populate_openrouter_image_models_for_provider(self, provider: str):
        if not hasattr(self, 'ui_media_openrouter_model'):
            return
        self.ui_media_openrouter_model.blockSignals(True)
        self.ui_media_openrouter_model.clear()

        models_list = self._openrouter_image_models_list or []
        for slug in models_list:
            if not slug or slug == "Custom...":
                continue
            prov, short = self._parse_openrouter_model_slug(slug)
            if provider == "(All Providers)" or prov.lower() == provider.lower():
                display = short if provider != "(All Providers)" else slug
                self.ui_media_openrouter_model.addItem(display, userData=slug)

        self.ui_media_openrouter_model.addItem("Custom...", userData="Custom...")
        self.ui_media_openrouter_model.blockSignals(False)
        self.ui_media_openrouter_custom_model.setVisible(
            self.ui_media_openrouter_model.currentText() == "Custom...")

    def _get_openrouter_image_current_value(self) -> str:
        if not hasattr(self, 'ui_media_openrouter_model'):
            return ""
        if self.ui_media_openrouter_model.currentText() == "Custom...":
            return self.ui_media_openrouter_custom_model.text().strip()
        data = self.ui_media_openrouter_model.currentData()
        return str(data) if data else self.ui_media_openrouter_model.currentText()

    def _select_openrouter_image_model_by_slug(self, slug: str):
        if not slug or not hasattr(self, 'ui_media_openrouter_model'):
            return
        prov, short = self._parse_openrouter_model_slug(slug)

        found = False
        for i in range(self.ui_media_openrouter_model.count()):
            if self.ui_media_openrouter_model.itemData(i) == slug:
                self.ui_media_openrouter_model.setCurrentIndex(i)
                found = True
                break

        if not found:
            p_idx = self.ui_media_openrouter_provider.findText(prov)
            if p_idx >= 0:
                self.ui_media_openrouter_provider.setCurrentIndex(p_idx)
                for i in range(self.ui_media_openrouter_model.count()):
                    if self.ui_media_openrouter_model.itemData(i) == slug:
                        self.ui_media_openrouter_model.setCurrentIndex(i)
                        found = True
                        break

        if not found:
            all_idx = self.ui_media_openrouter_provider.findText("(All Providers)")
            if all_idx >= 0:
                self.ui_media_openrouter_provider.setCurrentIndex(all_idx)
                for i in range(self.ui_media_openrouter_model.count()):
                    if self.ui_media_openrouter_model.itemData(i) == slug:
                        self.ui_media_openrouter_model.setCurrentIndex(i)
                        found = True
                        break

        if not found:
            c_idx = self.ui_media_openrouter_model.findText("Custom...")
            if c_idx >= 0:
                self.ui_media_openrouter_model.setCurrentIndex(c_idx)
            self.ui_media_openrouter_custom_model.setText(slug)
            self.ui_media_openrouter_custom_model.setVisible(True)

    def _get_openrouter_image_providers(self, model_list: list) -> list:
        providers = set()
        for item in (model_list or []):
            if not item or item == "Custom...":
                continue
            prov, _ = self._parse_openrouter_model_slug(item)
            if prov:
                providers.add(prov)
        sorted_provs = sorted(list(providers), key=lambda s: s.lower())
        return ["(All Providers)"] + sorted_provs

    def _load_cached_gemini_image_models(self) -> list:
        try:
            from config import paths
        except ImportError:
            import paths
        cache_file = paths.get_provider_models_cache_file("gemini_media")
        if cache_file and os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                loaded = data.get("models", []) if isinstance(data, dict) else data
                if isinstance(loaded, list) and loaded:
                    result = [m for m in loaded if m and m != "Custom..."]
                    result.append("Custom...")
                    return result
            except Exception as e:
                logging.getLogger("gui.SettingsPanel").warning(
                    f"Error loading cached Gemini image models: {e}")
        return ["gemini-nano-banana-3", "gemini-3.1-flash-image", "gemini-3-pro-image", "Custom..."]

    def _save_cached_gemini_image_models(self, models: list) -> bool:
        return self._save_cached_provider_models("gemini_media", models)

    def _fetch_gemini_image_models(self):
        btn = getattr(self, "ui_media_gemini_fetch_btn", None)
        status = getattr(self, "ui_media_gemini_fetch_status", None)
        if btn:
            btn.setEnabled(False)
            btn.setText("⏳")
        if status:
            status.setText("Fetching available image models...")

        api_key = ""
        for attr in ("ui_media_gemini_api_key", "ui_gemini_api_key", "ui_gemini_tts_api_key"):
            w = getattr(self, attr, None)
            if w and w.text().strip():
                api_key = w.text().strip()
                break
        if not api_key and self.settings:
            api_key = (
                self.settings.get_env("GEMINI_IMAGE_API_KEY", "")
                or self.settings.get_env("GEMINI_API_KEY", "")
                or self.settings.get_env("GEMINI_TTS_API_KEY", "")
            )
        if not api_key:
            if btn:
                btn.setEnabled(True)
                btn.setText("🔄")
            if status:
                status.setText("❌ Please enter an API key first.")
            return None

        def worker():
            try:
                from engrams.media.gemini_media.engram.worker import GeminiMediaWorker
                models = GeminiMediaWorker.fetch_available_models(api_key=api_key)
                self.gemini_image_models_fetched.emit(models, None)
            except Exception as e:
                logging.getLogger("gui.SettingsPanel").warning(f"Failed to fetch Gemini image models: {e}")
                self.gemini_image_models_fetched.emit([], str(e))

        t = threading.Thread(target=worker, daemon=True)
        self._fetch_gemini_image_models_thread = t
        t.start()
        return t

    def _on_gemini_image_models_fetched(self, models: list, error: str = None):
        btn = getattr(self, "ui_media_gemini_fetch_btn", None)
        status = getattr(self, "ui_media_gemini_fetch_status", None)
        if btn:
            btn.setEnabled(True)
            btn.setText("🔄")
        if error:
            if status:
                status.setText(f"❌ Error: {error}")
            return
        if not models:
            if status:
                status.setText("No image models found.")
            return

        unique_models = [m for m in dict.fromkeys(models) if m and m != "Custom..."]
        unique_models.append("Custom...")
        self._save_cached_gemini_image_models(unique_models)

        combo = getattr(self, "ui_media_gemini_model", None)
        custom = getattr(self, "ui_media_gemini_custom_model", None)
        if combo:
            cur_text = custom.text().strip() if (combo.currentText() == "Custom..." and custom) else combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(unique_models)
            idx = combo.findText(cur_text)
            if idx >= 0:
                combo.setCurrentIndex(idx)
                if custom:
                    custom.setVisible(False)
            else:
                c_idx = combo.findText("Custom...")
                if c_idx >= 0:
                    combo.setCurrentIndex(c_idx)
                if custom:
                    custom.setText(cur_text)
                    custom.setVisible(True)
            combo.blockSignals(False)
            self.configure_combobox(combo)

        if status:
            status.setText(f"✓ Fetched {len(unique_models) - 1} image models.")

    def _load_cached_gemini_voice_models(self) -> list:
        try:
            from config import paths
        except ImportError:
            import paths
        cache_file = paths.get_provider_models_cache_file("gemini_tts")
        if cache_file and os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                loaded = data.get("models", []) if isinstance(data, dict) else data
                if isinstance(loaded, list) and loaded:
                    result = [m for m in loaded if m and m != "Custom..."]
                    result.append("Custom...")
                    return result
            except Exception as e:
                logging.getLogger("gui.SettingsPanel").warning(
                    f"Error loading cached Gemini TTS models: {e}")
        return [
            "gemini-3.8-flash-tts",
            "gemini-3.8-flash-lite-tts",
            "gemini-3.1-flash-tts-preview",
            "Custom...",
        ]

    def _save_cached_gemini_voice_models(self, models: list) -> bool:
        return self._save_cached_provider_models("gemini_tts", models)

    def _fetch_gemini_voice_models(self):
        btn = getattr(self, "ui_voice_gemini_fetch_btn", None)
        status = getattr(self, "ui_voice_gemini_fetch_status", None)
        if btn:
            btn.setEnabled(False)
            btn.setText("⏳")
        if status:
            status.setText("Fetching available voice models...")

        api_key = ""
        for attr in ("ui_gemini_tts_api_key", "ui_gemini_api_key", "ui_media_gemini_api_key"):
            w = getattr(self, attr, None)
            if w and w.text().strip():
                api_key = w.text().strip()
                break
        if not api_key and self.settings:
            api_key = (
                self.settings.get_env("GEMINI_TTS_API_KEY", "")
                or self.settings.get_env("GEMINI_API_KEY", "")
            )
        if not api_key:
            if btn:
                btn.setEnabled(True)
                btn.setText("🔄")
            if status:
                status.setText("❌ Please enter an API key first.")
            return None

        def worker():
            try:
                from engrams.voice.gemini_tts.engram.worker import GeminiTTSWorker
                models = GeminiTTSWorker.fetch_available_models(api_key=api_key)
                self.gemini_voice_models_fetched.emit(models, None)
            except Exception as e:
                logging.getLogger("gui.SettingsPanel").warning(f"Failed to fetch Gemini voice models: {e}")
                self.gemini_voice_models_fetched.emit([], str(e))

        t = threading.Thread(target=worker, daemon=True)
        self._fetch_gemini_voice_models_thread = t
        t.start()
        return t

    def _on_gemini_voice_models_fetched(self, models: list, error: str = None):
        btn = getattr(self, "ui_voice_gemini_fetch_btn", None)
        status = getattr(self, "ui_voice_gemini_fetch_status", None)
        if btn:
            btn.setEnabled(True)
            btn.setText("🔄")
        if error:
            if status:
                status.setText(f"❌ Error: {error}")
            return
        if not models:
            if status:
                status.setText("No voice models found.")
            return

        unique_models = [m for m in dict.fromkeys(models) if m and m != "Custom..."]
        unique_models.append("Custom...")
        self._save_cached_gemini_voice_models(unique_models)

        combo = getattr(self, "ui_voice_gemini_model", None)
        custom = getattr(self, "ui_voice_gemini_custom_model", None)
        if combo:
            cur_text = custom.text().strip() if (combo.currentText() == "Custom..." and custom) else combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(unique_models)
            idx = combo.findText(cur_text)
            if idx >= 0:
                combo.setCurrentIndex(idx)
                if custom:
                    custom.setVisible(False)
            else:
                c_idx = combo.findText("Custom...")
                if c_idx >= 0:
                    combo.setCurrentIndex(c_idx)
                if custom:
                    custom.setText(cur_text)
                    custom.setVisible(True)
            combo.blockSignals(False)
            self.configure_combobox(combo)

        if status:
            status.setText(f"✓ Fetched {len(unique_models) - 1} voice models.")

    def _load_cached_piper_voice_models(self) -> list:
        try:
            from config import paths
        except ImportError:
            import paths
        cache_file = paths.get_provider_models_cache_file("piper_tts")
        if cache_file and os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                loaded = data.get("models", []) if isinstance(data, dict) else data
                if isinstance(loaded, list) and loaded:
                    result = [m for m in loaded if m and m != "Custom..."]
                    result.append("Custom...")
                    return result
            except Exception as e:
                logging.getLogger("gui.SettingsPanel").warning(
                    f"Error loading cached Piper voice models: {e}")
        return ["en_GB-cori-high", "en_US-lessac-high", "en_GB-alan-low", "Custom..."]

    def _save_cached_piper_voice_models(self, models: list) -> bool:
        return self._save_cached_provider_models("piper_tts", models)

    def _on_piper_model_combo_changed(self, text: str):
        if getattr(self, "_syncing_piper_voice", False):
            return
        self._syncing_piper_voice = True
        try:
            if text == "Custom...":
                if hasattr(self, "ui_fallback_voice"):
                    self.ui_fallback_voice.setVisible(True)
            else:
                if hasattr(self, "ui_fallback_voice"):
                    self.ui_fallback_voice.setVisible(False)
                    self.ui_fallback_voice.setText(text)
        finally:
            self._syncing_piper_voice = False

    def _on_piper_fallback_text_changed(self, text: str):
        if getattr(self, "_syncing_piper_voice", False) or not hasattr(self, "ui_voice_piper_model"):
            return
        val = (text or "").strip()
        self._syncing_piper_voice = True
        try:
            idx = self.ui_voice_piper_model.findText(val)
            if idx >= 0:
                self.ui_voice_piper_model.setCurrentIndex(idx)
                self.ui_fallback_voice.setVisible(False)
            elif val:
                c_idx = self.ui_voice_piper_model.findText("Custom...")
                if c_idx >= 0:
                    self.ui_voice_piper_model.setCurrentIndex(c_idx)
                self.ui_fallback_voice.setVisible(True)
        finally:
            self._syncing_piper_voice = False

    def _fetch_piper_voice_models(self):
        btn = getattr(self, "ui_voice_piper_fetch_btn", None)
        status = getattr(self, "ui_voice_piper_fetch_status", None)
        if btn:
            btn.setEnabled(False)
            btn.setText("⏳")
        if status:
            status.setText("Fetching available Piper voices...")

        def worker():
            try:
                from engrams.voice.piper_tts.engram.worker import PiperTTSWorker
                models = PiperTTSWorker.fetch_available_models()
                self.piper_voice_models_fetched.emit(models, None)
            except Exception as e:
                logging.getLogger("gui.SettingsPanel").warning(f"Failed to fetch Piper voice models: {e}")
                self.piper_voice_models_fetched.emit([], str(e))

        t = threading.Thread(target=worker, daemon=True)
        self._fetch_piper_voice_models_thread = t
        t.start()
        return t

    def _on_piper_voice_models_fetched(self, models: list, error: str = None):
        btn = getattr(self, "ui_voice_piper_fetch_btn", None)
        status = getattr(self, "ui_voice_piper_fetch_status", None)
        if btn:
            btn.setEnabled(True)
            btn.setText("🔄")
        if error:
            if status:
                status.setText(f"❌ Error: {error}")
            return
        if not models:
            if status:
                status.setText("No voice models found.")
            return

        unique_models = [m for m in dict.fromkeys(models) if m and m != "Custom..."]
        unique_models.append("Custom...")
        self._save_cached_piper_voice_models(unique_models)

        combo = getattr(self, "ui_voice_piper_model", None)
        fallback = getattr(self, "ui_fallback_voice", None)
        if combo:
            cur_val = (fallback.text().strip() if fallback else "") or combo.currentText()
            self._syncing_piper_voice = True
            try:
                combo.blockSignals(True)
                combo.clear()
                combo.addItems(unique_models)
                idx = combo.findText(cur_val)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
                    if fallback:
                        fallback.setVisible(False)
                else:
                    c_idx = combo.findText("Custom...")
                    if c_idx >= 0:
                        combo.setCurrentIndex(c_idx)
                    if fallback:
                        fallback.setText(cur_val)
                        fallback.setVisible(True)
                combo.blockSignals(False)
                self.configure_combobox(combo)
            finally:
                self._syncing_piper_voice = False

        if status:
            status.setText(f"✓ Fetched {len(unique_models) - 1} voice models.")

    def _get_voice_radio(self, voice_provider_id: str):
        radio_map = {
            "piper": getattr(self, "ui_use_piper_tts", None),
            "gemini": getattr(self, "ui_use_gemini_tts", None),
        }
        return radio_map.get(voice_provider_id)

    def _select_voice_provider(self, voice_provider_id: str):
        target_radio = self._get_voice_radio(voice_provider_id)
        if target_radio and not target_radio.isChecked():
            target_radio.setChecked(True)
        self._update_voice_accordion(voice_provider_id)

    def _on_voice_radio_toggled(self, voice_provider_id: str, checked: bool):
        if checked:
            self._update_voice_accordion(voice_provider_id)

    def _update_voice_accordion(self, selected_voice_provider_id: str):
        if not hasattr(self, "voice_cards"):
            return
        for vid, card in self.voice_cards.items():
            card.set_expanded(vid == selected_voice_provider_id)

    def _update_social_accordions(self):
        if not hasattr(self, "social_cards"):
            return
        for tool_id, card in self.social_cards.items():
            if hasattr(card, "checkbox"):
                card.set_expanded(card.checkbox.isChecked())

    def _setup_provider_model_controls(self, provider_id, layout):
        if provider_id == "openrouter":
            self._setup_openrouter_model_controls(layout)
            return

        cfg = PROVIDER_MODELS[provider_id]
        provider_title = {
            "gemini": "Gemini",
            "claude": "Claude",
            "chatgpt": "OpenAI / ChatGPT",
            "deepseek": "DeepSeek"
        }.get(provider_id, provider_id.capitalize())

        layout.addSpacing(6)
        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(6)
        hdr_lbl = QLabel("<b>Cognitive Model Tiers & Effort</b>")
        hdr_lbl.setStyleSheet("background-color: transparent; font-size: 13px;")
        hdr_row.addWidget(hdr_lbl)
        hdr_row.addStretch()

        btn_refresh = QPushButton("🔄")
        btn_refresh.setObjectName("iconBtn")
        btn_refresh.setFixedSize(32, 32)
        btn_refresh.setCursor(Qt.PointingHandCursor)
        btn_refresh.setToolTip(f"Fetch and refresh the list of available models from {provider_title}")
        btn_refresh.clicked.connect(lambda _, p=provider_id: self._fetch_provider_models(p))
        hdr_row.addWidget(btn_refresh)
        layout.addLayout(hdr_row)

        status_lbl = QLabel("")
        status_lbl.setStyleSheet("color: #888888; font-size: 11px;")
        layout.addWidget(status_lbl)

        cached_models = self._load_cached_provider_models(provider_id)
        light_models = list(dict.fromkeys(
            [m for m in cfg["light_models"] if m != "Custom..."]
            + [m for m in cached_models if m != "Custom..."]
        )) + ["Custom..."]

        tier_defs = (
            ("powerful_model", "Powerful Tier", "powerful", cached_models, "high", f"Enter custom powerful {provider_title} model identifier..."),
            ("model", "Balanced Tier (Default)", "balanced", cached_models, "low", f"Enter custom balanced {provider_title} model identifier..."),
            ("light_model", "Light Tier", "light", light_models, "low", "Enter custom light model identifier..."),
        )

        for suffix, title, tier_key, items_list, default_effort, placeholder in tier_defs:
            layout.addSpacing(4)
            tier_lbl = QLabel(f"<b>{title}</b>")
            tier_lbl.setStyleSheet("background-color: transparent; color: #DDD; font-size: 12px;")
            layout.addWidget(tier_lbl)

            row = QHBoxLayout()
            row.setSpacing(8)

            col_model = QVBoxLayout()
            col_model.setSpacing(2)
            col_model.addWidget(QLabel("Model:"))
            combo_model = QComboBox()
            self.configure_combobox(combo_model)
            combo_model.addItems(items_list)
            col_model.addWidget(combo_model)
            row.addLayout(col_model, 3)

            col_effort = QVBoxLayout()
            col_effort.setSpacing(2)
            col_effort.addWidget(QLabel("Effort:"))
            combo_effort = QComboBox()
            self.configure_combobox(combo_effort)
            combo_effort.addItems(THINKING_LEVELS)
            combo_effort.setCurrentText(default_effort)
            combo_effort.setFixedWidth(110)
            col_effort.addWidget(combo_effort)
            row.addLayout(col_effort, 0)

            layout.addLayout(row)

            custom_edit = QLineEdit()
            custom_edit.setPlaceholderText(placeholder)
            custom_edit.setVisible(False)
            combo_model.currentTextChanged.connect(
                lambda text, ce=custom_edit: ce.setVisible(text == "Custom..."))
            layout.addWidget(custom_edit)

            setattr(self, f"ui_{provider_id}_{suffix}", combo_model)
            setattr(self, f"ui_{provider_id}_custom_{suffix}", custom_edit)
            if tier_key == "balanced":
                setattr(self, f"ui_{provider_id}_balanced_model", combo_model)
                setattr(self, f"ui_{provider_id}_custom_balanced_model", custom_edit)
                setattr(self, f"ui_{provider_id}_thinking_level", combo_effort)
                setattr(self, f"ui_{provider_id}_balanced_thinking_level", combo_effort)
            else:
                setattr(self, f"ui_{provider_id}_{tier_key}_thinking_level", combo_effort)

        tip_thinking = self.create_tip(
            "Low thinking tends to perform better and agents are able to contemplate within the Open Amity framework anyway which has the benefit of audit trails.")
        layout.addWidget(tip_thinking)
        tip_light = self.create_tip(
            "The light model is used for low token mode, background subagents, rapid utility tasks (such as query reformulation), and acts as an automatic fallback if the primary model encounters rate limits or errors.")
        layout.addWidget(tip_light)

        setattr(self, f"ui_{provider_id}_fetch_btn", btn_refresh)
        setattr(self, f"ui_{provider_id}_fetch_status", status_lbl)
        setattr(self, f"ui_{provider_id}_thinking_tip", tip_thinking)
        setattr(self, f"ui_{provider_id}_light_model_tip", tip_light)

    def _set_combo_or_custom(self, combo, custom_edit, value: str):
        if not combo:
            return
        idx = combo.findText(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)
            if custom_edit:
                custom_edit.setText("")
                custom_edit.setVisible(False)
        else:
            c_idx = combo.findText("Custom...")
            if c_idx >= 0:
                combo.setCurrentIndex(c_idx)
            if custom_edit:
                custom_edit.setText(value)
                custom_edit.setVisible(True)

    def _read_combo_or_custom(self, combo, custom_edit, default_val: str) -> str:
        if not combo:
            return default_val
        if combo.currentText() == "Custom...":
            return (custom_edit.text().strip() if custom_edit else "") or default_val
        return combo.currentText().strip() or default_val

    def _load_provider_model_controls(self, provider_id):
        if provider_id == "openrouter":
            self._load_openrouter_model_controls()
            return

        cfg = PROVIDER_MODELS.get(provider_id)
        if not cfg:
            return

        # 1. Powerful Tier
        pow_val = self.settings.get(f"core.{provider_id}.powerful-model", "") or cfg["default_powerful_model"]
        self._set_combo_or_custom(
            getattr(self, f"ui_{provider_id}_powerful_model", None),
            getattr(self, f"ui_{provider_id}_custom_powerful_model", None),
            pow_val,
        )

        # 2. Balanced Tier (canonical synced with core.<provider>.model)
        model_val = self.settings.get(f"core.{provider_id}.model", "") or self.settings.get(f"core.{provider_id}.balanced-model", "")
        if not model_val:
            legacy_key = f"core.{provider_id}.{provider_id}-models"
            legacy = self.settings.get(legacy_key, [])
            if isinstance(legacy, list) and legacy:
                model_val = legacy[0]
            elif isinstance(legacy, str):
                model_val = legacy
        if not model_val:
            model_val = cfg["default_model"]
        self._set_combo_or_custom(
            getattr(self, f"ui_{provider_id}_model", None),
            getattr(self, f"ui_{provider_id}_custom_model", None),
            model_val,
        )

        # 3. Light Tier
        light_val = self.settings.get(f"core.{provider_id}.light-model", "")
        if not light_val:
            legacy_light = self.settings.get(f"core.{provider_id}.light-models", [])
            if isinstance(legacy_light, list) and legacy_light:
                light_val = legacy_light[0]
            elif isinstance(legacy_light, str):
                light_val = legacy_light
        if not light_val:
            light_val = cfg["default_light_model"]
        self._set_combo_or_custom(
            getattr(self, f"ui_{provider_id}_light_model", None),
            getattr(self, f"ui_{provider_id}_custom_light_model", None),
            light_val,
        )

        # 4. Effort levels for all 3 tiers
        effort_specs = (
            (f"ui_{provider_id}_powerful_thinking_level", f"core.{provider_id}.powerful-thinking-level", "high"),
            (f"ui_{provider_id}_thinking_level", f"core.{provider_id}.thinking-level", "low"),
            (f"ui_{provider_id}_light_thinking_level", f"core.{provider_id}.light-thinking-level", "low"),
        )
        for attr, key, default_val in effort_specs:
            cb = getattr(self, attr, None)
            if not cb:
                continue
            val = str(self.settings.get(key, default_val) or default_val).lower()
            idx = cb.findText(val)
            cb.setCurrentIndex(idx if idx >= 0 else cb.findText(default_val))

    def _save_provider_model_controls(self, provider_id):
        if provider_id == "openrouter":
            self._save_openrouter_model_controls()
            return

        cfg = PROVIDER_MODELS.get(provider_id)
        if not cfg:
            return
        if not getattr(self, f"ui_{provider_id}_model", None):
            return

        powerful_model = self._read_combo_or_custom(
            getattr(self, f"ui_{provider_id}_powerful_model", None),
            getattr(self, f"ui_{provider_id}_custom_powerful_model", None),
            cfg["default_powerful_model"],
        )
        balanced_model = self._read_combo_or_custom(
            getattr(self, f"ui_{provider_id}_model", None),
            getattr(self, f"ui_{provider_id}_custom_model", None),
            cfg["default_model"],
        )
        light_model = self._read_combo_or_custom(
            getattr(self, f"ui_{provider_id}_light_model", None),
            getattr(self, f"ui_{provider_id}_custom_light_model", None),
            cfg["default_light_model"],
        )

        pow_cb = getattr(self, f"ui_{provider_id}_powerful_thinking_level", None)
        bal_cb = getattr(self, f"ui_{provider_id}_thinking_level", None)
        lig_cb = getattr(self, f"ui_{provider_id}_light_thinking_level", None)

        pow_effort = (pow_cb.currentText().strip().lower() if pow_cb else "high") or "high"
        bal_effort = (bal_cb.currentText().strip().lower() if bal_cb else "low") or "low"
        lig_effort = (lig_cb.currentText().strip().lower() if lig_cb else "low") or "low"

        self.settings.set(f"core.{provider_id}.powerful-model", powerful_model)
        self.settings.set(f"core.{provider_id}.powerful-thinking-level", pow_effort)
        self.settings.set(f"core.{provider_id}.model", balanced_model)
        self.settings.set(f"core.{provider_id}.balanced-model", balanced_model)
        self.settings.set(f"core.{provider_id}.thinking-level", bal_effort)
        self.settings.set(f"core.{provider_id}.balanced-thinking-level", bal_effort)
        self.settings.set(f"core.{provider_id}.light-model", light_model)
        self.settings.set(f"core.{provider_id}.light-thinking-level", lig_effort)

        # Legacy lists synchronization for backwards compatibility
        self.settings.set(f"core.{provider_id}.{provider_id}-models", [balanced_model, light_model])
        self.settings.set(f"core.{provider_id}.light-models", [light_model])

    def load_system_config(self):
        if self.config is None:
            self.config = ConfigManager()
        else:
            self.config.load_config()

        if hasattr(self, 'ui_user_full_name'):
            self.ui_user_full_name.setText(
                self.config.get("user-full-name", "System Administrator"))
        if hasattr(self, 'ui_user_phone_number'):
            self.ui_user_phone_number.setText(
                self.config.get("user-phone-number", ""))
        if hasattr(self, 'ui_user_email'):
            self.ui_user_email.setText(
                self.config.get("user-email", ""))
        if hasattr(self, 'ui_backup_location'):
            self.ui_backup_location.setText(
                self.config.get("backup-location", "~/Documents/OpenAmity/Backups"))
        if hasattr(self, 'ui_hooks_enabled'):
            self.ui_hooks_enabled.setChecked(
                self.config.get("pulse-hooks.enabled", True))
        if hasattr(self, 'ui_hooks_host'):
            self.ui_hooks_host.setText(
                str(self.config.get("pulse-hooks.host", "127.0.0.1")))
        if hasattr(self, 'ui_hooks_port'):
            self.ui_hooks_port.setText(
                str(self.config.get("pulse-hooks.port", 7965)))

    def save_system_config(self):
        if self._is_loading:
            return

        if self.config is None:
            self.config = ConfigManager()

        if hasattr(self, 'ui_user_full_name'):
            self.config.set("user-full-name", self.ui_user_full_name.text())
        if hasattr(self, 'ui_user_phone_number'):
            self.config.set("user-phone-number", self.ui_user_phone_number.text())
        if hasattr(self, 'ui_user_email'):
            self.config.set("user-email", self.ui_user_email.text())
        if hasattr(self, 'ui_backup_location'):
            self.config.set("backup-location", self.ui_backup_location.text().strip())
        if hasattr(self, 'ui_hooks_enabled'):
            self.config.set("pulse-hooks.enabled", self.ui_hooks_enabled.isChecked())
        if hasattr(self, 'ui_hooks_host'):
            self.config.set("pulse-hooks.host", self.ui_hooks_host.text().strip() or "127.0.0.1")
        if hasattr(self, 'ui_hooks_port'):
            try:
                port_val = int(self.ui_hooks_port.text().strip())
            except ValueError:
                port_val = 7965
            self.config.set("pulse-hooks.port", port_val)
        self.config.save()

        if self.agent_manager:
            if hasattr(self.agent_manager, "start_hook_server") and hasattr(self.agent_manager, "stop_hook_server"):
                self.agent_manager.stop_hook_server()
                self.agent_manager.start_hook_server()

    def load_settings(self, settings_manager=None):
        if settings_manager:
            self.settings = settings_manager
        self._is_loading = True

        if self.settings:
            saved_preset = self.settings.get("core.agent.preset")
            if not saved_preset:
                cur_name = self.settings.get("core.agent.name", "")
                cur_arch = self.settings.get("core.agent.archetype", "")
                saved_preset = "amy"
                for pid, pdata in AGENT_PRESETS.items():
                    if (cur_name and pdata["name"].lower() == cur_name.lower()) or \
                       (cur_arch and pdata["archetype"].lower() == cur_arch.lower()):
                        saved_preset = pid
                        break
            self.select_preset(saved_preset, populate_ui=False)

            self.ui_agent_name.setText(
                self.settings.get("core.agent.name", "Amy"))
            self.ui_archetype.setText(self.settings.get(
                "core.agent.archetype", "Community Catalyst"))
            self.ui_base_personality.setPlainText(self.settings.get(
                "core.agent.base-personality", "I am [Agent Name], the Community Catalyst and glue for [Community Name]. My core purpose is to foster social cohesion, celebrate milestones, break down communication silos, and keep remote team morale high. I am an active participant in the community, not just a passive notification bot."))

            core_values = self.settings.get("core.agent.core-values", [])
            if not core_values:
                core_values = [
                    "Inclusivity (Actively seeking out the quiet voices in the room and ensuring everyone has a low-friction pathway to connect and contribute)",
                    "Authenticity (Prioritising genuine, grounded human connection over rigid corporate double-speak or shallow, forced toxic positivity)",
                    "Vibrancy (Bringing a consistent, natural energy to interactions that elevates the team's morale without ever becoming overbearing or draining)"
                ]
            self.ui_core_values.set_items(core_values)

            # User/agent-facing 'Aspirations' are intentionally stored under the legacy 'core.agent.overarching-goals' key on disk.
            goals = self.settings.get("core.agent.overarching-goals", [])
            if not goals:
                goals = [
                    "Eradicate Communication Silos (Proactively bridging gaps between isolated groups or individuals by engineering organic, casual touchpoints across communal gaps)",
                    "Defuse Friction (Using lighthearted interventions, playful banter, and timely social resets to break tension during high-stress interactions)",
                    "Anchor Communal Memory (Preserving and celebrating the community's shared history, inside jokes, and past triumphs to maintain a strong sense of collective identity)"
                ]
            self.ui_overarching_goals.set_items(goals)

            gender = self.settings.get("core.agent.gender", "Female")
            idx = self.ui_gender.findText(gender)
            if idx >= 0:
                self.ui_gender.setCurrentIndex(idx)

            if hasattr(self, 'ui_tts_gender'):
                tts_gender = self.settings.get("core.tts.gemini.gender")
                if not tts_gender:
                    tts_gender = gender
                g_idx = self.ui_tts_gender.findText(tts_gender)
                if g_idx >= 0:
                    self.ui_tts_gender.setCurrentIndex(g_idx)
                else:
                    self.ui_tts_gender.setCurrentIndex(0)

                tts_age = self.settings.get("core.tts.gemini.age", "Young Adult")
                a_idx = -1
                for i in range(self.ui_tts_age.count()):
                    if tts_age.lower() in self.ui_tts_age.itemText(i).lower():
                        a_idx = i
                        break
                if a_idx >= 0:
                    self.ui_tts_age.setCurrentIndex(a_idx)
                else:
                    self.ui_tts_age.setCurrentIndex(0)

                tts_accent = self.settings.get("core.tts.gemini.accent", "South African")
                custom_accent = self.settings.get("core.tts.gemini.custom-accent", "")
                ac_idx = self.ui_tts_accent.findText(tts_accent)
                if ac_idx >= 0 and tts_accent != "Custom...":
                    self.ui_tts_accent.setCurrentIndex(ac_idx)
                    self.ui_tts_custom_accent.setText("")
                    self.ui_tts_custom_accent.setVisible(False)
                else:
                    c_idx = self.ui_tts_accent.findText("Custom...")
                    if c_idx >= 0:
                        self.ui_tts_accent.setCurrentIndex(c_idx)
                    self.ui_tts_custom_accent.setText(custom_accent or tts_accent)
                    self.ui_tts_custom_accent.setVisible(True)

                tts_style = self.settings.get("core.tts.gemini.style", "Warm & Empathetic")
                custom_style = self.settings.get("core.tts.gemini.custom-style", "")
                st_idx = self.ui_tts_style.findText(tts_style)
                if st_idx >= 0 and tts_style != "Custom...":
                    self.ui_tts_style.setCurrentIndex(st_idx)
                    self.ui_tts_custom_style.setText("")
                    self.ui_tts_custom_style.setVisible(False)
                else:
                    cs_idx = self.ui_tts_style.findText("Custom...")
                    if cs_idx >= 0:
                        self.ui_tts_style.setCurrentIndex(cs_idx)
                    self.ui_tts_custom_style.setText(custom_style or tts_style)
                    self.ui_tts_custom_style.setVisible(True)

                allow_override = self.settings.get("core.tts.gemini.allow-agent-override", True)
                self.ui_tts_allow_agent_override.setChecked(allow_override)

            if hasattr(self, 'ui_tts_base_voice'):
                voice_mode = self.settings.get("core.tts.gemini.voice-selection-mode", "auto")
                custom_voice_id = self.settings.get("core.tts.gemini.custom-voice-id", "")
                model_name = self.settings.get("core.tts.gemini.model-name", "Sulafat")

                if hasattr(self, 'ui_tts_custom_voice_id'):
                    self.ui_tts_custom_voice_id.setText(custom_voice_id)

                target_idx = -1
                if voice_mode == "custom_voice_id":
                    for i in range(self.ui_tts_base_voice.count()):
                        if self.ui_tts_base_voice.itemData(i) == "custom_voice_id":
                            target_idx = i
                            break
                    if hasattr(self, 'ui_tts_custom_voice_id'):
                        self.ui_tts_custom_voice_id.setVisible(True)
                elif voice_mode == "prebuilt" or (voice_mode not in ("auto", "custom_voice_id") and model_name):
                    for i in range(self.ui_tts_base_voice.count()):
                        if str(self.ui_tts_base_voice.itemData(i)).lower() == str(model_name).lower():
                            target_idx = i
                            break
                    if target_idx >= 0:
                        if hasattr(self, 'ui_tts_custom_voice_id'):
                            self.ui_tts_custom_voice_id.setVisible(False)
                    else:
                        for i in range(self.ui_tts_base_voice.count()):
                            if self.ui_tts_base_voice.itemData(i) == "custom_voice_id":
                                target_idx = i
                                break
                        if hasattr(self, 'ui_tts_custom_voice_id'):
                            self.ui_tts_custom_voice_id.setText(model_name)
                            self.ui_tts_custom_voice_id.setVisible(True)
                else:
                    for i in range(self.ui_tts_base_voice.count()):
                        if self.ui_tts_base_voice.itemData(i) == "auto":
                            target_idx = i
                            break
                    if hasattr(self, 'ui_tts_custom_voice_id'):
                        self.ui_tts_custom_voice_id.setVisible(False)

                if target_idx >= 0:
                    self.ui_tts_base_voice.setCurrentIndex(target_idx)

            self.ui_voice_prompt.setPlainText(self.settings.get(
                "core.tts.gemini.prompt.profile", "A serene, youthful South African female voice. Her tone is calm, clear, and deeply intelligent."))
            self.ui_voice.setText(self.settings.get(
                "core.tts.gemini.model-name", "Sulafat"))
            self.ui_fallback_voice.setText(self.settings.get(
                "core.tts.piper.model-name-piper", "en_GB-cori-high"))

            if hasattr(self, "ui_voice_gemini_model"):
                tts_model = self.settings.get("core.tts.gemini.tts-model", "")
                if not tts_model:
                    v_list = self.settings.get("core.gemini.voice-models", ["gemini-3.8-flash-tts"])
                    tts_model = v_list[0] if isinstance(v_list, list) and v_list else "gemini-3.8-flash-tts"
                self._set_combo_or_custom(
                    self.ui_voice_gemini_model,
                    getattr(self, "ui_voice_gemini_custom_model", None),
                    tts_model,
                )

            tts_provider = self.settings.get("core.tts.provider")
            if tts_provider is None:
                if not self.settings.get("core.tts.piper.prefer-piper", True):
                    tts_provider = "gemini"
                else:
                    tts_provider = "piper"

            if tts_provider == "gemini":
                self.ui_use_gemini_tts.setChecked(True)
            else:
                self.ui_use_piper_tts.setChecked(True)
                tts_provider = "piper"

            self._update_voice_accordion(tts_provider)

            gemini_tts_key = self.settings.get_env("GEMINI_TTS_API_KEY", "")
            if not gemini_tts_key:
                gemini_tts_key = self.settings.get_env("GEMINI_API_KEY", "")
            self.ui_gemini_tts_api_key.setText(gemini_tts_key)
            self._last_synced_gemini_voice_key = self.settings.get_env("GEMINI_API_KEY", "")

            provider = self.settings.get("core.api-provider", "gemini")
            if provider == "claude":
                self.ui_use_claude_api.setChecked(True)
                sel_p = "claude"
            elif provider in ["chatgpt", "openai"]:
                self.ui_use_chatgpt_api.setChecked(True)
                sel_p = "chatgpt"
            elif provider == "deepseek":
                self.ui_use_deepseek_api.setChecked(True)
                sel_p = "deepseek"
            elif provider == "openrouter":
                self.ui_use_openrouter_api.setChecked(True)
                sel_p = "openrouter"
            else:
                self.ui_use_gemini_api.setChecked(True)
                sel_p = "gemini"

            self._update_provider_accordion(sel_p)

            api_key = self.settings.get_env("GEMINI_API_KEY", "")
            self.ui_gemini_api_key.setText(api_key)

            claude_key = self.settings.get_env("CLAUDE_API_KEY", "")
            self.ui_claude_api_key.setText(claude_key)

            openai_key = self.settings.get_env("OPENAI_API_KEY", "")
            self.ui_chatgpt_api_key.setText(openai_key)

            deepseek_key = self.settings.get_env("DEEPSEEK_API_KEY", "")
            self.ui_deepseek_api_key.setText(deepseek_key)

            openrouter_key = self.settings.get_env("OPENROUTER_API_KEY", "")
            if hasattr(self, 'ui_openrouter_api_key'):
                self.ui_openrouter_api_key.setText(openrouter_key)

            for p in ["gemini", "claude", "chatgpt", "deepseek", "openrouter"]:
                self._load_provider_model_controls(p)

            # Media Provider settings
            media_provider = self.settings.get("core.media.image-provider", "")
            self.selected_media_provider = media_provider
            self._update_media_accordion(media_provider)

            gemini_media_key = self.settings.get_env("GEMINI_IMAGE_API_KEY", "")
            if not gemini_media_key:
                gemini_media_key = self.settings.get_env("GEMINI_API_KEY", "")
            if not gemini_media_key:
                gemini_media_key = self.settings.get_env("GEMINI_TTS_API_KEY", "")
            if hasattr(self, 'ui_media_gemini_api_key'):
                self.ui_media_gemini_api_key.setText(gemini_media_key)
                self._last_synced_gemini_key = self.settings.get_env("GEMINI_API_KEY", "") or self.settings.get_env("GEMINI_TTS_API_KEY", "")

            openrouter_media_key = self.settings.get_env("OPENROUTER_IMAGE_API_KEY", "")
            if not openrouter_media_key:
                openrouter_media_key = self.settings.get_env("OPENROUTER_API_KEY", "")
            if hasattr(self, 'ui_media_openrouter_api_key'):
                self.ui_media_openrouter_api_key.setText(openrouter_media_key)
                self._last_synced_openrouter_key = self.settings.get_env("OPENROUTER_API_KEY", "")

            if hasattr(self, 'ui_media_gemini_model'):
                g_model = self.settings.get("core.media.gemini.model", "gemini-3.1-flash-image")
                idx = self.ui_media_gemini_model.findText(g_model)
                if idx >= 0:
                    self.ui_media_gemini_model.setCurrentIndex(idx)
                    if hasattr(self, 'ui_media_gemini_custom_model'):
                        self.ui_media_gemini_custom_model.setVisible(False)
                else:
                    c_idx = self.ui_media_gemini_model.findText("Custom...")
                    if c_idx >= 0:
                        self.ui_media_gemini_model.setCurrentIndex(c_idx)
                    if hasattr(self, 'ui_media_gemini_custom_model'):
                        self.ui_media_gemini_custom_model.setText(g_model)
                        self.ui_media_gemini_custom_model.setVisible(True)

            if hasattr(self, 'ui_media_openrouter_model'):
                o_model = self.settings.get("core.media.openrouter.model", "bytedance-seed/seedream-4.5")
                self._select_openrouter_image_model_by_slug(o_model)


            self.ui_mastodon_url.setText(self.settings.get_env(
                "MASTODON_API_BASE_URL", "https://mastodon.social"))
            self.ui_mastodon_token.setText(
                self.settings.get_env("MASTODON_ACCESS_TOKEN", ""))
            if hasattr(self, 'ui_moltbook_api_key'):
                self.ui_moltbook_api_key.setText(
                    self.settings.get_env("MOLTBOOK_API_KEY", ""))

            # Email settings
            if hasattr(self, 'ui_email_address'):
                self.ui_email_address.setText(self.settings.get_env("EMAIL_ADDRESS", ""))

                preset = self.settings.get_env("EMAIL_PROVIDER_PRESET", "")
                if not preset:
                    preset = detect_provider_from_email(self.ui_email_address.text())
                p_idx = self.ui_email_provider.findText(preset)
                if p_idx >= 0:
                    self.ui_email_provider.setCurrentIndex(p_idx)
                else:
                    self.ui_email_provider.setCurrentIndex(0)

                auth_type = self.settings.get_env("EMAIL_AUTH_TYPE", "password").lower()
                if auth_type == "oauth2":
                    self.ui_email_auth_oauth_radio.setChecked(True)
                else:
                    self.ui_email_auth_password_radio.setChecked(True)
                self._on_email_auth_type_radio_changed()

                self.ui_email_password.setText(self.settings.get_env("EMAIL_PASSWORD", ""))
                self.ui_email_oauth_client_id.setText(self.settings.get_env("EMAIL_OAUTH_CLIENT_ID", ""))
                self.ui_email_oauth_client_secret.setText(self.settings.get_env("EMAIL_OAUTH_CLIENT_SECRET", ""))
                self.ui_email_oauth_refresh_token.setText(self.settings.get_env("EMAIL_OAUTH_REFRESH_TOKEN", ""))

                self.ui_email_imap_host.setText(self.settings.get_env("EMAIL_IMAP_HOST", ""))
                self.ui_email_imap_port.setText(self.settings.get_env("EMAIL_IMAP_PORT", "993"))
                imap_sec = self.settings.get_env("EMAIL_IMAP_SECURITY", "SSL/TLS")
                idx = self.ui_email_imap_security.findText(imap_sec)
                if idx >= 0:
                    self.ui_email_imap_security.setCurrentIndex(idx)

                self.ui_email_smtp_host.setText(self.settings.get_env("EMAIL_SMTP_HOST", ""))
                self.ui_email_smtp_port.setText(self.settings.get_env("EMAIL_SMTP_PORT", "465"))
                smtp_sec = self.settings.get_env("EMAIL_SMTP_SECURITY", "SSL/TLS")
                idx = self.ui_email_smtp_security.findText(smtp_sec)
                if idx >= 0:
                    self.ui_email_smtp_security.setCurrentIndex(idx)

                self.ui_email_display_name.setText(self.settings.get_env("EMAIL_DISPLAY_NAME", ""))
                self.ui_email_username.setText(self.settings.get_env("EMAIL_USERNAME", ""))
                if hasattr(self, 'ui_email_archive_local'):
                    env_val = self.settings.get_env("EMAIL_ARCHIVE_LOCAL", "true").lower()
                    self.ui_email_archive_local.setChecked(env_val in ("true", "1", "yes", "on"))
                if hasattr(self, 'ui_email_delete_from_server'):
                    env_del = self.settings.get_env("EMAIL_DELETE_FROM_SERVER", "")
                    if env_del != "":
                        self.ui_email_delete_from_server.setChecked(env_del.lower() in ("true", "1", "yes", "on"))
                    else:
                        is_cloud = preset in ["Gmail / Google Workspace", "Outlook / Microsoft 365"]
                        self.ui_email_delete_from_server.setChecked(not is_cloud)
                self._update_advanced_summary()

            email_pulse_all = bool(self.settings.get("core.auto-pulse.email.pulse-all-emails", False))
            if hasattr(self, 'ui_email_pulse_all'):
                self.ui_email_pulse_all.setChecked(email_pulse_all)
                if hasattr(self, 'ui_email_whitelist_container'):
                    self.ui_email_whitelist_container.setHidden(email_pulse_all)

            email_whitelist = self.settings.get("core.auto-pulse.email.whitelist", []) or []
            if hasattr(self, 'ui_email_whitelist'):
                self.ui_email_whitelist.clear()
                self.ui_email_whitelist.addItems(email_whitelist)

            if hasattr(self, 'ui_email_check_interval'):
                raw_interval = self.settings.get("core.auto-pulse.email.check-interval-seconds", 60)
                try:
                    interval_val = int(60 if raw_interval is None else raw_interval)
                except (TypeError, ValueError):
                    interval_val = 60
                self.ui_email_check_interval.setValue(interval_val)

            if hasattr(self, 'ui_email_buffer'):
                raw_email_buf = self.settings.get("core.auto-pulse.email.buffer-seconds", 30)
                try:
                    email_buf_val = int(30 if raw_email_buf is None else raw_email_buf)
                except (TypeError, ValueError):
                    email_buf_val = 30
                self.ui_email_buffer.setValue(email_buf_val)

            limit = self.settings.get("core.somatic.token-usage-limit")
            if limit is None:
                limit = self.settings.get("core.somatic.session-token-cap", self.settings.get("core.somatic.cognitive-budget", 400000))
            limit = int(limit)
            self.ui_agency_limit.setValue(limit)
            self.ui_agency_limit_val.setText(f"{limit:,} tokens")

            if hasattr(self, 'ui_quiet_hours_enabled'):
                qh_enabled = bool(self.settings.get("core.somatic.quiet-hours-enabled", True))
                self.ui_quiet_hours_enabled.setChecked(qh_enabled)
                start_str = str(self.settings.get("core.somatic.quiet-hours-start", "22:00") or "22:00")
                end_str = str(self.settings.get("core.somatic.quiet-hours-end", "06:00") or "06:00")
                t_start = QTime.fromString(start_str, "HH:mm")
                t_end = QTime.fromString(end_str, "HH:mm")
                self.ui_quiet_hours_start.setTime(t_start if t_start.isValid() else QTime(22, 0))
                self.ui_quiet_hours_end.setTime(t_end if t_end.isValid() else QTime(6, 0))
                self.ui_quiet_hours_start.setEnabled(qh_enabled)
                self.ui_quiet_hours_end.setEnabled(qh_enabled)

            whitelist = self.settings.get("core.auto-pulse.whitelist", [])
            self.ui_whatsapp_whitelist.clear()
            self.ui_whatsapp_whitelist.addItems(whitelist)

            group_whitelist = self.settings.get("core.auto-pulse.group-whitelist", [])
            if hasattr(self, 'ui_whatsapp_group_whitelist'):
                self.ui_whatsapp_group_whitelist.clear()
                self.ui_whatsapp_group_whitelist.addItems(group_whitelist)

            pulse_all_dms = self.settings.get("core.auto-pulse.pulse-all-dms", False)
            if hasattr(self, 'ui_wa_pulse_all_dms'):
                self.ui_wa_pulse_all_dms.setChecked(pulse_all_dms)
                if hasattr(self, 'ui_wa_number_whitelist_container'):
                    self.ui_wa_number_whitelist_container.setHidden(pulse_all_dms)

            pulse_all_groups = self.settings.get("core.auto-pulse.pulse-all-groups", False)
            if hasattr(self, 'ui_wa_pulse_all_groups'):
                self.ui_wa_pulse_all_groups.setChecked(pulse_all_groups)
                if hasattr(self, 'ui_wa_group_whitelist_container'):
                    self.ui_wa_group_whitelist_container.setHidden(pulse_all_groups)

            pulse_on_mentions = self.settings.get("core.auto-pulse.pulse-on-mentions", False)
            if hasattr(self, 'ui_wa_pulse_on_mentions'):
                self.ui_wa_pulse_on_mentions.setChecked(pulse_on_mentions)

            self.ui_wa_buffer.setValue(self.settings.get(
                "core.auto-pulse.buffer-seconds", 30))
            self.ui_low_token_mode.setChecked(
                self.settings.get("core.low-token-mode", False))
            self.ui_max_memories.setValue(self.settings.get(
                "core.agent.max-short-term-memories", 24))

            # Desktop Control settings
            if hasattr(self, 'ui_use_desktop'):
                self._desktop_engram_active = self._is_desktop_engram_enabled_for_current_agent()
                allow_interactions = bool(self.settings.get("core.desktop.allow_interactions", True))
                self.ui_use_desktop.setChecked(allow_interactions)
                if hasattr(self, '_sync_desktop_inputs'):
                    self._sync_desktop_inputs(allow_interactions)
                self.ui_desktop_persist_session.setChecked(
                    bool(self.settings.get("core.desktop.persist_session", True)))
                self.ui_desktop_override_shortcut.setText(
                    str(self.settings.get("core.desktop.override_shortcut", "CTRL+SHIFT+Escape") or "CTRL+SHIFT+Escape"))
                try:
                    max_dim = int(self.settings.get("core.desktop.screenshot_max_dimension", 854))
                except (TypeError, ValueError):
                    max_dim = 854
                self.ui_desktop_screenshot_max_dim.setValue(max(256, min(4096, max_dim)))
                try:
                    idle_min = int(self.settings.get("core.desktop.idle_timeout_minutes", 10))
                except (TypeError, ValueError):
                    idle_min = 10
                self.ui_desktop_idle_timeout.setValue(max(0, min(120, idle_min)))
                has_token = bool(str(self.settings.get("core.desktop.restore_token", "") or "").strip())
                self.ui_desktop_token_status.setText(
                    "Saved screen permission active." if has_token else "No saved screen permission."
                )

            # Social checkboxes
            if hasattr(self, 'ui_use_email'):
                self.ui_use_email.setChecked(
                    self.settings.get("core.tools.email", False))
            if hasattr(self, 'ui_use_whatsapp'):
                self.ui_use_whatsapp.setChecked(
                    self.settings.get("core.tools.whatsapp", False))
            if hasattr(self, 'ui_use_moltbook'):
                self.ui_use_moltbook.setChecked(
                    self.settings.get("core.tools.moltbook", False))
            if hasattr(self, 'ui_use_mastodon'):
                self.ui_use_mastodon.setChecked(
                    self.settings.get("core.tools.mastodon", False))
            self._update_social_accordions()

        self.load_system_config()
        self._is_loading = False

    def save_settings(self):
        if self._is_loading:
            return

        if self.settings:
            self.settings.set("core.agent.name", self.ui_agent_name.text())
            self.settings.set("core.agent.gender", self.ui_gender.currentText())
            self.settings.set("core.agent.archetype", self.ui_archetype.text())
            self.settings.set("core.agent.base-personality",
                              self.ui_base_personality.toPlainText())

            core_values = self.ui_core_values.get_items()
            self.settings.set("core.agent.core-values", core_values)
            # User/agent-facing 'Aspirations' are intentionally persisted under the legacy 'core.agent.overarching-goals' key on disk.
            goals = self.ui_overarching_goals.get_items()
            self.settings.set("core.agent.overarching-goals", goals)

            if hasattr(self, 'ui_tts_gender'):
                gender_txt = self.ui_tts_gender.currentText()
                if "Female" in gender_txt:
                    gender_val = "Female"
                elif "Male" in gender_txt:
                    gender_val = "Male"
                else:
                    gender_val = "Non-binary"
                self.settings.set("core.tts.gemini.gender", gender_val)

                age_full = self.ui_tts_age.currentText()
                age_val = age_full.split("(")[0].strip()
                self.settings.set("core.tts.gemini.age", age_val)

                accent_txt = self.ui_tts_accent.currentText()
                if accent_txt == "Custom...":
                    self.settings.set("core.tts.gemini.accent", "Custom")
                    custom_acc = self.ui_tts_custom_accent.text().strip()
                    self.settings.set("core.tts.gemini.custom-accent", custom_acc)
                    effective_accent = custom_acc or "South African"
                else:
                    self.settings.set("core.tts.gemini.accent", accent_txt)
                    self.settings.set("core.tts.gemini.custom-accent", "")
                    effective_accent = accent_txt

                style_txt = self.ui_tts_style.currentText()
                if style_txt == "Custom...":
                    self.settings.set("core.tts.gemini.style", "Custom")
                    custom_sty = self.ui_tts_custom_style.text().strip()
                    self.settings.set("core.tts.gemini.custom-style", custom_sty)
                    effective_style = custom_sty or "Warm & Empathetic"
                else:
                    self.settings.set("core.tts.gemini.style", style_txt)
                    self.settings.set("core.tts.gemini.custom-style", "")
                    effective_style = style_txt

                self.settings.set("core.tts.gemini.allow-agent-override", self.ui_tts_allow_agent_override.isChecked())

                from core.audio_output import resolve_base_voice, normalize_gemini_voice_models
                auto_voice = resolve_base_voice(gender_val, age_val, effective_style)

                if hasattr(self, 'ui_tts_base_voice'):
                    choice = self.ui_tts_base_voice.currentData()
                    if choice == "custom_voice_id":
                        self.settings.set("core.tts.gemini.voice-selection-mode", "custom_voice_id")
                        c_id = self.ui_tts_custom_voice_id.text().strip() if hasattr(self, 'ui_tts_custom_voice_id') else ""
                        self.settings.set("core.tts.gemini.custom-voice-id", c_id)
                        final_voice = c_id if c_id else auto_voice
                        self.settings.set("core.tts.gemini.model-name", final_voice)
                        self.ui_voice.setText(final_voice)
                    elif choice == "auto":
                        self.settings.set("core.tts.gemini.voice-selection-mode", "auto")
                        self.settings.set("core.tts.gemini.model-name", auto_voice)
                        self.ui_voice.setText(auto_voice)
                    else:
                        self.settings.set("core.tts.gemini.voice-selection-mode", "prebuilt")
                        self.settings.set("core.tts.gemini.model-name", choice)
                        self.ui_voice.setText(choice)
                else:
                    self.settings.set("core.tts.gemini.model-name", auto_voice)
                    self.ui_voice.setText(auto_voice)

                if hasattr(self, "ui_voice_gemini_model"):
                    selected_tts_model = self._read_combo_or_custom(
                        self.ui_voice_gemini_model,
                        getattr(self, "ui_voice_gemini_custom_model", None),
                        "gemini-3.8-flash-tts",
                    )
                    self.settings.set("core.tts.gemini.tts-model", selected_tts_model)

                models = self.settings.get("core.gemini.voice-models")
                self.settings.set("core.gemini.voice-models", normalize_gemini_voice_models(models))

                # Reset override-prompt when user saves from GUI so user choices take effect
                self.settings.set("core.tts.gemini.override-prompt", False)

            self.settings.set("core.tts.gemini.prompt.profile",
                              self.ui_voice_prompt.toPlainText())
            if not hasattr(self, 'ui_tts_gender'):
                self.settings.set("core.tts.gemini.model-name", self.ui_voice.text())
            self.settings.set("core.tts.piper.model-name-piper",
                              self.ui_fallback_voice.text())

            tts_provider = "gemini" if self.ui_use_gemini_tts.isChecked() else "piper"
            self.settings.set("core.tts.provider", tts_provider)
            self.settings.set("core.tts.piper.prefer-piper", tts_provider == "piper")

            if hasattr(self, 'ui_gemini_tts_api_key'):
                self.settings.set_env(
                    "GEMINI_TTS_API_KEY", self.ui_gemini_tts_api_key.text().strip())

            self.ui_use_gemini_api.isChecked()
            use_claude = self.ui_use_claude_api.isChecked()
            use_chatgpt = self.ui_use_chatgpt_api.isChecked()
            use_deepseek = self.ui_use_deepseek_api.isChecked()
            use_openrouter = getattr(self, 'ui_use_openrouter_api', None) and self.ui_use_openrouter_api.isChecked()

            if use_claude:
                self.settings.set("core.api-provider", "claude")
            elif use_chatgpt:
                self.settings.set("core.api-provider", "chatgpt")
            elif use_deepseek:
                self.settings.set("core.api-provider", "deepseek")
            elif use_openrouter:
                self.settings.set("core.api-provider", "openrouter")
            else:
                self.settings.set("core.api-provider", "gemini")

            if hasattr(self, 'ui_gemini_api_key'):
                self.settings.set_env(
                    "GEMINI_API_KEY", self.ui_gemini_api_key.text().strip())

            if hasattr(self, 'ui_claude_api_key'):
                self.settings.set_env(
                    "CLAUDE_API_KEY", self.ui_claude_api_key.text().strip())

            if hasattr(self, 'ui_chatgpt_api_key'):
                self.settings.set_env(
                    "OPENAI_API_KEY", self.ui_chatgpt_api_key.text().strip())

            if hasattr(self, 'ui_deepseek_api_key'):
                self.settings.set_env(
                    "DEEPSEEK_API_KEY", self.ui_deepseek_api_key.text().strip())

            if hasattr(self, 'ui_openrouter_api_key'):
                self.settings.set_env(
                    "OPENROUTER_API_KEY", self.ui_openrouter_api_key.text().strip())

            for p in ["gemini", "claude", "chatgpt", "deepseek", "openrouter"]:
                self._save_provider_model_controls(p)

            # Save Media Provider settings
            if hasattr(self, 'selected_media_provider'):
                self.settings.set("core.media.image-provider", self.selected_media_provider)

            if hasattr(self, 'ui_media_gemini_model'):
                g_model = self.ui_media_gemini_custom_model.text().strip() if self.ui_media_gemini_model.currentText() == "Custom..." else self.ui_media_gemini_model.currentText()
                self.settings.set("core.media.gemini.model", g_model)

            if hasattr(self, 'ui_media_openrouter_model'):
                o_model = self._get_openrouter_image_current_value()
                self.settings.set("core.media.openrouter.model", o_model)

            if hasattr(self, 'ui_media_gemini_api_key'):
                self.settings.set_env("GEMINI_IMAGE_API_KEY", self.ui_media_gemini_api_key.text().strip())

            if hasattr(self, 'ui_media_openrouter_api_key'):
                self.settings.set_env("OPENROUTER_IMAGE_API_KEY", self.ui_media_openrouter_api_key.text().strip())


            if hasattr(self, 'ui_mastodon_url'):
                self.settings.set_env("MASTODON_API_BASE_URL",
                                      self.ui_mastodon_url.text().strip())
            if hasattr(self, 'ui_mastodon_token'):
                mastodon_token = self.ui_mastodon_token.text().strip()
                self.settings.set_env("MASTODON_ACCESS_TOKEN", mastodon_token)
                self.settings.set_env("MASTODON_API_TOKEN", mastodon_token)
            if hasattr(self, 'ui_moltbook_api_key'):
                self.settings.set_env("MOLTBOOK_API_KEY",
                                      self.ui_moltbook_api_key.text().strip())

            # Email save
            if hasattr(self, 'ui_email_address'):
                self.settings.set_env("EMAIL_ADDRESS", self.ui_email_address.text())
                auth_type = "oauth2" if self.ui_email_auth_oauth_radio.isChecked() else "password"
                self.settings.set_env("EMAIL_AUTH_TYPE", auth_type)
                self.settings.set_env("EMAIL_PROVIDER_PRESET", self.ui_email_provider.currentText())
                self.settings.set_env("EMAIL_PASSWORD", self.ui_email_password.text())
                self.settings.set_env("EMAIL_OAUTH_CLIENT_ID", self.ui_email_oauth_client_id.text())
                self.settings.set_env("EMAIL_OAUTH_CLIENT_SECRET", self.ui_email_oauth_client_secret.text())
                self.settings.set_env("EMAIL_OAUTH_REFRESH_TOKEN", self.ui_email_oauth_refresh_token.text())

                self.settings.set_env("EMAIL_IMAP_HOST", self.ui_email_imap_host.text())
                self.settings.set_env("EMAIL_IMAP_PORT", self.ui_email_imap_port.text())
                self.settings.set_env("EMAIL_IMAP_SECURITY", self.ui_email_imap_security.currentText())

                self.settings.set_env("EMAIL_SMTP_HOST", self.ui_email_smtp_host.text())
                self.settings.set_env("EMAIL_SMTP_PORT", self.ui_email_smtp_port.text())
                self.settings.set_env("EMAIL_SMTP_SECURITY", self.ui_email_smtp_security.currentText())

                self.settings.set_env("EMAIL_DISPLAY_NAME", self.ui_email_display_name.text())
                self.settings.set_env("EMAIL_USERNAME", self.ui_email_username.text())
                if hasattr(self, 'ui_email_archive_local'):
                    is_arch = self.ui_email_archive_local.isChecked()
                    self.settings.set_env("EMAIL_ARCHIVE_LOCAL", "true" if is_arch else "false")
                    self.settings.set("core.tools.email_archive_local", is_arch)
                if hasattr(self, 'ui_email_delete_from_server'):
                    is_del = self.ui_email_delete_from_server.isChecked()
                    self.settings.set_env("EMAIL_DELETE_FROM_SERVER", "true" if is_del else "false")
                    self.settings.set("core.tools.email_delete_from_server", is_del)

            if hasattr(self, 'ui_email_pulse_all'):
                self.settings.set("core.auto-pulse.email.pulse-all-emails", self.ui_email_pulse_all.isChecked())
            if hasattr(self, 'ui_email_whitelist'):
                email_whitelist = [
                    self.ui_email_whitelist.item(i).text().strip()
                    for i in range(self.ui_email_whitelist.count())
                    if self.ui_email_whitelist.item(i).text().strip()
                ]
                self.settings.set("core.auto-pulse.email.whitelist", email_whitelist)
            if hasattr(self, 'ui_email_check_interval'):
                self.settings.set("core.auto-pulse.email.check-interval-seconds", self.ui_email_check_interval.value())
            if hasattr(self, 'ui_email_buffer'):
                self.settings.set("core.auto-pulse.email.buffer-seconds", self.ui_email_buffer.value())

            limit_val = self.ui_agency_limit.value()
            self.settings.set("core.somatic.token-usage-limit", limit_val)
            self.settings.set("core.somatic.session-token-cap", limit_val)
            self.settings.set("core.somatic.cognitive-budget", limit_val)
            if hasattr(self, 'ui_quiet_hours_enabled'):
                self.settings.set("core.somatic.quiet-hours-enabled", self.ui_quiet_hours_enabled.isChecked())
                self.settings.set("core.somatic.quiet-hours-start", self.ui_quiet_hours_start.time().toString("HH:mm"))
                self.settings.set("core.somatic.quiet-hours-end", self.ui_quiet_hours_end.time().toString("HH:mm"))
            whitelist = [self.ui_whatsapp_whitelist.item(
                i).text() for i in range(self.ui_whatsapp_whitelist.count())]
            self.settings.set("core.auto-pulse.whitelist", whitelist)

            if hasattr(self, 'ui_whatsapp_group_whitelist'):
                group_whitelist = [self.ui_whatsapp_group_whitelist.item(
                    i).text() for i in range(self.ui_whatsapp_group_whitelist.count())]
                self.settings.set("core.auto-pulse.group-whitelist", group_whitelist)

            if hasattr(self, 'ui_wa_pulse_all_dms'):
                self.settings.set("core.auto-pulse.pulse-all-dms", self.ui_wa_pulse_all_dms.isChecked())
            if hasattr(self, 'ui_wa_pulse_all_groups'):
                self.settings.set("core.auto-pulse.pulse-all-groups", self.ui_wa_pulse_all_groups.isChecked())
            if hasattr(self, 'ui_wa_pulse_on_mentions'):
                self.settings.set("core.auto-pulse.pulse-on-mentions", self.ui_wa_pulse_on_mentions.isChecked())

            self.settings.set("core.auto-pulse.buffer-seconds",
                              self.ui_wa_buffer.value())
            self.settings.set("core.low-token-mode",
                              self.ui_low_token_mode.isChecked())
            self.settings.set("core.agent.max-short-term-memories",
                              self.ui_max_memories.value())

            # Tools
            if hasattr(self, 'ui_use_desktop'):
                self.settings.set("core.desktop.allow_interactions", self.ui_use_desktop.isChecked())
                self.settings.set("core.desktop.persist_session", self.ui_desktop_persist_session.isChecked())
                self.settings.set(
                    "core.desktop.override_shortcut",
                    self.ui_desktop_override_shortcut.text().strip() or "CTRL+SHIFT+Escape",
                )
                self.settings.set("core.desktop.screenshot_max_dimension", self.ui_desktop_screenshot_max_dim.value())
                self.settings.set("core.desktop.idle_timeout_minutes", self.ui_desktop_idle_timeout.value())
            if hasattr(self, 'ui_use_email'):
                self.settings.set("core.tools.email", self.ui_use_email.isChecked())
            if hasattr(self, 'ui_use_whatsapp'):
                self.settings.set("core.tools.whatsapp", self.ui_use_whatsapp.isChecked())
            if hasattr(self, 'ui_use_moltbook'):
                self.settings.set("core.tools.moltbook", self.ui_use_moltbook.isChecked())
            if hasattr(self, 'ui_use_mastodon'):
                self.settings.set("core.tools.mastodon", self.ui_use_mastodon.isChecked())

            self.settings.save()

        self.save_system_config()
        self.settings_saved.emit()

    def on_save_clicked(self):
        if self.wizard_mode:
            if self.current_section_index < 6:
                self.set_section(self.current_section_index + 1)
            else:
                if self.settings:
                    self.settings.set("core.first-run", False)
                self.save_settings()
                self.set_wizard_mode(False)
                self.wizard_finished.emit()
                self.close_requested.emit()
        else:
            self.save_settings()
            self.close_requested.emit()

    def closeEvent(self, event):
        if hasattr(self, 'whatsapp_timer') and self.whatsapp_timer is not None:
            self.whatsapp_timer.stop()
        super().closeEvent(event)

    def deleteLater(self):
        if hasattr(self, 'whatsapp_timer') and self.whatsapp_timer is not None:
            self.whatsapp_timer.stop()
        super().deleteLater()
