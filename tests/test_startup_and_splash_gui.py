"""Startup & splash screen resilience tests (`src/main.py` & `src/gui/splash_screen.py`).

Covers:
- `_ensure_chroma_onnx_model()`: cache hit, XDG cache symlink hit, pytest guard,
  valid archive extraction + progress callbacks, SHA-256 mismatch abort & temp cleanup,
  and offline/HTTP failure UX.
- `qt_message_handler()`: Wayland/FFmpeg/multimedia debug downgrade and Qt severity mapping.
- `LoadingCard` & `LoadingRotator` widget lifecycle (`set_status`, `rotate`, painting, cleanup).
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
from pathlib import Path
import tarfile
from unittest.mock import MagicMock, patch

from PySide6.QtCore import QtMsgType
import pytest

import main as app_main
from gui.splash_screen import LoadingCard, LoadingRotator


def _build_valid_onnx_tar_gz() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for fname in app_main.CHROMA_ONNX_FILES:
            data = f"stub-{fname}".encode("utf-8")
            info = tarfile.TarInfo(name=f"onnx/{fname}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_qt_message_handler_filtering_and_severity_routing(caplog):
    with caplog.at_level(logging.DEBUG):
        app_main.qt_message_handler(QtMsgType.QtWarningMsg, None, "qt.qpa.wayland: noisy warning")
        app_main.qt_message_handler(QtMsgType.QtWarningMsg, None, "QWaylandSurface: ignored")
        app_main.qt_message_handler(QtMsgType.QtWarningMsg, None, "qt.multimedia.ffmpeg backend info")
        app_main.qt_message_handler(QtMsgType.QtDebugMsg, None, "debug msg")
        app_main.qt_message_handler(QtMsgType.QtInfoMsg, None, "info msg")
        app_main.qt_message_handler(QtMsgType.QtWarningMsg, None, "real warning msg")
        app_main.qt_message_handler(QtMsgType.QtCriticalMsg, None, "critical msg")
        app_main.qt_message_handler(QtMsgType.QtFatalMsg, None, "fatal msg")
        app_main.qt_message_handler(999, None, "fallback msg")

    by_msg = {rec.message: rec.levelno for rec in caplog.records}
    assert by_msg["Qt Wayland: qt.qpa.wayland: noisy warning"] == logging.DEBUG
    assert by_msg["Qt Wayland: QWaylandSurface: ignored"] == logging.DEBUG
    assert by_msg["Qt: qt.multimedia.ffmpeg backend info"] == logging.DEBUG
    assert by_msg["Qt: debug msg"] == logging.DEBUG
    assert by_msg["Qt: info msg"] == logging.INFO
    assert by_msg["Qt: real warning msg"] == logging.WARNING
    assert by_msg["Qt: critical msg"] == logging.ERROR
    assert by_msg["Qt: fatal msg"] == logging.CRITICAL
    assert by_msg["Qt: fallback msg"] == logging.DEBUG


def test_ensure_chroma_onnx_model_cache_hits_sha_mismatch_download_and_offline_ux(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    fake_xdg_cache = tmp_path / "xdg_cache"
    fake_home.mkdir()
    fake_xdg_cache.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("XDG_CACHE_HOME", str(fake_xdg_cache))
    monkeypatch.setattr(app_main.paths, "get_app_cache_dir", lambda: str(fake_xdg_cache))

    # 1. Default pytest guard returns False without hitting network & notifies status_callback
    statuses = []
    assert app_main._ensure_chroma_onnx_model(status_callback=statuses.append) is False
    assert any("one-time setup" in s for s in statuses)

    # 2. XDG cache hit -> symlinks into ~/.cache and returns True immediately
    xdg_onnx_dir = fake_xdg_cache / "chroma" / "onnx_models" / "all-MiniLM-L6-v2" / "onnx"
    xdg_onnx_dir.mkdir(parents=True)
    for fname in app_main.CHROMA_ONNX_FILES:
        (xdg_onnx_dir / fname).write_text("ok", encoding="utf-8")

    assert app_main._ensure_chroma_onnx_model() is True
    home_target = fake_home / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
    assert home_target.is_symlink()
    # Direct ~/.cache hit on second call
    assert app_main._ensure_chroma_onnx_model() is True

    # Reset both caches for download/verification tests
    home_target.unlink()
    for fname in app_main.CHROMA_ONNX_FILES:
        (xdg_onnx_dir / fname).unlink()

    tar_bytes = _build_valid_onnx_tar_gz()
    tar_sha = hashlib.sha256(tar_bytes).hexdigest()

    class _FakeResp:
        def __init__(self, payload: bytes):
            self._payload = payload
            self.headers = {"Content-Length": str(len(payload))}
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def raise_for_status(self):
            pass
        def iter_content(self, chunk_size=65536):
            mid = max(1, len(self._payload) // 2)
            yield self._payload[:mid]
            yield self._payload[mid:]

    # 3. SHA-256 mismatch aborts cleanly & removes temporary archive
    with patch("requests.get", return_value=_FakeResp(b"corrupted-archive-bytes")):
        ok_bad = app_main._ensure_chroma_onnx_model(status_callback=statuses.append, allow_in_tests=True)
    assert ok_bad is False
    assert list(home_target.glob("*.tmp")) == []

    # 4. Offline / connection error returns False cleanly without crashing
    with patch("requests.get", side_effect=ConnectionError("network offline")):
        ok_off = app_main._ensure_chroma_onnx_model(status_callback=statuses.append, allow_in_tests=True)
    assert ok_off is False

    # 5. Valid download matching SHA-256 reports progress, extracts all 6 files, removes tmp, returns True
    statuses.clear()
    monkeypatch.setattr(app_main, "CHROMA_ONNX_SHA256", tar_sha)
    with patch("requests.get", return_value=_FakeResp(tar_bytes)):
        ok_good = app_main._ensure_chroma_onnx_model(status_callback=statuses.append, allow_in_tests=True)
    assert ok_good is True
    assert app_main._is_chroma_onnx_ready(str(home_target)) is True
    assert any("Extracting local memory model" in s for s in statuses)
    assert any("%" in s for s in statuses)
    assert list(home_target.glob("*.tmp")) == []


def test_loading_card_and_rotator_widget_lifecycle(qapp):
    card = LoadingCard()
    try:
        assert card.title_label.text() == "Open Amity"
        assert card.status_label.text() == ""
        assert isinstance(card.rotator, LoadingRotator)
        assert card.rotator.timer.isActive() is True

        card.set_status("Starting agents...")
        assert card.status_label.text() == "Starting agents..."

        prev_angle = card.rotator.angle
        card.rotator.rotate()
        assert card.rotator.angle == (prev_angle + 10) % 360

        # Exercise paintEvent cleanly offscreen
        card.show()
        qapp.processEvents()
        pixmap = card.grab()
        assert not pixmap.isNull()
        assert pixmap.width() == 256 and pixmap.height() == 192
    finally:
        card.rotator.timer.stop()
        card.close()
        card.deleteLater()
        qapp.processEvents()
