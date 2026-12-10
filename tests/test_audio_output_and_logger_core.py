"""High-value behavioural unit tests for `src/core/audio_output.py` & `src/core/logger_config.py`.

Covers:
- `load_piper_voice()`: invalid voice name normalization, cache hit, HuggingFace
  download with mocked `requests.get`, atomic `.tmp` rename, offline failure cleanup.
- `TTSWorker._play_cached_opus_file()` & `_wait_for_ffplay()`: odd-byte PCM stitching,
  BrokenPipe resilience, stop interruption, ffplay timeout kill fallback.
- `_synthesize_gemini_to_opus()`: somatic demeanor injection, voice resolution,
  3-tier fallback retry on SAFETY/ffmpeg error, valid `.opus` output return.
- `logger_config.py`: `PrimpLogFilter`, `VerbosityFilter`, `BaseFormatter.get_source`
  across all source paths, `ConsoleLogFilter`, `ColorFormatter`, `FileFormatter`,
  `AgentDispatchingHandler` per-agent log routing, and `setup_logging()`.
"""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests

from core import audio_output
from core import logger_config
from core.settings_manager import SettingsManager


# ---------------------------------------------------------------------------
# 1. audio_output.py: load_piper_voice, cached opus playback & Gemini-to-opus
# ---------------------------------------------------------------------------

def test_load_piper_voice_normalization_download_cache_hit_and_offline_cleanup(isolated_agent_env, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "isolated_home"))
    app_data = Path(isolated_agent_env["app_data"])
    piper_dir = app_data / "piper_voices"
    sm = SettingsManager(agent_id=isolated_agent_env["agent_id"])

    class _FakeResp:
        def __init__(self, payload: bytes):
            self._payload = payload
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def raise_for_status(self):
            pass
        def iter_content(self, chunk_size=65536):
            yield self._payload

    fake_voice_obj = MagicMock()
    statuses = []

    # 1. Legacy "cori" / malformed names normalize to en_GB-cori-high; downloads .onnx & .onnx.json
    sm.set("core.tts.piper.model-name-piper", "cori")
    with (
        patch("core.audio_output.requests.get", side_effect=[_FakeResp(b"onnx-bytes"), _FakeResp(b'{"sr":22050}')]) as m_get,
        patch.dict(sys.modules, {"piper": MagicMock(), "piper.voice": MagicMock(PiperVoice=MagicMock(load=MagicMock(return_value=fake_voice_obj)))}),
    ):
        loaded = audio_output.load_piper_voice(settings=sm, status_callback=statuses.append)

    assert loaded is fake_voice_obj
    assert m_get.call_count == 2
    assert any("Downloading local voice model" in s for s in statuses)
    assert (piper_dir / "en_GB-cori-high.onnx").exists()
    assert (piper_dir / "en_GB-cori-high.onnx.json").exists()

    # 2. Second call hits cache with zero HTTP downloads
    sm.set("core.tts.piper.model-name-piper", "bad-short")  # < 3 parts -> fallback to en_GB-cori-high
    with (
        patch("core.audio_output.requests.get") as m_get2,
        patch.dict(sys.modules, {"piper": MagicMock(), "piper.voice": MagicMock(PiperVoice=MagicMock(load=MagicMock(return_value=fake_voice_obj)))}),
    ):
        loaded2 = audio_output.load_piper_voice(settings=sm)
    assert loaded2 is fake_voice_obj
    assert m_get2.call_count == 0

    # 3. Offline download failure cleans up temp files and returns None
    sm.set("core.tts.piper.model-name-piper", "en_US-lessac-high")
    with patch("core.audio_output.requests.get", side_effect=requests.ConnectionError("offline")):
        loaded3 = audio_output.load_piper_voice(settings=sm)
    assert loaded3 is None
    assert list(piper_dir.glob("*.tmp")) == []


def test_tts_worker_play_cached_opus_and_wait_for_ffplay(isolated_agent_env, tmp_path):
    opus_path = tmp_path / "cached.opus"
    opus_path.write_bytes(b"OggS-fake")

    worker = audio_output.TTSWorker(agent_id=isolated_agent_env["agent_id"], text="Hi")

    # 1. Successful cached playback with odd-byte PCM chunk stitching & oscilloscope telemetry
    dec_proc = MagicMock()
    dec_proc.stdout = io.BytesIO(b"\x01\x02\x03\x04\x05")  # 5 bytes -> stitches + pads to 6 bytes
    dec_proc.returncode = 0
    dec_proc.poll.return_value = 0

    play_proc = MagicMock()
    play_proc.stdin = io.BytesIO()
    play_proc.poll.return_value = 0
    play_proc.wait.return_value = 0

    started_ev = []
    worker.started_playback.connect(lambda: started_ev.append(True))

    with patch("core.audio_output.subprocess.Popen", side_effect=[dec_proc, play_proc]):
        ok = worker._play_cached_opus_file(str(opus_path))
    assert ok is True
    assert len(started_ev) == 1

    # 2. BrokenPipeError during ffplay write degrades gracefully
    dec_proc2 = MagicMock()
    dec_proc2.stdout = io.BytesIO(b"\x00\x01" * 16)
    dec_proc2.returncode = 0
    dec_proc2.poll.return_value = 0

    play_proc2 = MagicMock()
    play_proc2.stdin = MagicMock()
    play_proc2.stdin.write.side_effect = BrokenPipeError("closed")
    play_proc2.poll.return_value = 0
    with patch("core.audio_output.subprocess.Popen", side_effect=[dec_proc2, play_proc2]):
        worker._play_cached_opus_file(str(opus_path))

    # 3. _wait_for_ffplay kills hung ffplay cleanly when deadline expires, and on stop()
    hung = MagicMock()
    hung.wait.side_effect = [subprocess.TimeoutExpired(cmd="ffplay", timeout=0.15), 0]
    worker.process = hung
    worker._is_stopped = False
    clock = iter([100.0, 100.1, 200.0])
    with patch("core.audio_output.time.monotonic", side_effect=lambda: next(clock)):
        worker._wait_for_ffplay(total_pcm_bytes=4800, sample_rate=24000)
    hung.kill.assert_called_once()

    stopped_proc = MagicMock()
    worker.process = stopped_proc
    worker._is_stopped = True
    worker._wait_for_ffplay(total_pcm_bytes=4800, sample_rate=24000)
    stopped_proc.kill.assert_called_once()


def test_synthesize_gemini_to_opus_retry_and_success(isolated_agent_env, tmp_path):
    agent_id = isolated_agent_env["agent_id"]
    agent_dir = Path(isolated_agent_env["agent_dir"])
    (agent_dir / "somatic_state.json").write_text(json.dumps({"percent": 60}), encoding="utf-8")

    sm = SettingsManager(agent_id=agent_id)
    out_opus = tmp_path / "out.opus"

    def _chunk(data: bytes, finish_reason=None):
        part = SimpleNamespace(inline_data=SimpleNamespace(data=data))
        cand = SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason=finish_reason)
        return SimpleNamespace(candidates=[cand])

    bad_stream = [_chunk(b"", finish_reason=SimpleNamespace(name="SAFETY"))]
    good_stream = [_chunk(b"\x01\x02\x03"), _chunk(b"\x04\x05")]

    fake_client = MagicMock()
    fake_client.models.generate_content_stream.side_effect = [iter(bad_stream), iter(good_stream)]

    def _fake_popen(*a, **kw):
        proc = MagicMock()
        proc.stdin = io.BytesIO()
        proc.stderr = io.BytesIO(b"")
        proc.returncode = 0
        proc.poll.return_value = 0
        # Simulate ffmpeg creating non-empty opus output on second attempt
        if fake_client.models.generate_content_stream.call_count >= 2:
            out_opus.write_bytes(b"OggS-encoded-opus")
        return proc

    with (
        patch("core.audio_output.genai.Client", return_value=fake_client),
        patch("core.audio_output.subprocess.Popen", side_effect=_fake_popen),
        patch("core.audio_output.time.sleep"),
    ):
        res_path = audio_output._synthesize_gemini_to_opus(
            "Hello world",
            str(out_opus),
            sm,
            agent_id=agent_id,
            api_key="fake-key",
        )
    assert res_path == os.path.abspath(str(out_opus))
    assert fake_client.models.generate_content_stream.call_count == 2


# ---------------------------------------------------------------------------
# 2. logger_config.py: Filters, Formatters, Dispatching & setup_logging
# ---------------------------------------------------------------------------

def _make_record(name: str, level: int, msg: str, pathname: str = "/repo/src/core/orchestrator.py", **extra):
    rec = logging.LogRecord(name, level, pathname, 10, msg, (), None)
    for k, v in extra.items():
        setattr(rec, k, v)
    return rec


def test_logger_config_filters_formatters_dispatching_and_setup(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.name", "LogAgent")
    sm.save()
    logger_config._agent_names.pop(agent_id, None)

    # 1. PrimpLogFilter & VerbosityFilter
    logger_config.set_active_websearch_agent_id(agent_id)
    tok = logger_config.agent_id_var.set(None)
    try:
        primp_rec = _make_record("primp", logging.INFO, "GET /")
        assert logger_config.PrimpLogFilter().filter(primp_rec) is True
        assert primp_rec.name == "tool.WebSearch"
        assert logger_config.agent_id_var.get() == agent_id

        afc_rec = _make_record("google_genai.models", logging.INFO, "AFC will be disabled")
        logger_config.VerbosityFilter().filter(afc_rec)
        assert afc_rec.levelno == logging.DEBUG

        httpx_rec = _make_record("httpx", logging.INFO, "HTTP/1.1 200")
        logger_config.VerbosityFilter().filter(httpx_rec)
        assert httpx_rec.levelno == logging.DEBUG
    finally:
        logger_config.agent_id_var.reset(tok)
        logger_config.set_active_websearch_agent_id(None)

    # 2. BaseFormatter.get_source across all repo path patterns
    bf = logger_config.BaseFormatter()
    assert bf.get_source(_make_record("primp", logging.INFO, "x")) == "tool.WebSearch"
    assert bf.get_source(_make_record("custom.mod", logging.INFO, "x")) == "custom.mod"
    assert bf.get_source(_make_record("root", logging.INFO, "x", "/repo/src/engrams/workers/gemini_worker/engram/worker.py")) == "geminiworker.Main"
    assert bf.get_source(_make_record("root", logging.INFO, "x", "/repo/src/engrams/workers/claude_worker/engram/worker.py")) == "core.ClaudeWorker"
    assert bf.get_source(_make_record("root", logging.INFO, "x", "/repo/src/engrams/tools/mastodon/engram/tool.py")) == "tool.Mastodon"
    assert bf.get_source(_make_record("core", logging.INFO, "x", "/repo/src/core/__init__.py")) == "core.Init"
    assert bf.get_source(_make_record("core", logging.INFO, "x", "/repo/src/core/pulse_engine.py")) == "core.PulseEngine"
    assert bf.get_source(_make_record("core", logging.INFO, "x", "/repo/src/gui/__init__.py")) == "core.GUI"
    assert bf.get_source(_make_record("core", logging.INFO, "x", "/repo/src/gui/main_window.py")) == "core.GUI.MainWindow"
    assert bf.get_source(_make_record("core", logging.INFO, "x", "/repo/src/tools/__init__.py")) == "tool.Init"
    assert bf.get_source(_make_record("core", logging.INFO, "x", "/repo/src/tools/email_tool.py")) == "tool.Email"
    assert bf.get_source(_make_record("core", logging.INFO, "x", "/repo/src/main.py")) == "core.Init"
    assert bf.get_source(_make_record("core", logging.INFO, "x", "/tmp/external.py")) == "other"

    # 3. ConsoleLogFilter suppresses thoughts/tools at INFO, allows WARNING/ERROR
    clf = logger_config.ConsoleLogFilter()
    assert clf.filter(_make_record("gemini.Thoughts", logging.INFO, "thinking")) is False
    assert clf.filter(_make_record("core", logging.INFO, "t", is_thought_or_tool=True)) is False
    assert clf.filter(_make_record("tool.Terminal", logging.INFO, "ran")) is False
    assert clf.filter(_make_record("tool.Terminal", logging.WARNING, "slow")) is True
    assert clf.filter(_make_record("subagent.1", logging.INFO, "[Subagent 1] Thought: hi")) is False
    assert clf.filter(_make_record("subagent.1", logging.INFO, "[Subagent 1] Function Calls: x")) is False
    assert clf.filter(_make_record("core", logging.INFO, "Startup complete")) is True

    # 4. hex_to_ansi, ColorFormatter & FileFormatter
    assert logger_config.hex_to_ansi("#FF00AA") == "\x1b[38;2;255;0;170m"
    assert logger_config.hex_to_ansi("bad") == "\x1b[38;2;136;136;136m"

    cf = logger_config.ColorFormatter()
    ff = logger_config.FileFormatter()
    tok2 = logger_config.agent_id_var.set(agent_id)
    try:
        assert "LogAgent" in cf.format(_make_record("core.TTS", logging.INFO, "speaking"))
        assert "WARNING" in cf.format(_make_record("geminiworker.Main", logging.WARNING, "retry"))
        assert "ERROR" in cf.format(_make_record("tool.Email", logging.ERROR, "failed"))
        assert "LogAgent" in ff.format(_make_record("core", logging.INFO, "disk info"))
        assert "ERROR" in ff.format(_make_record("core", logging.ERROR, "disk err"))
    finally:
        logger_config.agent_id_var.reset(tok2)

    # 5. AgentDispatchingHandler writes per-agent and global log files cleanly
    dh = logger_config.AgentDispatchingHandler(retention_days=3)
    try:
        dh.emit(_make_record("core", logging.INFO, "global entry"))
        tok3 = logger_config.agent_id_var.set(agent_id)
        try:
            dh.emit(_make_record("core", logging.INFO, "agent entry"))
        finally:
            logger_config.agent_id_var.reset(tok3)
        assert (Path(isolated_agent_env["app_data"]) / "logs" / "open_amity.log").exists()
        assert (Path(isolated_agent_env["agent_dir"]) / "logs" / "open_amity.log").exists()
    finally:
        dh.global_handler.close()
        for h in dh.handlers.values():
            h.close()

    # 6. setup_logging configures handlers and restores cleanly afterwards
    root = logging.getLogger()
    orig_handlers = list(root.handlers)
    orig_level = root.level
    orig_excepthook = sys.excepthook
    orig_th_excepthook = threading.excepthook
    try:
        logger_config.setup_logging(retention_days=5, debug_logging=True)
        assert len(root.handlers) >= 3
        assert logging.getLogger("rustls").level == logging.WARNING
        # Close rotating handlers created during test
        for h in list(root.handlers):
            if isinstance(h, logger_config.AgentDispatchingHandler):
                h.global_handler.close()
                for sub_h in h.handlers.values():
                    sub_h.close()
    finally:
        root.handlers.clear()
        for h in orig_handlers:
            root.addHandler(h)
        root.setLevel(orig_level)
        sys.excepthook = orig_excepthook
        threading.excepthook = orig_th_excepthook
        logging.captureWarnings(False)
