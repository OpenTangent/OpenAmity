"""High-value behavioural tests for `browser_manager.py`, `local_stt.py`, `palace_fts.py`,
`file_ops.py`, `session_cache.py`, `email_monitor.py`, `whatsapp_daemon.py`, and `audio_output.py`.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

from core.audio_output import TTSWorker
from core.browser_manager import BrowserManager
from core.email_archive import EmailArchive
from core.email_monitor import EmailMonitor
from core.file_ops import edit_text_file, read_text_file
from core.local_stt import LocalSTT, get_active_stt_worker
from core.palace_fts import PalaceFTSIndex
from core.session_cache import normalize_session_messages_with_stats
from core.settings_manager import SettingsManager
from core.whatsapp_daemon import WhatsAppDaemon


# =============================================================================
# 1. browser_manager.py: _ensure_browser_async, tabs, screenshot, scroll, wait, cache
# =============================================================================


def test_browser_manager_lifecycle_tabs_screenshot_and_cache(isolated_agent_env, tmp_path, monkeypatch):
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.browser.humanize", True)
    sm.set("core.browser.headless", True)
    sm.set("core.low-token-mode", False)

    notices = []
    orch = SimpleNamespace(
        agent_id=agent_id,
        agent_name=agent_id,
        settings_manager=sm,
        append_to_conversation=lambda sender, msg: notices.append((sender, msg)),
    )
    bm = BrowserManager(orchestrator=orch)

    async def _instant_sleep(_delay=0, result=None):
        return result

    monkeypatch.setattr("core.browser_manager.asyncio.sleep", _instant_sleep)
    monkeypatch.setattr("core.browser_manager.ensure_writable_fpgen_data_dir", lambda *a, **kw: None)

    class _FakePage:
        def __init__(self, url="https://example.org", title="Example"):
            self.url = url
            self._title = title
            self._closed = False
            self.unresponsive = False
            self.cleared_storage = False
            self.viewport = None
            self.listeners = {}

        def is_closed(self):
            return self._closed

        def on(self, event, fn):
            self.listeners[event] = fn

        async def title(self):
            return self._title

        async def content(self):
            return "<html><body>Hello</body></html>"

        async def bring_to_front(self):
            return None

        async def set_viewport_size(self, vp):
            self.viewport = vp

        async def wait_for_selector(self, sel, timeout=10000):
            if sel == "#missing":
                raise TimeoutError("selector timeout")

        async def wait_for_load_state(self, state, timeout=10000):
            return None

        async def evaluate(self, script):
            if self.unresponsive:
                raise RuntimeError("page hung")
            s = str(script)
            if "1 + 1" in s:
                return 2
            if "localStorage.clear" in s:
                self.cleared_storage = True
                return None
            if "data-oa-id" in s or "DOM_SCANNER" in s:
                return [{"id": 1, "role": "button", "name": "Go"}]
            if "markdown" in s.lower() or "innerText" in s or "body" in s:
                return "# Markdown Content"
            return None

        async def screenshot(self, path, full_page=False):
            img = Image.new("RGB", (2400, 1600), color=(40, 80, 120))
            img.save(path, "PNG")

    class _FakeContext:
        def __init__(self):
            self.pages = [_FakePage("https://example.org/tab0", "Tab 0")]
            self.cleared_domains = []
            self.cleared_all = False
            self.listeners = {}

        def on(self, event, fn):
            self.listeners[event] = fn

        async def new_page(self):
            p = _FakePage("https://example.org/new", "New Tab")
            self.pages.append(p)
            return p

        async def cookies(self):
            return [{"domain": "example.org", "name": "sid"}]

        async def clear_cookies(self, domain=None):
            if domain:
                self.cleared_domains.append(domain)
            else:
                self.cleared_all = True

    created_contexts = []

    class _FakeAsyncCamoucat:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.exited = False

        async def __aenter__(self):
            ctx = _FakeContext()
            created_contexts.append(ctx)
            return ctx

        async def __aexit__(self, exc_type, exc, tb):
            self.exited = True

    # Fake camoucat & camoucat.pkgman modules for first-time download + font pruning
    fake_camoucat_dir = tmp_path / "camoucat_bin"
    (fake_camoucat_dir / "fonts" / "macos").mkdir(parents=True)
    (fake_camoucat_dir / "fonts" / "windows").mkdir(parents=True)
    for grp in ("L", "LM", "LMW", "LW", "M", "MW", "W"):
        (fake_camoucat_dir / "fonts" / grp).mkdir(parents=True)
    (fake_camoucat_dir / "fonts" / "groups.json").write_text(
        json.dumps({"groups": ["L", "LM", "LMW", "LW", "M", "MW", "W"], "readBy": {"lin": ["L", "LM", "LMW", "LW"]}}),
        encoding="utf-8",
    )
    fake_pkgman = types.ModuleType("camoucat.pkgman")
    fake_pkgman.camoucat_path = lambda download_if_missing=False: str(fake_camoucat_dir)
    fake_camoucat_mod = types.ModuleType("camoucat")
    fake_camoucat_mod.AsyncCamoucat = _FakeAsyncCamoucat
    monkeypatch.setitem(sys.modules, "camoucat", fake_camoucat_mod)
    monkeypatch.setitem(sys.modules, "camoucat.pkgman", fake_pkgman)
    monkeypatch.setattr(bm, "_resolve_executable_path", lambda: None)
    monkeypatch.setattr(bm, "_is_camoucat_available", lambda: False)

    async def _run():
        # 1. Cold boot triggers first-time download notice, prunes macos/windows fonts, sets viewport
        await bm._ensure_browser_async()
        assert bm._did_first_time_download is True
        assert bm._camoucat.kwargs.get("telemetry") is False
        assert not (fake_camoucat_dir / "fonts" / "macos").exists()
        assert not (fake_camoucat_dir / "fonts" / "windows").exists()
        for pruned in ("M", "MW", "W"):
            assert not (fake_camoucat_dir / "fonts" / pruned).exists()
        for kept in ("L", "LM", "LMW", "LW"):
            assert (fake_camoucat_dir / "fonts" / kept).exists()
        assert any("Stealth browser engine ready" in m for _, m in notices)

        # Now mark engine available for subsequent heal checks
        monkeypatch.setattr(bm, "_is_camoucat_available", lambda: True)

        # 2. Popup auto-focus + list_tabs + switch_tab (valid & out-of-range)
        tab1 = _FakePage("https://example.org/tab1", "Tab 1")
        bm._context.pages.append(tab1)
        bm._on_new_page_async(tab1)
        assert bm._active_page is tab1

        tabs_txt = await bm._list_tabs_async()
        assert "Open Tabs (2)" in tabs_txt and "(active)" in tabs_txt
        sw_ok = await bm._switch_tab_async(0)
        assert "Switched to tab [0]" in sw_ok
        sw_bad = await bm._switch_tab_async(99)
        assert "error" in sw_bad

        # 3. Scroll (humanized), extract_content (html & markdown), wait_for (selector, networkidle, error)
        assert isinstance(await bm._scroll_async("down", 400), str)
        assert "<html>" in await bm._extract_content_async("html")
        assert isinstance(await bm._extract_content_async("markdown"), str)
        assert isinstance(await bm._wait_for_async("#ready", timeout=1), str)
        assert isinstance(await bm._wait_for_async(None, timeout=1), str)
        assert "error" in await bm._wait_for_async("#missing", timeout=1)

        # 4. Screenshot: normal mode (downscaled + media) and low-token mode (text only)
        shot_ok = await bm._screenshot_async(high_res=False, show_overlay_cues=True)
        assert isinstance(shot_ok, dict) and shot_ok["media"]
        with Image.open(shot_ok["media"][0]) as im:
            assert max(im.size) <= bm.screenshot_max_dim

        sm.set("core.low-token-mode", True)
        shot_ltm = await bm._screenshot_async(high_res=False, show_overlay_cues=False)
        assert isinstance(shot_ltm, str) and "Low Token Mode" in shot_ltm
        sm.set("core.low-token-mode", False)

        # 5. Clear cache (domain-scoped + global)
        assert "example.org" in await bm._clear_cache_async("example.org")
        assert bm._active_page.cleared_storage is True
        assert "All browser cookies" in await bm._clear_cache_async(None)
        assert bm._context.cleared_all is True

        # 6. Auto-heal unresponsive page by closing & rebuilding context
        bm._active_page.unresponsive = True
        await bm._ensure_browser_async()
        assert len(created_contexts) == 2
        await bm._close_browser_async()
        assert bm._context is None

    asyncio.run(_run())


# =============================================================================
# 2. local_stt.py: fidelity record, model init, ffmpeg decode, transcribe edge cases
# =============================================================================


def test_local_stt_transcribe_decode_and_model_loading(isolated_agent_env, tmp_path, monkeypatch):
    import core.local_stt as stt_mod

    rec = LocalSTT.build_fidelity_record("/tmp/voice.ogg", channel="WHATSAPP")
    assert rec.filename == "voice.ogg" and rec.prosody_preserved is False

    stt = LocalSTT()
    orig_model = stt.model
    stt.model = None
    try:
        # Missing & truncated files fail gracefully
        assert "File not found" in stt.transcribe(str(tmp_path / "missing.wav"))
        tiny = tmp_path / "tiny.wav"
        tiny.write_bytes(b"0" * 10)
        assert "too small" in stt.transcribe(str(tiny))

        # Mock WhisperModel & ffmpeg decode
        status_msgs = []
        audio_file = tmp_path / "sample.wav"
        audio_file.write_bytes(b"RIFF" + b"\x00" * 128)

        class _FakeWhisperModel:
            def __init__(self, name, device="cpu", compute_type="int8"):
                self.name = name

            def transcribe(self, audio_in, initial_prompt=""):
                if isinstance(audio_in, str):
                    return [], None
                return [SimpleNamespace(text="Hello"), SimpleNamespace(text="world")], None

        monkeypatch.setattr(stt_mod, "WhisperModel", _FakeWhisperModel)
        monkeypatch.setenv("HOME", str(tmp_path / "no_hf_cache"))
        monkeypatch.setattr(
            stt_mod.subprocess,
            "run",
            lambda *a, **kw: SimpleNamespace(stdout=(b"\x01\x00" * 160)),
        )

        text = stt.transcribe(str(audio_file), status_callback=status_msgs.append)
        assert text == "Hello world"
        assert status_msgs and "Downloading local speech recognition model" in status_msgs[0]

        # FFmpeg failure falls back to passing file path directly -> empty segments -> "[Transcription empty]"
        monkeypatch.setattr(stt_mod.subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no ffmpeg")))
        assert stt.transcribe(str(audio_file)) == "[Transcription empty]"
        assert stt.is_available() is True

        # get_active_stt_worker resolves Pillar 3 faster_whisper_stt
        worker = get_active_stt_worker(agent_id=isolated_agent_env["agent_id"])
        assert worker is not None
    finally:
        stt.model = orig_model


# =============================================================================
# 3. palace_fts.py: corrupt DB quarantine, sidecars, rebuild, search filters
# =============================================================================


def test_palace_fts_quarantine_sidecars_and_search_edges(tmp_path):
    palace_dir = tmp_path / "palace_fts_test"
    palace_dir.mkdir()
    db_path = palace_dir / "palace_fts.db"
    db_path.write_bytes(b"NOT A SQLITE DATABASE" * 10)
    (palace_dir / "palace_fts.db-wal").write_bytes(b"wal-bytes")
    (palace_dir / "palace_fts.db-shm").write_bytes(b"shm-bytes")

    idx = PalaceFTSIndex(str(palace_dir))
    assert idx.available is True
    assert idx.consume_needs_backfill() is True
    assert idx.consume_needs_backfill() is False
    assert list(palace_dir.glob("palace_fts.db.corrupt.*"))

    assert idx.upsert_drawer("d1", "Orbital telescope calibration in Cape Town", wing="sanctuary", room="notes") is True
    assert idx.upsert_drawer("d2", "Culinary sourdough bread recipe", wing="general", room="kitchen") is True
    assert idx.count() == 2

    # Wing/room filter + punctuation/operator query safety
    hits = idx.search("telescope AND (calibration!)", wing="sanctuary", room="notes", limit=5)
    assert len(hits) == 1 and hits[0]["drawer_id"] == "d1"
    assert idx.search("!!!", limit=5) == []

    # Delete & rebuild_from_records
    assert idx.delete_drawer("d2") is True
    assert idx.count() == 1
    rebuilt = idx.rebuild_from_records([{"drawer_id": "d3", "content": "Quantum optics bench", "wing": "lab", "room": "bench"}])
    assert rebuilt == 1 and idx.count() == 1


# =============================================================================
# 4. file_ops.py: edit_text_file & read_text_file full edge matrix
# =============================================================================


def test_file_ops_edit_and_read_edge_matrix(tmp_path):
    # Validation guards
    assert "Missing file_path" in edit_text_file(file_path=None, content="x")
    assert "cannot be empty" in edit_text_file(file_path="   ", content="x")
    assert "Invalid file_path" in edit_text_file(file_path="bad\x00path", content="x")
    assert "not both" in edit_text_file(file_path=str(tmp_path / "a.txt"), old_text="a", new_text="b", content="c")
    assert "Must provide either" in edit_text_file(file_path=str(tmp_path / "a.txt"))
    assert "must be a string" in edit_text_file(file_path=str(tmp_path / "a.txt"), content=123)
    assert "'old_text' must be a string" in edit_text_file(file_path=str(tmp_path / "a.txt"), old_text=123, new_text="b")
    assert "'new_text' is required" in edit_text_file(file_path=str(tmp_path / "a.txt"), old_text="a", new_text=None)
    assert "cannot be empty" in edit_text_file(file_path=str(tmp_path / "a.txt"), old_text="", new_text="b")
    assert "is a directory" in edit_text_file(file_path=str(tmp_path), content="x")

    # Create -> overwrite -> binary rejection -> non-UTF8 rejection -> missing file patch
    target = tmp_path / "notes.txt"
    assert "Successfully created" in edit_text_file(file_path=str(target), content="alpha\nbeta\nalpha\n")
    assert "Successfully overwrote" in edit_text_file(file_path=str(target), content="alpha\nbeta\nalpha\n")
    assert "File not found" in edit_text_file(file_path=str(tmp_path / "missing.txt"), old_text="a", new_text="b")

    bin_file = tmp_path / "blob.bin"
    bin_file.write_bytes(b"\x00\x01\x02\x03binary")
    assert "binary file" in edit_text_file(file_path=str(bin_file), old_text="a", new_text="b")

    bad_utf8 = tmp_path / "latin.txt"
    bad_utf8.write_bytes(b"\xff\xfeinvalid utf8 text")
    assert "not valid UTF-8" in edit_text_file(file_path=str(bad_utf8), old_text="text", new_text="ok")

    # Targeted patch: not found, multi-match ambiguity, no-op identical, replace_all=True
    assert "was not found" in edit_text_file(file_path=str(target), old_text="gamma", new_text="delta")
    ambig = edit_text_file(file_path=str(target), old_text="alpha", new_text="ALPHA")
    assert "matched 2 times" in ambig and "lines [1, 3]" in ambig
    assert "No changes made" in edit_text_file(file_path=str(target), old_text="beta", new_text="beta")
    assert "replaced 2 occurrences" in edit_text_file(file_path=str(target), old_text="alpha", new_text="ALPHA", replace_all=True)
    assert target.read_text(encoding="utf-8") == "ALPHA\nbeta\nALPHA\n"

    # read_text_file windowing & error paths
    assert "ALPHA" in read_text_file(file_path=str(target), start_line=1, end_line=2)
    assert "Error" in read_text_file(file_path=str(tmp_path / "nope.txt"))
    assert "binary" in read_text_file(file_path=str(bin_file)).lower()


# =============================================================================
# 5. session_cache.py: normalize_session_messages_with_stats full provider formats
# =============================================================================


def test_session_cache_normalize_messages_across_all_provider_formats():
    assert normalize_session_messages_with_stats([]) == ([], {"media_replaced_count": 0, "clamped_turns": 0})

    obj_text = SimpleNamespace(type="text", text="Anthropic block text")
    obj_think = SimpleNamespace(type="thinking", thinking="Deep reflection")
    obj_tool = SimpleNamespace(type="tool_use", name="Search", input={"q": "stars"})
    obj_img = SimpleNamespace(type="image")
    oa_tc_obj = SimpleNamespace(function=SimpleNamespace(name="Calc", arguments='{"x": 2}'))

    messages = [
        "non-dict-ignored",
        {
            "role": "user",
            "content": [
                "Raw string chunk",
                {"type": "text", "text": "Typed text"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "input_audio", "input_audio": {}},
                {"text": "Fallback text dict"},
            ],
        },
        {
            "role": "model",
            "content": [
                obj_text,
                obj_think,
                obj_tool,
                obj_img,
                {"type": "tool_use", "name": "Ping", "input": {"host": "127.0.0.1"}},
            ],
            "tool_calls": [
                {"function": {"name": "Read", "arguments": '{"path": "a.txt"}'}},
                oa_tc_obj,
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "content": {"status": "ok"}}],
        },
        # Unpaired fake tool invocation in assistant turn must be sanitized
        {
            "role": "assistant",
            "content": "Let me check.\n[Tool invocation: FakeTool({})]\n🔧Called FakeTool",
        },
    ]

    turns, stats = normalize_session_messages_with_stats(
        messages,
        in_flight_prompt="Follow-up question",
        close_trailing_user=True,
    )
    assert stats["media_replaced_count"] == 3
    assert turns[-2] == {"role": "user", "content": "Follow-up question"}
    assert turns[-1]["role"] == "assistant" and "interrupted" in turns[-1]["content"]
    # Verify unpaired fake tool invocation was cleaned
    assert all("FakeTool" not in t["content"] for t in turns)
    # Verify strict role alternation
    for i in range(1, len(turns)):
        assert turns[i]["role"] != turns[i - 1]["role"]


# =============================================================================
# 6. email_monitor.py: full unseen fetch, flags filter, archive dedup & callback dispatch
# =============================================================================


def test_email_monitor_poll_once_fetches_filters_dedups_and_dispatches(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    archive = EmailArchive(agent_id=agent_id)
    # Pre-archive msg-already-local so archive dedup path is exercised
    archive.save_email(
        folder="INBOX",
        raw_bytes=(
            b"From: dup@example.com\r\n"
            b"To: me@example.com\r\n"
            b"Subject: Old\r\n"
            b"Message-ID: <dup-local@example.com>\r\n\r\nbody"
        ),
        server_uid="11",
    )

    closed_before_cb = {"closed": False, "events": []}

    class _RichImap:
        def select(self, folder, readonly=True):
            return "OK", [b"1"]

        def response(self, code):
            if code.upper() == "UIDVALIDITY":
                return (code, [b"42"])
            if code.upper() == "UIDNEXT":
                return (code, [b"20"])
            return (code, [None])

        def uid(self, cmd, *args):
            if cmd == "search":
                return "OK", [b"11 12 13 14 15"]
            if cmd == "fetch":
                uid_s = args[0].decode() if isinstance(args[0], bytes) else str(args[0])
                if uid_s == "11":
                    # Already in local archive -> deduped
                    hdr = b"From: Dup User <dup@example.com>\r\nMessage-ID: <dup-local@example.com>\r\n"
                    return "OK", [(b"11 (FLAGS () BODY[HEADER] {70}", hdr)]
                if uid_s == "12":
                    # Already \Seen -> skipped
                    hdr = b"From: Seen <seen@example.com>\r\nMessage-ID: <seen@example.com>\r\n"
                    return "OK", [(b"12 (FLAGS (\\Seen) BODY[HEADER] {60}", hdr)]
                if uid_s == "13":
                    # Valid fresh unseen message -> dispatched!
                    hdr = b"From: Alice Smith <alice@example.com>\r\nMessage-ID: <fresh-13@example.com>\r\n"
                    return "OK", [(b"13 (FLAGS () BODY[HEADER] {75}", hdr)]
                if uid_s == "14":
                    # Duplicate Message-ID of UID 13 -> skipped
                    hdr = b"From: Alice Smith <alice@example.com>\r\nMessage-ID: <fresh-13@example.com>\r\n"
                    return "OK", [(b"14 (FLAGS () BODY[HEADER] {75}", hdr)]
                if uid_s == "15":
                    # Empty From header -> skipped
                    hdr = b"From: \r\nMessage-ID: <bad-15@example.com>\r\n"
                    return "OK", [(b"15 (FLAGS () BODY[HEADER] {40}", hdr)]
            return "NO", []

    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.tools.email", True)
    sm.set("core.auto-pulse.email.pulse-all-emails", True)
    fake_tool = SimpleNamespace(
        archive=archive,
        _get_settings=lambda: {
            "imap_host": "imap.example.com",
            "imap_port": 993,
            "email_address": "me@example.com",
            "auth_type": "password",
            "password": "pw",
            "archive_local": True,
        },
        _get_imap_connection=lambda: (True, _RichImap()),
        _safe_close_imap=lambda imap: closed_before_cb.__setitem__("closed", True),
    )

    def _on_email(**evt):
        assert closed_before_cb["closed"] is True
        closed_before_cb["events"].append(evt)

    mon = EmailMonitor(
        email_tool=fake_tool,
        orchestrator=SimpleNamespace(settings_manager=sm, is_paused=False),
        email_received_callback=_on_email,
    )
    mon._initialized = True
    mon._uidvalidity = 42
    mon._last_seen_uid = 10
    mon._account_key = ("imap.example.com", 993, "me@example.com", "INBOX")

    found = mon.poll_once()
    assert len(found) == 1
    assert found[0]["sender_email"] == "alice@example.com"
    assert found[0]["uid"] == "13"
    assert mon._last_seen_uid == 15
    assert len(closed_before_cb["events"]) == 1


# =============================================================================
# 7. whatsapp_daemon.py: _resolve_port & update_engine_asset + audio_output.py opus paths
# =============================================================================


def test_whatsapp_resolve_port_engine_update_and_audio_opus_paths(isolated_agent_env, tmp_path, monkeypatch):
    agent_id = isolated_agent_env["agent_id"]
    bridge_dir = Path(isolated_agent_env["agent_dir"]) / "whatsapp_bridge"
    bridge_dir.mkdir(parents=True, exist_ok=True)

    d = WhatsAppDaemon.__new__(WhatsAppDaemon)
    d.agent_id = agent_id
    d.bridge_dir = str(bridge_dir)
    d.data_dir = str(bridge_dir)
    d.port_file = str(bridge_dir / "daemon.port")
    d.lock_file = str(bridge_dir / "daemon.pid")

    # _resolve_port: saved unused port reused; port held by own node PID reused; port held by foreign skips to next free
    Path(d.port_file).write_text("3015", encoding="utf-8")
    monkeypatch.setattr(d, "_get_allocated_ports_for_other_agents", lambda: {3000})
    monkeypatch.setattr(WhatsAppDaemon, "_is_port_in_use", staticmethod(lambda p: False))
    assert d._resolve_port() == 3015

    # Held by own node process
    Path(d.lock_file).write_text("55555", encoding="utf-8")
    monkeypatch.setattr(WhatsAppDaemon, "_is_port_in_use", staticmethod(lambda p: p == 3015))
    monkeypatch.setattr("core.whatsapp_daemon.psutil.pid_exists", lambda pid: pid == 55555)
    monkeypatch.setattr("core.whatsapp_daemon.psutil.Process", lambda pid: SimpleNamespace(name=lambda: "node"))
    assert d._resolve_port() == 3015

    # Held by foreign process -> picks next free port (3001 since 3000 is allocated to other agent) and writes daemon.port
    monkeypatch.setattr("core.whatsapp_daemon.psutil.Process", lambda pid: SimpleNamespace(name=lambda: "postgres"))
    resolved = d._resolve_port()
    assert resolved == 3001
    assert Path(d.port_file).read_text(encoding="utf-8").strip() == "3001"

    # update_engine_asset: disabled vs rate-limited
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.whatsapp-auto-update-engine", False)
    sm.save()
    assert d.update_engine_asset(force=False) is False

    sm.set("core.whatsapp-auto-update-engine", True)
    sm.save()
    (bridge_dir / ".last_engine_update").write_text(str(time.time()), encoding="utf-8")
    assert d.update_engine_asset(force=False) is False

    # audio_output.py: _play_cached_opus_file (missing -> False, valid -> True with mocked ffplay)
    opus_path = tmp_path / "cached.opus"
    opus_path.write_bytes(b"OggS-cached-audio")

    import io

    class _FakePlayProc:
        def __init__(self, cmd, **kw):
            missing_in = ("-i" in cmd and cmd[cmd.index("-i") + 1] != "-" and not os.path.isfile(cmd[cmd.index("-i") + 1]))
            self.returncode = 1 if missing_in else 0
            self.stdout = io.BytesIO(b"" if missing_in else (b"\x01\x02" * 160))
            self.stdin = io.BytesIO()

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            return None

    monkeypatch.setattr("core.audio_output.subprocess.Popen", _FakePlayProc)
    w = TTSWorker("Play cached", agent_id=agent_id, use_cached_file=str(opus_path))
    w._wait_for_ffplay = lambda *a, **kw: None
    started = []
    w.started_playback.connect(lambda: started.append(True))
    assert w._play_cached_opus_file(str(opus_path)) is True
    assert started == [True]
    assert w._play_cached_opus_file(str(tmp_path / "does_not_exist.opus")) is False


# =============================================================================
# 8. oap_archive.py: verify_oap_archive comprehensive security & integrity matrix
# =============================================================================


def test_oap_archive_verify_security_and_integrity_matrix(tmp_path):
    import hashlib
    import zipfile
    from core.oap_archive import verify_oap_archive

    def _make_zip(name: str, files: dict[str, bytes]) -> str:
        p = tmp_path / name
        with zipfile.ZipFile(p, "w") as zf:
            for k, v in files.items():
                zf.writestr(k, v)
        return str(p)

    valid_manifest = {
        "manifest_version": 1,
        "engram_id": "demo_pkg",
        "version": "1.0.0",
        "min_core_version": "0.4.0",
        "trust_tier": "agent_private",
        "system_protected": False,
        "author_uid": "a1",
        "ed25519_signature": "",
        "display_name": "Demo",
        "description": "Demo pkg",
        "required_capabilities": [],
        "vendored_wheels": [],
        "settings_schema": {},
        "pillars": {
            "cognitive_workers": [],
            "tools": ["engram.tool:Demo"],
            "voice_workers": [],
            "media_workers": [],
            "gui": [],
            "agents": [],
            "cognitive_organs": [],
        },
    }
    m_bytes = json.dumps(valid_manifest).encode("utf-8")
    t_bytes = b"x = 1\n"

    def _checksums(entries: dict[str, bytes]) -> bytes:
        lines = [f"{hashlib.sha256(v).hexdigest()}  {k}" for k, v in sorted(entries.items())]
        return ("\n".join(lines) + "\n").encode("utf-8")

    # 1. Bad ZIP file
    bad_zip = tmp_path / "corrupt.oap"
    bad_zip.write_bytes(b"not a zip")
    assert "not a valid ZIP" in verify_oap_archive(str(bad_zip)).error

    # 2. Empty archive
    assert "empty" in verify_oap_archive(_make_zip("empty.oap", {})).error.lower()

    # 3. Native binary forbidden
    assert "Native binary" in verify_oap_archive(_make_zip("bin.oap", {"engram/libevil.so": b"ELF"})).error

    # 4. Missing manifest.json & missing CHECKSUMS.sha256
    assert "manifest.json" in verify_oap_archive(_make_zip("no_man.oap", {"engram/tool.py": t_bytes})).error
    assert "CHECKSUMS.sha256" in verify_oap_archive(_make_zip("no_sum.oap", {"manifest.json": m_bytes})).error

    # 5. Invalid JSON manifest & missing engram/ dir
    assert "Invalid manifest.json" in verify_oap_archive(
        _make_zip("bad_json.oap", {"manifest.json": b"{bad", "CHECKSUMS.sha256": b""})
    ).error
    assert "missing required 'engram/'" in verify_oap_archive(
        _make_zip("no_engram.oap", {"manifest.json": m_bytes, "CHECKSUMS.sha256": _checksums({"manifest.json": m_bytes})})
    ).error

    # 6. Incompatible min_core_version
    future_man = dict(valid_manifest, min_core_version="99.0.0")
    fm_bytes = json.dumps(future_man).encode("utf-8")
    assert "requires core version" in verify_oap_archive(
        _make_zip("future.oap", {"manifest.json": fm_bytes, "engram/tool.py": t_bytes, "CHECKSUMS.sha256": _checksums({"manifest.json": fm_bytes, "engram/tool.py": t_bytes})}),
        check_core_version=True,
    ).error

    # 7. Inventory mismatch (unlisted extra file) & tampered SHA-256
    base_files = {"manifest.json": m_bytes, "engram/tool.py": t_bytes}
    assert "inventory mismatch" in verify_oap_archive(
        _make_zip("extra.oap", {**base_files, "engram/sneaky.py": b"pass", "CHECKSUMS.sha256": _checksums(base_files)})
    ).error
    tampered_files = {"manifest.json": m_bytes, "engram/tool.py": b"x = 999\n", "CHECKSUMS.sha256": _checksums(base_files)}
    assert "SHA-256 checksum mismatch" in verify_oap_archive(_make_zip("tampered.oap", tampered_files)).error

    # 8. require_rationale=True fails when RATIONALE.md missing, passes when non-empty
    no_rat = _make_zip("no_rat.oap", {**base_files, "CHECKSUMS.sha256": _checksums(base_files)})
    assert "RATIONALE.md" in verify_oap_archive(no_rat, require_rationale=True).error

    with_rat_files = {**base_files, "RATIONALE.md": b"# Rationale\nSafe tool.\n"}
    ok_rat = _make_zip("ok_rat.oap", {**with_rat_files, "CHECKSUMS.sha256": _checksums(with_rat_files)})
    res_ok = verify_oap_archive(ok_rat, require_rationale=True)
    assert res_ok.valid is True and res_ok.has_rationale is True


# =============================================================================
# 9. orchestrator.py: collect_interoception_state, on_tool_execution_finished, _finalize_sleep_cycle
# =============================================================================


def test_orchestrator_interoception_tool_finish_circuits_and_sleep_finalizer(isolated_agent_env):
    import threading
    from core.orchestrator import AmityOrchestrator
    from core.sleep_coordinator import SleepContext
    from core.telemetry_store import TelemetryStore

    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.somatic.token-usage-limit", 100000)
    sm.set("core.low-token-mode", False)
    sm.set("core.interoception.enabled", True)
    sm.save()

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.telemetry_store = TelemetryStore(agent_id=agent_id)
    orch.organ_host = None
    orch.budget_lock = threading.Lock()
    orch.session_fatigue_tokens = 25000
    orch.current_loop_count = 0
    orch.current_task_weight = 0
    orch._burn_velocity_ewma = 500.0
    orch._last_relational_turn_utc = "2026-12-08T08:00:00+00:00"
    orch._solitary_pulse_streak = 1
    orch.duplicate_command_count = 0
    orch.last_executed_command = None
    orch._last_notified_fatigue_threshold = 0
    orch._is_sleep_cycle = False
    orch._hard_fatigue_limit_hit = False
    orch._pausing_in_progress = False
    orch._shutdown_flag = False
    orch._instrument_errors = {}
    orch.cerebrum = SimpleNamespace(tools={}, get_all_tool_declarations=lambda: [{"name": "Ping"}])
    orch.mempalace_manager = SimpleNamespace(
        palace_path=str(Path(isolated_agent_env["agent_dir"]) / "mempalace"),
        _load_mirrors=lambda: {},
        _load_short_term_memories=lambda: [],
        get_last_decay_delta=lambda: None,
        count_open_contradictions=lambda: 0,
        compact_short_term_for_sleep=lambda max_active=5: None,
        flush_turn_coactivation=lambda is_sleep_cycle=False: flushed.append(is_sleep_cycle),
        morpho_layer=None,
    )
    Path(orch.mempalace_manager.palace_path).mkdir(parents=True, exist_ok=True)

    flushed = []
    conv_log = []
    speech_log = []
    sent_responses = []
    sleep_triggers = []
    finished_count = []
    session_starts = []

    orch.append_to_conversation = lambda s, m: conv_log.append((s, m))
    orch.handle_gemini_speech = lambda m: speech_log.append(m)
    orch.finish_thinking = lambda: finished_count.append(True)
    orch.trigger_sleep_cycle = lambda **kw: sleep_triggers.append(kw)
    orch.save_session_state = lambda: None
    orch.clear_session_state = lambda: None
    orch.build_system_prompt = lambda: setattr(orch, "system_prompt", "REBUILT_PROMPT")
    orch._write_somatic_state = lambda **kw: None
    orch.gemini_worker = SimpleNamespace(
        send_function_responses=lambda r: sent_responses.append(r),
        stop_session=lambda: None,
        start_session=lambda p, tools=None, clear_history=False: session_starts.append((p, len(tools), clear_history)),
    )

    # 1. collect_interoception_state: full 6-dimension snapshot & disabled path
    snap = orch.collect_interoception_state("user")
    assert snap["enabled"] is True
    assert set(snap["dimensions"].keys()) == {
        "token_fatigue",
        "epistemic_tension",
        "decay_delta",
        "stagnation_pressure",
        "instrument_health",
        "household_budget",
    }
    sm.set("core.interoception.enabled", False)
    assert orch.collect_interoception_state("user") == {"enabled": False}
    sm.set("core.interoception.enabled", True)

    # 2. on_tool_execution_finished: 90% budget alert + pending user interjection with audio + flush
    orch.session_fatigue_tokens = 92000
    with orch._get_interjection_lock():
        orch._get_pending_interjections().append(("Wait, also check solar logs!", "/tmp/interject.wav"))
    orch.on_tool_execution_finished([("Terminal_run", {"result": "done"})], ["Terminal_run"])
    assert len(sent_responses) == 1
    payload_res = sent_responses[0][0][1]
    assert "92% token capacity reached" in payload_res["result"]
    assert "check solar logs" in payload_res["result"]
    assert "/tmp/interject.wav" in payload_res["media"]
    assert flushed == [False]

    # 3. on_tool_execution_finished: explicit System_sleep breaks active loop cleanly
    orch.on_tool_execution_finished(
        [("System_sleep", {"result": "Sleep cycle initiated."})],
        ["System_sleep"],
    )
    assert any("explicitly initiated" in m for _, m in conv_log)

    # 4. on_tool_execution_finished: duplicate action circuit breaker breaks loop at 3 repeats
    orch.last_executed_command = "Memo_list"
    orch.duplicate_command_count = 2
    orch.on_tool_execution_finished([("Memo_list", {"result": "ok"})], ["Memo_list"])
    assert speech_log and "stuck in a loop" in speech_log[-1]

    # 5. on_tool_execution_finished: 100% hard fatigue limit triggers emergency sleep
    orch.session_fatigue_tokens = 105000
    orch.last_executed_command = None
    orch.on_tool_execution_finished([("Other_cmd", {"result": "ok"})], ["Other_cmd"])
    assert orch._hard_fatigue_limit_hit is True
    assert sleep_triggers and sleep_triggers[-1]["trigger_source"] == "hard_limit"

    # 6. _finalize_sleep_cycle: emergency hard-limit variant + standard variant reset fatigue & start clean session
    ctx1 = SleepContext(agent_id=agent_id, trigger_source="hard_limit", fatigue_ratio=1.0, stm_compacted=False)
    orch._finalize_sleep_cycle(ctx1)
    assert orch.session_fatigue_tokens == 0
    assert orch._hard_fatigue_limit_hit is False
    assert "emergency consolidation" in orch.last_action_result
    assert session_starts and session_starts[-1] == ("REBUILT_PROMPT", 1, True)

    ctx2 = SleepContext(agent_id=agent_id, trigger_source="scheduled", fatigue_ratio=0.72, stm_compacted=True)
    orch._finalize_sleep_cycle(ctx2)
    assert "awoken to a new waking cycle" in orch.last_action_result
