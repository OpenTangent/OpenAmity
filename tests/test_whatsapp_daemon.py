import os
import shutil
import tempfile
import socket
import pytest
from unittest.mock import patch, MagicMock

from core.whatsapp_daemon import CHROME_EXPECTED_SHA256, WhatsAppDaemon

pytestmark = [pytest.mark.tools, pytest.mark.allow_whatsapp_daemon]


@pytest.fixture
def temp_agent_environment(monkeypatch):
    """Fixture that creates a temporary app data directory for isolated testing."""
    temp_dir = tempfile.mkdtemp(prefix="openamity_wa_test_")
    monkeypatch.setattr("config.paths.get_app_data_dir", lambda: temp_dir)
    monkeypatch.setattr("config.paths.get_base_dir_for",
                        lambda aid: os.path.join(temp_dir, "agents", aid) if aid else os.path.join(temp_dir, "agents", "default"))
    monkeypatch.setattr("config.paths.get_whatsapp_bridge_dir",
                        lambda aid: os.path.join(temp_dir, "agents", aid if aid else "default", "whatsapp_bridge"))
    monkeypatch.setattr("config.paths.get_whatsapp_data_dir",
                        lambda aid: os.path.join(temp_dir, "agents", aid if aid else "default", "whatsapp_data"))

    yield temp_dir

    shutil.rmtree(temp_dir, ignore_errors=True)


def test_whatsapp_daemon_single_agent_port(temp_agent_environment):
    with patch.object(WhatsAppDaemon, "_is_port_in_use", return_value=False):
        daemon = WhatsAppDaemon(agent_id="agent-1")
        assert daemon.port == 3000
        assert daemon.base_url == "http://localhost:3000"


def test_whatsapp_daemon_multi_agent_port_isolation(temp_agent_environment):
    with patch.object(WhatsAppDaemon, "_is_port_in_use", return_value=False):
        # Agent 1 initializes and simulates running on port 3000
        daemon1 = WhatsAppDaemon(agent_id="agent-1")
        os.makedirs(daemon1.bridge_dir, exist_ok=True)
        with open(daemon1.port_file, "w") as f:
            f.write(str(daemon1.port))

        # Agent 2 initializes and should allocate port 3001
        daemon2 = WhatsAppDaemon(agent_id="agent-2")
        os.makedirs(daemon2.bridge_dir, exist_ok=True)
        with open(daemon2.port_file, "w") as f:
            f.write(str(daemon2.port))

        # Agent 3 initializes and should allocate port 3002
        daemon3 = WhatsAppDaemon(agent_id="agent-3")
        os.makedirs(daemon3.bridge_dir, exist_ok=True)
        with open(daemon3.port_file, "w") as f:
            f.write(str(daemon3.port))

        assert daemon1.port == 3000
        assert daemon2.port == 3001
        assert daemon3.port == 3002

        # Verify get_port_for_agent static helper
        assert WhatsAppDaemon.get_port_for_agent("agent-1") == 3000
        assert WhatsAppDaemon.get_port_for_agent("agent-2") == 3001
        assert WhatsAppDaemon.get_port_for_agent("agent-3") == 3002


def test_whatsapp_daemon_skips_occupied_port(temp_agent_environment):
    # Simulate port 3000 being occupied without binding real host socket
    with patch.object(WhatsAppDaemon, "_is_port_in_use", side_effect=lambda p: p == 3000):
        daemon = WhatsAppDaemon(agent_id="agent-1")
        # Since 3000 is occupied, it should pick 3001
        assert daemon.port == 3001
        assert daemon.base_url == "http://localhost:3001"


def test_whatsapp_daemon_start_passes_port_env(temp_agent_environment):
    from core.settings_manager import SettingsManager
    sm = SettingsManager(agent_id="agent-env-test")
    sm.set("core.agent.name", "Amity")
    sm.save()

    daemon = WhatsAppDaemon(agent_id="agent-env-test")
    os.makedirs(daemon.bridge_dir, exist_ok=True)
    # Create dummy server.js so start doesn't bail early
    with open(os.path.join(daemon.bridge_dir, "server.js"), "w") as f:
        f.write("// dummy server")

    with patch("subprocess.run") as mock_run, \
         patch("subprocess.Popen") as mock_popen, \
         patch.object(daemon, "_kill_orphaned_daemon"), \
         patch("threading.Thread"), \
         patch("requests.get") as mock_get:

        mock_process = MagicMock()
        mock_process.pid = 12345
        mock_process.stdout = MagicMock()
        mock_process.stderr = MagicMock()
        mock_popen.return_value = mock_process
        mock_get.return_value.status_code = 200

        daemon.start(force_update=False)

        assert mock_popen.called
        call_args = mock_popen.call_args
        env = call_args[1].get("env", {})
        assert env.get("WHATSAPP_PORT") == str(daemon.port)
        assert env.get("PORT") == str(daemon.port)
        assert env.get("WHATSAPP_AGENT_NAME") == "Amity"
        assert os.path.exists(daemon.port_file)
        with open(daemon.port_file, "r") as pf:
            assert pf.read().strip() == str(daemon.port)


def test_whatsapp_daemon_copies_media_detect_module(temp_agent_environment):
    daemon = WhatsAppDaemon(agent_id="agent-bridge-files")

    with patch.object(daemon, "_find_chrome", return_value=True), \
         patch.object(daemon, "_kill_orphaned_daemon"), \
         patch("subprocess.Popen") as mock_popen, \
         patch("threading.Thread"), \
         patch("requests.get") as mock_get:
        mock_process = MagicMock()
        mock_process.pid = 23456
        mock_process.stdout = MagicMock()
        mock_process.stderr = MagicMock()
        mock_popen.return_value = mock_process
        mock_get.return_value.status_code = 200

        daemon.start(force_update=False)

        assert os.path.exists(os.path.join(daemon.bridge_dir, "server.js"))
        assert os.path.exists(os.path.join(daemon.bridge_dir, "media_detect.js"))
        assert os.path.exists(os.path.join(daemon.bridge_dir, "package.json"))


def test_whatsapp_daemon_update_engine_asset(temp_agent_environment):
    daemon = WhatsAppDaemon(agent_id="agent-update-test")
    os.makedirs(daemon.data_dir, exist_ok=True)

    import hashlib
    bundle_bytes = b"console.log('wppconnect wa-js bundle');" * 2000  # > 50KB
    expected_sha = hashlib.sha256(bundle_bytes).hexdigest()
    with patch("requests.get") as mock_get, patch("core.whatsapp_daemon.WPP_EXPECTED_SHA256", expected_sha):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = bundle_bytes
        mock_get.return_value = mock_response

        updated = daemon.update_engine_asset(force=True)
        assert updated is True

        target_file = os.path.join(daemon.data_dir, "wppconnect-wa.js")
        assert os.path.exists(target_file)
        with open(target_file, "rb") as f:
            assert f.read() == mock_response.content

        timestamp_file = os.path.join(daemon.data_dir, ".last_engine_update")
        assert os.path.exists(timestamp_file)


def test_whatsapp_daemon_ensure_chrome_executable_permissions(temp_agent_environment):
    import stat
    daemon = WhatsAppDaemon(agent_id="agent-perm-test")
    cache_dir = os.path.join(daemon.data_dir, "puppeteer_cache", "chrome", "linux-146.0", "chrome-linux64")
    os.makedirs(cache_dir, exist_ok=True)

    # Create dummy binaries without executable permissions (0o644)
    binaries = [
        "chrome",
        "chrome_crashpad_handler",
        "chrome_sandbox",
        "chrome-wrapper",
        "crashpad_handler"
    ]
    created_paths = []
    for b in binaries:
        p = os.path.join(cache_dir, b)
        with open(p, "w") as f:
            f.write("#!/bin/sh\nexit 0\n")
        os.chmod(p, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)  # 0o644
        assert not (os.stat(p).st_mode & stat.S_IXUSR)
        created_paths.append(p)

    # Run permission fixer
    daemon._ensure_chrome_executable_permissions()

    # Verify all helper binaries now have executable permissions
    for p in created_paths:
        mode = os.stat(p).st_mode
        assert bool(mode & stat.S_IXUSR), f"{p} should have user execute permission"
        assert bool(mode & stat.S_IXGRP), f"{p} should have group execute permission"
        assert bool(mode & stat.S_IXOTH), f"{p} should have other execute permission"


def test_whatsapp_daemon_msg_received_parsing(temp_agent_environment):
    """Exercises the real `WhatsAppDaemon._read_output()` stdout reader end-to-end."""
    daemon = WhatsAppDaemon(agent_id="agent-msg-test")
    received = []
    revoked = []
    daemon.message_callback = lambda sid, name, **kw: received.append((sid, name, kw))
    daemon.message_revoked_callback = lambda **kw: revoked.append(kw)

    class MockPipe:
        def __init__(self, lines):
            self.lines = iter(lines)
            self.closed = False
        def readline(self):
            return next(self.lines, "")
        def close(self):
            self.closed = True

    pipe = MockPipe(
        [
            "WhatsApp WA-JS Bridge running on port 3000\n",
            "[MSG_RECEIVED] 27836527975@c.us Kerry Parker\n",
            "[MSG_RECEIVED] 27836527975@c.us\n",
            '[MSG_RECEIVED_JSON] {"chatId": "12345@g.us", "senderName": "Alice", "isGroup": true, "groupName": "Lab", "mentioned": true}\n',
            '[MSG_REVOKED_JSON] {"msgId": "false_27836527975@c.us_ABC123", "chatId": "27836527975@c.us", "revokeType": "sender_revoke"}\n',
        ]
    )

    daemon._read_output(pipe, "WhatsApp-JS")

    assert pipe.closed is True
    assert len(received) == 3
    assert received[0][0] == "27836527975@c.us"
    assert received[0][1] == "Kerry Parker"
    assert received[0][2]["is_group"] is False
    assert received[1][0] == "27836527975@c.us"
    assert received[1][1] == ""
    assert received[2][0] == "12345@g.us"
    assert received[2][1] == "Alice"
    assert received[2][2]["is_group"] is True
    assert received[2][2]["mentioned"] is True
    assert len(revoked) == 1
    assert revoked[0]["msg_stanza_id"] == "ABC123"


def test_whatsapp_daemon_get_instance_restart_and_crash_backoff(temp_agent_environment):
    # 1. get_instance returns None before init, then returns per-agent live instance
    assert WhatsAppDaemon.get_instance("agent-singleton-1") is None
    with patch.object(WhatsAppDaemon, "_is_port_in_use", return_value=False):
        d1 = WhatsAppDaemon(agent_id="agent-singleton-1")
        d2 = WhatsAppDaemon(agent_id="agent-singleton-2")
    assert WhatsAppDaemon.get_instance("agent-singleton-1") is d1
    assert WhatsAppDaemon.get_instance("agent-singleton-2") is d2
    assert d1 is not d2

    # 2. restart() stops active process, cleans .wwebjs_cache, and invokes start(force_update=True)
    cache_dir = os.path.join(d1.data_dir, ".wwebjs_cache")
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(cache_dir, "stale.txt"), "w") as f:
        f.write("old")

    mock_proc = MagicMock()
    mock_proc.pid = 999999
    mock_proc.poll.return_value = None
    d1.node_process = mock_proc

    with (
        patch("core.whatsapp_daemon.requests.post", side_effect=OSError("already dead")),
        patch.object(d1, "start") as m_start,
    ):
        d1.restart()

    assert not os.path.exists(cache_dir)
    mock_proc.terminate.assert_called_once()
    m_start.assert_called_once_with(force_update=True)

    # 3. _monitor_process triggers 5s backoff + restart() on unexpected crash
    crashed_proc = MagicMock()
    crashed_proc.returncode = 1
    d1.node_process = crashed_proc
    d1._stopping = False
    with (
        patch("core.whatsapp_daemon.time.sleep") as m_sleep,
        patch.object(d1, "restart") as m_restart,
    ):
        d1._monitor_process(crashed_proc)
    m_sleep.assert_called_once_with(5)
    m_restart.assert_called_once()

    # 4. _monitor_process does NOT restart when _stopping is True
    d1._stopping = True
    with (
        patch("core.whatsapp_daemon.time.sleep") as m_sleep2,
        patch.object(d1, "restart") as m_restart2,
    ):
        d1._monitor_process(crashed_proc)
    assert m_sleep2.call_count == 0
    assert m_restart2.call_count == 0


def test_whatsapp_node_js_helpers_via_node_test():
    """Executes the Node.js built-in `node --test` unit suite for whatsapp_node helpers (< 0.5s)."""
    import subprocess
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    js_test = os.path.join(repo_root, "tests", "whatsapp_node_helpers.test.js")
    assert os.path.isfile(js_test), f"Missing JS test file: {js_test}"

    res = subprocess.run(
        ["node", "--test", js_test],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert res.returncode == 0, f"node --test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_pulse_engine_whatsapp_whitelist_matching(temp_agent_environment):
    from core.pulse_engine import PulseEngine
    from core.settings_manager import SettingsManager
    from core.address_book import AddressBookManager

    orchestrator = MagicMock()
    orchestrator.agent_id = "agent-pulse-test"
    orchestrator.is_paused = False
    engine = PulseEngine(orchestrator)

    # Mock settings with whitelist
    settings = SettingsManager(agent_id="agent-pulse-test")
    settings.set("core.auto-pulse.whitelist", ["+27836527975", "Alice Smith"])
    settings.set("core.auto-pulse.buffer-seconds", 0.05)
    settings.set("core.auto-pulse.ratelimit-minutes", 5)
    settings.save()
    engine.settings_manager = settings

    # Add contact to address book
    ab = AddressBookManager(agent_id="agent-pulse-test")
    ab.add_contact("+27836527975", "Kerry Parker", relationship="Friend")
    engine.address_book_manager = ab

    import threading

    pulse_fired = []
    fired_event = threading.Event()

    def _on_pulse(p):
        pulse_fired.append(p)
        fired_event.set()

    engine.trigger_pulse.connect(_on_pulse)

    # 1. Group message should be ignored
    engine.handle_whatsapp_message("12345-67890@g.us", "Group Chat")
    assert engine.whatsapp_timer is None

    # 2. Status broadcast message should be ignored
    engine.handle_whatsapp_message("status@broadcast", "Status")
    assert engine.whatsapp_timer is None

    # 3. Unwhitelisted number should be ignored
    engine.handle_whatsapp_message("27112223333@c.us", "Stranger")
    assert engine.whatsapp_timer is None

    # 4. Whitelisted international number should match and schedule pulse
    engine.handle_whatsapp_message("27836527975@c.us", "")
    assert engine.whatsapp_timer is not None

    # Wait deterministically for buffer timer execution (resilient under parallel CPU load)
    assert fired_event.wait(timeout=2.0) is True
    assert len(pulse_fired) == 1
    assert "Check your unread messages" in pulse_fired[0]
    # Verify no sender name or number leaked into prompt
    assert "Kerry Parker" not in pulse_fired[0]
    assert "27836527975" not in pulse_fired[0]

    # 5. Cumulative buffer escalation: second message schedules with extra 10s delay
    engine.handle_whatsapp_message("27836527975@c.us", "Kerry Parker")
    assert engine.whatsapp_timer is not None  # Not blocked by old rate limit!
    assert engine._wa_extra_delay == 10.0
    if engine.whatsapp_timer:
        engine.whatsapp_timer.cancel()

    # 6. Test matching national number format in whitelist (e.g. 0836527975)
    settings.set("core.auto-pulse.whitelist", ["0836527975"])
    settings.save()
    engine.handle_whatsapp_message("27836527975@c.us", "")
    assert engine.whatsapp_timer is not None
    if engine.whatsapp_timer:
        engine.whatsapp_timer.cancel()

    # 7. Test matching contact name in whitelist
    settings.set("core.auto-pulse.whitelist", ["Alice Smith"])
    settings.save()
    engine.handle_whatsapp_message("27999999999@c.us", "Alice Smith")
    assert engine.whatsapp_timer is not None
    if engine.whatsapp_timer:
        engine.whatsapp_timer.cancel()


def test_whatsapp_daemon_parse_message_line():
    from core.whatsapp_daemon import WhatsAppDaemon
    daemon = WhatsAppDaemon(agent_id="test-daemon")
    events = []
    daemon.message_callback = lambda s_id, s_name, **kwargs: events.append((s_id, s_name, kwargs))

    # 1. Parse JSON message line with group and mention
    line_json = '[MSG_RECEIVED_JSON] {"chatId": "12345@g.us", "senderName": "Alice", "isGroup": true, "groupName": "Project Amity", "mentioned": true, "mentionReason": "jid"}'
    daemon._parse_message_line(line_json)
    assert len(events) == 1
    assert events[0][0] == "12345@g.us"
    assert events[0][1] == "Alice"
    assert events[0][2]["is_group"] is True
    assert events[0][2]["group_name"] == "Project Amity"
    assert events[0][2]["mentioned"] is True
    assert events[0][2]["mention_reason"] == "jid"

    # 2. Parse legacy line
    line_legacy = '[MSG_RECEIVED] 27836527975@c.us Bob'
    daemon._parse_message_line(line_legacy)
    assert len(events) == 2
    assert events[1][0] == "27836527975@c.us"
    assert events[1][1] == "Bob"
    assert events[1][2]["is_group"] is False
    assert events[1][2]["group_name"] == ""
    assert events[1][2]["mentioned"] is False


def test_whatsapp_daemon_dangling_singleton_lock_cleanup(temp_agent_environment):
    daemon = WhatsAppDaemon(agent_id="agent-lock-test")
    session_dir = os.path.join(daemon.data_dir, ".wpp_session")
    os.makedirs(session_dir, exist_ok=True)

    lock_names = ["SingletonLock", "SingletonCookie", "SingletonSocket"]
    for name in lock_names:
        lock_path = os.path.join(session_dir, name)
        # Create a dangling symlink (just like Chromium does on Linux: SingletonLock -> hostname-pid)
        os.symlink("bwrap-host-99999", lock_path)
        assert not os.path.exists(lock_path)
        assert os.path.lexists(lock_path)

    daemon._kill_orphaned_daemon()

    for name in lock_names:
        lock_path = os.path.join(session_dir, name)
        assert not os.path.lexists(lock_path), f"Dangling symlink {name} was not removed"


def test_whatsapp_daemon_concurrent_chrome_download_deduplication(temp_agent_environment, monkeypatch):
    import io
    import hashlib
    import zipfile
    import threading

    cache_root = os.path.join(temp_agent_environment, "cache")
    monkeypatch.setattr("config.paths.get_app_cache_dir", lambda: cache_root)

    # Build an in-memory zip matching chrome-linux64 layout
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("chrome-linux64/chrome", "#!/bin/sh\nexit 0\n")
        zf.writestr("chrome-linux64/chrome_crashpad_handler", "#!/bin/sh\nexit 0\n")
        zf.writestr("chrome-linux64/libEGL.so", "dummy-so")
        zf.writestr("chrome-linux64/locales/en-US.pak", "en")
        zf.writestr("chrome-linux64/locales/fr.pak", "fr")
    zip_bytes = zip_buf.getvalue()
    actual_sha = hashlib.sha256(zip_bytes).hexdigest()

    d1 = WhatsAppDaemon(agent_id="agent-dl-1")
    d2 = WhatsAppDaemon(agent_id="agent-dl-2")
    d3 = WhatsAppDaemon(agent_id="agent-dl-3")

    # Isolated search dir so host ~/.cache/puppeteer is not matched
    for d in (d1, d2, d3):
        monkeypatch.setattr(d, "_get_chrome_search_dirs", lambda: [os.path.join(cache_root, "puppeteer")])

    download_count = 0
    count_lock = threading.Lock()

    class FakeStreamResponse:
        status_code = 200
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def raise_for_status(self):
            pass
        def iter_content(self, chunk_size=65536):
            yield zip_bytes

    def fake_get(url, *args, **kwargs):
        nonlocal download_count
        with count_lock:
            download_count += 1
        return FakeStreamResponse()

    # Patch expected_sha indirectly by patching hashlib.sha256 so the digest matches
    real_sha256 = hashlib.sha256
    class MatchingSha:
        def update(self, data):
            pass
        def hexdigest(self):
            return CHROME_EXPECTED_SHA256

    results = []
    with patch("requests.get", side_effect=fake_get), \
         patch("hashlib.sha256", return_value=MatchingSha()):
        threads = [
            threading.Thread(target=lambda dm=dm: results.append(dm._download_and_extract_chrome()))
            for dm in (d1, d2, d3)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

    assert results == [True, True, True]
    assert download_count == 1, f"Expected exactly 1 download across 3 concurrent agents, got {download_count}"
    chrome_bin = d1._find_chrome_executable()
    assert chrome_bin is not None and os.access(chrome_bin, os.X_OK)
    assert not os.path.exists(os.path.join(cache_root, "puppeteer", "chrome-linux64", "locales", "fr.pak"))
    assert os.path.exists(os.path.join(cache_root, "puppeteer", "chrome-linux64", "locales", "en-US.pak"))


def test_whatsapp_daemon_parse_message_and_revoke_lines():
    daemon = WhatsAppDaemon(agent_id="test-daemon-revoke")
    received = []
    revoked = []
    daemon.message_callback = lambda s_id, s_name, **kwargs: received.append((s_id, s_name, kwargs))
    daemon.message_revoked_callback = lambda **kwargs: revoked.append(kwargs)

    daemon._parse_message_line(
        '[MSG_RECEIVED_JSON] {"chatId": "27831112222@c.us", "rawChatId": "999888@lid", '
        '"senderName": "Alice", "isGroup": false, "groupName": "", "mentioned": false, '
        '"msgId": "false_999888@lid_3EB0XYZ", "msgStanzaId": "3EB0XYZ", "msgType": "chat", "subtype": ""}'
    )
    assert len(received) == 1
    assert received[0][0] == "27831112222@c.us"
    assert received[0][1] == "Alice"
    assert received[0][2]["raw_chat_id"] == "999888@lid"
    assert received[0][2]["msg_id"] == "false_999888@lid_3EB0XYZ"
    assert received[0][2]["msg_stanza_id"] == "3EB0XYZ"
    assert received[0][2]["msg_type"] == "chat"

    # Revoke event must still dispatch even when message_callback is None
    daemon.message_callback = None
    daemon._parse_message_line(
        '[MSG_REVOKED_JSON] {"msgId": "false_999888@lid_3EB0XYZ", "chatId": "999888@lid", "revokeType": "sender_revoke"}'
    )
    assert len(revoked) == 1
    assert revoked[0] == {
        "msg_id": "false_999888@lid_3EB0XYZ",
        "msg_stanza_id": "3EB0XYZ",
        "chat_id": "999888@lid",
        "revoke_type": "sender_revoke",
    }


