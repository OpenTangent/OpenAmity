import os
import pytest
from config import paths
from core.cerebrum import Cerebrum
from core.browser_manager import BrowserManager

pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")


class DummyOrchestrator:
    def __init__(self, agent_id="test_browser_agent", agent_name="Nova"):
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.settings_manager = None
        self.cerebrum = None


def test_browser_tool_cerebrum_registration():
    orch = DummyOrchestrator()
    cerebrum = Cerebrum(orchestrator=orch)
    assert "Browser" in cerebrum.tools
    tool = cerebrum.tools["Browser"]
    assert tool.__class__.__name__ == "BrowserSkill"
    assert tool.name == "Browser"

    # Verify all 21 commands declared (3 lightweight + 18 Camoucat)
    assert len(tool.commands) == 21
    decls = tool.get_tool_declarations()
    assert len(decls) == 21
    decl_names = {d["name"] for d in decls}
    expected_names = {
        "Browser_search",
        "Browser_view_page",
        "Browser_download_image",
        "Browser_navigate",
        "Browser_go_back",
        "Browser_go_forward",
        "Browser_click",
        "Browser_type",
        "Browser_select",
        "Browser_hover",
        "Browser_click_coordinates",
        "Browser_press_key",
        "Browser_scroll",
        "Browser_screenshot",
        "Browser_extract_content",
        "Browser_wait",
        "Browser_list_tabs",
        "Browser_switch_tab",
        "Browser_upload",
        "Browser_clear_cache",
        "Browser_close",
    }
    assert decl_names == expected_names
    cerebrum.shutdown()


def test_subagent_worker_isolation():
    from core.subagent_worker import is_subagent_cerebrum_command_allowed

    orch = DummyOrchestrator()
    cerebrum = Cerebrum(orchestrator=orch)
    orch.cerebrum = cerebrum

    # Command-level allowlist: DateTime_* and lightweight Browser_* commands permitted
    assert is_subagent_cerebrum_command_allowed("DateTime_now") is True
    assert is_subagent_cerebrum_command_allowed("Browser_search") is True
    assert is_subagent_cerebrum_command_allowed("Browser_view_page") is True
    assert is_subagent_cerebrum_command_allowed("Browser_download_image") is True

    # Interactive Camoucat commands must be rejected
    for blocked in (
        "Browser_navigate",
        "Browser_click",
        "Browser_type",
        "Browser_upload",
        "Browser_screenshot",
    ):
        assert is_subagent_cerebrum_command_allowed(blocked) is False

    cerebrum.shutdown()


def test_browser_paths():
    agent_id = "agent_123"
    agent_name = "Amy"

    data_dir = paths.get_browser_data_dir(agent_id)
    assert data_dir.endswith(os.path.join(agent_id, "browser_data"))

    cache_dir = paths.get_browser_cache_dir(agent_id)
    assert cache_dir.endswith(os.path.join(agent_id, "browser_data", "cache"))

    shot_dir = paths.get_browser_screenshot_dir(agent_id)
    assert shot_dir.endswith(os.path.join(agent_id, "media"))

    dl_dir = paths.get_browser_download_dir(agent_name)
    assert dl_dir.endswith(os.path.join("Downloads", agent_name))


def test_browser_manager_lifecycle_lazy_and_shutdown():
    orch = DummyOrchestrator(agent_id="test_lazy")
    mgr = BrowserManager(orchestrator=orch)

    # Lazy: process should NOT be launched yet
    assert mgr._camoucat is None
    assert mgr._context is None
    assert mgr._loop is None

    # Trigger first call (ensures event loop thread starts)
    mgr._ensure_event_loop()
    assert mgr._loop is not None
    assert mgr._loop_thread.is_alive()
    assert mgr._loop_thread.daemon is True

    # Shutdown
    mgr.shutdown()
    assert mgr._loop is None
    assert mgr._loop_thread is None


def test_lightweight_browser_commands_never_touch_browser_manager(tmp_path, monkeypatch):
    from unittest.mock import MagicMock, patch
    from engrams.tools.browser.engram.tool import BrowserSkill

    orch = DummyOrchestrator(agent_id="test_lightweight")
    skill = BrowserSkill(orchestrator=orch)

    # Ensure _get_manager is never called for lightweight commands
    skill._get_manager = MagicMock(side_effect=AssertionError("BrowserManager should not be touched"))

    fake_ddgs_instance = MagicMock()
    fake_ddgs_instance.__enter__.return_value = fake_ddgs_instance
    fake_ddgs_instance.text.return_value = [
        {"title": "OpenAmity", "href": "https://openamity.ai", "body": "Sovereign beings"}
    ]

    fake_resp = MagicMock()
    fake_resp.headers = {"Content-Type": "image/png"}
    fake_resp.iter_content.return_value = [b"\x89PNG\r\n\x1a\n"]
    fake_resp.raise_for_status.return_value = None

    monkeypatch.setattr(skill, "_get_cache_dir", lambda: str(tmp_path))

    with patch("engrams.tools.browser.engram.tool.DDGS", return_value=fake_ddgs_instance), \
         patch("engrams.tools.browser.engram.tool.fetch_page_as_markdown", return_value="Markdown Content:\n# Hello"), \
         patch("engrams.tools.browser.engram.tool._validate_url", return_value=None), \
         patch("engrams.tools.browser.engram.tool.requests.get", return_value=fake_resp):
        search_res = skill.execute("search", query="openamity")
        view_res = skill.execute("view_page", url="https://openamity.ai")
        dl_res = skill.execute("download_image", url="https://openamity.ai/logo.png", filename="logo.png")

    assert "OpenAmity" in search_res
    assert "# Hello" in view_res
    assert "Image downloaded successfully" in dl_res["result"]
    skill._get_manager.assert_not_called()


def test_browser_manager_extract_content_markdown_delegates_to_web_markdown():
    import asyncio
    from unittest.mock import AsyncMock, MagicMock, patch

    orch = DummyOrchestrator(agent_id="test_extract_md")
    mgr = BrowserManager(orchestrator=orch)

    fake_page = MagicMock()
    fake_page.url = "https://example.com/page"
    fake_page.content = AsyncMock(return_value="<html><body><h1>Sample</h1></body></html>")

    mgr._active_page = fake_page
    mgr._ensure_browser_async = AsyncMock()

    with patch("core.web_markdown.html_to_markdown", return_value="DELEGATED_MD") as mock_h2m:
        result = asyncio.run(mgr._extract_content_async(mode="markdown"))

    assert result == "DELEGATED_MD"
    mock_h2m.assert_called_once_with(
        "<html><body><h1>Sample</h1></body></html>",
        base_url="https://example.com/page",
        mode="full",
    )


def _reset_browser_download_state():
    with BrowserManager._download_state_lock:
        BrowserManager._download_in_progress = False
        BrowserManager._download_thread = None
        BrowserManager._download_started_at = None
        BrowserManager._download_last_error = None
        BrowserManager._download_waiters.clear()


class _FakePulseSignal:
    def __init__(self):
        self.events = []

    def emit(self, prompt, purpose=None):
        self.events.append((prompt, purpose))


class _LiveDummyOrchestrator(DummyOrchestrator):
    def __init__(self, agent_id="agent_live_1", agent_name="Amity"):
        super().__init__(agent_id=agent_id, agent_name=agent_name)
        from types import SimpleNamespace
        self.pulse_engine = SimpleNamespace(trigger_pulse=_FakePulseSignal())
        self.notices = []

    def append_to_conversation(self, sender, msg):
        self.notices.append((sender, msg))


def test_async_first_time_camoucat_download_notifies_triggering_and_concurrent_agents(tmp_path, monkeypatch):
    import json
    import sys
    import threading
    import types
    from unittest.mock import MagicMock
    from engrams.tools.browser.engram.tool import BrowserSkill

    _reset_browser_download_state()
    try:
        gate = threading.Event()
        started = threading.Event()
        download_calls = []
        installed = {"ready": False}

        fake_camoucat_dir = tmp_path / "camoucat_live"
        for grp in ("L", "LM", "LMW", "LW", "M", "MW", "W"):
            (fake_camoucat_dir / "fonts" / grp).mkdir(parents=True)
        (fake_camoucat_dir / "fonts" / "groups.json").write_text(
            json.dumps({"groups": ["L", "LM", "LMW", "LW", "M", "MW", "W"], "readBy": {"lin": ["L", "LM", "LMW", "LW"]}}),
            encoding="utf-8",
        )

        def fake_camoucat_path(download_if_missing=False):
            download_calls.append(download_if_missing)
            started.set()
            assert gate.wait(timeout=5.0), "Test gate was not released"
            installed["ready"] = True
            return str(fake_camoucat_dir)

        fake_pkgman = types.ModuleType("camoucat.pkgman")
        fake_pkgman.camoucat_path = fake_camoucat_path
        monkeypatch.setitem(sys.modules, "camoucat.pkgman", fake_pkgman)
        monkeypatch.setattr("core.browser_manager.ensure_writable_fpgen_data_dir", lambda *a, **kw: None)
        monkeypatch.setattr(BrowserManager, "_resolve_executable_path", lambda self: None)
        monkeypatch.setattr(BrowserManager, "_is_camoucat_available", lambda self: installed["ready"])

        orch_a = _LiveDummyOrchestrator(agent_id="agent_a", agent_name="Amity")
        orch_b = _LiveDummyOrchestrator(agent_id="agent_b", agent_name="Dex")
        skill_a = BrowserSkill(orchestrator=orch_a)
        skill_b = BrowserSkill(orchestrator=orch_b)

        # Ensure synchronous navigate is NOT invoked while download is pending
        skill_a.manager.navigate = MagicMock(side_effect=AssertionError("Should not block on navigate during download"))
        skill_b.manager.screenshot = MagicMock(side_effect=AssertionError("Should not block on screenshot during download"))

        # 1. Agent A triggers first-time download asynchronously and gets immediate explanation
        res_a = skill_a.execute("navigate", url="https://example.com/spa")
        assert isinstance(res_a, dict)
        assert res_a["status"] == "downloading"
        assert res_a["delayed"] is True
        assert res_a["deferred_action"] == "Browser_navigate(https://example.com/spa)"
        assert "Camoucat" in res_a["message"]
        assert "[SYSTEM_NOTIFICATION]" in res_a["message"]
        assert any("background" in m.lower() for _, m in orch_a.notices)
        assert started.wait(timeout=3.0)

        # 2. Agent B calls interactive command concurrently -> deduplicates download, returns immediate status
        res_b = skill_b.execute("screenshot")
        assert isinstance(res_b, dict)
        assert res_b["status"] == "downloading"
        assert res_b["delayed"] is True
        assert "elapsed_seconds" in res_b
        assert res_b["deferred_action"] == "Browser_screenshot"

        # 3. close() never triggers or blocks on download
        close_res = skill_a.execute("close")
        assert isinstance(close_res, str)

        # 4. Release download -> finishes in background, prunes fonts, wakes BOTH agents
        gate.set()
        worker = BrowserManager._download_thread
        assert worker is not None
        worker.join(timeout=5.0)
        assert not worker.is_alive()

        assert download_calls == [True]
        assert BrowserManager._download_in_progress is False
        for pruned in ("M", "MW", "W"):
            assert not (fake_camoucat_dir / "fonts" / pruned).exists()
        for kept in ("L", "LM", "LMW", "LW"):
            assert (fake_camoucat_dir / "fonts" / kept).exists()

        assert len(orch_a.pulse_engine.trigger_pulse.events) == 1
        prompt_a, purpose_a = orch_a.pulse_engine.trigger_pulse.events[0]
        assert purpose_a == "Browser engine ready"
        assert "[SYSTEM_NOTIFICATION]" in prompt_a
        assert "Browser_navigate(https://example.com/spa)" in prompt_a

        assert len(orch_b.pulse_engine.trigger_pulse.events) == 1
        prompt_b, purpose_b = orch_b.pulse_engine.trigger_pulse.events[0]
        assert purpose_b == "Browser engine ready"
        assert "Browser_screenshot" in prompt_b

        # 5. Once installed, ensure_camoucat_async_download returns None and normal dispatch proceeds
        assert skill_a.manager.ensure_camoucat_async_download(command="navigate", target_summary="https://example.com") is None
        skill_a.manager.navigate = MagicMock(return_value="Page: Example")
        assert skill_a.execute("navigate", url="https://example.com") == "Page: Example"
        skill_a.manager.navigate.assert_called_once()
    finally:
        _reset_browser_download_state()


def test_async_first_time_camoucat_download_failure_notifies_agent_and_resets(monkeypatch):
    import sys
    import types
    from engrams.tools.browser.engram.tool import BrowserSkill

    _reset_browser_download_state()
    try:
        def failing_camoucat_path(download_if_missing=False):
            raise RuntimeError("GitHub download unreachable")

        fake_pkgman = types.ModuleType("camoucat.pkgman")
        fake_pkgman.camoucat_path = failing_camoucat_path
        monkeypatch.setitem(sys.modules, "camoucat.pkgman", fake_pkgman)
        monkeypatch.setattr(BrowserManager, "_resolve_executable_path", lambda self: None)
        monkeypatch.setattr(BrowserManager, "_is_camoucat_available", lambda self: False)

        orch = _LiveDummyOrchestrator(agent_id="agent_fail", agent_name="Amity")
        skill = BrowserSkill(orchestrator=orch)

        res = skill.execute("navigate", url="https://example.org")
        assert isinstance(res, dict) and res["status"] == "downloading" and res["delayed"] is True

        worker = BrowserManager._download_thread
        assert worker is not None
        worker.join(timeout=5.0)

        assert BrowserManager._download_in_progress is False
        assert "GitHub download unreachable" in (BrowserManager._download_last_error or "")
        assert len(orch.pulse_engine.trigger_pulse.events) == 1
        prompt, purpose = orch.pulse_engine.trigger_pulse.events[0]
        assert purpose == "Browser engine download failed"
        assert "[SYSTEM_NOTIFICATION]" in prompt
        assert "GitHub download unreachable" in prompt
        assert "Browser_navigate(https://example.org)" in prompt
    finally:
        _reset_browser_download_state()
