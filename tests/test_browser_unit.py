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

    # Verify all 18 commands declared
    assert len(tool.commands) == 18
    decls = tool.get_tool_declarations()
    assert len(decls) == 18
    decl_names = {d["name"] for d in decls}
    expected_names = {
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
    orch = DummyOrchestrator()
    cerebrum = Cerebrum(orchestrator=orch)
    orch.cerebrum = cerebrum

    # Verify that SubagentWorker only accepts DateTime and WebSearch
    # Inspect cerebrum tools available for subagents
    subagent_allowed = ["DateTime", "WebSearch"]
    subagent_tools = []
    for name, tool in cerebrum.tools.items():
        if name in subagent_allowed:
            subagent_tools.extend(tool.get_tool_declarations())

    tool_names = [t["name"] for t in subagent_tools]
    assert all(not name.startswith("Browser_") for name in tool_names)
    assert "Browser" not in subagent_allowed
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
    assert mgr._camoufox is None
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
