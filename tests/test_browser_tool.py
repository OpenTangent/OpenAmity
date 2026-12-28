import os
import tempfile
import time
import pytest
from PIL import Image

from tools.browser_tool import BrowserSkill

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.xdist_group("browser"),
]


class DummyOrchestrator:
    def __init__(self, agent_id="test_browser_agent", agent_name="Nova"):
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.settings_manager = None
        self.cerebrum = None


async def _reset_browser_pages_async(mgr):
    if mgr._context is None:
        return
    open_pages = [p for p in mgr._context.pages if not p.is_closed()]
    if not open_pages:
        page = await mgr._context.new_page()
        mgr._attach_page_listeners(page)
        mgr._active_page = page
    else:
        primary = open_pages[0]
        for extra in open_pages[1:]:
            try:
                await extra.close()
            except Exception:
                pass
        mgr._active_page = primary
    mgr._tab_history.clear()
    mgr._page_parents.clear()
    mgr._recently_opened_page = None
    try:
        await mgr._active_page.goto("about:blank", wait_until="load", timeout=5000)
    except Exception:
        pass


@pytest.fixture(scope="module")
def _shared_browser_tool(session_browser_manager):
    tool = BrowserSkill(orchestrator=session_browser_manager.orchestrator)
    tool.manager = session_browser_manager
    yield tool


@pytest.fixture
def browser_tool(_shared_browser_tool, monkeypatch):
    import asyncio
    import core.browser_manager as bm

    real_sleep = asyncio.sleep

    async def _fast_local_sleep(delay, *args, **kwargs):
        # Local file:// test pages settle in <5ms; cap stealth pacing sleeps in tests.
        return await real_sleep(min(float(delay), 0.02), *args, **kwargs)

    monkeypatch.setattr(bm.asyncio, "sleep", _fast_local_sleep)
    orig_validate = bm.BrowserManager.validate_navigation_url

    def _allow_tmp_file(self, url: str):
        if isinstance(url, str) and url.startswith("file:///tmp/"):
            return url, None
        return orig_validate(self, url)

    monkeypatch.setattr(bm.BrowserManager, "validate_navigation_url", _allow_tmp_file)

    mgr = _shared_browser_tool.manager
    if mgr._context is not None and mgr._loop is not None and mgr._loop.is_running():
        mgr._run_async(_reset_browser_pages_async(mgr))
    yield _shared_browser_tool
    if mgr._context is not None and mgr._loop is not None and mgr._loop.is_running():
        mgr._run_async(_reset_browser_pages_async(mgr))


def test_browser_navigation_interaction_and_content(browser_tool):
    tool = browser_tool

    html_content = """
    <!DOCTYPE html>
    <html>
      <head><title>Test Playground</title></head>
      <body>
        <h1>Interactive Form</h1>
        <input type="text" id="inp" placeholder="Type here..." />
        <select id="sel">
          <option value="opt1">Option 1</option>
          <option value="opt2">Option 2</option>
        </select>
        <button id="btn" onclick="document.getElementById('status').innerText = 'Clicked!'">Submit</button>
        <div id="status">Waiting</div>
        <p>Paragraph with <a href="https://example.com">Example Link</a></p>
      </body>
    </html>
    """
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        f.write(html_content)
        file_path = f.name

    try:
        # 1. Navigate
        tree = tool.execute("navigate", url=f"file://{file_path}")
        assert isinstance(tree, str)
        assert '--- "Interactive Form" (h1) ---' in tree
        assert 'input[text] "Type here..." placeholder' in tree
        assert 'button "Submit"' in tree

        # 2. Type text (instant=True for speed)
        tree = tool.execute("type", element_id=1, text="Hello World", instant=True)
        assert isinstance(tree, str)

        # 3. Select option
        tree = tool.execute("select", element_id=2, value="Option 2")
        assert isinstance(tree, str)

        # 4. Click button
        tree = tool.execute("click", element_id=3)
        assert isinstance(tree, str)

        # 5. Hover
        tree = tool.execute("hover", element_id=3)
        assert isinstance(tree, str)

        # 6. Scroll
        tree = tool.execute("scroll", direction="down", amount=100)
        assert isinstance(tree, str)

        # 7. Press key
        tree = tool.execute("press_key", key="Escape")
        assert isinstance(tree, str)

        # 8. Extract content
        md = tool.execute("extract_content", mode="markdown")
        assert "# Interactive Form" in md
        assert "Clicked!" in md

        # 9. List tabs
        tabs = tool.execute("list_tabs")
        assert "Open Tabs" in tabs
        assert "(active)" in tabs

        # 10. Clear cache
        clear_res = tool.execute("clear_cache", domain="example.com")
        assert "cleared" in clear_res.lower()
        clear_all = tool.execute("clear_cache")
        assert "cleared" in clear_all.lower()

        # 11. Close session
        close_res = tool.execute("close")
        assert "closed successfully" in close_res

    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


def test_browser_screenshot_downscale_and_som(browser_tool):
    tool = browser_tool

    html_content = """
    <!DOCTYPE html>
    <html>
      <head><title>Visual Page</title></head>
      <body style="width: 1600px; height: 1200px; background: #fafafa;">
        <h1>Visual Test</h1>
        <button style="margin: 50px;">Clickable 1</button>
        <button style="margin: 50px;">Clickable 2</button>
      </body>
    </html>
    """
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        f.write(html_content)
        file_path = f.name

    try:
        tool.execute("navigate", url=f"file://{file_path}")

        # Standard screenshot (downscaled to max 1024)
        res = tool.execute("screenshot", high_res=False, show_overlay_cues=True)
        assert isinstance(res, dict)
        assert "media" in res
        assert "24 hours" in res["result"]
        shot_path = res["media"][0]
        assert os.path.exists(shot_path)

        with Image.open(shot_path) as im:
            w, h = im.size
            assert max(w, h) <= 1024

        # Clean up screenshot
        if os.path.exists(shot_path):
            os.remove(shot_path)

    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


def test_browser_upload(browser_tool, tmp_path):
    tool = browser_tool

    html_content = """
    <!DOCTYPE html>
    <html>
      <head><title>Upload Test</title></head>
      <body>
        <h1>File Upload Test</h1>
        <input type="file" id="file_input" onchange="document.getElementById('status').innerText = 'Selected: ' + this.files[0].name" />
        <div id="status">No file selected</div>
        <button id="upload_trigger" onclick="document.getElementById('file_input').click()">Custom Upload Button</button>
      </body>
    </html>
    """
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        f.write(html_content)
        html_file = f.name

    from config import paths as _oa_paths
    approved_upload_dir = _oa_paths.get_browser_cache_dir(tool.manager.agent_id)
    os.makedirs(approved_upload_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=approved_upload_dir, delete=False) as f:
        f.write("Test content for file upload")
        upload_file = f.name

    try:
        # Navigate to test page
        tree = tool.execute("navigate", url=f"file://{html_file}")
        assert isinstance(tree, str)
        assert 'input[file]' in tree

        # Test non-existent file error handling
        missing_path = str(tmp_path / "non_existent_open_amity_file.txt")
        err_res = tool.execute("upload", file_path=missing_path)
        assert isinstance(err_res, dict)
        assert "error" in err_res
        assert "File not found" in err_res["error"]

        # Test direct upload targeting element_id
        res = tool.execute("upload", file_path=upload_file, element_id=1)
        assert isinstance(res, str)
        assert os.path.basename(upload_file) in res

        # Test upload without element_id (auto-detects input[type=file])
        res2 = tool.execute("upload", file_path=upload_file)
        assert isinstance(res2, str)
        assert os.path.basename(upload_file) in res2

        # Test custom button triggering file chooser
        tool.execute("navigate", url=f"file://{html_file}")
        # Button is element 2
        res3 = tool.execute("upload", file_path=upload_file, element_id=2)
        assert isinstance(res3, str)
        assert os.path.basename(upload_file) in res3

    finally:
        if os.path.exists(html_file):
            os.remove(html_file)
        if os.path.exists(upload_file):
            os.remove(upload_file)


def test_browser_popup_and_tab_fallback(browser_tool):
    tool = browser_tool

    popup_html = """
    <!DOCTYPE html>
    <html>
      <head><title>Popup Child Window</title></head>
      <body>
        <h1>Popup Title</h1>
        <button id="close_btn" onclick="window.close()">Close Popup</button>
      </body>
    </html>
    """
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        f.write(popup_html)
        popup_file = f.name

    parent_html = f"""
    <!DOCTYPE html>
    <html>
      <head><title>Parent Tab Window</title></head>
      <body>
        <h1>Parent Title</h1>
        <a href="file://{popup_file}" target="_blank" id="popup_link">Open Popup Window</a>
      </body>
    </html>
    """
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        f.write(parent_html)
        parent_file = f.name

    try:
        tree = tool.execute("navigate", url=f"file://{parent_file}")
        assert "Parent Title" in tree
        assert '[1] link "Open Popup Window"' in tree

        # Click the link opening popup window
        click_res = tool.execute("click", element_id=1)
        assert isinstance(click_res, str)
        assert "Popup window opened and auto-focused" in click_res
        assert "Popup Child Window" in click_res

        # Verify list_tabs shows Popup Child Window as active
        tabs = tool.execute("list_tabs")
        assert "Popup Child Window" in tabs
        assert "(active)" in tabs
        active_lines = [l for l in tabs.splitlines() if "(active)" in l]
        assert len(active_lines) == 1
        assert "Popup Child Window" in active_lines[0]

        # Close the popup window by clicking its close button and poll for fallback
        tool.execute("click", element_id=1)
        deadline = time.monotonic() + 2.0
        tabs_after = ""
        while time.monotonic() < deadline:
            tabs_after = tool.execute("list_tabs")
            active_lines_after = [l for l in tabs_after.splitlines() if "(active)" in l]
            if len(active_lines_after) == 1 and "Parent Tab Window" in active_lines_after[0]:
                break
            time.sleep(0.025)

        # Verify that active page automatically fell back to parent
        assert "Parent Tab Window" in tabs_after
        active_lines_after = [l for l in tabs_after.splitlines() if "(active)" in l]
        assert len(active_lines_after) == 1
        assert "Parent Tab Window" in active_lines_after[0]

    finally:
        if os.path.exists(parent_file):
            os.remove(parent_file)
        if os.path.exists(popup_file):
            os.remove(popup_file)
