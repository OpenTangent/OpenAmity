"""Unit tests for unified BrowserSkill lightweight commands, primp log rebinding, and deprecation shim."""

import io
import logging
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from core import logger_config
from engrams.tools.browser.engram.tool import BrowserSkill


def _make_browser_skill():
    orchestrator = MagicMock()
    orchestrator.agent_id = "test_agent"
    orchestrator.agent_name = "TestAgent"
    orchestrator.settings_manager = None
    return BrowserSkill(orchestrator=orchestrator)


def test_primp_log_filter_rebinds_to_tool_browser():
    """PrimpLogFilter should rebind primp logger records to tool.Browser."""
    record = logging.LogRecord(
        name="primp",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="GET https://example.com",
        args=(),
        exc_info=None,
    )
    filt = logger_config.PrimpLogFilter()
    assert filt.filter(record) is True
    assert record.name == "tool.Browser"


def test_color_formatter_renders_primp_as_browser_blue():
    """ColorFormatter should render primp logs as [Browser] with #3B82F6 (59;130;246)."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(logger_config.PrimpLogFilter())
    handler.setFormatter(logger_config.ColorFormatter())

    test_logger = logging.getLogger("primp_test_browser_color")
    test_logger.handlers = [handler]
    test_logger.setLevel(logging.INFO)
    test_logger.propagate = False

    record = logging.LogRecord(
        name="primp",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="response 200",
        args=(),
        exc_info=None,
    )
    handler.handle(record)
    output = stream.getvalue()
    assert "Browser" in output
    assert "59;130;246" in output


def test_browser_skill_color_and_deprecation_shim():
    """BrowserSkill declares #3B82F6 and tools.web_search_tool.WebSearchSkill aliases it."""
    from tools.web_search_tool import WebSearchSkill

    assert BrowserSkill.name == "Browser"
    assert BrowserSkill.color == "#3B82F6"
    assert WebSearchSkill is BrowserSkill


def test_browser_search_offline_mock():
    """BrowserSkill.search formats DDGS results without live network calls."""
    skill = _make_browser_skill()
    fake_ddgs = MagicMock()
    fake_ddgs.__enter__.return_value = fake_ddgs
    fake_ddgs.text.return_value = [
        {"title": "OpenAmity", "href": "https://openamity.ai", "body": "Sovereign AI"}
    ]

    with patch("engrams.tools.browser.engram.tool.DDGS", return_value=fake_ddgs):
        result = skill.execute("search", query="openamity")

    assert "OpenAmity" in result
    assert "https://openamity.ai" in result
    assert "Sovereign AI" in result


def test_browser_view_page_offline_mock():
    """BrowserSkill.view_page delegates to fetch_page_as_markdown cleanly offline."""
    skill = _make_browser_skill()

    with patch(
        "engrams.tools.browser.engram.tool.fetch_page_as_markdown",
        return_value="Title: Example\n\nMarkdown Content:\nHello world",
    ) as mock_fetch:
        result = skill.execute("view_page", url="https://example.com", mode="reader", max_chars=5000)

    assert "Hello world" in result
    mock_fetch.assert_called_once_with("https://example.com", mode="reader", max_chars=5000)


def test_browser_view_page_uses_core_web_markdown_http_get_offline():
    """End-to-end view_page through core.web_markdown works with _http_get mocked offline."""
    skill = _make_browser_skill()
    html = b"<html><head><title>Offline Page</title></head><body><article><p>Local converter works.</p></article></body></html>"

    fake_http_res = SimpleNamespace(
        content=html,
        headers={"content-type": "text/html; charset=utf-8"},
        encoding="utf-8",
        final_url="https://example.com/",
        error=None,
    )

    with patch("core.web_markdown._validate_url", return_value=None), \
         patch("core.web_markdown._http_get", return_value=fake_http_res):
        result = skill.execute("view_page", url="https://example.com/")

    assert "Title: Offline Page" in result
    assert "Local converter works." in result


def test_browser_download_image_offline_mock(tmp_path, monkeypatch):
    """BrowserSkill.download_image saves image bytes with requests.get mocked offline."""
    skill = _make_browser_skill()
    monkeypatch.setattr(skill, "_get_cache_dir", lambda: str(tmp_path))

    fake_resp = MagicMock()
    fake_resp.headers = {"Content-Type": "image/jpeg"}
    fake_resp.iter_content.return_value = [b"\xff\xd8\xff\xe0test"]
    fake_resp.raise_for_status.return_value = None

    with patch("engrams.tools.browser.engram.tool._validate_url", return_value=None), \
         patch("engrams.tools.browser.engram.tool.requests.get", return_value=fake_resp) as mock_get:
        result = skill.execute("download_image", url="https://example.com/pic.jpg", filename="pic.jpg")

    assert "Image downloaded successfully" in result["result"]
    assert len(result["media"]) == 1
    mock_get.assert_called_once()
