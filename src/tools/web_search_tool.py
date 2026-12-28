"""Backward-compatible deprecation shim for legacy WebSearchSkill imports."""

from engrams.tools.browser.engram import tool as _impl

DDGS = _impl.DDGS


def __getattr__(name: str):
    if name == "WebSearchSkill":
        return _impl.BrowserSkill
    return getattr(_impl, name)
