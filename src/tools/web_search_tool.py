"""Backward-compatible re-export shim for Tier 0 WebSearchSkill Engram."""
import sys as _sys
from engrams.tools.web_search.engram import tool as _impl

_sys.modules[__name__] = _impl
