"""Backward-compatible re-export shim for Tier 0 MoltbookTool Engram."""
import sys as _sys
from engrams.tools.moltbook.engram import tool as _impl

_sys.modules[__name__] = _impl
