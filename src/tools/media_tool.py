"""Backward-compatible re-export shim for Tier 0 MediaSkill Engram."""
import sys as _sys
from engrams.tools.media.engram import tool as _impl

_sys.modules[__name__] = _impl
