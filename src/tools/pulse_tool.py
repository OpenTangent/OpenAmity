"""Backward-compatible re-export shim for Tier 0 PulseTool Engram."""
import sys as _sys
from engrams.tools.pulse.engram import tool as _impl

_sys.modules[__name__] = _impl
