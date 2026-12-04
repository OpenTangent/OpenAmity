"""Backward-compatible re-export shim for Tier 0 OpenRouterWorker Engram."""
import sys as _sys
from engrams.workers.openrouter_worker.engram import worker as _impl

_sys.modules[__name__] = _impl
