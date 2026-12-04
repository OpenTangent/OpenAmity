"""Backward-compatible re-export shim for Tier 0 DeepSeekWorker Engram."""
import sys as _sys
from engrams.workers.deepseek_worker.engram import worker as _impl

_sys.modules[__name__] = _impl
