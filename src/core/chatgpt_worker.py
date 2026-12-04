"""Backward-compatible re-export shim for Tier 0 ChatGptWorker Engram."""
import sys as _sys
from engrams.workers.chatgpt_worker.engram import worker as _impl

_sys.modules[__name__] = _impl
