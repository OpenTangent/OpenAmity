"""Thin backward-compatible re-export shim for Tier 0 `forge` ForgeTool."""

from engrams.tools.forge.engram.tool import (
    ENGRAM_FORGE_MANUAL_CONTENT,
    FORGE_ALL_ACTIONS,
    FORGE_MUTATING_ACTIONS,
    FORGE_READ_ACTIONS,
    ForgeTool,
)

__all__ = [
    "ENGRAM_FORGE_MANUAL_CONTENT",
    "FORGE_ALL_ACTIONS",
    "FORGE_MUTATING_ACTIONS",
    "FORGE_READ_ACTIONS",
    "ForgeTool",
]
