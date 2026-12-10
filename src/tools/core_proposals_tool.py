"""Thin backward-compatible re-export shim for Tier 0 `core_proposals` CoreProposalTool."""

from engrams.tools.core_proposals.engram.tool import (
    CIP_ALL_ACTIONS,
    CIP_MUTATING_ACTIONS,
    CIP_READ_ACTIONS,
    CORE_PROPOSALS_MANUAL_CONTENT,
    CoreProposalTool,
)

__all__ = [
    "CIP_ALL_ACTIONS",
    "CIP_MUTATING_ACTIONS",
    "CIP_READ_ACTIONS",
    "CORE_PROPOSALS_MANUAL_CONTENT",
    "CoreProposalTool",
]
