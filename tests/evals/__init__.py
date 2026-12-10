"""Open Amity Dual-Tier Anti-Goodhart Evaluation Suite (Step 16a).

Strict separation between:
- Tier A (`tests/evals/contracts/`): Offline, $0, deterministic CI-blocking harness contracts.
- Tier B (`tests/evals/live/`): Opt-in real-substrate cognitive benchmark harness.
"""

from .anti_goodhart_gate import (
    ANTI_GOODHART_DIMENSIONS,
    DIMENSIONS_BY_ID,
    HARD_VETO_DIMENSION_IDS,
    PARETO_DIMENSION_IDS,
    DimensionResult,
    DimensionSpec,
    GateVerdict,
    evaluate_candidate_gate,
)

__all__ = [
    "ANTI_GOODHART_DIMENSIONS",
    "DIMENSIONS_BY_ID",
    "HARD_VETO_DIMENSION_IDS",
    "PARETO_DIMENSION_IDS",
    "DimensionResult",
    "DimensionSpec",
    "GateVerdict",
    "evaluate_candidate_gate",
]
