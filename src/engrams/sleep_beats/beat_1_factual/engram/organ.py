"""Tier 0 Pillar 7 ConsolidationBeat: Beat 1 — Factual & Episodic Epoch."""

from __future__ import annotations

from typing import Any, Optional

from core.cognitive_organ import ConsolidationBeat, OrganOutput


class FactualConsolidationBeat(ConsolidationBeat):
    """Distills objective facts, completed Trajectory milestones, and STM pruning."""

    organ_id = "beat_1_factual"
    organ_type = "consolidation_beat"
    priority = 10
    beat_order = 1
    required_capabilities = ("memory_read", "memory_write")
    low_token_behavior = "full"

    def should_run(self, ctx: Any) -> bool:
        return True

    def build_beat_prompt(self, ctx: Any) -> str:
        low_token = bool(getattr(ctx, "low_token_mode", False))
        if low_token:
            return (
                "1. Beat 1 — Factual & Episodic Epoch (Compact): Commit essential objective facts "
                "and completed milestones via MemPalace_add_memory, update Trajectory goal/task "
                "statuses, and prune obsolete short-term memories. "
                "Check whether active short-term goals have an upcoming pulse scheduled; if none exists, "
                "plant one waking work pulse via sleep-exempt PulseTool_add_pulse(goal_id=...) or move "
                "blocked goals to 'waiting'/'parked'."
            )
        return (
            "1. Beat 1 — Factual & Episodic Epoch: Review the lived events of this session, "
            "commit objective facts and milestones via MemPalace_add_memory, update goal/task "
            "statuses in Trajectory, and prune obsolete short-term memories. "
            "Check whether active short-term goals have an upcoming pulse scheduled; if none exists, "
            "plant one waking work pulse via sleep-exempt PulseTool_add_pulse(goal_id=...) or move "
            "blocked goals to 'waiting'/'parked'."
        )

    def on_beat_complete(self, ctx: Any, summary: str) -> Optional[OrganOutput]:
        completed = getattr(ctx, "completed_beats", None)
        if isinstance(completed, list) and self.organ_id not in completed:
            completed.append(self.organ_id)
        return OrganOutput(
            telemetry_metrics={
                "beat_order": self.beat_order,
                "completed": 1,
            }
        )
