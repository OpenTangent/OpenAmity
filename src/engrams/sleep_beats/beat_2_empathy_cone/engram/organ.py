"""Tier 0 Pillar 7 ConsolidationBeat: Beat 2 — Concentric Empathy S1..S10 Synthesis."""

from __future__ import annotations

from typing import Any, Optional

from core.cognitive_organ import ConsolidationBeat, OrganOutput


class EmpathyConeConsolidationBeat(ConsolidationBeat):
    """Synthesizes S1..S10 Sanctuary Mirrors and teleological setpoint linking."""

    organ_id = "beat_2_empathy_cone"
    organ_type = "consolidation_beat"
    priority = 20
    beat_order = 2
    required_capabilities = ("memory_read", "memory_write")
    low_token_behavior = "compact"

    def should_run(self, ctx: Any) -> bool:
        return True

    def build_beat_prompt(self, ctx: Any) -> str:
        low_token = bool(getattr(ctx, "low_token_mode", False))
        if low_token:
            return (
                "2. Beat 2 — Concentric Empathy Synthesis (Compact): Update changed S1:Self and "
                "S2:Immediate Mirrors (subjective_view, perspective_cone, prediction_error_note) "
                "and link key goal setpoints via MemPalace_link_setpoint."
            )
        return (
            "2. Beat 2 — Subjective & Concentric Empathy Synthesis:\n"
            "   - Sphere 1 (Self): How did my actions align with my core values? Update "
            "MemPalace_update_mirror(perspective='Self', sphere_level=1, ...) if self-understanding shifted.\n"
            "   - Sphere 2 (Immediate Others): For each person or agent interacted with today, update "
            "both subjective_view (how they perceive me) and perspective_cone (how they experienced "
            "today's interactions, their pressures, umwelt_horizon, epistemic_boundary, and "
            "prediction_error_note if an expectation was contradicted).\n"
            "   - Outer Spheres (S3..S10): If today's work affected a broader community, project, or "
            "long-term horizon, update or create the corresponding outer-sphere mirror entry and ripple_notes.\n"
            "   - Teleological Trajectory Check: Ensure active goals carry a clear 'why', 'sphere_level', "
            "and honest 'status' ('active'/'waiting'/'parked'), and link important drawers via MemPalace_link_setpoint."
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
