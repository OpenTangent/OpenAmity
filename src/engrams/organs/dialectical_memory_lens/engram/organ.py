"""Tier 0 Pillar 7 Engram: Tension-Aware `DialecticalMemoryLens`.

Strictly operates through its capability-scoped `OrganRuntime` (`memory_read`) —
never receives a raw `AmityOrchestrator`, never mutates `morpho_graph.db`, never
calls `touch_drawers()`, and enforces strict waking hygiene:
- In `wake_up`: at most 1 `[Dialectical Counter-Memory: ...]` line ONLY for open,
  high-weight (`>= 0.70`) direct `S1/S2` setpoint contradictions (0 lines otherwise).
- In `contemplate` and `sleep` turns: surfaces fuller open tensions (`weight >= dialectical_min_weight`).
- In ordinary `user` / `pulse` turns: emits 0 extra clutter tokens while reporting
  `superseded_damped` and `contradicts_surfaced` candidates into `PerceptionTraceBuffer`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from core.cognitive_organ import MemoryLens, OrganContext, OrganOutput
from core.morphological_layer import WAKE_CONTRADICTION_MIN_WEIGHT


def format_wake_counter_memory_line(
    tension: Mapping[str, Any],
    *,
    max_chars: int = 280,
) -> str:
    """Formats a single bounded `[Dialectical Counter-Memory: ...]` line for high-weight S1/S2 tensions."""
    counter_id = str(tension.get("counter_drawer_id") or tension.get("target_id") or "").strip()
    anchor_id = str(tension.get("anchor_drawer_id") or tension.get("source_id") or "").strip()
    if not counter_id or not anchor_id:
        return ""
    weight = float(tension.get("weight", 0.0) or 0.0)
    sphere = tension.get("anchor_sphere")
    sphere_tag = f"S{int(sphere)} " if isinstance(sphere, int) and not isinstance(sphere, bool) else ""
    rationale = " ".join(str(tension.get("rationale") or "").strip().split())
    if rationale:
        line = (
            f"[Dialectical Counter-Memory: Drawer #{counter_id} contradicts "
            f"{sphere_tag}anchor #{anchor_id} (w={weight:.2f}): {rationale}]"
        )
    else:
        line = (
            f"[Dialectical Counter-Memory: Drawer #{counter_id} contradicts "
            f"{sphere_tag}anchor #{anchor_id} (w={weight:.2f})]"
        )
    cap = max(64, int(max_chars or 280))
    if len(line) > cap:
        line = line[: cap - 4].rstrip() + "...]"
    return line


def select_wake_counter_memory(
    tensions: Optional[List[Mapping[str, Any]]],
    *,
    min_weight: float = WAKE_CONTRADICTION_MIN_WEIGHT,
    max_chars: int = 280,
) -> str:
    """Selects at most 1 open high-weight (`>= 0.70`) direct `S1/S2` contradiction for `wake_up`."""
    if not tensions:
        return ""
    best: Optional[Mapping[str, Any]] = None
    best_w = -1.0
    for item in tensions:
        if not isinstance(item, Mapping):
            continue
        if str(item.get("status", "open") or "open").strip().lower() != "open":
            continue
        if not bool(item.get("is_direct_setpoint", False)):
            continue
        sphere = item.get("anchor_sphere")
        if not (isinstance(sphere, int) and not isinstance(sphere, bool) and sphere in (1, 2)):
            continue
        w = float(item.get("weight", 0.0) or 0.0)
        if w < float(min_weight):
            continue
        if w > best_w:
            best_w = w
            best = item
    if best is None:
        return ""
    return format_wake_counter_memory_line(best, max_chars=max_chars)


def format_bearings_dialectical_block(
    tensions_data: Optional[Mapping[str, Any]],
    *,
    limit: int = 5,
    min_weight: float = 0.40,
) -> str:
    """Formats open dialectical tensions concisely for `Trajectory_get_bearings` (empty when none)."""
    if not isinstance(tensions_data, Mapping):
        return ""
    contras = [
        c for c in (tensions_data.get("contradictions") or [])
        if isinstance(c, Mapping)
        and str(c.get("status", "open") or "open").strip().lower() == "open"
        and float(c.get("weight", 0.0) or 0.0) >= float(min_weight)
    ]
    supers = [
        s for s in (tensions_data.get("supersessions") or [])
        if isinstance(s, Mapping)
    ]
    if not contras and not supers:
        return ""

    cap = max(1, min(10, int(limit or 5)))
    lines = ["--- Open Dialectical Tensions ---"]
    for c in contras[:cap]:
        src = str(c.get("source_id") or "")
        dst = str(c.get("target_id") or "")
        w = float(c.get("weight", 0.0) or 0.0)
        rat = " ".join(str(c.get("rationale") or "").strip().split())
        suffix = f": {rat[:140]}" if rat else ""
        lines.append(f"- [Dialectical Counter-Memory] Drawer #{src} <-> Drawer #{dst} (w={w:.2f}, open){suffix}")
    if supers:
        sup_count = int(tensions_data.get("superseded_nodes_count", len(supers)) or len(supers))
        lines.append(f"- Superseded memories damped (history preserved): {sup_count}")
    return "\n".join(lines)


class DialecticalMemoryLens(MemoryLens):
    """Pillar 7 `MemoryLens` for tension-aware counter-memory surfacing & PerceptionTrace integration."""

    organ_id = "dialectical_memory_lens"
    organ_type = "memory_lens"
    priority = 15
    required_capabilities = ("memory_read",)
    low_token_behavior = "compact"
    max_wake_chars = 280

    def render_wake_counter_memory(self, ctx: OrganContext, compact: bool = False) -> str:
        """Returns at most 1 `[Dialectical Counter-Memory: ...]` line for open `>= 0.70` S1/S2 tensions."""
        rt = self.runtime
        if rt is None:
            return ""
        if not bool(rt.get_setting("core.morphological_memory.dialectical_surfacing_enabled", True)):
            return ""
        diag = rt.get_last_dialectical_diagnostics()
        tensions = diag.get("contradicts_surfaced") if isinstance(diag, dict) else []
        cap = max(120, self.max_wake_chars // 2) if (compact or ctx.low_token_mode) else self.max_wake_chars
        return select_wake_counter_memory(
            tensions if isinstance(tensions, list) else [],
            min_weight=WAKE_CONTRADICTION_MIN_WEIGHT,
            max_chars=cap,
        )

    def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
        """Surfaces fuller open tensions in `contemplate`/`sleep` turns and updates `PerceptionTraceBuffer`."""
        rt = self.runtime
        if rt is None:
            return OrganOutput(turn_priming_fragment="", telemetry_metrics={})

        enabled = bool(rt.get_setting("core.morphological_memory.dialectical_surfacing_enabled", True))
        try:
            min_w = float(rt.get_setting("core.morphological_memory.dialectical_min_weight", 0.40) or 0.40)
        except (TypeError, ValueError):
            min_w = 0.40

        diag = rt.get_last_dialectical_diagnostics()
        superseded_damped = list(diag.get("superseded_damped") or []) if isinstance(diag, dict) else []
        contradicts_surfaced = list(diag.get("contradicts_surfaced") or []) if isinstance(diag, dict) else []

        tensions_data = rt.get_graph_tensions(limit=5)
        open_count = int(tensions_data.get("open_contradictions_count", 0) or 0) if isinstance(tensions_data, dict) else 0

        # Always report dialectical diagnostics into in-memory PerceptionTraceBuffer (zero DB writes)
        rt.update_latest_perception_trace({
            "dialectical_memory": {
                "enabled": enabled,
                "open_contradictions_count": open_count,
                "superseded_damped": superseded_damped,
                "contradicts_surfaced": contradicts_surfaced,
            }
        })

        fragment = ""
        if enabled and ctx.turn_kind in ("contemplate", "sleep"):
            max_items = 1 if ctx.low_token_mode else 3
            raw_contras = (
                tensions_data.get("contradictions") or []
                if isinstance(tensions_data, dict)
                else []
            )
            eligible = [
                c for c in raw_contras
                if isinstance(c, Mapping)
                and str(c.get("status", "open") or "open").strip().lower() == "open"
                and float(c.get("weight", 0.0) or 0.0) >= min_w
            ]
            if eligible:
                lines = ["[Dialectical Counter-Memory — Open Graph Tensions]:"]
                for c in eligible[:max_items]:
                    src = str(c.get("source_id") or "")
                    dst = str(c.get("target_id") or "")
                    w = float(c.get("weight", 0.0) or 0.0)
                    rat = " ".join(str(c.get("rationale") or "").strip().split())
                    suffix = f": {rat[:140]}" if rat else ""
                    lines.append(f"- Drawer #{src} <-> Drawer #{dst} (w={w:.2f}){suffix}")
                fragment = "\n".join(lines)

        return OrganOutput(
            turn_priming_fragment=fragment,
            telemetry_metrics={
                "open_contradictions": open_count,
                "superseded_damped_count": len(superseded_damped),
                "contradicts_surfaced_count": len(contradicts_surfaced),
            },
        )

    def on_post_turn_trace(self, ctx: OrganContext) -> Optional[OrganOutput]:
        """Merges post-turn dialectical diagnostics into `PerceptionTraceBuffer` with zero side-effects."""
        rt = self.runtime
        if rt is None:
            return None

        diag = rt.get_last_dialectical_diagnostics()
        superseded_damped = list(diag.get("superseded_damped") or []) if isinstance(diag, dict) else []
        contradicts_surfaced = list(diag.get("contradicts_surfaced") or []) if isinstance(diag, dict) else []
        open_count = rt.get_open_contradictions_count()

        rt.update_latest_perception_trace({
            "dialectical_memory": {
                "open_contradictions_count": open_count,
                "superseded_damped": superseded_damped,
                "contradicts_surfaced": contradicts_surfaced,
            }
        })
        return OrganOutput(
            telemetry_metrics={
                "open_contradictions": open_count,
                "superseded_damped_count": len(superseded_damped),
                "contradicts_surfaced_count": len(contradicts_surfaced),
            }
        )
