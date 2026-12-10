"""Tier 0 Pillar 7 Mind Organ: `InquiryOrgan` (`MemoryLens` + `DeliberationProtocol`).

Operates strictly through its capability-scoped `OrganRuntime`
(`memory_read`, `memory_write`, `deliberation`) — never receives a raw `AmityOrchestrator`.

Responsibilities:
- Bounded Setpoints: Registers active inquiries with `linked_drawers` into
  `MorphologicalMemoryLayer` under `inquiry:<id>` at a contemplative weight ceiling
  `min(SPHERE_COUPLING_WEIGHTS[sphere], setpoint_weight_cap)` (`<= 0.30`), capped to
  top `2` active inquiries under `core.low-token-mode`.
- Routine Pulse Anchor: Selects at most 1 least-recently-surfaced active inquiry on
  low-fatigue (`< 0.50`) `"Scheduled routine"` pulses when `low-token-mode` is False
  and `core.inquiry.pulse_anchor_enabled` is True.
- Telemetry Export: Exposes strictly non-PII counts (`active_count`, `germinating_count`,
  `ethics_open_count`, `stalled_count`, `falsifier_hit_count`) for `DigitalInteroceptionOrgan`.
- KV-Cache Invariance: Never emits text into the static prompt prefix; emits 0 clutter
  tokens on ordinary waking user turns.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from core.cognitive_organ import (
    DeliberationProtocol,
    MemoryLens,
    OrganContext,
    OrganOutput,
)
from core.inquiry_ledger import DEFAULT_MAX_ACTIVE, DEFAULT_SETPOINT_WEIGHT_CAP
from core.morphological_layer import SPHERE_COUPLING_WEIGHTS

HARD_SETPOINT_WEIGHT_CEILING = 0.30
LOW_TOKEN_MAX_SETPOINTS = 2


def compute_inquiry_setpoint_weight(
    sphere_level: int,
    weight_cap: float = DEFAULT_SETPOINT_WEIGHT_CAP,
) -> float:
    """Computes bounded contemplative coupling weight `min(SPHERE_COUPLING_WEIGHTS[sphere], cap)` <= 0.30."""
    try:
        cap = float(weight_cap if weight_cap is not None else DEFAULT_SETPOINT_WEIGHT_CAP)
    except (TypeError, ValueError):
        cap = DEFAULT_SETPOINT_WEIGHT_CAP
    eff_cap = max(0.05, min(HARD_SETPOINT_WEIGHT_CEILING, cap))
    try:
        lvl = max(1, min(10, int(sphere_level)))
    except (TypeError, ValueError):
        lvl = 1
    base = float(SPHERE_COUPLING_WEIGHTS.get(lvl, HARD_SETPOINT_WEIGHT_CEILING))
    return round(min(base, eff_cap), 4)


def format_pulse_inquiry_anchor(inquiry: Mapping[str, Any], *, max_chars: int = 280) -> str:
    """Formats a single bounded `[Aporetic Inquiry Anchor ...]` line for dynamic routine pulses."""
    inq_id = str(inquiry.get("id") or "").strip()
    question = " ".join(str(inquiry.get("question") or "").strip().split())
    if not inq_id or not question:
        return ""
    domain = str(inquiry.get("domain") or "self").strip()
    sphere = int(inquiry.get("sphere_level", 1) or 1)
    q_budget = max(48, int(max_chars or 280) - 140)
    if len(question) > q_budget:
        question = question[: q_budget - 3].rstrip() + "..."
    return (
        f"[Aporetic Inquiry Anchor ({inq_id} | S{sphere} | {domain}): "
        f"{question} — hold in mind if lived evidence or a falsifier arises; "
        "remain silent on routine checks if unneeded.]"
    )


def format_bearings_inquiries_block(
    inquiries: Sequence[Mapping[str, Any]],
    *,
    ethics_open_count: int = 0,
    limit: int = 3,
) -> str:
    """Formats a concise read-only inquiry summary for `Trajectory_get_bearings` (empty when none)."""
    active = [i for i in (inquiries or []) if isinstance(i, Mapping) and i.get("id") and i.get("question")]
    if not active:
        return ""
    cap = max(1, min(6, int(limit or 3)))
    eth_suffix = f" (including {ethics_open_count} open ethical case(s))" if ethics_open_count > 0 else ""
    lines = [
        "--- Living Inquiries (Aporetic Ledger) ---",
        f"Active living questions: {len(active)}{eth_suffix}",
    ]
    for item in active[:cap]:
        iid = str(item.get("id") or "")
        sp = int(item.get("sphere_level", 1) or 1)
        dom = str(item.get("domain") or "self")
        st = str(item.get("status") or "active")
        q = " ".join(str(item.get("question") or "").strip().split())
        if len(q) > 140:
            q = q[:137].rstrip() + "..."
        lines.append(f"- [{iid} | S{sp} | {dom} | {st}] {q}")
    return "\n".join(lines)


class InquiryOrgan(MemoryLens, DeliberationProtocol):
    """Pillar 7 Mind Organ uniting Aporetic Inquiry setpoints, pulse anchoring, and deliberation."""

    organ_id = "aporetic_inquiry"
    organ_type = "deliberation"
    priority = 25
    required_capabilities = ("memory_read", "memory_write", "deliberation")
    low_token_behavior = "compact"
    max_wake_chars = 320

    def on_mount(self, runtime) -> None:
        super().on_mount(runtime)
        try:
            self.sync_setpoints(low_token_mode=runtime.get_low_token_mode())
        except Exception:
            pass

    def _is_enabled(self) -> bool:
        rt = self.runtime
        if rt is None:
            return False
        return bool(rt.get_setting("core.inquiry.enabled", True))

    def _get_weight_cap(self) -> float:
        rt = self.runtime
        if rt is None:
            return HARD_SETPOINT_WEIGHT_CEILING
        raw = rt.get_setting("core.inquiry.setpoint_weight_cap", DEFAULT_SETPOINT_WEIGHT_CAP)
        try:
            val = float(DEFAULT_SETPOINT_WEIGHT_CAP if raw is None else raw)
        except (TypeError, ValueError):
            val = DEFAULT_SETPOINT_WEIGHT_CAP
        return max(0.05, min(HARD_SETPOINT_WEIGHT_CEILING, val))

    def _get_max_active(self) -> int:
        rt = self.runtime
        if rt is None:
            return DEFAULT_MAX_ACTIVE
        raw = rt.get_setting("core.inquiry.max_active", DEFAULT_MAX_ACTIVE)
        try:
            return max(1, int(DEFAULT_MAX_ACTIVE if raw is None else raw))
        except (TypeError, ValueError):
            return DEFAULT_MAX_ACTIVE

    def sync_setpoints(self, *, low_token_mode: Optional[bool] = None) -> Dict[str, float]:
        """Registers active inquiries with `linked_drawers` into MorphologicalMemoryLayer under `inquiry:<id>`."""
        rt = self.runtime
        if rt is None:
            return {}
        if not self._is_enabled():
            if rt.has_capability("memory_write"):
                rt.sync_inquiry_setpoints({})
            return {}

        ltm = rt.get_low_token_mode() if low_token_mode is None else bool(low_token_mode)
        cap_count = LOW_TOKEN_MAX_SETPOINTS if ltm else self._get_max_active()
        weight_cap = self._get_weight_cap()

        anchors = rt.get_active_inquiry_anchors(limit=max(cap_count, self._get_max_active()))
        setpoints: Dict[str, Tuple[List[str], float]] = {}
        for inq in anchors:
            if len(setpoints) >= cap_count:
                break
            drawers = [str(d).strip() for d in (inq.get("linked_drawers") or []) if str(d or "").strip()]
            if not drawers:
                continue
            goal_key = f"inquiry:{inq['id']}"
            weight = compute_inquiry_setpoint_weight(inq.get("sphere_level", 1), weight_cap)
            setpoints[goal_key] = (drawers, weight)

        if rt.has_capability("memory_write"):
            return rt.sync_inquiry_setpoints(setpoints)
        return {k: v[1] for k, v in setpoints.items()}

    def select_pulse_anchor(
        self,
        *,
        fatigue_ratio: float,
        low_token_mode: bool,
        pulse_category: str = "Scheduled routine",
        mark_surfaced: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Selects at most 1 least-recently-surfaced active inquiry for a low-fatigue routine pulse."""
        rt = self.runtime
        if rt is None or not self._is_enabled():
            return None
        if not bool(rt.get_setting("core.inquiry.pulse_anchor_enabled", True)):
            return None
        if low_token_mode:
            return None
        if str(pulse_category or "") != "Scheduled routine":
            return None
        try:
            fat = float(fatigue_ratio)
        except (TypeError, ValueError):
            return None
        if fat >= 0.50:
            return None

        anchors = rt.get_active_inquiry_anchors(limit=1)
        if not anchors:
            return None
        chosen = anchors[0]
        anchor_text = format_pulse_inquiry_anchor(chosen)
        if not anchor_text:
            return None
        if mark_surfaced and rt.has_capability("memory_write"):
            rt.mark_inquiry_surfaced(chosen["id"])
        return {
            "inquiry": chosen,
            "anchor_text": anchor_text,
        }

    def get_telemetry_summary(self, stalled_days_or_cycles: int = 7) -> Dict[str, int]:
        """Returns non-PII aggregate inquiry counts for `DigitalInteroceptionOrgan`."""
        rt = self.runtime
        if rt is None or not self._is_enabled():
            return {
                "active_count": 0,
                "germinating_count": 0,
                "ethics_open_count": 0,
                "stalled_count": 0,
                "falsifier_hit_count": 0,
            }
        return rt.get_inquiry_telemetry_summary(stalled_days_or_cycles=stalled_days_or_cycles)

    def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
        """Zero-clutter pre-turn lens hook; reports non-PII metrics only."""
        metrics = self.get_telemetry_summary()
        return OrganOutput(
            turn_priming_fragment="",
            telemetry_metrics=metrics,
        )

    def on_post_turn_trace(self, ctx: OrganContext) -> Optional[OrganOutput]:
        """Refreshes bounded inquiry setpoints and returns non-PII counts."""
        if not self._is_enabled():
            return None
        try:
            self.sync_setpoints(low_token_mode=ctx.low_token_mode)
        except Exception:
            pass
        return OrganOutput(telemetry_metrics=self.get_telemetry_summary())

    def prepare_deliberation(self, ctx: OrganContext, focus: str, depth: str) -> OrganOutput | str:
        """Surfaces relevant active inquiry theses & falsifiers during contemplative turns."""
        rt = self.runtime
        if rt is None or not self._is_enabled():
            return ""
        anchors = rt.get_active_inquiry_anchors(limit=6)
        if not anchors:
            return ""

        focus_norm = str(focus or "").strip().lower()
        selected = None
        if focus_norm:
            for item in anchors:
                if (
                    focus_norm in str(item.get("id", "")).lower()
                    or focus_norm in str(item.get("question", "")).lower()
                    or focus_norm in str(item.get("domain", "")).lower()
                ):
                    selected = item
                    break
        if selected is None:
            selected = anchors[0]

        theses = selected.get("working_theses") or []
        falsifiers = selected.get("falsifiers") or []
        t_str = f" | Thesis: {theses[0].get('claim', '')[:120]}" if theses else ""
        f_str = f" | Falsifier: {falsifiers[0][:120]}" if falsifiers else ""
        frag = (
            f"[Aporetic Deliberation ({selected['id']} | S{selected['sphere_level']} | "
            f"{selected['domain']}): {selected['question'][:160]}{t_str}{f_str}]"
        )
        return OrganOutput(
            turn_priming_fragment=frag,
            telemetry_metrics=self.get_telemetry_summary(),
        )

    def synthesize_result(self, ctx: OrganContext, outputs: Sequence[Any]) -> OrganOutput:
        return OrganOutput(
            turn_priming_fragment="",
            telemetry_metrics={"deliberation_outputs": len(outputs or ())},
        )
