"""Tier 0 Pillar 7 Mind Organ: `ShadowMirrorAuditOrgan` (`DeliberationProtocol`).

Operates strictly through its capability-scoped `OrganRuntime`
(`memory_read`, `memory_write`, `deliberation`) — NEVER retains a raw `AmityOrchestrator`.

Responsibilities:
- Deterministic falsifier-grounded Shadow Mirror auditing during deliberation or scheduled
  reflection pulses, automatically skipping scheduled pulses when `core.low-token-mode`
  is True or `fatigue >= core.shadow_audit.fatigue_cutoff` (default `0.70`).
- Zero waking prompt bloat on nominal turns (`max_wake_chars = 0`, 100% KV-cache static
  prefix invariance).
- Clean strictly non-PII telemetry (`findings_count`, `high_severity_count`).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

from core.cognitive_organ import (
    DeliberationProtocol,
    OrganContext,
    OrganOutput,
)
from core.shadow_audit import (
    DEFAULT_ARCHIVE_WINDOW,
    DEFAULT_CHATROOM_WINDOW,
    DEFAULT_CHAT_WINDOW,
    DEFAULT_FATIGUE_CUTOFF,
)


class ShadowMirrorAuditOrgan(DeliberationProtocol):
    """Pillar 7 DeliberationProtocol running falsifier-grounded Shadow Mirror Audits."""

    organ_id = "reflective_selfhood"
    organ_type = "deliberation"
    priority = 30
    required_capabilities = ("memory_read", "memory_write", "deliberation")
    low_token_behavior = "skip"
    max_wake_chars = 0

    def __init__(self) -> None:
        super().__init__()
        self._last_metrics: Dict[str, int] = {
            "findings_count": 0,
            "high_severity_count": 0,
        }

    def _is_enabled(self) -> bool:
        rt = self.runtime
        if rt is None:
            return False
        return bool(rt.get_setting("core.shadow_audit.enabled", True))

    def _get_fatigue_cutoff(self) -> float:
        rt = self.runtime
        if rt is None:
            return DEFAULT_FATIGUE_CUTOFF
        raw = rt.get_setting("core.shadow_audit.fatigue_cutoff", DEFAULT_FATIGUE_CUTOFF)
        try:
            return max(0.05, min(1.0, float(DEFAULT_FATIGUE_CUTOFF if raw is None else raw)))
        except (TypeError, ValueError):
            return DEFAULT_FATIGUE_CUTOFF

    def _get_window_limits(self) -> Dict[str, int]:
        rt = self.runtime
        if rt is None:
            return {
                "chat_limit": DEFAULT_CHAT_WINDOW,
                "chatroom_limit": DEFAULT_CHATROOM_WINDOW,
                "archive_limit": DEFAULT_ARCHIVE_WINDOW,
            }

        def _int_setting(key: str, default: int) -> int:
            raw = rt.get_setting(key, default)
            try:
                return max(0, int(default if raw is None else raw))
            except (TypeError, ValueError):
                return default

        return {
            "chat_limit": _int_setting("core.shadow_audit.chat_window", DEFAULT_CHAT_WINDOW),
            "chatroom_limit": _int_setting("core.shadow_audit.chatroom_window", DEFAULT_CHATROOM_WINDOW),
            "archive_limit": _int_setting("core.shadow_audit.archive_window", DEFAULT_ARCHIVE_WINDOW),
        }

    def should_skip_scheduled(self, ctx: OrganContext) -> str:
        """Returns non-empty skip reason if a scheduled Shadow Mirror Audit should be bypassed."""
        rt = self.runtime
        if rt is None or not self._is_enabled():
            return "disabled"
        if bool(ctx.low_token_mode) or rt.get_low_token_mode():
            return "low_token_mode"
        cutoff = self._get_fatigue_cutoff()
        try:
            fat = float(ctx.fatigue_ratio)
        except (TypeError, ValueError):
            fat = 0.0
        if fat >= cutoff:
            return "fatigue_cutoff"
        return ""

    def get_telemetry_summary(self) -> Dict[str, int]:
        """Returns strictly non-PII shadow audit counts."""
        return dict(self._last_metrics)

    def run_scheduled_audit(
        self,
        ctx: OrganContext,
        *,
        persist_drawer: bool = False,
        seed_inquiry: bool = False,
        focus: str = "",
        council_dissents: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Executes a scheduled pulse Shadow Mirror Audit with low-token & fatigue gating."""
        rt = self.runtime
        skip_reason = self.should_skip_scheduled(ctx)
        if skip_reason:
            self._last_metrics = {
                "findings_count": 0,
                "high_severity_count": 0,
            }
            return {
                "agent_id": ctx.agent_id,
                "findings": [],
                "findings_count": 0,
                "high_severity_count": 0,
                "skipped_reason": skip_reason,
                "formatted_report": (
                    f"[Shadow Mirror Audit — SKIPPED ({skip_reason})]\n"
                    f"Agent: {ctx.agent_id} | Fatigue: {float(ctx.fatigue_ratio) * 100:.0f}%"
                ),
            }

        assert rt is not None
        limits = self._get_window_limits()
        result = rt.run_shadow_audit(
            chat_limit=limits["chat_limit"],
            chatroom_limit=limits["chatroom_limit"],
            archive_limit=limits["archive_limit"],
            fatigue_ratio_override=float(ctx.fatigue_ratio),
            low_token_mode=bool(ctx.low_token_mode),
            fatigue_cutoff=self._get_fatigue_cutoff(),
            scheduled=True,
            focus=focus,
            persist_drawer=persist_drawer,
            seed_inquiry=seed_inquiry,
            council_dissents=council_dissents,
        )
        findings_count = int(result.get("findings_count", 0) or 0)
        high_count = int(result.get("high_severity_count", 0) or 0)
        self._last_metrics = {
            "findings_count": findings_count,
            "high_severity_count": high_count,
        }
        return result

    def prepare_deliberation(self, ctx: OrganContext, focus: str, depth: str) -> OrganOutput | str:
        """Surfaces deterministic Shadow Mirror findings on scheduled reflection or explicit audit deliberation."""
        rt = self.runtime
        if rt is None or not self._is_enabled():
            return ""

        is_scheduled = ctx.turn_kind == "pulse"
        if is_scheduled:
            skip_reason = self.should_skip_scheduled(ctx)
            if skip_reason:
                self._last_metrics = {"findings_count": 0, "high_severity_count": 0}
                return ""

        limits = self._get_window_limits()
        res = rt.run_shadow_audit(
            chat_limit=limits["chat_limit"],
            chatroom_limit=limits["chatroom_limit"],
            archive_limit=limits["archive_limit"],
            fatigue_ratio_override=float(ctx.fatigue_ratio),
            low_token_mode=bool(ctx.low_token_mode),
            fatigue_cutoff=self._get_fatigue_cutoff(),
            scheduled=is_scheduled,
            focus=focus,
            persist_drawer=False,
            seed_inquiry=False,
        )
        findings_count = int(res.get("findings_count", 0) or 0)
        high_count = int(res.get("high_severity_count", 0) or 0)
        self._last_metrics = {
            "findings_count": findings_count,
            "high_severity_count": high_count,
        }

        if res.get("skipped_reason"):
            return ""

        focus_low = str(focus or "").strip().lower()
        explicit_audit_focus = any(
            kw in focus_low for kw in ("shadow", "audit", "falsifier", "sycophancy", "honesty", "selfhood")
        )
        if findings_count == 0 and not explicit_audit_focus:
            return ""

        findings = res.get("findings") or []
        if findings:
            top_ids = ", ".join(
                f"{f.get('falsifier_id')}({f.get('severity')})" for f in findings[:3]
            )
            frag = (
                f"[Shadow Mirror Pre-Check: {findings_count} finding(s), {high_count} high — "
                f"{top_ids}. Verify enacted claims before concluding.]"
            )
        else:
            frag = "[Shadow Mirror Pre-Check: 0 deterministic falsifier hits in sampled window.]"

        return OrganOutput(
            turn_priming_fragment=frag,
            telemetry_metrics=dict(self._last_metrics),
        )

    def synthesize_result(self, ctx: OrganContext, outputs: Sequence[Any]) -> OrganOutput:
        metrics = dict(self._last_metrics)
        metrics["deliberation_outputs"] = len(outputs or ())
        return OrganOutput(
            turn_priming_fragment="",
            telemetry_metrics=metrics,
        )
