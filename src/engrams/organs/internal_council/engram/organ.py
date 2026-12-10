"""Tier 0 Pillar 7 Mind Organ: `CouncilOrgan` (`DeliberationProtocol`).

Operates strictly through its capability-scoped `OrganRuntime`
(`deliberation`, `memory_read`) — NEVER retains a raw `AmityOrchestrator`.

Responsibilities:
- Maintains a bounded in-memory transient dissent digest ring buffer (max 10 per agent)
  feeding directly into Step 11 `ShadowMirrorAudit` via `get_recent_dissents()`.
- Tracks strictly non-PII operational counters (`council_runs`, `total_tokens_spent`,
  `cross_model_runs`, `open_dissents_count`).
- Zero waking prompt bloat on nominal turns (`max_wake_chars = 0`, 100% KV-cache
  static prefix invariance); `prepare_deliberation(...)` only surfaces an open
  dissent reminder when the turn explicitly focuses on council/audit/dissent.
"""

from __future__ import annotations

from collections import deque
import threading
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence

from core.cognitive_organ import (
    DeliberationProtocol,
    OrganContext,
    OrganOutput,
)
from core.internal_council import MAX_DISSENT_RING_SIZE


class CouncilOrgan(DeliberationProtocol):
    """Pillar 7 DeliberationProtocol managing transient Council dissents and telemetry."""

    organ_id = "internal_council"
    organ_type = "deliberation"
    priority = 35
    required_capabilities = ("deliberation", "memory_read")
    low_token_behavior = "skip"
    max_wake_chars = 0

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.RLock()
        self._dissents: Deque[Dict[str, Any]] = deque(maxlen=MAX_DISSENT_RING_SIZE)
        self._council_runs: int = 0
        self._total_tokens_spent: int = 0
        self._cross_model_runs: int = 0

    def record_dissent(self, digest: Mapping[str, Any]) -> None:
        """Appends a compact transient dissent digest into the bounded ring buffer (max 10)."""
        if not isinstance(digest, Mapping):
            return
        entry = {
            "topic": str(digest.get("topic") or "")[:200],
            "summary": str(digest.get("summary") or "")[:300],
            "core_objections": [
                str(o) for o in (digest.get("core_objections") or [])[:5] if str(o or "").strip()
            ],
            "models_used": [
                str(m) for m in (digest.get("models_used") or []) if str(m or "").strip()
            ],
            "severity": str(digest.get("severity") or "medium").strip().lower(),
            "status": str(digest.get("status") or "open").strip().lower(),
            "counter_evidence": str(digest.get("counter_evidence") or "").strip(),
            "timestamp": str(digest.get("timestamp") or ""),
        }
        with self._lock:
            self._dissents.append(entry)

    def record_run(
        self,
        *,
        tokens_spent: int = 0,
        cross_model_used: bool = False,
        dissent_digest: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Records non-PII run counters and optional transient dissent digest."""
        with self._lock:
            self._council_runs += 1
            self._total_tokens_spent += max(0, int(tokens_spent or 0))
            if cross_model_used:
                self._cross_model_runs += 1
        if isinstance(dissent_digest, Mapping):
            self.record_dissent(dissent_digest)

    def get_recent_dissents(self) -> List[Dict[str, Any]]:
        """Returns defensive copies of recent transient Council dissent digests for Step 11 Shadow Audit."""
        with self._lock:
            return [dict(d) for d in self._dissents]

    def update_dissent_status(
        self,
        index: int = -1,
        *,
        status: str = "dismissed",
        counter_evidence: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Updates status/counter_evidence on a buffered transient dissent digest."""
        with self._lock:
            if not self._dissents:
                return None
            items = list(self._dissents)
            try:
                target = items[index]
            except IndexError:
                return None
            target["status"] = str(status or "open").strip().lower()
            if counter_evidence:
                target["counter_evidence"] = str(counter_evidence).strip()
            return dict(target)

    def clear_dissents(self) -> None:
        """Clears the transient in-memory dissent ring buffer."""
        with self._lock:
            self._dissents.clear()

    def get_telemetry_summary(self) -> Dict[str, int]:
        """Returns strictly non-PII operational telemetry counters."""
        with self._lock:
            open_count = sum(
                1 for d in self._dissents if str(d.get("status") or "open").lower() == "open"
            )
            return {
                "council_runs": int(self._council_runs),
                "total_tokens_spent": int(self._total_tokens_spent),
                "cross_model_runs": int(self._cross_model_runs),
                "open_dissents_count": int(open_count),
            }

    def prepare_deliberation(
        self,
        ctx: OrganContext,
        focus: str,
        depth: str,
    ) -> OrganOutput | str:
        """Zero waking bloat on nominal turns; surfaces open dissent reminder only when focusing on council/audit."""
        rt = self.runtime
        if rt is not None and not bool(rt.get_setting("core.deliberation.council_enabled", True)):
            return ""
        if ctx.low_token_mode:
            return ""

        focus_low = str(focus or "").strip().lower()
        explicit_focus = any(
            kw in focus_low for kw in ("council", "audit", "dissent", "falsifier", "shadow", "polyphony")
        )
        if not explicit_focus:
            return ""

        dissents = self.get_recent_dissents()
        if not dissents and rt is not None:
            try:
                dissents = rt.get_council_dissents()
            except Exception:
                dissents = []

        open_dissents = [
            d for d in dissents if str(d.get("status") or "open").strip().lower() == "open"
        ]
        if not open_dissents:
            return ""

        latest = open_dissents[-1]
        topic = str(latest.get("topic") or "recent topic")[:80]
        sev = str(latest.get("severity") or "medium").upper()
        frag = (
            f"[Internal Council Open Dissent Reminder: {len(open_dissents)} open dissent(s); "
            f"latest [{sev}] on '{topic}'. Weigh counter-evidence before overruling.]"
        )
        return OrganOutput(
            turn_priming_fragment=frag,
            telemetry_metrics=self.get_telemetry_summary(),
        )

    def synthesize_result(self, ctx: OrganContext, outputs: Sequence[Any]) -> OrganOutput:
        metrics = self.get_telemetry_summary()
        metrics["deliberation_outputs"] = len(outputs or ())
        return OrganOutput(
            turn_priming_fragment="",
            telemetry_metrics=metrics,
        )
