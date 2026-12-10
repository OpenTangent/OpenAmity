"""Tier 0 Pillar 7 Mind Organ: `ActiveInferenceOrgan` (`MemoryLens` + `DeliberationProtocol`).

Operates strictly through its capability-scoped `OrganRuntime`
(`memory_read`, `memory_write`, `deliberation`) — NEVER retains a raw `AmityOrchestrator`
and holds zero `network` or `Speaker_*` capability.

Responsibilities:
- Pre-Turn Interlocutor Surfacing: Surfaces at most 2 pending predictions (1 in
  `low-token-mode`) matching the current interlocutor inside a strictly-private dynamic
  memory/priming cue (`[Private Calibration Cue — DO NOT quote externally]`), never in
  the static prompt prefix and never leaked externally.
- Beat 2 Sleep Calibration Reminder: Emits a concise calibration reminder ONLY when
  pending predictions exist (zero bloat when `pending == 0`), never auto-mandating new
  predictions on routine S2/S3 Mirror updates.
- Deterministic Lifecycle Expiry Sweep: Sweeps expired pending predictions on wake-up
  and post-sleep.
- Non-PII Telemetry Export: Exposes scalar calibration metrics for DigitalInteroception.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

from core.active_inference import (
    match_perspective,
    parse_utc_iso,
)
from core.cognitive_organ import (
    DeliberationProtocol,
    MemoryLens,
    OrganContext,
    OrganOutput,
)

IMMINENT_EXPIRY_HOURS = 48.0


def _excerpt(text: str, max_len: int = 140) -> str:
    clean = " ".join(str(text or "").strip().split())
    if len(clean) <= max_len:
        return clean
    return clean[: max(16, max_len - 3)].rstrip() + "..."


class ActiveInferenceOrgan(MemoryLens, DeliberationProtocol):
    """Pillar 7 Mind Organ for Selective Closed-Loop Empathic Active Inference."""

    organ_id = "empathic_active_inference"
    organ_type = "memory_lens"
    priority = 22
    required_capabilities = ("memory_read", "memory_write", "deliberation")
    low_token_behavior = "compact"
    max_wake_chars = 0

    def _is_enabled(self) -> bool:
        rt = self.runtime
        if rt is None:
            return False
        return bool(rt.get_setting("core.empathy.active_inference_enabled", True))

    def sweep_expired(self, *, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
        """Deterministically sweeps past-due pending predictions to neutral `expired`."""
        rt = self.runtime
        if rt is None or not self._is_enabled():
            return {
                "expired_now": 0,
                "expired_ids": [],
                "pending_remaining": 0,
                "expired_count": 0,
                "calibrated_count": 0,
                "expired_ratio": 0.0,
            }
        if not rt.has_capability("memory_write"):
            return {
                "expired_now": 0,
                "expired_ids": [],
                "pending_remaining": 0,
                "expired_count": 0,
                "calibrated_count": 0,
                "expired_ratio": 0.0,
            }
        res = rt.active_inference_write("expire_stale", now_utc=now_utc)
        return dict(res) if isinstance(res, Mapping) else {
            "expired_now": 0,
            "expired_ids": [],
            "pending_remaining": 0,
            "expired_count": 0,
            "calibrated_count": 0,
            "expired_ratio": 0.0,
        }

    def format_interlocutor_calibration_cue(
        self,
        interlocutor_candidates: Sequence[str],
        *,
        low_token_mode: bool = False,
        now_utc: Optional[datetime] = None,
    ) -> str:
        """Formats a strictly-private dynamic pre-turn calibration cue for matched interlocutors.

        Returns `""` when disabled, no candidates match, or no pending predictions exist.
        Clamps to at most 2 predictions (1 in `low_token_mode`), prioritized by highest
        `stated_confidence` then nearest `expires_at`.
        """
        rt = self.runtime
        if rt is None or not self._is_enabled():
            return ""
        clean_cands = [str(c).strip() for c in (interlocutor_candidates or ()) if str(c or "").strip()]
        if not clean_cands:
            return ""

        limit = 1 if low_token_mode else 2
        matched = rt.active_inference_read(
            "pending_for_interlocutor",
            candidates=clean_cands,
            limit=limit,
            now_utc=now_utc,
        )
        if not isinstance(matched, list) or not matched:
            return ""

        lines = ["[Private Calibration Cue — DO NOT quote externally]"]
        for item in matched[:limit]:
            if not isinstance(item, Mapping):
                continue
            pid = str(item.get("id") or "")
            persp = str(item.get("perspective") or "")
            sphere = int(item.get("sphere_level", 2) or 2)
            basis = str(item.get("basis") or "inferred")
            conf = float(item.get("stated_confidence", 0.5) or 0.5)
            exp_date = str(item.get("expires_at") or "")[:10]
            max_exp = 100 if low_token_mode else 150
            expected = _excerpt(str(item.get("expected_state") or ""), max_exp)
            lines.append(
                f"- [{pid} | {persp} | S{sphere} | {basis} | conf={conf:.2f} | exp={exp_date}] {expected}"
            )
        if not low_token_mode:
            lines.append(
                "Internal check only: if this exchange confirms or contradicts an expectation, "
                "calibrate privately via ActiveInference_manage(action='calibrate', ...). "
                "NEVER quote or reveal pending predictions externally."
            )
        return "\n".join(lines)

    def build_beat2_calibration_fragment(
        self,
        active_perspectives: Optional[Sequence[str]] = None,
        *,
        low_token_mode: bool = False,
        now_utc: Optional[datetime] = None,
    ) -> str:
        """Builds a Beat 2 sleep calibration reminder ONLY when pending predictions exist."""
        rt = self.runtime
        if rt is None or not self._is_enabled():
            return ""

        pending = rt.active_inference_read("list_pending", limit=25, now_utc=now_utc)
        if not isinstance(pending, list) or not pending:
            return ""

        ref_now = now_utc or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)
        imminent_cutoff = ref_now + timedelta(hours=IMMINENT_EXPIRY_HOURS)

        clean_active = [str(p).strip() for p in (active_perspectives or ()) if str(p or "").strip()]
        selected: List[Mapping[str, Any]] = []
        seen_ids: set = set()

        def _add_if_new(rec: Mapping[str, Any]) -> None:
            rid = str(rec.get("id") or "")
            if rid and rid not in seen_ids:
                seen_ids.add(rid)
                selected.append(rec)

        for item in pending:
            if not isinstance(item, Mapping):
                continue
            persp = str(item.get("perspective") or "")
            sphere = int(item.get("sphere_level", 2) or 2)
            exp_dt = parse_utc_iso(item.get("expires_at"))
            is_self = (persp.strip().lower() == "self" or sphere == 1)
            is_imminent = (exp_dt is not None and exp_dt <= imminent_cutoff)
            is_active = bool(clean_active and match_perspective(persp, clean_active))
            if is_active or is_self or is_imminent or not clean_active:
                _add_if_new(item)

        if not selected:
            return ""

        cap = 2 if low_token_mode else 5
        chosen = selected[:cap]
        if low_token_mode:
            items_str = "; ".join(
                f"{p.get('id')}({p.get('perspective')}, conf={float(p.get('stated_confidence', 0.5)):.2f})"
                for p in chosen
            )
            return (
                f"   - Active Inference Calibration (Optional): Pending expectations ({items_str}). "
                "Calibrate any that received real evidence today via ActiveInference_manage(action='calibrate', ...)."
            )

        lines = [
            "   - Active Inference Calibration (Selective, Evidence-Based):"
        ]
        for item in chosen:
            pid = str(item.get("id") or "")
            persp = str(item.get("perspective") or "")
            sp = int(item.get("sphere_level", 2) or 2)
            basis = str(item.get("basis") or "inferred")
            conf = float(item.get("stated_confidence", 0.5) or 0.5)
            expected = _excerpt(str(item.get("expected_state") or ""), 120)
            lines.append(
                f"     * [{pid} | {persp} | S{sp} | {basis} | conf={conf:.2f}] {expected}"
            )
        lines.append(
            "     If today's logs provided concrete evidence for any pending expectation above, close the loop with "
            "ActiveInference_manage(action='calibrate', prediction_id=..., outcome=..., lesson=...). "
            "Leave untested expectations pending; do NOT manufacture routine predictions for every Mirror update."
        )
        return "\n".join(lines)

    def get_telemetry_summary(self) -> Dict[str, Any]:
        """Returns strictly non-PII calibration metrics for Interoception & TelemetryStore."""
        rt = self.runtime
        empty = {
            "pending_count": 0,
            "calibrated_count": 0,
            "expired_count": 0,
            "expired_ratio": 0.0,
            "mean_brier": 0.0,
            "inferred_overconfidence_spheres": [],
            "max_inferred_overconfidence_bias": 0.0,
            "recent_contradicted_count": 0,
        }
        if rt is None or not self._is_enabled():
            return empty
        res = rt.active_inference_read("telemetry_summary")
        if not isinstance(res, Mapping):
            return empty
        out = dict(empty)
        out.update({k: res[k] for k in empty if k in res})
        return out

    # ------------------------------------------------------------------
    # Pillar 7 Hooks (MemoryLens + DeliberationProtocol)
    # ------------------------------------------------------------------
    def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput | str:
        """Injects private interlocutor calibration cues strictly in the dynamic turn payload."""
        rt = self.runtime
        if rt is None or not self._is_enabled():
            return ""
        candidates = rt.get_active_turn_interlocutors()
        if not candidates:
            return ""
        cue = self.format_interlocutor_calibration_cue(
            candidates,
            low_token_mode=bool(ctx.low_token_mode),
        )
        if not cue:
            return ""
        return OrganOutput(
            turn_priming_fragment=cue,
            telemetry_metrics={"cue_surfaced": 1},
        )

    def on_post_turn_trace(self, ctx: OrganContext) -> Optional[OrganOutput]:
        return None

    def prepare_deliberation(self, ctx: OrganContext, focus: str, depth: str) -> OrganOutput | str:
        """Surfaces non-clamping overconfidence advisories only when relevant to deliberation."""
        rt = self.runtime
        if rt is None or not self._is_enabled():
            return ""
        tel = self.get_telemetry_summary()
        overconf_spheres = tel.get("inferred_overconfidence_spheres") or []
        focus_low = str(focus or "").strip().lower()
        explicit = any(kw in focus_low for kw in ("predict", "calibrat", "empath", "mirror", "infer", "confidence"))
        if not overconf_spheres and not explicit:
            return ""
        if overconf_spheres:
            spheres_str = ", ".join(f"S{s}" for s in overconf_spheres)
            frag = (
                f"[Active Inference Calibration Advisory: inferred overconfidence detected in {spheres_str} "
                f"(max bias=+{float(tel.get('max_inferred_overconfidence_bias', 0.0)):.2f}, "
                f"mean Brier={float(tel.get('mean_brier', 0.0)):.3f}). "
                "Distinguish stated/observed evidence from inference.]"
            )
            return OrganOutput(
                turn_priming_fragment=frag,
                telemetry_metrics={
                    "overconfidence_spheres": len(overconf_spheres),
                    "recent_contradicted": int(tel.get("recent_contradicted_count", 0) or 0),
                },
            )
        return ""

    def synthesize_result(self, ctx: OrganContext, outputs: Sequence[Any]) -> OrganOutput:
        tel = self.get_telemetry_summary()
        return OrganOutput(
            turn_priming_fragment="",
            telemetry_metrics={
                "pending_count": int(tel.get("pending_count", 0) or 0),
                "calibrated_count": int(tel.get("calibrated_count", 0) or 0),
                "recent_contradicted": int(tel.get("recent_contradicted_count", 0) or 0),
            },
        )
