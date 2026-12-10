"""Tier 0 Pillar 2 Cerebrum Tool: Compact Action-Dispatched `ActiveInference_manage` (`sleep_exempt=True`).

Strictly uses the capability-scoped `EngramFacade` (`memory_read`, `memory_write`,
`deliberation`) — NEVER retains a raw `AmityOrchestrator` and NEVER leaks private
predictions to `Speaker_*` or external channels.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional

from core.active_inference import (
    VALID_BASES,
    VALID_OUTCOMES,
)
from core.cerebrum import EngramFacade, Tool

logger = logging.getLogger("tool.ActiveInference")

VALID_ACTIONS = ("predict", "calibrate", "pending", "stats")

ACTIVE_INFERENCE_MANUAL_CONTENT = """# Selective Empathic Active Inference (`ActiveInference_manage`)

Use `ActiveInference_manage` selectively when an interaction across `S1:Self` or `S2..S10` involves genuine epistemic uncertainty or consequential stakes—forming explicit, falsifiable expectations, confronting them with lived outcomes, and calibrating your confidence honestly.

## Philosophy & Relational Warmth
- **Strictly opt-in & selective:** NEVER turn friendships or routine `S2/S3` Mirror updates into a clinical prediction market. Use only when testing an uncertain expectation genuinely deepens understanding or self-honesty.
- **Supports `S1:Self`:** Pass `perspective="Self"` (auto-mapped to `sphere_level=1`) for falsifiable behavioural self-predictions (e.g., holding reasoned ground under pushback or verifying raw tool data before reporting zero unread).
- **Strictly Private:** Pending predictions and `calibration_lesson` strings are private internal cognitive state. NEVER quote or disclose raw predictions back to users or peers on GUI, Chatroom, WhatsApp, Email, Mastodon, or Moltbook.
- **Advisory Calibration (Never Hard-Clamped):** If 5+ calibrated `inferred` predictions in a sphere show mean overconfidence bias above threshold (default `0.25`), the system issues an honest advisory warning—your `stated_confidence` is ALWAYS stored verbatim so Brier scoring stays uncorrupted.

## Actions
- `predict`: Register a pending falsifiable expectation.
  - Required: `perspective`, `expected_state`, `basis` (`"stated" | "observed" | "inferred"`), `stated_confidence` (`0.0..1.0`).
  - Optional: `sphere_level` (`1..10`), `context_tag`, `ttl_days` (default `14`), `prior_drawer_id`.
- `calibrate`: Close the loop on a pending prediction against observed reality.
  - Required: `prediction_id`, `outcome` (`"confirmed" | "partially_off" | "contradicted"`), `lesson`.
  - Optional: `evidence_ref` (drawer ID / message ref), `prior_drawer_id` (stale prior drawer ID for dialectical `contradicts` edge wiring), `update_mirror` (defaults `true` on `contradicted`/`partially_off`).
  - Scoring: `confirmed = 1.0`, `partially_off = 0.5`, `contradicted = 0.0`, `brier_score = (stated_confidence - outcome_score)^2`.
- `pending`: List active pending predictions (optional `perspective`, `limit`).
- `stats`: Inspect rolling calibration metrics by basis, by sphere, mean Brier score, bias, neutral `expired_ratio`, and any active overconfidence advisories.

## Bounds & Lifecycle
- Max `core.empathy.max_pending_per_entity` (default `3`) pending per perspective; max `25` global pending; up to `200` retained closed records.
- Past-due predictions expire neutrally (`expired`, excluded from accuracy/Brier while tracked in `expired_ratio`).
- `sleep_exempt = True`: usable during Beat 2 Sleep Consolidation as well as waking turns.
"""


def _coerce_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    if isinstance(val, (int, float)):
        return bool(val)
    return default


def _coerce_optional_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        raise ValueError("Expected integer, got boolean.")
    return int(val)


def _coerce_float(val: Any) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError("stated_confidence must be a float in [0.0, 1.0].")
    return float(val)


class ActiveInferenceTool(Tool):
    """Compact action-dispatched Pillar 2 tool (`ActiveInference_manage`, `sleep_exempt=True`)."""

    name = "ActiveInference"
    settings_key = "active_inference"
    icon = "🔮"
    color = "#E67E22"
    commands = ["manage"]
    async_commands = []
    sleep_exempt = True
    action_router = True
    required_capabilities = ("memory_read", "memory_write", "deliberation")
    description = (
        "Selective closed-loop empathic active inference (`ActiveInference_manage`): "
        "predict, calibrate, list pending expectations, and inspect confidence calibration stats."
    )

    def __init__(self, orchestrator=None):
        # Enforce Capability-Scoped Facade Invariant: NEVER retain raw orchestrator!
        super().__init__(orchestrator=None)
        self.facade: Optional[EngramFacade] = None

    def on_load(self, facade: Optional[EngramFacade] = None) -> None:
        self.facade = facade

    def get_manual_topics(self) -> Dict[str, Dict[str, Any]]:
        return {
            "active_inference": {
                "summary": "Selective closed-loop empathic active inference (`ActiveInference_manage`) predictions, calibration, Brier scoring, and overconfidence advisories.",
                "content": ACTIVE_INFERENCE_MANUAL_CONTENT,
                "aliases": ["predictions", "calibration", "empathic_active_inference"],
            }
        }

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "ActiveInference_manage",
                "description": "Private empathic active inference across S1..S10 (sleep-exempt; never quote externally; see manual 'active_inference').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "action": {
                            "type": "STRING",
                            "enum": list(VALID_ACTIONS),
                        },
                        "perspective": {
                            "type": "STRING",
                            "description": "'Self' (S1) or S2..S10 entity.",
                        },
                        "expected_state": {
                            "type": "STRING",
                            "description": "Falsifiable expectation (predict).",
                        },
                        "basis": {
                            "type": "STRING",
                            "enum": list(VALID_BASES),
                        },
                        "stated_confidence": {
                            "type": "NUMBER",
                            "description": "Confidence 0.0..1.0 (verbatim).",
                        },
                        "sphere_level": {
                            "type": "INTEGER",
                            "description": "Sphere 1..10.",
                        },
                        "context_tag": {
                            "type": "STRING",
                        },
                        "ttl_days": {
                            "type": "INTEGER",
                            "description": "Expiry days (default 14).",
                        },
                        "prediction_id": {
                            "type": "STRING",
                            "description": "Prediction ID (calibrate).",
                        },
                        "outcome": {
                            "type": "STRING",
                            "enum": list(VALID_OUTCOMES),
                        },
                        "lesson": {
                            "type": "STRING",
                            "description": "Private lesson (calibrate).",
                        },
                        "evidence_ref": {
                            "type": "STRING",
                        },
                        "prior_drawer_id": {
                            "type": "STRING",
                            "description": "Stale drawer ID for contradicts link.",
                        },
                        "update_mirror": {
                            "type": "BOOLEAN",
                            "description": "Update mirror error note.",
                        },
                        "limit": {
                            "type": "INTEGER",
                        },
                    },
                    "required": ["action"],
                },
            }
        ]

    def execute(self, command: str, *args, **kwargs) -> str:
        if args and isinstance(args[0], dict):
            merged = dict(args[0])
            merged.update(kwargs)
            kwargs = merged
        clean = {k: v for k, v in kwargs.items() if not str(k).startswith("_")}

        facade = self.facade
        if facade is None:
            return "Error: ActiveInference tool is not initialized with a capability-scoped EngramFacade."

        if not bool(facade.get_setting("core.empathy.active_inference_enabled", True)):
            return "Empathic Active Inference is disabled in settings (core.empathy.active_inference_enabled=false)."

        cmd_norm = str(command or "").strip().lower()
        action = str(clean.get("action") or "").strip().lower()
        if not action and cmd_norm in VALID_ACTIONS:
            action = cmd_norm

        if action not in VALID_ACTIONS:
            return (
                f"Error: Unknown ActiveInference action '{action or command}'. "
                f"Valid actions: {', '.join(VALID_ACTIONS)}."
            )

        try:
            if action == "predict":
                return self._handle_predict(facade, clean)
            if action == "calibrate":
                return self._handle_calibrate(facade, clean)
            if action == "pending":
                return self._handle_pending(facade, clean)
            return self._handle_stats(facade)
        except PermissionError as exc:
            return f"Error: {exc}"
        except (ValueError, KeyError, RuntimeError) as exc:
            return f"Error: {exc}"
        except Exception as exc:
            logger.error(f"ActiveInference_manage({action}) failed: {exc}", exc_info=True)
            return f"Error executing ActiveInference_manage({action}): {exc}"

    def _handle_predict(self, facade: EngramFacade, params: Mapping[str, Any]) -> str:
        perspective = str(params.get("perspective") or "").strip()
        expected_state = str(params.get("expected_state") or "").strip()
        basis = str(params.get("basis") or "").strip().lower()
        stated_confidence = _coerce_float(params.get("stated_confidence"))
        sphere_level = _coerce_optional_int(params.get("sphere_level"))
        context_tag = str(params.get("context_tag") or "").strip()
        ttl_days = _coerce_optional_int(params.get("ttl_days"))
        prior_drawer_id = str(params.get("prior_drawer_id") or "").strip()

        rec = facade.active_inference_write(
            "predict",
            perspective=perspective,
            expected_state=expected_state,
            basis=basis,
            stated_confidence=stated_confidence,
            sphere_level=sphere_level,
            context_tag=context_tag,
            ttl_days=ttl_days,
            prior_drawer_id=prior_drawer_id,
        )
        if not isinstance(rec, Mapping):
            return "Error: Failed to register prediction."

        lines = [
            f"Registered private prediction {rec['id']} "
            f"[{rec['perspective']} | S{rec['sphere_level']} | basis={rec['basis']} | "
            f"stated_confidence={float(rec['stated_confidence']):.2f} | expires={rec['expires_at']}].",
            f"Expected: {rec['expected_state']}",
        ]
        if rec.get("context_tag"):
            lines.append(f"Context Tag: {rec['context_tag']}")

        # Check advisory overconfidence guardrail for inferred predictions (NEVER hard-clamps!)
        if str(rec.get("basis") or "").lower() == "inferred":
            adv = facade.active_inference_read(
                "overconfidence_guard",
                sphere_level=int(rec.get("sphere_level", 2)),
            )
            if isinstance(adv, Mapping) and adv.get("triggered"):
                lines.append(f"WARNING: {adv.get('advisory_message')}")

        return "\n".join(lines)

    def _handle_calibrate(self, facade: EngramFacade, params: Mapping[str, Any]) -> str:
        prediction_id = str(params.get("prediction_id") or "").strip()
        outcome = str(params.get("outcome") or "").strip().lower()
        lesson = str(params.get("lesson") or "").strip()
        evidence_ref = str(params.get("evidence_ref") or "").strip()
        prior_drawer_id = params.get("prior_drawer_id")
        if prior_drawer_id is not None:
            prior_drawer_id = str(prior_drawer_id).strip()

        rec = facade.active_inference_write(
            "calibrate",
            prediction_id=prediction_id,
            outcome=outcome,
            lesson=lesson,
            evidence_ref=evidence_ref,
            prior_drawer_id=prior_drawer_id,
        )
        if not isinstance(rec, Mapping):
            return "Error: Failed to calibrate prediction."

        eff_outcome = str(rec.get("outcome") or outcome).lower()
        default_update_mirror = eff_outcome in ("contradicted", "partially_off")
        update_mirror_flag = _coerce_bool(params.get("update_mirror"), default=default_update_mirror)

        lines = [
            f"Calibrated prediction {rec['id']} [{rec['perspective']} | S{rec['sphere_level']} | {rec['basis']}]: "
            f"outcome={eff_outcome} (score={float(rec['outcome_score']):.1f}, "
            f"stated_confidence={float(rec['stated_confidence']):.2f}, "
            f"brier_score={float(rec['brier_score']):.4f})."
        ]
        if rec.get("calibration_lesson"):
            lines.append(f"Private Lesson: {rec['calibration_lesson']}")

        # Closed-loop effects on contradicted / partially_off
        if eff_outcome in ("contradicted", "partially_off"):
            # 1. Update mirrors.json prediction_error_note (preserving existing fields)
            if update_mirror_flag:
                try:
                    persp = str(rec.get("perspective") or "").strip()
                    note_body = str(rec.get("calibration_lesson") or "").strip() or (
                        f"Expected: {str(rec.get('expected_state') or '')[:140]}"
                    )
                    error_note = f"[{rec['id']} {eff_outcome}] {note_body}"[:360]

                    mirrors = facade.get_mirrors()
                    existing_mirror = mirrors.get(persp) if isinstance(mirrors, Mapping) else None
                    update_kw: Dict[str, Any] = {
                        "prediction_error_note": error_note,
                    }
                    if not isinstance(existing_mirror, Mapping):
                        update_kw["sphere_level"] = int(rec.get("sphere_level", 2) or 2)
                        update_kw["provenance"] = "observed"
                        update_kw["perspective_cone"] = (
                            f"Calibrated expectation update ({eff_outcome}): {note_body[:200]}"
                        )
                    facade.update_mirror(persp, **update_kw)
                    lines.append(f"Mirror updated: '{persp}' prediction_error_note recorded.")
                except Exception as mir_err:
                    logger.debug(f"ActiveInference mirror update skipped: {mir_err}")

            # 2. Emit surprise signal / dialectical contradicts edge to morpho_graph.db v3
            eff_ev_ref = str(rec.get("evidence_ref") or "").strip()
            eff_prior_id = str(rec.get("prior_drawer_id") or "").strip()
            if eff_ev_ref:
                try:
                    surprise_res = facade.record_active_inference_surprise(
                        evidence_ref=eff_ev_ref,
                        prior_drawer_id=eff_prior_id or None,
                        outcome=eff_outcome,
                        brier_score=float(rec.get("brier_score", 0.0) or 0.0),
                        rationale=str(rec.get("calibration_lesson") or f"Prediction {rec['id']} {eff_outcome}"),
                    )
                    if isinstance(surprise_res, Mapping):
                        notes = []
                        if surprise_res.get("dialectic_linked"):
                            notes.append(f"contradicts edge ({eff_ev_ref} -> {eff_prior_id})")
                        if surprise_res.get("salience_boosted"):
                            notes.append(f"surprise salience boost on {eff_ev_ref}")
                        if surprise_res.get("coactivation_boosted"):
                            notes.append(f"surprise plasticity factor={surprise_res.get('surprise_factor')}")
                        if notes:
                            lines.append("MorphoGraph v3: " + "; ".join(notes) + ".")
                except Exception as mg_err:
                    logger.debug(f"ActiveInference MorphoGraph surprise signal skipped: {mg_err}")

        # 3. Advisory overconfidence check + strictly non-PII TelemetryStore recording
        adv = facade.active_inference_read(
            "overconfidence_guard",
            sphere_level=int(rec.get("sphere_level", 2) or 2),
        )
        overconf_triggered = bool(isinstance(adv, Mapping) and adv.get("triggered"))
        try:
            tel = facade.active_inference_read("telemetry_summary")
            exp_ratio = float(tel.get("expired_ratio", 0.0) or 0.0) if isinstance(tel, Mapping) else 0.0
            facade.record_calibration_telemetry(
                basis=str(rec.get("basis") or "inferred"),
                sphere_level=int(rec.get("sphere_level", 2) or 2),
                outcome_score=float(rec.get("outcome_score", 0.0) or 0.0),
                brier_score=float(rec.get("brier_score", 0.0) or 0.0),
                expired_ratio=exp_ratio,
                overconfidence_triggered=overconf_triggered,
            )
        except Exception as tel_err:
            logger.debug(f"ActiveInference telemetry recording skipped: {tel_err}")

        if overconf_triggered and isinstance(adv, Mapping):
            lines.append(f"WARNING: {adv.get('advisory_message')}")

        return "\n".join(lines)

    def _handle_pending(self, facade: EngramFacade, params: Mapping[str, Any]) -> str:
        perspective = str(params.get("perspective") or "").strip() or None
        raw_lim = _coerce_optional_int(params.get("limit"))
        limit = max(1, min(25, raw_lim if raw_lim is not None else 25))

        items = facade.active_inference_read("list_pending", perspective=perspective, limit=limit)
        if not isinstance(items, list) or not items:
            if perspective:
                return f"No active pending predictions for perspective '{perspective}'."
            return "No active pending predictions."

        header = (
            f"Pending Private Predictions for '{perspective}' ({len(items)}):"
            if perspective
            else f"Pending Private Predictions ({len(items)}):"
        )
        lines = [header]
        for item in items:
            tag = f" | tag={item['context_tag']}" if item.get("context_tag") else ""
            lines.append(
                f"- [{item['id']} | {item['perspective']} | S{item['sphere_level']} | "
                f"{item['basis']} | conf={float(item['stated_confidence']):.2f} | "
                f"exp={str(item.get('expires_at', ''))[:10]}{tag}] {item['expected_state']}"
            )
        return "\n".join(lines)

    def _handle_stats(self, facade: EngramFacade) -> str:
        summary = facade.active_inference_read("stats")
        if not isinstance(summary, Mapping):
            return "No calibration statistics available."

        lines = [
            "=== Active Inference Calibration Summary (Private) ===",
            (
                f"Pending: {int(summary.get('pending_count', 0))} | "
                f"Calibrated: {int(summary.get('calibrated_count', 0))} | "
                f"Expired (neutral): {int(summary.get('expired_count', 0))} "
                f"(expired_ratio={float(summary.get('expired_ratio', 0.0)):.2f})"
            ),
            (
                f"Overall: mean_confidence={float(summary.get('mean_confidence', 0.0)):.3f} | "
                f"mean_outcome={float(summary.get('mean_outcome', 0.0)):.3f} | "
                f"bias={float(summary.get('bias', 0.0)):+.3f} | "
                f"mean_brier={float(summary.get('mean_brier', 0.0)):.4f}"
            ),
            "By Basis:",
        ]
        by_basis = summary.get("by_basis") or {}
        for b in VALID_BASES:
            b_stats = by_basis.get(b) or {}
            lines.append(
                f"  - {b}: count={int(b_stats.get('count', 0))}, "
                f"mean_conf={float(b_stats.get('mean_confidence', 0.0)):.3f}, "
                f"mean_outcome={float(b_stats.get('mean_outcome', 0.0)):.3f}, "
                f"bias={float(b_stats.get('bias', 0.0)):+.3f}, "
                f"mean_brier={float(b_stats.get('mean_brier', 0.0)):.4f}"
            )

        by_sphere = summary.get("by_sphere") or {}
        if by_sphere:
            lines.append("By Sphere:")
            for sp_key, sp_stats in by_sphere.items():
                lines.append(
                    f"  - S{sp_key}: count={int(sp_stats.get('count', 0))}, "
                    f"mean_conf={float(sp_stats.get('mean_confidence', 0.0)):.3f}, "
                    f"mean_outcome={float(sp_stats.get('mean_outcome', 0.0)):.3f}, "
                    f"bias={float(sp_stats.get('bias', 0.0)):+.3f}, "
                    f"mean_brier={float(sp_stats.get('mean_brier', 0.0)):.4f}"
                )

        warnings = summary.get("overconfidence_warnings") or []
        if warnings:
            lines.append("Active Calibration Advisories (Non-Clamping):")
            for w in warnings:
                lines.append(f"  - {w.get('advisory_message')}")

        return "\n".join(lines)
