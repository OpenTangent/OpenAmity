"""Tier 0 Pillar 7 Engram: Multi-Dimensional Digital Interoception Organ.

Strictly reads operational state through its capability-scoped `OrganRuntime`
(`memory_read`, `interoception`) — never receives a raw `AmityOrchestrator`.
"""

from __future__ import annotations

from typing import Any, Dict

from core.cognitive_organ import InteroceptionProvider, OrganContext
from core.interoception import (
    DEFAULT_GOAL_STALL_DAYS,
    DEFAULT_PRED_ERROR_MAX_AGE_DAYS,
    DEFAULT_STALE_STM_HOURS,
    DEFAULT_WAKE_LINE_MAX_CHARS,
    collect_anomalies,
    compute_decay_delta_dimension,
    compute_epistemic_tension_dimension,
    compute_household_budget_dimension,
    compute_instrument_health_dimension,
    compute_relational_cadence,
    compute_stagnation_dimension,
    compute_token_fatigue_dimension,
    format_bearings_interoception_block,
    render_anomaly_wake_summary,
)


class DigitalInteroceptionOrgan(InteroceptionProvider):
    """Deterministic 6-dimension Digital Interoception Provider (Tier 0 Pillar 7)."""

    organ_id = "digital_interoception"
    organ_type = "interoception"
    priority = 10
    required_capabilities = ("memory_read", "interoception")
    low_token_behavior = "compact"
    max_wake_chars = DEFAULT_WAKE_LINE_MAX_CHARS

    def sample_signals(self, ctx: OrganContext) -> Dict[str, Any]:
        """Collects all 6 deterministic dimensions, neutral relational cadence, and live sleep sync."""
        rt = self.runtime
        if rt is None:
            return {"enabled": False}

        enabled = bool(rt.get_setting("core.interoception.enabled", True))
        if not enabled:
            return {"enabled": False}

        stale_stm_hours = rt.get_setting("core.interoception.stale_stm_hours", DEFAULT_STALE_STM_HOURS)
        wake_line_max_chars = rt.get_setting("core.interoception.wake_line_max_chars", DEFAULT_WAKE_LINE_MAX_CHARS)
        try:
            self.max_wake_chars = max(64, int(wake_line_max_chars or DEFAULT_WAKE_LINE_MAX_CHARS))
        except (TypeError, ValueError):
            self.max_wake_chars = DEFAULT_WAKE_LINE_MAX_CHARS

        # 1. Token Fatigue & Burn Velocity
        tok_snap = rt.get_somatic_token_snapshot()
        session_tokens = int(tok_snap.get("session_fatigue_tokens", 0) or 0)
        token_limit = int(tok_snap.get("token_usage_limit", 400000) or 400000)
        burn_vel = rt.get_burn_velocity()
        # Honor ctx.fatigue_ratio when runtime token snapshot is unpopulated (e.g. direct unit tests)
        fatigue_override = ctx.fatigue_ratio if (session_tokens == 0 and ctx.fatigue_ratio > 0.0) else None
        dim_fatigue = compute_token_fatigue_dimension(
            session_tokens=session_tokens,
            token_limit=token_limit,
            burn_velocity_tok_per_turn=burn_vel,
            fatigue_ratio_override=fatigue_override,
        )

        # Optional soft read of non-PII Aporetic Inquiry Ledger telemetry (zero crash if disabled/absent)
        inquiry_telemetry: Dict[str, int] = {
            "active_count": 0,
            "germinating_count": 0,
            "ethics_open_count": 0,
            "stalled_count": 0,
            "falsifier_hit_count": 0,
        }
        try:
            if hasattr(rt, "get_inquiry_telemetry_summary"):
                raw_inq_tel = rt.get_inquiry_telemetry_summary()
                if isinstance(raw_inq_tel, dict):
                    for k in inquiry_telemetry:
                        inquiry_telemetry[k] = max(0, int(raw_inq_tel.get(k, 0) or 0))
        except Exception:
            pass

        # Optional soft read of non-PII Empathic Active Inference telemetry (zero crash if disabled/absent)
        active_inference_telemetry: Dict[str, Any] = {
            "pending_count": 0,
            "calibrated_count": 0,
            "expired_count": 0,
            "expired_ratio": 0.0,
            "mean_brier": 0.0,
            "inferred_overconfidence_spheres": [],
            "max_inferred_overconfidence_bias": 0.0,
            "recent_contradicted_count": 0,
        }
        try:
            if hasattr(rt, "get_active_inference_telemetry_summary"):
                raw_ai_tel = rt.get_active_inference_telemetry_summary()
                if isinstance(raw_ai_tel, dict):
                    active_inference_telemetry.update(
                        {k: raw_ai_tel[k] for k in active_inference_telemetry if k in raw_ai_tel}
                    )
        except Exception:
            pass

        # 2. Epistemic Tension
        mirrors = rt.get_mirrors()
        open_contradictions = rt.get_open_contradictions_count()
        raw_pe_age = rt.get_setting("core.interoception.pred_error_max_age_days", DEFAULT_PRED_ERROR_MAX_AGE_DAYS)
        try:
            pred_error_max_age_days = float(
                DEFAULT_PRED_ERROR_MAX_AGE_DAYS if raw_pe_age is None else raw_pe_age
            )
        except (TypeError, ValueError):
            pred_error_max_age_days = DEFAULT_PRED_ERROR_MAX_AGE_DAYS
        dim_tension = compute_epistemic_tension_dimension(
            mirrors=mirrors if isinstance(mirrors, dict) else {},
            open_graph_contradictions=open_contradictions,
            inquiry_falsifier_hits=inquiry_telemetry["falsifier_hit_count"],
            active_inference_metrics=active_inference_telemetry,
            pred_error_max_age_days=pred_error_max_age_days,
        )

        # 3. Felt Temporal Decay Delta
        raw_decay = rt.get_last_decay_delta()
        dim_decay, last_decay_block = compute_decay_delta_dimension(raw_decay)

        # 4. Stagnation / Loop Pressure
        dup_cmds = rt.get_duplicate_command_count()
        traj_data = rt.get_trajectory_snapshot()
        stm_items = rt.get_short_term_memories()
        pulse_momentum = None
        try:
            if hasattr(rt, "get_pulse_momentum_snapshot"):
                pm_raw = rt.get_pulse_momentum_snapshot()
                if isinstance(pm_raw, dict):
                    pulse_momentum = pm_raw
        except Exception:
            pulse_momentum = None
        raw_stall_days = rt.get_setting("core.trajectory.stall_days", DEFAULT_GOAL_STALL_DAYS)
        try:
            stall_days_default = float(
                DEFAULT_GOAL_STALL_DAYS if raw_stall_days is None else raw_stall_days
            )
        except (TypeError, ValueError):
            stall_days_default = DEFAULT_GOAL_STALL_DAYS
        dim_stagnation = compute_stagnation_dimension(
            duplicate_command_count=dup_cmds,
            trajectory_data=traj_data if isinstance(traj_data, dict) else {},
            short_term_memories=stm_items if isinstance(stm_items, list) else [],
            stale_stm_hours=float(stale_stm_hours or DEFAULT_STALE_STM_HOURS),
            stalled_inquiries=inquiry_telemetry["stalled_count"],
            pulse_momentum=pulse_momentum,
            stall_days_default=stall_days_default,
        )

        # 5. Instrument & Channel Health
        inst_snap = rt.get_instrument_health_snapshot()
        dim_instrument = compute_instrument_health_dimension(inst_snap)

        # 6. Rolling Household Budget Posture
        tel_summary = rt.get_telemetry_summary()
        token_usage = tel_summary.get("tokens") if isinstance(tel_summary, dict) else {}
        daily_cap = rt.get_setting("core.budget.rolling_daily_token_cap", 0)
        weekly_cap = rt.get_setting("core.budget.rolling_weekly_token_cap", 0)
        explicit_posture = rt.get_setting("core.budget.posture", None)
        dim_budget = compute_household_budget_dimension(
            token_usage=token_usage if isinstance(token_usage, dict) else {},
            rolling_daily_token_cap=int(daily_cap or 0),
            rolling_weekly_token_cap=int(weekly_cap or 0),
            explicit_posture_override=str(explicit_posture) if explicit_posture else None,
        )

        # Purely descriptive neutral relational cadence (NO negative score)
        raw_cadence = rt.get_relational_cadence()
        cadence_info = compute_relational_cadence(
            last_relational_turn_utc=raw_cadence.get("last_relational_turn_utc"),
            solitary_pulse_streak=int(raw_cadence.get("solitary_pulse_streak", 0) or 0),
        )

        # Direct read-only sync with live 30 Nov Autonomous Sleep Cycle
        sleep_sync = rt.get_sleep_cycle_snapshot()

        dimensions: Dict[str, Any] = {
            "token_fatigue": dim_fatigue,
            "epistemic_tension": dim_tension,
            "decay_delta": dim_decay,
            "stagnation_pressure": dim_stagnation,
            "instrument_health": dim_instrument,
            "household_budget": dim_budget,
        }
        anomalies = collect_anomalies(dimensions)

        return {
            "enabled": True,
            "wake_line_max_chars": self.max_wake_chars,
            "dimensions": dimensions,
            "anomalies": anomalies,
            "relational_cadence": {
                "hours_since_relational": cadence_info["hours_since_relational"],
                "solitary_pulse_streak": cadence_info["solitary_pulse_streak"],
            },
            "cadence": {
                "last_relational_turn_utc": cadence_info["last_relational_turn_utc"],
                "solitary_pulse_streak": cadence_info["solitary_pulse_streak"],
            },
            "last_decay_delta": last_decay_block,
            "sleep_cycle": sleep_sync,
            "inquiry_telemetry": inquiry_telemetry,
            "active_inference_telemetry": active_inference_telemetry,
        }

    def render_wake_summary(self, signals: Dict[str, Any], compact: bool) -> str:
        """Anomaly-only waking hygiene: returns '' when nominal, bounded 1-line summary when anomalous."""
        if not isinstance(signals, dict) or signals.get("enabled") is False:
            return ""
        max_chars = int(signals.get("wake_line_max_chars", self.max_wake_chars) or self.max_wake_chars)
        return render_anomaly_wake_summary(signals, compact=compact, max_chars=max_chars)

    def format_bearings_block(self, signals: Dict[str, Any]) -> str:
        """Renders the full 6-dimension + neutral cadence + Autonomous Sleep breakdown for Trajectory_get_bearings."""
        return format_bearings_interoception_block(signals)
