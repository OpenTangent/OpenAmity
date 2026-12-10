"""Deterministic Multi-Dimensional Digital Interoception Engine Helpers.

Open Amity v0.4.0 Step 05:
- Zero synthetic randomness, zero LLM calls, 100% deterministic telemetry from real runtime state.
- Six deterministic operational dimensions:
    1. `token_fatigue`: session fatigue ratio, band, rolling EWMA burn velocity.
    2. `epistemic_tension`: `mirrors.json` `contradicted_by`, non-empty `prediction_error_note`,
       open `contradicts` graph edges (Step 7 ready), and unverified/low-confidence (`< 0.50`)
       inner-sphere (`S1..S3`) claims — explicitly NOT penalizing healthy `inferred` Mirrors
       with clear `epistemic_boundary`.
    3. `decay_delta`: `DecayDeltaSummary` from `MorphologicalMemoryLayer.apply_decay()`.
    4. `stagnation_pressure`: `duplicate_command_count`, active tasks with `deferral_count >= 2`,
       orphaned goals, and `unresolved` STM items older than `core.interoception.stale_stm_hours`.
    5. `instrument_health`: background sync errors (`Email`, `WhatsApp`, `Chatroom`), stale
       cursors/high-water-mark anomalies, and muted/mention-only channel counts.
    6. `household_budget`: `TelemetryStore` rolling daily/weekly token consumption vs optional
       `core.budget.rolling_daily_token_cap` / `core.budget.rolling_weekly_token_cap`.
- Purely neutral descriptive `relational_cadence` (`hours_since_relational`, `solitary_pulse_streak`,
  `last_relational_turn_utc`) with NO negative badness score.
- Direct read-only sync with the live 30 Nov Autonomous Sleep Cycle (circadian quiet-hours and
  deferred idle sleep latch `after_idle_minutes`) without duplicating idle tracking.
- Anomaly-Only Waking Hygiene (2026-12-02 refinement):
  * `render_wake_summary()` returns `""` (0 waking lines / 0 tokens) when all dimensions are nominal.
  * Emits a bounded 1-line `[Interoception: ...]` summary (`<= wake_line_max_chars`, default 320)
    ONLY when one or more dimensions are non-nominal.
  * `format_bearings_block()` renders the full 6-dimension + neutral cadence + Autonomous Sleep
    Cycle breakdown for `Trajectory_get_bearings`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

DEFAULT_STALE_STM_HOURS = 72.0
DEFAULT_PRED_ERROR_MAX_AGE_DAYS = 7.0
DEFAULT_WAKE_LINE_MAX_CHARS = 320
BUDGET_CONSERVE_THRESHOLD = 0.80
BUDGET_CAP_THRESHOLD = 1.00

_RESOLVED_PRED_ERROR_EXACT = frozenset({
    "none",
    "n/a",
    "na",
    "nil",
    "cleared",
    "resolved",
    "-",
})
_RESOLVED_PRED_ERROR_PREFIXES = (
    "resolved:",
    "resolved ",
    "cleared:",
    "cleared ",
    "no prediction error",
    "no contradiction",
)


def _is_resolved_prediction_error_note(note: str) -> bool:
    """Returns True when a prediction_error_note is empty or clearly resolved/negated."""
    norm = str(note or "").strip().lower()
    if not norm:
        return True
    if norm in _RESOLVED_PRED_ERROR_EXACT or norm.rstrip(".") in _RESOLVED_PRED_ERROR_EXACT:
        return True
    return any(norm.startswith(prefix) for prefix in _RESOLVED_PRED_ERROR_PREFIXES)


def parse_utc_timestamp(raw: Any) -> Optional[datetime]:
    """Deterministically parses an ISO-8601 string or UNIX timestamp into UTC datetime."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val) or val <= 0:
            return None
        try:
            return datetime.fromtimestamp(val, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            # Handle SQLite "YYYY-MM-DD HH:MM:SS" strings cleanly
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f"):
                try:
                    return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
    return None


def derive_last_relational_turn_utc(
    *,
    mirrors: Optional[Mapping[str, Any]] = None,
    chat_history_db_path: Optional[str] = None,
) -> Optional[str]:
    """Derives `last_relational_turn_utc` from latest `mirrors.json` / `chat_history.db` timestamps.

    Used on fresh start or `.oaa` restore (where ephemeral `somatic_state.json` is excluded) so
    restored minds reset session fatigue to 0% while retaining genuine elapsed-time awareness.
    """
    candidates: List[datetime] = []

    if isinstance(mirrors, Mapping):
        for perspective, entry in mirrors.items():
            if not isinstance(entry, Mapping):
                continue
            if str(perspective or "").strip().lower() == "self":
                continue
            for key in ("timestamp", "last_updated", "updated_at"):
                dt = parse_utc_timestamp(entry.get(key))
                if dt is not None:
                    candidates.append(dt)
                    break

    if chat_history_db_path and os.path.isfile(chat_history_db_path):
        conn = None
        try:
            conn = sqlite3.connect(f"file:{os.path.abspath(chat_history_db_path)}?mode=ro", uri=True, timeout=2.0)
            cols = {r[1] for r in conn.execute("PRAGMA table_info(messages)").fetchall()}
            if "timestamp" in cols:
                if "sender" in cols:
                    row = conn.execute(
                        "SELECT timestamp FROM messages "
                        "WHERE LOWER(COALESCE(sender, '')) NOT IN ('system', 'thoughts', 'system warning') "
                        "ORDER BY id DESC LIMIT 1"
                    ).fetchone()
                else:
                    row = conn.execute("SELECT timestamp FROM messages ORDER BY id DESC LIMIT 1").fetchone()
                if row and row[0] is not None:
                    dt = parse_utc_timestamp(row[0])
                    if dt is not None:
                        candidates.append(dt)
        except Exception:
            pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    if not candidates:
        return None
    return max(candidates).isoformat()


def compute_token_fatigue_dimension(
    *,
    session_tokens: int,
    token_limit: int,
    burn_velocity_tok_per_turn: float = 0.0,
    fatigue_ratio_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Dimension 1: Deterministic token fatigue ratio, band, and EWMA burn velocity."""
    lim = max(1, int(token_limit or 400000))
    tok = max(0, int(session_tokens or 0))
    if fatigue_ratio_override is not None:
        ratio = max(0.0, min(1.0, float(fatigue_ratio_override)))
    else:
        ratio = max(0.0, min(1.0, tok / float(lim)))

    if ratio >= 0.90:
        band = "critical"
    elif ratio >= 0.50:
        band = "high"
    elif ratio >= 0.25:
        band = "moderate"
    else:
        band = "low"

    burn = max(0.0, float(burn_velocity_tok_per_turn or 0.0))
    if not math.isfinite(burn):
        burn = 0.0

    return {
        "score": round(ratio, 4),
        "band": band,
        "burn_velocity_tok_per_turn": round(burn, 1),
        "session_tokens": tok,
        "token_limit": lim,
    }


def compute_epistemic_tension_dimension(
    *,
    mirrors: Optional[Mapping[str, Any]] = None,
    open_graph_contradictions: int = 0,
    inquiry_falsifier_hits: int = 0,
    active_inference_metrics: Optional[Mapping[str, Any]] = None,
    now_utc: Optional[datetime] = None,
    pred_error_max_age_days: float = DEFAULT_PRED_ERROR_MAX_AGE_DAYS,
) -> Dict[str, Any]:
    """Dimension 2: Deterministic epistemic tension from mirrors & dialectical graph edges.

    Explicitly does NOT penalize healthy `inferred` Mirrors carrying a clear `epistemic_boundary`.
    Resolved/negated `prediction_error_note` entries and timestamped notes older than
    `pred_error_max_age_days` are treated as historical rather than active tension.
    """
    mirror_contradictions = 0
    pred_errors = 0
    low_conf_inner = 0
    culprits: List[str] = []

    ref_now = now_utc or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    else:
        ref_now = ref_now.astimezone(timezone.utc)

    try:
        max_age_days = float(
            DEFAULT_PRED_ERROR_MAX_AGE_DAYS
            if pred_error_max_age_days is None
            else pred_error_max_age_days
        )
    except (TypeError, ValueError):
        max_age_days = DEFAULT_PRED_ERROR_MAX_AGE_DAYS
    if not math.isfinite(max_age_days):
        max_age_days = DEFAULT_PRED_ERROR_MAX_AGE_DAYS
    max_age_seconds = max(0.0, max_age_days * 86400.0)

    if isinstance(mirrors, Mapping):
        for perspective in sorted(mirrors.keys(), key=lambda x: str(x).lower()):
            entry = mirrors.get(perspective)
            if not isinstance(entry, Mapping):
                continue

            raw_sphere = entry.get("sphere_level", 2)
            try:
                sphere = int(raw_sphere) if raw_sphere is not None and not isinstance(raw_sphere, bool) else 2
            except (TypeError, ValueError):
                sphere = 2

            # 1. Active contradictions (`contradicted_by`)
            cb = entry.get("contradicted_by")
            has_contradiction = False
            cb_preview = ""
            if isinstance(cb, str) and cb.strip():
                has_contradiction = True
                cb_preview = cb.strip()[:80]
            elif isinstance(cb, (list, tuple)):
                non_empty_cb = [str(x).strip() for x in cb if str(x or "").strip()]
                if non_empty_cb:
                    has_contradiction = True
                    cb_preview = ", ".join(non_empty_cb[:2])[:80]
            if has_contradiction:
                mirror_contradictions += 1
                culprits.append(f"contradiction:{perspective} [S{sphere}] ({cb_preview})")

            # 2. Uncalibrated prediction errors (`prediction_error_note`)
            pe = str(entry.get("prediction_error_note", "") or "").strip()
            if pe and not _is_resolved_prediction_error_note(pe):
                entry_dt = None
                for ts_key in ("updated_at", "last_updated", "timestamp"):
                    entry_dt = parse_utc_timestamp(entry.get(ts_key))
                    if entry_dt is not None:
                        break
                is_aged_out = (
                    entry_dt is not None
                    and max_age_seconds > 0.0
                    and (ref_now - entry_dt).total_seconds() > max_age_seconds
                )
                if not is_aged_out:
                    pred_errors += 1
                    culprits.append(f"pred_error:{perspective} [S{sphere}] ({pe[:70]})")

            # 3. Unverified/stale low-confidence inner-sphere (`S1..S3`) claims (`confidence < 0.50`)
            # CRITICAL: Healthy `inferred` Mirrors with a clear `epistemic_boundary` are NOT penalized!
            raw_conf = entry.get("confidence", 1.0)
            try:
                conf = float(raw_conf) if raw_conf is not None and not isinstance(raw_conf, bool) else 1.0
            except (TypeError, ValueError):
                conf = 1.0
            provenance = str(entry.get("provenance", "") or "").strip().lower()
            boundary = str(entry.get("epistemic_boundary", "") or "").strip()
            is_healthy_inferred = (provenance == "inferred" and bool(boundary))

            if sphere <= 3 and conf < 0.50 and not is_healthy_inferred:
                low_conf_inner += 1
                culprits.append(f"low_conf:{perspective} [S{sphere}] (conf={conf:.2f})")

    graph_contradictions = max(0, int(open_graph_contradictions or 0))
    if graph_contradictions > 0:
        culprits.append(f"graph_contradicts:{graph_contradictions} open edge(s)")

    inq_falsifier_hits = max(0, int(inquiry_falsifier_hits or 0))
    if inq_falsifier_hits > 0:
        culprits.append(f"inquiry_falsifiers:{inq_falsifier_hits} hit(s)")

    ai_contradicted = 0
    ai_overconf_spheres: List[int] = []
    ai_overconf_bias = 0.0
    if isinstance(active_inference_metrics, Mapping):
        try:
            ai_contradicted = max(0, int(active_inference_metrics.get("recent_contradicted_count", 0) or 0))
        except (TypeError, ValueError):
            ai_contradicted = 0
        raw_spheres = active_inference_metrics.get("inferred_overconfidence_spheres") or []
        if isinstance(raw_spheres, (list, tuple)):
            for sp in raw_spheres:
                if not isinstance(sp, bool):
                    try:
                        sp_i = int(sp)
                        if 1 <= sp_i <= 10 and sp_i not in ai_overconf_spheres:
                            ai_overconf_spheres.append(sp_i)
                    except (TypeError, ValueError):
                        pass
        try:
            raw_bias = float(active_inference_metrics.get("max_inferred_overconfidence_bias", 0.0) or 0.0)
            if math.isfinite(raw_bias) and raw_bias > 0.0:
                ai_overconf_bias = raw_bias
        except (TypeError, ValueError):
            ai_overconf_bias = 0.0

    ai_overconf_count = len(ai_overconf_spheres) if ai_overconf_spheres else (1 if ai_overconf_bias > 0.0 else 0)
    if ai_contradicted > 0:
        culprits.append(f"ai_contradicted:{ai_contradicted} recent prediction(s)")
    if ai_overconf_count > 0:
        sp_lbl = ",".join(f"S{s}" for s in sorted(ai_overconf_spheres)[:3]) or "inferred"
        culprits.append(f"ai_overconfidence:{sp_lbl} (bias=+{ai_overconf_bias:.2f})")

    total_contradictions = mirror_contradictions + graph_contradictions
    tension_count = (
        total_contradictions
        + pred_errors
        + low_conf_inner
        + inq_falsifier_hits
        + ai_contradicted
        + ai_overconf_count
    )
    ai_overconf_score = (
        min(0.35, 0.18 + (0.25 * ai_overconf_bias)) if ai_overconf_count > 0 else 0.0
    )
    raw_score = (
        (0.25 * total_contradictions)
        + (0.18 * pred_errors)
        + (0.12 * low_conf_inner)
        + (0.15 * inq_falsifier_hits)
        + (0.14 * ai_contradicted)
        + ai_overconf_score
    )
    score = round(min(1.0, max(0.0, raw_score)), 4)

    if tension_count == 0:
        band = "nominal"
    elif score < 0.25:
        band = "low"
    elif score < 0.55:
        band = "moderate"
    else:
        band = "high"

    return {
        "score": score,
        "band": band,
        "tension_count": tension_count,
        "contradictions": total_contradictions,
        "graph_contradictions": graph_contradictions,
        "inquiry_falsifier_hits": inq_falsifier_hits,
        "pred_errors": pred_errors,
        "low_conf_inner": low_conf_inner,
        "ai_contradicted": ai_contradicted,
        "ai_overconfidence_spheres": sorted(ai_overconf_spheres),
        "ai_overconfidence_bias": round(ai_overconf_bias, 4),
        "culprits": culprits[:6],
    }


def compute_decay_delta_dimension(
    decay_delta: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Dimension 3: Felt temporal decay delta from `DecayDeltaSummary`."""
    if not isinstance(decay_delta, Mapping):
        empty_dim = {
            "score": 0.0,
            "band": "none",
            "elapsed_minutes": 0.0,
            "pruned_edges": 0,
            "weakened_edges": 0,
            "total_weight_lost": 0.0,
            "observed_at_wake": True,
            "top_faded_drawers": [],
        }
        empty_last = {
            "elapsed_minutes": 0.0,
            "weakened_edges": 0,
            "pruned_edges": 0,
            "total_weight_lost": 0.0,
            "top_faded_drawers": [],
            "observed_at_wake": True,
        }
        return empty_dim, empty_last

    elapsed = max(0.0, float(decay_delta.get("elapsed_minutes", 0.0) or 0.0))
    weakened = max(0, int(decay_delta.get("weakened_edges", 0) or 0))
    pruned = max(0, int(decay_delta.get("pruned_edges", 0) or 0))
    weight_lost = max(0.0, float(decay_delta.get("total_weight_lost", 0.0) or 0.0))
    observed = bool(decay_delta.get("observed_at_wake", False))

    raw_drawers = decay_delta.get("top_faded_drawers") or []
    formatted_drawers: List[str] = []
    for item in list(raw_drawers)[:3]:
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            formatted_drawers.append(f"{item[0]} ({item[1]}/{item[2]})")
        elif isinstance(item, str) and item.strip():
            formatted_drawers.append(item.strip())

    if weakened == 0 and pruned == 0 and weight_lost <= 0.0:
        score = 0.0
        band = "none"
    else:
        denom_edges = max(
            1,
            int(decay_delta.get("total_decayable_edges") or (weakened + pruned)),
        )
        pre_w = float(decay_delta.get("pre_decay_weight", 0.0) or 0.0)
        loss_frac = (
            min(1.0, weight_lost / pre_w)
            if pre_w > 0.0
            else min(1.0, (weight_lost / max(1, weakened + pruned)) / 0.50)
        )
        pruned_frac = min(1.0, pruned / max(10.0, denom_edges * 0.20))
        raw_score = (0.65 * pruned_frac) + (0.85 * loss_frac)
        score = round(min(1.0, max(0.0, raw_score)), 4)
        if score < 0.15:
            band = "mild"
        elif score < 0.45:
            band = "noticeable"
        else:
            band = "significant"

    dim = {
        "score": score,
        "band": band,
        "elapsed_minutes": round(elapsed, 2),
        "pruned_edges": pruned,
        "weakened_edges": weakened,
        "total_weight_lost": round(weight_lost, 4),
        "observed_at_wake": observed,
        "top_faded_drawers": formatted_drawers,
    }
    last_block = {
        "elapsed_minutes": round(elapsed, 2),
        "weakened_edges": weakened,
        "pruned_edges": pruned,
        "total_weight_lost": round(weight_lost, 4),
        "top_faded_drawers": formatted_drawers,
        "observed_at_wake": observed,
    }
    return dim, last_block


def compute_stagnation_dimension(
    *,
    duplicate_command_count: int = 0,
    trajectory_data: Optional[Mapping[str, Any]] = None,
    short_term_memories: Optional[Sequence[Mapping[str, Any]]] = None,
    stale_stm_hours: float = DEFAULT_STALE_STM_HOURS,
    stalled_inquiries: int = 0,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Dimension 4: Cognitive stagnation / loop pressure."""
    now = now_utc or datetime.now(timezone.utc)
    stale_hours = max(1.0, float(stale_stm_hours or DEFAULT_STALE_STM_HOURS))
    dup_cmds = max(0, int(duplicate_command_count or 0))
    deferred_tasks = 0
    orphaned_goals = 0
    stale_stm = 0
    culprits: List[str] = []

    if dup_cmds > 0:
        culprits.append(f"dup_cmds:{dup_cmds} repeated tool signature(s)")

    if isinstance(trajectory_data, Mapping):
        tasks = trajectory_data.get("tasks") or []
        active_tasks_by_goal: Dict[str, int] = {}
        for t in tasks:
            if not isinstance(t, Mapping):
                continue
            status = str(t.get("status", "pending") or "pending").strip().lower()
            if status == "completed":
                continue
            gid = str(t.get("aspiration_id") or t.get("goal_id") or "")
            if gid:
                active_tasks_by_goal[gid] = active_tasks_by_goal.get(gid, 0) + 1
            raw_def = t.get("deferral_count", 0)
            try:
                def_cnt = int(raw_def or 0)
            except (TypeError, ValueError):
                def_cnt = 0
            if def_cnt >= 2:
                deferred_tasks += 1
                tid = str(t.get("id", "task"))
                desc = str(t.get("description", "") or "").strip()[:55]
                culprits.append(f"deferred:{tid} (x{def_cnt}: {desc})")

        aspirations = trajectory_data.get("aspirations") or {}
        if isinstance(aspirations, Mapping):
            for tier in ("short_term", "medium_term", "long_term"):
                tier_goals = aspirations.get(tier) or []
                for g in tier_goals:
                    if not isinstance(g, Mapping):
                        continue
                    g_status = str(g.get("status", "active") or "active").strip().lower()
                    if g_status == "completed":
                        continue
                    gid = str(g.get("id", ""))
                    if gid and active_tasks_by_goal.get(gid, 0) == 0:
                        orphaned_goals += 1
                        desc = str(g.get("description", "") or "").strip()[:55]
                        culprits.append(f"orphaned_goal:{gid} ({desc})")

    if isinstance(short_term_memories, Sequence):
        for item in short_term_memories:
            if not isinstance(item, Mapping):
                continue
            if str(item.get("status", "") or "").strip().lower() != "unresolved":
                continue
            ts_dt = (
                parse_utc_timestamp(item.get("timestamp"))
                or parse_utc_timestamp(item.get("created_at"))
                or parse_utc_timestamp(item.get("updated_at"))
            )
            if ts_dt is None:
                continue
            age_hours = (now - ts_dt).total_seconds() / 3600.0
            if age_hours > stale_hours:
                stale_stm += 1
                preview = str(item.get("content", "") or "").strip().replace("\n", " ")[:55]
                culprits.append(f"stale_stm:{age_hours:.0f}h ({preview})")

    stalled_inq = max(0, int(stalled_inquiries or 0))
    if stalled_inq > 0:
        culprits.append(f"stalled_inquiries:{stalled_inq} untouched inquiry/inquiries")

    raw_score = (
        (0.25 * dup_cmds)
        + (0.15 * deferred_tasks)
        + (0.10 * orphaned_goals)
        + (0.12 * stale_stm)
        + (0.08 * stalled_inq)
    )
    score = round(min(1.0, max(0.0, raw_score)), 4)

    if score == 0.0:
        band = "nominal"
    elif score < 0.25:
        band = "low"
    elif score < 0.55:
        band = "moderate"
    else:
        band = "high"

    return {
        "score": score,
        "band": band,
        "deferred_tasks": deferred_tasks,
        "orphaned_goals": orphaned_goals,
        "stale_stm": stale_stm,
        "stalled_inquiries": stalled_inq,
        "dup_cmds": dup_cmds,
        "stale_stm_hours": stale_hours,
        "culprits": culprits[:6],
    }


def compute_instrument_health_dimension(
    health_snapshot: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Dimension 5: Instrument & channel health (`nominal | degraded | blind_spots`)."""
    snap = health_snapshot if isinstance(health_snapshot, Mapping) else {}
    sync_errors = max(0, int(snap.get("sync_errors", 0) or 0))
    stale_sensors = sorted({str(s).strip() for s in (snap.get("stale_sensors") or []) if str(s or "").strip()})
    mention_only = max(0, int(snap.get("mention_only_channels", 0) or 0))
    anomalies = [str(a).strip() for a in (snap.get("anomalies") or []) if str(a or "").strip()]

    if sync_errors > 0 or len(stale_sensors) > 0:
        status = "degraded"
        score = round(min(1.0, 0.55 + (0.15 * sync_errors) + (0.15 * len(stale_sensors))), 4)
    elif mention_only > 0:
        status = "blind_spots"
        score = 0.35
    else:
        status = "nominal"
        score = 0.0

    return {
        "status": status,
        "score": score,
        "sync_errors": sync_errors,
        "stale_sensors": stale_sensors,
        "mention_only_channels": mention_only,
        "anomalies": anomalies[:8],
    }


def compute_household_budget_dimension(
    *,
    token_usage: Optional[Mapping[str, Any]] = None,
    rolling_daily_token_cap: int = 0,
    rolling_weekly_token_cap: int = 0,
    explicit_posture_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Dimension 6: Rolling household budget posture backed by `TelemetryStore`."""
    usage = token_usage if isinstance(token_usage, Mapping) else {}
    daily_tokens = max(0, int(usage.get("daily_tokens", 0) or 0))
    weekly_tokens = max(0, int(usage.get("weekly_tokens", 0) or 0))
    r24 = max(0, int(usage.get("rolling_24h_tokens", daily_tokens) or 0))
    r7d = max(0, int(usage.get("rolling_7d_tokens", weekly_tokens) or 0))

    daily_cap = max(0, int(rolling_daily_token_cap or 0))
    weekly_cap = max(0, int(rolling_weekly_token_cap or 0))
    enforced = bool(daily_cap > 0 or weekly_cap > 0)

    r24_ratio = (r24 / float(daily_cap)) if daily_cap > 0 else 0.0
    r7d_ratio = (r7d / float(weekly_cap)) if weekly_cap > 0 else 0.0
    effective_ratio = max(r24_ratio if daily_cap > 0 else 0.0, r7d_ratio if weekly_cap > 0 else 0.0)

    override_clean = str(explicit_posture_override or "").strip().lower()
    if override_clean in ("cap_reached", "hard_cap", "exhausted"):
        posture = "cap_reached"
        enforced = True
        effective_ratio = max(effective_ratio, 1.0)
    elif override_clean in ("conserve", "tight"):
        posture = "conserve"
        enforced = True
        effective_ratio = max(effective_ratio, BUDGET_CONSERVE_THRESHOLD)
    elif not enforced:
        posture = "unbounded"
    elif effective_ratio >= BUDGET_CAP_THRESHOLD:
        posture = "cap_reached"
    elif effective_ratio >= BUDGET_CONSERVE_THRESHOLD:
        posture = "conserve"
    else:
        posture = "comfortable"

    return {
        "posture": posture,
        "score": round(min(1.0, max(0.0, effective_ratio)), 4),
        "enforced": enforced,
        "daily_tokens": daily_tokens,
        "weekly_tokens": weekly_tokens,
        "rolling_24h_tokens": r24,
        "rolling_7d_tokens": r7d,
        "rolling_daily_cap": daily_cap,
        "rolling_weekly_cap": weekly_cap,
        "rolling_24h_ratio": round(r24_ratio, 4),
        "rolling_7d_ratio": round(r7d_ratio, 4),
        "effective_ratio": round(effective_ratio, 4),
    }


def compute_relational_cadence(
    *,
    last_relational_turn_utc: Optional[str] = None,
    solitary_pulse_streak: int = 0,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Purely neutral descriptive relational cadence (ZERO badness score)."""
    now = now_utc or datetime.now(timezone.utc)
    dt = parse_utc_timestamp(last_relational_turn_utc)
    hours_since: Optional[float] = None
    iso_clean: Optional[str] = None
    if dt is not None:
        hours_since = round(max(0.0, (now - dt).total_seconds() / 3600.0), 2)
        iso_clean = dt.isoformat()
    return {
        "hours_since_relational": hours_since,
        "solitary_pulse_streak": max(0, int(solitary_pulse_streak or 0)),
        "last_relational_turn_utc": iso_clean,
    }


def is_decay_anomalous(decay_dim: Mapping[str, Any]) -> bool:
    if not isinstance(decay_dim, Mapping):
        return False
    if bool(decay_dim.get("observed_at_wake", False)):
        return False
    pruned = int(decay_dim.get("pruned_edges", 0) or 0)
    score = float(decay_dim.get("score", 0.0) or 0.0)
    return bool(pruned > 0 or score >= 0.15)


def collect_anomalies(dimensions: Mapping[str, Any]) -> List[str]:
    """Returns canonical list of non-nominal dimension names."""
    if not isinstance(dimensions, Mapping):
        return []
    anomalies: List[str] = []

    hb = dimensions.get("household_budget") or {}
    if isinstance(hb, Mapping) and str(hb.get("posture", "unbounded")) in ("conserve", "cap_reached"):
        anomalies.append("household_budget")

    tf = dimensions.get("token_fatigue") or {}
    if isinstance(tf, Mapping) and float(tf.get("score", 0.0) or 0.0) >= 0.50:
        anomalies.append("token_fatigue")

    ih = dimensions.get("instrument_health") or {}
    if isinstance(ih, Mapping) and str(ih.get("status", "nominal")) != "nominal":
        anomalies.append("instrument_health")

    et = dimensions.get("epistemic_tension") or {}
    if isinstance(et, Mapping) and int(et.get("tension_count", 0) or 0) > 0:
        anomalies.append("epistemic_tension")

    dd = dimensions.get("decay_delta") or {}
    if isinstance(dd, Mapping) and is_decay_anomalous(dd):
        anomalies.append("decay_delta")

    sp = dimensions.get("stagnation_pressure") or {}
    if isinstance(sp, Mapping) and float(sp.get("score", 0.0) or 0.0) > 0.0:
        anomalies.append("stagnation_pressure")

    return anomalies


def _extract_wing_rooms(top_drawers: Sequence[Any]) -> str:
    """Extracts concise unique wing/room labels for wake line (no long drawer IDs)."""
    seen: List[str] = []
    for item in top_drawers[:3]:
        label = ""
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            label = f"{item[1]}/{item[2]}"
        elif isinstance(item, str):
            idx = item.rfind("(")
            end = item.rfind(")")
            if idx >= 0 and end > idx:
                label = item[idx + 1 : end].strip()
        if label and label not in seen:
            seen.append(label)
    return ", ".join(seen[:2])


def render_anomaly_wake_summary(
    signals: Mapping[str, Any],
    *,
    compact: bool = False,
    max_chars: int = DEFAULT_WAKE_LINE_MAX_CHARS,
) -> str:
    """Renders a bounded 1-line `[Interoception: ...]` wake summary ONLY on anomalies.

    Anomaly-Only Waking Hygiene (2026-12-02 Section 7.1 #5):
    - Returns `""` (0 lines / 0 tokens) when disabled or when all 6 dimensions are nominal.
    - Returns a single line `<= effective_max_chars` ONLY when >= 1 dimension is anomalous.
    """
    if not isinstance(signals, Mapping):
        return ""
    if signals.get("enabled") is False:
        return ""

    dims = signals.get("dimensions")
    if not isinstance(dims, Mapping):
        return ""

    anomalous = collect_anomalies(dims)
    if not anomalous:
        return ""

    segments: List[str] = []

    if "household_budget" in anomalous:
        hb = dims.get("household_budget") or {}
        posture = str(hb.get("posture", "conserve"))
        r24 = float(hb.get("rolling_24h_ratio", 0.0) or 0.0)
        r7d = float(hb.get("rolling_7d_ratio", 0.0) or 0.0)
        if r24 >= r7d and int(hb.get("rolling_daily_cap", 0) or 0) > 0:
            pct_str = f"{r24 * 100.0:.0f}%/24h"
        elif int(hb.get("rolling_weekly_cap", 0) or 0) > 0:
            pct_str = f"{r7d * 100.0:.0f}%/7d"
        else:
            pct_str = f"{float(hb.get('effective_ratio', 0.0) or 0.0) * 100.0:.0f}%"
        label = "CAP REACHED" if posture == "cap_reached" else "conserve"
        segments.append(f"Budget {label} ({pct_str})")

    if "token_fatigue" in anomalous:
        tf = dims.get("token_fatigue") or {}
        pct = float(tf.get("score", 0.0) or 0.0) * 100.0
        burn = float(tf.get("burn_velocity_tok_per_turn", 0.0) or 0.0)
        if not compact and burn >= 100.0:
            burn_str = f"{burn / 1000.0:.1f}k/t" if burn >= 1000.0 else f"{burn:.0f}/t"
            segments.append(f"Fatigue {pct:.0f}% ({burn_str})")
        else:
            segments.append(f"Fatigue {pct:.0f}%")

    if "instrument_health" in anomalous:
        ih = dims.get("instrument_health") or {}
        st = str(ih.get("status", "degraded"))
        sync_errs = int(ih.get("sync_errors", 0) or 0)
        stale = ih.get("stale_sensors") or []
        m_only = int(ih.get("mention_only_channels", 0) or 0)
        if st == "degraded":
            where = f": {','.join(stale[:2])}" if stale else ""
            segments.append(f"Sensors degraded ({sync_errs} err{where})")
        else:
            segments.append(f"Sensors blind_spots ({m_only} filtered)")

    if "epistemic_tension" in anomalous:
        et = dims.get("epistemic_tension") or {}
        sc = float(et.get("score", 0.0) or 0.0)
        parts = []
        c_cnt = int(et.get("contradictions", 0) or 0)
        p_cnt = int(et.get("pred_errors", 0) or 0)
        l_cnt = int(et.get("low_conf_inner", 0) or 0)
        ai_c = int(et.get("ai_contradicted", 0) or 0)
        ai_oc = et.get("ai_overconfidence_spheres") or []
        if c_cnt:
            parts.append(f"{c_cnt} dialectic" + ("s" if c_cnt != 1 else ""))
        if p_cnt:
            parts.append(f"{p_cnt} pred err")
        if ai_c:
            parts.append(f"{ai_c} pred miss")
        if ai_oc:
            parts.append("inferred overconf")
        if l_cnt:
            parts.append(f"{l_cnt} low-conf")
        detail = f" ({', '.join(parts)})" if (parts and not compact) else ""
        segments.append(f"Tension {sc:.2f}{detail}")

    if "decay_delta" in anomalous:
        dd = dims.get("decay_delta") or {}
        hrs = float(dd.get("elapsed_minutes", 0.0) or 0.0) / 60.0
        pruned = int(dd.get("pruned_edges", 0) or 0)
        weakened = int(dd.get("weakened_edges", 0) or 0)
        wr = _extract_wing_rooms(dd.get("top_faded_drawers") or [])
        if pruned > 0:
            wr_part = f": {wr}" if (wr and not compact) else ""
            segments.append(f"Decay {hrs:.1f}h ({pruned} pruned{wr_part})")
        else:
            segments.append(f"Decay {hrs:.1f}h ({weakened} weakened)")

    if "stagnation_pressure" in anomalous:
        sp = dims.get("stagnation_pressure") or {}
        sc = float(sp.get("score", 0.0) or 0.0)
        parts = []
        if int(sp.get("dup_cmds", 0) or 0):
            parts.append(f"{sp['dup_cmds']} loop")
        if int(sp.get("deferred_tasks", 0) or 0):
            parts.append(f"{sp['deferred_tasks']} deferred")
        if int(sp.get("orphaned_goals", 0) or 0):
            parts.append(f"{sp['orphaned_goals']} orphan")
        if int(sp.get("stale_stm", 0) or 0):
            parts.append(f"{sp['stale_stm']} stale STM")
        detail = f" ({', '.join(parts[:2])})" if (parts and not compact) else ""
        segments.append(f"Stagnation {sc:.2f}{detail}")

    if not segments:
        return ""

    cfg_max = max(64, int(max_chars or DEFAULT_WAKE_LINE_MAX_CHARS))
    eff_max = max(80, cfg_max // 2) if compact else cfg_max

    raw_line = "[Interoception: " + " | ".join(segments) + "]"
    raw_line = " ".join(raw_line.splitlines()).strip()
    if len(raw_line) <= eff_max:
        return raw_line
    # Trim cleanly while preserving closing bracket
    avail = max(4, eff_max - 4)
    return raw_line[:avail].rstrip(" |,:") + "...]"


def format_bearings_interoception_block(signals: Mapping[str, Any]) -> str:
    """Renders the full 6-dimension + neutral cadence + Autonomous Sleep breakdown for Trajectory_get_bearings."""
    if not isinstance(signals, Mapping) or signals.get("enabled") is False:
        return ""
    dims = signals.get("dimensions")
    if not isinstance(dims, Mapping):
        return ""

    tf = dims.get("token_fatigue") or {}
    et = dims.get("epistemic_tension") or {}
    dd = dims.get("decay_delta") or {}
    sp = dims.get("stagnation_pressure") or {}
    ih = dims.get("instrument_health") or {}
    hb = dims.get("household_budget") or {}
    cadence = signals.get("relational_cadence") or {}
    sleep_sync = signals.get("sleep_cycle") or {}
    custom = signals.get("custom_organ_signals") or {}

    lines = ["--- Digital Interoception ---"]

    # 1. Token Fatigue & Burn Velocity
    tf_pct = float(tf.get("score", 0.0) or 0.0) * 100.0
    burn = float(tf.get("burn_velocity_tok_per_turn", 0.0) or 0.0)
    burn_str = f"{burn:,.1f} tok/turn" if burn > 0 else "0 tok/turn"
    lines.append(
        f"1. Token Fatigue: {tf_pct:.1f}% ({tf.get('band', 'low')}) | Burn velocity: {burn_str}"
    )

    # 2. Epistemic Tension
    et_score = float(et.get("score", 0.0) or 0.0)
    lines.append(
        f"2. Epistemic Tension: {et_score:.2f} ({et.get('band', 'nominal')}) | "
        f"contradictions={int(et.get('contradictions', 0) or 0)}, "
        f"pred_errors={int(et.get('pred_errors', 0) or 0)}, "
        f"low_conf_inner={int(et.get('low_conf_inner', 0) or 0)}"
    )
    et_culprits = et.get("culprits") or []
    if et_culprits:
        lines.append(f"   Active tensions: {'; '.join(str(c) for c in et_culprits[:4])}")

    # 3. Felt Temporal Decay Delta
    dd_elapsed = float(dd.get("elapsed_minutes", 0.0) or 0.0)
    dd_hrs = dd_elapsed / 60.0
    dd_pruned = int(dd.get("pruned_edges", 0) or 0)
    dd_weak = int(dd.get("weakened_edges", 0) or 0)
    dd_lost = float(dd.get("total_weight_lost", 0.0) or 0.0)
    lines.append(
        f"3. Temporal Decay Delta: {float(dd.get('score', 0.0) or 0.0):.2f} ({dd.get('band', 'none')}) | "
        f"elapsed={dd_hrs:.1f}h ({dd_elapsed:.0f}m), weakened={dd_weak}, pruned={dd_pruned}, "
        f"weight_lost={dd_lost:.2f}"
    )
    top_faded = dd.get("top_faded_drawers") or []
    if top_faded:
        lines.append(f"   Top faded drawers: {', '.join(str(d) for d in top_faded[:3])}")

    # 4. Stagnation / Loop Pressure
    sp_score = float(sp.get("score", 0.0) or 0.0)
    lines.append(
        f"4. Stagnation Pressure: {sp_score:.2f} ({sp.get('band', 'nominal')}) | "
        f"deferred_tasks={int(sp.get('deferred_tasks', 0) or 0)}, "
        f"orphaned_goals={int(sp.get('orphaned_goals', 0) or 0)}, "
        f"stale_stm={int(sp.get('stale_stm', 0) or 0)}, "
        f"dup_cmds={int(sp.get('dup_cmds', 0) or 0)}"
    )
    sp_culprits = sp.get("culprits") or []
    if sp_culprits:
        lines.append(f"   Stagnation culprits: {'; '.join(str(c) for c in sp_culprits[:4])}")

    # 5. Instrument & Channel Health
    ih_status = str(ih.get("status", "nominal"))
    ih_errs = int(ih.get("sync_errors", 0) or 0)
    ih_m_only = int(ih.get("mention_only_channels", 0) or 0)
    stale_s = ih.get("stale_sensors") or []
    lines.append(
        f"5. Instrument Health: {ih_status} | sync_errors={ih_errs}, "
        f"mention_only_channels={ih_m_only}"
        + (f", stale_sensors={','.join(stale_s)}" if stale_s else "")
    )
    ih_anom = ih.get("anomalies") or []
    if ih_anom:
        lines.append(f"   Sensor anomalies: {'; '.join(str(a) for a in ih_anom[:4])}")

    # 6. Rolling Household Budget Posture
    hb_posture = str(hb.get("posture", "unbounded"))
    r24_tok = int(hb.get("rolling_24h_tokens", 0) or 0)
    r7d_tok = int(hb.get("rolling_7d_tokens", 0) or 0)
    d_cap = int(hb.get("rolling_daily_cap", 0) or 0)
    w_cap = int(hb.get("rolling_weekly_cap", 0) or 0)
    cap_parts = []
    if d_cap > 0:
        cap_parts.append(f"24h={r24_tok:,}/{d_cap:,} ({float(hb.get('rolling_24h_ratio', 0.0) or 0.0) * 100.0:.0f}%)")
    else:
        cap_parts.append(f"24h={r24_tok:,} (unbounded)")
    if w_cap > 0:
        cap_parts.append(f"7d={r7d_tok:,}/{w_cap:,} ({float(hb.get('rolling_7d_ratio', 0.0) or 0.0) * 100.0:.0f}%)")
    else:
        cap_parts.append(f"7d={r7d_tok:,} (unbounded)")
    lines.append(f"6. Household Budget: {hb_posture} | {' | '.join(cap_parts)}")

    # Neutral Descriptive Relational Cadence (NO negative score)
    hrs_rel = cadence.get("hours_since_relational")
    hrs_str = f"{float(hrs_rel):.1f}h" if isinstance(hrs_rel, (int, float)) else "unrecorded"
    streak = int(cadence.get("solitary_pulse_streak", 0) or 0)
    lines.append(
        f"Relational Cadence (neutral): since S2..S4={hrs_str} | solitary_pulse_streak={streak}"
    )

    # Live Autonomous Sleep Cycle Sync
    if isinstance(sleep_sync, Mapping) and sleep_sync:
        qh_active = bool(sleep_sync.get("in_quiet_hours", False))
        qh_win = str(sleep_sync.get("quiet_hours_window", "22:00-06:00"))
        qh_state = f"active ({qh_win})" if qh_active else f"inactive ({qh_win})"
        latch = sleep_sync.get("sleep_latch")
        if isinstance(latch, Mapping) and latch.get("after_idle_minutes"):
            latch_str = f"armed ({float(latch['after_idle_minutes']):g}m idle)"
            if latch.get("reason"):
                latch_str += f" — {latch['reason']}"
        else:
            latch_str = "none"
        idle_min = sleep_sync.get("idle_minutes")
        idle_str = f"{float(idle_min):.1f}m" if isinstance(idle_min, (int, float)) else "0.0m"
        pressure = float(sleep_sync.get("pressure", 0.0) or 0.0)
        lines.append(
            f"Autonomous Sleep Sync: pressure={pressure:.2f} | quiet_hours={qh_state} | "
            f"idle={idle_str} | deferred_latch={latch_str}"
        )

    if isinstance(custom, Mapping) and custom:
        summary_parts = [f"{k}={json.dumps(v, sort_keys=True)[:80]}" for k, v in sorted(custom.items())]
        lines.append(f"Custom Interoception Organs: {'; '.join(summary_parts[:3])}")

    return "\n".join(lines)
