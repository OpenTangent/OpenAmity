"""Selective Closed-Loop Empathic Active Inference Ledger (`mempalace/predictions.json`).

Open Amity v0.4.1 — Step 10:
- Agent-private, opt-in epistemic expectation & calibration ledger supporting
  `S1:Self` (`perspective="Self"`) alongside `S2..S10` perspectives.
- Atomic persistence via `atomic_json_write()` guarded by `state_barrier(state_root(palace_path))`.
- Fail-closed corrupt-file quarantine (`predictions.json.corrupt.<UTC_timestamp>` + `RuntimeError`).
- Advisory-only overconfidence guardrail: when `inferred` predictions in a sphere have
  `count >= 5` and `mean(stated_confidence) - mean(outcome_score) > threshold`, emits an
  honest structured advisory warning — NEVER hard-clamps `stated_confidence` (hard-clamping
  hides miscalibration and corrupts Brier scoring).
- Graceful neutral expiry: past-due pending predictions transition to `status="expired"`,
  excluded from accuracy/Brier scoring while tracked in `expired_count` / `expired_ratio`.
"""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from config import paths
from core.file_utils import atomic_json_write
from core.state_barrier import state_barrier, state_root

logger = logging.getLogger("core.active_inference")

PREDICTIONS_SCHEMA_VERSION = 1

VALID_BASES: Tuple[str, ...] = ("stated", "observed", "inferred")
VALID_STATUSES: Tuple[str, ...] = ("pending", "calibrated", "expired")
VALID_OUTCOMES: Tuple[str, ...] = ("confirmed", "partially_off", "contradicted")
OUTCOME_SCORES: Dict[str, float] = {
    "confirmed": 1.0,
    "partially_off": 0.5,
    "contradicted": 0.0,
}

DEFAULT_MAX_PENDING_PER_ENTITY = 3
MAX_GLOBAL_PENDING = 25
MAX_RETAINED_CLOSED = 200
DEFAULT_TTL_DAYS = 14
DEFAULT_OVERCONFIDENCE_THRESHOLD = 0.25
OVERCONFIDENCE_MIN_COUNT = 5
RECENT_CONTRADICTED_WINDOW_DAYS = 7.0

MAX_EXPECTED_STATE_CHARS = 600
MAX_CALIBRATION_LESSON_CHARS = 600
MAX_CONTEXT_TAG_CHARS = 80

_OA_UID_RE = re.compile(r"^\+oa-[a-z0-9]{4}-[a-z0-9]{4}$", re.IGNORECASE)
_PHONE_LIKE_RE = re.compile(r"^\+?[0-9][0-9\-\s\(\)]{5,}$")
_WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Timestamp & Normalization Helpers
# ---------------------------------------------------------------------------

def _utc_now(now_utc: Optional[datetime] = None) -> datetime:
    if now_utc is None:
        return datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(timezone.utc)


def _format_utc_iso(dt: datetime) -> str:
    return _utc_now(dt).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_utc_iso(raw: Any) -> Optional[datetime]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, datetime):
        return _utc_now(raw)
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return _utc_now(dt)
    except ValueError:
        return None


def _clean_phone_digits(raw: str) -> str:
    cleaned = raw.strip().lower()
    for suffix in ("@s.whatsapp.net", "@c.us", "@g.us", "@lid"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
    digits = re.sub(r"[^0-9]", "", cleaned)
    return digits.lstrip("0")


def normalize_perspective_key(name: Any) -> str:
    """Normalizes an entity perspective, handle, or UID for deterministic matching."""
    if name is None:
        return ""
    s = _WHITESPACE_RE.sub(" ", str(name).strip())
    if not s:
        return ""
    # Strip leading '@' for social handles (e.g. '@alice' -> 'alice'), but keep emails intact
    if s.startswith("@") and "@" not in s[1:]:
        s = s[1:].strip()
    return s.lower()


def _is_special_identifier(norm_key: str) -> bool:
    """Returns True for UIDs, emails, or phone-like tokens that must match strictly."""
    if not norm_key:
        return True
    if _OA_UID_RE.match(norm_key):
        return True
    if "@" in norm_key:
        return True
    if _PHONE_LIKE_RE.match(norm_key):
        return True
    return False


def match_perspective(prediction_perspective: str, candidates: Sequence[str]) -> bool:
    """Determines whether a prediction's perspective matches any interlocutor candidate.

    Supports:
    - Exact normalized name / alias / handle / `+OA-XXXX-XXXX` UID match.
    - Clean first-name / full-name pair match (e.g. `"Alice"` <-> `"Alice Smith"`,
      min 3 chars for first name) while rejecting cross-entity collisions
      (`"Alice Jones"` NEVER matches `"Alice Smith"`, `"Alice"` NEVER matches `"Bob"`).
    - Strict `"Self"` isolation (matches ONLY `"Self"`).
    """
    pred_key = normalize_perspective_key(prediction_perspective)
    if not pred_key:
        return False

    pred_special = _is_special_identifier(pred_key)
    pred_parts = pred_key.split()

    for raw_cand in candidates or ():
        cand_key = normalize_perspective_key(raw_cand)
        if not cand_key:
            continue
        if pred_key == cand_key:
            return True
        if pred_key == "self" or cand_key == "self":
            continue
        if pred_special or _is_special_identifier(cand_key):
            # Allow phone-number normalized comparison if both are phone-like
            if _PHONE_LIKE_RE.match(pred_key) and _PHONE_LIKE_RE.match(cand_key):
                p_dig = _clean_phone_digits(pred_key)
                c_dig = _clean_phone_digits(cand_key)
                if p_dig and c_dig and p_dig == c_dig:
                    return True
            continue

        cand_parts = cand_key.split()
        # First-name <-> Full-name matching (only when one side is a single token >= 3 chars
        # and the other side is a multi-token full name sharing that exact first token)
        if len(pred_parts) == 1 and len(cand_parts) >= 2:
            if len(pred_parts[0]) >= 3 and cand_parts[0] == pred_parts[0]:
                return True
        elif len(cand_parts) == 1 and len(pred_parts) >= 2:
            if len(cand_parts[0]) >= 3 and pred_parts[0] == cand_parts[0]:
                return True

    return False


def expand_interlocutor_candidates(
    raw_candidates: Sequence[Any],
    *,
    address_book: Any = None,
) -> List[str]:
    """Expands interlocutor candidate tokens with matching `AddressBookManager` aliases/handles."""
    ordered: List[str] = []
    seen_norm: set = set()

    def _add(val: Any) -> None:
        if val is None or isinstance(val, bool):
            return
        s = _WHITESPACE_RE.sub(" ", str(val).strip())
        if not s:
            return
        nk = normalize_perspective_key(s)
        if nk and nk not in seen_norm:
            seen_norm.add(nk)
            ordered.append(s)

    for raw in raw_candidates or ():
        _add(raw)

    if address_book is not None and ordered:
        contacts: List[Dict[str, Any]] = []
        try:
            if hasattr(address_book, "list_all") and callable(address_book.list_all):
                raw_contacts = address_book.list_all()
                if isinstance(raw_contacts, list):
                    contacts = [c for c in raw_contacts if isinstance(c, Mapping)]
        except Exception:
            contacts = []

        seed_keys = list(ordered)
        for contact in contacts:
            c_tokens: List[str] = []
            c_name = str(contact.get("name") or "").strip()
            c_phone = str(contact.get("phone_number") or "").strip()
            if c_name:
                c_tokens.append(c_name)
            if c_phone:
                c_tokens.append(c_phone)
            custom = contact.get("custom_fields")
            if isinstance(custom, Mapping):
                for ck, cv in custom.items():
                    ck_low = str(ck or "").strip().lower()
                    if ck_low in (
                        "alias",
                        "aliases",
                        "nickname",
                        "handle",
                        "email",
                        "uid",
                        "agent_uid",
                        "mastodon",
                        "moltbook",
                        "whatsapp",
                        "username",
                    ):
                        if isinstance(cv, list):
                            for item in cv:
                                if str(item or "").strip():
                                    c_tokens.append(str(item).strip())
                        elif str(cv or "").strip():
                            c_tokens.append(str(cv).strip())

            # Check if any contact token matches any seed candidate
            matched_contact = any(match_perspective(tok, seed_keys) for tok in c_tokens)
            if not matched_contact and c_phone:
                c_dig = _clean_phone_digits(c_phone)
                if c_dig and len(c_dig) >= 6:
                    for sk in seed_keys:
                        s_dig = _clean_phone_digits(sk)
                        if s_dig and (s_dig == c_dig or s_dig.endswith(c_dig) or c_dig.endswith(s_dig)):
                            matched_contact = True
                            break

            if matched_contact:
                for tok in c_tokens:
                    _add(tok)

    return ordered


# ---------------------------------------------------------------------------
# Calibration Stats Helpers
# ---------------------------------------------------------------------------

def _empty_bucket() -> Dict[str, Any]:
    return {
        "count": 0,
        "score_sum": 0.0,
        "conf_sum": 0.0,
        "brier_sum": 0.0,
    }


def _empty_sphere_bucket() -> Dict[str, Any]:
    return {
        "count": 0,
        "score_sum": 0.0,
        "conf_sum": 0.0,
        "brier_sum": 0.0,
        "by_basis": {b: _empty_bucket() for b in VALID_BASES},
    }


def _empty_calibration_stats() -> Dict[str, Any]:
    return {
        "by_basis": {b: _empty_bucket() for b in VALID_BASES},
        "by_sphere": {},
        "expired_count": 0,
        "calibrated_count": 0,
    }


def _empty_store() -> Dict[str, Any]:
    return {
        "schema_version": PREDICTIONS_SCHEMA_VERSION,
        "predictions": [],
        "calibration_stats": _empty_calibration_stats(),
    }


def _add_to_bucket(bucket: Dict[str, Any], stated_conf: float, outcome_score: float, brier: float) -> None:
    bucket["count"] = int(bucket.get("count", 0) or 0) + 1
    bucket["score_sum"] = round(float(bucket.get("score_sum", 0.0) or 0.0) + outcome_score, 6)
    bucket["conf_sum"] = round(float(bucket.get("conf_sum", 0.0) or 0.0) + stated_conf, 6)
    bucket["brier_sum"] = round(float(bucket.get("brier_sum", 0.0) or 0.0) + brier, 6)


def _summarize_bucket(bucket: Mapping[str, Any]) -> Dict[str, Any]:
    cnt = max(0, int(bucket.get("count", 0) or 0))
    score_sum = float(bucket.get("score_sum", 0.0) or 0.0)
    conf_sum = float(bucket.get("conf_sum", 0.0) or 0.0)
    brier_sum = float(bucket.get("brier_sum", 0.0) or 0.0)
    if cnt > 0:
        mean_conf = conf_sum / cnt
        mean_out = score_sum / cnt
        mean_brier = brier_sum / cnt
        bias = mean_conf - mean_out
    else:
        mean_conf = mean_out = mean_brier = bias = 0.0
    return {
        "count": cnt,
        "score_sum": round(score_sum, 6),
        "conf_sum": round(conf_sum, 6),
        "brier_sum": round(brier_sum, 6),
        "mean_confidence": round(mean_conf, 4),
        "mean_outcome": round(mean_out, 4),
        "bias": round(bias, 4),
        "mean_brier": round(mean_brier, 6),
    }


def _hydrate_stats(data: Dict[str, Any]) -> Dict[str, Any]:
    """Ensures `calibration_stats` has full v1 shape and backfills from records if empty."""
    raw_stats = data.get("calibration_stats")
    stats = _empty_calibration_stats()
    if isinstance(raw_stats, Mapping):
        raw_basis = raw_stats.get("by_basis")
        if isinstance(raw_basis, Mapping):
            for b in VALID_BASES:
                if isinstance(raw_basis.get(b), Mapping):
                    stats["by_basis"][b] = {
                        "count": max(0, int(raw_basis[b].get("count", 0) or 0)),
                        "score_sum": float(raw_basis[b].get("score_sum", 0.0) or 0.0),
                        "conf_sum": float(raw_basis[b].get("conf_sum", 0.0) or 0.0),
                        "brier_sum": float(raw_basis[b].get("brier_sum", 0.0) or 0.0),
                    }
        raw_sphere = raw_stats.get("by_sphere")
        if isinstance(raw_sphere, Mapping):
            for sk, sv in raw_sphere.items():
                if not isinstance(sv, Mapping):
                    continue
                sb = _empty_sphere_bucket()
                sb["count"] = max(0, int(sv.get("count", 0) or 0))
                sb["score_sum"] = float(sv.get("score_sum", 0.0) or 0.0)
                sb["conf_sum"] = float(sv.get("conf_sum", 0.0) or 0.0)
                sb["brier_sum"] = float(sv.get("brier_sum", 0.0) or 0.0)
                sv_basis = sv.get("by_basis")
                if isinstance(sv_basis, Mapping):
                    for b in VALID_BASES:
                        if isinstance(sv_basis.get(b), Mapping):
                            sb["by_basis"][b] = {
                                "count": max(0, int(sv_basis[b].get("count", 0) or 0)),
                                "score_sum": float(sv_basis[b].get("score_sum", 0.0) or 0.0),
                                "conf_sum": float(sv_basis[b].get("conf_sum", 0.0) or 0.0),
                                "brier_sum": float(sv_basis[b].get("brier_sum", 0.0) or 0.0),
                            }
                stats["by_sphere"][str(sk)] = sb
        stats["expired_count"] = max(0, int(raw_stats.get("expired_count", 0) or 0))
        stats["calibrated_count"] = max(0, int(raw_stats.get("calibrated_count", 0) or 0))

    # Backfill stats if predictions exist on disk with calibrated/expired items but counters are 0
    preds = data.get("predictions") or []
    basis_total = sum(int(stats["by_basis"][b]["count"]) for b in VALID_BASES)
    if stats["calibrated_count"] == 0 and basis_total == 0:
        recomputed = _empty_calibration_stats()
        found_any = False
        for item in preds:
            if not isinstance(item, Mapping):
                continue
            st = str(item.get("status") or "").strip().lower()
            if st == "calibrated":
                found_any = True
                basis = str(item.get("basis") or "inferred").strip().lower()
                if basis not in VALID_BASES:
                    basis = "inferred"
                try:
                    sc = max(0.0, min(1.0, float(item.get("stated_confidence", 0.5))))
                except (TypeError, ValueError):
                    sc = 0.5
                out = str(item.get("outcome") or "").strip().lower()
                oscore = item.get("outcome_score")
                if not isinstance(oscore, (int, float)) or isinstance(oscore, bool):
                    oscore = OUTCOME_SCORES.get(out, 0.0)
                oscore_f = max(0.0, min(1.0, float(oscore)))
                brier = item.get("brier_score")
                if not isinstance(brier, (int, float)) or isinstance(brier, bool):
                    brier_f = round((sc - oscore_f) ** 2, 6)
                else:
                    brier_f = round(max(0.0, min(1.0, float(brier))), 6)
                try:
                    sp_key = str(max(1, min(10, int(item.get("sphere_level", 2) or 2))))
                except (TypeError, ValueError):
                    sp_key = "2"
                _record_calibrated_in_stats(recomputed, basis=basis, sphere_key=sp_key, stated_conf=sc, outcome_score=oscore_f, brier=brier_f)
            elif st == "expired":
                found_any = True
                recomputed["expired_count"] += 1
        if found_any:
            # Preserve higher existing expired_count if explicitly set
            recomputed["expired_count"] = max(recomputed["expired_count"], stats["expired_count"])
            stats = recomputed
    elif stats["calibrated_count"] == 0 and basis_total > 0:
        stats["calibrated_count"] = basis_total

    data["calibration_stats"] = stats
    return stats


def _record_calibrated_in_stats(
    stats: Dict[str, Any],
    *,
    basis: str,
    sphere_key: str,
    stated_conf: float,
    outcome_score: float,
    brier: float,
) -> None:
    _add_to_bucket(stats["by_basis"][basis], stated_conf, outcome_score, brier)
    sp_map = stats.setdefault("by_sphere", {})
    if sphere_key not in sp_map or not isinstance(sp_map[sphere_key], dict):
        sp_map[sphere_key] = _empty_sphere_bucket()
    if "by_basis" not in sp_map[sphere_key]:
        sp_map[sphere_key]["by_basis"] = {b: _empty_bucket() for b in VALID_BASES}
    _add_to_bucket(sp_map[sphere_key], stated_conf, outcome_score, brier)
    _add_to_bucket(sp_map[sphere_key]["by_basis"][basis], stated_conf, outcome_score, brier)
    stats["calibrated_count"] = int(stats.get("calibrated_count", 0) or 0) + 1


# ---------------------------------------------------------------------------
# PredictionLedger
# ---------------------------------------------------------------------------

class PredictionLedger:
    """Agent-private `mempalace/predictions.json` ledger with atomic barrier writes."""

    def __init__(
        self,
        *,
        palace_path: Optional[str] = None,
        agent_id: Optional[str] = None,
        settings_manager: Any = None,
    ) -> None:
        self.agent_id = str(agent_id or "default")
        if palace_path and isinstance(palace_path, (str, Path)):
            self.palace_path = os.path.abspath(str(palace_path))
        else:
            self.palace_path = os.path.abspath(
                os.path.join(paths.get_base_dir_for(self.agent_id), "mempalace")
            )
        self.predictions_path = os.path.join(self.palace_path, "predictions.json")
        self.lock_root = state_root(self.palace_path)
        self.settings_manager = settings_manager
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Settings Helpers
    # ------------------------------------------------------------------
    def _setting(self, key: str, default: Any) -> Any:
        sm = self.settings_manager
        if sm is not None and hasattr(sm, "get"):
            try:
                val = sm.get(key, default)
                return default if val is None else val
            except Exception:
                return default
        return default

    @property
    def enabled(self) -> bool:
        return bool(self._setting("core.empathy.active_inference_enabled", True))

    @property
    def max_pending_per_entity(self) -> int:
        raw = self._setting("core.empathy.max_pending_per_entity", DEFAULT_MAX_PENDING_PER_ENTITY)
        try:
            return max(1, min(MAX_GLOBAL_PENDING, int(raw)))
        except (TypeError, ValueError):
            return DEFAULT_MAX_PENDING_PER_ENTITY

    @property
    def default_ttl_days(self) -> int:
        raw = self._setting("core.empathy.default_ttl_days", DEFAULT_TTL_DAYS)
        try:
            return max(1, min(365, int(raw)))
        except (TypeError, ValueError):
            return DEFAULT_TTL_DAYS

    @property
    def overconfidence_threshold(self) -> float:
        raw = self._setting("core.empathy.overconfidence_threshold", DEFAULT_OVERCONFIDENCE_THRESHOLD)
        try:
            val = float(raw)
            if not math.isfinite(val):
                return DEFAULT_OVERCONFIDENCE_THRESHOLD
            return max(0.05, min(0.95, val))
        except (TypeError, ValueError):
            return DEFAULT_OVERCONFIDENCE_THRESHOLD

    # ------------------------------------------------------------------
    # Fail-Closed Load / Quarantine / Save
    # ------------------------------------------------------------------
    def _quarantine_corrupt(self, reason: str) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = f"{self.predictions_path}.corrupt.{stamp}"
        if os.path.exists(target):
            target = f"{target}_{uuid.uuid4().hex[:6]}"
        try:
            if os.path.exists(self.predictions_path):
                os.replace(self.predictions_path, target)
        except OSError as move_err:
            logger.error(f"PredictionLedger failed quarantining {self.predictions_path}: {move_err}")
        raise RuntimeError(
            f"Corrupt predictions ledger quarantined to '{os.path.basename(target)}': {reason}"
        )

    def _validate_structure(self, raw: Any) -> Dict[str, Any]:
        if not isinstance(raw, dict):
            self._quarantine_corrupt(f"expected JSON object root, got {type(raw).__name__}")
        preds = raw.get("predictions")
        if not isinstance(preds, list):
            self._quarantine_corrupt("missing or non-list 'predictions' field")
        for idx, item in enumerate(preds):
            if not isinstance(item, dict):
                self._quarantine_corrupt(f"prediction entry #{idx} is not a JSON object")
            if not str(item.get("id") or "").strip() or not str(item.get("perspective") or "").strip():
                self._quarantine_corrupt(f"prediction entry #{idx} missing required 'id' or 'perspective'")
        stats = raw.get("calibration_stats")
        if stats is not None and not isinstance(stats, dict):
            self._quarantine_corrupt("'calibration_stats' must be a JSON object")
        data = dict(raw)
        data["schema_version"] = int(data.get("schema_version") or PREDICTIONS_SCHEMA_VERSION)
        _hydrate_stats(data)
        return data

    def _load_unlocked(self) -> Dict[str, Any]:
        if not os.path.isfile(self.predictions_path):
            return _empty_store()
        try:
            with open(self.predictions_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except json.JSONDecodeError as exc:
            self._quarantine_corrupt(f"invalid JSON ({exc})")
        except OSError as exc:
            raise RuntimeError(f"Failed reading predictions ledger at {self.predictions_path}: {exc}") from exc
        return self._validate_structure(raw)

    def _save_unlocked(self, data: Dict[str, Any]) -> None:
        os.makedirs(self.palace_path, exist_ok=True)
        atomic_json_write(self.predictions_path, data)

    @staticmethod
    def _prune_closed(data: Dict[str, Any]) -> int:
        preds = data.get("predictions") or []
        pending = [p for p in preds if str(p.get("status") or "").lower() == "pending"]
        closed = [p for p in preds if str(p.get("status") or "").lower() != "pending"]
        if len(closed) <= MAX_RETAINED_CLOSED:
            return 0
        # Sort closed oldest-first by calibrated_at / expires_at / created_at and keep newest 200
        closed.sort(
            key=lambda p: (
                str(p.get("calibrated_at") or p.get("expires_at") or p.get("created_at") or ""),
                str(p.get("id") or ""),
            )
        )
        pruned = len(closed) - MAX_RETAINED_CLOSED
        kept_closed = closed[-MAX_RETAINED_CLOSED:]
        data["predictions"] = kept_closed + pending
        return pruned

    @staticmethod
    def _apply_expiry_in_memory(data: Dict[str, Any], ref_now: datetime) -> List[str]:
        expired_ids: List[str] = []
        stats = _hydrate_stats(data)
        for item in data.get("predictions") or []:
            if str(item.get("status") or "").strip().lower() != "pending":
                continue
            exp_dt = parse_utc_iso(item.get("expires_at"))
            if exp_dt is not None and exp_dt <= ref_now:
                item["status"] = "expired"
                expired_ids.append(str(item.get("id") or ""))
                stats["expired_count"] = int(stats.get("expired_count", 0) or 0) + 1
        return expired_ids

    # ------------------------------------------------------------------
    # Public Core API
    # ------------------------------------------------------------------
    def register_prediction(
        self,
        *,
        perspective: str,
        expected_state: str,
        basis: str,
        stated_confidence: float,
        sphere_level: Optional[int] = None,
        context_tag: str = "",
        ttl_days: Optional[int] = None,
        prior_drawer_id: str = "",
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Registers a new falsifiable pending prediction in `mempalace/predictions.json`.

        `stated_confidence` is ALWAYS stored verbatim (never hard-clamped by overconfidence guard).
        """
        persp = _WHITESPACE_RE.sub(" ", str(perspective or "").strip())
        if not persp:
            raise ValueError("perspective is required and cannot be empty.")

        exp_state = _WHITESPACE_RE.sub(" ", str(expected_state or "").strip())
        if not exp_state:
            raise ValueError("expected_state is required and cannot be empty.")
        if len(exp_state) > MAX_EXPECTED_STATE_CHARS:
            exp_state = exp_state[: MAX_EXPECTED_STATE_CHARS - 3].rstrip() + "..."

        basis_norm = str(basis or "").strip().lower()
        if basis_norm not in VALID_BASES:
            raise ValueError(f"Invalid basis '{basis}'. Must be one of: {', '.join(VALID_BASES)}.")

        if isinstance(stated_confidence, bool) or not isinstance(stated_confidence, (int, float)):
            raise ValueError(f"stated_confidence must be a number in [0.0, 1.0], got {stated_confidence!r}.")
        conf_val = float(stated_confidence)
        if not math.isfinite(conf_val) or conf_val < 0.0 or conf_val > 1.0:
            raise ValueError(f"stated_confidence must be in [0.0, 1.0], got {stated_confidence!r}.")
        conf_val = round(conf_val, 6)

        if sphere_level is None:
            eff_sphere = 1 if persp.lower() == "self" else 2
        else:
            if isinstance(sphere_level, bool) or not isinstance(sphere_level, int):
                raise ValueError(f"sphere_level must be an integer in [1, 10], got {sphere_level!r}.")
            eff_sphere = max(1, min(10, sphere_level))
        if persp.lower() == "self":
            eff_sphere = 1

        if ttl_days is None:
            eff_ttl = self.default_ttl_days
        else:
            if isinstance(ttl_days, bool) or not isinstance(ttl_days, (int, float)):
                raise ValueError(f"ttl_days must be a positive integer, got {ttl_days!r}.")
            if not math.isfinite(float(ttl_days)):
                raise ValueError(f"ttl_days must be a finite positive integer, got {ttl_days!r}.")
            eff_ttl = max(1, min(365, int(ttl_days)))

        clean_tag = _WHITESPACE_RE.sub(" ", str(context_tag or "").strip())[:MAX_CONTEXT_TAG_CHARS]
        clean_prior = str(prior_drawer_id or "").strip()

        ref_now = _utc_now(now_utc)
        created_iso = _format_utc_iso(ref_now)
        expires_iso = _format_utc_iso(ref_now + timedelta(days=eff_ttl))

        with self._lock, state_barrier(self.lock_root):
            data = self._load_unlocked()
            self._apply_expiry_in_memory(data, ref_now)

            pending_all = [
                p for p in data["predictions"]
                if str(p.get("status") or "").lower() == "pending"
            ]
            if len(pending_all) >= MAX_GLOBAL_PENDING:
                raise ValueError(
                    f"Global pending prediction limit reached ({MAX_GLOBAL_PENDING}). "
                    "Calibrate or let stale predictions expire before adding new ones."
                )

            norm_target = normalize_perspective_key(persp)
            entity_pending = [
                p for p in pending_all
                if normalize_perspective_key(p.get("perspective")) == norm_target
            ]
            per_entity_cap = self.max_pending_per_entity
            if len(entity_pending) >= per_entity_cap:
                raise ValueError(
                    f"Pending prediction limit reached for '{persp}' ({per_entity_cap} max). "
                    "Calibrate an existing prediction for this perspective before adding another."
                )

            existing_ids = {str(p.get("id") or "") for p in data["predictions"]}
            pred_id = f"pred_{uuid.uuid4().hex[:8]}"
            while pred_id in existing_ids:
                pred_id = f"pred_{uuid.uuid4().hex[:8]}"

            record: Dict[str, Any] = {
                "id": pred_id,
                "perspective": persp,
                "sphere_level": eff_sphere,
                "expected_state": exp_state,
                "basis": basis_norm,
                "stated_confidence": conf_val,
                "context_tag": clean_tag,
                "created_at": created_iso,
                "expires_at": expires_iso,
                "status": "pending",
                "outcome": None,
                "outcome_score": None,
                "brier_score": None,
                "calibration_lesson": "",
                "calibrated_at": None,
                "evidence_ref": "",
                "prior_drawer_id": clean_prior,
            }
            data["predictions"].append(record)
            self._prune_closed(data)
            self._save_unlocked(data)
            return copy.deepcopy(record)

    def calibrate_prediction(
        self,
        prediction_id: str,
        outcome: str,
        lesson: str = "",
        *,
        evidence_ref: str = "",
        prior_drawer_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Calibrates a pending prediction against an observed outcome and computes Brier score."""
        pid = str(prediction_id or "").strip()
        if not pid:
            raise ValueError("prediction_id is required.")

        out_norm = str(outcome or "").strip().lower()
        if out_norm not in VALID_OUTCOMES:
            raise ValueError(
                f"Invalid outcome '{outcome}'. Must be one of: {', '.join(VALID_OUTCOMES)}."
            )

        clean_lesson = _WHITESPACE_RE.sub(" ", str(lesson or "").strip())
        if len(clean_lesson) > MAX_CALIBRATION_LESSON_CHARS:
            clean_lesson = clean_lesson[: MAX_CALIBRATION_LESSON_CHARS - 3].rstrip() + "..."
        clean_ev = str(evidence_ref or "").strip()
        ref_now = _utc_now(now_utc)
        now_iso = _format_utc_iso(ref_now)

        with self._lock, state_barrier(self.lock_root):
            data = self._load_unlocked()
            stats = _hydrate_stats(data)

            target: Optional[Dict[str, Any]] = None
            for item in data["predictions"]:
                if str(item.get("id") or "") == pid:
                    target = item
                    break

            if target is None:
                raise KeyError(f"Prediction '{pid}' not found.")

            cur_status = str(target.get("status") or "").strip().lower()
            if cur_status == "calibrated":
                raise ValueError(f"Prediction '{pid}' is already calibrated (outcome={target.get('outcome')}).")
            if cur_status == "expired":
                raise ValueError(f"Prediction '{pid}' already expired and cannot be calibrated.")

            stated_conf = float(target.get("stated_confidence", 0.5))
            outcome_score = OUTCOME_SCORES[out_norm]
            brier_score = round((stated_conf - outcome_score) ** 2, 6)

            target["status"] = "calibrated"
            target["outcome"] = out_norm
            target["outcome_score"] = outcome_score
            target["brier_score"] = brier_score
            target["calibration_lesson"] = clean_lesson
            target["calibrated_at"] = now_iso
            if clean_ev:
                target["evidence_ref"] = clean_ev
            if prior_drawer_id is not None and str(prior_drawer_id).strip():
                target["prior_drawer_id"] = str(prior_drawer_id).strip()

            basis = str(target.get("basis") or "inferred").strip().lower()
            if basis not in VALID_BASES:
                basis = "inferred"
            sp_key = str(max(1, min(10, int(target.get("sphere_level", 2) or 2))))
            _record_calibrated_in_stats(
                stats,
                basis=basis,
                sphere_key=sp_key,
                stated_conf=stated_conf,
                outcome_score=outcome_score,
                brier=brier_score,
            )

            self._prune_closed(data)
            self._save_unlocked(data)
            return copy.deepcopy(target)

    def expire_stale_predictions(self, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
        """Deterministically transitions past-due `pending` predictions to neutral `expired`."""
        ref_now = _utc_now(now_utc)
        with self._lock, state_barrier(self.lock_root):
            if not os.path.isfile(self.predictions_path):
                return {
                    "expired_now": 0,
                    "expired_ids": [],
                    "pending_remaining": 0,
                    "expired_count": 0,
                    "calibrated_count": 0,
                    "expired_ratio": 0.0,
                }
            data = self._load_unlocked()
            expired_ids = self._apply_expiry_in_memory(data, ref_now)
            if expired_ids:
                self._prune_closed(data)
                self._save_unlocked(data)
            stats = _hydrate_stats(data)
            pending_rem = sum(
                1 for p in data["predictions"]
                if str(p.get("status") or "").lower() == "pending"
            )
            exp_cnt = int(stats.get("expired_count", 0) or 0)
            cal_cnt = int(stats.get("calibrated_count", 0) or 0)
            exp_ratio = round(exp_cnt / max(1, cal_cnt + exp_cnt), 4)
            return {
                "expired_now": len(expired_ids),
                "expired_ids": expired_ids,
                "pending_remaining": pending_rem,
                "expired_count": exp_cnt,
                "calibrated_count": cal_cnt,
                "expired_ratio": exp_ratio,
            }

    def get_pending_for_interlocutor(
        self,
        candidates: Sequence[str],
        limit: int = 2,
        *,
        now_utc: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Returns up to `limit` active non-expired pending predictions matching `candidates`.

        Ordered by highest `stated_confidence` first, then nearest `expires_at`.
        """
        clean_cands = [str(c).strip() for c in (candidates or ()) if str(c or "").strip()]
        if not clean_cands or limit <= 0:
            return []

        ref_now = _utc_now(now_utc)
        with self._lock, state_barrier(self.lock_root):
            if not os.path.isfile(self.predictions_path):
                return []
            data = self._load_unlocked()
            matches: List[Dict[str, Any]] = []
            for item in data["predictions"]:
                if str(item.get("status") or "").lower() != "pending":
                    continue
                exp_dt = parse_utc_iso(item.get("expires_at"))
                if exp_dt is not None and exp_dt <= ref_now:
                    continue
                if match_perspective(str(item.get("perspective") or ""), clean_cands):
                    matches.append(copy.deepcopy(item))

        matches.sort(
            key=lambda p: (
                -float(p.get("stated_confidence", 0.0) or 0.0),
                str(p.get("expires_at") or ""),
                str(p.get("created_at") or ""),
                str(p.get("id") or ""),
            )
        )
        return matches[: int(limit)]

    def get_pending_for_perspective(
        self,
        perspective: str,
        limit: int = 2,
        *,
        now_utc: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        return self.get_pending_for_interlocutor([perspective], limit=limit, now_utc=now_utc)

    def list_pending(
        self,
        *,
        perspective: Optional[str] = None,
        limit: int = 25,
        now_utc: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Lists active non-expired pending predictions, optionally filtered by perspective."""
        ref_now = _utc_now(now_utc)
        eff_limit = max(1, min(MAX_GLOBAL_PENDING, int(limit or MAX_GLOBAL_PENDING)))
        with self._lock, state_barrier(self.lock_root):
            if not os.path.isfile(self.predictions_path):
                return []
            data = self._load_unlocked()
            out: List[Dict[str, Any]] = []
            for item in data["predictions"]:
                if str(item.get("status") or "").lower() != "pending":
                    continue
                exp_dt = parse_utc_iso(item.get("expires_at"))
                if exp_dt is not None and exp_dt <= ref_now:
                    continue
                if perspective and not match_perspective(str(item.get("perspective") or ""), [perspective]):
                    continue
                out.append(copy.deepcopy(item))

        out.sort(
            key=lambda p: (
                -float(p.get("stated_confidence", 0.0) or 0.0),
                str(p.get("expires_at") or ""),
                str(p.get("created_at") or ""),
                str(p.get("id") or ""),
            )
        )
        return out[:eff_limit]

    def _evaluate_overconfidence_from_stats(
        self,
        stats: Mapping[str, Any],
        *,
        sphere_level: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        eff_thresh = self.overconfidence_threshold if threshold is None else max(0.05, min(0.95, float(threshold)))
        if sphere_level is not None:
            sp_key = str(max(1, min(10, int(sphere_level))))
            sp_entry = (stats.get("by_sphere") or {}).get(sp_key) or {}
            bucket = (sp_entry.get("by_basis") or {}).get("inferred") or _empty_bucket()
            scope_label = f"S{sp_key}"
        else:
            bucket = (stats.get("by_basis") or {}).get("inferred") or _empty_bucket()
            scope_label = "global"

        summary = _summarize_bucket(bucket)
        cnt = summary["count"]
        mean_conf = summary["mean_confidence"]
        mean_out = summary["mean_outcome"]
        bias = summary["bias"]
        mean_brier = summary["mean_brier"]

        triggered = bool(cnt >= OVERCONFIDENCE_MIN_COUNT and bias > eff_thresh)
        suggested_ceiling: Optional[float] = None
        advisory_message = ""
        if triggered:
            suggested_ceiling = round(max(0.30, min(0.85, mean_out + 0.15)), 2)
            advisory_message = (
                f"Calibration Advisory ({scope_label} inferred): Overconfidence detected across "
                f"{cnt} calibrated inferred predictions (mean stated_confidence={mean_conf:.2f} vs "
                f"mean outcome={mean_out:.2f}, bias=+{bias:.2f} > {eff_thresh:.2f}, "
                f"mean Brier={mean_brier:.3f}). Your stated confidence was recorded verbatim "
                f"(never hard-clamped), but consider lowering inferred certainty toward <= {suggested_ceiling:.2f} "
                f"or gathering stated/observed evidence."
            )

        return {
            "triggered": triggered,
            "sphere_level": sphere_level,
            "count": cnt,
            "mean_confidence": mean_conf,
            "mean_outcome": mean_out,
            "bias": bias,
            "mean_brier": mean_brier,
            "threshold": round(eff_thresh, 4),
            "suggested_confidence_ceiling": suggested_ceiling,
            "advisory_message": advisory_message,
        }

    def inferred_overconfidence_guard(
        self,
        sphere_level: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Checks advisory overconfidence guard on `inferred` predictions (NEVER hard-clamps)."""
        eff_thresh = self.overconfidence_threshold if threshold is None else max(0.05, min(0.95, float(threshold)))
        with self._lock, state_barrier(self.lock_root):
            if not os.path.isfile(self.predictions_path):
                return {
                    "triggered": False,
                    "sphere_level": sphere_level,
                    "count": 0,
                    "mean_confidence": 0.0,
                    "mean_outcome": 0.0,
                    "bias": 0.0,
                    "mean_brier": 0.0,
                    "threshold": round(eff_thresh, 4),
                    "suggested_confidence_ceiling": None,
                    "advisory_message": "",
                }
            data = self._load_unlocked()
            stats = _hydrate_stats(data)
            return self._evaluate_overconfidence_from_stats(
                stats,
                sphere_level=sphere_level,
                threshold=eff_thresh,
            )

    def get_calibration_summary(self, *, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
        """Returns comprehensive calibration statistics, Brier score, bias, expiry ratio, and advisories."""
        ref_now = _utc_now(now_utc)
        with self._lock, state_barrier(self.lock_root):
            if not os.path.isfile(self.predictions_path):
                data = _empty_store()
            else:
                data = self._load_unlocked()
            stats = _hydrate_stats(data)

            pending_count = 0
            recent_contradicted = 0
            cutoff_sec = RECENT_CONTRADICTED_WINDOW_DAYS * 86400.0
            for item in data["predictions"]:
                st = str(item.get("status") or "").lower()
                if st == "pending":
                    exp_dt = parse_utc_iso(item.get("expires_at"))
                    if exp_dt is None or exp_dt > ref_now:
                        pending_count += 1
                elif st == "calibrated" and str(item.get("outcome") or "").lower() == "contradicted":
                    cal_dt = parse_utc_iso(item.get("calibrated_at"))
                    if cal_dt is None or (ref_now - cal_dt).total_seconds() <= cutoff_sec:
                        recent_contradicted += 1

            by_basis_out = {
                b: _summarize_bucket(stats["by_basis"].get(b) or _empty_bucket())
                for b in VALID_BASES
            }
            by_sphere_out: Dict[str, Any] = {}
            overconf_warnings: List[Dict[str, Any]] = []
            overconf_spheres: List[int] = []
            max_overconf_bias = 0.0

            for sp_key in sorted(stats.get("by_sphere", {}).keys(), key=lambda x: int(x) if str(x).isdigit() else 99):
                sp_raw = stats["by_sphere"][sp_key]
                sp_sum = _summarize_bucket(sp_raw)
                sp_sum["by_basis"] = {
                    b: _summarize_bucket((sp_raw.get("by_basis") or {}).get(b) or _empty_bucket())
                    for b in VALID_BASES
                }
                by_sphere_out[str(sp_key)] = sp_sum
                if str(sp_key).isdigit():
                    sp_int = int(sp_key)
                    adv = self._evaluate_overconfidence_from_stats(stats, sphere_level=sp_int)
                    if adv["triggered"]:
                        overconf_spheres.append(sp_int)
                        overconf_warnings.append(adv)
                        max_overconf_bias = max(max_overconf_bias, float(adv["bias"]))

            total_cal = int(stats.get("calibrated_count", 0) or 0)
            total_exp = int(stats.get("expired_count", 0) or 0)
            total_conf = sum(by_basis_out[b]["conf_sum"] for b in VALID_BASES)
            total_score = sum(by_basis_out[b]["score_sum"] for b in VALID_BASES)
            total_brier = sum(by_basis_out[b]["brier_sum"] for b in VALID_BASES)
            total_n = sum(by_basis_out[b]["count"] for b in VALID_BASES)

            if total_n > 0:
                mean_conf = round(total_conf / total_n, 4)
                mean_out = round(total_score / total_n, 4)
                mean_brier = round(total_brier / total_n, 6)
                bias = round(mean_conf - mean_out, 4)
            else:
                mean_conf = mean_out = mean_brier = bias = 0.0

            expired_ratio = round(total_exp / max(1, total_cal + total_exp), 4)

            return {
                "schema_version": PREDICTIONS_SCHEMA_VERSION,
                "pending_count": pending_count,
                "calibrated_count": total_cal,
                "expired_count": total_exp,
                "expired_ratio": expired_ratio,
                "mean_confidence": mean_conf,
                "mean_outcome": mean_out,
                "bias": bias,
                "mean_brier": mean_brier,
                "by_basis": by_basis_out,
                "by_sphere": by_sphere_out,
                "overconfidence_warnings": overconf_warnings,
                "inferred_overconfidence_spheres": sorted(overconf_spheres),
                "max_inferred_overconfidence_bias": round(max_overconf_bias, 4),
                "recent_contradicted_count": recent_contradicted,
            }

    def get_telemetry_summary(self, *, now_utc: Optional[datetime] = None) -> Dict[str, Any]:
        """Returns strictly non-PII scalar metrics for Interoception & TelemetryStore."""
        summary = self.get_calibration_summary(now_utc=now_utc)
        return {
            "pending_count": int(summary["pending_count"]),
            "calibrated_count": int(summary["calibrated_count"]),
            "expired_count": int(summary["expired_count"]),
            "expired_ratio": float(summary["expired_ratio"]),
            "mean_brier": float(summary["mean_brier"]),
            "inferred_overconfidence_spheres": list(summary["inferred_overconfidence_spheres"]),
            "max_inferred_overconfidence_bias": float(summary["max_inferred_overconfidence_bias"]),
            "recent_contradicted_count": int(summary["recent_contradicted_count"]),
        }
