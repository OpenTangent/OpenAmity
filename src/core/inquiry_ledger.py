"""Unified Aporetic Inquiry & Ethical Casebook Ledger (`inquiries.json` + `inquiries.db`).

Open Amity v0.4.1 — Step 09:
- Dual-store persistence inside `<app_data_dir>/agents/<agent_id>/`:
  * `inquiries.json`: canonical human-inspectable ledger written via `atomic_json_write()`.
  * `inquiries.db`: SQLite WAL indexed store (`inquiries`, `inquiry_revisions`, `inquiry_links`)
    with indexes on `(status, domain, sphere_level)` and `last_surfaced_at`.
- All mutations execute under `state_barrier(state_root(base_dir))` + reentrant thread lock.
- Corrupt `inquiries.json` is quarantined to `inquiries.json.corrupt.<timestamp>` without
  dropping `inquiries.db`, rebuilding `inquiries.json` from `inquiries.db` when intact.
- Consolidates living philosophical questions and cross-sphere ethical collisions
  (`domain="ethics"` + structured `ethical_case` payload) into one unified ledger.
"""

from __future__ import annotations

import contextlib
import copy
from datetime import datetime, timedelta, timezone
import json
import logging
import math
import os
import shutil
import sqlite3
import threading
import time
import uuid
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from config import paths
from core.file_utils import atomic_json_write
from core.state_barrier import state_barrier, state_root

logger = logging.getLogger("core.inquiry_ledger")

SCHEMA_VERSION = 1

VALID_DOMAINS: Tuple[str, ...] = (
    "self",
    "ethics",
    "existence",
    "perception",
    "epistemology",
    "custom",
)
VALID_STATUSES: Tuple[str, ...] = (
    "germinating",
    "active",
    "deepened",
    "dormant",
)
VALID_EVIDENCE_STANCES: Tuple[str, ...] = (
    "supports",
    "contradicts",
    "refines",
)
VALID_PROVENANCE_ORIGINS: Tuple[str, ...] = (
    "sleep_beat_3",
    "human_dialogue",
    "peer_chatroom",
    "shadow_audit",
    "self",
)
VALID_CASE_STATUSES: Tuple[str, ...] = (
    "deliberated",
    "reviewed",
)

DEFAULT_MAX_ACTIVE = 6
MAX_WORKING_THESES = 4
MAX_COUNTER_ARGUMENTS = 6
MAX_REVISION_HISTORY = 50
DEFAULT_SETPOINT_WEIGHT_CAP = 0.30


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    if not raw or not isinstance(raw, str):
        return None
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
        return None


def validate_sphere_level(value: Any, *, field_name: str = "sphere_level") -> int:
    """Strictly validates that `value` is an integer in `[1, 10]` (rejects booleans/floats)."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{field_name} must be an integer in [1, 10], got {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{field_name} must be an integer in [1, 10], got {value!r}")
        ival = int(value)
    elif isinstance(value, int):
        ival = value
    elif isinstance(value, str) and value.strip().lstrip("+-").isdigit():
        ival = int(value.strip())
    else:
        raise ValueError(f"{field_name} must be an integer in [1, 10], got {value!r}")
    if not (1 <= ival <= 10):
        raise ValueError(f"{field_name} must be in [1, 10], got {ival}")
    return ival


def validate_domain(value: Any) -> str:
    norm = str(value or "").strip().lower()
    if norm not in VALID_DOMAINS:
        raise ValueError(
            f"Invalid inquiry domain {value!r}. Must be one of: {', '.join(VALID_DOMAINS)}."
        )
    return norm


def validate_status(value: Any) -> str:
    norm = str(value or "").strip().lower()
    if norm == "completed":
        raise ValueError(
            "Invalid inquiry status 'completed': aporetic inquiries embody non-closure and have no "
            "'completed' state. Transition resolved conjectures to 'dormant' with a synthesis note "
            "or open a successor inquiry."
        )
    if norm not in VALID_STATUSES:
        raise ValueError(
            f"Invalid inquiry status {value!r}. Must be one of: {', '.join(VALID_STATUSES)}."
        )
    return norm


def validate_stance(value: Any) -> str:
    norm = str(value or "").strip().lower()
    if norm not in VALID_EVIDENCE_STANCES:
        raise ValueError(
            f"Invalid evidence stance {value!r}. Must be one of: {', '.join(VALID_EVIDENCE_STANCES)}."
        )
    return norm


def validate_case_status(value: Any) -> str:
    norm = str(value or "").strip().lower()
    if norm not in VALID_CASE_STATUSES:
        raise ValueError(
            f"Invalid ethical case_status {value!r}. Must be one of: {', '.join(VALID_CASE_STATUSES)}."
        )
    return norm


def _normalize_string_list(items: Any) -> List[str]:
    if items is None:
        return []
    if isinstance(items, str):
        s = items.strip()
        return [s] if s else []
    if isinstance(items, (list, tuple)):
        out: List[str] = []
        for item in items:
            s = str(item or "").strip()
            if s and s not in out:
                out.append(s)
        return out
    raise ValueError(f"Expected a list of strings, got {type(items).__name__}")


def _normalize_confidence(value: Any, default: float = 0.5) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"confidence must be a float in [0.0, 1.0], got {value!r}")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"confidence must be a float in [0.0, 1.0], got {value!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"confidence must be finite, got {value!r}")
    return round(max(0.0, min(1.0, fval)), 4)


def _normalize_provenance(raw: Any, *, default_origin: str = "self") -> Dict[str, Optional[str]]:
    origin = default_origin if default_origin in VALID_PROVENANCE_ORIGINS else "self"
    peer_uid: Optional[str] = None
    message_ref: Optional[str] = None
    if isinstance(raw, Mapping):
        cand_origin = str(raw.get("origin") or origin).strip().lower()
        if cand_origin not in VALID_PROVENANCE_ORIGINS:
            raise ValueError(
                f"Invalid provenance.origin {cand_origin!r}. Must be one of: {', '.join(VALID_PROVENANCE_ORIGINS)}."
            )
        origin = cand_origin
        pu = raw.get("peer_uid")
        peer_uid = str(pu).strip() if pu is not None and str(pu).strip() else None
        mr = raw.get("message_ref")
        message_ref = str(mr).strip() if mr is not None and str(mr).strip() else None
    elif isinstance(raw, str) and raw.strip():
        cand_origin = raw.strip().lower()
        if cand_origin not in VALID_PROVENANCE_ORIGINS:
            raise ValueError(
                f"Invalid provenance.origin {cand_origin!r}. Must be one of: {', '.join(VALID_PROVENANCE_ORIGINS)}."
            )
        origin = cand_origin
    return {
        "origin": origin,
        "peer_uid": peer_uid,
        "message_ref": message_ref,
    }


def _normalize_working_theses(raw: Any, now_iso: str) -> List[Dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError("working_theses must be a list of thesis objects or strings")
    theses: List[Dict[str, Any]] = []
    seen_ids = set()
    for idx, item in enumerate(raw, 1):
        if isinstance(item, str):
            claim = item.strip()
            if not claim:
                continue
            tid = f"th_{idx:02d}"
            while tid in seen_ids:
                tid = f"th_{uuid.uuid4().hex[:6]}"
            seen_ids.add(tid)
            theses.append({
                "id": tid,
                "claim": claim,
                "confidence": 0.5,
                "updated_at": now_iso,
            })
        elif isinstance(item, Mapping):
            claim = str(item.get("claim") or "").strip()
            if not claim:
                raise ValueError("Each working thesis must have a non-empty 'claim'.")
            tid = str(item.get("id") or f"th_{idx:02d}").strip()
            if tid in seen_ids:
                tid = f"th_{uuid.uuid4().hex[:6]}"
            seen_ids.add(tid)
            theses.append({
                "id": tid,
                "claim": claim,
                "confidence": _normalize_confidence(item.get("confidence", 0.5)),
                "updated_at": str(item.get("updated_at") or now_iso),
            })
        else:
            raise ValueError(f"Invalid working thesis entry: {item!r}")
    if len(theses) > MAX_WORKING_THESES:
        raise ValueError(
            f"Too many working_theses ({len(theses)} > {MAX_WORKING_THESES}). "
            "Revise or consolidate an existing thesis instead."
        )
    return theses


def _normalize_ethical_case(raw: Any) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("ethical_case must be a mapping")

    raw_spheres = raw.get("competing_spheres")
    if not isinstance(raw_spheres, (list, tuple)) or not raw_spheres:
        raise ValueError("ethical_case.competing_spheres must be a non-empty list of {sphere, stake} entries.")

    competing_spheres: List[Dict[str, Any]] = []
    for entry in raw_spheres:
        if not isinstance(entry, Mapping):
            raise ValueError(f"Each competing_spheres entry must be a dict with 'sphere' and 'stake', got {entry!r}")
        sp = validate_sphere_level(entry.get("sphere"), field_name="competing_spheres[].sphere")
        stake = str(entry.get("stake") or "").strip()
        if not stake:
            raise ValueError("Each competing_spheres entry must include a non-empty 'stake'.")
        competing_spheres.append({"sphere": sp, "stake": stake})

    case_id = str(raw.get("case_id") or f"case_{uuid.uuid4().hex[:8]}").strip()
    frameworks = _normalize_string_list(raw.get("frameworks_considered"))
    decision_made = str(raw.get("decision_made") or "").strip()
    dissenting = str(raw.get("dissenting_consideration") or "").strip()

    raw_ripples = raw.get("predicted_ripples", "")
    if isinstance(raw_ripples, (list, tuple)):
        predicted_ripples: Any = _normalize_string_list(raw_ripples)
    else:
        predicted_ripples = str(raw_ripples or "").strip()

    review_after_raw = raw.get("review_after")
    review_after = str(review_after_raw).strip() if review_after_raw is not None and str(review_after_raw).strip() else None
    retrospective_outcome = str(raw.get("retrospective_outcome") or "").strip()
    case_status = validate_case_status(raw.get("case_status", "deliberated"))

    out: Dict[str, Any] = {
        "case_id": case_id,
        "competing_spheres": competing_spheres,
        "frameworks_considered": frameworks,
        "decision_made": decision_made,
        "dissenting_consideration": dissenting,
        "predicted_ripples": predicted_ripples,
        "review_after": review_after,
        "retrospective_outcome": retrospective_outcome,
        "case_status": case_status,
    }
    if raw.get("reviewed_at"):
        out["reviewed_at"] = str(raw["reviewed_at"])
    return out


class InquiryLedgerManager:
    """Per-agent dual-store manager for the Unified Aporetic Inquiry & Ethical Casebook Ledger."""

    def __init__(
        self,
        agent_id: Optional[str] = None,
        data_dir: Optional[str] = None,
        *,
        max_active: Optional[int] = None,
        settings_manager: Optional[Any] = None,
    ) -> None:
        self.agent_id = agent_id
        self.base_dir = data_dir or paths.get_base_dir_for(agent_id)
        os.makedirs(self.base_dir, exist_ok=True)
        self.file_path = os.path.join(self.base_dir, "inquiries.json")
        self.db_path = os.path.join(self.base_dir, "inquiries.db")
        self._explicit_max_active = max_active
        self._settings_manager = settings_manager
        self._lock = threading.RLock()
        self._init_db()

    def _get_max_active(self) -> int:
        if self._explicit_max_active is not None:
            return max(1, int(self._explicit_max_active))
        sm = self._settings_manager
        if sm is not None and hasattr(sm, "get"):
            try:
                val = sm.get("core.inquiry.max_active", DEFAULT_MAX_ACTIVE)
                if val is not None and not isinstance(val, bool):
                    return max(1, int(val))
            except (TypeError, ValueError):
                pass
        return DEFAULT_MAX_ACTIVE

    @contextlib.contextmanager
    def _connect(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with state_barrier(state_root(self.base_dir)), self._lock:
            self._init_db_unlocked()

    def _init_db_unlocked(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inquiries (
                    id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    sphere_level INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    working_theses_json TEXT NOT NULL DEFAULT '[]',
                    counter_arguments_json TEXT NOT NULL DEFAULT '[]',
                    falsifiers_json TEXT NOT NULL DEFAULT '[]',
                    provenance_json TEXT NOT NULL DEFAULT '{}',
                    ethical_case_json TEXT,
                    linked_drawers_json TEXT NOT NULL DEFAULT '[]',
                    last_surfaced_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inquiry_revisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    inquiry_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    action TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    trigger TEXT NOT NULL DEFAULT 'self',
                    FOREIGN KEY (inquiry_id) REFERENCES inquiries(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inquiry_links (
                    inquiry_id TEXT NOT NULL,
                    drawer_id TEXT NOT NULL,
                    stance TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (inquiry_id, drawer_id, stance),
                    FOREIGN KEY (inquiry_id) REFERENCES inquiries(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_inquiries_status_domain_sphere "
                "ON inquiries(status, domain, sphere_level)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_inquiries_last_surfaced "
                "ON inquiries(last_surfaced_at)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_inquiry_revisions_inq "
                "ON inquiry_revisions(inquiry_id, timestamp)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_inquiry_links_inq "
                "ON inquiry_links(inquiry_id)"
            )

    @staticmethod
    def _default_document() -> Dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "inquiries": []}

    def _quarantine_corrupt_json_unlocked(self, reason: str) -> str:
        ts = int(time.time())
        quarantine_path = f"{self.file_path}.corrupt.{ts}"
        if os.path.exists(quarantine_path):
            quarantine_path = f"{self.file_path}.corrupt.{ts}.{uuid.uuid4().hex[:6]}"
        try:
            shutil.copy2(self.file_path, quarantine_path)
            os.remove(self.file_path)
        except OSError:
            try:
                os.replace(self.file_path, quarantine_path)
            except OSError:
                pass
        logger.warning(
            f"InquiryLedgerManager: Quarantined corrupt inquiries.json to '{quarantine_path}' ({reason}); "
            "preserving inquiries.db for recovery."
        )
        return quarantine_path

    def _load_inquiries_from_db_unlocked(self) -> Optional[List[Dict[str, Any]]]:
        if not os.path.isfile(self.db_path):
            return None
        try:
            with self._connect() as conn:
                chk = conn.execute("PRAGMA integrity_check").fetchone()
                if not chk or str(chk[0]).lower() != "ok":
                    return None
                rows = conn.execute(
                    "SELECT * FROM inquiries ORDER BY created_at ASC, id ASC"
                ).fetchall()
                rev_rows = conn.execute(
                    "SELECT inquiry_id, timestamp, action, summary, trigger "
                    "FROM inquiry_revisions ORDER BY id ASC"
                ).fetchall()
                link_rows = conn.execute(
                    "SELECT inquiry_id, drawer_id, stance, note, created_at "
                    "FROM inquiry_links ORDER BY created_at ASC, drawer_id ASC"
                ).fetchall()
        except sqlite3.Error as exc:
            logger.warning(f"InquiryLedgerManager: Could not recover from inquiries.db: {exc}")
            return None

        revs_by_id: Dict[str, List[Dict[str, Any]]] = {}
        for r in rev_rows:
            revs_by_id.setdefault(str(r["inquiry_id"]), []).append({
                "timestamp": str(r["timestamp"]),
                "action": str(r["action"]),
                "summary": str(r["summary"]),
                "trigger": str(r["trigger"]),
            })

        links_by_id: Dict[str, List[Dict[str, Any]]] = {}
        for l in link_rows:
            links_by_id.setdefault(str(l["inquiry_id"]), []).append({
                "drawer_id": str(l["drawer_id"]),
                "stance": str(l["stance"]),
                "note": str(l["note"]),
                "created_at": str(l["created_at"]),
            })

        out: List[Dict[str, Any]] = []
        for row in rows:
            inq_id = str(row["id"])
            try:
                theses = json.loads(row["working_theses_json"] or "[]")
            except Exception:
                theses = []
            try:
                counters = json.loads(row["counter_arguments_json"] or "[]")
            except Exception:
                counters = []
            try:
                falsifiers = json.loads(row["falsifiers_json"] or "[]")
            except Exception:
                falsifiers = []
            try:
                prov = json.loads(row["provenance_json"] or "{}")
            except Exception:
                prov = {"origin": "self", "peer_uid": None, "message_ref": None}
            try:
                eth = json.loads(row["ethical_case_json"]) if row["ethical_case_json"] else None
            except Exception:
                eth = None
            try:
                linked = json.loads(row["linked_drawers_json"] or "[]")
            except Exception:
                linked = []

            revs = revs_by_id.get(inq_id, [])[-MAX_REVISION_HISTORY:]
            links = links_by_id.get(inq_id, [])
            for lk in links:
                if lk["drawer_id"] not in linked:
                    linked.append(lk["drawer_id"])

            record: Dict[str, Any] = {
                "id": inq_id,
                "question": str(row["question"]),
                "domain": str(row["domain"]),
                "sphere_level": int(row["sphere_level"]),
                "status": str(row["status"]),
                "working_theses": theses if isinstance(theses, list) else [],
                "counter_arguments": counters if isinstance(counters, list) else [],
                "falsifiers": falsifiers if isinstance(falsifiers, list) else [],
                "provenance": _normalize_provenance(prov),
                "ethical_case": eth if isinstance(eth, dict) else None,
                "linked_drawers": linked if isinstance(linked, list) else [],
                "evidence_links": links,
                "revision_history": revs,
                "last_surfaced_at": row["last_surfaced_at"],
                "created_at": str(row["created_at"]),
                "updated_at": str(row["updated_at"]),
            }
            out.append(record)
        return out

    def _normalize_loaded_record(self, raw: Mapping[str, Any]) -> Dict[str, Any]:
        now_iso = _utc_now_iso()
        inq_id = str(raw.get("id") or f"inq_{uuid.uuid4().hex[:8]}").strip()
        question = str(raw.get("question") or "").strip()
        domain = str(raw.get("domain") or "self").strip().lower()
        if domain not in VALID_DOMAINS:
            domain = "custom"
        try:
            sphere = validate_sphere_level(raw.get("sphere_level", 1))
        except ValueError:
            sphere = 1
        status = str(raw.get("status") or "germinating").strip().lower()
        if status not in VALID_STATUSES:
            status = "dormant"

        theses = raw.get("working_theses")
        if not isinstance(theses, list):
            theses = []
        counters = raw.get("counter_arguments")
        if not isinstance(counters, list):
            counters = []
        falsifiers = raw.get("falsifiers")
        if not isinstance(falsifiers, list):
            falsifiers = []
        try:
            prov = _normalize_provenance(raw.get("provenance"))
        except ValueError:
            prov = {"origin": "self", "peer_uid": None, "message_ref": None}
        eth = raw.get("ethical_case") if isinstance(raw.get("ethical_case"), dict) else None
        linked = _normalize_string_list(raw.get("linked_drawers"))
        raw_links = raw.get("evidence_links")
        links: List[Dict[str, Any]] = []
        if isinstance(raw_links, list):
            for lk in raw_links:
                if not isinstance(lk, Mapping):
                    continue
                did = str(lk.get("drawer_id") or "").strip()
                st = str(lk.get("stance") or "supports").strip().lower()
                if did and st in VALID_EVIDENCE_STANCES:
                    links.append({
                        "drawer_id": did,
                        "stance": st,
                        "note": str(lk.get("note") or "").strip(),
                        "created_at": str(lk.get("created_at") or now_iso),
                    })
                    if did not in linked:
                        linked.append(did)

        raw_revs = raw.get("revision_history")
        revs: List[Dict[str, Any]] = []
        if isinstance(raw_revs, list):
            for rv in raw_revs[-MAX_REVISION_HISTORY:]:
                if isinstance(rv, Mapping):
                    revs.append({
                        "timestamp": str(rv.get("timestamp") or now_iso),
                        "action": str(rv.get("action") or "updated"),
                        "summary": str(rv.get("summary") or ""),
                        "trigger": str(rv.get("trigger") or "self"),
                    })

        created_at = str(raw.get("created_at") or now_iso)
        updated_at = str(raw.get("updated_at") or created_at)
        last_surfaced_at = raw.get("last_surfaced_at")
        if last_surfaced_at is not None:
            last_surfaced_at = str(last_surfaced_at).strip() or None

        return {
            "id": inq_id,
            "question": question,
            "domain": domain,
            "sphere_level": sphere,
            "status": status,
            "working_theses": theses[:MAX_WORKING_THESES],
            "counter_arguments": [str(c).strip() for c in counters if str(c or "").strip()][:MAX_COUNTER_ARGUMENTS],
            "falsifiers": [str(f).strip() for f in falsifiers if str(f or "").strip()],
            "provenance": prov,
            "ethical_case": eth,
            "linked_drawers": linked,
            "evidence_links": links,
            "revision_history": revs[-MAX_REVISION_HISTORY:],
            "last_surfaced_at": last_surfaced_at,
            "created_at": created_at,
            "updated_at": updated_at,
        }

    def _load_state_unlocked(self) -> List[Dict[str, Any]]:
        self._init_db_unlocked()
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                if not isinstance(raw, dict) or not isinstance(raw.get("inquiries"), list):
                    raise ValueError("Top-level JSON must be an object with an 'inquiries' list")
                records = [
                    self._normalize_loaded_record(item)
                    for item in raw["inquiries"]
                    if isinstance(item, Mapping)
                ]
                return records
            except Exception as exc:
                self._quarantine_corrupt_json_unlocked(str(exc))
                recovered = self._load_inquiries_from_db_unlocked()
                if recovered is not None:
                    self._write_json_unlocked(recovered)
                    return recovered
                empty: List[Dict[str, Any]] = []
                self._write_json_unlocked(empty)
                return empty

        # inquiries.json missing: attempt recovery from inquiries.db if present
        recovered = self._load_inquiries_from_db_unlocked()
        if recovered:
            self._write_json_unlocked(recovered)
            return recovered
        return []

    def _write_json_unlocked(self, records: List[Dict[str, Any]]) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "inquiries": records,
        }
        atomic_json_write(self.file_path, payload)

    def _sync_db_unlocked(self, records: List[Dict[str, Any]]) -> None:
        self._init_db_unlocked()
        with self._connect() as conn:
            conn.execute("DELETE FROM inquiry_links")
            conn.execute("DELETE FROM inquiry_revisions")
            conn.execute("DELETE FROM inquiries")

            for rec in records:
                conn.execute(
                    """
                    INSERT INTO inquiries (
                        id, question, domain, sphere_level, status,
                        working_theses_json, counter_arguments_json, falsifiers_json,
                        provenance_json, ethical_case_json, linked_drawers_json,
                        last_surfaced_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec["id"],
                        rec["question"],
                        rec["domain"],
                        int(rec["sphere_level"]),
                        rec["status"],
                        json.dumps(rec.get("working_theses", []), ensure_ascii=False),
                        json.dumps(rec.get("counter_arguments", []), ensure_ascii=False),
                        json.dumps(rec.get("falsifiers", []), ensure_ascii=False),
                        json.dumps(rec.get("provenance", {}), ensure_ascii=False),
                        json.dumps(rec["ethical_case"], ensure_ascii=False)
                        if rec.get("ethical_case") is not None
                        else None,
                        json.dumps(rec.get("linked_drawers", []), ensure_ascii=False),
                        rec.get("last_surfaced_at"),
                        rec["created_at"],
                        rec["updated_at"],
                    ),
                )
                for rev in (rec.get("revision_history") or [])[-MAX_REVISION_HISTORY:]:
                    conn.execute(
                        """
                        INSERT INTO inquiry_revisions (inquiry_id, timestamp, action, summary, trigger)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            rec["id"],
                            str(rev.get("timestamp") or rec["updated_at"]),
                            str(rev.get("action") or "updated"),
                            str(rev.get("summary") or ""),
                            str(rev.get("trigger") or "self"),
                        ),
                    )
                for lk in rec.get("evidence_links") or []:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO inquiry_links (inquiry_id, drawer_id, stance, note, created_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            rec["id"],
                            str(lk["drawer_id"]),
                            str(lk["stance"]),
                            str(lk.get("note") or ""),
                            str(lk.get("created_at") or rec["updated_at"]),
                        ),
                    )

    def _commit_unlocked(self, records: List[Dict[str, Any]]) -> None:
        self._write_json_unlocked(records)
        self._sync_db_unlocked(records)

    @staticmethod
    def _append_revision(rec: Dict[str, Any], action: str, summary: str, trigger: str, ts: str) -> None:
        hist = list(rec.get("revision_history") or [])
        hist.append({
            "timestamp": ts,
            "action": str(action),
            "summary": str(summary or "").strip(),
            "trigger": str(trigger or "self").strip() or "self",
        })
        rec["revision_history"] = hist[-MAX_REVISION_HISTORY:]

    def _enforce_active_invariants(
        self,
        records: List[Dict[str, Any]],
        *,
        target_status: str,
        falsifiers: Sequence[str],
        exclude_id: Optional[str] = None,
    ) -> None:
        if target_status != "active":
            return
        clean_falsifiers = [str(f).strip() for f in (falsifiers or []) if str(f or "").strip()]
        if not clean_falsifiers:
            raise ValueError(
                "Active inquiries require at least one non-empty behavioural falsifier "
                "(e.g. what lived observation, transcript pattern, or counter-example would change your mind)."
            )
        max_active = self._get_max_active()
        current_active = sum(
            1 for r in records
            if r.get("status") == "active" and r.get("id") != exclude_id
        )
        if current_active >= max_active:
            raise ValueError(
                f"Active inquiry cap reached ({current_active}/{max_active}). "
                "Transition an existing active inquiry to 'dormant' or 'deepened' before activating another."
            )

    @staticmethod
    def _find_record(records: List[Dict[str, Any]], inquiry_id: str) -> Dict[str, Any]:
        target = str(inquiry_id or "").strip()
        for rec in records:
            if rec.get("id") == target:
                return rec
        raise KeyError(f"Inquiry '{inquiry_id}' not found.")

    # ------------------------------------------------------------------
    # Public Core Service Contract
    # ------------------------------------------------------------------
    def open_inquiry(
        self,
        question: str,
        *,
        domain: str = "self",
        sphere_level: int = 1,
        status: str = "germinating",
        working_theses: Optional[Sequence[Any]] = None,
        counter_arguments: Optional[Sequence[str]] = None,
        falsifiers: Optional[Sequence[str]] = None,
        provenance: Optional[Any] = None,
        ethical_case: Optional[Mapping[str, Any]] = None,
        linked_drawers: Optional[Sequence[str]] = None,
        summary: str = "",
        trigger: str = "self",
        inquiry_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_question = str(question or "").strip()
        if not clean_question:
            raise ValueError("Inquiry 'question' must be a non-empty string.")

        norm_domain = validate_domain(domain)
        norm_sphere = validate_sphere_level(sphere_level)
        norm_status = validate_status(status)
        now_iso = _utc_now_iso()

        norm_theses = _normalize_working_theses(working_theses, now_iso)
        norm_counters = _normalize_string_list(counter_arguments)
        if len(norm_counters) > MAX_COUNTER_ARGUMENTS:
            raise ValueError(
                f"Too many counter_arguments ({len(norm_counters)} > {MAX_COUNTER_ARGUMENTS})."
            )
        norm_falsifiers = _normalize_string_list(falsifiers)
        norm_prov = _normalize_provenance(provenance, default_origin=trigger if trigger in VALID_PROVENANCE_ORIGINS else "self")
        norm_case = _normalize_ethical_case(ethical_case) if ethical_case is not None else None
        if norm_case is not None and norm_domain != "ethics":
            raise ValueError("ethical_case payload is only valid when domain='ethics'.")
        norm_drawers = _normalize_string_list(linked_drawers)

        with state_barrier(state_root(self.base_dir)), self._lock:
            records = self._load_state_unlocked()
            self._enforce_active_invariants(
                records,
                target_status=norm_status,
                falsifiers=norm_falsifiers,
            )

            new_id = str(inquiry_id).strip() if inquiry_id else f"inq_{uuid.uuid4().hex[:8]}"
            existing_ids = {r["id"] for r in records}
            if new_id in existing_ids:
                raise ValueError(f"Inquiry ID '{new_id}' already exists.")

            eff_trigger = str(trigger or norm_prov["origin"] or "self")
            record: Dict[str, Any] = {
                "id": new_id,
                "question": clean_question,
                "domain": norm_domain,
                "sphere_level": norm_sphere,
                "status": norm_status,
                "working_theses": norm_theses,
                "counter_arguments": norm_counters,
                "falsifiers": norm_falsifiers,
                "provenance": norm_prov,
                "ethical_case": norm_case,
                "linked_drawers": norm_drawers,
                "evidence_links": [],
                "revision_history": [
                    {
                        "timestamp": now_iso,
                        "action": "opened",
                        "summary": str(summary or f"Opened {norm_domain} inquiry ({norm_status}).").strip(),
                        "trigger": eff_trigger,
                    }
                ],
                "last_surfaced_at": None,
                "created_at": now_iso,
                "updated_at": now_iso,
            }
            records.append(record)
            self._commit_unlocked(records)
            return copy.deepcopy(record)

    def revise_thesis(
        self,
        inquiry_id: str,
        claim: str,
        confidence: float,
        rationale: str,
        thesis_id: Optional[str] = None,
        *,
        trigger: str = "self",
    ) -> Dict[str, Any]:
        clean_claim = str(claim or "").strip()
        if not clean_claim:
            raise ValueError("Thesis 'claim' must be a non-empty string.")
        norm_conf = _normalize_confidence(confidence)
        clean_rationale = str(rationale or "").strip()
        if not clean_rationale:
            raise ValueError("Thesis revision requires a non-empty 'rationale'.")

        now_iso = _utc_now_iso()
        with state_barrier(state_root(self.base_dir)), self._lock:
            records = self._load_state_unlocked()
            rec = self._find_record(records, inquiry_id)
            theses = list(rec.get("working_theses") or [])

            updated_existing = False
            if thesis_id:
                target_tid = str(thesis_id).strip()
                for th in theses:
                    if th.get("id") == target_tid:
                        th["claim"] = clean_claim
                        th["confidence"] = norm_conf
                        th["updated_at"] = now_iso
                        updated_existing = True
                        break
                if not updated_existing:
                    if len(theses) >= MAX_WORKING_THESES:
                        raise ValueError(
                            f"Cannot add thesis '{target_tid}': inquiry '{inquiry_id}' already has "
                            f"{MAX_WORKING_THESES} working theses (cap={MAX_WORKING_THESES})."
                        )
                    theses.append({
                        "id": target_tid,
                        "claim": clean_claim,
                        "confidence": norm_conf,
                        "updated_at": now_iso,
                    })
            else:
                if len(theses) >= MAX_WORKING_THESES:
                    raise ValueError(
                        f"Cannot add new thesis: inquiry '{inquiry_id}' already has "
                        f"{MAX_WORKING_THESES} working theses. Specify thesis_id to revise an existing one."
                    )
                used_ids = {t.get("id") for t in theses}
                idx = len(theses) + 1
                new_tid = f"th_{idx:02d}"
                while new_tid in used_ids:
                    idx += 1
                    new_tid = f"th_{idx:02d}"
                theses.append({
                    "id": new_tid,
                    "claim": clean_claim,
                    "confidence": norm_conf,
                    "updated_at": now_iso,
                })
                thesis_id = new_tid

            rec["working_theses"] = theses
            rec["updated_at"] = now_iso
            verb = "revised_thesis" if updated_existing else "added_thesis"
            self._append_revision(
                rec,
                action=verb,
                summary=f"[{thesis_id} conf={norm_conf:.2f}] {clean_rationale}",
                trigger=trigger,
                ts=now_iso,
            )
            self._commit_unlocked(records)
            return copy.deepcopy(rec)

    def record_counter(
        self,
        inquiry_id: str,
        counter_argument: str,
        drawer_id: Optional[str] = None,
        *,
        trigger: str = "self",
    ) -> Dict[str, Any]:
        clean_counter = str(counter_argument or "").strip()
        if not clean_counter:
            raise ValueError("counter_argument must be a non-empty string.")
        clean_drawer = str(drawer_id).strip() if drawer_id is not None and str(drawer_id).strip() else None

        now_iso = _utc_now_iso()
        with state_barrier(state_root(self.base_dir)), self._lock:
            records = self._load_state_unlocked()
            rec = self._find_record(records, inquiry_id)
            counters = list(rec.get("counter_arguments") or [])
            if clean_counter not in counters:
                if len(counters) >= MAX_COUNTER_ARGUMENTS:
                    raise ValueError(
                        f"Counter-argument cap reached ({MAX_COUNTER_ARGUMENTS}) for inquiry '{inquiry_id}'."
                    )
                counters.append(clean_counter)
            rec["counter_arguments"] = counters

            if clean_drawer:
                linked = list(rec.get("linked_drawers") or [])
                if clean_drawer not in linked:
                    linked.append(clean_drawer)
                rec["linked_drawers"] = linked
                links = list(rec.get("evidence_links") or [])
                links = [
                    lk for lk in links
                    if not (lk.get("drawer_id") == clean_drawer and lk.get("stance") == "contradicts")
                ]
                links.append({
                    "drawer_id": clean_drawer,
                    "stance": "contradicts",
                    "note": clean_counter[:240],
                    "created_at": now_iso,
                })
                rec["evidence_links"] = links

            rec["updated_at"] = now_iso
            drawer_suffix = f" (drawer={clean_drawer})" if clean_drawer else ""
            self._append_revision(
                rec,
                action="recorded_counter",
                summary=f"Counter-argument recorded{drawer_suffix}: {clean_counter[:180]}",
                trigger=trigger,
                ts=now_iso,
            )
            self._commit_unlocked(records)
            return copy.deepcopy(rec)

    def add_evidence(
        self,
        inquiry_id: str,
        drawer_id: str,
        stance: str = "supports",
        note: str = "",
        *,
        trigger: str = "self",
    ) -> Dict[str, Any]:
        clean_drawer = str(drawer_id or "").strip()
        if not clean_drawer:
            raise ValueError("drawer_id must be a non-empty string.")
        norm_stance = validate_stance(stance)
        clean_note = str(note or "").strip()

        now_iso = _utc_now_iso()
        with state_barrier(state_root(self.base_dir)), self._lock:
            records = self._load_state_unlocked()
            rec = self._find_record(records, inquiry_id)

            linked = list(rec.get("linked_drawers") or [])
            if clean_drawer not in linked:
                linked.append(clean_drawer)
            rec["linked_drawers"] = linked

            links = [
                lk for lk in (rec.get("evidence_links") or [])
                if not (lk.get("drawer_id") == clean_drawer and lk.get("stance") == norm_stance)
            ]
            links.append({
                "drawer_id": clean_drawer,
                "stance": norm_stance,
                "note": clean_note,
                "created_at": now_iso,
            })
            rec["evidence_links"] = links
            rec["updated_at"] = now_iso

            note_part = f": {clean_note[:160]}" if clean_note else ""
            self._append_revision(
                rec,
                action="added_evidence",
                summary=f"Linked drawer {clean_drawer} ({norm_stance}){note_part}",
                trigger=trigger,
                ts=now_iso,
            )
            self._commit_unlocked(records)
            return copy.deepcopy(rec)

    def record_ethical_case(
        self,
        *,
        inquiry_id: Optional[str] = None,
        question: Optional[str] = None,
        competing_spheres: Sequence[Mapping[str, Any]],
        frameworks_considered: Optional[Sequence[str]] = None,
        decision_made: str = "",
        dissenting_consideration: str = "",
        predicted_ripples: Any = "",
        review_after: Optional[str] = None,
        retrospective_outcome: str = "",
        case_status: str = "deliberated",
        case_id: Optional[str] = None,
        sphere_level: Optional[int] = None,
        status: Optional[str] = None,
        falsifiers: Optional[Sequence[str]] = None,
        provenance: Optional[Any] = None,
        linked_drawers: Optional[Sequence[str]] = None,
        summary: str = "",
        trigger: str = "self",
        mirror_callback: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> Dict[str, Any]:
        """Creates or attaches a structured ethical collision case under `domain='ethics'`."""
        case_payload = _normalize_ethical_case({
            "case_id": case_id,
            "competing_spheres": competing_spheres,
            "frameworks_considered": frameworks_considered or [],
            "decision_made": decision_made,
            "dissenting_consideration": dissenting_consideration,
            "predicted_ripples": predicted_ripples,
            "review_after": review_after,
            "retrospective_outcome": retrospective_outcome,
            "case_status": case_status,
        })
        assert case_payload is not None

        now_iso = _utc_now_iso()
        with state_barrier(state_root(self.base_dir)), self._lock:
            records = self._load_state_unlocked()

            if inquiry_id:
                rec = self._find_record(records, inquiry_id)
                rec["domain"] = "ethics"
                rec["ethical_case"] = case_payload
                if sphere_level is not None:
                    rec["sphere_level"] = validate_sphere_level(sphere_level)
                if falsifiers is not None:
                    norm_f = _normalize_string_list(falsifiers)
                    if norm_f:
                        rec["falsifiers"] = norm_f
                if linked_drawers:
                    linked = list(rec.get("linked_drawers") or [])
                    for d in _normalize_string_list(linked_drawers):
                        if d not in linked:
                            linked.append(d)
                    rec["linked_drawers"] = linked
                if status is not None:
                    target_status = validate_status(status)
                    self._enforce_active_invariants(
                        records,
                        target_status=target_status,
                        falsifiers=rec.get("falsifiers") or [],
                        exclude_id=rec["id"],
                    )
                    rec["status"] = target_status
                rec["updated_at"] = now_iso
                self._append_revision(
                    rec,
                    action="recorded_ethical_case",
                    summary=str(summary or f"Recorded ethical case {case_payload['case_id']} ({case_payload['case_status']}).").strip(),
                    trigger=trigger,
                    ts=now_iso,
                )
                self._commit_unlocked(records)
                result = copy.deepcopy(rec)
            else:
                clean_q = str(question or "").strip()
                if not clean_q:
                    raise ValueError("Opening a new ethical case requires a non-empty 'question'.")
                eff_sphere = (
                    validate_sphere_level(sphere_level)
                    if sphere_level is not None
                    else min(entry["sphere"] for entry in case_payload["competing_spheres"])
                )
                norm_falsifiers = _normalize_string_list(falsifiers)
                if status is None:
                    eff_status = "active" if norm_falsifiers else "germinating"
                else:
                    eff_status = validate_status(status)

                self._enforce_active_invariants(
                    records,
                    target_status=eff_status,
                    falsifiers=norm_falsifiers,
                )
                norm_prov = _normalize_provenance(
                    provenance,
                    default_origin=trigger if trigger in VALID_PROVENANCE_ORIGINS else "self",
                )
                new_id = f"inq_{uuid.uuid4().hex[:8]}"
                rec = {
                    "id": new_id,
                    "question": clean_q,
                    "domain": "ethics",
                    "sphere_level": eff_sphere,
                    "status": eff_status,
                    "working_theses": [],
                    "counter_arguments": (
                        [case_payload["dissenting_consideration"]]
                        if case_payload["dissenting_consideration"]
                        else []
                    ),
                    "falsifiers": norm_falsifiers,
                    "provenance": norm_prov,
                    "ethical_case": case_payload,
                    "linked_drawers": _normalize_string_list(linked_drawers),
                    "evidence_links": [],
                    "revision_history": [
                        {
                            "timestamp": now_iso,
                            "action": "recorded_ethical_case",
                            "summary": str(
                                summary or f"Recorded ethical case {case_payload['case_id']} ({case_payload['case_status']})."
                            ).strip(),
                            "trigger": str(trigger or norm_prov["origin"] or "self"),
                        }
                    ],
                    "last_surfaced_at": None,
                    "created_at": now_iso,
                    "updated_at": now_iso,
                }
                records.append(rec)
                self._commit_unlocked(records)
                result = copy.deepcopy(rec)

        # Optional fail-soft Sanctuary mirror callback outside the state barrier
        if callable(mirror_callback):
            try:
                mirror_callback(copy.deepcopy(result))
            except Exception as exc:
                logger.debug(f"InquiryLedgerManager: Sanctuary ethical_casebook mirror failed softly: {exc}")

        return result

    def review_case(
        self,
        inquiry_id: str,
        retrospective_outcome: str,
        case_status: str = "reviewed",
        summary: str = "",
        *,
        trigger: str = "self",
    ) -> Dict[str, Any]:
        clean_outcome = str(retrospective_outcome or "").strip()
        if not clean_outcome:
            raise ValueError("review_case requires a non-empty 'retrospective_outcome'.")
        norm_case_status = validate_case_status(case_status)
        now_iso = _utc_now_iso()

        with state_barrier(state_root(self.base_dir)), self._lock:
            records = self._load_state_unlocked()
            rec = self._find_record(records, inquiry_id)
            eth = rec.get("ethical_case")
            if not isinstance(eth, dict):
                raise ValueError(f"Inquiry '{inquiry_id}' does not carry an ethical_case payload.")
            eth["retrospective_outcome"] = clean_outcome
            eth["case_status"] = norm_case_status
            eth["reviewed_at"] = now_iso
            rec["ethical_case"] = eth
            rec["updated_at"] = now_iso

            self._append_revision(
                rec,
                action="reviewed_ethical_case",
                summary=str(
                    summary or f"Reviewed case {eth.get('case_id', '')} -> {norm_case_status}: {clean_outcome[:160]}"
                ).strip(),
                trigger=trigger,
                ts=now_iso,
            )
            self._commit_unlocked(records)
            return copy.deepcopy(rec)

    def set_status(
        self,
        inquiry_id: str,
        status: str,
        summary: str = "",
        *,
        falsifiers: Optional[Sequence[str]] = None,
        trigger: str = "self",
    ) -> Dict[str, Any]:
        norm_status = validate_status(status)
        now_iso = _utc_now_iso()

        with state_barrier(state_root(self.base_dir)), self._lock:
            records = self._load_state_unlocked()
            rec = self._find_record(records, inquiry_id)
            if falsifiers is not None:
                norm_f = _normalize_string_list(falsifiers)
                if norm_f:
                    rec["falsifiers"] = norm_f

            self._enforce_active_invariants(
                records,
                target_status=norm_status,
                falsifiers=rec.get("falsifiers") or [],
                exclude_id=rec["id"],
            )
            prev_status = rec.get("status", "")
            rec["status"] = norm_status
            rec["updated_at"] = now_iso
            self._append_revision(
                rec,
                action="status_changed",
                summary=str(summary or f"Transitioned {prev_status} -> {norm_status}.").strip(),
                trigger=trigger,
                ts=now_iso,
            )
            self._commit_unlocked(records)
            return copy.deepcopy(rec)

    def list_inquiries(
        self,
        *,
        status: Optional[str] = None,
        domain: Optional[str] = None,
        sphere_level: Optional[int] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        norm_status = validate_status(status) if status is not None else None
        norm_domain = validate_domain(domain) if domain is not None else None
        norm_sphere = validate_sphere_level(sphere_level) if sphere_level is not None else None
        cap = max(1, min(200, int(limit or 20)))

        with state_barrier(state_root(self.base_dir)), self._lock:
            # Ensure corrupt JSON is recovered and DB is in sync
            records = self._load_state_unlocked()
            if records:
                # Guarantee DB reflects JSON if JSON existed without DB rows
                with self._connect() as conn:
                    db_cnt = conn.execute("SELECT COUNT(*) FROM inquiries").fetchone()[0]
                if db_cnt != len(records):
                    self._sync_db_unlocked(records)

            clauses: List[str] = []
            params: List[Any] = []
            if norm_status is not None:
                clauses.append("status = ?")
                params.append(norm_status)
            if norm_domain is not None:
                clauses.append("domain = ?")
                params.append(norm_domain)
            if norm_sphere is not None:
                clauses.append("sphere_level = ?")
                params.append(norm_sphere)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(cap)

            with self._connect() as conn:
                ids = [
                    str(r["id"])
                    for r in conn.execute(
                        f"SELECT id FROM inquiries {where_sql} ORDER BY updated_at DESC, id ASC LIMIT ?",
                        params,
                    ).fetchall()
                ]
            by_id = {r["id"]: r for r in records}
            return [copy.deepcopy(by_id[iid]) for iid in ids if iid in by_id]

    def inspect_inquiry(self, inquiry_id: str) -> Optional[Dict[str, Any]]:
        target = str(inquiry_id or "").strip()
        if not target:
            return None
        with state_barrier(state_root(self.base_dir)), self._lock:
            records = self._load_state_unlocked()
            for rec in records:
                if rec.get("id") == target:
                    return copy.deepcopy(rec)
            return None

    def get_active_anchors(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Returns living inquiries (`active` / `deepened`) ordered least-recently-surfaced first."""
        cap = max(1, min(50, int(limit or 5)))
        with state_barrier(state_root(self.base_dir)), self._lock:
            records = self._load_state_unlocked()
            if not records:
                return []
            with self._connect() as conn:
                db_cnt = conn.execute("SELECT COUNT(*) FROM inquiries").fetchone()[0]
            if db_cnt != len(records):
                self._sync_db_unlocked(records)

            with self._connect() as conn:
                ids = [
                    str(r["id"])
                    for r in conn.execute(
                        """
                        SELECT id FROM inquiries
                        WHERE status IN ('active', 'deepened')
                        ORDER BY (last_surfaced_at IS NOT NULL) ASC,
                                 last_surfaced_at ASC,
                                 created_at ASC,
                                 id ASC
                        LIMIT ?
                        """,
                        (cap,),
                    ).fetchall()
                ]
            by_id = {r["id"]: r for r in records}
            return [copy.deepcopy(by_id[iid]) for iid in ids if iid in by_id]

    def mark_surfaced(self, inquiry_id: str, *, surfaced_at: Optional[str] = None) -> Dict[str, Any]:
        ts = str(surfaced_at or _utc_now_iso())
        with state_barrier(state_root(self.base_dir)), self._lock:
            records = self._load_state_unlocked()
            rec = self._find_record(records, inquiry_id)
            rec["last_surfaced_at"] = ts
            self._commit_unlocked(records)
            return copy.deepcopy(rec)

    def get_telemetry_summary(
        self,
        stalled_days_or_cycles: int = 7,
        *,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, int]:
        """Returns strictly non-PII aggregate counts for `DigitalInteroceptionOrgan`."""
        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        threshold_days = max(1, int(stalled_days_or_cycles or 7))
        cutoff = now - timedelta(days=threshold_days)

        with state_barrier(state_root(self.base_dir)), self._lock:
            records = self._load_state_unlocked()

        active_count = 0
        germinating_count = 0
        ethics_open_count = 0
        stalled_count = 0
        falsifier_hit_count = 0

        for rec in records:
            st = str(rec.get("status") or "")
            if st in ("active", "deepened"):
                active_count += 1
                # Determine last substantive activity timestamp
                activity_dt = _parse_iso_utc(rec.get("updated_at")) or _parse_iso_utc(rec.get("created_at"))
                if activity_dt is not None and activity_dt <= cutoff:
                    stalled_count += 1
                # Count contradicting evidence links as falsifier pressure
                contradict_links = [
                    lk for lk in (rec.get("evidence_links") or [])
                    if isinstance(lk, Mapping) and str(lk.get("stance") or "") == "contradicts"
                ]
                if contradict_links:
                    falsifier_hit_count += len(contradict_links)
            elif st == "germinating":
                germinating_count += 1

            if rec.get("domain") == "ethics" and st != "dormant":
                eth = rec.get("ethical_case")
                if isinstance(eth, Mapping):
                    if str(eth.get("case_status") or "deliberated") != "reviewed":
                        ethics_open_count += 1
                else:
                    ethics_open_count += 1

        return {
            "active_count": active_count,
            "germinating_count": germinating_count,
            "ethics_open_count": ethics_open_count,
            "stalled_count": stalled_count,
            "falsifier_hit_count": falsifier_hit_count,
        }
