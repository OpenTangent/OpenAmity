"""
core/trajectory_manager.py — Trajectory & Teleological Horizon Manager
Manages agent Trajectory goals (with teleological 'why' and concentric 'sphere_level')
and tasks across both trajectory.json and trajectory.db with idempotent SQLite
schema migration and state_barrier participation.

NOTE ON TERMINOLOGY MISMATCH:
Trajectory items are presented to users and agents as "Goals" (distinct from Layer 0
"Aspirations"). To avoid breaking live agent data and .oaa snapshots, on-disk
trajectory.json ("aspirations", "aspiration_id") and trajectory.db (the `aspirations`
table) intentionally retain their legacy schema names.
"""

import os
import json
import math
import uuid
import sqlite3
import logging
import datetime
import shutil
import time
import threading
import contextlib
from typing import Dict, List, Optional, Any

from config import paths
from core.file_utils import atomic_json_write
from core.state_barrier import state_barrier, state_root

logger = logging.getLogger(__name__)

VALID_GOAL_STATUSES = ("active", "waiting", "parked", "completed")

# Columns persisted natively in trajectory.db; any other per-item key is preserved in `extra_json`
# so trajectory.db can fully rebuild a corrupt/missing trajectory.json.
_ASPIRATION_DB_COLUMNS = frozenset({
    "id", "tier", "horizon", "description", "status", "created_at", "updated_at", "why",
    "sphere_level", "wake_condition", "last_progress_at", "progress_note", "stall_days",
})
_TASK_DB_COLUMNS = frozenset({
    "id", "description", "status", "priority", "created_at", "updated_at", "why",
    "artifact_path", "last_progress_at", "progress_note", "deferral_count",
})


def utc_now_iso() -> str:
    """Timezone-aware UTC ISO-8601 timestamp (all trajectory writers use this)."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _extras_json(item: Dict[str, Any], native_cols: frozenset) -> str:
    extras = {k: v for k, v in item.items() if k not in native_cols}
    if not extras:
        return ""
    try:
        return json.dumps(extras, ensure_ascii=False, default=str)
    except Exception:
        return ""


def _merge_extras(base: Dict[str, Any], raw_extra: Any, native_cols: frozenset) -> Dict[str, Any]:
    if not raw_extra or not isinstance(raw_extra, str):
        return base
    try:
        extras = json.loads(raw_extra)
    except Exception:
        return base
    if isinstance(extras, dict):
        for k, v in extras.items():
            if k not in native_cols and k not in base:
                base[k] = v
    return base


def _clamp_sphere_level(val: Any, default: int = 1) -> int:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, float) and not val.is_integer():
        raise ValueError(f"sphere_level must be an integer in [1, 10], got {val!r}")
    try:
        ival = int(val)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"sphere_level must be an integer in [1, 10], got {val!r}") from exc
    return max(1, min(10, ival))


class TrajectoryManager:
    """
    Manages the agent's Trajectory (presented to users/agents as goals and tasks) with
    synchronized persistence in both trajectory.json and trajectory.db (stored under the
    legacy 'aspirations' key/table on disk for backward compatibility).
    """

    VALID_TIERS = ("short_term", "medium_term", "long_term")
    VALID_GOAL_STATUSES = VALID_GOAL_STATUSES

    def __init__(self, agent_id: Optional[str] = None, data_dir: Optional[str] = None):
        self.agent_id = agent_id
        self.base_dir = data_dir or paths.get_base_dir_for(agent_id)
        os.makedirs(self.base_dir, exist_ok=True)
        self.file_path = os.path.join(self.base_dir, "trajectory.json")
        self.db_path = os.path.join(self.base_dir, "trajectory.db")
        self._lock = threading.RLock()
        # True when the last load_data() could not read trajectory.json and persisted nothing.
        self.read_degraded = False
        self._init_and_migrate_db()

    @contextlib.contextmanager
    def _get_conn(self):
        with state_barrier(state_root(self.base_dir)), self._lock:
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            conn = sqlite3.connect(self.db_path, timeout=15.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    def _init_and_migrate_db(self):
        """
        Initializes trajectory.db and runs idempotent ALTER TABLE migrations
        for legacy aspirations tables missing 'why' or 'sphere_level'.
        Note: The 'aspirations' SQLite table intentionally retains its legacy name on disk
        even though Trajectory items are presented to users and agents as 'Goals'.
        """
        try:
            with self._get_conn() as conn:
                # Legacy table name 'aspirations' stores Trajectory goals on disk.
                conn.execute("""
                CREATE TABLE IF NOT EXISTS aspirations (
                    id TEXT PRIMARY KEY,
                    tier TEXT NOT NULL DEFAULT 'short_term',
                    description TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL DEFAULT '',
                    why TEXT DEFAULT '',
                    sphere_level INTEGER DEFAULT 1,
                    wake_condition TEXT DEFAULT '',
                    last_progress_at TEXT DEFAULT '',
                    progress_note TEXT DEFAULT '',
                    stall_days REAL DEFAULT NULL,
                    extra_json TEXT DEFAULT ''
                )
                """)
                conn.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    description TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    priority TEXT NOT NULL DEFAULT 'medium',
                    created_at TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL DEFAULT '',
                    why TEXT DEFAULT '',
                    artifact_path TEXT DEFAULT '',
                    last_progress_at TEXT DEFAULT '',
                    progress_note TEXT DEFAULT '',
                    deferral_count INTEGER DEFAULT 0,
                    extra_json TEXT DEFAULT ''
                )
                """)
                # Idempotent column check for pre-existing aspirations table
                cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(aspirations)").fetchall()
                }
                if "tier" not in cols:
                    conn.execute("ALTER TABLE aspirations ADD COLUMN tier TEXT NOT NULL DEFAULT 'short_term'")
                if "status" not in cols:
                    conn.execute("ALTER TABLE aspirations ADD COLUMN status TEXT NOT NULL DEFAULT 'active'")
                if "updated_at" not in cols:
                    conn.execute("ALTER TABLE aspirations ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''")
                if "why" not in cols:
                    conn.execute("ALTER TABLE aspirations ADD COLUMN why TEXT DEFAULT ''")
                if "sphere_level" not in cols:
                    conn.execute("ALTER TABLE aspirations ADD COLUMN sphere_level INTEGER DEFAULT 1")
                if "wake_condition" not in cols:
                    conn.execute("ALTER TABLE aspirations ADD COLUMN wake_condition TEXT DEFAULT ''")
                if "last_progress_at" not in cols:
                    conn.execute("ALTER TABLE aspirations ADD COLUMN last_progress_at TEXT DEFAULT ''")
                if "progress_note" not in cols:
                    conn.execute("ALTER TABLE aspirations ADD COLUMN progress_note TEXT DEFAULT ''")
                if "stall_days" not in cols:
                    conn.execute("ALTER TABLE aspirations ADD COLUMN stall_days REAL DEFAULT NULL")
                if "extra_json" not in cols:
                    conn.execute("ALTER TABLE aspirations ADD COLUMN extra_json TEXT DEFAULT ''")

                # Idempotent column check for pre-existing tasks table
                task_cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(tasks)").fetchall()
                }
                if "why" not in task_cols:
                    conn.execute("ALTER TABLE tasks ADD COLUMN why TEXT DEFAULT ''")
                if "artifact_path" not in task_cols:
                    conn.execute("ALTER TABLE tasks ADD COLUMN artifact_path TEXT DEFAULT ''")
                if "last_progress_at" not in task_cols:
                    conn.execute("ALTER TABLE tasks ADD COLUMN last_progress_at TEXT DEFAULT ''")
                if "progress_note" not in task_cols:
                    conn.execute("ALTER TABLE tasks ADD COLUMN progress_note TEXT DEFAULT ''")
                if "deferral_count" not in task_cols:
                    conn.execute("ALTER TABLE tasks ADD COLUMN deferral_count INTEGER DEFAULT 0")
                if "extra_json" not in task_cols:
                    conn.execute("ALTER TABLE tasks ADD COLUMN extra_json TEXT DEFAULT ''")
        except Exception as e:
            logger.warning(f"TrajectoryManager: Could not initialize/migrate trajectory.db: {e}")

    @staticmethod
    def _default_data() -> Dict[str, Any]:
        # 'aspirations' is the legacy on-disk JSON key backing user/agent-facing Trajectory 'Goals'.
        return {
            "aspirations": {
                "short_term": [],
                "medium_term": [],
                "long_term": [],
            },
            "tasks": [],
        }

    @staticmethod
    def _normalize_aspiration(asp: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(asp)
        out.setdefault("id", str(uuid.uuid4())[:8])
        out.setdefault("description", "")
        raw_status = str(out.get("status") or "").strip().lower()
        out["status"] = raw_status if raw_status in VALID_GOAL_STATUSES else "active"
        now_iso = utc_now_iso()
        if not out.get("created_at"):
            out["created_at"] = now_iso
        if not out.get("updated_at"):
            out["updated_at"] = out["created_at"]
        why_val = out.get("why")
        out["why"] = str(why_val).strip() if why_val is not None else ""
        try:
            out["sphere_level"] = _clamp_sphere_level(out.get("sphere_level", 1), default=1)
        except ValueError:
            out["sphere_level"] = 1
        wake_val = out.get("wake_condition")
        out["wake_condition"] = str(wake_val).strip() if wake_val is not None else ""
        lp_val = out.get("last_progress_at")
        lp_str = str(lp_val).strip() if lp_val is not None else ""
        out["last_progress_at"] = lp_str or out.get("updated_at") or out.get("created_at")
        pn_val = out.get("progress_note")
        out["progress_note"] = str(pn_val).strip() if pn_val is not None else ""
        raw_stall = out.get("stall_days")
        stall_clean: Optional[float] = None
        if raw_stall is not None and not isinstance(raw_stall, bool):
            try:
                f_val = float(raw_stall)
                if math.isfinite(f_val) and f_val > 0.0:
                    stall_clean = f_val
            except (ValueError, TypeError):
                stall_clean = None
        out["stall_days"] = stall_clean
        return out

    @staticmethod
    def _normalize_task(task: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(task)
        now_iso = utc_now_iso()
        why_val = out.get("why")
        out["why"] = str(why_val).strip() if why_val is not None else ""
        art_val = out.get("artifact_path")
        out["artifact_path"] = str(art_val).strip() if art_val is not None else ""
        upd_val = out.get("updated_at")
        upd_str = str(upd_val).strip() if upd_val is not None else ""
        out["updated_at"] = upd_str or out.get("created_at") or now_iso
        lp_val = out.get("last_progress_at")
        lp_str = str(lp_val).strip() if lp_val is not None else ""
        out["last_progress_at"] = lp_str or out.get("updated_at") or out.get("created_at") or now_iso
        pn_val = out.get("progress_note")
        out["progress_note"] = str(pn_val).strip() if pn_val is not None else ""
        raw_def = out.get("deferral_count", 0)
        def_count = 0
        if raw_def is not None and not isinstance(raw_def, bool):
            try:
                def_count = max(0, int(raw_def))
            except (ValueError, TypeError):
                def_count = 0
        out["deferral_count"] = def_count
        return out

    def _quarantine_corrupt_json_unlocked(self, reason: str) -> Optional[str]:
        """Moves an unparseable trajectory.json aside (never deletes it). Returns quarantine path."""
        ts = int(time.time())
        quarantine_path = f"{self.file_path}.corrupt.{ts}"
        if os.path.exists(quarantine_path):
            quarantine_path = f"{self.file_path}.corrupt.{ts}.{uuid.uuid4().hex[:6]}"
        try:
            os.replace(self.file_path, quarantine_path)
        except OSError:
            try:
                shutil.copy2(self.file_path, quarantine_path)
                os.remove(self.file_path)
            except OSError as exc:
                logger.error(f"TrajectoryManager: Could not quarantine corrupt trajectory.json: {exc}")
                return None
        logger.warning(
            f"TrajectoryManager: Quarantined corrupt trajectory.json to '{quarantine_path}' ({reason}); "
            "rebuilding from trajectory.db."
        )
        return quarantine_path

    def _rebuild_from_db_unlocked(self, data: Dict[str, Any]) -> bool:
        """Populates `data` (goals + tasks) from trajectory.db. Returns False if the DB was unreadable."""
        try:
            with self._get_conn() as conn:
                db_rows = conn.execute("SELECT * FROM aspirations").fetchall()
                task_rows = conn.execute("SELECT * FROM tasks").fetchall()
        except Exception as e:
            logger.warning(f"TrajectoryManager: Could not read trajectory.db for recovery: {e}")
            return False

        for row in db_rows:
            rd = dict(row)
            tier = rd.get("tier") if rd.get("tier") in self.VALID_TIERS else "short_term"
            now_iso = utc_now_iso()
            item = {
                "id": rd.get("id"),
                "description": rd.get("description") or "",
                "status": rd.get("status") or "active",
                "created_at": rd.get("created_at") or now_iso,
                "updated_at": rd.get("updated_at") or now_iso,
                "why": rd.get("why") or "",
                "sphere_level": rd["sphere_level"] if rd.get("sphere_level") is not None else 1,
                "wake_condition": rd.get("wake_condition") or "",
                "last_progress_at": rd.get("last_progress_at") or "",
                "progress_note": rd.get("progress_note") or "",
                "stall_days": rd.get("stall_days"),
            }
            _merge_extras(item, rd.get("extra_json"), _ASPIRATION_DB_COLUMNS)
            data["aspirations"][tier].append(self._normalize_aspiration(item))

        for row in task_rows:
            rd = dict(row)
            if not rd.get("id"):
                continue
            item = {
                "id": rd["id"],
                "description": rd.get("description") or "",
                "status": rd.get("status") or "pending",
                "priority": rd.get("priority") or "medium",
                "created_at": rd.get("created_at") or "",
                "updated_at": rd.get("updated_at") or "",
                "why": rd.get("why") or "",
                "artifact_path": rd.get("artifact_path") or "",
                "last_progress_at": rd.get("last_progress_at") or "",
                "progress_note": rd.get("progress_note") or "",
                "deferral_count": rd.get("deferral_count") or 0,
            }
            _merge_extras(item, rd.get("extra_json"), _TASK_DB_COLUMNS)
            data["tasks"].append(self._normalize_task(item))
        return True

    def load_data(self) -> Dict[str, Any]:
        """
        Loads trajectory data from trajectory.json (authoritative) and keeps trajectory.db in sync.

        If trajectory.json is missing, or exists but is unreadable/corrupt, trajectory.db is the
        recovery source. A read failure NEVER results in empty state being synced over trajectory.db;
        corrupt JSON is quarantined to `trajectory.json.corrupt.<ts>`.
        """
        with state_barrier(state_root(self.base_dir)), self._lock:
            self._init_and_migrate_db()
            data = self._default_data()
            self.read_degraded = False
            json_exists = os.path.exists(self.file_path)
            json_load_failed = False
            json_corrupt = False

            if json_exists:
                try:
                    with open(self.file_path, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                    if not isinstance(loaded, dict):
                        raise ValueError(f"top-level JSON is {type(loaded).__name__}, expected object")
                    if not isinstance(loaded.get("aspirations", {}), dict) or not isinstance(
                        loaded.get("tasks", []), list
                    ):
                        raise ValueError("'aspirations' must be an object and 'tasks' must be an array")
                    for k, v in loaded.items():
                        if k not in ("aspirations", "tasks"):
                            data[k] = v
                    raw_asps = loaded.get("aspirations", {})
                    if isinstance(raw_asps, dict):
                        for tier in self.VALID_TIERS:
                            tier_list = raw_asps.get(tier, [])
                            if isinstance(tier_list, list):
                                data["aspirations"][tier] = [
                                    self._normalize_aspiration(a)
                                    for a in tier_list
                                    if isinstance(a, dict)
                                ]
                    raw_tasks = loaded.get("tasks", [])
                    if isinstance(raw_tasks, list):
                        data["tasks"] = [self._normalize_task(t) for t in raw_tasks if isinstance(t, dict)]
                except Exception as e:
                    json_load_failed = True
                    # Parse/decode errors mean the file content is bad; OSErrors may be transient.
                    json_corrupt = isinstance(e, ValueError)
                    logger.error(f"TrajectoryManager: Failed to read {self.file_path}: {e}")
                    data = self._default_data()
                    if json_corrupt:
                        self._quarantine_corrupt_json_unlocked(str(e))
                        json_exists = os.path.exists(self.file_path)

            if json_load_failed or not json_exists:
                # trajectory.db is the recovery source (JSON missing or unreadable).
                if not self._rebuild_from_db_unlocked(data):
                    self.read_degraded = json_load_failed

            if json_load_failed and not json_corrupt:
                # Transient read error: neither overwrite trajectory.json nor sync over trajectory.db.
                self.read_degraded = True
                return data
            if self.read_degraded:
                # Corrupt JSON AND unreadable DB: persist nothing so no empty state clobbers either store.
                return data

            if not json_exists:
                try:
                    self.save_data(data)
                except Exception as e:
                    logger.warning(f"TrajectoryManager: Could not write initial trajectory.json: {e}")
            else:
                self._sync_to_db(data)

            return data

    def _sync_to_db(self, data: Dict[str, Any]):
        try:
            with self._get_conn() as conn:
                cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(aspirations)").fetchall()
                }
                has_horizon = "horizon" in cols
                conn.execute("DELETE FROM aspirations")
                for tier in self.VALID_TIERS:
                    for asp in data.get("aspirations", {}).get(tier, []):
                        norm = self._normalize_aspiration(asp)
                        columns = ["id", "tier", "description", "status", "created_at", "updated_at",
                                   "why", "sphere_level", "wake_condition", "last_progress_at",
                                   "progress_note", "stall_days", "extra_json"]
                        values = [
                            norm["id"], tier, norm["description"], norm["status"], norm["created_at"],
                            norm["updated_at"], norm["why"], norm["sphere_level"], norm["wake_condition"],
                            norm["last_progress_at"], norm["progress_note"], norm["stall_days"],
                            _extras_json(norm, _ASPIRATION_DB_COLUMNS),
                        ]
                        if has_horizon:
                            columns.insert(1, "horizon")
                            values.insert(1, tier)
                        placeholders = ", ".join("?" for _ in columns)
                        conn.execute(
                            f"INSERT OR REPLACE INTO aspirations ({', '.join(columns)}) VALUES ({placeholders})",
                            values,
                        )
                conn.execute("DELETE FROM tasks")
                for t in data.get("tasks", []):
                    if isinstance(t, dict) and t.get("id"):
                        norm_t = self._normalize_task(t)
                        conn.execute("""
                        INSERT OR REPLACE INTO tasks
                        (id, description, status, priority, created_at, updated_at, why, artifact_path,
                         last_progress_at, progress_note, deferral_count, extra_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (
                            str(norm_t["id"]),
                            str(norm_t.get("description", "")),
                            str(norm_t.get("status", "pending")),
                            str(norm_t.get("priority", "medium")),
                            str(norm_t.get("created_at", "")),
                            str(norm_t.get("updated_at", "")),
                            norm_t["why"],
                            norm_t["artifact_path"],
                            norm_t["last_progress_at"],
                            norm_t["progress_note"],
                            norm_t["deferral_count"],
                            _extras_json(norm_t, _TASK_DB_COLUMNS),
                        ))
        except Exception as e:
            logger.warning(f"TrajectoryManager: Failed syncing to trajectory.db: {e}")

    def save_data(self, data: Dict[str, Any]):
        """
        Atomically persists trajectory state to trajectory.json and synchronizes trajectory.db.
        """
        with state_barrier(state_root(self.base_dir)), self._lock:
            for tier in self.VALID_TIERS:
                if tier in data.get("aspirations", {}):
                    data["aspirations"][tier] = [
                        self._normalize_aspiration(a)
                        for a in data["aspirations"][tier]
                        if isinstance(a, dict)
                    ]
            if isinstance(data.get("tasks"), list):
                data["tasks"] = [
                    self._normalize_task(t)
                    for t in data["tasks"]
                    if isinstance(t, dict)
                ]
            atomic_json_write(self.file_path, data)
            self._sync_to_db(data)

    def increment_deferral_for_link(self, goal_id: str = "", task_id: str = "") -> int:
        """
        Atomically increments deferral_count on the linked active task (or primary active
        task of the linked active goal). Returns count of tasks incremented (0 if no match).
        """
        clean_goal_id = str(goal_id or "").strip()
        clean_task_id = str(task_id or "").strip()
        if not clean_goal_id and not clean_task_id:
            return 0

        with state_barrier(state_root(self.base_dir)), self._lock:
            data = self.load_data()
            tasks = data.get("tasks", [])
            now_iso = utc_now_iso()
            target_task: Optional[Dict[str, Any]] = None

            if clean_task_id:
                for t in tasks:
                    if t.get("id") == clean_task_id and str(t.get("status", "")).lower() != "completed":
                        target_task = t
                        break

            if target_task is None and clean_goal_id:
                goal_active = False
                for tier in self.VALID_TIERS:
                    for asp in data.get("aspirations", {}).get(tier, []):
                        if asp.get("id") == clean_goal_id and str(asp.get("status", "active")).lower() == "active":
                            goal_active = True
                            break
                    if goal_active:
                        break
                if goal_active:
                    goal_tasks = [
                        t for t in tasks
                        if t.get("aspiration_id") == clean_goal_id
                        and str(t.get("status", "")).lower() != "completed"
                    ]
                    in_prog = next(
                        (t for t in goal_tasks if str(t.get("status", "")).lower() == "in_progress"),
                        None,
                    )
                    if in_prog is not None:
                        target_task = in_prog
                    else:
                        target_task = next(
                            (t for t in goal_tasks if str(t.get("status", "")).lower() == "pending"),
                            goal_tasks[0] if goal_tasks else None,
                        )

            if target_task is None:
                return 0

            target_task["deferral_count"] = int(target_task.get("deferral_count", 0) or 0) + 1
            target_task["updated_at"] = now_iso
            self.save_data(data)
            return 1

    def touch_goal_progress(self, goal_id: str, note: str = "") -> bool:
        """
        Atomically updates last_progress_at and updated_at (and progress_note if non-empty)
        on the matching goal across tiers. Returns True if found and saved.
        """
        clean_goal_id = str(goal_id or "").strip()
        if not clean_goal_id:
            return False
        clean_note = str(note or "").strip()

        with state_barrier(state_root(self.base_dir)), self._lock:
            data = self.load_data()
            now_iso = utc_now_iso()
            for tier in self.VALID_TIERS:
                for asp in data.get("aspirations", {}).get(tier, []):
                    if asp.get("id") == clean_goal_id:
                        asp["last_progress_at"] = now_iso
                        asp["updated_at"] = now_iso
                        if clean_note:
                            asp["progress_note"] = clean_note
                        self.save_data(data)
                        return True
            return False
