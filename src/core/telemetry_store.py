"""Lightweight Per-Agent Operational Telemetry Store (`telemetry.db`).

Open Amity v0.4.0 Step 04a — Early Measurement Baseline:
- WAL-mode SQLite database at `<agent_dir>/telemetry.db` (automatically discovered
  and safely online-staged by `.oaa` Manifest v4 dynamic WAL backups).
- Strictly non-personal operational metrics (ZERO PII / ZERO raw message text):
  * Priming cue fire / use counts (`priming_events`)
  * `morpho_graph.db` density, giant-component ratio, orphan ratio, clustering (`graph_snapshots`)
  * Fatigue-at-sleep & consolidation Beat completion (`sleep_events`)
  * Rolling daily / weekly token consumption (`token_consumption`, ready for Step 5 household budget)
  * Context truncation & media culling counts (`truncation_events`)
  * Numeric-only Mind Organ hook latencies & metrics (`organ_metrics`)
- Corrupt database files are quarantined to `telemetry.db.corrupt.<ts>` and recreated cleanly.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set

from config import paths

logger = logging.getLogger("core.telemetry_store")

TELEMETRY_SCHEMA_VERSION = 1

_SAFE_LABEL_RE = re.compile(r"[^a-zA-Z0-9_.\-]")
_SAFE_MODEL_ID_RE = re.compile(r"[^a-zA-Z0-9_.\-/:~]")
_VALID_TURN_KINDS = frozenset({"wake_up", "user", "pulse", "sleep", "contemplate", "subagent", "unknown"})


def _sanitize_label(value: Any, default: str = "unknown", max_len: int = 64) -> str:
    """Restricts string fields to safe operational identifiers (never raw user text)."""
    if not isinstance(value, str):
        return default
    cleaned = _SAFE_LABEL_RE.sub("_", value.strip()).strip("_")
    if not cleaned:
        return default
    return cleaned[:max_len].lower()


def _sanitize_model_id(value: Any, max_len: int = 96) -> str:
    """Restricts model identifiers to safe non-PII slugs (preserving provider/model:tag)."""
    if not isinstance(value, str):
        return ""
    cleaned = _SAFE_MODEL_ID_RE.sub("_", value.strip()).strip("_")
    return cleaned[:max_len]


def _sanitize_numeric_metrics(metrics: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Filters an organ's telemetry_metrics mapping to strictly numeric/boolean scalars.

    Guarantees that arbitrary strings, prompts, or PII passed by a Tier 2 organ
    can never be persisted into `telemetry.db`.
    """
    if not isinstance(metrics, Mapping):
        return {}
    clean: Dict[str, Any] = {}
    for raw_k, raw_v in list(metrics.items())[:32]:
        key = _sanitize_label(str(raw_k), default="", max_len=48)
        if not key:
            continue
        if isinstance(raw_v, bool):
            clean[key] = raw_v
        elif isinstance(raw_v, int):
            clean[key] = int(raw_v)
        elif isinstance(raw_v, float):
            if raw_v == raw_v and raw_v not in (float("inf"), float("-inf")):
                clean[key] = round(float(raw_v), 6)
    return clean


def _utc_day_and_week(ts: float) -> tuple[str, str]:
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    iso = dt.isocalendar()
    return dt.strftime("%Y-%m-%d"), f"{iso.year}-W{iso.week:02d}"


def _hash_drawer_id(drawer_id: str) -> str:
    """Returns a short non-PII SHA-256 token for matching priming drawer IDs without storing raw text."""
    clean = str(drawer_id or "").strip()
    if not clean:
        return ""
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()[:12]


def compute_morpho_graph_metrics(morpho_layer: Any) -> Optional[Dict[str, Any]]:
    """Computes strictly non-PII topological ratios from a MorphologicalMemoryLayer.

    Returns node_count, edge_count, density, giant_component_ratio, orphan_ratio,
    and avg_clustering without reading any drawer text or personal labels.
    """
    if morpho_layer is None:
        return None
    get_conn = getattr(morpho_layer, "_get_conn", None)
    if not callable(get_conn):
        # Fallback if a mock only exposes get_graph_status()
        status_fn = getattr(morpho_layer, "get_graph_status", None)
        if not callable(status_fn):
            return None
        try:
            st = status_fn()
            if not isinstance(st, dict):
                return None
            n = max(0, int(st.get("node_count", 0)))
            e = max(0, int(st.get("edge_count", 0)))
            density = (2.0 * e / (n * (n - 1))) if n > 1 else 0.0
            return {
                "node_count": n,
                "edge_count": e,
                "density": round(min(1.0, max(0.0, density)), 6),
                "giant_component_ratio": 0.0,
                "orphan_ratio": 1.0 if (n > 0 and e == 0) else 0.0,
                "avg_clustering": round(float(st.get("avg_clustering_coefficient", 0.0) or 0.0), 6),
            }
        except Exception:
            return None

    try:
        with get_conn() as conn:
            node_rows = conn.execute("SELECT drawer_id FROM morpho_nodes").fetchall()
            edge_rows = conn.execute("SELECT source_id, target_id FROM morpho_edges").fetchall()
    except Exception as exc:
        logger.debug(f"TelemetryStore: Failed reading morpho graph topology: {exc}")
        return None

    nodes = [r[0] for r in node_rows]
    node_count = len(nodes)
    adj: Dict[str, Set[str]] = {nid: set() for nid in nodes}
    unique_edges = 0
    for row in edge_rows:
        u, v = row[0], row[1]
        if u in adj and v in adj and u != v and v not in adj[u]:
            adj[u].add(v)
            adj[v].add(u)
            unique_edges += 1

    if node_count == 0:
        return {
            "node_count": 0,
            "edge_count": 0,
            "density": 0.0,
            "giant_component_ratio": 0.0,
            "orphan_ratio": 0.0,
            "avg_clustering": 0.0,
        }

    density = (2.0 * unique_edges / (node_count * (node_count - 1))) if node_count > 1 else 0.0
    orphans = sum(1 for neighbors in adj.values() if len(neighbors) == 0)
    orphan_ratio = orphans / float(node_count)

    # Largest connected component via iterative BFS
    visited: Set[str] = set()
    largest_cc = 0
    for nid in nodes:
        if nid in visited:
            continue
        size = 0
        q: deque[str] = deque([nid])
        visited.add(nid)
        while q:
            cur = q.popleft()
            size += 1
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        if size > largest_cc:
            largest_cc = size
    giant_component_ratio = largest_cc / float(node_count)

    # Average clustering coefficient
    if node_count < 3 or unique_edges == 0:
        avg_cc = 0.0
    else:
        total_cc = 0.0
        for neighbors in adj.values():
            k = len(neighbors)
            if k < 2:
                continue
            triangles = sum(1 for v in neighbors for w in neighbors if v < w and w in adj[v])
            total_cc += triangles / (k * (k - 1) / 2.0)
        avg_cc = total_cc / float(node_count)

    return {
        "node_count": node_count,
        "edge_count": unique_edges,
        "density": round(min(1.0, max(0.0, density)), 6),
        "giant_component_ratio": round(min(1.0, max(0.0, giant_component_ratio)), 6),
        "orphan_ratio": round(min(1.0, max(0.0, orphan_ratio)), 6),
        "avg_clustering": round(min(1.0, max(0.0, avg_cc)), 6),
    }


class TelemetryStore:
    """Thread-safe, WAL-mode SQLite operational metrics store (`<agent_dir>/telemetry.db`)."""

    def __init__(
        self,
        agent_id: str,
        *,
        db_path: Optional[str] = None,
    ) -> None:
        self.agent_id = str(agent_id or "default")
        self.db_path = os.path.abspath(db_path or paths.get_telemetry_db_path(self.agent_id))
        self._lock = threading.RLock()
        self._ensure_initialized()

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def _quarantine_corrupt_db(self, exc: Exception) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        suffix = f".corrupt.{stamp}_{uuid.uuid4().hex[:6]}"
        logger.warning(f"TelemetryStore: Corrupt database at {self.db_path} ({exc}); quarantining.")
        for ext in ("", "-wal", "-shm"):
            src = self.db_path + ext
            if os.path.exists(src):
                try:
                    os.replace(src, src + suffix)
                except OSError:
                    pass

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS telemetry_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS priming_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                day_utc TEXT NOT NULL,
                fired INTEGER NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                cue_count INTEGER NOT NULL DEFAULT 0,
                char_count INTEGER NOT NULL DEFAULT 0,
                organ_id TEXT NOT NULL DEFAULT 'core_mempalace',
                false_positive INTEGER NOT NULL DEFAULT 0,
                max_similarity REAL NOT NULL DEFAULT 0.0,
                max_potential REAL NOT NULL DEFAULT 0.0,
                drawer_id_hash TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_priming_ts ON priming_events(ts);

            CREATE TABLE IF NOT EXISTS graph_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                day_utc TEXT NOT NULL,
                node_count INTEGER NOT NULL,
                edge_count INTEGER NOT NULL,
                density REAL NOT NULL,
                giant_component_ratio REAL NOT NULL,
                orphan_ratio REAL NOT NULL,
                avg_clustering REAL NOT NULL DEFAULT 0.0
            );
            CREATE INDEX IF NOT EXISTS idx_graph_ts ON graph_snapshots(ts);

            CREATE TABLE IF NOT EXISTS sleep_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                day_utc TEXT NOT NULL,
                trigger_source TEXT NOT NULL,
                fatigue_at_sleep REAL NOT NULL,
                beats_completed INTEGER NOT NULL,
                beats_attempted INTEGER NOT NULL,
                succeeded INTEGER NOT NULL,
                duration_ms INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_sleep_ts ON sleep_events(ts);

            CREATE TABLE IF NOT EXISTS token_consumption (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                day_utc TEXT NOT NULL,
                week_utc TEXT NOT NULL,
                tokens INTEGER NOT NULL,
                turn_kind TEXT NOT NULL DEFAULT 'user',
                provider_id TEXT NOT NULL DEFAULT '',
                low_token_mode INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                cached_read_tokens INTEGER NOT NULL DEFAULT 0,
                cache_write_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                thoughts_tokens INTEGER NOT NULL DEFAULT 0,
                total_api_tokens INTEGER NOT NULL DEFAULT 0,
                effective_billed_tokens INTEGER NOT NULL DEFAULT 0,
                model_id TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_token_ts ON token_consumption(ts);
            CREATE INDEX IF NOT EXISTS idx_token_day ON token_consumption(day_utc);
            CREATE INDEX IF NOT EXISTS idx_token_week ON token_consumption(week_utc);

            CREATE TABLE IF NOT EXISTS truncation_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                day_utc TEXT NOT NULL,
                category TEXT NOT NULL,
                dropped_count INTEGER NOT NULL DEFAULT 0,
                dropped_bytes INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_trunc_ts ON truncation_events(ts);

            CREATE TABLE IF NOT EXISTS organ_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                day_utc TEXT NOT NULL,
                organ_id TEXT NOT NULL,
                hook_name TEXT NOT NULL,
                duration_ms REAL NOT NULL DEFAULT 0.0,
                succeeded INTEGER NOT NULL DEFAULT 1,
                numeric_metrics_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_organ_ts ON organ_metrics(ts);

            CREATE TABLE IF NOT EXISTS bridge_novelty_distributions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                day_utc TEXT NOT NULL,
                trigger_source TEXT NOT NULL DEFAULT 'unknown',
                candidate_count INTEGER NOT NULL DEFAULT 0,
                above_threshold_count INTEGER NOT NULL DEFAULT 0,
                threshold_used REAL NOT NULL DEFAULT 0.75,
                min_score REAL NOT NULL DEFAULT 0.0,
                p50_score REAL NOT NULL DEFAULT 0.0,
                p90_score REAL NOT NULL DEFAULT 0.0,
                max_score REAL NOT NULL DEFAULT 0.0,
                mean_score REAL NOT NULL DEFAULT 0.0,
                histogram_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_bridge_novelty_ts ON bridge_novelty_distributions(ts);

            CREATE TABLE IF NOT EXISTS calibration_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                day_utc TEXT NOT NULL,
                basis TEXT NOT NULL,
                sphere_level INTEGER NOT NULL DEFAULT 2,
                outcome_score REAL NOT NULL,
                brier_score REAL NOT NULL,
                expired_ratio REAL NOT NULL DEFAULT 0.0,
                overconfidence_triggered INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_calibration_ts ON calibration_events(ts);

            CREATE TABLE IF NOT EXISTS deliberation_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                day_utc TEXT NOT NULL,
                kind TEXT NOT NULL,
                effort_depth TEXT NOT NULL DEFAULT 'low',
                stance_count INTEGER NOT NULL DEFAULT 0,
                tokens_spent INTEGER NOT NULL DEFAULT 0,
                cross_model_used INTEGER NOT NULL DEFAULT 0,
                elapsed_ms INTEGER NOT NULL DEFAULT 0,
                aborted INTEGER NOT NULL DEFAULT 0,
                skipped_reason TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_deliberation_ts ON deliberation_events(ts);

            CREATE TABLE IF NOT EXISTS turn_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                utc_day TEXT NOT NULL,
                turn_kind TEXT NOT NULL DEFAULT 'user',
                fatigue_ratio REAL NOT NULL DEFAULT 0.0,
                priming_shown INTEGER NOT NULL DEFAULT 0,
                priming_used INTEGER NOT NULL DEFAULT 0,
                priming_fp INTEGER NOT NULL DEFAULT 0,
                calibration_brier REAL NOT NULL DEFAULT 0.0,
                organ_faults INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_turn_metrics_ts ON turn_metrics(ts);

            CREATE TABLE IF NOT EXISTS sleep_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                utc_day TEXT NOT NULL,
                fatigue_at_sleep REAL NOT NULL DEFAULT 0.0,
                beats_completed INTEGER NOT NULL DEFAULT 0,
                stm_archived_count INTEGER NOT NULL DEFAULT 0,
                stm_spillover_ratio REAL NOT NULL DEFAULT 0.0,
                playbook_due_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_sleep_metrics_ts ON sleep_metrics(ts);

            CREATE TABLE IF NOT EXISTS experiment_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id TEXT NOT NULL UNIQUE,
                ts REAL NOT NULL,
                updated_ts REAL NOT NULL,
                param_key TEXT NOT NULL,
                baseline_value TEXT NOT NULL,
                candidate_value TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                replay_passed INTEGER NOT NULL DEFAULT 0,
                tripwire_reason TEXT NOT NULL DEFAULT '',
                horizon_cycles INTEGER NOT NULL DEFAULT 5,
                cycles_elapsed INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_experiment_runs_ts ON experiment_runs(ts);
            """
        )
        # Idempotent ALTER TABLE migration for existing priming_events tables
        existing_priming_cols = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(priming_events)").fetchall()
        }
        priming_migrations = (
            ("false_positive", "INTEGER NOT NULL DEFAULT 0"),
            ("max_similarity", "REAL NOT NULL DEFAULT 0.0"),
            ("max_potential", "REAL NOT NULL DEFAULT 0.0"),
            ("drawer_id_hash", "TEXT NOT NULL DEFAULT ''"),
        )
        for col_name, col_def in priming_migrations:
            if col_name not in existing_priming_cols:
                conn.execute(f"ALTER TABLE priming_events ADD COLUMN {col_name} {col_def}")
        # Idempotent ALTER TABLE migration for existing token_consumption tables (v0.4.1 Fix 4(c))
        existing_token_cols = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(token_consumption)").fetchall()
        }
        token_migrations = (
            ("prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("cached_read_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("cache_write_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("output_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("thoughts_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("total_api_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("effective_billed_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("model_id", "TEXT NOT NULL DEFAULT ''"),
        )
        for col_name, col_def in token_migrations:
            if col_name not in existing_token_cols:
                conn.execute(f"ALTER TABLE token_consumption ADD COLUMN {col_name} {col_def}")
        conn.execute(
            "INSERT OR IGNORE INTO telemetry_meta(key, value) VALUES ('schema_version', ?)",
            (str(TELEMETRY_SCHEMA_VERSION),),
        )
        conn.execute(
            "INSERT OR IGNORE INTO telemetry_meta(key, value) VALUES ('created_at', ?)",
            (datetime.now(timezone.utc).isoformat(),),
        )

    def _ensure_initialized(self) -> None:
        with self._lock:
            try:
                with self._connection() as conn:
                    self._create_schema(conn)
            except sqlite3.DatabaseError as exc:
                self._quarantine_corrupt_db(exc)
                with self._connection() as conn:
                    self._create_schema(conn)

    # ------------------------------------------------------------------
    # Write APIs (strictly non-PII)
    # ------------------------------------------------------------------
    def record_priming_event(
        self,
        *,
        fired: bool,
        used: bool = False,
        cue_count: int = 0,
        char_count: int = 0,
        organ_id: str = "core_mempalace",
        false_positive: bool = False,
        max_similarity: float = 0.0,
        max_potential: float = 0.0,
        drawer_id: str = "",
        drawer_ids: Optional[Sequence[str]] = None,
        ts: Optional[float] = None,
    ) -> Optional[int]:
        now = float(ts if ts is not None else time.time())
        day_utc, _ = _utc_day_and_week(now)
        safe_organ = _sanitize_label(organ_id, default="core_mempalace")
        try:
            sim_val = round(max(0.0, min(1.0, float(max_similarity or 0.0))), 6)
        except (TypeError, ValueError):
            sim_val = 0.0
        try:
            pot_val = round(max(0.0, min(10.0, float(max_potential or 0.0))), 6)
        except (TypeError, ValueError):
            pot_val = 0.0
        hashes: List[str] = []
        if drawer_id:
            h = _hash_drawer_id(drawer_id)
            if h:
                hashes.append(h)
        if drawer_ids:
            for d in drawer_ids:
                h = _hash_drawer_id(str(d))
                if h and h not in hashes:
                    hashes.append(h)
                if len(hashes) >= 8:
                    break
        hash_blob = " ".join(hashes)
        with self._lock:
            try:
                with self._connection() as conn:
                    cur = conn.execute(
                        """
                        INSERT INTO priming_events(
                            ts, day_utc, fired, used, cue_count, char_count, organ_id,
                            false_positive, max_similarity, max_potential, drawer_id_hash
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            day_utc,
                            1 if fired else 0,
                            1 if used else 0,
                            max(0, int(cue_count)),
                            max(0, int(char_count)),
                            safe_organ,
                            1 if false_positive else 0,
                            sim_val,
                            pot_val,
                            hash_blob,
                        ),
                    )
                    return int(cur.lastrowid) if cur.lastrowid is not None else None
            except Exception as exc:
                logger.debug(f"TelemetryStore.record_priming_event skipped: {exc}")
                return None

    def mark_priming_used(self, event_id: int) -> bool:
        """Marks an existing priming event row as `used = 1` (thread-safe, idempotent, soft-fail)."""
        if isinstance(event_id, bool) or not isinstance(event_id, int) or event_id <= 0:
            return False
        with self._lock:
            try:
                with self._connection() as conn:
                    cur = conn.execute(
                        "UPDATE priming_events SET used = 1 WHERE id = ?",
                        (event_id,),
                    )
                    return cur.rowcount > 0
            except Exception as exc:
                logger.debug(f"TelemetryStore.mark_priming_used skipped: {exc}")
                return False

    def mark_priming_false_positive(
        self,
        drawer_id: str = "",
        *,
        event_id: Optional[int] = None,
    ) -> bool:
        """Flags a priming cue as an explicit false positive (anti-Goodhart signal).

        Matches by `event_id` if given, otherwise matches the most recent priming_events
        row containing the non-PII hash of `drawer_id`.
        """
        with self._lock:
            try:
                with self._connection() as conn:
                    if isinstance(event_id, int) and not isinstance(event_id, bool) and event_id > 0:
                        cur = conn.execute(
                            "UPDATE priming_events SET false_positive = 1 WHERE id = ?",
                            (event_id,),
                        )
                        return cur.rowcount > 0

                    d_hash = _hash_drawer_id(drawer_id)
                    if not d_hash:
                        return False
                    row = conn.execute(
                        """
                        SELECT id
                        FROM priming_events
                        WHERE fired = 1 AND drawer_id_hash LIKE ?
                        ORDER BY id DESC
                        LIMIT 1
                        """,
                        (f"%{d_hash}%",),
                    ).fetchone()
                    if row is None:
                        return False
                    cur = conn.execute(
                        "UPDATE priming_events SET false_positive = 1 WHERE id = ?",
                        (int(row["id"]),),
                    )
                    return cur.rowcount > 0
            except Exception as exc:
                logger.debug(f"TelemetryStore.mark_priming_false_positive skipped: {exc}")
                return False

    def record_graph_health(
        self,
        *,
        node_count: int,
        edge_count: int,
        density: float,
        giant_component_ratio: float,
        orphan_ratio: float,
        avg_clustering: float = 0.0,
        ts: Optional[float] = None,
    ) -> None:
        now = float(ts if ts is not None else time.time())
        day_utc, _ = _utc_day_and_week(now)
        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO graph_snapshots(
                            ts, day_utc, node_count, edge_count, density,
                            giant_component_ratio, orphan_ratio, avg_clustering
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            day_utc,
                            max(0, int(node_count)),
                            max(0, int(edge_count)),
                            round(min(1.0, max(0.0, float(density))), 6),
                            round(min(1.0, max(0.0, float(giant_component_ratio))), 6),
                            round(min(1.0, max(0.0, float(orphan_ratio))), 6),
                            round(min(1.0, max(0.0, float(avg_clustering))), 6),
                        ),
                    )
            except Exception as exc:
                logger.debug(f"TelemetryStore.record_graph_health skipped: {exc}")

    def record_graph_health_from_morpho(
        self,
        morpho_layer: Any,
        *,
        ts: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        metrics = compute_morpho_graph_metrics(morpho_layer)
        if metrics is None:
            return None
        self.record_graph_health(
            node_count=metrics["node_count"],
            edge_count=metrics["edge_count"],
            density=metrics["density"],
            giant_component_ratio=metrics["giant_component_ratio"],
            orphan_ratio=metrics["orphan_ratio"],
            avg_clustering=metrics["avg_clustering"],
            ts=ts,
        )
        return metrics

    def record_sleep_completion(
        self,
        *,
        trigger_source: str,
        fatigue_at_sleep: float,
        beats_completed: int,
        beats_attempted: int = 2,
        succeeded: bool = True,
        duration_ms: int = 0,
        ts: Optional[float] = None,
    ) -> None:
        now = float(ts if ts is not None else time.time())
        day_utc, _ = _utc_day_and_week(now)
        safe_trigger = _sanitize_label(trigger_source, default="unknown")
        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO sleep_events(
                            ts, day_utc, trigger_source, fatigue_at_sleep,
                            beats_completed, beats_attempted, succeeded, duration_ms
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            day_utc,
                            safe_trigger,
                            round(min(1.0, max(0.0, float(fatigue_at_sleep))), 6),
                            max(0, int(beats_completed)),
                            max(0, int(beats_attempted)),
                            1 if succeeded else 0,
                            max(0, int(duration_ms)),
                        ),
                    )
            except Exception as exc:
                logger.debug(f"TelemetryStore.record_sleep_completion skipped: {exc}")

    def record_token_consumption(
        self,
        *,
        tokens: int = 0,
        turn_kind: str = "user",
        provider_id: str = "",
        low_token_mode: bool = False,
        prompt_tokens: int = 0,
        cached_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        output_tokens: int = 0,
        thoughts_tokens: int = 0,
        total_api_tokens: int = 0,
        effective_billed_tokens: int = 0,
        model_id: str = "",
        ts: Optional[float] = None,
    ) -> None:
        tok = max(0, int(tokens or 0))
        p_tok = max(0, int(prompt_tokens or 0))
        cr_tok = max(0, int(cached_read_tokens or 0))
        cw_tok = max(0, int(cache_write_tokens or 0))
        o_tok = max(0, int(output_tokens or 0))
        th_tok = max(0, int(thoughts_tokens or 0))
        tot_api = max(0, int(total_api_tokens or 0))
        eff_billed = max(0, int(effective_billed_tokens or 0))
        if tok <= 0 and tot_api <= 0 and eff_billed <= 0 and p_tok <= 0 and o_tok <= 0:
            return
        now = float(ts if ts is not None else time.time())
        day_utc, week_utc = _utc_day_and_week(now)
        kind = _sanitize_label(turn_kind, default="user")
        if kind not in _VALID_TURN_KINDS:
            kind = "unknown"
        prov = _sanitize_label(provider_id, default="") if provider_id else ""
        safe_model = _sanitize_model_id(model_id) if model_id else ""
        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO token_consumption(
                            ts, day_utc, week_utc, tokens, turn_kind, provider_id, low_token_mode,
                            prompt_tokens, cached_read_tokens, cache_write_tokens,
                            output_tokens, thoughts_tokens, total_api_tokens,
                            effective_billed_tokens, model_id
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            day_utc,
                            week_utc,
                            tok,
                            kind,
                            prov,
                            1 if low_token_mode else 0,
                            p_tok,
                            cr_tok,
                            cw_tok,
                            o_tok,
                            th_tok,
                            tot_api,
                            eff_billed,
                            safe_model,
                        ),
                    )
            except Exception as exc:
                logger.debug(f"TelemetryStore.record_token_consumption skipped: {exc}")

    def record_truncation(
        self,
        *,
        category: str,
        dropped_count: int = 1,
        dropped_bytes: int = 0,
        ts: Optional[float] = None,
    ) -> None:
        now = float(ts if ts is not None else time.time())
        day_utc, _ = _utc_day_and_week(now)
        safe_cat = _sanitize_label(category, default="unknown")
        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO truncation_events(ts, day_utc, category, dropped_count, dropped_bytes)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            day_utc,
                            safe_cat,
                            max(0, int(dropped_count)),
                            max(0, int(dropped_bytes)),
                        ),
                    )
            except Exception as exc:
                logger.debug(f"TelemetryStore.record_truncation skipped: {exc}")

    def record_organ_metrics(
        self,
        *,
        organ_id: str,
        hook_name: str,
        duration_ms: float = 0.0,
        succeeded: bool = True,
        metrics: Optional[Mapping[str, Any]] = None,
        ts: Optional[float] = None,
    ) -> None:
        now = float(ts if ts is not None else time.time())
        day_utc, _ = _utc_day_and_week(now)
        safe_organ = _sanitize_label(organ_id, default="unknown")
        safe_hook = _sanitize_label(hook_name, default="unknown")
        clean_metrics = _sanitize_numeric_metrics(metrics)
        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO organ_metrics(
                            ts, day_utc, organ_id, hook_name, duration_ms, succeeded, numeric_metrics_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            day_utc,
                            safe_organ,
                            safe_hook,
                            round(max(0.0, float(duration_ms)), 3),
                            1 if succeeded else 0,
                            json.dumps(clean_metrics, sort_keys=True),
                        ),
                    )
            except Exception as exc:
                logger.debug(f"TelemetryStore.record_organ_metrics skipped: {exc}")

    def record_bridge_novelty_distribution(
        self,
        *,
        scores: Sequence[float],
        threshold_used: float = 0.75,
        trigger_source: str = "unknown",
        ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Records strictly non-PII numeric novelty-score distribution from a Pre-Beat-3 pass.

        Used to empirically calibrate `core.sleep.beat3_min_novelty_score` from real data
        without ever storing drawer IDs, excerpts, or personal content.
        """
        now = float(ts if ts is not None else time.time())
        day_utc, _ = _utc_day_and_week(now)
        safe_trigger = _sanitize_label(trigger_source, default="unknown")
        try:
            thresh = max(0.0, min(1.0, float(threshold_used)))
        except (TypeError, ValueError):
            thresh = 0.75

        clean_scores = []
        for raw in (scores or ()):
            if isinstance(raw, bool):
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if val == val and val not in (float("inf"), float("-inf")):
                clean_scores.append(max(0.0, min(1.0, val)))

        clean_scores.sort()
        n = len(clean_scores)
        histogram: Dict[str, int] = {
            f"{i / 10:.1f}-{(i + 1) / 10:.1f}": 0 for i in range(10)
        }
        for s in clean_scores:
            bucket_idx = min(9, int(s * 10.0))
            key = f"{bucket_idx / 10:.1f}-{(bucket_idx + 1) / 10:.1f}"
            histogram[key] += 1

        if n > 0:
            min_s = round(clean_scores[0], 6)
            max_s = round(clean_scores[-1], 6)
            mean_s = round(sum(clean_scores) / float(n), 6)
            p50_s = round(clean_scores[int(0.50 * (n - 1))], 6)
            p90_s = round(clean_scores[int(0.90 * (n - 1))], 6)
            above = sum(1 for s in clean_scores if s >= thresh)
        else:
            min_s = max_s = mean_s = p50_s = p90_s = 0.0
            above = 0

        record = {
            "ts": now,
            "day_utc": day_utc,
            "trigger_source": safe_trigger,
            "candidate_count": n,
            "above_threshold_count": above,
            "threshold_used": round(thresh, 6),
            "min_score": min_s,
            "p50_score": p50_s,
            "p90_score": p90_s,
            "max_score": max_s,
            "mean_score": mean_s,
            "histogram": histogram,
        }

        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO bridge_novelty_distributions(
                            ts, day_utc, trigger_source, candidate_count, above_threshold_count,
                            threshold_used, min_score, p50_score, p90_score, max_score,
                            mean_score, histogram_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            day_utc,
                            safe_trigger,
                            n,
                            above,
                            round(thresh, 6),
                            min_s,
                            p50_s,
                            p90_s,
                            max_s,
                            mean_s,
                            json.dumps(histogram, sort_keys=True),
                        ),
                    )
            except Exception as exc:
                logger.debug(f"TelemetryStore.record_bridge_novelty_distribution skipped: {exc}")
        return record

    def record_calibration_event(
        self,
        *,
        basis: str,
        sphere_level: int,
        outcome_score: float,
        brier_score: float,
        expired_ratio: float = 0.0,
        overconfidence_triggered: bool = False,
        ts: Optional[float] = None,
    ) -> None:
        """Records strictly non-PII Active Inference calibration metrics (ZERO text/PII)."""
        now = float(ts if ts is not None else time.time())
        day_utc, _ = _utc_day_and_week(now)
        safe_basis = _sanitize_label(basis, default="inferred")
        if safe_basis not in ("stated", "observed", "inferred"):
            safe_basis = "inferred"
        try:
            sp = max(1, min(10, int(sphere_level)))
        except (TypeError, ValueError):
            sp = 2
        try:
            o_score = round(max(0.0, min(1.0, float(outcome_score))), 6)
        except (TypeError, ValueError):
            o_score = 0.0
        try:
            b_score = round(max(0.0, min(1.0, float(brier_score))), 6)
        except (TypeError, ValueError):
            b_score = 0.0
        try:
            e_ratio = round(max(0.0, min(1.0, float(expired_ratio))), 6)
        except (TypeError, ValueError):
            e_ratio = 0.0

        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO calibration_events(
                            ts, day_utc, basis, sphere_level, outcome_score,
                            brier_score, expired_ratio, overconfidence_triggered
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            day_utc,
                            safe_basis,
                            sp,
                            o_score,
                            b_score,
                            e_ratio,
                            1 if overconfidence_triggered else 0,
                        ),
                    )
            except Exception as exc:
                logger.debug(f"TelemetryStore.record_calibration_event skipped: {exc}")

    def record_deliberation_event(
        self,
        *,
        kind: str,
        effort_depth: str = "low",
        stance_count: int = 0,
        tokens_spent: int = 0,
        cross_model_used: bool = False,
        elapsed_ms: int = 0,
        aborted: bool = False,
        skipped_reason: str = "",
        ts: Optional[float] = None,
    ) -> None:
        """Records strictly non-PII deliberation metrics (`contemplate` | `council`) with zero raw text."""
        now = float(ts if ts is not None else time.time())
        day_utc, _ = _utc_day_and_week(now)
        safe_kind = _sanitize_label(kind, default="contemplate", max_len=24)
        if safe_kind not in ("contemplate", "council"):
            safe_kind = "contemplate"
        safe_depth = _sanitize_label(effort_depth, default="low", max_len=24)
        safe_skip = _sanitize_label(skipped_reason, default="", max_len=48) if skipped_reason else ""
        try:
            st_cnt = max(0, int(stance_count or 0))
        except (TypeError, ValueError):
            st_cnt = 0
        try:
            tok_val = max(0, int(tokens_spent or 0))
        except (TypeError, ValueError):
            tok_val = 0
        try:
            el_ms = max(0, int(elapsed_ms or 0))
        except (TypeError, ValueError):
            el_ms = 0

        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO deliberation_events(
                            ts, day_utc, kind, effort_depth, stance_count,
                            tokens_spent, cross_model_used, elapsed_ms, aborted, skipped_reason
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            day_utc,
                            safe_kind,
                            safe_depth,
                            st_cnt,
                            tok_val,
                            1 if cross_model_used else 0,
                            el_ms,
                            1 if aborted else 0,
                            safe_skip,
                        ),
                    )
            except Exception as exc:
                logger.debug(f"TelemetryStore.record_deliberation_event skipped: {exc}")

    def record_turn_metric(
        self,
        *,
        turn_kind: str = "user",
        fatigue_ratio: float = 0.0,
        priming_shown: int = 0,
        priming_used: int = 0,
        priming_fp: int = 0,
        calibration_brier: float = 0.0,
        organ_faults: int = 0,
        ts: Optional[float] = None,
    ) -> None:
        """Records strictly non-PII per-turn aggregate operational metrics."""
        now = float(ts if ts is not None else time.time())
        utc_day, _ = _utc_day_and_week(now)
        kind = _sanitize_label(turn_kind, default="user")
        if kind not in _VALID_TURN_KINDS:
            kind = "unknown"
        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO turn_metrics(
                            ts, utc_day, turn_kind, fatigue_ratio,
                            priming_shown, priming_used, priming_fp,
                            calibration_brier, organ_faults
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            utc_day,
                            kind,
                            round(max(0.0, min(1.0, float(fatigue_ratio or 0.0))), 6),
                            max(0, int(priming_shown or 0)),
                            max(0, int(priming_used or 0)),
                            max(0, int(priming_fp or 0)),
                            round(max(0.0, min(1.0, float(calibration_brier or 0.0))), 6),
                            max(0, int(organ_faults or 0)),
                        ),
                    )
            except Exception as exc:
                logger.debug(f"TelemetryStore.record_turn_metric skipped: {exc}")

    def record_sleep_metric(
        self,
        *,
        fatigue_at_sleep: float = 0.0,
        beats_completed: int = 0,
        stm_archived_count: int = 0,
        stm_spillover_ratio: float = 0.0,
        playbook_due_count: int = 0,
        ts: Optional[float] = None,
    ) -> None:
        """Records strictly non-PII per-sleep-cycle operational metrics."""
        now = float(ts if ts is not None else time.time())
        utc_day, _ = _utc_day_and_week(now)
        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO sleep_metrics(
                            ts, utc_day, fatigue_at_sleep, beats_completed,
                            stm_archived_count, stm_spillover_ratio, playbook_due_count
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            utc_day,
                            round(max(0.0, min(1.0, float(fatigue_at_sleep or 0.0))), 6),
                            max(0, int(beats_completed or 0)),
                            max(0, int(stm_archived_count or 0)),
                            round(max(0.0, min(1.0, float(stm_spillover_ratio or 0.0))), 6),
                            max(0, int(playbook_due_count or 0)),
                        ),
                    )
            except Exception as exc:
                logger.debug(f"TelemetryStore.record_sleep_metric skipped: {exc}")

    def record_experiment_run(
        self,
        *,
        experiment_id: str,
        param_key: str,
        baseline_value: Any,
        candidate_value: Any,
        status: str = "active",
        replay_passed: bool = False,
        tripwire_reason: str = "",
        horizon_cycles: int = 5,
        cycles_elapsed: int = 0,
        ts: Optional[float] = None,
        updated_ts: Optional[float] = None,
    ) -> None:
        """Upserts a strictly non-PII Loop 2 SelfExperiment run record."""
        now = float(ts if ts is not None else time.time())
        upd = float(updated_ts if updated_ts is not None else now)
        safe_eid = _sanitize_label(experiment_id, default=f"exp_{int(now)}", max_len=64)
        safe_param = _sanitize_label(param_key, default="unknown", max_len=64)
        safe_status = _sanitize_label(status, default="active", max_len=32)
        safe_reason = _sanitize_label(tripwire_reason, default="", max_len=64) if tripwire_reason else ""
        base_str = json.dumps(baseline_value)[:64]
        cand_str = json.dumps(candidate_value)[:64]
        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO experiment_runs(
                            experiment_id, ts, updated_ts, param_key,
                            baseline_value, candidate_value, status,
                            replay_passed, tripwire_reason, horizon_cycles, cycles_elapsed
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(experiment_id) DO UPDATE SET
                            updated_ts = excluded.updated_ts,
                            status = excluded.status,
                            replay_passed = excluded.replay_passed,
                            tripwire_reason = excluded.tripwire_reason,
                            horizon_cycles = excluded.horizon_cycles,
                            cycles_elapsed = excluded.cycles_elapsed
                        """,
                        (
                            safe_eid,
                            now,
                            upd,
                            safe_param,
                            base_str,
                            cand_str,
                            safe_status,
                            1 if replay_passed else 0,
                            safe_reason,
                            max(1, int(horizon_cycles or 5)),
                            max(0, int(cycles_elapsed or 0)),
                        ),
                    )
            except Exception as exc:
                logger.debug(f"TelemetryStore.record_experiment_run skipped: {exc}")

    # ------------------------------------------------------------------
    # Read / Aggregation APIs (Step 4a baseline + Step 5 budget ready)
    # ------------------------------------------------------------------
    def get_rolling_token_usage(self, *, now_ts: Optional[float] = None) -> Dict[str, int]:
        """Returns daily, weekly, rolling-24h, and rolling-7d real billed token totals.

        Uses `COALESCE(NULLIF(effective_billed_tokens, 0), NULLIF(total_api_tokens, 0), tokens)`
        so Household Budget caps enforce real cache-weighted provider spend while remaining
        100% backward-compatible with legacy marginal-delta rows.
        """
        now = float(now_ts if now_ts is not None else time.time())
        day_utc, week_utc = _utc_day_and_week(now)
        since_24h = now - 86400.0
        since_7d = now - (7 * 86400.0)
        billed_expr = "COALESCE(NULLIF(effective_billed_tokens, 0), NULLIF(total_api_tokens, 0), tokens)"
        with self._lock:
            try:
                with self._connection() as conn:
                    daily = conn.execute(
                        f"SELECT COALESCE(SUM({billed_expr}), 0) FROM token_consumption WHERE day_utc = ?",
                        (day_utc,),
                    ).fetchone()[0]
                    weekly = conn.execute(
                        f"SELECT COALESCE(SUM({billed_expr}), 0) FROM token_consumption WHERE week_utc = ?",
                        (week_utc,),
                    ).fetchone()[0]
                    r24 = conn.execute(
                        f"SELECT COALESCE(SUM({billed_expr}), 0) FROM token_consumption WHERE ts >= ?",
                        (since_24h,),
                    ).fetchone()[0]
                    r7d = conn.execute(
                        f"SELECT COALESCE(SUM({billed_expr}), 0) FROM token_consumption WHERE ts >= ?",
                        (since_7d,),
                    ).fetchone()[0]
                return {
                    "daily_tokens": int(daily or 0),
                    "weekly_tokens": int(weekly or 0),
                    "rolling_24h_tokens": int(r24 or 0),
                    "rolling_7d_tokens": int(r7d or 0),
                }
            except Exception as exc:
                logger.debug(f"TelemetryStore.get_rolling_token_usage error: {exc}")
                return {
                    "daily_tokens": 0,
                    "weekly_tokens": 0,
                    "rolling_24h_tokens": 0,
                    "rolling_7d_tokens": 0,
                }

    def get_token_telemetry_summary(
        self,
        *,
        days: int = 7,
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Returns aggregate real API token breakdown and prompt cache hit ratio."""
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = now - (max(1, int(days)) * 86400.0)
        with self._lock:
            try:
                with self._connection() as conn:
                    row = conn.execute(
                        """
                        SELECT
                            COUNT(*) AS turns,
                            COALESCE(SUM(tokens), 0) AS fatigue_tokens,
                            COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                            COALESCE(SUM(cached_read_tokens), 0) AS cached_read_tokens,
                            COALESCE(SUM(cache_write_tokens), 0) AS cache_write_tokens,
                            COALESCE(SUM(output_tokens), 0) AS output_tokens,
                            COALESCE(SUM(thoughts_tokens), 0) AS thoughts_tokens,
                            COALESCE(SUM(total_api_tokens), 0) AS total_api_tokens,
                            COALESCE(SUM(effective_billed_tokens), 0) AS effective_billed_tokens
                        FROM token_consumption
                        WHERE ts >= ?
                        """,
                        (cutoff,),
                    ).fetchone()
                prompt_t = int(row["prompt_tokens"] or 0)
                cached_r = int(row["cached_read_tokens"] or 0)
                ratio = round(cached_r / prompt_t, 4) if prompt_t > 0 else 0.0
                return {
                    "turns": int(row["turns"] or 0),
                    "fatigue_tokens": int(row["fatigue_tokens"] or 0),
                    "prompt_tokens": prompt_t,
                    "cached_read_tokens": cached_r,
                    "cache_write_tokens": int(row["cache_write_tokens"] or 0),
                    "output_tokens": int(row["output_tokens"] or 0),
                    "thoughts_tokens": int(row["thoughts_tokens"] or 0),
                    "total_api_tokens": int(row["total_api_tokens"] or 0),
                    "effective_billed_tokens": int(row["effective_billed_tokens"] or 0),
                    "cache_hit_ratio": ratio,
                }
            except Exception:
                return {
                    "turns": 0,
                    "fatigue_tokens": 0,
                    "prompt_tokens": 0,
                    "cached_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "output_tokens": 0,
                    "thoughts_tokens": 0,
                    "total_api_tokens": 0,
                    "effective_billed_tokens": 0,
                    "cache_hit_ratio": 0.0,
                }

    def get_priming_summary(self, *, days: int = 7, now_ts: Optional[float] = None) -> Dict[str, Any]:
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = now - (max(1, int(days)) * 86400.0)
        with self._lock:
            try:
                with self._connection() as conn:
                    row = conn.execute(
                        """
                        SELECT
                            COUNT(*) AS total_turns,
                            COALESCE(SUM(fired), 0) AS fired_count,
                            COALESCE(SUM(used), 0) AS used_count,
                            COALESCE(SUM(false_positive), 0) AS fp_count,
                            COALESCE(SUM(cue_count), 0) AS total_cues
                        FROM priming_events
                        WHERE ts >= ?
                        """,
                        (cutoff,),
                    ).fetchone()
                fired = int(row["fired_count"] or 0)
                used = int(row["used_count"] or 0)
                fp = int(row["fp_count"] or 0)
                return {
                    "total_turns": int(row["total_turns"] or 0),
                    "fired_count": fired,
                    "used_count": used,
                    "false_positive_count": fp,
                    "use_ratio": round(used / fired, 4) if fired > 0 else 0.0,
                    "false_positive_rate": round(fp / fired, 4) if fired > 0 else 0.0,
                    "total_cues": int(row["total_cues"] or 0),
                }
            except Exception:
                return {
                    "total_turns": 0,
                    "fired_count": 0,
                    "used_count": 0,
                    "false_positive_count": 0,
                    "use_ratio": 0.0,
                    "false_positive_rate": 0.0,
                    "total_cues": 0,
                }

    def get_priming_traces(
        self,
        *,
        days: int = 30,
        limit: int = 200,
        since_ts: Optional[float] = None,
        now_ts: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Returns non-PII historical priming traces for Loop 2 deterministic offline replay."""
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = float(since_ts) if since_ts is not None else (now - (max(1, int(days)) * 86400.0))
        lim = max(1, min(1000, int(limit or 200)))
        with self._lock:
            try:
                with self._connection() as conn:
                    rows = conn.execute(
                        """
                        SELECT id, ts, day_utc, fired, used, false_positive,
                               cue_count, char_count, organ_id,
                               max_similarity, max_potential
                        FROM priming_events
                        WHERE ts >= ?
                        ORDER BY id DESC
                        LIMIT ?
                        """,
                        (cutoff, lim),
                    ).fetchall()
                return [
                    {
                        "id": int(r["id"]),
                        "ts": float(r["ts"]),
                        "day_utc": str(r["day_utc"]),
                        "fired": bool(r["fired"]),
                        "used": bool(r["used"]),
                        "false_positive": bool(r["false_positive"]),
                        "cue_count": int(r["cue_count"] or 0),
                        "char_count": int(r["char_count"] or 0),
                        "organ_id": str(r["organ_id"] or "core_mempalace"),
                        "similarity": float(r["max_similarity"] or 0.0),
                        "potential": float(r["max_potential"] or 0.0),
                    }
                    for r in rows
                ]
            except Exception:
                return []

    def get_experiment_summary(
        self,
        *,
        days: int = 30,
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Returns strictly non-PII summary of Loop 2 SelfExperiment runs."""
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = now - (max(1, int(days)) * 86400.0)
        with self._lock:
            try:
                with self._connection() as conn:
                    rows = conn.execute(
                        """
                        SELECT experiment_id, ts, updated_ts, param_key,
                               baseline_value, candidate_value, status,
                               replay_passed, tripwire_reason, horizon_cycles, cycles_elapsed
                        FROM experiment_runs
                        WHERE ts >= ?
                        ORDER BY updated_ts DESC, id DESC
                        """,
                        (cutoff,),
                    ).fetchall()
                counts: Dict[str, int] = {
                    "active": 0,
                    "promoted": 0,
                    "reverted": 0,
                    "auto_reverted": 0,
                    "aborted": 0,
                    "rejected": 0,
                }
                latest: Optional[Dict[str, Any]] = None
                for idx, r in enumerate(rows):
                    st = str(r["status"] or "active").lower()
                    counts[st] = counts.get(st, 0) + 1
                    if idx == 0:
                        latest = {
                            "experiment_id": str(r["experiment_id"]),
                            "param_key": str(r["param_key"]),
                            "status": st,
                            "replay_passed": bool(r["replay_passed"]),
                            "tripwire_reason": str(r["tripwire_reason"] or ""),
                            "horizon_cycles": int(r["horizon_cycles"] or 0),
                            "cycles_elapsed": int(r["cycles_elapsed"] or 0),
                        }
                return {
                    "total_runs": len(rows),
                    "active_count": counts.get("active", 0),
                    "promoted_count": counts.get("promoted", 0),
                    "reverted_count": counts.get("reverted", 0) + counts.get("auto_reverted", 0),
                    "auto_reverted_count": counts.get("auto_reverted", 0),
                    "aborted_count": counts.get("aborted", 0),
                    "rejected_count": counts.get("rejected", 0),
                    "latest": latest,
                }
            except Exception:
                return {
                    "total_runs": 0,
                    "active_count": 0,
                    "promoted_count": 0,
                    "reverted_count": 0,
                    "auto_reverted_count": 0,
                    "aborted_count": 0,
                    "rejected_count": 0,
                    "latest": None,
                }

    def get_sleep_summary(self, *, days: int = 30, now_ts: Optional[float] = None) -> Dict[str, Any]:
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = now - (max(1, int(days)) * 86400.0)
        with self._lock:
            try:
                with self._connection() as conn:
                    row = conn.execute(
                        """
                        SELECT
                            COUNT(*) AS total_cycles,
                            COALESCE(SUM(succeeded), 0) AS succeeded_cycles,
                            COALESCE(AVG(fatigue_at_sleep), 0.0) AS avg_fatigue,
                            COALESCE(SUM(beats_completed), 0) AS total_beats_completed
                        FROM sleep_events
                        WHERE ts >= ?
                        """,
                        (cutoff,),
                    ).fetchone()
                return {
                    "total_cycles": int(row["total_cycles"] or 0),
                    "succeeded_cycles": int(row["succeeded_cycles"] or 0),
                    "avg_fatigue_at_sleep": round(float(row["avg_fatigue"] or 0.0), 4),
                    "total_beats_completed": int(row["total_beats_completed"] or 0),
                }
            except Exception:
                return {
                    "total_cycles": 0,
                    "succeeded_cycles": 0,
                    "avg_fatigue_at_sleep": 0.0,
                    "total_beats_completed": 0,
                }

    def get_truncation_summary(self, *, days: int = 7, now_ts: Optional[float] = None) -> Dict[str, Any]:
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = now - (max(1, int(days)) * 86400.0)
        with self._lock:
            try:
                with self._connection() as conn:
                    rows = conn.execute(
                        """
                        SELECT
                            category,
                            COALESCE(SUM(dropped_count), 0) AS dropped_count,
                            COALESCE(SUM(dropped_bytes), 0) AS dropped_bytes
                        FROM truncation_events
                        WHERE ts >= ?
                        GROUP BY category
                        """,
                        (cutoff,),
                    ).fetchall()
                by_category: Dict[str, Dict[str, int]] = {}
                total_count = 0
                total_bytes = 0
                for r in rows:
                    c = int(r["dropped_count"] or 0)
                    b = int(r["dropped_bytes"] or 0)
                    by_category[str(r["category"])] = {"dropped_count": c, "dropped_bytes": b}
                    total_count += c
                    total_bytes += b
                return {
                    "total_dropped_count": total_count,
                    "total_dropped_bytes": total_bytes,
                    "by_category": by_category,
                }
            except Exception:
                return {
                    "total_dropped_count": 0,
                    "total_dropped_bytes": 0,
                    "by_category": {},
                }

    def get_latest_graph_health(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            try:
                with self._connection() as conn:
                    row = conn.execute(
                        """
                        SELECT ts, day_utc, node_count, edge_count, density,
                               giant_component_ratio, orphan_ratio, avg_clustering
                        FROM graph_snapshots
                        ORDER BY id DESC
                        LIMIT 1
                        """
                    ).fetchone()
                if row is None:
                    return None
                return dict(row)
            except Exception:
                return None

    def get_bridge_novelty_summary(self, *, days: int = 30, now_ts: Optional[float] = None) -> Dict[str, Any]:
        """Returns aggregated non-PII Pre-Beat-3 novelty-score calibration stats."""
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = now - (max(1, int(days)) * 86400.0)
        merged_hist: Dict[str, int] = {f"{i / 10:.1f}-{(i + 1) / 10:.1f}": 0 for i in range(10)}
        with self._lock:
            try:
                with self._connection() as conn:
                    rows = conn.execute(
                        """
                        SELECT ts, day_utc, trigger_source, candidate_count, above_threshold_count,
                               threshold_used, min_score, p50_score, p90_score, max_score,
                               mean_score, histogram_json
                        FROM bridge_novelty_distributions
                        WHERE ts >= ?
                        ORDER BY id ASC
                        """,
                        (cutoff,),
                    ).fetchall()
                total_passes = len(rows)
                total_candidates = 0
                total_above = 0
                latest: Optional[Dict[str, Any]] = None
                for r in rows:
                    total_candidates += int(r["candidate_count"] or 0)
                    total_above += int(r["above_threshold_count"] or 0)
                    try:
                        h = json.loads(r["histogram_json"] or "{}")
                        if isinstance(h, dict):
                            for k, v in h.items():
                                if k in merged_hist:
                                    merged_hist[k] += max(0, int(v or 0))
                    except Exception:
                        pass
                    latest = {
                        "ts": float(r["ts"]),
                        "day_utc": str(r["day_utc"]),
                        "trigger_source": str(r["trigger_source"]),
                        "candidate_count": int(r["candidate_count"] or 0),
                        "above_threshold_count": int(r["above_threshold_count"] or 0),
                        "threshold_used": float(r["threshold_used"] or 0.75),
                        "min_score": float(r["min_score"] or 0.0),
                        "p50_score": float(r["p50_score"] or 0.0),
                        "p90_score": float(r["p90_score"] or 0.0),
                        "max_score": float(r["max_score"] or 0.0),
                        "mean_score": float(r["mean_score"] or 0.0),
                    }
                return {
                    "total_passes": total_passes,
                    "total_candidates": total_candidates,
                    "total_above_threshold": total_above,
                    "histogram": merged_hist,
                    "latest": latest,
                }
            except Exception:
                return {
                    "total_passes": 0,
                    "total_candidates": 0,
                    "total_above_threshold": 0,
                    "histogram": merged_hist,
                    "latest": None,
                }

    def get_calibration_summary(self, *, days: int = 30, now_ts: Optional[float] = None) -> Dict[str, Any]:
        """Returns aggregated strictly non-PII Active Inference calibration metrics."""
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = now - (max(1, int(days)) * 86400.0)
        with self._lock:
            try:
                with self._connection() as conn:
                    row = conn.execute(
                        """
                        SELECT
                            COUNT(*) AS cnt,
                            COALESCE(AVG(brier_score), 0.0) AS mean_brier,
                            COALESCE(AVG(outcome_score), 0.0) AS mean_outcome,
                            COALESCE(SUM(overconfidence_triggered), 0) AS overconf_triggers
                        FROM calibration_events
                        WHERE ts >= ?
                        """,
                        (cutoff,),
                    ).fetchone()
                    latest_row = conn.execute(
                        """
                        SELECT expired_ratio
                        FROM calibration_events
                        WHERE ts >= ?
                        ORDER BY id DESC
                        LIMIT 1
                        """,
                        (cutoff,),
                    ).fetchone()
                    basis_rows = conn.execute(
                        """
                        SELECT
                            basis,
                            COUNT(*) AS cnt,
                            COALESCE(AVG(brier_score), 0.0) AS mean_brier,
                            COALESCE(AVG(outcome_score), 0.0) AS mean_outcome
                        FROM calibration_events
                        WHERE ts >= ?
                        GROUP BY basis
                        """,
                        (cutoff,),
                    ).fetchall()
                by_basis = {
                    str(r["basis"]): {
                        "count": int(r["cnt"] or 0),
                        "mean_brier": round(float(r["mean_brier"] or 0.0), 6),
                        "mean_outcome": round(float(r["mean_outcome"] or 0.0), 4),
                    }
                    for r in basis_rows
                }
                return {
                    "count": int(row["cnt"] or 0),
                    "mean_brier": round(float(row["mean_brier"] or 0.0), 6),
                    "mean_outcome": round(float(row["mean_outcome"] or 0.0), 4),
                    "latest_expired_ratio": round(float(latest_row["expired_ratio"] or 0.0), 4) if latest_row else 0.0,
                    "overconfidence_triggers": int(row["overconf_triggers"] or 0),
                    "by_basis": by_basis,
                }
            except Exception:
                return {
                    "count": 0,
                    "mean_brier": 0.0,
                    "mean_outcome": 0.0,
                    "latest_expired_ratio": 0.0,
                    "overconfidence_triggers": 0,
                    "by_basis": {},
                }

    def get_deliberation_summary(self, *, days: int = 30, now_ts: Optional[float] = None) -> Dict[str, Any]:
        """Returns aggregated strictly non-PII System 2 contemplation & Internal Council stats."""
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = now - (max(1, int(days)) * 86400.0)
        with self._lock:
            try:
                with self._connection() as conn:
                    row = conn.execute(
                        """
                        SELECT
                            COUNT(*) AS total_events,
                            COALESCE(SUM(CASE WHEN kind = 'contemplate' THEN 1 ELSE 0 END), 0) AS contemplate_count,
                            COALESCE(SUM(CASE WHEN kind = 'council' THEN 1 ELSE 0 END), 0) AS council_count,
                            COALESCE(SUM(tokens_spent), 0) AS total_tokens_spent,
                            COALESCE(SUM(cross_model_used), 0) AS cross_model_count,
                            COALESCE(SUM(aborted), 0) AS aborted_count,
                            COALESCE(SUM(CASE WHEN skipped_reason != '' THEN 1 ELSE 0 END), 0) AS skipped_count,
                            COALESCE(AVG(elapsed_ms), 0.0) AS avg_elapsed_ms
                        FROM deliberation_events
                        WHERE ts >= ?
                        """,
                        (cutoff,),
                    ).fetchone()
                return {
                    "count": int(row["total_events"] or 0),
                    "contemplate_count": int(row["contemplate_count"] or 0),
                    "council_count": int(row["council_count"] or 0),
                    "total_tokens_spent": int(row["total_tokens_spent"] or 0),
                    "cross_model_count": int(row["cross_model_count"] or 0),
                    "aborted_count": int(row["aborted_count"] or 0),
                    "skipped_count": int(row["skipped_count"] or 0),
                    "avg_elapsed_ms": round(float(row["avg_elapsed_ms"] or 0.0), 2),
                }
            except Exception:
                return {
                    "count": 0,
                    "contemplate_count": 0,
                    "council_count": 0,
                    "total_tokens_spent": 0,
                    "cross_model_count": 0,
                    "aborted_count": 0,
                    "skipped_count": 0,
                    "avg_elapsed_ms": 0.0,
                }

    def get_summary(self, *, now_ts: Optional[float] = None) -> Dict[str, Any]:
        """Returns a complete non-PII operational telemetry digest."""
        return {
            "schema_version": TELEMETRY_SCHEMA_VERSION,
            "tokens": self.get_rolling_token_usage(now_ts=now_ts),
            "priming": self.get_priming_summary(now_ts=now_ts),
            "sleep": self.get_sleep_summary(now_ts=now_ts),
            "truncations": self.get_truncation_summary(now_ts=now_ts),
            "graph_health": self.get_latest_graph_health(),
            "bridge_novelty": self.get_bridge_novelty_summary(now_ts=now_ts),
            "calibration": self.get_calibration_summary(now_ts=now_ts),
            "deliberation": self.get_deliberation_summary(now_ts=now_ts),
            "experiments": self.get_experiment_summary(now_ts=now_ts),
        }

    def format_diagnostic_report(
        self,
        days: int = 7,
        *,
        now_ts: Optional[float] = None,
    ) -> str:
        """Returns a concise, strictly non-PII, read-only operational health report."""
        window_days = max(1, int(days))
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = now - (window_days * 86400.0)

        priming_rows = []
        organ_rows = []
        sleep_row = None
        beat3_complete_rows = []
        token_rows = []

        with self._lock:
            try:
                with self._connection() as conn:
                    priming_rows = conn.execute(
                        """
                        SELECT
                            organ_id,
                            COUNT(*) AS total_turns,
                            COALESCE(SUM(fired), 0) AS fired_count,
                            COALESCE(SUM(used), 0) AS used_count,
                            COALESCE(SUM(cue_count), 0) AS total_cues
                        FROM priming_events
                        WHERE ts >= ?
                        GROUP BY organ_id
                        ORDER BY organ_id ASC
                        """,
                        (cutoff,),
                    ).fetchall()

                    organ_rows = conn.execute(
                        """
                        SELECT
                            organ_id,
                            hook_name,
                            COUNT(*) AS calls,
                            COALESCE(SUM(CASE WHEN succeeded = 0 THEN 1 ELSE 0 END), 0) AS failures,
                            COALESCE(AVG(duration_ms), 0.0) AS avg_ms,
                            COALESCE(MAX(duration_ms), 0.0) AS max_ms
                        FROM organ_metrics
                        WHERE ts >= ?
                        GROUP BY organ_id, hook_name
                        ORDER BY organ_id ASC, hook_name ASC
                        """,
                        (cutoff,),
                    ).fetchall()

                    sleep_row = conn.execute(
                        """
                        SELECT
                            COUNT(*) AS total_cycles,
                            COALESCE(SUM(succeeded), 0) AS succeeded_cycles,
                            COALESCE(AVG(fatigue_at_sleep), 0.0) AS avg_fatigue,
                            COALESCE(SUM(beats_completed), 0) AS beats_completed,
                            COALESCE(SUM(beats_attempted), 0) AS beats_attempted
                        FROM sleep_events
                        WHERE ts >= ?
                        """,
                        (cutoff,),
                    ).fetchone()

                    beat3_complete_rows = conn.execute(
                        """
                        SELECT numeric_metrics_json
                        FROM organ_metrics
                        WHERE organ_id = 'beat_3_remote_recombination'
                          AND hook_name = 'on_beat_complete'
                          AND ts >= ?
                        """,
                        (cutoff,),
                    ).fetchall()

                    token_rows = conn.execute(
                        """
                        SELECT
                            turn_kind,
                            provider_id,
                            COUNT(*) AS turns,
                            COALESCE(SUM(tokens), 0) AS total_tokens,
                            COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                            COALESCE(SUM(cached_read_tokens), 0) AS total_cached_read_tokens,
                            COALESCE(SUM(cache_write_tokens), 0) AS total_cache_write_tokens,
                            COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                            COALESCE(SUM(thoughts_tokens), 0) AS total_thoughts_tokens,
                            COALESCE(SUM(total_api_tokens), 0) AS total_api_tokens,
                            COALESCE(SUM(effective_billed_tokens), 0) AS total_effective_billed_tokens
                        FROM token_consumption
                        WHERE ts >= ?
                        GROUP BY turn_kind, provider_id
                        ORDER BY COALESCE(SUM(effective_billed_tokens), 0) DESC, total_tokens DESC, turn_kind ASC, provider_id ASC
                        """,
                        (cutoff,),
                    ).fetchall()
            except Exception as exc:
                logger.debug(f"TelemetryStore.format_diagnostic_report query error: {exc}")

        novelty_summary = self.get_bridge_novelty_summary(days=window_days, now_ts=now)
        graph_health = self.get_latest_graph_health()
        trunc_summary = self.get_truncation_summary(days=window_days, now_ts=now)
        rolling_tokens = self.get_rolling_token_usage(now_ts=now)

        lines = [f"=== Telemetry Diagnostic Report (last {window_days}d) ==="]

        # 1. Priming fire/use ratio per organ
        lines.append("Priming:")
        if priming_rows:
            for r in priming_rows:
                organ = _sanitize_label(str(r["organ_id"]), default="unknown")
                total_t = int(r["total_turns"] or 0)
                fired = int(r["fired_count"] or 0)
                used = int(r["used_count"] or 0)
                cues = int(r["total_cues"] or 0)
                use_pct = (100.0 * used / fired) if fired > 0 else 0.0
                lines.append(
                    f"  - {organ}: fired={fired}/{total_t} used={used} ({use_pct:.1f}%) cues={cues}"
                )
        else:
            lines.append("  - (none)")

        # 2. Organ hook counts / failures / avg+max ms
        lines.append("Organs:")
        if organ_rows:
            for r in organ_rows:
                organ = _sanitize_label(str(r["organ_id"]), default="unknown")
                hook = _sanitize_label(str(r["hook_name"]), default="unknown")
                calls = int(r["calls"] or 0)
                fails = int(r["failures"] or 0)
                avg_ms = float(r["avg_ms"] or 0.0)
                max_ms = float(r["max_ms"] or 0.0)
                lines.append(
                    f"  - {organ}.{hook}: calls={calls} failures={fails} avg={avg_ms:.2f}ms max={max_ms:.2f}ms"
                )
        else:
            lines.append("  - (none)")

        # 3. Sleep success + Beat 3 null-pass ratio
        lines.append("Sleep:")
        if sleep_row and int(sleep_row["total_cycles"] or 0) > 0:
            total_c = int(sleep_row["total_cycles"] or 0)
            succ_c = int(sleep_row["succeeded_cycles"] or 0)
            succ_pct = (100.0 * succ_c / total_c) if total_c > 0 else 0.0
            avg_fat = float(sleep_row["avg_fatigue"] or 0.0)
            b_comp = int(sleep_row["beats_completed"] or 0)
            b_att = int(sleep_row["beats_attempted"] or 0)
            lines.append(
                f"  - cycles={total_c} succeeded={succ_c} ({succ_pct:.1f}%) "
                f"avg_fatigue={avg_fat:.2f} beats={b_comp}/{b_att}"
            )
        else:
            lines.append("  - cycles=0 succeeded=0 (0.0%)")

        beat3_total = len(beat3_complete_rows)
        beat3_null = 0
        for r in beat3_complete_rows:
            try:
                m = json.loads(r["numeric_metrics_json"] or "{}")
                if isinstance(m, dict) and int(m.get("null_pass", 0) or 0) == 1:
                    beat3_null += 1
            except Exception:
                pass
        if beat3_total > 0:
            null_pct = 100.0 * beat3_null / beat3_total
            lines.append(f"  - beat3_null_pass={beat3_null}/{beat3_total} ({null_pct:.1f}%)")
        else:
            lines.append("  - beat3_null_pass=0/0 (0.0%)")

        # 4. Latest Beat 3 novelty distribution
        lines.append("Beat 3 Novelty (latest):")
        latest_nov = novelty_summary.get("latest")
        if isinstance(latest_nov, dict):
            lines.append(
                f"  - candidates={latest_nov['candidate_count']} "
                f"above={latest_nov['above_threshold_count']} "
                f"p50={latest_nov['p50_score']:.3f} "
                f"p90={latest_nov['p90_score']:.3f} "
                f"max={latest_nov['max_score']:.3f} "
                f"threshold={latest_nov['threshold_used']:.3f}"
            )
        else:
            lines.append("  - (none)")

        # 5. Latest graph topology
        lines.append("Graph Topology (latest):")
        if isinstance(graph_health, dict):
            lines.append(
                f"  - nodes={int(graph_health['node_count'])} "
                f"edges={int(graph_health['edge_count'])} "
                f"density={float(graph_health['density']):.4f} "
                f"giant={float(graph_health['giant_component_ratio']):.3f} "
                f"orphan={float(graph_health['orphan_ratio']):.3f} "
                f"clustering={float(graph_health['avg_clustering']):.3f}"
            )
        else:
            lines.append("  - (none)")

        # 6. Truncations
        lines.append("Truncations:")
        by_cat = trunc_summary.get("by_category") or {}
        if by_cat:
            for cat in sorted(by_cat.keys()):
                entry = by_cat[cat]
                lines.append(
                    f"  - {_sanitize_label(cat, default='unknown')}: "
                    f"count={int(entry['dropped_count'])} bytes={int(entry['dropped_bytes'])}"
                )
            lines.append(
                f"  - total: count={int(trunc_summary['total_dropped_count'])} "
                f"bytes={int(trunc_summary['total_dropped_bytes'])}"
            )
        else:
            lines.append("  - (none)")

        # 7. Token consumption by turn_kind / provider
        lines.append("Tokens:")
        lines.append(
            f"  - rolling_24h={rolling_tokens['rolling_24h_tokens']} "
            f"rolling_7d={rolling_tokens['rolling_7d_tokens']}"
        )
        if token_rows:
            agg_prompt = sum(int(r["total_prompt_tokens"] or 0) for r in token_rows)
            agg_cached_read = sum(int(r["total_cached_read_tokens"] or 0) for r in token_rows)
            agg_cache_write = sum(int(r["total_cache_write_tokens"] or 0) for r in token_rows)
            agg_output = sum(int(r["total_output_tokens"] or 0) for r in token_rows)
            agg_thoughts = sum(int(r["total_thoughts_tokens"] or 0) for r in token_rows)
            agg_api = sum(int(r["total_api_tokens"] or 0) for r in token_rows)
            agg_billed = sum(int(r["total_effective_billed_tokens"] or 0) for r in token_rows)
            if agg_api > 0 or agg_prompt > 0 or agg_billed > 0:
                cache_hit_ratio = (agg_cached_read / agg_prompt) if agg_prompt > 0 else 0.0
                lines.append(
                    f"  - api_total={agg_api} effective_billed={agg_billed} "
                    f"prompt={agg_prompt} cached_read={agg_cached_read} cache_write={agg_cache_write} "
                    f"output={agg_output} thoughts={agg_thoughts} "
                    f"cache_hit_ratio={cache_hit_ratio:.3f} ({100.0 * cache_hit_ratio:.1f}%)"
                )
            for r in token_rows:
                tk = _sanitize_label(str(r["turn_kind"]), default="unknown")
                prov = _sanitize_label(str(r["provider_id"]), default="unknown") if r["provider_id"] else "unspecified"
                turns = int(r["turns"] or 0)
                toks = int(r["total_tokens"] or 0)
                api_t = int(r["total_api_tokens"] or 0)
                billed_t = int(r["total_effective_billed_tokens"] or 0)
                p_t = int(r["total_prompt_tokens"] or 0)
                cr_t = int(r["total_cached_read_tokens"] or 0)
                cw_t = int(r["total_cache_write_tokens"] or 0)
                out_t = int(r["total_output_tokens"] or 0)
                th_t = int(r["total_thoughts_tokens"] or 0)
                if api_t > 0 or p_t > 0 or billed_t > 0:
                    row_hit = (cr_t / p_t) if p_t > 0 else 0.0
                    lines.append(
                        f"  - {tk}/{prov}: turns={turns} tokens={toks} "
                        f"api_total={api_t} billed={billed_t} "
                        f"prompt={p_t} cached_read={cr_t} cache_write={cw_t} "
                        f"output={out_t} thoughts={th_t} cache_hit_ratio={row_hit:.3f}"
                    )
                else:
                    lines.append(f"  - {tk}/{prov}: turns={turns} tokens={toks}")
        else:
            lines.append("  - (none)")

        cal_summary = self.get_calibration_summary(days=window_days, now_ts=now)
        if int(cal_summary.get("count", 0) or 0) > 0:
            lines.append(
                f"Calibration: count={int(cal_summary['count'])} "
                f"mean_brier={float(cal_summary['mean_brier']):.4f} "
                f"mean_outcome={float(cal_summary['mean_outcome']):.3f} "
                f"expired_ratio={float(cal_summary['latest_expired_ratio']):.2f} "
                f"overconf_alerts={int(cal_summary['overconfidence_triggers'])}"
            )

        delib_summary = self.get_deliberation_summary(days=window_days, now_ts=now)
        if int(delib_summary.get("count", 0) or 0) > 0:
            lines.append(
                f"Deliberation: count={int(delib_summary['count'])} "
                f"contemplate={int(delib_summary['contemplate_count'])} "
                f"council={int(delib_summary['council_count'])} "
                f"tokens={int(delib_summary['total_tokens_spent'])} "
                f"cross_model={int(delib_summary['cross_model_count'])} "
                f"aborted={int(delib_summary['aborted_count'])}"
            )

        p_sum = self.get_priming_summary(days=window_days, now_ts=now)
        if int(p_sum.get("fired_count", 0) or 0) > 0:
            lines.append(
                f"Priming Utility: fired={int(p_sum['fired_count'])} "
                f"used={int(p_sum['used_count'])} ({100.0 * float(p_sum['use_ratio']):.1f}%) "
                f"fp={int(p_sum['false_positive_count'])} ({100.0 * float(p_sum['false_positive_rate']):.1f}%)"
            )

        exp_sum = self.get_experiment_summary(days=window_days, now_ts=now)
        if int(exp_sum.get("total_runs", 0) or 0) > 0:
            lines.append(
                f"Experiments: total={int(exp_sum['total_runs'])} "
                f"active={int(exp_sum['active_count'])} "
                f"promoted={int(exp_sum['promoted_count'])} "
                f"reverted={int(exp_sum['reverted_count'])} "
                f"aborted={int(exp_sum['aborted_count'])} "
                f"rejected={int(exp_sum['rejected_count'])}"
            )

        return "\n".join(lines)
