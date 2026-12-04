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
import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Set

from config import paths

logger = logging.getLogger("core.telemetry_store")

TELEMETRY_SCHEMA_VERSION = 1

_SAFE_LABEL_RE = re.compile(r"[^a-zA-Z0-9_.\-]")
_VALID_TURN_KINDS = frozenset({"wake_up", "user", "pulse", "sleep", "contemplate", "unknown"})


def _sanitize_label(value: Any, default: str = "unknown", max_len: int = 64) -> str:
    """Restricts string fields to safe operational identifiers (never raw user text)."""
    if not isinstance(value, str):
        return default
    cleaned = _SAFE_LABEL_RE.sub("_", value.strip()).strip("_")
    if not cleaned:
        return default
    return cleaned[:max_len].lower()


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
                organ_id TEXT NOT NULL DEFAULT 'core_mempalace'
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
                low_token_mode INTEGER NOT NULL DEFAULT 0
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
            """
        )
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
        ts: Optional[float] = None,
    ) -> None:
        now = float(ts if ts is not None else time.time())
        day_utc, _ = _utc_day_and_week(now)
        safe_organ = _sanitize_label(organ_id, default="core_mempalace")
        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO priming_events(ts, day_utc, fired, used, cue_count, char_count, organ_id)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            day_utc,
                            1 if fired else 0,
                            1 if used else 0,
                            max(0, int(cue_count)),
                            max(0, int(char_count)),
                            safe_organ,
                        ),
                    )
            except Exception as exc:
                logger.debug(f"TelemetryStore.record_priming_event skipped: {exc}")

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
        tokens: int,
        turn_kind: str = "user",
        provider_id: str = "",
        low_token_mode: bool = False,
        ts: Optional[float] = None,
    ) -> None:
        tok = int(tokens)
        if tok <= 0:
            return
        now = float(ts if ts is not None else time.time())
        day_utc, week_utc = _utc_day_and_week(now)
        kind = _sanitize_label(turn_kind, default="user")
        if kind not in _VALID_TURN_KINDS:
            kind = "unknown"
        prov = _sanitize_label(provider_id, default="") if provider_id else ""
        with self._lock:
            try:
                with self._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO token_consumption(
                            ts, day_utc, week_utc, tokens, turn_kind, provider_id, low_token_mode
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            now,
                            day_utc,
                            week_utc,
                            tok,
                            kind,
                            prov,
                            1 if low_token_mode else 0,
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

    # ------------------------------------------------------------------
    # Read / Aggregation APIs (Step 4a baseline + Step 5 budget ready)
    # ------------------------------------------------------------------
    def get_rolling_token_usage(self, *, now_ts: Optional[float] = None) -> Dict[str, int]:
        """Returns daily, weekly, rolling-24h, and rolling-7d token consumption totals."""
        now = float(now_ts if now_ts is not None else time.time())
        day_utc, week_utc = _utc_day_and_week(now)
        since_24h = now - 86400.0
        since_7d = now - (7 * 86400.0)
        with self._lock:
            try:
                with self._connection() as conn:
                    daily = conn.execute(
                        "SELECT COALESCE(SUM(tokens), 0) FROM token_consumption WHERE day_utc = ?",
                        (day_utc,),
                    ).fetchone()[0]
                    weekly = conn.execute(
                        "SELECT COALESCE(SUM(tokens), 0) FROM token_consumption WHERE week_utc = ?",
                        (week_utc,),
                    ).fetchone()[0]
                    r24 = conn.execute(
                        "SELECT COALESCE(SUM(tokens), 0) FROM token_consumption WHERE ts >= ?",
                        (since_24h,),
                    ).fetchone()[0]
                    r7d = conn.execute(
                        "SELECT COALESCE(SUM(tokens), 0) FROM token_consumption WHERE ts >= ?",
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
                            COALESCE(SUM(cue_count), 0) AS total_cues
                        FROM priming_events
                        WHERE ts >= ?
                        """,
                        (cutoff,),
                    ).fetchone()
                fired = int(row["fired_count"] or 0)
                used = int(row["used_count"] or 0)
                return {
                    "total_turns": int(row["total_turns"] or 0),
                    "fired_count": fired,
                    "used_count": used,
                    "use_ratio": round(used / fired, 4) if fired > 0 else 0.0,
                    "total_cues": int(row["total_cues"] or 0),
                }
            except Exception:
                return {
                    "total_turns": 0,
                    "fired_count": 0,
                    "used_count": 0,
                    "use_ratio": 0.0,
                    "total_cues": 0,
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
        }
