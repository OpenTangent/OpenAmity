"""RSI Loop 2 — Offline-Replay Parameter Experiments Engine (`self_experiment_state.json`).

Open Amity v0.4.1 — Step 14:
- Strict cost-neutral autonomous allowlist (`core.morphological_memory.*` only) with
  hard kernel clamps and explicit rejection of cost-bearing (`core.somatic.*`,
  `core.memory_budgets.*`, `core.budget.*`) and governance/tool settings (`core.tools.*`,
  `core.identity_evolution.*`).
- Anti-p-hacking invariant:
  * Promotion REQUIRES a deterministic offline replay pass (0 LLM calls) over an isolated
    temporary copy of the agent's `morpho_graph.db` + historical `telemetry.db` priming
    traces (ZERO mutation of live graph or live `settings.json`).
  * Live safety tripwires perform fail-closed auto-abort / atomic checkpoint rollback ONLY
    and NEVER auto-promote from live variance.
- Single-variable bounded experiment invariant: at most 1 active experiment per agent
  (`horizon_sleep_cycles` clamped to `[2, 14]`, default `5`), pausing cycle counts cleanly
  when `core.low-token-mode` is active.
- Strict agent isolation, `state_barrier(agent_dir)` + `atomic_json_write()`, and
  fail-closed corrupt quarantine (`self_experiment_state.json.corrupt.<UTC_ts>`).
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
import sqlite3
import tempfile
import threading
import time
import uuid
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from config import paths
from core.backup_manager import enqueue_pending_system_notification
from core.file_utils import atomic_json_write
from core.morphological_layer import MorphologicalMemoryLayer
from core.runtime_governance import RuntimeGovernanceGuard
from core.settings_manager import SettingsManager
from core.state_barrier import state_barrier
from core.telemetry_store import TelemetryStore, compute_morpho_graph_metrics

logger = logging.getLogger("core.self_experiment")

EXPERIMENT_SCHEMA_VERSION = 1
MIN_HORIZON_CYCLES = 2
MAX_HORIZON_CYCLES = 14
DEFAULT_HORIZON_CYCLES = 5
MAX_HYPOTHESIS_CHARS = 280
MAX_HISTORY_ENTRIES = 50
MAX_CANONICAL_PROBE_TARGETS = 64
MAX_CANONICAL_COACT_PAIRS = 3

# Live & Offline Replay Safety Ceilings
GIANT_COMPONENT_CEILING = 0.85
ORPHAN_RATIO_CEILING = 0.65
BRIER_DEGRADATION_TRIPWIRE = 0.15
PRIMING_TRIPWIRE_MIN_FIRED = 10
PRIMING_FP_RATE_TRIPWIRE = 0.50

ALLOWED_EXPERIMENT_PARAMS: Dict[str, Dict[str, Any]] = {
    "core.morphological_memory.decay_per_minute": {"type": "float", "min": 0.0005, "max": 0.02},
    "core.morphological_memory.eta": {"type": "float", "min": 0.2, "max": 2.5},
    "core.morphological_memory.prospective_min_potential": {"type": "float", "min": 0.10, "max": 0.60},
    "core.morphological_memory.priming_sim_strong": {"type": "float", "min": 0.30, "max": 0.75},
    "core.morphological_memory.baseline_potential_enabled": {"type": "bool"},
    "core.morphological_memory.surprise_plasticity_enabled": {"type": "bool"},
}

FORBIDDEN_PARAM_PREFIXES: Tuple[str, ...] = (
    "core.somatic.",
    "core.memory_budgets.",
    "core.budget.",
    "core.tools.",
    "core.identity_evolution.",
    "core.provider_context_limits.",
    "core.auto-pulse.",
    "core.agent.",
)

FORBIDDEN_PARAM_EXACT: frozenset[str] = frozenset(
    {
        "core.somatic",
        "core.memory_budgets",
        "core.budget",
        "core.tools",
        "core.identity_evolution",
        "core.api-provider",
        "core.paused",
        "core.low-token-mode",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def validate_experiment_param(param_key: str, candidate_value: Any) -> Any:
    """Validates `param_key` and `candidate_value` against the strict cost-neutral allowlist.

    Raises:
        PermissionError: If `param_key` is cost-bearing, governance-protected, or non-allowlisted.
        ValueError: If `candidate_value` violates type or kernel clamp bounds.
    """
    key = str(param_key or "").strip()
    if not key:
        raise PermissionError("Policy violation: empty parameter key cannot be tuned.")

    if key in FORBIDDEN_PARAM_EXACT or any(key.startswith(pref) for pref in FORBIDDEN_PARAM_PREFIXES):
        raise PermissionError(
            f"Policy violation: cost-bearing or governance-protected parameter '{key}' "
            "cannot be autonomously tuned."
        )

    spec = ALLOWED_EXPERIMENT_PARAMS.get(key)
    if spec is None:
        raise PermissionError(
            f"Policy violation: parameter '{key}' is not on the cost-neutral autonomous allowlist. "
            f"Allowed: {sorted(ALLOWED_EXPERIMENT_PARAMS.keys())}."
        )

    expected_type = spec["type"]
    if expected_type == "bool":
        if not isinstance(candidate_value, bool):
            raise ValueError(
                f"Invalid value for '{key}': expected boolean (true/false), got {type(candidate_value).__name__}."
            )
        return bool(candidate_value)

    if expected_type == "float":
        if isinstance(candidate_value, bool) or not isinstance(candidate_value, (int, float)):
            raise ValueError(
                f"Invalid value for '{key}': expected finite float in [{spec['min']}, {spec['max']}], "
                f"got {candidate_value!r}."
            )
        fval = float(candidate_value)
        if not math.isfinite(fval):
            raise ValueError(f"Invalid non-finite float value for '{key}': {candidate_value!r}.")
        lo = float(spec["min"])
        hi = float(spec["max"])
        if fval < lo or fval > hi:
            raise ValueError(
                f"Kernel clamp violation for '{key}': {fval} is outside allowed range [{lo}, {hi}]."
            )
        return round(fval, 6)

    raise ValueError(f"Unsupported parameter type spec for '{key}': {expected_type}")


def _copy_sqlite_readonly(src_db_path: str, dst_db_path: str) -> bool:
    """Safely snapshots a SQLite DB (including WAL state) to `dst_db_path` without mutating source."""
    if not src_db_path or not os.path.isfile(src_db_path):
        return False
    os.makedirs(os.path.dirname(dst_db_path), exist_ok=True)
    src_conn: Optional[sqlite3.Connection] = None
    dst_conn: Optional[sqlite3.Connection] = None
    try:
        src_conn = sqlite3.connect(f"file:{src_db_path}?mode=ro", uri=True, timeout=5.0)
        dst_conn = sqlite3.connect(dst_db_path, timeout=5.0)
        src_conn.backup(dst_conn)
        return True
    except Exception:
        # Fallback to plain connection backup if read-only URI hits WAL-less/uninitialized edge case
        try:
            if src_conn is not None:
                src_conn.close()
                src_conn = None
            src_conn = sqlite3.connect(src_db_path, timeout=5.0)
            if dst_conn is None:
                dst_conn = sqlite3.connect(dst_db_path, timeout=5.0)
            src_conn.backup(dst_conn)
            return True
        except Exception as exc:
            logger.debug(f"SelfExperiment: Failed copying morpho_graph.db for replay: {exc}")
            return False
    finally:
        if dst_conn is not None:
            try:
                dst_conn.close()
            except Exception:
                pass
        if src_conn is not None:
            try:
                src_conn.close()
            except Exception:
                pass


def _compute_graph_health_score(metrics: Mapping[str, Any]) -> float:
    """Deterministic composite graph health score balancing connectivity, modularity, and attractors."""
    orphan = float(metrics.get("orphan_ratio", 0.0) or 0.0)
    giant = float(metrics.get("giant_component_ratio", 0.0) or 0.0)
    clustering = float(metrics.get("avg_clustering", 0.0) or 0.0)
    attractors = int(metrics.get("attractor_count", 0) or 0)
    hairball_excess = max(0.0, giant - 0.50) * 2.0
    score = (
        (1.0 - orphan) * 0.45
        + (1.0 - min(1.0, hairball_excess)) * 0.35
        + min(1.0, clustering + (0.15 if attractors > 0 else 0.0)) * 0.20
    )
    return round(max(0.0, min(1.0, score)), 6)


def _select_canonical_probes(layer: MorphologicalMemoryLayer) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Deterministically selects probe target drawers and co-activation pairs from a graph copy."""
    probe_targets: List[str] = []
    coact_pairs: List[Tuple[str, str]] = []
    try:
        with layer._get_conn() as conn:
            node_rows = conn.execute("SELECT drawer_id FROM morpho_nodes ORDER BY drawer_id ASC").fetchall()
            nodes = [str(r["drawer_id"]) for r in node_rows]
            node_set = set(nodes)

            # 1. Existing live ('ok') and legacy ('active' / NULL) setpoints first
            sp_rows = conn.execute(
                "SELECT target_drawers_json FROM morpho_setpoints "
                "WHERE COALESCE(status, 'ok') IN ('ok', 'active') "
                "ORDER BY goal_key ASC"
            ).fetchall()
            seen_targets: set[str] = set()
            for r in sp_rows:
                try:
                    tlist = json.loads(r["target_drawers_json"] or "[]")
                    if isinstance(tlist, list):
                        for d in tlist:
                            if not isinstance(d, str):
                                continue
                            raw_d = d.strip()
                            if not raw_d:
                                continue
                            cand_d = layer._canonical_id(raw_d) if hasattr(layer, "_canonical_id") else raw_d
                            if node_set and cand_d not in node_set:
                                continue
                            if cand_d not in seen_targets:
                                seen_targets.add(cand_d)
                                probe_targets.append(cand_d)
                                if len(probe_targets) >= MAX_CANONICAL_PROBE_TARGETS:
                                    break
                except Exception:
                    pass
                if len(probe_targets) >= MAX_CANONICAL_PROBE_TARGETS:
                    break

            is_v3 = layer._is_v3_schema(conn) if hasattr(layer, "_is_v3_schema") else False
            if is_v3:
                edge_rows = conn.execute(
                    """
                    SELECT source_id, target_id, weight
                    FROM morpho_edges
                    WHERE COALESCE(polarity, 1) > 0
                      AND COALESCE(edge_type, 'associative') IN ('associative', 'semantic_bridge', 'supports', 'reframes')
                    ORDER BY weight ASC, source_id ASC, target_id ASC
                    """
                ).fetchall()
            else:
                edge_rows = conn.execute(
                    "SELECT source_id, target_id, weight FROM morpho_edges ORDER BY weight ASC, source_id ASC, target_id ASC"
                ).fetchall()

            degree: Dict[str, int] = {nid: 0 for nid in nodes}
            seen_undir: set[Tuple[str, str]] = set()
            all_undir_edges: List[Tuple[str, str]] = []
            for r in edge_rows:
                u, v = str(r["source_id"]), str(r["target_id"])
                if u in degree and v in degree and u != v:
                    pair = (u, v) if u < v else (v, u)
                    if pair not in seen_undir:
                        seen_undir.add(pair)
                        degree[u] += 1
                        degree[v] += 1
                        all_undir_edges.append(pair)

            if not probe_targets and nodes:
                # Pick up to 2 highest-degree connected nodes deterministically
                ranked = sorted(nodes, key=lambda nid: (-degree.get(nid, 0), nid))
                probe_targets = ranked[: min(2, len(ranked))]

            # 2. Prefer deterministic pairs incident to probe_targets so co-activation probes
            #    actually exercise relaxation conductance rather than disconnected graph islands:
            #    (a) 1-hop boundary edges connecting a probe_target to a non-target neighbour,
            #    (b) internal edges connecting two probe_targets,
            #    (c) fallback to remaining deterministic edges / low-degree node pairing.
            target_set = set(probe_targets)
            seen_pairs: set[Tuple[str, str]] = set()

            def _add_pair(p: Tuple[str, str]) -> None:
                norm = (p[0], p[1]) if p[0] < p[1] else (p[1], p[0])
                if norm[0] != norm[1] and norm not in seen_pairs and len(coact_pairs) < MAX_CANONICAL_COACT_PAIRS:
                    seen_pairs.add(norm)
                    coact_pairs.append(norm)

            if target_set:
                for pair in all_undir_edges:
                    if (pair[0] in target_set) != (pair[1] in target_set):
                        _add_pair(pair)
                        if len(coact_pairs) >= MAX_CANONICAL_COACT_PAIRS:
                            break
                if len(coact_pairs) < MAX_CANONICAL_COACT_PAIRS:
                    for pair in all_undir_edges:
                        if (pair[0] in target_set) and (pair[1] in target_set):
                            _add_pair(pair)
                            if len(coact_pairs) >= MAX_CANONICAL_COACT_PAIRS:
                                break

            if len(coact_pairs) < MAX_CANONICAL_COACT_PAIRS:
                for pair in all_undir_edges:
                    _add_pair(pair)
                    if len(coact_pairs) >= MAX_CANONICAL_COACT_PAIRS:
                        break

            # If fewer than 2 co-activation pairs from existing edges, pair probe_targets with
            # highest-degree non-targets first, then fall back to lowest-degree node pairing.
            if len(coact_pairs) < 2 and len(nodes) >= 2:
                if probe_targets:
                    non_targets = sorted(
                        (nid for nid in nodes if nid not in target_set),
                        key=lambda nid: (-degree.get(nid, 0), nid),
                    )
                    for t_id in probe_targets:
                        for n_id in non_targets:
                            _add_pair((t_id, n_id))
                            if len(coact_pairs) >= MAX_CANONICAL_COACT_PAIRS:
                                break
                        if len(coact_pairs) >= MAX_CANONICAL_COACT_PAIRS:
                            break
                if len(coact_pairs) < 2:
                    by_low = sorted(nodes, key=lambda nid: (degree.get(nid, 0), nid))
                    for i in range(0, len(by_low) - 1, 2):
                        _add_pair((by_low[i], by_low[i + 1]))
                        if len(coact_pairs) >= MAX_CANONICAL_COACT_PAIRS:
                            break
    except Exception as exc:
        logger.debug(f"SelfExperiment: Failed selecting canonical probes: {exc}")
    return probe_targets[:MAX_CANONICAL_PROBE_TARGETS], coact_pairs[:MAX_CANONICAL_COACT_PAIRS]


def _replay_priming_traces(
    traces: Sequence[Mapping[str, Any]],
    *,
    field_name: str,
    threshold: float,
) -> Dict[str, Any]:
    """Deterministically evaluates priming precision/hit/FP rates at `threshold` over historical traces."""
    scored = [
        t for t in traces
        if float(t.get(field_name, 0.0) or 0.0) > 0.0
    ]
    fired = 0
    hits = 0
    explicit_fp = 0
    for t in scored:
        score = float(t.get(field_name, 0.0) or 0.0)
        if score >= threshold:
            fired += 1
            if bool(t.get("false_positive", False)):
                explicit_fp += 1
            elif bool(t.get("used", False)):
                hits += 1
    precision = round(hits / float(fired), 6) if fired > 0 else 0.0
    fp_rate = round(explicit_fp / float(fired), 6) if fired > 0 else 0.0
    return {
        "scored_traces": len(scored),
        "fired_count": fired,
        "hit_count": hits,
        "false_positive_count": explicit_fp,
        "precision": precision,
        "fp_rate": fp_rate,
    }


class SelfExperimentEngine:
    """Per-agent RSI Loop 2 Offline-Replay Parameter Experiments engine."""

    def __init__(
        self,
        agent_id: str,
        *,
        settings_manager: Optional[SettingsManager] = None,
        telemetry_store: Optional[TelemetryStore] = None,
        palace_path: Optional[str] = None,
        state_path: Optional[str] = None,
    ) -> None:
        self.agent_id = str(agent_id or "default")
        self.settings_manager = settings_manager or SettingsManager(agent_id=self.agent_id)
        self.telemetry_store = telemetry_store or TelemetryStore(self.agent_id)
        self.palace_path = os.path.abspath(palace_path or paths.get_mempalace_dir(self.agent_id))
        self.state_path = os.path.abspath(
            state_path or paths.get_self_experiment_state_path(self.agent_id)
        )
        self.agent_dir = os.path.dirname(self.state_path)
        self._lock = threading.RLock()
        self._governance = RuntimeGovernanceGuard()

    def _check_caller_isolation(self, caller_agent_id: Optional[str]) -> None:
        if caller_agent_id is None:
            return
        decision = self._governance.can_access_agent_state(str(caller_agent_id), self.agent_id)
        if not decision.allowed:
            raise PermissionError(decision.reason)

    def _empty_state(self) -> Dict[str, Any]:
        return {
            "schema_version": EXPERIMENT_SCHEMA_VERSION,
            "active": None,
            "history": [],
        }

    def _quarantine_corrupt_state(self, exc: Exception) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base_q = f"{self.state_path}.corrupt.{stamp}"
        q_path = base_q
        counter = 1
        while os.path.exists(q_path):
            q_path = f"{base_q}_{counter}"
            counter += 1
        try:
            os.replace(self.state_path, q_path)
        except OSError as move_err:
            raise RuntimeError(
                f"Corrupt self_experiment_state.json at {self.state_path} could not be quarantined ({move_err}): {exc}"
            ) from exc
        logger.error(
            f"SelfExperimentEngine[{self.agent_id}]: Quarantined corrupt state to {q_path}: {exc}"
        )
        raise RuntimeError(
            f"Corrupt self_experiment_state.json quarantined to {q_path}: {exc}"
        ) from exc

    def _load_unlocked(self) -> Dict[str, Any]:
        if not os.path.exists(self.state_path):
            return self._empty_state()
        try:
            with open(self.state_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except Exception as exc:
            self._quarantine_corrupt_state(exc)
            raise AssertionError("unreachable")

        if not isinstance(raw, dict):
            self._quarantine_corrupt_state(ValueError("Top-level self_experiment_state.json must be an object"))
        if raw.get("active") is not None and not isinstance(raw.get("active"), dict):
            self._quarantine_corrupt_state(ValueError("'active' must be an object or null"))
        if "history" in raw and not isinstance(raw["history"], list):
            self._quarantine_corrupt_state(ValueError("'history' must be a list"))

        state = self._empty_state()
        state["schema_version"] = int(raw.get("schema_version") or EXPERIMENT_SCHEMA_VERSION)
        state["active"] = dict(raw["active"]) if isinstance(raw.get("active"), dict) else None
        state["history"] = [dict(h) for h in raw.get("history", []) if isinstance(h, dict)]
        return state

    def _save_unlocked(self, state: Dict[str, Any]) -> None:
        os.makedirs(self.agent_dir, exist_ok=True)
        atomic_json_write(self.state_path, state, lock=self._lock)

    def _read_morpho_config(self) -> Dict[str, Any]:
        sm = self.settings_manager
        return {
            "core.morphological_memory.decay_per_minute": float(
                sm.get("core.morphological_memory.decay_per_minute", 0.002)
            ),
            "core.morphological_memory.eta": float(
                sm.get("core.morphological_memory.eta", 1.0)
            ),
            "core.morphological_memory.prospective_min_potential": float(
                sm.get("core.morphological_memory.prospective_min_potential", 0.25)
            ),
            "core.morphological_memory.priming_sim_strong": float(
                sm.get("core.morphological_memory.priming_sim_strong", 0.45)
            ),
            "core.morphological_memory.baseline_potential_enabled": bool(
                sm.get("core.morphological_memory.baseline_potential_enabled", False)
            ),
            "core.morphological_memory.surprise_plasticity_enabled": bool(
                sm.get("core.morphological_memory.surprise_plasticity_enabled", False)
            ),
        }

    @staticmethod
    def _build_isolated_layer(temp_dir: str, cfg: Mapping[str, Any]) -> MorphologicalMemoryLayer:
        return MorphologicalMemoryLayer(
            temp_dir,
            decay_rate=float(cfg["core.morphological_memory.decay_per_minute"]),
            eta=float(cfg["core.morphological_memory.eta"]),
            baseline_potential_enabled=bool(cfg["core.morphological_memory.baseline_potential_enabled"]),
            surprise_plasticity_enabled=bool(cfg["core.morphological_memory.surprise_plasticity_enabled"]),
        )

    def _simulate_single_variant(
        self,
        *,
        param_key: str,
        cfg: Mapping[str, Any],
        src_db_path: str,
        work_dir: str,
        traces: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        os.makedirs(work_dir, exist_ok=True)
        dst_db = os.path.join(work_dir, "morpho_graph.db")
        has_db = _copy_sqlite_readonly(src_db_path, dst_db)

        metrics: Dict[str, Any] = {
            "node_count": 0,
            "edge_count": 0,
            "density": 0.0,
            "giant_component_ratio": 0.0,
            "orphan_ratio": 0.0,
            "avg_clustering": 0.0,
            "attractor_count": 0,
            "attractor_ids": [],
            "mean_potential": 0.0,
            "superseded_damped_count": 0,
            "pruned_edges": 0,
            "weakened_edges": 0,
        }

        if has_db:
            layer = self._build_isolated_layer(work_dir, cfg)
            probe_targets, coact_pairs = _select_canonical_probes(layer)

            if param_key == "core.morphological_memory.decay_per_minute":
                decay_sum = layer.apply_decay(elapsed_minutes=1440.0)
                metrics["pruned_edges"] = int(decay_sum.pruned_edges)
                metrics["weakened_edges"] = int(decay_sum.weakened_edges)
            elif param_key == "core.morphological_memory.eta":
                for u, v in coact_pairs:
                    layer.record_coactivation([u, v], eta=float(layer.eta))
                layer.apply_decay(elapsed_minutes=60.0)
            elif param_key == "core.morphological_memory.surprise_plasticity_enabled":
                surprise_mult = (
                    min(float(layer.max_surprise_factor), 2.0)
                    if bool(layer.surprise_plasticity_enabled)
                    else 1.0
                )
                eff_eta = float(layer.eta) * surprise_mult
                for u, v in coact_pairs:
                    layer.record_coactivation([u, v], eta=eff_eta)
                layer.apply_decay(elapsed_minutes=60.0)

            topo = compute_morpho_graph_metrics(layer) or {}
            metrics["node_count"] = int(topo.get("node_count", 0) or 0)
            metrics["edge_count"] = int(topo.get("edge_count", 0) or 0)
            metrics["density"] = float(topo.get("density", 0.0) or 0.0)
            metrics["giant_component_ratio"] = float(topo.get("giant_component_ratio", 0.0) or 0.0)
            metrics["orphan_ratio"] = float(topo.get("orphan_ratio", 0.0) or 0.0)
            metrics["avg_clustering"] = float(topo.get("avg_clustering", 0.0) or 0.0)

            if probe_targets:
                min_pot = float(cfg["core.morphological_memory.prospective_min_potential"])
                rel = layer.relax_setpoint(
                    target_drawer_ids=probe_targets,
                    min_potential=min_pot,
                    include_tensions=True,
                )
                attractors = rel.get("attractors", []) if isinstance(rel, dict) else []
                superseded = rel.get("superseded_damped", []) if isinstance(rel, dict) else []
                metrics["attractor_count"] = len(attractors)
                metrics["attractor_ids"] = [str(a[0]) for a in attractors]
                if attractors:
                    metrics["mean_potential"] = round(
                        sum(float(a[1]) for a in attractors) / float(len(attractors)),
                        6,
                    )
                metrics["superseded_damped_count"] = len(superseded)

        # Replay priming traces for threshold parameters
        if param_key == "core.morphological_memory.priming_sim_strong":
            p_res = _replay_priming_traces(
                traces,
                field_name="similarity",
                threshold=float(cfg["core.morphological_memory.priming_sim_strong"]),
            )
            metrics["priming_replay"] = p_res
        elif param_key == "core.morphological_memory.prospective_min_potential":
            p_res = _replay_priming_traces(
                traces,
                field_name="potential",
                threshold=float(cfg["core.morphological_memory.prospective_min_potential"]),
            )
            metrics["priming_replay"] = p_res

        metrics["graph_health_score"] = _compute_graph_health_score(metrics)
        return metrics

    # ------------------------------------------------------------------
    # Deterministic Offline Replay Gate (0 LLM calls, Zero Live Mutation)
    # ------------------------------------------------------------------
    def run_offline_replay(
        self,
        param_key: str,
        candidate_value: Any,
        *,
        baseline_override: Any = None,
        morpho_db_path: Optional[str] = None,
        caller_agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Runs a 100% deterministic, 0-LLM-call offline replay on an isolated temp copy."""
        self._check_caller_isolation(caller_agent_id)
        validated_cand = validate_experiment_param(param_key, candidate_value)

        base_cfg = self._read_morpho_config()
        if baseline_override is not None:
            base_cfg[param_key] = validate_experiment_param(param_key, baseline_override)
        baseline_value = base_cfg[param_key]

        cand_cfg = dict(base_cfg)
        cand_cfg[param_key] = validated_cand

        src_db = os.path.abspath(morpho_db_path or os.path.join(self.palace_path, "morpho_graph.db"))
        traces = self.telemetry_store.get_priming_traces(days=30, limit=250)
        cal_summary = self.telemetry_store.get_calibration_summary(days=30)

        with tempfile.TemporaryDirectory(prefix=f"oa_replay_{self.agent_id}_") as tmp_root:
            base_metrics = self._simulate_single_variant(
                param_key=param_key,
                cfg=base_cfg,
                src_db_path=src_db,
                work_dir=os.path.join(tmp_root, "baseline"),
                traces=traces,
            )
            cand_metrics = self._simulate_single_variant(
                param_key=param_key,
                cfg=cand_cfg,
                src_db_path=src_db,
                work_dir=os.path.join(tmp_root, "candidate"),
                traces=traces,
            )

        # Compute attractor Jaccard overlap
        base_set = set(base_metrics.get("attractor_ids") or [])
        cand_set = set(cand_metrics.get("attractor_ids") or [])
        if base_set or cand_set:
            overlap = round(len(base_set & cand_set) / float(len(base_set | cand_set)), 6)
        else:
            overlap = 1.0
        base_metrics["attractor_overlap"] = 1.0
        cand_metrics["attractor_overlap"] = overlap

        # Attach current Step 10 Mirror Brier calibration context (anti-Goodhart multi-metric record)
        brier_val = float(cal_summary.get("mean_brier", 0.0) or 0.0)
        brier_cnt = int(cal_summary.get("count", 0) or 0)
        base_metrics["calibration_brier"] = brier_val
        base_metrics["calibration_count"] = brier_cnt
        cand_metrics["calibration_brier"] = brier_val
        cand_metrics["calibration_count"] = brier_cnt

        deltas: Dict[str, Any] = {
            "density_delta": round(cand_metrics["density"] - base_metrics["density"], 6),
            "giant_component_delta": round(
                cand_metrics["giant_component_ratio"] - base_metrics["giant_component_ratio"], 6
            ),
            "orphan_ratio_delta": round(
                cand_metrics["orphan_ratio"] - base_metrics["orphan_ratio"], 6
            ),
            "attractor_count_delta": int(cand_metrics["attractor_count"] - base_metrics["attractor_count"]),
            "attractor_overlap": overlap,
            "mean_potential_delta": round(
                cand_metrics["mean_potential"] - base_metrics["mean_potential"], 6
            ),
            "graph_health_delta": round(
                cand_metrics["graph_health_score"] - base_metrics["graph_health_score"], 6
            ),
        }

        if "priming_replay" in base_metrics and "priming_replay" in cand_metrics:
            bp = base_metrics["priming_replay"]
            cp = cand_metrics["priming_replay"]
            deltas["priming_precision_delta"] = round(cp["precision"] - bp["precision"], 6)
            deltas["priming_fp_rate_delta"] = round(cp["fp_rate"] - bp["fp_rate"], 6)
            deltas["priming_hit_delta"] = int(cp["hit_count"] - bp["hit_count"])

        # Anti-Goodhart Multi-Metric Gate (honest null/negative reporting)
        reasons: List[str] = []
        passed = True

        if validated_cand == baseline_value:
            passed = False
            reasons.append("Candidate value equals current baseline (zero parameter change).")

        if passed and cand_metrics["node_count"] >= 3:
            if cand_metrics["giant_component_ratio"] > GIANT_COMPONENT_CEILING:
                passed = False
                reasons.append(
                    f"Graph hairball ceiling breached: giant_component_ratio={cand_metrics['giant_component_ratio']:.3f} > {GIANT_COMPONENT_CEILING}."
                )
            if cand_metrics["orphan_ratio"] > ORPHAN_RATIO_CEILING:
                passed = False
                reasons.append(
                    f"Graph fragmentation ceiling breached: orphan_ratio={cand_metrics['orphan_ratio']:.3f} > {ORPHAN_RATIO_CEILING}."
                )

        if passed:
            if param_key == "core.morphological_memory.priming_sim_strong":
                bp = base_metrics.get("priming_replay") or {}
                cp = cand_metrics.get("priming_replay") or {}
                if int(cp.get("scored_traces", 0)) < 3:
                    passed = False
                    reasons.append(
                        f"Insufficient scored priming trace evidence for offline replay "
                        f"({int(cp.get('scored_traces', 0))}/3 required)."
                    )
                elif int(cp.get("fired_count", 0)) <= 0:
                    passed = False
                    reasons.append("Candidate priming_sim_strong threshold eliminates all historical priming hits (0 fired).")
                else:
                    prec_gain = cp["precision"] > bp["precision"] + 1e-6
                    fp_reduction = (cp["fp_rate"] < bp["fp_rate"] - 1e-6) and (cp["hit_count"] >= bp["hit_count"])
                    if cp["fp_rate"] > bp["fp_rate"] + 0.05:
                        passed = False
                        reasons.append(
                            f"Candidate priming false-positive rate regressed ({bp['fp_rate']:.3f} -> {cp['fp_rate']:.3f})."
                        )
                    elif not (prec_gain or fp_reduction):
                        passed = False
                        reasons.append(
                            f"No priming precision or false-positive improvement over baseline "
                            f"(precision {bp['precision']:.3f} -> {cp['precision']:.3f}, fp_rate {bp['fp_rate']:.3f} -> {cp['fp_rate']:.3f})."
                        )
                    else:
                        reasons.append(
                            f"Offline priming replay improved utility without regression "
                            f"(precision {bp['precision']:.3f} -> {cp['precision']:.3f}, fp_rate {bp['fp_rate']:.3f} -> {cp['fp_rate']:.3f})."
                        )

            elif param_key == "core.morphological_memory.prospective_min_potential":
                bp = base_metrics.get("priming_replay") or {}
                cp = cand_metrics.get("priming_replay") or {}
                has_traces = int(cp.get("scored_traces", 0)) >= 3
                has_graph = cand_metrics["node_count"] >= 3 and cand_metrics["edge_count"] >= 1
                if not has_traces and not has_graph:
                    passed = False
                    reasons.append(
                        "Insufficient graph topology (>=3 nodes, >=1 edge) and priming trace evidence (>=3 traces)."
                    )
                elif has_traces:
                    prec_gain = cp["precision"] > bp["precision"] + 1e-6
                    fp_reduction = (cp["fp_rate"] < bp["fp_rate"] - 1e-6) and (cp["hit_count"] >= bp["hit_count"])
                    if int(cp.get("fired_count", 0)) <= 0:
                        passed = False
                        reasons.append("Candidate prospective_min_potential eliminates all priming hits (0 fired).")
                    elif has_graph and cand_metrics["attractor_count"] <= 0:
                        passed = False
                        reasons.append("Candidate prospective_min_potential collapses graph attractors to 0.")
                    elif not (prec_gain or fp_reduction):
                        passed = False
                        reasons.append(
                            f"No priming utility improvement over baseline "
                            f"(precision {bp['precision']:.3f} -> {cp['precision']:.3f})."
                        )
                    else:
                        reasons.append(
                            f"Offline trace + graph replay improved prospective precision "
                            f"({bp['precision']:.3f} -> {cp['precision']:.3f}) with healthy attractors."
                        )
                else:
                    if cand_metrics["attractor_count"] <= 0:
                        passed = False
                        reasons.append("Candidate prospective_min_potential collapses prospective attractors to 0.")
                    elif (
                        cand_metrics["mean_potential"] > base_metrics["mean_potential"] + 1e-6
                        or (base_metrics["attractor_count"] == 0 and cand_metrics["attractor_count"] > 0)
                    ):
                        reasons.append(
                            f"Offline attractor replay improved mean potential "
                            f"({base_metrics['mean_potential']:.4f} -> {cand_metrics['mean_potential']:.4f}) "
                            f"with {cand_metrics['attractor_count']} active attractor(s)."
                        )
                    else:
                        passed = False
                        reasons.append(
                            "No measurable prospective attractor improvement over baseline (null/negative delta)."
                        )

            elif param_key == "core.morphological_memory.baseline_potential_enabled":
                if cand_metrics["node_count"] < 3 or cand_metrics["edge_count"] < 1:
                    passed = False
                    reasons.append("Insufficient morpho_graph.db topology evidence (need >=3 nodes and >=1 edge).")
                elif cand_metrics["attractor_count"] <= 0:
                    passed = False
                    reasons.append("Candidate baseline_potential_enabled produced 0 attractors.")
                elif (
                    cand_metrics["mean_potential"] > base_metrics["mean_potential"] + 1e-6
                    or cand_metrics["attractor_count"] > base_metrics["attractor_count"]
                ):
                    reasons.append(
                        f"Offline relaxation replay improved Sanctuary/salience attractor signal "
                        f"(mean_potential {base_metrics['mean_potential']:.4f} -> {cand_metrics['mean_potential']:.4f}, "
                        f"superseded_damped={cand_metrics['superseded_damped_count']})."
                    )
                else:
                    passed = False
                    reasons.append(
                        "No measurable attractor improvement from toggling baseline_potential_enabled (null/negative delta)."
                    )

            else:
                # decay_per_minute, eta, surprise_plasticity_enabled
                if cand_metrics["node_count"] < 3 or cand_metrics["edge_count"] < 1:
                    passed = False
                    reasons.append("Insufficient morpho_graph.db topology evidence (need >=3 nodes and >=1 edge).")
                else:
                    regressed_giant = (
                        cand_metrics["giant_component_ratio"] > base_metrics["giant_component_ratio"] + 0.10
                    )
                    regressed_orphan = (
                        cand_metrics["orphan_ratio"] > base_metrics["orphan_ratio"] + 0.10
                    )
                    fixed_hairball = (
                        base_metrics["giant_component_ratio"] > GIANT_COMPONENT_CEILING
                        and cand_metrics["giant_component_ratio"] <= GIANT_COMPONENT_CEILING
                    )
                    fixed_orphan = (
                        base_metrics["orphan_ratio"] > ORPHAN_RATIO_CEILING
                        and cand_metrics["orphan_ratio"] <= ORPHAN_RATIO_CEILING
                    )
                    health_gain = cand_metrics["graph_health_score"] > base_metrics["graph_health_score"] + 1e-6
                    pot_gain = (
                        cand_metrics["mean_potential"] > base_metrics["mean_potential"] + 1e-4
                        and cand_metrics["giant_component_ratio"] <= base_metrics["giant_component_ratio"] + 1e-6
                        and cand_metrics["orphan_ratio"] <= base_metrics["orphan_ratio"] + 1e-6
                    )
                    if regressed_giant and not fixed_orphan:
                        passed = False
                        reasons.append(
                            f"Candidate increased giant_component_ratio excessively "
                            f"({base_metrics['giant_component_ratio']:.3f} -> {cand_metrics['giant_component_ratio']:.3f})."
                        )
                    elif regressed_orphan and not fixed_hairball:
                        passed = False
                        reasons.append(
                            f"Candidate increased orphan_ratio excessively "
                            f"({base_metrics['orphan_ratio']:.3f} -> {cand_metrics['orphan_ratio']:.3f})."
                        )
                    elif fixed_hairball or fixed_orphan or health_gain or pot_gain:
                        reasons.append(
                            f"Offline topology replay improved graph health/signal "
                            f"(health {base_metrics['graph_health_score']:.4f} -> {cand_metrics['graph_health_score']:.4f}, "
                            f"mean_potential {base_metrics['mean_potential']:.4f} -> {cand_metrics['mean_potential']:.4f})."
                        )
                    else:
                        passed = False
                        reasons.append(
                            f"No measurable graph health or attractor improvement over baseline "
                            f"(health {base_metrics['graph_health_score']:.4f} -> {cand_metrics['graph_health_score']:.4f}, "
                            f"mean_potential {base_metrics['mean_potential']:.4f} -> {cand_metrics['mean_potential']:.4f})."
                        )

        digest_payload = {
            "agent_id": self.agent_id,
            "param_key": param_key,
            "baseline_value": baseline_value,
            "candidate_value": validated_cand,
            "baseline_metrics": base_metrics,
            "candidate_metrics": cand_metrics,
            "passed": passed,
        }
        replay_hash = hashlib.sha256(
            json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        return {
            "param_key": param_key,
            "baseline_value": baseline_value,
            "candidate_value": validated_cand,
            "passed": passed,
            "baseline_metrics": base_metrics,
            "candidate_metrics": cand_metrics,
            "deltas": deltas,
            "reasons": reasons,
            "replay_hash": replay_hash,
            "llm_calls": 0,
        }

    # ------------------------------------------------------------------
    # Single-Variable Bounded Experiment Lifecycle
    # ------------------------------------------------------------------
    def get_status(self, *, caller_agent_id: Optional[str] = None) -> Dict[str, Any]:
        self._check_caller_isolation(caller_agent_id)
        os.makedirs(self.agent_dir, exist_ok=True)
        with state_barrier(self.agent_dir), self._lock:
            state = self._load_unlocked()
        active = copy.deepcopy(state.get("active"))
        if isinstance(active, dict):
            # Omit bulky settings_checkpoint from human/agent status view
            active.pop("settings_checkpoint", None)
        history_brief = []
        for item in state.get("history", [])[-10:]:
            h = dict(item)
            h.pop("settings_checkpoint", None)
            history_brief.append(h)
        return {
            "agent_id": self.agent_id,
            "active": active,
            "recent_history": history_brief,
            "allowed_params": sorted(ALLOWED_EXPERIMENT_PARAMS.keys()),
        }

    def _restore_settings_checkpoint_unlocked(self, checkpoint: Mapping[str, Any]) -> None:
        """Atomically restores the exact pre-experiment `settings.json` checkpoint."""
        sm = self.settings_manager
        with sm._lock:
            restored = copy.deepcopy(dict(checkpoint))
            atomic_json_write(sm.settings_file, restored, lock=sm._lock)
            sm.settings = restored
            if os.path.exists(sm.settings_file):
                sm._last_mtime = os.path.getmtime(sm.settings_file)

    def propose_experiment(
        self,
        *,
        param_key: str,
        candidate_value: Any,
        hypothesis: str,
        horizon_sleep_cycles: int = DEFAULT_HORIZON_CYCLES,
        morpho_db_path: Optional[str] = None,
        caller_agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validates, runs mandatory pre-activation offline replay, checkpoints, and activates."""
        self._check_caller_isolation(caller_agent_id)
        validated_cand = validate_experiment_param(param_key, candidate_value)
        clean_hyp = " ".join(str(hypothesis or "").split()).strip()
        if not clean_hyp:
            raise ValueError("SelfExperiment requires a non-empty falsifiable 'hypothesis'.")
        if len(clean_hyp) > MAX_HYPOTHESIS_CHARS:
            raise ValueError(
                f"SelfExperiment 'hypothesis' exceeds {MAX_HYPOTHESIS_CHARS} chars ({len(clean_hyp)} chars)."
            )

        if isinstance(horizon_sleep_cycles, bool):
            raise ValueError("horizon_sleep_cycles must be an integer.")
        horizon = max(MIN_HORIZON_CYCLES, min(MAX_HORIZON_CYCLES, int(horizon_sleep_cycles)))

        os.makedirs(self.agent_dir, exist_ok=True)
        with state_barrier(self.agent_dir), self._lock:
            state = self._load_unlocked()
            if state.get("active") is not None:
                active_id = state["active"].get("experiment_id", "active")
                active_param = state["active"].get("param_key", "unknown")
                raise RuntimeError(
                    f"Single-active-experiment invariant violated: experiment '{active_id}' "
                    f"on '{active_param}' is already active. Conclude or abort it first."
                )

            replay = self.run_offline_replay(
                param_key,
                validated_cand,
                morpho_db_path=morpho_db_path,
                caller_agent_id=caller_agent_id,
            )

            now_ts = time.time()
            now_iso = _utc_now_iso()
            exp_id = f"exp_{int(now_ts)}_{uuid.uuid4().hex[:6]}"

            if not replay["passed"]:
                self.telemetry_store.record_experiment_run(
                    experiment_id=exp_id,
                    param_key=param_key,
                    baseline_value=replay["baseline_value"],
                    candidate_value=validated_cand,
                    status="rejected",
                    replay_passed=False,
                    tripwire_reason="pre_replay_failed",
                    horizon_cycles=horizon,
                    cycles_elapsed=0,
                    ts=now_ts,
                )
                return {
                    "activated": False,
                    "experiment_id": exp_id,
                    "status": "rejected",
                    "param_key": param_key,
                    "baseline_value": replay["baseline_value"],
                    "candidate_value": validated_cand,
                    "reasons": replay["reasons"],
                    "replay": replay,
                }

            # Snapshot exact pre-experiment settings.json BEFORE applying the single variable
            self.settings_manager.refresh()
            checkpoint = copy.deepcopy(self.settings_manager.settings)
            cal = self.telemetry_store.get_calibration_summary(days=30)
            baseline_brier = float(cal["mean_brier"]) if int(cal.get("count", 0) or 0) > 0 else None
            base_token_limit = int(self.settings_manager.get("core.somatic.token-usage-limit", 400000) or 400000)
            is_low_token = bool(self.settings_manager.get("core.low-token-mode", False))

            # Apply ONLY the single allowlisted key
            self.settings_manager.set(param_key, validated_cand)
            self.settings_manager.save()

            active_rec = {
                "experiment_id": exp_id,
                "param_key": param_key,
                "baseline_value": replay["baseline_value"],
                "candidate_value": validated_cand,
                "hypothesis": clean_hyp,
                "horizon_sleep_cycles": horizon,
                "cycles_elapsed": 0,
                "paused_low_token": is_low_token,
                "baseline_token_limit": base_token_limit,
                "baseline_brier": baseline_brier,
                "created_at": now_iso,
                "created_at_ts": now_ts,
                "updated_at": now_iso,
                "status": "active",
                "pre_replay": {
                    "passed": True,
                    "replay_hash": replay["replay_hash"],
                    "deltas": replay["deltas"],
                    "reasons": replay["reasons"],
                },
                "settings_checkpoint": checkpoint,
            }
            state["active"] = active_rec
            self._save_unlocked(state)

            self.telemetry_store.record_experiment_run(
                experiment_id=exp_id,
                param_key=param_key,
                baseline_value=replay["baseline_value"],
                candidate_value=validated_cand,
                status="active",
                replay_passed=True,
                tripwire_reason="",
                horizon_cycles=horizon,
                cycles_elapsed=0,
                ts=now_ts,
            )

            public_rec = dict(active_rec)
            public_rec.pop("settings_checkpoint", None)
            return {
                "activated": True,
                "experiment": public_rec,
                "replay": replay,
            }

    def _compute_live_graph_metrics(self, morpho_layer: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        if morpho_layer is not None:
            return compute_morpho_graph_metrics(morpho_layer)
        db_path = os.path.join(self.palace_path, "morpho_graph.db")
        if not os.path.isfile(db_path):
            return None
        try:
            temp_layer = MorphologicalMemoryLayer(db_path)
            return compute_morpho_graph_metrics(temp_layer)
        except Exception:
            return None

    def evaluate_live_tripwires(
        self,
        *,
        morpho_layer: Optional[Any] = None,
        telemetry_store: Optional[TelemetryStore] = None,
        advance_cycle: bool = False,
        caller_agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluates live safety tripwires (fail-closed auto-abort/rollback ONLY; NEVER auto-promotes)."""
        self._check_caller_isolation(caller_agent_id)
        ts = telemetry_store or self.telemetry_store

        os.makedirs(self.agent_dir, exist_ok=True)
        with state_barrier(self.agent_dir), self._lock:
            state = self._load_unlocked()
            active = state.get("active")
            if not isinstance(active, dict):
                return {"active": False, "tripwire_fired": False}

            self.settings_manager.refresh()
            is_low_token = bool(self.settings_manager.get("core.low-token-mode", False))
            if is_low_token:
                active["paused_low_token"] = True
            else:
                active["paused_low_token"] = False
                if advance_cycle:
                    active["cycles_elapsed"] = int(active.get("cycles_elapsed", 0) or 0) + 1

            tripwire_reason = ""

            # Tripwire 1: Live morpho_graph.db hairball / orphan fragmentation
            g_metrics = self._compute_live_graph_metrics(morpho_layer)
            if isinstance(g_metrics, dict) and int(g_metrics.get("node_count", 0) or 0) >= 3:
                giant = float(g_metrics.get("giant_component_ratio", 0.0) or 0.0)
                orphan = float(g_metrics.get("orphan_ratio", 0.0) or 0.0)
                if giant > GIANT_COMPONENT_CEILING:
                    tripwire_reason = f"graph_hairball:giant_component_ratio={giant:.3f}>{GIANT_COMPONENT_CEILING}"
                elif orphan > ORPHAN_RATIO_CEILING:
                    tripwire_reason = f"graph_fragmentation:orphan_ratio={orphan:.3f}>{ORPHAN_RATIO_CEILING}"

            # Tripwire 2: Live calibration Brier degradation (> 0.15)
            if not tripwire_reason:
                base_brier = active.get("baseline_brier")
                cal = ts.get_calibration_summary(days=30)
                if base_brier is not None and int(cal.get("count", 0) or 0) >= 3:
                    brier_delta = float(cal.get("mean_brier", 0.0) or 0.0) - float(base_brier)
                    if brier_delta > BRIER_DEGRADATION_TRIPWIRE:
                        tripwire_reason = f"calibration_degradation:brier_delta={brier_delta:.3f}>{BRIER_DEGRADATION_TRIPWIRE}"

            # Tripwire 3: Live priming zero-hit / false-positive collapse
            if not tripwire_reason:
                since_ts = float(active.get("created_at_ts", 0.0) or 0.0)
                traces = ts.get_priming_traces(since_ts=since_ts, limit=500)
                fired_rows = [t for t in traces if bool(t.get("fired", False))]
                n_fired = len(fired_rows)
                if n_fired >= PRIMING_TRIPWIRE_MIN_FIRED:
                    n_used = sum(1 for t in fired_rows if bool(t.get("used", False)))
                    n_fp = sum(1 for t in fired_rows if bool(t.get("false_positive", False)))
                    if n_used == 0:
                        tripwire_reason = f"priming_zero_hit_collapse:0/{n_fired}_used"
                    elif (n_fp / float(n_fired)) >= PRIMING_FP_RATE_TRIPWIRE:
                        tripwire_reason = f"priming_fp_surge:fp_rate={n_fp / float(n_fired):.3f}>={PRIMING_FP_RATE_TRIPWIRE}"

            now_iso = _utc_now_iso()
            now_ts = time.time()
            active["updated_at"] = now_iso

            if tripwire_reason:
                checkpoint = active.get("settings_checkpoint")
                if isinstance(checkpoint, dict) and checkpoint:
                    self._restore_settings_checkpoint_unlocked(checkpoint)
                else:
                    # Fallback single-key restore if checkpoint absent
                    self.settings_manager.set(active["param_key"], active["baseline_value"])
                    self.settings_manager.save()

                archived = dict(active)
                archived["status"] = "auto_reverted"
                archived["tripwire_reason"] = tripwire_reason
                archived["concluded_at"] = now_iso
                archived.pop("settings_checkpoint", None)

                state["active"] = None
                state["history"] = (list(state.get("history", [])) + [archived])[-MAX_HISTORY_ENTRIES:]
                self._save_unlocked(state)

                ts.record_experiment_run(
                    experiment_id=str(active["experiment_id"]),
                    param_key=str(active["param_key"]),
                    baseline_value=active["baseline_value"],
                    candidate_value=active["candidate_value"],
                    status="auto_reverted",
                    replay_passed=True,
                    tripwire_reason=tripwire_reason,
                    horizon_cycles=int(active.get("horizon_sleep_cycles", DEFAULT_HORIZON_CYCLES)),
                    cycles_elapsed=int(active.get("cycles_elapsed", 0)),
                    ts=float(active.get("created_at_ts", now_ts)),
                    updated_ts=now_ts,
                )

                notif_msg = (
                    f"[SYSTEM_NOTIFICATION] SelfExperiment '{active['experiment_id']}' on "
                    f"'{active['param_key']}' auto-reverted to baseline ({active['baseline_value']}) "
                    f"due to safety tripwire: {tripwire_reason}."
                )
                try:
                    enqueue_pending_system_notification(
                        self.agent_id,
                        notif_msg,
                        notification_type="self_experiment_auto_revert",
                        metadata={
                            "experiment_id": active["experiment_id"],
                            "param_key": active["param_key"],
                            "tripwire_reason": tripwire_reason,
                        },
                    )
                except Exception as notif_err:
                    logger.debug(f"SelfExperiment notification warning: {notif_err}")

                return {
                    "active": False,
                    "tripwire_fired": True,
                    "status": "auto_reverted",
                    "experiment_id": active["experiment_id"],
                    "param_key": active["param_key"],
                    "restored_value": active["baseline_value"],
                    "tripwire_reason": tripwire_reason,
                }

            # Zero tripwires -> persist updated counter / low-token pause; NEVER auto-promote
            state["active"] = active
            self._save_unlocked(state)
            ts.record_experiment_run(
                experiment_id=str(active["experiment_id"]),
                param_key=str(active["param_key"]),
                baseline_value=active["baseline_value"],
                candidate_value=active["candidate_value"],
                status="active",
                replay_passed=True,
                tripwire_reason="",
                horizon_cycles=int(active.get("horizon_sleep_cycles", DEFAULT_HORIZON_CYCLES)),
                cycles_elapsed=int(active.get("cycles_elapsed", 0)),
                ts=float(active.get("created_at_ts", now_ts)),
                updated_ts=now_ts,
            )
            return {
                "active": True,
                "tripwire_fired": False,
                "status": "active",
                "experiment_id": active["experiment_id"],
                "param_key": active["param_key"],
                "cycles_elapsed": int(active.get("cycles_elapsed", 0)),
                "horizon_sleep_cycles": int(active.get("horizon_sleep_cycles", DEFAULT_HORIZON_CYCLES)),
                "paused_low_token": bool(active.get("paused_low_token", False)),
                "horizon_reached": int(active.get("cycles_elapsed", 0))
                >= int(active.get("horizon_sleep_cycles", DEFAULT_HORIZON_CYCLES)),
            }

    def conclude_experiment(
        self,
        *,
        lesson: str = "",
        morpho_layer: Optional[Any] = None,
        morpho_db_path: Optional[str] = None,
        caller_agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Concludes active experiment; promotion REQUIRES a passing post-trial offline replay."""
        self._check_caller_isolation(caller_agent_id)
        clean_lesson = " ".join(str(lesson or "").split()).strip()[:280]

        os.makedirs(self.agent_dir, exist_ok=True)
        with state_barrier(self.agent_dir), self._lock:
            state = self._load_unlocked()
            active = state.get("active")
            if not isinstance(active, dict):
                raise RuntimeError("No active SelfExperiment to conclude.")

            # First verify zero live safety tripwires have fired
            live_check = self.evaluate_live_tripwires(
                morpho_layer=morpho_layer,
                advance_cycle=False,
                caller_agent_id=caller_agent_id,
            )
            if live_check.get("tripwire_fired"):
                return {
                    "promoted": False,
                    "status": "auto_reverted",
                    "experiment_id": live_check.get("experiment_id"),
                    "tripwire_reason": live_check.get("tripwire_reason"),
                }

            # Re-load after live check (guaranteed active)
            state = self._load_unlocked()
            active = dict(state["active"])

            post_replay = self.run_offline_replay(
                active["param_key"],
                active["candidate_value"],
                baseline_override=active["baseline_value"],
                morpho_db_path=morpho_db_path,
                caller_agent_id=caller_agent_id,
            )

            now_iso = _utc_now_iso()
            now_ts = time.time()

            if not post_replay["passed"]:
                checkpoint = active.get("settings_checkpoint")
                if isinstance(checkpoint, dict) and checkpoint:
                    self._restore_settings_checkpoint_unlocked(checkpoint)
                else:
                    self.settings_manager.set(active["param_key"], active["baseline_value"])
                    self.settings_manager.save()
                final_status = "reverted"
                promoted = False
            else:
                final_status = "promoted"
                promoted = True

            archived = dict(active)
            archived["status"] = final_status
            archived["lesson"] = clean_lesson
            archived["concluded_at"] = now_iso
            archived["updated_at"] = now_iso
            archived["post_replay"] = {
                "passed": bool(post_replay["passed"]),
                "replay_hash": post_replay["replay_hash"],
                "deltas": post_replay["deltas"],
                "reasons": post_replay["reasons"],
            }
            archived.pop("settings_checkpoint", None)

            state["active"] = None
            state["history"] = (list(state.get("history", [])) + [archived])[-MAX_HISTORY_ENTRIES:]
            self._save_unlocked(state)

            self.telemetry_store.record_experiment_run(
                experiment_id=str(active["experiment_id"]),
                param_key=str(active["param_key"]),
                baseline_value=active["baseline_value"],
                candidate_value=active["candidate_value"],
                status=final_status,
                replay_passed=bool(post_replay["passed"]),
                tripwire_reason="" if promoted else "post_replay_failed",
                horizon_cycles=int(active.get("horizon_sleep_cycles", DEFAULT_HORIZON_CYCLES)),
                cycles_elapsed=int(active.get("cycles_elapsed", 0)),
                ts=float(active.get("created_at_ts", now_ts)),
                updated_ts=now_ts,
            )

            return {
                "promoted": promoted,
                "status": final_status,
                "experiment": archived,
                "replay": post_replay,
            }

    def abort_experiment(
        self,
        *,
        reason: str = "",
        caller_agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Immediately aborts active experiment and restores exact pre-experiment settings checkpoint."""
        self._check_caller_isolation(caller_agent_id)
        clean_reason = " ".join(str(reason or "").split()).strip()[:200]

        os.makedirs(self.agent_dir, exist_ok=True)
        with state_barrier(self.agent_dir), self._lock:
            state = self._load_unlocked()
            active = state.get("active")
            if not isinstance(active, dict):
                raise RuntimeError("No active SelfExperiment to abort.")

            checkpoint = active.get("settings_checkpoint")
            if isinstance(checkpoint, dict) and checkpoint:
                self._restore_settings_checkpoint_unlocked(checkpoint)
            else:
                self.settings_manager.set(active["param_key"], active["baseline_value"])
                self.settings_manager.save()

            now_iso = _utc_now_iso()
            now_ts = time.time()
            archived = dict(active)
            archived["status"] = "aborted"
            archived["abort_reason"] = clean_reason
            archived["concluded_at"] = now_iso
            archived["updated_at"] = now_iso
            archived.pop("settings_checkpoint", None)

            state["active"] = None
            state["history"] = (list(state.get("history", [])) + [archived])[-MAX_HISTORY_ENTRIES:]
            self._save_unlocked(state)

            self.telemetry_store.record_experiment_run(
                experiment_id=str(active["experiment_id"]),
                param_key=str(active["param_key"]),
                baseline_value=active["baseline_value"],
                candidate_value=active["candidate_value"],
                status="aborted",
                replay_passed=True,
                tripwire_reason=clean_reason or "manual_abort",
                horizon_cycles=int(active.get("horizon_sleep_cycles", DEFAULT_HORIZON_CYCLES)),
                cycles_elapsed=int(active.get("cycles_elapsed", 0)),
                ts=float(active.get("created_at_ts", now_ts)),
                updated_ts=now_ts,
            )

            return {
                "aborted": True,
                "status": "aborted",
                "experiment": archived,
                "restored_value": active["baseline_value"],
            }
