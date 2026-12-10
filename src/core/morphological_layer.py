"""
core/morphological_layer.py — Morphological Memory Graph & Setpoint Engine
Part of Open Amity framework.
Based on MEMPALACE_MORPHOLOGICAL_UPGRADE_SPEC.md v1.1.0 and MemoryAudit2026-10-05.
"""

import os
import re
import json
import time
import uuid
import math
import sqlite3
import logging
import datetime
import threading
import contextlib
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set, Any, Callable, Sequence
import numpy as np

from core.palace_fts import extract_query_centered_snippet, tokenize_non_stopwords

logger = logging.getLogger(__name__)

_TRIVIAL_INPUT_RE = re.compile(
    r"^(hi|hey|hello|morning|good morning|good evening|good night|thanks|thank you|ok|okay|cool|great|yes|no|yep|nope|sure|got it|nice|awesome|cheers|bye)[!.?,\s]*$",
    re.IGNORECASE,
)

# Monotonically decreasing coupling weights from Sphere 1 (Self) to Sphere 10 (Universal)
SPHERE_COUPLING_WEIGHTS: Dict[int, float] = {
    1: 1.00,
    2: 0.85,
    3: 0.65,
    4: 0.45,
    5: 0.30,
    6: 0.20,
    7: 0.15,
    8: 0.10,
    9: 0.08,
    10: 0.05,
}

# Step 07 — Dialectical Morphological Memory (Schema v3) constants
VALID_EDGE_TYPES = frozenset({
    "associative",
    "semantic_bridge",
    "supports",
    "reframes",
    "contradicts",
    "supersedes",
})
EXCITATORY_EDGE_TYPES = frozenset({
    "associative",
    "semantic_bridge",
    "supports",
    "reframes",
})
INHIBITORY_EDGE_TYPES = frozenset({
    "contradicts",
    "supersedes",
})
DIALECTICAL_EDGE_TYPES = frozenset({
    "supports",
    "reframes",
    "contradicts",
    "supersedes",
})
VALID_CONTRADICTION_STATUSES = frozenset({"open", "reframed", "superseded"})
VALID_PROVENANCES = frozenset({"hebbian", "semantic", "agent_explicit", "sleep_synthesis"})

HOMEOSTATIC_MAX_ELEVATED_DRAWERS = 20
HOMEOSTATIC_ELEVATED_THRESHOLD = 0.05
HOMEOSTATIC_TOTAL_MASS_CAP = 2.5
BASELINE_PRIOR_MAX_ALPHA = 0.25
DEFAULT_BASELINE_PRIOR_ALPHA = 0.20
BASELINE_PRIOR_MAX_NODE_VALUE = 0.25
WAKE_CONTRADICTION_MIN_WEIGHT = 0.70
UNRETRIEVED_BASELINE_DECAY_DAYS = 30.0
UNRETRIEVED_BASELINE_HALF_LIFE_DAYS = 60.0


def resolve_wing_room_salience(wing: str, room: str) -> Tuple[float, float, float]:
    """Deterministic wing/room salience table: `(baseline_potential, salience, half_life_multiplier)`."""
    w = str(wing or "default").strip().lower()
    r = str(room or "general").strip().lower()
    if w == "sanctuary":
        if r in ("character_memories", "ethical_casebook"):
            return (0.12, 0.70, 3.0)
        if r == "synthesis":
            return (0.06, 0.50, 2.0)
        return (0.04, 0.35, 1.5)
    return (0.00, 0.00, 1.0)


def _derive_half_life_from_salience(salience: float) -> float:
    """Monotonic piecewise-linear mapping matching the canonical wing/room salience table."""
    s = max(0.0, min(1.0, float(salience)))
    anchors = ((0.0, 1.0), (0.35, 1.5), (0.50, 2.0), (0.70, 3.0), (1.0, 5.0))
    for (x0, y0), (x1, y1) in zip(anchors, anchors[1:]):
        if s <= x1:
            t = (s - x0) / (x1 - x0) if x1 > x0 else 0.0
            return round(y0 + t * (y1 - y0), 4)
    return 5.0


def _infer_sphere_from_weight(weight: float) -> int:
    """Maps a coupling weight in [0.05, 1.0] back to the closest concentric sphere (1..10)."""
    try:
        w = float(weight)
    except (TypeError, ValueError):
        return 1
    best_sphere = 1
    best_dist = float("inf")
    for lvl, ref_w in SPHERE_COUPLING_WEIGHTS.items():
        d = abs(w - ref_w)
        if d < best_dist:
            best_dist = d
            best_sphere = lvl
    return best_sphere


@dataclass
class DecayDeltaSummary:
    """Deterministic summary of associative edge decay and pruning from `apply_decay()`."""

    elapsed_minutes: float = 0.0
    weakened_edges: int = 0
    pruned_edges: int = 0
    total_weight_lost: float = 0.0
    top_faded_drawers: List[Tuple[str, str, str]] = field(default_factory=list)
    observed_at_wake: bool = False
    total_decayable_edges: int = 0
    pre_decay_weight: float = 0.0

    def is_non_trivial(self) -> bool:
        return bool(
            self.pruned_edges > 0
            or self.weakened_edges > 0
            or self.total_weight_lost > 0.0
        )

    def formatted_top_drawers(self) -> List[str]:
        out: List[str] = []
        for item in self.top_faded_drawers[:3]:
            if isinstance(item, (tuple, list)) and len(item) >= 3:
                out.append(f"{item[0]} ({item[1]}/{item[2]})")
            elif isinstance(item, str) and item.strip():
                out.append(item.strip())
        return out

    def to_dict(self) -> Dict[str, Any]:
        tuples_clean: List[List[str]] = []
        for item in self.top_faded_drawers[:3]:
            if isinstance(item, (tuple, list)) and len(item) >= 3:
                tuples_clean.append([str(item[0]), str(item[1]), str(item[2])])
        return {
            "elapsed_minutes": round(float(self.elapsed_minutes), 4),
            "weakened_edges": int(self.weakened_edges),
            "pruned_edges": int(self.pruned_edges),
            "total_weight_lost": round(float(self.total_weight_lost), 6),
            "top_faded_drawers": self.formatted_top_drawers(),
            "top_faded_drawer_tuples": tuples_clean,
            "observed_at_wake": bool(self.observed_at_wake),
            "total_decayable_edges": int(self.total_decayable_edges),
            "pre_decay_weight": round(float(self.pre_decay_weight), 6),
        }

    @classmethod
    def from_dict(cls, data: Any) -> Optional["DecayDeltaSummary"]:
        if not isinstance(data, dict):
            return None
        parsed_tuples: List[Tuple[str, str, str]] = []
        raw_tuples = data.get("top_faded_drawer_tuples")
        if isinstance(raw_tuples, list) and raw_tuples:
            for item in raw_tuples[:3]:
                if isinstance(item, (list, tuple)) and len(item) >= 3:
                    parsed_tuples.append((str(item[0]), str(item[1]), str(item[2])))
        else:
            raw_list = data.get("top_faded_drawers")
            if isinstance(raw_list, list):
                for item in raw_list[:3]:
                    if isinstance(item, (list, tuple)) and len(item) >= 3:
                        parsed_tuples.append((str(item[0]), str(item[1]), str(item[2])))
                    elif isinstance(item, str):
                        m = re.match(r"^(.+?)\s+\(([^/]+)/([^)]+)\)$", item.strip())
                        if m:
                            parsed_tuples.append((m.group(1), m.group(2), m.group(3)))
                        elif item.strip():
                            parsed_tuples.append((item.strip(), "default", "general"))
        try:
            return cls(
                elapsed_minutes=float(data.get("elapsed_minutes", 0.0) or 0.0),
                weakened_edges=int(data.get("weakened_edges", 0) or 0),
                pruned_edges=int(data.get("pruned_edges", 0) or 0),
                total_weight_lost=float(data.get("total_weight_lost", 0.0) or 0.0),
                top_faded_drawers=parsed_tuples,
                observed_at_wake=bool(data.get("observed_at_wake", False)),
                total_decayable_edges=int(data.get("total_decayable_edges", 0) or 0),
                pre_decay_weight=float(data.get("pre_decay_weight", 0.0) or 0.0),
            )
        except (TypeError, ValueError):
            return None


def _resolve_sphere_weight(val: Any) -> float:
    """Resolves either an integer sphere level (1..10) or a direct float weight in [0.05, 1.0]."""
    if isinstance(val, int) and not isinstance(val, bool) and val in SPHERE_COUPLING_WEIGHTS and val >= 2:
        return SPHERE_COUPLING_WEIGHTS[val]
    try:
        fval = float(val)
        if not math.isfinite(fval):
            return 1.0
        return max(0.05, min(1.0, fval))
    except (ValueError, TypeError):
        return 1.0


def compute_cross_session_semantic_bridges(
    drawer_ids: Sequence[str],
    embeddings: np.ndarray,
    group_keys: Sequence[str],
    sem_threshold: float = 0.60,
    top_k: int = 2,
    weight_scale: float = 0.80,
) -> List[Tuple[str, str, float]]:
    """
    Compute sparse bidirectional cross-session semantic bridges from already-stored drawer embeddings.
    Two drawers are eligible ONLY if they belong to different `group_keys` (e.g. distinct sessions/days)
    and their cosine similarity >= `sem_threshold`.
    Returns deduplicated directed pairs (src_id, dst_id, weight) ready for morpho_edges upsert.
    """
    n = len(drawer_ids)
    if n < 2 or embeddings is None or len(embeddings) != n or len(group_keys) != n:
        return []

    E = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    En = E / norms

    k = min(int(top_k), n - 1)
    if k <= 0:
        return []

    # Pre-index group membership once so same-session masking is vectorized
    raw_groups: Dict[str, List[int]] = {}
    for idx, g in enumerate(group_keys):
        if g:
            raw_groups.setdefault(g, []).append(idx)
    group_indices: Dict[str, np.ndarray] = {
        g: np.asarray(idxs, dtype=np.intp) for g, idxs in raw_groups.items()
    }

    best_edges: Dict[Tuple[str, str], float] = {}
    chunk_size = 512
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        S_block = En[start:end] @ En.T
        for local_i, i in enumerate(range(start, end)):
            row = S_block[local_i].copy()
            gi = group_keys[i]
            # Exclude self and same-session / same-group drawers
            row[i] = -1.0
            if gi:
                row[group_indices[gi]] = -1.0

            cand_idx = np.argpartition(-row, k)[:k]
            for j in cand_idx:
                sim = float(row[j])
                if sim >= sem_threshold:
                    w = round(sim * weight_scale, 4)
                    u, v = drawer_ids[i], drawer_ids[j]
                    if w > best_edges.get((u, v), 0.0):
                        best_edges[(u, v)] = w
                        best_edges[(v, u)] = w

    return [(u, v, w) for (u, v), w in sorted(best_edges.items())]


def prime_for_input_with_trace(
    user_text: str,
    dense_search_fn: Callable[[str, int], List[Dict[str, Any]]],
    bm25_search_fn: Optional[Callable[[str, int], List[Dict[str, Any]]]] = None,
    morpho_relax_fn: Optional[Callable[[List[str], int], List[Tuple[str, float]]]] = None,
    hydrate_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    sim_gate_strong: float = 0.45,
    sim_gate_corroborated: float = 0.35,
    morpho_potential_gate: float = 0.32,
    max_chars: int = 750,
    exclude_drawer_ids: Optional[Sequence[str]] = None,
    near_miss_limit: int = 3,
    preview_max_chars: int = 100,
) -> Tuple[str, Dict[str, Any]]:
    """
    KV-cache-safe Perturbation-Driven Prospective Priming returning `(hint_text, trace_dict)`.
    Silence-by-default: skips `touch_drawers` completely so silent probes and near-miss
    inspection NEVER pollute Hebbian co-activation weights.
    """
    thresholds = {
        "sim_gate_strong": round(float(sim_gate_strong), 4),
        "sim_gate_corroborated": round(float(sim_gate_corroborated), 4),
        "morpho_potential_gate": round(float(morpho_potential_gate), 4),
    }
    nm_limit = max(0, int(near_miss_limit))
    p_cap = max(20, int(preview_max_chars))

    def _make_trace(
        fired: bool,
        silence_reason: Optional[str],
        fired_drawers: Optional[List[Dict[str, Any]]] = None,
        near_misses: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        return {
            "fired": bool(fired),
            "silence_reason": silence_reason,
            "thresholds": dict(thresholds),
            "fired_drawers": list(fired_drawers or []),
            "near_misses": list((near_misses or [])[:nm_limit]),
        }

    text = (user_text or "").strip()
    if len(text) < 16 or _TRIVIAL_INPUT_RE.match(text):
        return "", _make_trace(False, "input_too_short_or_trivial")
    if len(tokenize_non_stopwords(text)) < 2:
        return "", _make_trace(False, "input_too_short_or_trivial")

    dense_hits = dense_search_fn(text, 5) or []
    if not dense_hits:
        return "", _make_trace(False, "no_dense_hits")

    bm25_ids: Set[str] = set()
    if bm25_search_fn is not None:
        try:
            bm25_hits = bm25_search_fn(text, 5) or []
            bm25_ids = {str(h["drawer_id"]) for h in bm25_hits[:3] if h.get("drawer_id")}
        except Exception:
            bm25_ids = set()

    excluded_set = {str(d) for d in (exclude_drawer_ids or ()) if d}
    top = dense_hits[0]
    top_sim = float(top.get("score") or 0.0)
    top_id = str(top["drawer_id"])
    corroborated = top_id in bm25_ids

    def _build_candidate(hit: Dict[str, Any]) -> Dict[str, Any]:
        hid = str(hit.get("drawer_id") or "")
        sim_val = float(hit.get("score") or 0.0)
        snip = extract_query_centered_snippet(str(hit.get("content") or ""), text, max_len=p_cap)
        entry: Dict[str, Any] = {
            "drawer_id": hid,
            "dense_sim": round(sim_val, 4),
            "bm25_hit": hid in bm25_ids,
            "preview": snip,
        }
        if hid in excluded_set:
            entry["excluded"] = True
        return entry

    # Strict Silence Gate
    if not (top_sim >= sim_gate_strong or (corroborated and top_sim >= sim_gate_corroborated)):
        if corroborated:
            reason = f"top_sim_{top_sim:.2f}_below_corroborated_gate_{sim_gate_corroborated:.2f}"
        else:
            reason = f"top_sim_{top_sim:.2f}_below_strong_gate_{sim_gate_strong:.2f}_uncorroborated"
        near_misses = [_build_candidate(h) for h in dense_hits[:nm_limit]]
        return "", _make_trace(False, reason, near_misses=near_misses)

    selected: List[Tuple[str, str, str]] = []  # (drawer_id, tag, snippet)
    fired_records: List[Dict[str, Any]] = []
    near_misses_extra: List[Dict[str, Any]] = []
    seen_ids = {top_id} | excluded_set
    top_src = os.path.basename(str(top.get("source_file") or "")).strip()
    seen_sources = {top_src} if top_src else set()

    if top_id not in excluded_set:
        snip1 = extract_query_centered_snippet(str(top.get("content") or ""), text, max_len=240)
        tag1 = f"sim={top_sim:.2f}, kw" if corroborated else f"sim={top_sim:.2f}"
        selected.append((top_id, tag1, snip1))
        fired_records.append({
            "drawer_id": top_id,
            "dense_sim": round(top_sim, 4),
            "bm25_hit": corroborated,
            "kind": "primary",
            "preview": extract_query_centered_snippet(str(top.get("content") or ""), text, max_len=p_cap),
        })
    else:
        near_misses_extra.append(_build_candidate(top))

    # Collect runner-up dense hits as near-misses
    for h in dense_hits[1:]:
        if len(near_misses_extra) >= nm_limit:
            break
        near_misses_extra.append(_build_candidate(h))

    # Optional 1-hop cross-session Morphological Highway companion cue
    if morpho_relax_fn is not None and hydrate_fn is not None:
        try:
            spread = morpho_relax_fn([top_id], 4) or []
            for nid, pot in spread:
                nid_str = str(nid)
                pot_f = float(pot)
                if nid_str in seen_ids:
                    continue
                if pot_f < morpho_potential_gate:
                    if len(near_misses_extra) < nm_limit:
                        rec_nm = hydrate_fn(nid_str)
                        near_misses_extra.append({
                            "drawer_id": nid_str,
                            "dense_sim": 0.0,
                            "bm25_hit": nid_str in bm25_ids,
                            "potential": round(pot_f, 4),
                            "preview": extract_query_centered_snippet(
                                str((rec_nm or {}).get("content") or ""), text, max_len=p_cap
                            ),
                        })
                    continue
                rec = hydrate_fn(nid_str)
                if not rec:
                    continue
                src = os.path.basename(str(rec.get("source_file") or "")).strip()
                if src and src in seen_sources:
                    continue
                snip2 = extract_query_centered_snippet(str(rec.get("content") or ""), text, max_len=220)
                selected.append((nid_str, f"highway V={pot_f:.2f}", snip2))
                fired_records.append({
                    "drawer_id": nid_str,
                    "potential": round(pot_f, 4),
                    "kind": "highway",
                    "preview": extract_query_centered_snippet(str(rec.get("content") or ""), text, max_len=p_cap),
                })
                seen_ids.add(nid_str)
                if src:
                    seen_sources.add(src)
                break
        except Exception:
            pass

    if not selected:
        return "", _make_trace(False, "excluded_by_mirror_recall", near_misses=near_misses_extra)

    lines = [
        "[Morphological Resonance — Partial Pre-Conscious Hint "
        "(NOT exhaustive; always verify with MemPalace_search when updates, "
        "counts, dates, or multiple sessions may exist)]:"
    ]
    for did, tag, snip in selected:
        lines.append(f"- [Drawer #{did}] ({tag}) {snip}")
    out = "\n".join(lines)
    max_chars = max(1, int(max_chars))
    if len(out) > max_chars:
        out = out[:max_chars] if max_chars < 4 else out[: max_chars - 3] + "..."
    return out, _make_trace(True, None, fired_drawers=fired_records, near_misses=near_misses_extra)


def prime_for_input(
    user_text: str,
    dense_search_fn: Callable[[str, int], List[Dict[str, Any]]],
    bm25_search_fn: Optional[Callable[[str, int], List[Dict[str, Any]]]] = None,
    morpho_relax_fn: Optional[Callable[[List[str], int], List[Tuple[str, float]]]] = None,
    hydrate_fn: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    sim_gate_strong: float = 0.45,
    sim_gate_corroborated: float = 0.35,
    morpho_potential_gate: float = 0.32,
    max_chars: int = 750,
    exclude_drawer_ids: Optional[Sequence[str]] = None,
) -> str:
    """
    KV-cache-safe Perturbation-Driven Prospective Priming for incoming user messages.
    Silence-by-default: returns '' (0 prompt tokens) unless resonance clears the calibrated gate.

    `dense_search_fn(query, limit)` returns list of dicts with:
        {'drawer_id', 'score' (cosine sim 0..1), 'content', 'source_file', 'wing', 'room'}
    """
    out, _ = prime_for_input_with_trace(
        user_text,
        dense_search_fn=dense_search_fn,
        bm25_search_fn=bm25_search_fn,
        morpho_relax_fn=morpho_relax_fn,
        hydrate_fn=hydrate_fn,
        sim_gate_strong=sim_gate_strong,
        sim_gate_corroborated=sim_gate_corroborated,
        morpho_potential_gate=morpho_potential_gate,
        max_chars=max_chars,
        exclude_drawer_ids=exclude_drawer_ids,
    )
    return out


class MorphologicalMemoryLayer:
    def __init__(
        self,
        palace_path: str,
        gamma: float = 0.6,
        leak: float = 0.3575,
        decay_rate: float = 0.002,
        dissipation: float = 0.05,
        dt: float = 0.1,
        n_steps: int = 25,
        top_k: int = 5,
        eta: float = 1.0,
        max_coactivation_set: int = 16,
        dialectical_surfacing_enabled: bool = True,
        dialectical_min_weight: float = 0.40,
        superseded_damping_factor: float = 0.25,
        contradicts_decay_floor_mult: float = 2.0,
        max_surprise_factor: float = 2.5,
        baseline_potential_enabled: bool = False,
        surprise_plasticity_enabled: bool = False,
        baseline_prior_alpha: float = DEFAULT_BASELINE_PRIOR_ALPHA,
    ):
        if str(palace_path).endswith((".db", ".sqlite3")):
            self.db_path = str(palace_path)
            self.palace_path = os.path.dirname(self.db_path) or "."
        else:
            self.palace_path = str(palace_path)
            self.db_path = os.path.join(self.palace_path, "morpho_graph.db")
        self._param_lock = threading.RLock()

        # Validate initial numerical parameters
        d = float(decay_rate)
        if not math.isfinite(d) or d < 0.0 or d > 1.0:
            raise ValueError(f"Invalid decay_rate: {decay_rate}. Must be finite and between 0.0 and 1.0.")
        g = float(gamma)
        if not math.isfinite(g) or g < 0.0:
            raise ValueError(f"Invalid gamma: {gamma}. Must be finite and >= 0.0.")
        l = float(leak)
        if not math.isfinite(l) or l < 0.0:
            raise ValueError(f"Invalid leak: {leak}. Must be finite and >= 0.0.")
        ds = float(dissipation)
        if not math.isfinite(ds) or ds < 0.0:
            raise ValueError(f"Invalid dissipation: {dissipation}. Must be finite and >= 0.0.")
        dt_val = float(dt)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            raise ValueError(f"Invalid dt: {dt}. Must be finite and > 0.0.")
        if (g + ds) <= 0.0 or l >= (g + ds):
            raise ValueError(
                f"Supercritical coupling rejected: leak ({l}) must be strictly less than "
                f"gamma + dissipation ({g + ds:.6g}) for Lyapunov-stable contraction (alpha < 1)."
            )
        if dt_val * (g + ds) >= 1.0:
            raise ValueError(
                f"Unstable Euler step rejected: dt * (gamma + dissipation) = "
                f"{dt_val * (g + ds):.6g} must be strictly < 1.0."
            )
        if isinstance(n_steps, float) and not n_steps.is_integer():
            raise ValueError(f"Invalid n_steps: {n_steps}. Must be positive integer.")
        ns = int(n_steps)
        if ns <= 0:
            raise ValueError(f"Invalid n_steps: {n_steps}. Must be positive integer.")
        if isinstance(top_k, float) and not top_k.is_integer():
            raise ValueError(f"Invalid top_k: {top_k}. Must be positive integer.")
        tk = int(top_k)
        if tk <= 0:
            raise ValueError(f"Invalid top_k: {top_k}. Must be positive integer.")
        e = float(eta)
        if not math.isfinite(e) or e < 0.0:
            raise ValueError(f"Invalid eta: {eta}. Must be finite and >= 0.0.")
        if isinstance(max_coactivation_set, float) and not max_coactivation_set.is_integer():
            raise ValueError(f"Invalid max_coactivation_set: {max_coactivation_set}. Must be positive integer.")
        mcs = int(max_coactivation_set)
        if mcs <= 0:
            raise ValueError(f"Invalid max_coactivation_set: {max_coactivation_set}. Must be positive integer.")

        dmw = float(dialectical_min_weight)
        if not math.isfinite(dmw) or dmw < 0.0 or dmw > 10.0:
            raise ValueError(f"Invalid dialectical_min_weight: {dialectical_min_weight}.")
        sdf = float(superseded_damping_factor)
        if not math.isfinite(sdf) or sdf < 0.0 or sdf > 1.0:
            raise ValueError(f"Invalid superseded_damping_factor: {superseded_damping_factor}.")
        cdfm = float(contradicts_decay_floor_mult)
        if not math.isfinite(cdfm) or cdfm < 1.0 or cdfm > 20.0:
            raise ValueError(f"Invalid contradicts_decay_floor_mult: {contradicts_decay_floor_mult}.")
        msf = float(max_surprise_factor)
        if not math.isfinite(msf) or msf < 1.0 or msf > 10.0:
            raise ValueError(f"Invalid max_surprise_factor: {max_surprise_factor}.")
        bpa = float(baseline_prior_alpha)
        if not math.isfinite(bpa) or bpa < 0.0 or bpa > BASELINE_PRIOR_MAX_ALPHA:
            raise ValueError(
                f"Invalid baseline_prior_alpha: {baseline_prior_alpha}. Must be in [0.0, {BASELINE_PRIOR_MAX_ALPHA}]."
            )

        self.gamma = g
        self.leak = l
        self.decay_rate = d
        self.dissipation = ds
        self.dt = dt_val
        self.n_steps = ns
        self.top_k = tk
        self.eta = e
        self.max_coactivation_set = mcs
        self.dialectical_surfacing_enabled = bool(dialectical_surfacing_enabled)
        self.dialectical_min_weight = dmw
        self.superseded_damping_factor = sdf
        self.contradicts_decay_floor_mult = cdfm
        self.max_surprise_factor = msf
        self.baseline_potential_enabled = bool(baseline_potential_enabled)
        self.surprise_plasticity_enabled = bool(surprise_plasticity_enabled)
        self.baseline_prior_alpha = bpa
        self._last_relaxation_trace: Dict[str, Any] = {
            "superseded_damped": [],
            "tensions_surfaced": [],
        }

        os.makedirs(self.palace_path, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _get_conn(self):
        from core.state_barrier import state_barrier, state_root
        with state_barrier(state_root(self.palace_path)):
            conn = sqlite3.connect(self.db_path, timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    def _canonical_id(self, raw_id: str) -> str:
        """Resolves any physical chunk ID (e.g. drawer_x_chunk_000001) to canonical parent logical ID."""
        if not raw_id:
            return ""
        s = str(raw_id)
        m = re.match(r"^(.*)_chunk_\d+$", s)
        return m.group(1) if m else s

    def _is_v3_schema(self, conn: sqlite3.Connection) -> bool:
        """Returns True if `morpho_nodes` and `morpho_edges` carry full Schema v3 columns."""
        node_cols = {r["name"] for r in conn.execute("PRAGMA table_info(morpho_nodes)").fetchall()}
        edge_cols = {r["name"] for r in conn.execute("PRAGMA table_info(morpho_edges)").fetchall()}
        return (
            {"salience", "half_life_multiplier", "superseded_by"}.issubset(node_cols)
            and {"edge_type", "polarity", "status", "resolved_by", "provenance", "rationale"}.issubset(edge_cols)
        )

    def get_schema_version(self) -> int:
        """Returns the persisted schema version integer (default 1 when unset)."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT value FROM morpho_meta WHERE key = 'schema_version'").fetchone()
            if row and row["value"]:
                try:
                    return int(row["value"])
                except (ValueError, TypeError):
                    pass
            return 3 if self._is_v3_schema(conn) else 1

    def _execute_init_db(self):
        with self._get_conn() as conn:
            existing_tables = {
                r["name"]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            is_brand_new = "morpho_nodes" not in existing_tables and "morpho_edges" not in existing_tables

            if is_brand_new:
                conn.executescript("""
                CREATE TABLE IF NOT EXISTS morpho_nodes (
                    drawer_id TEXT PRIMARY KEY,
                    wing TEXT NOT NULL DEFAULT 'default',
                    room TEXT NOT NULL DEFAULT 'general',
                    baseline_potential REAL NOT NULL DEFAULT 0.0,
                    salience REAL NOT NULL DEFAULT 0.0,
                    half_life_multiplier REAL NOT NULL DEFAULT 1.0,
                    superseded_by TEXT DEFAULT NULL,
                    created_at TEXT NOT NULL,
                    last_activated TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS morpho_edges (
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    edge_type TEXT NOT NULL DEFAULT 'associative',
                    polarity INTEGER NOT NULL DEFAULT 1,
                    weight REAL NOT NULL DEFAULT 1.0,
                    status TEXT NOT NULL DEFAULT 'open',
                    resolved_by TEXT DEFAULT NULL,
                    provenance TEXT NOT NULL DEFAULT 'hebbian',
                    rationale TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    last_reinforced TEXT NOT NULL,
                    PRIMARY KEY (source_id, target_id, edge_type),
                    FOREIGN KEY (source_id) REFERENCES morpho_nodes(drawer_id) ON DELETE CASCADE,
                    FOREIGN KEY (target_id) REFERENCES morpho_nodes(drawer_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_edges_source ON morpho_edges(source_id);
                CREATE INDEX IF NOT EXISTS idx_edges_target ON morpho_edges(target_id);
                CREATE INDEX IF NOT EXISTS idx_edges_type_status ON morpho_edges(edge_type, status);

                CREATE TABLE IF NOT EXISTS morpho_setpoints (
                    goal_key TEXT PRIMARY KEY,
                    text_hash TEXT,
                    target_drawers_json TEXT NOT NULL,
                    explicit_drawers_json TEXT DEFAULT '[]',
                    corpus_revision INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'ok',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS morpho_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
                """)
                conn.execute("""
                INSERT INTO morpho_meta (key, value) VALUES ('schema_version', '3')
                ON CONFLICT(key) DO NOTHING
                """)
            else:
                conn.executescript("""
                CREATE TABLE IF NOT EXISTS morpho_nodes (
                    drawer_id TEXT PRIMARY KEY,
                    wing TEXT NOT NULL DEFAULT 'default',
                    room TEXT NOT NULL DEFAULT 'general',
                    baseline_potential REAL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    last_activated TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS morpho_edges (
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    created_at TEXT NOT NULL,
                    last_reinforced TEXT NOT NULL,
                    PRIMARY KEY (source_id, target_id),
                    FOREIGN KEY (source_id) REFERENCES morpho_nodes(drawer_id) ON DELETE CASCADE,
                    FOREIGN KEY (target_id) REFERENCES morpho_nodes(drawer_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_edges_source ON morpho_edges(source_id);
                CREATE INDEX IF NOT EXISTS idx_edges_target ON morpho_edges(target_id);

                CREATE TABLE IF NOT EXISTS morpho_setpoints (
                    goal_key TEXT PRIMARY KEY,
                    text_hash TEXT,
                    target_drawers_json TEXT NOT NULL,
                    explicit_drawers_json TEXT DEFAULT '[]',
                    corpus_revision INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'ok',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS morpho_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
                """)

            # Ensure columns exist on legacy tables
            existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(morpho_setpoints)").fetchall()}
            if "corpus_revision" not in existing_cols:
                conn.execute("ALTER TABLE morpho_setpoints ADD COLUMN corpus_revision INTEGER DEFAULT 0")
            if "status" not in existing_cols:
                conn.execute("ALTER TABLE morpho_setpoints ADD COLUMN status TEXT DEFAULT 'ok'")

    def _init_db(self, max_retries: int = 1):
        for attempt in range(max_retries + 1):
            try:
                self._execute_init_db()
                return
            except (sqlite3.DatabaseError, sqlite3.OperationalError) as e:
                err_msg = str(e).lower()
                is_corrupt = "file is not a database" in err_msg or "malformed" in err_msg
                if is_corrupt:
                    import shutil
                    corrupt_backup = f"{self.db_path}.corrupt.{int(time.time())}"
                    logging.critical(
                        f"MorphologicalMemoryLayer: Database corrupted ({e}). Quarantining to {corrupt_backup} and re-initializing."
                    )
                    if os.path.exists(self.db_path):
                        try:
                            shutil.move(self.db_path, corrupt_backup)
                        except Exception as move_err:
                            logging.error(f"MorphologicalMemoryLayer: Failed to quarantine corrupted database: {move_err}")
                            raise RuntimeError(f"Failed to quarantine corrupted database: {move_err}") from move_err
                    for ext in ["-wal", "-shm"]:
                        sidecar = f"{self.db_path}{ext}"
                        if os.path.exists(sidecar):
                            try:
                                shutil.move(sidecar, f"{corrupt_backup}{ext}")
                            except Exception as sidecar_err:
                                logging.warning(f"Could not preserve sidecar {sidecar}: {sidecar_err}")
                    self._execute_init_db()
                    return
                else:
                    if attempt < max_retries:
                        time.sleep(0.05)
                        continue
                    logging.error(f"MorphologicalMemoryLayer: Transient database error during init: {e}")
                    raise

    def migrate_v2(self, dry_run: bool = False, pre_snapshot: bool = True) -> Dict[str, Any]:
        """
        M2: Versioned graph migration and reconciliation.
        Converts legacy physical chunk nodes and edges to canonical logical drawer IDs.
        - Uses exact regex pattern matching (never broad SQL LIKE).
        - Enforces dry-run inventory and optional pre-migration database snapshot.
        - Uses conservative rule (MAX weight) when collapsing multiple chunk edges.
        - Removes resulting self-edges.
        - Aborts on malformed setpoint JSON rather than wiping to empty lists.
        - Deletes ONLY the enumerated migrated chunk IDs.
        - Idempotent.
        """
        chunk_re = re.compile(r"^(.+)_chunk_(\d+)$")
        with self._get_conn() as conn:
            meta = conn.execute("SELECT value FROM morpho_meta WHERE key = 'schema_version'").fetchone()
            try:
                cur_ver = int(meta["value"]) if (meta and meta["value"] is not None) else 0
            except (ValueError, TypeError):
                cur_ver = 0
            if cur_ver >= 2:
                return {"status": "already_migrated", "schema_version": cur_ver}

            all_nodes = conn.execute(
                "SELECT drawer_id, wing, room, created_at, last_activated FROM morpho_nodes"
            ).fetchall()

            # Filter strictly by exact regex, avoiding false matches on names containing '_chunk_'
            chunk_nodes = [row for row in all_nodes if chunk_re.match(row["drawer_id"])]

            # Preflight validate setpoints JSON shapes
            sp_rows_preflight = conn.execute(
                "SELECT goal_key, target_drawers_json, explicit_drawers_json FROM morpho_setpoints"
            ).fetchall()
            for sp in sp_rows_preflight:
                gk = sp["goal_key"]
                try:
                    targets = json.loads(sp["target_drawers_json"] or "[]")
                except Exception as je:
                    raise ValueError(f"Malformed target_drawers_json for goal '{gk}': {je}") from je
                if not isinstance(targets, list):
                    raise ValueError(f"Invalid target_drawers_json shape for goal '{gk}': expected list, got {type(targets).__name__}")
                try:
                    explicits = json.loads(sp["explicit_drawers_json"] or "[]")
                except Exception as je:
                    raise ValueError(f"Malformed explicit_drawers_json for goal '{gk}': {je}") from je
                if not isinstance(explicits, list):
                    raise ValueError(f"Invalid explicit_drawers_json shape for goal '{gk}': expected list, got {type(explicits).__name__}")

            if not chunk_nodes:
                if dry_run:
                    return {"status": "dry_run", "chunks_identified": 0, "schema_version": None}
                conn.execute("""
                INSERT INTO morpho_meta (key, value) VALUES ('schema_version', '2')
                ON CONFLICT(key) DO UPDATE SET value = '2'
                """)
                return {"status": "noop", "chunks_identified": 0, "schema_version": 2}

            physical_chunk_ids = [r["drawer_id"] for r in chunk_nodes]
            parent_nodes = {}
            for row in chunk_nodes:
                cid = row["drawer_id"]
                m = chunk_re.match(cid)
                pid = m.group(1)
                if pid not in parent_nodes:
                    parent_nodes[pid] = {
                        "wing": row["wing"],
                        "room": row["room"],
                        "created_at": row["created_at"],
                        "last_activated": row["last_activated"]
                    }

            if dry_run:
                return {
                    "status": "dry_run",
                    "chunks_identified": len(chunk_nodes),
                    "chunks": physical_chunk_ids,
                    "parents_to_register": list(parent_nodes.keys())
                }

        # Pre-migration snapshot before altering any data
        backup_path = None
        if pre_snapshot and os.path.exists(self.db_path):
            try:
                backup_path = f"{self.db_path}.bak.{int(time.time())}_{uuid.uuid4().hex[:6]}"
                src_c = sqlite3.connect(f"file:{os.path.abspath(self.db_path)}?mode=ro", uri=True)
                dst_c = sqlite3.connect(backup_path)
                with dst_c:
                    src_c.backup(dst_c)
                src_c.close()
                dst_c.close()
            except Exception as snap_err:
                logger.error(f"MorphologicalMemoryLayer: Could not create pre-migration snapshot: {snap_err}")
                return {
                    "status": "snapshot_failed",
                    "error": f"Pre-migration database snapshot failed: {snap_err}",
                    "chunks_identified": len(chunk_nodes),
                    "backup_path": None,
                    "schema_version": None
                }

        with self._get_conn() as conn:
            meta = conn.execute("SELECT value FROM morpho_meta WHERE key = 'schema_version'").fetchone()
            try:
                cur_ver = int(meta["value"]) if (meta and meta["value"] is not None) else 0
            except (ValueError, TypeError):
                cur_ver = 0
            if cur_ver >= 2:
                return {"status": "already_migrated", "schema_version": cur_ver}

            now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

            # 1. Register parent logical nodes (preserving original wing, room, timestamps)
            for pid, pdata in parent_nodes.items():
                conn.execute("""
                INSERT OR IGNORE INTO morpho_nodes (drawer_id, wing, room, created_at, last_activated)
                VALUES (?, ?, ?, ?, ?)
                """, (pid, pdata["wing"], pdata["room"], pdata["created_at"] or now_iso, pdata["last_activated"] or now_iso))

            # 2. Map edges: read all edges, map physical chunk endpoints to canonical parents
            edges = conn.execute(
                "SELECT source_id, target_id, weight, created_at, last_reinforced FROM morpho_edges"
            ).fetchall()

            aggregated_edges = {}
            chunk_id_set = set(physical_chunk_ids)
            dropped_self_count = 0

            for e in edges:
                src, dst, w = e["source_id"], e["target_id"], float(e["weight"])
                c_at, r_at = e["created_at"], e["last_reinforced"]

                new_src = chunk_re.match(src).group(1) if src in chunk_id_set and chunk_re.match(src) else src
                new_dst = chunk_re.match(dst).group(1) if dst in chunk_id_set and chunk_re.match(dst) else dst

                if new_src == new_dst:
                    dropped_self_count += 1
                    continue

                key = (new_src, new_dst)
                if key not in aggregated_edges or w > aggregated_edges[key]["weight"]:
                    aggregated_edges[key] = {
                        "weight": w,
                        "created_at": c_at,
                        "last_reinforced": r_at
                    }

            # 3. Update setpoints: validate JSON strictly, abort on malformed JSON
            sp_rows = conn.execute(
                "SELECT goal_key, target_drawers_json, explicit_drawers_json FROM morpho_setpoints"
            ).fetchall()

            for sp in sp_rows:
                gk = sp["goal_key"]
                try:
                    targets = json.loads(sp["target_drawers_json"] or "[]")
                except Exception as je:
                    raise ValueError(f"Malformed target_drawers_json for goal '{gk}': {je}") from je
                try:
                    explicits = json.loads(sp["explicit_drawers_json"] or "[]")
                except Exception as je:
                    raise ValueError(f"Malformed explicit_drawers_json for goal '{gk}': {je}") from je

                new_targets = list(dict.fromkeys(
                    chunk_re.sub(r"\1", tid) if tid in chunk_id_set and chunk_re.match(tid) else tid
                    for tid in targets
                ))
                new_explicits = list(dict.fromkeys(
                    chunk_re.sub(r"\1", tid) if tid in chunk_id_set and chunk_re.match(tid) else tid
                    for tid in explicits
                ))

                conn.execute("""
                UPDATE morpho_setpoints
                SET target_drawers_json = ?, explicit_drawers_json = ?
                WHERE goal_key = ?
                """, (json.dumps(new_targets), json.dumps(new_explicits), gk))

            # 4. Upsert aggregated edges
            for (s, d), data in aggregated_edges.items():
                conn.execute("""
                INSERT INTO morpho_edges (source_id, target_id, weight, created_at, last_reinforced)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(source_id, target_id) DO UPDATE SET
                    weight = MAX(morpho_edges.weight, excluded.weight),
                    last_reinforced = excluded.last_reinforced
                """, (s, d, data["weight"], data["created_at"], data["last_reinforced"]))

            # 5. Delete ONLY the enumerated chunk IDs from edges and nodes (NEVER broad LIKE!)
            for cid in physical_chunk_ids:
                conn.execute("DELETE FROM morpho_edges WHERE source_id = ? OR target_id = ?", (cid, cid))
                conn.execute("DELETE FROM morpho_nodes WHERE drawer_id = ?", (cid,))

            # Record schema version 2
            conn.execute("""
            INSERT INTO morpho_meta (key, value) VALUES ('schema_version', '2')
            ON CONFLICT(key) DO UPDATE SET value = '2'
            """)

        report = {
            "status": "migrated",
            "chunks_identified": len(physical_chunk_ids),
            "parents_registered": len(parent_nodes),
            "edges_remapped": len(aggregated_edges),
            "edges_dropped_self": dropped_self_count,
            "backup_path": backup_path,
            "schema_version": 2
        }
        logger.info(f"MorphologicalMemoryLayer: v2 migration report: {report}")
        return report

    _migrate_v2 = migrate_v2

    def _validate_setpoints_json(self, conn: sqlite3.Connection) -> None:
        """Preflight validates `morpho_setpoints` JSON columns; raises ValueError on corruption."""
        sp_rows = conn.execute(
            "SELECT goal_key, target_drawers_json, explicit_drawers_json FROM morpho_setpoints"
        ).fetchall()
        for sp in sp_rows:
            gk = sp["goal_key"]
            try:
                targets = json.loads(sp["target_drawers_json"] or "[]")
            except Exception as je:
                raise ValueError(f"Malformed target_drawers_json for goal '{gk}': {je}") from je
            if not isinstance(targets, list):
                raise ValueError(
                    f"Invalid target_drawers_json shape for goal '{gk}': expected list, got {type(targets).__name__}"
                )
            try:
                explicits = json.loads(sp["explicit_drawers_json"] or "[]")
            except Exception as je:
                raise ValueError(f"Malformed explicit_drawers_json for goal '{gk}': {je}") from je
            if not isinstance(explicits, list):
                raise ValueError(
                    f"Invalid explicit_drawers_json shape for goal '{gk}': expected list, got {type(explicits).__name__}"
                )

    def _enforce_homeostatic_salience_cap(
        self,
        conn: sqlite3.Connection,
        protected_drawer_id: Optional[str] = None,
    ) -> Tuple[bool, int, float]:
        """
        Enforces the graph-wide homeostatic salience budget inside an active transaction:
        1. At most `HOMEOSTATIC_MAX_ELEVATED_DRAWERS` (20) drawers with `baseline_potential > 0.05`.
        2. Total graph-wide `sum(baseline_potential) <= HOMEOSTATIC_TOTAL_MASS_CAP` (2.5).
        Returns `(clamped, elevated_count, total_mass)`.
        """
        node_cols = {r["name"] for r in conn.execute("PRAGMA table_info(morpho_nodes)").fetchall()}
        if "baseline_potential" not in node_cols:
            return (False, 0, 0.0)
        has_salience = "salience" in node_cols
        if has_salience:
            rows = conn.execute(
                "SELECT drawer_id, baseline_potential, salience, last_activated FROM morpho_nodes WHERE baseline_potential > 0.0"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT drawer_id, baseline_potential, 0.0 AS salience, last_activated FROM morpho_nodes WHERE baseline_potential > 0.0"
            ).fetchall()

        if not rows:
            return (False, 0, 0.0)

        entries: List[Dict[str, Any]] = [
            {
                "drawer_id": str(r["drawer_id"]),
                "bp": max(0.0, float(r["baseline_potential"] or 0.0)),
                "salience": float(r["salience"] or 0.0),
                "last_activated": str(r["last_activated"] or ""),
                "orig_bp": max(0.0, float(r["baseline_potential"] or 0.0)),
            }
            for r in rows
        ]

        clamped = False
        elevated = [e for e in entries if e["bp"] > HOMEOSTATIC_ELEVATED_THRESHOLD + 1e-9]
        if len(elevated) > HOMEOSTATIC_MAX_ELEVATED_DRAWERS:
            # Keep protected drawer first, then highest salience / baseline / newest last_activated
            elevated.sort(
                key=lambda e: (
                    1 if (protected_drawer_id and e["drawer_id"] == protected_drawer_id) else 0,
                    e["salience"],
                    e["bp"],
                    e["last_activated"],
                ),
                reverse=True,
            )
            for excess in elevated[HOMEOSTATIC_MAX_ELEVATED_DRAWERS:]:
                excess["bp"] = HOMEOSTATIC_ELEVATED_THRESHOLD
                clamped = True

        total_mass = sum(e["bp"] for e in entries)
        if total_mass > HOMEOSTATIC_TOTAL_MASS_CAP + 1e-9:
            scale = HOMEOSTATIC_TOTAL_MASS_CAP / total_mass
            for e in entries:
                e["bp"] = math.floor(e["bp"] * scale * 1_000_000.0) / 1_000_000.0
            clamped = True

        if clamped:
            updates = [
                (e["bp"], e["drawer_id"])
                for e in entries
                if abs(e["bp"] - e["orig_bp"]) > 1e-9
            ]
            if updates:
                conn.executemany(
                    "UPDATE morpho_nodes SET baseline_potential = ? WHERE drawer_id = ?",
                    updates,
                )

        final_elevated = sum(1 for e in entries if e["bp"] > HOMEOSTATIC_ELEVATED_THRESHOLD + 1e-9)
        final_mass = round(sum(e["bp"] for e in entries), 6)
        return (clamped, final_elevated, final_mass)

    def _migrate_v3_post_rebuild_hook(self, conn: sqlite3.Connection) -> None:
        """Internal no-op hook executed after edge table rebuild and before flipping schema_version='3'."""
        return None

    def migrate_v3(self, dry_run: bool = False, pre_snapshot: bool = True) -> Dict[str, Any]:
        """
        Step 07: Snapshot-backed, idempotent, fail-closed migration to `morpho_graph.db` Schema v3.
        - Runs under `state_barrier(state_root(self.palace_path))`.
        - Invokes `migrate_v2()` first if `schema_version < 2`.
        - Captures `morpho_graph.db.pre_v3.<ts>.bak` when `pre_snapshot=True`.
        - Adds `salience`, `half_life_multiplier`, `superseded_by` to `morpho_nodes` and applies
          deterministic wing/room salience defaults.
        - Atomically rebuilds `morpho_edges` with composite `PRIMARY KEY (source_id, target_id, edge_type)`
          preserving all existing weights and timestamps.
        - Rolls back cleanly before flipping `schema_version` on any error or corrupt setpoint JSON.
        """
        from core.state_barrier import state_barrier, state_root

        with state_barrier(state_root(self.palace_path)):
            # 1. Inspect current state & preflight validate setpoints BEFORE any snapshot/mutation
            with self._get_conn() as conn:
                meta = conn.execute("SELECT value FROM morpho_meta WHERE key = 'schema_version'").fetchone()
                try:
                    current_ver = int(meta["value"]) if (meta and meta["value"]) else 1
                except (ValueError, TypeError):
                    current_ver = 1

                if current_ver >= 3 and self._is_v3_schema(conn):
                    return {"status": "already_migrated", "schema_version": 3}

                self._validate_setpoints_json(conn)

                node_rows = conn.execute("SELECT drawer_id, wing, room FROM morpho_nodes").fetchall()
                edge_cnt = conn.execute("SELECT COUNT(*) AS cnt FROM morpho_edges").fetchone()["cnt"]
                sanctuary_count = sum(
                    1 for r in node_rows if str(r["wing"] or "").strip().lower() == "sanctuary"
                )

            if dry_run:
                v2_preview = (
                    self.migrate_v2(dry_run=True, pre_snapshot=False)
                    if current_ver < 2
                    else None
                )
                return {
                    "status": "dry_run",
                    "current_schema_version": current_ver,
                    "target_schema_version": 3,
                    "needs_v2_migration": current_ver < 2,
                    "v2_preview": v2_preview,
                    "nodes_count": len(node_rows),
                    "edges_count": int(edge_cnt or 0),
                    "sanctuary_nodes_to_enrich": sanctuary_count,
                    "schema_version": current_ver,
                }

            # 2. Pre-v3 online SQLite backup snapshot
            backup_path: Optional[str] = None
            if pre_snapshot and os.path.exists(self.db_path):
                try:
                    ts_str = str(int(time.time()))
                    candidate = f"{self.db_path}.pre_v3.{ts_str}.bak"
                    if os.path.exists(candidate):
                        candidate = f"{self.db_path}.pre_v3.{ts_str}_{uuid.uuid4().hex[:6]}.bak"
                    backup_path = candidate
                    src_c = sqlite3.connect(f"file:{os.path.abspath(self.db_path)}?mode=ro", uri=True)
                    dst_c = sqlite3.connect(backup_path)
                    try:
                        with dst_c:
                            src_c.backup(dst_c)
                    finally:
                        src_c.close()
                        dst_c.close()
                except Exception as snap_err:
                    logger.error(f"MorphologicalMemoryLayer: Could not create pre-v3 snapshot: {snap_err}")
                    return {
                        "status": "snapshot_failed",
                        "error": f"Pre-v3 database snapshot failed: {snap_err}",
                        "backup_path": None,
                        "schema_version": current_ver,
                    }

            # 3. Ensure v2 canonicalization if schema_version < 2
            if current_ver < 2:
                self.migrate_v2(dry_run=False, pre_snapshot=False)

            # 4. Single atomic transaction (explicit BEGIN IMMEDIATE + COMMIT/ROLLBACK for transactional DDL)
            conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("BEGIN IMMEDIATE")

                meta_now = conn.execute("SELECT value FROM morpho_meta WHERE key = 'schema_version'").fetchone()
                try:
                    ver_now = int(meta_now["value"]) if (meta_now and meta_now["value"]) else 1
                except (ValueError, TypeError):
                    ver_now = 1
                if ver_now >= 3 and self._is_v3_schema(conn):
                    conn.execute("ROLLBACK")
                    return {"status": "already_migrated", "schema_version": 3, "backup_path": backup_path}

                self._validate_setpoints_json(conn)

                # 4a. Upgrade morpho_nodes columns
                node_cols = {r["name"] for r in conn.execute("PRAGMA table_info(morpho_nodes)").fetchall()}
                if "baseline_potential" not in node_cols:
                    conn.execute("ALTER TABLE morpho_nodes ADD COLUMN baseline_potential REAL NOT NULL DEFAULT 0.0")
                if "salience" not in node_cols:
                    conn.execute("ALTER TABLE morpho_nodes ADD COLUMN salience REAL NOT NULL DEFAULT 0.0")
                if "half_life_multiplier" not in node_cols:
                    conn.execute("ALTER TABLE morpho_nodes ADD COLUMN half_life_multiplier REAL NOT NULL DEFAULT 1.0")
                if "superseded_by" not in node_cols:
                    conn.execute("ALTER TABLE morpho_nodes ADD COLUMN superseded_by TEXT DEFAULT NULL")

                # 4b. Apply deterministic wing/room salience table to existing nodes
                all_nodes = conn.execute(
                    "SELECT drawer_id, wing, room, baseline_potential, salience, half_life_multiplier FROM morpho_nodes"
                ).fetchall()
                sanctuary_enriched = 0
                node_updates = []
                for nr in all_nodes:
                    def_bp, def_sal, def_hlm = resolve_wing_room_salience(nr["wing"], nr["room"])
                    cur_bp = float(nr["baseline_potential"] or 0.0)
                    cur_sal = float(nr["salience"] or 0.0)
                    cur_hlm = float(nr["half_life_multiplier"] if nr["half_life_multiplier"] is not None else 1.0)
                    new_bp = cur_bp if cur_bp > 0.0 else def_bp
                    new_sal = cur_sal if cur_sal > 0.0 else def_sal
                    new_hlm = cur_hlm if abs(cur_hlm - 1.0) > 1e-9 else def_hlm
                    if (
                        abs(new_bp - cur_bp) > 1e-9
                        or abs(new_sal - cur_sal) > 1e-9
                        or abs(new_hlm - cur_hlm) > 1e-9
                    ):
                        node_updates.append((new_bp, new_sal, new_hlm, nr["drawer_id"]))
                        sanctuary_enriched += 1

                if node_updates:
                    conn.executemany(
                        """
                        UPDATE morpho_nodes
                        SET baseline_potential = ?, salience = ?, half_life_multiplier = ?
                        WHERE drawer_id = ?
                        """,
                        node_updates,
                    )

                self._enforce_homeostatic_salience_cap(conn)

                # 4c. Atomically rebuild morpho_edges with composite PK (source_id, target_id, edge_type)
                old_edge_cols = {r["name"] for r in conn.execute("PRAGMA table_info(morpho_edges)").fetchall()}
                conn.execute("DROP TABLE IF EXISTS morpho_edges_v3")
                conn.execute("""
                CREATE TABLE morpho_edges_v3 (
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    edge_type TEXT NOT NULL DEFAULT 'associative',
                    polarity INTEGER NOT NULL DEFAULT 1,
                    weight REAL NOT NULL DEFAULT 1.0,
                    status TEXT NOT NULL DEFAULT 'open',
                    resolved_by TEXT DEFAULT NULL,
                    provenance TEXT NOT NULL DEFAULT 'hebbian',
                    rationale TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    last_reinforced TEXT NOT NULL,
                    PRIMARY KEY (source_id, target_id, edge_type),
                    FOREIGN KEY (source_id) REFERENCES morpho_nodes(drawer_id) ON DELETE CASCADE,
                    FOREIGN KEY (target_id) REFERENCES morpho_nodes(drawer_id) ON DELETE CASCADE
                )
                """)

                sel_edge_type = "COALESCE(edge_type, 'associative')" if "edge_type" in old_edge_cols else "'associative'"
                sel_polarity = "COALESCE(polarity, 1)" if "polarity" in old_edge_cols else "1"
                sel_status = "COALESCE(status, 'open')" if "status" in old_edge_cols else "'open'"
                sel_resolved_by = "resolved_by" if "resolved_by" in old_edge_cols else "NULL"
                sel_provenance = "COALESCE(provenance, 'hebbian')" if "provenance" in old_edge_cols else "'hebbian'"
                sel_rationale = "COALESCE(rationale, '')" if "rationale" in old_edge_cols else "''"

                conn.execute(f"""
                INSERT INTO morpho_edges_v3 (
                    source_id, target_id, edge_type, polarity, weight,
                    status, resolved_by, provenance, rationale, created_at, last_reinforced
                )
                SELECT
                    source_id, target_id, {sel_edge_type}, {sel_polarity}, weight,
                    {sel_status}, {sel_resolved_by}, {sel_provenance}, {sel_rationale},
                    created_at, last_reinforced
                FROM morpho_edges
                """)

                migrated_edges = conn.execute("SELECT COUNT(*) AS cnt FROM morpho_edges_v3").fetchone()["cnt"]
                conn.execute("DROP TABLE morpho_edges")
                conn.execute("ALTER TABLE morpho_edges_v3 RENAME TO morpho_edges")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_source ON morpho_edges(source_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_target ON morpho_edges(target_id)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_type_status ON morpho_edges(edge_type, status)")

                # Optional test seam right before flipping schema_version
                self._migrate_v3_post_rebuild_hook(conn)

                conn.execute("""
                INSERT INTO morpho_meta (key, value) VALUES ('schema_version', '3')
                ON CONFLICT(key) DO UPDATE SET value = '3'
                """)
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            finally:
                conn.close()

        report = {
            "status": "migrated",
            "schema_version": 3,
            "nodes_migrated": len(all_nodes),
            "sanctuary_nodes_enriched": sanctuary_enriched,
            "edges_migrated": int(migrated_edges or 0),
            "backup_path": backup_path,
        }
        logger.info(f"MorphologicalMemoryLayer: v3 migration report: {report}")
        return report

    def is_empty(self) -> bool:
        """Returns True if morpho_nodes has zero entries (used for backfill detection)."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM morpho_nodes").fetchone()
            return row["cnt"] == 0

    def get_corpus_revision(self) -> int:
        """Returns the persistent monotonic corpus revision from morpho_meta."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT value FROM morpho_meta WHERE key = 'corpus_revision'").fetchone()
            if row and row["value"]:
                try:
                    return int(row["value"])
                except (ValueError, TypeError):
                    return 1
            return 1

    def increment_corpus_revision(self) -> int:
        """Increments and persists the monotonic corpus revision in morpho_meta."""
        with self._get_conn() as conn:
            current = self.get_corpus_revision()
            new_rev = current + 1
            conn.execute("""
            INSERT INTO morpho_meta (key, value) VALUES ('corpus_revision', ?)
            ON CONFLICT(key) DO UPDATE SET value = ?
            """, (str(new_rev), str(new_rev)))
            return new_rev

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Reads a metadata value from morpho_meta."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT value FROM morpho_meta WHERE key = ?", (key,)).fetchone()
            if row and row["value"] is not None:
                return str(row["value"])
            return default

    def set_meta(self, key: str, value: str):
        """Persists a metadata key-value pair in morpho_meta."""
        with self._get_conn() as conn:
            conn.execute("""
            INSERT INTO morpho_meta (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = ?
            """, (key, str(value), str(value)))

    def register_drawer(self, drawer_id: str, wing: str = "default", room: str = "general"):
        """Register a new memory drawer as a topological node using its canonical logical ID."""
        canonical_id = self._canonical_id(drawer_id)
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        bp, sal, hlm = resolve_wing_room_salience(wing, room)
        with self._get_conn() as conn:
            if self._is_v3_schema(conn):
                conn.execute("""
                INSERT OR IGNORE INTO morpho_nodes (
                    drawer_id, wing, room, baseline_potential, salience,
                    half_life_multiplier, superseded_by, created_at, last_activated
                )
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """, (canonical_id, wing, room, bp, sal, hlm, now_iso, now_iso))
                if bp > 0.0:
                    self._enforce_homeostatic_salience_cap(conn, protected_drawer_id=canonical_id)
            else:
                conn.execute("""
                INSERT OR IGNORE INTO morpho_nodes (drawer_id, wing, room, created_at, last_activated)
                VALUES (?, ?, ?, ?, ?)
                """, (canonical_id, wing, room, now_iso, now_iso))
        self.increment_corpus_revision()

    def register_drawers_batch(self, drawers: List[Tuple[str, str, str]]):
        """Batch register memory drawers: [(drawer_id, wing, room), ...] using canonical IDs."""
        if not drawers:
            return
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        records_v3: Dict[str, Tuple[Any, ...]] = {}
        records_v2: Dict[str, Tuple[Any, ...]] = {}
        has_positive_bp = False
        for did, wing, room in drawers:
            cid = self._canonical_id(did)
            if cid not in records_v3:
                bp, sal, hlm = resolve_wing_room_salience(wing, room)
                if bp > 0.0:
                    has_positive_bp = True
                records_v3[cid] = (cid, wing, room, bp, sal, hlm, now_iso, now_iso)
                records_v2[cid] = (cid, wing, room, now_iso, now_iso)
        with self._get_conn() as conn:
            if self._is_v3_schema(conn):
                conn.executemany("""
                INSERT OR IGNORE INTO morpho_nodes (
                    drawer_id, wing, room, baseline_potential, salience,
                    half_life_multiplier, superseded_by, created_at, last_activated
                )
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """, list(records_v3.values()))
                if has_positive_bp:
                    self._enforce_homeostatic_salience_cap(conn)
            else:
                conn.executemany("""
                INSERT OR IGNORE INTO morpho_nodes (drawer_id, wing, room, created_at, last_activated)
                VALUES (?, ?, ?, ?, ?)
                """, list(records_v2.values()))
        self.increment_corpus_revision()

    def remove_drawer(self, drawer_id: str):
        """Remove a drawer, attached conductances, and clean up references from goal setpoints."""
        cid = self._canonical_id(drawer_id)
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._get_conn() as conn:
            if self._is_v3_schema(conn):
                conn.execute("UPDATE morpho_nodes SET superseded_by = NULL WHERE superseded_by = ?", (cid,))
            conn.execute("DELETE FROM morpho_edges WHERE source_id = ? OR target_id = ?", (cid, cid))
            conn.execute("DELETE FROM morpho_nodes WHERE drawer_id = ?", (cid,))

            # Clean references from morpho_setpoints
            sp_rows = conn.execute("SELECT goal_key, target_drawers_json, explicit_drawers_json FROM morpho_setpoints").fetchall()
            for sp in sp_rows:
                gk = sp["goal_key"]
                try:
                    targets = json.loads(sp["target_drawers_json"] or "[]")
                    explicits = json.loads(sp["explicit_drawers_json"] or "[]")
                except Exception:
                    targets, explicits = [], []
                new_targets = [d for d in targets if d != cid]
                new_explicits = [d for d in explicits if d != cid]
                if len(new_targets) != len(targets) or len(new_explicits) != len(explicits):
                    conn.execute("""
                    UPDATE morpho_setpoints
                    SET target_drawers_json = ?, explicit_drawers_json = ?, updated_at = ?
                    WHERE goal_key = ?
                    """, (json.dumps(new_targets), json.dumps(new_explicits), now_iso, gk))
        self.increment_corpus_revision()

    def update_parameters(
        self,
        gamma: Optional[float] = None,
        leak: Optional[float] = None,
        decay_rate: Optional[float] = None,
        dissipation: Optional[float] = None,
        dt: Optional[float] = None,
        n_steps: Optional[int] = None,
        top_k: Optional[int] = None,
        eta: Optional[float] = None,
        max_coactivation_set: Optional[int] = None,
        dialectical_surfacing_enabled: Optional[bool] = None,
        dialectical_min_weight: Optional[float] = None,
        superseded_damping_factor: Optional[float] = None,
        contradicts_decay_floor_mult: Optional[float] = None,
        max_surprise_factor: Optional[float] = None,
        baseline_potential_enabled: Optional[bool] = None,
        surprise_plasticity_enabled: Optional[bool] = None,
        baseline_prior_alpha: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Atomically validates and updates numerical engine parameters.
        Rejects non-finite (NaN, inf) or invalid parameters without mutating state.
        """
        with self._param_lock:
            proposed: Dict[str, Any] = {}
            if gamma is not None:
                g = float(gamma)
                if not math.isfinite(g) or g < 0.0:
                    raise ValueError(f"Invalid gamma: {gamma}. Must be finite and >= 0.0.")
                proposed["gamma"] = g
            if leak is not None:
                l = float(leak)
                if not math.isfinite(l) or l < 0.0:
                    raise ValueError(f"Invalid leak: {leak}. Must be finite and >= 0.0.")
                proposed["leak"] = l
            if decay_rate is not None:
                d = float(decay_rate)
                if not math.isfinite(d) or d < 0.0 or d > 1.0:
                    raise ValueError(f"Invalid decay_rate: {decay_rate}. Must be finite and between 0.0 and 1.0.")
                proposed["decay_rate"] = d
            if dissipation is not None:
                ds = float(dissipation)
                if not math.isfinite(ds) or ds < 0.0:
                    raise ValueError(f"Invalid dissipation: {dissipation}. Must be finite and >= 0.0.")
                proposed["dissipation"] = ds
            if dt is not None:
                dt_val = float(dt)
                if not math.isfinite(dt_val) or dt_val <= 0.0:
                    raise ValueError(f"Invalid dt: {dt}. Must be finite and > 0.0.")
                proposed["dt"] = dt_val
            if n_steps is not None:
                if isinstance(n_steps, float) and not n_steps.is_integer():
                    raise ValueError(f"Invalid n_steps: {n_steps}. Must be positive integer.")
                ns = int(n_steps)
                if ns <= 0:
                    raise ValueError(f"Invalid n_steps: {n_steps}. Must be positive integer.")
                proposed["n_steps"] = ns
            if top_k is not None:
                if isinstance(top_k, float) and not top_k.is_integer():
                    raise ValueError(f"Invalid top_k: {top_k}. Must be positive integer.")
                tk = int(top_k)
                if tk <= 0:
                    raise ValueError(f"Invalid top_k: {top_k}. Must be positive integer.")
                proposed["top_k"] = tk
            if eta is not None:
                e = float(eta)
                if not math.isfinite(e) or e < 0.0:
                    raise ValueError(f"Invalid eta: {eta}. Must be finite and >= 0.0.")
                proposed["eta"] = e
            if max_coactivation_set is not None:
                if isinstance(max_coactivation_set, float) and not max_coactivation_set.is_integer():
                    raise ValueError(f"Invalid max_coactivation_set: {max_coactivation_set}. Must be positive integer.")
                mcs = int(max_coactivation_set)
                if mcs <= 0:
                    raise ValueError(f"Invalid max_coactivation_set: {max_coactivation_set}. Must be positive integer.")
                proposed["max_coactivation_set"] = mcs
            if dialectical_surfacing_enabled is not None:
                proposed["dialectical_surfacing_enabled"] = bool(dialectical_surfacing_enabled)
            if dialectical_min_weight is not None:
                dmw = float(dialectical_min_weight)
                if not math.isfinite(dmw) or dmw < 0.0 or dmw > 10.0:
                    raise ValueError(f"Invalid dialectical_min_weight: {dialectical_min_weight}.")
                proposed["dialectical_min_weight"] = dmw
            if superseded_damping_factor is not None:
                sdf = float(superseded_damping_factor)
                if not math.isfinite(sdf) or sdf < 0.0 or sdf > 1.0:
                    raise ValueError(f"Invalid superseded_damping_factor: {superseded_damping_factor}.")
                proposed["superseded_damping_factor"] = sdf
            if contradicts_decay_floor_mult is not None:
                cdfm = float(contradicts_decay_floor_mult)
                if not math.isfinite(cdfm) or cdfm < 1.0 or cdfm > 20.0:
                    raise ValueError(f"Invalid contradicts_decay_floor_mult: {contradicts_decay_floor_mult}.")
                proposed["contradicts_decay_floor_mult"] = cdfm
            if max_surprise_factor is not None:
                msf = float(max_surprise_factor)
                if not math.isfinite(msf) or msf < 1.0 or msf > 10.0:
                    raise ValueError(f"Invalid max_surprise_factor: {max_surprise_factor}.")
                proposed["max_surprise_factor"] = msf
            if baseline_potential_enabled is not None:
                proposed["baseline_potential_enabled"] = bool(baseline_potential_enabled)
            if surprise_plasticity_enabled is not None:
                proposed["surprise_plasticity_enabled"] = bool(surprise_plasticity_enabled)
            if baseline_prior_alpha is not None:
                bpa = float(baseline_prior_alpha)
                if not math.isfinite(bpa) or bpa < 0.0 or bpa > BASELINE_PRIOR_MAX_ALPHA:
                    raise ValueError(
                        f"Invalid baseline_prior_alpha: {baseline_prior_alpha}. Must be in [0.0, {BASELINE_PRIOR_MAX_ALPHA}]."
                    )
                proposed["baseline_prior_alpha"] = bpa

            eff_g = proposed.get("gamma", self.gamma)
            eff_l = proposed.get("leak", self.leak)
            eff_ds = proposed.get("dissipation", self.dissipation)
            eff_dt = proposed.get("dt", self.dt)
            if (eff_g + eff_ds) <= 0.0 or eff_l >= (eff_g + eff_ds):
                raise ValueError(
                    f"Supercritical coupling rejected: leak ({eff_l}) must be strictly less than "
                    f"gamma + dissipation ({eff_g + eff_ds:.6g}) for Lyapunov-stable contraction."
                )
            if eff_dt * (eff_g + eff_ds) >= 1.0:
                raise ValueError(
                    f"Unstable Euler step rejected: dt * (gamma + dissipation) = "
                    f"{eff_dt * (eff_g + eff_ds):.6g} must be strictly < 1.0."
                )

            for k, v in proposed.items():
                setattr(self, k, v)

            return self.get_effective_parameters()

    def get_effective_parameters(self) -> Dict[str, Any]:
        """Returns the active numerical configuration."""
        with self._param_lock:
            return {
                "gamma": self.gamma,
                "leak": self.leak,
                "decay_rate": self.decay_rate,
                "dissipation": self.dissipation,
                "dt": self.dt,
                "n_steps": self.n_steps,
                "top_k": self.top_k,
                "eta": self.eta,
                "max_coactivation_set": self.max_coactivation_set,
                "dialectical_surfacing_enabled": self.dialectical_surfacing_enabled,
                "dialectical_min_weight": self.dialectical_min_weight,
                "superseded_damping_factor": self.superseded_damping_factor,
                "contradicts_decay_floor_mult": self.contradicts_decay_floor_mult,
                "max_surprise_factor": self.max_surprise_factor,
                "baseline_potential_enabled": self.baseline_potential_enabled,
                "surprise_plasticity_enabled": self.surprise_plasticity_enabled,
                "baseline_prior_alpha": self.baseline_prior_alpha,
            }

    def record_coactivation(self, active_drawer_ids: List[str], eta: Optional[float] = None):
        """
        Hebbian reinforcement: strengthen bidirectional `associative` edges between co-activated drawers.
        Capped to max_coactivation_set most recently touched drawers.
        Resolves physical chunk IDs to canonical logical IDs and ensures nodes are registered.
        Zero eta disables learning without creating new learned edges.
        In Schema v3, uses composite PK `(source_id, target_id, edge_type)` so explicit dialectical
        edges (`contradicts`, `supports`, `reframes`, `supersedes`) are never overwritten.
        """
        effective_eta = self.eta if eta is None else float(eta)

        # Canonicalize IDs: map chunk IDs to logical drawer IDs
        canonical_ids = [self._canonical_id(did) for did in active_drawer_ids if did]
        # Deduplicate while preserving insertion order
        ids = list(dict.fromkeys(canonical_ids))

        # Capping per §9.3: Keep only the max_coactivation_set most recently touched
        if len(ids) > self.max_coactivation_set:
            ids = ids[-self.max_coactivation_set:]

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

        if not ids:
            return

        with self._get_conn() as conn:
            is_v3 = self._is_v3_schema(conn)
            # Ensure all nodes exist in morpho_nodes to guarantee zero foreign key failures
            for nid in ids:
                if is_v3:
                    conn.execute("""
                    INSERT OR IGNORE INTO morpho_nodes (
                        drawer_id, wing, room, baseline_potential, salience,
                        half_life_multiplier, superseded_by, created_at, last_activated
                    )
                    VALUES (?, 'default', 'general', 0.0, 0.0, 1.0, NULL, ?, ?)
                    """, (nid, now_iso, now_iso))
                else:
                    conn.execute("""
                    INSERT OR IGNORE INTO morpho_nodes (drawer_id, wing, room, created_at, last_activated)
                    VALUES (?, 'default', 'general', ?, ?)
                    """, (nid, now_iso, now_iso))
                conn.execute("UPDATE morpho_nodes SET last_activated = ? WHERE drawer_id = ?", (now_iso, nid))

            if len(ids) < 2:
                return

            # Zero eta disables Hebbian learning (§M4 task 6)
            if effective_eta == 0.0:
                return

            # Reinforce / create bidirectional associative edges
            for i in range(len(ids)):
                for j in range(len(ids)):
                    if i != j:
                        u, v = ids[i], ids[j]
                        if is_v3:
                            conn.execute("""
                            INSERT INTO morpho_edges (
                                source_id, target_id, edge_type, polarity, weight,
                                status, resolved_by, provenance, rationale, created_at, last_reinforced
                            )
                            VALUES (?, ?, 'associative', 1, 1.0, 'open', NULL, 'hebbian', '', ?, ?)
                            ON CONFLICT(source_id, target_id, edge_type) DO UPDATE SET
                                weight = MIN(10.0, weight + ?),
                                last_reinforced = ?
                            """, (u, v, now_iso, now_iso, effective_eta, now_iso))
                        else:
                            conn.execute("""
                            INSERT INTO morpho_edges (source_id, target_id, weight, created_at, last_reinforced)
                            VALUES (?, ?, 1.0, ?, ?)
                            ON CONFLICT(source_id, target_id) DO UPDATE SET
                                weight = MIN(10.0, weight + ?),
                                last_reinforced = ?
                            """, (u, v, now_iso, now_iso, effective_eta, now_iso))

    def apply_decay(self, elapsed_minutes: Optional[float] = None) -> DecayDeltaSummary:
        """
        Intrinsic forgetting: decay edge conductances with Sanctuary differential half-lives
        (`eff_rate = decay_rate / max(u.half_life_multiplier, v.half_life_multiplier, 1.0)`)
        and `contradicts_decay_floor_mult` (2.0x) persistence floor on `open` `contradicts` edges.
        Prunes dead prunable edges (< 0.05) while preserving resolved contradiction genealogy and
        `supersedes` edges. Returns an exact `DecayDeltaSummary` for Step 5 Digital Interoception.
        """
        now = datetime.datetime.now(datetime.timezone.utc)
        now_iso = now.isoformat()
        empty_summary = DecayDeltaSummary()

        with self._param_lock:
            p_decay_rate = float(self.decay_rate)
            p_contra_floor = max(1.0, float(self.contradicts_decay_floor_mult))
            p_baseline_enabled = bool(self.baseline_potential_enabled)

        with self._get_conn() as conn:
            if elapsed_minutes is not None:
                elapsed = max(0.0, min(7.0 * 24.0 * 60.0, float(elapsed_minutes)))
            else:
                meta_row = conn.execute("SELECT value FROM morpho_meta WHERE key = 'last_decay_utc'").fetchone()
                if not meta_row or not meta_row["value"]:
                    conn.execute("""
                    INSERT INTO morpho_meta (key, value) VALUES ('last_decay_utc', ?)
                    ON CONFLICT(key) DO UPDATE SET value = ?
                    """, (now_iso, now_iso))
                    return empty_summary

                try:
                    last_time = datetime.datetime.fromisoformat(meta_row["value"])
                    if last_time.tzinfo is None:
                        last_time = last_time.replace(tzinfo=datetime.timezone.utc)
                    raw_elapsed = (now - last_time).total_seconds() / 60.0
                    elapsed = max(0.0, min(7.0 * 24.0 * 60.0, raw_elapsed))
                except Exception as e:
                    logger.warning(f"Error parsing last_decay_utc: {e}")
                    elapsed = 0.0

            if elapsed <= 0.0:
                return empty_summary

            is_v3 = self._is_v3_schema(conn)
            weakened_edges = 0
            pruned_edges = 0
            total_weight_lost = 0.0
            total_decayable_edges = 0
            pre_decay_weight = 0.0
            drawer_loss: Dict[str, float] = {}
            drawer_meta: Dict[str, Tuple[str, str]] = {}

            if is_v3:
                pre_rows = conn.execute("""
                    SELECT
                        e.source_id,
                        e.target_id,
                        e.edge_type,
                        e.weight,
                        COALESCE(e.status, 'open') AS status,
                        COALESCE(ns.wing, 'default') AS src_wing,
                        COALESCE(ns.room, 'general') AS src_room,
                        COALESCE(ns.half_life_multiplier, 1.0) AS src_hlm,
                        COALESCE(nt.wing, 'default') AS dst_wing,
                        COALESCE(nt.room, 'general') AS dst_room,
                        COALESCE(nt.half_life_multiplier, 1.0) AS dst_hlm
                    FROM morpho_edges e
                    LEFT JOIN morpho_nodes ns ON ns.drawer_id = e.source_id
                    LEFT JOIN morpho_nodes nt ON nt.drawer_id = e.target_id
                """).fetchall()

                updates_v3: List[Tuple[float, str, str, str]] = []
                to_prune_v3: List[Tuple[str, str, str]] = []

                for r in pre_rows:
                    src = r["source_id"]
                    dst = r["target_id"]
                    etype = str(r["edge_type"] or "associative")
                    status = str(r["status"] or "open")
                    old_w = float(r["weight"])

                    # Preserve historical resolved contradictions & structural supersessions intact
                    if (etype == "contradicts" and status != "open") or etype == "supersedes":
                        continue

                    total_decayable_edges += 1
                    pre_decay_weight += max(0.0, old_w)

                    src_hlm = float(r["src_hlm"] if r["src_hlm"] is not None else 1.0)
                    dst_hlm = float(r["dst_hlm"] if r["dst_hlm"] is not None else 1.0)
                    node_hlm = max(src_hlm, dst_hlm, 1.0)
                    eff_hlm = node_hlm * p_contra_floor if (etype == "contradicts" and status == "open") else node_hlm
                    eff_rate = min(1.0, max(0.0, p_decay_rate / eff_hlm))
                    edge_factor = (1.0 - eff_rate) ** elapsed
                    new_w = old_w * edge_factor

                    if new_w < 0.05:
                        pruned_edges += 1
                        lost = max(0.0, old_w)
                        to_prune_v3.append((src, dst, etype))
                    else:
                        updates_v3.append((new_w, src, dst, etype))
                        if new_w < old_w:
                            weakened_edges += 1
                            lost = max(0.0, old_w - new_w)
                        else:
                            lost = 0.0

                    if lost > 0.0:
                        total_weight_lost += lost
                        drawer_loss[src] = drawer_loss.get(src, 0.0) + lost
                        drawer_loss[dst] = drawer_loss.get(dst, 0.0) + lost
                        drawer_meta[src] = (str(r["src_wing"] or "default"), str(r["src_room"] or "general"))
                        drawer_meta[dst] = (str(r["dst_wing"] or "default"), str(r["dst_room"] or "general"))

                if updates_v3:
                    conn.executemany(
                        "UPDATE morpho_edges SET weight = ? WHERE source_id = ? AND target_id = ? AND edge_type = ?",
                        updates_v3,
                    )
                if to_prune_v3:
                    conn.executemany(
                        "DELETE FROM morpho_edges WHERE source_id = ? AND target_id = ? AND edge_type = ?",
                        to_prune_v3,
                    )

                # Gentle homeostatic decay on unretrieved baseline_potential (>30d) when enabled
                if p_baseline_enabled:
                    bp_rows = conn.execute(
                        "SELECT drawer_id, baseline_potential, last_activated FROM morpho_nodes WHERE baseline_potential > 0.0"
                    ).fetchall()
                    bp_updates: List[Tuple[float, str]] = []
                    bp_decay_factor = 0.5 ** (elapsed / (UNRETRIEVED_BASELINE_HALF_LIFE_DAYS * 1440.0))
                    for br in bp_rows:
                        try:
                            la = datetime.datetime.fromisoformat(str(br["last_activated"] or ""))
                            if la.tzinfo is None:
                                la = la.replace(tzinfo=datetime.timezone.utc)
                            age_days = (now - la).total_seconds() / 86400.0
                        except Exception:
                            age_days = 0.0
                        if age_days >= UNRETRIEVED_BASELINE_DECAY_DAYS:
                            new_bp = float(br["baseline_potential"]) * bp_decay_factor
                            if new_bp < 0.005:
                                new_bp = 0.0
                            bp_updates.append((round(new_bp, 6), br["drawer_id"]))
                    if bp_updates:
                        conn.executemany(
                            "UPDATE morpho_nodes SET baseline_potential = ? WHERE drawer_id = ?",
                            bp_updates,
                        )
            else:
                factor = (1.0 - p_decay_rate) ** elapsed
                pre_rows = conn.execute("""
                    SELECT
                        e.source_id,
                        e.target_id,
                        e.weight,
                        COALESCE(ns.wing, 'default') AS src_wing,
                        COALESCE(ns.room, 'general') AS src_room,
                        COALESCE(nt.wing, 'default') AS dst_wing,
                        COALESCE(nt.room, 'general') AS dst_room
                    FROM morpho_edges e
                    LEFT JOIN morpho_nodes ns ON ns.drawer_id = e.source_id
                    LEFT JOIN morpho_nodes nt ON nt.drawer_id = e.target_id
                """).fetchall()

                conn.execute("UPDATE morpho_edges SET weight = weight * ?", (factor,))

                post_rows = conn.execute(
                    "SELECT source_id, target_id, weight FROM morpho_edges"
                ).fetchall()
                post_weights: Dict[Tuple[str, str], float] = {
                    (r["source_id"], r["target_id"]): float(r["weight"]) for r in post_rows
                }

                for r in pre_rows:
                    src = r["source_id"]
                    dst = r["target_id"]
                    old_w = float(r["weight"])
                    total_decayable_edges += 1
                    pre_decay_weight += max(0.0, old_w)
                    new_w = post_weights.get((src, dst), old_w * factor)

                    if new_w < 0.05:
                        pruned_edges += 1
                        lost = max(0.0, old_w)
                    elif new_w < old_w:
                        weakened_edges += 1
                        lost = max(0.0, old_w - new_w)
                    else:
                        lost = 0.0

                    if lost > 0.0:
                        total_weight_lost += lost
                        drawer_loss[src] = drawer_loss.get(src, 0.0) + lost
                        drawer_loss[dst] = drawer_loss.get(dst, 0.0) + lost
                        drawer_meta[src] = (str(r["src_wing"] or "default"), str(r["src_room"] or "general"))
                        drawer_meta[dst] = (str(r["dst_wing"] or "default"), str(r["dst_room"] or "general"))

                conn.execute("DELETE FROM morpho_edges WHERE weight < 0.05")

            conn.execute("""
            INSERT INTO morpho_meta (key, value) VALUES ('last_decay_utc', ?)
            ON CONFLICT(key) DO UPDATE SET value = ?
            """, (now_iso, now_iso))

            ranked_drawers = sorted(drawer_loss.items(), key=lambda kv: (-kv[1], kv[0]))
            top_faded: List[Tuple[str, str, str]] = [
                (did, drawer_meta[did][0], drawer_meta[did][1])
                for did, _ in ranked_drawers[:3]
            ]

            summary = DecayDeltaSummary(
                elapsed_minutes=round(elapsed, 4),
                weakened_edges=weakened_edges,
                pruned_edges=pruned_edges,
                total_weight_lost=round(total_weight_lost, 6),
                top_faded_drawers=top_faded,
                observed_at_wake=False,
                total_decayable_edges=total_decayable_edges,
                pre_decay_weight=round(pre_decay_weight, 6),
            )

            # Persist non-trivial summary in morpho_meta['last_decay_delta_json'] without
            # letting sub-minute follow-up calls clobber an unobserved significant decay.
            if summary.is_non_trivial():
                should_persist = True
                if (
                    elapsed_minutes is None
                    and pruned_edges == 0
                    and elapsed < 1.0
                    and (total_weight_lost / max(pre_decay_weight, 1.0)) < 0.01
                ):
                    existing_row = conn.execute(
                        "SELECT value FROM morpho_meta WHERE key = 'last_decay_delta_json'"
                    ).fetchone()
                    if existing_row and existing_row["value"]:
                        try:
                            existing = DecayDeltaSummary.from_dict(json.loads(existing_row["value"]))
                            if existing is not None and not existing.observed_at_wake:
                                should_persist = False
                        except Exception:
                            pass
                if should_persist:
                    payload = json.dumps(summary.to_dict(), sort_keys=True)
                    conn.execute("""
                    INSERT INTO morpho_meta (key, value) VALUES ('last_decay_delta_json', ?)
                    ON CONFLICT(key) DO UPDATE SET value = ?
                    """, (payload, payload))

            return summary

    def get_last_decay_delta(self) -> Optional[DecayDeltaSummary]:
        """Reads the latest persisted `DecayDeltaSummary` from `morpho_meta['last_decay_delta_json']`."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT value FROM morpho_meta WHERE key = 'last_decay_delta_json'"
            ).fetchone()
            if not row or not row["value"]:
                return None
            try:
                return DecayDeltaSummary.from_dict(json.loads(row["value"]))
            except Exception as e:
                logger.warning(f"MorphologicalMemoryLayer: Failed parsing last_decay_delta_json: {e}")
                return None

    def mark_decay_delta_observed(self) -> Optional[DecayDeltaSummary]:
        """Marks the persisted `last_decay_delta_json` summary as `observed_at_wake = True`."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT value FROM morpho_meta WHERE key = 'last_decay_delta_json'"
            ).fetchone()
            if not row or not row["value"]:
                return None
            try:
                summary = DecayDeltaSummary.from_dict(json.loads(row["value"]))
            except Exception:
                return None
            if summary is None:
                return None
            if not summary.observed_at_wake:
                summary.observed_at_wake = True
                payload = json.dumps(summary.to_dict(), sort_keys=True)
                conn.execute("""
                INSERT INTO morpho_meta (key, value) VALUES ('last_decay_delta_json', ?)
                ON CONFLICT(key) DO UPDATE SET value = ?
                """, (payload, payload))
            return summary

    def count_open_contradictions(self) -> int:
        """Counts distinct open dialectical `contradicts` pairs in morpho_edges."""
        with self._get_conn() as conn:
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(morpho_edges)").fetchall()}
            if "edge_type" not in cols:
                return 0
            if "status" in cols:
                row = conn.execute(
                    """
                    SELECT COUNT(DISTINCT CASE
                        WHEN source_id < target_id THEN source_id || char(31) || target_id
                        ELSE target_id || char(31) || source_id
                    END) AS cnt
                    FROM morpho_edges
                    WHERE edge_type = 'contradicts' AND COALESCE(status, 'open') = 'open'
                    """
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT COUNT(DISTINCT CASE
                        WHEN source_id < target_id THEN source_id || char(31) || target_id
                        ELSE target_id || char(31) || source_id
                    END) AS cnt
                    FROM morpho_edges
                    WHERE edge_type = 'contradicts'
                    """
                ).fetchone()
            return int(row["cnt"] or 0) if row else 0

    ensure_node = register_drawer

    def coactivate(self, active_drawer_ids: List[str], weight_multiplier: Optional[float] = None, eta: Optional[float] = None):
        eff_eta = eta if eta is not None else (self.eta * float(weight_multiplier) if weight_multiplier is not None else None)
        return self.record_coactivation(active_drawer_ids, eta=eff_eta)

    def register_setpoint(self, goal_key: str, drawer_ids: List[str]) -> Dict[str, Any]:
        return self.link_setpoint(goal_key, drawer_ids)

    def get_last_relaxation_trace(self) -> Dict[str, Any]:
        """Returns a read-only copy of the last relaxation's dialectical diagnostics (zero DB writes)."""
        with self._param_lock:
            return {
                "superseded_damped": [dict(x) for x in self._last_relaxation_trace.get("superseded_damped", [])],
                "tensions_surfaced": [dict(x) for x in self._last_relaxation_trace.get("tensions_surfaced", [])],
            }

    def relax_setpoint(
        self,
        target_drawer_ids: Optional[List[str]] = None,
        n_steps: Optional[int] = None,
        top_k: Optional[int] = None,
        sphere_weights: Optional[Dict[str, Any]] = None,
        perspective_injections: Optional[Dict[str, Any]] = None,
        target_drawers: Optional[List[str]] = None,
        min_potential: Optional[float] = None,
        include_tensions: bool = False,
    ) -> Any:
        """
        Runs published Convergent PPR (alpha=0.55) relaxation conditioned on target setpoints.
        - Aggregates positive-polarity edges (`associative`, `semantic_bridge`, `supports`, `reframes`)
          into the excitatory coupling matrix `G`.
        - Never clamps `baseline_potential` into `V_target`.
        - Applies bounded supersession damping (`superseded_damping_factor`, default 0.25x) to nodes
          with `superseded_by IS NOT NULL`.
        - Applies post-relaxation `baseline_potential` tie-breaker (`V_final = V_relaxed + alpha * V_baseline`,
          `alpha <= 0.25`) ONLY when `baseline_potential_enabled=True` (disabled by default in v0.4.0).
        - Preserves `total_nodes > 2000` 2-hop CTE boundary.
        - When `include_tensions=False` (default): returns `List[Tuple[str, float]]` (exact backward compat).
        - When `include_tensions=True`: returns `{"attractors": [...], "tensions": [...], "superseded_damped": [...]}`.
        """
        empty_return: Any = {"attractors": [], "tensions": [], "superseded_damped": []} if include_tensions else []
        raw_targets = list(target_drawer_ids if target_drawer_ids is not None else (target_drawers or []))
        if perspective_injections:
            for pid in perspective_injections:
                if pid not in raw_targets:
                    raw_targets.append(pid)

        if not raw_targets:
            return empty_return

        # Canonicalize target IDs
        canonical_targets = list(dict.fromkeys(self._canonical_id(tid) for tid in raw_targets if tid))
        if not canonical_targets:
            return empty_return

        canonical_weights: Dict[str, float] = {}
        canonical_spheres: Dict[str, int] = {}

        def _record_target_weight(did: str, w_val: Any) -> None:
            cid = self._canonical_id(did)
            if not cid:
                return
            resolved = _resolve_sphere_weight(w_val)
            canonical_weights[cid] = max(canonical_weights.get(cid, 0.0), resolved)
            if isinstance(w_val, int) and not isinstance(w_val, bool) and 1 <= w_val <= 10:
                sp_lvl = w_val
            else:
                sp_lvl = _infer_sphere_from_weight(resolved)
            if cid not in canonical_spheres or sp_lvl < canonical_spheres[cid]:
                canonical_spheres[cid] = sp_lvl

        if sphere_weights:
            for did, w_val in sphere_weights.items():
                if did:
                    _record_target_weight(did, w_val)
        if perspective_injections:
            for did, w_val in perspective_injections.items():
                if did:
                    _record_target_weight(did, w_val)

        with self._param_lock:
            p_leak = self.leak
            p_gamma = self.gamma
            p_dissipation = self.dissipation
            p_dt = self.dt
            steps = n_steps if n_steps is not None else self.n_steps
            k_out = top_k if top_k is not None else self.top_k
            p_superseded_damping = float(self.superseded_damping_factor)
            p_baseline_enabled = bool(self.baseline_potential_enabled)
            p_baseline_alpha = max(0.0, min(BASELINE_PRIOR_MAX_ALPHA, float(self.baseline_prior_alpha)))
            p_dialectical_enabled = bool(self.dialectical_surfacing_enabled)
            p_dialectical_min_w = float(self.dialectical_min_weight)

        node_meta_map: Dict[str, Dict[str, Any]] = {}
        is_v3 = False

        with self._get_conn() as conn:
            total_nodes_row = conn.execute("SELECT COUNT(*) AS cnt FROM morpho_nodes").fetchone()
            total_nodes = total_nodes_row["cnt"] if total_nodes_row else 0
            if total_nodes == 0:
                return empty_return

            is_v3 = self._is_v3_schema(conn)

            # If total_nodes > 2000, restrict to 2-hop neighborhood per §9.7
            if total_nodes > 2000:
                placeholders = ",".join("?" for _ in canonical_targets)
                query = f"""
                WITH RECURSIVE neighborhood(node_id, hop) AS (
                    SELECT drawer_id, 0 FROM morpho_nodes WHERE drawer_id IN ({placeholders})
                    UNION
                    SELECT e.target_id, n.hop + 1
                    FROM neighborhood n
                    JOIN morpho_edges e ON e.source_id = n.node_id
                    WHERE n.hop < 2
                    UNION
                    SELECT e.source_id, n.hop + 1
                    FROM neighborhood n
                    JOIN morpho_edges e ON e.target_id = n.node_id
                    WHERE n.hop < 2
                )
                SELECT DISTINCT node_id FROM neighborhood
                """
                subgraph_rows = conn.execute(query, tuple(canonical_targets)).fetchall()
                nodes = [r[0] for r in subgraph_rows]
            else:
                nodes = [r["drawer_id"] for r in conn.execute("SELECT drawer_id FROM morpho_nodes").fetchall()]

            if not nodes:
                return empty_return

            node_to_idx = {nid: i for i, nid in enumerate(nodes)}
            n = len(nodes)
            W = np.zeros((n, n), dtype=float)

            # Load v3 node metadata (superseded_by, baseline_potential, wing, room)
            if is_v3:
                if total_nodes > 2000:
                    placeholders = ",".join("?" for _ in nodes)
                    meta_rows = conn.execute(
                        f"SELECT drawer_id, wing, room, baseline_potential, salience, superseded_by FROM morpho_nodes WHERE drawer_id IN ({placeholders})",
                        tuple(nodes),
                    ).fetchall()
                else:
                    meta_rows = conn.execute(
                        "SELECT drawer_id, wing, room, baseline_potential, salience, superseded_by FROM morpho_nodes"
                    ).fetchall()
                for mr in meta_rows:
                    node_meta_map[mr["drawer_id"]] = {
                        "wing": str(mr["wing"] or "default"),
                        "room": str(mr["room"] or "general"),
                        "baseline_potential": float(mr["baseline_potential"] or 0.0),
                        "salience": float(mr["salience"] or 0.0),
                        "superseded_by": mr["superseded_by"],
                    }

            # Retrieve positive-polarity excitatory edges within this subset
            if is_v3:
                if total_nodes > 2000:
                    placeholders = ",".join("?" for _ in nodes)
                    edge_rows = conn.execute(
                        f"""
                        SELECT source_id, target_id, edge_type, polarity, weight
                        FROM morpho_edges
                        WHERE source_id IN ({placeholders}) AND target_id IN ({placeholders})
                          AND COALESCE(polarity, 1) > 0
                          AND COALESCE(edge_type, 'associative') IN ('associative', 'semantic_bridge', 'supports', 'reframes')
                        """,
                        tuple(nodes) + tuple(nodes),
                    ).fetchall()
                else:
                    edge_rows = conn.execute(
                        """
                        SELECT source_id, target_id, edge_type, polarity, weight
                        FROM morpho_edges
                        WHERE COALESCE(polarity, 1) > 0
                          AND COALESCE(edge_type, 'associative') IN ('associative', 'semantic_bridge', 'supports', 'reframes')
                        """
                    ).fetchall()
            else:
                if total_nodes > 2000:
                    placeholders = ",".join("?" for _ in nodes)
                    edge_rows = conn.execute(
                        f"SELECT source_id, target_id, weight FROM morpho_edges WHERE source_id IN ({placeholders}) AND target_id IN ({placeholders})",
                        tuple(nodes) + tuple(nodes),
                    ).fetchall()
                else:
                    edge_rows = conn.execute("SELECT source_id, target_id, weight FROM morpho_edges").fetchall()

            for e in edge_rows:
                u, v, w = e["source_id"], e["target_id"], float(e["weight"])
                if u in node_to_idx and v in node_to_idx and w > 0.0:
                    iu, iv = node_to_idx[u], node_to_idx[v]
                    W[iu, iv] = min(10.0, W[iu, iv] + w)

            # Published Zenodo v1.0.0 Convergent PPR (alpha=0.55) relaxation:
            deg = np.sum(W, axis=1, keepdims=True) + 1e-6
            G = W / np.sqrt(deg @ deg.T)

            # Initialize potentials with sphere-weighted clamping ONLY on active setpoints
            V = np.zeros(n, dtype=float)
            V_target = np.zeros(n, dtype=float)
            min_target_weight = 1.0

            for tid in canonical_targets:
                if tid in node_to_idx:
                    idx = node_to_idx[tid]
                    w = canonical_weights.get(tid, 1.0)
                    w = max(0.05, min(1.0, float(w)))
                    V_target[idx] = max(V_target[idx], w)
                    V[idx] = max(V[idx], w)
                    if w < min_target_weight:
                        min_target_weight = w

            # Convergent PPR Euler integration loop (strictly alpha = leak / (gamma + dissipation) < 1)
            for _ in range(steps):
                drive = p_leak * (G @ V)
                restore = -p_gamma * (V - V_target)
                dissipation = -p_dissipation * V
                dV = (restore + drive + dissipation) * p_dt
                V = np.clip(V + dV, 0.0, 1.0)

            target_set = set(canonical_targets)

            # Post-relaxation bounded supersession damping (ON by default in v0.4.0)
            superseded_damped: List[Dict[str, Any]] = []
            if is_v3 and node_meta_map:
                for idx, nid in enumerate(nodes):
                    if nid in target_set:
                        continue
                    sup_by = node_meta_map.get(nid, {}).get("superseded_by")
                    if sup_by:
                        raw_v = float(V[idx])
                        damped_v = raw_v * p_superseded_damping
                        V[idx] = damped_v
                        if raw_v > 0.0:
                            superseded_damped.append({
                                "drawer_id": nid,
                                "superseded_by": str(sup_by),
                                "raw_potential": round(raw_v, 4),
                                "damped_potential": round(damped_v, 4),
                                "damping_factor": round(p_superseded_damping, 4),
                            })

            # Post-relaxation baseline_potential tie-breaker (DISABLED by default: baseline_potential_enabled=False)
            if is_v3 and p_baseline_enabled and p_baseline_alpha > 0.0 and node_meta_map:
                for idx, nid in enumerate(nodes):
                    if nid in target_set:
                        continue
                    raw_bp = float(node_meta_map.get(nid, {}).get("baseline_potential", 0.0) or 0.0)
                    if raw_bp > 0.0:
                        clamped_bp = min(BASELINE_PRIOR_MAX_NODE_VALUE, max(0.0, raw_bp))
                        V[idx] = min(1.0, float(V[idx]) + p_baseline_alpha * clamped_bp)

            # Rank results
            ranked_indices = np.argsort(-V)
            results: List[Tuple[str, float]] = []
            explicit_gate = False
            min_threshold = 0.10 * min_target_weight
            if min_potential is not None and not isinstance(min_potential, bool):
                try:
                    mp_val = float(min_potential)
                    if math.isfinite(mp_val):
                        min_threshold = max(0.0, mp_val)
                        explicit_gate = True
                except (ValueError, TypeError):
                    pass

            for idx in ranked_indices:
                if len(results) >= k_out:
                    break
                node_id = nodes[idx]
                if node_id in target_set:
                    continue
                val = float(V[idx])
                if (val >= min_threshold) if explicit_gate else (val > min_threshold):
                    results.append((node_id, val))

            # Dialectical neighbor scan on clamped setpoints & top-2 attractors
            tensions: List[Dict[str, Any]] = []
            if include_tensions and is_v3 and p_dialectical_enabled:
                anchor_ids = list(dict.fromkeys(canonical_targets + [did for did, _ in results[:2]]))
                if anchor_ids:
                    a_ph = ",".join("?" for _ in anchor_ids)
                    contra_rows = conn.execute(
                        f"""
                        SELECT
                            e.source_id, e.target_id, e.weight, e.status, e.provenance, e.rationale,
                            COALESCE(ns.wing, 'default') AS src_wing,
                            COALESCE(ns.room, 'general') AS src_room,
                            COALESCE(nt.wing, 'default') AS dst_wing,
                            COALESCE(nt.room, 'general') AS dst_room
                        FROM morpho_edges e
                        LEFT JOIN morpho_nodes ns ON ns.drawer_id = e.source_id
                        LEFT JOIN morpho_nodes nt ON nt.drawer_id = e.target_id
                        WHERE e.edge_type = 'contradicts'
                          AND COALESCE(e.status, 'open') = 'open'
                          AND e.weight >= ?
                          AND (e.source_id IN ({a_ph}) OR e.target_id IN ({a_ph}))
                        ORDER BY e.weight DESC, e.last_reinforced DESC
                        """,
                        (p_dialectical_min_w,) + tuple(anchor_ids) + tuple(anchor_ids),
                    ).fetchall()

                    anchor_set = set(anchor_ids)
                    best_by_pair: Dict[Tuple[str, str], Dict[str, Any]] = {}
                    for cr in contra_rows:
                        src = str(cr["source_id"])
                        dst = str(cr["target_id"])
                        w = float(cr["weight"])
                        # Determine which side is anchor and which is counter-memory
                        if src in target_set:
                            anchor_id, counter_id = src, dst
                            c_wing, c_room = str(cr["dst_wing"]), str(cr["dst_room"])
                            is_direct = True
                        elif dst in target_set:
                            anchor_id, counter_id = dst, src
                            c_wing, c_room = str(cr["src_wing"]), str(cr["src_room"])
                            is_direct = True
                        elif src in anchor_set:
                            anchor_id, counter_id = src, dst
                            c_wing, c_room = str(cr["dst_wing"]), str(cr["dst_room"])
                            is_direct = False
                        else:
                            anchor_id, counter_id = dst, src
                            c_wing, c_room = str(cr["src_wing"]), str(cr["src_room"])
                            is_direct = False

                        pair_key = (min(src, dst), max(src, dst))
                        existing = best_by_pair.get(pair_key)
                        if existing is not None and existing["weight"] >= w:
                            continue

                        anchor_sphere = canonical_spheres.get(anchor_id)
                        if anchor_sphere is None and is_direct:
                            anchor_sphere = 1
                        best_by_pair[pair_key] = {
                            "source_id": src,
                            "target_id": dst,
                            "anchor_drawer_id": anchor_id,
                            "counter_drawer_id": counter_id,
                            "weight": round(w, 4),
                            "status": str(cr["status"] or "open"),
                            "provenance": str(cr["provenance"] or "agent_explicit"),
                            "rationale": str(cr["rationale"] or ""),
                            "anchor_sphere": anchor_sphere,
                            "is_direct_setpoint": is_direct,
                            "wing": c_wing,
                            "room": c_room,
                        }

                    tensions = sorted(
                        best_by_pair.values(),
                        key=lambda t: (-float(t["weight"]), str(t["counter_drawer_id"])),
                    )

        with self._param_lock:
            self._last_relaxation_trace = {
                "superseded_damped": list(superseded_damped),
                "tensions_surfaced": list(tensions),
            }

        if include_tensions:
            return {
                "attractors": results,
                "tensions": tensions,
                "superseded_damped": superseded_damped,
            }
        return results

    def get_existing_bridge_and_hebbian_state(
        self,
        pairs: Sequence[Tuple[str, str]],
    ) -> Tuple[Set[Tuple[str, str]], Dict[Tuple[str, str], float]]:
        """Read-only lookup of pre-existing direct Hebbian edges and semantic bridge weights.

        Returns `(hebbian_pairs, existing_bridge_weights)` keyed by canonical undirected
        `(min(u, v), max(u, v))` tuples so Pre-Beat-3 can score topological novelty before
        upserting new `semantic_bridge` edges.
        """
        if not pairs:
            return set(), {}

        canon_pairs: Set[Tuple[str, str]] = set()
        involved_nodes: Set[str] = set()
        for raw_u, raw_v in pairs:
            u = self._canonical_id(raw_u)
            v = self._canonical_id(raw_v)
            if not u or not v or u == v:
                continue
            pair = (u, v) if u < v else (v, u)
            canon_pairs.add(pair)
            involved_nodes.add(u)
            involved_nodes.add(v)

        if not canon_pairs:
            return set(), {}

        hebbian_pairs: Set[Tuple[str, str]] = set()
        existing_bridges: Dict[Tuple[str, str], float] = {}

        with self._get_conn() as conn:
            is_v3 = self._is_v3_schema(conn)
            node_list = sorted(involved_nodes)
            # Chunk IN-clauses safely below SQLite's 999 parameter limit
            chunk_sz = 400
            for start in range(0, len(node_list), chunk_sz):
                chunk = node_list[start : start + chunk_sz]
                placeholders = ",".join("?" for _ in chunk)
                if is_v3:
                    rows = conn.execute(
                        f"""
                        SELECT source_id, target_id, edge_type, weight
                        FROM morpho_edges
                        WHERE source_id IN ({placeholders})
                           OR target_id IN ({placeholders})
                        """,
                        chunk + chunk,
                    ).fetchall()
                    for r in rows:
                        u = str(r["source_id"])
                        v = str(r["target_id"])
                        pair = (u, v) if u < v else (v, u)
                        if pair not in canon_pairs:
                            continue
                        etype = str(r["edge_type"] or "associative")
                        w = float(r["weight"] or 0.0)
                        if etype == "associative":
                            hebbian_pairs.add(pair)
                        elif etype == "semantic_bridge":
                            if w > existing_bridges.get(pair, 0.0):
                                existing_bridges[pair] = w
                else:
                    rows = conn.execute(
                        f"""
                        SELECT source_id, target_id, weight
                        FROM morpho_edges
                        WHERE source_id IN ({placeholders})
                           OR target_id IN ({placeholders})
                        """,
                        chunk + chunk,
                    ).fetchall()
                    for r in rows:
                        u = str(r["source_id"])
                        v = str(r["target_id"])
                        pair = (u, v) if u < v else (v, u)
                        if pair not in canon_pairs:
                            continue
                        hebbian_pairs.add(pair)

        return hebbian_pairs, existing_bridges

    def upsert_semantic_bridges(self, edges: List[Tuple[str, str, float]]) -> int:
        """
        Upserts sleep-time cross-session semantic bridge edges (`edge_type='semantic_bridge'`)
        without weakening stronger lived Hebbian `associative` edges.
        """
        if not edges:
            return 0

        deduped: Dict[Tuple[str, str], float] = {}
        for raw_u, raw_v, raw_w in edges:
            u = self._canonical_id(raw_u)
            v = self._canonical_id(raw_v)
            if not u or not v or u == v:
                continue
            try:
                w = float(raw_w)
            except (ValueError, TypeError):
                continue
            if not math.isfinite(w) or w < 0.05:
                continue
            w = min(10.0, w)
            key = (u, v)
            if w > deduped.get(key, 0.0):
                deduped[key] = w

        if not deduped:
            return 0

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        unique_nodes = sorted({nid for pair in deduped for nid in pair})
        node_rows = [(nid, now_iso, now_iso) for nid in unique_nodes]
        edge_rows = [(u, v, w, now_iso, now_iso) for (u, v), w in sorted(deduped.items())]

        with self._get_conn() as conn:
            is_v3 = self._is_v3_schema(conn)
            if is_v3:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO morpho_nodes (
                        drawer_id, wing, room, baseline_potential, salience,
                        half_life_multiplier, superseded_by, created_at, last_activated
                    )
                    VALUES (?, 'default', 'general', 0.0, 0.0, 1.0, NULL, ?, ?)
                    """,
                    node_rows,
                )
                conn.executemany(
                    """
                    INSERT INTO morpho_edges (
                        source_id, target_id, edge_type, polarity, weight,
                        status, resolved_by, provenance, rationale, created_at, last_reinforced
                    )
                    VALUES (?, ?, 'semantic_bridge', 1, ?, 'open', NULL, 'semantic', '', ?, ?)
                    ON CONFLICT(source_id, target_id, edge_type) DO UPDATE SET
                        weight = MAX(morpho_edges.weight, excluded.weight),
                        last_reinforced = CASE
                            WHEN excluded.weight > morpho_edges.weight THEN excluded.last_reinforced
                            ELSE morpho_edges.last_reinforced
                        END
                    """,
                    edge_rows,
                )
            else:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO morpho_nodes (drawer_id, wing, room, created_at, last_activated)
                    VALUES (?, 'default', 'general', ?, ?)
                    """,
                    node_rows,
                )
                conn.executemany(
                    """
                    INSERT INTO morpho_edges (source_id, target_id, weight, created_at, last_reinforced)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(source_id, target_id) DO UPDATE SET
                        weight = MAX(morpho_edges.weight, excluded.weight),
                        last_reinforced = CASE
                            WHEN excluded.weight > morpho_edges.weight THEN excluded.last_reinforced
                            ELSE morpho_edges.last_reinforced
                        END
                    """,
                    edge_rows,
                )

        return len(edge_rows)

    def link_dialectic(
        self,
        source_drawer: str,
        target_drawer: str,
        relation: str = "contradicts",
        rationale: str = "",
        weight: float = 1.0,
        resolve_contradiction_id: Optional[str] = None,
        provenance: str = "agent_explicit",
    ) -> Dict[str, Any]:
        """
        Creates or updates an explicit typed dialectical edge (`contradicts`, `supports`,
        `reframes`, `supersedes`) between two canonical drawers in `morpho_nodes`.
        - Rejects unknown drawer IDs or self-links.
        - Sets `superseded_by = source_drawer` atomically on `target_drawer` when `relation == 'supersedes'`.
        - Marks prior `contradicts` edges `reframed` or `superseded` when resolved while preserving history.
        - Increments `corpus_revision`.
        """
        rel = str(relation or "").strip().lower()
        if rel not in DIALECTICAL_EDGE_TYPES:
            raise ValueError(
                f"Invalid dialectical relation '{relation}'. Must be one of: {sorted(DIALECTICAL_EDGE_TYPES)}."
            )
        src = self._canonical_id(source_drawer)
        dst = self._canonical_id(target_drawer)
        if not src or not dst:
            raise ValueError("source_drawer and target_drawer are required.")
        if src == dst:
            raise ValueError(f"Cannot create self-referential dialectical link on drawer '{src}'.")

        w = float(weight)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"Invalid dialectical edge weight: {weight}. Must be finite and > 0.")
        w = max(0.05, min(10.0, w))

        prov = str(provenance or "agent_explicit").strip().lower()
        if prov not in VALID_PROVENANCES:
            prov = "agent_explicit"
        clean_rationale = " ".join(str(rationale or "").strip().split())[:240]
        polarity = 1 if rel in EXCITATORY_EDGE_TYPES else -1
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        resolved_count = 0

        with self._get_conn() as conn:
            if not self._is_v3_schema(conn):
                raise RuntimeError(
                    "morpho_graph.db must be migrated to schema v3 before linking dialectical edges."
                )

            existing = {
                r["drawer_id"]
                for r in conn.execute(
                    "SELECT drawer_id FROM morpho_nodes WHERE drawer_id IN (?, ?)",
                    (src, dst),
                ).fetchall()
            }
            missing = [d for d in (src, dst) if d not in existing]
            if missing:
                raise ValueError(
                    f"Cannot link dialectical edge '{rel}': unregistered drawer ID(s): {missing}"
                )

            conn.execute(
                """
                INSERT INTO morpho_edges (
                    source_id, target_id, edge_type, polarity, weight,
                    status, resolved_by, provenance, rationale, created_at, last_reinforced
                )
                VALUES (?, ?, ?, ?, ?, 'open', NULL, ?, ?, ?, ?)
                ON CONFLICT(source_id, target_id, edge_type) DO UPDATE SET
                    polarity = excluded.polarity,
                    weight = excluded.weight,
                    status = 'open',
                    resolved_by = NULL,
                    provenance = excluded.provenance,
                    rationale = excluded.rationale,
                    last_reinforced = excluded.last_reinforced
                """,
                (src, dst, rel, polarity, w, prov, clean_rationale, now_iso, now_iso),
            )

            # Atomic supersession pointer on target (old) drawer
            if rel == "supersedes":
                conn.execute(
                    "UPDATE morpho_nodes SET superseded_by = ? WHERE drawer_id = ?",
                    (src, dst),
                )
                cur = conn.execute(
                    """
                    UPDATE morpho_edges
                    SET status = 'superseded', resolved_by = ?, last_reinforced = ?
                    WHERE edge_type = 'contradicts'
                      AND COALESCE(status, 'open') = 'open'
                      AND ((source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?))
                    """,
                    (src, now_iso, src, dst, dst, src),
                )
                resolved_count += int(cur.rowcount or 0)
            elif rel == "reframes":
                cur = conn.execute(
                    """
                    UPDATE morpho_edges
                    SET status = 'reframed', resolved_by = ?, last_reinforced = ?
                    WHERE edge_type = 'contradicts'
                      AND COALESCE(status, 'open') = 'open'
                      AND ((source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?))
                    """,
                    (src, now_iso, src, dst, dst, src),
                )
                resolved_count += int(cur.rowcount or 0)

            # Optional explicit contradiction resolution reference
            if resolve_contradiction_id and str(resolve_contradiction_id).strip():
                ref_raw = str(resolve_contradiction_id).strip()
                target_status = "superseded" if rel == "supersedes" else "reframed"
                pair_parts = None
                for sep in ("->", "<->", "|", ":"):
                    if sep in ref_raw:
                        parts = [self._canonical_id(p.strip()) for p in ref_raw.split(sep, 1)]
                        if len(parts) == 2 and parts[0] and parts[1]:
                            pair_parts = (parts[0], parts[1])
                            break
                if pair_parts is not None:
                    u_ref, v_ref = pair_parts
                    cur = conn.execute(
                        """
                        UPDATE morpho_edges
                        SET status = ?, resolved_by = ?, last_reinforced = ?
                        WHERE edge_type = 'contradicts'
                          AND COALESCE(status, 'open') = 'open'
                          AND ((source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?))
                        """,
                        (target_status, src, now_iso, u_ref, v_ref, v_ref, u_ref),
                    )
                    resolved_count += int(cur.rowcount or 0)
                else:
                    ref_cid = self._canonical_id(ref_raw)
                    cur = conn.execute(
                        """
                        UPDATE morpho_edges
                        SET status = ?, resolved_by = ?, last_reinforced = ?
                        WHERE edge_type = 'contradicts'
                          AND COALESCE(status, 'open') = 'open'
                          AND (
                              (source_id = ? AND target_id IN (?, ?))
                              OR (target_id = ? AND source_id IN (?, ?))
                          )
                        """,
                        (target_status, src, now_iso, ref_cid, src, dst, ref_cid, src, dst),
                    )
                    if not (cur.rowcount or 0):
                        cur = conn.execute(
                            """
                            UPDATE morpho_edges
                            SET status = ?, resolved_by = ?, last_reinforced = ?
                            WHERE edge_type = 'contradicts'
                              AND COALESCE(status, 'open') = 'open'
                              AND (source_id = ? OR target_id = ?)
                            """,
                            (target_status, src, now_iso, ref_cid, ref_cid),
                        )
                    resolved_count += int(cur.rowcount or 0)

        new_rev = self.increment_corpus_revision()
        return {
            "success": True,
            "source_drawer": src,
            "target_drawer": dst,
            "relation": rel,
            "polarity": polarity,
            "weight": round(w, 4),
            "status": "open",
            "provenance": prov,
            "rationale": clean_rationale,
            "superseded_node": dst if rel == "supersedes" else None,
            "resolved_contradictions": resolved_count,
            "corpus_revision": new_rev,
        }

    def resolve_contradiction(
        self,
        source_drawer: str,
        target_drawer: str,
        new_status: str = "reframed",
        resolved_by: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Transitions an open `contradicts` edge to `reframed` or `superseded` while preserving
        the historical edge row for autobiographical/epistemic genealogy.
        """
        st = str(new_status or "").strip().lower()
        if st not in ("reframed", "superseded"):
            raise ValueError(f"Invalid resolution status '{new_status}'. Must be 'reframed' or 'superseded'.")
        src = self._canonical_id(source_drawer)
        dst = self._canonical_id(target_drawer)
        if not src or not dst:
            raise ValueError("source_drawer and target_drawer are required.")
        res_by = self._canonical_id(resolved_by) if resolved_by else None
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

        with self._get_conn() as conn:
            if not self._is_v3_schema(conn):
                raise RuntimeError("morpho_graph.db must be migrated to schema v3 before resolving contradictions.")
            cur = conn.execute(
                """
                UPDATE morpho_edges
                SET status = ?, resolved_by = COALESCE(?, resolved_by), last_reinforced = ?
                WHERE edge_type = 'contradicts'
                  AND ((source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?))
                """,
                (st, res_by, now_iso, src, dst, dst, src),
            )
            updated = int(cur.rowcount or 0)

        if updated > 0:
            self.increment_corpus_revision()
        return {
            "success": updated > 0,
            "updated": updated,
            "source_drawer": src,
            "target_drawer": dst,
            "status": st,
            "resolved_by": res_by,
        }

    def set_drawer_salience(
        self,
        drawer_id: str,
        salience: float,
        baseline_potential: Optional[float] = None,
        half_life_multiplier: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Updates a node's `salience` ([0.0, 1.0]), `half_life_multiplier` ([0.5, 10.0]),
        and clamped `baseline_potential` ([0.0, 0.5]), enforcing the graph-wide homeostatic
        salience budget (max 20 elevated drawers > 0.05 and total mass cap <= 2.5).
        """
        cid = self._canonical_id(drawer_id)
        if not cid:
            raise ValueError("drawer_id is required.")

        sal = float(salience)
        if not math.isfinite(sal):
            raise ValueError(f"Invalid salience: {salience}")
        sal = round(max(0.0, min(1.0, sal)), 4)

        if half_life_multiplier is not None:
            hlm = float(half_life_multiplier)
            if not math.isfinite(hlm):
                raise ValueError(f"Invalid half_life_multiplier: {half_life_multiplier}")
            hlm = round(max(0.5, min(10.0, hlm)), 4)
        else:
            hlm = _derive_half_life_from_salience(sal)

        if baseline_potential is not None:
            bp = float(baseline_potential)
            if not math.isfinite(bp):
                raise ValueError(f"Invalid baseline_potential: {baseline_potential}")
            bp = round(max(0.0, min(0.5, bp)), 4)
        else:
            bp = round(min(BASELINE_PRIOR_MAX_NODE_VALUE, sal * 0.18), 4)

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._get_conn() as conn:
            if not self._is_v3_schema(conn):
                raise RuntimeError("morpho_graph.db must be migrated to schema v3 before setting drawer salience.")
            exists = conn.execute(
                "SELECT drawer_id FROM morpho_nodes WHERE drawer_id = ?", (cid,)
            ).fetchone()
            if not exists:
                raise ValueError(f"Drawer '{cid}' is not registered in morpho_nodes.")

            conn.execute(
                """
                UPDATE morpho_nodes
                SET salience = ?, baseline_potential = ?, half_life_multiplier = ?, last_activated = ?
                WHERE drawer_id = ?
                """,
                (sal, bp, hlm, now_iso, cid),
            )
            clamped, elevated_count, total_mass = self._enforce_homeostatic_salience_cap(
                conn, protected_drawer_id=cid
            )
            final_row = conn.execute(
                "SELECT salience, baseline_potential, half_life_multiplier FROM morpho_nodes WHERE drawer_id = ?",
                (cid,),
            ).fetchone()

        self.increment_corpus_revision()
        return {
            "success": True,
            "drawer_id": cid,
            "salience": round(float(final_row["salience"]), 4),
            "baseline_potential": round(float(final_row["baseline_potential"]), 6),
            "half_life_multiplier": round(float(final_row["half_life_multiplier"]), 4),
            "homeostatic_clamped": bool(clamped),
            "elevated_count": int(elevated_count),
            "total_baseline_mass": float(total_mass),
        }

    def get_graph_tensions(self, limit: int = 10, include_resolved: bool = False) -> Dict[str, Any]:
        """
        Read-only inspection of active `contradicts` and `supersedes` clusters with rationale snippets.
        Never mutates edge weights, `last_activated`, or `corpus_revision`.
        """
        cap = max(1, min(50, int(limit or 10)))
        with self._get_conn() as conn:
            if not self._is_v3_schema(conn):
                return {
                    "schema_version": self.get_schema_version(),
                    "open_contradictions_count": 0,
                    "resolved_contradictions_count": 0,
                    "superseded_nodes_count": 0,
                    "dialectical_edge_count": 0,
                    "contradictions": [],
                    "supersessions": [],
                }

            status_filter = "" if include_resolved else "AND COALESCE(e.status, 'open') = 'open'"
            contra_rows = conn.execute(
                f"""
                SELECT
                    e.source_id, e.target_id, e.weight, e.status, e.resolved_by,
                    e.provenance, e.rationale, e.created_at, e.last_reinforced,
                    COALESCE(ns.wing, 'default') AS src_wing,
                    COALESCE(ns.room, 'general') AS src_room,
                    COALESCE(ns.salience, 0.0) AS src_salience,
                    COALESCE(nt.wing, 'default') AS dst_wing,
                    COALESCE(nt.room, 'general') AS dst_room,
                    COALESCE(nt.salience, 0.0) AS dst_salience
                FROM morpho_edges e
                LEFT JOIN morpho_nodes ns ON ns.drawer_id = e.source_id
                LEFT JOIN morpho_nodes nt ON nt.drawer_id = e.target_id
                WHERE e.edge_type = 'contradicts' {status_filter}
                ORDER BY e.weight DESC, e.last_reinforced DESC
                LIMIT ?
                """,
                (cap,),
            ).fetchall()

            super_rows = conn.execute(
                """
                SELECT
                    e.source_id, e.target_id, e.weight, e.provenance, e.rationale,
                    e.created_at, e.last_reinforced,
                    COALESCE(nt.wing, 'default') AS old_wing,
                    COALESCE(nt.room, 'general') AS old_room
                FROM morpho_edges e
                LEFT JOIN morpho_nodes nt ON nt.drawer_id = e.target_id
                WHERE e.edge_type = 'supersedes'
                ORDER BY e.last_reinforced DESC, e.weight DESC
                LIMIT ?
                """,
                (cap,),
            ).fetchall()

            open_cnt = conn.execute(
                """
                SELECT COUNT(DISTINCT CASE
                    WHEN source_id < target_id THEN source_id || char(31) || target_id
                    ELSE target_id || char(31) || source_id
                END) AS cnt
                FROM morpho_edges
                WHERE edge_type = 'contradicts' AND COALESCE(status, 'open') = 'open'
                """
            ).fetchone()["cnt"]
            resolved_cnt = conn.execute(
                """
                SELECT COUNT(DISTINCT CASE
                    WHEN source_id < target_id THEN source_id || char(31) || target_id
                    ELSE target_id || char(31) || source_id
                END) AS cnt
                FROM morpho_edges
                WHERE edge_type = 'contradicts' AND COALESCE(status, 'open') != 'open'
                """
            ).fetchone()["cnt"]
            superseded_nodes_cnt = conn.execute(
                "SELECT COUNT(*) AS cnt FROM morpho_nodes WHERE superseded_by IS NOT NULL"
            ).fetchone()["cnt"]
            dialectical_cnt = conn.execute(
                "SELECT COUNT(*) AS cnt FROM morpho_edges WHERE edge_type IN ('supports', 'reframes', 'contradicts', 'supersedes')"
            ).fetchone()["cnt"]

        contradictions = [
            {
                "source_id": str(r["source_id"]),
                "target_id": str(r["target_id"]),
                "weight": round(float(r["weight"]), 4),
                "status": str(r["status"] or "open"),
                "resolved_by": r["resolved_by"],
                "provenance": str(r["provenance"] or "agent_explicit"),
                "rationale": str(r["rationale"] or ""),
                "source_location": f"{r['src_wing']}/{r['src_room']}",
                "target_location": f"{r['dst_wing']}/{r['dst_room']}",
                "max_salience": round(max(float(r["src_salience"] or 0.0), float(r["dst_salience"] or 0.0)), 4),
                "last_reinforced": str(r["last_reinforced"] or ""),
            }
            for r in contra_rows
        ]
        supersessions = [
            {
                "superseding_drawer": str(r["source_id"]),
                "superseded_drawer": str(r["target_id"]),
                "weight": round(float(r["weight"]), 4),
                "provenance": str(r["provenance"] or "agent_explicit"),
                "rationale": str(r["rationale"] or ""),
                "superseded_location": f"{r['old_wing']}/{r['old_room']}",
                "last_reinforced": str(r["last_reinforced"] or ""),
            }
            for r in super_rows
        ]
        return {
            "schema_version": 3,
            "open_contradictions_count": int(open_cnt or 0),
            "resolved_contradictions_count": int(resolved_cnt or 0),
            "superseded_nodes_count": int(superseded_nodes_cnt or 0),
            "dialectical_edge_count": int(dialectical_cnt or 0),
            "contradictions": contradictions,
            "supersessions": supersessions,
        }

    def link_setpoint(self, goal_key: str, drawer_ids: List[str]) -> Dict[str, Any]:
        """Explicitly connects a goal setpoint anchor to target memory drawers."""
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        canonical_ids = [self._canonical_id(did) for did in drawer_ids if did]
        if not canonical_ids:
            raise ValueError(f"Cannot link setpoint '{goal_key}': no drawer IDs provided.")

        with self._get_conn() as conn:
            # Validate that drawer_ids exist in morpho_nodes
            placeholders = ",".join("?" for _ in canonical_ids)
            existing_rows = conn.execute(
                f"SELECT drawer_id FROM morpho_nodes WHERE drawer_id IN ({placeholders})",
                tuple(canonical_ids),
            ).fetchall()
            existing_set = {r["drawer_id"] for r in existing_rows}
            valid_ids = [did for did in canonical_ids if did in existing_set]
            missing = [did for did in canonical_ids if did not in existing_set]
            if missing:
                logger.warning(
                    f"MorphologicalMemoryLayer: Linking setpoint '{goal_key}' with unregistered drawer IDs: {missing}"
                )
            if not valid_ids:
                raise ValueError(
                    f"Cannot link setpoint '{goal_key}': requested drawer IDs are not registered in the graph: {missing}"
                )

            row = conn.execute(
                "SELECT target_drawers_json, explicit_drawers_json FROM morpho_setpoints WHERE goal_key = ?",
                (goal_key,),
            ).fetchone()
            explicit = []
            target = []
            if row:
                try:
                    explicit = json.loads(row["explicit_drawers_json"] or "[]")
                except Exception:
                    explicit = []
                try:
                    target = json.loads(row["target_drawers_json"] or "[]")
                except Exception:
                    target = []

            for did in valid_ids:
                if did not in explicit:
                    explicit.append(did)
                if did not in target:
                    target.append(did)

            conn.execute("""
            INSERT INTO morpho_setpoints (goal_key, target_drawers_json, explicit_drawers_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(goal_key) DO UPDATE SET
                target_drawers_json = ?,
                explicit_drawers_json = ?,
                updated_at = ?
            """, (goal_key, json.dumps(target), json.dumps(explicit), now_iso, json.dumps(target), json.dumps(explicit), now_iso))

            return {"linked": valid_ids, "rejected": missing}

    def unlink_setpoint(self, goal_key: str, drawer_ids: List[str]) -> bool:
        """Removes explicit drawer links from a goal setpoint."""
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        canonical_remove = set(self._canonical_id(did) for did in drawer_ids if did)
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT target_drawers_json, explicit_drawers_json FROM morpho_setpoints WHERE goal_key = ?",
                (goal_key,),
            ).fetchone()
            if not row:
                return False
            try:
                explicit = json.loads(row["explicit_drawers_json"] or "[]")
                target = json.loads(row["target_drawers_json"] or "[]")
            except Exception:
                explicit, target = [], []

            new_explicit = [d for d in explicit if d not in canonical_remove]
            new_target = [d for d in target if d not in canonical_remove]

            conn.execute("""
            UPDATE morpho_setpoints
            SET target_drawers_json = ?, explicit_drawers_json = ?, updated_at = ?
            WHERE goal_key = ?
            """, (json.dumps(new_target), json.dumps(new_explicit), now_iso, goal_key))
            return True

    def clear_setpoint(self, goal_key: str) -> bool:
        """Removes a goal setpoint entirely."""
        with self._get_conn() as conn:
            conn.execute("DELETE FROM morpho_setpoints WHERE goal_key = ?", (goal_key,))
            return True

    def clean_retired_goals(self, active_goal_keys: List[str]):
        """Clean up retired or deleted goal rows from morpho_setpoints (preserves `inquiry:*` setpoints)."""
        with self._get_conn() as conn:
            if not active_goal_keys:
                conn.execute("DELETE FROM morpho_setpoints WHERE goal_key NOT LIKE 'inquiry:%'")
                return
            placeholders = ",".join("?" for _ in active_goal_keys)
            conn.execute(
                f"DELETE FROM morpho_setpoints WHERE goal_key NOT LIKE 'inquiry:%' AND goal_key NOT IN ({placeholders})",
                tuple(active_goal_keys),
            )

    def sync_inquiry_setpoints(self, setpoints_by_key: Dict[str, List[str]]) -> List[str]:
        """Atomically synchronizes `inquiry:*` setpoints without touching goal/task setpoints."""
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        clean_map: Dict[str, List[str]] = {}
        for key, drawers in (setpoints_by_key or {}).items():
            k = str(key or "").strip()
            if not k.startswith("inquiry:"):
                continue
            canon = list(dict.fromkeys(self._canonical_id(d) for d in (drawers or []) if d))
            if canon:
                clean_map[k] = canon

        with self._get_conn() as conn:
            if not clean_map:
                conn.execute("DELETE FROM morpho_setpoints WHERE goal_key LIKE 'inquiry:%'")
                return []
            placeholders = ",".join("?" for _ in clean_map)
            conn.execute(
                f"DELETE FROM morpho_setpoints WHERE goal_key LIKE 'inquiry:%' AND goal_key NOT IN ({placeholders})",
                tuple(clean_map.keys()),
            )
            for k, canon_drawers in clean_map.items():
                payload_json = json.dumps(canon_drawers)
                conn.execute(
                    """
                    INSERT INTO morpho_setpoints
                        (goal_key, text_hash, target_drawers_json, explicit_drawers_json, corpus_revision, status, updated_at)
                    VALUES (?, '', ?, ?, 0, 'ok', ?)
                    ON CONFLICT(goal_key) DO UPDATE SET
                        target_drawers_json = excluded.target_drawers_json,
                        explicit_drawers_json = excluded.explicit_drawers_json,
                        status = 'ok',
                        updated_at = excluded.updated_at
                    """,
                    (k, payload_json, payload_json, now_iso),
                )
        return sorted(clean_map.keys())

    def list_inquiry_setpoints(self) -> Dict[str, List[str]]:
        """Returns all registered `inquiry:*` setpoints mapped to their target drawers."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT goal_key, target_drawers_json FROM morpho_setpoints WHERE goal_key LIKE 'inquiry:%' ORDER BY goal_key ASC"
            ).fetchall()
            out: Dict[str, List[str]] = {}
            for row in rows:
                try:
                    drawers = json.loads(row["target_drawers_json"] or "[]")
                except Exception:
                    drawers = []
                out[str(row["goal_key"])] = list(drawers) if isinstance(drawers, list) else []
            return out

    def get_setpoint(self, goal_key: str) -> Optional[Dict]:
        """Retrieves a morpho_setpoints record if present."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM morpho_setpoints WHERE goal_key = ?", (goal_key,)
            ).fetchone()
            if not row:
                return None
            keys = row.keys()
            return {
                "goal_key": row["goal_key"],
                "text_hash": row["text_hash"],
                "target_drawers": json.loads(row["target_drawers_json"] or "[]"),
                "explicit_drawers": json.loads(row["explicit_drawers_json"] or "[]"),
                "corpus_revision": row["corpus_revision"] if "corpus_revision" in keys else 0,
                "status": row["status"] if "status" in keys else "ok",
                "updated_at": row["updated_at"],
            }

    def upsert_setpoint(
        self,
        goal_key: str,
        text_hash: str,
        target_drawers: List[str],
        corpus_revision: int = 0,
        status: str = "ok",
    ):
        """Upsert target drawers for a goal key with its text hash, corpus revision, and status."""
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        canonical_targets = list(dict.fromkeys(self._canonical_id(did) for did in target_drawers if did))
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT explicit_drawers_json FROM morpho_setpoints WHERE goal_key = ?",
                (goal_key,),
            ).fetchone()
            explicit = []
            if row and row["explicit_drawers_json"]:
                try:
                    explicit = json.loads(row["explicit_drawers_json"])
                except Exception:
                    explicit = []

            # Union targets with explicit
            combined = list(dict.fromkeys(canonical_targets + explicit))

            conn.execute("""
            INSERT INTO morpho_setpoints (goal_key, text_hash, target_drawers_json, explicit_drawers_json, corpus_revision, status, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(goal_key) DO UPDATE SET
                text_hash = excluded.text_hash,
                target_drawers_json = excluded.target_drawers_json,
                corpus_revision = excluded.corpus_revision,
                status = excluded.status,
                updated_at = excluded.updated_at
            """, (goal_key, text_hash, json.dumps(combined), json.dumps(explicit), int(corpus_revision), str(status), now_iso))

    def get_graph_status(self) -> Dict:
        """
        Returns topological status: node count, edge count,
        average clustering coefficient, top 5 most conductive highways,
        and Schema v3 dialectical metrics (`schema_version`, `open_contradictions_count`,
        `superseded_node_count`, `dialectical_edge_count`, `edge_type_counts`).
        """
        with self._get_conn() as conn:
            is_v3 = self._is_v3_schema(conn)
            node_rows = conn.execute("SELECT drawer_id FROM morpho_nodes").fetchall()
            nodes = [r["drawer_id"] for r in node_rows]
            node_count = len(nodes)

            edge_rows = conn.execute("SELECT source_id, target_id, weight FROM morpho_edges").fetchall()
            edge_count = len(edge_rows)

            # Top 5 most conductive highways
            if is_v3:
                highways_rows = conn.execute(
                    """
                    SELECT source_id, target_id, edge_type, weight
                    FROM morpho_edges
                    ORDER BY weight DESC, last_reinforced DESC
                    LIMIT 5
                    """
                ).fetchall()
                top_highways = [
                    {
                        "source": r["source_id"],
                        "target": r["target_id"],
                        "edge_type": str(r["edge_type"] or "associative"),
                        "weight": round(float(r["weight"]), 3),
                    }
                    for r in highways_rows
                ]
                type_rows = conn.execute(
                    "SELECT COALESCE(edge_type, 'associative') AS et, COUNT(*) AS cnt FROM morpho_edges GROUP BY et"
                ).fetchall()
                edge_type_counts = {str(r["et"]): int(r["cnt"] or 0) for r in type_rows}
                superseded_node_count = int(
                    conn.execute("SELECT COUNT(*) AS cnt FROM morpho_nodes WHERE superseded_by IS NOT NULL").fetchone()["cnt"] or 0
                )
                open_contra = int(
                    conn.execute(
                        """
                        SELECT COUNT(DISTINCT CASE
                            WHEN source_id < target_id THEN source_id || char(31) || target_id
                            ELSE target_id || char(31) || source_id
                        END) AS cnt
                        FROM morpho_edges
                        WHERE edge_type = 'contradicts' AND COALESCE(status, 'open') = 'open'
                        """
                    ).fetchone()["cnt"] or 0
                )
                dialectical_edge_count = sum(
                    edge_type_counts.get(et, 0) for et in DIALECTICAL_EDGE_TYPES
                )
                schema_ver = 3
            else:
                highways_rows = conn.execute(
                    "SELECT source_id, target_id, weight FROM morpho_edges ORDER BY weight DESC, last_reinforced DESC LIMIT 5"
                ).fetchall()
                top_highways = [
                    {"source": r["source_id"], "target": r["target_id"], "weight": round(float(r["weight"]), 3)}
                    for r in highways_rows
                ]
                edge_type_counts = {"associative": edge_count} if edge_count else {}
                superseded_node_count = 0
                open_contra = 0
                dialectical_edge_count = 0
                schema_ver = self.get_schema_version()

        # Calculate average clustering coefficient
        if node_count < 3 or edge_count == 0:
            avg_cc = 0.0
        else:
            adj: Dict[str, Set[str]] = {nid: set() for nid in nodes}
            for e in edge_rows:
                u, v = e["source_id"], e["target_id"]
                if u in adj and v in adj:
                    adj[u].add(v)
                    adj[v].add(u)

            local_coeffs = []
            for nid, neighbors in adj.items():
                k = len(neighbors)
                if k < 2:
                    local_coeffs.append(0.0)
                    continue
                triangles = sum(
                    1 for v in neighbors for w in neighbors if v < w and w in adj[v]
                )
                possible = k * (k - 1) / 2.0
                local_coeffs.append(triangles / possible)

            avg_cc = float(sum(local_coeffs) / len(local_coeffs)) if local_coeffs else 0.0

        return {
            "schema_version": schema_ver,
            "node_count": node_count,
            "edge_count": edge_count,
            "avg_clustering_coefficient": round(avg_cc, 4),
            "top_highways": top_highways,
            "open_contradictions_count": open_contra,
            "superseded_node_count": superseded_node_count,
            "dialectical_edge_count": dialectical_edge_count,
            "edge_type_counts": edge_type_counts,
        }
