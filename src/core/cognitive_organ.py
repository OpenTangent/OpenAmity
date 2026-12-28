"""Pillar 7 ("Mind Organs") Kernel API, Capability-Scoped OrganRuntime & CognitiveOrganHost.

Open Amity v0.4.0 Step 04a:
- `OrganContext` (frozen) & `OrganOutput` data contracts.
- `CognitiveOrgan(ABC)` base class and five typed Pillar 7 sub-interfaces:
  1. `InteroceptionProvider`
  2. `MemoryLens`
  3. `ConsolidationBeat`
  4. `DeliberationProtocol`
  5. `CognitivePlaybookProvider`
- Capability-scoped `OrganRuntime` facade: Tier 1/2 Mind Organs NEVER receive a raw
  `AmityOrchestrator` reference; every privileged call is checked against the
  intersection of validated `required_capabilities` and the host agent's ceiling.
- `CognitiveOrganHost`:
  * Resolves Pillar 7 `cognitive_organs` across `Tier 2 > Tier 1 > Tier 0` via `EngramManager`.
  * Enforces strict per-hook timeout (`500 ms` interactive / `2000 ms` on `contemplate`)
    and `try/except` cooperative-fault isolation.
  * Tracks `consecutive_faults` in `engram_state.json` via `atomic_json_write()` inside
    `state_barrier()`; after 3 consecutive faults on a Tier 2 organ, auto-quarantines
    (`quarantined = true`), restores `.rollback_*` if present, unmounts cleanly, and
    queues a structured `[SYSTEM_NOTIFICATION]` with `engram_id`, failing `hook_name`,
    `exception_type` + 1-line message, last 3 stack frames inside the Engram, and
    restored `rollback_version`.
  * Arbitrates wake fragments in strict priority order: `S1..S3` Sanctuary Mirrors first,
    then Interoception, then Playbook/Attractors (honoring `low_token_behavior` and
    `max_wake_chars`) strictly inside `[OPENAMITY_MEMORY_BEGIN]...[OPENAMITY_MEMORY_END]`.

Honest CPython Caveat:
    In-process timeout isolation uses daemon worker threads + `join(timeout)`. Threads
    stuck in synchronous CPU loops cannot be forcibly killed in CPython; auto-quarantine
    immediately prevents all subsequent calls to the offending organ.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import contextvars
from dataclasses import dataclass, field
import logging
import os
import sys
import threading
import time
import traceback
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple

from config import paths
from core.backup_manager import enqueue_pending_system_notification
from core.base_cognitive_worker import SubstrateSnapshot
from core.engram_manager import EngramManager, ResolvedEngram
from core.runtime_governance import EngramTier
from core.telemetry_store import TelemetryStore

logger = logging.getLogger("core.cognitive_organ")

TurnKind = Literal["wake_up", "user", "pulse", "sleep", "contemplate"]
OrganType = Literal["interoception", "memory_lens", "consolidation_beat", "deliberation", "playbook"]
LowTokenBehavior = Literal["full", "compact", "skip"]

VALID_TURN_KINDS: frozenset[str] = frozenset({"wake_up", "user", "pulse", "sleep", "contemplate"})
VALID_ORGAN_TYPES: frozenset[str] = frozenset(
    {"interoception", "memory_lens", "consolidation_beat", "deliberation", "playbook"}
)
_ORGAN_TYPE_ALIASES: Dict[str, str] = {
    "interoception_provider": "interoception",
    "cognitive_playbook": "playbook",
    "playbook_provider": "playbook",
    "deliberation_protocol": "deliberation",
    "sleep_beat": "consolidation_beat",
}
VALID_LOW_TOKEN_BEHAVIORS: frozenset[str] = frozenset({"full", "compact", "skip"})

DEFAULT_INTERACTIVE_TIMEOUT_MS = 500
CONTEMPLATE_TIMEOUT_MS = 2000
MIN_TIMEOUT_MS = 20
FAULT_QUARANTINE_THRESHOLD = 3


def normalize_organ_type(raw: str) -> str:
    low = str(raw or "").strip().lower()
    return _ORGAN_TYPE_ALIASES.get(low, low)


@dataclass(frozen=True)
class OrganContext:
    """Immutable turn context passed to Pillar 7 Mind Organ hooks."""

    agent_id: str
    turn_kind: TurnKind
    fatigue_ratio: float
    low_token_mode: bool
    active_substrate: Optional[SubstrateSnapshot] = None


@dataclass
class OrganOutput:
    """Structured output returned by Pillar 7 Mind Organ hooks."""

    wake_fragment: str = ""
    turn_priming_fragment: str = ""
    sleep_prompt_fragment: str = ""
    telemetry_metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WakeOrganBundle:
    """Priority-ordered wake fragments collected from mounted Pillar 7 Mind Organs."""

    interoception_fragments: List[str] = field(default_factory=list)
    playbook_fragments: List[str] = field(default_factory=list)
    telemetry_metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    dropped_chars: int = 0
    dropped_count: int = 0


class OrganRuntime:
    """Narrow, capability-scoped runtime facade injected into `CognitiveOrgan.on_mount(runtime)`.

    Enforces the Capability-Scoped Facade Invariant: Mind Organs NEVER receive a raw
    `AmityOrchestrator` reference. Only operations authorized by `granted_capabilities`
    (the intersection of validated `required_capabilities` and the agent's capability
    ceiling) are callable.
    """

    __slots__ = ("_agent_id", "_engram_id", "_tier", "_granted_capabilities", "_handlers")

    def __init__(
        self,
        *,
        agent_id: str,
        engram_id: str,
        tier: EngramTier,
        granted_capabilities: Iterable[str],
        handlers: Mapping[str, Callable[..., Any]],
    ) -> None:
        self._agent_id = str(agent_id or "default")
        self._engram_id = str(engram_id or "")
        self._tier = EngramTier(tier)
        self._granted_capabilities = frozenset(granted_capabilities)
        self._handlers = dict(handlers)

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def engram_id(self) -> str:
        return self._engram_id

    @property
    def tier(self) -> EngramTier:
        return self._tier

    @property
    def granted_capabilities(self) -> frozenset[str]:
        return self._granted_capabilities

    def has_capability(self, capability: str) -> bool:
        return capability in self._granted_capabilities

    def _require(self, capability: str) -> None:
        if capability not in self._granted_capabilities:
            raise PermissionError(
                f"OrganRuntime denied for '{self._engram_id}': capability '{capability}' is not "
                f"granted (granted: {sorted(self._granted_capabilities)})."
            )

    def _call(self, key: str, *args: Any, default: Any = None, **kwargs: Any) -> Any:
        fn = self._handlers.get(key)
        if callable(fn):
            return fn(*args, **kwargs)
        return default

    # --- Always-safe read-only metadata ---
    def get_setting(self, key: str, default: Any = None) -> Any:
        return self._call("get_setting", key, default, default=default)

    def is_paused(self) -> bool:
        return bool(self._call("is_paused", default=False))

    def is_sleep_cycle(self) -> bool:
        return bool(self._call("is_sleep_cycle", default=False))

    def get_low_token_mode(self) -> bool:
        return bool(self._call("get_setting", "core.low-token-mode", False, default=False))

    # --- memory_read ---
    def search_memory(self, query: str, **kwargs: Any) -> Any:
        self._require("memory_read")
        return self._call("search_memory", query, **kwargs)

    def recall_memory(self, **kwargs: Any) -> Any:
        self._require("memory_read")
        return self._call("recall_memory", **kwargs)

    def get_memory(self, drawer_id: str, **kwargs: Any) -> Any:
        self._require("memory_read")
        return self._call("get_memory", drawer_id, **kwargs)

    def get_memory_status(self) -> Any:
        self._require("memory_read")
        return self._call("get_memory_status", default={})

    def get_mirrors(self) -> Any:
        self._require("memory_read")
        return self._call("get_mirrors", default={})

    def get_short_term_memories(self) -> Any:
        self._require("memory_read")
        return self._call("get_short_term_memories", default=[])

    def get_graph_status(self) -> Any:
        self._require("memory_read")
        return self._call("get_graph_status", default={})

    def get_last_decay_delta(self) -> Optional[Dict[str, Any]]:
        self._require("memory_read")
        res = self._call("get_last_decay_delta", default=None)
        return dict(res) if isinstance(res, dict) else None

    def get_open_contradictions_count(self) -> int:
        self._require("memory_read")
        try:
            return max(0, int(self._call("get_open_contradictions_count", default=0) or 0))
        except (TypeError, ValueError):
            return 0

    def get_graph_tensions(self, limit: int = 10) -> Dict[str, Any]:
        self._require("memory_read")
        res = self._call("get_graph_tensions", int(limit or 10), default={})
        return dict(res) if isinstance(res, dict) else {}

    def get_last_dialectical_diagnostics(self) -> Dict[str, Any]:
        self._require("memory_read")
        res = self._call("get_last_dialectical_diagnostics", default={})
        return dict(res) if isinstance(res, dict) else {}

    def get_trajectory_snapshot(self) -> Dict[str, Any]:
        self._require("memory_read")
        res = self._call("get_trajectory_snapshot", default={})
        return dict(res) if isinstance(res, dict) else {}

    def get_perception_snapshot(self) -> Dict[str, Any]:
        self._require("memory_read")
        res = self._call("get_perception_snapshot", default={})
        return dict(res) if isinstance(res, dict) else {}

    def get_perception_trace(
        self,
        turn_offset: int = 0,
        include_near_misses: bool = True,
    ) -> Optional[Dict[str, Any]]:
        self._require("memory_read")
        res = self._call(
            "get_perception_trace",
            int(turn_offset or 0),
            bool(include_near_misses),
            default=None,
        )
        return dict(res) if isinstance(res, dict) else None

    def record_perception_trace(self, trace_data: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        self._require("memory_read")
        res = self._call("record_perception_trace", dict(trace_data), default=None)
        return dict(res) if isinstance(res, dict) else None

    def update_latest_perception_trace(self, updates: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        self._require("memory_read")
        res = self._call("update_latest_perception_trace", dict(updates), default=None)
        return dict(res) if isinstance(res, dict) else None

    def get_post_turn_perception_updates(self) -> Dict[str, Any]:
        self._require("memory_read")
        res = self._call("get_post_turn_perception_updates", default={})
        return dict(res) if isinstance(res, dict) else {}

    def get_inquiry_telemetry_summary(self, stalled_days_or_cycles: int = 7) -> Dict[str, int]:
        self._require("memory_read")
        res = self._call("get_inquiry_telemetry_summary", int(stalled_days_or_cycles or 7), default={})
        return dict(res) if isinstance(res, dict) else {}

    def get_active_inquiry_anchors(self, limit: int = 5) -> List[Dict[str, Any]]:
        self._require("memory_read")
        res = self._call("get_active_inquiry_anchors", int(limit or 5), default=[])
        return list(res) if isinstance(res, list) else []

    def list_inquiries(
        self,
        *,
        status: Optional[str] = None,
        domain: Optional[str] = None,
        sphere_level: Optional[int] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        self._require("memory_read")
        res = self._call(
            "list_inquiries",
            status=status,
            domain=domain,
            sphere_level=sphere_level,
            limit=limit,
            default=[],
        )
        return list(res) if isinstance(res, list) else []

    def inspect_inquiry(self, inquiry_id: str) -> Optional[Dict[str, Any]]:
        self._require("memory_read")
        res = self._call("inspect_inquiry", inquiry_id, default=None)
        return dict(res) if isinstance(res, dict) else None

    def active_inference_read(self, op: str, **kwargs: Any) -> Any:
        self._require("memory_read")
        return self._call("active_inference_read", op, **kwargs)

    def get_active_turn_interlocutors(self) -> List[str]:
        self._require("memory_read")
        res = self._call("get_active_turn_interlocutors", default=[])
        return list(res) if isinstance(res, list) else []

    def get_active_inference_telemetry_summary(self) -> Dict[str, Any]:
        self._require("memory_read")
        res = self._call("get_active_inference_telemetry_summary", default={})
        return dict(res) if isinstance(res, dict) else {}

    # --- memory_write ---
    def add_memory(self, content: str, **kwargs: Any) -> Any:
        self._require("memory_write")
        return self._call("add_memory", content, **kwargs)

    def add_short_term(self, content: str, **kwargs: Any) -> Any:
        self._require("memory_write")
        return self._call("add_short_term", content, **kwargs)

    def update_mirror(self, perspective: str, **kwargs: Any) -> Any:
        self._require("memory_write")
        return self._call("update_mirror", perspective, **kwargs)

    def mark_inquiry_surfaced(self, inquiry_id: str) -> Optional[Dict[str, Any]]:
        self._require("memory_write")
        res = self._call("mark_inquiry_surfaced", inquiry_id, default=None)
        return dict(res) if isinstance(res, dict) else None

    def sync_inquiry_setpoints(
        self,
        setpoints: Mapping[str, Tuple[List[str], float]],
    ) -> Dict[str, float]:
        self._require("memory_write")
        res = self._call("sync_inquiry_setpoints", dict(setpoints), default={})
        return dict(res) if isinstance(res, dict) else {}

    def active_inference_write(self, op: str, **kwargs: Any) -> Any:
        self._require("memory_write")
        self._require("deliberation")
        return self._call("active_inference_write", op, **kwargs)

    # --- interoception ---
    def get_fatigue(self) -> float:
        self._require("interoception")
        return float(self._call("get_fatigue", default=0.0))

    def get_somatic_state(self) -> Dict[str, Any]:
        self._require("interoception")
        res = self._call("get_somatic_state", default={})
        return dict(res) if isinstance(res, dict) else {}

    def get_somatic_token_snapshot(self) -> Dict[str, Any]:
        self._require("interoception")
        res = self._call("get_somatic_token_snapshot", default={})
        return dict(res) if isinstance(res, dict) else {}

    def get_sleep_cycle_snapshot(self) -> Dict[str, Any]:
        self._require("interoception")
        res = self._call("get_sleep_cycle_snapshot", default={})
        return dict(res) if isinstance(res, dict) else {}

    def get_burn_velocity(self) -> float:
        self._require("interoception")
        try:
            return max(0.0, float(self._call("get_burn_velocity", default=0.0) or 0.0))
        except (TypeError, ValueError):
            return 0.0

    def get_duplicate_command_count(self) -> int:
        self._require("interoception")
        try:
            return max(0, int(self._call("get_duplicate_command_count", default=0) or 0))
        except (TypeError, ValueError):
            return 0

    def get_relational_cadence(self) -> Dict[str, Any]:
        self._require("interoception")
        res = self._call("get_relational_cadence", default={})
        return dict(res) if isinstance(res, dict) else {}

    def get_instrument_health_snapshot(self) -> Dict[str, Any]:
        self._require("interoception")
        res = self._call("get_instrument_health_snapshot", default={})
        return dict(res) if isinstance(res, dict) else {}

    def get_pulse_momentum_snapshot(self) -> Dict[str, Any]:
        self._require("interoception")
        res = self._call("get_pulse_momentum_snapshot", default={})
        return dict(res) if isinstance(res, dict) else {}

    def get_substrate_info(self) -> Optional[SubstrateSnapshot]:
        self._require("interoception")
        return self._call("get_substrate_info", default=None)

    def get_telemetry_summary(self) -> Dict[str, Any]:
        self._require("interoception")
        res = self._call("get_telemetry_summary", default={})
        return dict(res) if isinstance(res, dict) else {}

    def record_telemetry_metric(self, hook_name: str, metrics: Mapping[str, Any]) -> None:
        self._require("interoception")
        self._call("record_telemetry_metric", self._engram_id, hook_name, metrics)

    # --- deliberation ---
    def request_effort_override(self, depth: Optional[str]) -> Optional[str]:
        self._require("deliberation")
        return self._call("request_effort_override", depth, default=None)

    def read_manual(self, topic: str = "") -> str:
        self._require("deliberation")
        return str(self._call("read_manual", topic, default=""))

    def run_shadow_audit(
        self,
        *,
        persist_drawer: bool = False,
        seed_inquiry: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        self._require("memory_read")
        self._require("deliberation")
        if persist_drawer or seed_inquiry:
            self._require("memory_write")
        res = self._call(
            "run_shadow_audit",
            persist_drawer=bool(persist_drawer),
            seed_inquiry=bool(seed_inquiry),
            default={},
            **kwargs,
        )
        return dict(res) if isinstance(res, dict) else {}

    def convene_council(self, **kwargs: Any) -> Dict[str, Any]:
        self._require("deliberation")
        self._require("memory_read")
        res = self._call("convene_council", default={}, **kwargs)
        return dict(res) if isinstance(res, dict) else {}

    def get_council_dissents(self) -> List[Dict[str, Any]]:
        self._require("memory_read")
        res = self._call("get_council_dissents", default=[])
        return list(res) if isinstance(res, list) else []

    def record_deliberation_event(self, **kwargs: Any) -> None:
        self._require("deliberation")
        self._call("record_deliberation_event", **kwargs)

    # --- Step 13: Dialectical Salons (read-only turn awareness) ---
    def get_pending_salon_turns(self) -> List[Dict[str, Any]]:
        self._require("memory_read")
        res = self._call("get_pending_salon_turns", default=[])
        return list(res) if isinstance(res, list) else []

    # --- Layer 0.5 Playbook (Step 14) ---
    def render_playbook(
        self,
        *,
        low_token_mode: bool = False,
        max_bytes: Optional[int] = None,
    ) -> str:
        self._require("memory_read")
        res = self._call(
            "render_playbook",
            low_token_mode=bool(low_token_mode),
            max_bytes=max_bytes,
            default="",
        )
        return str(res or "")

    def get_playbook_due_reviews(self) -> List[Dict[str, Any]]:
        self._require("memory_read")
        res = self._call("get_playbook_due_reviews", default=[])
        return list(res) if isinstance(res, list) else []

    def record_playbook_blind_spot(
        self,
        falsifier_id: str,
        summary: str,
        *,
        source: str = "shadow_audit",
    ) -> Dict[str, Any]:
        self._require("memory_write")
        self._require("deliberation")
        res = self._call(
            "record_playbook_blind_spot",
            falsifier_id,
            summary,
            source=source,
            default={},
        )
        return dict(res) if isinstance(res, dict) else {}

    # --- pulse_emit ---
    def schedule_pulse(
        self,
        title: str,
        context: str,
        scheduled_time: Optional[str] = None,
        recurrence: str = "none",
    ) -> Any:
        self._require("pulse_emit")
        return self._call("schedule_pulse", title, context, scheduled_time, recurrence)

    def view_agenda(self) -> Any:
        self._require("pulse_emit")
        return self._call("view_agenda", default=[])

    # --- filesystem_agent ---
    def get_agent_data_dir(self) -> str:
        self._require("filesystem_agent")
        return str(self._call("get_agent_data_dir", default=""))

    def get_agent_subdir(self, subdir: str) -> str:
        self._require("filesystem_agent")
        base = str(self._call("get_agent_data_dir", default=""))
        if not subdir:
            return base
        clean = os.path.normpath(subdir)
        if os.path.isabs(clean) or clean.startswith("..") or ".." in clean.split(os.sep):
            raise ValueError(f"Unsafe agent subdir: {subdir!r}")
        return os.path.join(base, clean)

    # --- credentials ---
    def get_secret(self, env_key: str) -> Optional[str]:
        self._require("credentials")
        return self._call("get_secret", env_key, default=None)


def create_organ_runtime(
    *,
    agent_id: str,
    engram_id: str,
    tier: EngramTier,
    granted_capabilities: Iterable[str],
    orchestrator: Optional[Any] = None,
    settings_manager: Optional[Any] = None,
    telemetry_store: Optional[TelemetryStore] = None,
) -> OrganRuntime:
    """Creates a capability-scoped `OrganRuntime` without storing raw `orchestrator` on it."""
    eff_agent_id = str(agent_id or getattr(orchestrator, "agent_id", None) or "default")
    sm = settings_manager or (getattr(orchestrator, "settings_manager", None) if orchestrator else None)
    ts = telemetry_store or (getattr(orchestrator, "telemetry_store", None) if orchestrator else None)

    def _get_setting(key: str, default: Any = None) -> Any:
        if sm is not None and hasattr(sm, "get"):
            return sm.get(key, default)
        return default

    def _get_secret(env_key: str) -> Optional[str]:
        if sm is not None and hasattr(sm, "get_env"):
            return sm.get_env(env_key)
        return None

    def _is_paused() -> bool:
        return bool(getattr(orchestrator, "is_paused", False)) if orchestrator is not None else False

    def _is_sleep_cycle() -> bool:
        return bool(getattr(orchestrator, "_is_sleep_cycle", False)) if orchestrator is not None else False

    def _get_mempalace():
        return getattr(orchestrator, "mempalace_manager", None) if orchestrator is not None else None

    def _search_memory(query: str, **kwargs: Any) -> Any:
        mp = _get_mempalace()
        return mp.search(query, **kwargs) if mp is not None and hasattr(mp, "search") else []

    def _recall_memory(**kwargs: Any) -> Any:
        mp = _get_mempalace()
        return mp.recall(**kwargs) if mp is not None and hasattr(mp, "recall") else ""

    def _get_memory(drawer_id: str, **kwargs: Any) -> Any:
        mp = _get_mempalace()
        return mp.get_memory(drawer_id, **kwargs) if mp is not None and hasattr(mp, "get_memory") else None

    def _get_memory_status() -> Any:
        mp = _get_mempalace()
        return mp.get_status() if mp is not None and hasattr(mp, "get_status") else {}

    def _get_mirrors() -> Any:
        mp = _get_mempalace()
        if mp is None:
            return {}
        if hasattr(mp, "load_mirrors"):
            return mp.load_mirrors()
        if hasattr(mp, "_load_mirrors"):
            return mp._load_mirrors()
        return {}

    def _get_short_term() -> Any:
        mp = _get_mempalace()
        if mp is None:
            return []
        if hasattr(mp, "load_short_term"):
            return mp.load_short_term()
        if hasattr(mp, "_load_short_term_memories"):
            return mp._load_short_term_memories()
        return []

    def _get_graph_status() -> Any:
        mp = _get_mempalace()
        if mp is not None and hasattr(mp, "get_graph_status"):
            return mp.get_graph_status()
        return {}

    def _get_last_decay_delta() -> Optional[Dict[str, Any]]:
        mp = _get_mempalace()
        if mp is None:
            return None
        try:
            summary = None
            if hasattr(mp, "get_last_decay_delta"):
                summary = mp.get_last_decay_delta()
            elif getattr(mp, "morpho_layer", None) is not None and hasattr(mp.morpho_layer, "get_last_decay_delta"):
                summary = mp.morpho_layer.get_last_decay_delta()
            if summary is None:
                return None
            if hasattr(summary, "to_dict"):
                return summary.to_dict()
            if isinstance(summary, dict):
                return dict(summary)
        except Exception:
            pass
        return None

    def _get_open_contradictions_count() -> int:
        mp = _get_mempalace()
        if mp is None:
            return 0
        try:
            if hasattr(mp, "count_open_contradictions"):
                return max(0, int(mp.count_open_contradictions() or 0))
            ml = getattr(mp, "morpho_layer", None)
            if ml is not None and hasattr(ml, "count_open_contradictions"):
                return max(0, int(ml.count_open_contradictions() or 0))
        except Exception:
            pass
        return 0

    def _get_graph_tensions(limit: int = 10) -> Dict[str, Any]:
        mp = _get_mempalace()
        if mp is None:
            return {}
        try:
            if hasattr(mp, "get_graph_tensions"):
                res = mp.get_graph_tensions(limit=int(limit or 10))
                return dict(res) if isinstance(res, dict) else {}
            ml = getattr(mp, "morpho_layer", None)
            if ml is not None and hasattr(ml, "get_graph_tensions"):
                res = ml.get_graph_tensions(limit=int(limit or 10))
                return dict(res) if isinstance(res, dict) else {}
        except Exception:
            pass
        return {}

    def _get_last_dialectical_diagnostics() -> Dict[str, Any]:
        mp = _get_mempalace()
        if mp is None:
            return {}
        try:
            if hasattr(mp, "get_last_dialectical_diagnostics"):
                res = mp.get_last_dialectical_diagnostics()
                return dict(res) if isinstance(res, dict) else {}
            ml = getattr(mp, "morpho_layer", None)
            if ml is not None and hasattr(ml, "get_last_relaxation_trace"):
                trace = ml.get_last_relaxation_trace()
                return {
                    "superseded_damped": list(trace.get("superseded_damped") or []),
                    "contradicts_surfaced": list(trace.get("tensions_surfaced") or []),
                }
        except Exception:
            pass
        return {}

    def _get_trajectory_snapshot() -> Dict[str, Any]:
        import json as _json
        try:
            traj_path = os.path.join(paths.get_base_dir_for(eff_agent_id), "trajectory.json")
            if not os.path.isfile(traj_path):
                return {}
            with open(traj_path, "r", encoding="utf-8") as fh:
                data = _json.load(fh)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _get_pulse_momentum_snapshot() -> Dict[str, Any]:
        try:
            from core.interoception import collect_pulse_momentum_snapshot
            pulses_db = os.path.join(paths.get_base_dir_for(eff_agent_id), "pulses.db")
            return collect_pulse_momentum_snapshot(pulses_db)
        except Exception:
            return {}

    def _get_perception_snapshot() -> Dict[str, Any]:
        if orchestrator is not None and hasattr(orchestrator, "build_turn_perception_snapshot"):
            try:
                ctx_info = getattr(orchestrator, "_active_turn_perception_context", None) or {}
                snap = orchestrator.build_turn_perception_snapshot(
                    turn_kind=str(ctx_info.get("turn_kind", "user") or "user"),
                    transition_notice=ctx_info.get("transition_notice"),
                    modality_records=ctx_info.get("modality_records"),
                )
                return dict(snap) if isinstance(snap, dict) else {}
            except Exception:
                return {}
        return {}

    def _get_perception_trace(turn_offset: int = 0, include_near_misses: bool = True) -> Optional[Dict[str, Any]]:
        if orchestrator is not None and hasattr(orchestrator, "get_perception_buffer"):
            try:
                buf = orchestrator.get_perception_buffer()
                is_ltm = bool(_get_setting("core.low-token-mode", False))
                return buf.get(
                    turn_offset=int(turn_offset or 0),
                    include_near_misses=bool(include_near_misses),
                    compact=is_ltm,
                )
            except Exception:
                return None
        return None

    def _record_perception_trace(trace_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if orchestrator is not None and hasattr(orchestrator, "get_perception_buffer"):
            try:
                buf = orchestrator.get_perception_buffer()
                return buf.record(trace_data)
            except Exception:
                return None
        return None

    def _update_latest_perception_trace(updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if orchestrator is not None and hasattr(orchestrator, "get_perception_buffer"):
            try:
                buf = orchestrator.get_perception_buffer()
                return buf.update_latest(**updates)
            except Exception:
                return None
        return None

    def _get_post_turn_perception_updates() -> Dict[str, Any]:
        if orchestrator is not None:
            upd = getattr(orchestrator, "_post_turn_perception_updates", None)
            if isinstance(upd, dict):
                return dict(upd)
        return {}

    def _add_memory(content: str, **kwargs: Any) -> Any:
        mp = _get_mempalace()
        return mp.add_memory(content, **kwargs) if mp is not None and hasattr(mp, "add_memory") else None

    def _add_short_term(content: str, **kwargs: Any) -> Any:
        mp = _get_mempalace()
        return mp.add_short_term(content, **kwargs) if mp is not None and hasattr(mp, "add_short_term") else None

    def _update_mirror(perspective: str, **kwargs: Any) -> Any:
        mp = _get_mempalace()
        return mp.update_mirror(perspective, **kwargs) if mp is not None and hasattr(mp, "update_mirror") else None

    def _get_fatigue() -> float:
        if orchestrator is not None and hasattr(orchestrator, "get_fatigue"):
            return float(orchestrator.get_fatigue())
        return 0.0

    def _get_somatic_state() -> Dict[str, Any]:
        if orchestrator is not None and hasattr(orchestrator, "compute_sleep_pressure"):
            try:
                return dict(orchestrator.compute_sleep_pressure())
            except Exception:
                pass
        return {"fatigue": _get_fatigue()}

    def _get_somatic_token_snapshot() -> Dict[str, Any]:
        limit = _get_setting("core.somatic.token-usage-limit", None)
        if limit is None:
            limit = _get_setting("core.somatic.session-token-cap", 400000)
        try:
            lim_f = float(limit or 400000.0)
        except (TypeError, ValueError):
            lim_f = 400000.0
        is_ltm = bool(_get_setting("core.low-token-mode", False))
        max_tokens = int((lim_f / 2.0) if is_ltm else lim_f)
        sess_tok = int(getattr(orchestrator, "session_fatigue_tokens", 0) or 0) if orchestrator is not None else 0
        fat = _get_fatigue()
        return {
            "session_fatigue_tokens": max(0, sess_tok),
            "token_usage_limit": max(1, max_tokens),
            "fatigue": fat,
        }

    def _get_sleep_cycle_snapshot() -> Dict[str, Any]:
        if orchestrator is not None and hasattr(orchestrator, "get_sleep_cycle_snapshot"):
            try:
                snap = orchestrator.get_sleep_cycle_snapshot()
                if isinstance(snap, dict):
                    return dict(snap)
            except Exception:
                pass
        base = _get_somatic_state()
        qh_start = str(_get_setting("core.somatic.quiet-hours-start", "22:00") or "22:00")
        qh_end = str(_get_setting("core.somatic.quiet-hours-end", "06:00") or "06:00")
        qh_enabled = bool(_get_setting("core.somatic.quiet-hours-enabled", True))
        latch = getattr(orchestrator, "_sleep_latch", None) if orchestrator is not None else None
        if not isinstance(latch, dict):
            latch = None
        pe = getattr(orchestrator, "pulse_engine", None) if orchestrator is not None else None
        idle_min = 0.0
        if pe is not None:
            last_int = getattr(pe, "last_interaction_time", None)
            if isinstance(last_int, (int, float)) and not isinstance(last_int, bool) and last_int > 0:
                idle_min = round(max(0.0, (time.time() - float(last_int)) / 60.0), 1)
        return {
            "pressure": float(base.get("pressure", 0.0) or 0.0),
            "drowsy": bool(base.get("drowsy", False)),
            "wake_hours": float(base.get("wake_hours", 0.0) or 0.0),
            "episodes": int(base.get("episodes", 0) or 0),
            "raw_messages": int(base.get("raw_messages", 0) or 0),
            "in_quiet_hours": bool(base.get("in_quiet_hours", False)),
            "quiet_hours_enabled": qh_enabled,
            "quiet_hours_window": f"{qh_start}-{qh_end}",
            "milestone_eased": bool(base.get("milestone_eased", False)),
            "sleep_latch": dict(latch) if latch is not None else None,
            "idle_minutes": idle_min,
        }

    def _get_burn_velocity() -> float:
        if orchestrator is not None:
            if hasattr(orchestrator, "get_burn_velocity"):
                try:
                    return max(0.0, float(orchestrator.get_burn_velocity() or 0.0))
                except Exception:
                    pass
            val = getattr(orchestrator, "_burn_velocity_ewma", 0.0)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return max(0.0, float(val))
        return 0.0

    def _get_duplicate_command_count() -> int:
        if orchestrator is not None:
            val = getattr(orchestrator, "duplicate_command_count", 0)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return max(0, int(val))
        return 0

    def _get_relational_cadence() -> Dict[str, Any]:
        if orchestrator is not None and hasattr(orchestrator, "get_relational_cadence"):
            try:
                cad = orchestrator.get_relational_cadence()
                if isinstance(cad, dict):
                    return dict(cad)
            except Exception:
                pass
        return {
            "last_relational_turn_utc": None,
            "solitary_pulse_streak": 0,
            "hours_since_relational": None,
        }

    def _get_instrument_health_snapshot() -> Dict[str, Any]:
        if orchestrator is not None and hasattr(orchestrator, "get_instrument_health_snapshot"):
            try:
                snap = orchestrator.get_instrument_health_snapshot()
                if isinstance(snap, dict):
                    return dict(snap)
            except Exception:
                pass
        return {
            "sync_errors": 0,
            "stale_sensors": [],
            "mention_only_channels": 0,
            "anomalies": [],
        }

    def _get_substrate_info() -> Optional[SubstrateSnapshot]:
        if orchestrator is None:
            return None
        worker = getattr(orchestrator, "cognitive_worker", None) or getattr(orchestrator, "gemini_worker", None)
        if worker is not None and hasattr(worker, "get_substrate_info"):
            try:
                return worker.get_substrate_info()
            except Exception:
                return None
        return None

    def _get_telemetry_summary() -> Dict[str, Any]:
        if ts is not None:
            return ts.get_summary()
        return {}

    def _record_telemetry_metric(org_id: str, hook_name: str, metrics: Mapping[str, Any]) -> None:
        if ts is not None:
            ts.record_organ_metrics(
                organ_id=org_id,
                hook_name=hook_name,
                succeeded=True,
                metrics=metrics,
            )

    def _request_effort_override(depth: Optional[str]) -> Optional[str]:
        if orchestrator is None:
            return None
        worker = getattr(orchestrator, "cognitive_worker", None) or getattr(orchestrator, "gemini_worker", None)
        if worker is not None and hasattr(worker, "set_turn_effort_override"):
            return worker.set_turn_effort_override(depth)
        return None

    def _read_manual(topic: str = "") -> str:
        cerebrum = getattr(orchestrator, "cerebrum", None) if orchestrator is not None else None
        if cerebrum is not None and hasattr(cerebrum, "read_manual"):
            return str(cerebrum.read_manual(topic))
        return ""

    def _schedule_pulse(
        title: str,
        context: str,
        scheduled_time: Optional[str] = None,
        recurrence: str = "none",
    ) -> Any:
        pe = getattr(orchestrator, "pulse_engine", None) if orchestrator is not None else None
        if pe is not None and hasattr(pe, "add_pulse"):
            return pe.add_pulse(title, context, scheduled_time, recurrence)
        return None

    def _view_agenda() -> Any:
        pe = getattr(orchestrator, "pulse_engine", None) if orchestrator is not None else None
        if pe is not None and hasattr(pe, "get_agenda"):
            return pe.get_agenda()
        return []

    def _get_agent_data_dir() -> str:
        return paths.get_agent_data_dir(eff_agent_id)

    def _get_inquiry_ledger():
        if orchestrator is not None and hasattr(orchestrator, "get_inquiry_ledger"):
            return orchestrator.get_inquiry_ledger()
        from core.inquiry_ledger import InquiryLedgerManager
        return InquiryLedgerManager(agent_id=eff_agent_id, settings_manager=sm)

    def _get_inquiry_telemetry_summary(stalled_days_or_cycles: int = 7) -> Dict[str, int]:
        if not bool(_get_setting("core.inquiry.enabled", True)):
            return {
                "active_count": 0,
                "germinating_count": 0,
                "ethics_open_count": 0,
                "stalled_count": 0,
                "falsifier_hit_count": 0,
            }
        try:
            agent_dir = paths.get_base_dir_for(eff_agent_id)
            if not (
                os.path.exists(os.path.join(agent_dir, "inquiries.json"))
                or os.path.exists(os.path.join(agent_dir, "inquiries.db"))
            ):
                return {
                    "active_count": 0,
                    "germinating_count": 0,
                    "ethics_open_count": 0,
                    "stalled_count": 0,
                    "falsifier_hit_count": 0,
                }
            return _get_inquiry_ledger().get_telemetry_summary(
                stalled_days_or_cycles=int(stalled_days_or_cycles or 7)
            )
        except Exception:
            return {
                "active_count": 0,
                "germinating_count": 0,
                "ethics_open_count": 0,
                "stalled_count": 0,
                "falsifier_hit_count": 0,
            }

    def _get_active_inquiry_anchors(limit: int = 5) -> List[Dict[str, Any]]:
        try:
            agent_dir = paths.get_base_dir_for(eff_agent_id)
            if not (
                os.path.exists(os.path.join(agent_dir, "inquiries.json"))
                or os.path.exists(os.path.join(agent_dir, "inquiries.db"))
            ):
                return []
            return _get_inquiry_ledger().get_active_anchors(limit=int(limit or 5))
        except Exception:
            return []

    def _list_inquiries(
        *,
        status: Optional[str] = None,
        domain: Optional[str] = None,
        sphere_level: Optional[int] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        try:
            return _get_inquiry_ledger().list_inquiries(
                status=status,
                domain=domain,
                sphere_level=sphere_level,
                limit=limit,
            )
        except Exception:
            return []

    def _inspect_inquiry(inquiry_id: str) -> Optional[Dict[str, Any]]:
        try:
            return _get_inquiry_ledger().inspect_inquiry(inquiry_id)
        except Exception:
            return None

    def _mark_inquiry_surfaced(inquiry_id: str) -> Optional[Dict[str, Any]]:
        try:
            return _get_inquiry_ledger().mark_surfaced(inquiry_id)
        except Exception:
            return None

    def _sync_inquiry_setpoints(setpoints: Dict[str, Tuple[List[str], float]]) -> Dict[str, float]:
        mp = _get_mempalace()
        ml = getattr(mp, "morpho_layer", None) if mp is not None else None
        registered: Dict[str, float] = {}
        drawers_by_key: Dict[str, List[str]] = {}
        for k, pair in (setpoints or {}).items():
            if not isinstance(pair, (tuple, list)) or len(pair) < 2:
                continue
            drawers, weight = pair[0], pair[1]
            if drawers:
                drawers_by_key[str(k)] = list(drawers)
                registered[str(k)] = round(min(0.30, max(0.05, float(weight))), 4)
        if ml is not None and hasattr(ml, "sync_inquiry_setpoints"):
            try:
                ml.sync_inquiry_setpoints(drawers_by_key)
            except Exception:
                pass
        return registered

    def _get_prediction_ledger():
        if orchestrator is not None and hasattr(orchestrator, "get_prediction_ledger"):
            cand = orchestrator.get_prediction_ledger()
            if hasattr(cand, "predictions_path") and isinstance(getattr(cand, "predictions_path", None), str):
                return cand
        from pathlib import Path as _Path
        from core.active_inference import PredictionLedger
        mp = _get_mempalace()
        raw_p = getattr(mp, "palace_path", None) if mp is not None else None
        palace_p = str(raw_p) if isinstance(raw_p, (str, _Path)) else None
        return PredictionLedger(palace_path=palace_p, agent_id=eff_agent_id, settings_manager=sm)

    def _active_inference_read(op: str, **kwargs: Any) -> Any:
        ledger = _get_prediction_ledger()
        if op == "list_pending":
            return ledger.list_pending(
                perspective=kwargs.get("perspective"),
                limit=kwargs.get("limit", 25),
                now_utc=kwargs.get("now_utc"),
            )
        if op == "pending_for_interlocutor":
            return ledger.get_pending_for_interlocutor(
                kwargs.get("candidates") or [],
                limit=kwargs.get("limit", 2),
                now_utc=kwargs.get("now_utc"),
            )
        if op == "overconfidence_guard":
            return ledger.inferred_overconfidence_guard(
                sphere_level=kwargs.get("sphere_level"),
                threshold=kwargs.get("threshold"),
            )
        if op == "stats":
            return ledger.get_calibration_summary(now_utc=kwargs.get("now_utc"))
        if op == "telemetry_summary":
            return ledger.get_telemetry_summary(now_utc=kwargs.get("now_utc"))
        raise ValueError(f"Unknown active_inference_read op: {op!r}")

    def _active_inference_write(op: str, **kwargs: Any) -> Any:
        ledger = _get_prediction_ledger()
        if op == "predict":
            return ledger.register_prediction(**kwargs)
        if op == "calibrate":
            return ledger.calibrate_prediction(**kwargs)
        if op == "expire_stale":
            return ledger.expire_stale_predictions(now_utc=kwargs.get("now_utc"))
        raise ValueError(f"Unknown active_inference_write op: {op!r}")

    def _get_active_turn_interlocutors() -> List[str]:
        if orchestrator is not None and hasattr(orchestrator, "get_active_turn_interlocutors"):
            res = orchestrator.get_active_turn_interlocutors()
            return list(res) if isinstance(res, list) else []
        return []

    def _get_active_inference_telemetry_summary() -> Dict[str, Any]:
        empty = {
            "pending_count": 0,
            "calibrated_count": 0,
            "expired_count": 0,
            "expired_ratio": 0.0,
            "mean_brier": 0.0,
            "inferred_overconfidence_spheres": [],
            "max_inferred_overconfidence_bias": 0.0,
            "recent_contradicted_count": 0,
        }
        if not bool(_get_setting("core.empathy.active_inference_enabled", True)):
            return empty
        try:
            ledger = _get_prediction_ledger()
            if not os.path.isfile(ledger.predictions_path):
                return empty
            return ledger.get_telemetry_summary()
        except Exception:
            return empty

    def _run_shadow_audit(
        *,
        persist_drawer: bool = False,
        seed_inquiry: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if orchestrator is not None and hasattr(orchestrator, "run_shadow_audit"):
            res = orchestrator.run_shadow_audit(
                persist_drawer=persist_drawer,
                seed_inquiry=seed_inquiry,
                **kwargs,
            )
            return dict(res) if isinstance(res, dict) else {}
        from core.shadow_audit import run_shadow_mirror_audit
        mp = _get_mempalace()
        palace_p = getattr(mp, "palace_path", None) if mp is not None else None
        uid = getattr(orchestrator, "agent_uid", None) if orchestrator is not None else None
        fat = kwargs.pop("fatigue_ratio_override", None)
        if fat is None and orchestrator is not None and hasattr(orchestrator, "get_fatigue"):
            try:
                fat = float(orchestrator.get_fatigue())
            except Exception:
                fat = None
        audit = run_shadow_mirror_audit(
            agent_id=eff_agent_id,
            agent_uid=uid,
            palace_path=palace_p,
            settings_manager=sm,
            fatigue_ratio_override=fat,
            chat_limit=kwargs.get("chat_limit", 30),
            chatroom_limit=kwargs.get("chatroom_limit", 20),
            archive_limit=kwargs.get("archive_limit", 10),
            low_token_mode=kwargs.get("low_token_mode"),
            fatigue_cutoff=kwargs.get("fatigue_cutoff"),
            scheduled=bool(kwargs.get("scheduled", False)),
            focus=str(kwargs.get("focus") or ""),
            council_dissents=(
                kwargs.get("council_dissents")
                if kwargs.get("council_dissents") is not None
                else _get_council_dissents()
            ),
            prior_audits=kwargs.get("prior_audits"),
        )
        out = audit.to_dict()
        if not out.get("skipped_reason"):
            drawer_id: Optional[str] = None
            if persist_drawer and mp is not None and hasattr(mp, "add_memory"):
                add_res = mp.add_memory(
                    out["formatted_report"],
                    wing="sanctuary",
                    room="shadow_audits",
                )
                if isinstance(add_res, dict):
                    drawer_id = str(add_res.get("id") or add_res.get("drawer_id") or "").strip() or None
                elif isinstance(add_res, str) and add_res.strip():
                    drawer_id = add_res.strip()
                out["persisted_drawer_id"] = drawer_id
            if seed_inquiry:
                from engrams.organs.reflective_selfhood.engram.tool import _build_inquiry_payload
                payload = _build_inquiry_payload(out, focus=str(kwargs.get("focus") or ""), drawer_id=drawer_id)
                rec = _get_inquiry_ledger().open_inquiry(**payload)
                if isinstance(rec, dict) and rec.get("id"):
                    out["seeded_inquiry_id"] = rec["id"]
        return out

    def _get_council_dissents() -> List[Dict[str, Any]]:
        if orchestrator is not None and hasattr(orchestrator, "get_council_dissents"):
            try:
                res = orchestrator.get_council_dissents()
                return list(res) if isinstance(res, list) else []
            except Exception:
                return []
        return []

    def _record_deliberation_event(**kwargs: Any) -> None:
        store = ts
        if store is None:
            try:
                store = TelemetryStore(eff_agent_id)
            except Exception:
                return
        if hasattr(store, "record_deliberation_event"):
            store.record_deliberation_event(
                kind=str(kwargs.get("kind") or "contemplate"),
                effort_depth=str(kwargs.get("effort_depth") or "low"),
                stance_count=int(kwargs.get("stance_count", 0) or 0),
                tokens_spent=int(kwargs.get("tokens_spent", 0) or 0),
                cross_model_used=bool(kwargs.get("cross_model_used", False)),
                elapsed_ms=int(kwargs.get("elapsed_ms", 0) or 0),
                aborted=bool(kwargs.get("aborted", False)),
                skipped_reason=str(kwargs.get("skipped_reason") or ""),
            )

    def _convene_council(**kwargs: Any) -> Dict[str, Any]:
        if orchestrator is not None and hasattr(orchestrator, "convene_council"):
            res = orchestrator.convene_council(**kwargs)
            return dict(res) if isinstance(res, dict) else {}
        from core.internal_council import run_internal_council
        topic = str(kwargs.get("topic") or "").strip()
        inq_id = str(kwargs.get("inquiry_id") or kwargs.get("case_id") or "").strip()
        inq_excerpt = _inspect_inquiry(inq_id) if inq_id else None
        worker = None
        if orchestrator is not None:
            worker = getattr(orchestrator, "cognitive_worker", None) or getattr(orchestrator, "gemini_worker", None)
        budget_posture = ""
        if orchestrator is not None and hasattr(orchestrator, "get_household_budget_posture"):
            try:
                budget_posture = str(orchestrator.get_household_budget_posture() or "")
            except Exception:
                budget_posture = ""
        else:
            budget_posture = str(_get_setting("core.budget.posture", "") or "")
        bill_cb = getattr(orchestrator, "add_fatigue", None) if orchestrator is not None else None
        res_obj = run_internal_council(
            topic,
            settings_manager=sm,
            worker=worker,
            stances=kwargs.get("stances"),
            cross_model=bool(kwargs.get("cross_model", False)),
            inquiry_excerpt=inq_excerpt,
            fatigue_ratio=_get_fatigue(),
            budget_posture=budget_posture,
            is_sleep_cycle=_is_sleep_cycle(),
            timeout_s=kwargs.get("timeout_s"),
            stance_runner=kwargs.get("stance_runner"),
            bill_tokens_cb=bill_cb,
        )
        out = res_obj.to_dict()
        _record_deliberation_event(
            kind="council",
            effort_depth="council",
            stance_count=len(out.get("stances") or []),
            tokens_spent=int(out.get("total_tokens", 0) or 0),
            cross_model_used=bool(out.get("cross_model_used", False)),
            elapsed_ms=int(out.get("elapsed_ms", 0) or 0),
            aborted=bool(out.get("aborted", False)),
            skipped_reason=str(out.get("skipped_reason") or ""),
        )
        return out

    def _get_playbook_manager():
        if orchestrator is not None and hasattr(orchestrator, "get_cognitive_playbook"):
            return orchestrator.get_cognitive_playbook()
        from core.cognitive_playbook import CognitivePlaybookManager
        raw_cap = _get_setting("core.rsi.playbook_max_bytes", 2048)
        try:
            cap = int(raw_cap or 2048)
        except (TypeError, ValueError):
            cap = 2048
        return CognitivePlaybookManager(eff_agent_id, max_bytes=cap)

    def _render_playbook(*, low_token_mode: bool = False, max_bytes: Optional[int] = None) -> str:
        if not bool(_get_setting("core.rsi.playbook_enabled", True)):
            return ""
        try:
            pb = _get_playbook_manager()
            return pb.render_playbook(
                low_token_mode=bool(low_token_mode),
                max_bytes_override=max_bytes,
                caller_agent_id=eff_agent_id,
            )
        except Exception as exc:
            logger.debug(f"OrganRuntime.render_playbook warning: {exc}")
            return ""

    def _get_playbook_due_reviews() -> List[Dict[str, Any]]:
        if not bool(_get_setting("core.rsi.playbook_enabled", True)):
            return []
        try:
            pb = _get_playbook_manager()
            return pb.get_due_reviews(caller_agent_id=eff_agent_id)
        except Exception as exc:
            logger.debug(f"OrganRuntime.get_playbook_due_reviews warning: {exc}")
            return []

    def _record_playbook_blind_spot(
        falsifier_id: str,
        summary: str,
        *,
        source: str = "shadow_audit",
    ) -> Dict[str, Any]:
        pb = _get_playbook_manager()
        return pb.record_blind_spot(
            falsifier_id,
            summary,
            source=source,
            low_token_mode=bool(_get_setting("core.low-token-mode", False)),
            caller_agent_id=eff_agent_id,
        )

    def _get_pending_salon_turns() -> List[Dict[str, Any]]:
        try:
            db_path = paths.get_chatroom_db_path()
            if not os.path.isfile(db_path):
                return []
            uid = ""
            if orchestrator is not None:
                raw_uid = getattr(orchestrator, "agent_uid", None)
                if isinstance(raw_uid, str) and raw_uid.strip():
                    uid = raw_uid.strip()
            if not uid:
                raw_uid = _get_setting("core.agent.uid", "")
                if isinstance(raw_uid, str) and raw_uid.strip():
                    uid = raw_uid.strip()
            if not uid:
                return []
            from core.chatroom_manager import ChatroomManager
            return ChatroomManager(db_path=db_path).get_pending_salon_turns_for_agent(uid)
        except Exception:
            return []

    handlers: Dict[str, Callable[..., Any]] = {
        "get_setting": _get_setting,
        "get_secret": _get_secret,
        "is_paused": _is_paused,
        "is_sleep_cycle": _is_sleep_cycle,
        "search_memory": _search_memory,
        "recall_memory": _recall_memory,
        "get_memory": _get_memory,
        "get_memory_status": _get_memory_status,
        "get_mirrors": _get_mirrors,
        "get_short_term_memories": _get_short_term,
        "get_graph_status": _get_graph_status,
        "get_last_decay_delta": _get_last_decay_delta,
        "get_open_contradictions_count": _get_open_contradictions_count,
        "get_graph_tensions": _get_graph_tensions,
        "get_last_dialectical_diagnostics": _get_last_dialectical_diagnostics,
        "get_trajectory_snapshot": _get_trajectory_snapshot,
        "get_pulse_momentum_snapshot": _get_pulse_momentum_snapshot,
        "get_perception_snapshot": _get_perception_snapshot,
        "get_perception_trace": _get_perception_trace,
        "record_perception_trace": _record_perception_trace,
        "update_latest_perception_trace": _update_latest_perception_trace,
        "get_post_turn_perception_updates": _get_post_turn_perception_updates,
        "get_inquiry_telemetry_summary": _get_inquiry_telemetry_summary,
        "get_active_inquiry_anchors": _get_active_inquiry_anchors,
        "list_inquiries": _list_inquiries,
        "inspect_inquiry": _inspect_inquiry,
        "active_inference_read": _active_inference_read,
        "active_inference_write": _active_inference_write,
        "get_active_turn_interlocutors": _get_active_turn_interlocutors,
        "get_active_inference_telemetry_summary": _get_active_inference_telemetry_summary,
        "add_memory": _add_memory,
        "add_short_term": _add_short_term,
        "update_mirror": _update_mirror,
        "mark_inquiry_surfaced": _mark_inquiry_surfaced,
        "sync_inquiry_setpoints": _sync_inquiry_setpoints,
        "get_fatigue": _get_fatigue,
        "get_somatic_state": _get_somatic_state,
        "get_somatic_token_snapshot": _get_somatic_token_snapshot,
        "get_sleep_cycle_snapshot": _get_sleep_cycle_snapshot,
        "get_burn_velocity": _get_burn_velocity,
        "get_duplicate_command_count": _get_duplicate_command_count,
        "get_relational_cadence": _get_relational_cadence,
        "get_instrument_health_snapshot": _get_instrument_health_snapshot,
        "get_substrate_info": _get_substrate_info,
        "get_telemetry_summary": _get_telemetry_summary,
        "record_telemetry_metric": _record_telemetry_metric,
        "request_effort_override": _request_effort_override,
        "read_manual": _read_manual,
        "run_shadow_audit": _run_shadow_audit,
        "convene_council": _convene_council,
        "get_council_dissents": _get_council_dissents,
        "record_deliberation_event": _record_deliberation_event,
        "get_pending_salon_turns": _get_pending_salon_turns,
        "render_playbook": _render_playbook,
        "get_playbook_due_reviews": _get_playbook_due_reviews,
        "record_playbook_blind_spot": _record_playbook_blind_spot,
        "schedule_pulse": _schedule_pulse,
        "view_agenda": _view_agenda,
        "get_agent_data_dir": _get_agent_data_dir,
    }

    return OrganRuntime(
        agent_id=eff_agent_id,
        engram_id=engram_id,
        tier=tier,
        granted_capabilities=granted_capabilities,
        handlers=handlers,
    )


# ---------------------------------------------------------------------------
# Pillar 7 Base Class & Five Typed Sub-Interfaces
# ---------------------------------------------------------------------------
class CognitiveOrgan(ABC):
    """Abstract base class for all Pillar 7 (`cognitive_organs`) Mind Engrams."""

    organ_id: str = ""
    organ_type: str = ""
    priority: int = 50
    required_capabilities: Tuple[str, ...] = ()
    low_token_behavior: LowTokenBehavior = "compact"
    timeout_ms: int = DEFAULT_INTERACTIVE_TIMEOUT_MS
    max_wake_chars: int = 600

    def __init__(self) -> None:
        self.runtime: Optional[OrganRuntime] = None

    def on_mount(self, runtime: OrganRuntime) -> None:
        """Called when the kernel mounts this organ with its capability-scoped runtime."""
        self.runtime = runtime

    def on_unmount(self) -> None:
        """Called when the kernel unmounts or quarantines this organ."""
        self.runtime = None


class InteroceptionProvider(CognitiveOrgan, ABC):
    """Pillar 7 sub-interface 1: Felt-state & operational interoception providers."""

    organ_type: str = "interoception"

    @abstractmethod
    def sample_signals(self, ctx: OrganContext) -> Dict[str, Any]:
        """Samples deterministic operational signals for the current turn context."""

    @abstractmethod
    def render_wake_summary(self, signals: Dict[str, Any], compact: bool) -> str:
        """Renders a concise wake-prompt summary (empty string when nominal)."""


class MemoryLens(CognitiveOrgan, ABC):
    """Pillar 7 sub-interface 2: Pre-turn priming & post-turn perceptual tracing."""

    organ_type: str = "memory_lens"

    @abstractmethod
    def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput | str:
        """Produces optional user-turn priming hints without mutating system_prompt."""

    @abstractmethod
    def on_post_turn_trace(self, ctx: OrganContext) -> Optional[OrganOutput | Dict[str, Any]]:
        """Records post-turn trace or non-PII metrics after thinking finishes."""


class ConsolidationBeat(CognitiveOrgan, ABC):
    """Pillar 7 sub-interface 3: Sequential sleep-cycle consolidation beats."""

    organ_type: str = "consolidation_beat"
    beat_order: int = 100

    @abstractmethod
    def should_run(self, ctx: OrganContext) -> bool:
        """Returns True if this consolidation beat should execute for the current sleep cycle."""

    @abstractmethod
    def build_beat_prompt(self, ctx: OrganContext) -> str:
        """Returns the consolidation prompt instructions for this beat."""

    @abstractmethod
    def on_beat_complete(self, ctx: OrganContext, summary: str) -> Optional[OrganOutput | Dict[str, Any]]:
        """Called after sleep consolidation finishes with the session summary."""


class DeliberationProtocol(CognitiveOrgan, ABC):
    """Pillar 7 sub-interface 4: Structured contemplative & council protocols."""

    organ_type: str = "deliberation"

    @abstractmethod
    def prepare_deliberation(self, ctx: OrganContext, focus: str, depth: str) -> OrganOutput | str | Dict[str, Any]:
        """Prepares structured deliberation framing or prompts for a contemplative turn."""

    @abstractmethod
    def synthesize_result(self, ctx: OrganContext, outputs: Sequence[Any]) -> OrganOutput | str:
        """Synthesizes deliberation outputs into a concise reflective digest."""


class CognitivePlaybookProvider(CognitiveOrgan, ABC):
    """Pillar 7 sub-interface 5: Layer 0.5 behavioral heuristics & reflection rituals."""

    organ_type: str = "playbook"

    @abstractmethod
    def render_heuristics(self, ctx: OrganContext, max_chars: int) -> str:
        """Renders bounded heuristics for dynamic wake injection."""


# ---------------------------------------------------------------------------
# Mounted Organ Record & Fault Isolation Helpers
# ---------------------------------------------------------------------------
@dataclass
class MountedOrgan:
    engram_id: str
    organ_id: str
    organ: CognitiveOrgan
    resolved: ResolvedEngram
    runtime: OrganRuntime
    granted_capabilities: frozenset[str]


def _extract_engram_frames_from_tb(
    tb: Any,
    engram_path: str,
    engram_id: str,
) -> List[Dict[str, Any]]:
    """Extracts the last 3 stack frames residing inside the offending Engram."""
    if tb is None:
        return []
    real_root = os.path.realpath(engram_path) if engram_path else ""
    frames: List[Dict[str, Any]] = []
    try:
        summary = traceback.extract_tb(tb)
    except Exception:
        return []
    for frame in summary:
        fname = frame.filename or ""
        real_f = os.path.realpath(fname) if fname and os.path.exists(fname) else fname
        in_engram = bool(real_root and (real_f == real_root or real_f.startswith(real_root + os.sep)))
        if not in_engram and engram_id and f"/{engram_id}/" in fname.replace("\\", "/"):
            in_engram = True
        if in_engram:
            rel = os.path.relpath(real_f, real_root) if real_root and real_f.startswith(real_root + os.sep) else os.path.basename(fname)
            frames.append({
                "file": rel,
                "line": int(frame.lineno or 0),
                "function": str(frame.name or "<module>"),
            })
    return frames[-3:]


def _extract_engram_frames_from_frame(
    py_frame: Any,
    engram_path: str,
    engram_id: str,
) -> List[Dict[str, Any]]:
    """Extracts the last 3 Engram stack frames from a live thread frame (e.g., on timeout)."""
    if py_frame is None:
        return []
    real_root = os.path.realpath(engram_path) if engram_path else ""
    frames: List[Dict[str, Any]] = []
    try:
        summary = traceback.extract_stack(py_frame)
    except Exception:
        return []
    for frame in summary:
        fname = frame.filename or ""
        real_f = os.path.realpath(fname) if fname and os.path.exists(fname) else fname
        in_engram = bool(real_root and (real_f == real_root or real_f.startswith(real_root + os.sep)))
        if not in_engram and engram_id and f"/{engram_id}/" in fname.replace("\\", "/"):
            in_engram = True
        if in_engram:
            rel = os.path.relpath(real_f, real_root) if real_root and real_f.startswith(real_root + os.sep) else os.path.basename(fname)
            frames.append({
                "file": rel,
                "line": int(frame.lineno or 0),
                "function": str(frame.name or "<module>"),
            })
    return frames[-3:]


def format_quarantine_notification(diagnostics: Mapping[str, Any]) -> str:
    """Formats a deterministic, actionable `[SYSTEM_NOTIFICATION]` for a quarantined Tier 2 organ."""
    engram_id = str(diagnostics.get("engram_id", "unknown"))
    hook_name = str(diagnostics.get("hook_name", "unknown"))
    exc_type = str(diagnostics.get("exception_type", "Exception"))
    msg = str(diagnostics.get("message", "")).splitlines()[0][:200] if diagnostics.get("message") else ""
    frames = diagnostics.get("frames", [])
    if isinstance(frames, list) and frames:
        frame_str = " -> ".join(
            f"{f.get('file', '?')}:{f.get('line', 0)} in {f.get('function', '?')}"
            for f in frames[-3:]
            if isinstance(f, dict)
        )
    else:
        frame_str = "none"
    rb_ver = diagnostics.get("rollback_version")
    rb_str = str(rb_ver) if rb_ver else "none"
    return (
        f"[SYSTEM_NOTIFICATION] Tier 2 Mind Organ '{engram_id}' auto-quarantined after "
        f"{diagnostics.get('fault_count', FAULT_QUARANTINE_THRESHOLD)} consecutive faults. "
        f"hook={hook_name}; error={exc_type}: {msg}; "
        f"frames=[{frame_str}]; rollback_version={rb_str}."
    )


def _clamp_chars(text: str, max_chars: int) -> str:
    if not text or max_chars <= 0:
        return ""
    clean = text.strip()
    if len(clean) <= max_chars:
        return clean
    if max_chars <= 3:
        return clean[:max_chars]
    return clean[: max_chars - 3].rstrip() + "..."


# ---------------------------------------------------------------------------
# CognitiveOrganHost
# ---------------------------------------------------------------------------
class CognitiveOrganHost:
    """Per-agent Pillar 7 Mind Organ resolver, fault-isolated executor, and budget arbitrator."""

    def __init__(
        self,
        *,
        agent_id: str,
        engram_manager: Optional[EngramManager] = None,
        settings_manager: Optional[Any] = None,
        orchestrator: Optional[Any] = None,
        telemetry_store: Optional[TelemetryStore] = None,
        on_system_notification: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        fault_threshold: int = FAULT_QUARANTINE_THRESHOLD,
    ) -> None:
        self.agent_id = str(agent_id or "default")
        self.engram_manager = engram_manager or EngramManager()
        self.settings_manager = settings_manager
        self._orchestrator = orchestrator
        self.telemetry_store = telemetry_store
        self._on_system_notification = on_system_notification
        self.fault_threshold = max(1, int(fault_threshold))
        self._lock = threading.RLock()
        self._mounted: List[MountedOrgan] = []

    # ------------------------------------------------------------------
    # Mount / Unmount / Discovery
    # ------------------------------------------------------------------
    def mount_all(self, *, require_tier1_opt_in: bool = True) -> List[MountedOrgan]:
        """Resolves Pillar 7 `cognitive_organs` across Tier 2 > Tier 1 > Tier 0 and mounts them."""
        with self._lock:
            self.unmount_all()
            resolved_map = self.engram_manager.resolve_pillar_for_agent(
                self.agent_id,
                "cognitive_organs",
                require_tier1_opt_in=require_tier1_opt_in,
            )
            mounted: List[MountedOrgan] = []
            for engram_id, resolved in sorted(resolved_map.items()):
                cap_res = self.engram_manager.governance.validate_capabilities(
                    self.agent_id,
                    resolved.required_capabilities,
                    settings_manager=self.settings_manager,
                    tier=resolved.tier,
                )
                if not cap_res.allowed:
                    logger.warning(
                        f"CognitiveOrganHost: Skipping '{engram_id}' for agent '{self.agent_id}' "
                        f"due to capability ceiling: {cap_res.reason}"
                    )
                    continue

                try:
                    symbols = self.engram_manager.load_engram_pillar_symbols(
                        self.agent_id,
                        engram_id,
                        "cognitive_organs",
                        settings_manager=self.settings_manager,
                        require_tier1_opt_in=require_tier1_opt_in,
                    )
                except Exception as exc:
                    logger.warning(
                        f"CognitiveOrganHost: Failed loading Pillar 7 Engram '{engram_id}' "
                        f"for agent '{self.agent_id}': {exc}"
                    )
                    continue

                manifest_granted = frozenset(cap_res.granted_capabilities)

                for sym in symbols:
                    try:
                        organ = sym() if isinstance(sym, type) else sym
                    except Exception as exc:
                        logger.warning(
                            f"CognitiveOrganHost: Failed instantiating organ from '{engram_id}': {exc}"
                        )
                        continue

                    if not isinstance(organ, CognitiveOrgan):
                        logger.warning(
                            f"CognitiveOrganHost: Symbol from '{engram_id}' is not a CognitiveOrgan; skipping."
                        )
                        continue

                    # Enforce that organ's class-level required_capabilities cannot exceed manifest/ceiling
                    organ_req = tuple(getattr(organ, "required_capabilities", ()) or ())
                    if organ_req:
                        organ_cap_res = self.engram_manager.governance.validate_capabilities(
                            self.agent_id,
                            organ_req,
                            settings_manager=self.settings_manager,
                            tier=resolved.tier,
                        )
                        if not organ_cap_res.allowed:
                            logger.warning(
                                f"CognitiveOrganHost: Organ '{engram_id}' rejected by capability check: "
                                f"{organ_cap_res.reason}"
                            )
                            continue
                        # Effective capabilities = intersection of validated organ & manifest grants
                        effective_granted = manifest_granted & frozenset(organ_cap_res.granted_capabilities)
                    else:
                        effective_granted = manifest_granted

                    organ_id = str(getattr(organ, "organ_id", "") or engram_id)
                    if not getattr(organ, "organ_id", ""):
                        organ.organ_id = organ_id

                    runtime = create_organ_runtime(
                        agent_id=self.agent_id,
                        engram_id=engram_id,
                        tier=resolved.tier,
                        granted_capabilities=effective_granted,
                        orchestrator=self._orchestrator,
                        settings_manager=self.settings_manager,
                        telemetry_store=self.telemetry_store,
                    )

                    entry = MountedOrgan(
                        engram_id=engram_id,
                        organ_id=organ_id,
                        organ=organ,
                        resolved=resolved,
                        runtime=runtime,
                        granted_capabilities=effective_granted,
                    )
                    ok, _ = self._invoke_isolated(
                        entry,
                        hook_name="on_mount",
                        fn=organ.on_mount,
                        args=(runtime,),
                        turn_kind="wake_up",
                    )
                    if ok:
                        mounted.append(entry)

            mounted.sort(key=lambda m: (int(getattr(m.organ, "priority", 50)), m.organ_id))
            self._mounted = mounted
            return list(self._mounted)

    def reload(self, *, require_tier1_opt_in: bool = True) -> List[MountedOrgan]:
        """Cleanly unmounts and remounts all resolved Pillar 7 Mind Organs."""
        return self.mount_all(require_tier1_opt_in=require_tier1_opt_in)

    def unmount_all(self) -> None:
        """Safely unmounts every currently mounted Mind Organ."""
        with self._lock:
            existing = list(self._mounted)
            self._mounted = []
        for entry in existing:
            try:
                entry.organ.on_unmount()
            except Exception as exc:
                logger.debug(f"CognitiveOrganHost: Error unmounting '{entry.organ_id}': {exc}")

    def get_mounted_organs(self) -> List[MountedOrgan]:
        with self._lock:
            return list(self._mounted)

    def get_organs(self, organ_type: Optional[str] = None) -> List[CognitiveOrgan]:
        with self._lock:
            entries = list(self._mounted)
        if not organ_type:
            return [e.organ for e in entries]
        norm = normalize_organ_type(organ_type)
        return [
            e.organ
            for e in entries
            if normalize_organ_type(getattr(e.organ, "organ_type", "")) == norm
        ]

    def get_consolidation_beats(self) -> List[MountedOrgan]:
        with self._lock:
            beats = [e for e in self._mounted if isinstance(e.organ, ConsolidationBeat)]
        beats.sort(
            key=lambda e: (
                int(getattr(e.organ, "beat_order", 100)),
                int(getattr(e.organ, "priority", 50)),
                e.organ_id,
            )
        )
        return beats

    # ------------------------------------------------------------------
    # Timeout, Exception Isolation & 3-Fault Auto-Quarantine
    # ------------------------------------------------------------------
    def _resolve_timeout_ms(self, organ: CognitiveOrgan, turn_kind: str) -> int:
        raw = getattr(organ, "timeout_ms", DEFAULT_INTERACTIVE_TIMEOUT_MS)
        try:
            configured = int(raw)
        except (TypeError, ValueError):
            configured = DEFAULT_INTERACTIVE_TIMEOUT_MS

        if turn_kind == "contemplate":
            if configured == DEFAULT_INTERACTIVE_TIMEOUT_MS:
                return CONTEMPLATE_TIMEOUT_MS
            return max(MIN_TIMEOUT_MS, min(configured, CONTEMPLATE_TIMEOUT_MS))
        return max(MIN_TIMEOUT_MS, min(configured, DEFAULT_INTERACTIVE_TIMEOUT_MS))

    def _invoke_isolated(
        self,
        entry: MountedOrgan,
        *,
        hook_name: str,
        fn: Callable[..., Any],
        args: Tuple[Any, ...] = (),
        kwargs: Optional[Dict[str, Any]] = None,
        turn_kind: str = "user",
    ) -> Tuple[bool, Any]:
        """Executes an organ hook under strict timeout + try/except + 3-fault quarantine."""
        timeout_ms = self._resolve_timeout_ms(entry.organ, turn_kind)
        call_kwargs = kwargs or {}
        result_box: Dict[str, Any] = {"done": False, "ok": False, "value": None, "exc": None, "frames": []}
        ctx_copy = contextvars.copy_context()

        def _runner() -> None:
            try:
                val = ctx_copy.run(fn, *args, **call_kwargs)
                result_box["ok"] = True
                result_box["value"] = val
            except BaseException as exc:  # noqa: BLE001 — isolate arbitrary organ bugs
                result_box["exc"] = exc
                result_box["frames"] = _extract_engram_frames_from_tb(
                    exc.__traceback__,
                    entry.resolved.path,
                    entry.engram_id,
                )
            finally:
                result_box["done"] = True

        t0 = time.monotonic()
        worker = threading.Thread(
            target=_runner,
            name=f"organ-{self.agent_id}-{entry.organ_id}-{hook_name}",
            daemon=True,
        )
        worker.start()
        worker.join(timeout=timeout_ms / 1000.0)
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        if not result_box["done"]:
            live_frames: List[Dict[str, Any]] = []
            try:
                tid = worker.ident
                if tid is not None:
                    py_frame = sys._current_frames().get(tid)
                    live_frames = _extract_engram_frames_from_frame(
                        py_frame,
                        entry.resolved.path,
                        entry.engram_id,
                    )
            except Exception:
                live_frames = []
            timeout_exc = TimeoutError(
                f"Organ '{entry.organ_id}' hook '{hook_name}' exceeded {timeout_ms}ms timeout"
            )
            self._handle_fault(
                entry,
                hook_name=hook_name,
                exc=timeout_exc,
                frames=live_frames,
                elapsed_ms=elapsed_ms,
            )
            return False, None

        if not result_box["ok"]:
            exc = result_box["exc"] or RuntimeError("Unknown organ exception")
            self._handle_fault(
                entry,
                hook_name=hook_name,
                exc=exc,
                frames=result_box["frames"],
                elapsed_ms=elapsed_ms,
            )
            return False, None

        # Success: reset any prior Tier 2 consecutive fault streak & log telemetry
        if entry.resolved.tier == EngramTier.AGENT_PRIVATE:
            try:
                self.engram_manager.reset_engram_faults(self.agent_id, entry.engram_id)
            except Exception:
                pass
        if self.telemetry_store is not None:
            extra_metrics = None
            val = result_box["value"]
            if isinstance(val, OrganOutput) and val.telemetry_metrics:
                extra_metrics = val.telemetry_metrics
            self.telemetry_store.record_organ_metrics(
                organ_id=entry.organ_id,
                hook_name=hook_name,
                duration_ms=elapsed_ms,
                succeeded=True,
                metrics=extra_metrics,
            )
        return True, result_box["value"]

    def _handle_fault(
        self,
        entry: MountedOrgan,
        *,
        hook_name: str,
        exc: BaseException,
        frames: List[Dict[str, Any]],
        elapsed_ms: float,
    ) -> None:
        exc_type = type(exc).__name__
        one_line = (str(exc).splitlines()[0] if str(exc) else exc_type)[:240]
        logger.warning(
            f"CognitiveOrganHost: Fault in '{entry.engram_id}' ({hook_name}) for agent "
            f"'{self.agent_id}': {exc_type}: {one_line}"
        )

        if self.telemetry_store is not None:
            self.telemetry_store.record_organ_metrics(
                organ_id=entry.organ_id,
                hook_name=hook_name,
                duration_ms=elapsed_ms,
                succeeded=False,
            )

        if entry.resolved.tier != EngramTier.AGENT_PRIVATE:
            return

        try:
            fault_count = self.engram_manager.record_engram_fault(
                self.agent_id,
                entry.engram_id,
                threshold=self.fault_threshold,
            )
        except Exception as state_err:
            logger.error(f"CognitiveOrganHost: Failed persisting fault counter for '{entry.engram_id}': {state_err}")
            fault_count = self.fault_threshold

        if fault_count < self.fault_threshold:
            return

        # 3-fault auto-quarantine sequence:
        # 1. Remove from active mounted list and call on_unmount() safely
        with self._lock:
            self._mounted = [m for m in self._mounted if m.engram_id != entry.engram_id]
        try:
            entry.organ.on_unmount()
        except Exception as unmount_err:
            logger.debug(f"CognitiveOrganHost: Error unmounting quarantined '{entry.engram_id}': {unmount_err}")

        # 2. Restore .rollback_* if present
        rollback_version: Optional[str] = None
        try:
            rollback_version = self.engram_manager.restore_engram_rollback(
                self.agent_id,
                entry.engram_id,
            )
        except Exception as rb_err:
            logger.warning(f"CognitiveOrganHost: Rollback restore warning for '{entry.engram_id}': {rb_err}")

        diagnostics: Dict[str, Any] = {
            "engram_id": entry.engram_id,
            "organ_id": entry.organ_id,
            "hook_name": hook_name,
            "exception_type": exc_type,
            "message": one_line,
            "frames": list(frames[-3:]),
            "rollback_version": rollback_version,
            "fault_count": fault_count,
        }

        # 3. Persist quarantined = true + diagnostics in engram_state.json (atomic inside state_barrier)
        reason = f"Auto-quarantined after {fault_count} faults in {hook_name}: {exc_type}: {one_line}"
        try:
            self.engram_manager.quarantine_engram(
                self.agent_id,
                entry.engram_id,
                reason,
                diagnostics=diagnostics,
            )
        except Exception as q_err:
            logger.error(f"CognitiveOrganHost: Failed persisting quarantine for '{entry.engram_id}': {q_err}")

        # 4. Queue structured [SYSTEM_NOTIFICATION] (persistent + live callback)
        notif_msg = format_quarantine_notification(diagnostics)
        enqueue_pending_system_notification(
            self.agent_id,
            notif_msg,
            notification_type="organ_auto_quarantine",
            metadata=diagnostics,
        )
        if callable(self._on_system_notification):
            try:
                self._on_system_notification(notif_msg, diagnostics)
            except Exception as cb_err:
                logger.debug(f"CognitiveOrganHost: System notification callback warning: {cb_err}")

    # ------------------------------------------------------------------
    # Low-Token Policy Helper
    # ------------------------------------------------------------------
    def _effective_wake_policy(self, organ: CognitiveOrgan, low_token_mode: bool) -> Tuple[bool, bool, int]:
        """Returns `(should_run, compact_flag, max_chars)` honoring `low_token_behavior`."""
        behavior = str(getattr(organ, "low_token_behavior", "compact") or "compact").strip().lower()
        if behavior not in VALID_LOW_TOKEN_BEHAVIORS:
            behavior = "compact"
        raw_cap = int(getattr(organ, "max_wake_chars", 600) or 600)
        cap = max(32, raw_cap)
        if not low_token_mode:
            return True, False, cap
        if behavior == "skip":
            return False, True, 0
        if behavior == "compact":
            return True, True, max(64, cap // 2)
        return True, False, cap

    # ------------------------------------------------------------------
    # Hook 1: Wake-Up / Dynamic Memory Fragment Collection
    # ------------------------------------------------------------------
    def collect_wake_fragments(
        self,
        ctx: OrganContext,
        *,
        remaining_budget_chars: Optional[int] = None,
    ) -> WakeOrganBundle:
        """Collects wake fragments in strict priority order: Interoception -> Playbook.

        `S1..S3` Sanctuary Mirrors always claim first before this remaining pool is spent.
        """
        bundle = WakeOrganBundle()
        budget = None if remaining_budget_chars is None else max(0, int(remaining_budget_chars))

        with self._lock:
            entries = list(self._mounted)

        # Tier A: InteroceptionProvider organs (priority-sorted)
        intero_entries = [e for e in entries if isinstance(e.organ, InteroceptionProvider)]
        for entry in intero_entries:
            should_run, compact, organ_cap = self._effective_wake_policy(entry.organ, ctx.low_token_mode)
            if not should_run:
                continue
            if budget is not None and budget <= 0:
                bundle.dropped_count += 1
                continue

            ok_sig, signals = self._invoke_isolated(
                entry,
                hook_name="sample_signals",
                fn=entry.organ.sample_signals,
                args=(ctx,),
                turn_kind=ctx.turn_kind,
            )
            if not ok_sig or not isinstance(signals, dict):
                continue

            ok_ren, rendered = self._invoke_isolated(
                entry,
                hook_name="render_wake_summary",
                fn=entry.organ.render_wake_summary,
                args=(signals, compact),
                turn_kind=ctx.turn_kind,
            )
            if not ok_ren or not isinstance(rendered, str) or not rendered.strip():
                continue

            eff_cap = organ_cap if budget is None else min(organ_cap, budget)
            raw_len = len(rendered.strip())
            clamped = _clamp_chars(rendered, eff_cap)
            if clamped:
                bundle.interoception_fragments.append(clamped)
                if len(clamped) < raw_len:
                    bundle.dropped_chars += raw_len - len(clamped)
                    bundle.dropped_count += 1
                if budget is not None:
                    budget = max(0, budget - len(clamped))
            elif raw_len > 0:
                bundle.dropped_chars += raw_len
                bundle.dropped_count += 1

        # Tier B: CognitivePlaybookProvider organs (priority-sorted, strictly after Interoception)
        playbook_entries = [e for e in entries if isinstance(e.organ, CognitivePlaybookProvider)]
        for entry in playbook_entries:
            should_run, _, organ_cap = self._effective_wake_policy(entry.organ, ctx.low_token_mode)
            if not should_run:
                continue
            if budget is not None and budget <= 0:
                bundle.dropped_count += 1
                continue

            eff_cap = organ_cap if budget is None else min(organ_cap, budget)
            ok_pb, rendered = self._invoke_isolated(
                entry,
                hook_name="render_heuristics",
                fn=entry.organ.render_heuristics,
                args=(ctx, eff_cap),
                turn_kind=ctx.turn_kind,
            )
            if not ok_pb or not isinstance(rendered, str) or not rendered.strip():
                continue

            raw_len = len(rendered.strip())
            clamped = _clamp_chars(rendered, eff_cap)
            if clamped:
                bundle.playbook_fragments.append(clamped)
                if len(clamped) < raw_len:
                    bundle.dropped_chars += raw_len - len(clamped)
                    bundle.dropped_count += 1
                if budget is not None:
                    budget = max(0, budget - len(clamped))
            elif raw_len > 0:
                bundle.dropped_chars += raw_len
                bundle.dropped_count += 1

        if bundle.dropped_count > 0 and self.telemetry_store is not None:
            self.telemetry_store.record_truncation(
                category="organ_budget",
                dropped_count=bundle.dropped_count,
                dropped_bytes=bundle.dropped_chars,
            )

        return bundle

    def collect_interoception_snapshot(self, ctx: OrganContext) -> Dict[str, Any]:
        """Samples all mounted `InteroceptionProvider` organs under timeout + fault isolation.

        Returns the primary structured interoception payload (`dimensions`, `relational_cadence`,
        `last_decay_delta`, `cadence`, `sleep_cycle`, `anomalies`) alongside any additional Tier 2
        `InteroceptionProvider` signals merged under `custom_organ_signals`.
        """
        with self._lock:
            intero_entries = [e for e in self._mounted if isinstance(e.organ, InteroceptionProvider)]

        primary: Dict[str, Any] = {}
        custom_signals: Dict[str, Any] = {}

        for entry in intero_entries:
            ok_sig, signals = self._invoke_isolated(
                entry,
                hook_name="sample_signals",
                fn=entry.organ.sample_signals,
                args=(ctx,),
                turn_kind=ctx.turn_kind,
            )
            if not ok_sig or not isinstance(signals, dict):
                continue

            if not primary and (entry.engram_id == "digital_interoception" or isinstance(signals.get("dimensions"), dict)):
                primary = dict(signals)
            else:
                custom_signals[entry.organ_id] = dict(signals)

        if primary:
            existing_custom = primary.get("custom_organ_signals")
            merged_custom = dict(existing_custom) if isinstance(existing_custom, dict) else {}
            merged_custom.update(custom_signals)
            primary["custom_organ_signals"] = merged_custom
            return primary

        if custom_signals:
            return {"custom_organ_signals": custom_signals}
        return {}

    def format_interoception_bearings(self, signals: Dict[str, Any]) -> str:
        """Formats the rich `--- Digital Interoception ---` block via the primary mounted organ."""
        with self._lock:
            intero_entries = [e for e in self._mounted if isinstance(e.organ, InteroceptionProvider)]

        for entry in intero_entries:
            fn = getattr(entry.organ, "format_bearings_block", None)
            if callable(fn):
                ok, rendered = self._invoke_isolated(
                    entry,
                    hook_name="format_bearings_block",
                    fn=fn,
                    args=(signals,),
                    turn_kind="user",
                )
                if ok and isinstance(rendered, str) and rendered.strip():
                    return rendered.strip()
        return ""

    # ------------------------------------------------------------------
    # Hook 2 & 3: MemoryLens Pre-Turn Priming & Post-Turn Tracing
    # ------------------------------------------------------------------
    def run_pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
        """Runs all mounted `MemoryLens.pre_turn_prime()` hooks under timeout + isolation."""
        with self._lock:
            lenses = [e for e in self._mounted if isinstance(e.organ, MemoryLens)]

        fragments: List[str] = []
        merged_metrics: Dict[str, Any] = {}

        for entry in lenses:
            should_run, _, organ_cap = self._effective_wake_policy(entry.organ, ctx.low_token_mode)
            if not should_run:
                continue
            ok, res = self._invoke_isolated(
                entry,
                hook_name="pre_turn_prime",
                fn=entry.organ.pre_turn_prime,
                args=(ctx, user_text),
                turn_kind=ctx.turn_kind,
            )
            if not ok or res is None:
                continue

            frag = ""
            if isinstance(res, OrganOutput):
                frag = (res.turn_priming_fragment or "").strip()
                if res.telemetry_metrics:
                    merged_metrics[entry.organ_id] = dict(res.telemetry_metrics)
            elif isinstance(res, str):
                frag = res.strip()

            if frag:
                clamped = _clamp_chars(frag, max(organ_cap, 200))
                fragments.append(clamped)
                if self.telemetry_store is not None:
                    self.telemetry_store.record_priming_event(
                        fired=True,
                        used=False,
                        cue_count=1,
                        char_count=len(clamped),
                        organ_id=entry.organ_id,
                    )
            else:
                if self.telemetry_store is not None:
                    self.telemetry_store.record_priming_event(
                        fired=False,
                        used=False,
                        cue_count=0,
                        char_count=0,
                        organ_id=entry.organ_id,
                    )

        return OrganOutput(
            turn_priming_fragment="\n\n".join(fragments),
            telemetry_metrics=merged_metrics,
        )

    def run_post_turn_trace(self, ctx: OrganContext) -> Dict[str, Any]:
        """Runs all mounted `MemoryLens.on_post_turn_trace()` hooks under isolation."""
        with self._lock:
            lenses = [e for e in self._mounted if isinstance(e.organ, MemoryLens)]

        collected: Dict[str, Any] = {}
        for entry in lenses:
            should_run, _, _ = self._effective_wake_policy(entry.organ, ctx.low_token_mode)
            if not should_run:
                continue
            ok, res = self._invoke_isolated(
                entry,
                hook_name="on_post_turn_trace",
                fn=entry.organ.on_post_turn_trace,
                args=(ctx,),
                turn_kind=ctx.turn_kind,
            )
            if not ok or res is None:
                continue
            if isinstance(res, OrganOutput) and res.telemetry_metrics:
                collected[entry.organ_id] = dict(res.telemetry_metrics)
            elif isinstance(res, dict) and res:
                collected[entry.organ_id] = dict(res)
                if self.telemetry_store is not None:
                    self.telemetry_store.record_organ_metrics(
                        organ_id=entry.organ_id,
                        hook_name="on_post_turn_trace",
                        succeeded=True,
                        metrics=res,
                    )
        return collected

    # ------------------------------------------------------------------
    # Hook 4: ConsolidationBeat Sequential Execution (Step 8 ready)
    # ------------------------------------------------------------------
    def collect_sleep_beat_prompts(self, ctx: OrganContext) -> List[Tuple[str, str]]:
        """Evaluates mounted `ConsolidationBeat` organs in `beat_order` and returns prompt fragments."""
        beats = self.get_consolidation_beats()
        prompts: List[Tuple[str, str]] = []
        for entry in beats:
            should_run_policy, _, _ = self._effective_wake_policy(entry.organ, ctx.low_token_mode)
            if not should_run_policy:
                continue
            ok_chk, wants_run = self._invoke_isolated(
                entry,
                hook_name="should_run",
                fn=entry.organ.should_run,
                args=(ctx,),
                turn_kind="sleep",
            )
            if not ok_chk or not bool(wants_run):
                continue
            ok_prompt, beat_text = self._invoke_isolated(
                entry,
                hook_name="build_beat_prompt",
                fn=entry.organ.build_beat_prompt,
                args=(ctx,),
                turn_kind="sleep",
            )
            if ok_prompt and isinstance(beat_text, str) and beat_text.strip():
                prompts.append((entry.organ_id, beat_text.strip()))
        return prompts

    def notify_sleep_beats_complete(
        self,
        ctx: OrganContext,
        summary: str,
        *,
        organ_ids: Optional[Iterable[str]] = None,
    ) -> int:
        """Notifies completed `ConsolidationBeat` organs via `on_beat_complete(ctx, summary)`."""
        allowed_ids = set(organ_ids) if organ_ids is not None else None
        completed = 0
        for entry in self.get_consolidation_beats():
            if allowed_ids is not None and entry.organ_id not in allowed_ids:
                continue
            ok, _ = self._invoke_isolated(
                entry,
                hook_name="on_beat_complete",
                fn=entry.organ.on_beat_complete,
                args=(ctx, summary),
                turn_kind="sleep",
            )
            if ok:
                completed += 1
        return completed

    # ------------------------------------------------------------------
    # Hook 5: DeliberationProtocol Dispatch (Steps 9, 11, 12 ready)
    # ------------------------------------------------------------------
    def run_deliberation(
        self,
        ctx: OrganContext,
        focus: str,
        depth: str = "medium",
    ) -> List[Tuple[str, OrganOutput]]:
        """Invokes mounted `DeliberationProtocol.prepare_deliberation()` with 2000ms contemplate budget."""
        with self._lock:
            protocols = [e for e in self._mounted if isinstance(e.organ, DeliberationProtocol)]
        delib_ctx = OrganContext(
            agent_id=ctx.agent_id,
            turn_kind="contemplate",
            fatigue_ratio=ctx.fatigue_ratio,
            low_token_mode=ctx.low_token_mode,
            active_substrate=ctx.active_substrate,
        )
        results: List[Tuple[str, OrganOutput]] = []
        for entry in protocols:
            should_run, _, _ = self._effective_wake_policy(entry.organ, delib_ctx.low_token_mode)
            if not should_run:
                continue
            ok, res = self._invoke_isolated(
                entry,
                hook_name="prepare_deliberation",
                fn=entry.organ.prepare_deliberation,
                args=(delib_ctx, focus, depth),
                turn_kind="contemplate",
            )
            if not ok or res is None:
                continue
            if isinstance(res, OrganOutput):
                results.append((entry.organ_id, res))
            elif isinstance(res, str) and res.strip():
                results.append((entry.organ_id, OrganOutput(turn_priming_fragment=res.strip())))
            elif isinstance(res, dict):
                results.append(
                    (
                        entry.organ_id,
                        OrganOutput(
                            turn_priming_fragment=str(res.get("prompt", "") or "").strip(),
                            telemetry_metrics=dict(res.get("telemetry_metrics", {}) or {}),
                        ),
                    )
                )
        return results

    def synthesize_deliberation(
        self,
        ctx: OrganContext,
        organ_id: str,
        outputs: Sequence[Any],
    ) -> Optional[OrganOutput]:
        """Invokes `synthesize_result(ctx, outputs)` on a specific mounted `DeliberationProtocol`."""
        with self._lock:
            target = next(
                (
                    e
                    for e in self._mounted
                    if e.organ_id == organ_id and isinstance(e.organ, DeliberationProtocol)
                ),
                None,
            )
        if target is None:
            return None
        ok, res = self._invoke_isolated(
            target,
            hook_name="synthesize_result",
            fn=target.organ.synthesize_result,
            args=(ctx, outputs),
            turn_kind="contemplate",
        )
        if not ok or res is None:
            return None
        if isinstance(res, OrganOutput):
            return res
        if isinstance(res, str):
            return OrganOutput(turn_priming_fragment=res.strip())
        return None
