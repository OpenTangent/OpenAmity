"""Three-Beat Sleep Consolidation Coordinator (Open Amity v0.4.0 Step 08).

Orchestrates Pillar 7 `ConsolidationBeat` Engrams resolved per `<agent_id>` via
`CognitiveOrganHost` / `EngramManager` directly on top of the live 30 Nov Autonomous
Sleep Cycle triggers (circadian quiet-hours sleep, deferred idle sleep latch
`after_idle_minutes`, manual `System_sleep`, and fatigue triggers):

- Phase 1 (Core Consolidation): `beat_1_factual` (`priority=10`, `beat_order=1`),
  `beat_2_empathy_cone` (`priority=20`, `beat_order=2`), and any custom Tier 2
  pre-graph `ConsolidationBeat` organs. Fail-closed on error (preserves
  `session_cache.json` and fatigue for retry; skips STM compaction).
- Fixed STM Compaction Order: Runs `compact_short_term_for_sleep(max_active=5)`
  *before* Beat 3, protecting 1 dedicated `waking_intuition` STM slot exempt from
  same-cycle eviction so Beat 3 synthesis survives into waking context.
- Pre-Beat-3 Graph Consolidation Pass (0 LLM tokens, under `state_barrier`):
  1. `step_temporal_decay()` -> captures `DecayDeltaSummary` & fading drawers.
  2. `consolidate_semantic_bridges()` -> reuses stored ChromaDB embeddings (zero
     re-embedding cost), excludes same-session/same-source pairs, captures pre-existing
     Hebbian topology and candidate bridge metadata.
  3. Scores novelty via:
     `min(1.0, cosine_sim * (1.0 if not had_direct_hebbian_edge else 0.35)
               * min(1.0, age_gap_days / 14.0 + (0.3 if wing_u != wing_v else 0.0))
               + (0.10 if connected_to_fading_drawer else 0.0))`
  4. Logs strictly non-PII numeric candidate novelty-score distribution into
     `telemetry.db` (`TelemetryStore`) for empirical threshold calibration.
  5. Pulls open high-weight (`>= 0.70`) `contradicts` tensions from `morpho_graph.db` v3.
  6. Builds bounded `RecombinationPayload` capped at `core.sleep.beat3_max_bridges`.
- Phase 2 (Divergent Reflective Synthesis): `beat_3_remote_recombination`
  (`priority=30`, `beat_order=3`, `low_token_behavior="skip"`) and any custom Tier 2
  post-graph `ConsolidationBeat` organs (strictly confined to `sleep_exempt=True` tools).
  Scoped to run at most once per full/circadian sleep (skipping rapid mid-day fatigue
  resets and emergency 100%-fatigue resets when `beat3_on_emergency=False`, plus
  `low-token-mode` and `conserve`/`cap_reached` household budget). Always offers an
  explicit anti-performance null-pass option and wakes cleanly on Beat 3 error/timeout
  without ever rolling back Beat 1/2 commits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from core.base_cognitive_worker import SubstrateSnapshot
from core.cognitive_organ import CognitiveOrganHost, ConsolidationBeat, MountedOrgan, OrganContext
from core.morphological_layer import WAKE_CONTRADICTION_MIN_WEIGHT
from core.state_barrier import state_barrier, state_root

logger = logging.getLogger("core.sleep_coordinator")

DEFAULT_SLEEP_SETTINGS: Dict[str, Any] = {
    "beat3_enabled": True,
    "beat3_on_emergency": False,
    "beat3_min_age_gap_days": 3,
    "beat3_min_novelty_score": 0.75,
    "beat3_max_bridges": 3,
}


def score_bridge_novelty(
    *,
    cosine_sim: float,
    had_direct_hebbian_edge: bool,
    age_gap_days: float,
    wing_a: str,
    wing_b: str,
    connected_to_fading_drawer: bool = False,
) -> float:
    """Computes calibrated novelty score in `[0.0, 1.0]` for a cross-session semantic bridge."""
    sim = max(0.0, min(1.0, float(cosine_sim)))
    hebbian_factor = 1.0 if not had_direct_hebbian_edge else 0.35
    wa = str(wing_a or "default").strip().lower() or "default"
    wb = str(wing_b or "default").strip().lower() or "default"
    wing_bonus = 0.3 if wa != wb else 0.0
    gap_days = max(0.0, float(age_gap_days))
    distance_factor = min(1.0, (gap_days / 14.0) + wing_bonus)
    fading_boost = 0.10 if connected_to_fading_drawer else 0.0
    score = min(1.0, sim * hebbian_factor * distance_factor + fading_boost)
    return round(max(0.0, score), 4)


def classify_full_sleep(
    *,
    trigger_source: str,
    reason: str = "",
    in_quiet_hours: bool = False,
    fatigue_ratio: float = 0.0,
    wake_hours: float = 0.0,
) -> Tuple[bool, bool]:
    """Classifies `(is_emergency_sleep, is_full_sleep)` for Beat 3 full/circadian scoping.

    - Emergency 100%-fatigue recovery resets (`hard_limit`): `(True, False)`
    - Pre-pause rapid consolidation (`pause`): `(False, False)`
    - Circadian overnight, quiet-hours sleep, deferred idle latch, manual `System_sleep` / GUI:
      `(False, True)`
    - Rapid mid-day fatigue reset (`autonomic_pressure` outside quiet hours with high fatigue
      and short wake window `< 6.0h`, or explicitly labeled rapid/mid-day): `(False, False)`
    """
    src = str(trigger_source or "agent_explicit").strip().lower()
    rsn = str(reason or "").strip().lower()

    if src == "hard_limit" or "100% context fatigue" in rsn or "100% fatigue" in rsn:
        return True, False
    if src == "pause":
        return False, False
    if src in ("autonomic_overnight", "manual_gui", "agent_explicit", "agent_deferred"):
        return False, True
    if src == "autonomic_pressure":
        if in_quiet_hours or "circadian" in rsn or "quiet-hours" in rsn or "overnight" in rsn:
            return False, True
        if "rapid" in rsn or "mid-day" in rsn or "midday" in rsn:
            return False, False
        if float(fatigue_ratio or 0.0) >= 0.75 and float(wake_hours or 0.0) < 6.0:
            return False, False
        return False, True
    return False, True


@dataclass
class RecombinationPayload:
    """Bounded Pre-Beat-3 payload containing remote cross-session bridges & open tensions."""

    novel_bridges: List[Dict[str, Any]] = field(default_factory=list)
    dialectical_tensions: List[Dict[str, Any]] = field(default_factory=list)
    decay_headline: str = ""
    active_inquiry: Optional[Dict[str, Any]] = None
    all_candidate_scores: List[float] = field(default_factory=list)
    min_novelty_threshold: float = 0.75
    fading_drawer_ids: List[str] = field(default_factory=list)
    graph_pass_error: Optional[str] = None

    def has_recombination_material(self) -> bool:
        return bool(self.novel_bridges or self.dialectical_tensions)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "novel_bridges": list(self.novel_bridges),
            "dialectical_tensions": list(self.dialectical_tensions),
            "decay_headline": self.decay_headline,
            "active_inquiry": self.active_inquiry,
        }


@dataclass
class BeatResult:
    """Outcome record for a single executed or skipped `ConsolidationBeat`."""

    beat_id: str
    beat_order: int = 100
    status: str = "completed"  # completed | skipped | null_pass | failed | timeout
    summary: str = ""
    writes_count: int = 0
    error: Optional[str] = None
    duration_ms: float = 0.0
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SleepContext:
    """Per-sleep-cycle execution context compatible with both `SleepContext` and `OrganContext` beats."""

    agent_id: str
    turn_kind: str = "sleep"
    fatigue_ratio: float = 0.0
    low_token_mode: bool = False
    active_substrate: Optional[SubstrateSnapshot] = None
    trigger_source: str = "agent_explicit"
    reason: str = ""
    is_emergency_sleep: bool = False
    is_full_sleep: bool = True
    in_quiet_hours: bool = False
    budget_posture: str = "unbounded"
    wake_hours: float = 0.0
    session_episodes: int = 0
    recombination_payload: Optional[RecombinationPayload] = None
    decay_summary: Optional[Dict[str, Any]] = None
    completed_beats: List[str] = field(default_factory=list)
    beat_results: Dict[str, BeatResult] = field(default_factory=dict)
    beat3_already_ran_this_sleep: bool = False
    sleep_settings: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_SLEEP_SETTINGS))
    pre_beat3_completed: bool = False
    stm_compacted: bool = False
    sleep_started_ts: float = 0.0
    beat3_outcome: str = ""  # synthesized | null_pass | skipped | error
    beat3_synthesized_count: int = 0
    beat3_skip_reason: str = ""
    phase1_beat_ids: List[str] = field(default_factory=list)
    phase2_beat_ids: List[str] = field(default_factory=list)
    active_perspectives: List[str] = field(default_factory=list)

    def to_organ_context(self) -> OrganContext:
        return OrganContext(
            agent_id=self.agent_id,
            turn_kind="sleep",
            fatigue_ratio=float(self.fatigue_ratio),
            low_token_mode=bool(self.low_token_mode),
            active_substrate=self.active_substrate,
        )


def format_beat3_wake_trace(ctx: Optional[SleepContext]) -> str:
    """Formats the concise 1-line local wake trace for Beat 3 (never sent via Speaker_*)."""
    if ctx is None:
        return "[Sleep Beat 3: skipped]"
    outcome = str(getattr(ctx, "beat3_outcome", "") or "").strip().lower()
    if outcome == "error":
        return "[Sleep Beat 3 skipped due to error/timeout]"
    if outcome == "synthesized":
        count = max(1, int(getattr(ctx, "beat3_synthesized_count", 1) or 1))
        noun = "bridge" if count == 1 else "bridges"
        return f"[Sleep Beat 3: synthesized {count} {noun}]"
    if outcome == "null_pass":
        return "[Sleep Beat 3: null-pass]"
    return "[Sleep Beat 3: skipped]"


def _format_decay_headline(decay_summary: Any) -> Tuple[str, List[str]]:
    """Extracts a concise 1-line decay headline and fading drawer IDs from `DecayDeltaSummary`."""
    if decay_summary is None:
        return "", []
    if hasattr(decay_summary, "to_dict"):
        d = decay_summary.to_dict()
    elif isinstance(decay_summary, dict):
        d = dict(decay_summary)
    else:
        return "", []

    elapsed_min = float(d.get("elapsed_minutes", 0.0) or 0.0)
    pruned = int(d.get("pruned_edges", 0) or 0)
    weakened = int(d.get("weakened_edges", 0) or 0)

    fading_ids: List[str] = []
    raw_tuples = d.get("top_faded_drawer_tuples")
    if isinstance(raw_tuples, list):
        for item in raw_tuples:
            if isinstance(item, (list, tuple)) and len(item) >= 1 and str(item[0]).strip():
                fading_ids.append(str(item[0]).strip())
    if not fading_ids:
        raw_top = d.get("top_faded_drawers")
        if isinstance(raw_top, list):
            for item in raw_top:
                if isinstance(item, (list, tuple)) and len(item) >= 1 and str(item[0]).strip():
                    fading_ids.append(str(item[0]).strip())
                elif isinstance(item, str) and item.strip():
                    fading_ids.append(item.strip().split(" ")[0])

    if elapsed_min <= 0.0 and pruned == 0 and weakened == 0:
        return "", fading_ids

    elapsed_h = elapsed_min / 60.0
    parts = [f"{elapsed_h:.1f}h elapsed"]
    if pruned > 0:
        parts.append(f"{pruned} bridge{'s' if pruned != 1 else ''} pruned")
    elif weakened > 0:
        parts.append(f"{weakened} edge{'s' if weakened != 1 else ''} weakened")
    return " | ".join(parts), fading_ids


def _resolve_sleep_settings(settings_manager: Any) -> Dict[str, Any]:
    if settings_manager is None:
        return dict(DEFAULT_SLEEP_SETTINGS)
    getter = getattr(settings_manager, "get_sleep_settings", None)
    if callable(getter):
        try:
            res = getter()
            if isinstance(res, dict):
                merged = dict(DEFAULT_SLEEP_SETTINGS)
                merged.update(res)
                return merged
        except Exception:
            pass

    def _get(key: str, default: Any) -> Any:
        try:
            val = settings_manager.get(key, default)
            return default if val is None else val
        except Exception:
            return default

    try:
        gap = max(0, min(365, int(_get("core.sleep.beat3_min_age_gap_days", 3))))
    except (TypeError, ValueError):
        gap = 3
    try:
        nov = max(0.0, min(1.0, float(_get("core.sleep.beat3_min_novelty_score", 0.75))))
    except (TypeError, ValueError):
        nov = 0.75
    try:
        max_b = max(1, min(10, int(_get("core.sleep.beat3_max_bridges", 3))))
    except (TypeError, ValueError):
        max_b = 3
    return {
        "beat3_enabled": bool(_get("core.sleep.beat3_enabled", True)),
        "beat3_on_emergency": bool(_get("core.sleep.beat3_on_emergency", False)),
        "beat3_min_age_gap_days": gap,
        "beat3_min_novelty_score": nov,
        "beat3_max_bridges": max_b,
    }


def _fallback_default_beats() -> List[ConsolidationBeat]:
    """Instantiates built-in Tier 0 sleep beats when no `CognitiveOrganHost` is mounted."""
    beats: List[ConsolidationBeat] = []
    try:
        from engrams.sleep_beats.beat_1_factual.engram.organ import FactualConsolidationBeat
        beats.append(FactualConsolidationBeat())
    except Exception:
        pass
    try:
        from engrams.sleep_beats.beat_2_empathy_cone.engram.organ import EmpathyConeConsolidationBeat
        beats.append(EmpathyConeConsolidationBeat())
    except Exception:
        pass
    try:
        from engrams.sleep_beats.beat_3_remote_recombination.engram.organ import RemoteBridgeRecombinationBeat
        beats.append(RemoteBridgeRecombinationBeat())
    except Exception:
        pass
    return beats


class SleepCycleCoordinator:
    """Modular Three-Beat Sleep Coordinator executing Pillar 7 `ConsolidationBeat` Engrams."""

    def __init__(
        self,
        *,
        agent_id: str,
        organ_host: Optional[CognitiveOrganHost] = None,
        settings_manager: Optional[Any] = None,
        mempalace_manager: Optional[Any] = None,
        telemetry_store: Optional[Any] = None,
        agent_dir: Optional[str] = None,
    ) -> None:
        self.agent_id = str(agent_id or "default")
        self.organ_host = organ_host
        self.settings_manager = settings_manager
        self.mempalace_manager = mempalace_manager
        self.telemetry_store = telemetry_store
        self.agent_dir = agent_dir

    def load_sleep_settings(self) -> Dict[str, Any]:
        return _resolve_sleep_settings(self.settings_manager)

    def create_context(
        self,
        *,
        trigger_source: str = "agent_explicit",
        reason: str = "",
        fatigue_ratio: float = 0.0,
        low_token_mode: bool = False,
        active_substrate: Optional[SubstrateSnapshot] = None,
        in_quiet_hours: bool = False,
        budget_posture: str = "unbounded",
        wake_hours: float = 0.0,
        session_episodes: int = 0,
        is_emergency_override: Optional[bool] = None,
        is_full_sleep_override: Optional[bool] = None,
        active_perspectives: Optional[Sequence[str]] = None,
    ) -> SleepContext:
        is_emergency, is_full = classify_full_sleep(
            trigger_source=trigger_source,
            reason=reason,
            in_quiet_hours=in_quiet_hours,
            fatigue_ratio=fatigue_ratio,
            wake_hours=wake_hours,
        )
        if is_emergency_override is not None:
            is_emergency = bool(is_emergency_override)
            if is_emergency:
                is_full = False
        if is_full_sleep_override is not None:
            is_full = bool(is_full_sleep_override)

        return SleepContext(
            agent_id=self.agent_id,
            turn_kind="sleep",
            fatigue_ratio=max(0.0, float(fatigue_ratio or 0.0)),
            low_token_mode=bool(low_token_mode),
            active_substrate=active_substrate,
            trigger_source=str(trigger_source or "agent_explicit"),
            reason=str(reason or ""),
            is_emergency_sleep=is_emergency,
            is_full_sleep=is_full,
            in_quiet_hours=bool(in_quiet_hours),
            budget_posture=str(budget_posture or "unbounded").strip().lower(),
            wake_hours=max(0.0, float(wake_hours or 0.0)),
            session_episodes=max(0, int(session_episodes or 0)),
            sleep_settings=self.load_sleep_settings(),
            sleep_started_ts=time.time(),
            active_perspectives=[str(p).strip() for p in (active_perspectives or ()) if str(p or "").strip()],
        )

    # ------------------------------------------------------------------
    # Beat Resolution & Isolated Invocation
    # ------------------------------------------------------------------
    def _resolve_beat_entries(self) -> List[Tuple[str, ConsolidationBeat, Optional[MountedOrgan]]]:
        """Returns `(organ_id, organ, mounted_entry_or_none)` sorted by `(beat_order, priority, organ_id)`."""
        entries: List[Tuple[str, ConsolidationBeat, Optional[MountedOrgan]]] = []
        if self.organ_host is not None and hasattr(self.organ_host, "get_consolidation_beats"):
            try:
                mounted_beats = self.organ_host.get_consolidation_beats() or []
            except Exception as exc:
                logger.warning(f"SleepCycleCoordinator: Error resolving mounted beats: {exc}")
                mounted_beats = []
            for m in mounted_beats:
                if isinstance(m, MountedOrgan) and isinstance(m.organ, ConsolidationBeat):
                    entries.append((m.organ_id, m.organ, m))

        if not entries:
            for beat in _fallback_default_beats():
                bid = str(getattr(beat, "organ_id", "") or type(beat).__name__)
                entries.append((bid, beat, None))

        entries.sort(
            key=lambda item: (
                int(getattr(item[1], "beat_order", 100)),
                int(getattr(item[1], "priority", 50)),
                item[0],
            )
        )
        return entries

    @staticmethod
    def _is_phase1_beat(organ: ConsolidationBeat) -> bool:
        order = int(getattr(organ, "beat_order", 100))
        prio = int(getattr(organ, "priority", 50))
        if order < 3:
            return True
        if order == 100 and prio < 25:
            return True
        return False

    def _invoke_hook(
        self,
        organ_id: str,
        organ: ConsolidationBeat,
        mounted: Optional[MountedOrgan],
        *,
        hook_name: str,
        fn: Any,
        args: Tuple[Any, ...],
    ) -> Tuple[bool, Any, Optional[str]]:
        if self.organ_host is not None and mounted is not None:
            ok, val = self.organ_host._invoke_isolated(
                mounted,
                hook_name=hook_name,
                fn=fn,
                args=args,
                turn_kind="sleep",
            )
            if ok:
                return True, val, None
            return False, None, f"Organ '{organ_id}' hook '{hook_name}' failed or timed out"
        try:
            return True, fn(*args), None
        except BaseException as exc:  # noqa: BLE001
            logger.warning(f"SleepCycleCoordinator: Direct hook '{hook_name}' error in '{organ_id}': {exc}")
            return False, None, f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _low_token_allows(organ: ConsolidationBeat, low_token_mode: bool) -> bool:
        if not low_token_mode:
            return True
        behavior = str(getattr(organ, "low_token_behavior", "compact") or "compact").strip().lower()
        return behavior != "skip"

    # ------------------------------------------------------------------
    # Phase 1: Beat 1 (Factual) + Beat 2 (Empathy Cone) + Pre-Graph Custom Beats
    # ------------------------------------------------------------------
    def _build_opening_text(self, ctx: SleepContext) -> str:
        reason_suffix = f" ({ctx.reason.strip()}). " if ctx.reason and ctx.reason.strip() else ". "
        src = ctx.trigger_source
        if src == "hard_limit":
            return (
                f"You have reached 100% context fatigue{reason_suffix}"
                "It is time for immediate Memory Consolidation (Sleep Cycle)."
            )
        if src == "pause":
            return (
                f"You are pausing{reason_suffix}"
                "It is time for Memory Consolidation (Sleep Cycle) before this session is archived."
            )
        if src == "manual_gui":
            return (
                f"A manual Memory Consolidation (Sleep Cycle) was initiated{reason_suffix}"
                "Consolidate and clear your active session memory."
            )
        if src in ("autonomic_pressure", "autonomic_overnight", "agent_deferred"):
            return (
                f"You have reached a natural rest boundary ({int(ctx.fatigue_ratio * 100)}% fatigue){reason_suffix}"
                "It is time for Memory Consolidation (Sleep Cycle)."
            )
        return (
            f"You have explicitly initiated an autonomous Memory Consolidation (Sleep Cycle){reason_suffix}"
            "It is time to consolidate and clear your active session memory."
        )

    def _get_beat2_active_inference_fragment(self, ctx: SleepContext) -> str:
        """Fetches optional Beat 2 Active Inference calibration reminder ('' when pending == 0)."""
        if self.organ_host is not None and hasattr(self.organ_host, "get_organs"):
            try:
                for org in self.organ_host.get_organs() or []:
                    if hasattr(org, "build_beat2_calibration_fragment") and callable(org.build_beat2_calibration_fragment):
                        frag = org.build_beat2_calibration_fragment(
                            active_perspectives=ctx.active_perspectives or None,
                            low_token_mode=bool(ctx.low_token_mode),
                        )
                        return str(frag or "").strip()
            except Exception as exc:
                logger.debug(f"SleepCycleCoordinator: Beat 2 active inference organ fragment skipped: {exc}")

        # Standalone fallback when no CognitiveOrganHost is mounted
        try:
            sm = self.settings_manager
            if sm is not None and hasattr(sm, "get"):
                if not bool(sm.get("core.empathy.active_inference_enabled", True)):
                    return ""
            from pathlib import Path as _Path
            mp = self.mempalace_manager
            raw_p = getattr(mp, "palace_path", None) if mp is not None else None
            palace_p = str(raw_p) if isinstance(raw_p, (str, _Path)) else None
            if not palace_p and self.agent_dir and isinstance(self.agent_dir, (str, _Path)):
                palace_p = os.path.join(str(self.agent_dir), "mempalace")
            if not palace_p or not os.path.isfile(os.path.join(palace_p, "predictions.json")):
                return ""
            from core.active_inference import PredictionLedger
            ledger = PredictionLedger(
                palace_path=palace_p,
                agent_id=self.agent_id,
                settings_manager=sm,
            )
            pending = ledger.list_pending(limit=25)
            if not pending:
                return ""
            cap = 2 if ctx.low_token_mode else 5
            chosen = pending[:cap]
            if ctx.low_token_mode:
                items_str = "; ".join(
                    f"{p.get('id')}({p.get('perspective')}, conf={float(p.get('stated_confidence', 0.5)):.2f})"
                    for p in chosen
                )
                return (
                    f"   - Active Inference Calibration (Optional): Pending expectations ({items_str}). "
                    "Calibrate any that received real evidence today via ActiveInference_manage(action='calibrate', ...)."
                )
            lines = ["   - Active Inference Calibration (Selective, Evidence-Based):"]
            for item in chosen:
                lines.append(
                    f"     * [{item.get('id')} | {item.get('perspective')} | S{item.get('sphere_level', 2)} | "
                    f"{item.get('basis', 'inferred')} | conf={float(item.get('stated_confidence', 0.5)):.2f}] "
                    f"{str(item.get('expected_state') or '')[:120]}"
                )
            lines.append(
                "     If today's logs provided concrete evidence for any pending expectation above, close the loop with "
                "ActiveInference_manage(action='calibrate', prediction_id=..., outcome=..., lesson=...). "
                "Leave untested expectations pending; do NOT manufacture routine predictions for every Mirror update."
            )
            return "\n".join(lines)
        except Exception as exc:
            logger.debug(f"SleepCycleCoordinator: Beat 2 fallback active inference skipped: {exc}")
            return ""

    def build_phase1_prompt(self, ctx: SleepContext) -> Tuple[str, str, List[str]]:
        """Builds the Phase 1 consolidation prompt from resolved Phase 1 `ConsolidationBeat` organs."""
        entries = self._resolve_beat_entries()
        phase1_sections: List[str] = []
        active_ids: List[str] = []

        for organ_id, organ, mounted in entries:
            if not self._is_phase1_beat(organ):
                continue
            if not self._low_token_allows(organ, ctx.low_token_mode):
                continue
            ok_chk, wants_run, _ = self._invoke_hook(
                organ_id, organ, mounted, hook_name="should_run", fn=organ.should_run, args=(ctx,)
            )
            if not ok_chk or not bool(wants_run):
                continue
            ok_prompt, prompt_txt, _ = self._invoke_hook(
                organ_id, organ, mounted, hook_name="build_beat_prompt", fn=organ.build_beat_prompt, args=(ctx,)
            )
            if ok_prompt and isinstance(prompt_txt, str) and prompt_txt.strip():
                section_text = prompt_txt.strip()
                if organ_id == "beat_2_empathy_cone" or int(getattr(organ, "beat_order", 100)) == 2:
                    ai_frag = self._get_beat2_active_inference_fragment(ctx)
                    if ai_frag:
                        section_text = f"{section_text}\n{ai_frag}"
                active_ids.append(organ_id)
                phase1_sections.append(section_text)

        opening = self._build_opening_text(ctx)
        body = "\n".join(phase1_sections)
        if not body:
            body = (
                "1. Beat 1 — Factual & Episodic Epoch: Commit objective facts and milestones via "
                "MemPalace_add_memory, update goal/task statuses, and prune obsolete short-term memories.\n"
                "2. Beat 2 — Subjective & Concentric Empathy Synthesis: Update relevant S1..S10 Sanctuary "
                "Mirrors (subjective_view, perspective_cone, prediction_error_note, ripple_notes) and "
                "Layer 1 continuity."
            )

        footer = (
            "Synthesize these into your Sanctuary or Deep Search (Chroma) and update your Layer 1 "
            "short-term memory (MemPalace_add_short_term) so you wake up oriented. Keep your summary "
            "under 500 words. Do NOT use this opportunity to perform other tasks or create new plans, "
            "as the active task context will be wiped immediately after this cycle. "
            "Use only sleep-exempt MemPalace, Trajectory, or Pulse tools to record your insights. "
            "You MUST perform this cycle completely silently: do NOT speak, talk, output spoken text, "
            "or invoke the Speaker tool."
        )

        ctx.phase1_beat_ids = list(active_ids)
        title = "Sleep Cycle (Memory Consolidation)"
        full_prompt = f"{opening} Follow the Consolidation Protocol:\n{body}\n{footer}"
        return title, full_prompt, active_ids

    def complete_phase1_beats(
        self,
        ctx: SleepContext,
        active_beat_ids: Optional[Sequence[str]] = None,
        summary: str = "phase1_committed",
    ) -> List[BeatResult]:
        """Notifies completed Phase 1 beats via `on_beat_complete()` and updates `ctx.completed_beats`."""
        target_ids = set(active_beat_ids if active_beat_ids is not None else ctx.phase1_beat_ids)
        results: List[BeatResult] = []
        for organ_id, organ, mounted in self._resolve_beat_entries():
            if not self._is_phase1_beat(organ):
                continue
            if target_ids and organ_id not in target_ids:
                continue
            t0 = time.monotonic()
            ok, out, err = self._invoke_hook(
                organ_id,
                organ,
                mounted,
                hook_name="on_beat_complete",
                fn=organ.on_beat_complete,
                args=(ctx, summary),
            )
            dur = (time.monotonic() - t0) * 1000.0
            res = BeatResult(
                beat_id=organ_id,
                beat_order=int(getattr(organ, "beat_order", 100)),
                status="completed" if ok else "failed",
                summary=summary,
                error=err,
                duration_ms=round(dur, 2),
                metrics=dict(getattr(out, "telemetry_metrics", {}) or {}) if hasattr(out, "telemetry_metrics") else {},
            )
            results.append(res)
            ctx.beat_results[organ_id] = res
            if ok and organ_id not in ctx.completed_beats:
                ctx.completed_beats.append(organ_id)
        return results

    # ------------------------------------------------------------------
    # Fixed STM Compaction Order (MUST execute BEFORE Beat 3)
    # ------------------------------------------------------------------
    def run_pre_beat3_stm_compaction(
        self,
        ctx: SleepContext,
        *,
        max_active: int = 5,
    ) -> Dict[str, Any]:
        """Compacts operational STM (`max_active=5`) *before* Beat 3 so `waking_intuition` survives."""
        mp = self.mempalace_manager
        if mp is None or not hasattr(mp, "compact_short_term_for_sleep"):
            return {"success": False, "skipped": True}
        try:
            res = mp.compact_short_term_for_sleep(max_active=max_active)
            ctx.stm_compacted = True
            return res if isinstance(res, dict) else {"success": True}
        except Exception as exc:
            logger.warning(f"SleepCycleCoordinator: Pre-Beat-3 STM compaction warning: {exc}")
            return {"success": False, "error": str(exc)}

    # ------------------------------------------------------------------
    # Pre-Beat-3 Graph Consolidation Pass (0 LLM tokens, under state_barrier)
    # ------------------------------------------------------------------
    def _resolve_barrier_root(self) -> str:
        mp = self.mempalace_manager
        palace_path = getattr(mp, "palace_path", None) if mp is not None else None
        if isinstance(palace_path, str) and palace_path.strip():
            return state_root(palace_path)
        if isinstance(self.agent_dir, str) and self.agent_dir.strip():
            return os.path.abspath(self.agent_dir)
        from config import paths
        return os.path.abspath(paths.get_base_dir_for(self.agent_id))

    def run_pre_beat3_graph_pass(self, ctx: SleepContext) -> RecombinationPayload:
        """Executes deterministic 0-token decay, cross-session bridge consolidation, novelty
        scoring, empirical `telemetry.db` distribution logging, and tension extraction under
        `state_barrier`. Never raises: on error logs a warning and returns an empty error
        payload so Beat 3 is skipped cleanly while preserving Beat 1/2 commits.
        """
        cfg = dict(DEFAULT_SLEEP_SETTINGS)
        cfg.update(ctx.sleep_settings or {})
        min_age_gap = float(cfg.get("beat3_min_age_gap_days", 3))
        min_novelty = float(cfg.get("beat3_min_novelty_score", 0.75))
        max_bridges = max(1, int(cfg.get("beat3_max_bridges", 3)))

        mp = self.mempalace_manager
        if mp is None:
            payload = RecombinationPayload(min_novelty_threshold=min_novelty)
            ctx.recombination_payload = payload
            ctx.pre_beat3_completed = True
            return payload

        try:
            barrier_root = self._resolve_barrier_root()
            with state_barrier(barrier_root):
                # 1. Temporal decay -> DecayDeltaSummary
                decay_summary = None
                if hasattr(mp, "step_temporal_decay"):
                    decay_summary = mp.step_temporal_decay()
                if decay_summary is None and hasattr(mp, "get_last_decay_delta"):
                    decay_summary = mp.get_last_decay_delta()

                decay_headline, fading_ids = _format_decay_headline(decay_summary)
                fading_set: Set[str] = set(fading_ids)
                if hasattr(decay_summary, "to_dict"):
                    ctx.decay_summary = decay_summary.to_dict()
                elif isinstance(decay_summary, dict):
                    ctx.decay_summary = dict(decay_summary)

                # 2. Cross-session semantic bridge consolidation (0 re-embedding cost)
                bridge_res: Dict[str, Any] = {}
                if hasattr(mp, "consolidate_semantic_bridges"):
                    raw_res = mp.consolidate_semantic_bridges()
                    if isinstance(raw_res, dict):
                        bridge_res = raw_res
                        if bridge_res.get("status") == "error":
                            raise RuntimeError(str(bridge_res.get("error") or "consolidate_semantic_bridges failed"))

                raw_candidates = bridge_res.get("candidates")
                candidates_list = raw_candidates if isinstance(raw_candidates, list) else []

                # 3. Novelty & distance ranking (all candidate scores recorded for calibration)
                all_scores: List[float] = []
                qualifying_bridges: List[Dict[str, Any]] = []
                for cand in candidates_list:
                    if not isinstance(cand, Mapping):
                        continue
                    drawer_a = str(cand.get("drawer_a") or "").strip()
                    drawer_b = str(cand.get("drawer_b") or "").strip()
                    if not drawer_a or not drawer_b or drawer_a == drawer_b:
                        continue
                    wing_a = str(cand.get("wing_a") or "default").strip() or "default"
                    wing_b = str(cand.get("wing_b") or "default").strip() or "default"
                    room_a = str(cand.get("room_a") or "general").strip() or "general"
                    room_b = str(cand.get("room_b") or "general").strip() or "general"
                    cos_sim = float(cand.get("cosine_sim", 0.0) or 0.0)
                    had_hebbian = bool(
                        cand.get("had_direct_hebbian_edge", cand.get("prior_hebbian_edge", False))
                    )
                    age_gap = float(cand.get("age_gap_days", 0.0) or 0.0)
                    connected_fading = (drawer_a in fading_set) or (drawer_b in fading_set)

                    nov = score_bridge_novelty(
                        cosine_sim=cos_sim,
                        had_direct_hebbian_edge=had_hebbian,
                        age_gap_days=age_gap,
                        wing_a=wing_a,
                        wing_b=wing_b,
                        connected_to_fading_drawer=connected_fading,
                    )
                    all_scores.append(nov)

                    distinct_wings = wing_a.lower() != wing_b.lower()
                    passes_separation = (age_gap >= min_age_gap) or distinct_wings
                    if passes_separation and nov >= min_novelty:
                        qualifying_bridges.append({
                            "drawer_a": drawer_a,
                            "wing_a": f"{wing_a}/{room_a}" if room_a and "/" not in wing_a else wing_a,
                            "date_a": str(cand.get("date_a") or ""),
                            "drawer_b": drawer_b,
                            "wing_b": f"{wing_b}/{room_b}" if room_b and "/" not in wing_b else wing_b,
                            "date_b": str(cand.get("date_b") or ""),
                            "cosine_sim": round(cos_sim, 4),
                            "prior_hebbian_edge": had_hebbian,
                            "had_direct_hebbian_edge": had_hebbian,
                            "age_gap_days": round(age_gap, 2),
                            "connected_to_fading_drawer": connected_fading,
                            "novelty_score": nov,
                            "excerpt_a": str(cand.get("excerpt_a") or "")[:220],
                            "excerpt_b": str(cand.get("excerpt_b") or "")[:220],
                        })

                qualifying_bridges.sort(
                    key=lambda item: (
                        float(item["novelty_score"]),
                        float(item["cosine_sim"]),
                        str(item["drawer_a"]),
                        str(item["drawer_b"]),
                    ),
                    reverse=True,
                )
                bounded_bridges = qualifying_bridges[:max_bridges]

                # 4. Log non-PII empirical novelty distribution to telemetry.db
                ts = self.telemetry_store
                if ts is not None and hasattr(ts, "record_bridge_novelty_distribution"):
                    try:
                        ts.record_bridge_novelty_distribution(
                            scores=all_scores,
                            threshold_used=min_novelty,
                            trigger_source=ctx.trigger_source,
                        )
                    except Exception as tel_err:
                        logger.debug(f"SleepCycleCoordinator: Novelty telemetry logging warning: {tel_err}")

                # 5. Pull Step 7 open high-weight `contradicts` tensions
                dialectical_tensions: List[Dict[str, Any]] = []
                tensions_data = None
                if hasattr(mp, "get_graph_tensions"):
                    tensions_data = mp.get_graph_tensions(limit=10)
                elif getattr(mp, "morpho_layer", None) is not None and hasattr(mp.morpho_layer, "get_graph_tensions"):
                    tensions_data = mp.morpho_layer.get_graph_tensions(limit=10)

                if isinstance(tensions_data, dict):
                    seen_pairs: Set[Tuple[str, str]] = set()
                    raw_contras = tensions_data.get("contradictions") or []
                    if isinstance(raw_contras, list):
                        for item in raw_contras:
                            if not isinstance(item, Mapping):
                                continue
                            if str(item.get("status", "open") or "open").strip().lower() != "open":
                                continue
                            w = float(item.get("weight", 0.0) or 0.0)
                            if w < WAKE_CONTRADICTION_MIN_WEIGHT:
                                continue
                            src_id = str(item.get("source_id") or "").strip()
                            dst_id = str(item.get("target_id") or "").strip()
                            if not src_id or not dst_id or src_id == dst_id:
                                continue
                            pair = (src_id, dst_id) if src_id < dst_id else (dst_id, src_id)
                            if pair in seen_pairs:
                                continue
                            seen_pairs.add(pair)
                            dialectical_tensions.append({
                                "source": src_id,
                                "target": dst_id,
                                "weight": round(w, 4),
                                "rationale": str(item.get("rationale") or "")[:240],
                            })
                            if len(dialectical_tensions) >= max_bridges:
                                break

                payload = RecombinationPayload(
                    novel_bridges=bounded_bridges,
                    dialectical_tensions=dialectical_tensions,
                    decay_headline=decay_headline,
                    active_inquiry=None,
                    all_candidate_scores=all_scores,
                    min_novelty_threshold=min_novelty,
                    fading_drawer_ids=fading_ids,
                    graph_pass_error=None,
                )
                ctx.recombination_payload = payload
                ctx.pre_beat3_completed = True
                return payload

        except Exception as exc:
            logger.warning(
                f"SleepCycleCoordinator: Pre-Beat-3 graph pass error (Beat 3 skipped, Beat 1/2 intact): {exc}"
            )
            payload = RecombinationPayload(
                min_novelty_threshold=min_novelty,
                graph_pass_error=str(exc),
            )
            ctx.recombination_payload = payload
            ctx.pre_beat3_completed = True
            ctx.beat3_outcome = "skipped"
            ctx.beat3_skip_reason = "pre_beat3_error"
            return payload

    # ------------------------------------------------------------------
    # Phase 2: Beat 3 (Remote-Bridge Recombination) & Post-Graph Custom Beats
    # ------------------------------------------------------------------
    def _explain_beat3_skip(self, ctx: SleepContext) -> str:
        cfg = ctx.sleep_settings or DEFAULT_SLEEP_SETTINGS
        if not bool(cfg.get("beat3_enabled", True)):
            return "disabled"
        if ctx.low_token_mode:
            return "low_token_mode"
        if ctx.budget_posture in ("conserve", "cap_reached"):
            return f"budget_{ctx.budget_posture}"
        if ctx.beat3_already_ran_this_sleep:
            return "already_ran"
        if ctx.is_emergency_sleep and not bool(cfg.get("beat3_on_emergency", False)):
            return "emergency_sleep"
        if not ctx.is_emergency_sleep and not ctx.is_full_sleep:
            return "non_full_sleep"
        payload = ctx.recombination_payload
        if payload is None:
            return "no_payload"
        if payload.graph_pass_error:
            return "pre_beat3_error"
        if not payload.has_recombination_material():
            return "below_threshold"
        return "skipped"

    def prepare_phase2_prompt(self, ctx: SleepContext) -> Tuple[Optional[str], List[str], Optional[str]]:
        """Evaluates Phase 2 `ConsolidationBeat` organs (Beat 3 + custom Tier 2 post-graph beats).

        Returns `(prompt_text_or_none, active_phase2_beat_ids, skip_or_error_reason)`.
        Faults/timeouts in Beat 3 or Tier 2 organs NEVER raise and NEVER roll back Beat 1/2.
        """
        entries = self._resolve_beat_entries()
        sections: List[str] = []
        active_ids: List[str] = []
        had_phase2_fault = False

        for organ_id, organ, mounted in entries:
            if self._is_phase1_beat(organ):
                continue
            if not self._low_token_allows(organ, ctx.low_token_mode):
                ctx.beat_results[organ_id] = BeatResult(
                    beat_id=organ_id,
                    beat_order=int(getattr(organ, "beat_order", 100)),
                    status="skipped",
                    summary="low_token_mode",
                )
                continue

            ok_chk, wants_run, err_chk = self._invoke_hook(
                organ_id, organ, mounted, hook_name="should_run", fn=organ.should_run, args=(ctx,)
            )
            if not ok_chk:
                had_phase2_fault = True
                ctx.beat_results[organ_id] = BeatResult(
                    beat_id=organ_id,
                    beat_order=int(getattr(organ, "beat_order", 100)),
                    status="failed",
                    error=err_chk,
                )
                continue
            if not bool(wants_run):
                ctx.beat_results[organ_id] = BeatResult(
                    beat_id=organ_id,
                    beat_order=int(getattr(organ, "beat_order", 100)),
                    status="skipped",
                    summary=self._explain_beat3_skip(ctx) if "beat_3" in organ_id else "should_run_false",
                )
                continue

            ok_prompt, prompt_txt, err_prompt = self._invoke_hook(
                organ_id, organ, mounted, hook_name="build_beat_prompt", fn=organ.build_beat_prompt, args=(ctx,)
            )
            if not ok_prompt:
                had_phase2_fault = True
                ctx.beat_results[organ_id] = BeatResult(
                    beat_id=organ_id,
                    beat_order=int(getattr(organ, "beat_order", 100)),
                    status="failed",
                    error=err_prompt,
                )
                continue

            if isinstance(prompt_txt, str) and prompt_txt.strip():
                active_ids.append(organ_id)
                sections.append(prompt_txt.strip())

        ctx.phase2_beat_ids = list(active_ids)

        if not sections:
            if had_phase2_fault:
                ctx.beat3_outcome = "error"
                ctx.beat3_skip_reason = "error/timeout"
                return None, [], "error/timeout"
            reason = ctx.beat3_skip_reason or self._explain_beat3_skip(ctx)
            ctx.beat3_outcome = "skipped"
            ctx.beat3_skip_reason = reason
            return None, [], reason

        header = (
            "[SLEEP CYCLE — BEAT 3: DIVERGENT REFLECTIVE SYNTHESIS]\n"
            "Beats 1 and 2 have already committed and operational short-term memory has been compacted. "
            "Remain completely silent (Speaker_* and all non-sleep-exempt tools remain strictly disabled)."
        )
        combined = f"{header}\n\n" + "\n\n".join(sections)
        return combined, active_ids, None

    def complete_phase2_beats(
        self,
        ctx: SleepContext,
        active_beat_ids: Optional[Sequence[str]] = None,
        *,
        succeeded: bool = True,
        writes_count: int = 0,
        error_msg: Optional[str] = None,
    ) -> List[BeatResult]:
        """Finalizes Phase 2 beats. Errors/timeouts wake cleanly without rolling back Beat 1/2."""
        target_ids = list(active_beat_ids if active_beat_ids is not None else ctx.phase2_beat_ids)
        results: List[BeatResult] = []

        if not succeeded:
            ctx.beat3_outcome = "error"
            ctx.beat3_skip_reason = error_msg or "error/timeout"
            for bid in target_ids:
                res = BeatResult(
                    beat_id=bid,
                    beat_order=3,
                    status="failed",
                    error=ctx.beat3_skip_reason,
                )
                results.append(res)
                ctx.beat_results[bid] = res
            return results

        ctx.beat3_already_ran_this_sleep = True
        if writes_count > 0:
            ctx.beat3_outcome = "synthesized"
            ctx.beat3_synthesized_count = int(writes_count)
            summary = f"synthesized:{writes_count}"
            status = "completed"
        else:
            ctx.beat3_outcome = "null_pass"
            ctx.beat3_synthesized_count = 0
            summary = "null_pass"
            status = "null_pass"

        target_set = set(target_ids)
        had_complete_fault = False
        for organ_id, organ, mounted in self._resolve_beat_entries():
            if self._is_phase1_beat(organ):
                continue
            if target_set and organ_id not in target_set:
                continue
            t0 = time.monotonic()
            ok, out, err = self._invoke_hook(
                organ_id,
                organ,
                mounted,
                hook_name="on_beat_complete",
                fn=organ.on_beat_complete,
                args=(ctx, summary),
            )
            dur = (time.monotonic() - t0) * 1000.0
            if not ok:
                had_complete_fault = True
            res = BeatResult(
                beat_id=organ_id,
                beat_order=int(getattr(organ, "beat_order", 100)),
                status=status if ok else "failed",
                summary=summary,
                writes_count=int(writes_count),
                error=err,
                duration_ms=round(dur, 2),
                metrics=dict(getattr(out, "telemetry_metrics", {}) or {}) if hasattr(out, "telemetry_metrics") else {},
            )
            results.append(res)
            ctx.beat_results[organ_id] = res
            if ok and organ_id not in ctx.completed_beats:
                ctx.completed_beats.append(organ_id)

        if had_complete_fault:
            ctx.beat3_outcome = "error"
            ctx.beat3_skip_reason = "on_beat_complete_error"
        return results
