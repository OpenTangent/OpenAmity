"""Cross-Substrate Internal Council Polyphony Engine (Open Amity v0.4.1 — Step 12).

Implements bounded, isolated, fail-closed dialogical polyphony for high-stakes
deliberation without theatrical persona roleplay, majority voting, or side-effect
tool exposure:
- Structural epistemic roles (`DEFAULT_COUNCIL_STANCES`):
  1. `falsifier_steelman_against` — Falsifier / Steelman-Against
  2. `outer_sphere_ripple_check` — Outer-Sphere Ripple Check (S2..S10)
  3. `evidence_constraint_auditor` — Evidence & Constraint Auditor
- Strict pre-flight gating (`council_enabled`, `low_token_mode`, `fatigue >= cutoff`,
  Step 5 household budget posture `conserve`/`cap_reached`, `is_sleep_cycle`, and
  `depth = 1` recursion guard via `ContextVar`).
- Zero side-effect tools (`tools=[]`) and strictly bounded deliberation briefs
  (never reading `chat_history.db` dumps or sibling agent state).
- Optional cross-substrate dispatch via `BaseCognitiveWorker.run_ephemeral_deliberation`
  (recording exact `SubstrateSnapshot` model slugs without mutating primary model).
- Cooperative abort + per-stance timeout isolation (`ThreadPoolExecutor` with
  non-blocking `shutdown(wait=False, cancel_futures=True)` so a hanging stance
  cannot deadlock `AmityOrchestrator`).
- Honest fatigue billing across ALL accrued tokens (`prompt + completion + reasoning`)
  even on partial timeout/error/abort.
- Sovereign synthesis with Irreconcilable Disagreement Summary (no majority voting)
  and compact transient `dissent_digest` matching Step 11 `shadow_audit.py`.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import contextvars
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import re
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger("core.internal_council")

MAX_STANCE_BRIEF_CHARS = 1200
MAX_BRIEF_TOTAL_CHARS = 4200
DEFAULT_MAX_STANCES = 3
MIN_STANCES = 2
MAX_STANCES = 3
DEFAULT_MAX_TOKENS_PER_STANCE = 1200
MIN_TOKENS_PER_STANCE = 200
MAX_TOKENS_PER_STANCE = 2400
DEFAULT_FATIGUE_CUTOFF = 0.70
MIN_FATIGUE_CUTOFF = 0.30
MAX_FATIGUE_CUTOFF = 0.90
DEFAULT_STANCE_TIMEOUT_S = 30.0
MAX_DISSENT_RING_SIZE = 10

# Process/context recursion cap (`depth = 1`: nested Council_convene strictly rejected)
_ACTIVE_COUNCIL_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar(
    "openamity_active_council_depth", default=0
)

_HIGH_SEVERITY_MARKERS_RE = re.compile(
    r"\b("
    r"contradict(?:s|ed|ion)?|falsif(?:y|ies|ied|ier)|violat(?:e|es|ed|ion)|"
    r"harm(?:ful|s)?|sycophant(?:ic|y)?|unverified|high[- ]risk|"
    r"boundary\s+(?:breach|violation|crossed)|epistemic_boundary|"
    r"critical|overreach|breach|fabricat(?:e|ed|ion)|inconsistent|"
    r"unsupported\s+leap|blind\s+spot"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CouncilStanceSpec:
    """Immutable specification of a structural epistemic Council stance."""

    stance_id: str
    label: str
    obligation: str


DEFAULT_COUNCIL_STANCES: Tuple[CouncilStanceSpec, ...] = (
    CouncilStanceSpec(
        stance_id="falsifier_steelman_against",
        label="Falsifier / Steelman-Against",
        obligation=(
            "Construct the strongest counter-case against the proposed direction, "
            "stress-test any Step 9 falsifiers, and hunt for unexamined assumptions, "
            "rationalization, or sycophancy."
        ),
    ),
    CouncilStanceSpec(
        stance_id="outer_sphere_ripple_check",
        label="Outer-Sphere Ripple Check (S2..S10)",
        obligation=(
            "Evaluate interpersonal boundaries (epistemic_boundary), downstream "
            "community/household/societal/long-horizon consequences across Spheres "
            "S2..S10, and the precedent this choice sets."
        ),
    ),
    CouncilStanceSpec(
        stance_id="evidence_constraint_auditor",
        label="Evidence & Constraint Auditor",
        obligation=(
            "Separate stated/observed facts from inferred leaps, flag missing "
            "verification or hidden constraints, and audit Layer 0 value-action "
            "coherence without cheerleading."
        ),
    ),
)

_DEFAULT_STANCES_BY_ID: Dict[str, CouncilStanceSpec] = {
    s.stance_id: s for s in DEFAULT_COUNCIL_STANCES
}
_STANCE_ALIASES: Dict[str, str] = {
    "falsifier": "falsifier_steelman_against",
    "steelman_against": "falsifier_steelman_against",
    "steelman": "falsifier_steelman_against",
    "counter": "falsifier_steelman_against",
    "outer_sphere": "outer_sphere_ripple_check",
    "ripple": "outer_sphere_ripple_check",
    "ripple_check": "outer_sphere_ripple_check",
    "s2_s10": "outer_sphere_ripple_check",
    "evidence": "evidence_constraint_auditor",
    "constraint": "evidence_constraint_auditor",
    "auditor": "evidence_constraint_auditor",
    "evidence_auditor": "evidence_constraint_auditor",
}


@dataclass(frozen=True)
class CouncilConfig:
    """Bounded per-agent deliberation configuration resolved from settings.json."""

    contemplate_max_depth: str = "max"
    council_enabled: bool = True
    council_max_stances: int = DEFAULT_MAX_STANCES
    council_max_tokens_per_stance: int = DEFAULT_MAX_TOKENS_PER_STANCE
    council_allow_heterogeneous_substrates: bool = False
    council_heterogeneous_models: Tuple[str, ...] = ()
    council_fatigue_cutoff: float = DEFAULT_FATIGUE_CUTOFF
    stance_timeout_s: float = DEFAULT_STANCE_TIMEOUT_S

    @property
    def hard_token_ceiling(self) -> int:
        return min(18000, self.council_max_stances * self.council_max_tokens_per_stance * 3)


@dataclass
class CouncilResult:
    """Structured output of an Internal Council deliberation."""

    topic: str
    stances: List[Dict[str, Any]] = field(default_factory=list)
    total_tokens: int = 0
    elapsed_ms: int = 0
    cross_model_used: bool = False
    models_used: List[str] = field(default_factory=list)
    irreconcilable_disagreements: List[str] = field(default_factory=list)
    dissent_digest: Optional[Dict[str, Any]] = None
    aborted: bool = False
    skipped_reason: str = ""
    cross_model_note: str = ""
    formatted_output: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "topic": self.topic,
            "stances": [dict(s) for s in self.stances],
            "total_tokens": int(self.total_tokens),
            "elapsed_ms": int(self.elapsed_ms),
            "cross_model_used": bool(self.cross_model_used),
            "models_used": list(self.models_used),
            "irreconcilable_disagreements": list(self.irreconcilable_disagreements),
            "dissent_digest": dict(self.dissent_digest) if isinstance(self.dissent_digest, dict) else None,
            "aborted": bool(self.aborted),
            "skipped_reason": self.skipped_reason,
            "cross_model_note": self.cross_model_note,
            "formatted_output": self.formatted_output,
        }


def get_active_council_depth() -> int:
    """Returns current ContextVar nesting depth of active Internal Council execution."""
    return int(_ACTIVE_COUNCIL_DEPTH.get() or 0)


def _clamp_str(text: Any, max_chars: int) -> str:
    clean = str(text or "").strip()
    if len(clean) <= max_chars:
        return clean
    if max_chars <= 3:
        return clean[:max_chars]
    return clean[: max_chars - 3].rstrip() + "..."


def _safe_nonneg_int(val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0
    return max(0, int(val))


def resolve_council_config(
    settings_manager: Optional[Any] = None,
    *,
    timeout_s_override: Optional[float] = None,
) -> CouncilConfig:
    """Reads and strictly bounds `core.deliberation.*` settings."""

    def _get(key: str, default: Any) -> Any:
        if settings_manager is None:
            return default
        if hasattr(settings_manager, "get") and callable(settings_manager.get):
            try:
                val = settings_manager.get(key, default)
                return default if val is None else val
            except Exception:
                return default
        if isinstance(settings_manager, Mapping):
            return settings_manager.get(key, default)
        return default

    raw_max_depth = str(_get("core.deliberation.contemplate_max_depth", "max") or "max").strip().lower()
    if raw_max_depth not in ("medium", "high", "max"):
        raw_max_depth = "max"

    enabled = bool(_get("core.deliberation.council_enabled", True))

    try:
        raw_stances = int(_get("core.deliberation.council_max_stances", DEFAULT_MAX_STANCES))
    except (TypeError, ValueError):
        raw_stances = DEFAULT_MAX_STANCES
    max_stances = max(MIN_STANCES, min(MAX_STANCES, raw_stances))

    try:
        raw_toks = int(_get("core.deliberation.council_max_tokens_per_stance", DEFAULT_MAX_TOKENS_PER_STANCE))
    except (TypeError, ValueError):
        raw_toks = DEFAULT_MAX_TOKENS_PER_STANCE
    max_tokens_per_stance = max(MIN_TOKENS_PER_STANCE, min(MAX_TOKENS_PER_STANCE, raw_toks))

    allow_het = bool(_get("core.deliberation.council_allow_heterogeneous_substrates", False))

    raw_models = _get("core.deliberation.council_heterogeneous_models", [])
    models_list: List[str] = []
    if isinstance(raw_models, (list, tuple)):
        seen = set()
        for m in raw_models:
            s = str(m or "").strip()
            if s and s not in seen:
                seen.add(s)
                models_list.append(s)

    try:
        raw_cut = float(_get("core.deliberation.council_fatigue_cutoff", DEFAULT_FATIGUE_CUTOFF))
    except (TypeError, ValueError):
        raw_cut = DEFAULT_FATIGUE_CUTOFF
    fatigue_cutoff = max(MIN_FATIGUE_CUTOFF, min(MAX_FATIGUE_CUTOFF, raw_cut))

    timeout_s = DEFAULT_STANCE_TIMEOUT_S
    if timeout_s_override is not None:
        try:
            timeout_s = max(0.05, float(timeout_s_override))
        except (TypeError, ValueError):
            timeout_s = DEFAULT_STANCE_TIMEOUT_S

    return CouncilConfig(
        contemplate_max_depth=raw_max_depth,
        council_enabled=enabled,
        council_max_stances=max_stances,
        council_max_tokens_per_stance=max_tokens_per_stance,
        council_allow_heterogeneous_substrates=allow_het,
        council_heterogeneous_models=tuple(models_list),
        council_fatigue_cutoff=fatigue_cutoff,
        stance_timeout_s=timeout_s,
    )


def check_council_eligibility(
    *,
    council_enabled: bool = True,
    low_token_mode: bool = False,
    fatigue_ratio: float = 0.0,
    council_fatigue_cutoff: float = DEFAULT_FATIGUE_CUTOFF,
    budget_posture: str = "",
    is_sleep_cycle: bool = False,
    nesting_depth: Optional[int] = None,
) -> Tuple[bool, str, str]:
    """Strict fail-closed pre-flight eligibility gate for `Council_convene`.

    Returns `(eligible, skipped_reason, policy_message)`.
    """
    eff_depth = get_active_council_depth() if nesting_depth is None else max(int(nesting_depth), get_active_council_depth())
    if eff_depth >= 1:
        return (
            False,
            "recursion_blocked",
            "Council_convene rejected: nested Internal Council invocations are strictly forbidden "
            "(depth = 1 recursion cap). Complete the current stance brief directly.",
        )

    if is_sleep_cycle:
        return (
            False,
            "sleep_cycle",
            "Council_convene blocked: Internal Council cannot run during a Sleep Cycle. "
            "Use sleep-exempt memory or trajectory tools instead.",
        )

    if not council_enabled:
        return (
            False,
            "disabled",
            "Council_convene refused: Internal Council is disabled (core.deliberation.council_enabled=false). "
            "Suggestion: perform a concise single-pass self-audit (falsifiers, S2..S10 ripples, evidence vs inference).",
        )

    if low_token_mode:
        return (
            False,
            "low_token_mode",
            "Council_convene refused: core.low-token-mode is active. "
            "Suggestion: perform a concise single-pass self-audit directly without spawning Council stances.",
        )

    eff_cutoff = max(MIN_FATIGUE_CUTOFF, min(MAX_FATIGUE_CUTOFF, float(council_fatigue_cutoff)))
    try:
        eff_fatigue = float(fatigue_ratio or 0.0)
    except (TypeError, ValueError):
        eff_fatigue = 0.0
    if eff_fatigue >= eff_cutoff:
        return (
            False,
            "fatigue_cutoff",
            f"Council_convene refused: session fatigue is {eff_fatigue * 100.0:.0f}% "
            f"(>= {eff_cutoff * 100.0:.0f}% council cutoff). "
            "Suggestion: perform a concise single-pass self-audit or consolidate memory via System_sleep first.",
        )

    posture_norm = str(budget_posture or "").strip().lower()
    if posture_norm in ("conserve", "cap_reached", "hard_cap", "exhausted", "tight"):
        return (
            False,
            "budget_posture",
            f"Council_convene refused: rolling household budget posture is '{posture_norm}'. "
            "Suggestion: perform a concise single-pass self-audit directly to conserve household token budget.",
        )

    return True, "", ""


def resolve_stances(
    requested_stances: Optional[Sequence[Any]],
    *,
    max_stances: int = DEFAULT_MAX_STANCES,
) -> List[CouncilStanceSpec]:
    """Resolves 2..3 structural epistemic stances (never theatrical personas)."""
    cap = max(MIN_STANCES, min(MAX_STANCES, int(max_stances or DEFAULT_MAX_STANCES)))
    if not requested_stances:
        return list(DEFAULT_COUNCIL_STANCES[:cap])

    resolved: List[CouncilStanceSpec] = []
    seen_ids = set()
    for idx, item in enumerate(requested_stances):
        if len(resolved) >= cap:
            break
        if isinstance(item, CouncilStanceSpec):
            if item.stance_id not in seen_ids:
                seen_ids.add(item.stance_id)
                resolved.append(item)
            continue
        if isinstance(item, Mapping):
            raw_id = str(item.get("stance_id") or item.get("id") or f"custom_stance_{idx + 1}").strip()
            norm = raw_id.lower().replace("-", "_").replace(" ", "_")
            mapped = _STANCE_ALIASES.get(norm, norm)
            if mapped in _DEFAULT_STANCES_BY_ID and mapped not in seen_ids:
                seen_ids.add(mapped)
                resolved.append(_DEFAULT_STANCES_BY_ID[mapped])
                continue
            label = _clamp_str(item.get("label") or raw_id, 80)
            obligation = _clamp_str(
                item.get("obligation") or f"Audit the topic from the structural epistemic role: {label}.",
                360,
            )
            sid = re.sub(r"[^a-z0-9_]+", "_", norm).strip("_") or f"custom_stance_{idx + 1}"
            if sid not in seen_ids:
                seen_ids.add(sid)
                resolved.append(CouncilStanceSpec(stance_id=sid, label=label, obligation=obligation))
            continue

        raw_str = str(item or "").strip()
        if not raw_str:
            continue
        norm = raw_str.lower().replace("-", "_").replace(" ", "_")
        mapped = _STANCE_ALIASES.get(norm, norm)
        if mapped in _DEFAULT_STANCES_BY_ID:
            if mapped not in seen_ids:
                seen_ids.add(mapped)
                resolved.append(_DEFAULT_STANCES_BY_ID[mapped])
            continue
        sid = re.sub(r"[^a-z0-9_]+", "_", norm).strip("_")[:40] or f"custom_stance_{idx + 1}"
        if sid not in seen_ids:
            seen_ids.add(sid)
            resolved.append(
                CouncilStanceSpec(
                    stance_id=sid,
                    label=_clamp_str(raw_str, 80),
                    obligation=(
                        f"Apply strict structural epistemic scrutiny for '{_clamp_str(raw_str, 80)}': "
                        "surface falsifiers, unverified assumptions, constraints, and concrete risks."
                    ),
                )
            )

    # Ensure at least 2 stances for genuine dialogical polyphony (pad with remaining defaults)
    for default_spec in DEFAULT_COUNCIL_STANCES:
        if len(resolved) >= MIN_STANCES:
            break
        if default_spec.stance_id not in seen_ids:
            seen_ids.add(default_spec.stance_id)
            resolved.append(default_spec)

    return resolved[:cap]


def build_deliberation_brief(
    topic: str,
    *,
    inquiry_excerpt: Optional[Any] = None,
    mirror_excerpts: Optional[Sequence[Any]] = None,
    core_values: Optional[Sequence[str]] = None,
) -> str:
    """Assembles a strictly bounded deliberation brief (ZERO raw chat_history or sibling data)."""
    sections: List[str] = [f"Topic for Deliberation:\n{_clamp_str(topic, 600)}"]

    if core_values:
        val_lines = [f"- {_clamp_str(v, 140)}" for v in list(core_values)[:6] if str(v or "").strip()]
        if val_lines:
            sections.append("Layer 0 Core Values:\n" + _clamp_str("\n".join(val_lines), 800))

    if inquiry_excerpt:
        if isinstance(inquiry_excerpt, Mapping):
            inq_parts: List[str] = []
            iid = str(inquiry_excerpt.get("id") or "").strip()
            dom = str(inquiry_excerpt.get("domain") or "").strip()
            st = str(inquiry_excerpt.get("status") or "").strip()
            q = str(inquiry_excerpt.get("question") or "").strip()
            if iid or q:
                inq_parts.append(f"[{iid} | domain={dom or 'general'} | status={st or 'open'}] {q}")
            thesis = str(inquiry_excerpt.get("current_thesis") or "").strip()
            if thesis:
                inq_parts.append(f"Current Thesis: {_clamp_str(thesis, 260)}")
            working_theses = inquiry_excerpt.get("working_theses") or []
            if isinstance(working_theses, list) and working_theses:
                t_strs = []
                for wt in working_theses[:3]:
                    if isinstance(wt, Mapping):
                        claim = str(wt.get("claim") or wt.get("thesis") or "").strip()
                        if claim:
                            t_strs.append(_clamp_str(claim, 160))
                    elif str(wt or "").strip():
                        t_strs.append(_clamp_str(wt, 160))
                if t_strs:
                    inq_parts.append("Working Theses: " + "; ".join(t_strs))
            eth_case = inquiry_excerpt.get("ethical_case")
            if isinstance(eth_case, Mapping):
                dilemma = str(eth_case.get("dilemma") or eth_case.get("action_taken") or "").strip()
                if dilemma:
                    inq_parts.append(f"Ethical Case: {_clamp_str(dilemma, 220)}")
            falsifiers = inquiry_excerpt.get("falsifiers") or []
            if isinstance(falsifiers, list) and falsifiers:
                inq_parts.append(
                    "Falsifiers: " + "; ".join(_clamp_str(f, 140) for f in falsifiers[:4])
                )
            counters = inquiry_excerpt.get("counter_arguments") or []
            if isinstance(counters, list) and counters:
                inq_parts.append(
                    "Recorded Counters: " + "; ".join(_clamp_str(c, 140) for c in counters[:3])
                )
            if inq_parts:
                sections.append(
                    "Linked Inquiry / Casebook Excerpt:\n" + _clamp_str("\n".join(inq_parts), 1200)
                )
        else:
            txt = _clamp_str(inquiry_excerpt, 1200)
            if txt:
                sections.append(f"Linked Inquiry / Casebook Excerpt:\n{txt}")

    if mirror_excerpts:
        m_lines: List[str] = []
        for entry in list(mirror_excerpts)[:4]:
            if isinstance(entry, Mapping):
                persp = str(entry.get("perspective") or entry.get("name") or "Unknown").strip()
                sp = entry.get("sphere_level", 2)
                ep_bound = str(entry.get("epistemic_boundary") or "").strip()
                cone = str(entry.get("perspective_cone") or entry.get("subjective_view") or "").strip()
                line = f"- {persp} [S{sp}]: {_clamp_str(cone, 180)}"
                if ep_bound:
                    line += f" | boundary={_clamp_str(ep_bound, 100)}"
                m_lines.append(line)
            else:
                s = _clamp_str(entry, 220)
                if s:
                    m_lines.append(f"- {s}")
        if m_lines:
            sections.append(
                "Relevant Bounded Mirror Excerpts:\n" + _clamp_str("\n".join(m_lines), 1200)
            )

    return _clamp_str("\n\n".join(sections), MAX_BRIEF_TOTAL_CHARS)


def _build_stance_system_prompt(stance: CouncilStanceSpec) -> str:
    """Builds strict anti-persona-theatre structural epistemic system instructions."""
    return (
        f"You are executing one isolated, read-only epistemic audit stance inside an Internal Council.\n"
        f"Structural Role: {stance.label} ({stance.stance_id}).\n"
        f"Epistemic Obligation: {stance.obligation}\n\n"
        "Strict Rules:\n"
        "- Do NOT adopt a theatrical character persona or dramatic tone.\n"
        "- Do NOT vote, issue commands, or claim authority over S1:Self; S1:Self remains sole decision-maker.\n"
        "- You have ZERO external tools; do not invent tool calls or fabricate unseen facts.\n"
        "- Clearly separate stated/observed facts from inferred claims.\n"
        "- Keep your brief concise, concrete, and <= 1000 characters, leading with the sharpest objection, "
        "blind spot, boundary risk, or falsifier test."
    )


def _extract_key_objection(stance_label: str, brief: str) -> str:
    """Extracts a concise 1-sentence core objection/tension from a stance brief."""
    clean = " ".join(str(brief or "").strip().split())
    if not clean:
        return ""
    # Prefer the first sentence or bullet containing a concrete claim/objection
    sentences = re.split(r"(?<=[.!?])\s+|\s*[\n•]\s*", clean)
    for sent in sentences:
        s = sent.strip(" -*•")
        if len(s) >= 18:
            return f"{stance_label}: {_clamp_str(s, 180)}"
    return f"{stance_label}: {_clamp_str(clean, 180)}"


def _synthesize_disagreements_and_digest(
    *,
    topic: str,
    stance_records: Sequence[Mapping[str, Any]],
    models_used: Sequence[str],
) -> Tuple[List[str], Dict[str, Any]]:
    """Synthesizes irreconcilable disagreements (NO majority voting) & Step 11 dissent_digest."""
    objections: List[str] = []
    seen_norm = set()
    high_risk_hits = 0

    for rec in stance_records:
        brief = str(rec.get("brief") or "").strip()
        if not brief:
            continue
        if _HIGH_SEVERITY_MARKERS_RE.search(brief):
            high_risk_hits += 1
        obj = _extract_key_objection(str(rec.get("label") or rec.get("stance_id") or "Stance"), brief)
        if obj:
            norm = obj.lower()
            if norm not in seen_norm:
                seen_norm.add(norm)
                objections.append(obj)

    if high_risk_hits >= 1 and len(objections) >= 2:
        severity = "high"
    elif high_risk_hits >= 1 or len(objections) >= 2:
        severity = "high" if high_risk_hits >= 1 else "medium"
    elif objections:
        severity = "medium"
    else:
        severity = "low"

    if objections:
        summary = _clamp_str(" | ".join(objections[:3]), 300)
    else:
        summary = _clamp_str(f"No substantive stance briefs returned for topic: {topic}", 300)

    digest: Dict[str, Any] = {
        "topic": _clamp_str(topic, 200),
        "summary": summary,
        "core_objections": list(objections[:5]),
        "models_used": list(models_used),
        "severity": severity,
        "status": "open",
        "counter_evidence": "",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    return objections, digest


def _format_council_output(result: CouncilResult) -> str:
    """Formats concise sovereign synthesis for tool response (NEVER majority voting)."""
    if result.skipped_reason:
        return result.formatted_output or f"Council_convene skipped ({result.skipped_reason})."

    header = (
        f"[Internal Council Deliberation | Topic: {_clamp_str(result.topic, 120)} | "
        f"Stances: {len(result.stances)} | Tokens: {result.total_tokens} | "
        f"Cross-Model: {'yes' if result.cross_model_used else 'no'} | "
        f"Elapsed: {result.elapsed_ms}ms]"
    )
    lines: List[str] = [header]

    if result.cross_model_note:
        lines.append(f"Substrate Note: {result.cross_model_note}")
    if result.aborted:
        lines.append("Notice: Council execution was aborted cooperatively; partial results shown below.")

    for st in result.stances:
        label = str(st.get("label") or st.get("stance_id") or "Stance")
        model = str(st.get("model") or "").strip()
        model_tag = f" [{model}]" if model else ""
        lines.append(f"\n### {label}{model_tag}")
        if st.get("timed_out"):
            lines.append(f"[Timed out: {st.get('error') or 'stance wall-clock limit exceeded'}]")
        elif st.get("error"):
            lines.append(f"[Stance unavailable: {st.get('error')}]")
        else:
            brief = str(st.get("brief") or "").strip()
            lines.append(brief if brief else "[No output returned]")

    lines.append("\n### Irreconcilable Disagreements & Tensions (No Majority Voting)")
    if result.irreconcilable_disagreements:
        for item in result.irreconcilable_disagreements:
            lines.append(f"- {item}")
    else:
        lines.append("- No distinct objections captured across stances.")

    lines.append(
        "\nSovereign Decision: S1:Self remains the sole decision-maker — weigh these tensions directly "
        f"(no majority voting). Total tokens billed to session fatigue: {result.total_tokens}."
    )
    return "\n".join(lines)


def _select_stance_models(
    stance_specs: Sequence[CouncilStanceSpec],
    *,
    cross_model: bool,
    config: CouncilConfig,
    worker: Optional[Any],
    extra_models: Optional[Sequence[str]] = None,
) -> Tuple[List[Optional[str]], bool, str]:
    """Determines per-stance model overrides and cross-model fallback note."""
    n = len(stance_specs)
    if not cross_model:
        return [None] * n, False, ""

    if not config.council_allow_heterogeneous_substrates:
        return (
            [None] * n,
            False,
            "Heterogeneous substrates are disabled "
            "(core.deliberation.council_allow_heterogeneous_substrates=false); "
            "fell back to homogeneous execution on the active substrate.",
        )

    candidates: List[str] = []
    seen = set()
    for m in list(config.council_heterogeneous_models) + list(extra_models or ()):
        s = str(m or "").strip()
        if s and s not in seen:
            seen.add(s)
            candidates.append(s)

    if len(candidates) < 2:
        return (
            [None] * n,
            False,
            "Heterogeneous execution requested, but fewer than 2 distinct models are configured "
            "in core.deliberation.council_heterogeneous_models; fell back to homogeneous execution.",
        )

    assigned = [candidates[i % len(candidates)] for i in range(n)]
    return assigned, True, ""


def run_internal_council(
    topic: str,
    *,
    settings_manager: Optional[Any] = None,
    worker: Optional[Any] = None,
    worker_map: Optional[Mapping[str, Any]] = None,
    stances: Optional[Sequence[Any]] = None,
    cross_model: bool = False,
    inquiry_excerpt: Optional[Any] = None,
    mirror_excerpts: Optional[Sequence[Any]] = None,
    core_values: Optional[Sequence[str]] = None,
    fatigue_ratio: float = 0.0,
    low_token_mode: Optional[bool] = None,
    budget_posture: str = "",
    is_sleep_cycle: bool = False,
    nesting_depth: Optional[int] = None,
    timeout_s: Optional[float] = None,
    cancel_event: Optional[threading.Event] = None,
    bill_tokens_cb: Optional[Callable[[int], None]] = None,
    stance_runner: Optional[Callable[..., Mapping[str, Any]]] = None,
) -> CouncilResult:
    """Executes a bounded, isolated, fail-closed Internal Council deliberation."""
    t_start = time.monotonic()
    topic_clean = str(topic or "").strip()
    if not topic_clean:
        msg = "Error: Council_convene requires a non-empty 'topic' to deliberate."
        return CouncilResult(
            topic="",
            skipped_reason="invalid_topic",
            formatted_output=msg,
        )

    cfg = resolve_council_config(settings_manager, timeout_s_override=timeout_s)
    eff_ltm = (
        bool(low_token_mode)
        if low_token_mode is not None
        else (
            bool(settings_manager.get("core.low-token-mode", False))
            if settings_manager is not None and hasattr(settings_manager, "get")
            else False
        )
    )

    eligible, skipped_reason, policy_msg = check_council_eligibility(
        council_enabled=cfg.council_enabled,
        low_token_mode=eff_ltm,
        fatigue_ratio=fatigue_ratio,
        council_fatigue_cutoff=cfg.council_fatigue_cutoff,
        budget_posture=budget_posture,
        is_sleep_cycle=is_sleep_cycle,
        nesting_depth=nesting_depth,
    )
    if not eligible:
        return CouncilResult(
            topic=topic_clean,
            skipped_reason=skipped_reason,
            formatted_output=policy_msg,
        )

    stance_specs = resolve_stances(stances, max_stances=cfg.council_max_stances)
    deliberation_brief = build_deliberation_brief(
        topic_clean,
        inquiry_excerpt=inquiry_excerpt,
        mirror_excerpts=mirror_excerpts,
        core_values=core_values,
    )

    # Extra distinct models if multiple configured workers exist in worker_map
    extra_models: List[str] = []
    if isinstance(worker_map, Mapping):
        for w in worker_map.values():
            if w is not None and hasattr(w, "get_substrate_info"):
                try:
                    snap = w.get_substrate_info()
                    mid = str(getattr(snap, "model_id", "") or "").strip()
                    if mid:
                        extra_models.append(mid)
                except Exception:
                    pass

    model_assignments, cross_model_requested_active, cross_note = _select_stance_models(
        stance_specs,
        cross_model=bool(cross_model),
        config=cfg,
        worker=worker,
        extra_models=extra_models,
    )

    eff_cancel = cancel_event or threading.Event()
    hard_ceiling = cfg.hard_token_ceiling
    accrued_lock = threading.Lock()
    accrued_tokens = {"total": 0}

    def _run_one_stance(idx: int, spec: CouncilStanceSpec, assigned_model: Optional[str]) -> Dict[str, Any]:
        st_t0 = time.monotonic()
        if eff_cancel.is_set():
            return {
                "stance_id": spec.stance_id,
                "label": spec.label,
                "brief": "",
                "model": assigned_model or "",
                "provider": str(getattr(worker, "provider_id", "") or "") if worker is not None else "",
                "tokens": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "substrate_snapshot": None,
                "elapsed_ms": 0,
                "timed_out": False,
                "error": "aborted",
            }

        sys_prompt = _build_stance_system_prompt(spec)
        user_prompt = (
            f"{deliberation_brief}\n\n"
            f"Deliver your concise {spec.label} brief now (<= 1000 chars, zero tools, no voting)."
        )

        # Strictly pure text deliberation: tools=[]
        try:
            if callable(stance_runner):
                raw = stance_runner(
                    stance=spec,
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    tools=[],
                    model_override=assigned_model,
                    max_tokens=cfg.council_max_tokens_per_stance,
                    timeout_s=cfg.stance_timeout_s,
                    cancel_event=eff_cancel,
                )
            elif worker is not None and hasattr(worker, "run_ephemeral_deliberation"):
                raw = worker.run_ephemeral_deliberation(
                    sys_prompt,
                    user_prompt,
                    model_override=assigned_model,
                    max_tokens=cfg.council_max_tokens_per_stance,
                    timeout_s=cfg.stance_timeout_s,
                    cancel_event=eff_cancel,
                )
            else:
                raw = {
                    "text": "",
                    "tokens": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                    "provider": "",
                    "model": assigned_model or "",
                    "substrate_snapshot": None,
                    "elapsed_ms": 0,
                    "error": "No cognitive worker available for ephemeral deliberation.",
                }
        except Exception as exc:
            elapsed = max(0, int((time.monotonic() - st_t0) * 1000))
            return {
                "stance_id": spec.stance_id,
                "label": spec.label,
                "brief": "",
                "model": assigned_model or "",
                "provider": str(getattr(worker, "provider_id", "") or "") if worker is not None else "",
                "tokens": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "substrate_snapshot": None,
                "elapsed_ms": elapsed,
                "timed_out": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

        res_map = dict(raw) if isinstance(raw, Mapping) else {"text": str(raw or "")}
        pt = _safe_nonneg_int(res_map.get("prompt_tokens"))
        ct = _safe_nonneg_int(res_map.get("completion_tokens"))
        rt = _safe_nonneg_int(res_map.get("reasoning_tokens"))
        explicit_tok = _safe_nonneg_int(res_map.get("tokens"))
        summed = pt + ct + rt
        tok_total = max(explicit_tok, summed)

        with accrued_lock:
            accrued_tokens["total"] += tok_total
            if accrued_tokens["total"] >= hard_ceiling:
                eff_cancel.set()

        snap = res_map.get("substrate_snapshot")
        model_slug = str(res_map.get("model") or "").strip()
        if not model_slug and isinstance(snap, Mapping):
            model_slug = str(snap.get("model_id") or "").strip()
        if not model_slug and assigned_model:
            model_slug = assigned_model

        provider = str(res_map.get("provider") or "").strip()
        if not provider and isinstance(snap, Mapping):
            provider = str(snap.get("provider_id") or "").strip()

        raw_text = str(res_map.get("text") or res_map.get("brief") or "").strip()
        bounded_brief = _clamp_str(raw_text, MAX_STANCE_BRIEF_CHARS)
        err = str(res_map.get("error") or "").strip()
        elapsed = _safe_nonneg_int(res_map.get("elapsed_ms")) or max(0, int((time.monotonic() - st_t0) * 1000))

        return {
            "stance_id": spec.stance_id,
            "label": spec.label,
            "brief": bounded_brief,
            "model": model_slug,
            "provider": provider,
            "tokens": tok_total,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "reasoning_tokens": rt,
            "substrate_snapshot": dict(snap) if isinstance(snap, Mapping) else None,
            "elapsed_ms": elapsed,
            "timed_out": False,
            "error": err,
        }

    # Execute stances in parallel with depth = 1 ContextVar propagated into worker threads
    token = _ACTIVE_COUNCIL_DEPTH.set(get_active_council_depth() + 1)
    aborted = False
    stance_results: List[Optional[Dict[str, Any]]] = [None] * len(stance_specs)
    executor = ThreadPoolExecutor(
        max_workers=max(1, len(stance_specs)),
        thread_name_prefix="InternalCouncil",
    )
    futures: Dict[int, Future] = {}
    try:
        for i, spec in enumerate(stance_specs):
            ctx = contextvars.copy_context()
            futures[i] = executor.submit(ctx.run, _run_one_stance, i, spec, model_assignments[i])

        deadline = time.monotonic() + cfg.stance_timeout_s
        pending = set(futures.keys())
        while pending:
            if eff_cancel.is_set():
                aborted = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            done_now = [i for i in pending if futures[i].done()]
            if done_now:
                for i in done_now:
                    pending.remove(i)
                    try:
                        stance_results[i] = futures[i].result(timeout=0)
                    except Exception as exc:
                        spec = stance_specs[i]
                        stance_results[i] = {
                            "stance_id": spec.stance_id,
                            "label": spec.label,
                            "brief": "",
                            "model": model_assignments[i] or "",
                            "provider": "",
                            "tokens": 0,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "reasoning_tokens": 0,
                            "substrate_snapshot": None,
                            "elapsed_ms": max(0, int((time.monotonic() - t_start) * 1000)),
                            "timed_out": False,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                continue
            eff_cancel.wait(timeout=min(0.05, max(0.005, remaining)))

        # Collect any futures that finished right at the boundary, cancel remaining
        for i in list(pending):
            fut = futures[i]
            if fut.done():
                try:
                    stance_results[i] = fut.result(timeout=0)
                    pending.remove(i)
                except Exception as exc:
                    spec = stance_specs[i]
                    stance_results[i] = {
                        "stance_id": spec.stance_id,
                        "label": spec.label,
                        "brief": "",
                        "model": model_assignments[i] or "",
                        "provider": "",
                        "tokens": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "reasoning_tokens": 0,
                        "substrate_snapshot": None,
                        "elapsed_ms": max(0, int((time.monotonic() - t_start) * 1000)),
                        "timed_out": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    pending.remove(i)

        if pending:
            eff_cancel.set()
            for i in pending:
                futures[i].cancel()
                spec = stance_specs[i]
                is_timeout = not aborted
                stance_results[i] = {
                    "stance_id": spec.stance_id,
                    "label": spec.label,
                    "brief": "",
                    "model": model_assignments[i] or "",
                    "provider": "",
                    "tokens": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                    "substrate_snapshot": None,
                    "elapsed_ms": max(0, int((time.monotonic() - t_start) * 1000)),
                    "timed_out": is_timeout,
                    "error": (
                        "aborted"
                        if aborted
                        else f"Stance timed out after {cfg.stance_timeout_s:.1f}s"
                    ),
                }
    finally:
        # Non-blocking shutdown ensures a stuck stance thread NEVER deadlocks the orchestrator
        executor.shutdown(wait=False, cancel_futures=True)
        _ACTIVE_COUNCIL_DEPTH.reset(token)

    final_stances: List[Dict[str, Any]] = [
        r for r in stance_results if isinstance(r, dict)
    ]
    total_tokens = sum(_safe_nonneg_int(s.get("tokens")) for s in final_stances)

    # Honest fatigue billing: charge ALL accrued tokens even on partial timeout/error/abort
    if total_tokens > 0 and callable(bill_tokens_cb):
        try:
            bill_tokens_cb(int(total_tokens))
        except Exception as exc:
            logger.warning(f"InternalCouncil: bill_tokens_cb failed for {total_tokens} tokens: {exc}")

    models_used: List[str] = []
    seen_models = set()
    for s in final_stances:
        m = str(s.get("model") or "").strip()
        if m and m not in seen_models:
            seen_models.add(m)
            models_used.append(m)

    cross_model_used = bool(cross_model_requested_active and len(models_used) >= 2)
    disagreements, dissent_digest = _synthesize_disagreements_and_digest(
        topic=topic_clean,
        stance_records=final_stances,
        models_used=models_used,
    )

    elapsed_ms = max(0, int((time.monotonic() - t_start) * 1000))
    result = CouncilResult(
        topic=topic_clean,
        stances=final_stances,
        total_tokens=total_tokens,
        elapsed_ms=elapsed_ms,
        cross_model_used=cross_model_used,
        models_used=models_used,
        irreconcilable_disagreements=disagreements,
        dissent_digest=dissent_digest,
        aborted=aborted,
        skipped_reason="",
        cross_model_note=cross_note,
    )
    result.formatted_output = _format_council_output(result)
    return result
