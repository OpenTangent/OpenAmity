"""Tier 0 Pillar 2 Cerebrum Tool: Compact `Council_convene` (`sleep_exempt=False`).

Strictly uses the capability-scoped `EngramFacade` (`deliberation`, `memory_read`) —
NEVER retains a raw `AmityOrchestrator`, exposes ZERO side-effect tools to stances,
and enforces strict fatigue, low-token-mode, household budget, and depth=1 recursion caps.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional

from core.cerebrum import EngramFacade, Tool

logger = logging.getLogger("tool.Council")

COUNCIL_MANUAL_CONTENT = """# Internal Council Polyphony (`Council_convene`)

Convene 2–3 isolated, read-only internal epistemic audit stances to break single-stream consensus bias on high-stakes ethical collisions, `identity_delta` decisions, or falsifier-driven inquiries.

## Command
- `Council_convene(topic, inquiry_id="", case_id="", stances=None, cross_model=False)`
  - `topic` (required): Concise question, dilemma, or thesis to stress-test.
  - `inquiry_id` / `case_id` (optional): Step 9 `InquiryLedger` / Ethical Casebook ID whose thesis, falsifiers, and counter-arguments are included in the bounded brief.
  - `stances` (optional): List of 2–3 stance IDs or structural roles. Defaults to:
    1. `falsifier_steelman_against` — *Falsifier / Steelman-Against*: Construct the strongest counter-case, test falsifiers, and hunt for sycophancy or rationalization.
    2. `outer_sphere_ripple_check` — *Outer-Sphere Ripple Check (S2..S10)*: Audit interpersonal boundaries (`epistemic_boundary`), community/long-horizon consequences, and precedent.
    3. `evidence_constraint_auditor` — *Evidence & Constraint Auditor*: Separate `stated`/`observed` facts from `inferred` leaps and check Layer 0 value-action coherence.
  - `cross_model` (optional, default `False`): Opt-in heterogeneous execution across configured model slugs (`core.deliberation.council_allow_heterogeneous_substrates` + `council_heterogeneous_models`), attributing each stance brief with its exact `SubstrateSnapshot` model slug.

## Invariants & Guards
- **Sovereign Decision (`S1:Self`):** No majority voting. `Council_convene` returns bounded stance briefs (`<= 1200` chars each) plus an Irreconcilable Disagreement Summary; `S1:Self` remains the sole decision-maker.
- **Zero Side-Effect Tools & Strict Isolation:** Stances run with `tools=[]` (no `Speaker_*`, `Terminal_*`, `Browser_*`, social, or mutating memory tools), receive only a bounded deliberation brief (never raw `chat_history.db` dumps or sibling agent data), and cannot spawn nested Councils (`depth = 1` cap).
- **Honest Fatigue Billing & Gating:** All tokens (`prompt + completion + reasoning`) across every stance are summed and charged to session fatigue (`somatic_state.json`). Automatically refused when `council_enabled=false`, `core.low-token-mode=true`, `fatigue >= 0.70` (configurable), household budget posture is `conserve`/`cap_reached`, or during Sleep Cycles (`sleep_exempt=False`).
- **Transient Dissent Digest:** Raw stance transcripts are discarded from `chat_history.db`; a compact transient dissent digest is retained in memory (max 10) for Step 11 `ShadowAudit_run` verification.
"""


def _coerce_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    if isinstance(val, (int, float)):
        return bool(val)
    return default


class CouncilTool(Tool):
    """Compact Pillar 2 tool (`Council_convene`) for isolated cross-substrate Internal Council."""

    name = "Council"
    settings_key = "council"
    icon = "🏛️"
    color = "#5C6BC0"
    commands = ["convene"]
    async_commands = []
    sleep_exempt = False
    required_capabilities = ("deliberation", "memory_read")
    description = (
        "Convene 2–3 isolated, read-only internal epistemic audit stances (`Council_convene`) "
        "to stress-test high-stakes decisions without majority voting or side-effect tools."
    )

    def __init__(self, orchestrator=None):
        # Enforce Capability-Scoped Facade Invariant: NEVER retain raw orchestrator!
        super().__init__(orchestrator=None)
        self.facade: Optional[EngramFacade] = None

    def on_load(self, facade: Optional[EngramFacade] = None) -> None:
        self.facade = facade

    def get_manual_topics(self) -> Dict[str, Dict[str, Any]]:
        return {
            "council": {
                "summary": "Internal Council polyphony (`Council_convene`), structural epistemic stances, cross-substrate attribution, and Step 11 dissent coupling.",
                "content": COUNCIL_MANUAL_CONTENT,
                "aliases": ["internal_council", "deliberation", "polyphony"],
            }
        }

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        if self.is_low_token_mode():
            return []
        return [
            {
                "name": "Council_convene",
                "description": "Convene 2-3 zero-tool epistemic audit stances for S1:Self synthesis (billed to fatigue; see manual 'council').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "topic": {
                            "type": "STRING",
                            "description": "Dilemma or thesis to stress-test.",
                        },
                        "inquiry_id": {
                            "type": "STRING",
                            "description": "InquiryLedger ID.",
                        },
                        "case_id": {
                            "type": "STRING",
                            "description": "Ethical Casebook ID.",
                        },
                        "stances": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "2-3 stance IDs (default 3 built-in).",
                        },
                        "cross_model": {
                            "type": "BOOLEAN",
                            "description": "Run across heterogeneous models if enabled.",
                        },
                    },
                    "required": ["topic"],
                },
            }
        ]

    def execute(self, command: str, *args, **kwargs) -> str:
        if args and isinstance(args[0], dict):
            merged = dict(args[0])
            merged.update(kwargs)
            kwargs = merged
        clean_kwargs = {k: v for k, v in kwargs.items() if not str(k).startswith("_")}

        facade = self.facade
        if facade is None:
            return "Error: Council tool is not initialized with a capability-scoped EngramFacade."

        cmd_norm = str(command or "").strip().lower()
        if cmd_norm not in ("convene", ""):
            return f"Error: Unknown Council command '{command}'. Use Council_convene(topic=...)."

        topic = str(clean_kwargs.get("topic") or (args[0] if args and isinstance(args[0], str) else "")).strip()
        if not topic:
            return "Error: Council_convene requires a non-empty 'topic'."

        inquiry_id = str(clean_kwargs.get("inquiry_id") or "").strip()
        case_id = str(clean_kwargs.get("case_id") or "").strip()
        stances = clean_kwargs.get("stances")
        if isinstance(stances, str) and stances.strip():
            stances = [s.strip() for s in stances.split(",") if s.strip()]
        cross_model = _coerce_bool(clean_kwargs.get("cross_model", False), False)

        try:
            res = facade.convene_council(
                topic=topic,
                inquiry_id=inquiry_id,
                case_id=case_id,
                stances=stances,
                cross_model=cross_model,
            )
            if isinstance(res, Mapping):
                out = str(res.get("formatted_output") or "").strip()
                if out:
                    return out
                if res.get("skipped_reason"):
                    return f"Council_convene skipped ({res.get('skipped_reason')})."
            return str(res or "Error: Council_convene returned no output.")
        except PermissionError as exc:
            return f"Error: {exc}"
        except Exception as exc:
            logger.error(f"Council_convene failed: {exc}", exc_info=True)
            return f"Error executing Council_convene: {exc}"
