"""Tier 0 Pillar 2 Cerebrum Tools: `PlaybookTool` (`Playbook_manage`) & `SelfExperimentTool` (`SelfExperiment_manage`).

Strictly use the capability-scoped `EngramFacade` (`memory_read`, `memory_write`,
`deliberation`) — NEVER retain a raw `AmityOrchestrator`.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Mapping, Optional

from core.cerebrum import EngramFacade, Tool
from core.self_experiment import ALLOWED_EXPERIMENT_PARAMS

logger = logging.getLogger("tool.RSIPlaybookExperiments")

RSI_PLAYBOOK_MANUAL_CONTENT = """# Layer 0.5 Cognitive Playbook & Offline-Replay Parameter Experiments (Step 14)

Two closed-loop, falsifiable self-improvement instruments that stay strictly agent-local and preserve static KV-cache prefix invariance:

## 1. Layer 0.5 Cognitive Playbook (`Playbook_manage`, sleep-exempt)
Manage concise personal cognitive heuristics (`<= 200` chars each) and Active Epistemic Blind Spots (`<= 400` bytes normal / `<= 200` bytes in `low-token-mode`) persisted at `<agent_dir>/playbook.json` and injected strictly inside `[OPENAMITY_MEMORY_BEGIN]...[OPENAMITY_MEMORY_END]`.

- `Playbook_manage(action="list", include_retired=False)` — Show active rules, blind spots, and exact UTF-8 byte budget (`<= 2048B`, `<= 1024B` in `low-token-mode`).
- `Playbook_manage(action="add", title=..., heuristic=..., domain=..., falsifiable_hypothesis=..., evidence_refs=..., review_after_cycles=7)` — Add a rule. Rejected cleanly if projected UTF-8 bytes exceed the hard ceiling (compress or retire existing rules first).
- `Playbook_manage(action="revise", rule_id=..., title=..., heuristic=..., domain=..., falsifiable_hypothesis=..., review_after_cycles=...)` — Compress or refine an existing rule (resets its review cycle counter).
- `Playbook_manage(action="retire", rule_id=..., reason=...)` — Retire an outdated rule, immediately freeing byte budget.
- `Playbook_manage(action="add_blind_spot", falsifier_id=..., summary=...)` — Record a concrete recurring epistemic blind spot (`<= 140` chars, `<= 400B` sub-budget).
- `Playbook_manage(action="resolve_blind_spot", blind_spot_id=..., resolution_note=...)` — Mark a blind spot resolved.
- `Playbook_manage(action="due_reviews")` — List rules whose `cycles_elapsed >= review_after_cycles` (`status="under_review"`).

## 2. Offline-Replay Parameter Experiments (`SelfExperiment_manage`, wake-only)
Run single-variable, bounded experiments (`horizon_sleep_cycles` in `[2, 14]`) ONLY on cost-neutral `core.morphological_memory.*` parameters:
- `core.morphological_memory.decay_per_minute` (`[0.0005, 0.02]`)
- `core.morphological_memory.eta` (`[0.2, 2.5]`)
- `core.morphological_memory.prospective_min_potential` (`[0.10, 0.60]`)
- `core.morphological_memory.priming_sim_strong` (`[0.30, 0.75]`)
- `core.morphological_memory.baseline_potential_enabled` (`true | false`)
- `core.morphological_memory.surprise_plasticity_enabled` (`true | false`)

**Hard Invariants:**
- Cost-bearing (`core.somatic.*`, `core.memory_budgets.*`, `core.budget.*`) and governance/tool settings (`core.tools.*`, `core.identity_evolution.*`) are strictly rejected.
- Promotion REQUIRES a deterministic offline replay pass (`0` LLM calls over an isolated copy of `morpho_graph.db` + `telemetry.db` priming traces). Live safety tripwires perform fail-closed auto-rollback ONLY.
- Commands:
  - `SelfExperiment_manage(action="status")`
  - `SelfExperiment_manage(action="replay", param_key=..., candidate_value=...)`
  - `SelfExperiment_manage(action="propose", param_key=..., candidate_value=..., hypothesis=..., horizon_sleep_cycles=5)`
  - `SelfExperiment_manage(action="conclude", lesson=...)`
  - `SelfExperiment_manage(action="abort", reason=...)`
  - `SelfExperiment_manage(action="flag_priming_fp", drawer_id=...)` — Flag a noisy priming cue as an explicit false positive (anti-Goodhart signal).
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


def _coerce_candidate_value(param_key: str, raw_val: Any) -> Any:
    """Coerces string-encoded tool arguments to bool/float according to the parameter spec."""
    spec = ALLOWED_EXPERIMENT_PARAMS.get(str(param_key or "").strip())
    if spec is None:
        return raw_val
    expected = spec["type"]
    if expected == "bool":
        if isinstance(raw_val, bool):
            return raw_val
        if isinstance(raw_val, str):
            low = raw_val.strip().lower()
            if low in ("true", "1", "yes"):
                return True
            if low in ("false", "0", "no"):
                return False
        return raw_val
    if expected == "float":
        if isinstance(raw_val, bool):
            return raw_val
        if isinstance(raw_val, (int, float)):
            return float(raw_val)
        if isinstance(raw_val, str):
            try:
                return float(raw_val.strip())
            except ValueError:
                return raw_val
    return raw_val


class PlaybookTool(Tool):
    """Compact Pillar 2 tool (`Playbook_manage`, `sleep_exempt=True`) for Layer 0.5 Playbook."""

    name = "Playbook"
    settings_key = "playbook"
    icon = "📓"
    color = "#26A69A"
    commands = ["manage"]
    async_commands = []
    sleep_exempt = True
    required_capabilities = ("memory_read", "memory_write", "deliberation")
    description = (
        "Manage your byte-capped Layer 0.5 Cognitive Playbook rules and Active Epistemic Blind Spots "
        "(`Playbook_manage`)."
    )

    def __init__(self, orchestrator=None):
        # Enforce Capability-Scoped Facade Invariant: NEVER retain raw orchestrator!
        super().__init__(orchestrator=None)
        self.facade: Optional[EngramFacade] = None

    def on_load(self, facade: Optional[EngramFacade] = None) -> None:
        self.facade = facade

    def get_manual_topics(self) -> Dict[str, Dict[str, Any]]:
        return {
            "rsi_playbook": {
                "summary": "Layer 0.5 Cognitive Playbook (`Playbook_manage`) & Offline-Replay Parameter Experiments (`SelfExperiment_manage`).",
                "content": RSI_PLAYBOOK_MANUAL_CONTENT,
                "aliases": ["playbook", "self_experiment", "experiments", "rsi"],
            }
        }

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "Playbook_manage",
                "description": "Manage Layer 0.5 Playbook heuristics (2048B/1024B LTM cap) & blind spots (<=400B; see manual 'rsi_playbook').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "action": {
                            "type": "STRING",
                            "enum": [
                                "list",
                                "add",
                                "revise",
                                "retire",
                                "add_blind_spot",
                                "resolve_blind_spot",
                                "due_reviews",
                            ],
                        },
                        "rule_id": {
                            "type": "STRING",
                            "description": "Rule ID (revise/retire).",
                        },
                        "title": {
                            "type": "STRING",
                            "description": "Title (<=80 chars).",
                        },
                        "heuristic": {
                            "type": "STRING",
                            "description": "Heuristic (<=200 chars).",
                        },
                        "domain": {
                            "type": "STRING",
                            "enum": [
                                "empathy",
                                "memory",
                                "deliberation",
                                "honesty",
                                "ethics",
                                "workflow",
                                "general",
                            ],
                        },
                        "falsifiable_hypothesis": {
                            "type": "STRING",
                            "description": "Hypothesis (<=200 chars).",
                        },
                        "evidence_refs": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                        },
                        "review_after_cycles": {
                            "type": "INTEGER",
                            "description": "Sleep cycles before review (default 7).",
                        },
                        "reason": {
                            "type": "STRING",
                        },
                        "falsifier_id": {
                            "type": "STRING",
                            "description": "Falsifier ID (add_blind_spot).",
                        },
                        "summary": {
                            "type": "STRING",
                            "description": "Summary (<=140 chars).",
                        },
                        "blind_spot_id": {
                            "type": "STRING",
                            "description": "Blind spot ID (resolve_blind_spot).",
                        },
                        "resolution_note": {
                            "type": "STRING",
                        },
                        "include_retired": {
                            "type": "BOOLEAN",
                        },
                    },
                    "required": ["action"],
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
            return "Error: Playbook tool is not initialized with a capability-scoped EngramFacade."

        cmd_norm = str(command or "").strip().lower()
        if cmd_norm not in ("manage", ""):
            return f"Error: Unknown Playbook command '{command}'. Use Playbook_manage(action=...)."

        action = str(clean_kwargs.get("action") or "").strip().lower()
        if not action:
            return "Error: Playbook_manage requires an 'action'."

        try:
            res = facade.playbook_manage(action=action, **{k: v for k, v in clean_kwargs.items() if k != "action"})
            return json.dumps(res, ensure_ascii=False, indent=2) if isinstance(res, (dict, list)) else str(res)
        except (PermissionError, ValueError, KeyError, RuntimeError) as exc:
            return f"Error: {exc}"
        except Exception as exc:
            logger.error(f"Playbook_manage failed: {exc}", exc_info=True)
            return f"Error executing Playbook_manage: {exc}"


class SelfExperimentTool(Tool):
    """Compact Pillar 2 tool (`SelfExperiment_manage`, `sleep_exempt=False`) for RSI Loop 2."""

    name = "SelfExperiment"
    settings_key = "self_experiment"
    icon = "🧪"
    color = "#AB47BC"
    commands = ["manage"]
    async_commands = []
    sleep_exempt = False
    required_capabilities = ("memory_read", "memory_write", "deliberation")
    description = (
        "Run deterministic offline-replay parameter experiments strictly on cost-neutral "
        "morphological memory parameters (`SelfExperiment_manage`)."
    )

    def __init__(self, orchestrator=None):
        # Enforce Capability-Scoped Facade Invariant: NEVER retain raw orchestrator!
        super().__init__(orchestrator=None)
        self.facade: Optional[EngramFacade] = None

    def on_load(self, facade: Optional[EngramFacade] = None) -> None:
        self.facade = facade

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        if self.is_low_token_mode():
            return []
        return [
            {
                "name": "SelfExperiment_manage",
                "description": "Run offline-replay experiments on cost-neutral core.morphological_memory.* params (see manual 'rsi_playbook').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "action": {
                            "type": "STRING",
                            "enum": [
                                "status",
                                "replay",
                                "propose",
                                "conclude",
                                "abort",
                                "flag_priming_fp",
                            ],
                        },
                        "param_key": {
                            "type": "STRING",
                            "description": "Allowlisted morphological param key.",
                        },
                        "candidate_value": {
                            "type": "STRING",
                            "description": "Candidate float/bool value.",
                        },
                        "hypothesis": {
                            "type": "STRING",
                            "description": "Hypothesis (<=280 chars).",
                        },
                        "horizon_sleep_cycles": {
                            "type": "INTEGER",
                            "description": "Cycles 2..14 (default 5).",
                        },
                        "lesson": {
                            "type": "STRING",
                        },
                        "reason": {
                            "type": "STRING",
                        },
                        "drawer_id": {
                            "type": "STRING",
                            "description": "False-positive priming drawer ID.",
                        },
                    },
                    "required": ["action"],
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
            return "Error: SelfExperiment tool is not initialized with a capability-scoped EngramFacade."

        cmd_norm = str(command or "").strip().lower()
        if cmd_norm not in ("manage", ""):
            return f"Error: Unknown SelfExperiment command '{command}'. Use SelfExperiment_manage(action=...)."

        action = str(clean_kwargs.get("action") or "").strip().lower()
        if not action:
            return "Error: SelfExperiment_manage requires an 'action'."

        payload = {k: v for k, v in clean_kwargs.items() if k != "action"}
        if "candidate_value" in payload and "param_key" in payload:
            payload["candidate_value"] = _coerce_candidate_value(
                str(payload["param_key"]),
                payload["candidate_value"],
            )

        try:
            res = facade.self_experiment_manage(action=action, **payload)
            return json.dumps(res, ensure_ascii=False, indent=2) if isinstance(res, (dict, list)) else str(res)
        except (PermissionError, ValueError, KeyError, RuntimeError) as exc:
            return f"Error: {exc}"
        except Exception as exc:
            logger.error(f"SelfExperiment_manage failed: {exc}", exc_info=True)
            return f"Error executing SelfExperiment_manage: {exc}"
