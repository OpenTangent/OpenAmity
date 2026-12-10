"""Tier 0 Pillar 2 Cerebrum Tool: Profile Opt-In `ForgeTool` (`Forge_manage`, Step 15).

Strictly enforces:
- Profile opt-in default (`profile_opt_in = True`, `core.tools.forge = false` in
  `settings.default.json`) so casual profiles incur ZERO extra tool-schema tokens.
- Capability-Scoped Facade Invariant: NEVER retains a raw `AmityOrchestrator`
  (`self.orchestrator` is always `None`; operates through `EngramFacade.forge_manage`).
- Wake-only mutation guard: `scaffold`, `fork_to_tier2`, `write_file`, `verify`,
  `activate`, `rollback`, and `export_oap` are strictly rejected during Sleep Cycles.
- Pillars 2 (`tools`) & 7 (`cognitive_organs`) ONLY in Tier 2 Forge; Pillar 5 (`gui`)
  and Core Kernel paths are forbidden.
- Dynamic Tier 4 manual registration (`System_read_manual(topic="engram_forge")`).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from core.cerebrum import EngramFacade, Tool, create_engram_facade
from core.runtime_governance import EngramTier

logger = logging.getLogger("tool.Forge")

FORGE_READ_ACTIONS = frozenset({"status"})
FORGE_MUTATING_ACTIONS = frozenset(
    {
        "scaffold",
        "fork_to_tier2",
        "write_file",
        "verify",
        "activate",
        "rollback",
        "export_oap",
    }
)
FORGE_ALL_ACTIONS = FORGE_READ_ACTIONS | FORGE_MUTATING_ACTIONS

ENGRAM_FORGE_MANUAL_CONTENT = """# Agent Engram Forge — Tier 2 Authoring & Peer Sharing (Step 15, RSI Loop 3)

Opt-in autonomous authoring pipeline (`core.tools.forge = true`) for building, verifying, activating, rolling back, and sharing **Tier 2 Agent-Private Engrams** under `<agent_dir>/engrams/` — working identically in Flatpak and Source modes.

## 1. Strict Governance & Pillar Scope
- **Allowed Pillars ONLY:** Pillar 2 (`tools`) and Pillar 7 (`cognitive_organs`: `interoception`, `memory_lens`, `consolidation_beat`, `deliberation`, `playbook`).
- **Excluded Pillars:** Pillar 5 (`gui`), workers, voice, media, presets, `system_protected: true` Tier 0 Engrams, Core Kernel paths (`/app/src/`, `src/core/`), and sibling `agents/<other>/` workspaces are strictly forbidden.
- **Capability Monotonicity:** A Tier 2 Engram cannot declare or statically import capabilities (`network`, `subprocess`, etc.) exceeding the host agent's configured capability ceiling.
- **KV-Cache Invariance:** Pillar 7 organs must never touch the static prompt prefix; dynamic contributions flow strictly inside `[OPENAMITY_MEMORY_BEGIN]...[OPENAMITY_MEMORY_END]` and honor `low_token_behavior` (`full | compact | skip`).
- **Wake-Only Mutations:** All mutating `Forge_manage` actions are disabled during Sleep Cycles.

## 2. Compact Action-Dispatched Pipeline (`Forge_manage`)
1. `Forge_manage(action="scaffold", engram_id=..., kind="tool|interoception|memory_lens|consolidation_beat|deliberation|playbook", description=..., capabilities=[...], low_token_behavior="compact", version="0.1.0")` — Stage a clean starter package with `manifest.json`, `RATIONALE.md`, and pre-built framework contract tests under `.staging/<engram_id>/`.
2. `Forge_manage(action="fork_to_tier2", source_engram_id=..., new_engram_id=...)` — Copy-on-write fork a non-`system_protected` Tier 0/1 Pillar 2/7 Engram into `.staging/` with upstream drift provenance.
3. `Forge_manage(action="write_file", engram_id=..., rel_path=..., content=...)` — Atomically edit files inside `.staging/<engram_id>/` (invalidates prior verification receipt).
4. `Forge_manage(action="verify", engram_id=...)` — Run `ForgeStaticAnalyzer` (manifest, governance, capability ceiling, Python AST) and `ForgeTestRunner` (isolated loopback-guarded subprocess `pytest` + framework contract checks). Writes `.forge_verification.json` on pass.
5. `Forge_manage(action="activate", engram_id=...)` — Atomically snapshot any prior Tier 2 version into `.rollback/<engram_id>/`, promote verified files into live Tier 2 under `state_barrier`, and hot-reload for this agent only (automatically deferred until `finish_thinking()` if mid-turn).
6. `Forge_manage(action="rollback", engram_id=...)` — Restore `.rollback/<engram_id>/` (or disable cleanly if no prior revision existed) and hot-reload.
7. `Forge_manage(action="status", engram_id=...)` — Inspect staged workspaces, installed Tier 2 Engrams, quarantine/fault counters, rollback availability, and upstream drift.
8. `Forge_manage(action="export_oap", engram_id=..., rationale=..., known_limitations=..., from_staging=False)` — Run `RATIONALE.md` + notes through the fail-closed Step 13 `S2/S3` privacy gate and export a SHA-256-verified `.oap` + `VALIDATION_REPORT.json` to `engram_commons/`.

## 3. Crash Isolation & Human-Confirmed Peer Adoption
- **Auto-Quarantine:** Tier 2 organs hitting 3 consecutive runtime exceptions or timeout violations auto-quarantine, restore `.rollback/<engram_id>/` if present, preserve the turn loop, and queue a structured `[SYSTEM_NOTIFICATION]` with `engram_id`, failing hook, error, last 3 frames inside the Engram, and restored `rollback_version`.
- **Consent-First Peer Boundary:** Peer `.oap` rationales are wrapped as `[UNTRUSTED_PEER_ARTIFACT | provenance=peer_untrusted]`. Installing another agent's `.oap` requires explicit human confirmation in `v0.4.x`.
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


class ForgeTool(Tool):
    """Profile opt-in compact Pillar 2 tool (`Forge_manage`) for RSI Loop 3 Tier 2 Engram Forge."""

    name = "Forge"
    settings_key = "forge"
    icon = "⚒️"
    color = "#D97706"
    commands = ["manage"]
    async_commands = []
    profile_opt_in = True
    sleep_exempt = False
    sleep_exempt_commands = ()
    action_router = True
    required_capabilities = ("memory_read", "deliberation", "filesystem_agent")
    description = (
        "Author, fork, statically analyze, sandbox-test, activate, rollback, and share "
        "Tier 2 Agent-Private Engrams (Pillars 2 & 7 only) via `Forge_manage`."
    )

    def __init__(self, orchestrator=None):
        # Enforce Capability-Scoped Facade Invariant: NEVER retain raw orchestrator!
        super().__init__(orchestrator=None)
        self.facade: Optional[EngramFacade] = None
        if orchestrator is not None:
            self.facade = create_engram_facade(
                orchestrator=orchestrator,
                settings_manager=getattr(orchestrator, "settings_manager", None),
                agent_id=str(getattr(orchestrator, "agent_id", None) or "default"),
                tier=EngramTier.SYSTEM,
                granted_capabilities=self.required_capabilities,
            )

    def on_load(self, facade: Optional[EngramFacade] = None) -> None:
        if facade is not None:
            self.facade = facade

    def get_manual_topics(self) -> Dict[str, Dict[str, Any]]:
        return {
            "engram_forge": {
                "summary": "Agent Engram Forge (`Forge_manage`) for Tier 2 Pillar 2/7 authoring, AST/pytest gating, hot-reload/rollback, and privacy-gated peer .oap sharing.",
                "content": ENGRAM_FORGE_MANUAL_CONTENT,
                "aliases": ["forge", "forge_manage", "tier2_forge", "rsi_loop_3"],
            }
        }

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "Forge_manage",
                "description": (
                    "Manage Tier 2 Agent-Private Engrams (Pillars 2 tools & 7 cognitive_organs ONLY): "
                    "action='scaffold'|'fork_to_tier2'|'write_file'|'verify'|'activate'|'rollback'|'status'|'export_oap'. "
                    "Mutating actions are wake-only; activation requires passing AST + loopback-guarded pytest verification."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "action": {
                            "type": "STRING",
                            "enum": [
                                "scaffold",
                                "fork_to_tier2",
                                "write_file",
                                "verify",
                                "activate",
                                "rollback",
                                "status",
                                "export_oap",
                            ],
                            "description": "Engram Forge action to perform.",
                        },
                        "engram_id": {
                            "type": "STRING",
                            "description": "Target Tier 2 Engram slug (lowercase a-z, 0-9, _, -).",
                        },
                        "kind": {
                            "type": "STRING",
                            "enum": [
                                "tool",
                                "interoception",
                                "memory_lens",
                                "consolidation_beat",
                                "deliberation",
                                "playbook",
                            ],
                            "description": "Engram kind for action='scaffold'.",
                        },
                        "description": {
                            "type": "STRING",
                            "description": "Short description for action='scaffold'.",
                        },
                        "capabilities": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "Declared capabilities for action='scaffold' (must fit within agent ceiling).",
                        },
                        "low_token_behavior": {
                            "type": "STRING",
                            "enum": ["full", "compact", "skip"],
                            "description": "Low-token mode behavior for Pillar 7 organs (default 'compact').",
                        },
                        "version": {
                            "type": "STRING",
                            "description": "Semantic version string (default '0.1.0').",
                        },
                        "source_engram_id": {
                            "type": "STRING",
                            "description": "Existing non-protected Tier 0/1 Pillar 2/7 engram_id for action='fork_to_tier2'.",
                        },
                        "new_engram_id": {
                            "type": "STRING",
                            "description": "Optional renamed engram_id for action='fork_to_tier2'.",
                        },
                        "rel_path": {
                            "type": "STRING",
                            "description": "Relative file path inside .staging/<engram_id>/ for action='write_file'.",
                        },
                        "content": {
                            "type": "STRING",
                            "description": "UTF-8 file content for action='write_file'.",
                        },
                        "rationale": {
                            "type": "STRING",
                            "description": "Anonymized author rationale for action='export_oap' (S2/S3 privacy-gated).",
                        },
                        "known_limitations": {
                            "type": "STRING",
                            "description": "Honest known limitations for action='export_oap'.",
                        },
                        "from_staging": {
                            "type": "BOOLEAN",
                            "description": "Export from verified .staging/<engram_id>/ instead of live Tier 2 (default false).",
                        },
                        "overwrite": {
                            "type": "BOOLEAN",
                            "description": "Replace existing staged directory for action='scaffold' (default false).",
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
            return "Error: Forge tool is not initialized with a capability-scoped EngramFacade."

        cmd_norm = str(command or "").strip().lower()
        if cmd_norm in FORGE_ALL_ACTIONS and "action" not in clean_kwargs:
            action = cmd_norm
        elif cmd_norm in ("manage", ""):
            action = str(clean_kwargs.get("action") or "").strip().lower()
        else:
            return f"Error: Unknown Forge command '{command}'. Use Forge_manage(action=...)."

        if action not in FORGE_ALL_ACTIONS:
            return (
                f"Error: Unknown Forge_manage action '{action}'. "
                "Valid actions: scaffold, fork_to_tier2, write_file, verify, activate, rollback, status, export_oap."
            )

        # Wake-only guard on all mutating Forge actions during Sleep Cycles
        if action in FORGE_MUTATING_ACTIONS and facade.is_sleep_cycle():
            return (
                f"Action rejected: Forge_manage(action='{action}') is wake-only and disabled during "
                "Sleep Cycles. Defer Tier 2 Engram authoring, activation, rollback, or export to a waking turn."
            )

        call_args = {k: v for k, v in clean_kwargs.items() if k != "action"}
        if "from_staging" in call_args:
            call_args["from_staging"] = _coerce_bool(call_args["from_staging"], False)
        if "overwrite" in call_args:
            call_args["overwrite"] = _coerce_bool(call_args["overwrite"], False)
        if "capabilities" in call_args and isinstance(call_args["capabilities"], str):
            call_args["capabilities"] = [
                c.strip() for c in call_args["capabilities"].split(",") if c.strip()
            ]

        try:
            res = facade.forge_manage(action=action, **call_args)
            return json.dumps(res, ensure_ascii=False, indent=2) if isinstance(res, (dict, list)) else str(res)
        except (PermissionError, ValueError, KeyError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
            return f"Error: {exc}"
        except Exception as exc:
            logger.error(f"Forge_manage({action}) failed: {exc}", exc_info=True)
            return f"Error executing Forge_manage: {exc}"
