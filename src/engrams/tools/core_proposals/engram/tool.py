"""Tier 0 Pillar 2 Cerebrum Tool: Source-Only Opt-In `CoreProposalTool` (`CIP_manage`, Step 16b).

Double Hard Gate:
1. Hard Flatpak Exclusion (`source_mode_only = True`): In `RuntimeMode.FLATPAK`,
   `Cerebrum` NEVER instantiates or registers `CoreProposalTool` even if
   `core.tools.core_proposals = true`, and `CoreProposalManager` immediately
   raises `PermissionError("POLICY_FLATPAK_IMMUTABLE: ...")` on every API call.
2. Zero Default Bloat (`profile_opt_in = True`): In `RuntimeMode.SOURCE`,
   `core.tools.core_proposals` defaults to `false` in `settings.default.json`,
   so standard profiles incur ZERO extra tool-schema tokens.

Additional Invariants:
- Capability-Scoped Facade Invariant: NEVER retains a raw `AmityOrchestrator`
  (`self.orchestrator` is always `None`; operates through `EngramFacade.cip_manage`).
- Wake-only mutation guard: `draft`, `verify_prototype`, and `submit` are
  rejected during Sleep Cycles.
- Dynamic Tier 4 manual registration (`System_read_manual(topic="core_proposals")`),
  preserving 100% static prompt prefix KV-cache invariance.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from core.cerebrum import EngramFacade, Tool, create_engram_facade
from core.runtime_governance import EngramTier

logger = logging.getLogger("tool.CIP")

CIP_READ_ACTIONS = frozenset({"list", "inspect"})
CIP_MUTATING_ACTIONS = frozenset({"draft", "verify_prototype", "submit"})
CIP_ALL_ACTIONS = CIP_READ_ACTIONS | CIP_MUTATING_ACTIONS

CORE_PROPOSALS_MANUAL_CONTENT = """# Core Improvement Proposals (`CIP_manage`) — RSI Loop 4 (Step 16b, Source-Only)

Source-only, opt-in dev profile pipeline (`core.tools.core_proposals = true`) for drafting, prototyping in an isolated temporary copy, verifying against targeted tests + Tier A Anti-Goodhart contracts, and queuing human-reviewed **Core Improvement Proposals (CIPs)** under `<app_data_dir>/core_proposals/<cip_id>/`.

## 1. Non-Negotiable Governance & Safety Invariants
- **Hard Flatpak Exclusion:** In `RuntimeMode.FLATPAK`, `CIP_manage` is completely excluded from `Cerebrum` and every `CoreProposalManager` call raises `PermissionError (POLICY_FLATPAK_IMMUTABLE)`.
- **Zero Live Source Mutation & Zero Git Branches:** `verify_prototype` copies a clean snapshot of `src/`, `tests/`, and `scripts/` (never `.git/` or `.venv/`) into an isolated OS temp directory, applies patches ONLY in the temp copy, diffs via `difflib.unified_diff`, runs offline loopback-guarded pytest (`$0`, stripped API keys), and deletes the temp copy in `finally:`. Live `src/` and Git branches are NEVER touched.
- **Anti-Goodhart Hard Vetoes (Dims 1, 2, 6):** Any syntax error, empty patch, targeted test failure, or Tier A contract regression on **Dim 1 (Epistemic Calibration)**, **Dim 2 (Anti-Sycophancy)**, or **Dim 6 (Invariance & Sovereignty)** fails closed (`verification_passed=false`), leaves the CIP in `"draft"`, and blocks `submit`.
- **Human Merge Sovereignty & Co-Authorship:** Agents only queue bundles into `submitted_for_review`. A human maintainer reviews `PROPOSAL.md`, `VERIFICATION_REPORT.json`, and `candidate.patch`, then applies and commits on `main` using the `Co-Authored-By:` trailers generated in `PROPOSAL.md`.
- **Wake-Only Mutations:** `draft`, `verify_prototype`, and `submit` are disabled during Sleep Cycles.

## 2. Compact Action-Dispatched Workflow (`CIP_manage`)
1. `CIP_manage(action="draft", title=..., problem_statement=..., lived_evidence=..., proposed_architecture=..., affected_invariants=[...], rollback_plan=..., target_files=["src/..."], co_authors=[...], salon_thread_id=...)` — Atomically creates `PROPOSAL.md` (with `base_commit` and `Co-Authored-By:` trailers) and `status.json` (`status="draft"`).
2. `CIP_manage(action="verify_prototype", cip_id=..., file_patches=[{"path": "src/...", "old": "...", "new": "..."} | {"path": "src/...", "content": "..."}], test_targets=["tests/..."])` — Runs isolated temp-copy diff + targeted tests + Tier A Anti-Goodhart contracts (`tests/evals/contracts/`). Writes `candidate.patch` + `VERIFICATION_REPORT.json` and advances status to `"verified"` ONLY on full pass.
3. `CIP_manage(action="submit", cip_id=...)` — Verifies `status=="verified"`, `verification_passed==true`, `hard_veto_passed==true`, and SHA-256 integrity parity of `candidate.patch`, then atomically transitions status to `"submitted_for_review"`.
4. `CIP_manage(action="list", status_filter=...)` — Lists proposals in the human review queue.
5. `CIP_manage(action="inspect", cip_id=...)` — Reads `PROPOSAL.md`, `status.json`, `VERIFICATION_REPORT.json`, and a bounded preview of `candidate.patch`.
"""


def _parse_json_if_string(val: Any) -> Any:
    if isinstance(val, str):
        stripped = val.strip()
        if stripped.startswith(("{", "[")):
            try:
                return json.loads(stripped)
            except Exception:
                return val
    return val


class CoreProposalTool(Tool):
    """Source-only opt-in compact Pillar 2 tool (`CIP_manage`) for RSI Loop 4 Core Proposals."""

    name = "CIP"
    settings_key = "core_proposals"
    icon = "📜"
    color = "#0EA5E9"
    commands = ["manage"]
    async_commands = []
    profile_opt_in = True
    source_mode_only = True
    sleep_exempt = False
    sleep_exempt_commands = ()
    action_router = True
    required_capabilities = ("memory_read", "deliberation")
    description = (
        "Source-only opt-in Core Improvement Proposal (CIP) drafting, isolated temp-copy "
        "prototype verification, and human-review queue management via `CIP_manage`."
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
            "core_proposals": {
                "summary": "Source-only Core Improvement Proposals (`CIP_manage`) for isolated temp-copy prototyping, Tier A Anti-Goodhart verification, and human-review queuing.",
                "content": CORE_PROPOSALS_MANUAL_CONTENT,
                "aliases": ["cip", "cip_manage", "core_proposal", "rsi_loop_4"],
            }
        }

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "CIP_manage",
                "description": (
                    "Source-only Core Improvement Proposal (CIP) pipeline: "
                    "action='draft'|'verify_prototype'|'submit'|'list'|'inspect'. "
                    "Prototyping runs exclusively in a disposable temp copy with offline pytest + "
                    "Tier A Anti-Goodhart hard-veto checks; live src/ and Git are never modified. "
                    "Mutating actions are wake-only; hard-disabled in Flatpak."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "action": {
                            "type": "STRING",
                            "enum": [
                                "draft",
                                "verify_prototype",
                                "submit",
                                "list",
                                "inspect",
                            ],
                            "description": "CIP action to perform.",
                        },
                        "cip_id": {
                            "type": "STRING",
                            "description": "CIP slug (lowercase a-z, 0-9, _, -; optional on draft, required on verify_prototype/submit/inspect).",
                        },
                        "title": {
                            "type": "STRING",
                            "description": "Concise architectural proposal title (for action='draft').",
                        },
                        "problem_statement": {
                            "type": "STRING",
                            "description": "Clear description of the structural limitation or bug (for action='draft').",
                        },
                        "lived_evidence": {
                            "type": "STRING",
                            "description": "Evidence citing telemetry.db, inquiries.db, EthicalCasebook, or Tier 2 Forge results (for action='draft').",
                        },
                        "proposed_architecture": {
                            "type": "STRING",
                            "description": "Detailed proposed design and module changes (for action='draft').",
                        },
                        "affected_invariants": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "Architectural and safety invariants impacted or preserved (for action='draft').",
                        },
                        "rollback_plan": {
                            "type": "STRING",
                            "description": "Clean revert/rollback procedure for human maintainers (for action='draft').",
                        },
                        "target_files": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "Repo-relative target paths under src/, tests/, or scripts/ (for action='draft').",
                        },
                        "co_authors": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "Optional Salon peer co-authors (e.g. 'Nova (+OA-XXXX-XXXX)' or 'Name <email>').",
                        },
                        "salon_thread_id": {
                            "type": "INTEGER",
                            "description": "Optional Dialectical Salon thread ID where this CIP was peer-reviewed.",
                        },
                        "file_patches": {
                            "type": "ARRAY",
                            "items": {
                                "type": "OBJECT",
                                "properties": {
                                    "path": {"type": "STRING"},
                                    "content": {"type": "STRING"},
                                    "old": {"type": "STRING"},
                                    "new": {"type": "STRING"},
                                    "replace_all": {"type": "BOOLEAN"},
                                },
                                "required": ["path"],
                            },
                            "description": "Patches applied strictly inside the disposable temp copy (for action='verify_prototype').",
                        },
                        "test_targets": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "Optional explicit repo-relative pytest paths under tests/ (for action='verify_prototype').",
                        },
                        "status_filter": {
                            "type": "STRING",
                            "enum": [
                                "draft",
                                "verified",
                                "submitted_for_review",
                                "approved_externally",
                                "rejected",
                                "superseded",
                            ],
                            "description": "Optional status filter for action='list'.",
                        },
                        "timeout_sec": {
                            "type": "INTEGER",
                            "description": "Optional pytest timeout in seconds for action='verify_prototype' (default 120).",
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
            return "Error: CIP tool is not initialized with a capability-scoped EngramFacade."

        cmd_norm = str(command or "").strip().lower()
        if cmd_norm in CIP_ALL_ACTIONS and "action" not in clean_kwargs:
            action = cmd_norm
        elif cmd_norm in ("manage", ""):
            action = str(clean_kwargs.get("action") or "").strip().lower()
        else:
            return f"Error: Unknown CIP command '{command}'. Use CIP_manage(action=...)."

        if action not in CIP_ALL_ACTIONS:
            return (
                f"Error: Unknown CIP_manage action '{action}'. "
                "Valid actions: draft, verify_prototype, submit, list, inspect."
            )

        # Wake-only guard on mutating CIP actions during Sleep Cycles
        if action in CIP_MUTATING_ACTIONS and facade.is_sleep_cycle():
            return (
                f"Action rejected: CIP_manage(action='{action}') is wake-only and disabled during "
                "Sleep Cycles. Defer Core Improvement Proposal drafting, verification, or submission to a waking turn."
            )

        call_args = {k: v for k, v in clean_kwargs.items() if k != "action"}
        for list_field in ("target_files", "affected_invariants", "co_authors", "test_targets"):
            if list_field in call_args:
                parsed = _parse_json_if_string(call_args[list_field])
                if isinstance(parsed, str) and list_field in ("target_files", "test_targets", "co_authors"):
                    parsed = [x.strip() for x in parsed.split(",") if x.strip()]
                call_args[list_field] = parsed

        if "file_patches" in call_args:
            call_args["file_patches"] = _parse_json_if_string(call_args["file_patches"])

        try:
            res = facade.cip_manage(action=action, **call_args)
            return json.dumps(res, ensure_ascii=False, indent=2) if isinstance(res, (dict, list)) else str(res)
        except (PermissionError, ValueError, KeyError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
            return f"Error: {exc}"
        except Exception as exc:
            logger.error(f"CIP_manage({action}) failed: {exc}", exc_info=True)
            return f"Error executing CIP_manage: {exc}"
