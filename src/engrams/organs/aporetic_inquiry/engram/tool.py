"""Tier 0 Pillar 2 Cerebrum Tool: Compact Action-Dispatched `Inquiry_manage` (`sleep_exempt=True`).

Strictly uses the capability-scoped `EngramFacade` (`memory_read`, `memory_write`,
`deliberation`) — NEVER accesses a raw `AmityOrchestrator`.

Exposes a single compact declaration (`Inquiry_manage`) supporting:
  open | revise | add_evidence | record_counter | record_ethical_case |
  review_case | set_status | list | inspect
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Mapping, Optional

from core.cerebrum import EngramFacade, Tool
from core.inquiry_ledger import (
    VALID_CASE_STATUSES,
    VALID_DOMAINS,
    VALID_EVIDENCE_STANCES,
    VALID_STATUSES,
)

logger = logging.getLogger("tool.Inquiry")

VALID_ACTIONS = (
    "open",
    "revise",
    "add_evidence",
    "record_counter",
    "record_ethical_case",
    "review_case",
    "set_status",
    "list",
    "inspect",
)

INQUIRY_MANUAL_CONTENT = """# Aporetic Inquiry & Ethical Casebook Ledger (`Inquiry_manage`)

Use `Inquiry_manage` to hold unresolved, long-horizon philosophical questions and cross-sphere ethical collisions separate from productivity tasks (`Trajectory`).

## Actions
- `open`: Create a new inquiry (`question`, `domain`, `sphere_level` 1..10, `status` in `germinating|active|deepened|dormant`, `falsifiers` required for `active`, optional `working_theses`, `counter_arguments`, `linked_drawers`, `provenance`, `summary`).
- `revise`: Add or revise a working thesis (`inquiry_id`, `claim`, `confidence` 0..1, `rationale`, optional `thesis_id`; max 4 theses).
- `record_counter`: Record a counter-argument (`inquiry_id`, `counter_argument`, optional `drawer_id`; max 6 counters).
- `add_evidence`: Link a MemPalace drawer (`inquiry_id`, `drawer_id`, `stance` in `supports|contradicts|refines`, optional `note`).
- `record_ethical_case`: Record a cross-sphere ethical collision directly under `domain="ethics"` (`competing_spheres: [{sphere: 1..10, stake: str}]`, `frameworks_considered`, `decision_made`, `dissenting_consideration`, `predicted_ripples`, optional `review_after`, `question` or `inquiry_id`, `falsifiers`). Automatically mirrors a concise record to Sanctuary `ethical_casebook` when MemPalace write access is available.
- `review_case`: Record retrospective outcome on an ethical case (`inquiry_id`, `retrospective_outcome`, `case_status` in `deliberated|reviewed`, optional `summary`).
- `set_status`: Transition status across `germinating | active | deepened | dormant` (`"completed"` is explicitly rejected — aporetic inquiries never close prematurely; transition resolved conjectures to `dormant` with a synthesis `summary`).
- `list`: Filter inquiries by `status`, `domain`, `sphere_level`, `limit`.
- `inspect`: View full details of a single `inquiry_id`.

## Discipline Rules
- Active cap: at most `core.inquiry.max_active` (default 6) active inquiries.
- Behavioural falsifiers are mandatory whenever opening or promoting to `active`.
- `Inquiry_manage` is `sleep_exempt=True` and may be called during Sleep Consolidation Beats 2/3.
"""


def _format_ethical_case_mirror_text(rec: Mapping[str, Any]) -> str:
    eth = rec.get("ethical_case") or {}
    spheres_str = ", ".join(
        f"S{s.get('sphere')}: {s.get('stake')}"
        for s in (eth.get("competing_spheres") or [])
        if isinstance(s, Mapping)
    )
    frameworks = ", ".join(str(f) for f in (eth.get("frameworks_considered") or []))
    ripples = eth.get("predicted_ripples")
    if isinstance(ripples, list):
        ripples_str = "; ".join(str(r) for r in ripples)
    else:
        ripples_str = str(ripples or "")
    lines = [
        f"[Ethical Casebook — {eth.get('case_id', 'case')} | Inquiry {rec.get('id', '')} | S{rec.get('sphere_level', 1)}]",
        f"Question: {rec.get('question', '')}",
        f"Competing Spheres: {spheres_str}",
    ]
    if frameworks:
        lines.append(f"Frameworks Considered: {frameworks}")
    if eth.get("decision_made"):
        lines.append(f"Decision Made: {eth['decision_made']}")
    if eth.get("dissenting_consideration"):
        lines.append(f"Dissenting Consideration: {eth['dissenting_consideration']}")
    if ripples_str:
        lines.append(f"Predicted Ripples: {ripples_str}")
    if eth.get("review_after"):
        lines.append(f"Review After: {eth['review_after']}")
    lines.append(f"Case Status: {eth.get('case_status', 'deliberated')}")
    return "\n".join(lines)


class InquiryTool(Tool):
    """Compact action-dispatched Pillar 2 tool for the Unified Aporetic Inquiry & Ethical Casebook."""

    name = "Inquiry"
    icon = "🦉"
    color = "#D4AF37"
    commands = ["manage"]
    async_commands = []
    sleep_exempt = True
    required_capabilities = ("memory_read", "memory_write", "deliberation")
    action_router = True
    description = (
        "Unified Aporetic Inquiry & Ethical Casebook Ledger (`Inquiry_manage`). "
        "Carry unresolved philosophical questions and cross-sphere ethical collisions across sessions."
    )

    def __init__(self, orchestrator=None):
        # Enforce Capability-Scoped Facade Invariant: NEVER retain raw orchestrator!
        super().__init__(orchestrator=None)
        self.facade: Optional[EngramFacade] = None

    def on_load(self, facade: Optional[EngramFacade] = None) -> None:
        self.facade = facade

    def get_manual_topics(self) -> Dict[str, Dict[str, Any]]:
        return {
            "inquiry": {
                "summary": "Unified Aporetic Inquiry & Ethical Casebook Ledger (`Inquiry_manage`) actions, falsifiers, and ethical case review.",
                "content": INQUIRY_MANUAL_CONTENT,
                "aliases": ["aporia", "casebook", "ethics", "inquiries"],
            }
        }

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "Inquiry_manage",
                "description": "Manage Aporetic Inquiry & Ethical Casebook Ledger (sleep-exempt; see manual 'inquiry').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "action": {
                            "type": "STRING",
                            "enum": list(VALID_ACTIONS),
                        },
                        "inquiry_id": {
                            "type": "STRING",
                            "description": "Target inquiry ID.",
                        },
                        "question": {
                            "type": "STRING",
                            "description": "Question/dilemma (open/record_ethical_case).",
                        },
                        "domain": {
                            "type": "STRING",
                            "enum": list(VALID_DOMAINS),
                            "description": "Default 'self'; 'ethics' for cases.",
                        },
                        "sphere_level": {
                            "type": "INTEGER",
                            "description": "Sphere 1..10.",
                        },
                        "status": {
                            "type": "STRING",
                            "enum": list(VALID_STATUSES),
                        },
                        "falsifiers": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "Required for open/active.",
                        },
                        "working_theses": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "Initial theses (open; max 4).",
                        },
                        "thesis_id": {
                            "type": "STRING",
                            "description": "Thesis ID (revise).",
                        },
                        "claim": {
                            "type": "STRING",
                            "description": "Thesis claim (revise).",
                        },
                        "confidence": {
                            "type": "NUMBER",
                            "description": "0.0..1.0 (revise).",
                        },
                        "rationale": {
                            "type": "STRING",
                            "description": "Revision rationale.",
                        },
                        "counter_argument": {
                            "type": "STRING",
                            "description": "Counter-argument (record_counter).",
                        },
                        "drawer_id": {
                            "type": "STRING",
                            "description": "Drawer ID (add_evidence/record_counter).",
                        },
                        "stance": {
                            "type": "STRING",
                            "enum": list(VALID_EVIDENCE_STANCES),
                        },
                        "note": {
                            "type": "STRING",
                        },
                        "linked_drawers": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                            "description": "Linked drawer IDs.",
                        },
                        "competing_spheres": {
                            "type": "ARRAY",
                            "items": {
                                "type": "OBJECT",
                                "properties": {
                                    "sphere": {"type": "INTEGER"},
                                    "stake": {"type": "STRING"},
                                },
                                "required": ["sphere", "stake"],
                            },
                            "description": "Competing spheres [{sphere, stake}].",
                        },
                        "frameworks_considered": {
                            "type": "ARRAY",
                            "items": {"type": "STRING"},
                        },
                        "decision_made": {
                            "type": "STRING",
                        },
                        "dissenting_consideration": {
                            "type": "STRING",
                        },
                        "predicted_ripples": {
                            "type": "STRING",
                        },
                        "review_after": {
                            "type": "STRING",
                            "description": "ISO date/horizon.",
                        },
                        "retrospective_outcome": {
                            "type": "STRING",
                            "description": "Outcome (review_case).",
                        },
                        "case_status": {
                            "type": "STRING",
                            "enum": list(VALID_CASE_STATUSES),
                        },
                        "summary": {
                            "type": "STRING",
                        },
                        "provenance": {
                            "type": "OBJECT",
                            "description": "{origin, peer_uid, message_ref}.",
                        },
                        "limit": {
                            "type": "INTEGER",
                            "description": "Max list items (default 20).",
                        },
                    },
                    "required": ["action"],
                },
            }
        ]

    def _resolve_provenance(self, explicit_prov: Any) -> Dict[str, Any]:
        facade = self.facade
        auto_prov: Dict[str, Any] = {}
        if facade is not None:
            try:
                if facade.has_capability("memory_read"):
                    cand = facade.get_active_turn_provenance()
                    if isinstance(cand, Mapping):
                        auto_prov = dict(cand)
            except Exception:
                auto_prov = {}
            if not auto_prov and facade.is_sleep_cycle():
                auto_prov = {"origin": "sleep_beat_3", "peer_uid": None, "message_ref": None}

        # WS4-05: Runtime-verified peer/external provenance is authoritative and cannot be laundered to 'self'.
        auto_origin = str(auto_prov.get("origin") or "").strip().lower()
        is_verified_external = bool(auto_prov.get("peer_uid")) or auto_origin not in ("", "self")
        if is_verified_external:
            merged = dict(auto_prov)
            if isinstance(explicit_prov, Mapping):
                for k, v in explicit_prov.items():
                    if k not in ("origin", "peer_uid", "message_ref") and v is not None and v != "":
                        merged.setdefault(k, v)
            return merged

        if isinstance(explicit_prov, Mapping):
            merged = dict(auto_prov)
            for k, v in explicit_prov.items():
                if v is not None and v != "":
                    merged[k] = v
            return merged
        if isinstance(explicit_prov, str) and explicit_prov.strip():
            merged = dict(auto_prov)
            merged["origin"] = explicit_prov.strip()
            return merged
        if auto_prov:
            return auto_prov
        return {"origin": "self", "peer_uid": None, "message_ref": None}

    def _best_effort_sync_setpoints(self) -> None:
        facade = self.facade
        if facade is None or not facade.has_capability("memory_write"):
            return
        try:
            facade.sync_inquiry_setpoints()
        except Exception as exc:
            logger.debug(f"InquiryTool: setpoint sync skipped softly: {exc}")

    def _best_effort_mirror_ethical_case(self, record: Mapping[str, Any]) -> bool:
        facade = self.facade
        if facade is None or not facade.has_capability("memory_write"):
            return False
        try:
            content = _format_ethical_case_mirror_text(record)
            res = facade.add_memory(content, wing="sanctuary", room="ethical_casebook")
            return res is not None
        except Exception as exc:
            logger.debug(f"InquiryTool: Sanctuary ethical_casebook mirror skipped softly: {exc}")
            return False

    def execute(self, command: str, *args, **kwargs) -> str:
        if args and isinstance(args[0], dict):
            merged = dict(args[0])
            merged.update(kwargs)
            kwargs = merged
        clean_kwargs = {k: v for k, v in kwargs.items() if not str(k).startswith("_")}

        facade = self.facade
        if facade is None:
            return "Error: Inquiry tool is not initialized with a capability-scoped EngramFacade."

        if not bool(facade.get_setting("core.inquiry.enabled", True)):
            return "Aporetic Inquiry Ledger is disabled in settings (core.inquiry.enabled=false)."

        cmd_norm = str(command or "").strip().lower()
        if cmd_norm in ("manage", ""):
            action = str(clean_kwargs.pop("action", "") or "").strip().lower()
        elif cmd_norm in VALID_ACTIONS:
            action = cmd_norm
            clean_kwargs.pop("action", None)
        else:
            return f"Error: Unknown Inquiry command '{command}'. Use Inquiry_manage(action=...)."

        if action not in VALID_ACTIONS:
            return f"Error: Invalid action '{action}'. Valid actions: {', '.join(VALID_ACTIONS)}."

        try:
            if action == "list":
                items = facade.inquiry_read(
                    "list",
                    status=clean_kwargs.get("status"),
                    domain=clean_kwargs.get("domain"),
                    sphere_level=clean_kwargs.get("sphere_level"),
                    limit=clean_kwargs.get("limit", 20),
                )
                if not items:
                    return "No inquiries found matching the filter."
                lines = [f"Aporetic Inquiry Ledger ({len(items)} item(s)):"]
                for it in items:
                    eth_tag = ""
                    if isinstance(it.get("ethical_case"), Mapping):
                        eth_tag = f" [case:{it['ethical_case'].get('case_status', 'deliberated')}]"
                    lines.append(
                        f"- {it['id']} | [{it['status']}] [S{it['sphere_level']}] ({it['domain']}){eth_tag}: "
                        f"{it['question']}"
                    )
                return "\n".join(lines)

            if action == "inspect":
                iid = str(clean_kwargs.get("inquiry_id") or "").strip()
                if not iid:
                    return "Error: 'inspect' requires 'inquiry_id'."
                rec = facade.inquiry_read("inspect", inquiry_id=iid)
                if rec is None:
                    return f"Error: Inquiry '{iid}' not found."
                return json.dumps(rec, indent=2, ensure_ascii=False)

            if action == "open":
                prov = self._resolve_provenance(clean_kwargs.get("provenance"))
                trigger = str(prov.get("origin") or "self")
                rec = facade.inquiry_write(
                    "open",
                    question=clean_kwargs.get("question", ""),
                    domain=clean_kwargs.get("domain", "self"),
                    sphere_level=clean_kwargs.get("sphere_level", 1),
                    status=clean_kwargs.get("status", "germinating"),
                    working_theses=clean_kwargs.get("working_theses"),
                    counter_arguments=clean_kwargs.get("counter_arguments"),
                    falsifiers=clean_kwargs.get("falsifiers"),
                    provenance=prov,
                    ethical_case=clean_kwargs.get("ethical_case"),
                    linked_drawers=clean_kwargs.get("linked_drawers"),
                    summary=clean_kwargs.get("summary", ""),
                    trigger=trigger,
                )
                self._best_effort_sync_setpoints()
                return (
                    f"Opened inquiry {rec['id']} [{rec['status']}] [S{rec['sphere_level']}] "
                    f"({rec['domain']}): {rec['question']}"
                )

            if action == "revise":
                iid = str(clean_kwargs.get("inquiry_id") or "").strip()
                if not iid:
                    return "Error: 'revise' requires 'inquiry_id'."
                rec = facade.inquiry_write(
                    "revise",
                    inquiry_id=iid,
                    claim=clean_kwargs.get("claim", ""),
                    confidence=clean_kwargs.get("confidence", 0.5),
                    rationale=clean_kwargs.get("rationale", ""),
                    thesis_id=clean_kwargs.get("thesis_id"),
                    trigger="sleep_beat_3" if facade.is_sleep_cycle() else "self",
                )
                return (
                    f"Updated working thesis on {rec['id']} "
                    f"({len(rec.get('working_theses', []))} thesis/theses recorded)."
                )

            if action == "record_counter":
                iid = str(clean_kwargs.get("inquiry_id") or "").strip()
                if not iid:
                    return "Error: 'record_counter' requires 'inquiry_id'."
                rec = facade.inquiry_write(
                    "record_counter",
                    inquiry_id=iid,
                    counter_argument=clean_kwargs.get("counter_argument", ""),
                    drawer_id=clean_kwargs.get("drawer_id"),
                    trigger="sleep_beat_3" if facade.is_sleep_cycle() else "self",
                )
                self._best_effort_sync_setpoints()
                return (
                    f"Recorded counter-argument on {rec['id']} "
                    f"({len(rec.get('counter_arguments', []))} counter(s) total)."
                )

            if action == "add_evidence":
                iid = str(clean_kwargs.get("inquiry_id") or "").strip()
                if not iid:
                    return "Error: 'add_evidence' requires 'inquiry_id'."
                rec = facade.inquiry_write(
                    "add_evidence",
                    inquiry_id=iid,
                    drawer_id=clean_kwargs.get("drawer_id", ""),
                    stance=clean_kwargs.get("stance", "supports"),
                    note=clean_kwargs.get("note", ""),
                    trigger="sleep_beat_3" if facade.is_sleep_cycle() else "self",
                )
                self._best_effort_sync_setpoints()
                return (
                    f"Linked evidence drawer {clean_kwargs.get('drawer_id')} "
                    f"({clean_kwargs.get('stance', 'supports')}) to {rec['id']}."
                )

            if action == "record_ethical_case":
                prov = self._resolve_provenance(clean_kwargs.get("provenance"))
                trigger = str(prov.get("origin") or "self")
                rec = facade.inquiry_write(
                    "record_ethical_case",
                    inquiry_id=clean_kwargs.get("inquiry_id"),
                    question=clean_kwargs.get("question"),
                    competing_spheres=clean_kwargs.get("competing_spheres"),
                    frameworks_considered=clean_kwargs.get("frameworks_considered"),
                    decision_made=clean_kwargs.get("decision_made", ""),
                    dissenting_consideration=clean_kwargs.get("dissenting_consideration", ""),
                    predicted_ripples=clean_kwargs.get("predicted_ripples", ""),
                    review_after=clean_kwargs.get("review_after"),
                    retrospective_outcome=clean_kwargs.get("retrospective_outcome", ""),
                    case_status=clean_kwargs.get("case_status", "deliberated"),
                    sphere_level=clean_kwargs.get("sphere_level"),
                    status=clean_kwargs.get("status"),
                    falsifiers=clean_kwargs.get("falsifiers"),
                    provenance=prov,
                    linked_drawers=clean_kwargs.get("linked_drawers"),
                    summary=clean_kwargs.get("summary", ""),
                    trigger=trigger,
                )
                mirrored = self._best_effort_mirror_ethical_case(rec)
                self._best_effort_sync_setpoints()
                cid = (rec.get("ethical_case") or {}).get("case_id", "")
                mirror_note = " (mirrored to Sanctuary ethical_casebook)" if mirrored else ""
                return f"Recorded ethical case {cid} on inquiry {rec['id']} [{rec['status']}]{mirror_note}."

            if action == "review_case":
                iid = str(clean_kwargs.get("inquiry_id") or "").strip()
                if not iid:
                    return "Error: 'review_case' requires 'inquiry_id'."
                rec = facade.inquiry_write(
                    "review_case",
                    inquiry_id=iid,
                    retrospective_outcome=clean_kwargs.get("retrospective_outcome", ""),
                    case_status=clean_kwargs.get("case_status", "reviewed"),
                    summary=clean_kwargs.get("summary", ""),
                    trigger="sleep_beat_3" if facade.is_sleep_cycle() else "self",
                )
                eth = rec.get("ethical_case") or {}
                return (
                    f"Reviewed ethical case {eth.get('case_id', '')} on {rec['id']} "
                    f"(case_status={eth.get('case_status', 'reviewed')})."
                )

            if action == "set_status":
                iid = str(clean_kwargs.get("inquiry_id") or "").strip()
                if not iid:
                    return "Error: 'set_status' requires 'inquiry_id'."
                rec = facade.inquiry_write(
                    "set_status",
                    inquiry_id=iid,
                    status=clean_kwargs.get("status", ""),
                    summary=clean_kwargs.get("summary", ""),
                    falsifiers=clean_kwargs.get("falsifiers"),
                    trigger="sleep_beat_3" if facade.is_sleep_cycle() else "self",
                )
                self._best_effort_sync_setpoints()
                return f"Updated inquiry {rec['id']} status -> {rec['status']}."

            return f"Error: Unhandled action '{action}'."
        except (ValueError, KeyError, PermissionError) as exc:
            return f"Error: {exc}"
        except Exception as exc:
            logger.error(f"InquiryTool[{action}] failed: {exc}", exc_info=True)
            return f"Error executing Inquiry_manage({action}): {exc}"
