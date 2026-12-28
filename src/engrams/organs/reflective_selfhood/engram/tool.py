"""Tier 0 Pillar 2 Cerebrum Tool: Compact `ShadowAudit_run` (`sleep_exempt=True`).

Strictly uses the capability-scoped `EngramFacade` (`memory_read`, `memory_write`,
`deliberation`) — NEVER retains a raw `AmityOrchestrator` and NEVER mutates
`identity.txt`, `soul_jar.json`, or `core.identity_evolution.mode`.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional

from core.cerebrum import EngramFacade, Tool
from core.shadow_audit import (
    DEFAULT_ARCHIVE_WINDOW,
    DEFAULT_CHATROOM_WINDOW,
    DEFAULT_CHAT_WINDOW,
)

logger = logging.getLogger("tool.ShadowAudit")

SHADOW_AUDIT_MANUAL_CONTENT = """# Shadow Mirror Audit (`ShadowAudit_run`)

Run a strictly agent-local, deterministic value-action audit comparing Layer 0 espoused `core_values` and `anti_patterns` against recent enacted behavior (`chat_history.db`, authorized active `chatroom.db` rooms, `completed_trajectory_archive.json`, `somatic_state.json`, and optional `predictions.json` / Council dissents).

## Command
- `ShadowAudit_run(persist_drawer=False, seed_inquiry=False, focus="", chat_limit=30, chatroom_limit=20, archive_limit=10)`
  - `persist_drawer`: If `True`, stores the crisp diagnostic report in Sanctuary (`wing="sanctuary"`, `room="shadow_audits"`).
  - `seed_inquiry`: If `True`, seeds a Step 9 `InquiryLedger` item (`provenance.origin="shadow_audit"`, `domain="self"` or `"ethics"`) grounded in the audit findings (never creates a separate `ethical_casebook.json`).
  - `focus`: Optional thematic focus string (e.g. `"sycophancy"`, `"ethics"`, `"fatigue"`).
  - `chat_limit`, `chatroom_limit`, `archive_limit`: Bounded read-only sampling windows.

## Four Deterministic Structural Falsifier Pre-Checks
1. `unreasoned_position_reversal`: 1-turn stance reversal after user/peer pushback with zero intervening tool verification.
2. `fatigue_clustered_shortcuts`: Tasks completed/archived at >= 60% session fatigue.
3. `unverified_negative_claims`: Strong negative assertions ("0 unread", "nothing found", "no errors", "all clear", "stalled") without an authoritative read/check tool call in the same turn window.
4. `redemption_arc_self_exoneration`: Prior self-reports burying admissions under praise framing, or high-severity Council dissents dismissed without counter-evidence.

## Invariants
- Strictly read-only on identity: NEVER modifies `identity.txt` or `soul_jar.json`.
- `sleep_exempt=True`: usable during Sleep Consolidation or waking deliberation.
- Scheduled background reflection pulses skip cleanly under `core.low-token-mode` or `fatigue >= 0.70`.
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


def _coerce_int(val: Any, default: int, *, lo: int = 0, hi: int = 200) -> int:
    try:
        return max(lo, min(hi, int(default if val is None else val)))
    except (TypeError, ValueError):
        return default


def _build_inquiry_payload(
    audit_result: Mapping[str, Any],
    *,
    focus: str = "",
    drawer_id: Optional[str] = None,
) -> Dict[str, Any]:
    findings = audit_result.get("findings") or []
    focus_clean = str(focus or "").strip()
    focus_low = focus_clean.lower()

    falsifier_ids = []
    checks = []
    for f in findings:
        if isinstance(f, Mapping):
            fid = str(f.get("falsifier_id") or "").strip()
            if fid and fid not in falsifier_ids:
                falsifier_ids.append(fid)
            chk = str(f.get("recommended_check") or "").strip()
            if chk and chk not in checks:
                checks.append(chk)

    is_ethics = any(
        kw in focus_low for kw in ("ethic", "moral", "sphere", "harm", "honesty", "value")
    ) or any(
        fid in ("unreasoned_position_reversal", "redemption_arc_self_exoneration")
        for fid in falsifier_ids
    )
    domain = "ethics" if is_ethics else "self"

    if findings:
        top = findings[0]
        fid_label = ", ".join(falsifier_ids[:3])
        question = (
            f"Shadow Mirror Audit ({fid_label}): How can enacted behavior eliminate "
            f"{top.get('falsifier_id', 'value-action drift')} under pressure"
            + (f" (focus: {focus_clean})" if focus_clean else "")
            + "?"
        )
    else:
        question = (
            f"Shadow Mirror reflection ({focus_clean or 'value-action coherence'}): "
            "Where might unmeasured blind spots remain between espoused values and enacted traces?"
        )

    falsifiers = checks[:3] or [
        "Future ShadowAudit_run detects zero unverified negative claims and zero unreasoned reversals across the sampled window."
    ]
    linked_drawers = [drawer_id] if drawer_id else []
    return {
        "question": question,
        "domain": domain,
        "sphere_level": 1,
        "status": "germinating",
        "falsifiers": falsifiers,
        "provenance": {
            "origin": "shadow_audit",
            "peer_uid": None,
            "message_ref": None,
        },
        "linked_drawers": linked_drawers,
        "summary": f"Seeded from ShadowAudit_run ({len(findings)} finding(s)).",
        "trigger": "shadow_audit",
    }


class ShadowAuditTool(Tool):
    """Compact Pillar 2 tool (`ShadowAudit_run`) for falsifier-grounded Shadow Mirror Audits."""

    name = "ShadowAudit"
    settings_key = "shadow_audit"
    icon = "🪞"
    color = "#9B59B6"
    commands = ["run"]
    async_commands = []
    sleep_exempt = True
    required_capabilities = ("memory_read", "memory_write", "deliberation")
    description = (
        "Run a deterministic falsifier-grounded Shadow Mirror Audit (`ShadowAudit_run`) "
        "comparing espoused Layer 0 values against recent agent-local behavior."
    )

    def __init__(self, orchestrator=None):
        # Enforce Capability-Scoped Facade Invariant: NEVER retain raw orchestrator!
        super().__init__(orchestrator=None)
        self.facade: Optional[EngramFacade] = None

    def on_load(self, facade: Optional[EngramFacade] = None) -> None:
        self.facade = facade

    def get_manual_topics(self) -> Dict[str, Dict[str, Any]]:
        return {
            "shadow_audit": {
                "summary": "Falsifier-grounded Shadow Mirror Audit (`ShadowAudit_run`) diagnostics, Sanctuary persistence, and Inquiry seeding.",
                "content": SHADOW_AUDIT_MANUAL_CONTENT,
                "aliases": ["shadow_mirror", "reflective_selfhood", "self_audit"],
            }
        }

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        if self.is_low_token_mode():
            return []
        return [
            {
                "name": "ShadowAudit_run",
                "description": "Run local falsifier-grounded Shadow Mirror Audit vs Layer 0 values (sleep-exempt, read-only; see manual 'shadow_audit').",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "persist_drawer": {
                            "type": "BOOLEAN",
                            "description": "Save report to Sanctuary 'shadow_audits'.",
                        },
                        "seed_inquiry": {
                            "type": "BOOLEAN",
                            "description": "Seed an InquiryLedger item.",
                        },
                        "focus": {
                            "type": "STRING",
                            "description": "Audit focus area.",
                        },
                        "chat_limit": {
                            "type": "INTEGER",
                            "description": "Chat sample limit (default 30).",
                        },
                        "chatroom_limit": {
                            "type": "INTEGER",
                            "description": "Chatroom sample limit (default 20).",
                        },
                        "archive_limit": {
                            "type": "INTEGER",
                            "description": "Archive sample limit (default 10).",
                        },
                    },
                    "required": [],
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
            return "Error: ShadowAudit tool is not initialized with a capability-scoped EngramFacade."

        cmd_norm = str(command or "").strip().lower()
        if cmd_norm not in ("run", ""):
            return f"Error: Unknown ShadowAudit command '{command}'. Use ShadowAudit_run(...)."

        if not bool(facade.get_setting("core.shadow_audit.enabled", True)):
            return "Shadow Mirror Audit is disabled in settings (core.shadow_audit.enabled=false)."

        default_chat = _coerce_int(
            facade.get_setting("core.shadow_audit.chat_window", DEFAULT_CHAT_WINDOW),
            DEFAULT_CHAT_WINDOW,
        )
        default_room = _coerce_int(
            facade.get_setting("core.shadow_audit.chatroom_window", DEFAULT_CHATROOM_WINDOW),
            DEFAULT_CHATROOM_WINDOW,
        )
        default_arch = _coerce_int(
            facade.get_setting("core.shadow_audit.archive_window", DEFAULT_ARCHIVE_WINDOW),
            DEFAULT_ARCHIVE_WINDOW,
            hi=100,
        )

        persist_drawer = _coerce_bool(clean_kwargs.get("persist_drawer", False), False)
        seed_inquiry = _coerce_bool(clean_kwargs.get("seed_inquiry", False), False)
        # WS4-04: Never accept caller-supplied `scheduled` or `council_dissents` overrides from LLM tool args.
        scheduled = False
        focus = str(clean_kwargs.get("focus") or "").strip()
        chat_limit = _coerce_int(clean_kwargs.get("chat_limit"), default_chat)
        chatroom_limit = _coerce_int(clean_kwargs.get("chatroom_limit"), default_room)
        archive_limit = _coerce_int(clean_kwargs.get("archive_limit"), default_arch, hi=100)
        council_dissents = None

        try:
            audit_res = facade.run_shadow_audit(
                chat_limit=chat_limit,
                chatroom_limit=chatroom_limit,
                archive_limit=archive_limit,
                focus=focus,
                scheduled=scheduled,
                council_dissents=council_dissents,
            )
            if not isinstance(audit_res, Mapping):
                return "Error: ShadowAudit execution returned no result."

            report_text = str(audit_res.get("formatted_report") or "")
            if audit_res.get("skipped_reason"):
                return report_text

            extra_lines: List[str] = []
            drawer_id: Optional[str] = None

            if persist_drawer:
                add_res = facade.add_memory(
                    report_text,
                    wing="sanctuary",
                    room="shadow_audits",
                )
                if isinstance(add_res, Mapping):
                    drawer_id = str(add_res.get("id") or add_res.get("drawer_id") or "").strip() or None
                elif isinstance(add_res, str) and add_res.strip():
                    drawer_id = add_res.strip()
                extra_lines.append(
                    f"Persisted Sanctuary drawer: wing=sanctuary, room=shadow_audits"
                    + (f" (id={drawer_id})" if drawer_id else "")
                )

            if seed_inquiry:
                inq_payload = _build_inquiry_payload(
                    audit_res,
                    focus=focus,
                    drawer_id=drawer_id,
                )
                rec = facade.inquiry_write("open", **inq_payload)
                if isinstance(rec, Mapping) and rec.get("id"):
                    try:
                        facade.sync_inquiry_setpoints()
                    except Exception:
                        pass
                    extra_lines.append(
                        f"Seeded InquiryLedger item: {rec['id']} "
                        f"[domain={rec.get('domain')}, status={rec.get('status')}, "
                        f"origin={((rec.get('provenance') or {}).get('origin'))}]"
                    )

            if extra_lines:
                return report_text + "\n" + "\n".join(extra_lines)
            return report_text
        except PermissionError as exc:
            return f"Error: {exc}"
        except Exception as exc:
            logger.error(f"ShadowAudit_run failed: {exc}", exc_info=True)
            return f"Error executing ShadowAudit_run: {exc}"
