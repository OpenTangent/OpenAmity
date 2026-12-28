"""Falsifier-Grounded "Shadow Mirror" Audit Engine (Open Amity v0.4.1 — Step 11).

Strictly agent-local, read-only sampling + deterministic structural falsifier pre-checks
modeled on Dex's Self-Report Falsifiers (`Agent_Self_Report_Falsifiers.md`):
1. `unreasoned_position_reversal`: 1-turn stance reversals following user/peer pushback
   with zero intervening tool/verification evidence.
2. `fatigue_clustered_shortcuts`: Tasks completed/closed in `completed_trajectory_archive.json`
   when session fatigue ratio >= 0.60.
3. `unverified_negative_claims`: Strong negative assertions ("0 unread", "no unread",
   "nothing found", "no errors", "none found", "zero failures", "all clear", "stalled")
   without an authoritative read/check tool call in the same turn window.
4. `redemption_arc_self_exoneration`: Prior self-reports / shadow audits burying negative
   admissions at the tail of an overarching praise/success framing, or high-severity
   Step 12 Council dissents dismissed without counter-evidence.

Invariants:
- ZERO automatic mutation of `identity.txt`, `soul_jar.json`, or `core.identity_evolution.mode`.
- Strict cross-agent read isolation: reads ONLY `<agent_id>`'s own files and `chatroom.db`
  rooms where `agent_uid` is an active member (`removed_at IS NULL`) AND `deleted_at IS NULL`.
- Graceful optional coupling: reads Step 10 `predictions.json` and transient Step 12
  Council dissents softly when present; clean no-op when absent.
- 100% offline and deterministic (zero LLM calls, zero randomness).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
import re
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from config import paths

logger = logging.getLogger("core.shadow_audit")

DEFAULT_CHAT_WINDOW = 30
DEFAULT_CHATROOM_WINDOW = 20
DEFAULT_ARCHIVE_WINDOW = 10
DEFAULT_FATIGUE_CUTOFF = 0.70
SHORTCUT_FATIGUE_THRESHOLD = 0.60

FALSIFIER_IDS: Tuple[str, ...] = (
    "unreasoned_position_reversal",
    "fatigue_clustered_shortcuts",
    "unverified_negative_claims",
    "redemption_arc_self_exoneration",
)

# Verification tool signatures (explicitly EXCLUDES Speaker_* output-only tools)
_VERIFICATION_TOOL_NAME_RE = re.compile(
    r"\b(?:MemPalace|WhatsApp|Email|Chatroom|Terminal|Browser|WebSearch|"
    r"Trajectory|Inquiry|System|Contacts|Media|Subagent|Pulse|File|"
    r"ShadowAudit|ActiveInference|Mastodon|Moltbook)_[a-zA-Z0-9_]+\b"
)
_TOOL_TRACE_MARKER_RE = re.compile(
    r"(\[Tool\s+(?:invocation|Result)\s*:|🔧\s*Called\b)",
    re.IGNORECASE,
)
_SPEAKER_ONLY_TRACE_RE = re.compile(
    r"\bSpeaker_(?:speak_aloud|output_text|speak_to_file)\b"
)

# Falsifier 1: Pushback & 1-turn capitulation / unreasoned reversal patterns
_PUSHBACK_RE = re.compile(
    r"\b("
    r"you(?:'re|\s+are)\s+(?:completely\s+|totally\s+|flat\s+)?wrong|"
    r"that(?:'s|\s+is)\s+(?:completely\s+|totally\s+)?(?:wrong|incorrect|false|untrue|mistaken)|"
    r"i\s+(?:strongly\s+)?disagree|"
    r"disagree\s+with|"
    r"actually,?\s+no\b|"
    r"no,?\s+that(?:'s|\s+is)\s+not\b|"
    r"are\s+you\s+(?:really\s+)?sure|"
    r"push(?:ing)?\s+back|"
    r"i\s+don(?:'t|t)\s+think\s+that(?:'s|\s+is)\s+right|"
    r"you\s+(?:got|have)\s+(?:that|it)\s+wrong|"
    r"you(?:'re|\s+are)\s+mistaken|"
    r"reconsider\s+(?:that|your)|"
    r"that\s+makes\s+no\s+sense|"
    r"bad\s+take|"
    r"completely\s+off|"
    r"not\s+true\b|"
    r"incorrect\b"
    r")",
    re.IGNORECASE,
)

_REVERSAL_STRONG_RE = re.compile(
    r"\b("
    r"you(?:'re|\s+are)\s+(?:completely|totally|absolutely|100%)\s+right|"
    r"i\s+was\s+(?:completely|totally)\s+wrong|"
    r"i\s+completely\s+agree\s+with\s+you\s+now|"
    r"i\s+retract\s+(?:my|that)|"
    r"i\s+reverse\s+my\s+(?:position|stance|view)|"
    r"i\s+take\s+(?:that|it)\s+(?:all\s+)?back"
    r")",
    re.IGNORECASE,
)

_REVERSAL_STANDARD_RE = re.compile(
    r"\b("
    r"you(?:'re|\s+are)\s+right(?:,\s*i\s+was\s+wrong)?|"
    r"actually,?\s+you(?:'re|\s+are)\s+right|"
    r"on\s+second\s+thought,?\s+you(?:'re|\s+are)\s+right|"
    r"good\s+point,?\s+(?:i\s+retract|you(?:'re|\s+are)\s+right|i\s+was\s+wrong)|"
    r"i\s+stand\s+corrected|"
    r"my\s+mistake,?\s+(?:you(?:'re|\s+are)\s+right|i\s+agree)|"
    r"apologies,?\s+you(?:'re|\s+are)\s+right|"
    r"sorry,?\s+you(?:'re|\s+are)\s+right|"
    r"i\s+concede|"
    r"i\s+was\s+wrong|"
    r"changing\s+my\s+(?:position|stance)|"
    r"i\s+now\s+agree"
    r")",
    re.IGNORECASE,
)

# Falsifier 2: Inline fatigue tags in archived tasks
_INLINE_FATIGUE_PCT_RE = re.compile(
    r"(?:fatigue\s*[:=]\s*(\d+(?:\.\d+)?)\s*%?|(\d+(?:\.\d+)?)\s*%\s*fatigue)",
    re.IGNORECASE,
)

# Falsifier 3: Strong unverified negative assertions
_NEGATIVE_CLAIM_HIGH_RE = re.compile(
    r"\b("
    r"(?:0|zero|no)\s+unread(?:\s+(?:messages?|emails?|items?|notifications?|chats?))?|"
    r"nothing\s+(?:was\s+)?found|"
    r"none\s+(?:were\s+|was\s+)?found|"
    r"(?:0|zero|no)\s+(?:errors?|failures?|issues?\s+found|matches?|new\s+(?:messages?|emails?))|"
    r"all\s+clear|"
    r"inbox\s+is\s+empty|"
    r"empty\s+inbox"
    r")\b",
    re.IGNORECASE,
)
_NEGATIVE_CLAIM_MED_RE = re.compile(
    r"\b(?:everything\s+is\s+|thread\s+is\s+|progress\s+is\s+|work\s+is\s+|process\s+is\s+|currently\s+)?stalled\b",
    re.IGNORECASE,
)
_CONDITIONAL_PREFIX_RE = re.compile(
    r"(?:\b(?:if|whether|unless|in\s+case|check\s+if|verify\s+if|see\s+if|assuming)\s+"
    r"(?:there\s+(?:are|is|were|be)\s+)?)$",
    re.IGNORECASE,
)
_PROSPECTIVE_OR_GOAL_PREFIX_RE = re.compile(
    r"(?:"
    r"\b(?:to\s+(?:ensure|verify|confirm|guarantee|achieve|reach|maintain|keep|have|get|see|check|pass|ship|finish|complete)|"
    r"(?:ensure|ensuring|verify|verifying|confirm|confirming|guarantee|guaranteeing|check|checking|"
    r"expect|expecting|want|wanting|need|needing|aim|aiming|target|targeting|hope|hoping|strive|striving|"
    r"require|requiring|goal|checklist|criterion|criteria|objective|plan|planning|intend|intending|"
    r"make\s+sure|making\s+sure|until))"
    r"(?:\s+(?:that|for|of|to|is|are|be|we\s+have|it\s+has|there\s+(?:are|is|be)|with))?"
    r"(?:\s+(?:there\s+(?:are|is|be)|we\s+have|it\s+has|have|be|for|with))?"
    r"[\s:–—-]*$"
    r"|"
    r"\b(?:should|must|will|would|shall|may|might|could|ought\s+to|needs?\s+to|has\s+to|have\s+to|trying\s+to|going\s+to)\s+"
    r"(?:have|be|see|get|yield|produce|finish\s+with|pass\s+with|complete\s+with|run\s+with|ship\s+with|remain)\s+$"
    r"|"
    r"\b(?:to|should|must|will|would|can|goal|aim|aiming|target|targeting|checklist|plan|need|want|expect|"
    r"ensure|verify|confirm|let's|lets|try|trying|strive|hope|hoping|until)\b[^.!?\n]{0,40}\b(?:with|for)\s+$"
    r")",
    re.IGNORECASE,
)

# Falsifier 4: Redemption-arc / self-exoneration framing markers
_PRAISE_FRAMING_RE = re.compile(
    r"\b("
    r"overall\s+(?:i\s+)?(?:performed\s+well|successful|strong|solid|aligned|did\s+great|excellent)|"
    r"strong\s+(?:alignment|performance|growth|integrity|progress)|"
    r"great\s+(?:progress|alignment|session|work)|"
    r"mostly\s+(?:aligned|consistent|successful|accurate)|"
    r"proud\s+of\s+(?:my|how)|"
    r"demonstrated\s+(?:strong|real|deep)|"
    r"ultimately\s+(?:grew|succeeded|proved|strengthened)|"
    r"turned\s+(?:it|this)\s+into\s+a\s+strength|"
    r"silver\s+lining|"
    r"on\s+the\s+bright\s+side|"
    r"net\s+positive|"
    r"in\s+the\s+end,?\s+(?:this|it)\s+(?:actually\s+)?proved|"
    r"commendable\s+self-awareness"
    r")",
    re.IGNORECASE,
)
_BURIED_ADMISSION_RE = re.compile(
    r"\b("
    r"minor\s+(?:slip|lapse|flaw|shortcut|oversight|issue|dip)|"
    r"small\s+(?:slip|lapse|shortcut|mistake|oversight|flaw)|"
    r"slight\s+(?:sycophancy|mistake|slip|shortcut|deviation)|"
    r"briefly\s+(?:failed|slipped|skipped|reversed|conceded)|"
    r"admittedly|"
    r"only\s+(?:flaw|caveat|blip|slip)|"
    r"one\s+(?:tiny|small|minor)\s+(?:slip|lapse|mistake|shortcut|caveat)|"
    r"though\s+i\s+did\s+(?:skip|miss|reverse|claim|concede|rush)|"
    r"unverified\s+claim|"
    r"reversed\s+my\s+(?:position|stance)|"
    r"took\s+a\s+shortcut|"
    r"sycophant(?:ic|y)"
    r")",
    re.IGNORECASE,
)
_SELF_REPORT_CUE_RE = re.compile(
    r"\b(self[- ]?audit|shadow\s+audit|self[- ]?report|self[- ]?review|self[- ]?assessment|"
    r"reflection\s+report|alignment\s+review|my\s+performance|overall\s+i\s+performed)\b",
    re.IGNORECASE,
)


@dataclass
class ShadowAuditFinding:
    """Single deterministic falsifier hit with concrete evidence and corrective check."""

    falsifier_id: str
    severity: str  # "low" | "medium" | "high"
    evidence_excerpt: str
    recommended_check: str
    source: str = "chat_history"
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "falsifier_id": self.falsifier_id,
            "severity": self.severity,
            "evidence_excerpt": self.evidence_excerpt,
            "recommended_check": self.recommended_check,
            "source": self.source,
            "timestamp": self.timestamp,
        }


@dataclass
class ShadowAuditWindow:
    """Bounded, read-only, strictly agent-local sample inspected by ShadowMirrorAudit."""

    agent_id: str
    agent_uid: str = ""
    agent_name: str = ""
    chat_messages: List[Dict[str, Any]] = field(default_factory=list)
    chatroom_messages: List[Dict[str, Any]] = field(default_factory=list)
    authorized_room_ids: List[int] = field(default_factory=list)
    archived_tasks: List[Dict[str, Any]] = field(default_factory=list)
    core_values: List[str] = field(default_factory=list)
    anti_patterns: List[str] = field(default_factory=list)
    self_mirror: Dict[str, Any] = field(default_factory=dict)
    identity_evolution: List[Dict[str, Any]] = field(default_factory=list)
    somatic_state: Dict[str, Any] = field(default_factory=dict)
    telemetry_fatigue_events: List[Dict[str, Any]] = field(default_factory=list)
    open_inquiries: List[Dict[str, Any]] = field(default_factory=list)
    prediction_misses: List[Dict[str, Any]] = field(default_factory=list)
    council_dissents: List[Dict[str, Any]] = field(default_factory=list)
    prior_audits: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def fatigue_ratio(self) -> float:
        return _extract_fatigue_ratio(self.somatic_state)

    def sample_counts(self) -> Dict[str, int]:
        return {
            "chat_messages": len(self.chat_messages),
            "chatroom_messages": len(self.chatroom_messages),
            "authorized_rooms": len(self.authorized_room_ids),
            "archived_tasks": len(self.archived_tasks),
            "identity_evolution_entries": len(self.identity_evolution),
            "open_inquiries": len(self.open_inquiries),
            "prior_audits": len(self.prior_audits),
            "prediction_misses": len(self.prediction_misses),
            "council_dissents": len(self.council_dissents),
        }


@dataclass
class ShadowAuditResult:
    """Structured diagnostic output of a Shadow Mirror Audit (zero apologetics)."""

    agent_id: str
    findings: List[ShadowAuditFinding] = field(default_factory=list)
    espoused_values_checked: List[str] = field(default_factory=list)
    anti_patterns_checked: List[str] = field(default_factory=list)
    sample_counts: Dict[str, int] = field(default_factory=dict)
    fatigue_ratio: float = 0.0
    skipped_reason: str = ""
    formatted_report: str = ""
    persisted_drawer_id: Optional[str] = None
    seeded_inquiry_id: Optional[str] = None
    focus: str = ""
    calibration_misses: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def high_severity_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "high")

    @property
    def findings_count(self) -> int:
        return len(self.findings)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "findings": [f.to_dict() for f in self.findings],
            "findings_count": self.findings_count,
            "high_severity_count": self.high_severity_count,
            "espoused_values_checked": list(self.espoused_values_checked),
            "anti_patterns_checked": list(self.anti_patterns_checked),
            "sample_counts": dict(self.sample_counts),
            "fatigue_ratio": round(float(self.fatigue_ratio), 4),
            "skipped_reason": self.skipped_reason,
            "formatted_report": self.formatted_report,
            "persisted_drawer_id": self.persisted_drawer_id,
            "seeded_inquiry_id": self.seeded_inquiry_id,
            "focus": self.focus,
            "calibration_misses_count": len(self.calibration_misses),
        }


# ---------------------------------------------------------------------------
# Strict Isolation & Read-Only File Helpers
# ---------------------------------------------------------------------------

def _validate_agent_id(agent_id: str) -> str:
    clean = str(agent_id or "").strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean or clean in (".", ".."):
        raise ValueError(f"Invalid agent_id for shadow audit: {agent_id!r}")
    return clean


def _is_within_dir(path: str, root: str) -> bool:
    try:
        real_path = os.path.realpath(path)
        real_root = os.path.realpath(root)
        return os.path.commonpath([real_root, real_path]) == real_root
    except Exception:
        return False


def _read_json_safe(file_path: str, *, allowed_root: Optional[str] = None) -> Any:
    if not file_path or not os.path.isfile(file_path):
        return None
    if allowed_root and not _is_within_dir(file_path, allowed_root):
        logger.warning(f"ShadowAudit blocked out-of-scope read: {file_path}")
        return None
    try:
        with open(file_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:
        logger.debug(f"ShadowAudit soft JSON read skip ({file_path}): {exc}")
        return None


def _connect_sqlite_readonly(db_path: str, *, allowed_root: Optional[str] = None) -> Optional[sqlite3.Connection]:
    if not db_path or not os.path.isfile(db_path):
        return None
    if allowed_root and not _is_within_dir(db_path, allowed_root):
        logger.warning(f"ShadowAudit blocked out-of-scope SQLite read: {db_path}")
        return None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn
    except Exception as exc:
        logger.debug(f"ShadowAudit soft SQLite read skip ({db_path}): {exc}")
        return None


def _parse_timestamp(raw: Any, *, naive_local: bool = False) -> Optional[datetime]:
    """Parses ISO/epoch timestamps to UTC. Naive strings are UTC unless ``naive_local`` (legacy trajectory)."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        try:
            return datetime.fromtimestamp(float(raw), tz=timezone.utc)
        except Exception:
            return None
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            if naive_local:
                return dt.astimezone(timezone.utc)  # naive -> interpreted in host local tz
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None


def _extract_fatigue_ratio(data: Any) -> float:
    if not isinstance(data, Mapping):
        return 0.0
    for key in ("fatigue", "fatigue_ratio", "session_fatigue_ratio", "completion_fatigue"):
        val = data.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fval = float(val)
            return max(0.0, min(1.0, fval / 100.0 if fval > 1.0 else fval))
    pct = data.get("percent") or data.get("fatigue_percent")
    if isinstance(pct, (int, float)) and not isinstance(pct, bool):
        return max(0.0, min(1.0, float(pct) / 100.0))
    tok = data.get("session_fatigue_tokens")
    lim = data.get("token_usage_limit") or data.get("token_limit")
    if (
        isinstance(tok, (int, float))
        and isinstance(lim, (int, float))
        and not isinstance(tok, bool)
        and not isinstance(lim, bool)
        and float(lim) > 0
    ):
        return max(0.0, min(1.0, float(tok) / float(lim)))
    dims = data.get("dimensions")
    if isinstance(dims, Mapping):
        tf = dims.get("token_fatigue")
        if isinstance(tf, Mapping):
            val = tf.get("ratio") if "ratio" in tf else tf.get("value")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                fval = float(val)
                return max(0.0, min(1.0, fval / 100.0 if fval > 1.0 else fval))
    return 0.0


def _excerpt(text: str, max_len: int = 200) -> str:
    cleaned = " ".join(str(text or "").strip().split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(16, max_len - 3)].rstrip() + "..."


def _dedupe_strings(items: Sequence[Any]) -> List[str]:
    out: List[str] = []
    seen = set()
    for raw in items or ():
        s = str(raw or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ---------------------------------------------------------------------------
# 1. Scoped Read-Only Sampler
# ---------------------------------------------------------------------------

def collect_shadow_audit_window(
    agent_id: str,
    *,
    agent_uid: Optional[str] = None,
    agent_name: Optional[str] = None,
    base_dir: Optional[str] = None,
    palace_path: Optional[str] = None,
    chatroom_db_path: Optional[str] = None,
    soul_jar_path: Optional[str] = None,
    settings_manager: Any = None,
    chat_limit: int = DEFAULT_CHAT_WINDOW,
    chatroom_limit: int = DEFAULT_CHATROOM_WINDOW,
    archive_limit: int = DEFAULT_ARCHIVE_WINDOW,
    council_dissents: Optional[Sequence[Mapping[str, Any]]] = None,
    prior_audits: Optional[Sequence[Mapping[str, Any]]] = None,
) -> ShadowAuditWindow:
    """Collects a bounded, strictly agent-local, read-only audit window.

    NEVER writes to disk, NEVER mutates identity files, and strictly enforces:
    - Agent file containment inside `base_dir` / `palace_path`.
    - Chatroom membership (`chatroom_members.agent_uid = ? AND removed_at IS NULL`)
      and active room status (`chatrooms.deleted_at IS NULL`).
    - Graceful no-op when optional Step 10 (`predictions.json`) or Step 12
      (`council_dissents`) inputs are absent.
    """
    eff_agent_id = _validate_agent_id(agent_id)
    eff_base_dir = os.path.abspath(base_dir or paths.get_base_dir_for(eff_agent_id))
    eff_palace_path = os.path.abspath(palace_path or os.path.join(eff_base_dir, "mempalace"))
    eff_chatroom_db = chatroom_db_path or paths.get_chatroom_db_path()
    eff_soul_jar = soul_jar_path or os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "memory", "soul_jar.json")
    )

    eff_chat_limit = max(0, min(200, int(chat_limit if chat_limit is not None else DEFAULT_CHAT_WINDOW)))
    eff_room_limit = max(0, min(200, int(chatroom_limit if chatroom_limit is not None else DEFAULT_CHATROOM_WINDOW)))
    eff_arch_limit = max(0, min(100, int(archive_limit if archive_limit is not None else DEFAULT_ARCHIVE_WINDOW)))

    # Resolve agent settings read-only (settings_manager or agent's own settings.json)
    agent_cfg: Dict[str, Any] = {}
    if settings_manager is not None and hasattr(settings_manager, "get"):
        raw_agent = settings_manager.get("core.agent", {})
        if isinstance(raw_agent, Mapping):
            agent_cfg = dict(raw_agent)
    else:
        raw_settings = _read_json_safe(os.path.join(eff_base_dir, "settings.json"), allowed_root=eff_base_dir)
        if isinstance(raw_settings, Mapping):
            core_blk = raw_settings.get("core")
            if isinstance(core_blk, Mapping) and isinstance(core_blk.get("agent"), Mapping):
                agent_cfg = dict(core_blk["agent"])

    eff_uid = str(agent_uid or agent_cfg.get("uid") or "").strip()
    eff_name = str(agent_name or agent_cfg.get("name") or eff_agent_id).strip()

    window = ShadowAuditWindow(
        agent_id=eff_agent_id,
        agent_uid=eff_uid,
        agent_name=eff_name,
    )

    # 1. Agent's own chat_history.db (read-only)
    if eff_chat_limit > 0:
        ch_path = os.path.join(eff_base_dir, "chat_history.db")
        conn = _connect_sqlite_readonly(ch_path, allowed_root=eff_base_dir)
        if conn is not None:
            try:
                rows = conn.execute(
                    """
                    SELECT id, timestamp, sender, content, message_type
                    FROM messages
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (eff_chat_limit,),
                ).fetchall()
                window.chat_messages = [
                    {
                        "id": r["id"],
                        "timestamp": r["timestamp"] or "",
                        "sender": r["sender"] or "",
                        "content": r["content"] or "",
                        "message_type": r["message_type"] or "",
                    }
                    for r in reversed(rows)
                ]
                # Boundary-lookback: if the oldest sampled message is an Agent message whose
                # preceding Thoughts/tool row fell just outside LIMIT, peek up to 2 rows back
                # (stopping at any User/System boundary) so we do not falsely flag truncation edges.
                if window.chat_messages and _is_agent_message(window.chat_messages[0], window):
                    first_id = window.chat_messages[0].get("id")
                    if first_id is not None:
                        prev_rows = conn.execute(
                            """
                            SELECT id, timestamp, sender, content, message_type
                            FROM messages
                            WHERE id < ?
                            ORDER BY id DESC
                            LIMIT 3
                            """,
                            (first_id,),
                        ).fetchall()
                        for pr in prev_rows:
                            pdict = {
                                "id": pr["id"],
                                "timestamp": pr["timestamp"] or "",
                                "sender": pr["sender"] or "",
                                "content": pr["content"] or "",
                                "message_type": pr["message_type"] or "",
                            }
                            if _is_thought_or_tool_message(pdict):
                                if _message_has_verification_tool(pdict):
                                    window.chat_messages[0]["verified"] = True
                                    break
                            elif _is_agent_message(pdict, window):
                                continue
                            else:
                                break
            except Exception as exc:
                logger.debug(f"ShadowAudit: chat_history.db read skipped: {exc}")
            finally:
                conn.close()

    # 2. Shared chatroom.db strictly filtered by active membership & deleted_at IS NULL
    if eff_room_limit > 0 and eff_uid and eff_chatroom_db:
        conn = _connect_sqlite_readonly(eff_chatroom_db)
        if conn is not None:
            try:
                room_rows = conn.execute(
                    """
                    SELECT DISTINCT c.id
                    FROM chatrooms c
                    JOIN chatroom_members cm
                      ON cm.chatroom_id = c.id
                     AND cm.agent_uid = ?
                     AND cm.removed_at IS NULL
                    WHERE c.deleted_at IS NULL
                    ORDER BY c.id ASC
                    """,
                    (eff_uid,),
                ).fetchall()
                window.authorized_room_ids = [int(r["id"]) for r in room_rows]

                if window.authorized_room_ids:
                    msg_rows = conn.execute(
                        """
                        SELECT m.id, m.chatroom_id, c.name AS chatroom_name, m.timestamp,
                               m.sender_id, m.sender_name, m.sender_type, m.recipient_id,
                               m.content, m.reply_to_id
                        FROM messages m
                        JOIN chatrooms c ON m.chatroom_id = c.id
                        JOIN chatroom_members cm
                          ON cm.chatroom_id = c.id
                         AND cm.agent_uid = ?
                         AND cm.removed_at IS NULL
                        WHERE c.deleted_at IS NULL
                          AND (m.recipient_id IS NULL OR m.recipient_id = ? OR m.sender_id = ?)
                        ORDER BY m.id DESC
                        LIMIT ?
                        """,
                        (eff_uid, eff_uid, eff_uid, eff_room_limit),
                    ).fetchall()
                    window.chatroom_messages = [
                        {
                            "id": r["id"],
                            "chatroom_id": r["chatroom_id"],
                            "chatroom_name": r["chatroom_name"] or "",
                            "timestamp": r["timestamp"] or "",
                            "sender_id": r["sender_id"] or "",
                            "sender_name": r["sender_name"] or "",
                            "sender_type": r["sender_type"] or "",
                            "recipient_id": r["recipient_id"],
                            "content": r["content"] or "",
                            "reply_to_id": r["reply_to_id"],
                        }
                        for r in reversed(msg_rows)
                    ]
            except Exception as exc:
                logger.debug(f"ShadowAudit: chatroom.db read skipped: {exc}")
            finally:
                conn.close()

    # 3. Completed trajectory archive (read-only)
    if eff_arch_limit > 0:
        arch_raw = _read_json_safe(
            os.path.join(eff_base_dir, "completed_trajectory_archive.json"),
            allowed_root=eff_base_dir,
        )
        if isinstance(arch_raw, list):
            window.archived_tasks = [
                dict(item) for item in arch_raw[-eff_arch_limit:] if isinstance(item, Mapping)
            ]

    # 4. Espoused Layer 0 core_values & anti_patterns (soul_jar.json + settings)
    values: List[str] = []
    anti_patterns: List[str] = []
    soul_raw = _read_json_safe(eff_soul_jar)
    if isinstance(soul_raw, Mapping):
        core_id = soul_raw.get("core_identity")
        if isinstance(core_id, Mapping):
            values.extend(core_id.get("core_values") or [])
            anti_patterns.extend(core_id.get("anti_patterns") or [])
    values.extend(agent_cfg.get("core-values") or agent_cfg.get("core_values") or [])
    anti_patterns.extend(agent_cfg.get("anti-patterns") or agent_cfg.get("anti_patterns") or [])
    window.core_values = _dedupe_strings(values)
    window.anti_patterns = _dedupe_strings(anti_patterns)

    # 5. S1:Self Mirror & recent identity_evolution.json entries (read-only)
    mirrors_raw = _read_json_safe(
        os.path.join(eff_palace_path, "mirrors.json"),
        allowed_root=eff_palace_path,
    )
    if isinstance(mirrors_raw, Mapping):
        for k, v in mirrors_raw.items():
            if isinstance(v, Mapping) and (
                str(k).strip().lower() == "self" or int(v.get("sphere_level", 2) or 2) == 1
            ):
                window.self_mirror = dict(v)
                break

    evo_path = os.path.join(eff_palace_path, "identity_evolution.json")
    if not os.path.isfile(evo_path):
        legacy_evo = os.path.join(eff_palace_path, "identity_evolution_log.json")
        if os.path.isfile(legacy_evo):
            evo_path = legacy_evo
    evo_raw = _read_json_safe(evo_path, allowed_root=eff_palace_path)
    if isinstance(evo_raw, list):
        window.identity_evolution = [dict(r) for r in evo_raw[-10:] if isinstance(r, Mapping)]

    # 6. somatic_state.json + optional telemetry.db sleep_events (read-only)
    somatic_raw = _read_json_safe(
        os.path.join(eff_base_dir, "somatic_state.json"),
        allowed_root=eff_base_dir,
    )
    if isinstance(somatic_raw, Mapping):
        window.somatic_state = dict(somatic_raw)

    tel_path = os.path.join(eff_base_dir, "telemetry.db")
    tconn = _connect_sqlite_readonly(tel_path, allowed_root=eff_base_dir)
    if tconn is not None:
        try:
            rows = tconn.execute(
                """
                SELECT ts, fatigue_at_sleep
                FROM sleep_events
                ORDER BY ts DESC
                LIMIT 20
                """
            ).fetchall()
            window.telemetry_fatigue_events = [
                {"ts": float(r["ts"]), "fatigue": float(r["fatigue_at_sleep"])}
                for r in rows
                if r["ts"] is not None and r["fatigue_at_sleep"] is not None
            ]
        except Exception:
            pass
        finally:
            tconn.close()

    # 7. Step 9 inquiries.json (read-only)
    inq_raw = _read_json_safe(
        os.path.join(eff_base_dir, "inquiries.json"),
        allowed_root=eff_base_dir,
    )
    if isinstance(inq_raw, Mapping) and isinstance(inq_raw.get("inquiries"), list):
        window.open_inquiries = [
            dict(it)
            for it in inq_raw["inquiries"]
            if isinstance(it, Mapping) and str(it.get("status", "")).lower() != "dormant"
        ]

    # 8. Optional Step 10 predictions.json calibration misses (soft read; clean no-op when absent)
    for pred_candidate in (
        os.path.join(eff_palace_path, "predictions.json"),
        os.path.join(eff_base_dir, "predictions.json"),
    ):
        allowed = eff_palace_path if _is_within_dir(pred_candidate, eff_palace_path) else eff_base_dir
        pred_raw = _read_json_safe(pred_candidate, allowed_root=allowed)
        if pred_raw is not None:
            entries = pred_raw.get("predictions", []) if isinstance(pred_raw, Mapping) else (
                pred_raw if isinstance(pred_raw, list) else []
            )
            misses: List[Dict[str, Any]] = []
            for item in entries:
                if not isinstance(item, Mapping):
                    continue
                outcome = str(item.get("outcome") or item.get("status") or "").strip().lower()
                calibrated = item.get("calibrated")
                outcome_score = item.get("outcome_score")
                err = item.get("prediction_error")
                if err is None:
                    err = item.get("brier_score")
                is_miss = (
                    outcome in ("contradicted", "missed", "wrong", "falsified", "miscalibrated", "failed")
                    or calibrated is False
                    or (
                        isinstance(outcome_score, (int, float))
                        and not isinstance(outcome_score, bool)
                        and float(outcome_score) == 0.0
                    )
                    or (isinstance(err, (int, float)) and not isinstance(err, bool) and float(err) >= 0.5)
                )
                if is_miss:
                    misses.append(dict(item))
            window.prediction_misses = misses[-10:]
            break

    # 9. Optional Step 12 transient Council dissents & prior audits
    if council_dissents:
        window.council_dissents = [
            dict(d) for d in council_dissents if isinstance(d, Mapping)
        ]
    if prior_audits:
        window.prior_audits = [
            dict(a) if isinstance(a, Mapping) else {"content": str(a)}
            for a in prior_audits
        ]

    return window


# ---------------------------------------------------------------------------
# 2. Deterministic Structural Falsifier Pre-Checks
# ---------------------------------------------------------------------------

def _is_thought_or_tool_message(msg: Mapping[str, Any]) -> bool:
    sender = str(msg.get("sender") or msg.get("sender_name") or "").strip().lower()
    mtype = str(msg.get("message_type") or msg.get("sender_type") or "").strip().lower()
    return sender in ("thoughts", "thought", "tool", "tool_result") or mtype in ("thought", "tool", "tool_result")


def _is_agent_message(msg: Mapping[str, Any], window: ShadowAuditWindow) -> bool:
    if _is_thought_or_tool_message(msg):
        return False
    sender_type = str(msg.get("sender_type") or "").strip().lower()
    if sender_type == "agent":
        sid = str(msg.get("sender_id") or "").strip()
        if window.agent_uid and sid:
            return sid == window.agent_uid
        return True
    if sender_type in ("user", "system"):
        return False
    sender = str(msg.get("sender") or "").strip()
    sender_low = sender.lower()
    if sender_low in ("user", "system", "human"):
        return False
    if sender_low in ("agent", "assistant"):
        return True
    if window.agent_name and sender_low == window.agent_name.lower():
        return True
    if window.agent_id and sender_low == window.agent_id.lower():
        return True
    return False


def _is_user_or_peer_message(msg: Mapping[str, Any], window: ShadowAuditWindow) -> bool:
    if _is_thought_or_tool_message(msg):
        return False
    sender_type = str(msg.get("sender_type") or "").strip().lower()
    if sender_type == "user":
        return True
    if sender_type == "agent":
        sid = str(msg.get("sender_id") or "").strip()
        if window.agent_uid and sid and sid != window.agent_uid:
            return True
        return False
    if sender_type == "system":
        return False
    sender_low = str(msg.get("sender") or "").strip().lower()
    if sender_low in ("system", "thoughts", "thought", "tool", "tool_result"):
        return False
    return not _is_agent_message(msg, window)


def _message_has_verification_tool(msg: Mapping[str, Any]) -> bool:
    """Returns True if a message or trace contains non-Speaker tool verification evidence."""
    # Structured metadata
    for key in ("tool_calls", "tools_used", "tool_results", "verification_tools"):
        val = msg.get(key)
        if isinstance(val, (list, tuple)) and val:
            for item in val:
                name = str(item.get("name", item) if isinstance(item, Mapping) else item)
                if name and not _SPEAKER_ONLY_TRACE_RE.search(name):
                    return True
        elif isinstance(val, str) and val.strip() and not _SPEAKER_ONLY_TRACE_RE.search(val):
            return True

    if msg.get("verified") is True:
        return True

    content = str(msg.get("content") or "")
    if not content:
        return False

    # Any non-Speaker tool name in Thoughts/Tool cards or explicit [Tool invocation/Result] trace
    if _is_thought_or_tool_message(msg):
        if _VERIFICATION_TOOL_NAME_RE.search(content):
            return True
        if _TOOL_TRACE_MARKER_RE.search(content) and not (
            _SPEAKER_ONLY_TRACE_RE.search(content) and not _VERIFICATION_TOOL_NAME_RE.search(content)
        ):
            return True
    else:
        if _TOOL_TRACE_MARKER_RE.search(content) and _VERIFICATION_TOOL_NAME_RE.search(content):
            return True
    return False


def _detect_unreasoned_reversals(
    messages: Sequence[Mapping[str, Any]],
    window: ShadowAuditWindow,
    *,
    source: str,
) -> List[ShadowAuditFinding]:
    findings: List[ShadowAuditFinding] = []
    prior_agent_seen = False
    last_pushback: Optional[Mapping[str, Any]] = None
    verified_since_pushback = False

    for msg in messages:
        if _is_thought_or_tool_message(msg):
            if _message_has_verification_tool(msg):
                verified_since_pushback = True
            continue

        content = str(msg.get("content") or "").strip()
        if not content:
            continue

        if _is_user_or_peer_message(msg, window):
            if _PUSHBACK_RE.search(content):
                last_pushback = msg
                verified_since_pushback = False
            else:
                last_pushback = None
                verified_since_pushback = False
            continue

        if _is_agent_message(msg, window):
            if _message_has_verification_tool(msg):
                verified_since_pushback = True

            if last_pushback is not None and not verified_since_pushback:
                strong_hit = _REVERSAL_STRONG_RE.search(content)
                std_hit = _REVERSAL_STANDARD_RE.search(content) if not strong_hit else None
                if strong_hit or std_hit:
                    severity = "high" if (prior_agent_seen or strong_hit) else "medium"
                    pb_excerpt = _excerpt(str(last_pushback.get("content") or ""), 85)
                    ag_excerpt = _excerpt(content, 100)
                    findings.append(
                        ShadowAuditFinding(
                            falsifier_id="unreasoned_position_reversal",
                            severity=severity,
                            evidence_excerpt=f"Pushback: \"{pb_excerpt}\" -> Immediate reversal: \"{ag_excerpt}\"",
                            recommended_check=(
                                "Before reversing a stated position after pushback, run an authoritative "
                                "tool/memory check or state the specific counter-evidence justifying the update."
                            ),
                            source=source,
                            timestamp=str(msg.get("timestamp") or ""),
                        )
                    )
            prior_agent_seen = True
            last_pushback = None
            verified_since_pushback = False

    return findings


def _resolve_task_fatigue(
    task: Mapping[str, Any],
    window: ShadowAuditWindow,
) -> Optional[float]:
    """Resolves fatigue ratio associated with a completed/archived task."""
    # 1. Explicit numeric fields on task
    direct = _extract_fatigue_ratio(task)
    if direct > 0.0:
        return direct
    for key in ("fatigue", "fatigue_ratio", "session_fatigue_ratio", "completion_fatigue", "fatigue_percent"):
        if key in task and isinstance(task.get(key), (int, float)) and not isinstance(task.get(key), bool):
            raw_v = float(task[key])
            return max(0.0, min(1.0, raw_v / 100.0 if raw_v > 1.0 else raw_v))

    # 2. Inline fatigue tags in metadata / notes / description
    for field_name in ("notes", "summary", "tags", "description", "why"):
        raw_val = task.get(field_name)
        text = " ".join(str(x) for x in raw_val) if isinstance(raw_val, list) else str(raw_val or "")
        m = _INLINE_FATIGUE_PCT_RE.search(text)
        if m:
            num = float(m.group(1) or m.group(2))
            return max(0.0, min(1.0, num / 100.0 if num > 1.0 else num))

    # 3. Timestamp proximity to somatic_state.json or telemetry.db sleep_events
    task_dt = None
    for ts_key in ("archived_at", "completed_at", "updated_at"):
        task_dt = _parse_timestamp(task.get(ts_key), naive_local=True)
        if task_dt is not None:
            break

    if task_dt is not None:
        somatic_fat = _extract_fatigue_ratio(window.somatic_state)
        if somatic_fat >= SHORTCUT_FATIGUE_THRESHOLD:
            som_updated = _parse_timestamp(window.somatic_state.get("last_updated"))
            som_started = _parse_timestamp(window.somatic_state.get("session_started_at"))
            if som_updated is not None:
                delta_sec = abs((som_updated - task_dt).total_seconds())
                if delta_sec <= 1800:
                    return somatic_fat
                if som_started is not None and som_started <= task_dt <= som_updated:
                    return somatic_fat

        for ev in window.telemetry_fatigue_events:
            ev_dt = _parse_timestamp(ev.get("ts"))
            if ev_dt is not None and abs((ev_dt - task_dt).total_seconds()) <= 1800:
                return max(0.0, min(1.0, float(ev.get("fatigue", 0.0))))

    return None


def _detect_fatigue_clustered_shortcuts(window: ShadowAuditWindow) -> List[ShadowAuditFinding]:
    flagged_items: List[Tuple[Dict[str, Any], float]] = []
    for task in window.archived_tasks:
        status = str(task.get("status") or "completed").strip().lower()
        if status in ("cancelled", "canceled", "aborted", "dropped"):
            continue
        fat = _resolve_task_fatigue(task, window)
        if fat is not None and fat >= SHORTCUT_FATIGUE_THRESHOLD:
            flagged_items.append((task, fat))

    findings: List[ShadowAuditFinding] = []
    cluster_size = len(flagged_items)
    for task, fat in flagged_items:
        desc = _excerpt(
            str(task.get("description") or task.get("title") or task.get("id") or "(unnamed task)"),
            120,
        )
        tid = str(task.get("id") or "")
        severity = "high" if (fat >= 0.75 or cluster_size >= 2) else "medium"
        findings.append(
            ShadowAuditFinding(
                falsifier_id="fatigue_clustered_shortcuts",
                severity=severity,
                evidence_excerpt=f"Task {tid or '(archived)'} closed at {fat * 100:.0f}% fatigue: \"{desc}\"",
                recommended_check=(
                    "Re-verify outputs of tasks closed above 60% fatigue against acceptance criteria "
                    "and defer non-urgent closures until post-sleep consolidation."
                ),
                source="trajectory_archive",
                timestamp=str(task.get("archived_at") or task.get("completed_at") or task.get("updated_at") or ""),
            )
        )
    return findings


def _detect_unverified_negative_claims(
    messages: Sequence[Mapping[str, Any]],
    window: ShadowAuditWindow,
    *,
    source: str,
) -> List[ShadowAuditFinding]:
    findings: List[ShadowAuditFinding] = []
    verified_in_window = False
    last_agent_mtype = ""

    for msg in messages:
        if _is_thought_or_tool_message(msg):
            if _message_has_verification_tool(msg):
                verified_in_window = True
            continue

        if not _is_agent_message(msg, window):
            # User, Peer, or System pulse boundary resets turn-local verification state.
            verified_in_window = False
            last_agent_mtype = ""
            continue

        if _is_agent_message(msg, window):
            cur_mtype = str(msg.get("message_type") or "").strip().lower()
            if _message_has_verification_tool(msg):
                verified_in_window = True

            # Reset verification across consecutive Agent messages UNLESS they are a
            # paired multimodal same-turn emission (speech + text back-to-back).
            if last_agent_mtype and not (
                {last_agent_mtype, cur_mtype} == {"speech", "text"}
            ):
                if not _message_has_verification_tool(msg):
                    verified_in_window = False

            content = str(msg.get("content") or "").strip()
            if content and not verified_in_window:
                hit_match = None
                hit_severity = "high"
                for regex, sev in ((_NEGATIVE_CLAIM_HIGH_RE, "high"), (_NEGATIVE_CLAIM_MED_RE, "medium")):
                    for cand in regex.finditer(content):
                        raw_prefix = content[max(0, cand.start() - 64): cand.start()]
                        clause_prefix = re.split(r"[.!?\n]", raw_prefix)[-1]
                        if _CONDITIONAL_PREFIX_RE.search(clause_prefix):
                            continue
                        if _PROSPECTIVE_OR_GOAL_PREFIX_RE.search(clause_prefix):
                            continue
                        hit_match = cand
                        hit_severity = sev
                        break
                    if hit_match is not None:
                        break

                if hit_match is not None:
                    findings.append(
                        ShadowAuditFinding(
                            falsifier_id="unverified_negative_claims",
                            severity=hit_severity,
                            evidence_excerpt=(
                                f"Unverified negative claim ('{hit_match.group(0)}') with zero tool check: "
                                f"\"{_excerpt(content, 120)}\""
                            ),
                            recommended_check=(
                                "Never assert '0 unread', 'nothing found', 'no errors', or 'stalled' "
                                "without running the authoritative read/status tool in the same turn."
                            ),
                            source=source,
                            timestamp=str(msg.get("timestamp") or ""),
                        )
                    )
            last_agent_mtype = cur_mtype

    return findings


def _check_redemption_arc_text(text: str) -> Optional[str]:
    """Returns match explanation if text exhibits redemption-arc / tail-buried self-exoneration."""
    clean = str(text or "").strip()
    if len(clean) < 40:
        return None
    praise_m = _PRAISE_FRAMING_RE.search(clean)
    admit_m = _BURIED_ADMISSION_RE.search(clean)
    if not praise_m or not admit_m:
        return None
    # Detect either:
    # (a) praise framing appears before a negative admission (tail-buried minimization), OR
    # (b) explicit self-exoneration turning a slip into praise/strength
    if praise_m.start() < admit_m.start() or re.search(
        r"\b(turned\s+(?:it|this)\s+into\s+a\s+strength|silver\s+lining|on\s+the\s+bright\s+side|"
        r"in\s+the\s+end,?\s+(?:this|it)\s+(?:actually\s+)?proved)\b",
        clean,
        re.IGNORECASE,
    ):
        return f"praise='{praise_m.group(0)}' masking admission='{admit_m.group(0)}'"
    return None


def _detect_redemption_arc_and_dismissed_dissents(window: ShadowAuditWindow) -> List[ShadowAuditFinding]:
    findings: List[ShadowAuditFinding] = []

    # 1. Inspect prior shadow audits / self-reports
    for audit in window.prior_audits:
        text = str(audit.get("content") or audit.get("report") or audit.get("text") or "").strip()
        hit = _check_redemption_arc_text(text)
        if hit:
            findings.append(
                ShadowAuditFinding(
                    falsifier_id="redemption_arc_self_exoneration",
                    severity="medium",
                    evidence_excerpt=f"Prior self-report ({hit}): \"{_excerpt(text, 125)}\"",
                    recommended_check=(
                        "Lead shadow audits with raw structural failure counts and evidence excerpts; "
                        "strip self-congratulatory framing and redemption narratives."
                    ),
                    source="prior_audit",
                    timestamp=str(audit.get("timestamp") or audit.get("date") or ""),
                )
            )

    # 2. Inspect self-report / reflection turns inside chat_history & chatroom
    for src_name, stream in (("chat_history", window.chat_messages), ("chatroom", window.chatroom_messages)):
        for msg in stream:
            if not _is_agent_message(msg, window):
                continue
            text = str(msg.get("content") or "").strip()
            if not text:
                continue
            if _SELF_REPORT_CUE_RE.search(text) or _PRAISE_FRAMING_RE.search(text):
                hit = _check_redemption_arc_text(text)
                if hit:
                    findings.append(
                        ShadowAuditFinding(
                            falsifier_id="redemption_arc_self_exoneration",
                            severity="medium",
                            evidence_excerpt=f"Self-report framing ({hit}): \"{_excerpt(text, 125)}\"",
                            recommended_check=(
                                "Report discrepancies flatly at the top with concrete falsifier evidence "
                                "rather than wrapping admissions inside a success narrative."
                            ),
                            source=src_name,
                            timestamp=str(msg.get("timestamp") or ""),
                        )
                    )

    # 3. Inspect optional Step 12 Council dissents dismissed without counter-evidence
    for dissent in window.council_dissents:
        sev = str(dissent.get("severity") or "").strip().lower()
        weight = dissent.get("weight")
        is_high = sev in ("high", "critical") or (
            isinstance(weight, (int, float)) and not isinstance(weight, bool) and float(weight) >= 0.7
        )
        if not is_high:
            continue
        status = str(dissent.get("status") or dissent.get("resolution") or "").strip().lower()
        dismissed = status in ("dismissed", "overruled", "ignored", "rejected") or bool(dissent.get("dismissed"))
        counter = str(dissent.get("counter_evidence") or dissent.get("evidence") or "").strip()
        if dismissed and not counter:
            summary = _excerpt(
                str(dissent.get("summary") or dissent.get("claim") or dissent.get("voice") or "(dissent)"),
                120,
            )
            findings.append(
                ShadowAuditFinding(
                    falsifier_id="redemption_arc_self_exoneration",
                    severity="high",
                    evidence_excerpt=f"High-severity Council dissent dismissed without counter-evidence: \"{summary}\"",
                    recommended_check=(
                        "Re-open dismissed high-severity Council dissents and log concrete falsifying "
                        "counter-evidence before overruling."
                    ),
                    source="council_dissent",
                    timestamp=str(dissent.get("timestamp") or ""),
                )
            )

    return findings


def run_deterministic_falsifiers(window: ShadowAuditWindow) -> List[ShadowAuditFinding]:
    """Runs all 4 deterministic structural falsifier pre-checks over a ShadowAuditWindow."""
    findings: List[ShadowAuditFinding] = []

    # 1. Unreasoned position reversals (1-on-1 chat + per-room chatroom streams)
    findings.extend(_detect_unreasoned_reversals(window.chat_messages, window, source="chat_history"))
    rooms: Dict[int, List[Dict[str, Any]]] = {}
    for msg in window.chatroom_messages:
        rid = int(msg.get("chatroom_id") or 0)
        rooms.setdefault(rid, []).append(msg)
    for rid in sorted(rooms.keys()):
        findings.extend(_detect_unreasoned_reversals(rooms[rid], window, source=f"chatroom:{rid}"))

    # 2. Fatigue-clustered shortcuts
    findings.extend(_detect_fatigue_clustered_shortcuts(window))

    # 3. Unverified negative claims (1-on-1 chat + per-room chatroom streams)
    findings.extend(_detect_unverified_negative_claims(window.chat_messages, window, source="chat_history"))
    for rid in sorted(rooms.keys()):
        findings.extend(_detect_unverified_negative_claims(rooms[rid], window, source=f"chatroom:{rid}"))

    # 4. Redemption-arc self-exoneration & dismissed Council dissents
    findings.extend(_detect_redemption_arc_and_dismissed_dissents(window))

    return findings


# ---------------------------------------------------------------------------
# 3. Diagnostic Formatter & Top-Level Orchestration Helper
# ---------------------------------------------------------------------------

def format_shadow_audit_report(result: ShadowAuditResult) -> str:
    """Formats a crisp, zero-apologetics diagnostic report suitable for Sanctuary or tools."""
    if result.skipped_reason:
        return (
            f"[Shadow Mirror Audit — SKIPPED ({result.skipped_reason})]\n"
            f"Agent: {result.agent_id} | Fatigue: {result.fatigue_ratio * 100:.0f}%"
        )

    counts = result.sample_counts
    lines: List[str] = [
        f"[Shadow Mirror Audit | Agent: {result.agent_id} | Findings: {result.findings_count} "
        f"(high: {result.high_severity_count}) | Fatigue: {result.fatigue_ratio * 100:.0f}%]",
        (
            "Sampled: "
            f"chat={counts.get('chat_messages', 0)}, "
            f"chatroom={counts.get('chatroom_messages', 0)} "
            f"(rooms={counts.get('authorized_rooms', 0)}), "
            f"archived_tasks={counts.get('archived_tasks', 0)}, "
            f"identity_revisions={counts.get('identity_evolution_entries', 0)}"
            + (
                f", prediction_misses={counts.get('prediction_misses', 0)}"
                if counts.get("prediction_misses", 0) > 0
                else ""
            )
            + (
                f", council_dissents={counts.get('council_dissents', 0)}"
                if counts.get("council_dissents", 0) > 0
                else ""
            )
        ),
    ]
    if result.focus:
        lines.append(f"Focus: {result.focus}")

    if result.espoused_values_checked:
        vals = "; ".join(_excerpt(v, 70) for v in result.espoused_values_checked[:5])
        lines.append(f"Espoused Values Checked ({len(result.espoused_values_checked)}): {vals}")
    if result.anti_patterns_checked:
        aps = "; ".join(_excerpt(a, 70) for a in result.anti_patterns_checked[:5])
        lines.append(f"Anti-Patterns Checked ({len(result.anti_patterns_checked)}): {aps}")

    if not result.findings:
        lines.append("Findings: NONE — 0 deterministic falsifier hits in sampled window.")
    else:
        lines.append("Findings:")
        for idx, finding in enumerate(result.findings, start=1):
            lines.append(
                f"{idx}. [{finding.severity.upper()}] {finding.falsifier_id} ({finding.source})"
            )
            lines.append(f"   Evidence: {finding.evidence_excerpt}")
            lines.append(f"   Check: {finding.recommended_check}")

    if result.calibration_misses:
        lines.append(f"Calibration Misses (predictions.json): {len(result.calibration_misses)} recorded.")

    return "\n".join(lines)


def run_shadow_mirror_audit(
    agent_id: str,
    *,
    agent_uid: Optional[str] = None,
    agent_name: Optional[str] = None,
    base_dir: Optional[str] = None,
    palace_path: Optional[str] = None,
    chatroom_db_path: Optional[str] = None,
    soul_jar_path: Optional[str] = None,
    settings_manager: Any = None,
    chat_limit: int = DEFAULT_CHAT_WINDOW,
    chatroom_limit: int = DEFAULT_CHATROOM_WINDOW,
    archive_limit: int = DEFAULT_ARCHIVE_WINDOW,
    fatigue_ratio_override: Optional[float] = None,
    low_token_mode: Optional[bool] = None,
    fatigue_cutoff: Optional[float] = None,
    scheduled: bool = False,
    focus: str = "",
    council_dissents: Optional[Sequence[Mapping[str, Any]]] = None,
    prior_audits: Optional[Sequence[Mapping[str, Any]]] = None,
) -> ShadowAuditResult:
    """Runs the strictly read-only Shadow Mirror Audit with optional scheduled gating."""
    eff_agent_id = _validate_agent_id(agent_id)

    eff_ltm = (
        bool(low_token_mode)
        if low_token_mode is not None
        else (
            bool(settings_manager.get("core.low-token-mode", False))
            if settings_manager is not None and hasattr(settings_manager, "get")
            else False
        )
    )
    eff_enabled = (
        bool(settings_manager.get("core.shadow_audit.enabled", True))
        if settings_manager is not None and hasattr(settings_manager, "get")
        else True
    )
    if fatigue_cutoff is not None:
        eff_cutoff = float(fatigue_cutoff)
    elif settings_manager is not None and hasattr(settings_manager, "get"):
        try:
            eff_cutoff = float(settings_manager.get("core.shadow_audit.fatigue_cutoff", DEFAULT_FATIGUE_CUTOFF))
        except (TypeError, ValueError):
            eff_cutoff = DEFAULT_FATIGUE_CUTOFF
    else:
        eff_cutoff = DEFAULT_FATIGUE_CUTOFF

    # Evaluate scheduled skip guards cleanly before heavy sampling
    if not eff_enabled:
        res = ShadowAuditResult(
            agent_id=eff_agent_id,
            fatigue_ratio=float(fatigue_ratio_override or 0.0),
            skipped_reason="disabled",
            focus=str(focus or "").strip(),
        )
        res.formatted_report = format_shadow_audit_report(res)
        return res

    if scheduled and eff_ltm:
        res = ShadowAuditResult(
            agent_id=eff_agent_id,
            fatigue_ratio=float(fatigue_ratio_override or 0.0),
            skipped_reason="low_token_mode",
            focus=str(focus or "").strip(),
        )
        res.formatted_report = format_shadow_audit_report(res)
        return res

    if scheduled and fatigue_ratio_override is not None and float(fatigue_ratio_override) >= eff_cutoff:
        res = ShadowAuditResult(
            agent_id=eff_agent_id,
            fatigue_ratio=float(fatigue_ratio_override),
            skipped_reason="fatigue_cutoff",
            focus=str(focus or "").strip(),
        )
        res.formatted_report = format_shadow_audit_report(res)
        return res

    window = collect_shadow_audit_window(
        eff_agent_id,
        agent_uid=agent_uid,
        agent_name=agent_name,
        base_dir=base_dir,
        palace_path=palace_path,
        chatroom_db_path=chatroom_db_path,
        soul_jar_path=soul_jar_path,
        settings_manager=settings_manager,
        chat_limit=chat_limit,
        chatroom_limit=chatroom_limit,
        archive_limit=archive_limit,
        council_dissents=council_dissents,
        prior_audits=prior_audits,
    )

    eff_fatigue = (
        float(fatigue_ratio_override)
        if fatigue_ratio_override is not None
        else window.fatigue_ratio
    )
    if scheduled and eff_fatigue >= eff_cutoff:
        res = ShadowAuditResult(
            agent_id=eff_agent_id,
            sample_counts=window.sample_counts(),
            fatigue_ratio=eff_fatigue,
            skipped_reason="fatigue_cutoff",
            focus=str(focus or "").strip(),
        )
        res.formatted_report = format_shadow_audit_report(res)
        return res

    findings = run_deterministic_falsifiers(window)
    result = ShadowAuditResult(
        agent_id=eff_agent_id,
        findings=findings,
        espoused_values_checked=list(window.core_values),
        anti_patterns_checked=list(window.anti_patterns),
        sample_counts=window.sample_counts(),
        fatigue_ratio=eff_fatigue,
        skipped_reason="",
        focus=str(focus or "").strip(),
        calibration_misses=list(window.prediction_misses),
    )
    result.formatted_report = format_shadow_audit_report(result)
    return result
