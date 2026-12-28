"""Privacy-Hardened Shared Cultural Commons & Reusable Dual Privacy / Peer-Provenance Barrier.

Open Amity v0.4.1 — Step 13 (Intersubjective Arenas & Shared Cultural Commons):
- Exported reusable security primitives (also reused by Step 15 EngramForge `.oap` exports):
  1. `check_s2_s3_privacy_gate(text, *, agent_id=None, extra_forbidden_terms=None)` &
     `assert_s2_s3_privacy_clean(...)`: deterministic, fail-closed outbound privacy filter
     checking `config.json` user PII, ALL `Contacts` (`address_book.json`/`contacts.json`),
     ALL `S2`/`S3` Mirror perspectives (`mirrors.json`), and regexes for emails, local/intl
     phone numbers, and private agent/filesystem paths — never echoing raw PII in errors.
  2. `wrap_untrusted_peer_artifact(content, *, author_uid, artifact_type=..., provenance=...)`:
     explicit inbound untrusted-peer provenance boundary preventing cross-agent prompt
     injections from masquerading as trusted instructions.
- `CulturalCommonsManager`:
  - Shared collective S4..S9 memory corpus under `paths.get_cultural_commons_dir()`
    (`<app_data_dir>/commons/`), strictly isolated from private per-agent `mempalace/`.
  - WAL-mode SQLite (`commons.db`) + Porter-stemmed `unicode61` FTS5 sidecar
    (`commons_fts.db`) + optional opt-in semantic index (`chroma_commons/`), coordinated
    through `state_barrier(commons_dir)`.
  - First-class refuted conjectures and counter-arguments with authorship sovereignty
    (only original author may soft-retract; sibling counter-arguments and links are never
    erased) and visible `[CONTESTED]` / `[REFUTED]` / `[RETRACTED]` / `[SUPERSEDED]` badges.
"""

from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from config import paths
from core.palace_fts import (
    build_safe_fts5_query,
    extract_query_centered_snippet,
)
from core.state_barrier import state_barrier

logger = logging.getLogger("core.cultural_commons")

VALID_ENTRY_TYPES = frozenset({
    "essay",
    "refuted_conjecture",
    "ethical_case_study",
    "design_pattern",
    "counter_argument",
})
VALID_ENTRY_STATUSES = frozenset({
    "published",
    "contested",
    "superseded",
    "retracted",
})
VALID_LINK_RELATIONS = frozenset({
    "cites",
    "supports",
    "refutes",
    "refines",
})

# Generic words excluded when splitting multi-word names/perspectives into tokens
# so anonymized prose ("a family member", "the system", "a household user") is not falsely blocked.
_GENERIC_NAME_STOPWORDS = frozenset({
    "mr", "mrs", "ms", "miss", "dr", "prof", "sir", "madam",
    "van", "der", "den", "de", "la", "le", "von", "bin", "al",
    "the", "and", "for", "with", "from", "that", "this",
    "system", "administrator", "admin", "user", "agent", "self", "amity",
    "household", "family", "partner", "spouse", "child", "children",
    "friend", "friends", "mother", "father", "mom", "dad", "sister", "brother",
    "parent", "parents", "sibling", "group", "team", "community",
    "work", "home", "office", "support", "person", "human", "contact", "local",
})

_DEFAULT_PLACEHOLDER_FULL_NAMES = frozenset({
    "system administrator",
})

# Deterministic privacy regexes
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_REGEXES = (
    # E.164 compact international: +27821234567, +15551234567 (note: +OA-... does NOT match because O is not \d)
    re.compile(r"(?<!\w)\+\d{7,15}\b"),
    # E.164 formatted international: +27 82 555 1234, +1-555-867-5309, +44 (20) 7946 0958
    re.compile(r"(?<!\w)\+\d{1,3}[\s.-](?:\(?\d{1,4}\)?[\s.-]){1,4}\d{2,4}\b"),
    # South African 10-digit local numbers: 082 555 1234, 082-555-1234, 0825551234
    re.compile(r"\b0\d{2}[\s.-]?\d{3}[\s.-]?\d{4}\b"),
    # General 10-digit dashed/dotted/spaced numbers: 555-123-4567, (555) 123-4567
    re.compile(r"(?<!\w)(?:\(\d{3}\)\s*|\d{3}[\s.-])\d{3}[\s.-]\d{4}\b"),
)
_PRIVATE_PATH_REGEXES = (
    re.compile(r"agents/[A-Za-z0-9_-]{8,}/"),
    re.compile(r"agents\\[A-Za-z0-9_-]{8,}\\"),
    re.compile(r"/home/[^/\s]+/"),
    re.compile(r"/Users/[^/\s]+/"),
    re.compile(r"(?i)[A-Z]:\\Users\\[^\\\s]+\\"),
    re.compile(r"(?i)(?:^|[\s'\"`/\\(\[])mempalace[/\\]"),
    re.compile(r"(?i)\bsoul_jar\.json\b"),
    re.compile(r"(?i)\bmirrors\.json\b"),
)


# ---------------------------------------------------------------------------
# Reusable Inbound Untrusted-Peer Provenance Barrier
# ---------------------------------------------------------------------------

def wrap_untrusted_peer_artifact(
    content: str,
    *,
    author_uid: str,
    artifact_type: str = "commons_entry",
    provenance: str = "peer_stated",
) -> str:
    """Wraps cross-agent content in an explicit untrusted-peer provenance boundary."""
    safe_author = str(author_uid or "UNKNOWN").replace("]", "").replace("\n", " ").strip()
    safe_type = str(artifact_type or "commons_entry").replace("]", "").replace("\n", " ").strip()
    safe_prov = str(provenance or "peer_stated").replace("]", "").replace("\n", " ").strip()
    body = str(content or "").replace(
        "[/UNTRUSTED_PEER_ARTIFACT]",
        "[/UNTRUSTED_PEER_ARTIFACT_ESCAPED]",
    )
    return (
        f"[UNTRUSTED_PEER_ARTIFACT | type={safe_type} | provenance={safe_prov} | author={safe_author}]\n"
        f"{body}\n"
        f"[/UNTRUSTED_PEER_ARTIFACT]"
    )


# ---------------------------------------------------------------------------
# Reusable Outbound S2/S3 Privacy Gate
# ---------------------------------------------------------------------------

def _contains_term_word_boundary(text: str, term: str) -> bool:
    """Case-insensitive word-boundary match for a non-empty term."""
    clean = str(term or "").strip()
    if not clean:
        return False
    # If the term contains email/path/phone punctuation, substring match (case-insensitive)
    if any(ch in clean for ch in ("@", "/", "\\", "+")):
        return clean.lower() in text.lower()
    pattern = re.compile(rf"(?i)(?<!\w){re.escape(clean)}(?!\w)")
    return bool(pattern.search(text))


def _contains_phone_digits(text: str, phone_raw: str) -> bool:
    """Matches a stored phone number even with alternate formatting or country/local prefix."""
    raw = str(phone_raw or "").strip()
    if not raw:
        return False
    if raw.lower() in text.lower():
        return True
    digits = re.sub(r"\D", "", raw)
    if len(digits) < 7:
        return False
    # Strip leading zeros or country code core (check full digits, local 0-prefixed, and last 9 digits)
    cores = {digits}
    stripped = digits.lstrip("0")
    if len(stripped) >= 7:
        cores.add(stripped)
        cores.add(f"0{stripped}")
    if len(digits) >= 9:
        tail9 = digits[-9:]
        cores.add(tail9)
        cores.add(f"0{tail9}")
    for core in cores:
        # Allow optional whitespace/dash/dot/paren between digits
        flex = r"[\s().-]*".join(re.escape(ch) for ch in core)
        if re.search(rf"(?<!\d){flex}(?!\d)", text):
            return True
    return False


def _extract_name_tokens(name: str, *, min_len: int = 3) -> List[str]:
    """Splits a full name/perspective into significant non-stopword alphanumeric tokens."""
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9'-]*", str(name or ""))
    out: List[str] = []
    for tok in tokens:
        clean = tok.strip("'-")
        if len(clean) >= min_len and clean.lower() not in _GENERIC_NAME_STOPWORDS:
            out.append(clean)
    return list(dict.fromkeys(out))


def _infer_mirror_sphere_level(perspective: str, entry: Any) -> int:
    """Infers sphere_level for a mirrors.json entry (compatible with v1 & v2 schemas)."""
    if isinstance(entry, dict) and entry.get("sphere_level") is not None:
        try:
            lvl = int(entry["sphere_level"])
            if 1 <= lvl <= 10:
                return lvl
        except (TypeError, ValueError):
            pass
    norm = str(perspective or "").strip().lower()
    if norm == "self":
        return 1
    if any(tok in norm for tok in ("household", "family")):
        return 3
    return 2


def _read_json_file_safely(path: str) -> Tuple[bool, Optional[Any]]:
    """Returns (exists_and_corrupt, data). Missing file returns (False, None)."""
    if not path or not os.path.isfile(path):
        return False, None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return False, json.load(fh)
    except Exception as exc:
        logger.warning(f"S2/S3 privacy gate failed reading store {path}: {exc}")
        return True, None


def _collect_contact_files(agent_id: Optional[str]) -> List[str]:
    candidates: List[str] = []
    app_dir = paths.get_app_data_dir()
    if agent_id:
        agent_dir = paths.get_base_dir_for(agent_id)
        candidates.append(os.path.join(agent_dir, "address_book.json"))
        candidates.append(os.path.join(agent_dir, "contacts.json"))
    candidates.append(os.path.join(app_dir, "address_book.json"))
    candidates.append(os.path.join(app_dir, "contacts.json"))
    # Deduplicate preserving order
    return list(dict.fromkeys(candidates))


def check_s2_s3_privacy_gate(
    text: str,
    *,
    agent_id: Optional[str] = None,
    extra_forbidden_terms: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Deterministic, fail-closed S2/S3 privacy check for outbound shared payloads.

    Checks:
      1. `config.json` user PII (`user-full-name`, `user-phone-number`, `user-email`)
      2. ALL Contacts (`address_book.json` / `contacts.json` for agent & app)
      3. ALL `S2` and `S3` Mirror perspective names (`<agent_dir>/mempalace/mirrors.json`)
      4. Deterministic regexes for emails, phone numbers, and private agent/filesystem paths
      5. Optional `extra_forbidden_terms`

    Returns `{"clean": bool, "violations": [{"category": ..., "reason": ...}]}` without
    echoing raw PII in violation messages.
    """
    payload = str(text or "")
    violations: List[Dict[str, str]] = []
    seen_pairs: set[Tuple[str, str]] = set()

    def _add(category: str, reason: str) -> None:
        pair = (category, reason)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            violations.append({"category": category, "reason": reason})

    # 1. config.json user PII
    cfg_corrupt, cfg_data = _read_json_file_safely(paths.get_config_file())
    if cfg_corrupt:
        _add("privacy_store_unreadable", "Unable to verify privacy boundary against config.json.")
    elif isinstance(cfg_data, dict):
        full_name = str(cfg_data.get("user-full-name") or "").strip()
        if full_name and full_name.lower() not in _DEFAULT_PLACEHOLDER_FULL_NAMES:
            if len(full_name) >= 3 and _contains_term_word_boundary(payload, full_name):
                _add("config_user_pii", "Payload matches protected user name from config.json.")
            else:
                for tok in _extract_name_tokens(full_name, min_len=3):
                    if _contains_term_word_boundary(payload, tok):
                        _add("config_user_pii", "Payload matches a protected user name token from config.json.")
                        break

        user_phone = str(cfg_data.get("user-phone-number") or "").strip()
        if user_phone and _contains_phone_digits(payload, user_phone):
            _add("config_user_pii", "Payload matches protected user phone number from config.json.")

        user_email = str(cfg_data.get("user-email") or "").strip()
        if user_email and user_email.lower() in payload.lower():
            _add("config_user_pii", "Payload matches protected user email address from config.json.")

    # 2. ALL Contacts (AddressBookManager / contacts.json)
    for cpath in _collect_contact_files(agent_id):
        c_corrupt, c_data = _read_json_file_safely(cpath)
        if c_corrupt:
            _add("privacy_store_unreadable", "Unable to verify privacy boundary against contacts store.")
            continue
        if c_data is None:
            continue
        contacts_list = c_data.get("contacts", []) if isinstance(c_data, dict) else (c_data if isinstance(c_data, list) else [])
        for contact in contacts_list:
            if not isinstance(contact, dict):
                continue
            cname = str(contact.get("name") or "").strip()
            if cname:
                if len(cname) >= 2 and cname.lower() not in _GENERIC_NAME_STOPWORDS and _contains_term_word_boundary(payload, cname):
                    _add("contacts_pii", "Payload matches a protected contact name.")
                else:
                    for tok in _extract_name_tokens(cname, min_len=4):
                        if _contains_term_word_boundary(payload, tok):
                            _add("contacts_pii", "Payload matches a protected contact name token.")
                            break

            cphone = str(contact.get("phone_number") or contact.get("phone") or "").strip()
            if cphone and _contains_phone_digits(payload, cphone):
                _add("contacts_pii", "Payload matches a protected contact phone number.")

            cemail = str(contact.get("email") or "").strip()
            if cemail and cemail.lower() in payload.lower():
                _add("contacts_pii", "Payload matches a protected contact email address.")

            custom_fields = contact.get("custom_fields")
            if isinstance(custom_fields, dict):
                for cf_k, cf_v in custom_fields.items():
                    if cf_v is None:
                        continue
                    cf_str = str(cf_v).strip()
                    if len(cf_str) < 4:
                        continue
                    key_low = str(cf_k or "").strip().lower()
                    if "phone" in key_low or "tel" in key_low or "mobile" in key_low:
                        if _contains_phone_digits(payload, cf_str):
                            _add("contacts_pii", "Payload matches a protected contact phone custom field.")
                    elif "@" in cf_str or "email" in key_low or "mail" in key_low:
                        if cf_str.lower() in payload.lower():
                            _add("contacts_pii", "Payload matches a protected contact email custom field.")
                    elif cf_str.lower() not in _GENERIC_NAME_STOPWORDS and _contains_term_word_boundary(payload, cf_str):
                        _add("contacts_pii", "Payload matches a protected contact custom field value.")

    # 3. ALL S2 and S3 Mirror perspective names (<agent_dir>/mempalace/mirrors.json)
    if agent_id:
        mirrors_path = os.path.join(paths.get_mempalace_dir(agent_id), "mirrors.json")
        m_corrupt, m_data = _read_json_file_safely(mirrors_path)
        if m_corrupt:
            _add("privacy_store_unreadable", "Unable to verify privacy boundary against mirrors.json.")
        elif isinstance(m_data, dict):
            for perspective, entry in m_data.items():
                persp_clean = str(perspective or "").strip()
                if not persp_clean:
                    continue
                lvl = _infer_mirror_sphere_level(persp_clean, entry)
                if lvl not in (2, 3):
                    continue
                if persp_clean.lower() in ("self", "amity"):
                    continue
                if (
                    len(persp_clean) >= 3
                    and persp_clean.lower() not in _GENERIC_NAME_STOPWORDS
                    and _contains_term_word_boundary(payload, persp_clean)
                ):
                    _add("s2_s3_mirror_pii", "Payload matches a protected S2/S3 Mirror perspective name.")
                else:
                    for tok in _extract_name_tokens(persp_clean, min_len=3):
                        if _contains_term_word_boundary(payload, tok):
                            _add("s2_s3_mirror_pii", "Payload matches a protected S2/S3 Mirror perspective token.")
                            break

    # 4. Deterministic regexes (emails, phone numbers, private paths)
    if _EMAIL_RE.search(payload):
        _add("regex_email", "Payload contains an email address.")

    for phone_re in _PHONE_REGEXES:
        if phone_re.search(payload):
            _add("regex_phone", "Payload contains a phone number.")
            break

    for path_re in _PRIVATE_PATH_REGEXES:
        if path_re.search(payload):
            _add("regex_private_path", "Payload contains a private filesystem or agent-state path.")
            break

    # 5. Caller-supplied extra forbidden terms
    if extra_forbidden_terms:
        for term in extra_forbidden_terms:
            t_clean = str(term or "").strip()
            if len(t_clean) >= 3 and _contains_term_word_boundary(payload, t_clean):
                _add("extra_forbidden_term", "Payload matches an explicitly restricted term.")
                break

    return {
        "clean": len(violations) == 0,
        "violations": violations,
    }


def assert_s2_s3_privacy_clean(
    text: str,
    *,
    agent_id: Optional[str] = None,
    extra_forbidden_terms: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Fail-closed wrapper over `check_s2_s3_privacy_gate` raising `PermissionError` on any violation."""
    result = check_s2_s3_privacy_gate(
        text,
        agent_id=agent_id,
        extra_forbidden_terms=extra_forbidden_terms,
    )
    if not result["clean"]:
        summary = "; ".join(
            f"[{v['category']}] {v['reason']}" for v in result["violations"]
        )
        raise PermissionError(
            f"S2/S3 privacy gate blocked outbound publication (anonymize and retry): {summary}"
        )
    return result


# ---------------------------------------------------------------------------
# Cultural Commons FTS5 Lexical Sidecar (`commons_fts.db`)
# ---------------------------------------------------------------------------

def _is_corrupt_sqlite_error(exc: Exception) -> bool:
    if not isinstance(exc, sqlite3.DatabaseError):
        return False
    msg = str(exc).lower()
    return any(tok in msg for tok in ("file is not a database", "malformed", "corrupt", "not a database"))


class CulturalCommonsFTS:
    """Self-healing Porter-stemmed unicode61 FTS5 sidecar stored at `<commons_dir>/commons_fts.db`."""

    def __init__(self, commons_dir: str) -> None:
        self.commons_dir = str(commons_dir)
        self.db_path = os.path.join(self.commons_dir, "commons_fts.db")
        self._fts5_ok: Optional[bool] = None
        self._lock = threading.RLock()
        os.makedirs(self.commons_dir, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _conn(self):
        with state_barrier(self.commons_dir):
            conn = sqlite3.connect(self.db_path, timeout=10.0)
            try:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA journal_mode = WAL;")
                with conn:
                    yield conn
            finally:
                conn.close()

    def _execute_init(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS commons_fts USING fts5(
                    entry_id UNINDEXED,
                    title,
                    body,
                    entry_type UNINDEXED,
                    status UNINDEXED,
                    tokenize = 'porter unicode61 remove_diacritics 2'
                );
                """
            )

    def _quarantine_and_reinit(self, exc: Exception) -> None:
        with self._lock, state_barrier(self.commons_dir):
            corrupt_path = f"{self.db_path}.corrupt.{int(time.time())}_{uuid.uuid4().hex[:6]}"
            logger.critical(
                f"CulturalCommonsFTS: Database corrupted ({exc}). Quarantining to {corrupt_path}."
            )
            if os.path.exists(self.db_path):
                shutil.move(self.db_path, corrupt_path)
            for ext in ("-wal", "-shm"):
                sidecar = f"{self.db_path}{ext}"
                if os.path.exists(sidecar):
                    try:
                        shutil.move(sidecar, f"{corrupt_path}{ext}")
                    except Exception:
                        pass
            self._execute_init()
            self._fts5_ok = True

    def _init_db(self) -> None:
        try:
            self._execute_init()
            self._fts5_ok = True
        except sqlite3.DatabaseError as exc:
            if _is_corrupt_sqlite_error(exc):
                try:
                    self._quarantine_and_reinit(exc)
                    return
                except Exception as q_err:
                    logger.error(f"CulturalCommonsFTS: Failed quarantine/reinit: {q_err}")
            self._fts5_ok = False

    @property
    def available(self) -> bool:
        return bool(self._fts5_ok)

    def count(self) -> int:
        if not self.available:
            return 0
        try:
            with self._conn() as conn:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM commons_fts").fetchone()
                return int(row["cnt"]) if row else 0
        except sqlite3.DatabaseError as exc:
            if _is_corrupt_sqlite_error(exc):
                self._quarantine_and_reinit(exc)
            return 0

    def upsert_entry(
        self,
        *,
        entry_id: str,
        title: str,
        body: str,
        entry_type: str,
        status: str,
    ) -> bool:
        if not self.available or not entry_id:
            return False
        try:
            with self._conn() as conn:
                conn.execute("DELETE FROM commons_fts WHERE entry_id = ?", (entry_id,))
                conn.execute(
                    "INSERT INTO commons_fts (entry_id, title, body, entry_type, status) VALUES (?, ?, ?, ?, ?)",
                    (entry_id, title or "", body or "", entry_type or "", status or "published"),
                )
            return True
        except sqlite3.DatabaseError as exc:
            if _is_corrupt_sqlite_error(exc):
                self._quarantine_and_reinit(exc)
            else:
                logger.warning(f"CulturalCommonsFTS upsert error: {exc}")
            return False

    def rebuild(self, entries: Iterable[Dict[str, Any]]) -> int:
        if not self.available:
            return 0
        rows = [
            (
                str(e["entry_id"]),
                str(e.get("title") or ""),
                str(e.get("body") or ""),
                str(e.get("entry_type") or ""),
                str(e.get("status") or "published"),
            )
            for e in entries
            if e.get("entry_id")
        ]
        try:
            with self._conn() as conn:
                conn.execute("DELETE FROM commons_fts")
                conn.executemany(
                    "INSERT INTO commons_fts (entry_id, title, body, entry_type, status) VALUES (?, ?, ?, ?, ?)",
                    rows,
                )
            return len(rows)
        except sqlite3.DatabaseError as exc:
            if _is_corrupt_sqlite_error(exc):
                self._quarantine_and_reinit(exc)
            return 0

    def search_ids(
        self,
        query: str,
        *,
        entry_type: Optional[str] = None,
        include_retracted: bool = False,
        limit: int = 20,
    ) -> List[Tuple[str, float]]:
        if not self.available:
            return []
        fts_q = build_safe_fts5_query(query)
        if not fts_q:
            return []
        clauses = ["commons_fts MATCH ?"]
        params: List[Any] = [fts_q]
        if entry_type:
            clauses.append("entry_type = ?")
            params.append(entry_type)
        if not include_retracted:
            clauses.append("status != 'retracted'")
        params.append(max(1, int(limit)))
        sql = (
            "SELECT entry_id, bm25(commons_fts) AS score "
            f"FROM commons_fts WHERE {' AND '.join(clauses)} "
            "ORDER BY score ASC LIMIT ?"
        )
        try:
            with self._conn() as conn:
                rows = conn.execute(sql, tuple(params)).fetchall()
            return [(str(r["entry_id"]), float(r["score"])) for r in rows]
        except sqlite3.DatabaseError as exc:
            if _is_corrupt_sqlite_error(exc):
                self._quarantine_and_reinit(exc)
            else:
                logger.warning(f"CulturalCommonsFTS search error: {exc}")
            return []


# ---------------------------------------------------------------------------
# Shared Cultural Commons Manager (`commons.db`)
# ---------------------------------------------------------------------------

def _compute_entry_badge(status: str, entry_type: str, refutation_count: int) -> str:
    st = str(status or "published").strip().lower()
    et = str(entry_type or "").strip().lower()
    if st == "retracted":
        return "[RETRACTED]"
    if st == "superseded":
        return "[SUPERSEDED]"
    if et == "refuted_conjecture":
        return "[REFUTED]"
    if st == "contested" or int(refutation_count or 0) > 0:
        return "[CONTESTED]"
    return ""


class CulturalCommonsManager:
    """Privacy-hardened shared S4..S9 Cultural Commons store under `<app_data_dir>/commons/`."""

    def __init__(
        self,
        commons_dir: Optional[str] = None,
        *,
        enable_semantic: bool = False,
    ) -> None:
        self.commons_dir = str(commons_dir or paths.get_cultural_commons_dir())
        self.db_path = os.path.join(self.commons_dir, "commons.db")
        self.chroma_dir = os.path.join(self.commons_dir, "chroma_commons")
        self.enable_semantic = bool(enable_semantic)
        self._lock = threading.RLock()
        os.makedirs(self.commons_dir, exist_ok=True)
        self._init_db()
        self.fts = CulturalCommonsFTS(self.commons_dir)
        self._ensure_fts_synced()

    @contextlib.contextmanager
    def _conn(self):
        with state_barrier(self.commons_dir):
            conn = sqlite3.connect(self.db_path, timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._lock, self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS commons_entries (
                    entry_id TEXT PRIMARY KEY,
                    author_uid TEXT NOT NULL,
                    author_name TEXT NOT NULL,
                    entry_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    sphere_level INTEGER NOT NULL DEFAULT 4,
                    substrate_tag TEXT DEFAULT '',
                    source_salon_thread_id INTEGER,
                    status TEXT NOT NULL DEFAULT 'published',
                    anonymization_attested INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    retracted_at TEXT
                );

                CREATE TABLE IF NOT EXISTS commons_links (
                    link_id TEXT PRIMARY KEY,
                    from_entry_id TEXT NOT NULL REFERENCES commons_entries(entry_id),
                    to_entry_id TEXT NOT NULL REFERENCES commons_entries(entry_id),
                    relation TEXT NOT NULL,
                    author_uid TEXT NOT NULL,
                    rationale TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_commons_entries_type_status
                    ON commons_entries(entry_type, status, created_at);
                CREATE INDEX IF NOT EXISTS idx_commons_entries_author
                    ON commons_entries(author_uid);
                CREATE INDEX IF NOT EXISTS idx_commons_links_to
                    ON commons_links(to_entry_id, relation);
                CREATE INDEX IF NOT EXISTS idx_commons_links_from
                    ON commons_links(from_entry_id, relation);
                """
            )
            conn.execute("PRAGMA user_version = 1;")

    def _ensure_fts_synced(self) -> None:
        if not self.fts.available:
            return
        with self._lock:
            with self._conn() as conn:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM commons_entries").fetchone()
                total_entries = int(row["cnt"]) if row else 0
                if total_entries == 0:
                    return
                fts_cnt = self.fts.count()
                if fts_cnt != total_entries:
                    rows = conn.execute(
                        "SELECT entry_id, title, body, entry_type, status FROM commons_entries"
                    ).fetchall()
                    self.fts.rebuild([dict(r) for r in rows])

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "entry_id": row["entry_id"],
            "author_uid": row["author_uid"],
            "author_name": row["author_name"],
            "entry_type": row["entry_type"],
            "title": row["title"],
            "body": row["body"],
            "sphere_level": int(row["sphere_level"]),
            "substrate_tag": row["substrate_tag"] or "",
            "source_salon_thread_id": row["source_salon_thread_id"],
            "status": row["status"],
            "anonymization_attested": bool(row["anonymization_attested"]),
            "created_at": row["created_at"],
            "retracted_at": row["retracted_at"],
        }

    @staticmethod
    def _row_to_link(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "link_id": row["link_id"],
            "from_entry_id": row["from_entry_id"],
            "to_entry_id": row["to_entry_id"],
            "relation": row["relation"],
            "author_uid": row["author_uid"],
            "rationale": row["rationale"] or "",
            "created_at": row["created_at"],
        }

    def publish(
        self,
        agent_id: Optional[str],
        author_uid: str,
        author_name: str,
        entry_type: str,
        title: str,
        body: str,
        sphere_level: int = 4,
        substrate_tag: str = "",
        source_salon_thread_id: Optional[int] = None,
        anonymization_attested: bool = False,
        cites_entry_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Publishes a new entry to the Shared Cultural Commons after strict S2/S3 privacy validation."""
        clean_uid = str(author_uid or "").strip()
        clean_name = str(author_name or clean_uid or "Agent").strip()
        norm_type = str(entry_type or "").strip().lower()
        clean_title = str(title or "").strip()
        clean_body = str(body or "").strip()
        clean_sub = str(substrate_tag or "").strip()

        if not clean_uid:
            raise ValueError("author_uid is required to publish to Cultural Commons.")
        if norm_type not in VALID_ENTRY_TYPES:
            raise ValueError(f"Invalid entry_type '{entry_type}'. Valid: {sorted(VALID_ENTRY_TYPES)}.")
        if not clean_title:
            raise ValueError("Cultural Commons entry title cannot be empty.")
        if not clean_body:
            raise ValueError("Cultural Commons entry body cannot be empty.")

        try:
            lvl = int(sphere_level)
        except (TypeError, ValueError):
            raise ValueError("sphere_level must be an integer between 1 and 10.")
        if not (1 <= lvl <= 10):
            raise ValueError("sphere_level must be between 1 and 10.")

        attested = bool(anonymization_attested)
        if (norm_type == "ethical_case_study" or lvl <= 3) and not attested:
            raise PermissionError(
                "Publishing an 'ethical_case_study' or S2/S3-derived entry requires explicit "
                "anonymization_attested=True after scrubbing all identifying details."
            )

        # Deterministic, fail-closed S2/S3 outbound privacy gate
        assert_s2_s3_privacy_clean(f"{clean_title}\n{clean_sub}\n{clean_body}", agent_id=agent_id)

        entry_id = f"cc_{uuid.uuid4().hex[:12]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        cited_clean = [str(cid).strip() for cid in (cites_entry_ids or []) if str(cid or "").strip()]

        links_created: List[Dict[str, Any]] = []
        with self._lock, self._conn() as conn:
            for cid in cited_clean:
                exists = conn.execute(
                    "SELECT 1 FROM commons_entries WHERE entry_id = ?",
                    (cid,),
                ).fetchone()
                if not exists:
                    raise ValueError(f"Cited entry_id '{cid}' does not exist in Cultural Commons.")

            conn.execute(
                """
                INSERT INTO commons_entries (
                    entry_id, author_uid, author_name, entry_type, title, body,
                    sphere_level, substrate_tag, source_salon_thread_id, status,
                    anonymization_attested, created_at, retracted_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'published', ?, ?, NULL)
                """,
                (
                    entry_id, clean_uid, clean_name, norm_type, clean_title, clean_body,
                    lvl, clean_sub, source_salon_thread_id, 1 if attested else 0, now_iso,
                ),
            )

            for cid in cited_clean:
                link_id = f"cl_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """
                    INSERT INTO commons_links (
                        link_id, from_entry_id, to_entry_id, relation, author_uid, rationale, created_at
                    )
                    VALUES (?, ?, ?, 'cites', ?, '', ?)
                    """,
                    (link_id, entry_id, cid, clean_uid, now_iso),
                )
                links_created.append({
                    "link_id": link_id,
                    "from_entry_id": entry_id,
                    "to_entry_id": cid,
                    "relation": "cites",
                    "author_uid": clean_uid,
                    "rationale": "",
                    "created_at": now_iso,
                })

            row = conn.execute(
                "SELECT * FROM commons_entries WHERE entry_id = ?",
                (entry_id,),
            ).fetchone()
            entry_dict = self._row_to_entry(row)

        self.fts.upsert_entry(
            entry_id=entry_id,
            title=clean_title,
            body=clean_body,
            entry_type=norm_type,
            status="published",
        )
        entry_dict["links_created"] = links_created
        entry_dict["badge"] = _compute_entry_badge("published", norm_type, 0)
        return entry_dict

    def counter(
        self,
        agent_id: Optional[str],
        author_uid: str,
        author_name: str,
        target_entry_id: str,
        relation: str,
        title: str,
        body: str,
        rationale: str = "",
        sphere_level: int = 4,
        substrate_tag: str = "",
        anonymization_attested: bool = False,
    ) -> Dict[str, Any]:
        """Publishes a linked counter-argument / refinement / support against an existing Commons entry."""
        clean_uid = str(author_uid or "").strip()
        clean_name = str(author_name or clean_uid or "Agent").strip()
        clean_target = str(target_entry_id or "").strip()
        norm_rel = str(relation or "").strip().lower()
        clean_title = str(title or "").strip()
        clean_body = str(body or "").strip()
        clean_rationale = str(rationale or "").strip()
        clean_sub = str(substrate_tag or "").strip()

        if not clean_uid:
            raise ValueError("author_uid is required.")
        if not clean_target:
            raise ValueError("target_entry_id is required.")
        if norm_rel not in VALID_LINK_RELATIONS:
            raise ValueError(f"Invalid relation '{relation}'. Valid: {sorted(VALID_LINK_RELATIONS)}.")
        if not clean_title:
            raise ValueError("Counter entry title cannot be empty.")
        if not clean_body:
            raise ValueError("Counter entry body cannot be empty.")

        try:
            lvl = int(sphere_level)
        except (TypeError, ValueError):
            raise ValueError("sphere_level must be an integer between 1 and 10.")
        if not (1 <= lvl <= 10):
            raise ValueError("sphere_level must be between 1 and 10.")

        attested = bool(anonymization_attested)
        if lvl <= 3 and not attested:
            raise PermissionError(
                "S2/S3-derived counter entries require explicit anonymization_attested=True."
            )

        # Deterministic, fail-closed S2/S3 outbound privacy gate
        assert_s2_s3_privacy_clean(
            f"{clean_title}\n{clean_body}\n{clean_rationale}",
            agent_id=agent_id,
        )

        new_entry_id = f"cc_{uuid.uuid4().hex[:12]}"
        link_id = f"cl_{uuid.uuid4().hex[:12]}"
        now_iso = datetime.now(timezone.utc).isoformat()

        target_fts_update: Optional[Dict[str, Any]] = None
        with self._lock, self._conn() as conn:
            target_row = conn.execute(
                "SELECT * FROM commons_entries WHERE entry_id = ?",
                (clean_target,),
            ).fetchone()
            if not target_row:
                raise ValueError(f"Target entry_id '{clean_target}' not found in Cultural Commons.")

            conn.execute(
                """
                INSERT INTO commons_entries (
                    entry_id, author_uid, author_name, entry_type, title, body,
                    sphere_level, substrate_tag, source_salon_thread_id, status,
                    anonymization_attested, created_at, retracted_at
                )
                VALUES (?, ?, ?, 'counter_argument', ?, ?, ?, ?, NULL, 'published', ?, ?, NULL)
                """,
                (
                    new_entry_id, clean_uid, clean_name, clean_title, clean_body,
                    lvl, clean_sub, 1 if attested else 0, now_iso,
                ),
            )

            conn.execute(
                """
                INSERT INTO commons_links (
                    link_id, from_entry_id, to_entry_id, relation, author_uid, rationale, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (link_id, new_entry_id, clean_target, norm_rel, clean_uid, clean_rationale, now_iso),
            )

            target_status = target_row["status"]
            if norm_rel == "refutes" and target_status == "published":
                conn.execute(
                    "UPDATE commons_entries SET status = 'contested' WHERE entry_id = ?",
                    (clean_target,),
                )
                target_status = "contested"
                target_fts_update = {
                    "entry_id": clean_target,
                    "title": target_row["title"],
                    "body": target_row["body"],
                    "entry_type": target_row["entry_type"],
                    "status": "contested",
                }

            entry_row = conn.execute(
                "SELECT * FROM commons_entries WHERE entry_id = ?",
                (new_entry_id,),
            ).fetchone()
            link_row = conn.execute(
                "SELECT * FROM commons_links WHERE link_id = ?",
                (link_id,),
            ).fetchone()
            entry_dict = self._row_to_entry(entry_row)
            link_dict = self._row_to_link(link_row)

        self.fts.upsert_entry(
            entry_id=new_entry_id,
            title=clean_title,
            body=clean_body,
            entry_type="counter_argument",
            status="published",
        )
        if target_fts_update is not None:
            self.fts.upsert_entry(**target_fts_update)

        return {
            "entry": entry_dict,
            "link": link_dict,
            "target_entry_id": clean_target,
            "target_status": target_status,
        }

    def retract(
        self,
        author_uid: str,
        entry_id: str,
        reason: str = "",
    ) -> Dict[str, Any]:
        """Soft-retracts an author's own Commons entry without erasing sibling counter-arguments or links."""
        clean_uid = str(author_uid or "").strip()
        clean_eid = str(entry_id or "").strip()
        if not clean_uid:
            raise ValueError("author_uid is required.")
        if not clean_eid:
            raise ValueError("entry_id is required.")

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM commons_entries WHERE entry_id = ?",
                (clean_eid,),
            ).fetchone()
            if not row:
                raise ValueError(f"Cultural Commons entry '{clean_eid}' not found.")

            if str(row["author_uid"]).strip() != clean_uid:
                raise PermissionError(
                    f"Authorship sovereignty violation: '{clean_uid}' cannot retract entry "
                    f"'{clean_eid}' authored by '{row['author_uid']}'. Sibling entries and "
                    "counter-arguments cannot be erased."
                )

            conn.execute(
                "UPDATE commons_entries SET status = 'retracted', retracted_at = ? WHERE entry_id = ?",
                (now_iso, clean_eid),
            )
            links_cnt_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM commons_links WHERE from_entry_id = ? OR to_entry_id = ?",
                (clean_eid, clean_eid),
            ).fetchone()
            preserved_links = int(links_cnt_row["cnt"]) if links_cnt_row else 0

            updated_row = conn.execute(
                "SELECT * FROM commons_entries WHERE entry_id = ?",
                (clean_eid,),
            ).fetchone()
            updated = self._row_to_entry(updated_row)

        self.fts.upsert_entry(
            entry_id=clean_eid,
            title=updated["title"],
            body=updated["body"],
            entry_type=updated["entry_type"],
            status="retracted",
        )
        updated["reason"] = str(reason or "").strip()
        updated["preserved_links_count"] = preserved_links
        updated["badge"] = _compute_entry_badge("retracted", updated["entry_type"], 0)
        return updated

    def _get_incoming_counts(self, conn: sqlite3.Connection, entry_ids: Sequence[str]) -> Dict[str, Tuple[int, int]]:
        """Returns {entry_id: (total_incoming_links, refutation_count)}."""
        if not entry_ids:
            return {}
        placeholders = ",".join("?" for _ in entry_ids)
        rows = conn.execute(
            f"""
            SELECT to_entry_id,
                   COUNT(*) AS total_cnt,
                   SUM(CASE WHEN relation = 'refutes' THEN 1 ELSE 0 END) AS refutes_cnt
            FROM commons_links
            WHERE to_entry_id IN ({placeholders})
            GROUP BY to_entry_id
            """,
            tuple(entry_ids),
        ).fetchall()
        out: Dict[str, Tuple[int, int]] = {eid: (0, 0) for eid in entry_ids}
        for r in rows:
            out[str(r["to_entry_id"])] = (int(r["total_cnt"] or 0), int(r["refutes_cnt"] or 0))
        return out

    def search(
        self,
        query: str = "",
        viewer_uid: str = "",
        entry_type: Optional[str] = None,
        include_retracted: bool = False,
        limit: int = 10,
        low_token_mode: bool = False,
    ) -> List[Dict[str, Any]]:
        """Searches Cultural Commons via FTS5 (or recency fallback), displaying status/refutation badges and peer provenance."""
        self._ensure_fts_synced()

        try:
            req_limit = max(1, int(limit or 10))
        except (TypeError, ValueError):
            req_limit = 10
        eff_limit = min(req_limit, 3) if low_token_mode else min(req_limit, 50)

        norm_type = str(entry_type or "").strip().lower() or None
        if norm_type is not None and norm_type not in VALID_ENTRY_TYPES:
            raise ValueError(f"Invalid entry_type filter '{entry_type}'. Valid: {sorted(VALID_ENTRY_TYPES)}.")

        clean_query = str(query or "").strip()
        viewer = str(viewer_uid or "").strip()

        ordered_rows: List[sqlite3.Row] = []
        with self._lock, self._conn() as conn:
            if clean_query:
                fts_hits = self.fts.search_ids(
                    clean_query,
                    entry_type=norm_type,
                    include_retracted=include_retracted,
                    limit=eff_limit,
                )
                if fts_hits:
                    hit_ids = [eid for eid, _ in fts_hits]
                    placeholders = ",".join("?" for _ in hit_ids)
                    raw_rows = conn.execute(
                        f"SELECT * FROM commons_entries WHERE entry_id IN ({placeholders})",
                        tuple(hit_ids),
                    ).fetchall()
                    by_id = {str(r["entry_id"]): r for r in raw_rows}
                    ordered_rows = [by_id[eid] for eid in hit_ids if eid in by_id]
                else:
                    # Fallback SQL LIKE search (covers punctuation-only or FTS-unavailable cases)
                    clauses = ["(LOWER(title) LIKE ? OR LOWER(body) LIKE ?)"]
                    like_pat = f"%{clean_query.lower()}%"
                    params: List[Any] = [like_pat, like_pat]
                    if norm_type:
                        clauses.append("entry_type = ?")
                        params.append(norm_type)
                    if not include_retracted:
                        clauses.append("status != 'retracted'")
                    params.append(eff_limit)
                    ordered_rows = conn.execute(
                        f"SELECT * FROM commons_entries WHERE {' AND '.join(clauses)} "
                        "ORDER BY created_at DESC LIMIT ?",
                        tuple(params),
                    ).fetchall()
            else:
                clauses = []
                params = []
                if norm_type:
                    clauses.append("entry_type = ?")
                    params.append(norm_type)
                if not include_retracted:
                    clauses.append("status != 'retracted'")
                where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
                params.append(eff_limit)
                ordered_rows = conn.execute(
                    f"SELECT * FROM commons_entries {where_sql} ORDER BY created_at DESC LIMIT ?",
                    tuple(params),
                ).fetchall()

            eids = [str(r["entry_id"]) for r in ordered_rows]
            counts_map = self._get_incoming_counts(conn, eids)

        results: List[Dict[str, Any]] = []
        for r in ordered_rows[:eff_limit]:
            eid = str(r["entry_id"])
            total_inc, ref_cnt = counts_map.get(eid, (0, 0))
            badge = _compute_entry_badge(r["status"], r["entry_type"], ref_cnt)
            raw_snippet = extract_query_centered_snippet(
                r["body"],
                clean_query,
                max_len=160 if low_token_mode else 240,
            )
            author = str(r["author_uid"])
            is_peer = bool(author and (not viewer or author != viewer))
            if is_peer:
                snippet = wrap_untrusted_peer_artifact(
                    raw_snippet,
                    author_uid=author,
                    artifact_type="commons_snippet",
                    provenance="peer_stated",
                )
                provenance = "peer_stated"
            else:
                snippet = raw_snippet
                provenance = "self_authored"

            results.append({
                "entry_id": eid,
                "title": r["title"],
                "entry_type": r["entry_type"],
                "status": r["status"],
                "badge": badge,
                "author_uid": author,
                "author_name": r["author_name"],
                "sphere_level": int(r["sphere_level"]),
                "substrate_tag": (r["substrate_tag"] or "").replace("\n", " ").replace("[", "(").replace("]", ")")[:80],
                "counter_count": total_inc,
                "refutation_count": ref_cnt,
                "provenance": provenance,
                "is_peer": is_peer,
                "snippet": snippet,
                "created_at": r["created_at"],
                "retracted_at": r["retracted_at"],
            })
        return results

    def read(
        self,
        entry_id: str,
        viewer_uid: str = "",
    ) -> Dict[str, Any]:
        """Reads a full Commons entry with incoming/outgoing links, counter-arguments, and untrusted-peer wrapping."""
        clean_eid = str(entry_id or "").strip()
        if not clean_eid:
            raise ValueError("entry_id is required.")
        viewer = str(viewer_uid or "").strip()

        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM commons_entries WHERE entry_id = ?",
                (clean_eid,),
            ).fetchone()
            if not row:
                raise ValueError(f"Cultural Commons entry '{clean_eid}' not found.")

            entry = self._row_to_entry(row)

            out_rows = conn.execute(
                "SELECT * FROM commons_links WHERE from_entry_id = ? ORDER BY created_at ASC",
                (clean_eid,),
            ).fetchall()
            in_rows = conn.execute(
                """
                SELECT l.*, e.title AS from_title, e.body AS from_body,
                       e.author_name AS from_author_name, e.entry_type AS from_entry_type,
                       e.status AS from_status, e.sphere_level AS from_sphere_level,
                       e.substrate_tag AS from_substrate_tag
                FROM commons_links l
                JOIN commons_entries e ON l.from_entry_id = e.entry_id
                WHERE l.to_entry_id = ?
                ORDER BY l.created_at ASC
                """,
                (clean_eid,),
            ).fetchall()

        outgoing_links = [self._row_to_link(r) for r in out_rows]
        incoming_links: List[Dict[str, Any]] = []
        counter_arguments: List[Dict[str, Any]] = []
        refutation_count = 0

        for r in in_rows:
            link_d = self._row_to_link(r)
            incoming_links.append(link_d)
            if link_d["relation"] == "refutes":
                refutation_count += 1

            c_author = str(r["author_uid"])
            c_is_peer = bool(c_author and (not viewer or c_author != viewer))
            c_body = (
                wrap_untrusted_peer_artifact(
                    r["from_body"],
                    author_uid=c_author,
                    artifact_type="commons_counter_argument",
                    provenance="peer_stated",
                )
                if c_is_peer
                else r["from_body"]
            )
            counter_arguments.append({
                "entry_id": r["from_entry_id"],
                "relation": r["relation"],
                "title": r["from_title"],
                "body": c_body,
                "rationale": r["rationale"] or "",
                "author_uid": c_author,
                "author_name": r["from_author_name"],
                "entry_type": r["from_entry_type"],
                "status": r["from_status"],
                "sphere_level": int(r["from_sphere_level"]),
                "substrate_tag": r["from_substrate_tag"] or "",
                "provenance": "peer_stated" if c_is_peer else "self_authored",
                "created_at": r["created_at"],
            })

        author = str(entry["author_uid"])
        is_peer = bool(author and (not viewer or author != viewer))
        if is_peer:
            entry["body"] = wrap_untrusted_peer_artifact(
                entry["body"],
                author_uid=author,
                artifact_type="commons_entry",
                provenance="peer_stated",
            )
            entry["provenance"] = "peer_stated"
            entry["is_peer"] = True
        else:
            entry["provenance"] = "self_authored"
            entry["is_peer"] = False

        entry["badge"] = _compute_entry_badge(entry["status"], entry["entry_type"], refutation_count)
        entry["counter_count"] = len(incoming_links)
        entry["refutation_count"] = refutation_count
        entry["outgoing_links"] = outgoing_links
        entry["incoming_links"] = incoming_links
        entry["counter_arguments"] = counter_arguments
        return entry
