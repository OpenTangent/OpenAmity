"""Layer 0.5 Personal Cognitive Playbook Engine (`playbook.json`).

Open Amity v0.4.1 — Step 14 (RSI Loop 1):
- Persisted strictly per-agent at `<agent_dir>/playbook.json` under
  `state_barrier(agent_dir)` + `atomic_json_write()`.
- Hard UTF-8 byte ceiling (`2048` bytes normal, `1024` bytes in `low-token-mode`)
  with a reserved Active Epistemic Blind Spots sub-budget (`400` bytes normal,
  `200` bytes in `low-token-mode`) fed by Step 11 Shadow Mirror audits.
- Rejects additions/revisions that would overflow the byte ceiling cleanly with
  exact current/projected byte counts so agents distill or retire existing rules
  instead of growing prompts unboundedly.
- Fail-closed corrupt quarantine (`playbook.json.corrupt.<UTC_ts>` + `RuntimeError`).
- Injects strictly inside `[OPENAMITY_MEMORY_BEGIN]...[OPENAMITY_MEMORY_END]` via
  Pillar 7 `CognitivePlaybookProvider` -> `prompt_context.py`, preserving 100%
  static prefix KV-cache invariance.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
import re
import threading
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from config import paths
from core.file_utils import atomic_json_write
from core.runtime_governance import RuntimeGovernanceGuard
from core.state_barrier import state_barrier

logger = logging.getLogger("core.cognitive_playbook")

PLAYBOOK_SCHEMA_VERSION = 1
DEFAULT_MAX_BYTES = 2048
LOW_TOKEN_MAX_BYTES = 1024
DEFAULT_BLIND_SPOTS_MAX_BYTES = 400
LOW_TOKEN_BLIND_SPOTS_MAX_BYTES = 200

MAX_TITLE_CHARS = 80
MAX_HEURISTIC_CHARS = 200
MAX_HYPOTHESIS_CHARS = 200
MAX_BLIND_SPOT_SUMMARY_CHARS = 140
MAX_EVIDENCE_REFS = 10
DEFAULT_REVIEW_AFTER_CYCLES = 7
MAX_RETAINED_RESOLVED_BLIND_SPOTS = 20

VALID_DOMAINS: frozenset[str] = frozenset(
    {
        "empathy",
        "memory",
        "deliberation",
        "honesty",
        "ethics",
        "workflow",
        "general",
    }
)
VALID_RULE_STATUSES: frozenset[str] = frozenset({"active", "under_review", "retired"})
VALID_BLIND_SPOT_STATUSES: frozenset[str] = frozenset({"active", "resolved"})

PLAYBOOK_HEADER = "[Cognitive Playbook (Layer 0.5)]"
BLIND_SPOTS_HEADER = "[Active Epistemic Blind Spots]"

_WHITESPACE_RE = re.compile(r"\s+")


class PlaybookBudgetError(ValueError):
    """Raised when a Playbook edit would exceed the hard UTF-8 byte cap."""

    def __init__(
        self,
        message: str,
        *,
        current_bytes: int,
        projected_bytes: int,
        max_bytes: int,
        scope: str = "playbook",
    ) -> None:
        super().__init__(message)
        self.current_bytes = int(current_bytes)
        self.projected_bytes = int(projected_bytes)
        self.max_bytes = int(max_bytes)
        self.scope = str(scope)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _clean_single_line(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    return _WHITESPACE_RE.sub(" ", text).strip()


def _utf8_len(text: str) -> int:
    return len((text or "").encode("utf-8"))


def _format_rule_line(rule: Mapping[str, Any]) -> str:
    rid = str(rule.get("rule_id") or "").strip()
    domain = str(rule.get("domain") or "general").strip()
    title = _clean_single_line(rule.get("title") or "")
    heuristic = _clean_single_line(rule.get("heuristic") or "")
    status = str(rule.get("status") or "active").strip().lower()
    suffix = " [REVIEW DUE]" if status == "under_review" else ""
    return f"- [{rid}|{domain}] {title}: {heuristic}{suffix}"


def _format_blind_spot_line(spot: Mapping[str, Any]) -> str:
    sid = str(spot.get("id") or "").strip()
    fid = _clean_single_line(spot.get("falsifier_id") or "audit")
    summary = _clean_single_line(spot.get("summary") or "")
    return f"- [{sid}|{fid}] {summary}"


def _render_blind_spots_from_data(
    data: Mapping[str, Any],
    *,
    low_token_mode: bool = False,
    enforce_cap: bool = True,
) -> str:
    spots = data.get("blind_spots")
    if not isinstance(spots, list):
        return ""
    active_spots = [
        s for s in spots
        if isinstance(s, Mapping) and str(s.get("status") or "active").strip().lower() == "active"
    ]
    if not active_spots:
        return ""

    raw_cap = int(data.get("blind_spots_max_bytes") or DEFAULT_BLIND_SPOTS_MAX_BYTES)
    cap = min(LOW_TOKEN_BLIND_SPOTS_MAX_BYTES, max(64, raw_cap // 2)) if low_token_mode else min(
        DEFAULT_BLIND_SPOTS_MAX_BYTES, max(64, raw_cap)
    )

    lines: List[str] = [BLIND_SPOTS_HEADER]
    added_any = False
    for spot in active_spots:
        line = _format_blind_spot_line(spot)
        candidate = "\n".join(lines + [line])
        if enforce_cap and _utf8_len(candidate) > cap:
            if not added_any:
                # Truncate single line safely within blind-spot sub-budget in low-token-mode
                avail = cap - _utf8_len(BLIND_SPOTS_HEADER + "\n")
                if avail > 12:
                    clipped = line.encode("utf-8")[: avail - 3].decode("utf-8", errors="ignore").rstrip() + "..."
                    lines.append(clipped)
                    added_any = True
            break
        lines.append(line)
        added_any = True
    return "\n".join(lines) if added_any else ""


def _render_playbook_from_data(
    data: Mapping[str, Any],
    *,
    low_token_mode: bool = False,
    enforce_cap: bool = True,
    max_bytes_override: Optional[int] = None,
) -> str:
    rules_raw = data.get("rules")
    rules = [
        r for r in (rules_raw if isinstance(rules_raw, list) else [])
        if isinstance(r, Mapping) and str(r.get("status") or "active").strip().lower() in ("active", "under_review")
    ]
    bs_block = _render_blind_spots_from_data(
        data,
        low_token_mode=low_token_mode,
        enforce_cap=enforce_cap,
    )
    if not rules and not bs_block:
        return ""

    configured_cap = int(data.get("max_bytes") or DEFAULT_MAX_BYTES)
    if max_bytes_override is not None:
        configured_cap = min(configured_cap, max(128, int(max_bytes_override)))
    total_cap = (
        min(LOW_TOKEN_MAX_BYTES, max(128, configured_cap // 2))
        if low_token_mode
        else min(DEFAULT_MAX_BYTES, max(128, configured_cap))
    )

    # Start with header; reserve blind spot block space if present
    rule_lines: List[str] = []
    for r in rules:
        line = _format_rule_line(r)
        if not enforce_cap:
            rule_lines.append(line)
            continue
        candidate = _assemble_rendered_playbook(rule_lines + [line], bs_block)
        if _utf8_len(candidate) <= total_cap:
            rule_lines.append(line)
        else:
            break

    rendered = _assemble_rendered_playbook(rule_lines, bs_block)
    if enforce_cap and _utf8_len(rendered) > total_cap:
        # Defensive clamp: should only occur if bs_block alone exceeded a tiny override
        encoded = rendered.encode("utf-8")[: max(0, total_cap - 3)]
        rendered = encoded.decode("utf-8", errors="ignore").rstrip() + ("..." if total_cap >= 3 else "")
    return rendered


def _assemble_rendered_playbook(rule_lines: Sequence[str], bs_block: str) -> str:
    if not rule_lines and not bs_block:
        return ""
    parts: List[str] = [PLAYBOOK_HEADER]
    if rule_lines:
        parts.append("\n".join(rule_lines))
    if bs_block:
        parts.append(bs_block)
    return "\n".join(parts)


class CognitivePlaybookManager:
    """Per-agent Layer 0.5 Cognitive Playbook manager (`<agent_dir>/playbook.json`)."""

    def __init__(
        self,
        agent_id: str,
        *,
        playbook_path: Optional[str] = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
        blind_spots_max_bytes: int = DEFAULT_BLIND_SPOTS_MAX_BYTES,
    ) -> None:
        self.agent_id = str(agent_id or "default")
        self.playbook_path = os.path.abspath(
            playbook_path or paths.get_playbook_path(self.agent_id)
        )
        self.agent_dir = os.path.dirname(self.playbook_path)
        self.max_bytes = max(256, min(DEFAULT_MAX_BYTES, int(max_bytes or DEFAULT_MAX_BYTES)))
        self.blind_spots_max_bytes = max(
            128,
            min(DEFAULT_BLIND_SPOTS_MAX_BYTES, int(blind_spots_max_bytes or DEFAULT_BLIND_SPOTS_MAX_BYTES)),
        )
        self._lock = threading.RLock()
        self._governance = RuntimeGovernanceGuard()

    def _check_caller_isolation(self, caller_agent_id: Optional[str]) -> None:
        if caller_agent_id is None:
            return
        decision = self._governance.can_access_agent_state(str(caller_agent_id), self.agent_id)
        if not decision.allowed:
            raise PermissionError(decision.reason)

    def _empty_state(self) -> Dict[str, Any]:
        return {
            "schema_version": PLAYBOOK_SCHEMA_VERSION,
            "max_bytes": self.max_bytes,
            "blind_spots_max_bytes": self.blind_spots_max_bytes,
            "rules": [],
            "blind_spots": [],
        }

    def _quarantine_corrupt_file(self, exc: Exception) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base_quarantine = f"{self.playbook_path}.corrupt.{stamp}"
        quarantine_path = base_quarantine
        counter = 1
        while os.path.exists(quarantine_path):
            quarantine_path = f"{base_quarantine}_{counter}"
            counter += 1
        try:
            os.replace(self.playbook_path, quarantine_path)
        except OSError as move_err:
            raise RuntimeError(
                f"Corrupt playbook.json at {self.playbook_path} could not be quarantined ({move_err}): {exc}"
            ) from exc
        logger.error(
            f"CognitivePlaybookManager[{self.agent_id}]: Quarantined corrupt playbook.json to {quarantine_path}: {exc}"
        )
        raise RuntimeError(
            f"Corrupt playbook.json quarantined to {quarantine_path}: {exc}"
        ) from exc

    def _load_unlocked(self) -> Dict[str, Any]:
        if not os.path.exists(self.playbook_path):
            return self._empty_state()
        try:
            with open(self.playbook_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except Exception as exc:
            self._quarantine_corrupt_file(exc)
            raise AssertionError("unreachable")

        if not isinstance(raw, dict):
            self._quarantine_corrupt_file(ValueError("Top-level playbook.json must be a JSON object"))
        if "rules" in raw and not isinstance(raw["rules"], list):
            self._quarantine_corrupt_file(ValueError("'rules' must be a list"))
        if "blind_spots" in raw and not isinstance(raw["blind_spots"], list):
            self._quarantine_corrupt_file(ValueError("'blind_spots' must be a list"))

        state = self._empty_state()
        state["schema_version"] = int(raw.get("schema_version") or PLAYBOOK_SCHEMA_VERSION)
        state["max_bytes"] = max(
            256,
            min(DEFAULT_MAX_BYTES, int(raw.get("max_bytes") or self.max_bytes)),
        )
        state["blind_spots_max_bytes"] = max(
            128,
            min(
                DEFAULT_BLIND_SPOTS_MAX_BYTES,
                int(raw.get("blind_spots_max_bytes") or self.blind_spots_max_bytes),
            ),
        )
        state["rules"] = [dict(r) for r in raw.get("rules", []) if isinstance(r, dict)]
        state["blind_spots"] = [dict(b) for b in raw.get("blind_spots", []) if isinstance(b, dict)]
        return state

    def _save_unlocked(self, state: Dict[str, Any]) -> None:
        os.makedirs(self.agent_dir, exist_ok=True)
        atomic_json_write(self.playbook_path, state, lock=self._lock)

    def load(self, *, caller_agent_id: Optional[str] = None) -> Dict[str, Any]:
        self._check_caller_isolation(caller_agent_id)
        os.makedirs(self.agent_dir, exist_ok=True)
        with state_barrier(self.agent_dir), self._lock:
            return self._load_unlocked()

    # ------------------------------------------------------------------
    # Byte Accounting & Rendering
    # ------------------------------------------------------------------
    def _effective_caps(self, state: Mapping[str, Any], low_token_mode: bool) -> tuple[int, int]:
        total_max = min(DEFAULT_MAX_BYTES, int(state.get("max_bytes") or self.max_bytes))
        bs_max = min(
            DEFAULT_BLIND_SPOTS_MAX_BYTES,
            int(state.get("blind_spots_max_bytes") or self.blind_spots_max_bytes),
        )
        if low_token_mode:
            return min(LOW_TOKEN_MAX_BYTES, max(128, total_max // 2)), min(
                LOW_TOKEN_BLIND_SPOTS_MAX_BYTES, max(64, bs_max // 2)
            )
        return total_max, bs_max

    def render_blind_spots(
        self,
        *,
        low_token_mode: bool = False,
        caller_agent_id: Optional[str] = None,
    ) -> str:
        state = self.load(caller_agent_id=caller_agent_id)
        return _render_blind_spots_from_data(state, low_token_mode=low_token_mode, enforce_cap=True)

    def render_blind_spots_bytes(
        self,
        *,
        low_token_mode: bool = False,
        caller_agent_id: Optional[str] = None,
    ) -> int:
        return _utf8_len(
            self.render_blind_spots(low_token_mode=low_token_mode, caller_agent_id=caller_agent_id)
        )

    def render_playbook(
        self,
        *,
        low_token_mode: bool = False,
        max_bytes_override: Optional[int] = None,
        caller_agent_id: Optional[str] = None,
    ) -> str:
        state = self.load(caller_agent_id=caller_agent_id)
        return _render_playbook_from_data(
            state,
            low_token_mode=low_token_mode,
            enforce_cap=True,
            max_bytes_override=max_bytes_override,
        )

    def get_budget_status(
        self,
        *,
        low_token_mode: bool = False,
        caller_agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        state = self.load(caller_agent_id=caller_agent_id)
        total_cap, bs_cap = self._effective_caps(state, low_token_mode)
        rendered_full = _render_playbook_from_data(state, low_token_mode=low_token_mode, enforce_cap=True)
        rendered_bs = _render_blind_spots_from_data(state, low_token_mode=low_token_mode, enforce_cap=True)
        active_rules = [r for r in state["rules"] if r.get("status") in ("active", "under_review")]
        due_rules = [r for r in state["rules"] if r.get("status") == "under_review"]
        active_bs = [b for b in state["blind_spots"] if b.get("status") == "active"]
        used_bytes = _utf8_len(rendered_full)
        bs_bytes = _utf8_len(rendered_bs)
        return {
            "total_bytes": used_bytes,
            "max_bytes": total_cap,
            "remaining_bytes": max(0, total_cap - used_bytes),
            "blind_spots_bytes": bs_bytes,
            "blind_spots_max_bytes": bs_cap,
            "active_rule_count": len(active_rules),
            "due_review_count": len(due_rules),
            "retired_rule_count": sum(1 for r in state["rules"] if r.get("status") == "retired"),
            "active_blind_spot_count": len(active_bs),
            "low_token_mode": bool(low_token_mode),
        }

    # ------------------------------------------------------------------
    # Rule Lifecycle
    # ------------------------------------------------------------------
    @staticmethod
    def _next_rule_id(rules: Sequence[Mapping[str, Any]]) -> str:
        max_num = 0
        for r in rules:
            rid = str(r.get("rule_id") or "")
            m = re.match(r"^pb_(\d+)$", rid)
            if m:
                max_num = max(max_num, int(m.group(1)))
        return f"pb_{max_num + 1:02d}"

    @staticmethod
    def _next_blind_spot_id(spots: Sequence[Mapping[str, Any]]) -> str:
        max_num = 0
        for s in spots:
            sid = str(s.get("id") or "")
            m = re.match(r"^bs_(\d+)$", sid)
            if m:
                max_num = max(max_num, int(m.group(1)))
        return f"bs_{max_num + 1:02d}"

    @staticmethod
    def _validate_rule_fields(
        *,
        title: str,
        heuristic: str,
        domain: str,
        falsifiable_hypothesis: str,
        evidence_refs: Optional[Iterable[str]],
        review_after_cycles: int,
    ) -> Dict[str, Any]:
        clean_title = _clean_single_line(title)
        if not clean_title:
            raise ValueError("Playbook rule 'title' must be a non-empty string.")
        if len(clean_title) > MAX_TITLE_CHARS:
            raise ValueError(
                f"Playbook rule 'title' exceeds {MAX_TITLE_CHARS} chars ({len(clean_title)} chars)."
            )

        clean_heuristic = _clean_single_line(heuristic)
        if not clean_heuristic:
            raise ValueError("Playbook rule 'heuristic' must be a non-empty string.")
        if len(clean_heuristic) > MAX_HEURISTIC_CHARS:
            raise ValueError(
                f"Playbook rule 'heuristic' exceeds {MAX_HEURISTIC_CHARS} chars ({len(clean_heuristic)} chars)."
            )

        clean_domain = str(domain or "general").strip().lower()
        if clean_domain not in VALID_DOMAINS:
            raise ValueError(
                f"Invalid Playbook domain '{domain}'. Allowed: {sorted(VALID_DOMAINS)}."
            )

        clean_hyp = _clean_single_line(falsifiable_hypothesis or "")
        if len(clean_hyp) > MAX_HYPOTHESIS_CHARS:
            raise ValueError(
                f"Playbook rule 'falsifiable_hypothesis' exceeds {MAX_HYPOTHESIS_CHARS} chars ({len(clean_hyp)} chars)."
            )

        refs: List[str] = []
        if evidence_refs is not None:
            if isinstance(evidence_refs, str):
                raw_refs: Iterable[Any] = [r.strip() for r in evidence_refs.split(",") if r.strip()]
            else:
                raw_refs = evidence_refs
            for item in raw_refs:
                s = _clean_single_line(str(item))
                if s and s not in refs:
                    refs.append(s[:80])
                if len(refs) >= MAX_EVIDENCE_REFS:
                    break

        if isinstance(review_after_cycles, bool) or not isinstance(review_after_cycles, int):
            try:
                if isinstance(review_after_cycles, bool):
                    raise ValueError("review_after_cycles must be an integer >= 1.")
                review_cycles = int(review_after_cycles)
            except (TypeError, ValueError) as exc:
                raise ValueError("review_after_cycles must be an integer >= 1.") from exc
        else:
            review_cycles = review_after_cycles
        if review_cycles < 1:
            raise ValueError("review_after_cycles must be >= 1.")

        return {
            "title": clean_title,
            "heuristic": clean_heuristic,
            "domain": clean_domain,
            "falsifiable_hypothesis": clean_hyp,
            "evidence_refs": refs,
            "review_after_cycles": review_cycles,
        }

    def add_rule(
        self,
        *,
        title: str,
        heuristic: str,
        domain: str = "general",
        falsifiable_hypothesis: str = "",
        evidence_refs: Optional[Iterable[str]] = None,
        review_after_cycles: int = DEFAULT_REVIEW_AFTER_CYCLES,
        low_token_mode: bool = False,
        caller_agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._check_caller_isolation(caller_agent_id)
        validated = self._validate_rule_fields(
            title=title,
            heuristic=heuristic,
            domain=domain,
            falsifiable_hypothesis=falsifiable_hypothesis,
            evidence_refs=evidence_refs,
            review_after_cycles=review_after_cycles,
        )

        os.makedirs(self.agent_dir, exist_ok=True)
        with state_barrier(self.agent_dir), self._lock:
            state = self._load_unlocked()
            total_cap, _ = self._effective_caps(state, low_token_mode)
            current_bytes = _utf8_len(
                _render_playbook_from_data(state, low_token_mode=low_token_mode, enforce_cap=False)
            )

            now_iso = _utc_now_iso()
            rule = {
                "rule_id": self._next_rule_id(state["rules"]),
                "title": validated["title"],
                "heuristic": validated["heuristic"],
                "domain": validated["domain"],
                "falsifiable_hypothesis": validated["falsifiable_hypothesis"],
                "evidence_refs": validated["evidence_refs"],
                "review_after_cycles": validated["review_after_cycles"],
                "cycles_elapsed": 0,
                "status": "active",
                "created_at": now_iso,
                "updated_at": now_iso,
            }

            simulated = dict(state)
            simulated["rules"] = list(state["rules"]) + [rule]
            projected_bytes = _utf8_len(
                _render_playbook_from_data(simulated, low_token_mode=low_token_mode, enforce_cap=False)
            )
            if projected_bytes > total_cap:
                raise PlaybookBudgetError(
                    (
                        f"Playbook byte cap exceeded: current={current_bytes}B, "
                        f"projected={projected_bytes}B, cap={total_cap}B"
                        f"{' (low-token-mode)' if low_token_mode else ''}. "
                        "Compress or retire an existing rule before adding a new one."
                    ),
                    current_bytes=current_bytes,
                    projected_bytes=projected_bytes,
                    max_bytes=total_cap,
                    scope="playbook",
                )

            state["rules"].append(rule)
            self._save_unlocked(state)
            return dict(rule)

    def revise_rule(
        self,
        rule_id: str,
        *,
        title: Optional[str] = None,
        heuristic: Optional[str] = None,
        domain: Optional[str] = None,
        falsifiable_hypothesis: Optional[str] = None,
        evidence_refs: Optional[Iterable[str]] = None,
        review_after_cycles: Optional[int] = None,
        reset_review: bool = True,
        low_token_mode: bool = False,
        caller_agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._check_caller_isolation(caller_agent_id)
        target_id = str(rule_id or "").strip()
        if not target_id:
            raise ValueError("revise_rule requires a non-empty 'rule_id'.")

        os.makedirs(self.agent_dir, exist_ok=True)
        with state_barrier(self.agent_dir), self._lock:
            state = self._load_unlocked()
            idx = next(
                (i for i, r in enumerate(state["rules"]) if str(r.get("rule_id") or "") == target_id),
                None,
            )
            if idx is None:
                raise KeyError(f"Playbook rule '{target_id}' not found.")

            existing = dict(state["rules"][idx])
            if existing.get("status") == "retired":
                raise ValueError(f"Playbook rule '{target_id}' is retired and cannot be revised.")

            validated = self._validate_rule_fields(
                title=title if title is not None else existing.get("title", ""),
                heuristic=heuristic if heuristic is not None else existing.get("heuristic", ""),
                domain=domain if domain is not None else existing.get("domain", "general"),
                falsifiable_hypothesis=(
                    falsifiable_hypothesis
                    if falsifiable_hypothesis is not None
                    else existing.get("falsifiable_hypothesis", "")
                ),
                evidence_refs=(
                    evidence_refs
                    if evidence_refs is not None
                    else existing.get("evidence_refs", [])
                ),
                review_after_cycles=(
                    review_after_cycles
                    if review_after_cycles is not None
                    else int(existing.get("review_after_cycles") or DEFAULT_REVIEW_AFTER_CYCLES)
                ),
            )

            total_cap, _ = self._effective_caps(state, low_token_mode)
            current_bytes = _utf8_len(
                _render_playbook_from_data(state, low_token_mode=low_token_mode, enforce_cap=False)
            )

            updated = dict(existing)
            updated.update(validated)
            if reset_review:
                updated["status"] = "active"
                updated["cycles_elapsed"] = 0
            updated["updated_at"] = _utc_now_iso()

            simulated = dict(state)
            sim_rules = list(state["rules"])
            sim_rules[idx] = updated
            simulated["rules"] = sim_rules
            projected_bytes = _utf8_len(
                _render_playbook_from_data(simulated, low_token_mode=low_token_mode, enforce_cap=False)
            )
            if projected_bytes > total_cap:
                raise PlaybookBudgetError(
                    (
                        f"Playbook byte cap exceeded on revise '{target_id}': current={current_bytes}B, "
                        f"projected={projected_bytes}B, cap={total_cap}B"
                        f"{' (low-token-mode)' if low_token_mode else ''}. "
                        "Compress this rule or retire another rule first."
                    ),
                    current_bytes=current_bytes,
                    projected_bytes=projected_bytes,
                    max_bytes=total_cap,
                    scope="playbook",
                )

            state["rules"][idx] = updated
            self._save_unlocked(state)
            return dict(updated)

    def retire_rule(
        self,
        rule_id: str,
        *,
        reason: str = "",
        caller_agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._check_caller_isolation(caller_agent_id)
        target_id = str(rule_id or "").strip()
        if not target_id:
            raise ValueError("retire_rule requires a non-empty 'rule_id'.")

        os.makedirs(self.agent_dir, exist_ok=True)
        with state_barrier(self.agent_dir), self._lock:
            state = self._load_unlocked()
            idx = next(
                (i for i, r in enumerate(state["rules"]) if str(r.get("rule_id") or "") == target_id),
                None,
            )
            if idx is None:
                raise KeyError(f"Playbook rule '{target_id}' not found.")

            updated = dict(state["rules"][idx])
            updated["status"] = "retired"
            updated["updated_at"] = _utc_now_iso()
            clean_reason = _clean_single_line(reason)[:200]
            if clean_reason:
                updated["retired_reason"] = clean_reason
            state["rules"][idx] = updated
            self._save_unlocked(state)
            return dict(updated)

    def list_rules(
        self,
        *,
        include_retired: bool = False,
        status: Optional[str] = None,
        caller_agent_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        state = self.load(caller_agent_id=caller_agent_id)
        rules = state["rules"]
        if status is not None:
            st = str(status).strip().lower()
            return [dict(r) for r in rules if str(r.get("status") or "").lower() == st]
        if include_retired:
            return [dict(r) for r in rules]
        return [dict(r) for r in rules if str(r.get("status") or "").lower() != "retired"]

    def get_due_reviews(self, *, caller_agent_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.list_rules(status="under_review", caller_agent_id=caller_agent_id)

    # ------------------------------------------------------------------
    # Active Epistemic Blind Spots (Shadow Mirror Slot)
    # ------------------------------------------------------------------
    def record_blind_spot(
        self,
        falsifier_id: str,
        summary: str,
        *,
        source: str = "shadow_audit",
        low_token_mode: bool = False,
        caller_agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._check_caller_isolation(caller_agent_id)
        clean_fid = _clean_single_line(falsifier_id)[:64]
        if not clean_fid:
            raise ValueError("Blind spot 'falsifier_id' must be non-empty.")
        clean_summary = _clean_single_line(summary)
        if not clean_summary:
            raise ValueError("Blind spot 'summary' must be non-empty.")
        if len(clean_summary) > MAX_BLIND_SPOT_SUMMARY_CHARS:
            raise ValueError(
                f"Blind spot 'summary' exceeds {MAX_BLIND_SPOT_SUMMARY_CHARS} chars ({len(clean_summary)} chars)."
            )
        clean_source = _clean_single_line(source or "shadow_audit")[:48] or "shadow_audit"

        os.makedirs(self.agent_dir, exist_ok=True)
        with state_barrier(self.agent_dir), self._lock:
            state = self._load_unlocked()
            total_cap, bs_cap = self._effective_caps(state, low_token_mode)
            now_iso = _utc_now_iso()

            # Deduplicate active blind spots with identical (falsifier_id, summary)
            for spot in state["blind_spots"]:
                if (
                    str(spot.get("status") or "").lower() == "active"
                    and str(spot.get("falsifier_id") or "").strip().lower() == clean_fid.lower()
                    and _clean_single_line(spot.get("summary") or "").lower() == clean_summary.lower()
                ):
                    spot["updated_at"] = now_iso
                    self._save_unlocked(state)
                    return dict(spot)

            # Evict oldest resolved blind spots beyond cap to keep file lean
            active_spots = [s for s in state["blind_spots"] if str(s.get("status") or "").lower() == "active"]
            resolved_spots = [s for s in state["blind_spots"] if str(s.get("status") or "").lower() != "active"]
            if len(resolved_spots) > MAX_RETAINED_RESOLVED_BLIND_SPOTS:
                resolved_spots = resolved_spots[-MAX_RETAINED_RESOLVED_BLIND_SPOTS:]

            new_spot = {
                "id": self._next_blind_spot_id(state["blind_spots"]),
                "falsifier_id": clean_fid,
                "summary": clean_summary,
                "source": clean_source,
                "created_at": now_iso,
                "status": "active",
            }

            current_bs_bytes = _utf8_len(
                _render_blind_spots_from_data(state, low_token_mode=low_token_mode, enforce_cap=False)
            )
            current_total_bytes = _utf8_len(
                _render_playbook_from_data(state, low_token_mode=low_token_mode, enforce_cap=False)
            )

            simulated = dict(state)
            simulated["blind_spots"] = active_spots + resolved_spots + [new_spot]
            projected_bs_bytes = _utf8_len(
                _render_blind_spots_from_data(simulated, low_token_mode=low_token_mode, enforce_cap=False)
            )
            if projected_bs_bytes > bs_cap:
                raise PlaybookBudgetError(
                    (
                        f"Active Epistemic Blind Spots sub-budget exceeded: current={current_bs_bytes}B, "
                        f"projected={projected_bs_bytes}B, cap={bs_cap}B"
                        f"{' (low-token-mode)' if low_token_mode else ''}. "
                        "Resolve an existing blind spot before adding a new one."
                    ),
                    current_bytes=current_bs_bytes,
                    projected_bytes=projected_bs_bytes,
                    max_bytes=bs_cap,
                    scope="blind_spots",
                )

            projected_total_bytes = _utf8_len(
                _render_playbook_from_data(simulated, low_token_mode=low_token_mode, enforce_cap=False)
            )
            if projected_total_bytes > total_cap:
                raise PlaybookBudgetError(
                    (
                        f"Playbook total byte cap exceeded by blind spot: current={current_total_bytes}B, "
                        f"projected={projected_total_bytes}B, cap={total_cap}B"
                        f"{' (low-token-mode)' if low_token_mode else ''}. "
                        "Compress or retire an existing rule or resolve a blind spot first."
                    ),
                    current_bytes=current_total_bytes,
                    projected_bytes=projected_total_bytes,
                    max_bytes=total_cap,
                    scope="playbook",
                )

            state["blind_spots"] = active_spots + resolved_spots + [new_spot]
            self._save_unlocked(state)
            return dict(new_spot)

    def resolve_blind_spot(
        self,
        blind_spot_id: str,
        *,
        resolution_note: str = "",
        caller_agent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._check_caller_isolation(caller_agent_id)
        target_id = str(blind_spot_id or "").strip()
        if not target_id:
            raise ValueError("resolve_blind_spot requires a non-empty 'blind_spot_id'.")

        os.makedirs(self.agent_dir, exist_ok=True)
        with state_barrier(self.agent_dir), self._lock:
            state = self._load_unlocked()
            idx = next(
                (i for i, b in enumerate(state["blind_spots"]) if str(b.get("id") or "") == target_id),
                None,
            )
            if idx is None:
                raise KeyError(f"Blind spot '{target_id}' not found.")

            updated = dict(state["blind_spots"][idx])
            updated["status"] = "resolved"
            updated["resolved_at"] = _utc_now_iso()
            clean_note = _clean_single_line(resolution_note)[:200]
            if clean_note:
                updated["resolution_note"] = clean_note
            state["blind_spots"][idx] = updated
            self._save_unlocked(state)
            return dict(updated)

    def list_blind_spots(
        self,
        *,
        include_resolved: bool = False,
        caller_agent_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        state = self.load(caller_agent_id=caller_agent_id)
        if include_resolved:
            return [dict(b) for b in state["blind_spots"]]
        return [dict(b) for b in state["blind_spots"] if str(b.get("status") or "").lower() == "active"]

    def record_blind_spots_from_shadow_audit(
        self,
        audit_result: Mapping[str, Any],
        *,
        min_severity: str = "high",
        low_token_mode: bool = False,
        caller_agent_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Optional helper feeding high-severity Step 11 Shadow Mirror hits into Active Blind Spots.

        Never mutates Layer 0 identity (`identity.txt` / `soul_jar.json`) and softly stops
        if the 400-byte blind-spot sub-budget or 2048-byte total cap is full.
        """
        if not isinstance(audit_result, Mapping) or audit_result.get("skipped_reason"):
            return []
        sev_rank = {"low": 1, "medium": 2, "high": 3}
        min_rank = sev_rank.get(str(min_severity or "high").strip().lower(), 3)

        findings = audit_result.get("findings")
        if not isinstance(findings, list):
            return []

        added: List[Dict[str, Any]] = []
        for item in findings:
            if not isinstance(item, Mapping):
                continue
            sev = str(item.get("severity") or "low").strip().lower()
            if sev_rank.get(sev, 0) < min_rank:
                continue
            fid = str(item.get("falsifier_id") or "shadow_audit").strip()
            raw_summary = str(item.get("summary") or item.get("pattern") or fid).strip()
            clean_sum = _clean_single_line(raw_summary)
            if len(clean_sum) > MAX_BLIND_SPOT_SUMMARY_CHARS:
                clean_sum = clean_sum[: MAX_BLIND_SPOT_SUMMARY_CHARS - 3].rstrip() + "..."
            try:
                rec = self.record_blind_spot(
                    fid,
                    clean_sum,
                    source="shadow_audit",
                    low_token_mode=low_token_mode,
                    caller_agent_id=caller_agent_id,
                )
                added.append(rec)
            except PlaybookBudgetError:
                break
            except Exception as exc:
                logger.debug(f"Shadow audit blind-spot ingest skipped: {exc}")
        return added

    # ------------------------------------------------------------------
    # Sleep Cycle Advancement
    # ------------------------------------------------------------------
    def advance_sleep_cycle(self, *, caller_agent_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Increments `cycles_elapsed` on all active rules; marks due rules `under_review`.

        Returns the list of all rules currently in `status == "under_review"`.
        """
        self._check_caller_isolation(caller_agent_id)
        os.makedirs(self.agent_dir, exist_ok=True)
        with state_barrier(self.agent_dir), self._lock:
            state = self._load_unlocked()
            changed = False
            now_iso = _utc_now_iso()
            for rule in state["rules"]:
                if str(rule.get("status") or "").lower() == "active":
                    elapsed = max(0, int(rule.get("cycles_elapsed") or 0)) + 1
                    review_after = max(1, int(rule.get("review_after_cycles") or DEFAULT_REVIEW_AFTER_CYCLES))
                    rule["cycles_elapsed"] = elapsed
                    rule["updated_at"] = now_iso
                    if elapsed >= review_after:
                        rule["status"] = "under_review"
                    changed = True
            if changed:
                self._save_unlocked(state)
            return [
                dict(r)
                for r in state["rules"]
                if str(r.get("status") or "").lower() == "under_review"
            ]
