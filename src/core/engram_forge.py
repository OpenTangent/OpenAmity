"""Step 15 — RSI Loop 3: Agent Engram Forge (Tier 2 Authoring & Peer Sharing).

Provides autonomous, cooperative-fault-isolated authoring, static AST/capability
verification, isolated loopback-guarded pytest gating, atomic activation with
deferred mid-turn hot-reload, rollback, and privacy-gated local peer `.oap`
export/inspection/adoption for Tier 2 Agent-Private Engrams (Pillars 2 & 7 ONLY).

Honest Threat Model:
    CPython AST scanning, isolated subprocess pytest gating, and runtime timeouts
    provide strong *cooperative-fault isolation* against accidental bugs in an
    agent's self-authored Tier 2 Engrams — NOT adversarial sandboxing. Therefore:
      1. Pillar 5 (`gui`) and core/worker/voice/media/preset pillars are forbidden
         in Tier 2 Forge in v0.4.x (strictly Pillars 2 `tools` & 7 `cognitive_organs`).
      2. Capability monotonicity is enforced: declared & statically imported
         capabilities can never exceed the host agent's capability ceiling.
      3. Cross-agent `.oap` adoption from `engram_commons/` ALWAYS requires
         explicit human confirmation (`human_confirmed=True`).
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import uuid
import zipfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from config import paths
from core.cerebrum import (
    EngramFacade,
    Tool,
    _instantiate_tool_for_tier,
)
from core.cognitive_organ import (
    CONTEMPLATE_TIMEOUT_MS,
    DEFAULT_INTERACTIVE_TIMEOUT_MS,
    MIN_TIMEOUT_MS,
    VALID_LOW_TOKEN_BEHAVIORS,
    CognitiveOrgan,
    CognitivePlaybookProvider,
    ConsolidationBeat,
    DeliberationProtocol,
    InteroceptionProvider,
    MemoryLens,
    OrganContext,
    OrganOutput,
    OrganRuntime,
)
from core.cultural_commons import (
    assert_s2_s3_privacy_clean,
    wrap_untrusted_peer_artifact,
)
from core.engram_manager import (
    EngramCapabilityError,
    EngramError,
    EngramGovernanceError,
    EngramManager,
    ResolvedEngram,
    _copy_engram_tree,
    _load_symbol_under_prefix,
    _tier_name,
)
from core.file_utils import atomic_json_write
from core.oap_archive import (
    OapValidationError,
    _is_native_binary_path,
    build_default_manifest,
    compute_file_sha256,
    inspect_oap_archive,
    is_valid_engram_id,
    pack_oap_archive,
    parse_semver,
    unpack_oap_archive,
    validate_manifest_dict,
    verify_oap_archive,
)
from core.prompt_context import (
    MEMORY_BEGIN,
    MEMORY_END,
    inject_organ_fragments_into_memory_block,
    split_system_prompt_for_caching,
)
from core.runtime_governance import (
    ALL_CAPABILITIES,
    EngramTier,
    RuntimeGovernanceGuard,
    SLEEP_EXEMPT_ALLOWED_CAPABILITIES,
)

logger = logging.getLogger("core.engram_forge")

FORGE_ALLOWED_PILLARS: frozenset[str] = frozenset({"tools", "cognitive_organs"})
FORGE_DISALLOWED_PILLARS: frozenset[str] = frozenset(
    {"cognitive_workers", "voice_workers", "media_workers", "gui", "agents"}
)
FORGE_KINDS: tuple[str, ...] = (
    "tool",
    "interoception",
    "memory_lens",
    "consolidation_beat",
    "deliberation",
    "playbook",
)

FORGE_VERIFICATION_FILE = ".forge_verification.json"
DEFAULT_TEST_TIMEOUT_SEC = 45
DEFAULT_FAULT_QUARANTINE_THRESHOLD = 3

_TREE_HASH_IGNORED_DIRS: frozenset[str] = frozenset(
    {"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".cache"}
)
_TREE_HASH_IGNORED_FILES: frozenset[str] = frozenset(
    {FORGE_VERIFICATION_FILE, "CHECKSUMS.sha256", ".DS_Store"}
)
_TREE_HASH_IGNORED_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo")

# Static AST gate policy tables
FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "ctypes",
        "cffi",
        "pty",
        "fcntl",
        "resource",
        "signal",
        "gc",
        "importlib",
        "importlib.machinery",
        "core.runtime_governance",
        "core.engram_manager",
        "core.orchestrator",
        "core.backup_manager",
        "core.engram_forge",
        "src.core.runtime_governance",
        "src.core.engram_manager",
        "src.core.orchestrator",
        "src.core.backup_manager",
        "src.core.engram_forge",
    }
)

NETWORK_GATED_IMPORTS: frozenset[str] = frozenset(
    {
        "socket",
        "urllib",
        "urllib3",
        "requests",
        "httpx",
        "aiohttp",
        "http.client",
        "ftplib",
        "smtplib",
        "imaplib",
    }
)

SUBPROCESS_GATED_IMPORTS: frozenset[str] = frozenset(
    {
        "subprocess",
        "multiprocessing",
    }
)

_FORBIDDEN_OS_FUNCS: frozenset[str] = frozenset(
    {
        "fork",
        "forkpty",
        "system",
        "popen",
        "kill",
        "killpg",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
    }
)

_FORBIDDEN_BUILTINS: frozenset[str] = frozenset({"eval", "exec", "compile", "__import__"})
_SYS_MODULES_MUTATORS: frozenset[str] = frozenset({"pop", "popitem", "clear", "update", "setdefault"})

_KV_CACHE_FORBIDDEN_REFS: frozenset[str] = frozenset(
    {
        "build_system_prompt",
        "WORKER_STATIC_INSTRUCTIONS",
        "update_system_instruction",
        "static_prefix",
        "agent_manual.md",
    }
)

_SIBLING_AGENT_PATH_RE = re.compile(r"(?:^|[/\\])agents[/\\]([A-Za-z0-9_.+-]+)")
_CORE_PATH_RE = re.compile(r"(?:/app/src(?:/|$)|(?:^|[/\\])src[/\\]core(?:[/\\]|$))")
_SENSITIVE_STATE_FILE_RE = re.compile(r"(?i)\b(?:soul_jar|mirrors)\.json\b")

_API_KEY_ENV_PATTERNS: tuple[str, ...] = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "OAUTH",
)

_DEFAULT_KIND_CAPABILITIES: Dict[str, List[str]] = {
    "tool": ["memory_read"],
    "interoception": ["memory_read", "interoception"],
    "memory_lens": ["memory_read"],
    "consolidation_beat": ["memory_read"],
    "deliberation": ["memory_read", "deliberation"],
    "playbook": ["memory_read"],
}


class ForgeError(EngramError):
    """Base error raised by EngramForge operations."""


class ForgeVerificationError(ForgeError):
    """Raised when activation or export is attempted without a fresh passing verification receipt."""


def _camel_case(slug: str) -> str:
    parts = [p for p in str(slug or "").replace("-", "_").split("_") if p]
    return "".join(p.capitalize() for p in parts) or "CustomEngram"


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _repo_src_dir() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _select_python_executable() -> str:
    venv_py = os.path.join(_repo_root(), ".venv", "bin", "python")
    if os.path.isfile(venv_py) and os.access(venv_py, os.X_OK):
        return venv_py
    return sys.executable


def _resolve_safe_staged_path(staged_dir: str, rel_path: str) -> str:
    """Validates and resolves `rel_path` strictly inside `staged_dir` without symlink escape."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Relative file path must be a non-empty string.")
    if "\x00" in rel_path:
        raise ValueError(f"NUL byte forbidden in staged path: {rel_path!r}")
    if "\\" in rel_path:
        raise ValueError(f"Backslash forbidden in staged path: {rel_path!r}")
    if rel_path.startswith("/") or os.path.isabs(rel_path):
        raise ValueError(f"Absolute path forbidden in staged workspace: {rel_path!r}")

    parts = rel_path.split("/")
    if ":" in parts[0]:
        raise ValueError(f"Drive-qualified path forbidden in staged workspace: {rel_path!r}")
    for part in parts:
        if part in ("", ".", ".."):
            raise ValueError(f"Path traversal or empty segment forbidden: {rel_path!r}")

    abs_root = os.path.abspath(staged_dir)
    if os.path.islink(abs_root):
        raise PermissionError(f"Staging directory cannot be a symlink: {staged_dir}")
    real_root = os.path.realpath(abs_root)

    # Walk each path component to catch intermediate symlinks before realpath
    curr = abs_root
    for part in parts:
        curr = os.path.join(curr, part)
        if os.path.islink(curr):
            raise PermissionError(f"Symlink component forbidden inside staged tree: {rel_path!r}")

    real_target = os.path.realpath(curr)
    if not real_target.startswith(real_root + os.sep):
        raise PermissionError(f"Path escapes staging sandbox: {rel_path!r}")
    return real_target


def compute_engram_tree_sha256(root_dir: str) -> str:
    """Computes a deterministic SHA-256 digest over all non-transient files in an Engram tree."""
    abs_root = os.path.abspath(root_dir)
    if not os.path.isdir(abs_root):
        raise FileNotFoundError(f"Engram directory does not exist: {root_dir}")
    if os.path.islink(abs_root):
        raise PermissionError(f"Engram directory cannot be a symlink: {root_dir}")

    entries: List[Tuple[str, str]] = []
    for root, dirs, files in os.walk(abs_root, followlinks=False):
        kept_dirs: List[str] = []
        for d in sorted(dirs):
            if d in _TREE_HASH_IGNORED_DIRS or d.startswith((".staging_", ".rollback_")):
                continue
            full_d = os.path.join(root, d)
            if os.path.islink(full_d):
                raise PermissionError(f"Symlink directory forbidden inside Engram tree: {full_d}")
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fname in sorted(files):
            if fname in _TREE_HASH_IGNORED_FILES or fname.endswith(_TREE_HASH_IGNORED_SUFFIXES):
                continue
            full_f = os.path.join(root, fname)
            if os.path.islink(full_f):
                raise PermissionError(f"Symlink file forbidden inside Engram tree: {full_f}")
            st = os.lstat(full_f)
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(f"Non-regular file forbidden inside Engram tree: {full_f}")
            rel_posix = os.path.relpath(full_f, abs_root).replace(os.sep, "/")
            entries.append((rel_posix, full_f))

    entries.sort(key=lambda pair: pair[0])
    outer = hashlib.sha256()
    for rel_posix, full_f in entries:
        file_sha = compute_file_sha256(full_f)
        outer.update(f"{file_sha}  {rel_posix}\n".encode("utf-8"))
    return outer.hexdigest()


def _atomic_text_write(file_path: str, content: str) -> None:
    parent = os.path.dirname(os.path.abspath(file_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{file_path}.tmp_{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, file_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _extract_declared_capabilities(manifest: Mapping[str, Any]) -> Tuple[List[str], List[str]]:
    """Extracts and validates union of `required_capabilities` and optional `declared_capabilities`."""
    errors: List[str] = []
    caps: List[str] = []
    seen: Set[str] = set()

    for key in ("required_capabilities", "declared_capabilities"):
        if key not in manifest or manifest[key] is None:
            continue
        raw = manifest[key]
        if not isinstance(raw, list):
            errors.append(f"manifest.{key} must be a list of capability strings")
            continue
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                errors.append(f"Invalid capability entry in manifest.{key}: {item!r}")
                continue
            c = item.strip()
            if c not in ALL_CAPABILITIES:
                errors.append(f"Unknown capability '{c}' in manifest.{key}")
                continue
            if c not in seen:
                seen.add(c)
                caps.append(c)
    return sorted(caps), errors


def _extract_active_pillars(manifest: Mapping[str, Any]) -> Tuple[List[str], List[str]]:
    """Returns `(active_pillars, errors)` enforcing strictly Pillars 2 & 7 for Tier 2 Forge."""
    errors: List[str] = []
    active: List[str] = []

    raw_single = manifest.get("pillar")
    if raw_single is not None:
        if not isinstance(raw_single, str) or not raw_single.strip():
            errors.append(f"manifest.pillar must be a non-empty string, got {raw_single!r}")
        elif raw_single.strip() not in FORGE_ALLOWED_PILLARS:
            errors.append(
                f"Disallowed pillar '{raw_single.strip()}': Tier 2 Forge only permits "
                f"{sorted(FORGE_ALLOWED_PILLARS)}."
            )

    pillars = manifest.get("pillars")
    if isinstance(pillars, Mapping):
        for p_name, eps in pillars.items():
            if eps:
                if p_name not in FORGE_ALLOWED_PILLARS:
                    errors.append(
                        f"Disallowed pillar '{p_name}' in manifest.pillars: Tier 2 Forge strictly "
                        f"permits {sorted(FORGE_ALLOWED_PILLARS)} (Pillar 5 gui and workers/voice/media/presets are excluded)."
                    )
                else:
                    active.append(p_name)

    if not active:
        errors.append(
            "Manifest must declare at least one entrypoint in 'tools' or 'cognitive_organs'."
        )
    return sorted(active), errors


def _matches_module_prefix(module_name: str, target_set: frozenset[str]) -> Optional[str]:
    clean = str(module_name or "").strip()
    if not clean:
        return None
    for forbidden in target_set:
        if clean == forbidden or clean.startswith(forbidden + "."):
            return forbidden
    return None


def _is_sys_modules_expr(node: ast.AST, sys_aliases: Set[str], modules_aliases: Set[str]) -> bool:
    if isinstance(node, ast.Name) and node.id in modules_aliases:
        return True
    if (
        isinstance(node, ast.Attribute)
        and node.attr == "modules"
        and isinstance(node.value, ast.Name)
        and node.value.id in sys_aliases
    ):
        return True
    return False


# ---------------------------------------------------------------------------
# Pre-Built Framework Contract Test Helpers (Shared by Scaffold & TestRunner)
# ---------------------------------------------------------------------------

def _build_contract_organ_runtime(
    *,
    agent_id: str,
    engram_id: str,
    granted_capabilities: Iterable[str],
    write_calls: List[str],
) -> OrganRuntime:
    """Creates a clean, read-safe OrganRuntime with write tripwires for contract checks."""

    def _record_write(name: str):
        def _fn(*args: Any, **kwargs: Any) -> Any:
            write_calls.append(name)
            return None

        return _fn

    handlers: Dict[str, Any] = {
        "get_setting": lambda key, default=None: default,
        "is_paused": lambda: False,
        "is_sleep_cycle": lambda: False,
        "search_memory": lambda query, **kwargs: [],
        "recall_memory": lambda **kwargs: "",
        "get_memory": lambda drawer_id, **kwargs: None,
        "get_memory_status": lambda: {"total_memories": 0},
        "get_mirrors": lambda: {},
        "get_short_term_memories": lambda: [],
        "get_graph_status": lambda: {"nodes": 0, "edges": 0},
        "get_last_decay_delta": lambda: None,
        "get_open_contradictions_count": lambda: 0,
        "get_graph_tensions": lambda limit=10: {"open_contradictions": [], "superseded": []},
        "get_last_dialectical_diagnostics": lambda: {},
        "get_trajectory_snapshot": lambda: {},
        "get_perception_snapshot": lambda: {},
        "get_perception_trace": lambda turn_offset=0, include_near_misses=True: None,
        "record_perception_trace": lambda data: dict(data),
        "update_latest_perception_trace": lambda upd: dict(upd),
        "get_post_turn_perception_updates": lambda: {},
        "get_inquiry_telemetry_summary": lambda stalled_days_or_cycles=7: {},
        "get_active_inquiry_anchors": lambda limit=5: [],
        "list_inquiries": lambda **kwargs: [],
        "inspect_inquiry": lambda inquiry_id: None,
        "active_inference_read": lambda op, **kwargs: [],
        "get_active_turn_interlocutors": lambda: [],
        "get_active_inference_telemetry_summary": lambda: {},
        "add_memory": _record_write("add_memory"),
        "add_short_term": _record_write("add_short_term"),
        "update_mirror": _record_write("update_mirror"),
        "mark_inquiry_surfaced": _record_write("mark_inquiry_surfaced"),
        "sync_inquiry_setpoints": _record_write("sync_inquiry_setpoints"),
        "active_inference_write": _record_write("active_inference_write"),
        "get_fatigue": lambda: 0.15,
        "get_somatic_state": lambda: {"fatigue": 0.15},
        "get_somatic_token_snapshot": lambda: {
            "session_fatigue_tokens": 1000,
            "token_usage_limit": 400000,
            "fatigue": 0.0025,
        },
        "get_sleep_cycle_snapshot": lambda: {"pressure": 0.1, "drowsy": False},
        "get_burn_velocity": lambda: 0.0,
        "get_duplicate_command_count": lambda: 0,
        "get_relational_cadence": lambda: {"solitary_pulse_streak": 0},
        "get_instrument_health_snapshot": lambda: {"sync_errors": 0, "anomalies": []},
        "get_substrate_info": lambda: None,
        "get_telemetry_summary": lambda: {},
        "record_telemetry_metric": lambda org_id, hook_name, metrics: None,
        "request_effort_override": lambda depth: depth,
        "read_manual": lambda topic="": "",
        "run_shadow_audit": lambda **kwargs: {},
        "convene_council": lambda **kwargs: {},
        "get_council_dissents": lambda: [],
        "record_deliberation_event": lambda **kwargs: None,
        "get_pending_salon_turns": lambda: [],
        "render_playbook": lambda **kwargs: "",
        "get_playbook_due_reviews": lambda: [],
        "record_playbook_blind_spot": _record_write("record_playbook_blind_spot"),
        "schedule_pulse": _record_write("schedule_pulse"),
        "view_agenda": lambda: [],
        "get_agent_data_dir": lambda: tempfile.gettempdir(),
        "get_secret": lambda key: None,
    }
    return OrganRuntime(
        agent_id=agent_id,
        engram_id=engram_id,
        tier=EngramTier.AGENT_PRIVATE,
        granted_capabilities=granted_capabilities,
        handlers=handlers,
    )


def _build_contract_engram_facade(
    *,
    agent_id: str,
    granted_capabilities: Iterable[str],
) -> EngramFacade:
    handlers: Dict[str, Any] = {
        "get_setting": lambda key, default=None: default,
        "is_paused": lambda: False,
        "is_sleep_cycle": lambda: False,
        "search_memory": lambda query, **kwargs: [],
        "recall_memory": lambda **kwargs: "",
        "get_memory": lambda drawer_id, **kwargs: None,
        "get_memory_status": lambda: {"total_memories": 0},
        "get_mirrors": lambda: {},
        "get_short_term_memories": lambda: [],
        "add_memory": lambda content, **kwargs: "contract_drawer_id",
        "add_short_term": lambda content, **kwargs: "contract_stm_id",
        "update_mirror": lambda perspective, **kwargs: True,
        "get_fatigue": lambda: 0.10,
        "get_somatic_state": lambda: {"fatigue": 0.10},
        "get_substrate_info": lambda: None,
        "request_effort_override": lambda depth: depth,
        "read_manual": lambda topic="": "",
        "schedule_pulse": lambda title, context, scheduled_time=None, recurrence="none": "pulse_1",
        "view_agenda": lambda: [],
        "get_agent_data_dir": lambda: tempfile.gettempdir(),
        "get_secret": lambda key: None,
    }
    return EngramFacade(
        agent_id=agent_id,
        tier=EngramTier.AGENT_PRIVATE,
        granted_capabilities=granted_capabilities,
        handlers=handlers,
    )


def _assert_kv_cache_safe_fragment(fragment: str, label: str) -> None:
    if not fragment:
        return
    if MEMORY_BEGIN in fragment or MEMORY_END in fragment:
        raise AssertionError(
            f"{label} returned prompt delimiter tokens ({MEMORY_BEGIN}/{MEMORY_END}), "
            "violating KV-cache dynamic slot isolation."
        )
    static_part = "Static Core Identity\nCore Values:\n- Honesty\n\n"
    base_prompt = f"{static_part}{MEMORY_BEGIN}\nDynamic Base\n{MEMORY_END}"
    base_static, _ = split_system_prompt_for_caching(base_prompt)
    injected, _ = inject_organ_fragments_into_memory_block(
        base_prompt,
        interoception_fragments=[fragment],
    )
    after_static, _ = split_system_prompt_for_caching(injected)
    if hashlib.sha256(base_static.encode("utf-8")).hexdigest() != hashlib.sha256(
        after_static.encode("utf-8")
    ).hexdigest():
        raise AssertionError(f"{label} mutated static prompt prefix SHA-256.")


def run_engram_contract_checks(
    engram_dir: str | Path,
    *,
    agent_id: str = "contract_test_agent",
) -> Dict[str, Any]:
    """Pre-built framework contract test helper for Tier 2 Pillar 2 & Pillar 7 Engrams.

    Verifies:
      - Manifest v1 validity, `trust_tier == "agent_private"`, `system_protected is False`,
        and strictly allowed pillars (`tools` / `cognitive_organs`).
      - Clean isolated entrypoint import with zero `sys.modules` leakage.
      - Pillar 2 `Tool`: no raw orchestrator retained, `EngramFacade` binding via `on_load()`,
        valid `get_tool_declarations()`, Tier 2 `sleep_exempt` capability constraint, clean `on_unload()`.
      - Pillar 7 `CognitiveOrgan`: valid `low_token_behavior` and `timeout_ms`, `OrganRuntime`
        binding via `on_mount()`, subtype hook return types & timeout compliance, non-mutating
        `MemoryLens.pre_turn_prime` invariant, KV-cache static-prefix invariance, clean `on_unmount()`.
    """
    abs_dir = os.path.abspath(str(engram_dir))
    manifest_path = os.path.join(abs_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise AssertionError(f"Missing manifest.json in {abs_dir}")

    with open(manifest_path, "r", encoding="utf-8") as mf:
        manifest = json.load(mf)

    ok_manifest, m_errs = validate_manifest_dict(manifest)
    if not ok_manifest:
        raise AssertionError(f"Invalid manifest.json: {'; '.join(m_errs)}")
    if bool(manifest.get("system_protected", False)):
        raise AssertionError("Tier 2 Engram manifest cannot set system_protected=True.")
    if manifest.get("trust_tier") != "agent_private":
        raise AssertionError(
            f"Tier 2 Engram manifest must set trust_tier='agent_private', got {manifest.get('trust_tier')!r}."
        )

    active_pillars, pillar_errs = _extract_active_pillars(manifest)
    if pillar_errs:
        raise AssertionError("; ".join(pillar_errs))

    declared_caps, cap_errs = _extract_declared_capabilities(manifest)
    if cap_errs:
        raise AssertionError("; ".join(cap_errs))

    engram_id = manifest["engram_id"]
    prefix = f"_oa_contract_{uuid.uuid4().hex}"
    checked_tools: List[str] = []
    checked_organs: List[str] = []

    try:
        pillars = manifest.get("pillars", {})

        # Pillar 2 Tools contracts
        for ep in pillars.get("tools", []):
            tool_cls = _load_symbol_under_prefix(abs_dir, prefix, ep)
            if not (isinstance(tool_cls, type) and issubclass(tool_cls, Tool) and tool_cls is not Tool):
                raise AssertionError(f"Tool entrypoint '{ep}' must be a Tool subclass.")

            inst = _instantiate_tool_for_tier(tool_cls, EngramTier.AGENT_PRIVATE, None)
            if inst.orchestrator is not None:
                raise AssertionError(f"Tier 2 Tool '{ep}' must never retain a raw orchestrator.")

            class_caps = tuple(getattr(tool_cls, "required_capabilities", ()) or ())
            extra_caps = set(class_caps) - set(declared_caps)
            if extra_caps:
                raise AssertionError(
                    f"Tool '{ep}' class required_capabilities {sorted(extra_caps)} "
                    "are not declared in manifest.json."
                )

            if getattr(tool_cls, "sleep_exempt", False) or getattr(tool_cls, "sleep_exempt_commands", ()):
                if str(getattr(tool_cls, "name", "")).strip().lower() == "speaker":
                    raise AssertionError("Tier 2 Tool cannot declare sleep_exempt on Speaker.")
                disallowed_sleep = sorted(set(declared_caps) - SLEEP_EXEMPT_ALLOWED_CAPABILITIES)
                if disallowed_sleep:
                    raise AssertionError(
                        f"Tier 2 sleep_exempt Tool '{ep}' declares disallowed capabilities: {disallowed_sleep}"
                    )

            facade = _build_contract_engram_facade(
                agent_id=agent_id,
                granted_capabilities=declared_caps,
            )
            inst.on_load(facade)
            if inst.facade is not facade:
                raise AssertionError(f"Tool '{ep}' on_load(facade) must bind self.facade.")

            decls = inst.get_tool_declarations()
            if not isinstance(decls, list):
                raise AssertionError(f"Tool '{ep}' get_tool_declarations() must return a list.")
            for d in decls:
                if not isinstance(d, dict) or not d.get("name"):
                    raise AssertionError(f"Tool '{ep}' returned malformed declaration: {d!r}")

            inst.on_unload()
            checked_tools.append(ep)

        # Pillar 7 CognitiveOrgans contracts
        for ep in pillars.get("cognitive_organs", []):
            organ_cls = _load_symbol_under_prefix(abs_dir, prefix, ep)
            if not (
                isinstance(organ_cls, type)
                and issubclass(organ_cls, CognitiveOrgan)
                and organ_cls is not CognitiveOrgan
            ):
                raise AssertionError(f"Organ entrypoint '{ep}' must be a CognitiveOrgan subclass.")

            organ = organ_cls()
            ltb = str(getattr(organ, "low_token_behavior", "compact") or "compact").strip().lower()
            if ltb not in VALID_LOW_TOKEN_BEHAVIORS:
                raise AssertionError(
                    f"Organ '{ep}' has invalid low_token_behavior={ltb!r}; expected {sorted(VALID_LOW_TOKEN_BEHAVIORS)}."
                )

            timeout_ms = getattr(organ, "timeout_ms", DEFAULT_INTERACTIVE_TIMEOUT_MS)
            if not isinstance(timeout_ms, int) or isinstance(timeout_ms, bool):
                raise AssertionError(f"Organ '{ep}' timeout_ms must be an int, got {timeout_ms!r}.")
            if timeout_ms < MIN_TIMEOUT_MS or timeout_ms > CONTEMPLATE_TIMEOUT_MS:
                raise AssertionError(
                    f"Organ '{ep}' timeout_ms={timeout_ms} out of bounds [{MIN_TIMEOUT_MS}, {CONTEMPLATE_TIMEOUT_MS}]."
                )

            organ_caps = tuple(getattr(organ, "required_capabilities", ()) or ())
            extra_caps = set(organ_caps) - set(declared_caps)
            if extra_caps:
                raise AssertionError(
                    f"Organ '{ep}' required_capabilities {sorted(extra_caps)} are not declared in manifest.json."
                )

            write_calls: List[str] = []
            runtime = _build_contract_organ_runtime(
                agent_id=agent_id,
                engram_id=engram_id,
                granted_capabilities=declared_caps,
                write_calls=write_calls,
            )
            organ.on_mount(runtime)
            if organ.runtime is not runtime:
                raise AssertionError(f"Organ '{ep}' on_mount(runtime) must bind self.runtime.")

            ctx_wake = OrganContext(
                agent_id=agent_id,
                turn_kind="wake_up",
                fatigue_ratio=0.15,
                low_token_mode=False,
            )
            ctx_user = OrganContext(
                agent_id=agent_id,
                turn_kind="user",
                fatigue_ratio=0.15,
                low_token_mode=False,
            )
            ctx_low = OrganContext(
                agent_id=agent_id,
                turn_kind="user",
                fatigue_ratio=0.15,
                low_token_mode=True,
            )

            t0 = time.monotonic()
            if isinstance(organ, InteroceptionProvider):
                sigs = organ.sample_signals(ctx_wake)
                if not isinstance(sigs, dict):
                    raise AssertionError(f"InteroceptionProvider '{ep}'.sample_signals must return dict.")
                full_str = organ.render_wake_summary(sigs, False)
                compact_str = organ.render_wake_summary(sigs, True)
                if not isinstance(full_str, str) or not isinstance(compact_str, str):
                    raise AssertionError(f"InteroceptionProvider '{ep}'.render_wake_summary must return str.")
                _assert_kv_cache_safe_fragment(full_str, f"{ep}.render_wake_summary(full)")
                _assert_kv_cache_safe_fragment(compact_str, f"{ep}.render_wake_summary(compact)")

            if isinstance(organ, MemoryLens):
                write_calls.clear()
                prime_res = organ.pre_turn_prime(ctx_user, "contract verification probe")
                if write_calls:
                    raise AssertionError(
                        f"MemoryLens '{ep}'.pre_turn_prime violated non-mutating invariant "
                        f"(invoked write helpers: {write_calls})."
                    )
                if not isinstance(prime_res, (OrganOutput, str)):
                    raise AssertionError(
                        f"MemoryLens '{ep}'.pre_turn_prime must return OrganOutput or str."
                    )
                if isinstance(prime_res, OrganOutput):
                    _assert_kv_cache_safe_fragment(
                        prime_res.wake_fragment, f"{ep}.pre_turn_prime.wake_fragment"
                    )
                # Verify low-token mode call succeeds cleanly
                organ.pre_turn_prime(ctx_low, "low token probe")
                trace_res = organ.on_post_turn_trace(ctx_user)
                if trace_res is not None and not isinstance(trace_res, (OrganOutput, dict)):
                    raise AssertionError(
                        f"MemoryLens '{ep}'.on_post_turn_trace must return None, OrganOutput, or dict."
                    )

            if isinstance(organ, ConsolidationBeat):
                ctx_sleep = OrganContext(
                    agent_id=agent_id,
                    turn_kind="sleep",
                    fatigue_ratio=0.50,
                    low_token_mode=False,
                )
                sr = organ.should_run(ctx_sleep)
                if not isinstance(sr, bool):
                    raise AssertionError(f"ConsolidationBeat '{ep}'.should_run must return bool.")
                bp = organ.build_beat_prompt(ctx_sleep)
                if not isinstance(bp, str):
                    raise AssertionError(f"ConsolidationBeat '{ep}'.build_beat_prompt must return str.")
                organ.on_beat_complete(ctx_sleep, "contract check summary")

            if isinstance(organ, DeliberationProtocol):
                ctx_delib = OrganContext(
                    agent_id=agent_id,
                    turn_kind="contemplate",
                    fatigue_ratio=0.20,
                    low_token_mode=False,
                )
                prep = organ.prepare_deliberation(ctx_delib, "contract check topic", "medium")
                if not isinstance(prep, (OrganOutput, str, dict)):
                    raise AssertionError(
                        f"DeliberationProtocol '{ep}'.prepare_deliberation must return OrganOutput, str, or dict."
                    )
                synth = organ.synthesize_result(ctx_delib, ["perspective A", "perspective B"])
                if not isinstance(synth, (OrganOutput, str)):
                    raise AssertionError(
                        f"DeliberationProtocol '{ep}'.synthesize_result must return OrganOutput or str."
                    )

            if isinstance(organ, CognitivePlaybookProvider):
                heur = organ.render_heuristics(ctx_wake, 256)
                if not isinstance(heur, str):
                    raise AssertionError(f"CognitivePlaybookProvider '{ep}'.render_heuristics must return str.")
                _assert_kv_cache_safe_fragment(heur, f"{ep}.render_heuristics")

            elapsed_ms = (time.monotonic() - t0) * 1000.0
            limit_ms = CONTEMPLATE_TIMEOUT_MS if isinstance(organ, DeliberationProtocol) else timeout_ms
            if elapsed_ms > limit_ms:
                raise AssertionError(
                    f"Organ '{ep}' contract execution exceeded timeout ({elapsed_ms:.1f}ms > {limit_ms}ms)."
                )

            organ.on_unmount()
            if organ.runtime is not None:
                raise AssertionError(f"Organ '{ep}' on_unmount() must clear self.runtime.")
            checked_organs.append(ep)

    finally:
        for key in list(sys.modules.keys()):
            if key == prefix or key.startswith(prefix + "."):
                sys.modules.pop(key, None)

    return {
        "passed": True,
        "engram_id": engram_id,
        "pillars": active_pillars,
        "checked_tools": checked_tools,
        "checked_organs": checked_organs,
    }


# ---------------------------------------------------------------------------
# ForgeStaticAnalyzer (Honest Cooperative-Fault Static AST & Capability Gate)
# ---------------------------------------------------------------------------

class ForgeStaticAnalyzer:
    """Static manifest, governance, capability-monotonicity, and Python AST analyzer."""

    def __init__(
        self,
        *,
        governance: Optional[RuntimeGovernanceGuard] = None,
        engram_manager: Optional[EngramManager] = None,
    ) -> None:
        self.governance = governance or RuntimeGovernanceGuard()
        self.engram_manager = engram_manager

    def analyze(
        self,
        staged_dir: str,
        *,
        agent_id: str,
        capability_ceiling: Optional[Iterable[str]] = None,
        settings_manager: Optional[Any] = None,
    ) -> Dict[str, Any]:
        errors: List[str] = []
        warnings: List[str] = []
        files_checked: List[str] = []
        declared_caps: List[str] = []
        active_pillars: List[str] = []
        engram_id = ""
        version = ""
        tree_sha256 = ""

        abs_dir = os.path.abspath(str(staged_dir or ""))
        if not os.path.isdir(abs_dir):
            return {
                "passed": False,
                "errors": [f"Staged directory does not exist: {staged_dir}"],
                "warnings": [],
                "files_checked": [],
                "declared_capabilities": [],
                "tree_sha256": "",
            }
        if os.path.islink(abs_dir):
            return {
                "passed": False,
                "errors": [f"Staged directory must not be a symlink: {staged_dir}"],
                "warnings": [],
                "files_checked": [],
                "declared_capabilities": [],
                "tree_sha256": "",
            }

        # 0. Tree symlink & native binary scan + deterministic tree_sha256
        runtime_py_files: List[Tuple[str, str]] = []
        test_py_files: List[Tuple[str, str]] = []
        has_engram_pkg = False

        for root, dirs, files in os.walk(abs_dir, followlinks=False):
            kept: List[str] = []
            for d in sorted(dirs):
                if d in _TREE_HASH_IGNORED_DIRS or d.startswith((".staging_", ".rollback_")):
                    continue
                full_d = os.path.join(root, d)
                if os.path.islink(full_d):
                    errors.append(f"Symlink directory forbidden inside staged Engram: {d}")
                    continue
                kept.append(d)
            dirs[:] = kept

            for fname in sorted(files):
                if fname in _TREE_HASH_IGNORED_FILES or fname.endswith(_TREE_HASH_IGNORED_SUFFIXES):
                    continue
                full_f = os.path.join(root, fname)
                if os.path.islink(full_f):
                    errors.append(f"Symlink file forbidden inside staged Engram: {fname}")
                    continue
                rel = os.path.relpath(full_f, abs_dir).replace(os.sep, "/")
                if _is_native_binary_path(rel):
                    errors.append(f"Native binary extension forbidden in pure-Python Tier 2 Engram: {rel}")
                    continue
                if rel.startswith("engram/"):
                    has_engram_pkg = True
                if rel.endswith(".py"):
                    if rel.startswith("tests/"):
                        test_py_files.append((rel, full_f))
                    else:
                        runtime_py_files.append((rel, full_f))

        if not has_engram_pkg:
            errors.append("Staged Engram must contain an 'engram/' Python package directory.")

        # 1. Validate manifest.json
        manifest_path = os.path.join(abs_dir, "manifest.json")
        manifest: Optional[Dict[str, Any]] = None
        if not os.path.isfile(manifest_path):
            errors.append("Missing required manifest.json.")
        else:
            try:
                with open(manifest_path, "r", encoding="utf-8") as mf:
                    parsed = json.load(mf)
                if isinstance(parsed, dict):
                    manifest = parsed
                else:
                    errors.append("manifest.json root must be a JSON object.")
            except Exception as exc:
                errors.append(f"Invalid JSON in manifest.json: {exc}")

        if manifest is not None:
            ok_m, m_errs = validate_manifest_dict(manifest)
            if not ok_m:
                errors.extend(f"manifest.json: {e}" for e in m_errs)

            engram_id = str(manifest.get("engram_id") or "")
            version = str(manifest.get("version") or "")
            if "id" in manifest and manifest["id"] != engram_id:
                errors.append(
                    f"manifest.id ({manifest['id']!r}) must match manifest.engram_id ({engram_id!r})."
                )
            if bool(manifest.get("system_protected", False)):
                errors.append("Tier 2 Engram manifest cannot set system_protected=true.")
            if manifest.get("trust_tier") != "agent_private":
                errors.append(
                    f"Tier 2 Engram manifest must set trust_tier='agent_private', "
                    f"got {manifest.get('trust_tier')!r}."
                )
            ltb = manifest.get("low_token_behavior")
            if ltb is not None and str(ltb).strip().lower() not in VALID_LOW_TOKEN_BEHAVIORS:
                errors.append(
                    f"Invalid low_token_behavior {ltb!r}; expected one of {sorted(VALID_LOW_TOKEN_BEHAVIORS)}."
                )

            active_pillars, pillar_errs = _extract_active_pillars(manifest)
            errors.extend(pillar_errs)

            declared_caps, cap_parse_errs = _extract_declared_capabilities(manifest)
            errors.extend(cap_parse_errs)

            # Non-shadowable system_protected Tier 0 invariant
            if engram_id:
                em = self.engram_manager or EngramManager(governance=self.governance, auto_reap=False)
                t0 = em.discover_tier(EngramTier.SYSTEM)
                if engram_id in t0 and bool(t0[engram_id][1].get("system_protected", False)):
                    errors.append(
                        f"Cannot author or shadow system_protected Tier 0 Engram '{engram_id}'."
                    )

        # 2. RuntimeGovernanceGuard checks + capability ceiling monotonicity
        access_dec = self.governance.can_access_agent_state(agent_id, agent_id)
        if not access_dec.allowed:
            errors.append(f"[{access_dec.code}] {access_dec.reason}")

        mod_dec = self.governance.can_modify_engram(
            agent_id,
            EngramTier.AGENT_PRIVATE,
            target_agent_id=agent_id,
            actor="agent",
        )
        if not mod_dec.allowed:
            errors.append(f"[{mod_dec.code}] {mod_dec.reason}")

        cap_res = self.governance.validate_capabilities(
            agent_id,
            declared_caps,
            settings_manager=settings_manager,
            tier=EngramTier.AGENT_PRIVATE,
        )
        if not cap_res.allowed:
            errors.append(f"Capability ceiling violation: {cap_res.reason}")

        ceiling_set: Optional[frozenset[str]] = None
        if capability_ceiling is not None:
            ceiling_set = frozenset(str(c).strip() for c in capability_ceiling if str(c).strip())
            exceeded = sorted(set(declared_caps) - ceiling_set)
            if exceeded:
                errors.append(
                    f"Capability ceiling violation: declared capabilities {exceeded} "
                    f"exceed permitted ceiling {sorted(ceiling_set)}."
                )

        # Evaluate whether network/subprocess static imports are permitted by BOTH manifest & ceiling
        net_allowed_by_gov = self.governance.validate_capabilities(
            agent_id,
            ["network"],
            settings_manager=settings_manager,
            tier=EngramTier.AGENT_PRIVATE,
        ).allowed
        subproc_allowed_by_gov = self.governance.validate_capabilities(
            agent_id,
            ["subprocess"],
            settings_manager=settings_manager,
            tier=EngramTier.AGENT_PRIVATE,
        ).allowed

        network_permitted = (
            "network" in declared_caps
            and net_allowed_by_gov
            and (ceiling_set is None or "network" in ceiling_set)
        )
        subprocess_permitted = (
            "subprocess" in declared_caps
            and subproc_allowed_by_gov
            and (ceiling_set is None or "subprocess" in ceiling_set)
        )

        # 3. AST analysis of runtime Python files (strict) and test files (hygiene + syntax)
        is_pillar7 = "cognitive_organs" in active_pillars
        for rel, full_f in runtime_py_files:
            files_checked.append(rel)
            file_errs, file_warns = self._analyze_python_file(
                full_f,
                rel,
                agent_id=agent_id,
                is_test_file=False,
                is_pillar7=is_pillar7,
                network_permitted=network_permitted,
                subprocess_permitted=subprocess_permitted,
            )
            errors.extend(file_errs)
            warnings.extend(file_warns)

        for rel, full_f in test_py_files:
            files_checked.append(rel)
            file_errs, file_warns = self._analyze_python_file(
                full_f,
                rel,
                agent_id=agent_id,
                is_test_file=True,
                is_pillar7=False,
                network_permitted=network_permitted,
                subprocess_permitted=subprocess_permitted,
            )
            errors.extend(file_errs)
            warnings.extend(file_warns)

        if not any(rel.startswith("engram/") for rel, _ in runtime_py_files):
            errors.append("No Python source files found under 'engram/'.")

        if not errors:
            try:
                tree_sha256 = compute_engram_tree_sha256(abs_dir)
            except Exception as exc:
                errors.append(f"Failed computing tree digest: {exc}")
        else:
            try:
                tree_sha256 = compute_engram_tree_sha256(abs_dir)
            except Exception:
                tree_sha256 = ""

        return {
            "passed": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "files_checked": sorted(files_checked),
            "declared_capabilities": declared_caps,
            "pillars": active_pillars,
            "engram_id": engram_id,
            "version": version,
            "tree_sha256": tree_sha256,
        }

    def _analyze_python_file(
        self,
        file_path: str,
        rel_path: str,
        *,
        agent_id: str,
        is_test_file: bool,
        is_pillar7: bool,
        network_permitted: bool,
        subprocess_permitted: bool,
    ) -> Tuple[List[str], List[str]]:
        errs: List[str] = []
        warns: List[str] = []
        if os.path.basename(rel_path) == "conftest.py":
            return [f"{rel_path}: Staged conftest.py files are forbidden (prevents pytest hook/sandbox override)."], []
        try:
            with open(file_path, "r", encoding="utf-8") as fh:
                source = fh.read()
        except Exception as exc:
            return [f"{rel_path}: Failed reading file: {exc}"], []

        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError as exc:
            return [f"{rel_path}:{exc.lineno}: SyntaxError: {exc.msg}"], []

        os_aliases: Set[str] = {"os"}
        sys_aliases: Set[str] = {"sys"}
        sys_modules_aliases: Set[str] = set()
        builtins_aliases: Set[str] = {"builtins"}

        # First pass: collect aliases & check imports
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod = alias.name
                    as_name = alias.asname or mod.split(".")[0]
                    if mod == "os":
                        os_aliases.add(as_name)
                    elif mod == "sys":
                        sys_aliases.add(as_name)
                    elif mod == "builtins":
                        builtins_aliases.add(as_name)
                    self._check_import_name(
                        mod,
                        rel_path=rel_path,
                        lineno=node.lineno,
                        is_test_file=is_test_file,
                        network_permitted=network_permitted,
                        subprocess_permitted=subprocess_permitted,
                        errs=errs,
                    )
            elif isinstance(node, ast.ImportFrom):
                base_mod = node.module or ""
                if base_mod:
                    self._check_import_name(
                        base_mod,
                        rel_path=rel_path,
                        lineno=node.lineno,
                        is_test_file=is_test_file,
                        network_permitted=network_permitted,
                        subprocess_permitted=subprocess_permitted,
                        errs=errs,
                    )
                for alias in node.names:
                    imported = alias.name
                    as_name = alias.asname or imported
                    if base_mod == "os" and imported in _FORBIDDEN_OS_FUNCS:
                        errs.append(
                            f"{rel_path}:{node.lineno}: Forbidden os import 'from os import {imported}'."
                        )
                    elif base_mod == "sys" and imported == "modules":
                        sys_modules_aliases.add(as_name)
                    elif base_mod == "builtins" and imported in _FORBIDDEN_BUILTINS:
                        errs.append(
                            f"{rel_path}:{node.lineno}: Forbidden builtin import 'from builtins import {imported}'."
                        )
                    if base_mod and imported != "*":
                        combined = f"{base_mod}.{imported}"
                        self._check_import_name(
                            combined,
                            rel_path=rel_path,
                            lineno=node.lineno,
                            is_test_file=is_test_file,
                            network_permitted=network_permitted,
                            subprocess_permitted=subprocess_permitted,
                            errs=errs,
                        )

        # Second pass: inspect calls, mutations, string literals, and Pillar 7 KV-cache invariants
        for node in ast.walk(tree):
            # Forbidden attribute/call checks
            if isinstance(node, ast.Attribute):
                if (
                    isinstance(node.value, ast.Name)
                    and node.value.id in os_aliases
                    and node.attr in _FORBIDDEN_OS_FUNCS
                ):
                    errs.append(
                        f"{rel_path}:{node.lineno}: Forbidden process/shell call '{node.value.id}.{node.attr}'."
                    )
                if (
                    isinstance(node.value, ast.Name)
                    and node.value.id in builtins_aliases
                    and node.attr in _FORBIDDEN_BUILTINS
                ):
                    errs.append(
                        f"{rel_path}:{node.lineno}: Forbidden dynamic execution '{node.value.id}.{node.attr}'."
                    )
                if is_pillar7 and node.attr in _KV_CACHE_FORBIDDEN_REFS:
                    errs.append(
                        f"{rel_path}:{node.lineno}: Pillar 7 CognitiveOrgan cannot reference "
                        f"static prompt symbol '{node.attr}' (KV-cache invariance)."
                    )

            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in _FORBIDDEN_BUILTINS:
                        errs.append(
                            f"{rel_path}:{node.lineno}: Forbidden builtin call '{node.func.id}()'."
                        )
                elif isinstance(node.func, ast.Attribute):
                    if (
                        node.func.attr in _SYS_MODULES_MUTATORS
                        and _is_sys_modules_expr(node.func.value, sys_aliases, sys_modules_aliases)
                    ):
                        errs.append(
                            f"{rel_path}:{node.lineno}: Forbidden sys.modules mutation via '.{node.func.attr}()'."
                        )

            elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for tgt in targets:
                    if isinstance(tgt, ast.Subscript) and _is_sys_modules_expr(
                        tgt.value, sys_aliases, sys_modules_aliases
                    ):
                        errs.append(
                            f"{rel_path}:{node.lineno}: Forbidden sys.modules subscript assignment."
                        )
                    elif _is_sys_modules_expr(tgt, sys_aliases, sys_modules_aliases):
                        errs.append(
                            f"{rel_path}:{node.lineno}: Forbidden sys.modules reassignment."
                        )

            elif isinstance(node, ast.Delete):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Subscript) and _is_sys_modules_expr(
                        tgt.value, sys_aliases, sys_modules_aliases
                    ):
                        errs.append(
                            f"{rel_path}:{node.lineno}: Forbidden sys.modules deletion."
                        )

            elif isinstance(node, ast.Name):
                if is_pillar7 and node.id in _KV_CACHE_FORBIDDEN_REFS:
                    errs.append(
                        f"{rel_path}:{node.lineno}: Pillar 7 CognitiveOrgan cannot reference "
                        f"static prompt symbol '{node.id}' (KV-cache invariance)."
                    )

            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                text = node.value
                if _CORE_PATH_RE.search(text):
                    errs.append(
                        f"{rel_path}:{node.lineno}: Forbidden reference to Core Kernel source path in string literal."
                    )
                for match in _SIBLING_AGENT_PATH_RE.finditer(text):
                    referenced_agent = match.group(1)
                    if referenced_agent != agent_id:
                        errs.append(
                            f"{rel_path}:{node.lineno}: Forbidden sibling agent path reference "
                            f"'agents/{referenced_agent}/' (caller agent is '{agent_id}')."
                        )
                if not is_test_file and _SENSITIVE_STATE_FILE_RE.search(text):
                    errs.append(
                        f"{rel_path}:{node.lineno}: Direct access to protected state file "
                        "(soul_jar.json / mirrors.json) is forbidden; use OrganRuntime or EngramFacade."
                    )
                if is_pillar7:
                    for forbidden_ref in _KV_CACHE_FORBIDDEN_REFS:
                        if forbidden_ref in text:
                            errs.append(
                                f"{rel_path}:{node.lineno}: Pillar 7 CognitiveOrgan cannot reference "
                                f"'{forbidden_ref}' (KV-cache invariance)."
                            )

        return errs, warns

    def _check_import_name(
        self,
        module_name: str,
        *,
        rel_path: str,
        lineno: int,
        is_test_file: bool,
        network_permitted: bool,
        subprocess_permitted: bool,
        errs: List[str],
    ) -> None:
        # Tests are explicitly allowed to import core.engram_forge (for run_engram_contract_checks)
        if is_test_file and (
            module_name == "core.engram_forge" or module_name.startswith("core.engram_forge.")
        ):
            return

        forb = _matches_module_prefix(module_name, FORBIDDEN_IMPORTS)
        if forb:
            errs.append(f"{rel_path}:{lineno}: Forbidden import '{module_name}' (blocked rule: '{forb}').")
            return

        net_hit = _matches_module_prefix(module_name, NETWORK_GATED_IMPORTS)
        if net_hit and not network_permitted:
            errs.append(
                f"{rel_path}:{lineno}: Capability ceiling violation — import '{module_name}' "
                "requires 'network' in both manifest declared_capabilities and agent capability ceiling."
            )
            return

        sub_hit = _matches_module_prefix(module_name, SUBPROCESS_GATED_IMPORTS)
        if sub_hit and not subprocess_permitted:
            errs.append(
                f"{rel_path}:{lineno}: Capability ceiling violation — import '{module_name}' "
                "requires 'subprocess' in both manifest declared_capabilities and agent capability ceiling."
            )


# ---------------------------------------------------------------------------
# ForgeTestRunner (Isolated Loopback-Guarded Subprocess Pytest Gate)
# ---------------------------------------------------------------------------

_LOOPBACK_CONFTEST_SOURCE = textwrap.dedent(
    """\
    import os
    import socket
    import pytest

    _ORIG_CONNECT = socket.socket.connect
    _ORIG_CONNECT_EX = socket.socket.connect_ex
    _ORIG_SENDTO = socket.socket.sendto
    _ORIG_CREATE_CONN = socket.create_connection


    def _assert_loopback(address):
        if isinstance(address, tuple) and len(address) >= 2:
            host = str(address[0])
            allowed = ("127.0.0.1", "localhost", "::1", "0.0.0.0")
            if host not in allowed and not host.startswith("127."):
                raise RuntimeError(
                    f"External network call forbidden during Forge test execution: {address} blocked."
                )


    def _guarded_connect(self, address):
        _assert_loopback(address)
        return _ORIG_CONNECT(self, address)


    def _guarded_connect_ex(self, address):
        _assert_loopback(address)
        return _ORIG_CONNECT_EX(self, address)


    def _guarded_sendto(self, data, *args):
        if args:
            _assert_loopback(args[-1])
        return _ORIG_SENDTO(self, data, *args)


    def _guarded_create_connection(address, *args, **kwargs):
        _assert_loopback(address)
        return _ORIG_CREATE_CONN(address, *args, **kwargs)


    # Enforce immediately at import/collection time as well as during tests
    socket.socket.connect = _guarded_connect
    socket.socket.connect_ex = _guarded_connect_ex
    socket.socket.sendto = _guarded_sendto
    socket.create_connection = _guarded_create_connection


    @pytest.fixture(autouse=True, scope="session")
    def block_external_network():
        socket.socket.connect = _guarded_connect
        socket.socket.connect_ex = _guarded_connect_ex
        socket.socket.sendto = _guarded_sendto
        socket.create_connection = _guarded_create_connection
        yield
        socket.socket.connect = _ORIG_CONNECT
        socket.socket.connect_ex = _ORIG_CONNECT_EX
        socket.socket.sendto = _ORIG_SENDTO
        socket.create_connection = _ORIG_CREATE_CONN
    """
)

_CONTRACT_RUNNER_TEST_SOURCE = textwrap.dedent(
    """\
    import os
    from core.engram_forge import run_engram_contract_checks


    def test_forge_framework_contracts():
        staged_dir = os.environ["OA_FORGE_STAGED_DIR"]
        agent_id = os.environ.get("OA_FORGE_AGENT_ID", "contract_test_agent")
        res = run_engram_contract_checks(staged_dir, agent_id=agent_id)
        assert res["passed"] is True
    """
)


def _parse_pytest_counts(output: str) -> Dict[str, Any]:
    counts = {"passed_count": 0, "failed_count": 0, "error_count": 0, "skipped_count": 0}
    summary_line = ""
    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        if any(tok in stripped for tok in (" passed", " failed", " error", " skipped", "no tests ran")):
            summary_line = stripped
            break
    if summary_line:
        for key, label in (
            ("passed_count", "passed"),
            ("failed_count", "failed"),
            ("error_count", "error"),
            ("skipped_count", "skipped"),
        ):
            m = re.search(rf"(\d+)\s+{label}", summary_line)
            if m:
                counts[key] = int(m.group(1))
    counts["summary"] = summary_line or output.strip().splitlines()[-1] if output.strip() else ""
    return counts


class ForgeTestRunner:
    """Executes framework contract checks + staged Engram tests in an isolated subprocess."""

    def __init__(
        self,
        *,
        analyzer: Optional[ForgeStaticAnalyzer] = None,
        python_executable: Optional[str] = None,
    ) -> None:
        self.analyzer = analyzer or ForgeStaticAnalyzer()
        self.python_executable = python_executable or _select_python_executable()

    def run_tests(
        self,
        staged_dir: str,
        *,
        agent_id: str,
        timeout_sec: int = DEFAULT_TEST_TIMEOUT_SEC,
        static_report: Optional[Dict[str, Any]] = None,
        capability_ceiling: Optional[Iterable[str]] = None,
        settings_manager: Optional[Any] = None,
        write_receipt: bool = True,
    ) -> Dict[str, Any]:
        abs_staged = os.path.abspath(str(staged_dir))
        receipt_path = os.path.join(abs_staged, FORGE_VERIFICATION_FILE)

        def _clear_receipt() -> None:
            if write_receipt and os.path.isfile(receipt_path):
                try:
                    os.remove(receipt_path)
                except OSError:
                    pass

        ast_report = static_report
        if ast_report is None:
            ast_report = self.analyzer.analyze(
                abs_staged,
                agent_id=agent_id,
                capability_ceiling=capability_ceiling,
                settings_manager=settings_manager,
            )

        if not ast_report.get("passed", False):
            _clear_receipt()
            return {
                "passed": False,
                "engram_id": ast_report.get("engram_id", ""),
                "version": ast_report.get("version", ""),
                "tree_sha256": ast_report.get("tree_sha256", ""),
                "ast_check": ast_report,
                "pytest_summary": {
                    "passed": False,
                    "skipped_reason": "static_analysis_failed",
                    "exit_code": -1,
                    "passed_count": 0,
                    "failed_count": 0,
                    "error_count": 0,
                    "skipped_count": 0,
                    "summary": "Skipped pytest because static AST/capability gate failed.",
                },
                "verified_at": datetime.now(timezone.utc).isoformat(),
            }

        tree_sha256 = compute_engram_tree_sha256(abs_staged)
        temp_root = tempfile.mkdtemp(prefix="openamity_forge_test_")
        t0 = time.monotonic()
        try:
            temp_xdg_data = os.path.join(temp_root, "xdg_data")
            temp_xdg_cache = os.path.join(temp_root, "xdg_cache")
            harness_dir = os.path.join(temp_root, "harness")
            os.makedirs(temp_xdg_data, exist_ok=True)
            os.makedirs(temp_xdg_cache, exist_ok=True)
            os.makedirs(harness_dir, exist_ok=True)

            conftest_path = os.path.join(harness_dir, "conftest.py")
            contract_test_path = os.path.join(harness_dir, "test_forge_contracts.py")
            with open(conftest_path, "w", encoding="utf-8") as cf:
                cf.write(_LOOPBACK_CONFTEST_SOURCE)
            with open(contract_test_path, "w", encoding="utf-8") as tf:
                tf.write(_CONTRACT_RUNNER_TEST_SOURCE)

            test_targets: List[str] = [contract_test_path]
            staged_tests_dir = os.path.join(abs_staged, "tests")
            if os.path.isdir(staged_tests_dir):
                for root, dirs, files in os.walk(staged_tests_dir, followlinks=False):
                    dirs[:] = sorted(d for d in dirs if d not in _TREE_HASH_IGNORED_DIRS)
                    for fname in sorted(files):
                        if fname.startswith("test_") and fname.endswith(".py"):
                            test_targets.append(os.path.join(root, fname))

            env = {
                k: v
                for k, v in os.environ.items()
                if not any(pat in k.upper() for pat in _API_KEY_ENV_PATTERNS)
            }
            env["XDG_DATA_HOME"] = temp_xdg_data
            env["XDG_CACHE_HOME"] = temp_xdg_cache
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
            env["OA_FORGE_STAGED_DIR"] = abs_staged
            env["OA_FORGE_AGENT_ID"] = str(agent_id)
            py_paths = [_repo_src_dir(), abs_staged]
            existing_pp = env.get("PYTHONPATH", "")
            if existing_pp:
                py_paths.append(existing_pp)
            env["PYTHONPATH"] = os.pathsep.join(py_paths)

            cmd = [
                self.python_executable,
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "--confcutdir",
                harness_dir,
                "--rootdir",
                harness_dir,
                "-o",
                "addopts=",
                "-q",
                "--tb=short",
                *test_targets,
            ]

            exec_cmd = cmd
            bwrap_bin = shutil.which("bwrap")
            if bwrap_bin and os.name == "posix" and not os.path.exists("/.flatpak-info"):
                try:
                    probe = subprocess.run(
                        [bwrap_bin, "--unshare-net", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--", "/bin/true"],
                        capture_output=True,
                        timeout=3,
                    )
                    if probe.returncode == 0:
                        exec_cmd = [
                            bwrap_bin,
                            "--unshare-net",
                            "--die-with-parent",
                            "--ro-bind", "/", "/",
                            "--dev", "/dev",
                            "--proc", "/proc",
                            "--bind", temp_root, temp_root,
                            "--",
                            *cmd,
                        ]
                except Exception:
                    exec_cmd = cmd

            try:
                proc = subprocess.run(
                    exec_cmd,
                    cwd=harness_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=max(5, int(timeout_sec)),
                )
                duration_ms = int((time.monotonic() - t0) * 1000.0)
                combined = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
                parsed = _parse_pytest_counts(combined)
                pytest_passed = proc.returncode == 0 and parsed["passed_count"] >= 1
                pytest_summary: Dict[str, Any] = {
                    "passed": pytest_passed,
                    "exit_code": proc.returncode,
                    "passed_count": parsed["passed_count"],
                    "failed_count": parsed["failed_count"],
                    "error_count": parsed["error_count"],
                    "skipped_count": parsed["skipped_count"],
                    "duration_ms": duration_ms,
                    "summary": parsed["summary"],
                    "output_tail": combined[-3000:],
                }
            except subprocess.TimeoutExpired as exc:
                duration_ms = int((time.monotonic() - t0) * 1000.0)
                out_tail = ""
                if exc.stdout:
                    out_tail = (
                        exc.stdout.decode("utf-8", errors="replace")
                        if isinstance(exc.stdout, bytes)
                        else str(exc.stdout)
                    )[-2000:]
                pytest_summary = {
                    "passed": False,
                    "exit_code": 124,
                    "passed_count": 0,
                    "failed_count": 1,
                    "error_count": 0,
                    "skipped_count": 0,
                    "duration_ms": duration_ms,
                    "summary": f"Forge pytest gate timed out after {timeout_sec}s.",
                    "output_tail": out_tail,
                }
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)

        verified_at = datetime.now(timezone.utc).isoformat()
        overall_passed = bool(ast_report.get("passed", False) and pytest_summary.get("passed", False))
        receipt: Dict[str, Any] = {
            "schema_version": 1,
            "engram_id": ast_report.get("engram_id", ""),
            "version": ast_report.get("version", ""),
            "agent_id": agent_id,
            "tree_sha256": tree_sha256,
            "verified_at": verified_at,
            "passed": overall_passed,
            "ast_check": {
                "passed": bool(ast_report.get("passed", False)),
                "errors": list(ast_report.get("errors", [])),
                "warnings": list(ast_report.get("warnings", [])),
                "files_checked": list(ast_report.get("files_checked", [])),
                "declared_capabilities": list(ast_report.get("declared_capabilities", [])),
                "pillars": list(ast_report.get("pillars", [])),
            },
            "pytest_summary": pytest_summary,
        }

        if write_receipt:
            if overall_passed:
                atomic_json_write(receipt_path, receipt)
            else:
                _clear_receipt()

        return receipt


# ---------------------------------------------------------------------------
# Scaffold Template Builders
# ---------------------------------------------------------------------------

def _render_tool_template(engram_id: str, class_name: str, description: str, caps: List[str]) -> str:
    caps_tuple = repr(tuple(caps))
    desc = description or f"Tier 2 custom tool '{engram_id}'."
    return textwrap.dedent(
        f'''\
        """Tier 2 Pillar 2 Tool Engram: {engram_id}."""

        from __future__ import annotations

        from typing import Any, Dict, List, Optional

        from core.cerebrum import EngramFacade, Tool


        class {class_name}(Tool):
            """{desc}"""

            name = "{class_name}"
            description = {desc!r}
            icon = "🧩"
            color = "#10B981"
            commands = ["run"]
            async_commands = []
            sleep_exempt = False
            required_capabilities = {caps_tuple}

            def __init__(self, orchestrator=None):
                # Enforce Capability-Scoped Facade Invariant: never retain raw orchestrator
                super().__init__(orchestrator=None)
                self.facade: Optional[EngramFacade] = None

            def on_load(self, facade: Optional[EngramFacade] = None) -> None:
                self.facade = facade

            def get_tool_declarations(self) -> List[Dict[str, Any]]:
                return [
                    {{
                        "name": "{class_name}_run",
                        "description": {desc!r},
                        "parameters": {{
                            "type": "OBJECT",
                            "properties": {{
                                "query": {{
                                    "type": "STRING",
                                    "description": "Input text for {class_name}_run.",
                                }},
                            }},
                            "required": [],
                        }},
                    }}
                ]

            def execute(self, command: str, *args, **kwargs) -> str:
                if command != "run":
                    return f"Error: Unknown command '{{command}}' on {class_name}."
                query = str(kwargs.get("query") or (args[0] if args else "")).strip()
                return f"[{engram_id}] ok: {{query or 'ready'}}"
        '''
    )


def _render_organ_template(
    engram_id: str,
    kind: str,
    class_name: str,
    description: str,
    caps: List[str],
    low_token_behavior: str,
) -> str:
    caps_tuple = repr(tuple(caps))
    desc = description or f"Tier 2 Pillar 7 {kind} organ '{engram_id}'."

    if kind == "interoception":
        return textwrap.dedent(
            f'''\
            """Tier 2 Pillar 7 InteroceptionProvider Engram: {engram_id}."""

            from __future__ import annotations

            from typing import Any, Dict

            from core.cognitive_organ import InteroceptionProvider, OrganContext


            class {class_name}(InteroceptionProvider):
                """{desc}"""

                organ_id = {engram_id!r}
                organ_type = "interoception"
                priority = 50
                required_capabilities = {caps_tuple}
                low_token_behavior = {low_token_behavior!r}
                timeout_ms = 500
                max_wake_chars = 320

                def sample_signals(self, ctx: OrganContext) -> Dict[str, Any]:
                    return {{
                        "status": "nominal",
                        "fatigue_ratio": round(float(ctx.fatigue_ratio), 3),
                        "low_token_mode": bool(ctx.low_token_mode),
                    }}

                def render_wake_summary(self, signals: Dict[str, Any], compact: bool) -> str:
                    if signals.get("status") == "nominal":
                        return ""
                    return f"[{engram_id}] {{signals.get('status')}}"
            '''
        )

    if kind == "memory_lens":
        return textwrap.dedent(
            f'''\
            """Tier 2 Pillar 7 MemoryLens Engram: {engram_id}."""

            from __future__ import annotations

            from typing import Any, Dict, Optional

            from core.cognitive_organ import MemoryLens, OrganContext, OrganOutput


            class {class_name}(MemoryLens):
                """{desc}"""

                organ_id = {engram_id!r}
                organ_type = "memory_lens"
                priority = 50
                required_capabilities = {caps_tuple}
                low_token_behavior = {low_token_behavior!r}
                timeout_ms = 500
                max_wake_chars = 320

                def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
                    # Strictly read-only: never mutate memory during pre_turn_prime
                    return OrganOutput(
                        turn_priming_fragment="",
                        telemetry_metrics={{"observed_chars": len(str(user_text or ""))}},
                    )

                def on_post_turn_trace(self, ctx: OrganContext) -> Optional[Dict[str, Any]]:
                    return {{"turn_kind": ctx.turn_kind}}
            '''
        )

    if kind == "consolidation_beat":
        return textwrap.dedent(
            f'''\
            """Tier 2 Pillar 7 ConsolidationBeat Engram: {engram_id}."""

            from __future__ import annotations

            from typing import Any, Dict, Optional

            from core.cognitive_organ import ConsolidationBeat, OrganContext


            class {class_name}(ConsolidationBeat):
                """{desc}"""

                organ_id = {engram_id!r}
                organ_type = "consolidation_beat"
                priority = 50
                beat_order = 50
                required_capabilities = {caps_tuple}
                low_token_behavior = {low_token_behavior!r}
                timeout_ms = 500
                max_wake_chars = 320

                def should_run(self, ctx: OrganContext) -> bool:
                    return not bool(ctx.low_token_mode)

                def build_beat_prompt(self, ctx: OrganContext) -> str:
                    return (
                        "Reflect briefly on whether any recurring blind spots emerged this session. "
                        "If none, pass silently."
                    )

                def on_beat_complete(self, ctx: OrganContext, summary: str) -> Optional[Dict[str, Any]]:
                    return {{"beat": self.organ_id, "summary_chars": len(str(summary or ""))}}
            '''
        )

    if kind == "deliberation":
        return textwrap.dedent(
            f'''\
            """Tier 2 Pillar 7 DeliberationProtocol Engram: {engram_id}."""

            from __future__ import annotations

            from typing import Any, Sequence

            from core.cognitive_organ import DeliberationProtocol, OrganContext, OrganOutput


            class {class_name}(DeliberationProtocol):
                """{desc}"""

                organ_id = {engram_id!r}
                organ_type = "deliberation"
                priority = 50
                required_capabilities = {caps_tuple}
                low_token_behavior = {low_token_behavior!r}
                timeout_ms = 1000
                max_wake_chars = 320

                def prepare_deliberation(
                    self,
                    ctx: OrganContext,
                    focus: str,
                    depth: str,
                ) -> OrganOutput:
                    clean_focus = str(focus or "").strip()
                    frag = f"[{engram_id}:{{depth}}] Examine assumptions around: {{clean_focus}}" if clean_focus else ""
                    return OrganOutput(turn_priming_fragment=frag)

                def synthesize_result(
                    self,
                    ctx: OrganContext,
                    outputs: Sequence[Any],
                ) -> OrganOutput:
                    count = len(list(outputs or ()))
                    return OrganOutput(turn_priming_fragment=f"[{engram_id}] synthesized {{count}} perspective(s).")
            '''
        )

    # playbook
    return textwrap.dedent(
        f'''\
        """Tier 2 Pillar 7 CognitivePlaybookProvider Engram: {engram_id}."""

        from __future__ import annotations

        from core.cognitive_organ import CognitivePlaybookProvider, OrganContext


        class {class_name}(CognitivePlaybookProvider):
            """{desc}"""

            organ_id = {engram_id!r}
            organ_type = "playbook"
            priority = 50
            required_capabilities = {caps_tuple}
            low_token_behavior = {low_token_behavior!r}
            timeout_ms = 500
            max_wake_chars = 320

            def render_heuristics(self, ctx: OrganContext, max_chars: int) -> str:
                if ctx.low_token_mode or max_chars <= 0:
                    return ""
                line = f"[{engram_id}] Verify primary observations before revising beliefs."
                return line[:max_chars]
        '''
    )


def _render_test_template(engram_id: str, kind: str, class_name: str) -> str:
    if kind == "tool":
        return textwrap.dedent(
            f'''\
            from pathlib import Path

            from core.engram_forge import run_engram_contract_checks
            from engram.tool import {class_name}


            def test_framework_contracts():
                res = run_engram_contract_checks(Path(__file__).resolve().parent.parent)
                assert res["passed"] is True


            def test_tool_run_smoke():
                tool = {class_name}()
                out = tool.execute("run", query="ping")
                assert "{engram_id}" in out
                assert "ping" in out
            '''
        )

    return textwrap.dedent(
        f'''\
        from pathlib import Path

        from core.cognitive_organ import OrganContext
        from core.engram_forge import run_engram_contract_checks
        from engram.organ import {class_name}


        def test_framework_contracts():
            res = run_engram_contract_checks(Path(__file__).resolve().parent.parent)
            assert res["passed"] is True


        def test_organ_instantiation_smoke():
            organ = {class_name}()
            assert organ.organ_id == "{engram_id}"
            ctx = OrganContext(
                agent_id="test_agent",
                turn_kind="user",
                fatigue_ratio=0.1,
                low_token_mode=False,
            )
            assert ctx.agent_id == "test_agent"
        '''
    )


def _render_rationale_template(engram_id: str, kind: str, description: str) -> str:
    desc = description.strip() if description else f"Agent-authored Tier 2 {kind} Engram ({engram_id})."
    return textwrap.dedent(
        f"""\
        # {engram_id}

        ## Rationale
        {desc}

        ## Known Limitations
        - Runs in-process under cooperative-fault isolation; requires human confirmation before cross-agent adoption.
        - Scoped strictly to manifest-declared capabilities and agent-private Tier 2 state.
        """
    )


# ---------------------------------------------------------------------------
# EngramForge Orchestration Service
# ---------------------------------------------------------------------------

class EngramForge:
    """Per-agent Tier 2 Engram authoring, verification, activation, rollback & peer-export service."""

    def __init__(
        self,
        agent_id: str,
        *,
        engram_manager: Optional[EngramManager] = None,
        governance: Optional[RuntimeGovernanceGuard] = None,
        settings_manager: Optional[Any] = None,
        orchestrator: Optional[Any] = None,
        author_uid: str = "",
        capability_ceiling: Optional[Iterable[str]] = None,
        analyzer: Optional[ForgeStaticAnalyzer] = None,
        test_runner: Optional[ForgeTestRunner] = None,
    ) -> None:
        self.agent_id = str(agent_id or "default")
        self.governance = governance or (
            engram_manager.governance if engram_manager is not None else RuntimeGovernanceGuard()
        )
        self.engram_manager = engram_manager or EngramManager(
            governance=self.governance,
            auto_reap=False,
        )
        self.settings_manager = settings_manager or (
            getattr(orchestrator, "settings_manager", None) if orchestrator is not None else None
        )
        self._orchestrator = orchestrator
        self._author_uid = str(author_uid or "").strip()
        self._capability_ceiling = (
            frozenset(str(c).strip() for c in capability_ceiling if str(c).strip())
            if capability_ceiling is not None
            else None
        )
        self.analyzer = analyzer or ForgeStaticAnalyzer(
            governance=self.governance,
            engram_manager=self.engram_manager,
        )
        self.test_runner = test_runner or ForgeTestRunner(analyzer=self.analyzer)

    @property
    def agent_engrams_dir(self) -> str:
        return self.engram_manager.get_agent_engrams_dir(self.agent_id)

    @property
    def staging_root(self) -> str:
        return os.path.join(self.agent_engrams_dir, ".staging")

    @property
    def rollback_root(self) -> str:
        return os.path.join(self.agent_engrams_dir, ".rollback")

    def _effective_author_uid(self, explicit_uid: str = "") -> str:
        if explicit_uid and str(explicit_uid).strip():
            return str(explicit_uid).strip()
        if self._author_uid:
            return self._author_uid
        if self._orchestrator is not None:
            raw = getattr(self._orchestrator, "agent_uid", "")
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
        if self.settings_manager is not None and hasattr(self.settings_manager, "get"):
            raw = self.settings_manager.get("core.agent.uid", "")
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
        return self.agent_id

    def _effective_timeout_sec(self, override: Optional[int] = None) -> int:
        if override is not None:
            return max(5, int(override))
        if self.settings_manager is not None and hasattr(self.settings_manager, "get"):
            raw = self.settings_manager.get("core.forge.test_timeout_sec", DEFAULT_TEST_TIMEOUT_SEC)
            try:
                return max(5, int(raw or DEFAULT_TEST_TIMEOUT_SEC))
            except (TypeError, ValueError):
                pass
        return DEFAULT_TEST_TIMEOUT_SEC

    def get_staged_dir(self, engram_id: str) -> str:
        if not is_valid_engram_id(engram_id):
            raise ValueError(f"Invalid engram_id: {engram_id!r}")
        os.makedirs(self.staging_root, exist_ok=True)
        real_root = os.path.realpath(self.staging_root)
        candidate = os.path.join(self.staging_root, engram_id)
        if os.path.islink(candidate):
            raise PermissionError(f"Staged directory cannot be a symlink: {candidate}")
        real_cand = os.path.realpath(candidate)
        if not real_cand.startswith(real_root + os.sep):
            raise PermissionError(f"Staged path escapes agent staging root: {engram_id!r}")
        return candidate

    def _assert_agent_can_forge(self) -> None:
        access = self.governance.can_access_agent_state(self.agent_id, self.agent_id)
        if not access.allowed:
            raise EngramGovernanceError(f"[{access.code}] {access.reason}")
        dec = self.governance.can_modify_engram(
            self.agent_id,
            EngramTier.AGENT_PRIVATE,
            target_agent_id=self.agent_id,
            actor="agent",
        )
        if not dec.allowed:
            raise EngramGovernanceError(f"[{dec.code}] {dec.reason}")

    def _assert_not_system_protected(self, engram_id: str) -> None:
        t0 = self.engram_manager.discover_tier(EngramTier.SYSTEM)
        if engram_id in t0 and bool(t0[engram_id][1].get("system_protected", False)):
            raise EngramGovernanceError(
                f"Cannot author, fork, or shadow system_protected Tier 0 Engram '{engram_id}'."
            )

    def _invalidate_verification(self, staged_dir: str) -> bool:
        receipt_path = os.path.join(staged_dir, FORGE_VERIFICATION_FILE)
        if os.path.isfile(receipt_path):
            try:
                os.remove(receipt_path)
                return True
            except OSError:
                pass
        return False

    def _read_verification_receipt(self, staged_dir: str) -> Optional[Dict[str, Any]]:
        receipt_path = os.path.join(staged_dir, FORGE_VERIFICATION_FILE)
        if not os.path.isfile(receipt_path):
            return None
        try:
            with open(receipt_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # 1.1 Scaffolding, Copy-on-Write Forking & Staging File Edits
    # ------------------------------------------------------------------
    def scaffold(
        self,
        engram_id: str,
        kind: str,
        *,
        description: str = "",
        capabilities: Optional[Sequence[str]] = None,
        low_token_behavior: str = "compact",
        version: str = "0.1.0",
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        """Creates a clean, immediately testable Tier 2 starter package in `.staging/<engram_id>/`."""
        self._assert_agent_can_forge()
        if not is_valid_engram_id(engram_id):
            raise ValueError(f"Invalid engram_id: {engram_id!r}")
        self._assert_not_system_protected(engram_id)

        norm_kind = str(kind or "").strip().lower()
        if norm_kind not in FORGE_KINDS:
            raise ValueError(
                f"Unsupported Forge kind {kind!r}; allowed kinds are {list(FORGE_KINDS)} "
                "(Pillars 2 'tools' and 7 'cognitive_organs' ONLY)."
            )

        norm_ltb = str(low_token_behavior or "compact").strip().lower()
        if norm_ltb not in VALID_LOW_TOKEN_BEHAVIORS:
            raise ValueError(
                f"Invalid low_token_behavior {low_token_behavior!r}; "
                f"expected one of {sorted(VALID_LOW_TOKEN_BEHAVIORS)}."
            )

        if parse_semver(version) is None:
            raise ValueError(f"Invalid semver version: {version!r}")

        if capabilities is None:
            caps = list(_DEFAULT_KIND_CAPABILITIES[norm_kind])
        else:
            if isinstance(capabilities, (str, bytes)):
                raise ValueError("capabilities must be a list/sequence of capability strings.")
            caps = []
            for raw_cap in capabilities:
                c = str(raw_cap or "").strip()
                if c not in ALL_CAPABILITIES:
                    raise ValueError(f"Unknown capability {raw_cap!r}; valid: {sorted(ALL_CAPABILITIES)}")
                if c not in caps:
                    caps.append(c)

        staged_dir = self.get_staged_dir(engram_id)
        if os.path.exists(staged_dir):
            if not overwrite:
                raise FileExistsError(
                    f"Staged Engram '{engram_id}' already exists at {staged_dir} (pass overwrite=True to replace)."
                )
            shutil.rmtree(staged_dir)

        pillar = "tools" if norm_kind == "tool" else "cognitive_organs"
        class_name = _camel_case(engram_id)
        module_rel = "engram.tool" if norm_kind == "tool" else "engram.organ"
        entrypoint = f"{module_rel}:{class_name}"
        test_slug = engram_id.replace("-", "_")

        author_uid = self._effective_author_uid()
        manifest_author = author_uid if author_uid.startswith("+OA-") else ""
        manifest = build_default_manifest(
            engram_id=engram_id,
            version=version,
            min_core_version="0.4.0",
            trust_tier="agent_private",
            system_protected=False,
            author_uid=manifest_author,
            required_capabilities=caps,
            pillars={pillar: [entrypoint]},
        )
        manifest["schema_version"] = 1
        manifest["id"] = engram_id
        manifest["pillar"] = pillar
        manifest["entry_point"] = entrypoint
        manifest["declared_capabilities"] = list(caps)
        manifest["low_token_behavior"] = norm_ltb
        manifest["display_name"] = class_name
        manifest["description"] = description or f"Tier 2 {norm_kind} Engram '{engram_id}'."

        os.makedirs(os.path.join(staged_dir, "engram"), exist_ok=True)
        os.makedirs(os.path.join(staged_dir, "tests"), exist_ok=True)

        atomic_json_write(os.path.join(staged_dir, "manifest.json"), manifest)
        _atomic_text_write(
            os.path.join(staged_dir, "engram", "__init__.py"),
            f'"""Tier 2 Agent-Private Engram: {engram_id}."""\n',
        )

        if norm_kind == "tool":
            code = _render_tool_template(engram_id, class_name, manifest["description"], caps)
            code_rel = "engram/tool.py"
        else:
            code = _render_organ_template(
                engram_id, norm_kind, class_name, manifest["description"], caps, norm_ltb
            )
            code_rel = "engram/organ.py"

        _atomic_text_write(os.path.join(staged_dir, code_rel), code)
        _atomic_text_write(
            os.path.join(staged_dir, "RATIONALE.md"),
            _render_rationale_template(engram_id, norm_kind, manifest["description"]),
        )
        test_rel = f"tests/test_{test_slug}.py"
        _atomic_text_write(
            os.path.join(staged_dir, test_rel),
            _render_test_template(engram_id, norm_kind, class_name),
        )

        return {
            "status": "scaffolded",
            "engram_id": engram_id,
            "kind": norm_kind,
            "pillar": pillar,
            "version": version,
            "entry_point": entrypoint,
            "staged_dir": staged_dir,
            "files": [
                "manifest.json",
                "engram/__init__.py",
                code_rel,
                "RATIONALE.md",
                test_rel,
            ],
            "tree_sha256": compute_engram_tree_sha256(staged_dir),
        }

    def fork_to_tier2(
        self,
        source_engram_id: str,
        *,
        new_engram_id: Optional[str] = None,
        source_tier: Optional[EngramTier] = None,
    ) -> Dict[str, Any]:
        """Forks a non-`system_protected` Tier 0/1 Pillar 2/7 Engram into `.staging/<target_id>/`."""
        self._assert_agent_can_forge()
        if not is_valid_engram_id(source_engram_id):
            raise ValueError(f"Invalid source_engram_id: {source_engram_id!r}")
        target_id = new_engram_id or source_engram_id
        if not is_valid_engram_id(target_id):
            raise ValueError(f"Invalid new_engram_id: {target_id!r}")

        self._assert_not_system_protected(source_engram_id)
        self._assert_not_system_protected(target_id)

        t0_map = self.engram_manager.discover_tier(EngramTier.SYSTEM)
        t1_map = self.engram_manager.discover_tier(EngramTier.HOST_SHARED)

        chosen_tier: Optional[EngramTier] = None
        chosen_entry: Optional[Tuple[str, Dict[str, Any]]] = None
        if source_tier is not None:
            st = EngramTier(source_tier)
            if st == EngramTier.SYSTEM:
                chosen_tier, chosen_entry = st, t0_map.get(source_engram_id)
            elif st == EngramTier.HOST_SHARED:
                chosen_tier, chosen_entry = st, t1_map.get(source_engram_id)
            else:
                raise ValueError("source_tier must be EngramTier.SYSTEM (0) or EngramTier.HOST_SHARED (1).")
        else:
            if source_engram_id in t1_map:
                chosen_tier, chosen_entry = EngramTier.HOST_SHARED, t1_map[source_engram_id]
            elif source_engram_id in t0_map:
                chosen_tier, chosen_entry = EngramTier.SYSTEM, t0_map[source_engram_id]

        if chosen_entry is None or chosen_tier is None:
            raise FileNotFoundError(
                f"Source Engram '{source_engram_id}' not found in Tier 0 or Tier 1."
            )

        src_path, src_manifest = chosen_entry
        if bool(src_manifest.get("system_protected", False)):
            raise EngramGovernanceError(
                f"Cannot fork system_protected Engram '{source_engram_id}'."
            )

        # Restrict strictly to Pillars 2 (`tools`) & 7 (`cognitive_organs`)
        active_pillars, pillar_errs = _extract_active_pillars(src_manifest)
        if pillar_errs:
            raise EngramGovernanceError(
                f"Cannot fork '{source_engram_id}' into Tier 2 Forge: {'; '.join(pillar_errs)}"
            )

        staged_dir = self.get_staged_dir(target_id)
        if os.path.exists(staged_dir):
            shutil.rmtree(staged_dir)

        _copy_engram_tree(src_path, staged_dir)

        forked_manifest = dict(src_manifest)
        forked_manifest["schema_version"] = 1
        forked_manifest["engram_id"] = target_id
        forked_manifest["id"] = target_id
        forked_manifest["trust_tier"] = "agent_private"
        forked_manifest["system_protected"] = False
        forked_manifest["forked_from_engram_id"] = source_engram_id
        forked_manifest["forked_from_version"] = src_manifest["version"]
        forked_manifest["forked_from_tier"] = _tier_name(chosen_tier)
        forked_manifest["forked_at"] = datetime.now(timezone.utc).isoformat()
        forked_manifest["declared_capabilities"] = list(src_manifest.get("required_capabilities", []))
        forked_manifest["pillar"] = active_pillars[0]
        first_eps = (src_manifest.get("pillars") or {}).get(active_pillars[0], [])
        if first_eps:
            forked_manifest["entry_point"] = first_eps[0]

        atomic_json_write(os.path.join(staged_dir, "manifest.json"), forked_manifest)

        # Ensure RATIONALE.md & baseline contract test exist in the forked workspace
        rationale_path = os.path.join(staged_dir, "RATIONALE.md")
        if not os.path.isfile(rationale_path) or os.path.getsize(rationale_path) == 0:
            _atomic_text_write(
                rationale_path,
                _render_rationale_template(
                    target_id,
                    active_pillars[0],
                    f"Tier 2 fork of {source_engram_id} v{src_manifest['version']} ({_tier_name(chosen_tier)}).",
                ),
            )

        tests_dir = os.path.join(staged_dir, "tests")
        os.makedirs(tests_dir, exist_ok=True)
        existing_tests = [
            f for f in os.listdir(tests_dir) if f.startswith("test_") and f.endswith(".py")
        ]
        if not existing_tests:
            test_slug = target_id.replace("-", "_")
            _atomic_text_write(
                os.path.join(tests_dir, f"test_{test_slug}.py"),
                textwrap.dedent(
                    """\
                    from pathlib import Path

                    from core.engram_forge import run_engram_contract_checks


                    def test_forked_engram_contracts():
                        res = run_engram_contract_checks(Path(__file__).resolve().parent.parent)
                        assert res["passed"] is True
                    """
                ),
            )

        self._invalidate_verification(staged_dir)
        return {
            "status": "forked_to_staging",
            "source_engram_id": source_engram_id,
            "engram_id": target_id,
            "forked_from_version": src_manifest["version"],
            "forked_from_tier": _tier_name(chosen_tier),
            "pillars": active_pillars,
            "staged_dir": staged_dir,
            "tree_sha256": compute_engram_tree_sha256(staged_dir),
        }

    def write_file(self, engram_id: str, rel_path: str, content: str) -> Dict[str, Any]:
        """Atomically writes a file strictly inside `.staging/<engram_id>/` and invalidates receipt."""
        self._assert_agent_can_forge()
        staged_dir = self.get_staged_dir(engram_id)
        if not os.path.isdir(staged_dir):
            raise FileNotFoundError(
                f"Staged Engram '{engram_id}' does not exist; call scaffold() or fork_to_tier2() first."
            )

        norm_rel = str(rel_path or "").strip()
        if norm_rel == FORGE_VERIFICATION_FILE or norm_rel.endswith(f"/{FORGE_VERIFICATION_FILE}"):
            raise PermissionError(
                f"Direct modification of '{FORGE_VERIFICATION_FILE}' is forbidden; run verify() instead."
            )
        if _is_native_binary_path(norm_rel):
            raise PermissionError(f"Native binary files are forbidden in Tier 2 Engrams: {norm_rel!r}")

        target_path = _resolve_safe_staged_path(staged_dir, norm_rel)
        text = str(content if content is not None else "")
        _atomic_text_write(target_path, text)
        invalidated = self._invalidate_verification(staged_dir)

        return {
            "status": "written",
            "engram_id": engram_id,
            "rel_path": norm_rel,
            "bytes": len(text.encode("utf-8")),
            "verification_invalidated": invalidated,
            "tree_sha256": compute_engram_tree_sha256(staged_dir),
        }

    # ------------------------------------------------------------------
    # 1.2 & 1.3 Verification Gate (Static AST + Isolated Pytest)
    # ------------------------------------------------------------------
    def verify(
        self,
        engram_id: str,
        *,
        timeout_sec: Optional[int] = None,
        capability_ceiling: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Runs ForgeStaticAnalyzer followed by ForgeTestRunner and writes `.forge_verification.json`."""
        self._assert_agent_can_forge()
        staged_dir = self.get_staged_dir(engram_id)
        if not os.path.isdir(staged_dir):
            raise FileNotFoundError(f"Staged Engram '{engram_id}' not found at {staged_dir}.")

        eff_ceiling = capability_ceiling if capability_ceiling is not None else self._capability_ceiling
        static_report = self.analyzer.analyze(
            staged_dir,
            agent_id=self.agent_id,
            capability_ceiling=eff_ceiling,
            settings_manager=self.settings_manager,
        )
        return self.test_runner.run_tests(
            staged_dir,
            agent_id=self.agent_id,
            timeout_sec=self._effective_timeout_sec(timeout_sec),
            static_report=static_report,
            capability_ceiling=eff_ceiling,
            settings_manager=self.settings_manager,
            write_receipt=True,
        )

    # ------------------------------------------------------------------
    # 1.4 Atomic Activation, Deferred Hot-Reload & Rollback
    # ------------------------------------------------------------------
    def _trigger_hot_reload(self, orchestrator: Optional[Any]) -> Tuple[bool, bool]:
        """Triggers per-agent reload, or sets `_pending_engram_reload = True` if `is_thinking`."""
        orch = orchestrator if orchestrator is not None else self._orchestrator
        if orch is None:
            return False, False
        if bool(getattr(orch, "is_thinking", False)):
            setattr(orch, "_pending_engram_reload", True)
            return False, True
        reload_fn = getattr(orch, "reload_engrams", None)
        if callable(reload_fn):
            reload_fn()
            return True, False
        # Graceful fallback for lightweight stub orchestrators
        organ_host = getattr(orch, "organ_host", None)
        if organ_host is not None and hasattr(organ_host, "reload"):
            organ_host.reload()
        cerebrum = getattr(orch, "cerebrum", None)
        if cerebrum is not None and hasattr(cerebrum, "reload_skills"):
            cerebrum.reload_skills()
        return True, False

    def activate(
        self,
        engram_id: str,
        *,
        orchestrator: Optional[Any] = None,
        capability_ceiling: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Atomically promotes a verified staged Engram into Tier 2 with `.rollback/<engram_id>/`."""
        self._assert_agent_can_forge()
        staged_dir = self.get_staged_dir(engram_id)
        if not os.path.isdir(staged_dir):
            raise FileNotFoundError(f"Staged Engram '{engram_id}' not found at {staged_dir}.")

        receipt = self._read_verification_receipt(staged_dir)
        if not receipt or not receipt.get("passed", False):
            raise ForgeVerificationError(
                f"Cannot activate '{engram_id}': missing passing {FORGE_VERIFICATION_FILE}. Run verify() first."
            )

        current_sha = compute_engram_tree_sha256(staged_dir)
        expected_sha = str(receipt.get("tree_sha256") or "")
        if not expected_sha or not hmac.compare_digest(current_sha, expected_sha):
            raise ForgeVerificationError(
                f"Cannot activate '{engram_id}': staged files changed since last verification "
                "(tree_sha256 mismatch). Re-run verify()."
            )

        # Re-check static & capability ceiling right before commit (fail closed if policy tightened)
        eff_ceiling = capability_ceiling if capability_ceiling is not None else self._capability_ceiling
        recheck = self.analyzer.analyze(
            staged_dir,
            agent_id=self.agent_id,
            capability_ceiling=eff_ceiling,
            settings_manager=self.settings_manager,
        )
        if not recheck.get("passed", False):
            err_msg = "; ".join(recheck.get("errors", []))
            if any("Capability ceiling violation" in e for e in recheck.get("errors", [])):
                raise EngramCapabilityError(f"Activation of '{engram_id}' blocked: {err_msg}")
            raise EngramGovernanceError(f"Activation of '{engram_id}' blocked: {err_msg}")

        manifest_path = os.path.join(staged_dir, "manifest.json")
        with open(manifest_path, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)

        tier_root = self.agent_engrams_dir
        os.makedirs(tier_root, exist_ok=True)
        commit_stage = os.path.join(tier_root, f".staging_{uuid.uuid4().hex[:12]}")
        try:
            _copy_engram_tree(staged_dir, commit_stage)
            # Strip staging-only verification receipt from the live directory
            copied_receipt = os.path.join(commit_stage, FORGE_VERIFICATION_FILE)
            if os.path.isfile(copied_receipt):
                os.remove(copied_receipt)

            live_sha = compute_engram_tree_sha256(commit_stage)
            live_path = self.engram_manager._atomic_commit_staged_dir(
                staging_dir=commit_stage,
                tier_root=tier_root,
                engram_id=engram_id,
                tier=EngramTier.AGENT_PRIVATE,
                manifest=manifest,
                agent_id=self.agent_id,
                enable_for_agent=True,
                preserve_rollback=True,
                extra_state_meta={
                    "forked_from_version": manifest.get("forked_from_version"),
                    "forked_from_tier": manifest.get("forked_from_tier"),
                    "forge_verification": {
                        "tree_sha256": live_sha,
                        "verified_at": receipt.get("verified_at", ""),
                        "ast_check": receipt.get("ast_check", {}),
                        "pytest_summary": receipt.get("pytest_summary", {}),
                    },
                },
            )
        finally:
            if os.path.exists(commit_stage):
                shutil.rmtree(commit_stage, ignore_errors=True)

        self.engram_manager.clear_quarantine(self.agent_id, engram_id)
        self.engram_manager.reset_engram_faults(self.agent_id, engram_id)
        self.engram_manager.enable_engram(self.agent_id, engram_id)
        self.engram_manager.unload_engram_modules(self.agent_id, engram_id)

        reloaded, deferred = self._trigger_hot_reload(orchestrator)
        rollback_available = os.path.isdir(os.path.join(self.rollback_root, engram_id))
        return {
            "status": "activated_deferred_reload" if deferred else "activated",
            "engram_id": engram_id,
            "version": manifest["version"],
            "live_path": live_path,
            "reloaded": reloaded,
            "deferred_reload": deferred,
            "rollback_available": rollback_available,
            "tree_sha256": live_sha,
        }

    def rollback(
        self,
        engram_id: str,
        *,
        orchestrator: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Restores prior `.rollback/<engram_id>/` revision or disables cleanly if none exists."""
        self._assert_agent_can_forge()
        if not is_valid_engram_id(engram_id):
            raise ValueError(f"Invalid engram_id: {engram_id!r}")

        restored_ver = self.engram_manager.restore_engram_rollback(self.agent_id, engram_id)
        if restored_ver is not None:
            self.engram_manager.clear_quarantine(self.agent_id, engram_id)
            self.engram_manager.reset_engram_faults(self.agent_id, engram_id)
            self.engram_manager.enable_engram(self.agent_id, engram_id)
            action_taken = "restored_rollback"
        else:
            self.engram_manager.disable_engram(self.agent_id, engram_id)
            self.engram_manager.unload_engram_modules(self.agent_id, engram_id)
            action_taken = "disabled_no_rollback"

        reloaded, deferred = self._trigger_hot_reload(orchestrator)
        return {
            "status": action_taken,
            "engram_id": engram_id,
            "restored_version": restored_ver,
            "reloaded": reloaded,
            "deferred_reload": deferred,
        }

    def status(self, engram_id: Optional[str] = None) -> Dict[str, Any]:
        """Reports staged workspaces, installed Tier 2 Engrams, quarantine/faults, and drift."""
        state = self.engram_manager.load_agent_state(self.agent_id)
        t2_map = self.engram_manager.discover_tier(EngramTier.AGENT_PRIVATE, agent_id=self.agent_id)
        quarantined_map = state.get("quarantined", {})
        faults_map = state.get("consecutive_faults", {})
        disabled_set = set(state.get("disabled_engrams", []))
        drift_by_id = {r.engram_id: r for r in self.engram_manager.check_upstream_drift(self.agent_id)}

        staged_entries: Dict[str, Dict[str, Any]] = {}
        if os.path.isdir(self.staging_root):
            for entry in sorted(os.scandir(self.staging_root), key=lambda e: e.name):
                if not entry.is_dir(follow_symlinks=False) or entry.name.startswith("."):
                    continue
                if engram_id and entry.name != engram_id:
                    continue
                receipt = self._read_verification_receipt(entry.path)
                try:
                    cur_sha = compute_engram_tree_sha256(entry.path)
                except Exception:
                    cur_sha = ""
                fresh_verified = bool(
                    receipt
                    and receipt.get("passed", False)
                    and cur_sha
                    and hmac.compare_digest(str(receipt.get("tree_sha256") or ""), cur_sha)
                )
                staged_entries[entry.name] = {
                    "engram_id": entry.name,
                    "staged_dir": entry.path,
                    "verified": fresh_verified,
                    "verified_at": receipt.get("verified_at", "") if receipt else "",
                    "tree_sha256": cur_sha,
                }

        installed_entries: Dict[str, Dict[str, Any]] = {}
        for eid, (live_path, manifest) in sorted(t2_map.items()):
            if engram_id and eid != engram_id:
                continue
            drift = drift_by_id.get(eid)
            installed_entries[eid] = {
                "engram_id": eid,
                "version": manifest.get("version", ""),
                "pillars": sorted(p for p, eps in (manifest.get("pillars") or {}).items() if eps),
                "required_capabilities": list(manifest.get("required_capabilities", [])),
                "enabled": eid not in disabled_set and eid not in quarantined_map,
                "quarantined": eid in quarantined_map,
                "quarantine_info": quarantined_map.get(eid),
                "consecutive_faults": int(faults_map.get(eid, 0)),
                "rollback_available": os.path.isdir(os.path.join(self.rollback_root, eid)),
                "upstream_drift": drift.message if drift is not None else "",
                "path": live_path,
            }

        return {
            "agent_id": self.agent_id,
            "staged": staged_entries,
            "installed": installed_entries,
        }

    # ------------------------------------------------------------------
    # 1.6 Consent-First Local Peer Export & Human-Confirmed Adoption
    # ------------------------------------------------------------------
    def _parse_rationale_sections(self, md_text: str) -> Tuple[str, str]:
        """Extracts rationale and known_limitations text from RATIONALE.md."""
        text = str(md_text or "").strip()
        if not text:
            return "", ""
        lim_match = re.search(r"(?im)^##\s*Known\s+Limitations\s*$", text)
        if lim_match:
            before = text[: lim_match.start()].strip()
            after = text[lim_match.end() :].strip()
            before = re.sub(r"(?im)^#\s+.*$", "", before, count=1).strip()
            before = re.sub(r"(?im)^##\s*Rationale\s*$", "", before, count=1).strip()
            return before, after
        cleaned = re.sub(r"(?im)^#\s+.*$", "", text, count=1).strip()
        cleaned = re.sub(r"(?im)^##\s*Rationale\s*$", "", cleaned, count=1).strip()
        return cleaned, ""

    def export_oap(
        self,
        engram_id: str,
        *,
        author_uid: str = "",
        rationale: str = "",
        known_limitations: str = "",
        from_staging: bool = False,
    ) -> Dict[str, Any]:
        """Exports a verified Tier 2 Engram as `.oap` + `VALIDATION_REPORT.json` to `engram_commons/`."""
        self._assert_agent_can_forge()
        if not is_valid_engram_id(engram_id):
            raise ValueError(f"Invalid engram_id: {engram_id!r}")

        if from_staging:
            src_dir = self.get_staged_dir(engram_id)
            if not os.path.isdir(src_dir):
                raise FileNotFoundError(f"Staged Engram '{engram_id}' not found at {src_dir}.")
            receipt = self._read_verification_receipt(src_dir)
            if not receipt or not receipt.get("passed", False):
                raise ForgeVerificationError(
                    f"Cannot export staged '{engram_id}': missing passing verification receipt."
                )
            cur_sha = compute_engram_tree_sha256(src_dir)
            if not hmac.compare_digest(str(receipt.get("tree_sha256") or ""), cur_sha):
                raise ForgeVerificationError(
                    f"Cannot export staged '{engram_id}': files modified since verification."
                )
            verification_meta = receipt
        else:
            t2_map = self.engram_manager.discover_tier(EngramTier.AGENT_PRIVATE, agent_id=self.agent_id)
            if engram_id not in t2_map:
                raise FileNotFoundError(
                    f"Installed Tier 2 Engram '{engram_id}' not found for agent '{self.agent_id}'."
                )
            src_dir = t2_map[engram_id][0]
            cur_sha = compute_engram_tree_sha256(src_dir)
            state = self.engram_manager.load_agent_state(self.agent_id)
            inst_meta = state.get("installed", {}).get(engram_id, {})
            verification_meta = inst_meta.get("forge_verification")
            if not isinstance(verification_meta, dict) or not hmac.compare_digest(
                str(verification_meta.get("tree_sha256") or ""), cur_sha
            ):
                # Also accept a matching fresh staged receipt if tree hashes are identical
                staged_cand = os.path.join(self.staging_root, engram_id)
                staged_rec = (
                    self._read_verification_receipt(staged_cand)
                    if os.path.isdir(staged_cand)
                    else None
                )
                if (
                    staged_rec
                    and staged_rec.get("passed", False)
                    and hmac.compare_digest(str(staged_rec.get("tree_sha256") or ""), cur_sha)
                ):
                    verification_meta = staged_rec
                else:
                    raise ForgeVerificationError(
                        f"Cannot export Tier 2 Engram '{engram_id}': missing verified digest matching installed files."
                    )

        with open(os.path.join(src_dir, "manifest.json"), "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
        active_pillars, pillar_errs = _extract_active_pillars(manifest)
        if pillar_errs:
            raise EngramGovernanceError("; ".join(pillar_errs))
        declared_caps, cap_errs = _extract_declared_capabilities(manifest)
        if cap_errs:
            raise EngramGovernanceError("; ".join(cap_errs))

        # Assemble RATIONALE.md + rationale + known_limitations and run Step 13 S2/S3 privacy gate
        existing_md = ""
        rat_file = os.path.join(src_dir, "RATIONALE.md")
        if os.path.isfile(rat_file):
            with open(rat_file, "r", encoding="utf-8") as rf:
                existing_md = rf.read()

        parsed_rat, parsed_lim = self._parse_rationale_sections(existing_md)
        eff_rationale = str(rationale or "").strip() or parsed_rat
        eff_limitations = str(known_limitations or "").strip() or parsed_lim

        if not eff_rationale:
            raise ValueError("Non-empty rationale (or RATIONALE.md) is required to export to engram_commons/.")

        if rationale or known_limitations or not existing_md.strip():
            final_rationale_md = (
                f"# {engram_id}\n\n"
                f"## Rationale\n{eff_rationale}\n\n"
                f"## Known Limitations\n{eff_limitations or 'None noted.'}\n"
            )
        else:
            final_rationale_md = existing_md

        # Fail-closed Step 13 S2/S3 Privacy Barrier over all outbound author-authored text
        outbound_text = "\n\n".join(
            part
            for part in (
                final_rationale_md,
                eff_rationale,
                eff_limitations,
                str(manifest.get("description") or ""),
                str(manifest.get("display_name") or ""),
            )
            if part
        )
        assert_s2_s3_privacy_clean(outbound_text, agent_id=self.agent_id)

        eff_author_uid = self._effective_author_uid(author_uid)
        version = str(manifest["version"])
        commons_dir = self.engram_manager.commons_dir
        os.makedirs(commons_dir, exist_ok=True)

        stem = f"{engram_id}-{version}"
        oap_path = os.path.abspath(os.path.join(commons_dir, f"{stem}.oap"))
        report_path = os.path.abspath(os.path.join(commons_dir, f"{stem}.VALIDATION_REPORT.json"))
        exported_at = datetime.now(timezone.utc).isoformat()

        ast_check = dict(verification_meta.get("ast_check") or {"passed": True, "errors": [], "warnings": []})
        pytest_summary = dict(verification_meta.get("pytest_summary") or {"passed": True})

        base_report: Dict[str, Any] = {
            "engram_id": engram_id,
            "version": version,
            "author_uid": eff_author_uid,
            "pillar": active_pillars[0] if len(active_pillars) == 1 else ",".join(active_pillars),
            "pillars": active_pillars,
            "declared_capabilities": declared_caps,
            "tree_sha256": cur_sha,
            "ast_check": ast_check,
            "pytest_summary": pytest_summary,
            "rationale": eff_rationale,
            "known_limitations": eff_limitations,
            "exported_at": exported_at,
            # Convenience summary fields for EngramManagerPanel's format_validation_report_summary
            "status": "PASSED" if (ast_check.get("passed") and pytest_summary.get("passed")) else "FAILED",
            "ok": bool(ast_check.get("passed") and pytest_summary.get("passed")),
            "passed": int(pytest_summary.get("passed_count", 0) or 0),
            "failed": int(pytest_summary.get("failed_count", 0) or 0),
            "summary": str(pytest_summary.get("summary") or ""),
        }

        with tempfile.TemporaryDirectory(prefix="openamity_forge_export_") as tmp_dir:
            bundle_dir = os.path.join(tmp_dir, engram_id)
            _copy_engram_tree(src_dir, bundle_dir)

            # Remove staging-only receipt if present
            bundle_receipt = os.path.join(bundle_dir, FORGE_VERIFICATION_FILE)
            if os.path.isfile(bundle_receipt):
                os.remove(bundle_receipt)

            # Update manifest author_uid if valid +OA- UID
            export_manifest = dict(manifest)
            if eff_author_uid.startswith("+OA-"):
                export_manifest["author_uid"] = eff_author_uid
            atomic_json_write(os.path.join(bundle_dir, "manifest.json"), export_manifest)
            _atomic_text_write(os.path.join(bundle_dir, "RATIONALE.md"), final_rationale_md)
            atomic_json_write(os.path.join(bundle_dir, "VALIDATION_REPORT.json"), base_report)

            pack_oap_archive(bundle_dir, oap_path, require_rationale=True)
            vres = verify_oap_archive(oap_path, require_rationale=True)
            if not vres.valid:
                try:
                    os.remove(oap_path)
                except OSError:
                    pass
                raise OapValidationError(f"Exported .oap failed verification: {vres.error}")

        oap_sha256 = compute_file_sha256(oap_path)
        sidecar_report = dict(base_report)
        sidecar_report["sha256"] = oap_sha256
        atomic_json_write(report_path, sidecar_report)

        return {
            "status": "exported",
            "engram_id": engram_id,
            "version": version,
            "author_uid": eff_author_uid,
            "oap_path": oap_path,
            "validation_report_path": report_path,
            "sha256": oap_sha256,
            "validation_report": sidecar_report,
        }

    def inspect_peer_oap(
        self,
        oap_path: str,
        *,
        viewer_uid: str = "",
    ) -> Dict[str, Any]:
        """Verifies a peer `.oap` + sidecar report and wraps untrusted peer rationales."""
        abs_oap = os.path.abspath(str(oap_path))
        info = inspect_oap_archive(abs_oap)
        actual_sha256 = compute_file_sha256(abs_oap) if os.path.isfile(abs_oap) else ""
        errors: List[str] = list(info.get("errors", []))
        valid = bool(info.get("valid", False))

        rationale_md = ""
        embedded_report: Optional[Dict[str, Any]] = None
        if os.path.isfile(abs_oap) and zipfile.is_zipfile(abs_oap):
            try:
                with zipfile.ZipFile(abs_oap, mode="r") as zf:
                    if "RATIONALE.md" in zf.namelist():
                        rationale_md = zf.read("RATIONALE.md").decode("utf-8", errors="replace")
                    if "VALIDATION_REPORT.json" in zf.namelist():
                        parsed = json.loads(zf.read("VALIDATION_REPORT.json").decode("utf-8"))
                        if isinstance(parsed, dict):
                            embedded_report = parsed
            except Exception as exc:
                errors.append(f"Failed reading archive metadata: {exc}")
                valid = False

        sidecar_path = (
            abs_oap[:-4] + ".VALIDATION_REPORT.json"
            if abs_oap.endswith(".oap")
            else abs_oap + ".VALIDATION_REPORT.json"
        )
        sidecar_report: Optional[Dict[str, Any]] = None
        if os.path.isfile(sidecar_path):
            try:
                with open(sidecar_path, "r", encoding="utf-8") as sf:
                    parsed = json.load(sf)
                if isinstance(parsed, dict):
                    sidecar_report = parsed
            except Exception as exc:
                errors.append(f"Corrupt sidecar VALIDATION_REPORT.json: {exc}")
                valid = False

        report = dict(sidecar_report or embedded_report or {})
        if sidecar_report and sidecar_report.get("sha256"):
            expected_sha = str(sidecar_report["sha256"])
            if not hmac.compare_digest(actual_sha256, expected_sha):
                valid = False
                errors.append(
                    f"Archive SHA-256 mismatch against VALIDATION_REPORT.json "
                    f"(actual={actual_sha256}, expected={expected_sha})."
                )

        author_uid = str(report.get("author_uid") or info.get("author_uid") or "").strip()
        eff_viewer = str(viewer_uid or "").strip()
        is_peer = (not eff_viewer) or (not author_uid) or (author_uid != eff_viewer)

        raw_rationale = str(report.get("rationale") or "")
        raw_limitations = str(report.get("known_limitations") or "")
        if not raw_rationale and rationale_md:
            raw_rationale, parsed_lim = self._parse_rationale_sections(rationale_md)
            if not raw_limitations:
                raw_limitations = parsed_lim

        if is_peer:
            wrapped_md = wrap_untrusted_peer_artifact(
                rationale_md,
                author_uid=author_uid or "UNKNOWN",
                artifact_type="engram_oap_rationale",
                provenance="peer_untrusted",
            )
            wrapped_rationale = wrap_untrusted_peer_artifact(
                raw_rationale,
                author_uid=author_uid or "UNKNOWN",
                artifact_type="engram_oap_rationale",
                provenance="peer_untrusted",
            )
            wrapped_limitations = wrap_untrusted_peer_artifact(
                raw_limitations,
                author_uid=author_uid or "UNKNOWN",
                artifact_type="engram_oap_rationale",
                provenance="peer_untrusted",
            )
        else:
            wrapped_md = rationale_md
            wrapped_rationale = raw_rationale
            wrapped_limitations = raw_limitations

        return {
            "valid": valid,
            "errors": errors,
            "oap_path": abs_oap,
            "sha256": actual_sha256,
            "engram_id": info.get("engram_id", ""),
            "version": info.get("version", ""),
            "author_uid": author_uid,
            "manifest": info.get("manifest", {}),
            "required_capabilities": info.get("required_capabilities", []),
            "pillars": info.get("pillars", {}),
            "validation_report": report,
            "rationale_md": wrapped_md,
            "rationale": wrapped_rationale,
            "known_limitations": wrapped_limitations,
            "is_peer": is_peer,
            "untrusted_wrapped": is_peer,
        }

    def adopt_peer_oap(
        self,
        oap_path: str,
        *,
        target_agent_id: str,
        human_confirmed: bool = False,
        settings_manager: Optional[Any] = None,
        capability_ceiling: Optional[Iterable[str]] = None,
    ) -> ResolvedEngram:
        """Installs a peer `.oap` into `target_agent_id`'s Tier 2 strictly with human confirmation."""
        if human_confirmed is not True:
            raise PermissionError(
                "Cross-agent .oap adoption requires explicit human confirmation "
                "(human_confirmed=True) in v0.4.x."
            )

        abs_oap = os.path.abspath(str(oap_path))
        vres = verify_oap_archive(abs_oap, require_rationale=True)
        if not vres.valid or not vres.manifest:
            raise OapValidationError(vres.error or "Invalid peer .oap archive.")

        # Verify sidecar SHA-256 if sidecar exists
        sidecar_path = (
            abs_oap[:-4] + ".VALIDATION_REPORT.json"
            if abs_oap.endswith(".oap")
            else abs_oap + ".VALIDATION_REPORT.json"
        )
        if os.path.isfile(sidecar_path):
            with open(sidecar_path, "r", encoding="utf-8") as sf:
                sidecar = json.load(sf)
            if isinstance(sidecar, dict) and sidecar.get("sha256"):
                actual_sha = compute_file_sha256(abs_oap)
                if not hmac.compare_digest(actual_sha, str(sidecar["sha256"])):
                    raise OapValidationError(
                        "Peer .oap SHA-256 does not match sidecar VALIDATION_REPORT.json."
                    )

        # Run ForgeStaticAnalyzer against target_agent_id's capability ceiling before install
        with tempfile.TemporaryDirectory(prefix="openamity_peer_adopt_") as tmp_dir:
            unpack_oap_archive(abs_oap, tmp_dir, require_rationale=True)
            analysis = self.analyzer.analyze(
                tmp_dir,
                agent_id=target_agent_id,
                capability_ceiling=capability_ceiling,
                settings_manager=settings_manager,
            )
            if not analysis.get("passed", False):
                err_msg = "; ".join(analysis.get("errors", []))
                if any("Capability ceiling violation" in e for e in analysis.get("errors", [])):
                    raise EngramCapabilityError(
                        f"Peer .oap adoption rejected for '{target_agent_id}': {err_msg}"
                    )
                raise EngramGovernanceError(
                    f"Peer .oap adoption rejected by static gate for '{target_agent_id}': {err_msg}"
                )

        return self.engram_manager.install_oap(
            abs_oap,
            EngramTier.AGENT_PRIVATE,
            agent_id=target_agent_id,
            actor="human",
            settings_manager=settings_manager,
            enable_for_agent=True,
        )
