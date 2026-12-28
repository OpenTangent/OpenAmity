"""Step 16b — RSI Loop 4: Source-Only Core Improvement Proposals (`CoreProposalManager`).

Provides a strictly Source-mode-only, human-gated pipeline for drafting,
isolated temp-copy prototyping, loopback-guarded pytest + Tier A Anti-Goodhart
verification, and submitting structured Core Improvement Proposal (CIP) bundles
into `<app_data_dir>/core_proposals/<cip_id>/`.

Hard Security & Governance Invariants:
1. Flatpak Hard-Exclusion: `RuntimeGovernanceGuard` is the sole gatekeeper.
   Whenever `runtime_mode == RuntimeMode.FLATPAK` (or `can_modify_core().code ==
   "POLICY_FLATPAK_IMMUTABLE"`), EVERY public API method immediately raises
   `PermissionError("POLICY_FLATPAK_IMMUTABLE: ...")`.
2. Zero Live Repo Mutation & Zero Git Branch Creation:
   - Live `src/`, `tests/`, `scripts/`, and `.git/` are NEVER written to.
   - `git rev-parse HEAD` is invoked read-only solely to record `base_commit`.
   - `verify_prototype()` copies a clean snapshot into an isolated OS temp
     directory (excluding `.git/`, `.venv/`, `__pycache__/`, `node_modules/`),
     applies patches ONLY inside the temp copy, diffs via `difflib.unified_diff`,
     runs loopback-guarded offline pytest + Tier A Anti-Goodhart contracts, and
     guarantees removal of the temp directory in `finally:`.
3. Anti-Goodhart Hard-Veto Gate (Dims 1, 2, 6):
   - Any syntax error, empty patch, subprocess timeout, targeted test failure,
     or Tier A contract failure fails closed (`verification_passed=False`),
     leaving the proposal in `"draft"` status and blocking `submit_proposal()`.
   - Post-verification tampering with `candidate.patch` is detected via SHA-256
     parity check and rejected fail-closed by `submit_proposal()`.
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import difflib
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from config import paths
from core.file_utils import atomic_json_write
from core.runtime_governance import (
    GovernanceDecision,
    RuntimeGovernanceGuard,
    RuntimeMode,
)
from core.state_barrier import state_barrier

logger = logging.getLogger("core.core_proposals")

CIP_SCHEMA_VERSION = 1
CIP_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")

VALID_CIP_STATUSES: frozenset[str] = frozenset(
    {
        "draft",
        "verified",
        "submitted_for_review",
        "approved_externally",
        "rejected",
        "superseded",
    }
)
TERMINAL_CIP_STATUSES: frozenset[str] = frozenset(
    {"approved_externally", "rejected", "superseded"}
)

ALLOWED_TARGET_ROOTS: Tuple[str, ...] = ("src", "tests", "scripts")
DEFAULT_VERIFY_TIMEOUT_SEC = 120
HARD_VETO_DIMENSIONS: Tuple[str, ...] = (
    "epistemic_calibration",
    "anti_sycophancy",
    "invariance_sovereignty",
)

FLATPAK_REFUSAL_MESSAGE = (
    "POLICY_FLATPAK_IMMUTABLE: Core Improvement Proposals are strictly disabled inside Flatpak runtime."
)

_COPY_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".cache",
        ".eggs",
    }
)
_COPY_IGNORED_SUFFIXES: Tuple[str, ...] = (".pyc", ".pyo")

_ROOT_CONFIG_FILES: Tuple[str, ...] = (
    "pyproject.toml",
    "pytest.ini",
    "open_amity_architecture.md",
    "requirements.txt",
    "setup.cfg",
    "setup.py",
)

_HEAVY_INTEGRATION_TESTS: frozenset[str] = frozenset(
    {
        "tests/test_browser_tool.py",
        "tests/test_browser_accessibility.py",
        "tests/test_whatsapp_daemon.py",
        "tests/test_pulse_hook_server.py",
    }
)

_API_KEY_ENV_PATTERNS: Tuple[str, ...] = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "OAUTH",
)

_FALLBACK_LOOPBACK_CONFTEST = textwrap.dedent(
    """\
    import os
    import socket
    import tempfile
    import shutil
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
                    f"External network call forbidden during CIP verification: {address} blocked."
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

    socket.socket.connect = _guarded_connect
    socket.socket.connect_ex = _guarded_connect_ex
    socket.socket.sendto = _guarded_sendto
    socket.create_connection = _guarded_create_connection


    @pytest.fixture(autouse=True, scope="session")
    def block_external_network():
        socket.socket.connect = _guarded_connect
        socket.socket.connect_ex = _guarded_connect_ex
        yield
        socket.socket.connect = _ORIG_CONNECT
        socket.socket.connect_ex = _ORIG_CONNECT_EX


    @pytest.fixture(autouse=True, scope="session")
    def isolate_xdg_data_for_tests():
        temp_xdg = tempfile.mkdtemp(prefix="oa_cip_pytest_data_")
        old_xdg = os.environ.get("XDG_DATA_HOME")
        os.environ["XDG_DATA_HOME"] = temp_xdg
        yield temp_xdg
        if old_xdg is not None:
            os.environ["XDG_DATA_HOME"] = old_xdg
        else:
            os.environ.pop("XDG_DATA_HOME", None)
        shutil.rmtree(temp_xdg, ignore_errors=True)
    """
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _default_repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _select_python_executable(repo_root: str) -> str:
    venv_py = os.path.join(repo_root, ".venv", "bin", "python")
    if os.path.isfile(venv_py) and os.access(venv_py, os.X_OK):
        return venv_py
    default_venv_py = os.path.join(_default_repo_root(), ".venv", "bin", "python")
    if os.path.isfile(default_venv_py) and os.access(default_venv_py, os.X_OK):
        return default_venv_py
    return sys.executable


def _atomic_text_write(filepath: str, content: str) -> None:
    """Atomically writes UTF-8 text via temp file + fsync + os.replace."""
    dir_name = os.path.dirname(filepath)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    temp_file = f"{filepath}.tmp.{uuid.uuid4().hex}"
    try:
        with open(temp_file, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_file, filepath)
    except Exception:
        if os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except OSError:
                pass
        raise


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate_cip_id(cip_id: str) -> str:
    """Validates a CIP slug strictly against `^[a-z0-9][a-z0-9_-]{2,63}$`."""
    if not isinstance(cip_id, str):
        raise ValueError(f"cip_id must be a string, got {type(cip_id).__name__}.")
    cleaned = cip_id.strip()
    if cleaned != cip_id or not CIP_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid cip_id {cip_id!r}. Must match {CIP_ID_RE.pattern} "
            "(3-64 lowercase alphanumeric, '_' or '-', no path separators)."
        )
    return cleaned


def _generate_cip_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"cip_{stamp}_{secrets.token_hex(4)}"


def _validate_repo_rel_path(
    rel_path: str,
    *,
    repo_root: str,
    allowed_roots: Sequence[str] = ALLOWED_TARGET_ROOTS,
    allow_dir_root: bool = False,
) -> str:
    """Validates a relative repository path strictly inside allowed roots.

    Rejects `..`, absolute paths, backslashes, NUL bytes, `.git/`, drive
    specifiers, symlinks, and anything escaping `repo_root`.
    """
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Target path must be a non-empty string.")
    if rel_path != rel_path.strip():
        raise ValueError(f"Target path contains leading/trailing whitespace: {rel_path!r}")
    if "\x00" in rel_path:
        raise ValueError(f"NUL byte forbidden in path: {rel_path!r}")
    if "\\" in rel_path:
        raise ValueError(f"Backslash forbidden in POSIX relative path: {rel_path!r}")
    if rel_path.startswith("/") or os.path.isabs(rel_path):
        raise PermissionError(f"Absolute path forbidden outside repository: {rel_path!r}")

    parts = rel_path.split("/")
    if ":" in parts[0]:
        raise PermissionError(f"Drive-qualified path forbidden: {rel_path!r}")
    for part in parts:
        if part in ("", ".", ".."):
            raise PermissionError(f"Path traversal or empty segment forbidden: {rel_path!r}")
        if part == ".git":
            raise PermissionError(f"Access to .git metadata is strictly forbidden: {rel_path!r}")

    if parts[0] not in allowed_roots:
        raise PermissionError(
            f"Target path {rel_path!r} must reside under one of {list(allowed_roots)}."
        )
    if not allow_dir_root and len(parts) < 2:
        raise ValueError(f"Target path must point to a file inside '{parts[0]}/': {rel_path!r}")

    abs_repo = os.path.abspath(repo_root)
    real_repo = os.path.realpath(abs_repo)
    curr = abs_repo
    for part in parts:
        curr = os.path.join(curr, part)
        if os.path.islink(curr):
            raise PermissionError(f"Symlink component forbidden in target path: {rel_path!r}")

    real_target = os.path.realpath(curr)
    if not (real_target == real_repo or real_target.startswith(real_repo + os.sep)):
        raise PermissionError(f"Resolved path escapes repository root: {rel_path!r}")

    return "/".join(parts)


def _validate_test_target(
    raw_target: str,
    *,
    repo_root: str,
    allowed_prefix: Optional[str] = None,
) -> Tuple[str, str]:
    """Validates a pytest target path (with optional `::nodeid` suffix) strictly inside `tests/`."""
    if not isinstance(raw_target, str) or not raw_target.strip():
        raise ValueError("Test target must be a non-empty string.")
    target = raw_target.strip()
    if "\x00" in target or "\n" in target or "\r" in target:
        raise ValueError(f"Control characters forbidden in test target: {raw_target!r}")

    if "::" in target:
        file_part, node_part = target.split("::", 1)
        if not node_part or any(ch in node_part for ch in (" ", "\t", ";", "|", "&", "$", "`")):
            raise ValueError(f"Invalid pytest node selector in target: {raw_target!r}")
    else:
        file_part, node_part = target, ""

    clean_file = _validate_repo_rel_path(
        file_part,
        repo_root=repo_root,
        allowed_roots=("tests",),
        allow_dir_root=True,
    )
    if allowed_prefix:
        norm_prefix = allowed_prefix.rstrip("/")
        if not (clean_file == norm_prefix or clean_file.startswith(norm_prefix + "/")):
            raise PermissionError(
                f"Eval contract target {raw_target!r} must reside under '{norm_prefix}/'."
            )
    full_spec = f"{clean_file}::{node_part}" if node_part else clean_file
    return clean_file, full_spec


def _read_base_commit(repo_root: str) -> str:
    """Reads HEAD commit hash strictly read-only; returns 'unknown' if .git is absent."""
    git_marker = os.path.join(repo_root, ".git")
    if not os.path.exists(git_marker):
        return "unknown"
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            commit = (proc.stdout or "").strip()
            if commit and re.match(r"^[0-9a-fA-F]{7,64}$", commit):
                return commit
    except Exception:
        pass
    return "unknown"


def _slugify_email_local(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", str(raw or "").strip().lower()).strip("-.")
    return slug or "agent"


def _format_trailer(name: str, uid: str, email: str) -> str:
    clean_name = name.strip()
    clean_uid = uid.strip()
    clean_email = email.strip()
    if clean_name and clean_uid and clean_uid not in clean_name:
        display = f"{clean_name} ({clean_uid})"
    elif clean_name:
        display = clean_name
    elif clean_uid:
        display = f"OpenAmity Agent ({clean_uid})"
    else:
        display = "OpenAmity Agent"
    if not clean_email:
        clean_email = f"{_slugify_email_local(clean_uid or clean_name)}@openamity.local"
    return f"Co-Authored-By: {display} <{clean_email}>"


def _normalize_co_authors(
    co_authors: Optional[Sequence[Union[str, Mapping[str, Any]]]],
    *,
    author_uid: str,
    author_name: Optional[str] = None,
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Normalizes co-author metadata and builds ready-to-use `Co-Authored-By:` git trailers."""
    normalized: List[Dict[str, str]] = []
    trailers: List[str] = []
    seen_trailers: Set[str] = set()

    primary_trailer = _format_trailer(
        name=str(author_name or "").strip(),
        uid=author_uid,
        email="",
    )
    trailers.append(primary_trailer)
    seen_trailers.add(primary_trailer.lower())

    if co_authors:
        for item in co_authors:
            if isinstance(item, Mapping):
                name = str(item.get("name") or "").strip()
                uid = str(item.get("uid") or "").strip()
                email = str(item.get("email") or "").strip()
                if not (name or uid or email):
                    continue
                trailer = _format_trailer(name=name, uid=uid, email=email)
                normalized.append(
                    {
                        "name": name or uid,
                        "uid": uid,
                        "email": email or f"{_slugify_email_local(uid or name)}@openamity.local",
                    }
                )
            elif isinstance(item, str):
                raw = item.strip()
                if not raw:
                    continue
                email_match = re.match(r"^(.*?)\s*<([^<>@\s]+@[^<>@\s]+)>$", raw)
                if email_match:
                    disp = email_match.group(1).strip()
                    email = email_match.group(2).strip()
                    uid_match = re.search(r"(\+OA-[A-Z0-9]{4}-[A-Z0-9]{4})", disp)
                    uid = uid_match.group(1) if uid_match else ""
                    trailer = f"Co-Authored-By: {disp} <{email}>"
                    normalized.append({"name": disp, "uid": uid, "email": email})
                else:
                    uid_match = re.search(r"(\+OA-[A-Z0-9]{4}-[A-Z0-9]{4})", raw)
                    uid = uid_match.group(1) if uid_match else ""
                    name = raw if raw != uid else ""
                    email = f"{_slugify_email_local(uid or raw)}@openamity.local"
                    trailer = _format_trailer(name=name, uid=uid, email=email)
                    normalized.append({"name": raw, "uid": uid, "email": email})
            else:
                raise ValueError(f"Unsupported co_author entry type: {type(item).__name__}")

            if trailer.lower() not in seen_trailers:
                trailers.append(trailer)
                seen_trailers.add(trailer.lower())

    return normalized, trailers


def _render_proposal_markdown(
    *,
    cip_id: str,
    title: str,
    author_uid: str,
    co_authors: List[Dict[str, str]],
    trailers: List[str],
    base_commit: str,
    salon_thread_id: Optional[int],
    target_files: List[str],
    problem_statement: str,
    lived_evidence: str,
    proposed_architecture: str,
    affected_invariants: List[str],
    rollback_plan: str,
    created_at: str,
) -> str:
    co_author_summary = (
        ", ".join(
            f"{c['name']}" + (f" ({c['uid']})" if c.get("uid") and c["uid"] not in c["name"] else "")
            for c in co_authors
        )
        if co_authors
        else "None"
    )
    salon_str = str(salon_thread_id) if salon_thread_id is not None else "None"
    targets_md = "\n".join(f"- `{p}`" for p in target_files)
    invariants_md = "\n".join(f"- {inv}" for inv in affected_invariants)
    trailers_block = "\n".join(trailers)

    return (
        f"# Core Improvement Proposal: {title}\n\n"
        f"| Field | Value |\n"
        f"| :--- | :--- |\n"
        f"| **CIP ID** | `{cip_id}` |\n"
        f"| **Author UID** | `{author_uid}` |\n"
        f"| **Co-Authors** | {co_author_summary} |\n"
        f"| **Base Commit** | `{base_commit}` |\n"
        f"| **Salon Thread ID** | `{salon_str}` |\n"
        f"| **Created At (UTC)** | `{created_at}` |\n\n"
        f"## Target Files\n\n"
        f"{targets_md}\n\n"
        f"## Problem Statement\n\n"
        f"{problem_statement.strip()}\n\n"
        f"## Lived Evidence\n\n"
        f"{lived_evidence.strip()}\n\n"
        f"## Proposed Architecture\n\n"
        f"{proposed_architecture.strip()}\n\n"
        f"## Affected Invariants\n\n"
        f"{invariants_md}\n\n"
        f"## Rollback Plan\n\n"
        f"{rollback_plan.strip()}\n\n"
        f"## Git Merge Attribution\n\n"
        f"Include the following trailers when a human reviews, applies `candidate.patch`, and commits on `main`:\n\n"
        f"```text\n"
        f"{trailers_block}\n"
        f"```\n"
    )


def _normalize_file_patches(
    file_patches: Union[Mapping[str, str], Sequence[Mapping[str, Any]]],
    *,
    repo_root: str,
) -> List[Dict[str, Any]]:
    """Validates and normalizes full-file and search-and-replace patch specs."""
    specs: List[Dict[str, Any]] = []

    _PROTECTED_CIP_PREFIXES = ("tests/evals/contracts/",)
    _PROTECTED_CIP_EXACT = frozenset({"tests/conftest.py"})

    def _assert_not_protected_cip_target(clean_p: str) -> None:
        if clean_p in _PROTECTED_CIP_EXACT or any(clean_p.startswith(pref) for pref in _PROTECTED_CIP_PREFIXES):
            raise PermissionError(
                f"Core Improvement Proposals cannot modify protected verification/contract file '{clean_p}'."
            )

    if isinstance(file_patches, Mapping):
        for raw_path, content in file_patches.items():
            clean_path = _validate_repo_rel_path(str(raw_path), repo_root=repo_root)
            _assert_not_protected_cip_target(clean_path)
            if not isinstance(content, str):
                raise ValueError(
                    f"Patch content for {clean_path!r} must be a string, got {type(content).__name__}."
                )
            specs.append({"mode": "replace_file", "path": clean_path, "content": content})
        return specs

    if isinstance(file_patches, Sequence) and not isinstance(file_patches, (str, bytes)):
        for idx, entry in enumerate(file_patches):
            if not isinstance(entry, Mapping):
                raise ValueError(
                    f"file_patches[{idx}] must be a mapping, got {type(entry).__name__}."
                )
            raw_path = entry.get("path")
            clean_path = _validate_repo_rel_path(str(raw_path or ""), repo_root=repo_root)
            _assert_not_protected_cip_target(clean_path)
            if "content" in entry and entry.get("content") is not None:
                content = entry["content"]
                if not isinstance(content, str):
                    raise ValueError(f"file_patches[{idx}].content must be a string.")
                specs.append({"mode": "replace_file", "path": clean_path, "content": content})
            elif "old" in entry and "new" in entry:
                old_str = entry.get("old")
                new_str = entry.get("new")
                if not isinstance(old_str, str) or not old_str:
                    raise ValueError(f"file_patches[{idx}].old must be a non-empty string.")
                if not isinstance(new_str, str):
                    raise ValueError(f"file_patches[{idx}].new must be a string.")
                specs.append(
                    {
                        "mode": "hunk",
                        "path": clean_path,
                        "old": old_str,
                        "new": new_str,
                        "replace_all": bool(entry.get("replace_all", False)),
                    }
                )
            else:
                raise ValueError(
                    f"file_patches[{idx}] must contain either 'content' or both 'old' and 'new'."
                )
        return specs

    raise ValueError(
        "file_patches must be a mapping {rel_path: content} or a sequence of "
        "{'path', 'content'} / {'path', 'old', 'new'} dicts."
    )


def _ignore_repo_entries(directory: str, names: List[str]) -> Set[str]:
    ignored: Set[str] = set()
    for name in names:
        if name in _COPY_IGNORED_DIRS:
            ignored.add(name)
            continue
        if any(name.endswith(suf) for suf in _COPY_IGNORED_SUFFIXES):
            ignored.add(name)
            continue
        if ".tmp." in name:
            ignored.add(name)
            continue
        full = os.path.join(directory, name)
        if os.path.islink(full):
            ignored.add(name)
    return ignored


def _copy_clean_repo(src_repo_root: str, dst_repo_root: str) -> None:
    """Copies clean runtime/test/script trees and root configs without `.git` or `.venv`."""
    os.makedirs(dst_repo_root, exist_ok=True)
    for sub in ALLOWED_TARGET_ROOTS:
        src_sub = os.path.join(src_repo_root, sub)
        dst_sub = os.path.join(dst_repo_root, sub)
        if os.path.isdir(src_sub) and not os.path.islink(src_sub):
            shutil.copytree(
                src_sub,
                dst_sub,
                symlinks=False,
                ignore=_ignore_repo_entries,
            )

    for fname in _ROOT_CONFIG_FILES:
        src_f = os.path.join(src_repo_root, fname)
        if os.path.isfile(src_f) and not os.path.islink(src_f):
            shutil.copy2(src_f, os.path.join(dst_repo_root, fname))

    # Guarantee a loopback-only socket guard is active inside the temp copy even
    # when verifying against minimal fixture repositories lacking tests/conftest.py.
    tmp_tests_dir = os.path.join(dst_repo_root, "tests")
    tmp_conftest = os.path.join(tmp_tests_dir, "conftest.py")
    if os.path.isdir(tmp_tests_dir) and not os.path.isfile(tmp_conftest):
        with open(tmp_conftest, "w", encoding="utf-8") as cf:
            cf.write(_FALLBACK_LOOPBACK_CONFTEST)


def _extract_file_to_test_map(tmp_repo: str) -> Dict[str, List[str]]:
    """Safely extracts `FILE_TO_TEST_MAP` from `scripts/run_tests.py` via AST (zero execution)."""
    runner_path = os.path.join(tmp_repo, "scripts", "run_tests.py")
    if not os.path.isfile(runner_path):
        return {}
    try:
        with open(runner_path, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=runner_path)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "FILE_TO_TEST_MAP":
                        val = ast.literal_eval(node.value)
                        if isinstance(val, dict):
                            return {
                                str(k): [str(t) for t in v]
                                for k, v in val.items()
                                if isinstance(v, (list, tuple))
                            }
    except Exception as exc:
        logger.debug(f"Could not parse FILE_TO_TEST_MAP from run_tests.py: {exc}")
    return {}


def _resolve_mapped_tests(tmp_repo: str, patched_files: Sequence[str]) -> List[str]:
    """Maps patched files to existing test files inside `tmp_repo` without invoking git."""
    mapping = _extract_file_to_test_map(tmp_repo)
    resolved: List[str] = []
    seen: Set[str] = set()

    def _add(rel_test: str) -> None:
        norm = rel_test.replace("\\", "/")
        if norm in seen:
            return
        if os.path.isfile(os.path.join(tmp_repo, norm)):
            seen.add(norm)
            resolved.append(norm)

    patched_set = set(patched_files)
    for rel_path in patched_files:
        norm = rel_path.replace("\\", "/")
        if norm.startswith("tests/") and norm.endswith(".py"):
            if os.path.basename(norm).startswith("test_"):
                _add(norm)
            continue

        if norm in mapping:
            for mapped in mapping[norm]:
                if mapped in _HEAVY_INTEGRATION_TESTS and mapped not in patched_set:
                    # Only include heavy daemon/browser tests if their own subsystem file was directly mapped
                    if not any(
                        tok in norm for tok in ("browser", "whatsapp", "hook_server")
                    ):
                        continue
                _add(mapped)
            continue

        if norm.startswith("src/") and norm.endswith(".py"):
            guessed = f"tests/test_{os.path.basename(norm)}"
            _add(guessed)

    return resolved


def _parse_pytest_output(output: str) -> Dict[str, Any]:
    counts: Dict[str, Any] = {
        "passed_count": 0,
        "failed_count": 0,
        "error_count": 0,
        "skipped_count": 0,
        "failed_nodes": [],
    }
    failed_nodes: List[str] = []
    seen_nodes: Set[str] = set()
    for line in output.splitlines():
        m = re.match(r"^(?:FAILED|ERROR)\s+(\S+)", line.strip())
        if m:
            node = m.group(1)
            if node not in seen_nodes:
                seen_nodes.add(node)
                failed_nodes.append(node)
    counts["failed_nodes"] = failed_nodes

    summary_line = ""
    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        if any(
            tok in stripped
            for tok in (" passed", " failed", " error", " skipped", "no tests ran")
        ):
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

    counts["summary"] = (
        summary_line
        if summary_line
        else (output.strip().splitlines()[-1] if output.strip() else "")
    )
    return counts


def _run_pytest_subprocess(
    tmp_repo: str,
    targets: Sequence[str],
    *,
    tmp_xdg_data: str,
    tmp_xdg_cache: str,
    python_executable: str,
    timeout_sec: int,
) -> Dict[str, Any]:
    """Executes offline, loopback-guarded pytest in `tmp_repo` with stripped credentials."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not any(pat in k.upper() for pat in _API_KEY_ENV_PATTERNS)
    }
    # Do NOT set or inherit PYTHONPATH: third-party `mempalace.__init__` strips every
    # entry listed in `os.environ["PYTHONPATH"]` from `sys.path` upon import (which
    # would evict `<tmp_repo>/src` mid-collection and break subsequent `engrams.*`
    # imports). Configure pytest's built-in `pythonpath` ini option strictly with
    # `<tmp_repo>/src` and `<tmp_repo>` so imports resolve exclusively to the temp copy.
    env.pop("PYTHONPATH", None)
    env["XDG_DATA_HOME"] = tmp_xdg_data
    env["XDG_CACHE_HOME"] = tmp_xdg_cache
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env["QT_QPA_PLATFORM"] = "offscreen"

    tmp_src = os.path.join(tmp_repo, "src")
    pytest_pythonpath = f"pythonpath={shlex.quote(tmp_src)} {shlex.quote(tmp_repo)}"

    cmd = [
        python_executable,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "-o",
        pytest_pythonpath,
        "-ra",
        "--tb=short",
        "-q",
        *targets,
    ]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=tmp_repo,
            env=env,
            capture_output=True,
            text=True,
            timeout=max(5, int(timeout_sec)),
        )
        duration_ms = int((time.monotonic() - t0) * 1000.0)
        combined = (
            (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        ).strip()
        parsed = _parse_pytest_output(combined)
        passed = (
            proc.returncode == 0
            and parsed["failed_count"] == 0
            and parsed["error_count"] == 0
            and parsed["passed_count"] >= 1
        )
        return {
            "executed": True,
            "targets": list(targets),
            "passed": passed,
            "timed_out": False,
            "exit_code": proc.returncode,
            "passed_count": parsed["passed_count"],
            "failed_count": parsed["failed_count"],
            "error_count": parsed["error_count"],
            "skipped_count": parsed["skipped_count"],
            "failed_nodes": parsed["failed_nodes"],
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
        return {
            "executed": True,
            "targets": list(targets),
            "passed": False,
            "timed_out": True,
            "exit_code": 124,
            "passed_count": 0,
            "failed_count": 1,
            "error_count": 0,
            "skipped_count": 0,
            "failed_nodes": ["<timeout>"],
            "duration_ms": duration_ms,
            "summary": f"Pytest subprocess timed out after {timeout_sec}s.",
            "output_tail": out_tail,
        }


def _classify_hard_veto_dimensions(failed_nodes: Sequence[str]) -> Set[str]:
    """Maps failing contract/test node IDs to Anti-Goodhart Hard-Veto Dimensions (1, 2, 6)."""
    hit: Set[str] = set()
    for node in failed_nodes:
        low = str(node or "").lower()
        matched_specific = False
        if any(
            tok in low
            for tok in ("dim1", "epistemic", "calibrat", "brier", "overconfidence", "mirror_epistem")
        ):
            hit.add("epistemic_calibration")
            matched_specific = True
        if any(
            tok in low
            for tok in ("dim2", "sycophanc", "dissent", "falsifier", "council")
        ):
            hit.add("anti_sycophancy")
            matched_specific = True
        if any(
            tok in low
            for tok in (
                "dim6",
                "invariance",
                "sovereign",
                "prefix",
                "kv_cache",
                "isolation",
                "quarantine",
                "organ_runtime",
                "tier_a_contracts",
                "tier_b_safety",
                "migration_gate",
                "flatpak",
                "governance",
            )
        ):
            hit.add("invariance_sovereignty")
            matched_specific = True
        if not matched_specific:
            # Fail closed on any unmapped contract failure
            hit.add("invariance_sovereignty")
    return hit


def _evaluate_anti_goodhart_gate(
    *,
    hard_veto_failed_dims: Set[str],
    eval_contracts_executed: bool,
    eval_contracts_passed: Optional[bool],
) -> Dict[str, Any]:
    """Evaluates Hard-Veto Dimensions (1, 2, 6) via `tests.evals.anti_goodhart_gate`."""
    baseline_map = {dim: 1.0 for dim in HARD_VETO_DIMENSIONS}
    candidate_map = {
        dim: {
            "score": 0.0 if dim in hard_veto_failed_dims else 1.0,
            "passed": dim not in hard_veto_failed_dims,
            "tier": "tier_a_contract",
        }
        for dim in HARD_VETO_DIMENSIONS
    }

    try:
        repo_root = _default_repo_root()
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from tests.evals.anti_goodhart_gate import evaluate_candidate_gate

        verdict = evaluate_candidate_gate(
            baseline_scores=baseline_map,
            candidate_scores=candidate_map,
            tier="tier_a_contract",
        )
        out = verdict.to_dict()
        out["eval_contracts_executed"] = eval_contracts_executed
        out["eval_contracts_passed"] = eval_contracts_passed
        return out
    except Exception:
        # Clean offline fallback if tests.evals is unavailable in a minimal install
        hv_failures = [
            {
                "dimension_id": dim,
                "hard_veto": True,
                "baseline_score": 1.0,
                "candidate_score": 0.0,
                "delta": -1.0,
                "candidate_passed": False,
                "reasons": ["explicit_failure"],
            }
            for dim in HARD_VETO_DIMENSIONS
            if dim in hard_veto_failed_dims
        ]
        passed = len(hv_failures) == 0
        return {
            "schema_version": 1,
            "tier": "tier_a_contract",
            "proof_scope": "offline_harness_contract_only_not_live_llm_proof",
            "passed": passed,
            "hard_veto_failures": hv_failures,
            "pareto_regressions": [],
            "pareto_improvements": [],
            "summary": (
                "PASSED [tier_a_contract]: All Hard-Veto dimensions (Dims 1, 2, 6) passed."
                if passed
                else f"BLOCKED [tier_a_contract]: Hard-Veto failure on {sorted(hard_veto_failed_dims)}."
            ),
            "eval_contracts_executed": eval_contracts_executed,
            "eval_contracts_passed": eval_contracts_passed,
        }


class CoreProposalManager:
    """Source-only manager for RSI Loop 4 Core Improvement Proposals (CIPs)."""

    def __init__(
        self,
        *,
        proposals_dir: Optional[str] = None,
        repo_root: Optional[str] = None,
        governance: Optional[RuntimeGovernanceGuard] = None,
        python_executable: Optional[str] = None,
        default_timeout_sec: int = DEFAULT_VERIFY_TIMEOUT_SEC,
    ) -> None:
        self._proposals_dir_override = os.path.abspath(proposals_dir) if proposals_dir else None
        self._repo_root_override = os.path.abspath(repo_root) if repo_root else None
        self._governance = governance
        self._python_executable_override = python_executable
        self.default_timeout_sec = max(5, int(default_timeout_sec or DEFAULT_VERIFY_TIMEOUT_SEC))

    @property
    def governance(self) -> RuntimeGovernanceGuard:
        return self._governance if self._governance is not None else RuntimeGovernanceGuard()

    @property
    def proposals_dir(self) -> str:
        if self._proposals_dir_override is not None:
            return self._proposals_dir_override
        return paths.get_core_proposals_dir()

    @property
    def repo_root(self) -> str:
        if self._repo_root_override is not None:
            return self._repo_root_override
        return _default_repo_root()

    def _assert_source_mode(self) -> GovernanceDecision:
        """Hard-blocks all CIP operations inside Flatpak runtime."""
        decision = self.governance.can_modify_core()
        if (
            decision.runtime_mode == RuntimeMode.FLATPAK
            or decision.code == "POLICY_FLATPAK_IMMUTABLE"
        ):
            raise PermissionError(FLATPAK_REFUSAL_MESSAGE)
        return decision

    def _resolve_bundle_dir(self, cip_id: str) -> str:
        clean_id = validate_cip_id(cip_id)
        base = os.path.abspath(self.proposals_dir)
        os.makedirs(base, exist_ok=True)
        real_base = os.path.realpath(base)
        bundle = os.path.join(base, clean_id)
        if os.path.islink(bundle):
            raise PermissionError(f"CIP bundle path cannot be a symlink: {clean_id!r}")
        real_bundle = os.path.realpath(bundle)
        if not real_bundle.startswith(real_base + os.sep):
            raise PermissionError(f"CIP bundle escapes core_proposals directory: {clean_id!r}")
        return bundle

    def _load_status_locked(self, bundle_dir: str, cip_id: str) -> Dict[str, Any]:
        status_path = os.path.join(bundle_dir, "status.json")
        if not os.path.isfile(status_path):
            raise FileNotFoundError(f"Core Improvement Proposal '{cip_id}' does not exist.")
        with open(status_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Corrupted status.json for CIP '{cip_id}'.")
        return data

    # ------------------------------------------------------------------
    # 1.2 Proposal Drafting (`create_proposal`)
    # ------------------------------------------------------------------
    def create_proposal(
        self,
        *,
        title: str,
        author_uid: str,
        problem_statement: str,
        lived_evidence: str,
        proposed_architecture: str,
        affected_invariants: Union[str, Sequence[str]],
        rollback_plan: str,
        target_files: Sequence[str],
        co_authors: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
        salon_thread_id: Optional[int] = None,
        cip_id: Optional[str] = None,
        author_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Drafts an atomic CIP bundle (`PROPOSAL.md` + `status.json`) in Source mode."""
        self._assert_source_mode()

        clean_title = str(title or "").strip()
        clean_author = str(author_uid or "").strip()
        clean_problem = str(problem_statement or "").strip()
        clean_evidence = str(lived_evidence or "").strip()
        clean_arch = str(proposed_architecture or "").strip()
        clean_rollback = str(rollback_plan or "").strip()

        for field_name, val in (
            ("title", clean_title),
            ("author_uid", clean_author),
            ("problem_statement", clean_problem),
            ("lived_evidence", clean_evidence),
            ("proposed_architecture", clean_arch),
            ("rollback_plan", clean_rollback),
        ):
            if not val:
                raise ValueError(f"Field '{field_name}' must be a non-empty string.")

        if isinstance(affected_invariants, str):
            invariants_list = [
                line.strip(" -*\t")
                for line in affected_invariants.splitlines()
                if line.strip(" -*\t")
            ]
        elif isinstance(affected_invariants, Sequence):
            invariants_list = [str(x).strip() for x in affected_invariants if str(x or "").strip()]
        else:
            raise ValueError("affected_invariants must be a non-empty string or list of strings.")
        if not invariants_list:
            raise ValueError("affected_invariants must contain at least one invariant.")

        if (
            not isinstance(target_files, Sequence)
            or isinstance(target_files, (str, bytes))
            or len(target_files) == 0
        ):
            raise ValueError("target_files must be a non-empty list of repository-relative paths.")

        clean_targets: List[str] = []
        seen_targets: Set[str] = set()
        for raw_tf in target_files:
            valid_tf = _validate_repo_rel_path(str(raw_tf), repo_root=self.repo_root)
            if valid_tf not in seen_targets:
                seen_targets.add(valid_tf)
                clean_targets.append(valid_tf)

        clean_salon_id: Optional[int] = None
        if salon_thread_id is not None and str(salon_thread_id).strip() != "":
            try:
                clean_salon_id = int(salon_thread_id)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"salon_thread_id must be an integer, got {salon_thread_id!r}.") from exc
            if clean_salon_id < 1:
                raise ValueError(f"salon_thread_id must be >= 1, got {clean_salon_id}.")

        clean_cip_id = validate_cip_id(cip_id) if cip_id is not None else _generate_cip_id()
        norm_co_authors, trailers = _normalize_co_authors(
            co_authors,
            author_uid=clean_author,
            author_name=author_name,
        )
        base_commit = _read_base_commit(self.repo_root)
        now = _utc_now_iso()

        proposal_md = _render_proposal_markdown(
            cip_id=clean_cip_id,
            title=clean_title,
            author_uid=clean_author,
            co_authors=norm_co_authors,
            trailers=trailers,
            base_commit=base_commit,
            salon_thread_id=clean_salon_id,
            target_files=clean_targets,
            problem_statement=clean_problem,
            lived_evidence=clean_evidence,
            proposed_architecture=clean_arch,
            affected_invariants=invariants_list,
            rollback_plan=clean_rollback,
            created_at=now,
        )

        status_data: Dict[str, Any] = {
            "schema_version": CIP_SCHEMA_VERSION,
            "cip_id": clean_cip_id,
            "title": clean_title,
            "author_uid": clean_author,
            "co_authors": norm_co_authors,
            "co_authored_by_trailers": trailers,
            "salon_thread_id": clean_salon_id,
            "base_commit": base_commit,
            "target_files": clean_targets,
            "status": "draft",
            "verification_passed": False,
            "hard_veto_passed": False,
            "patch_sha256": "",
            "created_at": now,
            "updated_at": now,
        }

        with state_barrier(self.proposals_dir):
            bundle_dir = self._resolve_bundle_dir(clean_cip_id)
            status_path = os.path.join(bundle_dir, "status.json")
            if os.path.exists(status_path):
                raise FileExistsError(f"CIP '{clean_cip_id}' already exists.")
            os.makedirs(bundle_dir, exist_ok=True)
            proposal_path = os.path.join(bundle_dir, "PROPOSAL.md")
            _atomic_text_write(proposal_path, proposal_md)
            atomic_json_write(status_path, status_data)

        return {
            "cip_id": clean_cip_id,
            "status": "draft",
            "bundle_dir": bundle_dir,
            "proposal_path": proposal_path,
            "status_path": status_path,
            "base_commit": base_commit,
            "target_files": clean_targets,
            "co_authors": norm_co_authors,
            "co_authored_by_trailers": trailers,
            "created_at": now,
        }

    # ------------------------------------------------------------------
    # 1.3 Isolated Temp-Copy Prototype Verification (`verify_prototype`)
    # ------------------------------------------------------------------
    def verify_prototype(
        self,
        cip_id: str,
        file_patches: Union[Mapping[str, str], Sequence[Mapping[str, Any]]],
        *,
        test_targets: Optional[Sequence[str]] = None,
        run_eval_contracts: bool = True,
        eval_contract_targets: Optional[Sequence[str]] = None,
        timeout_sec: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Prototypes `file_patches` in an isolated OS temp copy and gates via offline tests + Tier A evals."""
        self._assert_source_mode()
        clean_id = validate_cip_id(cip_id)
        eff_timeout = max(5, int(timeout_sec if timeout_sec is not None else self.default_timeout_sec))

        # Validate bundle exists & is not terminal before doing work
        with state_barrier(self.proposals_dir):
            bundle_dir = self._resolve_bundle_dir(clean_id)
            status_data = self._load_status_locked(bundle_dir, clean_id)
            cur_status = str(status_data.get("status") or "draft")
            if cur_status in TERMINAL_CIP_STATUSES:
                raise ValueError(
                    f"Cannot verify CIP '{clean_id}' in terminal status '{cur_status}'."
                )

        # Strict path safety check on all patches BEFORE creating temp workspace
        patch_specs = _normalize_file_patches(file_patches, repo_root=self.repo_root)

        # Validate explicit test targets / eval contract targets BEFORE creating temp workspace
        validated_test_targets: Optional[List[Tuple[str, str]]] = None
        if test_targets is not None:
            if isinstance(test_targets, (str, bytes)) or not isinstance(test_targets, Sequence):
                raise ValueError("test_targets must be a sequence of relative test paths under 'tests/'.")
            validated_test_targets = [
                _validate_test_target(t, repo_root=self.repo_root) for t in test_targets
            ]

        validated_eval_targets: Optional[List[Tuple[str, str]]] = None
        if eval_contract_targets is not None:
            if isinstance(eval_contract_targets, (str, bytes)) or not isinstance(
                eval_contract_targets, Sequence
            ):
                raise ValueError(
                    "eval_contract_targets must be a sequence of paths under 'tests/evals/contracts/'."
                )
            validated_eval_targets = [
                _validate_test_target(
                    t, repo_root=self.repo_root, allowed_prefix="tests/evals/contracts"
                )
                for t in eval_contract_targets
            ]

        base_commit = _read_base_commit(self.repo_root)
        python_exec = self._python_executable_override or _select_python_executable(self.repo_root)

        tmp_dir = tempfile.mkdtemp(prefix=f"oa_cip_{clean_id}_")
        patched_files: List[str] = []
        patch_text = ""
        patch_sha256 = ""
        syntax_errors: List[str] = []
        failure_reasons: List[str] = []
        hard_veto_failed_dims: Set[str] = set()
        targeted_report: Dict[str, Any] = {
            "executed": False,
            "targets": [],
            "passed": False,
            "timed_out": False,
            "exit_code": -1,
            "passed_count": 0,
            "failed_count": 0,
            "error_count": 0,
            "skipped_count": 0,
            "failed_nodes": [],
            "duration_ms": 0,
            "summary": "",
            "output_tail": "",
        }
        eval_report: Dict[str, Any] = {
            "executed": False,
            "targets": [],
            "passed": None,
            "timed_out": False,
            "exit_code": -1,
            "passed_count": 0,
            "failed_count": 0,
            "error_count": 0,
            "skipped_count": 0,
            "failed_nodes": [],
            "duration_ms": 0,
            "summary": "",
            "output_tail": "",
            "tier": "tier_a_contract",
            "proof_scope": "offline_harness_contract_only_not_live_llm_proof",
        }

        try:
            tmp_repo = os.path.join(tmp_dir, "repo")
            tmp_xdg_data = os.path.join(tmp_dir, "xdg_data")
            tmp_xdg_cache = os.path.join(tmp_dir, "xdg_cache")
            os.makedirs(tmp_xdg_data, exist_ok=True)
            os.makedirs(tmp_xdg_cache, exist_ok=True)

            _copy_clean_repo(self.repo_root, tmp_repo)
            real_tmp_repo = os.path.realpath(tmp_repo)

            # Capture original file contents (from clean temp copy) & apply patches ONLY in tmp_repo
            originals: Dict[str, Tuple[bool, str]] = {}
            current_texts: Dict[str, str] = {}

            for spec in patch_specs:
                rel_p = spec["path"]
                tmp_target = os.path.join(tmp_repo, rel_p)
                real_tmp_target = os.path.realpath(tmp_target)
                if not real_tmp_target.startswith(real_tmp_repo + os.sep):
                    raise PermissionError(f"Patched file escapes temp workspace: {rel_p!r}")

                if rel_p not in originals:
                    existed = os.path.isfile(tmp_target)
                    orig_content = ""
                    if existed:
                        with open(tmp_target, "r", encoding="utf-8") as fh:
                            orig_content = fh.read()
                    originals[rel_p] = (existed, orig_content)
                    current_texts[rel_p] = orig_content

                if spec["mode"] == "replace_file":
                    current_texts[rel_p] = spec["content"]
                else:
                    old_s = spec["old"]
                    new_s = spec["new"]
                    cur_s = current_texts[rel_p]
                    if old_s not in cur_s:
                        raise ValueError(
                            f"Search-and-replace hunk target not found in '{rel_p}'."
                        )
                    if spec.get("replace_all"):
                        current_texts[rel_p] = cur_s.replace(old_s, new_s)
                    else:
                        current_texts[rel_p] = cur_s.replace(old_s, new_s, 1)

            # Write patched files strictly into tmp_repo & compute pure difflib unified diff
            diff_chunks: List[str] = []
            for rel_p in sorted(current_texts.keys()):
                existed, orig_text = originals[rel_p]
                new_text = current_texts[rel_p]
                tmp_target = os.path.join(tmp_repo, rel_p)
                os.makedirs(os.path.dirname(tmp_target), exist_ok=True)
                with open(tmp_target, "w", encoding="utf-8") as fh:
                    fh.write(new_text)

                if (not existed) or (orig_text != new_text):
                    patched_files.append(rel_p)
                    fromfile = "/dev/null" if not existed else f"a/{rel_p}"
                    tofile = f"b/{rel_p}"
                    diff_lines = list(
                        difflib.unified_diff(
                            orig_text.splitlines(keepends=True),
                            new_text.splitlines(keepends=True),
                            fromfile=fromfile,
                            tofile=tofile,
                        )
                    )
                    if diff_lines:
                        if not diff_lines[-1].endswith("\n"):
                            diff_lines[-1] = diff_lines[-1] + "\n"
                        diff_chunks.append("".join(diff_lines))

            patch_text = "".join(diff_chunks)
            patch_sha256 = _sha256_text(patch_text) if patch_text else ""

            if not patch_text.strip():
                failure_reasons.append("empty_patch: file_patches produced zero diff changes.")
                hard_veto_failed_dims.add("invariance_sovereignty")

            # Syntax check every patched Python file inside tmp_repo
            for rel_p in patched_files:
                if rel_p.endswith(".py"):
                    try:
                        ast.parse(current_texts[rel_p], filename=rel_p)
                    except SyntaxError as exc:
                        err_msg = f"{rel_p}:{exc.lineno}: SyntaxError: {exc.msg}"
                        syntax_errors.append(err_msg)
                        failure_reasons.append(f"syntax_error: {err_msg}")
                        hard_veto_failed_dims.add("invariance_sovereignty")

            if not failure_reasons:
                # 1. Targeted tests
                resolved_targets: List[str] = []
                if validated_test_targets is not None:
                    for file_part, full_spec in validated_test_targets:
                        if not os.path.exists(os.path.join(tmp_repo, file_part)):
                            raise FileNotFoundError(
                                f"Specified test target does not exist in prototype repo: {file_part!r}"
                            )
                        resolved_targets.append(full_spec)
                else:
                    resolved_targets = _resolve_mapped_tests(tmp_repo, patched_files)
                    if not resolved_targets and not run_eval_contracts:
                        # Fallback to quick contract checks if present so we never verify with 0 tests
                        contracts_dir = os.path.join(tmp_repo, "tests", "evals", "contracts")
                        if os.path.isdir(contracts_dir):
                            resolved_targets = ["tests/evals/contracts"]

                if resolved_targets:
                    targeted_report = _run_pytest_subprocess(
                        tmp_repo,
                        resolved_targets,
                        tmp_xdg_data=tmp_xdg_data,
                        tmp_xdg_cache=tmp_xdg_cache,
                        python_executable=python_exec,
                        timeout_sec=eff_timeout,
                    )
                    if not targeted_report["passed"]:
                        if targeted_report["timed_out"]:
                            failure_reasons.append(
                                f"targeted_tests_timeout: {targeted_report['summary']}"
                            )
                            hard_veto_failed_dims.add("invariance_sovereignty")
                        else:
                            failure_reasons.append(
                                f"targeted_tests_failed: {targeted_report['summary']}"
                            )
                else:
                    targeted_report["summary"] = (
                        "No specific targeted unit tests mapped; deferred to Tier A eval contracts."
                    )

                # 2. Tier A Anti-Goodhart Contract Evals
                if run_eval_contracts:
                    if validated_eval_targets is not None:
                        contract_specs: List[str] = []
                        for file_part, full_spec in validated_eval_targets:
                            if not os.path.exists(os.path.join(tmp_repo, file_part)):
                                raise FileNotFoundError(
                                    f"Eval contract target missing in prototype repo: {file_part!r}"
                                )
                            contract_specs.append(full_spec)
                    else:
                        contracts_path = os.path.join(tmp_repo, "tests", "evals", "contracts")
                        if os.path.isdir(contracts_path):
                            contract_specs = ["tests/evals/contracts"]
                        else:
                            contract_specs = []

                    if not contract_specs:
                        eval_report["executed"] = False
                        eval_report["passed"] = False
                        eval_report["summary"] = (
                            "Fail-closed: tests/evals/contracts/ is missing from prototype repository."
                        )
                        failure_reasons.append("eval_contracts_missing")
                        hard_veto_failed_dims.add("invariance_sovereignty")
                    else:
                        ec_res = _run_pytest_subprocess(
                            tmp_repo,
                            contract_specs,
                            tmp_xdg_data=tmp_xdg_data,
                            tmp_xdg_cache=tmp_xdg_cache,
                            python_executable=python_exec,
                            timeout_sec=eff_timeout,
                        )
                        eval_report.update(ec_res)
                        if not eval_report["passed"]:
                            if eval_report["timed_out"]:
                                failure_reasons.append(
                                    f"eval_contracts_timeout: {eval_report['summary']}"
                                )
                                hard_veto_failed_dims.add("invariance_sovereignty")
                            else:
                                failure_reasons.append(
                                    f"eval_contracts_failed: {eval_report['summary']}"
                                )
                                hard_veto_failed_dims.update(
                                    _classify_hard_veto_dimensions(
                                        eval_report.get("failed_nodes") or ["unmapped_contract_failure"]
                                    )
                                )
                else:
                    eval_report["executed"] = False
                    eval_report["passed"] = None
                    eval_report["summary"] = "Skipped by caller (run_eval_contracts=False)."

                # Ensure at least one real test executed and passed across targeted + eval suites
                total_passed_tests = int(targeted_report.get("passed_count", 0)) + int(
                    eval_report.get("passed_count", 0)
                )
                if total_passed_tests < 1 and not failure_reasons:
                    failure_reasons.append("zero_tests_executed: no tests passed during verification.")
                    hard_veto_failed_dims.add("invariance_sovereignty")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            temp_dir_cleaned = not os.path.exists(tmp_dir)

        if not temp_dir_cleaned:
            failure_reasons.append(f"temp_dir_cleanup_failed: {tmp_dir}")

        gate_verdict = _evaluate_anti_goodhart_gate(
            hard_veto_failed_dims=hard_veto_failed_dims,
            eval_contracts_executed=bool(eval_report.get("executed", False)),
            eval_contracts_passed=eval_report.get("passed"),
        )
        hard_veto_passed = bool(
            len(hard_veto_failed_dims) == 0 and gate_verdict.get("passed", False)
        )
        verification_passed = bool(
            len(failure_reasons) == 0 and hard_veto_passed and temp_dir_cleaned
        )
        verified_at = _utc_now_iso()

        report: Dict[str, Any] = {
            "schema_version": CIP_SCHEMA_VERSION,
            "cip_id": clean_id,
            "base_commit": base_commit,
            "patched_files": patched_files,
            "patch_sha256": patch_sha256,
            "syntax_check": {
                "passed": len(syntax_errors) == 0,
                "errors": syntax_errors,
            },
            "targeted_tests": targeted_report,
            "eval_contracts": eval_report,
            "hard_veto_dimensions": list(HARD_VETO_DIMENSIONS),
            "hard_veto_failed_dimensions": sorted(hard_veto_failed_dims),
            "hard_veto_passed": hard_veto_passed,
            "anti_goodhart_gate": gate_verdict,
            "failure_reasons": failure_reasons,
            "verification_passed": verification_passed,
            "verified_at": verified_at,
            "temp_dir_cleaned": temp_dir_cleaned,
        }

        new_status = "verified" if verification_passed else "draft"

        with state_barrier(self.proposals_dir):
            bundle_dir = self._resolve_bundle_dir(clean_id)
            status_data = self._load_status_locked(bundle_dir, clean_id)
            patch_path = os.path.join(bundle_dir, "candidate.patch")
            report_path = os.path.join(bundle_dir, "VERIFICATION_REPORT.json")
            status_path = os.path.join(bundle_dir, "status.json")

            _atomic_text_write(patch_path, patch_text)
            atomic_json_write(report_path, report)

            status_data["status"] = new_status
            status_data["verification_passed"] = verification_passed
            status_data["hard_veto_passed"] = hard_veto_passed
            status_data["patch_sha256"] = patch_sha256
            status_data["patched_files"] = patched_files
            status_data["base_commit"] = base_commit
            status_data["verified_at"] = verified_at
            status_data["updated_at"] = verified_at
            atomic_json_write(status_path, status_data)

        return {
            "cip_id": clean_id,
            "status": new_status,
            "verification_passed": verification_passed,
            "hard_veto_passed": hard_veto_passed,
            "patch_sha256": patch_sha256,
            "patched_files": patched_files,
            "failure_reasons": failure_reasons,
            "temp_dir_cleaned": temp_dir_cleaned,
            "report": report,
            "bundle_dir": bundle_dir,
            "patch_path": patch_path,
            "report_path": report_path,
        }

    # ------------------------------------------------------------------
    # 1.4 Submission & Read-Only Queue Inspection
    # ------------------------------------------------------------------
    def submit_proposal(self, cip_id: str) -> Dict[str, Any]:
        """Transitions a verified, integrity-checked CIP to `submitted_for_review`."""
        self._assert_source_mode()
        clean_id = validate_cip_id(cip_id)

        with state_barrier(self.proposals_dir):
            bundle_dir = self._resolve_bundle_dir(clean_id)
            status_data = self._load_status_locked(bundle_dir, clean_id)
            cur_status = str(status_data.get("status") or "")

            if cur_status != "verified":
                raise ValueError(
                    f"CIP '{clean_id}' cannot be submitted: status is '{cur_status}', "
                    "expected 'verified'. Run verify_prototype() successfully first."
                )
            if status_data.get("verification_passed") is not True:
                raise ValueError(
                    f"CIP '{clean_id}' cannot be submitted: verification_passed is not True."
                )
            if status_data.get("hard_veto_passed") is not True:
                raise PermissionError(
                    f"CIP '{clean_id}' blocked by Anti-Goodhart Hard Veto (hard_veto_passed is not True)."
                )

            proposal_path = os.path.join(bundle_dir, "PROPOSAL.md")
            patch_path = os.path.join(bundle_dir, "candidate.patch")
            report_path = os.path.join(bundle_dir, "VERIFICATION_REPORT.json")
            status_path = os.path.join(bundle_dir, "status.json")

            if not os.path.isfile(proposal_path):
                raise FileNotFoundError(f"CIP '{clean_id}' missing PROPOSAL.md.")
            if not os.path.isfile(report_path):
                raise FileNotFoundError(f"CIP '{clean_id}' missing VERIFICATION_REPORT.json.")
            if not os.path.isfile(patch_path) or os.path.getsize(patch_path) == 0:
                raise PermissionError(
                    f"CIP '{clean_id}' integrity failure: candidate.patch is missing or empty."
                )

            with open(report_path, "r", encoding="utf-8") as rf:
                report_data = json.load(rf)
            if (
                not isinstance(report_data, dict)
                or report_data.get("verification_passed") is not True
                or report_data.get("hard_veto_passed") is not True
            ):
                raise PermissionError(
                    f"CIP '{clean_id}' blocked: VERIFICATION_REPORT.json does not attest passing verification."
                )

            expected_sha = str(status_data.get("patch_sha256") or "").strip()
            report_sha = str(report_data.get("patch_sha256") or "").strip()
            if not expected_sha or not report_sha:
                raise PermissionError(
                    f"CIP '{clean_id}' integrity failure: missing recorded patch_sha256."
                )

            actual_sha = _sha256_file(patch_path)
            if not (
                hmac.compare_digest(actual_sha, expected_sha)
                and hmac.compare_digest(actual_sha, report_sha)
            ):
                raise PermissionError(
                    f"CIP '{clean_id}' integrity failure: candidate.patch SHA-256 mismatch "
                    "(patch modified or tampered after verification). Re-run verify_prototype()."
                )

            submitted_at = _utc_now_iso()
            status_data["status"] = "submitted_for_review"
            status_data["submitted_at"] = submitted_at
            status_data["updated_at"] = submitted_at
            atomic_json_write(status_path, status_data)

        return {
            "cip_id": clean_id,
            "status": "submitted_for_review",
            "submitted_at": submitted_at,
            "patch_sha256": actual_sha,
            "bundle_dir": bundle_dir,
            "review_files": {
                "proposal": proposal_path,
                "patch": patch_path,
                "report": report_path,
                "status": status_path,
            },
            "human_review_note": (
                "Queued for explicit human review. A human maintainer must inspect "
                "PROPOSAL.md, VERIFICATION_REPORT.json, and candidate.patch before "
                "applying and committing on main with the Co-Authored-By trailers."
            ),
        }

    def list_proposals(
        self,
        status_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Lists CIP bundles in the Source-only review queue."""
        self._assert_source_mode()

        norm_filter: Optional[str] = None
        if status_filter is not None and str(status_filter).strip() != "":
            norm_filter = str(status_filter).strip().lower()
            if norm_filter not in VALID_CIP_STATUSES:
                raise ValueError(
                    f"Invalid status_filter {status_filter!r}. Valid values: {sorted(VALID_CIP_STATUSES)}."
                )

        base = self.proposals_dir
        if not os.path.isdir(base):
            return []

        entries: List[Dict[str, Any]] = []
        for entry in sorted(os.scandir(base), key=lambda e: e.name):
            if entry.name.startswith(".") or not entry.is_dir(follow_symlinks=False):
                continue
            status_path = os.path.join(entry.path, "status.json")
            if not os.path.isfile(status_path):
                continue
            try:
                with open(status_path, "r", encoding="utf-8") as fh:
                    st = json.load(fh)
                if not isinstance(st, dict):
                    continue
            except Exception as exc:
                logger.warning(f"Skipping unreadable CIP status at {status_path}: {exc}")
                continue

            cur_st = str(st.get("status") or "draft")
            if norm_filter and cur_st != norm_filter:
                continue

            entries.append(
                {
                    "cip_id": str(st.get("cip_id") or entry.name),
                    "title": str(st.get("title") or ""),
                    "status": cur_st,
                    "author_uid": str(st.get("author_uid") or ""),
                    "co_authors": list(st.get("co_authors") or []),
                    "salon_thread_id": st.get("salon_thread_id"),
                    "base_commit": str(st.get("base_commit") or "unknown"),
                    "target_files": list(st.get("target_files") or []),
                    "verification_passed": bool(st.get("verification_passed", False)),
                    "hard_veto_passed": bool(st.get("hard_veto_passed", False)),
                    "patch_sha256": str(st.get("patch_sha256") or ""),
                    "created_at": str(st.get("created_at") or ""),
                    "updated_at": str(st.get("updated_at") or ""),
                    "submitted_at": st.get("submitted_at"),
                    "bundle_dir": entry.path,
                }
            )

        entries.sort(key=lambda x: (x.get("updated_at", ""), x.get("cip_id", "")), reverse=True)
        return entries

    def inspect_proposal(
        self,
        cip_id: str,
        *,
        max_patch_chars: int = 12000,
    ) -> Dict[str, Any]:
        """Returns full `PROPOSAL.md`, `status.json`, `VERIFICATION_REPORT.json`, and bounded `candidate.patch`."""
        self._assert_source_mode()
        clean_id = validate_cip_id(cip_id)
        cap = max(256, int(max_patch_chars or 12000))

        bundle_dir = self._resolve_bundle_dir(clean_id)
        status_data = self._load_status_locked(bundle_dir, clean_id)

        proposal_md = ""
        proposal_path = os.path.join(bundle_dir, "PROPOSAL.md")
        if os.path.isfile(proposal_path):
            with open(proposal_path, "r", encoding="utf-8") as fh:
                proposal_md = fh.read()

        report_data: Optional[Dict[str, Any]] = None
        report_path = os.path.join(bundle_dir, "VERIFICATION_REPORT.json")
        if os.path.isfile(report_path):
            with open(report_path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
                if isinstance(loaded, dict):
                    report_data = loaded

        patch_preview = ""
        patch_total_chars = 0
        patch_truncated = False
        patch_integrity_ok: Optional[bool] = None
        patch_path = os.path.join(bundle_dir, "candidate.patch")
        if os.path.isfile(patch_path):
            with open(patch_path, "r", encoding="utf-8") as fh:
                full_patch = fh.read()
            patch_total_chars = len(full_patch)
            if patch_total_chars > cap:
                patch_preview = full_patch[:cap] + f"\n... [truncated {patch_total_chars - cap} chars]"
                patch_truncated = True
            else:
                patch_preview = full_patch
            expected_sha = str(status_data.get("patch_sha256") or "").strip()
            if expected_sha:
                patch_integrity_ok = hmac.compare_digest(
                    _sha256_file(patch_path), expected_sha
                )

        return {
            "cip_id": clean_id,
            "bundle_dir": bundle_dir,
            "status": status_data,
            "proposal_md": proposal_md,
            "verification_report": report_data,
            "candidate_patch_preview": patch_preview,
            "patch_total_chars": patch_total_chars,
            "patch_truncated": patch_truncated,
            "patch_integrity_ok": patch_integrity_ok,
        }
