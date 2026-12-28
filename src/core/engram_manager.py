"""3-Tier Sovereign Engram Manager for Open Amity v0.4.0+.

Implements:
- 3-Tier Sovereign Overlay: Tier 2 (Agent-Private) > Tier 1 (Host-Shared, per-agent opt-in)
  > Tier 0 (System Core), with non-shadowable `system_protected: true` invariants
- Per-agent isolated module loading (`_oa_engram.<agent_id>.<engram_id>.*`)
- Capability ceiling enforcement strictly BEFORE any module import
- Atomic canary staging (`.staging_<uuid>`, `.rollback_<uuid>`, `state_barrier`,
  `atomic_json_write` for `engram_state.json`, startup reaping of stale >24h artifacts)
- Copy-on-write `fork_to_agent()` recording `forked_from_version` + `check_upstream_drift()`
- Local Peer Engram Commons export (`export_to_commons()`) with mandatory `RATIONALE.md`
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import importlib.util
import json
import logging
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
import types
import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from config import paths
from core.file_utils import atomic_json_write
from core.oap_archive import (
    OapValidationError,
    VALID_PILLARS,
    _is_native_binary_path,
    compute_file_sha256,
    is_valid_engram_id,
    pack_oap_archive,
    parse_semver,
    unpack_oap_archive,
    validate_manifest_dict,
    verify_oap_archive,
)
from core.runtime_governance import (
    EngramTier,
    RuntimeGovernanceGuard,
)
from core.state_barrier import state_barrier

logger = logging.getLogger("core.engram_manager")

_SAFE_PY_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_COPY_IGNORE_DIRS = {"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".cache"}
_COPY_IGNORE_SUFFIXES = (".pyc", ".pyo")

STATE_FILENAME = "engram_state.json"
STATE_VERSION = 1


_MANIFEST_PARSE_CACHE: Dict[str, Tuple[int, int, Optional[Dict[str, Any]]]] = {}
_MANIFEST_CACHE_LOCK = threading.Lock()


class EngramError(RuntimeError):
    """Base error for Engram management operations."""


class EngramGovernanceError(PermissionError):
    """Raised when a RuntimeGovernanceGuard or system_protected policy rejects an operation."""


class EngramCapabilityError(EngramGovernanceError):
    """Raised when an Engram's declared capabilities exceed the agent's capability ceiling."""


class EngramCanaryError(EngramError):
    """Raised when staged canary validation of an Engram fails prior to cutover."""


@dataclass(frozen=True)
class ResolvedEngram:
    """An Engram resolved for a specific agent across the 3-tier overlay."""

    engram_id: str
    tier: EngramTier
    path: str
    manifest: Dict[str, Any]
    agent_id: str
    enabled: bool = True
    quarantined: bool = False
    quarantine_reason: str = ""
    shadow_blocked: bool = False
    forked_from_version: Optional[str] = None
    forked_from_tier: Optional[str] = None

    @property
    def version(self) -> str:
        return str(self.manifest.get("version", ""))

    @property
    def trust_tier(self) -> str:
        return str(self.manifest.get("trust_tier", ""))

    @property
    def system_protected(self) -> bool:
        return bool(self.manifest.get("system_protected", False))

    @property
    def required_capabilities(self) -> Tuple[str, ...]:
        return tuple(self.manifest.get("required_capabilities", ()))

    @property
    def pillars(self) -> Dict[str, List[str]]:
        raw = self.manifest.get("pillars", {})
        return {k: list(v) for k, v in raw.items()} if isinstance(raw, dict) else {}

    @property
    def loading(self) -> str:
        raw = self.manifest.get("loading")
        if isinstance(raw, str) and raw.strip().lower() in ("eager", "deferred"):
            return raw.strip().lower()
        return "deferred"

    @property
    def hot_commands(self) -> Tuple[str, ...]:
        raw = self.manifest.get("hot_commands")
        if isinstance(raw, list):
            return tuple(str(c).strip() for c in raw if isinstance(c, str) and c.strip())
        return ()

    @property
    def directory_summary(self) -> str:
        raw = self.manifest.get("directory_summary")
        return raw.strip() if isinstance(raw, str) else ""


@dataclass(frozen=True)
class UpstreamDriftReport:
    """Report indicating that an upstream Tier 0/1 Engram changed since an agent forked it."""

    engram_id: str
    agent_id: str
    forked_from_version: str
    local_version: str
    upstream_tier: EngramTier
    upstream_version: str
    is_upstream_newer: bool
    message: str


def _agent_module_namespace(agent_id: str) -> str:
    """Converts an agent_id into a deterministic, collision-free Python identifier segment."""
    if _SAFE_PY_IDENT.match(agent_id):
        return agent_id
    slug = re.sub(r"[^A-Za-z0-9_]", "_", agent_id).strip("_") or "agent"
    if not slug[0].isalpha() and slug[0] != "_":
        slug = f"a_{slug}"
    digest = hashlib.sha256(agent_id.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}"


def _engram_module_prefix(agent_id: str, engram_id: str) -> str:
    """Returns the canonical isolated sys.modules prefix: _oa_engram.<agent_ns>.<engram_id>."""
    agent_ns = _agent_module_namespace(agent_id)
    engram_ns = engram_id.replace("-", "_")
    return f"_oa_engram.{agent_ns}.{engram_ns}"


def _tier_name(tier: EngramTier) -> str:
    if tier == EngramTier.SYSTEM:
        return "system"
    if tier == EngramTier.HOST_SHARED:
        return "host_shared"
    return "agent_private"


def _parse_tier_name(name: Optional[str]) -> Optional[EngramTier]:
    if not name:
        return None
    low = str(name).strip().lower()
    if low in ("system", "0", "tier0", "tier_0"):
        return EngramTier.SYSTEM
    if low in ("host_shared", "1", "tier1", "tier_1"):
        return EngramTier.HOST_SHARED
    if low in ("agent_private", "2", "tier2", "tier_2"):
        return EngramTier.AGENT_PRIVATE
    return None


def _ensure_virtual_package(
    full_name: str,
    search_paths: Optional[List[str]] = None,
    init_file: Optional[str] = None,
) -> types.ModuleType:
    """Ensures a package module exists in sys.modules with scoped __path__."""
    existing = sys.modules.get(full_name)
    if existing is not None:
        return existing

    if init_file and os.path.isfile(init_file):
        spec = importlib.util.spec_from_file_location(
            full_name,
            init_file,
            submodule_search_locations=list(search_paths or []),
        )
        if spec is None or spec.loader is None:
            raise EngramError(f"Failed to create module spec for package '{full_name}'")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(full_name, None)
            raise
        return mod

    mod = types.ModuleType(full_name)
    mod.__package__ = full_name
    mod.__path__ = list(search_paths or [])
    sys.modules[full_name] = mod
    return mod


def _resolve_entrypoint_file(engram_root: str, module_rel: str) -> Tuple[str, bool]:
    """Resolves a dotted module path ('engram.organ') to a .py file inside engram_root.

    Returns (abs_file_path, is_package_init). Raises EngramCanaryError on missing or escaping path.
    """
    real_root = os.path.realpath(engram_root)
    parts = module_rel.split(".")
    if not parts or parts[0] != "engram":
        raise EngramCanaryError(f"Entrypoint module must live under 'engram.': {module_rel!r}")

    py_candidate = os.path.realpath(os.path.join(real_root, *parts[:-1], f"{parts[-1]}.py"))
    pkg_candidate = os.path.realpath(os.path.join(real_root, *parts, "__init__.py"))

    if py_candidate.startswith(real_root + os.sep) and os.path.isfile(py_candidate):
        return py_candidate, False
    if pkg_candidate.startswith(real_root + os.sep) and os.path.isfile(pkg_candidate):
        return pkg_candidate, True

    raise EngramCanaryError(
        f"Entrypoint module '{module_rel}' not found inside Engram root '{engram_root}'"
    )


def _load_symbol_under_prefix(
    engram_root: str,
    root_prefix: str,
    entrypoint: str,
) -> Any:
    """Loads 'engram.<mod>:<Symbol>' strictly inside the given sys.modules root_prefix."""
    if ":" not in entrypoint:
        raise EngramCanaryError(f"Invalid Python entrypoint (missing ':'): {entrypoint!r}")
    module_rel, symbol_name = entrypoint.split(":", 1)
    file_path, is_pkg = _resolve_entrypoint_file(engram_root, module_rel)

    # Syntax-check before executing
    try:
        with open(file_path, "r", encoding="utf-8") as fh:
            source = fh.read()
        ast.parse(source, filename=file_path)
    except SyntaxError as exc:
        raise EngramCanaryError(f"Syntax error in '{module_rel}': {exc}") from exc

    # Ensure ancestor virtual packages exist in sys.modules
    prefix_parts = root_prefix.split(".")
    for idx in range(1, len(prefix_parts)):
        pkg_name = ".".join(prefix_parts[:idx])
        _ensure_virtual_package(pkg_name, search_paths=[])
    _ensure_virtual_package(root_prefix, search_paths=[os.path.realpath(engram_root)])

    rel_parts = module_rel.split(".")
    # Build intermediate packages (e.g. root_prefix.engram, root_prefix.engram.sub)
    for idx in range(1, len(rel_parts)):
        sub_pkg_name = f"{root_prefix}.{'.'.join(rel_parts[:idx])}"
        sub_dir = os.path.realpath(os.path.join(engram_root, *rel_parts[:idx]))
        init_py = os.path.join(sub_dir, "__init__.py")
        _ensure_virtual_package(
            sub_pkg_name,
            search_paths=[sub_dir],
            init_file=init_py if os.path.isfile(init_py) else None,
        )

    full_mod_name = f"{root_prefix}.{module_rel}"
    mod = sys.modules.get(full_mod_name)
    if mod is None:
        search_locs = [os.path.dirname(file_path)] if is_pkg else None
        spec = importlib.util.spec_from_file_location(
            full_mod_name,
            file_path,
            submodule_search_locations=search_locs,
        )
        if spec is None or spec.loader is None:
            raise EngramCanaryError(f"Unable to build module spec for '{full_mod_name}'")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_mod_name] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception as exc:
            sys.modules.pop(full_mod_name, None)
            raise EngramCanaryError(
                f"Failed to import entrypoint '{entrypoint}': {exc}"
            ) from exc

    if not hasattr(mod, symbol_name):
        raise EngramCanaryError(
            f"Entrypoint symbol '{symbol_name}' not found in module '{module_rel}'"
        )
    return getattr(mod, symbol_name)


def _ast_extract_assigned_names(target: ast.AST) -> Set[str]:
    names: Set[str] = set()
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.update(_ast_extract_assigned_names(elt))
    elif isinstance(target, ast.Starred):
        names.update(_ast_extract_assigned_names(target.value))
    return names


def _resolve_relative_import_module(
    current_module_rel: str,
    is_pkg: bool,
    import_module: Optional[str],
    level: int,
) -> Optional[str]:
    """Resolves a relative `from ... import ...` module path under `engram.*`."""
    if level <= 0:
        return import_module
    parts = current_module_rel.split(".")
    pkg_parts = parts if is_pkg else parts[:-1]
    drop = level - 1
    if drop > len(pkg_parts):
        return None
    base_parts = pkg_parts[: len(pkg_parts) - drop] if drop > 0 else list(pkg_parts)
    if import_module:
        base_parts.extend(import_module.split("."))
    if not base_parts or base_parts[0] != "engram":
        return None
    return ".".join(base_parts)


def _ast_module_defines_symbol(
    engram_root: str,
    module_rel: str,
    symbol_name: str,
    _visited: Optional[Set[str]] = None,
) -> bool:
    """Statically checks via AST whether `module_rel` defines or re-exports `symbol_name`.

    Never executes any untrusted Python code (WS2-01 / WS3-04).
    """
    visited = _visited if _visited is not None else set()
    if module_rel in visited:
        return False
    visited.add(module_rel)

    file_path, is_pkg = _resolve_entrypoint_file(engram_root, module_rel)
    if os.path.islink(file_path):
        raise EngramCanaryError(f"Symlink entrypoint file forbidden: {module_rel!r}")

    try:
        with open(file_path, "r", encoding="utf-8") as fh:
            source = fh.read()
        tree = ast.parse(source, filename=file_path)
    except SyntaxError as exc:
        raise EngramCanaryError(f"Syntax error in '{module_rel}': {exc}") from exc
    except OSError as exc:
        raise EngramCanaryError(f"Failed reading entrypoint '{module_rel}': {exc}") from exc

    def _scan_stmts(stmts: List[ast.stmt]) -> bool:
        for node in stmts:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == symbol_name:
                    return True
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if symbol_name in _ast_extract_assigned_names(tgt):
                        return True
            elif isinstance(node, ast.AnnAssign):
                if symbol_name in _ast_extract_assigned_names(node.target):
                    return True
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    if bound == symbol_name:
                        return True
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "*":
                        resolved_mod = _resolve_relative_import_module(
                            module_rel, is_pkg, node.module, node.level
                        )
                        if resolved_mod and resolved_mod.startswith("engram."):
                            try:
                                if _ast_module_defines_symbol(
                                    engram_root, resolved_mod, symbol_name, visited
                                ):
                                    return True
                            except EngramCanaryError:
                                pass
                    else:
                        bound = alias.asname or alias.name
                        if bound == symbol_name:
                            return True
            elif isinstance(node, ast.If):
                if _scan_stmts(node.body) or _scan_stmts(node.orelse):
                    return True
            elif isinstance(node, ast.Try):
                if _scan_stmts(node.body) or _scan_stmts(node.orelse) or _scan_stmts(node.finalbody):
                    return True
                for handler in node.handlers:
                    if _scan_stmts(handler.body):
                        return True
        return False

    return _scan_stmts(tree.body)


def _smoke_validate_engram_dir(engram_dir: str, manifest: Dict[str, Any]) -> None:
    """Statically validates all declared pillar entrypoints and Python syntax via AST.

    NEVER executes untrusted Python code (`exec_module`) in-process (WS2-01 / WS3-04).
    """
    pillars = manifest.get("pillars", {})
    if not isinstance(pillars, dict):
        raise EngramCanaryError("manifest.pillars must be a mapping")

    real_root = os.path.realpath(engram_dir)

    # Statically syntax-check all .py files under engram/ without importing or executing them
    engram_pkg_dir = os.path.join(real_root, "engram")
    if os.path.isdir(engram_pkg_dir):
        if os.path.islink(engram_pkg_dir):
            raise EngramCanaryError("Symlink 'engram/' directory forbidden")
        for root, dirs, files in os.walk(engram_pkg_dir, followlinks=False):
            kept_dirs = []
            for d in sorted(dirs):
                if d in _COPY_IGNORE_DIRS or d.startswith((".staging_", ".rollback_")):
                    continue
                full_d = os.path.join(root, d)
                if os.path.islink(full_d):
                    raise EngramCanaryError(f"Symlink directory forbidden inside Engram: {d}")
                kept_dirs.append(d)
            dirs[:] = kept_dirs

            for fname in sorted(files):
                if not fname.endswith(".py"):
                    continue
                full_f = os.path.join(root, fname)
                if os.path.islink(full_f):
                    raise EngramCanaryError(f"Symlink Python file forbidden inside Engram: {fname}")
                try:
                    with open(full_f, "r", encoding="utf-8") as fh:
                        ast.parse(fh.read(), filename=full_f)
                except SyntaxError as exc:
                    rel_p = os.path.relpath(full_f, real_root).replace(os.sep, "/")
                    raise EngramCanaryError(f"Syntax error in '{rel_p}': {exc}") from exc
                except OSError as exc:
                    rel_p = os.path.relpath(full_f, real_root).replace(os.sep, "/")
                    raise EngramCanaryError(f"Failed reading '{rel_p}': {exc}") from exc

    for pillar_name, entrypoints in pillars.items():
        if not entrypoints:
            continue
        for ep in entrypoints:
            if pillar_name == "agents" and ":" not in ep and ep.endswith(".json"):
                raw_candidate = os.path.join(real_root, *ep.split("/"))
                if os.path.islink(raw_candidate):
                    raise EngramCanaryError(f"Symlink agent preset JSON forbidden: '{ep}'")
                preset_path = os.path.realpath(raw_candidate)
                if not preset_path.startswith(real_root + os.sep) or not os.path.isfile(preset_path):
                    raise EngramCanaryError(f"Missing agent preset JSON '{ep}'")
                try:
                    with open(preset_path, "r", encoding="utf-8") as pf:
                        json.load(pf)
                except Exception as exc:
                    raise EngramCanaryError(f"Invalid agent preset JSON '{ep}': {exc}") from exc
            else:
                if ":" not in ep:
                    raise EngramCanaryError(f"Invalid Python entrypoint (missing ':'): {ep!r}")
                module_rel, symbol_name = ep.split(":", 1)
                if not _ast_module_defines_symbol(engram_dir, module_rel, symbol_name):
                    raise EngramCanaryError(
                        f"Entrypoint symbol '{symbol_name}' not found in module '{module_rel}'"
                    )


def _verify_oap_sidecar_report(archive_path: str) -> None:
    """Verifies optional sidecar VALIDATION_REPORT.json SHA-256 against `archive_path` (WS3-04).

    Fails closed on corrupt JSON or digest mismatch when a sidecar file is present.
    """
    abs_oap = os.path.abspath(str(archive_path))
    candidates = []
    if abs_oap.endswith(".oap"):
        candidates.append(abs_oap[:-4] + ".VALIDATION_REPORT.json")
    candidates.append(abs_oap + ".VALIDATION_REPORT.json")

    actual_sha: Optional[str] = None
    for sidecar_path in candidates:
        if not os.path.isfile(sidecar_path):
            continue
        try:
            with open(sidecar_path, "r", encoding="utf-8") as sf:
                sidecar = json.load(sf)
        except Exception as exc:
            raise OapValidationError(
                f"Corrupt sidecar VALIDATION_REPORT.json '{os.path.basename(sidecar_path)}': {exc}"
            ) from exc
        if not isinstance(sidecar, dict):
            raise OapValidationError(
                f"Invalid sidecar VALIDATION_REPORT.json '{os.path.basename(sidecar_path)}': expected JSON object"
            )
        expected_sha = sidecar.get("sha256") or sidecar.get("archive_sha256") or sidecar.get("oap_sha256")
        if expected_sha is not None:
            if not isinstance(expected_sha, str) or not expected_sha.strip():
                raise OapValidationError(
                    f"Invalid sha256 field in sidecar VALIDATION_REPORT.json '{os.path.basename(sidecar_path)}'"
                )
            if actual_sha is None:
                actual_sha = compute_file_sha256(abs_oap)
            if not hmac.compare_digest(actual_sha, expected_sha.strip().lower()):
                raise OapValidationError(
                    f"Archive SHA-256 does not match sidecar VALIDATION_REPORT.json "
                    f"('{os.path.basename(sidecar_path)}')."
                )


def _static_security_check_engram_dir(
    engram_dir: str,
    manifest: Mapping[str, Any],
    *,
    governance: RuntimeGovernanceGuard,
    agent_id: str = "",
    tier: EngramTier = EngramTier.AGENT_PRIVATE,
    settings_manager: Optional[Any] = None,
) -> None:
    """Runs static AST security & capability analysis on all Python files in `engram_dir` (WS3-04).

    Reuses `ForgeStaticAnalyzer._analyze_python_file()` without executing untrusted code.
    Declarative JSON-only Engrams (with zero `.py` files) pass cleanly.
    """
    abs_dir = os.path.abspath(engram_dir)
    runtime_py_files: List[Tuple[str, str]] = []
    test_py_files: List[Tuple[str, str]] = []

    for root, dirs, files in os.walk(abs_dir, followlinks=False):
        kept_dirs: List[str] = []
        for d in sorted(dirs):
            if d in _COPY_IGNORE_DIRS or d.startswith((".staging_", ".rollback_")):
                continue
            full_d = os.path.join(root, d)
            if os.path.islink(full_d):
                raise EngramGovernanceError(f"Symlink directory forbidden inside Engram: {d}")
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fname in sorted(files):
            if fname.endswith(_COPY_IGNORE_SUFFIXES):
                continue
            full_f = os.path.join(root, fname)
            if os.path.islink(full_f):
                raise EngramGovernanceError(f"Symlink file forbidden inside Engram: {fname}")
            rel = os.path.relpath(full_f, abs_dir).replace(os.sep, "/")
            if _is_native_binary_path(rel):
                raise EngramGovernanceError(
                    f"Native binary extension forbidden in Engram: {rel}"
                )
            if rel.endswith(".py"):
                if rel.startswith("tests/"):
                    test_py_files.append((rel, full_f))
                else:
                    runtime_py_files.append((rel, full_f))

    if not runtime_py_files and not test_py_files:
        return

    from core.engram_forge import ForgeStaticAnalyzer

    analyzer = ForgeStaticAnalyzer(governance=governance)
    declared_caps = {
        str(c).strip()
        for c in (manifest.get("required_capabilities") or [])
        if isinstance(c, str) and c.strip()
    }
    if agent_id:
        net_allowed_by_gov = governance.validate_capabilities(
            agent_id,
            ["network"],
            settings_manager=settings_manager,
            tier=tier,
        ).allowed
        subproc_allowed_by_gov = governance.validate_capabilities(
            agent_id,
            ["subprocess"],
            settings_manager=settings_manager,
            tier=tier,
        ).allowed
        network_permitted = "network" in declared_caps and net_allowed_by_gov
        subprocess_permitted = "subprocess" in declared_caps and subproc_allowed_by_gov
    else:
        network_permitted = "network" in declared_caps
        subprocess_permitted = "subprocess" in declared_caps

    pillars = manifest.get("pillars") or {}
    is_pillar7 = bool(isinstance(pillars, Mapping) and pillars.get("cognitive_organs"))

    errors: List[str] = []
    for rel, full_f in runtime_py_files:
        f_errs, _ = analyzer._analyze_python_file(
            full_f,
            rel,
            agent_id=agent_id,
            is_test_file=False,
            is_pillar7=is_pillar7,
            network_permitted=network_permitted,
            subprocess_permitted=subprocess_permitted,
        )
        errors.extend(f_errs)

    for rel, full_f in test_py_files:
        f_errs, _ = analyzer._analyze_python_file(
            full_f,
            rel,
            agent_id=agent_id,
            is_test_file=True,
            is_pillar7=False,
            network_permitted=network_permitted,
            subprocess_permitted=subprocess_permitted,
        )
        errors.extend(f_errs)

    if errors:
        engram_id = str(manifest.get("engram_id") or "<unknown>")
        msg = f"Static AST security gate rejected Engram '{engram_id}': {'; '.join(errors)}"
        if all("Capability ceiling violation" in err for err in errors):
            raise EngramCapabilityError(msg)
        raise EngramGovernanceError(msg)


def _copy_engram_tree(src_dir: str, dst_dir: str) -> None:
    """Copies an Engram directory without symlinks, __pycache__, or transient caches."""
    abs_src = os.path.abspath(src_dir)
    os.makedirs(dst_dir, exist_ok=True)
    for root, dirs, files in os.walk(abs_src, followlinks=False):
        kept_dirs = []
        for d in sorted(dirs):
            if d in _COPY_IGNORE_DIRS or d.startswith((".staging_", ".rollback_")):
                continue
            full_d = os.path.join(root, d)
            if os.path.islink(full_d):
                raise EngramError(f"Refusing to copy symlink directory inside Engram: {full_d}")
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        rel_dir = os.path.relpath(root, abs_src)
        target_root = dst_dir if rel_dir == "." else os.path.join(dst_dir, rel_dir)
        os.makedirs(target_root, exist_ok=True)

        for fname in sorted(files):
            if fname == ".DS_Store" or fname.endswith(_COPY_IGNORE_SUFFIXES):
                continue
            src_file = os.path.join(root, fname)
            if os.path.islink(src_file):
                raise EngramError(f"Refusing to copy symlink file inside Engram: {src_file}")
            dst_file = os.path.join(target_root, fname)
            shutil.copy2(src_file, dst_file)
            # Ensure copies from read-only Tier 0 trees (/app/src/engrams in Flatpak)
            # are owner-readable and owner-writable in Tier 2 / staging workspaces.
            try:
                mode = stat.S_IMODE(os.stat(dst_file).st_mode)
                os.chmod(dst_file, mode | stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass


class EngramManager:
    """Per-agent sovereign resolver, installer, module loader, and forker across Tiers 0-2."""

    def __init__(
        self,
        *,
        governance: Optional[RuntimeGovernanceGuard] = None,
        builtin_dir: Optional[str] = None,
        packages_dir: Optional[str] = None,
        commons_dir: Optional[str] = None,
        auto_reap: bool = True,
    ) -> None:
        self.governance = governance or RuntimeGovernanceGuard()
        self._builtin_dir_override = builtin_dir
        self._packages_dir_override = packages_dir
        self._commons_dir_override = commons_dir
        self._lock = threading.RLock()

        if auto_reap:
            try:
                self.reap_stale_artifacts()
            except Exception as exc:
                logger.debug(f"EngramManager: non-fatal startup reap warning: {exc}")

    # ------------------------------------------------------------------
    # Directory resolvers
    # ------------------------------------------------------------------
    @property
    def builtin_dir(self) -> str:
        return self._builtin_dir_override or paths.get_builtin_engrams_dir()

    @property
    def packages_dir(self) -> str:
        return self._packages_dir_override or paths.get_packages_dir()

    @property
    def commons_dir(self) -> str:
        return self._commons_dir_override or paths.get_engram_commons_dir()

    def get_agent_engrams_dir(self, agent_id: str) -> str:
        return paths.get_agent_engrams_dir(agent_id)

    def _state_file_for_tier(self, tier: EngramTier, agent_id: Optional[str] = None) -> str:
        if tier == EngramTier.HOST_SHARED:
            return os.path.join(self.packages_dir, STATE_FILENAME)
        if tier == EngramTier.AGENT_PRIVATE:
            if not agent_id:
                raise ValueError("agent_id is required for Tier 2 state file")
            return os.path.join(self.get_agent_engrams_dir(agent_id), STATE_FILENAME)
        raise ValueError("Tier 0 System Core does not have a mutable engram_state.json")

    def _barrier_root_for(self, tier: EngramTier, agent_id: Optional[str] = None) -> str:
        if tier == EngramTier.AGENT_PRIVATE and agent_id:
            return paths.get_agent_data_dir(agent_id)
        return self.packages_dir

    # ------------------------------------------------------------------
    # State persistence (engram_state.json)
    # ------------------------------------------------------------------
    def _default_agent_state(self, agent_id: str) -> Dict[str, Any]:
        return {
            "state_version": STATE_VERSION,
            "agent_id": agent_id,
            "tier1_opt_in": [],
            "disabled_engrams": [],
            "quarantined": {},
            "consecutive_faults": {},
            "installed": {},
        }

    def _default_host_state(self) -> Dict[str, Any]:
        return {
            "state_version": STATE_VERSION,
            "installed": {},
        }

    def load_agent_state(self, agent_id: str) -> Dict[str, Any]:
        state_path = self._state_file_for_tier(EngramTier.AGENT_PRIVATE, agent_id)
        state = self._default_agent_state(agent_id)
        if not os.path.isfile(state_path):
            return state
        try:
            with open(state_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                state["tier1_opt_in"] = list(raw.get("tier1_opt_in", []))
                state["disabled_engrams"] = list(raw.get("disabled_engrams", []))
                state["quarantined"] = dict(raw.get("quarantined", {}))
                raw_faults = raw.get("consecutive_faults", {})
                if isinstance(raw_faults, dict):
                    state["consecutive_faults"] = {
                        str(k): int(v)
                        for k, v in raw_faults.items()
                        if isinstance(v, int) and not isinstance(v, bool) and v >= 0
                    }
                state["installed"] = dict(raw.get("installed", {}))
            # Prune legacy merged web_search Engram ID in-memory
            state["tier1_opt_in"] = [e for e in state["tier1_opt_in"] if e != "web_search"]
            state["disabled_engrams"] = [e for e in state["disabled_engrams"] if e != "web_search"]
            state["quarantined"].pop("web_search", None)
            state["consecutive_faults"].pop("web_search", None)
            state["installed"].pop("web_search", None)
        except Exception as exc:
            logger.warning(f"EngramManager: Failed reading {state_path}: {exc}")
        return state

    def _save_agent_state(self, agent_id: str, state: Dict[str, Any]) -> None:
        state_path = self._state_file_for_tier(EngramTier.AGENT_PRIVATE, agent_id)
        barrier_root = self._barrier_root_for(EngramTier.AGENT_PRIVATE, agent_id)
        with state_barrier(barrier_root):
            atomic_json_write(state_path, state)

    def load_host_state(self) -> Dict[str, Any]:
        state_path = self._state_file_for_tier(EngramTier.HOST_SHARED)
        state = self._default_host_state()
        if not os.path.isfile(state_path):
            return state
        try:
            with open(state_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                state["installed"] = dict(raw.get("installed", {}))
            # Prune legacy merged web_search Engram ID in-memory
            state["installed"].pop("web_search", None)
        except Exception as exc:
            logger.warning(f"EngramManager: Failed reading {state_path}: {exc}")
        return state

    def _save_host_state(self, state: Dict[str, Any]) -> None:
        state_path = self._state_file_for_tier(EngramTier.HOST_SHARED)
        with state_barrier(self.packages_dir):
            atomic_json_write(state_path, state)

    # ------------------------------------------------------------------
    # Discovery & 3-Tier Overlay Resolution
    # ------------------------------------------------------------------
    def _scan_tier_dir(
        self,
        directory: str,
        *,
        allow_nested: bool = False,
    ) -> Dict[str, Tuple[str, Dict[str, Any]]]:
        """Lazily scans a tier directory for subdirectories containing valid manifest.json.

        When `allow_nested=True` (used for Tier 0 System Core under `src/engrams/`),
        category directories that lack a `manifest.json` (e.g., `workers/`, `tools/`,
        `voice/`, `media/`, `presets/`, `organs/`, `sleep_beats/`) are scanned one level
        deeper so both flat and category-grouped Tier 0 Engrams resolve cleanly.
        """
        found: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        if not directory or not os.path.isdir(directory):
            return found

        def _try_register_entry(entry: os.DirEntry) -> bool:
            manifest_path = os.path.join(entry.path, "manifest.json")
            try:
                st = os.stat(manifest_path)
            except OSError:
                return False
            if not stat.S_ISREG(st.st_mode):
                return False

            abs_manifest = os.path.abspath(manifest_path)
            cache_key = (st.st_mtime_ns, st.st_size)
            with _MANIFEST_CACHE_LOCK:
                cached = _MANIFEST_PARSE_CACHE.get(abs_manifest)
            if cached is not None and cached[0] == cache_key[0] and cached[1] == cache_key[1]:
                manifest = cached[2]
                if manifest is None:
                    return True
            else:
                try:
                    with open(manifest_path, "r", encoding="utf-8") as mf:
                        manifest = json.load(mf)
                except Exception as exc:
                    logger.warning(f"EngramManager: Corrupt manifest in {entry.path}: {exc}")
                    with _MANIFEST_CACHE_LOCK:
                        _MANIFEST_PARSE_CACHE[abs_manifest] = (cache_key[0], cache_key[1], None)
                    return True
                ok, errs = validate_manifest_dict(manifest)
                if not ok:
                    logger.warning(f"EngramManager: Invalid manifest in {entry.path}: {errs}")
                    with _MANIFEST_CACHE_LOCK:
                        _MANIFEST_PARSE_CACHE[abs_manifest] = (cache_key[0], cache_key[1], None)
                    return True
                with _MANIFEST_CACHE_LOCK:
                    _MANIFEST_PARSE_CACHE[abs_manifest] = (cache_key[0], cache_key[1], manifest)

            engram_id = manifest["engram_id"]
            if engram_id != entry.name:
                logger.warning(
                    f"EngramManager: Directory '{entry.name}' does not match manifest engram_id '{engram_id}'; skipping"
                )
                return True
            found[engram_id] = (os.path.abspath(entry.path), manifest)
            return True

        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name)
        except OSError:
            return found

        for entry in entries:
            name = entry.name
            if name.startswith(".") or name == "__pycache__":
                continue
            if not entry.is_dir(follow_symlinks=False):
                continue
            had_manifest = _try_register_entry(entry)
            if not had_manifest and allow_nested:
                try:
                    sub_entries = sorted(os.scandir(entry.path), key=lambda e: e.name)
                except OSError:
                    continue
                for sub_entry in sub_entries:
                    sub_name = sub_entry.name
                    if sub_name.startswith(".") or sub_name == "__pycache__":
                        continue
                    if not sub_entry.is_dir(follow_symlinks=False):
                        continue
                    _try_register_entry(sub_entry)
        return found

    def discover_tier(
        self,
        tier: EngramTier,
        agent_id: Optional[str] = None,
    ) -> Dict[str, Tuple[str, Dict[str, Any]]]:
        """Discovers valid Engrams installed in a single tier."""
        if tier == EngramTier.SYSTEM:
            return self._scan_tier_dir(self.builtin_dir, allow_nested=True)
        if tier == EngramTier.HOST_SHARED:
            return self._scan_tier_dir(self.packages_dir)
        if tier == EngramTier.AGENT_PRIVATE:
            if not agent_id:
                raise ValueError("agent_id is required to discover Tier 2 Engrams")
            return self._scan_tier_dir(self.get_agent_engrams_dir(agent_id))
        raise ValueError(f"Unknown tier: {tier!r}")

    def enable_engram(self, agent_id: str, engram_id: str) -> None:
        """Opts an agent into a Tier 1 Engram and clears any disabled flag for engram_id."""
        self.set_engram_enabled(agent_id, engram_id, True)

    def disable_engram(self, agent_id: str, engram_id: str) -> None:
        """Disables an Engram for a specific agent (cannot disable system_protected Tier 0)."""
        self.set_engram_enabled(agent_id, engram_id, False)

    def set_engram_enabled(self, agent_id: str, engram_id: str, enabled: bool) -> None:
        """Persists per-agent enable/disable & Tier 1 opt-in state in engram_state.json."""
        if not is_valid_engram_id(engram_id):
            raise ValueError(f"Invalid engram_id: {engram_id!r}")

        access = self.governance.can_access_agent_state(agent_id, agent_id)
        if not access.allowed:
            raise EngramGovernanceError(f"[{access.code}] {access.reason}")
        t0 = self.discover_tier(EngramTier.SYSTEM)
        if not enabled and engram_id in t0 and t0[engram_id][1].get("system_protected"):
            raise EngramGovernanceError(
                f"Cannot disable system_protected Tier 0 Engram '{engram_id}'."
            )

        with self._lock:
            state = self.load_agent_state(agent_id)
            opt_in = set(state.get("tier1_opt_in", []))
            disabled = set(state.get("disabled_engrams", []))

            t1 = self.discover_tier(EngramTier.HOST_SHARED)
            if enabled:
                disabled.discard(engram_id)
                if engram_id in t1:
                    opt_in.add(engram_id)
            else:
                opt_in.discard(engram_id)
                disabled.add(engram_id)

            state["tier1_opt_in"] = sorted(opt_in)
            state["disabled_engrams"] = sorted(disabled)
            self._save_agent_state(agent_id, state)

    def quarantine_engram(
        self,
        agent_id: str,
        engram_id: str,
        reason: str,
        *,
        diagnostics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Marks an agent's Tier 2 Engram as quarantined and unloads its modules."""
        with self._lock:
            state = self.load_agent_state(agent_id)
            record: Dict[str, Any] = {
                "quarantined": True,
                "reason": reason,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            if isinstance(diagnostics, dict) and diagnostics:
                record["diagnostics"] = dict(diagnostics)
            state.setdefault("quarantined", {})[engram_id] = record
            self._save_agent_state(agent_id, state)
            self.unload_engram_modules(agent_id, engram_id)

    def record_engram_fault(
        self,
        agent_id: str,
        engram_id: str,
        *,
        threshold: int = 3,
    ) -> int:
        """Atomically increments `consecutive_faults[engram_id]` inside `state_barrier`."""
        with self._lock:
            state_path = self._state_file_for_tier(EngramTier.AGENT_PRIVATE, agent_id)
            barrier_root = self._barrier_root_for(EngramTier.AGENT_PRIVATE, agent_id)
            with state_barrier(barrier_root):
                state = self.load_agent_state(agent_id)
                faults = state.setdefault("consecutive_faults", {})
                new_count = int(faults.get(engram_id, 0)) + 1
                faults[engram_id] = new_count
                atomic_json_write(state_path, state)
            return new_count

    def reset_engram_faults(self, agent_id: str, engram_id: str) -> None:
        """Resets `consecutive_faults[engram_id]` to 0 if previously non-zero."""
        with self._lock:
            state_path = self._state_file_for_tier(EngramTier.AGENT_PRIVATE, agent_id)
            if not os.path.isfile(state_path):
                return
            barrier_root = self._barrier_root_for(EngramTier.AGENT_PRIVATE, agent_id)
            with state_barrier(barrier_root):
                state = self.load_agent_state(agent_id)
                faults = state.setdefault("consecutive_faults", {})
                if faults.get(engram_id, 0):
                    faults[engram_id] = 0
                    atomic_json_write(state_path, state)

    def restore_engram_rollback(self, agent_id: str, engram_id: str) -> Optional[str]:
        """Restores the newest valid `.rollback/<engram_id>` or `.rollback_*` snapshot if present.

        Returns the restored manifest `version` string, or `None` if no valid rollback exists.
        """
        if not is_valid_engram_id(engram_id):
            return None
        tier_root = self.get_agent_engrams_dir(agent_id)
        if not os.path.isdir(tier_root):
            return None

        barrier_root = self._barrier_root_for(EngramTier.AGENT_PRIVATE, agent_id)
        with self._lock:
            with state_barrier(barrier_root):
                candidates: List[Tuple[float, str, Dict[str, Any]]] = []

                def _consider_candidate(cand_path: str) -> None:
                    if os.path.islink(cand_path) or not os.path.isdir(cand_path):
                        return
                    manifest_path = os.path.join(cand_path, "manifest.json")
                    if not os.path.isfile(manifest_path):
                        return
                    try:
                        with open(manifest_path, "r", encoding="utf-8") as mf:
                            manifest = json.load(mf)
                    except Exception:
                        return
                    ok, _ = validate_manifest_dict(manifest)
                    if not ok or manifest.get("engram_id") != engram_id:
                        return
                    try:
                        mtime = os.lstat(cand_path).st_mtime
                    except OSError:
                        mtime = 0.0
                    candidates.append((mtime, cand_path, manifest))

                # Step 15 canonical rollback path: <agent_engrams_dir>/.rollback/<engram_id>/
                canonical_rb = os.path.join(tier_root, ".rollback", engram_id)
                if os.path.exists(canonical_rb):
                    _consider_candidate(canonical_rb)

                # Legacy canary rollback snapshots: <agent_engrams_dir>/.rollback_<uuid>/
                try:
                    entries = list(os.scandir(tier_root))
                except OSError:
                    entries = []
                for entry in entries:
                    if not entry.name.startswith(".rollback_"):
                        continue
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    _consider_candidate(entry.path)

                if not candidates:
                    return None

                candidates.sort(key=lambda item: item[0], reverse=True)
                for _, rb_path, rb_manifest in candidates:
                    try:
                        _smoke_validate_engram_dir(rb_path, rb_manifest)
                    except Exception as exc:
                        logger.warning(
                            f"EngramManager: Skipping invalid rollback '{rb_path}' for '{engram_id}': {exc}"
                        )
                        continue

                    live_dir = os.path.join(tier_root, engram_id)
                    broken_tmp = os.path.join(tier_root, f".broken_{uuid.uuid4().hex[:10]}")
                    had_live = os.path.exists(live_dir)
                    try:
                        if had_live:
                            os.replace(live_dir, broken_tmp)
                        os.replace(rb_path, live_dir)
                        if had_live and os.path.exists(broken_tmp):
                            shutil.rmtree(broken_tmp, ignore_errors=True)
                        restored_ver = str(rb_manifest.get("version", ""))
                        state = self.load_agent_state(agent_id)
                        inst = state.setdefault("installed", {}).setdefault(engram_id, {})
                        inst["version"] = restored_ver
                        inst["restored_from_rollback_at"] = datetime.now(timezone.utc).isoformat()
                        atomic_json_write(
                            self._state_file_for_tier(EngramTier.AGENT_PRIVATE, agent_id),
                            state,
                        )
                        self.unload_engram_modules(agent_id, engram_id)
                        return restored_ver
                    except Exception as exc:
                        logger.error(
                            f"EngramManager: Failed restoring rollback '{rb_path}' for '{engram_id}': {exc}"
                        )
                        if not os.path.exists(live_dir) and had_live and os.path.exists(broken_tmp):
                            try:
                                os.replace(broken_tmp, live_dir)
                            except OSError:
                                pass
                return None

    def clear_quarantine(self, agent_id: str, engram_id: str) -> None:
        """Clears quarantine state and consecutive fault count for an agent's Engram."""
        with self._lock:
            state = self.load_agent_state(agent_id)
            changed = False
            if engram_id in state.get("quarantined", {}):
                state["quarantined"].pop(engram_id, None)
                changed = True
            if state.get("consecutive_faults", {}).get(engram_id, 0):
                state["consecutive_faults"][engram_id] = 0
                changed = True
            if changed:
                self._save_agent_state(agent_id, state)

    def resolve_for_agent(
        self,
        agent_id: str,
        *,
        include_disabled: bool = False,
        require_tier1_opt_in: bool = True,
    ) -> Dict[str, ResolvedEngram]:
        """Resolves active Engrams for `agent_id` across Tier 2 > Tier 1 > Tier 0.

        Enforces:
            - Strict per-agent isolation (only Tier 0, opted-in Tier 1, and agents/<agent_id>/engrams/)
            - Non-shadowable `system_protected: true` Tier 0 invariants
            - Quarantined Tier 2 Engrams fall back safely (or surface as quarantined when include_disabled=True)
        """
        with self._lock:
            t0_map = self.discover_tier(EngramTier.SYSTEM)
            t1_map = self.discover_tier(EngramTier.HOST_SHARED)
            t2_map = self.discover_tier(EngramTier.AGENT_PRIVATE, agent_id=agent_id)
            state = self.load_agent_state(agent_id)

            tier1_opt_in = set(state.get("tier1_opt_in", []))
            disabled_set = set(state.get("disabled_engrams", []))
            quarantined_map = state.get("quarantined", {})
            installed_meta = state.get("installed", {})

            all_ids = sorted(set(t0_map.keys()) | set(t1_map.keys()) | set(t2_map.keys()))
            resolved: Dict[str, ResolvedEngram] = {}

            for eid in all_ids:
                t0_entry = t0_map.get(eid)
                t1_entry = t1_map.get(eid)
                t2_entry = t2_map.get(eid)

                # Invariant: system_protected Tier 0 Engrams can NEVER be shadowed or disabled
                if t0_entry is not None and bool(t0_entry[1].get("system_protected", False)):
                    shadow_attempt = (t1_entry is not None) or (t2_entry is not None)
                    if shadow_attempt:
                        logger.warning(
                            f"EngramManager: Blocked shadowing attempt against system_protected "
                            f"Tier 0 Engram '{eid}' for agent '{agent_id}'."
                        )
                    resolved[eid] = ResolvedEngram(
                        engram_id=eid,
                        tier=EngramTier.SYSTEM,
                        path=t0_entry[0],
                        manifest=t0_entry[1],
                        agent_id=agent_id,
                        enabled=True,
                        shadow_blocked=shadow_attempt,
                    )
                    continue

                is_disabled = eid in disabled_set
                q_info = quarantined_map.get(eid)
                is_quarantined = isinstance(q_info, dict)
                q_reason = str(q_info.get("reason", "")) if is_quarantined else ""

                # Candidate 1: Tier 2 (Agent-Private Sovereign)
                if t2_entry is not None:
                    t2_path, t2_manifest = t2_entry
                    meta = installed_meta.get(eid, {})
                    forked_ver = t2_manifest.get("forked_from_version") or meta.get("forked_from_version")
                    forked_tier = t2_manifest.get("forked_from_tier") or meta.get("forked_from_tier")
                    if not is_quarantined and not is_disabled:
                        resolved[eid] = ResolvedEngram(
                            engram_id=eid,
                            tier=EngramTier.AGENT_PRIVATE,
                            path=t2_path,
                            manifest=t2_manifest,
                            agent_id=agent_id,
                            enabled=True,
                            quarantined=False,
                            forked_from_version=forked_ver,
                            forked_from_tier=forked_tier,
                        )
                        continue
                    if include_disabled:
                        resolved[eid] = ResolvedEngram(
                            engram_id=eid,
                            tier=EngramTier.AGENT_PRIVATE,
                            path=t2_path,
                            manifest=t2_manifest,
                            agent_id=agent_id,
                            enabled=(not is_disabled and not is_quarantined),
                            quarantined=is_quarantined,
                            quarantine_reason=q_reason,
                            forked_from_version=forked_ver,
                            forked_from_tier=forked_tier,
                        )
                        continue
                    # If Tier 2 is quarantined and include_disabled=False, fall back to Tier 1 / Tier 0

                # Candidate 2: Tier 1 (Host-Shared — opt-in per agent)
                if t1_entry is not None:
                    t1_path, t1_manifest = t1_entry
                    opted_in = (not require_tier1_opt_in) or (eid in tier1_opt_in)
                    if opted_in and not is_disabled:
                        resolved[eid] = ResolvedEngram(
                            engram_id=eid,
                            tier=EngramTier.HOST_SHARED,
                            path=t1_path,
                            manifest=t1_manifest,
                            agent_id=agent_id,
                            enabled=True,
                        )
                        continue
                    if include_disabled and t0_entry is None:
                        resolved[eid] = ResolvedEngram(
                            engram_id=eid,
                            tier=EngramTier.HOST_SHARED,
                            path=t1_path,
                            manifest=t1_manifest,
                            agent_id=agent_id,
                            enabled=False,
                        )
                        continue

                # Candidate 3: Tier 0 (System Core)
                if t0_entry is not None:
                    t0_path, t0_manifest = t0_entry
                    if not is_disabled:
                        resolved[eid] = ResolvedEngram(
                            engram_id=eid,
                            tier=EngramTier.SYSTEM,
                            path=t0_path,
                            manifest=t0_manifest,
                            agent_id=agent_id,
                            enabled=True,
                        )
                    elif include_disabled:
                        resolved[eid] = ResolvedEngram(
                            engram_id=eid,
                            tier=EngramTier.SYSTEM,
                            path=t0_path,
                            manifest=t0_manifest,
                            agent_id=agent_id,
                            enabled=False,
                        )

            return resolved

    def resolve_pillar_for_agent(
        self,
        agent_id: str,
        pillar: str,
        *,
        require_tier1_opt_in: bool = True,
    ) -> Dict[str, ResolvedEngram]:
        """Returns resolved active Engrams for `agent_id` that declare entrypoints in `pillar`."""
        if pillar not in VALID_PILLARS:
            raise ValueError(f"Unknown pillar '{pillar}'")
        resolved = self.resolve_for_agent(
            agent_id,
            include_disabled=False,
            require_tier1_opt_in=require_tier1_opt_in,
        )
        return {
            eid: eng
            for eid, eng in resolved.items()
            if eng.pillars.get(pillar)
        }

    # ------------------------------------------------------------------
    # Per-Agent Isolated Module Loading
    # ------------------------------------------------------------------
    def load_entrypoint(
        self,
        agent_id: str,
        engram_id: str,
        entrypoint: str,
        *,
        settings_manager: Optional[Any] = None,
        require_tier1_opt_in: bool = True,
    ) -> Any:
        """Validates capabilities FIRST, then loads an entrypoint under `_oa_engram.<agent>.<engram>.*`."""
        resolved_map = self.resolve_for_agent(
            agent_id,
            include_disabled=False,
            require_tier1_opt_in=require_tier1_opt_in,
        )
        resolved = resolved_map.get(engram_id)
        if resolved is None:
            raise FileNotFoundError(
                f"Engram '{engram_id}' is not active/resolved for agent '{agent_id}'"
            )

        # Zero privilege escalation: validate capabilities strictly BEFORE any module import
        cap_result = self.governance.validate_capabilities(
            agent_id,
            resolved.required_capabilities,
            settings_manager=settings_manager,
            tier=resolved.tier,
        )
        if not cap_result.allowed:
            raise EngramCapabilityError(
                f"Engram '{engram_id}' blocked by capability ceiling for agent '{agent_id}': "
                f"{cap_result.reason}"
            )

        # Ensure requested entrypoint is declared in manifest pillars
        declared_eps = {
            ep for eps in resolved.pillars.values() for ep in eps
        }
        if entrypoint not in declared_eps:
            raise EngramError(
                f"Entrypoint '{entrypoint}' is not declared in manifest.pillars of '{engram_id}'"
            )

        # Tier 0 read-only built-in Engrams shipped inside `src/engrams/` share
        # their canonical `engrams.<...>` Python module identity so backward-compatible
        # shims (`core.*_worker`, `tools.*_tool`) and `isinstance()` checks refer to
        # the exact same class object across agents. Tier 1/2 and non-builtin roots
        # always load inside per-agent isolated `_oa_engram.<agent_ns>.<engram_id>.*`.
        if resolved.tier == EngramTier.SYSTEM and ":" in entrypoint:
            canonical_root = os.path.realpath(paths.get_builtin_engrams_dir())
            real_engram = os.path.realpath(resolved.path)
            if real_engram.startswith(canonical_root + os.sep):
                rel_parts = os.path.relpath(real_engram, canonical_root).split(os.sep)
                if all(_SAFE_PY_IDENT.match(p) for p in rel_parts):
                    module_rel, symbol_name = entrypoint.split(":", 1)
                    canonical_mod = f"engrams.{'.'.join(rel_parts)}.{module_rel}"
                    with self._lock:
                        import importlib
                        mod = importlib.import_module(canonical_mod)
                        if not hasattr(mod, symbol_name):
                            raise EngramCanaryError(
                                f"Entrypoint symbol '{symbol_name}' not found in '{canonical_mod}'"
                            )
                        return getattr(mod, symbol_name)

        prefix = _engram_module_prefix(agent_id, engram_id)
        with self._lock:
            return _load_symbol_under_prefix(resolved.path, prefix, entrypoint)

    def load_engram_pillar_symbols(
        self,
        agent_id: str,
        engram_id: str,
        pillar: str,
        *,
        settings_manager: Optional[Any] = None,
        require_tier1_opt_in: bool = True,
    ) -> List[Any]:
        """Loads all declared Python symbols for a specific pillar of a resolved Engram."""
        if pillar not in VALID_PILLARS:
            raise ValueError(f"Unknown pillar '{pillar}'")
        resolved_map = self.resolve_for_agent(
            agent_id,
            include_disabled=False,
            require_tier1_opt_in=require_tier1_opt_in,
        )
        resolved = resolved_map.get(engram_id)
        if resolved is None:
            raise FileNotFoundError(
                f"Engram '{engram_id}' is not active/resolved for agent '{agent_id}'"
            )
        symbols: List[Any] = []
        for ep in resolved.pillars.get(pillar, []):
            symbols.append(
                self.load_entrypoint(
                    agent_id,
                    engram_id,
                    ep,
                    settings_manager=settings_manager,
                    require_tier1_opt_in=require_tier1_opt_in,
                )
            )
        return symbols

    def unload_engram_modules(
        self,
        agent_id: str,
        engram_id: Optional[str] = None,
    ) -> int:
        """Removes isolated `_oa_engram.<agent_ns>...` entries from sys.modules."""
        if engram_id:
            prefix = _engram_module_prefix(agent_id, engram_id)
        else:
            prefix = f"_oa_engram.{_agent_module_namespace(agent_id)}"

        removed = 0
        with self._lock:
            for key in list(sys.modules.keys()):
                if key == prefix or key.startswith(prefix + "."):
                    sys.modules.pop(key, None)
                    removed += 1
        return removed

    # ------------------------------------------------------------------
    # Atomic Canary Installation & Rollback
    # ------------------------------------------------------------------
    def _atomic_commit_staged_dir(
        self,
        *,
        staging_dir: str,
        tier_root: str,
        engram_id: str,
        tier: EngramTier,
        manifest: Dict[str, Any],
        agent_id: Optional[str] = None,
        enable_for_agent: bool = True,
        extra_state_meta: Optional[Dict[str, Any]] = None,
        preserve_rollback: bool = False,
    ) -> str:
        """Atomically swaps `staging_dir` into `<tier_root>/<engram_id>` under `state_barrier`.

        Rotates any existing version to `.rollback_<uuid>` and restores it cleanly on failure.
        When `preserve_rollback=True` (used by Step 15 EngramForge), retains the displaced
        prior version at `<tier_root>/.rollback/<engram_id>/` for manual or auto-quarantine rollback.
        """
        live_dir = os.path.join(tier_root, engram_id)
        rollback_dir = os.path.join(tier_root, f".rollback_{uuid.uuid4().hex[:12]}")
        barrier_root = self._barrier_root_for(tier, agent_id)
        had_previous = False

        with state_barrier(barrier_root):
            try:
                if os.path.exists(live_dir):
                    os.replace(live_dir, rollback_dir)
                    had_previous = True

                os.replace(staging_dir, live_dir)

                now_iso = datetime.now(timezone.utc).isoformat()
                record = {
                    "version": manifest["version"],
                    "tier": int(tier),
                    "trust_tier": manifest["trust_tier"],
                    "installed_at": now_iso,
                }
                if extra_state_meta:
                    record.update(extra_state_meta)

                if tier == EngramTier.AGENT_PRIVATE and agent_id:
                    state = self.load_agent_state(agent_id)
                    state.setdefault("installed", {})[engram_id] = record
                    state.setdefault("quarantined", {}).pop(engram_id, None)
                    state.setdefault("consecutive_faults", {})[engram_id] = 0
                    if enable_for_agent and engram_id in state.get("disabled_engrams", []):
                        state["disabled_engrams"] = [
                            x for x in state["disabled_engrams"] if x != engram_id
                        ]
                    atomic_json_write(
                        self._state_file_for_tier(EngramTier.AGENT_PRIVATE, agent_id),
                        state,
                    )
                elif tier == EngramTier.HOST_SHARED:
                    host_state = self.load_host_state()
                    host_state.setdefault("installed", {})[engram_id] = record
                    atomic_json_write(
                        self._state_file_for_tier(EngramTier.HOST_SHARED),
                        host_state,
                    )
                    if agent_id and enable_for_agent:
                        agent_state = self.load_agent_state(agent_id)
                        opt_in = set(agent_state.get("tier1_opt_in", []))
                        opt_in.add(engram_id)
                        agent_state["tier1_opt_in"] = sorted(opt_in)
                        agent_state["disabled_engrams"] = [
                            x for x in agent_state.get("disabled_engrams", []) if x != engram_id
                        ]
                        self._save_agent_state(agent_id, agent_state)

            except Exception:
                # Atomic rollback: remove partial cutover and restore prior live Engram
                if os.path.exists(live_dir):
                    shutil.rmtree(live_dir, ignore_errors=True)
                if had_previous and os.path.exists(rollback_dir):
                    try:
                        os.replace(rollback_dir, live_dir)
                    except OSError as restore_err:
                        logger.error(
                            f"EngramManager: Critical rollback restore error for '{engram_id}': {restore_err}"
                        )
                raise
            finally:
                if os.path.exists(staging_dir):
                    shutil.rmtree(staging_dir, ignore_errors=True)

            # Commit succeeded; either preserve prior version in .rollback/<engram_id>/ or remove it
            if had_previous and os.path.exists(rollback_dir):
                if preserve_rollback:
                    rb_parent = os.path.join(tier_root, ".rollback")
                    os.makedirs(rb_parent, exist_ok=True)
                    canonical_rb = os.path.join(rb_parent, engram_id)
                    stale_rb = os.path.join(rb_parent, f".stale_{engram_id}_{uuid.uuid4().hex[:8]}")
                    try:
                        if os.path.exists(canonical_rb):
                            os.replace(canonical_rb, stale_rb)
                        os.replace(rollback_dir, canonical_rb)
                    finally:
                        if os.path.exists(stale_rb):
                            shutil.rmtree(stale_rb, ignore_errors=True)
                        if os.path.exists(rollback_dir):
                            shutil.rmtree(rollback_dir, ignore_errors=True)
                else:
                    shutil.rmtree(rollback_dir, ignore_errors=True)

        if agent_id:
            self.unload_engram_modules(agent_id, engram_id)

        return os.path.abspath(live_dir)

    def install_oap(
        self,
        archive_path: str,
        tier: EngramTier,
        agent_id: Optional[str] = None,
        *,
        actor: str = "human",
        target_agent_id: Optional[str] = None,
        settings_manager: Optional[Any] = None,
        enable_for_agent: bool = True,
        check_core_version: bool = True,
    ) -> ResolvedEngram:
        """Verifies, canary-stages, and atomically installs an `.oap` archive into Tier 1 or Tier 2.

        Any verification, capability, syntax, or entrypoint failure leaves the prior active
        Engram completely untouched.
        """
        resolved_tier = EngramTier(tier)
        eff_target = target_agent_id if target_agent_id is not None else agent_id

        decision = self.governance.can_modify_engram(
            agent_id or "",
            resolved_tier,
            target_agent_id=eff_target,
            actor=actor,
        )
        if not decision.allowed:
            raise EngramGovernanceError(f"[{decision.code}] {decision.reason}")

        # 1. Verify archive integrity, Zip-Slip, symlinks, CHECKSUMS.sha256, and manifest v1
        verify_res = verify_oap_archive(
            archive_path,
            check_core_version=check_core_version,
        )
        if not verify_res.valid or not verify_res.manifest:
            raise OapValidationError(verify_res.error or "Invalid .oap archive")

        # 1b. Verify optional sidecar VALIDATION_REPORT.json SHA-256 (WS3-04)
        _verify_oap_sidecar_report(archive_path)

        manifest = dict(verify_res.manifest)
        engram_id = manifest["engram_id"]

        # 2. Enforce non-shadowable system_protected Tier 0 invariant
        t0_map = self.discover_tier(EngramTier.SYSTEM)
        if engram_id in t0_map and bool(t0_map[engram_id][1].get("system_protected", False)):
            raise EngramGovernanceError(
                f"Cannot install '{engram_id}' into Tier {int(resolved_tier)}: "
                f"Tier 0 Engram '{engram_id}' is marked system_protected."
            )

        # 3. Enforce capability ceilings strictly BEFORE unpacking or importing
        if resolved_tier == EngramTier.AGENT_PRIVATE:
            if not eff_target:
                raise ValueError("agent_id is required for Tier 2 installation")
            cap_res = self.governance.validate_capabilities(
                eff_target,
                manifest.get("required_capabilities", []),
                settings_manager=settings_manager,
                tier=resolved_tier,
            )
            if not cap_res.allowed:
                raise EngramCapabilityError(
                    f"Installation of '{engram_id}' rejected by capability ceiling for "
                    f"agent '{eff_target}': {cap_res.reason}"
                )
        elif eff_target and enable_for_agent:
            cap_res = self.governance.validate_capabilities(
                eff_target,
                manifest.get("required_capabilities", []),
                settings_manager=settings_manager,
                tier=resolved_tier,
            )
            if not cap_res.allowed:
                raise EngramCapabilityError(
                    f"Installation/opt-in of '{engram_id}' rejected by capability ceiling for "
                    f"agent '{eff_target}': {cap_res.reason}"
                )

        # 4. Unpack into sibling .staging_<uuid> directory
        tier_root = (
            self.get_agent_engrams_dir(eff_target)
            if resolved_tier == EngramTier.AGENT_PRIVATE
            else self.packages_dir
        )
        os.makedirs(tier_root, exist_ok=True)
        staging_dir = os.path.join(tier_root, f".staging_{uuid.uuid4().hex[:12]}")

        with self._lock:
            try:
                unpack_oap_archive(
                    archive_path,
                    staging_dir,
                    check_core_version=check_core_version,
                )
                # 5. Static AST entrypoint & syntax validation (ZERO in-process code execution)
                _smoke_validate_engram_dir(staging_dir, manifest)

                # 5b. Static AST security & capability gate (WS3-04)
                _static_security_check_engram_dir(
                    staging_dir,
                    manifest,
                    governance=self.governance,
                    agent_id=eff_target or "",
                    tier=resolved_tier,
                    settings_manager=settings_manager,
                )

                # 6. Atomic commit with rollback safety under state_barrier
                live_path = self._atomic_commit_staged_dir(
                    staging_dir=staging_dir,
                    tier_root=tier_root,
                    engram_id=engram_id,
                    tier=resolved_tier,
                    manifest=manifest,
                    agent_id=eff_target,
                    enable_for_agent=enable_for_agent,
                )
            except Exception:
                if os.path.exists(staging_dir):
                    shutil.rmtree(staging_dir, ignore_errors=True)
                raise

        return ResolvedEngram(
            engram_id=engram_id,
            tier=resolved_tier,
            path=live_path,
            manifest=manifest,
            agent_id=eff_target or "",
            enabled=True,
        )

    # ------------------------------------------------------------------
    # Copy-on-Write Forking & Upstream Drift Detection
    # ------------------------------------------------------------------
    def fork_to_agent(
        self,
        engram_id: str,
        agent_id: str,
        *,
        source_tier: Optional[EngramTier] = None,
        actor: str = "agent",
        settings_manager: Optional[Any] = None,
    ) -> ResolvedEngram:
        """Copies a Tier 0 or Tier 1 Engram into an agent's Tier 2 workspace with drift metadata.

        Keeps the exact `engram_id` for clean Tier 2 shadowing while recording
        `trust_tier = "agent_private"` and `forked_from_version` / `forked_from_tier`.
        Refuses `system_protected: true` Engrams.
        """
        if not is_valid_engram_id(engram_id):
            raise ValueError(f"Invalid engram_id: {engram_id!r}")

        access = self.governance.can_access_agent_state(agent_id, agent_id)
        if not access.allowed:
            raise EngramGovernanceError(f"[{access.code}] {access.reason}")

        decision = self.governance.can_modify_engram(
            agent_id,
            EngramTier.AGENT_PRIVATE,
            target_agent_id=agent_id,
            actor=actor,
        )
        if not decision.allowed:
            raise EngramGovernanceError(f"[{decision.code}] {decision.reason}")

        t0_map = self.discover_tier(EngramTier.SYSTEM)
        t1_map = self.discover_tier(EngramTier.HOST_SHARED)

        if engram_id in t0_map and bool(t0_map[engram_id][1].get("system_protected", False)):
            raise EngramGovernanceError(
                f"Cannot fork system_protected Tier 0 Engram '{engram_id}'."
            )

        chosen_tier: Optional[EngramTier] = None
        chosen_entry: Optional[Tuple[str, Dict[str, Any]]] = None

        if source_tier is not None:
            st = EngramTier(source_tier)
            if st == EngramTier.SYSTEM:
                chosen_tier, chosen_entry = st, t0_map.get(engram_id)
            elif st == EngramTier.HOST_SHARED:
                chosen_tier, chosen_entry = st, t1_map.get(engram_id)
            else:
                raise ValueError("source_tier for fork_to_agent must be SYSTEM (0) or HOST_SHARED (1)")
        else:
            if engram_id in t1_map:
                chosen_tier, chosen_entry = EngramTier.HOST_SHARED, t1_map[engram_id]
            elif engram_id in t0_map:
                chosen_tier, chosen_entry = EngramTier.SYSTEM, t0_map[engram_id]

        if chosen_entry is None or chosen_tier is None:
            raise FileNotFoundError(
                f"Engram '{engram_id}' not found in Tier 0 or Tier 1 for forking."
            )

        src_path, src_manifest = chosen_entry
        if bool(src_manifest.get("system_protected", False)):
            raise EngramGovernanceError(
                f"Cannot fork system_protected Engram '{engram_id}'."
            )

        # Enforce agent's capability ceiling before forking
        cap_res = self.governance.validate_capabilities(
            agent_id,
            src_manifest.get("required_capabilities", []),
            settings_manager=settings_manager,
            tier=EngramTier.AGENT_PRIVATE,
        )
        if not cap_res.allowed:
            raise EngramCapabilityError(
                f"Cannot fork '{engram_id}' to agent '{agent_id}': {cap_res.reason}"
            )

        tier_root = self.get_agent_engrams_dir(agent_id)
        os.makedirs(tier_root, exist_ok=True)
        staging_dir = os.path.join(tier_root, f".staging_{uuid.uuid4().hex[:12]}")

        forked_manifest = dict(src_manifest)
        forked_manifest["trust_tier"] = "agent_private"
        forked_manifest["system_protected"] = False
        forked_manifest["forked_from_version"] = src_manifest["version"]
        forked_manifest["forked_from_tier"] = _tier_name(chosen_tier)
        forked_manifest["forked_at"] = datetime.now(timezone.utc).isoformat()

        with self._lock:
            try:
                _copy_engram_tree(src_path, staging_dir)
                atomic_json_write(os.path.join(staging_dir, "manifest.json"), forked_manifest)
                _smoke_validate_engram_dir(staging_dir, forked_manifest)

                live_path = self._atomic_commit_staged_dir(
                    staging_dir=staging_dir,
                    tier_root=tier_root,
                    engram_id=engram_id,
                    tier=EngramTier.AGENT_PRIVATE,
                    manifest=forked_manifest,
                    agent_id=agent_id,
                    enable_for_agent=True,
                    extra_state_meta={
                        "forked_from_version": src_manifest["version"],
                        "forked_from_tier": _tier_name(chosen_tier),
                    },
                )
            except Exception:
                if os.path.exists(staging_dir):
                    shutil.rmtree(staging_dir, ignore_errors=True)
                raise

        return ResolvedEngram(
            engram_id=engram_id,
            tier=EngramTier.AGENT_PRIVATE,
            path=live_path,
            manifest=forked_manifest,
            agent_id=agent_id,
            enabled=True,
            forked_from_version=src_manifest["version"],
            forked_from_tier=_tier_name(chosen_tier),
        )

    def check_upstream_drift(self, agent_id: str) -> List[UpstreamDriftReport]:
        """Detects Tier 2 forked Engrams whose upstream Tier 0/1 version has changed."""
        t0_map = self.discover_tier(EngramTier.SYSTEM)
        t1_map = self.discover_tier(EngramTier.HOST_SHARED)
        t2_map = self.discover_tier(EngramTier.AGENT_PRIVATE, agent_id=agent_id)
        state = self.load_agent_state(agent_id)
        installed_meta = state.get("installed", {})

        reports: List[UpstreamDriftReport] = []
        for eid, (_, local_manifest) in sorted(t2_map.items()):
            meta = installed_meta.get(eid, {})
            forked_ver = local_manifest.get("forked_from_version") or meta.get("forked_from_version")
            if not forked_ver:
                continue

            forked_tier = _parse_tier_name(
                local_manifest.get("forked_from_tier") or meta.get("forked_from_tier")
            )

            upstream_tier: Optional[EngramTier] = None
            upstream_manifest: Optional[Dict[str, Any]] = None
            if forked_tier == EngramTier.HOST_SHARED and eid in t1_map:
                upstream_tier, upstream_manifest = EngramTier.HOST_SHARED, t1_map[eid][1]
            elif forked_tier == EngramTier.SYSTEM and eid in t0_map:
                upstream_tier, upstream_manifest = EngramTier.SYSTEM, t0_map[eid][1]
            elif forked_tier is None:
                if eid in t1_map:
                    upstream_tier, upstream_manifest = EngramTier.HOST_SHARED, t1_map[eid][1]
                elif eid in t0_map:
                    upstream_tier, upstream_manifest = EngramTier.SYSTEM, t0_map[eid][1]

            if upstream_manifest is None or upstream_tier is None:
                continue

            upstream_ver = str(upstream_manifest.get("version", ""))
            if upstream_ver and upstream_ver != forked_ver:
                up_tuple = parse_semver(upstream_ver)
                fk_tuple = parse_semver(forked_ver)
                is_newer = bool(up_tuple and fk_tuple and up_tuple > fk_tuple)
                reports.append(
                    UpstreamDriftReport(
                        engram_id=eid,
                        agent_id=agent_id,
                        forked_from_version=forked_ver,
                        local_version=str(local_manifest.get("version", "")),
                        upstream_tier=upstream_tier,
                        upstream_version=upstream_ver,
                        is_upstream_newer=is_newer,
                        message=(
                            f"Upstream updated ({_tier_name(upstream_tier)} {forked_ver} -> "
                            f"{upstream_ver}) — review diff for Tier 2 fork '{eid}'."
                        ),
                    )
                )

        return reports

    # ------------------------------------------------------------------
    # Local Peer Engram Commons Export
    # ------------------------------------------------------------------
    def export_to_commons(
        self,
        engram_id: str,
        agent_id: str,
        *,
        rationale: Optional[str] = None,
        validation_report: Optional[Dict[str, Any]] = None,
        output_filename: Optional[str] = None,
    ) -> str:
        """Exports an agent's Tier 2 Engram as a verified `.oap` bundle into `engram_commons/`.

        Requires a non-empty `RATIONALE.md` (either already inside the Tier 2 Engram or supplied
        via `rationale`). Cross-agent installation from `engram_commons/` still requires explicit
        human confirmation in v0.4.x.
        """
        if not is_valid_engram_id(engram_id):
            raise ValueError(f"Invalid engram_id: {engram_id!r}")

        access = self.governance.can_access_agent_state(agent_id, agent_id)
        if not access.allowed:
            raise EngramGovernanceError(f"[{access.code}] {access.reason}")

        t2_map = self.discover_tier(EngramTier.AGENT_PRIVATE, agent_id=agent_id)
        if engram_id not in t2_map:
            raise FileNotFoundError(
                f"Tier 2 Engram '{engram_id}' not found for agent '{agent_id}'"
            )

        src_path, manifest = t2_map[engram_id]
        os.makedirs(self.commons_dir, exist_ok=True)

        safe_agent = re.sub(r"[^A-Za-z0-9_-]", "_", agent_id).strip("_") or "agent"
        filename = output_filename or f"{engram_id}-{manifest['version']}-{safe_agent}.oap"
        if not filename.endswith(".oap"):
            filename += ".oap"
        if "/" in filename or "\\" in filename or ".." in filename:
            raise ValueError(f"Unsafe commons output_filename: {filename!r}")
        out_path = os.path.join(self.commons_dir, filename)

        with tempfile.TemporaryDirectory(prefix="openamity_commons_export_") as tmp_dir:
            bundle_dir = os.path.join(tmp_dir, engram_id)
            _copy_engram_tree(src_path, bundle_dir)

            rationale_path = os.path.join(bundle_dir, "RATIONALE.md")
            if rationale is not None:
                with open(rationale_path, "w", encoding="utf-8") as rf:
                    rf.write(rationale)

            if validation_report is not None:
                atomic_json_write(
                    os.path.join(bundle_dir, "VALIDATION_REPORT.json"),
                    validation_report,
                )

            pack_oap_archive(bundle_dir, out_path, require_rationale=True)
            verify_res = verify_oap_archive(out_path, require_rationale=True)
            if not verify_res.valid:
                try:
                    os.remove(out_path)
                except OSError:
                    pass
                raise OapValidationError(
                    f"Commons export verification failed: {verify_res.error}"
                )

        return os.path.abspath(out_path)

    # ------------------------------------------------------------------
    # Startup Hygiene: Stale Staging / Rollback Reaping
    # ------------------------------------------------------------------
    def reap_stale_artifacts(
        self,
        *,
        max_age_hours: float = 24.0,
        agent_ids: Optional[Iterable[str]] = None,
    ) -> int:
        """Removes orphaned `.staging_*` and `.rollback_*` directories older than `max_age_hours`."""
        dirs_to_scan: List[str] = [self.packages_dir]

        if agent_ids is not None:
            for aid in agent_ids:
                dirs_to_scan.append(self.get_agent_engrams_dir(aid))
        else:
            agents_root = os.path.join(paths.get_app_data_dir(), "agents")
            if os.path.isdir(agents_root):
                try:
                    for entry in os.scandir(agents_root):
                        if entry.is_dir(follow_symlinks=False):
                            dirs_to_scan.append(os.path.join(entry.path, "engrams"))
                except OSError:
                    pass

        now = time.time()
        max_age_sec = max_age_hours * 3600.0
        reaped = 0

        for target_dir in dirs_to_scan:
            if not target_dir or not os.path.isdir(target_dir):
                continue
            try:
                for entry in os.scandir(target_dir):
                    if not entry.name.startswith((".staging_", ".rollback_")):
                        continue
                    try:
                        st = entry.stat(follow_symlinks=False)
                        if (now - st.st_mtime) > max_age_sec:
                            if entry.is_dir(follow_symlinks=False):
                                shutil.rmtree(entry.path, ignore_errors=True)
                            else:
                                os.remove(entry.path)
                            reaped += 1
                            logger.info(f"EngramManager: Reaped stale artifact '{entry.path}'")
                    except OSError as exc:
                        logger.debug(f"EngramManager: Failed reaping '{entry.path}': {exc}")
            except OSError:
                continue

        return reaped
