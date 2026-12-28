"""Open Amity Package (.oap) streaming archive engine & manifest v1 validator.

Reuses streaming ZIP I/O and archive security patterns from src/core/backup_manager.py:
- 64 KB chunked streaming ZIP writes with incremental SHA-256 digesting
- Zip-Slip containment (rejects leading '/', '..', backslashes, drive letters, NUL)
- Symlink member rejection (on both pack and verify/unpack)
- Duplicate archive member rejection
- Deterministic sorted CHECKSUMS.sha256 inventory verification
- Pure-Python module enforcement (rejects native compiled extensions)
- manifest.json v1 schema validation (retaining forward-compatible
  `vendored_wheels` and `ed25519_signature` fields per Step 01 §7.1)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import base64
import hashlib
import hmac
import json
import os
import re
import stat
import uuid
import zipfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from core.backup_manager import _stream_file_to_zip
from core.runtime_governance import ALL_CAPABILITIES
from core.uid_generator import is_valid_agent_uid
from core.version import __version__ as CORE_VERSION

MANIFEST_VERSION = 1

# Decompression-bomb and archive resource ceilings (WS2-05 / WS3-17 / WS7-15)
MAX_OAP_ARCHIVE_BYTES = 50 * 1024 * 1024        # 50 MiB compressed archive
MAX_OAP_ENTRIES = 2000                          # Max ZIP directory entries
MAX_OAP_METADATA_BYTES = 2 * 1024 * 1024        # 2 MiB for manifest.json / CHECKSUMS.sha256 / RATIONALE.md
MAX_OAP_MEMBER_BYTES = 50 * 1024 * 1024         # 50 MiB max single decompressed member
MAX_OAP_TOTAL_UNCOMPRESSED_BYTES = 200 * 1024 * 1024  # 200 MiB cumulative decompressed ceiling
MAX_OAP_COMPRESSION_RATIO = 100.0               # Applied to members > _RATIO_CHECK_MIN_BYTES
_RATIO_CHECK_MIN_BYTES = 1024 * 1024            # 1 MiB threshold before ratio check applies
_ED25519_HEX_REGEX = re.compile(r"^[0-9a-fA-F]{128}$")

VALID_TRUST_TIERS: frozenset[str] = frozenset(
    {"official", "verified", "local_user", "agent_private"}
)

VALID_PILLARS: tuple[str, ...] = (
    "cognitive_workers",
    "tools",
    "voice_workers",
    "media_workers",
    "gui",
    "agents",
    "cognitive_organs",
)

ENGRAM_ID_REGEX = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
SEMVER_REGEX = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:[-+][0-9A-Za-z.-]+)?$")
PYTHON_IDENT_REGEX = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
CHECKSUM_LINE_REGEX = re.compile(r"^([0-9a-f]{64})  (.+)$")

_EXCLUDED_PACK_DIRS: frozenset[str] = frozenset(
    {"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".cache"}
)
_EXCLUDED_PACK_FILES: frozenset[str] = frozenset({".DS_Store"})
_EXCLUDED_PACK_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo")
_NATIVE_EXT_REGEX = re.compile(r"\.(?:so(?:\.\d+)*|pyd|dll|dylib)$", re.IGNORECASE)


class OapValidationError(ValueError):
    """Raised when an .oap archive or manifest.json fails security or schema checks."""


@dataclass(frozen=True)
class OapVerifyResult:
    """Result returned by verify_oap_archive / unpack_oap_archive."""

    valid: bool
    manifest: Optional[Dict[str, Any]] = None
    checksums: Dict[str, str] = field(default_factory=dict)
    file_count: int = 0
    archive_size: int = 0
    has_tests: bool = False
    has_rationale: bool = False
    error: str = ""
    errors: tuple[str, ...] = ()


def is_valid_engram_id(engram_id: Any) -> bool:
    """Validates an Engram slug (safe directory name & Python namespace segment)."""
    return isinstance(engram_id, str) and bool(ENGRAM_ID_REGEX.match(engram_id))


def parse_semver(version_str: Any) -> Optional[Tuple[int, int, int]]:
    """Parses a semver string into its (major, minor, patch) numeric tuple."""
    if not isinstance(version_str, str):
        return None
    m = SEMVER_REGEX.match(version_str.strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def is_core_version_compatible(
    min_core_version: str,
    current_core_version: Optional[str] = None,
) -> bool:
    """Returns True if current_core_version >= min_core_version (numeric semver)."""
    req = parse_semver(min_core_version)
    cur = parse_semver(current_core_version or CORE_VERSION)
    if req is None or cur is None:
        return False
    return cur >= req


def is_safe_archive_relpath(raw_name: str) -> Tuple[bool, str]:
    """Validates a single ZIP member path against Zip-Slip and malformed segments."""
    if not isinstance(raw_name, str) or not raw_name:
        return False, "Empty archive member path"
    if "\x00" in raw_name:
        return False, f"NUL byte in archive path: {raw_name!r}"
    if "\\" in raw_name:
        return False, f"Backslash path separator forbidden in archive path: {raw_name!r}"
    if raw_name.startswith("/"):
        return False, f"Absolute archive path forbidden: {raw_name!r}"

    trimmed = raw_name.rstrip("/")
    if not trimmed:
        return False, f"Invalid root archive path: {raw_name!r}"

    parts = trimmed.split("/")
    if ":" in parts[0]:
        return False, f"Drive-qualified archive path forbidden: {raw_name!r}"
    for part in parts:
        if part in ("", ".", ".."):
            return False, f"Unsafe path segment in archive path: {raw_name!r}"

    return True, ""


def _is_native_binary_path(relpath: str) -> bool:
    return bool(_NATIVE_EXT_REGEX.search(relpath))


def _is_valid_python_entrypoint(entrypoint: Any, *, allow_json_path: bool = False) -> bool:
    """Validates 'engram.module:SymbolName' (or relative .json path for agents pillar)."""
    if not isinstance(entrypoint, str) or not entrypoint.strip():
        return False
    ep = entrypoint.strip()
    if allow_json_path and ":" not in ep and ep.endswith(".json"):
        ok, _ = is_safe_archive_relpath(ep)
        return ok
    if ep.count(":") != 1:
        return False
    mod_part, sym_part = ep.split(":", 1)
    if not mod_part or not sym_part:
        return False
    if not PYTHON_IDENT_REGEX.match(sym_part):
        return False
    segments = mod_part.split(".")
    if not segments or segments[0] != "engram":
        return False
    return all(PYTHON_IDENT_REGEX.match(seg) for seg in segments)


def build_default_manifest(
    engram_id: str,
    *,
    version: str = "0.1.0",
    min_core_version: str = "0.4.0",
    trust_tier: str = "local_user",
    system_protected: bool = False,
    author_uid: str = "",
    required_capabilities: Optional[Iterable[str]] = None,
    pillars: Optional[Mapping[str, List[str]]] = None,
    settings_schema: Optional[Dict[str, Any]] = None,
    vendored_wheels: Optional[List[str]] = None,
    ed25519_signature: str = "",
) -> Dict[str, Any]:
    """Constructs a canonical manifest.json v1 dictionary."""
    pillar_map: Dict[str, List[str]] = {p: [] for p in VALID_PILLARS}
    if pillars:
        for key, vals in pillars.items():
            pillar_map[key] = list(vals)

    return {
        "manifest_version": MANIFEST_VERSION,
        "engram_id": engram_id,
        "version": version,
        "min_core_version": min_core_version,
        "trust_tier": trust_tier,
        "system_protected": bool(system_protected),
        "author_uid": author_uid,
        "ed25519_signature": ed25519_signature,
        "required_capabilities": list(required_capabilities or []),
        "vendored_wheels": list(vendored_wheels or []),
        "settings_schema": dict(settings_schema or {}),
        "pillars": pillar_map,
    }


def validate_manifest_dict(data: Any) -> Tuple[bool, List[str]]:
    """Validates a parsed manifest.json dictionary against the v1 schema."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return False, ["manifest.json root must be a JSON object"]

    # manifest_version
    mv = data.get("manifest_version")
    if isinstance(mv, bool) or mv != MANIFEST_VERSION:
        errors.append(f"manifest_version must be integer {MANIFEST_VERSION}, got {mv!r}")

    # engram_id
    engram_id = data.get("engram_id")
    if not is_valid_engram_id(engram_id):
        errors.append(
            f"engram_id must match {ENGRAM_ID_REGEX.pattern!r}, got {engram_id!r}"
        )

    # version & min_core_version
    if parse_semver(data.get("version")) is None:
        errors.append(f"version must be a valid semver string, got {data.get('version')!r}")
    if parse_semver(data.get("min_core_version")) is None:
        errors.append(
            f"min_core_version must be a valid semver string, got {data.get('min_core_version')!r}"
        )

    # trust_tier
    trust_tier = data.get("trust_tier")
    if trust_tier not in VALID_TRUST_TIERS:
        errors.append(
            f"trust_tier must be one of {sorted(VALID_TRUST_TIERS)}, got {trust_tier!r}"
        )

    # system_protected
    if not isinstance(data.get("system_protected"), bool):
        errors.append("system_protected must be a boolean")

    # author_uid (optional string; validate Crockford UID if prefixed with +OA-)
    author_uid = data.get("author_uid", "")
    if not isinstance(author_uid, str):
        errors.append("author_uid must be a string")
    elif author_uid.startswith("+OA-") and not is_valid_agent_uid(author_uid):
        errors.append(f"author_uid '{author_uid}' is not a valid +OA-XXXX-XXXX UID")

    # Forward-compatible ed25519_signature (retained in v1 schema per §7.1)
    ed25519_sig = data.get("ed25519_signature", "")
    if not isinstance(ed25519_sig, str):
        errors.append("ed25519_signature must be a string")
    elif ed25519_sig:
        sig_clean = ed25519_sig.strip()
        is_valid_hex = bool(_ED25519_HEX_REGEX.match(sig_clean))
        is_valid_b64 = False
        if not is_valid_hex:
            try:
                decoded = base64.b64decode(sig_clean, validate=True)
                is_valid_b64 = len(decoded) == 64
            except Exception:
                is_valid_b64 = False
        if not (is_valid_hex or is_valid_b64):
            errors.append(
                "ed25519_signature must be empty or a valid 64-byte Ed25519 hex/base64 signature"
            )

    # required_capabilities
    req_caps = data.get("required_capabilities")
    if not isinstance(req_caps, list):
        errors.append("required_capabilities must be a list of strings")
    else:
        for cap in req_caps:
            if not isinstance(cap, str) or cap not in ALL_CAPABILITIES:
                errors.append(f"Unknown or invalid capability in required_capabilities: {cap!r}")

    # Forward-compatible vendored_wheels (retained in v1 schema per §7.1)
    wheels = data.get("vendored_wheels", [])
    if not isinstance(wheels, list):
        errors.append("vendored_wheels must be a list of relative wheel paths")
    else:
        for whl in wheels:
            if not isinstance(whl, str) or not whl.endswith(".whl"):
                errors.append(f"Invalid vendored_wheels entry (must be .whl path): {whl!r}")
            else:
                ok_p, p_err = is_safe_archive_relpath(whl)
                if not ok_p:
                    errors.append(f"Unsafe vendored_wheels path {whl!r}: {p_err}")

    # settings_schema
    settings_schema = data.get("settings_schema", {})
    if not isinstance(settings_schema, dict):
        errors.append("settings_schema must be a JSON object")

    # pillars
    pillars = data.get("pillars")
    if not isinstance(pillars, dict):
        errors.append("pillars must be a JSON object")
    else:
        for p_key, p_vals in pillars.items():
            if p_key not in VALID_PILLARS:
                errors.append(f"Unknown pillar '{p_key}' (valid: {list(VALID_PILLARS)})")
                continue
            if not isinstance(p_vals, list):
                errors.append(f"pillars.{p_key} must be a list")
                continue
            allow_json = p_key == "agents"
            for ep in p_vals:
                if not _is_valid_python_entrypoint(ep, allow_json_path=allow_json):
                    errors.append(
                        f"Invalid entrypoint {ep!r} in pillars.{p_key} "
                        f"(expected 'engram.<module>:<Symbol>')"
                    )

    # Optional provenance fields (e.g., set by fork_to_agent)
    for opt_str_field in (
        "forked_from_version",
        "forked_from_tier",
        "forked_at",
        "description",
        "display_name",
        "directory_summary",
    ):
        if opt_str_field in data and data[opt_str_field] is not None:
            if not isinstance(data[opt_str_field], str):
                errors.append(f"{opt_str_field} must be a string when present")
    if data.get("forked_from_version"):
        if parse_semver(data["forked_from_version"]) is None:
            errors.append(
                f"forked_from_version must be a valid semver string, got {data['forked_from_version']!r}"
            )

    # Optional Pillar 2 deferred-loading metadata
    if "loading" in data and data["loading"] is not None:
        loading_val = data["loading"]
        if not isinstance(loading_val, str) or loading_val not in ("eager", "deferred"):
            errors.append(
                f"loading must be 'eager' or 'deferred' when present, got {loading_val!r}"
            )
    if "hot_commands" in data and data["hot_commands"] is not None:
        hot_cmds = data["hot_commands"]
        if not isinstance(hot_cmds, list) or not all(
            isinstance(c, str) and bool(c.strip()) for c in hot_cmds
        ):
            errors.append("hot_commands must be a list of non-empty strings when present")

    return len(errors) == 0, errors


def compute_file_sha256(file_path: str, chunk_size: int = 65536) -> str:
    """Computes streaming SHA-256 hex digest of a file on disk."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def format_checksums(checksums: Mapping[str, str]) -> str:
    """Formats deterministic sorted CHECKSUMS.sha256 text ('<sha256>  <relpath>\\n')."""
    lines = [f"{checksums[rel]}  {rel}" for rel in sorted(checksums.keys())]
    return ("\n".join(lines) + "\n") if lines else ""


def parse_checksums(text: str) -> Dict[str, str]:
    """Parses CHECKSUMS.sha256 text, rejecting malformed lines, unsafe paths, or duplicates."""
    result: Dict[str, str] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        match = CHECKSUM_LINE_REGEX.match(raw_line.rstrip("\r\n"))
        if not match:
            raise OapValidationError(f"Malformed CHECKSUMS.sha256 entry at line {lineno}")
        digest, relpath = match.group(1), match.group(2)
        ok, err = is_safe_archive_relpath(relpath)
        if not ok:
            raise OapValidationError(f"Unsafe path in CHECKSUMS.sha256 line {lineno}: {err}")
        if relpath == "CHECKSUMS.sha256":
            raise OapValidationError("CHECKSUMS.sha256 must not self-reference CHECKSUMS.sha256")
        if relpath in result:
            raise OapValidationError(f"Duplicate path in CHECKSUMS.sha256: {relpath}")
        result[relpath] = digest
    return result


def _collect_packable_files(source_dir: str) -> List[Tuple[str, str]]:
    """Deterministically collects (abs_path, posix_relpath) pairs, rejecting symlinks & native libs."""
    abs_root = os.path.abspath(source_dir)
    if not os.path.isdir(abs_root):
        raise OapValidationError(f"Source Engram directory does not exist: {source_dir}")
    if os.path.islink(abs_root):
        raise OapValidationError(f"Source Engram root must not be a symlink: {source_dir}")

    collected: List[Tuple[str, str]] = []
    for root, dirs, files in os.walk(abs_root, followlinks=False):
        # Prune ignored directories and reject symlinked directories
        kept_dirs = []
        for d in sorted(dirs):
            if d in _EXCLUDED_PACK_DIRS or d.startswith((".staging_", ".rollback_")):
                continue
            full_d = os.path.join(root, d)
            if os.path.islink(full_d):
                raise OapValidationError(f"Symlink directory not allowed in .oap package: {full_d}")
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fname in sorted(files):
            if fname in _EXCLUDED_PACK_FILES or fname.endswith(_EXCLUDED_PACK_SUFFIXES):
                continue
            full_f = os.path.join(root, fname)
            if os.path.islink(full_f):
                raise OapValidationError(f"Symlink file not allowed in .oap package: {full_f}")
            st = os.stat(full_f)
            if not stat.S_ISREG(st.st_mode):
                raise OapValidationError(f"Non-regular file not allowed in .oap package: {full_f}")

            rel_os = os.path.relpath(full_f, abs_root)
            rel_posix = rel_os.replace(os.sep, "/")
            if rel_posix == "CHECKSUMS.sha256":
                # Regenerated deterministically during pack
                continue
            ok, err = is_safe_archive_relpath(rel_posix)
            if not ok:
                raise OapValidationError(err)
            if _is_native_binary_path(rel_posix):
                raise OapValidationError(
                    f"Native binary extension forbidden in pure-Python .oap package: {rel_posix}"
                )
            collected.append((full_f, rel_posix))

    collected.sort(key=lambda pair: pair[1])
    return collected


def _is_declarative_preset_manifest(manifest: Mapping[str, Any]) -> bool:
    """Returns True if manifest declares ONLY JSON-backed Pillar 6 (`agents`) entrypoints."""
    pillars = manifest.get("pillars")
    if not isinstance(pillars, Mapping):
        return False
    agents_eps = pillars.get("agents") or []
    if not agents_eps:
        return False
    for p_key, p_vals in pillars.items():
        if p_key != "agents" and p_vals:
            return False
    return all(isinstance(ep, str) and ":" not in ep and ep.endswith(".json") for ep in agents_eps)


def pack_oap_archive(
    source_dir: str,
    output_path: str,
    *,
    require_rationale: bool = False,
) -> Dict[str, Any]:
    """Packs a validated Engram directory into a deterministic streaming .oap ZIP archive.

    Writes atomically via a sibling temporary file + os.replace().
    Returns metadata including manifest, checksums, archive_path, and archive_size.
    """
    abs_source = os.path.abspath(source_dir)
    manifest_path = os.path.join(abs_source, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise OapValidationError(f"Missing manifest.json in {source_dir}")

    try:
        with open(manifest_path, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
    except Exception as exc:
        raise OapValidationError(f"Invalid JSON in manifest.json: {exc}") from exc

    ok_manifest, manifest_errors = validate_manifest_dict(manifest)
    if not ok_manifest:
        raise OapValidationError(
            f"manifest.json validation failed: {'; '.join(manifest_errors)}"
        )

    files = _collect_packable_files(abs_source)
    rel_set = {rel for _, rel in files}
    if _is_declarative_preset_manifest(manifest):
        for ep in manifest["pillars"]["agents"]:
            if ep not in rel_set:
                raise OapValidationError(f"Declarative preset Engram missing declared JSON file: {ep}")
    elif not any(rel.startswith("engram/") for rel in rel_set):
        raise OapValidationError("Engram source directory must contain an 'engram/' module directory")

    if require_rationale:
        rationale_file = os.path.join(abs_source, "RATIONALE.md")
        if "RATIONALE.md" not in rel_set or os.path.getsize(rationale_file) == 0:
            raise OapValidationError("RATIONALE.md is required and must be non-empty")

    abs_out = os.path.abspath(output_path)
    out_dir = os.path.dirname(abs_out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    temp_path = f"{abs_out}.tmp_{uuid.uuid4().hex[:8]}"
    checksums: Dict[str, str] = {}
    try:
        with zipfile.ZipFile(temp_path, mode="w") as zf:
            for full_path, arcname in files:
                sha = _stream_file_to_zip(zf, full_path, arcname)
                checksums[arcname] = sha

            checksum_text = format_checksums(checksums)
            zinfo = zipfile.ZipInfo("CHECKSUMS.sha256", date_time=(2026, 1, 1, 0, 0, 0))
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            zinfo.external_attr = 0o100644 << 16
            zf.writestr(zinfo, checksum_text.encode("utf-8"))

        os.replace(temp_path, abs_out)
    except Exception:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        raise

    return {
        "archive_path": abs_out,
        "archive_size": os.path.getsize(abs_out),
        "manifest": manifest,
        "checksums": checksums,
        "file_count": len(checksums) + 1,
    }


def _check_compression_ratio(
    member_name: str,
    uncompressed_bytes: int,
    compressed_bytes: int,
    max_ratio: float,
) -> Optional[str]:
    """Returns an error message if a member exceeds the allowed compression ratio."""
    if uncompressed_bytes <= _RATIO_CHECK_MIN_BYTES:
        return None
    if compressed_bytes <= 0:
        return (
            f"Decompression bomb rejected in '{member_name}': "
            f"uncompressed size ({uncompressed_bytes} bytes) with zero compressed size"
        )
    ratio = uncompressed_bytes / float(compressed_bytes)
    if ratio > max_ratio:
        return (
            f"Decompression bomb rejected in '{member_name}': "
            f"compression ratio {ratio:.1f}x exceeds limit {max_ratio:.1f}x"
        )
    return None


def read_oap_member_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    max_bytes: int = MAX_OAP_METADATA_BYTES,
    *,
    chunk_size: int = 65536,
) -> bytes:
    """Reads a ZIP member into memory while strictly bounding actual decompressed bytes."""
    chunks: List[bytes] = []
    total = 0
    with zf.open(info, mode="r") as src:
        while True:
            chunk = src.read(chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise OapValidationError(
                    f"Archive member '{info.filename}' exceeds maximum allowed size "
                    f"({max_bytes} bytes)"
                )
            chunks.append(chunk)
    return b"".join(chunks)


def _stream_zip_member_sha256(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    chunk_size: int = 65536,
    *,
    max_member_bytes: int = MAX_OAP_MEMBER_BYTES,
    remaining_total_bytes: Optional[int] = None,
    max_ratio: float = MAX_OAP_COMPRESSION_RATIO,
) -> Tuple[str, int]:
    """Streams a ZIP member to compute SHA-256 and validate CRC under strict byte limits."""
    hasher = hashlib.sha256()
    actual_bytes = 0
    with zf.open(info, mode="r") as src:
        while True:
            chunk = src.read(chunk_size)
            if not chunk:
                break
            actual_bytes += len(chunk)
            if actual_bytes > max_member_bytes:
                raise OapValidationError(
                    f"Archive member '{info.filename}' decompressed size exceeds "
                    f"per-member limit ({max_member_bytes} bytes)"
                )
            if remaining_total_bytes is not None and actual_bytes > remaining_total_bytes:
                raise OapValidationError(
                    f"Archive cumulative decompressed size exceeds maximum allowed limit"
                )
            hasher.update(chunk)
    ratio_err = _check_compression_ratio(
        info.filename, actual_bytes, info.compress_size, max_ratio
    )
    if ratio_err:
        raise OapValidationError(ratio_err)
    return hasher.hexdigest(), actual_bytes


def verify_oap_archive(
    archive_path: str,
    *,
    require_rationale: bool = False,
    check_core_version: bool = True,
    current_core_version: Optional[str] = None,
    max_archive_bytes: int = MAX_OAP_ARCHIVE_BYTES,
    max_entries: int = MAX_OAP_ENTRIES,
    max_metadata_bytes: int = MAX_OAP_METADATA_BYTES,
    max_member_bytes: int = MAX_OAP_MEMBER_BYTES,
    max_total_bytes: int = MAX_OAP_TOTAL_UNCOMPRESSED_BYTES,
    max_ratio: float = MAX_OAP_COMPRESSION_RATIO,
) -> OapVerifyResult:
    """Verifies an .oap archive without extracting any files to disk.

    Enforces:
      - Bounded compressed archive size, entry count, member size, total decompressed size, and ratio
      - Header inspection BEFORE any decompression (protects against ZIP bombs)
      - Bounded streaming CRC & SHA-256 verification (protects against spoofed ZIP headers)
      - Zip-Slip / absolute / backslash / traversal path rejection
      - Symlink member rejection
      - Duplicate member rejection
      - Native binary (.so/.pyd/.dll/.dylib) rejection
      - Valid manifest.json v1 schema (and optional min_core_version check)
      - Exact inventory & SHA-256 verification against CHECKSUMS.sha256
    """
    if not archive_path or not os.path.isfile(archive_path):
        return OapVerifyResult(
            valid=False,
            error=f"Archive does not exist: {archive_path}",
            errors=(f"Archive does not exist: {archive_path}",),
        )

    archive_size = os.path.getsize(archive_path)
    if archive_size > max_archive_bytes:
        err = (
            f"Archive compressed size ({archive_size} bytes) exceeds maximum allowed "
            f"limit ({max_archive_bytes} bytes)"
        )
        return OapVerifyResult(valid=False, archive_size=archive_size, error=err, errors=(err,))

    if not zipfile.is_zipfile(archive_path):
        err = "File is not a valid ZIP/.oap archive"
        return OapVerifyResult(valid=False, archive_size=archive_size, error=err, errors=(err,))

    try:
        with zipfile.ZipFile(archive_path, mode="r") as zf:
            infolist = zf.infolist()
            if len(infolist) > max_entries:
                err = (
                    f"Archive entry count ({len(infolist)}) exceeds maximum allowed "
                    f"limit ({max_entries})"
                )
                return OapVerifyResult(
                    valid=False, archive_size=archive_size, error=err, errors=(err,)
                )

            seen_entries = set()
            file_infos: Dict[str, zipfile.ZipInfo] = {}
            declared_total_bytes = 0

            # Pre-decompression header & resource inspection (BEFORE reading any member)
            for info in infolist:
                raw_name = info.filename
                ok_path, path_err = is_safe_archive_relpath(raw_name)
                if not ok_path:
                    return OapVerifyResult(
                        valid=False, archive_size=archive_size, error=path_err, errors=(path_err,)
                    )

                mode = (info.external_attr >> 16) & 0xFFFF
                if stat.S_ISLNK(mode):
                    err = f"Symlink archive member forbidden: {raw_name}"
                    return OapVerifyResult(
                        valid=False, archive_size=archive_size, error=err, errors=(err,)
                    )

                norm_key = raw_name.rstrip("/")
                if info.is_dir():
                    continue

                if norm_key in seen_entries:
                    err = f"Duplicate archive member detected: {norm_key}"
                    return OapVerifyResult(
                        valid=False, archive_size=archive_size, error=err, errors=(err,)
                    )
                seen_entries.add(norm_key)

                if _is_native_binary_path(norm_key):
                    err = f"Native binary extension forbidden in .oap archive: {norm_key}"
                    return OapVerifyResult(
                        valid=False, archive_size=archive_size, error=err, errors=(err,)
                    )

                if info.file_size > max_member_bytes:
                    err = (
                        f"Archive member '{norm_key}' declared size ({info.file_size} bytes) "
                        f"exceeds per-member limit ({max_member_bytes} bytes)"
                    )
                    return OapVerifyResult(
                        valid=False, archive_size=archive_size, error=err, errors=(err,)
                    )

                ratio_err = _check_compression_ratio(
                    norm_key, info.file_size, info.compress_size, max_ratio
                )
                if ratio_err:
                    return OapVerifyResult(
                        valid=False, archive_size=archive_size, error=ratio_err, errors=(ratio_err,)
                    )

                declared_total_bytes += info.file_size
                if declared_total_bytes > max_total_bytes:
                    err = (
                        f"Archive declared uncompressed size ({declared_total_bytes} bytes) "
                        f"exceeds total limit ({max_total_bytes} bytes)"
                    )
                    return OapVerifyResult(
                        valid=False, archive_size=archive_size, error=err, errors=(err,)
                    )

                file_infos[norm_key] = info

            if not file_infos:
                err = "Archive is empty"
                return OapVerifyResult(valid=False, archive_size=archive_size, error=err, errors=(err,))

            if "manifest.json" not in file_infos:
                err = "Archive is missing required manifest.json"
                return OapVerifyResult(valid=False, archive_size=archive_size, error=err, errors=(err,))

            if "CHECKSUMS.sha256" not in file_infos:
                err = "Archive is missing required CHECKSUMS.sha256"
                return OapVerifyResult(valid=False, archive_size=archive_size, error=err, errors=(err,))

            # Parse & validate manifest.json with bounded read (protects against spoofed headers)
            try:
                manifest_bytes = read_oap_member_bounded(
                    zf, file_infos["manifest.json"], max_bytes=max_metadata_bytes
                )
                manifest = json.loads(manifest_bytes.decode("utf-8"))
            except zipfile.BadZipFile as exc:
                err = f"Corrupt ZIP CRC in member: manifest.json ({exc})"
                return OapVerifyResult(valid=False, archive_size=archive_size, error=err, errors=(err,))
            except Exception as exc:
                err = f"Invalid manifest.json: {exc}"
                return OapVerifyResult(valid=False, archive_size=archive_size, error=err, errors=(err,))

            ok_manifest, manifest_errors = validate_manifest_dict(manifest)
            if not ok_manifest:
                err = "; ".join(manifest_errors)
                return OapVerifyResult(
                    valid=False,
                    manifest=manifest if isinstance(manifest, dict) else None,
                    archive_size=archive_size,
                    error=err,
                    errors=tuple(manifest_errors),
                )

            if _is_declarative_preset_manifest(manifest):
                missing_json = [ep for ep in manifest["pillars"]["agents"] if ep not in file_infos]
                if missing_json:
                    err = f"Declarative preset archive missing JSON entrypoint(s): {', '.join(missing_json)}"
                    return OapVerifyResult(
                        valid=False,
                        manifest=manifest,
                        archive_size=archive_size,
                        error=err,
                        errors=(err,),
                    )
            elif not any(name.startswith("engram/") for name in file_infos):
                err = "Archive is missing required 'engram/' module contents"
                return OapVerifyResult(valid=False, manifest=manifest, archive_size=archive_size, error=err, errors=(err,))

            if check_core_version and not is_core_version_compatible(
                manifest["min_core_version"], current_core_version
            ):
                cur_v = current_core_version or CORE_VERSION
                err = (
                    f"Engram requires core version >= {manifest['min_core_version']}, "
                    f"but current core is {cur_v}"
                )
                return OapVerifyResult(
                    valid=False,
                    manifest=manifest,
                    archive_size=archive_size,
                    error=err,
                    errors=(err,),
                )

            # Parse & verify CHECKSUMS.sha256 with bounded read (validates CRC as well)
            try:
                checksums_bytes = read_oap_member_bounded(
                    zf, file_infos["CHECKSUMS.sha256"], max_bytes=max_metadata_bytes
                )
                expected_checksums = parse_checksums(checksums_bytes.decode("utf-8"))
            except zipfile.BadZipFile as exc:
                err = f"Corrupt ZIP CRC in member: CHECKSUMS.sha256 ({exc})"
                return OapVerifyResult(
                    valid=False,
                    manifest=manifest,
                    archive_size=archive_size,
                    error=err,
                    errors=(err,),
                )
            except Exception as exc:
                err = f"Invalid CHECKSUMS.sha256: {exc}"
                return OapVerifyResult(
                    valid=False,
                    manifest=manifest,
                    archive_size=archive_size,
                    error=err,
                    errors=(err,),
                )

            actual_members = set(file_infos.keys()) - {"CHECKSUMS.sha256"}
            expected_members = set(expected_checksums.keys())
            if actual_members != expected_members:
                missing = sorted(expected_members - actual_members)
                extra = sorted(actual_members - expected_members)
                parts = []
                if missing:
                    parts.append(f"missing files: {', '.join(missing)}")
                if extra:
                    parts.append(f"unlisted files: {', '.join(extra)}")
                err = f"CHECKSUMS.sha256 inventory mismatch ({'; '.join(parts)})"
                return OapVerifyResult(
                    valid=False,
                    manifest=manifest,
                    archive_size=archive_size,
                    error=err,
                    errors=(err,),
                )

            # Stream-verify every member's CRC-32 and SHA-256 under strict actual-byte budget
            actual_total_bytes = len(checksums_bytes)
            rationale_actual_size = 0
            for relpath in sorted(actual_members):
                remaining = max_total_bytes - actual_total_bytes
                if remaining < 0:
                    err = (
                        f"Archive cumulative decompressed size exceeds maximum allowed "
                        f"limit ({max_total_bytes} bytes)"
                    )
                    return OapVerifyResult(
                        valid=False,
                        manifest=manifest,
                        archive_size=archive_size,
                        error=err,
                        errors=(err,),
                    )
                try:
                    actual_sha, bytes_read = _stream_zip_member_sha256(
                        zf,
                        file_infos[relpath],
                        max_member_bytes=max_member_bytes,
                        remaining_total_bytes=remaining,
                        max_ratio=max_ratio,
                    )
                except zipfile.BadZipFile as crc_exc:
                    err = f"Corrupt ZIP CRC in member '{relpath}': {crc_exc}"
                    return OapVerifyResult(
                        valid=False,
                        manifest=manifest,
                        archive_size=archive_size,
                        error=err,
                        errors=(err,),
                    )
                except OapValidationError as lim_exc:
                    err = str(lim_exc)
                    return OapVerifyResult(
                        valid=False,
                        manifest=manifest,
                        archive_size=archive_size,
                        error=err,
                        errors=(err,),
                    )

                actual_total_bytes += bytes_read
                if relpath == "RATIONALE.md":
                    rationale_actual_size = bytes_read
                expected_sha = expected_checksums[relpath]
                if not hmac.compare_digest(actual_sha, expected_sha):
                    err = f"SHA-256 checksum mismatch for '{relpath}'"
                    return OapVerifyResult(
                        valid=False,
                        manifest=manifest,
                        archive_size=archive_size,
                        error=err,
                        errors=(err,),
                    )

            has_tests = any(name.startswith("tests/") for name in actual_members)
            has_rationale = "RATIONALE.md" in actual_members
            if require_rationale:
                if not has_rationale or rationale_actual_size == 0:
                    err = "RATIONALE.md is required and must be non-empty"
                    return OapVerifyResult(
                        valid=False,
                        manifest=manifest,
                        checksums=expected_checksums,
                        file_count=len(file_infos),
                        archive_size=archive_size,
                        has_tests=has_tests,
                        has_rationale=has_rationale,
                        error=err,
                        errors=(err,),
                    )

            return OapVerifyResult(
                valid=True,
                manifest=manifest,
                checksums=expected_checksums,
                file_count=len(file_infos),
                archive_size=archive_size,
                has_tests=has_tests,
                has_rationale=has_rationale,
            )
    except zipfile.BadZipFile as exc:
        err = f"Bad ZIP archive: {exc}"
        return OapVerifyResult(valid=False, archive_size=archive_size, error=err, errors=(err,))
    except Exception as exc:
        err = f"Failed to verify .oap archive: {exc}"
        return OapVerifyResult(valid=False, archive_size=archive_size, error=err, errors=(err,))


def inspect_oap_archive(archive_path: str) -> Dict[str, Any]:
    """Returns structured inspection metadata for an .oap archive without unpacking."""
    res = verify_oap_archive(archive_path, check_core_version=False)
    manifest = res.manifest or {}
    return {
        "valid": res.valid,
        "error": res.error,
        "errors": list(res.errors),
        "engram_id": manifest.get("engram_id", ""),
        "version": manifest.get("version", ""),
        "min_core_version": manifest.get("min_core_version", ""),
        "core_compatible": (
            is_core_version_compatible(manifest["min_core_version"])
            if "min_core_version" in manifest and parse_semver(manifest["min_core_version"])
            else False
        ),
        "trust_tier": manifest.get("trust_tier", ""),
        "system_protected": bool(manifest.get("system_protected", False)),
        "author_uid": manifest.get("author_uid", ""),
        "required_capabilities": list(manifest.get("required_capabilities", [])),
        "vendored_wheels": list(manifest.get("vendored_wheels", [])),
        "pillars": dict(manifest.get("pillars", {})),
        "file_count": res.file_count,
        "archive_size": res.archive_size,
        "has_tests": res.has_tests,
        "has_rationale": res.has_rationale,
        "manifest": manifest,
    }


def unpack_oap_archive(
    archive_path: str,
    dest_dir: str,
    *,
    require_rationale: bool = False,
    check_core_version: bool = True,
    current_core_version: Optional[str] = None,
    max_archive_bytes: int = MAX_OAP_ARCHIVE_BYTES,
    max_entries: int = MAX_OAP_ENTRIES,
    max_metadata_bytes: int = MAX_OAP_METADATA_BYTES,
    max_member_bytes: int = MAX_OAP_MEMBER_BYTES,
    max_total_bytes: int = MAX_OAP_TOTAL_UNCOMPRESSED_BYTES,
    max_ratio: float = MAX_OAP_COMPRESSION_RATIO,
) -> OapVerifyResult:
    """Verifies an .oap archive first and safely stream-extracts it into dest_dir.

    Raises OapValidationError if verification fails or actual extracted bytes exceed limits;
    never extracts partial unsafe files.
    """
    res = verify_oap_archive(
        archive_path,
        require_rationale=require_rationale,
        check_core_version=check_core_version,
        current_core_version=current_core_version,
        max_archive_bytes=max_archive_bytes,
        max_entries=max_entries,
        max_metadata_bytes=max_metadata_bytes,
        max_member_bytes=max_member_bytes,
        max_total_bytes=max_total_bytes,
        max_ratio=max_ratio,
    )
    if not res.valid:
        raise OapValidationError(res.error or "Invalid .oap archive")

    os.makedirs(dest_dir, exist_ok=True)
    real_dest = os.path.realpath(dest_dir)
    total_extracted_bytes = 0

    with zipfile.ZipFile(archive_path, mode="r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename.rstrip("/")
            target_path = os.path.realpath(os.path.join(real_dest, *rel.split("/")))
            if not target_path.startswith(real_dest + os.sep):
                raise OapValidationError(f"Archive path escapes destination directory: {rel}")

            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            member_written = 0
            try:
                with zf.open(info, mode="r") as src, open(target_path, "wb") as dst:
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        member_written += len(chunk)
                        total_extracted_bytes += len(chunk)
                        if member_written > max_member_bytes:
                            raise OapValidationError(
                                f"Extracted member '{rel}' exceeds per-member limit ({max_member_bytes} bytes)"
                            )
                        if total_extracted_bytes > max_total_bytes:
                            raise OapValidationError(
                                f"Cumulative extracted size exceeds maximum limit ({max_total_bytes} bytes)"
                            )
                        dst.write(chunk)
            except Exception:
                if os.path.exists(target_path):
                    try:
                        os.remove(target_path)
                    except OSError:
                        pass
                raise

            # Restore regular POSIX permissions without setuid/setgid/sticky or world-write bits,
            # guaranteeing owner read/write bits even if packed from read-only /app files.
            perm = (info.external_attr >> 16) & 0o775
            try:
                os.chmod(target_path, perm | 0o600)
            except OSError:
                pass

    return res
