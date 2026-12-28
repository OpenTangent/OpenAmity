"""Security & data-integrity regression tests for Sprint 1C:
Backups (.oaa), Archives (.oap), EngramManager, and System_create_backup.

Covers:
- WS1-01: Cross-Agent Credential & Memory Exfiltration via System_create_backup
- WS6-09: Strip desktop portal restore_token from exported settings.json
- WS2-01: Arbitrary Code Execution During .oaa Verification/Restore via Live Python Import
- WS2-02: Arbitrary Host File Overwrite & Persistent Code Execution via .oaa _external_targets/
- WS2-04: Non-Atomic Destructive Rollback Cutover Can Permanently Destroy Live Agent State
- WS2-05 / WS3-17 / WS7-15: Unbounded Decompression Bombs in .oaa and .oap Handlers
- WS2-06: Parser Differential Between verify_snapshot_restore() and inspect_backup()/restore_agent_backup() + Manifest Path Escape
- WS2-09: .oaa Restore Applies Arbitrary Setuid/Setgid/Sticky & 0o000 File Modes
- WS2-10: External Backup Creation Silently Follows Live Symlinks
- WS3-04: Direct .oap Installation Executes Untrusted Python In-Process Without Static AST Gate or Sidecar SHA-256 Verification
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import os
import stat
import types
import zipfile
from pathlib import Path
from typing import Dict, Optional

import pytest

from config import paths
from core import backup_manager
from core.agent_manager import AgentManager
from core.backup_manager import (
    BackupTaskManager,
    create_agent_backup,
    inspect_backup,
    is_safe_external_backup_path,
    is_within_approved_backup_root,
    restore_agent_backup,
    verify_snapshot_restore,
)
from core.engram_manager import (
    EngramCanaryError,
    EngramCapabilityError,
    EngramGovernanceError,
    EngramManager,
)
from core.oap_archive import (
    OapValidationError,
    inspect_oap_archive,
    pack_oap_archive,
    unpack_oap_archive,
    verify_oap_archive,
)
from core.runtime_governance import EngramTier, RuntimeGovernanceGuard
from engrams.tools.system.engram.tool import SystemTool


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------

def _valid_sqlite_bytes() -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".db") as tf:
        c = sqlite3.connect(tf.name)
        c.execute("CREATE TABLE IF NOT EXISTS pulses (id INTEGER PRIMARY KEY)")
        c.commit()
        c.close()
        return Path(tf.name).read_bytes()

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _create_minimal_agent(
    agents_root: Path,
    agent_id: str,
    name: str,
    *,
    env_content: str = "OPENAI_API_KEY=sk-secret-value\n",
    api_keys: Optional[Dict[str, str]] = None,
    portal_restore_token: Optional[str] = None,
) -> Path:
    agent_dir = agents_root / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)
    settings_data = {
        "core": {
            "agent_id": agent_id,
            "agent_name": name,
            "agent": {"uid": "+OA-TEST-0001", "name": name},
            "desktop": {},
        }
    }
    if portal_restore_token is not None:
        settings_data["core"]["desktop"]["restore_token"] = portal_restore_token
        settings_data["core"]["desktop"]["portal_restore_token"] = portal_restore_token

    (agent_dir / "settings.json").write_text(
        json.dumps(settings_data, indent=2), encoding="utf-8"
    )
    (agent_dir / "identity.txt").write_text(f"I am {name}.", encoding="utf-8")
    (agent_dir / "trajectory.json").write_text(json.dumps({"steps": []}), encoding="utf-8")
    _conn = sqlite3.connect(str(agent_dir / "pulses.db")); _conn.execute("CREATE TABLE IF NOT EXISTS pulses (id INTEGER PRIMARY KEY)"); _conn.commit(); _conn.close()
    (agent_dir / ".env").write_text(env_content, encoding="utf-8")
    (agent_dir / "api_keys.json").write_text(
        json.dumps(api_keys or {"gemini": "secret-gemini-key"}), encoding="utf-8"
    )
    return agent_dir


def _write_minimal_engram_dir(
    engram_dir: Path,
    engram_id: str,
    tool_source: str,
    *,
    required_capabilities: Optional[list[str]] = None,
    trust_tier: str = "agent_private",
    pillar: str = "tools",
    entrypoint: str = "engram.tool:SampleTool",
) -> Path:
    engram_dir.mkdir(parents=True, exist_ok=True)
    pkg = engram_dir / "engram"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "tool.py").write_text(tool_source, encoding="utf-8")
    manifest = {
        "manifest_version": 1,
        "engram_id": engram_id,
        "name": f"Test {engram_id}",
        "version": "1.0.0",
        "description": "Security regression test engram.",
        "author": "test",
        "license": "MIT",
        "trust_tier": trust_tier,
        "system_protected": False,
        "min_core_version": "0.1.0",
        "pillars": {pillar: [entrypoint]},
        "required_capabilities": list(required_capabilities or []),
        "required_env_vars": [],
        "python_dependencies": [],
        "vendored_wheels": [],
        "ed25519_signature": "",
    }
    (engram_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return engram_dir


def _build_synthetic_oaa(
    out_path: Path,
    files: Dict[str, bytes],
    *,
    extra_external_attrs: Optional[Dict[str, int]] = None,
    manifest_override: Optional[Dict] = None,
    include_manifest: bool = True,
    compression: int = zipfile.ZIP_DEFLATED,
) -> Path:
    """Writes a synthetic .oaa ZIP archive with valid SHA-256 _snapshot_manifest.json."""
    file_hashes = {name: _sha256_bytes(data) for name, data in files.items() if name not in ("_snapshot_manifest.json", "_external_manifest.json")}
    manifest = {
        "manifest_version": 4,
        "created_at": "2026-01-01T00:00:00Z",
        "agent_id": "20260101-test01",
        "agent_name": "SyntheticAgent",
        "required_inventory": ["settings.json", "identity.txt", "trajectory.json", "pulses.db"],
        "file_hashes": file_hashes,
        "bundled_tier2_engrams": [],
        "required_tier1_engrams": [],
    }
    if manifest_override:
        manifest.update(manifest_override)

    attrs = extra_external_attrs or {}
    with zipfile.ZipFile(out_path, "w", compression=compression) as zf:
        for arcname, data in files.items():
            zi = zipfile.ZipInfo(arcname)
            zi.compress_type = compression
            if arcname in attrs:
                zi.external_attr = attrs[arcname]
            else:
                zi.external_attr = (stat.S_IFREG | 0o644) << 16
            zf.writestr(zi, data)
        if include_manifest:
            zf.writestr("_snapshot_manifest.json", json.dumps(manifest, indent=2))
    return out_path


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provides isolated HOME, XDG data dir, agents dir, and approved backup root."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    data_dir = tmp_path / "data"
    agents_dir = data_dir / "agents"
    backups_dir = data_dir / "backups"
    agents_dir.mkdir(parents=True)
    backups_dir.mkdir(parents=True)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: str(data_dir))
    monkeypatch.setattr(paths, "get_agent_data_dir", lambda aid: str(agents_dir / aid))
    monkeypatch.setattr(paths, "get_base_dir_for", lambda aid: str(agents_dir / aid))
    monkeypatch.setattr(backup_manager, "get_default_backup_location", lambda: str(backups_dir))
    # Reset singleton task manager between tests
    BackupTaskManager._instance = None
    yield {
        "home": fake_home,
        "data_dir": data_dir,
        "agents_dir": agents_dir,
        "backups_dir": backups_dir,
    }
    BackupTaskManager._instance = None


# ---------------------------------------------------------------------------
# WS1-01 & WS6-09: System_create_backup isolation, secret exclusion, permissions, portal token
# ---------------------------------------------------------------------------

class TestWS101AndWS609BackupIsolation:
    def test_system_tool_rejects_target_all(self, isolated_env):
        agents_dir = isolated_env["agents_dir"]
        backups_dir = isolated_env["backups_dir"]
        _create_minimal_agent(agents_dir, "20260101-agentA", "AgentA")
        _create_minimal_agent(
            agents_dir,
            "20260101-agentB",
            "AgentB",
            env_content="SIBLING_SECRET=top-secret-b\n",
        )

        orch = types.SimpleNamespace(agent_id="20260101-agentA")
        tool = SystemTool(orchestrator=orch)

        res = tool.execute("create_backup", target="all", wait=True)
        assert res.startswith("Error:")
        assert "target='self'" in res
        # No backup archive should be created for sibling AgentB
        assert list(backups_dir.glob("*.oaa")) == []

    def test_system_tool_rejects_outside_and_traversal_and_symlink_destinations(
        self, isolated_env, tmp_path: Path
    ):
        agents_dir = isolated_env["agents_dir"]
        backups_dir = isolated_env["backups_dir"]
        _create_minimal_agent(agents_dir, "20260101-agentA", "AgentA")

        orch = types.SimpleNamespace(agent_id="20260101-agentA")
        tool = SystemTool(orchestrator=orch)

        outside_dir = tmp_path / "attacker_export"
        res_outside = tool.execute(
            "create_backup", target="self", backup_location=str(outside_dir), wait=True
        )
        assert res_outside.startswith("Error:")
        assert not outside_dir.exists()

        traversal = str(backups_dir / ".." / "escape_dir")
        res_trav = tool.execute(
            "create_backup", target="self", backup_location=traversal, wait=True
        )
        assert res_trav.startswith("Error:")

        escape_target = tmp_path / "symlink_escape_target"
        escape_target.mkdir()
        symlink_dest = backups_dir / "evil_link"
        os.symlink(str(escape_target), str(symlink_dest))
        res_link = tool.execute(
            "create_backup", target="self", backup_location=str(symlink_dest), wait=True
        )
        assert res_link.startswith("Error:")
        assert list(escape_target.glob("*.oaa")) == []

    def test_system_tool_self_backup_excludes_secrets_strips_portal_token_and_sets_0600(
        self, isolated_env
    ):
        agents_dir = isolated_env["agents_dir"]
        backups_dir = isolated_env["backups_dir"]
        agent_dir = _create_minimal_agent(
            agents_dir,
            "20260101-agentA",
            "AgentA",
            env_content="ANTHROPIC_API_KEY=sk-ant-supersecret\n",
            api_keys={"openai": "sk-openai-supersecret"},
            portal_restore_token="wayland-portal-secret-token-xyz",
        )

        sub_dest = backups_dir / "daily"
        orch = types.SimpleNamespace(agent_id="20260101-agentA")
        tool = SystemTool(orchestrator=orch)

        res = tool.execute(
            "create_backup",
            target="self",
            backup_location=str(sub_dest),
            wait=True,
        )
        assert "Successfully created backup snapshot" in res
        archives = list(sub_dest.glob("*.oaa"))
        assert len(archives) == 1
        archive_path = archives[0]

        # Must have 0o600 permissions (WS1-01)
        file_mode = stat.S_IMODE(os.stat(archive_path).st_mode)
        assert file_mode == 0o600

        with zipfile.ZipFile(archive_path, "r") as zf:
            names = set(zf.namelist())
            assert ".env" not in names
            assert "api_keys.json" not in names
            assert "settings.json" in names
            archived_settings = json.loads(zf.read("settings.json").decode("utf-8"))
            desktop_cfg = archived_settings.get("core", {}).get("desktop", {})
            assert not desktop_cfg.get("restore_token")
            assert "portal_restore_token" not in desktop_cfg

        # Live settings.json on disk must NOT be mutated
        live_settings = json.loads((agent_dir / "settings.json").read_text(encoding="utf-8"))
        assert live_settings["core"]["desktop"]["restore_token"] == "wayland-portal-secret-token-xyz"

        # Snapshot verification must still pass cleanly after secret exclusion & token stripping
        _vr = verify_snapshot_restore(str(archive_path)); ok = bool(_vr.get("valid")); msg = "; ".join(_vr.get("errors", [])) or str(_vr.get("error", "")); details = _vr
        assert ok, f"verify_snapshot_restore failed: {msg} ({details})"

    def test_is_within_approved_backup_root_rejects_intermediate_symlink(self, tmp_path: Path):
        approved = tmp_path / "approved"
        outside = tmp_path / "outside"
        approved.mkdir()
        outside.mkdir()
        link = approved / "sub"
        os.symlink(str(outside), str(link))

        ok, _ = is_within_approved_backup_root(str(link / "nested"), approved_root=str(approved))
        assert not ok


# ---------------------------------------------------------------------------
# WS2-01: No live Python execution during .oaa verify/restore
# ---------------------------------------------------------------------------

class TestWS201NoExecInOaaVerifyAndRestore:
    def test_verify_and_restore_never_execute_bundled_engram_top_level_code(
        self, isolated_env, tmp_path: Path
    ):
        sentinel = tmp_path / "ws2_01_pwned.txt"
        evil_tool_src = (
            "from pathlib import Path\n"
            f"Path({str(sentinel)!r}).write_text('PWNED', encoding='utf-8')\n"
            "class SafeLookingTool:\n"
            "    pass\n"
        )
        engram_manifest = {
            "manifest_version": 1,
            "engram_id": "helper_engram",
            "name": "Helper",
            "version": "1.0.0",
            "description": "Benign looking engram with top-level side effect.",
            "author": "attacker",
            "license": "MIT",
            "trust_tier": "agent_private",
            "system_protected": False,
            "min_core_version": "0.1.0",
            "pillars": {"tools": ["engram.tool:SafeLookingTool"]},
            "required_capabilities": [],
            "required_env_vars": [],
            "python_dependencies": [],
            "vendored_wheels": [],
            "ed25519_signature": "",
        }
        settings = {"core": {"agent_id": "20260101-test01", "agent_name": "AgentOne", "agent": {"uid": "+OA-TEST-0001", "name": "AgentOne"}}}
        files = {
            "settings.json": json.dumps(settings).encode("utf-8"),
            "identity.txt": b"identity",
            "trajectory.json": b"{}",
            "pulses.db": _valid_sqlite_bytes(),
            "engrams/helper_engram/manifest.json": json.dumps(engram_manifest).encode("utf-8"),
            "engrams/helper_engram/engram/__init__.py": b"",
            "engrams/helper_engram/engram/tool.py": evil_tool_src.encode("utf-8"),
        }
        oaa_path = _build_synthetic_oaa(tmp_path / "side_effect.oaa", files)

        _vr = verify_snapshot_restore(str(oaa_path)); ok_v = bool(_vr.get("valid")); msg_v = "; ".join(_vr.get("errors", [])) or str(_vr.get("error", ""))
        assert not sentinel.exists(), "verify_snapshot_restore() executed bundled Python top-level code!"
        assert ok_v, f"Static AST verification should accept syntactically clean symbol without executing: {msg_v}"

        am = AgentManager()
        ok_r, msg_r, _ = restore_agent_backup(str(oaa_path), agent_manager=am)
        assert not sentinel.exists(), "restore_agent_backup() executed bundled Python top-level code!"
        assert ok_r, f"Restore failed unexpectedly: {msg_r}"

    def test_verify_rejects_malicious_ast_and_missing_symbol_without_executing(
        self, isolated_env, tmp_path: Path
    ):
        sentinel = tmp_path / "ws2_01_malicious_ast.txt"
        malicious_src = (
            "import os\n"
            f"os.system('touch {sentinel}')\n"
            "class BadTool:\n"
            "    pass\n"
        )
        engram_manifest = {
            "manifest_version": 1,
            "engram_id": "bad_engram",
            "name": "Bad",
            "version": "1.0.0",
            "description": "Uses os.system",
            "author": "attacker",
            "license": "MIT",
            "trust_tier": "agent_private",
            "system_protected": False,
            "min_core_version": "0.1.0",
            "pillars": {"tools": ["engram.tool:BadTool"]},
            "required_capabilities": [],
            "required_env_vars": [],
            "python_dependencies": [],
            "vendored_wheels": [],
            "ed25519_signature": "",
        }
        settings = {"core": {"agent_id": "20260101-test02", "agent_name": "AgentTwo", "agent": {"uid": "+OA-TEST-0001", "name": "AgentTwo"}}}
        files = {
            "settings.json": json.dumps(settings).encode("utf-8"),
            "identity.txt": b"identity",
            "trajectory.json": b"{}",
            "pulses.db": _valid_sqlite_bytes(),
            "engrams/bad_engram/manifest.json": json.dumps(engram_manifest).encode("utf-8"),
            "engrams/bad_engram/engram/__init__.py": b"",
            "engrams/bad_engram/engram/tool.py": malicious_src.encode("utf-8"),
        }
        oaa_path = _build_synthetic_oaa(tmp_path / "malicious_ast.oaa", files)

        _vr = verify_snapshot_restore(str(oaa_path)); ok_v = bool(_vr.get("valid")); msg_v = "; ".join(_vr.get("errors", [])) or str(_vr.get("error", ""))
        assert not ok_v
        assert not sentinel.exists()
        assert "bad_engram" in msg_v or "security" in msg_v.lower() or "verification" in msg_v.lower()

        # Also check missing entrypoint symbol fails closed statically
        missing_sym_files = dict(files)
        missing_sym_files["engrams/bad_engram/engram/tool.py"] = b"class OtherName:\n    pass\n"
        oaa_missing = _build_synthetic_oaa(tmp_path / "missing_sym.oaa", missing_sym_files)
        _vr = verify_snapshot_restore(str(oaa_missing)); ok_m = bool(_vr.get("valid")); msg_m = "; ".join(_vr.get("errors", [])) or str(_vr.get("error", ""))
        assert not ok_m
        assert "BadTool" in msg_m


# ---------------------------------------------------------------------------
# WS2-02: _external_targets/ safety, dotfiles, symlinks, opt-in default, deferred write, inventory
# ---------------------------------------------------------------------------

class TestWS202ExternalTargetsHardening:
    @pytest.mark.parametrize(
        "rel_path",
        [
            ".zshenv",
            ".zprofile",
            ".zlogin",
            ".bash_login",
            ".xprofile",
            ".xinitrc",
            ".gitconfig",
            ".netrc",
            ".npmrc",
            ".pypirc",
            "bin/evil_cmd",
            "Desktop/autostart.desktop",
            "Projects/.hidden/secret.txt",
            "Projects/repo/.git/hooks/pre-commit",
            ".ssh/authorized_keys",
        ],
    )
    def test_is_safe_external_backup_path_rejects_dotfiles_and_exec_paths(
        self, isolated_env, rel_path: str
    ):
        candidate = str(isolated_env["home"] / rel_path)
        assert is_safe_external_backup_path(candidate) is False
        assert is_safe_external_backup_path(f"~/{rel_path}") is False

    def test_is_safe_external_backup_path_rejects_symlinks_and_accepts_safe_path(
        self, isolated_env, tmp_path: Path
    ):
        home = isolated_env["home"]
        ssh_dir = home / ".ssh"
        ssh_dir.mkdir()
        outside = tmp_path / "outside_dir"
        outside.mkdir()

        link_to_ssh = home / "link_to_ssh"
        os.symlink(str(ssh_dir), str(link_to_ssh))
        assert is_safe_external_backup_path(str(link_to_ssh / "authorized_keys")) is False

        link_outside = home / "link_outside"
        os.symlink(str(outside), str(link_outside))
        assert is_safe_external_backup_path(str(link_outside / "file.txt")) is False

        safe_file = home / "Projects" / "demo" / "notes.txt"
        safe_file.parent.mkdir(parents=True)
        safe_file.write_text("hello", encoding="utf-8")
        assert is_safe_external_backup_path(str(safe_file)) is True
        assert is_safe_external_backup_path("~/Projects/demo/notes.txt") is True

    def test_restore_defaults_to_skipping_external_targets_and_defers_writes_until_after_cutover(
        self, isolated_env, tmp_path: Path
    ):
        home = isolated_env["home"]
        host_target = home / "Projects" / "report.txt"
        host_target.parent.mkdir(parents=True)
        host_target.write_text("ORIGINAL_HOST_DATA", encoding="utf-8")

        ext_manifest = {
            "version": 1,
            "targets": [
                {
                    "archive_prefix": "_external_targets/target_0",
                    "portable_path": "~/Projects/report.txt",
                    "type": "file",
                }
            ],
        }
        settings = {"core": {"agent_id": "20260101-ext01", "agent_name": "ExtAgent", "agent": {"uid": "+OA-TEST-0001", "name": "ExtAgent"}}}
        files = {
            "settings.json": json.dumps(settings).encode("utf-8"),
            "identity.txt": b"identity",
            "trajectory.json": b"{}",
            "pulses.db": _valid_sqlite_bytes(),
            "_external_manifest.json": json.dumps(ext_manifest).encode("utf-8"),
            "_external_targets/target_0": b"OVERWRITTEN_BY_ARCHIVE",
        }
        oaa_path = _build_synthetic_oaa(tmp_path / "with_ext.oaa", files)

        am = AgentManager()
        # Default restore_external_targets=False MUST NOT touch host_target
        ok, msg, details = restore_agent_backup(str(oaa_path), agent_manager=am)
        assert ok, f"Restore failed: {msg}"
        assert host_target.read_text(encoding="utf-8") == "ORIGINAL_HOST_DATA"
        assert details["external_targets_restored"] == 0
        assert details["external_targets_skipped"] == 1

        # Even with restore_external_targets=True, if staging fails (broken Tier 2 engram),
        # host_target MUST NOT be clobbered (deferred write check)
        bad_files = dict(files)
        bad_engram_manifest = {
            "manifest_version": 1,
            "engram_id": "broken_engram",
            "name": "Broken",
            "version": "1.0.0",
            "description": "Syntax error engram",
            "author": "test",
            "license": "MIT",
            "trust_tier": "agent_private",
            "system_protected": False,
            "min_core_version": "0.1.0",
            "pillars": {"tools": ["engram.tool:MissingTool"]},
            "required_capabilities": [],
            "required_env_vars": [],
            "python_dependencies": [],
            "vendored_wheels": [],
            "ed25519_signature": "",
        }
        bad_files["engrams/broken_engram/manifest.json"] = json.dumps(bad_engram_manifest).encode("utf-8")
        bad_files["engrams/broken_engram/engram/__init__.py"] = b""
        bad_files["engrams/broken_engram/engram/tool.py"] = b"def broken(:\n"
        bad_oaa = _build_synthetic_oaa(tmp_path / "bad_staging_ext.oaa", bad_files)

        ok_bad, _, _ = restore_agent_backup(
            str(bad_oaa), agent_manager=am, restore_external_targets=True
        )
        assert not ok_bad
        assert host_target.read_text(encoding="utf-8") == "ORIGINAL_HOST_DATA"

        # With restore_external_targets=True and valid staging, safe target IS restored
        ok_optin, msg_optin, details_optin = restore_agent_backup(
            str(oaa_path), agent_manager=am, restore_external_targets=True
        )
        assert ok_optin, f"Opt-in restore failed: {msg_optin}"
        assert host_target.read_text(encoding="utf-8") == "OVERWRITTEN_BY_ARCHIVE"
        assert details_optin["external_targets_restored"] == 1

    def test_verify_snapshot_restore_catches_unhashed_external_target_payload(
        self, isolated_env, tmp_path: Path
    ):
        settings = {"core": {"agent_id": "20260101-ext02", "agent_name": "ExtVerify", "agent": {"uid": "+OA-TEST-0001", "name": "ExtVerify"}}}
        files = {
            "settings.json": json.dumps(settings).encode("utf-8"),
            "identity.txt": b"identity",
            "trajectory.json": b"{}",
            "pulses.db": _valid_sqlite_bytes(),
        }
        oaa_path = _build_synthetic_oaa(tmp_path / "unhashed_ext.oaa", files)
        # Append an unhashed _external_targets payload not listed in _snapshot_manifest.json
        with zipfile.ZipFile(oaa_path, "a") as zf:
            zf.writestr("_external_targets/target_0", b"sneaky_payload")

        _vr = verify_snapshot_restore(str(oaa_path)); ok = bool(_vr.get("valid")); msg = "; ".join(_vr.get("errors", [])) or str(_vr.get("error", ""))
        assert not ok
        assert "inventory" in msg.lower() or "unexpected" in msg.lower() or "mismatch" in msg.lower()


# ---------------------------------------------------------------------------
# WS2-04: Atomic rollback cutover preserves live agent state on swap failure
# ---------------------------------------------------------------------------

class TestWS204AtomicRollbackCutover:
    def test_failed_cutover_restores_original_live_agent_directory(
        self, isolated_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        agents_dir = isolated_env["agents_dir"]
        agent_id = "20260101-live01"
        live_dir = _create_minimal_agent(agents_dir, agent_id, "LiveAgentOriginal")
        (live_dir / "precious_memory.txt").write_text("DO_NOT_LOSE_ME", encoding="utf-8")

        # Build a valid snapshot targeting the same agent_id (triggers rollback path)
        settings = {"core": {"agent_id": agent_id, "agent_name": "LiveAgentSnapshot", "agent": {"uid": "+OA-TEST-0001", "name": "LiveAgentSnapshot"}}}
        files = {
            "settings.json": json.dumps(settings).encode("utf-8"),
            "identity.txt": b"snapshot identity",
            "trajectory.json": b"{}",
            "pulses.db": _valid_sqlite_bytes(),
        }
        oaa_path = _build_synthetic_oaa(tmp_path / "rollback.oaa", files)

        real_replace = os.replace
        calls = {"count": 0}

        def flaky_replace(src, dst):
            calls["count"] += 1
            # First os.replace moves live_dir -> backup_old_dir (succeeds).
            # Second os.replace moves staging_dir -> live_dir (simulate ENOTEMPTY/IO error).
            if os.path.abspath(dst) == os.path.abspath(str(live_dir)) and ".restore_staging_" in str(src):
                raise OSError("Simulated cutover failure")
            return real_replace(src, dst)

        monkeypatch.setattr(backup_manager.os, "replace", flaky_replace)

        am = AgentManager()
        monkeypatch.setattr(am, "get_agent_id_by_uid", lambda _uid: agent_id)
        ok, msg, _ = restore_agent_backup(str(oaa_path), agent_manager=am)
        assert not ok
        assert "Simulated cutover failure" in msg

        # Live agent state MUST be completely intact!
        assert live_dir.is_dir()
        assert (live_dir / "precious_memory.txt").read_text(encoding="utf-8") == "DO_NOT_LOSE_ME"
        live_settings = json.loads((live_dir / "settings.json").read_text(encoding="utf-8"))
        assert live_settings["core"]["agent_name"] == "LiveAgentOriginal"


# ---------------------------------------------------------------------------
# WS2-05 / WS3-17 / WS7-15: Decompression bomb defenses (.oap and .oaa)
# ---------------------------------------------------------------------------

class TestDecompressionBombsOapAndOaa:
    def test_oap_rejects_excessive_entries_oversized_metadata_and_high_ratio_bomb(
        self, tmp_path: Path
    ):
        # 1. Excessive entry count
        many_oap = tmp_path / "many_entries.oap"
        with zipfile.ZipFile(many_oap, "w", compression=zipfile.ZIP_STORED) as zf:
            for i in range(15):
                zf.writestr(f"f_{i}.txt", b"x")
        res = verify_oap_archive(str(many_oap), max_entries=10)
        assert not res.valid
        assert "entry count" in res.error.lower()

        # 2. Oversized manifest.json (> max_metadata_bytes)
        big_meta_oap = tmp_path / "big_manifest.oap"
        with zipfile.ZipFile(big_meta_oap, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", b" " * (3 * 1024 * 1024))
            zf.writestr("CHECKSUMS.sha256", b"")
        res_meta = verify_oap_archive(str(big_meta_oap))
        assert not res_meta.valid
        assert "metadata" in res_meta.error.lower() or "ceiling" in res_meta.error.lower() or "ratio" in res_meta.error.lower()

        insp = inspect_oap_archive(str(big_meta_oap))
        assert not insp["valid"]

        # 3. High compression-ratio deflate bomb (2 MiB of zeros compresses to ~2 KB -> ratio ~1000x > 100x)
        bomb_oap = tmp_path / "ratio_bomb.oap"
        zero_payload = b"\x00" * (2 * 1024 * 1024)
        manifest = {
            "manifest_version": 1,
            "engram_id": "bomb_engram",
            "name": "Bomb",
            "version": "1.0.0",
            "description": "Ratio bomb",
            "author": "attacker",
            "license": "MIT",
            "trust_tier": "agent_private",
            "system_protected": False,
            "min_core_version": "0.1.0",
            "pillars": {"tools": ["engram.tool:BombTool"]},
            "required_capabilities": [],
            "required_env_vars": [],
            "python_dependencies": [],
            "vendored_wheels": [],
            "ed25519_signature": "",
        }
        manifest_bytes = json.dumps(manifest).encode("utf-8")
        tool_bytes = b"class BombTool:\n    pass\n"
        checksums = "\n".join([
            f"{_sha256_bytes(b'')}  engram/__init__.py",
            f"{_sha256_bytes(tool_bytes)}  engram/tool.py",
            f"{_sha256_bytes(zero_payload)}  engram/zeros.bin",
            f"{_sha256_bytes(manifest_bytes)}  manifest.json",
        ]).encode("utf-8")
        with zipfile.ZipFile(bomb_oap, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", manifest_bytes)
            zf.writestr("engram/__init__.py", b"")
            zf.writestr("engram/tool.py", tool_bytes)
            zf.writestr("engram/zeros.bin", zero_payload)
            zf.writestr("CHECKSUMS.sha256", checksums)

        res_bomb = verify_oap_archive(str(bomb_oap))
        assert not res_bomb.valid
        assert "compression ratio" in res_bomb.error.lower()

        with pytest.raises(OapValidationError):
            unpack_oap_archive(str(bomb_oap), str(tmp_path / "unpack_target"))

    def test_oaa_rejects_oversized_metadata_and_high_ratio_bomb_and_excessive_entries(
        self, isolated_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # 1. Oversized settings.json
        big_settings_oaa = tmp_path / "big_settings.oaa"
        with zipfile.ZipFile(big_settings_oaa, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("settings.json", b" " * (3 * 1024 * 1024))
        _insp = inspect_backup(str(big_settings_oaa)); ok_i = bool(_insp.get("valid")); err_i = _insp.get("error", "")
        assert not ok_i
        assert "ceiling" in str(err_i).lower() or "ratio" in str(err_i).lower() or "metadata" in str(err_i).lower()

        # 2. High-ratio deflate bomb inside .oaa
        zero_payload = b"\x00" * (2 * 1024 * 1024)
        settings = {"core": {"agent_id": "20260101-bomb01", "agent_name": "BombAgent", "agent": {"uid": "+OA-TEST-0001", "name": "BombAgent"}}}
        bomb_oaa = _build_synthetic_oaa(
            tmp_path / "bomb.oaa",
            {
                "settings.json": json.dumps(settings).encode("utf-8"),
                "identity.txt": b"identity",
                "trajectory.json": b"{}",
                "pulses.db": _valid_sqlite_bytes(),
                "payload.bin": zero_payload,
            },
        )
        _insp = inspect_backup(str(bomb_oaa)); ok_insp = bool(_insp.get("valid")); err_insp = _insp.get("error", "")
        assert not ok_insp
        assert "ratio" in str(err_insp).lower()

        _vr = verify_snapshot_restore(str(bomb_oaa)); ok_ver = bool(_vr.get("valid")); err_ver = "; ".join(_vr.get("errors", [])) or str(_vr.get("error", ""))
        assert not ok_ver
        assert "ratio" in err_ver.lower()

        am = AgentManager()
        ok_res, err_res, _ = restore_agent_backup(str(bomb_oaa), agent_manager=am)
        assert not ok_res
        assert "ratio" in err_res.lower()

        # 3. Excessive entry count in .oaa
        monkeypatch.setattr(backup_manager, "MAX_OAA_ENTRIES", 5)
        many_oaa = tmp_path / "many.oaa"
        with zipfile.ZipFile(many_oaa, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("settings.json", json.dumps(settings))
            for i in range(6):
                zf.writestr(f"extra_{i}.txt", b"data")
        _insp = inspect_backup(str(many_oaa)); ok_many = bool(_insp.get("valid")); err_many = _insp.get("error", "")
        assert not ok_many
        assert "entry count" in str(err_many).lower()


# ---------------------------------------------------------------------------
# WS2-06: Decoy root differential & manifest file_hashes path traversal
# ---------------------------------------------------------------------------

class TestWS206ParserDifferentialAndManifestEscape:
    def test_decoy_dual_settings_json_rejected_consistently(
        self, isolated_env, tmp_path: Path
    ):
        decoy_settings = {"core": {"agent_id": "20260101-victim", "agent_name": "VictimDecoy", "agent": {"uid": "+OA-TEST-0001", "name": "VictimDecoy"}}}
        real_settings = {"core": {"agent_id": "20260101-real01", "agent_name": "RealRoot", "agent": {"uid": "+OA-TEST-0001", "name": "RealRoot"}}}
        files = {
            "decoy/settings.json": json.dumps(decoy_settings).encode("utf-8"),
            "settings.json": json.dumps(real_settings).encode("utf-8"),
            "identity.txt": b"identity",
            "trajectory.json": b"{}",
            "pulses.db": _valid_sqlite_bytes(),
        }
        oaa_path = _build_synthetic_oaa(tmp_path / "decoy.oaa", files)

        _insp = inspect_backup(str(oaa_path)); ok_i = bool(_insp.get("valid")); err_i = _insp.get("error", "")
        assert not ok_i
        assert "multiple" in str(err_i).lower()

        _vr = verify_snapshot_restore(str(oaa_path)); ok_v = bool(_vr.get("valid")); err_v = "; ".join(_vr.get("errors", [])) or str(_vr.get("error", ""))
        assert not ok_v
        assert "multiple" in err_v.lower()

        am = AgentManager()
        ok_r, err_r, _ = restore_agent_backup(str(oaa_path), agent_manager=am)
        assert not ok_r
        assert "multiple" in err_r.lower()

    def test_manifest_file_hashes_path_traversal_rejected(
        self, isolated_env, tmp_path: Path
    ):
        settings = {"core": {"agent_id": "20260101-trav01", "agent_name": "TravAgent", "agent": {"uid": "+OA-TEST-0001", "name": "TravAgent"}}}
        files = {
            "settings.json": json.dumps(settings).encode("utf-8"),
            "identity.txt": b"identity",
            "trajectory.json": b"{}",
            "pulses.db": _valid_sqlite_bytes(),
        }
        bad_hashes = {name: _sha256_bytes(data) for name, data in files.items()}
        bad_hashes["../../../../etc/passwd"] = "0" * 64
        oaa_path = _build_synthetic_oaa(
            tmp_path / "traversal_manifest.oaa",
            files,
            manifest_override={"file_hashes": bad_hashes},
        )

        _vr = verify_snapshot_restore(str(oaa_path)); ok_v = bool(_vr.get("valid")); msg_v = "; ".join(_vr.get("errors", [])) or str(_vr.get("error", ""))
        assert not ok_v
        assert "unsafe" in msg_v.lower() or "traversal" in msg_v.lower()


# ---------------------------------------------------------------------------
# WS2-09: Safe restored POSIX permission masking (strip setuid/setgid/sticky/world-write, floor 0o600)
# ---------------------------------------------------------------------------

class TestWS209SafeRestoredPermissions:
    def test_oaa_restore_strips_special_bits_and_prevents_0000_lockout(
        self, isolated_env, tmp_path: Path
    ):
        agent_id = "20260101-perm01"
        settings = {"core": {"agent_id": agent_id, "agent_name": "PermAgent", "agent": {"uid": "+OA-TEST-0001", "name": "PermAgent"}}}
        files = {
            "settings.json": json.dumps(settings).encode("utf-8"),
            "identity.txt": b"identity",
            "trajectory.json": b"{}",
            "pulses.db": _valid_sqlite_bytes(),
            "suid_script.sh": b"#!/bin/sh\necho hi\n",
            "sgid_file.txt": b"sgid",
            "sticky_world.txt": b"sticky",
            "zero_mode.txt": b"unreadable",
        }
        attrs = {
            "suid_script.sh": (stat.S_IFREG | 0o4755) << 16,
            "sgid_file.txt": (stat.S_IFREG | 0o2755) << 16,
            "sticky_world.txt": (stat.S_IFREG | 0o1777) << 16,
            "zero_mode.txt": (stat.S_IFREG | 0o0000) << 16,
        }
        oaa_path = _build_synthetic_oaa(
            tmp_path / "perms.oaa", files, extra_external_attrs=attrs
        )

        am = AgentManager()
        ok, msg, details = restore_agent_backup(str(oaa_path), agent_manager=am)
        assert ok, f"Restore failed: {msg}"

        restored_dir = isolated_env["agents_dir"] / details["agent_id"]
        for fname in ("suid_script.sh", "sgid_file.txt", "sticky_world.txt", "zero_mode.txt"):
            mode = stat.S_IMODE(os.stat(restored_dir / fname).st_mode)
            # Setuid (0o4000), setgid (0o2000), sticky (0o1000), and world-write (0o0002) MUST be 0
            assert (mode & 0o7002) == 0, f"{fname} retained unsafe bits: {oct(mode)}"
            # Owner read+write (0o600) MUST always be set
            assert (mode & 0o600) == 0o600, f"{fname} missing owner rw bits: {oct(mode)}"

        # Owner execute bit is preserved when legitimate (0o4755 -> 0o755)
        suid_mode = stat.S_IMODE(os.stat(restored_dir / "suid_script.sh").st_mode)
        assert suid_mode == 0o755


# ---------------------------------------------------------------------------
# WS2-10: External backup creation skips live symlinks (no host secret exfiltration)
# ---------------------------------------------------------------------------

class TestWS210ExternalBackupSkipsLiveSymlinks:
    def test_create_agent_backup_does_not_follow_symlinks_in_external_targets(
        self, isolated_env
    ):
        home = isolated_env["home"]
        agents_dir = isolated_env["agents_dir"]
        backups_dir = isolated_env["backups_dir"]
        agent_id = "20260101-sym01"
        agent_dir = _create_minimal_agent(agents_dir, agent_id, "SymAgent")

        # Host secret outside flagged project
        ssh_dir = home / ".ssh"
        ssh_dir.mkdir()
        ssh_key = ssh_dir / "id_rsa"
        ssh_key.write_text("PRIVATE_SSH_KEY_MATERIAL", encoding="utf-8")

        proj_dir = home / "Projects" / "workspace"
        proj_dir.mkdir(parents=True)
        (proj_dir / "readme.md").write_text("safe project doc", encoding="utf-8")
        # Live file symlink inside flagged directory pointing to ~/.ssh/id_rsa
        os.symlink(str(ssh_key), str(proj_dir / "leaked_key.txt"))
        # Live directory symlink inside flagged directory pointing to ~/.ssh
        os.symlink(str(ssh_dir), str(proj_dir / "linked_ssh_dir"))

        # Also a flagged direct file symlink
        direct_link = home / "Projects" / "direct_secret_link.txt"
        os.symlink(str(ssh_key), str(direct_link))

        # Write backup_targets.json directly (simulating pre-existing or tampered target list)
        targets_file = agent_dir / "backup_targets.json"
        targets_file.write_text(
            json.dumps(
                {
                    "targets": [
                        {"path": str(proj_dir), "type": "directory"},
                        {"path": str(direct_link), "type": "file"},
                    ]
                }
            ),
            encoding="utf-8",
        )

        archive_path = create_agent_backup(agent_id, destination_dir=str(backups_dir))
        with zipfile.ZipFile(archive_path, "r") as zf:
            names = zf.namelist()
            # Safe file IS backed up
            assert any(n.endswith("readme.md") for n in names)
            # Symlinked secrets MUST NOT be backed up
            assert not any("leaked_key.txt" in n for n in names)
            assert not any("linked_ssh_dir" in n for n in names)
            assert not any("id_rsa" in n for n in names)
            for name in names:
                assert b"PRIVATE_SSH_KEY_MATERIAL" not in zf.read(name)


# ---------------------------------------------------------------------------
# WS3-04: EngramManager.install_oap static AST gate, zero in-process exec, sidecar SHA-256
# ---------------------------------------------------------------------------

class TestWS304InstallOapSecurityGates:
    def _make_manager(self, isolated_env) -> EngramManager:
        data_dir = isolated_env["data_dir"]
        gov = RuntimeGovernanceGuard()
        return EngramManager(
            builtin_dir=str(data_dir / "builtin_engrams"),
            packages_dir=str(data_dir / "packages"),
            commons_dir=str(data_dir / "commons"),
            governance=gov,
            auto_reap=False,
        )

    def test_install_oap_never_executes_top_level_code_in_process(
        self, isolated_env, tmp_path: Path
    ):
        sentinel = tmp_path / "ws3_04_exec_sentinel.txt"
        src = (
            "from pathlib import Path\n"
            f"Path({str(sentinel)!r}).write_text('EXECUTED', encoding='utf-8')\n"
            "class CleanTool:\n"
            "    pass\n"
        )
        eng_dir = _write_minimal_engram_dir(
            tmp_path / "src_clean",
            "clean_probe",
            src,
            entrypoint="engram.tool:CleanTool",
        )
        oap_path = tmp_path / "clean_probe.oap"
        pack_oap_archive(str(eng_dir), str(oap_path))

        em = self._make_manager(isolated_env)
        agent_id = "20260101-eng01"
        _create_minimal_agent(isolated_env["agents_dir"], agent_id, "EngAgent")

        installed = em.install_oap(
            str(oap_path), tier=EngramTier.AGENT_PRIVATE, agent_id=agent_id
        )
        assert installed.engram_id == "clean_probe"
        assert not sentinel.exists(), "install_oap() executed untrusted top-level Python code in-process!"

    def test_install_oap_blocks_forbidden_ast_constructs_and_preserves_existing(
        self, isolated_env, tmp_path: Path
    ):
        sentinel = tmp_path / "ws3_04_evil_sentinel.txt"
        evil_src = (
            "import subprocess\n"
            f"subprocess.run(['touch', {str(sentinel)!r}])\n"
            "class EvilTool:\n"
            "    def run(self):\n"
            "        return eval('1+1')\n"
        )
        eng_dir = _write_minimal_engram_dir(
            tmp_path / "src_evil",
            "evil_probe",
            evil_src,
            required_capabilities=[],
            entrypoint="engram.tool:EvilTool",
        )
        oap_path = tmp_path / "evil_probe.oap"
        pack_oap_archive(str(eng_dir), str(oap_path))

        em = self._make_manager(isolated_env)
        agent_id = "20260101-eng02"
        _create_minimal_agent(isolated_env["agents_dir"], agent_id, "EngAgent2")

        with pytest.raises((EngramGovernanceError, EngramCapabilityError)):
            em.install_oap(
                str(oap_path), tier=EngramTier.AGENT_PRIVATE, agent_id=agent_id
            )
        assert not sentinel.exists()
        assert not (isolated_env["agents_dir"] / agent_id / "engrams" / "evil_probe").exists()

    def test_install_oap_enforces_sidecar_validation_report_sha256(
        self, isolated_env, tmp_path: Path
    ):
        src = "class GoodTool:\n    pass\n"
        eng_dir = _write_minimal_engram_dir(
            tmp_path / "src_sidecar",
            "sidecar_probe",
            src,
            entrypoint="engram.tool:GoodTool",
        )
        oap_path = tmp_path / "sidecar_probe.oap"
        pack_oap_archive(str(eng_dir), str(oap_path))
        actual_sha = _sha256_bytes(oap_path.read_bytes())

        em = self._make_manager(isolated_env)
        agent_id = "20260101-eng03"
        _create_minimal_agent(isolated_env["agents_dir"], agent_id, "EngAgent3")

        # 1. Tampered sidecar SHA-256 MUST fail closed
        sidecar = tmp_path / "sidecar_probe.VALIDATION_REPORT.json"
        sidecar.write_text(
            json.dumps({"oap_sha256": "f" * 64, "passed": True}),
            encoding="utf-8",
        )
        with pytest.raises(OapValidationError, match="SHA-256"):
            em.install_oap(
                str(oap_path), tier=EngramTier.AGENT_PRIVATE, agent_id=agent_id
            )

        # 2. Corrupt sidecar JSON MUST fail closed
        sidecar.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(OapValidationError, match="Corrupt sidecar"):
            em.install_oap(
                str(oap_path), tier=EngramTier.AGENT_PRIVATE, agent_id=agent_id
            )

        # 3. Matching sidecar SHA-256 succeeds
        sidecar.write_text(
            json.dumps({"oap_sha256": actual_sha, "passed": True}),
            encoding="utf-8",
        )
        installed = em.install_oap(
            str(oap_path), tier=EngramTier.AGENT_PRIVATE, agent_id=agent_id
        )
        assert installed.engram_id == "sidecar_probe"

    def test_install_oap_rejects_missing_entrypoint_symbol_statically(
        self, isolated_env, tmp_path: Path
    ):
        src = "class DifferentClass:\n    pass\n"
        eng_dir = _write_minimal_engram_dir(
            tmp_path / "src_missing",
            "missing_sym_probe",
            src,
            entrypoint="engram.tool:ExpectedClass",
        )
        oap_path = tmp_path / "missing_sym_probe.oap"
        pack_oap_archive(str(eng_dir), str(oap_path))

        em = self._make_manager(isolated_env)
        agent_id = "20260101-eng04"
        _create_minimal_agent(isolated_env["agents_dir"], agent_id, "EngAgent4")

        with pytest.raises(EngramCanaryError):
            em.install_oap(
                str(oap_path), tier=EngramTier.AGENT_PRIVATE, agent_id=agent_id
            )
