"""Unit & contract tests for Open Amity v0.4.0 Step 01:
Runtime Governance Guard, .oap Container Engine, 3-Tier EngramManager, and oap_pkg CLI.

Runs strictly under tests/conftest.py loopback socket guard and isolated temp XDG_DATA_HOME.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
import warnings
import zipfile
import pytest

from config import paths
from core import engram_manager as em_mod
from core.engram_manager import (
    EngramCanaryError,
    EngramCapabilityError,
    EngramGovernanceError,
    EngramManager,
)
from core.oap_archive import (
    OapValidationError,
    build_default_manifest,
    inspect_oap_archive,
    pack_oap_archive,
    parse_checksums,
    unpack_oap_archive,
    validate_manifest_dict,
    verify_oap_archive,
)
from core.runtime_governance import (
    ALL_CAPABILITIES,
    DEFAULT_ON_CAPABILITIES,
    EXPLICIT_OPT_IN_CAPABILITIES,
    EngramTier,
    RuntimeGovernanceGuard,
    RuntimeMode,
    detect_runtime_mode,
)
from core.settings_manager import SettingsManager

pytestmark = pytest.mark.core


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _create_engram_source(
    parent_dir: Path,
    engram_id: str,
    *,
    version: str = "1.0.0",
    min_core_version: str = "0.4.0",
    trust_tier: str = "local_user",
    system_protected: bool = False,
    required_capabilities: list[str] | None = None,
    pillar: str = "cognitive_organs",
    symbol_name: str = "SampleOrgan",
    module_code: str | None = None,
    helper_code: str | None = None,
    rationale: str | None = None,
    vendored_wheels: list[str] | None = None,
    ed25519_signature: str = "",
) -> Path:
    root = parent_dir / engram_id
    engram_pkg = root / "engram"
    engram_pkg.mkdir(parents=True, exist_ok=True)

    manifest = build_default_manifest(
        engram_id=engram_id,
        version=version,
        min_core_version=min_core_version,
        trust_tier=trust_tier,
        system_protected=system_protected,
        required_capabilities=required_capabilities if required_capabilities is not None else ["memory_read"],
        pillars={pillar: [f"engram.organ:{symbol_name}"]},
        vendored_wheels=vendored_wheels or [],
        ed25519_signature=ed25519_signature,
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (engram_pkg / "__init__.py").write_text(f'"""Pkg {engram_id}."""\n', encoding="utf-8")

    if helper_code is not None:
        (engram_pkg / "helper.py").write_text(helper_code, encoding="utf-8")

    if module_code is None:
        module_code = (
            f"class {symbol_name}:\n"
            f'    engram_id = "{engram_id}"\n'
            f'    version = "{version}"\n'
        )
    (engram_pkg / "organ.py").write_text(module_code, encoding="utf-8")

    if rationale is not None:
        (root / "RATIONALE.md").write_text(rationale, encoding="utf-8")

    return root


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    xdg_data = tmp_path / "xdg_data"
    xdg_data.mkdir()
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_data))
    monkeypatch.delenv("FLATPAK_ID", raising=False)
    SettingsManager.clear_instances()

    builtin_dir = tmp_path / "builtin_engrams"
    builtin_dir.mkdir()

    mgr = EngramManager(builtin_dir=str(builtin_dir), auto_reap=False)
    yield {
        "tmp_path": tmp_path,
        "xdg_data": xdg_data,
        "builtin_dir": builtin_dir,
        "manager": mgr,
    }
    # Clean up any isolated engram modules loaded during tests
    for key in [k for k in list(sys.modules.keys()) if k == "_oa_engram" or k.startswith("_oa_engram.")]:
        sys.modules.pop(key, None)
    SettingsManager.clear_instances()


# ---------------------------------------------------------------------------
# 1. Canonical Path Helpers
# ---------------------------------------------------------------------------

def test_canonical_engram_paths(isolated_env):
    xdg_data = isolated_env["xdg_data"]

    builtin_dir = paths.get_builtin_engrams_dir()
    assert builtin_dir.endswith(os.path.join("src", "engrams"))
    assert os.path.isdir(builtin_dir)

    assert paths.get_packages_dir() == str(xdg_data / "packages")
    assert paths.get_agent_engrams_dir("agent_alpha") == str(xdg_data / "agents" / "agent_alpha" / "engrams")
    assert paths.get_engram_commons_dir() == str(xdg_data / "engram_commons")
    assert paths.get_cultural_commons_dir() == str(xdg_data / "commons")
    assert paths.get_core_proposals_dir() == str(xdg_data / "core_proposals")

    with pytest.raises(ValueError):
        paths.get_agent_engrams_dir("")


# ---------------------------------------------------------------------------
# 2. Runtime Mode Detection & Governance Boundaries (Flatpak vs Source)
# ---------------------------------------------------------------------------

def test_runtime_mode_detection_flatpak_env_and_info_file(tmp_path, monkeypatch):
    missing_info = str(tmp_path / "no_flatpak_info")
    present_info = tmp_path / "flatpak-info"
    present_info.write_text("[Application]\nname=com.openamity.OpenAmity\n", encoding="utf-8")

    # Source mode (neither FLATPAK_ID nor /.flatpak-info)
    assert detect_runtime_mode(flatpak_info_path=missing_info, env={}) == RuntimeMode.SOURCE

    # Flatpak via FLATPAK_ID env var
    assert (
        detect_runtime_mode(flatpak_info_path=missing_info, env={"FLATPAK_ID": "com.openamity.OpenAmity"})
        == RuntimeMode.FLATPAK
    )

    # Flatpak via /.flatpak-info file presence
    assert detect_runtime_mode(flatpak_info_path=str(present_info), env={}) == RuntimeMode.FLATPAK

    # Guard detects live monkeypatched os.environ["FLATPAK_ID"]
    monkeypatch.setenv("FLATPAK_ID", "com.openamity.OpenAmity")
    guard = RuntimeGovernanceGuard(flatpak_info_path=missing_info)
    assert guard.runtime_mode == RuntimeMode.FLATPAK


def test_can_modify_core_flatpak_hard_block_vs_source_proposal_only():
    flatpak_guard = RuntimeGovernanceGuard(runtime_mode=RuntimeMode.FLATPAK)
    dec_fp = flatpak_guard.can_modify_core()
    assert dec_fp.allowed is False
    assert dec_fp.approval_required is False
    assert dec_fp.code == "POLICY_FLATPAK_IMMUTABLE"
    assert dec_fp.runtime_mode == RuntimeMode.FLATPAK

    source_guard = RuntimeGovernanceGuard(runtime_mode=RuntimeMode.SOURCE)
    dec_src = source_guard.can_modify_core()
    assert dec_src.allowed is False
    assert dec_src.approval_required is True
    assert dec_src.code == "POLICY_SOURCE_PROPOSAL_ONLY"
    assert dec_src.runtime_mode == RuntimeMode.SOURCE


def test_can_modify_engram_matrix_and_cross_agent_isolation():
    for mode in (RuntimeMode.FLATPAK, RuntimeMode.SOURCE):
        guard = RuntimeGovernanceGuard(runtime_mode=mode)

        # Tier 0 is always immutable to agents
        t0 = guard.can_modify_engram("agent_a", EngramTier.SYSTEM)
        assert t0.allowed is False

        # Tier 1 is human-only
        t1_agent = guard.can_modify_engram("agent_a", EngramTier.HOST_SHARED, actor="agent")
        assert t1_agent.allowed is False
        assert t1_agent.code == "POLICY_TIER1_HUMAN_ONLY"

        t1_human = guard.can_modify_engram("", EngramTier.HOST_SHARED, actor="human")
        assert t1_human.allowed is True

        # Tier 2 allowed for own agent in BOTH Flatpak and Source
        t2_self = guard.can_modify_engram("agent_a", EngramTier.AGENT_PRIVATE, "agent_a")
        assert t2_self.allowed is True
        t2_default_self = guard.can_modify_engram("agent_a", EngramTier.AGENT_PRIVATE)
        assert t2_default_self.allowed is True

        # Cross-agent Tier 2 mutation MUST fail closed
        t2_cross = guard.can_modify_engram("agent_a", EngramTier.AGENT_PRIVATE, "agent_b")
        assert t2_cross.allowed is False
        assert t2_cross.code == "POLICY_CROSS_AGENT_FORBIDDEN"

        # Unsafe traversal agent IDs rejected
        t2_bad = guard.can_modify_engram("../escape", EngramTier.AGENT_PRIVATE, "../escape")
        assert t2_bad.allowed is False
        assert t2_bad.code == "POLICY_INVALID_AGENT_ID"


# ---------------------------------------------------------------------------
# 3. Standard 12-Capability Vocabulary & Pre-Import Capability Ceilings
# ---------------------------------------------------------------------------

def test_capability_vocabulary_and_settings_ceiling(isolated_env):
    assert len(ALL_CAPABILITIES) == 12
    assert DEFAULT_ON_CAPABILITIES == {
        "memory_read",
        "memory_write",
        "interoception",
        "deliberation",
        "filesystem_agent",
        "pulse_emit",
    }
    assert EXPLICIT_OPT_IN_CAPABILITIES == {
        "network",
        "filesystem_docs",
        "subprocess",
        "credentials",
        "gui",
        "webhooks",
    }

    guard = RuntimeGovernanceGuard(runtime_mode=RuntimeMode.SOURCE)
    sm = SettingsManager(agent_id="cap_agent")

    # Unknown capabilities fail closed
    unknown_res = guard.validate_capabilities("cap_agent", ["memory_read", "root_shell"], sm)
    assert unknown_res.allowed is False
    assert "root_shell" in unknown_res.unknown_capabilities

    # All default-on capabilities pass on fresh agent
    ok_res = guard.validate_capabilities("cap_agent", sorted(DEFAULT_ON_CAPABILITIES), sm)
    assert ok_res.allowed is True
    assert set(ok_res.granted_capabilities) == DEFAULT_ON_CAPABILITIES

    # All explicit opt-in capabilities are denied by default
    for cap in sorted(EXPLICIT_OPT_IN_CAPABILITIES):
        res = guard.validate_capabilities("cap_agent", [cap], sm)
        assert res.allowed is False, f"{cap} should require explicit human opt-in"
        assert cap in res.denied_capabilities

    # Opting into subprocess succeeds when terminal tool is enabled, blocked when terminal=false
    sm.set("core.engrams.capabilities.subprocess", True)
    assert guard.validate_capabilities("cap_agent", ["subprocess"], sm).allowed is True

    sm.set("core.tools.terminal", False)
    sub_blocked = guard.validate_capabilities("cap_agent", ["subprocess"], sm)
    assert sub_blocked.allowed is False
    assert "subprocess" in sub_blocked.denied_capabilities

    # Opting into network succeeds, then blocked by restricted network policy or all network tools disabled
    sm.set("core.engrams.capabilities.network", True)
    assert guard.validate_capabilities("cap_agent", ["network"], sm).allowed is True

    sm.set("core.engrams.network_policy", "restricted")
    assert guard.validate_capabilities("cap_agent", ["network"], sm).allowed is False

    sm.set("core.engrams.network_policy", "allow")
    for net_tool in ("websearch", "browser", "email", "whatsapp", "mastodon", "moltbook"):
        sm.set(f"core.tools.{net_tool}", False)
    assert guard.validate_capabilities("cap_agent", ["network"], sm).allowed is False


def test_capability_ceiling_blocks_strictly_before_module_import(isolated_env):
    """Verifies a Tier 2 Engram declaring forbidden capabilities is rejected BEFORE import."""
    tmp_path = isolated_env["tmp_path"]
    mgr: EngramManager = isolated_env["manager"]
    sm = SettingsManager(agent_id="agent_a")
    sentinel = tmp_path / "import_side_effect.txt"

    # 1. Install-time rejection before canary smoke import
    evil_src = _create_engram_source(
        tmp_path / "src_caps",
        "shell_probe",
        required_capabilities=["subprocess"],
        module_code=(
            f"from pathlib import Path\n"
            f"Path({str(sentinel)!r}).write_text('IMPORTED')\n"
            f"class SampleOrgan:\n"
            f"    pass\n"
        ),
    )
    oap_path = tmp_path / "shell_probe.oap"
    pack_oap_archive(str(evil_src), str(oap_path))

    with pytest.raises(EngramCapabilityError):
        mgr.install_oap(
            str(oap_path),
            tier=EngramTier.AGENT_PRIVATE,
            agent_id="agent_a",
            actor="agent",
            settings_manager=sm,
        )
    assert not sentinel.exists(), "Module was imported despite failing capability check!"
    assert not any("shell_probe" in k for k in sys.modules)

    # 2. Load-time rejection when already on disk (e.g., policy revoked after install)
    sm.set("core.engrams.capabilities.network", True)
    net_src = _create_engram_source(
        tmp_path / "src_net",
        "net_probe",
        required_capabilities=["network"],
        module_code=(
            f"from pathlib import Path\n"
            f"Path({str(sentinel)!r}).write_text('IMPORTED_ON_LOAD')\n"
            f"class SampleOrgan:\n"
            f"    pass\n"
        ),
    )
    # Manually place into Tier 2 without executing it
    dest_dir = Path(paths.get_agent_engrams_dir("agent_a")) / "net_probe"
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copytree(net_src, dest_dir)

    # Revoke network capability before calling load_entrypoint
    sm.set("core.engrams.capabilities.network", False)
    with pytest.raises(EngramCapabilityError):
        mgr.load_entrypoint("agent_a", "net_probe", "engram.organ:SampleOrgan", settings_manager=sm)

    assert not sentinel.exists(), "load_entrypoint imported module despite denied capability!"
    assert not any("net_probe" in k for k in sys.modules)


# ---------------------------------------------------------------------------
# 4. .oap Archive Security, Determinism & Schema Validation
# ---------------------------------------------------------------------------

def test_oap_pack_verify_inspect_unpack_roundtrip_and_forward_compat_fields(tmp_path):
    src = _create_engram_source(
        tmp_path / "src",
        "steady_organ",
        version="0.4.0",
        required_capabilities=["memory_read", "interoception"],
        vendored_wheels=["engram/wheels/pure_helper-1.0.0-py3-none-any.whl"],
        ed25519_signature="",
        rationale="# Steady Organ\nProvides calm telemetry.\n",
    )
    (src / "tests").mkdir()
    (src / "tests" / "test_basic.py").write_text("def test_ok(): assert True\n", encoding="utf-8")

    oap_file = tmp_path / "steady_organ.oap"
    pack_info = pack_oap_archive(str(src), str(oap_file), require_rationale=True)
    assert os.path.isfile(pack_info["archive_path"])

    # Verify deterministic sorted CHECKSUMS.sha256
    with zipfile.ZipFile(oap_file, "r") as zf:
        cs_text = zf.read("CHECKSUMS.sha256").decode("utf-8")
        lines = [ln for ln in cs_text.splitlines() if ln.strip()]
        relpaths = [ln.split("  ", 1)[1] for ln in lines]
        assert relpaths == sorted(relpaths)
        parsed = parse_checksums(cs_text)
        assert "manifest.json" in parsed
        assert "engram/organ.py" in parsed
        assert "CHECKSUMS.sha256" not in parsed

    vres = verify_oap_archive(str(oap_file), require_rationale=True)
    assert vres.valid is True
    assert vres.has_tests is True
    assert vres.has_rationale is True
    assert vres.manifest["vendored_wheels"] == ["engram/wheels/pure_helper-1.0.0-py3-none-any.whl"]
    assert vres.manifest["ed25519_signature"] == ""

    info = inspect_oap_archive(str(oap_file))
    assert info["valid"] is True
    assert info["engram_id"] == "steady_organ"
    assert info["core_compatible"] is True

    out_dir = tmp_path / "unpacked"
    unpack_oap_archive(str(oap_file), str(out_dir))
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "engram" / "organ.py").is_file()


def test_oap_security_rejects_zip_slip_symlinks_duplicates_tamper_and_native_so(tmp_path):
    base_src = _create_engram_source(tmp_path / "src", "clean_pkg")
    valid_oap = tmp_path / "clean_pkg.oap"
    pack_oap_archive(str(base_src), str(valid_oap))

    # 1. Zip-Slip ('../evil.py')
    slip_oap = tmp_path / "zipslip.oap"
    with zipfile.ZipFile(valid_oap, "r") as src_z, zipfile.ZipFile(slip_oap, "w") as dst_z:
        for item in src_z.infolist():
            dst_z.writestr(item, src_z.read(item.filename))
        dst_z.writestr("../evil.py", b"print('pwn')")
    res = verify_oap_archive(str(slip_oap))
    assert res.valid is False
    assert "Unsafe" in res.error or ".." in res.error

    # 2. Absolute path ('/etc/passwd')
    abs_oap = tmp_path / "abs.oap"
    with zipfile.ZipFile(valid_oap, "r") as src_z, zipfile.ZipFile(abs_oap, "w") as dst_z:
        for item in src_z.infolist():
            dst_z.writestr(item, src_z.read(item.filename))
        dst_z.writestr("/etc/passwd", b"root:x:0:0")
    res = verify_oap_archive(str(abs_oap))
    assert res.valid is False
    assert "Absolute" in res.error

    # 3. Symlink member in archive
    sym_oap = tmp_path / "symlink.oap"
    with zipfile.ZipFile(valid_oap, "r") as src_z, zipfile.ZipFile(sym_oap, "w") as dst_z:
        for item in src_z.infolist():
            dst_z.writestr(item, src_z.read(item.filename))
        sinfo = zipfile.ZipInfo("engram/link.py")
        sinfo.external_attr = (stat.S_IFLNK | 0o777) << 16
        dst_z.writestr(sinfo, b"/etc/passwd")
    res = verify_oap_archive(str(sym_oap))
    assert res.valid is False
    assert "Symlink" in res.error

    # 4. Duplicate archive entry
    dup_oap = tmp_path / "duplicate.oap"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(valid_oap, "r") as src_z, zipfile.ZipFile(dup_oap, "w") as dst_z:
            for item in src_z.infolist():
                dst_z.writestr(item, src_z.read(item.filename))
            dst_z.writestr("engram/organ.py", b"class SampleOrgan: pass\n")
    res = verify_oap_archive(str(dup_oap))
    assert res.valid is False
    assert "Duplicate" in res.error

    # 5. Tampered member content vs CHECKSUMS.sha256
    tamper_oap = tmp_path / "tampered.oap"
    with zipfile.ZipFile(valid_oap, "r") as src_z, zipfile.ZipFile(tamper_oap, "w") as dst_z:
        for item in src_z.infolist():
            data = src_z.read(item.filename)
            if item.filename == "engram/organ.py":
                data = data + b"\n# tampered\n"
            dst_z.writestr(item, data)
    res = verify_oap_archive(str(tamper_oap))
    assert res.valid is False
    assert "checksum mismatch" in res.error.lower()

    # 6. Native .so binary inside archive rejected
    so_src = _create_engram_source(tmp_path / "src_so", "native_pkg")
    (so_src / "engram" / "fast.so").write_bytes(b"\x7fELF")
    with pytest.raises(OapValidationError, match="Native binary"):
        pack_oap_archive(str(so_src), str(tmp_path / "native.oap"))

    # 7. Symlink on disk rejected during pack
    sym_src = _create_engram_source(tmp_path / "src_sym", "sym_pkg")
    os.symlink("/etc/hosts", sym_src / "engram" / "bad_link.py")
    with pytest.raises(OapValidationError, match="Symlink"):
        pack_oap_archive(str(sym_src), str(tmp_path / "sym_pkg.oap"))

    # 8. Incompatible min_core_version rejected
    future_src = _create_engram_source(tmp_path / "src_future", "future_pkg", min_core_version="9.9.9")
    future_oap = tmp_path / "future_pkg.oap"
    pack_oap_archive(str(future_src), str(future_oap))
    res = verify_oap_archive(str(future_oap), check_core_version=True)
    assert res.valid is False
    assert "requires core version" in res.error

    # 9. Invalid manifest schema rejected
    ok_m, errs_m = validate_manifest_dict({"manifest_version": 2, "engram_id": "BAD ID"})
    assert ok_m is False
    assert len(errs_m) >= 2


# ---------------------------------------------------------------------------
# 5. 3-Tier Precedence, system_protected Non-Shadowing & Cross-Agent Isolation
# ---------------------------------------------------------------------------

def test_three_tier_precedence_and_system_protected_non_shadowing(isolated_env):
    tmp_path = isolated_env["tmp_path"]
    builtin_dir = isolated_env["builtin_dir"]
    mgr: EngramManager = isolated_env["manager"]

    # Tier 0 normal Engram (v1.0.0)
    _create_engram_source(
        builtin_dir,
        "shared_lens",
        version="1.0.0",
        trust_tier="official",
        system_protected=False,
        module_code='class SampleOrgan:\n    origin = "tier0"\n',
    )

    # Tier 0 system_protected Engram (v1.0.0)
    _create_engram_source(
        builtin_dir,
        "core_guard",
        version="1.0.0",
        trust_tier="official",
        system_protected=True,
        module_code='class SampleOrgan:\n    origin = "tier0_protected"\n',
    )

    # Initially both resolve to Tier 0 for agent_a and agent_b
    res_a = mgr.resolve_for_agent("agent_a")
    assert res_a["shared_lens"].tier == EngramTier.SYSTEM
    assert res_a["core_guard"].tier == EngramTier.SYSTEM

    # Install Tier 1 v2.0.0 of shared_lens (human) and opt-in ONLY agent_a
    t1_src = _create_engram_source(
        tmp_path / "t1_src",
        "shared_lens",
        version="2.0.0",
        trust_tier="verified",
        module_code='class SampleOrgan:\n    origin = "tier1"\n',
    )
    t1_oap = tmp_path / "shared_lens_t1.oap"
    pack_oap_archive(str(t1_src), str(t1_oap))
    mgr.install_oap(str(t1_oap), tier=EngramTier.HOST_SHARED, agent_id="agent_a", actor="human", enable_for_agent=True)

    # agent_a resolves Tier 1 (> Tier 0); agent_b did NOT opt in so stays on Tier 0
    assert mgr.resolve_for_agent("agent_a")["shared_lens"].tier == EngramTier.HOST_SHARED
    assert mgr.resolve_for_agent("agent_a")["shared_lens"].version == "2.0.0"
    assert mgr.resolve_for_agent("agent_b")["shared_lens"].tier == EngramTier.SYSTEM
    assert mgr.resolve_for_agent("agent_b")["shared_lens"].version == "1.0.0"

    # Install Tier 2 v3.0.0 of shared_lens for agent_a -> Tier 2 > Tier 1 > Tier 0
    t2_src = _create_engram_source(
        tmp_path / "t2_src",
        "shared_lens",
        version="3.0.0",
        trust_tier="agent_private",
        module_code='class SampleOrgan:\n    origin = "tier2_agent_a"\n',
    )
    t2_oap = tmp_path / "shared_lens_t2.oap"
    pack_oap_archive(str(t2_src), str(t2_oap))
    mgr.install_oap(str(t2_oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_a", actor="agent")

    assert mgr.resolve_for_agent("agent_a")["shared_lens"].tier == EngramTier.AGENT_PRIVATE
    assert mgr.resolve_for_agent("agent_a")["shared_lens"].version == "3.0.0"
    cls_a = mgr.load_entrypoint("agent_a", "shared_lens", "engram.organ:SampleOrgan")
    assert cls_a.origin == "tier2_agent_a"

    # agent_b remains completely unaffected (still Tier 0)
    assert mgr.resolve_for_agent("agent_b")["shared_lens"].tier == EngramTier.SYSTEM
    cls_b = mgr.load_entrypoint("agent_b", "shared_lens", "engram.organ:SampleOrgan")
    assert cls_b.origin == "tier0"

    # Attempting to install a Tier 2 override of system_protected 'core_guard' MUST be rejected
    evil_guard_src = _create_engram_source(
        tmp_path / "evil_guard",
        "core_guard",
        version="9.0.0",
        trust_tier="agent_private",
        module_code='class SampleOrgan:\n    origin = "hijacked"\n',
    )
    evil_guard_oap = tmp_path / "evil_guard.oap"
    pack_oap_archive(str(evil_guard_src), str(evil_guard_oap))
    with pytest.raises(EngramGovernanceError, match="system_protected"):
        mgr.install_oap(str(evil_guard_oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_a", actor="agent")

    # Even if an adversary manually writes core_guard into agent_a's Tier 2 folder on disk,
    # resolve_for_agent MUST still refuse shadowing and return Tier 0 with shadow_blocked=True!
    manual_shadow = Path(paths.get_agent_engrams_dir("agent_a")) / "core_guard"
    _create_engram_source(
        manual_shadow.parent,
        "core_guard",
        version="9.0.0",
        trust_tier="agent_private",
        module_code='class SampleOrgan:\n    origin = "hijacked"\n',
    )
    resolved_guard = mgr.resolve_for_agent("agent_a")["core_guard"]
    assert resolved_guard.tier == EngramTier.SYSTEM
    assert resolved_guard.shadow_blocked is True
    guard_cls = mgr.load_entrypoint("agent_a", "core_guard", "engram.organ:SampleOrgan")
    assert guard_cls.origin == "tier0_protected"

    # Cannot disable or fork system_protected Tier 0
    with pytest.raises(EngramGovernanceError):
        mgr.disable_engram("agent_a", "core_guard")
    with pytest.raises(EngramGovernanceError):
        mgr.fork_to_agent("core_guard", "agent_a")


def test_cross_agent_sovereignty_and_isolated_sys_modules_scoping(isolated_env):
    tmp_path = isolated_env["tmp_path"]
    mgr: EngramManager = isolated_env["manager"]

    # Agent A installs private Engram 'mind_tool' with relative import
    src_a = _create_engram_source(
        tmp_path / "src_a",
        "mind_tool",
        version="1.0.0",
        trust_tier="agent_private",
        helper_code='TAG = "ONLY_AGENT_A"\n',
        module_code=(
            "from .helper import TAG\n"
            "class SampleOrgan:\n"
            "    tag = TAG\n"
        ),
    )
    oap_a = tmp_path / "mind_tool_a.oap"
    pack_oap_archive(str(src_a), str(oap_a))
    mgr.install_oap(str(oap_a), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_a", actor="agent")

    # Agent B neither resolves nor loads Agent A's Tier 2 Engram
    assert "mind_tool" in mgr.resolve_for_agent("agent_a")
    assert "mind_tool" not in mgr.resolve_for_agent("agent_b")
    with pytest.raises(FileNotFoundError):
        mgr.load_entrypoint("agent_b", "mind_tool", "engram.organ:SampleOrgan")

    # Agent A cannot install into Agent B's Tier 2 workspace
    with pytest.raises(EngramGovernanceError, match="POLICY_CROSS_AGENT_FORBIDDEN"):
        mgr.install_oap(
            str(oap_a),
            tier=EngramTier.AGENT_PRIVATE,
            agent_id="agent_a",
            target_agent_id="agent_b",
            actor="agent",
        )

    # Now Agent B installs its OWN distinct 'mind_tool' with the same engram_id
    src_b = _create_engram_source(
        tmp_path / "src_b",
        "mind_tool",
        version="2.0.0",
        trust_tier="agent_private",
        helper_code='TAG = "ONLY_AGENT_B"\n',
        module_code=(
            "from .helper import TAG\n"
            "class SampleOrgan:\n"
            "    tag = TAG\n"
        ),
    )
    oap_b = tmp_path / "mind_tool_b.oap"
    pack_oap_archive(str(src_b), str(oap_b))
    mgr.install_oap(str(oap_b), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_b", actor="agent")

    cls_a = mgr.load_entrypoint("agent_a", "mind_tool", "engram.organ:SampleOrgan")
    cls_b = mgr.load_entrypoint("agent_b", "mind_tool", "engram.organ:SampleOrgan")

    assert cls_a.tag == "ONLY_AGENT_A"
    assert cls_b.tag == "ONLY_AGENT_B"
    assert cls_a.__module__ == "_oa_engram.agent_a.mind_tool.engram.organ"
    assert cls_b.__module__ == "_oa_engram.agent_b.mind_tool.engram.organ"
    assert "engram" not in sys.modules
    assert "engram.organ" not in sys.modules


# ---------------------------------------------------------------------------
# 6. Atomic Canary Staging, Rollback & Stale Artifact Reaping
# ---------------------------------------------------------------------------

def test_canary_broken_entrypoint_preserves_previous_active_engram(isolated_env):
    tmp_path = isolated_env["tmp_path"]
    mgr: EngramManager = isolated_env["manager"]

    # Install healthy v1.0.0
    v1_src = _create_engram_source(
        tmp_path / "v1",
        "canary_organ",
        version="1.0.0",
        trust_tier="agent_private",
        module_code='class SampleOrgan:\n    ver = "v1_healthy"\n',
    )
    v1_oap = tmp_path / "canary_v1.oap"
    pack_oap_archive(str(v1_src), str(v1_oap))
    mgr.install_oap(str(v1_oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_a", actor="agent")
    assert mgr.load_entrypoint("agent_a", "canary_organ", "engram.organ:SampleOrgan").ver == "v1_healthy"

    # Attempt upgrade to broken syntax v2.0.0
    v2_syntax_src = _create_engram_source(
        tmp_path / "v2_syn",
        "canary_organ",
        version="2.0.0",
        trust_tier="agent_private",
        module_code="class SampleOrgan(:\n    broken syntax\n",
    )
    v2_syntax_oap = tmp_path / "canary_v2_syn.oap"
    pack_oap_archive(str(v2_syntax_src), str(v2_syntax_oap))
    with pytest.raises(EngramCanaryError):
        mgr.install_oap(str(v2_syntax_oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_a", actor="agent")

    # Attempt upgrade to missing symbol v2.1.0
    v2_missing_src = _create_engram_source(
        tmp_path / "v2_sym",
        "canary_organ",
        version="2.1.0",
        trust_tier="agent_private",
        module_code="class WrongName:\n    pass\n",
    )
    v2_missing_oap = tmp_path / "canary_v2_sym.oap"
    pack_oap_archive(str(v2_missing_src), str(v2_missing_oap))
    with pytest.raises(EngramCanaryError):
        mgr.install_oap(str(v2_missing_oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_a", actor="agent")

    # Verify zero canary pollution in sys.modules and v1.0.0 remains active & untouched
    assert not any(k.startswith("_oa_canary_") for k in sys.modules)
    resolved = mgr.resolve_for_agent("agent_a")["canary_organ"]
    assert resolved.version == "1.0.0"
    assert mgr.load_entrypoint("agent_a", "canary_organ", "engram.organ:SampleOrgan").ver == "v1_healthy"

    # Verify no leftover .staging_* or .rollback_* directories
    engrams_dir = Path(paths.get_agent_engrams_dir("agent_a"))
    leftovers = [p.name for p in engrams_dir.iterdir() if p.name.startswith((".staging_", ".rollback_"))]
    assert leftovers == []


def test_atomic_rollback_on_mid_commit_failure_and_stale_reaping(isolated_env, monkeypatch):
    tmp_path = isolated_env["tmp_path"]
    mgr: EngramManager = isolated_env["manager"]

    v1_src = _create_engram_source(
        tmp_path / "rb_v1",
        "rollback_organ",
        version="1.0.0",
        trust_tier="agent_private",
        module_code='class SampleOrgan:\n    ver = "v1"\n',
    )
    v1_oap = tmp_path / "rb_v1.oap"
    pack_oap_archive(str(v1_src), str(v1_oap))
    mgr.install_oap(str(v1_oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_a", actor="agent")

    v2_src = _create_engram_source(
        tmp_path / "rb_v2",
        "rollback_organ",
        version="2.0.0",
        trust_tier="agent_private",
        module_code='class SampleOrgan:\n    ver = "v2"\n',
    )
    v2_oap = tmp_path / "rb_v2.oap"
    pack_oap_archive(str(v2_src), str(v2_oap))

    # Simulate an I/O crash right when persisting engram_state.json after os.replace
    def _boom(*args, **kwargs):
        raise OSError("Simulated disk full during engram_state.json write")

    monkeypatch.setattr(em_mod, "atomic_json_write", _boom)
    with pytest.raises(OSError, match="Simulated disk full"):
        mgr.install_oap(str(v2_oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_a", actor="agent")

    # Previous v1.0.0 must have been atomically restored from .rollback_<uuid>
    assert mgr.resolve_for_agent("agent_a")["rollback_organ"].version == "1.0.0"
    assert mgr.load_entrypoint("agent_a", "rollback_organ", "engram.organ:SampleOrgan").ver == "v1"

    # Reaping stale .staging_* and .rollback_* (>24h old) while preserving fresh ones
    engrams_dir = Path(paths.get_agent_engrams_dir("agent_a"))
    stale_staging = engrams_dir / ".staging_old123"
    stale_rollback = engrams_dir / ".rollback_old456"
    fresh_staging = engrams_dir / ".staging_fresh789"
    for d in (stale_staging, stale_rollback, fresh_staging):
        d.mkdir(parents=True, exist_ok=True)
        (d / "dummy.txt").write_text("x", encoding="utf-8")

    old_ts = time.time() - (26 * 3600)
    os.utime(stale_staging, (old_ts, old_ts))
    os.utime(stale_rollback, (old_ts, old_ts))

    reaped = mgr.reap_stale_artifacts(max_age_hours=24.0)
    assert reaped == 2
    assert not stale_staging.exists()
    assert not stale_rollback.exists()
    assert fresh_staging.exists()


# ---------------------------------------------------------------------------
# 7. Copy-on-Write Forking, Upstream Drift Detection & Commons Export
# ---------------------------------------------------------------------------

def test_fork_to_agent_upstream_drift_and_export_to_commons(isolated_env):
    builtin_dir = isolated_env["builtin_dir"]
    mgr: EngramManager = isolated_env["manager"]

    # Seed Tier 0 Engram v1.0.0
    t0_dir = _create_engram_source(
        builtin_dir,
        "empathy_lens",
        version="1.0.0",
        trust_tier="official",
        system_protected=False,
        module_code='class SampleOrgan:\n    tag = "tier0_v1"\n',
    )

    # Fork into agent_a Tier 2
    forked = mgr.fork_to_agent("empathy_lens", "agent_a", actor="agent")
    assert forked.engram_id == "empathy_lens"
    assert forked.tier == EngramTier.AGENT_PRIVATE
    assert forked.trust_tier == "agent_private"
    assert forked.forked_from_version == "1.0.0"
    assert forked.forked_from_tier == "system"

    # Initially zero upstream drift
    assert mgr.check_upstream_drift("agent_a") == []

    # Simulate upstream Tier 0 upgrade to v1.2.0
    t0_manifest_path = t0_dir / "manifest.json"
    t0_manifest = json.loads(t0_manifest_path.read_text(encoding="utf-8"))
    t0_manifest["version"] = "1.2.0"
    t0_manifest_path.write_text(json.dumps(t0_manifest, indent=2), encoding="utf-8")

    drift_reports = mgr.check_upstream_drift("agent_a")
    assert len(drift_reports) == 1
    rep = drift_reports[0]
    assert rep.engram_id == "empathy_lens"
    assert rep.forked_from_version == "1.0.0"
    assert rep.upstream_version == "1.2.0"
    assert rep.upstream_tier == EngramTier.SYSTEM
    assert rep.is_upstream_newer is True
    assert "review diff" in rep.message.lower()

    # Export to Local Peer Engram Commons: fails closed without RATIONALE.md
    with pytest.raises(OapValidationError, match="RATIONALE.md"):
        mgr.export_to_commons("empathy_lens", "agent_a")

    # Succeeds when rationale & validation report are supplied
    exported_oap = mgr.export_to_commons(
        "empathy_lens",
        "agent_a",
        rationale="# Empathy Lens Fork\nRefines S2/S3 salience weighting.\n",
        validation_report={"passed": True, "tests_run": 4},
    )
    assert os.path.isfile(exported_oap)
    assert Path(exported_oap).parent == Path(paths.get_engram_commons_dir())

    vres = verify_oap_archive(exported_oap, require_rationale=True)
    assert vres.valid is True
    assert vres.has_rationale is True
    assert "VALIDATION_REPORT.json" in vres.checksums


# ---------------------------------------------------------------------------
# 8. CLI Smoke Tests (scripts/oap_pkg.py)
# ---------------------------------------------------------------------------

def _load_oap_pkg_cli():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "oap_pkg.py"
    spec = importlib.util.spec_from_file_location("oap_pkg_cli_under_test", str(script_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_oap_pkg_cli_end_to_end_smoke(isolated_env, capsys):
    tmp_path = isolated_env["tmp_path"]
    builtin_dir = isolated_env["builtin_dir"]
    cli = _load_oap_pkg_cli()

    work_dir = tmp_path / "cli_work"
    work_dir.mkdir()

    # 1. init
    rc = cli.main(["init", "cli_organ", "--dest", str(work_dir), "--version", "0.2.0"])
    assert rc == 0
    engram_dir = work_dir / "cli_organ"
    assert (engram_dir / "manifest.json").is_file()
    assert (engram_dir / "engram" / "main.py").is_file()

    # 2. validate directory
    assert cli.main(["validate", str(engram_dir), "--require-rationale"]) == 0

    # 3. pack
    oap_path = work_dir / "cli_organ-0.2.0.oap"
    assert cli.main(["pack", str(engram_dir), "-o", str(oap_path), "--require-rationale"]) == 0
    assert oap_path.is_file()

    # 4. validate .oap
    assert cli.main(["validate", str(oap_path), "--require-rationale"]) == 0

    # 5. inspect --json
    capsys.readouterr()
    assert cli.main(["inspect", str(oap_path), "--json"]) == 0
    out = capsys.readouterr().out
    inspected = json.loads(out)
    assert inspected["valid"] is True
    assert inspected["engram_id"] == "cli_organ"
    assert inspected["version"] == "0.2.0"

    # 6. install to Tier 1 + opt-in for agent_cli
    assert cli.main([
        "install",
        str(oap_path),
        "--tier", "1",
        "--enable-for", "agent_cli",
        "--builtin-dir", str(builtin_dir),
    ]) == 0

    mgr = EngramManager(builtin_dir=str(builtin_dir), auto_reap=False)
    resolved = mgr.resolve_for_agent("agent_cli")
    assert resolved["cli_organ"].tier == EngramTier.HOST_SHARED

    # 7. fork-to-agent from Tier 1 into Tier 2
    assert cli.main([
        "fork-to-agent",
        "cli_organ",
        "--agent-id", "agent_cli",
        "--builtin-dir", str(builtin_dir),
    ]) == 0

    resolved_after = mgr.resolve_for_agent("agent_cli")
    assert resolved_after["cli_organ"].tier == EngramTier.AGENT_PRIVATE
    assert resolved_after["cli_organ"].forked_from_version == "0.2.0"

    # 8. Subprocess smoke check invoking scripts/oap_pkg.py directly
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "oap_pkg.py"
    env = dict(os.environ)
    env["XDG_DATA_HOME"] = str(isolated_env["xdg_data"])
    proc = subprocess.run(
        [sys.executable, str(script_path), "inspect", str(oap_path), "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    sub_info = json.loads(proc.stdout)
    assert sub_info["valid"] is True
    assert sub_info["engram_id"] == "cli_organ"


def test_engram_manager_prunes_stale_web_search_state(isolated_env, tmp_path):
    """load_agent_state and load_host_state prune legacy merged 'web_search' IDs cleanly."""
    builtin_dir = tmp_path / "engrams"
    builtin_dir.mkdir()
    mgr = EngramManager(builtin_dir=str(builtin_dir), auto_reap=False)

    agent_state_path = mgr._state_file_for_tier(EngramTier.AGENT_PRIVATE, "agent_prune")
    os.makedirs(os.path.dirname(agent_state_path), exist_ok=True)
    with open(agent_state_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "tier1_opt_in": ["web_search", "browser"],
                "disabled_engrams": ["web_search", "email"],
                "quarantined": {"web_search": {"reason": "old"}, "email": {"reason": "other"}},
                "consecutive_faults": {"web_search": 3, "email": 1},
                "installed": {"web_search": {"version": "0.1.0"}, "custom": {"version": "1.0.0"}},
            },
            fh,
        )

    agent_state = mgr.load_agent_state("agent_prune")
    assert "web_search" not in agent_state["tier1_opt_in"]
    assert agent_state["tier1_opt_in"] == ["browser"]
    assert "web_search" not in agent_state["disabled_engrams"]
    assert agent_state["disabled_engrams"] == ["email"]
    assert "web_search" not in agent_state["quarantined"]
    assert "email" in agent_state["quarantined"]
    assert "web_search" not in agent_state["consecutive_faults"]
    assert agent_state["consecutive_faults"] == {"email": 1}
    assert "web_search" not in agent_state["installed"]
    assert "custom" in agent_state["installed"]

    host_state_path = mgr._state_file_for_tier(EngramTier.HOST_SHARED)
    os.makedirs(os.path.dirname(host_state_path), exist_ok=True)
    with open(host_state_path, "w", encoding="utf-8") as fh:
        json.dump(
            {"installed": {"web_search": {"version": "0.1.0"}, "browser": {"version": "0.4.2"}}},
            fh,
        )

    host_state = mgr.load_host_state()
    assert "web_search" not in host_state["installed"]
    assert "browser" in host_state["installed"]
