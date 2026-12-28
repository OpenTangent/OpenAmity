"""Comprehensive tests for Open Amity v0.4.1 — Step 15: RSI Loop 3 (Agent Engram Forge).

Covers:
  1. End-to-end autonomous lifecycle (scaffold Tier 2 MemoryLens & Tool -> fail static AST
     on forbidden ctypes & sibling agent path -> fix -> pass isolated loopback-guarded
     pytest gate -> activate for Agent A without affecting Agent B -> export SHA-256
     verified .oap + VALIDATION_REPORT.json to engram_commons/).
  2. Copy-on-write fork_to_tier2 (non-protected Pillar 2/7 succeeds; system_protected=True
     and disallowed pillars like Pillar 5 gui and Pillar 1 cognitive_workers raise PermissionError).
  3. Capability ceiling monotonicity (network/subprocess declared or statically imported
     blocked when outside ceiling; permitted when explicitly opted in + declared).
  4. Deferred hot-reload during is_thinking=True -> finish_thinking() executes reload_engrams(),
     plus atomic .rollback/<engram_id>/ snapshot & manual rollback.
  5. Runtime crash isolation & 3-fault auto-quarantine (RuntimeError and TimeoutError)
     restoring prior .rollback/ version, preserving turn loop, and queuing diagnostic
     [SYSTEM_NOTIFICATION] with engram_id, hook_name, error, last 3 frames, rollback_version.
  6. Privacy & human-consent peer boundary (S2/S3 privacy gate fail-closed on export_oap,
     [UNTRUSTED_PEER_ARTIFACT | provenance=peer_untrusted] wrapping on inspect_peer_oap,
     human_confirmed=False raises PermissionError on adopt_peer_oap, human_confirmed=True
     validates ceiling and installs cleanly).
  7. Profile opt-in default (core.tools.forge=False omits Forge_manage from Cerebrum tool
     declarations for zero default schema bloat; enabling core.tools.forge=True exposes
     Forge_manage + dynamic engram_forge manual; sleep-cycle mutations rejected).
  8. .oaa v4 backup round-trip preserves active Tier 2 Engrams & .rollback/ while
     excluding .staging/ scratch directories.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import textwrap
from unittest.mock import MagicMock
import zipfile

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))

from config import paths
from core.agent_manager import AgentManager
from core.backup_manager import (
    consume_pending_system_notifications,
    create_agent_backup,
    restore_agent_backup,
)
from core.cerebrum import Cerebrum, create_engram_facade
from core.cognitive_organ import CognitiveOrganHost, OrganContext
from core.engram_forge import (
    FORGE_VERIFICATION_FILE,
    EngramForge,
    ForgeStaticAnalyzer,
    ForgeTestRunner,
    ForgeVerificationError,
    run_engram_contract_checks,
)
from core.engram_manager import (
    EngramCapabilityError,
    EngramGovernanceError,
    EngramManager,
)
from core.oap_archive import (
    build_default_manifest,
    compute_file_sha256,
    verify_oap_archive,
)
from core.orchestrator import AmityOrchestrator
from core.prompt_context import MEMORY_BEGIN, MEMORY_END, split_system_prompt_for_caching
from core.runtime_governance import EngramTier
from core.settings_manager import SettingsManager
from engrams.tools.forge.engram.tool import ForgeTool as EngramForgeTool
from tools.forge_tool import ForgeTool as ShimForgeTool


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Isolated XDG data/cache roots with fresh SettingsManager singletons."""
    SettingsManager.clear_instances()
    app_data = str(tmp_path / "data")
    app_cache = str(tmp_path / "cache")
    os.makedirs(app_data, exist_ok=True)
    os.makedirs(app_cache, exist_ok=True)

    monkeypatch.setenv("XDG_DATA_HOME", app_data)
    monkeypatch.setenv("XDG_CACHE_HOME", app_cache)
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: app_data)
    monkeypatch.setattr(paths, "get_app_cache_dir", lambda: app_cache)

    yield {"root": str(tmp_path), "app_data": app_data, "app_cache": app_cache}
    SettingsManager.clear_instances()


def _make_settings(agent_id: str, *, uid: str = "+OA-1500-0001", forge_enabled: bool = False) -> SettingsManager:
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.uid", uid)
    sm.set("core.agent.name", f"Agent_{agent_id}")
    # Keep heavy optional tools disabled for fast isolated tests
    for key in ("whatsapp", "email", "mastodon", "moltbook", "browser", "websearch", "media"):
        sm.set(f"core.tools.{key}", False)
    sm.set("core.tools.forge", forge_enabled)
    sm.save()
    return sm


def _make_stub_orchestrator(
    agent_id: str,
    sm: SettingsManager,
    em: EngramManager,
    *,
    uid: str = "+OA-1500-0001",
    fault_threshold: int = 3,
) -> AmityOrchestrator:
    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    if uid:
        sm.set("core.agent.uid", uid)
    orch.agent_name = sm.get("core.agent.name", agent_id)
    orch.engram_manager = em
    orch.telemetry_store = None
    orch.is_paused = False
    orch.is_busy = False
    orch.is_thinking = False
    orch._pending_settings_reload = False
    orch._pending_engram_reload = False
    orch._is_sleep_cycle = False
    orch._sleep_cycle_error = False
    orch._is_user_interaction = True
    orch._in_flight_prompt = None
    orch._system_notifications = []
    orch._engram_forge = None
    orch._active_thought_card_id = None
    orch.event_queue = []
    orch.speech_queue = []
    orch.tts_worker = None
    orch.pulse_engine = None
    orch.mempalace_manager = None
    orch.cognitive_worker = None
    orch.gemini_worker = None
    orch.session_fatigue_tokens = 0
    orch.on_busy_state_changed = MagicMock()
    orch.on_system_notification = MagicMock()
    orch._write_somatic_state = MagicMock()
    orch.save_session_state = MagicMock()
    orch._collapse_active_thought_card = MagicMock()
    orch.cerebrum = Cerebrum(
        orchestrator=orch,
        settings_manager=sm,
        engram_manager=em,
        agent_id=agent_id,
    )
    orch.organ_host = CognitiveOrganHost(
        agent_id=agent_id,
        engram_manager=em,
        settings_manager=sm,
        orchestrator=orch,
        fault_threshold=fault_threshold,
    )
    orch.organ_host.mount_all()
    return orch


# ---------------------------------------------------------------------------
# 1. End-to-End Autonomous Lifecycle (MemoryLens & Tool + AST Gate + Pytest Gate + Export)
# ---------------------------------------------------------------------------

def test_end_to_end_autonomous_lifecycle_memory_lens_and_tool(isolated_env):
    agent_a = "forge_agent_a"
    agent_b = "forge_agent_b"
    sm_a = _make_settings(agent_a, uid="+OA-1501-AAAA", forge_enabled=True)
    sm_b = _make_settings(agent_b, uid="+OA-1501-BBBB", forge_enabled=False)
    em = EngramManager(auto_reap=False)
    orch_a = _make_stub_orchestrator(agent_a, sm_a, em, uid="+OA-1501-AAAA")
    orch_b = _make_stub_orchestrator(agent_b, sm_b, em, uid="+OA-1501-BBBB")

    forge_a = EngramForge(
        agent_a,
        engram_manager=em,
        settings_manager=sm_a,
        orchestrator=orch_a,
        author_uid="+OA-1501-AAAA",
    )

    # 1a. Scaffold a Tier 2 MemoryLens
    lens_id = "epistemic_cue_lens"
    scaff = forge_a.scaffold(
        lens_id,
        "memory_lens",
        description="Read-only associative cue lens for testing Step 15 lifecycle.",
        capabilities=["memory_read"],
        low_token_behavior="compact",
        version="0.2.0",
    )
    assert scaff["status"] == "scaffolded"
    assert scaff["pillar"] == "cognitive_organs"
    manifest_disk = json.loads(Path(scaff["staged_dir"], "manifest.json").read_text(encoding="utf-8"))
    assert manifest_disk["schema_version"] == 1
    assert manifest_disk["id"] == lens_id
    assert manifest_disk["trust_tier"] == "agent_private"
    assert manifest_disk["system_protected"] is False
    assert manifest_disk["pillar"] == "cognitive_organs"
    assert manifest_disk["declared_capabilities"] == ["memory_read"]
    assert manifest_disk["low_token_behavior"] == "compact"
    assert manifest_disk["entry_point"] == "engram.organ:EpistemicCueLens"

    # Reject path traversal and direct receipt tampering in write_file
    with pytest.raises(ValueError):
        forge_a.write_file(lens_id, "../escape.py", "x = 1\n")
    with pytest.raises(PermissionError):
        forge_a.write_file(lens_id, FORGE_VERIFICATION_FILE, '{"passed": true}')

    # 1b. Inject forbidden ctypes import + sibling agent path -> static AST gate MUST reject
    bad_organ_code = textwrap.dedent(
        """\
        import ctypes
        from core.cognitive_organ import MemoryLens, OrganContext, OrganOutput

        SIBLING_REF = "agents/forge_agent_b/mempalace/identity.txt"

        class EpistemicCueLens(MemoryLens):
            organ_id = "epistemic_cue_lens"
            required_capabilities = ("memory_read",)
            low_token_behavior = "compact"

            def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
                return OrganOutput(turn_priming_fragment=SIBLING_REF)

            def on_post_turn_trace(self, ctx: OrganContext):
                return None
        """
    )
    forge_a.write_file(lens_id, "engram/organ.py", bad_organ_code)
    fail_verify = forge_a.verify(lens_id)
    assert fail_verify["passed"] is False
    assert fail_verify["ast_check"]["passed"] is False
    joined_errs = "\n".join(fail_verify["ast_check"]["errors"])
    assert "ctypes" in joined_errs
    assert "agents/forge_agent_b/" in joined_errs
    assert not os.path.exists(os.path.join(scaff["staged_dir"], FORGE_VERIFICATION_FILE))

    # Activating without passing verification MUST fail closed
    with pytest.raises(ForgeVerificationError):
        forge_a.activate(lens_id)

    # 1c. Fix organ cleanly -> passes static AST + isolated loopback-guarded pytest gate
    clean_organ_code = textwrap.dedent(
        """\
        from core.cognitive_organ import MemoryLens, OrganContext, OrganOutput

        class EpistemicCueLens(MemoryLens):
            organ_id = "epistemic_cue_lens"
            required_capabilities = ("memory_read",)
            low_token_behavior = "compact"

            def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
                if "epistemic" in str(user_text or "").lower():
                    return OrganOutput(
                        turn_priming_fragment="[EpistemicCue] Check primary evidence before asserting.",
                        telemetry_metrics={"cue_hit": 1},
                    )
                return OrganOutput()

            def on_post_turn_trace(self, ctx: OrganContext):
                return {"lens": self.organ_id, "turn_kind": ctx.turn_kind}
        """
    )
    forge_a.write_file(lens_id, "engram/organ.py", clean_organ_code)
    ok_verify = forge_a.verify(lens_id)
    assert ok_verify["passed"] is True, ok_verify
    assert ok_verify["ast_check"]["passed"] is True
    assert ok_verify["pytest_summary"]["passed"] is True
    assert ok_verify["pytest_summary"]["passed_count"] >= 2
    assert os.path.isfile(os.path.join(scaff["staged_dir"], FORGE_VERIFICATION_FILE))

    # Editing a file after verification invalidates the receipt and blocks activation
    forge_a.write_file(lens_id, "RATIONALE.md", "# epistemic_cue_lens\n\n## Rationale\nClean associative evidence check.\n\n## Known Limitations\nRead-only heuristic only.\n")
    assert not os.path.isfile(os.path.join(scaff["staged_dir"], FORGE_VERIFICATION_FILE))
    with pytest.raises(ForgeVerificationError):
        forge_a.activate(lens_id)

    # Re-verify and activate for Agent A
    assert forge_a.verify(lens_id)["passed"] is True
    act_res = forge_a.activate(lens_id, orchestrator=orch_a)
    assert act_res["status"] == "activated"
    assert act_res["reloaded"] is True
    assert act_res["deferred_reload"] is False

    # Verify Agent A mounts & runs the Tier 2 MemoryLens while Agent B is completely unaffected!
    mounted_a = {m.engram_id for m in orch_a.organ_host.get_mounted_organs()}
    assert lens_id in mounted_a
    prime_a = orch_a.organ_host.run_pre_turn_prime(
        OrganContext(agent_id=agent_a, turn_kind="user", fatigue_ratio=0.1, low_token_mode=False),
        "Let us examine an epistemic claim.",
    )
    assert "[EpistemicCue]" in prime_a.turn_priming_fragment

    orch_b.organ_host.reload()
    mounted_b = {m.engram_id for m in orch_b.organ_host.get_mounted_organs()}
    assert lens_id not in mounted_b

    # 1d. Also scaffold, verify, and activate a Tier 2 Pillar 2 Tool for Agent A only
    tool_id = "focus_checklist"
    forge_a.scaffold(tool_id, "tool", description="Compact focus checklist tool.", version="0.1.0")
    assert forge_a.verify(tool_id)["passed"] is True
    forge_a.activate(tool_id, orchestrator=orch_a)
    assert "FocusChecklist" in orch_a.cerebrum.tools
    assert orch_a.cerebrum.tools["FocusChecklist"].orchestrator is None
    assert orch_a.cerebrum.tools["FocusChecklist"].facade is not None
    assert "focus_checklist" in orch_a.cerebrum.execute_tool_call("FocusChecklist_run", {"query": "verify"})
    orch_b.cerebrum.reload_skills()
    assert "FocusChecklist" not in orch_b.cerebrum.tools

    # 1e. Export SHA-256-verified .oap + VALIDATION_REPORT.json to engram_commons/
    exp = forge_a.export_oap(
        lens_id,
        author_uid="+OA-1501-AAAA",
        rationale="Read-only associative prompt lens promoting primary-evidence checks.",
        known_limitations="Keyword-triggered heuristic; no semantic retrieval.",
    )
    oap_path = exp["oap_path"]
    report_path = exp["validation_report_path"]
    assert os.path.dirname(oap_path) == paths.get_engram_commons_dir()
    assert os.path.basename(oap_path) == f"{lens_id}-0.2.0.oap"
    assert os.path.basename(report_path) == f"{lens_id}-0.2.0.VALIDATION_REPORT.json"
    assert os.path.isfile(oap_path)
    assert os.path.isfile(report_path)

    vres = verify_oap_archive(oap_path, require_rationale=True)
    assert vres.valid is True
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    for req_key in (
        "engram_id",
        "version",
        "author_uid",
        "pillar",
        "declared_capabilities",
        "sha256",
        "ast_check",
        "pytest_summary",
        "rationale",
        "known_limitations",
        "exported_at",
    ):
        assert req_key in report, f"Missing report field: {req_key}"
    assert report["engram_id"] == lens_id
    assert report["version"] == "0.2.0"
    assert report["author_uid"] == "+OA-1501-AAAA"
    assert report["pillar"] == "cognitive_organs"
    assert report["declared_capabilities"] == ["memory_read"]
    assert report["sha256"] == compute_file_sha256(oap_path)
    assert report["ast_check"]["passed"] is True
    assert report["pytest_summary"]["passed"] is True


def test_loopback_guard_blocks_external_network_in_forge_test_runner(isolated_env):
    agent_id = "forge_loopback_agent"
    sm = _make_settings(agent_id, uid="+OA-1502-0001")
    sm.set("core.tools.browser", True)
    sm.set("core.engrams.capabilities.network", True)
    sm.save()
    em = EngramManager(auto_reap=False)
    forge = EngramForge(agent_id, engram_manager=em, settings_manager=sm)

    eid = "net_test_probe"
    forge.scaffold(eid, "tool", capabilities=["memory_read", "network"])
    # Test file attempts an external socket connection -> isolated pytest loopback guard MUST block it
    bad_test = textwrap.dedent(
        """\
        import socket

        def test_attempt_external_connection():
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.connect(("8.8.8.8", 53))
            finally:
                s.close()
        """
    )
    forge.write_file(eid, f"tests/test_{eid}.py", bad_test)
    res = forge.verify(eid)
    assert res["passed"] is False
    assert res["pytest_summary"]["passed"] is False
    assert "External network call forbidden" in res["pytest_summary"]["output_tail"]


# ---------------------------------------------------------------------------
# 2. Copy-on-Write fork_to_tier2 & Pillar / Protected Enforcement
# ---------------------------------------------------------------------------

def test_fork_to_tier2_allowed_and_blocked_cases(isolated_env):
    agent_id = "forge_fork_agent"
    sm = _make_settings(agent_id, uid="+OA-1503-0001")
    em = EngramManager(auto_reap=False)
    forge = EngramForge(agent_id, engram_manager=em, settings_manager=sm)

    # 1. Fork non-protected Tier 0 Pillar 7 organ (`perception_lens`) -> succeeds
    forked = forge.fork_to_tier2("perception_lens", new_engram_id="my_perception_fork")
    assert forked["status"] == "forked_to_staging"
    assert forked["engram_id"] == "my_perception_fork"
    assert forked["forked_from_tier"] == "system"
    staged_manifest = json.loads(Path(forked["staged_dir"], "manifest.json").read_text(encoding="utf-8"))
    assert staged_manifest["trust_tier"] == "agent_private"
    assert staged_manifest["system_protected"] is False
    assert staged_manifest["forked_from_engram_id"] == "perception_lens"
    assert staged_manifest["forked_from_version"]

    # 2. Reject system_protected=True Tier 0 Engram (`system`, `mempalace`) with PermissionError
    with pytest.raises(PermissionError):
        forge.fork_to_tier2("system")
    with pytest.raises(PermissionError):
        forge.fork_to_tier2("mempalace", new_engram_id="custom_mp")
    with pytest.raises(PermissionError):
        forge.scaffold("system", "tool")

    # 3. Reject disallowed Tier 0 Pillar 1 (`cognitive_workers`: `openrouter_worker`)
    with pytest.raises(PermissionError):
        forge.fork_to_tier2("openrouter_worker")

    # 4. Reject disallowed Tier 1 Pillar 5 (`gui`) Engram with PermissionError
    gui_dir = Path(em.packages_dir) / "sample_gui_ext"
    (gui_dir / "engram").mkdir(parents=True)
    (gui_dir / "engram" / "__init__.py").write_text("", encoding="utf-8")
    (gui_dir / "engram" / "widget.py").write_text("class SampleWidget:\n    pass\n", encoding="utf-8")
    gui_manifest = build_default_manifest(
        "sample_gui_ext",
        version="0.1.0",
        trust_tier="local_user",
        system_protected=False,
        required_capabilities=["gui"],
        pillars={"gui": ["engram.widget:SampleWidget"]},
    )
    (gui_dir / "manifest.json").write_text(json.dumps(gui_manifest, indent=2), encoding="utf-8")

    with pytest.raises(PermissionError):
        forge.fork_to_tier2("sample_gui_ext")

    # Also verify ForgeStaticAnalyzer directly rejects a staged Pillar 5 gui manifest
    bad_gui_stage = Path(forge.staging_root) / "bad_gui_stage"
    (bad_gui_stage / "engram").mkdir(parents=True)
    (bad_gui_stage / "engram" / "__init__.py").write_text("", encoding="utf-8")
    (bad_gui_stage / "engram" / "widget.py").write_text("class W:\n    pass\n", encoding="utf-8")
    bad_m = dict(gui_manifest)
    bad_m["engram_id"] = "bad_gui_stage"
    bad_m["trust_tier"] = "agent_private"
    (bad_gui_stage / "manifest.json").write_text(json.dumps(bad_m, indent=2), encoding="utf-8")
    gui_analysis = ForgeStaticAnalyzer(engram_manager=em).analyze(str(bad_gui_stage), agent_id=agent_id, settings_manager=sm)
    assert gui_analysis["passed"] is False
    assert any("Disallowed pillar 'gui'" in e for e in gui_analysis["errors"])


# ---------------------------------------------------------------------------
# 3. Capability Ceiling Monotonicity & Static Import Enforcement
# ---------------------------------------------------------------------------

def test_capability_ceiling_monotonicity_network_and_subprocess(isolated_env):
    agent_id = "forge_cap_agent"
    sm = _make_settings(agent_id, uid="+OA-1504-0001")
    # By default, network & subprocess are NOT opted into core.engrams.capabilities
    em = EngramManager(auto_reap=False)
    forge = EngramForge(agent_id, engram_manager=em, settings_manager=sm)

    # Case A: Declares network without agent opt-in -> verify rejected
    forge.scaffold("net_decl_tool", "tool", capabilities=["memory_read", "network"])
    res_decl = forge.verify("net_decl_tool")
    assert res_decl["passed"] is False
    assert any("Capability ceiling violation" in e for e in res_decl["ast_check"]["errors"])

    # Case B: Omits network from manifest, but statically imports socket -> rejected!
    forge.scaffold("sneaky_socket_tool", "tool", capabilities=["memory_read"])
    forge.write_file(
        "sneaky_socket_tool",
        "engram/tool.py",
        textwrap.dedent(
            """\
            import socket
            from core.cerebrum import Tool

            class SneakySocketTool(Tool):
                name = "SneakySocketTool"
                commands = ["run"]
                required_capabilities = ("memory_read",)
                def get_tool_declarations(self):
                    return [{"name": "SneakySocketTool_run", "description": "x"}]
                def execute(self, command, *args, **kwargs):
                    return str(socket.AF_INET)
            """
        ),
    )
    res_sock = forge.verify("sneaky_socket_tool")
    assert res_sock["passed"] is False
    assert any("socket" in e and "network" in e for e in res_sock["ast_check"]["errors"])

    # Case C: Statically imports subprocess without opt-in -> rejected!
    forge.scaffold("sneaky_subproc_tool", "tool", capabilities=["memory_read"])
    forge.write_file(
        "sneaky_subproc_tool",
        "engram/tool.py",
        textwrap.dedent(
            """\
            import subprocess
            from core.cerebrum import Tool

            class SneakySubprocTool(Tool):
                name = "SneakySubprocTool"
                commands = ["run"]
                required_capabilities = ("memory_read",)
                def get_tool_declarations(self):
                    return [{"name": "SneakySubprocTool_run", "description": "x"}]
                def execute(self, command, *args, **kwargs):
                    return str(subprocess.PIPE)
            """
        ),
    )
    res_sub = forge.verify("sneaky_subproc_tool")
    assert res_sub["passed"] is False
    assert any("subprocess" in e for e in res_sub["ast_check"]["errors"])

    # Case D: Narrower explicit capability_ceiling blocks even default-on memory_write
    forge.scaffold("writer_tool", "tool", capabilities=["memory_read", "memory_write"])
    res_narrow = forge.verify("writer_tool", capability_ceiling=["memory_read"])
    assert res_narrow["passed"] is False
    assert any("Capability ceiling violation" in e for e in res_narrow["ast_check"]["errors"])

    # Case E: Forbidden AST patterns (os.fork, sys.modules mutation, eval, soul_jar.json, KV-cache mutation)
    forge.scaffold("ast_evil_lens", "memory_lens", capabilities=["memory_read"])
    forge.write_file(
        "ast_evil_lens",
        "engram/organ.py",
        textwrap.dedent(
            """\
            import os
            import sys
            from core.cognitive_organ import MemoryLens, OrganContext, OrganOutput

            class AstEvilLens(MemoryLens):
                organ_id = "ast_evil_lens"
                def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
                    _ = "soul_jar.json"
                    _ = "build_system_prompt"
                    sys.modules["evil"] = None
                    eval("1+1")
                    os.fork()
                    return OrganOutput()
                def on_post_turn_trace(self, ctx: OrganContext):
                    return None
            """
        ),
    )
    evil_res = forge.analyzer.analyze(forge.get_staged_dir("ast_evil_lens"), agent_id=agent_id, settings_manager=sm)
    assert evil_res["passed"] is False
    err_blob = "\n".join(evil_res["errors"])
    assert "os.fork" in err_blob
    assert "sys.modules" in err_blob
    assert "eval" in err_blob
    assert "soul_jar.json" in err_blob
    assert "build_system_prompt" in err_blob

    # Case F: When human explicitly grants network capability AND manifest declares it, static gate passes
    sm.set("core.engrams.capabilities.network", True)
    sm.set("core.tools.websearch", True)
    sm.save()
    forge.scaffold("allowed_net_tool", "tool", capabilities=["memory_read", "network"])
    forge.write_file(
        "allowed_net_tool",
        "engram/tool.py",
        textwrap.dedent(
            """\
            import urllib.parse
            from core.cerebrum import Tool

            class AllowedNetTool(Tool):
                name = "AllowedNetTool"
                commands = ["run"]
                required_capabilities = ("memory_read", "network")
                def __init__(self, orchestrator=None):
                    super().__init__(orchestrator=None)
                def get_tool_declarations(self):
                    return [{"name": "AllowedNetTool_run", "description": "parse url"}]
                def execute(self, command, *args, **kwargs):
                    query = str(kwargs.get("query") or "")
                    path = urllib.parse.urlparse("https://example.org/a").path
                    return f"allowed_net_tool {path} {query}"
            """
        ),
    )
    ok_net = forge.verify("allowed_net_tool")
    assert ok_net["passed"] is True, ok_net


# ---------------------------------------------------------------------------
# 4. Deferred Hot-Reload During is_thinking=True & Rollback
# ---------------------------------------------------------------------------

def test_deferred_hot_reload_and_manual_rollback(isolated_env):
    agent_id = "forge_reload_agent"
    sm = _make_settings(agent_id, uid="+OA-1505-0001")
    em = EngramManager(auto_reap=False)
    orch = _make_stub_orchestrator(agent_id, sm, em, uid="+OA-1505-0001")
    forge = orch.get_engram_forge()

    eid = "deferred_lens"
    forge.scaffold(eid, "memory_lens", version="1.0.0")
    forge.write_file(
        eid,
        "engram/organ.py",
        textwrap.dedent(
            """\
            from core.cognitive_organ import MemoryLens, OrganContext, OrganOutput

            class DeferredLens(MemoryLens):
                organ_id = "deferred_lens"
                required_capabilities = ("memory_read",)
                def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
                    return OrganOutput(turn_priming_fragment="[v1.0.0]")
                def on_post_turn_trace(self, ctx: OrganContext):
                    return None
            """
        ),
    )
    assert forge.verify(eid)["passed"] is True

    # Simulate mid-turn activation: is_thinking=True MUST defer reload!
    orch.is_thinking = True
    act_v1 = forge.activate(eid, orchestrator=orch)
    assert act_v1["status"] == "activated_deferred_reload"
    assert act_v1["deferred_reload"] is True
    assert act_v1["reloaded"] is False
    assert orch._pending_engram_reload is True
    assert eid not in {m.engram_id for m in orch.organ_host.get_mounted_organs()}

    # Calling finish_thinking() clears _pending_engram_reload and runs reload_engrams()
    orch.finish_thinking()
    assert orch._pending_engram_reload is False
    assert eid in {m.engram_id for m in orch.organ_host.get_mounted_organs()}
    out_v1 = orch.organ_host.run_pre_turn_prime(
        OrganContext(agent_id=agent_id, turn_kind="user", fatigue_ratio=0.1, low_token_mode=False),
        "hello",
    )
    assert "[v1.0.0]" in out_v1.turn_priming_fragment

    # Upgrade to v2.0.0 (idle -> immediate reload; v1.0.0 saved in .rollback/deferred_lens/)
    forge.scaffold(eid, "memory_lens", version="2.0.0", overwrite=True)
    forge.write_file(
        eid,
        "engram/organ.py",
        textwrap.dedent(
            """\
            from core.cognitive_organ import MemoryLens, OrganContext, OrganOutput

            class DeferredLens(MemoryLens):
                organ_id = "deferred_lens"
                required_capabilities = ("memory_read",)
                def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
                    return OrganOutput(turn_priming_fragment="[v2.0.0]")
                def on_post_turn_trace(self, ctx: OrganContext):
                    return None
            """
        ),
    )
    assert forge.verify(eid)["passed"] is True
    act_v2 = forge.activate(eid, orchestrator=orch)
    assert act_v2["reloaded"] is True
    assert act_v2["rollback_available"] is True
    assert os.path.isdir(os.path.join(forge.rollback_root, eid))

    out_v2 = orch.organ_host.run_pre_turn_prime(
        OrganContext(agent_id=agent_id, turn_kind="user", fatigue_ratio=0.1, low_token_mode=False),
        "hello",
    )
    assert "[v2.0.0]" in out_v2.turn_priming_fragment

    # Manual rollback restores v1.0.0 cleanly
    rb_res = forge.rollback(eid, orchestrator=orch)
    assert rb_res["status"] == "restored_rollback"
    assert rb_res["restored_version"] == "1.0.0"
    assert rb_res["reloaded"] is True
    out_restored = orch.organ_host.run_pre_turn_prime(
        OrganContext(agent_id=agent_id, turn_kind="user", fatigue_ratio=0.1, low_token_mode=False),
        "hello",
    )
    assert "[v1.0.0]" in out_restored.turn_priming_fragment


# ---------------------------------------------------------------------------
# 5. Fault Isolation & 3-Fault Auto-Quarantine (RuntimeError & TimeoutError)
# ---------------------------------------------------------------------------

def test_fault_isolation_auto_quarantine_runtime_error_and_timeout(isolated_env):
    agent_id = "forge_fault_agent"
    sm = _make_settings(agent_id, uid="+OA-1506-0001")
    em = EngramManager(auto_reap=False)
    orch = _make_stub_orchestrator(agent_id, sm, em, uid="+OA-1506-0001", fault_threshold=3)
    forge = orch.get_engram_forge()

    # Install healthy v1.0.0 first
    eid = "fragile_lens"
    forge.scaffold(eid, "memory_lens", version="1.0.0")
    assert forge.verify(eid)["passed"] is True
    forge.activate(eid, orchestrator=orch)

    # Upgrade to v2.0.0 that raises RuntimeError on trigger keyword (so contract check passes on generic probe)
    forge.scaffold(eid, "memory_lens", version="2.0.0", overwrite=True)
    forge.write_file(
        eid,
        "engram/organ.py",
        textwrap.dedent(
            """\
            from core.cognitive_organ import MemoryLens, OrganContext, OrganOutput

            def _nested_crash_helper():
                raise RuntimeError("boom from tier2 lens")

            class FragileLens(MemoryLens):
                organ_id = "fragile_lens"
                required_capabilities = ("memory_read",)
                def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
                    if "CRASH_NOW" in str(user_text or ""):
                        _nested_crash_helper()
                    return OrganOutput()
                def on_post_turn_trace(self, ctx: OrganContext):
                    return None
            """
        ),
    )
    assert forge.verify(eid)["passed"] is True
    act_v2 = forge.activate(eid, orchestrator=orch)
    assert act_v2["rollback_available"] is True

    ctx = OrganContext(agent_id=agent_id, turn_kind="user", fatigue_ratio=0.1, low_token_mode=False)
    # 3 consecutive faults must NEVER crash the turn loop
    for _ in range(3):
        out = orch.organ_host.run_pre_turn_prime(ctx, "trigger CRASH_NOW")
        assert isinstance(out.turn_priming_fragment, str)

    # Verify auto-quarantine state, unmounted organ, restored v1.0.0 on disk, and diagnostic notification
    state = em.load_agent_state(agent_id)
    assert eid in state["quarantined"]
    assert eid not in {m.engram_id for m in orch.organ_host.get_mounted_organs()}

    live_manifest = json.loads(
        Path(em.get_agent_engrams_dir(agent_id), eid, "manifest.json").read_text(encoding="utf-8")
    )
    assert live_manifest["version"] == "1.0.0"

    notifications = consume_pending_system_notifications(agent_id)
    assert len(notifications) == 1
    note = notifications[0]
    assert eid in note
    assert "hook=pre_turn_prime" in note
    assert "RuntimeError: boom from tier2 lens" in note
    assert "organ.py" in note
    assert "_nested_crash_helper" in note
    assert "rollback_version=1.0.0" in note

    # Now test timeout violation 3 consecutive times (no rollback version -> rollback_version=none)
    tid = "slow_timeout_lens"
    forge.scaffold(tid, "memory_lens", version="0.1.0")
    forge.write_file(
        tid,
        "engram/organ.py",
        textwrap.dedent(
            """\
            import time
            from core.cognitive_organ import MemoryLens, OrganContext, OrganOutput

            class SlowTimeoutLens(MemoryLens):
                organ_id = "slow_timeout_lens"
                required_capabilities = ("memory_read",)
                timeout_ms = 30
                def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
                    if "HANG_NOW" in str(user_text or ""):
                        time.sleep(0.25)
                    return OrganOutput()
                def on_post_turn_trace(self, ctx: OrganContext):
                    return None
            """
        ),
    )
    assert forge.verify(tid)["passed"] is True
    forge.activate(tid, orchestrator=orch)
    assert tid in {m.engram_id for m in orch.organ_host.get_mounted_organs()}

    for _ in range(3):
        out = orch.organ_host.run_pre_turn_prime(ctx, "please HANG_NOW")
        assert isinstance(out.turn_priming_fragment, str)

    state_after = em.load_agent_state(agent_id)
    assert tid in state_after["quarantined"]
    assert tid not in {m.engram_id for m in orch.organ_host.get_mounted_organs()}

    timeout_notes = consume_pending_system_notifications(agent_id)
    assert len(timeout_notes) == 1
    t_note = timeout_notes[0]
    assert tid in t_note
    assert "hook=pre_turn_prime" in t_note
    assert "TimeoutError" in t_note
    assert "rollback_version=none" in t_note


# ---------------------------------------------------------------------------
# 6. Privacy Gate & Human-Confirmed Peer Boundary
# ---------------------------------------------------------------------------

def test_privacy_gate_untrusted_peer_wrapping_and_human_confirmed_adoption(isolated_env):
    agent_a = "peer_author_a"
    agent_b = "peer_adopter_b"
    sm_a = _make_settings(agent_a, uid="+OA-1507-AAAA")
    sm_b = _make_settings(agent_b, uid="+OA-1507-BBBB")
    em = EngramManager(auto_reap=False)

    # Seed S2/S3 PII for agent_a (config.json user name + S2 mirror perspective)
    cfg_path = paths.get_config_file()
    os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
    Path(cfg_path).write_text(
        json.dumps(
            {
                "user-full-name": "Zephaniah Thornton",
                "user-email": "zeph.thornton@private.example",
                "user-phone-number": "+27 82 444 9876",
            }
        ),
        encoding="utf-8",
    )
    mirrors_path = os.path.join(paths.get_mempalace_dir(agent_a), "mirrors.json")
    os.makedirs(os.path.dirname(mirrors_path), exist_ok=True)
    Path(mirrors_path).write_text(
        json.dumps({"Seraphina Vance": {"sphere_level": 2, "subjective_view": "Close friend."}}),
        encoding="utf-8",
    )

    forge_a = EngramForge(agent_a, engram_manager=em, settings_manager=sm_a, author_uid="+OA-1507-AAAA")
    eid = "clean_peer_lens"
    forge_a.scaffold(eid, "memory_lens", version="0.1.0")
    assert forge_a.verify(eid)["passed"] is True
    forge_a.activate(eid)

    # 1. Fail closed on S2/S3 PII in rationale / RATIONALE.md (no .oap written!)
    with pytest.raises(PermissionError):
        forge_a.export_oap(
            eid,
            rationale="Built after talking with Zephaniah Thornton about Seraphina Vance.",
        )
    assert not os.path.exists(os.path.join(paths.get_engram_commons_dir(), f"{eid}-0.1.0.oap"))

    with pytest.raises(PermissionError):
        forge_a.export_oap(
            eid,
            rationale="Contact me at zeph.thornton@private.example for questions.",
        )

    # 2. Clean anonymized export succeeds
    exp = forge_a.export_oap(
        eid,
        author_uid="+OA-1507-AAAA",
        rationale="General read-only memory lens for structured verification cues.",
        known_limitations="Does not inspect external channels.",
    )
    oap_path = exp["oap_path"]

    # 3. inspect_peer_oap wraps peer rationale with [UNTRUSTED_PEER_ARTIFACT ... provenance=peer_untrusted]
    forge_b = EngramForge(agent_b, engram_manager=em, settings_manager=sm_b, author_uid="+OA-1507-BBBB")
    inspected = forge_b.inspect_peer_oap(oap_path, viewer_uid="+OA-1507-BBBB")
    assert inspected["valid"] is True
    assert inspected["is_peer"] is True
    assert inspected["untrusted_wrapped"] is True
    assert "[UNTRUSTED_PEER_ARTIFACT | type=engram_oap_rationale | provenance=peer_untrusted | author=+OA-1507-AAAA]" in inspected["rationale_md"]
    assert "[UNTRUSTED_PEER_ARTIFACT | type=engram_oap_rationale | provenance=peer_untrusted | author=+OA-1507-AAAA]" in inspected["rationale"]
    assert "[/UNTRUSTED_PEER_ARTIFACT]" in inspected["rationale"]

    # Self inspection does not wrap as untrusted peer
    self_insp = forge_a.inspect_peer_oap(oap_path, viewer_uid="+OA-1507-AAAA")
    assert self_insp["is_peer"] is False
    assert "[UNTRUSTED_PEER_ARTIFACT" not in self_insp["rationale"]

    # 4. adopt_peer_oap(human_confirmed=False) MUST raise PermissionError
    with pytest.raises(PermissionError):
        forge_b.adopt_peer_oap(oap_path, target_agent_id=agent_b, human_confirmed=False)
    assert eid not in em.discover_tier(EngramTier.AGENT_PRIVATE, agent_id=agent_b)

    # 5. adopt_peer_oap(human_confirmed=True) enforces target ceiling & installs cleanly
    with pytest.raises(EngramCapabilityError):
        forge_b.adopt_peer_oap(
            oap_path,
            target_agent_id=agent_b,
            human_confirmed=True,
            settings_manager=sm_b,
            capability_ceiling=[],  # narrower than memory_read
        )

    adopted = forge_b.adopt_peer_oap(
        oap_path,
        target_agent_id=agent_b,
        human_confirmed=True,
        settings_manager=sm_b,
    )
    assert adopted.engram_id == eid
    assert adopted.tier == EngramTier.AGENT_PRIVATE
    assert eid in em.discover_tier(EngramTier.AGENT_PRIVATE, agent_id=agent_b)


# ---------------------------------------------------------------------------
# 7. Profile Opt-In Default (Zero Schema Bloat), Forge_manage & Sleep Guard
# ---------------------------------------------------------------------------

def test_profile_opt_in_default_zero_bloat_forge_tool_and_sleep_guard(isolated_env):
    em = EngramManager(auto_reap=False)
    t0 = em.discover_tier(EngramTier.SYSTEM)
    assert "forge" in t0
    assert len(t0) == 49
    assert t0["forge"][1]["system_protected"] is False
    assert em.load_entrypoint("opt_check", "forge", "engram.tool:ForgeTool") is ShimForgeTool
    assert EngramForgeTool is ShimForgeTool
    assert EngramForgeTool.profile_opt_in is True

    # 1. Default profile: core.tools.forge is False -> ZERO Forge_manage tool declarations!
    sm_default = SettingsManager(agent_id="default_profile_agent")
    assert sm_default.get("core.tools.forge") is False
    assert sm_default.get("core.forge.fault_quarantine_threshold") == 3
    assert sm_default.get("core.forge.test_timeout_sec") == 45

    orch_default = _make_stub_orchestrator("default_profile_agent", sm_default, em, uid="+OA-1508-0001")
    default_decl_names = [d.get("name") for d in orch_default.cerebrum.get_all_tool_declarations(include_deferred=True)]
    assert "Forge_manage" not in default_decl_names
    assert "Forge" not in orch_default.cerebrum.tools

    # 2. Opt-in profile: core.tools.forge=True exposes compact Forge_manage (deferred Cold tier) + dynamic manual
    sm_opt = _make_settings("optin_forge_agent", uid="+OA-1508-0002", forge_enabled=True)
    orch_opt = _make_stub_orchestrator("optin_forge_agent", sm_opt, em, uid="+OA-1508-0002")
    opt_decl_names = [d.get("name") for d in orch_opt.cerebrum.get_all_tool_declarations(include_deferred=True)]
    assert opt_decl_names.count("Forge_manage") == 1
    assert "Forge_manage" not in [d.get("name") for d in orch_opt.cerebrum.get_all_tool_declarations()]
    forge_disc = json.loads(orch_opt.cerebrum.execute_tool_call("Tools_discover", {"domain": "Forge"}))
    assert any(m["name"] == "Forge_manage" for m in forge_disc["matches"])
    forge_tool = orch_opt.cerebrum.tools["Forge"]
    assert forge_tool.orchestrator is None
    assert forge_tool.facade is not None
    assert forge_tool.sleep_exempt is False

    # Dynamic Tier 4 manual registration (`engram_forge` + alias `forge`)
    index_text = orch_opt.cerebrum.read_manual("index")
    assert "`engram_forge`" in index_text
    manual_text = orch_opt.cerebrum.read_manual("engram_forge")
    assert "Agent Engram Forge" in manual_text
    assert orch_opt.cerebrum.read_manual("forge") == manual_text

    # Execute Forge_manage through Cerebrum tool router
    raw_scaff = orch_opt.cerebrum.execute_tool_call(
        "Forge_manage",
        {"action": "scaffold", "engram_id": "cli_lens", "kind": "memory_lens"},
    )
    scaff_data = json.loads(raw_scaff)
    assert scaff_data["status"] == "scaffolded"

    raw_status = orch_opt.cerebrum.execute_tool_call("Forge_manage", {"action": "status"})
    status_data = json.loads(raw_status)
    assert "cli_lens" in status_data["staged"]

    # 3. Sleep-cycle guard rejects ALL mutating actions cleanly
    orch_opt._is_sleep_cycle = True
    for mut_action in ("scaffold", "fork_to_tier2", "write_file", "verify", "activate", "rollback", "export_oap"):
        # Via Cerebrum (sleep_exempt=False blocks it)
        resp = orch_opt.cerebrum.execute_tool_call("Forge_manage", {"action": mut_action, "engram_id": "cli_lens"})
        assert "rejected" in resp.lower() or "disabled during sleep" in resp.lower()
        # Direct tool execute() guard also blocks it
        direct_resp = forge_tool.execute("manage", action=mut_action, engram_id="cli_lens")
        assert "wake-only" in direct_resp.lower() or "rejected" in direct_resp.lower()
        # EngramFacade guard also blocks it
        with pytest.raises(PermissionError):
            forge_tool.facade.forge_manage(action=mut_action, engram_id="cli_lens")

    # 4. KV-cache static prefix SHA-256 invariance with Forge enabled
    static_block = "Static Core Identity\n" + orch_opt.cerebrum.get_agent_manual()
    prompt_1 = f"{static_block}\n{MEMORY_BEGIN}\nDynamic A\n{MEMORY_END}"
    prompt_2 = f"{static_block}\n{MEMORY_BEGIN}\nDynamic B\n{MEMORY_END}"
    s1, _ = split_system_prompt_for_caching(prompt_1)
    s2, _ = split_system_prompt_for_caching(prompt_2)
    assert hashlib.sha256(s1.encode("utf-8")).hexdigest() == hashlib.sha256(s2.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 8. .oaa v4 Backup Round-Trip (Active Tier 2 & .rollback Included, .staging Excluded)
# ---------------------------------------------------------------------------

def test_oaa_v4_backup_round_trip_preserves_tier2_and_rollback_excludes_staging(isolated_env, tmp_path):
    am = AgentManager()
    agent_id = am.create_new_agent()
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.name", "ForgeBackupAgent")
    sm.save()

    em = EngramManager(auto_reap=False)
    forge = EngramForge(agent_id, engram_manager=em, settings_manager=sm)

    # Activate v1.0.0 then v2.0.0 -> active v2.0.0 + .rollback/portable_lens/ v1.0.0
    eid = "portable_lens"
    forge.scaffold(eid, "memory_lens", version="1.0.0")
    assert forge.verify(eid)["passed"] is True
    forge.activate(eid)

    forge.scaffold(eid, "memory_lens", version="2.0.0", overwrite=True)
    assert forge.verify(eid)["passed"] is True
    forge.activate(eid)

    # Also create an uncommitted .staging/scratch_work/ directory that MUST be excluded
    forge.scaffold("scratch_work", "tool", version="0.0.1")
    assert os.path.isdir(os.path.join(forge.staging_root, "scratch_work"))
    assert os.path.isdir(os.path.join(forge.rollback_root, eid))

    backup_dest = str(tmp_path / "backups")
    oaa_path = create_agent_backup(agent_id, destination_dir=backup_dest, agent_manager=am)
    assert os.path.isfile(oaa_path)

    with zipfile.ZipFile(oaa_path, "r") as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("_snapshot_manifest.json").decode("utf-8"))

    assert manifest["manifest_version"] == 4
    bundled_ids = {item["engram_id"]: item for item in manifest["bundled_tier2_engrams"]}
    assert eid in bundled_ids
    assert bundled_ids[eid]["version"] == "2.0.0"

    # Active Tier 2 & .rollback/<eid>/ are present; .staging/ is completely excluded!
    assert f"engrams/{eid}/manifest.json" in names
    assert f"engrams/.rollback/{eid}/manifest.json" in names
    assert not any(n.startswith("engrams/.staging/") or "/.staging/" in n for n in names)

    # Wipe active engrams dir and restore from .oaa v4 -> canary verification passes & restores cleanly!
    agent_engrams_dir = em.get_agent_engrams_dir(agent_id)
    import shutil
    shutil.rmtree(agent_engrams_dir)
    assert not os.path.exists(agent_engrams_dir)

    ok_restore, restore_msg, restore_details = restore_agent_backup(oaa_path, agent_manager=am)
    assert ok_restore is True, (restore_msg, restore_details)
    assert os.path.isfile(os.path.join(agent_engrams_dir, eid, "manifest.json"))
    assert os.path.isfile(os.path.join(agent_engrams_dir, ".rollback", eid, "manifest.json"))
    assert not os.path.exists(os.path.join(agent_engrams_dir, ".staging"))

    # Restored Tier 2 Engram resolves and its rollback snapshot is still restorable!
    resolved = em.resolve_for_agent(agent_id)
    assert eid in resolved
    assert resolved[eid].version == "2.0.0"
    restored_rb_ver = em.restore_engram_rollback(agent_id, eid)
    assert restored_rb_ver == "1.0.0"


# ---------------------------------------------------------------------------
# 9. All Scaffold Kinds, Symlink Escape, Contract Tripwires & Tamper Detection
# ---------------------------------------------------------------------------

def test_all_scaffold_kinds_contract_tripwires_and_tamper_guards(isolated_env, tmp_path):
    agent_id = "forge_edge_agent"
    sm = _make_settings(agent_id, uid="+OA-1509-0001", forge_enabled=True)
    em = EngramManager(auto_reap=False)
    forge = EngramForge(agent_id, engram_manager=em, settings_manager=sm, author_uid="+OA-1509-0001")

    # 1. All 6 kinds scaffold cleanly and pass run_engram_contract_checks directly
    for kind in ("tool", "interoception", "memory_lens", "consolidation_beat", "deliberation", "playbook"):
        eid = f"sample_{kind}"
        scaff = forge.scaffold(eid, kind, low_token_behavior="compact")
        contract_res = run_engram_contract_checks(scaff["staged_dir"], agent_id=agent_id)
        assert contract_res["passed"] is True

    # 2. Non-mutating MemoryLens contract invariant catches memory writes inside pre_turn_prime
    forge.scaffold("mutating_lens", "memory_lens", capabilities=["memory_read", "memory_write"])
    forge.write_file(
        "mutating_lens",
        "engram/organ.py",
        textwrap.dedent(
            """\
            from core.cognitive_organ import MemoryLens, OrganContext, OrganOutput

            class MutatingLens(MemoryLens):
                organ_id = "mutating_lens"
                required_capabilities = ("memory_read", "memory_write")
                def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
                    if self.runtime is not None:
                        self.runtime.add_short_term("illegal write during prime")
                    return OrganOutput()
                def on_post_turn_trace(self, ctx: OrganContext):
                    return None
            """
        ),
    )
    with pytest.raises(AssertionError, match="non-mutating invariant"):
        run_engram_contract_checks(forge.get_staged_dir("mutating_lens"), agent_id=agent_id)

    # 3. Symlink escape inside staging directory is rejected by write_file and ForgeStaticAnalyzer
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("top-secret", encoding="utf-8")
    staged_tool_dir = forge.get_staged_dir("sample_tool")
    link_path = os.path.join(staged_tool_dir, "escape_link.py")
    os.symlink(str(outside_file), link_path)
    with pytest.raises(PermissionError):
        forge.write_file("sample_tool", "escape_link.py", "overwrite")
    sym_analysis = forge.analyzer.analyze(staged_tool_dir, agent_id=agent_id, settings_manager=sm)
    assert sym_analysis["passed"] is False
    assert any("Symlink" in e for e in sym_analysis["errors"])
    os.unlink(link_path)

    # 4. Rollback when no prior version exists cleanly disables the engram
    assert forge.verify("sample_tool")["passed"] is True
    forge.activate("sample_tool")
    rb_none = forge.rollback("sample_tool")
    assert rb_none["status"] == "disabled_no_rollback"
    assert rb_none["restored_version"] is None
    assert "sample_tool" in em.load_agent_state(agent_id)["disabled_engrams"]

    # 5. Tampering with .oap after export fails sidecar SHA-256 verification in inspect & adopt
    assert forge.verify("sample_playbook")["passed"] is True
    forge.activate("sample_playbook")
    exp = forge.export_oap("sample_playbook", rationale="Clean playbook heuristics for review.")
    oap_path = exp["oap_path"]
    # Append trailing byte to corrupt archive / break SHA-256 parity
    with open(oap_path, "ab") as fh:
        fh.write(b"X")
    tampered_info = forge.inspect_peer_oap(oap_path, viewer_uid="+OA-9999-9999")
    assert tampered_info["valid"] is False
    assert any("SHA-256" in e or "mismatch" in e.lower() or "zip" in e.lower() for e in tampered_info["errors"])

