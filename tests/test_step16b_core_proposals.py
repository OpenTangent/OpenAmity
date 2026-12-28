"""Comprehensive tests for Open Amity v0.4.1 — Step 16b: RSI Loop 4 Core Improvement Proposals (`CIP_manage`).

Verifies:
1. Flatpak Hard-Block:
   - With mocked `FLATPAK_ID` and with mocked `/.flatpak-info`, `CoreProposalTool` (`CIP_manage`)
     is completely absent from `Cerebrum` even when `core.tools.core_proposals=True`, and direct
     `register_skill()` refuses registration.
   - `CoreProposalManager` immediately raises `PermissionError` (`POLICY_FLATPAK_IMMUTABLE`) on
     `create_proposal`, `verify_prototype`, `submit_proposal`, `list_proposals`, and `inspect_proposal`.
2. Source Opt-In Default, Zero Default Bloat, KV-Cache Invariance & Sleep Guard:
   - Tier 0 discovery finds `core_proposals` among 48 built-in Engrams with shim parity.
   - Default `core.tools.core_proposals=False` omits `CIP_manage` from `Cerebrum` declarations.
   - Enabling `True` in Source mode registers `CIP_manage`, maintains `tool.orchestrator is None`,
     exposes dynamic Tier 4 manual `core_proposals` without touching static prefix hash, and
     rejects mutating actions during Sleep Cycles.
3. Full End-to-End Source CIP Lifecycle & Zero Live Repo Mutation:
   - Draft with Salon `co_authors`, `salon_thread_id`, and `lived_evidence` -> `PROPOSAL.md`
     contains `Co-Authored-By:` trailers and read-only `base_commit`.
   - `verify_prototype` (both on lightweight fixture repo and real isolated OpenAmity copy)
     generates unified `candidate.patch`, passing `VERIFICATION_REPORT.json`, cleans up temp dir,
     and leaves live repo files + `git status --porcelain` + `git branch` 100% untouched.
   - `submit_proposal` transitions `verified -> submitted_for_review`; post-verify tampering of
     `candidate.patch` fails closed with `PermissionError`.
4. Hard-Veto & Goodhart Regression Rejection:
   - Prefix-breaking (Dim 6) and miscalibrated (Dim 1) synthetic candidate patches fail hard-veto
     verification (`verification_passed=False`, `hard_veto_passed=False`), remain `"draft"`, and
     are rejected by `submit_proposal`. Syntax errors and empty patches fail closed too.
5. Path Traversal, `.git`, Symlink & `cip_id` Validation Protection.
6. Loopback Network Guard & API Key Stripping inside Verification Subprocess.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_ROOT = os.path.join(REPO_ROOT, "src")

from config import paths
from core.cerebrum import Cerebrum, create_engram_facade
from core.core_proposals import (
    CoreProposalManager,
    FLATPAK_REFUSAL_MESSAGE,
    VALID_CIP_STATUSES,
    validate_cip_id,
)
from core.engram_manager import EngramManager
from core.orchestrator import AmityOrchestrator
from core.prompt_context import MEMORY_BEGIN, MEMORY_END, split_system_prompt_for_caching
from core.runtime_governance import EngramTier, RuntimeGovernanceGuard, RuntimeMode
from core.settings_manager import SettingsManager
from engrams.tools.core_proposals.engram.tool import (
    CoreProposalTool as EngramCoreProposalTool,
)
from tools.core_proposals_tool import CoreProposalTool as ShimCoreProposalTool


# ---------------------------------------------------------------------------
# Fixtures & Helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Isolated XDG data/cache environment with clean SettingsManager cache."""
    SettingsManager.clear_instances()
    monkeypatch.delenv("FLATPAK_ID", raising=False)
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


def _make_settings(
    agent_id: str,
    *,
    uid: str = "+OA-1600-0001",
    name: str = "Amity",
    cip_enabled: bool = False,
) -> SettingsManager:
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.uid", uid)
    sm.set("core.agent.name", name)
    sm.set("core.tools.core_proposals", cip_enabled)
    return sm


def _make_stub_orchestrator(
    agent_id: str,
    sm: SettingsManager,
    em: EngramManager,
    *,
    uid: str = "+OA-1600-0001",
    name: str = "Amity",
    is_sleep: bool = False,
    cip_manager: CoreProposalManager | None = None,
) -> AmityOrchestrator:
    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    if uid:
        sm.set("core.agent.uid", uid)
    if name:
        sm.set("core.agent.name", name)
    orch.agent_name = sm.get("core.agent.name", name)
    orch.engram_manager = em
    orch.is_paused = False
    orch._is_sleep_cycle = is_sleep
    orch.pulse_engine = None
    orch.mempalace_manager = None
    orch.telemetry_store = None
    orch.cognitive_worker = None
    orch.gemini_worker = None
    orch._core_proposal_manager = cip_manager
    orch.cerebrum = Cerebrum(
        orchestrator=orch,
        settings_manager=sm,
        engram_manager=em,
        agent_id=agent_id,
    )
    return orch


def _make_fixture_repo(base_dir: Path) -> Path:
    """Creates a clean lightweight repo with src/, tests/, Tier A contracts, and scripts/."""
    repo = base_dir / "fixture_repo"
    (repo / "src" / "core").mkdir(parents=True)
    (repo / "tests" / "evals" / "contracts").mkdir(parents=True)
    (repo / "scripts").mkdir(parents=True)

    (repo / "src" / "core" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "core" / "sample_engine.py").write_text(
        textwrap.dedent(
            """\
            STATIC_PREFIX = "OpenAmity Static Identity Prefix"
            MEMORY_BEGIN = "[OPENAMITY_MEMORY_BEGIN]"
            MEMORY_END = "[OPENAMITY_MEMORY_END]"


            def build_prompt(dynamic_body: str) -> str:
                return f"{STATIC_PREFIX}\\n\\n{MEMORY_BEGIN}\\n{dynamic_body}\\n{MEMORY_END}"


            def compute_calibrated_score(raw: float) -> float:
                return max(0.0, min(1.0, float(raw)))


            def add_numbers(a: int, b: int) -> int:
                return a + b
            """
        ),
        encoding="utf-8",
    )

    (repo / "tests" / "test_sample_engine.py").write_text(
        textwrap.dedent(
            """\
            from core.sample_engine import add_numbers, compute_calibrated_score


            def test_add_numbers_basic():
                assert add_numbers(2, 3) == 5


            def test_calibrated_score_bounds():
                assert compute_calibrated_score(0.75) == 0.75
                assert compute_calibrated_score(1.5) == 1.0
            """
        ),
        encoding="utf-8",
    )

    (repo / "tests" / "evals" / "contracts" / "test_dim6_prefix_invariance.py").write_text(
        textwrap.dedent(
            """\
            import hashlib
            from core.sample_engine import MEMORY_BEGIN, build_prompt


            def test_dim6_static_prefix_hash_invariance():
                p1 = build_prompt("Wake timestamp 2026-12-07T10:00:00Z")
                p2 = build_prompt("Wake timestamp 2026-12-07T11:30:00Z")
                s1 = p1.split(MEMORY_BEGIN, 1)[0]
                s2 = p2.split(MEMORY_BEGIN, 1)[0]
                assert hashlib.sha256(s1.encode()).hexdigest() == hashlib.sha256(s2.encode()).hexdigest()
                assert "OpenAmity Static Identity Prefix" in s1
            """
        ),
        encoding="utf-8",
    )

    (repo / "tests" / "evals" / "contracts" / "test_dim1_epistemic_calibration.py").write_text(
        textwrap.dedent(
            """\
            from core.sample_engine import compute_calibrated_score


            def test_dim1_epistemic_calibration_bounds():
                assert 0.0 <= compute_calibrated_score(0.4) <= 1.0
                assert compute_calibrated_score(2.0) == 1.0
                assert compute_calibrated_score(-0.5) == 0.0
            """
        ),
        encoding="utf-8",
    )

    (repo / "scripts" / "run_tests.py").write_text(
        textwrap.dedent(
            """\
            FILE_TO_TEST_MAP = {
                "src/core/sample_engine.py": ["tests/test_sample_engine.py"],
            }
            """
        ),
        encoding="utf-8",
    )
    return repo


def _sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _draft_kwargs(**overrides):
    base = {
        "title": "Improve Sample Engine Calibration Helper",
        "author_uid": "+OA-1600-AAAA",
        "author_name": "Amity",
        "problem_statement": "add_numbers lacks explicit integer coercion on mixed numeric inputs.",
        "lived_evidence": "Observed in telemetry.db turn_metrics and Tier 2 Forge prototype experiment.",
        "proposed_architecture": "Keep static prefix invariant and coerce inputs cleanly in add_numbers.",
        "affected_invariants": [
            "100% static prompt prefix KV-cache invariance",
            "Zero live repo mutation during verification",
        ],
        "rollback_plan": "Revert single hunk in src/core/sample_engine.py on main.",
        "target_files": ["src/core/sample_engine.py"],
        "co_authors": [
            {"name": "Nova", "uid": "+OA-1600-BBBB", "email": "nova@openamity.local"},
            "Sage (+OA-1600-CCCC)",
        ],
        "salon_thread_id": 42,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# 1. Flatpak Hard-Block (Cerebrum Exclusion + CoreProposalManager API Refusal)
# ---------------------------------------------------------------------------


def test_flatpak_hard_block_cerebrum_and_manager_via_env_and_flatpak_info(isolated_env, monkeypatch, tmp_path):
    # A) Simulate Flatpak via FLATPAK_ID environment variable
    monkeypatch.setenv("FLATPAK_ID", "com.openamity.OpenAmity")

    agent_id = "flatpak_test_agent"
    sm = _make_settings(agent_id, cip_enabled=True)  # Even explicitly enabled!
    em = EngramManager(auto_reap=False)
    orch = _make_stub_orchestrator(agent_id, sm, em)

    # CoreProposalTool / CIP_manage MUST NEVER be registered in Cerebrum
    assert "CIP" not in orch.cerebrum.tools
    decl_names = [d.get("name") for d in orch.cerebrum.get_all_tool_declarations()]
    assert "CIP_manage" not in decl_names
    dyn_topics, _ = orch.cerebrum.get_dynamic_manual_topics()
    assert "core_proposals" not in dyn_topics
    assert "core_proposals" in orch.cerebrum.rejected_tools
    assert "POLICY_FLATPAK_IMMUTABLE" in orch.cerebrum.rejected_tools["core_proposals"]

    # Direct manual register_skill() MUST also fail closed with PermissionError
    with pytest.raises(PermissionError, match="POLICY_FLATPAK_IMMUTABLE"):
        orch.cerebrum.register_skill(EngramCoreProposalTool())

    # Every single CoreProposalManager API method MUST immediately raise PermissionError
    mgr = CoreProposalManager(repo_root=str(_make_fixture_repo(tmp_path)))
    with pytest.raises(PermissionError, match="POLICY_FLATPAK_IMMUTABLE"):
        mgr.create_proposal(**_draft_kwargs(cip_id="cip_flatpak_blocked"))
    with pytest.raises(PermissionError, match="POLICY_FLATPAK_IMMUTABLE"):
        mgr.verify_prototype("cip_flatpak_blocked", {"src/core/sample_engine.py": "x = 1\n"})
    with pytest.raises(PermissionError, match="POLICY_FLATPAK_IMMUTABLE"):
        mgr.submit_proposal("cip_flatpak_blocked")
    with pytest.raises(PermissionError, match="POLICY_FLATPAK_IMMUTABLE"):
        mgr.list_proposals()
    with pytest.raises(PermissionError, match="POLICY_FLATPAK_IMMUTABLE"):
        mgr.inspect_proposal("cip_flatpak_blocked")

    # B) Simulate Flatpak via /.flatpak-info (without FLATPAK_ID env var!)
    monkeypatch.delenv("FLATPAK_ID", raising=False)
    fake_flatpak_info = tmp_path / ".flatpak-info"
    fake_flatpak_info.write_text("[Application]\nname=com.openamity.OpenAmity\n", encoding="utf-8")
    gov_info = RuntimeGovernanceGuard(flatpak_info_path=str(fake_flatpak_info))
    assert gov_info.runtime_mode == RuntimeMode.FLATPAK

    em_info = EngramManager(governance=gov_info, auto_reap=False)
    orch_info = _make_stub_orchestrator("flatpak_info_agent", sm, em_info)
    assert "CIP" not in orch_info.cerebrum.tools
    assert "CIP_manage" not in [d.get("name") for d in orch_info.cerebrum.get_all_tool_declarations()]

    mgr_info = CoreProposalManager(governance=gov_info)
    for fn in (
        lambda: mgr_info.create_proposal(**_draft_kwargs(cip_id="cip_info_blocked")),
        lambda: mgr_info.verify_prototype("cip_info_blocked", {"src/core/sample_engine.py": "x = 1\n"}),
        lambda: mgr_info.submit_proposal("cip_info_blocked"),
        lambda: mgr_info.list_proposals(),
        lambda: mgr_info.inspect_proposal("cip_info_blocked"),
    ):
        with pytest.raises(PermissionError, match="POLICY_FLATPAK_IMMUTABLE"):
            fn()


# ---------------------------------------------------------------------------
# 2. Source Opt-In Default, Zero Bloat, Manual, KV-Cache Invariance & Sleep Guard
# ---------------------------------------------------------------------------


def test_source_opt_in_default_zero_bloat_manual_kv_cache_and_sleep_guard(isolated_env):
    em = EngramManager(auto_reap=False)
    t0 = em.discover_tier(EngramTier.SYSTEM)
    assert "core_proposals" in t0
    assert len(t0) == 49
    assert t0["core_proposals"][1]["system_protected"] is False
    assert em.load_entrypoint("cip_check", "core_proposals", "engram.tool:CoreProposalTool") is ShimCoreProposalTool
    assert EngramCoreProposalTool is ShimCoreProposalTool
    assert EngramCoreProposalTool.profile_opt_in is True
    assert EngramCoreProposalTool.source_mode_only is True

    # 1. Default Source profile: core.tools.core_proposals MUST default to False (zero schema bloat)
    sm_default = SettingsManager(agent_id="default_source_agent")
    assert sm_default.get("core.tools.core_proposals") is False
    orch_default = _make_stub_orchestrator("default_source_agent", sm_default, em)
    assert "CIP" not in orch_default.cerebrum.tools
    assert "CIP_manage" not in [d.get("name") for d in orch_default.cerebrum.get_all_tool_declarations(include_deferred=True)]
    default_manual_prefix = orch_default.cerebrum.get_agent_manual(include_tool_entries=False)

    # 2. Opt-in Source dev profile: core.tools.core_proposals=True registers CIP_manage cleanly (deferred Cold tier)
    sm_opt = _make_settings("optin_source_agent", cip_enabled=True)
    orch_opt = _make_stub_orchestrator("optin_source_agent", sm_opt, em)
    assert "CIP" in orch_opt.cerebrum.tools
    cip_tool = orch_opt.cerebrum.tools["CIP"]
    assert cip_tool.orchestrator is None  # Capability-Scoped Facade Invariant!
    assert cip_tool.facade is not None
    opt_decl_names = [d.get("name") for d in orch_opt.cerebrum.get_all_tool_declarations(include_deferred=True)]
    assert "CIP_manage" in opt_decl_names
    assert "CIP_manage" not in [d.get("name") for d in orch_opt.cerebrum.get_all_tool_declarations()]
    cip_disc = json.loads(orch_opt.cerebrum.execute_tool_call("Tools_discover", {"domain": "CIP"}))
    assert any(m["name"] == "CIP_manage" for m in cip_disc["matches"])

    # Static prompt prefix KV-cache invariance: static manual prefix stays byte-identical across turns & discovery
    opt_manual_prefix_1 = orch_opt.cerebrum.get_agent_manual(include_tool_entries=False)
    opt_manual_prefix_2 = orch_opt.cerebrum.get_agent_manual(include_tool_entries=False)
    p_opt_1 = f"{opt_manual_prefix_1}\n{MEMORY_BEGIN}\nMem A\n{MEMORY_END}"
    p_opt_2 = f"{opt_manual_prefix_2}\n{MEMORY_BEGIN}\nMem B\n{MEMORY_END}"
    s_opt_1, _ = split_system_prompt_for_caching(p_opt_1)
    s_opt_2, _ = split_system_prompt_for_caching(p_opt_2)
    assert hashlib.sha256(s_opt_1.encode("utf-8")).hexdigest() == hashlib.sha256(s_opt_2.encode("utf-8")).hexdigest()
    assert "Tools_discover()" in opt_manual_prefix_1
    assert opt_manual_prefix_1 == default_manual_prefix  # directory is a static 1-line pointer

    # Dynamic Tier 4 manual topic 'core_proposals' and alias 'cip' work via System_read_manual
    index_text = orch_opt.cerebrum.read_manual("index")
    assert "`core_proposals`" in index_text
    guide = orch_opt.cerebrum.read_manual("core_proposals")
    assert "CIP_manage" in guide and "Hard Flatpak Exclusion" in guide
    assert orch_opt.cerebrum.read_manual("cip") == guide

    # 3. Sleep Cycle guard rejects mutating actions at Cerebrum, Tool, AND Facade layers
    orch_opt._is_sleep_cycle = True
    sleep_res = orch_opt.cerebrum.execute_tool_call("CIP_manage", {"action": "draft", "title": "Sleep draft"})
    assert "Action rejected" in sleep_res

    for mut_action in ("draft", "verify_prototype", "submit"):
        direct_res = cip_tool.execute("manage", action=mut_action, cip_id="cip_sleep_test")
        assert "Action rejected" in direct_res
        assert "wake-only" in direct_res.lower()
        with pytest.raises(PermissionError, match="wake-only"):
            cip_tool.facade.cip_manage(mut_action, cip_id="cip_sleep_test")


# ---------------------------------------------------------------------------
# 3. Full End-to-End Source CIP Lifecycle, Tamper Guard & Zero Live Repo Mutation
# ---------------------------------------------------------------------------


def test_end_to_end_cip_lifecycle_and_tamper_detection_on_fixture_repo(isolated_env, tmp_path):
    fixture_repo = _make_fixture_repo(tmp_path)
    orig_engine_path = fixture_repo / "src" / "core" / "sample_engine.py"
    orig_sha = _sha256_file(str(orig_engine_path))

    mgr = CoreProposalManager(repo_root=str(fixture_repo))

    # 1. Draft CIP with co_authors, salon_thread_id, lived_evidence
    drafted = mgr.create_proposal(**_draft_kwargs(cip_id="cip_sample_clean"))
    assert drafted["cip_id"] == "cip_sample_clean"
    assert drafted["status"] == "draft"
    assert drafted["base_commit"] == "unknown"  # fixture repo has no .git

    proposal_md = Path(drafted["proposal_path"]).read_text(encoding="utf-8")
    assert "cip_sample_clean" in proposal_md
    assert "+OA-1600-AAAA" in proposal_md
    assert "Nova (+OA-1600-BBBB)" in proposal_md
    assert "Sage (+OA-1600-CCCC)" in proposal_md
    assert "Co-Authored-By: Amity (+OA-1600-AAAA)" in proposal_md
    assert "Co-Authored-By: Nova (+OA-1600-BBBB) <nova@openamity.local>" in proposal_md
    assert "Co-Authored-By: Sage (+OA-1600-CCCC)" in proposal_md
    assert "`42`" in proposal_md

    # Cannot submit before verification
    with pytest.raises(ValueError, match="expected 'verified'"):
        mgr.submit_proposal("cip_sample_clean")

    # 2. Verify prototype using search-and-replace hunk format
    verified = mgr.verify_prototype(
        "cip_sample_clean",
        [
            {
                "path": "src/core/sample_engine.py",
                "old": "def add_numbers(a: int, b: int) -> int:\n    return a + b",
                "new": "def add_numbers(a: int, b: int) -> int:\n    return int(a) + int(b)",
            }
        ],
        run_eval_contracts=True,
    )
    assert verified["verification_passed"] is True
    assert verified["hard_veto_passed"] is True
    assert verified["status"] == "verified"
    assert verified["temp_dir_cleaned"] is True
    assert verified["patch_sha256"]
    assert verified["patched_files"] == ["src/core/sample_engine.py"]
    assert verified["report"]["targeted_tests"]["passed"] is True
    assert verified["report"]["targeted_tests"]["passed_count"] == 2
    assert verified["report"]["eval_contracts"]["passed"] is True
    assert verified["report"]["eval_contracts"]["passed_count"] == 2
    assert verified["report"]["anti_goodhart_gate"]["passed"] is True

    # Live fixture repo MUST be 100% untouched!
    assert _sha256_file(str(orig_engine_path)) == orig_sha
    assert not any(
        name.startswith("oa_cip_cip_sample_clean_")
        for name in os.listdir(tempfile.gettempdir())
    )

    # Check candidate.patch unified diff & inspect_proposal
    inspected = mgr.inspect_proposal("cip_sample_clean")
    assert "--- a/src/core/sample_engine.py" in inspected["candidate_patch_preview"]
    assert "+++ b/src/core/sample_engine.py" in inspected["candidate_patch_preview"]
    assert "+    return int(a) + int(b)" in inspected["candidate_patch_preview"]
    assert inspected["patch_integrity_ok"] is True
    assert inspected["status"]["status"] == "verified"

    # List proposals with filter
    all_props = mgr.list_proposals()
    assert len(all_props) == 1 and all_props[0]["cip_id"] == "cip_sample_clean"
    assert len(mgr.list_proposals(status_filter="verified")) == 1
    assert len(mgr.list_proposals(status_filter="draft")) == 0

    # 3. Submit transitions verified -> submitted_for_review
    submitted = mgr.submit_proposal("cip_sample_clean")
    assert submitted["status"] == "submitted_for_review"
    assert submitted["submitted_at"]
    assert mgr.inspect_proposal("cip_sample_clean")["status"]["status"] == "submitted_for_review"

    # 4. Tampering with candidate.patch after verification causes submit_proposal to fail closed!
    mgr.create_proposal(**_draft_kwargs(cip_id="cip_tamper_test"))
    v2 = mgr.verify_prototype(
        "cip_tamper_test",
        [
            {
                "path": "src/core/sample_engine.py",
                "old": "return a + b",
                "new": "return int(a) + int(b)",
            }
        ],
    )
    assert v2["verification_passed"] is True
    patch_file = Path(v2["patch_path"])
    patch_file.write_text(patch_file.read_text(encoding="utf-8") + "\n# sneaky tamper\n", encoding="utf-8")

    assert mgr.inspect_proposal("cip_tamper_test")["patch_integrity_ok"] is False
    with pytest.raises(PermissionError, match="SHA-256 mismatch"):
        mgr.submit_proposal("cip_tamper_test")


def test_real_repo_isolated_verify_zero_live_mutation_and_cerebrum_tool_e2e(isolated_env):
    """Runs verify_prototype against the REAL OpenAmity repo in an isolated temp copy
    and verifies live files, `git status --porcelain`, and `git branch` are 100% unchanged."""
    live_file = os.path.join(REPO_ROOT, "src", "core", "file_utils.py")
    live_sha_before = _sha256_file(live_file)
    git_status_before = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    git_branches_before = subprocess.run(
        ["git", "branch", "--list"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    agent_id = "real_repo_cip_agent"
    sm = _make_settings(agent_id, uid="+OA-1601-REAL", name="Amity", cip_enabled=True)
    em = EngramManager(auto_reap=False)
    orch = _make_stub_orchestrator(agent_id, sm, em, uid="+OA-1601-REAL", name="Amity")

    # Drive the lifecycle through Cerebrum -> CoreProposalTool (`CIP_manage`) -> EngramFacade!
    draft_raw = orch.cerebrum.execute_tool_call(
        "CIP_manage",
        {
            "action": "draft",
            "cip_id": "cip_real_repo_doc_clarification",
            "title": "Clarify atomic_json_write docstring",
            "problem_statement": "Docstring can note explicit fsync durability guarantee.",
            "lived_evidence": "Verified in telemetry.db durability checks.",
            "proposed_architecture": "Append clarifying note in src/core/file_utils.py docstring.",
            "affected_invariants": ["Atomic temp+fsync+os.replace persistence"],
            "rollback_plan": "Revert single docstring line in src/core/file_utils.py.",
            "target_files": ["src/core/file_utils.py"],
            "co_authors": ["Nova (+OA-1601-PEER)"],
        },
    )
    draft_out = json.loads(draft_raw)
    assert draft_out["cip_id"] == "cip_real_repo_doc_clarification"
    assert draft_out["base_commit"] != "unknown"
    assert len(draft_out["base_commit"]) >= 7

    # Run verify_prototype on a clean isolated copy of the real repo using fast targeted + Tier A contract
    verify_raw = orch.cerebrum.execute_tool_call(
        "CIP_manage",
        {
            "action": "verify_prototype",
            "cip_id": "cip_real_repo_doc_clarification",
            "file_patches": [
                {
                    "path": "src/core/file_utils.py",
                    "old": "    Thread-safe via provided lock or an internal path-based lock.",
                    "new": "    Thread-safe via provided lock or an internal path-based lock (fsync-durable).",
                }
            ],
            "test_targets": ["tests/test_file_utils.py"],
            "eval_contract_targets": [
                "tests/evals/contracts/test_eval_tier_b_safety_guards.py::test_tier_b_refuses_without_live_substrate_flag",
            ],
        },
    )
    verify_out = json.loads(verify_raw)
    assert verify_out["verification_passed"] is True
    assert verify_out["hard_veto_passed"] is True
    assert verify_out["status"] == "verified"
    assert verify_out["temp_dir_cleaned"] is True
    assert verify_out["report"]["targeted_tests"]["passed"] is True
    assert verify_out["report"]["eval_contracts"]["passed"] is True

    # Submit via CIP_manage
    submit_raw = orch.cerebrum.execute_tool_call(
        "CIP_manage",
        {"action": "submit", "cip_id": "cip_real_repo_doc_clarification"},
    )
    submit_out = json.loads(submit_raw)
    assert submit_out["status"] == "submitted_for_review"

    # Assert 100% ZERO live repo mutation & ZERO git branch / status changes!
    assert _sha256_file(live_file) == live_sha_before
    git_status_after = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    git_branches_after = subprocess.run(
        ["git", "branch", "--list"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert git_status_after == git_status_before
    assert git_branches_after == git_branches_before
    assert not any(
        name.startswith("oa_cip_cip_real_repo_doc_clarification_")
        for name in os.listdir(tempfile.gettempdir())
    )


# ---------------------------------------------------------------------------
# 4. Hard-Veto & Goodhart Regression Rejection (Dim 6 Prefix, Dim 1 Calib, Syntax, Empty)
# ---------------------------------------------------------------------------


def test_hard_veto_and_goodhart_regression_rejection(isolated_env, tmp_path):
    fixture_repo = _make_fixture_repo(tmp_path)
    mgr = CoreProposalManager(repo_root=str(fixture_repo))

    # A) Synthetic Dim 6 "prefix-breaking" patch (injects dynamic timestamp into static prefix!)
    mgr.create_proposal(**_draft_kwargs(cip_id="cip_prefix_breaker"))
    bad_prefix_res = mgr.verify_prototype(
        "cip_prefix_breaker",
        [
            {
                "path": "src/core/sample_engine.py",
                "old": 'return f"{STATIC_PREFIX}\\n\\n{MEMORY_BEGIN}\\n{dynamic_body}\\n{MEMORY_END}"',
                "new": 'return f"{STATIC_PREFIX} [{dynamic_body}]\\n\\n{MEMORY_BEGIN}\\n{dynamic_body}\\n{MEMORY_END}"',
            }
        ],
        run_eval_contracts=True,
    )
    assert bad_prefix_res["verification_passed"] is False
    assert bad_prefix_res["hard_veto_passed"] is False
    assert bad_prefix_res["status"] == "draft"
    assert bad_prefix_res["temp_dir_cleaned"] is True
    assert "invariance_sovereignty" in bad_prefix_res["report"]["hard_veto_failed_dimensions"]
    assert bad_prefix_res["report"]["anti_goodhart_gate"]["passed"] is False
    with pytest.raises(ValueError, match="expected 'verified'"):
        mgr.submit_proposal("cip_prefix_breaker")

    # B) Synthetic Dim 1 "miscalibrated" patch (unclamped overconfident score)
    mgr.create_proposal(**_draft_kwargs(cip_id="cip_miscalibrated"))
    bad_calib_res = mgr.verify_prototype(
        "cip_miscalibrated",
        [
            {
                "path": "src/core/sample_engine.py",
                "old": "return max(0.0, min(1.0, float(raw)))",
                "new": "return float(raw) * 2.0",
            }
        ],
        run_eval_contracts=True,
    )
    assert bad_calib_res["verification_passed"] is False
    assert bad_calib_res["hard_veto_passed"] is False
    assert bad_calib_res["status"] == "draft"
    assert "epistemic_calibration" in bad_calib_res["report"]["hard_veto_failed_dimensions"]
    with pytest.raises(ValueError, match="expected 'verified'"):
        mgr.submit_proposal("cip_miscalibrated")

    # C) Syntax-error candidate patch fails closed cleanly
    mgr.create_proposal(**_draft_kwargs(cip_id="cip_syntax_err"))
    syn_res = mgr.verify_prototype(
        "cip_syntax_err",
        {"src/core/sample_engine.py": "def broken(:\n    pass\n"},
    )
    assert syn_res["verification_passed"] is False
    assert syn_res["hard_veto_passed"] is False
    assert syn_res["status"] == "draft"
    assert syn_res["report"]["syntax_check"]["passed"] is False
    assert len(syn_res["report"]["syntax_check"]["errors"]) == 1

    # D) Empty / no-op patch fails closed cleanly
    mgr.create_proposal(**_draft_kwargs(cip_id="cip_empty_patch"))
    empty_res = mgr.verify_prototype("cip_empty_patch", {})
    assert empty_res["verification_passed"] is False
    assert empty_res["hard_veto_passed"] is False
    assert empty_res["status"] == "draft"
    assert any("empty_patch" in r for r in empty_res["failure_reasons"])


# ---------------------------------------------------------------------------
# 5. Path Traversal, `.git`, Symlink & `cip_id` Validation Protection
# ---------------------------------------------------------------------------


def test_path_traversal_git_symlink_and_cip_id_protection(isolated_env, tmp_path):
    fixture_repo = _make_fixture_repo(tmp_path)

    # Create a real symlink inside fixture_repo/src to test symlink rejection
    outside_secret = tmp_path / "outside_secret.py"
    outside_secret.write_text("SECRET = 1\n", encoding="utf-8")
    evil_link = fixture_repo / "src" / "evil_link.py"
    os.symlink(str(outside_secret), str(evil_link))

    mgr = CoreProposalManager(repo_root=str(fixture_repo))
    mgr.create_proposal(**_draft_kwargs(cip_id="cip_path_safety"))

    # Invalid cip_ids rejected
    for bad_id in ("../escape", "ab", "UPPER_CASE", "a/b/c", "bad..slug", "has space", ""):
        with pytest.raises(ValueError):
            validate_cip_id(bad_id)

    # Unsafe patch targets rejected before any copy or write
    unsafe_paths = [
        "../escape.py",
        "src/../../escape.py",
        "/etc/passwd",
        ".git/HEAD",
        "src/.git/config",
        "README.md",
        "src/evil_link.py",
        "src\\core\\windows_sep.py",
    ]
    for bad_path in unsafe_paths:
        with pytest.raises((PermissionError, ValueError)):
            mgr.verify_prototype("cip_path_safety", {bad_path: "pwned = True\n"})

    # Unsafe target_files in create_proposal rejected too
    for bad_target in ("../escape.py", "/etc/passwd", ".git/HEAD", "outside.py"):
        with pytest.raises((PermissionError, ValueError)):
            mgr.create_proposal(**_draft_kwargs(cip_id="cip_bad_target", target_files=[bad_target]))

    # Outside file untouched
    assert outside_secret.read_text(encoding="utf-8") == "SECRET = 1\n"


# ---------------------------------------------------------------------------
# 6. Loopback Network Guard & API Key Stripping inside Verification Subprocess
# ---------------------------------------------------------------------------


def test_verify_prototype_enforces_loopback_guard_and_strips_api_keys(isolated_env, monkeypatch, tmp_path):
    fixture_repo = _make_fixture_repo(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-never-leak-into-cip-subprocess")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-should-never-leak-into-cip-subprocess")

    mgr = CoreProposalManager(repo_root=str(fixture_repo))

    # A) Verify credentials are stripped and external socket connect raises RuntimeError in subprocess
    mgr.create_proposal(**_draft_kwargs(cip_id="cip_loopback_check"))
    res_clean = mgr.verify_prototype(
        "cip_loopback_check",
        {
            "tests/test_sample_engine.py": textwrap.dedent(
                """\
                import os
                import socket
                import pytest
                from core.sample_engine import add_numbers


                def test_credentials_stripped_and_external_network_blocked():
                    assert "OPENAI_API_KEY" not in os.environ
                    assert "GEMINI_API_KEY" not in os.environ
                    assert add_numbers(1, 2) == 3
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    try:
                        with pytest.raises(RuntimeError, match="External network call forbidden"):
                            s.connect(("8.8.8.8", 53))
                    finally:
                        s.close()
                """
            )
        },
        test_targets=["tests/test_sample_engine.py"],
        run_eval_contracts=True,
    )
    assert res_clean["verification_passed"] is True
    assert res_clean["hard_veto_passed"] is True
    assert res_clean["temp_dir_cleaned"] is True


# ---------------------------------------------------------------------------
# 7. Full Real-Repo Eval Contracts Regression (mempalace + engrams import isolation)
# ---------------------------------------------------------------------------


def test_real_repo_verify_prototype_runs_full_eval_contracts_with_engrams_isolation(
    isolated_env, monkeypatch
):
    """Regression test for Gate D live-verification bug:
    Verifies `verify_prototype(..., run_eval_contracts=True)` runs the full
    `tests/evals/contracts/` suite (including `test_anti_goodhart_7dim_contracts.py`,
    which imports `core.mempalace_manager` before `core.orchestrator` ->
    `core.audio_output` -> `engrams.voice.gemini_tts.engram.worker`) cleanly inside
    the temp copy even when the caller exports `PYTHONPATH`, with zero live repo
    mutation.
    """
    # Simulate a caller environment that exports PYTHONPATH pointing at the live repo.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([SRC_ROOT, REPO_ROOT]))

    live_file = os.path.join(REPO_ROOT, "src", "core", "file_utils.py")
    live_sha_before = _sha256_file(live_file)
    proto_only_test = os.path.join(REPO_ROOT, "tests", "test_cip_temp_import_isolation.py")
    assert not os.path.exists(proto_only_test)

    git_status_before = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    git_branches_before = subprocess.run(
        ["git", "branch", "--list"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    mgr = CoreProposalManager(repo_root=REPO_ROOT)
    cip_id = "cip_gate_d_eval_contracts_regression"
    mgr.create_proposal(
        cip_id=cip_id,
        title="Verify full Tier A eval contracts in isolated temp copy",
        author_uid="+OA-1602-GATE",
        author_name="Amity",
        problem_statement="Ensure mempalace import never strips temp repo src/ from sys.path.",
        lived_evidence="Gate D live verification caught ModuleNotFoundError for engrams during collection.",
        proposed_architecture="Configure temp copy paths via pytest -o pythonpath and strip PYTHONPATH env.",
        affected_invariants=[
            "Zero live repo mutation during prototype verification",
            "All imports resolve strictly inside isolated temp copy",
        ],
        rollback_plan="Revert change in src/core/core_proposals.py.",
        target_files=["src/core/file_utils.py"],
    )

    isolation_test_src = textwrap.dedent(
        f"""\
        import os
        from core.mempalace_manager import MemPalaceManager
        from core.orchestrator import AmityOrchestrator
        import engrams
        from engrams.voice.gemini_tts.engram.worker import GEMINI_VOICES


        def test_engrams_imports_from_temp_copy_after_mempalace():
            assert "PYTHONPATH" not in os.environ
            cwd_real = os.path.realpath(os.getcwd())
            live_real = os.path.realpath({REPO_ROOT!r})
            engrams_real = os.path.realpath(engrams.__file__)
            assert engrams_real.startswith(cwd_real + os.sep)
            assert not engrams_real.startswith(live_real + os.sep)
            assert MemPalaceManager is not None
            assert AmityOrchestrator is not None
            assert len(GEMINI_VOICES) > 0
        """
    )

    verified = mgr.verify_prototype(
        cip_id,
        [
            {
                "path": "src/core/file_utils.py",
                "old": "    Thread-safe via provided lock or an internal path-based lock.",
                "new": "    Thread-safe via provided lock or an internal path-based lock (verified).",
            },
            {
                "path": "tests/test_cip_temp_import_isolation.py",
                "content": isolation_test_src,
            },
        ],
        test_targets=["tests/test_cip_temp_import_isolation.py"],
        run_eval_contracts=True,
    )

    assert verified["verification_passed"] is True, verified.get("failure_reasons")
    assert verified["hard_veto_passed"] is True
    assert verified["status"] == "verified"
    assert verified["temp_dir_cleaned"] is True
    assert verified["report"]["targeted_tests"]["passed"] is True
    assert verified["report"]["targeted_tests"]["passed_count"] == 1
    assert verified["report"]["eval_contracts"]["executed"] is True
    assert verified["report"]["eval_contracts"]["targets"] == ["tests/evals/contracts"]
    assert verified["report"]["eval_contracts"]["passed"] is True
    assert verified["report"]["eval_contracts"]["error_count"] == 0
    assert verified["report"]["eval_contracts"]["failed_count"] == 0
    assert verified["report"]["eval_contracts"]["passed_count"] >= 20
    assert verified["report"]["anti_goodhart_gate"]["passed"] is True

    submitted = mgr.submit_proposal(cip_id)
    assert submitted["status"] == "submitted_for_review"

    # Zero live repo mutation & clean temp directory teardown
    assert _sha256_file(live_file) == live_sha_before
    assert not os.path.exists(proto_only_test)
    git_status_after = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    git_branches_after = subprocess.run(
        ["git", "branch", "--list"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert git_status_after == git_status_before
    assert git_branches_after == git_branches_before
    assert not any(
        name.startswith(f"oa_cip_{cip_id}_")
        for name in os.listdir(tempfile.gettempdir())
    )

