import os
import sys
import shutil
import tempfile
import json
import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")
from unittest.mock import MagicMock


from core.mempalace_manager import MemPalaceManager
from tools.mempalace_tool import MemPalaceTool
from core.settings_manager import SettingsManager


@pytest.fixture
def temp_agent_env(monkeypatch, tmp_path):
    palace_path = str(tmp_path / "mempalace")
    os.makedirs(palace_path, exist_ok=True)
    monkeypatch.setattr("config.paths.get_app_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    monkeypatch.setattr("config.paths.get_mempalace_dir", lambda aid: palace_path)
    monkeypatch.setattr("config.paths.get_config_file", lambda: str(tmp_path / "config.json"))
    return palace_path


def test_apply_identity_delta_autonomous_tool(temp_agent_env, tmp_path, monkeypatch):
    from identity_test_support import signer
    approve = signer(monkeypatch, tmp_path)
    agent_id = "test-agent-evolution"
    agent_dir = tmp_path / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)

    orch = MagicMock()
    orch.agent_id = agent_id
    orch.mempalace_manager = MemPalaceManager(agent_id=agent_id, palace_path=temp_agent_env)

    policy = SettingsManager(agent_id=agent_id)
    policy.set("core.identity_evolution.mode", "signed_approval"); policy.save()
    tool = MemPalaceTool(orchestrator=orch)

    # 1. Unapproved mutation without reference must be rejected
    unapproved_res = tool.execute(
        "apply_identity_delta",
        target_section="core_values",
        delta_type="add",
        content="Intellectual Humility (I readily adapt when presented with sound evidence.)",
        rationale="Conversational alignment with Andrew regarding over-confidence in debugging."
    )
    assert "Error:" in unapproved_res

    # 2. Register human-controlled approval record (untrusted must fail, trusted succeeds)
    content = "Intellectual Humility (I readily adapt when presented with sound evidence.)"
    with pytest.raises(PermissionError):
        orch.mempalace_manager.register_identity_approval(
            target_section="core_values",
            delta_type="add",
            content=content,
            user_id="Andrew"
        )

    approval_ref = approve(orch.mempalace_manager, "core_values", "add", content, user_id="Andrew")

    # 3. Apply delta via tool with valid approval_ref
    res = tool.execute(
        "apply_identity_delta",
        target_section="core_values",
        delta_type="add",
        content=content,
        rationale="Conversational alignment with Andrew regarding over-confidence in debugging.",
        approval_ref=approval_ref
    )

    assert "Successfully applied identity delta to core_values" in res

    # 4. Anti-replay: reusing the same approval_ref must fail
    replay_res = tool.execute(
        "apply_identity_delta",
        target_section="core_values",
        delta_type="add",
        content=content,
        rationale="Conversational alignment with Andrew regarding over-confidence in debugging.",
        approval_ref=approval_ref
    )
    assert "already been used" in replay_res

    # 2. Check settings.json updated
    sm = SettingsManager(agent_id=agent_id)
    cv = sm.get("core.agent.core-values", [])
    assert any("Intellectual Humility" in val for val in cv)

    # 3. Check identity_evolution.json log
    log_path = os.path.join(temp_agent_env, "identity_evolution.json")
    assert os.path.exists(log_path)
    with open(log_path, "r", encoding="utf-8") as f:
        history = json.load(f)
    assert len(history) == 1
    assert history[0]["target_section"] == "core_values"
    assert history[0]["delta_type"] == "add"
    assert "Intellectual Humility" in history[0]["content"]

    # 4. Check identity.txt compiled
    id_path = os.path.join(temp_agent_env, "identity.txt")
    assert os.path.exists(id_path)
    with open(id_path, "r", encoding="utf-8") as f:
        identity_text = f.read()
    assert "Intellectual Humility" in identity_text
    assert "Aspirations:" in identity_text
    assert "Overarching Goals:" not in identity_text
    assert orch.build_system_prompt.called


def test_apply_identity_delta_aspirations_and_legacy_alias(temp_agent_env, tmp_path, monkeypatch):
    from identity_test_support import signer
    approve = signer(monkeypatch, tmp_path)
    agent_id = "test-agent-aspirations-delta"
    agent_dir = tmp_path / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)

    orch = MagicMock()
    orch.agent_id = agent_id
    orch.mempalace_manager = MemPalaceManager(agent_id=agent_id, palace_path=temp_agent_env)

    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.identity_evolution.mode", "autonomous")
    sm.save()

    tool = MemPalaceTool(orchestrator=orch)

    # Tool declarations advertise 'aspirations' and Goal/task ID
    decls = {d["name"]: d for d in tool.get_tool_declarations()}
    assert "'aspirations'" in decls["MemPalace_apply_identity_delta"]["parameters"]["properties"]["target_section"]["description"]
    assert "overarching_goals" not in decls["MemPalace_apply_identity_delta"]["parameters"]["properties"]["target_section"]["description"]
    assert "Goal/task ID" in decls["MemPalace_link_setpoint"]["parameters"]["properties"]["goal_key"]["description"]
    assert "Goal/task ID" in decls["MemPalace_unlink_setpoint"]["parameters"]["properties"]["goal_key"]["description"]

    # Autonomous mode accepts primary 'aspirations' target_section and updates core.agent.overarching-goals
    res_auto = tool.execute(
        "apply_identity_delta",
        target_section="aspirations",
        delta_type="add",
        content="Cultivate Deep Continuity (Bridge insight across multi-session memory)",
        rationale="Sustained synthesis improves partnership.",
        operation_id="op_asp_auto_1",
    )
    assert "Successfully applied identity delta to aspirations" in res_auto

    sm_fresh = SettingsManager(agent_id=agent_id)
    sm_fresh.refresh()
    assert "Cultivate Deep Continuity (Bridge insight across multi-session memory)" in sm_fresh.get("core.agent.overarching-goals", [])

    id_path = os.path.join(temp_agent_env, "identity.txt")
    with open(id_path, "r", encoding="utf-8") as f:
        id_text = f.read()
    assert "Aspirations:" in id_text
    assert "Overarching Goals:" not in id_text
    assert "Cultivate Deep Continuity" in id_text

    # Signed-approval mode works for both 'aspirations' and legacy 'overarching_goals'
    content_signed = "Steward Local Knowledge (Keep insights verifiable and local)"
    ref_new = approve(orch.mempalace_manager, "aspirations", "add", content_signed, user_id="Andrew")
    res_signed = tool.execute(
        "apply_identity_delta",
        target_section="aspirations",
        delta_type="add",
        content=content_signed,
        rationale="Signed approval for aspirations section.",
        approval_ref=ref_new,
    )
    assert "Successfully applied identity delta to aspirations" in res_signed

    content_legacy = "Preserve Backward Compatibility (Support legacy signed approvals)"
    ref_legacy = approve(orch.mempalace_manager, "overarching_goals", "add", content_legacy, user_id="Andrew")
    res_legacy = tool.execute(
        "apply_identity_delta",
        target_section="overarching_goals",
        delta_type="add",
        content=content_legacy,
        rationale="Legacy section alias compatibility check.",
        approval_ref=ref_legacy,
    )
    assert "Successfully applied identity delta to overarching_goals" in res_legacy

    sm_fresh.refresh()
    stored = sm_fresh.get("core.agent.overarching-goals", [])
    assert content_signed in stored
    assert content_legacy in stored


@pytest.fixture
def autonomous_identity_env(tmp_path, monkeypatch):
    import threading

    config = tmp_path / "config"
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda *a: str(config))
    SettingsManager.clear_instances()
    s = SettingsManager(agent_id="autonomous")
    s.set("core.agent.core-values", [])
    s.save()
    palace = tmp_path / "mempalace"
    palace.mkdir()
    m = MemPalaceManager.__new__(MemPalaceManager)
    m.agent_id = "autonomous"
    m.palace_path = str(palace)
    m._cache_lock = threading.RLock()
    m._corpus_revision = 1
    m.morpho_layer = None
    m._sync_identity = lambda: None
    return m, s


def test_default_autonomy_without_admin_or_key(autonomous_identity_env):
    from pathlib import Path

    m, s = autonomous_identity_env
    assert s.get("core.identity_evolution.mode") == "autonomous"
    assert "Successfully applied" in m.apply_identity_delta(
        "core_values",
        "add",
        "Discernment",
        rationale="Repeated evidence favours considered decisions",
        operation_id="deliberate-1",
    )
    assert s.get("core.agent.core-values") == ["Discernment"]
    history = json.loads((Path(m.palace_path) / "identity_evolution.json").read_text())
    assert history[0]["authority"] == "autonomous"
    assert history[0]["before_items"] == [] and history[0]["after_items"] == ["Discernment"]
    assert "already completed" in m.apply_identity_delta(
        "core_values",
        "add",
        "Discernment",
        rationale="Repeated evidence favours considered decisions",
        operation_id="deliberate-1",
    )
    assert "different change" in m.apply_identity_delta(
        "core_values",
        "add",
        "Other",
        rationale="Different",
        operation_id="deliberate-1",
    )


def test_rationale_and_permissions_boundary(autonomous_identity_env):
    m, s = autonomous_identity_env
    assert m.apply_identity_delta("core_values", "add", "Trait").startswith("Error:")
    before = s.get("core")
    assert m.apply_identity_delta("tools", "add", "shell", rationale="I want access").startswith("Error:")
    assert s.get("core") == before


def test_autonomous_modify_retire_and_reversal(autonomous_identity_env):
    m, s = autonomous_identity_env
    for kind, text in [("add", "Old"), ("modify", "Old -> New"), ("retire", "New"), ("add", "New")]:
        assert "Successfully applied" in m.apply_identity_delta(
            "core_values", kind, text, rationale="Deliberate reconsideration"
        )
    assert s.get("core.agent.core-values") == ["New"]


def test_autonomous_failed_commit_recovers(autonomous_identity_env, monkeypatch):
    m, s = autonomous_identity_env
    with monkeypatch.context() as patch:
        patch.setattr(SettingsManager, "save", lambda self: (_ for _ in ()).throw(RuntimeError("interrupted")))
        assert m.apply_identity_delta(
            "core_values", "add", "Trait", rationale="Considered", operation_id="recover"
        ).startswith("Error:")
    m._recover_identity_delta_journal()
    assert s.get("core.agent.core-values") == ["Trait"]
    assert "already completed" in m.apply_identity_delta(
        "core_values", "add", "Trait", rationale="Considered", operation_id="recover"
    )


def test_disabled_mode_blocks_evolution(autonomous_identity_env):
    m, s = autonomous_identity_env
    s.set("core.identity_evolution.mode", "disabled")
    s.save()
    assert "disabled" in m.apply_identity_delta("core_values", "add", "Trait", rationale="Considered")
    assert s.get("core.agent.core-values") == []

