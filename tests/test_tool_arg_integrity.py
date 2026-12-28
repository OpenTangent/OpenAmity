"""Tests for tool-call JSON argument integrity and no-op write-tool guards."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from core.base_cognitive_worker import parse_tool_call_arguments
from engrams.tools.contacts.engram.tool import ContactsTool
from engrams.tools.mempalace.engram.tool import MemPalaceTool
from engrams.tools.trajectory.engram.tool import TrajectoryTool
from engrams.workers.chatgpt_worker.engram.worker import FunctionCallObject as ChatGptFCO
from engrams.workers.deepseek_worker.engram.worker import FunctionCallObject as DeepSeekFCO
from engrams.workers.openrouter_worker.engram.worker import FunctionCallObject as OpenRouterFCO


def test_parse_tool_call_arguments_valid_and_empty():
    args, err = parse_tool_call_arguments("WhatsApp_send", '{"target": "123", "message": "hi"}')
    assert err is None
    assert args == {"target": "123", "message": "hi"}

    args, err = parse_tool_call_arguments("Trajectory_get_bearings", "")
    assert err is None
    assert args == {}

    args, err = parse_tool_call_arguments("Trajectory_get_bearings", None)
    assert err is None
    assert args == {}

    args, err = parse_tool_call_arguments("Contacts_lookup_contact", {"name": "Amity"})
    assert err is None
    assert args == {"name": "Amity"}


def test_parse_tool_call_arguments_truncated_or_malformed_json():
    truncated = '{"target": "+27821234567", "message": "Long body that got cut off mid-string'
    args, err = parse_tool_call_arguments("WhatsApp_send", truncated)
    assert args == {}
    assert err is not None
    assert "could not be parsed as valid JSON" in err
    assert "WhatsApp_send" in err


def test_parse_tool_call_arguments_non_object_json():
    args, err = parse_tool_call_arguments("Contacts_lookup_contact", '["Amity"]')
    assert args == {}
    assert err is not None
    assert "instead of a JSON object" in err


def test_worker_function_call_objects_carry_parse_error():
    for cls in (OpenRouterFCO, ChatGptFCO, DeepSeekFCO):
        ok = cls("WhatsApp_send", {"target": "1", "message": "hi"})
        assert ok.parse_error is None
        bad = cls("WhatsApp_send", {}, parse_error="Error: malformed JSON")
        assert bad.parse_error == "Error: malformed JSON"


def test_mempalace_update_mirror_rejects_noop_and_surfaces_unknown_keys():
    tool = MemPalaceTool.__new__(MemPalaceTool)
    tool.manager = MagicMock()

    res_empty = tool.execute("update_mirror", perspective="Andrew")
    assert res_empty.startswith("Error:")
    assert "no updatable fields" in res_empty
    tool.manager.update_mirror.assert_not_called()

    res_wrong_key = tool.execute("update_mirror", perspective="Andrew", view="wrong param name")
    assert res_wrong_key.startswith("Error:")
    assert "Unrecognised parameter(s): view" in res_wrong_key
    tool.manager.update_mirror.assert_not_called()

    tool.manager.update_mirror.return_value = {
        "success": True,
        "entry": {"sphere_level": 2, "entity_type": "human"},
    }
    res_mixed = tool.execute(
        "update_mirror",
        perspective="Andrew",
        subjective_view="Updated view",
        extra_typo="oops",
    )
    assert res_mixed.startswith("Successfully updated mirror")
    assert "WARNING: Ignored unrecognised parameter(s): extra_typo." in res_mixed
    tool.manager.update_mirror.assert_called_once()


def test_trajectory_manage_tasks_update_rejects_noop(tmp_path):
    tool = TrajectoryTool.__new__(TrajectoryTool)
    tool.orchestrator = None
    tool.agent_id = "test-agent"
    traj_file = tmp_path / "trajectory.json"
    arch_file = tmp_path / "archive.json"
    tool._get_trajectory_paths = lambda: (str(traj_file), str(arch_file))

    add_res = tool.execute(
        "manage_tasks",
        action="add",
        goal_id="asp_1",
        description="Initial task",
    )
    assert add_res.startswith("Success: Task added with ID ")
    task_id = add_res.split("ID ")[1].rstrip(".")

    noop_res = tool.execute("manage_tasks", action="update", task_id=task_id)
    assert noop_res.startswith("Error: No fields provided to update")

    ok_res = tool.execute(
        "manage_tasks",
        action="update",
        task_id=task_id,
        description="Updated task",
    )
    assert ok_res == f"Success: Task {task_id} updated."


def test_contacts_lookup_surfaces_unknown_parameter():
    tool = ContactsTool.__new__(ContactsTool)
    tool.manager = MagicMock()
    res = tool.execute("lookup_contact", query="Amity")
    assert res.startswith("Error: Please provide phone_number, name, or search_query")
    assert "Unrecognised parameter(s): query." in res


def test_orchestrator_intercepts_tool_parse_error_before_dispatch():
    from core.orchestrator import AmityOrchestrator

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = "test-agent"
    orch._is_executing_tools = False
    orch._is_sleep_cycle = False
    orch._get_interjection_lock = lambda: MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)
    orch._get_pending_interjections = lambda: []
    orch._check_priming_usage = MagicMock()
    orch.get_fatigue = lambda: 0.05
    orch.on_tool_started = MagicMock()
    orch.on_tool_finished = MagicMock()
    orch._append_to_thought_card = MagicMock()
    orch.on_tool_execution_finished = MagicMock()
    orch.cerebrum = MagicMock()
    orch.cerebrum.tools = {}

    bad_call = OpenRouterFCO(
        "WhatsApp_send",
        {},
        parse_error="Error: Tool call arguments for 'WhatsApp_send' could not be parsed as valid JSON",
    )
    orch._async_tool_execution([bad_call], 1)

    orch.cerebrum.execute_tool_call.assert_not_called()
    orch.on_tool_execution_finished.assert_called_once()
    responses, _executed = orch.on_tool_execution_finished.call_args[0]
    assert len(responses) == 1
    assert responses[0][0] == "WhatsApp_send"
    assert "could not be parsed as valid JSON" in responses[0][1]["result"]
