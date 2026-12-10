import os
import sys
import socket
from unittest.mock import MagicMock, patch
import pytest


from tools.system_tool import SystemTool, get_internal_ip


def test_get_internal_ip_udp_probe():
    """Verify get_internal_ip uses routing socket probe when available."""
    mock_socket_instance = MagicMock()
    mock_socket_instance.getsockname.return_value = ("192.168.1.154", 54321)

    with patch("socket.socket") as mock_sock_cls:
        mock_sock_cls.return_value.__enter__.return_value = mock_socket_instance
        ip = get_internal_ip()
        assert ip == "192.168.1.154"
        mock_socket_instance.connect.assert_called_once_with(("8.8.8.8", 80))


def test_get_internal_ip_fallback_to_psutil():
    """Verify get_internal_ip falls back to psutil when socket routing probe fails."""
    class MockSnicAddr:
        def __init__(self, family, address):
            self.family = family
            self.address = address

    class MockStat:
        def __init__(self, isup):
            self.isup = isup

    mock_addrs = {
        "lo": [MockSnicAddr(socket.AF_INET, "127.0.0.1")],
        "docker0": [MockSnicAddr(socket.AF_INET, "172.17.0.1")],
        "enp0s3": [MockSnicAddr(socket.AF_INET, "192.168.1.154")],
    }
    mock_stats = {
        "lo": MockStat(isup=True),
        "docker0": MockStat(isup=True),
        "enp0s3": MockStat(isup=True),
    }

    with patch("socket.socket", side_effect=OSError("Network unreachable")):
        with patch("psutil.net_if_addrs", return_value=mock_addrs):
            with patch("psutil.net_if_stats", return_value=mock_stats):
                ip = get_internal_ip()
                assert ip == "192.168.1.154"


def test_get_internal_ip_fallback_to_hostname():
    """Verify get_internal_ip falls back to socket.gethostbyname if probe and psutil fail."""
    with patch("socket.socket", side_effect=OSError("Network unreachable")):
        with patch("psutil.net_if_addrs", side_effect=Exception("psutil error")):
            with patch("socket.gethostname", return_value="myhost"):
                with patch("socket.gethostbyname", return_value="10.0.0.50"):
                    ip = get_internal_ip()
                    assert ip == "10.0.0.50"


def test_system_tool_platform_info_includes_internal_ip():
    """Verify SystemTool platform_info includes the discovered internal IP."""
    tool = SystemTool(orchestrator=None)
    with patch("tools.system_tool.get_internal_ip", return_value="192.168.1.154"):
        output = tool.execute("platform_info")
        assert "=== Network & Peripherals ===" in output
        assert "Internal IP: 192.168.1.154" in output


def test_system_tool_platform_info_includes_datetime():
    """Verify SystemTool platform_info includes Current Date & Time."""
    from datetime import datetime
    tool = SystemTool(orchestrator=None)
    output = tool.execute("platform_info")
    assert "=== Open Amity ===" in output
    assert "Current Date & Time:" in output
    now = datetime.now()
    assert str(now.year) in output


def test_system_tool_api_key_lifecycle(tmp_path):
    """Verify autonomous API key generation, listing, revocation, and API docs."""
    import re
    agent_id = "test_sys_agent"
    agent_dir = tmp_path / "agents" / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)

    orch = MagicMock()
    orch.agent_id = agent_id

    with patch("config.paths.get_base_dir_for", return_value=str(agent_dir)), \
         patch("config.paths.get_agent_data_dir", return_value=str(agent_dir)):
        tool = SystemTool(orchestrator=orch)

        # 1. Generate key
        gen_out = tool.execute("generate_api_key", name="HomeAssistant")
        assert "=== API Key Successfully Generated ===" in gen_out
        assert "API Key: oa_sec_" in gen_out
        assert "Example cURL Command:" in gen_out
        assert "curl -X POST" in gen_out

        # 2. List keys
        list_out = tool.execute("list_api_keys")
        assert "=== Agent API Keys ===" in list_out
        assert "HomeAssistant" in list_out
        assert "[Active]" in list_out

        # Extract key ID from list output
        m = re.search(r"ID: (key_[a-f0-9]+)", list_out)
        assert m is not None
        key_id = m.group(1)

        # 3. Revoke key
        rev_out = tool.execute("revoke_api_key", key_id=key_id)
        assert f"API key '{key_id}' successfully revoked" in rev_out

        # Verify list shows revoked
        list_out2 = tool.execute("list_api_keys")
        assert "[Revoked]" in list_out2

        # 4. API Docs
        docs_out = tool.execute("api_docs")
        assert "=== Open Amity Pulse Hook API Documentation ===" in docs_out
        assert "POST /api/v1/agents/" in docs_out
        assert "RATE_LIMITED" in docs_out
        assert "PULSE_COLLISION" in docs_out


def test_system_tool_annotations_and_cerebrum_loading():
    """Verify all SystemTool methods have valid annotations and can be inspected without NameError."""
    import inspect
    from typing import get_type_hints
    from tools.system_tool import SystemTool

    for name, member in inspect.getmembers(SystemTool, predicate=callable):
        # get_type_hints eagerly evaluates annotations, replicating Python <=3.13 behavior
        hints = get_type_hints(member)
        assert isinstance(hints, dict)


def test_system_tool_contemplate():
    """Verify System_contemplate declaration, execution, and Cerebrum routing."""
    from core.cerebrum import Cerebrum

    tool = SystemTool(orchestrator=None)

    # 1. Verify commands list
    assert any("contemplate" in cmd for cmd in tool.commands)

    # 2. Verify tool declaration
    declarations = tool.get_tool_declarations()
    contemplate_decl = next((d for d in declarations if d["name"] == "System_contemplate"), None)
    assert contemplate_decl is not None
    assert "contemplat" in contemplate_decl["description"].lower()
    assert contemplate_decl["parameters"]["type"] == "OBJECT"

    # 3. Direct execution
    result = tool.execute("contemplate")
    assert "Contemplation cycle completed" in result

    # 4. Execution with arbitrary args / kwargs (no-op filler behavior)
    result_with_args = tool.execute("contemplate", "thought_arg", notes="planning next move")
    assert "Contemplation cycle completed" in result_with_args

    # 5. Cerebrum routing
    cerebrum = Cerebrum(orchestrator=None)
    cerebrum.register_skill(tool)

    cerebrum_result = cerebrum.execute_tool_call("System_contemplate", {})
    assert "Contemplation cycle completed" in cerebrum_result

    cerebrum_result_kwargs = cerebrum.execute_tool_call("System_contemplate", {"notes": "evaluating options"})
    assert "Contemplation cycle completed" in cerebrum_result_kwargs

    # 6. Under core.low-token-mode, System_contemplate declaration is pruned while other System tools remain
    from types import SimpleNamespace
    ltm_orch = SimpleNamespace(
        settings_manager=SimpleNamespace(get=lambda k, d=None: True if k == "core.low-token-mode" else d),
        cerebrum=None,
    )
    ltm_tool = SystemTool(orchestrator=ltm_orch)
    ltm_names = [d["name"] for d in ltm_tool.get_tool_declarations()]
    assert "System_contemplate" not in ltm_names
    assert "System_sleep" in ltm_names
    assert "System_read_manual" in ltm_names


def test_system_tool_sleep():
    """Verify System_sleep declaration, execution, guardrails, and Cerebrum routing."""
    from core.cerebrum import Cerebrum

    tool = SystemTool(orchestrator=None)

    # 1. Verify commands list
    assert any("sleep" in cmd for cmd in tool.commands)

    # 2. Verify tool declaration
    declarations = tool.get_tool_declarations()
    sleep_decl = next((d for d in declarations if d["name"] == "System_sleep"), None)
    assert sleep_decl is not None
    desc = sleep_decl["description"]
    assert "Memory Consolidation" in desc
    assert "idle" in desc.lower()
    assert "fatigue" in desc.lower()
    assert "pulses" in desc.lower()
    assert sleep_decl["parameters"]["type"] == "OBJECT"
    assert "reason" in sleep_decl["parameters"]["properties"]

    # 3. Direct execution without orchestrator
    result = tool.execute("sleep")
    assert "Sleep cycle initiated" in result
    result_with_reason = tool.execute("sleep", reason="Idle for 2 hours with 60% fatigue")
    assert "Sleep cycle initiated" in result_with_reason
    result_alias = tool.execute("sleep_cycle")
    assert "Sleep cycle initiated" in result_alias

    # 4. Cerebrum routing
    cerebrum = Cerebrum(orchestrator=None)
    cerebrum.register_skill(tool)
    cerebrum_res = cerebrum.execute_tool_call("System_sleep", {})
    assert "Sleep cycle initiated" in cerebrum_res
    cerebrum_res_reason = cerebrum.execute_tool_call("System_sleep", {"reason": "Autonomous rest"})
    assert "Sleep cycle initiated" in cerebrum_res_reason

    # 5. Execution with orchestrator implementing trigger_sleep_cycle
    mock_orch = MagicMock()
    mock_orch._is_sleep_cycle = False
    mock_orch.is_paused = False
    mock_orch.trigger_sleep_cycle.return_value = True

    tool_with_orch = SystemTool(orchestrator=mock_orch)
    res_orch = tool_with_orch.execute("sleep", reason="Test sleep")
    assert "Sleep cycle initiated" in res_orch
    mock_orch.trigger_sleep_cycle.assert_called_once_with(reason="Test sleep")

    # 6. Guardrail: Error when already in sleep cycle
    mock_orch._is_sleep_cycle = True
    res_already_sleeping = tool_with_orch.execute("sleep")
    assert "already in progress" in res_already_sleeping

    # 7. Guardrail: Error when paused
    mock_orch._is_sleep_cycle = False
    mock_orch.is_paused = True
    res_paused = tool_with_orch.execute("sleep")
    assert "Agent is paused" in res_paused


