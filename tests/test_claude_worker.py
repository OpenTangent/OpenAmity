import os
import sys
import json
import pytest
from unittest.mock import MagicMock, patch


from core.claude_worker import (
    ClaudeWorker,
    _convert_schema_types,
    _convert_to_anthropic_tool,
    FunctionCallObject
)
from core.settings_manager import SettingsManager


@pytest.fixture(autouse=True)
def mock_anthropic_if_missing(monkeypatch):
    import core.claude_worker
    if core.claude_worker.anthropic is None:
        mock_mod = MagicMock()
        monkeypatch.setattr(core.claude_worker, "anthropic", mock_mod)


def test_convert_schema_types_and_tool():
    genai_tool = {
        "name": "Weather_check",
        "description": "Checks the weather",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "location": {
                    "type": "STRING",
                    "description": "City name"
                },
                "days": {
                    "type": "INTEGER"
                }
            },
            "required": ["location"]
        }
    }
    converted = _convert_to_anthropic_tool(genai_tool)
    assert converted["name"] == "Weather_check"
    assert converted["description"] == "Checks the weather"
    assert converted["input_schema"]["type"] == "object"
    assert converted["input_schema"]["properties"]["location"]["type"] == "string"
    assert converted["input_schema"]["properties"]["days"]["type"] == "integer"
    assert converted["input_schema"]["required"] == ["location"]


def test_claude_worker_initialization(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    # Test without API key
    worker = ClaudeWorker(agent_id="test_claude_agent")
    assert worker.available is False

    # Test with API key
    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker_with_key = ClaudeWorker(agent_id="test_claude_agent")
        assert worker_with_key.available is True
        assert worker_with_key.api_key == "sk-ant-test-key-12345"
        assert worker_with_key.client is not None
        assert worker_with_key.current_model == "claude-fable-5-1"


def test_claude_worker_start_stop_session(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_agent")

        # Test standard model selection (should default to claude-fable-5-1)
        worker.start_session(
            system_instruction="You are Amity.",
            tools=[{"name": "TestTool_test", "description": "A test tool", "parameters": {}}]
        )
        assert worker.running is True
        assert worker.current_model == "claude-fable-5-1"
        assert len(worker.anthropic_tools) == 1
        assert "You are Amity." in worker.sys_instruct
        assert "CRITICAL INSTRUCTION" in worker.sys_instruct
        assert "AUTONOMOUS SPEECH INSTRUCTION" in worker.sys_instruct

        worker.stop_session()
        assert worker.running is False
        assert worker.history == []
        assert len(worker.consumed_tool_use_ids) == 0

        # Test low-token model selection (should default to claude-haiku-5-5)
        with patch.object(SettingsManager, "get", lambda self, key, default=None: True if key == "core.low-token-mode" else default):
            worker.start_session(system_instruction="Low token session")
            assert worker.current_model == "claude-haiku-5-5"
            worker.stop_session()


def test_claude_worker_streaming_thought_thinking_and_tool_calls(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_agent")
        worker.start_session(
            system_instruction="Test system prompt",
            tools=[
                {"name": "Tool1", "description": "Tool 1", "parameters": {}},
                {"name": "Weather_check", "description": "Check weather", "parameters": {"type": "OBJECT", "properties": {"location": {"type": "STRING"}}}}
            ]
        )

        # Mock stream message
        mock_thinking_block = MagicMock()
        mock_thinking_block.type = "thinking"
        mock_thinking_block.thinking = "Let's analyze the user's location request carefully."

        mock_text_block = MagicMock()
        mock_text_block.type = "text"
        mock_text_block.text = "I will check the weather for Cape Town."

        mock_tool_block = MagicMock()
        mock_tool_block.type = "tool_use"
        mock_tool_block.id = "toolu_01Axyz987"
        mock_tool_block.name = "Weather_check"
        mock_tool_block.input = {"location": "Cape Town"}

        mock_final_msg = MagicMock()
        mock_final_msg.content = [mock_thinking_block, mock_text_block, mock_tool_block]
        mock_final_msg.usage = MagicMock()
        mock_final_msg.usage.input_tokens = 1500
        mock_final_msg.usage.output_tokens = 320
        mock_final_msg.usage.cache_read_input_tokens = 3500
        mock_final_msg.usage.cache_creation_input_tokens = 500

        # Mock stream context manager
        mock_stream = MagicMock()
        mock_stream.text_stream = ["I will check ", "the weather for Cape Town."]
        mock_stream.get_final_message.return_value = mock_final_msg
        mock_stream.__enter__.return_value = mock_stream
        mock_stream.__exit__.return_value = None

        captured_kwargs = {}

        def mock_stream_method(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_stream

        worker.client.messages.stream = MagicMock(side_effect=mock_stream_method)

        received_thought = []
        received_tools = []
        received_tokens = []

        worker.thought_received.connect(lambda t, f: (received_thought.append(t), received_tools.append(f)))
        worker.tokens_consumed.connect(lambda tok: received_tokens.append(tok))

        # Process thought synchronously for test
        worker._process_thought(prompt="What's the weather in Cape Town?", image_path=None, yolo=False)

        # Verify prompt caching in kwargs
        assert captured_kwargs["model"] == "claude-fable-5-1"
        assert captured_kwargs["max_tokens"] == 16384
        assert isinstance(captured_kwargs["system"], list)
        assert captured_kwargs["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert "Test system prompt" in captured_kwargs["system"][0]["text"]

        # Verify adaptive thinking defaults to "low" effort with summarized display
        assert captured_kwargs.get("thinking") == {"type": "adaptive", "display": "summarized"}
        assert captured_kwargs.get("output_config") == {"effort": "low"}

        # Verify tools payload has 1h ephemeral cache control on the last tool
        assert "tools" in captured_kwargs
        assert len(captured_kwargs["tools"]) == 2
        assert "cache_control" not in captured_kwargs["tools"][0]
        assert captured_kwargs["tools"][1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

        # Verify emitted thoughts combine thinking blocks and text blocks
        assert len(received_thought) == 1
        assert "Let's analyze the user's location request carefully." in received_thought[0]
        assert "I will check the weather for Cape Town." in received_thought[0]

        # Verify function call extraction
        assert len(received_tools) == 1
        assert len(received_tools[0]) == 1
        assert received_tools[0][0].name == "Weather_check"
        assert received_tools[0][0].args == {"location": "Cape Town"}

        # Verify token accounting isolating delta tokens (output + turn input)
        # "What's the weather in Cape Town?" block has 62 chars -> int(62 / 4) = 15
        # Total tokens = 320 output + 15 input = 335
        assert received_tokens == [335]

        # Verify assistant message in history contains full content blocks
        assert len(worker.history) == 2  # user + assistant
        assistant_msg = worker.history[1]
        assert assistant_msg["role"] == "assistant"
        assert assistant_msg["content"] == [mock_thinking_block, mock_text_block, mock_tool_block]

        # Now test sending function response
        mock_final_msg_step2 = MagicMock()
        mock_final_msg_step2.content = [MagicMock(type="text", text="The temperature in Cape Town is 21C.")]
        mock_final_msg_step2.usage = MagicMock(input_tokens=200, output_tokens=50, cache_read_input_tokens=5000, cache_creation_input_tokens=0)

        mock_stream_step2 = MagicMock()
        mock_stream_step2.text_stream = ["The temperature in Cape Town is 21C."]
        mock_stream_step2.get_final_message.return_value = mock_final_msg_step2
        mock_stream_step2.__enter__.return_value = mock_stream_step2
        mock_stream_step2.__exit__.return_value = None

        worker.client.messages.stream = MagicMock(return_value=mock_stream_step2)

        def synchronous_thread(target, args=(), kwargs=None, daemon=None):
            m = MagicMock()
            m.start = lambda: target(*args, **(kwargs or {}))
            return m

        with patch("threading.Thread", side_effect=synchronous_thread):
            worker.send_function_response("Weather_check", {"temperature": "21C", "condition": "Sunny", "media": "some_media_data"})

        # Verify tool response added to history
        assert len(worker.history) == 4  # user + assistant + user(tool_result) + assistant
        tool_user_msg = worker.history[2]
        assert tool_user_msg["role"] == "user"
        assert len(tool_user_msg["content"]) == 1
        assert tool_user_msg["content"][0]["type"] == "tool_result"
        assert tool_user_msg["content"][0]["tool_use_id"] == "toolu_01Axyz987"
        
        parsed_res = json.loads(tool_user_msg["content"][0]["content"])
        assert parsed_res["temperature"] == "21C"
        assert "media" not in parsed_res  # media stripped


def test_claude_send_function_responses_multiple(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_agent")
        worker.start_session(system_instruction="Test multiple tools")

        # Mock assistant message with 2 tool calls
        tc1 = MagicMock()
        tc1.type = "tool_use"
        tc1.id = "toolu_01_a"
        tc1.name = "ToolA"
        tc1.input = {"a": 1}

        tc2 = MagicMock()
        tc2.type = "tool_use"
        tc2.id = "toolu_02_b"
        tc2.name = "ToolB"
        tc2.input = {"b": 2}

        worker.history.append({"role": "assistant", "content": [tc1, tc2]})

        mock_stream = MagicMock()
        mock_stream.text_stream = ["All done!"]
        mock_stream.get_final_message.return_value = MagicMock(
            content=[MagicMock(type="text", text="All done!")],
            usage=MagicMock(input_tokens=100, output_tokens=20, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        )
        mock_stream.__enter__.return_value = mock_stream
        mock_stream.__exit__.return_value = None
        worker.client.messages.stream = MagicMock(return_value=mock_stream)

        def synchronous_thread(target, args=(), kwargs=None, daemon=None):
            m = MagicMock()
            m.start = lambda: target(*args, **(kwargs or {}))
            return m

        with patch("threading.Thread", side_effect=synchronous_thread):
            worker.send_function_responses([
                ("ToolA", {"result": "ok_a"}),
                ("ToolB", {"result": "ok_b"})
            ])

        # Verify both tool results are packaged together in the next user message
        assert len(worker.history) == 3
        tool_user_msg = worker.history[1]
        assert tool_user_msg["role"] == "user"
        assert len(tool_user_msg["content"]) == 2
        assert tool_user_msg["content"][0]["tool_use_id"] == "toolu_01_a"
        assert tool_user_msg["content"][1]["tool_use_id"] == "toolu_02_b"


def test_claude_reformulate_query(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_agent")

        mock_resp = MagicMock()
        mock_resp.content = [MagicMock(text="What is the weather in Cape Town today?")]

        worker.client.messages.create = MagicMock(return_value=mock_resp)

        history = [("User", "I am in Cape Town."), ("Agent", "Howzit!")]
        result = worker.reformulate_query("What is the weather like here today?", history)
        assert result == "What is the weather in Cape Town today?"
        
        # Verify it used claude-haiku-4-5
        call_kwargs = worker.client.messages.create.call_args[1]
        assert call_kwargs["model"] == "claude-haiku-4-5"


def test_orchestrator_claude_worker_init(monkeypatch, tmp_path):
    from core.orchestrator import AmityOrchestrator
    from core.claude_worker import ClaudeWorker

    agent_dir = tmp_path / "agents" / "test_claude_orch_agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(agent_dir))

    sm = SettingsManager(agent_id="test_claude_orch_agent")
    sm.set("core.api-provider", "claude")
    sm.save()
    sm.set_env("CLAUDE_API_KEY", "sk-ant-orch-key")

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = "test_claude_orch_agent"
    orch.settings_manager = sm
    orch.gemini_worker = None
    orch.handle_gemini_thought = MagicMock()
    orch.add_fatigue = MagicMock()
    orch.handle_gemini_speech = MagicMock()
    orch.handle_gemini_error = MagicMock()
    orch.cerebrum = MagicMock()
    orch.cerebrum.get_all_tool_declarations.return_value = []
    orch.system_prompt = "Test system prompt"

    orch.init_worker()
    assert isinstance(orch.gemini_worker, ClaudeWorker)
    assert orch.gemini_worker.api_key == "sk-ant-orch-key"
    assert orch.gemini_worker.available is True
    assert orch.gemini_worker.running is True
    assert orch.gemini_worker.current_model == "claude-fable-5-1"


def test_claude_api_error_rolls_back_user_message(monkeypatch, tmp_path):
    """Verify that a failed API call doesn't leave a dangling user message in history."""
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_agent")
        worker.start_session(system_instruction="Test error handling")

        assert len(worker.history) == 0

        # Make the stream call raise an exception
        worker.client.messages.stream = MagicMock(
            side_effect=Exception("Connection timeout"))

        received_errors = []
        worker.error_occurred.connect(lambda err: received_errors.append(err))

        # Process thought synchronously
        worker._process_thought(
            prompt="This should fail", image_path=None, yolo=False)

        # History should be empty — the dangling user message must be rolled back
        assert len(worker.history) == 0
        assert worker.is_processing is False
        assert len(received_errors) == 1
        assert "Connection timeout" in received_errors[0]


def test_claude_configurable_thinking_effort(monkeypatch, tmp_path):
    """Verify that output_config.effort is read from settings."""
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_agent")

        # Configure custom effort level via settings
        def custom_get(key, default=None):
            if key == "core.claude.thinking-effort":
                return "max"
            return default
        with patch.object(SettingsManager, "get", side_effect=custom_get):
            worker.start_session(system_instruction="Max effort test")

            mock_final_msg = MagicMock()
            mock_final_msg.content = [MagicMock(type="text", text="Deep thought.")]
            mock_final_msg.usage = MagicMock(
                input_tokens=100, output_tokens=50,
                cache_read_input_tokens=0, cache_creation_input_tokens=0)

            mock_stream = MagicMock()
            mock_stream.text_stream = ["Deep thought."]
            mock_stream.get_final_message.return_value = mock_final_msg
            mock_stream.__enter__.return_value = mock_stream
            mock_stream.__exit__.return_value = None

            captured_kwargs = {}

            def mock_stream_method(**kwargs):
                captured_kwargs.update(kwargs)
                return mock_stream

            worker.client.messages.stream = MagicMock(side_effect=mock_stream_method)

            worker._process_thought(prompt="Think hard", image_path=None, yolo=False)

            assert captured_kwargs["output_config"]["effort"] == "max"


def test_claude_worker_reconcile_unfulfilled_tool_calls(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_agent")
        worker.start_session(system_instruction="Test prompt")

        # Simulate assistant message with unfulfilled tool_use in history
        tc1 = MagicMock()
        tc1.type = "tool_use"
        tc1.id = "toolu_pending_1"
        tc1.name = "Terminal_check_status"
        tc1.input = {"task_id": "4"}

        worker.history.append({
            "role": "assistant",
            "content": [tc1]
        })

        mock_stream = MagicMock()
        mock_stream.text_stream = ["I am ready."]
        mock_stream.get_final_message.return_value = MagicMock(
            content=[MagicMock(type="text", text="I am ready.")],
            usage=MagicMock(input_tokens=50, output_tokens=10, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        )
        mock_stream.__enter__.return_value = mock_stream
        mock_stream.__exit__.return_value = None

        captured_kwargs = {}
        def mock_stream_method(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_stream

        worker.client.messages.stream = MagicMock(side_effect=mock_stream_method)

        # Send new user prompt (broken loop scenario)
        worker._process_thought(prompt="What is the latest status?", image_path=None, yolo=False)

        # Check consumed IDs
        assert "toolu_pending_1" in worker.consumed_tool_use_ids

        # Verify messages passed to Claude (non-mutating outbound payload) and updated history
        messages = captured_kwargs["messages"]
        assert len(messages) == 2  # initial assistant + user (with dummy tool result + text)
        assert len(worker.history) == 3  # initial assistant + user + response assistant
        user_msg = messages[1]
        assert user_msg["role"] == "user"
        assert len(user_msg["content"]) == 2
        # First block must be tool_result
        assert user_msg["content"][0]["type"] == "tool_result"
        assert user_msg["content"][0]["tool_use_id"] == "toolu_pending_1"
        assert "[Action cancelled or interrupted by system]" in user_msg["content"][0]["content"]
        # Second block is the new prompt text
        assert user_msg["content"][1]["type"] == "text"
        assert user_msg["content"][1]["text"] == "What is the latest status?"


def test_claude_worker_reconcile_partial_tool_calls(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_agent")
        worker.start_session(system_instruction="Test prompt")

        tc1 = MagicMock()
        tc1.type = "tool_use"
        tc1.id = "toolu_part_1"
        tc1.name = "ToolA"
        tc1.input = {}

        tc2 = MagicMock()
        tc2.type = "tool_use"
        tc2.id = "toolu_part_2"
        tc2.name = "ToolB"
        tc2.input = {}

        worker.history.append({
            "role": "assistant",
            "content": [tc1, tc2]
        })

        mock_stream = MagicMock()
        mock_stream.text_stream = ["OK"]
        mock_stream.get_final_message.return_value = MagicMock(
            content=[MagicMock(type="text", text="OK")],
            usage=MagicMock(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        )
        mock_stream.__enter__.return_value = mock_stream
        mock_stream.__exit__.return_value = None

        captured_kwargs = {}
        def mock_stream_method(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_stream

        worker.client.messages.stream = MagicMock(side_effect=mock_stream_method)

        # Only answer ToolA
        def synchronous_thread(target, args=(), kwargs=None, daemon=None):
            m = MagicMock()
            m.start = lambda: target(*args, **(kwargs or {}))
            return m

        with patch("threading.Thread", side_effect=synchronous_thread):
            worker.send_function_responses([("ToolA", {"result": "success"})])

        assert "toolu_part_1" in worker.consumed_tool_use_ids
        assert "toolu_part_2" in worker.consumed_tool_use_ids

        messages = captured_kwargs["messages"]
        user_msg = messages[1]
        assert user_msg["role"] == "user"
        assert len(user_msg["content"]) == 2
        tool_ids = [block["tool_use_id"] for block in user_msg["content"]]
        assert "toolu_part_1" in tool_ids
        assert "toolu_part_2" in tool_ids


def test_claude_worker_light_model_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_agent")
        worker.start_session(system_instruction="Test prompt")
        assert worker.current_model == "claude-fable-5-1"
        assert worker.light_model == "claude-haiku-4-5"

        attempted_models = []
        mock_stream = MagicMock()
        mock_stream.text_stream = ["Fallback succeeded"]
        mock_stream.get_final_message.return_value = MagicMock(
            content=[MagicMock(type="text", text="Fallback succeeded")],
            usage=MagicMock(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        )
        mock_stream.__enter__.return_value = mock_stream
        mock_stream.__exit__.return_value = None

        def mock_stream_method(**kwargs):
            model = kwargs.get("model")
            attempted_models.append(model)
            if model == worker.primary_model:
                raise Exception("Primary model overloaded (529)")
            return mock_stream

        worker.client.messages.stream = MagicMock(side_effect=mock_stream_method)

        emitted_thoughts = []
        worker.thought_received.connect(lambda text, tools: emitted_thoughts.append(text))

        worker._process_thought(prompt="Hello", image_path=None, yolo=False)

        assert attempted_models == ["claude-fable-5-1", "claude-haiku-4-5"]
        assert worker.current_model == "claude-haiku-4-5"
        assert len(emitted_thoughts) == 1
        assert "Fallback succeeded" in emitted_thoughts[0]


def test_claude_send_function_responses_with_media_attachment(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    img_file = tmp_path / "test_image.jpg"
    img_file.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00\xff\xdb")

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_agent")
        worker.start_session(system_instruction="Test media tool response")

        tc = MagicMock()
        tc.type = "tool_use"
        tc.id = "toolu_media_123"
        tc.name = "Media_generate"
        tc.input = {"prompt": "A sunset"}
        worker.history.append({"role": "assistant", "content": [tc]})

        captured_parts = []
        def synchronous_thread(target, args=(), kwargs=None, daemon=None):
            m = MagicMock()
            m.start = lambda: captured_parts.extend(args[0] if args else [])
            return m

        with patch("threading.Thread", side_effect=synchronous_thread):
            worker.send_function_responses([
                ("Media_generate", {
                    "result": f"Successfully generated and saved image to {str(img_file)}",
                    "media": [str(img_file)]
                })
            ])

        assert len(captured_parts) == 2
        # First part is tool_result
        assert captured_parts[0]["type"] == "tool_result"
        parsed = json.loads(captured_parts[0]["content"])
        assert "media" not in parsed
        assert "Successfully generated and saved image" in parsed["result"]

        # Second part is base64 image
        assert captured_parts[1]["type"] == "image"
        assert captured_parts[1]["source"]["type"] == "base64"
        assert captured_parts[1]["source"]["media_type"] == "image/jpeg"
        assert len(captured_parts[1]["source"]["data"]) > 0


def test_claude_send_function_responses_low_token_skips_media(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    img_file = tmp_path / "test_image.jpg"
    img_file.write_bytes(b"dummy")

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_agent")
        worker.settings.set("core.low-token-mode", True)
        worker.start_session(system_instruction="Test low token mode")

        tc = MagicMock()
        tc.type = "tool_use"
        tc.id = "toolu_media_low"
        tc.name = "Media_generate"
        tc.input = {"prompt": "A sunset"}
        worker.history.append({"role": "assistant", "content": [tc]})

        captured_parts = []
        def synchronous_thread(target, args=(), kwargs=None, daemon=None):
            m = MagicMock()
            m.start = lambda: captured_parts.extend(args[0] if args else [])
            return m

        with patch("threading.Thread", side_effect=synchronous_thread):
            worker.send_function_responses([
                ("Media_generate", {
                    "result": "Saved image",
                    "media": [str(img_file)]
                })
            ])

        assert len(captured_parts) == 2
        assert captured_parts[0]["type"] == "tool_result"
        assert captured_parts[1]["type"] == "text"
        assert "skipped: Low Token Mode is active" in captured_parts[1]["text"]


def test_claude_send_function_responses_with_pdf_document(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    pdf_file = tmp_path / "paper.pdf"
    pdf_file.write_bytes(b"%PDF-1.7 Claude PDF test")

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_agent")
        worker.start_session(system_instruction="Test claude pdf response")

        tc = MagicMock()
        tc.type = "tool_use"
        tc.id = "toolu_pdf_123"
        tc.name = "Media_read"
        tc.input = {"file_path": "paper.pdf"}
        worker.history.append({"role": "assistant", "content": [tc]})

        captured_parts = []
        def synchronous_thread(target, args=(), kwargs=None, daemon=None):
            m = MagicMock()
            m.start = lambda: captured_parts.extend(args[0] if args else [])
            return m

        with patch("threading.Thread", side_effect=synchronous_thread):
            worker.send_function_responses([
                ("Media_read", {
                    "result": f"Successfully attached {str(pdf_file)}",
                    "media": [str(pdf_file)]
                })
            ])

        assert len(captured_parts) == 2
        assert captured_parts[0]["type"] == "tool_result"
        assert captured_parts[1]["type"] == "document"
        assert captured_parts[1]["source"]["type"] == "base64"
        assert captured_parts[1]["source"]["media_type"] == "application/pdf"
        assert captured_parts[1]["source"]["data"] != ""


def test_claude_worker_media_culling(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_agent")
        worker.start_session(system_instruction="Test culling")

        worker.history = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Turn 0"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA"}},
                    {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "BBB"}}
                ]
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Resp 0"}]},
            {"role": "user", "content": [{"type": "text", "text": "Turn 1"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Resp 1"}]},
            {"role": "user", "content": [{"type": "text", "text": "Turn 2"}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Recent"},
                    {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "CCC"}}
                ]
            }
        ]

        worker._cull_media_from_history()

        culled_blocks = worker.history[0]["content"]
        assert culled_blocks[0]["text"] == "Turn 0"
        assert "[Culled " in culled_blocks[1]["text"]
        assert "Media_read" in culled_blocks[1]["text"]
        assert "[Culled " in culled_blocks[2]["text"]
        assert "Media_read" in culled_blocks[2]["text"]

        recent_blocks = worker.history[5]["content"]
        assert recent_blocks[1]["type"] == "document"


def test_claude_worker_usage_reported_cache_and_429_only_fallback(monkeypatch, tmp_path):
    """Regression test for Fix 4(c): ClaudeWorker emits TurnUsage with cache read/write,
    wires contemplate cache-miss tracking, and gates fallback strictly on 429/overloaded."""
    from types import SimpleNamespace
    from core.base_cognitive_worker import TurnUsage

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_4c")
        worker.start_session(system_instruction="Test prompt")

        # 1. Verify TurnUsage with cache_read + cache_creation + preserved fatigue_delta
        final_msg = MagicMock()
        final_msg.content = [SimpleNamespace(type="text", text="Answer with cache.")]
        final_msg.usage = SimpleNamespace(
            input_tokens=1200,
            cache_read_input_tokens=8000,
            cache_creation_input_tokens=400,
            output_tokens=250,
        )
        stream = MagicMock()
        stream.text_stream = ["Answer with cache."]
        stream.get_final_message.return_value = final_msg
        stream.__enter__.return_value = stream
        stream.__exit__.return_value = None
        worker.client.messages.stream = MagicMock(return_value=stream)

        usages = []
        fatigues = []
        worker.usage_reported.connect(lambda u: usages.append(u))
        worker.tokens_consumed.connect(lambda t: fatigues.append(t))

        worker._process_thought(prompt="Hello Claude", image_path=None, yolo=False)

        assert len(usages) == 1
        u = usages[0]
        assert isinstance(u, TurnUsage)
        assert u.provider_id == "claude"
        assert u.uncached_input_tokens == 1200
        assert u.cached_read_tokens == 8000
        assert u.cache_write_tokens == 400
        assert u.prompt_tokens == 9600
        assert u.output_tokens == 250
        assert u.total_api_tokens == 9850
        # claude-fable-5-1 (1h static TTL): 1200 + round(2.0*400)=800 + round(0.025*8000)=200 + 250 = 2450
        assert u.effective_billed_tokens == 2450
        assert u.estimated is False
        assert fatigues == [u.fatigue_delta_tokens]
        assert u.fatigue_delta_tokens > 250

        # 2. System_contemplate with cached_read == 0 records cache-miss tokens
        final_msg_miss = MagicMock()
        final_msg_miss.content = [SimpleNamespace(type="text", text="Deep answer.")]
        final_msg_miss.usage = SimpleNamespace(
            input_tokens=5000,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=1000,
            output_tokens=600,
        )
        stream.get_final_message.return_value = final_msg_miss
        worker.set_turn_effort_override("high")
        worker._process_thought(prompt="Reflect deeply", image_path=None, yolo=False)
        assert worker.consume_cache_miss_tokens() == 5000

        # 3. Non-429 transient error (HTTP 500) must NOT fall back to light_model
        attempted_500 = []
        errors_500 = []
        worker.error_occurred.connect(lambda err: errors_500.append(err))

        def fail_500(**kwargs):
            attempted_500.append(kwargs.get("model"))
            raise Exception("500 Internal Server Error")

        worker.client.messages.stream = MagicMock(side_effect=fail_500)
        worker._process_thought(prompt="Transient failure", image_path=None, yolo=False)

        assert attempted_500 == [worker.primary_model]
        assert worker.current_model == worker.primary_model
        assert len(errors_500) == 1
        assert "500" in errors_500[0]

        # 4. HTTP 429 rate-limit error DOES fall back to light_model
        attempted_429 = []

        def fail_429_then_ok(**kwargs):
            m = kwargs.get("model")
            attempted_429.append(m)
            if m == worker.primary_model:
                raise Exception("429 rate_limit_error: Too many requests")
            return stream

        worker.client.messages.stream = MagicMock(side_effect=fail_429_then_ok)
        worker._process_thought(prompt="Rate limited turn", image_path=None, yolo=False)

        assert attempted_429 == [worker.primary_model, worker.light_model]
        assert worker.current_model == worker.light_model


# ============================================================================
# Sprint 1: Adaptive Thinking, Lowest Mode, 1h Cache, Sorting & Safety Fixes
# ============================================================================


@pytest.mark.parametrize(
    "model_name,effort,expected_thinking,expected_output_config",
    [
        # Adaptive-thinking models (4.6+/4.7+/5.x) with effort in low/medium/high/max
        ("claude-opus-4-6", "low", {"type": "adaptive", "display": "summarized"}, {"effort": "low"}),
        ("claude-sonnet-4-6", "medium", {"type": "adaptive", "display": "summarized"}, {"effort": "medium"}),
        ("claude-opus-4-7", "high", {"type": "adaptive", "display": "summarized"}, {"effort": "high"}),
        ("claude-opus-4-8", "max", {"type": "adaptive", "display": "summarized"}, {"effort": "max"}),
        ("claude-haiku-5-5", "low", {"type": "adaptive", "display": "summarized"}, {"effort": "low"}),
        ("claude-opus-5", "medium", {"type": "adaptive", "display": "summarized"}, {"effort": "medium"}),
        ("claude-sonnet-5", "high", {"type": "adaptive", "display": "summarized"}, {"effort": "high"}),
        ("claude-fable-5-1", "max", {"type": "adaptive", "display": "summarized"}, {"effort": "max"}),
        ("claude-mythos-5", "low", {"type": "adaptive", "display": "summarized"}, {"effort": "low"}),
        # Legacy extended-thinking-only models (4.5 and earlier)
        ("claude-haiku-4-5", "low", None, {"effort": "low"}),
        ("claude-sonnet-4-5", "medium", None, {"effort": "medium"}),
        ("claude-opus-4-5", "high", None, {"effort": "high"}),
        ("claude-3-7-sonnet-20250219", "low", None, {"effort": "low"}),
        # Lowest mode when effort is off/none/disabled
        ("claude-sonnet-5-5", "off", {"type": "between_tools"}, None),
        ("claude-opus-5-5", "off", {"type": "adaptive", "display": "summarized"}, {"effort": "low"}),
        ("claude-fable-5-1", "none", {"type": "adaptive", "display": "summarized"}, {"effort": "low"}),
        ("claude-mythos-5", "disabled", {"type": "adaptive", "display": "summarized"}, {"effort": "low"}),
        # Models that DO allow thinking={"type": "disabled"}
        ("claude-opus-5", "off", {"type": "disabled"}, None),
        ("claude-sonnet-5", "off", {"type": "disabled"}, None),
        ("claude-haiku-5-5", "off", {"type": "disabled"}, None),
        ("claude-opus-4-8", "off", {"type": "disabled"}, None),
        ("claude-sonnet-4-6", "none", {"type": "disabled"}, None),
        ("claude-haiku-4-5", "disabled", {"type": "disabled"}, None),
    ],
)
def test_claude_adaptive_thinking_and_lowest_mode_matrix(
    monkeypatch, tmp_path, model_name, effort, expected_thinking, expected_output_config
):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_matrix")
        worker.settings.set("core.claude.model", model_name)
        worker.settings.set("core.claude.thinking-level", effort)
        worker.settings.save()
        worker.start_session(system_instruction="Matrix test")

        final_msg = MagicMock()
        final_msg.content = [MagicMock(type="text", text="OK")]
        final_msg.usage = MagicMock(
            input_tokens=50, output_tokens=10,
            cache_read_input_tokens=0, cache_creation_input_tokens=0,
        )
        stream = MagicMock()
        stream.text_stream = ["OK"]
        stream.get_final_message.return_value = final_msg
        stream.__enter__.return_value = stream
        stream.__exit__.return_value = None

        captured_kwargs = {}
        worker.client.messages.stream = MagicMock(
            side_effect=lambda **kw: (captured_kwargs.update(kw), stream)[1]
        )

        worker._process_thought(prompt="Ping", image_path=None, yolo=False)

        assert captured_kwargs.get("thinking") == expected_thinking
        assert captured_kwargs.get("output_config") == expected_output_config
        expected_max_tokens = 32768 if effort in ("high", "max") else 16384
        assert captured_kwargs["max_tokens"] == expected_max_tokens


def test_claude_deterministic_tool_and_schema_sorting(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    nested = _convert_schema_types({
        "properties": {
            "z_key": {"type": "STRING"},
            "a_key": {"type": "INTEGER"},
        },
        "type": "OBJECT",
        "required": ["z_key"],
    })
    assert list(nested.keys()) == ["properties", "required", "type"]
    assert list(nested["properties"].keys()) == ["a_key", "z_key"]

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_sort")
        tools = [
            {"name": "Zeta_tool", "description": "Z", "parameters": {"type": "OBJECT", "properties": {"b": {"type": "STRING"}, "a": {"type": "STRING"}}}},
            {"name": "Alpha_tool", "description": "A", "parameters": {}},
            {"name": "Mid_tool", "description": "M", "parameters": {}},
        ]
        worker.start_session(system_instruction="Sort tools", tools=tools)
        assert [t["name"] for t in worker.anthropic_tools] == ["Alpha_tool", "Mid_tool", "Zeta_tool"]
        zeta = worker.anthropic_tools[2]
        assert list(zeta["input_schema"]["properties"].keys()) == ["a", "b"]


def test_claude_reformulate_query_skips_thinking_block_and_uses_safe_thinking(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_reformulate")

        # 1. Leading ThinkingBlock must not raise AttributeError
        from types import SimpleNamespace
        worker.client.messages.create = MagicMock(
            return_value=SimpleNamespace(
                content=[
                    SimpleNamespace(type="thinking", thinking="Internal reasoning"),
                    SimpleNamespace(type="redacted_thinking", data="opaque"),
                    SimpleNamespace(type="text", text="  Standalone query  "),
                ]
            )
        )
        worker.settings.set("core.claude.light-model", "claude-fable-5-1")
        worker.settings.save()
        out = worker.reformulate_query("it?", [("User", "Tell me about Mars")])
        assert out == "Standalone query"
        kw = worker.client.messages.create.call_args.kwargs
        assert kw["thinking"] == {"type": "adaptive"}
        assert kw["output_config"] == {"effort": "low"}
        assert kw["max_tokens"] >= 1024

        # 2. Legacy light model uses thinking={"type": "disabled"} and max_tokens=100
        worker.settings.set("core.claude.light-model", "claude-haiku-4-5")
        worker.settings.save()
        out2 = worker.reformulate_query("it?", [("User", "Mars")])
        assert out2 == "Standalone query"
        kw2 = worker.client.messages.create.call_args.kwargs
        assert kw2["thinking"] == {"type": "disabled"}
        assert kw2["max_tokens"] == 100


def test_claude_get_session_history_skips_sdk_thinking_blocks(monkeypatch, tmp_path):
    from types import SimpleNamespace
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_hist")
        worker.history = [
            {
                "role": "assistant",
                "content": [
                    SimpleNamespace(type="thinking", thinking="SECRET CHAIN OF THOUGHT"),
                    SimpleNamespace(type="redacted_thinking", data="opaque_blob"),
                    SimpleNamespace(type="text", text="Visible reply"),
                ],
            }
        ]
        exported = worker.get_session_history()
        assert len(exported) == 1
        assert exported[0]["content"] == "Visible reply"
        assert "SECRET CHAIN OF THOUGHT" not in exported[0]["content"]


def test_claude_fake_tool_sanitization_preserves_thinking_history(monkeypatch, tmp_path):
    from types import SimpleNamespace
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_faketool")
        worker.start_session(system_instruction="Fake tool test")

        fake_txt = '[Tool invocation: Terminal_run({"cmd": "ls"})]'
        th_blk = SimpleNamespace(type="thinking", thinking="Thinking...")
        txt_blk = SimpleNamespace(type="text", text=fake_txt)
        orig_blocks = [th_blk, txt_blk]

        final_msg = MagicMock()
        final_msg.content = orig_blocks
        final_msg.usage = MagicMock(
            input_tokens=50, output_tokens=20,
            cache_read_input_tokens=0, cache_creation_input_tokens=0,
        )
        stream = MagicMock()
        stream.text_stream = [fake_txt]
        stream.get_final_message.return_value = final_msg
        stream.__enter__.return_value = stream
        stream.__exit__.return_value = None
        worker.client.messages.stream = MagicMock(return_value=stream)

        # Case 1: ThinkingBlock present -> self.history[-1]["content"] must NOT be mutated
        worker._process_thought(prompt="Run ls", image_path=None, yolo=False)
        assert worker.history[-1]["content"] is orig_blocks

        # Case 2: No ThinkingBlock -> self.history[-1]["content"] IS sanitized
        no_th_blocks = [SimpleNamespace(type="text", text=fake_txt)]
        final_msg.content = no_th_blocks
        worker._process_thought(prompt="Run ls again", image_path=None, yolo=False)
        assert worker.history[-1]["content"] is not no_th_blocks
        assert worker.history[-1]["content"][0]["type"] == "text"
        assert "[Tool invocation:" not in worker.history[-1]["content"][0]["text"]


def test_claude_ephemeral_deliberation_always_thinking_headroom_and_no_cache_control(monkeypatch, tmp_path):
    from types import SimpleNamespace
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key-12345"):
        worker = ClaudeWorker(agent_id="test_claude_ephemeral")
        worker.client.messages.create = MagicMock(
            return_value=SimpleNamespace(
                content=[
                    SimpleNamespace(type="thinking", thinking="Hidden deliberation thought"),
                    SimpleNamespace(type="redacted_thinking", data="opaque"),
                    SimpleNamespace(type="text", text="Final verdict."),
                ],
                usage=SimpleNamespace(input_tokens=100, output_tokens=30, thinking_tokens=50),
            )
        )

        res = worker.run_ephemeral_deliberation(
            "System",
            "User",
            model_override="claude-opus-5-5",
            max_tokens=500,
        )
        assert res["error"] == ""
        assert res["text"] == "Final verdict."
        kw = worker.client.messages.create.call_args.kwargs
        assert kw["thinking"] == {"type": "adaptive"}
        assert kw["output_config"] == {"effort": "low"}
        assert kw["max_tokens"] >= 2048
        assert isinstance(kw["system"], str)
        assert isinstance(kw["messages"][0]["content"], str)



