import json
import time
import pytest
from unittest.mock import MagicMock, patch

from core.openrouter_worker import (
    OpenRouterWorker,
    _convert_schema_types,
    _convert_to_openai_tool,
    _normalize_model_name,
    FunctionCallObject
)
from core.settings_manager import SettingsManager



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
    converted = _convert_to_openai_tool(genai_tool)
    assert converted["type"] == "function"
    assert converted["function"]["name"] == "Weather_check"
    assert converted["function"]["description"] == "Checks the weather"
    assert converted["function"]["parameters"]["type"] == "object"
    assert converted["function"]["parameters"]["properties"]["location"]["type"] == "string"
    assert converted["function"]["parameters"]["properties"]["days"]["type"] == "integer"
    assert converted["function"]["parameters"]["required"] == ["location"]


def test_normalize_model_name():
    # If contains slash, returned as is
    assert _normalize_model_name("anthropic/claude-3.7-sonnet") == "anthropic/claude-3.7-sonnet"
    assert _normalize_model_name("openai/gpt-4o") == "openai/gpt-4o"
    assert _normalize_model_name("xiaomi/mimo-v2.6-pro") == "xiaomi/mimo-v2.6-pro"

    # Known prefixes mapped without slash
    assert _normalize_model_name("MiMo-V2.6-Pro") == "xiaomi/mimo-v2.6-pro"
    assert _normalize_model_name("mimo-v2.6-pro") == "xiaomi/mimo-v2.6-pro"
    assert _normalize_model_name("gpt-6-luna") == "openai/gpt-6-luna"
    assert _normalize_model_name("gpt-4o") == "openai/gpt-4o"
    assert _normalize_model_name("claude-3.7-sonnet") == "anthropic/claude-3.7-sonnet"
    assert _normalize_model_name("deepseek-r1") == "deepseek/deepseek-r1"
    assert _normalize_model_name("gemini-2.5-flash") == "google/gemini-2.5-flash"
    assert _normalize_model_name("llama-3.3-70b") == "meta-llama/llama-3.3-70b"
    assert _normalize_model_name("qwen-2.5-72b") == "qwen/qwen-2.5-72b"


def test_openrouter_worker_initialization(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    # Test without API key
    worker = OpenRouterWorker(agent_id="test_openrouter_agent")
    assert worker.available is False

    # Test with API key
    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker_with_key = OpenRouterWorker(agent_id="test_openrouter_agent")
        assert worker_with_key.available is True
        assert worker_with_key.api_key == "sk-or-test-key-12345"
        assert worker_with_key.client is not None
        assert str(worker_with_key.client.base_url).startswith("https://openrouter.ai/api/v1")


def test_openrouter_worker_start_stop_session(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")

        # Test standard model selection (should default to MiMo-V2.6-Pro)
        worker.start_session(
            system_instruction="You are Amy.",
            tools=[{"name": "TestTool_test", "description": "A test tool", "parameters": {}}]
        )
        assert worker.running is True
        assert worker.current_model == "MiMo-V2.6-Pro"
        assert len(worker.openai_tools) == 1
        assert "You are Amy." in worker.sys_instruct
        assert "CRITICAL INSTRUCTION" in worker.sys_instruct
        assert "AUTONOMOUS SPEECH INSTRUCTION" in worker.sys_instruct

        worker.stop_session()
        assert worker.running is False
        assert worker.history == []

        # Test low-token model selection (should default to openai/gpt-6-luna)
        with patch.object(SettingsManager, "get", lambda self, key, default=None: True if key == "core.low-token-mode" else default):
            worker.start_session(system_instruction="Low token session")
            assert worker.current_model == "openai/gpt-6-luna"
            worker.stop_session()


def test_openrouter_worker_streaming_thought_and_tool_calls(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session(system_instruction="Test system prompt")

        # Mock stream chunks
        chunk1 = MagicMock()
        chunk1.choices = [MagicMock()]
        chunk1.choices[0].delta = MagicMock()
        chunk1.choices[0].delta.reasoning = "I need to check the status."
        chunk1.choices[0].delta.content = None
        chunk1.choices[0].delta.tool_calls = None
        chunk1.usage = None

        chunk2 = MagicMock()
        chunk2.choices = [MagicMock()]
        chunk2.choices[0].delta = MagicMock()
        chunk2.choices[0].delta.reasoning = None
        chunk2.choices[0].delta.content = " Checking now..."
        chunk2.choices[0].delta.tool_calls = None
        chunk2.usage = None

        tc_delta1 = MagicMock()
        tc_delta1.index = 0
        tc_delta1.id = "call_or_123"
        tc_delta1.function = MagicMock()
        tc_delta1.function.name = "Status_check"
        tc_delta1.function.arguments = '{"target":'

        chunk3 = MagicMock()
        chunk3.choices = [MagicMock()]
        chunk3.choices[0].delta = MagicMock()
        chunk3.choices[0].delta.reasoning = None
        chunk3.choices[0].delta.content = None
        chunk3.choices[0].delta.tool_calls = [tc_delta1]
        chunk3.usage = None

        tc_delta2 = MagicMock()
        tc_delta2.index = 0
        tc_delta2.id = None
        tc_delta2.function = MagicMock()
        tc_delta2.function.name = None
        tc_delta2.function.arguments = '"system"}'

        chunk4 = MagicMock()
        chunk4.choices = [MagicMock()]
        chunk4.choices[0].delta = MagicMock()
        chunk4.choices[0].delta.reasoning = None
        chunk4.choices[0].delta.content = None
        chunk4.choices[0].delta.tool_calls = [tc_delta2]
        chunk4.usage = MagicMock()
        chunk4.usage.completion_tokens = 45
        chunk4.usage.total_tokens = 90

        mock_stream = [chunk1, chunk2, chunk3, chunk4]
        worker.client.chat.completions.create = MagicMock(return_value=mock_stream)

        received_thoughts = []
        received_tools = []
        consumed_tokens = []

        worker.thought_received.connect(lambda t, funcs: (received_thoughts.append(t), received_tools.extend(funcs)))
        worker.tokens_consumed.connect(lambda tok: consumed_tokens.append(tok))

        # Directly run _process_thought synchronously
        worker._process_thought(prompt="Please check system status")

        assert len(received_thoughts) == 1
        assert "I need to check the status." in received_thoughts[0]
        assert "Checking now..." in received_thoughts[0]

        assert len(received_tools) == 1
        assert received_tools[0].name == "Status_check"
        assert received_tools[0].args == {"target": "system"}

        assert len(consumed_tokens) == 1
        assert consumed_tokens[0] > 0

        # Check history contains assistant message with tool calls
        assistant_msg = worker.history[-1]
        assert assistant_msg["role"] == "assistant"
        assert assistant_msg["tool_calls"][0]["id"] == "call_or_123"
        assert assistant_msg["tool_calls"][0]["function"]["name"] == "Status_check"

        # Now send function response
        worker.client.chat.completions.create = MagicMock(return_value=[])
        worker.send_function_response("Status_check", {"status": "ok"})
        for _ in range(100):
            if any(m.get("role") == "tool" for m in worker.history) and not worker.is_processing:
                break
            time.sleep(0.005)

        tool_msg = [m for m in worker.history if m["role"] == "tool"][-1]
        assert tool_msg["tool_call_id"] == "call_or_123"
        assert json.loads(tool_msg["content"]) == {"status": "ok"}


def test_openrouter_worker_reasoning_details_parsing(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session(system_instruction="Test system prompt")

        chunk = MagicMock()
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta = MagicMock()
        chunk.choices[0].delta.reasoning = None
        chunk.choices[0].delta.reasoning_content = None
        chunk.choices[0].delta.reasoning_details = [
            {"type": "reasoning.text", "text": "Structured thinking step 1."}
        ]
        chunk.choices[0].delta.content = "Answer content"
        chunk.choices[0].delta.tool_calls = None
        chunk.usage = None

        worker.client.chat.completions.create = MagicMock(return_value=[chunk])

        received = []
        worker.thought_received.connect(lambda t, f: received.append(t))
        worker._process_thought(prompt="Hello")

        assert len(received) == 1
        assert "Structured thinking step 1." in received[0]
        assert "Answer content" in received[0]


def test_openrouter_worker_reconcile_tool_calls(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session(system_instruction="Test system prompt")

        # Manually construct an unfulfilled tool call
        worker.history = [
            {"role": "user", "content": "Do task"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_unfulfilled_1",
                        "type": "function",
                        "function": {"name": "Do_something", "arguments": "{}"}
                    }
                ]
            }
        ]

        worker._reconcile_tool_calls()

        # Must have synthesized a tool response
        assert len(worker.history) == 3
        tool_msg = worker.history[2]
        assert tool_msg["role"] == "tool"
        assert tool_msg["tool_call_id"] == "call_unfulfilled_1"
        assert "[Action cancelled or interrupted by system]" in tool_msg["content"]


def test_openrouter_worker_light_model_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session(system_instruction="Test system prompt")

        assert worker.current_model == "MiMo-V2.6-Pro"
        assert worker.light_model == "gpt-6-luna"

        attempted_models = []

        def mock_create(**kwargs):
            model = kwargs.get("model")
            attempted_models.append(model)
            if model == "xiaomi/mimo-v2.6-pro":
                # Primary model quota exhausted (429)
                raise Exception("429 Rate limit / Quota exceeded on primary model")
            # Success on light model
            chunk = MagicMock()
            chunk.choices = [MagicMock()]
            chunk.choices[0].delta = MagicMock()
            chunk.choices[0].delta.reasoning = None
            chunk.choices[0].delta.content = "Response from fallback"
            chunk.choices[0].delta.tool_calls = None
            chunk.usage = None
            return [chunk]

        worker.client.chat.completions.create = mock_create

        emitted_thoughts = []
        worker.thought_received.connect(lambda t, f: emitted_thoughts.append(t))

        worker._process_thought(prompt="Test fallback")

        assert attempted_models == ["xiaomi/mimo-v2.6-pro", "openai/gpt-6-luna"]
        assert len(emitted_thoughts) == 1
        assert "Response from fallback" in emitted_thoughts[0]
        assert worker.current_model == "gpt-6-luna"


def test_openrouter_worker_non_quota_error_no_light_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session(system_instruction="Test system prompt")

        attempted_models = []

        def mock_create(**kwargs):
            model = kwargs.get("model")
            attempted_models.append(model)
            raise Exception("503 Service Unavailable on primary model")

        worker.client.chat.completions.create = mock_create

        errors = []
        worker.error_occurred.connect(lambda err: errors.append(err))

        worker._process_thought(prompt="Test non-quota error")

        # Must NOT have attempted light model
        assert attempted_models == ["xiaomi/mimo-v2.6-pro"]
        assert len(errors) == 1
        assert "503 Service Unavailable" in errors[0]
        assert worker.current_model == "MiMo-V2.6-Pro"


def test_openrouter_worker_multimodal_failure_strips_input_and_retries_standard_model(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    audio_file = tmp_path / "voice_msg.wav"
    audio_file.write_bytes(b"RIFF" + b"\x00" * 30)

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session(system_instruction="Test system prompt")

        attempted_calls = []

        def mock_create(**kwargs):
            model = kwargs.get("model")
            messages = kwargs.get("messages", [])
            attempted_calls.append((model, messages))
            # On first attempt with audio payload, fail like Xiaomi / OpenRouter did in live environment
            has_audio = any(
                isinstance(m.get("content"), list) and any(
                    isinstance(p, dict) and p.get("type") == "input_audio" for p in m["content"]
                ) for m in messages
            )
            if has_audio:
                raise Exception("Input should be a valid string")

            # On stripped retry, succeed with standard model!
            chunk = MagicMock()
            chunk.choices = [MagicMock()]
            chunk.choices[0].delta = MagicMock()
            chunk.choices[0].delta.reasoning = None
            chunk.choices[0].delta.content = "Thought after multimodal stripped"
            chunk.choices[0].delta.tool_calls = None
            chunk.usage = None
            return [chunk]

        worker.client.chat.completions.create = mock_create

        emitted_thoughts = []
        worker.thought_received.connect(lambda t, f: emitted_thoughts.append(t))

        worker._process_thought(prompt="Hello with audio", audio_path=str(audio_file))

        # Both attempts must be on standard model (xiaomi/mimo-v2.6-pro), NOT on light model (openai/gpt-6-luna)!
        assert len(attempted_calls) == 2
        assert attempted_calls[0][0] == "xiaomi/mimo-v2.6-pro"
        assert attempted_calls[1][0] == "xiaomi/mimo-v2.6-pro"

        # Verify retry succeeded
        assert len(emitted_thoughts) == 1
        assert "Thought after multimodal stripped" in emitted_thoughts[0]
        assert worker.current_model == "MiMo-V2.6-Pro"
        assert worker.multimodal_failed is True

        # Verify history turn had audio stripped into text
        last_user = [m for m in worker.history if m.get("role") == "user"][-1]
        assert "Audio attachment stripped" in last_user["content"]


def test_openrouter_worker_subsequent_turns_strip_multimodal(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    audio_file = tmp_path / "voice_msg2.wav"
    audio_file.write_bytes(b"RIFF" + b"\x00" * 30)

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session(system_instruction="Test system prompt")
        # Simulate that multimodal failed on previous turn
        worker.multimodal_failed = True

        attempted_calls = []

        def mock_create(**kwargs):
            model = kwargs.get("model")
            messages = kwargs.get("messages", [])
            attempted_calls.append((model, messages))
            chunk = MagicMock()
            chunk.choices = [MagicMock()]
            chunk.choices[0].delta = MagicMock()
            chunk.choices[0].delta.reasoning = None
            chunk.choices[0].delta.content = "Subsequent turn success"
            chunk.choices[0].delta.tool_calls = None
            chunk.usage = None
            return [chunk]

        worker.client.chat.completions.create = mock_create

        worker._process_thought(prompt="Follow-up prompt", audio_path=str(audio_file))

        assert len(attempted_calls) == 1
        messages = attempted_calls[0][1]
        last_user_msg = messages[-1]

        # The message content should be a string (or purely text), not a list with input_audio
        assert isinstance(last_user_msg["content"], str)
        assert "Audio attachment skipped: multimodal audio input is unsupported or failed on this model" in last_user_msg["content"]
        assert "Follow-up prompt" in last_user_msg["content"]


def test_openrouter_worker_reformulate_query(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session()

        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = "What is the capital of France?"

        worker.client.chat.completions.create = MagicMock(return_value=mock_resp)

        history = [("User", "Tell me about France."), ("Amy", "It is a country in Europe.")]
        rewritten = worker.reformulate_query("What is its capital?", history)
        assert rewritten == "What is the capital of France?"


def test_orchestrator_openrouter_worker_init(monkeypatch, tmp_path):
    from core.orchestrator import AmityOrchestrator
    from core.openrouter_worker import OpenRouterWorker

    agent_dir = tmp_path / "agents" / "test_or_orch_agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(agent_dir))

    sm = SettingsManager(agent_id="test_or_orch_agent")
    sm.set("core.api-provider", "openrouter")
    sm.set("core.first-run", False)
    sm.set_env("OPENROUTER_API_KEY", "sk-or-orch-key")

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = "test_or_orch_agent"
    orch.settings_manager = sm
    orch.gemini_worker = None
    orch.is_paused = False
    orch.system_prompt = "Test prompt"

    orch.cerebrum = MagicMock()
    orch.cerebrum.get_all_tool_declarations.return_value = []
    orch.handle_gemini_thought = MagicMock()
    orch.add_fatigue = MagicMock()
    orch.handle_gemini_speech = MagicMock()
    orch.handle_gemini_error = MagicMock()

    orch.init_worker()

    assert isinstance(orch.gemini_worker, OpenRouterWorker)
    assert orch.gemini_worker.api_key == "sk-or-orch-key"
    assert orch.gemini_worker.current_model == "MiMo-V2.6-Pro"


def test_fetch_available_models_mocked():
    fake_json = json.dumps({
        "data": [
            {"id": "openai/gpt-4o"},
            {"id": "anthropic/claude-3.7-sonnet"},
            {"id": "xiaomi/mimo-v2.6-pro"}
        ]
    }).encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.read.return_value = fake_json
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        models = OpenRouterWorker.fetch_available_models()
        assert models == [
            "anthropic/claude-3.7-sonnet",
            "openai/gpt-4o",
            "xiaomi/mimo-v2.6-pro"
        ]


def test_openrouter_worker_pdf_media_attachment(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    pdf_file = tmp_path / "manuscript.pdf"
    pdf_file.write_bytes(b"%PDF-1.5 test pdf content")

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session(system_instruction="Test system")

        worker.history.append({
            "role": "assistant",
            "content": "Reading manuscript",
            "tool_calls": [{
                "id": "call_media_read_1",
                "type": "function",
                "function": {"name": "Media_read", "arguments": "{}"}
            }]
        })

        worker.client.chat.completions.create = MagicMock(return_value=[])

        worker.send_function_response("Media_read", {
            "result": "Attached media file",
            "media": [str(pdf_file)]
        })

        assert len(worker.history) >= 3
        media_msg = worker.history[2]
        assert media_msg["role"] == "user"
        content_blocks = media_msg["content"]
        assert len(content_blocks) == 2
        assert content_blocks[0]["type"] == "text"
        assert "[Attached media from tool execution]:" in content_blocks[0]["text"]
        assert content_blocks[1]["type"] == "file"
        assert content_blocks[1]["file"]["filename"] == "manuscript.pdf"
        assert content_blocks[1]["file"]["file_data"].startswith("data:application/pdf;base64,")


def test_openrouter_worker_image_and_audio_media_attachment(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    img_file = tmp_path / "photo.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)

    audio_file = tmp_path / "speech.wav"
    audio_file.write_bytes(b"RIFF" + b"\x00" * 30)

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session(system_instruction="Test system")
        worker.local_stt = MagicMock()
        worker.local_stt.transcribe.return_value = "Transcribed speech content"

        worker.history.append({
            "role": "assistant",
            "content": "Reading media",
            "tool_calls": [{
                "id": "call_media_read_2",
                "type": "function",
                "function": {"name": "Media_read", "arguments": "{}"}
            }]
        })

        worker.client.chat.completions.create = MagicMock(return_value=[])

        worker.send_function_response("Media_read", {
            "result": "Attached media files",
            "media": [str(img_file), str(audio_file)]
        })

        assert len(worker.history) >= 3
        media_msg = worker.history[2]
        content_blocks = media_msg["content"]
        assert len(content_blocks) == 3
        assert content_blocks[1]["type"] == "image_url"
        assert content_blocks[1]["image_url"]["url"].startswith("data:image/png;base64,")
        assert content_blocks[2]["type"] == "input_audio"
        assert content_blocks[2]["input_audio"]["format"] == "wav"
        assert len(content_blocks[2]["input_audio"]["data"]) > 0


def test_openrouter_worker_unsupported_media_error_handling(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    bin_file = tmp_path / "data.xyz_unknown"
    bin_file.write_bytes(b"\x00\x01\x02\x03")

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session(system_instruction="Test system")

        worker.history.append({
            "role": "assistant",
            "content": "Reading data",
            "tool_calls": [{
                "id": "call_media_read_3",
                "type": "function",
                "function": {"name": "Media_read", "arguments": "{}"}
            }]
        })

        worker.client.chat.completions.create = MagicMock(return_value=[])

        worker.send_function_response("Media_read", {
            "result": "Attached unknown file",
            "media": [str(bin_file)]
        })

        media_msg = worker.history[2]
        content_blocks = media_msg["content"]
        assert len(content_blocks) == 2
        assert content_blocks[1]["type"] == "text"
        assert "[Error attaching media" in content_blocks[1]["text"]
        assert "Unsupported media format" in content_blocks[1]["text"]


def test_openrouter_worker_reconcile_tool_calls_spacer_for_pulse_turn(monkeypatch, tmp_path):
    """Verifies that if a tool call was answered but turn errored before assistant closed it,
    subsequent pulse prompt gets an assistant spacer to maintain strict role alternation."""
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session(system_instruction="Test system")

        worker.history = [
            {"role": "user", "content": "Run search"},
            {
                "role": "assistant",
                "content": "Searching...",
                "tool_calls": [{"id": "call_search_1", "type": "function", "function": {"name": "Search", "arguments": "{}"}}]
            },
            {"role": "tool", "tool_call_id": "call_search_1", "content": json.dumps({"result": "Found 1 result"})},
            {"role": "user", "content": "[AGENT_PULSE] Scheduled routine"}
        ]

        worker._reconcile_tool_calls()

        # The history should now be: user -> assistant -> tool -> assistant (spacer) -> user (pulse)
        roles = [m["role"] for m in worker.history]
        assert roles == ["user", "assistant", "tool", "assistant", "user"]
        assert worker.history[3]["content"] == "(continued)"
        assert worker.history[4]["content"] == "[AGENT_PULSE] Scheduled routine"


def test_openrouter_worker_pulse_continues_normally_after_api_failure(monkeypatch, tmp_path):
    """Verifies that if a failure occurs during an interaction, worker does not get stuck,
    and subsequent pulse prompt continues as normal."""
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session(system_instruction="Test system")

        # Step 1: Simulate a failed turn
        error_signals = []
        worker.error_occurred.connect(lambda err: error_signals.append(err))

        worker.client.chat.completions.create = MagicMock(side_effect=Exception("OpenRouter 500 Internal Error"))
        worker.send_prompt("Initial request that fails")
        for _ in range(100):
            if error_signals and not worker.is_processing:
                break
            time.sleep(0.005)

        # Verify error was reported and worker is NOT stuck in processing
        assert len(error_signals) == 1
        assert "500 Internal Error" in error_signals[0]
        assert worker.is_processing is False

        # Step 2: Now trigger an autonomy pulse
        thought_signals = []
        worker.thought_received.connect(lambda text, fcs: thought_signals.append((text, fcs)))

        mock_chunk = MagicMock()
        mock_chunk.usage = None
        mock_chunk.choices = [MagicMock()]
        mock_chunk.choices[0].delta.content = "Pulse executed successfully"
        mock_chunk.choices[0].delta.reasoning = None
        mock_chunk.choices[0].delta.reasoning_content = None
        mock_chunk.choices[0].delta.reasoning_details = None
        mock_chunk.choices[0].delta.tool_calls = None

        worker.client.chat.completions.create = MagicMock(return_value=[mock_chunk])

        worker.send_prompt("[AGENT_PULSE] Scheduled routine")
        for _ in range(100):
            if thought_signals and not worker.is_processing:
                break
            time.sleep(0.005)

        # Pulse must complete normally without getting stuck
        assert len(thought_signals) == 1
        assert thought_signals[0][0] == "Pulse executed successfully"
        assert worker.is_processing is False


def test_openrouter_model_supports_audio_input():
    # Non-audio models
    assert OpenRouterWorker.model_supports_audio_input("openai/gpt-6.1-sol") is False
    assert OpenRouterWorker.model_supports_audio_input("openai/gpt-4o") is False
    assert OpenRouterWorker.model_supports_audio_input("anthropic/claude-3.7-sonnet") is False
    assert OpenRouterWorker.model_supports_audio_input("deepseek/deepseek-chat") is False
    assert OpenRouterWorker.model_supports_audio_input("meta-llama/llama-3.3-70b") is False

    # Audio-capable models
    assert OpenRouterWorker.model_supports_audio_input("google/gemini-2.5-flash") is True
    assert OpenRouterWorker.model_supports_audio_input("google/gemini-3.8-flash") is True
    assert OpenRouterWorker.model_supports_audio_input("openai/gpt-4o-audio-preview") is True
    assert OpenRouterWorker.model_supports_audio_input("xiaomi/mimo-v2.6-pro") is True


def test_openrouter_tool_media_audio_auto_transcribes_for_non_audio_model(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    # Create dummy ogg file simulating WhatsApp voice message
    ogg_file = tmp_path / "whatsapp_voice.ogg"
    ogg_file.write_bytes(b"OggS" + b"\x00" * 30)

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.current_model = "openai/gpt-6.1-sol"
        worker.primary_model = "openai/gpt-6.1-sol"

        # Mock LocalSTT transcription
        with patch("core.local_stt.LocalSTT.transcribe", return_value="Hello, this is a WhatsApp voice note."):
            block = worker._prepare_media_block(str(ogg_file))

            # Must return a text block with transcription, NOT input_audio!
            assert block["type"] == "text"
            assert "Voice Message Transcription: Hello, this is a WhatsApp voice note." in block["text"]
            assert "whatsapp_voice.ogg" in block["text"]


def test_openrouter_send_function_responses_with_audio_for_non_audio_model(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    ogg_file = tmp_path / "group_voice.ogg"
    ogg_file.write_bytes(b"OggS" + b"\x00" * 30)

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_openrouter_agent")
        worker.start_session(system_instruction="Test system prompt")
        worker.current_model = "openai/gpt-6.1-sol"
        worker.primary_model = "openai/gpt-6.1-sol"

        # Simulate assistant calling WhatsApp tool
        worker.history.append({
            "role": "assistant",
            "tool_calls": [{
                "id": "call_whatsapp_1",
                "type": "function",
                "function": {
                    "name": "WhatsApp_recent_chat",
                    "arguments": '{"target": "+1 Intelligence"}'
                }
            }]
        })

        attempted_calls = []

        def mock_create(**kwargs):
            model = kwargs.get("model")
            messages = kwargs.get("messages", [])
            attempted_calls.append((model, messages))
            chunk = MagicMock()
            chunk.choices = [MagicMock()]
            chunk.choices[0].delta = MagicMock()
            chunk.choices[0].delta.reasoning = None
            chunk.choices[0].delta.content = "Checked recent WhatsApp group messages"
            chunk.choices[0].delta.tool_calls = None
            chunk.usage = None
            return [chunk]

        worker.client.chat.completions.create = mock_create

        with patch("core.local_stt.LocalSTT.transcribe", return_value="Hey team, check out the poll."):
            # Simulate tool response with audio media (like WhatsAppSkill returns)
            responses = [(
                "WhatsApp_recent_chat",
                {
                    "result": "Recent Messages for +1 Intelligence:\n- Alice: Hello\n",
                    "media": [str(ogg_file)]
                }
            )]
            worker.send_function_responses(responses)
            for _ in range(100):
                if attempted_calls and not worker.is_processing:
                    break
                time.sleep(0.005)

        # Must execute with model openai/gpt-6.1-sol
        assert len(attempted_calls) == 1
        model, messages = attempted_calls[0]
        assert model == "openai/gpt-6.1-sol"

        # Ensure NO input_audio block was sent to OpenRouter!
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    assert part.get("type") != "input_audio", "Must not send input_audio to non-audio model!"

        # Ensure the transcription was cleanly included in the history
        user_msgs = [m for m in worker.history if m.get("role") == "user"]
        assert any("Voice Message Transcription: Hey team, check out the poll." in str(m.get("content")) for m in user_msgs)


def test_openrouter_record_unsupported_audio_model():
    model_name = "testprovider/some-new-model"
    assert OpenRouterWorker.model_supports_audio_input(model_name) is False

    # Simulate recording it explicitly
    OpenRouterWorker.record_unsupported_audio_model(model_name)
    assert OpenRouterWorker.model_supports_audio_input(model_name) is False


def test_openrouter_normalize_model_name_new_vendor_prefixes():
    assert _normalize_model_name("glm-4.5") == "z-ai/glm-4.5"
    assert _normalize_model_name("grok-3") == "x-ai/grok-3"
    assert _normalize_model_name("kimi-k2") == "moonshotai/kimi-k2"
    assert _normalize_model_name("minimax-m1") == "minimax/minimax-m1"
    assert _normalize_model_name("gemma-3-27b") == "google/gemma-3-27b"
    # Existing mappings preserved
    assert _normalize_model_name("MiMo-V2.6-Pro") == "xiaomi/mimo-v2.6-pro"
    assert _normalize_model_name("gpt-6-luna") == "openai/gpt-6-luna"
    assert _normalize_model_name("claude-opus-5.5") == "anthropic/claude-opus-5.5"
    assert _normalize_model_name("deepseek-v3.2") == "deepseek/deepseek-v3.2"
    assert _normalize_model_name("gemini-4-neon") == "google/gemini-4-neon"
    assert _normalize_model_name("qwen-plus") == "qwen/qwen-plus"


def test_openrouter_deterministic_tool_and_schema_sorting(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_or_sort")
        tools = [
            {
                "name": "Zebra_tool",
                "description": "Z",
                "parameters": {
                    "required": ["b"],
                    "type": "OBJECT",
                    "properties": {
                        "z_prop": {"description": "z", "type": "STRING"},
                        "a_prop": {"type": "INTEGER", "description": "a"},
                    },
                },
            },
            {
                "name": "Alpha_tool",
                "description": "A",
                "parameters": {"type": "OBJECT", "properties": {}},
            },
        ]
        worker.start_session(system_instruction="Sys", tools=tools)

        assert [t["function"]["name"] for t in worker.openai_tools] == ["Alpha_tool", "Zebra_tool"]
        zebra_params = worker.openai_tools[1]["function"]["parameters"]
        assert list(zebra_params.keys()) == ["properties", "required", "type"]
        assert list(zebra_params["properties"].keys()) == ["a_prop", "z_prop"]
        assert list(zebra_params["properties"]["a_prop"].keys()) == ["description", "type"]


def test_openrouter_reasoning_details_preserved_across_multiturn_tool_calls(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_or_rd_roundtrip")
        worker.start_session(system_instruction="Sys", clear_history=True)

        def _make_chunk(*, reasoning=None, rd=None, content=None, tool_calls=None):
            ch = MagicMock()
            ch.usage = None
            ch.choices = [MagicMock()]
            ch.choices[0].message = None
            ch.choices[0].delta = MagicMock()
            ch.choices[0].delta.reasoning = reasoning
            ch.choices[0].delta.reasoning_content = None
            ch.choices[0].delta.reasoning_details = rd
            ch.choices[0].delta.content = content
            ch.choices[0].delta.tool_calls = tool_calls
            return ch

        tc1 = MagicMock()
        tc1.index = 0
        tc1.id = "call_sig_1"
        tc1.function = MagicMock(name="Status_check", arguments='{"ok": true}')

        # Simulate:
        # 1) Anthropic text + signature across 2 chunks (plus delta.reasoning also set!)
        # 2) Gemini/OpenAI encrypted reasoning blob with index=1, id, format, data/encrypted
        chunks = [
            _make_chunk(
                reasoning="Step 1. ",
                rd=[{"type": "reasoning.text", "index": 0, "format": "anthropic-claude-v1", "text": "Step 1. "}],
            ),
            _make_chunk(
                reasoning="Step 2.",
                rd=[
                    {"type": "reasoning.text", "index": 0, "text": "Step 2.", "signature": "sig_abc_123"},
                    {
                        "type": "reasoning.encrypted",
                        "index": 1,
                        "id": "rs_enc_1",
                        "format": "google-gemini-v1",
                        "data": "ENC_BLOB_PART1",
                        "encrypted": "ENC_RAW",
                    },
                ],
                tool_calls=[tc1],
            ),
        ]

        captured_calls = []

        def _fake_create(**kwargs):
            import copy
            captured_calls.append(copy.deepcopy(kwargs))
            if len(captured_calls) == 1:
                return chunks
            return [_make_chunk(content="Final answer after tool.")]

        worker.client.chat.completions.create = MagicMock(side_effect=_fake_create)

        worker._process_thought(prompt="Run check")
        assert len(worker.history) == 2
        assistant_msg = worker.history[-1]
        assert assistant_msg["reasoning"] == "Step 1. Step 2."
        assert "reasoning_details" in assistant_msg
        assert assistant_msg["reasoning_details"] == [
            {
                "type": "reasoning.text",
                "index": 0,
                "format": "anthropic-claude-v1",
                "text": "Step 1. Step 2.",
                "signature": "sig_abc_123",
            },
            {
                "type": "reasoning.encrypted",
                "index": 1,
                "id": "rs_enc_1",
                "format": "google-gemini-v1",
                "data": "ENC_BLOB_PART1",
                "encrypted": "ENC_RAW",
            },
        ]

        # Now send tool response and verify reasoning_details round-trips intact in messages
        def _sync_thread(target, args=(), kwargs=None, daemon=None):
            m = MagicMock()
            m.start = lambda: target(*args, **(kwargs or {}))
            return m

        with patch("threading.Thread", side_effect=_sync_thread):
            worker.send_function_response("Status_check", {"status": "ok"})

        assert len(captured_calls) == 2
        sent_messages = captured_calls[1]["messages"]
        sent_assistant = [m for m in sent_messages if m.get("role") == "assistant"][0]
        assert sent_assistant["reasoning_details"] == assistant_msg["reasoning_details"]
        assert sent_assistant["reasoning"] == "Step 1. Step 2."


def test_openrouter_multiprovider_prompt_caching(monkeypatch, tmp_path):
    from core.prompt_context import MEMORY_BEGIN, MEMORY_END
    import copy

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))
    sys_prompt = f"Static Soul Jar\n\n{MEMORY_BEGIN}\nDynamic Mem\n{MEMORY_END}"
    tools = [
        {"name": "B_tool", "description": "B", "parameters": {}},
        {"name": "A_tool", "description": "A", "parameters": {}},
    ]

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_or_mp_cache")

        def _run_for(model_slug):
            worker.settings.set("core.openrouter.model", model_slug)
            worker.settings.save()
            worker.start_session(system_instruction=sys_prompt, tools=tools, clear_history=True)
            captured = {}

            def _fake_create(**kwargs):
                captured.update(copy.deepcopy(kwargs))
                ch = MagicMock()
                ch.usage = None
                ch.choices = [MagicMock()]
                ch.choices[0].message = None
                ch.choices[0].delta = MagicMock(
                    reasoning=None, reasoning_content=None, reasoning_details=None, content="OK", tool_calls=None
                )
                return [ch]

            worker.client.chat.completions.create = MagicMock(side_effect=_fake_create)
            worker._process_thought(prompt="Hi")
            return captured

        # 1. Anthropic: 1h static prefix, 1h last tool, top-level cache_control, worker.openai_tools untouched
        ant = _run_for("anthropic/claude-opus-5.5")
        assert ant["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert "cache_control" not in ant["messages"][0]["content"][1]
        assert "cache_control" not in ant["tools"][0]
        assert ant["tools"][1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert "cache_control" not in worker.openai_tools[1]
        assert ant["extra_body"]["cache_control"] == {"type": "ephemeral"}

        # 2. Gemini: first system message has ONLY cached static prefix; dynamic tail is in separate message
        gem = _run_for("google/gemini-4-neon")
        assert gem["messages"][0]["role"] == "system"
        assert isinstance(gem["messages"][0]["content"], list)
        assert len(gem["messages"][0]["content"]) == 1
        assert gem["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
        assert MEMORY_BEGIN not in gem["messages"][0]["content"][0]["text"]
        assert gem["messages"][1]["role"] == "system"
        assert MEMORY_BEGIN in gem["messages"][1]["content"]
        assert gem["messages"][2]["role"] == "user"
        assert "cache_control" not in gem["extra_body"]

        # 3. Qwen explicit-cache models & deepseek/deepseek-v3.2 get cache_control on static prefix
        for slug in ("qwen/qwen3-max", "qwen/qwen3.6-plus", "qwen/qwen3-coder-flash", "deepseek/deepseek-v3.2"):
            res = _run_for(slug)
            assert res["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
            assert "cache_control" not in res["messages"][0]["content"][1]

        # Qwen snapshot endpoints do NOT get cache_control
        for snap_slug in ("qwen/qwen3-max-02-15", "qwen/qwen3.6-plus-02-23"):
            res_snap = _run_for(snap_slug)
            assert isinstance(res_snap["messages"][0]["content"], str)

        # 4. OpenAI: prompt_cache_key for all openai/*, prompt_cache_options only for GPT-5.6+/6.x
        oai_old = _run_for("openai/gpt-4o")
        assert oai_old["extra_body"]["prompt_cache_key"] == worker._openrouter_session_id
        assert oai_old["extra_body"]["session_id"] == worker._openrouter_session_id
        assert "prompt_cache_options" not in oai_old["extra_body"]

        for slug_56 in ("openai/gpt-5.6-terra", "openai/gpt-6-astra"):
            oai_new = _run_for(slug_56)
            assert oai_new["extra_body"]["prompt_cache_key"] == worker._openrouter_session_id
            assert oai_new["extra_body"]["prompt_cache_options"] == {"mode": "implicit", "ttl": "30m"}


def test_openrouter_disable_reasoning_in_main_session_and_ephemeral_calls(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_or_ephemeral_optout")
        worker.settings.set("core.openrouter.model", "openai/gpt-6-luna")
        worker.settings.set("core.openrouter.light-model", "openai/gpt-6-luna")
        worker.settings.save()
        worker.start_session(system_instruction="Sys", clear_history=True)

        # 1. Main session with thinking_level="off" -> reasoning.effort == "none"
        captured_main = {}

        def _fake_stream(**kwargs):
            captured_main.update(kwargs)
            ch = MagicMock()
            ch.usage = None
            ch.choices = [MagicMock()]
            ch.choices[0].message = None
            ch.choices[0].delta = MagicMock(
                reasoning=None, reasoning_content=None, reasoning_details=None, content="Done", tool_calls=None
            )
            return [ch]

        worker.client.chat.completions.create = MagicMock(side_effect=_fake_stream)
        for off_level in ("off", "none", "disabled"):
            with patch(
                "core.cognitive_tiers.resolve_provider_tier_config",
                return_value={
                    "tier": "custom",
                    "model": "openai/gpt-6-luna",
                    "light_model": "openai/gpt-6-luna",
                    "thinking_level": off_level,
                    "is_low_token": False,
                },
            ):
                worker._process_thought(prompt="Quick reply")
            assert captured_main["extra_body"]["reasoning"] == {"effort": "none"}

        # 2. run_ephemeral_deliberation on GPT-6 passes mode=explicit, no cache_control, and effort=none for low budget
        captured_eph = {}

        def _fake_eph(**kwargs):
            captured_eph.update(kwargs)
            resp = MagicMock()
            resp.usage = None
            resp.choices = [MagicMock(message=MagicMock(content="Brief"))]
            return resp

        worker.client.chat.completions.create = MagicMock(side_effect=_fake_eph)
        res = worker.run_ephemeral_deliberation("sys", "usr", model_override="openai/gpt-6-luna", max_tokens=150)
        assert res["text"] == "Brief"
        assert captured_eph["extra_body"]["reasoning"] == {"effort": "none"}
        assert captured_eph["extra_body"]["prompt_cache_options"] == {"mode": "explicit"}
        assert "cache_control" not in captured_eph["extra_body"]

        # 3. reformulate_query on GPT-6 disables reasoning and opts out of implicit cache writes
        captured_ref = {}

        def _fake_ref(**kwargs):
            captured_ref.update(kwargs)
            resp = MagicMock()
            resp.choices = [MagicMock(message=MagicMock(content="Standalone query"))]
            return resp

        worker.client.chat.completions.create = MagicMock(side_effect=_fake_ref)
        rewritten = worker.reformulate_query("it?", [("User", "Topic")])
        assert rewritten == "Standalone query"
        assert captured_ref["extra_body"]["reasoning"] == {"effort": "none"}
        assert captured_ref["extra_body"]["prompt_cache_options"] == {"mode": "explicit"}
        assert "cache_control" not in captured_ref["extra_body"]


def test_openrouter_reconcile_never_inserts_empty_assistant_content(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_or_no_empty_spacer")
        worker.start_session(system_instruction="Sys")
        worker.history = [
            {"role": "assistant", "content": None},
            {"role": "user", "content": [{"type": "text", "text": "Part 1"}]},
            {"role": "user", "content": "Part 2"},
        ]
        worker._reconcile_tool_calls()

        assistant_msgs = [m for m in worker.history if m.get("role") == "assistant"]
        assert len(assistant_msgs) == 2
        for m in assistant_msgs:
            assert isinstance(m.get("content"), str) and m["content"].strip() != ""


def test_openrouter_content_filter_zero_tokens_and_reasoning_only_emits_error_not_thought(
    monkeypatch, tmp_path, caplog
):
    from types import SimpleNamespace
    import logging

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_or_content_filter")
        worker.settings.set("core.openrouter.model", "anthropic/claude-opus-4.6")
        worker.settings.save()
        worker.start_session(system_instruction="Sys", clear_history=True)

        # Case 1: 0 output tokens, HTTP 200 SSE ending with finish_reason='content_filter'
        zero_chunk = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=0, total_tokens=100),
            choices=[
                SimpleNamespace(
                    finish_reason="content_filter",
                    model_extra={"native_finish_reason": "refusal"},
                    delta=SimpleNamespace(
                        reasoning=None, reasoning_content=None, reasoning_details=None, content=None, tool_calls=None
                    ),
                )
            ],
        )
        worker.client.chat.completions.create = MagicMock(return_value=[zero_chunk])

        thoughts = []
        errors = []
        worker.thought_received.connect(lambda t, f: thoughts.append((t, f)))
        worker.error_occurred.connect(lambda e: errors.append(e))

        with caplog.at_level(logging.WARNING):
            worker._process_thought(prompt="Trigger filter with 0 tokens")

        assert thoughts == []
        assert len(errors) == 1
        assert "filtered/refused" in errors[0].lower()
        assert "anthropic/claude-opus-4.6" in errors[0]
        assert "finish_reason=content_filter" in errors[0]
        assert "native_finish_reason=refusal" in errors[0]
        assert worker.is_processing is False
        assert worker.last_turn_refused is True
        assert worker.last_finish_reason == "content_filter"
        assert worker.last_native_finish_reason == "refusal"
        assert worker.history == []  # rolled back cleanly
        assert any(
            "finish_reason=content_filter" in rec.message
            and "native_finish_reason=refusal" in rec.message
            and "output_tokens=0" in rec.message
            for rec in caplog.records
        )

        # Case 2: ~40 reasoning tokens before filter triggers, 0 content, 0 tool calls
        caplog.clear()
        thoughts.clear()
        errors.clear()
        r_chunk1 = SimpleNamespace(
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(
                        reasoning="Thinking briefly before upstream filter trips...",
                        reasoning_content=None,
                        reasoning_details=None,
                        content=None,
                        tool_calls=None,
                    ),
                )
            ],
        )
        r_chunk2 = SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=200,
                completion_tokens=42,
                total_tokens=242,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=42),
            ),
            choices=[
                SimpleNamespace(
                    finish_reason="content_filter",
                    delta=SimpleNamespace(
                        reasoning=None, reasoning_content=None, reasoning_details=None, content="", tool_calls=None
                    ),
                )
            ],
        )
        worker.client.chat.completions.create = MagicMock(return_value=[r_chunk1, r_chunk2])
        worker._process_thought(prompt="Trigger filter after short reasoning")

        assert thoughts == []
        assert len(errors) == 1
        assert "finish_reason=content_filter" in errors[0]
        assert worker.is_processing is False
        assert worker.last_turn_refused is True
        assert worker.history == []
        assert any("output_tokens=42" in rec.message for rec in caplog.records)


def test_openrouter_content_filter_abrupt_eof_is_settled_not_retried(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_or_eof_after_filter")
        worker.settings.set("core.openrouter.model", "anthropic/claude-opus-4.6")
        worker.settings.set("core.openrouter.light-model", "openai/gpt-6-luna")
        worker.settings.save()
        worker.start_session(system_instruction="Sys", clear_history=True)
        # Seed multimodal content in prior history to verify abrupt EOF after content_filter
        # does NOT trigger multimodal-strip retry or light-model fallback.
        worker.history = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Earlier image"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            },
            {"role": "assistant", "content": "Noted."},
        ]

        def _abrupt_eof_stream():
            yield SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason="content_filter",
                        model_extra={"native_finish_reason": "refusal"},
                        delta=SimpleNamespace(
                            reasoning=None, reasoning_content=None, reasoning_details=None, content=None, tool_calls=None
                        ),
                    )
                ],
            )
            raise RuntimeError("peer closed connection without sending complete message body")

        create_mock = MagicMock(side_effect=lambda **kwargs: _abrupt_eof_stream())
        worker.client.chat.completions.create = create_mock

        thoughts = []
        errors = []
        worker.thought_received.connect(lambda t, f: thoughts.append((t, f)))
        worker.error_occurred.connect(lambda e: errors.append(e))

        worker._process_thought(prompt="Next prompt")

        assert create_mock.call_count == 1  # No retry and no light-model fallback
        assert thoughts == []
        assert len(errors) == 1
        assert "filtered/refused" in errors[0].lower()
        assert "finish_reason=content_filter" in errors[0]
        assert worker.current_model == "anthropic/claude-opus-4.6"
        assert worker.is_processing is False
        assert len(worker.history) == 2  # Rolled back to snapshot before prompt


def test_openrouter_native_refusal_and_delta_or_message_refusal_text(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_or_refusal_text")
        worker.settings.set("core.openrouter.model", "openai/gpt-5")
        worker.settings.save()
        worker.start_session(system_instruction="Sys", clear_history=True)

        # Case 1: delta.refusal chunks + native_finish_reason='refusal' (even if finish_reason='stop')
        chunks = [
            SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason=None,
                        delta=SimpleNamespace(
                            refusal="I cannot assist ",
                            reasoning=None,
                            reasoning_content=None,
                            reasoning_details=None,
                            content=None,
                            tool_calls=None,
                        ),
                    )
                ],
            ),
            SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        native_finish_reason="refusal",
                        delta=SimpleNamespace(
                            refusal="with that request.",
                            reasoning=None,
                            reasoning_content=None,
                            reasoning_details=None,
                            content=None,
                            tool_calls=None,
                        ),
                    )
                ],
            ),
        ]
        worker.client.chat.completions.create = MagicMock(return_value=chunks)

        thoughts = []
        errors = []
        worker.thought_received.connect(lambda t, f: thoughts.append((t, f)))
        worker.error_occurred.connect(lambda e: errors.append(e))

        worker._process_thought(prompt="Refused delta prompt")

        assert thoughts == []
        assert len(errors) == 1
        assert "native_finish_reason=refusal" in errors[0]
        assert "I cannot assist with that request." in errors[0]
        assert worker.last_refusal_text == "I cannot assist with that request."
        assert worker.last_turn_refused is True

        # Case 2: message.refusal on final choice (no delta.refusal)
        thoughts.clear()
        errors.clear()
        msg_refusal_chunk = SimpleNamespace(
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    delta=None,
                    message=SimpleNamespace(refusal="Blocked by safety policy."),
                )
            ],
        )
        worker.client.chat.completions.create = MagicMock(return_value=[msg_refusal_chunk])
        worker._process_thought(prompt="Refused message prompt")

        assert thoughts == []
        assert len(errors) == 1
        assert "Blocked by safety policy." in errors[0]
        assert worker.last_turn_refused is True


def test_openrouter_mid_stream_error_on_chunk_and_choice(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key-12345"):
        worker = OpenRouterWorker(agent_id="test_or_midstream_error")
        worker.settings.set("core.openrouter.model", "anthropic/claude-sonnet-4")
        worker.settings.save()
        worker.start_session(system_instruction="Sys", clear_history=True)

        thoughts = []
        errors = []
        worker.thought_received.connect(lambda t, f: thoughts.append((t, f)))
        worker.error_occurred.connect(lambda e: errors.append(e))

        # Case 1: Top-level chunk.model_extra['error'] with empty choices
        chunk_err = SimpleNamespace(
            usage=None,
            choices=[],
            model_extra={
                "error": {
                    "code": 502,
                    "message": "Upstream Bedrock stream aborted",
                    "metadata": {"provider_name": "Amazon Bedrock"},
                }
            },
        )
        worker.client.chat.completions.create = MagicMock(return_value=[chunk_err])
        worker._process_thought(prompt="Chunk error turn")

        assert thoughts == []
        assert len(errors) == 1
        assert "502" in errors[0]
        assert "Upstream Bedrock stream aborted" in errors[0]
        assert "Amazon Bedrock" in errors[0]
        assert worker.is_processing is False
        assert worker.last_turn_refused is True

        # Case 2: Choice-level error with finish_reason='error'
        thoughts.clear()
        errors.clear()
        choice_err = SimpleNamespace(
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason="error",
                    error={"code": "provider_error", "message": "Crusoe backend disconnected"},
                    delta=SimpleNamespace(
                        reasoning=None, reasoning_content=None, reasoning_details=None, content="", tool_calls=None
                    ),
                )
            ],
        )
        worker.client.chat.completions.create = MagicMock(return_value=[choice_err])
        worker._process_thought(prompt="Choice error turn")

        assert thoughts == []
        assert len(errors) == 1
        assert "finish_reason=error" in errors[0]
        assert "Crusoe backend disconnected" in errors[0]
        assert worker.is_processing is False
        assert worker.last_turn_refused is True


def test_orchestrator_skips_auto_nudge_and_resets_busy_on_openrouter_refusal(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from core.orchestrator import AmityOrchestrator

    monkeypatch.setattr("config.paths.get_app_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / "agents" / (aid or "default")))
    monkeypatch.setattr(
        "config.paths.get_mempalace_dir",
        lambda aid: str(tmp_path / "agents" / (aid or "default") / "mempalace"),
    )

    with patch("core.audio_input.AudioService.start_initialization"), patch.object(
        SettingsManager, "get_env", return_value="sk-or-test-key-12345"
    ):
        orch = AmityOrchestrator(agent_id="test_or_orch_refusal")
        orch.settings_manager.set("core.api-provider", "openrouter")
        orch.settings_manager.set("core.openrouter.model", "anthropic/claude-opus-4.6")
        orch.settings_manager.save()
        orch.init_worker()

        worker = orch.cognitive_worker
        assert isinstance(worker, OpenRouterWorker)
        worker.start_session(system_instruction="Sys", clear_history=True)

        # Simulate active user turn waiting for response
        orch._is_user_interaction = True
        orch._speaker_invoked_in_cycle = False
        orch._user_turn_nudged = False
        orch.is_thinking = True
        orch.set_busy_state(True)
        worker.is_processing = True

        nudge_spy = MagicMock()
        worker.send_prompt = nudge_spy

        filtered_chunk = SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=50, completion_tokens=15, total_tokens=65),
            choices=[
                SimpleNamespace(
                    finish_reason="content_filter",
                    model_extra={"native_finish_reason": "refusal"},
                    delta=SimpleNamespace(
                        reasoning="Short thought before filter",
                        reasoning_content=None,
                        reasoning_details=None,
                        content=None,
                        tool_calls=None,
                    ),
                )
            ],
        )
        worker.client.chat.completions.create = MagicMock(return_value=[filtered_chunk])

        worker._process_thought(prompt="User turn that triggers upstream filter")

        # Auto-nudge must NOT fire, UI busy/thinking must cleanly reset, and warning must be surfaced
        nudge_spy.assert_not_called()
        assert orch._user_turn_nudged is False
        assert worker.is_processing is False
        assert orch.is_thinking is False
        assert orch.is_busy is False
        assert any(
            sender == "System Warning" and "content_filter" in text
            for sender, text in orch.recent_history
        )

        # Defense-in-depth: even if handle_gemini_thought is directly invoked while worker marks
        # last_turn_refused / last_finish_reason='content_filter', orchestrator skips auto-nudge.
        orch._is_user_interaction = True
        orch._speaker_invoked_in_cycle = False
        orch._user_turn_nudged = False
        orch.is_thinking = True
        orch.set_busy_state(True)
        orch.handle_gemini_thought("", [])

        nudge_spy.assert_not_called()
        assert orch._user_turn_nudged is False
        assert orch.is_thinking is False
        assert orch.is_busy is False







