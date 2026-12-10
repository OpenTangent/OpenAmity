import os
import sys
import json
import pytest
from unittest.mock import MagicMock, patch


from core.chatgpt_worker import (
    ChatGptWorker,
    _convert_schema_types,
    _convert_to_openai_tool,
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


def test_chatgpt_worker_initialization(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    # Test without API key
    worker = ChatGptWorker(agent_id="test_chatgpt_agent")
    assert worker.available is False

    # Test with API key
    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker_with_key = ChatGptWorker(agent_id="test_chatgpt_agent")
        assert worker_with_key.available is True
        assert worker_with_key.api_key == "sk-test-key-12345"
        assert worker_with_key.client is not None


def test_chatgpt_worker_start_stop_session(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_agent")
        
        # Test standard model selection
        worker.start_session(
            system_instruction="You are Amy.",
            tools=[{"name": "TestTool_test", "description": "A test tool", "parameters": {}}]
        )
        assert worker.running is True
        assert worker.current_model == "gpt-6-astra"
        assert len(worker.openai_tools) == 1
        assert "You are Amy." in worker.sys_instruct
        assert "CRITICAL INSTRUCTION" in worker.sys_instruct

        worker.stop_session()
        assert worker.running is False
        assert worker.history == []

        # Test low-token model selection
        with patch.object(SettingsManager, "get", lambda self, key, default=None: True if key == "core.low-token-mode" else default):
            worker.start_session(system_instruction="Low token session")
            assert worker.current_model == "gpt-6-luna"
            worker.stop_session()


def test_chatgpt_worker_streaming_thought_and_tool_calls(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_agent")
        worker.start_session(system_instruction="Test system prompt")

        # Create mock stream chunks
        # Chunk 1: text delta
        chunk1 = MagicMock()
        chunk1.choices = [MagicMock()]
        chunk1.choices[0].delta = MagicMock()
        chunk1.choices[0].delta.content = "I will check the weather."
        chunk1.choices[0].delta.tool_calls = None
        chunk1.usage = None

        # Chunk 2: tool call delta part 1
        tc_delta1 = MagicMock()
        tc_delta1.index = 0
        tc_delta1.id = "call_abc123"
        tc_delta1.function.name = "Weather_check"
        tc_delta1.function.arguments = '{"loc'

        chunk2 = MagicMock()
        chunk2.choices = [MagicMock()]
        chunk2.choices[0].delta = MagicMock()
        chunk2.choices[0].delta.content = None
        chunk2.choices[0].delta.tool_calls = [tc_delta1]
        chunk2.usage = None

        # Chunk 3: tool call delta part 2
        tc_delta2 = MagicMock()
        tc_delta2.index = 0
        tc_delta2.id = None
        tc_delta2.function.name = None
        tc_delta2.function.arguments = 'ation": "London"}'

        chunk3 = MagicMock()
        chunk3.choices = [MagicMock()]
        chunk3.choices[0].delta = MagicMock()
        chunk3.choices[0].delta.content = None
        chunk3.choices[0].delta.tool_calls = [tc_delta2]
        chunk3.usage = None

        # Chunk 4: usage
        chunk4 = MagicMock()
        chunk4.choices = []
        chunk4.usage = MagicMock()
        chunk4.usage.total_tokens = 42

        mock_stream = [chunk1, chunk2, chunk3, chunk4]
        worker.client.chat.completions.create = MagicMock(return_value=mock_stream)

        received_thought = []
        received_tools = []
        received_tokens = []

        worker.thought_received.connect(lambda t, f: (received_thought.append(t), received_tools.append(f)))
        worker.tokens_consumed.connect(lambda tok: received_tokens.append(tok))

        # Process thought synchronously for test
        worker._process_thought(prompt="What's the weather?")

        assert len(received_thought) == 1
        assert received_thought[0] == "I will check the weather."
        assert len(received_tools) == 1
        assert len(received_tools[0]) == 1
        assert received_tools[0][0].name == "Weather_check"
        assert received_tools[0][0].args == {"location": "London"}
        assert received_tokens == [42]

        # Verify assistant message in history
        assert len(worker.history) == 2  # user + assistant
        assistant_msg = worker.history[1]
        assert assistant_msg["role"] == "assistant"
        assert assistant_msg["content"] == "I will check the weather."
        assert len(assistant_msg["tool_calls"]) == 1
        assert assistant_msg["tool_calls"][0]["id"] == "call_abc123"

        # Now test sending function responses back
        mock_stream_step2 = [chunk1]
        worker.client.chat.completions.create = MagicMock(return_value=mock_stream_step2)

        worker.send_function_response("Weather_check", {"temp": 22, "condition": "Sunny"})
        
        # Verify tool response added to history
        tool_msg = worker.history[2]
        assert tool_msg["role"] == "tool"
        assert tool_msg["tool_call_id"] == "call_abc123"
        assert json.loads(tool_msg["content"]) == {"temp": 22, "condition": "Sunny"}


def test_chatgpt_reformulate_query(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_agent")

        mock_resp = MagicMock()
        mock_resp.choices = [MagicMock()]
        mock_resp.choices[0].message.content = "What is the weather in London today?"

        worker.client.chat.completions.create = MagicMock(return_value=mock_resp)

        history = [("User", "I am in London."), ("Agent", "Nice!")]
        result = worker.reformulate_query("What is the weather like here today?", history)
        assert result == "What is the weather in London today?"


def test_chatgpt_worker_reconcile_unfulfilled_tool_calls(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_agent")
        worker.start_session(system_instruction="Test prompt")

        # Simulate assistant message with unfulfilled tool calls in history
        worker.history.append({
            "role": "assistant",
            "content": "Checking terminal...",
            "tool_calls": [
                {
                    "id": "call_gpt_1",
                    "type": "function",
                    "function": {"name": "Terminal_run", "arguments": "{}"}
                }
            ]
        })

        captured_kwargs = {}
        def mock_create(**kwargs):
            captured_kwargs.update(kwargs)
            return []

        worker.client.chat.completions.create = mock_create

        worker._process_thought(prompt="Continue please")

        assert "call_gpt_1" in worker.consumed_tool_call_ids
        messages = captured_kwargs["messages"]
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_messages) == 1
        assert tool_messages[0]["tool_call_id"] == "call_gpt_1"
        assert "[Action cancelled or interrupted by system]" in tool_messages[0]["content"]

        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"] == "Continue please"
        assert messages[-2]["role"] == "tool"


def test_chatgpt_worker_user_prompt_rollback_on_error(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_agent")
        worker.start_session(system_instruction="Test prompt")

        def mock_error(**kwargs):
            raise RuntimeError("OpenAI 500 error")

        worker.client.chat.completions.create = mock_error

        errors = []
        worker.error_occurred.connect(lambda e: errors.append(e))

        worker._process_thought(prompt="Will fail")
        assert len(errors) == 1
        assert "OpenAI 500 error" in errors[0]
        assert len(worker.history) == 0


def test_chatgpt_worker_empty_content_without_tool_calls(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_agent")
        worker.start_session(system_instruction="Test prompt")

        # Mock chunk with no content and no tool calls
        chunk = MagicMock()
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta = MagicMock()
        chunk.choices[0].delta.content = None
        chunk.choices[0].delta.tool_calls = None
        chunk.usage = None

        worker.client.chat.completions.create = MagicMock(return_value=[chunk])

        worker._process_thought(prompt="Say something")

        assert len(worker.history) == 2
        assistant_msg = worker.history[1]
        assert assistant_msg["role"] == "assistant"
        assert assistant_msg["content"] == ""  # Must not be None
        assert "tool_calls" not in assistant_msg


def test_chatgpt_worker_reconcile_sanitizes_none_content(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_agent")
        worker.start_session(system_instruction="Test prompt")

        # Inject legacy corrupted assistant message
        worker.history.append({
            "role": "assistant",
            "content": None
        })

        worker._reconcile_tool_calls()

        assert worker.history[0]["content"] == ""


def test_chatgpt_worker_light_model_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_agent")
        worker.start_session(system_instruction="Test prompt")
        assert worker.current_model == "gpt-6-astra"
        assert worker.light_model == "gpt-6-luna"

        attempted_models = []
        fallback_chunk = MagicMock()
        fallback_chunk.choices = [MagicMock()]
        fallback_chunk.choices[0].delta = MagicMock()
        fallback_chunk.choices[0].delta.content = "ChatGPT fallback succeeded"
        fallback_chunk.choices[0].delta.tool_calls = None
        fallback_chunk.usage = None

        def mock_create(**kwargs):
            model = kwargs.get("model")
            attempted_models.append(model)
            if model == worker.primary_model:
                raise Exception("Rate limit exceeded 429")
            return [fallback_chunk]

        worker.client.chat.completions.create = mock_create

        emitted_thoughts = []
        worker.thought_received.connect(lambda text, tools: emitted_thoughts.append(text))

        worker._process_thought(prompt="Hello", image_path=None, yolo=False)

        assert attempted_models == ["gpt-6-astra", "gpt-6-luna"]
        assert worker.current_model == "gpt-6-luna"
        assert len(emitted_thoughts) == 1
        assert "ChatGPT fallback succeeded" in emitted_thoughts[0]


def test_chatgpt_send_function_responses_with_media_attachment(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    img_file = tmp_path / "test_image.jpg"
    img_file.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00\xff\xdb")

    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_agent")
        worker.start_session(system_instruction="Test chatgpt media response")

        worker.history.append({
            "role": "assistant",
            "content": "Generating image...",
            "tool_calls": [{
                "id": "call_img_123",
                "type": "function",
                "function": {
                    "name": "Media_generate",
                    "arguments": '{"prompt": "A mountain lake"}'
                }
            }]
        })

        with patch("threading.Thread") as mock_thread:
            worker.send_function_responses([
                ("Media_generate", {
                    "result": f"Successfully generated and saved image to {str(img_file)}",
                    "media": [str(img_file)]
                })
            ])

        # Verify tool response added and media stripped
        tool_msg = worker.history[1]
        assert tool_msg["role"] == "tool"
        assert tool_msg["tool_call_id"] == "call_img_123"
        parsed = json.loads(tool_msg["content"])
        assert "media" not in parsed

        # Verify image attachment added as follow-up user message
        assert len(worker.history) == 3
        media_user_msg = worker.history[2]
        assert media_user_msg["role"] == "user"
        content_blocks = media_user_msg["content"]
        assert len(content_blocks) == 2
        assert content_blocks[0]["type"] == "text"
        assert content_blocks[1]["type"] == "image_url"
        assert content_blocks[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_chatgpt_send_function_responses_low_token_skips_media(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    img_file = tmp_path / "test_image.jpg"
    img_file.write_bytes(b"dummy")

    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_agent")
        worker.settings.set("core.low-token-mode", True)
        worker.start_session(system_instruction="Test low token mode")

        worker.history.append({
            "role": "assistant",
            "content": "Generating...",
            "tool_calls": [{
                "id": "call_img_low",
                "type": "function",
                "function": {
                    "name": "Media_generate",
                    "arguments": '{"prompt": "A lake"}'
                }
            }]
        })

        with patch("threading.Thread") as mock_thread:
            worker.send_function_responses([
                ("Media_generate", {
                    "result": "Saved image",
                    "media": [str(img_file)]
                })
            ])

        assert len(worker.history) == 3
        media_user_msg = worker.history[2]
        assert media_user_msg["role"] == "user"
        assert "[Tool media attachments skipped: Low Token Mode is active]" in media_user_msg["content"]


def test_chatgpt_worker_pdf_media_attachment(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    pdf_file = tmp_path / "research.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 test research pdf")

    with patch.object(SettingsManager, "get_env", return_value="sk-chatgpt-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_agent")
        worker.start_session(system_instruction="Test chatgpt pdf response")

        worker.history.append({
            "role": "assistant",
            "content": "Reading document...",
            "tool_calls": [{
                "id": "call_pdf_1",
                "type": "function",
                "function": {
                    "name": "Media_read",
                    "arguments": '{"file_path": "research.pdf"}'
                }
            }]
        })

        with patch("threading.Thread") as mock_thread:
            worker.send_function_responses([
                ("Media_read", {
                    "result": f"Attached {str(pdf_file)}",
                    "media": [str(pdf_file)]
                })
            ])

        assert len(worker.history) == 3
        media_user_msg = worker.history[2]
        assert media_user_msg["role"] == "user"
        content_blocks = media_user_msg["content"]
        assert len(content_blocks) == 2
        assert content_blocks[1]["type"] == "file"
        assert content_blocks[1]["file"]["filename"] == "research.pdf"
        assert content_blocks[1]["file"]["file_data"].startswith("data:application/pdf;base64,")


def test_chatgpt_worker_media_culling(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-chatgpt-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_agent")
        worker.start_session(system_instruction="Test culling")

        # Set up 6 turns: turn 0 has heavy image and file
        worker.history = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Turn 0"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                    {"type": "file", "file": {"filename": "doc.pdf", "file_data": "data:application/pdf;base64,BBB"}}
                ]
            },
            {"role": "assistant", "content": "Response 0"},
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "content": "Response 1"},
            {"role": "user", "content": "Turn 2"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Recent turn"},
                    {"type": "file", "file": {"filename": "recent.pdf", "file_data": "data:application/pdf;base64,CCC"}}
                ]
            }
        ]

        worker._cull_media_from_history()

        culled_blocks = worker.history[0]["content"]
        assert culled_blocks[0]["text"] == "Turn 0"
        assert "[Media attachment automatically culled" in culled_blocks[1]["text"]
        assert "[Media attachment automatically culled" in culled_blocks[2]["text"]

        recent_blocks = worker.history[5]["content"]
        assert recent_blocks[1]["type"] == "file"


def test_chatgpt_worker_non_quota_error_no_light_fallback(monkeypatch, tmp_path):
    """HTTP 503/500 errors must NOT trigger light-model fallback on ChatGptWorker."""
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_no_fb")
        worker.start_session(system_instruction="Test prompt")
        primary = worker.primary_model

        attempted = []

        def fail_503(**kwargs):
            attempted.append(kwargs.get("model"))
            raise RuntimeError("503 Service Unavailable")

        worker.client.chat.completions.create = fail_503
        errors = []
        worker.error_occurred.connect(lambda e: errors.append(e))

        worker._process_thought(prompt="Will fail transiently")

        assert attempted == [primary]
        assert worker.current_model == primary
        assert len(errors) == 1
        assert "503" in errors[0]


def test_chatgpt_worker_tool_result_input_cache_telemetry_and_prompt_cache_key(monkeypatch, tmp_path):
    """Verifies tool-result turns bill non-zero input tokens, full cache+reasoning usage
    is emitted via TurnUsage, and sticky prompt_cache_key works safely (including TypeError fallback)."""
    from types import SimpleNamespace
    from core.base_cognitive_worker import TurnUsage

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_4c")
        worker.start_session(system_instruction="Test system prompt", clear_history=True)
        key1 = worker._openai_cache_key
        assert isinstance(key1, str) and key1.startswith("openamity-")

        # Seed prior assistant tool call
        worker.history.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_read_1",
                "type": "function",
                "function": {"name": "Terminal_read_file", "arguments": "{}"}
            }]
        })

        captured_kwargs = {}

        def fake_create(**kwargs):
            captured_kwargs.update(kwargs)
            c1 = MagicMock()
            c1.choices = [MagicMock()]
            c1.choices[0].delta = MagicMock(content="Processed file output.", tool_calls=None)
            c1.usage = None
            c2 = MagicMock()
            c2.choices = []
            c2.usage = SimpleNamespace(
                prompt_tokens=16000,
                completion_tokens=120,
                total_tokens=16120,
                prompt_tokens_details=SimpleNamespace(cached_tokens=12000),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=40),
            )
            return [c1, c2]

        worker.client.chat.completions.create = fake_create

        usages = []
        fatigues = []
        worker.usage_reported.connect(lambda u: usages.append(u))
        worker.tokens_consumed.connect(lambda t: fatigues.append(t))

        def synchronous_thread(target, args=(), kwargs=None, daemon=None):
            m = MagicMock()
            m.start = lambda: target(*args, **(kwargs or {}))
            return m

        with patch("threading.Thread", side_effect=synchronous_thread):
            worker.send_function_responses([("Terminal_read_file", {"result": "A" * 4096})])

        assert captured_kwargs.get("prompt_cache_key") == key1
        assert len(usages) == 1
        u = usages[0]
        assert isinstance(u, TurnUsage)
        assert u.provider_id == "chatgpt"
        assert u.prompt_tokens == 16000
        assert u.cached_read_tokens == 12000
        assert u.uncached_input_tokens == 4000
        assert u.output_tokens == 120
        assert u.thoughts_tokens == 40
        assert u.total_api_tokens == 16120
        # OpenAI completion_tokens already includes reasoning_tokens: 4000 + round(0.10*12000) + 120 = 5320
        assert u.effective_billed_tokens == 5320
        # 4KB tool output -> >= 1024 input tokens + 120 output tokens -> >= 1144 (NOT 120!)
        assert u.fatigue_delta_tokens >= 1140
        assert fatigues == [u.fatigue_delta_tokens]

        # Non-clearing reload preserves sticky cache key; clear_history regenerates it
        worker.start_session(system_instruction="Test system prompt", clear_history=False)
        assert worker._openai_cache_key == key1
        worker.start_session(system_instruction="Test system prompt", clear_history=True)
        assert worker._openai_cache_key != key1

        # Verify TypeError fallback if an older SDK rejects prompt_cache_key
        strict_calls = []

        def strict_create(model, messages, stream=False, stream_options=None, reasoning_effort=None, tools=None):
            strict_calls.append(model)
            return []

        worker.client.chat.completions.create = strict_create
        worker._process_thought(prompt="Check TypeError fallback")
        assert len(strict_calls) == 1


def test_chatgpt_run_ephemeral_deliberation_no_reasoning_double_count(monkeypatch, tmp_path):
    """Verifies ChatGptWorker.run_ephemeral_deliberation() does not double-count reasoning_tokens."""
    from types import SimpleNamespace

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-test-key-12345"):
        worker = ChatGptWorker(agent_id="test_chatgpt_delib")
        worker.start_session(system_instruction="Test")

        # Case 1: completion_tokens already includes reasoning_tokens
        resp1 = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Audit brief."))],
            usage=SimpleNamespace(
                prompt_tokens=150,
                completion_tokens=90,
                total_tokens=240,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=60),
            ),
        )
        worker.client.chat.completions.create = MagicMock(return_value=resp1)
        res1 = worker.run_ephemeral_deliberation("sys", "user")
        assert res1["tokens"] == 240  # NOT 300!
        assert res1["prompt_tokens"] == 150
        assert res1["completion_tokens"] == 90
        assert res1["reasoning_tokens"] == 60

        # Case 2: completion_tokens == 0, reasoning_tokens > 0 -> include reasoning_tokens
        resp2 = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Reasoned brief."))],
            usage=SimpleNamespace(
                prompt_tokens=150,
                completion_tokens=0,
                total_tokens=0,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=60),
            ),
        )
        worker.client.chat.completions.create = MagicMock(return_value=resp2)
        res2 = worker.run_ephemeral_deliberation("sys", "user")
        assert res2["tokens"] == 210


