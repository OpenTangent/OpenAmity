import os
import sys
import pytest
from unittest.mock import MagicMock, patch


from core.gemini_worker import GeminiWorker
from core.settings_manager import SettingsManager


def test_gemini_worker_init_without_key(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value=""):
        worker = GeminiWorker(agent_id="test_gemini_nokey")
        assert worker.available is False
        assert "GEMINI_API_KEY not found" in worker.last_error


def test_gemini_worker_init_with_key(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client
            worker = GeminiWorker(agent_id="test_gemini_key")
            assert worker.available is True
            assert worker.api_key == "test_key_12345"


def test_gemini_worker_session_lifecycle(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client"):
            worker = GeminiWorker(agent_id="test_gemini_session")
            assert worker.is_running() is False

            worker.start_session("Test instructions", tools=[])
            assert worker.is_running() is True
            assert "Test instructions" in worker.sys_instruct

            worker.stop_session()
            assert worker.is_running() is False


def test_gemini_worker_reconcile_unfulfilled_tool_calls(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client"):
            from google.genai import types

            worker = GeminiWorker(agent_id="test_gemini_reconcile")
            worker.start_session("Test instructions", tools=[])

            # Simulate assistant turn with function call in chat history
            mock_chat = MagicMock()
            fc_part = types.Part.from_function_call(name="Terminal_check_status", args={"task_id": "4"})
            model_turn = types.Content(role="model", parts=[fc_part])
            mock_chat._curated_history = [model_turn]

            captured_messages = []
            def mock_send_stream(message):
                captured_messages.append(message)
                chunk = MagicMock()
                chunk.parts = [MagicMock(text="All good now.")]
                chunk.function_calls = []
                chunk.usage_metadata = None
                return [chunk]

            mock_chat.send_message_stream = mock_send_stream
            worker.thinker_chat = mock_chat

            # Broken loop: user sends next prompt without prior function response
            worker._process_thought(prompt="What is happening now?", image_path=None, yolo=False)

            assert len(captured_messages) == 1
            sent_content = captured_messages[0]
            # Must contain synthesized dummy function response + user prompt
            assert len(sent_content) == 2
            dummy_part = sent_content[0]
            assert dummy_part.function_response is not None
            assert dummy_part.function_response.name == "Terminal_check_status"
            assert "[Action cancelled or interrupted by system]" in dummy_part.function_response.response["result"]
            assert sent_content[1] == "What is happening now?"


def test_gemini_worker_reconcile_partial_tool_calls(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client"):
            from google.genai import types

            worker = GeminiWorker(agent_id="test_gemini_partial")
            worker.start_session("Test instructions", tools=[])

            mock_chat = MagicMock()
            fc1 = types.Part.from_function_call(name="ToolA", args={})
            fc2 = types.Part.from_function_call(name="ToolB", args={})
            model_turn = types.Content(role="model", parts=[fc1, fc2])
            mock_chat._curated_history = [model_turn]

            captured_messages = []
            def mock_send_stream(message):
                captured_messages.append(message)
                chunk = MagicMock()
                chunk.parts = [MagicMock(text="Partial ok.")]
                chunk.function_calls = []
                chunk.usage_metadata = None
                return [chunk]

            mock_chat.send_message_stream = mock_send_stream
            worker.thinker_chat = mock_chat

            def synchronous_thread(target, args=(), kwargs=None, daemon=None):
                m = MagicMock()
                m.start = lambda: target(*args, **(kwargs or {}))
                return m

            # Only respond to ToolA
            with patch("threading.Thread", side_effect=synchronous_thread):
                worker.send_function_responses([("ToolA", {"result": "success"})])

            assert len(captured_messages) == 1
            sent_content = captured_messages[0]
            assert len(sent_content) == 2
            names = [p.function_response.name for p in sent_content if getattr(p, "function_response", None)]
            assert "ToolA" in names
            assert "ToolB" in names


def test_gemini_worker_thinking_budget(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client"):
            worker = GeminiWorker(agent_id="test_gemini_thinking")
            worker.start_session("Test instructions", tools=[])
            assert worker.thinker_config is not None
            assert worker.thinker_config.thinking_config is not None
            # Default thinking level is "low", which maps to 1024 budget
            assert worker.thinker_config.thinking_config.thinking_budget == 1024
            assert worker.thinker_config.automatic_function_calling is not None
            assert worker.thinker_config.automatic_function_calling.disable is True

            # Test other thinking levels
            with patch.object(SettingsManager, "get", lambda self, key, default=None: "medium" if "thinking-level" in key else default):
                w2 = GeminiWorker(agent_id="test_gemini_medium")
                w2.start_session("Instructions")
                assert w2.thinker_config.thinking_config.thinking_budget == 4096

            with patch.object(SettingsManager, "get", lambda self, key, default=None: "max" if "thinking-level" in key else default):
                w3 = GeminiWorker(agent_id="test_gemini_max")
                w3.start_session("Instructions")
                assert w3.thinker_config.thinking_config.thinking_budget == -1


def test_subagent_worker_thinking_budget(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client"):
            from core.subagent_worker import SubagentWorker
            orch = MagicMock()
            orch.agent_id = "test_gemini"
            orch.cerebrum.tools = {}
            worker = SubagentWorker(subagent_id="test_sub_1", orchestrator=orch)
            assert worker.thinker_config is not None
            assert worker.thinker_config.thinking_config is not None
            # Default thinking level is "low" -> 1024
            assert worker.thinker_config.thinking_config.thinking_budget == 1024
            assert worker.thinker_config.automatic_function_calling is not None
            assert worker.thinker_config.automatic_function_calling.disable is True


def test_gemini_worker_light_model_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client

            worker = GeminiWorker(agent_id="test_gemini_fallback")
            worker.start_session("Test instructions", tools=[])
            assert worker.current_model == "gemini-3.8-flash"
            assert worker.light_model == "gemini-3.5-flash-lite"

            primary_chat = MagicMock()
            primary_chat.get_history.return_value = []
            # Primary chat fails with 429 quota error
            def fail_send_message_stream(msg):
                raise Exception("Resource has been exhausted (e.g. check quota, 429).")
            primary_chat.send_message_stream = fail_send_message_stream

            fallback_chat = MagicMock()
            chunk = MagicMock()
            chunk.parts = [MagicMock(text="Response from light model.")]
            chunk.function_calls = []
            chunk.usage_metadata = None
            fallback_chat.send_message_stream.return_value = [chunk]

            chats_created = []
            def mock_create_chat(model, config, history=None):
                if model == worker.light_model:
                    chats_created.append((model, fallback_chat))
                    return fallback_chat
                chats_created.append((model, primary_chat))
                return primary_chat

            mock_client.chats.create.side_effect = mock_create_chat
            worker.thinker_chat = primary_chat

            emitted_thoughts = []
            worker.thought_received.connect(lambda text, tools: emitted_thoughts.append(text))

            worker._process_thought(prompt="Hello", image_path=None, yolo=False)

            # Check that fallback happened to light model
            assert worker.current_model == "gemini-3.5-flash-lite"
            assert len(emitted_thoughts) == 1
            assert emitted_thoughts[0] == "Response from light model."


def test_gemini_worker_reformulator_afc_disabled(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client
            worker = GeminiWorker(agent_id="test_gemini_reform")

            mock_resp = MagicMock()
            mock_part = MagicMock()
            mock_part.text = "Standalone query"
            mock_resp.parts = [mock_part]
            mock_client.models.generate_content.return_value = mock_resp

            res = worker.reformulate_query("what about it?", [("User", "How is the weather?"), ("Assistant", "Sunny")])
            assert res == "Standalone query"
            assert mock_client.models.generate_content.called
            call_kwargs = mock_client.models.generate_content.call_args.kwargs
            config = call_kwargs.get("config")
            assert config is not None
            assert config.automatic_function_calling is not None
            assert config.automatic_function_calling.disable is True


def test_gemini_worker_503_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client

            worker = GeminiWorker(agent_id="test_gemini_503_fallback")
            worker.start_session("Test instructions", tools=[])
            assert worker.current_model == "gemini-3.8-flash"
            assert worker.light_model == "gemini-3.5-flash-lite"

            primary_chat = MagicMock()
            primary_chat.get_history.return_value = []

            # Simulate 503 UNAVAILABLE ServerError from primary model
            def fail_send_message_stream(msg):
                raise Exception("503 UNAVAILABLE. {'error': {'code': 503, 'message': 'The service is currently unavailable.', 'status': 'UNAVAILABLE'}}")
            primary_chat.send_message_stream = fail_send_message_stream

            fallback_chat = MagicMock()
            chunk = MagicMock()
            chunk.parts = [MagicMock(text="Response from light model after 503.")]
            chunk.function_calls = []
            chunk.usage_metadata = None
            fallback_chat.send_message_stream.return_value = [chunk]

            def mock_create_chat(model, config, history=None):
                if model == worker.light_model:
                    return fallback_chat
                return primary_chat

            mock_client.chats.create.side_effect = mock_create_chat
            worker.thinker_chat = primary_chat

            emitted_thoughts = []
            worker.thought_received.connect(lambda text, tools: emitted_thoughts.append(text))

            worker._process_thought(prompt="Test prompt", image_path=None, yolo=False)

            # Fallback must succeed without UnboundLocalError
            assert worker.current_model == "gemini-3.5-flash-lite"
            assert len(emitted_thoughts) == 1
            assert emitted_thoughts[0] == "Response from light model after 503."
            assert worker.is_processing is False


def test_gemini_worker_503_last_model_error(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client

            worker = GeminiWorker(agent_id="test_gemini_503_last")
            worker.start_session("Test instructions", tools=[])

            primary_chat = MagicMock()
            primary_chat.get_history.return_value = []
            fallback_chat = MagicMock()
            fallback_chat.get_history.return_value = []

            # Both models fail with 503
            def fail_send_message_stream(msg):
                raise Exception("503 UNAVAILABLE. {'error': {'code': 503, 'message': 'The service is currently unavailable.', 'status': 'UNAVAILABLE'}}")

            primary_chat.send_message_stream = fail_send_message_stream
            fallback_chat.send_message_stream = fail_send_message_stream

            def mock_create_chat(model, config, history=None):
                if model == worker.light_model:
                    return fallback_chat
                return primary_chat

            mock_client.chats.create.side_effect = mock_create_chat
            worker.thinker_chat = primary_chat

            emitted_errors = []
            worker.error_occurred.connect(lambda err: emitted_errors.append(err))

            worker._process_thought(prompt="Test prompt", image_path=None, yolo=False)

            assert len(emitted_errors) == 1
            assert "peak capacity (500/503)" in emitted_errors[0]
            assert worker.is_processing is False


def test_gemini_worker_process_thought_uncaught_exception_recovery(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client"):
            worker = GeminiWorker(agent_id="test_gemini_uncaught")
            worker.start_session("Test instructions", tools=[])
            worker.is_processing = True

            emitted_errors = []
            worker.error_occurred.connect(lambda err: emitted_errors.append(err))

            # Simulate unexpected bug inside _process_thought_locked
            with patch.object(worker, "_process_thought_locked", side_effect=RuntimeError("Unexpected glitch")):
                worker._process_thought(prompt="Hello", image_path=None, yolo=False)

            assert worker.is_processing is False
            assert len(emitted_errors) == 1
            assert "Gemini Worker Error: Unexpected glitch" in emitted_errors[0]


def test_subagent_worker_send_function_responses_strips_media(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client"):
            from core.subagent_worker import SubagentWorker
            orch = MagicMock()
            orch.agent_id = "test_gemini"
            orch.cerebrum.tools = {}
            worker = SubagentWorker(subagent_id="test_sub_media", orchestrator=orch)
            worker.available = True
            worker.thinker_chat = MagicMock()

            with patch("threading.Thread"), \
                 patch("google.genai.types.Part.from_function_response") as mock_from_fn:
                mock_from_fn.side_effect = lambda name, response: (name, response)
                worker.send_function_responses([
                    ("Media_generate", {"result": "ok", "media": ["/path/to/img.jpg"]})
                ])
                assert mock_from_fn.called
                call_args = mock_from_fn.call_args[1]
                assert call_args["name"] == "Media_generate"
                assert "media" not in call_args["response"]
                assert call_args["response"]["result"] == "ok"


def test_gemini_worker_get_and_set_session_history(monkeypatch, tmp_path):
    """Verifies that GeminiWorker exports and restores session history without name 'json' errors when tool calls and results are present."""
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client
            from google.genai import types

            worker = GeminiWorker(agent_id="test_gemini_history")
            worker.available = True
            worker.thinker_chat = MagicMock()

            # Construct mock history turns
            user_part = types.Part.from_text(text="What is the weather in Paris?")
            turn1 = types.Content(role="user", parts=[user_part])

            fc_part = types.Part.from_function_call(name="WebSearch_search", args={"query": "Paris weather"})
            turn2 = types.Content(role="model", parts=[fc_part])

            fr_part = types.Part.from_function_response(name="WebSearch_search", response={"result": "Sunny 22C"})
            turn3 = types.Content(role="user", parts=[fr_part])

            asst_part = types.Part.from_text(text="It is currently sunny and 22C in Paris.")
            turn4 = types.Content(role="model", parts=[asst_part])

            worker.thinker_chat._curated_history = [turn1, turn2, turn3, turn4]

            # Test export - must NOT raise NameError: name 'json' is not defined
            history = worker.get_session_history()
            assert len(history) == 4
            assert history[0]["role"] == "user"
            assert "What is the weather in Paris?" in history[0]["content"]

            assert history[1]["role"] == "assistant"
            assert "[Tool invocation: WebSearch_search(" in history[1]["content"]
            assert '"query": "Paris weather"' in history[1]["content"]

            assert history[2]["role"] == "user"
            assert "[Tool Result: WebSearch_search -> " in history[2]["content"]
            assert '"result": "Sunny 22C"' in history[2]["content"]

            assert history[3]["role"] == "assistant"
            assert "It is currently sunny and 22C in Paris." in history[3]["content"]

            # Test set_session_history
            worker.set_session_history(history)
            assert mock_client.chats.create.called


def test_gemini_worker_uploads_m4a_misnamed_mp4_with_audio_mime_and_polls_until_active(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    m4a_file = tmp_path / "podcast.mp4"
    m4a_file.write_bytes(b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00isommp42" + b"\x00" * 32)

    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client

            processing_file = MagicMock()
            processing_file.name = "files/abc123"
            processing_file.state = MagicMock()
            processing_file.state.name = "PROCESSING"

            active_file = MagicMock()
            active_file.name = "files/abc123"
            active_file.uri = "https://generativelanguage.googleapis.com/v1/files/abc123"
            active_file.state = MagicMock()
            active_file.state.name = "ACTIVE"

            mock_client.files.upload.return_value = processing_file
            mock_client.files.get.side_effect = [processing_file, active_file]

            worker = GeminiWorker(agent_id="test_gemini_poll")
            worker.start_session("Test instructions", tools=[])

            mock_chat = MagicMock()
            mock_chat._curated_history = []
            chunk = MagicMock()
            chunk.parts = [MagicMock(text="Audio processed cleanly.")]
            chunk.function_calls = []
            chunk.usage_metadata = None
            mock_chat.send_message_stream.return_value = [chunk]
            worker.thinker_chat = mock_chat

            def synchronous_thread(target, args=(), kwargs=None, daemon=None):
                m = MagicMock()
                m.start = lambda: target(*args, **(kwargs or {}))
                return m

            with patch("engrams.workers.gemini_worker.engram.worker.time.sleep") as mock_sleep, \
                 patch("threading.Thread", side_effect=synchronous_thread):
                worker.send_function_responses([
                    ("WhatsApp_unread", {"result": "Unread message", "media": [str(m4a_file)]})
                ])

            mock_client.files.upload.assert_called_once_with(
                file=str(m4a_file), config={"mime_type": "audio/mp4"}
            )
            assert mock_client.files.get.call_count == 2
            assert mock_sleep.call_count == 2
            sent_parts = mock_chat.send_message_stream.call_args.kwargs["message"]
            assert active_file in sent_parts


def test_gemini_worker_failed_file_processing_falls_back_to_stt(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    m4a_file = tmp_path / "voice.mp4"
    m4a_file.write_bytes(b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00isommp42" + b"\x00" * 32)

    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client

            processing_file = MagicMock()
            processing_file.name = "files/badfile"
            processing_file.state = MagicMock()
            processing_file.state.name = "PROCESSING"

            failed_file = MagicMock()
            failed_file.name = "files/badfile"
            failed_file.state = MagicMock()
            failed_file.state.name = "FAILED"
            failed_file.error = "Unsupported codec"

            mock_client.files.upload.return_value = processing_file
            mock_client.files.get.return_value = failed_file

            worker = GeminiWorker(agent_id="test_gemini_failed_file")
            worker.start_session("Test instructions", tools=[])

            mock_chat = MagicMock()
            mock_chat._curated_history = []
            chunk = MagicMock()
            chunk.parts = [MagicMock(text="Used STT fallback.")]
            chunk.function_calls = []
            chunk.usage_metadata = None
            mock_chat.send_message_stream.return_value = [chunk]
            worker.thinker_chat = mock_chat

            mock_stt = MagicMock()
            mock_stt.transcribe.return_value = "Hello from STT fallback"

            def synchronous_thread(target, args=(), kwargs=None, daemon=None):
                m = MagicMock()
                m.start = lambda: target(*args, **(kwargs or {}))
                return m

            with patch("engrams.workers.gemini_worker.engram.worker.time.sleep"), \
                 patch("core.local_stt.LocalSTT", return_value=mock_stt), \
                 patch("threading.Thread", side_effect=synchronous_thread):
                worker.send_function_responses([
                    ("WhatsApp_unread", {"result": "Unread message", "media": [str(m4a_file)]})
                ])

            mock_client.files.delete.assert_called_once_with(name="files/badfile")
            sent_parts = mock_chat.send_message_stream.call_args.kwargs["message"]
            assert len(sent_parts) == 1
            fn_resp = sent_parts[0].function_response.response["result"]
            assert "[Voice Message Transcription: Hello from STT fallback]" in fn_resp

            # Also verify _process_thought(audio_path=...) fallback when upload/processing fails
            mock_client.files.delete.reset_mock()
            mock_stt.transcribe.reset_mock()
            with patch("engrams.workers.gemini_worker.engram.worker.time.sleep"), \
                 patch("core.local_stt.LocalSTT", return_value=mock_stt):
                worker._process_thought(prompt="Listen to this", image_path=None, yolo=False, audio_path=str(m4a_file))

            mock_client.files.delete.assert_called_once_with(name="files/badfile")
            sent_prompt_parts = mock_chat.send_message_stream.call_args.kwargs["message"]
            assert any("Hello from STT fallback" in str(p) for p in sent_prompt_parts)


def test_gemini_worker_polling_timeout_cleans_up_and_falls_back(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    m4a_file = tmp_path / "slow.mp4"
    m4a_file.write_bytes(b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00isommp42" + b"\x00" * 32)

    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client

            processing_file = MagicMock()
            processing_file.name = "files/slowfile"
            processing_file.state = MagicMock()
            processing_file.state.name = "PROCESSING"
            mock_client.files.upload.return_value = processing_file
            mock_client.files.get.return_value = processing_file

            worker = GeminiWorker(agent_id="test_gemini_timeout")
            worker.start_session("Test instructions", tools=[])
            mock_chat = MagicMock()
            mock_chat._curated_history = []
            chunk = MagicMock()
            chunk.parts = [MagicMock(text="Recovered.")]
            chunk.function_calls = []
            chunk.usage_metadata = None
            mock_chat.send_message_stream.return_value = [chunk]
            worker.thinker_chat = mock_chat

            mock_stt = MagicMock()
            mock_stt.transcribe.return_value = "Timeout STT text"

            def synchronous_thread(target, args=(), kwargs=None, daemon=None):
                m = MagicMock()
                m.start = lambda: target(*args, **(kwargs or {}))
                return m

            monotonic_vals = iter([0.0, 0.5, 65.0])
            with patch("engrams.workers.gemini_worker.engram.worker.time.monotonic", side_effect=lambda: next(monotonic_vals, 65.0)), \
                 patch("engrams.workers.gemini_worker.engram.worker.time.sleep"), \
                 patch("core.local_stt.LocalSTT", return_value=mock_stt), \
                 patch("threading.Thread", side_effect=synchronous_thread):
                worker.send_function_responses([
                    ("WhatsApp_unread", {"result": "Unread", "media": [str(m4a_file)]})
                ])

            mock_client.files.delete.assert_called_once_with(name="files/slowfile")
            sent_parts = mock_chat.send_message_stream.call_args.kwargs["message"]
            assert "[Voice Message Transcription: Timeout STT text]" in sent_parts[0].function_response.response["result"]


def test_gemini_worker_400_inactive_file_purges_history_and_retries_same_model(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client") as mock_client_cls:
            from google.genai import types

            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client

            worker = GeminiWorker(agent_id="test_gemini_inactive_retry")
            worker.start_session("Test instructions", tools=[])
            primary_model = worker.primary_model

            stale_part = types.Part.from_uri(
                file_uri="https://generativelanguage.googleapis.com/v1/files/3098od3osg3o",
                mime_type="video/mp4",
            )
            history_turn = types.Content(role="user", parts=[types.Part.from_text(text="hi"), stale_part])

            chat = MagicMock()
            chat._curated_history = [history_turn]
            chat._comprehensive_history = [history_turn]

            calls = {"count": 0}
            def fake_send_stream(message):
                calls["count"] += 1
                if calls["count"] == 1:
                    raise Exception(
                        "400 FAILED_PRECONDITION. {'error': {'code': 400, 'message': 'The File 3098od3osg3o is not in an ACTIVE state and usage is not allowed.', 'status': 'FAILED_PRECONDITION'}}"
                    )
                chunk = MagicMock()
                chunk.parts = [MagicMock(text="Recovered on primary model.")]
                chunk.function_calls = []
                chunk.usage_metadata = None
                return [chunk]

            chat.send_message_stream.side_effect = fake_send_stream
            mock_client.chats.create.return_value = chat
            worker.thinker_chat = chat

            emitted_thoughts = []
            emitted_errors = []
            worker.thought_received.connect(lambda txt, fcs: emitted_thoughts.append(txt))
            worker.error_occurred.connect(lambda err: emitted_errors.append(err))

            worker._process_thought(prompt="Next turn", image_path=None, yolo=False)

            assert worker.current_model == primary_model
            assert calls["count"] == 2
            assert emitted_thoughts == ["Recovered on primary model."]
            assert emitted_errors == []
            assert all(getattr(p, "file_data", None) is None for p in history_turn.parts)


def test_gemini_worker_separates_400_precondition_from_429_quota(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client

            # 1) Non-file 400 FAILED_PRECONDITION must NOT trigger light fallback or quota error
            worker = GeminiWorker(agent_id="test_gemini_400_sep")
            worker.start_session("Test instructions", tools=[])
            primary_model = worker.primary_model

            primary_chat = MagicMock()
            primary_chat._curated_history = []
            primary_chat.send_message_stream.side_effect = Exception(
                "400 FAILED_PRECONDITION. {'error': {'code': 400, 'message': 'Billing precondition not met.', 'status': 'FAILED_PRECONDITION'}}"
            )
            worker.thinker_chat = primary_chat

            errors_400 = []
            worker.error_occurred.connect(lambda err: errors_400.append(err))
            worker._process_thought(prompt="Hello", image_path=None, yolo=False)

            assert worker.current_model == primary_model
            assert len(errors_400) == 1
            assert "400" in errors_400[0]
            assert "Precondition" in errors_400[0]
            assert "Quota" not in errors_400[0]

            # 2) 429 on primary + 429 on light model DOES fall back and emits 429 message
            worker2 = GeminiWorker(agent_id="test_gemini_429_sep")
            worker2.start_session("Test instructions", tools=[])
            chat_p = MagicMock()
            chat_p._curated_history = []
            chat_p.send_message_stream.side_effect = Exception("429 RESOURCE_EXHAUSTED: Quota exceeded.")
            chat_l = MagicMock()
            chat_l._curated_history = []
            chat_l.send_message_stream.side_effect = Exception("429 RESOURCE_EXHAUSTED: Quota exceeded.")
            mock_client.chats.create.side_effect = lambda model, config, history=None: chat_l if model == worker2.light_model else chat_p
            worker2.thinker_chat = chat_p

            errors_429 = []
            worker2.error_occurred.connect(lambda err: errors_429.append(err))
            worker2._process_thought(prompt="Hello", image_path=None, yolo=False)

            assert worker2.current_model == worker2.light_model
            assert len(errors_429) == 1
            assert "429" in errors_429[0]
            assert "Quota" in errors_429[0]
            assert "Precondition" not in errors_429[0]

            # 3) reformulate_query returns immediately on 400 FAILED_PRECONDITION without treating as 429
            mock_client.models.generate_content.side_effect = Exception("400 FAILED_PRECONDITION: bad state")
            out = worker.reformulate_query("it?", [("User", "Hi")])
            assert out == "it?"
            assert mock_client.models.generate_content.call_count == 1


def test_gemini_worker_usage_metadata_thoughts_cache_and_midstream_capture(monkeypatch, tmp_path):
    """Regression test for Fix 4(c): Gemini captures last non-null usage_metadata,
    bills thoughts_token_count in fatigue_delta, reports cached_content_token_count,
    and wires record_cache_miss_tokens() on System_contemplate cache misses."""
    from types import SimpleNamespace
    from core.base_cognitive_worker import TurnUsage

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))
    with patch.object(SettingsManager, "get_env", return_value="test_key_12345"):
        with patch("google.genai.Client"):
            worker = GeminiWorker(agent_id="test_gemini_usage_4c")
            worker.start_session("Test instructions", tools=[])

            prompt_text = "Explain morphological memory dynamics in detail."
            est_in = int(len(prompt_text) / 4)

            # Chunk 1 carries text + usage_metadata; trailing chunk has usage_metadata=None
            chunk1 = MagicMock()
            chunk1.parts = [MagicMock(text="Here is a detailed analysis.")]
            chunk1.function_calls = []
            chunk1.usage_metadata = SimpleNamespace(
                prompt_token_count=22000,
                cached_content_token_count=18000,
                candidates_token_count=400,
                thoughts_token_count=3000,
                total_token_count=25400,
            )
            chunk2 = MagicMock()
            chunk2.parts = []
            chunk2.function_calls = []
            chunk2.usage_metadata = None

            mock_chat = MagicMock()
            mock_chat._curated_history = []
            mock_chat.send_message_stream.return_value = [chunk1, chunk2]
            worker.thinker_chat = mock_chat

            usages = []
            fatigues = []
            worker.usage_reported.connect(lambda u: usages.append(u))
            worker.tokens_consumed.connect(lambda t: fatigues.append(t))

            worker._process_thought(prompt=prompt_text, image_path=None, yolo=False)

            assert len(usages) == 1
            u = usages[0]
            assert isinstance(u, TurnUsage)
            assert u.provider_id == "gemini"
            assert u.prompt_tokens == 22000
            assert u.cached_read_tokens == 18000
            assert u.uncached_input_tokens == 4000
            assert u.output_tokens == 400
            assert u.thoughts_tokens == 3000
            assert u.total_api_tokens == 25400
            # effective_billed = 4000 + round(0.10*18000) + 400 + 3000 = 9200
            assert u.effective_billed_tokens == 9200
            assert u.estimated is False
            # fatigue_delta includes thoughts_token_count (400 + 3000 + est_in), excludes 22k prompt prefix
            assert u.fatigue_delta_tokens == 3400 + est_in
            assert fatigues == [3400 + est_in]
            # No effort override -> no contemplate cache-miss tokens recorded
            assert worker.consume_cache_miss_tokens() == 0

            # Now test System_contemplate effort override with cached_read == 0 -> records cache miss
            chunk_miss = MagicMock()
            chunk_miss.parts = [MagicMock(text="Deep contemplation result.")]
            chunk_miss.function_calls = []
            chunk_miss.usage_metadata = SimpleNamespace(
                prompt_token_count=22000,
                cached_content_token_count=0,
                candidates_token_count=500,
                thoughts_token_count=4500,
                total_token_count=27000,
            )
            mock_chat.send_message_stream.return_value = [chunk_miss]
            worker.set_turn_effort_override("high")
            worker._process_thought(prompt=prompt_text, image_path=None, yolo=False)

            assert worker.get_turn_effort_override() is None
            assert worker.consume_cache_miss_tokens() == 22000
            assert worker.consume_cache_miss_tokens() == 0  # drained

def test_gemini_get_session_history_coalesces_streamed_chunks_and_skips_thoughts(isolated_agent_env):
    """Regression for v0.4.1 dogfooding Finding #10: google-genai SSE chunks must not inflate message counts."""
    from types import SimpleNamespace
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set_env("GEMINI_API_KEY", "fake_key")
    with patch("engrams.workers.gemini_worker.engram.worker.genai.Client") as mock_client_cls:
        mock_client_cls.return_value = MagicMock()
        worker = GeminiWorker(agent_id=agent_id)
        if worker is not None:
            worker.available = True
            worker.thinker_chat = MagicMock()

            thought_chunk = SimpleNamespace(role="model", parts=[SimpleNamespace(thought=True, text="internal reasoning")])
            text_c1 = SimpleNamespace(role="model", parts=[SimpleNamespace(thought=False, text="Hello ")])
            text_c2 = SimpleNamespace(role="model", parts=[SimpleNamespace(thought=False, text="world!")])
            fc_chunk = SimpleNamespace(
                role="model",
                parts=[SimpleNamespace(thought=False, text=None, function_call=SimpleNamespace(name="Ping", args={"x": 1}))],
            )
            user_turn = SimpleNamespace(role="user", parts=[SimpleNamespace(thought=False, text="Hi")])
            fr_turn = SimpleNamespace(
                role="user",
                parts=[SimpleNamespace(thought=False, text=None, function_call=None, function_response=SimpleNamespace(name="Ping", response={"ok": True}))],
            )
            final_c1 = SimpleNamespace(role="model", parts=[SimpleNamespace(thought=False, text="All ")])
            final_c2 = SimpleNamespace(role="model", parts=[SimpleNamespace(thought=False, text="done.")])

            # 8 raw SDK entries across 4 logical turns (user -> model -> user(fr) -> model)
            worker.thinker_chat._curated_history = [
                user_turn,
                thought_chunk,
                text_c1,
                text_c2,
                fc_chunk,
                fr_turn,
                thought_chunk,
                final_c1,
                final_c2,
            ]

            history = worker.get_session_history()
            assert len(history) == 4
            assert history[0] == {"role": "user", "content": "Hi"}
            assert history[1]["role"] == "assistant"
            assert history[1]["content"].startswith("Hello world!\n[Tool invocation: Ping(")
            assert "internal reasoning" not in history[1]["content"]
            assert history[2]["role"] == "user"
            assert "[Tool Result: Ping ->" in history[2]["content"]
            assert history[3] == {"role": "assistant", "content": "All done."}
