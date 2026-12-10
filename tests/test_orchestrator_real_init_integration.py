"""Real `AmityOrchestrator.__init__` & Hot/Cold Async Integration Smoke Tests.

Explicitly avoids `AmityOrchestrator.__new__` bypasses: constructs real
`AmityOrchestrator(agent_id=...)` instances (patching ONLY `AudioService`
hardware and LLM SDK HTTP clients) and verifies:
  (a) Cold boot -> `wake_up` -> turn -> `Tools_discover` -> `Tools_invoke`
      (including async `_call_id` routing & `on_tool_started`/`on_tool_finished`
      tool-pip signals) -> clean `shutdown()` with 0 leaked threads.
  (b) `toggle_pause`, `on_audio_prompt_ready`, `on_audio_error`, `_is_worker_mismatch`.
  (c) `AgentManager.stop_agent` end-to-end lifecycle & thread teardown.
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from core.agent_manager import AgentManager
from core.orchestrator import AmityOrchestrator
from core.settings_manager import SettingsManager


def _make_fake_audio_service(*args, **kwargs):
    svc = MagicMock()
    svc.listening_started = MagicMock()
    svc.listening_stopped = MagicMock()
    svc.prompt_ready = MagicMock()
    svc.error_occurred = MagicMock()
    return svc


def _configure_gemini_agent(agent_id: str) -> SettingsManager:
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.name", "IntegrationAgent")
    sm.set("core.first-run", False)
    sm.set("core.api-provider", "gemini")
    sm.set("core.gemini.model", "gemini-3.8-flash")
    sm.set("core.gemini.light-model", "gemini-3.5-flash-lite")
    sm.set("core.tools.deferred_loading", True)
    sm.set("core.tools.terminal", True)
    sm.set("core.tools.speaker", True)
    sm.set("core.tools.whatsapp", False)
    sm.set("core.tools.email", False)
    sm.set("core.tools.browser", False)
    sm.set("core.tools.mastodon", False)
    sm.set("core.tools.moltbook", False)
    sm.set("core.somatic.quiet-hours-enabled", False)
    sm.set("core.paused", False)
    sm.set_env("GEMINI_API_KEY", "fake-integration-gemini-key")
    sm.save()
    return sm


def test_real_orchestrator_cold_boot_tools_discover_async_invoke_and_clean_shutdown(
    isolated_agent_env, fast_mempalace_embedder
):
    agent_id = isolated_agent_env["agent_id"]
    _configure_gemini_agent(agent_id)

    # Scripted Gemini chat stream across 3 turns:
    # Turn 1: Tools_discover(domain="Terminal")
    # Turn 2: Tools_invoke(tool_name="Terminal_run_async", arguments={"command": "echo oa_async_ok"})
    # Turn 3: Speaker_output_text(text="Done running async command.")
    turn_idx = {"n": 0}
    captured_tool_responses = []

    def _fake_send_message_stream(message):
        n = turn_idx["n"]
        turn_idx["n"] += 1
        if n > 0:
            captured_tool_responses.append(message)

        if n == 0:
            fc = SimpleNamespace(name="Tools_discover", args={"domain": "Terminal"})
            return iter(
                [
                    SimpleNamespace(
                        parts=[SimpleNamespace(text="Let me inspect Terminal tools.")],
                        function_calls=[fc],
                        usage_metadata=SimpleNamespace(
                            prompt_token_count=100,
                            candidates_token_count=20,
                            thoughts_token_count=5,
                            total_token_count=125,
                        ),
                    )
                ]
            )
        if n == 1:
            fc = SimpleNamespace(
                name="Tools_invoke",
                args={
                    "tool_name": "Terminal_run_async",
                    "arguments": {"command_str": "echo oa_async_ok"},
                },
            )
            return iter(
                [
                    SimpleNamespace(
                        parts=[SimpleNamespace(text="Running async command via Tools_invoke.")],
                        function_calls=[fc],
                        usage_metadata=SimpleNamespace(
                            prompt_token_count=140,
                            candidates_token_count=25,
                            thoughts_token_count=5,
                            total_token_count=170,
                        ),
                    )
                ]
            )
        if n == 2:
            fc = SimpleNamespace(
                name="Speaker_output_text",
                args={"text": "Done running async command."},
            )
            return iter(
                [
                    SimpleNamespace(
                        parts=[SimpleNamespace(text="Replying to user now.")],
                        function_calls=[fc],
                        usage_metadata=SimpleNamespace(
                            prompt_token_count=180,
                            candidates_token_count=15,
                            thoughts_token_count=5,
                            total_token_count=200,
                        ),
                    )
                ]
            )
        return iter(
            [
                SimpleNamespace(
                    parts=[SimpleNamespace(text="Cycle complete.")],
                    function_calls=[],
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=190,
                        candidates_token_count=10,
                        thoughts_token_count=0,
                        total_token_count=200,
                    ),
                )
            ]
        )

    fake_chat = MagicMock()
    fake_chat._curated_history = []
    fake_chat.send_message_stream.side_effect = _fake_send_message_stream

    fake_genai_client = MagicMock()
    fake_genai_client.chats.create.return_value = fake_chat

    with (
        patch("core.orchestrator.AudioService", side_effect=_make_fake_audio_service),
        patch("google.genai.Client", return_value=fake_genai_client),
    ):
        orch = AmityOrchestrator(agent_id=agent_id)
        try:
            assert orch.agent_id == agent_id
            assert orch.cognitive_worker is not None
            assert orch.cognitive_worker.available is True

            # Track tool-pip signals and async Terminal execution _call_id propagation
            started_pips = []
            finished_pips = []
            async_call_ids = []
            cycle_done = threading.Event()
            async_finished = threading.Event()

            orch.on_tool_started.connect(
                lambda cid, tname, icon, color, text, is_async: started_pips.append(
                    (cid, tname, is_async, text)
                )
            )
            orch.on_tool_finished.connect(
                lambda cid: (finished_pips.append(cid), async_finished.set())
            )
            orch.on_busy_state_changed.connect(
                lambda busy, _speaking: cycle_done.set() if (not busy and turn_idx["n"] >= 3) else None
            )

            # Spy on Terminal.execute to verify `_call_id` passed cleanly through `Tools_invoke`
            term_tool = orch.cerebrum._find_tool("Terminal")
            assert term_tool is not None
            orig_term_exec = term_tool.execute

            def _spy_term_exec(cmd, *a, **kw):
                if cmd == "run_async":
                    async_call_ids.append(kw.get("_call_id"))
                return orig_term_exec(cmd, *a, **kw)

            term_tool.execute = _spy_term_exec

            # 1. Cold boot -> wake_up -> turn
            prompt = orch.mempalace_manager.wake_up()
            assert isinstance(prompt, str) and len(prompt) > 0

            orch.process_input("Please discover Terminal and run echo oa_async_ok asynchronously.")
            assert cycle_done.wait(timeout=8.0), "Orchestrator turn did not complete in time"

            # Wait for the real async echo subprocess to finish and emit on_tool_finished
            assert async_finished.wait(timeout=5.0), "Async Terminal_run_async pip did not finish"

            # Verify Tools_discover ran and returned cold Terminal command schemas
            assert len(captured_tool_responses) >= 2
            discover_resp_text = str(captured_tool_responses[0])
            assert "Terminal_" in discover_resp_text
            assert '"total_matches": 2' in discover_resp_text

            # Verify Tools_invoke unwrapped async pip flag AND forwarded exact `_call_id`
            invoke_pips = [p for p in started_pips if "Tools_invoke" in p[3]]
            assert len(invoke_pips) == 1
            invoke_cid, _, invoke_is_async, _ = invoke_pips[0]
            assert invoke_is_async is True, "Tools_invoke wrapping Terminal_run_async must emit is_async=True pip"
            assert async_call_ids == [invoke_cid], f"Expected _call_id {invoke_cid!r}, got {async_call_ids!r}"
            assert invoke_cid in finished_pips
        finally:
            orch.shutdown(force_sleep=False)

        # Verify clean shutdown with 0 leaked orchestrator background threads
        gc_t = getattr(orch, "_subagent_gc_thread", None)
        if gc_t is not None:
            gc_t.join(timeout=1.5)
            assert not gc_t.is_alive(), "Leaked _subagent_gc_thread after shutdown"
        pe_t = getattr(orch.pulse_engine, "schedule_thread", None) if orch.pulse_engine else None
        if pe_t is not None:
            pe_t.join(timeout=1.5)
            assert not pe_t.is_alive(), "Leaked pulse_engine.schedule_thread after shutdown"


def test_real_orchestrator_toggle_pause_audio_callbacks_and_worker_mismatch(
    isolated_agent_env, fast_mempalace_embedder
):
    agent_id = isolated_agent_env["agent_id"]
    sm = _configure_gemini_agent(agent_id)
    fake_genai_client = MagicMock()

    with (
        patch("core.orchestrator.AudioService", side_effect=_make_fake_audio_service),
        patch("google.genai.Client", return_value=fake_genai_client),
    ):
        orch = AmityOrchestrator(agent_id=agent_id)
        try:
            # 1. _is_worker_mismatch: False initially, True on API key change / provider switch / None worker
            assert orch._is_worker_mismatch() is False

            sm.set_env("GEMINI_API_KEY", "rotated-new-key")
            assert orch._is_worker_mismatch() is True
            sm.set_env("GEMINI_API_KEY", "fake-integration-gemini-key")
            assert orch._is_worker_mismatch() is False

            sm.set("core.api-provider", "claude")
            assert orch._is_worker_mismatch() is True
            sm.set("core.api-provider", "gemini")
            assert orch._is_worker_mismatch() is False

            saved_worker = orch.cognitive_worker
            orch.cognitive_worker = None
            assert orch._is_worker_mismatch() is True
            orch.cognitive_worker = saved_worker

            # 2. toggle_pause -> pauses cleanly and rejects inputs; second toggle resumes
            pause_events = []
            paused_event = threading.Event()

            def _on_pause_changed(val):
                pause_events.append(val)
                if val is True:
                    paused_event.set()

            orch.on_paused_state_changed.connect(_on_pause_changed)
            orch.toggle_pause()
            # toggle_pause may spawn a short worker thread when pausing; wait for both flag and signal
            assert paused_event.wait(timeout=3.0) is True
            deadline = time.monotonic() + 3.0
            while not orch.is_paused and time.monotonic() < deadline:
                time.sleep(0.02)
            assert orch.is_paused is True
            assert sm.get("core.paused", False) is True
            assert True in pause_events

            # Input is rejected while paused (does not call worker.send_prompt)
            with patch.object(orch.cognitive_worker, "send_prompt") as m_send:
                orch.process_input("Should be ignored while paused")
                assert m_send.call_count == 0

            orch.toggle_pause()
            assert orch.is_paused is False
            assert sm.get("core.paused", True) is False
            assert False in pause_events

            # 3. on_audio_prompt_ready: standard path, empty path, and interjection path
            with patch.object(orch, "process_input") as m_proc, patch.object(
                orch, "finish_thinking"
            ) as m_fin:
                orch.on_audio_prompt_ready("Voice hello", "/tmp/voice.wav")
                m_proc.assert_called_once_with("Voice hello", audio_path="/tmp/voice.wav")
                orch.on_audio_prompt_ready("", None)
                m_fin.assert_called_once()

            with patch.object(orch, "process_text_input") as m_pti:
                orch._audio_interjection_in_progress = True
                orch.on_audio_prompt_ready("Hold on!", "/tmp/interj.wav")
                assert orch._audio_interjection_in_progress is False
                m_pti.assert_called_once_with("Hold on!", audio_path="/tmp/interj.wav")

                orch._audio_interjection_in_progress = True
                orch.on_audio_prompt_ready("", None)
                assert orch._audio_interjection_in_progress is False
                assert m_pti.call_count == 1

            # 4. on_audio_error: appends System Warning, resets interjection & listening state
            listening_states = []
            conv_msgs = []
            orch.on_listening_state_changed.connect(listening_states.append)
            orch.on_message_appended.connect(lambda sender, txt: conv_msgs.append((sender, txt)))
            orch._audio_interjection_in_progress = True
            orch.is_busy = False
            orch.on_audio_error("Microphone unplugged")
            assert orch._audio_interjection_in_progress is False
            assert False in listening_states
            assert any("Microphone unplugged" in msg for _, msg in conv_msgs)
        finally:
            orch.shutdown(force_sleep=False)


def test_agent_manager_start_and_stop_agent_real_lifecycle(
    isolated_agent_env, fast_mempalace_embedder
):
    agent_id = isolated_agent_env["agent_id"]
    _configure_gemini_agent(agent_id)
    fake_genai_client = MagicMock()

    with (
        patch("core.orchestrator.AudioService", side_effect=_make_fake_audio_service),
        patch("google.genai.Client", return_value=fake_genai_client),
    ):
        am = AgentManager()
        try:
            orch = am.start_agent(agent_id)
            assert am.get_orchestrator(agent_id) is orch
            # Idempotent second call returns same instance
            assert am.start_agent(agent_id) is orch

            uid = am.get_agent_uid(agent_id)
            assert am.get_agent_id_by_uid(uid) == agent_id

            with patch.object(
                am.chatroom_notifier, "cancel_room_notifications_for_agent"
            ) as m_cancel:
                am.stop_agent(agent_id)
                m_cancel.assert_called_once_with(None, uid)

            assert am.get_orchestrator(agent_id) is None
            assert getattr(orch, "_shutdown_flag", False) is True
            gc_t = getattr(orch, "_subagent_gc_thread", None)
            if gc_t is not None:
                gc_t.join(timeout=1.5)
                assert not gc_t.is_alive()
        finally:
            am.stop_chatroom_notifier()
            am.stop_hook_server()
