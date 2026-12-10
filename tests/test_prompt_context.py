import json
import os
import shutil
import tempfile
import threading
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest
from core.config_manager import ConfigManager
from core.mempalace_manager import MemPalaceManager
from core.orchestrator import AmityOrchestrator
from core.prompt_context import (MEMORY_BEGIN, MEMORY_END, fit_system_prompt,
                                 replace_memory_context, prompt_byte_limit)

class Settings:
    def __init__(self, limit=2000): self.limit=limit
    def get(self, key, default=None):
        return {"core.api-provider":"openrouter", "core.openrouter.model":"fixture/model",
                "core.provider_context_limits":{"openrouter/fixture/model":{
                    "context_tokens":self.limit,"output_reserve_tokens":0,
                    "history_reserve_tokens":0,"framing_reserve_tokens":0}}}.get(key,default)

def prompt(memory):
    return "PROTECTED IDENTITY\n" + MEMORY_BEGIN + memory + MEMORY_END + "\nPROTECTED MANUAL"

def test_provider_limit_protects_identity_and_manual():
    settings=Settings(220)
    text=fit_system_prompt(prompt("é"*200),settings)
    assert len(text.encode("utf-8"))<=prompt_byte_limit(settings)
    assert "PROTECTED IDENTITY" in text and "PROTECTED MANUAL" in text
    assert "truncated" in text
    with pytest.raises(ValueError):fit_system_prompt(prompt("hello"),Settings(20))

def test_tool_schema_counts_against_provider_budget():
    with pytest.raises(ValueError):prompt_byte_limit(Settings(100),[{"description":"x"*200}])


def test_prompt_byte_limit_64k_model_with_65kb_tools_no_crash():
    """65536-token context with default reserves and ~65KB tool schemas must not raise ValueError."""
    class _64KSettings:
        def get(self, key, default=None):
            return {
                "core.api-provider": "openrouter",
                "core.openrouter.model": "fixture/64k-model",
                "core.provider_context_limits": {
                    "openrouter/fixture/64k-model": {
                        "context_tokens": 65536,
                        "output_reserve_tokens": 4096,
                        "history_reserve_tokens": 8192,
                        "framing_reserve_tokens": 1024,
                    }
                },
            }.get(key, default)

    # Build ~65KB serialized tool declarations (~66,560 UTF-8 bytes)
    large_tools = [
        {"name": f"Tool_{i}", "description": "d" * 640}
        for i in range(100)
    ]
    raw_bytes = len(json.dumps(large_tools, ensure_ascii=False).encode("utf-8"))
    assert raw_bytes >= 65000

    budget = prompt_byte_limit(_64KSettings(), large_tools)
    assert budget > 15000
    # Verify a realistic system prompt fits cleanly
    sys_prompt = prompt("M" * 4000)
    fitted = fit_system_prompt(sys_prompt, _64KSettings(), large_tools)
    assert fitted == sys_prompt

def test_replace_preserves_other_memory_and_removes_old_prospective():
    old=prompt("\nmirrors and continuity\n--- Morphological Memory (Prospective Attractors [Rev: 1]) ---\nold drawer")
    new=replace_memory_context(old,"[Rev: 2] new drawer")
    assert "old drawer" not in new and "new drawer" in new
    assert "mirrors and continuity" in new
    assert replace_memory_context(new,"[Rev: 3] latest").count("Prospective rule:")==1

@pytest.mark.parametrize("module,class_name",[("openrouter_worker","OpenRouterWorker"),
    ("chatgpt_worker","ChatGptWorker"),("claude_worker","ClaudeWorker"),
    ("deepseek_worker","DeepSeekWorker")])
def test_actual_worker_adapter_keeps_history(module,class_name):
    import importlib
    cls=getattr(importlib.import_module("core."+module),class_name)
    worker=cls.__new__(cls);worker.settings=Settings();worker.tools=[]
    worker.history=[{"role":"tool","content":"[Rev: 1] historical response"}]
    worker.sys_instruct=prompt("--- Morphological Memory (Prospective Attractors [Rev: 1]) ---\nold")
    worker.update_system_instruction(replace_memory_context(worker.sys_instruct,"[Rev: 2] fresh drawer"))
    assert "fresh drawer" in worker.sys_instruct and "old" not in worker.sys_instruct
    assert len(worker.history)==1

def test_gemini_adapter_recreates_chat_with_history():
    from core.gemini_worker import GeminiWorker
    from google.genai import types
    worker=GeminiWorker.__new__(GeminiWorker);worker.settings=Settings();worker.tools=[]
    worker.thinker_chat=object();worker.thinker_config=types.GenerateContentConfig(system_instruction=prompt("old"))
    worker.current_thinker_model="fixture";worker.client=MagicMock()
    history=["paired calls preserved"];worker._get_chat_history=lambda:history
    worker.update_system_instruction(prompt("fresh"))
    assert worker.client.chats.create.call_args.kwargs["history"]==history
    assert "fresh" in worker.thinker_config.system_instruction

def test_real_tool_orchestrator_worker_refresh_round_trip():
    from core.orchestrator import AmityOrchestrator as Orchestrator
    from core.openrouter_worker import OpenRouterWorker
    from tools.mempalace_tool import MemPalaceTool
    orch=Orchestrator.__new__(Orchestrator);orch.settings_manager=Settings(4000)
    orch.system_prompt=prompt("mirrors\n--- Morphological Memory (Prospective Attractors [Rev: 1]) ---\nold drawer")
    sys_before = orch.system_prompt
    orch.build_system_prompt=MagicMock()
    orch.cerebrum=SimpleNamespace(get_all_tool_declarations=lambda:[])
    worker=OpenRouterWorker.__new__(OpenRouterWorker);worker.settings=orch.settings_manager;worker.tools=[]
    worker.history=[{"role":"tool","content":"[Rev: 1] old drawer"}];worker.sys_instruct=orch.system_prompt
    worker.update_system_instruction = MagicMock()
    orch.gemini_worker=worker;orch.agent_id="fixture"
    orch.mempalace_manager=SimpleNamespace(refresh_prospective_anchors=lambda:"[Notice: Supersedes prior Rev: 1]\n[Rev: 2] fresh drawer")
    tool=MemPalaceTool.__new__(MemPalaceTool);tool.orchestrator=orch;tool.manager=orch.mempalace_manager
    result=tool.execute("refresh_prospective_anchors",{})
    # Tool returns the refreshed attractors immediately in tool response
    assert "fresh drawer" in result
    # System instruction remains 100% immutable mid-session (zero KV-cache bust)
    assert orch.system_prompt == sys_before
    assert worker.sys_instruct == sys_before
    assert not orch.build_system_prompt.called
    assert not worker.update_system_instruction.called
    # Refreshed delta is queued for turn-level dynamic injection and consumed once
    queued = orch.consume_pending_prospective_refresh()
    assert "fresh drawer" in queued
    assert orch.consume_pending_prospective_refresh() == ""
    assert len(worker.history)==1


def test_async_query_prep_prospective_shift_injects_turn_delta_without_cache_bust():
    """Interlocutor prospective shifts must inject into the dynamic user turn, never mutate system_instruction."""
    from core.orchestrator import AmityOrchestrator as Orchestrator

    orch = Orchestrator.__new__(Orchestrator)
    orch.agent_id = "cache_safe_agent"
    orch.settings_manager = Settings(4000)
    orch.config_manager = SimpleNamespace(get=lambda k, d=None: "Andrew" if k == "user-full-name" else d)
    orch.system_prompt = prompt("mirrors\n--- Morphological Memory (Prospective Attractors [Rev: 1]) ---\nold drawer")
    sys_before = orch.system_prompt
    orch._last_prospective_context = "--- Morphological Memory (Prospective Attractors [Rev: 1]) ---\nold drawer"
    orch._pending_prospective_refresh = None
    orch.last_action_result = None
    orch.save_session_state = MagicMock()
    orch.finish_thinking = MagicMock()
    orch.set_busy_state = MagicMock()

    worker = MagicMock()
    worker.sys_instruct = sys_before
    orch.gemini_worker = worker

    shifted_block = "--- Morphological Memory (Prospective Attractors [Rev: 2]) ---\n- [Drawer #d42] Andrew project notes"
    orch.mempalace_manager = SimpleNamespace(
        _morpho_enabled=True,
        _load_mirrors=lambda: {},
        _get_prospective_memory_context=lambda active_perspectives=None: shifted_block,
        _get_budget=lambda name, fallback=2400: 2400,
    )

    # Turn 1: prospective shift injects delta into user-turn prompt, zero system_prompt mutation
    orch.current_user_prompt = "Let's check the notes."
    orch._async_query_prep(orch.current_user_prompt, [], None)
    assert orch.system_prompt == sys_before
    assert not worker.update_system_instruction.called
    sent_turn1 = worker.send_prompt.call_args[0][0]
    assert "[Prospective Memory Refresh" in sent_turn1
    assert "Drawer #d42" in sent_turn1

    # Turn 2: identical prospective context is deduplicated (0 duplicate bytes)
    worker.send_prompt.reset_mock()
    orch.current_user_prompt = "Anything else?"
    orch._async_query_prep(orch.current_user_prompt, [], None)
    assert not worker.update_system_instruction.called
    sent_turn2 = worker.send_prompt.call_args[0][0]
    assert "[Prospective Memory Refresh" not in sent_turn2
    assert "Drawer #d42" not in sent_turn2

    # Oversized prospective delta is bounded cleanly to prospective_max_chars
    orch.mempalace_manager._get_budget = lambda name, fallback=2400: 180
    delta = orch.deliver_memory_refresh("X" * 500)
    assert len(delta) <= 180
    assert delta.endswith("...")


def test_orchestrator_async_query_prep_with_custom_user_name(monkeypatch, tmp_path):
    cfg_file = str(tmp_path / "config.json")
    with open(cfg_file, "w") as f:
        json.dump({"user-full-name": "Bob Builder"}, f)

    monkeypatch.setattr("config.paths.get_config_file", lambda: cfg_file)
    monkeypatch.setattr("config.paths.get_app_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = "test_agent"
    orch.config_manager = ConfigManager(config_file=cfg_file)
    orch.last_action_result = None
    orch.current_user_prompt = "Can you help me build a wall?"

    mock_worker = MagicMock()
    mock_worker.reformulate_query.return_value = "Can you help me build a wall?"
    orch.gemini_worker = mock_worker

    orch._async_query_prep("Can you help me build a wall?", [], None)

    assert mock_worker.send_prompt.called
    sent_prompt = mock_worker.send_prompt.call_args[0][0]
    assert "[CHANNEL: LOCAL_GUI]" in sent_prompt
    assert "[Bob Builder (User)]: Can you help me build a wall?" in sent_prompt


def test_orchestrator_async_query_prep_fallback_when_name_empty(monkeypatch, tmp_path):
    cfg_file = str(tmp_path / "config.json")
    with open(cfg_file, "w") as f:
        json.dump({"user-full-name": ""}, f)

    monkeypatch.setattr("config.paths.get_config_file", lambda: cfg_file)
    monkeypatch.setattr("config.paths.get_app_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = "test_agent"
    orch.config_manager = ConfigManager(config_file=cfg_file)
    orch.last_action_result = None
    orch.current_user_prompt = "Hello!"

    mock_worker = MagicMock()
    mock_worker.reformulate_query.return_value = "Hello!"
    orch.gemini_worker = mock_worker

    orch._async_query_prep("Hello!", [], None)

    assert mock_worker.send_prompt.called
    sent_prompt = mock_worker.send_prompt.call_args[0][0]
    assert "[CHANNEL: LOCAL_GUI]" in sent_prompt
    assert "[User (User)]: Hello!" in sent_prompt


def test_orchestrator_annotations_resolve_eagerly():
    """Ensure all AmityOrchestrator method annotations resolve cleanly (Python <=3.13 compatibility)."""
    import inspect
    import typing
    import tools.mempalace_tool as mempalace_tool_mod

    for name, member in inspect.getmembers(AmityOrchestrator, predicate=inspect.isfunction):
        hints = typing.get_type_hints(member)
        assert isinstance(hints, dict), f"Expected dict of type hints for {name}"

    assert "Optional" in vars(mempalace_tool_mod)


@pytest.fixture
def temp_wake_agent_env(monkeypatch, fast_mempalace_embedder):
    temp_dir = tempfile.mkdtemp(prefix="openamity_test_wake_")
    monkeypatch.setattr("config.paths.get_app_data_dir", lambda: temp_dir)
    monkeypatch.setattr("config.paths.get_config_file", lambda: os.path.join(temp_dir, "config.json"))
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: os.path.join(temp_dir, "agents", aid or "default"))
    monkeypatch.setattr("config.paths.get_mempalace_dir", lambda aid: os.path.join(temp_dir, "agents", aid or "default", "mempalace"))
    monkeypatch.setattr("config.paths.get_settings_file", lambda aid=None: os.path.join(temp_dir, "agents", aid or "default", "settings.json"))

    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


def test_mempalace_wake_up_includes_current_datetime(temp_wake_agent_env):
    """Verify that MemPalaceManager.wake_up includes the temporal wake context."""
    mp = MemPalaceManager(agent_id="test-wake-agent")
    context = mp.wake_up()

    assert "[Wake Context: Current Date & Time is " in context
    now = datetime.now()
    assert str(now.year) in context


def test_orchestrator_startup_lifecycle_event_has_datetime(temp_wake_agent_env):
    """Verify that Orchestrator initializes with a startup lifecycle event containing the timestamp."""
    with patch("core.orchestrator.AudioService"), \
         patch("core.orchestrator.PulseEngine"):
        orch = AmityOrchestrator(agent_id="test-orch-startup")
        assert orch.last_action_result is not None
        assert "[LIFECYCLE EVENT: Current time:" in orch.last_action_result
        assert "Open Amity initialized and ready" in orch.last_action_result
        now = datetime.now()
        assert str(now.year) in orch.last_action_result


def test_orchestrator_unpause_sets_lifecycle_datetime(temp_wake_agent_env):
    """Verify that resuming/unpausing an agent sets last_action_result with current time."""
    with patch("core.orchestrator.AudioService"), \
         patch("core.orchestrator.PulseEngine"):
        orch = AmityOrchestrator(agent_id="test-orch-unpause")
        orch.is_paused = True
        orch.last_action_result = None

        orch._resume_agent()

        assert orch.is_paused is False
        assert orch.last_action_result is not None
        assert "[LIFECYCLE EVENT: Current time:" in orch.last_action_result
        assert "You have been unpaused and resumed operations" in orch.last_action_result
        now = datetime.now()
        assert str(now.year) in orch.last_action_result


def test_orchestrator_post_sleep_cycle_has_datetime(temp_wake_agent_env):
    """Verify that completing a sleep cycle adds current time to the waking lifecycle event."""
    with patch("core.orchestrator.AudioService"), \
         patch("core.orchestrator.PulseEngine"):
        orch = AmityOrchestrator(agent_id="test-orch-sleep")
        orch._is_sleep_cycle = True
        orch.is_thinking = False
        orch.tts_worker = None
        orch.speech_queue = []

        orch.check_cycle_completion()

        assert orch._is_sleep_cycle is False
        assert orch.last_action_result is not None
        assert "[LIFECYCLE EVENT: Current time:" in orch.last_action_result
        assert "awoken to a new waking cycle" in orch.last_action_result
        now = datetime.now()
        assert str(now.year) in orch.last_action_result


def test_process_pulse_forwards_last_action_result(temp_wake_agent_env):
    """Verify that process_pulse forwards last_action_result when present into worker send_prompt."""
    with patch("core.orchestrator.AudioService"), \
         patch("core.orchestrator.PulseEngine"):
        orch = AmityOrchestrator(agent_id="test-orch-pulse-fwd")
        orch.gemini_worker = MagicMock()
        orch.gemini_worker.available = True
        orch.gemini_worker.running = True

        orch.last_action_result = "[LIFECYCLE EVENT: Current time: 2026-10-02 10:44:34]"

        orch.process_pulse(text="Scheduled routine", purpose="Scheduled routine")

        assert orch.gemini_worker.send_prompt.called
        sent_prompt = orch.gemini_worker.send_prompt.call_args[0][0]
        assert "[System Feedback from previous turn]: [LIFECYCLE EVENT: Current time: 2026-10-02 10:44:34]" in sent_prompt
        assert "Scheduled routine" in sent_prompt
        # Ensure last_action_result was cleared
        assert orch.last_action_result is None
