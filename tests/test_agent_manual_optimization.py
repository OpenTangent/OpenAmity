import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")


from core.cerebrum import Cerebrum, MANUAL_TOPICS
from core.prompt_context import (
    MEMORY_BEGIN,
    MEMORY_END,
    WORKER_AUTONOMOUS_SPEECH_INSTRUCTION,
    WORKER_CRITICAL_INSTRUCTION,
    inject_static_worker_instructions,
    split_system_prompt_for_caching,
)
from tools.system_tool import SystemTool


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANUAL_INDEX_PATH = os.path.join(REPO_ROOT, "src", "memory", "agent_manual.md")
MANUAL_DIR = os.path.join(REPO_ROOT, "src", "memory", "manual")
SOUL_JAR_PATH = os.path.join(REPO_ROOT, "src", "memory", "soul_jar.json")


class _DictSettings:
    def __init__(self, initial=None):
        self.data = dict(initial or {})

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value

    def save(self):
        return None


def test_agent_manual_index_compact_and_topics_complete():
    with open(MANUAL_INDEX_PATH, "r", encoding="utf-8") as f:
        index_text = f.read()

    assert len(index_text) < 4800, f"Core index grew too large: {len(index_text)} chars"
    assert "## 1. Core Invariants" in index_text
    assert "## 2. Execution, Fatigue & `LOCAL_GUI` Replies" in index_text
    assert "## 3. Detailed Manual Topics" in index_text
    assert "native structured tool calls" in index_text
    assert "exact same turn" in index_text
    assert "System_contemplate" in index_text
    assert "independent, idempotent" in index_text
    assert "quote string arguments" in index_text
    assert "Speaker_speak_aloud" in index_text
    assert "Speaker_output_text" in index_text
    assert "already automatically captioned" in index_text
    assert "MemPalace_apply_identity_delta" in index_text
    assert "never fabricate user consent" in index_text
    assert "Contacts_lookup_contact" in index_text
    assert "Contacts_add_contact" in index_text
    assert ".sh" in index_text
    assert "WhatsApp_start_chat" not in index_text
    assert "provider-side model thinking/reasoning is disabled" not in index_text
    assert "skip fetching when a tool's schema suffices" not in index_text
    assert "batch it in parallel" in index_text.lower()

    for topic, meta in MANUAL_TOPICS.items():
        assert f"`{topic}`" in index_text
        topic_file = os.path.join(MANUAL_DIR, meta["file"])
        assert os.path.isfile(topic_file)
        with open(topic_file, "r", encoding="utf-8") as tf:
            content = tf.read().strip()
        assert len(content) > 200
        assert "WhatsApp_start_chat" not in content
        assert "Provider-side native thinking is disabled" not in content

    with open(os.path.join(MANUAL_DIR, "memory.md"), "r", encoding="utf-8") as f:
        assert "MemPalace_update_mirror" in f.read()
    with open(os.path.join(MANUAL_DIR, "browser.md"), "r", encoding="utf-8") as f:
        assert "screenshot=False" in f.read()
    with open(os.path.join(MANUAL_DIR, "terminal_files.md"), "r", encoding="utf-8") as f:
        assert "Terminal_read_file" in f.read()
    with open(os.path.join(MANUAL_DIR, "channels.md"), "r", encoding="utf-8") as f:
        assert "Speaker_output_text" in f.read()
    with open(os.path.join(MANUAL_DIR, "agency_pulses.md"), "r", encoding="utf-8") as f:
        assert "[AGENT_PULSE]" in f.read()
    with open(os.path.join(MANUAL_DIR, "backups_api.md"), "r", encoding="utf-8") as f:
        assert "System_api_docs" in f.read()


def test_soul_jar_operational_protocols_valid_and_complete():
    with open(SOUL_JAR_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    protocols = data["operational_protocols"]
    expected_keys = {
        "short_term_memory",
        "character_defining_memories",
        "social_records",
        "theory_of_mind",
        "trajectory",
        "momentum",
    }
    assert set(protocols.keys()) == expected_keys
    rendered = json.dumps(protocols)
    for token in (
        "MemPalace_add_short_term",
        "MemPalace_update_mirror",
        "S1..S10",
        "Trajectory_get_bearings",
        "Trajectory_manage_goals",
        "Sphere 1 Horizon Guard",
    ):
        assert token in rendered


def test_system_read_manual_declaration_and_execution_no_alias():
    tool = SystemTool(orchestrator=None)
    decls = {d["name"]: d for d in tool.get_tool_declarations()}
    assert "System_read_manual" in decls
    assert "System_ReadManual" not in decls

    topic_schema = decls["System_read_manual"]["parameters"]["properties"]["topic"]
    assert topic_schema["enum"] == [
        "index",
        "memory",
        "browser",
        "desktop",
        "terminal_files",
        "channels",
        "agency_pulses",
        "backups_api",
    ]
    assert "all" not in topic_schema["enum"]

    # Explicit decision: no ReadManual alias
    assert tool.execute("ReadManual", topic="browser") == "Unknown command: ReadManual"

    # Index lookup & empty topic fallback
    idx_out = tool.execute("read_manual", topic="index")
    assert "Available Agent Manual Topics" in idx_out
    assert "`browser`" in idx_out
    assert tool.execute("read_manual") == idx_out

    # Direct & alias topic lookup in standalone mode (orchestrator=None)
    assert "Three-Step Web Workflow" in tool.execute("read_manual", topic="browser")
    assert "Three-Step Web Workflow" in tool.execute("read_manual", topic="web")
    assert "Bidirectional Empathy Cone" in tool.execute("read_manual", topic="mempalace")
    assert "Bidirectional Empathy Cone" in tool.execute("read_manual", topic="morphological")
    assert "Bidirectional Empathy Cone" in tool.execute("read_manual", topic="setpoints")
    assert "Host Command Delegation" in tool.execute("read_manual", topic="terminal")
    assert "Gemini 3.8 Flash TTS" in tool.execute("read_manual", topic="speaker")
    assert "Gemini 3.8 Flash TTS" in tool.execute("read_manual", topic="email")
    assert "Gemini 3.8 Flash TTS" in tool.execute("read_manual", topic="mastodon")
    assert "Gemini 3.8 Flash TTS" in tool.execute("read_manual", topic="moltbook")
    assert "Sphere 1 Horizon Guard" in tool.execute("read_manual", topic="pulses")
    assert "System_api_docs" in tool.execute("read_manual", topic="backup")

    # Unknown topic reports cleanly
    err = tool.execute("read_manual", topic="nonexistent_topic")
    assert err.startswith("Error: Unknown manual topic")
    assert "index" in err


def test_cerebrum_cwd_independent_resolution_and_tool_filtering(monkeypatch, tmp_path):
    empty_tools = tmp_path / "empty_tools"
    empty_tools.mkdir()
    monkeypatch.chdir(tmp_path)
    cerebrum = Cerebrum(
        orchestrator=None,
        settings_manager=_DictSettings(),
        skills_dir=str(empty_tools),
    )
    # Register loaded tools without Browser/WebSearch
    cerebrum.register_skill(SimpleNamespace(name="System"))
    cerebrum.register_skill(SimpleNamespace(name="MemPalace"))

    assert os.path.isfile(cerebrum.manual_path)
    assert os.path.isdir(cerebrum.manual_dir)
    assert "browser" not in cerebrum.list_manual_topics(enabled_only=True)
    assert "memory" in cerebrum.list_manual_topics(enabled_only=True)

    filtered_manual = cerebrum.get_agent_manual()
    assert "# Agent Manual (Core Index)" in filtered_manual
    assert "| `browser` |" not in filtered_manual
    assert "| `memory` |" in filtered_manual

    # Explicit topic reads still work via Cerebrum and SystemTool delegation
    orch = SimpleNamespace(cerebrum=cerebrum)
    sys_tool = SystemTool(orchestrator=orch)
    assert "Browse -> Observe -> Act" in sys_tool.execute("read_manual", topic="browser")


def test_sleep_cycle_allows_system_read_manual():
    from core.orchestrator import AmityOrchestrator

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = "test_sleep_agent"
    orch._is_sleep_cycle = True
    orch._is_aborted = MagicMock(return_value=False)
    orch.get_fatigue = lambda: 0.0
    orch.is_paused = False
    orch.on_tool_started = MagicMock()
    orch.on_tool_finished = MagicMock()
    orch.on_tool_execution_finished = MagicMock()

    fake_tool = SimpleNamespace(icon="⚙️", color="#78909C", is_command_async=lambda *a: False)
    cerebrum = SimpleNamespace(
        tools={"System": fake_tool, "Pulse": fake_tool},
        execute_tool_call=MagicMock(side_effect=[
            "Available Agent Manual Topics:\n- `memory`",
            "Success: Pulse 'Morning Review' scheduled with ID 1.",
        ]),
    )
    orch.cerebrum = cerebrum

    orch._async_tool_execution(
        [
            SimpleNamespace(name="System_read_manual", args={"topic": "memory"}),
            SimpleNamespace(name="PulseTool_add_pulse", args={"title": "Morning Review"}),
        ],
        0.0,
    )

    assert cerebrum.execute_tool_call.call_count == 2
    assert orch.on_tool_execution_finished.called
    args, _ = orch.on_tool_execution_finished.call_args
    responses = args[0]
    assert responses[0][0] == "System_read_manual"
    assert "Available Agent Manual Topics" in responses[0][1]["result"]
    assert responses[1][0] == "PulseTool_add_pulse"
    assert "Success: Pulse" in responses[1][1]["result"]


def test_tool_declarations_footprint_and_safety_invariants(tmp_path, monkeypatch):
    import importlib
    import inspect
    from config import paths
    from core.cerebrum import Tool

    monkeypatch.setattr(paths, "get_app_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(paths, "get_config_file", lambda: str(tmp_path / "config.json"))
    monkeypatch.setattr(
        paths,
        "get_agent_data_dir",
        lambda aid="default": str(tmp_path / "agents" / (aid or "default")),
    )
    monkeypatch.setattr(
        paths,
        "get_base_dir_for",
        lambda aid=None: str(tmp_path / "agents" / aid) if aid else str(tmp_path),
    )
    monkeypatch.setattr(
        paths,
        "get_mempalace_dir",
        lambda aid=None: str(tmp_path / "agents" / (aid or "default") / "mempalace"),
    )

    tools_dir = os.path.join(REPO_ROOT, "src", "tools")
    per_tool_bytes = {}
    all_decls = []

    for fn in sorted(os.listdir(tools_dir)):
        if fn.endswith(".py") and not fn.startswith("__"):
            mod = importlib.import_module(f"tools.{fn[:-3]}")
            for _, obj in inspect.getmembers(mod):
                if inspect.isclass(obj) and issubclass(obj, Tool) and obj is not Tool:
                    try:
                        inst = obj(orchestrator=None)
                    except (TypeError, ValueError):
                        inst = obj(orchestrator=None, agent_id="footprint_agent")
                    decls = inst.get_tool_declarations()
                    per_tool_bytes[inst.name] = len(json.dumps(decls, ensure_ascii=False).encode("utf-8"))
                    all_decls.extend(decls)

    social_tools = {"Moltbook", "Mastodon", "WhatsApp", "Email"}
    opt_in_tools = {"Forge", "CIP"}
    default_bytes = sum(
        b for name, b in per_tool_bytes.items()
        if name not in social_tools and name not in opt_in_tools
    )
    total_bytes = sum(per_tool_bytes.values())

    assert len(all_decls) == 174
    assert default_bytes < 42_000, f"Default non-social/non-opt-in tools too large: {default_bytes} B"
    assert total_bytes < 69_000, f"All 25 tools too large: {total_bytes} B"

    decl_map = {d["name"]: d for d in all_decls}
    for decl in all_decls:
        assert isinstance(decl.get("description"), str) and decl["description"].strip()
        assert isinstance(decl.get("parameters"), dict)

    for sensitive_cmd in ("System_platform_info", "System_settings", "System_get_external_ip"):
        assert "confidential" in decl_map[sensitive_cmd]["description"].lower()

    assert "browser" in decl_map["Browser_navigate"]["description"]
    assert "memory" in decl_map["MemPalace_update_mirror"]["description"]
    assert "memory" in decl_map["MemPalace_apply_identity_delta"]["description"]
    assert "Trajectory_manage_goals" in decl_map
    assert "Trajectory_manage_aspirations" not in decl_map
    assert "backups_api" in decl_map["System_set_custom_voice"]["description"]
    assert "backups_api" in decl_map["System_create_backup"]["description"]
    assert "System_api_docs" in decl_map["System_generate_api_key"]["description"]


def test_jit_manual_hints_on_tool_friction(tmp_path, monkeypatch):
    from config import paths
    from tools.browser_tool import BrowserSkill
    from tools.chatroom_tool import ChatroomSkill

    # 1. Browser stale element / timeout error appends browser manual tip without mutating caller dict
    browser_tool = BrowserSkill()
    stale_payload = {"error": "Element [99] not found on the page.", "tree": "[1] button"}
    fake_browser_mgr = MagicMock()
    fake_browser_mgr.click.return_value = stale_payload
    browser_tool.manager = fake_browser_mgr

    browser_res = browser_tool.execute("click", element_id=99)
    assert "Element [99] not found" in browser_res["error"]
    assert "System_read_manual(topic='browser')" in browser_res["error"]
    assert "System_read_manual" not in stale_payload["error"]

    # 2. System_set_custom_voice nudges backups_api only on empty or header/negative prompts
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(paths, "get_config_file", lambda: str(tmp_path / "config.json"))
    monkeypatch.setattr(
        paths,
        "get_agent_data_dir",
        lambda aid="default": str(tmp_path / "agents" / (aid or "default")),
    )
    monkeypatch.setattr(
        paths,
        "get_base_dir_for",
        lambda aid=None: str(tmp_path / "agents" / aid) if aid else str(tmp_path),
    )

    sys_tool = SystemTool(orchestrator=SimpleNamespace(agent_id="voice_hint_agent"))
    empty_res = sys_tool.execute("set_custom_voice", custom_prompt="")
    assert "System_read_manual(topic='backups_api')" in empty_res

    bad_header_res = sys_tool.execute("set_custom_voice", custom_prompt="# AUDIO PROFILE\nWarm tone")
    assert "successfully activated" in bad_header_res
    assert "System_read_manual(topic='backups_api')" in bad_header_res

    negative_res = sys_tool.execute("set_custom_voice", custom_prompt="Do NOT speak fast.")
    assert "successfully activated" in negative_res
    assert "System_read_manual(topic='backups_api')" in negative_res

    clean_res = sys_tool.execute("set_custom_voice", custom_prompt="Warm, calm Scottish accent with clear pacing.")
    assert "successfully activated" in clean_res
    assert "System_read_manual" not in clean_res

    # 3. ChatroomSkill nudges Chatroom_list_rooms and channels manual on empty rooms / non-member access
    fake_chat_mgr = MagicMock()
    fake_chat_mgr.get_agent_chatrooms.return_value = []
    fake_chat_mgr.get_unread_messages.return_value = []
    fake_chat_mgr.is_member.return_value = False
    chat_tool = ChatroomSkill(orchestrator=SimpleNamespace(agent_uid="+OA-TEST-0001"))
    chat_tool.manager = fake_chat_mgr

    list_empty = chat_tool.execute("list_rooms")
    assert "System_read_manual(topic='channels')" in list_empty

    unread_empty = chat_tool.execute("unread")
    assert "Chatroom_list_rooms" in unread_empty

    non_member_err = chat_tool.execute("recent", chatroom_id=99)
    assert "Chatroom_list_rooms" in non_member_err
    assert "System_read_manual(topic='channels')" in non_member_err


def test_static_first_prompt_order_conditional_low_token_and_refresh_stability():
    from core.orchestrator import AmityOrchestrator
    from core.openrouter_worker import OpenRouterWorker

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = "test_agent"
    orch.cerebrum = SimpleNamespace(
        get_agent_manual=lambda: "# The Agent Manual (Core Index)\nAlways check memory.\n",
        get_all_tool_declarations=lambda: [],
    )
    orch.mempalace_manager = SimpleNamespace(
        get_l0_identity=lambda: "# Layer 0 Identity\nName: Test",
        wake_up_dynamic=lambda: (
            f"{MEMORY_BEGIN}\n\n[Wake Context: Current Date & Time is 2026-11-13 10:00:00]\n\n"
            f"--- Morphological Memory (Prospective Attractors [Rev: 1]) ---\nold attractor\n{MEMORY_END}"
        ),
        refresh_prospective_anchors=lambda: "[Rev: 2] fresh attractor",
    )

    # Normal mode omits low-token block
    orch.settings_manager = _DictSettings({"core.agent.uid": "+OA-2345-6789", "core.low-token-mode": False})
    orch.build_system_prompt()
    assert "[SYSTEM STATE: LOW TOKEN MODE IS ACTIVE]" not in orch.system_prompt

    # Static sections must precede MEMORY_BEGIN
    idx_l0 = orch.system_prompt.find("# Layer 0 Identity")
    idx_uid = idx_l0 + 1  # agent id moved to CHATROOM context (not in static prefix)
    assert "[AGENT IDENTIFIER" not in orch.system_prompt
    idx_manual = orch.system_prompt.find("# The Agent Manual (Core Index)")
    idx_mem_begin = orch.system_prompt.find(MEMORY_BEGIN)
    idx_mem_end = orch.system_prompt.find(MEMORY_END)
    assert 0 <= idx_l0 < idx_uid < idx_manual < idx_mem_begin < idx_mem_end

    # Worker start_session injects static worker rules BEFORE MEMORY_BEGIN
    worker = OpenRouterWorker.__new__(OpenRouterWorker)
    worker.available = True
    worker.settings = orch.settings_manager
    worker.history = []
    worker.consumed_tool_call_ids = set()
    worker.multimodal_failed = False
    worker.start_session(orch.system_prompt, tools=[], clear_history=True)
    orch.gemini_worker = worker

    static_before, dynamic_before = split_system_prompt_for_caching(worker.sys_instruct)
    assert WORKER_CRITICAL_INSTRUCTION in static_before
    assert WORKER_AUTONOMOUS_SPEECH_INSTRUCTION in static_before
    assert MEMORY_BEGIN not in static_before
    assert dynamic_before.startswith(MEMORY_BEGIN)

    # deliver_memory_refresh keeps system_instruction 100% immutable (zero cache bust)
    # and queues the refreshed delta for turn-level dynamic injection
    orch.deliver_memory_refresh("[Rev: 2] fresh attractor")
    static_after, dynamic_after = split_system_prompt_for_caching(worker.sys_instruct)
    assert static_after == static_before
    assert dynamic_after == dynamic_before
    queued_delta = orch.consume_pending_prospective_refresh()
    assert "fresh attractor" in queued_delta

    # Low token mode injects compact directive before MEMORY_BEGIN
    orch.settings_manager = _DictSettings({"core.agent.uid": "+OA-2345-6789", "core.low-token-mode": True})
    orch.build_system_prompt()
    idx_ltm = orch.system_prompt.find("[SYSTEM STATE: LOW TOKEN MODE IS ACTIVE]")
    idx_mb = orch.system_prompt.find(MEMORY_BEGIN)
    assert 0 < idx_ltm < idx_mb

    # Idempotent worker instruction helper
    once = inject_static_worker_instructions(orch.system_prompt)
    twice = inject_static_worker_instructions(once)
    assert once == twice


def test_claude_worker_splits_static_cached_and_dynamic_uncached_system_blocks():
    from core.claude_worker import ClaudeWorker

    worker = ClaudeWorker.__new__(ClaudeWorker)
    worker.available = True
    worker.settings = _DictSettings({"core.claude.thinking-effort": "low"})
    worker._history_lock = MagicMock()
    worker._history_lock.__enter__ = MagicMock(return_value=None)
    worker._history_lock.__exit__ = MagicMock(return_value=None)
    worker.history = []
    worker.consumed_tool_use_ids = set()
    worker._abort_flag = False
    worker.is_processing = False
    worker.thought_received = MagicMock()
    worker.error_occurred = MagicMock()
    worker.tokens_consumed = MagicMock()

    stream_ctx = MagicMock()
    stream_ctx.text_stream = []
    stream_ctx.get_final_message.return_value = SimpleNamespace(content=[], stop_reason="end_turn")
    stream_enter = MagicMock()
    stream_enter.__enter__ = MagicMock(return_value=stream_ctx)
    stream_enter.__exit__ = MagicMock(return_value=False)

    worker.client = SimpleNamespace(messages=SimpleNamespace(stream=MagicMock(return_value=stream_enter)))

    prompt_with_memory = (
        f"# Layer 0 Identity\nName: Amity\n\n# The Agent Manual (Core Index)\nCore rules.\n\n"
        f"{MEMORY_BEGIN}\n\n[Wake Context: Current Date & Time is 2026-11-13 10:00:00]\n{MEMORY_END}"
    )
    worker.start_session(prompt_with_memory, tools=[], clear_history=True)
    worker._process_thought_inner("hello", None, False)

    system_arg = worker.client.messages.stream.call_args.kwargs["system"]
    assert isinstance(system_arg, list)
    assert len(system_arg) == 2
    assert system_arg[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "# The Agent Manual (Core Index)" in system_arg[0]["text"]
    assert WORKER_CRITICAL_INSTRUCTION in system_arg[0]["text"]
    assert MEMORY_BEGIN not in system_arg[0]["text"]
    assert system_arg[1]["text"].startswith(MEMORY_BEGIN)
    assert "cache_control" not in system_arg[1]


def test_v041_tool_schema_compactness_and_low_token_mode_pruning():
    """Pass 1: v0.4.1 tool descriptions stay compact with 100% schema parity, and LTM prunes dead/blocked schemas."""
    from tools.inquiry_tool import InquiryTool
    from tools.commons_tool import CulturalCommonsTool
    from tools.active_inference_tool import ActiveInferenceTool
    from tools.playbook_tool import PlaybookTool
    from tools.self_experiment_tool import SelfExperimentTool
    from tools.council_tool import CouncilTool
    from tools.shadow_audit_tool import ShadowAuditTool
    from tools.media_tool import MediaSkill
    from tools.system_tool import SystemTool
    from tools.subagent_tool import SubagentSkill

    expected_v041 = [
        (InquiryTool, "Inquiry_manage", 28, ["action"]),
        (CulturalCommonsTool, "Commons_manage", 16, ["action"]),
        (ActiveInferenceTool, "ActiveInference_manage", 15, ["action"]),
        (PlaybookTool, "Playbook_manage", 14, ["action"]),
        (SelfExperimentTool, "SelfExperiment_manage", 8, ["action"]),
        (CouncilTool, "Council_convene", 5, ["topic"]),
        (ShadowAuditTool, "ShadowAudit_run", 6, []),
    ]
    combined_bytes = 0
    for cls, expected_name, expected_props, expected_req in expected_v041:
        inst = cls()
        decls = inst.get_tool_declarations()
        assert len(decls) == 1
        decl = decls[0]
        assert decl["name"] == expected_name
        assert isinstance(decl.get("description"), str) and decl["description"].strip()
        params = decl["parameters"]
        assert len(params["properties"]) == expected_props
        assert params.get("required", []) == expected_req
        combined_bytes += len(json.dumps(decls, ensure_ascii=False).encode("utf-8"))

    # Down from 13,650 B pre-Pass-1 baseline to < 9,500 B
    assert combined_bytes < 9_500, f"Trimmed 7 v0.4.1 tools too large: {combined_bytes} B"

    # Under core.low-token-mode = True, dead/blocked declarations must be omitted
    ltm_facade = SimpleNamespace(
        get_setting=lambda k, d=None: True if k == "core.low-token-mode" else d
    )
    ltm_orch = SimpleNamespace(
        settings_manager=SimpleNamespace(
            get=lambda k, d=None: True if k == "core.low-token-mode" else d
        ),
        cerebrum=None,
    )

    for cls in (CouncilTool, SelfExperimentTool, ShadowAuditTool):
        inst = cls()
        inst.on_load(ltm_facade)
        assert inst.get_tool_declarations() == [], f"{cls.__name__} must omit declarations in LTM"

    sub = SubagentSkill(orchestrator=ltm_orch)
    assert sub.get_tool_declarations() == []

    media = MediaSkill(orchestrator=ltm_orch)
    media_names = [d["name"] for d in media.get_tool_declarations()]
    assert "Media_generate" not in media_names
    assert "Media_read" in media_names
    assert "Media_transcribe_audio" in media_names

    sys_tool = SystemTool(orchestrator=ltm_orch)
    sys_names = [d["name"] for d in sys_tool.get_tool_declarations()]
    assert "System_contemplate" not in sys_names
    assert "System_read_manual" in sys_names
    assert "System_sleep" in sys_names

    # Unconfigured MagicMock orchestrator must NOT falsely trigger LTM pruning
    mock_orch = MagicMock()
    assert "Media_generate" in [d["name"] for d in MediaSkill(orchestrator=mock_orch).get_tool_declarations()]
    assert "System_contemplate" in [d["name"] for d in SystemTool(orchestrator=mock_orch).get_tool_declarations()]

