"""Unit & contract tests for Open Amity v0.4.0 Step 02:
Pillar 1 Cognitive Workers, Real System_contemplate, Upgraded Tool/Cerebrum,
Capability-Scoped EngramFacade, Declarative Sleep Gating, and Zero Hardcoded Branching.

Runs strictly under tests/conftest.py loopback socket guard and isolated temp XDG_DATA_HOME.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from config import paths
from core.base_cognitive_worker import (
    BaseCognitiveWorker,
    CognitiveWorkerRegistry,
    SubstrateSnapshot,
)
from core.cerebrum import Cerebrum, EngramFacade, Tool
from core.engram_manager import EngramManager
from core.oap_archive import build_default_manifest, pack_oap_archive
from core.orchestrator import AmityOrchestrator
from core.runtime_governance import EngramTier
from core.settings_manager import SettingsManager

pytestmark = [pytest.mark.core, pytest.mark.usefixtures("fast_mempalace_embedder")]

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------

def _make_tier2_tool_oap(
    tmp_path: Path,
    engram_id: str,
    *,
    version: str = "1.0.0",
    required_capabilities: list[str] | None = None,
    module_code: str,
    symbol_name: str = "CustomTool",
    extra_files: dict[str, str] | None = None,
) -> Path:
    src = tmp_path / f"src_{engram_id}_{version.replace('.', '_')}"
    pkg = src / "engram"
    pkg.mkdir(parents=True, exist_ok=True)
    manifest = build_default_manifest(
        engram_id=engram_id,
        version=version,
        min_core_version="0.4.0",
        trust_tier="agent_private",
        system_protected=False,
        required_capabilities=required_capabilities if required_capabilities is not None else ["memory_read"],
        pillars={"tools": [f"engram.tool:{symbol_name}"]},
    )
    (src / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "tool.py").write_text(module_code, encoding="utf-8")
    for rel, content in (extra_files or {}).items():
        fpath = src / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")
    oap = tmp_path / f"{engram_id}_{version}.oap"
    pack_oap_archive(str(src), str(oap))
    return oap


@pytest.fixture
def isolated_xdg(tmp_path, monkeypatch):
    xdg_data = tmp_path / "xdg_data"
    xdg_data.mkdir()
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_data))
    monkeypatch.delenv("FLATPAK_ID", raising=False)
    SettingsManager.clear_instances()
    yield tmp_path, xdg_data
    for key in [k for k in list(sys.modules.keys()) if k == "_oa_engram" or k.startswith("_oa_engram.")]:
        sys.modules.pop(key, None)
    Tool.clear_scoped_tools("agent_a")
    Tool.clear_scoped_tools("agent_b")
    Tool.clear_scoped_tools("agent_sleep")
    SettingsManager.clear_instances()


def _make_agent_settings(agent_id: str, extra: dict | None = None) -> SettingsManager:
    sm = SettingsManager(agent_id=agent_id)
    # Disable heavy daemon/browser tools in unit tests unless explicitly tested
    for k in ("whatsapp", "email", "browser", "mastodon", "moltbook"):
        sm.set(f"core.tools.{k}", False)
    for k, v in (extra or {}).items():
        sm.set(k, v)
    sm.save()
    return sm


# ---------------------------------------------------------------------------
# 1. Tier 0 Engram Discovery, Registry Resolution & Shim Identity Parity
# ---------------------------------------------------------------------------

def test_tier0_workers_and_tools_engram_discovery_and_shim_parity(isolated_xdg):
    em = EngramManager(auto_reap=False)
    t0 = em.discover_tier(EngramTier.SYSTEM)

    expected_workers = {
        "openrouter_worker",
        "gemini_worker",
        "claude_worker",
        "chatgpt_worker",
        "deepseek_worker",
    }
    assert expected_workers.issubset(t0.keys())
    for wid in expected_workers:
        assert t0[wid][1]["system_protected"] is False
        assert t0[wid][1]["trust_tier"] == "official"

    protected_tools = {"system", "mempalace", "trajectory", "pulse", "speaker", "terminal", "subagent"}
    unprotected_tools = {
        "chatroom",
        "whatsapp",
        "email",
        "media",
        "browser",
        "mastodon",
        "moltbook",
        "contacts",
    }
    for tid in protected_tools:
        assert tid in t0, f"Missing Tier 0 protected tool Engram: {tid}"
        assert t0[tid][1]["system_protected"] is True
    for tid in unprotected_tools:
        assert tid in t0, f"Missing Tier 0 tool Engram: {tid}"
        assert t0[tid][1]["system_protected"] is False

    # Registry resolves all 5 providers + 'openai' alias and matches backward-compatible shims
    registry = CognitiveWorkerRegistry(engram_manager=em)
    from core.openrouter_worker import OpenRouterWorker
    from core.gemini_worker import GeminiWorker
    from core.claude_worker import ClaudeWorker
    from core.chatgpt_worker import ChatGptWorker
    from core.deepseek_worker import DeepSeekWorker

    assert registry.resolve_worker_class("openrouter", "agent_a") is OpenRouterWorker
    assert registry.resolve_worker_class("gemini", "agent_a") is GeminiWorker
    assert registry.resolve_worker_class("claude", "agent_a") is ClaudeWorker
    assert registry.resolve_worker_class("chatgpt", "agent_a") is ChatGptWorker
    assert registry.resolve_worker_class("openai", "agent_a") is ChatGptWorker
    assert registry.resolve_worker_class("deepseek", "agent_a") is DeepSeekWorker

    for cls in (OpenRouterWorker, GeminiWorker, ClaudeWorker, ChatGptWorker, DeepSeekWorker):
        assert issubclass(cls, BaseCognitiveWorker)

    # Tool shims resolve to the exact same class as EngramManager
    from tools.system_tool import SystemTool
    from tools.mempalace_tool import MemPalaceTool
    from tools.web_search_tool import WebSearchSkill
    assert em.load_entrypoint("agent_a", "system", "engram.tool:SystemTool") is SystemTool
    assert em.load_entrypoint("agent_a", "mempalace", "engram.tool:MemPalaceTool") is MemPalaceTool
    assert em.load_entrypoint("agent_a", "browser", "engram.tool:BrowserSkill") is WebSearchSkill


# ---------------------------------------------------------------------------
# 2. All 5 Workers: SubstrateSnapshot, Effort Escalation & Unconditional Auto-Revert
# ---------------------------------------------------------------------------

def test_all_five_workers_substrate_snapshot_and_effort_override_lifecycle(isolated_xdg, monkeypatch):
    from core.openrouter_worker import OpenRouterWorker
    from core.gemini_worker import GeminiWorker
    from core.claude_worker import ClaudeWorker
    from core.chatgpt_worker import ChatGptWorker
    from core.deepseek_worker import DeepSeekWorker

    # Ensure SDK availability without making network calls
    import core.claude_worker as cw_mod
    import core.chatgpt_worker as gw_mod
    import core.deepseek_worker as dw_mod
    import core.openrouter_worker as ow_mod
    import core.gemini_worker as gem_mod

    sm = _make_agent_settings("agent_a", {"core.first-run": True})
    sm.set_env("OPENROUTER_API_KEY", "sk-or-test")
    sm.set_env("CLAUDE_API_KEY", "sk-ant-test")
    sm.set_env("OPENAI_API_KEY", "sk-openai-test")
    sm.set_env("DEEPSEEK_API_KEY", "sk-ds-test")
    sm.set_env("GEMINI_API_KEY", "sk-gem-test")

    # --- 1. OpenRouterWorker ---
    captured_or_efforts = []
    fake_or_client = MagicMock()

    def _fake_or_create(**kwargs):
        captured_or_efforts.append(kwargs["extra_body"]["reasoning"]["effort"])
        chunk = MagicMock()
        chunk.usage = MagicMock(completion_tokens=42, total_tokens=100)
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta = MagicMock(content="ok", reasoning_content=None, reasoning=None, tool_calls=None)
        return [chunk]

    fake_or_client.chat.completions.create.side_effect = _fake_or_create
    monkeypatch.setattr(ow_mod, "openai", SimpleNamespace(OpenAI=lambda **kw: fake_or_client))
    or_worker = OpenRouterWorker(agent_id="agent_a")
    or_worker.start_session("sys", tools=[])
    snap = or_worker.get_substrate_info()
    assert isinstance(snap, SubstrateSnapshot)
    assert snap.provider_id == "openrouter"
    assert snap.thinking_level == "low"
    assert "text" in snap.modalities_supported
    assert snap.context_limit_tokens > 0

    or_worker.set_turn_effort_override("high")
    assert or_worker.get_substrate_info().thinking_level == "high"
    or_worker._process_thought(prompt="Turn 1")
    assert or_worker.get_turn_effort_override() is None  # Auto-reverted!
    assert or_worker.get_substrate_info().thinking_level == "low"
    or_worker._process_thought(prompt="Turn 2")
    assert captured_or_efforts == ["high", "low"]

    # Error-revert test on OpenRouter
    fake_or_client.chat.completions.create.side_effect = RuntimeError("500 internal error")
    or_worker.set_turn_effort_override("max")
    or_worker._process_thought(prompt="Turn error")
    assert or_worker.get_turn_effort_override() is None

    # Abort & invalid depth check
    or_worker.set_turn_effort_override("medium")
    or_worker.abort()
    assert or_worker.get_turn_effort_override() is None
    with pytest.raises(ValueError):
        or_worker.set_turn_effort_override("ultra_bogus")

    # --- 2. ClaudeWorker ---
    captured_claude_efforts = []
    fake_claude_client = MagicMock()

    class _FakeStreamCtx:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        @property
        def text_stream(self):
            return iter(["hello"])
        def get_final_message(self):
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="hello")],
                usage=SimpleNamespace(output_tokens=20, input_tokens=50),
            )

    def _fake_claude_stream(**kwargs):
        captured_claude_efforts.append(kwargs.get("output_config", {}).get("effort"))
        return _FakeStreamCtx()

    fake_claude_client.messages.stream.side_effect = _fake_claude_stream
    monkeypatch.setattr(cw_mod, "anthropic", SimpleNamespace(Anthropic=lambda **kw: fake_claude_client))
    monkeypatch.setenv("CLAUDE_API_KEY", "sk-ant-test")
    cl_worker = ClaudeWorker(agent_id="agent_a")
    cl_worker.start_session("sys", tools=[])
    assert cl_worker.get_substrate_info().provider_id == "claude"
    cl_worker.set_turn_effort_override("max")
    cl_worker._process_thought(prompt="Turn 1", image_path=None, yolo=False)
    assert cl_worker.get_turn_effort_override() is None
    cl_worker._process_thought(prompt="Turn 2", image_path=None, yolo=False)
    assert captured_claude_efforts == ["max", "low"]

    # --- 3. ChatGptWorker ---
    captured_gpt_efforts = []
    fake_gpt_client = MagicMock()

    def _fake_gpt_create(**kwargs):
        captured_gpt_efforts.append(kwargs.get("reasoning_effort"))
        chunk = MagicMock()
        chunk.usage = MagicMock(completion_tokens=15, total_tokens=40)
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta = MagicMock(content="ok", tool_calls=None)
        return [chunk]

    fake_gpt_client.chat.completions.create.side_effect = _fake_gpt_create
    monkeypatch.setattr(gw_mod, "openai", SimpleNamespace(OpenAI=lambda **kw: fake_gpt_client))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    gpt_worker = ChatGptWorker(agent_id="agent_a")
    gpt_worker.start_session("sys", tools=[])
    assert gpt_worker.get_substrate_info().provider_id == "chatgpt"
    gpt_worker.set_turn_effort_override("max")  # Maps to OpenAI 'xhigh' on GPT-5.6+/6.x
    gpt_worker._process_thought(prompt="Turn 1")
    assert gpt_worker.get_turn_effort_override() is None
    gpt_worker._process_thought(prompt="Turn 2")
    assert captured_gpt_efforts == ["xhigh", "low"]

    # --- 4. DeepSeekWorker ---
    captured_ds_thinking = []
    fake_ds_client = MagicMock()

    def _fake_ds_create(**kwargs):
        captured_ds_thinking.append(kwargs["extra_body"]["thinking"]["type"])
        chunk = MagicMock()
        chunk.usage = MagicMock(completion_tokens=15, total_tokens=40)
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta = MagicMock(content="ok", reasoning_content="", tool_calls=None)
        return [chunk]

    fake_ds_client.chat.completions.create.side_effect = _fake_ds_create
    monkeypatch.setattr(dw_mod, "openai", SimpleNamespace(OpenAI=lambda **kw: fake_ds_client))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-test")
    sm.set("core.deepseek.thinking-level", "off")
    sm.set("core.deepseek.thinking", False)
    ds_worker = DeepSeekWorker(agent_id="agent_a")
    ds_worker.start_session("sys", tools=[])
    assert ds_worker.get_substrate_info().provider_id == "deepseek"
    ds_worker.set_turn_effort_override("high")
    ds_worker._process_thought(prompt="Turn 1")
    assert ds_worker.get_turn_effort_override() is None
    ds_worker._process_thought(prompt="Turn 2")
    assert captured_ds_thinking == ["enabled", "disabled"]

    # --- 5. GeminiWorker ---
    captured_gem_budgets = []
    fake_gem_chat = MagicMock()
    fake_gem_chat._curated_history = []

    def _fake_gem_stream(**kwargs):
        cfg = kwargs.get("config")
        if cfg is not None and getattr(cfg, "thinking_config", None) is not None:
            tc = cfg.thinking_config
            captured_gem_budgets.append(
                tc.thinking_level.name if getattr(tc, "thinking_level", None) is not None else tc.thinking_budget
            )
        else:
            captured_gem_budgets.append("default")
        chunk = MagicMock()
        chunk.parts = [SimpleNamespace(text="ok")]
        chunk.function_calls = None
        chunk.usage_metadata = SimpleNamespace(candidates_token_count=30)
        return [chunk]

    fake_gem_chat.send_message_stream.side_effect = _fake_gem_stream
    fake_gem_client = MagicMock()
    fake_gem_client.chats.create.return_value = fake_gem_chat
    monkeypatch.setattr(gem_mod.genai, "Client", lambda api_key=None, **kw: fake_gem_client)
    monkeypatch.setenv("GEMINI_API_KEY", "sk-gem-test")
    gem_worker = GeminiWorker(agent_id="agent_a")
    gem_worker.start_session("sys", tools=[])
    gem_snap = gem_worker.get_substrate_info()
    assert gem_snap.provider_id == "gemini"
    assert "audio" in gem_snap.modalities_supported
    gem_worker.set_turn_effort_override("high")
    gem_worker._process_thought("Turn 1", None, False)
    assert gem_worker.get_turn_effort_override() is None
    gem_worker._process_thought("Turn 2", None, False)
    assert captured_gem_budgets == ["HIGH", "default"]


# ---------------------------------------------------------------------------
# 3. Real System_contemplate Escalation, Clamping & Honest Fatigue Billing
# ---------------------------------------------------------------------------

def test_system_contemplate_escalation_clamping_and_fatigue_billing(isolated_xdg, monkeypatch):
    from tools.system_tool import SystemTool
    from core.openrouter_worker import OpenRouterWorker
    import core.openrouter_worker as ow_mod

    sm = _make_agent_settings("agent_a", {"core.first-run": True, "core.low-token-mode": False})
    sm.set_env("OPENROUTER_API_KEY", "sk-or-test")
    fake_client = MagicMock()

    def _fake_create(**kwargs):
        chunk = MagicMock()
        chunk.usage = MagicMock(completion_tokens=250, total_tokens=500)
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta = MagicMock(content="deep thought", reasoning_content="reasoning...", tool_calls=None)
        return [chunk]

    fake_client.chat.completions.create.side_effect = _fake_create
    monkeypatch.setattr(ow_mod, "openai", SimpleNamespace(OpenAI=lambda **kw: fake_client))

    worker = OpenRouterWorker(agent_id="agent_a")
    worker.start_session("sys", tools=[])

    fatigue_state = {"val": 0.20, "billed": 0}
    worker.tokens_consumed.connect(lambda t: fatigue_state.__setitem__("billed", fatigue_state["billed"] + t))

    orch = SimpleNamespace(
        agent_id="agent_a",
        settings_manager=sm,
        cognitive_worker=worker,
        gemini_worker=worker,
        get_fatigue=lambda: fatigue_state["val"],
    )
    sys_tool = SystemTool(orchestrator=orch)

    # Zero-arg backward compatibility -> defaults to 'medium'
    res_default = sys_tool.execute("contemplate")
    assert "medium" in res_default.lower()
    assert worker.get_turn_effort_override() == "medium"

    # Explicit high + focus -> escalates and bills tokens honestly on execution, then auto-reverts
    res_high = sys_tool.execute("contemplate", depth="high", focus="ethical tension")
    assert "high" in res_high.lower()
    assert "ethical tension" in res_high
    assert worker.get_turn_effort_override() == "high"

    worker._process_thought(prompt="Contemplate now")
    assert worker.get_turn_effort_override() is None
    assert fatigue_state["billed"] >= 250

    # Fatigue >= 0.70 clamps to 'low'
    fatigue_state["val"] = 0.72
    res_fatigued = sys_tool.execute("contemplate", depth="max", focus="hard problem")
    assert "clamped" in res_fatigued.lower()
    assert worker.get_turn_effort_override() == "low"

    # Low-token-mode clamps to 'low' even at low fatigue
    fatigue_state["val"] = 0.10
    sm.set("core.low-token-mode", True)
    res_ltm = sys_tool.execute("contemplate", depth="high")
    assert "low-token-mode" in res_ltm.lower()
    assert worker.get_turn_effort_override() == "low"


# ---------------------------------------------------------------------------
# 4. Zero Hardcoded Branching in Orchestrator & Clean Trigger/Pause Dispatch
# ---------------------------------------------------------------------------

def test_zero_hardcoded_branching_in_orchestrator_and_no_class_mutation_in_cerebrum():
    orch_src = (REPO_ROOT / "src" / "core" / "orchestrator.py").read_text(encoding="utf-8")
    for forbidden in (
        "ClaudeWorker",
        "ChatGptWorker",
        "DeepSeekWorker",
        "OpenRouterWorker",
        "GeminiWorker",
        "allowed_sleep_prefixes",
        "_wire_whatsapp_pulse_callbacks",
        "_wire_email_pulse_callbacks",
    ):
        assert forbidden not in orch_src, f"Hardcoded symbol '{forbidden}' still present in orchestrator.py"

    cer_src = (REPO_ROOT / "src" / "core" / "cerebrum.py").read_text(encoding="utf-8")
    assert ".__class__ =" not in cer_src, "In-place __class__ mutation must be eliminated from cerebrum.py"


def test_whatsapp_and_email_register_pulse_trigger_and_pause_resume_dispatch(isolated_xdg, monkeypatch):
    from tools.whatsapp_tool import WhatsAppSkill
    from tools.email_tool import EmailTool
    import core.whatsapp_daemon as wd_mod

    monkeypatch.setattr(wd_mod.WhatsAppDaemon, "start", lambda self: None)
    monkeypatch.setattr(wd_mod.WhatsAppDaemon, "stop", lambda self: None)

    fake_pe = SimpleNamespace(
        handle_whatsapp_message=MagicMock(),
        handle_whatsapp_message_revoked=MagicMock(),
        whatsapp_visible_unread_checker=None,
        handle_email_message=MagicMock(),
        email_unread_checker=None,
        cancel_pending_email_pulse=MagicMock(),
    )
    orch = SimpleNamespace(agent_id="agent_a", pulse_engine=fake_pe)

    wa = WhatsAppSkill(orchestrator=orch)
    wa.register_pulse_trigger(fake_pe)
    assert wa.message_received_callback is fake_pe.handle_whatsapp_message
    assert wa.message_revoked_callback is fake_pe.handle_whatsapp_message_revoked
    assert fake_pe.whatsapp_visible_unread_checker == wa.get_visible_unread_count
    wa.unregister_pulse_trigger(fake_pe)
    assert wa.message_received_callback is None
    assert fake_pe.whatsapp_visible_unread_checker is None

    email = EmailTool(orchestrator=orch)
    sync_calls = []
    email.sync_monitor_state = lambda: sync_calls.append("sync") or True
    email.register_pulse_trigger(fake_pe)
    assert email.email_received_callback is fake_pe.handle_email_message
    assert fake_pe.email_unread_checker == email.has_unread_pending_emails
    assert len(sync_calls) == 1
    email.on_agent_pause()
    email.on_agent_resume()
    assert len(sync_calls) == 3
    email.unregister_pulse_trigger(fake_pe)
    assert email.email_received_callback is None
    assert fake_pe.email_unread_checker is None
    assert fake_pe.cancel_pending_email_pulse.called


def test_orchestrator_set_paused_dispatches_on_agent_pause_and_resume(isolated_xdg):
    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = "agent_a"
    orch.settings_manager = _make_agent_settings("agent_a")
    orch.is_paused = False
    orch._pausing_in_progress = False
    orch.is_busy = False
    orch.is_thinking = False
    orch.active_subagents = {}
    orch.event_queue = []
    orch.speech_queue = []
    orch.tts_worker = None
    orch.pulse_engine = SimpleNamespace(last_interaction_time=0.0)
    orch.on_paused_state_changed = MagicMock()
    orch.on_busy_state_changed = MagicMock()
    orch.append_to_conversation = MagicMock()
    orch.has_unconsolidated_session = MagicMock(return_value=False)
    orch.stop_all_processing = MagicMock()
    orch.clear_session_state = MagicMock()
    orch._write_somatic_state = MagicMock()
    orch.build_system_prompt = MagicMock()
    orch.system_prompt = "sys"

    events = []

    class _TrackedTool(Tool):
        name = "Tracked"
        def on_agent_pause(self):
            events.append("pause")
        def on_agent_resume(self):
            events.append("resume")

    cer = Cerebrum(
        orchestrator=orch,
        settings_manager=orch.settings_manager,
        skills_dir=str(isolated_xdg[0] / "empty_dir"),
    )
    cer.register_skill(_TrackedTool())
    orch.cerebrum = cer

    orch.set_paused(True)
    assert orch.is_paused is True
    assert events == ["pause"]

    orch.set_paused(False)
    assert orch.is_paused is False
    assert events == ["pause", "resume"]


# ---------------------------------------------------------------------------
# 5. Per-Agent Scoped Hot-Reload, Deferral While is_thinking & Cross-Agent Isolation
# ---------------------------------------------------------------------------

def test_per_agent_tier2_hot_reload_deferral_and_cross_agent_isolation(isolated_xdg):
    tmp_path, _ = isolated_xdg
    em = EngramManager(auto_reap=False)
    sm_a = _make_agent_settings("agent_a")
    sm_b = _make_agent_settings("agent_b")

    lifecycle_log = tmp_path / "lifecycle.log"

    v1_code = (
        "from pathlib import Path\n"
        "from core.cerebrum import Tool\n"
        f"LOG = Path({str(lifecycle_log)!r})\n"
        "class CustomTool(Tool):\n"
        "    name = 'Beacon'\n"
        "    icon = '🟣'\n"
        "    color = '#9933FF'\n"
        "    commands = ['ping']\n"
        "    required_capabilities = ('memory_read',)\n"
        "    def on_load(self, facade=None):\n"
        "        super().on_load(facade)\n"
        "        with LOG.open('a', encoding='utf-8') as f: f.write('load:v1\\n')\n"
        "    def on_unload(self):\n"
        "        with LOG.open('a', encoding='utf-8') as f: f.write('unload:v1\\n')\n"
        "    def execute(self, command, *args, **kwargs):\n"
        "        return 'pong:v1'\n"
    )
    v1_oap = _make_tier2_tool_oap(tmp_path, "beacon_tool", version="1.0.0", module_code=v1_code)
    em.install_oap(str(v1_oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_a", actor="agent", settings_manager=sm_a)

    # Build lightweight orchestrator A with real Cerebrum + EngramManager
    orch_a = AmityOrchestrator.__new__(AmityOrchestrator)
    orch_a.agent_id = "agent_a"
    orch_a.settings_manager = sm_a
    orch_a.engram_manager = em
    orch_a.worker_registry = CognitiveWorkerRegistry(engram_manager=em)
    orch_a.mempalace_manager = MagicMock()
    orch_a.pulse_engine = None
    orch_a.is_paused = True
    orch_a.is_thinking = False
    orch_a._pending_settings_reload = False
    orch_a.tts_worker = None
    orch_a.speech_queue = []
    orch_a.event_queue = []
    orch_a.on_busy_state_changed = MagicMock()
    orch_a.build_system_prompt = MagicMock()
    orch_a.save_session_state = MagicMock()
    orch_a._collapse_active_thought_card = MagicMock()
    orch_a.cerebrum = Cerebrum(orchestrator=orch_a, settings_manager=sm_a, engram_manager=em)

    cer_b = Cerebrum(orchestrator=SimpleNamespace(agent_id="agent_b"), settings_manager=sm_b, engram_manager=em)

    assert "Beacon" in orch_a.cerebrum.tools
    assert "Beacon" not in cer_b.tools
    assert orch_a.cerebrum.execute_tool_call("Beacon_ping", {}) == "pong:v1"

    # Scoped icon/color isolation: Agent A sees purple beacon; Agent B & global Tier 0 do NOT
    assert Tool.get_tool_icon("Beacon", agent_id="agent_a") == "🟣"
    assert Tool.get_tool_color("Beacon", agent_id="agent_a") == "#9933FF"
    assert Tool.get_tool_icon("Beacon", agent_id="agent_b") == "🔧"
    assert Tool.get_tool_color("Beacon", agent_id="agent_b") == "#888888"

    # Install v2.0.0 for Agent A while Agent A is actively thinking -> MUST defer reload!
    v2_code = v1_code.replace("load:v1", "load:v2").replace("unload:v1", "unload:v2").replace("pong:v1", "pong:v2").replace("🟣", "🟢").replace("#9933FF", "#00CC66")
    v2_oap = _make_tier2_tool_oap(tmp_path, "beacon_tool", version="2.0.0", module_code=v2_code)
    em.install_oap(str(v2_oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_a", actor="agent", settings_manager=sm_a)

    old_instance = orch_a.cerebrum.tools["Beacon"]
    orch_a.is_thinking = True
    orch_a.reload_settings()
    assert orch_a._pending_settings_reload is True
    assert orch_a.cerebrum.tools["Beacon"] is old_instance  # Still v1 while thinking!

    # Now finish_thinking() executes the deferred reload cleanly (unpause check bypassed by setting is_paused=False)
    orch_a.is_paused = False
    orch_a.finish_thinking()
    assert orch_a._pending_settings_reload is False
    new_instance = orch_a.cerebrum.tools["Beacon"]
    assert new_instance is not old_instance
    assert orch_a.cerebrum.execute_tool_call("Beacon_ping", {}) == "pong:v2"
    assert Tool.get_tool_icon("Beacon", agent_id="agent_a") == "🟢"
    assert Tool.get_tool_color("Beacon", agent_id="agent_a") == "#00CC66"

    # Confirm on_load / on_unload fired once cleanly in exact order
    events = lifecycle_log.read_text(encoding="utf-8").strip().splitlines()
    assert events == ["load:v1", "unload:v1", "load:v2"]

    # Confirm Agent B still sees zero change
    cer_b.reload_skills()
    assert "Beacon" not in cer_b.tools
    assert Tool.get_tool_icon("Beacon", agent_id="agent_b") == "🔧"


# ---------------------------------------------------------------------------
# 6. EngramFacade Isolation, Tier 2 sleep_exempt Capability Gate & Action Routers
# ---------------------------------------------------------------------------

def test_tier2_engram_facade_zero_raw_orchestrator_and_capability_gating(isolated_xdg):
    tmp_path, _ = isolated_xdg
    em = EngramManager(auto_reap=False)
    sm = _make_agent_settings("agent_a")

    probe_code = (
        "from core.cerebrum import Tool\n"
        "class CustomTool(Tool):\n"
        "    name = 'FacadeProbe'\n"
        "    commands = ['check']\n"
        "    action_router = True\n"
        "    required_capabilities = ('memory_read',)\n"
        "    def on_load(self, facade=None):\n"
        "        super().on_load(facade)\n"
        "        self.captured_facade = facade\n"
        "    def execute(self, command, *args, **kwargs):\n"
        "        if command == 'check':\n"
        "            return str(self.facade.get_memory_status())\n"
        "        return 'unknown'\n"
    )
    oap = _make_tier2_tool_oap(tmp_path, "facade_probe", required_capabilities=["memory_read"], module_code=probe_code)
    em.install_oap(str(oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_a", actor="agent", settings_manager=sm)

    fake_mp = SimpleNamespace(get_status=lambda: {"drawers": 7})
    fake_orch = SimpleNamespace(agent_id="agent_a", settings_manager=sm, mempalace_manager=fake_mp, _is_sleep_cycle=False)
    cer = Cerebrum(orchestrator=fake_orch, settings_manager=sm, engram_manager=em)

    tool = cer.tools["FacadeProbe"]
    # Zero raw AmityOrchestrator reference anywhere
    assert tool.orchestrator is None
    facade = tool.captured_facade
    assert isinstance(facade, EngramFacade)
    assert not hasattr(facade, "orchestrator")
    for slot in EngramFacade.__slots__:
        val = getattr(facade, slot)
        assert val is not fake_orch

    # Granted capability works; ungranted capabilities fail closed with PermissionError
    assert facade.get_memory_status() == {"drawers": 7}
    with pytest.raises(PermissionError):
        facade.add_memory("unauthorized write")
    with pytest.raises(PermissionError):
        facade.get_secret("OPENROUTER_API_KEY")
    with pytest.raises(PermissionError):
        facade.schedule_pulse("x", "y")

    # Compact action-dispatched router invocation works: FacadeProbe(action="check")
    assert cer.execute_tool_call("FacadeProbe", {"action": "check"}) == "{'drawers': 7}"


def test_sleep_exempt_declarative_gating_and_tier2_capability_boundary(isolated_xdg):
    tmp_path, _ = isolated_xdg
    em = EngramManager(auto_reap=False)
    # Opt in network & subprocess so the Tier 2 sleep_exempt gate itself is tested (not generic cap ceiling)
    sm = _make_agent_settings(
        "agent_sleep",
        {
            "core.engrams.capabilities.network": True,
            "core.engrams.capabilities.subprocess": True,
        },
    )

    # 1. Safe Tier 2 sleep_exempt tool (capabilities <= {memory_read, memory_write, interoception, deliberation})
    safe_code = (
        "from core.cerebrum import Tool\n"
        "class CustomTool(Tool):\n"
        "    name = 'DeepReflect'\n"
        "    sleep_exempt = True\n"
        "    required_capabilities = ('memory_read', 'deliberation')\n"
        "    commands = ['note']\n"
        "    def execute(self, command, *args, **kwargs):\n"
        "        return 'reflected'\n"
    )
    safe_oap = _make_tier2_tool_oap(
        tmp_path, "deep_reflect", required_capabilities=["memory_read", "deliberation"], module_code=safe_code
    )
    em.install_oap(str(safe_oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_sleep", actor="agent", settings_manager=sm)

    # 2. Unsafe Tier 2 sleep_exempt tool declaring 'network' -> MUST be rejected before on_load!
    sentinel = tmp_path / "unsafe_loaded.txt"
    unsafe_net_code = (
        "from pathlib import Path\n"
        "from core.cerebrum import Tool\n"
        "class CustomTool(Tool):\n"
        "    name = 'SleepNet'\n"
        "    sleep_exempt = True\n"
        "    required_capabilities = ('memory_read', 'network')\n"
        "    commands = ['ping']\n"
        "    def on_load(self, facade=None):\n"
        f"        Path({str(sentinel)!r}).write_text('LOADED')\n"
        "    def execute(self, command, *args, **kwargs):\n"
        "        return 'leaked'\n"
    )
    unsafe_net_oap = _make_tier2_tool_oap(
        tmp_path, "sleep_net", required_capabilities=["memory_read", "network"], module_code=unsafe_net_code
    )
    em.install_oap(str(unsafe_net_oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_sleep", actor="agent", settings_manager=sm)

    # 3. Unsafe Tier 2 sleep_exempt tool declaring 'subprocess' -> MUST also be rejected!
    unsafe_sub_code = unsafe_net_code.replace("SleepNet", "SleepSub").replace("'network'", "'subprocess'")
    unsafe_sub_oap = _make_tier2_tool_oap(
        tmp_path, "sleep_sub", required_capabilities=["subprocess"], module_code=unsafe_sub_code
    )
    em.install_oap(str(unsafe_sub_oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_sleep", actor="agent", settings_manager=sm)

    # 4. Profile opt-in tool (disabled unless explicitly opted into in settings)
    optin_code = (
        "from core.cerebrum import Tool\n"
        "class CustomTool(Tool):\n"
        "    name = 'HeavyForge'\n"
        "    profile_opt_in = True\n"
        "    required_capabilities = ('deliberation',)\n"
        "    commands = ['status']\n"
        "    def execute(self, command, *args, **kwargs):\n"
        "        return 'forge-ok'\n"
    )
    optin_oap = _make_tier2_tool_oap(
        tmp_path, "heavy_forge", required_capabilities=["deliberation"], module_code=optin_code
    )
    em.install_oap(str(optin_oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_sleep", actor="agent", settings_manager=sm)

    fake_orch = SimpleNamespace(agent_id="agent_sleep", settings_manager=sm, _is_sleep_cycle=True)
    cer = Cerebrum(orchestrator=fake_orch, settings_manager=sm, engram_manager=em)

    # Unsafe Tier 2 sleep_exempt tools rejected before on_load()
    assert "SleepNet" not in cer.tools
    assert "SleepSub" not in cer.tools
    assert "sleep_net" in cer.rejected_tools
    assert "sleep_sub" in cer.rejected_tools
    assert not sentinel.exists()

    # Profile opt-in tool stays unloaded until opted in
    assert "HeavyForge" not in cer.tools
    sm.set("core.tools.heavyforge", True)
    cer.reload_skills()
    assert "HeavyForge" in cer.tools

    # Safe Tier 2 sleep_exempt tool & Tier 0 sleep-exempt tools allowed during sleep
    assert cer.is_tool_call_sleep_exempt("DeepReflect_note") is True
    assert cer.execute_tool_call("DeepReflect_note", {}) == "reflected"
    assert cer.is_tool_call_sleep_exempt("MemPalace_search") is True
    assert cer.is_tool_call_sleep_exempt("Trajectory_get_bearings") is True
    assert cer.is_tool_call_sleep_exempt("Pulse_add_pulse") is True
    assert cer.is_tool_call_sleep_exempt("System_contemplate") is True
    assert cer.is_tool_call_sleep_exempt("System_read_manual") is True

    # Non-exempt tools rejected during sleep
    for blocked in ("Speaker_speak_aloud", "Terminal_run", "System_sleep", "System_create_backup", "Subagent_spawn"):
        assert cer.is_tool_call_sleep_exempt(blocked) is False
        resp = cer.execute_tool_call(blocked, {})
        assert "Action rejected" in resp


# ---------------------------------------------------------------------------
# 7. Dynamic System_read_manual(topic="index") + Static agent_manual.md Invariant
# ---------------------------------------------------------------------------

def test_dynamic_engram_manual_topics_without_mutating_static_agent_manual(isolated_xdg):
    tmp_path, _ = isolated_xdg
    em = EngramManager(auto_reap=False)
    sm = _make_agent_settings("agent_a")

    manual_path = REPO_ROOT / "src" / "memory" / "agent_manual.md"
    before_sha = hashlib.sha256(manual_path.read_bytes()).hexdigest()

    # Baseline static agent manual prefix without Tier 2 tool
    cer_baseline = Cerebrum(orchestrator=SimpleNamespace(agent_id="agent_b"), settings_manager=_make_agent_settings("agent_b"), engram_manager=em)
    baseline_static = cer_baseline.get_agent_manual()

    # Install Tier 2 tool contributing a Tier 4 guide
    guide_code = (
        "from core.cerebrum import Tool\n"
        "class CustomTool(Tool):\n"
        "    name = 'Stargazer'\n"
        "    required_capabilities = ('deliberation',)\n"
        "    commands = ['observe']\n"
        "    def get_manual_topics(self):\n"
        "        return {\n"
        "            'stargazer_protocol': {\n"
        "                'summary': 'Tier 4 guide for deep nocturnal observation.',\n"
        "                'content': '# Stargazer Guide\\nObserve calmly before acting.',\n"
        "                'aliases': ['stars'],\n"
        "            }\n"
        "        }\n"
        "    def execute(self, command, *args, **kwargs):\n"
        "        return 'observed'\n"
    )
    oap = _make_tier2_tool_oap(tmp_path, "stargazer", required_capabilities=["deliberation"], module_code=guide_code)
    em.install_oap(str(oap), tier=EngramTier.AGENT_PRIVATE, agent_id="agent_a", actor="agent", settings_manager=sm)

    orch_a = SimpleNamespace(agent_id="agent_a", settings_manager=sm, _is_sleep_cycle=False)
    cer_a = Cerebrum(orchestrator=orch_a, settings_manager=sm, engram_manager=em)
    orch_a.cerebrum = cer_a

    # Static agent_manual.md file AND get_agent_manual() prefix remain 100% immutable!
    after_sha = hashlib.sha256(manual_path.read_bytes()).hexdigest()
    assert after_sha == before_sha
    assert cer_a.get_agent_manual() == baseline_static
    assert "stargazer_protocol" not in cer_a.get_agent_manual()

    # Dynamic topic surfaces cleanly via System_read_manual(topic="index"), direct key, and alias
    idx = cer_a.execute_tool_call("System_read_manual", {"topic": "index"})
    assert "`stargazer_protocol`" in idx
    assert "Tier 4 guide for deep nocturnal observation." in idx
    assert "Observe calmly before acting." in cer_a.execute_tool_call("System_read_manual", {"topic": "stargazer_protocol"})
    assert "Observe calmly before acting." in cer_a.execute_tool_call("System_read_manual", {"topic": "stars"})

    # Agent B's index does NOT see Agent A's Tier 2 topic
    assert "stargazer_protocol" not in cer_baseline.read_manual("index")
