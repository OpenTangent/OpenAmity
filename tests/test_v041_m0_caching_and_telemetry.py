"""Offline deterministic unit tests for v0.4.1 Milestone 0:
1. OpenRouter Anthropic prompt caching (`cache_control`) & Sticky Routing (`session_id`)
2. ClaudeWorker 3-breakpoint prompt caching (system static prefix + tools[-1] + rolling history[-2])
3. TelemetryStore priming attribution, media_culling dropped_bytes, and diagnostic reporting.
"""

from __future__ import annotations

import copy
import logging
import os
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")


from core.claude_worker import (
    ClaudeWorker,
    _build_cached_messages_payload,
)
from core.openrouter_worker import (
    OpenRouterWorker,
    _is_anthropic_model,
)
from core.orchestrator import AmityOrchestrator
from core.prompt_context import MEMORY_BEGIN, MEMORY_END
from core.settings_manager import SettingsManager
from core.telemetry_store import TelemetryStore


# ============================================================================
# Helpers
# ============================================================================


def _make_openrouter_chunk(
    content: str = "Thinking...",
    *,
    completion_tokens: int = 25,
    total_tokens: int = 120,
    cached_tokens: int | None = None,
    cache_write_tokens: int | None = None,
):
    chunk = MagicMock()
    chunk.choices = [MagicMock()]
    chunk.choices[0].delta = MagicMock()
    chunk.choices[0].delta.reasoning = None
    chunk.choices[0].delta.reasoning_content = None
    chunk.choices[0].delta.reasoning_details = None
    chunk.choices[0].delta.content = content
    chunk.choices[0].delta.tool_calls = None
    usage = SimpleNamespace(
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
    if cached_tokens is not None or cache_write_tokens is not None:
        usage.prompt_tokens_details = SimpleNamespace(
            cached_tokens=cached_tokens or 0,
            cache_write_tokens=cache_write_tokens or 0,
        )
    chunk.usage = usage
    return chunk


def _make_claude_stream(
    blocks,
    *,
    text_chunks=("Done.",),
    input_tokens: int = 200,
    output_tokens: int = 40,
    cache_read_input_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
):
    final_msg = MagicMock()
    final_msg.content = blocks
    final_msg.usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
        cache_creation_input_tokens=cache_creation_input_tokens,
    )
    stream = MagicMock()
    stream.text_stream = list(text_chunks)
    stream.get_final_message.return_value = final_msg
    stream.__enter__.return_value = stream
    stream.__exit__.return_value = None
    return stream


# ============================================================================
# Deliverable 1A: OpenRouter Prompt Caching & Sticky Routing
# ============================================================================


def test_openrouter_is_anthropic_model_helper():
    assert _is_anthropic_model("anthropic/claude-sonnet-4") is True
    assert _is_anthropic_model("Anthropic/Claude-3.7-Sonnet") is True
    assert _is_anthropic_model("~anthropic/claude-opus-4") is True
    assert _is_anthropic_model("  ~Anthropic/claude-haiku-4.5  ") is True
    assert _is_anthropic_model("google/gemini-2.5-flash") is False
    assert _is_anthropic_model("openai/gpt-4o") is False
    assert _is_anthropic_model("xiaomi/mimo-v2.6-pro") is False
    assert _is_anthropic_model("") is False
    assert _is_anthropic_model(None) is False  # type: ignore[arg-type]


def test_openrouter_anthropic_prompt_caching_and_sticky_session(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key"):
        worker = OpenRouterWorker(agent_id="or_cache_agent")
        worker.settings.set("core.openrouter.model", "anthropic/claude-sonnet-4")
        worker.settings.save()

        sys_prompt = (
            "Static Soul Jar & Manual"
            f"\n\n{MEMORY_BEGIN}\nDynamic Timestamp & Memories\n{MEMORY_END}"
        )
        tools = [
            {"name": "Speaker_output_text", "description": "Output text", "parameters": {"type": "OBJECT", "properties": {}}},
        ]
        worker.start_session(system_instruction=sys_prompt, tools=tools, clear_history=True)
        session_id_1 = worker._openrouter_session_id
        assert isinstance(session_id_1, str)
        assert 8 <= len(session_id_1) <= 256

        captured_calls = []

        def fake_create(**kwargs):
            captured_calls.append(copy.deepcopy(kwargs))
            return [
                _make_openrouter_chunk(
                    "Reply 1",
                    cached_tokens=1800,
                    cache_write_tokens=450,
                )
            ]

        worker.client.chat.completions.create = MagicMock(side_effect=fake_create)

        tools_before = copy.deepcopy(worker.openai_tools)
        with caplog.at_level(logging.DEBUG):
            worker._process_thought(prompt="Turn one hello")
            worker._process_thought(prompt="Turn two follow-up")

        assert len(captured_calls) == 2

        # Verify multipart system message with static prefix cached & dynamic tail uncached
        for call_kwargs in captured_calls:
            sys_msg = call_kwargs["messages"][0]
            assert sys_msg["role"] == "system"
            assert isinstance(sys_msg["content"], list)
            assert len(sys_msg["content"]) == 2
            assert sys_msg["content"][0]["type"] == "text"
            assert "Static Soul Jar & Manual" in sys_msg["content"][0]["text"]
            assert sys_msg["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
            assert sys_msg["content"][1]["type"] == "text"
            assert MEMORY_BEGIN in sys_msg["content"][1]["text"]
            assert "cache_control" not in sys_msg["content"][1]

            # Verify last tool carries 1h cache_control without mutating worker.openai_tools
            assert call_kwargs["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

            # Verify extra_body carries both automatic cache_control and stable session_id
            eb = call_kwargs["extra_body"]
            assert eb["cache_control"] == {"type": "ephemeral"}
            assert eb["session_id"] == session_id_1

        # Verify self.history and self.openai_tools were never mutated with cache_control
        assert worker.openai_tools == tools_before
        for msg in worker.history:
            assert "cache_control" not in msg
            if isinstance(msg.get("content"), list):
                for blk in msg["content"]:
                    if isinstance(blk, dict):
                        assert "cache_control" not in blk

        # Verify concise debug log for cache read/write tokens
        assert any("OpenRouter prompt cache [anthropic/claude-sonnet-4]: read=1800 write=450 tokens" in rec.message for rec in caplog.records)

        # Non-clearing reload preserves session_id
        worker.start_session(system_instruction=sys_prompt, tools=tools, clear_history=False)
        assert worker._openrouter_session_id == session_id_1

        # Clearing history regenerates session_id
        worker.start_session(system_instruction=sys_prompt, tools=tools, clear_history=True)
        session_id_2 = worker._openrouter_session_id
        assert session_id_2 != session_id_1
        assert len(session_id_2) <= 256


@pytest.mark.parametrize("model_slug", ["meta-llama/llama-3.3-70b", "openai/gpt-4o", "xiaomi/mimo-v2.6-pro"])
def test_openrouter_non_anthropic_models_omit_cache_control_keep_session_id(monkeypatch, tmp_path, model_slug):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key"):
        worker = OpenRouterWorker(agent_id="or_non_anthropic")
        worker.settings.set("core.openrouter.model", model_slug)
        worker.settings.save()

        sys_prompt = f"Static Prefix\n\n{MEMORY_BEGIN}\nDynamic Block\n{MEMORY_END}"
        worker.start_session(system_instruction=sys_prompt, clear_history=True)
        expected_sid = worker._openrouter_session_id

        captured = {}

        def fake_create(**kwargs):
            captured.update(copy.deepcopy(kwargs))
            return [_make_openrouter_chunk("Hi")]

        worker.client.chat.completions.create = MagicMock(side_effect=fake_create)
        worker._process_thought(prompt="Hello there")

        sys_msg = captured["messages"][0]
        assert sys_msg["role"] == "system"
        assert isinstance(sys_msg["content"], str)
        assert "Static Prefix" in sys_msg["content"]
        assert "cache_control" not in captured["extra_body"]
        assert captured["extra_body"]["session_id"] == expected_sid


# ============================================================================
# Deliverable 1B: ClaudeWorker 3-Breakpoint Caching & History Immutability
# ============================================================================


def test_claude_build_cached_messages_payload_handles_all_block_types_and_skips_thinking():
    # 1. Fewer than 2 messages -> unchanged copy
    short_hist = [{"role": "user", "content": "Only turn"}]
    out_short = _build_cached_messages_payload(short_hist)
    assert out_short == short_hist
    assert out_short is not short_hist

    # 2. Penultimate message with plain str content
    str_hist = [
        {"role": "user", "content": "Turn 1 text"},
        {"role": "assistant", "content": "Reply 1"},
        {"role": "user", "content": "Turn 2"},
    ]
    str_snapshot = copy.deepcopy(str_hist)
    out_str = _build_cached_messages_payload(str_hist)
    assert str_hist == str_snapshot  # original untouched
    assert out_str[1]["content"] == [
        {"type": "text", "text": "Reply 1", "cache_control": {"type": "ephemeral"}}
    ]
    assert out_str[2] == {"role": "user", "content": "Turn 2"}

    # 3. Penultimate message with SDK-like objects including trailing thinking block
    class FakeThinkingBlock:
        type = "thinking"
        thinking = "Private chain of thought"

        def model_dump(self, exclude_none=True):
            return {"type": "thinking", "thinking": self.thinking}

    class FakeRedactedThinkingBlock:
        type = "redacted_thinking"
        data = "opaque"

    class FakeTextBlock:
        type = "text"
        text = "Visible text"

        def model_dump(self, exclude_none=True):
            return {"type": "text", "text": self.text}

    tb = FakeTextBlock()
    th = FakeThinkingBlock()
    rth = FakeRedactedThinkingBlock()
    sdk_hist = [
        {"role": "user", "content": [{"type": "text", "text": "Q1"}]},
        {"role": "assistant", "content": [tb, th, rth]},
        {"role": "user", "content": [{"type": "text", "text": "Q2"}]},
    ]
    out_sdk = _build_cached_messages_payload(sdk_hist)
    # Breakpoint must attach to the last cacheable block (index 0: text), skipping thinking & redacted_thinking
    assert out_sdk[1]["content"][0] == {
        "type": "text",
        "text": "Visible text",
        "cache_control": {"type": "ephemeral"},
    }
    assert out_sdk[1]["content"][1] is th
    assert out_sdk[1]["content"][2] is rth
    # Original history list and objects are completely untouched
    assert sdk_hist[1]["content"][0] is tb
    assert not hasattr(tb, "cache_control")

    # 4. Penultimate message containing ONLY thinking blocks -> no cache_control attached anywhere
    only_thinking_hist = [
        {"role": "user", "content": [{"type": "text", "text": "Q1"}]},
        {"role": "assistant", "content": [th, rth]},
        {"role": "user", "content": [{"type": "text", "text": "Q2"}]},
    ]
    out_only_th = _build_cached_messages_payload(only_thinking_hist)
    assert out_only_th[1]["content"] == [th, rth]

    # 5. Penultimate message with list[dict] tool_result
    tr_hist = [
        {"role": "user", "content": [{"type": "text", "text": "Start"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Foo", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": '{"ok": true}'}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Done"}]},
    ]
    tr_snap = copy.deepcopy(tr_hist)
    out_tr = _build_cached_messages_payload(tr_hist)
    assert tr_hist == tr_snap
    assert out_tr[2]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in tr_hist[2]["content"][0]


def test_claude_worker_three_breakpoints_and_cache_debug_log(monkeypatch, tmp_path, caplog):
    import core.claude_worker as cw_mod

    if cw_mod.anthropic is None:
        monkeypatch.setattr(cw_mod, "anthropic", MagicMock())
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-ant-test-key"):
        worker = ClaudeWorker(agent_id="claude_cache_agent")
        sys_prompt = (
            "Immutable Soul Jar"
            f"\n\n{MEMORY_BEGIN}\nDynamic Memory\n{MEMORY_END}"
        )
        tools = [
            {"name": "ToolA", "description": "A", "parameters": {}},
            {"name": "ToolB", "description": "B", "parameters": {}},
        ]
        worker.start_session(system_instruction=sys_prompt, tools=tools, clear_history=True)

        # Seed prior completed turn (user + assistant with thinking + text)
        thinking_blk = SimpleNamespace(type="thinking", thinking="Prior thought")
        text_blk = SimpleNamespace(type="text", text="Prior answer")
        worker.history = [
            {"role": "user", "content": [{"type": "text", "text": "First question"}]},
            {"role": "assistant", "content": [thinking_blk, text_blk]},
        ]

        captured_kwargs = {}

        def fake_stream(**kwargs):
            captured_kwargs.update(kwargs)
            return _make_claude_stream(
                [SimpleNamespace(type="text", text="Second answer")],
                text_chunks=("Second answer",),
                cache_read_input_tokens=4200,
                cache_creation_input_tokens=300,
            )

        worker.client.messages.stream = MagicMock(side_effect=fake_stream)

        with caplog.at_level(logging.DEBUG):
            worker._process_thought(prompt="Second question", image_path=None, yolo=False)

        # Breakpoint 1: system static prefix cached (1h TTL), dynamic uncached
        assert captured_kwargs["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert "Immutable Soul Jar" in captured_kwargs["system"][0]["text"]
        assert len(captured_kwargs["system"]) == 2
        assert "cache_control" not in captured_kwargs["system"][1]

        # Breakpoint 2: tools[-1] cached (1h TTL), original worker.anthropic_tools untouched
        assert "cache_control" not in captured_kwargs["tools"][0]
        assert captured_kwargs["tools"][1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert "cache_control" not in worker.anthropic_tools[1]

        # Breakpoint 3: penultimate message (index 1, prior assistant) has cache_control on text block, NOT thinking block
        sent_messages = captured_kwargs["messages"]
        assert len(sent_messages) == 3
        penultimate = sent_messages[-2]
        assert penultimate["role"] == "assistant"
        assert penultimate["content"][0] is thinking_blk
        assert penultimate["content"][1] == {
            "type": "text",
            "text": "Prior answer",
            "cache_control": {"type": "ephemeral"},
        }

        # Verify self.history was NOT mutated in place
        assert worker.history[1]["content"][1] is text_blk
        assert not hasattr(text_blk, "cache_control")

        # Verify debug log captured cache_read / cache_creation
        assert any("Claude prompt cache [" in rec.message and "read=4200 write=300" in rec.message for rec in caplog.records)


# ============================================================================
# Deliverable 2: TelemetryStore & Orchestrator Instrumentation Polish
# ============================================================================


def test_telemetry_store_priming_id_mark_used_and_diagnostic_report(tmp_path):
    db_path = str(tmp_path / "telemetry.db")
    ts = TelemetryStore(agent_id="diag_agent", db_path=db_path)
    now = 1_760_000_000.0

    # 1. record_priming_event returns row id
    ev1 = ts.record_priming_event(fired=True, used=False, cue_count=2, char_count=240, organ_id="core_mempalace", ts=now - 600)
    ev2 = ts.record_priming_event(fired=True, used=False, cue_count=1, char_count=120, organ_id="core_mempalace", ts=now - 300)
    ev3 = ts.record_priming_event(fired=False, used=False, cue_count=0, char_count=0, organ_id="core_mempalace", ts=now - 100)
    assert isinstance(ev1, int) and ev1 > 0
    assert isinstance(ev2, int) and ev2 == ev1 + 1
    assert isinstance(ev3, int) and ev3 == ev2 + 1

    # 2. mark_priming_used updates used=1 idempotently and rejects invalid/missing IDs
    assert ts.mark_priming_used(ev1) is True
    assert ts.mark_priming_used(ev1) is True  # idempotent
    assert ts.mark_priming_used(999999) is False
    assert ts.mark_priming_used(0) is False
    assert ts.mark_priming_used(-5) is False
    assert ts.mark_priming_used(True) is False  # type: ignore[arg-type]

    summary = ts.get_priming_summary(days=7, now_ts=now)
    assert summary["total_turns"] == 3
    assert summary["fired_count"] == 2
    assert summary["used_count"] == 1
    assert summary["use_ratio"] == 0.5

    # 3. Populate remaining tables for format_diagnostic_report
    ts.record_organ_metrics(organ_id="digital_interoception", hook_name="on_wake_up", duration_ms=2.5, succeeded=True, ts=now - 500)
    ts.record_organ_metrics(organ_id="digital_interoception", hook_name="on_wake_up", duration_ms=7.5, succeeded=False, ts=now - 400)
    ts.record_organ_metrics(
        organ_id="beat_3_remote_recombination",
        hook_name="on_beat_complete",
        duration_ms=45.0,
        succeeded=True,
        metrics={"beat_order": 3, "completed": 1, "null_pass": 1},
        ts=now - 300,
    )
    ts.record_organ_metrics(
        organ_id="beat_3_remote_recombination",
        hook_name="on_beat_complete",
        duration_ms=55.0,
        succeeded=True,
        metrics={"beat_order": 3, "completed": 1, "null_pass": 0},
        ts=now - 200,
    )
    ts.record_sleep_completion(
        trigger_source="circadian",
        fatigue_at_sleep=0.72,
        beats_completed=3,
        beats_attempted=3,
        succeeded=True,
        duration_ms=4200,
        ts=now - 200,
    )
    ts.record_bridge_novelty_distribution(
        scores=[0.30, 0.45, 0.55, 0.70, 0.80],
        threshold_used=0.75,
        trigger_source="circadian",
        ts=now - 200,
    )
    ts.record_graph_health(
        node_count=100,
        edge_count=180,
        density=0.036364,
        giant_component_ratio=0.88,
        orphan_ratio=0.05,
        avg_clustering=0.25,
        ts=now - 200,
    )
    ts.record_truncation(category="media_culling", dropped_count=2, dropped_bytes=65536, ts=now - 150)
    ts.record_token_consumption(tokens=1500, turn_kind="user", provider_id="openrouter", ts=now - 120)
    ts.record_token_consumption(tokens=400, turn_kind="pulse", provider_id="claude", ts=now - 60)

    report = ts.format_diagnostic_report(days=7, now_ts=now)
    assert "Telemetry Diagnostic Report (last 7d)" in report
    assert "core_mempalace: fired=2/3 used=1 (50.0%) cues=3" in report
    assert "digital_interoception.on_wake_up: calls=2 failures=1 avg=5.00ms max=7.50ms" in report
    assert "cycles=1 succeeded=1 (100.0%)" in report
    assert "beat3_null_pass=1/2 (50.0%)" in report
    assert "p50=0.550" in report
    assert "p90=0.700" in report
    assert "max=0.800" in report
    assert "threshold=0.750" in report
    assert "nodes=100 edges=180" in report
    assert "media_culling: count=2 bytes=65536" in report
    assert "user/openrouter: turns=1 tokens=1500" in report
    assert "pulse/claude: turns=1 tokens=400" in report
    # Strictly non-PII: agent_id must not appear
    assert "diag_agent" not in report


def test_orchestrator_priming_usage_attribution_and_isolation(tmp_path):
    db_path = str(tmp_path / "telemetry.db")
    ts = TelemetryStore(agent_id="prime_orch_agent", db_path=db_path)

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = "prime_orch_agent"
    orch.telemetry_store = ts
    orch._active_turn_priming = None

    # Case A: Pre-turn priming fires, agent calls MemPalace_get_memory with primed drawer_id
    ev_a = ts.record_priming_event(fired=True, used=False, cue_count=2, char_count=200, organ_id="core_mempalace")
    orch._active_turn_priming = {
        "event_id": ev_a,
        "drawer_ids": {"drawer_alpha_11", "drawer_beta_22"},
        "marked_used": False,
    }
    # Unrelated tool call should not mark used
    assert orch._check_priming_usage(function_name="MemPalace_get_memory", args={"drawer_id": "drawer_other"}) is False
    assert ts.get_priming_summary()["used_count"] == 0

    # Matching MemPalace_get_memory marks used=1
    assert orch._check_priming_usage(function_name="MemPalace_get_memory", args={"drawer_id": "drawer_alpha_11"}) is True
    assert orch._active_turn_priming["marked_used"] is True
    assert ts.get_priming_summary()["used_count"] == 1

    # Second call in same turn is a no-op (at most once per event)
    with patch.object(ts, "mark_priming_used", wraps=ts.mark_priming_used) as spy_mark:
        assert orch._check_priming_usage(text="Citing drawer_beta_22 too") is False
        spy_mark.assert_not_called()

    # Case B: Primed drawer explicitly referenced in assistant text
    ev_b = ts.record_priming_event(fired=True, used=False, cue_count=1, char_count=120, organ_id="core_mempalace")
    orch._active_turn_priming = {
        "event_id": ev_b,
        "drawer_ids": {"drawer_gamma_33"},
        "marked_used": False,
    }
    assert orch._check_priming_usage(text="Looking at [Drawer #drawer_gamma_33], I remember the detail.") is True
    assert ts.get_priming_summary()["used_count"] == 2

    # Case C: Primed drawer referenced in another tool call's argument (e.g. Speaker_output_text)
    ev_c = ts.record_priming_event(fired=True, used=False, cue_count=1, char_count=110, organ_id="core_mempalace")
    orch._active_turn_priming = {
        "event_id": ev_c,
        "drawer_ids": {"drawer_delta_44"},
        "marked_used": False,
    }
    assert orch._check_priming_usage(
        function_name="Speaker_output_text",
        args={"text": "Per drawer_delta_44, we agreed on Tuesday."},
    ) is True
    assert ts.get_priming_summary()["used_count"] == 3

    # Case D: Unused priming event stays used=0
    ev_d = ts.record_priming_event(fired=True, used=False, cue_count=1, char_count=110, organ_id="core_mempalace")
    orch._active_turn_priming = {
        "event_id": ev_d,
        "drawer_ids": {"drawer_unused_55"},
        "marked_used": False,
    }
    assert orch._check_priming_usage(text="No reference here.") is False
    assert ts.get_priming_summary()["used_count"] == 3


def test_media_culling_records_accurate_dropped_bytes_end_to_end(monkeypatch, tmp_path):
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    sm = SettingsManager(agent_id="cull_bytes_agent")
    sm.set("core.perception.modality_fidelity_notices", True)
    sm.save()

    b64_payload = "data:image/png;base64," + ("A" * 4096)
    worker = OpenRouterWorker.__new__(OpenRouterWorker)
    worker._init_base_cognitive_state()
    worker.agent_id = "cull_bytes_agent"
    worker.settings = sm
    worker.history = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "See screenshot"},
                {"type": "image_url", "image_url": {"url": b64_payload}},
            ],
        },
        {"role": "assistant", "content": "Got it."},
        {"role": "user", "content": "Turn 2"},
        {"role": "assistant", "content": "Reply 2"},
        {"role": "user", "content": "Turn 3"},
        {"role": "assistant", "content": "Reply 3"},
        {"role": "user", "content": "Turn 4"},
    ]

    culled = worker._cull_old_media()
    assert culled == 1

    # Wire minimal orchestrator to run finish_thinking media-culling drain into TelemetryStore
    ts = TelemetryStore(agent_id="cull_bytes_agent", db_path=str(tmp_path / "telemetry.db"))
    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = "cull_bytes_agent"
    orch.telemetry_store = ts
    orch.cognitive_worker = worker
    orch.gemini_worker = worker
    orch.organ_host = None
    orch.mempalace_manager = None
    orch.is_thinking = True
    orch._is_sleep_cycle = False
    orch._in_flight_prompt = None
    orch._active_turn_priming = {"event_id": 1, "drawer_ids": {"d1"}, "marked_used": False}
    orch.event_queue = []
    orch._collapse_active_thought_card = MagicMock()
    orch._get_interjection_lock = MagicMock(return_value=MagicMock(__enter__=MagicMock(), __exit__=MagicMock()))
    orch._get_pending_interjections = MagicMock(return_value=[])
    orch.get_perception_buffer = MagicMock(return_value=[])
    orch._write_somatic_state = MagicMock()
    orch.save_session_state = MagicMock()
    orch.check_cycle_completion = MagicMock()

    orch.finish_thinking()

    # finish_thinking must clear per-turn priming state and record dropped_bytes > 0
    assert orch._active_turn_priming is None
    trunc = ts.get_truncation_summary()
    assert trunc["by_category"]["media_culling"]["dropped_count"] == 1
    assert trunc["by_category"]["media_culling"]["dropped_bytes"] == len(b64_payload.encode("utf-8"))

    # Also verify ClaudeWorker._cull_old_media records dropped_bytes
    c_worker = ClaudeWorker.__new__(ClaudeWorker)
    c_worker._init_base_cognitive_state()
    c_worker.agent_id = "cull_bytes_agent"
    c_worker.settings = sm
    c_b64 = "B" * 2048
    c_worker.history = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "PDF attached"},
                {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": c_b64}},
            ],
        },
        {"role": "assistant", "content": "Read."},
        {"role": "user", "content": "T2"},
        {"role": "assistant", "content": "R2"},
        {"role": "user", "content": "T3"},
        {"role": "assistant", "content": "R3"},
        {"role": "user", "content": "T4"},
    ]
    assert c_worker._cull_old_media() == 1
    c_info = c_worker.consume_media_culling()
    assert c_info["count"] == 1
    assert c_info["types"] == ["pdf"]
    assert c_info["dropped_bytes"] == 2048


def test_orchestrator_async_query_prep_captures_primed_drawers_and_attributes_via_thought(tmp_path):
    db_path = str(tmp_path / "telemetry.db")
    ts = TelemetryStore(agent_id="prep_prime_agent", db_path=db_path)

    priming_text = (
        "[Morphological Resonance — Partial Pre-Conscious Hint]\n"
        "- [Drawer #drawer_99aa] (sim=0.62) Solar panel notes from Tuesday\n"
        "- [Drawer #drawer_88bb] (sim=0.51) Inverter sizing notes"
    )
    mock_mp = MagicMock()
    mock_mp._load_mirrors.return_value = {}
    mock_mp._morpho_enabled = False
    mock_mp.prime_for_input.return_value = priming_text

    mock_worker = MagicMock()
    mock_worker.get_turn_effort_override.return_value = None
    mock_worker.running = True

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = "prep_prime_agent"
    orch.telemetry_store = ts
    orch.config_manager = None
    orch.settings_manager = MagicMock()
    orch.settings_manager.get.return_value = "openrouter"
    orch.cognitive_worker = mock_worker
    orch.gemini_worker = mock_worker
    orch.mempalace_manager = mock_mp
    orch.organ_host = None
    orch.last_action_result = None
    orch.current_user_prompt = "Check my solar inverter notes"
    orch.current_task_weight = 0
    orch._active_turn_priming = None
    orch.accumulated_thoughts = ""
    orch._is_user_interaction = False
    orch._speaker_invoked_in_cycle = False
    orch._user_turn_nudged = False
    orch._fake_tool_turn_nudged = False
    orch.is_paused = False
    orch._shutdown_flag = False
    orch.check_substrate_transition = MagicMock(return_value=(None, "", False))
    orch.get_perception_buffer = MagicMock(return_value=MagicMock())
    orch.build_turn_perception_snapshot = MagicMock(return_value={})
    orch.save_session_state = MagicMock()
    orch._append_to_thought_card = MagicMock()
    orch._get_interjection_lock = MagicMock(return_value=MagicMock(__enter__=MagicMock(), __exit__=MagicMock()))
    orch._get_pending_interjections = MagicMock(return_value=[])
    orch.finish_thinking = MagicMock()

    orch._async_query_prep("Check my solar inverter notes")

    # Verify priming event was recorded (used=0) and drawer IDs were captured
    assert orch._active_turn_priming is not None
    assert orch._active_turn_priming["drawer_ids"] == {"drawer_99aa", "drawer_88bb"}
    assert orch._active_turn_priming["marked_used"] is False
    assert ts.get_priming_summary()["fired_count"] == 1
    assert ts.get_priming_summary()["used_count"] == 0

    # Now simulate model invoking MemPalace_get_memory on drawer_88bb via handle_gemini_thought
    fc = SimpleNamespace(name="MemPalace_get_memory", args={"drawer_id": "drawer_88bb"})
    with patch("threading.Thread") as mock_thread:
        mock_thread.return_value.start = MagicMock()
        orch.handle_gemini_thought("Opening the primed inverter drawer.", [fc])

    assert orch._active_turn_priming["marked_used"] is True
    assert ts.get_priming_summary()["used_count"] == 1


# ============================================================================
# Fix 4(c): Dual-Channel Real API + Cache Telemetry, Migration, Budget & Subagent
# ============================================================================


def test_openrouter_tool_result_input_cache_telemetry_and_no_deliberation_double_count(monkeypatch, tmp_path):
    from core.base_cognitive_worker import TurnUsage

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path))

    with patch.object(SettingsManager, "get_env", return_value="sk-or-test-key"):
        worker = OpenRouterWorker(agent_id="or_4c_agent")
        worker.settings.set("core.openrouter.model", "anthropic/claude-sonnet-4")
        worker.settings.save()
        worker.start_session(system_instruction="Static prefix", clear_history=True)

        worker.history.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_or_tool_1",
                "type": "function",
                "function": {"name": "Terminal_read_file", "arguments": "{}"}
            }]
        })

        usage_chunk = MagicMock()
        usage_chunk.choices = [MagicMock()]
        usage_chunk.choices[0].delta = MagicMock(
            reasoning="Checking tool output.",
            reasoning_content=None,
            reasoning_details=None,
            content="Tool result summarized.",
            tool_calls=None,
        )
        usage_chunk.usage = SimpleNamespace(
            prompt_tokens=20000,
            completion_tokens=180,
            total_tokens=20180,
            prompt_tokens_details=SimpleNamespace(cached_tokens=15000, cache_write_tokens=1000),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=70),
        )
        worker.client.chat.completions.create = MagicMock(return_value=[usage_chunk])

        usages = []
        fatigues = []
        worker.usage_reported.connect(lambda u: usages.append(u))
        worker.tokens_consumed.connect(lambda t: fatigues.append(t))

        def synchronous_thread(target, args=(), kwargs=None, daemon=None):
            m = MagicMock()
            m.start = lambda: target(*args, **(kwargs or {}))
            return m

        with patch("threading.Thread", side_effect=synchronous_thread):
            worker.send_function_responses([("Terminal_read_file", {"result": "Z" * 4096})])

        assert len(usages) == 1
        u = usages[0]
        assert isinstance(u, TurnUsage)
        assert u.provider_id == "openrouter"
        assert u.model_id == "anthropic/claude-sonnet-4"
        assert u.prompt_tokens == 20000
        assert u.cached_read_tokens == 15000
        assert u.cache_write_tokens == 1000
        assert u.uncached_input_tokens == 4000
        assert u.output_tokens == 180
        assert u.thoughts_tokens == 70
        assert u.total_api_tokens == 20180
        # anthropic/claude-sonnet-4 (1h static TTL): 4000 + round(2.0*1000)=2000 + round(0.10*15000)=1500 + 180 = 7680
        assert u.effective_billed_tokens == 7680
        # 4KB tool output -> >= 1024 input + 180 output -> >= 1200 (NOT 180!)
        assert u.fatigue_delta_tokens >= 1200
        assert fatigues == [u.fatigue_delta_tokens]

        # run_ephemeral_deliberation must NOT double-count reasoning_tokens
        resp1 = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Audit brief."))],
            usage=SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=70,
                total_tokens=170,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=40),
            ),
        )
        worker.client.chat.completions.create = MagicMock(return_value=resp1)
        res1 = worker.run_ephemeral_deliberation("sys", "user")
        assert res1["tokens"] == 170  # NOT 210!

        resp2 = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Reasoned brief."))],
            usage=SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=0,
                total_tokens=0,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=40),
            ),
        )
        worker.client.chat.completions.create = MagicMock(return_value=resp2)
        res2 = worker.run_ephemeral_deliberation("sys", "user")
        assert res2["tokens"] == 140


def test_telemetry_store_idempotent_token_migration_real_budget_and_cache_hit_ratio(tmp_path):
    import sqlite3
    from core.interoception import compute_household_budget_dimension

    db_path = str(tmp_path / "legacy_telemetry.db")
    now = 1_760_000_000.0

    # 1. Seed a legacy v0.4.0 token_consumption table lacking all 8 new columns
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE telemetry_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE token_consumption (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            day_utc TEXT NOT NULL,
            week_utc TEXT NOT NULL,
            tokens INTEGER NOT NULL,
            turn_kind TEXT NOT NULL DEFAULT 'user',
            provider_id TEXT NOT NULL DEFAULT '',
            low_token_mode INTEGER NOT NULL DEFAULT 0
        );
        """
    )
    conn.execute(
        "INSERT INTO token_consumption(ts, day_utc, week_utc, tokens, turn_kind, provider_id, low_token_mode) "
        "VALUES (?, '2025-10-09', '2025-W41', 5000, 'user', 'gemini', 0)",
        (now - 300,),
    )
    conn.commit()
    conn.close()

    # 2. Initialize TelemetryStore twice -> idempotent ALTER TABLE migration
    ts1 = TelemetryStore(agent_id="mig_agent", db_path=db_path)
    ts2 = TelemetryStore(agent_id="mig_agent", db_path=db_path)

    conn = sqlite3.connect(db_path)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(token_consumption)").fetchall()}
    conn.close()
    for expected_col in (
        "prompt_tokens",
        "cached_read_tokens",
        "cache_write_tokens",
        "output_tokens",
        "thoughts_tokens",
        "total_api_tokens",
        "effective_billed_tokens",
        "model_id",
    ):
        assert expected_col in cols

    # 3. Record rich API row (marginal fatigue=3410, real effective_billed=9200, total_api=25400)
    ts2.record_token_consumption(
        tokens=3410,
        turn_kind="user",
        provider_id="gemini",
        prompt_tokens=22000,
        cached_read_tokens=18000,
        cache_write_tokens=0,
        output_tokens=400,
        thoughts_tokens=3000,
        total_api_tokens=25400,
        effective_billed_tokens=9200,
        model_id="gemini-4-neon",
        ts=now - 120,
    )
    # Also record a row with effective_billed_tokens=0, total_api_tokens=20000 -> fallback to total_api_tokens
    ts2.record_token_consumption(
        tokens=1000,
        turn_kind="pulse",
        provider_id="chatgpt",
        prompt_tokens=18000,
        cached_read_tokens=0,
        output_tokens=2000,
        total_api_tokens=20000,
        effective_billed_tokens=0,
        model_id="gpt-6-astra",
        ts=now - 60,
    )

    # 4. Household Budget rolling 24h/7d uses COALESCE(NULLIF(effective_billed_tokens,0), NULLIF(total_api_tokens,0), tokens)
    rolling = ts2.get_rolling_token_usage(now_ts=now)
    # 5000 (legacy) + 9200 (effective_billed) + 20000 (total_api fallback) = 34200
    assert rolling["rolling_24h_tokens"] == 34200
    assert rolling["rolling_7d_tokens"] == 34200

    # With a 40,000 daily cap: real spend 34,200 / 40,000 = 85.5% -> conserve!
    # (Whereas marginal delta 5000+3410+1000 = 9410 would have falsely reported 23.5% nominal!)
    budget = compute_household_budget_dimension(
        token_usage=rolling,
        rolling_daily_token_cap=40000,
        rolling_weekly_token_cap=0,
    )
    assert budget["posture"] == "conserve"

    # 5. Summary & format_diagnostic_report expose cache_hit_ratio and real breakdown
    tok_summary = ts2.get_token_telemetry_summary(days=7, now_ts=now)
    # 18000 cached / (22000 + 18000) prompt = 0.45
    assert tok_summary["prompt_tokens"] == 40000
    assert tok_summary["cached_read_tokens"] == 18000
    assert tok_summary["thoughts_tokens"] == 3000
    assert tok_summary["cache_hit_ratio"] == 0.45

    report = ts2.format_diagnostic_report(days=7, now_ts=now)
    assert "api_total=45400" in report
    assert "effective_billed=9200" in report
    assert "cached_read=18000" in report
    assert "thoughts=3000" in report
    assert "cache_hit_ratio=0.450 (45.0%)" in report
    assert "mig_agent" not in report


def test_orchestrator_dual_channel_no_double_recording_and_teardown_disconnect(monkeypatch, tmp_path):
    import sqlite3
    from core.base_cognitive_worker import TurnUsage
    from core.claude_worker import ClaudeWorker
    import core.claude_worker as cw_mod

    if cw_mod.anthropic is None:
        monkeypatch.setattr(cw_mod, "anthropic", MagicMock())
    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))

    sm = SettingsManager(agent_id="dual_ch_agent")
    sm.set("core.api-provider", "claude")
    sm.save()
    sm.set_env("CLAUDE_API_KEY", "sk-ant-dual-test")

    db_path = str(tmp_path / "telemetry.db")
    ts = TelemetryStore(agent_id="dual_ch_agent", db_path=db_path)

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = "dual_ch_agent"
    orch.settings_manager = sm
    orch.telemetry_store = ts
    orch.cognitive_worker = None
    orch.gemini_worker = None
    orch.session_fatigue_tokens = 0
    orch.current_task_weight = 0
    orch._is_sleep_cycle = False
    orch._is_user_interaction = True
    orch.cerebrum = MagicMock()
    orch.cerebrum.get_all_tool_declarations.return_value = []
    orch.system_prompt = "System prompt"
    orch._write_somatic_state = MagicMock()
    orch.save_session_state = MagicMock()
    orch.handle_gemini_thought = MagicMock()
    orch.handle_gemini_error = MagicMock()
    orch._on_worker_substrate_changed = MagicMock()

    orch.init_worker()
    worker = orch.cognitive_worker
    assert isinstance(worker, ClaudeWorker)

    # Emit TurnUsage through worker._emit_turn_usage -> fires BOTH usage_reported and tokens_consumed!
    sample_usage = TurnUsage(
        provider_id="claude",
        model_id="claude-fable-5-1",
        prompt_tokens=20000,
        uncached_input_tokens=2000,
        cached_read_tokens=17000,
        cache_write_tokens=1000,
        output_tokens=300,
        thoughts_tokens=0,
        total_api_tokens=20300,
        effective_billed_tokens=5250,
        fatigue_delta_tokens=450,
        estimated=False,
    )
    worker._emit_turn_usage(sample_usage)

    # Must have EXACTLY 1 row in token_consumption (ZERO double-recording!)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM token_consumption").fetchall()
    conn.close()
    assert len(rows) == 1
    assert rows[0]["tokens"] == 450
    assert rows[0]["prompt_tokens"] == 20000
    assert rows[0]["cached_read_tokens"] == 17000
    assert rows[0]["cache_write_tokens"] == 1000
    assert rows[0]["effective_billed_tokens"] == 5250
    assert rows[0]["model_id"] == "claude-fable-5-1"

    # Session fatigue stays strictly marginal delta (450, NOT 20300 or 5250!)
    assert orch.session_fatigue_tokens == 450

    # Fallback direct add_fatigue (e.g. Council or legacy worker without usage_reported) still writes 1 row
    orch.add_fatigue(600)
    assert orch.session_fatigue_tokens == 1050
    conn = sqlite3.connect(db_path)
    count_after_direct = conn.execute("SELECT COUNT(*) FROM token_consumption").fetchone()[0]
    conn.close()
    assert count_after_direct == 2

    # Teardown must cleanly disconnect BOTH usage_reported and tokens_consumed
    orch._teardown_worker()
    worker._emit_turn_usage(sample_usage)
    assert orch.session_fatigue_tokens == 1050
    conn = sqlite3.connect(db_path)
    count_after_teardown = conn.execute("SELECT COUNT(*) FROM token_consumption").fetchone()[0]
    conn.close()
    assert count_after_teardown == 2


def test_subagent_worker_reports_real_usage_to_parent_telemetry_store_fail_soft(monkeypatch, tmp_path):
    import sqlite3
    from core.base_cognitive_worker import TurnUsage
    from core.subagent_worker import SubagentWorker

    monkeypatch.setattr("config.paths.get_base_dir_for", lambda aid: str(tmp_path / (aid or "default")))

    db_path = str(tmp_path / "parent_telemetry.db")
    ts = TelemetryStore(agent_id="parent_agent", db_path=db_path)
    parent_orch = SimpleNamespace(
        agent_id="parent_agent",
        cerebrum=SimpleNamespace(tools={}),
        telemetry_store=ts,
        session_fatigue_tokens=100,
    )

    with patch.object(SettingsManager, "get_env", return_value="test_gemini_key"):
        with patch("google.genai.Client"):
            sub = SubagentWorker(subagent_id="sub_4c", orchestrator=parent_orch)
            sub.available = True

            chunk = MagicMock()
            chunk.parts = [MagicMock(text="Background research complete.")]
            chunk.function_calls = []
            chunk.usage_metadata = SimpleNamespace(
                prompt_token_count=6000,
                cached_content_token_count=4000,
                candidates_token_count=300,
                thoughts_token_count=500,
                total_token_count=6800,
            )
            mock_chat = MagicMock()
            mock_chat._curated_history = []
            mock_chat.send_message_stream.return_value = [chunk]
            sub.thinker_chat = mock_chat

            reported = []
            thoughts = []
            sub.usage_reported.connect(lambda u: reported.append(u))
            sub.thought_received.connect(lambda txt, fcs: thoughts.append(txt))

            sub._process_thought_locked(["Summarize findings"])

            assert len(thoughts) == 1
            assert len(reported) == 1
            u = reported[0]
            assert isinstance(u, TurnUsage)
            assert u.provider_id == "gemini"
            assert u.prompt_tokens == 6000
            assert u.cached_read_tokens == 4000
            assert u.output_tokens == 300
            assert u.thoughts_tokens == 500
            # 2000 + round(0.10*4000)=400 + 300 + 500 = 3200
            assert u.effective_billed_tokens == 3200

            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM token_consumption").fetchall()
            conn.close()
            assert len(rows) == 1
            assert rows[0]["turn_kind"] == "subagent"
            assert rows[0]["effective_billed_tokens"] == 3200
            assert rows[0]["thoughts_tokens"] == 500
            # Household Budget rolling totals include subagent real spend
            assert ts.get_rolling_token_usage()["rolling_24h_tokens"] == 3200
            # Parent somatic fatigue untouched
            assert parent_orch.session_fatigue_tokens == 100

            # Fail-soft when parent telemetry_store raises an error
            broken_ts = MagicMock()
            broken_ts.record_token_consumption.side_effect = RuntimeError("DB locked")
            parent_orch.telemetry_store = broken_ts
            sub._process_thought_locked(["Second pass despite broken store"])
            assert len(thoughts) == 2


