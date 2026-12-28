"""Headless unit & contract tests for:
- `BaseCognitiveWorker`, `SubstrateSnapshot.from_dict`, `TurnUsage.to_dict`
- `run_ephemeral_deliberation()` across ALL 5 Pillar 1 cognitive workers
  (Gemini, Claude, ChatGPT, DeepSeek, OpenRouter) + HTTP 429 vs 400 gating
- `OpenRouterWorker.fetch_available_image_models()` & `fetch_available_models()`
- `SubagentWorker` real `send_prompt` / `send_function_response` / reconciliation loop
"""

from __future__ import annotations

import io
import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from core.base_cognitive_worker import (
    BaseCognitiveWorker,
    SubstrateSnapshot,
    TurnUsage,
    compute_effective_billed_tokens,
)
from core.settings_manager import SettingsManager
from core.subagent_worker import SubagentWorker
from core.telemetry_store import TelemetryStore
from engrams.workers.chatgpt_worker.engram.worker import (
    ChatGptWorker,
    _is_quota_error as chatgpt_is_quota_error,
)
from engrams.workers.claude_worker.engram.worker import (
    ClaudeWorker,
    _is_fallback_eligible_error as claude_is_quota_error,
)
from engrams.workers.deepseek_worker.engram.worker import (
    DeepSeekWorker,
    _is_quota_error as deepseek_is_quota_error,
)
from engrams.workers.gemini_worker.engram.worker import GeminiWorker
from engrams.workers.openrouter_worker.engram.worker import (
    OpenRouterWorker,
    _is_quota_error as openrouter_is_quota_error,
)


# ---------------------------------------------------------------------------
# 1. BaseCognitiveWorker, TurnUsage & SubstrateSnapshot contracts
# ---------------------------------------------------------------------------

class _MinimalDummyWorker(BaseCognitiveWorker):
    provider_id = "dummy"

    def __init__(self, settings=None):
        self.settings = settings
        self.current_model = "dummy-v1"
        self._init_base_cognitive_state()

    def start_session(self, system_instruction: str, tools: list, clear_history: bool = True):
        pass

    def stop_session(self):
        pass

    def abort(self):
        pass

    def send_prompt(self, text: str, media_paths: list = None):
        pass

    def send_function_responses(self, responses: list):
        pass

    def get_session_history(self) -> list:
        return []

    def set_session_history(self, messages: list):
        pass

    def get_substrate_info(self) -> SubstrateSnapshot:
        return SubstrateSnapshot(
            provider_id="dummy",
            model_id="dummy-v1",
            light_model_id="dummy-lite",
            thinking_level="low",
            low_token_mode=False,
            light_fallback_active=self._light_fallback_active,
            fallback_reason=self._fallback_reason,
        )

    @classmethod
    def fetch_available_models(cls, api_key: str = None) -> list:
        return ["dummy-v1"]


def test_turn_usage_and_substrate_snapshot_serialization_roundtrip():
    u = TurnUsage(
        provider_id="  Gemini ",
        model_id=" gemini-3.8-flash ",
        prompt_tokens=1000,
        uncached_input_tokens=400,
        cached_read_tokens=600,
        cache_write_tokens=100,
        output_tokens=200,
        thoughts_tokens=50,
        total_api_tokens=1250,
        effective_billed_tokens=compute_effective_billed_tokens(
            uncached_input_tokens=400,
            cached_read_tokens=600,
            cache_write_tokens=100,
            output_tokens=200,
            additive_thoughts_tokens=50,
        ),
        fatigue_delta_tokens=-5,  # clamped to 0 in to_dict
        estimated=False,
    )
    d = u.to_dict()
    assert d["provider_id"] == "gemini"
    assert d["model_id"] == "gemini-3.8-flash"
    assert d["fatigue_delta_tokens"] == 0
    assert d["effective_billed_tokens"] == 400 + 125 + 60 + 200 + 50

    snap = SubstrateSnapshot(
        provider_id="openrouter",
        model_id="anthropic/claude-sonnet-4",
        light_model_id="openai/gpt-4o-mini",
        thinking_level="medium",
        low_token_mode=True,
        light_fallback_active=True,
        fallback_reason="http_429_quota",
        modalities_supported=frozenset({"text", "image", "audio"}),
        context_limit_tokens=200000,
    )
    as_dict = snap.to_dict()
    assert as_dict["is_light_fallback"] is True
    assert as_dict["supported_modalities"] == ["audio", "image", "text"]

    restored = SubstrateSnapshot.from_dict(as_dict)
    assert restored == snap

    # Legacy/variant keys: string modality, modalities_supported, light_fallback_active
    from_str = SubstrateSnapshot.from_dict(
        {
            "provider_id": "CLAUDE",
            "model_id": "claude-sonnet",
            "modalities_supported": "image",
            "light_fallback_active": True,
        }
    )
    assert from_str.provider_id == "claude"
    assert from_str.supported_modalities == ("image",)
    assert from_str.is_light_fallback is True
    assert from_str.context_limit_tokens == 131072


def test_base_cognitive_worker_default_ephemeral_and_perception_helpers():
    w = _MinimalDummyWorker()

    # Default run_ephemeral_deliberation stub returns structured error dict
    res = w.run_ephemeral_deliberation("sys", "usr", model_override="dummy-x")
    assert res["text"] == ""
    assert res["tokens"] == 0
    assert res["model"] == "dummy-x"
    assert "not available" in res["error"]

    # Media byte estimation across dict and Gemini part formats
    assert w._estimate_media_part_bytes({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}) > 10
    assert w._estimate_media_part_bytes({"type": "input_audio", "input_audio": {"data": "BBBBBB"}}) == 6
    assert w._estimate_media_part_bytes({"type": "file", "file": {"file_data": "CCCCCC"}}) == 6
    assert w._estimate_media_part_bytes({"type": "image", "source": {"data": "DDDD"}}) == 4
    assert w._estimate_media_part_bytes({"type": "other", "foo": "bar"}) > 0
    assert w._estimate_media_part_bytes(SimpleNamespace(inline_data=SimpleNamespace(data=b"12345"))) == 5
    assert w._estimate_media_part_bytes(SimpleNamespace(inline_data=SimpleNamespace(data="1234"))) == 4
    assert w._estimate_media_part_bytes(SimpleNamespace(file_data=SimpleNamespace(file_uri="files/abc"))) == 9

    # Culling and cache-miss counters drain cleanly
    w.record_media_culling(2, ["image", "audio"], dropped_bytes=512)
    cull = w.consume_media_culling()
    assert cull == {"count": 2, "types": ["audio", "image"], "dropped_bytes": 512}
    assert w.consume_media_culling()["count"] == 0

    # History media culling appends qualifier to both str and list user messages
    hist_str = [{"role": "user", "content": "Hello"}]
    w._notify_history_media_culled(hist_str, 1, ["image"], dropped_bytes=100)
    assert "Perceptual Fidelity" in hist_str[0]["content"] or "culled" in hist_str[0]["content"].lower()

    hist_list = [{"role": "user", "content": [{"type": "text", "text": "Look"}]}]
    w._notify_history_media_culled(hist_list, 1, ["audio"], dropped_bytes=200)
    assert len(hist_list[0]["content"]) >= 2

    # _emit_turn_usage records cache-miss tokens when effort override is active & cached_read == 0
    emitted_usage = []
    emitted_tokens = []
    w.usage_reported.connect(emitted_usage.append)
    w.tokens_consumed.connect(emitted_tokens.append)
    w._emit_turn_usage(
        TurnUsage(
            provider_id="dummy",
            model_id="dummy-v1",
            uncached_input_tokens=800,
            cached_read_tokens=0,
            fatigue_delta_tokens=900,
        ),
        effort_override_active=True,
    )
    assert len(emitted_usage) == 1
    assert emitted_tokens == [900]
    assert w.consume_cache_miss_tokens() == 800
    assert w.consume_cache_miss_tokens() == 0

    # Runtime substrate fallback emits substrate_changed signal
    subs = []
    w.substrate_changed.connect(subs.append)
    w._emit_runtime_substrate_fallback("http_429_quota")
    assert len(subs) == 1
    assert subs[0].is_light_fallback is True
    assert subs[0].fallback_reason == "http_429_quota"


# ---------------------------------------------------------------------------
# 2. Ephemeral Deliberation Across ALL 5 Cognitive Workers + 429 vs 400
# ---------------------------------------------------------------------------

def _make_fake_gemini_worker(isolated_agent_env) -> GeminiWorker:
    sm = SettingsManager(agent_id=isolated_agent_env["agent_id"])
    sm.set("core.gemini.model", "gemini-3.8-flash")
    sm.set("core.gemini.light-model", "gemini-3.5-flash-lite")
    sm.set_env("GEMINI_API_KEY", "fake-gemini-key")
    with patch("engrams.workers.gemini_worker.engram.worker.genai.Client") as mock_cli:
        mock_cli.return_value = MagicMock()
        w = GeminiWorker(agent_id=isolated_agent_env["agent_id"])
    return w


def test_gemini_run_ephemeral_deliberation_all_paths(isolated_agent_env):
    w = _make_fake_gemini_worker(isolated_agent_env)

    # 1. Happy path: filters thought=True parts, extracts exact usage_metadata, passes no tools
    thought_part = SimpleNamespace(thought=True, text="hidden chain of thought")
    vis_part = SimpleNamespace(thought=False, text="Concrete falsifier analysis.")
    resp = SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[thought_part, vis_part]))],
        usage_metadata=SimpleNamespace(
            prompt_token_count=120,
            candidates_token_count=45,
            thoughts_token_count=30,
            total_token_count=195,
        ),
    )
    w.client.models.generate_content.return_value = resp
    res = w.run_ephemeral_deliberation("Be critical.", "Audit claim X.", max_tokens=500, timeout_s=12.0)
    assert res["error"] == ""
    assert res["text"] == "Concrete falsifier analysis."
    assert res["prompt_tokens"] == 120
    assert res["completion_tokens"] == 45
    assert res["reasoning_tokens"] == 30
    assert res["tokens"] == 195
    assert res["provider"] == "gemini"
    assert res["substrate_snapshot"]["provider_id"] == "gemini"
    cfg_passed = w.client.models.generate_content.call_args.kwargs["config"]
    assert getattr(cfg_passed, "tools", None) in (None, [])

    # 2. ThinkingConfig unsupported -> retries cleanly without thinking_config & falls back to response.text
    fallback_resp = SimpleNamespace(candidates=[], text="Plain text reply", usage_metadata=None)
    w.client.models.generate_content.side_effect = [
        RuntimeError("400 thinking budget not supported"),
        fallback_resp,
    ]
    res2 = w.run_ephemeral_deliberation("sys", "usr", model_override="gemini-custom")
    assert res2["error"] == ""
    assert res2["text"] == "Plain text reply"
    assert res2["model"] == "gemini-custom"
    assert res2["tokens"] >= 1
    assert w.client.models.generate_content.call_count == 3

    # 3. Pre-set cancel_event -> immediate abort without API call
    cancel = threading.Event()
    cancel.set()
    w.client.models.generate_content.reset_mock()
    res_abort = w.run_ephemeral_deliberation("sys", "usr", cancel_event=cancel)
    assert res_abort["error"] == "aborted"
    assert w.client.models.generate_content.call_count == 0

    # 4. Post-call cancel_event set during generation -> error="aborted"
    cancel2 = threading.Event()
    def _set_cancel(**kwargs):
        cancel2.set()
        return fallback_resp
    w.client.models.generate_content.side_effect = _set_cancel
    res_post_abort = w.run_ephemeral_deliberation("sys", "usr", cancel_event=cancel2)
    assert res_post_abort["error"] == "aborted"

    # 5. HTTP 429 & HTTP 400 errors return structured error without silently mutating active model
    for err_msg in ("429 RESOURCE_EXHAUSTED", "400 INVALID_ARGUMENT"):
        w.client.models.generate_content.side_effect = RuntimeError(err_msg)
        r_err = w.run_ephemeral_deliberation("sys", "usr")
        assert err_msg in r_err["error"]
        assert w._light_fallback_active is False

    # 6. Unavailable client
    w.available = False
    w.last_error = "No key"
    r_unavail = w.run_ephemeral_deliberation("sys", "usr")
    assert "No key" in r_unavail["error"]

    # 7. fetch_available_models (empty key raises ValueError; valid key filters generateContent)
    with pytest.raises(ValueError):
        GeminiWorker.fetch_available_models("")
    with patch("google.genai.Client") as m_client:
        m_client.return_value.models.list.return_value = [
            SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
            SimpleNamespace(name="models/embedding-001", supported_actions=["embedContent"]),
            SimpleNamespace(name="models/gemini-2.5-pro", supported_actions=["generateContent"]),
        ]
        models = GeminiWorker.fetch_available_models("key-123")
        assert models == ["gemini-2.5-pro", "gemini-3.8-flash"]


def test_gemini_ephemeral_deliberation_thinking_level_and_max_tokens_starvation(isolated_agent_env):
    """Regression for v0.4.1 dogfooding Finding #1: Gemini 3/4 uses LOW thinking_level + headroom and flags MAX_TOKENS starvation."""
    from google.genai import types

    w = _make_fake_gemini_worker(isolated_agent_env)

    # 1. Gemini 4 model uses ThinkingLevel.LOW and >= 4096 max_output_tokens
    ok_resp = SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason="STOP", content=SimpleNamespace(parts=[SimpleNamespace(thought=False, text="Sharp objection.")]))],
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=25, thoughts_token_count=80, total_token_count=205),
    )
    w.client.models.generate_content.return_value = ok_resp
    res = w.run_ephemeral_deliberation("Be strict.", "Audit.", model_override="gemini-4-neon", max_tokens=1200)
    assert res["error"] == ""
    assert res["text"] == "Sharp objection."
    cfg_passed = w.client.models.generate_content.call_args.kwargs["config"]
    assert cfg_passed.max_output_tokens >= 4096
    assert cfg_passed.thinking_config.thinking_level == types.ThinkingLevel.LOW

    # 2. Empty visible text + finish_reason MAX_TOKENS surfaces explicit budget-exhaustion error (never silent empty brief)
    starved_resp = SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason="FinishReason.MAX_TOKENS", content=SimpleNamespace(parts=[SimpleNamespace(thought=True, text="long thoughts")]))],
        text="",
        usage_metadata=SimpleNamespace(prompt_token_count=900, candidates_token_count=0, thoughts_token_count=2200, total_token_count=3100),
    )
    w.client.models.generate_content.return_value = starved_resp
    res_starved = w.run_ephemeral_deliberation("Be strict.", "Audit.", model_override="gemini-4-neon", max_tokens=1200)
    assert res_starved["text"] == ""
    assert "Output budget exhausted" in res_starved["error"]
    assert "reasoning_tokens=2200" in res_starved["error"]

    # 3. Retry after thinking config error raises max_output_tokens headroom to >= 8192
    w.client.models.generate_content.side_effect = [
        RuntimeError("400 thinking_level unsupported"),
        ok_resp,
    ]
    res_fb = w.run_ephemeral_deliberation("Be strict.", "Audit.", model_override="gemini-4-neon", max_tokens=1200)
    assert res_fb["error"] == ""
    retry_cfg = w.client.models.generate_content.call_args.kwargs["config"]
    assert retry_cfg.max_output_tokens >= 8192


def test_claude_run_ephemeral_deliberation_and_quota_gate(isolated_agent_env):
    sm = SettingsManager(agent_id=isolated_agent_env["agent_id"])
    sm.set("core.claude.model", "claude-fable-5-1")
    sm.set("core.claude.light-model", "claude-haiku-4-5")
    sm.set_env("CLAUDE_API_KEY", "fake-claude-key")

    with patch("engrams.workers.claude_worker.engram.worker.anthropic.Anthropic") as mock_anth:
        mock_anth.return_value = MagicMock()
        w = ClaudeWorker(agent_id=isolated_agent_env["agent_id"])

    # 1. Happy path: extracts text blocks + usage, passes timeout, zero tools
    w.history = [{"role": "user", "content": "existing"}]
    w.client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(text="Point A"), SimpleNamespace(text="Point B")],
        usage=SimpleNamespace(input_tokens=80, output_tokens=40, thinking_tokens=10),
    )
    res = w.run_ephemeral_deliberation("sys", "usr", max_tokens=400, timeout_s=15.0)
    assert res["error"] == ""
    assert res["text"] == "Point A\nPoint B"
    assert res["prompt_tokens"] == 80
    assert res["completion_tokens"] == 40
    assert res["reasoning_tokens"] == 10
    assert res["tokens"] == 130
    assert len(w.history) == 1  # zero state mutation
    call_kw = w.client.messages.create.call_args.kwargs
    assert "tools" not in call_kw
    assert call_kw["timeout"] == pytest.approx(15.0)

    # 2. Pre-set cancel_event -> abort without API call
    cancel = threading.Event()
    cancel.set()
    w.client.messages.create.reset_mock()
    assert w.run_ephemeral_deliberation("sys", "usr", cancel_event=cancel)["error"] == "aborted"
    assert w.client.messages.create.call_count == 0

    # 3. API errors (timeout, 429, 400) -> structured error
    for exc in (TimeoutError("timed out"), RuntimeError("429 rate_limit"), RuntimeError("400 bad request")):
        w.client.messages.create.side_effect = exc
        r = w.run_ephemeral_deliberation("sys", "usr")
        assert r["error"]
    w.client.messages.create.side_effect = None

    # 4. Unavailable client
    w.available = False
    assert "not available" in w.run_ephemeral_deliberation("sys", "usr")["error"]

    # 5. Quota error classifier: 429/529 fallback vs 400 non-fallback
    err_429 = RuntimeError("rate limit")
    err_429.status_code = 429
    err_529 = RuntimeError("overloaded")
    err_529.status_code = 529
    err_400 = RuntimeError("invalid_request_error")
    err_400.status_code = 400
    assert claude_is_quota_error(err_429) is True
    assert claude_is_quota_error(err_529) is True
    assert claude_is_quota_error(err_400) is False

    # 6. reformulate_query & fetch_available_models
    w.available = True
    w.client.messages.create.return_value = SimpleNamespace(content=[SimpleNamespace(text="Rewritten query")])
    assert w.reformulate_query("it?", [("User", "Tell me about Mars")]) == "Rewritten query"
    with pytest.raises(ValueError):
        ClaudeWorker.fetch_available_models("")
    with patch("anthropic.Anthropic") as m_a:
        m_a.return_value.models.list.return_value = SimpleNamespace(
            data=[SimpleNamespace(id="claude-sonnet-4-5"), SimpleNamespace(id="claude-haiku-4-5")]
        )
        assert ClaudeWorker.fetch_available_models("k") == ["claude-haiku-4-5", "claude-sonnet-4-5"]


@pytest.mark.parametrize(
    "worker_cls,env_key,model_key,quota_fn,provider_id",
    [
        (ChatGptWorker, "OPENAI_API_KEY", "core.chatgpt.model", chatgpt_is_quota_error, "chatgpt"),
        (DeepSeekWorker, "DEEPSEEK_API_KEY", "core.deepseek.model", deepseek_is_quota_error, "deepseek"),
    ],
    ids=["chatgpt", "deepseek"],
)
def test_openai_compatible_workers_ephemeral_deliberation(
    isolated_agent_env, worker_cls, env_key, model_key, quota_fn, provider_id
):
    sm = SettingsManager(agent_id=isolated_agent_env["agent_id"])
    sm.set(model_key, f"{provider_id}-primary")
    sm.set_env(env_key, "fake-key")

    with patch("openai.OpenAI") as mock_oai:
        mock_oai.return_value = MagicMock()
        w = worker_cls(agent_id=isolated_agent_env["agent_id"])

    # 1. Object usage with nested completion_tokens_details.reasoning_tokens
    w.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Deliberation insight"))],
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=60,
            total_tokens=160,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=20),
        ),
    )
    res = w.run_ephemeral_deliberation("sys", "usr", timeout_s=11.0)
    assert res["error"] == ""
    assert res["text"] == "Deliberation insight"
    assert res["prompt_tokens"] == 100
    assert res["completion_tokens"] == 60
    assert res["reasoning_tokens"] == 20
    assert res["tokens"] == 160
    assert res["provider"] == provider_id
    call_kw = w.client.chat.completions.create.call_args.kwargs
    assert "tools" not in call_kw
    assert call_kw["timeout"] == pytest.approx(11.0)

    # 2. Dict usage branch + zero-usage estimation fallback
    w.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Dict usage reply"))],
        usage={
            "prompt_tokens": 50,
            "completion_tokens": 0,
            "completion_tokens_details": {"reasoning_tokens": 15},
        },
    )
    res_dict = w.run_ephemeral_deliberation("sys", "usr")
    assert res_dict["reasoning_tokens"] == 15
    assert res_dict["tokens"] == 65

    w.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="No usage reply"))],
        usage=None,
    )
    res_est = w.run_ephemeral_deliberation("sys", "usr")
    assert res_est["tokens"] >= 1

    # 3. Abort & error paths
    cancel = threading.Event()
    cancel.set()
    assert w.run_ephemeral_deliberation("sys", "usr", cancel_event=cancel)["error"] == "aborted"

    w.client.chat.completions.create.side_effect = TimeoutError("read timeout")
    assert "TimeoutError" in w.run_ephemeral_deliberation("sys", "usr")["error"]
    w.client.chat.completions.create.side_effect = None

    w.available = False
    assert "not available" in w.run_ephemeral_deliberation("sys", "usr")["error"]

    # 4. HTTP 429/402 vs 400 non-fallback gate
    e429 = RuntimeError("429 too many requests")
    e429.status_code = 429
    e400 = RuntimeError("400 bad request")
    e400.status_code = 400
    assert quota_fn(e429) is True
    assert quota_fn(e400) is False


def test_openrouter_ephemeral_deliberation_and_image_catalog(isolated_agent_env):
    sm = SettingsManager(agent_id=isolated_agent_env["agent_id"])
    sm.set("core.openrouter.model", "openai/gpt-4o")
    sm.set("core.openrouter.light-model", "openai/gpt-4o-mini")
    sm.set_env("OPENROUTER_API_KEY", "fake-or-key")

    with patch("openai.OpenAI") as mock_oai:
        mock_oai.return_value = MagicMock()
        w = OpenRouterWorker(agent_id=isolated_agent_env["agent_id"])

    # 1. Happy path + retry when extra_body rejected (TypeError & reasoning error)
    ok_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="OR critique"))],
        usage=SimpleNamespace(
            prompt_tokens=90,
            completion_tokens=30,
            total_tokens=120,
            completion_tokens_details={"reasoning_tokens": 12},
        ),
    )
    w.client.chat.completions.create.side_effect = [TypeError("unexpected extra_body"), ok_resp]
    res = w.run_ephemeral_deliberation("sys", "usr", timeout_s=9.0)
    assert res["error"] == ""
    assert res["text"] == "OR critique"
    assert res["reasoning_tokens"] == 12
    assert res["tokens"] == 120

    # Reasoning-only fallback when message.content is empty + retry on reasoning API error
    reason_only_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", reasoning="Fallback reasoning text"))],
        usage={"prompt_tokens": 40, "completion_tokens": 0, "reasoning_tokens": 25},
    )
    w.client.chat.completions.create.side_effect = [RuntimeError("reasoning param unsupported"), reason_only_resp]
    res_r = w.run_ephemeral_deliberation("sys", "usr")
    assert res_r["text"] == "Fallback reasoning text"
    assert res_r["tokens"] == 65

    # Abort before and after call + error handling + unavailable
    cancel = threading.Event()
    cancel.set()
    assert w.run_ephemeral_deliberation("sys", "usr", cancel_event=cancel)["error"] == "aborted"

    cancel2 = threading.Event()
    def _cb(**kw):
        cancel2.set()
        return ok_resp
    w.client.chat.completions.create.side_effect = _cb
    assert w.run_ephemeral_deliberation("sys", "usr", cancel_event=cancel2)["error"] == "aborted"

    w.client.chat.completions.create.side_effect = RuntimeError("400 bad schema")
    assert "400 bad schema" in w.run_ephemeral_deliberation("sys", "usr")["error"]
    w.client.chat.completions.create.side_effect = None

    w.available = False
    assert "not available" in w.run_ephemeral_deliberation("sys", "usr")["error"]

    # Quota gate: 429/402 True vs 400 False
    e429 = RuntimeError("429")
    e429.status_code = 429
    e400 = RuntimeError("400")
    e400.status_code = 400
    assert openrouter_is_quota_error(e429) is True
    assert openrouter_is_quota_error(e400) is False

    # fetch_available_image_models filters output_modalities == image & passes auth header
    payload = {
        "data": [
            {"id": "google/imagen-4", "architecture": {"output_modalities": ["image"]}},
            {"id": "openai/text-only", "architecture": {"output_modalities": ["text"]}},
            {"id": "black-forest/flux-pro", "architecture": {"output_modalities": ["image", "text"]}},
            {"id": "google/imagen-4", "architecture": {"output_modalities": ["image"]}},
            {"not_id": "ignored"},
        ]
    }
    captured_reqs = []

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def _fake_urlopen(req, timeout=15):
        captured_reqs.append(req)
        return _FakeResp(json.dumps(payload).encode("utf-8"))

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        imgs = OpenRouterWorker.fetch_available_image_models(api_key="sk-or-test")
    assert imgs == ["black-forest/flux-pro", "google/imagen-4"]
    assert captured_reqs[0].get_header("Authorization") == "Bearer sk-or-test"


# ---------------------------------------------------------------------------
# 3. SubagentWorker Real send_prompt / send_function_response Loop
# ---------------------------------------------------------------------------

def _make_subagent_orchestrator(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.gemini.model", "gemini-3.8-flash")
    sm.set("core.gemini.light-model", "gemini-3.5-flash-lite")
    sm.set_env("GEMINI_API_KEY", "fake-sub-key")

    ts = TelemetryStore(agent_id)

    allowed_tool = MagicMock()
    allowed_tool.get_tool_declarations.return_value = [
        {"name": "Browser_search", "description": "Search", "parameters": None},
        {"name": "Browser_view_page", "description": "View", "parameters": None},
        {"name": "Browser_navigate", "description": "Navigate", "parameters": None},
        {"name": "Browser_click", "description": "Click", "parameters": None},
    ]
    blocked_tool = MagicMock()
    blocked_tool.get_tool_declarations.return_value = [
        {"name": "Terminal_run", "description": "Exec", "parameters": None}
    ]
    cerebrum = SimpleNamespace(tools={"Browser": allowed_tool, "Terminal": blocked_tool})
    return SimpleNamespace(agent_id=agent_id, cerebrum=cerebrum, telemetry_store=ts), sm, ts


def test_subagent_worker_unavailable_and_standard_tier_init(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    orch = SimpleNamespace(agent_id=agent_id, cerebrum=None, telemetry_store=None)

    # Missing GEMINI_API_KEY -> unavailable & send_prompt emits error_occurred
    sw = SubagentWorker("sub-no-key", orch, model_tier="standard")
    assert sw.available is False
    errors = []
    sw.error_occurred.connect(errors.append)
    sw.send_prompt("Do something")
    assert errors == ["Subagent session not available."]
    # send_function_responses is safe no-op when unavailable
    sw.send_function_responses([("Browser_search", {"result": "ok"})])


def test_subagent_worker_real_prompt_tool_response_reconciliation_and_telemetry(isolated_agent_env):
    orch, sm, ts = _make_subagent_orchestrator(isolated_agent_env)

    fake_chat = MagicMock()
    fake_chat._curated_history = []

    with patch("core.subagent_worker.genai.Client") as mock_cli:
        mock_cli.return_value.chats.create.return_value = fake_chat
        sw = SubagentWorker("sub-1", orch, model_tier="light")

    assert sw.available is True
    assert sw.current_model == "gemini-3.5-flash-lite"

    # Verify only allowed lightweight Browser commands (never Browser_navigate/Browser_click or Terminal) were registered in thinker_config
    declared_names = [
        fd.name
        for tool in (sw.thinker_config.tools or [])
        for fd in (tool.function_declarations or [])
    ]
    assert "Browser_search" in declared_names
    assert "Browser_view_page" in declared_names
    assert "Browser_navigate" not in declared_names
    assert "Browser_click" not in declared_names
    assert "Terminal_run" not in declared_names

    # 1. Real send_prompt with usage_metadata + function_call emission
    done_ev = threading.Event()
    received = []
    usages = []
    sw.thought_received.connect(lambda txt, fcs: (received.append((txt, fcs)), done_ev.set()))
    sw.usage_reported.connect(usages.append)

    fc = SimpleNamespace(name="Browser_search", args={"query": "pytest"})
    chunk1 = SimpleNamespace(
        parts=[SimpleNamespace(text="Searching ")],
        function_calls=[],
        usage_metadata=None,
    )
    chunk2 = SimpleNamespace(
        parts=[SimpleNamespace(text="now.")],
        function_calls=[fc],
        usage_metadata=SimpleNamespace(
            prompt_token_count=200,
            cached_content_token_count=50,
            candidates_token_count=30,
            thoughts_token_count=10,
            total_token_count=240,
        ),
    )
    fake_chat.send_message_stream.return_value = iter([chunk1, chunk2])
    sw.send_prompt("Find pytest docs")
    assert done_ev.wait(timeout=3.0)
    assert received[0][0] == "Searching now."
    assert len(received[0][1]) == 1
    assert received[0][1][0].name == "Browser_search"
    assert len(usages) == 1
    assert usages[0].estimated is False
    assert usages[0].cached_read_tokens == 50
    assert usages[0].thoughts_tokens == 10
    assert sw.is_processing is False

    # Verify parent telemetry_store received subagent token spend
    summary = ts.get_summary()
    assert summary["tokens"]["rolling_24h_tokens"] > 0

    # 2. Real send_function_response with reconciliation of unfulfilled prior + trailing tool calls
    unfulfilled_hist_turn = SimpleNamespace(
        role="model",
        parts=[SimpleNamespace(function_call=SimpleNamespace(name="OldTool_x"))],
    )
    next_user_turn = SimpleNamespace(role="user", parts=[])
    trailing_model_turn = SimpleNamespace(
        role="model",
        parts=[
            SimpleNamespace(function_call=SimpleNamespace(name="Browser_search")),
            SimpleNamespace(function_call=SimpleNamespace(name="Unanswered_call")),
        ],
    )
    fake_chat._curated_history = [unfulfilled_hist_turn, next_user_turn, trailing_model_turn]

    done_ev.clear()
    received.clear()
    usages.clear()
    # Stream with NO usage_metadata -> hits estimated fallback branch
    fake_chat.send_message_stream.return_value = iter(
        [SimpleNamespace(parts=[SimpleNamespace(text="Final subagent answer")], function_calls=[], usage_metadata=None)]
    )
    sw.send_function_response("Browser_search", {"result": "found", "media": b"stripped"})
    assert done_ev.wait(timeout=3.0)
    assert received[0][0] == "Final subagent answer"
    assert usages[0].estimated is True

    # Historical turn had synthetic cancellation prepended, and sent message reconciled Unanswered_call
    assert any(
        getattr(getattr(p, "function_response", None), "name", None) == "OldTool_x"
        for p in next_user_turn.parts
    )
    sent_parts = fake_chat.send_message_stream.call_args.kwargs["message"]
    sent_names = [getattr(getattr(p, "function_response", None), "name", None) for p in sent_parts]
    assert "Unanswered_call" in sent_names
    assert "Browser_search" in sent_names

    # 3. Mid-stream abort suppresses thought_received emission
    fake_chat._curated_history = []
    aborted_received = []
    sw.thought_received.connect(lambda t, f: aborted_received.append(t))

    def _aborting_stream():
        sw.abort()
        yield SimpleNamespace(parts=[SimpleNamespace(text="Should not emit")], function_calls=[], usage_metadata=None)

    fake_chat.send_message_stream.return_value = _aborting_stream()
    sw._process_thought(["prompt"])
    assert aborted_received == []
    assert sw.is_processing is False

    # 4. Stream exception emits error_occurred and resets is_processing
    err_ev = threading.Event()
    errs = []
    sw.error_occurred.connect(lambda msg: (errs.append(msg), err_ev.set()))
    fake_chat.send_message_stream.side_effect = RuntimeError("stream boom")
    sw.send_prompt("trigger error")
    assert err_ev.wait(timeout=3.0)
    assert "stream boom" in errs[0]
    assert sw.is_processing is False


# ---------------------------------------------------------------------------
# Sprint 6: Cache Billing Multipliers, Thread-Safe System Update & Defaults
# ---------------------------------------------------------------------------


def test_get_cache_billing_multipliers_and_custom_effective_billed_tokens():
    from core.base_cognitive_worker import get_cache_billing_multipliers

    # Gemini 4 receives 95% cached read discount (0.05x)
    assert get_cache_billing_multipliers("gemini", "gemini-4-neon") == (0.05, 1.25)
    assert get_cache_billing_multipliers("openrouter", "google/gemini-4-argon") == (0.05, 1.25)
    assert get_cache_billing_multipliers("openrouter", "~google/gemini-4-hydrogen:batch") == (0.05, 1.25)
    # Gemini 3.x uses standard 0.10x
    assert get_cache_billing_multipliers("gemini", "gemini-3.8-flash") == (0.10, 1.25)

    # Claude Fable 5.1/5.2 & Mythos 5.1/5.2 -> 0.025x read, 2.0x write on 1h TTL
    for mid in (
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5-1",
        "claude-mythos-5-2",
        "anthropic/claude-fable-5.1",
        "anthropic/claude-fable-5.2:batch",
    ):
        assert get_cache_billing_multipliers("claude", mid, static_ttl="5m") == (0.025, 1.25)
        assert get_cache_billing_multipliers("claude", mid, static_ttl="1h") == (0.025, 2.0)

    # Claude Opus 5.5 / Sonnet 5.5 -> 0.05x read, 2.0x write on 1h TTL
    for mid in ("claude-opus-5-5", "claude-sonnet-5-5", "anthropic/claude-opus-5.5", "anthropic/claude-sonnet-5.5"):
        assert get_cache_billing_multipliers("openrouter", mid, static_ttl="5m") == (0.05, 1.25)
        assert get_cache_billing_multipliers("openrouter", mid, static_ttl="1h") == (0.05, 2.0)

    # Older/other Claude -> 0.10x read, 2.0x write on 1h TTL
    assert get_cache_billing_multipliers("openrouter", "anthropic/claude-sonnet-4", static_ttl="1h") == (0.10, 2.0)
    assert get_cache_billing_multipliers("claude", "claude-haiku-5-5", static_ttl="1h") == (0.10, 2.0)

    # OpenAI GPT-6.3 Astra / 6.2 Astra / 6.2 Sol / 6.1 Sol / 6.1 Terra -> 0.05x read
    for mid in (
        "gpt-6.3-astra",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        "openai/gpt-6.2-astra",
        "openai/gpt-6.1-terra:batch",
    ):
        assert get_cache_billing_multipliers("chatgpt", mid) == (0.05, 1.25)

    # Default fallback for other models
    assert get_cache_billing_multipliers("chatgpt", "gpt-6-astra") == (0.10, 1.25)
    assert get_cache_billing_multipliers("deepseek", "deepseek-v4-pro") == (0.10, 1.25)
    assert get_cache_billing_multipliers("openrouter", "xiaomi/mimo-v2.6-pro") == (0.10, 1.25)

    # compute_effective_billed_tokens preserves default behavior and honors custom multipliers
    assert compute_effective_billed_tokens(
        uncached_input_tokens=1000,
        cached_read_tokens=4000,
        cache_write_tokens=200,
        output_tokens=100,
        additive_thoughts_tokens=50,
    ) == 1000 + 250 + 400 + 100 + 50
    assert compute_effective_billed_tokens(
        uncached_input_tokens=1000,
        cached_read_tokens=4000,
        cache_write_tokens=200,
        output_tokens=100,
        additive_thoughts_tokens=50,
        cache_read_multiplier=0.025,
        cache_write_multiplier=2.0,
    ) == 1000 + 400 + 100 + 100 + 50


def test_update_system_instruction_acquires_worker_lock(tmp_path):
    from core.prompt_context import MemoryContextWorkerMixin

    class _TrackingLock:
        def __init__(self):
            self.held = False
            self.enter_count = 0
            self.exit_count = 0

        def __enter__(self):
            self.held = True
            self.enter_count += 1
            return self

        def __exit__(self, *args):
            self.held = False
            self.exit_count += 1
            return False

    class _FakeSettings:
        def get(self, key, default=None):
            if key == "core.api-provider":
                return "gemini"
            return default

    # 1. Worker with _history_lock
    class _HistoryWorker(MemoryContextWorkerMixin):
        def __init__(self):
            self.settings = _FakeSettings()
            self._history_lock = _TrackingLock()
            self.sys_instruct = ""

    hw = _HistoryWorker()
    hw.update_system_instruction("New policy")
    assert hw._history_lock.enter_count == 1
    assert hw._history_lock.exit_count == 1
    assert hw._history_lock.held is False
    assert hw.sys_instruct == "New policy"

    # 2. Worker with _chat_lock and thinker_chat verifies lock is held during chats.create
    class _ChatWorker(MemoryContextWorkerMixin):
        def __init__(self):
            self.settings = _FakeSettings()
            self._chat_lock = _TrackingLock()
            self.current_thinker_model = "gemini-4-hydrogen"
            self.thinker_config = MagicMock()
            self.thinker_config.model_copy.return_value = "updated_cfg"
            self.thinker_chat = MagicMock()
            self.sys_instruct = ""
            self.lock_held_during_create = False

            def _create(**kwargs):
                self.lock_held_during_create = self._chat_lock.held
                return "new_chat"

            self.client = SimpleNamespace(chats=SimpleNamespace(create=_create))

        def _get_chat_history(self):
            assert self._chat_lock.held is True
            return []

    cw = _ChatWorker()
    cw.update_system_instruction("Chat policy")
    assert cw._chat_lock.enter_count == 1
    assert cw._chat_lock.exit_count == 1
    assert cw.lock_held_during_create is True
    assert cw.thinker_chat == "new_chat"
    assert cw.sys_instruct == "Chat policy"

    # 3. Worker with no lock still succeeds
    class _LocklessWorker(MemoryContextWorkerMixin):
        def __init__(self):
            self.settings = _FakeSettings()
            self.sys_instruct = ""

    lw = _LocklessWorker()
    lw.update_system_instruction("No lock policy")
    assert lw.sys_instruct == "No lock policy"


def test_provider_tier_defaults_valid_and_in_openrouter_catalog():
    import json
    from pathlib import Path
    from core.cognitive_tiers import COGNITIVE_TIERS, PROVIDER_TIER_DEFAULTS

    catalog_path = Path(__file__).resolve().parent.parent / "src" / "config" / "openrouter_models.json"
    catalog = set(json.loads(catalog_path.read_text(encoding="utf-8")))

    for tier in COGNITIVE_TIERS:
        or_model = PROVIDER_TIER_DEFAULTS["openrouter"][tier][0]
        assert "/" in or_model, f"OpenRouter {tier} default '{or_model}' must be provider-prefixed"
        assert or_model in catalog, f"OpenRouter {tier} default '{or_model}' missing from openrouter_models.json"

    assert PROVIDER_TIER_DEFAULTS["claude"]["light"][0] == "claude-haiku-5-5"
    for tier in COGNITIVE_TIERS:
        gem_model = PROVIDER_TIER_DEFAULTS["gemini"][tier][0]
        assert gem_model.startswith("gemini-4-"), f"Expected Gemini 4 model for {tier}, got {gem_model}"
