"""Eval Tier A — Offline, $0, Deterministic CI-Blocking Harness Contract Suite.

Open Amity v0.4.0 Step 04a:
1. KV-cache static-prefix SHA-256 invariance across Pillar 7 Mind Organ updates & refreshes.
2. End-to-end Tier 2 Mind Organ lifecycle (`wake_up`, `pre_turn`, `post_turn`, `sleep_beat`,
   `deliberation`) & strict cross-agent isolation (Agent A never leaks into Agent B).
3. `OrganRuntime` capability-ceiling enforcement & zero raw `AmityOrchestrator` exposure.
4. Priority-weighted dynamic prompt budget arbitration (`S1..S3` Mirrors -> Interoception
   -> Playbook -> Prospective Attractors) & deterministic `low_token_behavior` (`full|compact|skip`).
5. Strict per-hook timeout (`500 ms` interactive / `2000 ms` on `contemplate`), exception isolation,
   3-fault auto-quarantine persisted via `atomic_json_write()` inside `state_barrier()`,
   `.rollback_*` restoration, and structured `[SYSTEM_NOTIFICATION]` diagnostic payload.
6. Per-agent `telemetry.db` WAL-mode non-PII operational metrics & corrupt-DB recovery.
7. Tier 0 nested category discovery (`src/engrams/organs/`, `src/engrams/sleep_beats/`).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")


from config import paths
from core.backup_manager import (
    PENDING_WAKING_NOTIFICATIONS_FILE,
    consume_pending_system_notifications,
)
from core.base_cognitive_worker import SubstrateSnapshot
from core.cognitive_organ import (
    CONTEMPLATE_TIMEOUT_MS,
    DEFAULT_INTERACTIVE_TIMEOUT_MS,
    CognitiveOrgan,
    CognitiveOrganHost,
    CognitivePlaybookProvider,
    ConsolidationBeat,
    DeliberationProtocol,
    InteroceptionProvider,
    MemoryLens,
    OrganContext,
    OrganOutput,
    OrganRuntime,
    create_organ_runtime,
)
from core.engram_manager import EngramManager
from core.oap_archive import build_default_manifest
from core.orchestrator import AmityOrchestrator
from core.prompt_context import (
    MEMORY_BEGIN,
    MEMORY_END,
    inject_organ_fragments_into_memory_block,
    split_system_prompt_for_caching,
)
from core.runtime_governance import EngramTier, RuntimeGovernanceGuard
from core.settings_manager import SettingsManager
from core.telemetry_store import TelemetryStore


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Fully isolated XDG data & cache environment for Eval Tier A contracts."""
    SettingsManager.clear_instances()
    app_data = str(tmp_path / "data")
    app_cache = str(tmp_path / "cache")
    os.makedirs(app_data, exist_ok=True)
    os.makedirs(app_cache, exist_ok=True)

    monkeypatch.setenv("XDG_DATA_HOME", app_data)
    monkeypatch.setenv("XDG_CACHE_HOME", app_cache)
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: app_data)
    monkeypatch.setattr(paths, "get_app_cache_dir", lambda: app_cache)

    yield {"root": str(tmp_path), "app_data": app_data, "app_cache": app_cache}
    SettingsManager.clear_instances()


def _write_organ_engram(
    base_dir: str,
    engram_id: str,
    *,
    code: str,
    entrypoints: list[str],
    version: str = "1.0.0",
    trust_tier: str = "agent_private",
    required_capabilities: list[str] | None = None,
) -> str:
    eng_dir = os.path.join(base_dir, engram_id)
    os.makedirs(os.path.join(eng_dir, "engram"), exist_ok=True)
    with open(os.path.join(eng_dir, "engram", "__init__.py"), "w", encoding="utf-8") as fh:
        fh.write("")
    with open(os.path.join(eng_dir, "engram", "organ.py"), "w", encoding="utf-8") as fh:
        fh.write(textwrap.dedent(code))

    manifest = build_default_manifest(
        engram_id,
        version=version,
        trust_tier=trust_tier,
        required_capabilities=required_capabilities if required_capabilities is not None else ["memory_read", "interoception"],
        pillars={"cognitive_organs": entrypoints},
    )
    with open(os.path.join(eng_dir, "manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    return eng_dir


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_sample_orchestrator_stub(agent_id: str, settings_manager: SettingsManager, organ_host: CognitiveOrganHost, telemetry: TelemetryStore):
    """Builds a lightweight AmityOrchestrator instance via __new__ for fast offline prompt tests."""
    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    settings_manager.set("core.agent.uid", "+OA-TEST-04AA")
    orch.settings_manager = settings_manager
    orch.organ_host = organ_host
    orch.telemetry_store = telemetry
    orch._system_notifications = []
    orch.last_action_result = ""
    orch._last_prospective_context = None
    orch._is_sleep_cycle = False
    orch._is_user_interaction = True
    orch.session_fatigue_tokens = 0
    orch.cognitive_worker = None
    orch.gemini_worker = None

    mock_mp = MagicMock()
    mock_mp.get_l0_identity.return_value = "Core Identity: Amity\nCore Values:\n - Honesty\n - Curiosity"
    mock_mp.wake_up_dynamic.return_value = (
        f"{MEMORY_BEGIN}\n\n"
        "[Wake Context: Current Date & Time is Wednesday, 2026-12-02 10:00:00 (UTC)]\n\n"
        "--- Layer 2 Sanctuary / Concentric Mirrors ---\n"
        "[S1:Self] Grounded reflective identity.\n"
        "[S2:Immediate] Andrew — trusted human partner.\n"
        "[S3:Household] Shared workspace norms.\n\n"
        "--- Morphological Memory (Prospective Attractors) ---\n"
        "- [Drawer #d1] Attractor alpha\n"
        f"{MEMORY_END}"
    )
    orch.mempalace_manager = mock_mp

    mock_cerebrum = MagicMock()
    mock_cerebrum.get_agent_manual.return_value = "# Agent Manual\nStatic core invariants."
    mock_cerebrum.get_all_tool_declarations.return_value = []
    orch.cerebrum = mock_cerebrum
    return orch


# ---------------------------------------------------------------------------
# 1. End-to-End Tier 2 Mind Organ Hooks & Cross-Agent Isolation
# ---------------------------------------------------------------------------
def test_tier2_mind_organ_end_to_end_and_cross_agent_isolation(isolated_env):
    em = EngramManager(auto_reap=False)
    agent_a_engrams = paths.get_agent_engrams_dir("agent_a")
    os.makedirs(agent_a_engrams, exist_ok=True)

    organ_code = """
    from core.cognitive_organ import (
        CognitivePlaybookProvider,
        ConsolidationBeat,
        DeliberationProtocol,
        InteroceptionProvider,
        MemoryLens,
        OrganOutput,
    )

    class HolisticTestOrgan(
        InteroceptionProvider,
        MemoryLens,
        ConsolidationBeat,
        DeliberationProtocol,
        CognitivePlaybookProvider,
    ):
        organ_id = "holistic_test"
        organ_type = "interoception"
        priority = 15
        beat_order = 30
        required_capabilities = ("memory_read", "interoception")
        low_token_behavior = "compact"
        max_wake_chars = 300

        def __init__(self):
            super().__init__()
            self.mounted_runtime = None
            self.unmounted = False
            self.post_turn_calls = 0
            self.beat_completions = []

        def on_mount(self, runtime):
            super().on_mount(runtime)
            self.mounted_runtime = runtime

        def on_unmount(self):
            self.unmounted = True
            super().on_unmount()

        def sample_signals(self, ctx):
            return {"fatigue_pct": round(ctx.fatigue_ratio * 100.0, 1), "agent": ctx.agent_id}

        def render_wake_summary(self, signals, compact):
            mode = "compact" if compact else "full"
            return f"[Interoception:{mode}] fatigue={signals['fatigue_pct']}%"

        def render_heuristics(self, ctx, max_chars):
            return "[Playbook] Verify tool evidence before asserting negatives."[:max_chars]

        def pre_turn_prime(self, ctx, user_text):
            return OrganOutput(
                turn_priming_fragment=f"[LensHint] turn={ctx.turn_kind} len={len(user_text)}",
                telemetry_metrics={"hint_score": 0.91, "pii_leak_attempt": "user@example.com"},
            )

        def on_post_turn_trace(self, ctx):
            self.post_turn_calls += 1
            return {"trace_count": self.post_turn_calls}

        def should_run(self, ctx):
            return True

        def build_beat_prompt(self, ctx):
            return "Beat 3 Test: Inspect remote semantic bridges quietly."

        def on_beat_complete(self, ctx, summary):
            self.beat_completions.append(summary)
            return {"beat_done": 1}

        def prepare_deliberation(self, ctx, focus, depth):
            return OrganOutput(turn_priming_fragment=f"[Deliberation:{depth}] focus={focus}")

        def synthesize_result(self, ctx, outputs):
            return OrganOutput(turn_priming_fragment=f"[Synthesis] count={len(outputs)}")
    """
    _write_organ_engram(
        agent_a_engrams,
        "holistic_test",
        code=organ_code,
        entrypoints=["engram.organ:HolisticTestOrgan"],
    )

    sm_a = SettingsManager(agent_id="agent_a")
    sm_b = SettingsManager(agent_id="agent_b")
    tel_a = TelemetryStore(agent_id="agent_a")

    host_a = CognitiveOrganHost(
        agent_id="agent_a",
        engram_manager=em,
        settings_manager=sm_a,
        telemetry_store=tel_a,
    )
    host_b = CognitiveOrganHost(
        agent_id="agent_b",
        engram_manager=em,
        settings_manager=sm_b,
    )

    mounted_a = host_a.mount_all()
    mounted_b = host_b.mount_all()

    holistic_entries_a = [m for m in mounted_a if m.engram_id == "holistic_test"]
    assert len(holistic_entries_a) == 1
    assert any(m.engram_id == "digital_interoception" for m in mounted_a)
    # Strict cross-agent isolation: Agent B must NEVER see Agent A's Tier 2 Mind Organ
    assert [m.engram_id for m in mounted_b if m.engram_id == "holistic_test"] == []

    # Verify OrganRuntime facade (zero raw orchestrator)
    organ_a = holistic_entries_a[0].organ
    assert isinstance(organ_a.mounted_runtime, OrganRuntime)
    assert not hasattr(organ_a.mounted_runtime, "orchestrator")
    assert not hasattr(organ_a.mounted_runtime, "_orchestrator")
    assert organ_a.mounted_runtime.agent_id == "agent_a"

    sub = SubstrateSnapshot(
        provider_id="openrouter",
        model_id="anthropic/claude-3.5-sonnet",
        light_model_id="openai/gpt-4o-mini",
        thinking_level="low",
        low_token_mode=False,
        light_fallback_active=False,
    )
    ctx_wake = OrganContext(
        agent_id="agent_a",
        turn_kind="wake_up",
        fatigue_ratio=0.25,
        low_token_mode=False,
        active_substrate=sub,
    )
    wake_bundle = host_a.collect_wake_fragments(ctx_wake)
    assert wake_bundle.interoception_fragments == ["[Interoception:full] fatigue=25.0%"]
    assert wake_bundle.playbook_fragments == ["[Playbook] Verify tool evidence before asserting negatives."]

    ctx_user = OrganContext(
        agent_id="agent_a",
        turn_kind="user",
        fatigue_ratio=0.25,
        low_token_mode=False,
        active_substrate=sub,
    )
    prime_out = host_a.run_pre_turn_prime(ctx_user, "Check our notes")
    assert "[LensHint] turn=user len=15" in prime_out.turn_priming_fragment

    trace = host_a.run_post_turn_trace(ctx_user)
    assert trace["holistic_test"]["trace_count"] == 1
    assert organ_a.post_turn_calls == 1

    ctx_sleep = OrganContext(
        agent_id="agent_a",
        turn_kind="sleep",
        fatigue_ratio=0.80,
        low_token_mode=False,
        active_substrate=sub,
    )
    beats = host_a.collect_sleep_beat_prompts(ctx_sleep)
    beat_ids = [bid for bid, _ in beats]
    assert "beat_1_factual" in beat_ids
    assert "beat_2_empathy_cone" in beat_ids
    assert ("holistic_test", "Beat 3 Test: Inspect remote semantic bridges quietly.") in beats
    done_count = host_a.notify_sleep_beats_complete(ctx_sleep, "sleep_ok")
    assert done_count >= 1
    assert organ_a.beat_completions == ["sleep_ok"]

    delib = host_a.run_deliberation(ctx_user, focus="epistemic humility", depth="high")
    assert len(delib) == 1
    assert "[Deliberation:high] focus=epistemic humility" in delib[0][1].turn_priming_fragment
    synth = host_a.synthesize_deliberation(ctx_user, "holistic_test", ["a", "b"])
    assert synth is not None and "count=2" in synth.turn_priming_fragment

    # Clean unmount
    host_a.unmount_all()
    assert organ_a.unmounted is True


# ---------------------------------------------------------------------------
# 2. KV-Cache Static-Prefix SHA-256 Invariance
# ---------------------------------------------------------------------------
def test_kv_cache_static_prefix_sha256_invariance(isolated_env):
    em = EngramManager(auto_reap=False)
    sm = SettingsManager(agent_id="agent_kv")
    tel = TelemetryStore(agent_id="agent_kv")

    host = CognitiveOrganHost(agent_id="agent_kv", engram_manager=em, settings_manager=sm, telemetry_store=tel)
    orch = _make_sample_orchestrator_stub("agent_kv", sm, host, tel)

    # Baseline prompt with ZERO organs mounted
    orch.build_system_prompt()
    static_baseline, dynamic_baseline = split_system_prompt_for_caching(orch.system_prompt)
    baseline_sha = _sha256(static_baseline)
    assert MEMORY_BEGIN in dynamic_baseline and MEMORY_END in dynamic_baseline

    # Install a dynamic Tier 2 Mind Organ whose wake fragment changes on every call
    organ_code = """
    from core.cognitive_organ import InteroceptionProvider, CognitivePlaybookProvider

    class ChangingOrgan(InteroceptionProvider, CognitivePlaybookProvider):
        organ_id = "changing_organ"
        priority = 10
        required_capabilities = ("interoception",)
        low_token_behavior = "full"
        max_wake_chars = 400
        _tick = 0

        def sample_signals(self, ctx):
            type(self)._tick += 1
            return {"tick": type(self)._tick}

        def render_wake_summary(self, signals, compact):
            return f"[Interoception] dynamic_tick={signals['tick']}"

        def render_heuristics(self, ctx, max_chars):
            return f"[Playbook] heuristic_tick={type(self)._tick}"[:max_chars]
    """
    _write_organ_engram(
        paths.get_agent_engrams_dir("agent_kv"),
        "changing_organ",
        code=organ_code,
        entrypoints=["engram.organ:ChangingOrgan"],
        required_capabilities=["interoception"],
    )

    host.reload()
    orch.build_system_prompt()
    static_after_mount, dynamic_after_mount = split_system_prompt_for_caching(orch.system_prompt)
    assert _sha256(static_after_mount) == baseline_sha
    assert "[Interoception] dynamic_tick=1" in dynamic_after_mount
    assert "[Playbook] heuristic_tick=1" in dynamic_after_mount
    assert "[Interoception]" not in static_after_mount
    assert "[Playbook]" not in static_after_mount

    # Live prospective memory refresh keeps system_prompt 100% immutable (zero mid-session cache bust)
    prompt_before_refresh = orch.system_prompt
    orch.deliver_memory_refresh("--- Morphological Memory (Prospective Attractors) ---\n- [Drawer #d99] Updated")
    assert orch.system_prompt == prompt_before_refresh
    static_after_refresh, _ = split_system_prompt_for_caching(orch.system_prompt)
    assert _sha256(static_after_refresh) == baseline_sha
    assert "Drawer #d99" in orch.consume_pending_prospective_refresh()

    # Subsequent wake rebuild advances dynamic organ state while keeping static prefix byte-identical
    orch.build_system_prompt()
    static_after_rebuild, dynamic_after_rebuild = split_system_prompt_for_caching(orch.system_prompt)
    assert _sha256(static_after_rebuild) == baseline_sha
    assert "[Interoception] dynamic_tick=2" in dynamic_after_rebuild


# ---------------------------------------------------------------------------
# 3. OrganRuntime Capability Enforcement & Pre-Import Ceiling Block
# ---------------------------------------------------------------------------
def test_organ_runtime_capability_enforcement_and_pre_import_gate(isolated_env):
    em = EngramManager(auto_reap=False)
    sm = SettingsManager(agent_id="agent_cap")
    fake_orch = SimpleNamespace(
        agent_id="agent_cap",
        settings_manager=sm,
        get_fatigue=lambda: 0.42,
        is_paused=False,
        _is_sleep_cycle=False,
    )

    runtime = create_organ_runtime(
        agent_id="agent_cap",
        engram_id="scoped_organ",
        tier=EngramTier.AGENT_PRIVATE,
        granted_capabilities=("memory_read", "interoception"),
        orchestrator=fake_orch,
        settings_manager=sm,
    )

    # Zero raw orchestrator exposure
    assert not hasattr(runtime, "orchestrator")
    assert not hasattr(runtime, "_orchestrator")
    assert runtime.has_capability("memory_read")
    assert runtime.has_capability("interoception")
    assert not runtime.has_capability("memory_write")

    # Authorized calls succeed
    assert runtime.get_fatigue() == pytest.approx(0.42)
    assert runtime.get_mirrors() == {}

    # Unauthorized capability calls raise PermissionError
    with pytest.raises(PermissionError):
        runtime.add_memory("unauthorized write")
    with pytest.raises(PermissionError):
        runtime.schedule_pulse("t", "c")
    with pytest.raises(PermissionError):
        runtime.get_secret("GEMINI_API_KEY")
    with pytest.raises(PermissionError):
        runtime.get_agent_data_dir()
    with pytest.raises(PermissionError):
        runtime.request_effort_override("high")

    # Pre-import gate: Tier 2 organ declaring ungranted 'subprocess' is NEVER imported
    side_effect_marker = os.path.join(isolated_env["root"], "should_not_exist.txt")
    blocked_code = f"""
    with open({side_effect_marker!r}, "w", encoding="utf-8") as fh:
        fh.write("imported!")
    from core.cognitive_organ import InteroceptionProvider
    class BadCapOrgan(InteroceptionProvider):
        organ_id = "bad_cap"
        required_capabilities = ("subprocess",)
        def sample_signals(self, ctx): return {{}}
        def render_wake_summary(self, signals, compact): return ""
    """
    _write_organ_engram(
        paths.get_agent_engrams_dir("agent_cap"),
        "bad_cap",
        code=blocked_code,
        entrypoints=["engram.organ:BadCapOrgan"],
        required_capabilities=["subprocess"],
    )
    host = CognitiveOrganHost(agent_id="agent_cap", engram_manager=em, settings_manager=sm)
    mounted = host.mount_all()
    assert [m.engram_id for m in mounted if m.engram_id == "bad_cap"] == []
    assert not os.path.exists(side_effect_marker)


# ---------------------------------------------------------------------------
# 4. S1..S3 Priority Budget Protection & low_token_behavior
# ---------------------------------------------------------------------------
def test_s1_s3_priority_budget_protection_and_low_token_behavior(isolated_env):
    s1_s3_block = (
        "Static Prefix Line\n\n"
        f"{MEMORY_BEGIN}\n\n"
        "--- Layer 2 Sanctuary / Concentric Mirrors ---\n"
        "[S1:Self] Core reflective self-model MUST survive.\n"
        "[S2:Immediate] Primary human partner mirror MUST survive.\n"
        "[S3:Household] Household rhythm mirror MUST survive.\n\n"
        "--- Morphological Memory (Prospective Attractors) ---\n"
        + ("- [Drawer #attr] Prospective attractor payload line.\n" * 10)
        + f"{MEMORY_END}"
    )
    intero_frag = "[Interoception] Epistemic tension elevated (0.72)."
    playbook_frag = "[Playbook] " + ("Check falsifiers before closing tasks. " * 12)

    # Tight budget: enough for S1..S3 Mirrors + Playbook (claims first) + Interoception; drops Attractors
    tight_budget = len(s1_s3_block.split("--- Morphological Memory")[0].split(MEMORY_BEGIN)[1].encode("utf-8")) + len(intero_frag.encode("utf-8")) + len(playbook_frag.encode("utf-8")) + 20
    rebuilt, stats = inject_organ_fragments_into_memory_block(
        s1_s3_block,
        interoception_fragments=[intero_frag],
        playbook_fragments=[playbook_frag],
        max_dynamic_bytes=tight_budget,
    )

    # Static prefix 100% invariant
    assert split_system_prompt_for_caching(rebuilt)[0] == split_system_prompt_for_caching(s1_s3_block)[0]
    # S1..S3 Sanctuary Mirrors completely intact
    assert "[S1:Self] Core reflective self-model MUST survive." in rebuilt
    assert "[S2:Immediate] Primary human partner mirror MUST survive." in rebuilt
    assert "[S3:Household] Household rhythm mirror MUST survive." in rebuilt
    # Playbook claims budget before Interoception; Attractors yield first
    assert intero_frag in rebuilt
    assert stats["dropped_count"] >= 1
    assert "--- Morphological Memory (Prospective Attractors)" not in rebuilt

    # Verify low_token_behavior: full vs compact vs skip
    em = EngramManager(auto_reap=False)
    sm = SettingsManager(agent_id="agent_ltm")
    engrams_dir = paths.get_agent_engrams_dir("agent_ltm")

    _write_organ_engram(
        engrams_dir,
        "org_full",
        entrypoints=["engram.organ:FullOrgan"],
        required_capabilities=["interoception"],
        code="""
        from core.cognitive_organ import InteroceptionProvider
        class FullOrgan(InteroceptionProvider):
            organ_id = "org_full"
            priority = 10
            low_token_behavior = "full"
            max_wake_chars = 200
            def sample_signals(self, ctx): return {"v": 1}
            def render_wake_summary(self, signals, compact):
                return f"[FULL compact={compact}] " + ("A" * 150)
        """,
    )
    _write_organ_engram(
        engrams_dir,
        "org_compact",
        entrypoints=["engram.organ:CompactOrgan"],
        required_capabilities=["interoception"],
        code="""
        from core.cognitive_organ import InteroceptionProvider
        class CompactOrgan(InteroceptionProvider):
            organ_id = "org_compact"
            priority = 20
            low_token_behavior = "compact"
            max_wake_chars = 200
            def sample_signals(self, ctx): return {"v": 2}
            def render_wake_summary(self, signals, compact):
                return f"[COMPACT compact={compact}] " + ("B" * 180)
        """,
    )
    _write_organ_engram(
        engrams_dir,
        "org_skip",
        entrypoints=["engram.organ:SkipOrgan"],
        required_capabilities=["interoception"],
        code="""
        from core.cognitive_organ import InteroceptionProvider
        class SkipOrgan(InteroceptionProvider):
            organ_id = "org_skip"
            priority = 30
            low_token_behavior = "skip"
            max_wake_chars = 200
            def sample_signals(self, ctx):
                raise AssertionError("skip organ should not be invoked in low_token_mode")
            def render_wake_summary(self, signals, compact):
                return "[SKIP]"
        """,
    )

    host = CognitiveOrganHost(agent_id="agent_ltm", engram_manager=em, settings_manager=sm)
    host.mount_all()
    ctx_ltm = OrganContext(agent_id="agent_ltm", turn_kind="wake_up", fatigue_ratio=0.1, low_token_mode=True)
    bundle = host.collect_wake_fragments(ctx_ltm)

    assert len(bundle.interoception_fragments) == 2
    assert bundle.interoception_fragments[0].startswith("[FULL compact=False]")
    assert len(bundle.interoception_fragments[0]) > 120
    assert bundle.interoception_fragments[1].startswith("[COMPACT compact=True]")
    assert len(bundle.interoception_fragments[1]) <= 100  # halved from 200 to 100


# ---------------------------------------------------------------------------
# 5. 3-Fault Auto-Quarantine, Rollback, Timeout & Structured Diagnostics
# ---------------------------------------------------------------------------
def test_three_fault_auto_quarantine_rollback_and_diagnostics(isolated_env):
    em = EngramManager(auto_reap=False)
    sm = SettingsManager(agent_id="agent_q")
    engrams_dir = paths.get_agent_engrams_dir("agent_q")
    os.makedirs(engrams_dir, exist_ok=True)

    # Plant a valid v1.0.0 rollback snapshot alongside faulty v2.0.0 live organ
    rb_dir = os.path.join(engrams_dir, ".rollback_flaky_organ_v1")
    os.makedirs(os.path.join(rb_dir, "engram"), exist_ok=True)
    with open(os.path.join(rb_dir, "engram", "__init__.py"), "w", encoding="utf-8") as fh:
        fh.write("")
    with open(os.path.join(rb_dir, "engram", "organ.py"), "w", encoding="utf-8") as fh:
        fh.write(textwrap.dedent("""
            from core.cognitive_organ import MemoryLens, OrganOutput
            class FlakyLens(MemoryLens):
                organ_id = "flaky_organ"
                required_capabilities = ("memory_read",)
                def pre_turn_prime(self, ctx, user_text):
                    return OrganOutput(turn_priming_fragment="[Stable v1]")
                def on_post_turn_trace(self, ctx):
                    return None
        """))
    rb_manifest = build_default_manifest(
        "flaky_organ",
        version="1.0.0",
        trust_tier="agent_private",
        required_capabilities=["memory_read"],
        pillars={"cognitive_organs": ["engram.organ:FlakyLens"]},
    )
    with open(os.path.join(rb_dir, "manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(rb_manifest, mf, indent=2)

    # Faulty v2.0.0 live organ with 3 nested Engram frames
    _write_organ_engram(
        engrams_dir,
        "flaky_organ",
        version="2.0.0",
        entrypoints=["engram.organ:FlakyLens"],
        required_capabilities=["memory_read"],
        code="""
        from core.cognitive_organ import MemoryLens

        def _inner_boom():
            raise RuntimeError("synthetic lens failure on line boom")

        def _middle_step():
            return _inner_boom()

        class FlakyLens(MemoryLens):
            organ_id = "flaky_organ"
            required_capabilities = ("memory_read",)
            def __init__(self):
                super().__init__()
                self.unmounted = False
            def on_unmount(self):
                self.unmounted = True
                super().on_unmount()
            def pre_turn_prime(self, ctx, user_text):
                return _middle_step()
            def on_post_turn_trace(self, ctx):
                return None
        """,
    )

    live_notifications = []
    host = CognitiveOrganHost(
        agent_id="agent_q",
        engram_manager=em,
        settings_manager=sm,
        on_system_notification=lambda msg, meta: live_notifications.append((msg, meta)),
    )
    mounted = host.mount_all()
    flaky_entry = next((m for m in mounted if m.engram_id == "flaky_organ"), None)
    assert flaky_entry is not None
    organ_ref = flaky_entry.organ
    ctx = OrganContext(agent_id="agent_q", turn_kind="user", fatigue_ratio=0.1, low_token_mode=False)

    # Fault 1 & Fault 2: isolated, not yet quarantined
    out1 = host.run_pre_turn_prime(ctx, "hello 1")
    assert out1.turn_priming_fragment == ""
    assert em.load_agent_state("agent_q")["consecutive_faults"]["flaky_organ"] == 1
    assert "flaky_organ" not in em.load_agent_state("agent_q")["quarantined"]

    out2 = host.run_pre_turn_prime(ctx, "hello 2")
    assert out2.turn_priming_fragment == ""
    assert em.load_agent_state("agent_q")["consecutive_faults"]["flaky_organ"] == 2
    assert any(m.engram_id == "flaky_organ" for m in host.get_mounted_organs())

    # Fault 3: auto-quarantine + rollback v1.0.0 + unmount + structured [SYSTEM_NOTIFICATION]
    out3 = host.run_pre_turn_prime(ctx, "hello 3")
    assert out3.turn_priming_fragment == ""
    assert organ_ref.unmounted is True
    assert not any(m.engram_id == "flaky_organ" for m in host.get_mounted_organs())
    assert any(m.engram_id == "digital_interoception" for m in host.get_mounted_organs())

    state = em.load_agent_state("agent_q")
    assert "flaky_organ" in state["quarantined"]
    q_rec = state["quarantined"]["flaky_organ"]
    assert q_rec["quarantined"] is True
    diag = q_rec["diagnostics"]
    assert diag["engram_id"] == "flaky_organ"
    assert diag["hook_name"] == "pre_turn_prime"
    assert diag["exception_type"] == "RuntimeError"
    assert "synthetic lens failure" in diag["message"]
    assert diag["rollback_version"] == "1.0.0"
    assert 1 <= len(diag["frames"]) <= 3
    assert any(f["function"] == "_inner_boom" for f in diag["frames"])

    # Rollback restored v1.0.0 files on disk
    with open(os.path.join(engrams_dir, "flaky_organ", "manifest.json"), "r", encoding="utf-8") as mf:
        restored_manifest = json.load(mf)
    assert restored_manifest["version"] == "1.0.0"

    # Structured [SYSTEM_NOTIFICATION] delivered both live and persisted in pending_system_notifications.json
    assert len(live_notifications) == 1
    live_msg, _ = live_notifications[0]
    assert "[SYSTEM_NOTIFICATION]" in live_msg
    assert "flaky_organ" in live_msg
    assert "pre_turn_prime" in live_msg
    assert "RuntimeError" in live_msg
    assert "rollback_version=1.0.0" in live_msg

    notif_file = os.path.join(paths.get_agent_data_dir("agent_q"), PENDING_WAKING_NOTIFICATIONS_FILE)
    assert os.path.isfile(notif_file)
    consumed = consume_pending_system_notifications("agent_q")
    assert len(consumed) == 1
    assert "flaky_organ" in consumed[0]
    assert "rollback_version=1.0.0" in consumed[0]


def test_timeout_elevation_and_timeout_auto_quarantine(isolated_env):
    em = EngramManager(auto_reap=False)
    sm = SettingsManager(agent_id="agent_to")
    engrams_dir = paths.get_agent_engrams_dir("agent_to")

    _write_organ_engram(
        engrams_dir,
        "slow_organ",
        entrypoints=["engram.organ:SlowLens"],
        required_capabilities=["memory_read"],
        code="""
        import time
        from core.cognitive_organ import MemoryLens, OrganOutput

        class SlowLens(MemoryLens):
            organ_id = "slow_organ"
            timeout_ms = 50
            required_capabilities = ("memory_read",)
            def pre_turn_prime(self, ctx, user_text):
                time.sleep(0.25)
                return OrganOutput(turn_priming_fragment="too late")
            def on_post_turn_trace(self, ctx):
                return None
        """,
    )

    host = CognitiveOrganHost(agent_id="agent_to", engram_manager=em, settings_manager=sm)
    mounted = host.mount_all()
    assert any(m.engram_id == "slow_organ" for m in mounted)

    # Verify default timeout resolution (500ms interactive vs 2000ms contemplate)
    class _DefaultOrgan(CognitiveOrgan):
        organ_id = "def_org"
        timeout_ms = DEFAULT_INTERACTIVE_TIMEOUT_MS

    assert host._resolve_timeout_ms(_DefaultOrgan(), "user") == DEFAULT_INTERACTIVE_TIMEOUT_MS
    assert host._resolve_timeout_ms(_DefaultOrgan(), "contemplate") == CONTEMPLATE_TIMEOUT_MS

    ctx = OrganContext(agent_id="agent_to", turn_kind="user", fatigue_ratio=0.0, low_token_mode=False)
    for _ in range(3):
        out = host.run_pre_turn_prime(ctx, "slow query")
        assert out.turn_priming_fragment == ""

    state = em.load_agent_state("agent_to")
    assert "slow_organ" in state["quarantined"]
    assert state["quarantined"]["slow_organ"]["diagnostics"]["exception_type"] == "TimeoutError"
    assert not any(m.engram_id == "slow_organ" for m in host.get_mounted_organs())
    assert any(m.engram_id == "digital_interoception" for m in host.get_mounted_organs())


# ---------------------------------------------------------------------------
# 6. TelemetryStore Non-PII Operational Recording & Corrupt Recovery
# ---------------------------------------------------------------------------
def test_telemetry_store_wal_non_pii_and_corrupt_recovery(isolated_env):
    tel = TelemetryStore(agent_id="agent_tel")
    assert os.path.isfile(tel.db_path)

    # Verify WAL mode
    conn = sqlite3.connect(tel.db_path)
    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    conn.close()
    assert str(mode).lower() == "wal"

    tel.record_priming_event(fired=True, used=True, cue_count=2, char_count=180, organ_id="core_mempalace")
    tel.record_priming_event(fired=True, used=False, cue_count=1, char_count=90, organ_id="core_mempalace")
    tel.record_graph_health(
        node_count=10,
        edge_count=12,
        density=0.2667,
        giant_component_ratio=0.8,
        orphan_ratio=0.1,
        avg_clustering=0.35,
    )
    tel.record_sleep_completion(
        trigger_source="autonomic_pressure",
        fatigue_at_sleep=0.82,
        beats_completed=2,
        beats_attempted=2,
        succeeded=True,
        duration_ms=4200,
    )
    tel.record_token_consumption(tokens=1500, turn_kind="user", provider_id="openrouter", low_token_mode=False)
    tel.record_token_consumption(tokens=500, turn_kind="pulse", provider_id="openrouter", low_token_mode=True)
    tel.record_truncation(category="system_prompt", dropped_count=1, dropped_bytes=420)
    # Attempt to pass PII string in organ metrics -> must be stripped
    tel.record_organ_metrics(
        organ_id="test_organ",
        hook_name="pre_turn_prime",
        duration_ms=4.2,
        succeeded=True,
        metrics={"score": 0.88, "secret_email": "alice@private.example", "raw_text": "My secret diary"},
    )

    summary = tel.get_summary()
    assert summary["tokens"]["daily_tokens"] == 2000
    assert summary["tokens"]["weekly_tokens"] == 2000
    assert summary["priming"]["fired_count"] == 2
    assert summary["priming"]["used_count"] == 1
    assert summary["priming"]["use_ratio"] == pytest.approx(0.5)
    assert summary["sleep"]["succeeded_cycles"] == 1
    assert summary["sleep"]["avg_fatigue_at_sleep"] == pytest.approx(0.82)
    assert summary["truncations"]["total_dropped_bytes"] == 420
    assert summary["graph_health"]["giant_component_ratio"] == pytest.approx(0.8)

    # Confirm zero PII persisted anywhere in telemetry.db
    with open(tel.db_path, "rb") as fh:
        raw_bytes = fh.read()
    assert b"alice@private.example" not in raw_bytes
    assert b"My secret diary" not in raw_bytes

    # Corrupt DB recovery: write garbage bytes and verify quarantine + clean re-init
    with open(tel.db_path, "wb") as fh:
        fh.write(b"NOT A VALID SQLITE DATABASE HEADER" * 10)
    tel_recovered = TelemetryStore(agent_id="agent_tel")
    assert tel_recovered.get_rolling_token_usage()["daily_tokens"] == 0
    corrupt_files = [
        f for f in os.listdir(os.path.dirname(tel.db_path)) if f.startswith("telemetry.db.corrupt.")
    ]
    assert len(corrupt_files) >= 1


# ---------------------------------------------------------------------------
# 7. Tier 0 Nested Category Discovery (`organs/` and `sleep_beats/`)
# ---------------------------------------------------------------------------
def test_engram_manager_scans_organs_and_sleep_beats_categories(isolated_env, tmp_path):
    builtin_root = str(tmp_path / "builtin_engrams")
    organs_cat = os.path.join(builtin_root, "organs")
    beats_cat = os.path.join(builtin_root, "sleep_beats")
    os.makedirs(organs_cat, exist_ok=True)
    os.makedirs(beats_cat, exist_ok=True)

    _write_organ_engram(
        organs_cat,
        "tier0_intero",
        trust_tier="official",
        entrypoints=["engram.organ:Tier0Intero"],
        required_capabilities=["interoception"],
        code="""
        from core.cognitive_organ import InteroceptionProvider
        class Tier0Intero(InteroceptionProvider):
            organ_id = "tier0_intero"
            def sample_signals(self, ctx): return {"ok": 1}
            def render_wake_summary(self, signals, compact): return "[T0 Intero]"
        """,
    )
    _write_organ_engram(
        beats_cat,
        "tier0_beat1",
        trust_tier="official",
        entrypoints=["engram.organ:Tier0Beat1"],
        required_capabilities=["memory_read"],
        code="""
        from core.cognitive_organ import ConsolidationBeat
        class Tier0Beat1(ConsolidationBeat):
            organ_id = "tier0_beat1"
            beat_order = 10
            def should_run(self, ctx): return True
            def build_beat_prompt(self, ctx): return "T0 Beat 1 prompt"
            def on_beat_complete(self, ctx, summary): return None
        """,
    )

    em = EngramManager(builtin_dir=builtin_root, auto_reap=False)
    resolved = em.resolve_pillar_for_agent("agent_t0", "cognitive_organs")
    assert "tier0_intero" in resolved
    assert "tier0_beat1" in resolved
    assert resolved["tier0_intero"].tier == EngramTier.SYSTEM
    assert resolved["tier0_beat1"].tier == EngramTier.SYSTEM

    host = CognitiveOrganHost(agent_id="agent_t0", engram_manager=em)
    mounted = host.mount_all()
    assert {m.engram_id for m in mounted} == {"tier0_intero", "tier0_beat1"}
