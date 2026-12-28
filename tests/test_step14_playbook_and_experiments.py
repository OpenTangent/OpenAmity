"""Step 14 Verification Suite — RSI Loops 1 & 2: Layer 0.5 Cognitive Playbook & Offline-Replay Parameter Experiments.

100% offline, deterministic, isolated under `tmp_path` with socket guards active.
Covers:
1. Layer 0.5 Playbook byte ceiling (`2048B` / `1024B` low-token), Blind-Spot slot (`400B`/`200B`),
   sleep-cycle expiry (`under_review`), fail-closed `.corrupt` quarantine, and static KV-cache
   prefix SHA-256 invariance.
2. Loop 2 strict cost-neutral allowlist, kernel clamps, explicit cost-bearing & governance
   rejection, and single-active-experiment invariant.
3. Deterministic `0`-LLM-call offline replay over isolated `morpho_graph.db` copies + priming
   traces across all 6 allowlisted parameters (continuous & boolean), honest null/negative
   rejection, post-trial replay gate, live safety tripwire fail-closed auto-rollback
   (hairball, orphan fragmentation, Brier drop, priming FP/zero-hit), and `low-token-mode`
   horizon pause.
4. `telemetry.db` 13-table schema, idempotent `priming_events` migration, `flag_priming_fp`,
   `format_diagnostic_report()`, Tier 0 multi-pillar `rsi_playbook_experiments` discovery (46
   built-ins), capability-scoped facades, and dynamic Tier 4 manual topic `rsi_playbook`.
5. Strict cross-agent isolation and `.oaa` Manifest v4 backup/restore continuity.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from types import SimpleNamespace

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")

from config import paths
from core.backup_manager import (
    CORE_MEMORY_INVENTORY,
    create_agent_backup,
    inspect_backup,
    verify_snapshot_restore,
)
from core.cerebrum import Cerebrum, create_engram_facade
from core.cognitive_organ import CognitiveOrganHost, OrganContext, create_organ_runtime
from core.cognitive_playbook import (
    CognitivePlaybookManager,
    PlaybookBudgetError,
    DEFAULT_MAX_BYTES,
    LOW_TOKEN_MAX_BYTES,
    DEFAULT_BLIND_SPOTS_MAX_BYTES,
    LOW_TOKEN_BLIND_SPOTS_MAX_BYTES,
)
from core.engram_manager import EngramManager
from core.morphological_layer import MorphologicalMemoryLayer, prime_for_input_with_trace
from core.orchestrator import AmityOrchestrator
from core.prompt_context import (
    MEMORY_BEGIN,
    MEMORY_END,
    inject_organ_fragments_into_memory_block,
    split_system_prompt_for_caching,
)
from core.runtime_governance import EngramTier
from core.self_experiment import (
    ALLOWED_EXPERIMENT_PARAMS,
    MAX_CANONICAL_PROBE_TARGETS,
    SelfExperimentEngine,
    _select_canonical_probes,
    validate_experiment_param,
)
from core.settings_manager import SettingsManager
from core.telemetry_store import TelemetryStore
from core.uid_generator import generate_agent_uid
from tools.playbook_tool import PlaybookTool as ShimPlaybookTool
from tools.self_experiment_tool import SelfExperimentTool as ShimSelfExperimentTool


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    xdg_data = tmp_path / "xdg_data"
    xdg_cache = tmp_path / "xdg_cache"
    xdg_data.mkdir(parents=True, exist_ok=True)
    xdg_cache.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_data))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))
    SettingsManager.clear_instances()
    yield xdg_data
    SettingsManager.clear_instances()


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_settings(agent_id: str, **overrides) -> SettingsManager:
    sm = SettingsManager(agent_id=agent_id)
    # Pin the replay baseline (production default is now 0.62; these fixtures were seeded around 0.45).
    sm.set("core.morphological_memory.priming_sim_strong", 0.45)
    for k, v in overrides.items():
        sm.set(k, v)
    sm.save()
    return sm


def _seed_morpho_graph(
    palace_dir: str,
    *,
    nodes: list[str],
    edges: list[tuple[str, str, float]],
    salient_nodes: dict[str, tuple[float, float, float]] | None = None,
    superseded: dict[str, str] | None = None,
) -> MorphologicalMemoryLayer:
    """Seeds a real Schema v3 `morpho_graph.db` directly for offline replay testing."""
    os.makedirs(palace_dir, exist_ok=True)
    layer = MorphologicalMemoryLayer(palace_dir)
    now_iso = "2026-12-01T12:00:00+00:00"
    with layer._get_conn() as conn:
        for nid in nodes:
            bp, sal, hlm = (salient_nodes or {}).get(nid, (0.0, 0.0, 1.0))
            wing = "sanctuary" if bp > 0 else "default"
            room = "character_memories" if bp > 0 else "general"
            sup_by = (superseded or {}).get(nid)
            conn.execute(
                """
                INSERT OR REPLACE INTO morpho_nodes(
                    drawer_id, wing, room, baseline_potential, salience,
                    half_life_multiplier, superseded_by, created_at, last_activated
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (nid, wing, room, bp, sal, hlm, sup_by, now_iso, now_iso),
            )
        for u, v, w in edges:
            for a, b in ((u, v), (v, u)):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO morpho_edges(
                        source_id, target_id, edge_type, polarity, weight,
                        status, provenance, rationale, created_at, last_reinforced
                    )
                    VALUES (?, ?, 'associative', 1, ?, 'open', 'hebbian', '', ?, ?)
                    """,
                    (a, b, float(w), now_iso, now_iso),
                )
        conn.commit()
    return layer


def _make_orchestrator_stub(agent_id: str, sm: SettingsManager) -> AmityOrchestrator:
    orch = object.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.telemetry_store = TelemetryStore(agent_id)
    orch.engram_manager = EngramManager(auto_reap=False)
    orch.mempalace_manager = SimpleNamespace(
        palace_path=paths.get_mempalace_dir(agent_id),
        morpho_layer=None,
    )
    orch.is_paused = False
    orch._is_sleep_cycle = False
    orch.cerebrum = Cerebrum(
        orchestrator=orch,
        settings_manager=sm,
        engram_manager=orch.engram_manager,
        agent_id=agent_id,
    )
    orch.organ_host = CognitiveOrganHost(
        agent_id=agent_id,
        engram_manager=orch.engram_manager,
        settings_manager=sm,
        orchestrator=orch,
        telemetry_store=orch.telemetry_store,
    )
    orch.organ_host.mount_all()
    return orch


# ---------------------------------------------------------------------------
# 1. Playbook Byte Cap, Blind-Spot Slot, Expiry, Quarantine & KV-Cache Prefix
# ---------------------------------------------------------------------------


def test_playbook_byte_caps_blind_spots_expiry_and_quarantine(isolated_env):
    agent_id = "pb_agent_1"
    pb = CognitivePlaybookManager(agent_id)

    # Empty playbook adds zero clutter on nominal wake
    assert pb.render_playbook(low_token_mode=False) == ""
    assert pb.render_playbook(low_token_mode=True) == ""
    assert pb.render_blind_spots_bytes() == 0

    # Length & domain validation
    with pytest.raises(ValueError, match="title"):
        pb.add_rule(title="x" * 81, heuristic="concise heuristic", domain="empathy")
    with pytest.raises(ValueError, match="heuristic"):
        pb.add_rule(title="Too long heuristic", heuristic="h" * 201, domain="empathy")
    with pytest.raises(ValueError, match="domain"):
        pb.add_rule(title="Bad domain", heuristic="valid", domain="astrology")

    # Add rules until hitting the 2048-byte hard ceiling
    added_ids = []
    for i in range(25):
        try:
            rec = pb.add_rule(
                title=f"Epistemic Rule {i:02d}",
                heuristic=f"Verify stated vs inferred intent before offering structured guidance on topic #{i:02d} ({'a' * 110}).",
                domain="empathy",
                falsifiable_hypothesis="Reduces S2 Mirror contradiction count over 7 cycles.",
                evidence_refs=[f"pred_{i}"],
                review_after_cycles=2 if i == 0 else 7,
            )
            added_ids.append(rec["rule_id"])
        except PlaybookBudgetError as exc:
            assert exc.projected_bytes > DEFAULT_MAX_BYTES
            assert exc.current_bytes <= DEFAULT_MAX_BYTES
            assert exc.max_bytes == DEFAULT_MAX_BYTES
            assert "retire" in str(exc).lower() or "compress" in str(exc).lower()
            break
    else:
        pytest.fail("Expected PlaybookBudgetError when exceeding 2048 UTF-8 bytes")

    assert len(added_ids) >= 5
    rendered_normal = pb.render_playbook(low_token_mode=False)
    assert len(rendered_normal.encode("utf-8")) <= DEFAULT_MAX_BYTES

    # Low-token-mode rendering strictly fits within 1024 UTF-8 bytes
    rendered_ltm = pb.render_playbook(low_token_mode=True)
    assert 0 < len(rendered_ltm.encode("utf-8")) <= LOW_TOKEN_MAX_BYTES

    # Retiring rules frees budget so a new rule can be added
    pb.retire_rule(added_ids[-1], reason="Superseded by tighter rule")
    pb.retire_rule(added_ids[-2], reason="Free space for blind spots")
    rec_new = pb.add_rule(
        title="Compact Rule",
        heuristic="Check contradiction neighbors before endorsing Beat 3 metaphors.",
        domain="memory",
        review_after_cycles=3,
    )
    assert rec_new["status"] == "active"

    # Compress a rule via revise_rule
    revised = pb.revise_rule(
        added_ids[0],
        heuristic="Separate stated facts from inferred intent before advising.",
        review_after_cycles=2,
    )
    assert revised["cycles_elapsed"] == 0
    assert revised["status"] == "active"

    # Active Epistemic Blind Spots slot: <= 400B normal, <= 200B low-token, deduplication
    bs1 = pb.record_blind_spot(
        "unverified_negative_claims",
        "Claimed '0 unread' without calling the authoritative channel unread tool first.",
    )
    # Deduplicates identical active blind spot
    bs1_dup = pb.record_blind_spot(
        "unverified_negative_claims",
        "Claimed '0 unread' without calling the authoritative channel unread tool first.",
    )
    assert bs1_dup["id"] == bs1["id"]

    # Fill blind spots until hitting 400B cap
    bs_ids = [bs1["id"]]
    for j in range(10):
        try:
            spot = pb.record_blind_spot(
                f"falsifier_{j}",
                f"Recurring blind spot pattern #{j} requiring explicit verification before asserting.",
            )
            bs_ids.append(spot["id"])
        except PlaybookBudgetError as exc:
            assert exc.scope == "blind_spots"
            assert exc.max_bytes == DEFAULT_BLIND_SPOTS_MAX_BYTES
            break
    else:
        pytest.fail("Expected PlaybookBudgetError when exceeding 400B blind-spot sub-budget")

    assert pb.render_blind_spots_bytes(low_token_mode=False) <= DEFAULT_BLIND_SPOTS_MAX_BYTES
    assert pb.render_blind_spots_bytes(low_token_mode=True) <= LOW_TOKEN_BLIND_SPOTS_MAX_BYTES
    assert len(pb.render_playbook(low_token_mode=False).encode("utf-8")) <= DEFAULT_MAX_BYTES
    assert len(pb.render_playbook(low_token_mode=True).encode("utf-8")) <= LOW_TOKEN_MAX_BYTES

    # Resolve a blind spot -> excluded from rendered output
    pb.resolve_blind_spot(bs1["id"], resolution_note="Added explicit tool verification step.")
    assert bs1["id"] not in pb.render_blind_spots(low_token_mode=False)

    # Sleep-cycle expiry: rule 0 has review_after_cycles=2
    due_1 = pb.advance_sleep_cycle()
    assert not any(r["rule_id"] == added_ids[0] for r in due_1)
    due_2 = pb.advance_sleep_cycle()
    assert any(r["rule_id"] == added_ids[0] and r["status"] == "under_review" for r in due_2)
    assert "[REVIEW DUE]" in pb.render_playbook(low_token_mode=False)

    # Corrupt playbook.json quarantines fail-closed
    with open(pb.playbook_path, "w", encoding="utf-8") as fh:
        fh.write("{corrupt-json!!!")
    with pytest.raises(RuntimeError, match="Corrupt playbook.json quarantined"):
        pb.load()
    quarantined = [
        fn for fn in os.listdir(pb.agent_dir)
        if fn.startswith("playbook.json.corrupt.")
    ]
    assert len(quarantined) == 1


def test_playbook_low_token_add_cap_and_static_prefix_kv_invariance(isolated_env):
    agent_id = "pb_kv_agent"
    sm = _make_settings(agent_id)
    orch = _make_orchestrator_stub(agent_id, sm)

    base_prompt = (
        "Layer 0 Immutable Identity\n"
        "Agent Manual Tier 1 Static Index\n\n"
        f"{MEMORY_BEGIN}\n"
        "--- Sanctuary Mirrors (S1..S3) ---\nSelf: steady\n\n"
        "--- Morphological Memory (Prospective Attractors) ---\n- Anchor A\n"
        f"{MEMORY_END}"
    )

    wake_ctx = OrganContext(
        agent_id=agent_id,
        turn_kind="wake_up",
        fatigue_ratio=0.1,
        low_token_mode=False,
    )
    bundle_before = orch.organ_host.collect_wake_fragments(wake_ctx)
    assert bundle_before.playbook_fragments == []
    prompt_before, _ = inject_organ_fragments_into_memory_block(
        base_prompt,
        interoception_fragments=bundle_before.interoception_fragments,
        playbook_fragments=bundle_before.playbook_fragments,
    )
    static_before, dyn_before = split_system_prompt_for_caching(prompt_before)
    sha_before = hashlib.sha256(static_before.encode("utf-8")).hexdigest()

    # Add a Playbook rule via PlaybookTool (Playbook_manage)
    pb_tool = orch.cerebrum.tools["Playbook"]
    res_str = pb_tool.execute(
        "manage",
        action="add",
        title="Verify Before Advising",
        heuristic="Separate stated facts from inferred motives when S2 tension rises.",
        domain="empathy",
        falsifiable_hypothesis="Reduces S2 prediction errors over 5 sleep cycles.",
        review_after_cycles=5,
    )
    res_obj = json.loads(res_str)
    assert res_obj["status"] == "added"

    bundle_after = orch.organ_host.collect_wake_fragments(wake_ctx)
    assert len(bundle_after.playbook_fragments) == 1
    assert "Verify Before Advising" in bundle_after.playbook_fragments[0]

    prompt_after, inj_stats = inject_organ_fragments_into_memory_block(
        base_prompt,
        interoception_fragments=bundle_after.interoception_fragments,
        playbook_fragments=bundle_after.playbook_fragments,
    )
    assert inj_stats["playbook_bytes"] > 0
    static_after, dyn_after = split_system_prompt_for_caching(prompt_after)
    sha_after = hashlib.sha256(static_after.encode("utf-8")).hexdigest()

    # Static prefix SHA-256 MUST be byte-identical!
    assert sha_after == sha_before
    assert "[Cognitive Playbook (Layer 0.5)]" not in static_after
    assert "[Cognitive Playbook (Layer 0.5)]" in dyn_after
    assert "Verify Before Advising" in dyn_after

    # Low-token-mode add rejects past 1024 bytes
    sm.set("core.low-token-mode", True)
    sm.save()
    hit_ltm_cap = False
    for i in range(15):
        out_s = pb_tool.execute(
            "manage",
            action="add",
            title=f"LTM Rule {i:02d}",
            heuristic=f"Short epistemic rule number {i:02d} checking sources carefully ({'z' * 95}).",
            domain="honesty",
        )
        if out_s.startswith("Error:") and "1024B" in out_s:
            hit_ltm_cap = True
            break
    assert hit_ltm_cap


# ---------------------------------------------------------------------------
# 2. Loop 2 Allowlist, Kernel Clamps, Cost-Exclusion & Single-Active Invariant
# ---------------------------------------------------------------------------


def test_self_experiment_allowlist_clamps_and_cost_exclusion(isolated_env):
    agent_id = "exp_policy_agent"
    sm = _make_settings(agent_id)
    eng = SelfExperimentEngine(agent_id, settings_manager=sm)

    # Cost-bearing & governance keys strictly rejected with PermissionError
    forbidden_keys = [
        ("core.somatic.token-usage-limit", 900000),
        ("core.somatic.session-token-cap", 800000),
        ("core.memory_budgets.total_chars", 50000),
        ("core.memory_budgets.sanctuary_max_chars", 20000),
        ("core.budget.rolling_daily_token_cap", 9999999),
        ("core.tools.terminal", True),
        ("core.identity_evolution.mode", "autonomous"),
        ("core.low-token-mode", False),
        ("core.morphological_memory.gamma", 0.9),  # not on allowlist
    ]
    for key, val in forbidden_keys:
        with pytest.raises(PermissionError):
            validate_experiment_param(key, val)
        with pytest.raises(PermissionError):
            eng.propose_experiment(param_key=key, candidate_value=val, hypothesis="should fail")

    # Out-of-clamp & wrong-type values strictly rejected with ValueError
    bad_values = [
        ("core.morphological_memory.eta", 50.0),
        ("core.morphological_memory.eta", 0.05),
        ("core.morphological_memory.eta", True),
        ("core.morphological_memory.decay_per_minute", 0.5),
        ("core.morphological_memory.decay_per_minute", 0.0001),
        ("core.morphological_memory.prospective_min_potential", 0.01),
        ("core.morphological_memory.prospective_min_potential", 0.95),
        ("core.morphological_memory.priming_sim_strong", 0.10),
        ("core.morphological_memory.priming_sim_strong", 0.99),
        ("core.morphological_memory.baseline_potential_enabled", "yes"),
        ("core.morphological_memory.surprise_plasticity_enabled", 1),
    ]
    for key, val in bad_values:
        with pytest.raises(ValueError):
            validate_experiment_param(key, val)

    # Corrupt self_experiment_state.json quarantines fail-closed
    os.makedirs(os.path.dirname(eng.state_path), exist_ok=True)
    with open(eng.state_path, "w", encoding="utf-8") as fh:
        fh.write("NOT JSON {{{")
    with pytest.raises(RuntimeError, match="Corrupt self_experiment_state.json quarantined"):
        eng.get_status()
    assert any(
        fn.startswith("self_experiment_state.json.corrupt.")
        for fn in os.listdir(eng.agent_dir)
    )


# ---------------------------------------------------------------------------
# 3. Deterministic Offline Replay Gate (0 LLM Calls), Single-Active & Live Tripwires
# ---------------------------------------------------------------------------


def test_offline_replay_all_params_zero_live_mutation_and_single_active(isolated_env):
    agent_id = "exp_replay_agent"
    sm = _make_settings(agent_id)
    palace_dir = paths.get_mempalace_dir(agent_id)
    ts = TelemetryStore(agent_id)

    # Seed a graph with 2 strong clusters (w=6.0) connected by 1 weak bridge (w=1.2) + pair (n7-n8).
    # Over 1440m decay: at baseline 0.002 -> 1.2 * 0.998^1440 = 0.067 >= 0.05 (bridge survives, giant=0.75);
    # at candidate 0.003 -> 1.2 * 0.997^1440 = 0.016 < 0.05 (bridge pruned, giant=0.375) while strong edges
    # (6.0 * 0.997^1440 = 0.079 >= 0.05) stay intact!
    _seed_morpho_graph(
        palace_dir,
        nodes=["n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8"],
        edges=[
            ("n1", "n2", 6.0),
            ("n2", "n3", 6.0),
            ("n1", "n3", 6.0),
            ("n4", "n5", 6.0),
            ("n5", "n6", 6.0),
            ("n4", "n6", 6.0),
            ("n3", "n4", 1.2),
            ("n7", "n8", 6.0),
        ],
        salient_nodes={"n2": (0.12, 0.70, 3.0), "n5": (0.12, 0.70, 3.0)},
        superseded={"n8": "n7"},
    )

    # Seed priming traces where raising priming_sim_strong from 0.45 -> 0.60 eliminates false positives
    for sim, used, fp, did in [
        (0.72, True, False, "d_good_1"),
        (0.68, True, False, "d_good_2"),
        (0.64, True, False, "d_good_3"),
        (0.50, False, True, "d_noise_1"),
        (0.48, False, True, "d_noise_2"),
        (0.46, False, True, "d_noise_3"),
    ]:
        ts.record_priming_event(
            fired=True,
            used=used,
            false_positive=fp,
            cue_count=1,
            char_count=120,
            max_similarity=sim,
            max_potential=sim * 0.42,
            drawer_id=did,
        )

    eng = SelfExperimentEngine(agent_id, settings_manager=sm, telemetry_store=ts, palace_path=palace_dir)
    live_db = os.path.join(palace_dir, "morpho_graph.db")
    db_sha_before = _sha256_file(live_db)
    settings_sha_before = _sha256_file(sm.settings_file)

    # Replay 1: priming_sim_strong 0.45 -> 0.60 passes deterministically (0 LLM calls)
    rep_priming_1 = eng.run_offline_replay("core.morphological_memory.priming_sim_strong", 0.60)
    rep_priming_2 = eng.run_offline_replay("core.morphological_memory.priming_sim_strong", 0.60)
    assert rep_priming_1["llm_calls"] == 0
    assert rep_priming_1["passed"] is True
    assert rep_priming_1["replay_hash"] == rep_priming_2["replay_hash"]
    assert rep_priming_1["deltas"]["priming_precision_delta"] > 0

    # Replay 2: priming_sim_strong 0.45 -> 0.30 regresses precision -> fails honestly
    rep_priming_bad = eng.run_offline_replay("core.morphological_memory.priming_sim_strong", 0.30)
    assert rep_priming_bad["passed"] is False

    # Replay 3: decay_per_minute (0.002 -> 0.003 prunes weak 1.2 bridge, cutting giant_component 0.75 -> 0.375)
    rep_decay = eng.run_offline_replay("core.morphological_memory.decay_per_minute", 0.003)
    assert rep_decay["llm_calls"] == 0
    assert rep_decay["passed"] is True
    assert rep_decay["deltas"]["giant_component_delta"] < 0

    # Replay 4: boolean toggle baseline_potential_enabled (False -> True lifts Sanctuary salient attractor signal)
    rep_bp = eng.run_offline_replay("core.morphological_memory.baseline_potential_enabled", True)
    assert rep_bp["llm_calls"] == 0
    assert rep_bp["passed"] is True
    assert rep_bp["deltas"]["mean_potential_delta"] > 0

    # Replay 5: boolean toggle surprise_plasticity_enabled (False -> True) & eta (1.0 -> 1.5)
    rep_sp = eng.run_offline_replay("core.morphological_memory.surprise_plasticity_enabled", True)
    assert rep_sp["llm_calls"] == 0
    assert isinstance(rep_sp["passed"], bool)
    rep_eta = eng.run_offline_replay("core.morphological_memory.eta", 1.5)
    assert rep_eta["llm_calls"] == 0
    assert isinstance(rep_eta["passed"], bool)

    # Replay 6: prospective_min_potential
    # Overly high threshold (0.55) collapses attractors -> rejected honestly;
    # calibrated threshold (0.24 vs baseline 0.15) filters noisy traces while keeping attractors!
    rep_pmp_collapse = eng.run_offline_replay("core.morphological_memory.prospective_min_potential", 0.55)
    assert rep_pmp_collapse["passed"] is False
    rep_pmp = eng.run_offline_replay(
        "core.morphological_memory.prospective_min_potential",
        0.24,
        baseline_override=0.15,
    )
    assert rep_pmp["llm_calls"] == 0
    assert rep_pmp["passed"] is True, (rep_pmp["reasons"], rep_pmp["baseline_metrics"], rep_pmp["candidate_metrics"])

    # ZERO mutation of live morpho_graph.db and settings.json from offline replays!
    assert _sha256_file(live_db) == db_sha_before
    assert _sha256_file(sm.settings_file) == settings_sha_before

    # Failed pre-activation replay rejects proposal with ZERO live settings mutation
    rej = eng.propose_experiment(
        param_key="core.morphological_memory.priming_sim_strong",
        candidate_value=0.30,
        hypothesis="Lower threshold to 0.30",
        horizon_sleep_cycles=4,
    )
    assert rej["activated"] is False
    assert rej["status"] == "rejected"
    assert sm.get("core.morphological_memory.priming_sim_strong") == 0.45

    # Passing replay activates experiment & updates ONLY the single allowlisted key
    act = eng.propose_experiment(
        param_key="core.morphological_memory.priming_sim_strong",
        candidate_value=0.60,
        hypothesis="Raise priming_sim_strong to 0.60 to cut noisy cues.",
        horizon_sleep_cycles=5,
    )
    assert act["activated"] is True
    assert sm.get("core.morphological_memory.priming_sim_strong") == 0.60

    # Single-active-experiment invariant blocks a second concurrent proposal
    with pytest.raises(RuntimeError, match="already active"):
        eng.propose_experiment(
            param_key="core.morphological_memory.baseline_potential_enabled",
            candidate_value=True,
            hypothesis="Second concurrent experiment should fail",
        )

    # low-token-mode cleanly pauses cycle counting without auto-promoting
    sm.set("core.low-token-mode", True)
    sm.save()
    ev_paused = eng.evaluate_live_tripwires(advance_cycle=True)
    assert ev_paused["active"] is True
    assert ev_paused["paused_low_token"] is True
    assert ev_paused["cycles_elapsed"] == 0

    # Unpausing low-token-mode resumes cycle counting
    sm.set("core.low-token-mode", False)
    sm.save()
    ev_active = eng.evaluate_live_tripwires(advance_cycle=True)
    assert ev_active["active"] is True
    assert ev_active["paused_low_token"] is False
    assert ev_active["cycles_elapsed"] == 1

    # Concluding when post-trial replay passes -> promoted!
    conc = eng.conclude_experiment(lesson="Higher similarity gate eliminated noisy cues cleanly.")
    assert conc["promoted"] is True
    assert conc["status"] == "promoted"
    assert sm.get("core.morphological_memory.priming_sim_strong") == 0.60


def test_live_safety_tripwires_and_post_replay_auto_rollback(isolated_env):
    agent_id = "exp_tripwire_agent"
    sm = _make_settings(agent_id)
    palace_dir = paths.get_mempalace_dir(agent_id)
    ts = TelemetryStore(agent_id)

    # Seed healthy baseline graph (giant_component = 3/6 = 0.50, orphan = 0.0) + priming traces
    _seed_morpho_graph(
        palace_dir,
        nodes=["a1", "a2", "a3", "b1", "b2", "b3"],
        edges=[
            ("a1", "a2", 1.5),
            ("a2", "a3", 1.5),
            ("b1", "b2", 1.5),
            ("b2", "b3", 1.5),
        ],
    )
    for sim, used, fp, did in [
        (0.75, True, False, "p1"),
        (0.70, True, False, "p2"),
        (0.66, True, False, "p3"),
        (0.48, False, True, "p4"),
        (0.46, False, True, "p5"),
    ]:
        ts.record_priming_event(
            fired=True,
            used=used,
            false_positive=fp,
            cue_count=1,
            char_count=90,
            max_similarity=sim,
            drawer_id=did,
        )
    # Seed baseline calibration Brier (~0.10)
    for _ in range(3):
        ts.record_calibration_event(basis="inferred", sphere_level=2, outcome_score=0.9, brier_score=0.10)

    eng = SelfExperimentEngine(agent_id, settings_manager=sm, telemetry_store=ts, palace_path=palace_dir)
    pre_settings_snapshot = json.loads(open(sm.settings_file, "r", encoding="utf-8").read())

    # Activate experiment
    act = eng.propose_experiment(
        param_key="core.morphological_memory.priming_sim_strong",
        candidate_value=0.60,
        hypothesis="Test hairball tripwire auto-rollback.",
        horizon_sleep_cycles=4,
    )
    assert act["activated"] is True
    assert sm.get("core.morphological_memory.priming_sim_strong") == 0.60

    # Simulate live hairball pathology: connect all 6 nodes -> giant_component_ratio = 1.0 > 0.85
    _seed_morpho_graph(
        palace_dir,
        nodes=["a1", "a2", "a3", "b1", "b2", "b3"],
        edges=[
            ("a1", "a2", 2.0),
            ("a2", "a3", 2.0),
            ("a3", "b1", 2.0),
            ("b1", "b2", 2.0),
            ("b2", "b3", 2.0),
        ],
    )

    trip = eng.evaluate_live_tripwires(advance_cycle=True)
    assert trip["tripwire_fired"] is True
    assert trip["status"] == "auto_reverted"
    assert "graph_hairball" in trip["tripwire_reason"]
    assert sm.get("core.morphological_memory.priming_sim_strong") == 0.45
    assert json.loads(open(sm.settings_file, "r", encoding="utf-8").read()) == pre_settings_snapshot

    # Restore healthy graph, start new experiment, then simulate Brier degradation tripwire
    _seed_morpho_graph(
        palace_dir,
        nodes=["a1", "a2", "a3", "b1", "b2", "b3"],
        edges=[
            ("a1", "a2", 1.5),
            ("a2", "a3", 1.5),
            ("b1", "b2", 1.5),
            ("b2", "b3", 1.5),
        ],
    )
    act2 = eng.propose_experiment(
        param_key="core.morphological_memory.priming_sim_strong",
        candidate_value=0.60,
        hypothesis="Test Brier calibration drop tripwire.",
        horizon_sleep_cycles=4,
    )
    assert act2["activated"] is True

    # Inject severe calibration errors pushing mean_brier delta > 0.15
    for _ in range(8):
        ts.record_calibration_event(basis="inferred", sphere_level=2, outcome_score=0.0, brier_score=0.80)

    trip2 = eng.evaluate_live_tripwires(advance_cycle=False)
    assert trip2["tripwire_fired"] is True
    assert trip2["status"] == "auto_reverted"
    assert "calibration_degradation" in trip2["tripwire_reason"]
    assert sm.get("core.morphological_memory.priming_sim_strong") == 0.45

    # Test post-trial offline replay failure -> automatic revert on conclude!
    ts2 = TelemetryStore("exp_post_fail_agent")
    sm2 = _make_settings("exp_post_fail_agent")
    palace2 = paths.get_mempalace_dir("exp_post_fail_agent")
    _seed_morpho_graph(
        palace2,
        nodes=["x1", "x2", "x3", "y1", "y2", "y3"],
        edges=[("x1", "x2", 1.5), ("x2", "x3", 1.5), ("y1", "y2", 1.5), ("y2", "y3", 1.5)],
    )
    for sim, used, fp, did in [
        (0.75, True, False, "q1"),
        (0.70, True, False, "q2"),
        (0.48, False, True, "q3"),
    ]:
        ts2.record_priming_event(fired=True, used=used, false_positive=fp, max_similarity=sim, drawer_id=did)
    eng2 = SelfExperimentEngine("exp_post_fail_agent", settings_manager=sm2, telemetry_store=ts2, palace_path=palace2)
    assert eng2.propose_experiment(
        param_key="core.morphological_memory.priming_sim_strong",
        candidate_value=0.60,
        hypothesis="Will fail post-trial replay after new traces arrive.",
    )["activated"] is True
    # New traces show high-similarity cues became false positives while 0.50 cues were useful!
    for sim, used, fp, did in [
        (0.50, True, False, "q4"),
        (0.52, True, False, "q5"),
        (0.54, True, False, "q6"),
        (0.72, False, True, "q7"),
        (0.74, False, True, "q8"),
        (0.76, False, True, "q9"),
    ]:
        ts2.record_priming_event(fired=True, used=used, false_positive=fp, max_similarity=sim, drawer_id=did)

    conc2 = eng2.conclude_experiment(lesson="Should revert because post-trial replay fails.")
    assert conc2["promoted"] is False
    assert conc2["status"] == "reverted"
    assert sm2.get("core.morphological_memory.priming_sim_strong") == 0.45


# ---------------------------------------------------------------------------
# 4. Telemetry Store (13 Tables + Migration), Multi-Pillar Engram & Facades
# ---------------------------------------------------------------------------


def test_telemetry_13_tables_migration_engram_discovery_and_facades(isolated_env):
    # 1. Verify idempotent ALTER TABLE migration on legacy priming_events table
    legacy_db = os.path.join(paths.get_base_dir_for("legacy_tel_agent"), "telemetry.db")
    os.makedirs(os.path.dirname(legacy_db), exist_ok=True)
    with sqlite3.connect(legacy_db) as conn:
        conn.execute(
            """
            CREATE TABLE priming_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                day_utc TEXT NOT NULL,
                fired INTEGER NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                cue_count INTEGER NOT NULL DEFAULT 0,
                char_count INTEGER NOT NULL DEFAULT 0,
                organ_id TEXT NOT NULL DEFAULT 'core_mempalace'
            )
            """
        )
        conn.commit()

    ts = TelemetryStore("legacy_tel_agent", db_path=legacy_db)
    with sqlite3.connect(legacy_db) as conn:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        cols = {r[1] for r in conn.execute("PRAGMA table_info(priming_events)").fetchall()}

    expected_tables = {
        "telemetry_meta",
        "priming_events",
        "graph_snapshots",
        "sleep_events",
        "token_consumption",
        "truncation_events",
        "organ_metrics",
        "bridge_novelty_distributions",
        "calibration_events",
        "deliberation_events",
        "turn_metrics",
        "sleep_metrics",
        "experiment_runs",
    }
    assert len(expected_tables) == 13
    assert expected_tables.issubset(tables)
    assert {"false_positive", "max_similarity", "max_potential", "drawer_id_hash"}.issubset(cols)

    # Record priming, turn, sleep, experiment, and mark false positive
    ts.record_priming_event(fired=True, used=False, cue_count=1, char_count=100, drawer_id="drawer_fp_1", max_similarity=0.52)
    assert ts.mark_priming_false_positive("drawer_fp_1") is True
    assert ts.mark_priming_false_positive("drawer_unknown") is False
    ts.record_turn_metric(turn_kind="user", fatigue_ratio=0.25, priming_shown=1, priming_fp=1)
    ts.record_sleep_metric(fatigue_at_sleep=0.62, beats_completed=3, stm_archived_count=4, stm_spillover_ratio=0.2, playbook_due_count=1)
    ts.record_experiment_run(
        experiment_id="exp_diag_1",
        param_key="core.morphological_memory.eta",
        baseline_value=1.0,
        candidate_value=1.2,
        status="promoted",
        replay_passed=True,
    )
    report = ts.format_diagnostic_report(days=7)
    assert "Priming Utility:" in report
    assert "Experiments:" in report

    # 2. Verify Tier 0 discovery (48 built-ins), shim parity, capability facades, and Tier 4 manual
    agent_id = "step14_engram_agent"
    sm = _make_settings(agent_id)
    orch = _make_orchestrator_stub(agent_id, sm)

    t0 = orch.engram_manager.discover_tier(EngramTier.SYSTEM)
    assert "rsi_playbook_experiments" in t0
    assert len(t0) == 49
    manifest = t0["rsi_playbook_experiments"][1]
    assert manifest["version"] == "0.4.1"
    assert manifest["system_protected"] is False
    assert set(manifest["required_capabilities"]) == {"memory_read", "memory_write", "deliberation"}
    assert orch.engram_manager.load_entrypoint(agent_id, "rsi_playbook_experiments", "engram.tool:PlaybookTool") is ShimPlaybookTool
    assert orch.engram_manager.load_entrypoint(agent_id, "rsi_playbook_experiments", "engram.tool:SelfExperimentTool") is ShimSelfExperimentTool

    # Capability-Scoped Facade Invariant
    pb_tool = orch.cerebrum.tools["Playbook"]
    exp_tool = orch.cerebrum.tools["SelfExperiment"]
    assert pb_tool.orchestrator is None and pb_tool.facade is not None
    assert exp_tool.orchestrator is None and exp_tool.facade is not None
    assert pb_tool.sleep_exempt is True
    assert exp_tool.sleep_exempt is False

    restricted_facade = create_engram_facade(
        orchestrator=orch,
        settings_manager=sm,
        agent_id=agent_id,
        tier=EngramTier.AGENT_PRIVATE,
        granted_capabilities=("memory_read",),
    )
    # Read-only works with memory_read, mutating raises PermissionError
    assert isinstance(restricted_facade.playbook_manage(action="list"), dict)
    with pytest.raises(PermissionError):
        restricted_facade.playbook_manage(action="add", title="Denied", heuristic="Should fail")
    with pytest.raises(PermissionError):
        restricted_facade.self_experiment_manage(action="propose", param_key="core.morphological_memory.eta", candidate_value=1.2, hypothesis="x")

    # Dynamic Tier 4 manual topic 'rsi_playbook'
    index_text = orch.cerebrum.read_manual("index")
    assert "`rsi_playbook`" in index_text
    manual_text = orch.cerebrum.read_manual("rsi_playbook")
    assert "Playbook_manage" in manual_text
    assert "SelfExperiment_manage" in manual_text
    assert "Playbook_manage" in orch.cerebrum.read_manual("playbook")
    sys_decls = orch.cerebrum.tools["System"].get_tool_declarations()
    read_man_decl = next(d for d in sys_decls if d["name"] == "System_read_manual")
    assert "rsi_playbook" in read_man_decl["parameters"]["properties"]["topic"]["enum"]

    # Tool action flag_priming_fp via SelfExperimentTool
    orch.telemetry_store.record_priming_event(fired=True, used=False, drawer_id="d_noisy_99", max_similarity=0.47)
    fp_res = json.loads(exp_tool.execute("manage", action="flag_priming_fp", drawer_id="d_noisy_99"))
    assert fp_res["flagged"] is True


# ---------------------------------------------------------------------------
# 5. Strict Cross-Agent Isolation & .oaa Manifest v4 Continuity
# ---------------------------------------------------------------------------


def test_cross_agent_isolation_and_oaa_v4_backup_restore(isolated_env, tmp_path):
    agent_a = "iso_agent_alpha"
    agent_b = "iso_agent_beta"

    sm_a = _make_settings(agent_a, **{"core.agent.uid": generate_agent_uid()})
    sm_b = _make_settings(agent_b, **{"core.agent.uid": generate_agent_uid()})
    ts_a = TelemetryStore(agent_a)
    ts_b = TelemetryStore(agent_b)

    pb_a = CognitivePlaybookManager(agent_a)
    pb_b = CognitivePlaybookManager(agent_b)

    # Cross-agent caller_agent_id strictly denied
    with pytest.raises(PermissionError):
        pb_a.add_rule(title="Cross", heuristic="Should fail", caller_agent_id=agent_b)

    pb_a.add_rule(
        title="Alpha Heuristic",
        heuristic="Verify assumptions before editing shared schedules.",
        domain="workflow",
        caller_agent_id=agent_a,
    )
    pb_a.record_blind_spot("unverified_negative_claims", "Check channel unread before saying 0 unread.")

    # Agent B playbook remains completely empty & untouched
    assert pb_b.list_rules() == []
    assert pb_b.render_playbook() == ""
    assert not os.path.exists(pb_b.playbook_path)

    # Run a SelfExperiment on Agent A -> Agent B settings/telemetry/state untouched
    palace_a = paths.get_mempalace_dir(agent_a)
    _seed_morpho_graph(
        palace_a,
        nodes=["a1", "a2", "a3", "a4", "a5", "a6"],
        edges=[("a1", "a2", 1.5), ("a2", "a3", 1.5), ("a4", "a5", 1.5), ("a5", "a6", 1.5)],
    )
    for sim, used, fp, did in [
        (0.75, True, False, "da1"),
        (0.70, True, False, "da2"),
        (0.66, True, False, "da3"),
        (0.47, False, True, "da4"),
        (0.46, False, True, "da5"),
    ]:
        ts_a.record_priming_event(fired=True, used=used, false_positive=fp, max_similarity=sim, drawer_id=did)

    eng_a = SelfExperimentEngine(agent_a, settings_manager=sm_a, telemetry_store=ts_a, palace_path=palace_a)
    with pytest.raises(PermissionError):
        eng_a.run_offline_replay("core.morphological_memory.priming_sim_strong", 0.60, caller_agent_id=agent_b)

    b_settings_before = _sha256_file(sm_b.settings_file)
    act = eng_a.propose_experiment(
        param_key="core.morphological_memory.priming_sim_strong",
        candidate_value=0.60,
        hypothesis="Alpha-only priming threshold tuning.",
        caller_agent_id=agent_a,
    )
    assert act["activated"] is True
    assert sm_a.get("core.morphological_memory.priming_sim_strong") == 0.60
    assert sm_b.get("core.morphological_memory.priming_sim_strong") == 0.45
    assert _sha256_file(sm_b.settings_file) == b_settings_before
    assert not os.path.exists(paths.get_self_experiment_state_path(agent_b))
    assert ts_b.get_experiment_summary()["total_runs"] == 0

    # Verify .oaa Manifest v4 backup & restore continuity for playbook.json, self_experiment_state.json & telemetry.db
    assert "playbook.json" in CORE_MEMORY_INVENTORY
    assert "self_experiment_state.json" in CORE_MEMORY_INVENTORY

    # Seed minimal required backup inventory files for Agent A
    agent_a_dir = paths.get_base_dir_for(agent_a)
    with open(os.path.join(agent_a_dir, "identity.txt"), "w", encoding="utf-8") as fh:
        fh.write("Alpha identity")
    with open(os.path.join(agent_a_dir, "trajectory.json"), "w", encoding="utf-8") as fh:
        json.dump({"aspirations": []}, fh)
    with sqlite3.connect(os.path.join(agent_a_dir, "pulses.db")) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS pulses (id INTEGER PRIMARY KEY)")
        conn.commit()

    archive_dir = tmp_path / "backups"
    archive_dir.mkdir(parents=True, exist_ok=True)
    oaa_path = create_agent_backup(agent_a, destination_dir=str(archive_dir))
    assert os.path.isfile(oaa_path)

    info = inspect_backup(oaa_path)
    assert info["valid"] is True
    assert info.get("manifest_version") == 4

    # Verify full snapshot restore into an isolated target directory preserves all Step 14 files
    restore_dir = tmp_path / "restored_alpha"
    v_res = verify_snapshot_restore(oaa_path, target_dir=str(restore_dir))
    assert v_res["valid"] is True, v_res

    restored_pb_path = os.path.join(str(restore_dir), "playbook.json")
    restored_exp_path = os.path.join(str(restore_dir), "self_experiment_state.json")
    restored_tel_path = os.path.join(str(restore_dir), "telemetry.db")
    assert os.path.isfile(restored_pb_path)
    assert os.path.isfile(restored_exp_path)
    assert os.path.isfile(restored_tel_path)

    pb_restored = CognitivePlaybookManager("restored_alpha", playbook_path=restored_pb_path)
    assert len(pb_restored.list_rules()) == 1
    assert pb_restored.list_rules()[0]["title"] == "Alpha Heuristic"
    assert len(pb_restored.list_blind_spots()) == 1

    ts_restored = TelemetryStore("restored_alpha", db_path=restored_tel_path)
    assert ts_restored.get_experiment_summary()["active_count"] == 1
    with open(restored_exp_path, "r", encoding="utf-8") as fh:
        restored_exp_data = json.load(fh)
    assert restored_exp_data["active"]["param_key"] == "core.morphological_memory.priming_sim_strong"


def test_abort_shadow_audit_blind_spot_hook_and_organ_due_reviews(isolated_env):
    agent_id = "step14_hooks_agent"
    sm = _make_settings(agent_id)
    orch = _make_orchestrator_stub(agent_id, sm)

    # Add a rule with review_after_cycles=1 and verify DefaultPlaybookOrgan.get_due_reviews()
    pb = orch.get_cognitive_playbook()
    pb.add_rule(
        title="Check Counter-Evidence",
        heuristic="Verify falsifiers before closing an open inquiry.",
        domain="deliberation",
        review_after_cycles=1,
    )
    playbook_organs = orch.organ_host.get_organs("playbook")
    assert len(playbook_organs) == 1
    assert playbook_organs[0].get_due_reviews() == []

    pb.advance_sleep_cycle()
    due = playbook_organs[0].get_due_reviews()
    assert len(due) == 1
    assert due[0]["title"] == "Check Counter-Evidence"

    # Shadow Audit high-severity findings feed Active Epistemic Blind Spots without touching Layer 0
    fake_audit = {
        "skipped_reason": "",
        "findings": [
            {
                "falsifier_id": "unverified_negative_claims",
                "severity": "high",
                "summary": "Asserted zero unread messages without running channel check tool.",
            },
            {
                "falsifier_id": "fatigue_clustered_shortcuts",
                "severity": "low",
                "summary": "Low severity finding ignored when min_severity='high'.",
            },
        ],
    }
    identity_path = os.path.join(paths.get_mempalace_dir(agent_id), "identity.txt")
    identity_before = _sha256_file(identity_path) if os.path.exists(identity_path) else None
    added_spots = orch.record_shadow_audit_blind_spots(fake_audit, min_severity="high")
    assert len(added_spots) == 1
    assert added_spots[0]["falsifier_id"] == "unverified_negative_claims"
    identity_after = _sha256_file(identity_path) if os.path.exists(identity_path) else None
    assert identity_after == identity_before

    # Manual abort restores exact pre-experiment settings checkpoint atomically
    palace_dir = paths.get_mempalace_dir(agent_id)
    _seed_morpho_graph(
        palace_dir,
        nodes=["m1", "m2", "m3", "m4", "m5", "m6"],
        edges=[("m1", "m2", 1.5), ("m2", "m3", 1.5), ("m4", "m5", 1.5), ("m5", "m6", 1.5)],
    )
    for sim, used, fp, did in [
        (0.75, True, False, "ab1"),
        (0.70, True, False, "ab2"),
        (0.66, True, False, "ab3"),
        (0.47, False, True, "ab4"),
    ]:
        orch.telemetry_store.record_priming_event(
            fired=True, used=used, false_positive=fp, max_similarity=sim, drawer_id=did
        )

    exp_tool = orch.cerebrum.tools["SelfExperiment"]
    prop_res = json.loads(
        exp_tool.execute(
            "manage",
            action="propose",
            param_key="core.morphological_memory.priming_sim_strong",
            candidate_value="0.60",
            hypothesis="Test manual abort rollback.",
            horizon_sleep_cycles=3,
        )
    )
    assert prop_res["activated"] is True
    assert sm.get("core.morphological_memory.priming_sim_strong") == 0.60

    abort_res = json.loads(exp_tool.execute("manage", action="abort", reason="Changing focus."))
    assert abort_res["aborted"] is True
    assert abort_res["restored_value"] == 0.45
    assert sm.get("core.morphological_memory.priming_sim_strong") == 0.45


# ---------------------------------------------------------------------------
# 6. Gate C Live Integration Regression Tests (v0.4.1)
# ---------------------------------------------------------------------------


def test_select_canonical_probes_live_ok_setpoints_and_incident_coact(isolated_env):
    """Regression: live morpho_setpoints use status='ok' (not 'active'), >3 targets,
    and co-activation pairs must prefer edges incident to probe_targets over disconnected islands."""
    agent_id = "gate_c_setpoints_agent"
    sm = _make_settings(agent_id)
    palace_dir = paths.get_mempalace_dir(agent_id)
    ts = TelemetryStore(agent_id)

    # Seed setpoint cluster (s1..s6 -> connected to salient neighbours a1..a3)
    # PLUS a disconnected lower-weight island (i1..i4 with weight 0.12) that would
    # previously have hijacked coact_pairs and produced zero sensitivity on probe_targets.
    layer = _seed_morpho_graph(
        palace_dir,
        nodes=[
            "s1", "s2", "s3", "s4", "s5", "s6",
            "a1", "a2", "a3",
            "empty_node",
            "i1", "i2", "i3", "i4",
        ],
        edges=[
            # Setpoint cluster boundary edges (higher weight than disconnected island)
            ("s1", "a1", 0.90),
            ("s2", "a1", 1.10),
            ("s3", "a2", 1.00),
            ("s4", "a2", 1.20),
            ("s5", "a3", 1.30),
            ("s6", "a3", 1.40),
            ("a1", "a2", 0.80),
            ("a2", "a3", 0.80),
            # Disconnected island with lower edge weights (must NOT steal coact_pairs)
            ("i1", "i2", 0.12),
            ("i2", "i3", 0.12),
            ("i3", "i4", 0.12),
        ],
        salient_nodes={
            "a1": (0.12, 0.70, 3.0),
            "a2": (0.12, 0.70, 3.0),
            "a3": (0.10, 0.60, 2.0),
        },
    )

    # Live MorphologicalMemoryLayer.upsert_setpoint writes status='ok' and 'empty'
    layer.upsert_setpoint("goal_01", "h1", ["s1", "s2"], status="ok")
    layer.upsert_setpoint("goal_02", "h2", ["s3", "s4", "deleted_stale_node"], status="ok")
    layer.upsert_setpoint("goal_03", "h3", ["s5", "s2"], status="ok")  # duplicate s2 deduplicated
    layer.upsert_setpoint("goal_04", "h4", ["empty_node"], status="empty")  # excluded
    # Backward compat: synthetic/legacy rows with status='active' or NULL still work
    with layer._get_conn() as conn:
        conn.execute(
            """
            INSERT INTO morpho_setpoints(goal_key, text_hash, target_drawers_json, explicit_drawers_json, corpus_revision, status, updated_at)
            VALUES ('goal_05', 'h5', ?, '[]', 0, 'active', '2026-12-01T12:00:00+00:00')
            """,
            (json.dumps(["s6"]),),
        )
        conn.commit()

    probes_1, coact_1 = _select_canonical_probes(layer)
    probes_2, coact_2 = _select_canonical_probes(layer)
    assert probes_1 == probes_2
    assert coact_1 == coact_2

    # Must collect ALL 6 unique valid ok/active targets (>3, preserving goal_key ASC order),
    # excluding 'empty' status and non-existent drawer IDs
    assert probes_1 == ["s1", "s2", "s3", "s4", "s5", "s6"]
    assert "empty_node" not in probes_1
    assert "deleted_stale_node" not in probes_1

    # All coact_pairs must be incident to probe_targets (never the lower-weight disconnected island)
    target_set = set(probes_1)
    assert len(coact_1) == 3
    for u, v in coact_1:
        assert (u in target_set) != (v in target_set), f"Expected boundary edge touching probe_targets, got {(u, v)}"
        assert not ({u, v} & {"i1", "i2", "i3", "i4"})

    # Verify offline replay on live-status setpoints produces real non-zero attractors and
    # genuine sensitivity to baseline_potential_enabled & surprise_plasticity_enabled
    eng = SelfExperimentEngine(agent_id, settings_manager=sm, telemetry_store=ts, palace_path=palace_dir)
    rep_bp = eng.run_offline_replay("core.morphological_memory.baseline_potential_enabled", True)
    assert rep_bp["llm_calls"] == 0
    assert rep_bp["baseline_metrics"]["attractor_count"] > 0
    assert rep_bp["candidate_metrics"]["attractor_count"] > 0
    assert rep_bp["deltas"]["mean_potential_delta"] > 0.0
    assert rep_bp["passed"] is True

    rep_sp = eng.run_offline_replay("core.morphological_memory.surprise_plasticity_enabled", True)
    assert rep_sp["llm_calls"] == 0
    assert rep_sp["baseline_metrics"]["attractor_count"] > 0
    assert rep_sp["candidate_metrics"]["attractor_count"] > 0
    assert rep_sp["deltas"]["mean_potential_delta"] != 0.0

    # Verify realistic cap (64) when >64 unique ok setpoint targets exist
    cap_palace = paths.get_mempalace_dir("gate_c_cap_agent")
    many_nodes = [f"d_{idx:03d}" for idx in range(75)]
    cap_layer = _seed_morpho_graph(
        cap_palace,
        nodes=many_nodes,
        edges=[("d_000", "d_074", 1.0)],
    )
    cap_layer.upsert_setpoint("goal_many", "hm", many_nodes[:70], status="ok")
    cap_probes, _ = _select_canonical_probes(cap_layer)
    assert len(cap_probes) == MAX_CANONICAL_PROBE_TARGETS == 64
    assert cap_probes == many_nodes[:64]


def test_orchestrator_priming_trace_extraction_and_telemetry_recording(isolated_env):
    """Regression: orchestrator must extract dense_sim/potential from prime_for_input_with_trace()
    fired_drawers & near_misses (with regex fallback) instead of logging 0.0/0.0."""
    agent_id = "gate_c_priming_trace_agent"
    sm = _make_settings(agent_id)
    ts = TelemetryStore(agent_id)

    # 1. Real prime_for_input_with_trace() fired turn (primary dense_sim + highway potential)
    def _dense_fired(query, k):
        return [
            {
                "drawer_id": "drawer_primary_1",
                "score": 0.6625,
                "content": "Deployment checklist verified for sanctuary memory updates.",
                "source_file": "session_a.txt",
            },
            {
                "drawer_id": "drawer_runnerup_2",
                "score": 0.41,
                "content": "Secondary note about sanctuary memory updates.",
                "source_file": "session_b.txt",
            },
        ]

    def _bm25_fired(query, k):
        return [{"drawer_id": "drawer_primary_1"}]

    def _relax_fired(seeds, k):
        return [("drawer_highway_3", 0.4125)]

    def _hydrate(did):
        return {
            "drawer_id": did,
            "content": "Related cross-session highway context for deployment checklist.",
            "source_file": "session_c.txt",
        }

    hint_fired, trace_fired = prime_for_input_with_trace(
        "Tell me about the deployment checklist and sanctuary notes",
        dense_search_fn=_dense_fired,
        bm25_search_fn=_bm25_fired,
        morpho_relax_fn=_relax_fired,
        hydrate_fn=_hydrate,
    )
    assert hint_fired
    assert trace_fired["fired"] is True
    sim_f, pot_f = AmityOrchestrator._extract_priming_trace_scores(
        trace_fired, priming_hint=hint_fired, fired=True
    )
    assert sim_f == pytest.approx(0.6625, abs=1e-4)
    assert pot_f == pytest.approx(0.4125, abs=1e-4)

    # 2. Real prime_for_input_with_trace() silent turn (near_misses dense_sim)
    def _dense_silent(query, k):
        return [
            {
                "drawer_id": "drawer_nearmiss_1",
                "score": 0.382,
                "content": "Sub-threshold near miss memory about deployment checklist.",
                "source_file": "session_d.txt",
            }
        ]

    hint_silent, trace_silent = prime_for_input_with_trace(
        "Tell me about the deployment checklist and sanctuary notes",
        dense_search_fn=_dense_silent,
        bm25_search_fn=lambda q, k: [],
    )
    assert hint_silent == ""
    assert trace_silent["fired"] is False
    sim_s, pot_s = AmityOrchestrator._extract_priming_trace_scores(
        trace_silent, priming_hint="", fired=False
    )
    assert sim_s == pytest.approx(0.382, abs=1e-4)
    assert pot_s == 0.0

    # 3. Defensive regex fallback when _last_priming_trace is absent or lacks scores,
    #    plus backward compatibility with legacy surfaced/sim/similarity keys
    fallback_hint = (
        "[Morphological Resonance — Partial Pre-Conscious Hint]:\n"
        "- [Drawer #d_fb_1] (sim=0.71, kw) Primary hint\n"
        "- [Drawer #d_fb_2] (highway V=0.39) Companion highway"
    )
    assert AmityOrchestrator._extract_priming_trace_scores(
        None, priming_hint=fallback_hint, fired=True
    ) == (pytest.approx(0.71, abs=1e-4), pytest.approx(0.39, abs=1e-4))
    assert AmityOrchestrator._extract_priming_trace_scores(
        {"surfaced": [{"sim": 0.58, "potential": 0.34}]}, priming_hint="", fired=True
    ) == (pytest.approx(0.58, abs=1e-4), pytest.approx(0.34, abs=1e-4))
    assert AmityOrchestrator._extract_priming_trace_scores(
        {"near_misses": [{"similarity": 0.33, "potential": 0.27}]}, priming_hint="", fired=False
    ) == (pytest.approx(0.33, abs=1e-4), pytest.approx(0.27, abs=1e-4))

    # 4. End-to-end AmityOrchestrator._async_query_prep telemetry recording across
    #    fired turn, silent near-miss turn, trivial silent turn, and trace-less regex fallback
    sent_prompts: list[str] = []

    class _FakeMemPalace:
        def __init__(self):
            self._morpho_enabled = False
            self._last_priming_trace = None
            self.mode = "fired"

        def _load_mirrors(self):
            return {}

        def prime_for_input(self, user_text, exclude_drawer_ids=None):
            if self.mode == "fired":
                hint, tr = prime_for_input_with_trace(
                    user_text,
                    dense_search_fn=_dense_fired,
                    bm25_search_fn=_bm25_fired,
                    morpho_relax_fn=_relax_fired,
                    hydrate_fn=_hydrate,
                )
                self._last_priming_trace = tr
                return hint
            if self.mode == "silent_near_miss":
                hint, tr = prime_for_input_with_trace(
                    user_text,
                    dense_search_fn=_dense_silent,
                    bm25_search_fn=lambda q, k: [],
                )
                self._last_priming_trace = tr
                return hint
            if self.mode == "silent_trivial":
                hint, tr = prime_for_input_with_trace("ok", dense_search_fn=_dense_silent)
                self._last_priming_trace = tr
                return hint
            # regex_fallback: no _last_priming_trace set
            self._last_priming_trace = None
            return fallback_hint

    fake_mp = _FakeMemPalace()
    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.telemetry_store = ts
    orch.mempalace_manager = fake_mp
    orch.organ_host = None
    orch.last_action_result = None
    orch._active_turn_priming = None
    orch._active_turn_interlocutors = []
    orch._active_turn_perception_context = {}
    orch.gemini_worker = SimpleNamespace(
        send_prompt=lambda prompt, audio_path=None: sent_prompts.append(prompt)
    )
    orch.cognitive_worker = orch.gemini_worker
    orch.check_substrate_transition = lambda **kw: (None, "", False)
    orch.extract_turn_interlocutors = lambda **kw: []
    orch.get_perception_buffer = lambda: SimpleNamespace(record=lambda payload: None)
    orch.build_turn_perception_snapshot = lambda **kw: {}
    orch.save_session_state = lambda: None
    orch.append_to_conversation = lambda *a, **kw: None
    orch.finish_thinking = lambda: None
    orch.set_busy_state = lambda *a, **kw: None

    for mode, text in [
        ("fired", "Tell me about the deployment checklist and sanctuary notes"),
        ("silent_near_miss", "Tell me about the deployment checklist and sanctuary notes"),
        ("silent_trivial", "ok"),
        ("regex_fallback", "Tell me about the deployment checklist and sanctuary notes"),
    ]:
        fake_mp.mode = mode
        orch.current_user_prompt = text
        orch._async_query_prep(text)

    assert len(sent_prompts) == 4
    # get_priming_traces returns newest-first (ORDER BY id DESC)
    traces = list(reversed(ts.get_priming_traces(days=1, limit=10)))
    assert len(traces) == 4

    # Turn 1: fired with real prime_for_input_with_trace() schema
    assert traces[0]["fired"] is True
    assert traces[0]["similarity"] == pytest.approx(0.6625, abs=1e-4)
    assert traces[0]["potential"] == pytest.approx(0.4125, abs=1e-4)

    # Turn 2: silent near-miss records honest sub-threshold dense_sim
    assert traces[1]["fired"] is False
    assert traces[1]["similarity"] == pytest.approx(0.382, abs=1e-4)
    assert traces[1]["potential"] == 0.0

    # Turn 3: trivial silent turn with empty near_misses safely logs 0.0 / 0.0
    assert traces[2]["fired"] is False
    assert traces[2]["similarity"] == 0.0
    assert traces[2]["potential"] == 0.0

    # Turn 4: fired turn with absent _last_priming_trace recovers sim & V via regex fallback
    assert traces[3]["fired"] is True
    assert traces[3]["similarity"] == pytest.approx(0.71, abs=1e-4)
    assert traces[3]["potential"] == pytest.approx(0.39, abs=1e-4)


