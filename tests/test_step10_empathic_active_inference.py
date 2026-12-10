"""Step 10 — Selective Closed-Loop Empathic Active Inference Tests (Open Amity v0.4.1).

100% offline, deterministic, loopback-guarded, isolated in `tmp_path`.

Verifies:
1. Prediction lifecycle, bounds (per-entity 3, global 25, closed 200), Brier scoring,
   neutral deterministic expiry (`expired_ratio`), and fail-closed `.corrupt.<ts>` quarantine.
2. Pre-turn interlocutor surfacing (Alice ONLY, never Bob), AddressBook alias matching,
   `low-token-mode` max-1 clamping, KV-cache `static_prefix` SHA-256 invariance, and zero
   external leakage (`Speaker_*` untouched).
3. Advisory-only overconfidence guardrail (NEVER hard-clamping `stated_confidence` or
   Mirror `confidence`): triggers cleanly at 5+ contradicted `inferred` predictions across
   `ActiveInference_manage`, `MemPalaceManager.update_mirror()`, `MemPalace_update_mirror`,
   and `DigitalInteroception` `epistemic_tension`.
4. Closed-loop calibration effects: `mirrors.json` `prediction_error_note` update,
   `morpho_graph.db` v3 salience boost + `contradicts` edge wiring, strictly non-PII
   `telemetry.db` `calibration_events` + diagnostic report summary, and `ShadowMirrorAudit`
   `prediction_misses` coupling.
5. Sleep Beat 2 (`sleep_exempt=True`, pending reminder ONLY when pending > 0, zero bloat
   when pending == 0) and `.oaa` Manifest v4 backup/canary restore SHA-256 verification.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import glob
import hashlib
import json
import os
import sqlite3
from unittest.mock import MagicMock
import zipfile

import pytest
pytestmark = pytest.mark.usefixtures("fast_mempalace_embedder")

from config import paths
from core.active_inference import (
    MAX_GLOBAL_PENDING,
    MAX_RETAINED_CLOSED,
    PredictionLedger,
    expand_interlocutor_candidates,
    match_perspective,
    normalize_perspective_key,
)
from core.address_book import AddressBookManager
from core.backup_manager import create_agent_backup, verify_snapshot_restore
from core.cerebrum import Cerebrum, create_engram_facade
from core.cognitive_organ import CognitiveOrganHost, OrganContext, create_organ_runtime
from core.engram_manager import EngramManager, EngramTier
from core.interoception import compute_epistemic_tension_dimension
from core.mempalace_manager import MemPalaceManager
from core.orchestrator import AmityOrchestrator
from core.prompt_context import split_system_prompt_for_caching
from core.settings_manager import SettingsManager
from core.shadow_audit import run_shadow_mirror_audit
from core.sleep_coordinator import SleepCycleCoordinator
from core.telemetry_store import TelemetryStore
from engrams.organs.digital_interoception.engram.organ import DigitalInteroceptionOrgan
from engrams.organs.empathic_active_inference.engram.organ import ActiveInferenceOrgan
from engrams.organs.empathic_active_inference.engram.tool import ActiveInferenceTool
from engrams.tools.mempalace.engram.tool import MemPalaceTool
from tools.active_inference_tool import ActiveInferenceTool as ShimActiveInferenceTool


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    SettingsManager.clear_instances()
    app_data = str(tmp_path / "openamity_data")
    app_cache = str(tmp_path / "openamity_cache")
    os.makedirs(app_data, exist_ok=True)
    os.makedirs(app_cache, exist_ok=True)
    monkeypatch.setenv("XDG_DATA_HOME", app_data)
    monkeypatch.setenv("XDG_CACHE_HOME", app_cache)
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: app_data)
    monkeypatch.setattr(paths, "get_app_cache_dir", lambda: app_cache)
    yield app_data
    SettingsManager.clear_instances()


def _make_settings(agent_id: str, **overrides) -> SettingsManager:
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.name", agent_id)
    sm.set("core.agent.uid", "+OA-ACTV-0010")
    sm.set("core.tools.active_inference", True)
    sm.set("core.empathy.active_inference_enabled", True)
    sm.set("core.empathy.max_pending_per_entity", 3)
    sm.set("core.empathy.default_ttl_days", 14)
    sm.set("core.empathy.overconfidence_threshold", 0.25)
    for k, v in overrides.items():
        sm.set(k, v)
    sm.save()
    return sm


def _make_mempalace(agent_id: str, sm: SettingsManager) -> MemPalaceManager:
    palace_path = os.path.join(paths.get_base_dir_for(agent_id), "mempalace")
    mp = MemPalaceManager(palace_path=palace_path, agent_id=agent_id)
    mp.settings_manager = sm
    mp.initialize_sanctuary()
    return mp


# ---------------------------------------------------------------------------
# 1. Prediction Lifecycle, Bounds, Corrupt Quarantine & Neutral Expiry
# ---------------------------------------------------------------------------

def test_prediction_lifecycle_bounds_expiry_and_corrupt_quarantine(isolated_env, monkeypatch):
    agent_id = "ai_lifecycle_agent"
    sm = _make_settings(agent_id)
    palace_path = os.path.join(paths.get_base_dir_for(agent_id), "mempalace")
    os.makedirs(palace_path, exist_ok=True)
    ledger = PredictionLedger(palace_path=palace_path, agent_id=agent_id, settings_manager=sm)

    t0 = datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone.utc)

    # A. Register stated, observed, inferred + S1:Self
    p_self = ledger.register_prediction(
        perspective="Self",
        expected_state="Will inspect raw DB before claiming 0 unread.",
        basis="inferred",
        stated_confidence=0.80,
        context_tag="self_discipline",
        now_utc=t0,
    )
    assert p_self["id"].startswith("pred_")
    assert p_self["sphere_level"] == 1
    assert p_self["status"] == "pending"
    assert p_self["stated_confidence"] == 0.80

    p_stated = ledger.register_prediction(
        perspective="Alice",
        expected_state="Will request concise bullet specs.",
        basis="stated",
        stated_confidence=0.90,
        sphere_level=2,
        now_utc=t0,
    )
    p_obs = ledger.register_prediction(
        perspective="Alice",
        expected_state="Will test edge cases first.",
        basis="observed",
        stated_confidence=0.70,
        sphere_level=2,
        ttl_days=5,
        now_utc=t0,
    )
    p_inf = ledger.register_prediction(
        perspective="Alice",
        expected_state="Will prefer async review over a live call.",
        basis="inferred",
        stated_confidence=0.60,
        sphere_level=2,
        ttl_days=20,
        now_utc=t0,
    )

    # Per-entity cap (default 3) enforced cleanly
    with pytest.raises(ValueError, match="Pending prediction limit reached for 'Alice'"):
        ledger.register_prediction(
            perspective="Alice",
            expected_state="Fourth pending prediction must fail.",
            basis="inferred",
            stated_confidence=0.50,
            now_utc=t0,
        )

    # B. Calibration scoring: confirmed=1.0, partially_off=0.5, contradicted=0.0 + exact Brier score
    c_conf = ledger.calibrate_prediction(
        p_stated["id"],
        "confirmed",
        "Alice explicitly asked for bullets again.",
        now_utc=t0 + timedelta(hours=2),
    )
    assert c_conf["outcome"] == "confirmed"
    assert c_conf["outcome_score"] == 1.0
    assert c_conf["brier_score"] == pytest.approx((0.90 - 1.0) ** 2, abs=1e-6)

    c_part = ledger.calibrate_prediction(
        p_self["id"],
        "partially_off",
        "Checked one table but missed the archive index.",
        now_utc=t0 + timedelta(hours=3),
    )
    assert c_part["outcome_score"] == 0.5
    assert c_part["brier_score"] == pytest.approx((0.80 - 0.5) ** 2, abs=1e-6)

    c_contra = ledger.calibrate_prediction(
        p_inf["id"],
        "contradicted",
        "Alice asked for a quick live walkthrough instead.",
        now_utc=t0 + timedelta(hours=4),
    )
    assert c_contra["outcome_score"] == 0.0
    assert c_contra["brier_score"] == pytest.approx((0.60 - 0.0) ** 2, abs=1e-6)

    # C. Deterministic expiry sweep: p_obs expires at t0 + 5d; neutral (excluded from Brier)
    stats_before_exp = ledger.get_calibration_summary(now_utc=t0 + timedelta(days=1))
    brier_before = stats_before_exp["mean_brier"]
    assert stats_before_exp["calibrated_count"] == 3
    assert stats_before_exp["expired_count"] == 0

    sweep = ledger.expire_stale_predictions(now_utc=t0 + timedelta(days=6))
    assert sweep["expired_now"] == 1
    assert sweep["expired_ids"] == [p_obs["id"]]
    assert sweep["expired_count"] == 1
    assert sweep["calibrated_count"] == 3
    assert sweep["expired_ratio"] == pytest.approx(1 / 4, abs=1e-4)

    stats_after_exp = ledger.get_calibration_summary(now_utc=t0 + timedelta(days=6))
    assert stats_after_exp["mean_brier"] == brier_before  # Neutral exclusion verified!
    assert stats_after_exp["expired_count"] == 1
    assert stats_after_exp["expired_ratio"] == pytest.approx(0.25, abs=1e-4)

    # D. Global pending cap (25)
    for i in range(MAX_GLOBAL_PENDING):
        ledger.register_prediction(
            perspective=f"Peer_{i}",
            expected_state=f"Expected state {i}",
            basis="observed",
            stated_confidence=0.5,
            now_utc=t0 + timedelta(days=7),
        )
    with pytest.raises(ValueError, match="Global pending prediction limit reached"):
        ledger.register_prediction(
            perspective="Peer_Overflow",
            expected_state="Should fail at global 25 cap",
            basis="observed",
            stated_confidence=0.5,
            now_utc=t0 + timedelta(days=7),
        )

    # E. Closed record pruning (assert production default == 200, exercise pruning with monkeypatched cap=10)
    import core.active_inference as _ai_mod

    assert MAX_RETAINED_CLOSED == 200
    assert _ai_mod.MAX_RETAINED_CLOSED == 200
    test_cap = 10
    monkeypatch.setattr(_ai_mod, "MAX_RETAINED_CLOSED", test_cap)

    ledger_prune = PredictionLedger(
        palace_path=os.path.join(paths.get_base_dir_for("ai_prune_agent"), "mempalace"),
        agent_id="ai_prune_agent",
        settings_manager=sm,
    )
    for i in range(test_cap + 5):
        rec = ledger_prune.register_prediction(
            perspective=f"Entity_{i}",
            expected_state=f"State {i}",
            basis="observed",
            stated_confidence=0.75,
            now_utc=t0 + timedelta(minutes=i),
        )
        ledger_prune.calibrate_prediction(
            rec["id"],
            "confirmed",
            f"Lesson {i}",
            now_utc=t0 + timedelta(minutes=i, seconds=30),
        )
    with open(ledger_prune.predictions_path, "r", encoding="utf-8") as fh:
        disk_data = json.load(fh)
    assert len(disk_data["predictions"]) == test_cap
    assert ledger_prune.get_calibration_summary()["calibrated_count"] == test_cap + 5

    # F. Fail-closed corrupt quarantine (never silently wipes)
    with open(ledger.predictions_path, "w", encoding="utf-8") as fh:
        fh.write("{corrupt json !!!")
    with pytest.raises(RuntimeError, match="Corrupt predictions ledger quarantined"):
        ledger.list_pending()
    quarantined = glob.glob(os.path.join(palace_path, "predictions.json.corrupt.*"))
    assert len(quarantined) == 1
    assert not os.path.exists(ledger.predictions_path)


# ---------------------------------------------------------------------------
# 2. Pre-Turn Interlocutor Surfacing, Non-Leakage & KV-Cache Invariance
# ---------------------------------------------------------------------------

def test_pre_turn_interlocutor_surfacing_non_leakage_and_kv_invariance(isolated_env):
    agent_id = "ai_surfacing_agent"
    sm = _make_settings(agent_id)
    mp = _make_mempalace(agent_id, sm)
    em = EngramManager(auto_reap=False)
    ts = TelemetryStore(agent_id)
    ledger = PredictionLedger(palace_path=mp.palace_path, agent_id=agent_id, settings_manager=sm)

    # Matching unit checks (zero cross-entity bleed)
    assert normalize_perspective_key("  @Alice  ") == "alice"
    assert match_perspective("Alice", ["Alice Smith"])
    assert match_perspective("Alice Smith", ["Alice"])
    assert not match_perspective("Alice Jones", ["Alice Smith"])
    assert not match_perspective("Alice", ["Bob"])
    assert match_perspective("+OA-ABCD-1234", ["+oa-abcd-1234"])
    assert not match_perspective("Self", ["Selfie"])

    # AddressBook alias expansion
    ab_path = os.path.join(paths.get_base_dir_for(agent_id), "address_book.json")
    ab = AddressBookManager(agent_id=agent_id, filepath=ab_path)
    ab.add_contact(
        "+15551234567",
        "Alice Smith",
        relationship="Collaborator",
        custom_fields={"handle": "@alice_dev", "email": "alice@example.org", "uid": "+OA-ALCE-9999"},
    )
    expanded = expand_interlocutor_candidates(["@alice_dev"], address_book=ab)
    assert any(normalize_perspective_key(x) == "alice smith" for x in expanded)
    assert not any(normalize_perspective_key(x) == "bob" for x in expanded)

    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    # Seed 2 predictions for Alice (different confidences) and 1 for Bob
    p_alice_hi = ledger.register_prediction(
        perspective="Alice",
        expected_state="Alice high-confidence expectation about API schema.",
        basis="observed",
        stated_confidence=0.88,
        ttl_days=14,
        now_utc=t0,
    )
    p_alice_lo = ledger.register_prediction(
        perspective="Alice",
        expected_state="Alice secondary expectation about meeting pace.",
        basis="inferred",
        stated_confidence=0.55,
        ttl_days=10,
        now_utc=t0,
    )
    p_bob = ledger.register_prediction(
        perspective="Bob",
        expected_state="Bob secret private expectation NEVER to surface for Alice.",
        basis="inferred",
        stated_confidence=0.92,
        ttl_days=14,
        now_utc=t0,
    )

    # Build minimal orchestrator exercising real build_system_prompt + _async_query_prep
    captured_prompts = []
    speaker_calls = []

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.mempalace_manager = mp
    orch.engram_manager = em
    orch.telemetry_store = ts
    orch.address_book_manager = ab
    orch.config_manager = MagicMock()
    orch.config_manager.get = MagicMock(side_effect=lambda k, d="": "Alice Smith" if k == "user-full-name" else d)
    orch.cerebrum = Cerebrum(
        orchestrator=orch,
        settings_manager=sm,
        agent_id=agent_id,
        engram_manager=em,
    )
    orch.organ_host = CognitiveOrganHost(
        agent_id=agent_id,
        orchestrator=orch,
        settings_manager=sm,
        engram_manager=em,
        telemetry_store=ts,
    )
    orch.organ_host.mount_all()
    orch.gemini_worker = MagicMock()
    orch.gemini_worker.available = True
    orch.gemini_worker.running = True
    orch.gemini_worker.get_turn_effort_override = MagicMock(return_value=None)
    orch.gemini_worker.send_prompt = MagicMock(side_effect=lambda p, **kw: captured_prompts.append(p))
    orch.cognitive_worker = orch.gemini_worker
    orch.audio_service = None
    orch.last_action_result = None
    orch.current_user_prompt = "Hey, can we review the API schema?"
    orch.is_paused = False
    orch._is_sleep_cycle = False
    orch._active_turn_interlocutors = []
    orch._active_turn_perception_context = {}
    orch.get_fatigue = MagicMock(return_value=0.10)
    orch.check_substrate_transition = MagicMock(return_value=(None, "", False))
    orch.save_session_state = MagicMock()
    orch.deliver_memory_refresh = MagicMock()
    orch.speak = MagicMock(side_effect=lambda *a, **kw: speaker_calls.append((a, kw)))
    orch.append_to_conversation = MagicMock()

    # Check static_prefix invariance before and after registering predictions
    orch.build_system_prompt()
    static_1, dynamic_1 = split_system_prompt_for_caching(orch.system_prompt)
    hash_1 = _sha256_str(static_1)
    assert p_alice_hi["expected_state"] not in static_1
    assert p_bob["expected_state"] not in static_1
    assert "[Private Calibration Cue" not in static_1
    assert "[Private Calibration Cue" not in dynamic_1  # Zero wake bloat!

    # Run _async_query_prep for Alice (normal mode -> up to 2 Alice cues, NEVER Bob)
    orch._async_query_prep("Hey, can we review the API schema?")
    assert len(captured_prompts) == 1
    alice_turn_prompt = captured_prompts[-1]
    assert "[Private Calibration Cue — DO NOT quote externally]" in alice_turn_prompt
    assert p_alice_hi["id"] in alice_turn_prompt
    assert p_alice_lo["id"] in alice_turn_prompt
    assert p_bob["id"] not in alice_turn_prompt
    assert "Bob" not in alice_turn_prompt
    assert speaker_calls == []  # Zero Speaker_* leakage

    # Static prefix remains 100% SHA-256 invariant
    orch.build_system_prompt()
    static_2, _ = split_system_prompt_for_caching(orch.system_prompt)
    assert _sha256_str(static_2) == hash_1

    # Low-token-mode clamps pre-turn cue to max 1 (highest stated_confidence first)
    sm.set("core.low-token-mode", True)
    sm.save()
    orch._async_query_prep("Quick check on the API schema.")
    ltm_prompt = captured_prompts[-1]
    assert p_alice_hi["id"] in ltm_prompt
    assert p_alice_lo["id"] not in ltm_prompt
    assert p_bob["id"] not in ltm_prompt
    assert speaker_calls == []


# ---------------------------------------------------------------------------
# 3. Advisory Overconfidence Guardrail (NO Hard-Clamping)
# ---------------------------------------------------------------------------

def test_advisory_overconfidence_guardrail_never_hard_clamps(isolated_env):
    agent_id = "ai_overconf_agent"
    sm = _make_settings(agent_id)
    mp = _make_mempalace(agent_id, sm)
    em = EngramManager(auto_reap=False)
    ts = TelemetryStore(agent_id)

    orch = MagicMock()
    orch.agent_id = agent_id
    orch.agent_uid = "+OA-ACTV-0010"
    orch.settings_manager = sm
    orch.mempalace_manager = mp
    orch.engram_manager = em
    orch.telemetry_store = ts
    orch._is_sleep_cycle = False
    orch.is_paused = False
    orch.get_fatigue = MagicMock(return_value=0.15)
    orch.get_prediction_ledger = lambda: PredictionLedger(
        palace_path=mp.palace_path, agent_id=agent_id, settings_manager=sm
    )

    facade = create_engram_facade(
        orchestrator=orch,
        settings_manager=sm,
        agent_id=agent_id,
        tier=EngramTier.SYSTEM,
        granted_capabilities=("memory_read", "memory_write", "deliberation"),
    )
    tool = ActiveInferenceTool()
    assert tool.orchestrator is None  # Capability-Scoped Facade Invariant!
    tool.on_load(facade)

    # Seed 5 contradicted inferred predictions at stated_confidence=0.85 in S2
    for idx in range(5):
        out_p = tool.execute(
            "manage",
            action="predict",
            perspective=f"Person_{idx}",
            sphere_level=2,
            expected_state=f"Overconfident guess #{idx}",
            basis="inferred",
            stated_confidence=0.85,
        )
        assert "Registered private prediction pred_" in out_p
        pred_id = out_p.split("pred_")[1].split()[0]
        pred_id = f"pred_{pred_id}"
        out_c = tool.execute(
            "manage",
            action="calibrate",
            prediction_id=pred_id,
            outcome="contradicted",
            lesson=f"Assumption #{idx} proved false.",
            update_mirror=False,
        )
        assert "outcome=contradicted" in out_c

    # 6th inferred prediction at 0.85 MUST trigger advisory warning AND preserve 0.85 verbatim
    sixth_out = tool.execute(
        "manage",
        action="predict",
        perspective="Person_5",
        sphere_level=2,
        expected_state="Sixth inferred guess at 0.85.",
        basis="inferred",
        stated_confidence=0.85,
    )
    assert "WARNING: Calibration Advisory (S2 inferred): Overconfidence detected" in sixth_out
    assert "stated_confidence=0.85" in sixth_out

    # Verify stored verbatim on disk (NEVER hard-clamped!)
    ledger = orch.get_prediction_ledger()
    pending_p5 = ledger.get_pending_for_perspective("Person_5", limit=1)
    assert len(pending_p5) == 1
    assert pending_p5[0]["stated_confidence"] == 0.85

    # MemPalaceManager.update_mirror() surfaces advisory warning for inferred S2 Mirror without clamping
    mir_res = mp.update_mirror(
        perspective="Person_5",
        subjective_view="Sees me as thorough",
        perspective_cone="Probably prefers terse responses",
        sphere_level=2,
        provenance="inferred",
        confidence=0.85,
    )
    assert mir_res["success"] is True
    assert mir_res["entry"]["confidence"] == 0.85  # NEVER hard-clamped!
    assert "Calibration Advisory" in mir_res.get("calibration_advisory", "")
    assert mir_res.get("overconfidence_warning", {}).get("triggered") is True

    # MemPalace_update_mirror tool output also surfaces the advisory warning
    mp_tool = MemPalaceTool(orchestrator=orch)
    mp_tool_out = mp_tool.execute(
        "update_mirror",
        perspective="Person_5",
        perspective_cone="Still inferring communication preference",
        sphere_level=2,
        provenance="inferred",
        confidence=0.85,
    )
    assert "WARNING: Calibration Advisory" in mp_tool_out
    assert mp._load_mirrors()["Person_5"]["confidence"] == 0.85

    # DigitalInteroception epistemic_tension elevates deterministically
    ai_tel = ledger.get_telemetry_summary()
    assert 2 in ai_tel["inferred_overconfidence_spheres"]
    assert ai_tel["recent_contradicted_count"] == 5

    et_clean = compute_epistemic_tension_dimension(mirrors={}, active_inference_metrics=None)
    et_elev = compute_epistemic_tension_dimension(mirrors={}, active_inference_metrics=ai_tel)
    assert et_clean["score"] == 0.0
    assert et_elev["score"] > 0.50
    assert et_elev["band"] == "high"
    assert et_elev["ai_contradicted"] == 5
    assert et_elev["ai_overconfidence_spheres"] == [2]

    # End-to-end through DigitalInteroceptionOrgan + OrganRuntime
    rt = create_organ_runtime(
        orchestrator=orch,
        settings_manager=sm,
        agent_id=agent_id,
        engram_id="digital_interoception",
        tier=EngramTier.SYSTEM,
        granted_capabilities=("memory_read", "interoception"),
    )
    intero = DigitalInteroceptionOrgan()
    intero.on_mount(rt)
    signals = intero.sample_signals(
        OrganContext(agent_id=agent_id, turn_kind="wake_up", fatigue_ratio=0.15, low_token_mode=False)
    )
    assert signals["dimensions"]["epistemic_tension"]["ai_overconfidence_spheres"] == [2]
    assert signals["dimensions"]["epistemic_tension"]["ai_contradicted"] == 5
    assert "epistemic_tension" in signals["anomalies"]


# ---------------------------------------------------------------------------
# 4. Closed Loop: Mirror, MorphoGraph v3, Telemetry, ShadowAudit & Governance
# ---------------------------------------------------------------------------

def test_closed_loop_mirror_morpho_telemetry_shadow_audit_and_governance(isolated_env):
    agent_id = "ai_closed_loop_agent"
    sm = _make_settings(agent_id)
    mp = _make_mempalace(agent_id, sm)
    em = EngramManager(auto_reap=False)
    ts = TelemetryStore(agent_id)

    # Verify Tier 0 discovery (49 built-in Engrams, empathic_active_inference forkable)
    t0 = em.discover_tier(EngramTier.SYSTEM)
    assert "empathic_active_inference" in t0
    assert len(t0) == 49
    manifest = t0["empathic_active_inference"][1]
    assert manifest["version"] == "0.4.1"
    assert manifest["system_protected"] is False
    assert set(manifest["required_capabilities"]) == {"memory_read", "memory_write", "deliberation"}
    assert em.load_entrypoint(agent_id, "empathic_active_inference", "engram.tool:ActiveInferenceTool") is ShimActiveInferenceTool

    # Restricted facade blocks active_inference_write
    restricted = create_engram_facade(
        orchestrator=None,
        settings_manager=sm,
        agent_id=agent_id,
        tier=EngramTier.AGENT_PRIVATE,
        granted_capabilities=("memory_read",),
    )
    with pytest.raises(PermissionError):
        restricted.active_inference_write("predict", perspective="Alice", expected_state="x", basis="inferred", stated_confidence=0.5)

    # Seed existing Mirror for Alice (with fields we must preserve!)
    mp.update_mirror(
        perspective="Alice",
        subjective_view="Respects my engineering rigor",
        perspective_cone="Focuses on clean architecture",
        sphere_level=2,
        provenance="observed",
        confidence=0.80,
    )

    # Seed two drawers in MorphoGraph v3 (extracting string drawer IDs cleanly)
    prior_res = mp.add_memory("Prior assumption: Alice dislikes lengthy RFCs.", wing="sanctuary", room="people")
    ev_res = mp.add_memory("Direct reply: Alice asked for the full detailed RFC.", wing="sanctuary", room="people")
    prior_id = (
        str(prior_res.get("id") or prior_res.get("drawer_id") or "")
        if isinstance(prior_res, dict)
        else str(prior_res or "")
    ) or "drawer_prior_rfc"
    ev_id = (
        str(ev_res.get("id") or ev_res.get("drawer_id") or "")
        if isinstance(ev_res, dict)
        else str(ev_res or "")
    ) or "drawer_ev_rfc"
    mp.morpho_layer.migrate_v3(dry_run=False, pre_snapshot=False)
    mp.morpho_layer.register_drawer(prior_id, wing="sanctuary", room="people")
    mp.morpho_layer.register_drawer(ev_id, wing="sanctuary", room="people")

    orch = MagicMock()
    orch.agent_id = agent_id
    orch.agent_uid = "+OA-LOOP-0010"
    orch.settings_manager = sm
    orch.mempalace_manager = mp
    orch.engram_manager = em
    orch.telemetry_store = ts
    orch._is_sleep_cycle = False
    orch.is_paused = False
    orch.get_fatigue = MagicMock(return_value=0.10)
    orch.get_prediction_ledger = lambda: PredictionLedger(
        palace_path=mp.palace_path, agent_id=agent_id, settings_manager=sm
    )

    cerebrum = Cerebrum(
        orchestrator=orch,
        settings_manager=sm,
        agent_id=agent_id,
        engram_manager=em,
    )
    assert "ActiveInference" in cerebrum.tools
    assert cerebrum.tools["ActiveInference"].orchestrator is None

    # Dynamic Tier 4 manual topic registered cleanly
    manual_index = cerebrum.read_manual("index")
    assert "active_inference" in manual_index
    manual_doc = cerebrum.read_manual("active_inference")
    assert "ActiveInference_manage" in manual_doc
    assert "NEVER quote" in manual_doc

    # Predict + Calibrate contradicted via Cerebrum
    pred_out = cerebrum.execute_tool_call(
        "ActiveInference_manage",
        {
            "action": "predict",
            "perspective": "Alice",
            "sphere_level": 2,
            "expected_state": "Alice will prefer a 3-line summary over a full RFC.",
            "basis": "inferred",
            "stated_confidence": 0.85,
            "prior_drawer_id": prior_id,
        },
    )
    assert "Registered private prediction pred_" in pred_out
    pred_id = "pred_" + pred_out.split("pred_")[1].split()[0]

    cal_out = cerebrum.execute_tool_call(
        "ActiveInference_manage",
        {
            "action": "calibrate",
            "prediction_id": pred_id,
            "outcome": "contradicted",
            "lesson": "Alice explicitly asked for the full architectural RFC.",
            "evidence_ref": ev_id,
            "prior_drawer_id": prior_id,
        },
    )
    assert "outcome=contradicted" in cal_out
    assert "Mirror updated: 'Alice' prediction_error_note recorded." in cal_out
    assert "contradicts edge" in cal_out

    # 1. Verify mirrors.json updated prediction_error_note while preserving subjective_view & perspective_cone
    mirrors_after = mp._load_mirrors()
    assert mirrors_after["Alice"]["subjective_view"] == "Respects my engineering rigor"
    assert mirrors_after["Alice"]["perspective_cone"] == "Focuses on clean architecture"
    assert pred_id in mirrors_after["Alice"]["prediction_error_note"]
    assert "full architectural RFC" in mirrors_after["Alice"]["prediction_error_note"]

    # 2. Verify morpho_graph.db v3 has contradicts edge & boosted salience
    tensions = mp.morpho_layer.get_graph_tensions(limit=10)
    assert any(
        c["source_id"] == ev_id and c["target_id"] == prior_id
        for c in tensions.get("contradictions", [])
    )
    with mp.morpho_layer._get_conn() as conn:
        row = conn.execute("SELECT salience FROM morpho_nodes WHERE drawer_id = ?", (ev_id,)).fetchone()
        assert row is not None and float(row["salience"]) >= 0.45

    # 3. Verify telemetry.db has strictly non-PII calibration_events + 1-line report summary
    cal_summary = ts.get_calibration_summary()
    assert cal_summary["count"] == 1
    assert cal_summary["mean_brier"] == pytest.approx(0.7225, abs=1e-4)
    report = ts.format_diagnostic_report()
    assert "Calibration: count=1" in report
    assert "Alice" not in report  # Strictly zero PII!
    assert "architectural RFC" not in report

    # Confirm raw calibration_events SQLite table has no text/PII columns
    with sqlite3.connect(ts.db_path) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(calibration_events)").fetchall()}
        assert "perspective" not in cols
        assert "lesson" not in cols
        assert "expected_state" not in cols

    # 4. Verify ShadowMirrorAudit picks up the contradicted prediction cleanly
    audit = run_shadow_mirror_audit(
        agent_id,
        base_dir=paths.get_base_dir_for(agent_id),
        palace_path=mp.palace_path,
    )
    assert len(audit.calibration_misses) == 1
    assert audit.calibration_misses[0]["id"] == pred_id

    # 5. Verify stats & pending actions work cleanly
    stats_out = cerebrum.execute_tool_call("ActiveInference_manage", {"action": "stats"})
    assert "Calibrated: 1" in stats_out
    assert "mean_brier=0.7225" in stats_out


# ---------------------------------------------------------------------------
# 5. Sleep Beat 2 (sleep_exempt + zero bloat when pending==0) & .oaa v4 Backup
# ---------------------------------------------------------------------------

def test_sleep_beat2_integration_and_oaa_v4_backup_restore(isolated_env, tmp_path):
    agent_id = "ai_sleep_oaa_agent"
    sm = _make_settings(agent_id)
    mp = _make_mempalace(agent_id, sm)
    em = EngramManager(auto_reap=False)
    ts = TelemetryStore(agent_id)
    agent_dir = paths.get_base_dir_for(agent_id)

    # Seed minimal required backup files (trajectory.json, pulses.db, identity.txt)
    with open(os.path.join(agent_dir, "identity.txt"), "w", encoding="utf-8") as fh:
        fh.write("Test Agent Identity")
    with open(os.path.join(agent_dir, "trajectory.json"), "w", encoding="utf-8") as fh:
        json.dump({"aspirations": {"short_term": [], "medium_term": [], "long_term": []}, "tasks": []}, fh)
    with sqlite3.connect(os.path.join(agent_dir, "pulses.db")) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS pulses (id INTEGER PRIMARY KEY, title TEXT)")
        conn.commit()

    orch = MagicMock()
    orch.agent_id = agent_id
    orch.agent_uid = "+OA-SLEP-0010"
    orch.settings_manager = sm
    orch.mempalace_manager = mp
    orch.engram_manager = em
    orch.telemetry_store = ts
    orch._is_sleep_cycle = True  # Explicitly test under active sleep cycle!
    orch.is_paused = False
    orch.get_fatigue = MagicMock(return_value=0.40)
    orch.get_prediction_ledger = lambda: PredictionLedger(
        palace_path=mp.palace_path, agent_id=agent_id, settings_manager=sm
    )

    cerebrum = Cerebrum(
        orchestrator=orch,
        settings_manager=sm,
        agent_id=agent_id,
        engram_manager=em,
    )
    organ_host = CognitiveOrganHost(
        agent_id=agent_id,
        orchestrator=orch,
        settings_manager=sm,
        engram_manager=em,
        telemetry_store=ts,
    )
    organ_host.mount_all()

    coord = SleepCycleCoordinator(
        agent_id=agent_id,
        organ_host=organ_host,
        settings_manager=sm,
        mempalace_manager=mp,
        telemetry_store=ts,
        agent_dir=agent_dir,
    )

    # A. Pending == 0 -> ZERO Beat 2 bloat
    ctx_empty = coord.create_context(trigger_source="agent_explicit", fatigue_ratio=0.40, low_token_mode=False)
    _, prompt_zero, _ = coord.build_phase1_prompt(ctx_empty)
    assert "Active Inference Calibration" not in prompt_zero

    # B. ActiveInference_manage runs under _is_sleep_cycle = True (sleep_exempt=True)
    sleep_pred = cerebrum.execute_tool_call(
        "ActiveInference_manage",
        {
            "action": "predict",
            "perspective": "Self",
            "expected_state": "Will avoid rushing tasks above 70% fatigue.",
            "basis": "observed",
            "stated_confidence": 0.75,
        },
    )
    assert "Registered private prediction pred_" in sleep_pred
    pred_id = "pred_" + sleep_pred.split("pred_")[1].split()[0]

    # C. Pending > 0 -> Beat 2 prompt surfaces pending calibration reminder cleanly
    ctx_pending = coord.create_context(
        trigger_source="agent_explicit",
        fatigue_ratio=0.40,
        low_token_mode=False,
        active_perspectives=["Self"],
    )
    _, prompt_pending, _ = coord.build_phase1_prompt(ctx_pending)
    assert "Active Inference Calibration" in prompt_pending
    assert pred_id in prompt_pending
    assert "do NOT manufacture routine predictions" in prompt_pending

    # D. .oaa Manifest v4 backup preserves mempalace/predictions.json with SHA-256 verification
    backup_dir = str(tmp_path / "backups")
    os.makedirs(backup_dir, exist_ok=True)
    oaa_path = create_agent_backup(agent_id, backup_dir)
    assert os.path.isfile(oaa_path)

    with zipfile.ZipFile(oaa_path, "r") as zf:
        names = set(zf.namelist())
        assert "mempalace/predictions.json" in names
        manifest = json.loads(zf.read("_snapshot_manifest.json").decode("utf-8"))
        assert manifest["manifest_version"] == 4
        assert "mempalace/predictions.json" in manifest["file_hashes"]
        assert "mempalace/predictions.json" in manifest["required_inventory"]

    # Canary restore verification passes cleanly
    verify_ok = verify_snapshot_restore(oaa_path)
    assert verify_ok["valid"] is True
    assert verify_ok["manifest_version"] == 4

    # Tampered mempalace/predictions.json fails canary restore SHA-256 verification closed
    tampered_oaa = str(tmp_path / "backups" / "tampered.oaa")
    with zipfile.ZipFile(oaa_path, "r") as src_z, zipfile.ZipFile(tampered_oaa, "w") as dst_z:
        for info in src_z.infolist():
            if info.filename == "mempalace/predictions.json":
                dst_z.writestr(info, b'{"schema_version": 1, "predictions": []}')
            else:
                dst_z.writestr(info, src_z.read(info.filename))
    verify_bad = verify_snapshot_restore(tampered_oaa)
    assert verify_bad["valid"] is False
