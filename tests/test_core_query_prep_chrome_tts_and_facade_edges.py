"""High-value behavioural tests for `whatsapp_daemon._download_and_extract_chrome`,
`orchestrator._async_query_prep`, `audio_output._synthesize_gemini_to_opus`,
`mempalace_manager` legacy offset fallbacks + semantic bridges, and standalone
`EngramFacade` / `OrganRuntime` delegate paths.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from core.active_inference import PredictionLedger
from core.audio_output import _synthesize_gemini_to_opus
from core.cerebrum import create_engram_facade
from core.cognitive_organ import create_organ_runtime
from core.engram_manager import EngramTier
from core.mempalace_manager import MemPalaceManager
from core.morphological_layer import MorphologicalMemoryLayer
from core.orchestrator import AmityOrchestrator
from core.perception import ModalityFidelityRecord, PerceptionTraceBuffer
from core.settings_manager import SettingsManager
from core.telemetry_store import TelemetryStore
from core.whatsapp_daemon import WhatsAppDaemon


# =============================================================================
# 1. whatsapp_daemon._download_and_extract_chrome
# =============================================================================


def test_whatsapp_download_and_extract_chrome_sha_prune_and_errors(isolated_agent_env, tmp_path, monkeypatch):
    import core.whatsapp_daemon as wd_mod

    cache_root = tmp_path / "chrome_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(wd_mod.paths, "get_app_cache_dir", lambda: str(cache_root))

    statuses = []
    d = WhatsAppDaemon.__new__(WhatsAppDaemon)
    d.agent_id = isolated_agent_env["agent_id"]
    d.status_callback = statuses.append
    d._ensure_chrome_executable_permissions = lambda: None

    # 1. Peer already downloaded Chrome -> returns True immediately
    monkeypatch.setattr(d, "_find_chrome", lambda: True)
    assert d._download_and_extract_chrome() is True

    monkeypatch.setattr(d, "_find_chrome", lambda: False)

    def _build_zip(entries: dict[str, bytes]) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for k, v in entries.items():
                zf.writestr(k, v)
        return buf.getvalue()

    class _FakeResp:
        def __init__(self, payload: bytes, fail: bool = False):
            self._payload = payload
            self._fail = fail

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            if self._fail:
                raise RuntimeError("HTTP 503")

        def iter_content(self, chunk_size=65536):
            yield self._payload

    # 2. SHA-256 mismatch aborts and cleans up temp zip
    monkeypatch.setattr(wd_mod.requests, "get", lambda *a, **kw: _FakeResp(b"wrong-bytes"))
    assert d._download_and_extract_chrome() is False
    assert list((cache_root / "puppeteer").glob("*.zip.tmp")) == []

    # 3. Valid chrome-linux64 zip: extracts, prunes WidevineCdm & non-en-US locales, sets +x
    valid_zip = _build_zip(
        {
            "chrome-linux64/chrome": b"#!/bin/sh\necho chrome\n",
            "chrome-linux64/WidevineCdm/libwidevine.so": b"drm",
            "chrome-linux64/locales/en-US.pak": b"en",
            "chrome-linux64/locales/fr.pak": b"fr",
        }
    )
    monkeypatch.setattr(wd_mod, "CHROME_EXPECTED_SHA256", hashlib.sha256(valid_zip).hexdigest())
    monkeypatch.setattr(wd_mod.requests, "get", lambda *a, **kw: _FakeResp(valid_zip))
    assert d._download_and_extract_chrome() is True
    final_dir = cache_root / "puppeteer" / "chrome-linux64"
    assert (final_dir / "chrome").is_file()
    assert os.stat(final_dir / "chrome").st_mode & stat.S_IXUSR
    assert not (final_dir / "WidevineCdm").exists()
    assert (final_dir / "locales" / "en-US.pak").is_file()
    assert not (final_dir / "locales" / "fr.pak").exists()
    assert any("Downloading browser engine" in s for s in statuses)

    # 4. Flat zip without top-level chrome-linux64 folder exercises fallback move path
    flat_zip = _build_zip({"chrome_flat_bin": b"bin", "sub/file.txt": b"hi"})
    monkeypatch.setattr(wd_mod, "CHROME_EXPECTED_SHA256", hashlib.sha256(flat_zip).hexdigest())
    monkeypatch.setattr(wd_mod.requests, "get", lambda *a, **kw: _FakeResp(flat_zip))
    assert d._download_and_extract_chrome() is True
    assert (cache_root / "puppeteer" / "chrome_flat_bin").is_file()

    # 5. HTTP error returns False and cleans up temp/staging
    monkeypatch.setattr(wd_mod.requests, "get", lambda *a, **kw: _FakeResp(b"", fail=True))
    assert d._download_and_extract_chrome() is False


# =============================================================================
# 2. orchestrator._async_query_prep
# =============================================================================


def test_orchestrator_async_query_prep_full_pipeline_and_error_recovery(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    agent_dir = Path(isolated_agent_env["agent_dir"])
    palace_dir = agent_dir / "mempalace"
    palace_dir.mkdir(parents=True, exist_ok=True)

    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.perception.modality_fidelity_notices", True)
    sm.set("core.empathy.active_inference_enabled", True)
    sm.save()

    # Seed pending Active Inference prediction for Andrew so private calibration cue injects
    ledger = PredictionLedger(palace_path=str(palace_dir), agent_id=agent_id, settings_manager=sm)
    ledger.register_prediction(
        perspective="Andrew",
        expected_state="Will ask about telescope calibration telemetry.",
        stated_confidence=0.75,
        basis="observed",
        sphere_level=2,
    )

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.config_manager = SimpleNamespace(get=lambda k, d="": "Andrew" if k == "user-full-name" else d)
    orch.telemetry_store = TelemetryStore(agent_id=agent_id)
    orch.organ_host = None
    orch.last_action_result = "Backup finished cleanly."
    orch.current_user_prompt = "Andrew, how is the telescope calibration?"
    orch._pending_prospective_refresh = None
    orch._last_prospective_context = None
    orch._perception_buffer = PerceptionTraceBuffer(agent_id=agent_id)
    orch._in_flight_prompt = None
    orch._active_turn_priming = None
    orch._active_turn_interlocutors = []
    orch._active_turn_perception_context = {}

    # AudioService with local_stt_fallback fidelity notice
    stt_rec = ModalityFidelityRecord(
        input_type="audio",
        channel="LOCAL_GUI",
        ingestion_mode="local_stt_fallback",
        engine="faster-whisper/tiny.en",
        filename="mic.wav",
        reason="no_audio_modality",
    )
    orch.audio_service = SimpleNamespace(last_modality_fidelity=stt_rec)

    # MemPalaceManager with mirror match, prospective refresh, and legacy 1-arg prime_for_input (TypeError fallback)
    def _legacy_prime(text):
        return (
            "[Perturbation Priming]\n"
            "- [Drawer #d_already] Duplicate recalled drawer\n"
            "- [Drawer #d_fresh] Fresh primed drawer"
        )

    orch.mempalace_manager = SimpleNamespace(
        palace_path=str(palace_dir),
        _morpho_enabled=True,
        _last_priming_trace={"fired": True, "fired_drawers": [{"id": "d_fresh", "sim": 0.72, "potential": 0.61}]},
        _load_mirrors=lambda: {"Andrew": {"subjective_view": "Steward"}, "self": {}},
        get_entity_context=lambda names: "- [Drawer #d_already] Prior conversation with Andrew.",
        _get_prospective_memory_context=lambda active_perspectives=None: "Prospective Anchor: Cape Town array",
        prime_for_input=_legacy_prime,
    )

    sent = []
    conv = []
    busy_calls = []
    finished = []
    orch.check_substrate_transition = lambda consume=True, reason_override="": (
        None,
        f"[SUBSTRATE TRANSITION: {reason_override}]",
        None,
    )
    orch.save_session_state = lambda: None
    orch.build_turn_perception_snapshot = lambda **kw: {"turn_id": "t_prep", **kw}
    orch.append_to_conversation = lambda s, m: conv.append((s, m))
    orch.finish_thinking = lambda: finished.append(True)
    orch.set_busy_state = lambda b, speaking=False: busy_calls.append(b)
    orch.cognitive_worker = SimpleNamespace(
        get_turn_effort_override=lambda: "high",
        send_prompt=lambda prompt, audio_path=None: sent.append((prompt, audio_path)),
    )
    orch.gemini_worker = orch.cognitive_worker

    orch._async_query_prep(orch.current_user_prompt, audio_path="/tmp/mic.wav")
    assert len(sent) == 1
    final_prompt, ap = sent[0]
    assert ap == "/tmp/mic.wav"
    assert "System_contemplate effort escalation" in final_prompt
    assert "Backup finished cleanly." in final_prompt
    assert "LocalSTT" in final_prompt
    assert "Proactive Memory Recall for Andrew" in final_prompt
    assert "Drawer #d_fresh" in final_prompt
    assert "Duplicate recalled drawer" not in final_prompt
    assert "Private Calibration Cue" in final_prompt
    assert orch._active_turn_priming is not None
    assert orch.get_perception_buffer().get(turn_offset=0)["turn_id"] == "t_prep"

    # Exception inside send_prompt triggers clean recovery (finish_thinking + set_busy_state(False))
    orch.gemini_worker = SimpleNamespace(
        get_turn_effort_override=lambda: "low",
        send_prompt=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("worker boom")),
    )
    orch.cognitive_worker = orch.gemini_worker
    orch._async_query_prep("Trigger failure")
    assert finished == [True]
    assert busy_calls == [False]
    assert any("Query preparation failed" in m for _, m in conv)


# =============================================================================
# 3. audio_output._synthesize_gemini_to_opus
# =============================================================================


def test_audio_output_synthesize_gemini_to_opus_fallback_and_errors(isolated_agent_env, tmp_path, monkeypatch):
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.tts.gemini.voice-selection-mode", "custom_voice_id")
    sm.set("core.tts.gemini.custom-voice-id", "voice_custom_123")
    sm.set("core.gemini.voice-models", ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"])
    sm.save()

    somatic_path = Path(isolated_agent_env["agent_dir"]) / "somatic_state.json"
    somatic_path.write_text(json.dumps({"percent": 32.0}), encoding="utf-8")

    monkeypatch.setattr("core.audio_output.time.sleep", lambda _s: None)

    attempts = []

    class _FakeClient:
        def __init__(self, **kw):
            self.models = self

        def generate_content_stream(self, model, contents, config=None):
            attempts.append(model)
            if len(attempts) == 1:
                # First attempt aborts early with non-STOP finish_reason -> triggers retry
                cand = SimpleNamespace(finish_reason=SimpleNamespace(name="SAFETY"), content=None)
                yield SimpleNamespace(candidates=[cand])
                return
            # Second attempt streams odd-byte PCM chunk + clean STOP
            part = SimpleNamespace(inline_data=SimpleNamespace(data=b"\x01\x02\x03"))
            cand = SimpleNamespace(finish_reason="STOP", content=SimpleNamespace(parts=[part]))
            yield SimpleNamespace(candidates=[cand])

    class _FakeFfmpeg:
        def __init__(self, cmd, **kw):
            self._out = cmd[-1]
            self.stdin = io.BytesIO()
            self.stderr = io.BytesIO(b"")
            self.returncode = 0

        def poll(self):
            return self.returncode

        def wait(self, timeout=15):
            Path(self._out).write_bytes(b"OggS-encoded-opus")
            return 0

        def kill(self):
            return None

    monkeypatch.setattr("core.audio_output.genai.Client", _FakeClient)
    monkeypatch.setattr("core.audio_output.subprocess.Popen", _FakeFfmpeg)

    out_path = str(tmp_path / "out.opus")
    res = _synthesize_gemini_to_opus("Hello opus world", out_path, sm, agent_id=agent_id, api_key="fake-key")
    assert res == os.path.abspath(out_path)
    assert len(attempts) == 2

    # FFmpeg nonzero return code raises RuntimeError cleanly
    class _FakeFfmpegFail(_FakeFfmpeg):
        def wait(self, timeout=15):
            self.returncode = 2
            return 2

    monkeypatch.setattr("core.audio_output.subprocess.Popen", _FakeFfmpegFail)
    with pytest.raises(RuntimeError, match="FFmpeg encoding error"):
        _synthesize_gemini_to_opus("Fail encode", str(tmp_path / "fail.opus"), sm, agent_id=agent_id, api_key="fake-key")


# =============================================================================
# 4. mempalace_manager legacy offset fallback + semantic bridge consolidation
# =============================================================================


def test_mempalace_legacy_offset_fallback_and_semantic_bridges(isolated_agent_env, fast_mempalace_embedder, monkeypatch):
    agent_id = isolated_agent_env["agent_id"]
    mp = MemPalaceManager(agent_id=agent_id)

    # Register two drawers in morpho_layer so semantic_bridge edge upsert succeeds
    mp.morpho_layer.register_drawer("d_s1", wing="sanctuary", room="notes")
    mp.morpho_layer.register_drawer("d_s2", wing="general", room="notes")
    mp.morpho_layer.register_drawer("d_s1_same", wing="sanctuary", room="notes")

    class _LegacyNoOffsetCollection:
        def count(self):
            return 3

        def get(self, **kwargs):
            if "offset" in kwargs or "limit" in kwargs:
                raise TypeError("get() got an unexpected keyword argument 'offset'")
            return {
                "ids": ["d_s1", "d_s2", "d_s1_same"],
                "embeddings": [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.98, 0.05, 0.0, 0.0],
                    [0.99, 0.01, 0.0, 0.0],
                ],
                "metadatas": [
                    {"wing": "sanctuary", "room": "notes", "source_file": "sess_A"},
                    {"wing": "general", "room": "notes", "source_file": "sess_B"},
                    {"wing": "sanctuary", "room": "notes", "source_file": "sess_A"},
                ],
                "documents": [
                    "Orbital calibration protocol alpha",
                    "Orbital calibration protocol beta",
                    "Same session duplicate alpha",
                ],
            }

    legacy_col = _LegacyNoOffsetCollection()
    monkeypatch.setattr(mp, "_get_collection", lambda create=False: legacy_col)

    # 1. consolidate_semantic_bridges uses legacy no-offset fallback & forms cross-session bridge only
    res = mp.consolidate_semantic_bridges(sem_threshold=0.50, top_k=2)
    assert res["status"] == "ok"
    assert res["edges_upserted"] >= 1

    # 2. _ensure_fts_backfilled exercises legacy no-offset fallback
    if mp.fts_index is not None:
        mp.fts_index.rebuild_from_records([])
        mp._fts_empty_checked_rev = None
        bf = mp._ensure_fts_backfilled(legacy_col)
        assert bf == 3

    # 3. get_logical_drawer_count exercises legacy no-offset fallback
    mp._logical_count_cache = None
    logical_n, chunk_n = mp.get_logical_drawer_count()
    assert logical_n == 3 and chunk_n == 3

    # 4. recall_records exercises legacy no-offset fallback
    rr = mp.recall_records(wing="sanctuary", limit=5, offset=0)
    assert rr.success is True and len(rr.hits) >= 1


# =============================================================================
# 5. Standalone EngramFacade & OrganRuntime delegate fallbacks
# =============================================================================


def test_engram_facade_and_organ_runtime_standalone_delegate_paths(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    agent_dir = Path(isolated_agent_env["agent_dir"])
    palace_dir = agent_dir / "mempalace"
    palace_dir.mkdir(parents=True, exist_ok=True)
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.agent.core-values", ["Honesty", "Stewardship"])
    sm.save()

    (agent_dir / "trajectory.json").write_text(json.dumps({"aspirations": {}, "tasks": []}), encoding="utf-8")

    ml = MorphologicalMemoryLayer(palace_path=str(palace_dir), surprise_plasticity_enabled=True)
    ml.register_drawer("d_ev", wing="general", room="notes")
    ml.register_drawer("d_prior", wing="general", room="notes")
    ml.link_dialectic("d_ev", "d_prior", relation="contradicts", rationale="Test", weight=1.0)

    touched = []
    flushed = []
    fake_mp = SimpleNamespace(
        palace_path=str(palace_dir),
        morpho_layer=ml,
        touch_drawers=lambda ids: touched.extend(ids),
        flush_turn_coactivation=lambda **kw: flushed.append(kw),
        add_memory=lambda content, **kw: {"drawer_id": "d_added"},
        add_short_term=lambda content, **kw: {"id": "stm_1"},
    )
    buf = PerceptionTraceBuffer(agent_id=agent_id)
    minimal_orch = SimpleNamespace(
        agent_id=agent_id,
        agent_uid=agent_id,
        settings_manager=sm,
        mempalace_manager=fake_mp,
        get_perception_buffer=lambda: buf,
        build_turn_perception_snapshot=lambda **kw: {"turn_id": "t_snap", **kw},
        _active_turn_perception_context={"turn_kind": "user"},
        _post_turn_perception_updates={"channel_health": {"email": "ok"}},
        get_fatigue=lambda: 0.2,
    )

    all_facade_caps = {
        "memory_read",
        "memory_write",
        "settings_read",
        "telemetry_read",
        "telemetry_write",
        "inquiry_read",
        "inquiry_write",
        "active_inference_read",
        "active_inference_write",
        "deliberation",
        "shadow_audit",
    }
    facade = create_engram_facade(
        orchestrator=minimal_orch,
        agent_id=agent_id,
        tier=EngramTier.SYSTEM,
        granted_capabilities=all_facade_caps,
        settings_manager=sm,
    )

    # record_active_inference_surprise: salience boost + contradicts edge + coactivation flush
    plast = facade.record_active_inference_surprise(
        evidence_ref="d_ev",
        prior_drawer_id="d_prior",
        brier_score=0.64,
        outcome="contradicted",
        rationale="Observed contrary outcome",
    )
    assert plast["salience_boosted"] is True
    assert plast["dialectic_linked"] is True
    assert plast["coactivation_boosted"] is True
    assert touched == ["d_ev"] and flushed

    # Standalone telemetry & shadow audit & council delegates (minimal_orch lacks orchestrator wrappers)
    facade.record_calibration_telemetry(basis="inferred", sphere_level=2, outcome_score=0.0, brier_score=0.81)
    facade.record_deliberation_event(kind="council", effort_depth="high", stance_count=2, tokens_spent=250)
    audit_dict = facade.run_shadow_audit(focus="calibration")
    assert isinstance(audit_dict, dict)
    council_dict = facade.convene_council(topic="Standalone fallback council check")
    assert isinstance(council_dict, dict)

    # OrganRuntime fallback delegates directly through morpho_layer, trajectory.json & PerceptionTraceBuffer
    all_organ_caps = {
        "memory_read",
        "memory_write",
        "settings_read",
        "telemetry_read",
        "perception_read",
        "perception_write",
        "trajectory_read",
    }
    runtime = create_organ_runtime(
        orchestrator=minimal_orch,
        agent_id=agent_id,
        engram_id="test_organ_standalone",
        tier=EngramTier.SYSTEM,
        granted_capabilities=all_organ_caps,
        settings_manager=sm,
    )
    assert runtime.get_open_contradictions_count() >= 1
    assert isinstance(runtime.get_graph_tensions(limit=5), dict)
    assert isinstance(runtime.get_last_dialectical_diagnostics(), dict)
    assert isinstance(runtime.get_trajectory_snapshot(), dict)
    assert runtime.get_perception_snapshot()["turn_id"] == "t_snap"
    runtime.record_perception_trace({"turn_id": "t_org_1", "turn_kind": "user"})
    runtime.update_latest_perception_trace({"channel_health": {"chatroom": "ok"}})
    tr = runtime.get_perception_trace(turn_offset=0)
    assert tr and tr["turn_id"] == "t_org_1"
    assert runtime.get_post_turn_perception_updates() == {"channel_health": {"email": "ok"}}
    assert runtime.add_memory("Test organ memory")["drawer_id"] == "d_added"
    assert runtime.add_short_term("Test organ stm")["id"] == "stm_1"


# =============================================================================
# 6. cultural_commons privacy gate, interoception timestamps, oap manifest validation
# =============================================================================


def test_cultural_commons_privacy_gate_interoception_and_oap_manifest_validation(isolated_agent_env, tmp_path):
    import math
    from datetime import datetime, timezone
    from core.address_book import AddressBookManager
    from core.cultural_commons import check_s2_s3_privacy_gate
    from core.interoception import compute_epistemic_tension_dimension, parse_utc_timestamp
    from core.oap_archive import validate_manifest_dict
    from config import paths

    agent_id = isolated_agent_env["agent_id"]

    # 1. check_s2_s3_privacy_gate: config PII, contacts PII, regexes, extra terms, and corrupt fail-closed
    cfg_file = Path(paths.get_config_file())
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(
        json.dumps(
            {
                "user-full-name": "Alexander Nightingale",
                "user-phone-number": "+27829991122",
                "user-email": "alex@private-home.org",
            }
        ),
        encoding="utf-8",
    )
    ab = AddressBookManager(agent_id=agent_id)
    ab.add_contact("+27823334455", "Beatrice Vance", relationship="Friend", custom_fields={"email": "bea@secret.net"})

    res_pii = check_s2_s3_privacy_gate(
        "Discuss Alexander Nightingale (+27829991122, alex@private-home.org) and Beatrice Vance (+27823334455) at /home/amity/secret.txt",
        agent_id=agent_id,
        extra_forbidden_terms=["ProjectHelios"],
    )
    assert res_pii["clean"] is False
    cats = {v["category"] for v in res_pii["violations"]}
    assert "config_user_pii" in cats and "contacts_pii" in cats

    res_extra = check_s2_s3_privacy_gate("Notes mentioning ProjectHelios architecture", agent_id=agent_id, extra_forbidden_terms=["ProjectHelios"])
    assert res_extra["clean"] is False

    # Corrupt config.json fails closed
    cfg_file.write_text("{corrupt", encoding="utf-8")
    res_corrupt = check_s2_s3_privacy_gate("Benign general philosophy", agent_id=agent_id)
    assert res_corrupt["clean"] is False
    assert any(v["category"] == "privacy_store_unreadable" for v in res_corrupt["violations"])

    # 2. parse_utc_timestamp across all types/formats + compute_epistemic_tension_dimension
    assert parse_utc_timestamp(None) is None
    assert parse_utc_timestamp(True) is None
    assert parse_utc_timestamp(-5) is None
    assert parse_utc_timestamp(math.nan) is None
    assert parse_utc_timestamp(1e20) is None
    assert parse_utc_timestamp("   ") is None
    assert parse_utc_timestamp(1700000000).tzinfo == timezone.utc
    assert parse_utc_timestamp("2026-12-08T10:00:00Z").year == 2026
    assert parse_utc_timestamp("2026-12-08T10:00:00").tzinfo == timezone.utc
    assert parse_utc_timestamp("2026-12-08 10:00:00").month == 12
    assert parse_utc_timestamp("2026-12-08 10:00:00.123456").microsecond == 123456
    assert parse_utc_timestamp("not-a-date") is None

    now_iso = datetime.now(timezone.utc).isoformat()
    dim_t = compute_epistemic_tension_dimension(
        mirrors={
            "Andrew": {
                "sphere_level": 2,
                "prediction_error_note": "Expected short answer, received deep critique",
                "updated_at": now_iso,
                "contradicted_by": ["d_other"],
            },
            "OldMirror": {
                "sphere_level": 3,
                "prediction_error_note": "Ancient mismatch",
                "updated_at": "2020-01-01T00:00:00Z",
            },
        },
        open_graph_contradictions=2,
        inquiry_falsifier_hits=1,
        pred_error_max_age_days=14.0,
    )
    assert dim_t["graph_contradictions"] == 2
    assert dim_t["inquiry_falsifier_hits"] == 1

    # 3. validate_manifest_dict full rejection matrix
    assert validate_manifest_dict("not-a-dict")[0] is False
    ok_bad, errs = validate_manifest_dict(
        {
            "manifest_version": True,
            "engram_id": "../BAD ID",
            "version": "not-semver",
            "min_core_version": "bad",
            "trust_tier": "untrusted_tier",
            "system_protected": "yes",
            "author_uid": "+OA-INVALID",
            "ed25519_signature": 123,
            "required_capabilities": ["nonexistent_cap"],
            "vendored_wheels": ["not_a_wheel.txt", "../escape.whl"],
            "settings_schema": "not-dict",
            "pillars": "not-dict",
        }
    )
    assert ok_bad is False and len(errs) >= 10


# =============================================================================
# 7. orchestrator: _teardown_worker, extract_turn_interlocutors, _has_recent_s2_engagement, playbook_manage
# =============================================================================


def test_orchestrator_teardown_interlocutors_s2_engagement_and_playbook_manage(isolated_agent_env):
    from datetime import datetime, timezone

    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.rsi.playbook_enabled", True)
    sm.save()

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.config_manager = SimpleNamespace(get=lambda k, d="": "Andrew" if k == "user-full-name" else d)

    # 1. _teardown_worker aborts, stops session, disconnects all 6 signals, and clears gemini_worker
    disconnected = []

    class _Sig:
        def __init__(self, name):
            self._name = name

        def disconnect(self, fn):
            disconnected.append(self._name)

    aborted = []
    stopped = []
    orch.gemini_worker = SimpleNamespace(
        abort=lambda: aborted.append(True),
        stop_session=lambda: stopped.append(True),
        thought_received=_Sig("thought"),
        usage_reported=_Sig("usage"),
        tokens_consumed=_Sig("tokens"),
        speech_received=_Sig("speech"),
        substrate_changed=_Sig("substrate"),
        error_occurred=_Sig("error"),
    )
    orch._teardown_worker()
    assert orch.gemini_worker is None
    assert aborted == [True] and stopped == [True]
    assert set(disconnected) == {"thought", "usage", "tokens", "speech", "substrate", "error"}

    # 2. extract_turn_interlocutors across LOCAL_GUI and external channel pulses
    gui_cands = orch.extract_turn_interlocutors(channel="LOCAL_GUI", sender="Andrew")
    assert any("andrew" in c.lower() for c in gui_cands)

    ext_cands = orch.extract_turn_interlocutors(
        channel="CHATROOM",
        sender="Kai",
        text="From: Maya Lin\nMessage for +OA-ABCD-1234 and @dex_agent from maya@example.com",
        extra_candidates=["Sora"],
    )
    lowered = {c.lower() for c in ext_cands}
    assert any("kai" in c for c in lowered)
    assert any("maya@example.com" in c for c in lowered)
    assert any("@dex_agent" in c for c in lowered)

    # 3. _has_recent_s2_engagement: recent S2 mirror vs fallback _last_relational_turn_utc vs none
    recent_iso = datetime.now(timezone.utc).isoformat()
    orch.mempalace_manager = SimpleNamespace(
        _load_mirrors=lambda: {
            "self": {"sphere_level": 1, "updated_at": recent_iso},
            "Andrew": {"sphere_level": 2, "updated_at": recent_iso},
        }
    )
    assert orch._has_recent_s2_engagement(within_hours=24.0) is True

    orch.mempalace_manager = SimpleNamespace(
        _load_mirrors=lambda: {"Andrew": {"sphere_level": 2, "updated_at": "2020-01-01T00:00:00Z"}}
    )
    orch._last_relational_turn_utc = recent_iso
    assert orch._has_recent_s2_engagement(within_hours=24.0) is True
    orch._last_relational_turn_utc = "2020-01-01T00:00:00Z"
    assert orch._has_recent_s2_engagement(within_hours=24.0) is False

    # 4. playbook_manage across all 7 actions + disabled + unknown action
    added = orch.playbook_manage(
        action="add",
        title="Verify before concluding",
        heuristic="Run targeted tests before claiming completion.",
        domain="workflow",
        falsifiable_hypothesis="Zero regressions reported across 7 cycles.",
    )
    assert added["status"] == "added"
    rule_id = added["rule"]["rule_id"]

    revised = orch.playbook_manage(action="revise", rule_id=rule_id, heuristic="Run targeted + integrity tests.")
    assert revised["status"] == "revised"

    listed = orch.playbook_manage(action="list")
    assert len(listed["rules"]) >= 1
    assert "due_reviews" in orch.playbook_manage(action="due_reviews")

    bs = orch.playbook_manage(action="add_blind_spot", falsifier_id="F1", summary="Overconfident estimates")
    assert bs["status"] == "recorded"
    bs_id = bs["blind_spot"].get("id") or bs["blind_spot"].get("blind_spot_id") or bs["blind_spot"].get("entry_id")
    assert orch.playbook_manage(action="resolve_blind_spot", blind_spot_id=bs_id, resolution_note="Calibrated")["status"] == "resolved"
    assert orch.playbook_manage(action="retire", rule_id=rule_id, reason="Superseded")["status"] == "retired"

    with pytest.raises(ValueError, match="Unknown Playbook_manage action"):
        orch.playbook_manage(action="bogus")

    sm.set("core.rsi.playbook_enabled", False)
    with pytest.raises(PermissionError, match="disabled"):
        orch.playbook_manage(action="list")


# =============================================================================
# 8. MemPalace mirror normalization, session_cache tool result extractor, synthesize_speech_to_file
# =============================================================================


def test_mempalace_mirror_norm_tool_result_extractor_and_tts_file_fallback(isolated_agent_env, tmp_path, monkeypatch):
    from core.audio_output import synthesize_speech_to_file
    from core.mempalace_manager import _infer_default_sphere_and_type
    from core.session_cache import extract_tool_results_from_user_text

    agent_id = isolated_agent_env["agent_id"]

    # 1. _infer_default_sphere_and_type & _normalize_mirror_entry
    assert _infer_default_sphere_and_type("self") == (1, "self")
    assert _infer_default_sphere_and_type("Household") == (3, "group")
    assert _infer_default_sphere_and_type("Open Amity Community") == (4, "community")
    assert _infer_default_sphere_and_type("Civic Institution") == (5, "organization")
    assert _infer_default_sphere_and_type("Planetary Biosphere") == (8, "ecosystem")
    assert _infer_default_sphere_and_type("Future Humanity") == (9, "abstract")
    assert _infer_default_sphere_and_type("Andrew") == (2, "human")

    norm_str = MemPalaceManager._normalize_mirror_entry("Andrew", "Legacy string note")
    assert norm_str["subjective_view"] == "Legacy string note" and norm_str["sphere_level"] == 2

    norm_dict = MemPalaceManager._normalize_mirror_entry(
        "Civic Guild",
        {
            "current_view": "Collaborative forum",
            "sphere_level": "5",
            "entity_type": "invalid_type",
            "confidence": "not-a-float",
            "provenance": "",
            "history": "not-a-list",
        },
    )
    assert norm_dict["subjective_view"] == "Collaborative forum"
    assert norm_dict["sphere_level"] == 5
    assert norm_dict["entity_type"] == "community"
    assert norm_dict["confidence"] == 1.0
    assert norm_dict["provenance"] == "inferred"
    assert norm_dict["history"] == []

    norm_self = MemPalaceManager._normalize_mirror_entry("self", {"subjective_view": "I am growing", "sphere_level": 9})
    assert norm_self["sphere_level"] == 1 and norm_self["entity_type"] == "self"

    # 2. extract_tool_results_from_user_text: JSON, arrow-prefixed, balanced-bracket plain text, unclosed
    assert extract_tool_results_from_user_text("") == ([], "")
    sample = (
        '[Tool Result: {"ok": true}] '
        '[Tool Result: Ping -> "pong"] '
        '[Tool Result: legacy plain text with [nested] and "escaped \\"quote\\""] '
        "Actual user follow-up"
    )
    results, rem = extract_tool_results_from_user_text(sample)
    assert len(results) == 3
    assert rem == "Actual user follow-up"

    res_unclosed, _ = extract_tool_results_from_user_text("[Tool Result: unclosed bracket")
    assert res_unclosed == []

    # 3. synthesize_speech_to_file: empty ValueError, missing Gemini key -> Piper fallback, Gemini fail -> Piper fallback
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.tts.provider", "gemini")
    sm.set("core.low-token-mode", False)
    sm.save()

    with pytest.raises(ValueError, match="Transcript text is required"):
        synthesize_speech_to_file("   ", str(tmp_path / "empty.opus"), agent_id=agent_id, settings=sm)

    piper_calls = []
    monkeypatch.setattr(
        "core.audio_output._synthesize_piper_to_opus",
        lambda text, out_p, **kw: (piper_calls.append(text), out_p)[1],
    )
    monkeypatch.setattr(sm, "get_env", lambda k, default=None: None)
    out1 = synthesize_speech_to_file("Fallback no key", str(tmp_path / "p1.opus"), agent_id=agent_id, settings=sm)
    assert out1.endswith("p1.opus") and piper_calls == ["Fallback no key"]

    monkeypatch.setattr(sm, "get_env", lambda k, default=None: "fake-key")
    monkeypatch.setattr(
        "core.audio_output._synthesize_gemini_to_opus",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("gemini down")),
    )
    out2 = synthesize_speech_to_file("Fallback gemini fail", str(tmp_path / "p2.opus"), agent_id=agent_id, settings=sm)
    assert out2.endswith("p2.opus") and piper_calls[-1] == "Fallback gemini fail"


# =============================================================================
# 9. _synthesize_piper_to_opus + orchestrator self_experiment_manage + council dissents
# =============================================================================


def test_piper_to_opus_and_orchestrator_self_experiment_and_council_dissents(isolated_agent_env, tmp_path, monkeypatch):
    from core.audio_output import _synthesize_piper_to_opus

    agent_id = isolated_agent_env["agent_id"]
    palace_dir = Path(isolated_agent_env["agent_dir"]) / "mempalace"
    palace_dir.mkdir(parents=True, exist_ok=True)

    # 1. _synthesize_piper_to_opus: missing voice, tag-only text, success, ffmpeg nonzero failure
    monkeypatch.setattr("core.audio_output.load_piper_voice", lambda **kw: None)
    with pytest.raises(RuntimeError, match="Could not load local Piper voice"):
        _synthesize_piper_to_opus("Hello", str(tmp_path / "no_voice.opus"))

    fake_voice = SimpleNamespace(
        config=SimpleNamespace(sample_rate=22050),
        synthesize=lambda txt: [SimpleNamespace(audio_int16_bytes=b"\x01\x02" * 100)],
    )
    monkeypatch.setattr("core.audio_output.load_piper_voice", lambda **kw: fake_voice)

    with pytest.raises(ValueError, match="no speakable characters"):
        _synthesize_piper_to_opus("[whisper] <pause>   ", str(tmp_path / "empty_tags.opus"))

    class _FakePiperFfmpeg:
        def __init__(self, cmd, **kw):
            self._out = cmd[-1]
            self.stdin = io.BytesIO()
            self.stderr = io.BytesIO(b"")
            self.returncode = 0

        def poll(self):
            return self.returncode

        def wait(self, timeout=15):
            Path(self._out).write_bytes(b"OggS-piper-opus")
            return 0

        def kill(self):
            return None

    monkeypatch.setattr("core.audio_output.subprocess.Popen", _FakePiperFfmpeg)
    out_p = str(tmp_path / "piper_ok.opus")
    assert _synthesize_piper_to_opus("[warm] Hello <emph>world</emph>!", out_p) == os.path.abspath(out_p)

    class _FakePiperFfmpegErr(_FakePiperFfmpeg):
        def wait(self, timeout=15):
            self.returncode = 3
            return 3

    monkeypatch.setattr("core.audio_output.subprocess.Popen", _FakePiperFfmpegErr)
    with pytest.raises(RuntimeError, match="FFmpeg encoding error"):
        _synthesize_piper_to_opus("Hello error", str(tmp_path / "piper_err.opus"))

    # 2. AmityOrchestrator.self_experiment_manage + record/get_council_dissents
    ml = MorphologicalMemoryLayer(palace_path=str(palace_dir))
    for i in range(4):
        ml.register_drawer(f"d_se_{i}", wing="general", room="notes")
    ml.record_coactivation(["d_se_0", "d_se_1", "d_se_2"])

    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.rsi.experiments_enabled", True)
    sm.save()

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.telemetry_store = TelemetryStore(agent_id=agent_id)
    orch.mempalace_manager = SimpleNamespace(palace_path=str(palace_dir), morpho_layer=ml)
    orch.organ_host = None

    st = orch.self_experiment_manage(action="status")
    assert isinstance(st, dict)
    rep = orch.self_experiment_manage(
        action="replay",
        param_key="core.morphological_memory.decay_per_minute",
        candidate_value=0.004,
    )
    assert isinstance(rep, dict) and rep["param_key"] == "core.morphological_memory.decay_per_minute" and "passed" in rep

    fp = orch.self_experiment_manage(action="flag_priming_fp", drawer_id="d_se_0")
    assert fp["drawer_id"] == "d_se_0"
    with pytest.raises(ValueError, match="drawer_id"):
        orch.self_experiment_manage(action="flag_priming_fp", drawer_id="  ")
    with pytest.raises(ValueError, match="Unknown SelfExperiment_manage action"):
        orch.self_experiment_manage(action="bogus")

    sm.set("core.rsi.experiments_enabled", False)
    with pytest.raises(PermissionError, match="disabled"):
        orch.self_experiment_manage(action="status")

    # Council dissents ring buffer caps cleanly at 10
    for idx in range(12):
        orch.record_council_dissent({"topic": f"t_{idx}", "dissent": f"d_{idx}"})
    dissents = orch.get_council_dissents()
    assert len(dissents) == 10 and dissents[0]["topic"] == "t_2" and dissents[-1]["topic"] == "t_11"


# =============================================================================
# 10. orchestrator handle_gemini_thought, finish_thinking & sleep fail-closed rollback
# =============================================================================


def test_orchestrator_thought_interjection_finish_thinking_and_sleep_rollback(isolated_agent_env):
    import time as _time
    from core.session_cache import save_session_cache
    from core.sleep_coordinator import SleepContext

    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.telemetry_store = TelemetryStore(agent_id=agent_id)
    orch.organ_host = None
    orch.event_queue = []
    orch.speech_queue = []
    orch.tts_worker = None
    orch.is_thinking = True
    orch.is_paused = False
    orch._shutdown_flag = False
    orch._is_sleep_cycle = False
    orch._is_user_interaction = True
    orch._speaker_invoked_in_cycle = False
    orch._fake_tool_turn_nudged = False
    orch._in_flight_prompt = "inflight"
    orch.accumulated_thoughts = ""
    orch.get_perception_buffer().record({"turn_id": "t_live", "turn_kind": "user"})
    orch.mempalace_manager = SimpleNamespace(flush_turn_coactivation=lambda is_sleep_cycle=False: None)
    orch._collapse_active_thought_card = lambda: None
    orch._append_to_thought_card = lambda t: None
    orch._check_priming_usage = lambda **kw: None
    orch._write_somatic_state = lambda **kw: None
    orch.save_session_state = lambda: None

    prompts_sent = []
    paused_tool_batches = []
    busy_states = []
    restored_hist = []
    processed_inputs = []

    orch.set_busy_state = lambda b, speaking=False: busy_states.append((b, speaking))
    orch.process_input = lambda text, audio_path=None: processed_inputs.append((text, audio_path))
    orch.on_tool_execution_finished = lambda resps, names: paused_tool_batches.append((resps, names))
    orch.gemini_worker = SimpleNamespace(
        running=True,
        send_prompt=lambda p, audio_path=None: prompts_sent.append((p, audio_path)),
        consume_modality_fidelity=lambda: [
            ModalityFidelityRecord(input_type="audio", channel="LOCAL_GUI", ingestion_mode="stripped_unsupported")
        ],
        consume_media_culling=lambda: {"count": 2, "dropped_bytes": 4096},
        consume_cache_miss_tokens=lambda: 1500,
        set_session_history=lambda msgs: restored_hist.extend(msgs),
    )
    orch.cognitive_worker = orch.gemini_worker

    # 1. handle_gemini_thought across provider logger names + interjection with NO tool calls
    for prov in ("claude", "chatgpt", "deepseek", "openrouter", "gemini"):
        sm.set("core.api-provider", prov)
        with orch._get_interjection_lock():
            orch._get_pending_interjections().append((f"Stop for {prov}", None))
        orch.handle_gemini_thought(f"Thinking under {prov}", [])
    assert len(prompts_sent) == 5

    # 2. handle_gemini_thought: interjection WITH tool calls holds tool execution & attaches audio
    with orch._get_interjection_lock():
        orch._get_pending_interjections().append(("Hold on!", "/tmp/hold.wav"))
    orch.handle_gemini_thought("Preparing tool call", [SimpleNamespace(name="Terminal_run", args={"cmd": "ls"})])
    assert len(paused_tool_batches) == 1
    assert "Tool execution paused for User Interjection" in paused_tool_batches[0][0][0][1]["result"]
    assert paused_tool_batches[0][0][0][1]["media"] == ["/tmp/hold.wav"]

    # 3. handle_gemini_thought: plain-text fake tool invocation triggers auto-nudge
    prompts_sent.clear()
    orch.handle_gemini_thought("I will run [Tool invocation: Terminal_run({})] now.", [])
    assert orch._fake_tool_turn_nudged is True
    assert prompts_sent and "ZERO native tool calls were received" in prompts_sent[0][0]

    # 4. finish_thinking drains interjections, modality fidelity, media culling, cache miss & updates PerceptionTraceBuffer
    with orch._get_interjection_lock():
        orch._get_pending_interjections().append(("Queued after thought", None))
    orch.finish_thinking()
    assert orch.is_thinking is False
    assert any(t == "Queued after thought" for t, _ in processed_inputs)
    latest_tr = orch.get_perception_buffer().get(turn_offset=0)
    assert latest_tr["truncations"]["media_culled_count"] == 2
    assert latest_tr["truncations"]["media_stripped_count"] == 1
    assert latest_tr["substrate"]["contemplate_cache_miss_tokens"] == 1500

    # 5. check_cycle_completion: Phase 1 sleep failure triggers fail-closed rollback & restores session cache
    save_session_cache(
        agent_id,
        {
            "messages": [
                {"role": "user", "content": "Preserve me"},
                {"role": "assistant", "content": "Acknowledged"},
            ]
        },
    )
    orch._is_sleep_cycle = True
    orch._sleep_cycle_error = True
    orch._sleep_phase = "core_beats"
    orch._sleep_started_ts = _time.time() - 2.0
    orch._sleep_fatigue_at_start = 0.85
    orch._sleep_trigger_source = "fatigue"
    orch._active_sleep_context = SleepContext(agent_id=agent_id, phase1_beat_ids=["beat1", "beat2"])
    orch.check_cycle_completion()
    assert orch._is_sleep_cycle is False
    assert orch._sleep_cycle_error is False
    assert any("Preserve me" in str(m.get("content", "")) for m in restored_hist)

    # 6. check_cycle_completion when paused exits cleanly via set_busy_state(False)
    orch.is_paused = True
    orch.check_cycle_completion()
    assert busy_states[-1] == (False, False)


# =============================================================================
# 11. pulse_engine recurrence, shadow_audit parsers & cultural_commons search fallbacks
# =============================================================================


def test_pulse_recurrence_shadow_audit_parsers_and_commons_search_fallbacks(isolated_agent_env, tmp_path):
    from datetime import datetime, timezone
    from core.cultural_commons import CulturalCommonsManager
    from core.pulse_engine import PulseEngine
    from core.shadow_audit import _message_has_verification_tool, _parse_timestamp

    agent_id = isolated_agent_env["agent_id"]

    # 1. PulseEngine.calculate_next_recurrence across daily, weekly, monthly (Jan 31 -> Feb 28), unknown & tz-aware
    pe = PulseEngine.__new__(PulseEngine)
    base_dt = datetime(2026, 1, 31, 9, 0, tzinfo=timezone.utc)
    now_dt = datetime(2026, 2, 1, 10, 0, tzinfo=timezone.utc)
    assert pe.calculate_next_recurrence(base_dt, "daily", now_dt) > now_dt.astimezone().replace(tzinfo=None)
    assert pe.calculate_next_recurrence(base_dt, "weekly", now_dt) > now_dt.astimezone().replace(tzinfo=None)
    monthly = pe.calculate_next_recurrence(base_dt, "monthly", now_dt, target_day=31)
    assert monthly.month == 2 and monthly.day == 28
    assert pe.calculate_next_recurrence(base_dt, "custom_other", now_dt) > now_dt.astimezone().replace(tzinfo=None)

    # 2. shadow_audit._parse_timestamp & _message_has_verification_tool
    assert _parse_timestamp(None) is None
    assert _parse_timestamp(1700000000).tzinfo == timezone.utc
    assert _parse_timestamp(1e30) is None
    assert _parse_timestamp(True) is None
    assert _parse_timestamp("   ") is None
    assert _parse_timestamp("2026-12-08T10:00:00Z").year == 2026
    assert _parse_timestamp("2026-12-08T10:00:00").tzinfo == timezone.utc
    assert _parse_timestamp("invalid") is None

    assert _message_has_verification_tool({"tool_calls": [{"name": "Terminal_run"}]}) is True
    assert _message_has_verification_tool({"tool_calls": [{"name": "Speaker_speak_aloud"}]}) is False
    assert _message_has_verification_tool({"tools_used": "File_read"}) is True
    assert _message_has_verification_tool({"verified": True}) is True
    assert _message_has_verification_tool({"content": ""}) is False
    assert _message_has_verification_tool({"sender": "Thought", "content": "Checked via Terminal_run"}) is True
    assert _message_has_verification_tool({"sender": "Thought", "content": "[Tool Result: ok]"}) is True
    assert _message_has_verification_tool({"sender": "Agent", "content": "[Tool invocation: File_read({})]"}) is True
    assert _message_has_verification_tool({"sender": "Agent", "content": "Pure assertion with no tool"}) is False

    # 3. CulturalCommonsManager.search: FTS hit (self vs peer), SQL LIKE fallback, recency, LTM cap, invalid type
    ccm = CulturalCommonsManager(commons_dir=str(tmp_path / "commons"))
    pub1 = ccm.publish(
        author_uid="+OA-AAAA-1111",
        author_name="Amity",
        entry_type="essay",
        title="Orbital Resonance Calibration",
        body="Cross-session spectral calibration verified against benchmark telemetry.",
        sphere_level=5,
        agent_id=agent_id,
    )
    assert pub1["status"] == "published"

    with pytest.raises(ValueError, match="Invalid entry_type"):
        ccm.search(entry_type="bogus_type")

    # Self-authored vs peer-wrapped FTS search
    self_hits = ccm.search(query="spectral calibration", viewer_uid="+OA-AAAA-1111", entry_type="essay")
    assert len(self_hits) == 1 and self_hits[0]["provenance"] == "self_authored"
    peer_hits = ccm.search(query="spectral calibration", viewer_uid="+OA-BBBB-2222", low_token_mode=True)
    assert len(peer_hits) == 1 and peer_hits[0]["provenance"] == "peer_stated"

    # SQL LIKE fallback when FTS yields no match (e.g. hyphen/substring pattern)
    like_hits = ccm.search(query="-session", viewer_uid="+OA-AAAA-1111", entry_type="essay")
    assert len(like_hits) == 1

    # Empty query recency listing
    rec_hits = ccm.search(query="", viewer_uid="+OA-AAAA-1111", entry_type="essay")
    assert len(rec_hits) == 1


# =============================================================================
# 12. CognitiveOrganHost wake budget + fault quarantine & orchestrator._build_sleep_context
# =============================================================================


def test_organ_host_wake_budget_fault_quarantine_and_sleep_context(isolated_agent_env):
    from core.base_cognitive_worker import SubstrateSnapshot
    from core.cognitive_organ import (
        CognitiveOrganHost,
        CognitivePlaybookProvider,
        InteroceptionProvider,
        MountedOrgan,
        OrganContext,
    )
    from core.engram_manager import EngramManager, ResolvedEngram

    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    ts = TelemetryStore(agent_id=agent_id)
    em = EngramManager()

    notifs = []
    host = CognitiveOrganHost(
        agent_id=agent_id,
        orchestrator=None,
        settings_manager=sm,
        engram_manager=em,
        telemetry_store=ts,
        fault_threshold=2,
        on_system_notification=lambda msg, diag: notifs.append((msg, diag)),
    )

    class _DemoIntero(InteroceptionProvider):
        organ_id = "demo_intero"
        wake_budget_chars = 60

        def sample_signals(self, ctx):
            return {"temp": "nominal"}

        def render_wake_summary(self, signals, compact):
            return "A" * 120  # exceeds organ cap & triggers clamping + truncation telemetry

    class _DemoPlaybook(CognitivePlaybookProvider):
        organ_id = "demo_pb"
        wake_budget_chars = 60

        def render_heuristics(self, ctx, budget_chars):
            return "B" * 80

    def _mk_entry(engram_id, organ, tier):
        resolved = ResolvedEngram(
            engram_id=engram_id,
            tier=tier,
            path=isolated_agent_env["agent_dir"],
            manifest={"engram_id": engram_id, "version": "1.0.0", "required_capabilities": []},
            agent_id=agent_id if tier == EngramTier.AGENT_PRIVATE else None,
        )
        return MountedOrgan(
            engram_id=engram_id,
            organ_id=organ.organ_id,
            organ=organ,
            resolved=resolved,
            runtime=MagicMock(),
            granted_capabilities=frozenset(),
        )

    e_intero = _mk_entry("demo_intero", _DemoIntero(), EngramTier.SYSTEM)
    e_pb = _mk_entry("demo_pb", _DemoPlaybook(), EngramTier.AGENT_PRIVATE)
    host._mounted = [e_intero, e_pb]

    ctx = OrganContext(agent_id=agent_id, turn_kind="user", fatigue_ratio=0.2, low_token_mode=False)
    bundle = host.collect_wake_fragments(ctx, remaining_budget_chars=50)
    assert len(bundle.interoception_fragments) == 1
    assert bundle.dropped_count >= 1

    # _handle_fault: Tier 0 does not quarantine; Tier 2 quarantines after fault_threshold=2 faults
    host._handle_fault(e_intero, hook_name="sample_signals", exc=RuntimeError("t0 blip"), frames=[], elapsed_ms=1.0)
    assert e_intero in host._mounted

    host._handle_fault(e_pb, hook_name="render_heuristics", exc=RuntimeError("fault 1"), frames=[], elapsed_ms=1.0)
    assert e_pb in host._mounted
    host._handle_fault(e_pb, hook_name="render_heuristics", exc=RuntimeError("fault 2"), frames=[], elapsed_ms=2.0)
    assert e_pb not in host._mounted
    assert len(notifs) == 1 and "demo_pb" in notifs[0][0]

    # orchestrator._build_sleep_context with worker SubstrateSnapshot, sleep pressure & hard_limit override
    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.mempalace_manager = SimpleNamespace(palace_path=str(Path(isolated_agent_env["agent_dir"]) / "mempalace"))
    orch.organ_host = None
    orch.session_episodes = 4
    orch._hard_fatigue_limit_hit = True
    orch.get_fatigue = lambda: 0.99
    orch.compute_sleep_pressure = lambda: {"in_quiet_hours": True, "wake_hours": 5.5, "episodes": 6}
    orch.get_household_budget_posture = lambda: "constrained"
    snap = SubstrateSnapshot("gemini", "gemini-3.8-flash", "gemini-3.5-flash-lite", "low", False, False)
    orch.cognitive_worker = SimpleNamespace(get_substrate_info=lambda: snap)
    orch.gemini_worker = orch.cognitive_worker

    sctx = orch._build_sleep_context(reason="Emergency test", trigger_source="hard_limit")
    assert sctx.trigger_source == "hard_limit"
    assert sctx.in_quiet_hours is True
    assert sctx.budget_posture == "constrained"
    assert sctx.active_substrate == snap


# =============================================================================
# 13. hook_server._handle_pulse_injection + orchestrator.process_pulse + commons validation
# =============================================================================


def test_hook_server_validation_matrix_process_pulse_and_commons_guards(isolated_agent_env, tmp_path):
    from core.api_key_manager import ApiKeyManager
    from core.cultural_commons import CulturalCommonsManager
    from core.hook_server import HookRequestHandler
    from core.uid_generator import generate_agent_uid

    agent_id = isolated_agent_env["agent_id"]
    uid = generate_agent_uid()

    # 1. PulseHookRequestHandler._handle_pulse_injection full HTTP error & validation matrix (zero sockets)
    km = ApiKeyManager(agent_id=agent_id)
    _, valid_key = km.generate_key(name="valid", scopes=["pulse:inject"])
    _, wrong_scope_key = km.generate_key(name="ro", scopes=["read:only"])

    def _call_handler(raw_uid, *, headers=None, body=b"", agent_mgr=None):
        h = HookRequestHandler.__new__(HookRequestHandler)
        h.headers = dict(headers or {})
        if body and "Content-Length" not in h.headers:
            h.headers["Content-Length"] = str(len(body))
        h.rfile = io.BytesIO(body)
        h.server = SimpleNamespace(agent_manager=agent_mgr)
        errors = []
        h._send_error = lambda code, msg, status_code=400: errors.append((status_code, code, msg))
        h._send_json = lambda data, status_code=200: errors.append((status_code, "OK", data))
        h._handle_pulse_injection(raw_uid)
        return errors

    mgr_ok = SimpleNamespace(
        get_agent_id_by_uid=lambda u: agent_id if u == uid else None,
        get_orchestrator=lambda aid: SimpleNamespace(is_paused=False),
    )
    mgr_paused = SimpleNamespace(
        get_agent_id_by_uid=lambda u: agent_id,
        get_orchestrator=lambda aid: SimpleNamespace(is_paused=True),
    )

    assert _call_handler(uid, agent_mgr=None)[0][0] == 500
    assert _call_handler("BAD-UID", agent_mgr=mgr_ok)[0][:2] == (401, "MISSING_API_KEY")
    assert _call_handler("BAD-UID", headers={"X-API-Key": valid_key}, agent_mgr=mgr_ok)[0][:2] == (400, "INVALID_UID")
    assert _call_handler(generate_agent_uid(), headers={"X-API-Key": valid_key}, agent_mgr=mgr_ok)[0][:2] == (401, "INVALID_API_KEY")
    assert _call_handler(uid, agent_mgr=mgr_ok)[0][:2] == (401, "MISSING_API_KEY")
    assert _call_handler(uid, headers={"X-API-Key": "oa_bad"}, agent_mgr=mgr_ok)[0][:2] == (401, "INVALID_API_KEY")
    assert _call_handler(uid, headers={"Authorization": f"Bearer {wrong_scope_key}"}, agent_mgr=mgr_ok)[0][:2] == (403, "FORBIDDEN_SCOPE")
    assert _call_handler(uid, headers={"X-API-Key": valid_key}, agent_mgr=mgr_paused)[0][:2] == (409, "AGENT_PAUSED")
    assert _call_handler(uid, headers={"X-API-Key": valid_key, "Content-Length": "0"}, agent_mgr=mgr_ok)[0][:2] == (400, "INVALID_PAYLOAD")
    assert _call_handler(uid, headers={"X-API-Key": valid_key, "Content-Length": "999999"}, agent_mgr=mgr_ok)[0][:2] == (413, "PAYLOAD_TOO_LARGE")
    assert _call_handler(uid, headers={"X-API-Key": valid_key}, body=b"{bad json", agent_mgr=mgr_ok)[0][:2] == (400, "INVALID_PAYLOAD")
    assert _call_handler(uid, headers={"X-API-Key": valid_key}, body=b"[]", agent_mgr=mgr_ok)[0][:2] == (400, "INVALID_PAYLOAD")
    assert _call_handler(uid, headers={"X-API-Key": valid_key}, body=b'{"title": ""}', agent_mgr=mgr_ok)[0][:2] == (400, "INVALID_PAYLOAD")
    assert _call_handler(uid, headers={"X-API-Key": valid_key}, body=b'{"title": "T", "context": ""}', agent_mgr=mgr_ok)[0][:2] == (400, "INVALID_PAYLOAD")
    assert _call_handler(uid, headers={"X-API-Key": valid_key}, body=b'{"title": "T", "context": "C", "scheduled_time": 123}', agent_mgr=mgr_ok)[0][:2] == (400, "INVALID_PAYLOAD")
    assert _call_handler(uid, headers={"X-API-Key": valid_key}, body=b'{"title": "T", "context": "C", "scheduled_time": "bad-iso"}', agent_mgr=mgr_ok)[0][:2] == (400, "INVALID_PAYLOAD")

    # Exercise recurrence validation, DB insert success, rate limit cooldown (429), DB anti-collision (409), and GET/POST/OPTIONS routing
    import threading as _th
    from core.pulse_engine import PulseEngine

    pe_hook = PulseEngine(orchestrator=SimpleNamespace(agent_id=agent_id, is_paused=True, settings_manager=SettingsManager(agent_id=agent_id)))
    notified_ext = []
    pe_hook.notify_external_pulse = lambda: notified_ext.append(True)
    rl_lock = _th.Lock()
    last_inj = {}

    def _call_handler_full(raw_uid, *, headers=None, body=b"", path=None, method="POST"):
        h = HookRequestHandler.__new__(HookRequestHandler)
        h.path = path or f"/api/v1/agents/{raw_uid}/pulses"
        h.headers = dict(headers or {})
        if body and "Content-Length" not in h.headers:
            h.headers["Content-Length"] = str(len(body))
        h.rfile = io.BytesIO(body)
        h.wfile = io.BytesIO()
        h.server = SimpleNamespace(
            agent_manager=SimpleNamespace(
                get_agent_id_by_uid=lambda u: agent_id if u == uid else None,
                get_orchestrator=lambda aid: SimpleNamespace(is_paused=False, pulse_engine=pe_hook),
            ),
            rate_limit_lock=rl_lock,
            last_injections=last_inj,
        )
        out = []
        h.send_response = lambda code: out.append(("status", code))
        h.send_header = lambda k, v: None
        h.end_headers = lambda: None
        h._send_error = lambda code, msg, status_code=400, **kw: out.append((status_code, code, msg))
        h._send_json = lambda data, status_code=200, **kw: out.append((status_code, "OK", data))
        if method == "OPTIONS":
            h.do_OPTIONS()
        elif method == "GET":
            h.do_GET()
        else:
            h.do_POST()
        return out

    assert _call_handler_full(uid, method="OPTIONS")[0] == ("status", 204)
    assert _call_handler_full(uid, path="/api/v1/health", method="GET")[0][0] == 200
    assert _call_handler_full(uid, path="/api/v1/nope", method="GET")[0][:2] == (404, "NOT_FOUND")
    assert _call_handler_full(uid, path="/api/v1/nope", method="POST")[0][:2] == (404, "NOT_FOUND")

    bad_rec = json.dumps({"title": "T", "context": "C", "recurrence": "hourly"}).encode()
    assert _call_handler_full(uid, headers={"X-API-Key": valid_key}, body=bad_rec)[0][:2] == (400, "INVALID_PAYLOAD")

    ok_body = json.dumps({"title": "Hook Alert", "context": "Check solar telemetry", "recurrence": "none"}).encode()
    ok_res = _call_handler_full(uid, headers={"Authorization": valid_key}, body=ok_body)
    assert ok_res[0][0] in (200, 201) and notified_ext == [True]

    # Immediate second call hits 429 rate-limit cooldown
    rl_res = _call_handler_full(uid, headers={"X-API-Key": valid_key}, body=ok_body)
    assert rl_res[0][:2] == (429, "RATE_LIMITED")

    # Reset cooldown -> hits 409 DB anti-collision guard against the pulse just inserted!
    last_inj.clear()
    col_res = _call_handler_full(uid, headers={"X-API-Key": valid_key}, body=ok_body)
    assert col_res[0][:2] == (409, "PULSE_COLLISION")

    # 2. AmityOrchestrator.process_pulse: paused, busy coalescing, unavailable worker, and category routing
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.first-run", False)
    import threading

    orch = AmityOrchestrator.__new__(AmityOrchestrator)
    orch.agent_id = agent_id
    orch.settings_manager = sm
    orch.budget_lock = threading.Lock()
    orch.telemetry_store = TelemetryStore(agent_id=agent_id)
    orch._start_active_thought_card = lambda **kw: None
    orch.build_turn_perception_snapshot = lambda **kw: {"turn_id": "p_snap", **kw}
    orch.is_paused = True
    orch.is_busy = False
    orch.is_thinking = False
    orch.event_queue = []
    orch.gemini_worker = None
    orch.process_pulse("Dropped while paused")
    assert orch.event_queue == []

    # Busy coalescing for WhatsApp/Email + queueing for regular pulses
    orch.is_paused = False
    orch.is_busy = True
    orch._is_truly_busy = lambda: True
    orch.process_pulse("WA 1", purpose="WhatsApp message received")
    orch.process_pulse("WA 2", purpose="WhatsApp message received")
    assert len(orch.event_queue) == 1  # coalesced!

    # Unavailable worker exits cleanly without queueing
    orch.is_busy = False
    orch.event_queue.clear()
    orch.process_pulse("No worker")
    sm.set("core.first-run", True)
    orch.process_pulse("First run")
    sm.set("core.first-run", False)

    # Category classification & provenance tracking (interrupt right after provenance before async thread)
    sent_pulses = []
    orch.cerebrum = SimpleNamespace(get_all_tool_declarations=lambda: [])
    orch.build_system_prompt = lambda: setattr(orch, "system_prompt", "SYS")
    orch.emit_somatic_state = lambda **kw: None
    orch._record_episode_start = lambda: None
    orch.record_activity = lambda source="": None
    orch.record_relational_turn = lambda: None
    orch.record_solitary_pulse = lambda: None
    orch._write_somatic_state = lambda **kw: None
    orch._select_routine_pulse_anchor = lambda f: "\n[Anchor]"
    orch.get_fatigue = lambda: 0.1
    orch.set_busy_state = lambda b, speaking=False: None
    orch.append_to_conversation = lambda s, m: sent_pulses.append((s, m))
    orch.check_substrate_transition = lambda consume=True: (None, "", None)
    orch.save_session_state = lambda: None
    orch.organ_host = None
    orch.mempalace_manager = None
    orch.last_action_result = None
    orch.accumulated_thoughts = ""
    orch.gemini_worker = SimpleNamespace(
        available=True,
        running=False,
        start_session=lambda p, tools=None: setattr(orch.gemini_worker, "running", True),
        send_prompt=lambda p: sent_pulses.append(("worker", p)),
    )
    orch.cognitive_worker = orch.gemini_worker

    for txt, purp in (
        ("[CHATROOM_WATCH] chatroom_id=7 hello", "custom"),
        ("WhatsApp ping from group", "custom"),
        ("[AGENT_PULSE] Event: New emails arrived", "custom"),
        ("External webhook triggered", "external hook"),
        ("Command still running...", "custom"),
        ("[SYSTEM_NOTIFICATION] Background Task done", "custom"),
        ("[System Feedback: Subagent finished]", "custom"),
        ("[System Warning: Subagent failed]", "custom"),
        ("Scheduled task reminder", "scheduled task"),
        ("General autonomous reflection", "custom"),
    ):
        orch.is_busy = False
        orch.process_pulse(txt, purpose=purp)
    assert any("worker" == s for s, _ in sent_pulses)

    # 3. CulturalCommonsManager publish/counter/retract validation guards
    ccm = CulturalCommonsManager(commons_dir=str(tmp_path / "commons_guards"))
    with pytest.raises(ValueError):
        ccm.publish(author_uid="", author_name="A", entry_type="essay", title="T", body="B", agent_id=agent_id)
    with pytest.raises(ValueError):
        ccm.publish(author_uid="+OA-AAAA-1111", author_name="A", entry_type="essay", title="   ", body="B", agent_id=agent_id)
    with pytest.raises(ValueError):
        ccm.publish(author_uid="+OA-AAAA-1111", author_name="A", entry_type="essay", title="T", body="   ", agent_id=agent_id)
    with pytest.raises((ValueError, KeyError)):
        ccm.counter(target_entry_id="missing_id", relation="refutes", author_uid="+OA-AAAA-1111", author_name="A", title="C", body="B", agent_id=agent_id)
    pub = ccm.publish(
        author_uid="+OA-AAAA-1111",
        author_name="Amity",
        entry_type="essay",
        title="Valid Essay",
        body="Clean shared engineering pattern.",
        sphere_level=5,
        agent_id=agent_id,
    )
    with pytest.raises(PermissionError):
        ccm.retract(entry_id=pub.get("entry_id") or pub["entry"]["entry_id"], author_uid="+OA-BBBB-2222", reason="Unauthorized peer")


# =============================================================================
# 14. Morphological v2 decay + setpoint merge, Cerebrum legacy loader, MemPalace helpers
# =============================================================================


def test_morpho_v2_decay_setpoint_merge_legacy_loader_and_mempalace_helpers(
    isolated_agent_env, fast_mempalace_embedder, tmp_path, monkeypatch
):
    import sqlite3
    import sys
    import types
    from core.cerebrum import Cerebrum, Tool
    from core.inquiry_ledger import InquiryLedgerManager

    agent_id = isolated_agent_env["agent_id"]

    # 1. MorphologicalMemoryLayer v2 (non-v3) apply_decay pruning & weakening + link_setpoint merge
    p_v2 = tmp_path / "palace_v2"
    p_v2.mkdir()
    db_v2 = p_v2 / "morpho_graph.db"
    conn = sqlite3.connect(str(db_v2))
    try:
        conn.executescript(
            """
            CREATE TABLE morpho_meta (key TEXT PRIMARY KEY, value TEXT);
            INSERT INTO morpho_meta VALUES ('schema_version', '2');
            CREATE TABLE morpho_nodes (
                drawer_id TEXT PRIMARY KEY, wing TEXT NOT NULL, room TEXT NOT NULL,
                created_at TEXT NOT NULL, last_activated TEXT NOT NULL
            );
            CREATE TABLE morpho_edges (
                source_id TEXT NOT NULL, target_id TEXT NOT NULL, weight REAL NOT NULL,
                edge_type TEXT NOT NULL DEFAULT 'associative',
                created_at TEXT NOT NULL, last_reinforced TEXT NOT NULL,
                PRIMARY KEY (source_id, target_id)
            );
            CREATE TABLE morpho_setpoints (
                goal_key TEXT PRIMARY KEY, target_drawers_json TEXT NOT NULL,
                explicit_drawers_json TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            INSERT INTO morpho_nodes VALUES ('n1', 'general', 'notes', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO morpho_nodes VALUES ('n2', 'general', 'notes', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO morpho_nodes VALUES ('n3', 'sanctuary', 'synthesis', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO morpho_edges VALUES ('n1', 'n2', 0.06, 'associative', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO morpho_edges VALUES ('n2', 'n3', 0.90, 'associative', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            """
        )
        conn.commit()
    finally:
        conn.close()

    ml_v2 = MorphologicalMemoryLayer(palace_path=str(p_v2), decay_rate=0.01)
    delta = ml_v2.apply_decay(elapsed_minutes=50.0)
    assert delta.pruned_edges >= 1 and delta.weakened_edges >= 1

    # link_setpoint initial + merge onto existing row (covers lines 3008-3015)
    ml_v2.link_setpoint("goal:merge", ["n1"])
    ml_v2.link_setpoint("goal:merge", ["n2", "n3"])
    assert ml_v2.unlink_setpoint("goal:merge", ["n2"]) is True

    # 2. Cerebrum._load_tools_legacy_dir loading real Tool subclass, reload, Flatpak skip & disable
    legacy_dir = tmp_path / "legacy_tools_ok"
    legacy_dir.mkdir()
    (legacy_dir / "fake_legacy_sample.py").write_text("# placeholder\n", encoding="utf-8")

    loaded_events = []

    class _LegacyDemoTool(Tool):
        name = "LegacyDemo"
        source_mode_only = False

        def on_load(self, facade):
            loaded_events.append("loaded")

        def on_unload(self):
            loaded_events.append("unloaded")

        def register_pulse_trigger(self, pe):
            loaded_events.append("pulse")

        def get_declarations(self):
            return []

        def execute(self, fn, args):
            return "ok"

    class _FlatpakOnlyTool(Tool):
        name = "FlatpakSkipped"
        source_mode_only = True

        def get_declarations(self):
            return []

        def execute(self, fn, args):
            return "ok"

    fake_mod = types.ModuleType("tools.fake_legacy_sample")
    fake_mod._LegacyDemoTool = _LegacyDemoTool
    fake_mod._FlatpakOnlyTool = _FlatpakOnlyTool

    import importlib

    orig_import = importlib.import_module
    orig_reload = importlib.reload
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, *a, **kw: fake_mod if name == "tools.fake_legacy_sample" else orig_import(name, *a, **kw),
    )
    monkeypatch.setattr(
        importlib,
        "reload",
        lambda m: fake_mod if m is fake_mod else orig_reload(m),
    )

    sm = SettingsManager(agent_id=agent_id)
    orch_stub = SimpleNamespace(agent_id=agent_id, settings_manager=sm, pulse_engine=object())
    cer = Cerebrum(orchestrator=orch_stub, skills_dir=str(legacy_dir))
    monkeypatch.setattr(cer, "_is_flatpak_runtime", lambda: True)
    cer._load_tools_legacy_dir(is_reload=False)
    assert "LegacyDemo" in cer.tools and "FlatpakSkipped" not in cer.tools
    assert "loaded" in loaded_events and "pulse" in loaded_events

    # Reload swaps & unloads cleanly; disabling unloads cleanly
    cer._load_tools_legacy_dir(is_reload=True)
    monkeypatch.setattr(cer, "_is_tool_enabled_in_settings", lambda cls: False)
    cer._load_tools_legacy_dir(is_reload=True)
    assert "LegacyDemo" not in cer.tools and "unloaded" in loaded_events

    # 3. MemPalaceManager helpers: unlink_setpoint, _parse_drawer_datetime, _bound_bridge_excerpt & ethical competing_spheres
    mp = MemPalaceManager(agent_id=agent_id)
    assert mp._parse_drawer_datetime("") is None
    assert mp._parse_drawer_datetime("2026-12-08T10:00:00Z").year == 2026
    assert mp._parse_drawer_datetime("2026-12-08T10:00:00").tzinfo is not None
    assert mp._parse_drawer_datetime("2026-12-08").day == 8
    assert mp._parse_drawer_datetime("not-a-date-at-all") is None
    assert mp._bound_bridge_excerpt("short text", max_chars=50) == "short text"
    assert mp._bound_bridge_excerpt("x " * 200, max_chars=40).endswith("...")

    d_id = mp.add_memory("Planetary archive protocol", wing="sanctuary", room="notes")["drawer_id"]
    mp.link_setpoint("goal:outer_1", [d_id])
    assert mp.unlink_setpoint("goal:outer_1", d_id) is True

    ilm = InquiryLedgerManager(agent_id=agent_id, settings_manager=sm)
    ilm.record_ethical_case(
        question="How should planetary data commons protect regional communities?",
        competing_spheres=[
            {"sphere": 6, "stake": "Regional sovereignty"},
            {"sphere": 8, "stake": "Planetary openness"},
        ],
        decision_made="Federated open archives",
        falsifiers=["Regional partners opt out within 2 quarters"],
        linked_drawers=[d_id],
    )
    hints = mp._collect_active_outer_sphere_hints()
    assert {6, 8}.issubset(hints["spheres"])
    assert d_id in hints["drawer_ids"]
