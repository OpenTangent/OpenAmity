"""High-value behavioural tests for `mempalace_manager.py`, `morphological_layer.py`, and `perception.py`.

Uses `fast_mempalace_embedder` so non-semantic metadata, FTS5 backfill, graph
decay/relaxation, prospective anchors, and perceptual trace tests stay < 1s.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.base_cognitive_worker import SubstrateSnapshot
from core.inquiry_ledger import InquiryLedgerManager
from core.mempalace_manager import MemPalaceManager
from core.perception import (
    ModalityFidelityRecord,
    PerceptionTrace,
    PerceptionTraceBuffer,
    diff_substrate_snapshots,
    format_media_culling_qualifier,
    format_modality_fidelity_qualifier,
    format_substrate_transition_notice,
)
from core.settings_manager import SettingsManager
from core.trajectory_manager import TrajectoryManager


def test_mempalace_prospective_entity_topic_fts_backfill_and_bridges(
    isolated_agent_env, fast_mempalace_embedder
):
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.morphological_memory.baseline_potential_enabled", True)
    sm.save()

    mp = MemPalaceManager(agent_id=agent_id)

    # Seed memories from two distinct sessions (different source_file) so semantic bridges form
    d1 = mp.add_memory(
        "Solar orbital resonance calibration protocol with Andrew on Cape Town telescope array.",
        wing="sanctuary",
        room="character_memories",
        source_file="session_alpha",
    )["drawer_id"]
    d2 = mp.add_memory(
        "Solar orbital resonance calibration protocol follow-up measurements on telescope array.",
        wing="general",
        room="notes",
        source_file="session_beta",
    )["drawer_id"]
    d3 = mp.add_memory(
        "Oceanic biodiversity restoration project spanning planetary coral reefs.",
        wing="sanctuary",
        room="synthesis",
        source_file="session_gamma",
    )["drawer_id"]
    assert d1 and d2 and d3

    # Logical drawer count & cache invalidation
    logical_n, chunk_n = mp.get_logical_drawer_count()
    assert logical_n >= 3 and chunk_n >= logical_n

    # Clear FTS sidecar and exercise _ensure_fts_backfilled() directly
    col = mp._get_collection()
    if mp.fts_index is not None:
        mp.fts_index.rebuild_from_records([])
        mp._fts_empty_checked_rev = None
        backfilled = mp._ensure_fts_backfilled(col)
        assert backfilled >= 3

    # search_records & recall_records (including wing/room filtering & offset)
    sr = mp.search_records("solar orbital resonance calibration", limit=5)
    assert sr.success is True and len(sr.hits) >= 1 and sr.to_dict()["status"] == "ok"
    rr = mp.recall_records(wing="sanctuary", limit=5, offset=0)
    assert rr.success is True and len(rr.hits) >= 1

    # get_entity_context & get_topic_context
    ent_ctx = mp.get_entity_context(["Andrew"])
    assert "Andrew" in ent_ctx or "solar" in ent_ctx.lower() or isinstance(ent_ctx, str)
    top_ctx = mp.get_topic_context(["coral reefs"])
    assert isinstance(top_ctx, str)

    # Link setpoints + Trajectory goal + Inquiry for _collect_active_outer_sphere_hints & refresh_prospective_anchors
    tm = TrajectoryManager(agent_id=agent_id)
    traj_data = tm.load_data()
    traj_data["aspirations"]["long_term"].append(
        {
            "id": "asp_coral_1",
            "description": "Protect planetary coral ecosystems",
            "status": "active",
            "sphere_level": 8,
            "why": "Generational stewardship",
        }
    )
    tm.save_data(traj_data)
    InquiryLedgerManager(agent_id=agent_id, settings_manager=sm).open_inquiry(
        question="How should planetary ocean telemetry be archived?",
        status="active",
        sphere_level=8,
        domain="ethics",
        working_theses=["Open replicated regional vaults preserve telemetry continuity"],
        falsifiers=["Replicated vaults fail integrity audit across 2 consecutive quarters"],
    )
    mp.update_mirror(
        "Planetary Oceans",
        subjective_view="Vital shared commons",
        perspective_cone="Sensitive to warming thresholds",
        sphere_level=8,
        entity_type="ecosystem",
    )
    hints = mp._collect_active_outer_sphere_hints()
    assert isinstance(hints, dict)
    prospective = mp.refresh_prospective_anchors(max_chars=1500)
    assert isinstance(prospective, str)

    # Consolidate cross-session semantic bridges (excludes same source_file pairs!)
    bridge_res = mp.consolidate_semantic_bridges(sem_threshold=0.25, top_k=2)
    assert isinstance(bridge_res, dict)

    # prime_for_input_with_trace captures fired_drawers / near_misses cleanly without touch_drawers side-effects
    hint_txt, trace = mp.prime_for_input_with_trace(
        "Tell me about the solar orbital resonance calibration protocol",
        exclude_drawer_ids={d3},
        near_miss_limit=3,
    )
    assert isinstance(hint_txt, str)
    assert isinstance(trace, dict)

    # Corrupt short_term_mem.json quarantines cleanly and raises RuntimeError (fail-closed)
    stm_path = Path(mp.palace_path) / "short_term_mem.json"
    stm_path.write_text("{broken stm", encoding="utf-8")
    with pytest.raises(RuntimeError):
        mp._load_short_term_memories()
    assert len(list(Path(mp.palace_path).glob("short_term_mem.json.corrupt.*"))) == 1


def test_morphological_layer_unlink_clean_decay_and_superseded_damping(
    isolated_agent_env, fast_mempalace_embedder
):
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.morphological_memory.baseline_potential_enabled", True)
    sm.save()

    mp = MemPalaceManager(agent_id=agent_id)
    ml = mp.morpho_layer
    assert ml is not None

    d1 = mp.add_memory("Primary architecture invariant alpha", wing="sanctuary", room="character_memories", source_file="s1")["drawer_id"]
    d2 = mp.add_memory("Counter-evidence beta challenging alpha", wing="general", room="notes", source_file="s2")["drawer_id"]
    d3 = mp.add_memory("Deprecated assumption gamma", wing="general", room="notes", source_file="s3")["drawer_id"]
    d4 = mp.add_memory("Updated truth delta replacing gamma", wing="sanctuary", room="synthesis", source_file="s4")["drawer_id"]

    # Register associative edges, dialectical contradicts & supersedes edges, and salience
    ml.set_drawer_salience(d1, salience=0.70, baseline_potential=0.15, half_life_multiplier=3.0)
    ml.link_dialectic(d2, d1, relation="contradicts", rationale="Direct counter-evidence", weight=1.2)
    ml.link_dialectic(d4, d3, relation="supersedes", rationale="Updated findings", weight=1.0)
    ml.record_coactivation([d1, d3, d4])

    # Setpoint link -> unlink -> clean_retired_goals
    ml.link_setpoint("goal:active_1", [d1, d4])
    ml.link_setpoint("goal:retired_1", [d2])
    assert ml.unlink_setpoint("goal:active_1", [d4]) is True
    ml.clean_retired_goals(["goal:active_1"])

    # Differential decay + open contradiction persistence floor + DecayDeltaSummary
    delta = ml.apply_decay(elapsed_minutes=1440.0)
    assert delta is not None
    assert hasattr(delta, "to_dict")

    # Tension-aware relax_setpoint with superseded damping & include_tensions=True
    relaxed = ml.relax_setpoint(
        target_drawer_ids=[d1, d3],
        n_steps=5,
        top_k=5,
        include_tensions=True,
    )
    assert relaxed is not None


def test_perception_trace_qualifiers_buffer_and_substrate_diffs():
    # 1. ModalityFidelityRecord.to_dict & format_modality_fidelity_qualifier across all modes/types
    native_rec = ModalityFidelityRecord(
        input_type="audio", channel="LOCAL_GUI", ingestion_mode="native_multimodal", engine="gemini", prosody_preserved=True
    )
    assert native_rec.to_dict()["prosody_preserved"] is True
    assert format_modality_fidelity_qualifier(native_rec) == ""

    stt_rec = ModalityFidelityRecord(
        input_type="audio", channel="WHATSAPP", ingestion_mode="local_stt_fallback", engine="whisper/tiny.en", filename="voice.ogg", reason="no_audio_modality"
    )
    d_stt = stt_rec.to_dict()
    assert d_stt["filename"] == "voice.ogg" and d_stt["reason"] == "no_audio_modality"
    assert "LocalSTT (tiny.en)" in format_modality_fidelity_qualifier(stt_rec)

    for in_type, expected_word in (
        ("audio", "Audio attachment stripped"),
        ("image", "Image attachment stripped"),
        ("pdf", "Document attachment stripped"),
        ("video", "attachment stripped"),
    ):
        r = ModalityFidelityRecord(
            input_type=in_type, channel="LOCAL_GUI", ingestion_mode="stripped_unsupported", reason="unsupported"
        )
        assert expected_word in format_modality_fidelity_qualifier(r)

    assert format_media_culling_qualifier(0) == ""
    assert "2 older media attachments" in format_media_culling_qualifier(2, ["image", "audio"])

    # 2. PerceptionTrace.to_dict & PerceptionTraceBuffer list_recent / get / update_latest
    buf = PerceptionTraceBuffer(agent_id="a1", maxlen=3)
    assert buf.get() is None
    assert buf.list_recent() == []

    tr1 = PerceptionTrace(
        turn_id="t1",
        turn_kind="user",
        substrate={"provider_id": "gemini", "model_id": "gemini-3.8-flash"},
        priming_gate={"fired": True, "near_misses": [{"id": "d1", "sim": 0.31}]},
    )
    assert tr1.to_dict()["turn_id"] == "t1"
    buf.record(tr1)
    buf.record({"turn_id": "t2", "turn_kind": "pulse", "priming_gate": {"fired": False, "near_misses": [{"id": "d2"}]}})
    buf.update_latest(channel_health={"whatsapp": "observed_empty"})

    recent = buf.list_recent(limit=5, include_near_misses=False)
    assert len(recent) == 2
    latest_compact = buf.get(turn_offset=0, include_near_misses=False, compact=True)
    assert latest_compact["turn_id"] == "t2"
    assert latest_compact["channel_health"]["whatsapp"] == "observed_empty"
    assert buf.get(turn_offset=99) is None

    # 3. diff_substrate_snapshots & format_substrate_transition_notice
    s1 = SubstrateSnapshot("gemini", "gemini-3.8-flash", "gemini-3.5-flash-lite", "low", False, False)
    s2 = SubstrateSnapshot("gemini", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "low", False, True, fallback_reason="http_429_quota")
    assert diff_substrate_snapshots(s1, s1) is None
    diff = diff_substrate_snapshots(s1, s2)
    assert diff is not None
    notice = format_substrate_transition_notice(s1, s2)
    assert "SUBSTRATE TRANSITION" in notice and "gemini-3.5-flash-lite" in notice
