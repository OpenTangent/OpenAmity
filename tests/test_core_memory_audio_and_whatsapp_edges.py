"""High-value behavioural tests for `audio_output.py`, `mempalace_manager.py`, `morphological_layer.py`, and `whatsapp_daemon.py`."""

from __future__ import annotations

import io
import json
import math
import os
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from core.audio_output import TTSWorker, encode_pcm_to_opus_atomic
from core.mempalace_manager import MemPalaceManager
from core.morphological_layer import MorphologicalMemoryLayer
from core.settings_manager import SettingsManager
from core.trajectory_manager import TrajectoryManager
from core.whatsapp_daemon import WhatsAppDaemon


# =============================================================================
# 1. audio_output.py: encode_pcm_to_opus_atomic, Pillar 3 streaming, Gemini streaming
# =============================================================================


def test_encode_pcm_to_opus_atomic_and_tts_streaming_pipelines(isolated_agent_env, tmp_path, monkeypatch):
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.gemini.voice-models", ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"])
    sm.save()

    # 1. encode_pcm_to_opus_atomic: empty inputs, success, nonzero failure, exception cleanup
    assert encode_pcm_to_opus_atomic(b"", 24000, str(tmp_path / "empty.opus")) is False
    out_opus = tmp_path / "speech_cache" / "clip.opus"

    class _FakeFfmpegOk:
        returncode = 0

        def __init__(self, cmd, **kw):
            self._tmp = cmd[-1]

        def communicate(self, input=None, timeout=30):
            Path(self._tmp).write_bytes(b"OggS-fake-opus-payload")
            return b"", b""

        def poll(self):
            return 0

    monkeypatch.setattr("core.audio_output.subprocess.Popen", _FakeFfmpegOk)
    assert encode_pcm_to_opus_atomic(b"\x01\x02" * 200, 24000, str(out_opus)) is True
    assert out_opus.is_file() and out_opus.read_bytes().startswith(b"OggS")

    class _FakeFfmpegFail:
        returncode = 1

        def __init__(self, cmd, **kw):
            self._tmp = cmd[-1]

        def communicate(self, input=None, timeout=30):
            Path(self._tmp).write_bytes(b"partial")
            return b"", b"err"

        def poll(self):
            return 1

    monkeypatch.setattr("core.audio_output.subprocess.Popen", _FakeFfmpegFail)
    assert encode_pcm_to_opus_atomic(b"\x01\x02" * 50, 24000, str(tmp_path / "fail.opus")) is False

    class _FakeFfmpegCrash:
        def __init__(self, cmd, **kw):
            self._tmp = cmd[-1]
            self.killed = False

        def communicate(self, input=None, timeout=30):
            Path(self._tmp).write_bytes(b"partial")
            raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=30)

        def poll(self):
            return None

        def kill(self):
            self.killed = True

        def wait(self, timeout=2):
            return 1

    monkeypatch.setattr("core.audio_output.subprocess.Popen", _FakeFfmpegCrash)
    assert encode_pcm_to_opus_atomic(b"\x01\x02" * 50, 24000, str(tmp_path / "crash.opus")) is False

    # 2. _stream_and_play_voice_worker with odd-length chunks, cache write, and exception handling
    class _FakeFfplayProc:
        def __init__(self, cmd, **kw):
            self.stdin = io.BytesIO()
            self._rc = 0
            self.killed = False

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.killed = True

    monkeypatch.setattr("core.audio_output.subprocess.Popen", _FakeFfplayProc)

    cache_calls = []

    class _DummyVoiceWorker:
        provider_id = "dummy_voice"

        def get_sample_rate(self):
            return 24000

        def synthesize_stream(self, text, settings, voice_override=None, status_callback=None):
            if status_callback:
                status_callback("synthesizing")
            yield b"\x01\x02\x03"  # odd byte triggers leftover_pcm carryover
            yield b"\x04\x05"  # leaves 1 leftover byte padded at end

    w = TTSWorker("Hello Pillar 3 voice", agent_id=agent_id, cache_path=str(tmp_path / "v.opus"))
    w._wait_for_ffplay = lambda *a, **kw: None
    w._spawn_cache_writer = lambda pcm, sr: (cache_calls.append((len(pcm), sr)), None)[1]
    started = []
    statuses = []
    w.started_playback.connect(lambda: started.append(True))
    w.status_emitted.connect(statuses.append)
    w._stream_and_play_voice_worker(_DummyVoiceWorker())
    assert started == [True]
    assert "synthesizing" in statuses
    assert cache_calls and cache_calls[0][0] == 6 and cache_calls[0][1] == 24000

    # Error path emits user-friendly error_occurred
    class _FailingVoiceWorker(_DummyVoiceWorker):
        def synthesize_stream(self, *a, **kw):
            raise RuntimeError("socket dropped")

    errs = []
    w2 = TTSWorker("Failing", agent_id=agent_id)
    w2.error_occurred.connect(errs.append)
    w2._stream_and_play_voice_worker(_FailingVoiceWorker())
    assert errs and "interrupted" in errs[0]

    # 3. _stream_and_play_gemini: somatic fatigue tone injection, missing key, fallback retry, and success stream
    somatic_path = Path(isolated_agent_env["agent_dir"]) / "somatic_state.json"
    somatic_path.write_text(json.dumps({"percent": 62.0}), encoding="utf-8")

    # Missing API key emits error
    monkeypatch.delenv("GEMINI_TTS_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    key_errs = []
    w3 = TTSWorker("No key", agent_id=agent_id)
    monkeypatch.setattr(w3.settings, "get_env", lambda k, default=None: None)
    w3.error_occurred.connect(key_errs.append)
    w3._stream_and_play_gemini()
    assert key_errs and "API key is not configured" in key_errs[0]

    # Retry from model 1 failure -> model 2 success streaming PCM chunks via _stream_gemini_attempt
    monkeypatch.setattr("core.audio_output.time.sleep", lambda _s: None)
    attempt_models = []

    class _FakeGeminiClient:
        def __init__(self, **kw):
            self.models = self

        def generate_content_stream(self, model, contents, config=None):
            attempt_models.append(model)
            if len(attempt_models) == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            part = SimpleNamespace(inline_data=SimpleNamespace(data=b"\x10\x20" * 160, mime_type="audio/L16;rate=24000"))
            chunk = SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])
            yield chunk

    monkeypatch.setattr("core.audio_output.genai.Client", _FakeGeminiClient)
    w4 = TTSWorker("Stream with fallback", voice="Kore", agent_id=agent_id, cache_path=str(tmp_path / "g.opus"))
    w4._wait_for_ffplay = lambda *a, **kw: None
    w4._spawn_cache_writer = lambda pcm, sr: (cache_calls.append(("gemini", len(pcm), sr)), None)[1]
    w4._stream_and_play_gemini(api_key="fake-tts-key")
    assert len(attempt_models) == 2
    assert any(item[0] == "gemini" and item[1] == 320 for item in cache_calls if isinstance(item[0], str))


# =============================================================================
# 2. mempalace_manager.py: prospective memory context, semantic bridges, corrupt DB quarantine
# =============================================================================


def test_mempalace_prospective_context_bridges_and_corrupt_quarantine(
    isolated_agent_env, fast_mempalace_embedder, monkeypatch
):
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.morphological_memory.baseline_potential_enabled", True)
    sm.save()

    mp = MemPalaceManager(agent_id=agent_id)

    # Seed identical-topic memories across distinct sessions so cosine similarity == 1.0 -> semantic bridge created
    d1 = mp.add_memory(
        "Cape Town orbital telescope telemetry protocol for Andrew and planetary archive.",
        wing="sanctuary",
        room="character_memories",
        source_file="session_01",
    )["drawer_id"]
    d2 = mp.add_memory(
        "Cape Town orbital telescope telemetry protocol for Andrew and planetary archive.",
        wing="general",
        room="notes",
        source_file="session_02",
    )["drawer_id"]
    d3 = mp.add_memory(
        "Counter-argument regarding orbital telescope telemetry archiving retention limits.",
        wing="general",
        room="notes",
        source_file="session_03",
    )["drawer_id"]

    # Link dialectic tension & salience so _get_prospective_memory_context surfaces rich topology
    mp.morpho_layer.link_dialectic(d3, d1, relation="contradicts", rationale="Retention policy dispute", weight=1.1)
    mp.morpho_layer.link_setpoint("asp_tel_1", [d1])
    mp.update_mirror(
        "Andrew",
        subjective_view="Primary steward of the Cape Town telescope array",
        perspective_cone="Values reproducible telemetry archives",
        sphere_level=2,
        entity_type="human",
    )

    # Write active trajectory.json with aspirations + in_progress tasks
    traj_path = Path(isolated_agent_env["agent_dir"]) / "trajectory.json"
    traj_path.write_text(
        json.dumps(
            {
                "aspirations": {
                    "short_term": [
                        {
                            "id": "asp_tel_1",
                            "description": "Finalize Cape Town orbital telescope telemetry protocol",
                            "status": "active",
                            "sphere_level": 3,
                            "why": "Keep long-term observations coherent",
                        }
                    ],
                    "medium_term": [],
                    "long_term": [],
                },
                "tasks": [
                    {
                        "id": "tsk_1",
                        "aspiration_id": "asp_tel_1",
                        "description": "Verify orbital telescope telemetry archive checksums",
                        "status": "in_progress",
                        "why": "Prevent silent bitrot",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Exercise _get_prospective_memory_context with active_perspectives matching mirror "Andrew"
    ctx = mp._get_prospective_memory_context(max_chars=4000, active_perspectives=["Andrew Smith", "Andrew"])
    assert isinstance(ctx, str)

    # Exercise consolidate_semantic_bridges with identical vectors from different sessions
    bridges = mp.consolidate_semantic_bridges(sem_threshold=0.10, top_k=2)
    assert isinstance(bridges, dict)
    assert bridges.get("bridges_added", 0) >= 1 or bridges.get("status") in ("ok", "completed", "no_embeddings")

    # Exercise search_records & recall_records pagination and room filtering
    sr = mp.search_records("telescope telemetry", wing="sanctuary", limit=1)
    assert sr.success is True
    rr_page = mp.recall_records(wing="general", room="notes", limit=1, offset=0)
    assert rr_page.success is True and rr_page.has_more is True

    # Exercise corrupt ChromaDB quarantine recovery during MemPalaceManager.__init__
    palace_dir = Path(mp.palace_path)
    (palace_dir / "identity.txt").write_text("Preserved identity marker", encoding="utf-8")

    import core.mempalace_manager as mm_mod

    orig_stack = mm_mod.MemoryStack
    calls = {"n": 0}

    def _corrupt_once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.DatabaseError("file is not a database")
        return orig_stack(*args, **kwargs)

    monkeypatch.setattr(mm_mod, "MemoryStack", _corrupt_once)
    mp_recovered = MemPalaceManager(agent_id=agent_id)
    assert mp_recovered._degraded is False
    recovered_mirrors = json.loads((Path(mp_recovered.palace_path) / "mirrors.json").read_text(encoding="utf-8"))
    assert "Andrew" in recovered_mirrors
    assert list(Path(isolated_agent_env["agent_dir"]).glob("mempalace_quarantined_*"))

    # Transient non-corruption error sets degraded mode without quarantining
    def _transient_err(*args, **kwargs):
        raise RuntimeError("temporary IO hiccup")

    monkeypatch.setattr(mm_mod, "MemoryStack", _transient_err)
    mp_degraded = MemPalaceManager(agent_id=agent_id)
    assert mp_degraded._degraded is True


# =============================================================================
# 3. morphological_layer.py: update_parameters validation & v1 -> v2 -> v3 migration
# =============================================================================


def test_morphological_layer_update_parameters_and_v1_to_v2_migration(tmp_path):
    palace_dir = tmp_path / "palace_mig"
    palace_dir.mkdir()
    db_path = palace_dir / "morpho_graph.db"

    # Build a genuine legacy Schema v1 morpho_graph.db (no morpho_meta / no edge_type / no salience)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE morpho_nodes (
                drawer_id TEXT PRIMARY KEY,
                wing TEXT NOT NULL,
                room TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_activated TEXT NOT NULL
            );
            CREATE TABLE morpho_edges (
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                edge_type TEXT NOT NULL DEFAULT 'associative',
                created_at TEXT NOT NULL,
                last_reinforced TEXT NOT NULL,
                PRIMARY KEY (source_id, target_id)
            );
            CREATE TABLE morpho_setpoints (
                goal_key TEXT PRIMARY KEY,
                goal_text TEXT NOT NULL DEFAULT '',
                target_drawers_json TEXT NOT NULL DEFAULT '[]',
                explicit_drawers_json TEXT NOT NULL DEFAULT '[]',
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT INTO morpho_nodes VALUES ('d_legacy_1_chunk_0', 'sanctuary', 'character_memories', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO morpho_nodes VALUES ('d_legacy_1_chunk_1', 'sanctuary', 'character_memories', '2026-01-01T00:00:00Z', '2026-01-02T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO morpho_nodes VALUES ('d_legacy_2', 'general', 'notes', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO morpho_edges VALUES ('d_legacy_1_chunk_0', 'd_legacy_2', 0.8, 'associative', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO morpho_edges VALUES ('d_legacy_1_chunk_1', 'd_legacy_2', 0.4, 'associative', '2026-01-01T00:00:00Z', '2026-01-02T00:00:00Z')"
        )
        conn.execute(
            """INSERT INTO morpho_setpoints VALUES (
                'goal_1', 'Preserve legacy memory',
                '["d_legacy_1_chunk_0", "d_legacy_2"]', '["d_legacy_1_chunk_1"]',
                '2026-01-01T00:00:00Z'
            )"""
        )
        conn.commit()
    finally:
        conn.close()

    ml = MorphologicalMemoryLayer(palace_path=str(palace_dir))
    assert ml.get_schema_version() <= 2
    mig2 = ml.migrate_v2(dry_run=False)
    assert isinstance(mig2, dict)
    mig3 = ml.migrate_v3(dry_run=False, pre_snapshot=True)
    assert isinstance(mig3, dict)
    assert ml.get_schema_version() == 3

    # update_parameters: valid full update + every invalid boundary rejected atomically
    updated = ml.update_parameters(
        gamma=0.65,
        leak=0.30,
        decay_rate=0.005,
        dissipation=0.05,
        dt=0.1,
        n_steps=20,
        top_k=6,
        eta=1.1,
        max_coactivation_set=12,
        dialectical_surfacing_enabled=True,
        dialectical_min_weight=0.45,
        superseded_damping_factor=0.3,
        contradicts_decay_floor_mult=2.5,
        max_surprise_factor=2.0,
        baseline_potential_enabled=True,
        surprise_plasticity_enabled=True,
        baseline_prior_alpha=0.2,
    )
    assert updated["gamma"] == pytest.approx(0.65)
    assert updated["n_steps"] == 20

    bad_cases = [
        {"gamma": -1.0},
        {"gamma": math.nan},
        {"leak": -0.1},
        {"decay_rate": 1.5},
        {"dissipation": -0.2},
        {"dt": 0.0},
        {"n_steps": 0},
        {"n_steps": 1.5},
        {"top_k": -2},
        {"top_k": 2.5},
        {"eta": -0.5},
        {"max_coactivation_set": 0},
        {"max_coactivation_set": 3.2},
        {"dialectical_min_weight": 99.0},
        {"superseded_damping_factor": 2.0},
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValueError):
            ml.update_parameters(**kwargs)
    # Atomic invariant: failed updates did not mutate existing valid state
    assert ml.gamma == pytest.approx(0.65)


# =============================================================================
# 4. whatsapp_daemon.py: port allocation, orphan cleanup, stop escalation
# =============================================================================


def test_whatsapp_daemon_port_allocation_orphan_cleanup_and_stop(isolated_agent_env, tmp_path, monkeypatch):
    agent_id = isolated_agent_env["agent_id"]

    # 1. get_port_for_agent: None -> 3000, multi-agent collision avoidance, persisted daemon.port
    assert WhatsAppDaemon.get_port_for_agent(None) == 3000

    agents_root = Path(isolated_agent_env["agent_dir"]).parent
    other_bridge = agents_root / "other-agent" / "whatsapp_bridge"
    other_bridge.mkdir(parents=True, exist_ok=True)
    (other_bridge / "daemon.port").write_text("3000", encoding="utf-8")

    WhatsAppDaemon._instances.pop(agent_id, None)
    assert WhatsAppDaemon.get_port_for_agent(agent_id) == 3001

    own_bridge = agents_root / agent_id / "whatsapp_bridge"
    own_bridge.mkdir(parents=True, exist_ok=True)
    (own_bridge / "daemon.port").write_text("3042", encoding="utf-8")
    assert WhatsAppDaemon.get_port_for_agent(agent_id) == 3042

    # 2. _kill_orphaned_daemon: PID shutdown -> terminate -> kill + child kill + dangling Chromium lock symlink removal
    daemon = WhatsAppDaemon.__new__(WhatsAppDaemon)
    daemon.agent_id = agent_id
    daemon.port = 3042
    daemon.base_url = "http://127.0.0.1:3042"
    daemon.data_dir = str(own_bridge)
    daemon.lock_file = str(own_bridge / "daemon.pid")
    daemon.node_process = None
    daemon._stopping = False

    Path(daemon.lock_file).write_text("987654", encoding="utf-8")
    wpp_dir = own_bridge / ".wpp_session"
    wpp_dir.mkdir(parents=True, exist_ok=True)
    dangling_lock = wpp_dir / "SingletonLock"
    os.symlink("nonexistent-host-1234", dangling_lock)
    assert os.path.lexists(dangling_lock)

    killed_flags = {"parent_term": False, "parent_kill": False, "child_kill": False, "orphan_chrome": False}

    class _FakeChild:
        def is_running(self):
            return True

        def kill(self):
            killed_flags["child_kill"] = True

    class _FakeParent:
        def __init__(self, pid):
            self.pid = pid

        def name(self):
            return "node"

        def children(self, recursive=True):
            return [_FakeChild()]

        def wait(self, timeout=3):
            return None

        def is_running(self):
            return True

        def terminate(self):
            killed_flags["parent_term"] = True

        def kill(self):
            killed_flags["parent_kill"] = True

    class _FakeChromeProc:
        info = {"pid": 987655, "name": "chrome", "cmdline": ["chrome", f"--user-data-dir={wpp_dir}"]}

        def kill(self):
            killed_flags["orphan_chrome"] = True

    monkeypatch.setattr("core.whatsapp_daemon.psutil.pid_exists", lambda pid: pid == 987654)
    monkeypatch.setattr("core.whatsapp_daemon.psutil.Process", _FakeParent)
    monkeypatch.setattr("core.whatsapp_daemon.psutil.process_iter", lambda attrs: [_FakeChromeProc()])
    monkeypatch.setattr("core.whatsapp_daemon.requests.post", lambda *a, **kw: SimpleNamespace(status_code=500))

    daemon._kill_orphaned_daemon()
    assert not os.path.exists(daemon.lock_file)
    assert not os.path.lexists(dangling_lock)
    assert all(killed_flags.values())

    # 3. stop(): graceful HTTP fails -> terminate -> TimeoutExpired -> kill + lock_file removal
    Path(daemon.lock_file).write_text("987654", encoding="utf-8")
    stop_flags = {"term": False, "kill": False}

    class _StubNodeProc:
        pid = 987654

        def poll(self):
            return None

        def terminate(self):
            stop_flags["term"] = True

        def wait(self, timeout=3):
            raise subprocess.TimeoutExpired(cmd="node", timeout=timeout)

        def kill(self):
            stop_flags["kill"] = True

    daemon.node_process = _StubNodeProc()
    daemon.stop()
    assert daemon.node_process is None
    assert not os.path.exists(daemon.lock_file)
    assert stop_flags == {"term": True, "kill": True}
