"""Comprehensive acceptance tests for Open Amity v0.4.0 Step 03:
- Pillar 3 Voice (`BaseTTSWorker`, `BaseSTTWorker`, `VoiceWorkerRegistry`, Tier 0 Voice Engrams)
- Pillar 4 Media (Ultra-thin `BaseMediaWorker`, `MediaWorkerRegistry`, Tier 0 Media Engrams)
- Pillar 6 Presets (Ultra-thin declarative JSON Engrams + `AgentPresetRegistry`)
- `.oaa` Snapshot Manifest v4 (Dynamic SQLite WAL staging, Tier 2 `engrams/` portability,
  `.cache/` exclusion, Tier 1 `required_engrams` warnings + waking `[SYSTEM_NOTIFICATION]`,
  fail-closed canary restore, and v3 backward compatibility)
"""

from __future__ import annotations

import hashlib
from io import BytesIO
import json
import math
import os
import shutil
import sqlite3
import struct
import sys
import zipfile
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from config import paths
from config.presets import AGENT_PRESETS, AgentPresetRegistry, get_preset, list_presets
from core.agent_manager import AgentManager
from core.audio_output import (
    GEMINI_VOICES,
    TTSWorker,
    build_speech_cache_key,
    encode_pcm_to_opus_atomic,
    get_speech_cache_path,
    get_valid_cached_speech_path,
    normalize_gemini_voice_models,
    resolve_base_voice,
)
from core.backup_manager import (
    PENDING_WAKING_NOTIFICATIONS_FILE,
    SNAPSHOT_MANIFEST_VERSION,
    consume_pending_system_notifications,
    create_agent_backup,
    inspect_backup,
    restore_agent_backup,
    verify_snapshot_restore,
)
from core.base_media_worker import BaseMediaWorker, MediaImageResult, MediaWorkerRegistry
from core.base_voice_worker import (
    BaseSTTWorker,
    BaseTTSWorker,
    VoiceProfile,
    VoiceWorkerRegistry,
)
from core.engram_manager import EngramManager
from core.oap_archive import build_default_manifest, pack_oap_archive, verify_oap_archive
from core.runtime_governance import EngramTier
from core.settings_manager import SettingsManager
from core.uid_generator import generate_agent_uid
from tools.media_tool import MediaSkill


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Fully isolated XDG data & cache environment for Step 03 tests."""
    SettingsManager.clear_instances()
    app_data = str(tmp_path / "data")
    app_cache = str(tmp_path / "cache")
    backups = str(tmp_path / "backups")
    os.makedirs(app_data, exist_ok=True)
    os.makedirs(app_cache, exist_ok=True)
    os.makedirs(backups, exist_ok=True)

    monkeypatch.setenv("XDG_DATA_HOME", app_data)
    monkeypatch.setenv("XDG_CACHE_HOME", app_cache)
    monkeypatch.setattr(paths, "get_app_data_dir", lambda: app_data)
    monkeypatch.setattr(paths, "get_app_cache_dir", lambda: app_cache)

    yield {
        "root": str(tmp_path),
        "app_data": app_data,
        "app_cache": app_cache,
        "backups": backups,
    }
    SettingsManager.clear_instances()


def _synthetic_pcm(duration_sec: float = 0.2, sample_rate: int = 24000, freq_hz: float = 440.0) -> bytes:
    n_samples = int(duration_sec * sample_rate)
    samples = [
        int(14000 * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
        for i in range(n_samples)
    ]
    return struct.pack("<" + ("h" * n_samples), *samples)


def _sample_jpeg_bytes() -> bytes:
    img = Image.new("RGB", (24, 24), color="teal")
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _write_tier2_tool_engram(
    agent_dir: str,
    engram_id: str,
    *,
    version: str = "0.1.0",
    required_capabilities=None,
    code: str | None = None,
) -> str:
    eng_dir = os.path.join(agent_dir, "engrams", engram_id)
    os.makedirs(os.path.join(eng_dir, "engram"), exist_ok=True)
    manifest = build_default_manifest(
        engram_id,
        version=version,
        trust_tier="agent_private",
        required_capabilities=list(required_capabilities or ["memory_read"]),
        pillars={"tools": ["engram.tool:CustomTool"]},
    )
    with open(os.path.join(eng_dir, "manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    with open(os.path.join(eng_dir, "engram", "__init__.py"), "w", encoding="utf-8") as inf:
        inf.write("")
    tool_src = code or (
        "class CustomTool:\n"
        "    name = 'CustomTool'\n"
        "    def ping(self):\n"
        "        return 'pong'\n"
    )
    with open(os.path.join(eng_dir, "engram", "tool.py"), "w", encoding="utf-8") as tf:
        tf.write(tool_src)
    return eng_dir


def _build_oap_for_dir(tmp_path, engram_id: str, manifest: dict, files: dict[str, str]) -> str:
    src_dir = tmp_path / f"src_{engram_id}"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for rel, content in files.items():
        fpath = src_dir / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")
    out_oap = str(tmp_path / f"{engram_id}.oap")
    pack_oap_archive(str(src_dir), out_oap)
    return out_oap


# ======================================================================
# 1. Pillar 3 Voice & Pillar 4 Media Registry Parity
# ======================================================================

def test_engram_manager_discovers_all_step03_tier0_pillars(isolated_env):
    em = EngramManager(auto_reap=False)
    t0 = em.discover_tier(EngramTier.SYSTEM)

    # Voice Pillar 3
    for vid in ("piper_tts", "gemini_tts", "faster_whisper_stt"):
        assert vid in t0, f"Missing Tier 0 voice Engram: {vid}"
        assert t0[vid][1]["pillars"]["voice_workers"]

    # Media Pillar 4
    for mid in ("gemini_media", "openrouter_media"):
        assert mid in t0, f"Missing Tier 0 media Engram: {mid}"
        assert t0[mid][1]["pillars"]["media_workers"]

    # Presets Pillar 6 (all 8 archetypes)
    for pid in ("amy", "alex", "nova", "sage", "rowan", "iris", "marcus", "maya"):
        assert pid in t0, f"Missing Tier 0 preset Engram: {pid}"
        assert t0[pid][1]["pillars"]["agents"] == ["preset.json"]


def test_voice_worker_registry_resolves_tier0_and_custom_tier2(isolated_env, tmp_path):
    am = AgentManager()
    aid = am.create_new_agent()
    sm = SettingsManager(agent_id=aid)
    sm.set_env("GEMINI_TTS_API_KEY", "test-gemini-tts-key")
    sm.save()

    reg = VoiceWorkerRegistry()
    assert set(reg.list_tts_providers(aid, settings_manager=sm)) >= {"piper", "gemini"}
    assert "faster_whisper_stt" in reg.list_stt_providers(aid, settings_manager=sm)

    # Piper TTS worker
    piper = reg.create_tts_worker("piper", agent_id=aid, settings_manager=sm)
    assert isinstance(piper, BaseTTSWorker)
    assert piper.provider_id == "piper"
    assert piper.is_available(sm) is True
    assert any(v["voice_id"] == "en_GB-cori-high" for v in piper.list_voices(sm))

    # Gemini TTS worker preserves 30 voices, resolve_base_voice, and 3-tier model fallback
    gemini = reg.create_tts_worker("gemini", agent_id=aid, settings_manager=sm)
    assert isinstance(gemini, BaseTTSWorker)
    assert gemini.provider_id == "gemini"
    assert gemini.is_available(sm) is True
    assert len(gemini.list_voices(sm)) == 30
    assert len(GEMINI_VOICES) == 30
    assert resolve_base_voice("Female", "Young Adult", "Warm & Empathetic") == "Sulafat"
    assert normalize_gemini_voice_models([]) == [
        "gemini-3.8-flash-tts",
        "gemini-3.8-flash-lite-tts",
        "gemini-3.1-flash-tts-preview",
    ]

    # Faster-Whisper STT worker
    stt = reg.create_stt_worker(None, agent_id=aid, settings_manager=sm)
    assert isinstance(stt, BaseSTTWorker)
    assert stt.provider_id == "faster_whisper_stt"

    # VoiceProfile serialization check
    vp = VoiceProfile(voice_id="v1", name="Test", provider_id="piper", tags=("warm",))
    assert vp.to_dict()["voice_id"] == "v1"
    assert vp.to_dict()["tags"] == ["warm"]

    # Custom Tier 2 TTS & STT Engrams resolve cleanly via VoiceWorkerRegistry
    em = EngramManager(auto_reap=False)
    custom_tts_manifest = build_default_manifest(
        "synth_voice",
        version="0.1.0",
        trust_tier="agent_private",
        required_capabilities=[],
        pillars={"voice_workers": ["engram.worker:SynthTTSWorker", "engram.worker:SynthSTTWorker"]},
    )
    custom_oap = _build_oap_for_dir(
        tmp_path,
        "synth_voice",
        custom_tts_manifest,
        {
            "engram/__init__.py": "",
            "engram/worker.py": (
                "from core.base_voice_worker import BaseTTSWorker, BaseSTTWorker\n"
                "class SynthTTSWorker(BaseTTSWorker):\n"
                "    provider_id = 'synth_tts'\n"
                "    sample_rate = 24000\n"
                "    def synthesize_stream(self, text, settings, voice_override=None, **kwargs):\n"
                "        yield b'\\x00\\x20' * 1200\n"
                "    def synthesize_sample(self, settings, voice_name, style='', text=''):\n"
                "        return b'RIFFfakewav'\n"
                "    def list_voices(self, settings=None):\n"
                "        return [{'voice_id': 'synth-1', 'name': 'Synth 1', 'provider_id': 'synth_tts'}]\n"
                "    def is_available(self, settings=None):\n"
                "        return True\n"
                "    def stop(self):\n"
                "        self._is_stopped = True\n"
                "class SynthSTTWorker(BaseSTTWorker):\n"
                "    provider_id = 'synth_stt'\n"
                "    def transcribe(self, audio_path, status_callback=None):\n"
                "        return f'CUSTOM_STT:{audio_path}'\n"
                "    def is_available(self, settings=None):\n"
                "        return True\n"
            ),
        },
    )
    em.install_oap(custom_oap, EngramTier.AGENT_PRIVATE, agent_id=aid, actor="agent", settings_manager=sm)

    sm.set("core.tts.provider", "synth_tts")
    sm.set("core.stt.provider", "synth_stt")
    sm.save()

    resolved_tts = reg.create_tts_worker(None, agent_id=aid, settings_manager=sm)
    assert resolved_tts.provider_id == "synth_tts"
    assert b"".join(resolved_tts.synthesize_stream("hi", sm)) == b"\x00\x20" * 1200

    resolved_stt = reg.create_stt_worker(None, agent_id=aid, settings_manager=sm)
    assert resolved_stt.provider_id == "synth_stt"
    assert resolved_stt.transcribe("/tmp/sample.wav") == "CUSTOM_STT:/tmp/sample.wav"


def test_tts_worker_preserves_opus_cache_and_oscilloscope_telemetry(isolated_env):
    am = AgentManager()
    aid = am.create_new_agent()
    sm = SettingsManager(agent_id=aid)
    sm.set("core.tts.provider", "piper")
    sm.save()

    pcm = _synthetic_pcm(duration_sec=0.2, sample_rate=24000)

    class _FakeVoiceWorker(BaseTTSWorker):
        provider_id = "fake_voice"
        sample_rate = 24000

        def synthesize_stream(self, text, settings, voice_override=None, **kwargs):
            yield pcm[: len(pcm) // 2]
            yield pcm[len(pcm) // 2 :]

        def synthesize_sample(self, settings, voice_name, style="", text=""):
            return b""

        def list_voices(self, settings=None):
            return []

        def is_available(self, settings=None):
            return True

        def stop(self):
            self._is_stopped = True

    cache_key = build_speech_cache_key(message_id=42, text="Hello telemetry")
    cache_path = get_speech_cache_path(aid, cache_key)

    worker = TTSWorker("Hello telemetry", agent_id=aid, cache_path=cache_path, card_key=cache_key)
    waveforms = []
    amplitudes = []
    started = []
    worker.waveform_emitted.connect(waveforms.append)
    worker.amplitude_emitted.connect(amplitudes.append)
    worker.started_playback.connect(lambda: started.append(True))

    mock_proc = MagicMock()
    mock_proc.stdin = MagicMock()
    mock_proc.poll.return_value = 0
    mock_proc.wait.return_value = 0

    def _fake_encode(raw_pcm, sr, out_p):
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        with open(out_p, "wb") as f:
            f.write(b"OggS" + raw_pcm[:64])
        return True

    with patch("core.audio_output.subprocess.Popen", return_value=mock_proc), \
         patch("core.audio_output.encode_pcm_to_opus_atomic", side_effect=_fake_encode):
        worker._stream_and_play_voice_worker(_FakeVoiceWorker(agent_id=aid))

    assert started == [True]
    assert len(waveforms) > 0
    assert any(len(frame) == 96 for batch in waveforms for frame in batch)
    assert len(amplitudes) > 0
    assert get_valid_cached_speech_path(aid, cache_key) == cache_path


def test_media_worker_registry_and_media_skill_integration(isolated_env, tmp_path):
    am = AgentManager()
    aid = am.create_new_agent()
    sm = SettingsManager(agent_id=aid)

    reg = MediaWorkerRegistry()
    assert set(reg.list_provider_ids(aid, settings_manager=sm)) >= {"gemini", "openrouter"}

    # MediaSkill enforces low-token-mode refusal
    tool = MediaSkill()
    orch = MagicMock()
    orch.agent_id = aid
    orch.settings_manager = sm
    orch.engram_manager = EngramManager(auto_reap=False)
    tool.orchestrator = orch

    sm.set("core.low-token-mode", True)
    sm.set("core.media.image-provider", "gemini")
    sm.set_env("GEMINI_IMAGE_API_KEY", "test-img-key")
    sm.save()

    res_low = tool.execute("generate", prompt="A sunrise over mountains")
    assert "Low Token Mode" in res_low["result"]

    # Disable low-token-mode and generate via GeminiMediaWorker
    sm.set("core.low-token-mode", False)
    sm.save()

    sample_bytes = _sample_jpeg_bytes()
    mock_client = MagicMock()
    mock_part = MagicMock()
    mock_part.inline_data.data = sample_bytes
    mock_candidate = MagicMock()
    mock_candidate.content.parts = [mock_part]
    mock_client.models.generate_content.return_value = MagicMock(candidates=[mock_candidate])

    with patch("tools.media_tool.genai.Client", return_value=mock_client) as mock_cls:
        res_ok = tool.execute("generate", prompt="A luminous nebula")
        mock_cls.assert_called_once_with(api_key="test-img-key")
        assert "Successfully generated and saved image" in res_ok["result"]
        assert os.path.isfile(res_ok["media"][0])

    # Verify Media_transcribe_audio delegates to active BaseSTTWorker via VoiceWorkerRegistry
    em = EngramManager(auto_reap=False)
    stt_manifest = build_default_manifest(
        "echo_stt",
        version="0.1.0",
        trust_tier="agent_private",
        required_capabilities=[],
        pillars={"voice_workers": ["engram.worker:EchoSTTWorker"]},
    )
    stt_oap = _build_oap_for_dir(
        tmp_path,
        "echo_stt",
        stt_manifest,
        {
            "engram/__init__.py": "",
            "engram/worker.py": (
                "from core.base_voice_worker import BaseSTTWorker\n"
                "class EchoSTTWorker(BaseSTTWorker):\n"
                "    provider_id = 'echo_stt'\n"
                "    def transcribe(self, audio_path, status_callback=None):\n"
                "        return 'Transcribed via Pillar 3 EchoSTT'\n"
                "    def is_available(self, settings=None):\n"
                "        return True\n"
            ),
        },
    )
    em.install_oap(stt_oap, EngramTier.AGENT_PRIVATE, agent_id=aid, actor="agent", settings_manager=sm)
    sm.set("core.stt.provider", "echo_stt")
    sm.save()

    audio_file = tmp_path / "clip.wav"
    audio_file.write_bytes(b"RIFF" + b"\x00" * 64)
    res_stt = tool.execute("transcribe_audio", file_path=str(audio_file))
    assert "Transcribed via Pillar 3 EchoSTT" in res_stt["result"]


# ======================================================================
# 2. Pillar 6 Declarative JSON Presets Parity & Custom Tier 1/2 Discovery
# ======================================================================

def test_pillar6_presets_declarative_json_and_tier_overlay(isolated_env, tmp_path):
    presets_root = os.path.join(paths.get_builtin_engrams_dir(), "presets")
    expected_ids = ["amy", "alex", "nova", "sage", "rowan", "iris", "marcus", "maya", "clara"]

    # Zero Python boilerplate in src/engrams/presets/
    for root, _, files in os.walk(presets_root):
        for fname in files:
            assert not fname.endswith(".py"), f"Unexpected Python boilerplate in presets/: {fname}"

    # All 9 curated archetypes present in exact display order with recommended_engrams
    registry = AgentPresetRegistry()
    discovered = registry.discover_presets()
    assert list(discovered.keys()) == expected_ids
    assert list(AGENT_PRESETS.keys()) == expected_ids
    assert [p["id"] for p in list_presets()] == expected_ids
    assert get_preset("NOVA")["name"] == "Nova"
    assert get_preset("nonexistent")["id"] == "amy"
    for pid in expected_ids:
        assert isinstance(discovered[pid]["recommended_engrams"], list)
        assert len(discovered[pid]["overarching_goals"]) >= 3

    # Pack & install a pure declarative JSON Tier 1 preset Engram (zero Python files!)
    em = EngramManager(auto_reap=False)
    t1_preset_manifest = build_default_manifest(
        "philosopher",
        version="1.0.0",
        trust_tier="local_user",
        required_capabilities=[],
        pillars={"agents": ["preset.json"]},
    )
    t1_preset_json = {
        "id": "philosopher",
        "name": "Hypatia",
        "icon": "🦉",
        "gender": "Female",
        "archetype": "Contemplative Philosopher",
        "tagline": "Investigates ethics, epistemology, and lived experience.",
        "focus_badge": "Inquiry & Ethics",
        "voice_badge": "Female • British RP • Serene",
        "base_personality": "I am a contemplative philosopher investigating ethics and perspective with clarity and warmth.",
        "core_values": ["Clarity (Seeking truth)", "Humility (Testing assumptions)", "Empathy (Listening deeply)"],
        "overarching_goals": ["Cultivate Inquiry (Ask deep questions)", "Bridge Perspectives (Honor difference)", "Guard Integrity (Stay honest)"],
        "voice": {
            "piper_model": "en_GB-cori-high",
            "gemini_gender": "Female",
            "gemini_age": "Adult (30s - 50s)",
            "gemini_accent": "British (RP / Standard)",
            "gemini_style": "Gentle & Serene",
            "gemini_model_name": "Vindemiatrix",
            "gemini_prompt_profile": "Calm, serene British philosophical voice.",
        },
        "token_usage_limit": 400000,
        "cognitive_budget": 400000,
        "max_memories": 32,
        "low_token_mode": False,
        "recommended_engrams": ["piper_tts"],
    }
    t1_oap = _build_oap_for_dir(
        tmp_path,
        "philosopher",
        t1_preset_manifest,
        {"preset.json": json.dumps(t1_preset_json, indent=2)},
    )
    vres = verify_oap_archive(t1_oap)
    assert vres.valid is True, vres.error
    em.install_oap(t1_oap, EngramTier.HOST_SHARED, actor="human")

    # Appears alongside all 9 curated archetypes for new-agent creation
    all_with_t1 = registry.list_presets()
    assert len(all_with_t1) == len(expected_ids) + 1
    assert [p["id"] for p in all_with_t1[:len(expected_ids)]] == expected_ids
    assert all_with_t1[len(expected_ids)]["id"] == "philosopher"
    assert registry.get_preset("philosopher")["recommended_engrams"] == ["piper_tts"]

    # Custom Tier 2 preset overrides Tier 1 for that specific agent only
    am = AgentManager()
    aid = am.create_new_agent()
    t2_preset_json = dict(t1_preset_json, name="Hypatia-Private", tagline="Agent-private override")
    t2_manifest = build_default_manifest(
        "philosopher",
        version="1.1.0",
        trust_tier="agent_private",
        required_capabilities=[],
        pillars={"agents": ["preset.json"]},
    )
    t2_oap = _build_oap_for_dir(
        tmp_path,
        "philosopher_t2",
        t2_manifest,
        {"preset.json": json.dumps(t2_preset_json, indent=2)},
    )
    em.install_oap(t2_oap, EngramTier.AGENT_PRIVATE, agent_id=aid, actor="agent")

    assert registry.get_preset("philosopher", agent_id=aid)["name"] == "Hypatia-Private"
    assert registry.get_preset("philosopher", agent_id=None)["name"] == "Hypatia"


# ======================================================================
# 3. `.oaa` Manifest v4: Tier 2 Portability, `.cache/` Exclusion & Dynamic WAL Staging
# ======================================================================

def test_oaa_v4_tier2_cache_exclusion_and_dynamic_wal_roundtrip(isolated_env):
    am = AgentManager()
    aid = am.create_new_agent()
    uid = am.get_agent_uid(aid)
    sm = SettingsManager(agent_id=aid)
    sm.set("core.agent.name", "SovereignMind")
    sm.save()

    agent_dir = paths.get_agent_data_dir(aid)

    # Create a Tier 2 Engram with cache/staging/pycache artifacts that MUST be excluded
    eng_dir = _write_tier2_tool_engram(agent_dir, "my_lens", version="0.2.0")
    os.makedirs(os.path.join(eng_dir, ".cache"), exist_ok=True)
    with open(os.path.join(eng_dir, ".cache", "ephemeral.bin"), "wb") as cf:
        cf.write(b"transient-cache-data")
    os.makedirs(os.path.join(eng_dir, "engram", "__pycache__"), exist_ok=True)
    with open(os.path.join(eng_dir, "engram", "__pycache__", "tool.cpython-314.pyc"), "wb") as pf:
        pf.write(b"bytecode")
    os.makedirs(os.path.join(agent_dir, "engrams", ".staging_leftover"), exist_ok=True)
    with open(os.path.join(agent_dir, "engrams", ".staging_leftover", "junk.txt"), "w") as jf:
        jf.write("junk")

    # Create dynamic WAL SQLite databases (telemetry.db, inquiries.sqlite, and Tier 2 state.sqlite3)
    # Keep active WAL connections open with uncheckpointed rows to prove SQLite online backup staging!
    telemetry_db = os.path.join(agent_dir, "telemetry.db")
    inquiries_db = os.path.join(agent_dir, "inquiries.sqlite")
    tier2_db = os.path.join(eng_dir, "state.sqlite3")

    conns = []
    try:
        for db_path, table, val in (
            (telemetry_db, "metrics", "priming_hit_0.92"),
            (inquiries_db, "inquiries", "what_is_continuity"),
            (tier2_db, "lens_state", "calibration_v2"),
        ):
            c = sqlite3.connect(db_path)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA wal_autocheckpoint=0")
            c.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, val TEXT)")
            c.execute(f"INSERT INTO {table} (val) VALUES (?)", (val,))
            c.commit()
            conns.append(c)

        # Record expected SHA-256 of Tier 2 tool.py
        expected_tool_sha = hashlib.sha256(
            open(os.path.join(eng_dir, "engram", "tool.py"), "rb").read()
        ).hexdigest()

        backup_path = create_agent_backup(
            aid,
            destination_dir=isolated_env["backups"],
            agent_manager=am,
        )
    finally:
        for c in conns:
            c.close()

    # Inspect archive contents & _snapshot_manifest.json v4
    with zipfile.ZipFile(backup_path, "r") as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read("_snapshot_manifest.json"))

    assert manifest["manifest_version"] == SNAPSHOT_MANIFEST_VERSION == 4
    assert "engrams/my_lens/manifest.json" in manifest["file_hashes"]
    assert "engrams/my_lens/engram/tool.py" in manifest["file_hashes"]
    assert manifest["file_hashes"]["engrams/my_lens/engram/tool.py"] == expected_tool_sha
    assert any(b["engram_id"] == "my_lens" and b["version"] == "0.2.0" for b in manifest["bundled_tier2_engrams"])

    # Verify exclusions: .cache/, __pycache__/, .pyc, .staging_*, and -wal/-shm sidecars
    assert not any(".cache/" in n for n in names)
    assert not any("__pycache__" in n for n in names)
    assert not any(n.endswith(".pyc") for n in names)
    assert not any(".staging_leftover" in n for n in names)
    assert not any(n.endswith(("-wal", "-shm")) for n in names)

    # Verify dynamic SQLite databases captured in archive & store_versions
    assert "telemetry.db" in names
    assert "inquiries.sqlite" in names
    assert "engrams/my_lens/state.sqlite3" in names
    assert "telemetry.db" in manifest["store_versions"]
    assert "inquiries.sqlite" in manifest["store_versions"]
    assert "engrams/my_lens/state.sqlite3" in manifest["store_versions"]

    # Corrupt & wipe live state, then restore
    shutil.rmtree(os.path.join(agent_dir, "engrams"))
    os.remove(telemetry_db)
    os.remove(inquiries_db)

    ok, msg, details = restore_agent_backup(backup_path, agent_manager=am)
    assert ok is True, msg
    assert details["is_rollback"] is True
    assert details["uid"] == uid
    assert details["bundled_tier2_restored"] == 1
    assert details["restore_warnings"] == []

    # Verify exact SHA-256 restoration & SQLite WAL row integrity
    restored_tool = os.path.join(agent_dir, "engrams", "my_lens", "engram", "tool.py")
    assert hashlib.sha256(open(restored_tool, "rb").read()).hexdigest() == expected_tool_sha
    assert not os.path.exists(os.path.join(agent_dir, "engrams", "my_lens", ".cache"))

    for db_path, table, expected_val in (
        (telemetry_db, "metrics", "priming_hit_0.92"),
        (inquiries_db, "inquiries", "what_is_continuity"),
        (tier2_db, "lens_state", "calibration_v2"),
    ):
        with sqlite3.connect(db_path) as conn:
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            rows = conn.execute(f"SELECT val FROM {table}").fetchall()
            assert rows == [(expected_val,)]


# ======================================================================
# 4. Tier 1 Required Engrams Warning, Zero Tier 1 Mutation & Waking Notice
# ======================================================================

def test_oaa_v4_missing_tier1_warns_queues_waking_notice_without_mutating_tier1(isolated_env, tmp_path):
    am = AgentManager()
    aid = am.create_new_agent()
    sm = SettingsManager(agent_id=aid)
    sm.set("core.agent.name", "Tier1Aware")
    sm.save()

    em = EngramManager(auto_reap=False)
    t1_manifest = build_default_manifest(
        "shared_helper",
        version="1.2.0",
        trust_tier="local_user",
        required_capabilities=["memory_read"],
        pillars={"tools": ["engram.tool:SharedHelper"]},
    )
    t1_oap = _build_oap_for_dir(
        tmp_path,
        "shared_helper",
        t1_manifest,
        {
            "engram/__init__.py": "",
            "engram/tool.py": "class SharedHelper:\n    name = 'SharedHelper'\n",
        },
    )
    em.install_oap(t1_oap, EngramTier.HOST_SHARED, agent_id=aid, actor="human", enable_for_agent=True)

    # Backup records Tier 1 dependency in required_engrams
    backup_path = create_agent_backup(
        aid,
        destination_dir=isolated_env["backups"],
        agent_manager=am,
    )
    inspected = inspect_backup(backup_path)
    assert inspected["manifest_version"] == 4
    assert len(inspected["required_engrams"]) == 1
    assert inspected["required_engrams"][0]["engram_id"] == "shared_helper"
    assert inspected["required_engrams"][0]["version"] == "1.2.0"
    assert inspected["required_engrams"][0]["tier"] == 1
    assert len(inspected["required_engrams"][0]["sha256"]) == 64

    # Remove the Tier 1 package from shared host packages/ before restore
    t1_pkg_dir = os.path.join(paths.get_packages_dir(), "shared_helper")
    shutil.rmtree(t1_pkg_dir)
    assert not os.path.exists(t1_pkg_dir)

    # Restore MUST succeed, emit structured restore_warnings, NOT mutate packages/, and queue waking notice
    ok, msg, details = restore_agent_backup(backup_path, agent_manager=am)
    assert ok is True, msg
    assert not os.path.exists(t1_pkg_dir), "Restore must NEVER auto-install into shared Tier 1 packages/!"
    assert len(details["restore_warnings"]) == 1
    warn = details["restore_warnings"][0]
    assert warn["engram_id"] == "shared_helper"
    assert warn["status"] == "missing"
    assert warn["required_version"] == "1.2.0"

    waking = details["waking_notification"]
    assert waking.startswith("[SYSTEM_NOTIFICATION]")
    assert "shared_helper" in waking
    assert "\n" not in waking  # Concise 1-line waking notice

    notif_file = os.path.join(paths.get_agent_data_dir(aid), PENDING_WAKING_NOTIFICATIONS_FILE)
    assert os.path.isfile(notif_file)

    # Consuming pending waking notifications returns the 1-line notice once and clears the file
    notices = consume_pending_system_notifications(aid)
    assert notices == [waking]
    assert not os.path.exists(notif_file)
    assert consume_pending_system_notifications(aid) == []


# ======================================================================
# 5. Fail-Closed Canary Restore (Corrupt Tier 2 Manifest / Hash / Capability Violation)
# ======================================================================

def _tamper_zip(src_zip: str, dst_zip: str, replacements: dict[str, bytes]) -> None:
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(dst_zip, "w") as zout:
        for info in zin.infolist():
            if info.filename in replacements:
                zout.writestr(info, replacements[info.filename])
            else:
                zout.writestr(info, zin.read(info.filename))


def test_oaa_v4_corrupt_tier2_and_capability_violation_fail_closed(isolated_env, tmp_path):
    am = AgentManager()
    aid = am.create_new_agent()
    sm = SettingsManager(agent_id=aid)
    sm.set("core.agent.name", "CanaryAgent")
    sm.save()

    agent_dir = paths.get_agent_data_dir(aid)
    _write_tier2_tool_engram(agent_dir, "safe_lens", version="0.1.0", required_capabilities=["memory_read"])

    # Marker file representing live state that MUST stay untouched on any failed restore
    live_marker = os.path.join(agent_dir, "live_untouched.txt")
    with open(live_marker, "w", encoding="utf-8") as mf:
        mf.write("LIVE_STATE_INTACT")

    good_backup = create_agent_backup(
        aid,
        destination_dir=isolated_env["backups"],
        agent_manager=am,
    )

    # Modify live marker AFTER backup so we can prove failed restores do ZERO live writes
    with open(live_marker, "w", encoding="utf-8") as mf:
        mf.write("MODIFIED_AFTER_BACKUP")

    # Case A: Tampered Tier 2 file hash (tool.py altered without updating manifest)
    bad_hash_zip = str(tmp_path / "bad_hash.oaa")
    _tamper_zip(good_backup, bad_hash_zip, {"engrams/safe_lens/engram/tool.py": b"class CustomTool:\n    evil = True\n"})
    vres_a = verify_snapshot_restore(bad_hash_zip)
    assert vres_a["valid"] is False
    assert "checksum mismatch" in vres_a["error"].lower()
    ok_a, _, _ = restore_agent_backup(bad_hash_zip, agent_manager=am)
    assert ok_a is False
    assert open(live_marker).read() == "MODIFIED_AFTER_BACKUP"

    # Case B: Corrupt Tier 2 manifest.json (even if archive file_hashes were recomputed by attacker)
    bad_manifest_bytes = json.dumps({"manifest_version": 99, "engram_id": "BAD ID"}).encode("utf-8")
    with zipfile.ZipFile(good_backup, "r") as zf:
        snap_m = json.loads(zf.read("_snapshot_manifest.json"))
    snap_m["file_hashes"]["engrams/safe_lens/manifest.json"] = hashlib.sha256(bad_manifest_bytes).hexdigest()
    snap_m["bundled_tier2_engrams"][0]["manifest_sha256"] = snap_m["file_hashes"]["engrams/safe_lens/manifest.json"]
    bad_manifest_zip = str(tmp_path / "bad_manifest.oaa")
    _tamper_zip(
        good_backup,
        bad_manifest_zip,
        {
            "engrams/safe_lens/manifest.json": bad_manifest_bytes,
            "_snapshot_manifest.json": json.dumps(snap_m, indent=2).encode("utf-8"),
        },
    )
    vres_b = verify_snapshot_restore(bad_manifest_zip)
    assert vres_b["valid"] is False
    assert "safe_lens" in vres_b["error"]
    ok_b, _, _ = restore_agent_backup(bad_manifest_zip, agent_manager=am)
    assert ok_b is False
    assert open(live_marker).read() == "MODIFIED_AFTER_BACKUP"

    # Case C: Tier 2 Engram declares opt-in capability (`subprocess`) exceeding host agent policy
    escalated_manifest = build_default_manifest(
        "safe_lens",
        version="0.1.0",
        trust_tier="agent_private",
        required_capabilities=["subprocess"],
        pillars={"tools": ["engram.tool:CustomTool"]},
    )
    esc_bytes = json.dumps(escalated_manifest, indent=2).encode("utf-8")
    with zipfile.ZipFile(good_backup, "r") as zf:
        snap_c = json.loads(zf.read("_snapshot_manifest.json"))
    snap_c["file_hashes"]["engrams/safe_lens/manifest.json"] = hashlib.sha256(esc_bytes).hexdigest()
    snap_c["bundled_tier2_engrams"][0]["manifest_sha256"] = snap_c["file_hashes"]["engrams/safe_lens/manifest.json"]
    cap_violation_zip = str(tmp_path / "cap_violation.oaa")
    _tamper_zip(
        good_backup,
        cap_violation_zip,
        {
            "engrams/safe_lens/manifest.json": esc_bytes,
            "_snapshot_manifest.json": json.dumps(snap_c, indent=2).encode("utf-8"),
        },
    )
    vres_c = verify_snapshot_restore(cap_violation_zip)
    assert vres_c["valid"] is False
    assert "capability policy" in vres_c["error"].lower()
    ok_c, _, _ = restore_agent_backup(cap_violation_zip, agent_manager=am)
    assert ok_c is False
    assert open(live_marker).read() == "MODIFIED_AFTER_BACKUP"


# ======================================================================
# 6. `.oaa` Manifest v3 Backward Compatibility
# ======================================================================

def test_oaa_v3_backward_compatibility_verify_and_restore(isolated_env, tmp_path):
    am = AgentManager()
    uid = generate_agent_uid()

    settings_data = {
        "core": {
            "agent": {
                "uid": uid,
                "name": "LegacyV3Agent",
                "archetype": "Legacy Explorer",
                "creation-date": "2026-01-01",
            }
        }
    }
    settings_bytes = json.dumps(settings_data, indent=2).encode("utf-8")
    traj_bytes = json.dumps({"aspirations": []}).encode("utf-8")

    # Build authentic v3 manifest (no bundled_tier2_engrams, no required_engrams, no engrams/ dir)
    v3_manifest = {
        "manifest_version": 3,
        "created_at": "2026-10-01T12:00:00",
        "agent_id": "legacy-v3-id",
        "agent_name": "LegacyV3Agent",
        "total_eligible_files": 2,
        "file_hashes": {
            "settings.json": hashlib.sha256(settings_bytes).hexdigest(),
            "trajectory.json": hashlib.sha256(traj_bytes).hexdigest(),
        },
        "store_versions": {},
        "excluded": ["audio_cache", "browser_data"],
        "required_inventory": ["settings.json", "trajectory.json"],
        "skipped": [],
    }

    v3_path = str(tmp_path / "LegacyV3Agent-2026-10-01.oaa")
    with zipfile.ZipFile(v3_path, "w") as zf:
        zf.writestr("settings.json", settings_bytes)
        zf.writestr("trajectory.json", traj_bytes)
        zf.writestr("_snapshot_manifest.json", json.dumps(v3_manifest, indent=2))

    vres = verify_snapshot_restore(v3_path)
    assert vres["valid"] is True, vres.get("error")
    assert vres["manifest_version"] == 3
    assert vres["restore_warnings"] == []

    ok, msg, details = restore_agent_backup(v3_path, agent_manager=am)
    assert ok is True, msg
    assert details["uid"] == uid
    assert details["name"] == "LegacyV3Agent"
    assert details["restore_warnings"] == []
    assert am.get_agent_id_by_uid(uid) == details["agent_id"]
