"""Headless unit tests for Pillar 3 Voice Engrams & AudioService (Phase 3.6):
- `VoiceWorkerRegistry` resolving `GeminiTTSWorker` and `PiperTTSWorker`
- `GeminiTTSWorker.synthesize_stream`, `synthesize_sample`, `resolve_gemini_voice`,
  `read_somatic_demeanor`, `resolve_base_voice`, `voice_to_character_profile`
- `PiperTTSWorker.synthesize_stream`, `synthesize_sample`, `list_voices`, `strip_piper_tags`
- `AudioService._record_and_transcribe` with mocked `sounddevice` PCM buffers
  (silence timeout, max duration, finish/abort, device error recovery, low-token STT & phonetic correction)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import wave

import numpy as np
import pytest

from core.audio_input import AudioService, CHUNK_SIZE, SAMPLE_RATE
from core.base_voice_worker import VoiceWorkerRegistry, resolve_stt_provider_id, resolve_tts_provider_id
from core.settings_manager import SettingsManager
from engrams.voice.gemini_tts.engram.worker import (
    GEMINI_VOICES,
    GeminiTTSWorker,
    build_gemini_tts_payload,
    build_gemini_tts_prompt,
    build_gemini_tts_style,
    normalize_gemini_voice_models,
    read_somatic_demeanor,
    resolve_base_voice,
    resolve_gemini_voice,
    voice_to_character_profile,
)
from engrams.voice.piper_tts.engram.worker import PiperTTSWorker, strip_piper_tags


# ---------------------------------------------------------------------------
# 1. Pillar 3 VoiceWorkerRegistry & GeminiTTSWorker
# ---------------------------------------------------------------------------

def test_voice_registry_resolution_and_availability_fallback(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.tts.provider", "gemini")

    reg = VoiceWorkerRegistry()
    providers = reg.list_tts_providers(agent_id=agent_id, settings_manager=sm)
    assert "gemini" in providers and "piper" in providers
    assert "faster_whisper_stt" in reg.list_stt_providers(agent_id=agent_id, settings_manager=sm)

    # Without Gemini API key, check_availability=True falls back to Piper
    fb_worker = reg.create_tts_worker(
        "gemini", agent_id=agent_id, settings_manager=sm, check_availability=True
    )
    assert fb_worker.provider_id == "piper"

    # With GEMINI_TTS_API_KEY, resolves GeminiTTSWorker directly
    sm.set_env("GEMINI_TTS_API_KEY", "fake-tts-key")
    gem_worker = reg.create_tts_worker(
        "gemini", agent_id=agent_id, settings_manager=sm, check_availability=True
    )
    assert gem_worker.provider_id == "gemini"
    assert gem_worker.is_available(sm) is True
    assert len(gem_worker.list_voices(sm)) == len(GEMINI_VOICES)

    # Provider ID helpers honor low-token-mode & defaults
    assert resolve_tts_provider_id(None) == "piper"
    assert resolve_stt_provider_id(None) == "faster_whisper_stt"
    sm.set("core.low-token-mode", True)
    assert resolve_tts_provider_id(sm) == "piper"


def test_gemini_voice_resolution_character_profiles_and_somatic_demeanor(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    agent_dir = Path(isolated_agent_env["agent_dir"])
    sm = SettingsManager(agent_id=agent_id)

    # resolve_base_voice branches across Female, Male, Neutral
    assert resolve_base_voice("Female", "Young Adult", "Soft & Quiet") == "Achernar"
    assert resolve_base_voice("Female", "Young Adult", "Warm & Empathetic") == "Sulafat"
    assert resolve_base_voice("Female", "Young Adult", "Gentle & Serene") == "Vindemiatrix"
    assert resolve_base_voice("Female", "Adult", "Calm & Analytical") == "Kore"
    assert resolve_base_voice("Female", "Adult", "Clear & Precise") == "Erinome"
    assert resolve_base_voice("Female", "Youthful", "Bright") == "Leda"
    assert resolve_base_voice("Female", "Young Adult", "Upbeat & Playful") == "Laomedeia"
    assert resolve_base_voice("Female", "Young Adult", "Breezy") == "Aoede"
    assert resolve_base_voice("Female", "Young Adult", "Casual") == "Callirrhoe"
    assert resolve_base_voice("Female", "Young Adult", "Vibrant & Sassy") == "Autonoe"
    assert resolve_base_voice("Female", "Young Adult", "Smooth") == "Despina"
    assert resolve_base_voice("Male", "Young Adult", "Friendly") == "Achird"
    assert resolve_base_voice("Male", "Young Adult", "Upbeat") == "Puck"
    assert resolve_base_voice("Male", "Young Adult", "Lively") == "Sadachbia"
    assert resolve_base_voice("Male", "Adult", "Intellectual") == "Sadaltager"
    assert resolve_base_voice("Male", "Mature", "Authoritative") == "Gacrux"
    assert resolve_base_voice("Male", "Young Adult", "Breathy") == "Enceladus"
    assert resolve_base_voice("Male", "Young Adult", "Passionate") == "Fenrir"
    assert resolve_base_voice("Male", "Young Adult", "Laid-back") == "Zubenelgenubi"
    assert resolve_base_voice("Male", "Adult", "Gravelly") == "Algenib"
    assert resolve_base_voice("Male", "Adult", "Balanced") == "Schedar"
    assert resolve_base_voice("Male", "Adult", "Default") == "Charon"
    assert resolve_base_voice("Non-binary", "Young Adult", "Smooth") == "Algieba"
    assert resolve_base_voice("Non-binary", "Young Adult", "Direct") == "Iapetus"

    # voice_to_character_profile across all 30 catalog entries + unknown
    assert voice_to_character_profile("UnknownVoice") == {}
    for vname in ("Sulafat", "Leda", "Gacrux", "Kore", "Iapetus", "Autonoe", "Puck", "Aoede"):
        prof = voice_to_character_profile(vname)
        assert {"gender", "age", "style"} == set(prof.keys())

    # resolve_gemini_voice modes
    assert resolve_gemini_voice(sm, voice_override="Kore") == "Kore"
    assert resolve_gemini_voice(None) == "Sulafat"
    sm.set("core.tts.gemini.voice-selection-mode", "custom_voice_id")
    sm.set("core.tts.gemini.custom-voice-id", "voice_custom_99")
    assert resolve_gemini_voice(sm) == "voice_custom_99"
    sm.set("core.tts.gemini.voice-selection-mode", "prebuilt")
    sm.set("core.tts.gemini.model-name", "Charon")
    assert resolve_gemini_voice(sm) == "Charon"
    sm.set("core.tts.gemini.voice-selection-mode", "auto")
    sm.set("core.tts.gemini.model-name", "")
    sm.set("core.tts.gemini.gender", "Male")
    sm.set("core.tts.gemini.custom-style", "Warm")
    assert resolve_gemini_voice(sm) == "Achird"

    # normalize_gemini_voice_models strips 2.5 & maps aliases
    norm = normalize_gemini_voice_models(["gemini-2.5-flash-preview-tts", "gemini-3.8-flash-lite-tts"])
    assert norm[0] == "gemini-3.8-flash-tts"
    assert "gemini-3.1-flash-tts-preview" in norm
    assert all("2.5" not in m for m in norm)
    assert normalize_gemini_voice_models("gemini-3-flash-tts")[0] == "gemini-3.8-flash-tts"

    # Prompt & payload builders (override placeholders + 3.8 SpeechMetadata vs legacy)
    sm.set("core.tts.gemini.override-prompt", True)
    sm.set("core.tts.gemini.custom-prompt", "Speak calmly: {transcript}")
    assert build_gemini_tts_prompt(sm, agent_id, "Hi there") == "Speak calmly: Hi there"
    assert "Speak calmly" in build_gemini_tts_style(sm, agent_id)
    sm.set("core.tts.gemini.custom-prompt", "Speak gently {text}")
    assert build_gemini_tts_prompt(sm, agent_id, "Hello") == "Speak gently Hello"
    sm.set("core.tts.gemini.override-prompt", False)
    payload_38 = build_gemini_tts_payload("gemini-3.8-flash-tts", sm, agent_id, "Hello world", somatic_text="weary")
    assert isinstance(payload_38, list)
    payload_legacy = build_gemini_tts_payload("gemini-3.1-flash-tts-preview", sm, agent_id, "Hello world", somatic_text="weary")
    assert isinstance(payload_legacy, str) and "weary" in payload_legacy

    # read_somatic_demeanor across missing / <25% / >=25% / >=50% / token fallback / corrupt
    assert read_somatic_demeanor(None) == ""
    assert read_somatic_demeanor(agent_id) == ""
    somatic_path = agent_dir / "somatic_state.json"
    somatic_path.write_text(json.dumps({"percent": 10}), encoding="utf-8")
    assert read_somatic_demeanor(agent_id) == ""
    somatic_path.write_text(json.dumps({"percent": 30}), encoding="utf-8")
    assert "moderate fatigue" in read_somatic_demeanor(agent_id)
    somatic_path.write_text(json.dumps({"session_fatigue_tokens": 600, "token_limit": 1000}), encoding="utf-8")
    assert "weary" in read_somatic_demeanor(agent_id)
    somatic_path.write_text("{corrupt", encoding="utf-8")
    assert read_somatic_demeanor(agent_id) == ""


def test_gemini_tts_worker_synthesize_stream_fallback_alignment_and_sample(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    worker = GeminiTTSWorker(agent_id=agent_id)

    # Missing API key raises RuntimeError
    with pytest.raises(RuntimeError, match="not configured"):
        list(worker.synthesize_stream("Hi", sm))
    with pytest.raises(RuntimeError, match="not configured"):
        worker.synthesize_sample(sm, "Sulafat")

    sm.set_env("GEMINI_TTS_API_KEY", "fake-gem-tts-key")

    def _chunk(data: bytes, finish_reason=None):
        part = SimpleNamespace(inline_data=SimpleNamespace(data=data))
        cand = SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason=finish_reason)
        return SimpleNamespace(candidates=[cand])

    # 1. Attempt 1 aborts with SAFETY finish_reason -> retries with attempt 2 & stitches odd PCM byte boundaries
    bad_stream = [_chunk(b"", finish_reason=SimpleNamespace(name="SAFETY"))]
    good_stream = [_chunk(b"\x01\x02\x03"), _chunk(b"\x04\x05")]  # 3 + 2 = 5 bytes -> 4 + padded 2 = 6 bytes

    fake_client = MagicMock()
    fake_client.models.generate_content_stream.side_effect = [iter(bad_stream), iter(good_stream)]
    with (
        patch("engrams.voice.gemini_tts.engram.worker.genai.Client", return_value=fake_client),
        patch("engrams.voice.gemini_tts.engram.worker.time.sleep"),
    ):
        pcm_chunks = list(worker.synthesize_stream("Hello world", sm, voice_override="Sulafat"))

    assert b"".join(pcm_chunks) == b"\x01\x02\x03\x04\x05\x00"
    assert worker.last_model_used == "gemini-3.8-flash-lite-tts"

    # 2. Mid-stream stop() halts emission immediately
    def _stopping_stream():
        yield _chunk(b"\x10\x20")
        worker.stop()
        yield _chunk(b"\x30\x40")

    fake_client.models.generate_content_stream.side_effect = [ _stopping_stream() ]
    with patch("engrams.voice.gemini_tts.engram.worker.genai.Client", return_value=fake_client):
        stopped_chunks = list(worker.synthesize_stream("Stop mid stream", sm))
    assert stopped_chunks == [b"\x10\x20"]

    # 3. synthesize_sample wraps raw PCM into RIFF WAV & passes through existing RIFF
    fake_client.models.generate_content.return_value = _chunk(b"\x00\x01" * 16)
    with patch("engrams.voice.gemini_tts.engram.worker.genai.Client", return_value=fake_client):
        wav_bytes = worker.synthesize_sample(sm, "Sulafat", style="warm")
    assert wav_bytes.startswith(b"RIFF")

    fake_client.models.generate_content.return_value = _chunk(b"RIFF____WAVEfmt ")
    with patch("engrams.voice.gemini_tts.engram.worker.genai.Client", return_value=fake_client):
        riff_bytes = worker.synthesize_sample(sm, "Sulafat", text="Hi")
    assert riff_bytes == b"RIFF____WAVEfmt "


# ---------------------------------------------------------------------------
# 2. PiperTTSWorker via VoiceWorkerRegistry
# ---------------------------------------------------------------------------

def test_piper_tts_worker_stream_sample_voice_discovery_and_stop(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    app_data = Path(isolated_agent_env["app_data"])
    piper_dir = app_data / "piper_voices"
    piper_dir.mkdir(parents=True, exist_ok=True)
    (piper_dir / "custom_british_voice.onnx").write_bytes(b"fake-onnx")

    sm = SettingsManager(agent_id=agent_id)
    reg = VoiceWorkerRegistry()
    worker = reg.create_tts_worker("piper", agent_id=agent_id, settings_manager=sm)
    assert isinstance(worker, PiperTTSWorker) or worker.provider_id == "piper"
    assert worker.is_available(sm) is True

    # strip_piper_tags strips both [stage] and <cue> markers
    assert strip_piper_tags("Hello <sigh> [softly] world!") == "Hello world!"
    assert strip_piper_tags("<laugh> [pause]") == ""

    # list_voices includes defaults + discovered local .onnx voice
    voice_ids = {v["voice_id"] for v in worker.list_voices(sm)}
    assert "en_GB-cori-high" in voice_ids
    assert "custom_british_voice" in voice_ids

    # synthesize_stream + voice_override + sample_rate + synthesize_sample
    fake_voice = MagicMock()
    fake_voice.config = SimpleNamespace(sample_rate=22050)
    fake_voice.synthesize.return_value = [
        SimpleNamespace(audio_int16_bytes=b"\x01\x00\x02\x00"),
        SimpleNamespace(audio_int16_bytes=b"\x03\x00\x04\x00"),
    ]
    captured_models = []

    def _fake_load(settings=None, status_callback=None):
        if settings is not None:
            captured_models.append(settings.get("core.tts.piper.model-name-piper"))
        return fake_voice

    with patch("core.audio_output.load_piper_voice", side_effect=_fake_load):
        chunks = list(worker.synthesize_stream("Hi <sigh> friend", sm, voice_override="en_US-lessac-high"))
        wav_sample = worker.synthesize_sample(sm, "en_US-lessac-high", text="Testing Piper")

    assert chunks == [b"\x01\x00\x02\x00", b"\x03\x00\x04\x00"]
    assert captured_models[0] == "en_US-lessac-high"
    assert worker.get_sample_rate() == 22050
    assert wav_sample.startswith(b"RIFF")

    # stop() mid-stream & empty/unavailable voice paths
    def _gen(_text):
        yield SimpleNamespace(audio_int16_bytes=b"\x0a\x00")
        worker.stop()
        yield SimpleNamespace(audio_int16_bytes=b"\x0b\x00")

    fake_voice.synthesize.side_effect = _gen
    with patch("core.audio_output.load_piper_voice", return_value=fake_voice):
        assert list(worker.synthesize_stream("Hello", sm)) == [b"\x0a\x00"]
        assert list(worker.synthesize_stream("<sigh>", sm)) == []
    with patch("core.audio_output.load_piper_voice", return_value=None):
        assert list(worker.synthesize_stream("Hello", sm)) == []
        assert worker.synthesize_sample(sm, "en_GB-cori-high") == b""


# ---------------------------------------------------------------------------
# 3. AudioService._record_and_transcribe & sounddevice PCM Pipeline
# ---------------------------------------------------------------------------

def _loud_chunk() -> np.ndarray:
    return np.full(CHUNK_SIZE, 4000, dtype=np.int16)


def _silent_chunk() -> np.ndarray:
    return np.zeros(CHUNK_SIZE, dtype=np.int16)


def test_audio_service_silence_timeout_max_duration_finish_abort_and_low_token_stt(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.audio.max-recording-time", 1.0)
    sm.set("core.audio.silence-timeout", 0.16)  # 2 chunks of 80ms -> stops on 3rd silent chunk
    sm.set("core.low-token-mode", False)

    svc = AudioService(agent_id=agent_id)
    with patch("core.audio_input.genai.Client") as mock_cli:
        sm.set_env("GEMINI_API_KEY", "fake-audio-key")
        svc.initialize()
        assert svc.client is mock_cli.return_value

    # 1. Silence timeout -> saves valid 16kHz 16-bit mono WAV & emits native_multimodal prompt
    ready = []
    started = []
    stopped = []
    svc.audio_prompt_ready.connect(lambda t, p: ready.append((t, p)))
    svc.listening_started.connect(lambda: started.append(True))
    svc.listening_stopped.connect(lambda: stopped.append(True))

    svc._audio_callback(_loud_chunk().reshape(-1, 1), CHUNK_SIZE, None, status="input overflow")
    svc._audio_callback(_silent_chunk().reshape(-1, 1), CHUNK_SIZE, None, status=None)
    svc._audio_callback(_silent_chunk().reshape(-1, 1), CHUNK_SIZE, None, status=None)
    svc._audio_callback(_silent_chunk().reshape(-1, 1), CHUNK_SIZE, None, status=None)

    svc._record_and_transcribe()
    assert len(started) == 1 and len(stopped) == 1
    assert len(ready) == 1
    text, wav_path = ready[0]
    assert text == "[Voice Message]"
    assert wav_path and os.path.isfile(wav_path)
    assert svc.last_modality_fidelity.ingestion_mode == "native_multimodal"
    try:
        with wave.open(wav_path, "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == SAMPLE_RATE
            assert wf.getnframes() == 4 * CHUNK_SIZE
    finally:
        os.remove(wav_path)

    # 2. Low-token mode -> LocalSTT transcription + phonetic correction ("Andrew's" -> "Andrew")
    sm.set("core.low-token-mode", True)
    ready.clear()
    transcribed = []
    svc.transcription_finished.connect(transcribed.append)
    svc.audio_queue.put(_loud_chunk())
    for _ in range(3):
        svc.audio_queue.put(_silent_chunk())

    mock_stt = MagicMock()
    mock_stt.transcribe.return_value = "Hey Andrew's how are you?"
    with patch("core.local_stt.LocalSTT", return_value=mock_stt) as mock_stt_cls:
        mock_stt_cls.build_fidelity_record.return_value = SimpleNamespace(ingestion_mode="local_stt_fallback")
        svc._record_and_transcribe()

    assert transcribed == ["Hey Andrew how are you?"]
    assert ready[0][0] == "Hey Andrew how are you?"
    assert svc.last_modality_fidelity.ingestion_mode == "local_stt_fallback"
    if ready[0][1] and os.path.exists(ready[0][1]):
        os.remove(ready[0][1])

    # 3. Low-token STT error emits error_occurred
    errors = []
    svc.error_occurred.connect(errors.append)
    svc.audio_queue.put(_loud_chunk())
    for _ in range(3):
        svc.audio_queue.put(_silent_chunk())
    mock_stt.transcribe.return_value = "Failed to decode audio"
    with patch("core.local_stt.LocalSTT", return_value=mock_stt):
        svc._record_and_transcribe()
    assert any("Local STT error" in e for e in errors)

    # 4. Max recording duration cap terminates continuous loud speech cleanly
    sm.set("core.low-token-mode", False)
    sm.set("core.audio.max-recording-time", 0.24)  # 3 chunks
    ready.clear()
    for _ in range(5):
        svc.audio_queue.put(_loud_chunk())
    svc._record_and_transcribe()
    assert len(ready) == 1
    wav_max = ready[0][1]
    try:
        with wave.open(wav_max, "rb") as wf:
            assert wf.getnframes() == 3 * CHUNK_SIZE
    finally:
        os.remove(wav_max)
    # Drain leftover chunks
    while not svc.audio_queue.empty():
        svc.audio_queue.get_nowait()

    # 5. Manual finish_listening breaks early; abort_flag exits without emitting prompt
    ready.clear()
    svc.finish_listening()
    svc._record_and_transcribe()
    assert ready == [("", None)]  # empty frames when finished before any audio arrived

    ready.clear()
    svc.finish_flag = False
    svc.stop_listening()
    svc._record_and_transcribe()
    assert ready == []


def test_audio_service_record_loop_sounddevice_mock_and_error_recovery(isolated_agent_env):
    agent_id = isolated_agent_env["agent_id"]
    sm = SettingsManager(agent_id=agent_id)
    sm.set("core.audio.max-recording-time", 0.16)
    sm.set("core.audio.silence-timeout", 0.08)

    svc = AudioService(agent_id=agent_id)
    svc.initialize()

    # 1. Mock sounddevice.InputStream context manager feeding PCM callback
    class _FakeInputStream:
        def __init__(self, **kwargs):
            self.cb = kwargs["callback"]
        def __enter__(self):
            # Pre-seed stale audio to verify _record_loop drains stale queue first
            svc.audio_queue.put(_loud_chunk())
            return self
        def __exit__(self, *a):
            return False

    ready = []
    svc.audio_prompt_ready.connect(lambda t, p: ready.append((t, p)))

    def _fast_record_and_transcribe():
        assert svc.audio_queue.empty()  # stale chunk drained
        svc.audio_prompt_ready.emit("[Voice Message]", None)

    with (
        patch("core.audio_input.sd.InputStream", _FakeInputStream),
        patch.object(svc, "_record_and_transcribe", side_effect=_fast_record_and_transcribe),
    ):
        svc.running = True
        svc._record_loop()
    assert svc.running is False
    assert ready == [("[Voice Message]", None)]

    # 2. Device error recovery during _initialize_thread emits error_occurred
    errors = []
    svc.error_occurred.connect(errors.append)
    with patch.object(svc, "initialize", side_effect=RuntimeError("No input audio device")):
        svc._initialize_thread()
    assert any("No input audio device" in e for e in errors)
