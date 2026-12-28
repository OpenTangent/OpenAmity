"""Tier 0 Pillar 3 Piper Local TTS Worker Engram."""

from __future__ import annotations

import io
import logging
from pathlib import Path
import re
import threading
import wave
from typing import Any, Dict, Iterable, List, Optional

from core.base_voice_worker import BaseTTSWorker, VoiceProfile

logger = logging.getLogger("core.TTS.Piper")

DEFAULT_PIPER_VOICES: tuple[VoiceProfile, ...] = (
    VoiceProfile(
        voice_id="en_GB-cori-high",
        name="Cori (British English, High)",
        provider_id="piper",
        gender="Female",
        description="Warm British English neural voice (default)",
        tags=("british", "female", "offline", "default"),
        sample_rate=22050,
    ),
    VoiceProfile(
        voice_id="en_US-lessac-high",
        name="Lessac (US English, High)",
        provider_id="piper",
        gender="Neutral",
        description="Clear US English neural voice",
        tags=("american", "clear", "offline"),
        sample_rate=22050,
    ),
    VoiceProfile(
        voice_id="en_GB-alan-low",
        name="Alan (British English, Low)",
        provider_id="piper",
        gender="Male",
        description="Steady British English male voice",
        tags=("british", "male", "offline"),
        sample_rate=16000,
    ),
)


def strip_piper_tags(text: str) -> str:
    """Removes inline bracketed/angle-bracketed acting cues unsupported by Piper."""
    cleaned = re.sub(r"\[.*?\]", "", text or "")
    cleaned = re.sub(r"<.*?>", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


class PiperTTSWorker(BaseTTSWorker):
    """Offline ONNX neural TTS backend powered by Piper."""

    provider_id = "piper"
    provider_aliases = ("piper_tts",)
    sample_rate = 22050

    def __init__(self, agent_id: Optional[str] = None) -> None:
        super().__init__(agent_id=agent_id)
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._is_stopped = True
        self._stop_event.set()

    def is_available(self, settings: Any = None) -> bool:
        """Piper is the offline fallback backend; available whenever piper-tts is importable or local models exist."""
        try:
            import importlib.util
            if importlib.util.find_spec("piper") is not None:
                return True
        except Exception:
            pass
        try:
            from config import paths
            piper_dir = Path(paths.get_app_data_dir()) / "piper_voices"
            if piper_dir.is_dir() and any(piper_dir.glob("*.onnx")):
                return True
        except Exception:
            pass
        return False

    def list_voices(self, settings: Any = None) -> List[Dict[str, Any]]:
        voices: Dict[str, Dict[str, Any]] = {
            vp.voice_id: vp.to_dict() for vp in DEFAULT_PIPER_VOICES
        }
        try:
            from config import paths
            piper_dir = Path(paths.get_app_data_dir()) / "piper_voices"
            if piper_dir.is_dir():
                for onnx_file in sorted(piper_dir.glob("*.onnx")):
                    vid = onnx_file.stem
                    if vid not in voices:
                        voices[vid] = VoiceProfile(
                            voice_id=vid,
                            name=vid,
                            provider_id="piper",
                            description="Installed local Piper ONNX voice",
                            tags=("local", "offline"),
                            sample_rate=22050,
                        ).to_dict()
        except Exception:
            pass
        return list(voices.values())

    def _load_voice(self, settings: Any = None, status_callback=None):
        # Delegate through core.audio_output.load_piper_voice so existing test patches
        # targeting `core.audio_output.load_piper_voice` intercept cleanly.
        from core import audio_output
        return audio_output.load_piper_voice(settings=settings, status_callback=status_callback)

    def synthesize_stream(
        self,
        text: str,
        settings: Any,
        voice_override: Optional[str] = None,
        **kwargs: Any,
    ) -> Iterable[bytes]:
        self._is_stopped = False
        self._stop_event.clear()
        status_callback = kwargs.get("status_callback")

        effective_settings = settings
        if voice_override:
            class _VoiceOverrideSettings:
                def __init__(self, base, override_name: str):
                    self._base = base
                    self._override = override_name

                def get(self, key: str, default=None):
                    if key == "core.tts.piper.model-name-piper":
                        return self._override
                    return self._base.get(key, default) if self._base is not None else default

                def __getattr__(self, item):
                    return getattr(self._base, item)

            effective_settings = _VoiceOverrideSettings(settings, voice_override)

        voice = self._load_voice(effective_settings, status_callback=status_callback)
        if not voice:
            return

        clean_text = strip_piper_tags(text)
        if not clean_text or self._is_stopped:
            return

        self.sample_rate = int(getattr(getattr(voice, "config", None), "sample_rate", 22050) or 22050)
        for chunk in voice.synthesize(clean_text):
            if self._is_stopped or self._stop_event.is_set():
                break
            if chunk and getattr(chunk, "audio_int16_bytes", None):
                yield bytes(chunk.audio_int16_bytes)

    def synthesize_sample(
        self,
        settings: Any,
        voice_name: str,
        style: str = "",
        text: str = "",
    ) -> bytes:
        sample_text = text or f"Hello, I am speaking with the local Piper voice {voice_name or 'default'}."
        pcm = bytearray()
        for chunk in self.synthesize_stream(sample_text, settings, voice_override=voice_name or None):
            pcm.extend(chunk)
        if not pcm:
            return b""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.get_sample_rate())
            wf.writeframes(bytes(pcm))
        return buf.getvalue()

    @classmethod
    def fetch_available_models(cls) -> List[str]:
        """Fetches the official Piper voices catalog from HuggingFace and merges local ONNX voices."""
        import requests

        voices: set[str] = {vp.voice_id for vp in DEFAULT_PIPER_VOICES}
        try:
            from config import paths
            piper_dir = Path(paths.get_app_data_dir()) / "piper_voices"
            if piper_dir.is_dir():
                for onnx_file in piper_dir.glob("*.onnx"):
                    voices.add(onnx_file.stem)
        except Exception:
            pass

        url = "https://huggingface.co/rhasspy/piper-voices/raw/main/voices.json"
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict):
            for key in data.keys():
                if isinstance(key, str) and key.strip():
                    voices.add(key.strip())
        sorted_voices = sorted(voices, key=lambda s: s.lower())
        logger.info(f"Successfully fetched {len(sorted_voices)} Piper voice models.")
        return sorted_voices
