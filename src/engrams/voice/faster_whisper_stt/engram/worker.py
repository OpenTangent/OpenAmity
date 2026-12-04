"""Tier 0 Pillar 3 Faster-Whisper Local STT Worker Engram.

Preserves Flatpak FFmpeg decoding, `_ensure_faster_whisper_av_stub()` (no PyAV),
`.whisper_download.lock`, and `tiny.en` CPU `int8` execution via `core.local_stt.LocalSTT`.
"""

from __future__ import annotations

from typing import Any, Optional

from core.base_voice_worker import BaseSTTWorker


class FasterWhisperSTTWorker(BaseSTTWorker):
    """Offline CPU int8 speech-to-text backend powered by faster-whisper (`tiny.en`)."""

    provider_id = "faster_whisper_stt"
    provider_aliases = ("faster_whisper", "local_stt", "whisper")

    def __init__(self, agent_id: Optional[str] = None) -> None:
        super().__init__(agent_id=agent_id)

    def is_available(self, settings: Any = None) -> bool:
        from core import local_stt
        local_stt._ensure_faster_whisper_av_stub()
        return local_stt.WhisperModel is not None

    def transcribe(self, audio_path: str, status_callback=None) -> str:
        from core import local_stt
        stt = local_stt.LocalSTT()
        if status_callback is not None:
            return stt.transcribe(audio_path, status_callback=status_callback)
        return stt.transcribe(audio_path)
