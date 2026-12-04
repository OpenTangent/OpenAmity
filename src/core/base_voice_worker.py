"""Base Voice Worker contracts (Pillar 3) and VoiceWorkerRegistry.

Formalizes Pillar 3 (`voice_workers`) for Open Amity v0.4.0+:
- `VoiceProfile`: structured descriptor for TTS voice entries.
- `BaseTTSWorker(ABC)`: raw PCM stream synthesis, voice audition sample synthesis,
  voice listing, availability check, and cancellation.
- `BaseSTTWorker(ABC)`: audio file transcription and availability check.
- `VoiceWorkerRegistry`: per-agent resolver discovering Pillar 3 `voice_workers`
  via `EngramManager` (`Tier 2 > Tier 1 > Tier 0`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import logging
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple, Type

from core.engram_manager import EngramManager

logger = logging.getLogger("core.base_voice_worker")

DEFAULT_TTS_PROVIDER = "piper"
DEFAULT_STT_PROVIDER = "faster_whisper_stt"


@dataclass(frozen=True)
class VoiceProfile:
    """Structured metadata describing an available TTS voice."""

    voice_id: str
    name: str
    provider_id: str
    gender: str = ""
    description: str = ""
    tags: Tuple[str, ...] = ()
    sample_rate: int = 24000
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "voice_id": self.voice_id,
            "name": self.name,
            "provider_id": self.provider_id,
            "gender": self.gender,
            "description": self.description,
            "tags": list(self.tags),
            "sample_rate": self.sample_rate,
            "metadata": dict(self.metadata),
        }


class BaseTTSWorker(ABC):
    """Abstract base class for Pillar 3 TTS Engrams.

    Core `src/core/audio_output.py` owns `SpeechPlaybackController`, `TTSWorker`
    queue/playback coordination, 24h `.opus` transcript caching, `ffplay` output,
    and 60-FPS oscilloscope telemetry; TTS Engrams supply raw 16-bit signed LE
    mono PCM streams and audition samples.
    """

    provider_id: str = ""
    provider_aliases: Tuple[str, ...] = ()
    sample_rate: int = 24000

    def __init__(self, agent_id: Optional[str] = None) -> None:
        self.agent_id = agent_id
        self._is_stopped = False

    def get_sample_rate(self) -> int:
        """Returns the PCM sample rate (Hz) of the active or most recent synthesis stream."""
        return int(getattr(self, "sample_rate", 24000) or 24000)

    @abstractmethod
    def synthesize_stream(
        self,
        text: str,
        settings: Any,
        voice_override: Optional[str] = None,
        **kwargs: Any,
    ) -> Iterable[bytes]:
        """Yields chunks of 16-bit signed little-endian mono PCM audio bytes."""

    @abstractmethod
    def synthesize_sample(
        self,
        settings: Any,
        voice_name: str,
        style: str = "",
        text: str = "",
    ) -> bytes:
        """Synthesizes a short audition sample (WAV or PCM bytes) for voice preview."""

    @abstractmethod
    def list_voices(self, settings: Any = None) -> List[Dict[str, Any]]:
        """Returns available voices as structured dicts (compatible with VoiceProfile.to_dict())."""

    @abstractmethod
    def is_available(self, settings: Any = None) -> bool:
        """Returns True if this TTS backend is configured/usable for `settings`."""

    @abstractmethod
    def stop(self) -> None:
        """Signals any active synthesis stream to halt promptly."""


class BaseSTTWorker(ABC):
    """Abstract base class for Pillar 3 STT Engrams."""

    provider_id: str = ""
    provider_aliases: Tuple[str, ...] = ()

    def __init__(self, agent_id: Optional[str] = None) -> None:
        self.agent_id = agent_id

    @abstractmethod
    def transcribe(self, audio_path: str, status_callback=None) -> str:
        """Transcribes the audio file at `audio_path` into text."""

    @abstractmethod
    def is_available(self, settings: Any = None) -> bool:
        """Returns True if this STT backend is usable in the current environment."""


def resolve_tts_provider_id(settings: Any) -> str:
    """Resolves effective TTS provider ID from agent settings (honoring low-token-mode & legacy prefer-piper)."""
    if settings is None:
        return DEFAULT_TTS_PROVIDER
    try:
        if bool(settings.get("core.low-token-mode", False)):
            return DEFAULT_TTS_PROVIDER
        provider = settings.get("core.tts.provider")
        if provider is None or (isinstance(provider, str) and not provider.strip()):
            if not settings.get("core.tts.piper.prefer-piper", True):
                return "gemini"
            return DEFAULT_TTS_PROVIDER
        return str(provider).strip().lower()
    except Exception:
        return DEFAULT_TTS_PROVIDER


def resolve_stt_provider_id(settings: Any) -> str:
    """Resolves effective STT provider ID from agent settings (default 'faster_whisper_stt')."""
    if settings is None:
        return DEFAULT_STT_PROVIDER
    try:
        provider = settings.get("core.stt.provider")
        if isinstance(provider, str) and provider.strip():
            return provider.strip().lower()
    except Exception:
        pass
    return DEFAULT_STT_PROVIDER


class VoiceWorkerRegistry:
    """Resolves Pillar 3 TTS and STT Engrams per agent via `EngramManager` (`Tier 2 > Tier 1 > Tier 0`)."""

    def __init__(self, engram_manager: Optional[EngramManager] = None) -> None:
        self.engram_manager = engram_manager or EngramManager(auto_reap=False)
        self._lock = threading.RLock()

    def _discover_voice_subclasses(
        self,
        agent_id: Optional[str],
        base_cls: Type[Any],
        *,
        settings_manager: Optional[Any] = None,
    ) -> Dict[str, Tuple[Type[Any], Any]]:
        eff_agent_id = agent_id or "default"
        resolved = self.engram_manager.resolve_pillar_for_agent(
            eff_agent_id,
            "voice_workers",
        )
        mapping: Dict[str, Tuple[Type[Any], Any]] = {}

        for engram_id, eng in resolved.items():
            for ep in eng.pillars.get("voice_workers", []):
                try:
                    cls = self.engram_manager.load_entrypoint(
                        eff_agent_id,
                        engram_id,
                        ep,
                        settings_manager=settings_manager,
                    )
                except Exception as exc:
                    logger.warning(
                        f"VoiceWorkerRegistry: Failed loading voice worker '{engram_id}' "
                        f"({ep}) for agent '{eff_agent_id}': {exc}"
                    )
                    continue

                if not (isinstance(cls, type) and issubclass(cls, base_cls)):
                    continue

                pid = str(getattr(cls, "provider_id", "") or "").strip().lower()
                if not pid:
                    pid = engram_id.lower()
                mapping[pid] = (cls, eng)
                mapping[engram_id.lower()] = (cls, eng)
                for alias in getattr(cls, "provider_aliases", ()) or ():
                    norm_alias = str(alias).strip().lower()
                    if norm_alias:
                        mapping[norm_alias] = (cls, eng)

        return mapping

    def discover_tts_workers(
        self,
        agent_id: Optional[str] = None,
        *,
        settings_manager: Optional[Any] = None,
    ) -> Dict[str, Type[BaseTTSWorker]]:
        """Discovers all active Pillar 3 TTS worker classes for `agent_id`."""
        entries = self._discover_voice_subclasses(
            agent_id, BaseTTSWorker, settings_manager=settings_manager
        )
        return {k: pair[0] for k, pair in entries.items()}

    def discover_stt_workers(
        self,
        agent_id: Optional[str] = None,
        *,
        settings_manager: Optional[Any] = None,
    ) -> Dict[str, Type[BaseSTTWorker]]:
        """Discovers all active Pillar 3 STT worker classes for `agent_id`."""
        entries = self._discover_voice_subclasses(
            agent_id, BaseSTTWorker, settings_manager=settings_manager
        )
        return {k: pair[0] for k, pair in entries.items()}

    def resolve_tts_entry(
        self,
        provider_id: Optional[str],
        agent_id: Optional[str] = None,
        *,
        settings_manager: Optional[Any] = None,
        fallback_provider: Optional[str] = DEFAULT_TTS_PROVIDER,
    ) -> Tuple[Type[BaseTTSWorker], Any]:
        """Returns `(worker_cls, ResolvedEngram)` for the requested TTS provider."""
        entries = self._discover_voice_subclasses(
            agent_id, BaseTTSWorker, settings_manager=settings_manager
        )
        target = (
            str(provider_id).strip().lower()
            if provider_id is not None and str(provider_id).strip()
            else resolve_tts_provider_id(settings_manager)
        )
        if target in entries:
            return entries[target]
        if fallback_provider:
            fb = fallback_provider.strip().lower()
            if fb in entries:
                logger.warning(
                    f"VoiceWorkerRegistry: TTS provider '{target}' not found for agent "
                    f"'{agent_id}'; falling back to '{fb}'."
                )
                return entries[fb]
        raise KeyError(
            f"No TTS worker registered for provider '{target}' "
            f"(available: {sorted(entries.keys())})"
        )

    def resolve_tts_worker_class(
        self,
        provider_id: Optional[str],
        agent_id: Optional[str] = None,
        *,
        settings_manager: Optional[Any] = None,
        fallback_provider: Optional[str] = DEFAULT_TTS_PROVIDER,
    ) -> Type[BaseTTSWorker]:
        cls, _ = self.resolve_tts_entry(
            provider_id,
            agent_id=agent_id,
            settings_manager=settings_manager,
            fallback_provider=fallback_provider,
        )
        return cls

    def create_tts_worker(
        self,
        provider_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        *,
        settings_manager: Optional[Any] = None,
        fallback_provider: Optional[str] = DEFAULT_TTS_PROVIDER,
        check_availability: bool = False,
        **kwargs: Any,
    ) -> BaseTTSWorker:
        """Instantiates the resolved Pillar 3 TTS worker for `agent_id`."""
        worker_cls = self.resolve_tts_worker_class(
            provider_id,
            agent_id=agent_id,
            settings_manager=settings_manager,
            fallback_provider=fallback_provider,
        )
        worker = worker_cls(agent_id=agent_id, **kwargs)
        if check_availability and not worker.is_available(settings_manager):
            fb = (fallback_provider or "").strip().lower()
            cur_pid = str(getattr(worker, "provider_id", "") or "").strip().lower()
            if fb and fb != cur_pid:
                fb_cls = self.resolve_tts_worker_class(
                    fb,
                    agent_id=agent_id,
                    settings_manager=settings_manager,
                    fallback_provider=None,
                )
                return fb_cls(agent_id=agent_id, **kwargs)
        return worker

    def resolve_stt_worker_class(
        self,
        provider_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        *,
        settings_manager: Optional[Any] = None,
        fallback_provider: Optional[str] = DEFAULT_STT_PROVIDER,
    ) -> Type[BaseSTTWorker]:
        """Resolves the STT worker class matching `provider_id` (or `core.stt.provider`)."""
        entries = self._discover_voice_subclasses(
            agent_id, BaseSTTWorker, settings_manager=settings_manager
        )
        target = (
            str(provider_id).strip().lower()
            if provider_id is not None and str(provider_id).strip()
            else resolve_stt_provider_id(settings_manager)
        )
        if target in entries:
            return entries[target][0]
        if fallback_provider:
            fb = fallback_provider.strip().lower()
            if fb in entries:
                logger.warning(
                    f"VoiceWorkerRegistry: STT provider '{target}' not found for agent "
                    f"'{agent_id}'; falling back to '{fb}'."
                )
                return entries[fb][0]
        raise KeyError(
            f"No STT worker registered for provider '{target}' "
            f"(available: {sorted(entries.keys())})"
        )

    def create_stt_worker(
        self,
        provider_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        *,
        settings_manager: Optional[Any] = None,
        fallback_provider: Optional[str] = DEFAULT_STT_PROVIDER,
        **kwargs: Any,
    ) -> BaseSTTWorker:
        """Instantiates the resolved Pillar 3 STT worker for `agent_id`."""
        worker_cls = self.resolve_stt_worker_class(
            provider_id,
            agent_id=agent_id,
            settings_manager=settings_manager,
            fallback_provider=fallback_provider,
        )
        return worker_cls(agent_id=agent_id, **kwargs)

    def list_tts_providers(
        self,
        agent_id: Optional[str] = None,
        *,
        settings_manager: Optional[Any] = None,
    ) -> List[str]:
        """Returns sorted canonical TTS provider IDs available for `agent_id`."""
        workers = self.discover_tts_workers(agent_id, settings_manager=settings_manager)
        canonical = {
            str(getattr(cls, "provider_id", "") or pid).strip().lower()
            for pid, cls in workers.items()
        }
        return sorted(canonical)

    def list_stt_providers(
        self,
        agent_id: Optional[str] = None,
        *,
        settings_manager: Optional[Any] = None,
    ) -> List[str]:
        """Returns sorted canonical STT provider IDs available for `agent_id`."""
        workers = self.discover_stt_workers(agent_id, settings_manager=settings_manager)
        canonical = {
            str(getattr(cls, "provider_id", "") or pid).strip().lower()
            for pid, cls in workers.items()
        }
        return sorted(canonical)
