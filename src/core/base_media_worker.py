"""Ultra-thin Base Media Worker contract (Pillar 4) and MediaWorkerRegistry.

Per Step 03 §7.1 #5 refinement, Pillar 4 Media stays intentionally minimal:
- `MediaImageResult`: raw image bytes + model/provider metadata.
- `BaseMediaWorker(ABC)`: 2-method adapter (`generate_image`, `is_available`)
  plus optional `list_models`.
- `MediaWorkerRegistry`: per-agent resolver discovering Pillar 4 `media_workers`
  via `EngramManager` (`Tier 2 > Tier 1 > Tier 0`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from io import BytesIO
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple, Type

from core.engram_manager import EngramManager

logger = logging.getLogger("core.base_media_worker")


@dataclass(frozen=True)
class MediaImageResult:
    """Result payload returned by `BaseMediaWorker.generate_image()`."""

    image_bytes: bytes
    model_name: str = ""
    provider_id: str = ""
    mime_type: str = "image/jpeg"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_pil_image(self):
        """Decodes `image_bytes` into a PIL Image."""
        from PIL import Image
        return Image.open(BytesIO(self.image_bytes))


class BaseMediaWorker(ABC):
    """Minimal 2-method adapter contract for Pillar 4 image/media backends."""

    provider_id: str = ""
    provider_aliases: Tuple[str, ...] = ()
    display_name: str = ""

    @abstractmethod
    def generate_image(self, prompt: str, settings: Any) -> MediaImageResult:
        """Synthesizes an image for `prompt` and returns a `MediaImageResult`."""

    @abstractmethod
    def is_available(self, settings: Any) -> bool:
        """Returns True if credentials/configuration for this backend are present."""

    def list_models(self, settings: Any = None) -> List[str]:
        """Optional model catalog accessor for GUI/configuration."""
        return []


class MediaWorkerRegistry:
    """Resolves Pillar 4 `media_workers` per agent through `EngramManager`."""

    def __init__(self, engram_manager: Optional[EngramManager] = None) -> None:
        self.engram_manager = engram_manager or EngramManager(auto_reap=False)
        self._lock = threading.RLock()

    def discover_workers(
        self,
        agent_id: Optional[str] = None,
        *,
        settings_manager: Optional[Any] = None,
    ) -> Dict[str, Type[BaseMediaWorker]]:
        """Discovers all active Pillar 4 media worker classes for `agent_id`."""
        eff_agent_id = agent_id or "default"
        resolved = self.engram_manager.resolve_pillar_for_agent(
            eff_agent_id,
            "media_workers",
        )
        mapping: Dict[str, Type[BaseMediaWorker]] = {}

        for engram_id, eng in resolved.items():
            for ep in eng.pillars.get("media_workers", []):
                try:
                    cls = self.engram_manager.load_entrypoint(
                        eff_agent_id,
                        engram_id,
                        ep,
                        settings_manager=settings_manager,
                    )
                except Exception as exc:
                    logger.warning(
                        f"MediaWorkerRegistry: Failed loading media worker '{engram_id}' "
                        f"({ep}) for agent '{eff_agent_id}': {exc}"
                    )
                    continue

                if not (isinstance(cls, type) and issubclass(cls, BaseMediaWorker)):
                    continue

                pid = str(getattr(cls, "provider_id", "") or "").strip().lower()
                if not pid:
                    pid = engram_id.removesuffix("_media").lower()
                mapping[pid] = cls
                mapping[engram_id.lower()] = cls
                for alias in getattr(cls, "provider_aliases", ()) or ():
                    norm_alias = str(alias).strip().lower()
                    if norm_alias:
                        mapping[norm_alias] = cls

        return mapping

    def resolve_worker_class(
        self,
        provider_id: str,
        agent_id: Optional[str] = None,
        *,
        settings_manager: Optional[Any] = None,
    ) -> Optional[Type[BaseMediaWorker]]:
        """Resolves the media worker class for `provider_id`, or None if unsupported."""
        norm = str(provider_id or "").strip().lower()
        if not norm:
            return None
        workers = self.discover_workers(agent_id, settings_manager=settings_manager)
        return workers.get(norm)

    def create_worker(
        self,
        provider_id: str,
        agent_id: Optional[str] = None,
        *,
        settings_manager: Optional[Any] = None,
    ) -> Optional[BaseMediaWorker]:
        """Instantiates the resolved Pillar 4 media worker, or returns None if unsupported."""
        worker_cls = self.resolve_worker_class(
            provider_id,
            agent_id=agent_id,
            settings_manager=settings_manager,
        )
        return worker_cls() if worker_cls is not None else None

    def list_provider_ids(
        self,
        agent_id: Optional[str] = None,
        *,
        settings_manager: Optional[Any] = None,
    ) -> List[str]:
        """Returns sorted canonical media provider IDs available for `agent_id`."""
        workers = self.discover_workers(agent_id, settings_manager=settings_manager)
        canonical = {
            str(getattr(cls, "provider_id", "") or pid).strip().lower()
            for pid, cls in workers.items()
        }
        return sorted(canonical)
