"""Base Cognitive Worker contract, SubstrateSnapshot, and CognitiveWorkerRegistry.

Formalizes Pillar 1 (`cognitive_workers`) for Open Amity v0.4.0+:
- `SubstrateSnapshot`: immutable snapshot of active LLM substrate state (provider, model,
  light fallback, thinking level, modalities, context limit) for Step 6 transparency.
- `BaseCognitiveWorker`: formal ABC unifying all LLM backend workers, extending
  `MemoryContextWorkerMixin` with `get_substrate_info()` and single-turn
  `set_turn_effort_override(depth)` (unconditionally auto-reverting on turn completion,
  error, or abort).
- `CognitiveWorkerRegistry`: per-agent resolver discovering Pillar 1 `cognitive_workers`
  via `EngramManager` (`Tier 2 > Tier 1 > Tier 0`), eliminating hardcoded provider
  branching inside `AmityOrchestrator`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple, Type

from core.engram_manager import EngramManager
from core.events import Signal
from core.prompt_context import MemoryContextWorkerMixin

logger = logging.getLogger("core.base_cognitive_worker")

VALID_EFFORT_LEVELS: Tuple[str, ...] = ("low", "medium", "high", "max")


@dataclass(frozen=True)
class SubstrateSnapshot:
    """Immutable snapshot describing the active cognitive substrate ("Light Source")."""

    provider_id: str
    model_id: str
    light_model_id: str
    thinking_level: str
    low_token_mode: bool
    light_fallback_active: bool
    fallback_reason: str = ""
    modalities_supported: frozenset[str] = frozenset({"text"})
    context_limit_tokens: int = 131072

    @property
    def is_light_fallback(self) -> bool:
        """Step 6 spec alias for `light_fallback_active`."""
        return bool(self.light_fallback_active)

    @property
    def supported_modalities(self) -> Tuple[str, ...]:
        """Step 6 spec alias returning deterministically ordered modality tuple."""
        return tuple(sorted(str(m).strip().lower() for m in self.modalities_supported if str(m).strip())) or ("text",)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider_id": str(self.provider_id or "").strip().lower(),
            "model_id": str(self.model_id or "").strip(),
            "light_model_id": str(self.light_model_id or "").strip(),
            "thinking_level": str(self.thinking_level or "low").strip().lower(),
            "low_token_mode": bool(self.low_token_mode),
            "light_fallback_active": bool(self.light_fallback_active),
            "is_light_fallback": bool(self.light_fallback_active),
            "fallback_reason": str(self.fallback_reason or "").strip(),
            "supported_modalities": list(self.supported_modalities),
            "context_limit_tokens": int(self.context_limit_tokens or 131072),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubstrateSnapshot":
        mods = data.get("supported_modalities")
        if mods is None:
            mods = data.get("modalities_supported") or ("text",)
        if isinstance(mods, str):
            mod_set = frozenset({mods.strip().lower()}) if mods.strip() else frozenset({"text"})
        else:
            mod_set = frozenset(str(m).strip().lower() for m in mods if str(m).strip()) or frozenset({"text"})
        fb = bool(
            data.get("is_light_fallback")
            if "is_light_fallback" in data
            else data.get("light_fallback_active", False)
        )
        return cls(
            provider_id=str(data.get("provider_id") or "").strip().lower(),
            model_id=str(data.get("model_id") or "").strip(),
            light_model_id=str(data.get("light_model_id") or "").strip(),
            thinking_level=str(data.get("thinking_level") or "low").strip().lower(),
            low_token_mode=bool(data.get("low_token_mode", False)),
            light_fallback_active=fb,
            fallback_reason=str(data.get("fallback_reason") or "").strip(),
            modalities_supported=mod_set,
            context_limit_tokens=int(data.get("context_limit_tokens", 131072) or 131072),
        )


class BaseCognitiveWorker(MemoryContextWorkerMixin, ABC):
    """Abstract base class for Pillar 1 Cognitive Worker Engrams.

    Subclasses must preserve Open Amity's cognitive reliability guarantees:
    - Signals: `thought_received`, `tokens_consumed`, `error_occurred` (and optional `speech_received`, `substrate_changed`)
    - Session lifecycle: `start_session`, `stop_session`, `abort`, `send_prompt`,
      `send_function_responses`, `update_system_instruction`, `get_session_history`,
      `set_session_history`
    - Model catalog discovery: `@classmethod fetch_available_models(api_key)`
    - Substrate transparency: `get_substrate_info() -> SubstrateSnapshot`
    - Single-turn effort escalation: `set_turn_effort_override(depth)` that unconditionally
      reverts after one turn, error, or abort
    """

    provider_id: str = ""
    provider_aliases: Tuple[str, ...] = ()
    api_key_env_var: str = ""

    def _init_base_cognitive_state(self) -> None:
        """Initializes shared signals, single-turn effort override, and Step 6 perception hooks."""
        if not hasattr(self, "thought_received") or self.thought_received is None:
            self.thought_received = Signal()
        if not hasattr(self, "tokens_consumed") or self.tokens_consumed is None:
            self.tokens_consumed = Signal()
        if not hasattr(self, "error_occurred") or self.error_occurred is None:
            self.error_occurred = Signal()
        if not hasattr(self, "substrate_changed") or self.substrate_changed is None:
            self.substrate_changed = Signal()
        self._effort_lock = threading.RLock()
        self._turn_effort_override: Optional[str] = None
        self._light_fallback_active: bool = False
        self._fallback_reason: str = ""
        self._perception_lock = threading.RLock()
        self._turn_modality_fidelity: List[Any] = []
        self._turn_media_culled_count: int = 0
        self._turn_media_culled_types: List[str] = []
        self._turn_cache_miss_tokens: int = 0

    def _get_perception_lock(self) -> threading.RLock:
        lock = getattr(self, "_perception_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._perception_lock = lock
        return lock

    def _modality_fidelity_notices_enabled(self) -> bool:
        settings = getattr(self, "settings", None)
        if settings is not None and hasattr(settings, "get"):
            try:
                return bool(settings.get("core.perception.modality_fidelity_notices", True))
            except Exception:
                return True
        return True

    def record_modality_fidelity(self, record: Any) -> None:
        """Records a Step 6 `ModalityFidelityRecord` (or dict) for the active turn."""
        with self._get_perception_lock():
            buf = getattr(self, "_turn_modality_fidelity", None)
            if buf is None:
                buf = []
                self._turn_modality_fidelity = buf
            buf.append(record)

    def consume_modality_fidelity(self) -> List[Any]:
        """Drains and returns modality fidelity records accumulated during the active turn."""
        with self._get_perception_lock():
            buf = list(getattr(self, "_turn_modality_fidelity", None) or [])
            self._turn_modality_fidelity = []
            return buf

    def record_media_culling(self, count: int, media_types: Iterable[str] = ()) -> None:
        """Records older media attachments evicted by `_cull_old_media()` during this turn."""
        n = max(0, int(count or 0))
        if n <= 0:
            return
        with self._get_perception_lock():
            self._turn_media_culled_count = int(getattr(self, "_turn_media_culled_count", 0) or 0) + n
            existing = list(getattr(self, "_turn_media_culled_types", None) or [])
            for mt in media_types or ():
                if mt:
                    existing.append(str(mt))
            self._turn_media_culled_types = existing

    def consume_media_culling(self) -> Dict[str, Any]:
        """Drains and returns media culling counts accumulated during the active turn."""
        with self._get_perception_lock():
            count = int(getattr(self, "_turn_media_culled_count", 0) or 0)
            types_list = sorted(set(getattr(self, "_turn_media_culled_types", None) or []))
            self._turn_media_culled_count = 0
            self._turn_media_culled_types = []
            return {"count": count, "types": types_list}

    def record_cache_miss_tokens(self, tokens: int) -> None:
        """Records prompt-cache miss tokens (e.g. during `System_contemplate` depth escalation)."""
        tok = max(0, int(tokens or 0))
        if tok <= 0:
            return
        with self._get_perception_lock():
            self._turn_cache_miss_tokens = int(getattr(self, "_turn_cache_miss_tokens", 0) or 0) + tok

    def consume_cache_miss_tokens(self) -> int:
        """Drains and returns recorded prompt-cache miss tokens for the active turn."""
        with self._get_perception_lock():
            val = int(getattr(self, "_turn_cache_miss_tokens", 0) or 0)
            self._turn_cache_miss_tokens = 0
            return val

    def _emit_runtime_substrate_fallback(self, reason: str = "http_429_quota") -> None:
        """Flags runtime light-model fallback and notifies connected listeners."""
        self._light_fallback_active = True
        self._fallback_reason = str(reason or "http_429_quota")
        sig = getattr(self, "substrate_changed", None)
        if sig is not None:
            try:
                sig.emit(self.get_substrate_info())
            except Exception:
                pass

    def _qualify_modality_text(self, base_text: str, record: Any) -> str:
        """Records `ModalityFidelityRecord` and appends a 1-line qualifier if enabled & non-native."""
        self.record_modality_fidelity(record)
        if not self._modality_fidelity_notices_enabled():
            return base_text
        try:
            from core.perception import format_modality_fidelity_qualifier
            qual = format_modality_fidelity_qualifier(record)
            if qual and qual not in (base_text or ""):
                return f"{base_text}\n{qual}" if base_text else qual
        except Exception:
            pass
        return base_text

    def _notify_history_media_culled(
        self,
        history_list: list,
        culled_count: int,
        media_types: Iterable[str] = (),
    ) -> None:
        """Records `_cull_old_media()` evictions and appends a 1-line qualifier to the active user turn."""
        if culled_count <= 0:
            return
        self.record_media_culling(culled_count, media_types)
        if not self._modality_fidelity_notices_enabled() or not history_list:
            return
        try:
            from core.perception import format_media_culling_qualifier
            qual = format_media_culling_qualifier(culled_count, list(media_types))
            if not qual:
                return
            for msg in reversed(history_list):
                if isinstance(msg, dict) and msg.get("role") == "user":
                    content = msg.get("content")
                    if isinstance(content, str):
                        if qual not in content:
                            msg["content"] = f"{content}\n{qual}" if content else qual
                    elif isinstance(content, list):
                        if not any(isinstance(p, dict) and qual in str(p.get("text", "")) for p in content):
                            content.append({"type": "text", "text": qual})
                    break
        except Exception:
            pass

    def _get_effort_lock(self) -> threading.RLock:
        lock = getattr(self, "_effort_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._effort_lock = lock
        return lock

    def set_turn_effort_override(self, depth: Optional[str]) -> Optional[str]:
        """Arms or clears a single-turn reasoning effort override.

        Valid values are `None` (clear) or one of `"low"`, `"medium"`, `"high"`, `"max"`.
        The override applies to the next cognitive turn only and unconditionally
        reverts to the configured default upon turn completion, error, or abort.
        """
        with self._get_effort_lock():
            if depth is None:
                self._turn_effort_override = None
                return None
            if not isinstance(depth, str):
                raise ValueError(f"Invalid effort override depth: {depth!r}")
            normalized = depth.strip().lower()
            if normalized not in VALID_EFFORT_LEVELS:
                raise ValueError(
                    f"Unsupported effort depth {depth!r}. Expected one of {VALID_EFFORT_LEVELS}."
                )
            self._turn_effort_override = normalized
            return normalized

    def get_turn_effort_override(self) -> Optional[str]:
        """Returns the currently armed single-turn effort override, if any."""
        with self._get_effort_lock():
            return getattr(self, "_turn_effort_override", None)

    def _get_effective_thinking_level(self, configured_level: str) -> str:
        """Returns the active turn's thinking level, honoring any single-turn override."""
        override = self.get_turn_effort_override()
        if override in VALID_EFFORT_LEVELS:
            return override
        return str(configured_level or "low").strip().lower()

    def _clear_turn_effort_override(self) -> None:
        """Unconditionally reverts any armed single-turn effort override."""
        with self._get_effort_lock():
            self._turn_effort_override = None

    def _resolve_context_limit_tokens(self) -> int:
        """Resolves the configured context window token limit for this provider."""
        settings = getattr(self, "settings", None)
        if settings is not None:
            try:
                provider = self.provider_id or str(settings.get("core.api-provider", "gemini")).lower()
                if provider == "openai":
                    provider = "chatgpt"
                low = bool(settings.get("core.low-token-mode", False))
                model = getattr(self, "current_model", None) or settings.get(
                    f"core.{provider}.{'light-model' if low else 'model'}", ""
                )
                limits = settings.get("core.provider_context_limits", {}) or {}
                if isinstance(limits, dict):
                    entry = limits.get(
                        f"{provider}/{model}",
                        limits.get(provider, limits.get("default", {})),
                    )
                    if isinstance(entry, dict):
                        ctx = entry.get("context_tokens", 131072)
                        if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
                            return ctx
            except Exception:
                pass
        return 131072

    def matches_api_key(self, settings_manager: Any) -> bool:
        """Returns True if this worker's active API key still matches settings_manager."""
        if not self.api_key_env_var or settings_manager is None:
            return True
        getter = getattr(settings_manager, "get_env", None)
        if not callable(getter):
            return True
        current_key = getter(self.api_key_env_var)
        return getattr(self, "api_key", None) == current_key

    @abstractmethod
    def start_session(self, system_instruction=None, tools=None, clear_history=False):
        """Starts or updates the provider cognitive session."""

    @abstractmethod
    def stop_session(self):
        """Stops the active session and releases session resources."""

    @abstractmethod
    def abort(self):
        """Cancels any in-flight generation and reverts single-turn overrides."""

    @abstractmethod
    def send_prompt(
        self,
        prompt: str,
        image_path: str = None,
        yolo: bool = False,
        audio_path: str = None,
    ):
        """Sends a user or pulse prompt to the cognitive worker."""

    @abstractmethod
    def send_function_responses(self, responses: list):
        """Returns executed tool responses back to the cognitive worker."""

    @abstractmethod
    def get_session_history(self) -> list:
        """Exports normalized session history turns."""

    @abstractmethod
    def set_session_history(self, messages: list):
        """Restores normalized session history turns."""

    @abstractmethod
    def get_substrate_info(self) -> SubstrateSnapshot:
        """Returns an immutable SubstrateSnapshot of current provider/model state."""

    @classmethod
    @abstractmethod
    def fetch_available_models(cls, api_key: str = None) -> list:
        """Queries the upstream provider for available models."""


class CognitiveWorkerRegistry:
    """Resolves Pillar 1 `cognitive_workers` per agent through `EngramManager`."""

    def __init__(self, engram_manager: Optional[EngramManager] = None) -> None:
        self.engram_manager = engram_manager or EngramManager(auto_reap=False)
        self._lock = threading.RLock()

    def discover_workers(
        self,
        agent_id: str,
        *,
        settings_manager: Optional[Any] = None,
    ) -> Dict[str, Type[BaseCognitiveWorker]]:
        """Discovers all active Pillar 1 cognitive worker classes for `agent_id`.

        Returns a mapping of lowercase `provider_id` (and aliases) -> worker class.
        """
        eff_agent_id = agent_id or "default"
        resolved = self.engram_manager.resolve_pillar_for_agent(
            eff_agent_id,
            "cognitive_workers",
        )
        mapping: Dict[str, Type[BaseCognitiveWorker]] = {}

        for engram_id, eng in resolved.items():
            for ep in eng.pillars.get("cognitive_workers", []):
                try:
                    cls = self.engram_manager.load_entrypoint(
                        eff_agent_id,
                        engram_id,
                        ep,
                        settings_manager=settings_manager,
                    )
                except Exception as exc:
                    logger.warning(
                        f"CognitiveWorkerRegistry: Failed loading worker '{engram_id}' "
                        f"({ep}) for agent '{eff_agent_id}': {exc}"
                    )
                    continue

                if not (isinstance(cls, type) and issubclass(cls, BaseCognitiveWorker)):
                    logger.warning(
                        f"CognitiveWorkerRegistry: Entrypoint '{ep}' in '{engram_id}' is not "
                        f"a BaseCognitiveWorker subclass; skipping."
                    )
                    continue

                pid = str(getattr(cls, "provider_id", "") or "").strip().lower()
                if not pid:
                    pid = engram_id.removesuffix("_worker").lower()
                mapping[pid] = cls
                for alias in getattr(cls, "provider_aliases", ()) or ():
                    norm_alias = str(alias).strip().lower()
                    if norm_alias:
                        mapping[norm_alias] = cls

        return mapping

    def resolve_worker_class(
        self,
        provider_id: str,
        agent_id: str,
        *,
        settings_manager: Optional[Any] = None,
        fallback_provider: Optional[str] = "gemini",
    ) -> Type[BaseCognitiveWorker]:
        """Resolves the worker class matching `provider_id` for `agent_id`."""
        workers = self.discover_workers(agent_id, settings_manager=settings_manager)
        norm = str(provider_id or "").strip().lower()
        if norm in workers:
            return workers[norm]
        if fallback_provider:
            fb = fallback_provider.strip().lower()
            if fb in workers:
                logger.warning(
                    f"CognitiveWorkerRegistry: Provider '{provider_id}' not found for agent "
                    f"'{agent_id}'; falling back to '{fb}'."
                )
                return workers[fb]
        raise KeyError(
            f"No cognitive worker registered for provider '{provider_id}' "
            f"(available: {sorted(workers.keys())})"
        )

    def create_worker(
        self,
        provider_id: str,
        agent_id: str,
        *,
        settings_manager: Optional[Any] = None,
        fallback_provider: Optional[str] = "gemini",
        **kwargs: Any,
    ) -> BaseCognitiveWorker:
        """Instantiates the resolved Pillar 1 cognitive worker for `agent_id`."""
        worker_cls = self.resolve_worker_class(
            provider_id,
            agent_id,
            settings_manager=settings_manager,
            fallback_provider=fallback_provider,
        )
        return worker_cls(agent_id=agent_id, **kwargs)

    def list_provider_ids(
        self,
        agent_id: str,
        *,
        settings_manager: Optional[Any] = None,
    ) -> List[str]:
        """Returns sorted canonical provider IDs available for `agent_id`."""
        workers = self.discover_workers(agent_id, settings_manager=settings_manager)
        canonical = {
            str(getattr(cls, "provider_id", "") or pid).strip().lower()
            for pid, cls in workers.items()
        }
        return sorted(canonical)
