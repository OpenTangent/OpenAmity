"""Cerebrum: Per-agent Pillar 2 Tool Orchestrator, EngramFacade, and Manual Registry.

Upgraded in Open Amity v0.4.0 (Step 02):
- Capability-scoped `EngramFacade` injected into `Tool.on_load(facade)` so Tier 1/2
  Engram tools NEVER receive a raw `AmityOrchestrator` reference.
- Upgraded `Tool` contract with declarative `sleep_exempt`, `sleep_exempt_commands`,
  `required_capabilities`, `profile_opt_in`, `action_router`, `on_load`, `on_unload`,
  `on_agent_pause`, `on_agent_resume`, `register_pulse_trigger`,
  `unregister_pulse_trigger`, and `get_manual_topics`.
- Per-agent scoped `Cerebrum` resolving Pillar 2 `tools` through `EngramManager`
  (`Tier 2 > Tier 1 > Tier 0`), enforcing pre-load capability ceilings and the
  Tier 2 `sleep_exempt` capability gate (`<= {memory_read, memory_write, interoception,
  deliberation}`).
- Per-agent `(agent_id, tool_name)` icon/color scoping with Tier 0 fallback.
- Clean lifecycle reload (`on_unload` -> instantiate -> `on_load` -> `register_pulse_trigger`)
  eliminating in-place `__class__` mutation.
- Dynamic Engram Tier 4 manual guides surfaced via `System_read_manual(topic="index")`
  while keeping `src/memory/agent_manual.md`'s static table 100% immutable.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import re
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from config import paths
from core.engram_manager import EngramManager, ResolvedEngram
from core.runtime_governance import (
    EngramTier,
    SLEEP_EXEMPT_ALLOWED_CAPABILITIES,
)

logger = logging.getLogger("core.Cerebrum")

DEFAULT_MANUAL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "memory", "agent_manual.md")
)
DEFAULT_MANUAL_DIR = os.path.join(os.path.dirname(DEFAULT_MANUAL_PATH), "manual")

MANUAL_TOPICS: Dict[str, Dict[str, Any]] = {
    "memory": {
        "file": "memory.md",
        "summary": "MemPalace wings/rooms, S1..S10 Bidirectional Empathy Cone, Morphological setpoints, Two-Beat Sleep Consolidation, and identity evolution.",
        "tools": ("MemPalace",),
    },
    "browser": {
        "file": "browser.md",
        "summary": "WebSearch vs Browser, ephemeral element IDs, Set-of-Marks screenshots, uploads, tabs, 4s waits, downloads, and 24h cache.",
        "tools": ("Browser", "WebSearch"),
    },
    "terminal_files": {
        "file": "terminal_files.md",
        "summary": "Terminal_read_file search/paging workflows, host .sh script delegation with logging, sandbox paths, and xdg-open.",
        "tools": ("Terminal",),
    },
    "channels": {
        "file": "channels.md",
        "summary": "LOCAL_GUI GFM & Gemini 3.8 TTS cues, 24h audio/media TTLs, CHATROOM etiquette, and enabled WhatsApp, Email, Mastodon, and Moltbook rules.",
        "tools": ("Speaker", "Chatroom", "WhatsApp", "Media", "Contacts", "Email", "Mastodon", "Moltbook"),
    },
    "agency_pulses": {
        "file": "agency_pulses.md",
        "summary": "Trajectory why/sphere_level grounding, 5-step [AGENT_PULSE] flow, fatigue/System_sleep heuristics, and Subagent_spawn scoping.",
        "tools": ("Trajectory", "Pulse", "Subagent", "System"),
    },
    "backups_api": {
        "file": "backups_api.md",
        "summary": ".oaa backup flagging/management, positive TTS voice guidelines, and Pulse Hook API workflow (System_api_docs).",
        "tools": ("System", "Terminal"),
    },
}

MANUAL_TOPIC_ALIASES: Dict[str, str] = {
    "mempalace": "memory",
    "mirrors": "memory",
    "mirror": "memory",
    "sleep": "memory",
    "identity": "memory",
    "spheres": "memory",
    "morphological": "memory",
    "setpoint": "memory",
    "setpoints": "memory",
    "web": "browser",
    "websearch": "browser",
    "browsing": "browser",
    "som": "browser",
    "terminal": "terminal_files",
    "files": "terminal_files",
    "shell": "terminal_files",
    "scripts": "terminal_files",
    "read_file": "terminal_files",
    "sandbox": "terminal_files",
    "speaker": "channels",
    "chatroom": "channels",
    "whatsapp": "channels",
    "email": "channels",
    "mail": "channels",
    "mastodon": "channels",
    "moltbook": "channels",
    "media": "channels",
    "tts": "channels",
    "formatting": "channels",
    "contacts": "channels",
    "pulses": "agency_pulses",
    "pulse": "agency_pulses",
    "trajectory": "agency_pulses",
    "fatigue": "agency_pulses",
    "subagent": "agency_pulses",
    "subagents": "agency_pulses",
    "agency": "agency_pulses",
    "contemplate": "agency_pulses",
    "backup": "backups_api",
    "backups": "backups_api",
    "api": "backups_api",
    "hooks": "backups_api",
    "voice": "backups_api",
}


def resolve_manual_path(manual_path: str = "src/memory/agent_manual.md") -> str:
    """Resolve the manual path cleanly regardless of process working directory."""
    if os.path.exists(manual_path):
        return os.path.abspath(manual_path)
    if manual_path == "src/memory/agent_manual.md" and os.path.exists(DEFAULT_MANUAL_PATH):
        return DEFAULT_MANUAL_PATH
    return os.path.abspath(manual_path)


def is_manual_topic_enabled(topic_key: str, enabled_tools: Optional[Set[str]]) -> bool:
    """Return True when at least one relevant tool is loaded, or tool set is empty."""
    meta = MANUAL_TOPICS.get(topic_key)
    if not meta:
        return False
    if not enabled_tools:
        return True
    req_tools = meta.get("tools", ())
    return not req_tools or any(t in enabled_tools for t in req_tools)


def filter_manual_index_for_tools(manual_text: str, enabled_tools: Optional[Set[str]]) -> str:
    """Omit topic index table rows whose backing tools are all disabled."""
    if not enabled_tools or not manual_text:
        return manual_text
    disabled = [k for k in MANUAL_TOPICS if not is_manual_topic_enabled(k, enabled_tools)]
    if not disabled:
        return manual_text
    patterns = [re.compile(rf"^\|\s*`?{re.escape(k)}`?\s*\|") for k in disabled]
    kept = [
        line for line in manual_text.splitlines()
        if not any(pat.match(line.strip()) for pat in patterns)
    ]
    trailing_nl = "\n" if manual_text.endswith("\n") else ""
    return "\n".join(kept) + trailing_nl


def resolve_manual_topic_key(
    topic: str = "",
    extra_topics: Optional[Dict[str, Dict[str, Any]]] = None,
    extra_aliases: Optional[Dict[str, str]] = None,
) -> str:
    """Normalize a manual topic name or alias to its canonical key (or 'index')."""
    norm = (topic or "").strip().lower().replace("-", "_").replace(" ", "_")
    if norm in ("", "index", "list", "topics", "overview", "help"):
        return "index"
    if norm in MANUAL_TOPICS:
        return norm
    if extra_topics and norm in extra_topics:
        return norm
    if norm in MANUAL_TOPIC_ALIASES:
        return MANUAL_TOPIC_ALIASES[norm]
    if extra_aliases and norm in extra_aliases:
        return extra_aliases[norm]
    return norm


def read_manual_topic(
    manual_dir: str = DEFAULT_MANUAL_DIR,
    topic: str = "",
    enabled_tools: Optional[Set[str]] = None,
    extra_topics: Optional[Dict[str, Dict[str, Any]]] = None,
    extra_aliases: Optional[Dict[str, str]] = None,
) -> str:
    """Read a detailed manual topic guide or return the topic directory index."""
    resolved = resolve_manual_topic_key(
        topic,
        extra_topics=extra_topics,
        extra_aliases=extra_aliases,
    )
    if resolved == "index":
        lines = ["Available Agent Manual Topics (call System_read_manual with topic='<key>'):"]
        for key, meta in MANUAL_TOPICS.items():
            if not is_manual_topic_enabled(key, enabled_tools):
                continue
            lines.append(f"- `{key}`: {meta['summary']}")
        if extra_topics:
            for key, meta in sorted(extra_topics.items()):
                if key in MANUAL_TOPICS:
                    continue
                summary = str(meta.get("summary", "Engram topic guide.")).strip()
                lines.append(f"- `{key}`: {summary}")
        return "\n".join(lines)

    meta = MANUAL_TOPICS.get(resolved)
    if meta is not None:
        topic_path = os.path.join(manual_dir, meta["file"])
        if not os.path.exists(topic_path):
            return f"Error: Manual topic file missing for '{resolved}' at {topic_path}."
        try:
            with open(topic_path, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception as e:
            logging.error(f"Error reading manual topic '{resolved}': {e}", exc_info=True)
            return f"Error reading manual topic '{resolved}': {e}"

    if extra_topics and resolved in extra_topics:
        dyn = extra_topics[resolved]
        inline_content = dyn.get("content")
        if isinstance(inline_content, str) and inline_content.strip():
            return inline_content.strip()
        dyn_file = dyn.get("file")
        if isinstance(dyn_file, str) and dyn_file:
            candidate = dyn_file if os.path.isabs(dyn_file) else os.path.join(manual_dir, dyn_file)
            if os.path.isfile(candidate):
                try:
                    with open(candidate, "r", encoding="utf-8") as f:
                        return f.read().strip()
                except Exception as e:
                    logging.error(f"Error reading dynamic manual topic '{resolved}': {e}", exc_info=True)
                    return f"Error reading manual topic '{resolved}': {e}"
            return f"Error: Manual topic file missing for '{resolved}' at {candidate}."

    valid_keys = list(MANUAL_TOPICS.keys())
    if extra_topics:
        valid_keys.extend(k for k in sorted(extra_topics.keys()) if k not in MANUAL_TOPICS)
    valid = ", ".join(valid_keys)
    return (
        f"Error: Unknown manual topic '{topic}'. Valid topics: index, {valid}. "
        f"(Aliases such as web, mempalace, speaker, chatroom, whatsapp, pulses, trajectory, backup, api also work.)"
    )


class EngramFacade:
    """Narrow, capability-scoped runtime facade passed to `Tool.on_load(facade)`.

    Enforces the Capability-Scoped Facade Invariant: Tier 1/2 Engram tools NEVER
    receive a direct reference to `AmityOrchestrator`. Every privileged operation is
    checked against `granted_capabilities` before invoking narrow kernel adapters.
    """

    __slots__ = ("_agent_id", "_tier", "_granted_capabilities", "_handlers")

    def __init__(
        self,
        *,
        agent_id: str,
        tier: EngramTier,
        granted_capabilities: Iterable[str],
        handlers: Dict[str, Callable[..., Any]],
    ) -> None:
        self._agent_id = str(agent_id or "default")
        self._tier = EngramTier(tier)
        self._granted_capabilities = frozenset(granted_capabilities)
        self._handlers = dict(handlers)

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def tier(self) -> EngramTier:
        return self._tier

    @property
    def granted_capabilities(self) -> frozenset[str]:
        return self._granted_capabilities

    def has_capability(self, capability: str) -> bool:
        return capability in self._granted_capabilities

    def _require(self, capability: str) -> None:
        if capability not in self._granted_capabilities:
            raise PermissionError(
                f"EngramFacade denied: capability '{capability}' is not granted "
                f"(granted: {sorted(self._granted_capabilities)})."
            )

    def _call(self, key: str, *args: Any, default: Any = None, **kwargs: Any) -> Any:
        fn = self._handlers.get(key)
        if callable(fn):
            return fn(*args, **kwargs)
        return default

    # --- Always-safe read-only metadata ---
    def get_setting(self, key: str, default: Any = None) -> Any:
        return self._call("get_setting", key, default, default=default)

    def is_paused(self) -> bool:
        return bool(self._call("is_paused", default=False))

    def is_sleep_cycle(self) -> bool:
        return bool(self._call("is_sleep_cycle", default=False))

    # --- memory_read ---
    def search_memory(self, query: str, **kwargs: Any) -> Any:
        self._require("memory_read")
        return self._call("search_memory", query, **kwargs)

    def recall_memory(self, **kwargs: Any) -> Any:
        self._require("memory_read")
        return self._call("recall_memory", **kwargs)

    def get_memory(self, drawer_id: str, **kwargs: Any) -> Any:
        self._require("memory_read")
        return self._call("get_memory", drawer_id, **kwargs)

    def get_memory_status(self) -> Any:
        self._require("memory_read")
        return self._call("get_memory_status")

    def get_mirrors(self) -> Any:
        self._require("memory_read")
        return self._call("get_mirrors", default={})

    def get_short_term_memories(self) -> Any:
        self._require("memory_read")
        return self._call("get_short_term_memories", default=[])

    # --- memory_write ---
    def add_memory(self, content: str, **kwargs: Any) -> Any:
        self._require("memory_write")
        return self._call("add_memory", content, **kwargs)

    def add_short_term(self, content: str, **kwargs: Any) -> Any:
        self._require("memory_write")
        return self._call("add_short_term", content, **kwargs)

    def update_mirror(self, perspective: str, **kwargs: Any) -> Any:
        self._require("memory_write")
        return self._call("update_mirror", perspective, **kwargs)

    # --- interoception ---
    def get_fatigue(self) -> float:
        self._require("interoception")
        return float(self._call("get_fatigue", default=0.0))

    def get_somatic_state(self) -> Dict[str, Any]:
        self._require("interoception")
        res = self._call("get_somatic_state", default={})
        return dict(res) if isinstance(res, dict) else {}

    def get_substrate_info(self) -> Any:
        self._require("interoception")
        return self._call("get_substrate_info", default=None)

    # --- deliberation ---
    def request_effort_override(self, depth: Optional[str]) -> Optional[str]:
        self._require("deliberation")
        return self._call("request_effort_override", depth, default=None)

    def read_manual(self, topic: str = "") -> str:
        self._require("deliberation")
        return str(self._call("read_manual", topic, default=""))

    # --- pulse_emit ---
    def schedule_pulse(
        self,
        title: str,
        context: str,
        scheduled_time: Optional[str] = None,
        recurrence: str = "none",
    ) -> Any:
        self._require("pulse_emit")
        return self._call("schedule_pulse", title, context, scheduled_time, recurrence)

    def view_agenda(self) -> Any:
        self._require("pulse_emit")
        return self._call("view_agenda", default=[])

    # --- filesystem_agent ---
    def get_agent_data_dir(self) -> str:
        self._require("filesystem_agent")
        return str(self._call("get_agent_data_dir", default=""))

    def get_agent_cache_dir(self, subdir: str = "") -> str:
        self._require("filesystem_agent")
        base = str(self._call("get_agent_data_dir", default=""))
        if not subdir:
            return base
        clean = os.path.normpath(subdir)
        if os.path.isabs(clean) or clean.startswith("..") or ".." in clean.split(os.sep):
            raise ValueError(f"Unsafe agent cache subdir: {subdir!r}")
        return os.path.join(base, clean)

    # --- credentials ---
    def get_secret(self, env_key: str) -> Optional[str]:
        self._require("credentials")
        return self._call("get_secret", env_key, default=None)


def create_engram_facade(
    *,
    orchestrator: Any,
    settings_manager: Any,
    agent_id: str,
    tier: EngramTier,
    granted_capabilities: Iterable[str],
    cerebrum: Optional["Cerebrum"] = None,
) -> EngramFacade:
    """Factory creating an `EngramFacade` without storing raw `orchestrator` on the facade."""
    eff_agent_id = agent_id or getattr(orchestrator, "agent_id", None) or "default"
    sm = settings_manager or getattr(orchestrator, "settings_manager", None)

    def _get_setting(key: str, default: Any = None) -> Any:
        if sm is not None and hasattr(sm, "get"):
            return sm.get(key, default)
        return default

    def _get_secret(env_key: str) -> Optional[str]:
        if sm is not None and hasattr(sm, "get_env"):
            return sm.get_env(env_key)
        return None

    def _is_paused() -> bool:
        return bool(getattr(orchestrator, "is_paused", False)) if orchestrator is not None else False

    def _is_sleep_cycle() -> bool:
        return bool(getattr(orchestrator, "_is_sleep_cycle", False)) if orchestrator is not None else False

    def _get_mempalace():
        return getattr(orchestrator, "mempalace_manager", None) if orchestrator is not None else None

    def _search_memory(query: str, **kwargs: Any) -> Any:
        mp = _get_mempalace()
        return mp.search(query, **kwargs) if mp is not None and hasattr(mp, "search") else []

    def _recall_memory(**kwargs: Any) -> Any:
        mp = _get_mempalace()
        return mp.recall(**kwargs) if mp is not None and hasattr(mp, "recall") else ""

    def _get_memory(drawer_id: str, **kwargs: Any) -> Any:
        mp = _get_mempalace()
        return mp.get_memory(drawer_id, **kwargs) if mp is not None and hasattr(mp, "get_memory") else None

    def _get_memory_status() -> Any:
        mp = _get_mempalace()
        return mp.get_status() if mp is not None and hasattr(mp, "get_status") else {}

    def _get_mirrors() -> Any:
        mp = _get_mempalace()
        return mp.load_mirrors() if mp is not None and hasattr(mp, "load_mirrors") else {}

    def _get_short_term() -> Any:
        mp = _get_mempalace()
        return mp.load_short_term() if mp is not None and hasattr(mp, "load_short_term") else []

    def _add_memory(content: str, **kwargs: Any) -> Any:
        mp = _get_mempalace()
        return mp.add_memory(content, **kwargs) if mp is not None and hasattr(mp, "add_memory") else None

    def _add_short_term(content: str, **kwargs: Any) -> Any:
        mp = _get_mempalace()
        return mp.add_short_term(content, **kwargs) if mp is not None and hasattr(mp, "add_short_term") else None

    def _update_mirror(perspective: str, **kwargs: Any) -> Any:
        mp = _get_mempalace()
        return mp.update_mirror(perspective, **kwargs) if mp is not None and hasattr(mp, "update_mirror") else None

    def _get_fatigue() -> float:
        if orchestrator is not None and hasattr(orchestrator, "get_fatigue"):
            return float(orchestrator.get_fatigue())
        return 0.0

    def _get_somatic_state() -> Dict[str, Any]:
        return {
            "fatigue": _get_fatigue(),
            "session_fatigue_tokens": int(getattr(orchestrator, "session_fatigue_tokens", 0)) if orchestrator else 0,
            "session_episodes": int(getattr(orchestrator, "session_episodes", 0)) if orchestrator else 0,
            "is_sleep_cycle": _is_sleep_cycle(),
            "is_paused": _is_paused(),
        }

    def _get_substrate_info() -> Any:
        if orchestrator is None:
            return None
        worker = getattr(orchestrator, "cognitive_worker", None) or getattr(orchestrator, "gemini_worker", None)
        if worker is not None and hasattr(worker, "get_substrate_info"):
            return worker.get_substrate_info()
        return None

    def _request_effort_override(depth: Optional[str]) -> Optional[str]:
        if orchestrator is None:
            return None
        worker = getattr(orchestrator, "cognitive_worker", None) or getattr(orchestrator, "gemini_worker", None)
        if worker is not None and hasattr(worker, "set_turn_effort_override"):
            return worker.set_turn_effort_override(depth)
        return None

    def _read_manual(topic: str = "") -> str:
        if cerebrum is not None:
            return cerebrum.read_manual(topic)
        return read_manual_topic(topic=topic)

    def _schedule_pulse(
        title: str,
        context: str,
        scheduled_time: Optional[str] = None,
        recurrence: str = "none",
    ) -> Any:
        pe = getattr(orchestrator, "pulse_engine", None) if orchestrator is not None else None
        if pe is not None and hasattr(pe, "add_pulse"):
            return pe.add_pulse(title, context, scheduled_time=scheduled_time, recurrence=recurrence)
        return None

    def _view_agenda() -> Any:
        pe = getattr(orchestrator, "pulse_engine", None) if orchestrator is not None else None
        if pe is not None and hasattr(pe, "get_upcoming_pulses"):
            return pe.get_upcoming_pulses()
        return []

    def _get_agent_data_dir() -> str:
        return paths.get_agent_data_dir(eff_agent_id)

    handlers: Dict[str, Callable[..., Any]] = {
        "get_setting": _get_setting,
        "get_secret": _get_secret,
        "is_paused": _is_paused,
        "is_sleep_cycle": _is_sleep_cycle,
        "search_memory": _search_memory,
        "recall_memory": _recall_memory,
        "get_memory": _get_memory,
        "get_memory_status": _get_memory_status,
        "get_mirrors": _get_mirrors,
        "get_short_term_memories": _get_short_term,
        "add_memory": _add_memory,
        "add_short_term": _add_short_term,
        "update_mirror": _update_mirror,
        "get_fatigue": _get_fatigue,
        "get_somatic_state": _get_somatic_state,
        "get_substrate_info": _get_substrate_info,
        "request_effort_override": _request_effort_override,
        "read_manual": _read_manual,
        "schedule_pulse": _schedule_pulse,
        "view_agenda": _view_agenda,
        "get_agent_data_dir": _get_agent_data_dir,
    }

    return EngramFacade(
        agent_id=eff_agent_id,
        tier=tier,
        granted_capabilities=granted_capabilities,
        handlers=handlers,
    )


def _name_aliases_for_tool(name: str, cls_name: str = "") -> List[str]:
    """Generates lookup keys for a tool name (e.g. 'Pulse', 'PulseTool')."""
    keys = []
    for raw in (name, cls_name):
        if raw and raw not in keys:
            keys.append(raw)
        if raw.endswith("Tool") and len(raw) > 4:
            stripped = raw[:-4]
            if stripped not in keys:
                keys.append(stripped)
        elif raw.endswith("Skill") and len(raw) > 5:
            stripped = raw[:-5]
            if stripped not in keys:
                keys.append(stripped)
    return keys


class Tool:
    """Base class for Open Amity Pillar 2 Engram tools."""

    name: str = "BaseSkill"
    description: str = "A generic tool."
    commands: List[str] = []
    icon: str = "🔧"
    color: str = "#888888"
    async_commands: List[str] = []

    # Step 02 declarative contracts
    sleep_exempt: bool = False
    sleep_exempt_commands: Tuple[str, ...] = ()
    required_capabilities: Tuple[str, ...] = ()
    profile_opt_in: bool = False
    action_router: bool = False

    # Global Tier 0 fallback class registry (NEVER mutated by isolated Tier 1/2 Engrams)
    _tool_classes: Dict[str, Any] = {}
    _tools_discovered: bool = False
    # Per-agent scoped metadata: (agent_id, lower_tool_name) -> {"cls", "icon", "color"}
    _scoped_metadata: Dict[Tuple[str, str], Dict[str, Any]] = {}
    _metadata_lock = threading.RLock()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        mod_name = getattr(cls, "__module__", "") or ""
        # Prevent Tier 1/2 per-agent isolated Engrams or canary smoke loads from
        # overwriting the shared Tier 0 visual/class registry.
        if mod_name.startswith(("_oa_engram.", "_oa_canary_")):
            return
        if hasattr(cls, "name") and cls.name != "BaseSkill":
            with Tool._metadata_lock:
                for key in _name_aliases_for_tool(cls.name, cls.__name__):
                    Tool._tool_classes[key] = cls

    @classmethod
    def register_scoped_tool(cls, agent_id: str, tool_or_cls: Any) -> None:
        """Registers per-agent visual/class metadata so Agent A's Tier 2 fork never collides with Agent B."""
        if not agent_id or tool_or_cls is None:
            return
        tool_cls = tool_or_cls if isinstance(tool_or_cls, type) else type(tool_or_cls)
        name = getattr(tool_or_cls, "name", getattr(tool_cls, "name", ""))
        if not name or name == "BaseSkill":
            return
        meta = {
            "cls": tool_cls,
            "icon": getattr(tool_or_cls, "icon", getattr(tool_cls, "icon", "🔧")),
            "color": getattr(tool_or_cls, "color", getattr(tool_cls, "color", "#888888")),
        }
        with cls._metadata_lock:
            for key in _name_aliases_for_tool(name, tool_cls.__name__):
                cls._scoped_metadata[(agent_id, key.lower())] = meta

    @classmethod
    def unregister_scoped_tool(cls, agent_id: str, tool_name: str, cls_name: str = "") -> None:
        """Removes per-agent scoped metadata entries when a tool unloads."""
        if not agent_id or not tool_name:
            return
        with cls._metadata_lock:
            for key in _name_aliases_for_tool(tool_name, cls_name):
                cls._scoped_metadata.pop((agent_id, key.lower()), None)

    @classmethod
    def clear_scoped_tools(cls, agent_id: str) -> None:
        """Clears all scoped tool metadata for a given agent_id."""
        if not agent_id:
            return
        with cls._metadata_lock:
            stale = [k for k in cls._scoped_metadata if k[0] == agent_id]
            for k in stale:
                cls._scoped_metadata.pop(k, None)

    @classmethod
    def discover_tool_classes(cls):
        """Discovers Tier 0 tool classes from built-in Engrams (and legacy tools dir) if not yet loaded."""
        cls._tools_discovered = True
        import sys

        src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)

        # 1. Tier 0 Engrams under src/engrams/tools/<tool_id>/engram/tool.py
        builtin_tools_dir = os.path.join(paths.get_builtin_engrams_dir(), "tools")
        if os.path.isdir(builtin_tools_dir):
            for entry in sorted(os.scandir(builtin_tools_dir), key=lambda e: e.name):
                if entry.name.startswith(".") or not entry.is_dir(follow_symlinks=False):
                    continue
                if os.path.isfile(os.path.join(entry.path, "engram", "tool.py")):
                    mod_name = f"engrams.tools.{entry.name}.engram.tool"
                    try:
                        importlib.import_module(mod_name)
                    except Exception:
                        pass

        # 2. Legacy src/tools/*.py shims (for any non-migrated custom local tools)
        tools_dir = os.path.join(src_dir, "tools")
        if os.path.isdir(tools_dir):
            for filename in sorted(os.listdir(tools_dir)):
                if filename.endswith(".py") and not filename.startswith("__"):
                    module_name = f"tools.{filename[:-3]}"
                    try:
                        importlib.import_module(module_name)
                    except Exception:
                        pass

    @classmethod
    def _lookup_scoped_meta(cls, clean: str, agent_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not agent_id:
            return None
        with cls._metadata_lock:
            entry = cls._scoped_metadata.get((agent_id, clean.lower()))
            if entry is not None:
                return entry
            low = clean.lower()
            if low.endswith("tool") and len(low) > 4:
                return cls._scoped_metadata.get((agent_id, low[:-4]))
            if low.endswith("skill") and len(low) > 5:
                return cls._scoped_metadata.get((agent_id, low[:-5]))
        return None

    @classmethod
    def _lookup_registered_tool_class(cls, clean: str) -> Any:
        with cls._metadata_lock:
            if clean in cls._tool_classes:
                return cls._tool_classes[clean]
            low = clean.lower()
            for k, v in cls._tool_classes.items():
                if k.lower() == low:
                    return v
            if low.endswith("tool") and len(low) > 4:
                stripped = low[:-4]
                for k, v in cls._tool_classes.items():
                    if k.lower() == stripped:
                        return v
            if low.endswith("skill") and len(low) > 5:
                stripped = low[:-5]
                for k, v in cls._tool_classes.items():
                    if k.lower() == stripped:
                        return v
        return None

    @classmethod
    def get_tool_class(cls, name: str, agent_id: Optional[str] = None) -> Any:
        if not name:
            return None
        clean = name[5:] if name.startswith("tool.") else name
        scoped = cls._lookup_scoped_meta(clean, agent_id)
        if scoped is not None:
            return scoped.get("cls")
        tool_cls = cls._lookup_registered_tool_class(clean)
        if tool_cls is not None:
            return tool_cls
        if not cls._tools_discovered:
            cls.discover_tool_classes()
            return cls._lookup_registered_tool_class(clean)
        return None

    @classmethod
    def get_tool_color(cls, name: str, agent_id: Optional[str] = None) -> str:
        if not name:
            return "#888888"
        clean = name[5:] if name.startswith("tool.") else name
        scoped = cls._lookup_scoped_meta(clean, agent_id)
        if scoped is not None and scoped.get("color"):
            return scoped["color"]
        tool_cls = cls.get_tool_class(clean, agent_id=agent_id)
        if tool_cls and hasattr(tool_cls, "color"):
            return tool_cls.color
        return "#888888"

    @classmethod
    def get_tool_icon(cls, name: str, agent_id: Optional[str] = None) -> str:
        if not name:
            return "🔧"
        clean = name[5:] if name.startswith("tool.") else name
        scoped = cls._lookup_scoped_meta(clean, agent_id)
        if scoped is not None and scoped.get("icon"):
            return scoped["icon"]
        tool_cls = cls.get_tool_class(clean, agent_id=agent_id)
        if tool_cls and hasattr(tool_cls, "icon"):
            return tool_cls.icon
        return "🔧"

    def __init__(self, orchestrator=None):
        self.orchestrator = orchestrator
        self.facade: Optional[EngramFacade] = None

    def on_load(self, facade: Optional[EngramFacade] = None) -> None:
        """Lifecycle hook invoked after instantiation with a capability-scoped EngramFacade."""
        self.facade = facade

    def on_unload(self) -> None:
        """Lifecycle hook invoked prior to tool removal or hot-reload replacement."""
        shutdown_fn = getattr(self, "shutdown", None)
        if callable(shutdown_fn):
            shutdown_fn()

    def on_agent_pause(self) -> None:
        """Lifecycle hook invoked when the host agent pauses."""

    def on_agent_resume(self) -> None:
        """Lifecycle hook invoked when the host agent resumes."""

    def register_pulse_trigger(self, pulse_engine: Any) -> None:
        """Optional bridge for tools that register event/polling callbacks on PulseEngine."""

    def unregister_pulse_trigger(self, pulse_engine: Any) -> None:
        """Optional teardown bridge removing callbacks from PulseEngine on unload."""

    def get_manual_topics(self) -> Dict[str, Dict[str, Any]]:
        """Optional Tier 4 manual topics contributed dynamically to `System_read_manual(topic='index')`."""
        return {}

    def is_command_async(self, command: str, args: dict = None) -> bool:
        """Determines if a given command is executed as a background process."""
        return command in self.async_commands

    def is_command_sleep_exempt(self, command: str) -> bool:
        """Declarative sleep-cycle allowlist check."""
        return bool(self.sleep_exempt or (command in self.sleep_exempt_commands))

    def execute(self, command: str, *args, **kwargs) -> str:
        """Executes a command provided by the tool."""
        raise NotImplementedError

    def get_manual_entry(self) -> str:
        """Returns the documentation entry for the Agent Manual."""
        return f"- **{self.name}**: {self.description}\n  Commands: {', '.join(self.commands)}"

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        """Returns a list of Google GenAI Tool dictionaries."""
        return []


def _instantiate_tool_for_tier(tool_cls: type, tier: EngramTier, orchestrator: Any) -> Tool:
    """Instantiates a Tool subclass, passing raw `orchestrator` ONLY to Tier 0 system tools.

    Tier 1 and Tier 2 Engram tools NEVER receive a direct `AmityOrchestrator` reference;
    they receive a capability-scoped `EngramFacade` via `on_load(facade)`.
    """
    passed_orch = orchestrator if tier == EngramTier.SYSTEM else None
    try:
        sig = inspect.signature(tool_cls.__init__)
        params = list(sig.parameters.values())[1:]  # skip self
        accepts_orch = any(
            p.name == "orchestrator" or p.kind == inspect.Parameter.VAR_KEYWORD
            for p in params
        )
        if accepts_orch:
            return tool_cls(orchestrator=passed_orch)
        return tool_cls()
    except TypeError:
        return tool_cls(orchestrator=passed_orch)


class Cerebrum:
    """Per-agent brain center that resolves, governs, and executes Pillar 2 Engram tools."""

    def __init__(
        self,
        orchestrator=None,
        settings_manager=None,
        skills_dir: str = "src/tools",
        manual_path: str = "src/memory/agent_manual.md",
        engram_manager: Optional[EngramManager] = None,
        agent_id: Optional[str] = None,
    ):
        self.orchestrator = orchestrator
        self.settings_manager = settings_manager or getattr(orchestrator, "settings_manager", None)
        self.agent_id = agent_id or getattr(orchestrator, "agent_id", None) or "default"
        self._tools_lock = threading.RLock()
        self.tools: Dict[str, Tool] = {}
        self._tool_records: Dict[str, Dict[str, Any]] = {}
        self.rejected_tools: Dict[str, str] = {}
        self.skills_dir = skills_dir
        self._use_engram_discovery = (engram_manager is not None) or (skills_dir == "src/tools")
        self.engram_manager = (
            engram_manager
            or getattr(orchestrator, "engram_manager", None)
            or EngramManager(auto_reap=False)
        )
        self.manual_path = resolve_manual_path(manual_path)
        candidate_manual_dir = os.path.join(os.path.dirname(self.manual_path), "manual")
        self.manual_dir = candidate_manual_dir if os.path.isdir(candidate_manual_dir) else DEFAULT_MANUAL_DIR
        self.load_skills()

    def _is_tool_enabled_in_settings(self, tool_cls: type) -> bool:
        """Checks `core.tools.<name>` and `profile_opt_in` semantics."""
        skill_name = getattr(tool_cls, "name", "BaseSkill")
        default_enabled = not bool(getattr(tool_cls, "profile_opt_in", False))
        if self.settings_manager is None:
            return default_enabled
        return bool(self.settings_manager.get(f"core.tools.{skill_name.lower()}", default_enabled))

    def _validate_tool_governance(
        self,
        tool_cls: type,
        resolved: ResolvedEngram,
    ) -> Tuple[bool, Tuple[str, ...], str]:
        """Validates capabilities and Tier 2 `sleep_exempt` ceiling prior to instantiation."""
        manifest_caps = tuple(resolved.required_capabilities)
        class_caps = tuple(getattr(tool_cls, "required_capabilities", ()) or ())
        combined_caps = tuple(sorted(set(manifest_caps) | set(class_caps)))

        cap_res = self.engram_manager.governance.validate_capabilities(
            self.agent_id,
            combined_caps,
            settings_manager=self.settings_manager,
            tier=resolved.tier,
        )
        if not cap_res.allowed:
            return False, (), f"Capability ceiling denied: {cap_res.reason}"

        # Enforce Tier 2 sleep_exempt capability invariant (Step 02 §4 & §7 #1)
        declares_sleep = bool(
            getattr(tool_cls, "sleep_exempt", False)
            or getattr(tool_cls, "sleep_exempt_commands", ())
        )
        if resolved.tier == EngramTier.AGENT_PRIVATE and declares_sleep:
            skill_name = str(getattr(tool_cls, "name", "") or "").strip().lower()
            if skill_name == "speaker":
                return (
                    False,
                    (),
                    "Tier 2 tool may not declare sleep_exempt on Speaker.",
                )
            disallowed = sorted(set(combined_caps) - SLEEP_EXEMPT_ALLOWED_CAPABILITIES)
            if disallowed:
                return (
                    False,
                    (),
                    (
                        f"Tier 2 tool '{resolved.engram_id}' declares sleep_exempt=True with "
                        f"disallowed capabilities {disallowed} (allowed subset: "
                        f"{sorted(SLEEP_EXEMPT_ALLOWED_CAPABILITIES)})."
                    ),
                )

        return True, cap_res.granted_capabilities, ""

    def _build_facade_for(
        self,
        tier: EngramTier,
        granted_capabilities: Iterable[str],
    ) -> EngramFacade:
        return create_engram_facade(
            orchestrator=self.orchestrator,
            settings_manager=self.settings_manager,
            agent_id=self.agent_id,
            tier=tier,
            granted_capabilities=granted_capabilities,
            cerebrum=self,
        )

    def _get_pulse_engine(self) -> Any:
        return getattr(self.orchestrator, "pulse_engine", None) if self.orchestrator is not None else None

    def _unload_tool_instance(self, skill_name: str, tool: Tool) -> None:
        pulse_engine = self._get_pulse_engine()
        if pulse_engine is not None and hasattr(tool, "unregister_pulse_trigger"):
            try:
                tool.unregister_pulse_trigger(pulse_engine)
            except Exception as e:
                logger.error(f"Error unregistering pulse trigger for {skill_name}: {e}", exc_info=True)
        try:
            if hasattr(tool, "on_unload"):
                tool.on_unload()
            elif hasattr(tool, "shutdown"):
                tool.shutdown()
        except Exception as e:
            logger.error(f"Error unloading tool {skill_name}: {e}", exc_info=True)
        Tool.unregister_scoped_tool(self.agent_id, skill_name, type(tool).__name__)

    def _load_tools_via_engrams(self, *, is_reload: bool = False) -> None:
        """Discovers and loads/reloads Pillar 2 `tools` via EngramManager (Tier 2 > Tier 1 > Tier 0)."""
        resolved_map = self.engram_manager.resolve_pillar_for_agent(self.agent_id, "tools")
        pulse_engine = self._get_pulse_engine()
        new_rejected: Dict[str, str] = {}
        active_skill_names: Set[str] = set()

        # On reload, unload non-Tier-0 Engram modules first so edited Tier 1/2 code reloads freshly.
        if is_reload:
            for eid, eng in resolved_map.items():
                if eng.tier != EngramTier.SYSTEM:
                    self.engram_manager.unload_engram_modules(self.agent_id, eid)

        for eid, eng in sorted(resolved_map.items()):
            for ep in eng.pillars.get("tools", []):
                # 1. Pre-import capability check via EngramManager.load_entrypoint()
                try:
                    tool_cls = self.engram_manager.load_entrypoint(
                        self.agent_id,
                        eid,
                        ep,
                        settings_manager=self.settings_manager,
                    )
                except Exception as exc:
                    msg = f"Failed loading tool Engram '{eid}' ({ep}): {exc}"
                    logger.warning(f"Cerebrum[{self.agent_id}]: {msg}")
                    new_rejected[eid] = str(exc)
                    continue

                if not (inspect.isclass(tool_cls) and issubclass(tool_cls, Tool) and tool_cls is not Tool):
                    logger.warning(
                        f"Cerebrum[{self.agent_id}]: Entrypoint '{ep}' in '{eid}' is not a Tool subclass."
                    )
                    continue

                skill_name = getattr(tool_cls, "name", "BaseSkill")
                if not self._is_tool_enabled_in_settings(tool_cls):
                    logger.info(f"Tool {skill_name} is disabled in settings.")
                    continue

                # 2. Validate combined capabilities & Tier 2 sleep_exempt ceiling BEFORE instantiation
                ok_gov, granted_caps, gov_reason = self._validate_tool_governance(tool_cls, eng)
                if not ok_gov:
                    logger.warning(f"Cerebrum[{self.agent_id}]: Rejected tool '{skill_name}' ({eid}): {gov_reason}")
                    new_rejected[eid] = gov_reason
                    continue

                active_skill_names.add(skill_name)
                fingerprint = (int(eng.tier), eng.path, eng.version, eid, ep, granted_caps)

                with self._tools_lock:
                    existing_tool = self.tools.get(skill_name)
                    existing_rec = self._tool_records.get(skill_name)

                    # Preserve unchanged healthy Tier 0 instances on unrelated settings reload
                    # (avoids killing active WhatsApp daemon / Terminal tasks), while STILL
                    # refreshing pulse trigger bindings. Any Tier 1/2 or changed Engram always
                    # performs clean unload -> instantiate -> on_load -> register_pulse_trigger.
                    if (
                        is_reload
                        and existing_tool is not None
                        and existing_rec is not None
                        and eng.tier == EngramTier.SYSTEM
                        and existing_rec.get("fingerprint") == fingerprint
                        and type(existing_tool) is tool_cls
                    ):
                        if pulse_engine is not None:
                            try:
                                existing_tool.register_pulse_trigger(pulse_engine)
                            except Exception as e:
                                logger.warning(f"Error refreshing pulse trigger for {skill_name}: {e}")
                        continue

                    if existing_tool is not None:
                        self._unload_tool_instance(skill_name, existing_tool)
                        self.tools.pop(skill_name, None)
                        self._tool_records.pop(skill_name, None)

                    try:
                        tool_instance = _instantiate_tool_for_tier(tool_cls, eng.tier, self.orchestrator)
                        facade = self._build_facade_for(eng.tier, granted_caps)
                        tool_instance.on_load(facade)
                        if pulse_engine is not None:
                            try:
                                tool_instance.register_pulse_trigger(pulse_engine)
                            except Exception as e:
                                logger.warning(f"Error registering pulse trigger for {skill_name}: {e}")
                        self.register_skill(
                            tool_instance,
                            engram_id=eid,
                            tier=eng.tier,
                            granted_capabilities=granted_caps,
                            fingerprint=fingerprint,
                        )
                        logger.info(
                            f"{'Reloaded' if is_reload else 'Loaded'} tool: {tool_instance.name} "
                            f"(engram={eid}, tier={int(eng.tier)})"
                        )
                    except Exception as exc:
                        logger.error(
                            f"Failed to instantiate/load tool '{skill_name}' from '{eid}': {exc}",
                            exc_info=True,
                        )
                        new_rejected[eid] = str(exc)

        # Unload any previously loaded tools that are now disabled, removed, or rejected
        with self._tools_lock:
            stale_names = [
                name for name in list(self.tools.keys())
                if name not in active_skill_names and name in self._tool_records
            ]
            for skill_name in stale_names:
                logger.info(f"Dynamically disabling tool: {skill_name}")
                old_tool = self.tools.pop(skill_name)
                self._tool_records.pop(skill_name, None)
                self._unload_tool_instance(skill_name, old_tool)
            self.rejected_tools = new_rejected

    def _load_tools_legacy_dir(self, *, is_reload: bool = False) -> None:
        """Legacy directory scanner used ONLY when a custom non-default skills_dir is supplied."""
        if not os.path.exists(self.skills_dir):
            if not is_reload:
                os.makedirs(self.skills_dir, exist_ok=True)
            return

        import sys

        src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)

        discovered: Dict[str, type] = {}
        try:
            for filename in sorted(os.listdir(self.skills_dir)):
                if filename.endswith(".py") and not filename.startswith("__"):
                    module_name = f"tools.{filename[:-3]}"
                    try:
                        module = importlib.import_module(module_name)
                        if is_reload:
                            importlib.reload(module)
                        for _, obj in inspect.getmembers(module):
                            if inspect.isclass(obj) and issubclass(obj, Tool) and obj is not Tool:
                                discovered[getattr(obj, "name", "BaseSkill")] = obj
                    except Exception as e:
                        logger.error(f"Failed to load tool module {module_name}: {e}", exc_info=True)
        except Exception as e:
            logger.error(f"Error scanning tools directory: {e}", exc_info=True)
            return

        pulse_engine = self._get_pulse_engine()
        with self._tools_lock:
            for skill_name, obj in discovered.items():
                is_enabled = self._is_tool_enabled_in_settings(obj)
                if is_enabled:
                    if is_reload and skill_name in self.tools:
                        old_tool = self.tools.pop(skill_name)
                        self._unload_tool_instance(skill_name, old_tool)
                    if skill_name not in self.tools:
                        inst = obj(orchestrator=self.orchestrator)
                        facade = self._build_facade_for(EngramTier.SYSTEM, getattr(obj, "required_capabilities", ()))
                        inst.on_load(facade)
                        if pulse_engine is not None:
                            inst.register_pulse_trigger(pulse_engine)
                        self.register_skill(inst)
                elif skill_name in self.tools:
                    old_tool = self.tools.pop(skill_name)
                    self._unload_tool_instance(skill_name, old_tool)

    def load_skills(self):
        """Discovers and loads Pillar 2 tools for this agent."""
        if self._use_engram_discovery:
            self._load_tools_via_engrams(is_reload=False)
        else:
            self._load_tools_legacy_dir(is_reload=False)

    def reload_skills(self):
        """Cleanly reloads tools without `__class__` mutation (`on_unload` -> instantiate -> `on_load`)."""
        if self._use_engram_discovery:
            self._load_tools_via_engrams(is_reload=True)
        else:
            self._load_tools_legacy_dir(is_reload=True)

    def register_skill(
        self,
        tool: Tool,
        *,
        engram_id: Optional[str] = None,
        tier: EngramTier = EngramTier.SYSTEM,
        granted_capabilities: Iterable[str] = (),
        fingerprint: Optional[Tuple[Any, ...]] = None,
    ):
        with self._tools_lock:
            self.tools[tool.name] = tool
            if engram_id is not None or fingerprint is not None:
                self._tool_records[tool.name] = {
                    "engram_id": engram_id or tool.name.lower(),
                    "tier": EngramTier(tier),
                    "granted_capabilities": tuple(granted_capabilities),
                    "fingerprint": fingerprint,
                }
            Tool.register_scoped_tool(self.agent_id, tool)

    def register_pulse_triggers(self, pulse_engine: Any) -> None:
        """Invokes `tool.register_pulse_trigger(pulse_engine)` across all loaded tools."""
        if pulse_engine is None:
            return
        with self._tools_lock:
            tools_snapshot = list(self.tools.items())
        for skill_name, tool in tools_snapshot:
            if hasattr(tool, "register_pulse_trigger"):
                try:
                    tool.register_pulse_trigger(pulse_engine)
                except Exception as e:
                    logger.warning(f"Cerebrum[{self.agent_id}]: register_pulse_trigger failed for {skill_name}: {e}")

    def notify_agent_pause(self) -> None:
        """Dispatches `on_agent_pause()` across all loaded tools."""
        with self._tools_lock:
            tools_snapshot = list(self.tools.items())
        for skill_name, tool in tools_snapshot:
            if hasattr(tool, "on_agent_pause"):
                try:
                    tool.on_agent_pause()
                except Exception as e:
                    logger.warning(f"Cerebrum[{self.agent_id}]: on_agent_pause failed for {skill_name}: {e}")

    def notify_agent_resume(self) -> None:
        """Dispatches `on_agent_resume()` across all loaded tools."""
        with self._tools_lock:
            tools_snapshot = list(self.tools.items())
        for skill_name, tool in tools_snapshot:
            if hasattr(tool, "on_agent_resume"):
                try:
                    tool.on_agent_resume()
                except Exception as e:
                    logger.warning(f"Cerebrum[{self.agent_id}]: on_agent_resume failed for {skill_name}: {e}")

    def _find_tool(self, skill_name: str) -> Optional[Tool]:
        """Resolves a loaded Tool instance by exact, case-insensitive, or Tool/Skill-stripped name."""
        with self._tools_lock:
            tool = self.tools.get(skill_name)
            if tool is not None:
                return tool
            low = skill_name.lower()
            for k, v in self.tools.items():
                kl = k.lower()
                if kl == low:
                    return v
                if low.endswith("tool") and len(low) > 4 and kl == low[:-4]:
                    return v
                if low.endswith("skill") and len(low) > 5 and kl == low[:-5]:
                    return v
        return None

    def is_tool_call_sleep_exempt(self, function_name: str) -> bool:
        """Declarative sleep-cycle allowlist check replacing hardcoded prefix matching."""
        if not function_name:
            return False
        if "_" in function_name:
            skill_name, command = function_name.split("_", 1)
        else:
            skill_name, command = function_name, ""

        tool = self._find_tool(skill_name)
        if tool is None:
            return False

        # Belt-and-suspenders runtime enforcement of the Tier 2 sleep_exempt ceiling
        with self._tools_lock:
            rec = self._tool_records.get(tool.name)
        if rec is not None and rec.get("tier") == EngramTier.AGENT_PRIVATE:
            caps = set(rec.get("granted_capabilities", ())) | set(
                getattr(tool, "required_capabilities", ()) or ()
            )
            if tool.name.lower() == "speaker" or not (caps <= SLEEP_EXEMPT_ALLOWED_CAPABILITIES):
                return False

        if hasattr(tool, "is_command_sleep_exempt"):
            return bool(tool.is_command_sleep_exempt(command))
        return bool(
            getattr(tool, "sleep_exempt", False)
            or (command in getattr(tool, "sleep_exempt_commands", ()))
        )

    def get_dynamic_manual_topics(self) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
        """Collects Engram-contributed Tier 4 manual topics & aliases from loaded tools."""
        topics: Dict[str, Dict[str, Any]] = {}
        aliases: Dict[str, str] = {}
        with self._tools_lock:
            tools_snapshot = list(self.tools.values())
        for tool in tools_snapshot:
            getter = getattr(tool, "get_manual_topics", None)
            if not callable(getter):
                continue
            try:
                contributed = getter()
            except Exception as e:
                logger.warning(f"Cerebrum[{self.agent_id}]: get_manual_topics failed on {tool.name}: {e}")
                continue
            if not isinstance(contributed, dict):
                continue
            for raw_key, meta in contributed.items():
                if not isinstance(raw_key, str) or not isinstance(meta, dict):
                    continue
                norm_key = raw_key.strip().lower().replace("-", "_").replace(" ", "_")
                if not norm_key or norm_key == "index" or norm_key in MANUAL_TOPICS:
                    continue
                topics[norm_key] = dict(meta)
                for alias in meta.get("aliases", ()) or ():
                    if isinstance(alias, str) and alias.strip():
                        norm_alias = alias.strip().lower().replace("-", "_").replace(" ", "_")
                        if norm_alias and norm_alias not in MANUAL_TOPICS and norm_alias not in MANUAL_TOPIC_ALIASES:
                            aliases[norm_alias] = norm_key
        return topics, aliases

    def list_manual_topics(self, enabled_only: bool = True, include_dynamic: bool = True) -> List[str]:
        """Returns canonical manual topic keys, optionally filtered to loaded tools."""
        with self._tools_lock:
            enabled_tools = set(self.tools.keys()) if (enabled_only and self.tools) else None
        keys = [
            key for key in MANUAL_TOPICS
            if not enabled_only or is_manual_topic_enabled(key, enabled_tools)
        ]
        if include_dynamic:
            dyn_topics, _ = self.get_dynamic_manual_topics()
            keys.extend(sorted(k for k in dyn_topics if k not in keys))
        return keys

    def read_manual(self, topic: str = "") -> str:
        """Reads a detailed Agent Manual topic guide or returns the topic index (static + dynamic)."""
        with self._tools_lock:
            enabled_tools = set(self.tools.keys()) if self.tools else None
        dyn_topics, dyn_aliases = self.get_dynamic_manual_topics()
        return read_manual_topic(
            manual_dir=self.manual_dir,
            topic=topic,
            enabled_tools=enabled_tools,
            extra_topics=dyn_topics,
            extra_aliases=dyn_aliases,
        )

    def get_agent_manual(self, include_tool_entries: bool = False) -> str:
        """Generates the static-prefix-safe Agent Manual from `agent_manual.md`."""
        manual = ""
        if os.path.exists(self.manual_path):
            try:
                with open(self.manual_path, "r", encoding="utf-8") as f:
                    manual = f.read() + "\n\n"
            except Exception as e:
                logging.error(f"Error loading manual file: {e}", exc_info=True)

        with self._tools_lock:
            enabled_tools = set(self.tools.keys()) if self.tools else None
            manual = filter_manual_index_for_tools(manual, enabled_tools)
            if include_tool_entries:
                manual += "### Available Tools\n"
                for tool in self.tools.values():
                    manual += tool.get_manual_entry() + "\n"
        return manual

    def get_all_tool_declarations(self) -> list:
        """Returns all registered tool declarations formatted for provider workers."""
        tools = []
        with self._tools_lock:
            for tool in self.tools.values():
                tools.extend(tool.get_tool_declarations())
        return tools

    def execute_command(self, skill_name: str, command: str, *args, **kwargs) -> str:
        """Executes a command on a specific tool."""
        tool = self._find_tool(skill_name)
        if tool:
            return tool.execute(command, *args, **kwargs)
        return f"Error: Tool '{skill_name}' not found."

    def execute_tool_call(self, function_name: str, args: dict, call_id: str = None) -> str:
        """Routes a tool call (standard `Tool_cmd` or action-dispatched `Tool(action=...)`)."""
        is_sleep = (
            self.orchestrator is not None
            and getattr(self.orchestrator, "_is_sleep_cycle", False) is True
        )
        if is_sleep and not self.is_tool_call_sleep_exempt(function_name):
            logger.warning(
                f"Cerebrum[{self.agent_id}]: Disallowed tool '{function_name}' invoked during Sleep Cycle."
            )
            return (
                f"Action rejected: Tool '{function_name}' is disabled during Sleep Cycle (Memory Consolidation). "
                "Sleep cycles are strictly dedicated to internal reflection and memory consolidation. "
                "Use only sleep-exempt memory, trajectory, pulse, or deliberation tools, then conclude."
            )

        call_kwargs = dict(args or {})
        if "_" in function_name:
            skill_name, command = function_name.split("_", 1)
        else:
            # Support compact action-dispatched routers: ToolName(action="...")
            tool_candidate = self._find_tool(function_name)
            if tool_candidate is not None and (
                getattr(tool_candidate, "action_router", False) or "action" in call_kwargs
            ):
                skill_name = tool_candidate.name
                command = str(call_kwargs.pop("action", "") or "")
            else:
                return f"Error: Invalid tool name format {function_name}"

        try:
            tool = self._find_tool(skill_name)
            if tool and call_id and tool.is_command_async(command, args):
                call_kwargs["_call_id"] = call_id
            return self.execute_command(skill_name, command, **call_kwargs)
        except Exception as e:
            logger.exception(f"Error executing tool '{function_name}'")
            return f"Error executing '{function_name}': {type(e).__name__}: {str(e)}"

    def shutdown(self):
        """Cleanly unloads and shuts down all loaded tools."""
        logging.info("Cerebrum: Shutting down tools...")
        with self._tools_lock:
            for skill_name, tool in list(self.tools.items()):
                self._unload_tool_instance(skill_name, tool)
            self.tools.clear()
            self._tool_records.clear()
            Tool.clear_scoped_tools(self.agent_id)
