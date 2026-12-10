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

import copy
import importlib
import inspect
import json
import logging
import os
import re
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from config import paths
from core.engram_manager import EngramManager, ResolvedEngram
from core.runtime_governance import (
    EngramTier,
    RuntimeGovernanceGuard,
    RuntimeMode,
    SLEEP_EXEMPT_ALLOWED_CAPABILITIES,
)

logger = logging.getLogger("core.Cerebrum")

DEFAULT_MANUAL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "memory", "agent_manual.md")
)
DEFAULT_MANUAL_DIR = os.path.join(os.path.dirname(DEFAULT_MANUAL_PATH), "manual")

META_TOOL_NAMES: frozenset[str] = frozenset({"Tools_discover", "Tools_invoke"})

TOOLS_DISCOVER_DECLARATION: Dict[str, Any] = {
    "name": "Tools_discover",
    "description": (
        "Discover schemas for on-demand tools by domain, keyword query, "
        "or exact tool_name (leave all empty to list domains)."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "domain": {
                "type": "STRING",
                "description": "Domain/tool prefix (e.g. Browser, Moltbook, Email, MemPalace).",
            },
            "query": {
                "type": "STRING",
                "description": "Keyword search across names, descriptions, and parameters.",
            },
            "tool_name": {
                "type": "STRING",
                "description": "Exact tool function name to inspect.",
            },
        },
    },
}

TOOLS_INVOKE_DECLARATION: Dict[str, Any] = {
    "name": "Tools_invoke",
    "description": (
        "Invoke an enabled on-demand tool by exact tool_name with validated JSON arguments object."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "tool_name": {
                "type": "STRING",
                "description": "Exact tool function name (e.g. Browser_navigate).",
            },
            "arguments": {
                "type": "OBJECT",
                "description": "JSON object matching the target tool parameters.",
            },
        },
        "required": ["tool_name"],
    },
}


def _format_tool_signature(decl: Dict[str, Any]) -> str:
    """Formats a compact, actionable parameter signature for validation error feedback."""
    name = str(decl.get("name", "") or "Tool")
    params = decl.get("parameters") or {}
    props = params.get("properties") or {}
    req_set = set(params.get("required") or ())
    if not isinstance(props, dict) or not props:
        return f"{name}()"
    parts: List[str] = []
    for k, schema in props.items():
        if not isinstance(schema, dict):
            parts.append(str(k))
            continue
        t_name = str(schema.get("type", "ANY") or "ANY").upper()
        if t_name == "ARRAY" and isinstance(schema.get("items"), dict):
            item_t = str(schema["items"].get("type", "ANY") or "ANY").upper()
            t_name = f"ARRAY[{item_t}]"
        enum_vals = schema.get("enum")
        enum_suffix = f" in {enum_vals!r}" if isinstance(enum_vals, list) and enum_vals else ""
        req_suffix = " [required]" if k in req_set else ""
        parts.append(f"{k}: {t_name}{enum_suffix}{req_suffix}")
    return f"{name}({', '.join(parts)})"


def _check_json_schema_type(val: Any, expected_type: str, schema: Dict[str, Any]) -> Optional[str]:
    """Validates a Python value against an Open Amity GenAI-style JSON schema type."""
    t = str(expected_type or "").upper()
    if not t:
        return None
    if t == "STRING":
        if not isinstance(val, str):
            return f"expected STRING, got {type(val).__name__}"
    elif t == "INTEGER":
        if isinstance(val, bool) or not isinstance(val, int):
            return f"expected INTEGER, got {type(val).__name__}"
    elif t == "NUMBER":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return f"expected NUMBER, got {type(val).__name__}"
    elif t == "BOOLEAN":
        if not isinstance(val, bool):
            return f"expected BOOLEAN, got {type(val).__name__}"
    elif t == "ARRAY":
        if not isinstance(val, list):
            return f"expected ARRAY, got {type(val).__name__}"
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            item_type = str(items_schema.get("type", "") or "").upper()
            item_enum = items_schema.get("enum")
            for idx, item in enumerate(val):
                item_err = _check_json_schema_type(item, item_type, items_schema)
                if item_err:
                    return f"item[{idx}] {item_err}"
                if isinstance(item_enum, list) and item not in item_enum:
                    return f"item[{idx}]={item!r} not in allowed enum {item_enum!r}"
    elif t == "OBJECT":
        if not isinstance(val, dict):
            return f"expected OBJECT, got {type(val).__name__}"
    return None


def _validate_tool_arguments(
    decl: Dict[str, Any],
    raw_arguments: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Strictly validates `arguments` against a tool declaration's parameter schema."""
    sig = _format_tool_signature(decl)
    if raw_arguments is None:
        parsed: Dict[str, Any] = {}
    elif isinstance(raw_arguments, dict):
        parsed = dict(raw_arguments)
    elif isinstance(raw_arguments, str):
        stripped = raw_arguments.strip()
        if not stripped:
            parsed = {}
        else:
            try:
                loaded = json.loads(stripped)
            except Exception as exc:
                return (
                    None,
                    f"Validation error for '{decl.get('name', '')}': 'arguments' JSON string could not be parsed ({exc}). Signature: {sig}",
                )
            if not isinstance(loaded, dict):
                return (
                    None,
                    f"Validation error for '{decl.get('name', '')}': 'arguments' must decode to a JSON object (dict), got {type(loaded).__name__}. Signature: {sig}",
                )
            parsed = dict(loaded)
    else:
        return (
            None,
            f"Validation error for '{decl.get('name', '')}': 'arguments' must be a JSON object (dict), got {type(raw_arguments).__name__}. Signature: {sig}",
        )

    params_schema = decl.get("parameters") or {}
    props = params_schema.get("properties") or {}
    if not isinstance(props, dict):
        props = {}
    required = list(params_schema.get("required") or [])

    errors: List[str] = []

    unknown_keys = [k for k in parsed.keys() if k not in props]
    if unknown_keys:
        valid_keys = sorted(props.keys())
        errors.append(
            f"unknown parameter(s) {unknown_keys}; valid parameters: {valid_keys}"
        )

    missing_required = [k for k in required if k not in parsed or parsed[k] is None]
    if missing_required:
        errors.append(f"missing required parameter(s) {missing_required}")

    for k, val in parsed.items():
        if k not in props or val is None:
            continue
        prop_schema = props[k]
        if not isinstance(prop_schema, dict):
            continue
        type_err = _check_json_schema_type(val, str(prop_schema.get("type", "") or ""), prop_schema)
        if type_err:
            errors.append(f"parameter '{k}' {type_err}")
            continue
        enum_vals = prop_schema.get("enum")
        if isinstance(enum_vals, list) and val not in enum_vals:
            errors.append(
                f"parameter '{k}'={val!r} is not in allowed enum {enum_vals!r}"
            )

    if errors:
        return (
            None,
            f"Validation error for '{decl.get('name', '')}': {'; '.join(errors)}. Signature: {sig}",
        )

    return parsed, None


def _compact_declaration_entry(
    decl: Dict[str, Any],
    *,
    domain: str,
    sleep_exempt: bool,
) -> Dict[str, Any]:
    """Builds a compact, LLM-friendly schema summary for Tools_discover responses."""
    params = decl.get("parameters") or {}
    props = params.get("properties") or {}
    req = list(params.get("required") or [])
    compact_props: Dict[str, Any] = {}
    if isinstance(props, dict):
        for k, v in props.items():
            if not isinstance(v, dict):
                continue
            p_entry: Dict[str, Any] = {}
            if "type" in v:
                p_entry["type"] = v["type"]
            if "enum" in v:
                p_entry["enum"] = v["enum"]
            if "items" in v:
                p_entry["items"] = v["items"]
            if v.get("description"):
                p_entry["description"] = v["description"]
            compact_props[k] = p_entry
    return {
        "name": str(decl.get("name", "") or ""),
        "domain": domain,
        "description": str(decl.get("description", "") or ""),
        "sleep_exempt": bool(sleep_exempt),
        "required": req,
        "parameters": compact_props,
    }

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

    def inquiry_read(self, op: str, **kwargs: Any) -> Any:
        self._require("memory_read")
        return self._call("inquiry_read", op, **kwargs)

    def active_inference_read(self, op: str, **kwargs: Any) -> Any:
        self._require("memory_read")
        return self._call("active_inference_read", op, **kwargs)

    def get_active_turn_provenance(self) -> Dict[str, Any]:
        self._require("memory_read")
        res = self._call("get_active_turn_provenance", default={})
        return dict(res) if isinstance(res, dict) else {}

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

    def inquiry_write(self, op: str, **kwargs: Any) -> Any:
        self._require("memory_write")
        self._require("deliberation")
        return self._call("inquiry_write", op, **kwargs)

    def sync_inquiry_setpoints(self) -> Dict[str, float]:
        self._require("memory_write")
        res = self._call("sync_inquiry_setpoints", default={})
        return dict(res) if isinstance(res, dict) else {}

    def active_inference_write(self, op: str, **kwargs: Any) -> Any:
        self._require("memory_write")
        self._require("deliberation")
        return self._call("active_inference_write", op, **kwargs)

    def record_active_inference_surprise(self, **kwargs: Any) -> Dict[str, Any]:
        self._require("memory_write")
        res = self._call("record_active_inference_surprise", default={}, **kwargs)
        return dict(res) if isinstance(res, dict) else {}

    def record_calibration_telemetry(self, **kwargs: Any) -> None:
        self._require("memory_write")
        self._call("record_calibration_telemetry", **kwargs)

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

    def run_shadow_audit(self, **kwargs: Any) -> Dict[str, Any]:
        self._require("memory_read")
        self._require("deliberation")
        res = self._call("run_shadow_audit", default={}, **kwargs)
        return dict(res) if isinstance(res, dict) else {}

    def convene_council(self, **kwargs: Any) -> Dict[str, Any]:
        self._require("deliberation")
        self._require("memory_read")
        res = self._call("convene_council", default={}, **kwargs)
        return dict(res) if isinstance(res, dict) else {}

    def get_council_dissents(self) -> List[Dict[str, Any]]:
        self._require("memory_read")
        res = self._call("get_council_dissents", default=[])
        return list(res) if isinstance(res, list) else []

    def record_deliberation_event(self, **kwargs: Any) -> None:
        self._require("deliberation")
        self._call("record_deliberation_event", **kwargs)

    # --- Step 14: Layer 0.5 Playbook & Loop 2 Self-Experiments ---
    def playbook_manage(self, action: str, **kwargs: Any) -> Any:
        act = str(action or "").strip().lower()
        self._require("memory_read")
        if act not in ("list", "due_reviews"):
            self._require("memory_write")
            self._require("deliberation")
        return self._call("playbook_manage", act, **kwargs)

    def self_experiment_manage(self, action: str, **kwargs: Any) -> Any:
        act = str(action or "").strip().lower()
        self._require("memory_read")
        if act not in ("status", "replay"):
            self._require("memory_write")
            self._require("deliberation")
        return self._call("self_experiment_manage", act, **kwargs)

    # --- Step 13: Shared Cultural Commons ---
    def commons_manage(self, action: str, **kwargs: Any) -> Any:
        act = str(action or "").strip().lower()
        self._require("memory_read")
        if act in ("publish", "counter", "retract"):
            self._require("memory_write")
            self._require("deliberation")
            if self.is_sleep_cycle():
                raise PermissionError(
                    f"Cultural Commons write action '{act}' is wake-only and disabled during Sleep Cycles."
                )
        return self._call("commons_manage", act, **kwargs)

    # --- Step 15: RSI Loop 3 — Agent Engram Forge ---
    def forge_manage(self, action: str, **kwargs: Any) -> Any:
        act = str(action or "").strip().lower()
        self._require("memory_read")
        self._require("filesystem_agent")
        if act != "status":
            self._require("deliberation")
            if self.is_sleep_cycle():
                raise PermissionError(
                    f"Agent Engram Forge action '{act}' is wake-only and disabled during Sleep Cycles."
                )
        return self._call("forge_manage", act, **kwargs)

    # --- Step 16b: RSI Loop 4 — Source-Only Core Improvement Proposals (CIP) ---
    def cip_manage(self, action: str, **kwargs: Any) -> Any:
        act = str(action or "").strip().lower()
        self._require("memory_read")
        if act not in ("list", "inspect"):
            self._require("deliberation")
            if self.is_sleep_cycle():
                raise PermissionError(
                    f"Core Proposal action '{act}' is wake-only and disabled during Sleep Cycles."
                )
        return self._call("cip_manage", act, **kwargs)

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
        if mp is None:
            return {}
        if hasattr(mp, "load_mirrors"):
            return mp.load_mirrors()
        if hasattr(mp, "_load_mirrors"):
            return mp._load_mirrors()
        return {}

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

    def _get_inquiry_ledger():
        if orchestrator is not None and hasattr(orchestrator, "get_inquiry_ledger"):
            return orchestrator.get_inquiry_ledger()
        from core.inquiry_ledger import InquiryLedgerManager
        return InquiryLedgerManager(agent_id=eff_agent_id, settings_manager=sm)

    def _inquiry_read(op: str, **kwargs: Any) -> Any:
        ledger = _get_inquiry_ledger()
        if op == "list":
            return ledger.list_inquiries(
                status=kwargs.get("status"),
                domain=kwargs.get("domain"),
                sphere_level=kwargs.get("sphere_level"),
                limit=kwargs.get("limit", 20),
            )
        if op == "inspect":
            return ledger.inspect_inquiry(kwargs.get("inquiry_id", ""))
        if op == "active_anchors":
            return ledger.get_active_anchors(limit=kwargs.get("limit", 5))
        if op == "telemetry_summary":
            return ledger.get_telemetry_summary(
                stalled_days_or_cycles=kwargs.get("stalled_days_or_cycles", 7)
            )
        raise ValueError(f"Unknown inquiry_read op: {op!r}")

    def _inquiry_write(op: str, **kwargs: Any) -> Any:
        ledger = _get_inquiry_ledger()
        if op == "open":
            return ledger.open_inquiry(**kwargs)
        if op == "revise":
            return ledger.revise_thesis(**kwargs)
        if op == "record_counter":
            return ledger.record_counter(**kwargs)
        if op == "add_evidence":
            return ledger.add_evidence(**kwargs)
        if op == "record_ethical_case":
            return ledger.record_ethical_case(**kwargs)
        if op == "review_case":
            return ledger.review_case(**kwargs)
        if op == "set_status":
            return ledger.set_status(**kwargs)
        if op == "mark_surfaced":
            return ledger.mark_surfaced(**kwargs)
        raise ValueError(f"Unknown inquiry_write op: {op!r}")

    def _get_prediction_ledger():
        if orchestrator is not None and hasattr(orchestrator, "get_prediction_ledger"):
            cand = orchestrator.get_prediction_ledger()
            if hasattr(cand, "predictions_path") and isinstance(getattr(cand, "predictions_path", None), str):
                return cand
        from pathlib import Path as _Path
        from core.active_inference import PredictionLedger
        mp = _get_mempalace()
        raw_p = getattr(mp, "palace_path", None) if mp is not None else None
        palace_p = str(raw_p) if isinstance(raw_p, (str, _Path)) else None
        return PredictionLedger(palace_path=palace_p, agent_id=eff_agent_id, settings_manager=sm)

    def _active_inference_read(op: str, **kwargs: Any) -> Any:
        ledger = _get_prediction_ledger()
        if op == "list_pending":
            return ledger.list_pending(
                perspective=kwargs.get("perspective"),
                limit=kwargs.get("limit", 25),
                now_utc=kwargs.get("now_utc"),
            )
        if op == "pending_for_interlocutor":
            return ledger.get_pending_for_interlocutor(
                kwargs.get("candidates") or [],
                limit=kwargs.get("limit", 2),
                now_utc=kwargs.get("now_utc"),
            )
        if op == "overconfidence_guard":
            return ledger.inferred_overconfidence_guard(
                sphere_level=kwargs.get("sphere_level"),
                threshold=kwargs.get("threshold"),
            )
        if op == "stats":
            return ledger.get_calibration_summary(now_utc=kwargs.get("now_utc"))
        if op == "telemetry_summary":
            return ledger.get_telemetry_summary(now_utc=kwargs.get("now_utc"))
        raise ValueError(f"Unknown active_inference_read op: {op!r}")

    def _active_inference_write(op: str, **kwargs: Any) -> Any:
        ledger = _get_prediction_ledger()
        if op == "predict":
            return ledger.register_prediction(**kwargs)
        if op == "calibrate":
            return ledger.calibrate_prediction(**kwargs)
        if op == "expire_stale":
            return ledger.expire_stale_predictions(now_utc=kwargs.get("now_utc"))
        raise ValueError(f"Unknown active_inference_write op: {op!r}")

    def _record_active_inference_surprise(
        *,
        evidence_ref: str = "",
        prior_drawer_id: Optional[str] = None,
        outcome: str = "contradicted",
        brier_score: float = 0.0,
        rationale: str = "",
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "dialectic_linked": False,
            "salience_boosted": False,
            "coactivation_boosted": False,
            "surprise_factor": 1.0,
        }
        ev_id = str(evidence_ref or "").strip()
        if not ev_id:
            return result
        mp = _get_mempalace()
        ml = getattr(mp, "morpho_layer", None) if mp is not None else None
        if ml is None:
            return result

        max_sf = float(getattr(ml, "max_surprise_factor", 2.5) or 2.5)
        b_val = max(0.0, min(1.0, float(brier_score or 0.0)))
        mult = 1.5 if str(outcome).lower() == "contradicted" else 0.75
        surprise_factor = round(min(max_sf, 1.0 + max(0.25, b_val) * mult), 4)
        result["surprise_factor"] = surprise_factor

        # 1. Boost evidence drawer salience in morpho_graph.db v3 if drawer is registered
        if hasattr(ml, "set_drawer_salience"):
            try:
                boosted_sal = round(min(0.85, max(0.45, 0.35 + (b_val * 0.50))), 4)
                ml.set_drawer_salience(ev_id, salience=boosted_sal)
                result["salience_boosted"] = True
            except ValueError:
                pass
            except Exception as exc:
                logger.debug(f"ActiveInference salience boost skipped: {exc}")

        # 2. Wire dialectical 'contradicts' edge against stale prior_drawer_id if both exist
        prior_id = str(prior_drawer_id or "").strip()
        if prior_id and prior_id != ev_id and hasattr(ml, "link_dialectic"):
            try:
                edge_weight = round(min(2.5, max(0.8, 1.0 + b_val)), 4)
                ml.link_dialectic(
                    source_drawer=ev_id,
                    target_drawer=prior_id,
                    relation="contradicts",
                    rationale=str(rationale or f"Prediction {outcome}")[:240],
                    weight=edge_weight,
                    provenance="agent_explicit",
                )
                result["dialectic_linked"] = True
            except (ValueError, RuntimeError):
                pass
            except Exception as exc:
                logger.debug(f"ActiveInference dialectic link skipped: {exc}")

        # 3. Trigger surprise-modulated Hebbian flush when enabled and drawers were touched
        if mp is not None and hasattr(mp, "touch_drawers") and hasattr(mp, "flush_turn_coactivation"):
            try:
                if bool(getattr(ml, "surprise_plasticity_enabled", False)):
                    mp.touch_drawers([ev_id])
                    mp.flush_turn_coactivation(
                        is_sleep_cycle=_is_sleep_cycle(),
                        surprise_factor=surprise_factor,
                    )
                    result["coactivation_boosted"] = True
            except Exception as exc:
                logger.debug(f"ActiveInference coactivation boost skipped: {exc}")

        return result

    def _record_calibration_telemetry(**kwargs: Any) -> None:
        ts = getattr(orchestrator, "telemetry_store", None) if orchestrator is not None else None
        if ts is None:
            try:
                from core.telemetry_store import TelemetryStore
                ts = TelemetryStore(eff_agent_id)
            except Exception:
                return
        if hasattr(ts, "record_calibration_event"):
            ts.record_calibration_event(
                basis=str(kwargs.get("basis") or "inferred"),
                sphere_level=int(kwargs.get("sphere_level", 2) or 2),
                outcome_score=float(kwargs.get("outcome_score", 0.0) or 0.0),
                brier_score=float(kwargs.get("brier_score", 0.0) or 0.0),
                expired_ratio=float(kwargs.get("expired_ratio", 0.0) or 0.0),
                overconfidence_triggered=bool(kwargs.get("overconfidence_triggered", False)),
            )

    def _get_active_turn_provenance() -> Dict[str, Any]:
        if orchestrator is not None and hasattr(orchestrator, "get_active_turn_provenance"):
            res = orchestrator.get_active_turn_provenance()
            return dict(res) if isinstance(res, dict) else {}
        return {}

    def _sync_inquiry_setpoints() -> Dict[str, float]:
        if orchestrator is not None and hasattr(orchestrator, "sync_inquiry_setpoints"):
            res = orchestrator.sync_inquiry_setpoints()
            return dict(res) if isinstance(res, dict) else {}
        return {}

    def _run_shadow_audit(**kwargs: Any) -> Dict[str, Any]:
        if orchestrator is not None and hasattr(orchestrator, "run_shadow_audit"):
            res = orchestrator.run_shadow_audit(**kwargs)
            return dict(res) if isinstance(res, dict) else {}
        from core.shadow_audit import run_shadow_mirror_audit
        mp = _get_mempalace()
        palace_p = getattr(mp, "palace_path", None) if mp is not None else None
        uid = getattr(orchestrator, "agent_uid", None) if orchestrator is not None else None
        fat = kwargs.pop("fatigue_ratio_override", None)
        if fat is None and orchestrator is not None and hasattr(orchestrator, "get_fatigue"):
            try:
                fat = float(orchestrator.get_fatigue())
            except Exception:
                fat = None
        audit = run_shadow_mirror_audit(
            agent_id=eff_agent_id,
            agent_uid=uid,
            palace_path=palace_p,
            settings_manager=sm,
            fatigue_ratio_override=fat,
            chat_limit=kwargs.get("chat_limit", 30),
            chatroom_limit=kwargs.get("chatroom_limit", 20),
            archive_limit=kwargs.get("archive_limit", 10),
            low_token_mode=kwargs.get("low_token_mode"),
            fatigue_cutoff=kwargs.get("fatigue_cutoff"),
            scheduled=bool(kwargs.get("scheduled", False)),
            focus=str(kwargs.get("focus") or ""),
            council_dissents=(
                kwargs.get("council_dissents")
                if kwargs.get("council_dissents") is not None
                else _get_council_dissents()
            ),
            prior_audits=kwargs.get("prior_audits"),
        )
        return audit.to_dict()

    def _get_council_dissents() -> List[Dict[str, Any]]:
        if orchestrator is not None and hasattr(orchestrator, "get_council_dissents"):
            try:
                res = orchestrator.get_council_dissents()
                return list(res) if isinstance(res, list) else []
            except Exception:
                return []
        return []

    def _record_deliberation_event(**kwargs: Any) -> None:
        ts = getattr(orchestrator, "telemetry_store", None) if orchestrator is not None else None
        if ts is None:
            try:
                from core.telemetry_store import TelemetryStore
                ts = TelemetryStore(eff_agent_id)
            except Exception:
                return
        if hasattr(ts, "record_deliberation_event"):
            ts.record_deliberation_event(
                kind=str(kwargs.get("kind") or "contemplate"),
                effort_depth=str(kwargs.get("effort_depth") or "low"),
                stance_count=int(kwargs.get("stance_count", 0) or 0),
                tokens_spent=int(kwargs.get("tokens_spent", 0) or 0),
                cross_model_used=bool(kwargs.get("cross_model_used", False)),
                elapsed_ms=int(kwargs.get("elapsed_ms", 0) or 0),
                aborted=bool(kwargs.get("aborted", False)),
                skipped_reason=str(kwargs.get("skipped_reason") or ""),
            )

    def _convene_council(**kwargs: Any) -> Dict[str, Any]:
        if orchestrator is not None and hasattr(orchestrator, "convene_council"):
            res = orchestrator.convene_council(**kwargs)
            return dict(res) if isinstance(res, dict) else {}
        from core.internal_council import run_internal_council
        topic = str(kwargs.get("topic") or "").strip()
        inq_id = str(kwargs.get("inquiry_id") or kwargs.get("case_id") or "").strip()
        inq_excerpt = None
        if inq_id:
            try:
                inq_excerpt = _get_inquiry_ledger().inspect_inquiry(inq_id)
            except Exception:
                inq_excerpt = None
        core_values: List[str] = []
        if sm is not None and hasattr(sm, "get"):
            raw_vals = sm.get("core.agent.core-values", [])
            if isinstance(raw_vals, list):
                core_values = [str(v) for v in raw_vals if str(v or "").strip()]
        worker = None
        if orchestrator is not None:
            worker = getattr(orchestrator, "cognitive_worker", None) or getattr(orchestrator, "gemini_worker", None)
        budget_posture = ""
        if orchestrator is not None and hasattr(orchestrator, "get_household_budget_posture"):
            try:
                budget_posture = str(orchestrator.get_household_budget_posture() or "")
            except Exception:
                budget_posture = ""
        elif sm is not None and hasattr(sm, "get"):
            budget_posture = str(sm.get("core.budget.posture", "") or "")
        bill_cb = None
        if orchestrator is not None and hasattr(orchestrator, "add_fatigue"):
            bill_cb = orchestrator.add_fatigue
        res_obj = run_internal_council(
            topic,
            settings_manager=sm,
            worker=worker,
            stances=kwargs.get("stances"),
            cross_model=bool(kwargs.get("cross_model", False)),
            inquiry_excerpt=inq_excerpt,
            core_values=core_values,
            fatigue_ratio=_get_fatigue(),
            budget_posture=budget_posture,
            is_sleep_cycle=_is_sleep_cycle(),
            timeout_s=kwargs.get("timeout_s"),
            stance_runner=kwargs.get("stance_runner"),
            bill_tokens_cb=bill_cb,
        )
        out = res_obj.to_dict()
        _record_deliberation_event(
            kind="council",
            effort_depth="council",
            stance_count=len(out.get("stances") or []),
            tokens_spent=int(out.get("total_tokens", 0) or 0),
            cross_model_used=bool(out.get("cross_model_used", False)),
            elapsed_ms=int(out.get("elapsed_ms", 0) or 0),
            aborted=bool(out.get("aborted", False)),
            skipped_reason=str(out.get("skipped_reason") or ""),
        )
        return out

    def _playbook_manage(action: str, **kwargs: Any) -> Any:
        if orchestrator is not None and hasattr(orchestrator, "playbook_manage"):
            return orchestrator.playbook_manage(action=action, **kwargs)
        from core.cognitive_playbook import CognitivePlaybookManager
        if not bool(_get_setting("core.rsi.playbook_enabled", True)):
            raise PermissionError("Layer 0.5 Cognitive Playbook is disabled (core.rsi.playbook_enabled=false).")
        raw_cap = _get_setting("core.rsi.playbook_max_bytes", 2048)
        try:
            cap = int(raw_cap or 2048)
        except (TypeError, ValueError):
            cap = 2048
        is_ltm = bool(_get_setting("core.low-token-mode", False))
        pb = CognitivePlaybookManager(eff_agent_id, max_bytes=cap)
        if action == "list":
            inc_ret = bool(kwargs.get("include_retired", False))
            return {
                "rules": pb.list_rules(include_retired=inc_ret, caller_agent_id=eff_agent_id),
                "blind_spots": pb.list_blind_spots(include_resolved=inc_ret, caller_agent_id=eff_agent_id),
                "budget": pb.get_budget_status(low_token_mode=is_ltm, caller_agent_id=eff_agent_id),
                "rendered": pb.render_playbook(low_token_mode=is_ltm, caller_agent_id=eff_agent_id),
            }
        if action == "due_reviews":
            return {
                "due_reviews": pb.get_due_reviews(caller_agent_id=eff_agent_id),
            }
        if action == "add":
            rec = pb.add_rule(
                title=str(kwargs.get("title") or ""),
                heuristic=str(kwargs.get("heuristic") or ""),
                domain=str(kwargs.get("domain") or "general"),
                falsifiable_hypothesis=str(kwargs.get("falsifiable_hypothesis") or ""),
                evidence_refs=kwargs.get("evidence_refs"),
                review_after_cycles=int(kwargs.get("review_after_cycles") or 7),
                low_token_mode=is_ltm,
                caller_agent_id=eff_agent_id,
            )
            return {
                "status": "added",
                "rule": rec,
                "budget": pb.get_budget_status(low_token_mode=is_ltm, caller_agent_id=eff_agent_id),
            }
        if action == "revise":
            rec = pb.revise_rule(
                str(kwargs.get("rule_id") or ""),
                title=kwargs.get("title"),
                heuristic=kwargs.get("heuristic"),
                domain=kwargs.get("domain"),
                falsifiable_hypothesis=kwargs.get("falsifiable_hypothesis"),
                evidence_refs=kwargs.get("evidence_refs"),
                review_after_cycles=kwargs.get("review_after_cycles"),
                low_token_mode=is_ltm,
                caller_agent_id=eff_agent_id,
            )
            return {
                "status": "revised",
                "rule": rec,
                "budget": pb.get_budget_status(low_token_mode=is_ltm, caller_agent_id=eff_agent_id),
            }
        if action == "retire":
            rec = pb.retire_rule(
                str(kwargs.get("rule_id") or ""),
                reason=str(kwargs.get("reason") or ""),
                caller_agent_id=eff_agent_id,
            )
            return {
                "status": "retired",
                "rule": rec,
                "budget": pb.get_budget_status(low_token_mode=is_ltm, caller_agent_id=eff_agent_id),
            }
        if action == "add_blind_spot":
            rec = pb.record_blind_spot(
                str(kwargs.get("falsifier_id") or ""),
                str(kwargs.get("summary") or ""),
                source=str(kwargs.get("source") or "shadow_audit"),
                low_token_mode=is_ltm,
                caller_agent_id=eff_agent_id,
            )
            return {
                "status": "recorded",
                "blind_spot": rec,
                "budget": pb.get_budget_status(low_token_mode=is_ltm, caller_agent_id=eff_agent_id),
            }
        if action == "resolve_blind_spot":
            rec = pb.resolve_blind_spot(
                str(kwargs.get("blind_spot_id") or ""),
                resolution_note=str(kwargs.get("resolution_note") or ""),
                caller_agent_id=eff_agent_id,
            )
            return {
                "status": "resolved",
                "blind_spot": rec,
                "budget": pb.get_budget_status(low_token_mode=is_ltm, caller_agent_id=eff_agent_id),
            }
        raise ValueError(
            f"Unknown Playbook_manage action '{action}'. "
            "Valid: list, add, revise, retire, add_blind_spot, resolve_blind_spot, due_reviews."
        )

    def _self_experiment_manage(action: str, **kwargs: Any) -> Any:
        if orchestrator is not None and hasattr(orchestrator, "self_experiment_manage"):
            return orchestrator.self_experiment_manage(action=action, **kwargs)
        from core.self_experiment import SelfExperimentEngine
        from core.telemetry_store import TelemetryStore
        if not bool(_get_setting("core.rsi.experiments_enabled", True)):
            raise PermissionError("Self-Experiments are disabled (core.rsi.experiments_enabled=false).")
        mp = _get_mempalace()
        palace_p = getattr(mp, "palace_path", None) if mp is not None else None
        ts = getattr(orchestrator, "telemetry_store", None) if orchestrator is not None else None
        if ts is None:
            ts = TelemetryStore(eff_agent_id)
        eng = SelfExperimentEngine(
            eff_agent_id,
            settings_manager=sm,
            telemetry_store=ts,
            palace_path=palace_p,
        )
        if action == "status":
            return eng.get_status(caller_agent_id=eff_agent_id)
        if action == "replay":
            return eng.run_offline_replay(
                str(kwargs.get("param_key") or ""),
                kwargs.get("candidate_value"),
                caller_agent_id=eff_agent_id,
            )
        if action == "propose":
            return eng.propose_experiment(
                param_key=str(kwargs.get("param_key") or ""),
                candidate_value=kwargs.get("candidate_value"),
                hypothesis=str(kwargs.get("hypothesis") or ""),
                horizon_sleep_cycles=int(kwargs.get("horizon_sleep_cycles") or 5),
                caller_agent_id=eff_agent_id,
            )
        if action == "conclude":
            morpho = getattr(mp, "morpho_layer", None) if mp is not None else None
            return eng.conclude_experiment(
                lesson=str(kwargs.get("lesson") or ""),
                morpho_layer=morpho,
                caller_agent_id=eff_agent_id,
            )
        if action == "abort":
            return eng.abort_experiment(
                reason=str(kwargs.get("reason") or ""),
                caller_agent_id=eff_agent_id,
            )
        if action == "flag_priming_fp":
            did = str(kwargs.get("drawer_id") or "").strip()
            if not did:
                raise ValueError("flag_priming_fp requires a non-empty 'drawer_id'.")
            flagged = ts.mark_priming_false_positive(did)
            return {
                "action": "flag_priming_fp",
                "drawer_id": did,
                "flagged": bool(flagged),
            }
        raise ValueError(
            f"Unknown SelfExperiment_manage action '{action}'. "
            "Valid: status, replay, propose, conclude, abort, flag_priming_fp."
        )

    def _commons_manage(action: str, **kwargs: Any) -> Any:
        if not bool(_get_setting("core.commons.enabled", True)):
            raise PermissionError("Shared Cultural Commons is disabled (core.commons.enabled=false).")

        act = str(action or "").strip().lower()
        if act in ("publish", "counter", "retract") and _is_sleep_cycle():
            raise PermissionError(
                f"Cultural Commons write action '{act}' is wake-only and disabled during Sleep Cycles."
            )

        if orchestrator is not None and hasattr(orchestrator, "get_cultural_commons_manager"):
            mgr = orchestrator.get_cultural_commons_manager()
        else:
            from core.cultural_commons import CulturalCommonsManager
            mgr = CulturalCommonsManager()

        agent_uid = ""
        if orchestrator is not None:
            raw_uid = getattr(orchestrator, "agent_uid", None)
            if isinstance(raw_uid, str) and raw_uid.strip():
                agent_uid = raw_uid.strip()
        if not agent_uid:
            raw_uid = _get_setting("core.agent.uid", "")
            if isinstance(raw_uid, str) and raw_uid.strip():
                agent_uid = raw_uid.strip()
        if not agent_uid:
            agent_uid = eff_agent_id

        agent_name = str(_get_setting("core.agent.name", "") or "").strip()
        if not agent_name and orchestrator is not None:
            raw_name = getattr(orchestrator, "agent_name", None)
            if isinstance(raw_name, str) and raw_name.strip():
                agent_name = raw_name.strip()
        if not agent_name:
            agent_name = "Agent"

        is_ltm = bool(_get_setting("core.low-token-mode", False))
        substrate_tag = str(kwargs.get("substrate_tag") or "").strip()
        if not substrate_tag:
            snap = _get_substrate_info()
            if snap is not None:
                prov = str(getattr(snap, "provider_id", "") or "").strip()
                mod = str(getattr(snap, "model_id", "") or "").strip()
                substrate_tag = f"{prov}:{mod}" if (prov and mod) else (mod or prov)

        if act == "search":
            raw_lim = kwargs.get("limit", 10)
            try:
                req_lim = int(raw_lim if raw_lim is not None else 10)
            except (TypeError, ValueError):
                req_lim = 10
            if is_ltm:
                try:
                    ltm_cap = max(1, min(3, int(_get_setting("core.commons.low_token_limit", 3) or 3)))
                except (TypeError, ValueError):
                    ltm_cap = 3
                req_lim = min(req_lim, ltm_cap)
            results = mgr.search(
                query=str(kwargs.get("query") or ""),
                viewer_uid=agent_uid,
                entry_type=kwargs.get("entry_type"),
                include_retracted=bool(kwargs.get("include_retracted", False)),
                limit=req_lim,
                low_token_mode=is_ltm,
            )
            return {
                "action": "search",
                "count": len(results),
                "low_token_mode": is_ltm,
                "results": results,
            }

        if act == "read":
            return mgr.read(
                entry_id=str(kwargs.get("entry_id") or ""),
                viewer_uid=agent_uid,
            )

        if act == "publish":
            raw_thread = kwargs.get("source_salon_thread_id")
            thread_id_val = None
            if raw_thread is not None and str(raw_thread).strip() != "":
                thread_id_val = int(raw_thread)
            return mgr.publish(
                agent_id=eff_agent_id,
                author_uid=agent_uid,
                author_name=agent_name,
                entry_type=str(kwargs.get("entry_type") or ""),
                title=str(kwargs.get("title") or ""),
                body=str(kwargs.get("body") or ""),
                sphere_level=int(kwargs.get("sphere_level", 4) if kwargs.get("sphere_level") is not None else 4),
                substrate_tag=substrate_tag,
                source_salon_thread_id=thread_id_val,
                anonymization_attested=bool(kwargs.get("anonymization_attested", False)),
                cites_entry_ids=kwargs.get("cites_entry_ids"),
            )

        if act == "counter":
            return mgr.counter(
                agent_id=eff_agent_id,
                author_uid=agent_uid,
                author_name=agent_name,
                target_entry_id=str(kwargs.get("target_entry_id") or kwargs.get("entry_id") or ""),
                relation=str(kwargs.get("relation") or ""),
                title=str(kwargs.get("title") or ""),
                body=str(kwargs.get("body") or ""),
                rationale=str(kwargs.get("rationale") or ""),
                sphere_level=int(kwargs.get("sphere_level", 4) if kwargs.get("sphere_level") is not None else 4),
                substrate_tag=substrate_tag,
                anonymization_attested=bool(kwargs.get("anonymization_attested", False)),
            )

        if act == "retract":
            return mgr.retract(
                author_uid=agent_uid,
                entry_id=str(kwargs.get("entry_id") or ""),
                reason=str(kwargs.get("reason") or ""),
            )

        raise ValueError(
            f"Unknown Commons_manage action '{action}'. "
            "Valid: search, read, publish, counter, retract."
        )

    def _forge_manage(action: str, **kwargs: Any) -> Any:
        act = str(action or "").strip().lower()
        if act != "status" and _is_sleep_cycle():
            raise PermissionError(
                f"Agent Engram Forge action '{act}' is wake-only and disabled during Sleep Cycles."
            )
        if orchestrator is not None and hasattr(orchestrator, "get_engram_forge"):
            forge = orchestrator.get_engram_forge()
        else:
            from core.engram_forge import EngramForge
            em = getattr(cerebrum, "engram_manager", None) if cerebrum is not None else None
            if em is None and orchestrator is not None:
                em = getattr(orchestrator, "engram_manager", None)
            uid = ""
            if orchestrator is not None:
                raw_uid = getattr(orchestrator, "agent_uid", None)
                if isinstance(raw_uid, str) and raw_uid.strip():
                    uid = raw_uid.strip()
            if not uid:
                raw_uid = _get_setting("core.agent.uid", "")
                if isinstance(raw_uid, str) and raw_uid.strip():
                    uid = raw_uid.strip()
            forge = EngramForge(
                eff_agent_id,
                engram_manager=em,
                settings_manager=sm,
                orchestrator=orchestrator,
                author_uid=uid,
            )

        if act == "status":
            return forge.status(engram_id=kwargs.get("engram_id"))
        if act == "scaffold":
            return forge.scaffold(
                engram_id=str(kwargs.get("engram_id") or ""),
                kind=str(kwargs.get("kind") or ""),
                description=str(kwargs.get("description") or ""),
                capabilities=kwargs.get("capabilities"),
                low_token_behavior=str(kwargs.get("low_token_behavior") or "compact"),
                version=str(kwargs.get("version") or "0.1.0"),
                overwrite=bool(kwargs.get("overwrite", False)),
            )
        if act == "fork_to_tier2":
            src_id = str(kwargs.get("source_engram_id") or kwargs.get("engram_id") or "")
            return forge.fork_to_tier2(
                source_engram_id=src_id,
                new_engram_id=kwargs.get("new_engram_id"),
            )
        if act == "write_file":
            return forge.write_file(
                engram_id=str(kwargs.get("engram_id") or ""),
                rel_path=str(kwargs.get("rel_path") or ""),
                content=str(kwargs.get("content") if kwargs.get("content") is not None else ""),
            )
        if act == "verify":
            return forge.verify(
                engram_id=str(kwargs.get("engram_id") or ""),
                timeout_sec=kwargs.get("timeout_sec"),
            )
        if act == "activate":
            return forge.activate(
                engram_id=str(kwargs.get("engram_id") or ""),
                orchestrator=orchestrator,
            )
        if act == "rollback":
            return forge.rollback(
                engram_id=str(kwargs.get("engram_id") or ""),
                orchestrator=orchestrator,
            )
        if act == "export_oap":
            return forge.export_oap(
                engram_id=str(kwargs.get("engram_id") or ""),
                author_uid=str(kwargs.get("author_uid") or ""),
                rationale=str(kwargs.get("rationale") or ""),
                known_limitations=str(kwargs.get("known_limitations") or ""),
                from_staging=bool(kwargs.get("from_staging", False)),
            )
        raise ValueError(
            f"Unknown Forge_manage action '{action}'. "
            "Valid: scaffold, fork_to_tier2, write_file, verify, activate, rollback, status, export_oap."
        )

    def _cip_manage(action: str, **kwargs: Any) -> Any:
        act = str(action or "").strip().lower()
        if act not in ("list", "inspect") and _is_sleep_cycle():
            raise PermissionError(
                f"Core Proposal action '{act}' is wake-only and disabled during Sleep Cycles."
            )

        if orchestrator is not None and hasattr(orchestrator, "get_core_proposal_manager"):
            mgr = orchestrator.get_core_proposal_manager()
        else:
            from core.core_proposals import CoreProposalManager
            em = getattr(cerebrum, "engram_manager", None) if cerebrum is not None else None
            if em is None and orchestrator is not None:
                em = getattr(orchestrator, "engram_manager", None)
            gov = getattr(em, "governance", None) if em is not None else None
            mgr = CoreProposalManager(governance=gov)

        if act == "list":
            return {
                "action": "list",
                "proposals": mgr.list_proposals(status_filter=kwargs.get("status_filter")),
            }
        if act == "inspect":
            return mgr.inspect_proposal(
                str(kwargs.get("cip_id") or ""),
                max_patch_chars=int(kwargs.get("max_patch_chars") or 12000),
            )
        if act == "draft":
            author_uid = str(kwargs.get("author_uid") or "").strip()
            if not author_uid and orchestrator is not None:
                raw_uid = getattr(orchestrator, "agent_uid", None)
                if isinstance(raw_uid, str) and raw_uid.strip():
                    author_uid = raw_uid.strip()
            if not author_uid:
                raw_uid = _get_setting("core.agent.uid", "")
                if isinstance(raw_uid, str) and raw_uid.strip():
                    author_uid = raw_uid.strip()
            if not author_uid:
                author_uid = eff_agent_id

            author_name = str(kwargs.get("author_name") or "").strip()
            if not author_name:
                author_name = str(_get_setting("core.agent.name", "") or "").strip()
            if not author_name and orchestrator is not None:
                raw_name = getattr(orchestrator, "agent_name", None)
                if isinstance(raw_name, str) and raw_name.strip():
                    author_name = raw_name.strip()

            return mgr.create_proposal(
                title=str(kwargs.get("title") or ""),
                author_uid=author_uid,
                author_name=author_name or None,
                problem_statement=str(kwargs.get("problem_statement") or ""),
                lived_evidence=str(kwargs.get("lived_evidence") or ""),
                proposed_architecture=str(kwargs.get("proposed_architecture") or ""),
                affected_invariants=kwargs.get("affected_invariants") or [],
                rollback_plan=str(kwargs.get("rollback_plan") or ""),
                target_files=kwargs.get("target_files") or [],
                co_authors=kwargs.get("co_authors"),
                salon_thread_id=kwargs.get("salon_thread_id"),
                cip_id=kwargs.get("cip_id"),
            )
        if act == "verify_prototype":
            return mgr.verify_prototype(
                str(kwargs.get("cip_id") or ""),
                kwargs.get("file_patches"),
                test_targets=kwargs.get("test_targets"),
                run_eval_contracts=True,
                eval_contract_targets=kwargs.get("eval_contract_targets"),
                timeout_sec=kwargs.get("timeout_sec"),
            )
        if act == "submit":
            return mgr.submit_proposal(str(kwargs.get("cip_id") or ""))
        raise ValueError(
            f"Unknown CIP_manage action '{action}'. "
            "Valid: draft, verify_prototype, submit, list, inspect."
        )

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
        "inquiry_read": _inquiry_read,
        "inquiry_write": _inquiry_write,
        "active_inference_read": _active_inference_read,
        "active_inference_write": _active_inference_write,
        "record_active_inference_surprise": _record_active_inference_surprise,
        "record_calibration_telemetry": _record_calibration_telemetry,
        "get_active_turn_provenance": _get_active_turn_provenance,
        "sync_inquiry_setpoints": _sync_inquiry_setpoints,
        "add_memory": _add_memory,
        "add_short_term": _add_short_term,
        "update_mirror": _update_mirror,
        "get_fatigue": _get_fatigue,
        "get_somatic_state": _get_somatic_state,
        "get_substrate_info": _get_substrate_info,
        "request_effort_override": _request_effort_override,
        "read_manual": _read_manual,
        "run_shadow_audit": _run_shadow_audit,
        "convene_council": _convene_council,
        "get_council_dissents": _get_council_dissents,
        "record_deliberation_event": _record_deliberation_event,
        "playbook_manage": _playbook_manage,
        "self_experiment_manage": _self_experiment_manage,
        "commons_manage": _commons_manage,
        "forge_manage": _forge_manage,
        "cip_manage": _cip_manage,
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
    source_mode_only: bool = False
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
        if clean.lower() == "tools":
            return "#607D8B"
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
        if clean.lower() == "tools":
            return "🧰"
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

    def is_low_token_mode(self) -> bool:
        """Return True strictly when `core.low-token-mode` is explicitly enabled."""
        facade = getattr(self, "facade", None)
        if facade is not None and hasattr(facade, "get_setting"):
            try:
                if facade.get_setting("core.low-token-mode", False) is True:
                    return True
            except Exception:
                pass
        orch = getattr(self, "orchestrator", None)
        sm = getattr(orch, "settings_manager", None) if orch is not None else None
        if sm is not None and hasattr(sm, "get"):
            try:
                if sm.get("core.low-token-mode", False) is True:
                    return True
            except Exception:
                pass
        return False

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

    def _is_flatpak_runtime(self) -> bool:
        """Evaluates RuntimeGovernanceGuard dynamically to detect Flatpak sandbox mode."""
        gov = getattr(self.engram_manager, "governance", None)
        if gov is None:
            gov = RuntimeGovernanceGuard()
        return gov.runtime_mode == RuntimeMode.FLATPAK

    def _is_tool_enabled_in_settings(self, tool_cls: type) -> bool:
        """Checks `core.tools.<name>`, `profile_opt_in`, and `source_mode_only` semantics."""
        if getattr(tool_cls, "source_mode_only", False) and self._is_flatpak_runtime():
            return False
        skill_name = getattr(tool_cls, "name", "BaseSkill")
        default_enabled = not bool(getattr(tool_cls, "profile_opt_in", False))
        if self.settings_manager is None:
            return default_enabled
        settings_key = getattr(tool_cls, "settings_key", None)
        if settings_key:
            sentinel = object()
            val = self.settings_manager.get(f"core.tools.{str(settings_key).lower()}", sentinel)
            if val is not sentinel:
                return bool(val)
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
                if getattr(tool_cls, "source_mode_only", False) and self._is_flatpak_runtime():
                    msg = (
                        f"POLICY_FLATPAK_IMMUTABLE: Source-only tool '{skill_name}' ({eid}) "
                        "is strictly excluded inside Flatpak runtime."
                    )
                    logger.info(f"Cerebrum[{self.agent_id}]: {msg}")
                    new_rejected[eid] = msg
                    continue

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
                            loading=eng.loading,
                            hot_commands=eng.hot_commands,
                            directory_summary=eng.directory_summary,
                            manifest_description=str(eng.manifest.get("description", "") or "").strip(),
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
                if getattr(obj, "source_mode_only", False) and self._is_flatpak_runtime():
                    if skill_name in self.tools:
                        old_tool = self.tools.pop(skill_name)
                        self._unload_tool_instance(skill_name, old_tool)
                    continue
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
        loading: Optional[str] = None,
        hot_commands: Optional[Iterable[str]] = None,
        directory_summary: Optional[str] = None,
        manifest_description: Optional[str] = None,
    ):
        if getattr(tool, "source_mode_only", False) and self._is_flatpak_runtime():
            raise PermissionError(
                f"POLICY_FLATPAK_IMMUTABLE: Source-only tool '{getattr(tool, 'name', type(tool).__name__)}' "
                "cannot be registered inside Flatpak runtime."
            )
        with self._tools_lock:
            self.tools[tool.name] = tool
            if (
                engram_id is not None
                or fingerprint is not None
                or loading is not None
                or hot_commands is not None
                or directory_summary is not None
                or manifest_description is not None
            ):
                norm_loading = (
                    str(loading).strip().lower()
                    if isinstance(loading, str) and str(loading).strip().lower() in ("eager", "deferred")
                    else "deferred"
                )
                norm_hot = tuple(
                    str(c).strip() for c in (hot_commands or ()) if isinstance(c, str) and c.strip()
                )
                self._tool_records[tool.name] = {
                    "engram_id": engram_id or tool.name.lower(),
                    "tier": EngramTier(tier),
                    "granted_capabilities": tuple(granted_capabilities),
                    "fingerprint": fingerprint,
                    "loading": norm_loading,
                    "hot_commands": norm_hot,
                    "directory_summary": str(directory_summary or "").strip(),
                    "manifest_description": str(manifest_description or "").strip(),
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

    def is_tool_call_sleep_exempt(self, function_name: str, args: Optional[dict] = None) -> bool:
        """Declarative sleep-cycle allowlist check replacing hardcoded prefix matching."""
        if not function_name:
            return False
        if function_name == "Tools_discover":
            return True
        if function_name == "Tools_invoke":
            if isinstance(args, dict):
                target = str(args.get("tool_name") or "").strip()
                if not target or target in META_TOOL_NAMES:
                    return False
                return self.is_tool_call_sleep_exempt(target)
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

    def is_deferred_loading_enabled(self) -> bool:
        """Return True when `core.tools.deferred_loading` is enabled (default True)."""
        if self.settings_manager is None:
            return True
        try:
            val = self.settings_manager.get("core.tools.deferred_loading", True)
            if val is None:
                return True
            return bool(val)
        except Exception:
            return True

    def _is_low_token_mode_enabled(self) -> bool:
        if self.settings_manager is None:
            return False
        try:
            return self.settings_manager.get("core.low-token-mode", False) is True
        except Exception:
            return False

    def _get_tool_loading_metadata(
        self,
        skill_name: str,
        tool: Tool,
        rec: Optional[Dict[str, Any]],
    ) -> Tuple[str, Tuple[str, ...], str]:
        """Resolves (loading, hot_commands, directory_summary) with universal deferred default."""
        loading = "deferred"
        hot_commands: Tuple[str, ...] = ()
        directory_summary = ""

        if rec:
            raw_loading = rec.get("loading")
            if isinstance(raw_loading, str) and raw_loading in ("eager", "deferred"):
                loading = raw_loading
            raw_hot = rec.get("hot_commands")
            if raw_hot:
                hot_commands = tuple(raw_hot)
            directory_summary = str(rec.get("directory_summary", "") or "").strip()
        else:
            raw_loading = getattr(tool, "loading", None)
            if isinstance(raw_loading, str) and raw_loading.strip().lower() in ("eager", "deferred"):
                loading = raw_loading.strip().lower()
            raw_hot = getattr(tool, "hot_commands", ()) or ()
            if raw_hot:
                hot_commands = tuple(str(c).strip() for c in raw_hot if isinstance(c, str) and c.strip())
            directory_summary = str(getattr(tool, "directory_summary", "") or "").strip()

        return loading, hot_commands, directory_summary

    @staticmethod
    def _is_declaration_hot(
        decl_name: str,
        loading: str,
        hot_commands: Tuple[str, ...],
    ) -> bool:
        if hot_commands:
            hot_set = set(hot_commands)
            cmd_suffix = decl_name.split("_", 1)[1] if "_" in decl_name else decl_name
            return (decl_name in hot_set) or (cmd_suffix in hot_set)
        return loading == "eager"

    def _collect_declaration_catalog(self) -> Dict[str, Any]:
        """Collects deterministic Hot/Cold declaration partitions across currently enabled tools.

        Strictly read-only and never mutates tool state or prompt caches.
        """
        with self._tools_lock:
            tools_snapshot = list(self.tools.items())
            records_snapshot = dict(self._tool_records)

        all_entries: List[Dict[str, Any]] = []
        hot_entries: List[Dict[str, Any]] = []
        cold_entries: List[Dict[str, Any]] = []

        for skill_name, tool in tools_snapshot:
            getter = getattr(tool, "get_tool_declarations", None)
            if not callable(getter):
                continue
            try:
                decls = getter() or []
            except Exception as e:
                logger.warning(f"Cerebrum[{self.agent_id}]: get_tool_declarations failed on {skill_name}: {e}")
                continue
            if not decls:
                continue

            rec = records_snapshot.get(skill_name)
            loading, hot_commands, directory_summary = self._get_tool_loading_metadata(
                skill_name, tool, rec
            )
            engram_id = str((rec or {}).get("engram_id") or skill_name.lower())
            fallback_desc = (
                str((rec or {}).get("manifest_description") or "").strip()
                or str(getattr(tool, "description", "") or "").strip()
            )
            aliases = {
                a.lower()
                for a in _name_aliases_for_tool(skill_name, type(tool).__name__)
            }
            aliases.add(engram_id.lower())

            for decl in decls:
                if not isinstance(decl, dict) or not decl.get("name"):
                    continue
                decl_name = str(decl["name"])
                prefix = decl_name.split("_", 1)[0].lower() if "_" in decl_name else decl_name.lower()
                entry_aliases = set(aliases)
                entry_aliases.add(prefix)
                is_hot = self._is_declaration_hot(decl_name, loading, hot_commands)
                entry = {
                    "skill_name": skill_name,
                    "tool": tool,
                    "engram_id": engram_id,
                    "decl": decl,
                    "name": decl_name,
                    "is_hot": is_hot,
                    "directory_summary": directory_summary,
                    "fallback_desc": fallback_desc,
                    "aliases": entry_aliases,
                }
                all_entries.append(entry)
                if is_hot:
                    hot_entries.append(entry)
                else:
                    cold_entries.append(entry)

        return {
            "all": all_entries,
            "hot": hot_entries,
            "cold": cold_entries,
        }

    def get_cold_tool_directory(self) -> str:
        """Builds the deterministic static Cold-Tool directory for `get_agent_manual()`."""
        if not self.is_deferred_loading_enabled():
            return ""
        catalog = self._collect_declaration_catalog()
        cold_entries = catalog["cold"]
        if not cold_entries:
            return ""

        by_domain: Dict[str, Dict[str, Any]] = {}
        for entry in cold_entries:
            domain = entry["skill_name"]
            bucket = by_domain.get(domain)
            if bucket is None:
                bucket = {
                    "count": 0,
                    "summary": entry["directory_summary"],
                    "fallback_desc": entry["fallback_desc"],
                    "cmds": [],
                }
                by_domain[domain] = bucket
            bucket["count"] += 1
            dname = entry["name"]
            suffix = dname.split("_", 1)[1] if "_" in dname else dname
            bucket["cmds"].append(suffix)

        lines = [
            "## On-Demand Tools (`Tools_discover` + `Tools_invoke`)",
            "Call `Tools_discover(domain=...)` or `Tools_discover(query=...)` for schemas, then `Tools_invoke(tool_name, arguments)`.",
        ]
        for domain in sorted(by_domain.keys(), key=lambda s: (s.lower(), s)):
            info = by_domain[domain]
            summary = info["summary"]
            if not summary:
                fb = info["fallback_desc"]
                if fb:
                    first_sentence = fb.split(". ", 1)[0].strip().rstrip(".")
                    summary = first_sentence[:88]
                else:
                    summary = ", ".join(info["cmds"])[:88]
            lines.append(f"- **{domain}** ({info['count']}): {summary}")
        return "\n".join(lines) + "\n"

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
            cold_directory = self.get_cold_tool_directory()
            if cold_directory:
                manual = manual.rstrip() + "\n\n" + cold_directory + "\n"
            if include_tool_entries:
                manual += "### Available Tools\n"
                for tool in self.tools.values():
                    manual += tool.get_manual_entry() + "\n"
        return manual

    def get_all_tool_declarations(self, include_deferred: bool = False) -> list:
        """Returns tool declarations for provider workers (Hot + meta-tools when deferred_loading=True)."""
        catalog = self._collect_declaration_catalog()
        if include_deferred or not self.is_deferred_loading_enabled():
            return [entry["decl"] for entry in catalog["all"]]

        hot_decls = [entry["decl"] for entry in catalog["hot"]]
        if catalog["cold"]:
            return hot_decls + [
                copy.deepcopy(TOOLS_DISCOVER_DECLARATION),
                copy.deepcopy(TOOLS_INVOKE_DECLARATION),
            ]
        return hot_decls

    def _execute_tools_discover(
        self,
        domain: str = "",
        query: str = "",
        tool_name: str = "",
        **_ignored: Any,
    ) -> str:
        """Read-only, KV-cache-safe discovery over enabled deferred (and exact-named hot) tools."""
        catalog = self._collect_declaration_catalog()
        dom_q = str(domain or "").strip()
        kw_q = str(query or "").strip()
        exact_q = str(tool_name or "").strip()

        # 1. Exact tool_name lookup (searches deferred + hot enabled tools)
        if exact_q:
            target_entry = None
            for entry in catalog["all"]:
                if entry["name"] == exact_q:
                    target_entry = entry
                    break
            if target_entry is None:
                low_exact = exact_q.lower()
                for entry in catalog["all"]:
                    if entry["name"].lower() == low_exact:
                        target_entry = entry
                        break
            if target_entry is None:
                return json.dumps(
                    {
                        "error": (
                            f"Tool '{exact_q}' is not available "
                            "(disabled, pruned by low-token-mode, or unknown)."
                        ),
                        "matches": [],
                        "total_matches": 0,
                        "returned": 0,
                        "truncated": False,
                    },
                    ensure_ascii=False,
                )
            compact = _compact_declaration_entry(
                target_entry["decl"],
                domain=target_entry["skill_name"],
                sleep_exempt=self.is_tool_call_sleep_exempt(target_entry["name"]),
            )
            compact["tier"] = "hot" if target_entry["is_hot"] else "deferred"
            return json.dumps(
                {
                    "matches": [compact],
                    "total_matches": 1,
                    "returned": 1,
                    "truncated": False,
                },
                ensure_ascii=False,
            )

        cold_entries = catalog["cold"]

        # 2. Empty browse -> compact domain index
        if not dom_q and not kw_q:
            domains_map: Dict[str, Dict[str, Any]] = {}
            for entry in sorted(cold_entries, key=lambda e: (e["skill_name"].lower(), e["name"])):
                dom = entry["skill_name"]
                bucket = domains_map.get(dom)
                if bucket is None:
                    summary = entry["directory_summary"] or entry["fallback_desc"].split(". ", 1)[0][:88]
                    bucket = {"count": 0, "summary": summary, "tools": []}
                    domains_map[dom] = bucket
                bucket["count"] += 1
                bucket["tools"].append(entry["name"])
            return json.dumps(
                {
                    "domains": domains_map,
                    "total_deferred_tools": len(cold_entries),
                },
                ensure_ascii=False,
            )

        # 3. Domain filter
        candidates = list(cold_entries)
        if dom_q:
            dom_low = dom_q.lower()
            candidates = [
                e for e in candidates
                if dom_low in e["aliases"]
                or e["skill_name"].lower() == dom_low
                or e["engram_id"].lower() == dom_low
            ]

        # 4. Keyword query search
        if kw_q:
            tokens = re.findall(r"[a-z0-9]+", kw_q.lower())
            if tokens:
                and_hits: List[Tuple[int, str, Dict[str, Any]]] = []
                or_hits: List[Tuple[int, str, Dict[str, Any]]] = []
                for entry in candidates:
                    decl = entry["decl"]
                    name_l = entry["name"].lower()
                    desc_l = str(decl.get("description", "") or "").lower()
                    dom_l = f"{entry['skill_name']} {entry['engram_id']}".lower()
                    props = (decl.get("parameters") or {}).get("properties") or {}
                    params_l = " ".join(
                        f"{pk} {pv.get('description', '')}"
                        for pk, pv in (props.items() if isinstance(props, dict) else ())
                        if isinstance(pv, dict)
                    ).lower()
                    searchable = f"{name_l} {dom_l} {desc_l} {params_l}"
                    hits = sum(1 for tok in tokens if tok in searchable)
                    if hits == 0:
                        continue
                    score = (
                        sum(3 for tok in tokens if tok in name_l)
                        + sum(2 for tok in tokens if tok in desc_l)
                        + sum(1 for tok in tokens if tok in params_l)
                        + sum(1 for tok in tokens if tok in dom_l)
                    )
                    if hits == len(tokens):
                        and_hits.append((-score, entry["name"], entry))
                    else:
                        or_hits.append((-(hits * 4 + score), entry["name"], entry))
                if and_hits:
                    and_hits.sort(key=lambda t: (t[0], t[1]))
                    candidates = [t[2] for t in and_hits]
                else:
                    or_hits.sort(key=lambda t: (t[0], t[1]))
                    candidates = [t[2] for t in or_hits]
        else:
            candidates.sort(key=lambda e: (e["skill_name"].lower(), e["name"]))

        total_matches = len(candidates)
        cap = None if dom_q else 12
        selected = candidates[:cap] if cap is not None else candidates
        matches = [
            _compact_declaration_entry(
                e["decl"],
                domain=e["skill_name"],
                sleep_exempt=self.is_tool_call_sleep_exempt(e["name"]),
            )
            for e in selected
        ]
        return json.dumps(
            {
                "matches": matches,
                "total_matches": total_matches,
                "returned": len(matches),
                "truncated": len(matches) < total_matches,
            },
            ensure_ascii=False,
        )

    def _execute_tools_invoke(
        self,
        tool_name: str = "",
        arguments: Any = None,
        call_id: Optional[str] = None,
        **_extra: Any,
    ) -> str:
        """Validates, sleep-gates, and dispatches an enabled tool via `execute_tool_call()`."""
        target_name = str(tool_name or "").strip()
        if not target_name:
            return (
                "Validation error for 'Tools_invoke': missing required parameter 'tool_name'. "
                f"Signature: {_format_tool_signature(TOOLS_INVOKE_DECLARATION)}"
            )
        if target_name in META_TOOL_NAMES:
            return (
                f"Action rejected: Recursive invocation of meta-tool '{target_name}' "
                "via Tools_invoke is not allowed."
            )

        catalog = self._collect_declaration_catalog()
        target_entry = None
        for entry in catalog["all"]:
            if entry["name"] == target_name:
                target_entry = entry
                break
        if target_entry is None:
            return (
                f"Error: Tool '{target_name}' is not available "
                "(disabled, pruned by low-token-mode, or unknown). "
                "Call Tools_discover to inspect enabled on-demand tools."
            )

        is_sleep = (
            self.orchestrator is not None
            and getattr(self.orchestrator, "_is_sleep_cycle", False) is True
        )
        if is_sleep and not self.is_tool_call_sleep_exempt(target_name):
            logger.warning(
                f"Cerebrum[{self.agent_id}]: Disallowed tool '{target_name}' invoked via Tools_invoke during Sleep Cycle."
            )
            return (
                f"Action rejected: Tool '{target_name}' is disabled during Sleep Cycle (Memory Consolidation). "
                "Sleep cycles are strictly dedicated to internal reflection and memory consolidation. "
                "Use only sleep-exempt memory, trajectory, pulse, or deliberation tools, then conclude."
            )

        validated_args, val_error = _validate_tool_arguments(target_entry["decl"], arguments)
        if val_error is not None:
            return val_error

        return self.execute_tool_call(target_name, validated_args or {}, call_id=call_id)

    def execute_command(self, skill_name: str, command: str, *args, **kwargs) -> str:
        """Executes a command on a specific tool."""
        tool = self._find_tool(skill_name)
        if tool:
            return tool.execute(command, *args, **kwargs)
        return f"Error: Tool '{skill_name}' not found."

    def execute_tool_call(self, function_name: str, args: dict, call_id: str = None) -> str:
        """Routes a tool call (meta-tools, standard `Tool_cmd`, or action-dispatched `Tool(action=...)`)."""
        call_kwargs = dict(args or {})

        if function_name == "Tools_discover":
            try:
                return self._execute_tools_discover(
                    domain=call_kwargs.get("domain", ""),
                    query=call_kwargs.get("query", ""),
                    tool_name=call_kwargs.get("tool_name", ""),
                )
            except Exception as e:
                logger.exception("Error executing Tools_discover")
                return f"Error executing 'Tools_discover': {type(e).__name__}: {str(e)}"

        if function_name == "Tools_invoke":
            try:
                return self._execute_tools_invoke(
                    tool_name=call_kwargs.get("tool_name", ""),
                    arguments=call_kwargs.get("arguments"),
                    call_id=call_id,
                )
            except Exception as e:
                logger.exception("Error executing Tools_invoke")
                return f"Error executing 'Tools_invoke': {type(e).__name__}: {str(e)}"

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
