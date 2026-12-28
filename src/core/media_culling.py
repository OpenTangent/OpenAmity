"""Unified Prompt-Cache-Aware Media Culling System (Phase 3).

Provides provider-agnostic media lifecycle management across all five cognitive
workers (OpenRouter, Claude, ChatGPT, Gemini, DeepSeek):

1. Two media lifecycles:
   - ``ephemeral_observation``: High-churn Desktop / Browser screenshots that are
     superseded as soon as a newer observation arrives.
   - ``reference_media``: User-uploaded photos/PDFs/audio, ``Media_read`` /
     ``Media_generate`` / ``Browser_download_image`` assets that should stay
     grounded across multiple actual user prompt turns.

2. Prefix-cache-preserving hysteresis (high-water / low-water batch sweeping):
   - Freezes conversation history while the provider KV prefix cache is warm
     (``elapsed < cache_ttl_seconds``), ``live_ephemeral_count <= ephemeral_high_water``,
     ``live_total_media_bytes <= max_live_media_bytes``, and no reference item has
     reached ``reference_hard_max_user_turns``.
   - Defers eviction and records ``cache_busts_avoided`` whenever stale media
     exists during a warm cache window.
   - Executes a single batch sweep when any trigger fires:
     (a) cold-cache TTL elapsed (or no warm cache yet),
     (b) ephemeral high-water mark exceeded,
     (c) live media byte cap exceeded, or
     (d) reference media reached ``reference_hard_max_user_turns``.
   - Preserves ``Desktop_look`` + ``Desktop_zoom`` pairs when configured.

3. Sidecar metadata registry:
   - Stores media classification/dimensions/turn metadata strictly outside wire
     message dicts so provider request JSON and ``session_cache.json`` stay 100%
     schema-clean.

4. Informative cull placeholders:
   - Replaces evicted media with compact stubs carrying kind, source/filename,
     dimensions (when known), turn number, path, and re-inspection hint
     (``Desktop_look`` / ``Browser_screenshot`` / ``Media_read``), degrading
     gracefully when sidecar metadata was not captured (e.g. restored sessions).
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

EPHEMERAL_OBSERVATION: Literal["ephemeral_observation"] = "ephemeral_observation"
REFERENCE_MEDIA: Literal["reference_media"] = "reference_media"
MediaClass = Literal["ephemeral_observation", "reference_media"]

HistoryFormat = Literal["openai", "anthropic", "gemini"]

# Path/filename markers used by the fallback classification heuristic.
_EPHEMERAL_PATH_MARKERS: Tuple[str, ...] = (
    "desktop_cache/",
    "browser_cache/",
    "browser_screenshots/",
    "desktop_screenshot",
    "desktop_zoom",
    "screenshot_",
)

_EPHEMERAL_BROWSER_TOOLS = frozenset({
    "Browser_screenshot",
    "Browser_navigate",
})

_REFERENCE_TOOLS = frozenset({
    "Media_read",
    "Media_generate",
    "Browser_download_image",
    "user",
})

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".heic"})
_AUDIO_EXTS = frozenset({".mp3", ".wav", ".ogg", ".opus", ".m4a", ".aac", ".flac", ".amr", ".weba"})
_VIDEO_EXTS = frozenset({".mp4", ".webm", ".mov", ".mkv", ".avi"})

_MAX_REGISTRY_ENTRIES = 512


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return default


def _coerce_int(value: Any, default: int, minimum: int = 0) -> int:
    try:
        if isinstance(value, bool):
            return default
        parsed = int(value)
        return max(minimum, parsed)
    except (TypeError, ValueError):
        return max(minimum, default)


def _coerce_float(value: Any, default: float, minimum: float = 0.0) -> float:
    try:
        if isinstance(value, bool):
            return default
        parsed = float(value)
        return max(minimum, parsed)
    except (TypeError, ValueError):
        return max(minimum, default)


@dataclass
class MediaCullingConfig:
    """Configuration for prompt-cache-aware media culling."""

    enabled: bool = True
    ephemeral_high_water: int = 4
    ephemeral_keep_latest: int = 1
    preserve_zoom_pair: bool = True
    reference_keep_user_turns: int = 3
    reference_hard_max_user_turns: int = 6
    max_live_media_bytes: int = 2_000_000
    hard_max_media_bytes: int = 6_000_000
    cache_ttl_seconds: float = 300.0

    @classmethod
    def from_settings(cls, settings: Any = None) -> "MediaCullingConfig":
        """Load configuration from a SettingsManager or mapping with safe defaults."""
        _fields = (
            "enabled",
            "ephemeral_high_water",
            "ephemeral_keep_latest",
            "preserve_zoom_pair",
            "reference_keep_user_turns",
            "reference_hard_max_user_turns",
            "max_live_media_bytes",
            "hard_max_media_bytes",
            "cache_ttl_seconds",
        )
        raw: Dict[str, Any] = {}
        if settings is not None:
            try:
                if hasattr(settings, "get") and callable(settings.get):
                    section = settings.get("core.media_culling", None)
                    if isinstance(section, dict):
                        raw = dict(section)
                    elif isinstance(settings, dict):
                        if "core" in settings and isinstance(settings.get("core"), dict):
                            maybe = settings["core"].get("media_culling")
                            if isinstance(maybe, dict):
                                raw = dict(maybe)
                        elif any(k in settings for k in _fields):
                            raw = dict(settings)
                    # Also support flat dotted-key adapters (e.g. settings.get("core.media_culling.enabled"))
                    _missing = object()
                    for field_name in _fields:
                        if field_name not in raw:
                            val = settings.get(f"core.media_culling.{field_name}", _missing)
                            if val is not _missing:
                                raw[field_name] = val
            except Exception as exc:
                logger.debug("MediaCullingConfig.from_settings fallback to defaults: %s", exc)

        enabled = _coerce_bool(raw.get("enabled"), True)
        ephemeral_high_water = _coerce_int(raw.get("ephemeral_high_water"), 4, minimum=0)
        ephemeral_keep_latest = _coerce_int(raw.get("ephemeral_keep_latest"), 1, minimum=0)
        if ephemeral_keep_latest > ephemeral_high_water:
            ephemeral_keep_latest = ephemeral_high_water
        preserve_zoom_pair = _coerce_bool(raw.get("preserve_zoom_pair"), True)
        reference_keep_user_turns = _coerce_int(raw.get("reference_keep_user_turns"), 3, minimum=0)
        reference_hard_max_user_turns = _coerce_int(
            raw.get("reference_hard_max_user_turns"),
            6,
            minimum=max(1, reference_keep_user_turns),
        )
        max_live_media_bytes = _coerce_int(raw.get("max_live_media_bytes"), 2_000_000, minimum=0)
        hard_max_media_bytes = _coerce_int(
            raw.get("hard_max_media_bytes"),
            6_000_000,
            minimum=max_live_media_bytes,
        )
        cache_ttl_seconds = _coerce_float(raw.get("cache_ttl_seconds"), 300.0, minimum=0.0)

        return cls(
            enabled=enabled,
            ephemeral_high_water=ephemeral_high_water,
            ephemeral_keep_latest=ephemeral_keep_latest,
            preserve_zoom_pair=preserve_zoom_pair,
            reference_keep_user_turns=reference_keep_user_turns,
            reference_hard_max_user_turns=reference_hard_max_user_turns,
            max_live_media_bytes=max_live_media_bytes,
            hard_max_media_bytes=hard_max_media_bytes,
            cache_ttl_seconds=cache_ttl_seconds,
        )


@dataclass
class MediaMetadata:
    """Sidecar metadata describing an attached media block.

    Stored strictly in ``MediaMetadataRegistry`` (never merged into wire dicts).
    """

    media_class: MediaClass = REFERENCE_MEDIA
    media_kind: str = "media"  # "image" | "pdf" | "audio" | "video" | "file" | "media"
    source_label: str = ""  # "desktop_screenshot" | "desktop_zoom" | "browser_screenshot" | filename
    path: str = ""
    filename: str = ""
    source_tool: str = ""
    user_turn: int = 0
    width: Optional[int] = None
    height: Optional[int] = None
    raw_bytes: int = 0
    mime_type: str = ""
    file_uri: str = ""


@dataclass
class EvictedMediaRecord:
    """Summary of a single evicted media attachment."""

    media_class: MediaClass
    media_kind: str
    placeholder: str
    raw_bytes: int
    wire_bytes: int
    metadata: Optional[MediaMetadata] = None


@dataclass
class SweepResult:
    """Outcome of evaluating and optionally sweeping a conversation history."""

    swept: bool = False
    reason: str = "within_budget"
    reasons: Tuple[str, ...] = ()
    culled_count: int = 0
    culled_types: List[str] = field(default_factory=list)
    dropped_bytes: int = 0
    dropped_raw_bytes: int = 0
    cache_bust_avoided: bool = False
    live_ephemeral_count: int = 0
    live_reference_count: int = 0
    live_total_media_bytes: int = 0
    evicted: List[EvictedMediaRecord] = field(default_factory=list)


def infer_media_kind(
    path: str = "",
    mime_type: str = "",
    fallback: str = "media",
) -> str:
    """Normalize a media kind label from mime_type and/or file path."""
    mime_l = str(mime_type or "").strip().lower()
    if mime_l:
        if mime_l.startswith("image/"):
            return "image"
        if "pdf" in mime_l:
            return "pdf"
        if mime_l.startswith("audio/"):
            return "audio"
        if mime_l.startswith("video/"):
            return "video"

    ext = os.path.splitext(str(path or ""))[1].lower()
    if ext in _IMAGE_EXTS:
        return "image"
    if ext == ".pdf":
        return "pdf"
    if ext in _AUDIO_EXTS:
        return "audio"
    if ext in _VIDEO_EXTS:
        return "video"
    if ext:
        return "file"
    return fallback


def probe_image_dimensions(path: str) -> Optional[Tuple[int, int]]:
    """Cheaply read (width, height) from an image file header without full decode."""
    if not path:
        return None
    ext = os.path.splitext(str(path))[1].lower()
    if ext and ext not in _IMAGE_EXTS:
        return None
    if not os.path.isfile(path):
        return None
    try:
        from PIL import Image

        with Image.open(path) as img:
            w, h = img.size
            if w > 0 and h > 0:
                return (int(w), int(h))
    except Exception:
        return None
    return None


def classify_media_attachment(
    path: str = "",
    source_tool: Optional[str] = None,
    explicit_class: Optional[MediaClass] = None,
) -> Tuple[MediaClass, str]:
    """Classify a media attachment as ``ephemeral_observation`` or ``reference_media``.

    Returns ``(media_class, source_label)``.
    """
    raw_path = str(path or "")
    norm_path = raw_path.replace("\\", "/").lower()
    orig_base = os.path.basename(raw_path) if raw_path else ""
    base_l = orig_base.lower()
    tool_s = str(source_tool or "").strip()

    # Determine informative source_label.
    if "desktop_zoom" in norm_path or tool_s == "Desktop_zoom":
        source_label = "desktop_zoom"
    elif "desktop_screenshot" in norm_path or "desktop_cache/" in norm_path or tool_s.startswith("Desktop_"):
        source_label = "desktop_screenshot"
    elif (
        "browser_screenshot" in norm_path
        or "browser_cache/" in norm_path
        or "browser_screenshots/" in norm_path
        or tool_s in _EPHEMERAL_BROWSER_TOOLS
    ):
        source_label = "browser_screenshot"
    elif "screenshot_" in base_l:
        source_label = "screenshot"
    else:
        source_label = orig_base

    # Explicit override always wins.
    if explicit_class in (EPHEMERAL_OBSERVATION, REFERENCE_MEDIA):
        return explicit_class, source_label

    # Explicit source_tool classification.
    if tool_s:
        if tool_s.startswith("Desktop_") or tool_s in _EPHEMERAL_BROWSER_TOOLS:
            return EPHEMERAL_OBSERVATION, source_label
        if tool_s in _REFERENCE_TOOLS:
            return REFERENCE_MEDIA, source_label

    # Path / filename fallback heuristic.
    for marker in _EPHEMERAL_PATH_MARKERS:
        if marker in norm_path:
            return EPHEMERAL_OBSERVATION, source_label

    return REFERENCE_MEDIA, source_label


def format_cull_placeholder(
    meta: Optional[MediaMetadata],
    fallback_kind: str = "media",
    fallback_filename: str = "",
) -> str:
    """Format a compact, actionable placeholder for an evicted media block.

    Degrades cleanly when sidecar metadata was not captured (e.g. restored cache
    or raw test fixtures).
    """
    kind = (meta.media_kind if meta and meta.media_kind else fallback_kind) or "media"
    media_class = meta.media_class if meta else REFERENCE_MEDIA
    turn_str = f"turn #{meta.user_turn}" if (meta and meta.user_turn > 0) else "earlier turn"

    if media_class == EPHEMERAL_OBSERVATION:
        label = (meta.source_label if meta and meta.source_label else "") or "screenshot"
        dims_str = ""
        if meta and meta.width and meta.height:
            dims_str = f" ({meta.width}x{meta.height})"

        if label == "desktop_zoom":
            hint = "call Desktop_look or Desktop_zoom if current screen needed"
        elif label == "desktop_screenshot" or (meta and meta.source_tool.startswith("Desktop_")):
            hint = "call Desktop_look if current screen needed"
        elif label == "browser_screenshot" or (meta and meta.source_tool.startswith("Browser_")):
            hint = "call Browser_screenshot if current page needed"
        else:
            hint = "call Desktop_look or Browser_screenshot if current view needed"

        return f"[Culled {label}{dims_str} from {turn_str} — superseded; {hint}]"

    # Reference media (user photos, PDFs, audio, Media_read, etc.)
    filename = (meta.filename if meta and meta.filename else "") or fallback_filename
    path = (meta.path if meta and meta.path else "")
    name_part = f" '{filename}'" if filename else ""
    path_part = f" (path: {path})" if path else ""

    if kind == "image":
        hint = "call Media_read if visual re-inspection needed"
    else:
        hint = "call Media_read if needed"

    return f"[Culled {kind}{name_part} from {turn_str}{path_part} — {hint}]"


def _normalize_gemini_file_key(uri_or_name: str) -> str:
    """Extract canonical ``files/<id>`` key from a Gemini File URI or resource name."""
    s = str(uri_or_name or "").strip()
    if not s:
        return ""
    if "/files/" in s:
        tail = s.split("/files/", 1)[1].split("?", 1)[0].strip("/")
        return f"files/{tail}" if tail else s
    if s.startswith("files/"):
        return s.split("?", 1)[0]
    return s


def _compute_part_fingerprint(part: Any) -> Optional[str]:
    """Compute a fast, deterministic content fingerprint for a wire media part."""
    try:
        if isinstance(part, dict):
            ptype = part.get("type", "")
            payload = ""
            if ptype == "image_url":
                img_obj = part.get("image_url")
                payload = img_obj.get("url", "") if isinstance(img_obj, dict) else ""
            elif ptype == "file":
                f_obj = part.get("file")
                if isinstance(f_obj, dict):
                    payload = f"{f_obj.get('filename', '')}|{f_obj.get('file_data', '')}"
                else:
                    payload = str(part.get("file_id", ""))
            elif ptype == "input_audio":
                a_obj = part.get("input_audio")
                payload = a_obj.get("data", "") if isinstance(a_obj, dict) else ""
            elif ptype in ("image", "document"):
                src = part.get("source")
                payload = src.get("data", "") if isinstance(src, dict) else ""
            if not payload:
                return None
            raw = payload.encode("utf-8", errors="ignore")
            h = hashlib.blake2b(digest_size=16)
            h.update(ptype.encode("ascii", errors="ignore"))
            h.update(b"|")
            h.update(str(len(raw)).encode("ascii"))
            h.update(b"|")
            if len(raw) <= 2048:
                h.update(raw)
            else:
                h.update(raw[:1024])
                h.update(raw[-1024:])
            return h.hexdigest()

        inline_data = getattr(part, "inline_data", None)
        if inline_data is not None:
            data = getattr(inline_data, "data", None)
            if isinstance(data, str):
                raw = data.encode("utf-8", errors="ignore")
            elif isinstance(data, (bytes, bytearray)):
                raw = bytes(data)
            else:
                return None
            mime = str(getattr(inline_data, "mime_type", "") or "")
            h = hashlib.blake2b(digest_size=16)
            h.update(b"inline|")
            h.update(mime.encode("ascii", errors="ignore"))
            h.update(b"|")
            h.update(str(len(raw)).encode("ascii"))
            h.update(b"|")
            if len(raw) <= 2048:
                h.update(raw)
            else:
                h.update(raw[:1024])
                h.update(raw[-1024:])
            return h.hexdigest()
    except Exception:
        return None
    return None


def _extract_file_uri(part: Any) -> str:
    """Extract Gemini file_uri / name from either a Part(file_data=...) or a File object."""
    if isinstance(part, dict):
        return ""
    file_data = getattr(part, "file_data", None)
    if file_data is not None:
        f_uri = getattr(file_data, "file_uri", None)
        if isinstance(f_uri, str) and f_uri:
            return f_uri
    uri = getattr(part, "uri", None)
    if isinstance(uri, str) and uri:
        return uri
    name = getattr(part, "name", None)
    if isinstance(name, str) and name.startswith("files/"):
        return name
    return ""


def _estimate_decoded_base64_bytes(data_or_url: str) -> int:
    """Estimate decoded raw byte length of a base64 string or data: URI."""
    if not data_or_url:
        return 0
    s = data_or_url
    if ";base64," in s[:128]:
        s = s.split(";base64,", 1)[1]
    elif "," in s[:64] and s.startswith("data:"):
        s = s.split(",", 1)[1]
    n = len(s)
    if n == 0:
        return 0
    padding = 2 if s.endswith("==") else (1 if s.endswith("=") else 0)
    return max(0, (n * 3) // 4 - padding)


def _estimate_part_wire_and_raw_bytes(
    part: Any,
    history_format: HistoryFormat,
    meta: Optional[MediaMetadata] = None,
) -> Tuple[int, int]:
    """Return ``(wire_bytes, raw_bytes)`` for telemetry and byte-cap accounting.

    ``wire_bytes`` intentionally preserves ``BaseCognitiveWorker._estimate_media_part_bytes``
    semantics for backwards-compatible ``record_media_culling`` telemetry.
    ``raw_bytes`` measures approximate raw media size (before base64) for the
    ``max_live_media_bytes`` / ``hard_max_media_bytes`` safety thresholds.
    """
    wire_bytes = 0
    raw_bytes = 0

    if history_format == "openai" and isinstance(part, dict):
        ptype = part.get("type", "")
        if ptype == "image_url":
            url = str((part.get("image_url") or {}).get("url", "") or "")
            wire_bytes = len(url.encode("utf-8"))
            raw_bytes = _estimate_decoded_base64_bytes(url) if ";base64," in url[:128] else wire_bytes
        elif ptype == "file":
            f_obj = part.get("file") or {}
            fdata = str(f_obj.get("file_data", "") or "") if isinstance(f_obj, dict) else ""
            wire_bytes = len(fdata.encode("utf-8"))
            raw_bytes = _estimate_decoded_base64_bytes(fdata) if ";base64," in fdata[:128] else wire_bytes
        elif ptype == "input_audio":
            adata = str((part.get("input_audio") or {}).get("data", "") or "")
            wire_bytes = len(adata.encode("utf-8"))
            raw_bytes = _estimate_decoded_base64_bytes(adata)
    elif history_format == "anthropic" and isinstance(part, dict):
        src = part.get("source") or {}
        data = str(src.get("data", "") or "") if isinstance(src, dict) else ""
        wire_bytes = len(data.encode("utf-8"))
        raw_bytes = _estimate_decoded_base64_bytes(data)
    elif history_format == "gemini":
        inline_data = getattr(part, "inline_data", None)
        if inline_data is not None:
            data = getattr(inline_data, "data", None)
            if isinstance(data, (bytes, bytearray)):
                raw_bytes = len(data)
                wire_bytes = raw_bytes
            elif isinstance(data, str):
                wire_bytes = len(data.encode("utf-8"))
                raw_bytes = wire_bytes
        else:
            # Uploaded File / Part(file_data=...): use metadata size if captured.
            if meta and meta.raw_bytes > 0:
                raw_bytes = meta.raw_bytes
                wire_bytes = meta.raw_bytes
            else:
                uri = _extract_file_uri(part)
                if uri:
                    wire_bytes = len(uri.encode("utf-8"))

    if meta and meta.raw_bytes > 0:
        raw_bytes = meta.raw_bytes
        if wire_bytes == 0:
            wire_bytes = meta.raw_bytes

    return wire_bytes, raw_bytes


class MediaMetadataRegistry:
    """Thread-safe sidecar registry mapping live wire media parts to ``MediaMetadata``.

    Never mutates wire message dicts or content blocks.
    """

    def __init__(self, max_entries: int = _MAX_REGISTRY_ENTRIES):
        self._lock = threading.RLock()
        self._max_entries = max(32, int(max_entries))
        self._by_obj_id: Dict[int, MediaMetadata] = {}
        self._obj_id_order: deque = deque()
        self._by_file_uri: Dict[str, MediaMetadata] = {}
        self._file_uri_order: deque = deque()
        self._by_fingerprint: Dict[str, deque] = {}
        self._fingerprint_order: deque = deque()

    def register(
        self,
        part: Any,
        metadata: MediaMetadata,
        *,
        file_uri: str = "",
    ) -> MediaMetadata:
        with self._lock:
            obj_id = id(part)
            if obj_id not in self._by_obj_id:
                self._obj_id_order.append(obj_id)
            self._by_obj_id[obj_id] = metadata
            while len(self._obj_id_order) > self._max_entries:
                old_id = self._obj_id_order.popleft()
                self._by_obj_id.pop(old_id, None)

            uri = file_uri or metadata.file_uri or _extract_file_uri(part)
            if uri:
                for key in (uri, _normalize_gemini_file_key(uri)):
                    if not key:
                        continue
                    if key not in self._by_file_uri:
                        self._file_uri_order.append(key)
                    self._by_file_uri[key] = metadata
                while len(self._file_uri_order) > self._max_entries:
                    old_key = self._file_uri_order.popleft()
                    self._by_file_uri.pop(old_key, None)

            fp = _compute_part_fingerprint(part)
            if fp:
                bucket = self._by_fingerprint.get(fp)
                if bucket is None:
                    bucket = deque(maxlen=16)
                    self._by_fingerprint[fp] = bucket
                    self._fingerprint_order.append(fp)
                bucket.append(metadata)
                while len(self._fingerprint_order) > self._max_entries:
                    old_fp = self._fingerprint_order.popleft()
                    self._by_fingerprint.pop(old_fp, None)

            return metadata

    def lookup(self, part: Any, *, occurrence_index: int = 0) -> Optional[MediaMetadata]:
        with self._lock:
            meta = self._by_obj_id.get(id(part))
            if meta is not None:
                return meta

            uri = _extract_file_uri(part)
            if uri:
                meta = self._by_file_uri.get(uri) or self._by_file_uri.get(_normalize_gemini_file_key(uri))
                if meta is not None:
                    return meta

            fp = _compute_part_fingerprint(part)
            if fp:
                bucket = self._by_fingerprint.get(fp)
                if bucket:
                    idx = min(occurrence_index, len(bucket) - 1)
                    return bucket[idx]
            return None

    def unregister(self, part: Any) -> None:
        with self._lock:
            self._by_obj_id.pop(id(part), None)
            uri = _extract_file_uri(part)
            if uri:
                self._by_file_uri.pop(uri, None)
                norm = _normalize_gemini_file_key(uri)
                if norm:
                    self._by_file_uri.pop(norm, None)
            fp = _compute_part_fingerprint(part)
            if fp:
                bucket = self._by_fingerprint.get(fp)
                if bucket:
                    bucket.popleft()
                    if not bucket:
                        self._by_fingerprint.pop(fp, None)

    def clear(self) -> None:
        with self._lock:
            self._by_obj_id.clear()
            self._obj_id_order.clear()
            self._by_file_uri.clear()
            self._file_uri_order.clear()
            self._by_fingerprint.clear()
            self._fingerprint_order.clear()


@dataclass
class _ScannedMediaItem:
    """Internal representation of one live media part discovered in history or pending turn."""

    msg_idx: int  # -1 for pending (not yet appended to history)
    part_idx: int
    part: Any
    media_kind: str
    fallback_filename: str
    metadata: Optional[MediaMetadata]
    media_class: MediaClass
    source_label: str
    inferred_turn: int
    effective_turn: int
    wire_bytes: int
    raw_bytes: int
    evictable: bool = True


def _is_tool_followup_message(msg: Any, history_format: HistoryFormat) -> bool:
    """Return True if a user-role message is an internal tool-result / tool-media follow-up."""
    if history_format in ("openai", "anthropic"):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            return False
        content = msg.get("content")
        if not isinstance(content, list):
            return False
        for blk in content:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type", "")
            if btype == "tool_result":
                return True
            if btype == "text":
                txt = str(blk.get("text", "") or "")
                if txt.startswith("[Attached media from tool execution]"):
                    return True
                break
        return False

    if history_format == "gemini":
        role = getattr(msg, "role", None)
        if role != "user":
            return False
        parts = getattr(msg, "parts", None) or []
        for p in parts:
            if getattr(p, "function_response", None) is not None:
                return True
        return False

    return False


def _is_media_part(part: Any, history_format: HistoryFormat) -> Tuple[bool, str, str]:
    """Return ``(is_media, media_kind, fallback_filename)`` for a single content part."""
    if history_format == "openai":
        if not isinstance(part, dict):
            return False, "", ""
        ptype = part.get("type", "")
        if ptype == "image_url":
            return True, "image", ""
        if ptype == "file":
            f_obj = part.get("file") if isinstance(part.get("file"), dict) else {}
            fname = str(f_obj.get("filename", "") or "")
            fdata = str(f_obj.get("file_data", "") or "")
            kind = "pdf" if (fname.lower().endswith(".pdf") or "application/pdf" in fdata[:64].lower()) else "file"
            return True, kind, fname
        if ptype == "input_audio":
            return True, "audio", ""
        return False, "", ""

    if history_format == "anthropic":
        if not isinstance(part, dict):
            return False, "", ""
        ptype = part.get("type", "")
        if ptype == "image":
            return True, "image", ""
        if ptype == "document":
            src = part.get("source") if isinstance(part.get("source"), dict) else {}
            mtype = str(src.get("media_type", "") or "").lower()
            kind = "pdf" if (not mtype or "pdf" in mtype) else infer_media_kind(mime_type=mtype, fallback="file")
            return True, kind, ""
        return False, "", ""

    if history_format == "gemini":
        inline_data = getattr(part, "inline_data", None)
        if inline_data is not None and isinstance(getattr(inline_data, "data", None), (bytes, bytearray, str)):
            mime = getattr(inline_data, "mime_type", "")
            mime_s = mime if isinstance(mime, str) else ""
            return True, infer_media_kind(mime_type=mime_s, fallback="file"), ""
        file_data = getattr(part, "file_data", None)
        if file_data is not None and isinstance(getattr(file_data, "file_uri", None), str):
            mime = getattr(file_data, "mime_type", "")
            mime_s = mime if isinstance(mime, str) else ""
            return True, infer_media_kind(mime_type=mime_s, fallback="file"), ""
        # Pending google.genai File object before SDK wraps into Part(file_data=...)
        if not isinstance(part, (str, dict)):
            uri = getattr(part, "uri", None)
            name = getattr(part, "name", None)
            mime = getattr(part, "mime_type", None)
            text = getattr(part, "text", None)
            if (
                (isinstance(uri, str) and uri or (isinstance(name, str) and name.startswith("files/")))
                and not isinstance(text, str)
            ):
                mime_s = mime if isinstance(mime, str) else ""
                fname = getattr(part, "display_name", "")
                fname_s = fname if isinstance(fname, str) else ""
                return True, infer_media_kind(path=fname_s, mime_type=mime_s, fallback="file"), fname_s
        return False, "", ""

    return False, "", ""


def _is_desktop_zoom_item(item: _ScannedMediaItem) -> bool:
    if item.media_class != EPHEMERAL_OBSERVATION:
        return False
    if item.source_label == "desktop_zoom":
        return True
    if item.metadata is not None:
        if item.metadata.source_tool == "Desktop_zoom":
            return True
        if "desktop_zoom" in (item.metadata.path or "").lower():
            return True
    return False


def _is_desktop_screenshot_item(item: _ScannedMediaItem) -> bool:
    if item.media_class != EPHEMERAL_OBSERVATION:
        return False
    if _is_desktop_zoom_item(item):
        return False
    if item.source_label == "desktop_screenshot":
        return True
    if item.metadata is not None:
        if item.metadata.source_tool.startswith("Desktop_"):
            return True
        norm = (item.metadata.path or "").replace("\\", "/").lower()
        if "desktop_screenshot" in norm or "desktop_cache/" in norm:
            return True
    return False


class MediaCuller:
    """Unified prompt-cache-aware media culling engine."""

    def __init__(
        self,
        config: Optional[MediaCullingConfig] = None,
        registry: Optional[MediaMetadataRegistry] = None,
        auto_refresh_from_settings: bool = False,
    ):
        self.config: MediaCullingConfig = config or MediaCullingConfig()
        self.registry: MediaMetadataRegistry = registry or MediaMetadataRegistry()
        self._auto_refresh_from_settings: bool = auto_refresh_from_settings
        self._lock = threading.RLock()
        self.cull_sweeps: int = 0
        self.cache_busts_avoided: int = 0

    @classmethod
    def from_settings(
        cls,
        settings: Any = None,
        *,
        auto_refresh_from_settings: bool = True,
    ) -> "MediaCuller":
        return cls(
            config=MediaCullingConfig.from_settings(settings),
            auto_refresh_from_settings=auto_refresh_from_settings,
        )

    def reset(self) -> None:
        """Clear sidecar metadata and counters (called on session reset/stop)."""
        with self._lock:
            self.registry.clear()
            self.cull_sweeps = 0
            self.cache_busts_avoided = 0

    def register_attachment(
        self,
        part: Any,
        *,
        path: str = "",
        media_kind: str = "",
        media_class: Optional[MediaClass] = None,
        source_tool: Optional[str] = None,
        user_turn: int = 0,
        raw_bytes: int = 0,
        dimensions: Optional[Tuple[int, int]] = None,
        mime_type: str = "",
        file_uri: str = "",
    ) -> MediaMetadata:
        """Register sidecar metadata for a newly created wire media part."""
        resolved_class, source_label = classify_media_attachment(
            path=path,
            source_tool=source_tool,
            explicit_class=media_class,
        )
        resolved_kind = media_kind or infer_media_kind(path=path, mime_type=mime_type, fallback="media")

        resolved_raw_bytes = int(raw_bytes or 0)
        if resolved_raw_bytes <= 0 and path and os.path.isfile(path):
            try:
                resolved_raw_bytes = int(os.path.getsize(path))
            except OSError:
                resolved_raw_bytes = 0

        width: Optional[int] = None
        height: Optional[int] = None
        if dimensions and len(dimensions) == 2:
            width, height = int(dimensions[0]), int(dimensions[1])
        elif resolved_kind == "image" and path:
            dims = probe_image_dimensions(path)
            if dims is not None:
                width, height = dims

        filename = os.path.basename(path) if path else ""
        resolved_uri = file_uri or _extract_file_uri(part)

        meta = MediaMetadata(
            media_class=resolved_class,
            media_kind=resolved_kind,
            source_label=source_label or filename,
            path=str(path or ""),
            filename=filename,
            source_tool=str(source_tool or ""),
            user_turn=max(0, int(user_turn or 0)),
            width=width,
            height=height,
            raw_bytes=max(0, resolved_raw_bytes),
            mime_type=str(mime_type or ""),
            file_uri=resolved_uri,
        )
        return self.registry.register(part, meta, file_uri=resolved_uri)

    def _scan_media(
        self,
        history: Sequence[Any],
        history_format: HistoryFormat,
        *,
        current_user_turn: int,
        pending_parts: Optional[Sequence[Any]] = None,
    ) -> Tuple[List[_ScannedMediaItem], int]:
        """Collect all live media items in chronological order plus effective user turn."""
        items: List[_ScannedMediaItem] = []
        inferred_user_turn = 0
        fp_seen_counts: Dict[str, int] = {}

        def _make_item(
            msg_idx: int,
            part_idx: int,
            part: Any,
            kind: str,
            fallback_fname: str,
            turn_for_msg: int,
            evictable: bool,
        ) -> _ScannedMediaItem:
            fp = _compute_part_fingerprint(part)
            occ = fp_seen_counts.get(fp, 0) if fp else 0
            if fp:
                fp_seen_counts[fp] = occ + 1

            meta = self.registry.lookup(part, occurrence_index=occ)
            if meta is not None:
                m_class = meta.media_class
                s_label = meta.source_label
                eff_kind = meta.media_kind or kind
                eff_turn = meta.user_turn if meta.user_turn > 0 else turn_for_msg
            else:
                m_class, s_label = classify_media_attachment(path=fallback_fname)
                eff_kind = kind
                eff_turn = turn_for_msg

            wire_b, raw_b = _estimate_part_wire_and_raw_bytes(part, history_format, meta)
            return _ScannedMediaItem(
                msg_idx=msg_idx,
                part_idx=part_idx,
                part=part,
                media_kind=eff_kind,
                fallback_filename=fallback_fname,
                metadata=meta,
                media_class=m_class,
                source_label=s_label,
                inferred_turn=turn_for_msg,
                effective_turn=eff_turn,
                wire_bytes=wire_b,
                raw_bytes=raw_b,
                evictable=evictable,
            )

        for msg_idx, msg in enumerate(history):
            if history_format in ("openai", "anthropic"):
                if isinstance(msg, dict) and msg.get("role") == "user" and not _is_tool_followup_message(msg, history_format):
                    inferred_user_turn += 1
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                for part_idx, part in enumerate(content):
                    is_m, kind, fname = _is_media_part(part, history_format)
                    if is_m:
                        items.append(
                            _make_item(
                                msg_idx,
                                part_idx,
                                part,
                                kind,
                                fname,
                                max(1, inferred_user_turn),
                                evictable=True,
                            )
                        )
            elif history_format == "gemini":
                role = getattr(msg, "role", None)
                if role == "user" and not _is_tool_followup_message(msg, history_format):
                    inferred_user_turn += 1
                parts = getattr(msg, "parts", None)
                if not parts:
                    continue
                for part_idx, part in enumerate(parts):
                    is_m, kind, fname = _is_media_part(part, history_format)
                    if is_m:
                        items.append(
                            _make_item(
                                msg_idx,
                                part_idx,
                                part,
                                kind,
                                fname,
                                max(1, inferred_user_turn),
                                evictable=True,
                            )
                        )

        effective_current_turn = max(int(current_user_turn or 0), inferred_user_turn)

        # Include pending parts (e.g. Gemini incoming turn prior to send_message_stream)
        # as live non-evictable observations so high-water and zoom-pair logic matches
        # dict-history workers identically.
        if pending_parts:
            pending_turn = max(1, effective_current_turn)
            for p_idx, part in enumerate(pending_parts):
                is_m, kind, fname = _is_media_part(part, history_format)
                if is_m:
                    items.append(
                        _make_item(
                            -1,
                            p_idx,
                            part,
                            kind,
                            fname,
                            pending_turn,
                            evictable=False,
                        )
                    )

        return items, effective_current_turn

    def maybe_sweep(
        self,
        history: List[Any],
        *,
        history_format: HistoryFormat,
        current_user_turn: int = 0,
        last_api_call_monotonic: Optional[float] = None,
        now_monotonic: Optional[float] = None,
        pending_parts: Optional[Sequence[Any]] = None,
        collapse_text_only: bool = False,
        text_part_factory: Optional[Callable[[str], Any]] = None,
        on_evict: Optional[Callable[[Any, Optional[MediaMetadata]], None]] = None,
    ) -> SweepResult:
        """Evaluate prefix-cache hysteresis and perform a batch sweep if triggered.

        Mutates ``history`` in-place ONLY when a trigger fires and at least one
        evictable media item qualifies for eviction. Never mutates non-evicted
        message dicts or adds non-wire keys.

        Cold-cache semantics:
        - When ``last_api_call_monotonic is None``, no API call has warmed a
          provider prefix cache yet (cold start / restored session), so stale
          media can be swept with zero cache invalidation penalty.
        - When ``last_api_call_monotonic`` is set and
          ``(now - last_api_call_monotonic) < config.cache_ttl_seconds``, the
          prefix cache is warm and history mutations are deferred until a
          high-water, byte-cap, or reference hard-max trigger fires.
        """
        with self._lock:
            cfg = self.config
            if not cfg.enabled:
                return SweepResult(swept=False, reason="disabled")

            if not history:
                return SweepResult(swept=False, reason="no_media")

            items, effective_turn = self._scan_media(
                history,
                history_format,
                current_user_turn=current_user_turn,
                pending_parts=pending_parts,
            )
            if not items:
                return SweepResult(swept=False, reason="no_media")

            ephemerals = [it for it in items if it.media_class == EPHEMERAL_OBSERVATION]
            references = [it for it in items if it.media_class == REFERENCE_MEDIA]

            live_ephemeral_count = len(ephemerals)
            live_reference_count = len(references)
            live_total_media_bytes = sum(it.raw_bytes for it in items)

            # Determine ephemeral keep count (1 by default, or 2 for active zoom pair).
            ephemeral_keep_count = cfg.ephemeral_keep_latest
            if (
                cfg.preserve_zoom_pair
                and ephemeral_keep_count < 2
                and len(ephemerals) >= 2
                and _is_desktop_zoom_item(ephemerals[-1])
                and _is_desktop_screenshot_item(ephemerals[-2])
            ):
                ephemeral_keep_count = 2

            def _ref_age(it: _ScannedMediaItem) -> int:
                return max(0, effective_turn - it.effective_turn)

            # Candidate sets if a sweep were to run right now.
            ephemeral_evict_candidates = (
                ephemerals[:-ephemeral_keep_count] if ephemeral_keep_count > 0 else list(ephemerals)
            )
            ephemeral_evict_candidates = [it for it in ephemeral_evict_candidates if it.evictable]

            stale_ref_candidates = [
                it for it in references if it.evictable and _ref_age(it) >= cfg.reference_keep_user_turns
            ]
            hard_expired_refs = [
                it for it in references if it.evictable and _ref_age(it) >= cfg.reference_hard_max_user_turns
            ]

            now = time.monotonic() if now_monotonic is None else float(now_monotonic)
            if last_api_call_monotonic is None:
                is_cold_cache = True
            else:
                elapsed = max(0.0, now - float(last_api_call_monotonic))
                is_cold_cache = elapsed >= cfg.cache_ttl_seconds

            reasons: List[str] = []
            if live_ephemeral_count > cfg.ephemeral_high_water:
                reasons.append("ephemeral_high_water")
            if live_total_media_bytes > cfg.max_live_media_bytes:
                reasons.append("byte_cap")
            if hard_expired_refs:
                reasons.append("reference_hard_max_turns")
            if is_cold_cache:
                reasons.append("cold_cache_ttl")

            # Warm prefix cache and no threshold exceeded -> defer sweep!
            if not reasons:
                has_stale = bool(ephemeral_evict_candidates or stale_ref_candidates)
                if has_stale:
                    self.cache_busts_avoided += 1
                    return SweepResult(
                        swept=False,
                        reason="deferred_warm_cache",
                        cache_bust_avoided=True,
                        live_ephemeral_count=live_ephemeral_count,
                        live_reference_count=live_reference_count,
                        live_total_media_bytes=live_total_media_bytes,
                    )
                return SweepResult(
                    swept=False,
                    reason="within_budget",
                    cache_bust_avoided=False,
                    live_ephemeral_count=live_ephemeral_count,
                    live_reference_count=live_reference_count,
                    live_total_media_bytes=live_total_media_bytes,
                )

            # Build eviction set for this batch sweep.
            evict_keys = set()
            to_evict: List[_ScannedMediaItem] = []

            def _mark_evict(it: _ScannedMediaItem) -> None:
                key = (it.msg_idx, it.part_idx)
                if it.evictable and key not in evict_keys:
                    evict_keys.add(key)
                    to_evict.append(it)

            # 1. Evict older ephemeral observations down to ephemeral_keep_count.
            for it in ephemeral_evict_candidates:
                _mark_evict(it)

            # 2. Piggyback eviction of any reference_media with age >= reference_keep_user_turns.
            for it in stale_ref_candidates:
                _mark_evict(it)

            # 3. Hard byte-cap safety valve: if remaining live bytes STILL exceed
            # hard_max_media_bytes, evict oldest remaining reference_media down to
            # at most 1 latest item.
            remaining_bytes = sum(
                it.raw_bytes for it in items if (it.msg_idx, it.part_idx) not in evict_keys
            )
            if remaining_bytes > cfg.hard_max_media_bytes:
                if "hard_byte_cap" not in reasons:
                    reasons.append("hard_byte_cap")
                remaining_refs = [
                    it for it in references if (it.msg_idx, it.part_idx) not in evict_keys
                ]
                if len(remaining_refs) > 1:
                    for it in remaining_refs[:-1]:
                        _mark_evict(it)
                        remaining_bytes -= it.raw_bytes
                        if remaining_bytes <= cfg.hard_max_media_bytes:
                            break
                # If still over hard cap and zoom pair held 2 large ephemeral frames, trim to 1.
                if remaining_bytes > cfg.hard_max_media_bytes and ephemeral_keep_count > 1:
                    remaining_ephs = [
                        it for it in ephemerals if (it.msg_idx, it.part_idx) not in evict_keys
                    ]
                    if len(remaining_ephs) > 1:
                        for it in remaining_ephs[:-1]:
                            _mark_evict(it)
                            remaining_bytes -= it.raw_bytes
                            if remaining_bytes <= cfg.hard_max_media_bytes:
                                break

            if not to_evict:
                return SweepResult(
                    swept=False,
                    reason="nothing_to_evict",
                    reasons=tuple(reasons),
                    live_ephemeral_count=live_ephemeral_count,
                    live_reference_count=live_reference_count,
                    live_total_media_bytes=live_total_media_bytes,
                )

            # Apply mutations in-place strictly to evicted parts.
            evicted_records: List[EvictedMediaRecord] = []
            culled_types: List[str] = []
            dropped_wire_bytes = 0
            dropped_raw_bytes = 0
            mutated_msg_indices = set()

            evict_by_msg: Dict[int, Dict[int, _ScannedMediaItem]] = {}
            for it in to_evict:
                evict_by_msg.setdefault(it.msg_idx, {})[it.part_idx] = it

            for msg_idx in sorted(evict_by_msg.keys()):
                part_map = evict_by_msg[msg_idx]
                msg = history[msg_idx]
                mutated_msg_indices.add(msg_idx)

                if history_format in ("openai", "anthropic"):
                    content = msg.get("content")
                    if not isinstance(content, list):
                        continue
                    new_content = []
                    for p_idx, part in enumerate(content):
                        it = part_map.get(p_idx)
                        if it is None:
                            new_content.append(part)
                            continue
                        placeholder = format_cull_placeholder(
                            it.metadata,
                            fallback_kind=it.media_kind,
                            fallback_filename=it.fallback_filename,
                        )
                        if on_evict is not None:
                            try:
                                on_evict(it.part, it.metadata)
                            except Exception as exc:
                                logger.debug("MediaCuller on_evict callback error: %s", exc)
                        self.registry.unregister(it.part)
                        new_content.append({"type": "text", "text": placeholder})
                        culled_types.append(it.media_kind)
                        dropped_wire_bytes += it.wire_bytes
                        dropped_raw_bytes += it.raw_bytes
                        evicted_records.append(
                            EvictedMediaRecord(
                                media_class=it.media_class,
                                media_kind=it.media_kind,
                                placeholder=placeholder,
                                raw_bytes=it.raw_bytes,
                                wire_bytes=it.wire_bytes,
                                metadata=it.metadata,
                            )
                        )

                    if collapse_text_only and all(
                        isinstance(p, dict) and p.get("type") == "text" for p in new_content
                    ):
                        msg["content"] = "\n".join(str(p.get("text", "")) for p in new_content)
                    else:
                        msg["content"] = new_content

                elif history_format == "gemini":
                    parts = getattr(msg, "parts", None)
                    if not parts:
                        continue
                    new_parts = []
                    for p_idx, part in enumerate(parts):
                        it = part_map.get(p_idx)
                        if it is None:
                            new_parts.append(part)
                            continue
                        placeholder = format_cull_placeholder(
                            it.metadata,
                            fallback_kind=it.media_kind,
                            fallback_filename=it.fallback_filename,
                        )
                        if on_evict is not None:
                            try:
                                on_evict(it.part, it.metadata)
                            except Exception as exc:
                                logger.debug("MediaCuller on_evict callback error: %s", exc)
                        self.registry.unregister(it.part)
                        if text_part_factory is not None:
                            new_parts.append(text_part_factory(placeholder))
                        else:
                            from google.genai import types as _genai_types

                            new_parts.append(_genai_types.Part.from_text(text=placeholder))
                        culled_types.append(it.media_kind)
                        dropped_wire_bytes += it.wire_bytes
                        dropped_raw_bytes += it.raw_bytes
                        evicted_records.append(
                            EvictedMediaRecord(
                                media_class=it.media_class,
                                media_kind=it.media_kind,
                                placeholder=placeholder,
                                raw_bytes=it.raw_bytes,
                                wire_bytes=it.wire_bytes,
                                metadata=it.metadata,
                            )
                        )
                    msg.parts = new_parts

            culled_count = len(evicted_records)
            if culled_count > 0:
                self.cull_sweeps += 1

            return SweepResult(
                swept=culled_count > 0,
                reason=reasons[0],
                reasons=tuple(reasons),
                culled_count=culled_count,
                culled_types=culled_types,
                dropped_bytes=dropped_wire_bytes,
                dropped_raw_bytes=dropped_raw_bytes,
                cache_bust_avoided=False,
                live_ephemeral_count=live_ephemeral_count,
                live_reference_count=live_reference_count,
                live_total_media_bytes=live_total_media_bytes,
                evicted=evicted_records,
            )
