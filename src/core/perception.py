"""Substrate, Perceptual, Truncation & Instrument Transparency primitives.

Open Amity v0.4.0 Step 06:
- `SubstrateSnapshot` diffing & 1-line `[SUBSTRATE TRANSITION: ...]` notice formatting
  (0 extra tokens on unchanged turns; never mutates static system prompt prefix).
- `ModalityFidelityRecord` & 1-line `[Perceptual Fidelity: ...]` qualifiers for
  `LocalSTT` fallback, stripped attachments, and `_cull_old_media()` evictions.
- Channel & instrument ground-truth visibility separating `observed_empty` from
  `unobserved_or_filtered` (mention-only, sync-degraded, index-lagged).
- Strictly in-memory `PerceptionTraceBuffer` (`maxlen=5`, `maxlen=2` in `low-token-mode`,
  zero extra SQLite tables, zero `touch_drawers()` side-effects).
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from core.base_cognitive_worker import SubstrateSnapshot
from core.palace_fts import extract_query_centered_snippet

DEFAULT_TRACE_BUFFER_SIZE = 5
LOW_TOKEN_TRACE_BUFFER_SIZE = 2
DEFAULT_NEAR_MISS_LIMIT = 3
DEFAULT_PREVIEW_MAX_CHARS = 100
LOW_TOKEN_PREVIEW_MAX_CHARS = 60

DEFAULT_PRIMING_THRESHOLDS: Dict[str, float] = {
    "sim_gate_strong": 0.45,
    "sim_gate_corroborated": 0.35,
    "morpho_potential_gate": 0.32,
}


# ---------------------------------------------------------------------------
# Substrate Snapshot Serialization & Transition Diffing
# ---------------------------------------------------------------------------
def normalize_fallback_reason(reason: Any) -> str:
    raw = str(reason or "").strip().lower()
    if not raw:
        return ""
    if raw in ("rate_limit_429", "http_429_quota", "429", "quota"):
        return "http_429_quota"
    if raw in ("low-token-mode", "low_token_mode"):
        return "low_token_mode"
    return raw


def substrate_snapshot_to_dict(
    snap: Optional[SubstrateSnapshot | Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Serializes a `SubstrateSnapshot` (or mapping) to a JSON-safe dict."""
    if snap is None:
        return None
    if isinstance(snap, SubstrateSnapshot):
        return snap.to_dict()
    if isinstance(snap, Mapping):
        modalities = snap.get("supported_modalities")
        if modalities is None:
            modalities = snap.get("modalities_supported") or ("text",)
        if isinstance(modalities, str):
            mod_list = [modalities]
        else:
            mod_list = sorted({str(m).strip().lower() for m in modalities if str(m).strip()}) or ["text"]
        is_fb = bool(
            snap.get("is_light_fallback")
            if "is_light_fallback" in snap
            else snap.get("light_fallback_active", False)
        )
        return {
            "provider_id": str(snap.get("provider_id") or "").strip().lower(),
            "model_id": str(snap.get("model_id") or "").strip(),
            "light_model_id": str(snap.get("light_model_id") or "").strip(),
            "thinking_level": str(snap.get("thinking_level") or "low").strip().lower(),
            "low_token_mode": bool(snap.get("low_token_mode", False)),
            "light_fallback_active": is_fb,
            "is_light_fallback": is_fb,
            "fallback_reason": str(snap.get("fallback_reason") or "").strip(),
            "supported_modalities": mod_list,
            "context_limit_tokens": int(snap.get("context_limit_tokens", 131072) or 131072),
        }
    return None


def substrate_snapshot_from_dict(
    raw: Optional[SubstrateSnapshot | Mapping[str, Any]],
) -> Optional[SubstrateSnapshot]:
    """Hydrates a `SubstrateSnapshot` from a persisted dict (or returns it if already typed)."""
    if raw is None:
        return None
    if isinstance(raw, SubstrateSnapshot):
        return raw
    if not isinstance(raw, Mapping):
        return None
    provider_id = str(raw.get("provider_id") or "").strip().lower()
    model_id = str(raw.get("model_id") or "").strip()
    if not provider_id and not model_id:
        return None
    return SubstrateSnapshot.from_dict(raw)


def _describe_substrate_mode(snap: SubstrateSnapshot, *, include_reason: bool = False) -> str:
    norm_reason = normalize_fallback_reason(snap.fallback_reason)
    if include_reason and snap.light_fallback_active:
        if norm_reason == "http_429_quota":
            return "HTTP 429 quota fallback"
        if norm_reason == "low_token_mode" or snap.low_token_mode:
            return "low-token-mode"
        if snap.fallback_reason:
            return f"fallback: {snap.fallback_reason}"
        return "light-model fallback"
    if include_reason and snap.low_token_mode:
        return f"{snap.thinking_level}, low-token-mode"
    return str(snap.thinking_level or "low")


def format_substrate_transition_notice(
    prev: SubstrateSnapshot,
    curr: SubstrateSnapshot,
    *,
    reason_override: str = "",
) -> str:
    """Formats a concise 1-line `[SUBSTRATE TRANSITION: ...]` turn notice."""
    prev_label = f"{prev.provider_id}/{prev.model_id} ({_describe_substrate_mode(prev, include_reason=False)})"
    if reason_override:
        curr_desc = reason_override.strip()
    else:
        curr_desc = _describe_substrate_mode(curr, include_reason=True)
    curr_label = f"{curr.provider_id}/{curr.model_id} ({curr_desc})"
    return (
        f"[SUBSTRATE TRANSITION: Light Source shifted from {prev_label} to {curr_label}. "
        "Persistent Prism (MemPalace, Mirrors, Identity) unchanged.]"
    )


def diff_substrate_snapshots(
    prev: Optional[SubstrateSnapshot],
    curr: Optional[SubstrateSnapshot],
    *,
    reason_override: str = "",
) -> Optional[Dict[str, Any]]:
    """Diffs `(provider_id, model_id, thinking_level, light_fallback_active, low_token_mode)`.

    Returns `None` when snapshots are unchanged (0 extra tokens), or a structured delta dict
    containing `changed_fields`, `from`, `to`, `reason`, and `notice`.
    """
    if prev is None or curr is None:
        return None

    tracked: Tuple[Tuple[str, Any, Any], ...] = (
        ("provider_id", (prev.provider_id or "").strip().lower(), (curr.provider_id or "").strip().lower()),
        ("model_id", (prev.model_id or "").strip(), (curr.model_id or "").strip()),
        ("thinking_level", (prev.thinking_level or "low").strip().lower(), (curr.thinking_level or "low").strip().lower()),
        ("is_light_fallback", bool(prev.light_fallback_active), bool(curr.light_fallback_active)),
        ("low_token_mode", bool(prev.low_token_mode), bool(curr.low_token_mode)),
    )
    changed = [field_name for field_name, old_val, new_val in tracked if old_val != new_val]
    if not changed:
        return None

    norm_reason = normalize_fallback_reason(curr.fallback_reason)
    if reason_override:
        reason = reason_override.strip()
    elif "is_light_fallback" in changed and curr.light_fallback_active:
        reason = norm_reason or "light_fallback"
    elif "low_token_mode" in changed:
        reason = "low_token_mode_enabled" if curr.low_token_mode else "low_token_mode_disabled"
    elif changed == ["thinking_level"]:
        reason = f"thinking_level:{prev.thinking_level}->{curr.thinking_level}"
    else:
        reason = "substrate_reconfigured"

    notice = format_substrate_transition_notice(prev, curr, reason_override=reason_override)
    return {
        "changed_fields": changed,
        "from": prev.to_dict(),
        "to": curr.to_dict(),
        "reason": reason,
        "notice": notice,
    }


# ---------------------------------------------------------------------------
# Modality Fidelity & Media Culling Qualifiers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModalityFidelityRecord:
    """Lightweight provenance record for non-text sensory inputs."""

    input_type: str  # "audio" | "image" | "pdf" | "file"
    channel: str  # "LOCAL_GUI" | "WhatsApp" | "Media_read" | ...
    ingestion_mode: str  # "native_multimodal" | "local_stt_fallback" | "stripped_unsupported"
    engine: str = ""  # e.g., "faster-whisper/tiny.en", "native", "none"
    prosody_preserved: bool = False
    filename: str = ""
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "input_type": str(self.input_type or "unknown"),
            "channel": str(self.channel or "LOCAL_GUI"),
            "ingestion_mode": str(self.ingestion_mode or "native_multimodal"),
            "engine": str(self.engine or ""),
            "prosody_preserved": bool(self.prosody_preserved),
        }
        if self.filename:
            out["filename"] = str(self.filename)
        if self.reason:
            out["reason"] = str(self.reason)
        return out


def format_modality_fidelity_qualifier(record: ModalityFidelityRecord) -> str:
    """Returns a 1-line `[Perceptual Fidelity: ...]` qualifier, or '' for native multimodal."""
    mode = str(record.ingestion_mode or "").strip().lower()
    if mode == "native_multimodal":
        return ""

    if mode == "local_stt_fallback":
        engine = str(record.engine or "tiny.en").strip()
        short_engine = engine.split("/")[-1] if "/" in engine else engine
        if not short_engine:
            short_engine = "tiny.en"
        return (
            f"[Perceptual Fidelity: Voice message transcribed via LocalSTT ({short_engine}); "
            "vocal prosody/tone unavailable]"
        )

    # stripped_unsupported or degraded fallback
    in_type = str(record.input_type or "media").strip().lower()
    reason_suffix = f" ({record.reason})" if record.reason else ""
    if in_type == "audio":
        return (
            f"[Perceptual Fidelity: Audio attachment stripped{reason_suffix}; "
            "vocal prosody/tone and spoken content unavailable]"
        )
    if in_type == "image":
        return (
            f"[Perceptual Fidelity: Image attachment stripped{reason_suffix}; "
            "visual details unavailable]"
        )
    if in_type in ("pdf", "document", "file"):
        return (
            f"[Perceptual Fidelity: Document attachment stripped{reason_suffix}; "
            "file visual/raw contents unavailable]"
        )
    return f"[Perceptual Fidelity: Media attachment stripped{reason_suffix}; raw sensory content unavailable]"


def format_media_culling_qualifier(
    culled_count: int,
    media_types: Sequence[str] = (),
) -> str:
    """Returns a concise 1-line qualifier when `_cull_old_media()` evicts earlier media."""
    count = int(culled_count or 0)
    if count <= 0:
        return ""
    clean_types = sorted({str(t).strip().lower() for t in (media_types or ()) if str(t).strip()})
    type_clause = f" ({', '.join(clean_types)})" if clean_types else ""
    noun = "attachment" if count == 1 else "attachments"
    return (
        f"[Perceptual Fidelity: {count} older media {noun}{type_clause} culled from active history; "
        "do not confabulate unseen details]"
    )


# ---------------------------------------------------------------------------
# Instrument & Channel Ground-Truth Visibility
# ---------------------------------------------------------------------------
def build_channel_ground_truth(
    instrument_health: Optional[Mapping[str, Any]],
    *,
    fts_status: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Explicitly separates `observed_empty` from `unobserved_or_filtered` channels & indices."""
    inst = dict(instrument_health) if isinstance(instrument_health, Mapping) else {}
    observed_empty = [
        str(c) for c in (inst.get("observed_empty") or []) if str(c).strip()
    ]
    unobserved_or_filtered: List[Dict[str, Any]] = []
    raw_unobs = inst.get("unobserved_or_filtered")
    if isinstance(raw_unobs, list):
        for item in raw_unobs:
            if isinstance(item, Mapping):
                unobserved_or_filtered.append({
                    "channel": str(item.get("channel") or "unknown"),
                    "status": str(item.get("status") or "unobserved"),
                    "detail": str(item.get("detail") or "")[:160],
                })

    # If caller passed a basic Step 05 snapshot without explicit lists, derive safely
    if not unobserved_or_filtered:
        for sensor in inst.get("stale_sensors") or []:
            unobserved_or_filtered.append({
                "channel": str(sensor),
                "status": "sync_degraded",
                "detail": f"{sensor} reported sync/runtime degradation",
            })
        for anom in inst.get("anomalies") or []:
            anom_s = str(anom)
            low = anom_s.lower()
            if "whitelist" in low or "mention" in low or "unwatched" in low:
                ch = "email" if "email" in low else ("whatsapp" if "whatsapp" in low else ("chatroom" if "chatroom" in low else "channel"))
                st = "mention_only" if ("mention" in low or "unwatched" in low) else "filtered"
                unobserved_or_filtered.append({
                    "channel": ch,
                    "status": st,
                    "detail": anom_s[:160],
                })

    index_health: Dict[str, Any] = {
        "fts_available": True,
        "fts_lag": 0,
        "status": "synced",
    }
    if isinstance(fts_status, Mapping):
        fts_avail = bool(fts_status.get("fts_available", True))
        fts_count = int(fts_status.get("fts_count", 0) or 0)
        chroma_count = int(fts_status.get("chroma_count", 0) or 0)
        lag = max(0, chroma_count - fts_count) if (fts_avail and chroma_count > fts_count) else 0
        if not fts_avail:
            idx_status = "unavailable"
            unobserved_or_filtered.append({
                "channel": "mempalace_fts",
                "status": "index_lagged",
                "detail": "FTS5 lexical index unavailable; dense-only search active",
            })
        elif lag > 0:
            idx_status = "index_lagged"
            unobserved_or_filtered.append({
                "channel": "mempalace_fts",
                "status": "index_lagged",
                "detail": f"FTS5 index lags canonical store by {lag} drawer(s)",
            })
        else:
            idx_status = "synced"
        index_health = {
            "fts_available": fts_avail,
            "fts_count": fts_count,
            "chroma_count": chroma_count,
            "fts_lag": lag,
            "status": idx_status,
        }

    return {
        "observed_empty": sorted(set(observed_empty)),
        "unobserved_or_filtered": unobserved_or_filtered,
        "index_health": index_health,
        "sync_errors": int(inst.get("sync_errors", 0) or 0),
        "mention_only_channels": int(inst.get("mention_only_channels", 0) or 0),
    }


# ---------------------------------------------------------------------------
# Unified Turn Mind-Trace & In-Memory Ring Buffer
# ---------------------------------------------------------------------------
def sanitize_near_misses(
    near_misses: Iterable[Mapping[str, Any]],
    *,
    query_text: str = "",
    limit: int = DEFAULT_NEAR_MISS_LIMIT,
    preview_max_chars: int = DEFAULT_PREVIEW_MAX_CHARS,
) -> List[Dict[str, Any]]:
    """Clamps near-miss candidates and redacts previews via `extract_query_centered_snippet`."""
    cap = max(0, int(limit))
    p_cap = max(20, int(preview_max_chars))
    cleaned: List[Dict[str, Any]] = []
    for item in near_misses or ():
        if len(cleaned) >= cap:
            break
        if not isinstance(item, Mapping):
            continue
        raw_prev = str(item.get("preview") or item.get("content") or "")
        if query_text:
            snippet = extract_query_centered_snippet(raw_prev, query_text, max_len=p_cap)
        else:
            flat = " ".join(raw_prev.split())
            snippet = flat if len(flat) <= p_cap else (flat[: max(1, p_cap - 3)].rstrip() + "...")
        entry: Dict[str, Any] = {
            "drawer_id": str(item.get("drawer_id") or ""),
            "dense_sim": round(float(item.get("dense_sim", item.get("score", 0.0)) or 0.0), 4),
            "bm25_hit": bool(item.get("bm25_hit", False)),
            "preview": snippet,
        }
        if item.get("excluded"):
            entry["excluded"] = True
        if "potential" in item and item.get("potential") is not None:
            entry["potential"] = round(float(item["potential"]), 4)
        cleaned.append(entry)
    return cleaned


@dataclass
class PerceptionTrace:
    """Structured per-turn mind-trace captured in memory (zero DB tables, zero touch_drawers)."""

    turn_id: str
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    turn_kind: str = "user"
    substrate: Dict[str, Any] = field(default_factory=dict)
    modality_fidelity: List[Dict[str, Any]] = field(default_factory=list)
    priming_gate: Dict[str, Any] = field(default_factory=dict)
    prospective_attractors: Dict[str, Any] = field(default_factory=dict)
    active_organs: List[Dict[str, Any]] = field(default_factory=list)
    dynamic_byte_breakdown: Dict[str, int] = field(default_factory=dict)
    truncations: Dict[str, Any] = field(default_factory=dict)
    channel_health: Dict[str, Any] = field(default_factory=dict)

    def to_dict(
        self,
        *,
        include_near_misses: bool = True,
        compact: bool = False,
    ) -> Dict[str, Any]:
        priming = copy.deepcopy(self.priming_gate) if isinstance(self.priming_gate, dict) else {}
        if not include_near_misses:
            priming.pop("near_misses", None)
        elif compact and isinstance(priming.get("near_misses"), list):
            priming["near_misses"] = sanitize_near_misses(
                priming["near_misses"],
                limit=len(priming["near_misses"]),
                preview_max_chars=LOW_TOKEN_PREVIEW_MAX_CHARS,
            )

        return {
            "turn_id": self.turn_id,
            "timestamp_utc": self.timestamp_utc,
            "turn_kind": self.turn_kind,
            "substrate": copy.deepcopy(self.substrate),
            "modality_fidelity": copy.deepcopy(self.modality_fidelity),
            "priming_gate": priming,
            "prospective_attractors": copy.deepcopy(self.prospective_attractors),
            "active_organs": copy.deepcopy(self.active_organs),
            "dynamic_byte_breakdown": copy.deepcopy(self.dynamic_byte_breakdown),
            "truncations": copy.deepcopy(self.truncations),
            "channel_health": copy.deepcopy(self.channel_health),
        }


class PerceptionTraceBuffer:
    """Strictly in-memory per-orchestrator ring buffer (`maxlen=5`, `maxlen=2` in low-token-mode).

    Zero disk persistence, zero SQLite tables, zero `touch_drawers()` side-effects.
    """

    def __init__(self, agent_id: str, maxlen: int = DEFAULT_TRACE_BUFFER_SIZE) -> None:
        self.agent_id = str(agent_id or "default")
        self._lock = threading.RLock()
        self._maxlen = max(1, min(20, int(maxlen or DEFAULT_TRACE_BUFFER_SIZE)))
        self._entries: Deque[Dict[str, Any]] = deque(maxlen=self._maxlen)
        self._seq = 0

    @property
    def maxlen(self) -> int:
        with self._lock:
            return self._maxlen

    def set_maxlen(self, new_maxlen: int) -> None:
        bounded = max(1, min(20, int(new_maxlen or DEFAULT_TRACE_BUFFER_SIZE)))
        with self._lock:
            if bounded == self._maxlen:
                return
            self._maxlen = bounded
            kept = list(self._entries)[-bounded:]
            self._entries = deque(kept, maxlen=bounded)

    def next_turn_id(self) -> str:
        with self._lock:
            self._seq += 1
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            return f"turn_{stamp}_{self._seq:04d}"

    def record(self, trace: PerceptionTrace | Mapping[str, Any]) -> Dict[str, Any]:
        if isinstance(trace, PerceptionTrace):
            payload = trace.to_dict(include_near_misses=True, compact=False)
        elif isinstance(trace, Mapping):
            payload = copy.deepcopy(dict(trace))
            if not payload.get("turn_id"):
                payload["turn_id"] = self.next_turn_id()
            if not payload.get("timestamp_utc"):
                payload["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        else:
            raise TypeError(f"Unsupported trace payload type: {type(trace).__name__}")

        with self._lock:
            self._entries.append(payload)
            return copy.deepcopy(payload)

    def update_latest(self, **updates: Any) -> Optional[Dict[str, Any]]:
        """Merges post-turn updates (e.g. 429 fallback, media culling, cache-miss tokens) into latest trace."""
        with self._lock:
            if not self._entries:
                return None
            latest = self._entries[-1]
            for key, val in updates.items():
                if val is None:
                    continue
                if key == "modality_fidelity" and isinstance(val, list):
                    existing = latest.get("modality_fidelity")
                    if not isinstance(existing, list):
                        existing = []
                    latest["modality_fidelity"] = existing + copy.deepcopy(val)
                elif key in ("substrate", "truncations", "priming_gate", "prospective_attractors", "channel_health", "dynamic_byte_breakdown", "dialectical_memory") and isinstance(val, Mapping):
                    existing = latest.get(key)
                    if not isinstance(existing, dict):
                        existing = {}
                    merged = dict(existing)
                    for sub_k, sub_v in val.items():
                        if sub_k.endswith("_count") and isinstance(sub_v, int) and isinstance(merged.get(sub_k), int):
                            merged[sub_k] = merged[sub_k] + sub_v
                        else:
                            merged[sub_k] = copy.deepcopy(sub_v)
                    latest[key] = merged
                else:
                    latest[key] = copy.deepcopy(val)
            return copy.deepcopy(latest)

    def get(
        self,
        turn_offset: int = 0,
        *,
        include_near_misses: bool = True,
        compact: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Returns a deep copy of the trace at `turn_offset` (0 = most recent, 1 = previous)."""
        off = int(turn_offset or 0)
        if off < 0:
            return None
        with self._lock:
            if off >= len(self._entries):
                return None
            idx = len(self._entries) - 1 - off
            entry = copy.deepcopy(self._entries[idx])

        priming = entry.get("priming_gate")
        if isinstance(priming, dict):
            if not include_near_misses:
                priming.pop("near_misses", None)
            elif compact and isinstance(priming.get("near_misses"), list):
                priming["near_misses"] = sanitize_near_misses(
                    priming["near_misses"],
                    limit=len(priming["near_misses"]),
                    preview_max_chars=LOW_TOKEN_PREVIEW_MAX_CHARS,
                )
        return entry

    def list_recent(
        self,
        limit: Optional[int] = None,
        *,
        include_near_misses: bool = True,
        compact: bool = False,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            n = len(self._entries)
        count = n if limit is None else min(n, max(0, int(limit)))
        return [
            item
            for off in range(count)
            if (item := self.get(off, include_near_misses=include_near_misses, compact=compact)) is not None
        ]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
