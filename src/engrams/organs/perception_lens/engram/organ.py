"""Tier 0 Pillar 7 Engram: Unified Turn Mind-Trace `PerceptionLens`.

Strictly operates through its capability-scoped `OrganRuntime` (`memory_read`) —
never receives a raw `AmityOrchestrator`, never writes SQLite tables, never calls
`touch_drawers()`, and emits 0 baseline waking/turn tokens.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Optional

from core.cognitive_organ import MemoryLens, OrganContext, OrganOutput
from core.perception import (
    DEFAULT_NEAR_MISS_LIMIT,
    DEFAULT_PREVIEW_MAX_CHARS,
    LOW_TOKEN_PREVIEW_MAX_CHARS,
    sanitize_near_misses,
)


class PerceptionLens(MemoryLens):
    """Pillar 7 `MemoryLens` populating the host agent's in-memory `PerceptionTraceBuffer`."""

    organ_id = "perception_lens"
    organ_type = "memory_lens"
    priority = 5
    required_capabilities = ("memory_read",)
    low_token_behavior = "compact"
    max_wake_chars = 0

    def pre_turn_prime(self, ctx: OrganContext, user_text: str) -> OrganOutput:
        """Populates `PerceptionTraceBuffer` with zero baseline prompt tokens and zero `touch_drawers()`."""
        rt = self.runtime
        if rt is None:
            return OrganOutput(turn_priming_fragment="", telemetry_metrics={})

        snap = rt.get_perception_snapshot()
        if not isinstance(snap, dict) or not snap:
            return OrganOutput(turn_priming_fragment="", telemetry_metrics={})

        raw_nm_limit = rt.get_setting("core.perception.near_miss_limit", DEFAULT_NEAR_MISS_LIMIT)
        try:
            nm_limit = max(0, min(10, int(raw_nm_limit)))
        except (TypeError, ValueError):
            nm_limit = DEFAULT_NEAR_MISS_LIMIT
        preview_cap = LOW_TOKEN_PREVIEW_MAX_CHARS if ctx.low_token_mode else DEFAULT_PREVIEW_MAX_CHARS

        priming = snap.get("priming_gate")
        if isinstance(priming, dict) and isinstance(priming.get("near_misses"), list):
            priming = dict(priming)
            priming["near_misses"] = sanitize_near_misses(
                priming["near_misses"],
                query_text=user_text or "",
                limit=nm_limit,
                preview_max_chars=preview_cap,
            )
            snap["priming_gate"] = priming

        snap["turn_kind"] = ctx.turn_kind
        recorded = rt.record_perception_trace(snap)

        priming_fired = 1 if isinstance(priming, dict) and priming.get("fired") else 0
        near_miss_count = len(priming.get("near_misses") or []) if isinstance(priming, dict) else 0
        fidelity_count = len(snap.get("modality_fidelity") or [])
        return OrganOutput(
            turn_priming_fragment="",
            telemetry_metrics={
                "recorded": 1 if recorded is not None else 0,
                "priming_fired": priming_fired,
                "near_miss_count": near_miss_count,
                "modality_fidelity_count": fidelity_count,
            },
        )

    def on_post_turn_trace(self, ctx: OrganContext) -> Optional[OrganOutput]:
        """Merges post-turn updates (429 fallback, media culling, cache-miss tokens) into latest trace."""
        rt = self.runtime
        if rt is None:
            return None

        updates = rt.get_post_turn_perception_updates()
        updated = None
        if isinstance(updates, dict) and updates:
            updated = rt.update_latest_perception_trace(updates)

        trunc = updates.get("truncations") if isinstance(updates, dict) else {}
        sub = updates.get("substrate") if isinstance(updates, dict) else {}
        metrics: Dict[str, Any] = {
            "post_turn_updated": 1 if updated is not None else 0,
            "media_culled_count": int((trunc or {}).get("media_culled_count", 0) or 0),
            "media_stripped_count": int((trunc or {}).get("media_stripped_count", 0) or 0),
            "cache_miss_tokens": int((sub or {}).get("contemplate_cache_miss_tokens", 0) or 0),
        }
        return OrganOutput(telemetry_metrics=metrics)

    @staticmethod
    def format_trace_output(
        trace: Optional[Mapping[str, Any]],
        *,
        include_near_misses: bool = True,
        compact: bool = False,
    ) -> str:
        """Formats a `PerceptionTrace` dict deterministically for `MemPalace_inspect_perception`."""
        if not isinstance(trace, Mapping):
            return json.dumps({"status": "empty", "message": "No perception trace recorded yet."}, indent=2)
        payload = dict(trace)
        priming = payload.get("priming_gate")
        if isinstance(priming, dict):
            priming = dict(priming)
            if not include_near_misses:
                priming.pop("near_misses", None)
            elif compact and isinstance(priming.get("near_misses"), list):
                priming["near_misses"] = sanitize_near_misses(
                    priming["near_misses"],
                    limit=len(priming["near_misses"]),
                    preview_max_chars=LOW_TOKEN_PREVIEW_MAX_CHARS,
                )
            payload["priming_gate"] = priming
        return json.dumps(payload, indent=2, ensure_ascii=False, default=str)
