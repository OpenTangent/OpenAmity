"""Tier 0 Pillar 7 Mind Organ: `DefaultPlaybookOrgan` (`CognitivePlaybookProvider`).

Operates strictly through its capability-scoped `OrganRuntime`
(`memory_read`, `memory_write`, `deliberation`) — NEVER retains a raw `AmityOrchestrator`.

Responsibilities:
- Renders the agent's Layer 0.5 Cognitive Playbook (`playbook.json`) including the
  reserved Active Epistemic Blind Spots slot (`<= 400` bytes normal, `<= 200` in
  `low-token-mode`) within the hard `2048` UTF-8 byte ceiling (`1024` in
  `low-token-mode`).
- Returns `""` when zero active rules and zero active blind spots exist so nominal
  wake adds zero clutter.
- Injected strictly inside `[OPENAMITY_MEMORY_BEGIN]...[OPENAMITY_MEMORY_END]` by
  `CognitiveOrganHost` -> `prompt_context.py`, preserving 100% static KV-cache prefix
  invariance.
- Exposes `get_due_reviews()` for low-fatigue contemplative pulses / Shadow Mirror
  cycles without bloating Beat 1-3 sleep.
"""

from __future__ import annotations

from typing import Any, Dict, List

from core.cognitive_organ import (
    CognitivePlaybookProvider,
    OrganContext,
    OrganOutput,
)
from core.cognitive_playbook import DEFAULT_MAX_BYTES, LOW_TOKEN_MAX_BYTES


def _clamp_utf8_bytes(text: str, max_bytes: int) -> str:
    if not text or max_bytes <= 0:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    if max_bytes <= 3:
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    return encoded[: max_bytes - 3].decode("utf-8", errors="ignore").rstrip() + "..."


class DefaultPlaybookOrgan(CognitivePlaybookProvider):
    """Pillar 7 CognitivePlaybookProvider rendering per-agent Layer 0.5 Playbook heuristics."""

    organ_id = "rsi_playbook_experiments"
    organ_type = "playbook"
    priority = 20
    required_capabilities = ("memory_read", "memory_write", "deliberation")
    low_token_behavior = "compact"
    max_wake_chars = DEFAULT_MAX_BYTES

    def render_playbook(self, ctx: OrganContext) -> OrganOutput | str:
        """Renders the Layer 0.5 Playbook (`""` when empty or disabled)."""
        rt = self.runtime
        if rt is None:
            return ""
        if not bool(rt.get_setting("core.rsi.playbook_enabled", True)):
            return ""

        raw_cap = rt.get_setting("core.rsi.playbook_max_bytes", DEFAULT_MAX_BYTES)
        try:
            configured_cap = max(256, min(DEFAULT_MAX_BYTES, int(raw_cap or DEFAULT_MAX_BYTES)))
        except (TypeError, ValueError):
            configured_cap = DEFAULT_MAX_BYTES

        eff_cap = (
            min(LOW_TOKEN_MAX_BYTES, max(128, configured_cap // 2))
            if ctx.low_token_mode
            else configured_cap
        )
        rendered = rt.render_playbook(
            low_token_mode=bool(ctx.low_token_mode),
            max_bytes=configured_cap,
        )
        if not isinstance(rendered, str) or not rendered.strip():
            return ""
        return _clamp_utf8_bytes(rendered.strip(), eff_cap)

    def render_heuristics(self, ctx: OrganContext, max_chars: int) -> str:
        """Pillar 7 `CognitivePlaybookProvider` wake hook delegating to `render_playbook`."""
        res = self.render_playbook(ctx)
        text = res.wake_fragment if isinstance(res, OrganOutput) else str(res or "")
        text = text.strip()
        if not text:
            return ""
        byte_cap = LOW_TOKEN_MAX_BYTES if ctx.low_token_mode else DEFAULT_MAX_BYTES
        text = _clamp_utf8_bytes(text, byte_cap)
        if max_chars > 0 and len(text) > max_chars:
            if max_chars <= 3:
                return text[:max_chars]
            return text[: max_chars - 3].rstrip() + "..."
        return text

    def get_due_reviews(self) -> List[Dict[str, Any]]:
        """Returns Playbook rules whose `cycles_elapsed >= review_after_cycles` (`under_review`)."""
        rt = self.runtime
        if rt is None:
            return []
        if not bool(rt.get_setting("core.rsi.playbook_enabled", True)):
            return []
        return rt.get_playbook_due_reviews()
