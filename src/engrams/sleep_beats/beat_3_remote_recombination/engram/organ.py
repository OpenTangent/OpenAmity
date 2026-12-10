"""Tier 0 Pillar 7 ConsolidationBeat: Beat 3 — Remote-Bridge Recombination.

Runs at most once per full/circadian sleep (skipping rapid mid-day fatigue resets,
emergency 100%-fatigue recovery resets when `beat3_on_emergency=False`, `low-token-mode`,
and Step 5 `conserve`/`cap_reached` household budget postures). Always presents an
explicit anti-performance null-pass option so the agent never fabricates forced metaphors.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.cognitive_organ import ConsolidationBeat, OrganOutput


class RemoteBridgeRecombinationBeat(ConsolidationBeat):
    """Divergent silent synthesis over distant cross-session semantic bridges & open tensions."""

    organ_id = "beat_3_remote_recombination"
    organ_type = "consolidation_beat"
    priority = 30
    beat_order = 3
    required_capabilities = ("memory_read", "memory_write")
    low_token_behavior = "skip"

    def _get_sleep_setting(self, ctx: Any, key: str, default: Any) -> Any:
        cfg = getattr(ctx, "sleep_settings", None)
        if isinstance(cfg, dict) and key in cfg:
            return cfg[key]
        rt = self.runtime
        if rt is not None:
            val = rt.get_setting(f"core.sleep.{key}", default)
            if val is not None:
                return val
        return default

    def should_run(self, ctx: Any) -> bool:
        if not bool(self._get_sleep_setting(ctx, "beat3_enabled", True)):
            return False

        # Never run under low-token-mode
        if bool(getattr(ctx, "low_token_mode", False)):
            return False
        if self.runtime is not None and self.runtime.get_low_token_mode():
            return False

        # Respect Step 5 rolling household budget posture
        posture = str(getattr(ctx, "budget_posture", "unbounded") or "unbounded").strip().lower()
        if posture in ("conserve", "cap_reached"):
            return False

        # At most once per full/circadian sleep
        if bool(getattr(ctx, "beat3_already_ran_this_sleep", False)):
            return False

        is_emergency = bool(getattr(ctx, "is_emergency_sleep", False))
        beat3_on_emergency = bool(self._get_sleep_setting(ctx, "beat3_on_emergency", False))
        if is_emergency:
            if not beat3_on_emergency:
                return False
        else:
            # Skip rapid mid-day fatigue resets / pre-pause consolidations
            if not bool(getattr(ctx, "is_full_sleep", False)):
                return False

        payload = getattr(ctx, "recombination_payload", None)
        if payload is None:
            return False
        if getattr(payload, "graph_pass_error", None):
            return False

        has_material = (
            payload.has_recombination_material()
            if hasattr(payload, "has_recombination_material")
            else bool(
                isinstance(payload, dict)
                and (payload.get("novel_bridges") or payload.get("dialectical_tensions"))
            )
        )
        return bool(has_material)

    def build_beat_prompt(self, ctx: Any) -> str:
        payload = getattr(ctx, "recombination_payload", None)
        data: Dict[str, Any] = (
            payload.to_dict()
            if hasattr(payload, "to_dict")
            else (dict(payload) if isinstance(payload, dict) else {})
        )
        bridges = data.get("novel_bridges") or []
        tensions = data.get("dialectical_tensions") or []
        decay_headline = str(data.get("decay_headline") or "").strip()

        lines: List[str] = [
            "3. Beat 3 — Divergent Remote-Bridge Recombination (Silent Reflection):",
        ]
        if decay_headline:
            lines.append(f"Graph Decay Context: {decay_headline}")

        if bridges:
            lines.append("Newly Discovered Distant Cross-Session Semantic Bridges:")
            for idx, b in enumerate(bridges, 1):
                da = b.get("drawer_a", "?")
                db = b.get("drawer_b", "?")
                wa = b.get("wing_a", "default")
                wb = b.get("wing_b", "default")
                dt_a = b.get("date_a") or "unknown-date"
                dt_b = b.get("date_b") or "unknown-date"
                sim = float(b.get("cosine_sim", 0.0) or 0.0)
                nov = float(b.get("novelty_score", 0.0) or 0.0)
                ex_a = str(b.get("excerpt_a") or "").strip()
                ex_b = str(b.get("excerpt_b") or "").strip()
                fading_note = " [fading-drawer rescue]" if b.get("connected_to_fading_drawer") else ""
                lines.append(
                    f"   {idx}. Drawer #{da} ({wa}, {dt_a}) <-> Drawer #{db} ({wb}, {dt_b}) "
                    f"[sim={sim:.2f}, novelty={nov:.2f}{fading_note}]"
                )
                if ex_a:
                    lines.append(f"      A: {ex_a}")
                if ex_b:
                    lines.append(f"      B: {ex_b}")

        if tensions:
            lines.append("Open High-Weight Dialectical Contradictions:")
            for idx, t in enumerate(tensions, 1):
                src = t.get("source", "?")
                dst = t.get("target", "?")
                w = float(t.get("weight", 0.0) or 0.0)
                rat = str(t.get("rationale") or "").strip()
                rat_str = f" — {rat}" if rat else ""
                lines.append(f"   {idx}. Drawer #{src} contradicts Drawer #{dst} (w={w:.2f}){rat_str}")

        lines.extend([
            "",
            "Reflective Question: Do these unexpected distant links or unresolved tensions expose "
            "a hidden pattern, a flaw in an assumption, a new metaphor, or a question worth carrying "
            "into waking life? If none is genuinely illuminating, pass silently without writing anything.",
            "",
            "Allowed Sleep-Exempt Outputs ONLY (strictly optional — zero writes is encouraged when nothing genuine emerges):",
            "   - MemPalace_add_memory(wing='sanctuary', room='synthesis', content='...') for a durable insight.",
            "   - MemPalace_add_short_term(content='...', tag='waking_intuition') for at most 1 protected waking carryover intuition.",
            "   - MemPalace_link_dialectic(...) to connect or reframe a dialectical tension.",
            "   - Inquiry_manage(action='open', question='...', domain='self|ethics|existence|perception|epistemology|custom', sphere_level=1..10, status='germinating', summary='...') to seed a genuine long-horizon question sparked by these bridges.",
            "Do NOT rehash Beat 1 facts, do NOT start new tasks, and NEVER invoke Speaker_* or any non-sleep-exempt tool.",
        ])
        return "\n".join(lines)

    def on_beat_complete(self, ctx: Any, summary: str) -> Optional[OrganOutput]:
        completed = getattr(ctx, "completed_beats", None)
        if isinstance(completed, list) and self.organ_id not in completed:
            completed.append(self.organ_id)
        if hasattr(ctx, "beat3_already_ran_this_sleep"):
            try:
                ctx.beat3_already_ran_this_sleep = True
            except Exception:
                pass
        return OrganOutput(
            telemetry_metrics={
                "beat_order": self.beat_order,
                "completed": 1,
                "null_pass": 1 if str(summary or "").strip().lower() == "null_pass" else 0,
            }
        )
