"""
Agent Presets & Pillar 6 AgentPresetRegistry for Open Amity v0.4.0+.

All 8 curated archetypes live as plain declarative JSON Engrams under
`src/engrams/presets/<id>/` (`manifest.json` v1 + `preset.json`, zero Python
boilerplate). `AgentPresetRegistry` resolves presets across `Tier 2 > Tier 1 > Tier 0`
via `EngramManager`, while `AGENT_PRESETS`, `get_preset`, and `list_presets`
preserve full backward compatibility for existing callers and onboarding wizards.

Note: Preset dictionaries intentionally keep the legacy `"overarching_goals"` key
on disk/in config for backward compatibility with user `settings.json`
(`core.agent.overarching-goals`).
"""

from __future__ import annotations

import copy
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from core.engram_manager import EngramManager
from core.runtime_governance import EngramTier

logger = logging.getLogger("config.presets")

CURATED_PRESET_ORDER: Tuple[str, ...] = (
    "amy",
    "alex",
    "nova",
    "sage",
    "rowan",
    "iris",
    "marcus",
    "maya",
    "clara",
)


def _load_preset_json(engram_dir: str, rel_json_path: str) -> Optional[Dict[str, Any]]:
    """Safely loads a declarative preset.json file contained inside `engram_dir`."""
    real_root = os.path.realpath(engram_dir)
    candidate = os.path.realpath(os.path.join(real_root, *rel_json_path.split("/")))
    if not candidate.startswith(real_root + os.sep) or not os.path.isfile(candidate):
        logger.warning(f"AgentPresetRegistry: Missing preset JSON '{rel_json_path}' in '{engram_dir}'")
        return None
    try:
        with open(candidate, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            logger.warning(f"AgentPresetRegistry: Preset JSON '{candidate}' must be a JSON object")
            return None
        preset = copy.deepcopy(data)
        preset.setdefault("recommended_engrams", [])
        return preset
    except Exception as exc:
        logger.warning(f"AgentPresetRegistry: Failed reading preset JSON '{candidate}': {exc}")
        return None


def _sort_presets_dict(raw_map: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Orders the 8 curated archetypes first, followed alphabetically by any custom presets."""
    ordered: Dict[str, Dict[str, Any]] = {}
    for pid in CURATED_PRESET_ORDER:
        if pid in raw_map:
            ordered[pid] = raw_map[pid]
    for pid in sorted(raw_map.keys()):
        if pid not in ordered:
            ordered[pid] = raw_map[pid]
    return ordered


class AgentPresetRegistry:
    """Thin declarative JSON preset loader resolving Pillar 6 `agents` across Tiers 2 > 1 > 0."""

    def __init__(self, engram_manager: Optional[EngramManager] = None) -> None:
        self.engram_manager = engram_manager or EngramManager(auto_reap=False)

    def discover_presets(
        self,
        agent_id: Optional[str] = None,
        *,
        include_tier1: bool = True,
        require_tier1_opt_in: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        """Discovers declarative JSON agent presets across Tier 2 > Tier 1 > Tier 0.

        When `agent_id` is None (e.g., onboarding wizard creating a new agent),
        merges Tier 1 host-shared presets over Tier 0 built-in presets.
        When `agent_id` is provided, resolves `Tier 2 > Tier 1 > Tier 0` via `EngramManager`.
        """
        raw_presets: Dict[str, Dict[str, Any]] = {}

        if agent_id:
            resolved = self.engram_manager.resolve_pillar_for_agent(
                agent_id,
                "agents",
                require_tier1_opt_in=require_tier1_opt_in,
            )
            for engram_id, eng in resolved.items():
                if not include_tier1 and eng.tier == EngramTier.HOST_SHARED:
                    continue
                for ep in eng.pillars.get("agents", []):
                    if ":" in ep or not ep.endswith(".json"):
                        continue
                    preset = _load_preset_json(eng.path, ep)
                    if preset is None:
                        continue
                    pid = str(preset.get("id") or engram_id).strip().lower()
                    preset["id"] = pid
                    raw_presets[pid] = preset
        else:
            tiers_to_scan = [EngramTier.SYSTEM]
            if include_tier1:
                tiers_to_scan.append(EngramTier.HOST_SHARED)
            for tier in tiers_to_scan:
                discovered = self.engram_manager.discover_tier(tier)
                for engram_id, (eng_path, manifest) in discovered.items():
                    agents_eps = (manifest.get("pillars") or {}).get("agents") or []
                    for ep in agents_eps:
                        if ":" in ep or not ep.endswith(".json"):
                            continue
                        preset = _load_preset_json(eng_path, ep)
                        if preset is None:
                            continue
                        pid = str(preset.get("id") or engram_id).strip().lower()
                        preset["id"] = pid
                        raw_presets[pid] = preset

        return _sort_presets_dict(raw_presets)

    def get_preset(
        self,
        preset_id: str,
        agent_id: Optional[str] = None,
        *,
        include_tier1: bool = True,
    ) -> Dict[str, Any]:
        """Retrieves an agent preset by ID (case-insensitive), defaulting to 'amy' if not found."""
        presets = self.discover_presets(agent_id=agent_id, include_tier1=include_tier1)
        norm = str(preset_id or "").strip().lower()
        if norm in presets:
            return presets[norm]
        if "amy" in presets:
            return presets["amy"]
        return next(iter(presets.values())) if presets else {}

    def list_presets(
        self,
        agent_id: Optional[str] = None,
        *,
        include_tier1: bool = True,
    ) -> List[Dict[str, Any]]:
        """Returns all discovered agent presets in curated display order + sorted custom presets."""
        return list(self.discover_presets(agent_id=agent_id, include_tier1=include_tier1).values())


def _load_builtin_presets() -> Dict[str, Dict[str, Any]]:
    """Loads the 8 shipped Tier 0 declarative preset JSONs for the AGENT_PRESETS shim."""
    return AgentPresetRegistry().discover_presets(agent_id=None, include_tier1=False)


# Backward-compatible module-level dict & helpers
AGENT_PRESETS: Dict[str, Dict[str, Any]] = _load_builtin_presets()


def get_preset(preset_id: str, agent_id: Optional[str] = None) -> Dict[str, Any]:
    """Retrieve an agent preset by its ID, defaulting to 'amy' if not found."""
    norm = str(preset_id or "").strip().lower()
    registry = AgentPresetRegistry()
    presets = registry.discover_presets(agent_id=agent_id, include_tier1=True)
    if norm in presets:
        return presets[norm]
    if "amy" in presets:
        return presets["amy"]
    return AGENT_PRESETS.get(norm, AGENT_PRESETS["amy"])


def list_presets(agent_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return all agent presets as a list in curated display order (plus custom Tier 1/2 presets)."""
    return AgentPresetRegistry().list_presets(agent_id=agent_id, include_tier1=True)
