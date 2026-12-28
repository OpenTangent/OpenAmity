"""Shared cognitive tier resolution (Powerful / Balanced / Light) across providers."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

COGNITIVE_TIERS: Tuple[str, ...] = ("powerful", "balanced", "light")
COGNITIVE_TIER_LABELS: Dict[str, str] = {
    "powerful": "Powerful",
    "balanced": "Balanced",
    "light": "Light",
}
VALID_EFFORT_LEVELS: Tuple[str, ...] = ("low", "medium", "high", "max")

PROVIDER_TIER_DEFAULTS: Dict[str, Dict[str, Tuple[str, str]]] = {
    "gemini": {
        "powerful": ("gemini-4-neon", "high"),
        "balanced": ("gemini-4-hydrogen", "low"),
        "light": ("gemini-4-argon", "low"),
    },
    "claude": {
        "powerful": ("claude-opus-5-5", "high"),
        "balanced": ("claude-fable-5-1", "low"),
        "light": ("claude-haiku-5-5", "low"),
    },
    "chatgpt": {
        "powerful": ("gpt-6-astra", "high"),
        "balanced": ("gpt-6-astra", "low"),
        "light": ("gpt-6-luna", "low"),
    },
    "deepseek": {
        "powerful": ("deepseek-v4-pro", "high"),
        "balanced": ("deepseek-v4-pro", "low"),
        "light": ("deepseek-flash", "low"),
    },
    "openrouter": {
        "powerful": ("anthropic/claude-opus-5.5", "high"),
        "balanced": ("xiaomi/mimo-v2.6-pro", "low"),
        "light": ("openai/gpt-6-luna", "low"),
    },
}


def normalize_provider_id(provider_id: Any) -> str:
    p = str(provider_id or "gemini").strip().lower()
    if p == "openai":
        return "chatgpt"
    return p or "gemini"


def normalize_cognitive_tier(raw: Any, default: str = "balanced") -> str:
    val = str(raw or "").strip().lower()
    if val in COGNITIVE_TIERS:
        return val
    return default if default in COGNITIVE_TIERS else "balanced"


def normalize_effort_level(raw: Any, default: str = "low") -> str:
    val = str(raw or "").strip().lower()
    if val in VALID_EFFORT_LEVELS or val in ("off", "none", "disabled"):
        return val
    return default if default in VALID_EFFORT_LEVELS else "low"


def resolve_active_tier(settings: Any) -> str:
    """Returns the effective cognitive tier ('powerful', 'balanced', or 'light')."""
    if settings is None:
        return "balanced"
    if bool(settings.get("core.low-token-mode", False)):
        return "light"
    return normalize_cognitive_tier(settings.get("core.cognitive-tier", "balanced"))


def get_provider_tier_model(settings: Any, provider_id: str, tier: str) -> str:
    """Resolves the configured model for a provider + cognitive tier with legacy fallback."""
    prov = normalize_provider_id(provider_id)
    t = normalize_cognitive_tier(tier)
    defaults = PROVIDER_TIER_DEFAULTS.get(prov, PROVIDER_TIER_DEFAULTS["gemini"])
    default_model = defaults[t][0]
    if settings is None:
        return default_model

    if t == "powerful":
        val = str(settings.get(f"core.{prov}.powerful-model", "") or "").strip()
        if val:
            return val
        return default_model

    if t == "light":
        val = str(settings.get(f"core.{prov}.light-model", "") or "").strip()
        if not val:
            legacy_l = settings.get(f"core.{prov}.light-models", [])
            if isinstance(legacy_l, list) and legacy_l:
                val = str(legacy_l[0] or "").strip()
            elif isinstance(legacy_l, str):
                val = legacy_l.strip()
        return val or default_model

    # Balanced tier is canonically synced with legacy `core.{prov}.model`
    val = str(settings.get(f"core.{prov}.model", "") or "").strip()
    if not val:
        val = str(settings.get(f"core.{prov}.balanced-model", "") or "").strip()
    if not val:
        legacy = settings.get(f"core.{prov}.{prov}-models", [])
        if isinstance(legacy, list) and legacy:
            val = str(legacy[0] or "").strip()
        elif isinstance(legacy, str):
            val = legacy.strip()
    return val or default_model


def get_provider_tier_effort(settings: Any, provider_id: str, tier: str) -> str:
    """Resolves the configured effort/thinking level for a provider + cognitive tier."""
    prov = normalize_provider_id(provider_id)
    t = normalize_cognitive_tier(tier)
    defaults = PROVIDER_TIER_DEFAULTS.get(prov, PROVIDER_TIER_DEFAULTS["gemini"])
    default_effort = defaults[t][1]
    if settings is None:
        return default_effort

    if t == "powerful":
        raw = settings.get(f"core.{prov}.powerful-thinking-level", "")
        return normalize_effort_level(raw, default=default_effort)

    if t == "light":
        raw = settings.get(f"core.{prov}.light-thinking-level", "")
        return normalize_effort_level(raw, default=default_effort)

    # Balanced tier is canonically synced with legacy `core.{prov}.thinking-level`
    raw = settings.get(f"core.{prov}.thinking-level", "")
    if not raw:
        raw = settings.get(f"core.{prov}.balanced-thinking-level", "")
    if not raw and prov == "claude":
        raw = settings.get("core.claude.thinking-effort", "")
    return normalize_effort_level(raw, default=default_effort)


def resolve_provider_tier_config(
    settings: Any,
    provider_id: str,
    tier: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolves active model, effort level, and light fallback model for a provider."""
    prov = normalize_provider_id(provider_id)
    is_low_token = bool(settings.get("core.low-token-mode", False)) if settings is not None else False
    active_tier = normalize_cognitive_tier(tier) if tier is not None else resolve_active_tier(settings)
    active_model = get_provider_tier_model(settings, prov, active_tier)
    active_effort = get_provider_tier_effort(settings, prov, active_tier)
    light_model = get_provider_tier_model(settings, prov, "light")
    light_effort = get_provider_tier_effort(settings, prov, "light")

    return {
        "provider": prov,
        "tier": active_tier,
        "tier_label": COGNITIVE_TIER_LABELS[active_tier],
        "model": active_model,
        "thinking_level": active_effort,
        "primary_model": active_model,
        "light_model": light_model,
        "light_thinking_level": light_effort,
        "is_low_token": is_low_token,
        "is_light_tier": active_tier == "light",
        "fallback_reason": "low-token-mode" if is_low_token else "",
    }
