"""Runtime Governance Guard for Open Amity v0.4.0+.

Enforces non-bypassable blast-radius boundaries across Flatpak vs. Source
deployments, 3-tier Engram ownership (Tier 0 System, Tier 1 Host Shared,
Tier 2 Agent-Private Sovereign), cross-agent isolation, and the standard
12-capability ceiling model.

Honest Threat Model:
    In-process CPython validation, capability checks, and AST/entrypoint checks
    provide strong *cooperative-fault isolation* against accidental bugs in
    self-authored Tier 2 code, NOT adversarial CPython containment. Cross-agent
    .oap adoption from engram_commons/ therefore requires explicit human
    confirmation in v0.4.x, and loaded Tier 2 Engrams must never receive a raw
    AmityOrchestrator reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
import json
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional

from config import paths


class RuntimeMode(str, Enum):
    """Execution environment governing core harness mutability."""

    FLATPAK = "flatpak"
    SOURCE = "source"


class EngramTier(IntEnum):
    """3-Tier Sovereign Engram hierarchy (resolution precedence: 2 > 1 > 0)."""

    SYSTEM = 0
    HOST_SHARED = 1
    AGENT_PRIVATE = 2


# Standard 12-capability vocabulary
DEFAULT_ON_CAPABILITIES: frozenset[str] = frozenset(
    {
        "memory_read",
        "memory_write",
        "interoception",
        "deliberation",
        "filesystem_agent",
        "pulse_emit",
    }
)

EXPLICIT_OPT_IN_CAPABILITIES: frozenset[str] = frozenset(
    {
        "network",
        "filesystem_docs",
        "subprocess",
        "credentials",
        "gui",
        "webhooks",
    }
)

ALL_CAPABILITIES: frozenset[str] = DEFAULT_ON_CAPABILITIES | EXPLICIT_OPT_IN_CAPABILITIES

# Capabilities that are safe for autonomous Tier 2 sleep_exempt organs/tools (Step 2/4 contract)
SLEEP_EXEMPT_ALLOWED_CAPABILITIES: frozenset[str] = frozenset(
    {
        "memory_read",
        "memory_write",
        "interoception",
        "deliberation",
    }
)

_NETWORK_TOOL_KEYS: tuple[str, ...] = (
    "websearch",
    "browser",
    "email",
    "whatsapp",
    "mastodon",
    "moltbook",
)

_VALID_ACTORS: frozenset[str] = frozenset({"agent", "human"})


def detect_runtime_mode(
    flatpak_info_path: str = "/.flatpak-info",
    env: Optional[Mapping[str, str]] = None,
) -> RuntimeMode:
    """Deterministically detects Flatpak sandbox vs. Source checkout execution."""
    environ = os.environ if env is None else env
    if bool(environ.get("FLATPAK_ID")) or os.path.exists(flatpak_info_path):
        return RuntimeMode.FLATPAK
    return RuntimeMode.SOURCE


def _is_safe_agent_id(agent_id: Optional[str]) -> bool:
    """Rejects empty IDs or path-traversal attempts in agent identifiers."""
    if not isinstance(agent_id, str):
        return False
    stripped = agent_id.strip()
    if not stripped or stripped != agent_id:
        return False
    if "/" in stripped or "\\" in stripped or ".." in stripped or "\x00" in stripped:
        return False
    if stripped in (".", ".."):
        return False
    return True


def _get_nested(mapping: Mapping[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Fetches a dotted key path from a nested mapping."""
    curr: Any = mapping
    for part in dotted_key.split("."):
        if isinstance(curr, Mapping) and part in curr:
            curr = curr[part]
        else:
            return default
    return curr


def _read_setting(settings_source: Any, dotted_key: str, default: Any = None) -> Any:
    """Reads a dotted setting from a SettingsManager, mapping, or None."""
    if settings_source is None:
        return default
    if isinstance(settings_source, Mapping):
        return _get_nested(settings_source, dotted_key, default)
    getter = getattr(settings_source, "get", None)
    if callable(getter):
        return getter(dotted_key, default)
    return default


def _load_agent_settings_readonly(agent_id: Optional[str]) -> Optional[Dict[str, Any]]:
    """Reads an agent's settings.json without creating files on disk if absent."""
    if not _is_safe_agent_id(agent_id):
        return None
    try:
        settings_path = paths.get_settings_file(agent_id)
    except Exception:
        return None
    if not os.path.isfile(settings_path):
        return None
    try:
        with open(settings_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


@dataclass(frozen=True)
class GovernanceDecision:
    """Structured result for runtime governance policy evaluations."""

    allowed: bool
    code: str
    reason: str
    approval_required: bool = False
    runtime_mode: RuntimeMode = RuntimeMode.SOURCE


@dataclass(frozen=True)
class CapabilityCheckResult:
    """Structured result for Engram capability-ceiling validation."""

    allowed: bool
    granted_capabilities: tuple[str, ...] = ()
    denied_capabilities: tuple[str, ...] = ()
    unknown_capabilities: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)


class RuntimeGovernanceGuard:
    """Enforces runtime mode immutability, 3-tier ownership, and capability ceilings."""

    def __init__(
        self,
        runtime_mode: Optional[RuntimeMode] = None,
        *,
        flatpak_info_path: str = "/.flatpak-info",
        env: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._explicit_mode = runtime_mode
        self._flatpak_info_path = flatpak_info_path
        self._env = env

    @property
    def runtime_mode(self) -> RuntimeMode:
        """Returns the pinned or dynamically detected RuntimeMode."""
        if self._explicit_mode is not None:
            return self._explicit_mode
        return detect_runtime_mode(
            flatpak_info_path=self._flatpak_info_path,
            env=self._env,
        )

    def can_modify_core(self) -> GovernanceDecision:
        """Evaluates whether live core harness files (src/core, src/gui, Tier 0) may be edited.

        - In FLATPAK: hard-blocked (POLICY_FLATPAK_IMMUTABLE, approval_required=False).
        - In SOURCE: direct edits remain blocked (allowed=False, approval_required=True);
          agents may only draft human-reviewed CoreProposal bundles under core_proposals/.
        """
        mode = self.runtime_mode
        if mode == RuntimeMode.FLATPAK:
            return GovernanceDecision(
                allowed=False,
                code="POLICY_FLATPAK_IMMUTABLE",
                reason=(
                    "Core harness (src/core/, src/gui/, Tier 0 Engrams) is strictly "
                    "read-only inside the Flatpak runtime."
                ),
                approval_required=False,
                runtime_mode=mode,
            )
        return GovernanceDecision(
            allowed=False,
            code="POLICY_SOURCE_PROPOSAL_ONLY",
            reason=(
                "Direct modification of live core source is disallowed; stage a "
                "CoreProposal bundle under core_proposals/ for explicit human approval."
            ),
            approval_required=True,
            runtime_mode=mode,
        )

    def can_access_agent_state(
        self,
        actor_agent_id: str,
        target_agent_id: str,
    ) -> GovernanceDecision:
        """Enforces strict cross-agent state isolation (agents/<other>/ hard-blocked)."""
        mode = self.runtime_mode
        if not _is_safe_agent_id(actor_agent_id) or not _is_safe_agent_id(target_agent_id):
            return GovernanceDecision(
                allowed=False,
                code="POLICY_INVALID_AGENT_ID",
                reason="Invalid or unsafe agent identifier.",
                approval_required=False,
                runtime_mode=mode,
            )
        if actor_agent_id != target_agent_id:
            return GovernanceDecision(
                allowed=False,
                code="POLICY_CROSS_AGENT_FORBIDDEN",
                reason=(
                    f"Agent '{actor_agent_id}' is strictly forbidden from reading or "
                    f"mutating sibling agent '{target_agent_id}'."
                ),
                approval_required=False,
                runtime_mode=mode,
            )
        return GovernanceDecision(
            allowed=True,
            code="ALLOWED",
            reason=f"Agent '{actor_agent_id}' may access its own state.",
            approval_required=False,
            runtime_mode=mode,
        )

    def can_modify_engram(
        self,
        agent_id: str,
        tier: EngramTier,
        target_agent_id: Optional[str] = None,
        *,
        actor: str = "agent",
    ) -> GovernanceDecision:
        """Evaluates whether an actor may install, fork, or mutate an Engram in a given tier.

        Rules:
            - Tier 0 (SYSTEM): immutable to agents; hard-blocked in Flatpak, human-gated in Source.
            - Tier 1 (HOST_SHARED): read-only to agents; mutable only by a human actor (UI/CLI).
            - Tier 2 (AGENT_PRIVATE): autonomous agent writes allowed strictly when
              target_agent_id == agent_id (or omitted, defaulting to agent_id);
              cross-agent writes always fail closed.
        """
        mode = self.runtime_mode
        if actor not in _VALID_ACTORS:
            return GovernanceDecision(
                allowed=False,
                code="POLICY_INVALID_ACTOR",
                reason=f"Unknown governance actor '{actor}'.",
                approval_required=False,
                runtime_mode=mode,
            )

        try:
            resolved_tier = EngramTier(tier)
        except ValueError:
            return GovernanceDecision(
                allowed=False,
                code="POLICY_INVALID_TIER",
                reason=f"Unknown Engram tier: {tier!r}.",
                approval_required=False,
                runtime_mode=mode,
            )

        if resolved_tier == EngramTier.SYSTEM:
            if mode == RuntimeMode.FLATPAK:
                return GovernanceDecision(
                    allowed=False,
                    code="POLICY_FLATPAK_IMMUTABLE",
                    reason="Tier 0 System Engrams are immutable inside Flatpak.",
                    approval_required=False,
                    runtime_mode=mode,
                )
            return GovernanceDecision(
                allowed=False,
                code="POLICY_TIER0_IMMUTABLE",
                reason=(
                    "Tier 0 System Engrams are read-only at runtime; modify only via "
                    "human-approved source patch or CoreProposal."
                ),
                approval_required=True,
                runtime_mode=mode,
            )

        if resolved_tier == EngramTier.HOST_SHARED:
            if actor == "human":
                return GovernanceDecision(
                    allowed=True,
                    code="ALLOWED",
                    reason="Human actor is permitted to manage Tier 1 host-shared Engrams.",
                    approval_required=False,
                    runtime_mode=mode,
                )
            return GovernanceDecision(
                allowed=False,
                code="POLICY_TIER1_HUMAN_ONLY",
                reason=(
                    "Tier 1 Host-Shared Engrams are read-only to agents and may only "
                    "be installed or promoted by a human via UI or CLI."
                ),
                approval_required=True,
                runtime_mode=mode,
            )

        # Tier 2: AGENT_PRIVATE
        if actor == "human":
            effective_target = target_agent_id if target_agent_id is not None else agent_id
            if not _is_safe_agent_id(effective_target):
                return GovernanceDecision(
                    allowed=False,
                    code="POLICY_INVALID_AGENT_ID",
                    reason="A valid target agent_id is required for Tier 2 operations.",
                    approval_required=False,
                    runtime_mode=mode,
                )
            return GovernanceDecision(
                allowed=True,
                code="ALLOWED",
                reason=f"Human actor is permitted to manage Tier 2 Engrams for '{effective_target}'.",
                approval_required=False,
                runtime_mode=mode,
            )

        # Agent actor modifying Tier 2
        if not _is_safe_agent_id(agent_id):
            return GovernanceDecision(
                allowed=False,
                code="POLICY_INVALID_AGENT_ID",
                reason="Invalid or unsafe acting agent_id.",
                approval_required=False,
                runtime_mode=mode,
            )

        effective_target = agent_id if target_agent_id is None else target_agent_id
        if not _is_safe_agent_id(effective_target):
            return GovernanceDecision(
                allowed=False,
                code="POLICY_INVALID_AGENT_ID",
                reason="Invalid or unsafe target_agent_id.",
                approval_required=False,
                runtime_mode=mode,
            )

        if effective_target != agent_id:
            return GovernanceDecision(
                allowed=False,
                code="POLICY_CROSS_AGENT_FORBIDDEN",
                reason=(
                    f"Cross-agent Engram mutation blocked: agent '{agent_id}' cannot "
                    f"modify Tier 2 workspace of '{effective_target}'."
                ),
                approval_required=False,
                runtime_mode=mode,
            )

        return GovernanceDecision(
            allowed=True,
            code="ALLOWED",
            reason=f"Agent '{agent_id}' may autonomously manage its own Tier 2 Engrams.",
            approval_required=False,
            runtime_mode=mode,
        )

    def validate_capabilities(
        self,
        agent_id: str,
        declared_capabilities: Iterable[str],
        settings_manager: Optional[Any] = None,
        *,
        tier: Optional[EngramTier] = None,
    ) -> CapabilityCheckResult:
        """Validates declared Engram capabilities against the 12-capability vocabulary
        and the host agent's configured capability ceiling.

        Must be invoked *before* importing any Tier 1/2 Engram module.
        """
        if not isinstance(declared_capabilities, Iterable) or isinstance(
            declared_capabilities, (str, bytes)
        ):
            return CapabilityCheckResult(
                allowed=False,
                reasons=("declared_capabilities must be an iterable of capability strings.",),
            )

        normalized: List[str] = []
        seen = set()
        for item in declared_capabilities:
            if not isinstance(item, str) or not item.strip():
                return CapabilityCheckResult(
                    allowed=False,
                    unknown_capabilities=(str(item),),
                    reasons=(f"Invalid capability entry: {item!r}.",),
                )
            cap = item.strip()
            if cap not in seen:
                seen.add(cap)
                normalized.append(cap)

        unknown = sorted(cap for cap in normalized if cap not in ALL_CAPABILITIES)
        if unknown:
            return CapabilityCheckResult(
                allowed=False,
                unknown_capabilities=tuple(unknown),
                reasons=(f"Unknown capability(s) rejected: {', '.join(unknown)}.",),
            )

        settings_source = (
            settings_manager
            if settings_manager is not None
            else _load_agent_settings_readonly(agent_id)
        )

        # Read explicit per-agent capability overrides if configured
        explicit_caps = _read_setting(settings_source, "core.engrams.capabilities", None)
        if not isinstance(explicit_caps, Mapping):
            explicit_caps = {}

        is_tier0 = tier == EngramTier.SYSTEM
        granted: List[str] = []
        denied: List[str] = []
        reasons: List[str] = []

        for cap in sorted(normalized):
            allowed_cap, deny_reason = self._evaluate_single_capability(
                cap=cap,
                settings_source=settings_source,
                explicit_caps=explicit_caps,
                is_tier0=is_tier0,
            )
            if allowed_cap:
                granted.append(cap)
            else:
                denied.append(cap)
                reasons.append(deny_reason)

        return CapabilityCheckResult(
            allowed=(len(denied) == 0),
            granted_capabilities=tuple(granted),
            denied_capabilities=tuple(denied),
            unknown_capabilities=(),
            reasons=tuple(reasons),
        )

    def _evaluate_single_capability(
        self,
        *,
        cap: str,
        settings_source: Any,
        explicit_caps: Mapping[str, Any],
        is_tier0: bool,
    ) -> tuple[bool, str]:
        """Evaluates a single known capability against defaults and agent settings."""
        explicit_val = explicit_caps.get(cap)
        if explicit_val is False:
            return False, f"Capability '{cap}' is explicitly disabled by agent policy."

        if cap in DEFAULT_ON_CAPABILITIES:
            if cap in ("memory_read", "memory_write"):
                if _read_setting(settings_source, "core.tools.mempalace", True) is False:
                    return (
                        False,
                        f"Capability '{cap}' blocked because core.tools.mempalace is disabled.",
                    )
            elif cap == "pulse_emit":
                if _read_setting(settings_source, "core.tools.pulsetool", True) is False:
                    return (
                        False,
                        "Capability 'pulse_emit' blocked because core.tools.pulsetool is disabled.",
                    )
            return True, ""

        # Explicit human opt-in capabilities (network, filesystem_docs, subprocess,
        # credentials, gui, webhooks)
        if cap == "subprocess":
            if _read_setting(settings_source, "core.tools.terminal", True) is False:
                return (
                    False,
                    "Capability 'subprocess' blocked because core.tools.terminal is disabled.",
                )
            if is_tier0 or explicit_val is True:
                return True, ""
            return (
                False,
                "Capability 'subprocess' requires explicit human opt-in "
                "(core.engrams.capabilities.subprocess = true).",
            )

        if cap == "network":
            network_policy = _read_setting(settings_source, "core.engrams.network_policy", None)
            if isinstance(network_policy, str) and network_policy.strip().lower() in (
                "restricted",
                "disabled",
                "deny",
                "offline",
            ):
                return (
                    False,
                    f"Capability 'network' blocked by core.engrams.network_policy='{network_policy}'.",
                )
            tools_cfg = _read_setting(settings_source, "core.tools", None)
            if isinstance(tools_cfg, Mapping):
                present_net_keys = [k for k in _NETWORK_TOOL_KEYS if k in tools_cfg]
                if present_net_keys and all(tools_cfg.get(k) is False for k in present_net_keys):
                    return (
                        False,
                        "Capability 'network' blocked because all web/social network tools are disabled.",
                    )
            if is_tier0 or explicit_val is True:
                return True, ""
            return (
                False,
                "Capability 'network' requires explicit human opt-in "
                "(core.engrams.capabilities.network = true).",
            )

        # Remaining explicit opt-in capabilities: filesystem_docs, credentials, gui, webhooks
        if is_tier0 or explicit_val is True:
            return True, ""
        return (
            False,
            f"Capability '{cap}' requires explicit human opt-in "
            f"(core.engrams.capabilities.{cap} = true).",
        )
