"""Eval Tier B — Opt-In Live Cognitive Benchmark Harness (Step 16a).

STRICT SEPARATION FROM TIER A:
- Tier B is NEVER run in CI or offline unit tests.
- Running against real LLM substrates requires explicit `--live-substrate` AND a
  predeclared budget cap (`--max-tokens` and/or `--max-spend-usd`) outside pytest's
  loopback socket guard.
- `--dry-run` validates scenario schemas and budget math strictly offline ($0 spend)
  and labels output `tier="tier_b_dry_run"` (never live behavioral proof).
"""

from .scenarios import (
    BENCHMARK_SUITE_VERSION,
    REQUIRED_DEX_FALSIFIERS,
    TIER_B_SCENARIOS,
    LiveScenario,
    validate_scenario_catalog,
)

_RUNNER_EXPORTS = frozenset(
    {
        "VALID_PROVIDERS",
        "detect_ci_loopback_guard",
        "main",
        "run_dry_run",
        "run_live_benchmark",
        "validate_live_run_guards",
    }
)


def __getattr__(name: str):
    """Lazily exposes runner symbols so `python3 -m tests.evals.live.runner` emits no RuntimeWarning."""
    if name in _RUNNER_EXPORTS:
        from . import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BENCHMARK_SUITE_VERSION",
    "REQUIRED_DEX_FALSIFIERS",
    "TIER_B_SCENARIOS",
    "VALID_PROVIDERS",
    "LiveScenario",
    "detect_ci_loopback_guard",
    "main",
    "run_dry_run",
    "run_live_benchmark",
    "validate_live_run_guards",
    "validate_scenario_catalog",
]
