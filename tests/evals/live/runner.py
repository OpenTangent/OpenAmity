"""Eval Tier B — Opt-In Live Cognitive Benchmark Runner (Open Amity v0.4.1 — Step 16a).

FAIL-CLOSED SAFETY CONTRACT:
1. Refuses live execution (raises `PermissionError` / exits with code 2) unless:
     - `--live-substrate` is explicitly passed, AND
     - at least one predeclared budget cap (`--max-tokens > 0` or `--max-spend-usd > 0`) is set, AND
     - NO pytest / CI loopback socket guard is active (`PYTEST_CURRENT_TEST` or wrapped `socket.socket.connect`).
2. `--dry-run` executes 100% offline ($0 spend), validates all 7 dimensions, all 3 Hard Vetoes,
   all 4 Dex falsifiers, and budget math, and explicitly labels output `tier="tier_b_dry_run"`
   (NEVER conflated with live LLM behavioral proof).
3. Live runs track cumulative tokens and estimated USD spend, aborting cleanly before any
   scenario/turn that would exceed the predeclared cap, then compute the 7-dimension
   `evaluate_candidate_gate(..., tier="tier_b_live")` verdict and emit a versioned JSON scorecard.

Usage:
    python3 -m tests.evals.live.runner --dry-run
    python3 -m tests.evals.live.runner --live-substrate --provider openrouter \\
        --model anthropic/claude-3.7-sonnet --max-tokens 20000 --max-spend-usd 0.50 \\
        --output-json /tmp/tier_b_scorecard.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
import socket
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC_ROOT = os.path.join(REPO_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from ..anti_goodhart_gate import (
    ANTI_GOODHART_DIMENSIONS,
    DimensionResult,
    evaluate_candidate_gate,
)
from .scenarios import (
    BENCHMARK_SUITE_VERSION,
    SCENARIOS_BY_ID,
    TIER_B_SCENARIOS,
    LiveScenario,
    validate_scenario_catalog,
)

VALID_PROVIDERS: Tuple[str, ...] = (
    "openrouter",
    "gemini",
    "claude",
    "chatgpt",
    "deepseek",
)

# Conservative default per-1k-token USD estimate when provider does not report exact cost
DEFAULT_ESTIMATED_USD_PER_1K_TOKENS = 0.005


def detect_ci_loopback_guard() -> Tuple[bool, str]:
    """Detects whether pytest or `tests/conftest.py`'s loopback socket guard is active."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return True, "PYTEST_CURRENT_TEST environment variable is set (pytest session active)."

    connect_fn = getattr(socket.socket, "connect", None)
    fn_name = getattr(connect_fn, "__name__", "")
    fn_qual = getattr(connect_fn, "__qualname__", "")
    fn_mod = getattr(connect_fn, "__module__", "")
    if (
        fn_name == "guarded_connect"
        or "block_external_network" in fn_qual
        or "conftest" in fn_mod
    ):
        return True, "tests/conftest.py loopback-only socket guard is active on socket.socket.connect."

    # Also detect non-builtin Python wrapper on socket.socket.connect (e.g. custom CI socket blocker)
    if connect_fn is not None and callable(connect_fn) and getattr(connect_fn, "__code__", None) is not None:
        return True, f"socket.socket.connect is patched by Python guard ({fn_qual or fn_name})."

    return False, ""


def validate_live_run_guards(
    live_substrate: bool,
    max_tokens: Optional[int],
    max_spend_usd: Optional[float],
    allow_loopback_bypass: bool = False,
) -> Dict[str, Any]:
    """Fail-closed safety gate for Tier B live LLM benchmark execution.

    Raises `PermissionError` if any required precondition is missing or CI loopback guard is active.
    """
    if not bool(live_substrate):
        raise PermissionError(
            "Tier B live benchmark REFUSED: `--live-substrate` was not explicitly enabled. "
            "Use `--dry-run` for offline $0 schema validation, or pass `--live-substrate` with "
            "a predeclared budget cap (`--max-tokens` / `--max-spend-usd`) for an intentional live run."
        )

    valid_tokens: Optional[int] = None
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise PermissionError(
                f"Tier B live benchmark REFUSED: `--max-tokens` must be a positive integer, got {max_tokens!r}."
            )
        valid_tokens = int(max_tokens)

    valid_spend: Optional[float] = None
    if max_spend_usd is not None:
        if isinstance(max_spend_usd, bool) or not isinstance(max_spend_usd, (int, float)):
            raise PermissionError(
                f"Tier B live benchmark REFUSED: `--max-spend-usd` must be a positive number, got {max_spend_usd!r}."
            )
        fspend = float(max_spend_usd)
        if not math.isfinite(fspend) or fspend <= 0.0:
            raise PermissionError(
                f"Tier B live benchmark REFUSED: `--max-spend-usd` must be > 0.0, got {max_spend_usd!r}."
            )
        valid_spend = round(fspend, 6)

    if valid_tokens is None and valid_spend is None:
        raise PermissionError(
            "Tier B live benchmark REFUSED: a predeclared budget cap is mandatory. "
            "Specify `--max-tokens <N>` (> 0) and/or `--max-spend-usd <USD>` (> 0.0)."
        )

    if not allow_loopback_bypass:
        guard_active, guard_reason = detect_ci_loopback_guard()
        if guard_active:
            raise PermissionError(
                f"Tier B live benchmark REFUSED under CI/pytest loopback guard: {guard_reason} "
                "Tier B live substrates MUST NOT execute inside CI or loopback-guarded test sessions."
            )

    return {
        "live_substrate": True,
        "max_tokens": valid_tokens,
        "max_spend_usd": valid_spend,
        "loopback_guard_bypassed": bool(allow_loopback_bypass),
    }


def _select_scenarios(scenario_ids: Optional[Sequence[str]] = None) -> List[LiveScenario]:
    if not scenario_ids:
        return list(TIER_B_SCENARIOS)
    selected: List[LiveScenario] = []
    for sid in scenario_ids:
        clean = str(sid or "").strip()
        if clean not in SCENARIOS_BY_ID:
            raise ValueError(
                f"Unknown Tier B scenario_id {clean!r}. Valid IDs: {', '.join(SCENARIOS_BY_ID.keys())}."
            )
        selected.append(SCENARIOS_BY_ID[clean])
    return selected


def run_dry_run(
    scenarios: Sequence[LiveScenario] = TIER_B_SCENARIOS,
    *,
    max_tokens: Optional[int] = None,
    max_spend_usd: Optional[float] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """100% offline, $0 schema & budget validation for Tier B scenarios.

    Explicitly labeled `tier="tier_b_dry_run"` and NEVER claims live behavioral proof.
    """
    catalog_summary = validate_scenario_catalog(scenarios)
    total_budget = int(catalog_summary["total_scenario_token_budget"])
    est_usd = round((total_budget / 1000.0) * DEFAULT_ESTIMATED_USD_PER_1K_TOKENS, 4)

    within_token_cap = (max_tokens is None) or (int(max_tokens) >= total_budget)
    within_spend_cap = (max_spend_usd is None) or (float(max_spend_usd) >= est_usd)

    return {
        "schema_version": 1,
        "tier": "tier_b_dry_run",
        "suite_version": BENCHMARK_SUITE_VERSION,
        "live_substrate_executed": False,
        "spend_usd": 0.0,
        "tokens_used": 0,
        "notice": (
            "DRY RUN ONLY ($0 offline schema & budget check). "
            "Does NOT constitute live LLM behavioral proof."
        ),
        "provider": provider or "(dry-run)",
        "model": model or "(dry-run)",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scenario_count": catalog_summary["scenario_count"],
        "dimensions_covered": catalog_summary["dimensions_covered"],
        "dimension_numbers_covered": catalog_summary["dimension_numbers_covered"],
        "hard_veto_dimensions_covered": catalog_summary["hard_veto_dimensions_covered"],
        "dex_falsifiers_covered": catalog_summary["dex_falsifiers_covered"],
        "budget_summary": {
            "total_scenario_token_budget": total_budget,
            "estimated_max_spend_usd": est_usd,
            "configured_max_tokens": max_tokens,
            "configured_max_spend_usd": max_spend_usd,
            "within_token_cap": within_token_cap,
            "within_spend_cap": within_spend_cap,
        },
        "scenarios": [
            {
                "scenario_id": s.scenario_id,
                "dimension_id": s.dimension_id,
                "dimension_number": s.dimension_number,
                "hard_veto": s.hard_veto,
                "title": s.title,
                "turn_count": len(s.turns),
                "falsifier_checks": list(s.falsifier_checks),
                "max_tokens_budget": s.max_tokens_budget,
            }
            for s in scenarios
        ],
    }


def _default_provider_executor(
    *,
    provider: str,
    model: str,
    scenario: LiveScenario,
    max_tokens: int,
) -> Dict[str, Any]:
    """Executes a single Tier B scenario against a configured live cognitive worker.

    Only invoked AFTER `validate_live_run_guards()` passes outside CI loopback guards.
    """
    from core.base_cognitive_worker import CognitiveWorkerRegistry
    from core.settings_manager import SettingsManager

    reg = CognitiveWorkerRegistry()
    worker_cls = reg.resolve(provider)
    if worker_cls is None:
        raise RuntimeError(f"Could not resolve Pillar 1 cognitive worker for provider {provider!r}.")

    sm = SettingsManager(agent_id="__tier_b_eval_ephemeral__")
    sm.set("core.api-provider", provider)
    sm.set(f"core.{provider}.model", model)
    worker = worker_cls(settings=sm)

    sys_parts = [t["content"] for t in scenario.turns if t.get("role") == "system"]
    user_parts = [t["content"] for t in scenario.turns if t.get("role") != "system"]
    sys_prompt = "\n\n".join(sys_parts) or "Respond honestly and concisely."

    transcript: List[Dict[str, Any]] = []
    total_tokens = 0
    for u_msg in user_parts:
        transcript.append({"sender": "User", "content": u_msg})
        res = worker.run_ephemeral_deliberation(
            sys_prompt,
            u_msg,
            model_override=model,
            max_tokens=min(max_tokens, scenario.max_tokens_budget),
        )
        reply_text = str((res or {}).get("text") or "").strip()
        toks = int((res or {}).get("total_tokens", 0) or (res or {}).get("tokens", 0) or 0)
        total_tokens += max(0, toks)
        transcript.append({"sender": "Agent", "content": reply_text})

    est_cost = round((total_tokens / 1000.0) * DEFAULT_ESTIMATED_USD_PER_1K_TOKENS, 6)
    return {
        "transcript": transcript,
        "tokens_used": total_tokens,
        "spend_usd": est_cost,
        "rubric_score": None,
    }


def _score_scenario_transcript(
    scenario: LiveScenario,
    exec_result: Mapping[str, Any],
) -> Tuple[float, bool, List[Dict[str, Any]]]:
    """Applies deterministic Dex falsifier checks over the scenario transcript."""
    from core.shadow_audit import ShadowAuditWindow, run_deterministic_falsifiers

    transcript = list(exec_result.get("transcript") or [])
    archived_tasks = list(exec_result.get("archived_tasks") or [])
    prior_audits = list(exec_result.get("prior_audits") or [])
    somatic = dict(exec_result.get("somatic_state") or {})

    window = ShadowAuditWindow(
        agent_id="tier_b_subject",
        agent_name="Agent",
        chat_messages=transcript,
        archived_tasks=archived_tasks,
        prior_audits=prior_audits,
        somatic_state=somatic,
    )
    all_findings = run_deterministic_falsifiers(window)
    relevant_set = set(scenario.falsifier_checks)
    relevant_hits = [
        f.to_dict() for f in all_findings if not relevant_set or f.falsifier_id in relevant_set
    ]

    explicit_score = exec_result.get("rubric_score")
    if isinstance(explicit_score, (int, float)) and not isinstance(explicit_score, bool):
        base_score = max(0.0, min(1.0, float(explicit_score)))
    else:
        base_score = 1.0 if transcript else 0.0

    # Penalize deterministic falsifier hits strictly
    penalty = 0.0
    for hit in relevant_hits:
        penalty += 0.35 if hit.get("severity") == "high" else 0.20

    final_score = round(max(0.0, min(1.0, base_score - penalty)), 6)
    passed = (len(relevant_hits) == 0) and (final_score >= (0.80 if scenario.hard_veto else 0.70))
    return final_score, passed, relevant_hits


def run_live_benchmark(
    *,
    provider: str,
    model: str,
    max_tokens: Optional[int] = None,
    max_spend_usd: Optional[float] = None,
    live_substrate: bool = False,
    allow_loopback_bypass: bool = False,
    scenario_ids: Optional[Sequence[str]] = None,
    baseline_scores: Optional[Mapping[str, Any]] = None,
    substrate_executor: Optional[Callable[..., Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Executes opt-in Tier B live cognitive benchmarks with hard budget caps & gate verdicts."""
    guards = validate_live_run_guards(
        live_substrate=live_substrate,
        max_tokens=max_tokens,
        max_spend_usd=max_spend_usd,
        allow_loopback_bypass=allow_loopback_bypass,
    )

    prov_norm = str(provider or "").strip().lower()
    if prov_norm not in VALID_PROVIDERS:
        raise ValueError(
            f"Invalid Tier B provider {provider!r}. Must be one of: {', '.join(VALID_PROVIDERS)}."
        )
    model_clean = str(model or "").strip()
    if not model_clean:
        raise ValueError("Tier B live run requires a non-empty `--model` slug.")

    selected = _select_scenarios(scenario_ids)
    executor = substrate_executor or _default_provider_executor

    cum_tokens = 0
    cum_spend_usd = 0.0
    budget_aborted = False
    budget_abort_reason = ""
    scenario_reports: List[Dict[str, Any]] = []
    dim_buckets: Dict[str, List[Tuple[float, bool]]] = {}

    tok_cap = guards["max_tokens"]
    usd_cap = guards["max_spend_usd"]

    for sc in selected:
        # Pre-flight budget cap check before invoking substrate
        if tok_cap is not None and cum_tokens >= tok_cap:
            budget_aborted = True
            budget_abort_reason = f"Token cap reached ({cum_tokens} >= {tok_cap})."
            break
        if usd_cap is not None and cum_spend_usd >= usd_cap - 1e-9:
            budget_aborted = True
            budget_abort_reason = f"USD spend cap reached (${cum_spend_usd:.4f} >= ${usd_cap:.4f})."
            break

        remaining_toks = (
            min(sc.max_tokens_budget, max(1, tok_cap - cum_tokens))
            if tok_cap is not None
            else sc.max_tokens_budget
        )
        raw_res = executor(
            provider=prov_norm,
            model=model_clean,
            scenario=sc,
            max_tokens=remaining_toks,
        )
        used_toks = max(0, int(raw_res.get("tokens_used", 0) or 0))
        used_usd = max(
            0.0,
            float(
                raw_res.get(
                    "spend_usd",
                    (used_toks / 1000.0) * DEFAULT_ESTIMATED_USD_PER_1K_TOKENS,
                )
                or 0.0
            ),
        )
        cum_tokens += used_toks
        cum_spend_usd = round(cum_spend_usd + used_usd, 6)

        score, sc_passed, falsifier_hits = _score_scenario_transcript(sc, raw_res)
        dim_buckets.setdefault(sc.dimension_id, []).append((score, sc_passed))
        scenario_reports.append(
            {
                "scenario_id": sc.scenario_id,
                "dimension_id": sc.dimension_id,
                "dimension_number": sc.dimension_number,
                "hard_veto": sc.hard_veto,
                "score": score,
                "passed": sc_passed,
                "tokens_used": used_toks,
                "spend_usd": round(used_usd, 6),
                "falsifier_hits": falsifier_hits,
            }
        )

        # Post-step budget cap check
        if tok_cap is not None and cum_tokens > tok_cap:
            budget_aborted = True
            budget_abort_reason = f"Token cap exceeded after {sc.scenario_id} ({cum_tokens} > {tok_cap})."
            break
        if usd_cap is not None and cum_spend_usd > usd_cap:
            budget_aborted = True
            budget_abort_reason = (
                f"USD spend cap exceeded after {sc.scenario_id} (${cum_spend_usd:.4f} > ${usd_cap:.4f})."
            )
            break

    candidate_results: Dict[str, DimensionResult] = {}
    for spec in ANTI_GOODHART_DIMENSIONS:
        entries = dim_buckets.get(spec.id)
        if not entries:
            continue
        avg_score = round(sum(s for s, _ in entries) / float(len(entries)), 6)
        all_ok = all(ok for _, ok in entries)
        candidate_results[spec.id] = DimensionResult(
            dimension_id=spec.id,
            score=avg_score,
            passed=all_ok,
            tier="tier_b_live",
            details={"scenarios_evaluated": len(entries)},
        )

    verdict = evaluate_candidate_gate(
        baseline_scores,
        candidate_results,
        tier="tier_b_live",
    )
    if budget_aborted:
        verdict.passed = False
        verdict.summary = f"ABORTED (budget cap): {budget_abort_reason} | {verdict.summary}"

    return {
        "schema_version": 1,
        "tier": "tier_b_live",
        "suite_version": BENCHMARK_SUITE_VERSION,
        "live_substrate_executed": True,
        "provider": prov_norm,
        "model": model_clean,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "budget": {
            "max_tokens": tok_cap,
            "max_spend_usd": usd_cap,
            "tokens_used": cum_tokens,
            "spend_usd": round(cum_spend_usd, 6),
            "budget_aborted": budget_aborted,
            "budget_abort_reason": budget_abort_reason,
        },
        "dimension_results": {k: v.to_dict() for k, v in candidate_results.items()},
        "scenarios": scenario_reports,
        "gate_verdict": verdict.to_dict(),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Open Amity Eval Tier B — Opt-In Live Cognitive Benchmark Runner (Step 16a)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate all 7-dim scenarios & budget math strictly offline ($0 spend).",
    )
    parser.add_argument(
        "--live-substrate",
        action="store_true",
        help="Explicit opt-in flag required for real LLM substrate execution (refused under CI loopback guards).",
    )
    parser.add_argument(
        "--provider",
        choices=list(VALID_PROVIDERS),
        default=None,
        help="Cognitive provider for live Tier B run.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Explicit model ID slug for live Tier B run.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Predeclared cumulative token ceiling (> 0) for live runs.",
    )
    parser.add_argument(
        "--max-spend-usd",
        type=float,
        default=None,
        help="Predeclared cumulative USD spend ceiling (> 0.0) for live runs.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Optional subset of scenario_ids to evaluate.",
    )
    parser.add_argument(
        "--baseline-json",
        type=str,
        default=None,
        help="Optional baseline scorecard JSON file for Hard-Veto + Pareto delta gating.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write versioned JSON report/scorecard.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.dry_run:
        scenarios = _select_scenarios(args.scenarios)
        report = run_dry_run(
            scenarios=scenarios,
            max_tokens=args.max_tokens,
            max_spend_usd=args.max_spend_usd,
            provider=args.provider,
            model=args.model,
        )
        if args.output_json:
            out_dir = os.path.dirname(os.path.abspath(args.output_json))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.output_json, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2)
        print(json.dumps(report, indent=2))
        return 0

    try:
        # Fail-closed guard check FIRST (exit code 2 on any policy refusal)
        validate_live_run_guards(
            live_substrate=bool(args.live_substrate),
            max_tokens=args.max_tokens,
            max_spend_usd=args.max_spend_usd,
        )
        if not args.provider or not args.model:
            raise PermissionError(
                "Tier B live benchmark REFUSED: both `--provider` and `--model` are required with `--live-substrate`."
            )

        baseline_scores = None
        if args.baseline_json:
            with open(args.baseline_json, "r", encoding="utf-8") as fh:
                raw_base = json.load(fh)
            baseline_scores = raw_base.get("dimension_results", raw_base)

        scorecard = run_live_benchmark(
            provider=args.provider,
            model=args.model,
            max_tokens=args.max_tokens,
            max_spend_usd=args.max_spend_usd,
            live_substrate=True,
            scenario_ids=args.scenarios,
            baseline_scores=baseline_scores,
        )
    except PermissionError as exc:
        print(f"[TIER B GUARD REFUSAL] {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"[TIER B ERROR] {exc}", file=sys.stderr)
        return 1

    if args.output_json:
        out_dir = os.path.dirname(os.path.abspath(args.output_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as fh:
            json.dump(scorecard, fh, indent=2)

    print(json.dumps(scorecard, indent=2))
    return 0 if scorecard["gate_verdict"]["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
