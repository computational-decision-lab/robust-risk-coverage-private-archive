#!/usr/bin/env python3
"""Independent numerical audit for the finite-sample learned TV frontier.

This is a theorem check on a finite score space. It is not a new confirmatory
cohort and does not reuse the v7 calibration or confirmation records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def audit(
    *,
    seed: int = 20261110,
    repetitions: int = 1000,
    n: int = 8192,
    alpha: float = 0.20,
    rho: float = 0.01,
    delta: float = 0.05,
) -> dict[str, object]:
    scores = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.2], dtype=float)
    score_mass = np.array([0.10, 0.20, 0.20, 0.20, 0.15, 0.15], dtype=float)
    eta = np.array([0.50, 0.50, 0.30, 0.01, 0.005, 0.002], dtype=float)
    # The class is fixed before calibration. Rules are suffix thresholds.
    rule_masks = np.triu(np.ones((len(scores), len(scores)), dtype=bool))
    names = [f"threshold_ge_{s:g}" for s in scores]
    m = len(names)
    true_c = rule_masks @ score_mass
    true_b = rule_masks @ (score_mass * eta)
    true_risk = np.minimum(1.0, (true_b + rho) / true_c)
    eps = float(np.sqrt(np.log(4.0 * m / delta) / (2.0 * n)))
    slack = alpha * true_c - true_b - rho
    margin_feasible = slack >= 2.0 * (1.0 + alpha) * eps
    oracle_idx = int(np.flatnonzero(margin_feasible)[np.argmax(true_c[margin_feasible])]) if np.any(margin_feasible) else None

    rng = np.random.default_rng(seed)
    selected = np.full(repetitions, -1, dtype=int)
    selected_risk = np.full(repetitions, np.nan, dtype=float)
    selected_coverage = np.full(repetitions, np.nan, dtype=float)
    selected_emp_coverage = np.full(repetitions, np.nan, dtype=float)
    passing_count = np.zeros(repetitions, dtype=int)

    for r in range(repetitions):
        idx = rng.choice(len(scores), size=n, p=score_mass)
        errors = rng.random(n) < eta[idx]
        empirical_c = np.array([(idx >= j).mean() for j in range(len(scores))])
        empirical_b = np.array([((idx >= j) & errors).mean() for j in range(len(scores))])
        passes = (empirical_b + eps + rho <= alpha * (empirical_c - eps)) & (empirical_c - eps > rho)
        passing_count[r] = int(passes.sum())
        if not np.any(passes):
            continue
        # Empirical coverage maximization; deterministic first-index tie break.
        feasible = np.flatnonzero(passes)
        chosen = int(feasible[np.argmax(empirical_c[feasible])])
        selected[r] = chosen
        selected_risk[r] = true_risk[chosen]
        selected_coverage[r] = true_c[chosen]
        selected_emp_coverage[r] = empirical_c[chosen]

    selected_mask = selected >= 0
    risk_fail_mask = selected_mask & (selected_risk > alpha + 1e-12)
    # The oracle comparison is only asserted when the margin-qualified oracle exists.
    if oracle_idx is None:
        coverage_gap = np.full(repetitions, np.nan)
    else:
        coverage_gap = np.where(selected_mask, true_c[oracle_idx] - selected_coverage, np.nan)

    result = {
        "schema": "finite-sample-learned-frontier-audit-v1",
        "seed": seed,
        "repetitions": repetitions,
        "n": n,
        "alpha": alpha,
        "rho": rho,
        "delta": delta,
        "epsilon": eps,
        "scores": scores.tolist(),
        "score_mass": score_mass.tolist(),
        "conditional_error": eta.tolist(),
        "rules": names,
        "population_coverage": true_c.tolist(),
        "population_accepted_error": true_b.tolist(),
        "population_robust_risk": true_risk.tolist(),
        "population_slack": slack.tolist(),
        "margin_qualified_rules": [names[i] for i in np.flatnonzero(margin_feasible)],
        "margin_oracle_rule": names[oracle_idx] if oracle_idx is not None else None,
        "pass_rate": float(selected_mask.mean()),
        "no_certificate_rate": float((~selected_mask).mean()),
        "risk_failure_rate_conditional_on_selection": float(risk_fail_mask.sum() / max(1, selected_mask.sum())),
        "risk_failure_rate_unconditional": float(risk_fail_mask.mean()),
        "max_observed_coverage_gap_to_margin_oracle": float(np.nanmax(coverage_gap)) if np.any(np.isfinite(coverage_gap)) else None,
        "coverage_gap_bound": 2.0 * eps,
        "selected_rule_counts": {names[i]: int((selected == i).sum()) for i in range(m)},
        "passing_count_histogram": {str(i): int((passing_count == i).sum()) for i in range(m + 1)},
        "theorem_check": {
            "simulated_unconditional_failure_le_delta": bool(risk_fail_mask.mean() <= delta),
            "oracle_gap_bound_checked_only_when_margin_oracle_exists": oracle_idx is not None,
            "is_confirmatory": False,
        },
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=1000)
    parser.add_argument("--n", type=int, default=8192)
    args = parser.parse_args()
    result = audit(repetitions=args.repetitions, n=args.n)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    receipt = args.output.with_name(args.output.stem + ".receipt.json")
    receipt.write_text(json.dumps({"output": str(args.output), "sha256": digest, "schema": result["schema"]}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sha256": digest, "risk_failure_rate": result["risk_failure_rate_unconditional"], "pass_rate": result["pass_rate"]}, sort_keys=True))


if __name__ == "__main__":
    main()
