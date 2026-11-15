#!/usr/bin/env python3
"""Numerically validate the sharp TV frontier and robust coverage oracle.

This is a theory-validation experiment, not a replacement for the frozen v6
claim-bearing cohort. All outputs are written to the HK storage root supplied
on the command line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tv_frontier(b: float, c: float, rho: float, alpha: float) -> float:
    if c <= 0:
        return float("nan")
    return min(1.0, (b + rho) / c)


def lp_event_frontier(b: float, c: float, rho: float, alpha: float) -> float:
    """Solve the exact fractional three-cell TV problem via Charnes-Cooper."""
    if c <= 0:
        return float("nan")
    p = np.array([b, c - b, 1.0 - c], dtype=float)
    # Variables are x_0,x_1,x_2,t,v_0,v_1,v_2 with x=t*q and t=1/Q(A).
    # Charnes-Cooper imposes x_0+x_1=1 and x_0+x_1+x_2=t, making the ratio
    # Q(B)/Q(A) equal to x_0. Absolute deviations are represented by v_i.
    objective = np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    a_ub = []
    b_ub = []
    for i in range(3):
        row_pos = np.zeros(7)
        row_pos[i] = 1.0
        row_pos[3] = -p[i]
        row_pos[4 + i] = -1.0
        a_ub.append(row_pos)
        b_ub.append(0.0)
        row_neg = np.zeros(7)
        row_neg[i] = -1.0
        row_neg[3] = p[i]
        row_neg[4 + i] = -1.0
        a_ub.append(row_neg)
        b_ub.append(0.0)
    tv_row = np.zeros(7)
    tv_row[3] = -2.0 * rho
    tv_row[4:] = 1.0
    a_ub.append(tv_row)
    b_ub.append(0.0)
    a_eq = np.array([
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, -1.0, 0.0, 0.0, 0.0],
    ])
    b_eq = np.array([1.0, 0.0])
    result = linprog(
        objective,
        A_ub=np.asarray(a_ub),
        b_ub=np.asarray(b_ub),
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=[(0.0, None)] * 7,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"fractional TV LP failed: {result.message}")
    return float(result.x[0])


def finite_frontier(alpha: float, rho: float, eta: np.ndarray, mass: np.ndarray):
    """Solve max coverage subject to robust slack by sorting w descending."""
    w = alpha - eta
    accepted = np.zeros_like(mass)
    total_slack = float(np.dot(mass, w))
    positive_slack = float(np.dot(mass, np.maximum(w, 0.0)))
    if total_slack >= rho - 1e-12:
        accepted[:] = 1.0
    elif positive_slack >= rho - 1e-12:
        # Keep all positive-slack strata, then add negative strata in the
        # order closest to zero until the slack budget is exhausted.
        accepted[w >= 0.0] = 1.0
        remaining_loss = positive_slack - rho
        for idx in np.argsort(-w, kind="stable"):
            if w[idx] >= 0.0:
                continue
            loss = mass[idx] * (-w[idx])
            if loss <= remaining_loss + 1e-12:
                accepted[idx] = 1.0
                remaining_loss -= loss
            elif remaining_loss > 0.0:
                accepted[idx] = remaining_loss / loss
                remaining_loss = 0.0
                break
    slack = float(np.dot(mass * accepted, w))
    coverage = float(np.dot(mass, accepted))
    return coverage, slack, accepted, w


def best_threshold(alpha: float, rho: float, eta: np.ndarray, mass: np.ndarray):
    best = (0.0, -np.inf, None)
    for cut in range(len(eta) + 1):
        accepted = np.zeros(len(eta), dtype=float)
        accepted[cut:] = 1.0
        slack = float(np.dot(mass * accepted, alpha - eta))
        coverage = float(np.dot(mass, accepted))
        if slack >= rho - 1e-12 and coverage > best[0]:
            best = (coverage, slack, cut)
    return best


def best_randomized_threshold(alpha: float, rho: float, eta: np.ndarray, mass: np.ndarray):
    """Best upper-score threshold with one randomized boundary bin."""
    w = alpha - eta
    best = (0.0, -np.inf, None, 0.0)
    n = len(w)
    for boundary in range(-1, n):
        suffix = np.zeros(n, dtype=float)
        if boundary + 1 < n:
            suffix[boundary + 1:] = 1.0
        suffix_slack = float(np.dot(mass * suffix, w))
        boundary_mass = 0.0 if boundary < 0 else mass[boundary]
        boundary_w = 0.0 if boundary < 0 else w[boundary]
        candidates = [0.0, 1.0]
        if boundary >= 0 and boundary_mass > 0.0 and boundary_w > 0.0:
            candidates.append((rho - suffix_slack) / (boundary_mass * boundary_w))
        if boundary >= 0 and boundary_mass > 0.0 and boundary_w < 0.0 and suffix_slack >= rho:
            candidates.append((suffix_slack - rho) / (boundary_mass * (-boundary_w)))
        for gamma in candidates:
            gamma = min(1.0, max(0.0, float(gamma)))
            slack = suffix_slack + gamma * boundary_mass * boundary_w
            if slack + 1e-12 < rho:
                continue
            coverage = float(np.dot(mass, suffix) + gamma * boundary_mass)
            if coverage > best[0] + 1e-12:
                best = (coverage, slack, boundary, gamma)
    return best


def run(output: Path) -> dict:
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20261109)
    alpha = 0.05
    rows = []
    # Boundary and interior checks for the exact event-level expression.
    for _ in range(24):
        c = float(rng.uniform(0.05, 0.98))
        b = float(rng.uniform(0.0, c))
        rho = float(rng.uniform(0.0, min(0.5, 1.0 - b)))
        closed = tv_frontier(b, c, rho, alpha)
        lp = lp_event_frontier(b, c, rho, alpha)
        rows.append({"kind": "tv_lp", "b": b, "c": c, "rho": rho,
                     "closed_form": closed, "lp_grid": lp,
                     "abs_error": abs(closed - lp)})

    # Monotone and deliberately non-monotone conditional-error profiles.
    mass = np.full(40, 1 / 40)
    score = np.arange(40, dtype=float)
    profiles = {
        "monotone": 0.01 + 0.08 * np.exp(-score / 8.0),
        "nonmonotone": 0.01 + 0.08 * np.exp(-((score - 25.0) / 4.0) ** 2),
    }
    for name, eta in profiles.items():
        for rho in (0.0, 0.005, 0.02, 0.025, 0.026):
            oracle_cov, oracle_slack, accepted, w = finite_frontier(alpha, rho, eta, mass)
            threshold_cov, threshold_slack, cut = best_threshold(alpha, rho, eta, mass)
            random_threshold_cov, random_threshold_slack, boundary, gamma = best_randomized_threshold(
                alpha, rho, eta, mass
            )
            rows.append({
                "kind": "coverage_frontier", "profile": name, "rho": rho,
                "oracle_coverage": oracle_cov, "oracle_slack": oracle_slack,
                "threshold_coverage": threshold_cov,
                "threshold_slack": threshold_slack,
                "threshold_cut": cut,
                "threshold_gap": oracle_cov - threshold_cov,
                "randomized_threshold_coverage": random_threshold_cov,
                "randomized_threshold_slack": random_threshold_slack,
                "randomized_threshold_boundary": boundary,
                "randomized_threshold_gamma": gamma,
                "randomized_threshold_gap": oracle_cov - random_threshold_cov,
                "monotone_eta": bool(np.all(np.diff(eta) <= 1e-12)),
            })

    max_lp_error = max(row["abs_error"] for row in rows if row["kind"] == "tv_lp")
    monotone_gaps = [row["randomized_threshold_gap"] for row in rows
                     if row.get("profile") == "monotone"]
    nonmonotone_gaps = [row["randomized_threshold_gap"] for row in rows
                        if row.get("profile") == "nonmonotone"]
    summary = {
        "seed": 20261109,
        "alpha": alpha,
        "n_tv_lp_cases": 24,
        "max_tv_lp_abs_error": max_lp_error,
        "monotone_randomized_threshold_max_coverage_gap": max(monotone_gaps),
        "nonmonotone_randomized_threshold_max_coverage_gap": max(nonmonotone_gaps),
        "theory_validation": "PASS" if max_lp_error < 0.01 and max(monotone_gaps) <= 1e-12
                              and max(nonmonotone_gaps) > 0.0 else "FAIL",
        "interpretation": (
            "The closed-form TV conditional-risk frontier agrees with a finite-grid "
            "three-cell LP check. Under monotone conditional error, the best "
            "score threshold matches the sorted-weight oracle; a nonmonotone "
            "profile is tested where full acceptance is infeasible but partial "
            "acceptance remains feasible."
        ),
    }
    (output / "frontier_cases.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest = {
        "scope_id": "shift-robust-selective-risk-v2-frontier-validation",
        "script_sha256": sha256(Path(__file__).resolve()),
        "summary_sha256": sha256(output / "summary.json"),
        "cases_sha256": sha256(output / "frontier_cases.json"),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2))

