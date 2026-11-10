#!/usr/bin/env python3
"""Validate a finite-sample, data-driven TV-robust threshold frontier.

This is a theory-validation simulation. It is intentionally independent of
the claim-bearing study and writes outputs below a caller-selected directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "frontier_profile_exploratory_preregistration_v1.md"
SCOPE_ID = "shift-robust-selective-risk-frontier-profile-exploratory-v1"
ALPHA = 0.05
RHO = 0.01
DELTA = 0.05
N_BINS = 40
DEFAULT_SAMPLE_SIZES = (64, 128, 256, 512)
DEFAULT_REPLICATES = 1000
DEFAULT_MASTER_SEED = 20261112
PROFILES = ("monotone", "nonmonotone", "hard")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(master: int, *parts: object) -> int:
    payload = "\0".join([str(master), *map(str, parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def profile_eta(profile: str, n_bins: int = N_BINS) -> np.ndarray:
    score = np.arange(n_bins, dtype=float)
    if profile == "monotone":
        # The mean error is just above alpha-rho, so full coverage is
        # infeasible while high-confidence suffixes remain feasible.
        eta = 0.020 + 0.100 * np.exp(-score / 8.0)
    elif profile == "nonmonotone":
        # Both tails are useful but the middle is harmful. This creates a
        # disconnected finite-support frontier that a suffix threshold cannot
        # attain.
        eta = 0.030 + 0.120 * np.exp(-((score - 20.0) / 4.5) ** 2)
    elif profile == "hard":
        eta = 0.040 + 0.040 * np.exp(-score / 10.0)
    else:
        raise ValueError(f"unknown profile: {profile}")
    return eta.astype(float)


def population_thresholds(eta: np.ndarray, alpha: float = ALPHA, rho: float = RHO) -> list[dict[str, float | int | bool]]:
    mass = np.full(eta.size, 1.0 / eta.size)
    rows: list[dict[str, float | int | bool]] = []
    for cut in range(eta.size):
        accepted = np.arange(eta.size) >= cut
        coverage = float(np.dot(mass, accepted.astype(float)))
        error_mass = float(np.dot(mass * eta, accepted.astype(float)))
        slack = float(alpha * coverage - error_mass - rho)
        robust_risk = float(min(1.0, (error_mass + rho) / coverage)) if coverage > 0 else None
        rows.append({
            "cut": int(cut), "coverage": coverage, "error_mass": error_mass,
            "slack": slack, "robust_risk": robust_risk,
            "population_pass": bool(slack >= -1e-12),
        })
    return rows


def finite_support_frontier(eta: np.ndarray, alpha: float = ALPHA, rho: float = RHO) -> dict[str, object]:
    """Maximize the sufficient weighted certificate over bin selectors."""
    mass = np.full(eta.size, 1.0 / eta.size)
    w = alpha - eta
    accepted = np.zeros(eta.size, dtype=float)
    total_slack = float(np.dot(mass, w))
    positive_slack = float(np.dot(mass, np.maximum(w, 0.0)))
    if total_slack >= rho - 1e-12:
        accepted[:] = 1.0
    elif positive_slack >= rho - 1e-12:
        accepted[w >= 0.0] = 1.0
        remaining = positive_slack - rho
        for idx in np.argsort(-w, kind="stable"):
            if w[idx] >= 0.0:
                continue
            cost = mass[idx] * (-w[idx])
            if cost <= remaining + 1e-12:
                accepted[idx] = 1.0
                remaining -= cost
            elif remaining > 0.0:
                accepted[idx] = remaining / cost
                remaining = 0.0
                break
    coverage = min(1.0, float(np.dot(mass, accepted)))
    slack = float(np.dot(mass * accepted, w))
    return {
        "coverage": coverage, "slack": slack,
        "feasible": bool(slack >= rho - 1e-10),
        "accepted_fraction": accepted.tolist(),
    }


def empirical_thresholds(
    bin_counts: np.ndarray,
    error_counts: np.ndarray,
    epsilon: float,
    alpha: float = ALPHA,
    rho: float = RHO,
) -> list[dict[str, float | int | bool]]:
    n = int(bin_counts.sum())
    suffix_counts = np.cumsum(bin_counts[::-1])[::-1]
    suffix_errors = np.cumsum(error_counts[::-1])[::-1]
    rows: list[dict[str, float | int | bool]] = []
    for cut in range(bin_counts.size):
        count = int(suffix_counts[cut])
        errors = int(suffix_errors[cut])
        coverage = count / n
        error_mass = errors / n
        c_lower = max(0.0, coverage - epsilon)
        q_upper = min(1.0, error_mass + epsilon)
        passed = bool(q_upper + rho <= alpha * c_lower)
        rows.append({
            "cut": int(cut), "accepted": count, "errors": errors,
            "coverage": coverage, "error_mass": error_mass,
            "coverage_lower": c_lower, "error_mass_upper": q_upper,
            "passed": passed,
        })
    return rows


def select_threshold(rows: list[dict[str, float | int | bool]]) -> int | None:
    passing = [row for row in rows if bool(row["passed"])]
    return int(min(row["cut"] for row in passing)) if passing else None


def simulate_replicate(profile: str, n: int, master_seed: int, replicate: int) -> dict[str, object]:
    eta = profile_eta(profile)
    mass = np.full(eta.size, 1.0 / eta.size)
    seed = stable_seed(master_seed, "finite-frontier", profile, n, replicate)
    rng = np.random.default_rng(seed)
    bins = rng.choice(eta.size, size=n, p=mass)
    errors = rng.random(n) < eta[bins]
    bin_counts = np.bincount(bins, minlength=eta.size).astype(np.int64)
    error_counts = np.bincount(bins, weights=errors.astype(np.int64), minlength=eta.size).astype(np.int64)
    epsilon = math.sqrt(math.log(4.0 / DELTA) / (2.0 * n))
    empirical = empirical_thresholds(bin_counts, error_counts, epsilon)
    selected_cut = select_threshold(empirical)
    population = population_thresholds(eta)
    population_pass = [row for row in population if bool(row["population_pass"])]
    threshold_oracle = population_pass[0] if population_pass else None
    margin_cutoff = 2.0 * (1.0 + ALPHA) * epsilon
    margin_pass = [row for row in population if float(row["slack"]) >= margin_cutoff - 1e-12]
    margin_oracle = margin_pass[0] if margin_pass else None
    frontier = finite_support_frontier(eta)

    q_hat = np.asarray([float(row["error_mass"]) for row in empirical])
    c_hat = np.asarray([float(row["coverage"]) for row in empirical])
    q = np.asarray([float(row["error_mass"]) for row in population])
    c = np.asarray([float(row["coverage"]) for row in population])
    dkw_all = bool(
        np.all(q <= q_hat + epsilon + 1e-14)
        and np.all(c >= c_hat - epsilon - 1e-14)
        and np.all(q_hat <= q + epsilon + 1e-14)
        and np.all(c_hat >= c - epsilon - 1e-14)
    )
    if selected_cut is None:
        selected = None
        selected_coverage = 0.0
        selected_risk = None
        selected_slack = None
        risk_failure = False
    else:
        selected = population[selected_cut]
        selected_coverage = float(selected["coverage"])
        selected_risk = float(selected["robust_risk"])
        selected_slack = float(selected["slack"])
        risk_failure = bool(selected_risk > ALPHA + 1e-12)
    oracle_coverage = float(threshold_oracle["coverage"]) if threshold_oracle else 0.0
    margin_coverage = float(margin_oracle["coverage"]) if margin_oracle else None
    oracle_gap = oracle_coverage - selected_coverage
    margin_gap = margin_coverage - selected_coverage if margin_coverage is not None else None
    margin_bound_violation = bool(margin_gap > 2.0 * epsilon + 1e-12) if margin_gap is not None else False
    return {
        "profile": profile, "n": int(n), "replicate": int(replicate), "seed": int(seed),
        "epsilon": epsilon, "selected_cut": selected_cut,
        "selected_coverage": selected_coverage, "selected_risk": selected_risk,
        "selected_slack": selected_slack, "risk_failure": risk_failure,
        "vacuous": selected_cut is None, "dkw_all": dkw_all,
        "threshold_oracle_coverage": oracle_coverage, "oracle_gap": oracle_gap,
        "margin_oracle_coverage": margin_coverage, "margin_gap": margin_gap,
        "margin_bound_violation": margin_bound_violation,
        "frontier_coverage": float(frontier["coverage"]),
        "frontier_gap": float(frontier["coverage"]) - selected_coverage,
        "population_feasible_thresholds": len(population_pass),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write empty row set")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]], sample_sizes: tuple[int, ...], replicates: int) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for profile in PROFILES:
        for n in sample_sizes:
            cell = [row for row in rows if row["profile"] == profile and int(row["n"]) == n]
            selected = [row for row in cell if not bool(row["vacuous"])]
            margin = [row for row in cell if row["margin_oracle_coverage"] is not None]
            mean = lambda key: float(np.mean([float(row[key]) for row in cell]))
            result.append({
                "profile": profile, "n": n, "replicates": len(cell),
                "expected_replicates": replicates,
                "vacuity_rate": float(np.mean([bool(row["vacuous"]) for row in cell])),
                "selected_rate": len(selected) / len(cell),
                "risk_failure_rate_all": float(np.mean([bool(row["risk_failure"]) for row in cell])),
                "risk_failure_rate_selected": float(np.mean([bool(row["risk_failure"]) for row in selected])) if selected else None,
                "dkw_failure_rate": float(np.mean([not bool(row["dkw_all"]) for row in cell])),
                "mean_selected_coverage": mean("selected_coverage"),
                "mean_threshold_oracle_coverage": mean("threshold_oracle_coverage"),
                "mean_oracle_gap": mean("oracle_gap"),
                "mean_frontier_coverage": mean("frontier_coverage"),
                "mean_frontier_gap": mean("frontier_gap"),
                "margin_cells": len(margin),
                "margin_bound_violation_rate": float(np.mean([bool(row["margin_bound_violation"]) for row in margin])) if margin else None,
                "mean_margin_gap": float(np.mean([float(row["margin_gap"]) for row in margin])) if margin else None,
            })
    return result


def render_report(summary: dict[str, object], cells: list[dict[str, object]]) -> str:
    lines = [
        "# Finite-sample learnable frontier validation",
        "",
        "This is an exploratory numerical validation of the stated DKW threshold theorem. It is independent of the v7 claim-bearing cohort.",
        "",
        f"- Scope: `{summary['scope_id']}`",
        f"- Master seed: `{summary['master_seed']}`",
        f"- Profiles: `{', '.join(PROFILES)}`",
        f"- Sample sizes: `{summary['sample_sizes']}`",
        f"- Replicates per cell: `{summary['replicates']}`",
        "",
        "## Results",
        "",
        "| profile | N | vacuity | risk failures (all) | risk failures (selected) | DKW failures | mean threshold gap | mean frontier gap | margin-bound violations |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in cells:
        fmt = lambda value: "NA" if value is None else f"{float(value):.4f}"
        lines.append(
            f"| {row['profile']} | {row['n']} | {fmt(row['vacuity_rate'])} | "
            f"{fmt(row['risk_failure_rate_all'])} | {fmt(row['risk_failure_rate_selected'])} | "
            f"{fmt(row['dkw_failure_rate'])} | {fmt(row['mean_oracle_gap'])} | "
            f"{fmt(row['mean_frontier_gap'])} | {fmt(row['margin_bound_violation_rate'])} |"
        )
    lines.extend([
        "",
        "Risk failures are counted only when a threshold is selected and its exact population TV-robust risk exceeds alpha. A high vacuity rate means the finite-sample certificate is uninformative at that N/profile; it is not a risk failure.",
        "",
        "The frontier gap compares the learned suffix rule with the unrestricted finite-support certificate frontier, which may be disconnected for the nonmonotone profile. This is a selector-class comparison, not a claim that the fractional frontier is attained by a score threshold.",
        "",
        "The results are simulation evidence and do not replace a proof or establish distribution-free population validity beyond the declared model.",
    ])
    return "\n".join(lines) + "\n"


def run(output: Path, storage_root: Path, sample_sizes: tuple[int, ...] = DEFAULT_SAMPLE_SIZES,
        replicates: int = DEFAULT_REPLICATES, master_seed: int = DEFAULT_MASTER_SEED) -> dict[str, object]:
    output = output.resolve()
    storage_root = storage_root.resolve()
    if not output.is_relative_to(storage_root):
        raise RuntimeError(f"output must be under storage root: {storage_root}")
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output: {output}")
    if any(n < 1 for n in sample_sizes) or replicates < 1:
        raise ValueError("sample sizes and replicates must be positive")
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    shutil.copy2(Path(__file__).resolve(), snapshot / Path(__file__).name)
    shutil.copy2(PROTOCOL, snapshot / PROTOCOL.name)
    auditor = HERE / "audit_frontier_profile_exploratory.py"
    if auditor.is_file():
        shutil.copy2(auditor, snapshot / auditor.name)
    rows = [
        simulate_replicate(profile, n, master_seed, replicate)
        for profile in PROFILES
        for n in sample_sizes
        for replicate in range(replicates)
    ]
    cell_summary = summarize(rows, sample_sizes, replicates)
    config = {
        "scope_id": SCOPE_ID, "status": "exploratory_theory_validation",
        "alpha": ALPHA, "rho": RHO, "delta": DELTA, "n_bins": N_BINS,
        "profiles": list(PROFILES), "sample_sizes": list(sample_sizes),
        "replicates": replicates, "master_seed": master_seed,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(output / "replicate_rows.csv", rows)
    write_csv(output / "cell_summary.csv", cell_summary)
    summary = {
        **config,
        "runner_sha256": sha256(Path(__file__).resolve()),
        "protocol_sha256": sha256(PROTOCOL),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "row_count": len(rows),
        "cells": cell_summary,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "REPORT.md").write_text(render_report(summary, cell_summary), encoding="utf-8")
    files = [path for path in output.rglob("*") if path.is_file()]
    inventory = {str(path.relative_to(output)): sha256(path) for path in sorted(files)}
    (output / "SHA256SUMS.json").write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path, default=None)
    parser.add_argument("--sample-sizes", type=int, nargs="+", default=list(DEFAULT_SAMPLE_SIZES))
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_MASTER_SEED)
    args = parser.parse_args()
    run(args.output, args.storage_root or args.output.parent, tuple(args.sample_sizes), args.replicates, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
