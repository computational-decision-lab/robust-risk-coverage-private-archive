#!/usr/bin/env python3
"""Fresh selective-risk calibration study with no policy or deployment object."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np

SCOPE_ID = "shift-robust-selective-risk-v1"
# The repository version accepts a caller-selected output root.  The
# claim-bearing run used a separately mounted artifact volume.
HK_ROOT = Path(os.environ.get("SELECTIVE_RISK_STORAGE_ROOT", Path.cwd()))
THRESHOLDS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
ALPHA = 0.05
N_POINTS = 256
ENVIRONMENTS = ("GaussianMargin-v1", "ImbalancedMargin-v1")
CONDITIONS = ("nominal", "bounded_shift", "stress")
DELTA = 0.05
SHIFT_RADIUS = 0.01


def stable_seed(master: int, *parts: object) -> int:
    payload = "\0".join([str(master), *map(str, parts)]).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _sample_base(environment: str, stress: bool, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    if environment == "GaussianMargin-v1":
        latent = rng.normal(0.0, 1.0, n)
        x = latent + rng.normal(0.0, 0.35 if not stress else 0.75, n)
        y = (latent + rng.normal(0.0, 0.10 if not stress else 0.20, n) >= 0).astype(int)
    elif environment == "ImbalancedMargin-v1":
        prior = 0.50 if not stress else 0.68
        y = rng.binomial(1, prior, n)
        class_mean = np.where(y == 1, 1.0, -1.0)
        x = class_mean + rng.normal(0.0, 0.75 if not stress else 1.15, n)
    else:
        raise ValueError(environment)
    # The score is fixed and transparent: a signed margin with no fitted model.
    score = x
    return score, y


def sample(environment: str, condition: str, seed: int, n: int = N_POINTS) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if condition in {"nominal", "stress"}:
        return _sample_base(environment, condition == "stress", rng, n)
    if condition == "bounded_shift":
        # A rho-contamination mixture has TV distance at most rho from nominal.
        nominal_score, nominal_y = _sample_base(environment, False, rng, n)
        shifted_score, shifted_y = _sample_base(environment, True, rng, n)
        use_shift = rng.random(n) < SHIFT_RADIUS
        return np.where(use_shift, shifted_score, nominal_score), np.where(use_shift, shifted_y, nominal_y)
    raise ValueError(condition)


def curve(score: np.ndarray, y: np.ndarray) -> list[dict[str, float]]:
    prediction = (score >= 0.0).astype(int)
    error = prediction != y
    rows: list[dict[str, float]] = []
    for threshold in THRESHOLDS:
        accepted = np.abs(score) >= threshold
        accepted_n = int(accepted.sum())
        errors = int((accepted & error).sum())
        rows.append({
            "threshold": float(threshold),
            "accepted": accepted_n,
            "errors": errors,
            "n": int(score.size),
            "coverage": accepted_n / score.size,
            "marginal_risk": errors / score.size,
            "selective_risk": errors / accepted_n if accepted_n else 0.0,
        })
    return rows


def choose(calibration_rows: Iterable[dict[str, float]]) -> dict:
    rows = list(calibration_rows)
    # Each root contributes one curve row per threshold; use one threshold
    # slice for the population denominator rather than counting the curve
    # seven times.
    total_n = sum(int(row["n"]) for row in rows if row["threshold"] == THRESHOLDS[0])
    family_delta = DELTA
    eps = np.sqrt(np.log(4.0 * len(THRESHOLDS) / family_delta) / (2.0 * total_n))
    threshold_bounds = {}
    for threshold in THRESHOLDS:
        subset = [row for row in rows if row["threshold"] == threshold]
        errors = sum(int(row["errors"]) for row in subset)
        accepted = sum(int(row["accepted"]) for row in subset)
        marginal_hat = errors / total_n
        coverage_hat = accepted / total_n
        marginal_upper = min(1.0, marginal_hat + eps)
        coverage_lower = max(0.0, coverage_hat - eps)
        threshold_bounds[threshold] = {
            "threshold": threshold,
            "marginal_upper": marginal_upper,
            "coverage_lower": coverage_lower,
            "nominal_selective_upper": marginal_upper / coverage_lower if coverage_lower > 0 else None,
        "tv_ratio_bound_conservative": (marginal_upper + SHIFT_RADIUS) / (coverage_lower - SHIFT_RADIUS)
            if coverage_lower > SHIFT_RADIUS else None,
        "tv_certificate_slack": ALPHA * coverage_lower - marginal_upper - SHIFT_RADIUS,
        }
    nominal = next((threshold_bounds[t] for t in THRESHOLDS
                    if threshold_bounds[t]["nominal_selective_upper"] is not None
                    and threshold_bounds[t]["nominal_selective_upper"] <= ALPHA), None)
    robust = next((threshold_bounds[t] for t in THRESHOLDS
                   if threshold_bounds[t]["coverage_lower"] > SHIFT_RADIUS
                   and threshold_bounds[t]["tv_certificate_slack"] >= 0), None)
    return {
        "alpha": ALPHA,
        "delta": family_delta,
        "epsilon": float(eps),
        "n_points": total_n,
        "threshold_bounds": threshold_bounds,
        "nominal": nominal,
        "robust": robust,
        "shift_radius": SHIFT_RADIUS,
        "rule": "highest-coverage threshold satisfying the sharp TV selective-risk condition",
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output: Path, calibration_roots: int, confirmation_roots: int, seed: int) -> None:
    output = output.resolve()
    if not str(output).startswith(str(HK_ROOT.resolve()) + "/"):
        raise RuntimeError("outputs must be under the selected storage root")
    output.mkdir(parents=True, exist_ok=True)
    calibration_summary = {}
    for env in ENVIRONMENTS:
        rows: list[dict] = []
        for root in range(calibration_roots):
            scores, labels = sample(env, "nominal", stable_seed(seed, "calibration", env, root))
            for item in curve(scores, labels):
                item.update({"environment": env, "root": root, "phase": "calibration"})
                rows.append(item)
        write_csv(output / f"calibration_{env}.csv", rows)
        calibration_summary[env] = choose(rows)
    confirmation_summary = {}
    for env in ENVIRONMENTS:
        for method in ("nominal", "robust"):
            choice = calibration_summary[env][method]
            threshold = float(choice["threshold"]) if choice is not None else None
            for condition in CONDITIONS:
                rows: list[dict] = []
                for root in range(confirmation_roots):
                    scores, labels = sample(env, condition, stable_seed(seed, "confirmation", env, condition, root))
                    if threshold is None:
                        selected = {
                            "threshold": "infinity",
                            "accepted": 0,
                            "errors": 0,
                            "n": int(scores.size),
                            "coverage": 0.0,
                            "marginal_risk": 0.0,
                            "selective_risk": "undefined",
                        }
                    else:
                        selected = [row for row in curve(scores, labels) if row["threshold"] == threshold][0]
                    rows.append({"environment": env, "condition": condition, "method": method, "root": root, **selected})
                write_csv(output / f"confirmation_{env}_{method}_{condition}.csv", rows)
                accepted = np.asarray([row["accepted"] for row in rows], dtype=float)
                errors = np.asarray([row["errors"] for row in rows], dtype=float)
                n_total = len(rows) * N_POINTS
                risk_eps = float(np.sqrt(np.log(2.0 * 24.0 / DELTA) / (2.0 * n_total)))
                coverage = float(accepted.sum() / n_total)
                marginal = float(errors.sum() / n_total)
                coverage_lower = max(0.0, coverage - risk_eps)
                confirmation_summary[f"{env}/{method}/{condition}"] = {
                    "threshold": threshold,
                    "roots": len(rows),
                    "points": n_total,
                    "coverage": coverage,
                    "marginal_risk": marginal,
                    "selective_risk": float(errors.sum() / accepted.sum()) if accepted.sum() else None,
                    "selective_risk_upper_simultaneous": min(1.0, (marginal + risk_eps) / coverage_lower) if coverage_lower > 0 else None,
                    "zero_accepted_roots": int(np.sum(accepted == 0)),
                    "risk_epsilon": risk_eps,
                    "calibration_nominal_bound": calibration_summary[env]["nominal"]["nominal_selective_upper"] if calibration_summary[env]["nominal"] else None,
                    "calibration_tv_ratio_bound_conservative": calibration_summary[env]["robust"]["tv_ratio_bound_conservative"] if calibration_summary[env]["robust"] else None,
                    "calibration_tv_certificate_slack": calibration_summary[env]["robust"]["tv_certificate_slack"] if calibration_summary[env]["robust"] else None,
                }
    payload = {
        "schema": "afb-shift-robust-selective-risk-study-v1",
        "scope_id": SCOPE_ID,
        "master_seed": seed,
        "calibration_roots_per_environment": calibration_roots,
        "confirmation_roots_per_cell": confirmation_roots,
        "points_per_root": N_POINTS,
        "thresholds": list(THRESHOLDS),
        "alpha": ALPHA,
        "delta": DELTA,
        "shift_radius": SHIFT_RADIUS,
        "score": "fixed signed margin x; prediction=1[x>=0]; abstain when |x|<threshold",
        "calibration": calibration_summary,
        "confirmation": confirmation_summary,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (output / "study_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-roots", type=int, default=512)
    parser.add_argument("--confirmation-roots", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261113)
    args = parser.parse_args()
    run(args.output, args.calibration_roots, args.confirmation_roots, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
