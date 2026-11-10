#!/usr/bin/env python3
"""Independent arithmetic and provenance checks for one selective-risk run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ENVIRONMENTS = ("GaussianMargin-v1", "ImbalancedMargin-v1")
CONDITIONS = ("nominal", "bounded_shift", "stress")
METHODS = ("nominal", "robust")
THRESHOLDS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
ALPHA = 0.05
DELTA = 0.05
RHO = 0.01
N_POINTS = 256


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a: float | None, b: float | None, tol: float = 1e-12) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= tol


def audit(run_dir: Path, source: Path) -> dict:
    summary_path = run_dir / "study_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    checks: list[str] = []
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        (checks if condition else failures).append(message)

    check(summary.get("scope_id") == "shift-robust-selective-risk-v1", "scope id is frozen selective-risk scope")
    check(summary.get("master_seed") == 20261119, "confirmatory v5 master seed matches preregistration")
    check(summary.get("source_sha256") == sha256(source), "runner source hash matches summary")
    check(summary.get("calibration_roots_per_environment") == 512, "calibration root count matches preregistration")
    check(summary.get("confirmation_roots_per_cell") == 512, "confirmation root count matches preregistration")
    check(summary.get("points_per_root") == N_POINTS, "point count per root matches preregistration")

    cal_recomputed: dict[str, dict] = {}
    for env in ENVIRONMENTS:
        path = run_dir / f"calibration_{env}.csv"
        rows = read_csv(path)
        by_theta: dict[float, list[dict[str, str]]] = {theta: [] for theta in THRESHOLDS}
        for row in rows:
            by_theta[float(row["threshold"])].append(row)
        root_ids = {int(r["root"]) for r in rows}
        check(len(root_ids) == 512 and root_ids == set(range(512)), f"{env}: 512 unique calibration root IDs")
        check(all(len(by_theta[t]) == 512 for t in THRESHOLDS), f"{env}: one row per root and threshold")
        check(all(int(r["n"]) == N_POINTS for r in rows), f"{env}: calibration point counts are complete")
        n_total = sum(int(r["n"]) for r in by_theta[THRESHOLDS[0]])
        eps = math.sqrt(math.log(4.0 * len(THRESHOLDS) / DELTA) / (2.0 * n_total))
        bounds = {}
        for theta in THRESHOLDS:
            subset = by_theta[theta]
            errors = sum(int(r["errors"]) for r in subset)
            accepted = sum(int(r["accepted"]) for r in subset)
            q_upper = min(1.0, errors / n_total + eps)
            c_lower = max(0.0, accepted / n_total - eps)
            bounds[theta] = {
                "q_upper": q_upper,
                "c_lower": c_lower,
                "nominal_selective_upper": q_upper / c_lower if c_lower > 0 else None,
                "tv_certificate_slack": ALPHA * c_lower - q_upper - RHO,
            }
        nominal = next((t for t in THRESHOLDS if bounds[t]["c_lower"] > 0 and bounds[t]["nominal_selective_upper"] <= ALPHA), None)
        robust = next((t for t in THRESHOLDS if bounds[t]["c_lower"] > RHO and bounds[t]["tv_certificate_slack"] >= 0), None)
        stated = summary["calibration"][env]
        for method, theta in (("nominal", nominal), ("robust", robust)):
            check((stated[method] is None) == (theta is None), f"{env}/{method}: certificate availability matches raw-data recomputation")
            if theta is not None:
                check(float(stated[method]["threshold"]) == theta, f"{env}/{method}: selected threshold recomputes")
                check(close(float(stated[method]["coverage_lower"]), bounds[theta]["c_lower"]), f"{env}/{method}: coverage lower bound recomputes")
                check(close(float(stated[method]["marginal_upper"]), bounds[theta]["q_upper"]), f"{env}/{method}: accepted-error upper bound recomputes")
        cal_recomputed[env] = {"nominal": nominal, "robust": robust, "n": n_total, "epsilon": eps}

    expected_cells = 0
    for env in ENVIRONMENTS:
        for method in METHODS:
            threshold = cal_recomputed[env][method]
            expected_threshold = threshold
            for condition in CONDITIONS:
                path = run_dir / f"confirmation_{env}_{method}_{condition}.csv"
                rows = read_csv(path)
                expected_cells += 1
                roots = {int(r["root"]) for r in rows}
                check(len(rows) == 512 and roots == set(range(512)), f"{env}/{method}/{condition}: complete unique confirmation roots")
                check(all(int(r["n"]) == N_POINTS for r in rows), f"{env}/{method}/{condition}: point counts are complete")
                if expected_threshold is None:
                    check(all(r["threshold"] == "infinity" and int(r["accepted"]) == 0 for r in rows), f"{env}/{method}/{condition}: no-certificate path abstains")
                else:
                    check(all(float(r["threshold"]) == expected_threshold for r in rows), f"{env}/{method}/{condition}: frozen threshold matches calibration")
                accepted = sum(int(r["accepted"]) for r in rows)
                errors = sum(int(r["errors"]) for r in rows)
                n_total = len(rows) * N_POINTS
                coverage = accepted / n_total
                marginal = errors / n_total
                risk = errors / accepted if accepted else None
                eps = math.sqrt(math.log(2.0 * 24.0 / DELTA) / (2.0 * n_total))
                coverage_lower = max(0.0, coverage - eps)
                risk_upper = min(1.0, (marginal + eps) / coverage_lower) if coverage_lower > 0 else None
                stated = summary["confirmation"][f"{env}/{method}/{condition}"]
                check(close(float(stated["coverage"]), coverage), f"{env}/{method}/{condition}: coverage recomputes")
                check(close(float(stated["marginal_risk"]), marginal), f"{env}/{method}/{condition}: marginal risk recomputes")
                check(close(stated["selective_risk"], risk), f"{env}/{method}/{condition}: selective risk recomputes")
                check(close(stated["selective_risk_upper_simultaneous"], risk_upper), f"{env}/{method}/{condition}: simultaneous upper bound recomputes")
    check(expected_cells == 12, "all 12 confirmation cells are present")

    return {
        "schema": "afb-shift-selective-risk-result-audit-v1",
        "run_dir": str(run_dir),
        "runner_sha256": sha256(source),
        "checks_passed": len(checks),
        "failures": failures,
        "checks": checks,
        "calibration_recomputed": cal_recomputed,
        "status": "PASS" if not failures else "FAIL",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("experiments/shift_robust_selective_risk/run_study.py"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.run_dir.resolve(), args.source.resolve())
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
