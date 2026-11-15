#!/usr/bin/env python3
"""Independently regenerate and audit the exploratory fitted-score cohort."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
THRESHOLDS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
ALPHA, RHO, DELTA = 0.05, 0.01, 0.05
ENVIRONMENTS = ("GaussianMargin-v1", "ImbalancedMargin-v1")
CONDITIONS = ("nominal", "bounded_shift", "stress")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(master: int, *parts: object) -> int:
    payload = "\0".join([str(master), *map(str, parts)]).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def sample_base(environment: str, stress: bool, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    if environment == "GaussianMargin-v1":
        latent = rng.normal(0.0, 1.0, n)
        x = latent + rng.normal(0.0, 0.75 if stress else 0.35, n)
        y = (latent + rng.normal(0.0, 0.20 if stress else 0.10, n) >= 0).astype(np.int8)
    else:
        y = rng.binomial(1, 0.68 if stress else 0.50, n).astype(np.int8)
        x = np.where(y == 1, 1.0, -1.0) + rng.normal(0.0, 1.15 if stress else 0.75, n)
    return x.astype(float), y


def sample(environment: str, condition: str, seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if condition in {"nominal", "stress"}:
        return sample_base(environment, condition == "stress", rng, n)
    x0, y0 = sample_base(environment, False, rng, n)
    x1, y1 = sample_base(environment, True, rng, n)
    shifted = rng.random(n) < RHO
    return np.where(shifted, x1, x0), np.where(shifted, y1, y0)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(left: float, right: float, tol: float = 2e-12) -> bool:
    return abs(left - right) <= tol


def audit(run: Path) -> dict:
    summary = json.loads((run / "study_summary.json").read_text(encoding="utf-8"))
    failures: list[str] = []
    checks: list[str] = []

    def check(condition: bool, message: str) -> None:
        (checks if condition else failures).append(message)

    check(summary["scope_id"] == "shift-robust-selective-risk-v1", "scope id matches")
    check(summary["extension_status"] == "exploratory_fitted_score", "extension is exploratory")
    check(summary["runner_sha256"] == sha256(run / "source_snapshot/run_learned_score_extension.py"), "runner snapshot hash matches receipt")
    check(summary["protocol_sha256"] == sha256(run / "source_snapshot/learned_score_extension_prereg_v1.md"), "protocol snapshot hash matches receipt")
    if (run / "source_snapshot/audit_learned_score_extension.py").is_file():
        check(sha256(run / "source_snapshot/audit_learned_score_extension.py") == sha256(Path(__file__).resolve()), "auditor snapshot matches current auditor")
    check(summary["scikit_learn"] == sklearn.__version__, "scikit-learn version matches")

    master = int(summary["master_seed"])
    n_train = int(summary["n_train"])
    n_cal = int(summary["n_calibration"])
    n_confirm = int(summary["n_confirmation"])
    for env in ENVIRONMENTS:
        x, y = sample(env, "nominal", stable_seed(master, "train", env), n_train)
        model = LogisticRegression(C=1.0, solver="liblinear", max_iter=2000, random_state=master)
        model.fit(x.reshape(-1, 1), y)
        actual_model = summary["model"][env]
        check(close(float(model.coef_[0, 0]), float(actual_model["coef"])), f"{env}: fitted coefficient regenerates")
        check(close(float(model.intercept_[0]), float(actual_model["intercept"])), f"{env}: fitted intercept regenerates")
        cal_x, cal_y = sample(env, "nominal", stable_seed(master, "calibration", env), n_cal)
        cal_scores = model.decision_function(cal_x.reshape(-1, 1))
        recorded_cal = read_rows(run / f"calibration_{env}.csv")
        check(len(recorded_cal) == n_cal, f"{env}: calibration length matches")
        scores_match = len(recorded_cal) == n_cal
        for index, row in enumerate(recorded_cal):
            scores_match &= close(float(row["score"]), float(cal_scores[index])) and int(row["label"]) == int(cal_y[index])
        check(scores_match, f"{env}: calibration scores regenerate from frozen model and stream")

        epsilon = math.sqrt(math.log(4 * len(THRESHOLDS) / DELTA) / (2 * n_cal))
        wrong = (cal_scores >= 0.0) != cal_y.astype(bool)
        threshold_rows = read_rows(run / f"calibration_thresholds_{env}.csv")
        nominal_pass, tv_pass = [], []
        check(len(threshold_rows) == len(THRESHOLDS), f"{env}: threshold grid is complete")
        for threshold, row in zip(THRESHOLDS, threshold_rows):
            accept = np.abs(cal_scores) >= threshold
            q = float(np.mean(accept & wrong))
            c = float(np.mean(accept))
            q_u, c_l = min(1.0, q + epsilon), max(0.0, c - epsilon)
            n_pass = c_l > 0.0 and q_u <= ALPHA * c_l
            t_pass = c_l > RHO and q_u + RHO <= ALPHA * c_l
            check(float(row["threshold"]) == threshold, f"{env}/{threshold}: threshold matches frozen grid")
            check(close(float(row["error_mass"]), q) and close(float(row["coverage"]), c), f"{env}/{threshold}: calibration aggregates recompute")
            check(close(float(row["q_upper"]), q_u) and close(float(row["c_lower"]), c_l), f"{env}/{threshold}: calibration bounds recompute")
            check(row["nominal_pass"] == str(n_pass) and row["tv_pass"] == str(t_pass), f"{env}/{threshold}: certificate decisions recompute")
            if n_pass:
                nominal_pass.append(threshold)
            if t_pass:
                tv_pass.append(threshold)
        selected = {"nominal": min(nominal_pass) if nominal_pass else None, "robust": min(tv_pass) if tv_pass else None}
        for method, threshold in selected.items():
            for condition in CONDITIONS:
                x_c, y_c = sample(env, condition, stable_seed(master, "confirmation", env, condition), n_confirm)
                scores_c = model.decision_function(x_c.reshape(-1, 1))
                path = run / f"confirmation_{env}_{method}_{condition}.csv"
                recorded = read_rows(path)
                check(len(recorded) == n_confirm, f"{env}/{method}/{condition}: confirmation length matches")
                regenerated = len(recorded) == n_confirm
                for index, row in enumerate(recorded):
                    regenerated &= close(float(row["score"]), float(scores_c[index])) and int(row["label"]) == int(y_c[index])
                check(regenerated, f"{env}/{method}/{condition}: scores regenerate from frozen model and stream")
                accepted = np.zeros(n_confirm, dtype=bool) if threshold is None else np.abs(scores_c) >= threshold
                errors = int(np.sum(accepted & ((scores_c >= 0.0) != y_c.astype(bool))))
                count = int(accepted.sum())
                actual = summary["confirmation"][f"{env}/{method}/{condition}"]
                check(actual["threshold"] == threshold, f"{env}/{method}/{condition}: selected threshold matches calibration")
                check(int(actual["accepted"]) == count and int(actual["errors"]) == errors, f"{env}/{method}/{condition}: accepted/error counts regenerate")
                check(close(float(actual["coverage"]), count / n_confirm), f"{env}/{method}/{condition}: coverage recomputes")
                check(actual["selective_risk"] == (errors / count if count else None), f"{env}/{method}/{condition}: selective risk recomputes")
                epsilon_conf = math.sqrt(math.log(4 * 6 / DELTA) / (2 * n_confirm))
                q_upper = min(1.0, errors / n_confirm + epsilon_conf)
                c_lower = max(0.0, count / n_confirm - epsilon_conf)
                risk_upper = min(1.0, q_upper / c_lower) if c_lower > 0 else None
                check(close(float(actual["epsilon"]), epsilon_conf), f"{env}/{method}/{condition}: confirmation radius recomputes")
                check(close(float(actual["error_mass_upper"]), q_upper), f"{env}/{method}/{condition}: error-mass bound recomputes")
                check(close(float(actual["coverage_lower"]), c_lower), f"{env}/{method}/{condition}: coverage bound recomputes")
                check(actual["selective_risk_upper_simultaneous"] == risk_upper or close(float(actual["selective_risk_upper_simultaneous"]), risk_upper), f"{env}/{method}/{condition}: selective-risk bound recomputes")
    inventory = json.loads((run / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, expected in inventory.items():
        check(sha256(run / rel) == expected, f"inventory hash matches: {rel}")
    return {
        "schema": "afb-selective-risk-learned-score-independent-audit-v1",
        "run_id": run.name,
        "auditor_sha256": sha256(Path(__file__).resolve()),
        "checks_passed": len(checks), "failures": failures, "checks": checks,
        "status": "PASS" if not failures else "FAIL",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.storage_root is not None and not run.is_relative_to(args.storage_root.resolve()):
        raise RuntimeError(f"run directory must be under --storage-root: {args.storage_root}")
    result = audit(run)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = args.output.resolve()
        if args.storage_root is not None and not output.is_relative_to(args.storage_root.resolve()):
            raise RuntimeError("audit output must be under --storage-root")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
