#!/usr/bin/env python3
"""Run the exploratory fitted-score selective-risk extension."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
SCOPE_ID = "shift-robust-selective-risk-v1"
PROTOCOL = HERE / "learned_score_extension_prereg_v1.md"
THRESHOLDS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
ALPHA = 0.05
RHO = 0.01
DELTA = 0.05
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
    elif environment == "ImbalancedMargin-v1":
        y = rng.binomial(1, 0.68 if stress else 0.50, n).astype(np.int8)
        x = np.where(y == 1, 1.0, -1.0) + rng.normal(0.0, 1.15 if stress else 0.75, n)
    else:
        raise ValueError(environment)
    return x.astype(float), y


def sample(environment: str, condition: str, seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if condition in {"nominal", "stress"}:
        return sample_base(environment, condition == "stress", rng, n)
    if condition == "bounded_shift":
        nominal_x, nominal_y = sample_base(environment, False, rng, n)
        stress_x, stress_y = sample_base(environment, True, rng, n)
        use_shift = rng.random(n) < RHO
        return np.where(use_shift, stress_x, nominal_x), np.where(use_shift, stress_y, nominal_y)
    raise ValueError(condition)


def curve(scores: np.ndarray, labels: np.ndarray) -> list[dict[str, object]]:
    wrong = (scores >= 0.0) != labels.astype(bool)
    rows: list[dict[str, object]] = []
    for threshold in THRESHOLDS:
        accepted = np.abs(scores) >= threshold
        accepted_n = int(accepted.sum())
        errors = int(np.sum(accepted & wrong))
        rows.append({
            "threshold": float(threshold), "n": int(labels.size),
            "accepted": accepted_n, "errors": errors,
            "error_mass": errors / labels.size, "coverage": accepted_n / labels.size,
            "selective_risk": errors / accepted_n if accepted_n else None,
        })
    return rows


def bound_rows(scores: np.ndarray, labels: np.ndarray) -> list[dict[str, object]]:
    eps = float(np.sqrt(np.log(4.0 * len(THRESHOLDS) / DELTA) / (2.0 * labels.size)))
    rows: list[dict[str, object]] = []
    for row in curve(scores, labels):
        q_u = min(1.0, float(row["error_mass"]) + eps)
        c_l = max(0.0, float(row["coverage"]) - eps)
        ratio = (q_u + RHO) / (c_l - RHO) if c_l > RHO else None
        row = dict(row)
        row.update({
            "epsilon": eps, "q_upper": q_u, "c_lower": c_l,
            "nominal_pass": bool(c_l > 0.0 and q_u <= ALPHA * c_l),
            "tv_slack": ALPHA * c_l - q_u - RHO,
            "tv_pass": bool(c_l > RHO and q_u + RHO <= ALPHA * c_l),
            "ratio_tv_upper": ratio,
            "ratio_tv_pass": bool(ratio is not None and ratio <= ALPHA),
        })
        rows.append(row)
    return rows


def select(rows: list[dict[str, object]], field: str) -> float | None:
    return next((float(row["threshold"]) for row in rows if row[field]), None)


def summarize(scores: np.ndarray, labels: np.ndarray, threshold: float | None, family_cells: int = 6) -> dict[str, object]:
    eps = float(np.sqrt(np.log(4.0 * family_cells / DELTA) / (2.0 * labels.size)))
    wrong = (scores >= 0.0) != labels.astype(bool)
    accepted = np.zeros(labels.size, dtype=bool) if threshold is None else np.abs(scores) >= threshold
    count = int(accepted.sum())
    errors = int(np.sum(accepted & wrong))
    q = errors / labels.size
    c = count / labels.size
    c_l = max(0.0, c - eps)
    q_u = min(1.0, q + eps)
    return {
        "n": int(labels.size), "threshold": threshold, "accepted": count, "errors": errors,
        "error_mass": q, "coverage": c, "selective_risk": errors / count if count else None,
        "epsilon": eps, "error_mass_upper": q_u, "coverage_lower": c_l,
        "selective_risk_upper_simultaneous": min(1.0, q_u / c_l) if c_l > 0 else None,
        "zero_acceptance": count == 0,
    }


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output: Path, storage_root: Path, n_train: int, n_calibration: int, n_confirmation: int, master_seed: int) -> None:
    started = datetime.now(timezone.utc)
    output = output.resolve()
    storage_root = storage_root.resolve()
    if not storage_root.is_dir() or not os.access(storage_root, os.W_OK):
        raise RuntimeError("Storage root must exist and be writable")
    if not output.is_relative_to(storage_root):
        raise RuntimeError(f"all experiment outputs must be under --storage-root: {storage_root}")
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    source_snapshot = output / "source_snapshot"
    source_snapshot.mkdir()
    shutil.copy2(Path(__file__).resolve(), source_snapshot / Path(__file__).name)
    shutil.copy2(PROTOCOL, source_snapshot / PROTOCOL.name)
    audit_source = HERE / "audit_learned_score_extension.py"
    if audit_source.is_file():
        shutil.copy2(audit_source, source_snapshot / audit_source.name)
    calibration: dict[str, list[dict[str, object]]] = {}
    confirmation: dict[str, dict[str, object]] = {}
    model_info: dict[str, dict[str, object]] = {}
    for environment in ENVIRONMENTS:
        train_x, train_y = sample(environment, "nominal", stable_seed(master_seed, "train", environment), n_train)
        cal_x, cal_y = sample(environment, "nominal", stable_seed(master_seed, "calibration", environment), n_calibration)
        model = LogisticRegression(C=1.0, solver="liblinear", max_iter=2000, random_state=master_seed)
        model.fit(train_x.reshape(-1, 1), train_y)
        cal_scores = model.decision_function(cal_x.reshape(-1, 1)).astype(float)
        cal_rows = bound_rows(cal_scores, cal_y)
        calibration[environment] = cal_rows
        write_rows(output / f"calibration_{environment}.csv", [{"score": float(s), "label": int(y)} for s, y in zip(cal_scores, cal_y)])
        write_rows(output / f"calibration_thresholds_{environment}.csv", cal_rows)
        model_info[environment] = {
            "coef": float(model.coef_[0, 0]), "intercept": float(model.intercept_[0]),
            "classifier": "LogisticRegression(C=1, solver=liblinear, max_iter=2000)",
            "random_state": master_seed,
        }
        thresholds = {"nominal": select(cal_rows, "nominal_pass"), "robust": select(cal_rows, "tv_pass")}
        for method, threshold in thresholds.items():
            for condition in CONDITIONS:
                x, y = sample(environment, condition, stable_seed(master_seed, "confirmation", environment, condition), n_confirmation)
                scores = model.decision_function(x.reshape(-1, 1)).astype(float)
                summary = summarize(scores, y, threshold)
                summary.update({"environment": environment, "method": method, "condition": condition})
                confirmation[f"{environment}/{method}/{condition}"] = summary
                write_rows(output / f"confirmation_{environment}_{method}_{condition}.csv", [{"score": float(s), "label": int(label)} for s, label in zip(scores, y)])
    payload = {
        "schema": "afb-shift-robust-selective-risk-learned-score-v1",
        "scope_id": SCOPE_ID, "extension_status": "exploratory_fitted_score",
        "master_seed": master_seed, "n_train": n_train, "n_calibration": n_calibration,
        "n_confirmation": n_confirmation, "thresholds": list(THRESHOLDS),
        "alpha": ALPHA, "rho": RHO, "delta": DELTA, "calibration": calibration,
        "confirmation": confirmation, "model": model_info,
        "runner_sha256": sha256(Path(__file__).resolve()),
        "protocol_sha256": sha256(PROTOCOL),
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
        "scikit_learn": sklearn.__version__, "started_at_utc": started.isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "study_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    inventory = {str(path.relative_to(output)): sha256(path) for path in sorted(output.iterdir()) if path.is_file()}
    inventory.update({str(path.relative_to(output)): sha256(path) for path in sorted(source_snapshot.iterdir()) if path.is_file()})
    (output / "SHA256SUMS.json").write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--n-train", type=int, default=100_000)
    parser.add_argument("--n-calibration", type=int, default=100_000)
    parser.add_argument("--n-confirmation", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20261120)
    args = parser.parse_args()
    run(args.output, args.storage_root, args.n_train, args.n_calibration, args.n_confirmation, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
