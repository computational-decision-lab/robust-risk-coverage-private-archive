#!/usr/bin/env python3
"""Run the preregistered UCI Adult selective-risk extension."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SCOPE_ID = "shift-robust-selective-risk-v1"
ADULT_PREREG = "adult_extension_prereg_v5_amendment.md"
THRESHOLDS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
ALPHA = 0.05
RHO = 0.01
DELTA = 0.05
EXPECTED_HASHES = {
    "adult.data": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
    "adult.test": "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05",
}
NAMES = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]
NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CATEGORICAL = [
    "workclass", "education", "marital_status", "occupation", "relationship", "native_country"
]
FEATURES = NUMERIC + CATEGORICAL


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset(path: Path, test: bool) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        header=None,
        names=NAMES,
        skipinitialspace=True,
        comment="|",
        na_values="?",
        skip_blank_lines=True,
    )
    for column in CATEGORICAL + ["sex", "race"]:
        # SimpleImputer expects np.nan rather than pandas' nullable pd.NA.
        frame[column] = (
            frame[column].astype("string").str.strip()
            .astype(object).where(frame[column].notna(), np.nan)
        )
    labels = frame["income"].astype("string").str.strip()
    if test:
        labels = labels.str.rstrip(".")
    observed_labels = set(labels.dropna().unique())
    if observed_labels != {"<=50K", ">50K"} or labels.isna().any():
        raise ValueError(f"Unexpected Adult income labels: {sorted(observed_labels)}")
    frame["target"] = (labels == ">50K").astype(np.int8)
    if not frame["target"].isin([0, 1]).all():
        raise ValueError("Unexpected Adult income labels")
    return frame


def fit_pipeline() -> Pipeline:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(C=1.0, solver="liblinear", max_iter=2000, random_state=20261109)),
    ])


def bound_table(scores: np.ndarray, labels: np.ndarray) -> list[dict]:
    n = int(labels.size)
    eps = math.sqrt(math.log(4.0 * len(THRESHOLDS) / DELTA) / (2.0 * n))
    prediction = scores >= 0.0
    wrong = prediction != labels.astype(bool)
    rows = []
    for threshold in THRESHOLDS:
        accepted = np.abs(scores) >= threshold
        errors = int(np.sum(accepted & wrong))
        count = int(np.sum(accepted))
        q_hat = errors / n
        c_hat = count / n
        q_upper = min(1.0, q_hat + eps)
        c_lower = max(0.0, c_hat - eps)
        ratio = (q_upper + RHO) / (c_lower - RHO) if c_lower > RHO else None
        rows.append({
            "threshold": float(threshold),
            "n": n,
            "accepted": count,
            "errors": errors,
            "error_mass": q_hat,
            "coverage": c_hat,
            "selective_risk": errors / count if count else None,
            "q_upper": q_upper,
            "c_lower": c_lower,
            "nominal_pass": c_lower > 0.0 and q_upper <= ALPHA * c_lower,
            "tv_slack": ALPHA * c_lower - q_upper - RHO,
            "tv_pass": c_lower > RHO and q_upper + RHO <= ALPHA * c_lower,
            "ratio_tv_upper": ratio,
            "ratio_tv_pass": ratio is not None and ratio <= ALPHA,
        })
    return rows


def select(rows: list[dict], field: str) -> float | None:
    return next((row["threshold"] for row in rows if row[field]), None)


def summarize(scores: np.ndarray, labels: np.ndarray, threshold: float | None, epsilon: float) -> dict:
    n = int(labels.size)
    prediction = scores >= 0.0
    wrong = prediction != labels.astype(bool)
    accepted = np.abs(scores) >= threshold if threshold is not None else np.zeros(n, dtype=bool)
    accepted_n = int(accepted.sum())
    errors = int(np.sum(accepted & wrong))
    return {
        "n": n,
        "threshold": threshold,
        "accepted": accepted_n,
        "errors": errors,
        "error_mass": errors / n if n else None,
        "coverage": accepted_n / n if n else None,
        "selective_risk": errors / accepted_n if accepted_n else None,
        "error_mass_lower": max(0.0, errors / n - epsilon) if n else None,
        "error_mass_upper": min(1.0, errors / n + epsilon) if n else None,
        "coverage_lower": max(0.0, accepted_n / n - epsilon) if n else None,
        "coverage_upper": min(1.0, accepted_n / n + epsilon) if n else None,
        "selective_risk_upper_simultaneous": (
            min(1.0, (errors / n + epsilon) / (accepted_n / n - epsilon))
            if n and accepted_n / n > epsilon else None
        ),
        "unconditional_error_rate": float(np.mean(wrong)) if n else None,
        "zero_acceptance": accepted_n == 0,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output: Path, data_dir: Path, storage_root: Path) -> dict:
    started_at = datetime.now(timezone.utc)
    output = output.resolve()
    data_dir = data_dir.resolve()
    storage_root = storage_root.resolve()
    if not storage_root.is_dir() or not os.access(storage_root, os.W_OK):
        raise RuntimeError("Storage root must exist and be writable")
    if not storage_root.exists() or not os.access(storage_root, os.W_OK):
        raise RuntimeError("Storage root must exist and be writable")
    if not output.is_relative_to(storage_root):
        raise RuntimeError("All generated experiment artifacts must be under --storage-root")
    if not data_dir.is_relative_to(storage_root):
        raise RuntimeError("The source dataset must be under --storage-root")
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Refusing to overwrite a non-empty attempt: {output}")
    output.mkdir(parents=True, exist_ok=True)

    raw = {name: data_dir / name for name in EXPECTED_HASHES}
    actual_hashes = {name: sha256(path) for name, path in raw.items()}
    if actual_hashes != EXPECTED_HASHES:
        raise RuntimeError(f"UCI source-file hash mismatch: {actual_hashes}")

    train_frame = load_dataset(raw["adult.data"], test=False)
    test_frame = load_dataset(raw["adult.test"], test=True)
    train_perm = np.random.default_rng(20261109).permutation(len(train_frame))
    n_fit = int(0.8 * len(train_perm))
    fit_ids, cal_ids = train_perm[:n_fit], train_perm[n_fit:]
    train = train_frame.iloc[fit_ids]
    cal = train_frame.iloc[cal_ids]

    model = fit_pipeline()
    model.fit(train[FEATURES], train["target"])
    cal_scores = model.decision_function(cal[FEATURES]).astype(float)
    cal_labels = cal["target"].to_numpy(dtype=np.int8)
    calibration = bound_table(cal_scores, cal_labels)
    nominal_threshold = select(calibration, "nominal_pass")
    robust_threshold = select(calibration, "tv_pass")

    test_perm = np.random.default_rng(20261110).permutation(len(test_frame))
    midpoint = len(test_perm) // 2
    nominal_frame = test_frame.iloc[test_perm[:midpoint]]
    stress_frame = test_frame.iloc[test_perm[midpoint:]]
    stress_frame = stress_frame.loc[stress_frame["sex"] == "Female"]
    if stress_frame.empty:
        raise RuntimeError("No female rows in held-out stress pool")

    pools = {
        "nominal": nominal_frame,
        "stress_female": stress_frame,
    }
    pool_scores = {
        name: model.decision_function(frame[FEATURES]).astype(float)
        for name, frame in pools.items()
    }
    pool_labels = {
        name: frame["target"].to_numpy(dtype=np.int8)
        for name, frame in pools.items()
    }
    mix_rng = np.random.default_rng(20261111)
    mix_n = len(nominal_frame)
    contamination = mix_rng.random(mix_n) < RHO
    nominal_ix = mix_rng.integers(0, len(nominal_frame), size=mix_n)
    stress_ix = mix_rng.integers(0, len(stress_frame), size=mix_n)
    mix_scores = np.where(contamination, pool_scores["stress_female"][stress_ix], pool_scores["nominal"][nominal_ix])
    mix_labels = np.where(contamination, pool_labels["stress_female"][stress_ix], pool_labels["nominal"][nominal_ix])
    pools["bounded_mixture_empirical_pool"] = None
    pool_scores["bounded_mixture_empirical_pool"] = mix_scores
    pool_labels["bounded_mixture_empirical_pool"] = mix_labels

    methods = {"nominal": nominal_threshold, "robust": robust_threshold}
    confirmation = {}
    eval_rows = []
    family_cells = len(methods) * len(pool_scores)
    for method, threshold in methods.items():
        for condition in ("nominal", "stress_female", "bounded_mixture_empirical_pool"):
            n = int(pool_labels[condition].size)
            epsilon = math.sqrt(math.log(4.0 * family_cells / DELTA) / (2.0 * n))
            result = summarize(pool_scores[condition], pool_labels[condition], threshold, epsilon)
            confirmation[f"{method}/{condition}"] = result
            eval_rows.append({"method": method, "condition": condition, "epsilon": epsilon, **result})
    write_csv(output / "calibration_thresholds.csv", calibration)
    write_csv(output / "confirmation_summary.csv", eval_rows)
    cal_records = [
        {"row_id": int(row_id), "score": float(score), "label": int(label)}
        for row_id, score, label in zip(cal_ids, cal_scores, cal_labels)
    ]
    write_csv(output / "calibration_scores.csv", cal_records)
    test_records = []
    for condition in ("nominal", "stress_female"):
        frame = pools[condition]
        scores = pool_scores[condition]
        labels = pool_labels[condition]
        for row_id, score, label in zip(frame.index, scores, labels):
            test_records.append({
                "condition": condition,
                "source_row_id": int(row_id),
                "score": float(score),
                "label": int(label),
            })
    write_csv(output / "heldout_scores.csv", test_records)
    mixture_records = []
    for index in range(mix_n):
        if contamination[index]:
            source = stress_frame.index[int(stress_ix[index])]
            component = "stress_female"
        else:
            source = nominal_frame.index[int(nominal_ix[index])]
            component = "nominal"
        mixture_records.append({
            "mixture_row_id": index,
            "component": component,
            "source_row_id": int(source),
            "score": float(mix_scores[index]),
            "label": int(mix_labels[index]),
        })
    write_csv(output / "mixture_scores.csv", mixture_records)
    joblib.dump(model, output / "adult_logistic_pipeline.joblib")

    summary = {
        "schema": "afb-selective-risk-adult-extension-v2",
        "scope_id": SCOPE_ID,
        "extension_status": "exploratory_public_benchmark",
        "dataset": {
            "name": "UCI Adult",
            "doi": "10.24432/C5XW20",
            "urls": {
                "adult.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
                "adult.test": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test",
            },
            "sha256": actual_hashes,
            "byte_size": {name: path.stat().st_size for name, path in raw.items()},
            "retrieved_at_utc": None,
            "retrieval_time_status": "not recorded at source acquisition",
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "rows": {"adult.data": len(train_frame), "adult.test": len(test_frame)},
        },
        "model": {
            "classifier": "LogisticRegression(C=1, solver=liblinear, max_iter=2000)",
            "random_state": 20261109,
            "features": FEATURES,
            "excluded_features": ["sex", "race", "fnlwgt"],
            "training_rows": len(train),
            "calibration_rows": len(cal),
        },
        "protocol": {
            "thresholds": list(THRESHOLDS),
            "alpha": ALPHA,
            "rho": RHO,
            "delta": DELTA,
            "training_split_seed": 20261109,
            "test_pool_split_seed": 20261110,
            "mixture_seed": 20261111,
            "nominal_confirmation_rows": len(nominal_frame),
            "stress_pool_rows": len(test_frame) - midpoint,
            "stress_female_rows": len(stress_frame),
            "stress_tv_bound_claimed": False,
            "mixture_is_empirical_pool_diagnostic": True,
            "confirmation_simultaneous_family_cells": family_cells,
            "confirmation_bound": "two-sided Hoeffding intervals for accepted-error mass and coverage; ratio upper bound; conditional on declared row-sampling model",
        },
        "calibration": {
            "nominal_threshold": nominal_threshold,
            "robust_threshold": robust_threshold,
            "threshold_grid": calibration,
        },
        "confirmation": confirmation,
        "source_sha256": sha256(Path(__file__).resolve()),
    }
    (output / "study_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    run_receipt = {
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "runner_sha256": sha256(Path(__file__).resolve()),
        "preregistration_sha256": sha256(Path(__file__).with_name(ADULT_PREREG)),
        "raw_dataset_sha256": actual_hashes,
        "output": str(output),
    }
    (output / "execution_receipt.json").write_text(json.dumps(run_receipt, indent=2, sort_keys=True) + "\n")
    expected = [
        p for p in sorted(output.iterdir())
        if p.is_file() and p.name not in {"SHA256SUMS.json", "result_audit.json"}
    ]
    checks = []
    failures = []
    check = lambda cond, msg: (checks if cond else failures).append(msg)
    check(len(fit_ids) + len(cal_ids) == len(train_frame), "training/calibration partition complete")
    check(set(fit_ids).isdisjoint(set(cal_ids)), "training and calibration rows are disjoint")
    check(set(nominal_frame.index).isdisjoint(set(stress_frame.index)), "nominal and stress source rows are disjoint")
    check(sha256(raw["adult.data"]) == EXPECTED_HASHES["adult.data"], "adult.data source hash matches frozen UCI file")
    check(sha256(raw["adult.test"]) == EXPECTED_HASHES["adult.test"], "adult.test source hash matches frozen UCI file")
    check(all(r["nominal_pass"] == (r["c_lower"] > 0 and r["q_upper"] <= ALPHA * r["c_lower"]) for r in calibration), "nominal certificate arithmetic recomputes")
    check(all(r["tv_pass"] == (r["c_lower"] > RHO and r["q_upper"] + RHO <= ALPHA * r["c_lower"]) for r in calibration), "TV certificate arithmetic recomputes")
    for key, result in confirmation.items():
        check(result["error_mass"] is None or abs(result["error_mass"] - result["errors"] / result["n"]) < 1e-12, f"{key}: error mass recomputes")
        check(result["coverage"] is None or abs(result["coverage"] - result["accepted"] / result["n"]) < 1e-12, f"{key}: coverage recomputes")
        expected_risk = result["errors"] / result["accepted"] if result["accepted"] else None
        check(result["selective_risk"] == expected_risk, f"{key}: selective risk recomputes")
    audit = {
        "schema": "afb-selective-risk-adult-extension-audit-v1",
        "status": "PASS" if not failures else "FAIL",
        "checks_passed": len(checks),
        "failures": failures,
        "checks": checks,
        "files": {p.name: {"sha256": sha256(p), "size": p.stat().st_size} for p in expected},
    }
    (output / "result_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    if failures:
        raise RuntimeError(f"Adult extension audit failed; outputs retained at {output}")
    all_files = [p for p in sorted(output.iterdir()) if p.is_file() and p.name != "SHA256SUMS.json"]
    (output / "SHA256SUMS.json").write_text(json.dumps({
        "run_id": output.name,
        "files": [{"file": p.name, "size": p.stat().st_size, "sha256": sha256(p)} for p in all_files],
    }, indent=2, sort_keys=True) + "\n")
    return {"status": audit["status"], "checks_passed": audit["checks_passed"], "summary": summary}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    storage_root = args.storage_root.resolve()
    data_dir = (args.data_dir or storage_root / "datasets/selective-risk/adult-uci-v1/raw").resolve()
    output = (args.output or storage_root / "artifacts/research-upgrade/shift-robust-selective-risk-v1/exploratory-adult-20261109-v5").resolve()
    try:
        result = run(output, data_dir, storage_root)
    except Exception as exc:
        if storage_root.is_dir() and os.access(storage_root, os.W_OK) and output.is_relative_to(storage_root):
            output.mkdir(parents=True, exist_ok=True)
            (output / "failure_receipt.json").write_text(json.dumps({
                "status": "FAILED",
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                "exception_type": type(exc).__name__,
                "exception": str(exc),
                "runner_sha256": sha256(Path(__file__).resolve()),
                "preregistration_sha256": sha256(Path(__file__).with_name(ADULT_PREREG)),
                "output": str(output),
            }, indent=2, sort_keys=True) + "\n")
        raise
    print(json.dumps({"status": result["status"], "checks_passed": result["checks_passed"], "output": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
