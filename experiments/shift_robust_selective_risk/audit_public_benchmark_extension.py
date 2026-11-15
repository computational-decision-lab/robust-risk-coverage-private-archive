#!/usr/bin/env python3
"""Independently refit and verify the public Covertype extension."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import fetch_covtype
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS = ("logistic", "hist_gradient_boosting")
THRESHOLDS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
RHOS = (0.0, 0.01, 0.05, 0.10)
STRESS_LAWS = ("Wilderness_Area_1", "LabelPrior70")
ALPHA, DELTA = 0.05, 0.05
N_CALIBRATION, N_CONFIRMATION = 100_000, 100_000
MASTER_SEED, TARGET_CLASS, LABEL_SHIFT_PRIOR = 20261121, 1, 0.70


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(*parts: object) -> int:
    payload = "\0".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def score_model(model, x: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)
    probabilities = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    return np.log(probabilities) - np.log1p(-probabilities)


def fit_models(x_train: np.ndarray, y_train: np.ndarray) -> dict[str, object]:
    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000,
                           class_weight=None, random_state=MASTER_SEED),
    )
    logistic.fit(x_train, y_train)
    histogram = HistGradientBoostingClassifier(
        learning_rate=0.1, max_iter=100, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=False,
        random_state=MASTER_SEED,
    )
    histogram.fit(x_train, y_train)
    return {"logistic": logistic, "hist_gradient_boosting": histogram}


def read_csv_gz(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def radius(family_size: int, n: int) -> float:
    return math.sqrt(math.log(family_size / DELTA) / (2.0 * n))


def close(a: float, b: float, tol: float = 5e-11) -> bool:
    return abs(a - b) <= tol


def draw_indices(
    evaluation_rows: np.ndarray,
    labels: np.ndarray,
    wilderness: np.ndarray,
    law: str,
    rho: float | None,
    n: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    nominal = np.arange(len(labels))
    if law == "Wilderness_Area_1":
        stress = np.flatnonzero(wilderness)
    elif law == "LabelPrior70":
        positive = np.flatnonzero(labels == 1)
        negative = np.flatnonzero(labels == 0)
    else:
        raise ValueError(law)
    if rho is None:
        shifted = np.ones(n, dtype=bool)
    else:
        shifted = rng.random(n) < rho
    positions = rng.choice(nominal, size=n, replace=True)
    if law == "Wilderness_Area_1":
        if rho is None:
            positions = rng.choice(stress, size=n, replace=True)
        else:
            positions[shifted] = rng.choice(stress, size=int(shifted.sum()), replace=True)
    else:
        if rho is None:
            label_draw = rng.random(n) < LABEL_SHIFT_PRIOR
            positions[label_draw] = rng.choice(positive, size=int(label_draw.sum()), replace=True)
            positions[~label_draw] = rng.choice(negative, size=int((~label_draw).sum()), replace=True)
        else:
            label_draw = rng.random(n) < LABEL_SHIFT_PRIOR
            positive_n = int(label_draw.sum())
            negative_n = n - positive_n
            stress_positions = np.empty(n, dtype=np.int64)
            stress_positions[label_draw] = rng.choice(positive, size=positive_n, replace=True)
            stress_positions[~label_draw] = rng.choice(negative, size=negative_n, replace=True)
            positions[shifted] = stress_positions[shifted]
    return positions, shifted.astype(np.int8)


def curve(scores: np.ndarray, labels: np.ndarray, eps: float) -> list[dict[str, object]]:
    wrong = (scores >= 0.0) != labels.astype(bool)
    result = []
    for threshold in THRESHOLDS:
        accepted = np.abs(scores) >= threshold
        count = int(accepted.sum())
        errors = int(np.sum(accepted & wrong))
        q, c = errors / len(labels), count / len(labels)
        q_u, c_l = min(1.0, q + eps), max(0.0, c - eps)
        result.append({
            "threshold": threshold,
            "n": len(labels),
            "accepted": count,
            "errors": errors,
            "error_mass": q,
            "coverage": c,
            "selective_risk": errors / count if count else None,
            "error_mass_upper": q_u,
            "coverage_lower": c_l,
            "selective_risk_upper": min(1.0, q_u / c_l) if c_l > 0 else None,
            "zero_acceptance": count == 0,
        })
    return result


def audit(run: Path, dataset_root: Path) -> dict:
    summary = json.loads((run / "study_summary.json").read_text(encoding="utf-8"))
    checks: list[str] = []
    failures: list[str] = []

    def check(ok: bool, message: str) -> None:
        (checks if ok else failures).append(message)

    runner_source = run / "source_snapshot" / "run_public_benchmark_extension.py"
    protocol_source = run / "source_snapshot" / "public_benchmark_extension_prereg_v1.md"
    auditor_source = run / "source_snapshot" / "audit_public_benchmark_extension.py"
    check(summary["scope_id"] == "shift-robust-selective-risk-v1", "scope id matches")
    check(summary["status"] == "preregistered_public_benchmark_extension_conditional_on_finite_pool", "interpretation boundary matches")
    check(summary["runner_sha256"] == sha256(runner_source), "runner snapshot hash matches")
    check(summary["protocol_sha256"] == sha256(protocol_source), "protocol snapshot hash matches")
    check(sha256(auditor_source) == sha256(Path(__file__).resolve()), "auditor source snapshot matches")
    check(summary["scikit_learn"] == sklearn.__version__, "scikit-learn version matches")

    data = fetch_covtype(data_home=str(dataset_root), download_if_missing=False, shuffle=False, as_frame=False)
    x = np.asarray(data.data, dtype=np.float32)
    y = (np.asarray(data.target) == TARGET_CLASS).astype(np.int8)
    names = list(data.feature_names)
    wilderness_full = x[:, names.index("Wilderness_Area_1")] > 0.5
    perm = np.random.default_rng(MASTER_SEED).permutation(len(y))
    train_rows = perm[: len(y) // 2]
    evaluation_rows = perm[len(y) // 2 :]
    split = np.load(run / "split_indices.npz")
    check(np.array_equal(split["training_source_rows"], train_rows), "training split regenerates")
    check(np.array_equal(split["evaluation_source_rows"], evaluation_rows), "evaluation split regenerates")
    check(not np.intersect1d(train_rows, evaluation_rows).size, "training and evaluation source rows are disjoint")
    x_train, y_train = x[train_rows], y[train_rows]
    x_eval, y_eval = x[evaluation_rows], y[evaluation_rows]
    w_eval = wilderness_full[evaluation_rows]
    models = fit_models(x_train, y_train)
    scores = {name: score_model(model, x_eval) for name, model in models.items()}

    cal_positions = np.random.default_rng(stable_seed(MASTER_SEED, "calibration-draw")).integers(
        0, len(y_eval), size=N_CALIBRATION
    )
    cal_rows = read_csv_gz(run / "calibration_draws.csv.gz")
    check(len(cal_rows) == N_CALIBRATION, "calibration draw count matches")
    cal_labels = y_eval[cal_positions]
    cal_epsilon = radius(2 * len(MODELS) * len(RHOS) * len(THRESHOLDS), N_CALIBRATION)
    cal_match = len(cal_rows) == N_CALIBRATION
    if cal_match:
        for i, row in enumerate(cal_rows):
            source_row = int(evaluation_rows[cal_positions[i]])
            cal_match &= int(row["draw"]) == i and int(row["source_row_index"]) == source_row
            cal_match &= int(row["label"]) == int(cal_labels[i])
            for model in MODELS:
                cal_match &= close(float(row[f"score_{model}"]), float(scores[model][cal_positions[i]]))
    check(cal_match, "calibration draw indices, labels, and refitted scores regenerate")

    thresholds_csv = read_csv_gz(run / "calibration_thresholds.csv.gz")
    expected_threshold_rows = len(MODELS) * len(RHOS) * len(THRESHOLDS)
    check(len(thresholds_csv) == expected_threshold_rows, "calibration grid family is complete")
    selected = {name: {} for name in MODELS}
    calibration_passes = True
    for model in MODELS:
        model_scores = scores[model][cal_positions]
        for rho in RHOS:
            pass_thresholds = []
            for threshold in THRESHOLDS:
                accepted = np.abs(model_scores) >= threshold
                wrong = (model_scores >= 0.0) != cal_labels.astype(bool)
                q = float(np.mean(accepted & wrong))
                c = float(np.mean(accepted))
                q_u, c_l = min(1.0, q + cal_epsilon), max(0.0, c - cal_epsilon)
                passed = c_l > rho and q_u + rho <= ALPHA * c_l
                row = next((r for r in thresholds_csv if r["model"] == model
                            and float(r["rho"]) == rho and float(r["threshold"]) == threshold), None)
                exists = row is not None
                calibration_passes &= exists
                if exists:
                    calibration_passes &= row["certificate_pass"] == str(passed)
                    calibration_passes &= close(float(row["error_mass"]), q)
                    calibration_passes &= close(float(row["coverage"]), c)
                    calibration_passes &= close(float(row["error_mass_upper"]), q_u)
                    calibration_passes &= close(float(row["coverage_lower"]), c_l)
                    calibration_passes &= close(float(row["calibration_epsilon"]), cal_epsilon)
                if passed:
                    pass_thresholds.append(threshold)
            selected[model][rho] = min(pass_thresholds) if pass_thresholds else None
    check(calibration_passes, "all calibration bounds, decisions, and thresholds recompute")
    for model in MODELS:
        for rho in RHOS:
            recorded = summary["selected_thresholds"][model][str(rho)]
            check(recorded == selected[model][rho], f"{model}/{rho}: selected threshold matches")

    conditions: list[dict[str, object]] = [{"name": "nominal", "law": "nominal", "rho": 0.0}]
    for law in STRESS_LAWS:
        for rho in RHOS[1:]:
            conditions.append({"name": f"{law}_rho_{rho:.2f}", "law": law, "rho": rho})
        conditions.append({"name": f"{law}_full_stress", "law": law, "rho": None})
    confirm_eps = radius(len(MODELS) * len(conditions) * len(THRESHOLDS) * 2, N_CONFIRMATION)
    confirmation_ok = len(summary["confirmation"]) == len(MODELS) * len(conditions)
    for condition in conditions:
        name = str(condition["name"])
        law = str(condition["law"])
        rho = condition["rho"]
        if law == "nominal":
            positions = np.random.default_rng(stable_seed(MASTER_SEED, "confirmation", "nominal")).integers(
                0, len(y_eval), size=N_CONFIRMATION
            )
            component = np.zeros(N_CONFIRMATION, dtype=np.int8)
        else:
            positions, component = draw_indices(
                evaluation_rows, y_eval, w_eval, law,
                None if rho is None else float(rho), N_CONFIRMATION,
                stable_seed(MASTER_SEED, "confirmation", name),
            )
        labels = y_eval[positions]
        record_rows = read_csv_gz(run / f"confirmation_{name}.csv.gz")
        cell_match = len(record_rows) == N_CONFIRMATION
        if cell_match:
            for i, row in enumerate(record_rows):
                cell_match &= int(row["draw"]) == i
                cell_match &= int(row["source_row_index"]) == int(evaluation_rows[positions[i]])
                cell_match &= int(row["label"]) == int(labels[i])
                cell_match &= int(row["shift_component"]) == int(component[i])
                for model in MODELS:
                    cell_match &= close(float(row[f"score_{model}"]), float(scores[model][positions[i]]))
        confirmation_ok &= cell_match
        for model in MODELS:
            key = f"{model}/{name}"
            actual = summary["confirmation"].get(key)
            confirmation_ok &= actual is not None
            selected_rho = 0.0 if law == "nominal" else (0.01 if rho is None else float(rho))
            selected_threshold = selected[model][selected_rho]
            if actual is None:
                continue
            confirmation_ok &= actual["selected_threshold"] == selected_threshold
            confirmation_ok &= int(actual["source_unique_rows"]) == len(np.unique(evaluation_rows[positions]))
            confirmation_ok &= int(actual["calibration_confirmation_source_row_overlap"]) == len(
                set(evaluation_rows[cal_positions]) & set(evaluation_rows[positions])
            )
            confirmation_ok &= close(float(actual["epsilon"]), confirm_eps)
            expected_curve = curve(scores[model][positions], labels, confirm_eps)
            actual_curve = actual["rows"]
            confirmation_ok &= len(expected_curve) == len(actual_curve) == len(THRESHOLDS)
            for expected, recorded in zip(expected_curve, actual_curve):
                for field in ("threshold", "n", "accepted", "errors", "zero_acceptance"):
                    confirmation_ok &= expected[field] == recorded[field]
                for field in ("error_mass", "coverage", "error_mass_upper", "coverage_lower"):
                    confirmation_ok &= close(float(expected[field]), float(recorded[field]))
                for field in ("selective_risk", "selective_risk_upper"):
                    if expected[field] is None:
                        confirmation_ok &= recorded[field] is None
                    else:
                        confirmation_ok &= close(float(expected[field]), float(recorded[field]))
    check(confirmation_ok, "all confirmation source draws, scores, curves, and bounds regenerate")

    expected_inventory = json.loads((run / "SHA256SUMS.json").read_text(encoding="utf-8"))
    inventory_ok = True
    for relative, expected_hash in expected_inventory.items():
        path = run / relative
        inventory_ok &= path.is_file() and sha256(path) == expected_hash
    check(inventory_ok, "all run inventory hashes match")
    dataset_files = [path for path in dataset_root.rglob("*") if path.is_file()]
    check(bool(dataset_files), "dataset source cache is present on persistent storage")
    for item in summary["dataset_files"]:
        path = dataset_root / item["path"]
        check(path.is_file() and sha256(path) == item["sha256"], f"dataset source hash matches: {item['path']}")

    return {
        "schema": "afb-selective-risk-public-benchmark-independent-audit-v1",
        "run_id": run.name,
        "auditor_sha256": sha256(Path(__file__).resolve()),
        "checks_passed": len(checks),
        "failures": failures,
        "checks": checks,
        "status": "PASS" if not failures else "FAIL",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    root = args.storage_root.resolve()
    if not run.is_relative_to(root) or not args.dataset_root.resolve().is_relative_to(root):
        raise RuntimeError("audit inputs must be under --storage-root")
    result = audit(run, args.dataset_root.resolve())
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        out = args.output.resolve()
        if not out.is_relative_to(root) or not os.access(root, os.W_OK):
            raise RuntimeError("audit output must be writable under --storage-root")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
