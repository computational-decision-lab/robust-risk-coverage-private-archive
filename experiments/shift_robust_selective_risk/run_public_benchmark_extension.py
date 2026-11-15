#!/usr/bin/env python3
"""Run the preregistered Covertype finite-pool selective-risk extension."""
from __future__ import annotations

import argparse
import csv
import gzip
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
from sklearn.datasets import fetch_covtype
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "public_benchmark_extension_prereg_v1.md"
SCOPE_ID = "shift-robust-selective-risk-v1"
MODELS = ("logistic", "hist_gradient_boosting")
THRESHOLDS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
RHOS = (0.0, 0.01, 0.05, 0.10)
STRESS_LAWS = ("Wilderness_Area_1", "LabelPrior70")
ALPHA = 0.05
DELTA = 0.05
N_CALIBRATION = 100_000
N_CONFIRMATION = 100_000
MASTER_SEED = 20261121
TARGET_CLASS = 1
LABEL_SHIFT_PRIOR = 0.70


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
        LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=1000,
            class_weight=None, random_state=MASTER_SEED,
        ),
    )
    logistic.fit(x_train, y_train)
    histogram = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=100,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=MASTER_SEED,
    )
    histogram.fit(x_train, y_train)
    return {"logistic": logistic, "hist_gradient_boosting": histogram}


def write_csv_gz(path: Path, rows, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="", encoding="utf-8", compresslevel=6) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def radius(family_size: int, sample_size: int) -> float:
    return float(np.sqrt(np.log(family_size / DELTA) / (2.0 * sample_size)))


def make_stress_draws(
    evaluation_source_rows: np.ndarray,
    labels: np.ndarray,
    wilderness_mask: np.ndarray,
    stress_law: str,
    rho: float | None,
    n: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_pool = len(labels)
    nominal_positions = np.arange(n_pool)
    if stress_law == "Wilderness_Area_1":
        stress_positions = np.flatnonzero(wilderness_mask)
    elif stress_law == "LabelPrior70":
        positive = np.flatnonzero(labels == 1)
        negative = np.flatnonzero(labels == 0)
    else:
        raise ValueError(stress_law)

    if rho is None:
        shifted = np.ones(n, dtype=bool)
    else:
        shifted = rng.random(n) < rho

    positions = rng.choice(nominal_positions, size=n, replace=True)
    if stress_law == "Wilderness_Area_1":
        if rho is None:
            positions = rng.choice(stress_positions, size=n, replace=True)
        else:
            n_shift = int(shifted.sum())
            positions[shifted] = rng.choice(stress_positions, size=n_shift, replace=True)
    else:
        if rho is None:
            shifted_labels = rng.random(n) < LABEL_SHIFT_PRIOR
            positions[shifted_labels] = rng.choice(positive, size=int(shifted_labels.sum()), replace=True)
            positions[~shifted_labels] = rng.choice(negative, size=int((~shifted_labels).sum()), replace=True)
        else:
            shifted_labels = rng.random(n) < LABEL_SHIFT_PRIOR
            n_positive = int(shifted_labels.sum())
            n_negative = n - n_positive
            stress_positions = np.empty(n, dtype=np.int64)
            stress_positions[shifted_labels] = rng.choice(positive, size=n_positive, replace=True)
            stress_positions[~shifted_labels] = rng.choice(negative, size=n_negative, replace=True)
            positions[shifted] = stress_positions[shifted]
    return positions, shifted.astype(np.int8)


def summarize_curve(scores: np.ndarray, labels: np.ndarray, eps: float) -> list[dict[str, object]]:
    errors = (scores >= 0.0) != labels.astype(bool)
    rows: list[dict[str, object]] = []
    for threshold in THRESHOLDS:
        accepted = np.abs(scores) >= threshold
        count = int(accepted.sum())
        error_count = int(np.sum(accepted & errors))
        q = error_count / len(labels)
        c = count / len(labels)
        q_u = min(1.0, q + eps)
        c_l = max(0.0, c - eps)
        rows.append({
            "threshold": threshold,
            "n": len(labels),
            "accepted": count,
            "errors": error_count,
            "error_mass": q,
            "coverage": c,
            "selective_risk": error_count / count if count else None,
            "error_mass_upper": q_u,
            "coverage_lower": c_l,
            "selective_risk_upper": min(1.0, q_u / c_l) if c_l > 0.0 else None,
            "zero_acceptance": count == 0,
        })
    return rows


def run(output: Path, storage_root: Path, dataset_root: Path) -> dict:
    started = datetime.now(timezone.utc)
    output = output.resolve()
    storage_root = storage_root.resolve()
    dataset_root = dataset_root.resolve()
    if not storage_root.is_dir() or not os.access(storage_root, os.W_OK):
        raise RuntimeError("Storage root must exist and be writable")
    if not output.is_relative_to(storage_root) or not dataset_root.is_relative_to(storage_root):
        raise RuntimeError("dataset and run outputs must be under --storage-root")
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    dataset_root.mkdir(parents=True, exist_ok=True)

    data = fetch_covtype(data_home=str(dataset_root), download_if_missing=False, shuffle=False, as_frame=False)
    x = np.asarray(data.data, dtype=np.float32)
    y = (np.asarray(data.target) == TARGET_CLASS).astype(np.int8)
    feature_names = list(data.feature_names)
    group_name = "Wilderness_Area_1"
    if group_name not in feature_names:
        raise RuntimeError(f"expected frozen feature {group_name} in Covertype schema")
    wilderness_mask_full = x[:, feature_names.index(group_name)] > 0.5

    split_rng = np.random.default_rng(MASTER_SEED)
    permutation = split_rng.permutation(len(y))
    train_rows = permutation[: len(y) // 2]
    evaluation_rows = permutation[len(y) // 2 :]
    x_train = x[train_rows]
    y_train = y[train_rows]
    x_evaluation = x[evaluation_rows]
    y_evaluation = y[evaluation_rows]
    wilderness_mask = wilderness_mask_full[evaluation_rows]
    if not np.any(wilderness_mask):
        raise RuntimeError("frozen wilderness stress pool is empty")
    if not np.any(y_evaluation == 1) or not np.any(y_evaluation == 0):
        raise RuntimeError("both frozen label-conditional pools must be non-empty")

    source_snapshot = output / "source_snapshot"
    source_snapshot.mkdir()
    for source in (Path(__file__).resolve(), PROTOCOL):
        shutil.copy2(source, source_snapshot / source.name)
    audit_source = HERE / "audit_public_benchmark_extension.py"
    if audit_source.is_file():
        shutil.copy2(audit_source, source_snapshot / audit_source.name)

    models = fit_models(x_train, y_train)
    evaluation_scores = {
        name: score_model(model, x_evaluation)
        for name, model in models.items()
    }
    calibration_positions = np.random.default_rng(stable_seed(MASTER_SEED, "calibration-draw")).integers(
        0, len(y_evaluation), size=N_CALIBRATION
    )
    cal_labels = y_evaluation[calibration_positions]
    cal_eps = radius(2 * len(MODELS) * len(RHOS) * len(THRESHOLDS), N_CALIBRATION)
    selected: dict[str, dict[float, float | None]] = {name: {} for name in MODELS}
    calibration_rows = []
    for i, position in enumerate(calibration_positions):
        row = {
            "draw": i,
            "source_row_index": int(evaluation_rows[position]),
            "label": int(cal_labels[i]),
        }
        for name in MODELS:
            row[f"score_{name}"] = float(evaluation_scores[name][position])
        calibration_rows.append(row)
    write_csv_gz(
        output / "calibration_draws.csv.gz",
        calibration_rows,
        ["draw", "source_row_index", "label", "score_logistic", "score_hist_gradient_boosting"],
    )
    calibration_curve_rows = []
    for name in MODELS:
        scores = evaluation_scores[name][calibration_positions]
        base_rows = summarize_curve(scores, cal_labels, cal_eps)
        for rho in RHOS:
            passing = []
            for row in base_rows:
                q_u = float(row["error_mass_upper"])
                c_l = float(row["coverage_lower"])
                passed = c_l > rho and q_u + rho <= ALPHA * c_l
                calibration_curve_rows.append({
                    "model": name, "rho": rho, **row,
                    "certificate_pass": passed,
                    "tv_slack": ALPHA * c_l - q_u - rho,
                    "calibration_epsilon": cal_eps,
                })
                if passed:
                    passing.append(float(row["threshold"]))
            selected[name][rho] = min(passing) if passing else None
    write_csv_gz(
        output / "calibration_thresholds.csv.gz",
        calibration_curve_rows,
        list(calibration_curve_rows[0]),
    )

    conditions: list[dict[str, object]] = [{"name": "nominal", "law": "nominal", "rho": 0.0}]
    for law in STRESS_LAWS:
        for rho in RHOS[1:]:
            conditions.append({"name": f"{law}_rho_{rho:.2f}", "law": law, "rho": rho})
        conditions.append({"name": f"{law}_full_stress", "law": law, "rho": None})
    family_cells = len(MODELS) * len(conditions) * len(THRESHOLDS) * 2
    confirm_eps = radius(family_cells, N_CONFIRMATION)
    curve_rows = []
    confirmation_summary: dict[str, object] = {}
    record_inventory = []
    for condition in conditions:
        condition_name = str(condition["name"])
        law = str(condition["law"])
        rho = condition["rho"]
        if law == "nominal":
            positions = np.random.default_rng(stable_seed(MASTER_SEED, "confirmation", "nominal")).integers(
                0, len(y_evaluation), size=N_CONFIRMATION
            )
            component = np.zeros(N_CONFIRMATION, dtype=np.int8)
        else:
            positions, component = make_stress_draws(
                evaluation_rows,
                y_evaluation,
                wilderness_mask,
                law,
                None if rho is None else float(rho),
                N_CONFIRMATION,
                stable_seed(MASTER_SEED, "confirmation", condition_name),
            )
        labels = y_evaluation[positions]
        record_rows = []
        for i, position in enumerate(positions):
            row = {
                "draw": i,
                "source_row_index": int(evaluation_rows[position]),
                "label": int(labels[i]),
                "shift_component": int(component[i]),
            }
            for name in MODELS:
                row[f"score_{name}"] = float(evaluation_scores[name][position])
            record_rows.append(row)
        record_name = f"confirmation_{condition_name}.csv.gz"
        write_csv_gz(
            output / record_name,
            record_rows,
            ["draw", "source_row_index", "label", "shift_component", "score_logistic", "score_hist_gradient_boosting"],
        )
        record_inventory.append({"file": record_name, "sha256": sha256(output / record_name)})
        for name in MODELS:
            scores = evaluation_scores[name][positions]
            rows = summarize_curve(scores, labels, confirm_eps)
            if law == "nominal":
                selected_threshold = selected[name][0.0]
            elif rho is None:
                # The full stress law is an out-of-envelope diagnostic.  Keep
                # the primary 1% certified threshold fixed for this comparison.
                selected_threshold = selected[name][0.01]
            else:
                selected_threshold = selected[name][float(rho)]
            key = f"{name}/{condition_name}"
            confirmation_summary[key] = {
                "model": name,
                "condition": condition_name,
                "stress_law": law,
                "rho": rho,
                "selected_threshold": selected_threshold,
                "n": N_CONFIRMATION,
                "epsilon": confirm_eps,
                "source_unique_rows": int(len(np.unique(evaluation_rows[positions]))),
                "calibration_confirmation_source_row_overlap": int(
                    len(set(evaluation_rows[calibration_positions]) & set(evaluation_rows[positions]))
                ),
                "rows": rows,
            }
            for row in rows:
                curve_rows.append({
                    "model": name,
                    "condition": condition_name,
                    "stress_law": law,
                    "rho": "" if rho is None else rho,
                    "selected_threshold": "" if selected_threshold is None else selected_threshold,
                    **row,
                })
    write_csv_gz(
        output / "confirmation_risk_coverage_curves.csv.gz",
        curve_rows,
        list(curve_rows[0]),
    )

    np.savez_compressed(
        output / "split_indices.npz",
        training_source_rows=train_rows.astype(np.int32),
        evaluation_source_rows=evaluation_rows.astype(np.int32),
    )
    data_files = [
        {"path": str(path.relative_to(dataset_root)), "sha256": sha256(path), "size": path.stat().st_size}
        for path in sorted(dataset_root.rglob("*"))
        if path.is_file()
    ]
    payload = {
        "schema": "afb-selective-risk-public-benchmark-v1",
        "scope_id": SCOPE_ID,
        "status": "preregistered_public_benchmark_extension_conditional_on_finite_pool",
        "dataset": "UCI Covertype",
        "dataset_source": "https://archive.ics.uci.edu/dataset/31/covertype",
        "dataset_files": data_files,
        "dataset_sha256_inventory": sha256(output / "split_indices.npz"),
        "n_rows": int(len(y)),
        "n_features": int(x.shape[1]),
        "feature_names": feature_names,
        "target_class": TARGET_CLASS,
        "target_prevalence_full": float(np.mean(y)),
        "training_rows": int(len(train_rows)),
        "evaluation_pool_rows": int(len(evaluation_rows)),
        "evaluation_pool_target_prevalence": float(np.mean(y_evaluation)),
        "evaluation_pool_wilderness_area_1_rows": int(wilderness_mask.sum()),
        "evaluation_pool_wilderness_area_1_target_prevalence": float(np.mean(y_evaluation[wilderness_mask])),
        "calibration_n": N_CALIBRATION,
        "confirmation_n_per_condition": N_CONFIRMATION,
        "models": MODELS,
        "model_parameters": {
            "logistic": "StandardScaler + LogisticRegression(C=1,solver=lbfgs,max_iter=1000,class_weight=None)",
            "hist_gradient_boosting": "HistGradientBoostingClassifier(learning_rate=0.1,max_iter=100,max_leaf_nodes=31,l2_regularization=1.0,early_stopping=False)",
            "score": "logit of predict_proba(class=1), probability clipped to [1e-12,1-1e-12]",
        },
        "thresholds": THRESHOLDS,
        "rhos": RHOS,
        "stress_laws": STRESS_LAWS,
        "alpha": ALPHA,
        "delta": DELTA,
        "calibration_family_size": 2 * len(MODELS) * len(RHOS) * len(THRESHOLDS),
        "confirmation_family_size": family_cells,
        "calibration_epsilon": cal_eps,
        "confirmation_epsilon": confirm_eps,
        "selected_thresholds": selected,
        "confirmation": confirmation_summary,
        "record_inventory": record_inventory,
        "master_seed": MASTER_SEED,
        "runner_sha256": sha256(Path(__file__).resolve()),
        "protocol_sha256": sha256(PROTOCOL),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "python": sys.version,
        "platform": platform.platform(),
        "started_at_utc": started.isoformat(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "interpretation": "All inferential statements are conditional on the frozen finite evaluation pool and the declared with-replacement sampling protocol; spatial superpopulation generalization is not claimed.",
    }
    (output / "study_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    inventory = {
        str(path.relative_to(output)): sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "SHA256SUMS.json"
    }
    (output / "SHA256SUMS.json").write_text(
        json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    args = parser.parse_args()
    summary = run(args.output, args.storage_root, args.dataset_root)
    print(json.dumps({"status": "PASS", "run_id": args.output.name,
                      "n_rows": summary["n_rows"],
                      "selected_thresholds": summary["selected_thresholds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
