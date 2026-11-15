#!/usr/bin/env python3
"""Independently recompute the UCI Adult exploratory extension outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPECTED = {
    "adult.data": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
    "adult.test": "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05",
}
THRESHOLDS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
ALPHA = 0.05
RHO = 0.01
DELTA = 0.05


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(a: float | None, b: float | None, tol: float = 1e-12) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= tol


def audit(run: Path, storage_root: Path) -> dict:
    raw_root = storage_root / "datasets/selective-risk/adult-uci-v1/raw"
    summary = json.loads((run / "study_summary.json").read_text())
    failures: list[str] = []
    checks: list[str] = []

    def check(condition: bool, message: str) -> None:
        (checks if condition else failures).append(message)

    check(summary.get("scope_id") == "shift-robust-selective-risk-v1", "scope is fixed selective-risk study")
    check(summary.get("extension_status") == "exploratory_public_benchmark", "extension is explicitly exploratory")
    check(summary.get("schema") == "afb-selective-risk-adult-extension-v2", "runner emitted v2 result schema")
    check(summary["dataset"].get("sha256") == EXPECTED, "raw UCI hashes match expected source hashes")
    check(summary["dataset"].get("retrieved_at_utc") is None, "unknown acquisition time was not invented")
    check(all((raw_root / name).stat().st_size == summary["dataset"]["byte_size"][name] for name in EXPECTED), "raw byte sizes match receipt")
    check(all(sha256(raw_root / name) == EXPECTED[name] for name in EXPECTED), "raw data files verify by SHA-256")

    prereg_hash = sha256(HERE / "adult_extension_prereg_v5_amendment.md")
    runner_hash = sha256(HERE / "run_adult_extension.py")
    receipt = json.loads((run / "execution_receipt.json").read_text())
    check(receipt["preregistration_sha256"] == prereg_hash, "receipt binds v3 protocol amendment")
    check(receipt["runner_sha256"] == runner_hash == summary["source_sha256"], "receipt and summary bind current runner")

    cal = read_csv(run / "calibration_scores.csv")
    scores = np.asarray([float(row["score"]) for row in cal])
    labels = np.asarray([int(row["label"]) for row in cal], dtype=bool)
    check(len(cal) == summary["model"]["calibration_rows"], "calibration row count matches summary")
    cal_eps = math.sqrt(math.log(4 * len(THRESHOLDS) / DELTA) / (2 * len(cal)))
    rows = {float(row["threshold"]): row for row in read_csv(run / "calibration_thresholds.csv")}
    passing_nominal = []
    passing_tv = []
    for threshold in THRESHOLDS:
        accepted = np.abs(scores) >= threshold
        wrong = (scores >= 0) != labels
        q = float(np.mean(accepted & wrong))
        c = float(np.mean(accepted))
        q_u = min(1.0, q + cal_eps)
        c_l = max(0.0, c - cal_eps)
        row = rows[threshold]
        check(close(float(row["error_mass"]), q), f"calibration {threshold:g}: error mass recomputes")
        check(close(float(row["coverage"]), c), f"calibration {threshold:g}: coverage recomputes")
        check(close(float(row["q_upper"]), q_u), f"calibration {threshold:g}: q upper recomputes")
        check(close(float(row["c_lower"]), c_l), f"calibration {threshold:g}: coverage lower recomputes")
        nominal = c_l > 0 and q_u <= ALPHA * c_l
        tv = c_l > RHO and q_u + RHO <= ALPHA * c_l
        check(row["nominal_pass"] == str(nominal), f"calibration {threshold:g}: nominal certificate recomputes")
        check(row["tv_pass"] == str(tv), f"calibration {threshold:g}: TV certificate recomputes")
        if nominal:
            passing_nominal.append(threshold)
        if tv:
            passing_tv.append(threshold)
    expected_nominal = min(passing_nominal) if passing_nominal else None
    expected_tv = min(passing_tv) if passing_tv else None
    check(summary["calibration"]["nominal_threshold"] == expected_nominal, "selected nominal threshold recomputes")
    check(summary["calibration"]["robust_threshold"] == expected_tv, "selected robust threshold recomputes")

    heldout = read_csv(run / "heldout_scores.csv")
    by_condition = {
        condition: [row for row in heldout if row["condition"] == condition]
        for condition in ("nominal", "stress_female")
    }
    nominal_ids = {row["source_row_id"] for row in by_condition["nominal"]}
    stress_ids = {row["source_row_id"] for row in by_condition["stress_female"]}
    check(nominal_ids.isdisjoint(stress_ids), "nominal and female stress source rows are disjoint")
    mixture = read_csv(run / "mixture_scores.csv")
    nominal_lookup = {row["source_row_id"]: row for row in by_condition["nominal"]}
    stress_lookup = {row["source_row_id"]: row for row in by_condition["stress_female"]}
    check(len(mixture) == len(by_condition["nominal"]), "mixture diagnostic row count matches nominal pool")
    mixture_rows_valid = True
    for i, row in enumerate(mixture):
        if int(row["mixture_row_id"]) != i:
            mixture_rows_valid = False
            continue
        lookup = stress_lookup if row["component"] == "stress_female" else nominal_lookup
        source = lookup.get(row["source_row_id"])
        mixture_rows_valid &= source is not None
        if source is not None:
            mixture_rows_valid &= close(float(row["score"]), float(source["score"]))
            mixture_rows_valid &= int(row["label"]) == int(source["label"])
    check(mixture_rows_valid, "all empirical-mixture rows map to the recorded source component, score, and label")

    confirmation_csv = read_csv(run / "confirmation_summary.csv")
    result_json = summary["confirmation"]
    family_cells = 6
    for row in confirmation_csv:
        method, condition = row["method"], row["condition"]
        threshold = summary["calibration"]["nominal_threshold" if method == "nominal" else "robust_threshold"]
        source_rows = mixture if condition == "bounded_mixture_empirical_pool" else by_condition[condition]
        n = len(source_rows)
        epsilon = math.sqrt(math.log(4 * family_cells / DELTA) / (2 * n))
        s = np.asarray([float(x["score"]) for x in source_rows])
        y = np.asarray([int(x["label"]) for x in source_rows], dtype=bool)
        accept = np.zeros(n, dtype=bool) if threshold is None else np.abs(s) >= threshold
        wrong = (s >= 0) != y
        accepted = int(accept.sum())
        errors = int(np.sum(accept & wrong))
        q = errors / n
        c = accepted / n
        q_l = max(0.0, q - epsilon)
        q_u = min(1.0, q + epsilon)
        c_l = max(0.0, c - epsilon)
        c_u = min(1.0, c + epsilon)
        risk = errors / accepted if accepted else None
        risk_u = min(1.0, q_u / c_l) if c_l > 0 else None
        actual = result_json[f"{method}/{condition}"]
        check(int(row["n"]) == n, f"{method}/{condition}: n matches source rows")
        row_threshold = float(row["threshold"]) if row["threshold"] else None
        check(row_threshold == threshold, f"{method}/{condition}: threshold field matches calibration")
        for key, value in {
            "accepted": accepted,
            "errors": errors,
            "error_mass": q,
            "coverage": c,
            "selective_risk": risk,
            "error_mass_lower": q_l,
            "error_mass_upper": q_u,
            "coverage_lower": c_l,
            "coverage_upper": c_u,
            "selective_risk_upper_simultaneous": risk_u,
            "unconditional_error_rate": float(np.mean(wrong)),
            "epsilon": epsilon,
        }.items():
            parsed = None if row.get(key, "") == "" else float(row[key])
            check(close(parsed, value), f"{method}/{condition}: {key} recomputes in CSV")
            if key != "epsilon":
                check(close(actual.get(key), value), f"{method}/{condition}: {key} recomputes in JSON")

    return {
        "schema": "afb-selective-risk-adult-independent-audit-v1",
        "run_id": run.name,
        "runner_sha256": runner_hash,
        "auditor_sha256": sha256(Path(__file__).resolve()),
        "preregistration_sha256": prereg_hash,
        "checks_passed": len(checks),
        "failures": failures,
        "checks": checks,
        "status": "PASS" if not failures else "FAIL",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    storage_root = args.storage_root.resolve()
    result = audit(args.run_dir.resolve(), storage_root)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = args.output.resolve()
        if not storage_root.is_dir() or not os.access(storage_root, os.W_OK):
            raise RuntimeError("Storage root must exist and be writable")
        if not output.is_relative_to(storage_root):
            raise RuntimeError("Audit reports must be under --storage-root")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
