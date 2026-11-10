#!/usr/bin/env python3
"""Independent audit for the finite-sample frontier validation cohort."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def close(left: object, right: object, tol: float = 2e-12) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(float(left) - float(right)) <= tol


def load_runner(run: Path):
    path = run / "source_snapshot" / "run_frontier_profile_exploratory.py"
    spec = importlib.util.spec_from_file_location("finite_frontier_snapshot", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to import snapshot: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def audit(run: Path, output: Path | None = None) -> dict[str, object]:
    run = run.resolve()
    failures: list[str] = []
    checks: list[str] = []

    def check(condition: bool, message: str) -> None:
        (checks if condition else failures).append(message)

    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    runner = load_runner(run)
    check(summary["scope_id"] == runner.SCOPE_ID, "scope id matches runner")
    check(summary["status"] == "exploratory_theory_validation", "status is exploratory")
    check(summary["runner_sha256"] == sha256(run / "source_snapshot/run_frontier_profile_exploratory.py"), "runner snapshot hash matches")
    check(summary["protocol_sha256"] == sha256(run / "source_snapshot/frontier_profile_exploratory_preregistration_v1.md"), "protocol snapshot hash matches")
    check(config["sample_sizes"] == summary["sample_sizes"], "sample sizes match config")
    check(config["replicates"] == summary["replicates"], "replicates match config")
    rows = read_csv(run / "replicate_rows.csv")
    expected = len(summary["profiles"]) * len(summary["sample_sizes"]) * int(summary["replicates"])
    check(len(rows) == expected, "replicate row count matches frozen design")
    for row in rows:
        profile, n, replicate = row["profile"], int(row["n"]), int(row["replicate"])
        regenerated = runner.simulate_replicate(profile, n, int(summary["master_seed"]), replicate)
        for key in (
            "seed", "selected_cut", "vacuous", "risk_failure", "dkw_all",
            "population_feasible_thresholds", "margin_bound_violation",
        ):
            actual = row[key]
            expected_value = regenerated[key]
            if isinstance(expected_value, bool):
                check(actual == str(expected_value), f"{profile}/{n}/{replicate}: {key} regenerates")
            elif expected_value is None:
                check(actual == "", f"{profile}/{n}/{replicate}: {key} is null")
            else:
                check(int(actual) == int(expected_value), f"{profile}/{n}/{replicate}: {key} regenerates")
        for key in (
            "epsilon", "selected_coverage", "selected_risk", "selected_slack",
            "threshold_oracle_coverage", "oracle_gap", "margin_oracle_coverage",
            "margin_gap", "frontier_coverage", "frontier_gap",
        ):
            actual = None if row[key] == "" else float(row[key])
            check(close(actual, regenerated[key]), f"{profile}/{n}/{replicate}: {key} regenerates")
    inventory = json.loads((run / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for relative, expected_hash in inventory.items():
        check(sha256(run / relative) == expected_hash, f"inventory hash matches: {relative}")
    result = {
        "schema": "selective-risk-finite-sample-frontier-audit-v1",
        "run_id": run.name,
        "checks_passed": len(checks),
        "failures": failures,
        "checks": checks,
        "status": "PASS" if not failures else "FAIL",
        "auditor_sha256": sha256(Path(__file__).resolve()),
    }
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if output is not None:
        output = output.resolve()
        if not output.is_relative_to(run) or not output.parent.exists():
            raise RuntimeError("audit output must be inside the run directory")
        output.write_text(rendered, encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.run_dir, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
