#!/usr/bin/env python3
"""Independent auditor for the exact finite-support rho-curve artifact."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_runner(run: Path):
    source = run / "source_snapshot" / "run_frontier_rho_curve.py"
    spec = importlib.util.spec_from_file_location("rho_curve_snapshot", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def close(left: object, right: object, tol: float = 2e-12) -> bool:
    if left is None or right is None:
        return left is None and right is None
    if left == right and left in (float("inf"), float("-inf")):
        return True
    return abs(float(left) - float(right)) <= tol


def audit(run_dir: Path, output: Path | None = None) -> dict[str, object]:
    run = run_dir.resolve()
    runner = load_runner(run)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((run / "rho_curve.csv").open(newline="", encoding="utf-8")))
    failures: list[str] = []
    checks: list[str] = []

    def check(value: bool, message: str) -> None:
        (checks if value else failures).append(message)

    check(summary["scope_id"] == runner.SCOPE_ID, "scope matches snapshot")
    check(summary["script_sha256"] == sha256(run / "source_snapshot/run_frontier_rho_curve.py"), "script hash matches")
    check(summary["protocol_sha256"] == sha256(run / "source_snapshot/frontier_rho_curve_preregistration_v1.md"), "protocol hash matches")
    expected = len(runner.PROFILES) * len(summary["rhos"])
    check(len(rows) == expected, "row count matches profiles x rho grid")
    for row in rows:
        profile = row["profile"]
        rho = float(row["rho"])
        eta = runner.PROFILES[profile]
        oracle_cov, oracle_slack, accepted = runner.frontier(eta, rho)
        suffix_cov, suffix_slack, cut = runner.suffix_frontier(eta, rho)
        deterministic_cov, deterministic_slack, deterministic_cut = runner.deterministic_suffix_frontier(eta, rho)
        expected_values = {
            "oracle_coverage": oracle_cov,
            "oracle_slack": oracle_slack,
            "suffix_coverage": suffix_cov,
            "suffix_slack": suffix_slack,
            "coverage_gap": oracle_cov - suffix_cov,
            "deterministic_suffix_coverage": deterministic_cov,
            "deterministic_suffix_slack": deterministic_slack,
            "deterministic_coverage_gap": oracle_cov - deterministic_cov,
        }
        for key, expected_value in expected_values.items():
            check(close(float(row[key]), expected_value), f"{profile}/{rho}: {key} regenerates")
        check(row["suffix_cut"] == ("" if cut is None else str(cut)), f"{profile}/{rho}: suffix cut regenerates")
        check(row["deterministic_suffix_cut"] == ("" if deterministic_cut is None else str(deterministic_cut)), f"{profile}/{rho}: deterministic cut regenerates")
        check(row["oracle_feasible"] == str(bool(oracle_slack >= rho - 1e-10)), f"{profile}/{rho}: oracle feasibility regenerates")
        check(row["suffix_feasible"] == str(bool(suffix_slack >= rho - 1e-10)), f"{profile}/{rho}: suffix feasibility regenerates")
        check(json.loads(row["accepted_fraction"]) == [float(x) for x in accepted.tolist()], f"{profile}/{rho}: accepted fraction regenerates")
    inventory = json.loads((run / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for relative, expected_hash in inventory.items():
        check(sha256(run / relative) == expected_hash, f"inventory hash matches: {relative}")
    result = {
        "schema": "selective-risk-frontier-rho-curve-audit-v1",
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
        if not output.is_relative_to(run):
            raise RuntimeError("audit output must be inside run directory")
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
