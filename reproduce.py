#!/usr/bin/env python3
"""Audit or reproduce all evidence used by paper one, without model APIs."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
from importlib.metadata import PackageNotFoundError, version
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiments/shift_robust_selective_risk"


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def check_environment() -> dict:
    expected = dict(line.strip().split("==", 1) for line in
                    (ROOT / "requirements.txt").read_text().splitlines()
                    if line.strip() and not line.startswith("#"))
    actual = {}
    for name in expected:
        try:
            actual[name] = version(name)
        except PackageNotFoundError:
            actual[name] = None
    mismatches = [name for name in expected if actual[name] != expected[name]]
    if platform.python_version() != "3.10.12":
        mismatches.append("python")
    return {"status": "FAIL" if mismatches else "PASS", "mismatches": mismatches,
            "python": platform.python_version(), "reference_python": "3.10.12",
            "packages": actual, "expected_packages": expected,
            "purpose": "Exact environment for auditing frozen results; other environments are unverified"}


def check_manifest() -> dict:
    manifest = json.loads((ROOT / "MANIFEST.json").read_text())
    failures = []
    for relative, expected in manifest["files"].items():
        path = ROOT / relative
        if not path.is_file() or digest(path) != expected["sha256"]:
            failures.append(relative)
    return {"status": "FAIL" if failures else "PASS",
            "checks_passed": len(manifest["files"]) - len(failures),
            "failures": failures}


def audit_evidence(evidence: Path, datasets: Path, output: Path) -> dict:
    functions = {
        "confirmatory": lambda: load(ROOT / "scripts/audit_shift_robust_selective_risk_results.py",
                                    "audit_primary").audit(evidence / "confirmatory", EXP / "run_study.py"),
        "learned_score": lambda: load(EXP / "audit_learned_score_extension.py",
                                     "audit_fitted").audit(evidence / "learned_score"),
        "adult": lambda: load(EXP / "audit_adult_extension.py", "audit_adult").audit(
            evidence / "adult", datasets.parent),
        "covertype": lambda: load(EXP / "audit_public_benchmark_extension.py", "audit_public").audit(
            evidence / "covertype", datasets / "selective-risk/covertype-v1"),
    }
    results = {}
    for name, function in functions.items():
        print("Auditing " + name, flush=True)
        result = function()
        save(output / (name + ".json"), result)
        results[name] = {"status": result["status"],
                         "checks_passed": result.get("checks_passed", 0),
                         "failures": result.get("failures", [])}
        if result["status"] != "PASS":
            raise RuntimeError(f"{name} independent audit failed: {result.get('failures')}")
    return results


def theory_checks(output: Path) -> dict:
    tv = load(EXP / "run_tv_frontier_validation.py", "tv_check")
    tv_result = tv.run(output / "frontier")
    support = load(ROOT / "theory/shift_robust_selective_risk_v2/validate_generalized_tv_support.py",
                   "support_check")
    support_result = dataclasses.asdict(support.run())
    support_result["status"] = (
        "PASS" if max(support_result["max_root_error"], support_result["max_support_error"]) < 1e-10 else "FAIL"
    )
    save(output / "generalized_support.json", support_result)
    finite = load(ROOT / "theory/shift_robust_selective_risk_v3/run_finite_sample_learned_frontier.py",
                  "finite_check")
    finite_result = finite.audit(repetitions=5000)
    save(output / "finite_class.json", finite_result)
    rho = load(EXP / "run_frontier_rho_curve.py", "rho_check")
    rho.run(output / "rho_curve", output)
    # Independently formulated support LP and frozen numeric summaries.
    frozen_support = json.loads((ROOT / "evidence/generalized_support/summary.json").read_text())
    if support_result != frozen_support:
        for key, value in frozen_support.items():
            actual = support_result[key]
            if isinstance(value, (int, float)):
                if abs(actual - value) > 1e-10:
                    raise RuntimeError(f"generalized support mismatch: {key}")
            elif actual != value:
                raise RuntimeError(f"generalized support mismatch: {key}")
    expected = json.loads((ROOT / "evidence/finite_class/finite_sample_learned_frontier_audit_confirmatory_v1.json").read_text())
    if finite_result != expected:
        raise RuntimeError("finite-class 5000-run reproduction differs from frozen record")
    frozen_frontier = json.loads((ROOT / "evidence/frontier/summary.json").read_text())
    for key in ("max_tv_lp_abs_error", "monotone_randomized_threshold_max_coverage_gap",
                "nonmonotone_randomized_threshold_max_coverage_gap"):
        if abs(tv_result[key] - frozen_frontier[key]) > 1e-10:
            raise RuntimeError(f"frontier mismatch: {key}")
    return {"status": "PASS", "event_lp_cases": tv_result["n_tv_lp_cases"],
            "generalized_support": support_result, "finite_class_repetitions": 5000}


def compare_primary(output: Path) -> dict:
    old = ROOT / "evidence/confirmatory"
    files = list(old.glob("*.csv"))
    mismatches = [p.name for p in files if digest(p) != digest(output / p.name)]
    expected = json.loads((old / "study_summary.json").read_text())
    actual = json.loads((output / "study_summary.json").read_text())
    if actual != expected:
        mismatches.append("study_summary.json")
    if mismatches:
        raise RuntimeError("Primary reproduction mismatch: " + repr(mismatches))
    return {"status": "PASS", "csv_files_byte_identical": len(files),
            "summary_identical": True}


def run(mode: str, output: Path) -> dict:
    started = datetime.now(timezone.utc).isoformat()
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Choose a new output identity: " + str(output))
    output.mkdir(parents=True)
    environment = check_environment()
    save(output / "ENVIRONMENT.json", environment)
    if environment["status"] != "PASS":
        raise RuntimeError("Frozen-result verification requires Python 3.10.12 and requirements.txt; "
                           "mismatches: " + ", ".join(environment["mismatches"]))
    integrity = check_manifest()
    if integrity["status"] != "PASS":
        raise RuntimeError("Package file integrity failed")
    if mode == "audit":
        results = {"integrity": integrity,
                   "independent_audits": audit_evidence(ROOT / "evidence", ROOT / "datasets", output)}
        if results["integrity"]["status"] != "PASS":
            raise RuntimeError("Package file integrity failed")
    else:
        primary = load(EXP / "run_study.py", "primary_run")
        primary.run(output / "confirmatory", 512, 512, 20261119)
        results = {"primary_comparison": compare_primary(output / "confirmatory"),
                   "theory": theory_checks(output / "theory")}
        auditor = load(ROOT / "scripts/audit_shift_robust_selective_risk_results.py", "primary_auditor")
        primary_audit = auditor.audit(output / "confirmatory", EXP / "run_study.py")
        save(output / "primary_audit.json", primary_audit)
        if primary_audit["status"] != "PASS":
            raise RuntimeError("Regenerated primary audit failed")
        if mode == "all":
            learned = load(EXP / "run_learned_score_extension.py", "fitted_run")
            learned.run(output / "learned_score", output, 100000, 100000, 100000, 20261120)
            dataset_dir = output / "datasets"
            shutil.copytree(ROOT / "datasets", dataset_dir)
            adult = load(EXP / "run_adult_extension.py", "adult_run")
            adult.run(output / "adult", dataset_dir / "selective-risk/adult-uci-v1/raw", output)
            public = load(EXP / "run_public_benchmark_extension.py", "public_run")
            public.run(output / "covertype", output, dataset_dir / "selective-risk/covertype-v1")
            results["independent_audits"] = audit_evidence(output, dataset_dir, output / "audits")
            # Compare scientific fields only; timestamps and source metadata vary.
            for name in ("learned_score", "adult", "covertype"):
                frozen = json.loads((ROOT / "evidence" / name / "study_summary.json").read_text())
                fresh = json.loads((output / name / "study_summary.json").read_text())
                keys = ("calibration", "confirmation") if name != "covertype" else ("selected_thresholds", "confirmation")
                for key in keys:
                    if fresh[key] != frozen[key]:
                        raise RuntimeError(f"{name}/{key}: scientific result mismatch")
            results["public_and_fitted_scientific_fields_identical"] = True
    results["status"] = "PASS"
    results["integrity"] = integrity
    results["mode"] = mode
    results["environment"] = environment
    results["started_at_utc"] = started
    results["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    save(output / "RUN_AUDIT.json", results)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("audit", "core", "all"), default="audit")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-environment", action="store_true")
    args = parser.parse_args()
    if args.check_environment:
        result = check_environment()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] == "PASS" else 1
    if args.output is None:
        parser.error("--output is required unless --check-environment is used")
    existed_before = args.output.exists()
    try:
        result = run(args.mode, args.output)
    except Exception as exc:
        if not existed_before and args.output.exists():
            save(args.output / "FAILURE.json", {"status": "FAIL", "type": type(exc).__name__, "reason": str(exc)})
        raise
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
