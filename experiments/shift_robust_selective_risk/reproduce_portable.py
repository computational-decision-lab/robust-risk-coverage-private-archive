#!/usr/bin/env python3
"""Reproduce the frozen study under a caller-selected output root."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-roots", type=int, default=512)
    parser.add_argument("--confirmation-roots", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261119)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty attempt: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    runner = root / "experiments/shift_robust_selective_risk/run_study.py"
    auditor_path = root / "scripts/audit_shift_robust_selective_risk_results.py"
    study = load(runner, "frozen_selective_risk_study")
    auditor = load(auditor_path, "selective_risk_result_auditor")

    # Rebind only the storage guard; data generation and analysis remain in
    # the hash-bound frozen runner.
    study.HK_ROOT = output.parent
    started = datetime.now(timezone.utc).isoformat()
    study.run(output, args.calibration_roots, args.confirmation_roots, args.seed)
    audit = auditor.audit(output, runner)
    (output / "result_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if audit["status"] != "PASS":
        raise RuntimeError(f"result audit failed; evidence retained at {output}")

    protocol = root / "experiments/shift_robust_selective_risk/preregistration_v4.md"
    receipt = {
        "schema": "afb-shift-selective-risk-portable-reproduction-v1",
        "started_at_utc": started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "runner_sha256": sha256(runner),
        "wrapper_sha256": sha256(Path(__file__).resolve()),
        "protocol_sha256": sha256(protocol),
        "master_seed": args.seed,
        "calibration_roots": args.calibration_roots,
        "confirmation_roots": args.confirmation_roots,
        "audit_status": audit["status"],
    }
    (output / "execution_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "run.log").write_text(
        f"started_at_utc={started}\ncommand={' '.join(sys.argv)}\n"
        f"audit_status={audit['status']}\naudit_checks={audit['checks_passed']}\n",
        encoding="utf-8",
    )
    files = [
        {"file": p.name, "size": p.stat().st_size, "sha256": sha256(p)}
        for p in sorted(output.iterdir())
        if p.is_file() and p.name != "SHA256SUMS.json"
    ]
    (output / "SHA256SUMS.json").write_text(
        json.dumps({"run_id": output.name, "files": files}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "completed", "audit": audit["status"], "output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
