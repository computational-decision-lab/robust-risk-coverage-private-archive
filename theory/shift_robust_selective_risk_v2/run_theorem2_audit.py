#!/usr/bin/env python3
"""Write a reproducible HK receipt for the Theorem 2 proof check."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from validate_theorem2 import run


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--trials", type=int, default=2000)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    validator = Path(__file__).resolve().with_name("validate_theorem2.py")
    started = datetime.now(timezone.utc).isoformat()
    summary = run(seed=args.seed, trials=args.trials)
    summary_dict = {
        "trials": summary.trials,
        "event_trials": summary.event_trials,
        "passing_threshold_checks": summary.passing_threshold_checks,
        "oracle_checks": summary.oracle_checks,
        "max_risk_excess": summary.max_risk_excess,
        "max_oracle_shortfall": summary.max_oracle_shortfall,
        "max_gate_slack_violation": summary.max_gate_slack_violation,
        "status": "PASS"
        if summary.max_risk_excess <= 1e-10
        and summary.max_oracle_shortfall <= 1e-10
        and summary.max_gate_slack_violation <= 1e-10
        else "FAIL",
    }
    if summary_dict["status"] != "PASS":
        raise RuntimeError(f"proof check failed: {summary_dict}")
    (output / "summary.json").write_text(json.dumps(summary_dict, indent=2, sort_keys=True) + "\n")
    receipt = {
        "schema": "afb-theorem2-proof-check-receipt-v1",
        "started_at_utc": started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "python_version": sys.version,
        "platform": platform.platform(),
        "seed": args.seed,
        "trials": args.trials,
        "validator_sha256": sha256(validator),
        "summary_sha256": sha256(output / "summary.json"),
        "status": summary_dict["status"],
        "scope": "finite-support proof check; not a scientific experiment",
    }
    (output / "execution_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    inventory = {name: sha256(output / name) for name in ("summary.json", "execution_receipt.json")}
    (output / "SHA256SUMS.json").write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary_dict, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
