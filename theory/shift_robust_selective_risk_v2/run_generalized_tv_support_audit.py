#!/usr/bin/env python3
"""Record a reproducible HK receipt for the generalized-TV numerical check."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from validate_generalized_tv_support import run


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--trials", type=int, default=120)
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    validator = Path(__file__).resolve().with_name("validate_generalized_tv_support.py")
    started = datetime.now(timezone.utc).isoformat()
    summary = run(seed=args.seed, trials=args.trials)
    summary_dict = {
        "max_support_error": summary.max_support_error,
        "max_root_error": summary.max_root_error,
        "checks": summary.checks,
        "status": "PASS" if summary.max_support_error < 2e-8 and summary.max_root_error < 2e-7 else "FAIL",
    }
    if summary_dict["status"] != "PASS":
        raise RuntimeError(f"numerical check failed: {summary_dict}")
    (output / "summary.json").write_text(json.dumps(summary_dict, indent=2, sort_keys=True) + "\n")
    receipt = {
        "schema": "afb-generalized-tv-support-audit-receipt-v1",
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
    }
    (output / "execution_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    inventory = {
        name: sha256(output / name)
        for name in ("summary.json", "execution_receipt.json")
    }
    (output / "SHA256SUMS.json").write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary_dict, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
