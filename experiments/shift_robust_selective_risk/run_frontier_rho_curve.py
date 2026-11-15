#!/usr/bin/env python3
"""Exact finite-support rho curves for the TV coverage frontier.

No model calls or random data are used. The output is a deterministic
theory-validation artifact: it compares the weighted finite-support frontier
with the best suffix threshold as the declared TV radius varies.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "frontier_rho_curve_preregistration_v1.md"
SCOPE_ID = "shift-robust-selective-risk-frontier-rho-curve-v1"
ALPHA = 0.05
DEFAULT_RHOS = tuple(round(x, 4) for x in np.linspace(0.0, 0.10, 41))
MASS = np.array([0.10, 0.20, 0.20, 0.20, 0.15, 0.15], dtype=float)
PROFILES = {
    "monotone": np.array([0.50, 0.50, 0.30, 0.01, 0.005, 0.002], dtype=float),
    "nonmonotone": np.array([0.01, 0.005, 0.30, 0.50, 0.01, 0.002], dtype=float),
    "high_confidence_bump": np.array([0.30, 0.20, 0.01, 0.40, 0.005, 0.002], dtype=float),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def frontier(eta: np.ndarray, rho: float) -> tuple[float, float, np.ndarray]:
    w = ALPHA - eta
    accepted = np.zeros_like(w)
    total = float(np.dot(MASS, w))
    positive = float(np.dot(MASS, np.maximum(w, 0.0)))
    if total >= rho - 1e-12:
        accepted[:] = 1.0
    elif positive >= rho - 1e-12:
        accepted[w >= 0.0] = 1.0
        remaining = positive - rho
        for idx in np.argsort(-w, kind="stable"):
            if w[idx] >= 0.0:
                continue
            cost = MASS[idx] * (-w[idx])
            if cost <= remaining + 1e-12:
                accepted[idx] = 1.0
                remaining -= cost
            elif remaining > 0.0:
                accepted[idx] = remaining / cost
                break
    return float(np.dot(MASS, accepted)), float(np.dot(MASS * accepted, w)), accepted


def deterministic_suffix_frontier(eta: np.ndarray, rho: float) -> tuple[float, float, int | None]:
    w = ALPHA - eta
    best = (0.0, -np.inf, None)
    for cut in range(len(eta) + 1):
        accepted = np.zeros(len(eta), dtype=float)
        accepted[cut:] = 1.0
        coverage = float(np.dot(MASS, accepted))
        slack = float(np.dot(MASS * accepted, w))
        if slack >= rho - 1e-12 and coverage > best[0] + 1e-12:
            best = (coverage, slack, cut)
    return best


def suffix_frontier(eta: np.ndarray, rho: float) -> tuple[float, float, int | None]:
    """Best upper-score suffix with one randomized boundary cell."""
    w = ALPHA - eta
    best = (0.0, -np.inf, None)
    n = len(eta)
    for boundary in range(-1, n):
        suffix = np.zeros(n, dtype=float)
        if boundary + 1 < n:
            suffix[boundary + 1:] = 1.0
        base_slack = float(np.dot(MASS * suffix, w))
        base_coverage = float(np.dot(MASS, suffix))
        candidates = [0.0, 1.0]
        if boundary >= 0 and MASS[boundary] > 0:
            if w[boundary] > 0 and base_slack < rho:
                candidates.append((rho - base_slack) / (MASS[boundary] * w[boundary]))
            elif w[boundary] < 0 and base_slack >= rho:
                candidates.append((base_slack - rho) / (MASS[boundary] * (-w[boundary])))
        for gamma in candidates:
            gamma = min(1.0, max(0.0, float(gamma)))
            slack = base_slack + (gamma * MASS[boundary] * w[boundary] if boundary >= 0 else 0.0)
            if slack < rho - 1e-12:
                continue
            coverage = base_coverage + (gamma * MASS[boundary] if boundary >= 0 else 0.0)
            if coverage > best[0] + 1e-12:
                best = (coverage, slack, boundary)
    return best


def run(output: Path, storage_root: Path, rhos: tuple[float, ...] = DEFAULT_RHOS) -> None:
    output = output.resolve()
    storage_root = storage_root.resolve()
    if not storage_root.is_dir() or not output.is_relative_to(storage_root):
        raise RuntimeError("rho-curve output must be under mounted HK storage")
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    shutil.copy2(Path(__file__).resolve(), snapshot / Path(__file__).name)
    shutil.copy2(PROTOCOL, snapshot / PROTOCOL.name)
    auditor = HERE / "audit_frontier_rho_curve.py"
    if auditor.is_file():
        shutil.copy2(auditor, snapshot / auditor.name)
    rows: list[dict[str, object]] = []
    for profile, eta in PROFILES.items():
        for rho in rhos:
            oracle_cov, oracle_slack, accepted = frontier(eta, rho)
            suffix_cov, suffix_slack, cut = suffix_frontier(eta, rho)
            deterministic_cov, deterministic_slack, deterministic_cut = deterministic_suffix_frontier(eta, rho)
            rows.append({
                "profile": profile, "rho": rho,
                "oracle_coverage": oracle_cov, "oracle_slack": oracle_slack,
                "suffix_coverage": suffix_cov, "suffix_slack": suffix_slack,
                "suffix_cut": cut, "coverage_gap": oracle_cov - suffix_cov,
                "deterministic_suffix_coverage": deterministic_cov,
                "deterministic_suffix_slack": deterministic_slack,
                "deterministic_suffix_cut": deterministic_cut,
                "deterministic_coverage_gap": oracle_cov - deterministic_cov,
                "oracle_feasible": bool(oracle_slack >= rho - 1e-10),
                "suffix_feasible": bool(suffix_slack >= rho - 1e-10),
                "accepted_fraction": json.dumps(accepted.tolist(), separators=(",", ":")),
            })
    with (output / "rho_curve.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    maxima = {
        profile: {
            "max_gap": max(float(r["coverage_gap"]) for r in rows if r["profile"] == profile),
            "max_deterministic_gap": max(float(r["deterministic_coverage_gap"]) for r in rows if r["profile"] == profile),
            "first_suffix_infeasible_rho": next((r["rho"] for r in rows if r["profile"] == profile and not r["suffix_feasible"]), None),
            "first_oracle_infeasible_rho": next((r["rho"] for r in rows if r["profile"] == profile and not r["oracle_feasible"]), None),
        }
        for profile in PROFILES
    }
    summary = {
        "scope_id": SCOPE_ID, "status": "exploratory_exact_finite_support",
        "alpha": ALPHA, "profiles": list(PROFILES), "rhos": list(rhos),
        "mass": MASS.tolist(), "rows": len(rows), "maxima": maxima,
        "script_sha256": sha256(Path(__file__).resolve()),
        "protocol_sha256": sha256(PROTOCOL),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = [
        "# Exact finite-support TV frontier rho curves", "",
        "Exploratory deterministic theory-validation artifact; no model calls or random data.", "",
        "| profile | max randomized-suffix gap | max deterministic-suffix gap | first suffix infeasible rho | first unrestricted frontier infeasible rho |",
        "|---|---:|---:|---:|---:|",
    ]
    for profile, stats in maxima.items():
        report.append(f"| {profile} | {stats['max_gap']:.4f} | {stats['max_deterministic_gap']:.4f} | {stats['first_suffix_infeasible_rho']} | {stats['first_oracle_infeasible_rho']} |")
    report.extend(["", "The unrestricted frontier allows one fractional support cell; the suffix rule is the threshold selector. A positive gap is a selector-class limitation, not a violation of the risk certificate.", ""])
    (output / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    files = [p for p in output.rglob("*") if p.is_file()]
    (output / "SHA256SUMS.json").write_text(json.dumps({str(p.relative_to(output)): sha256(p) for p in sorted(files)}, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.storage_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
