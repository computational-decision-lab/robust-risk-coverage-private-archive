"""Fast smoke checks for the prospective risk--coverage--compute audit.

This test intentionally exercises only the finite-support proof audit.  It is
kept separate from the v8 selective-risk tests and does not establish a
scientific result or validate a model experiment.
"""

from __future__ import annotations

from theory.risk_coverage_compute.finite_support_audit import run


def test_finite_support_audit_smoke() -> None:
    summary = run(seed=20261110, trials=8)

    assert summary.support_checks == 8
    assert summary.root_evaluations == 8
    assert summary.lp_root_comparisons == 1
    assert summary.inclusion_checks == 8 * 8
    assert summary.max_support_error < 2e-8
    assert summary.max_root_error < 2e-7
