from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).parents[1] / "experiments/shift_robust_selective_risk/run_tv_frontier_validation.py"
SPEC = importlib.util.spec_from_file_location("tv_frontier", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_closed_form_matches_fractional_tv_lp():
    cases = [(0.03, 0.4, 0.01), (0.2, 0.6, 0.3), (0.0, 0.8, 0.1)]
    for b, c, rho in cases:
        closed = MODULE.tv_frontier(b, c, rho, 0.05)
        lp = MODULE.lp_event_frontier(b, c, rho, 0.05)
        assert abs(closed - lp) < 1e-8


def test_monotone_profile_threshold_is_oracle():
    alpha = 0.05
    score = np.arange(40, dtype=float)
    eta = 0.01 + 0.08 * np.exp(-score / 8.0)
    mass = np.full(40, 1 / 40)
    for rho in (0.0, 0.02, 0.025, 0.026):
        oracle, _, _, _ = MODULE.finite_frontier(alpha, rho, eta, mass)
        threshold, _, _, _ = MODULE.best_randomized_threshold(alpha, rho, eta, mass)
        assert abs(oracle - threshold) < 1e-10


def test_nonmonotone_profile_exposes_threshold_gap():
    alpha = 0.05
    score = np.arange(40, dtype=float)
    eta = 0.01 + 0.08 * np.exp(-((score - 25.0) / 4.0) ** 2)
    mass = np.full(40, 1 / 40)
    oracle, _, _, _ = MODULE.finite_frontier(alpha, 0.026, eta, mass)
    threshold, _, _, _ = MODULE.best_randomized_threshold(alpha, 0.026, eta, mass)
    assert oracle - threshold > 0.9

