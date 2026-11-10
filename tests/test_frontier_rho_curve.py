from __future__ import annotations

import importlib.util
from pathlib import Path


PATH = Path(__file__).parents[1] / "experiments/shift_robust_selective_risk/run_frontier_rho_curve.py"
spec = importlib.util.spec_from_file_location("rho_curve", PATH)
assert spec is not None and spec.loader is not None
MODULE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MODULE)


def test_rho_curve_is_zero_gap_for_monotone_profile_at_low_rho():
    eta = MODULE.PROFILES["monotone"]
    oracle, _, _ = MODULE.frontier(eta, 0.0)
    suffix, _, _ = MODULE.suffix_frontier(eta, 0.0)
    assert abs(oracle - suffix) < 1e-12
    deterministic, _, _ = MODULE.deterministic_suffix_frontier(eta, 0.0)
    assert deterministic <= suffix


def test_rho_curve_exposes_nonmonotone_selector_gap():
    eta = MODULE.PROFILES["nonmonotone"]
    gaps = [MODULE.frontier(eta, rho)[0] - MODULE.suffix_frontier(eta, rho)[0] for rho in MODULE.DEFAULT_RHOS]
    assert max(gaps) > 0.0
    assert all(gap >= -1e-12 for gap in gaps)
