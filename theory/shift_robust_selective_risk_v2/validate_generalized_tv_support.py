"""Numerical proof checks for the generalized TV support identity.

This is a theorem check, not a scientific experiment. It compares the
finite-space analytic formula against linear programs and checks the
fractional-selector risk root.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


def lower_tail_integral(p: np.ndarray, f: np.ndarray, rho: float) -> float:
    order = np.argsort(f)
    remaining = float(rho)
    result = 0.0
    for index in order:
        take = min(remaining, float(p[index]))
        result += take * float(f[index])
        remaining -= take
        if remaining <= 1e-12:
            break
    if remaining > 1e-9:
        raise ValueError("rho must be at most one")
    return result


def analytic_support(p: np.ndarray, f: np.ndarray, rho: float) -> float:
    return float(np.dot(p, f) + rho * np.max(f) - lower_tail_integral(p, f, rho))


def lp_support(p: np.ndarray, f: np.ndarray, rho: float) -> float:
    """Maximize q dot f subject to sum abs(q-p) <= 2*rho."""
    n = len(p)
    objective = np.r_[-f, np.zeros(n)]
    a_ub = []
    b_ub = []
    for i in range(n):
        row = np.zeros(2 * n)
        row[i] = 1.0
        row[n + i] = -1.0
        a_ub.append(row)
        b_ub.append(float(p[i]))
        row = np.zeros(2 * n)
        row[i] = -1.0
        row[n + i] = -1.0
        a_ub.append(row)
        b_ub.append(float(-p[i]))
    row = np.zeros(2 * n)
    row[n:] = 1.0
    a_ub.append(row)
    b_ub.append(2.0 * rho)
    result = linprog(
        objective,
        A_ub=np.asarray(a_ub),
        b_ub=np.asarray(b_ub),
        A_eq=np.r_[np.ones(n), np.zeros(n)][None, :],
        b_eq=np.ones(1),
        bounds=[(0.0, None)] * (2 * n),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    return float(-result.fun)


def root_from_support(p: np.ndarray, f0: np.ndarray, f1: np.ndarray, rho: float) -> float:
    """Root for f_r=f0-r*f1 using the analytic support identity."""
    def phi(r: float) -> float:
        return analytic_support(p, f0 - r * f1, rho)

    if phi(0.0) <= 1e-10:
        return 0.0
    lo, hi = 0.0, 1.0
    if phi(hi) > 1e-8:
        raise AssertionError("support should be nonpositive at r=1")
    for _ in range(70):
        mid = (lo + hi) / 2.0
        if phi(mid) > 0:
            lo = mid
        else:
            hi = mid
    return hi


def lp_root(p: np.ndarray, f0: np.ndarray, f1: np.ndarray, rho: float) -> float:
    def phi(r: float) -> float:
        return lp_support(p, f0 - r * f1, rho)

    if phi(0.0) <= 1e-9:
        return 0.0
    lo, hi = 0.0, 1.0
    if phi(hi) > 1e-7:
        raise AssertionError("LP support should be nonpositive at r=1")
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if phi(mid) > 0:
            lo = mid
        else:
            hi = mid
    return hi


@dataclass(frozen=True)
class Summary:
    max_support_error: float
    max_root_error: float
    checks: int


def run(seed: int = 20261109, trials: int = 120) -> Summary:
    rng = np.random.default_rng(seed)
    max_support_error = 0.0
    max_root_error = 0.0
    checks = 0

    # Explicit boundary, tie, fractional-selector, and deterministic-selector cases.
    p_edge = np.array([0.2, 0.3, 0.5])
    f_edge_cases = [
        np.array([-1.0, 0.0, 2.0]),
        np.array([-1.0, 0.0, 0.0]),
        np.zeros(3),
    ]
    for f in f_edge_cases:
        for rho in (0.0, 0.2, 0.5, 0.8, 1.0):
            max_support_error = max(
                max_support_error, abs(analytic_support(p_edge, f, rho) - lp_support(p_edge, f, rho))
            )
            checks += 1

    error_edge = np.array([1.0, 0.0, 1.0])
    for acceptance_edge in (np.array([1.0, 1.0, 0.0]), np.array([1.0, 0.5, 0.75])):
        f0_edge = acceptance_edge * error_edge
        f1_edge = acceptance_edge
        for rho in (0.0, 0.2, 0.7, 1.0):
            max_root_error = max(
                max_root_error,
                abs(
                    root_from_support(p_edge, f0_edge, f1_edge, rho)
                    - lp_root(p_edge, f0_edge, f1_edge, rho)
                ),
            )
            checks += 1

    for _ in range(trials):
        n = int(rng.integers(2, 9))
        p = rng.dirichlet(np.ones(n))
        f = rng.normal(size=n)
        rho = float(rng.choice([0.0, 1.0, rng.uniform(0.01, 0.99)]))
        max_support_error = max(
            max_support_error, abs(analytic_support(p, f, rho) - lp_support(p, f, rho))
        )
        checks += 1

        acceptance = rng.uniform(0.0, 1.0, size=n)
        error = rng.integers(0, 2, size=n).astype(float)
        f0 = acceptance * error
        f1 = acceptance
        if np.dot(p, acceptance) > 1e-8:
            max_root_error = max(
                max_root_error, abs(root_from_support(p, f0, f1, rho) - lp_root(p, f0, f1, rho))
            )
            checks += 1
    return Summary(max_support_error, max_root_error, checks)


if __name__ == "__main__":
    summary = run()
    print(summary)
    assert summary.max_support_error < 2e-8
    assert summary.max_root_error < 2e-7
