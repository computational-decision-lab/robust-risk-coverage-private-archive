"""Finite-support checks for the prospective risk--coverage--compute theory.

This module is a proof audit, not a model experiment. It checks the finite
support TV support formula and the two ball-inclusion steps used by the global
empirical-TV construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


def tv(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation under the sup-over-events convention."""
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())


def support_lp(p: np.ndarray, f: np.ndarray, radius: float) -> float:
    """Compute sup_q q.f subject to q in the finite TV ball around p."""
    p = np.asarray(p, dtype=float)
    f = np.asarray(f, dtype=float)
    n = p.size
    objective = np.r_[-f, np.zeros(n)]
    a_ub = []
    b_ub = []
    for i in range(n):
        row = np.zeros(2 * n)
        row[i] = 1.0
        row[n + i] = -1.0
        a_ub.append(row)
        b_ub.append(p[i])
        row = np.zeros(2 * n)
        row[i] = -1.0
        row[n + i] = -1.0
        a_ub.append(row)
        b_ub.append(-p[i])
    row = np.zeros(2 * n)
    row[n:] = 1.0
    a_ub.append(row)
    b_ub.append(2.0 * min(1.0, max(0.0, radius)))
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


def support_closed_form(p: np.ndarray, f: np.ndarray, radius: float) -> float:
    """Finite-support TV support by removing the lower tail of f."""
    p = np.asarray(p, dtype=float)
    f = np.asarray(f, dtype=float)
    radius = min(1.0, max(0.0, float(radius)))
    order = np.argsort(f)
    remaining = radius
    removed = 0.0
    for index in order:
        take = min(remaining, p[index])
        removed += take * f[index]
        remaining -= take
        if remaining <= 1e-12:
            break
    if remaining > 1e-9:
        raise AssertionError("probability vector must sum to one")
    return float(np.dot(p, f) + radius * np.max(f) - removed)


def robust_ratio_root(
    p: np.ndarray, accepted: np.ndarray, loss: np.ndarray, radius: float
) -> float:
    """Root of the exact support functional for a fractional selector."""
    accepted = np.asarray(accepted, dtype=float)
    loss = np.asarray(loss, dtype=float)

    def phi(level: float) -> float:
        return support_closed_form(p, accepted * (loss - level), radius)

    if phi(0.0) <= 1e-10:
        return 0.0
    lo, hi = 0.0, 1.0
    if phi(hi) > 1e-8:
        raise AssertionError("the support at risk level one must be nonpositive")
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if phi(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return hi


@dataclass(frozen=True)
class AuditSummary:
    support_checks: int
    root_evaluations: int
    lp_root_comparisons: int
    max_support_error: float
    max_root_error: float
    inclusion_checks: int


def run(seed: int = 20261110, trials: int = 120) -> AuditSummary:
    rng = np.random.default_rng(seed)
    max_support_error = 0.0
    max_root_error = 0.0
    support_checks = 0
    root_evaluations = 0
    inclusion_checks = 0

    for _ in range(trials):
        h = int(rng.integers(2, 9))
        p = rng.dirichlet(np.ones(h))
        f = rng.normal(size=h)
        radius = float(rng.uniform(0.0, 1.0))
        max_support_error = max(
            max_support_error,
            abs(support_closed_form(p, f, radius) - support_lp(p, f, radius)),
        )
        support_checks += 1

        # Geometric inclusions: U_rho(P) subset U_(rho+eta)(P_hat), and
        # U_(rho+eta)(P_hat) subset U_(rho+2eta)(P), on TV(P,P_hat)<=eta.
        p_hat = rng.dirichlet(np.ones(h))
        eta = tv(p, p_hat)
        rho = float(rng.uniform(0.0, 1.0 - eta))
        for _ in range(8):
            q = rng.dirichlet(np.ones(h))
            if tv(q, p) <= rho + 1e-12:
                assert tv(q, p_hat) <= rho + eta + 1e-10
            if tv(q, p_hat) <= rho + eta + 1e-12:
                assert tv(q, p) <= rho + 2.0 * eta + 1e-10
            inclusion_checks += 1

        accepted = rng.uniform(0.0, 1.0, size=h)
        loss = rng.uniform(0.0, 1.0, size=h)
        # This first check is intentionally against the independent LP below
        # for one fixed case; the random loop checks support identities.
        _ = robust_ratio_root(p, accepted, loss, radius)
        root_evaluations += 1

    p = np.array([0.2, 0.3, 0.5])
    accepted = np.array([1.0, 0.5, 0.75])
    loss = np.array([1.0, 0.0, 1.0])
    radius = 0.2

    def lp_root() -> float:
        def phi(level: float) -> float:
            return support_lp(p, accepted * (loss - level), radius)

        lo, hi = 0.0, 1.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if phi(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return hi

    max_root_error = abs(robust_ratio_root(p, accepted, loss, radius) - lp_root())
    lp_root_comparisons = 1
    return AuditSummary(
        support_checks=support_checks,
        root_evaluations=root_evaluations,
        lp_root_comparisons=lp_root_comparisons,
        max_support_error=max_support_error,
        max_root_error=max_root_error,
        inclusion_checks=inclusion_checks,
    )


if __name__ == "__main__":
    summary = run()
    print(summary)
    assert summary.max_support_error < 2e-8
    assert summary.max_root_error < 2e-7
