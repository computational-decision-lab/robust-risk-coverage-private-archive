from __future__ import annotations

import numpy as np
import pytest

from theory.risk_coverage_compute import (
    NO_CERTIFICATE,
    RoutingPolicy,
    empirical_frontier,
    empirical_frontier_from_counts,
    robust_cost,
    robust_coverage,
    robust_selective_risk,
    solve_frontier,
    tv_distance,
    tv_support,
    weissman_radius,
)


def test_tv_support_and_binary_risk_reduce_to_known_formulas() -> None:
    p = np.array([0.2, 0.3, 0.5])
    assert abs(tv_support(p, np.array([0.0, 1.0, 2.0]), 0.2) - 1.7) < 1e-12

    accepted = np.array([1.0, 1.0, 0.0])
    loss = np.array([1.0, 0.0, 0.0])
    # b=0.2, c=0.5, hence (b+rho)/c=0.6; worst-case coverage is c-rho.
    assert abs(robust_selective_risk(p, accepted, loss, 0.1) - 0.6) < 1e-8
    assert abs(robust_coverage(p, accepted, 0.1) - 0.4) < 1e-12


def test_frontier_selects_highest_coverage_feasible_route() -> None:
    p = np.array([0.25, 0.25, 0.5])
    policies = [
        RoutingPolicy("cheap", [1, 1, 0], [0, 0, 0], [0.1, 0.1, 0.1]),
        RoutingPolicy("wide", [1, 1, 1], [0, 0, 0.5], [0.8, 0.8, 0.8]),
    ]
    result = solve_frontier(
        p,
        policies,
        radius=0.0,
        risk_budget=0.2,
        compute_budget=0.5,
    )
    assert result.status == "CERTIFIED"
    assert result.policy == 0
    assert result.robust_coverage == 0.5
    assert result.robust_cost == 0.1


def test_no_certificate_is_explicit_for_empty_or_zero_coverage_frontier() -> None:
    p = np.array([0.5, 0.5])
    policies = [RoutingPolicy("unsafe", [1, 1], [1, 0], [0.1, 0.1])]
    result = solve_frontier(
        p,
        policies,
        radius=0.0,
        risk_budget=0.05,
        compute_budget=1.0,
    )
    assert result.status == NO_CERTIFICATE
    assert result.policy == NO_CERTIFICATE
    assert robust_selective_risk(p, [0, 0], [0, 0], 0.0) == NO_CERTIFICATE


def test_empirical_frontier_uses_declared_support_and_weissman_radius() -> None:
    policies = [
        RoutingPolicy("safe", [1, 0, 0], [0, 0, 0], [0.2, 0.2, 0.2]),
        RoutingPolicy("unsafe", [1, 1, 1], [0, 1, 1], [0.2, 0.2, 0.2]),
    ]
    result = empirical_frontier_from_counts(
        np.array([90, 10, 0]),
        policies,
        radius=0.0,
        risk_budget=0.05,
        compute_budget=0.5,
        delta=0.05,
    )
    assert result.eta is not None and 0.0 < result.eta <= 1.0
    assert result.radius == min(1.0, result.eta)
    assert result.status == "CERTIFIED"
    assert result.policy == 0


def test_empirical_frontier_inflates_radius_and_certifies_true_radius() -> None:
    p = np.array([0.8, 0.15, 0.05])
    policies = [
        RoutingPolicy("selective", [1, 1, 0], [0.0, 0.0, 1.0], [0.1, 0.2, 0.9]),
        RoutingPolicy("all", [1, 1, 1], [0.0, 0.3, 0.9], [0.2, 0.2, 0.2]),
    ]
    # The generator exercises the public samples API.  Its exact histogram is
    # p, so it lies in every valid Weissman confidence event around p.
    samples = (state for state, count in enumerate([800, 150, 50]) for _ in range(count))
    result = empirical_frontier(
        samples,
        support_size=3,
        policies=policies,
        radius=0.01,
        risk_budget=0.05,
        compute_budget=0.4,
        delta=0.05,
    )
    assert result.status == "CERTIFIED"
    assert result.policy == 0
    assert result.radius == min(1.0, 0.01 + result.eta)
    assert tv_distance(result.center, p) == 0.0
    true_risk = robust_selective_risk(p, policies[result.policy].accepted, policies[result.policy].loss, 0.01)
    true_cost = robust_cost(p, policies[result.policy].cost, 0.01)
    true_coverage = robust_coverage(p, policies[result.policy].accepted, 0.01)
    assert true_risk != NO_CERTIFICATE and true_risk <= 0.05
    assert true_cost <= 0.4
    assert result.robust_coverage <= true_coverage + 1e-12


def test_policy_outcomes_are_copied_and_read_only() -> None:
    accepted = np.array([1.0, 0.0])
    policy = RoutingPolicy("frozen", accepted, [0.2, 0.8], [0.1, 0.9])
    accepted[0] = 0.0
    assert policy.accepted.tolist() == [1.0, 0.0]
    assert not policy.accepted.flags.writeable


def test_cost_is_a_tv_support_and_weissman_radius_is_clipped() -> None:
    p = np.array([0.5, 0.5])
    assert abs(robust_cost(p, [0.2, 0.8], 0.25) - 0.65) < 1e-12
    # For H=2, log(2**H - 2) = log(2), not log(2**H - 1).
    expected = np.sqrt(np.log(2.0 / 0.05) / 20.0)
    assert weissman_radius(2, 10, 0.05) == pytest.approx(expected)
    assert weissman_radius(2, 1, 0.05) == 1.0
