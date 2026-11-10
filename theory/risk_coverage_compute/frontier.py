"""Finite-support risk--coverage--compute certification.

This module implements the finite-alphabet part of the prospective
Risk--Coverage--Compute proposal.  It deliberately operates on a complete,
unit-level outcome slate: every policy supplies its completion indicator,
loss, and normalized cost at each support point.  The policy class and the
support are therefore fixed before calibration.

The empirical routine uses a Weissman finite-alphabet confidence radius and
optimizes the exact TV-ball frontier around the empirical histogram.  It is a
certification utility, not an estimator of an arbitrary high-dimensional TV
distance and not an off-policy estimator from chosen-action-only logs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np


# A string makes the failure state easy to serialize in result records.
NO_CERTIFICATE = "NO_CERTIFICATE"


def _as_vector(value: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional vector")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _check_probability(p: Sequence[float] | np.ndarray) -> np.ndarray:
    array = _as_vector(p, name="p")
    if np.any(array < -1e-12):
        raise ValueError("p must be non-negative")
    total = float(array.sum())
    if abs(total - 1.0) > 1e-10:
        raise ValueError(f"p must sum to one, got {total}")
    # Suppress tiny negative values caused by a caller's floating arithmetic.
    return np.maximum(array, 0.0) / total


def _check_radius(radius: float, *, name: str = "radius") -> float:
    radius = float(radius)
    if not math.isfinite(radius) or radius < 0.0 or radius > 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")
    return radius


def _check_unit_interval(value: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    array = _as_vector(value, name=name)
    if np.any(array < -1e-12) or np.any(array > 1.0 + 1e-12):
        raise ValueError(f"{name} must lie in [0, 1]")
    return np.clip(array, 0.0, 1.0)


def tv_distance(p: Sequence[float] | np.ndarray, q: Sequence[float] | np.ndarray) -> float:
    """Return total variation distance ``0.5 * ||p-q||_1``."""

    p_array = _check_probability(p)
    q_array = _check_probability(q)
    if p_array.shape != q_array.shape:
        raise ValueError("p and q must have the same support size")
    return float(0.5 * np.abs(p_array - q_array).sum())


def tv_support(
    p: Sequence[float] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    radius: float,
) -> float:
    """Compute ``sup_{TV(q,p)<=radius} E_q[values]`` exactly.

    On a finite alphabet, the optimizer removes probability mass from the
    lowest-valued support points and places the same mass on a maximizer.
    Ties are harmless, and the expression remains valid for arbitrary bounded
    real-valued ``values`` (not only losses in ``[0, 1]``).
    """

    p_array = _check_probability(p)
    values_array = _as_vector(values, name="values")
    if p_array.shape != values_array.shape:
        raise ValueError("p and values must have the same support size")
    radius = _check_radius(radius)

    order = np.argsort(values_array, kind="stable")
    remaining = radius
    removed = 0.0
    for index in order:
        if remaining <= 1e-15:
            break
        amount = min(remaining, float(p_array[index]))
        removed += amount * float(values_array[index])
        remaining -= amount
    # The probability vector is normalized, so all radius mass is removable
    # (up to floating point noise) even when some support probabilities are 0.
    if remaining > 1e-10:
        raise RuntimeError("failed to remove the requested TV mass")
    result = float(np.dot(p_array, values_array) + radius * np.max(values_array) - removed)
    # A support function cannot exceed the pointwise maximum.  Clipping only
    # absorbs roundoff at degenerate radii; it does not change the formula.
    return min(float(np.max(values_array)), max(float(np.min(values_array)), result))


def robust_coverage(
    p: Sequence[float] | np.ndarray,
    accepted: Sequence[float] | np.ndarray,
    radius: float,
) -> float:
    """Return the exact worst-case acceptance probability in a TV ball."""

    accepted_array = _check_unit_interval(accepted, name="accepted")
    return float(-tv_support(p, -accepted_array, radius))


def robust_cost(
    p: Sequence[float] | np.ndarray,
    cost: Sequence[float] | np.ndarray,
    radius: float,
) -> float:
    """Return the exact worst-case normalized compute cost in a TV ball."""

    cost_array = _check_unit_interval(cost, name="cost")
    return tv_support(p, cost_array, radius)


def robust_selective_risk(
    p: Sequence[float] | np.ndarray,
    accepted: Sequence[float] | np.ndarray,
    loss: Sequence[float] | np.ndarray,
    radius: float,
    *,
    tolerance: float = 1e-10,
    iterations: int = 80,
) -> float | str:
    """Return the exact TV-robust conditional loss, or ``NO_CERTIFICATE``.

    The ratio is defined over laws in the TV ball with positive acceptance
    probability.  A universal conditional-risk certificate additionally needs
    positive acceptance under every law in the ball; this routine returns
    ``NO_CERTIFICATE`` when the exact worst-case coverage is non-positive.
    """

    accepted_array = _check_unit_interval(accepted, name="accepted")
    loss_array = _check_unit_interval(loss, name="loss")
    if accepted_array.shape != loss_array.shape:
        raise ValueError("accepted and loss must have the same support size")
    radius = _check_radius(radius)
    if robust_coverage(p, accepted_array, radius) <= tolerance:
        return NO_CERTIFICATE

    def phi(level: float) -> float:
        return tv_support(p, accepted_array * (loss_array - level), radius)

    if phi(0.0) <= tolerance:
        return 0.0
    # Since loss is in [0, 1], A*(L-1) is pointwise non-positive.
    if phi(1.0) > tolerance:
        raise RuntimeError("TV support root is outside the bounded loss interval")
    lo, hi = 0.0, 1.0
    for _ in range(int(iterations)):
        mid = 0.5 * (lo + hi)
        if phi(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return float(hi)


@dataclass(frozen=True)
class RoutingPolicy:
    """Potential outcomes for one deterministic finite-support route.

    ``accepted``, ``loss``, and ``cost`` are vectors over the same known
    support.  Costs must already be normalized to ``[0, 1]``.
    """

    name: str
    accepted: np.ndarray
    loss: np.ndarray
    cost: np.ndarray

    def __post_init__(self) -> None:
        accepted = _check_unit_interval(self.accepted, name="accepted")
        loss = _check_unit_interval(self.loss, name="loss")
        cost = _check_unit_interval(self.cost, name="cost")
        if accepted.shape != loss.shape or accepted.shape != cost.shape:
            raise ValueError("policy outcome vectors must have equal support size")
        if not str(self.name):
            raise ValueError("policy name must be non-empty")
        # Frozen dataclasses do not protect the mutable array contents.  Copy
        # and mark read-only so a result cannot silently change after fitting.
        for field, value in (("accepted", accepted), ("loss", loss), ("cost", cost)):
            value = np.array(value, dtype=float, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, field, value)


@dataclass(frozen=True)
class FrontierResult:
    """Serializable result of an exact or empirical frontier solve."""

    status: str
    policy: int | str
    robust_coverage: float | None
    robust_risk: float | str | None
    robust_cost: float | None
    radius: float
    center: np.ndarray
    feasible_indices: tuple[int, ...]
    eta: float | None = None
    message: str = ""

    @property
    def certified(self) -> bool:
        return self.status == "CERTIFIED"


def _validate_policies(policies: Sequence[RoutingPolicy]) -> tuple[RoutingPolicy, ...]:
    policies = tuple(policies)
    if not policies:
        raise ValueError("at least one policy is required")
    support_size = policies[0].accepted.size
    if any(policy.accepted.size != support_size for policy in policies):
        raise ValueError("all policies must use the same support size")
    return policies


def solve_frontier(
    p: Sequence[float] | np.ndarray,
    policies: Sequence[RoutingPolicy],
    *,
    radius: float,
    risk_budget: float,
    compute_budget: float,
    tolerance: float = 1e-9,
    eta: float | None = None,
) -> FrontierResult:
    """Optimize robust coverage over a fixed finite policy class.

    A policy is feasible when its exact TV-robust conditional loss is at most
    ``risk_budget``, its exact robust cost is at most ``compute_budget``, and
    robust coverage is positive.  Empty feasible sets return
    ``policy=NO_CERTIFICATE`` rather than silently selecting an unsafe route.
    """

    p_array = _check_probability(p)
    policies = _validate_policies(policies)
    if p_array.size != policies[0].accepted.size:
        raise ValueError("p and policy vectors must have the same support size")
    radius = _check_radius(radius)
    risk_budget = float(risk_budget)
    compute_budget = float(compute_budget)
    if not 0.0 <= risk_budget <= 1.0:
        raise ValueError("risk_budget must lie in [0, 1]")
    if not 0.0 <= compute_budget <= 1.0:
        raise ValueError("compute_budget must lie in [0, 1]")

    feasible: list[int] = []
    metrics: dict[int, tuple[float, float, float]] = {}
    for index, policy in enumerate(policies):
        coverage = robust_coverage(p_array, policy.accepted, radius)
        risk = robust_selective_risk(p_array, policy.accepted, policy.loss, radius)
        cost = robust_cost(p_array, policy.cost, radius)
        if risk == NO_CERTIFICATE:
            continue
        metrics[index] = (coverage, float(risk), cost)
        if (
            coverage > tolerance
            and float(risk) <= risk_budget + tolerance
            and cost <= compute_budget + tolerance
        ):
            feasible.append(index)

    if not feasible:
        return FrontierResult(
            status=NO_CERTIFICATE,
            policy=NO_CERTIFICATE,
            robust_coverage=None,
            robust_risk=None,
            robust_cost=None,
            radius=radius,
            center=p_array.copy(),
            feasible_indices=(),
            eta=eta,
            message="no policy satisfies the robust risk, coverage, and cost constraints",
        )

    # Coverage is primary; lower robust cost and then original policy order
    # provide deterministic tie breaking.
    selected = max(feasible, key=lambda i: (metrics[i][0], -metrics[i][2], -i))
    coverage, risk, cost = metrics[selected]
    return FrontierResult(
        status="CERTIFIED",
        policy=selected,
        robust_coverage=coverage,
        robust_risk=risk,
        robust_cost=cost,
        radius=radius,
        center=p_array.copy(),
        feasible_indices=tuple(feasible),
        eta=eta,
        message="selected policy is feasible for the supplied TV ball",
    )


def weissman_radius(support_size: int, sample_size: int, delta: float) -> float:
    """Return the finite-alphabet empirical-TV confidence radius.

    This is the standard Weissman-style bound
    ``sqrt(log((2**H - 2)/delta)/(2n))``, clipped at one.  The support must be
    known in advance; it is not inferred from observed categories.
    """

    support_size = int(support_size)
    sample_size = int(sample_size)
    delta = float(delta)
    if support_size < 2:
        raise ValueError("support_size must be at least 2")
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie in (0, 1)")
    # log(2**H - 2) computed without overflowing for moderately large H.
    # The ``-2`` term is the finite-alphabet Weissman constant; using ``-1``
    # would unnecessarily inflate the radius for every support of size >= 2.
    log_count = support_size * math.log(2.0) + math.log1p(
        -2.0 * math.exp(-support_size * math.log(2.0))
    )
    value = math.sqrt(max(0.0, log_count - math.log(delta)) / (2.0 * sample_size))
    return min(1.0, value)


def empirical_distribution(samples: Iterable[int], support_size: int) -> np.ndarray:
    """Build an empirical histogram over a predeclared finite support."""

    support_size = int(support_size)
    if support_size < 1:
        raise ValueError("support_size must be positive")
    values = np.asarray(list(samples))
    if values.ndim != 1 or values.size == 0:
        raise ValueError("samples must be a non-empty one-dimensional iterable")
    if not np.issubdtype(values.dtype, np.integer):
        if not np.all(np.equal(values, np.floor(values))):
            raise ValueError("sample support indices must be integers")
        values = values.astype(int)
    values = values.astype(int)
    if np.any(values < 0) or np.any(values >= support_size):
        raise ValueError("sample support index outside the declared alphabet")
    counts = np.bincount(values, minlength=support_size).astype(float)
    return counts / float(values.size)


def empirical_frontier(
    samples: Iterable[int],
    support_size: int,
    policies: Sequence[RoutingPolicy],
    *,
    radius: float,
    risk_budget: float,
    compute_budget: float,
    delta: float,
    tolerance: float = 1e-9,
) -> FrontierResult:
    """Select a policy using an empirical finite-support TV certificate.

    On the Weissman event, the true radius-``radius`` ball is contained in the
    empirical ball with radius ``radius + eta``.  Therefore the returned
    policy is certified at the declared true radius when the support model and
    iid unit-level assumptions hold.  The optimized empirical coverage is a
    conservative certified lower bound on true robust coverage.
    """

    sample_values = list(samples)
    p_hat = empirical_distribution(sample_values, support_size)
    eta = weissman_radius(support_size, len(sample_values), delta)
    radius_empirical = min(1.0, _check_radius(radius) + eta)
    return solve_frontier(
        p_hat,
        policies,
        radius=radius_empirical,
        risk_budget=risk_budget,
        compute_budget=compute_budget,
        tolerance=tolerance,
        eta=eta,
    )


def empirical_frontier_from_counts(
    counts: Sequence[int] | np.ndarray,
    policies: Sequence[RoutingPolicy],
    *,
    radius: float,
    risk_budget: float,
    compute_budget: float,
    delta: float,
    tolerance: float = 1e-9,
) -> FrontierResult:
    """Histogram-based variant that avoids consuming a sample iterator."""

    counts_array = np.asarray(counts)
    if counts_array.ndim != 1 or counts_array.size < 2:
        raise ValueError("counts must be a one-dimensional vector of length >= 2")
    if np.any(counts_array < 0) or not np.all(np.equal(counts_array, np.floor(counts_array))):
        raise ValueError("counts must be non-negative integers")
    sample_size = int(counts_array.sum())
    if sample_size <= 0:
        raise ValueError("counts must contain at least one sample")
    p_hat = counts_array.astype(float) / sample_size
    eta = weissman_radius(counts_array.size, sample_size, delta)
    return solve_frontier(
        p_hat,
        policies,
        radius=min(1.0, _check_radius(radius) + eta),
        risk_budget=risk_budget,
        compute_budget=compute_budget,
        tolerance=tolerance,
        eta=eta,
    )


# Descriptive aliases keep the module convenient for callers that use the
# terminology from the proposal while preserving one implementation.
support_function = tv_support
support_closed_form = tv_support
robust_risk = robust_selective_risk
finite_support_frontier = solve_frontier
