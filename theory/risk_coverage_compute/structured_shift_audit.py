"""Finite-support audit for a coherent latent configuration shift.

The model in this module is deliberately small.  A unit has an atomic state
``x`` and a shared latent configuration ``g``.  The nominal law factorizes as

    P(g, x) = p[g] K[g, x],

and the structured deployment class changes only the latent weights ``p``:

    Q_w(g, x) = w[g] K[g, x],  TV(w, p) <= rho.

The same ``w`` is used for every action in a full potential-outcome slate.
This is a coherent configuration shift, not an independently perturbed law
for each action.  The exact support function is the ordinary finite-support TV
support applied to the group conditional means ``K @ f``.  The audit compares
that structured envelope with an unrestricted TV ball on the atomic slate.

This is a diagnostic and proof check.  It intentionally does not claim a new
TV-DRO theorem: the structured identity is a push-forward of the standard TV
support formula.  A strict gap against the unrestricted atomic ball only shows
that the declared structural assumption can reduce conservatism.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Callable

import numpy as np

from .finite_support_audit import (
    robust_ratio_root,
    support_closed_form,
    support_lp,
    tv,
)


Array = np.ndarray


def _as_probability_vector(values: Array, *, name: str) -> Array:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError(f"{name} must be a one-dimensional vector of size >= 2")
    if np.any(values < -1e-12) or not np.isclose(values.sum(), 1.0):
        raise ValueError(f"{name} must be nonnegative and sum to one")
    return np.maximum(values, 0.0)


def validate_kernel(kernel: Array) -> Array:
    """Validate and return a finite group-to-atom conditional kernel."""

    kernel = np.asarray(kernel, dtype=float)
    if kernel.ndim != 2 or min(kernel.shape) < 2:
        raise ValueError("kernel must have at least two groups and two atoms")
    if np.any(kernel < -1e-12) or not np.allclose(kernel.sum(axis=1), 1.0):
        raise ValueError("each kernel row must be nonnegative and sum to one")
    return np.maximum(kernel, 0.0)


def joint_distribution(group_probs: Array, kernel: Array) -> Array:
    """Return the atomic marginal induced by ``p[g] K[g, x]``."""

    p = _as_probability_vector(group_probs, name="group_probs")
    k = validate_kernel(kernel)
    if p.size != k.shape[0]:
        raise ValueError("group_probs and kernel have incompatible sizes")
    return p @ k


def group_conditional_mean(kernel: Array, values: Array) -> Array:
    """Compute one conditional mean per latent group."""

    k = validate_kernel(kernel)
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size != k.shape[1]:
        raise ValueError("values must have one entry per atomic state")
    return k @ values


def structured_support(
    group_probs: Array, kernel: Array, values: Array, radius: float
) -> float:
    """Exact support over coherent latent-weight shifts.

    The adversary changes only the group law.  Conditional means can therefore
    be used as the objective on the group simplex.
    """

    p = _as_probability_vector(group_probs, name="group_probs")
    means = group_conditional_mean(kernel, values)
    return support_closed_form(p, means, radius)


def structured_support_lp(
    group_probs: Array, kernel: Array, values: Array, radius: float
) -> float:
    """LP version of :func:`structured_support` used by the audit."""

    p = _as_probability_vector(group_probs, name="group_probs")
    means = group_conditional_mean(kernel, values)
    return support_lp(p, means, radius)


def atomic_support(
    group_probs: Array, kernel: Array, values: Array, radius: float
) -> float:
    """Support over the unrestricted TV ball on atomic states."""

    p_joint = joint_distribution(group_probs, kernel)
    return support_closed_form(p_joint, np.asarray(values, dtype=float), radius)


def coherent_joint_distribution(
    group_probs: Array, kernel: Array, shifted_group_probs: Array
) -> Array:
    """Construct a coherent shifted atomic law with frozen conditionals."""

    p = _as_probability_vector(group_probs, name="group_probs")
    w = _as_probability_vector(shifted_group_probs, name="shifted_group_probs")
    k = validate_kernel(kernel)
    if p.size != w.size or p.size != k.shape[0]:
        raise ValueError("group probabilities and kernel have incompatible sizes")
    return w @ k


def _root_from_support(
    support: Callable[[Array], float],
    accepted: Array,
    loss: Array,
    *,
    positive_coverage: float,
    radius: float,
) -> float:
    """Solve the TV support root for a fixed bounded-loss policy."""

    accepted = np.asarray(accepted, dtype=float)
    loss = np.asarray(loss, dtype=float)
    if accepted.shape != loss.shape:
        raise ValueError("accepted and loss must have the same shape")
    if np.any(accepted < -1e-12) or np.any(accepted > 1.0 + 1e-12):
        raise ValueError("accepted must lie in [0, 1]")
    if np.any(loss < -1e-12) or np.any(loss > 1.0 + 1e-12):
        raise ValueError("loss must lie in [0, 1]")
    if not 0.0 <= radius <= 1.0:
        raise ValueError("radius must lie in [0, 1]")
    if positive_coverage <= radius + 1e-12:
        raise ValueError("nominal coverage must exceed radius for a universal root")

    def phi(level: float) -> float:
        return support(accepted * (loss - level))

    if phi(0.0) <= 1e-12:
        return 0.0
    if phi(1.0) > 1e-10:
        raise AssertionError("support at loss level one must be nonpositive")
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if phi(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return hi


def structured_ratio_root(
    group_probs: Array,
    kernel: Array,
    accepted: Array,
    loss: Array,
    radius: float,
) -> float:
    """Exact conditional-risk root under the coherent latent shift class."""

    p = _as_probability_vector(group_probs, name="group_probs")
    k = validate_kernel(kernel)
    p_joint = joint_distribution(p, k)
    accepted = np.asarray(accepted, dtype=float)
    loss = np.asarray(loss, dtype=float)
    if accepted.size != p_joint.size or loss.size != p_joint.size:
        raise ValueError("policy vectors must have one entry per atomic state")
    coverage = float(np.dot(p_joint, accepted))
    return _root_from_support(
        lambda values: structured_support(p, k, values, radius),
        accepted,
        loss,
        positive_coverage=coverage,
        radius=radius,
    )


def atomic_ratio_root(
    group_probs: Array,
    kernel: Array,
    accepted: Array,
    loss: Array,
    radius: float,
) -> float:
    """Exact conditional-risk root under the unrestricted atomic TV ball."""

    p_joint = joint_distribution(group_probs, kernel)
    accepted = np.asarray(accepted, dtype=float)
    loss = np.asarray(loss, dtype=float)
    if accepted.size != p_joint.size or loss.size != p_joint.size:
        raise ValueError("policy vectors must have one entry per atomic state")
    coverage = float(np.dot(p_joint, accepted))
    if coverage <= radius + 1e-12:
        raise ValueError("nominal coverage must exceed radius for a universal root")
    return robust_ratio_root(p_joint, accepted, loss, radius)


def structured_coverage_lower(
    group_probs: Array, kernel: Array, accepted: Array, radius: float
) -> float:
    """Worst-case completion under coherent shifts."""

    p = _as_probability_vector(group_probs, name="group_probs")
    return -structured_support(p, kernel, -np.asarray(accepted, dtype=float), radius)


def atomic_coverage_lower(
    group_probs: Array, kernel: Array, accepted: Array, radius: float
) -> float:
    """Worst-case completion under unrestricted atomic TV shifts."""

    p_joint = joint_distribution(group_probs, kernel)
    return -support_closed_form(p_joint, -np.asarray(accepted, dtype=float), radius)


@dataclass(frozen=True)
class StructuredShiftSummary:
    """Results from the finite-support coherent-shift diagnostic."""

    schema: str
    seed: int
    trials: int
    support_checks: int
    risk_checks: int
    coverage_checks: int
    strict_risk_gap_count: int
    strict_coverage_gap_count: int
    max_support_lp_error: float
    max_structured_minus_atomic_risk: float
    max_atomic_minus_structured_coverage: float
    fixed_structured_risk: float
    fixed_atomic_risk: float
    fixed_structured_coverage: float
    fixed_atomic_coverage: float
    novelty_status: str


def _fixed_configuration_case() -> tuple[Array, Array, Array, Array, float]:
    """A small configuration-shift case with a strict risk gap."""

    group_probs = np.array([0.8, 0.2])
    # Two disjoint prompt/outcome atoms per configuration. The conditional law
    # is frozen under deployment; only the configuration mixture may change.
    kernel = np.array(
        [[0.9, 0.1, 0.0, 0.0], [0.0, 0.0, 0.2, 0.8]], dtype=float
    )
    accepted = np.array([1.0, 1.0, 1.0, 0.0])
    loss = np.array([0.0, 1.0, 0.2, 1.0])
    radius = 0.2
    return group_probs, kernel, accepted, loss, radius


def run(seed: int = 20261110, trials: int = 160) -> StructuredShiftSummary:
    """Run LP, inclusion, and strict-gap checks on finite synthetic slates."""

    if trials <= 0:
        raise ValueError("trials must be positive")
    rng = np.random.default_rng(seed)
    max_support_lp_error = 0.0
    max_structured_minus_atomic_risk = -np.inf
    max_atomic_minus_structured_coverage = -np.inf
    strict_risk_gap_count = 0
    strict_coverage_gap_count = 0
    support_checks = 0
    risk_checks = 0
    coverage_checks = 0

    # The group support identity is checked on arbitrary bounded functions,
    # not only on losses, so the structured root is covered by the same test.
    for _ in range(trials):
        groups = int(rng.integers(2, 6))
        atoms_per_group = int(rng.integers(2, 5))
        p = rng.dirichlet(np.ones(groups))
        kernel = rng.dirichlet(np.ones(atoms_per_group), size=groups)
        values = rng.uniform(-1.0, 1.0, size=atoms_per_group)
        radius = float(rng.uniform(0.0, 0.45))
        closed = structured_support(p, kernel, values, radius)
        lp = structured_support_lp(p, kernel, values, radius)
        max_support_lp_error = max(max_support_lp_error, abs(closed - lp))
        support_checks += 1

        accepted = (rng.uniform(size=atoms_per_group) < 0.72).astype(float)
        loss = rng.uniform(size=atoms_per_group)
        p_joint = joint_distribution(p, kernel)
        nominal_coverage = float(np.dot(p_joint, accepted))
        if nominal_coverage <= 1e-12:
            # A policy that never completes has no conditional-risk root. The
            # production procedure must return NO_CERTIFICATE; for this audit,
            # replace it with a positive-coverage policy so the root identity
            # is tested separately from the boundary behavior.
            accepted[int(np.argmax(p_joint))] = 1.0
            nominal_coverage = float(np.dot(p_joint, accepted))
        # Keep the universal positive-coverage condition explicit.
        radius = min(radius, 0.45 * nominal_coverage)
        structured_risk = structured_ratio_root(p, kernel, accepted, loss, radius)
        atomic_risk = atomic_ratio_root(p, kernel, accepted, loss, radius)
        max_structured_minus_atomic_risk = max(
            max_structured_minus_atomic_risk, structured_risk - atomic_risk
        )
        if atomic_risk - structured_risk > 1e-8:
            strict_risk_gap_count += 1
        risk_checks += 1

        structured_coverage = structured_coverage_lower(p, kernel, accepted, radius)
        atomic_coverage = atomic_coverage_lower(p, kernel, accepted, radius)
        max_atomic_minus_structured_coverage = max(
            max_atomic_minus_structured_coverage,
            atomic_coverage - structured_coverage,
        )
        if structured_coverage - atomic_coverage > 1e-8:
            strict_coverage_gap_count += 1
        coverage_checks += 1

        # A coherent draw stays inside the unrestricted atomic TV ball by TV
        # contraction through the fixed conditional kernel. Equality need not
        # hold when different latent groups have overlapping atom laws.
        shifted = rng.dirichlet(np.ones(groups))
        w_tv = tv(p, shifted)
        q = coherent_joint_distribution(p, kernel, shifted)
        p_joint = joint_distribution(p, kernel)
        assert tv(p_joint, q) <= w_tv + 2e-10

    p, kernel, accepted, loss, radius = _fixed_configuration_case()
    fixed_structured_risk = structured_ratio_root(p, kernel, accepted, loss, radius)
    fixed_atomic_risk = atomic_ratio_root(p, kernel, accepted, loss, radius)
    fixed_structured_coverage = structured_coverage_lower(p, kernel, accepted, radius)
    fixed_atomic_coverage = atomic_coverage_lower(p, kernel, accepted, radius)
    return StructuredShiftSummary(
        schema="coherent-latent-configuration-shift-audit-v1",
        seed=seed,
        trials=trials,
        support_checks=support_checks,
        risk_checks=risk_checks,
        coverage_checks=coverage_checks,
        strict_risk_gap_count=strict_risk_gap_count,
        strict_coverage_gap_count=strict_coverage_gap_count,
        max_support_lp_error=max_support_lp_error,
        max_structured_minus_atomic_risk=max_structured_minus_atomic_risk,
        max_atomic_minus_structured_coverage=max_atomic_minus_structured_coverage,
        fixed_structured_risk=fixed_structured_risk,
        fixed_atomic_risk=fixed_atomic_risk,
        fixed_structured_coverage=fixed_structured_coverage,
        fixed_atomic_coverage=fixed_atomic_coverage,
        novelty_status="DIAGNOSTIC_STANDARD_PUSHFORWARD_TV_DRO",
    )


if __name__ == "__main__":
    result = run()
    print(json.dumps(asdict(result), indent=2, sort_keys=True))
    assert result.max_support_lp_error < 2e-8
    assert result.max_structured_minus_atomic_risk <= 2e-8
    assert result.max_atomic_minus_structured_coverage <= 2e-8
    assert result.strict_risk_gap_count > 0
    assert result.fixed_atomic_risk > result.fixed_structured_risk + 1e-6
