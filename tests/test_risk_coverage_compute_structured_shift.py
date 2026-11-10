from __future__ import annotations

import numpy as np
import pytest

from theory.risk_coverage_compute.structured_shift_audit import (
    atomic_coverage_lower,
    atomic_ratio_root,
    coherent_joint_distribution,
    joint_distribution,
    run,
    structured_coverage_lower,
    structured_ratio_root,
    structured_support,
    structured_support_lp,
    tv,
)


def test_coherent_shift_audit_is_explicitly_diagnostic() -> None:
    result = run(seed=17, trials=36)
    assert result.schema == "coherent-latent-configuration-shift-audit-v1"
    assert result.novelty_status == "DIAGNOSTIC_STANDARD_PUSHFORWARD_TV_DRO"
    assert result.max_support_lp_error < 2e-8
    assert result.max_structured_minus_atomic_risk <= 2e-8
    assert result.max_atomic_minus_structured_coverage <= 2e-8
    assert result.strict_risk_gap_count > 0
    assert result.strict_coverage_gap_count > 0


def test_frozen_kernel_gives_tv_contraction_and_structured_gap() -> None:
    p = np.array([0.8, 0.2])
    kernel = np.array([[0.9, 0.1, 0.0, 0.0], [0.0, 0.0, 0.2, 0.8]])
    shifted = np.array([0.55, 0.45])
    p_joint = joint_distribution(p, kernel)
    q_joint = coherent_joint_distribution(p, kernel, shifted)
    assert tv(q_joint, p_joint) <= tv(shifted, p) + 1e-12

    values = np.array([0.0, 1.0, 0.2, 1.0])
    assert structured_support(p, kernel, values, 0.2) == pytest.approx(
        structured_support_lp(p, kernel, values, 0.2)
    )

    accepted = np.array([1.0, 1.0, 1.0, 0.0])
    loss = values
    structured_risk = structured_ratio_root(p, kernel, accepted, loss, 0.2)
    atomic_risk = atomic_ratio_root(p, kernel, accepted, loss, 0.2)

    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if structured_support_lp(
            p, kernel, accepted * (loss - mid), 0.2
        ) > 0.0:
            lo = mid
        else:
            hi = mid
    assert structured_risk == pytest.approx(hi, abs=2e-8)
    assert structured_risk < atomic_risk
    assert structured_coverage_lower(p, kernel, accepted, 0.2) > atomic_coverage_lower(
        p, kernel, accepted, 0.2
    )


def test_zero_completion_has_no_conditional_risk_root() -> None:
    p = np.array([0.6, 0.4])
    kernel = np.array([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="nominal coverage"):
        structured_ratio_root(
            p,
            kernel,
            accepted=np.zeros(2),
            loss=np.array([0.0, 1.0]),
            radius=0.1,
        )
