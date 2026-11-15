import numpy as np

from experiments.shift_robust_selective_risk.audit_public_benchmark_extension import (
    draw_indices,
    radius,
)
from experiments.shift_robust_selective_risk.run_public_benchmark_extension import (
    summarize_curve,
)


def test_radius_and_risk_coverage_identity():
    assert radius(144, 100_000) > 0
    labels = np.array([0, 1, 0, 1, 1, 0], dtype=np.int8)
    scores = np.array([-2.0, 2.0, 0.3, -0.4, 1.2, -1.0])

    rows = summarize_curve(scores, labels, eps=0.01)
    for row in rows:
        if row["coverage"] > 0:
            assert np.isclose(
                row["error_mass"],
                row["coverage"] * row["selective_risk"],
            )


def test_declared_shift_draws_are_reproducible_and_stay_in_stress_pool():
    evaluation_rows = np.arange(200, dtype=np.int64) + 1000
    labels = np.tile(np.array([0, 1], dtype=np.int8), 100)
    wilderness = np.zeros(200, dtype=bool)
    wilderness[::4] = True
    n = 20_000

    first = draw_indices(
        evaluation_rows, labels, wilderness, "Wilderness_Area_1", 0.10, n, 31
    )
    second = draw_indices(
        evaluation_rows, labels, wilderness, "Wilderness_Area_1", 0.10, n, 31
    )
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    positions, shifted = first
    assert np.all(wilderness[positions[shifted == 1]])
    assert abs(float(shifted.mean()) - 0.10) < 0.01

    positions, shifted = draw_indices(
        evaluation_rows, labels, wilderness, "LabelPrior70", 0.10, n, 32
    )
    assert abs(float(shifted.mean()) - 0.10) < 0.01
    assert abs(float(labels[positions[shifted == 0]].mean()) - 0.5) < 0.02
    assert abs(float(labels[positions[shifted == 1]].mean()) - 0.70) < 0.02
