from __future__ import annotations

import numpy as np
import pytest

from experiments.shift_robust_selective_risk.run_learned_score_extension import (
    bound_rows,
    sample,
    stable_seed,
    summarize,
)


@pytest.mark.parametrize("environment", ["GaussianMargin-v1", "ImbalancedMargin-v1"])
def test_stage_specific_sampling_is_deterministic_and_separated(environment):
    first = sample(environment, "nominal", stable_seed(7, "cal", environment), 512)
    replay = sample(environment, "nominal", stable_seed(7, "cal", environment), 512)
    other_stage = sample(environment, "nominal", stable_seed(7, "test", environment), 512)

    assert np.array_equal(first[0], replay[0])
    assert np.array_equal(first[1], replay[1])
    assert not np.array_equal(first[0], other_stage[0])


def test_bounded_shift_is_a_sampled_contamination_and_stress_is_distinct():
    mixed = sample("GaussianMargin-v1", "bounded_shift", 19, 1000)
    stress = sample("GaussianMargin-v1", "stress", 20, 1000)

    assert mixed[0].shape == stress[0].shape == (1000,)
    assert set(np.unique(mixed[1])) <= {0, 1}
    assert not np.array_equal(mixed[0], stress[0])


def test_finite_grid_bounds_cover_every_threshold_and_no_certificate_is_undefined():
    scores = np.linspace(-5.0, 5.0, 1000)
    labels = (scores > 0).astype(np.int8)
    rows = bound_rows(scores, labels)
    assert len(rows) == 9
    assert rows[-1]["threshold"] == 4.0
    no_update = summarize(scores, labels, None)
    assert no_update["coverage"] == 0.0
    assert no_update["selective_risk"] is None
    assert no_update["selective_risk_upper_simultaneous"] is None
