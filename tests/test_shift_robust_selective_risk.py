from experiments.shift_robust_selective_risk.run_study import (
    ALPHA,
    SHIFT_RADIUS,
    THRESHOLDS,
    choose,
    sample,
    stable_seed,
)


def test_selection_uses_independent_risk_and_coverage_bounds():
    n = 500_000
    accepted_errors = {0.0: 50_000, 0.25: 20_000, 0.5: 6_500, 0.75: 250, 1.0: 0, 1.5: 0, 2.0: 0}
    accepted = {0.0: n, 0.25: 350_000, 0.5: 250_000, 0.75: 200_000, 1.0: 100_000, 1.5: 50_000, 2.0: 10_000}
    rows = [
        {"threshold": theta, "errors": accepted_errors[theta], "accepted": accepted[theta], "n": n}
        for theta in THRESHOLDS
    ]
    chosen = choose(rows)
    assert chosen["nominal"]["threshold"] == 0.5
    assert chosen["robust"]["threshold"] == 0.75
    assert chosen["robust"]["tv_certificate_slack"] >= 0
    assert chosen["robust"]["coverage_lower"] > SHIFT_RADIUS
    assert chosen["alpha"] == ALPHA


def test_stage_seeds_are_stable_and_separated():
    assert stable_seed(7, "calibration", "env", 1) == stable_seed(7, "calibration", "env", 1)
    assert stable_seed(7, "calibration", "env", 1) != stable_seed(7, "confirmation", "env", 1)


def test_declared_distributions_are_reproducible_and_shape_consistent():
    for environment in ("GaussianMargin-v1", "ImbalancedMargin-v1"):
        for condition in ("nominal", "bounded_shift", "stress"):
            score_a, label_a = sample(environment, condition, 123, n=128)
            score_b, label_b = sample(environment, condition, 123, n=128)
            assert score_a.shape == label_a.shape == (128,)
            assert (score_a == score_b).all()
            assert (label_a == label_b).all()
