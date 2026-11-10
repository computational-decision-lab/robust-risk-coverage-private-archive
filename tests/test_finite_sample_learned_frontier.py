from __future__ import annotations

from theory.shift_robust_selective_risk_v3.run_finite_sample_learned_frontier import audit


def test_finite_sample_frontier_audit_has_valid_selected_rules() -> None:
    result = audit(seed=7, repetitions=40, n=2048)
    assert result["schema"] == "finite-sample-learned-frontier-audit-v1"
    assert result["pass_rate"] > 0.0
    assert result["risk_failure_rate_unconditional"] <= result["delta"]
    assert result["theorem_check"]["is_confirmatory"] is False


def test_population_frontier_values_are_bounded() -> None:
    result = audit(seed=8, repetitions=4, n=2048)
    assert all(0.0 <= x <= 1.0 for x in result["population_coverage"])
    assert all(0.0 <= x <= 1.0 for x in result["population_robust_risk"])
