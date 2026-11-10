"""Finite-support checks for the uniform TV certificate/oracle inequality.

This is a proof check, not a paper experiment.  It enumerates random finite
score/error populations and calibration samples.  Whenever the simultaneous
one-sided empirical deviations used by Theorem 2 hold, it verifies (i) every
empirically passing threshold has the stated population TV-risk guarantee and
(ii) every population threshold with the registered margin passes and is
covered by the empirical-coverage oracle inequality.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Summary:
    trials: int
    event_trials: int
    passing_threshold_checks: int
    oracle_checks: int
    max_risk_excess: float
    max_oracle_shortfall: float
    max_gate_slack_violation: float


def _thresholds(scores: np.ndarray) -> np.ndarray:
    """Represent all distinct tail sets of a finite score population."""
    unique = np.unique(scores)
    # The empty tail is included only to exercise the undefined-risk boundary;
    # it can never pass the empirical certificate when epsilon > 0.
    return np.r_[0.0, unique, np.nextafter(float(unique[-1]), np.inf)]


def _population_values(
    scores: np.ndarray, errors: np.ndarray, probs: np.ndarray, t: float
) -> tuple[float, float]:
    accepted = scores >= t
    return float(np.sum(probs * accepted * errors)), float(np.sum(probs * accepted))


def _empirical_values(scores: np.ndarray, errors: np.ndarray, t: float) -> tuple[float, float]:
    accepted = scores >= t
    return float(np.mean(accepted * errors)), float(np.mean(accepted))


def run(seed: int = 20261110, trials: int = 2000) -> Summary:
    rng = np.random.default_rng(seed)
    event_trials = 0
    passing_checks = 0
    oracle_checks = 0
    max_risk_excess = 0.0
    max_oracle_shortfall = 0.0
    max_gate_slack_violation = 0.0

    for _ in range(trials):
        m = int(rng.integers(2, 9))
        scores = np.sort(rng.uniform(0.0, 1.0, size=m))
        # A finite population has one state for each (score, error) pair.
        state_scores = np.repeat(scores, 2)
        state_errors = np.tile(np.array([0.0, 1.0]), m)
        probs = rng.dirichlet(np.ones(2 * m))
        n = int(rng.integers(16, 257))
        alpha = float(rng.uniform(0.05, 0.95))
        rho = float(rng.uniform(0.0, min(0.2, 0.95)))
        delta = 0.05
        eps = float(np.sqrt(np.log(4.0 / delta) / (2.0 * n)))
        sample_idx = rng.choice(2 * m, size=n, replace=True, p=probs)
        sample_scores = state_scores[sample_idx]
        sample_errors = state_errors[sample_idx]
        ts = _thresholds(scores)

        deviations = []
        values = []
        for t in ts:
            q, c = _population_values(state_scores, state_errors, probs, t)
            qhat, chat = _empirical_values(sample_scores, sample_errors, t)
            values.append((q, c, qhat, chat))
            deviations.extend((q - qhat, chat - c, qhat - q, c - chat))
        if max(deviations) > eps + 1e-12:
            continue
        event_trials += 1

        feasible = []
        for t, (q, c, qhat, chat) in zip(ts, values):
            gate_lhs = qhat + eps + rho
            gate_rhs = alpha * (chat - eps)
            gate_slack = gate_rhs - gate_lhs
            if gate_slack >= -1e-12:
                feasible.append((t, q, c, qhat, chat))
                if c <= 0.0:
                    raise AssertionError("an empirical pass has zero population coverage")
                robust_risk = min(1.0, (q + rho) / c)
                excess = robust_risk - alpha
                max_risk_excess = max(max_risk_excess, excess)
                if excess > 1e-10:
                    raise AssertionError(
                        f"risk guarantee failed: risk={robust_risk}, alpha={alpha}, t={t}"
                    )
                passing_checks += 1

        # The oracle statement is conditional on the existence of a margin-
        # satisfying threshold.  Check all such thresholds independently.
        margin_thresholds = []
        for t, (q, c, qhat, chat) in zip(ts, values):
            margin = alpha * c - q - rho
            if margin >= 2.0 * (1.0 + alpha) * eps - 1e-12:
                margin_thresholds.append((t, c, qhat, chat))
                gate_slack = alpha * (chat - eps) - (qhat + eps + rho)
                max_gate_slack_violation = max(max_gate_slack_violation, -gate_slack)
                if gate_slack < -1e-10:
                    raise AssertionError("margin threshold failed the empirical gate")

        if margin_thresholds:
            if not feasible:
                raise AssertionError("a margin threshold exists but no empirical pass exists")
            # Any feasible empirical maximizer suffices; choose the first one
            # attaining the largest empirical coverage as a deterministic tie
            # break over the finite representative set.
            selected = max(feasible, key=lambda row: row[4])
            selected_c = selected[2]
            for _, c_star, _, _ in margin_thresholds:
                shortfall = c_star - selected_c - 2.0 * eps
                max_oracle_shortfall = max(max_oracle_shortfall, shortfall)
                if shortfall > 1e-10:
                    raise AssertionError("coverage oracle inequality failed")
                oracle_checks += 1

    return Summary(
        trials=trials,
        event_trials=event_trials,
        passing_threshold_checks=passing_checks,
        oracle_checks=oracle_checks,
        max_risk_excess=max_risk_excess,
        max_oracle_shortfall=max_oracle_shortfall,
        max_gate_slack_violation=max_gate_slack_violation,
    )


if __name__ == "__main__":
    summary = run()
    print(summary)
    assert summary.event_trials > 0
    assert summary.max_risk_excess <= 1e-10
    assert summary.max_oracle_shortfall <= 1e-10
    assert summary.max_gate_slack_violation <= 1e-10
