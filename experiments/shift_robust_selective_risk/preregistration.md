# Preregistration: shift-robust selective risk (v4 protocol record)

Scope: `shift-robust-selective-risk-v1`
Status: frozen before the claim-bearing `confirmatory-20261109-v5` run.

This document records the active protocol for the fixed-score selective
classification study. It supersedes the initial engineering description; the
versioned `preregistration_v4.md` is the frozen protocol receipt. The v1
engineering failure and v2--v4 historical bundles remain preserved and are
not pooled with the claim-bearing cohort.

## Research question and estimands

For a fixed signed score, binary label, and finite abstention-threshold grid,
can a threshold chosen on nominal calibration examples certify conditional
error risk under (a) the nominal distribution and (b) every score-label law
within a declared total-variation (TV) radius of nominal? For threshold
`theta`, let `A_theta` be acceptance, `E` be prediction error,

```text
q(theta) = P(A_theta and E)       accepted-error mass
c(theta) = P(A_theta)             coverage
r(theta) = q(theta) / c(theta)    selective risk, when c(theta)>0.
```

The fixed score is `S=x`; prediction is `1[x>=0]`; an example is accepted iff
`abs(x)>=theta`. The target is `alpha=.05`, and the grid is
`{0,.25,.5,.75,1,1.5,2}`. The two declared synthetic score-label populations
are `GaussianMargin-v1` and `ImbalancedMargin-v1`.

## Sampling and independence

Within each root, the 256 score-label pairs are independent draws from the
declared population. Roots are reproducibility batches, not latent clusters;
the inferential unit is each independently generated point. Calibration and
confirmation use disjoint, namespaced streams. Each population has 512
calibration roots and 512 confirmation roots, with 256 points per root.

The claim-bearing run is `confirmatory-20261109-v5`, master seed `20261119`.
The historical v1--v4 bundles, including failed and engineering attempts, are
retained with their own identities and are excluded from the confirmatory
estimates.

## Calibration and certification rules

For `J=7` thresholds, family failure probability `delta=.05`, and
`N=512*256` iid calibration points, define

```text
epsilon = sqrt(log(4 J / delta) / (2 N))
q_U(theta) = min(1, q_hat(theta) + epsilon)
c_L(theta) = max(0, c_hat(theta) - epsilon).
```

The nominal rule selects the lowest threshold (highest coverage) satisfying
`c_L(theta)>0` and

```text
q_U(theta) <= alpha * c_L(theta).
```

The robust rule selects the lowest threshold satisfying `c_L(theta)>rho` and

```text
q_U(theta) + rho <= alpha * c_L(theta),    rho=.01.
```

The robust rule is the sharp event-level TV condition for the functional
`Q(A and E)-alpha Q(A)`. It does not assert that the conservative ratio
`(q_U+rho)/(c_L-rho)` is at most `alpha`. If no threshold qualifies, the
protocol records no certificate and abstains on all inputs.

The `bounded_shift` condition samples from the contamination mixture
`(1-rho)P_nominal + rho P_stress`, whose TV distance from nominal is at most
`rho`. The direct `stress` condition is a separate, prespecified diagnostic;
it is outside the 1% envelope and receives no robust-transfer guarantee.

## Confirmation and inference

Confirmation contains 12 method-by-population-by-condition cells. The
24-endpoint family consists of one-sided point-level bounds for accepted-error
mass and coverage. With `N_confirm=512*256`, use

```text
epsilon_confirm = sqrt(log(2*24/delta) / (2*N_confirm)).
```

Report raw accepted-error mass, selective risk, coverage, zero-accepted-point
counts, and the simultaneous upper bound
`(q_hat+epsilon_confirm)/(c_hat-epsilon_confirm)` when its denominator is
positive. The stress diagnostic is reported descriptively and is not converted
into an arbitrary-shift claim.

## Confirmatory hypotheses

1. Each population's nominal-rule threshold has a simultaneous nominal
   confirmation selective-risk upper bound at most `.05`.
2. Each population's robust-rule threshold has a simultaneous bounded-shift
   confirmation selective-risk upper bound at most `.05`.
3. Direct stress results are envelope-exceeding diagnostics, with no stress-
   wide guarantee.
4. Any nominal-versus-robust coverage comparison is paired and descriptive;
   it is outside the certification family.

The score is fixed and is neither trained nor searched. No result supports
claims about learned neural classifiers, arbitrary distribution shift, or
external data without a new registered study.

## Integrity and provenance

No roots are excluded. Failed or incomplete attempts remain in the provenance
record and are never redrawn under an existing identity. The raw observations,
summaries, and logs are stored under the HK volume. The source hash, manifests,
and arithmetic audit are retained beside the run. This protocol does not
authorize reuse of prior market, RL, policy-update, or deployment-utility
evidence.
