# Preregistration v4: sharp TV selective-risk certificate

Status: frozen before the v5 confirmatory cohort. It follows an explicitly
labeled engineering/pilot phase; the v3 and v4 HK bundles are excluded from
the v5 confirmatory estimates. Scope ID: `shift-robust-selective-risk-v1`.

## Research question

For a fixed signed score, binary label, and finite abstention-threshold grid,
can a threshold chosen on nominal calibration examples control conditional
error risk under (a) the nominal distribution and (b) every score-label law
within a declared total-variation (TV) radius of nominal? The main quantities
are accepted-error mass `q(theta)`, coverage `c(theta)`, and selective risk
`r(theta)=q(theta)/c(theta)` when `c(theta)>0`.

The score is `S=x`; prediction is `1[x>=0]`; the example is accepted iff
`|x|>=theta`. The target is `alpha=.05`; the threshold grid is
`{0,.25,.5,.75,1,1.5,2}`. Two fixed synthetic score-label populations are
used: `GaussianMargin-v1` and `ImbalancedMargin-v1`.

## Sampling and independence

Within each root, the 256 generated score-label pairs are independent draws
from the declared distribution. Root identifiers partition deterministic RNG
streams for provenance and reproduction; they do not represent a shared
latent cluster. The inference unit is each independently generated point.
Calibration and confirmation use disjoint stage-specific streams. Both
calibration and confirmation use 512 roots per population, with 256 points
per root. Confirmation uses one common point stream per population-condition
cell to compare the two frozen thresholds as a paired descriptive analysis.

## Threshold rules

For `J=7` grid thresholds, family failure probability `delta=.05`, and
`N=512*256` calibration examples, let

```text
epsilon = sqrt(log(4 J / delta) / (2 N))
q_U(theta) = min(1, q_hat(theta) + epsilon)
c_L(theta) = max(0, c_hat(theta) - epsilon)
```

The nominal rule selects the lowest threshold (highest empirical coverage)
with `c_L>0` and `q_U <= alpha*c_L`. The robust rule selects the lowest
threshold with `c_L>rho` and `q_U+rho <= alpha*c_L`, where `rho=.01`.
The latter is the sharp event-level TV condition for the risk functional
`Q(accepted and error)-alpha*Q(accepted)`; it does not claim that the
conservative ratio `(q_U+rho)/(c_L-rho)` is below alpha. If no threshold
qualifies, the rule records no certificate and abstains on all examples.

The bounded-shift condition samples from the contamination mixture
`(1-rho)P_nominal + rho P_stress`, whose TV distance from nominal is at most
`rho`. The separate stress condition samples directly from `P_stress` and is
not covered by the 1% envelope.

For confirmation, there are 12 method-by-population-by-condition cells and
24 simultaneous one-sided endpoints for accepted-error mass and coverage.
With `N_confirm=131072`, use
`epsilon_confirm=sqrt(log(2*24/delta)/(2*N_confirm))`. Report selective-risk
upper bounds as `(q_hat+epsilon_confirm)/(c_hat-epsilon_confirm)` when the
denominator is positive, capped at one, together with raw risk and coverage.

## Confirmatory hypotheses

1. Each population's nominal-rule threshold has a simultaneous nominal
   confirmation selective-risk upper bound at most `.05`.
2. Each population's robust-rule threshold has a simultaneous bounded-shift
   confirmation selective-risk upper bound at most `.05`.
3. Direct stress results are reported as envelope-exceeding diagnostics;
   there is no stress-wide guarantee.
4. The nominal-versus-robust coverage difference is descriptive and paired
   over the same confirmation stream. It is not part of the certification
   family.

The synthetic mechanism, thresholds, losses, shifts, sample sizes, inferential
family, and failed-run treatment are fixed by this document and the versioned
manifest. No roots are excluded. No failed run is silently retried under the
same identity. Earlier v1-v4 bundles remain immutable historical evidence;
only the new v5 run ID is used for these preregistered confirmations.

## Interpretation and independence boundary

The guarantee is conditional on iid point-level sampling and the declared
point-distribution TV envelope. This is a finite-grid calibration protocol,
not a novel general theorem, an arbitrary-shift guarantee, or a result about
learned policy updates. The score is fixed and not trained or searched in
this study. The experiment uses no related separately disclosed submission or prior market/RL observations,
code, model weights, candidate lineages, or outcome tables. The authors must
still disclose concurrent or related work to TMLR editors; independent
scientific content does not mean no shared authorship or research history.
