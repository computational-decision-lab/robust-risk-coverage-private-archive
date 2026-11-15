# Preregistration v3: selective risk under bounded shift

Status: frozen before the v3 confirmatory run. Scope ID:
`shift-robust-selective-risk-v1`. This protocol is independent of any policy
selection or update experiment.

## Question and estimands

For a fixed score `S`, prediction `1[S >= 0]`, and abstention rule
`A_theta = 1[abs(S) >= theta]`, estimate coverage
`c(theta) = P(A_theta = 1)`, accepted-error mass
`q(theta) = P(A_theta = 1 and prediction != Y)`, and selective risk
`r(theta) = q(theta) / c(theta)` when coverage is positive. The target is
`alpha = 0.05`. The two synthetic populations are `GaussianMargin-v1` and
`ImbalancedMargin-v1`.

The finite threshold grid is `[0, .25, .5, .75, 1, 1.5, 2]`. Calibration and
confirmation use disjoint, deterministically namespaced random streams. Each
calibration root contains 256 independently generated observations; each
confirmation root also contains 256. Roots are reproducibility batches, not
shared latent clusters: all point-level outcomes are independently sampled
from the declared population. Inference is therefore at the point level.

## Calibration rules

For each threshold, use a simultaneous one-sided Hoeffding bound on `q` and
`c`. With `J=7` thresholds, `delta=.05`, and `N` calibration observations,
`epsilon = sqrt(log(4 J / delta) / (2 N))`.

`q_U = min(1, q_hat + epsilon)` and `c_L = max(0, c_hat - epsilon)`. The
nominal rule selects the lowest threshold (highest coverage) with
`c_L > 0` and `q_U / c_L <= alpha`. The robust rule selects the lowest
threshold with `c_L > rho` and `(q_U + rho) / (c_L - rho) <= alpha`, where
`rho=.01`. If no threshold qualifies, the method records no certificate and
abstains on all inputs; it does not silently select the last threshold.

The robust ratio follows from `TV(P,Q) <= rho`, which implies for every event
`B`, `|P(B)-Q(B)| <= rho`. Thus `q_Q <= q_P + rho` and
`c_Q >= c_P - rho`. The bounded-shift confirmation distribution is the
declared 1% contamination mixture `(1-rho) P_nominal + rho P_stress`, so its
TV distance from nominal is at most `rho`. The separate `stress` condition
uses `P_stress` directly and is not asserted to lie inside the 1% envelope.

The factor `4J` is conservative: it allocates no more than `delta/(4J)` to
each of the two one-sided bounds at each threshold. This is a valid uniform
family bound and covers data-dependent threshold choice.

## Confirmatory hypotheses

1. The nominal rule's independent nominal confirmation selective-risk upper
   confidence bound is at most `alpha` in each synthetic population.
2. The robust rule's independent bounded-shift confirmation selective-risk
   upper confidence bound is at most `alpha` in each synthetic population.
3. The stress condition is reported as a prespecified envelope-exceeding
   diagnostic; no guarantee is claimed for it.
4. Robust-rule coverage is compared with nominal-rule coverage on paired
   confirmation streams. This comparison is descriptive; it does not change
   the certification family.

The confirmation family contains 12 method-by-population-by-condition cells
and simultaneous one-sided bounds for accepted-error mass and coverage
(24 endpoints, familywise `delta=.05`). The point-level bound uses
`epsilon_confirm = sqrt(log(2*24/delta)/(2 N_confirm))`. Report raw selective
risk and coverage as well as this conservative upper risk bound. No
nonsignificant result will be called equivalence.

## Sample size and exclusions

Use 512 calibration roots per population and 512 confirmation roots per
method/population/condition, each with 256 points (`N=131072` per cell). At
this size the calibration Hoeffding radius is approximately 0.0049. The
earlier v2 and 32-root v3 runs are engineering pilots only and are excluded
from confirmatory estimates. All v1/v2/v3 pilot records remain preserved.

No roots are excluded. A failed or incomplete run remains in the provenance
record and is not redrawn under the same identity. If a full run fails, a new
run ID and master seed are required. Primary outputs are fixed before
execution: calibration thresholds and bounds, selective risk, coverage,
simultaneous confidence bounds, and the bounded-shift versus stress contrast.

## Reproducibility and scope boundary

The v3 source hash and manifest are recorded in the HK artifact directory
before execution. Raw observations, summaries, and logs are stored only under
`data/`. The fixed object is a score threshold
for selective classification. There is no candidate generation, winner
selection, policy update, incumbent, market, controller deployment, or
deployment-utility estimand. Any archival submission must disclose the
related related separately disclosed submission work to the editors and must not claim that shared authorship or
research history is absent.
