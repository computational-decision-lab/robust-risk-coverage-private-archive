# Learned-score extension: preregistered exploratory protocol v1

Status: frozen before the packaged v1 run. This is a separate exploratory
extension and does not alter the fixed-score confirmatory family in
`preregistration_v4.md`. A small unregistered feasibility calculation was
used only to check that the declared synthetic populations permit finite
threshold certification by a fitted one-dimensional score; it is not included
in the reported cohort or treated as evidence. The packaged run is reported as
exploratory rather than as an independent confirmatory study.

## Question and scope

Does the selective-risk workflow remain operational when the signed score is
fit on an independent training sample, rather than supplied as the known raw
margin? The extension uses the same two declared synthetic score--label
populations and the same nominal, 1% contamination, and envelope-exceeding
stress conditions. It is a portability check for a fitted score, not a claim
of validity for arbitrary classifiers or real-world populations.

## Data generation and disjoint stages

For each population, generate 100,000 nominal training examples, 100,000
nominal calibration examples, and 100,000 examples for each confirmation
condition using namespaced NumPy streams derived from master seed `20261120`.
The training data are used only to fit the score. Calibration selects the
threshold and confirmation data are never used for fitting or selection.
The bounded-shift condition is the independent pointwise mixture
`0.99 P_nominal + 0.01 P_stress`; the direct stress condition is outside the
declared TV envelope.

The population generators, parameters, target, and shift definition are the
ones frozen in `preregistration_v4.md`. The generator source is copied into
the runner and bound by its SHA-256 receipt.

## Fitted score and frozen rules

Fit one scikit-learn `LogisticRegression(C=1, solver=liblinear,
max_iter=2000, random_state=20261120)` on the scalar raw margin `x`. The
decision function is the signed score; no hyperparameter search, feature
selection, threshold search, or refitting is allowed after training.

Use threshold grid `{0,.25,.5,.75,1,1.5,2,3,4}`, target risk `alpha=.05`,
TV radius `rho=.01`, and family failure probability `delta=.05`. The nominal
rule selects the lowest threshold with `q_U <= alpha*c_L`; the robust rule
selects the lowest threshold with `c_L > rho` and `q_U+rho <= alpha*c_L`, using
the finite-grid Hoeffding radius over the nine thresholds. If no threshold
passes, record no certificate and zero accepted coverage.

## Confirmatory-looking endpoints and reporting boundary

For each fitted score, report calibration certificates and point-level
confirmation estimates for nominal, bounded-shift, and stress conditions.
Report accepted-error mass, coverage, selective risk, simultaneous upper
bounds, and the selected threshold. The synthetic fixed-score results remain
the only claim-bearing confirmatory family. This extension is exploratory:
its outcomes may motivate a future preregistered learned-model study, but they
must not be described as a general learned-classifier guarantee.

## Reproducibility

The runner refuses to overwrite a non-empty output directory, records the
actual start and completion times, source hashes, software versions, model
parameters, stage seeds, and all point-level score records. The output root
must be on the mounted HK volume. A separate audit recomputes every aggregate
from the recorded calibration and confirmation rows.
