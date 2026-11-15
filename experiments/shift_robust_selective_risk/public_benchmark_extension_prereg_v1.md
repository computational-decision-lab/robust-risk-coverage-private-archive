# Public benchmark extension preregistration v1

Status: frozen before any model fitting or outcome inspection for this
extension. This is a separately reported public-benchmark study; it does not
change the fixed-score v5 confirmatory family or the previously completed
exploratory Adult and synthetic fitted-score runs.

## Question and estimand

Can the fixed-grid nominal and total-variation (TV) certificates be executed
for fitted binary classifiers on a public benchmark under separately declared
covariate/subpopulation and label-prior shifts? The estimand is conditional on
the frozen finite evaluation pool formed below. No claim is made about the
population of forest locations or arbitrary external deployment data.

## Dataset and split

Use the UCI Covertype dataset obtained through
`sklearn.datasets.fetch_covtype` from the versioned UCI-hosted source. Pin and
record the downloaded-file SHA-256, scikit-learn version, feature names, row
count, and target counts. The binary target is `Cover_Type == 1`; all other
cover types are negative. Shuffle row indices once with NumPy seed
`20261121`; the first half is model-training data and the second half is the
evaluation pool. The two pools are disjoint. The evaluation pool is a fixed
finite empirical distribution `P`; all calibration and confirmation samples
are independently drawn with replacement from this pool. Thus the Hoeffding
claims are conditional on `P`, not on a superpopulation. Repeated source rows
across the independently generated stages are allowed, recorded, and are not
treated as new independent source rows.

The source consists of spatially indexed forest-cell observations. Random row
shuffling does not establish geographic independence. This extension is a
benchmark-pool workflow check only and cannot support geographic or
population-level generalization.

## Frozen models and score

Fit two binary classifiers on the training half only:

1. `StandardScaler` followed by `LogisticRegression(C=1, solver="lbfgs",
   max_iter=1000, class_weight=None, random_state=20261121)`.
2. `HistGradientBoostingClassifier(learning_rate=0.1, max_iter=100,
   max_leaf_nodes=31, l2_regularization=1.0, early_stopping=False,
   random_state=20261121)`.

The signed score is the logit of the model probability for class 1, with
probabilities clipped to `[1e-12, 1-1e-12]`; score zero is exactly the
classifier's 0.5 decision boundary. The same fixed threshold grid is used for
both models:
`{0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4}`.
No tuning, early stopping, calibration, feature selection, or threshold
rescaling is permitted after inspecting calibration or confirmation results.

## Reference and stress distributions

The reference law `P` is uniform over the frozen evaluation pool. Two stress
laws are defined before scoring:

1. `Wilderness_Area_1`: the empirical conditional law of `(X,Y)` among rows
   with `Wilderness_Area_1 == 1`. This is a covariate/subpopulation shift with
   labels retained at their natural conditional frequency.
2. `LabelPrior70`: sample the label with probability 0.70 for class 1 and
   0.30 for class 0, then sample features from the corresponding empirical
   class-conditional pool. This is a label-prior shift with empirical
   class-conditional feature distributions held fixed.

For each stress law `S`, define `Q_{rho,S}=(1-rho)P+rho S` for
`rho in {0, 0.01, 0.05, 0.10}`. The TV distance is at most `rho` by
construction. The full stress laws `S` are separately reported as
out-of-envelope conditions. The primary declared envelope is `rho=0.01`;
the larger radii characterize the prespecified scaling of the rule and do not
replace the primary question.

## Calibration, selection, and confirmation

For each model, draw 100,000 calibration examples iid with replacement from
`P`, using a stage-specific seed derived from master seed `20261121`. For
each `rho`, select the smallest threshold satisfying
`q_U(theta)+rho <= alpha*c_L(theta)` and `c_L(theta)>rho`, with
`alpha=0.05`. At `rho=0`, this is the nominal rule. Use one family-wise
calibration failure probability `delta=0.05` over both models, four radii,
nine thresholds, and the two one-sided endpoints (accepted-error mass and
coverage). The one-sided Hoeffding radius is
`sqrt(log(L/delta)/(2*n_cal))`, where `L=2*2*4*9`.

Draw 100,000 fresh confirmation examples per condition from the same frozen
evaluation pool, with independent seeds for model-independent shared draws,
stress law, radius, and condition. Evaluate every threshold on: nominal `P`,
each `Q_{rho,S}` for positive rho, and each full stress law `S`. The
family-wise confirmation probability is `delta=0.05` over all model, condition,
threshold, accepted-error, and coverage endpoints. Record the complete
risk--coverage curve, selected-threshold status, error mass, selective risk,
coverage, simultaneous bounds, sampled source-row indices, and component
indicators. If no threshold passes, record no certificate and zero accepted
coverage; do not substitute a descriptive threshold as a certified result.

Primary confirmation questions are whether the selected `rho=0.01` rule has
simultaneous selective-risk upper bound at most 0.05 under both 1% mixtures
for each model. Larger-rho mixture results and direct stress-law results are
secondary, with the prespecified family-wise intervals. No superiority claim
between the nominal and robust rules is planned; the study describes coverage
and risk consequences of the frozen certificates.

## Data integrity and reporting

The source archive, dataset-loader files, model source, split indices, random
draw indices, point-level score records, logs, and all derived results must be
stored under `data/`. Record unique row counts,
calibration/confirmation index overlap, stress-pool sizes, and all source and
result hashes. Do not exclude, replace, or silently redraw failed stages.
Report the result as an exploratory public-benchmark extension conditional on
the frozen empirical pool, including the known spatial-dependence limitation.
