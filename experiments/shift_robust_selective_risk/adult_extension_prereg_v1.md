# UCI Adult Extension: Preregistered Exploratory Protocol

Status: frozen before fitting the classifier or inspecting calibration and test
outcomes. This extension is exploratory and does not modify the v5 synthetic
confirmatory family.

## Question and scope

Does the fixed-score selective-risk workflow remain operational when the score
is produced by a classifier trained on a separate sample from a public
tabular dataset? The experiment is a real-data illustration, not a population
guarantee, a new theorem, or evidence for arbitrary distribution shift.

## Data and provenance

Use the UCI Machine Learning Repository Adult dataset, dataset DOI
`10.24432/C5XW20`, using its official `adult.data` and `adult.test` files.
Store the original files under the mounted HK dataset directory. Record URLs,
retrieval time, row counts, byte sizes, SHA-256 hashes, and the UCI citation.
Do not change or silently filter the source files.

The target is income greater than 50K. Trim whitespace and remove the trailing
period used in the official test labels. Treat `?` as missing. The feature
contract excludes `sex`, `race`, `fnlwgt`, and the target. Numeric features are
age, education-num, capital-gain, capital-loss, and hours-per-week. Categorical
features are workclass, education, marital-status, occupation, relationship,
and native-country.

## Model and disjoint stages

Use a fixed scikit-learn pipeline: median imputation and standardization for
numeric features; most-frequent imputation and one-hot encoding with unknown
categories ignored for categorical features; L2 logistic regression with
`C=1`, solver `liblinear`, and `max_iter=2000`. No hyperparameter search or
model selection is allowed.

Use NumPy generator seed `20261109` to permute the official training file. The
first 80% of rows are the model-training set; the remaining 20% are the
calibration set. Fit every preprocessing step and the classifier using only
the training set. Calibration outcomes may select thresholds but may not
refit the model.

Use seed `20261110` to permute the official test file. The first half is the
nominal confirmation pool. The second half is a separate stress pool; the
stress condition is the subset with `sex=Female`. The stress condition is a
descriptive subgroup evaluation and is not assumed to lie within the declared
TV envelope around the nominal population.

## Frozen score, thresholds, and rules

The score is the logistic-regression decision function, frozen after training.
Predict positive when score is nonnegative and accept an example when the
absolute score is at least the threshold. Use the fixed threshold grid
`{0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4}`, target risk `alpha=0.05`, TV radius
`rho=0.01`, and family failure probability `delta=0.05`.

For each threshold, compute accepted-error mass and coverage on the calibration
set. Use the same simultaneous one-sided Hoeffding radius
`sqrt(log(4 J / delta)/(2 N))` over the finite threshold grid as in the main
protocol. The nominal rule selects the lowest threshold with positive lower
coverage and `q_U <= alpha*c_L`. The robust rule selects the lowest threshold
with `c_L > rho` and `q_U + rho <= alpha*c_L`. If no threshold passes, record
no certificate and zero coverage; do not substitute a post-hoc threshold.

## Confirmation and reporting

Apply both frozen rules to the complete nominal confirmation pool and to the
stress-pool female subset. Report counts, accepted-error mass, coverage,
selective risk (undefined at zero acceptance), and uncertainty bounds. The
nominal and stress sets are disjoint at the source-row level. Treat confidence
intervals as conditional on the stated benchmark sampling model; do not claim
that the rows are a representative census sample.

For an additional contamination illustration, use seed `20261111` to create
an iid resample with the nominal pool as its base and the stress-female pool
as the contaminating component with probability `rho`. Label this a
finite-pool mixture diagnostic. It supports only the empirical-pool mixture
construction; it does not add an independent real-world shift confirmation.

The primary extension report is descriptive. No hypothesis test comparing
models or populations is planned. Do not infer equivalence from overlapping
intervals, and do not treat the stress subgroup as TV-bounded. All outcomes,
including a no-certificate result, are retained under the extension run ID.

## Reproduction

The release runner must verify the raw UCI file hashes before parsing and
write all derived data, model artifacts, logs, and receipts under the HK
artifact root. The anonymous reproduction instructions may download the
official files into a caller-selected HK output directory and verify the
published hashes before execution.
