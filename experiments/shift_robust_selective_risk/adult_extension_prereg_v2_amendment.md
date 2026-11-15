# UCI Adult Extension: Preregistration Amendment v2

Status: frozen before a successful model fit or inspection of calibration or
test outcomes. This amendment supersedes only implementation and reporting
details in `adult_extension_prereg_v1.md`; the exploratory question, source
files, split seeds, feature contract, classifier family, threshold grid,
targets, and no-certificate handling remain unchanged.

## Implementation corrections

1. Convert missing categorical values to ordinary `numpy.nan` after trimming
   strings, so the preregistered scikit-learn imputer receives its supported
   missing-value representation.
2. Set the logistic-regression `random_state` to `20261109` to make the fit
   reproducible. This does not add tuning or model selection.
3. Validate that the source labels are exactly `<=50K` and `>50K` after the
   official test-file trailing period is removed.
4. Use a new output identity,
   `exploratory-adult-20261109-v2`; the failed v1 attempt is retained and is
   not resumed or overwritten.

## Confirmation uncertainty

Treat the official test rows as IID draws from the declared benchmark
sampling model, conditional on the fixed training/calibration split. This is a
working sampling assumption, not a claim that the file is a representative
census sample. For the female stress subgroup, inference is conditional on
membership in that subgroup. For each of the six method-by-condition cells
(two calibration rules by nominal, female-stress, and empirical-pool mixture
conditions), report simultaneous Hoeffding intervals for accepted-error mass
and coverage with

`epsilon = sqrt(log(4 J / delta) / (2 n))`, `J=6`, and `delta=0.05`.

Report `q_U = min(1, q_hat + epsilon)`, `c_L = max(0, c_hat - epsilon)`,
and the ratio `q_U/c_L` when `c_L > 0`. This is a simultaneous upper bound
under the stated sampling model, not a new TV certificate. The empirical-pool
mixture interval is conditional on the observed nominal and female source
pools and its independent resampling stream; the mixture remains a descriptive
diagnostic and is not counted as independent confirmation.

All estimates remain exploratory. Do not perform a confirmatory hypothesis
test or use the Adult extension to alter the frozen synthetic v5 inferential
family.
