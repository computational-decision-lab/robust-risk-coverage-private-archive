# Claim-evidence matrix for v8 candidate

This matrix is part of the anonymous research package. It records the
strongest evidence that supports each claim and the boundary that must remain
in the manuscript.

| Claim | Evidence | Status | Boundary |
|---|---|---|---|
| The finite-grid nominal and event-level TV certificates are valid under iid point-level sampling and a declared TV radius. | `main.tex`, finite-grid lemma and proof; fixed-score v5 result audit (113 checks). | Confirmatory, conditional | This is a standard concentration and TV specialization, not a new general conformal theorem. |
| The exact deterministic-event TV conditional-risk functional is the stated three-cell expression. | `main.tex`, Theorem 1; 24 finite-support LP checks with maximum absolute error `1.11e-16`. | Proof-audited and numerically checked | Exactness requires the stated event-level ambiguity set and an attainable accepted-error cell. |
| The maximum-coverage selector for the certificate is an upper level set of conditional slack. | `main.tex`, Theorem 2 and rearrangement proof; monotone and nonmonotone numerical cases. | Population oracle result | The conditional error curve is unknown; the finite sample does not learn a distribution-free frontier. |
| A nonmonotone conditional-error profile can make a raw score threshold suboptimal. | Constructed counterexample; maximum threshold/oracle coverage gap `0.995509...`. | Numerical counterexample | This is not a claim about the two primary synthetic populations. |
| The fixed signed-margin rule passes the registered nominal and 1% contamination certificates in the two synthetic populations. | `confirmatory-20261109-v5`; independent result audit PASS, 113 checks. | Confirmatory, conditional | It applies only to the declared synthetic laws, score, grid, and point-level iid estimand. |
| The fitted-score, Adult, and Covertype workflows are executable and auditable. | Independent audits: 228, 219, and 26 checks, respectively. | Exploratory | Adult has no selected threshold; Covertype is conditional on a finite empirical pool and does not establish geographic or population validity. |
| The direct stress law can violate the target despite a nominal/TV certificate. | Fresh stress cells in the fixed-score and fitted-score records. | Confirmatory stress diagnostic / exploratory fitted-score result | The stress law is outside the declared TV envelope; no arbitrary-shift guarantee follows. |
| A finite-class rule can be selected after calibration while retaining a TV-risk certificate. | `main.tex`, Section 7; v3 proof note; HK audit with 5,000 independent repetitions. | Proof-audited, novelty open | The class and score are fixed independently of calibration, and the oracle comparison requires a margin. |

The package does not claim Featured certification, a novel theorem, arbitrary
shift validity, or broad learned-model generalization. Those statements would
require evidence not present in this release. Foundation-model and agent
applications remain future work until independently generated outputs,
declared shifts, and valid trajectory-level statistical units are available.

