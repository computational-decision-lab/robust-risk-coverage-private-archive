# Claim–evidence matrix: paper one, v9

The paths below are relative to the anonymous reproducibility package.
The manuscript is a scoped TMLR candidate; acceptance, editorial clearance,
and novelty beyond the stated specialization are not established by this file.

| Claim | Evidence | Type | Required boundary |
|---|---|---|---|
| Theorem 1: exact worst-case binary conditional risk of a deterministic event is min(1, (b+rho)/c). | `paper/main.tex`, Theorem 1 and least-favorable transfer proof; `evidence/frontier/frontier_cases.json`; `theory/shift_robust_selective_risk_v2/validate_generalized_tv_support.py`. | Analytic; independent LP check | Event-convention TV, c>0, unrestricted laws on the declared space, and an attainable accepted-error cell. Exactness need not hold under support restrictions. |
| Theorem 2: maximum nominal coverage of the TV certificate is an upper level set of conditional slack. | `paper/main.tex`, Theorem 2; `evidence/frontier/`; `evidence/rho_curve/rho_curve.csv`. | Population oracle | Conditional error is unknown. Fractional rules optimize a sufficient certificate for a fixed randomizer; exact robust-risk optimization requires the enlarged randomizer ambiguity model. Atomic deterministic classes can have an integrality gap. |
| Monotone conditional error permits confidence thresholds; nonmonotone error can make them suboptimal. | `evidence/frontier/frontier_cases.json`; `evidence/rho_curve/`. | Constructed mathematical examples | These profiles are not estimated from the main synthetic populations or public datasets. |
| Theorem 3: calibration-dependent choice from an independently fixed finite class retains simultaneous TV-risk control and a margin-qualified coverage comparison. | `paper/main.tex`, Theorem 3; `evidence/finite_class/finite_sample_learned_frontier_audit_confirmatory_v1.json`; `tests/test_finite_sample_learned_frontier.py`. | Analytic; 5,000-run numerical check | iid nominal calibration; independent score/class; declared radius; comparison only to members with margin at least 2(1+alpha)epsilon. Simulation is not a proof of probability coverage. |
| The two primary synthetic populations have positive certificates at rho=0.01 and alpha=0.05. | `evidence/confirmatory/study_summary.json`, all 14 root-level CSV files; `scripts/audit_shift_robust_selective_risk_results.py`. | Frozen confirmatory cohort | 512 roots per cell, 256 iid points per root; root is an accounting unit, not the independent unit for the bound. Nominal and robust methods select the same 0.5 threshold. |
| The exact gate is less conservative than the separate numerator/denominator TV ratio screen in one calibration arm. | All seven thresholds in each calibration CSV; manuscript calibration diagnostics. | Calibration-side comparison | Simultaneous calibration evidence only. Alternative-threshold deployment risks were not independently collected. |
| Fitted synthetic scores support workflow portability. | `evidence/learned_score/`; independent refitting/regeneration auditor. | Exploratory | One-dimensional logistic models, independent training/calibration/confirmation, declared synthetic laws only. |
| Adult yields no certificate. | `evidence/adult/`; independent arithmetic and source-row audit. | Exploratory negative result | The theta=4 endpoint is descriptive. The empirical mixture is not independent confirmation. |
| Covertype gives one nominal certificate and no positive shifted certificate. | `evidence/covertype/`, scored draws, split indices and independent refitting audit. | Exploratory finite-pool result | Calibration and confirmation are independent draws with replacement from a fixed evaluation pool. They may repeat original source rows; the target is that finite pool, not geographic generalization. |
| Stress outside the declared envelope exceeds the risk target. | All retained fixed-score stress cells and fitted-score stress records. | Prespecified stress diagnostic | Does not invalidate the within-envelope theorem or identify the TV radius from data. |

The package includes complete selected-rule outcomes and historical-attempt
records. Portable source changes and anonymization are recorded separately
from scientific records in `EXPORT_PROVENANCE.json`; published hashes refer
to the exported files. A successful automated audit checks stated identities
and provenance, not external scientific replication or guaranteed acceptance.
