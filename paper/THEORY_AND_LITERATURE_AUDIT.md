# Theory and literature audit for v9

## Mathematical scope

| Result | Assumptions | What is optimized or controlled | Boundary checked |
|---|---|---|---|
| Finite-grid lemma | iid point observations; fixed score/grid; declared alpha/rho/delta | Every passing deterministic event, including a calibration-selected event | Sufficiency uses oscillation <=1 and needs no support attainment. Positive coverage requires c_L>rho. |
| Theorem 1 | Deterministic event; c>0; unrestricted TV ball; accepted-error cell can receive mass | Supremum of population conditional binary error | rho=0, b=0, b=c, rho=c-b, empty accepted-error cell, and c<=rho distinguished. |
| Theorem 2 | Known population conditional error for the oracle; measurable fractional rules | Maximum **nominal** coverage of E[(alpha-eta)a]>=rho | Full acceptance, zero radius, empty feasible set, atoms and fractional boundary; monotonicity required for raw-score threshold optimality. |
| Theorem 3 | Independently fixed finite deterministic rule class and score; iid calibration; n>=1; alpha in [0,1), rho in [0,1] | Simultaneous population TV risk; coverage relative to a margin-qualified finite-class comparator | Four deviations per rule; margin implies both risk gate and strict positive-denominator gate; alpha=0 comparator hypothesis is impossible. |

Theorem 2 is exact for its certificate constraint. The event-level risk
constraint is sharp for deterministic events. It is not in general sharp for
a fixed fractional acceptance kernel under TV changes only to (S,E). For
constant acceptance lambda and nominal zero error, fixed-kernel worst-case
risk is rho, whereas an adversary that perturbs the randomizer can obtain
min(1,rho/lambda). The manuscript includes this counterexample. Deterministic
rules on score atoms need not attain the fractional frontier.

Theorem 2 now uses the rearrangement bound H(c) explicitly, its continuity to
establish an attained largest feasible mass, and a separate zero-radius
feasibility argument. Theorem 3 now explicitly proves the strict coverage
gate for the comparator. The experimental finite-grid lemma uses the simpler
TV oscillation upper bound, avoiding an unnecessary exactness assertion when
the accepted-error cell might be unavailable.

## Direct literature comparisons

Primary-source text was checked against the retained versions listed below.
This is a scoped comparison, not a claim that every related paper has been
exhaustively ruled out. No unverified venue acceptance is inferred from a
preprint record.

| Work and reviewed version | Closest overlap | Distinction and permitted claim |
|---|---|---|
| Liang, Peng and Sun, TMLR 2024; arXiv:2405.05160v2 | Selective risk/coverage under covariate and label shift; score design | Our event-level TV envelope and calibration gate are a narrower formal target. Shifted selective classification is not new. |
| Bai and Jin, SCoRE; arXiv:2603.24704 | General bounded-loss selective deployment risk; risk-adjusted e-values; risk/utility score optimality | Distinguish an expected accepted-set deployment average from the population ratio and distinguish exchangeability/weighted shift from an unweighted TV ball. Do not claim first optimal selective rule. |
| Yu and Liu; arXiv:2606.08517v1 | Adaptive finite-grid ratio-risk, acceptance and utility certification, certified-set oracle comparison | Our theorem adds the specific TV slack to a standard finite-class argument. Do not claim first adaptive joint certificate or first oracle comparison. |
| Angelopoulos et al., CRC; arXiv:2208.02814v4 | Finite-sample control of expected bounded monotone losses; shift degradation | Separate the expected-loss guarantee from our simultaneous high-probability population ratio bound. |
| Angelopoulos et al., LTT; Annals of Applied Statistics 2025 | Calibration-dependent rule selection with risk testing | Direct precedent for the selection-validity principle. Our Hoeffding union bound is a specialization. |
| Cauchois et al., Robust Validation; arXiv:2008.04267v3 | Marginal prediction-set coverage under an f-divergence ball | TV itself is an f-divergence; the distinction is conditional selective error, not use of a divergence ball. |
| Franc et al., JMLR 2023; Heng and Soh, arXiv:2505.15008v3 | Optimal reject-option / likelihood-ratio selectors | Rearrangement and optimal selection geometry are established; emphasize the explicit TV conditional-risk constraint. |

## Evidence interpretation

The main synthetic cohort is frozen and positive under its declared envelope.
The nominal and robust thresholds coincide. The calibration-only comparison
to the separate TV ratio screen has no alternative-threshold confirmation.
Adult has no certified rule; Covertype's positive result is nominal only and
conditional on an empirical pool. These limitations appear in the abstract,
introduction, experiment sections and conclusion.

All primary-result records and diagnostic profiles are reused as frozen
evidence. Reproduction uses new output identities. It does not create a new
scientific cohort, turn exploratory results into confirmatory ones, or prove
probability coverage by Monte Carlo.
