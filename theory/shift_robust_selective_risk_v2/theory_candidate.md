# Candidate Theory: Uniform TV-Robust Selective Risk and Coverage

**Status:** theorem candidate with complete derivations; novelty is unverified.
The current evidence does not justify calling these results original or
Featured-level. The tools are classical (TV duality, DKW concentration, and
the continuous-knapsack form of reject-option selection). This note states the
specialization precisely so it can be compared against prior work.

## 1. Setup

Let `(S,E)` be a score and binary base-classification error indicator under a
calibration law `P`, with confidence score `S >= 0` and `E=1` when the base
prediction is wrong. For threshold `t >= 0`, define

```
A_t = {S >= t},
q(t) = P(E=1, A_t),
c(t) = P(A_t).
```

For a deployment law `Q`, selective risk is `Q(E=1,A_t)/Q(A_t)` when the
denominator is positive. The declared deployment ambiguity set is the
event-convention TV ball. There is no additional absolute-continuity or
fixed-support restriction on `Q`. For the exact-attainment statements below,
the accepted-error cell `B=A intersect {E=1}` must be nonempty as a subset of
the outcome space. If that cell is structurally empty, or if one additionally
requires `Q << P` and `P(B)=0`, the formula remains a valid upper bound but
need not be sharp.

```
U_rho(P) = {Q : TV(Q,P) <= rho},
TV(Q,P) = sup_G |Q(G)-P(G)|.
```

The score/selector is fixed before observing calibration and deployment
outcomes. Calibration observations are iid from `P`. A fitted score therefore
requires an independent training sample, valid cross-fitting, or a separate
uniform-complexity argument; fitting it on the same calibration labels does
not satisfy this theorem. The values `alpha`, `rho`, and `delta` are registered
before calibration. The theorem can be extended to a finite predeclared family
by allocating the failure probability, but a radius or target chosen after
seeing outcomes must be covered by a simultaneous construction.

## 2. Exact TV-robust conditional-risk frontier

### Theorem 1 (exact TV frontier)

For any measurable acceptance event `A` with `c=P(A)>0`, let
`b=P(E=1,A)`. Then

```
sup_{Q in U_rho(P): Q(A)>0} Q(E=1,A)/Q(A)
    = min{1, (b+rho)/c}.
```

In particular, for `0 <= alpha < 1`, the condition below is sufficient for
uniform selective-risk control over the TV ball, and is necessary under the
exact-attainment condition above:

```
b + rho <= alpha c.
```

### Proof

Partition the space into `B=A intersect {E=1}`, `C=A intersect {E=0}`, and
`D=A^c`. Their `P` masses are `b`, `c-b`, and `1-c`. Let
`r=min{1,(b+rho)/c}`. First suppose `rho<c-b`; then `r=(b+rho)/c<1`. The
function `f_r=1_B-r 1_A` has values `1-r`, `-r`, and `0` on `(B,C,D)`, so
its oscillation is exactly one. The TV expectation inequality yields

```
E_Q f_r <= E_P f_r + TV(Q,P) osc(f_r)
          <= b-r c+rho = 0.
```

Thus `Q(B)/Q(A)<=r` for every `Q` with positive `Q(A)`. Moving exactly
`rho` mass from `C` to `B` is feasible because `rho<c-b`; it keeps `Q(A)=c`
and attains risk `(b+rho)/c`. If `rho>=c-b`, moving all accepted-correct
mass from `C` to `B` costs `c-b<=rho` and attains risk one. No conditional
risk can exceed one, so the expression is exact. The equivalent certificate
follows because `alpha<1`: the inequality `min{1,(b+rho)/c}<=alpha` holds
exactly when `b+rho<=alpha c`. \qed

This is sharper than independently bounding the error numerator by `b+rho`
and accepted mass below by `c-rho`: the worst conditional-risk perturbation
can be attained without shrinking coverage until the accepted-correct cell is
exhausted. The paper's existing population TV condition is already exact; the
result is not a new contribution if it merely restates that derivation.

## 3. Continuum-threshold finite-sample certificate

For `N` iid calibration observations `(S_i,E_i)`, let `qhat(t)` and `chat(t)`
be the empirical versions of `q(t)` and `c(t)`. Define

```
epsilon_N(delta) = sqrt(log(4/delta)/(2N)).
```

For the error process, define `U=S` when `E=1` and `U=-1` when `E=0` (the
choice `-infinity` is equivalent because `S>=0`). For every `t>=0`,
`P(U>=t)=q(t)`. Applying the one-sided DKW/Massart inequality
`P(sup_t(hat F_N(t)-F(t))>epsilon) <= exp(-2N epsilon^2)`
inequalities to both directions of each empirical tail process and using a
union bound over the four events gives, with probability at least `1-delta`,
simultaneously for all `t>=0`,

```
q(t) <= qhat(t)+epsilon_N,
c(t) >= chat(t)-epsilon_N,
qhat(t) <= q(t)+epsilon_N,
chat(t) >= c(t)-epsilon_N,
for every t>=0 simultaneously.
```

The reverse directions `qhat(t)<=q(t)+epsilon_N` and
`chat(t)>=c(t)-epsilon_N` are also part of this event; they are needed for
the coverage-oracle comparison below. Using only the displayed two directions
certifies a selected threshold but does not prove that a population threshold
passes the empirical gate.

### Theorem 2 (uniform TV certificate and coverage oracle inequality)

Assume `0<alpha<1`, `rho in [0,1]`, and `N>=1`. A threshold selected from the
continuum `t>=0` that satisfies

```
qhat(t)+epsilon_N+rho <= alpha (chat(t)-epsilon_N)
```

has selective risk at most `alpha` under every `Q in U_rho(P)`, with
probability at least `1-delta`. (The displayed inequality itself implies
`chat(t)-epsilon_N>rho`, so positive deployment coverage is included.)

Moreover, let `t_star` be any threshold with robust population slack

```
m(t_star) = alpha c(t_star)-q(t_star)-rho
             >= 2(1+alpha) epsilon_N.
```

Then `t_star` passes the empirical certificate on the same event. If `that`
maximizes empirical coverage `chat(t)` among all empirically passing
thresholds, then

```
c(that) >= c(t_star) - 2 epsilon_N.
```

The guarantee compares against thresholds with the stated positive margin; it
does not claim exact optimality against a population-feasible threshold on the
boundary.

### Proof

On the simultaneous event, `qhat<=q+epsilon_N` and `chat>=c-epsilon_N`.
Therefore, if the empirical inequality holds,

```
q(t)+rho <= qhat(t)+epsilon_N+rho
          <= alpha(chat(t)-epsilon_N) <= alpha c(t).
```

Theorem 1 gives deployment selective risk at most `alpha`. Since `qhat>=0`
and `epsilon_N>0`, the empirical inequality also implies
`alpha(chat-epsilon_N)>=rho+epsilon_N`, hence `chat-epsilon_N>rho` for
`alpha<1`; in particular the calibration lower bound and target coverage are
positive.

For the oracle comparison, use the reverse one-sided inequalities on the same
four-event DKW event. The slack condition gives

```
qhat(t_star)+epsilon_N+rho
 <= q(t_star)+rho+2 epsilon_N
 <= alpha c(t_star)-2 alpha epsilon_N
 <= alpha(chat(t_star)-epsilon_N),
```

where the last inequality uses `chat(t_star)>=c(t_star)-epsilon_N`.

Thus `t_star` is among the empirical feasible thresholds, and the empirical
coverage maximizer obeys `chat(that)>=chat(t_star)`. Applying the two-sided
coverage deviation bound twice gives

```
c(that) >= chat(that)-epsilon_N
        >= chat(t_star)-epsilon_N
        >= c(t_star)-2 epsilon_N.
```

The DKW event is uniform in `t`, so selecting `that` from the continuum does
not require a threshold-grid union bound. \qed

For `N=256` and `delta=0.05`, the four-event one-sided DKW radius is about
`0.0925`;
the current seven-threshold Hoeffding radius is about `0.1112`. This is a
calibration-bound comparison only, not evidence that changing the procedure
improves empirical coverage or certification rates.

If only the conventional two-sided DKW statement with prefactor `2` is cited,
use `sqrt(log(8/delta)/(2N))` instead; the smaller radius above relies on the
one-sided form stated explicitly.

For a finite calibration sample, an empirical coverage maximizer exists after
a deterministic tie-break: empirical tail sets are represented by `t=0`, the
observed score values, and one threshold above the largest observed score.
For a general score space the theorem means any measurable maximizer, or an
explicit measurable approximate maximizer with the corresponding additional
optimization error.

## 4. Coverage-maximizing robust selector

Allow randomized acceptance `a(S) in [0,1]`, with randomization independent of
`E` conditional on `S`. Let `eta(s)=P(E=1|S=s)`, `w(s)=alpha-eta(s)`, and

```
b(a)=E[a(S) eta(S)],   c(a)=E[a(S)].
```

For deterministic acceptance events, Theorem 1 makes robust risk at most
`alpha` equivalent to the following constraint under its exact-attainment
condition; without that condition, the constraint remains sufficient. For a
randomized selector, this is a certificate for the induced acceptance event
on an augmented space. If the deployment TV ball is defined only on the
original `(S,E)` space and does not transport the selector's randomization
kernel, exact equality for randomized selectors is not automatic; the result
below should then be read as optimizing this sufficient certificate only.
The exact fixed-kernel risk is instead the support-function root

```
R_rho(a) = inf { r in [0,1] :
  sup_{Q:TV(Q,P)<=rho} E_Q[a(S)(E-r)] <= 0 },
```

as derived in `generalized_tv_support.md`:

```
E[a(S) w(S)] >= rho.
```

### Theorem 3 (oracle maximum coverage for the certificate)

Suppose `0<alpha<1` and `0<=rho<=E[w(S)_+]`. Among all measurable randomized
selectors satisfying the TV certificate `E[a w]>=rho`, a maximum-coverage selector can be chosen
as an upper level set of `w`:

```
a_star(s) = 1{w(s)>lambda} + gamma 1{w(s)=lambda},
```

for a cutoff `lambda<=0` and boundary randomization `gamma in [0,1]` chosen
to attain feasibility and maximum coverage. If `rho<=E[w(S)]`, the
always-accept selector is feasible and is the full-coverage optimum; choose
`a_star=1`. If `E[w(S)]<rho<=E[w(S)_+]`, full coverage is infeasible but the
constrained problem remains feasible. If `eta(s)` is
nonincreasing in `s`, this selector is an upper threshold in `s` (with
possible randomization at one score value). For `rho=0`, positive coverage
requires `P(w(S)>=0)>0`; if this fails, only the zero-coverage rule is
feasible.

### Proof

If `E[w]>=rho`, always accepting maximizes coverage and is feasible. Otherwise
feasibility requires `E[w_+]>=rho`; accepting all points with `w>0` supplies
the maximum possible positive slack. To maximize the number of additional
accepted points while preserving `E[aw]>=rho`, only points with `w<0` can
consume the remaining slack. If an accepted point has weight `w_1` and a
rejected point has larger weight `w_2>w_1`, exchanging a small amount of
acceptance probability from the first to the second weakly increases the
constraint slack and preserves expected coverage; if the constraint is
slack, the exchange can be used to accept additional points. Hence an
optimizer accepts weights in descending order, randomizing at at most one
boundary weight to attain the constraint. Since all positive weights are
accepted whenever the all-positive slack is needed, the cutoff can be chosen
nonpositive. If `eta` is nonincreasing, `w=alpha-eta` is nondecreasing in `s`,
   so its upper level sets are upper score thresholds. The claim optimizes the
   sufficient fixed-kernel certificate; it is an exact robust-risk oracle only
   for deterministic selectors or an augmented-space TV ball. \qed

Under the deterministic-selector cell-attainment condition (or a TV ball on
the augmented randomized space), this is a robust constrained reject-option
oracle for the full TV ball. For a TV ball only on `(S,E)`, it optimizes the
stated sufficient certificate. It does not say that
thresholding the *raw score* is optimal without a monotonicity assumption on
conditional error. It also does not establish that `eta` can be accurately
estimated from the small calibration samples used in the current study.

## 5. Counterexamples and failure conditions

1. **Infeasible shift budget:** If `E[(alpha-eta(S))_+]<rho`, no selector can
   satisfy the robust certificate. The correct output is `no certificate`.
   The weaker condition `rho>E[alpha-eta(S)]` only rules out *full coverage*;
   it does not rule out a selective rule using the positive-weight subset.
2. **Zero coverage:** If `c=0`, conditional selective risk is undefined;
   it cannot be reported as zero.
3. **Nonmonotone error versus score:** If `eta(s)` is nonmonotone, the
   maximum-coverage oracle may be a non-interval set in `s`; a scalar
   confidence threshold can be suboptimal.
4. **Randomized selector semantics:** Exact TV equality applies directly to a
   deterministic acceptance event. A randomized selector requires the TV ball
   to include the independent selector coin in its augmented sample space;
   otherwise the weighted certificate remains sufficient but need not be exact.
   A concrete counterexample is constant `S`, `P(E=1)=0.01`, `a=0.5`,
   `alpha=0.05`, and `rho=0.03`: fixed-kernel risk is `0.04`, the weighted
   certificate fails, and the augmented-space risk is `0.07`.
5. **Atoms:** A deterministic threshold may not attain the exact oracle
   coverage. The randomized boundary rule is needed for equality.
6. **Estimated shift radius:** Substituting an outcome-estimated `rho` without
   an independent upper confidence bound invalidates the guarantee.
7. **Score fitting leakage:** DKW applies to a fixed score conditional on
   independent training data. Reusing calibration points to fit `S` requires
   a complexity bound or fresh calibration sample.
8. **Root dependence:** Point-level iid calibration is essential here. If
   points share a root or cluster, concentration must be at the independent
   root level or use a justified dependence model.

## 6. Novelty boundary and closest literature

This note does **not** claim novelty. The proof ingredients are standard:
TV's bounded-function dual inequality, one-sided DKW concentration, and
continuous-knapsack/rearrangement arguments for constrained reject-option
selection.

The closest prior work identified so far:

- Liang, Peng, and Sun, *Selective Classification Under Distribution Shifts*,
  TMLR 2024: directly studies selective risk/coverage under covariate and
  label shifts, with generalized selective scores and empirical evaluations.
- Angelopoulos et al., *Learn Then Test*, Annals of Applied Statistics 2025:
  provides finite-sample risk control for a finite family selected after
  calibration, using multiple testing. The continuum threshold result here
  replaces the finite-family union bound with a one-dimensional DKW process,
  but is likely a standard empirical-process corollary.
- Fisch, Jaakkola, and Barzilay, *Calibrated Selective Classification*,
  2022: learns selectors for calibration/coverage objectives.
- Chow (1970) and later risk-coverage work: establish the classical
  reject-option tradeoff and posterior-based optimal selection.
- Gao, Hu, and Zhao, *A Constructive Approach to Selective Risk Control*,
  2024: handles post-selection and compound-decision selective risks.

The plausible distinction is narrow: an exact conditional-risk frontier for
an event-level TV ball, a grid-free simultaneous certificate for a fixed
score's full threshold process, and a corresponding coverage-oracle
formulation. The existing manuscript already contains the population TV
frontier for its finite-grid setting. Therefore Theorems 1 and 3 alone are
not a persuasive new-theory claim. Theorem 2 is also likely a known DKW/LTT
specialization. A complete novelty audit must search full texts and proofs for
equivalent formulations before any originality language is used. Even if
none is verbatim, this collection may still be too incremental for a Featured
paper.

## 7. Numerical and proof validation

The finite-support proof check for Theorem 2 has now been completed. It is a
proof check rather than a scientific experiment and does not establish the
theorem's probability statement by simulation. The reproducible validator is
`validate_theorem2.py`; its HK receipt is
`<artifact-root>/artifacts/research-upgrade/shift-robust-selective-risk-v1/theorem2-proof-check-20261110/`.

The run used 2,000 random finite-support trials, with 1,983 trials satisfying
the simultaneous deviation event, 951 passing-threshold checks, and 179
margin-oracle checks. Maximum risk excess and maximum oracle shortfall were
both zero to machine precision. The receipt status is `PASS`.

The following checks remain proof-review or future-experiment tasks:

1. Enumerate random three-cell masses `(b,c-b,1-c)` and radii `rho`; solve a
   linear program over target cell masses with the TV constraint and compare
   the LP maximum conditional risk against `min(1,(b+rho)/c)`.
2. Include boundary cases `c=b`, `rho=0`, `rho=c-b`, `rho>c-b`, `c=1`, and
   `b=0`; verify the denominator is positive for the stated attaining law.
3. Simulate continuous and atomic `S` distributions to test the two one-sided
   DKW events and the uniform threshold certificate, including the
   no-certificate outcome.
4. Check the oracle LP on finite score support against sorting by
   `w=alpha-eta` and randomizing at the cutoff; include nonmonotone `eta(s)`
   and verify that a raw-score threshold can be suboptimal.
5. Compare the finite-grid Hoeffding procedure with the continuum DKW rule at
   matched `(N, alpha, rho, delta)` using a protocol frozen before generating
   outcomes. Treat resulting performance comparisons as new experiments,
   not as proof of theorem novelty.

