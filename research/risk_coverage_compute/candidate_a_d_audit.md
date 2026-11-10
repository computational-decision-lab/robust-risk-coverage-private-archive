# Candidate A--D Mathematical Audit

**Status:** independent proof audit of the proposed Risk--Coverage--Compute
objects. This report does not modify the proposal, paper, or existing results.
No model or finite-support experiment was run.

## Executive verdict

| Candidate | Verdict | Required correction |
|---|---|---|
| A: finite-support TV support function and robust-risk root | Correct with explicit support and positive-coverage conditions | Use the LP/support-function identity; define the ratio over positive-coverage laws and return `NO_CERTIFICATE` when that set is empty. |
| B: finite-class split-sample risk/cost certificate | Correct as a conservative bounded-loss certificate | Keep full-information potential-action slates, fixed policy class, iid unit-level sampling, and normalized bounded cost explicit. |
| C: margin-dependent oracle comparison | Correct for the certified lower-coverage objective | Add the positive-coverage margin and state that comparison is to the finite class, not the exact frontier. |
| D: global empirical-TV confidence and `rho+2 eta` transfer | Correct only after replacing the ambiguous frontier notation and separating one-sample and two-sample transfers | Known finite alphabet, simultaneous confidence allocation, exact empirical robust optimization, and a fixed outcome slate are required. The unqualified formula `Gamma_rho^P(pi_hat) >= ...` is not a well-defined theorem. |

The main mathematical boundary is that Candidate D contains two different
claims:

1. A one-sample ball inclusion uses `rho+eta`:
   `U_rho(P) subset U_{rho+eta}(P_hat)`.
2. Comparing a nominal empirical law and a deployment empirical law uses
   `rho+2 eta` only when both empirical laws have an `eta`-radius bound:
   `TV(P,Q) <= TV(P_hat,Q_hat)+eta_P+eta_Q`.

The second statement cannot be inferred from a single empirical law, and two
confidence events must be allocated jointly.

## 1. Finite-support setup and notation

Let the known outcome alphabet be

```
Omega = {1,...,H},       H >= 2,
p,q in Delta_H,
TV(q,p) = (1/2) ||q-p||_1.
```

The known alphabet is the complete support of the unit-level object. It may be
a finite coarsening of a request plus all potential action outcomes, but it
must be fixed before observing the calibration sample. An empirical histogram
over only the observed states is not a valid replacement when unobserved states
can occur under `P`.

For `f in R^H` and `0 <= rho <= 1`, define the TV support function

```
Gamma_p(f;rho)
  = max_{q in Delta_H} {q^T f : (1/2)||q-p||_1 <= rho}.
```

The maximum exists because the feasible polytope is compact. Define the
lower-tail removal value

```
ell_p(f,t)
  = min {u^T f : 0 <= u <= p, 1^T u = t},  0 <= t <= 1,
```

Write `f_max=max_i f_i`.

If the coordinates are sorted as `f_(1) <= ... <= f_(H)`, `ell_p(f,t)` is
obtained by removing mass from the lowest coordinates first, with at most one
fractional boundary coordinate.

## 2. Candidate A: exact LP and support-function identity

### Proposition A1: finite-support LP identity

For every `p`, `f`, and `rho`,

```
Gamma_p(f;rho) = p^T f + rho f_max - ell_p(f,rho).
```

This identity includes `rho=0` and `rho=1`. At `rho=1`, the right side is
`f_max`, as expected because the TV ball contains every point mass. If several
coordinates attain `f_max`, any one of them can receive the added mass.

### Proof

For any feasible `q`, write the signed difference as

```
q-p = v-u,
u=(p-q)_+, v=(q-p)_+,
1^T u = 1^T v = t <= rho,
0 <= u <= p.
```

Then

```
q^T f = p^T f - u^T f + v^T f
       <= p^T f - u^T f + t f_max.
```

For a fixed `t`, the best removal is `ell_p(f,t)` and the best addition puts
all added mass at a maximizer of `f`. The gain is nonnegative because `f_max`
is at least the average value of every removable mass, so an optimizer can use
`t=rho` (ties give zero gain). This gives the displayed formula. The
construction is feasible by removing `u` and adding `rho` mass at a maximizer;
if the same coordinate is used in both operations, choose a maximizer among
the coordinates not removed when possible, or note that equal-value transfer
has zero net effect. Thus the formula agrees exactly with the LP.

### Consequence for TV expectation bounds

For any bounded `f`,

```
Gamma_p(f;rho) <= p^T f + rho (max_i f_i - min_i f_i).
```

This is valid but generally looser than the sorted-tail formula. The bound is
tight only when the TV budget can transfer mass from a minimum-value state to a
maximum-value state with the required amount.

### Candidate A verdict

The LP and support identity are correct finite-support forms of standard TV
mass-transfer duality. They are useful for implementation and for checking
support/attainment semantics, but they should not be presented as a new TV-DRO
theorem without a separate novelty result.

## 3. Candidate A: robust selective-risk root and zero coverage

For a fixed policy, let `A in {0,1}` be automatic completion and
`L in [0,1]` consequence loss. Define

```
D_Q = E_Q[A],
N_Q = E_Q[A L],
Q_rho^+ = {Q : TV(Q,P) <= rho and D_Q > 0}.
```

If `Q_rho^+` is nonempty, define

```
R_rho = sup_{Q in Q_rho^+} N_Q / D_Q.
```

For `r in [0,1]`, define

```
Phi_rho(r) = Gamma_P(A(L-r);rho).
```

### Proposition A2: exact root

Under the nonempty-positive-coverage condition,

```
R_rho = inf {r in [0,1] : Phi_rho(r) <= 0}.
```

### Proof

For every `Q in Q_rho^+`,

```
N_Q / D_Q <= r  iff  N_Q - r D_Q <= 0.
```

For any `Q` with `D_Q=0`, the same numerator-minus-denominator expression is
zero. Therefore `Phi_rho(r)<=0` holds exactly when every positive-coverage law
has ratio at most `r`. Taking the infimum over `r` proves the root identity.
At `r=1`, `A(L-1)<=0` pointwise, so `Phi_rho(1)<=0`; at `r=0`, the support
function is nonnegative. On finite support, `Phi_rho` is continuous and
piecewise linear in `r`, so bisection or breakpoint enumeration is valid.

### Zero-coverage boundary

The root does not by itself guarantee that every admissible law has positive
coverage. For a universal conditional-risk statement, require

```
inf_{TV(Q,P)<=rho} E_Q[A] > 0.
```

When both `A` and `A^c` are structurally nonempty, this infimum is exactly
`max(0,c-rho)`, where `c=P(A)`. Hence `c>rho` is a simple sufficient and,
under that support condition, necessary positivity condition. If `A^c` is
structurally empty, the infimum is one even when `c-rho<1`; the expression
`(c-rho)_+` is then only a conservative lower bound. If `A` is structurally
empty, `Q_rho^+` is empty and the correct output is `NO_CERTIFICATE`, not risk
zero.

If `c<=rho` and `A^c` is available, a law with `Q(A)=0` is admissible. The
ratio is undefined at that law, although the root still characterizes the
supremum over the positive-coverage subfamily. These are different statements
and must not be conflated.

### Binary-loss reduction

If `L=E in {0,1}` and the accepted-error cell is attainable, the three-cell
calculation recovers

```
R_rho = min(1, (b+rho)/c),
b=P(A=1,E=1), c=P(A=1).
```

For continuous `L`, this closed form is not generally valid. The support-root
formula, or the conservative inequality `b+rho <= alpha c`, must be used.

## 4. Coverage lower bound and compute upper bound

### Coverage

For binary `A`,

```
C_rho = inf_{TV(Q,P)<=rho} E_Q[A].
```

If both `A` and `A^c` are structurally nonempty, `C_rho=max(0,c-rho)` and
the bound is attained by moving accepted mass to the rejected cell. If there
is no rejected state in the declared outcome space, `C_rho=1` when `A=1`
everywhere. Therefore the proposed `underline C_rho=(c-rho)_+` is always a
valid lower bound, but it is not always the exact robust coverage.

### Compute cost

For `K in [0,1]`,

```
D_rho = Gamma_P(K;rho) <= min(1, d+rho), d=E_P[K].
```

The exact value is the sorted-tail LP identity from Proposition A1. The bound
`d+rho` is tight only under an attainable low-cost-to-high-cost transfer. For a
constant cost, `D_rho=d`, not `d+rho`. Candidate B's gate `d_hat+eta+rho<=B`
is therefore valid but can be conservative.

## 5. Candidate B: finite-class split-sample certificate

Let `Pi={pi_1,...,pi_M}` be fixed independently of `n` iid full-information
slates. For each policy, `A L`, `A`, and `K` lie in `[0,1]`. Set

```
eps = sqrt(log(6M/delta)/(2n)).
```

The `6M` allocation is conservative: it covers two one-sided deviations for
each of three bounded variables. On an event of probability at least
`1-delta`, simultaneously for every policy,

```
b <= b_hat+eps, b_hat <= b+eps,
c >= c_hat-eps, c_hat >= c-eps,
d <= d_hat+eps, d_hat <= d+eps.
```

Suppose a selected policy satisfies

```
b_hat+eps+rho <= alpha(c_hat-eps),
d_hat+eps+rho <= B,
c_hat-eps > rho.
```

Then on the simultaneous event,

```
b+rho <= alpha c,
d+rho <= B,
c>rho.
```

For the risk step, `f=A(L-alpha)` has range at most one because its values
are in `{-alpha} union [-alpha,1-alpha] union {0}`. Hence

```
sup_Q E_Q[f] <= E_P[f]+rho = b-alpha c+rho <= 0,
```

and every admissible law has positive denominator because `c>rho`. The cost
bound follows from `sup_Q E_Q[K] <= d+rho <= B`.

The theorem also requires `0<=alpha<1`, `0<=rho<=1`, a policy-independent
calibration law, and the empirical estimators to use the same unit-level
sample for each policy's potential outcome. The displayed Hoeffding radius
is valid because all three estimated quantities are in `[0,1]`; if cost is
instead in `[0,K_max]`, multiply the cost radius by `K_max`.

### Conditions and limitations

The proof fails if any of the following is changed without a replacement
argument:

* `Pi` or the score is fitted using the same calibration labels;
* the policy's unselected action outcomes are not observed or otherwise
  identified;
* the statistical unit is a tool call inside a dependent trajectory rather
  than an iid request/episode;
* `rho` or `B` is selected after seeing the calibration outcomes;
* cost or loss is unbounded or not normalized with the stated scale; or
* the TV ambiguity set acts on a different space than the recorded slate.

The certificate remains valid for a data-selected member of a finite fixed
class, but it is a conservative bounded-loss guarantee, not a new general
conformal theorem.

## 6. Candidate C: margin-dependent coverage oracle inequality

Let a population candidate `pi_star` satisfy

```
m_R = alpha c_star - b_star - rho,
m_K = B - d_star - rho,
m_C = c_star-rho.
```

Assume

```
m_R >= 2(1+alpha) eps,
m_K >= 2 eps,
m_C > 2 eps.
```

On the simultaneous event from Candidate B,

```
b_hat_star+eps+rho
  <= b_star+2eps+rho
  <= alpha c_star-2alpha eps
  <= alpha(c_hat_star-eps),
```

and the cost and positive-coverage gates also pass. If `hat pi` maximizes
`c_hat` among passing policies, then

```
c_hat_pi >= c_hat_star,
c_hat_pi >= c_star-2eps.
```

For the certified lower coverage objective
`underline C_rho(pi)=(c_pi-rho)_+`, the positive margin gives

```
underline C_rho(hat pi)
  >= underline C_rho(pi_star)-2eps.
```

This is a finite-class, margin-qualified comparison. If no policy passes, the
procedure returns `NO_CERTIFICATE` and no oracle inequality is asserted. The
comparison is not to the unrestricted population frontier, and it is not a
claim that the selected policy has minimum expected compute.

## 7. Candidate D: global empirical-TV confidence radius

### Proposition D1: one empirical law

Let `P_hat` be the histogram of `n` iid draws from a known finite alphabet of
size `H>=2`. The Weissman multinomial inequality gives

```
Pr(||P_hat-P||_1 >= x)
  <= (2^H-2) exp(-n x^2/2).
```

Therefore, with

```
eta(n,H,delta)
  = min(1, sqrt(log((2^H-2)/delta)/(2n))),
```

we have `TV(P_hat,P)<=eta` with probability at least `1-delta`.

On this event, for every `rho`,

```
U_rho(P) subset U_min(1,rho+eta)(P_hat).
```

Consequently, for every bounded `f`,

```
Gamma_P(f;rho)
  <= Gamma_P_hat(f; min(1,rho+eta)).
```

Applying the same inclusion to `-f` gives the corresponding lower-expectation
inequality. The result is uniform over every fixed or data-selected policy
whose loss/cost function is a function on the same fixed finite alphabet; no
union bound over policies is needed. If policy fitting changes the outcome
slate itself, this uniformity does not apply.

The radius is useful only when it is below one. For continuous or unknown
support, if `P` is nonatomic then the empirical distribution is singular with
respect to `P` and the global TV distance is one almost surely. If `P` has a
nonatomic component, its mass gives a corresponding lower bound on this TV
distance. Without a known finite alphabet, the stated Weissman radius is
unavailable, so this route is generally vacuous.

### Proposition D2: two empirical laws and the source of `rho+2 eta`

Let `P_hat` and `Q_hat` be empirical laws from samples of `P` and `Q`. Suppose
simultaneously

```
TV(P_hat,P) <= eta_P,
TV(Q_hat,Q) <= eta_Q.
```

Then the triangle inequality gives

```
TV(P,Q)
  <= eta_P + TV(P_hat,Q_hat) + eta_Q.
```

If `eta_P=eta_Q=eta`, this is the advertised
`rho_true <= rho_hat+2eta`, where `rho_hat=TV(P_hat,Q_hat)`. To obtain overall
confidence `1-delta`, allocate `delta_P+delta_Q<=delta` and use each sample's
radius at its allocated failure probability. Using the same radius computed at
failure probability `delta` for both samples only gives the union-bound
guarantee `1-2delta` in general.

The two-sample result is about estimating a shift radius. It is not the same
as the one-sample inclusion, which requires only `rho+eta` around an empirical
nominal center.

### Proposition D3: corrected `rho+2 eta` oracle comparison

Let

```
r1 = min(1,rho+eta),
r2 = min(1,rho+2eta).
```

Let `F_r^P(alpha,B)` be the exact frontier over a fixed policy universe,
using robust coverage `C_r^P`, risk `R_r^P`, cost `D_r^P`, and the positivity
condition `c_pi>r`. Let `F_hat_{r1}^{P_hat}(alpha,B)` be the same exact robust
optimization with `P_hat` as center and radius `r1`. Assume an optimizer
`pi_hat` exists and is selected from the same fixed slate/policy universe.
Then, on `TV(P_hat,P)<=eta`,

```
C_rho^P(pi_hat) >= F_r2^P(alpha,B).
```

### Proof

For every policy feasible for the true frontier at radius `r2`,

```
U_r1(P_hat) subset U_r2(P),
```

because `TV(P_hat,P)<=eta`; if `rho+eta<1` this follows by adding radii, and
if clipping makes `r2=1` it follows because the radius-one ball is the full
simplex. Therefore its
empirical-center risk and cost are no larger than the true radius-`r2` risk
and cost, and its empirical-center coverage is no smaller than its true
radius-`r2` coverage. It is thus feasible for the empirical optimization, so
the empirical optimizer has at least as much empirical robust coverage. On the
other hand,

```
U_rho(P) subset U_r1(P_hat),
```

so the true radius-`rho` coverage of `pi_hat` is no smaller than its empirical
radius-`r1` coverage. Combining the two inequalities and taking the supremum
over true radius-`r2` feasible policies proves the result.

The notation must be `C_rho^P(pi_hat)` (or a clearly defined robust-coverage
functional). The expression `Gamma_rho^P(pi_hat)` in the proposal is not a
valid statement: `Gamma` takes a bounded function as its argument, not a
policy, unless the function is explicitly supplied.

This oracle comparison assumes exact optimization of the empirical robust
frontier. With optimization error `xi`, the right-hand side is reduced by
`xi`. If there is no empirical feasible policy, the procedure returns
`NO_CERTIFICATE` and the comparison does not apply.

## 8. Counterexamples and failure modes

### 8.1 Uninflated empirical shift radius

Take a two-state alphabet whose state records accepted loss, and let

```
P=(0.6,0.4), Q=(0.4,0.6),
P_hat=Q_hat=(0.5,0.5).
```

Then `TV(P,Q)=0.2`, while each empirical law is at TV distance `0.1` from
its population law and the observed empirical shift is zero. If every point is
accepted and the second state has loss one, the empirical risk is `0.5` but
the deployment risk is `0.6`. A target `alpha=0.55` would pass an uninflated
empirical check and fail in deployment. The `rho_hat+2eta=0.2` inflation
closes this particular triangle gap.

### 8.2 Zero coverage is not zero risk

On a singleton alphabet with `A=0` everywhere, every admissible law has zero
coverage. A root computation may return zero because `A(L-r)` is identically
zero, but selective risk is undefined. The correct output is `NO_CERTIFICATE`.

### 8.3 The `(c-rho)_+` coverage expression can be conservative

On a singleton alphabet with `A=1` everywhere, `c=1` and the exact worst-case
coverage is one for every `rho`, while `(c-rho)_+=1-rho`. The expression is a
valid lower bound, not an equality without an attainable rejected state.

### 8.4 One confidence radius cannot certify two empirical laws

If each empirical-TV event has failure probability `delta`, their intersection
has only the elementary guarantee `1-2delta` without additional structure.
The advertised two-sample `rho+2eta` statement at confidence `1-delta`
requires `delta/2` (or another split) for each law.

### 8.5 Unknown or continuous support

For continuous observations, an empirical atomic law and a nonatomic
population law are mutually singular, giving TV distance one almost surely.
The finite-alphabet Weissman radius is unavailable. Coarsening to a finite
histogram changes the outcome space and must be treated as a new estimand,
with binning fixed before the data and all losses/costs evaluated on the
coarsened unit.

### 8.6 Data-dependent policy that changes potential outcomes

Global TV concentration controls every function on a fixed alphabet, including
post-hoc selection from a fixed universe of functions. It does not control a
procedure that fits a model from the same data and thereby changes the action
outcomes `A_j,L_j,K_j` themselves, unless the training randomness and fitted
object are included in the unit-level outcome space or a separate sample is
used.

## 9. Matching lower bound for the `rho+2 eta` geometry

The factor two has a simple geometric lower bound. It is separate from any
claim that the Weissman radius itself is statistically optimal.

### Proposition D4: no smaller universal ball inclusion

Fix `0<eta`, `rho`, and `rho+2eta<1`. On the binary alphabet, let

```
P       = (1,0),
P_hat   = (1-eta,eta),
r1      = rho+eta,
Q_star  = (1-eta-r1, eta+r1).
```

Then

```
TV(P_hat,P)=eta,
TV(Q_star,P_hat)=r1,
TV(Q_star,P)=rho+2eta.
```

Therefore `Q_star` lies in `U_{rho+eta}(P_hat)` but lies outside
`U_{rho+2eta-epsilon}(P)` for every `epsilon>0` small enough. Consequently,
no implication of the form

```
TV(P,P_hat)<=eta
  => U_{rho+eta}(P_hat) subset U_{rho+2eta-o(eta)}(P)
```

can hold uniformly over finite-support distributions. The same example
separates support values: for `f=1{state 2}`,

```
Gamma_P(f;rho+2eta-epsilon) = rho+2eta-epsilon,
Gamma_P_hat(f;rho+eta) = eta+rho+eta,
```

so the empirical robust supremum cannot be treated as a true robust supremum
at a smaller comparator radius for all bounded functions.

### Proof and interpretation

The displayed TV distances are absolute differences of the second coordinate
in a binary simplex. The triangle inequality is attained along this line, so
the bound `r1+eta=rho+2eta` is exact for ball inclusion. This is a geometric
impossibility result: it applies even if the event
`TV(P,P_hat)<=eta` is handed to the analyst by an oracle. It does not say that
the statistical confidence radius `eta` is the smallest possible one.

### Statistical versus geometric limits

The Weissman radius can be conservative. Tighter multinomial confidence sets,
likelihood-ratio regions, or structural assumptions may reduce `eta`; that is
a statistical improvement. In contrast, after only the deterministic event
`TV(P,P_hat)<=eta` is known, the factor two in a two-sided empirical shift
comparison cannot be removed uniformly by a sharper triangle manipulation.

For the confidence-radius order itself, take the binary alphabet and
`P=Bernoulli(1/2)`. Then
`TV(P_hat,P)=|p_hat-1/2|`, and the central limit theorem gives
`sqrt(n) TV(P_hat,P) => |N(0,1/4)|`, a nondegenerate random variable. Thus any
radius `eta_n=o(n^{-1/2})` has coverage tending to zero for this fixed `P`;
no uniform confidence statement at fixed `1-delta>0` can use that smaller
order. This proves only the `n^{-1/2}` order for fixed `H=2`. It does not prove
the Weissman constant or its `H` dependence is optimal, nor does it improve
the radius by exploiting model structure.

## 10. Required edits before any theorem claim

1. Replace Candidate D's `Gamma_rho^P(pi_hat)` by a defined robust coverage
   functional, and define the empirical robust frontier being optimized.
2. State the known finite alphabet and complete-slate assumption. Do not use
   the global-TV route for raw continuous prompts, logits, or trajectories.
3. Separate the one-sample `rho+eta` ball inclusion from the two-sample
   empirical-shift `rho+2eta` triangle inequality.
4. Allocate confidence across nominal and deployment empirical laws; do not
   reuse a single `delta` twice.
5. Include positivity (`c_pi>rho` or an exact lower-coverage condition) in the
   exact frontier and return `NO_CERTIFICATE` when no positive-coverage policy
   exists.
6. State that Candidate A--D are standard or proof-audited specializations
   until a direct novelty comparison establishes a stronger result.
