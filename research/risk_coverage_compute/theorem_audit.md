# Risk--Coverage--Compute theorem audit

**Date:** 2026-11-10
**Status:** proof-audited candidate; novelty remains `NOT ESTABLISHED`
**Scope:** prospective extension only. The frozen v8 manuscript, PDF, ZIP and
GitHub repository are unchanged.

## Decision

The proposed multi-action extension is mathematically coherent after three
wording corrections:

1. The support-function root is an exact population identity only after the
   TV ambiguity space, deployment support, and positive-coverage convention
   are explicit.
2. The finite-class risk/cost gate is a valid sufficient certificate, but it
   is a standard simultaneous concentration construction, not a new general
   adaptive-compute theorem.
3. The global finite-support empirical-TV construction gives a valid
   radius-inflated oracle comparison. Its `2 eta_n` inflation follows from two
   triangle-inequality inclusions, so this is an empirical-DRO corollary
   unless paired with a lower bound, an action-dependent ambiguity result, or
   a partial-feedback theorem.

No foundation-model or agent experiment is justified by this audit alone.

## 1. Exact support functional

Let `P` be a probability law on a declared support `Omega`, and use
`TV(Q,P) = sup_G |Q(G)-P(G)|`. For bounded measurable `f`, define

```
sigma_rho^P(f) = sup_{TV(Q,P)<=rho} E_Q[f]
L_P^f(t) = inf_{0<=mu<=P, mu(Omega)=t} integral f dmu.
```

When deployment laws may place mass anywhere in the declared support,

```
sigma_rho^P(f) = E_P[f] + rho sup_Omega(f) - L_P^f(rho).
```

For `Q-P = nu_plus - nu_minus`, the removed measure satisfies `nu_minus <= P`
and both Jordan masses equal `t=TV(Q,P)`. Therefore
`E_Q[f]-E_P[f] <= t sup(f)-L_P^f(t)`. The right side is nondecreasing in `t`,
so the bound at `rho` follows. Conversely, remove a lower-tail submeasure of
mass `rho` and add the mass at (or arbitrarily close to) the support
supremum. If deployment laws are restricted to a smaller support family,
the displayed expression remains an upper bound; equality needs admissible
extremal laws.

## 2. Conditional consequence risk

For a fixed policy let `A in [0,1]` be automatic completion and `L in [0,1]`
its bounded consequence loss. Define

```
R_rho = sup_{Q: TV(Q,P)<=rho, E_Q[A]>0} E_Q[A L] / E_Q[A].
Phi_rho(r) = sigma_rho^P(A (L-r)).
```

Then

```
R_rho = inf { r in [0,1] : Phi_rho(r) <= 0 }.
```

For each positive-coverage `Q`, the ratio is at most `r` exactly when
`E_Q[A(L-r)] <= 0`. Thus `Phi_rho(r)<=0` is equivalent to the uniform ratio
bound. `Phi_rho` is nonincreasing and `Phi_rho(1)<=0`. If the intended
guarantee requires every law in the ball to have a defined denominator, impose
`E_P[A]>rho` (or the exact lower-support condition). If zero-coverage laws
are excluded from the supremum, state that convention; do not evaluate a
conditional ratio at a zero denominator.

`A` and `L` must be fixed measurable functions of the declared unit-level
observation for this argument. If a router or execution path is randomized,
either put its random seed/outcome in the transported observation or define a
fixed kernel and specify that the TV perturbation acts before that kernel; the
two ambiguity sets are not interchangeable.

For binary `L=E` and deterministic `A=1_{A0}`, this reduces to the v8
three-cell formula `min(1,(b+rho)/c)` when the accepted-error cell can receive
transported mass. Continuous consequence loss does not reduce to that formula.

## 3. Finite-class risk and cost certificate

For a finite class `Pi` fixed before calibration, let
`b_pi=E[A_pi L_pi]`, `c_pi=E[A_pi]`, `d_pi=E[K_pi]`, with all three
observables in `[0,1]`. On `n` iid full-information calibration units, set

```
eps = sqrt(log(6 |Pi| / delta) / (2 n)).
```

Three one-sided Hoeffding bounds and a union bound give, with probability at
least `1-delta`, simultaneously for all policies,

```
b_pi <= b_hat_pi + eps
c_pi >= c_hat_pi - eps
d_pi <= d_hat_pi + eps.
```

Therefore the gate

```
b_hat_pi + eps + rho <= alpha (c_hat_pi - eps)
d_hat_pi + eps + rho <= B
c_hat_pi - eps > rho
```

implies for every `Q` in the declared TV ball:

```
E_Q[A_pi L_pi] / E_Q[A_pi] <= alpha
E_Q[K_pi] <= B
E_Q[A_pi] >= c_pi - rho > 0.
```

The risk implication uses the range-one function `A(L-alpha)`, whose
expectation increases by at most `rho` under this TV convention. This is a
valid split-sample certificate. It is not arbitrary function learning and
does not support a first-joint-risk/coverage/cost claim given SCoRE, Yu--Liu,
conformal risk control, and cost-aware routing precedents.

## 4. Global finite-support empirical-TV construction

Assume the complete potential-outcome transcript has known finite support of
size `H >= 2`. For empirical law `P_hat`, the Weissman multinomial bound gives

```
Pr{TV(P_hat,P) > eta_n} <= delta
eta_n = sqrt(log((2^H - 2)/delta) / (2 n)),
```

clipped at one. On this event, with `r1=min(1,rho+eta_n)` and
`r2=min(1,rho+2 eta_n)`, the triangle inequality gives

```
U_rho(P)       subset U_r1(P_hat)
U_r1(P_hat)    subset U_r2(P).
```

The first inclusion makes an empirical optimizer feasible for certification
at true radius `rho`. For the robust coverage functional
`C_rho^P(pi)=inf_{Q in U_rho(P)} E_Q[A_pi]`, the same inclusion gives
`C_rho^P(pi_hat) >= C_r1^P_hat(pi_hat)`. Any policy feasible at true radius
`r2` is feasible for the empirical optimization by the second inclusion, and
its empirical worst-case coverage is at least its true worst-case coverage at
`r2`. Hence an empirical optimizer satisfies

```
C_rho^P(pi_hat) >= F_r2^P(alpha,B),
```

provided the population and empirical frontiers use the same positive
coverage convention and the empirical feasible set is nonempty. This is a
deterministic consequence of ball inclusion on the confidence event; it
avoids a policy-class union bound.

The result is useful only when `H` is small relative to `n`. For a continuous
transcript, an empirical law is typically singular to the population and the
TV distance is one. Coarsening a transcript changes the estimand and must be
predeclared. The confidence radius also requires the complete slate outcomes;
chosen-action-only logs do not identify unobserved counterfactual actions.

The full slate is sufficient for one confidence event across all policies,
but is not necessary to compute the robust value of a single frozen policy:
TV contracts under the policy-outcome map, and any law on that mapped outcome
can be lifted by retaining the nominal conditional distribution within each
fiber. Thus the fixed-policy envelope depends on the policy-induced marginal
law. Full-slate observation matters here as a convenient shared-data design
for selecting across policies; action-only logs instead need an explicit
randomized logging/OPE design and do not identify the slate joint law.

The proposal's oracle notation must also be corrected: `Gamma` is a support
functional that takes a bounded function, not a policy. The valid statement
uses the explicitly defined robust coverage `C_rho^P(pi_hat)`. If empirical
frontier optimization has error `xi`, the oracle lower bound loses `xi`. A
two-empirical-center shift comparison also needs its confidence failures split
across the two centers; reusing one `delta` gives only `1-2 delta` under the
elementary union bound.

## 5. Novelty boundary and release gate

The global-TV result is a standard empirical-DRO corollary, and the
finite-class certificate composes standard Hoeffding bounds with the v8 TV
inequality. The current novelty status remains `NOT ESTABLISHED`. The only
credible path to a stronger contribution is to prove a result that does not
follow from these compositions, such as:

- a matching minimax lower bound showing the `2 eta_n` radius inflation is
  unavoidable for a specified finite-support policy problem;
- an action-dependent/shared-TV ambiguity theorem that is strictly sharper
  than separate per-action certificates; or
- a partial-feedback result with a valid logging/overlap design that handles
  missing action outcomes rather than assuming a full slate.

Any manuscript should say “full-information potential-outcome slate,”
“declared TV radius,” and “finite-support transcript.” It should not claim
unknown-shift estimation, general foundation-model output validity, or novel
compute allocation from these results alone. Tool calls remain clustered
within a full task trajectory.

The code audit at `theory/risk_coverage_compute/finite_support_audit.py`
compares the finite-support support identity with a linear program, checks an
independent LP risk root, and verifies the two set inclusions. It is a proof
check, not an experiment or novelty evidence. No costly model run should start
until the novelty gate changes status.
