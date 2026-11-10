# Risk--Coverage--Compute Frontier: Minimal Theory and Preregistered Study Design

**Status:** prospective theory and experiment proposal. No model outputs,
foundation-model cohort, or agent trajectory is included in this document.

**Relationship to v8:** this proposal inherits v8's event-level total-variation
(TV) ambiguity convention, its distinction between marginal accepted-loss mass
and conditional selective risk, and its split-sample finite-class certificate.
It does not claim that the proposed multi-action results are already proved,
novel, or Featured-level. A theorem audit against SCoRE, Yu--Liu, CRC/LTT,
Robust Validation, selective classification under shift, and adaptive-inference
work is a release gate.

## 1. What v8 establishes and what remains open

The v8 object is a fixed score and a binary acceptance event. For a nominal law
`P`, accepted-error mass `b=P(A intersect E)`, coverage `c=P(A)`, and an
event-level TV ball

```
U_rho(P) = {Q : TV(Q,P) <= rho},
TV(Q,P) = sup_G |Q(G)-P(G)|,
```

the deterministic three-cell calculation gives

```
sup_{Q in U_rho(P)} Q(A intersect E)/Q(A)
    = min(1, (b + rho)/c),
```

when the accepted-error cell is attainable and `c>0`. Thus the sharp binary
certificate is `b + rho <= alpha c`. The v8 finite-class theorem selects a
rule after calibration from a class fixed independently of the calibration
sample, using simultaneous Hoeffding bounds. Its oracle comparison is
margin-dependent and does not learn an arbitrary conditional-error function.

The proposed upgrade asks a narrower, formal question:

> Given a finite set of actions with different losses and compute costs, how
> much automatic completion can a fixed routing policy certify under a declared
> deployment TV envelope and a compute budget?

The upgrade must preserve v8's boundaries. In particular, it does not estimate
an unknown high-dimensional TV radius, does not treat tool calls within one
trajectory as iid observations, and does not infer unobserved counterfactual
action outcomes from a single logged action without an additional design.

## 2. Minimal formal setup

### 2.1 Full-information action slate

Let one statistical unit be a request or a complete task episode, not an
individual token or tool call. A nominal unit is

```
Z = (S, (A_j, L_j, K_j)_{j in J}) ~ P,
```

where:

* `S` is information observable before the final route is chosen;
* `J` is a finite action set, including `abstain`;
* `A_j in {0,1}` indicates whether action `j` completes automatically;
* `L_j in [0,1]` is consequence-weighted loss for action `j`;
* `K_j in [0,1]` is normalized compute cost (token, GPU-second, or a
  preregistered composite cost).

An action `j` represents a complete, frozen inference route (for example,
small-model only, large-model only, or a fixed small-model-plus-verifier
pipeline). If the router first runs a probe and then routes based on its output,
the probe output belongs to `S` and its cost must be included in every route
that uses it. The minimal theory does not cover a policy that adaptively
chooses later actions from intermediate outputs unless that entire finite
history policy and its trajectory outcomes are made the unit-level action
slate. The tuple contains a full action slate. It can be obtained from a simulator,
an offline replay with every action evaluated, or separate independent runs for
each action. A single trajectory that observes only the selected action does
not satisfy this setup. For an abstention action, set `A_j=0`; its loss may be
recorded for diagnostics but does not enter accepted loss.

An action policy is a deterministic map `pi:S -> J`. The candidate policy
class `Pi={pi_1,...,pi_M}` is fixed before calibration. For each policy define

```
A_pi = A_{pi(S)},
L_pi = L_{pi(S)},
K_pi = K_{pi(S)},
b_pi = E_P[A_pi L_pi],
c_pi = E_P[A_pi],
d_pi = E_P[K_pi].
```

All expectations are over the unit-level nominal law. If a policy chooses an
action from additional randomness, that randomizer must be included in `Z` or
the ambiguity set must explicitly state whether it can be transported. The
default proposal uses deterministic policies to avoid the randomizer ambiguity
identified in the v8 theory note.

### 2.2 Deployment uncertainty and exact population objects

The declared deployment set is

```
U_rho(P) = {Q : TV(Q,P) <= rho},   0 <= rho <= 1.
```

The policy is frozen while `Q` changes. Define exact robust quantities

```
R_rho(pi) = sup_{Q in U_rho(P), E_Q[A_pi]>0}
            E_Q[A_pi L_pi] / E_Q[A_pi],

C_rho(pi) = inf_{Q in U_rho(P)} E_Q[A_pi],

D_rho(pi) = sup_{Q in U_rho(P)} E_Q[K_pi].
```

For binary completion, the conservative lower bound
`C_rho(pi) >= (c_pi-rho)_+` always holds. It is exact when the rejected cell
is attainable; if a policy accepts every point and no rejected state exists,
the exact lower coverage can be larger. For bounded cost, `D_rho(pi)` is an
exact TV support-function quantity; the simple upper bound
`D_rho(pi) <= d_pi+rho` is always valid because `K_pi in [0,1]`.

For any bounded measurable `f`, define the TV support functional

```
Gamma_P(f;rho) = sup_{Q in U_rho(P)} E_Q[f]
              = E_P[f] + rho sup(f) - L_P(f,rho),

L_P(f,rho) = inf_{0 <= nu <= P, nu(Omega)=rho} int f dnu.
```

The equality is interpreted as a supremum when the extremal value is not
attained. It is the standard TV mass-transfer identity: remove the lowest
`f`-mass and add it at the highest attainable value.

### 2.3 Exact and certifiable frontiers must be separated

The exact population risk--coverage--compute frontier is

```
F_exact(rho,alpha,B)
  = sup_{pi in Pi} C_rho(pi)
    subject to R_rho(pi) <= alpha, D_rho(pi) <= B, and c_pi > rho.
```

The finite-sample procedure below optimizes a conservative certified-coverage
objective and uses the tractable sufficient constraints

```
b_pi + rho <= alpha c_pi,
d_pi + rho <= B,
c_pi > rho.
```

They define a certified frontier `F_cert <= F_exact`, with objective
`underline C_rho(pi)=(c_pi-rho)_+`. When loss is binary and
the accepted-error cell is attainable, the risk constraint is sharp by the v8
three-cell result. For genuinely continuous consequence loss, the inequality
is a valid bounded-loss certificate but need not characterize `R_rho` exactly.
This distinction is part of the primary claim, not an appendix caveat.

## 3. Theorem candidates

The following are candidates for a future paper. Each must pass a line-by-line
proof audit and novelty comparison before being called a contribution.

### Candidate Theorem A: exact multi-action TV risk characterization

For a fixed deterministic policy `pi` with positive nominal coverage, set

```
f_{pi,r}(Z) = A_pi (L_pi-r),
Phi_{pi,rho}(r) = Gamma_P(f_{pi,r};rho).
```

Then the exact robust selective risk is the one-dimensional support-function
root

```
R_rho(pi) = inf { r in [0,1] : Phi_{pi,rho}(r) <= 0 },
```

provided the policy has positive accepted mass under every law for which the
conditional ratio is asserted (a sufficient condition is `c_pi>rho`). The
function `Phi_{pi,rho}` is nonincreasing in `r`, so the value is computable by
bisection on a finite action slate. If `L_pi=E_pi` is binary, the formula
reduces to `min(1,(b_pi+rho)/c_pi)` under the v8 attainment condition.

This is a specialization of TV support duality and linear-fractional risk; its
novelty is **not established**. Its value in the proposal is to prevent a
continuous consequence loss from being incorrectly treated as a binary-error
three-cell problem.

### Candidate Theorem B: split-sample finite-class risk-and-cost certificate

Assume `Pi` is finite and fixed independently of `n` iid full-information
calibration units. Let

```
hat b_pi = n^{-1} sum_i A_{pi,i} L_{pi,i},
hat c_pi = n^{-1} sum_i A_{pi,i},
hat d_pi = n^{-1} sum_i K_{pi,i},
eps = sqrt(log(6 M/delta)/(2 n)).
```

Select the policy maximizing `hat c_pi` among policies satisfying

```
hat b_pi + eps + rho <= alpha (hat c_pi - eps),
hat d_pi + eps + rho <= B,
hat c_pi - eps > rho.
```

Return `NO_CERTIFICATE` if the feasible set is empty. With probability at
least `1-delta`, every selected policy satisfies, simultaneously for every
`Q in U_rho(P)`,

```
E_Q[A_pi L_pi] / E_Q[A_pi] <= alpha,
E_Q[K_pi] <= B,
E_Q[A_pi] >= c_pi-rho > 0.
```

The proof is a finite union of Hoeffding bounds for `A L`, `A`, and `K`, the
bounded-loss TV inequality

```
E_Q[A L - alpha A]
 <= E_P[A L - alpha A] + rho,
```

and `E_Q[K] <= d+rho`. It is a valid certificate, not a claim of a new
general conformal theorem.

### Candidate Theorem C: margin-dependent coverage--compute oracle gap

Let `pi_star in Pi` satisfy the nominal margins

```
m_R = alpha c_{pi_star} - b_{pi_star} - rho,
m_K = B - d_{pi_star} - rho.
```

If

```
m_R >= 2(1+alpha) eps,
m_K >= 2 eps,
c_{pi_star} - rho > 2 eps,
```

then, on the same `1-delta` event, `pi_star` passes all three parts of the
empirical gate. If `hat pi` is the empirical-coverage maximizer among passing
policies, then

```
c_{hat pi} >= c_{pi_star} - 2 eps,
underline C_rho(hat pi) >= underline C_rho(pi_star) - 2 eps,
underline C_rho(pi) = (c_pi-rho)_+.
```

`underline C_rho` is a certified lower bound on worst-case coverage and need
not equal the exact `C_rho` if the rejected cell is unavailable. The
comparison is only against margin-qualified policies in the finite class. It
is not an unconditional comparison with the exact frontier, and it does not
imply that `hat pi` has lower compute than an infeasible policy.

A useful theorem-check target is a least-favourable finite support where both
the risk slack and cost slack are active. The empirical procedure should then
show the predicted `2 eps` coverage penalty and fail with `NO_CERTIFICATE`
when the margins are below the sampling term.

### Candidate Theorem D: global finite-support TV confidence set

Suppose the complete unit-level outcome slate lies in a known finite alphabet
of size H >= 2, fixed before calibration. If P-hat is the empirical law of n
iid units, the
Weissman multinomial inequality yields

    TV(P-hat,P) <= eta_n,
    eta_n = sqrt(log((2^H-2)/delta)/(2n))

with probability at least 1-delta, clipped at one. Set

    r1 = min(1, rho + eta_n),
    r2 = min(1, rho + 2 eta_n).

On this event, `U_rho(P) subset U_r1(P-hat) subset U_r2(P)`. Let `F_r^P`
denote the exact frontier in Section 2.3 with center P and radius r,
including its positive-coverage condition. If an exact optimizer pi-hat of
the empirical frontier at center P-hat and radius r1 exists, then

    C_rho^P(pi-hat) >= F_r2^P(alpha,B).

The first inclusion certifies the empirical optimizer at true radius rho. The
second makes every policy feasible at true radius r2 feasible for the
empirical optimization and bounds its empirical robust coverage below by its
true robust coverage at r2. This route avoids a union bound over policies
because one confidence event controls every bounded function on the fixed
finite alphabet. The factor 2 is exact for this two-inclusion argument on a
binary simplex, but does not establish optimality of eta_n or a new statistical
rate. With empirical optimization error xi, subtract xi from the right side.

This route permits data-adaptive policy selection only for policies acting on
the fixed outcome slate, and is useful only when H is small enough for eta_n
to be non-vacuous. For H=16, delta=0.05, and eta_n=0.02, it needs about
18,000 independent units; H=32 needs about 32,000. A continuous transcript
generally has empirical TV distance one from its population. Coarsening the
transcript changes the estimand and must be justified. The ball-inclusion proof
is a standard empirical-DRO argument; a binary-simplex geometry example does
not by itself establish a nontrivial novelty claim.

## 4. Proof sketch and assumptions that cannot be hidden

Candidate A follows by writing

```
E_Q[A(L-r)] <= 0  iff  E_Q[A L]/E_Q[A] <= r
```

for positive accepted mass, then applying the TV support identity and taking
the smallest valid root. The binary reduction follows from the three cells
`accepted-error`, `accepted-correct`, and `rejected`.

Candidate B uses a simultaneous event for all `pi`:

```
b_pi <= hat b_pi+eps,  hat b_pi <= b_pi+eps,
c_pi >= hat c_pi-eps,  hat c_pi >= c_pi-eps,
d_pi <= hat d_pi+eps.
```

The risk gate gives `b_pi+rho <= alpha c_pi`; the cost gate gives
`d_pi+rho <= B`. Since `A_pi(L_pi-alpha)` has range at most one, the TV
expectation increase is at most `rho`, proving conditional-risk control. The
coverage gate and `alpha<1` imply positive deployment acceptance. Candidate C
uses the reverse deviations to show that a margin-qualified `pi_star` passes,
then compares empirical coverages and subtracts two concentration radii.

The proof requires all of the following:

1. `Pi`, `alpha`, `rho`, `B`, and `delta` are fixed before calibration.
2. The score, action implementations, and policy class are frozen independently
   of calibration outcomes. Fitting the router on the same labels invalidates
   the finite-class Hoeffding argument unless a capacity bound or split is used.
3. Calibration units are iid at the stated unit level. For agent studies, the
   unit must be a complete trajectory or episode; tool calls within a trajectory
   are not iid rows.
4. Full action slates are available, or a separate valid design supplies each
   policy's potential outcome. Missing counterfactual actions cannot be filled
   in by a single selected-action log without assumptions. The TV ball acts on
   the joint slate; separate per-action TV bounds do not automatically imply
   this joint bound without a coupling argument.
5. `rho` is known or is an independent valid upper confidence bound. There is no
   distribution-free estimator of a high-dimensional TV radius in this theorem.
6. The ambiguity set acts on the full unit-level tuple. If a selector coin,
   decoding randomness, or adaptive state is transported differently, the
   outcome space and TV model must be changed explicitly.
7. Costs are normalized to `[0,1]` before the bound. Any composite token/GPU/
   latency cost and its normalization must be preregistered.

## 5. Failure criteria and non-claims

The proposed work is stopped or downgraded to a diagnostic if any of the
following occurs:

* The exact support-root theorem cannot be proved for the stated outcome space.
* A theorem comparison shows Candidate B or C is a direct restatement of
  Yu--Liu, SCoRE, CRC/LTT, or a standard robust-validation corollary with no
  nontrivial TV/action-cost distinction.
* No finite-support setting yields positive certified coverage with both risk
  and cost constraints, or the observed certified frontier is vacuous at the
  planned sample sizes.
* The full-information slate cannot be produced without changing the policy
  estimand, or the action outputs are dependent in a way not covered by the
  declared unit-level concentration.
* The supplied or estimated `rho` has no defensible operational construction.
  A failed radius audit means `NO_CERTIFICATE`, not an assumed radius.
* The implementation reports only realized risk/cost while omitting the
  simultaneous upper bounds, `NO_CERTIFICATE` cells, or the oracle gap.
* A configuration or model-version stress law lies outside the declared TV
  envelope. It may be reported as a failure diagnostic but cannot be used as
  evidence for the certificate.

The study will not claim arbitrary distribution-shift validity, automatic
unknown-shift detection, safe agent deployment, fairness, or lower operational
cost without a separately stated theorem and estimand. Agent trajectories are a
future extension, not part of the minimal theorem.

## 6. Preregistered experiment matrix (after theorem gate)

No model experiment should start until Sections 2--5 pass proof and novelty
review. The smallest empirical matrix is:

| Arm | Unit | Actions | Shift construction | Primary purpose |
|---|---|---|---|---|
| Synthetic slate | iid request with all potential outcomes | small, large, reason, verify, abstain | exact controlled mixture `Q=(1-rho)P+rho R` | theorem sharpness and non-vacuity |
| Frozen model replay | independent prompt, full replay slate | two model/configuration actions plus abstain | prompt/decoding/quantization mixture with declared traffic fraction | operational-shift feasibility |
| Cost sensitivity | same units and outputs | same actions | no new shift | risk--coverage--compute Pareto curves |

The primary empirical unit is the prompt or task, with all action outputs
generated before calibration labels are inspected. Paired outputs for one
prompt are retained as one cluster, not counted as independent rows. A model
configuration change is represented by a controlled mixture with known `rho`;
an unmeasured real-world TV distance is not inferred from a few samples.
Concretely, if `R` is a separately frozen stress law and
`Q_lambda=(1-lambda)P+lambda R`, then
`TV(P,Q_lambda)=lambda TV(P,R) <= lambda`; declaring `rho=lambda` is valid
without estimating the high-dimensional TV distance. A complete replacement
of `P` by `R` requires a new radius or a new calibration law.

For each arm, freeze the policy class, action costs, `alpha`, `B`, `rho`,
`delta`, sample splits, random seeds, and failure handling before outcomes are
generated. Compare:

* always-small, always-large, and fixed abstention;
* nominal confidence routing;
* robust certified routing (the proposed finite-class gate);
* exact finite-support oracle, when all potential outcomes are known.

Report realized and certified selective risk, robust coverage, compute cost,
certification rate, `NO_CERTIFICATE` rate, oracle coverage gap, and P50/P95
latency only as descriptive system measures. A direct stress configuration
outside the envelope is a boundary diagnostic, never a positive certification
result.

## 7. Sample-size and power planning

For `M` policies, family failure probability `delta`, and target robust risk
margin `m_R`, cost margin `m_K`, the Hoeffding radius is

```
eps(n) = sqrt(log(6M/delta)/(2n)).
```

Sufficient conditions for a margin-qualified oracle policy to pass are

```
n >= 2(1+alpha)^2 log(6M/delta) / m_R^2,
n >= 2 log(6M/delta) / m_K^2.
n > 2 log(6M/delta) / m_C^2,  where m_C = c_pi_star-rho > 0.
```

The strict inequality in the last condition matches the strict gate
`c_hat_pi-eps > rho`; equality in the sample-size bound only gives
`c_pi_star-rho >= 2 eps` and does not guarantee that gate. The last condition
is needed to ensure that the oracle policy passes the positive-coverage gate.
The planned certified-coverage regret is at most
`2 eps(n)`. Before collecting model
outputs, choose a non-vacuous synthetic regime with known `m_R` and `m_K` and
verify that the planned `n` gives a target regret (for example, `<=0.02`).
If the operational arm cannot meet this margin at its available prompt count,
the correct outcome is a documented `NO_CERTIFICATE`, not a relaxed alpha,
radius, or post-hoc policy class.

Empirical-Bernstein or exact binomial bounds may be compared as a prespecified
secondary efficiency analysis. Replacing Hoeffding after seeing which bound
passes is not allowed. The resulting comparison is about sample efficiency,
not a theorem of superiority.

## 8. Novelty and release gates

Before any foundation-model or agent run, complete these gates:

1. **Proof gate:** formalize Candidate A's support root and prove Candidate B/C
   with all positivity and boundedness conditions.
2. **Novelty gate:** compare each statement line by line with SCoRE, Yu--Liu,
   CRC/LTT, Robust Validation, Liang et al., SHIFT-JEV, CASEL, and adaptive
   inference routing. Downgrade generic finite-class selection claims.
3. **Non-vacuity gate:** run only finite-support theorem checks and retain their
   hashes; do not use model outputs as a substitute for a proof check.
4. **Protocol gate:** freeze a preregistration with full-slate generation,
   prompt/trajectory unit, controlled mixture radius, independent calibration
   and confirmation, and complete failure records.
5. **Compute gate:** estimate storage, local disk headroom, model/runtime
   hashes, and worst-case cost. All movable data and raw outputs belong on the
   HK disk; executable source remains local.

The release is eligible for a scientific model experiment only after all five
gates pass. If Candidate A is standard and Candidate B/C add no nontrivial
result, retain this as a research-design note and keep v8 as the bounded TMLR
submission rather than expanding its claims.

## 9. Expected contribution boundary

The strongest defensible future statement, before the audit, is:

> We formulate a finite-action, full-information routing problem under an
> event-level TV deployment envelope; derive an exact support-function target
> for consequence-weighted selective risk; and provide a split-sample,
> finite-class, simultaneous risk-and-cost certificate with a margin-dependent
> coverage guarantee.

This statement is conditional on the setup above and should be weakened if the
novelty audit identifies an existing equivalent result. It does not claim that
v8 already solves adaptive inference, model-version shift, unknown shift,
trajectory safety, or compute scheduling in general.
