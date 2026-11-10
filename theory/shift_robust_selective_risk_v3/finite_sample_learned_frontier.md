# Finite-sample learned TV frontier (candidate theory)

**Status:** proof-audited candidate result. Novelty is not established. The
result is a finite-class split-sample theorem that combines an exact
event-level TV frontier with simultaneous concentration. It is deliberately
not presented as a new conformal or distribution-free learning theorem.

## 1. Setup

Let `P` be a nominal law for a scored example `(S,E)`, where `E` is the
binary base-classification error. Let `A` be a finite, fixed class of
acceptance rules. A rule `a` is deterministic and takes values in `{0,1}`;
the class may contain threshold rules, unions of intervals, or rules produced
by a training stage that is independent of the calibration sample. For each
`a`, define

```
b(a) = E_P[a(S) E],        c(a) = E_P[a(S)].
```

Deployment laws belong to the event-convention TV ball

```
U_rho(P) = {Q : TV(Q,P) <= rho},
TV(Q,P) = sup_G |Q(G)-P(G)|.
```

The accepted-error cell `{a(S)=1,E=1}` is assumed attainable by a law in the
declared deployment support. Without that condition, all upper bounds below
remain valid but exact attainment can fail. Conditional risk is undefined
when `c_Q(a)=0`; such a rule is never reported as certified.

Let `(S_i,E_i)_{i=1}^n` be iid from `P`, independent of the rule-class
construction. Write

```
bhat(a) = n^{-1} sum_i a(S_i) E_i,
chat(a) = n^{-1} sum_i a(S_i).
```

For `M=|A|`, `delta in (0,1)`, and a fixed radius `rho`, set

```
eps(n,M,delta) = sqrt(log(4 M / delta) / (2 n)).
```

The finite-sample learned frontier selects the empirical-coverage maximizer
among rules satisfying

```
bhat(a) + eps + rho <= alpha (chat(a) - eps),
chat(a) - eps > rho.
```

If no rule passes, the output is `NO_CERTIFICATE`.

## 2. Exact population frontier used by the procedure

For every deterministic rule with `c(a)>0`,

```
sup_{Q in U_rho(P), c_Q(a)>0} Q(a(S)=1,E=1) / Q(a(S)=1)
    = min(1, (b(a)+rho)/c(a)).
```

This is an exact three-cell TV calculation: move mass from the accepted-
correct cell to the accepted-error cell until that cell is exhausted. The
formula is a population oracle and does not estimate `b(a)` or `c(a)`.

## 3. The finite-sample learned-frontier theorem

### Theorem 1 (simultaneous learned TV certificate)

Assume `0 <= alpha < 1`, `0 <= rho <= 1`, and `M < infinity`. With probability
at least `1-delta`, simultaneously for every `a in A`,

```
b(a) <= bhat(a) + eps,
c(a) >= chat(a) - eps,
bhat(a) <= b(a) + eps,
chat(a) >= c(a) - eps.
```

On this event, every selected rule that passes the displayed learned-frontier
inequality has positive deployment coverage for every `Q in U_rho(P)` and
conditional risk at most `alpha` for every such `Q`. Therefore the
empirical-coverage maximizer is valid even though the rule is selected after
observing the calibration sample.

### Proof

For each rule, Hoeffding's inequality applied to `a(S)E` and `a(S)` gives the
four one-sided deviations. A union bound over `2 M` variables and two
directions gives the stated event. For any passing rule on that event,

```
b(a) + rho
    <= bhat(a) + eps + rho
    <= alpha (chat(a) - eps)
    <= alpha c(a).
```

The exact population frontier then gives robust conditional risk at most
`alpha`. The pass condition also implies
`alpha(chat(a)-eps) >= rho+eps`, so `chat(a)-eps > rho`; hence
`c(a)>rho` and every TV-neighbour has positive accepted mass.

### Theorem 2 (coverage oracle inequality with a margin)

Let `a_star in A` satisfy the robust population slack condition

```
m(a_star) = alpha c(a_star) - b(a_star) - rho
           >= 2 (1 + alpha) eps.
```

Let `a_hat` maximize `chat(a)` over all passing rules. On the same event as
Theorem 1,

```
c(a_hat) >= c(a_star) - 2 eps.
```

Thus the learned frontier is a valid robust certificate and is within an
explicit sampling penalty of every class member whose population certificate
has a positive margin. The theorem does not promise coverage for a rule on
the population feasibility boundary.

### Proof

On the simultaneous event,

```
bhat(a_star) + eps + rho
    <= b(a_star) + 2 eps + rho
    <= alpha c(a_star) - 2 alpha eps
    <= alpha (chat(a_star) - eps).
```

The last inequality uses `chat(a_star) >= c(a_star)-eps`. Therefore `a_star`
passes. Empirical coverage maximization and the two coverage deviations give

```
c(a_hat) >= chat(a_hat)-eps
            >= chat(a_star)-eps
            >= c(a_star)-2 eps.
```

## 4. What this result does and does not establish

The theorem is a finite-sample, data-dependent selector result for a fixed
finite class. It is stronger than evaluating one preselected threshold because
the rule may be chosen after calibration without losing the simultaneous
guarantee. Its oracle comparison is margin-dependent, so it can correctly
return `NO_CERTIFICATE` when the sample is too small or the declared TV radius
consumes the available slack.

The result does **not** establish any of the following:

1. validity for an unbounded or post-hoc rule class;
2. validity when the score is fitted on the same calibration examples;
3. a distribution-free estimate of the unknown conditional error function;
4. exact optimality for fractional selectors under a TV ball acting only on
   `(S,E)`;
5. validity for an estimated shift radius unless that radius is an independent
   upper confidence bound;
6. population or geographic generalization for a finite empirical evaluation
   pool.

For a VC class, the same proof can be replaced by a uniform relative or
absolute deviation bound. That extension is intentionally not claimed here:
the class-dependent complexity term must be stated and audited separately.

## 5. Boundary and counterexample checks

- **Zero coverage:** if every rule has `c(a)=0`, conditional risk is
  undefined and the correct output is `NO_CERTIFICATE`.
- **Infeasible radius:** if `b(a)+rho > alpha c(a)` for every rule, no rule
  can pass a valid certificate; a failed certificate is not evidence that the
  classifier is unsafe for every possible operating point.
- **Boundary rule:** a rule with zero or negative slack can be rejected even
  when it is population-safe; the margin term quantifies this conservatism.
- **Fitted score leakage:** if the score or class is learned from the same
  sample, the Hoeffding union bound is invalid unless the class is frozen by a
  separate training sample or a capacity argument is supplied.
- **Randomization:** allowing `a(S) in [0,1]` changes the exact frontier unless
  the TV ambiguity set also transports the selector coin. The deterministic
  theorem must not be silently applied to a fixed randomization kernel.

## 6. Novelty boundary

The proof is a composition of a sharp three-cell TV calculation and finite
class concentration. It is therefore a candidate specialization, not an
established Featured-level theorem. Closest comparisons include selective
classification under shift, Learn-Then-Test, conformal risk control, SCoRE,
joint selective certificates, and reject-option optimization. Before using
the words `new theorem`, compare the exact assumptions, estimands, and
selection step with the full proofs of those works. The only defensible claim
without that audit is:

> a finite-sample, split-sample, event-level-TV certificate and coverage
> oracle inequality for a fixed finite acceptance-rule class.

The numerical validation accompanying this note is a theorem check. It is not
confirmatory evidence for the existing v7 manuscript and must not be merged
with the historical cohort.

## 7. Frontier shape and threshold optimality gap

For a fixed nominal law, let `W=alpha-eta(S)` and define the population
certificate frontier

```
C*(rho) = sup { E[a(S)] : 0 <= a <= 1, E[W a(S)] >= rho }.
```

On its feasible interval `[0,E[W_+]]`, `C*` is nonincreasing and concave in
`rho`. Concavity follows by mixing two feasible selectors; monotonicity follows
because a larger required slack shrinks the feasible set. The frontier is
continuous on the relative interior of the feasible interval and can have a
linear segment whenever the selected `W` level set has positive mass. If
`rho <= E[W]`, full coverage is feasible and `C*(rho)=1`. If
`rho > E[W_+]`, no positive-coverage selector can satisfy the certificate.

For a restricted threshold class `T`, define

```
C_T(rho) = sup { P(S >= t) : t in T, E[W 1{S>=t}] >= rho }.
Delta_T(rho) = C*(rho) - C_T(rho).
```

Then `Delta_T(rho)>=0` by set inclusion. If `eta(s)` is nonincreasing in the
score, the upper level sets of `W` are upper score sets and `Delta_T(rho)=0`
for a threshold class rich enough to include the boundary randomization. For a
nonmonotone conditional-error curve, the gap can be arbitrarily close to one:
the score threshold can accept a low-`W` region while a non-interval selector
accepts a high-`W` region with the same robust slack. This is a structural
limitation of raw-score thresholding, not a finite-sample failure.

These shape and gap facts are useful diagnostics for a learned frontier, but
they are rearrangement and convexity consequences. They are not claimed as a
standalone Featured-level novelty result.
