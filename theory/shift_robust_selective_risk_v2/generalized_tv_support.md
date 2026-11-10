# Generalized TV Support Function for Score-Dependent Randomized Selectors

**Status:** independent theory candidate and numerical validation note. It is
not integrated into the manuscript and does not claim a new result. The
support-function identity is a standard total-variation/DRO construction;
the selective-risk specialization requires a complete literature audit before
any novelty language is used.

## 1. Setting

Let `Omega` be a standard Borel space, `P` a probability law, and `f` bounded
and measurable. The deployment ambiguity set is

```
U_rho(P) = {Q : TV(Q,P) <= rho},
TV(Q,P) = sup_G |Q(G)-P(G)|,
0 <= rho <= 1.
```

The standard Borel assumption lets probability laws concentrate near upper
level sets of `f`. If deployment laws are restricted to a smaller support
family, the identity below remains a valid upper bound but equality can fail.

For a score `S>=0`, error indicator `E in {0,1}`, and randomized selector
`a(S) in [0,1]` whose coin is independent of `E` conditional on `S`, define

```
b_Q(a) = E_Q[a(S) E],
c_Q(a) = E_Q[a(S)].
```

The selector coin is not part of the distribution shift. The TV ball acts on
the original `(S,E)` law. Augmenting the TV ball by the selector coin gives a
different, generally larger ambiguity set.

## 2. TV support identity

For bounded `f`, define the lower-tail removal functional

```
L_P^f(t) = inf { integral f dmu:
                 0 <= mu <= P, mu(Omega)=t },  0 <= t <= 1.
```

Equivalently, `L_P^f(t)` is the integral of the increasing quantile of `f`
under `P` over its first `t` mass. Let `f^*` be the supremum over the
admissible deployment support. If `f^*` is not attained, read the result as a
supremum and use upper-tail laws approaching `f^*`.

### Theorem 1 (TV support identity)

Under the support assumptions above,

```
sup_{Q in U_rho(P)} E_Q[f]
    = E_P[f] + rho f^* - L_P^f(rho).
```

The identity says: remove `rho` mass from the lowest values of `f`, then add
that mass at the highest admissible value.

### Proof

For any `Q`, write the signed measure `Q-P` in Jordan form
`Q-P = nu^+ - nu^-`. Since `Q` is a probability law,
`nu^+(Omega)=nu^-(Omega)=t=TV(Q,P)`. Nonnegativity of `Q` implies
`nu^- <= P`. Therefore

```
E_Q[f]-E_P[f]
 = integral f dnu^+ - integral f dnu^-
 <= t f^* - L_P^f(t).
```

The right side is nondecreasing in `t` because every removed value is at most
`f^*`; hence `t<=rho` gives the upper bound at `rho`.

For the reverse inequality, choose a submeasure `mu<=P` of mass `rho` that
attains (or approximates) `L_P^f(rho)`. Choose a probability law `R` whose
expectation of `f` is `f^*` (or approaches it), and set

```
Q = P - mu + rho R.
```

This is a probability law. Its TV distance from `P` is at most `rho` (it can
be smaller if added and removed measures overlap), and its expectation
achieves (or approaches) the right side. \qed

The formula is valid at `rho=0`, where `L_P^f(0)=0`. It is a statement about
an expectation and does not require positive acceptance probability.

## 3. Exact robust conditional-risk root

For `r in [0,1]`, define

```
f_r(S,E) = a(S) (E-r),
Phi_rho(r) = sup_{Q in U_rho(P)} E_Q[f_r].
```

Theorem 1 gives

```
Phi_rho(r) = E_P[f_r] + rho sup f_r - L_P^{f_r}(rho).
```

Assume `c_P(a)=E_P[a(S)]>rho` when a guarantee with a positive denominator
for every law in the TV ball is required, and define

```
R_rho(a) = sup_{Q in U_rho(P): c_Q(a)>0} b_Q(a)/c_Q(a).
```

If `0<c_P(a)<=rho`, the root identity below still describes the supremum over
positive-coverage laws, but some admissible laws may have zero acceptance and
the conditional risk is undefined there. A certificate using a target
`alpha<1` and the weighted slack condition automatically implies
`c_P(a)>rho`.

### Theorem 2 (risk as a one-dimensional support-function root)

Under the support assumptions of Theorem 1,

```
R_rho(a) = inf { r in [0,1] : Phi_rho(r) <= 0 }.
```

`Phi_rho` is nonincreasing in `r`, so the root can be found by bisection. If
`Phi_rho(0)<=0`, the robust risk is zero. At `r=1`,
`f_1=-a(S) 1{E=0}<=0`, so `Phi_rho(1)<=0`; the infimum is nonempty. A
positive denominator is automatic whenever `Phi_rho(r)>0`, because positive
`f_r` values occur only where `a(S)>0` and `r<1`.

### Proof

For any `Q` with `c_Q(a)>0`,

```
b_Q(a)/c_Q(a) <= r
    iff E_Q[a(S)(E-r)] <= 0.
```

Thus `Phi_rho(r)<=0` implies every positive-coverage law has risk at most
`r`. Conversely, if `Phi_rho(r)>0`, a law attaining or approximating the
support supremum has positive expectation of `f_r`, hence positive coverage
and ratio greater than `r`. Taking the smallest valid `r` proves the result.
Monotonicity follows from pointwise monotonicity of `f_r`. \qed

## 4. Recovery of the deterministic three-cell formula

For deterministic `a=1_A`, `f_r` has values `1-r` on
`B=A intersect {E=1}`, `-r` on `C=A intersect {E=0}`, and `0` on
`D=A^c`. The lower-tail functional removes mass first from `C`, then `D`,
then `B`. Substitution into Theorem 1 gives

```
sup_Q E_Q[f_r] = b-r c + rho,                    rho <= c-b,
sup_Q E_Q[f_r] = b-r c + rho(1-r)+r(c-b),        c-b < rho <= 1-b,
sup_Q E_Q[f_r] = 1-r,                             rho > 1-b.
```

The root in Theorem 2
is therefore

```
R_rho(1_A) = min{1, (b+rho)/c},
```

when the accepted-error cell is admissible for the deployment support. If
`c=0`, conditional risk is undefined. If `rho=0`, the nominal ratio `b/c` is
recovered.

The generalized theorem adds exact treatment of fractional, score-dependent
acceptance probabilities without pretending that the selector coin itself is
shifted. The deterministic threshold in the current paper is a special case.

## 5. Relation to the weighted certificate and randomization semantics

The inequality `b_P(a)+rho <= alpha c_P(a)` is a useful sufficient certificate
for a fixed randomization kernel, but is generally not the exact root when
`a` is fractional. Theorem 2 is the exact target for TV shifts on `(S,E)`.
If the ambiguity set is instead lifted to the augmented space containing the
selector coin, the resulting frontier is different and can be more
conservative. For a concrete check, let `S` be constant,
`P(E=1)=0.01`, `a(S)=0.5`, `alpha=0.05`, and `rho=0.03`. The fixed-kernel
deployment risk is `0.04`, while the weighted certificate fails because
`0.5*0.01+0.03 > 0.5*0.05`; allowing the TV perturbation to shift the coin
gives augmented-space risk `0.07`. Thus the two ambiguity sets cannot be
silently identified.

## 6. Numerical validation plan

The accompanying finite-space script compares:

1. `E_P[f] + rho max(f) - lower_tail_integral`;
2. a linear program over `q_i` with `sum_i |q_i-p_i| <= 2 rho`.

It also compares the analytic risk root for fractional selectors with a
bisection over the LP support function. Checks include `rho=0`, `rho=1`,
zero and positive acceptance, ties in `f`, and deterministic selectors. These
are theorem checks, not paper experiments.

## 7. Novelty boundary

The TV support identity is a standard robust-expectation/DRO fact, and the
root transformation is a standard linear-fractional argument. The potentially
useful specialization is an exact, implementation-ready characterization for
score-dependent randomized selective prediction under a TV ball on the
original `(S,E)` law, together with its deterministic three-cell reduction.
That combination may still be incremental. Compare against distributionally
robust optimization, robust fractional programming, and selective
classification under shift before using “new theorem” or Featured-level
language.

