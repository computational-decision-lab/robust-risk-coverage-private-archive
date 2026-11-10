# Shared Latent Configuration Shift: Finite-Support Diagnostic

**Status:** `DIAGNOSTIC_STANDARD_PUSHFORWARD_TV_DRO`
**Scope:** prospective finite-support proof check; no v8 manuscript, PDF, ZIP,
model output, or foundation-model experiment was changed or run.

## Result

The structured configuration model gives a mathematically valid and sometimes
substantially less conservative risk/coverage envelope than an unrestricted TV
ball on the observed outcome slate. The result follows directly from TV
contraction through a fixed Markov kernel and the usual finite-support TV
support function. It does **not** establish a new statistical theorem or a
novelty claim beyond standard TV-DRO.

## Model and proposition

Let `G` be a finite latent configuration and `X` a finite observable
request/output state. The nominal law is

```text
P(G=g, X=x) = p_g K_g(x),
```

where `p` is a probability vector and every row `K_g` is a fixed conditional
distribution. The structured deployment family changes only the shared
configuration weights:

```text
Q_w(X=x) = sum_g w_g K_g(x),   TV(w,p) <= rho.
```

For any bounded function `f(X)`, define
`mu_g = sum_x K_g(x) f(x)`. Then

```text
sup_w E_{Q_w}[f(X)] = sup_{TV(w,p)<=rho} sum_g w_g mu_g.
```

This is exactly the ordinary finite-simplex TV support function applied to the
group-conditional means. Also, by data processing for total variation,

```text
TV(Q_w^X, P_X) = TV(w K, p K) <= TV(w,p) <= rho.
```

Thus the coherent-shift family is a subset of the unrestricted radius-`rho`
TV ball on `X`. For a fixed completion rule `A(X) in {0,1}` and bounded loss
`L(X) in [0,1]`, its exact worst conditional risk is the root

```text
R_struct(rho) = inf { r in [0,1] :
  sup_{TV(w,p)<=rho} E_w[K_g{A(X)(L(X)-r)}] <= 0 }.
```

The root is well-defined for a universal conditional-risk statement when
nominal completion `E_P[A] > rho`, which ensures positive completion under
every induced law. Replacing the restricted supremum by the unrestricted TV
support on `P_X` gives a valid upper bound, since the structured family is a
subset. A matching boundary convention for zero coverage remains necessary.

## Finite-support checks

Implementation: `theory/risk_coverage_compute/structured_shift_audit.py`.
The exact group-level support formula was checked against an independent LP;
conditional-risk roots and coverage values were compared between the
configuration-only family and the unrestricted TV ball on observed atoms.

With seed `20261110` and 160 random finite-support cases:

| Check | Result |
|---|---:|
| Group-support vs LP comparisons | 160 |
| Maximum support error | `2.22e-16` |
| Risk comparisons (structured <= unrestricted) | 160 |
| Strict risk gaps | 122 |
| Coverage comparisons (structured >= unrestricted) | 160 |
| Strict coverage gaps | 93 |

In a fixed two-configuration example with `rho=0.2`, the exact robust risk was
`0.1117647` for configuration-weight shifts and `0.3428571` for an unrestricted
TV ball on the observable slate. The robust completion lower bounds were
`0.68` and `0.64`, respectively. These are synthetic population calculations,
not estimates from model data.

The checks establish inclusion and numerical correctness for the stated
finite model. They do not prove that the structural assumption holds in a
deployed system, estimate `rho`, or provide finite-sample calibration.

## Modeling limits

The useful assumption is that the configuration mixture changes while each
configuration's conditional request/output law `K_g` stays fixed. A prompt
change, quantization change, model update, or decoding change can also alter
`K_g`; this result does not cover such within-configuration changes. The
configuration label must be part of the declared generative model, though it
need not be observed by the policy. For action routing, every action's outcome
must be observed or generated in a valid full slate; chosen-action-only logs
do not identify counterfactual outcomes. Rows within an agent trajectory are
not iid units.

The strict gaps are consequences of restricting the ambiguity set. They do
not show a new optimality principle, improved statistical rate, or an identified
real-world shift mechanism. Any claim that operational configuration updates
preserve `K_g` needs separate evidence.

## Verification

```text
python3 -m theory.risk_coverage_compute.structured_shift_audit
python3 -m pytest -q tests/test_risk_coverage_compute_structured_shift.py
```

The focused test file checks finite-support LP agreement, TV contraction,
structured-vs-unrestricted ordering, a strict-gap example, and the
zero-completion boundary. It passed all three tests on 2026-11-10.

**Decision:** retain this as a diagnostic and a precise operational ambiguity
model candidate. It does not clear the research novelty gate, so it should not
be added to v8's claims or used to justify LLM/agent experiments without a
separate argument for the frozen-kernel assumption and a nonstandard result.
