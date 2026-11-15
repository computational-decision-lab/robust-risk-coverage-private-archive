# Frontier-profile finite-sample pilot (exploratory v1)

Status: exploratory numerical pilot. This record is separate from the frozen
six-bin theorem check and from the v7 claim-bearing cohort. It is not a
confirmatory result and is not used to alter the manuscript PDF.

## Purpose

Stress-test the finite-sample DKW threshold gate on a richer finite-support
score law, with monotone, nonmonotone, and deliberately hard conditional-error
profiles. The pilot reports learned-selector risk failures, coverage gaps to
the best population suffix, gaps to the unrestricted finite-support weighted
frontier, and bound vacuity.

## Frozen model and procedure

The score has 40 equally likely ordered bins `S=0,...,39`. The error event in
bin `s` is Bernoulli with the profile-specific probability `eta(s)`. The fixed
target is `alpha=0.05`, event-level TV radius `rho=0.01`, and simultaneous
failure budget `delta=0.05`. The calibration sample is iid; the score is not
fit on it. For each suffix threshold `t`, compute empirical error mass
`qhat(t)` and coverage `chat(t)` and pass only when

```
qhat(t) + epsilon_N + rho <= alpha * (chat(t) - epsilon_N),
epsilon_N = sqrt(log(4/delta)/(2*N)).
```

The selected threshold is the passing suffix with maximum empirical coverage,
with the lowest threshold breaking ties. The population robust risk is computed
exactly as `min(1,(q(t)+rho)/c(t))` under the declared support condition.

Profiles are frozen as follows:

* `monotone`: `eta(s)=0.020+0.100 exp(-s/8)`;
* `nonmonotone`: `eta(s)=0.030+0.120 exp(-((s-20)/4.5)^2)`;
* `hard`: `eta(s)=0.040+0.040 exp(-s/10)`.

Sample sizes are `N={64,128,256,512}` and each cell uses 1,000 independent
calibration replicates under master seed `20261112`.

## Interpretation

The DKW theorem predicts that a selected threshold cannot violate the robust
risk target on its simultaneous event. A no-threshold outcome is recorded as
`vacuous`; it is not counted as a risk failure. The unrestricted finite-support
frontier allows one fractional bin boundary and is a certificate reference,
not an attainable suffix rule. This pilot is simulation evidence only: it does
not prove the theorem, establish fitted-score validity, or support a
population-generalization claim.
