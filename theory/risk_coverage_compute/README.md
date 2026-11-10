# Prospective Risk--Coverage--Compute Audit

This directory contains the prospective Risk--Coverage--Compute extension.
It is deliberately separate from the v8 selective-risk implementation and
paper.  The current status is **prospective / novelty not established**: the
code provides a finite-alphabet certification utility and proof checks, but it
is not a model experiment, a foundation-model result, or evidence for a new
theorem.

`frontier.py` exposes the implemented finite-support API:

* `RoutingPolicy` stores a complete potential-outcome slate with normalized
  acceptance, bounded loss, and compute-cost vectors;
* `tv_support`, `robust_coverage`, `robust_selective_risk`, and `robust_cost`
  evaluate exact TV-ball functionals;
* `solve_frontier` selects the highest robust-coverage feasible route and
  returns `NO_CERTIFICATE` for an empty feasible set;
* `empirical_frontier` and `empirical_frontier_from_counts` use the standard
  Weissman finite-support radius and optimize at the inflated empirical radius
  `rho + eta`.

The empirical result is a certificate under the declared finite support,
iid unit-level sampling, and full-slate assumptions. Its reported metrics are
computed at the empirical inflated radius and are lower/upper certificate
quantities for the declared nominal radius; they do not estimate an unknown
continuous-space TV distance.

`finite_support_audit.py` checks three finite-support facts:

* the TV support-function closed form against an independent linear program;
* the support-function root for bounded conditional loss against an LP root;
* the two triangle-inequality inclusions used by the empirical-TV construction.

`structured_shift_audit.py` is a separate diagnostic for a finite latent
configuration shift. It freezes the within-configuration kernel and changes
only shared configuration weights, then compares the resulting exact support
and conditional-risk root with an unrestricted atomic TV ball. This is a
standard push-forward TV-DRO identity, not a novelty claim or a foundation
model experiment. Its result is recorded as
`DIAGNOSTIC_STANDARD_PUSHFORWARD_TV_DRO`.

`structured_shift_audit.py` checks a coherent latent configuration-shift
diagnostic.  It changes a shared finite latent-group mixture while freezing
within-group conditionals, and compares that structured envelope with the
unrestricted atomic TV ball.  The strict conservatism gaps are expected from
the smaller ambiguity set; the script labels the result as a standard
push-forward TV-DRO diagnostic rather than a new theorem.

`frontier.py` provides a separate finite-support implementation of the same
mathematical objects. It exposes exact TV support, robust conditional loss,
robust coverage and cost, a fixed finite-policy frontier solver, and an
empirical-histogram solver using the Weissman finite-alphabet confidence
radius. The empirical solver inflates the declared radius by `eta` around the
empirical law; under iid unit-level samples, a known complete support, and a
policy slate fixed before calibration, a returned `CERTIFIED` policy is
feasible at the declared population radius with probability at least
`1 - delta`. An empty feasible set returns `NO_CERTIFICATE`.

Example:

```python
from theory.risk_coverage_compute import RoutingPolicy, empirical_frontier_from_counts

result = empirical_frontier_from_counts(
    counts=[90, 10, 0],
    policies=[
        RoutingPolicy("route-a", [1, 0, 0], [0, 0, 0], [0.2, 0.2, 0.2]),
        RoutingPolicy("route-b", [1, 1, 1], [0, 1, 1], [0.2, 0.2, 0.2]),
    ],
    radius=0.0,
    risk_budget=0.05,
    compute_budget=0.5,
    delta=0.05,
)
```

This is a finite-alphabet certification utility. It does not infer a TV
radius, learn arbitrary routing functions from the calibration outcomes, or
recover unobserved counterfactual routes from action-only logs.

The audit assumes a finite outcome support, a declared TV radius, and a full
unit-level potential-outcome slate.  It does not estimate an unknown
high-dimensional TV distance, recover missing counterfactual actions, or treat
individual tool calls in an agent trajectory as iid observations.  No model
outputs or mutable experiment artifacts belong here.

Run the full audit with:

```text
make audit-risk-coverage-compute
```

Run the complete focused implementation checks with:

```text
python -m pytest -q tests/test_risk_coverage_compute_audit.py \
  tests/test_risk_coverage_compute_frontier.py \
  tests/test_risk_coverage_compute_structured_shift.py
```

Run the fast repository smoke test with:

```text
python -m pytest -q tests/test_risk_coverage_compute_audit.py
```

Run the structured configuration diagnostic with:

```text
python3 -m theory.risk_coverage_compute.structured_shift_audit
python3 -m pytest -q tests/test_risk_coverage_compute_structured_shift.py
```

The audit target is intentionally explicit and is not part of the default
`make test` or `make verify` targets.  The implementation tests are also kept
focused and do not establish a scientific result.  Any foundation-model or
agent experiment must add its own preregistration, proof and novelty gate
before this prospective scaffold is used in a paper or experiment claim.
