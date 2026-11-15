# Robust coverage-frontier validation amendment v2

The first numerical run at output identity `...-v1` returned `FAIL` because
the registered rho values did not enter the intended nonmonotone regime: full
acceptance still satisfied the robust-slack constraint, so no coverage loss
could reveal the threshold counterexample. The output is retained unchanged.

Before the amended run, update the diagnostic rho grid to
`{0, .005, .02, .025, .026}`. These values include a nonmonotone case with
`E[W] < rho <= E[W_+]`, where the oracle should remain feasible but no suffix
threshold can recover the disconnected accepted set. This is a theory
validation design correction, not a claim-bearing scientific experiment.

The audit also explicitly records two mathematical qualifications found in
independent review:

1. For positive `rho`, frontier feasibility is `rho <= E[W_+]`; full
acceptance is feasible only when `rho <= E[W]`.
2. The exact TV conditional-risk ratio formula applies to deterministic
acceptance events. For randomized acceptance with a fixed independent
randomizer, the additive certificate remains sufficient but may be
conservative; exactness requires an ambiguity set that can perturb the
augmented randomizer space.

The amended run uses a new immutable output identity. It does not replace the
initial failed run.

## Numerical LP refinement v3

After the v4 diagnostic run, replace the coarse three-cell probability grid
with an exact linear-fractional optimization solved by the Charnes-Cooper
transformation and `scipy.optimize.linprog`. This removes discretization error
from the TV frontier check. It is a numerical precision improvement, not an
outcome-driven change to a scientific hypothesis; all previous outputs remain
immutable and are retained.
