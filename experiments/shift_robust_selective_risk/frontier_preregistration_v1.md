# Robust coverage-frontier validation preregistration v1

Status: frozen as a theory-validation study. This study does not alter the
v6 claim-bearing cohort and is not a post-outcome reclassification of it.

## Questions

1. Does the exact event-level TV conditional-risk formula agree with an
   independently enumerated three-cell linear program?
2. Does sorting by `w(s)=alpha-P(E=1|S=s)` recover the maximum-coverage rule
   under the robust-slack constraint?
3. When conditional error is monotone in confidence, does the score threshold
   recover the oracle? When it is nonmonotone, does a threshold lose coverage?

## Frozen design

The fixed target is `alpha=0.05`; TV radii are `{0, .005, .01, .02}`. The
event-level LP check draws 24 fixed random triples `(b,c,rho)` with seed
`20261109`. Each LP uses a three-cell distribution `(b,c-b,1-c)` and an
event-convention TV constraint. The finite-support frontier check has 40 equal
mass score bins. The monotone profile is
`eta_j=.01+.08 exp(-j/8)`. The counterexample profile is
`eta_j=.01+.08 exp(-((j-25)/4)^2)`. The oracle is obtained by sorting
`alpha-eta_j` in decreasing order with one boundary randomization; the
threshold comparator accepts a suffix of the score bins.

## Analysis

Report the maximum absolute difference between the closed form and the LP
grid, the oracle and threshold coverage in each profile and radius, and the
coverage gap in the nonmonotone profile. The result validates or falsifies the
mathematical statement only on the declared finite numerical checks; it is not
a proof and it is not evidence of population generalization.

## Integrity

The script, protocol, summary, case records, and hashes are stored under
`data/artifacts/research-upgrade/`. The output
identity is immutable. A rerun uses a new output directory and is compared by
hash rather than replacing the claim-bearing result.
