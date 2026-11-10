# Exact finite-support frontier rho curves

Status: exploratory deterministic theory-validation study. It is independent
of the v7 claim-bearing cohort and the frozen six-bin finite-sample theorem
check. It uses no model calls and no random data.

The score has six ordered support cells with masses
`[0.10, 0.20, 0.20, 0.20, 0.15, 0.15]`. For each fixed conditional-error
profile, `alpha=0.05` and `rho` ranges from 0 to 0.10 in increments of 0.0025.
For every rho, compute the exact weighted finite-support frontier allowing one
fractional support-cell boundary, the best randomized upper suffix rule, and
the best deterministic upper suffix rule. Record both coverage gaps, robust
slack, and feasibility. Profiles include a
monotone error curve and two nonmonotone curves.

This is a deterministic numerical characterization, not a finite-sample
generalization result. A gap for the randomized suffix identifies the cost of
restricting the selector to a score threshold; a larger deterministic gap also
contains the cost of disallowing boundary randomization. It is not evidence
that either rule violates its declared TV certificate.
