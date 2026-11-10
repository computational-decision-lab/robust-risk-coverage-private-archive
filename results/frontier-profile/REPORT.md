# Finite-sample learnable frontier validation

This is an exploratory numerical validation of the stated DKW threshold theorem. It is independent of the v7 claim-bearing cohort.

- Scope: `shift-robust-selective-risk-frontier-profile-exploratory-v1`
- Master seed: `20261112`
- Profiles: `monotone, nonmonotone, hard`
- Sample sizes: `[64, 128, 256, 512]`
- Replicates per cell: `1000`

## Results

| profile | N | vacuity | risk failures (all) | risk failures (selected) | DKW failures | mean threshold gap | mean frontier gap | margin-bound violations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| monotone | 64 | 1.0000 | 0.0000 | NA | 0.0180 | 0.9750 | 0.9838 | NA |
| monotone | 128 | 1.0000 | 0.0000 | NA | 0.0170 | 0.9750 | 0.9838 | NA |
| monotone | 256 | 1.0000 | 0.0000 | NA | 0.0100 | 0.9750 | 0.9838 | NA |
| monotone | 512 | 1.0000 | 0.0000 | NA | 0.0140 | 0.9750 | 0.9838 | NA |
| nonmonotone | 64 | 1.0000 | 0.0000 | NA | 0.0240 | 0.0000 | 0.8260 | NA |
| nonmonotone | 128 | 1.0000 | 0.0000 | NA | 0.0110 | 0.0000 | 0.8260 | NA |
| nonmonotone | 256 | 1.0000 | 0.0000 | NA | 0.0110 | 0.0000 | 0.8260 | NA |
| nonmonotone | 512 | 1.0000 | 0.0000 | NA | 0.0190 | 0.0000 | 0.8260 | NA |
| hard | 64 | 1.0000 | 0.0000 | NA | 0.0100 | 0.0000 | 0.0000 | NA |
| hard | 128 | 1.0000 | 0.0000 | NA | 0.0100 | 0.0000 | 0.0000 | NA |
| hard | 256 | 1.0000 | 0.0000 | NA | 0.0140 | 0.0000 | 0.0000 | NA |
| hard | 512 | 1.0000 | 0.0000 | NA | 0.0150 | 0.0000 | 0.0000 | NA |

Risk failures are counted only when a threshold is selected and its exact population TV-robust risk exceeds alpha. A high vacuity rate means the finite-sample certificate is uninformative at that N/profile; it is not a risk failure.

The frontier gap compares the learned suffix rule with the unrestricted finite-support certificate frontier, which may be disconnected for the nonmonotone profile. This is a selector-class comparison, not a claim that the fractional frontier is attained by a score threshold.

The results are simulation evidence and do not replace a proof or establish distribution-free population validity beyond the declared model.
