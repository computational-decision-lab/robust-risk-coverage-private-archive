# Robust Risk-Coverage Frontiers

This repository contains the reproducible source for a study of selective
decisions under a declared total-variation shift. It provides the exact
event-level risk calculation, the coverage certificate frontier, finite-class
calibration checks, synthetic experiments, theory validators, and the
anonymous manuscript source.

The repository is intentionally a source release. Raw public datasets,
generated evidence, machine-specific logs, runtime state, and submission
archives are kept outside version control. Dataset locations, checksums and
the corresponding download instructions are recorded in `DATA_LICENSES.md`.
The TMLR submission bundle contains the frozen evidence and independent audit
records.

## Reproduce

Use Python 3.10 and install the pinned dependencies:

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest -q
python3 reproduce.py --help
```

The synthetic study entry points are under
`experiments/shift_robust_selective_risk/`. Theory validators are under
`theory/shift_robust_selective_risk_v2/` and
`theory/shift_robust_selective_risk_v3/`.

Build the anonymous manuscript from `paper/main.tex` with the included TMLR
style files. Author attestations, originality checks and the final submission
form remain required before upload to the venue.

## Scope

The empirical claims are limited to the declared uncertainty model and the
included synthetic and public-data protocols. Negative public-data
certificates remain results, not missing data. The release does not claim
completion of unrelated benchmark or deployment studies.

## License

Code is released under the MIT License. Dataset terms remain those of their
respective providers; see `DATA_LICENSES.md`.
