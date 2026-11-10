# Reproduction

The v5 data and derived results are frozen under the HK volume. For a new
same-implementation regeneration, choose a previously unused directory under
the mounted HK artifact root:

~~~bash
export SELECTIVE_RISK_OUTPUT=<artifact-root>/artifacts/research-upgrade/shift-robust-selective-risk-v1/reproduction-NEW-UNUSED-ID
python3 experiments/shift_robust_selective_risk/reproduce.py \
  --output "$SELECTIVE_RISK_OUTPUT" \
  --calibration-roots 512 \
  --confirmation-roots 512 \
  --seed 20261119
~~~

The HK-only `reproduce.py` wrapper refuses to overwrite a non-empty attempt.
For a controlled local or alternate mounted output root, the equivalent
`reproduce_portable.py` wrapper rebinds only the frozen runner's storage guard;
it does not change data generation or analysis. Both wrappers record the
command, software versions, runner and protocol hashes, logs, audit output,
and a SHA-256 inventory beside the generated outputs. A same-seed rerun is
reproducibility evidence under the same implementation; it is not an
independent implementation or external-team replication.
