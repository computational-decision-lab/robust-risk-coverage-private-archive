# UCI Adult Extension: Preregistration Amendment v5

Status: frozen before the v5 run. All scientific choices and inference rules
remain those in v1--v4. This amendment only makes the storage interface
portable: the runner now requires an explicit `--storage-root`, verifies that
the root is under an accessible mounted volume, and derives the dataset and
output paths from that root. No threshold, model, split, source file, or
outcome is changed. The final reproducible run identity is
`exploratory-adult-20261109-v5`; v1--v4 remain immutable engineering/result
records.
