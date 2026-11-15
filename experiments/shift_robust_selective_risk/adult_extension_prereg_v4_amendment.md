# UCI Adult Extension: Preregistration Amendment v4

Status: frozen before the v4 run. This amendment preserves the scientific
design and inference rules in v1 and v2, and the provenance requirements in
v3. It makes one execution-robustness correction: if `anonymous-storage` is unavailable,
the exception handler must not write a failure receipt to the unmounted local
mountpoint. The v1 and v2 failures, the audited v3 run, and their output
identities remain unchanged. The final source-bound run uses the new identity
`exploratory-adult-20261109-v4`.
