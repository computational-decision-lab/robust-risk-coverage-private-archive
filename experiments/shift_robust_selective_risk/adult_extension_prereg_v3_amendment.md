# UCI Adult Extension: Preregistration Amendment v3

Status: frozen before the v3 run. This amendment preserves all scientific
choices in `adult_extension_prereg_v1.md` and the implementation corrections
in `adult_extension_prereg_v2_amendment.md`. It adds only execution provenance
requirements: abort if `anonymous-storage` is not mounted; record source-file byte sizes,
hashes, row counts, and verification time; record retrieval time as unknown
when it was not captured at acquisition rather than inferring it from a
filesystem timestamp; and use output identity
`exploratory-adult-20261109-v3`. The v1 and v2 attempts remain immutable.

The extension remains exploratory. Its no-certificate result does not alter
the frozen synthetic v5 confirmation family, and the finite UCI files are
interpreted under the benchmark IID/exchangeability sampling model stated in
the v2 amendment rather than as a representative census sample.
