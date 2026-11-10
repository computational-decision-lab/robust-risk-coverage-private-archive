# Portability note

The claim-bearing records were generated in a separate frozen execution
environment. The repository runners retain the same data generation and
analysis logic while replacing the original storage guard with a
caller-selected relative output root. This change affects storage plumbing,
not the statistical mechanism or reported values.

The archived audit JSON is preserved as a derived record. Absolute execution
paths are replaced with repository-relative labels, and internal storage
receipts are intentionally omitted. The complete original release remains in
the laboratory artifact archive; this repository is the portable review
package.

The finite-sample profile experiment is included with its full replicate table
and source snapshot. Its certificate is vacuous at the displayed sample sizes
(`selected_rate = 0`, `vacuity_rate = 1`) and must not be read as positive
evidence for the learned-frontier method.
