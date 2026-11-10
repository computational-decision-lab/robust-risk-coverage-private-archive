# Robust Risk--Coverage Frontiers

Anonymous reproducibility materials for the paper *Robust Risk--Coverage
Frontiers for Selective Decisions under Declared Distribution Shift*.

The repository contains the anonymous manuscript source, the event-level
total-variation theory notes, portable experiment runners, and derived records
from the frozen study. The scientific status is deliberately limited:

- the primary study uses a fixed signed-margin score, iid point-level samples,
  and a declared event-level TV envelope;
- the finite-class learned-frontier result is a proof-audited specialization
  of concentration plus the exact TV calculation, not a claim of a new general
  conformal theorem;
- the finite-support frontier and finite-sample profile runs are theory
  diagnostics; the profile run is vacuous at the displayed sample sizes and is
  not positive evidence for a learned frontier;
- Adult and Covertype records are exploratory derived outputs. Their raw public
  sources are not redistributed here and must be obtained from the official
  sources named in the manuscript;
- no foundation-model or agent experiment is included or claimed.

The repository is intentionally self-contained and uses relative paths. It
does not contain internal storage paths, credentials, source archives, or raw
restricted datasets. The claim-bearing CSV records are included under
`data/confirmatory-v5/`; the small exploratory summaries are under
`data/exploratory/`.

## Reproduction

Create a Python 3.10+ environment and install `requirements.txt`:

```bash
python -m pip install -r requirements.txt
pytest -q tests
```

Run a small portable theory check:

```bash
python experiments/shift_robust_selective_risk/run_tv_frontier_validation.py \
  --output results/local-tv-check
python experiments/shift_robust_selective_risk/run_frontier_rho_curve.py \
  --output results/local-rho-check
```

The frozen claim-bearing records are supplied for audit. A same-seed
regeneration is an implementation reproducibility check, not an independent
replication or an external-team validation. The full 512-root regeneration is
available through `experiments/shift_robust_selective_risk/reproduce_portable.py`;
choose a new empty output directory and expect it to take materially longer
than the theory checks:

```bash
python experiments/shift_robust_selective_risk/reproduce_portable.py \
  --output results/new-confirmatory-run \
  --calibration-roots 512 --confirmation-roots 512 --seed 20261119
```

Build the anonymous PDF from source with:

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

## Data provenance

Every included result is a derived record with a frozen seed, protocol, and
source hash recorded in its JSON summary. The primary confirmation data are
synthetic score--label draws under the mechanism specified in
`experiments/shift_robust_selective_risk/preregistration_v4.md`. Public-data
extensions are exploratory and should be regenerated from their official UCI
downloads before reuse.

## Scope and review status

This package is suitable for double-blind review as an anonymous code and data
archive. It does not claim Featured status, external-team validation, or
originality clearance against every neighboring selective-risk method. Claims
should be read together with the limitations and novelty boundary in the paper.

## Prospective risk--coverage--compute extension

The `theory/risk_coverage_compute/` package is a separate prospective
extension. It implements exact finite-support TV support functions, robust
conditional loss, normalized compute cost, finite-policy frontier selection,
and a Weissman finite-support empirical certificate. The accompanying
`research/risk_coverage_compute/` notes and audits make its assumptions and
novelty boundary explicit.

Run its focused checks with:

```bash
python -m pytest -q \
  tests/test_risk_coverage_compute_frontier.py \
  tests/test_risk_coverage_compute_audit.py \
  tests/test_risk_coverage_compute_structured_shift.py
python -m theory.risk_coverage_compute.finite_support_audit
python -m theory.risk_coverage_compute.structured_shift_audit
```

This extension requires a predeclared finite support, iid request or episode
units, a complete potential-outcome action slate, normalized bounded loss and
cost, and a declared valid TV radius. It does not estimate an unknown
high-dimensional TV distance, recover counterfactual routes from action-only
logs, or turn agent tool calls into iid samples. Its current novelty status is
prospective and not established; no foundation-model or agent result is
claimed.

## Citation

See `CITATION.cff`. The top-level MIT license applies to the original
software only; the manuscript, result records, and bundled TMLR style retain
their own rights and license notices.
