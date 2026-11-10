#!/usr/bin/env bash
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -m pytest -q \
  "$ROOT/tests/test_risk_coverage_compute_frontier.py" \
  "$ROOT/tests/test_risk_coverage_compute_audit.py" \
  "$ROOT/tests/test_risk_coverage_compute_structured_shift.py"
"$PYTHON" -m theory.risk_coverage_compute.finite_support_audit
"$PYTHON" -m theory.risk_coverage_compute.structured_shift_audit
