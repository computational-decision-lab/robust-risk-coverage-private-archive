#!/usr/bin/env bash
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
OUT="${1:-$ROOT/results/local-reproduction}"
if [ -e "$OUT" ] && [ "$(find "$OUT" -mindepth 1 -print -quit)" ]; then
  echo "Refusing to overwrite a non-empty output directory: $OUT" >&2
  exit 2
fi
python "$ROOT/experiments/shift_robust_selective_risk/run_tv_frontier_validation.py" \
  --output "$OUT/tv-frontier"
python "$ROOT/experiments/shift_robust_selective_risk/run_frontier_rho_curve.py" \
  --output "$OUT/rho-curve"
echo "Theory diagnostics written to $OUT"
