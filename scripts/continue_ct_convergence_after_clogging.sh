#!/usr/bin/env bash
# Run the 100/50/25 micrometre CT resolution audit after geometric clogging.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
MAIN_DEPENDENCY_PID=${MAIN_DEPENDENCY_PID:?Set MAIN_DEPENDENCY_PID to the geometric-clogging continuation PID.}
POLL_SECONDS=${POLL_SECONDS:-600}

while kill -0 "$MAIN_DEPENDENCY_PID" 2>/dev/null; do
  echo "$(date -Iseconds) waiting_for_geometric_clogging pid=$MAIN_DEPENDENCY_PID"
  sleep "$POLL_SECONDS"
done

python3 "$RESCUE_ROOT/analysis_scripts/analyze_ct_resolution_convergence.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$RESCUE_ROOT/geometric_clogging_branch/geometric_clogging_manifest.csv" \
  --bed-data "$RESCUE_ROOT/bed_reequilibration_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa.data" \
  --out "$RESCUE_ROOT/analysis_results/geometric_clogging/ct_resolution_convergence.csv"

echo "$(date -Iseconds) ct_resolution_convergence_complete"
