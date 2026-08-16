#!/usr/bin/env bash
# Run the separate size-loading branch only after the 35-run rescue campaign.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
MAIN_CONTINUATION_PID=${MAIN_CONTINUATION_PID:?Set MAIN_CONTINUATION_PID to the active rescue continuation PID.}
POLL_SECONDS=${POLL_SECONDS:-600}

while kill -0 "$MAIN_CONTINUATION_PID" 2>/dev/null; do
  echo "$(date -Iseconds) waiting_for_main_rescue pid=$MAIN_CONTINUATION_PID"
  sleep "$POLL_SECONDS"
done

MAIN_RESULTS="$RESCUE_ROOT/analysis_results/rescue_open_transport_results.csv"
python3 - "$MAIN_RESULTS" <<'PY'
import pandas as pd
import sys

path = sys.argv[1]
frame = pd.read_csv(path)
complete = int((frame["status"] == "complete").sum())
if complete != 35:
    raise SystemExit(f"Main rescue gate failed: {complete}/35 complete runs")
print("Main rescue gate passed: 35/35 complete runs")
PY

BRANCH="$RESCUE_ROOT/geometric_clogging_branch"
(cd "$BRANCH" && MAX_JOBS=4 bash run_geometric_clogging_queue.sh) > "$BRANCH/queue.log" 2>&1

python3 "$RESCUE_ROOT/analysis_scripts/analyze_geometric_clogging_branch.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$BRANCH/geometric_clogging_manifest.csv" \
  --bed-data "$RESCUE_ROOT/bed_reequilibration_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa.data" \
  --out-dir "$RESCUE_ROOT/analysis_results/geometric_clogging"

echo "$(date -Iseconds) geometric_clogging_branch_and_ct_complete"
