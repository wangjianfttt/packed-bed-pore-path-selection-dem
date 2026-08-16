#!/usr/bin/env bash
# Audit, promote and continue only after both physical continuation runs pass.
set -euo pipefail

RESCUE_ROOT=${RESCUE_ROOT:-/data1/wangjian/fractional_dem_project/cases/clogging_scan/paper1_rescue_revision}
ANALYSIS=${ANALYSIS:-$RESCUE_ROOT/analysis_scripts}
ORIGINAL_ROOT=${ORIGINAL_ROOT:-$RESCUE_ROOT/bed_extended_physical_contingency_prepared}
B401_ROOT=${B401_ROOT:-$RESCUE_ROOT/bed_physical_continuation_round1_prepared}
B601_ROOT=${B601_ROOT:-$RESCUE_ROOT/bed_physical_continuation_round1_b601_prepared}
CANONICAL_ROOT=${CANONICAL_ROOT:-$RESCUE_ROOT/bed_reequilibration_stage2_90gpa}
POLL_SECONDS=${POLL_SECONDS:-60}

wait_case() {
  local root=$1
  local run_id=$2
  local pid_file="$root/$run_id/continuation.pid"
  [[ -s "$pid_file" ]] || { echo "Missing continuation PID: $pid_file" >&2; return 31; }
  local pid
  pid=$(cat "$pid_file")
  while kill -0 "$pid" 2>/dev/null; do
    echo "$(date -Iseconds) waiting_for=$run_id pid=$pid"
    sleep "$POLL_SECONDS"
  done
  [[ -s "$root/$run_id/$run_id.data" && -s "$root/$run_id/$run_id.restart" ]] || {
    echo "Continuation exited without terminal artifacts: $run_id" >&2
    return 32
  }
}

B401_RUN=paper1_bed_b401_physical_continuation_round1_90gpa
B601_RUN=paper1_bed_b601_physical_continuation_round1_90gpa
wait_case "$B401_ROOT" "$B401_RUN" &
wait401=$!
wait_case "$B601_ROOT" "$B601_RUN" &
wait601=$!
wait "$wait401"
wait "$wait601"

python3 "$ANALYSIS/audit_physical_bed_continuation.py" \
  --case-dir "$B401_ROOT/$B401_RUN" --run-id "$B401_RUN" \
  --config "$RESCUE_ROOT/configs/bed_physical_continuation_round1_90gpa.yaml" \
  --out "$B401_ROOT/analysis_results/bed_reequilibration_audit.json"

python3 "$ANALYSIS/audit_physical_bed_continuation.py" \
  --case-dir "$B601_ROOT/$B601_RUN" --run-id "$B601_RUN" \
  --config "$RESCUE_ROOT/configs/bed_physical_continuation_round1_b601_90gpa.yaml" \
  --out "$B601_ROOT/analysis_results/bed_reequilibration_audit.json"

B501_RUN=paper1_bed_b501_extended_physical_90gpa
B501_STRICT_AUDIT="$ORIGINAL_ROOT/analysis_results_interim/b501_terminal_strict_regression.json"
python3 "$ANALYSIS/audit_physical_bed_continuation.py" \
  --case-dir "$ORIGINAL_ROOT/$B501_RUN" --run-id "$B501_RUN" \
  --config "$RESCUE_ROOT/configs/bed_extended_physical_relaxation_90gpa.yaml" \
  --out "$B501_STRICT_AUDIT"

python3 "$ANALYSIS/promote_mixed_physical_beds.py" \
  --original-root "$ORIGINAL_ROOT" \
  --original-accepted-audit "$B501_STRICT_AUDIT" \
  --continuation "401=$B401_ROOT" \
  --continuation "601=$B601_ROOT" \
  --canonical-root "$CANONICAL_ROOT" \
  --archive-parent "$RESCUE_ROOT"

STAGE2_PID=999999999 STAGE2_ROOT="$CANONICAL_ROOT" RESCUE_ROOT="$RESCUE_ROOT" \
  bash "$ANALYSIS/continue_after_bed_stage2.sh"

echo "physical_continuation_pipeline_complete"
