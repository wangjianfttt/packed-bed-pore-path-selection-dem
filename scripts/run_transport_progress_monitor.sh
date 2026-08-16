#!/usr/bin/env bash
# Periodically record authoritative saved-step progress for the transport matrix.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
MANIFEST=${MANIFEST:-$RESCUE_ROOT/rescue_unique_run_manifest.csv}
ANALYSIS=${ANALYSIS:-$RESCUE_ROOT/analysis_scripts}
OUT=${OUT:-$RESCUE_ROOT/analysis_results/transport_matrix_progress}
INTERVAL_SECONDS=${INTERVAL_SECONDS:-3600}
PID_FILE=${PID_FILE:-$OUT/progress_monitor.pid}
LOG=${LOG:-$OUT/progress_monitor.log}
HIGH_LOADING_BRANCH=${HIGH_LOADING_BRANCH:-$RESCUE_ROOT/corrective_full_rerun_20260730}
HIGH_LOADING_HEALTH=${HIGH_LOADING_HEALTH:-$RESCUE_ROOT/analysis_results/geometric_clogging/high_loading_runtime_health.json}

[[ "$INTERVAL_SECONDS" =~ ^[1-9][0-9]*$ ]] || {
  echo "invalid_interval_seconds=$INTERVAL_SECONDS" >&2
  exit 2
}
[[ -s "$MANIFEST" ]] || { echo "missing_manifest=$MANIFEST" >&2; exit 2; }
[[ -s "$ANALYSIS/summarize_transport_matrix_progress.py" ]] || {
  echo "missing_progress_script=$ANALYSIS/summarize_transport_matrix_progress.py" >&2
  exit 2
}

mkdir -p "$OUT"
exec 8>"$OUT/.progress_monitor.lock"
flock -n 8 || { echo transport_progress_monitor_lock_busy >&2; exit 75; }
printf '%s\n' "$$" > "$PID_FILE.tmp"
mv "$PID_FILE.tmp" "$PID_FILE"
cleanup() {
  [[ -f "$PID_FILE" ]] || return 0
  [[ "$(cat "$PID_FILE" 2>/dev/null)" == "$$" ]] && rm -f "$PID_FILE"
}
trap cleanup EXIT

while true; do
  matrix_complete=0
  if python3 "$ANALYSIS/summarize_transport_matrix_progress.py" \
    --project-root "$PROJECT_ROOT" \
    --manifest "$MANIFEST" \
    --details "$OUT/current_case_progress.csv" \
    --summary "$OUT/current_summary.json" \
    --history "$OUT/progress_history.csv" >> "$LOG" 2>&1; then
    if python3 - "$OUT/current_summary.json" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1], encoding="utf-8"))
raise SystemExit(0 if int(summary["remaining_step_total"]) == 0 else 1)
PY
    then
      printf '%s matrix_complete\n' "$(date -Iseconds)" >> "$LOG"
      matrix_complete=1
    fi
  else
    printf '%s progress_snapshot_failed\n' "$(date -Iseconds)" >> "$LOG"
  fi
  high_loading_complete=0
  if [[ -s "$ANALYSIS/monitor_high_loading_runtime_health.py" ]]; then
    if python3 "$ANALYSIS/monitor_high_loading_runtime_health.py" \
      --case "$HIGH_LOADING_BRANCH/paper1_clogging_df0p1_ug0p5_n30000@25125000" \
      --case "$HIGH_LOADING_BRANCH/paper1_clogging_df0p2_ug0p5_n30000@12562500" \
      --out "$HIGH_LOADING_HEALTH" >> "$LOG" 2>&1; then
      if python3 - "$HIGH_LOADING_HEALTH" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
cases = report.get("cases", [])
raise SystemExit(
    0
    if len(cases) == 2
    and all(
        int(case["latest_step"]) == int(case["target_step"])
        for case in cases
    )
    else 1
)
PY
      then
        high_loading_complete=1
      fi
    else
      printf '%s high_loading_runtime_health_failed\n' "$(date -Iseconds)" >> "$LOG"
    fi
  fi
  if (( matrix_complete == 1 && high_loading_complete == 1 )); then
    printf '%s matrix_and_high_loading_complete\n' "$(date -Iseconds)" >> "$LOG"
    exit 0
  fi
  sleep "$INTERVAL_SECONDS"
done
