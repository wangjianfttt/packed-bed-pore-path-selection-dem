#!/usr/bin/env bash
# Adopt already-running benchmark jobs and finalize only manifest-listed cases.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-$RESCUE_ROOT/published_dispersion_benchmark_open_v5_clearance_corrected}
ORIGINAL_WRAPPER_PID=${ORIGINAL_WRAPPER_PID:?Set stopped original wrapper PID.}
ADOPTED_COMPANION_PID=${ADOPTED_COMPANION_PID:?Set stopped companion PID.}
POLL_SECONDS=${POLL_SECONDS:-60}

timestamp() { date -Iseconds; }

case_complete() {
  local case_dir=$1
  local run_id
  run_id=$(basename "$case_dir")
  [[ -s "$case_dir/${run_id}_fine_final.dump" ]] \
    && [[ -s "$case_dir/$run_id.restart" ]] \
    && grep -q 'Loop time of' "$case_dir/run_stdout.log" \
    && ! grep -qE 'ERROR:|MPI_ABORT' "$case_dir"/run_*.log 2>/dev/null
}

for pid in "$ORIGINAL_WRAPPER_PID" "$ADOPTED_COMPANION_PID"; do
  state=$(ps -o stat= -p "$pid" | tr -d ' ')
  [[ "$state" == T* ]] || { echo "Scheduler $pid is not stopped: $state" >&2; exit 41; }
done

mapfile -t ALL_CASES < <(python3 - "$BENCHMARK_ROOT/benchmark_manifest.csv" <<'PY'
import pandas as pd
import sys

for value in pd.read_csv(sys.argv[1])["case_dir"]:
    print(value)
PY
)
[[ ${#ALL_CASES[@]} -eq 11 ]] || { echo "Expected eleven formal cases" >&2; exit 42; }

while true; do
  pending=0
  for case_dir in "${ALL_CASES[@]}"; do
    if grep -qE 'ERROR:|MPI_ABORT' "$case_dir"/run_*.log 2>/dev/null; then
      echo "Fatal solver signature in manifest case: $case_dir" >&2
      exit 43
    fi
    case_complete "$case_dir" || pending=$((pending + 1))
  done
  (( pending == 0 )) && break
  echo "$(timestamp) manifest_cases_pending=$pending"
  sleep "$POLL_SECONDS"
done

kill -KILL "$ADOPTED_COMPANION_PID" "$ORIGINAL_WRAPPER_PID" 2>/dev/null || true
staged="$BENCHMARK_ROOT/analysis_scripts/continue_published_benchmark_after_rescue.sh.restart_safe.next"
active="$BENCHMARK_ROOT/analysis_scripts/continue_published_benchmark_after_rescue.sh"
[[ -s "$staged" ]] && mv -f "$staged" "$active"

python3 "$BENCHMARK_ROOT/analysis_scripts/audit_published_benchmark_parameter_fidelity.py" \
  --config "$BENCHMARK_ROOT/published_dispersion_benchmark_calibrated.yaml" \
  --out "$BENCHMARK_ROOT/analysis_results/published_benchmark_parameter_fidelity.json"

python3 "$BENCHMARK_ROOT/analysis_scripts/analyze_published_dispersion_benchmark.py" \
  --manifest "$BENCHMARK_ROOT/benchmark_manifest.csv" \
  --experiment "$BENCHMARK_ROOT/kikuchi2015_digitized_profile.csv" \
  --published-calculation "$BENCHMARK_ROOT/kikuchi2015_digitized_calculation_profile.csv" \
  --out "$BENCHMARK_ROOT/analysis_results_initial_window"

BENCHMARK_ROOT="$BENCHMARK_ROOT" MAX_JOBS=11 \
  bash "$BENCHMARK_ROOT/analysis_scripts/run_published_benchmark_postfeed_extensions.sh"
BENCHMARK_ROOT="$BENCHMARK_ROOT" MAX_JOBS=10 \
  bash "$BENCHMARK_ROOT/analysis_scripts/run_published_benchmark_terminal_collection.sh"

echo "$(timestamp) published_dispersion_benchmark_complete_accelerated_manifest_only"
