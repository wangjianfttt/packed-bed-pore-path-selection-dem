#!/usr/bin/env bash
# Use idle workstation capacity without changing any benchmark input or gate.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-$RESCUE_ROOT/published_dispersion_benchmark_open_v5_clearance_corrected}
LIGGGHTS_BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}
ORIGINAL_WRAPPER_PID=${ORIGINAL_WRAPPER_PID:?Set the active original benchmark wrapper PID.}
NP_TRANSPORT=${NP_TRANSPORT:-3}
POLL_SECONDS=${POLL_SECONDS:-60}

[[ ! -e "$BENCHMARK_ROOT/INVALID_CAPTURE_WALL_BRANCH_20260713.json" ]] || {
  echo "Refusing quarantined capture-wall benchmark: $BENCHMARK_ROOT" >&2
  exit 60
}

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

case_active() {
  local case_dir=$1
  local target pid cwd
  target=$(readlink -f "$case_dir")
  while read -r pid; do
    [[ -n "$pid" ]] || continue
    cwd=$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)
    [[ "$cwd" == "$target" ]] && return 0
  done < <(pgrep -f '[m]pirun .* -in in\.dispersion' || true)
  return 1
}

restore_original=1
pids=()
cleanup() {
  status=$?
  if (( status != 0 && restore_original == 1 )); then
    for pid in "${pids[@]}"; do
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    echo "$(timestamp) companion_failed status=$status restoring_original=$ORIGINAL_WRAPPER_PID" >&2
    kill -CONT "$ORIGINAL_WRAPPER_PID" 2>/dev/null || true
  fi
  trap - EXIT
  exit "$status"
}
trap cleanup EXIT

kill -0 "$ORIGINAL_WRAPPER_PID"
kill -STOP "$ORIGINAL_WRAPPER_PID"
echo "$(timestamp) original_wrapper_stopped pid=$ORIGINAL_WRAPPER_PID"

mapfile -t ALL_CASES < <(python3 - "$BENCHMARK_ROOT/benchmark_manifest.csv" <<'PY'
import pandas as pd
import sys

frame = pd.read_csv(sys.argv[1])
if len(frame) != 11 or frame["run_id"].nunique() != 11 or frame["case_dir"].nunique() != 11:
    raise SystemExit("Benchmark manifest must contain eleven unique formal cases")
for value in frame["case_dir"]:
    print(value)
PY
)
[[ ${#ALL_CASES[@]} -eq 11 ]] || {
  echo "Expected eleven formal benchmark cases, found ${#ALL_CASES[@]}" >&2
  exit 31
}

run_case() {
  local case_dir=$1
  local run_id
  run_id=$(basename "$case_dir")
  if case_complete "$case_dir"; then
    echo "$(timestamp) skip_completed run_id=$run_id"
    return 0
  fi
  echo "$(timestamp) companion_start run_id=$run_id"
  (
    exec 9>"$case_dir/.benchmark_run.lock"
    if ! flock -n 9; then
      echo "$(timestamp) companion_lock_busy run_id=$run_id"
      exit 0
    fi
    cd "$case_dir"
    mpirun -np "$NP_TRANSPORT" "$LIGGGHTS_BIN" -in in.dispersion \
      > run_stdout.log 2> run_stderr.log
  )
  case_complete "$case_dir" || {
    echo "Incomplete companion case: $run_id" >&2
    return 32
  }
  echo "$(timestamp) companion_complete run_id=$run_id"
}

for case_dir in "${ALL_CASES[@]}"; do
  if case_complete "$case_dir"; then
    echo "$(timestamp) skip_completed run_id=$(basename "$case_dir")"
  elif case_active "$case_dir"; then
    echo "$(timestamp) adopt_active run_id=$(basename "$case_dir")"
  else
    run_case "$case_dir" &
    pids+=("$!")
  fi
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

while true; do
  pending=0
  for case_dir in "${ALL_CASES[@]}"; do
    if grep -qE 'ERROR:|MPI_ABORT' "$case_dir"/run_*.log 2>/dev/null; then
      echo "Fatal solver signature in manifest case: $case_dir" >&2
      exit 33
    fi
    case_complete "$case_dir" || pending=$((pending + 1))
  done
  (( pending == 0 )) && break
  echo "$(timestamp) waiting_for_manifest_cases pending=$pending"
  sleep "$POLL_SECONDS"
done

for case_dir in "${ALL_CASES[@]}"; do
  case_complete "$case_dir" || { echo "Final benchmark audit failed: $case_dir" >&2; exit 33; }
done

kill -KILL "$ORIGINAL_WRAPPER_PID" 2>/dev/null || true
restore_original=0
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
