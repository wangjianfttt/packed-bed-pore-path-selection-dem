#!/usr/bin/env bash
# Run the independent published cold-model benchmark after the rescue queues.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-$RESCUE_ROOT/published_dispersion_benchmark_open_v5_clearance_corrected}
LIGGGHTS_BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}
MAIN_DEPENDENCY_PID=${MAIN_DEPENDENCY_PID:?Set MAIN_DEPENDENCY_PID to the geometric-clogging continuation PID.}
POLL_SECONDS=${POLL_SECONDS:-600}
NP_BED=${NP_BED:-4}
NP_TRANSPORT=${NP_TRANSPORT:-3}
MAX_TRANSPORT_JOBS=${MAX_TRANSPORT_JOBS:-3}
LOCK_POLL_SECONDS=${LOCK_POLL_SECONDS:-60}

# Keep one launcher for the whole benchmark campaign. The per-case locks below
# prevent duplicate cases; this additional lock also preserves the intended
# campaign-wide concurrency when a launcher is invoked more than once.
exec 8>"$BENCHMARK_ROOT/.benchmark_campaign.lock"
if ! flock -n 8; then
  echo "$(date -Iseconds) benchmark_campaign_already_running"
  exit 0
fi

[[ ! -e "$BENCHMARK_ROOT/INVALID_CAPTURE_WALL_BRANCH_20260713.json" ]] || {
  echo "Refusing quarantined capture-wall benchmark: $BENCHMARK_ROOT" >&2
  exit 60
}

while kill -0 "$MAIN_DEPENDENCY_PID" 2>/dev/null; do
  echo "$(date -Iseconds) waiting_for_rescue_and_clogging pid=$MAIN_DEPENDENCY_PID"
  sleep "$POLL_SECONDS"
done

run_bed() {
  local case_dir=$1
  local run_id
  run_id=$(basename "$case_dir")
  if [[ -s "$case_dir/$run_id.data" && -s "$case_dir/$run_id.restart" ]] \
      && grep -q 'Loop time of' "$case_dir/run_stdout.log" 2>/dev/null \
      && ! grep -qE 'ERROR:|MPI_ABORT' "$case_dir"/run_*.log 2>/dev/null; then
    echo "$(date -Iseconds) skip_completed_bed run_id=$run_id"
    return 0
  fi
  (
    cd "$case_dir"
    mpirun -np "$NP_BED" "$LIGGGHTS_BIN" -in in.generate_bed > run_stdout.log 2> run_stderr.log
  )
}

for seed in 401 501 601; do
  run_bed "$BENCHMARK_ROOT/kikuchi2015_bed_b${seed}" &
done
wait

for seed in 401 501 601; do
  data="$BENCHMARK_ROOT/kikuchi2015_bed_b${seed}/kikuchi2015_bed_b${seed}.data"
  restart="$BENCHMARK_ROOT/kikuchi2015_bed_b${seed}/kikuchi2015_bed_b${seed}.restart"
  [[ -s "$data" && -s "$restart" ]] || { echo "Missing bed output for seed $seed" >&2; exit 31; }
  atoms=$(awk '/ atoms$/{print $1; exit}' "$data")
  [[ "$atoms" == "813" ]] || { echo "Bed seed $seed contains $atoms atoms, expected 813" >&2; exit 32; }
  if grep -qE 'ERROR:|MPI_ABORT' "$BENCHMARK_ROOT/kikuchi2015_bed_b${seed}"/run_*.log 2>/dev/null; then
    echo "Solver error in bed seed $seed" >&2
    exit 33
  fi
done

# Bed comparability is a pre-transport gate, not a post hoc validation result.
python3 "$BENCHMARK_ROOT/analysis_scripts/audit_published_benchmark_beds.py" \
  --root "$BENCHMARK_ROOT" \
  --out "$BENCHMARK_ROOT/bed_audit"

mapfile -t CASE_DIRS < <(python3 - "$BENCHMARK_ROOT/benchmark_manifest.csv" <<'PY'
import pandas as pd
import sys
for value in pd.read_csv(sys.argv[1])["case_dir"]:
    print(value)
PY
)

run_transport() {
  local case_dir=$1
  local run_id
  run_id=$(basename "$case_dir")
  if [[ -s "$case_dir/${run_id}_fine_final.dump" && -s "$case_dir/$run_id.restart" ]] \
      && grep -q 'Loop time of' "$case_dir"/*stdout*.log "$case_dir"/extension_*.log 2>/dev/null \
      && ! grep -qE 'ERROR:|MPI_ABORT' "$case_dir"/run_*.log 2>/dev/null; then
    echo "$(date -Iseconds) skip_completed_transport run_id=$run_id"
    return 0
  fi
  (
    exec 9>"$case_dir/.benchmark_run.lock"
    if ! flock -n 9; then
      echo "$(date -Iseconds) transport_lock_busy_waiting run_id=$run_id"
      while true; do
        if grep -qE 'ERROR:|MPI_ABORT' "$case_dir"/run_*.log 2>/dev/null; then
          echo "Fatal solver signature in lock-owning transport: $run_id" >&2
          exit 34
        fi
        if [[ -s "$case_dir/${run_id}_fine_final.dump" \
            && -s "$case_dir/$run_id.restart" ]] \
            && grep -q 'Loop time of' "$case_dir"/*stdout*.log "$case_dir"/extension_*.log 2>/dev/null; then
          echo "$(date -Iseconds) lock_owner_completed_transport run_id=$run_id"
          exit 0
        fi
        sleep "$LOCK_POLL_SECONDS"
      done
    fi
    cd "$case_dir"
    mpirun -np "$NP_TRANSPORT" "$LIGGGHTS_BIN" -in in.dispersion > run_stdout.log 2> run_stderr.log
  )
}

active=0
for case_dir in "${CASE_DIRS[@]}"; do
  run_transport "$case_dir" &
  active=$((active + 1))
  if (( active >= MAX_TRANSPORT_JOBS )); then
    wait -n
    active=$((active - 1))
  fi
done
wait

python3 "$BENCHMARK_ROOT/analysis_scripts/audit_published_benchmark_parameter_fidelity.py" \
  --config "$BENCHMARK_ROOT/published_dispersion_benchmark_calibrated.yaml" \
  --out "$BENCHMARK_ROOT/analysis_results/published_benchmark_parameter_fidelity.json"

python3 "$BENCHMARK_ROOT/analysis_scripts/analyze_published_dispersion_benchmark.py" \
  --manifest "$BENCHMARK_ROOT/benchmark_manifest.csv" \
  --experiment "$BENCHMARK_ROOT/kikuchi2015_digitized_profile.csv" \
  --published-calculation "$BENCHMARK_ROOT/kikuchi2015_digitized_calculation_profile.csv" \
  --out "$BENCHMARK_ROOT/analysis_results"

echo "$(date -Iseconds) published_dispersion_benchmark_complete"
