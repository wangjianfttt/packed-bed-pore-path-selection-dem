#!/usr/bin/env bash
# Resume interrupted Paper 1 transport branches from timestep-proven checkpoints.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
ANALYSIS=${ANALYSIS:-$RESCUE_ROOT/analysis_scripts}
BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}
NP=${LIGGGHTS_MPI_NP:-3}
MAIN_MAX_JOBS=${MAIN_MAX_JOBS:-8}
RECOVER_MAIN=${RECOVER_MAIN:-1}
RECOVER_DYNAMIC=${RECOVER_DYNAMIC:-1}
RECOVER_CLOGGING=${RECOVER_CLOGGING:-1}
RESTART_EARLY_READER=${RESTART_EARLY_READER:-1}
RESTART_CLOGGING_READER=${RESTART_CLOGGING_READER:-1}
RESTART_PIPELINE_READERS=${RESTART_PIPELINE_READERS:-1}
SKIP_GLOBAL_LOCK=${SKIP_GLOBAL_LOCK:-0}

if [[ "$SKIP_GLOBAL_LOCK" != "1" ]]; then
  exec 8>"$RESCUE_ROOT/.power_interruption_recovery.lock"
  flock -n 8 || { echo power_interruption_recovery_lock_busy >&2; exit 75; }
fi

for helper in \
  select_transport_checkpoint.py \
  materialize_transport_checkpoint_continuation.py \
  quarantine_transport_outputs_after_checkpoint.py; do
  [[ -s "$ANALYSIS/$helper" ]] || { echo "missing_recovery_helper=$helper" >&2; exit 2; }
done
[[ -x "$BIN" ]] || { echo "missing_liggghts_binary=$BIN" >&2; exit 2; }

case_complete() {
  local case_dir=$1 run_id target latest
  run_id=$(basename "$case_dir")
  target=$(awk '$1 == "run" && $2 ~ /^[0-9]+$/ {value=$2} END {print value+0}' \
    "$case_dir/in.debris_injection")
  latest=$(awk 'NF > 3 && $1 ~ /^[0-9]+$/ {value=$1} END {print value+0}' \
    "$case_dir/run_stdout.log" 2>/dev/null || true)
  [[ -s "$case_dir/$run_id.restart" ]] \
    && [[ -s "$case_dir/${run_id}_all_${target}.dump" ]] \
    && [[ -s "$case_dir/${run_id}_type2_${target}.dump" ]] \
    && (( latest >= target ))
}

resume_case() {
  local case_dir=$1 mobile_bed=$2 run_id selector_args=()
  run_id=$(basename "$case_dir")
  if case_complete "$case_dir"; then
    echo "power_recovery_skip_complete=$run_id"
    return 0
  fi
  if [[ "$mobile_bed" == "1" ]]; then
    selector_args+=(--allow-mobile-bed)
  fi
  (
    exec 9>"$case_dir/.transport_case.lock"
    flock -n 9 || { echo "power_recovery_case_lock_busy=$run_id" >&2; exit 75; }
    cd "$case_dir"
    python3 "$ANALYSIS/select_transport_checkpoint.py" \
      --case-dir "$PWD" --run-id "$run_id" \
      --out-input "$PWD/in.checkpoint_continuation" \
      --out-audit "$PWD/checkpoint_selection_audit.json" \
      "${selector_args[@]}"
    python3 "$ANALYSIS/quarantine_transport_outputs_after_checkpoint.py" \
      --case-dir "$PWD" --run-id "$run_id" \
      --selection-audit "$PWD/checkpoint_selection_audit.json" \
      --out "$PWD/checkpoint_output_quarantine_audit.json"
    checkpoint_step=$(python3 -c \
      'import json; print(json.load(open("checkpoint_selection_audit.json"))["checkpoint_step"])')
    printf '\nPOWER_INTERRUPTION_CONTINUATION_START step=%s\n' "$checkpoint_step" \
      >> run_stdout.log
    mpirun -np "$NP" "$BIN" -in in.checkpoint_continuation \
      >> run_stdout.log 2>> run_stderr.log
  )
}

main_pid=0
if [[ "$RECOVER_MAIN" == "1" ]]; then
  # The formal matrix queue already contains the same checkpoint-selection and
  # post-checkpoint quarantine sequence for every frozen-bed case.
  (
    cd "$RESCUE_ROOT"
    MAX_JOBS="$MAIN_MAX_JOBS" LIGGGHTS_MPI_NP="$NP" \
      bash run_transport_queue.sh
  ) > "$RESCUE_ROOT/power_recovery_main_queue.log" 2>&1 &
  main_pid=$!
  echo "$main_pid" > "$RESCUE_ROOT/power_recovery_main_queue.pid"
fi

dynamic_root="$RESCUE_ROOT/dynamic_bed_sensitivity"
dynamic_pid=0
if [[ "$RECOVER_DYNAMIC" == "1" ]]; then
  (
    for case_dir in "$dynamic_root"/paper1_dynamic_bed_*; do
      [[ -d "$case_dir" ]] || continue
      resume_case "$case_dir" 1 &
    done
    wait
  ) > "$dynamic_root/power_recovery_queue.log" 2>&1 &
  dynamic_pid=$!
  echo "$dynamic_pid" > "$dynamic_root/power_recovery_queue.pid"
fi

clogging_root="$RESCUE_ROOT/geometric_clogging_branch"
clogging_pid=0
if [[ "$RECOVER_CLOGGING" == "1" ]]; then
  (
    exec 7>"$clogging_root/.geometric_clogging_queue.lock"
    flock -n 7 || { echo geometric_clogging_queue_lock_busy >&2; exit 75; }
    for case_dir in "$clogging_root"/paper1_clogging_df*; do
      [[ -d "$case_dir" ]] || continue
      resume_case "$case_dir" 0 &
    done
    wait
  ) > "$clogging_root/power_recovery_queue.log" 2>&1 &
  clogging_pid=$!
  echo "$clogging_pid" > "$clogging_root/queue.pid"
fi

# These readers wait for terminal files and never alter active solver states.
if [[ "$RESTART_EARLY_READER" == "1" ]]; then
  nohup bash "$ANALYSIS/watch_early_sensitivity_decisions.sh" \
    > "$RESCUE_ROOT/early_sensitivity_decisions_watcher.nohup.log" 2>&1 < /dev/null &
  echo $! > "$RESCUE_ROOT/early_sensitivity_decisions_watcher.pid"
fi
if [[ "$RESTART_CLOGGING_READER" == "1" ]]; then
  nohup bash "$ANALYSIS/finalize_geometric_clogging_branch.sh" \
    > "$RESCUE_ROOT/geometric_clogging_finalizer.nohup.log" 2>&1 < /dev/null &
  echo $! > "$RESCUE_ROOT/geometric_clogging_finalizer.pid"
fi
if [[ "$RESTART_PIPELINE_READERS" == "1" ]]; then
  for reader in \
    watch_main_transport_postprocess.sh \
    watch_dynamic_bed_terminal_preflight.sh \
    watch_sensitivity_postprocess.sh \
    watch_model_form_route.sh \
    watch_high_loading_topology_resolution.sh \
    watch_high_loading_ct_topology_interpretation.sh \
    watch_geometry_transport_interplay.sh \
    watch_pairwise_model_form_interactions.sh \
    watch_remote_evidence_assembly.sh \
    watch_power_recovered_published_benchmark.sh \
    watch_formal_frozen_benchmark_route.sh \
    watch_formal_dynamic_benchmark_contingency.sh; do
    stem=${reader%.sh}
    nohup bash "$ANALYSIS/$reader" \
      > "$RESCUE_ROOT/${stem}.nohup.log" 2>&1 < /dev/null &
    echo $! > "$RESCUE_ROOT/${stem}.pid"
  done
  nohup env SKIP_TERMINAL_RUNNER=1 \
    BENCHMARK_ROOT="$RESCUE_ROOT/published_dispersion_benchmark_open_v5_clearance_corrected" \
    bash "$ANALYSIS/watch_reduced_formal_benchmark.sh" \
    > "$RESCUE_ROOT/watch_reduced_formal_benchmark.nohup.log" 2>&1 < /dev/null &
  echo $! > "$RESCUE_ROOT/watch_reduced_formal_benchmark.pid"
fi

python3 - "$RESCUE_ROOT/power_recovery_status.json" \
  "$main_pid" "$dynamic_pid" "$clogging_pid" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

out = Path(sys.argv[1])
payload = {
    "schema_version": 1,
    "status": "launched",
    "launched_at_utc": datetime.now(timezone.utc).isoformat(),
    "main_matrix_queue_pid": int(sys.argv[2]),
    "dynamic_bed_queue_pid": int(sys.argv[3]),
    "geometric_clogging_queue_pid": int(sys.argv[4]),
    "recovery_rule": "same-step dump matched checkpoint; no repeated insertion",
}
out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "power_recovery_launched main=$main_pid dynamic=$dynamic_pid clogging=$clogging_pid"
