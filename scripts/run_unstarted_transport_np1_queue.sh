#!/usr/bin/env bash
# Fill released Paper 1 capacity with approved restarts or pristine cases.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
MANIFEST=${MANIFEST:-$RESCUE_ROOT/rescue_unique_run_manifest.csv}
ANALYSIS=${ANALYSIS:-$RESCUE_ROOT/analysis_scripts}
BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}
MAX_JOBS=${MAX_JOBS:-24}
RESERVE_CPUS=${RESERVE_CPUS:-4}
PAPER1_RANK_FLOOR=${PAPER1_RANK_FLOOR:-45}
CAPACITY_POLL_SECONDS=${CAPACITY_POLL_SECONDS:-60}
LAUNCH_SPACING_SECONDS=${LAUNCH_SPACING_SECONDS:-20}
DRY_RUN=${DRY_RUN:-0}
LOG=${LOG:-$RESCUE_ROOT/unstarted_np1_queue.log}
PID_FILE=${PID_FILE:-$RESCUE_ROOT/unstarted_np1_queue.pid}
COMPLETE=${COMPLETE:-$RESCUE_ROOT/unstarted_np1_queue_complete.json}

[[ -s "$MANIFEST" ]] || { echo "missing_manifest=$MANIFEST" >&2; exit 2; }

list_future_cases() {
  python3 - "$PROJECT_ROOT" "$MANIFEST" <<'PY'
from pathlib import Path
import json
import sys

import pandas as pd

project_root = Path(sys.argv[1])
manifest = pd.read_csv(sys.argv[2])
required = {"run_id", "case_dir", "observation_time_s"}
missing = required.difference(manifest.columns)
if missing:
    raise SystemExit(f"manifest lacks columns: {sorted(missing)}")
if manifest["run_id"].duplicated().any():
    raise SystemExit("manifest contains duplicate run IDs")

rows = []
for row in manifest.itertuples(index=False):
    case = Path(str(row.case_dir))
    if not case.is_absolute():
        case = project_root / case
    if not case.is_dir():
        raise SystemExit(f"missing case directory: {case}")
    run_id = str(row.run_id)
    request = case / "restart_from_zero_request.json"
    if request.is_file():
        payload = json.loads(request.read_text(encoding="utf-8"))
        if payload.get("approved_for_fresh_restart") is not True:
            raise SystemExit(f"unapproved fresh restart request: {request}")
        if payload.get("run_id") != run_id:
            raise SystemExit(f"fresh restart request run ID mismatch: {request}")
        rows.append((0, float(row.observation_time_s), "restart_zero", run_id, case))
        continue
    generated = []
    generated.extend(case.glob(f"{run_id}_type2_*.dump"))
    generated.extend(case.glob(f"{run_id}_all_*.dump"))
    generated.extend(case.glob(f"{run_id}*checkpoint*.restart"))
    generated.extend(case.glob(f"{run_id}.restart"))
    stdout = case / "run_stdout.log"
    stderr = case / "run_stderr.log"
    if generated or (stdout.is_file() and stdout.stat().st_size) or (
        stderr.is_file() and stderr.stat().st_size
    ):
        continue
    rows.append((1, float(row.observation_time_s), "pristine", run_id, case))

for _, _, mode, run_id, case in sorted(rows):
    print(f"{mode}\t{run_id}\t{case}")
PY
}

CANDIDATES=()
while IFS= read -r record; do
  CANDIDATES+=("$record")
done < <(list_future_cases)
if [[ "$DRY_RUN" == "1" ]]; then
  for record in "${CANDIDATES[@]}"; do
    IFS=$'\t' read -r mode run_id case_dir <<< "$record"
    printf 'np1_future_candidate=%s mode=%s\n' "$run_id" "$mode"
  done
  printf 'np1_future_candidate_count=%d\n' "${#CANDIDATES[@]}"
  exit 0
fi

[[ -x "$BIN" ]] || { echo "missing_liggghts_binary=$BIN" >&2; exit 2; }
[[ -s "$ANALYSIS/monitor_corrected_recovery_gate.py" ]] || {
  echo "missing_runtime_monitor=$ANALYSIS/monitor_corrected_recovery_gate.py" >&2
  exit 2
}
[[ -s "$ANALYSIS/prepare_zero_checkpoint_restart.py" ]] || {
  echo "missing_zero_checkpoint_restart_helper=$ANALYSIS/prepare_zero_checkpoint_restart.py" >&2
  exit 2
}

exec 8>"$RESCUE_ROOT/.unstarted_np1_queue.lock"
flock -n 8 || { echo unstarted_np1_queue_lock_busy >&2; exit 75; }
printf '%s\n' "$$" > "$PID_FILE.tmp"
mv "$PID_FILE.tmp" "$PID_FILE"
cleanup_pid() {
  [[ -f "$PID_FILE" ]] || return 0
  [[ "$(cat "$PID_FILE" 2>/dev/null)" == "$$" ]] && rm -f "$PID_FILE"
}
trap cleanup_pid EXIT

additional_capacity_now() {
  local active_jobs=$1
  local paper1_solver_ranks
  paper1_solver_ranks=$(python3 - "$RESCUE_ROOT" <<'PY'
import os
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
count = 0
for entry in Path("/proc").glob("[0-9]*"):
    try:
        cwd = Path(os.readlink(entry / "cwd")).resolve()
        cwd.relative_to(root)
        executable = Path(os.readlink(entry / "exe")).name
    except (FileNotFoundError, OSError, RuntimeError, ValueError):
        continue
    if executable.startswith("lmp_"):
        count += 1
print(count)
PY
  )
  python3 - "$MAX_JOBS" "$RESERVE_CPUS" "$active_jobs" \
    "$PAPER1_RANK_FLOOR" "$paper1_solver_ranks" <<'PY'
import math
import os
import sys

max_jobs, reserve_cpus, active_jobs, rank_floor, paper1_ranks = map(int, sys.argv[1:])
cpu_count = os.cpu_count() or 1
free_by_load = max(0, math.floor(cpu_count - reserve_cpus - os.getloadavg()[0]))
replacement_capacity = max(0, rank_floor - paper1_ranks)
print(min(max(0, max_jobs - active_jobs), max(free_by_load, replacement_capacity)))
PY
}

wait_for_capacity() {
  while true; do
    local active_jobs
    active_jobs=$(jobs -rp | wc -l)
    if (( active_jobs >= MAX_JOBS )); then
      wait -n || true
    elif (( $(additional_capacity_now "$active_jobs") >= 1 )); then
      return 0
    else
      sleep "$CAPACITY_POLL_SECONDS"
    fi
  done
}

case_still_pristine() {
  local case_dir=$1 run_id=$2
  [[ ! -s "$case_dir/run_stdout.log" && ! -s "$case_dir/run_stderr.log" ]] || return 1
  ! find "$case_dir" -maxdepth 1 -type f \
    \( -name "${run_id}_type2_*.dump" -o -name "${run_id}_all_*.dump" \
       -o -name "${run_id}*checkpoint*.restart" -o -name "${run_id}.restart" \) \
    -print -quit | grep -q .
}

run_case() {
  local mode=$1 run_id=$2 case_dir=$3
  (
    exec 9>"$case_dir/.transport_case.lock"
    flock -n 9 || { echo "np1_skip_locked=$run_id" >> "$LOG"; exit 0; }
    if [[ "$mode" == "restart_zero" ]]; then
      python3 "$ANALYSIS/prepare_zero_checkpoint_restart.py" \
        --case-dir "$case_dir" --run-id "$run_id" \
        --request "$case_dir/restart_from_zero_request.json" \
        --out "$case_dir/zero_checkpoint_restart_preparation.json" >> "$LOG"
      printf '%s np1_zero_checkpoint_archived=%s\n' "$(date -Iseconds)" "$run_id" >> "$LOG"
    elif [[ "$mode" != "pristine" ]]; then
      echo "np1_invalid_candidate_mode=$mode run_id=$run_id" >> "$LOG"
      exit 2
    fi
    if ! case_still_pristine "$case_dir" "$run_id"; then
      echo "np1_skip_nonpristine=$run_id" >> "$LOG"
      exit 0
    fi
    cd "$case_dir"
    printf '%s np1_start=%s\n' "$(date -Iseconds)" "$run_id" >> "$LOG"
    # Independent mpirun invocations otherwise bind every single rank to the
    # first physical core. Let the host scheduler distribute these low-priority
    # background cases across the available CPUs.
    nice -n 10 mpirun --bind-to none -np 1 "$BIN" -in in.debris_injection \
      > run_stdout.log 2> run_stderr.log &
    local solver_pid=$!
    echo "$solver_pid" > formal_case.pid
    python3 "$ANALYSIS/monitor_corrected_recovery_gate.py" \
      --case-dir "$PWD" --run-id "$run_id" --queue /bin/true \
      --pid-file "$PWD/formal_case.pid" --out "$PWD/formal_case_gate.json" \
      --expected-bed 10000 --expected-fine 3000 --poll-seconds 60 \
      --max-jobs 1 --mpi-np 1 --require-frozen-bed --audit-only
    wait "$solver_pid"
    printf 'passed\n' > queue_case_passed.marker
    printf '%s np1_complete=%s\n' "$(date -Iseconds)" "$run_id" >> "$LOG"
  )
}

printf '%s candidate_count=%d mpi_ranks_per_case=1\n' \
  "$(date -Iseconds)" "${#CANDIDATES[@]}" >> "$LOG"
for record in "${CANDIDATES[@]}"; do
  IFS=$'\t' read -r mode run_id case_dir <<< "$record"
  wait_for_capacity
  run_case "$mode" "$run_id" "$case_dir" &
  sleep "$LAUNCH_SPACING_SECONDS"
done
wait || true

python3 - "$COMPLETE" "$LOG" "${#CANDIDATES[@]}" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

out, log, candidates = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
text = log.read_text(errors="replace") if log.is_file() else ""
payload = {
    "status": "queue_finished",
    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    "candidate_count": candidates,
    "started_count": text.count(" np1_start="),
    "completed_count": text.count(" np1_complete="),
    "scope": "explicitly approved zero-checkpoint restarts followed by pristine cases",
}
out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY
