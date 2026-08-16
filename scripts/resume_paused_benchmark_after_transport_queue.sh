#!/usr/bin/env bash
# Resume capacity-paused benchmark sensitivities after all formal transport gates pass.
set -euo pipefail

RESCUE_ROOT=${RESCUE_ROOT:-/data1/wangjian/fractional_dem_project/cases/clogging_scan/paper1_rescue_revision}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-$RESCUE_ROOT/published_dispersion_benchmark_open_v5_clearance_corrected}
FORMAL_GATE=${FORMAL_GATE:-$RESCUE_ROOT/analysis_results/formal_case_gates/formal_case_gate_audit.json}
PAUSED_GROUPS=${PAUSED_GROUPS:-$BENCHMARK_ROOT/critical_path_paused_process_groups.tsv}
POLL_SECONDS=${POLL_SECONDS:-300}

[[ -s "$PAUSED_GROUPS" ]] || { echo "Missing paused-process table: $PAUSED_GROUPS" >&2; exit 31; }

formal_transport_complete() {
  [[ -s "$FORMAL_GATE" ]] || return 1
  python3 - "$FORMAL_GATE" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
passed = (
    data.get("all_35_formal_case_gates_passed") is True
    and data.get("all_35_log_sequences_monotonic") is True
    and int(data.get("case_count", 0)) == 35
    and int(data.get("passed_case_count", 0)) == 35
)
raise SystemExit(0 if passed else 1)
PY
}

while ! formal_transport_complete; do
  echo "$(date -Iseconds) waiting_for=formal_35_case_gate_before_benchmark_resume"
  sleep "$POLL_SECONDS"
done

declare -A resumed=()
while IFS=$'\t' read -r run_id mpirun_pid process_group; do
  [[ -n "$run_id" && -n "$mpirun_pid" && -n "$process_group" ]] || continue
  [[ -z "${resumed[$process_group]:-}" ]] || continue
  state=$(ps -o stat= -p "$mpirun_pid" 2>/dev/null | tr -d '[:space:]')
  if [[ "$state" == T* ]]; then
    kill -CONT -- "-$process_group"
    echo "$(date -Iseconds) resumed_process_group=$process_group first_run=$run_id"
  elif [[ -n "$state" ]]; then
    echo "$(date -Iseconds) process_group_already_running=$process_group first_run=$run_id state=$state"
  else
    echo "Missing paused mpirun for $run_id (pid=$mpirun_pid)" >&2
    exit 32
  fi
  resumed[$process_group]=1
done < "$PAUSED_GROUPS"

echo "$(date -Iseconds) paused_benchmark_process_groups_resumed=${#resumed[@]}"
