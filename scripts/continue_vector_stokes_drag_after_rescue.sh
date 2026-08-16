#!/usr/bin/env bash
# Run three full-vector Stokes sensitivity cases after the main Stokes audit.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
BRANCH=${BRANCH:-$RESCUE_ROOT/vector_stokes_drag_sensitivity}
LIGGGHTS_BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}
MAIN_DEPENDENCY_PID=${MAIN_DEPENDENCY_PID:?Set MAIN_DEPENDENCY_PID to the main continuation PID.}
POLL_SECONDS=${POLL_SECONDS:-600}

if [[ "${DRAG_STAGE_LOCK_HELD:-0}" != "1" ]]; then
  exec 8>"$RESCUE_ROOT/.drag_sensitivity_production_stage.lock"
  flock 8
fi

while kill -0 "$MAIN_DEPENDENCY_PID" 2>/dev/null; do
  echo "$(date -Iseconds) waiting_for_main_stokes_evidence pid=$MAIN_DEPENDENCY_PID"
  sleep "$POLL_SECONDS"
done

python3 "$RESCUE_ROOT/analysis_scripts/audit_open_sensitivity_input_matrix.py" \
  --rescue-root "$RESCUE_ROOT" \
  --include vector_stokes_drag_sensitivity \
  --out "$RESCUE_ROOT/analysis_results/open_vector_stokes_input_audit.csv"

mapfile -t CASE_DIRS < <(python3 - "$PROJECT_ROOT" "$BRANCH/vector_stokes_drag_manifest.csv" <<'PY'
import pandas as pd
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
for value in pd.read_csv(sys.argv[2])["case_dir"]:
    case_dir = root / value
    run_id = case_dir.name
    stdout = case_dir / "run_stdout.log"
    restart = case_dir / f"{run_id}.restart"
    text = stdout.read_text(errors="replace") if stdout.is_file() else ""
    if restart.is_file() and restart.stat().st_size > 0 and "81000000" in text and "Loop time of" in text:
        continue
    print(case_dir)
PY
)

for case_dir in "${CASE_DIRS[@]}"; do
  (
    cd "$case_dir"
    run_id=${case_dir##*/}
    if [[ -e "$run_id.restart" || -e run_stdout.log || -e run_stderr.log ]] || compgen -G "${run_id}_all_*.dump" >/dev/null; then
      echo "incomplete_drag_case_requires_audited_recovery run_id=$run_id" >&2
      exit 77
    fi
    mpirun -np "${NP_TRANSPORT:-3}" "$LIGGGHTS_BIN" -in in.debris_injection > run_stdout.log 2> run_stderr.log
  ) &
done
wait

python3 "$RESCUE_ROOT/analysis_scripts/audit_sensitivity_runtime_matrix.py" \
  --project-root "$PROJECT_ROOT" --manifest "$BRANCH/vector_stokes_drag_manifest.csv" \
  --monitor "$RESCUE_ROOT/analysis_scripts/monitor_corrected_recovery_gate.py" \
  --require-frozen --out "$BRANCH/analysis_results/comparison/sensitivity_runtime_audit.csv"

python3 "$RESCUE_ROOT/analysis_scripts/analyze_open_outlet_transport.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$BRANCH/vector_stokes_drag_manifest.csv" \
  --out-dir "$BRANCH/analysis_results" \
  --outlet 0.045 --dt 5e-10 --n-bins 45

python3 "$RESCUE_ROOT/analysis_scripts/compare_vector_stokes_drag_sensitivity.py" \
  --manifest "$BRANCH/vector_stokes_drag_manifest.csv" \
  --axial-analysis "$RESCUE_ROOT/analysis_results" \
  --vector-analysis "$BRANCH/analysis_results" \
  --time 0.04 \
  --out "$BRANCH/analysis_results/comparison"

echo "$(date -Iseconds) vector_stokes_drag_sensitivity_complete"
