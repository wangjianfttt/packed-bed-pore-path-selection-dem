#!/usr/bin/env bash
# Run finite-Re and vector-Stokes production trajectories before comparison data exist.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
LIGGGHTS_BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}
NP_TRANSPORT=${NP_TRANSPORT:-3}

exec 8>"$RESCUE_ROOT/.drag_sensitivity_production_stage.lock"
flock -n 8 || { echo "drag_sensitivity_production_stage_lock_busy" >&2; exit 75; }

python3 "$RESCUE_ROOT/analysis_scripts/audit_open_sensitivity_input_matrix.py" \
  --rescue-root "$RESCUE_ROOT" \
  --include finite_re_drag_sensitivity \
  --include vector_stokes_drag_sensitivity \
  --out "$RESCUE_ROOT/analysis_results/open_drag_sensitivity_input_audit.csv"

mapfile -t CASE_DIRS < <(python3 - "$PROJECT_ROOT" \
  "$RESCUE_ROOT/finite_re_drag_sensitivity/finite_re_drag_manifest.csv" \
  "$RESCUE_ROOT/vector_stokes_drag_sensitivity/vector_stokes_drag_manifest.csv" <<'PY'
import pathlib
import pandas as pd
import sys

root = pathlib.Path(sys.argv[1])
for manifest in sys.argv[2:]:
    for value in pd.read_csv(manifest)["case_dir"]:
        case_dir = root / value
        run_id = case_dir.name
        stdout = case_dir / "run_stdout.log"
        restart = case_dir / f"{run_id}.restart"
        text = stdout.read_text(errors="replace") if stdout.is_file() else ""
        complete = (
            restart.is_file()
            and restart.stat().st_size > 0
            and "81000000" in text
            and "Loop time of" in text
        )
        if not complete:
            print(case_dir)
PY
)

echo "$(date -Iseconds) drag_sensitivity_stage_cases=${#CASE_DIRS[@]}"
for case_dir in "${CASE_DIRS[@]}"; do
  (
    cd "$case_dir"
    run_id=${case_dir##*/}
    if [[ -e "$run_id.restart" || -e run_stdout.log || -e run_stderr.log ]]; then
      echo "incomplete_drag_case_requires_audited_recovery run_id=$run_id" >&2
      exit 77
    fi
    mpirun -np "$NP_TRANSPORT" "$LIGGGHTS_BIN" -in in.debris_injection \
      > run_stdout.log 2> run_stderr.log
  ) &
done
wait

python3 "$RESCUE_ROOT/analysis_scripts/audit_sensitivity_runtime_matrix.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$RESCUE_ROOT/finite_re_drag_sensitivity/finite_re_drag_manifest.csv" \
  --monitor "$RESCUE_ROOT/analysis_scripts/monitor_corrected_recovery_gate.py" \
  --require-frozen \
  --out "$RESCUE_ROOT/finite_re_drag_sensitivity/analysis_results/comparison/sensitivity_runtime_audit.csv"
python3 "$RESCUE_ROOT/analysis_scripts/audit_sensitivity_runtime_matrix.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$RESCUE_ROOT/vector_stokes_drag_sensitivity/vector_stokes_drag_manifest.csv" \
  --monitor "$RESCUE_ROOT/analysis_scripts/monitor_corrected_recovery_gate.py" \
  --require-frozen \
  --out "$RESCUE_ROOT/vector_stokes_drag_sensitivity/analysis_results/comparison/sensitivity_runtime_audit.csv"

python3 - "${CASE_DIRS[@]}" <<'PY'
import pathlib
import re
import sys

fatal = re.compile(r"ERROR:|MPI_ABORT|Lost atoms|Segmentation fault|\bKilled\b", re.I)
failures = []
for raw in sys.argv[1:]:
    case_dir = pathlib.Path(raw)
    run_id = case_dir.name
    stdout = (case_dir / "run_stdout.log").read_text(errors="replace")
    stderr = (case_dir / "run_stderr.log").read_text(errors="replace")
    restart = case_dir / f"{run_id}.restart"
    if not restart.is_file() or restart.stat().st_size == 0 or "81000000" not in stdout or fatal.search(stdout + stderr):
        failures.append(run_id)
if failures:
    raise SystemExit(f"Incomplete drag-sensitivity production cases: {failures}")
PY

echo "$(date -Iseconds) drag_sensitivity_production_stage_complete"
