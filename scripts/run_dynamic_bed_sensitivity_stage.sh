#!/usr/bin/env bash
# Run the three predeclared gas-swept dynamic-bed trajectories.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
PAPER_ROOT=${PAPER_ROOT:-$PROJECT_ROOT/papers/paper1_dem_breakthrough/paper1_rescue_revision}
BRANCH=$RESCUE_ROOT/dynamic_bed_sensitivity
LIGGGHTS_BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}

exec 8>"$RESCUE_ROOT/.dynamic_bed_sensitivity.lock"
flock -n 8 || { echo "dynamic_bed_sensitivity_stage_lock_busy" >&2; exit 75; }
echo "$$" > "$BRANCH/stage.pid"

python3 "$RESCUE_ROOT/analysis_scripts/audit_dynamic_bed_inputs.py" \
  --project-root "$PROJECT_ROOT" --rescue-root "$RESCUE_ROOT" \
  --config "$PAPER_ROOT/configs/dynamic_bed_sensitivity.yaml" \
  --manifest "$BRANCH/dynamic_bed_manifest.csv" \
  --out "$RESCUE_ROOT/analysis_results/dynamic_bed_input_audit.csv"
python3 "$RESCUE_ROOT/analysis_scripts/audit_open_sensitivity_input_matrix.py" \
  --rescue-root "$RESCUE_ROOT" \
  --include dynamic_bed_sensitivity \
  --out "$RESCUE_ROOT/analysis_results/open_dynamic_bed_input_audit.csv"

mapfile -t LAUNCHERS < <(python3 - "$PROJECT_ROOT" "$BRANCH/dynamic_bed_manifest.csv" <<'PY'
import pandas as pd
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
for value in pd.read_csv(sys.argv[2])["case_dir"]:
    print(root / value / "run.sh")
PY
)

for launcher in "${LAUNCHERS[@]}"; do
  (
    case_dir=$(dirname "$launcher")
    run_id=$(basename "$case_dir")
    if [[ -e "$case_dir/$run_id.restart" || -e "$case_dir/run_stdout.log" || -e "$case_dir/run_stderr.log" ]]; then
      echo "incomplete_dynamic_case_requires_audited_recovery run_id=$run_id" >&2
      exit 77
    fi
    env LIGGGHTS_BIN="$LIGGGHTS_BIN" NP=${NP:-3} bash "$launcher"
  ) &
done
wait
python3 "$RESCUE_ROOT/analysis_scripts/audit_sensitivity_runtime_matrix.py" \
  --project-root "$PROJECT_ROOT" --manifest "$BRANCH/dynamic_bed_manifest.csv" \
  --monitor "$RESCUE_ROOT/analysis_scripts/monitor_corrected_recovery_gate.py" \
  --out "$BRANCH/analysis_results/comparison/sensitivity_runtime_audit.csv"
echo "$(date -Iseconds) dynamic_bed_sensitivity_stage_complete"
