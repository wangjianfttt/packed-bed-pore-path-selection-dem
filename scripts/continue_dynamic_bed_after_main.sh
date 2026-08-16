#!/usr/bin/env bash
# Reuse or run dynamic-bed cases, then compare them with completed frozen cases.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
PAPER_ROOT=${PAPER_ROOT:-$PROJECT_ROOT/papers/paper1_dem_breakthrough/paper1_rescue_revision}
BRANCH=$RESCUE_ROOT/dynamic_bed_sensitivity
LIGGGHTS_BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}

exec 8>"$RESCUE_ROOT/.dynamic_bed_sensitivity.lock"
flock 8

python3 "$RESCUE_ROOT/analysis_scripts/audit_dynamic_bed_inputs.py" \
  --project-root "$PROJECT_ROOT" --rescue-root "$RESCUE_ROOT" \
  --config "$PAPER_ROOT/configs/dynamic_bed_sensitivity.yaml" \
  --manifest "$BRANCH/dynamic_bed_manifest.csv" \
  --out "$RESCUE_ROOT/analysis_results/dynamic_bed_input_audit.csv"
python3 "$RESCUE_ROOT/analysis_scripts/audit_open_sensitivity_input_matrix.py" \
  --rescue-root "$RESCUE_ROOT" \
  --include dynamic_bed_sensitivity \
  --out "$RESCUE_ROOT/analysis_results/open_dynamic_bed_input_audit.csv"

mapfile -t CASE_DIRS < <(python3 - "$PROJECT_ROOT" "$BRANCH/dynamic_bed_manifest.csv" <<'PY'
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
  env LIGGGHTS_BIN="$LIGGGHTS_BIN" NP=${NP:-3} bash "$case_dir/run.sh" &
done
wait

python3 "$RESCUE_ROOT/analysis_scripts/audit_sensitivity_runtime_matrix.py" \
  --project-root "$PROJECT_ROOT" --manifest "$BRANCH/dynamic_bed_manifest.csv" \
  --monitor "$RESCUE_ROOT/analysis_scripts/monitor_corrected_recovery_gate.py" \
  --out "$BRANCH/analysis_results/comparison/sensitivity_runtime_audit.csv"

python3 "$RESCUE_ROOT/analysis_scripts/analyze_open_outlet_transport.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$BRANCH/dynamic_bed_manifest.csv" \
  --out-dir "$BRANCH/analysis_results" \
  --outlet 0.045 --dt 5e-10 --n-bins 45

python3 "$RESCUE_ROOT/analysis_scripts/compare_dynamic_bed_sensitivity.py" \
  --manifest "$BRANCH/dynamic_bed_manifest.csv" \
  --frozen-analysis "$RESCUE_ROOT/analysis_results" \
  --dynamic-analysis "$BRANCH/analysis_results" \
  --project-root "$PROJECT_ROOT" --time 0.04 \
  --out "$BRANCH/analysis_results/comparison"

echo "$(date -Iseconds) dynamic_bed_sensitivity_complete"
