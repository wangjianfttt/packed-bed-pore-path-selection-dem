#!/usr/bin/env bash
# Promote only passing, digest-matched stage-2 beds into the formal campaign.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
PAPER_ROOT=${PAPER_ROOT:-$PROJECT_ROOT/papers/paper1_dem_breakthrough/paper1_rescue_revision}
ANALYSIS=${ANALYSIS:-$RESCUE_ROOT/analysis_scripts}
STAGE2_ROOT=${STAGE2_ROOT:-$RESCUE_ROOT/bed_reequilibration_stage2_90gpa}
STAGE2_PID=${STAGE2_PID:-$(cat "$RESCUE_ROOT/bed_reequilibration_stage2_90gpa.pid")}
AUDIT="$STAGE2_ROOT/analysis_results/bed_reequilibration_audit.json"
REPRESENTATIVE_RUN_ID=${REPRESENTATIVE_RUN_ID:-paper1_rescue_open_df0p0225_ug1p5_b401_r401_t0p04}
CAMPAIGN_MAX_JOBS=${CAMPAIGN_MAX_JOBS:-8}
POLL_SECONDS=${POLL_SECONDS:-60}
BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}

while kill -0 "$STAGE2_PID" 2>/dev/null; do
  echo "$(date -Iseconds) waiting_for=bed_stage2 pid=$STAGE2_PID"
  sleep "$POLL_SECONDS"
done

python3 - "$AUDIT" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
strict = {
    "target_step", "terminal_frames_consecutive", "particle_count",
    "rms_speed", "max_speed", "q95_incremental_displacement",
    "max_incremental_displacement", "height_stability", "overlap",
    "packing_fraction", "fatal_absent", "restart_nonempty",
    "data_nonempty", "data_matches_final_dump",
}
if not (
    data.get("all_three_beds_passed") is True
    and data.get("case_count") == 3
    and data.get("passed_count") == 3
    and all(
        case.get("passed") is True
        and set(case.get("checks", {})).issuperset(strict)
        and all(case["checks"].get(name) is True for name in strict)
        and case.get("terminal_six_frame_steps")
        == [9500000, 9600000, 9700000, 9800000, 9900000, 10000000]
        and abs(float(case.get("data_dump_position_tolerance_m", float("nan"))) - 1e-7) <= 1e-15
        and float(case.get("data_dump_max_position_difference_m", float("inf")))
        <= float(case.get("data_dump_position_tolerance_m", float("nan")))
        for case in data.get("cases", [])
    )
):
    raise SystemExit("Stage-2 bed gate failed; formal transport remains locked")
for case in data["cases"]:
    if len(str(case.get("final_data_sha256", ""))) != 64:
        raise SystemExit("Stage-2 bed audit lacks data-file SHA-256 provenance")
print("Stage-2 bed gate passed for all three beds")
PY

stamp=$(date +%Y%m%dT%H%M%S)
archive="$RESCUE_ROOT/superseded_pre_stage2_transport_$stamp"
mkdir -p "$archive"
for path in \
  "$RESCUE_ROOT/analysis_results/bed_realizations_stage2" \
  "$RESCUE_ROOT/analysis_results/delaunay_stage2" \
  "$RESCUE_ROOT/analysis_results/formal_transport_input_audit.csv" \
  "$RESCUE_ROOT/corrected_recovery_gate.json"; do
  [[ -e "$path" ]] && mv "$path" "$archive/$(basename "$path")"
done

BED401_DATA="$STAGE2_ROOT/paper1_bed_b401_reequilibrated_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa.data"
BED401_SHA256=$(sha256sum "$BED401_DATA" | awk '{print $1}')

python3 "$ANALYSIS/analyze_independent_bed_realizations.py" \
  --bed "b401=$STAGE2_ROOT/paper1_bed_b401_reequilibrated_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa.data" \
  --bed "b501=$STAGE2_ROOT/paper1_bed_b501_reequilibrated_stage2_90gpa/paper1_bed_b501_reequilibrated_stage2_90gpa.data" \
  --bed "b601=$STAGE2_ROOT/paper1_bed_b601_reequilibrated_stage2_90gpa/paper1_bed_b601_reequilibrated_stage2_90gpa.data" \
  --out-dir "$RESCUE_ROOT/analysis_results/bed_realizations_stage2" \
  --face-resolution 30

python3 "$ANALYSIS/analyze_delaunay_pore_throats.py" \
  --data "$BED401_DATA" \
  --expected-data-sha256 "$BED401_SHA256" \
  --out-dir "$RESCUE_ROOT/analysis_results/delaunay_stage2" \
  --face-resolution 30

for resolution in 10 15; do
  python3 "$ANALYSIS/analyze_delaunay_pore_throats.py" \
    --data "$BED401_DATA" \
    --expected-data-sha256 "$BED401_SHA256" \
    --out-dir "$RESCUE_ROOT/analysis_results/delaunay_stage2/res${resolution}" \
    --face-resolution "$resolution"
done

python3 "$ANALYSIS/analyze_delaunay_resolution_convergence.py" \
  --result "10=$RESCUE_ROOT/analysis_results/delaunay_stage2/res10" \
  --result "15=$RESCUE_ROOT/analysis_results/delaunay_stage2/res15" \
  --result "30=$RESCUE_ROOT/analysis_results/delaunay_stage2" \
  --out-csv "$RESCUE_ROOT/analysis_results/delaunay_stage2/delaunay_resolution_convergence.csv" \
  --out-json "$RESCUE_ROOT/analysis_results/delaunay_stage2/delaunay_resolution_convergence.json"

if [[ -s "$RESCUE_ROOT/rescue_unique_run_manifest.csv" ]]; then
  python3 - "$PROJECT_ROOT" "$RESCUE_ROOT/rescue_unique_run_manifest.csv" "$archive" <<'PY'
import pathlib, shutil, sys
import pandas as pd
project = pathlib.Path(sys.argv[1])
manifest = pathlib.Path(sys.argv[2])
archive = pathlib.Path(sys.argv[3])
for rel in pd.read_csv(manifest)["case_dir"].dropna().astype(str).unique():
    source = project / rel
    if source.exists():
        shutil.move(str(source), str(archive / source.name))
shutil.copy2(manifest, archive / manifest.name)
PY
fi
for name in finite_re_drag_sensitivity vector_stokes_drag_sensitivity dynamic_bed_sensitivity geometric_clogging_branch; do
  [[ -e "$RESCUE_ROOT/$name" ]] && mv "$RESCUE_ROOT/$name" "$archive/$name"
done

python3 "$ANALYSIS/materialize_rescue_liggghts_cases.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$PAPER_ROOT/results/tables/rescue_case_manifest.csv" \
  --accepted-bed-root "$STAGE2_ROOT" \
  --bed-equilibrium-audit "$AUDIT" \
  --overwrite

python3 "$ANALYSIS/audit_transport_input_matrix.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$RESCUE_ROOT/rescue_unique_run_manifest.csv" \
  --out "$RESCUE_ROOT/analysis_results/formal_transport_input_audit.csv"

case_rel=$(python3 - "$RESCUE_ROOT/rescue_unique_run_manifest.csv" "$REPRESENTATIVE_RUN_ID" <<'PY'
import pandas as pd, sys
frame = pd.read_csv(sys.argv[1])
row = frame[frame["run_id"] == sys.argv[2]]
if len(row) != 1 or row.iloc[0]["status"] != "materialized":
    raise SystemExit("Representative run is not uniquely materialized")
print(row.iloc[0]["case_dir"])
PY
)
case_dir="$PROJECT_ROOT/$case_rel"
(
  exec 9>"$case_dir/.transport_case.lock"
  flock -n 9 || { echo "representative_case_lock_busy=$REPRESENTATIVE_RUN_ID" >&2; exit 75; }
  cd "$case_dir"
  mpirun -np 3 "$BIN" -in in.debris_injection > run_stdout.log 2> run_stderr.log
) &
representative_pid=$!
echo "$representative_pid" > "$case_dir/formal_case.pid"

python3 "$ANALYSIS/monitor_corrected_recovery_gate.py" \
  --case-dir "$case_dir" \
  --run-id "$REPRESENTATIVE_RUN_ID" \
  --queue "$RESCUE_ROOT/run_transport_queue.sh" \
  --pid-file "$case_dir/formal_case.pid" \
  --out "$RESCUE_ROOT/corrected_recovery_gate.json" \
  --expected-bed 10000 --expected-fine 3000 \
  --poll-seconds 60 --max-jobs "$CAMPAIGN_MAX_JOBS" --mpi-np 3 \
  --require-frozen-bed
wait "$representative_pid"

campaign_pid=$(python3 - "$RESCUE_ROOT/corrected_recovery_gate.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
if data.get("verdict") != "passed_campaign_launched":
    raise SystemExit("Representative gate did not launch the formal campaign")
print(data["campaign_pid"])
PY
)
while kill -0 "$campaign_pid" 2>/dev/null; do
  echo "$(date -Iseconds) waiting_for=formal_35_case_queue pid=$campaign_pid"
  sleep 300
done

SKIP_RUN_ID="$REPRESENTATIVE_RUN_ID" CAMPAIGN_MAX_JOBS="$CAMPAIGN_MAX_JOBS" \
  ACCEPTED_BED_ROOT="$STAGE2_ROOT" \
  bash "$ANALYSIS/continue_corrected_campaign_pipeline.sh"
