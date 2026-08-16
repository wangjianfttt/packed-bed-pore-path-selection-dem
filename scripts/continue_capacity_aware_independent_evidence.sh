#!/usr/bin/env bash
# Use capacity released by completed short-window transport runs for evidence
# branches that do not depend on the final 35-run BTC synthesis.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
PAPER_ROOT=${PAPER_ROOT:-$PROJECT_ROOT/papers/paper1_dem_breakthrough/paper1_rescue_revision}
BED_DATA=${BED_DATA:-$RESCUE_ROOT/bed_reequilibration_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa.data}
MAIN_CONTINUATION_PID=${MAIN_CONTINUATION_PID:?Set MAIN_CONTINUATION_PID to the active main continuation PID.}
MAX_ACTIVE_MAIN_JOBS=${MAX_ACTIVE_MAIN_JOBS:-5}
POLL_SECONDS=${POLL_SECONDS:-600}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-$RESCUE_ROOT/published_dispersion_benchmark_open_v5_clearance_corrected}

timestamp() { date -Iseconds; }

active_main_jobs() {
  pgrep -fc 'mpirun .*in\.debris_injection' || true
}

while :; do
  active=$(active_main_jobs)
  echo "$(timestamp) active_main_transport_jobs=$active capacity_threshold=$MAX_ACTIVE_MAIN_JOBS"
  if (( active <= MAX_ACTIVE_MAIN_JOBS )); then
    break
  fi
  sleep "$POLL_SECONDS"
done

BRANCH="$RESCUE_ROOT/geometric_clogging_branch"
if [[ ! -s "$RESCUE_ROOT/analysis_results/geometric_clogging/geometric_clogging_results.csv" ]]; then
  echo "$(timestamp) starting=geometric_clogging_branch"
  (cd "$BRANCH" && MAX_JOBS=4 bash run_geometric_clogging_queue.sh) > "$BRANCH/queue.log" 2>&1
  python3 "$RESCUE_ROOT/analysis_scripts/analyze_geometric_clogging_branch.py" \
    --project-root "$PROJECT_ROOT" \
    --manifest "$BRANCH/geometric_clogging_manifest.csv" \
    --bed-data "$BED_DATA" \
    --out-dir "$RESCUE_ROOT/analysis_results/geometric_clogging"
  echo "$(timestamp) completed=geometric_clogging_branch"
else
  echo "$(timestamp) skipped=geometric_clogging_branch reason=audited_output_exists"
fi

CT_OUT="$RESCUE_ROOT/analysis_results/geometric_clogging/ct_resolution_convergence.csv"
if [[ ! -s "$CT_OUT" ]]; then
  echo "$(timestamp) starting=ct_resolution_convergence"
  python3 "$RESCUE_ROOT/analysis_scripts/analyze_ct_resolution_convergence.py" \
    --project-root "$PROJECT_ROOT" \
    --manifest "$BRANCH/geometric_clogging_manifest.csv" \
    --bed-data "$BED_DATA" \
    --out "$CT_OUT"
  echo "$(timestamp) completed=ct_resolution_convergence"
else
  echo "$(timestamp) skipped=ct_resolution_convergence reason=audited_output_exists"
fi

python3 "$RESCUE_ROOT/analysis_scripts/analyze_geometry_transport_interplay.py" \
  --accessibility "$RESCUE_ROOT/analysis_results/delaunay_stage2/delaunay_size_accessibility.csv" \
  --ct-results "$RESCUE_ROOT/analysis_results/geometric_clogging/geometric_clogging_results.csv" \
  --out-dir "$RESCUE_ROOT/analysis_results/geometry_transport_interplay"
python3 "$RESCUE_ROOT/analysis_scripts/analyze_entry_dynamics.py" \
  --case "paper1_clogging_df0p1_ug0p5_n3000=$BRANCH/paper1_clogging_df0p1_ug0p5_n3000@4e-9" \
  --case "paper1_clogging_df0p2_ug0p5_n3000=$BRANCH/paper1_clogging_df0p2_ug0p5_n3000@8e-9" \
  --entry-window-end 0.02 \
  --entry-window-end 0.04 \
  --out-dir "$RESCUE_ROOT/analysis_results/entry_dynamics_equal_count"
python3 "$RESCUE_ROOT/analysis_scripts/analyze_loading_entry_saturation.py" \
  --low-case "$BRANCH/paper1_clogging_df0p2_ug0p5_n3000" \
  --high-case "$BRANCH/paper1_clogging_df0p2_ug0p5_n10000" \
  --low-intended-count 3000 \
  --high-intended-count 10000 \
  --dt 8e-9 \
  --out-dir "$RESCUE_ROOT/analysis_results/loading_entry_saturation"
python3 "$RESCUE_ROOT/analysis_scripts/analyze_bed_proximity_mechanisms.py" \
  --case "paper1_clogging_df0p1_ug0p5_n3000=$BRANCH/paper1_clogging_df0p1_ug0p5_n3000@4e-9@0.1" \
  --case "paper1_clogging_df0p2_ug0p5_n3000=$BRANCH/paper1_clogging_df0p2_ug0p5_n3000@8e-9@0.2" \
  --out-dir "$RESCUE_ROOT/analysis_results/bed_proximity_equal_count"
python3 "$RESCUE_ROOT/analysis_scripts/analyze_inlet_geometric_selection.py" \
  --bed-data "$BED_DATA" \
  --case "paper1_clogging_df0p1_ug0p5_n3000=$BRANCH/paper1_clogging_df0p1_ug0p5_n3000@0.1" \
  --case "paper1_clogging_df0p2_ug0p5_n3000=$BRANCH/paper1_clogging_df0p2_ug0p5_n3000@0.2" \
  --face-resolution 15 \
  --out-dir "$RESCUE_ROOT/analysis_results/inlet_geometric_selection_equal_count"
python3 "$RESCUE_ROOT/analysis_scripts/analyze_stagewise_penetration.py" \
  --trajectories "$RESCUE_ROOT/analysis_results/bed_proximity_equal_count/bed_proximity_particles.csv" \
  --routes "$RESCUE_ROOT/analysis_results/inlet_geometric_selection_equal_count/inlet_geometric_selection_particles.csv" \
  --out-dir "$RESCUE_ROOT/analysis_results/stagewise_penetration_equal_count"

BENCHMARK_OUT="$BENCHMARK_ROOT/analysis_results/published_dispersion_validation_audit.json"
if [[ ! -s "$BENCHMARK_OUT" ]]; then
  echo "$(timestamp) starting=published_dispersion_benchmark"
  BENCHMARK_ROOT="$BENCHMARK_ROOT" \
    bash "$RESCUE_ROOT/analysis_scripts/run_open_collector_published_benchmark_campaign.sh"
  echo "$(timestamp) completed=published_dispersion_benchmark"
else
  echo "$(timestamp) skipped=published_dispersion_benchmark reason=audited_output_exists"
fi

while kill -0 "$MAIN_CONTINUATION_PID" 2>/dev/null; do
  echo "$(timestamp) waiting_for=main_open_outlet_and_packing_repeats pid=$MAIN_CONTINUATION_PID"
  sleep "$POLL_SECONDS"
done

MAIN_RESULTS="$RESCUE_ROOT/analysis_results/rescue_open_transport_results.csv"
python3 - "$MAIN_RESULTS" <<'PY'
import pandas as pd
import sys

frame = pd.read_csv(sys.argv[1])
complete = int((frame["status"] == "complete").sum())
if complete != 35:
    raise SystemExit(f"Main rescue gate failed before finite-Re branch: {complete}/35 complete runs")
print("Main rescue gate passed before finite-Re branch: 35/35 complete runs")
PY

FINITE_OUT="$RESCUE_ROOT/finite_re_drag_sensitivity/analysis_results/comparison/finite_re_drag_paired_differences.csv"
if [[ ! -s "$FINITE_OUT" ]]; then
  echo "$(timestamp) starting=finite_re_drag_sensitivity"
  MAIN_DEPENDENCY_PID=999999999 \
    bash "$RESCUE_ROOT/finite_re_drag_sensitivity/analysis_scripts/continue_finite_re_drag_after_rescue.sh"
  echo "$(timestamp) completed=finite_re_drag_sensitivity"
else
  echo "$(timestamp) skipped=finite_re_drag_sensitivity reason=audited_output_exists"
fi

VECTOR_OUT="$RESCUE_ROOT/vector_stokes_drag_sensitivity/analysis_results/comparison/vector_stokes_drag_paired_differences.csv"
if [[ ! -s "$VECTOR_OUT" ]]; then
  echo "$(timestamp) starting=vector_stokes_drag_sensitivity"
  MAIN_DEPENDENCY_PID=999999999 \
    bash "$RESCUE_ROOT/vector_stokes_drag_sensitivity/analysis_scripts/continue_vector_stokes_drag_after_rescue.sh"
  echo "$(timestamp) completed=vector_stokes_drag_sensitivity"
else
  echo "$(timestamp) skipped=vector_stokes_drag_sensitivity reason=audited_output_exists"
fi

DYNAMIC_OUT="$RESCUE_ROOT/dynamic_bed_sensitivity/analysis_results/comparison/dynamic_bed_paired_differences.csv"
DYNAMIC_MOTION="$RESCUE_ROOT/dynamic_bed_sensitivity/analysis_results/comparison/dynamic_bed_motion.csv"
if [[ ! -s "$DYNAMIC_OUT" || ! -s "$DYNAMIC_MOTION" ]]; then
  echo "$(timestamp) starting=dynamic_bed_sensitivity"
  NP=3 bash "$RESCUE_ROOT/analysis_scripts/continue_dynamic_bed_after_main.sh"
  echo "$(timestamp) completed=dynamic_bed_sensitivity"
else
  echo "$(timestamp) skipped=dynamic_bed_sensitivity reason=audited_output_exists"
fi

echo "$(timestamp) capacity_aware_independent_evidence_complete"
echo "$(timestamp) final_manuscript_assembly=delegated_to_watch_remote_evidence_assembly.sh"
