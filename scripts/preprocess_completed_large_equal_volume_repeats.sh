#!/usr/bin/env bash
# Preprocess completed df/dp=0.20 equal-volume trajectories across three beds.
set -euo pipefail

RESCUE_ROOT=${RESCUE_ROOT:-/data1/wangjian/fractional_dem_project/cases/clogging_scan/paper1_rescue_revision}
ANALYSIS=${ANALYSIS:-$RESCUE_ROOT/analysis_scripts}
BRANCH=${BRANCH:-$RESCUE_ROOT/equal_volume_bed_repeats}
OUT=${OUT:-$RESCUE_ROOT/analysis_results/equal_volume_large_bed_variability}

mkdir -p "$OUT"
for seed in 501 601; do
  case_dir="$BRANCH/paper1_equal_volume_df0p2_b${seed}_r${seed}"
  run_id=$(basename "$case_dir")
  bed="$RESCUE_ROOT/bed_reequilibration_stage2_90gpa/paper1_bed_b${seed}_reequilibrated_stage2_90gpa/paper1_bed_b${seed}_reequilibrated_stage2_90gpa.data"
  bed_out="$OUT/b${seed}"
  [[ -s "$case_dir/$run_id.restart" ]] || {
    echo "Final trajectory is not complete: $run_id" >&2
    exit 2
  }
  python3 "$ANALYSIS/analyze_bed_proximity_mechanisms.py" \
    --case "$run_id=$case_dir@8e-9@0.2" --out-dir "$bed_out/bed_proximity"
  python3 "$ANALYSIS/analyze_inlet_geometric_selection.py" \
    --bed-data "$bed" --case "$run_id=$case_dir@0.2" --face-resolution 15 \
    --out-dir "$bed_out/inlet_geometric_selection"
  python3 "$ANALYSIS/analyze_stagewise_penetration.py" \
    --trajectories "$bed_out/bed_proximity/bed_proximity_particles.csv" \
    --routes "$bed_out/inlet_geometric_selection/inlet_geometric_selection_particles.csv" \
    --out-dir "$bed_out/stagewise_penetration"
done

python3 "$ANALYSIS/summarize_single_size_bed_variability.py" \
  --df-over-dp 0.20 \
  --bed "401=$RESCUE_ROOT/analysis_results/equal_solid_volume_size_control/stagewise_penetration/stagewise_penetration_selection.json" \
  --bed "501=$OUT/b501/stagewise_penetration/stagewise_penetration_selection.json" \
  --bed "601=$OUT/b601/stagewise_penetration/stagewise_penetration_selection.json" \
  --out-dir "$OUT"

echo "equal_volume_large_bed_variability_complete"
