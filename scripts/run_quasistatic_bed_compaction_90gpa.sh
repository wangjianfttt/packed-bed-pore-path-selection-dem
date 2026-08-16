#!/usr/bin/env bash
# Fallback only: launch after the current stage-2 mechanical gate fails.
set -euo pipefail

ROOT=${ROOT:?Set ROOT to the remote paper1_rescue_revision directory}
PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}
OUT=${OUT:-$ROOT/bed_quasistatic_compaction_90gpa_candidate}

python3 "$ROOT/analysis_scripts/materialize_quasistatic_bed_compaction_90gpa.py" \
  --source "401=$PROJECT_ROOT/cases/bed_compaction_li4sio4_1mm_10k_axial_cuboid/li4sio4_1mm_10k_axial_cuboid_vib_compacted.restart" \
  --source "501=$ROOT/paper1_rescue_bed_b501/paper1_rescue_bed_b501.restart" \
  --source "601=$ROOT/paper1_rescue_bed_b601/paper1_rescue_bed_b601.restart" \
  --config "$ROOT/analysis_configs/bed_quasistatic_compaction_90gpa.yaml" \
  --out "$OUT"

pids=()
for case_dir in "$OUT"/paper1_bed_*; do
  (cd "$case_dir" && NP=8 LIGGGHTS_BIN="$BIN" ./run.sh) &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

python3 "$ROOT/analysis_scripts/analyze_bed_reequilibration_90gpa.py" \
  --manifest "$OUT/bed_reequilibration_manifest.csv" \
  --config "$ROOT/analysis_configs/bed_quasistatic_compaction_90gpa.yaml" \
  --out "$OUT/analysis_results"
