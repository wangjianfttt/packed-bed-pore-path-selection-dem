#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:?Set ROOT to the remote paper1_rescue_revision directory}
BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}
SOURCE="$ROOT/bed_reequilibration_90gpa"
OUT="$ROOT/bed_reequilibration_stage2_90gpa"

python3 "$ROOT/analysis_scripts/materialize_bed_reequilibration_90gpa.py" \
  --rescue-root "$ROOT" \
  --source-stage-root "$SOURCE" \
  --config "$ROOT/analysis_configs/bed_reequilibration_stage2_90gpa.yaml" \
  --out "$OUT"

pids=()
for case_dir in "$OUT"/paper1_bed_*; do
  (cd "$case_dir" && NP=8 LIGGGHTS_BIN="$BIN" ./run.sh) &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

python3 "$ROOT/analysis_scripts/analyze_bed_reequilibration_90gpa.py" \
  --manifest "$OUT/bed_reequilibration_manifest.csv" \
  --config "$ROOT/analysis_configs/bed_reequilibration_stage2_90gpa.yaml" \
  --out "$OUT/analysis_results"
