#!/usr/bin/env bash
set -euo pipefail
ROOT=${ROOT:?Set ROOT to the remote rescue directory}
BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}
OUT="$ROOT/bed_reequilibration_90gpa"
CFG="$ROOT/analysis_configs/bed_reequilibration_90gpa.yaml"
python3 "$ROOT/analysis_scripts/materialize_bed_reequilibration_90gpa.py" --rescue-root "$ROOT" --config "$CFG" --out "$OUT"
pids=()
for d in "$OUT"/paper1_bed_b*_reequilibrated_90gpa; do (cd "$d" && NP=8 LIGGGHTS_BIN="$BIN" ./run.sh) & pids+=("$!"); done
for p in "${pids[@]}"; do wait "$p"; done
python3 "$ROOT/analysis_scripts/analyze_bed_reequilibration_90gpa.py" --manifest "$OUT/bed_reequilibration_manifest.csv" --config "$CFG" --out "$OUT/analysis_results"
