#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:?Set ROOT to the remote paper1_rescue_revision directory}
BENCH="$ROOT/published_dispersion_benchmark"
CAL="$BENCH/${CAL_NAME:-feed_rate_calibration}"
BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}
CONFIG=${CAL_CONFIG:-$ROOT/analysis_configs/published_benchmark_feed_calibration.yaml}

python3 "$ROOT/analysis_scripts/materialize_published_benchmark_feed_calibration.py" \
  --source-dir "$BENCH/kikuchi2015_disp_b401_n3000_e0p5_cv1p0" \
  --config "$CONFIG" \
  --out "$CAL"

pids=()
for case_dir in "$CAL"/kikuchi2015_feedcal_m*; do
  (
    cd "$case_dir"
    NP=3 LIGGGHTS_BIN="$BIN" ./run.sh
  ) &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

python3 "$ROOT/analysis_scripts/analyze_published_benchmark_feed_calibration.py" \
  --root "$CAL" \
  --manifest "$CAL/feed_calibration_manifest.csv" \
  --config "$CONFIG" \
  --out "$CAL/analysis_results"
