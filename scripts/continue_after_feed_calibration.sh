#!/usr/bin/env bash
# Rebuild and run the published benchmark only from a passing feed calibration.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-$RESCUE_ROOT/published_dispersion_benchmark}
ANALYSIS=${ANALYSIS:-$RESCUE_ROOT/analysis_scripts}
BENCH_ANALYSIS=${BENCHMARK_ANALYSIS:-$BENCHMARK_ROOT/analysis_scripts}
CAL_ROOT=${CAL_ROOT:-$BENCHMARK_ROOT/feed_rate_calibration_v3}
CAL_PID=${CAL_PID:-$(cat "$BENCHMARK_ROOT/feed_rate_calibration_v3_watcher.pid")}
CAPACITY_DEPENDENCY_PID=${CAPACITY_DEPENDENCY_PID:-}
BASE_CONFIG=${BASE_CONFIG:-$RESCUE_ROOT/analysis_configs/published_dispersion_benchmark.yaml}
FORMAL_CONFIG="$BENCHMARK_ROOT/published_dispersion_benchmark_calibrated.yaml"
POLL_SECONDS=${POLL_SECONDS:-60}

dependencies=("$CAL_PID")
[[ -n "$CAPACITY_DEPENDENCY_PID" ]] && dependencies+=("$CAPACITY_DEPENDENCY_PID")
for dependency in "${dependencies[@]}"; do
  while kill -0 "$dependency" 2>/dev/null; do
    echo "$(date -Iseconds) waiting_for=benchmark_calibration_or_capacity pid=$dependency"
    sleep "$POLL_SECONDS"
  done
done

python3 "$ANALYSIS/apply_published_benchmark_feed_calibration.py" \
  --base-config "$BASE_CONFIG" \
  --audit "$CAL_ROOT/analysis_results/feed_rate_calibration_audit.json" \
  --table "$CAL_ROOT/analysis_results/feed_rate_calibration.csv" \
  --out "$FORMAL_CONFIG"

stamp=$(date +%Y%m%dT%H%M%S)
archive="$BENCHMARK_ROOT/superseded_unmatched_feed_diagnostics_$stamp"
mkdir -p "$archive"
for path in "$BENCHMARK_ROOT"/kikuchi2015_disp_*; do
  [[ -e "$path" ]] && mv "$path" "$archive/$(basename "$path")"
done
for name in analysis_results analysis_results_initial_window analysis_results_postfeed_0p8 analysis_results_terminal; do
  [[ -e "$BENCHMARK_ROOT/$name" ]] && mv "$BENCHMARK_ROOT/$name" "$archive/$name"
done
[[ -s "$BENCHMARK_ROOT/benchmark_manifest.csv" ]] \
  && cp "$BENCHMARK_ROOT/benchmark_manifest.csv" "$archive/benchmark_manifest.csv"

python3 "$ANALYSIS/materialize_published_dispersion_benchmark.py" \
  --config "$FORMAL_CONFIG" \
  --out "$BENCHMARK_ROOT"

MAIN_DEPENDENCY_PID=999999999 MAX_TRANSPORT_JOBS=8 NP_TRANSPORT=3 \
  bash "$BENCH_ANALYSIS/continue_published_benchmark_after_rescue.sh"

BENCHMARK_ROOT="$BENCHMARK_ROOT" MAX_JOBS=8 \
  bash "$BENCH_ANALYSIS/run_published_benchmark_postfeed_extensions.sh"
BENCHMARK_ROOT="$BENCHMARK_ROOT" MAX_JOBS=8 \
  bash "$BENCH_ANALYSIS/run_published_benchmark_terminal_collection.sh"

echo "$(date -Iseconds) calibrated_published_benchmark_complete"
