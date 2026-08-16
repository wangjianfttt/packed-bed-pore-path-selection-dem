#!/usr/bin/env bash
# Extend completed benchmark cases to a common realized post-feed window.
set -euo pipefail

BENCHMARK_ROOT=${BENCHMARK_ROOT:?Set BENCHMARK_ROOT}
ANALYSIS=$BENCHMARK_ROOT/analysis_scripts
PLAN=$BENCHMARK_ROOT/postfeed_extension_plan.csv
MAX_JOBS=${MAX_JOBS:-11}

python3 "$ANALYSIS/plan_published_benchmark_postfeed_extensions.py" \
  --manifest "$BENCHMARK_ROOT/benchmark_manifest.csv" \
  --analyzer "$ANALYSIS/analyze_published_dispersion_benchmark.py" \
  --extension-builder "$ANALYSIS/materialize_published_benchmark_extension.py" \
  --minimum-post-feed 0.8 --safety-steps 100000 --out "$PLAN"

mapfile -t LAUNCHERS < <(python3 - "$PLAN" <<'PY'
import pandas as pd
import sys
frame = pd.read_csv(sys.argv[1]).fillna("")
for value in frame.loc[frame["status"] == "extension_required", "launcher"]:
    print(value)
PY
)

echo "$(date -Iseconds) postfeed_extensions=${#LAUNCHERS[@]}"
for launcher in "${LAUNCHERS[@]}"; do
  while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do wait -n; done
  env LIGGGHTS_BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04} \
    NP=${NP:-3} bash "$launcher" &
done
wait

python3 "$ANALYSIS/analyze_published_dispersion_benchmark.py" \
  --manifest "$BENCHMARK_ROOT/benchmark_manifest.csv" \
  --experiment "$BENCHMARK_ROOT/kikuchi2015_digitized_profile.csv" \
  --published-calculation "$BENCHMARK_ROOT/kikuchi2015_digitized_calculation_profile.csv" \
  --out "$BENCHMARK_ROOT/analysis_results_postfeed_0p8"

echo "$(date -Iseconds) published_benchmark_postfeed_extensions_complete"
