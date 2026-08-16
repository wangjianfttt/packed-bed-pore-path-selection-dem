#!/usr/bin/env bash
# Reach terminal collection in the nominal case, then match every case's window.
set -euo pipefail

BENCHMARK_ROOT=${BENCHMARK_ROOT:?Set BENCHMARK_ROOT}
ANALYSIS=$BENCHMARK_ROOT/analysis_scripts
NOMINAL=${NOMINAL_CASE:-$BENCHMARK_ROOT/kikuchi2015_disp_b401_n6000_e0p5_cv1p0_dynamicbed}
NOMINAL_INTENDED=${NOMINAL_INTENDED:-6000}
DECISION=${TERMINAL_DECISION:-$BENCHMARK_ROOT/terminal_collection_decision.json}
MANIFEST=${BENCHMARK_MANIFEST:-$BENCHMARK_ROOT/benchmark_manifest.csv}
PREDECLARED_MAXIMUM_POST_FEED_S=3.0
PLANNER=$ANALYSIS/plan_published_benchmark_terminal_extension.py
START_ITERATION=${START_ITERATION:-1}
RUN_LOCK=$BENCHMARK_ROOT/.published_benchmark_terminal_collection.lock
RUN_COMPLETE=$BENCHMARK_ROOT/PUBLISHED_BENCHMARK_TERMINAL_COLLECTION_COMPLETE.json

# Both outage recovery and route-selection watchers can reach this runner. The
# first caller performs the calculation; a concurrent caller waits and then
# reuses the completed result instead of launching duplicate MPI jobs.
exec 7>"$RUN_LOCK"
flock 7
if [[ -s "$RUN_COMPLETE" ]]; then
  python3 - "$RUN_COMPLETE" <<'PY'
import json
import sys

data = json.load(open(sys.argv[1], encoding="utf-8"))
if data.get("status") != "complete":
    raise SystemExit("Terminal collection marker is not complete")
PY
  echo "$(date -Iseconds) published_benchmark_terminal_collection_reused"
  exit 0
fi

grep -Fq "maximum_post_feed_s: float = ${PREDECLARED_MAXIMUM_POST_FEED_S}," \
  "$PLANNER" || {
  echo "Terminal planner no longer uses the predeclared ${PREDECLARED_MAXIMUM_POST_FEED_S} s cap" >&2
  exit 54
}

for iteration in $(seq "$START_ITERATION" 12); do
  python3 "$PLANNER" \
    --case-dir "$NOMINAL" --intended "$NOMINAL_INTENDED" \
    --analyzer "$ANALYSIS/analyze_published_dispersion_benchmark.py" \
    --extension-builder "$ANALYSIS/materialize_published_benchmark_extension.py" \
    --iteration "$iteration" --out "$DECISION"
  status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$DECISION")
  [[ "$status" == terminal_complete ]] && break
  [[ "$status" == terminal_cap_reached ]] && break
  launcher=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["launcher"])' "$DECISION")
  env LIGGGHTS_BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04} \
    NP=${NP_NOMINAL:-3} bash "$launcher"
done

status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$DECISION")
[[ "$status" == terminal_complete || "$status" == terminal_cap_reached ]] || {
  echo "Nominal terminal state was not reached" >&2
  exit 51
}
target_post_feed=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["post_feed_observation_time_s"])' "$DECISION")
comparison_mode=formal
[[ "$status" == terminal_cap_reached ]] && comparison_mode=bounded

ROUTE_MANIFEST=$BENCHMARK_ROOT/terminal_${comparison_mode}_manifest.csv
python3 "$ANALYSIS/select_published_benchmark_terminal_manifest.py" \
  --manifest "$MANIFEST" --comparison-mode "$comparison_mode" \
  --out "$ROUTE_MANIFEST"

if [[ ${SCOUT_ONLY:-0} == 1 ]]; then
  echo "$(date -Iseconds) published_benchmark_terminal_scout_complete case=$NOMINAL status=$status"
  exit 0
fi

PLAN=$BENCHMARK_ROOT/terminal_matched_window_plan.csv
python3 "$ANALYSIS/plan_published_benchmark_postfeed_extensions.py" \
  --manifest "$ROUTE_MANIFEST" \
  --analyzer "$ANALYSIS/analyze_published_dispersion_benchmark.py" \
  --extension-builder "$ANALYSIS/materialize_published_benchmark_extension.py" \
  --minimum-post-feed "$target_post_feed" --safety-steps 100000 --out "$PLAN"

mapfile -t LAUNCHERS < <(python3 - "$PLAN" <<'PY'
import pandas as pd
import sys
frame = pd.read_csv(sys.argv[1]).fillna("")
for value in frame.loc[frame["status"] == "extension_required", "launcher"]:
    print(value)
PY
)
for launcher in "${LAUNCHERS[@]}"; do
  while (( $(jobs -rp | wc -l) >= ${MAX_JOBS:-10} )); do wait -n; done
  env LIGGGHTS_BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04} \
    NP=${NP_MATCHED:-3} bash "$launcher" &
done
wait

python3 "$ANALYSIS/analyze_published_dispersion_benchmark.py" \
  --manifest "$ROUTE_MANIFEST" \
  --experiment "$BENCHMARK_ROOT/kikuchi2015_digitized_profile.csv" \
  --published-calculation "$BENCHMARK_ROOT/kikuchi2015_digitized_calculation_profile.csv" \
  --comparison-mode "$comparison_mode" \
  --required-postfeed-s "$target_post_feed" \
  --out "$BENCHMARK_ROOT/analysis_results"

FROZEN_ID=kikuchi2015_disp_b401_n3000_e0p5_cv1p0
DYNAMIC_ID=kikuchi2015_disp_b401_n3000_e0p5_cv1p0_dynamicbed
if python3 - "$ROUTE_MANIFEST" "$FROZEN_ID" "$DYNAMIC_ID" <<'PY'
import pandas as pd
import sys
frame = pd.read_csv(sys.argv[1])
available = set(frame["run_id"].astype(str))
raise SystemExit(0 if {sys.argv[2], sys.argv[3]}.issubset(available) else 1)
PY
then
  INSERTION_FINAL_STEP=$(python3 - "$BENCHMARK_ROOT/analysis_results/published_dispersion_validation_metrics.csv" "$FROZEN_ID" <<'PY'
import pandas as pd
import sys
frame = pd.read_csv(sys.argv[1])
row = frame.loc[frame["run_id"] == sys.argv[2]]
if len(row) != 1:
    raise SystemExit("Matched frozen-bed metric row is unavailable")
print(int(row.iloc[0]["insertion_final_step"]))
PY
  )
  BED_TOP=$(python3 - "$ROUTE_MANIFEST" "$FROZEN_ID" <<'PY'
import pandas as pd
import sys
frame = pd.read_csv(sys.argv[1])
row = frame.loc[frame["run_id"] == sys.argv[2]]
if len(row) != 1:
    raise SystemExit("Matched frozen-bed manifest row is unavailable")
record = row.iloc[0]
print(float(record["feed_z_min_m"] - record["feed_clearance_above_realized_bed_m"]))
PY
  )
  BED_PARTICLE_DIAMETER=$(python3 - "$BENCHMARK_ROOT/published_dispersion_benchmark_calibrated.yaml" <<'PY'
import sys
import yaml
with open(sys.argv[1], encoding="utf-8") as stream:
    print(float(yaml.safe_load(stream)["particles"]["bed_diameter_m"]))
PY
  )
  python3 "$ANALYSIS/analyze_dynamic_frozen_transient_dispersion.py" \
    --frozen-dir "$BENCHMARK_ROOT/$FROZEN_ID" \
    --dynamic-dir "$BENCHMARK_ROOT/$DYNAMIC_ID" \
    --frozen-run-id "$FROZEN_ID" \
    --dynamic-run-id "$DYNAMIC_ID" \
    --insertion-final-step "$INSERTION_FINAL_STEP" \
    --dt 1e-8 --bed-top "$BED_TOP" --bed-particle-diameter "$BED_PARTICLE_DIAMETER" \
    --deep-plane 0.08 \
    --out "$BENCHMARK_ROOT/analysis_results/dynamic_frozen_transient_n3000"
fi

set +e
python3 "$ANALYSIS/audit_published_benchmark_runtime_windows.py" \
  --root "$BENCHMARK_ROOT" \
  --manifest "$ROUTE_MANIFEST" \
  --required-postfeed-s "$target_post_feed" \
  --out-json "$BENCHMARK_ROOT/runtime_windows_current.json" \
  --out-csv "$BENCHMARK_ROOT/runtime_windows_current.csv" >/dev/null
runtime_status=$?
set -e
[[ $runtime_status -eq 0 ]] || {
  echo "Matched terminal windows failed runtime audit: status=$runtime_status" >&2
  exit 52
}
python3 "$ANALYSIS/validate_published_benchmark_runtime_snapshot.py" \
  --snapshot "$BENCHMARK_ROOT/runtime_windows_current.json" \
  --root "$BENCHMARK_ROOT" \
  --manifest "$ROUTE_MANIFEST" \
  --require-complete --require-idle >/dev/null

python3 - "$RUN_COMPLETE" "$DECISION" "$ROUTE_MANIFEST" "$comparison_mode" <<'PY'
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

out, decision, manifest = map(Path, sys.argv[1:4])
payload = {
    "schema_version": 1,
    "status": "complete",
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "comparison_mode": sys.argv[4],
    "terminal_decision": str(decision),
    "terminal_decision_sha256": hashlib.sha256(decision.read_bytes()).hexdigest(),
    "route_manifest": str(manifest),
    "route_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
}
temporary = out.with_suffix(out.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
temporary.replace(out)
PY
echo "$(date -Iseconds) published_benchmark_terminal_collection_complete"
