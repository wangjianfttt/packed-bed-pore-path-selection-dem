#!/usr/bin/env bash
# Execute the authoritative open-collector validation campaign exactly once.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-$RESCUE_ROOT/published_dispersion_benchmark_open_v5_clearance_corrected}
ANALYSIS_SCRIPTS=${ANALYSIS_SCRIPTS:-$RESCUE_ROOT/analysis_scripts}
LIGGGHTS_BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}
MAX_TRANSPORT_JOBS=${MAX_TRANSPORT_JOBS:-4}
NP_TRANSPORT=${NP_TRANSPORT:-3}
SCOUT_CASE=$BENCHMARK_ROOT/kikuchi2015_disp_b401_n3000_e0p5_cv1p0
SCOUT_DECISION=$BENCHMARK_ROOT/n3000_terminal_collection_decision.json
BOUNDARY_METRICS=$BENCHMARK_ROOT/open_collector_boundary_smoke/open_collector_boundary_metrics.json

exec 7>"$BENCHMARK_ROOT/.open_collector_campaign.lock"
flock 7

[[ ! -e "$BENCHMARK_ROOT/INVALID_CAPTURE_WALL_BRANCH_20260713.json" ]] || {
  echo "Refusing quarantined capture-wall benchmark: $BENCHMARK_ROOT" >&2
  exit 61
}
[[ -s "$BENCHMARK_ROOT/AUTHORITATIVE_PUBLISHED_BENCHMARK.json" ]] || {
  echo "Missing corrected-source benchmark provenance" >&2
  exit 62
}

python3 - "$BOUNDARY_METRICS" "$BENCHMARK_ROOT/benchmark_manifest.csv" <<'PY'
import json
import pathlib
import sys
import pandas as pd

boundary = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if not (
    boundary.get("passed") is True
    and boundary.get("crossing_count") == 1
    and boundary.get("particle_absent_at_final") is True
    and boundary.get("upward_velocity_after_crossing") is False
    and boundary.get("solver_fatal_signature") is False
):
    raise SystemExit("Open-collector solver boundary smoke test has not passed")
manifest = pd.read_csv(sys.argv[2])
if not (
    len(manifest) == 11
    and manifest["collector_mode"].eq("open_lower_boundary").all()
    and manifest["open_collector"].eq(True).all()
    and (manifest["counting_plane_m"] == 0.0).all()
):
    raise SystemExit("Benchmark manifest is not the audited open-collector matrix")
PY

if [[ -s "$BENCHMARK_ROOT/OPEN_COLLECTOR_CAMPAIGN_COMPLETE.json" ]]; then
  python3 "$ANALYSIS_SCRIPTS/validate_published_benchmark_runtime_snapshot.py" \
    --snapshot "$BENCHMARK_ROOT/runtime_windows_current.json" \
    --root "$BENCHMARK_ROOT" --manifest "$BENCHMARK_ROOT/benchmark_manifest.csv" \
    --require-complete --require-idle
  echo "$(date -Iseconds) open_collector_campaign_already_complete"
  exit 0
fi

# A separate scout may already own this lock. Waiting here avoids duplicate trajectories.
exec 8>"$BENCHMARK_ROOT/.n3000_terminal_scout.lock"
flock 8
scout_status=$(python3 - "$SCOUT_DECISION" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
print(json.loads(p.read_text()).get("status", "missing") if p.exists() else "missing")
PY
)
if [[ "$scout_status" != terminal_complete ]]; then
  run_id=$(basename "$SCOUT_CASE")
  if ! [[ -s "$SCOUT_CASE/${run_id}_fine_final.dump" \
      && -s "$SCOUT_CASE/$run_id.restart" ]] \
      || ! grep -q 'Loop time of' "$SCOUT_CASE/run_stdout.log" 2>/dev/null; then
    (cd "$SCOUT_CASE" && env LIGGGHTS_BIN="$LIGGGHTS_BIN" NP="$NP_TRANSPORT" bash run.sh)
  fi
  BENCHMARK_ROOT="$BENCHMARK_ROOT" NOMINAL_CASE="$SCOUT_CASE" NOMINAL_INTENDED=3000 \
    TERMINAL_DECISION="$SCOUT_DECISION" SCOUT_ONLY=1 NP_NOMINAL="$NP_TRANSPORT" \
    LIGGGHTS_BIN="$LIGGGHTS_BIN" \
    bash "$ANALYSIS_SCRIPTS/run_published_benchmark_terminal_collection.sh"
fi

python3 - "$SCOUT_DECISION" <<'PY'
import json, pathlib, sys
data = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if data.get("status") != "terminal_complete":
    raise SystemExit("The n=3000 terminal scout did not satisfy the preregistered gate")
PY

BENCHMARK_ROOT="$BENCHMARK_ROOT" MAIN_DEPENDENCY_PID=999999999 \
  LIGGGHTS_BIN="$LIGGGHTS_BIN" NP_TRANSPORT="$NP_TRANSPORT" \
  MAX_TRANSPORT_JOBS="$MAX_TRANSPORT_JOBS" \
  bash "$ANALYSIS_SCRIPTS/continue_published_benchmark_after_rescue.sh"

BENCHMARK_ROOT="$BENCHMARK_ROOT" POLL_SECONDS=1 \
  bash "$ANALYSIS_SCRIPTS/watch_published_benchmark_feed_matrix.sh"
cp "$BENCHMARK_ROOT/formal_feed_matrix_audit/cases/kikuchi2015_disp_b401_n3000_e0p5_cv1p0.json" \
  "$BENCHMARK_ROOT/analysis_results/n3000_formal_feed_realization.json"

BENCHMARK_ROOT="$BENCHMARK_ROOT" MAX_JOBS="$MAX_TRANSPORT_JOBS" \
  BENCHMARK_MANIFEST="$BENCHMARK_ROOT/benchmark_manifest.csv" \
  NOMINAL_CASE="$BENCHMARK_ROOT/kikuchi2015_disp_b401_n60000_e0p5_cv1p0" \
  NOMINAL_INTENDED=60000 \
  NP_NOMINAL="$NP_TRANSPORT" NP_MATCHED="$NP_TRANSPORT" \
  LIGGGHTS_BIN="$LIGGGHTS_BIN" \
  bash "$ANALYSIS_SCRIPTS/run_published_benchmark_terminal_collection.sh"

python3 - "$BENCHMARK_ROOT" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
payload = {
    "schema_version": 1,
    "status": "complete",
    "collector_mode": "open_lower_boundary",
    "formal_case_count": 11,
    "terminal_collection_audited": True,
    "source_feed_matrix_audited": True,
    "boundary_smoke_passed": True,
}
(root / "OPEN_COLLECTOR_CAMPAIGN_COMPLETE.json").write_text(
    json.dumps(payload, indent=2), encoding="utf-8"
)
PY
echo "$(date -Iseconds) open_collector_published_benchmark_campaign_complete"
