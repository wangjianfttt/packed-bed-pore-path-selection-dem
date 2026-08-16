#!/usr/bin/env bash
# Run and audit the SHA-traced, unsoftened extended physical contingency.
set -euo pipefail

RESCUE_ROOT=${RESCUE_ROOT:-/data1/wangjian/fractional_dem_project/cases/clogging_scan/paper1_rescue_revision}
OUT=${OUT:-$RESCUE_ROOT/bed_extended_physical_contingency_prepared}
CONFIG=${CONFIG:-$RESCUE_ROOT/configs/bed_extended_physical_relaxation_90gpa.yaml}
ANALYSIS=${ANALYSIS:-$RESCUE_ROOT/analysis_scripts}
BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}
NP=${NP:-8}
CURRENT_ROUTE_PID=${CURRENT_ROUTE_PID:-}
CURRENT_ROUTE_AUDIT=${CURRENT_ROUTE_AUDIT:-$RESCUE_ROOT/bed_reequilibration_stage2_90gpa/analysis_results/bed_reequilibration_audit.json}
POLL_SECONDS=${POLL_SECONDS:-60}

pids=()
for case_dir in "$OUT"/paper1_bed_*_extended_physical_90gpa; do
  [[ -d "$case_dir" ]] || { echo "Missing contingency case directories" >&2; exit 31; }
  (cd "$case_dir" && NP="$NP" LIGGGHTS_BIN="$BIN" ./run.sh) &
  pids+=("$!")
done
[[ ${#pids[@]} -eq 3 ]] || { echo "Expected three contingency cases" >&2; exit 32; }
for pid in "${pids[@]}"; do wait "$pid"; done

python3 "$ANALYSIS/analyze_bed_reequilibration_90gpa.py" \
  --manifest "$OUT/bed_extended_physical_manifest.csv" \
  --config "$CONFIG" \
  --out "$OUT/analysis_results"

python3 - "$OUT/analysis_results/bed_reequilibration_audit.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
if data.get("all_three_beds_passed") is not True:
    raise SystemExit("Extended physical contingency failed the unchanged mechanical gate")
print("Extended physical contingency passed for all three beds")
PY

if [[ -n "$CURRENT_ROUTE_PID" ]]; then
  while kill -0 "$CURRENT_ROUTE_PID" 2>/dev/null; do
    echo "$(date -Iseconds) contingency_passed waiting_for=current_route pid=$CURRENT_ROUTE_PID"
    sleep "$POLL_SECONDS"
  done
  if python3 - "$CURRENT_ROUTE_AUDIT" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
raise SystemExit(0 if data.get("all_three_beds_passed") is True else 1)
PY
  then
    echo "$(date -Iseconds) current_route_passed contingency_promotion_cancelled"
    exit 0
  fi
fi

CANONICAL_ROOT="$RESCUE_ROOT/bed_reequilibration_stage2_90gpa"
python3 "$ANALYSIS/promote_extended_physical_beds.py" \
  --source-root "$OUT" \
  --canonical-root "$CANONICAL_ROOT" \
  --archive-parent "$RESCUE_ROOT"

STAGE2_PID=999999999 STAGE2_ROOT="$CANONICAL_ROOT" \
  RESCUE_ROOT="$RESCUE_ROOT" \
  bash "$ANALYSIS/continue_after_bed_stage2.sh"
