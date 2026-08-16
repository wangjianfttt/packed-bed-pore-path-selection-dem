#!/usr/bin/env bash
# Launch physical-friction quasi-static recompaction only after stage-2 fails.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
STAGE2_ROOT="$RESCUE_ROOT/bed_reequilibration_stage2_90gpa"
STAGE2_PID=${STAGE2_PID:-$(cat "$RESCUE_ROOT/bed_reequilibration_stage2_90gpa.pid")}
PROMOTION_PID_FILE="$RESCUE_ROOT/continue_after_bed_stage2.pid"
POLL_SECONDS=${POLL_SECONDS:-60}

while kill -0 "$STAGE2_PID" 2>/dev/null; do sleep "$POLL_SECONDS"; done
audit="$STAGE2_ROOT/analysis_results/bed_reequilibration_audit.json"
if python3 - "$audit" <<'PY'
import json, sys
data=json.load(open(sys.argv[1], encoding="utf-8"))
raise SystemExit(0 if data.get("all_three_beds_passed") is True else 1)
PY
then
  echo "$(date -Iseconds) stage2_passed quasistatic_fallback_not_launched"
  exit 0
fi

if [[ -s "$PROMOTION_PID_FILE" ]]; then
  promotion_pid=$(cat "$PROMOTION_PID_FILE")
  while kill -0 "$promotion_pid" 2>/dev/null; do sleep 5; done
fi

stamp=$(date +%Y%m%dT%H%M%S)
archive="$RESCUE_ROOT/failed_locked_contact_stage2_$stamp"
mv "$STAGE2_ROOT" "$archive"
echo "Stage-2 failed the unchanged mechanical gate; quasi-static physical-friction recompaction was activated." \
  > "$archive/FALLBACK_REASON.txt"

OUT="$STAGE2_ROOT" ROOT="$RESCUE_ROOT" PROJECT_ROOT="$PROJECT_ROOT" \
  bash "$RESCUE_ROOT/analysis_scripts/run_quasistatic_bed_compaction_90gpa.sh"

python3 - "$STAGE2_ROOT/analysis_results/bed_reequilibration_audit.json" <<'PY'
import json, sys
data=json.load(open(sys.argv[1], encoding="utf-8"))
if data.get("all_three_beds_passed") is not True:
    raise SystemExit("Quasi-static fallback also failed the unchanged mechanical gate")
PY

STAGE2_PID=999999999 PROJECT_ROOT="$PROJECT_ROOT" RESCUE_ROOT="$RESCUE_ROOT" \
  bash "$RESCUE_ROOT/analysis_scripts/continue_after_bed_stage2.sh"
