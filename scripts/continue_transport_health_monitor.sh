#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
PAPER_ROOT=${PAPER_ROOT:-$PROJECT_ROOT/papers/paper1_dem_breakthrough/paper1_rescue_revision}
QUEUE_PID=${QUEUE_PID:?Set QUEUE_PID to the active transport queue PID}
POLL_SECONDS=${POLL_SECONDS:-1800}
SNAPSHOT="$RESCUE_ROOT/transport_health_snapshot.json"
LOG="$RESCUE_ROOT/transport_health_monitor.log"

while kill -0 "$QUEUE_PID" 2>/dev/null; do
  if ! python3 "$PAPER_ROOT/scripts/audit_remote_transport_health.py" \
    --project-root "$PROJECT_ROOT" \
    --manifest "$RESCUE_ROOT/rescue_unique_run_manifest.csv" \
    --previous "$SNAPSHOT" --out "$SNAPSHOT" --stall-hours 6 --strict >> "$LOG" 2>&1; then
    date -Iseconds > "$RESCUE_ROOT/TRANSPORT_HEALTH_ALERT"
  fi
  sleep "$POLL_SECONDS"
done

python3 "$PAPER_ROOT/scripts/audit_remote_transport_health.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$RESCUE_ROOT/rescue_unique_run_manifest.csv" \
  --previous "$SNAPSHOT" --out "$SNAPSHOT" --stall-hours 6 --strict >> "$LOG" 2>&1 || true
