#!/usr/bin/env bash
# Retire the paused screening route only after the contingency passes every gate.
set -euo pipefail

RESCUE_ROOT=${RESCUE_ROOT:-/data1/wangjian/fractional_dem_project/cases/clogging_scan/paper1_rescue_revision}
CURRENT_PID=${CURRENT_PID:?Set CURRENT_PID to the paused outer route PID}
CONTINGENCY_AUDIT=${CONTINGENCY_AUDIT:-$RESCUE_ROOT/bed_extended_physical_contingency_prepared/analysis_results/bed_reequilibration_audit.json}
DECISION=${DECISION:-$RESCUE_ROOT/bed_extended_physical_contingency_prepared/current_route_supersession_decision.json}
POLL_SECONDS=${POLL_SECONDS:-60}
EXPECTED_CURRENT_TOKEN=${EXPECTED_CURRENT_TOKEN:-paper1_rescue_revision}

while [[ ! -s "$CONTINGENCY_AUDIT" ]]; do
  sleep "$POLL_SECONDS"
done

python3 - "$CONTINGENCY_AUDIT" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
if data.get("all_three_beds_passed") is not True or data.get("passed_count") != 3:
    raise SystemExit("Contingency did not pass all three unchanged mechanical gates")
PY

if ! kill -0 "$CURRENT_PID" 2>/dev/null; then
  echo "$(date -Iseconds) current_route_already_exited no_retirement_needed"
  exit 0
fi

current_cmd=$(tr '\0' ' ' <"/proc/$CURRENT_PID/cmdline" 2>/dev/null || true)
current_cwd=$(readlink "/proc/$CURRENT_PID/cwd" 2>/dev/null || true)
if [[ "$current_cmd $current_cwd" != *"$EXPECTED_CURRENT_TOKEN"* ]]; then
  echo "Refusing to retire PID $CURRENT_PID: process ownership could not be verified" >&2
  exit 41
fi

python3 - "$CONTINGENCY_AUDIT" "$DECISION" "$CURRENT_PID" <<'PY'
import datetime, hashlib, json, pathlib, sys
audit = pathlib.Path(sys.argv[1]).resolve()
decision = pathlib.Path(sys.argv[2]).resolve()
payload = {
    "decision": "retire_paused_incremental_screening_route",
    "authorized_only_after_contingency_pass": True,
    "contingency_audit": str(audit),
    "contingency_audit_sha256": hashlib.sha256(audit.read_bytes()).hexdigest(),
    "contingency_all_three_beds_passed": True,
    "superseded_outer_pid": int(sys.argv[3]),
    "scientific_scope": (
        "The paused rapid-compression route is superseded, not retrospectively "
        "declared converged or used as manuscript evidence."
    ),
    "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
decision.parent.mkdir(parents=True, exist_ok=True)
decision.write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY

descendants=()
front=("$CURRENT_PID")
while ((${#front[@]})); do
  next=()
  for parent in "${front[@]}"; do
    while read -r child; do
      [[ -n "$child" ]] || continue
      descendants+=("$child")
      next+=("$child")
    done < <(pgrep -P "$parent" 2>/dev/null || true)
  done
  front=("${next[@]}")
done

# TERM is queued for stopped tasks; CONT lets them process TERM without resuming work.
for pid in "${descendants[@]}" "$CURRENT_PID"; do kill -TERM "$pid" 2>/dev/null || true; done
for pid in "${descendants[@]}" "$CURRENT_PID"; do kill -CONT "$pid" 2>/dev/null || true; done
for _ in {1..20}; do
  kill -0 "$CURRENT_PID" 2>/dev/null || exit 0
  sleep 0.5
done
for pid in "${descendants[@]}" "$CURRENT_PID"; do kill -KILL "$pid" 2>/dev/null || true; done
