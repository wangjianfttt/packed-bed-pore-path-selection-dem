#!/usr/bin/env bash
# Launch the 35-case gas-swept campaign only after real-bed open-outlet preflight.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
ANALYSIS=${ANALYSIS:-$RESCUE_ROOT/analysis_scripts}
REPRESENTATIVE_RUN_ID=${REPRESENTATIVE_RUN_ID:-paper1_rescue_open_df0p0225_ug1p5_b401_r401_t0p04}
CAMPAIGN_MAX_JOBS=${CAMPAIGN_MAX_JOBS:-8}
BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}
PREFLIGHT=$RESCUE_ROOT/gas_swept_open_outlet_packed_bed_preflight

exec 8>"$RESCUE_ROOT/.true_open_formal_campaign.lock"
flock -n 8 || { echo "true_open_formal_campaign_lock_busy" >&2; exit 75; }

python3 - "$PREFLIGHT/packed_bed_preflight_gate.json" \
  "$PREFLIGHT/analysis_results/cases/packed_bed_open_outlet_preflight/audit.json" \
  "$RESCUE_ROOT/analysis_results/formal_transport_input_audit.csv" <<'PY'
import csv, json, sys
gate=json.load(open(sys.argv[1], encoding="utf-8"))
audit=json.load(open(sys.argv[2], encoding="utf-8"))
rows=list(csv.DictReader(open(sys.argv[3], encoding="utf-8")))
if not (
    gate.get("passed") is True
    and gate.get("verdict") == "passed_audit_only"
    and gate.get("particle_accounting_mode") == "open_outlet_saved_domain_reconciliation"
    and gate.get("all_sampled_atom_conservation") is True
    and gate.get("runtime_timestep_safety") is True
    and gate.get("dangerous_neighbor_builds_passed") is True
    and gate.get("frozen_bed_immutable") is True
    and int(gate.get("frozen_bed_particle_count", -1)) == 10000
    and audit.get("status") == "complete"
    and int(audit.get("inserted_count_final", -1)) == 10
    and audit.get("open_collector_particle_accounting_passed") is True
    and audit.get("unique_xhigh_removal_verified") is True
    and audit.get("thermo_atom_conservation_passed") is True
):
    raise SystemExit("Packed-bed open-outlet preflight did not pass")
if len(rows) != 35 or any(
    row.get("case_input_audit_passed", "").lower() != "true"
    or row.get("removal_direction_uniquely_xhigh", "").lower() != "true"
    for row in rows
):
    raise SystemExit("Formal true-open input audit is not 35/35")
print("true_open_preflight_and_input_matrix_passed")
PY

case_rel=$(python3 - "$RESCUE_ROOT/rescue_unique_run_manifest.csv" "$REPRESENTATIVE_RUN_ID" <<'PY'
import csv, sys
rows=[row for row in csv.DictReader(open(sys.argv[1], encoding="utf-8")) if row["run_id"] == sys.argv[2]]
if len(rows) != 1 or rows[0].get("status") != "materialized":
    raise SystemExit("Representative is not uniquely materialized")
print(rows[0]["case_dir"])
PY
)
case_dir=$PROJECT_ROOT/$case_rel

python3 - "$case_dir/in.debris_injection" <<'PY'
import re, sys
text=open(sys.argv[1], encoding="utf-8").read()
checks={
    "no_downstream_wall": not re.search(r"(?m)^fix wall_x1 ", text),
    "one_lost_ignore": text.count("thermo_modify lost ignore norm no") == 1,
    "no_lost_error": "thermo_modify lost error norm no" not in text,
    "five_limited_walls": len(re.findall(r"(?m)^fix wall_.* limitForce on$", text)) == 5,
    "exact_final_dumps": len(re.findall(r"(?m)^write_dump all custom .*_(?:all|type2)_\d+\.dump ", text)) == 2,
}
if not all(checks.values()):
    raise SystemExit(f"Representative open-boundary contract failed: {checks}")
PY

(
  exec 9>"$case_dir/.transport_case.lock"
  flock -n 9 || { echo "representative_case_lock_busy=$REPRESENTATIVE_RUN_ID" >&2; exit 75; }
  cd "$case_dir"
  solver_input=in.debris_injection
  if python3 "$ANALYSIS/select_transport_checkpoint.py" \
    --case-dir "$PWD" --run-id "$REPRESENTATIVE_RUN_ID" \
    --out-input "$PWD/in.checkpoint_continuation" \
    --out-audit "$PWD/checkpoint_selection_audit.json"; then
    solver_input=in.checkpoint_continuation
    python3 "$ANALYSIS/quarantine_transport_outputs_after_checkpoint.py" \
      --case-dir "$PWD" --run-id "$REPRESENTATIVE_RUN_ID" \
      --selection-audit "$PWD/checkpoint_selection_audit.json" \
      --out "$PWD/checkpoint_output_quarantine_audit.json"
    mpirun -np 3 "$BIN" -in "$solver_input" >> run_stdout.log 2>> run_stderr.log
  else
    selector_status=$?
    if [[ "$selector_status" -eq 2 ]]; then
      echo "checkpoint_rejected_incomplete_insertion=$REPRESENTATIVE_RUN_ID" >&2
      exit 2
    fi
    mpirun -np 3 "$BIN" -in "$solver_input" > run_stdout.log 2> run_stderr.log
  fi
) &
representative_pid=$!
echo "$representative_pid" > "$case_dir/formal_case.pid"

python3 "$ANALYSIS/monitor_corrected_recovery_gate.py" \
  --case-dir "$case_dir" --run-id "$REPRESENTATIVE_RUN_ID" \
  --queue "$RESCUE_ROOT/run_transport_queue.sh" \
  --pid-file "$case_dir/formal_case.pid" \
  --out "$RESCUE_ROOT/corrected_recovery_gate.json" \
  --expected-bed 10000 --expected-fine 3000 --poll-seconds 60 \
  --max-jobs "$CAMPAIGN_MAX_JOBS" --mpi-np 3 --require-frozen-bed
wait "$representative_pid"

campaign_pid=$(python3 - "$RESCUE_ROOT/corrected_recovery_gate.json" <<'PY'
import json, sys
data=json.load(open(sys.argv[1], encoding="utf-8"))
if data.get("verdict") != "passed_campaign_launched":
    raise SystemExit("Representative gate did not release the remaining matrix")
print(data["campaign_pid"])
PY
)
while kill -0 "$campaign_pid" 2>/dev/null; do
  echo "$(date -Iseconds) waiting_for=true_open_34_case_queue pid=$campaign_pid"
  sleep 300
done

SKIP_RUN_ID="$REPRESENTATIVE_RUN_ID" CAMPAIGN_MAX_JOBS="$CAMPAIGN_MAX_JOBS" \
  ACCEPTED_BED_ROOT="$RESCUE_ROOT/bed_reequilibration_stage2_90gpa" \
  bash "$ANALYSIS/continue_corrected_campaign_pipeline.sh"
