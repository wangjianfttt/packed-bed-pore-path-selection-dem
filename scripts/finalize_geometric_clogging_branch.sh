#!/usr/bin/env bash
# Wait for the independent loading queue, then audit and analyze numerical CT evidence.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
ANALYSIS=${ANALYSIS:-$RESCUE_ROOT/analysis_scripts}
BRANCH=${BRANCH:-$RESCUE_ROOT/geometric_clogging_corrected_branch}
BRANCH_INCLUDE=${BRANCH_INCLUDE:-$(basename "$BRANCH")}
BED_DATA=${BED_DATA:-$RESCUE_ROOT/bed_reequilibration_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa.data}
OUT=${OUT:-$RESCUE_ROOT/analysis_results/geometric_clogging}

exec 9>"$BRANCH/.geometric_clogging_finalizer.lock"
flock -n 9 || { echo "geometric_clogging_finalizer_lock_busy" >&2; exit 75; }

while [[ -s "$BRANCH/queue.pid" ]]; do
  queue_pid=$(cat "$BRANCH/queue.pid")
  if ! kill -0 "$queue_pid" 2>/dev/null; then
    break
  fi
  command=$(tr '\0' ' ' < "/proc/$queue_pid/cmdline" 2>/dev/null || true)
  if [[ "$command" != *"run_geometric_clogging_queue.sh"* \
      && "$command" != *"recover_paper1_after_power_interruption.sh"* ]]; then
    echo "queue_pid_identity_mismatch pid=$queue_pid command=$command" >&2
    exit 76
  fi
  sleep 60
done

mkdir -p "$OUT"
python3 "$ANALYSIS/audit_open_sensitivity_input_matrix.py" \
  --rescue-root "$RESCUE_ROOT" \
  --include "$BRANCH_INCLUDE" \
  --out "$RESCUE_ROOT/analysis_results/geometric_clogging_input_audit.csv"
python3 "$ANALYSIS/audit_sensitivity_runtime_matrix.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$BRANCH/geometric_clogging_manifest.csv" \
  --monitor "$ANALYSIS/monitor_corrected_recovery_gate.py" \
  --require-frozen \
  --fine-count-column debris_total_number \
  --expected-case-count 5 \
  --out "$OUT/geometric_clogging_runtime_audit.csv"
python3 "$ANALYSIS/audit_sensitivity_runtime_matrix.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$RESCUE_ROOT/configs/equal_solid_volume_runtime_manifest.csv" \
  --monitor "$ANALYSIS/monitor_corrected_recovery_gate.py" \
  --require-frozen \
  --fine-count-column debris_total_number \
  --expected-case-count 1 \
  --out "$OUT/equal_solid_volume_runtime_audit.csv"

python3 "$ANALYSIS/analyze_geometric_clogging_branch.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$BRANCH/geometric_clogging_manifest.csv" \
  --bed-data "$BED_DATA" \
  --out-dir "$OUT" \
  --no-plot

python3 "$ANALYSIS/analyze_loading_entry_saturation.py" \
  --low-case "$BRANCH/paper1_clogging_df0p2_ug0p5_n3000" \
  --high-case "$BRANCH/paper1_clogging_df0p2_ug0p5_n10000" \
  --low-intended-count 3000 \
  --high-intended-count 10000 \
  --dt 8e-9 \
  --out-dir "$RESCUE_ROOT/analysis_results/loading_entry_saturation"

python3 "$ANALYSIS/analyze_ct_resolution_convergence.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$BRANCH/geometric_clogging_manifest.csv" \
  --bed-data "$BED_DATA" \
  --out "$OUT/ct_resolution_convergence.csv" \
  --no-plot

# Explore topology only after both 30,000-particle trajectories are terminal.
# These outputs remain diagnostic unless their clean-to-loaded differences are
# resolved across all three physical voxel sizes.
TOPOLOGY_OUT="$OUT/high_loading_topology_resolution"
run_high_loading_topology() {
  local case_name=$1
  local final_step=$2
  local case_label=$3
  local output_name=$4
  local expected_particles=$5
  local case_out="$TOPOLOGY_OUT/$output_name"
  local fine_dump="$BRANCH/$case_name/${case_name}_type2_${final_step}.dump"
  local transport_audit="$OUT/cases/$case_name/audit.json"
  [[ -s "$fine_dump" ]] || {
    echo "terminal topology dump missing: $fine_dump" >&2
    exit 77
  }
  mkdir -p "$case_out"
  python3 "$ANALYSIS/analyze_ct_topology_resolution.py" \
    --bed-data "$BED_DATA" \
    --fine-dump "$fine_dump" \
    --transport-audit "$transport_audit" \
    --expected-timestep "$final_step" \
    --expected-injected-particles "$expected_particles" \
    --case-label "$case_label" \
    --voxel-sizes-um 100 50 25 \
    --out "$case_out" > "$case_out/run.log"
  python3 "$ANALYSIS/analyze_ct_grid_phase_sensitivity.py" \
    --bed-data "$BED_DATA" \
    --fine-dump "$fine_dump" \
    --transport-audit "$transport_audit" \
    --expected-timestep "$final_step" \
    --expected-injected-particles "$expected_particles" \
    --case-label "$case_label" \
    --voxel-size-um 50 \
    --reference-json "$case_out/ct_topology_resolution.json" \
    --out "$case_out" > "$case_out/grid_phase.log"
}

# The two terminal topology reconstructions read the same immutable bed but
# write disjoint case directories.  Run them together so the 25 um stages do
# not leave the workstation idle after the DEM solvers have finished.
topology_pids=()
run_high_loading_topology \
  paper1_clogging_df0p1_ug0p5_n30000 25125000 b401_df0p1_n30000 df0p1_n30000 30000 &
topology_pids+=("$!")
run_high_loading_topology \
  paper1_clogging_df0p2_ug0p5_n30000 12562500 b401_df0p2_n30000 df0p2_n30000 30000 &
topology_pids+=("$!")
topology_status=0
for topology_pid in "${topology_pids[@]}"; do
  wait "$topology_pid" || topology_status=1
done
(( topology_status == 0 )) || {
  echo "one or more high-loading topology reconstructions failed" >&2
  exit 78
}

# Generate the final eight-panel resolution figure once, before the geometric
# completion record freezes its hashes.  Downstream interpretation validates
# this source binding and must not rewrite these files.
python3 "$ANALYSIS/analyze_ct_resolution_convergence.py" \
  --existing-table "$OUT/ct_resolution_convergence.csv" \
  --topology-csv "$TOPOLOGY_OUT/df0p1_n30000/ct_topology_resolution.csv" \
  --topology-csv "$TOPOLOGY_OUT/df0p2_n30000/ct_topology_resolution.csv" \
  --out "$OUT/ct_resolution_convergence.csv" \
  --no-plot

TIME_OUT="$RESCUE_ROOT/analysis_results/geometric_clogging_time_evolution"
mkdir -p "$TIME_OUT"
run_ct_time_evolution() {
  local case_name=$1
  local dt=$2
  local final_step=$3
  local output_name=$4
  python3 "$ANALYSIS/analyze_ct_time_evolution.py" \
    --case-dir "$BRANCH/$case_name" \
    --bed-data "$BED_DATA" \
    --dt "$dt" \
    --final-step "$final_step" \
    --snapshots 6 \
    --out "$TIME_OUT/$output_name"
}

# Each time series reads one immutable trajectory and writes one unique output
# directory.  Five-way concurrency reduces the measured sequential wall time
# while remaining small relative to the 251 GiB workstation memory.
time_evolution_pids=()
run_ct_time_evolution paper1_clogging_df0p1_ug0p5_n3000 \
  4e-9 15125000 df0p1_n3000 &
time_evolution_pids+=("$!")
run_ct_time_evolution paper1_clogging_df0p1_ug0p5_n30000 \
  4e-9 25125000 df0p1_n30000 &
time_evolution_pids+=("$!")
run_ct_time_evolution paper1_clogging_df0p2_ug0p5_n3000 \
  8e-9 7562500 df0p2_n3000 &
time_evolution_pids+=("$!")
run_ct_time_evolution paper1_clogging_df0p2_ug0p5_n10000 \
  8e-9 10062500 df0p2_n10000 &
time_evolution_pids+=("$!")
run_ct_time_evolution paper1_clogging_df0p2_ug0p5_n30000 \
  8e-9 12562500 df0p2_n30000 &
time_evolution_pids+=("$!")
time_evolution_status=0
for time_evolution_pid in "${time_evolution_pids[@]}"; do
  wait "$time_evolution_pid" || time_evolution_status=1
done
(( time_evolution_status == 0 )) || {
  echo "one or more terminal CT time-evolution analyses failed" >&2
  exit 79
}

python3 "$ANALYSIS/analyze_screening_clogging_pathway.py" \
  --manifest "$RESCUE_ROOT/configs/ct_pathway_terminal_manifest.csv" \
  --project-root "$RESCUE_ROOT" \
  --bed-particle-count 10000 \
  --out "$RESCUE_ROOT/analysis_results/screening_clogging_pathway" \
  --no-plot

python3 - \
  "$OUT" \
  "$RESCUE_ROOT/analysis_results/loading_entry_saturation" \
  "$TIME_OUT" \
  "$RESCUE_ROOT/analysis_results/screening_clogging_pathway" \
  "$OUT/geometric_clogging_postprocess_complete.json" <<'PY'
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

out, loading, time_root, pathway, completion = map(Path, sys.argv[1:])
required = [
    out.parent / "geometric_clogging_input_audit.csv",
    out / "geometric_clogging_runtime_audit.csv",
    out / "equal_solid_volume_runtime_audit.csv",
    out / "geometric_clogging_results.csv",
    out / "geometric_clogging_axial_profiles.csv",
    out / "geometric_clogging_ct_metadata.json",
    out / "breakthrough_clogging_observable_separation.json",
    out / "ct_resolution_convergence.csv",
    out / "ct_resolution_convergence.json",
    out / "high_loading_topology_resolution" / "df0p1_n30000" / "ct_topology_resolution.csv",
    out / "high_loading_topology_resolution" / "df0p1_n30000" / "ct_topology_resolution.json",
    out / "high_loading_topology_resolution" / "df0p2_n30000" / "ct_topology_resolution.csv",
    out / "high_loading_topology_resolution" / "df0p2_n30000" / "ct_topology_resolution.json",
    out / "high_loading_topology_resolution" / "df0p1_n30000" / "ct_grid_phase_sensitivity.csv",
    out / "high_loading_topology_resolution" / "df0p1_n30000" / "ct_grid_phase_sensitivity.json",
    out / "high_loading_topology_resolution" / "df0p2_n30000" / "ct_grid_phase_sensitivity.csv",
    out / "high_loading_topology_resolution" / "df0p2_n30000" / "ct_grid_phase_sensitivity.json",
    loading / "loading_entry_saturation_time_series.csv",
    loading / "loading_entry_saturation_summary.json",
    pathway / "screening_clogging_pathway.csv",
    pathway / "screening_clogging_pathway_summary.json",
]
time_expected_steps = {
    "df0p1_n3000": 15125000,
    "df0p1_n30000": 25125000,
    "df0p2_n3000": 7562500,
    "df0p2_n10000": 10062500,
    "df0p2_n30000": 12562500,
}
for name in time_expected_steps:
    required.extend(
        [
            time_root / name / "ct_time_evolution.csv",
            time_root / name / "ct_time_evolution_summary.json",
        ]
    )
missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
if missing:
    raise FileNotFoundError(f"Geometric-clogging postprocessing lacks outputs: {missing}")
p4_cloud_provenance = out / "p4_cloud_continuation_provenance.json"
p4_source = "workstation_native"
if p4_cloud_provenance.is_file():
    provenance = json.loads(p4_cloud_provenance.read_text(encoding="utf-8"))
    valid_cloud_provenance = (
        provenance.get("status")
        == "complete_cloud_assembled_trajectory_runtime_verified"
        and provenance.get("runtime_reaudit_required") is False
        and int(provenance.get("easycloud_job_id", 0)) > 0
        and int(provenance.get("checkpoint_step", -1)) == 20_000_000
        and int(provenance.get("target_step", -1)) == 25_125_000
        and int(provenance.get("all_frame_count", -1)) == 102
        and int(provenance.get("type2_frame_count", -1)) == 102
        and provenance.get("cloud_type2_count_nonincreasing") is True
        and isinstance(provenance.get("formal_case_gate_sha256"), str)
        and len(provenance["formal_case_gate_sha256"]) == 64
    )
    if not valid_cloud_provenance:
        raise ValueError("P4 cloud continuation provenance is incomplete")
    required.append(p4_cloud_provenance)
    p4_source = "easycloud_checkpoint_continuation"
for name, expected_step in time_expected_steps.items():
    summary_path = time_root / name / "ct_time_evolution_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    latest = summary.get("latest", {})
    temporal = summary.get("temporal_response", {})
    required_temporal = {
        "loaded_snapshot_count",
        "all_loaded_masks_reach_outlet",
        "direct_occupation_share_range",
        "newly_isolated_share_range",
        "monotonic_non_decreasing",
        "latest_relative_increment",
    }
    if summary.get("status") != "complete_trajectory":
        raise ValueError(f"Nonterminal CT time series in {summary_path}")
    if int(summary.get("snapshot_count", 0)) != 6:
        raise ValueError(f"CT time series does not contain six states: {summary_path}")
    if int(latest.get("timestep", -1)) < expected_step:
        raise ValueError(
            f"CT time series ends before step {expected_step}: {summary_path}"
        )
    missing_temporal = required_temporal.difference(temporal)
    if missing_temporal:
        raise ValueError(
            f"CT temporal response lacks fields {sorted(missing_temporal)}: {summary_path}"
        )
payload = {
    "schema_version": 1,
    "status": "complete",
    "completion_scope": "terminal_numerical_evidence_only",
    "formal_figure_backend": "R_only_local_after_sync",
    "p4_df0p1_trajectory_source": p4_source,
    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    "artifact_count": len(required),
    "artifacts": {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in required
    },
}
completion.parent.mkdir(parents=True, exist_ok=True)
temporary = completion.with_suffix(completion.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
temporary.replace(completion)
PY

echo "$(date -Iseconds) geometric_clogging_audit_and_ct_complete"
