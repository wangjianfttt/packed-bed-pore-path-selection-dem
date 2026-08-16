#!/usr/bin/env bash
# Execute and audit every Paper 1 evidence branch after the recovery gate.
set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-/data1/wangjian/fractional_dem_project}
RESCUE_ROOT=${RESCUE_ROOT:-$PROJECT_ROOT/cases/clogging_scan/paper1_rescue_revision}
PAPER_ROOT=${PAPER_ROOT:-$PROJECT_ROOT/papers/paper1_dem_breakthrough/paper1_rescue_revision}
ANALYSIS_SCRIPTS=${ANALYSIS_SCRIPTS:-$RESCUE_ROOT/analysis_scripts}
BENCHMARK_ROOT=${BENCHMARK_ROOT:-$RESCUE_ROOT/published_dispersion_benchmark_open_v5_clearance_corrected}
ACCEPTED_BED_ROOT=${ACCEPTED_BED_ROOT:-$RESCUE_ROOT/bed_reequilibration_stage2_90gpa}
BED_DATA=$ACCEPTED_BED_ROOT/paper1_bed_b401_reequilibrated_stage2_90gpa/paper1_bed_b401_reequilibrated_stage2_90gpa.data
BED_AUDIT=$ACCEPTED_BED_ROOT/analysis_results/bed_reequilibration_audit.json
CAMPAIGN_MAX_JOBS=${CAMPAIGN_MAX_JOBS:-16}

exec 7>"$RESCUE_ROOT/.corrected_campaign_pipeline.lock"
if ! flock -n 7; then
  echo "corrected_campaign_pipeline_lock_busy" >&2
  exit 75
fi

timestamp() { date -Iseconds; }

python3 - "$BED_AUDIT" "$BED_DATA" <<'PY'
import hashlib, json, pathlib, sys
audit_path = pathlib.Path(sys.argv[1]).resolve()
bed_path = pathlib.Path(sys.argv[2]).resolve()
audit = json.loads(audit_path.read_text(encoding="utf-8"))
records = [
    item for item in audit.get("cases", [])
    if item.get("run_id") == "paper1_bed_b401_reequilibrated_stage2_90gpa"
]
if not (
    audit.get("all_three_beds_passed") is True
    and audit.get("case_count") == 3
    and audit.get("passed_count") == 3
    and len(records) == 1
    and records[0].get("passed") is True
):
    raise SystemExit("Accepted-bed audit does not certify the canonical b401 source")
record = records[0]
if pathlib.Path(record["final_data_path"]).resolve() != bed_path:
    raise SystemExit("Canonical b401 path differs from the accepted-bed audit")
digest = hashlib.sha256(bed_path.read_bytes()).hexdigest()
if digest != record.get("final_data_sha256"):
    raise SystemExit("Canonical b401 SHA-256 differs from the accepted-bed audit")
print(f"Accepted b401 provenance passed: {digest}")
PY

echo "$(timestamp) starting=corrected_35_run_campaign"
MAX_JOBS=$CAMPAIGN_MAX_JOBS bash "$RESCUE_ROOT/run_transport_queue.sh"

echo "$(timestamp) starting=formal_case_gate_matrix_audit"
python3 "$ANALYSIS_SCRIPTS/audit_formal_case_gates.py" \
  --rescue-root "$RESCUE_ROOT" \
  --manifest "$RESCUE_ROOT/rescue_unique_run_manifest.csv" \
  --representative-run-id "${SKIP_RUN_ID:-paper1_rescue_open_df0p0225_ug1p5_b401_r401_t0p04}" \
  --representative-gate "$RESCUE_ROOT/corrected_recovery_gate.json" \
  --out-dir "$RESCUE_ROOT/analysis_results/formal_case_gates"

echo "$(timestamp) starting=frozen_bed_immutability_matrix_audit"
python3 "$ANALYSIS_SCRIPTS/audit_frozen_bed_matrix.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$RESCUE_ROOT/rescue_unique_run_manifest.csv" \
  --out-dir "$RESCUE_ROOT/analysis_results/frozen_bed_immutability"

echo "$(timestamp) starting=strict_open_outlet_analysis"
python3 "$ANALYSIS_SCRIPTS/analyze_open_outlet_transport.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$RESCUE_ROOT/rescue_unique_run_manifest.csv" \
  --input-audit "$RESCUE_ROOT/analysis_results/formal_transport_input_audit.csv" \
  --out-dir "$RESCUE_ROOT/analysis_results" \
  --outlet 0.045 --dt 5e-10 --n-bins 45

python3 - "$RESCUE_ROOT/analysis_results/rescue_open_transport_results.csv" <<'PY'
import pandas as pd
import sys

frame = pd.read_csv(sys.argv[1])
complete = frame[frame["status"] == "complete"]
if len(complete) != 35:
    raise SystemExit(f"Strict main gate failed: {len(complete)}/35 complete")
if "inserted_count_final" not in complete or not complete["inserted_count_final"].eq(3000).all():
    raise SystemExit("Strict main gate failed: final type-2 count is not 3000 in every case")
if "first_observed_beyond_outlet_count" not in complete or not complete["first_observed_beyond_outlet_count"].eq(0).all():
    raise SystemExit("Strict main gate failed: unresolved pre-observation outlet crossing")
if "thermo_atom_conservation_passed" not in complete or not complete["thermo_atom_conservation_passed"].eq(True).all():
    raise SystemExit("Strict main gate failed: thermo/insertion atom reconciliation")
print("Strict main gate passed: 35/35 complete and count-conserving")
PY

python3 "$ANALYSIS_SCRIPTS/synthesize_open_outlet_evidence.py" \
  --results "$RESCUE_ROOT/analysis_results/rescue_open_transport_results.csv" \
  --analysis-root "$RESCUE_ROOT/analysis_results" \
  --out-dir "$RESCUE_ROOT/analysis_results/open_outlet_evidence"

echo "$(timestamp) starting=geometric_clogging_branch"
(
  exec 8>"$RESCUE_ROOT/geometric_clogging_branch/.geometric_clogging_queue.lock"
  flock 8
  python3 "$ANALYSIS_SCRIPTS/materialize_geometric_clogging_branch.py" \
    --project-root "$PROJECT_ROOT" \
    --bed-data "$BED_DATA"
  python3 "$ANALYSIS_SCRIPTS/audit_open_sensitivity_input_matrix.py" \
    --rescue-root "$RESCUE_ROOT" \
    --include geometric_clogging_branch \
    --out "$RESCUE_ROOT/analysis_results/geometric_clogging_input_audit.csv"
  cd "$RESCUE_ROOT/geometric_clogging_branch"
  GEOMETRIC_QUEUE_LOCK_HELD=1 MAX_JOBS=4 bash run_geometric_clogging_queue.sh
)
python3 "$ANALYSIS_SCRIPTS/audit_sensitivity_runtime_matrix.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$RESCUE_ROOT/geometric_clogging_branch/geometric_clogging_manifest.csv" \
  --monitor "$ANALYSIS_SCRIPTS/monitor_corrected_recovery_gate.py" \
  --require-frozen \
  --fine-count-column debris_total_number \
  --expected-case-count 5 \
  --out "$RESCUE_ROOT/analysis_results/geometric_clogging/geometric_clogging_runtime_audit.csv"
python3 "$ANALYSIS_SCRIPTS/analyze_geometric_clogging_branch.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$RESCUE_ROOT/geometric_clogging_branch/geometric_clogging_manifest.csv" \
  --bed-data "$BED_DATA" \
  --out-dir "$RESCUE_ROOT/analysis_results/geometric_clogging"
python3 "$ANALYSIS_SCRIPTS/analyze_loading_entry_saturation.py" \
  --low-case "$RESCUE_ROOT/geometric_clogging_branch/paper1_clogging_df0p2_ug0p5_n3000" \
  --high-case "$RESCUE_ROOT/geometric_clogging_branch/paper1_clogging_df0p2_ug0p5_n10000" \
  --low-intended-count 3000 \
  --high-intended-count 10000 \
  --dt 8e-9 \
  --out-dir "$RESCUE_ROOT/analysis_results/loading_entry_saturation"
python3 "$ANALYSIS_SCRIPTS/analyze_ct_resolution_convergence.py" \
  --project-root "$PROJECT_ROOT" \
  --manifest "$RESCUE_ROOT/geometric_clogging_branch/geometric_clogging_manifest.csv" \
  --bed-data "$BED_DATA" \
  --out "$RESCUE_ROOT/analysis_results/geometric_clogging/ct_resolution_convergence.csv"
python3 "$ANALYSIS_SCRIPTS/analyze_geometry_transport_interplay.py" \
  --accessibility "$RESCUE_ROOT/analysis_results/delaunay_stage2/delaunay_size_accessibility.csv" \
  --ct-results "$RESCUE_ROOT/analysis_results/geometric_clogging/geometric_clogging_results.csv" \
  --out-dir "$RESCUE_ROOT/analysis_results/geometry_transport_interplay"
python3 "$ANALYSIS_SCRIPTS/analyze_entry_dynamics.py" \
  --case "paper1_clogging_df0p1_ug0p5_n3000=$RESCUE_ROOT/geometric_clogging_branch/paper1_clogging_df0p1_ug0p5_n3000@4e-9" \
  --case "paper1_clogging_df0p2_ug0p5_n3000=$RESCUE_ROOT/geometric_clogging_branch/paper1_clogging_df0p2_ug0p5_n3000@8e-9" \
  --entry-window-end 0.02 \
  --entry-window-end 0.04 \
  --out-dir "$RESCUE_ROOT/analysis_results/entry_dynamics_equal_count"
python3 "$ANALYSIS_SCRIPTS/analyze_bed_proximity_mechanisms.py" \
  --case "paper1_clogging_df0p1_ug0p5_n3000=$RESCUE_ROOT/geometric_clogging_branch/paper1_clogging_df0p1_ug0p5_n3000@4e-9@0.1" \
  --case "paper1_clogging_df0p2_ug0p5_n3000=$RESCUE_ROOT/geometric_clogging_branch/paper1_clogging_df0p2_ug0p5_n3000@8e-9@0.2" \
  --out-dir "$RESCUE_ROOT/analysis_results/bed_proximity_equal_count"
python3 "$ANALYSIS_SCRIPTS/analyze_inlet_geometric_selection.py" \
  --bed-data "$BED_DATA" \
  --case "paper1_clogging_df0p1_ug0p5_n3000=$RESCUE_ROOT/geometric_clogging_branch/paper1_clogging_df0p1_ug0p5_n3000@0.1" \
  --case "paper1_clogging_df0p2_ug0p5_n3000=$RESCUE_ROOT/geometric_clogging_branch/paper1_clogging_df0p2_ug0p5_n3000@0.2" \
  --face-resolution 15 \
  --out-dir "$RESCUE_ROOT/analysis_results/inlet_geometric_selection_equal_count"
python3 "$ANALYSIS_SCRIPTS/analyze_stagewise_penetration.py" \
  --trajectories "$RESCUE_ROOT/analysis_results/bed_proximity_equal_count/bed_proximity_particles.csv" \
  --routes "$RESCUE_ROOT/analysis_results/inlet_geometric_selection_equal_count/inlet_geometric_selection_particles.csv" \
  --out-dir "$RESCUE_ROOT/analysis_results/stagewise_penetration_equal_count"

echo "$(timestamp) starting=drag_model_falsification_branches"
(
  exec 8>"$RESCUE_ROOT/.drag_sensitivity_production_stage.lock"
  flock 8
  python3 "$ANALYSIS_SCRIPTS/materialize_finite_re_drag_sensitivity.py" \
    --project-root "$PROJECT_ROOT" \
    --source-root "$RESCUE_ROOT" \
    --config "$PAPER_ROOT/configs/finite_re_drag_sensitivity.yaml" \
    --out "$RESCUE_ROOT/finite_re_drag_sensitivity"
  python3 "$ANALYSIS_SCRIPTS/materialize_vector_stokes_drag_sensitivity.py" \
    --project-root "$PROJECT_ROOT" \
    --source-root "$RESCUE_ROOT" \
    --config "$PAPER_ROOT/configs/vector_stokes_drag_sensitivity.yaml" \
    --out "$RESCUE_ROOT/vector_stokes_drag_sensitivity"
  python3 "$ANALYSIS_SCRIPTS/audit_drag_sensitivity_inputs.py" \
    --project-root "$PROJECT_ROOT" \
    --rescue-root "$RESCUE_ROOT" \
    --finite-config "$PAPER_ROOT/configs/finite_re_drag_sensitivity.yaml" \
    --vector-config "$PAPER_ROOT/configs/vector_stokes_drag_sensitivity.yaml" \
    --out "$RESCUE_ROOT/analysis_results/drag_sensitivity_input_audit.csv"
(
  exec 7>"$RESCUE_ROOT/.dynamic_bed_sensitivity.lock"
  flock 7
  python3 "$ANALYSIS_SCRIPTS/materialize_dynamic_bed_sensitivity.py" \
    --project-root "$PROJECT_ROOT" \
    --source-root "$RESCUE_ROOT" \
    --config "$PAPER_ROOT/configs/dynamic_bed_sensitivity.yaml" \
    --out "$RESCUE_ROOT/dynamic_bed_sensitivity"
  python3 "$ANALYSIS_SCRIPTS/audit_dynamic_bed_inputs.py" \
    --project-root "$PROJECT_ROOT" \
    --rescue-root "$RESCUE_ROOT" \
    --config "$PAPER_ROOT/configs/dynamic_bed_sensitivity.yaml" \
    --manifest "$RESCUE_ROOT/dynamic_bed_sensitivity/dynamic_bed_manifest.csv" \
    --out "$RESCUE_ROOT/analysis_results/dynamic_bed_input_audit.csv"
  python3 "$ANALYSIS_SCRIPTS/audit_open_sensitivity_input_matrix.py" \
    --rescue-root "$RESCUE_ROOT" \
    --out "$RESCUE_ROOT/analysis_results/open_sensitivity_input_audit.csv"
)

DRAG_STAGE_LOCK_HELD=1 MAIN_DEPENDENCY_PID=999999999 NP_TRANSPORT=3 \
  bash "$ANALYSIS_SCRIPTS/continue_finite_re_drag_after_rescue.sh" \
  > "$RESCUE_ROOT/finite_re_drag_sensitivity/continuation.log" 2>&1 &
finite_pid=$!
DRAG_STAGE_LOCK_HELD=1 MAIN_DEPENDENCY_PID=999999999 NP_TRANSPORT=3 \
  bash "$ANALYSIS_SCRIPTS/continue_vector_stokes_drag_after_rescue.sh" \
  > "$RESCUE_ROOT/vector_stokes_drag_sensitivity/continuation.log" 2>&1 &
vector_pid=$!
wait "$finite_pid"
wait "$vector_pid"
)

NP=3 bash "$ANALYSIS_SCRIPTS/continue_dynamic_bed_after_main.sh" \
  > "$RESCUE_ROOT/dynamic_bed_sensitivity/continuation.log" 2>&1

benchmark_results=$BENCHMARK_ROOT/analysis_results/published_dispersion_validation_metrics.csv
benchmark_runtime=$BENCHMARK_ROOT/runtime_windows_current.json
benchmark_manifest=$BENCHMARK_ROOT/benchmark_manifest_reduced_formal.csv
benchmark_decision=$BENCHMARK_ROOT/REDUCED_FORMAL_BENCHMARK_RESULT.json

[[ ! -e "$BENCHMARK_ROOT/INVALID_CAPTURE_WALL_BRANCH_20260713.json" ]] || {
  echo "Refusing quarantined capture-wall benchmark: $BENCHMARK_ROOT" >&2
  exit 40
}

python3 - "$benchmark_decision" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if not path.is_file() or json.loads(path.read_text(encoding="utf-8")).get("passed") is not True:
    raise SystemExit(
        "Corrected three-case published comparison is missing or did not pass"
    )
PY

benchmark_runtime_complete() {
  [[ -s "$benchmark_runtime" ]] || return 1
  python3 "$ANALYSIS_SCRIPTS/validate_published_benchmark_runtime_snapshot.py" \
    --snapshot "$benchmark_runtime" \
    --root "$BENCHMARK_ROOT" \
    --manifest "$benchmark_manifest" \
    --require-complete --require-idle >/dev/null 2>&1
}

benchmark_runtime_complete || {
  echo "Published benchmark terminal extensions left a stale runtime snapshot" >&2
  exit 42
}

python3 - "$benchmark_results" <<'PY'
import pandas as pd
import sys

frame = pd.read_csv(sys.argv[1])
required = {
    "status", "feed_complete", "post_feed_window_complete",
    "required_post_feed_observation_time_s", "post_feed_observation_time_s",
}
missing = required.difference(frame.columns)
if missing:
    raise SystemExit(f"Published benchmark final analysis lacks columns: {sorted(missing)}")
if not (
    len(frame) == 3
    and frame["status"].eq("complete").all()
    and frame["feed_complete"].eq(True).all()
    and frame["post_feed_window_complete"].eq(True).all()
    and frame["required_post_feed_observation_time_s"].nunique() == 1
    and float(frame["required_post_feed_observation_time_s"].iloc[0]) >= 0.8
    and (
        frame["post_feed_observation_time_s"]
        >= frame["required_post_feed_observation_time_s"]
    ).all()
):
    raise SystemExit("Corrected published comparison is not 3/3 complete")
print("Corrected published comparison passed: 3/3")
PY

finite_results=$RESCUE_ROOT/finite_re_drag_sensitivity/analysis_results/comparison/finite_re_drag_paired_differences.csv
vector_results=$RESCUE_ROOT/vector_stokes_drag_sensitivity/analysis_results/comparison/vector_stokes_drag_paired_differences.csv
macro_dir=$RESCUE_ROOT/analysis_results/manuscript
mkdir -p "$macro_dir"
python3 "$ANALYSIS_SCRIPTS/generate_audited_manuscript_macros.py" \
  --baseline "$RESCUE_ROOT/analysis_results/open_outlet_evidence/tables/open_outlet_baseline_matrix.csv" \
  --claims "$RESCUE_ROOT/analysis_results/open_outlet_evidence/tables/open_outlet_audited_claims.json" \
  --clogging "$RESCUE_ROOT/analysis_results/geometric_clogging/geometric_clogging_results.csv" \
  --separation "$RESCUE_ROOT/analysis_results/geometric_clogging/breakthrough_clogging_observable_separation.json" \
  --benchmark "$benchmark_results" \
  --validation-summary "$RESCUE_ROOT/analysis_results/validation_summary/validation_results_summary.json" \
  --benchmark-convergence "$BENCHMARK_ROOT/analysis_results/published_dispersion_sample_size_convergence.csv" \
  --benchmark-terminal-decision "$BENCHMARK_ROOT/terminal_collection_decision.json" \
  --bed-equilibrium "$RESCUE_ROOT/bed_reequilibration_stage2_90gpa/analysis_results/bed_reequilibration_audit.json" \
  --bed-structure "$RESCUE_ROOT/analysis_results/bed_realizations_stage2/independent_bed_structure_metrics.csv" \
  --delaunay-metrics "$RESCUE_ROOT/analysis_results/delaunay_stage2/delaunay_pore_throat_metrics.json" \
  --delaunay-accessibility "$RESCUE_ROOT/analysis_results/delaunay_stage2/delaunay_size_accessibility.csv" \
  --ct-convergence "$RESCUE_ROOT/analysis_results/geometric_clogging/ct_resolution_convergence.csv" \
  --finite-re "$finite_results" \
  --finite-re-terms "$RESCUE_ROOT/analysis_results/model_form_physics/terminal_finite_re_terms.csv" \
  --vector-stokes "$vector_results" \
  --vector-stokes-terms "$RESCUE_ROOT/analysis_results/model_form_physics/terminal_vector_stokes_terms.csv" \
  --dynamic-bed "$RESCUE_ROOT/dynamic_bed_sensitivity/analysis_results/comparison/dynamic_bed_paired_differences.csv" \
  --dynamic-bed-motion "$RESCUE_ROOT/dynamic_bed_sensitivity/analysis_results/comparison/dynamic_bed_motion.csv" \
  --common-age-time-sensitivity "$RESCUE_ROOT/analysis_results/common_age_time_sensitivity/summary/open_outlet_common_age_time_sensitivity.json" \
  --common-age-pathway-score "$RESCUE_ROOT/analysis_results/common_age_time_sensitivity/pathway_score/open_outlet_common_age_pathway_score.json" \
  --common-age-pathway-score-lofo "$RESCUE_ROOT/analysis_results/common_age_time_sensitivity/pathway_score/open_outlet_common_age_pathway_score_leave_one_feature_out.csv" \
  --wall-geometry-enrichment "$RESCUE_ROOT/analysis_results/open_outlet_evidence/tables/open_outlet_wall_geometry_enrichment.json" \
  --wall-void-area-enrichment "$RESCUE_ROOT/analysis_results/open_outlet_evidence/tables/open_outlet_wall_void_area_enrichment.json" \
  --model-form-route "$RESCUE_ROOT/analysis_results/early_sensitivity_decisions/model_form_route.json" \
  --geometry-interplay "$RESCUE_ROOT/analysis_results/geometry_transport_interplay/geometry_transport_interplay.json" \
  --entry-dynamics "$RESCUE_ROOT/analysis_results/entry_dynamics_equal_count/entry_dynamics_summary.json" \
  --loading-entry-saturation "$RESCUE_ROOT/analysis_results/loading_entry_saturation/loading_entry_saturation_summary.json" \
  --bed-proximity "$RESCUE_ROOT/analysis_results/bed_proximity_equal_count/bed_proximity_pair_comparison.json" \
  --inlet-selection "$RESCUE_ROOT/analysis_results/inlet_geometric_selection_equal_count/inlet_geometric_selection_summary.json" \
  --stagewise-penetration "$RESCUE_ROOT/analysis_results/stagewise_penetration_equal_count/stagewise_penetration_selection.json" \
  --equal-volume-size-control "$RESCUE_ROOT/analysis_results/equal_solid_volume_size_control/equal_volume_combined_summary.json" \
  --equal-volume-independent-beds "$RESCUE_ROOT/analysis_results/equal_volume_independent_beds/equal_volume_independent_beds_summary.json" \
  --equal-volume-independent-ct "$RESCUE_ROOT/analysis_results/equal_volume_independent_ct/summary/equal_volume_independent_ct_summary.json" \
  --equal-volume-ct-resolution "$RESCUE_ROOT/analysis_results/equal_volume_ct_decomposition_resolution_b401/equal_volume_ct_decomposition_resolution.json" \
  --static-geometry-transfer "$RESCUE_ROOT/analysis_results/static_geometry_transfer_df0p2/static_geometry_transfer_summary.json" \
  --cross-bed-entry-mechanisms "$RESCUE_ROOT/analysis_results/cross_bed_entry_mechanisms_df0p2/cross_bed_entry_mechanisms.json" \
  --screening-clogging-pathway "$RESCUE_ROOT/analysis_results/screening_clogging_pathway/screening_clogging_pathway_summary.json" \
  --high-loading-topology "$RESCUE_ROOT/analysis_results/geometric_clogging/high_loading_topology_interpretation/high_loading_topology_interpretation.json" \
  --formal-gates "$RESCUE_ROOT/analysis_results/formal_case_gates/formal_case_gate_audit.json" \
  --out-tex "$macro_dir/audited_results_macros.tex" \
  --out-json "$macro_dir/audited_results_provenance.json"

echo "$(timestamp) corrected_campaign_pipeline_complete"
