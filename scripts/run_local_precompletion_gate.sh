#!/usr/bin/env bash
# Audit the working manuscript against currently synchronized local evidence only.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PAPER_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
PROJECT_ROOT=$(cd "$PAPER_ROOT/../../.." && pwd)
SUBMISSION_ROOT=$(cd "$PAPER_ROOT/.." && pwd)/submission_ready/Powder_Technology_upload_ready
MANUSCRIPT=${MANUSCRIPT:-$SUBMISSION_ROOT/source/main_rescue_working.tex}
BIBLIOGRAPHY=${BIBLIOGRAPHY:-$SUBMISSION_ROOT/source/paper1_references.bib}
PRODUCTION=$PAPER_ROOT/results/production
VALIDATION=$PAPER_ROOT/results/validation
REPORTS=$PAPER_ROOT/results/reports
P4_PREFIX_INPUT=$PAPER_ROOT/results/partial/high_loading_ct_temporal_current_20260802
P4_PREFIX_OUT=$PAPER_ROOT/results/partial/p4_postfeed_prefix_stability_current
WORKING_SOURCE=$SUBMISSION_ROOT/source

python "$SCRIPT_DIR/check_solver_runtime_requirements.py" \
  --root "$PAPER_ROOT" \
  --requirements "$PAPER_ROOT/configs/solver_runtime_requirements.json" \
  --out "$VALIDATION/solver_runtime_environment.json"

python "$SCRIPT_DIR/audit_manuscript_language.py" \
  --manuscript "$MANUSCRIPT" \
  --out "$REPORTS/manuscript_language_audit.json"

for template in \
  abstract_rescue_template.tex \
  results_discussion_compact_template.tex \
  conclusions_rescue_template.tex
do
  python "$SCRIPT_DIR/audit_manuscript_language.py" \
    --manuscript "$PAPER_ROOT/$template" \
    --fragment \
    --input-root "$SUBMISSION_ROOT/source" \
    --out "$REPORTS/${template%.tex}_language.json"
done

# Synology File Provider placeholders have a logical size but no local data
# blocks. Stop before the scientific gate attempts to hash or parse them; the
# previous complete report is retained until the source bytes are available.
python - \
  "$MANUSCRIPT" \
  "$BIBLIOGRAPHY" \
  "$PRODUCTION/rescue_open_transport_results.csv" \
  "$PRODUCTION/geometric_clogging/geometric_clogging_results.csv" \
  "$PRODUCTION/published_benchmark/published_dispersion_validation_metrics.csv" \
  "$PRODUCTION/finite_re/finite_re_drag_paired_differences.csv" \
  "$PRODUCTION/vector_stokes/vector_stokes_drag_paired_differences.csv" \
  "$PRODUCTION/dynamic_bed/dynamic_bed_paired_differences.csv" \
  "$PRODUCTION/bed_realizations_stage2/independent_bed_structure_audit.json" \
  "$VALIDATION/bed_reequilibration_audit.json" \
  "$VALIDATION/bed_preparation_provenance.json" \
  "$PRODUCTION/delaunay_stage2/delaunay_resolution_convergence.json" \
  "$VALIDATION/buffered_bed_state_equivalence.json" \
  "$VALIDATION/frozen_bed_pair_exclusion_audit.json" \
  "$PRODUCTION/frozen_bed_immutability/frozen_bed_immutability_matrix.json" \
  "$PRODUCTION/formal_case_gates/formal_case_gate_audit.json" \
  "$VALIDATION/numerical_integrity_correction_audit.json" \
  "$VALIDATION/single_particle_stokes_metrics.json" \
  "$PRODUCTION/siahaan2020_single_orifice/siahaan2020_validation_summary.json" \
  "$VALIDATION/fine_bed_collision_limitforce_calibrated/dt5p0em10/collision_metrics.json" \
  "$VALIDATION/fine_bed_collision_limitforce_calibrated/fine_bed_collision_timestep_audit.json" \
  "$VALIDATION/formal_transport_input_audit.csv" \
  "$VALIDATION/reference_audit/bibliography_doi_audit.json" \
  "$PAPER_ROOT/results/literature_evidence/primary_source_audit.json" \
  "$PRODUCTION/manuscript/audited_results_macros.tex" \
  "$PRODUCTION/manuscript/audited_results_provenance.json" \
  "$PRODUCTION/raw_data_inventory.json" \
  "$REPORTS/scientific_evidence_coverage_current.json" \
  "$REPORTS/manuscript_language_audit.json" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

not_materialized = []
for raw in sys.argv[1:]:
    path = Path(raw)
    if not path.is_file():
        continue
    stat = path.stat()
    if stat.st_size > 0 and getattr(stat, "st_blocks", 1) == 0:
        try:
            probe = subprocess.run(
                ["/bin/cat", str(path)],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            )
        except subprocess.TimeoutExpired:
            not_materialized.append(str(path))
        else:
            if probe.returncode != 0:
                not_materialized.append(str(path))
if not_materialized:
    print(
        json.dumps(
            {
                "status": "local_cloud_inputs_not_materialized",
                "file_count": len(not_materialized),
                "files": not_materialized,
                "action": "retain_previous_report_and_retry_after_synology_download",
            },
            indent=2,
        )
    )
    raise SystemExit(66)
PY

# Manuscript wording can change without changing a single citation.  In that
# case retain the completed Crossref rows and bind their record to the current
# expanded source.  Any bibliography or citation-set change still stops here
# and requires a full DOI metadata rerun.
python "$SCRIPT_DIR/rebind_reference_audit_provenance.py" \
  --manuscript "$MANUSCRIPT" \
  --bibliography "$BIBLIOGRAPHY" \
  --audit-json "$VALIDATION/reference_audit/bibliography_doi_audit.json" \
  --audit-csv "$VALIDATION/reference_audit/bibliography_doi_audit.csv"

python "$SCRIPT_DIR/verify_working_descriptor_claims.py" \
  --claims "$PRODUCTION/open_outlet_evidence/tables/open_outlet_audited_claims.json" \
  --results "$WORKING_SOURCE/main_terminal_transport_results.tex" \
  --conclusions "$WORKING_SOURCE/main_terminal_transport_conclusions.tex" \
  --mechanism "$WORKING_SOURCE/main_results_completed_evidence.tex" \
  --out "$REPORTS/working_descriptor_claim_consistency_current.json"

python "$SCRIPT_DIR/build_model_credibility_coverage.py" \
  --root "$PAPER_ROOT" \
  --methods "$SUBMISSION_ROOT/source/main_methods_compact.tex" \
  --out-json "$REPORTS/model_credibility_coverage_current.json" \
  --out-csv "$REPORTS/model_credibility_coverage_current.csv" \
  --out-md "$REPORTS/model_credibility_coverage_current.md"

python "$SCRIPT_DIR/build_scientific_evidence_coverage.py" \
  --root "$PAPER_ROOT" \
  --out-json "$REPORTS/scientific_evidence_coverage_current.json" \
  --out-md "$REPORTS/scientific_evidence_coverage_current.md"

# Rebuild the non-promoting P4 saved-prefix consistency check in R. This does
# not replace either terminal endpoint.
Rscript --vanilla "$SCRIPT_DIR/analyze_high_loading_prefix_stability.R" \
  "$P4_PREFIX_INPUT" \
  "$P4_PREFIX_OUT"

python "$SCRIPT_DIR/check_remaining_scientific_evidence_contract.py" \
  --root "$PAPER_ROOT" \
  --methods "$SUBMISSION_ROOT/source/main_methods_compact.tex" \
  --out-json "$REPORTS/remaining_scientific_evidence_contract_current.json" \
  --out-md "$REPORTS/remaining_scientific_evidence_contract_current.md"

python "$SCRIPT_DIR/check_manuscript_structure.py" \
  --config "$PAPER_ROOT/configs/final_manuscript_structure.yaml" \
  --tex \
    "$SUBMISSION_ROOT/source/main_methods_compact.tex" \
    "$PAPER_ROOT/results_discussion_compact_template.tex" \
    "$PAPER_ROOT/conclusions_rescue_template.tex" \
  --out "$REPORTS/manuscript_structure_current.json"

python "$SCRIPT_DIR/build_final_argument_evidence_map.py" \
  --root "$PAPER_ROOT" \
  --argument-config "$PAPER_ROOT/configs/final_argument_evidence.json" \
  --manuscript-config "$PAPER_ROOT/configs/final_manuscript_structure.yaml" \
  --scientific-coverage "$REPORTS/scientific_evidence_coverage_current.json" \
  --model-credibility "$REPORTS/model_credibility_coverage_current.json" \
  --manuscript-structure "$REPORTS/manuscript_structure_current.json" \
  --out-json "$REPORTS/final_argument_evidence_current.json" \
  --out-csv "$REPORTS/final_argument_evidence_current.csv" \
  --out-md "$REPORTS/final_argument_evidence_current.md"

set +e
python "$SCRIPT_DIR/check_paper1_submission_gate.py" \
  --manuscript "$MANUSCRIPT" \
  --open-results "$PRODUCTION/rescue_open_transport_results.csv" \
  --clogging-results "$PRODUCTION/geometric_clogging/geometric_clogging_results.csv" \
  --benchmark-results "$PRODUCTION/published_benchmark/published_dispersion_validation_metrics.csv" \
  --kikuchi-duplicate-comparison "$VALIDATION/kikuchi_duplicate_completion_comparison.json" \
  --finite-re-results "$PRODUCTION/finite_re/finite_re_drag_paired_differences.csv" \
  --vector-stokes-results "$PRODUCTION/vector_stokes/vector_stokes_drag_paired_differences.csv" \
  --dynamic-bed-results "$PRODUCTION/dynamic_bed/dynamic_bed_paired_differences.csv" \
  --bed-audit "$PRODUCTION/bed_realizations_stage2/independent_bed_structure_audit.json" \
  --bed-equilibrium-audit "$VALIDATION/bed_reequilibration_audit.json" \
  --bed-preparation-provenance "$VALIDATION/bed_preparation_provenance.json" \
  --delaunay-convergence "$PRODUCTION/delaunay_stage2/delaunay_resolution_convergence.json" \
  --voxel-geometry-validation "$PRODUCTION/voxel_geometry_validation/voxel_geometry_validation_provenance.json" \
  --buffered-bed-audit "$VALIDATION/buffered_bed_state_equivalence.json" \
  --performance-audit "$VALIDATION/frozen_bed_pair_exclusion_audit.json" \
  --immutability-audit "$PRODUCTION/frozen_bed_immutability/frozen_bed_immutability_matrix.json" \
  --formal-gate-audit "$PRODUCTION/formal_case_gates/formal_case_gate_audit.json" \
  --numerical-integrity-audit "$VALIDATION/numerical_integrity_correction_audit.json" \
  --stokes-validation "$VALIDATION/single_particle_stokes_metrics.json" \
  --single-orifice-validation "$PRODUCTION/siahaan2020_single_orifice/siahaan2020_validation_summary.json" \
  --collision-validation "$VALIDATION/fine_bed_collision_limitforce_calibrated/dt5p0em10/collision_metrics.json" \
  --timestep-validation "$VALIDATION/fine_bed_collision_limitforce_calibrated/fine_bed_collision_timestep_audit.json" \
  --input-audit "$VALIDATION/formal_transport_input_audit.csv" \
  --bibliography "$BIBLIOGRAPHY" \
  --reference-audit "$VALIDATION/reference_audit/bibliography_doi_audit.json" \
  --literature-source-audit "$PAPER_ROOT/results/literature_evidence/primary_source_audit.json" \
  --evidence-dir "$PRODUCTION/open_outlet_evidence" \
  --manuscript-macros "$PRODUCTION/manuscript/audited_results_macros.tex" \
  --manuscript-provenance "$PRODUCTION/manuscript/audited_results_provenance.json" \
  --raw-data-inventory "$PRODUCTION/raw_data_inventory.json" \
  --scientific-evidence-coverage "$REPORTS/scientific_evidence_coverage_current.json" \
  --language-audit "$REPORTS/manuscript_language_audit.json" \
  --out "$REPORTS/submission_gate_current.json" \
  --compile
gate_status=$?

python "$SCRIPT_DIR/audit_reviewer_closure.py" \
  --requirements "$PAPER_ROOT/configs/reviewer_closure_requirements.yaml" \
  --gate "$REPORTS/submission_gate_current.json" \
  --out-json "$REPORTS/reviewer_closure_current.json" \
  --out-md "$REPORTS/reviewer_closure_current.md"
closure_status=$?

python "$SCRIPT_DIR/classify_preterminal_submission_checks.py" \
  --gate "$REPORTS/submission_gate_current.json" \
  --out "$REPORTS/preterminal_submission_check_classification.json"
classification_status=$?

python "$SCRIPT_DIR/map_preterminal_reviewer_dependencies.py" \
  --reviewer "$REPORTS/reviewer_closure_current.json" \
  --gate "$REPORTS/submission_gate_current.json" \
  --out "$REPORTS/preterminal_reviewer_dependency_map.json"
reviewer_dependency_status=$?
set -e

python "$SCRIPT_DIR/build_paper_completion_dashboard.py" \
  --scientific "$REPORTS/scientific_evidence_coverage_current.json" \
  --credibility "$REPORTS/model_credibility_coverage_current.json" \
  --arguments "$REPORTS/final_argument_evidence_current.json" \
  --structure "$REPORTS/manuscript_structure_current.json" \
  --reviewer "$REPORTS/reviewer_closure_current.json" \
  --gate "$REPORTS/submission_gate_current.json" \
  --classification "$REPORTS/preterminal_submission_check_classification.json" \
  --submission-config "$PAPER_ROOT/configs/submission_package.json" \
  --reproducibility-config "$PAPER_ROOT/configs/reproducibility_package.json" \
  --out-json "$REPORTS/paper_completion_dashboard_current.json" \
  --out-md "$REPORTS/paper_completion_dashboard_current.md"

set +e
python "$SCRIPT_DIR/prepare_rescue_reproducibility_package.py" \
  --config "$PAPER_ROOT/configs/reproducibility_package.json" \
  --paper-root "$PAPER_ROOT" \
  --project-root "$PROJECT_ROOT" \
  --check-only \
  --status-out "$REPORTS/reproducibility_package_status_current.json"
reproducibility_status=$?
set -e
if [[ "$reproducibility_status" -ne 0 && "$reproducibility_status" -ne 2 ]]; then
  exit "$reproducibility_status"
fi

printf 'LOCAL_PRECOMPLETION_GATE gate_status=%s closure_status=%s classification_status=%s reviewer_dependency_status=%s reproducibility_status=%s\n' \
  "$gate_status" "$closure_status" "$classification_status" "$reviewer_dependency_status" "$reproducibility_status"
if [[ "$classification_status" -ne 0 ]]; then
  exit "$classification_status"
fi
if [[ "$reviewer_dependency_status" -ne 0 ]]; then
  exit "$reviewer_dependency_status"
fi
if [[ "$gate_status" -ne 0 ]]; then
  exit "$gate_status"
fi
if [[ "$closure_status" -ne 0 ]]; then
  exit "$closure_status"
fi
exit "$reproducibility_status"
