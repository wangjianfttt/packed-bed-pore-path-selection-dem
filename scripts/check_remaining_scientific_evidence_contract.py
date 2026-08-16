#!/usr/bin/env python3
"""Check pending P4/K5 handoffs while retaining the completed M2 design."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
from types import ModuleType


EXPECTED_LOADING_CASES = {
    (0.10, 3_000),
    (0.10, 30_000),
    (0.20, 3_000),
    (0.20, 10_000),
    (0.20, 30_000),
}

MANUSCRIPT_BINDINGS = {
    "P4": {
        "results_tokens": [
            "@@INSERT_ACHIEVED_LOADING_AND_INSERTION_SHORTFALL_AUDIT@@",
            "@@INSERT_LOCAL_POROSITY_LOSS_AND_CONNECTED_VOID_LOSS@@",
            "@@INSERT_CONNECTED_AREA_CONSTRICTION_COMPARISON@@",
            "@@INSERT_HIGH_LOADING_TOPOLOGY_RESOLUTION_INTERPRETATION@@",
            "@@INSERT_HIGH_LOADING_POSTFEED_VOLUME_BALANCE@@",
        ],
        "conclusion_tokens": [
            "@@INSERT_HIGH_LOADING_TOPOLOGY_CONCLUSION@@",
            "@@INSERT_HIGH_LOADING_POSTFEED_MECHANISM_CONCLUSION@@",
        ],
        "abstract_tokens": [
            "@@INSERT_HIGH_LOADING_POSTFEED_MECHANISM_ABSTRACT@@",
        ],
        "main_figures": [
            "paper1_rescue_fig7_clogging_ct.pdf",
            "paper1_rescue_fig7c_ct_resolution.pdf",
        ],
    },
    "K5": {
        "results_tokens": [
            "@@INSERT_SCREENING_CLOGGING_PATHWAY@@",
            "@@INSERT_FIVE_CASE_LOADING_BRANCH_SYNTHESIS@@",
            "@@INSERT_NEAR_MATCHED_SOLID_LOADING_SIZE_COMPARISON@@",
            "@@INSERT_KOZENY_CARMAN_RESISTANCE_RATIO_AND_RELATION_TO_CONNECTIVITY_LOSS@@",
        ],
        "conclusion_tokens": [
            "@@INSERT_FIVE_CASE_LOADING_BRANCH_CONCLUSION@@",
        ],
        "abstract_tokens": [
            "@@INSERT_K5_EQUAL_COUNT_DIRECTION_ABSTRACT@@",
        ],
        "main_figures": [
            "paper1_rescue_fig7b_screening_clogging_pathway.pdf",
            "paper1_rescue_fig8_breakthrough_hydraulic.pdf",
        ],
    },
    "M2": {
        "results_tokens": [
            "@@INSERT_PAIRWISE_MODEL_FORM_INTERACTIONS@@",
        ],
        "abstract_tokens": [
            "@@INSERT_PAIRWISE_MODEL_FORM_ABSTRACT_RESULT@@",
        ],
        "conclusion_macros": [
            r"\RescuePairwiseInteractionCount{}",
            r"\RescuePairwiseMaxInteractionParticles{}",
            r"\RescuePairwiseInteractionsAboveOneParticle{}",
            r"\RescuePairwiseResolvedRMSTDirections{}",
        ],
        "generated_fragment": "main_pairwise_model_form_interactions.tex",
    },
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one input."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(path: Path, name: str) -> ModuleType:
    """Load one analysis module without altering the project source."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalized(text: str) -> str:
    """Collapse whitespace for robust prose checks."""
    return " ".join(text.split())


def require(condition: bool, message: str, checks: list[dict[str, object]]) -> None:
    """Record one passing condition or stop on a scientific-design mismatch."""
    if not condition:
        raise ValueError(message)
    checks.append({"name": message, "passed": True})


def build(root: Path, methods_path: Path) -> dict[str, object]:
    """Build the cross-file contract for P4, M2 and K5."""
    scripts = root / "scripts"
    pairwise_path = root / "configs" / "pairwise_model_form_interactions.json"
    topology_path = scripts / "summarize_high_loading_ct_topology.py"
    phase_script_path = scripts / "analyze_ct_grid_phase_sensitivity.py"
    interplay_path = scripts / "analyze_geometry_transport_interplay.py"
    interplay_plot_path = scripts / "render_geometry_transport_interplay.R"
    interplay_rebind_path = scripts / "rebind_local_r_geometry_transport_interplay.py"
    pairwise_script_path = scripts / "analyze_pairwise_model_form_interactions.py"
    populate_path = scripts / "populate_audited_manuscript_templates.py"
    assembly_path = scripts / "watch_remote_evidence_assembly.sh"
    promotion_path = scripts / "promote_p4_easycloud_result_to_workstation.sh"
    cloud_download_path = scripts / "download_p4_easycloud_formal_result.sh"
    raw_inventory_path = scripts / "generate_terminal_raw_inventory.py"
    raw_inventory_plan_path = root / "configs" / "terminal_raw_inventory_plan.json"
    corrective_watcher_path = scripts / "watch_corrective_high_loading_finalization.sh"
    clogging_finalizer_path = scripts / "finalize_geometric_clogging_branch.sh"
    interplay_watcher_path = scripts / "watch_geometry_transport_interplay.sh"
    local_finalizer_path = scripts / "watch_and_finalize_paper1.sh"
    coverage_path = scripts / "build_scientific_evidence_coverage.py"
    staging_path = scripts / "stage_audited_manuscript_figures.py"
    sync_path = scripts / "sync_remote_evidence_and_run_gate.sh"
    availability_path = scripts / "check_required_local_file_availability.py"
    reviewer_response_path = scripts / "populate_concise_reviewer_response.py"
    release_path = scripts / "release_final_submission_package.py"
    submission_gate_path = scripts / "check_paper1_submission_gate.py"
    results_template_path = root / "results_discussion_compact_template.tex"
    conclusions_template_path = root / "conclusions_rescue_template.tex"
    abstract_template_path = root / "abstract_rescue_template.tex"
    structure_path = root / "configs" / "final_manuscript_structure.yaml"
    temporal_manifest_path = scripts / "build_terminal_high_loading_postfeed_manifest.py"
    temporal_analysis_path = scripts / "analyze_high_loading_postfeed_particle_kinematics.R"
    temporal_rearrangement_path = scripts / "analyze_high_loading_postfeed_rearrangement.R"
    temporal_fragment_path = scripts / "compose_terminal_high_loading_process_fragment.R"
    temporal_plot_path = scripts / "plot_complete_high_loading_ct_temporal_diagnostic.R"
    temporal_completion_path = scripts / "build_terminal_high_loading_temporal_completion.py"
    temporal_finalize_path = scripts / "finalize_terminal_high_loading_temporal.sh"
    prefix_analysis_path = scripts / "analyze_high_loading_prefix_stability.R"
    prefix_result_dir = (
        root / "results" / "partial" / "p4_postfeed_prefix_stability_current"
    )
    prefix_record_path = prefix_result_dir / "high_loading_postfeed_prefix_stability.json"
    prefix_table_path = prefix_result_dir / "high_loading_postfeed_prefix_stability.csv"

    pairwise = json.loads(pairwise_path.read_text(encoding="utf-8"))
    topology = load_module(topology_path, "_paper1_topology_contract")
    interplay = load_module(interplay_path, "_paper1_interplay_contract")
    topology_text = topology_path.read_text(encoding="utf-8")
    phase_script_text = phase_script_path.read_text(encoding="utf-8")
    interplay_text = interplay_path.read_text(encoding="utf-8")
    interplay_plot_text = interplay_plot_path.read_text(encoding="utf-8")
    interplay_rebind_text = interplay_rebind_path.read_text(encoding="utf-8")
    methods = normalized(methods_path.read_text(encoding="utf-8"))
    pairwise_script = pairwise_script_path.read_text(encoding="utf-8")
    template_text = populate_path.read_text(encoding="utf-8")
    assembly = assembly_path.read_text(encoding="utf-8")
    promotion_text = promotion_path.read_text(encoding="utf-8")
    cloud_download_text = cloud_download_path.read_text(encoding="utf-8")
    raw_inventory_text = raw_inventory_path.read_text(encoding="utf-8")
    raw_inventory_plan = json.loads(raw_inventory_plan_path.read_text(encoding="utf-8"))
    corrective_watcher_text = corrective_watcher_path.read_text(encoding="utf-8")
    clogging_finalizer_text = clogging_finalizer_path.read_text(encoding="utf-8")
    interplay_watcher_text = interplay_watcher_path.read_text(encoding="utf-8")
    local_finalizer_text = local_finalizer_path.read_text(encoding="utf-8")
    coverage_text = coverage_path.read_text(encoding="utf-8")
    staging_text = staging_path.read_text(encoding="utf-8")
    sync_text = sync_path.read_text(encoding="utf-8")
    availability_text = availability_path.read_text(encoding="utf-8")
    reviewer_response_text = reviewer_response_path.read_text(encoding="utf-8")
    release_text = release_path.read_text(encoding="utf-8")
    submission_gate_text = submission_gate_path.read_text(encoding="utf-8")
    results_template = results_template_path.read_text(encoding="utf-8")
    conclusions_template = conclusions_template_path.read_text(encoding="utf-8")
    abstract_template = abstract_template_path.read_text(encoding="utf-8")
    structure_text = structure_path.read_text(encoding="utf-8")
    prefix_analysis_text = prefix_analysis_path.read_text(encoding="utf-8")
    prefix_record = json.loads(prefix_record_path.read_text(encoding="utf-8"))
    checks: list[dict[str, object]] = []

    topology_defaults = inspect.signature(topology.summarize).parameters
    require(
        float(topology_defaults["interface_relative_tolerance"].default) == 0.15,
        "P4 interface-resolution relative limit is 0.15",
        checks,
    )
    require(
        float(topology_defaults["euler_absolute_tolerance_pp"].default) == 0.5,
        "P4 Euler absolute limit is 0.5 percentage points",
        checks,
    )
    require(
        float(topology_defaults["euler_relative_tolerance"].default) == 0.25,
        "P4 Euler relative limit is 0.25",
        checks,
    )
    require(
        float(topology_defaults["fit_r2_minimum"].default) == 0.99,
        "P4 box-counting fit minimum is 0.99",
        checks,
    )
    require(
        "resolution_triplet_um" in topology_text
        and "[25.0, 50.0, 100.0]" in topology_text,
        "P4 requires the 25/50/100 micrometre resolution triplet",
        checks,
    )
    require(
        "nine-phase" in methods
        and "relative grid difference no greater than 15\\%" in methods
        and "absolute grid difference no greater than 0.5 percentage points" in methods,
        "P4 numerical-stability limits are stated in Methods",
        checks,
    )
    require(
        all(
            outcome in topology_text
            for outcome in (
                "report_both_as_secondary_resolution_stable_descriptors",
                "report_interface_exponent_only_euler_resolution_sensitive",
                "omit_quantitative_topology_claim_resolution_sensitive",
            )
        ),
        "P4 has all three result-independent interpretation outcomes",
        checks,
    )
    require(
        "Grid-phase and resolution topology sources differ" in topology_text
        and "source_matches_resolution_topology" in topology_text
        and "phase_offsets_m" in phase_script_text,
        "P4 resolution and nine-phase results must share identical terminal sources",
        checks,
    )
    require(
        "clean_loaded_euler_same_nonzero_sign_all_phases" in phase_script_text
        and "clean_loaded_euler_same_nonzero_sign_all_resolutions"
        in topology_text
        and "same nonzero sign at every accepted resolution and phase" in methods,
        "P4 rejects Euler zero crossings before magnitude interpretation",
        checks,
    )
    require(
        "complementary 26-connectivity" in methods.lower()
        and "all eight cartesian combinations of zero and half-box origin shifts"
        in methods.lower()
        and "incomplete boxes at the finite domain faces" in methods.lower(),
        "P4 states digital connectivity and finite-domain box conventions",
        checks,
    )

    observed_loading_cases = {
        (round(float(size), 2), int(count))
        for size, count in interplay.EXPECTED_LOADING_CASES
    }
    require(
        observed_loading_cases == EXPECTED_LOADING_CASES,
        "K5 retains the declared five size-loading cases",
        checks,
    )
    near_match_default = inspect.signature(
        interplay.find_near_matched_solid_loading_pair
    ).parameters["max_relative_difference"].default
    require(
        float(near_match_default) == 0.25,
        "K5 near-matched loading tolerance remains 0.25",
        checks,
    )
    phi_small = 30_000 / 10_000 * 0.10**3
    phi_large = 3_000 / 10_000 * 0.20**3
    mismatch = abs(phi_small - phi_large) / (0.5 * (phi_small + phi_large))
    require(
        abs(mismatch - 2.0 / 9.0) < 1e-12
        and "supplied loadings differ by 22.2\\%" in methods,
        "K5 records the 22.2 percent high-loading mismatch",
        checks,
    )
    require(
        "achieved_relative_loading_difference" in interplay_text
        and "max(intended_mismatch, achieved_mismatch)" in interplay_text
        and "achieved_relative_loading_difference" in template_text,
        "K5 near-match requires both intended and achieved loading",
        checks,
    )
    require(
        "not independent population replicates" in interplay_text
        and "not replicated by repeated loading rows" in interplay_text,
        "K5 remains descriptive rather than population-level inference",
        checks,
    )
    require(
        "source_provenance" in interplay_text
        and "static_accessibility" in interplay_text
        and "terminal_ct_results" in interplay_text
        and "sha256" in interplay_text,
        "K5 terminal summary binds both scientific input tables by SHA-256",
        checks,
    )

    require(
        pairwise["status"] == "outcome_blind_analysis_locked"
        and not pairwise["lock_state"]["outlet_or_terminal_result_seen"],
        "M2 remains outcome-blind and locked before first formal output",
        checks,
    )
    require(
        float(pairwise["comparison_horizon_s"]) == 0.04
        and int(pairwise["expected_particle_count"]) == 3_000,
        "M2 retains the 0.04 s horizon and 3000 matched particle IDs",
        checks,
    )
    require(
        len(pairwise["models"]) == 7
        and len(pairwise["conditions"]) == 3
        and len(pairwise["pairwise_contrasts"]) == 3,
        "M2 retains seven models, three states and three factor pairs",
        checks,
    )
    require(
        pairwise["interpretation"]["btc_interaction"]
        == "combined - single_a - single_b + baseline"
        and "excludes zero" in pairwise["interpretation"]["rmst_direction_rule"],
        "M2 retains the exact BTC contrast and conservative RMST direction rule",
        checks,
    )
    require(
        "one particle out of 3000"
        in pairwise["interpretation"]["btc_resolution_rule"]
        and "three-factor" in pairwise["interpretation"]["three_factor_scope"],
        "M2 retains one-particle resolution and excludes three-factor inference",
        checks,
    )
    require(
        "All 21 trajectories are compared at the common" in methods
        and "calculations are not population-level significance tests" in methods,
        "M2 design and inference boundary are stated in Methods",
        checks,
    )
    require(
        "particle_interaction_cancellation_fraction" in pairwise_script
        and "interacting particles are not independent replicates" in methods,
        "M2 distinguishes net interaction from particle-identity cancellation",
        checks,
    )
    require(
        "Each saved dump is explicitly filtered" in methods
        and "only the 30,000 type-2 records enter the pairing" in methods
        and "Forty-two filtered frames per case" in methods
        and "V_i^{[0,L]}" in methods
        and "observed-to-predicted void-loss ratio is within 3\\%" in methods,
        "P4 terminal particle-ID and exact sphere--slab balance are defined in Methods",
        checks,
    )
    require(
        prefix_record.get("status") == "complete_preterminal_prefix_stability"
        and prefix_record.get("analysis_mode") == "preterminal"
        and prefix_record.get("manuscript_claims_allowed") is False
        and int(prefix_record.get("prefix_count", 0)) >= 3
        and prefix_record.get("all_prefix_stability_conditions_passed") is True
        and len(prefix_record.get("case_summaries", [])) == 2
        and all(
            item.get("closure_within_one_percent") is True
            and item.get("net_admitted_volume_nondecreasing") is True
            and item.get("fixed_domain_void_loss_nondecreasing") is True
            for item in prefix_record.get("case_summaries", [])
        )
        and "does not replace either terminal P4 endpoint" in prefix_analysis_text,
        (
            "P4 saved prefixes preserve particle-volume/CT consistency without "
            "being promoted to terminal evidence"
        ),
        checks,
    )

    required_outputs = {
        "P4": [
            "geometric_clogging_postprocess_complete.json",
            "geometric_clogging_results.csv",
            "ct_resolution_convergence.csv",
            "terminal_p4_r_validation.json",
            "high_loading_topology_complete.json",
            "ct_topology_resolution.csv",
            "ct_grid_phase_sensitivity.json",
            "high_loading_topology_resolution_comparison.csv",
            "high_loading_topology_interpretation.json",
            "high_loading_topology_interpretation_complete.json",
            "ct_resolution_convergence_binding.json",
            "TERMINAL_HIGH_LOADING_TEMPORAL_COMPLETE.json",
            "high_loading_ct_temporal_scan_current.csv",
            "postfeed_particle_kinematics_summary.json",
            "postfeed_rearrangement_summary.json",
            "postfeed_rearrangement_metrics.csv",
            "postfeed_rearrangement_intervals.csv",
            "high_loading_postfeed_volume_balance_fragment.tex",
            "high_loading_postfeed_mechanism_conclusion.tex",
            "high_loading_postfeed_mechanism_abstract.tex",
            "terminal_high_loading_ct_temporal_diagnostic.pdf",
        ],
        "K5": [
            "geometry_transport_interplay.json",
            "geometry_transport_interplay_all_cases.csv",
            "geometry_transport_interplay.csv",
            "geometry_transport_interplay.pdf",
            "geometry_transport_interplay.eps",
            "geometry_transport_interplay.tiff",
            "geometry_transport_interplay.png",
            "geometry_transport_interplay.svg",
            "geometry_transport_interplay_figure_source_data.csv",
            "geometry_transport_interplay_qa.txt",
            "geometry_transport_interplay_r_validation.json",
            "geometry_transport_interplay_complete.json",
        ],
        "M2": [
            "PAIRWISE_MODEL_FORM_INTERACTIONS_COMPLETE.json",
            "PAIRWISE_PARENT_TERMINAL_INTEGRITY.json",
            "pairwise_model_form_metrics.csv",
            "pairwise_model_form_interactions.csv",
            "pairwise_model_form_condition_robustness.csv",
            "pairwise_model_form_interactions_summary.json",
            "pairwise_model_form_interactions_fragment.tex",
            "sensitivity_runtime_audit.csv",
        ],
    }
    for claim_id, names in required_outputs.items():
        require(
            all(name in coverage_text for name in names),
            (
                f"{claim_id} terminal primary results are required by the "
                "scientific coverage record"
            ),
            checks,
        )
    terminal_completion_records = {
        "P4": [
            "geometric_clogging_postprocess_complete.json",
            "high_loading_topology_complete.json",
            "high_loading_topology_interpretation_complete.json",
        ],
        "K5": ["geometry_transport_interplay_complete.json"],
        "M2": [
            "PAIRWISE_MODEL_FORM_INTERACTIONS_COMPLETE.json",
            "PAIRWISE_PARENT_TERMINAL_INTEGRITY.json",
        ],
    }
    for claim_id, names in terminal_completion_records.items():
        require(
            all(name in assembly + sync_text for name in names),
            f"{claim_id} terminal completion records are required by final assembly",
            checks,
        )
    require(
        "remote_record=${remote_rescue}/analysis_results/P4_CLOUD_PROMOTION_COMPLETE.json"
        in promotion_text
        and "remote_source_case=${remote_corrective}/${case_name}" in promotion_text
        and 'ln -s "${assembled_case}" "${source_case}"' in promotion_text
        and 'local case_dir="$CORRECTIVE_ROOT/$run_id"' in corrective_watcher_text,
        (
            "EasyCloud P4 promotion exposes the verified trajectory at the exact "
            "corrective-case path used by five-case finalization"
        ),
        checks,
    )
    loading_group = next(
        group
        for group in raw_inventory_plan["standard_case_groups"]
        if group["name"] == "five_case_loading_ct"
    )
    p4_run_id = "paper1_clogging_df0p1_ug0p5_n30000"
    require(
        loading_group.get("resolved_case_lineage_records", {}).get(p4_run_id)
        == (
            "cases/clogging_scan/paper1_rescue_revision/analysis_results/"
            "P4_CLOUD_PROMOTION_COMPLETE.json"
        )
        and "validate_promoted_case_lineage" in raw_inventory_text
        and 'record.get("original_workstation_branch_deleted") is False'
        in raw_inventory_text
        and '"role": "case_lineage_record"' in raw_inventory_text,
        (
            "terminal raw-data inventory accepts the promoted P4 trajectory only "
            "through its complete hash-bound lineage and preserved workstation branch"
        ),
        checks,
    )
    require(
        "Unpaired all/type2 saved frames" in raw_inventory_text
        and '"saved_frame_pair_count"' in raw_inventory_text
        and '"whole_system_trajectory_dump"' in raw_inventory_text
        and '"fine_particle_trajectory_dump"' in raw_inventory_text
        and '"trajectory_naming_note"' in raw_inventory_text
        and '"whole_system_all_particle_types_type2_named_companion"'
        in raw_inventory_text
        and '"filter_rows_where_type_equals_2"' in raw_inventory_text
        and "first_saved != 0" in submission_gate_text
        and "all_steps != type2_steps" in submission_gate_text,
        (
            "raw-data inventory covers every paired saved whole-system frame, "
            "states that the type2-named companion contains all particle types, "
            "and records how type 2 is selected for all 58 trajectories"
        ),
        checks,
    )
    require(
        'published_dir=${rescue}/analysis_results/geometric_clogging'
        in promotion_text
        and "P4_CLOUD_PROMOTION_COMPLETE.json" in promotion_text
        and "p4_cloud_continuation_provenance.json" in promotion_text
        and "p4_cloud_formal_case_gate.json" in promotion_text
        and "resume_publication" in promotion_text
        and "packaged P4 cloud lineage differs from raw inventory"
        in submission_gate_text,
        (
            "P4 cloud promotion, continuation provenance and terminal case check "
            "remain locally readable through final submission"
        ),
        checks,
    )
    require(
        'archive_candidate=${archive}.tmp.$$' in cloud_download_text
        and 'archive_sha_file=${archive}.sha256' in cloud_download_text
        and 'local_candidate=${local_archive}.part.$$' in cloud_download_text
        and 'mv "${archive_candidate}" "${archive}"' in cloud_download_text
        and 'mv "${local_candidate}" "${local_archive}"' in cloud_download_text,
        (
            "P4 cloud return archive and local download are published only after "
            "complete temporary-file verification"
        ),
        checks,
    )
    require(
        '"$OUT/geometric_clogging_postprocess_complete.json"' in clogging_finalizer_text
        and (
            "DEPENDENCY=${DEPENDENCY:-$RESCUE_ROOT/analysis_results/"
            "geometric_clogging/geometric_clogging_postprocess_complete.json}"
        )
        in interplay_watcher_text
        and (
            '"$RESCUE_ROOT/analysis_results/geometric_clogging/'
            'geometric_clogging_postprocess_complete.json"'
        )
        in assembly,
        "P4 terminal completion path feeds K5 and remote evidence assembly exactly",
        checks,
    )
    require(
        '"$OUT/geometry_transport_interplay_complete.json"' in interplay_watcher_text
        and (
            '"$RESCUE_ROOT/analysis_results/geometry_transport_interplay/'
            'geometry_transport_interplay_complete.json"'
        )
        in assembly,
        "K5 completion path feeds remote evidence assembly exactly",
        checks,
    )
    require(
        "COMPLETION=$RESCUE_ROOT/analysis_results/ALL_REMOTE_EVIDENCE_COMPLETE.json"
        in assembly
        and (
            "REMOTE_COMPLETE=$REMOTE_RESCUE/analysis_results/"
            "ALL_REMOTE_EVIDENCE_COMPLETE.json"
        )
        in local_finalizer_text,
        "remote evidence completion path feeds local manuscript finalization exactly",
        checks,
    )
    require(
        sync_text.count(
            'python "$SCRIPT_DIR/check_required_local_file_availability.py"'
        )
        >= 2
        and (
            "availability_args+=(--require-ready)" in sync_text
            or "--require-ready" in sync_text
        )
        and "DEFAULT_EVIDENCE_REPORTS" in availability_text
        and "is_unmaterialized_cloud_file" in availability_text
        and '"--require-ready"' in availability_text
        and 'action="store_true"' in availability_text,
        (
            "local finalization checks every declared scientific source before "
            "assembly and requires all release outputs after publication"
        ),
        checks,
    )
    require(
        all(
            name in pairwise_script
            for name in (
                "pairwise_model_form_metrics.csv",
                "pairwise_model_form_interactions.csv",
                "pairwise_model_form_condition_robustness.csv",
                "pairwise_model_form_interactions_summary.json",
                "pairwise_model_form_interactions_fragment.tex",
            )
        ),
        "M2 analyzer writes every declared analysis product",
        checks,
    )
    for claim_id, binding in MANUSCRIPT_BINDINGS.items():
        for token in binding.get("results_tokens", []):
            require(
                results_template.count(token) == 1 and token in template_text,
                f"{claim_id} has one evidence-bound Results insertion point: {token}",
                checks,
            )
        for token in binding.get("conclusion_tokens", []):
            require(
                conclusions_template.count(token) == 1 and token in template_text,
                f"{claim_id} has one evidence-bound Conclusions insertion point: {token}",
                checks,
            )
        for token in binding.get("abstract_tokens", []):
            require(
                abstract_template.count(token) == 1 and token in template_text,
                f"{claim_id} has one evidence-bound Abstract insertion point: {token}",
                checks,
            )
        for macro in binding.get("conclusion_macros", []):
            macro_name = str(macro).removesuffix("{}")
            require(
                conclusions_template.count(macro) == 1
                and f"{{{macro_name}}}" in pairwise_script,
                f"{claim_id} conclusion macro is generated from terminal evidence: {macro}",
                checks,
            )
        for figure in binding.get("main_figures", []):
            require(
                results_template.count(figure) == 1
                and structure_text.count(figure) == 1
                and figure in staging_text,
                f"{claim_id} terminal figure is staged and assigned once: {figure}",
                checks,
            )
    pairwise_fragment = str(MANUSCRIPT_BINDINGS["M2"]["generated_fragment"])
    require(
        pairwise_fragment in sync_text
        and "pairwise_model_form_interactions_fragment.tex" in sync_text
        and "verify_pairwise_parent_terminal_integrity.py" in sync_text
        and "PAIRWISE_PARENT_TERMINAL_INTEGRITY.json" in sync_text
        and "--pairwise-summary" in sync_text
        and "--pairwise-completion" in sync_text,
        (
            "M2 fragment, abstract result, interaction completion and nine-parent "
            "terminal record enter final assembly together"
        ),
        checks,
    )
    require(
        "finalize_terminal_high_loading_temporal.sh" in sync_text
        and "main_high_loading_postfeed_volume_balance.tex" in sync_text
        and "main_high_loading_postfeed_mechanism_conclusion.tex" in sync_text
        and "main_high_loading_postfeed_mechanism_abstract.tex" in sync_text
        and "--rearrangement-json" in temporal_finalize_path.read_text(encoding="utf-8")
        and "compose_terminal_high_loading_process_fragment.R"
        in temporal_finalize_path.read_text(encoding="utf-8")
        and "complete_terminal_postfeed_particle_kinematics"
        in temporal_fragment_path.read_text(encoding="utf-8")
        and "complete_terminal_postfeed_domain_occupation_evolution"
        in temporal_fragment_path.read_text(encoding="utf-8")
        and "TERMINAL_HIGH_LOADING_TEMPORAL_COMPLETE.json"
        in coverage_text,
        (
            "P4 terminal particle-ID, fixed-domain evolution and CT-volume "
            "mechanisms enter final assembly together"
        ),
        checks,
    )
    require(
        "@@INSERT_FIVE_CASE_LOADING_BRANCH_SYNTHESIS@@"
        in reviewer_response_text
        and "@@INSERT_EQUAL_COUNT_STATIC_ACCESS_AND_REALIZED_OCCUPANCY_COMPARISON@@"
        in reviewer_response_text
        and "@@INSERT_NEAR_MATCHED_SOLID_LOADING_SIZE_COMPARISON@@"
        in reviewer_response_text
        and "geometry_transport_interplay_evidence" in reviewer_response_text
        and "@@INSERT_EQUAL_COUNT_STATIC_ACCESS_AND_REALIZED_OCCUPANCY_COMPARISON@@"
        in release_text
        and "@@INSERT_NEAR_MATCHED_SOLID_LOADING_SIZE_COMPARISON@@"
        in release_text
        and "sha256(geometry_path) == geometry_hash" in release_text,
        (
            "K5 five-case, equal-count and near-matched-loading results enter "
            "the reviewer response and remain bound to the terminal summary"
        ),
        checks,
    )
    require(
        "matplotlib" not in interplay_text
        and "savefig" not in interplay_text
        and "backend=R_only" in interplay_plot_text
        and "complete_terminal_k5_figure" in interplay_plot_text
        and "render_geometry_transport_interplay.R" in sync_text
        and "rebind_local_r_geometry_transport_interplay.py" in sync_text
        and '"backend": "R_only"' in interplay_rebind_text,
        "K5 numerical analysis is separated from the R-only terminal figure",
        checks,
    )

    sources = [
        pairwise_path,
        topology_path,
        phase_script_path,
        interplay_path,
        interplay_plot_path,
        interplay_rebind_path,
        pairwise_script_path,
        populate_path,
        assembly_path,
        promotion_path,
        cloud_download_path,
        raw_inventory_path,
        raw_inventory_plan_path,
        corrective_watcher_path,
        clogging_finalizer_path,
        interplay_watcher_path,
        local_finalizer_path,
        coverage_path,
        staging_path,
        sync_path,
        availability_path,
        reviewer_response_path,
        release_path,
        submission_gate_path,
        results_template_path,
        conclusions_template_path,
        abstract_template_path,
        structure_path,
        methods_path,
        temporal_manifest_path,
        temporal_analysis_path,
        temporal_rearrangement_path,
        temporal_fragment_path,
        temporal_plot_path,
        temporal_completion_path,
        temporal_finalize_path,
        prefix_analysis_path,
        prefix_record_path,
        prefix_table_path,
    ]
    return {
        "schema_version": 3,
        "status": "remaining_scientific_evidence_contract_ready",
        "pending_claim_ids": ["P4", "K5"],
        "check_count": len(checks),
        "all_checks_passed": all(bool(item["passed"]) for item in checks),
        "checks": checks,
        "terminal_handoff_chain": [
            {
                "stage": "EasyCloud P4 trajectory promotion",
                "record": "analysis_results/P4_CLOUD_PROMOTION_COMPLETE.json",
                "handoff": (
                    "corrective_full_rerun_20260730/"
                    "paper1_clogging_df0p1_ug0p5_n30000"
                ),
            },
            {
                "stage": "P4 five-case finalization",
                "record": (
                    "analysis_results/geometric_clogging/"
                    "geometric_clogging_postprocess_complete.json"
                ),
            },
            {
                "stage": "K5 geometry-transport-resistance synthesis",
                "record": (
                    "analysis_results/geometry_transport_interplay/"
                    "geometry_transport_interplay_complete.json"
                ),
            },
            {
                "stage": "remote evidence assembly",
                "record": "analysis_results/ALL_REMOTE_EVIDENCE_COMPLETE.json",
            },
        ],
        "claim_contracts": {
            "P4": {
                "role": "terminal high-loading numerical-CT response",
                "resolution_um": [25, 50, 100],
                "grid_phase_count_at_50um": 9,
                "interpretation_is_conditional_on_numerical_stability": True,
                "required_outputs": required_outputs["P4"],
                "manuscript_bindings": MANUSCRIPT_BINDINGS["P4"],
                "preterminal_prefix_stability": {
                    "status": prefix_record["status"],
                    "prefix_count": prefix_record["prefix_count"],
                    "manuscript_claims_allowed": False,
                },
            },
            "M2": {
                "role": "three-state pairwise model-form decomposition",
                "trajectory_count": 21,
                "interaction_count": 9,
                "common_horizon_s": 0.04,
                "required_outputs": required_outputs["M2"],
                "manuscript_bindings": MANUSCRIPT_BINDINGS["M2"],
            },
            "K5": {
                "role": "five-case geometry-transport-structural synthesis",
                "expected_size_count_pairs": [
                    {"df_over_dp": size, "fine_particle_count": count}
                    for size, count in sorted(EXPECTED_LOADING_CASES)
                ],
                "near_matched_relative_loading_difference": mismatch,
                "near_matched_maximum_relative_loading_difference": 0.25,
                "near_match_requires_intended_and_achieved_loading": True,
                "required_outputs": required_outputs["K5"],
                "manuscript_bindings": MANUSCRIPT_BINDINGS["K5"],
            },
        },
        "scope": (
            "This record fixes analysis definitions and interpretation boundaries. "
            "M2 is already complete and is retained here to keep its final manuscript "
            "bindings fixed. This record is not terminal scientific evidence for P4 "
            "or K5 and cannot complete either pending claim."
        ),
        "sources": [
            {"path": str(path.resolve()), "sha256": sha256(path)} for path in sources
        ],
    }


def render_markdown(payload: dict[str, object]) -> str:
    """Render a concise human-readable contract."""
    contracts = payload["claim_contracts"]
    return "\n".join(
        [
            "# 剩余P4/K5科学结果的预定分析规则",
            "",
            f"- 状态：`{payload['status']}`",
            f"- 一致性检查：{payload['check_count']}/{payload['check_count']}通过",
            "- 这份记录只固定分析方法，不能代替终态结果。",
            "",
            "## P4 高装载数值CT",
            "",
            "- 两条30,000颗粒工况均需25/50/100微米重建和50微米九相位检查。",
            "- 界面指数与Euler量只有通过既定数值稳定性条件才进入定量结论。",
            "- 两张终态主图、Results落位和Conclusions落位均已逐项固定。",
            "",
            "## M2 两因素模型组合",
            "",
            "- M2已完成；此处只保留它与最终稿之间的固定对应关系。",
            f"- {contracts['M2']['trajectory_count']}条匹配轨迹形成"
            f"{contracts['M2']['interaction_count']}个预定差分，统一使用0.04 s。",
            "- 只报告同粒子、同床层的轨迹分解，不推断总体或三因素效应。",
            "- 结果表、摘要句和结论宏必须来自同一份完成记录。",
            "",
            "## K5 装载—结构—输运关系",
            "",
            "- 必须保留完整五工况设计；静态几何量不是重复观测。",
            "- 高载荷对的预定装载差为22.2%；实际注入后的装载差也必须不超过25%。",
            "- 该比较只作近似匹配结构比较，不冒充严格尺寸控制。",
            "- 两张主图、Results落位和Conclusions落位均已逐项固定。",
            "",
        ]
    )


def main() -> int:
    """Run the contract check and write JSON/Markdown records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--methods", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()
    payload = build(args.root.resolve(), args.methods.resolve())
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(payload), encoding="utf-8")
    print(
        "REMAINING_SCIENCE_CONTRACT "
        f"status={payload['status']} checks={payload['check_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
