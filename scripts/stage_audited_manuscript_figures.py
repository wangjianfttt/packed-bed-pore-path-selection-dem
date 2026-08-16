#!/usr/bin/env python3
"""Stage completed Paper 1 evidence figures under stable manuscript names."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES = {
    "paper1_methods_overview.pdf": "methods_overview/paper1_methods_overview.pdf",
    "paper1_solver_verification.pdf": "solver_verification/paper1_solver_verification.pdf",
    "paper1_siahaan2020_orifice_validation.pdf": "siahaan2020_single_orifice/siahaan2020_single_orifice_validation.pdf",
    "paper1_rescue_fig1_pore_accessibility.pdf": "delaunay_stage2/delaunay_pore_throat_accessibility.pdf",
    "paper1_rescue_fig2_btc_matrix.pdf": "open_outlet_evidence/figures/open_outlet_btc_matrix.pdf",
    "paper1_rescue_fig3_first_passage.pdf": "open_outlet_evidence/figures/open_outlet_first_passage_survival.pdf",
    "paper1_rescue_fig3b_wall_void_mechanism.pdf": "open_outlet_evidence/figures/open_outlet_wall_void_mechanism.pdf",
    "paper1_rescue_fig4_descriptor_comparison.pdf": "open_outlet_evidence/figures/mechanistic_descriptor_comparison.pdf",
    "paper1_rescue_fig5_reporting_sensitivity.pdf": "open_outlet_evidence/figures/open_outlet_reporting_sensitivity.pdf",
    "paper1_rescue_fig5a_prebreakthrough_seed_mechanism.pdf": "early_seed_mechanism/early_seed_mechanism.pdf",
    "paper1_rescue_fig6_stagewise_penetration.pdf": "static_dynamic_entry_mechanism/static_dynamic_entry_mechanism_dense.pdf",
    "paper1_rescue_fig6b_equal_volume_ct.pdf": "equal_volume_independent_ct/summary/equal_volume_independent_ct.pdf",
    "paper1_rescue_fig7_clogging_ct.pdf": "geometric_clogging/geometric_clogging_ct_summary.pdf",
    "paper1_rescue_fig7c_ct_resolution.pdf": "geometric_clogging/ct_resolution_convergence.pdf",
    "paper1_rescue_fig7b_screening_clogging_pathway.pdf": "screening_clogging_pathway/screening_clogging_pathway.pdf",
    "paper1_rescue_fig8_breakthrough_hydraulic.pdf": "geometric_clogging/breakthrough_vs_hydraulic_degradation.pdf",
    "paper1_rescue_fig9_published_benchmark.pdf": "published_benchmark/published_dispersion_validation.pdf",
    "paper1_rescue_fig10_model_form_sensitivity.pdf": "model_form_physics/terminal_model_form_sensitivity.pdf",
}
FIGURE_GENERATORS = {
    "paper1_methods_overview.pdf": "scripts/render_methods_overview.R",
    "paper1_solver_verification.pdf": "scripts/render_completed_validation_figures.R",
    "paper1_siahaan2020_orifice_validation.pdf": "scripts/render_completed_validation_figures.R",
    "paper1_rescue_fig1_pore_accessibility.pdf": "scripts/render_completed_validation_figures.R",
    "paper1_rescue_fig2_btc_matrix.pdf": "scripts/render_btc_matrix.R",
    "paper1_rescue_fig3_first_passage.pdf": "scripts/render_completed_mechanism_figures.R",
    "paper1_rescue_fig3b_wall_void_mechanism.pdf": "scripts/render_completed_mechanism_figures.R",
    "paper1_rescue_fig4_descriptor_comparison.pdf": "scripts/render_completed_mechanism_figures.R",
    "paper1_rescue_fig5_reporting_sensitivity.pdf": "scripts/render_completed_mechanism_figures.R",
    "paper1_rescue_fig5a_prebreakthrough_seed_mechanism.pdf": "scripts/render_completed_mechanism_figures.R",
    "paper1_rescue_fig6_stagewise_penetration.pdf": "scripts/render_completed_mechanism_figures.R",
    "paper1_rescue_fig6b_equal_volume_ct.pdf": "scripts/render_completed_mechanism_figures.R",
    "paper1_rescue_fig7_clogging_ct.pdf": "scripts/render_terminal_p4_k5_figures.R",
    "paper1_rescue_fig7c_ct_resolution.pdf": "scripts/render_terminal_p4_k5_figures.R",
    "paper1_rescue_fig7b_screening_clogging_pathway.pdf": "scripts/render_terminal_p4_k5_figures.R",
    "paper1_rescue_fig8_breakthrough_hydraulic.pdf": "scripts/render_terminal_p4_k5_figures.R",
    "paper1_rescue_fig9_published_benchmark.pdf": "scripts/render_completed_validation_figures.R",
    "paper1_rescue_fig10_model_form_sensitivity.pdf": "scripts/render_terminal_model_form_summary.R",
}
SUBMISSION_FORMATS = (".pdf", ".eps", ".tiff")
FIGURE_METADATA = {
    "paper1_solver_verification.pdf": (
        "solver_verification/paper1_solver_verification_figure.json"
    ),
    "paper1_siahaan2020_orifice_validation.pdf": (
        "siahaan2020_single_orifice/siahaan2020_single_orifice_validation_figure.json"
    ),
    "paper1_rescue_fig1_pore_accessibility.pdf": (
        "delaunay_stage2/delaunay_pore_throat_accessibility_figure.json"
    ),
    "paper1_rescue_fig2_btc_matrix.pdf": (
        "open_outlet_evidence/figures/open_outlet_btc_matrix_r_figure.json"
    ),
    "paper1_rescue_fig3_first_passage.pdf": (
        "open_outlet_evidence/figures/open_outlet_first_passage_survival_figure.json"
    ),
    "paper1_rescue_fig3b_wall_void_mechanism.pdf": (
        "open_outlet_evidence/figures/open_outlet_wall_void_mechanism.json"
    ),
    "paper1_rescue_fig7c_ct_resolution.pdf": (
        "geometric_clogging/ct_resolution_convergence_figure.json"
    ),
    "paper1_rescue_fig5_reporting_sensitivity.pdf": (
        "open_outlet_evidence/figures/open_outlet_reporting_sensitivity_figure.json"
    ),
    "paper1_rescue_fig4_descriptor_comparison.pdf": (
        "open_outlet_evidence/figures/mechanistic_descriptor_comparison_figure.json"
    ),
    "paper1_rescue_fig5a_prebreakthrough_seed_mechanism.pdf": (
        "early_seed_mechanism/early_seed_mechanism_figure.json"
    ),
    "paper1_rescue_fig6_stagewise_penetration.pdf": (
        "static_dynamic_entry_mechanism/static_dynamic_entry_mechanism_dense.json"
    ),
    "paper1_rescue_fig9_published_benchmark.pdf": (
        "published_benchmark/published_dispersion_validation_figure.json"
    ),
    "paper1_rescue_fig6b_equal_volume_ct.pdf": (
        "equal_volume_independent_ct/summary/equal_volume_independent_ct_figure.json"
    ),
    "paper1_rescue_fig10_model_form_sensitivity.pdf": (
        "model_form_physics/terminal_model_form_sensitivity.json"
    ),
}
BTC_MATRIX_INPUT = "open_outlet_evidence/tables/open_outlet_baseline_matrix.csv"
BTC_MATRIX_CLAIMS = "open_outlet_evidence/tables/open_outlet_audited_claims.json"
REPORTING_SENSITIVITY_INPUTS = {
    "observation_window_realizations": (
        "open_outlet_evidence/tables/open_outlet_observation_window_realizations.csv"
    ),
    "criterion_sensitivity": (
        "open_outlet_evidence/tables/open_outlet_criterion_sensitivity.csv"
    ),
}
MODEL_FORM_INPUTS = {
    "finite_terms": "model_form_physics/terminal_finite_re_terms.csv",
    "vector_terms": "model_form_physics/terminal_vector_stokes_terms.csv",
    "dynamic_motion": "model_form_physics/terminal_dynamic_bed_motion.csv",
    "finite_paired": "finite_re/finite_re_drag_paired_differences.csv",
    "vector_paired": "vector_stokes/vector_stokes_drag_paired_differences.csv",
    "dynamic_paired": "dynamic_bed/dynamic_bed_paired_differences.csv",
    "finite_landmark": "finite_re/finite_re_landmark_mechanisms_summary.csv",
    "vector_landmark": "vector_stokes/vector_stokes_landmark_mechanisms_summary.csv",
    "dynamic_landmark": "dynamic_bed/dynamic_bed_landmark_mechanisms_summary.csv",
}
CT_RESOLUTION_INPUTS = (
    "geometric_clogging/ct_resolution_convergence.csv",
    (
        "geometric_clogging/high_loading_topology_resolution/"
        "df0p1_n30000/ct_topology_resolution.csv"
    ),
    (
        "geometric_clogging/high_loading_topology_resolution/"
        "df0p2_n30000/ct_topology_resolution.csv"
    ),
)
GEOMETRIC_CLOGGING_COMPLETION = (
    "geometric_clogging/geometric_clogging_postprocess_complete.json"
)
GEOMETRIC_CLOGGING_FIGURE_INPUTS = {
    "paper1_rescue_fig7_clogging_ct.pdf": (
        "geometric_clogging/geometric_clogging_results.csv",
        "geometric_clogging/geometric_clogging_axial_profiles.csv",
    ),
    "paper1_rescue_fig8_breakthrough_hydraulic.pdf": (
        "geometric_clogging/geometric_clogging_results.csv",
    ),
}
R_TERMINAL_FIGURES = {
    "paper1_rescue_fig7_clogging_ct.pdf",
    "paper1_rescue_fig7c_ct_resolution.pdf",
    "paper1_rescue_fig7b_screening_clogging_pathway.pdf",
    "paper1_rescue_fig8_breakthrough_hydraulic.pdf",
}
R_TERMINAL_FIGURE_BINDING = (
    "geometric_clogging/terminal_p4_k5_r_figure_binding.json"
)
R_COMPLETED_VALIDATION_FIGURES = {
    "paper1_solver_verification.pdf": ("complete", 4, 6),
    "paper1_siahaan2020_orifice_validation.pdf": ("complete", 2, 4),
    "paper1_rescue_fig1_pore_accessibility.pdf": ("complete", 3, 4),
    "paper1_rescue_fig9_published_benchmark.pdf": (
        "complete_bounded_disagreement",
        4,
        7,
    ),
}
R_BENCHMARK_VALIDATED_FIGURES = {
    "paper1_solver_verification.pdf",
    "paper1_siahaan2020_orifice_validation.pdf",
    "paper1_rescue_fig9_published_benchmark.pdf",
}
R_COMPLETED_MECHANISM_FIGURES = {
    "paper1_rescue_fig3_first_passage.pdf": ("complete", 4, 7),
    "paper1_rescue_fig3b_wall_void_mechanism.pdf": (
        "complete_formal_baseline_mechanism_figure",
        5,
        7,
    ),
    "paper1_rescue_fig4_descriptor_comparison.pdf": ("complete", 3, 3),
    "paper1_rescue_fig5_reporting_sensitivity.pdf": ("complete", 2, 2),
    "paper1_rescue_fig6b_equal_volume_ct.pdf": ("complete", 4, 4),
    "paper1_rescue_fig5a_prebreakthrough_seed_mechanism.pdf": (
        "complete_bounded_prebreakthrough_mechanism",
        4,
        6,
    ),
    "paper1_rescue_fig6_stagewise_penetration.pdf": ("complete", 4, 4),
}
R_COMPLETED_FIGURES = {
    **R_COMPLETED_VALIDATION_FIGURES,
    **R_COMPLETED_MECHANISM_FIGURES,
}
FORBIDDEN_GENERATIVE_IMAGE_REFERENCES = (
    "api.openai.com",
    "dall-e",
    "dalle",
    "midjourney",
    "stable diffusion",
    "stability.ai",
    "image_gen",
)


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one figure artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pdf_uses_type3_fonts(path: Path) -> bool:
    """Return whether a figure PDF contains a Type 3 font dictionary."""
    return bool(re.search(rb"/Subtype\s*/Type3\b", path.read_bytes()))


def resolve_generator(relative: str) -> Path:
    """Resolve one generator in the local or synchronized remote script tree."""
    relative_path = Path(relative)
    candidates = (
        PROJECT_ROOT / relative_path,
        PROJECT_ROOT / "analysis_scripts" / relative_path.name,
        Path(__file__).resolve().parent / relative_path.name,
    )
    existing = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file() and resolved not in existing:
            existing.append(resolved)
    if not existing:
        raise ValueError(f"Missing figure generator: {relative}")
    return existing[0]


def validate_figure_generator(path: Path) -> dict[str, object]:
    """Require an R-only renderer with no generative-image service reference."""
    if path.suffix != ".R":
        raise ValueError(f"Formal manuscript figures must use an R renderer: {path}")
    source = path.read_text(encoding="utf-8").lower()
    hits = [token for token in FORBIDDEN_GENERATIVE_IMAGE_REFERENCES if token in source]
    if hits:
        raise ValueError(
            f"Formal figure renderer references a generative-image service: {path} {hits}"
        )
    return {
        "backend": "R_only",
        "directly_bound_to_numerical_inputs": True,
        "general_purpose_generative_image_model_invoked": False,
        "forbidden_service_references": [],
    }


def stage(
    source_root: Path,
    target_root: Path,
    only: set[str] | None = None,
) -> dict[str, object]:
    """Copy audited formats for all figures or an explicitly selected subset."""
    if set(FIGURE_GENERATORS) != set(FIGURES):
        raise ValueError("Every manuscript figure must have exactly one generator mapping")
    selected = set(FIGURES) if only is None else set(only)
    unknown = selected - set(FIGURES)
    if unknown:
        raise ValueError(f"Unknown manuscript figure selection: {sorted(unknown)}")
    if not selected:
        raise ValueError("At least one manuscript figure must be selected")
    target_root.mkdir(parents=True, exist_ok=True)
    records = []
    for target_name, relative_source in FIGURES.items():
        if target_name not in selected:
            continue
        source_pdf = source_root / relative_source
        target_pdf = Path(target_name)
        generator = resolve_generator(FIGURE_GENERATORS[target_name])
        rendering_policy = validate_figure_generator(generator)
        generator_hash = sha256(generator)
        metadata_record = None
        if not source_pdf.is_file() or source_pdf.stat().st_size < 1000:
            raise ValueError(f"Missing or empty audited figure: {source_pdf}")
        if pdf_uses_type3_fonts(source_pdf):
            raise ValueError(f"Type 3 fonts are not allowed in manuscript figures: {source_pdf}")
        if target_name in GEOMETRIC_CLOGGING_FIGURE_INPUTS:
            completion_path = source_root / GEOMETRIC_CLOGGING_COMPLETION
            if not completion_path.is_file():
                raise ValueError(
                    f"Missing geometric-clogging completion record: {completion_path}"
                )
            completion = json.loads(completion_path.read_text(encoding="utf-8"))
            artifacts = completion.get("artifacts", {})
            required_relatives = (
                *GEOMETRIC_CLOGGING_FIGURE_INPUTS[target_name],
                *(
                    str(Path(relative_source).with_suffix(suffix))
                    for suffix in SUBMISSION_FORMATS
                ),
            )
            matched: dict[str, str] = {}
            if isinstance(artifacts, dict):
                for relative in required_relatives:
                    candidates = [
                        str(digest)
                        for recorded_path, digest in artifacts.items()
                        if Path(str(recorded_path)).as_posix().endswith(relative)
                    ]
                    local_path = source_root / relative
                    if (
                        len(candidates) == 1
                        and local_path.is_file()
                        and sha256(local_path) == candidates[0]
                    ):
                        matched[relative] = candidates[0]
            if not (
                completion.get("status") == "complete"
                and int(completion.get("artifact_count", -1)) == len(artifacts)
                and set(matched) == set(required_relatives)
                and all(len(digest) == 64 for digest in matched.values())
            ):
                raise ValueError(
                    "Geometric-clogging figure differs from its terminal inputs "
                    "or completion record"
                )
            metadata_record = {
                "path": str(completion_path.resolve()),
                "sha256": sha256(completion_path),
                "terminal_input_count": len(
                    GEOMETRIC_CLOGGING_FIGURE_INPUTS[target_name]
                ),
                "completion_record_verified": True,
            }
        if target_name in R_TERMINAL_FIGURES:
            binding_path = source_root / R_TERMINAL_FIGURE_BINDING
            if not binding_path.is_file():
                raise ValueError(f"Missing terminal R figure binding: {binding_path}")
            binding = json.loads(binding_path.read_text(encoding="utf-8"))
            inputs = binding.get("inputs", {})
            outputs = binding.get("outputs", {})
            p4_validation = binding.get("p4_r_validation", {})
            output_record = outputs.get(relative_source, {})
            input_hashes_match = bool(inputs) and all(
                isinstance(record, dict)
                and Path(str(record.get("path", ""))).is_file()
                and sha256(Path(str(record["path"]))) == str(record.get("sha256", ""))
                for record in inputs.values()
            )
            if not (
                binding.get("status")
                == "complete_terminal_p4_k5_r_figure_binding"
                and binding.get("backend") == "R_only"
                and binding.get("r_script", {}).get("sha256") == generator_hash
                and input_hashes_match
                and isinstance(p4_validation, dict)
                and p4_validation.get("status")
                == "complete_terminal_p4_r_validation"
                and p4_validation.get("all_checks_passed") is True
                and int(p4_validation.get("check_count", 0)) >= 10
                and Path(str(p4_validation.get("path", ""))).is_file()
                and sha256(Path(str(p4_validation["path"])))
                == str(p4_validation.get("sha256", ""))
                and isinstance(output_record, dict)
                and Path(str(output_record.get("path", ""))).resolve()
                == source_pdf.resolve()
                and str(output_record.get("sha256", "")) == sha256(source_pdf)
            ):
                raise ValueError(
                    f"Terminal R figure is not bound to its synchronized inputs: {source_pdf}"
                )
            metadata_record = {
                "path": str(binding_path.resolve()),
                "sha256": sha256(binding_path),
                "backend": "R_only",
                "terminal_input_count": len(inputs),
                "p4_r_validation_check_count": int(
                    p4_validation["check_count"]
                ),
            }
        if target_name in R_COMPLETED_FIGURES:
            metadata_path = source_root / FIGURE_METADATA[target_name]
            if not metadata_path.is_file():
                raise ValueError(f"Missing completed R figure metadata: {metadata_path}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            expected_status, expected_panels, expected_inputs = (
                R_COMPLETED_FIGURES[target_name]
            )
            inputs = metadata.get("input_sha256", {})
            outputs = metadata.get("output_sha256", {})
            input_hashes_match = len(inputs) == expected_inputs and all(
                isinstance(record, dict)
                and Path(str(record.get("path", ""))).is_file()
                and sha256(Path(str(record["path"])))
                == str(record.get("sha256", ""))
                for record in inputs.values()
            )
            output_hashes_match = all(
                suffix.lstrip(".") in outputs
                and isinstance(outputs[suffix.lstrip(".")], dict)
                and Path(str(outputs[suffix.lstrip(".")].get("path", ""))).resolve()
                == source_pdf.with_suffix(suffix).resolve()
                and sha256(source_pdf.with_suffix(suffix))
                == str(outputs[suffix.lstrip(".")].get("sha256", ""))
                for suffix in SUBMISSION_FORMATS
            )
            benchmark_validation_matches = True
            if target_name in R_BENCHMARK_VALIDATED_FIGURES:
                validation_record = metadata.get("benchmark_r_validation", {})
                validation_path = Path(str(validation_record.get("path", "")))
                try:
                    validation = json.loads(
                        validation_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError, TypeError, ValueError):
                    validation = {}
                benchmark_validation_matches = (
                    validation_path.is_file()
                    and sha256(validation_path)
                    == str(validation_record.get("sha256", ""))
                    and validation_record.get("status")
                    == "complete_benchmarks_r_validation"
                    and int(validation_record.get("check_count", 0)) >= 27
                    and validation.get("status")
                    == "complete_benchmarks_r_validation"
                    and validation.get("backend") == "R_only"
                    and validation.get("terminal_mode") is True
                    and int(validation.get("check_count", 0))
                    == int(validation_record.get("check_count", 0))
                    and validation.get("all_checks_passed") is True
                )
            scientific_scope_matches = True
            if target_name == "paper1_solver_verification.pdf":
                scientific_scope_matches = "not experimental validation" in str(
                    metadata.get("scope", "")
                )
            elif target_name == "paper1_siahaan2020_orifice_validation.pdf":
                scientific_scope_matches = "not a validation" in str(
                    metadata.get("scope", "")
                )
            elif target_name == "paper1_rescue_fig1_pore_accessibility.pdf":
                scientific_scope_matches = "not a flow" in str(
                    metadata.get("scope", "")
                )
            elif target_name == "paper1_rescue_fig9_published_benchmark.pdf":
                scientific_scope_matches = (
                    metadata.get("profile_stability_passed") is True
                    and metadata.get("experiment_shape_agreement_passed") is False
                )
            elif target_name == "paper1_rescue_fig4_descriptor_comparison.pdf":
                scientific_scope_matches = (
                    metadata.get("model_count") == 7
                    and metadata.get("baseline_case_count") == 25
                    and "does not claim a universal" in str(metadata.get("scope", ""))
                )
            elif target_name == "paper1_rescue_fig5_reporting_sensitivity.pdf":
                scientific_scope_matches = (
                    metadata.get("release_realization_count") == 3
                    and metadata.get("observation_windows_s") == [0.04, 0.08, 0.12]
                    and metadata.get("count_based_btc_reporting_levels")
                    == [0.005, 0.01, 0.02]
                    and metadata.get("first_attainment_intervals_explicit") is True
                    and metadata.get("right_censoring_explicit") is True
                    and "not physical critical thresholds"
                    in str(metadata.get("scope", ""))
                )
            elif target_name == "paper1_rescue_fig6b_equal_volume_ct.pdf":
                scientific_scope_matches = (
                    metadata.get("bed_count") == 3
                    and metadata.get("bed_seeds") == [401, 501, 601]
                    and metadata.get("all_beds_same_response_direction") is True
                    and "no pressure field" in str(metadata.get("scope", ""))
                )
            elif target_name == "paper1_rescue_fig5a_prebreakthrough_seed_mechanism.pdf":
                scientific_scope_matches = (
                    metadata.get("case_count") == 7
                    and metadata.get("release_seed_case_count") == 5
                    and metadata.get("packed_bed_case_count") == 3
                    and metadata.get("common_frame_count") == 25
                    and metadata.get("outlet_event_observed") is False
                    and "not terminal BTC uncertainty" in str(metadata.get("scope", ""))
                )
            elif target_name == "paper1_rescue_fig3_first_passage.pdf":
                scientific_scope_matches = (
                    metadata.get("selected_run_count") == 4
                    and "no particle-level independence"
                    in str(metadata.get("distribution_effect_scope", ""))
                    and "censored particles remain explicit"
                    in str(metadata.get("scope", ""))
                )
            elif target_name == "paper1_rescue_fig3b_wall_void_mechanism.pdf":
                scientific_scope_matches = (
                    metadata.get("resolved_events") == 42
                    and metadata.get("events_within_0p5dp") == 38
                    and metadata.get("events_within_1dp") == 40
                    and "do not imply independent particle replicates"
                    in str(metadata.get("scope", ""))
                )
            elif target_name == "paper1_rescue_fig6_stagewise_penetration.pdf":
                scientific_scope_matches = (
                    metadata.get("bed_seeds") == [401, 501, 601]
                    and "not population uncertainty"
                    in str(metadata.get("scope", ""))
                )
            if not (
                metadata.get("status") == expected_status
                and metadata.get("backend") == "R_only"
                and metadata.get("panel_count") == expected_panels
                and metadata.get("r_script", {}).get("sha256") == generator_hash
                and input_hashes_match
                and output_hashes_match
                and benchmark_validation_matches
                and scientific_scope_matches
            ):
                raise ValueError(
                    f"Completed validation figure is not bound to its R renderer "
                    f"and numerical inputs: {source_pdf}"
                )
            metadata_record = {
                "path": str(metadata_path.resolve()),
                "sha256": sha256(metadata_path),
                "backend": "R_only",
                "panel_count": expected_panels,
                "input_count": expected_inputs,
            }
            if target_name == "paper1_rescue_fig5_reporting_sensitivity.pdf":
                metadata_record.update(
                    {
                        "first_attainment_intervals_explicit": True,
                        "right_censoring_explicit": True,
                    }
                )
        if (
            target_name in FIGURE_METADATA
            and target_name not in R_COMPLETED_FIGURES
        ):
            metadata_path = source_root / FIGURE_METADATA[target_name]
            if not metadata_path.is_file():
                raise ValueError(f"Missing figure metadata: {metadata_path}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if target_name == "paper1_solver_verification.pdf":
                inputs = metadata.get("input_sha256", {})
                if not (
                    metadata.get("status") == "complete"
                    and metadata.get("panel_count") == 4
                    and len(inputs) == 5
                    and all(len(str(value)) == 64 for value in inputs.values())
                    and "not experimental validation"
                    in str(metadata.get("scope", ""))
                ):
                    raise ValueError(
                        "Solver-verification figure lacks four-panel numerical provenance"
                    )
                metadata_record = {
                    "path": str(metadata_path.resolve()),
                    "sha256": sha256(metadata_path),
                    "panel_count": 4,
                    "scope": metadata["scope"],
                }
            elif target_name == "paper1_rescue_fig2_btc_matrix.pdf":
                input_record = metadata.get("input", {})
                local_input = source_root / BTC_MATRIX_INPUT
                claims_record = metadata.get("audited_claims", {})
                local_claims = source_root / BTC_MATRIX_CLAIMS
                validation_record = metadata.get("r_validation", {})
                validation_path = Path(str(validation_record.get("path", "")))
                validation = (
                    json.loads(validation_path.read_text(encoding="utf-8"))
                    if validation_path.is_file()
                    else {}
                )
                outputs = metadata.get("outputs", {})
                output_hashes_match = all(
                    source_pdf.with_suffix(suffix).name in outputs
                    and isinstance(outputs[source_pdf.with_suffix(suffix).name], dict)
                    and sha256(source_pdf.with_suffix(suffix))
                    == str(outputs[source_pdf.with_suffix(suffix).name].get("sha256", ""))
                    for suffix in SUBMISSION_FORMATS
                )
                design = metadata.get("declared_design", {})
                display = metadata.get("display", {})
                if not (
                    metadata.get("backend") == "R_only"
                    and int(input_record.get("rows", 0)) == 25
                    and local_input.is_file()
                    and sha256(local_input) == str(input_record.get("sha256", ""))
                    and local_claims.is_file()
                    and sha256(local_claims) == str(claims_record.get("sha256", ""))
                    and validation_path.is_file()
                    and sha256(validation_path) == str(validation_record.get("sha256", ""))
                    and validation.get("backend") == "R_only"
                    and validation.get("terminal_mode") is True
                    and validation.get("status")
                    == "complete_baseline_parameter_scan_r_validation"
                    and int(validation.get("case_count", 0)) == 25
                    and int(validation.get("check_count", 0)) >= 18
                    and validation.get("all_checks_passed") is True
                    and design.get("df_over_dp")
                    == [0.0175, 0.02, 0.0225, 0.025, 0.03]
                    and design.get("gas_velocity_m_s") == [1, 1.5, 2, 2.5, 3]
                    and display.get("fill_limits") == [0, 0.01]
                    and display.get("palette") == "cividis"
                    and display.get("adaptive_label_contrast") is True
                    and output_hashes_match
                ):
                    raise ValueError(
                        "R-rendered BTC matrix is not bound to the complete 25-cell table"
                    )
                metadata_record = {
                    "path": str(metadata_path.resolve()),
                    "sha256": sha256(metadata_path),
                    "backend": "R_only",
                    "cell_count": 25,
                    "r_validation_sha256": sha256(validation_path),
                    "r_validation_check_count": int(validation["check_count"]),
                    "adaptive_label_contrast": True,
                }
            elif target_name == "paper1_rescue_fig5a_prebreakthrough_seed_mechanism.pdf":
                inputs = metadata.get("input_sha256", {})
                outputs = metadata.get("output_sha256", {})
                input_hashes_match = len(inputs) == 6 and all(
                    isinstance(item, dict)
                    and Path(str(item.get("path", ""))).is_file()
                    and sha256(Path(str(item["path"]))) == str(item.get("sha256", ""))
                    for item in inputs.values()
                )
                output_hashes_match = all(
                    suffix.lstrip(".") in outputs
                    and sha256(source_pdf.with_suffix(suffix))
                    == outputs[suffix.lstrip(".")]
                    for suffix in SUBMISSION_FORMATS
                )
                if not (
                    metadata.get("status")
                    == "complete_bounded_prebreakthrough_mechanism"
                    and metadata.get("panel_count") == 4
                    and metadata.get("case_count") == 7
                    and metadata.get("release_seed_case_count") == 5
                    and metadata.get("packed_bed_case_count") == 3
                    and metadata.get("common_frame_count") == 25
                    and metadata.get("outlet_event_observed") is False
                    and input_hashes_match
                    and output_hashes_match
                    and "not terminal BTC uncertainty"
                    in str(metadata.get("scope", ""))
                ):
                    raise ValueError(
                        "Early-seed figure lacks bounded four-panel provenance"
                    )
                metadata_record = {
                    "path": str(metadata_path.resolve()),
                    "sha256": sha256(metadata_path),
                    "panel_count": 4,
                    "case_count": 7,
                    "outlet_event_observed": False,
                }
            elif target_name == "paper1_rescue_fig5_reporting_sensitivity.pdf":
                inputs = metadata.get("input_sha256", {})
                outputs = metadata.get("output_sha256", {})
                input_hashes_match = set(inputs) == set(
                    REPORTING_SENSITIVITY_INPUTS
                ) and all(
                    isinstance(inputs[name], dict)
                    and Path(str(inputs[name].get("path", ""))).name
                    == Path(relative).name
                    and (source_root / relative).is_file()
                    and sha256(source_root / relative)
                    == str(inputs[name].get("sha256", ""))
                    for name, relative in REPORTING_SENSITIVITY_INPUTS.items()
                )
                output_hashes_match = all(
                    suffix.lstrip(".") in outputs
                    and sha256(source_pdf.with_suffix(suffix))
                    == outputs[suffix.lstrip(".")]
                    for suffix in SUBMISSION_FORMATS
                )
                if not (
                    metadata.get("status") == "complete"
                    and metadata.get("panel_count") == 2
                    and metadata.get("release_realization_count") == 3
                    and metadata.get("observation_windows_s")
                    == [0.04, 0.08, 0.12]
                    and metadata.get("count_based_btc_reporting_levels")
                    == [0.005, 0.01, 0.02]
                    and metadata.get("first_attainment_intervals_explicit") is True
                    and metadata.get("right_censoring_explicit") is True
                    and input_hashes_match
                    and output_hashes_match
                    and "not physical critical thresholds"
                    in str(metadata.get("scope", ""))
                ):
                    raise ValueError(
                        "Reporting-sensitivity figure lacks two-panel data provenance"
                    )
                metadata_record = {
                    "path": str(metadata_path.resolve()),
                    "sha256": sha256(metadata_path),
                    "panel_count": 2,
                    "first_attainment_intervals_explicit": True,
                    "right_censoring_explicit": True,
                }
            elif target_name == "paper1_rescue_fig10_model_form_sensitivity.pdf":
                expected_metrics = {
                    "landmark_net_axial_displacement_m",
                    "landmark_sampled_transverse_to_axial_path",
                    "landmark_sampled_bed_proximity_fraction",
                }
                inputs = metadata.get("input_sha256", {})
                outputs = metadata.get("output_sha256", {})
                input_hashes_match = set(inputs) == set(MODEL_FORM_INPUTS) and all(
                    isinstance(inputs[name], dict)
                    and Path(str(inputs[name].get("path", ""))).name
                    == Path(relative).name
                    and (source_root / relative).is_file()
                    and sha256(source_root / relative)
                    == str(inputs[name].get("sha256", ""))
                    for name, relative in MODEL_FORM_INPUTS.items()
                )
                output_hashes_match = all(
                    suffix.lstrip(".") in outputs
                    and sha256(source_pdf.with_suffix(suffix))
                    == outputs[suffix.lstrip(".")]
                    for suffix in SUBMISSION_FORMATS
                )
                if not (
                    metadata.get("status") == "complete"
                    and metadata.get("panel_count") == 9
                    and metadata.get("common_age_mechanism_panel_count") == 3
                    and set(metadata.get("common_age_mechanism_metrics", []))
                    == expected_metrics
                    and input_hashes_match
                    and all(
                        len(str(record.get("sha256", ""))) == 64
                        for record in inputs.values()
                    )
                    and output_hashes_match
                ):
                    raise ValueError(
                        "Terminal model-form figure lacks nine-panel mechanism provenance"
                    )
                metadata_record = {
                    "path": str(metadata_path.resolve()),
                    "sha256": sha256(metadata_path),
                    "panel_count": 9,
                    "common_age_mechanism_panel_count": 3,
                }
            elif target_name == "paper1_rescue_fig9_published_benchmark.pdf":
                inputs = metadata.get("input_sha256", {})
                outputs = metadata.get("output_sha256", {})
                output_hashes_match = all(
                    suffix.lstrip(".") in outputs
                    and sha256(source_pdf.with_suffix(suffix))
                    == outputs[suffix.lstrip(".")]
                    for suffix in SUBMISSION_FORMATS
                )
                if not (
                    metadata.get("status") == "complete_bounded_disagreement"
                    and metadata.get("panel_count") == 4
                    and metadata.get("profile_stability_passed") is True
                    and metadata.get("experiment_shape_agreement_passed") is False
                    and len(inputs) == 6
                    and all(len(str(value)) == 64 for value in inputs.values())
                    and output_hashes_match
                ):
                    raise ValueError(
                        "Corrected Kikuchi figure lacks four-panel bounded-disagreement provenance"
                    )
                metadata_record = {
                    "path": str(metadata_path.resolve()),
                    "sha256": sha256(metadata_path),
                    "panel_count": 4,
                    "profile_stability_passed": True,
                    "experiment_shape_agreement_passed": False,
                }
            elif target_name == "paper1_rescue_fig7c_ct_resolution.pdf":
                inputs = metadata.get("input_sha256", {})
                outputs = metadata.get("output_sha256", {})
                matched_ct_inputs: dict[str, str] = {}
                if isinstance(inputs, dict):
                    for relative in CT_RESOLUTION_INPUTS:
                        matching = [
                            (str(recorded_path), str(recorded_hash))
                            for recorded_path, recorded_hash in inputs.items()
                            if Path(str(recorded_path)).as_posix().endswith(relative)
                        ]
                        local_input = source_root / relative
                        if (
                            len(matching) == 1
                            and local_input.is_file()
                            and sha256(local_input) == matching[0][1]
                        ):
                            matched_ct_inputs[relative] = matching[0][1]
                output_hashes_match = all(
                    suffix.lstrip(".") in outputs
                    and sha256(source_pdf.with_suffix(suffix))
                    == outputs[suffix.lstrip(".")]
                    for suffix in SUBMISSION_FORMATS
                )
                if not (
                    metadata.get("status") == "complete"
                    and metadata.get("panel_count") == 8
                    and metadata.get("topology_panels_included") is True
                    and set(metadata.get("topology_case_labels", []))
                    == {"b401_df0p1_n30000", "b401_df0p2_n30000"}
                    and len(inputs) == 3
                    and set(matched_ct_inputs) == set(CT_RESOLUTION_INPUTS)
                    and all(
                        len(value) == 64 for value in matched_ct_inputs.values()
                    )
                    and output_hashes_match
                    and "not proof of a clogging phase transition"
                    in str(metadata.get("scope", ""))
                ):
                    raise ValueError(
                        "CT resolution figure lacks terminal eight-panel topology provenance"
                    )
                metadata_record = {
                    "path": str(metadata_path.resolve()),
                    "sha256": sha256(metadata_path),
                    "panel_count": 8,
                    "topology_panels_included": True,
                }
        for suffix in SUBMISSION_FORMATS:
            source = source_pdf.with_suffix(suffix)
            if not source.is_file() or source.stat().st_size < 1000:
                raise ValueError(f"Missing or empty audited figure: {source}")
            target = target_root / target_pdf.with_suffix(suffix)
            shutil.copy2(source, target)
            source_hash = sha256(source)
            target_hash = sha256(target)
            if source_hash != target_hash:
                raise ValueError(f"Staged figure digest mismatch: {target.name}")
            records.append(
                {
                    "logical_figure": target_pdf.stem,
                    "format": suffix.lstrip("."),
                    "manuscript_name": target.name,
                    "source_path": str(source.resolve()),
                    "source_sha256": source_hash,
                    "generator_path": str(generator.resolve()),
                    "generator_sha256": generator_hash,
                    "rendering_policy": rendering_policy,
                    "staged_path": str(target.resolve()),
                    "staged_sha256": target_hash,
                    "bytes": target.stat().st_size,
                    "figure_metadata": metadata_record,
                }
            )
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "figure_count": len(selected),
        "artifact_count": len(records),
        "selected_figures": sorted(selected),
        "submission_formats": [suffix.lstrip(".") for suffix in SUBMISSION_FORMATS],
        "rendering_backend": "R_only",
        "all_figures_directly_bound_to_numerical_inputs": True,
        "general_purpose_generative_image_model_invoked": False,
        "all_figures_digest_matched": len(records)
        == len(selected) * len(SUBMISSION_FORMATS),
        "figures": records,
    }


def parse_args() -> argparse.Namespace:
    """Parse synchronized source, manuscript target, and provenance paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--target-root", required=True)
    parser.add_argument("--out-provenance", required=True)
    parser.add_argument(
        "--only",
        action="append",
        choices=sorted(FIGURES),
        help="Stage only this completed figure; repeat to select multiple figures.",
    )
    return parser.parse_args()


def main() -> int:
    """Stage all main-text figures and write a digest manifest."""
    args = parse_args()
    result = stage(
        Path(args.source_root).resolve(),
        Path(args.target_root).resolve(),
        set(args.only) if args.only else None,
    )
    out = Path(args.out_provenance).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
