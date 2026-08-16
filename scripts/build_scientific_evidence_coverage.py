#!/usr/bin/env python3
"""Build a claim-level coverage map for Paper 1 scientific evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


VALID_STATES = {
    "complete",
    "numerically_fixed_release_pending",
    "terminal_result_pending",
    "running",
}

EXPECTED_DESCRIPTOR_MODELS = {
    "intercept_only",
    "size_only",
    "velocity_only",
    "force_ratio_only",
    "pore_transit_stokes_only",
    "force_plus_geometry",
    "size_velocity_interaction",
}

MECHANISM_R_SOURCE_PATHS = {
    "k1_stagewise_table": "results/production/stagewise_penetration_equal_count/stagewise_penetration_selection.csv",
    "k1_stagewise_summary": "results/production/stagewise_penetration_equal_count/stagewise_penetration_selection.json",
    "k2_static_geometry_table": "results/production/static_geometry_transfer_df0p2/static_geometry_transfer_metrics.csv",
    "k2_static_geometry_summary": "results/production/static_geometry_transfer_df0p2/static_geometry_transfer_summary.json",
    "k3_ct_metrics": "results/production/equal_volume_independent_ct/summary/equal_volume_independent_ct_metrics.csv",
    "k3_ct_paired": "results/production/equal_volume_independent_ct/summary/equal_volume_independent_ct_paired.csv",
    "k3_ct_summary": "results/production/equal_volume_independent_ct/summary/equal_volume_independent_ct_summary.json",
    "k4_stage_survival": "results/production/terminal_zero_breakthrough_pair/terminal_zero_breakthrough_pair_stage_survival.csv",
    "k4_pathway_metrics": "results/production/terminal_zero_breakthrough_pair/terminal_zero_breakthrough_pair_pathway_metrics.csv",
    "k4_summary": "results/production/terminal_zero_breakthrough_pair/terminal_zero_breakthrough_pair_summary.json",
}

MODEL_FORM_SOURCE_PATHS = {
    "finite_terms": (
        "results/production/model_form_physics/terminal_finite_re_terms.csv"
    ),
    "vector_terms": (
        "results/production/model_form_physics/terminal_vector_stokes_terms.csv"
    ),
    "dynamic_motion": (
        "results/production/model_form_physics/terminal_dynamic_bed_motion.csv"
    ),
    "finite_paired": (
        "results/production/finite_re/finite_re_drag_paired_differences.csv"
    ),
    "vector_paired": (
        "results/production/vector_stokes/"
        "vector_stokes_drag_paired_differences.csv"
    ),
    "dynamic_paired": (
        "results/production/dynamic_bed/dynamic_bed_paired_differences.csv"
    ),
    "finite_landmark": (
        "results/production/finite_re/finite_re_landmark_mechanisms_summary.csv"
    ),
    "vector_landmark": (
        "results/production/vector_stokes/"
        "vector_stokes_landmark_mechanisms_summary.csv"
    ),
    "dynamic_landmark": (
        "results/production/dynamic_bed/"
        "dynamic_bed_landmark_mechanisms_summary.csv"
    ),
}

DESCRIPTOR_FIGURE_SOURCE_PATHS = {
    "baseline_matrix": (
        "results/production/open_outlet_evidence/tables/"
        "open_outlet_baseline_matrix.csv"
    ),
    "model_comparison": (
        "results/production/open_outlet_evidence/tables/"
        "mechanistic_model_comparison.json"
    ),
    "near_equal_force_ratio_pairs": (
        "results/production/open_outlet_evidence/tables/"
        "open_outlet_near_equal_fdw_pairs.csv"
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(root: Path, relative: str) -> tuple[Path, dict[str, object]]:
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return path, json.loads(path.read_text(encoding="utf-8"))


def source(path: Path, root: Path) -> dict[str, str]:
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256(path),
    }


def complete_stagewise_comparison_metadata(stagewise: dict[str, object]) -> None:
    """Derive comparison labels added after the frozen K1 result was written."""
    pair = stagewise["pair_comparison"]
    if not isinstance(pair, dict):
        raise ValueError("stagewise pair comparison is invalid")
    small = stagewise[str(pair["smaller_run_id"])]
    large = stagewise[str(pair["larger_run_id"])]
    if not isinstance(small, dict) or not isinstance(large, dict):
        raise ValueError("stagewise case summaries are invalid")
    small_count = int(small["supplied_count"])
    large_count = int(large["supplied_count"])
    small_volume = small_count * float(small["df_over_dp"]) ** 3
    large_volume = large_count * float(large["df_over_dp"]) ** 3
    relative_difference = abs(large_volume - small_volume) / (
        0.5 * (large_volume + small_volume)
    )
    if small_count == large_count:
        basis = "equal_particle_count"
    elif relative_difference <= 1.0e-12:
        basis = "equal_supplied_fine_solid_volume"
    else:
        basis = "unequal_count_and_volume"
    pair.setdefault("comparison_basis", basis)
    pair.setdefault("smaller_supplied_fine_solid_volume_proxy", small_volume)
    pair.setdefault("larger_supplied_fine_solid_volume_proxy", large_volume)
    pair.setdefault("relative_supplied_volume_difference", relative_difference)
    stagewise.setdefault(
        "sampling_scope",
        "Maximum depth and entry are based on saved particle-centre frames; "
        "between-frame excursions are not reconstructed.",
    )


def current_high_loading_runtime(
    root: Path,
    workstation_path: Path,
    workstation: dict[str, object],
) -> tuple[list[Path], dict[str, object]]:
    """Overlay the active df=0.1 cloud checkpoint without promoting P4.

    Terminal scientific status is decided separately by
    ``high_loading_ct_terminal_complete``.  This helper only prevents the
    nonterminal progress display from falling back to an older workstation
    snapshot after the approved EasyCloud continuation became authoritative.
    """
    cases = {
        str(case["run_id"]): {
            "latest_step": int(case["latest_step"]),
            "target_step": int(case["target_step"]),
            "saved_step_fraction": float(case["saved_step_fraction"]),
        }
        for case in workstation["cases"]
    }
    paths = [workstation_path]
    cloud_path = root / "results/reports/p4_easycloud_runtime_current.json"
    if cloud_path.is_file() and cloud_path.stat().st_size > 0:
        cloud_record = json.loads(cloud_path.read_text(encoding="utf-8"))
        cloud = cloud_record.get("cloud", {})
        cloud_step = int(cloud.get("latest_complete_saved_step", -1))
        cloud_target = int(cloud.get("target_step", -1))
        cloud_valid = bool(
            cloud_record.get("schema_version") == 10
            and cloud_record.get("status") == "running"
            and cloud_record.get("healthy") is True
            and int(cloud.get("job_id", -1)) == 18388
            and str(cloud.get("state", "")).upper() == "RUNNING"
            and cloud_target == 25_125_000
            and 20_000_000 < cloud_step <= cloud_target
            and int(cloud.get("complete_all_dump_count", -1))
            == int(cloud.get("complete_type2_named_dump_count", -2))
            and int(cloud.get("latest_complete_atom_count", -1)) == 40_000
            and cloud.get("latest_complete_particle_type_counts")
            == {"1": 10_000, "2": 30_000}
            and int(cloud.get("fatal_signature_count", -1)) == 0
            and int(cloud.get("stderr_bytes", -1)) == 0
        )
        run_id = "paper1_clogging_df0p1_ug0p5_n30000"
        if cloud_valid and cloud_step > cases[run_id]["latest_step"]:
            cases[run_id] = {
                "latest_step": cloud_step,
                "target_step": cloud_target,
                "saved_step_fraction": cloud_step / cloud_target,
            }
            # The monitor rewrites ``p4_easycloud_runtime_current.json`` every
            # five minutes.  Hashing that live file directly would make this
            # coverage record stale even when the scientific state is
            # unchanged.  Preserve the validated checkpoint as a stable,
            # minimal source for this generated coverage map instead.
            stable_path = (
                root
                / "results/reports/"
                "scientific_coverage_p4_runtime_snapshot.json"
            )
            stable_record = {
                "schema_version": 1,
                "status": "validated_nonterminal_runtime_snapshot",
                "scientific_use": "progress_only_not_terminal_p4_evidence",
                "job_id": int(cloud["job_id"]),
                "state": str(cloud["state"]),
                "latest_complete_saved_step": cloud_step,
                "target_step": cloud_target,
                "complete_all_dump_count": int(
                    cloud["complete_all_dump_count"]
                ),
                "complete_type2_named_dump_count": int(
                    cloud["complete_type2_named_dump_count"]
                ),
                "latest_complete_atom_count": int(
                    cloud["latest_complete_atom_count"]
                ),
                "latest_complete_particle_type_counts": cloud[
                    "latest_complete_particle_type_counts"
                ],
                "stderr_bytes": int(cloud["stderr_bytes"]),
                "fatal_signature_count": int(cloud["fatal_signature_count"]),
            }
            stable_path.parent.mkdir(parents=True, exist_ok=True)
            stable_path.write_text(
                json.dumps(stable_record, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            paths.append(stable_path)
    return paths, {
        "active_cases": sum(
            case["latest_step"] < case["target_step"] for case in cases.values()
        ),
        "terminal_cases": sum(
            case["latest_step"] == case["target_step"] for case in cases.values()
        ),
        "saved_step_fraction_by_run": {
            run_id: case["saved_step_fraction"]
            for run_id, case in sorted(cases.items())
        },
        "runtime_snapshot_passed": bool(workstation["passed"]),
        "progress_source": (
            "easycloud_formal_continuation"
            if len(paths) == 2
            else "workstation_runtime_snapshot"
        ),
    }


def validate_model_form_sources(
    root: Path, model: dict[str, object]
) -> list[Path]:
    """Return the nine verified quantitative sources behind the M1 summary."""
    if not (
        model.get("status") == "complete"
        and model.get("backend") == "R_only"
        and int(model.get("panel_count", 0)) == 9
        and isinstance(model.get("input_sha256"), dict)
        and set(model["input_sha256"]) == set(MODEL_FORM_SOURCE_PATHS)
    ):
        raise ValueError("single-factor model-form summary is incomplete")
    source_paths = []
    for source_name, relative_path in MODEL_FORM_SOURCE_PATHS.items():
        source_path = root / relative_path
        record = model["input_sha256"][source_name]
        if not (
            source_path.is_file()
            and source_path.stat().st_size > 0
            and Path(str(record.get("path", ""))).name == source_path.name
            and record.get("sha256") == sha256(source_path)
        ):
            raise ValueError(
                f"single-factor model-form source digest mismatch: {source_name}"
            )
        source_paths.append(source_path)
    return source_paths


def validate_descriptor_figure_sources(
    root: Path, figure_record: dict[str, object]
) -> list[Path]:
    """Return the three verified quantitative sources behind the P2 figure."""
    if not (
        figure_record.get("status") == "complete"
        and figure_record.get("backend") == "R_only"
        and int(figure_record.get("panel_count", 0)) == 3
        and int(figure_record.get("model_count", 0)) == 7
        and int(figure_record.get("baseline_case_count", 0)) == 25
        and isinstance(figure_record.get("input_sha256"), dict)
        and set(figure_record["input_sha256"])
        == set(DESCRIPTOR_FIGURE_SOURCE_PATHS)
    ):
        raise ValueError("descriptor-comparison figure record is incomplete")
    source_paths = []
    for source_name, relative_path in DESCRIPTOR_FIGURE_SOURCE_PATHS.items():
        source_path = root / relative_path
        record = figure_record["input_sha256"][source_name]
        if not (
            source_path.is_file()
            and source_path.stat().st_size > 0
            and Path(str(record.get("path", ""))).name == source_path.name
            and int(record.get("bytes", -1)) == source_path.stat().st_size
            and record.get("sha256") == sha256(source_path)
        ):
            raise ValueError(
                f"descriptor-comparison source digest mismatch: {source_name}"
            )
        source_paths.append(source_path)
    return source_paths


def complete_record(path: Path, expected_status: str = "complete") -> bool:
    """Return whether a terminal completion record has the expected status."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return payload.get("status") == expected_status


def hashed_completion_covers(
    completion_path: Path,
    required_paths: list[Path],
    expected_status: str = "complete",
) -> bool:
    """Require a terminal record to bind every declared nonempty source file."""
    if not complete_record(completion_path, expected_status):
        return False
    try:
        payload = json.loads(completion_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        return False
    if "artifact_count" in payload:
        try:
            if int(payload["artifact_count"]) != len(artifacts):
                return False
        except (TypeError, ValueError):
            return False

    unused_keys = set(artifacts)
    for path in required_paths:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        digest = sha256(path)
        candidates = [
            key
            for key in unused_keys
            if Path(key).name == path.name and artifacts.get(key) == digest
        ]
        if not candidates:
            return False
        local_parts = path.parts

        def common_suffix_length(key: str) -> int:
            remote_parts = Path(key).parts
            count = 0
            for local_part, remote_part in zip(
                reversed(local_parts), reversed(remote_parts)
            ):
                if local_part != remote_part:
                    break
                count += 1
            return count

        selected = max(candidates, key=common_suffix_length)
        unused_keys.remove(selected)
    return True


def high_loading_ct_terminal_complete(
    root: Path,
) -> tuple[bool, list[Path]]:
    """Require terminal CT, resolution and interpreted topology evidence."""
    ct_root = root / "results/production/geometric_clogging"
    clogging_completion = ct_root / "geometric_clogging_postprocess_complete.json"
    clogging_required = [
        ct_root / "geometric_clogging_results.csv",
        ct_root / "ct_resolution_convergence.csv",
        ct_root / "terminal_p4_r_validation.json",
    ]
    p4_cloud_provenance = ct_root / "p4_cloud_continuation_provenance.json"
    p4_source_provenance_valid = True
    if clogging_completion.is_file():
        try:
            completion_payload = json.loads(
                clogging_completion.read_text(encoding="utf-8")
            )
            trajectory_source = completion_payload.get("p4_df0p1_trajectory_source")
            if trajectory_source == "easycloud_checkpoint_continuation":
                clogging_required.append(p4_cloud_provenance)
                cloud_payload = json.loads(
                    p4_cloud_provenance.read_text(encoding="utf-8")
                )
                p4_source_provenance_valid = bool(
                    cloud_payload.get("status")
                    == "complete_cloud_assembled_trajectory_runtime_verified"
                    and cloud_payload.get("runtime_reaudit_required") is False
                    and int(cloud_payload.get("all_frame_count", -1)) == 102
                    and int(cloud_payload.get("type2_frame_count", -1)) == 102
                    and int(cloud_payload.get("checkpoint_step", -1)) == 20_000_000
                    and int(cloud_payload.get("target_step", -1)) == 25_125_000
                )
            elif trajectory_source != "workstation_native":
                p4_source_provenance_valid = False
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            p4_source_provenance_valid = False
    p4_r_validation_valid = False
    if clogging_required[2].is_file():
        try:
            p4_r_validation = json.loads(
                clogging_required[2].read_text(encoding="utf-8")
            )
            p4_r_validation_valid = bool(
                p4_r_validation.get("status")
                == "complete_terminal_p4_r_validation"
                and p4_r_validation.get("backend") == "R_only"
                and p4_r_validation.get("terminal_mode") is True
                and p4_r_validation.get("all_checks_passed") is True
                and int(p4_r_validation.get("check_count", 0)) >= 10
            )
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            p4_r_validation_valid = False
    topology_root = ct_root / "high_loading_topology_resolution"
    topology_completion = topology_root / "high_loading_topology_complete.json"
    topology_required = [
        topology_root / case / filename
        for case in ("df0p1_n30000", "df0p2_n30000")
        for filename in (
            "ct_topology_resolution.csv",
            "ct_grid_phase_sensitivity.json",
        )
    ]
    interpretation_root = ct_root / "high_loading_topology_interpretation"
    interpretation_completion = (
        interpretation_root / "high_loading_topology_interpretation_complete.json"
    )
    interpretation_numerical_required = [
        interpretation_root / "high_loading_topology_resolution_comparison.csv",
        interpretation_root / "high_loading_topology_interpretation.json",
    ]
    interpretation_required = [
        *interpretation_numerical_required,
        ct_root / "ct_resolution_convergence_binding.json",
    ]
    temporal_root = ct_root / "high_loading_terminal_temporal"
    temporal_completion = temporal_root / "TERMINAL_HIGH_LOADING_TEMPORAL_COMPLETE.json"
    temporal_required = [
        temporal_root / "temporal_summary/high_loading_ct_temporal_scan_current.csv",
        temporal_root / "temporal_summary/high_loading_ct_temporal_scan_current.json",
        temporal_root / "postfeed_particle_kinematics/postfeed_particle_kinematics_cases.csv",
        temporal_root / "postfeed_particle_kinematics/postfeed_particle_kinematics_summary.json",
        temporal_root / "postfeed_particle_kinematics/high_loading_postfeed_volume_balance_fragment.tex",
        temporal_root / "postfeed_particle_kinematics/high_loading_postfeed_mechanism_conclusion.tex",
        temporal_root / "postfeed_particle_kinematics/high_loading_postfeed_mechanism_abstract.tex",
        temporal_root / "postfeed_domain_occupation/postfeed_rearrangement_summary.json",
        temporal_root / "postfeed_domain_occupation/postfeed_rearrangement_metrics.csv",
        temporal_root / "postfeed_domain_occupation/postfeed_rearrangement_intervals.csv",
        temporal_root / "figure/terminal_high_loading_ct_temporal_diagnostic.pdf",
        temporal_root / "figure/terminal_high_loading_ct_temporal_diagnostic.svg",
    ]
    passed = bool(
        hashed_completion_covers(clogging_completion, clogging_required)
        and p4_source_provenance_valid
        and p4_r_validation_valid
        and hashed_completion_covers(topology_completion, topology_required)
        and hashed_completion_covers(
            interpretation_completion, interpretation_numerical_required
        )
        and complete_record(
            interpretation_required[1],
            "complete_terminal_high_loading_topology_interpretation",
        )
        and (
            hashed_completion_covers(
                temporal_completion,
                temporal_required,
                "complete_terminal_high_loading_temporal_mechanism",
            )
            or hashed_completion_covers(temporal_completion, temporal_required)
        )
        and complete_record(
            temporal_required[3],
            "complete_terminal_postfeed_particle_kinematics",
        )
    )
    # The completion records validate the publication figures and prose
    # fragments above, but the reproducibility package should retain the
    # numerical sources and completion records rather than duplicate every
    # derived image/text export.
    evidence_paths = [
        clogging_completion,
        *clogging_required,
        topology_completion,
        *topology_required,
        interpretation_completion,
        *interpretation_required,
        temporal_completion,
        temporal_required[0],
        temporal_required[1],
        temporal_required[2],
        temporal_required[3],
        temporal_required[7],
        temporal_required[8],
        temporal_required[9],
    ]
    return passed, list(dict.fromkeys(evidence_paths))


def pairwise_model_form_terminal_complete(
    root: Path,
) -> tuple[bool, list[Path]]:
    """Require M2 interactions, parent endpoints and independent R recomputation."""
    pairwise_root = root / "results/production/pairwise_model_form_interactions"
    completion = pairwise_root / "PAIRWISE_MODEL_FORM_INTERACTIONS_COMPLETE.json"
    required = [
        pairwise_root / "pairwise_model_form_metrics.csv",
        pairwise_root / "pairwise_model_form_interactions.csv",
        pairwise_root / "pairwise_model_form_condition_robustness.csv",
        pairwise_root / "pairwise_model_form_interactions_summary.json",
        pairwise_root / "pairwise_model_form_interactions_fragment.tex",
    ]
    parent_integrity = (
        pairwise_root / "PAIRWISE_PARENT_TERMINAL_INTEGRITY.json"
    )
    parent_audits = [
        pairwise_root / "analysis" / family / "sensitivity_runtime_audit.csv"
        for family in (
            "combined_finite_re_full_vector",
            "combined_finite_re_dynamic_bed",
            "combined_full_vector_dynamic_bed",
        )
    ]
    r_validation = (
        pairwise_root / "pairwise_model_form_interactions_r_validation.json"
    )
    r_validation_valid = False
    r_source_paths: list[Path] = []
    if r_validation.is_file() and r_validation.stat().st_size > 0:
        try:
            r_payload = json.loads(r_validation.read_text(encoding="utf-8"))
            input_records = r_payload.get("input_sha256", {})
            primary_names = {
                "metrics",
                "interactions",
                "condition_robustness",
                "summary",
            }
            first_passage = input_records.get("first_passage", {})
            flat_records = {
                name: input_records.get(name) for name in primary_names
            }
            if isinstance(first_passage, dict):
                flat_records.update(
                    {f"first_passage::{name}": record for name, record in first_passage.items()}
                )
            records_valid = bool(
                isinstance(input_records, dict)
                and set(input_records) == primary_names | {"first_passage"}
                and isinstance(first_passage, dict)
                and len(first_passage) == 21
                and all(
                    isinstance(record, dict)
                    and isinstance(record.get("path"), str)
                    and (source_path := root / record["path"]).is_file()
                    and source_path.stat().st_size == int(record.get("bytes", -1))
                    and sha256(source_path) == record.get("sha256")
                    for record in flat_records.values()
                )
            )
            if records_valid:
                r_source_paths = [root / record["path"] for record in flat_records.values()]
            headline = r_payload.get("recomputed", {}).get("headline", {})
            summary_payload = json.loads(required[3].read_text(encoding="utf-8"))
            headline_fields = (
                "pairwise_contrast_count",
                "maximum_absolute_btc_interaction",
                "maximum_absolute_btc_interaction_particle_count",
                "interactions_exceeding_one_particle_btc_resolution",
                "maximum_rmst_interaction_bound_over_horizon",
                "rmst_interactions_with_resolved_direction",
                "btc_interactions_with_particle_level_cancellation",
                "net_zero_btc_interactions_with_particle_identity_rearrangement",
                "maximum_particle_interaction_nonzero_contributor_count",
                "maximum_particle_interaction_cancellation_fraction",
                "btc_contrasts_same_nonzero_sign_all_conditions",
                "btc_contrasts_with_condition_sign_reversal",
                "maximum_single_condition_share_of_total_absolute_btc_count",
                "maximum_absolute_leave_one_condition_out_pooled_btc",
                "rmst_contrasts_same_resolved_direction_all_conditions",
            )
            headlines_match = all(
                field in headline
                and field in summary_payload
                and math.isclose(
                    float(headline[field]),
                    float(summary_payload[field]),
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
                for field in headline_fields
            )
            r_validation_valid = bool(
                r_payload.get("status")
                == "complete_pairwise_model_form_r_validation"
                and r_payload.get("backend") == "R_only"
                and r_payload.get("terminal_mode") is True
                and r_payload.get("mechanism_id") == "M2"
                and int(r_payload.get("check_count", 0)) >= 17
                and r_payload.get("all_checks_passed") is True
                and records_valid
                and headlines_match
            )
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            r_validation_valid = False
    parent_record_valid = False
    if parent_integrity.is_file() and parent_integrity.stat().st_size > 0:
        try:
            parent_payload = json.loads(
                parent_integrity.read_text(encoding="utf-8")
            )
            parent_record_valid = bool(
                parent_payload.get("status")
                == "complete_pairwise_parent_terminal_integrity"
                and parent_payload.get("all_parent_endpoints_complete") is True
                and int(parent_payload.get("parent_count", -1)) == 9
                and parent_payload.get("issues") == []
                and len(parent_payload.get("records", [])) == 9
            )
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            parent_record_valid = False
    passed = bool(
        hashed_completion_covers(completion, required)
        and complete_record(
            required[3],
            "complete_pairwise_model_form_interactions",
        )
        and parent_record_valid
        and hashed_completion_covers(
            parent_integrity,
            parent_audits,
            "complete_pairwise_parent_terminal_integrity",
        )
        and r_validation_valid
    )
    paths = [
        completion,
        *required,
        parent_integrity,
        *parent_audits,
        r_validation,
        *r_source_paths,
    ]
    return passed, list(dict.fromkeys(paths))


def five_case_interplay_terminal_complete(
    root: Path,
) -> tuple[bool, list[Path]]:
    """Require the five-case comparison data and their completion hashes."""
    interplay_root = root / "results/production/geometry_transport_interplay"
    completion = interplay_root / "geometry_transport_interplay_complete.json"
    required = [
        interplay_root / "geometry_transport_interplay_all_cases.csv",
        interplay_root / "geometry_transport_interplay.csv",
        interplay_root / "geometry_transport_interplay.json",
        interplay_root / "geometry_transport_interplay.pdf",
        interplay_root / "geometry_transport_interplay.eps",
        interplay_root / "geometry_transport_interplay.tiff",
        interplay_root / "geometry_transport_interplay.png",
        interplay_root / "geometry_transport_interplay.svg",
        interplay_root / "geometry_transport_interplay_figure_source_data.csv",
        interplay_root / "geometry_transport_interplay_qa.txt",
        interplay_root / "geometry_transport_interplay_r_validation.json",
    ]
    source_paths = {
        "static_accessibility": (
            root
            / "results/production/delaunay_stage2/"
            "delaunay_size_accessibility.csv"
        ),
        "terminal_ct_results": (
            root
            / "results/production/geometric_clogging/"
            "geometric_clogging_results.csv"
        ),
    }
    source_binding_passed = False
    loading_shape_passed = False
    r_figure_passed = False
    if required[2].is_file():
        try:
            summary = json.loads(required[2].read_text(encoding="utf-8"))
            provenance = summary.get("source_provenance", {})
            source_binding_passed = all(
                path.is_file()
                and path.stat().st_size > 0
                and provenance.get(name, {}).get("sha256") == sha256(path)
                for name, path in source_paths.items()
            )
            loading_response = summary.get("loading_response_by_size", {})
            loading_metrics = (
                "in_bed_centre_fraction_of_inserted",
                "max_local_porosity_loss",
                "connectivity_loss",
                "kozeny_carman_viscous_resistance_increase",
            )
            loading_shape_passed = bool(
                int(summary.get("completed_case_count", 0)) == 5
                and summary.get("loading_branch_design_complete") is True
                and set(loading_response) == {"0.10", "0.20"}
                and all(
                    loading_response[size].get("fine_particle_counts")
                    == counts
                    and all(
                        loading_response[size]
                        .get(metric, {})
                        .get("monotonic_direction")
                        in {
                            "constant",
                            "nondecreasing",
                            "nonincreasing",
                            "nonmonotonic",
                        }
                        and len(
                            loading_response[size]
                            .get(metric, {})
                            .get("consecutive_changes", [])
                        )
                        == len(counts) - 1
                        and "not a fitted loading law"
                        in str(
                            loading_response[size]
                            .get(metric, {})
                            .get("scope", "")
                        )
                        for metric in loading_metrics
                    )
                    for size, counts in {
                        "0.10": [3000, 30000],
                        "0.20": [3000, 10000, 30000],
                    }.items()
                )
                and "not fitted loading laws"
                in str(summary.get("loading_shape_scope", ""))
            )
            qa = dict(
                line.split("=", 1)
                for line in required[-2].read_text(encoding="utf-8").splitlines()
                if "=" in line
            )
            r_validation = json.loads(required[-1].read_text(encoding="utf-8"))
            r_render = json.loads(completion.read_text(encoding="utf-8")).get(
                "local_figure_render", {}
            )
            r_figure_passed = bool(
                qa.get("status") == "complete_terminal_k5_figure"
                and qa.get("manuscript_claims_allowed") == "true"
                and qa.get("backend") == "R_only"
                and qa.get("case_count") == "5"
                and qa.get("static_size_level_count") == "2"
                and qa.get("r_loading_shape_validation_passed") == "true"
                and qa.get("r_loading_shape_check_count") == "10"
                and qa.get("r_equal_count_direction_passed") == "true"
                and qa.get("equal_count_direction_classification")
                == summary.get("equal_count_direction", {}).get("classification")
                and math.isclose(
                    float(qa.get("near_matched_pair_intended_relative_loading_mismatch", math.nan)),
                    2.0 / 9.0,
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
                and math.isclose(
                    float(qa.get("near_matched_pair_achieved_relative_loading_mismatch", math.nan)),
                    2.0 / 9.0,
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
                and qa.get("near_matched_pair_insertion_completion_fraction") == "1,1"
                and r_render.get("backend") == "R_only"
                and r_render.get("terminal_mode") is True
                and int(r_render.get("loading_shape_check_count", 0)) == 10
                and r_render.get("equal_count_direction_passed") is True
                and r_render.get("equal_count_direction_classification")
                == summary.get("equal_count_direction", {}).get("classification")
                and r_validation.get("status")
                == "complete_terminal_k5_r_validation"
                and r_validation.get("backend") == "R_only"
                and r_validation.get("terminal_mode") is True
                and r_validation.get("all_loading_shape_checks_passed") is True
                and r_validation.get("equal_count_direction_passed") is True
                and r_validation.get("equal_count_direction", {}).get("classification")
                == summary.get("equal_count_direction", {}).get("classification")
                and int(r_validation.get("loading_shape_check_count", 0)) == 10
                and r_render.get("independent_r_validation_sha256")
                == sha256(required[-1])
            )
        except (
            json.JSONDecodeError,
            OSError,
            AttributeError,
            TypeError,
            ValueError,
        ):
            source_binding_passed = False
            loading_shape_passed = False
            r_figure_passed = False
    passed = bool(
        hashed_completion_covers(completion, required)
        and complete_record(
            required[2],
            "complete_loading_branch_geometry_transport_interplay",
        )
        and source_binding_passed
        and loading_shape_passed
        and r_figure_passed
    )
    # Validate every rendered format above, while exposing only numerical
    # source data, the independent R result and the completion record as the
    # portable scientific evidence set.
    evidence_paths = [
        completion,
        required[0],
        required[1],
        required[2],
        required[8],
        required[10],
        *source_paths.values(),
    ]
    return passed, evidence_paths


def main_transport_terminal_complete(
    root: Path, progress: dict[str, object]
) -> tuple[bool, list[Path]]:
    """Require endpoints, final per-case checks and a finished synthesis."""
    results = root / "results/production/rescue_open_transport_results.csv"
    formal = (
        root
        / "results/production/formal_case_gates/formal_case_gate_audit.json"
    )
    provenance = (
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_synthesis_input_provenance.json"
    )
    completion = (
        root
        / "results/production/main_transport_postprocess_complete.json"
    )
    paths = [results, formal, provenance, completion]
    if int(progress.get("completed_case_count", 0)) != 35:
        return False, paths
    if not all(path.is_file() and path.stat().st_size > 0 for path in paths):
        return False, paths
    try:
        with results.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        gate = json.loads(formal.read_text(encoding="utf-8"))
        source_data = json.loads(provenance.read_text(encoding="utf-8"))
        completion_data = json.loads(completion.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False, paths
    statuses = {str(row.get("status", "")) for row in rows}
    source_cases = source_data.get("cases", {})
    passed = bool(
        len(rows) == 35
        and statuses.issubset({"complete", "complete_at_analysis_horizon"})
        and gate.get("all_35_formal_case_gates_passed") is True
        and int(gate.get("case_count", 0)) == 35
        and int(gate.get("passed_case_count", 0)) == 35
        and source_data.get("status") == "complete_terminal_synthesis_sources"
        and int(source_data.get("case_count", 0)) == 35
        and int(source_data.get("expected_case_count", 0)) == 35
        and isinstance(source_cases, dict)
        and len(source_cases) == 35
        and completion_data.get("status") == "complete"
    )
    return passed, paths


def descriptor_release_complete(model_path: Path, claims_path: Path) -> bool:
    """Validate the seven-model final release against its generated schema."""
    if not all(
        path.is_file() and path.stat().st_size > 0
        for path in (model_path, claims_path)
    ):
        return False
    try:
        models = json.loads(model_path.read_text(encoding="utf-8"))
        claims = json.loads(claims_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    if not isinstance(models, list) or not isinstance(claims, dict):
        return False
    model_names = {
        str(model.get("model", ""))
        for model in models
        if isinstance(model, dict)
    }
    ranked = claims.get("model_ranking_by_case_loocv_rmse", [])
    ranked_names = {
        str(item.get("model", ""))
        for item in ranked
        if isinstance(item, dict)
    }
    return bool(
        len(models) == 7
        and model_names == EXPECTED_DESCRIPTOR_MODELS
        and all(
            isinstance(model, dict)
            and "rmse_loocv_btc" in model
            and "held_out_size_level_cv" in model
            and "held_out_velocity_level_cv" in model
            for model in models
        )
        and int(claims.get("baseline_cases", 0)) == 25
        and len(ranked) == 7
        and ranked_names == EXPECTED_DESCRIPTOR_MODELS
        and claims.get("manuscript_claims_allowed") is not False
        and claims.get("status") != "partial_insufficient_for_manuscript_claims"
    )


def coverage_status(items: list[dict[str, object]]) -> str:
    """Return the final status only when every declared group is complete."""
    return (
        "paper1_scientific_evidence_coverage_complete"
        if items and all(item.get("state") == "complete" for item in items)
        else "paper1_scientific_evidence_coverage_in_progress"
    )


def require_completed_benchmark_r_validation(
    validation: dict[str, object], benchmark_r: dict[str, object]
) -> None:
    """Require the Python benchmark headlines to match the R recomputation."""
    headline = validation.get("headline_metrics", {})
    orifice = headline.get("single_orifice", {})
    packed = headline.get("packed_bed_dispersion", {})
    recomputed = benchmark_r.get("recomputed", {})
    r_orifice = recomputed.get("single_orifice", {})
    r_packed = recomputed.get("packed_bed_dispersion", {})
    pairs = (
        (orifice.get("predicted_mean_s"), r_orifice.get("predicted_mean_s")),
        (orifice.get("observed_mean_s"), r_orifice.get("observed_mean_s")),
        (orifice.get("rmse_s"), r_orifice.get("rmse_s")),
        (orifice.get("position_pearson_r"), r_orifice.get("pearson_r")),
        (packed.get("correlation"), r_packed.get("correlation")),
        (
            packed.get("range_normalized_rmse"),
            r_packed.get("range_normalized_rmse"),
        ),
    )
    valid = bool(
        benchmark_r.get("status") == "complete_benchmarks_r_validation"
        and benchmark_r.get("backend") == "R_only"
        and benchmark_r.get("terminal_mode") is True
        and int(benchmark_r.get("check_count", 0)) >= 27
        and benchmark_r.get("all_checks_passed") is True
        and all(
            left is not None
            and right is not None
            and math.isclose(
                float(left), float(right), rel_tol=0.0, abs_tol=1.0e-12
            )
            for left, right in pairs
        )
        and bool(packed.get("amplitude_criterion_met"))
        is bool(r_packed.get("amplitude_criterion_met"))
    )
    if not valid:
        raise ValueError(
            "benchmark scientific coverage differs from the independent R recomputation"
        )


def require_completed_mechanism_r_validation(
    root: Path,
    stagewise: dict[str, object],
    static: dict[str, object],
    ct: dict[str, object],
    terminal_pair: dict[str, object],
    mechanism_r: dict[str, object],
) -> None:
    """Require K1--K4 headline quantities to match the independent R checks."""
    recomputed = mechanism_r.get("recomputed", {})
    reported_stage_ratios = [
        float(value)
        for value in stagewise["pair_comparison"][
            "larger_to_smaller_stage_fraction_ratio"
        ].values()
        if value is not None
    ]
    r_stage_ratios = [float(value) for value in recomputed.get("k1_finite_stage_ratio", [])]
    r_static_auc = sorted(
        float(value)
        for value in recomputed.get(
            "k2_combined_static_geometry_held_out_auc", []
        )
    )
    ct_means = {
        name: float(values["mean"])
        for name, values in ct["paired_ratio_statistics"].items()
    }
    r_ct_means = {
        name: float(value)
        for name, value in recomputed.get("k3_paired_ratio_means", {}).items()
    }
    input_records = mechanism_r.get("input_sha256", {})
    source_hashes_match = bool(
        set(input_records) == set(MECHANISM_R_SOURCE_PATHS)
        and all(
            isinstance(input_records[name], dict)
            and input_records[name].get("path") == relative
            and (source_path := root / relative).is_file()
            and int(input_records[name].get("bytes", -1))
            == source_path.stat().st_size
            and input_records[name].get("sha256") == sha256(source_path)
            for name, relative in MECHANISM_R_SOURCE_PATHS.items()
        )
    )
    valid = bool(
        mechanism_r.get("status") == "complete_mechanisms_r_validation"
        and mechanism_r.get("backend") == "R_only"
        and mechanism_r.get("terminal_mode") is True
        and mechanism_r.get("mechanism_ids") == ["K1", "K2", "K3", "K4"]
        and int(mechanism_r.get("check_count", 0)) >= 25
        and mechanism_r.get("all_checks_passed") is True
        and source_hashes_match
        and len(reported_stage_ratios) == len(r_stage_ratios) == 7
        and all(
            math.isclose(left, right, rel_tol=0.0, abs_tol=1.0e-12)
            for left, right in zip(reported_stage_ratios, r_stage_ratios)
        )
        and len(r_static_auc) == 2
        and math.isclose(
            min(r_static_auc),
            float(static["combined_static_geometry_held_out_auc_min"]),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        and math.isclose(
            max(r_static_auc),
            float(static["combined_static_geometry_held_out_auc_max"]),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        and ct_means.keys() == r_ct_means.keys()
        and all(
            math.isclose(ct_means[name], r_ct_means[name], rel_tol=0.0, abs_tol=1.0e-12)
            for name in ct_means
        )
        and int(recomputed.get("k4_terminal_survival_rows", 0))
        == len(terminal_pair["stage_survival"])
        and int(recomputed.get("k4_pathway_metric_rows", 0))
        == len(terminal_pair["deep_pathway_metrics"])
    )
    if not valid:
        raise ValueError(
            "mechanism scientific coverage differs from the independent R recomputation"
        )


def build_coverage(root: Path) -> dict[str, object]:
    """Build the current evidence map from authoritative local results."""
    validation_path, validation = load_json(
        root,
        "results/production/validation_summary/validation_results_summary.json",
    )
    validation_csv = (
        root
        / "results/production/validation_summary/validation_results_summary.csv"
    )
    with validation_csv.open(encoding="utf-8", newline="") as handle:
        validation_rows = {
            row["component"]: row for row in csv.DictReader(handle)
        }
    if validation.get("status") != "complete_quantitative_validation_summary":
        raise ValueError("quantitative validation summary is not complete")
    if int(validation.get("row_count", 0)) != 6:
        raise ValueError("quantitative validation summary must contain six rows")
    benchmark_r_path, benchmark_r = load_json(
        root,
        "results/production/validation_summary/"
        "completed_benchmarks_r_validation.json",
    )
    require_completed_benchmark_r_validation(validation, benchmark_r)
    credibility_path, credibility = load_json(
        root, "results/reports/model_credibility_coverage_current.json"
    )
    if not (
        credibility.get("status") == "complete_model_credibility_coverage"
        and int(credibility.get("component_count", 0)) == 15
        and int(credibility.get("resolved_component_count", 0)) == 15
        and credibility.get("unresolved_component_ids") == []
        and credibility.get("external_comparisons_are_bounded") is True
        and credibility.get("absolute_gas_swept_btc_validated") is False
        and credibility.get("pressure_drop_validated") is False
        and credibility.get("resolved_gas_solid_coupling_validated") is False
    ):
        raise ValueError("model credibility coverage is incomplete or overclaimed")
    kikuchi_digitization_path, kikuchi_digitization = load_json(
        root,
        "results/production/published_benchmark/"
        "kikuchi_digitization_robustness.json",
    )
    if not (
        kikuchi_digitization.get("status")
        == "complete_conservative_digitization_robustness_bound"
        and kikuchi_digitization.get("point_count") == 9
        and kikuchi_digitization.get("acceptance_limit_nrmse") == 0.20
        and float(
            kikuchi_digitization.get(
                "conservative_nrmse_lower_bound", 0.0
            )
        )
        > 0.20
        and kikuchi_digitization.get(
            "amplitude_acceptance_impossible_within_digitization_boxes"
        )
        is True
    ):
        raise ValueError("Kikuchi digitization-robustness bound is incomplete")

    progress_path, progress = load_json(
        root, "results/reports/remote_progress_summary_current.json"
    )
    descriptor_path, descriptor = load_json(
        root,
        "results/partial/completed_transport_preflight_34of35/"
        "precompletion_descriptor_result.json",
    )
    packing_path, packing = load_json(
        root,
        "results/validation/three_regime_packing_repeats/"
        "three_regime_packing_repeat_terminal_audit.json",
    )
    packing_contrasts_path = (
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_packing_uncertainty.csv"
    )
    if not packing_contrasts_path.is_file():
        raise FileNotFoundError(packing_contrasts_path)
    with packing_contrasts_path.open(newline="", encoding="utf-8") as handle:
        packing_contrasts = list(csv.DictReader(handle))
    release_contrasts_path = (
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_release_seed_uncertainty.csv"
    )
    window_contrasts_path = (
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_observation_window_sensitivity.csv"
    )
    criterion_contrasts_path = (
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_criterion_sensitivity.csv"
    )
    reporting_levels_path = (
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_operational_reporting_levels.csv"
    )
    sensitivity_paths = (
        release_contrasts_path,
        window_contrasts_path,
        criterion_contrasts_path,
        reporting_levels_path,
    )
    for path in sensitivity_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    with release_contrasts_path.open(newline="", encoding="utf-8") as handle:
        release_contrasts = list(csv.DictReader(handle))
    with window_contrasts_path.open(newline="", encoding="utf-8") as handle:
        window_contrasts = list(csv.DictReader(handle))
    with criterion_contrasts_path.open(newline="", encoding="utf-8") as handle:
        criterion_contrasts = list(csv.DictReader(handle))
    with reporting_levels_path.open(newline="", encoding="utf-8") as handle:
        reporting_levels = list(csv.DictReader(handle))
    expected_packing_sizes = {0.02, 0.0225, 0.025}
    if not (
        len(packing_contrasts) == 3
        and {float(row["df_over_dp"]) for row in packing_contrasts}
        == expected_packing_sizes
        and all(int(row["n"]) == 3 for row in packing_contrasts)
        and all(float(row["gas_velocity_m_s"]) == 2.0 for row in packing_contrasts)
        and all(float(row["window_s"]) == 0.04 for row in packing_contrasts)
    ):
        raise ValueError(
            "three-regime packing contrasts do not contain the declared "
            "three sizes by three independent beds"
        )
    if not (
        len(release_contrasts) == 1
        and int(release_contrasts[0]["n"]) == 5
        and float(release_contrasts[0]["window_s"]) == 0.04
        and len(window_contrasts) == 3
        and {float(row["window_s"]) for row in window_contrasts}
        == {0.04, 0.08, 0.12}
        and all(int(row["n"]) == 3 for row in window_contrasts)
        and len(criterion_contrasts) == 3
        and {int(row["release_seed"]) for row in criterion_contrasts}
        == {401, 501, 601}
        and len(reporting_levels) == 3
        and {
            float(row["btc_reporting_level"]): int(
                row["minimum_unique_outlet_crossings"]
            )
            for row in reporting_levels
        }
        == {0.005: 15, 0.01: 30, 0.02: 60}
        and all(
            row["reporting_level_nesting_passed"] == "True"
            and row["first_reached_time_interval_censoring_complete"] == "True"
            for row in reporting_levels
        )
    ):
        raise ValueError(
            "release, observation-window or reporting-level sensitivity "
            "tables do not contain the declared completed design"
        )
    model_path, model = load_json(
        root,
        "results/production/model_form_physics/"
        "terminal_model_form_sensitivity.json",
    )
    model_source_paths = validate_model_form_sources(root, model)
    pairwise_path, pairwise = load_json(
        root, "results/reports/pairwise_model_form_progress_current.json"
    )
    high_loading_path, high_loading = load_json(
        root, "results/validation/high_loading_runtime_health.json"
    )
    high_loading_runtime_paths, high_loading_runtime = (
        current_high_loading_runtime(root, high_loading_path, high_loading)
    )
    stagewise_path, stagewise = load_json(
        root,
        "results/production/stagewise_penetration_equal_count/"
        "stagewise_penetration_selection.json",
    )
    complete_stagewise_comparison_metadata(stagewise)
    static_path, static = load_json(
        root,
        "results/production/static_geometry_transfer_df0p2/"
        "static_geometry_transfer_summary.json",
    )
    ct_path, ct = load_json(
        root,
        "results/production/equal_volume_independent_ct/summary/"
        "equal_volume_independent_ct_summary.json",
    )
    terminal_pair_path, terminal_pair = load_json(
        root,
        "results/production/terminal_zero_breakthrough_pair/"
        "terminal_zero_breakthrough_pair_summary.json",
    )
    mechanism_r_path, mechanism_r = load_json(
        root,
        "results/production/validation_summary/"
        "completed_mechanisms_r_validation.json",
    )
    require_completed_mechanism_r_validation(
        root, stagewise, static, ct, terminal_pair, mechanism_r
    )
    common_age_time_path, common_age_time = load_json(
        root,
        "results/production/common_age_time_sensitivity/summary/"
        "open_outlet_common_age_time_sensitivity.json",
    )
    pathway_score_path, pathway_score = load_json(
        root,
        "results/production/common_age_time_sensitivity/pathway_score/"
        "open_outlet_common_age_pathway_score.json",
    )
    pathway_score_leave_one_out_path = (
        root
        / "results/production/common_age_time_sensitivity/pathway_score/"
        "open_outlet_common_age_pathway_score_leave_one_feature_out.csv"
    )
    pathway_score_leave_one_out_hash_matches = bool(
        pathway_score_leave_one_out_path.is_file()
        and sha256(pathway_score_leave_one_out_path)
        == pathway_score.get("leave_one_feature_out_csv_sha256")
    )
    pathway_score_leave_one_out_summary = pathway_score.get(
        "leave_one_feature_out_summary", []
    )
    wall_geometry_path, wall_geometry = load_json(
        root,
        "results/production/open_outlet_evidence/tables/"
        "open_outlet_wall_geometry_enrichment.json",
    )
    wall_void_path, wall_void = load_json(
        root,
        "results/production/open_outlet_evidence/tables/"
        "open_outlet_wall_void_area_enrichment.json",
    )
    directional_wall_path, directional_wall = load_json(
        root,
        "results/production/open_outlet_evidence/tables/"
        "open_outlet_directional_wall_enrichment.json",
    )
    directional_wall_primary_path = (
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_directional_wall_enrichment_primary.csv"
    )
    top_lid_continuity_path, top_lid_continuity = load_json(
        root,
        "results/production/open_outlet_evidence/tables/"
        "open_outlet_top_lid_upstream_continuity.json",
    )
    top_lid_continuity_output_paths = {
        "events": (
            root
            / "results/production/open_outlet_evidence/tables/"
            "open_outlet_top_lid_upstream_continuity_events.csv"
        ),
        "conditions": (
            root
            / "results/production/open_outlet_evidence/tables/"
            "open_outlet_top_lid_upstream_continuity_conditions.csv"
        ),
        "leave_one_condition_out": (
            root
            / "results/production/open_outlet_evidence/tables/"
            "open_outlet_top_lid_upstream_continuity_loro.csv"
        ),
    }
    top_lid_multiframe_path, top_lid_multiframe = load_json(
        root,
        "results/production/open_outlet_evidence/tables/"
        "open_outlet_top_lid_multiframe_persistence.json",
    )
    top_lid_multiframe_output_paths = {
        "history": (
            root
            / "results/production/open_outlet_evidence/tables/"
            "open_outlet_top_lid_multiframe_history.csv"
        ),
        "events": (
            root
            / "results/production/open_outlet_evidence/tables/"
            "open_outlet_top_lid_multiframe_events.csv"
        ),
        "fixed_lags": (
            root
            / "results/production/open_outlet_evidence/tables/"
            "open_outlet_top_lid_multiframe_fixed_lags.csv"
        ),
        "conditions": (
            root
            / "results/production/open_outlet_evidence/tables/"
            "open_outlet_top_lid_multiframe_conditions.csv"
        ),
    }
    release_position_memory_path, release_position_memory = load_json(
        root,
        "results/production/open_outlet_evidence/tables/"
        "open_outlet_release_position_memory.json",
    )
    release_position_memory_output_paths = {
        "events": (
            root
            / "results/production/open_outlet_evidence/tables/"
            "open_outlet_release_position_memory_events.csv"
        ),
        "conditions": (
            root
            / "results/production/open_outlet_evidence/tables/"
            "open_outlet_release_position_memory_conditions.csv"
        ),
        "wall_reference": (
            root
            / "results/production/open_outlet_evidence/tables/"
            "open_outlet_release_position_memory_wall_reference.csv"
        ),
        "leave_one_condition_out": (
            root
            / "results/production/open_outlet_evidence/tables/"
            "open_outlet_release_position_memory_loro.csv"
        ),
        "z_percentile_threshold_sensitivity": (
            root
            / "results/production/open_outlet_evidence/tables/"
            "open_outlet_release_position_memory_threshold_sensitivity.csv"
        ),
    }
    endpoint_wall_convergence_path, endpoint_wall_convergence = load_json(
        root,
        "results/production/open_outlet_evidence/tables/"
        "open_outlet_endpoint_wall_convergence.json",
    )
    endpoint_wall_convergence_output_paths = {
        name: (
            root
            / "results/production/open_outlet_evidence/tables/"
            f"open_outlet_endpoint_wall_convergence_{name}.csv"
        )
        for name in ("events", "classes", "walls", "conditions")
    }
    baseline_matrix_path = (
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_baseline_matrix.csv"
    )
    baseline_r_validation_path, baseline_r_validation = load_json(
        root,
        "results/production/open_outlet_evidence/figures/"
        "open_outlet_btc_matrix_r_validation.json",
    )
    baseline_r_validation_complete = bool(
        baseline_r_validation.get("status")
        == "complete_baseline_parameter_scan_r_validation"
        and baseline_r_validation.get("backend") == "R_only"
        and baseline_r_validation.get("terminal_mode") is True
        and int(baseline_r_validation.get("case_count", 0)) == 25
        and int(baseline_r_validation.get("check_count", 0)) >= 18
        and baseline_r_validation.get("all_checks_passed") is True
    )
    wall_void_resolution_path = (
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_wall_void_area_resolution.csv"
    )
    wall_void_condition_path = (
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_wall_void_condition_consistency.csv"
    )
    wall_void_bed_path, wall_void_bed = load_json(
        root,
        "results/production/open_outlet_evidence/tables/"
        "open_outlet_wall_void_three_bed_sensitivity.json",
    )
    cross_bed_replication_path, cross_bed_replication = load_json(
        root,
        "results/production/open_outlet_evidence/tables/"
        "open_outlet_cross_bed_replication_sufficiency.json",
    )
    wall_event_path = (
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_wall_void_first_passage_events.csv"
    )
    wall_mechanism_path, wall_mechanism = load_json(
        root,
        "results/production/open_outlet_evidence/figures/"
        "open_outlet_wall_void_mechanism.json",
    )
    wall_mechanism_pdf_path = (
        root
        / "results/production/open_outlet_evidence/figures/"
        "open_outlet_wall_void_mechanism.pdf"
    )
    with baseline_matrix_path.open(encoding="utf-8", newline="") as handle:
        baseline_rows = list(csv.DictReader(handle))
    with wall_void_resolution_path.open(encoding="utf-8", newline="") as handle:
        wall_void_resolution_rows = list(csv.DictReader(handle))
    with wall_void_condition_path.open(encoding="utf-8", newline="") as handle:
        wall_void_condition_rows = list(csv.DictReader(handle))
    with wall_event_path.open(encoding="utf-8", newline="") as handle:
        wall_event_rows = list(csv.DictReader(handle))
    bed_hashes = {
        row.get("bed_data_sha256", "")
        for row in baseline_rows
        if len(row.get("bed_data_sha256", "")) == 64
    }
    wall_void_one = next(
        (
            row
            for row in wall_void.get("primary_bands", [])
            if float(row.get("wall_band_dp", -1.0)) == 1.0
        ),
        {},
    )
    wall_void_convergence_one = next(
        (
            row
            for row in wall_void.get("resolution_convergence", [])
            if float(row.get("wall_band_dp", -1.0)) == 1.0
        ),
        {},
    )
    wall_void_condition_summaries = {
        float(row.get("wall_band_dp", -1.0)): row
        for row in wall_void.get("condition_consistency", [])
        if isinstance(row, dict)
    }
    wall_void_bed_summaries = {
        float(row.get("wall_band_dp", -1.0)): row
        for row in wall_void_bed.get("bands", [])
        if isinstance(row, dict)
    }
    directional_top_half = next(
        (
            row
            for row in directional_wall.get("primary", [])
            if row.get("wall") == "z_high"
            and float(row.get("wall_band_dp", -1.0)) == 0.5
        ),
        {},
    )
    directional_top_one = next(
        (
            row
            for row in directional_wall.get("primary", [])
            if row.get("wall") == "z_high"
            and float(row.get("wall_band_dp", -1.0)) == 1.0
        ),
        {},
    )
    wall_event_source_hashes = {
        row.get("source_particle_first_passage_sha256", "")
        for row in wall_event_rows
    }
    wall_mechanism_particle_sources = wall_mechanism.get(
        "particle_first_passage_sources", []
    )
    wall_mechanism_particle_sources_match = bool(
        isinstance(wall_mechanism_particle_sources, list)
        and len(wall_mechanism_particle_sources) == 7
        and {
            str(record.get("sha256", ""))
            for record in wall_mechanism_particle_sources
            if isinstance(record, dict)
        }
        == wall_event_source_hashes
        and all(
            isinstance(record, dict)
            and sha256(
                root
                / "results/partial/completed_transport_preflight_34of35/"
                / "cases"
                / str(record.get("run_id", ""))
                / "particle_first_passage.csv"
            )
            == record.get("sha256")
            for record in wall_mechanism_particle_sources
        )
    )
    wall_void_complete = bool(
        wall_geometry.get("status") == "complete"
        and wall_geometry.get("input_sha256") == sha256(baseline_matrix_path)
        and wall_void.get("status") == "complete"
        and wall_void.get("baseline_runs") == 25
        and wall_void.get("resolved_events") == 42
        and wall_void.get("matrix_sha256") == sha256(baseline_matrix_path)
        and len(bed_hashes) == 1
        and wall_void.get("bed_data_sha256") == next(iter(bed_hashes))
        and wall_void.get("resolutions_um") == [10.0, 5.0, 2.5]
        and wall_void.get("primary_resolution_um") == 2.5
        and directional_wall.get("status")
        == "complete_directional_clean_outlet_wall_enrichment"
        and directional_wall.get("resolved_events") == 42
        and directional_wall.get("matrix_sha256")
        == sha256(baseline_matrix_path)
        and directional_wall.get("event_table_sha256")
        == sha256(wall_event_path)
        and directional_wall.get("bed_data_sha256") == next(iter(bed_hashes))
        and directional_wall.get("primary_resolution_um") == 2.5
        and directional_wall.get("top_wall_summary", {}).get(
            "nearest_top_wall_event_count"
        )
        == 30
        and directional_top_half.get("observed_wall_events") == 26
        and float(
            directional_top_half.get(
                "clean_bed_void_normalized_enrichment", 0.0
            )
        )
        > 1.0
        and directional_top_one.get("observed_wall_events") == 28
        and float(
            directional_top_one.get(
                "clean_bed_void_normalized_enrichment", 0.0
            )
        )
        > 1.0
        and top_lid_continuity.get("status")
        == "complete_predeclared_upstream_top_lid_continuity"
        and top_lid_continuity.get("formal_event_count") == 42
        and top_lid_continuity.get("event_table_sha256")
        == sha256(wall_event_path)
        and top_lid_continuity.get("top_lid_event_count") == 30
        and top_lid_continuity.get(
            "top_lid_events_with_upstream_exposure"
        )
        == 30
        and top_lid_continuity.get("other_wall_event_count") == 12
        and top_lid_continuity.get(
            "other_wall_events_with_upstream_top_lid_exposure"
        )
        == 5
        and top_lid_continuity.get("conditions_with_top_lid_event") == 5
        and top_lid_continuity.get(
            "conditions_with_all_top_lid_events_preexposed"
        )
        == 5
        and all(
            path.is_file()
            and top_lid_continuity.get("outputs", {})
            .get(name, {})
            .get("sha256")
            == sha256(path)
            and top_lid_continuity.get("outputs", {})
            .get(name, {})
            .get("rows")
            == expected_rows
            for name, path, expected_rows in (
                ("events", top_lid_continuity_output_paths["events"], 42),
                (
                    "conditions",
                    top_lid_continuity_output_paths["conditions"],
                    7,
                ),
                (
                    "leave_one_condition_out",
                    top_lid_continuity_output_paths[
                        "leave_one_condition_out"
                    ],
                    7,
                ),
            )
        )
        and top_lid_multiframe.get("status")
        == "complete_saved_frame_top_lid_persistence"
        and top_lid_multiframe.get("schema_version") == 1
        and top_lid_multiframe.get("formal_event_count") == 42
        and top_lid_multiframe.get("event_table", {}).get("sha256")
        == sha256(wall_event_path)
        and top_lid_multiframe.get("top_lid_endpoint", {}).get("event_count")
        == 30
        and top_lid_multiframe.get("other_endpoint", {}).get("event_count")
        == 12
        and top_lid_multiframe.get("top_lid_endpoint", {}).get(
            "events_with_at_least_4_consecutive_recent_pre_frames_within_1dp"
        )
        == 28
        and top_lid_multiframe.get("other_endpoint", {}).get(
            "events_with_at_least_4_consecutive_recent_pre_frames_within_1dp"
        )
        == 5
        and top_lid_multiframe.get("top_lid_endpoint", {}).get(
            "last_pre_frame_within_1df"
        )
        == 2
        and top_lid_multiframe.get("top_lid_endpoint", {}).get(
            "median_consecutive_recent_pre_frames_within_1dp"
        )
        == 37.0
        and top_lid_multiframe.get("top_lid_endpoint", {}).get(
            "median_consecutive_recent_pre_span_within_1dp_s"
        )
        == 0.02916
        and top_lid_multiframe.get(
            "top_lid_conditions_with_majority_at_least_4_consecutive_recent_pre_frames_within_1dp"
        )
        == 5
        and top_lid_multiframe.get(
            "leave_one_condition_out_at_least_4_consecutive_recent_pre_frames_within_1dp_fraction_min"
        )
        == 0.92
        and len(top_lid_multiframe.get("raw_sources", [])) == 7
        and all(
            path.is_file()
            and top_lid_multiframe.get("outputs", {})
            .get(name, {})
            .get("sha256")
            == sha256(path)
            and top_lid_multiframe.get("outputs", {})
            .get(name, {})
            .get("rows")
            == expected_rows
            for name, path, expected_rows in (
                ("history", top_lid_multiframe_output_paths["history"], 1779),
                ("events", top_lid_multiframe_output_paths["events"], 42),
                ("fixed_lags", top_lid_multiframe_output_paths["fixed_lags"], 10),
                ("conditions", top_lid_multiframe_output_paths["conditions"], 5),
            )
        )
        and release_position_memory.get("status")
        == "complete_first_saved_cross_section_memory"
        and release_position_memory.get("schema_version") == 9
        and release_position_memory.get("formal_event_count") == 42
        and release_position_memory.get("event_table_sha256")
        == sha256(wall_event_path)
        and release_position_memory.get("matrix_sha256")
        == sha256(baseline_matrix_path)
        and release_position_memory.get("events_from_upper_z_quartile") == 35
        and release_position_memory.get("top_lid_event_count") == 30
        and release_position_memory.get(
            "top_lid_events_from_upper_z_quartile"
        )
        == 30
        and release_position_memory.get("other_wall_event_count") == 12
        and release_position_memory.get(
            "other_wall_events_from_upper_z_quartile"
        )
        == 5
        and release_position_memory.get("wall_identity_match_count") == 32
        and release_position_memory.get(
            "source_first_observation_lag_unique_values_s"
        )
        == [0.00081]
        and release_position_memory.get(
            "event_first_observation_lag_unique_values_s"
        )
        == [0.00081]
        and release_position_memory.get(
            "all_source_and_event_particles_share_first_observation_lag_bound"
        )
        is True
        and release_position_memory.get(
            "z_percentile_threshold_sensitivity", {}
        ).get("event_count_invariant_from_0p50_through_0p75")
        is True
        and release_position_memory.get(
            "z_percentile_threshold_sensitivity", {}
        ).get("events_above_each_threshold_0p50_through_0p75")
        == 35
        and release_position_memory.get(
            "z_percentile_threshold_sensitivity", {}
        ).get("events_above_0p80")
        == 34
        and release_position_memory.get(
            "z_percentile_threshold_sensitivity", {}
        ).get("top_lid_events_above_0p80")
        == 30
        and release_position_memory.get(
            "top_lid_clearance_focusing", {}
        ).get("events_moved_closer_to_top_lid")
        == 28
        and release_position_memory.get(
            "top_lid_clearance_focusing", {}
        ).get("conditions_with_majority_moving_closer")
        == 5
        and release_position_memory.get(
            "top_lid_clearance_focusing", {}
        ).get("leave_one_condition_out_moved_closer_fraction_range")
        == [0.92, 1.0]
        and release_position_memory.get(
            "top_lid_clearance_focusing", {}
        ).get("first_crossing_within_0p25dp_of_top_lid")
        == 22
        and release_position_memory.get(
            "top_lid_clearance_focusing", {}
        ).get("first_crossing_within_0p5dp_of_top_lid")
        == 26
        and release_position_memory.get(
            "wall_classification_margin_sensitivity", {}
        ).get("top_lid_margin_median_over_dp")
        == 0.7393519410999996
        and release_position_memory.get(
            "wall_classification_margin_sensitivity", {}
        ).get("threshold_rows", [{}, {}, {}, {}])[2].get("retained_event_count")
        == 31
        and release_position_memory.get(
            "wall_classification_margin_sensitivity", {}
        ).get("threshold_rows", [{}, {}, {}, {}])[2].get(
            "retained_top_lid_event_count"
        )
        == 24
        and release_position_memory.get(
            "wall_classification_margin_sensitivity", {}
        ).get("threshold_rows", [{}, {}, {}, {}])[3].get("retained_event_count")
        == 27
        and release_position_memory.get(
            "wall_classification_margin_sensitivity", {}
        ).get("threshold_rows", [{}, {}, {}, {}])[3].get(
            "retained_top_lid_event_count"
        )
        == 23
        and release_position_memory.get(
            "crossing_time_stratification", {}
        ).get("earliest_quartile_inclusive", {}).get("event_count")
        == 8
        and release_position_memory.get(
            "crossing_time_stratification", {}
        ).get("earliest_quartile_inclusive", {}).get("events_moved_closer")
        == 8
        and release_position_memory.get(
            "crossing_time_stratification", {}
        ).get("latest_quartile_inclusive", {}).get("event_count")
        == 10
        and release_position_memory.get(
            "crossing_time_stratification", {}
        ).get("latest_quartile_inclusive", {}).get("events_moved_closer")
        == 9
        and release_position_memory.get("finite_source_randomization", {})
        .get("upper_z_quartile", {})
        .get("exact_one_sided_tail_probability", 1.0)
        < 1.0e-12
        and release_position_memory.get("finite_source_randomization", {})
        .get("wall_identity_match", {})
        .get("exact_one_sided_tail_probability", 1.0)
        < 1.0e-8
        and release_position_memory.get("finite_source_randomization", {})
        .get("arbitrary_cross_condition_dependence_bounds", {})
        .get("upper_z_quartile", {})
        .get("sharp_maximum_one_sided_tail_probability", 1.0)
        < 3.0e-6
        and release_position_memory.get("finite_source_randomization", {})
        .get("arbitrary_cross_condition_dependence_bounds", {})
        .get("wall_identity_match", {})
        .get("sharp_maximum_one_sided_tail_probability", 1.0)
        < 5.0e-4
        and "population-level p-values"
        in release_position_memory.get("finite_source_randomization", {}).get(
            "interpretation_boundary", ""
        )
        and all(
            path.is_file()
            and release_position_memory.get("outputs", {})
            .get(name, {})
            .get("sha256")
            == sha256(path)
            and release_position_memory.get("outputs", {})
            .get(name, {})
            .get("rows")
            == expected_rows
            for name, path, expected_rows in (
                (
                    "events",
                    release_position_memory_output_paths["events"],
                    42,
                ),
                (
                    "conditions",
                    release_position_memory_output_paths["conditions"],
                    7,
                ),
                (
                    "wall_reference",
                    release_position_memory_output_paths["wall_reference"],
                    28,
                ),
                (
                    "leave_one_condition_out",
                    release_position_memory_output_paths[
                        "leave_one_condition_out"
                    ],
                    7,
                ),
                (
                    "z_percentile_threshold_sensitivity",
                    release_position_memory_output_paths[
                        "z_percentile_threshold_sensitivity"
                    ],
                    7,
                ),
            )
        )
        and endpoint_wall_convergence.get("status")
        == "complete_endpoint_conditioned_wall_convergence_control"
        and endpoint_wall_convergence.get("event_count") == 42
        and endpoint_wall_convergence.get("overall", {}).get(
            "events_moved_closer_to_endpoint_wall"
        )
        == 40
        and endpoint_wall_convergence.get("top_lid", {}).get("event_count")
        == 30
        and endpoint_wall_convergence.get("top_lid", {}).get(
            "events_moved_closer_to_endpoint_wall"
        )
        == 28
        and endpoint_wall_convergence.get("other_walls", {}).get(
            "event_count"
        )
        == 12
        and endpoint_wall_convergence.get("other_walls", {}).get(
            "events_moved_closer_to_endpoint_wall"
        )
        == 12
        and endpoint_wall_convergence.get("inputs", {})
        .get("event_table", {})
        .get("sha256")
        == sha256(release_position_memory_output_paths["events"])
        and endpoint_wall_convergence.get("inputs", {})
        .get("wall_reference", {})
        .get("sha256")
        == sha256(release_position_memory_output_paths["wall_reference"])
        and all(
            path.is_file()
            and endpoint_wall_convergence.get("outputs", {})
            .get(name, {})
            .get("sha256")
            == sha256(path)
            and endpoint_wall_convergence.get("outputs", {})
            .get(name, {})
            .get("rows")
            == expected_rows
            for name, path, expected_rows in (
                (
                    "events",
                    endpoint_wall_convergence_output_paths["events"],
                    42,
                ),
                (
                    "classes",
                    endpoint_wall_convergence_output_paths["classes"],
                    2,
                ),
                (
                    "walls",
                    endpoint_wall_convergence_output_paths["walls"],
                    4,
                ),
                (
                    "conditions",
                    endpoint_wall_convergence_output_paths["conditions"],
                    11,
                ),
            )
        )
        and len(wall_void_resolution_rows) == 30
        and {
            float(row["target_resolution_um"])
            for row in wall_void_resolution_rows
        }
        == {2.5, 5.0, 10.0}
        and len(wall_void_condition_rows) == 14
        and {
            float(row["wall_band_dp"]) for row in wall_void_condition_rows
        }
        == {0.5, 1.0}
        and all(
            sum(
                float(row["wall_band_dp"]) == band_dp
                for row in wall_void_condition_rows
            )
            == 7
            for band_dp in (0.5, 1.0)
        )
        and all(
            row["condition_enrichment_above_one"] == "True"
            and float(row["condition_enrichment"]) > 1.0
            for row in wall_void_condition_rows
        )
        and set(wall_void_condition_summaries) == {0.5, 1.0}
        and all(
            int(summary.get("crossing_condition_count", 0)) == 7
            and int(
                summary.get("conditions_with_enrichment_above_one", 0)
            )
            == 7
            and float(summary.get("condition_enrichment_min", 0.0)) > 1.0
            for summary in wall_void_condition_summaries.values()
        )
        and wall_void_bed.get("status")
        == "complete_three_bed_clean_outlet_reference_sensitivity"
        and wall_void_bed.get("matrix_sha256") == sha256(baseline_matrix_path)
        and wall_void_bed.get("bed_count") == 3
        and wall_void_bed.get("crossing_condition_count") == 7
        and wall_void_bed.get("resolved_events_from_b401") == 42
        and wall_void_bed.get("resolution_um") == 2.5
        and set(wall_void_bed_summaries) == {0.5, 1.0}
        and all(
            int(summary.get("bed_count", 0)) == 3
            and float(
                summary.get(
                    "reference_substitution_enrichment_min", 0.0
                )
            )
            > 1.0
            for summary in wall_void_bed_summaries.values()
        )
        and cross_bed_replication.get("status")
        == "insufficient_for_cross_bed_pathway_replication"
        and cross_bed_replication.get("reporting_horizon_s") == 0.04
        and cross_bed_replication.get("case_count_all_three_beds") == 9
        and cross_bed_replication.get("independent_repeat_case_count") == 6
        and cross_bed_replication.get("independent_repeat_particle_count")
        == 18000
        and cross_bed_replication.get(
            "independent_repeat_first_passage_count"
        )
        == 1
        and cross_bed_replication.get(
            "diameters_with_positive_passage_in_two_or_more_beds"
        )
        == 0
        and float(
            wall_void_one.get(
                "clean_bed_accessible_void_area_fraction", -1.0
            )
        )
        > 0.0
        and float(
            wall_void_one.get("clean_bed_void_normalized_enrichment", 0.0)
        )
        > 1.0
        and float(
            wall_void_convergence_one.get(
                "clean_bed_void_normalized_enrichment_range", -1.0
            )
        )
        >= 0.0
        and wall_mechanism.get("status")
        == "complete_formal_baseline_mechanism_figure"
        and wall_mechanism.get("matrix_sha256")
        == sha256(baseline_matrix_path)
        and wall_mechanism.get("wall_result_sha256") == sha256(wall_void_path)
        and wall_mechanism.get("event_table", {}).get("sha256")
        == sha256(wall_event_path)
        and wall_mechanism.get("event_table", {}).get("rows") == 42
        and wall_mechanism.get("condition_table", {}).get("sha256")
        == sha256(wall_void_condition_path)
        and wall_mechanism.get("condition_table", {}).get("rows") == 14
        and wall_mechanism.get("condition_table", {}).get(
            "crossing_conditions"
        )
        == 7
        and wall_mechanism.get("directional_wall_result", {}).get("sha256")
        == sha256(directional_wall_path)
        and wall_mechanism.get("directional_wall_primary_table", {}).get(
            "sha256"
        )
        == sha256(directional_wall_primary_path)
        and wall_mechanism.get("resolved_events") == 42
        and wall_mechanism.get("events_within_0p5dp") == 38
        and wall_mechanism.get("events_within_1dp") == 40
        and len(wall_event_rows) == 42
        and sum(
            row.get("first_crossing_within_0p5dp_of_any_wall") == "True"
            for row in wall_event_rows
        )
        == 38
        and sum(
            row.get("first_crossing_within_1dp_of_any_wall") == "True"
            for row in wall_event_rows
        )
        == 40
        and max(
            float(row["first_crossing_time_s"]) for row in wall_event_rows
        )
        <= 0.0400
        and wall_mechanism.get("figure_outputs", {})
        .get("pdf", {})
        .get("sha256")
        == sha256(wall_mechanism_pdf_path)
        and wall_mechanism_particle_sources_match
    )
    interplay_path, interplay = load_json(
        root,
        "results/partial/geometry_transport_interplay/"
        "geometry_transport_interplay.json",
    )
    main_complete, main_terminal_paths = main_transport_terminal_complete(
        root, progress
    )
    final_model_path = (
        root
        / "results/production/open_outlet_evidence/tables/"
        "mechanistic_model_comparison.json"
    )
    final_claims_path = (
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_audited_claims.json"
    )
    descriptor_complete = bool(
        main_complete
        and descriptor_release_complete(final_model_path, final_claims_path)
    )
    descriptor_source_paths = [
        final_model_path,
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_baseline_matrix.csv",
        root
        / "results/production/open_outlet_evidence/tables/"
        "open_outlet_near_equal_fdw_pairs.csv",
    ]
    descriptor_source_paths = [
        path for path in descriptor_source_paths if path.is_file()
    ]
    descriptor_claims = (
        json.loads(final_claims_path.read_text(encoding="utf-8"))
        if descriptor_complete
        else descriptor
    )
    transport_mechanism_complete = bool(
        main_complete
        and baseline_r_validation_complete
        and common_age_time.get("status") == "complete"
        and common_age_time.get("target_ages_s") == [0.001, 0.0025, 0.005]
        and common_age_time.get("expected_runs") == 11
        and len(common_age_time.get("particle_table_inputs", [])) == 33
        and common_age_time.get("risk_sets_nonincreasing_with_age") is True
        and pathway_score.get("status") == "complete"
        and pathway_score.get("target_ages_s") == [0.001, 0.0025, 0.005]
        and pathway_score.get("expected_runs") == 11
        and len(pathway_score.get("particle_table_inputs", [])) == 33
        and pathway_score.get("score_definition", {}).get("fitting_or_tuning")
        == "none"
        and pathway_score.get("schema_version") == 2
        and len(pathway_score_leave_one_out_summary) == 60
        and "No omission is selected using the outcome"
        in pathway_score.get("leave_one_feature_out_definition", "")
        and pathway_score_leave_one_out_hash_matches
        and wall_void_complete
    )
    clogging_complete, clogging_terminal_paths = (
        high_loading_ct_terminal_complete(root)
    )
    if clogging_complete:
        temporal_completion = json.loads(
            (
                root
                / "results/production/geometric_clogging/"
                "high_loading_terminal_temporal/"
                "TERMINAL_HIGH_LOADING_TEMPORAL_COMPLETE.json"
            ).read_text(encoding="utf-8")
        )
        high_loading_runtime = {
            "active_cases": 0,
            "terminal_cases": 2,
            "saved_step_fraction_by_run": {
                "paper1_clogging_df0p1_ug0p5_n30000": 1.0,
                "paper1_clogging_df0p2_ug0p5_n30000": 1.0,
            },
            "runtime_snapshot_passed": True,
            "progress_source": "terminal_completed_evidence",
            "ct_frame_count": int(temporal_completion["ct_frame_count"]),
            "postfeed_particle_frame_count": int(
                temporal_completion["postfeed_particle_frame_count"]
            ),
            "postfeed_particle_row_count": int(
                temporal_completion["postfeed_particle_row_count"]
            ),
        }
    pairwise_complete, pairwise_terminal_paths = (
        pairwise_model_form_terminal_complete(root)
    )
    pairwise_r_validation = {}
    if pairwise_complete:
        pairwise_r_path = (
            root / "results/production/pairwise_model_form_interactions/"
            "pairwise_model_form_interactions_r_validation.json"
        )
        pairwise_r_validation = json.loads(
            pairwise_r_path.read_text(encoding="utf-8")
        )
    interplay_complete, interplay_terminal_paths = (
        five_case_interplay_terminal_complete(root)
    )
    if interplay_complete:
        _, interplay = load_json(
            root,
            "results/production/geometry_transport_interplay/"
            "geometry_transport_interplay.json",
        )

    def item(
        category: str,
        claim_id: str,
        title: str,
        state: str,
        claim_scope: str,
        paths: list[Path],
        quantitative_status: dict[str, object],
    ) -> dict[str, object]:
        if state not in VALID_STATES:
            raise ValueError(f"invalid evidence state: {state}")
        return {
            "category": category,
            "claim_id": claim_id,
            "title": title,
            "state": state,
            "claim_scope": claim_scope,
            "quantitative_status": quantitative_status,
            "sources": [source(path, root) for path in paths],
        }

    single_orifice = validation_rows["Single pore-throat passage"]
    radial = validation_rows["Packed-bed radial dispersion"]
    pathway_score_leave_one_out_all_runs = {
        target_age: [
            row
            for row in pathway_score_leave_one_out_summary
            if row["target_age_s"] == target_age
            and row["minimum_later_crossed_particles"] == 1
        ]
        for target_age in (0.0025, 0.005)
    }
    pathway_score_leave_one_out_threshold_five = {
        target_age: [
            row
            for row in pathway_score_leave_one_out_summary
            if row["target_age_s"] == target_age
            and row["minimum_later_crossed_particles"] == 5
        ]
        for target_age in (0.0025, 0.005)
    }
    items = [
        item(
            "benchmark",
            "B1",
            "Component-level numerical verification",
            "complete",
            (
                "All 15 model components have direct evidence or an explicit "
                "boundary; none validates absolute BTC or solved pressure drop."
            ),
            [validation_path, validation_csv, credibility_path, benchmark_r_path],
            {
                "quantitative_validation_rows": 6,
                "resolved_model_components": 15,
                "r_benchmark_check_count": int(benchmark_r["check_count"]),
            },
        ),
        item(
            "benchmark",
            "B2",
            "Single pore-throat external comparison",
            "complete",
            "Mean time scale is reproduced while weak position ordering is retained.",
            [validation_path, validation_csv, benchmark_r_path],
            {
                "result": single_orifice["result"],
                "quantitative_outcome": single_orifice["quantitative_outcome"],
                "r_benchmark_check_count": int(benchmark_r["check_count"]),
            },
        ),
        item(
            "benchmark",
            "B3",
            "Packed-bed radial-dispersion external comparison",
            "complete",
            "A reproducible bounded disagreement, not whole-model validation.",
            [
                validation_path,
                validation_csv,
                kikuchi_digitization_path,
                benchmark_r_path,
            ],
            {
                "result": radial["result"],
                "quantitative_outcome": radial["quantitative_outcome"],
                "digitization_robust_nrmse_lower_bound":
                kikuchi_digitization[
                    "conservative_nrmse_lower_bound"
                ],
                "digitization_bound_acceptance_limit":
                kikuchi_digitization["acceptance_limit_nrmse"],
                "r_benchmark_check_count": int(benchmark_r["check_count"]),
            },
        ),
        item(
            "parameter_scan",
            "P1",
            "Complete five-by-five size--velocity matrix and stochastic extensions",
            "complete" if transport_mechanism_complete else "terminal_result_pending",
            (
                "All 35 terminal checks pass; the aggregate response and "
                "42-event outlet-wall mechanism are formally released."
                if transport_mechanism_complete
                else (
                    "All 35 terminal checks and the multi-age pathway comparison "
                    "are required before aggregate mechanism claims."
                )
            ),
            [progress_path]
            + [path for path in main_terminal_paths if path.is_file()]
            + [
                common_age_time_path,
                pathway_score_path,
                pathway_score_leave_one_out_path,
                wall_geometry_path,
                wall_void_path,
                directional_wall_path,
                directional_wall_primary_path,
                top_lid_continuity_path,
                *top_lid_continuity_output_paths.values(),
                top_lid_multiframe_path,
                *top_lid_multiframe_output_paths.values(),
                release_position_memory_path,
                *release_position_memory_output_paths.values(),
                endpoint_wall_convergence_path,
                *endpoint_wall_convergence_output_paths.values(),
                wall_void_resolution_path,
                wall_void_condition_path,
                wall_void_bed_path,
                cross_bed_replication_path,
                wall_event_path,
                baseline_r_validation_path,
            ],
            {
                "completed_cases": int(progress["completed_case_count"]),
                "total_cases": int(progress["case_count"]),
                "fraction_complete": float(progress["fraction_complete"]),
                "r_parameter_scan_check_count": int(
                    baseline_r_validation["check_count"]
                ),
                "common_age_targets_s": common_age_time["target_ages_s"],
                "common_age_particle_table_count": len(
                    common_age_time["particle_table_inputs"]
                ),
                "pathway_score_median_auc": [
                    row["median_auc"]
                    for row in pathway_score["summary"]
                    if row["minimum_later_crossed_particles"] == 1
                ],
                "pathway_score_above_chance_runs": [
                    row["auc_above_chance"]
                    for row in pathway_score["summary"]
                    if row["minimum_later_crossed_particles"] == 1
                ],
                "pathway_score_leave_one_out_median_auc_ranges": {
                    str(target_age): [
                        min(row["median_auc"] for row in rows),
                        max(row["median_auc"] for row in rows),
                    ]
                    for target_age, rows in
                    pathway_score_leave_one_out_all_runs.items()
                },
                "pathway_score_leave_one_out_above_chance_runs": {
                    str(target_age): [
                        row["auc_above_chance"] for row in rows
                    ]
                    for target_age, rows in
                    pathway_score_leave_one_out_all_runs.items()
                },
                "pathway_score_leave_one_out_threshold_five_runs": {
                    str(target_age): [
                        {
                            "runs": row["runs"],
                            "auc_above_chance": row["auc_above_chance"],
                        }
                        for row in rows
                    ]
                    for target_age, rows in
                    pathway_score_leave_one_out_threshold_five.items()
                },
                "wall_void_area_fraction_1dp": wall_void_one[
                    "clean_bed_accessible_void_area_fraction"
                ],
                "wall_void_normalized_enrichment_1dp": wall_void_one[
                    "clean_bed_void_normalized_enrichment"
                ],
                "wall_void_normalized_enrichment_loro_1dp": [
                    wall_void_one[
                        "leave_one_crossing_run_out_enrichment_min"
                    ],
                    wall_void_one[
                        "leave_one_crossing_run_out_enrichment_max"
                    ],
                ],
                "wall_void_normalized_enrichment_resolution_range_1dp":
                wall_void_convergence_one[
                    "clean_bed_void_normalized_enrichment_range"
                ],
                "directional_top_lid": {
                    "nearest_event_count": directional_wall[
                        "top_wall_summary"
                    ]["nearest_top_wall_event_count"],
                    "within_0p5dp_event_count": directional_top_half[
                        "observed_wall_events"
                    ],
                    "within_0p5dp_expected_void_fraction":
                    directional_top_half[
                        "clean_bed_accessible_void_area_fraction"
                    ],
                    "within_0p5dp_enrichment": directional_top_half[
                        "clean_bed_void_normalized_enrichment"
                    ],
                    "within_0p5dp_loro_range": [
                        directional_top_half[
                            "leave_one_crossing_run_out_enrichment_min"
                        ],
                        directional_top_half[
                            "leave_one_crossing_run_out_enrichment_max"
                        ],
                    ],
                    "within_1dp_event_count": directional_top_one[
                        "observed_wall_events"
                    ],
                    "within_1dp_expected_void_fraction":
                    directional_top_one[
                        "clean_bed_accessible_void_area_fraction"
                    ],
                    "within_1dp_enrichment": directional_top_one[
                        "clean_bed_void_normalized_enrichment"
                    ],
                },
                "top_lid_upstream_continuity": {
                    "top_lid_event_count": top_lid_continuity[
                        "top_lid_event_count"
                    ],
                    "top_lid_events_with_upstream_exposure":
                    top_lid_continuity[
                        "top_lid_events_with_upstream_exposure"
                    ],
                    "other_wall_event_count": top_lid_continuity[
                        "other_wall_event_count"
                    ],
                    "other_wall_events_with_upstream_top_lid_exposure":
                    top_lid_continuity[
                        "other_wall_events_with_upstream_top_lid_exposure"
                    ],
                    "conditions_with_top_lid_event": top_lid_continuity[
                        "conditions_with_top_lid_event"
                    ],
                    "conditions_with_all_top_lid_events_preexposed":
                    top_lid_continuity[
                        "conditions_with_all_top_lid_events_preexposed"
                    ],
                    "leave_one_condition_out_fraction_difference_range": [
                        top_lid_continuity[
                            "leave_one_condition_out_exposure_fraction_difference_min"
                        ],
                        top_lid_continuity[
                            "leave_one_condition_out_exposure_fraction_difference_max"
                        ],
                    ],
                },
                "top_lid_multiframe_persistence": {
                    "top_lid_endpoint":
                    top_lid_multiframe["top_lid_endpoint"],
                    "other_endpoint":
                    top_lid_multiframe["other_endpoint"],
                    "condition_count":
                    top_lid_multiframe["top_lid_condition_count"],
                    "conditions_with_majority_four_recent_frames_within_1dp":
                    top_lid_multiframe[
                        "top_lid_conditions_with_majority_at_least_4_consecutive_recent_pre_frames_within_1dp"
                    ],
                    "leave_one_condition_out_four_recent_frames_within_1dp_fraction_range": [
                        top_lid_multiframe[
                            "leave_one_condition_out_at_least_4_consecutive_recent_pre_frames_within_1dp_fraction_min"
                        ],
                        top_lid_multiframe[
                            "leave_one_condition_out_at_least_4_consecutive_recent_pre_frames_within_1dp_fraction_max"
                        ],
                    ],
                    "sampling_scope": top_lid_multiframe["sampling_scope"],
                },
                "release_position_memory": {
                    "events_from_upper_z_quartile":
                    release_position_memory[
                        "events_from_upper_z_quartile"
                    ],
                    "event_upper_z_quartile_enrichment":
                    release_position_memory[
                        "event_upper_z_quartile_enrichment"
                    ],
                    "top_lid_events_from_upper_z_quartile":
                    release_position_memory[
                        "top_lid_events_from_upper_z_quartile"
                    ],
                    "wall_identity_match_count": release_position_memory[
                        "wall_identity_match_count"
                    ],
                    "expected_wall_identity_match_count":
                    release_position_memory[
                        "expected_wall_identity_match_count"
                    ],
                    "wall_identity_match_enrichment":
                    release_position_memory[
                        "wall_identity_match_enrichment"
                    ],
                    "leave_one_condition_out_wall_identity_enrichment_range": [
                        release_position_memory[
                            "leave_one_condition_out_wall_identity_enrichment_min"
                        ],
                        release_position_memory[
                            "leave_one_condition_out_wall_identity_enrichment_max"
                        ],
                    ],
                    "finite_source_randomization_tail_probabilities": {
                        "upper_z_quartile":
                        release_position_memory[
                            "finite_source_randomization"
                        ]["upper_z_quartile"][
                            "exact_one_sided_tail_probability"
                        ],
                        "wall_identity_match":
                        release_position_memory[
                            "finite_source_randomization"
                        ]["wall_identity_match"][
                            "exact_one_sided_tail_probability"
                        ],
                    },
                    "arbitrary_cross_condition_dependence_tail_bounds": {
                        "upper_z_quartile":
                        release_position_memory[
                            "finite_source_randomization"
                        ][
                            "arbitrary_cross_condition_dependence_bounds"
                        ]["upper_z_quartile"][
                            "sharp_maximum_one_sided_tail_probability"
                        ],
                        "wall_identity_match":
                        release_position_memory[
                            "finite_source_randomization"
                        ][
                            "arbitrary_cross_condition_dependence_bounds"
                        ]["wall_identity_match"][
                            "sharp_maximum_one_sided_tail_probability"
                        ],
                    },
                    "first_observation_lag_control": {
                        "shared_upper_bound_s":
                        release_position_memory[
                            "first_observation_lag_upper_bound_s"
                        ],
                        "source_unique_values_s":
                        release_position_memory[
                            "source_first_observation_lag_unique_values_s"
                        ],
                        "event_unique_values_s":
                        release_position_memory[
                            "event_first_observation_lag_unique_values_s"
                        ],
                        "all_source_and_event_rows_share_bound":
                        release_position_memory[
                            "all_source_and_event_particles_share_first_observation_lag_bound"
                        ],
                    },
                    "z_percentile_threshold_sensitivity":
                    release_position_memory[
                        "z_percentile_threshold_sensitivity"
                    ],
                    "top_lid_clearance_focusing":
                    release_position_memory[
                        "top_lid_clearance_focusing"
                    ],
                    "wall_classification_margin_sensitivity":
                    release_position_memory[
                        "wall_classification_margin_sensitivity"
                    ],
                    "crossing_time_stratification":
                    release_position_memory[
                        "crossing_time_stratification"
                    ],
                },
                "endpoint_wall_convergence_control": {
                    "overall":
                    endpoint_wall_convergence["overall"],
                    "top_lid":
                    endpoint_wall_convergence["top_lid"],
                    "other_walls":
                    endpoint_wall_convergence["other_walls"],
                    "interpretation_boundary":
                    endpoint_wall_convergence["interpretation_boundary"],
                },
                "wall_condition_consistency": {
                    str(band_dp): {
                        "conditions_above_reference": int(
                            summary[
                                "conditions_with_enrichment_above_one"
                            ]
                        ),
                        "condition_count": int(
                            summary["crossing_condition_count"]
                        ),
                        "enrichment_range": [
                            summary["condition_enrichment_min"],
                            summary["condition_enrichment_max"],
                        ],
                        "median_enrichment": summary[
                            "condition_enrichment_median"
                        ],
                    }
                    for band_dp, summary in sorted(
                        wall_void_condition_summaries.items()
                    )
                },
                "wall_clean_bed_reference_sensitivity": {
                    str(band): {
                        "bed_count": int(summary["bed_count"]),
                        "enrichment_range": [
                            summary[
                                "reference_substitution_enrichment_min"
                            ],
                            summary[
                                "reference_substitution_enrichment_max"
                            ],
                        ],
                    }
                    for band, summary in sorted(
                        wall_void_bed_summaries.items()
                    )
                },
                "cross_bed_first_passage_replication": {
                    "status": cross_bed_replication["status"],
                    "reporting_horizon_s": cross_bed_replication[
                        "reporting_horizon_s"
                    ],
                    "independent_repeat_case_count":
                    cross_bed_replication["independent_repeat_case_count"],
                    "independent_repeat_particle_count":
                    cross_bed_replication["independent_repeat_particle_count"],
                    "independent_repeat_first_passage_count":
                    cross_bed_replication[
                        "independent_repeat_first_passage_count"
                    ],
                    "diameters_with_positive_passage_in_two_or_more_beds":
                    cross_bed_replication[
                        "diameters_with_positive_passage_in_two_or_more_beds"
                    ],
                },
                "wall_first_passage_events": len(wall_event_rows),
                "wall_first_passage_events_within_0p5dp": sum(
                    row.get("first_crossing_within_0p5dp_of_any_wall")
                    == "True"
                    for row in wall_event_rows
                ),
                "wall_first_passage_events_within_1dp": sum(
                    row.get("first_crossing_within_1dp_of_any_wall")
                    == "True"
                    for row in wall_event_rows
                ),
                "wall_first_passage_source_table_count": len(
                    wall_mechanism_particle_sources
                ),
            },
        ),
        item(
            "parameter_scan",
            "P2",
            "Seven-model descriptor comparison over all 25 matrix cells",
            "complete" if descriptor_complete else "numerically_fixed_release_pending",
            (
                "The 35/35 terminal synthesis formally releases the descriptor comparison."
                if descriptor_complete
                else "The numerical ranking is fixed; formal manuscript use waits for 35/35."
            ),
            (
                [
                    final_claims_path,
                    *descriptor_source_paths,
                ]
                if descriptor_complete
                else [descriptor_path]
            ),
            {
                "baseline_case_count": int(descriptor["baseline_case_count"]),
                "descriptor_result_is_numerically_fixed": bool(
                    descriptor["descriptor_result_is_numerically_fixed"]
                ),
                "verdict": descriptor["fdw_descriptor_robustness"]["verdict"],
                "model_count": len(
                    descriptor_claims["model_ranking_by_case_loocv_rmse"]
                ),
                "validation_mode_count": len(
                    descriptor_claims["fdw_descriptor_robustness"]["modes"]
                ),
                "near_equal_force_ratio_pair_count": int(
                    descriptor_claims["near_equal_fdw_pair_comparison"][
                        "pair_count"
                    ]
                ),
                "direct_quantitative_source_count": len(
                    descriptor_source_paths
                ),
            },
        ),
        item(
            "parameter_scan",
            "P3",
            "Release, packing, observation-window and reporting-level sensitivity",
            "complete",
            (
                "Closes release and packing repeats, observation-window dependence, "
                "and count-based reporting levels with P1 complete."
                if main_complete
                else "Closes the sensitivity design; aggregate contrasts wait for P1."
            ),
            [packing_path, packing_contrasts_path, *sensitivity_paths],
            {
                "passed_cases": int(packing["passed_case_count"]),
                "total_cases": int(packing["case_count"]),
                "size_condition_count": len(packing_contrasts),
                "bed_realizations_per_condition": min(
                    int(row["n"]) for row in packing_contrasts
                ),
                "df_over_dp": sorted(
                    float(row["df_over_dp"]) for row in packing_contrasts
                ),
                "btc_across_beds_min": min(
                    float(row["btc_min"]) for row in packing_contrasts
                ),
                "btc_across_beds_max": max(
                    float(row["btc_max"]) for row in packing_contrasts
                ),
                "mean_uncrossed_x_across_beds_min_m": min(
                    float(row["mean_x_not_yet_crossed_m_min"])
                    for row in packing_contrasts
                ),
                "mean_uncrossed_x_across_beds_max_m": max(
                    float(row["mean_x_not_yet_crossed_m_max"])
                    for row in packing_contrasts
                ),
                "x99_uncrossed_across_beds_min_m": min(
                    float(row["x99_not_yet_crossed_m_min"])
                    for row in packing_contrasts
                ),
                "x99_uncrossed_across_beds_max_m": max(
                    float(row["x99_not_yet_crossed_m_max"])
                    for row in packing_contrasts
                ),
                "release_realization_count": int(release_contrasts[0]["n"]),
                "release_btc_range": [
                    float(release_contrasts[0]["btc_min"]),
                    float(release_contrasts[0]["btc_max"]),
                ],
                "observation_window_realization_count": min(
                    int(row["n"]) for row in window_contrasts
                ),
                "observation_windows_s": sorted(
                    float(row["window_s"]) for row in window_contrasts
                ),
                "observation_window_btc_range": [
                    min(float(row["btc_min"]) for row in window_contrasts),
                    max(float(row["btc_max"]) for row in window_contrasts),
                ],
                "reporting_level_realization_count": len(criterion_contrasts),
                "reporting_levels": [
                    float(row["btc_reporting_level"])
                    for row in reporting_levels
                ],
                "reporting_level_minimum_crossings": [
                    int(row["minimum_unique_outlet_crossings"])
                    for row in reporting_levels
                ],
                "all_reporting_levels_nested_and_interval_censored": True,
            },
        ),
        item(
            "parameter_scan",
            "P4",
            "High-loading numerical-CT endpoints",
            "complete" if clogging_complete else "running",
            (
                "Terminal numerical-CT evidence is complete."
                if clogging_complete
                else "Runtime health is not terminal CT evidence."
            ),
            (
                clogging_terminal_paths
                if clogging_complete
                else high_loading_runtime_paths
            ),
            high_loading_runtime,
        ),
        item(
            "model_form",
            "M1",
            "Single-factor finite-Re, full-vector and moving-bed comparisons",
            "complete",
            "Matched finite-window sensitivity bounds are complete.",
            [model_path, *model_source_paths],
            {
                "status": model["status"],
                "panel_count": int(model["panel_count"]),
                "direct_quantitative_source_count": len(model_source_paths),
                "max_abs_delta_btc": float(model["max_abs_delta_btc"]),
                "max_abs_relative_rmst_change_point_estimate": float(
                    model["max_abs_relative_rmst_change_point_estimate"]
                ),
                "max_abs_relative_rmst_change_endpoint_bound": float(
                    model["max_abs_relative_rmst_change_endpoint_bound"]
                ),
                "max_bed_displacement_over_dp": float(
                    model["max_bed_displacement_over_dp"]
                ),
                "max_q95_bed_displacement_over_dp": float(
                    model["max_q95_bed_displacement_over_dp"]
                ),
            },
        ),
        item(
            "model_form",
            "M2",
            "Nine predeclared two-factor model-form interactions",
            "complete" if pairwise_complete else "running",
            (
                "All nine predeclared interactions and their source hashes are complete."
                if pairwise_complete
                else (
                    "No interaction result is allowed before all nine common-horizon "
                    "coverage frames exist and every parent trajectory reaches its "
                    "declared natural endpoint."
                )
            ),
            (
                pairwise_terminal_paths
                if pairwise_complete
                else [pairwise_path]
            ),
            {
                "analysis_horizon_coverage_fraction": float(
                    1.0 if pairwise_complete else pairwise["coverage_fraction"]
                ),
                "analysis_horizon_ready_cases": int(
                    9
                    if pairwise_complete
                    else pairwise["horizon_coverage_frame_ready_case_count"]
                ),
                "parent_trajectory_step_fraction": float(
                    1.0
                    if pairwise_complete
                    else pairwise["parent_trajectory_step_fraction"]
                ),
                "parent_endpoint_ready_cases": int(
                    9
                    if pairwise_complete
                    else pairwise["parent_trajectory_step_ready_case_count"]
                ),
                "formal_release_requires_parent_end": (
                    pairwise[
                        "manuscript_release_requires_parent_trajectory_end"
                    ]
                    is True
                ),
                "r_independent_check_count": int(
                    pairwise_r_validation.get("check_count", 0)
                ),
                "r_first_passage_source_count": len(
                    pairwise_r_validation.get("input_sha256", {}).get(
                        "first_passage", {}
                    )
                ),
                "total_cases": int(pairwise["case_count"]),
            },
        ),
        item(
            "mechanism",
            "K1",
            "Stagewise static access, entry and penetration selection",
            "complete",
            "Supports serial size discrimination with supplied particles as denominator.",
            [stagewise_path, mechanism_r_path],
            {
                "sampling_scope": stagewise["sampling_scope"],
                "has_pair_comparison": "pair_comparison" in stagewise,
                "comparison_basis": stagewise["pair_comparison"][
                    "comparison_basis"
                ],
                "relative_supplied_volume_difference": float(
                    stagewise["pair_comparison"][
                        "relative_supplied_volume_difference"
                    ]
                ),
                "larger_to_smaller_stage_fraction_ratio": stagewise[
                    "pair_comparison"
                ]["larger_to_smaller_stage_fraction_ratio"],
                "larger_to_smaller_conditional_probability_ratio": stagewise[
                    "conditional_transitions"
                ]["pair_comparison"][
                    "larger_to_smaller_conditional_probability_ratio"
                ],
                "static_route_entry_matthews_correlation": {
                    "smaller": float(
                        stagewise["static_route_entry_association"]["runs"][
                            stagewise["pair_comparison"]["smaller_run_id"]
                        ]["matthews_correlation"]
                    ),
                    "larger": float(
                        stagewise["static_route_entry_association"]["runs"][
                            stagewise["pair_comparison"]["larger_run_id"]
                        ]["matthews_correlation"]
                    ),
                },
                "r_mechanism_check_count": int(mechanism_r["check_count"]),
            },
        ),
        item(
            "mechanism",
            "K2",
            "Cross-bed transfer of static entry geometry",
            "complete",
            "Near-chance held-out discrimination limits static-cutoff claims.",
            [static_path, mechanism_r_path],
            {
                "bed_count": int(static["bed_count"]),
                "held_out_auc_min": float(
                    static["combined_static_geometry_held_out_auc_min"]
                ),
                "held_out_auc_max": float(
                    static["combined_static_geometry_held_out_auc_max"]
                ),
                "r_mechanism_check_count": int(mechanism_r["check_count"]),
            },
        ),
        item(
            "mechanism",
            "K3",
            "Independent-bed equal-volume numerical CT",
            "complete",
            "Supports response direction across three beds without claiming solved pressure drop.",
            [ct_path, mechanism_r_path],
            {
                "bed_count": int(ct["bed_count"]),
                "all_beds_same_response_direction": bool(
                    ct["all_beds_same_response_direction"]
                ),
                "small_to_large_connectivity_loss_ratio": ct[
                    "paired_ratio_statistics"
                ]["small_to_large_connectivity_loss_ratio"],
                "small_to_large_kozeny_carman_resistance_increase_ratio": ct[
                    "paired_ratio_statistics"
                ]["small_to_large_kozeny_carman_resistance_increase_ratio"],
                "internal_loading_normalized_connectivity_amplification": ct[
                    "internal_loading_normalized_response"
                ]["connectivity_loss_amplification"],
                "internal_loading_normalized_resistance_amplification": ct[
                    "internal_loading_normalized_response"
                ]["resistance_increase_amplification"],
                "direct_occupation_share_of_connected_void_loss": ct[
                    "connected_void_loss_decomposition"
                ]["direct_occupation_share_of_total"],
                "connected_void_loss_maximum_absolute_closure_residual": float(
                    ct["connected_void_loss_decomposition"][
                        "maximum_absolute_closure_residual"
                    ]
                ),
                "entrance_fraction_within_1mm": {
                    "smaller": ct["entrance_localization"][
                        "small_fraction_within_1mm"
                    ],
                    "larger": ct["entrance_localization"][
                        "large_fraction_within_1mm"
                    ],
                },
                "physical_scope": ct["physical_scope"],
                "uncertainty_scope": ct["uncertainty_scope"],
                "r_mechanism_check_count": int(mechanism_r["check_count"]),
            },
        ),
        item(
            "mechanism",
            "K4",
            "Terminal zero-breakthrough deep-penetration pair",
            "complete",
            "Supports serial pore-path selection in two matched completed cases.",
            [terminal_pair_path, mechanism_r_path],
            {
                "status": terminal_pair["status"],
                "case_count": len(terminal_pair["cases"]),
                "particle_count_per_case": int(
                    terminal_pair["comparability"]["particle_count"]
                ),
                "sampled_frame_count": int(
                    terminal_pair["comparability"]["frame_count"]
                ),
                "terminal_step": int(
                    terminal_pair["comparability"]["terminal_step"]
                ),
                "same_bed_particle_ids_and_saved_timesteps": bool(
                    terminal_pair["comparability"]["same_bed_sha256"]
                    and terminal_pair["comparability"]["same_particle_ids"]
                    and terminal_pair["comparability"]["same_saved_timesteps"]
                ),
                "terminal_case_metrics": [
                    {
                        "run_id": case["run_id"],
                        "df_over_dp": float(case["fine_diameter_m"] / 1.0e-3),
                        "gas_velocity_m_s": float(case["gas_velocity_m_s"]),
                        "stokes_drag_to_weight": float(
                            case["stokes_drag_to_weight"]
                        ),
                        "btc_final": float(case["btc_final"]),
                        "retention_final": float(case["retention_final"]),
                        "x90_terminal_m": float(case["x90_terminal_m"]),
                        "x99_terminal_m": float(case["x99_terminal_m"]),
                        "maximum_terminal_x_m": float(
                            case["maximum_terminal_x_m"]
                        ),
                        "fraction_at_or_beyond_15mm": float(
                            next(
                                row["cumulative_fraction"]
                                for row in terminal_pair["stage_survival"]
                                if row["case"] == case["label"]
                                and row["threshold_m"] == 0.015
                            )
                        ),
                    }
                    for case in terminal_pair["cases"]
                ],
                "deep_pathway_median_ratios": {
                    case["run_id"]: {
                        row["metric"]: float(
                            row["deep_to_shallow_median_ratio"]
                        )
                        for row in terminal_pair["deep_pathway_metrics"]
                        if row["case"] == case["label"]
                    }
                    for case in terminal_pair["cases"]
                },
                "interpretation_scope": terminal_pair[
                    "interpretation_scope"
                ],
                "r_mechanism_check_count": int(mechanism_r["check_count"]),
            },
        ),
        item(
            "mechanism",
            "K5",
            "Five-case loading-branch geometry--transport--structural synthesis",
            "complete" if interplay_complete else "terminal_result_pending",
            (
                "All five loading cases are retained in the geometry--transport comparison."
                if interplay_complete
                else "The current equal-count pair is partial; the five-case synthesis waits for P4."
            ),
            (
                interplay_terminal_paths
                if interplay_complete
                else [interplay_path, high_loading_path]
            ),
            {
                "current_status": interplay["status"],
                "all_tested_sizes_have_static_path": bool(
                    interplay["all_tested_sizes_have_static_inlet_to_outlet_path"]
                ),
            },
        ),
    ]
    complete = [entry for entry in items if entry["state"] == "complete"]
    pending = [entry for entry in items if entry["state"] != "complete"]
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": coverage_status(items),
        "item_count": len(items),
        "complete_item_count": len(complete),
        "pending_item_count": len(pending),
        "all_benchmarks_complete": all(
            entry["state"] == "complete"
            for entry in items
            if entry["category"] == "benchmark"
        ),
        "all_parameter_scans_complete": all(
            entry["state"] == "complete"
            for entry in items
            if entry["category"] == "parameter_scan"
        ),
        "all_model_form_tests_complete": all(
            entry["state"] == "complete"
            for entry in items
            if entry["category"] == "model_form"
        ),
        "all_mechanism_chains_complete": all(
            entry["state"] == "complete"
            for entry in items
            if entry["category"] == "mechanism"
        ),
        "pending_claim_ids": [entry["claim_id"] for entry in pending],
        "items": items,
    }


def render_markdown(coverage: dict[str, object]) -> str:
    pending_ids = list(coverage["pending_claim_ids"])
    if not pending_ids:
        pending_phrase = "none"
    elif len(pending_ids) == 1:
        pending_phrase = pending_ids[0]
    else:
        pending_phrase = ", ".join(pending_ids[:-1]) + " and " + pending_ids[-1]
    lines = [
        "# Paper 1 scientific evidence coverage",
        "",
        (
            f"Current state: {coverage['complete_item_count']}/"
            f"{coverage['item_count']} claim groups complete."
        ),
        "",
        "| ID | Evidence group | State | Scientific boundary |",
        "|---|---|---|---|",
    ]
    for entry in coverage["items"]:
        lines.append(
            f"| {entry['claim_id']} | {entry['title']} | {entry['state']} | "
            f"{entry['claim_scope']} |"
        )
    lines.extend(
        [
            "",
            "Pending claim groups: " + (", ".join(pending_ids) or "none") + ".",
            "",
            (
                "All declared benchmark, parameter-scan, model-form and mechanism groups are complete."
                if not pending_ids
                else "A passing runtime snapshot is not counted as a completed result. "
                + (
                "Completed terminal results are distinguished from the "
                + pending_phrase
                + " branches that remain in progress."
                if "P1" not in coverage["pending_claim_ids"]
                else "Numerically fixed precompletion results remain distinct from values released into the formal manuscript."
                )
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()
    coverage = build_coverage(args.root.resolve())
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(coverage, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    args.out_md.write_text(render_markdown(coverage), encoding="utf-8")
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()
