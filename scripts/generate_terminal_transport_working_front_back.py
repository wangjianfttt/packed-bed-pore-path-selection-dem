#!/usr/bin/env python3
"""Generate evidence-bound working Abstract and Conclusions for P1/P2/M1/M2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def ordinal(value: int) -> str:
    """Return a compact English ordinal for one of the seven compared models."""

    words = {
        1: "first",
        2: "second",
        3: "third",
        4: "fourth",
        5: "fifth",
        6: "sixth",
        7: "seventh",
    }
    try:
        return words[value]
    except KeyError as exc:
        raise ValueError(f"Model rank is outside 1--7: {value}") from exc


def cardinal(value: int) -> str:
    """Return an English cardinal for a small manuscript count."""

    words = {
        0: "zero",
        1: "one",
        2: "two",
        3: "three",
        4: "four",
        5: "five",
        6: "six",
        7: "seven",
        8: "eight",
        9: "nine",
    }
    try:
        return words[value]
    except KeyError as exc:
        raise ValueError(f"Count is outside the supported 0--9 range: {value}") from exc


def join_labels(labels: list[str]) -> str:
    """Join one or more validation-mode labels without ambiguous punctuation."""

    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return " and ".join(labels)
    return ", ".join(labels[:-1]) + ", and " + labels[-1]


def fdw_rank_sentence(modes: dict[str, dict]) -> tuple[str, dict[str, int]]:
    """Build a rank sentence directly from the four terminal validation modes."""

    labels = (
        ("case_loocv", "case holdouts"),
        ("held_out_size_level", "complete-size holdouts"),
        ("held_out_velocity_level", "complete-velocity holdouts"),
        ("independent_bed_transfer", "independent-bed transfer"),
    )
    ranks: dict[str, int] = {}
    grouped: OrderedDict[int, list[str]] = OrderedDict()
    for key, label in labels:
        if key not in modes:
            raise ValueError(f"F_d/W robustness result lacks mode: {key}")
        rank = modes[key].get("force_ratio_rank")
        if not isinstance(rank, int) or isinstance(rank, bool):
            raise ValueError(f"F_d/W rank is not an integer for {key}: {rank!r}")
        ordinal(rank)
        ranks[key] = rank
        grouped.setdefault(rank, []).append(label)
    clauses = [
        f"{ordinal(rank)} for {join_labels(mode_labels)}"
        for rank, mode_labels in grouped.items()
    ]
    return "$F_d/W$ ranked " + ", and ".join(clauses), ranks


def pathway_score_row(summary: list[dict], target_age_s: float) -> dict:
    """Return the all-run fixed pathway-score row for one landmark."""

    rows = [
        row
        for row in summary
        if row["target_age_s"] == target_age_s
        and row["minimum_later_crossed_particles"] == 1
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one all-run pathway-score row at {target_age_s}")
    return rows[0]


def pathway_score_omission_rows(
    summary: list[dict], target_age_s: float, threshold: int
) -> list[dict]:
    """Return the five fixed feature-omission rows for one landmark."""

    rows = [
        row
        for row in summary
        if row["target_age_s"] == target_age_s
        and row["minimum_later_crossed_particles"] == threshold
    ]
    if len(rows) != 5 or len({row["omitted_feature"] for row in rows}) != 5:
        raise ValueError(f"Expected five feature omissions at {target_age_s}")
    return rows


def wall_band_row(bands: list[dict], wall_band_dp: float) -> dict:
    """Return one unique geometry-normalized wall-band result."""

    rows = [
        row
        for row in bands
        if float(row.get("wall_band_dp", -1.0)) == wall_band_dp
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one wall band at {wall_band_dp}d_p")
    return rows[0]


def validate_pairwise_r(
    root: Path, validation_path: Path, summary_path: Path, summary: dict
) -> tuple[dict, list[Path]]:
    """Bind working M2 prose to the independent R and its 21 particle tables."""
    record = read(validation_path)
    inputs = record.get("input_sha256", {})
    first_passage = inputs.get("first_passage", {}) if isinstance(inputs, dict) else {}
    primary = {"metrics", "interactions", "condition_robustness", "summary"}
    flat = {name: inputs.get(name) for name in primary} if isinstance(inputs, dict) else {}
    if isinstance(first_passage, dict):
        flat.update({f"first_passage::{key}": value for key, value in first_passage.items()})
    source_paths: list[Path] = []
    source_match = bool(
        isinstance(inputs, dict)
        and set(inputs) == primary | {"first_passage"}
        and isinstance(first_passage, dict)
        and len(first_passage) == 21
        and isinstance(inputs.get("summary"), dict)
        and inputs["summary"].get("path") == summary_path.relative_to(root).as_posix()
    )
    if source_match:
        for value in flat.values():
            if not isinstance(value, dict) or not isinstance(value.get("path"), str):
                source_match = False
                break
            source_path = root / value["path"]
            if (
                not source_path.is_file()
                or source_path.stat().st_size != int(value.get("bytes", -1))
                or digest(source_path) != value.get("sha256")
            ):
                source_match = False
                break
            source_paths.append(source_path)
    fields = (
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
    headline = record.get("recomputed", {}).get("headline", {})
    headline_match = all(
        name in headline
        and name in summary
        and math.isclose(
            float(headline[name]), float(summary[name]), rel_tol=0.0, abs_tol=1e-12
        )
        for name in fields
    )
    if not (
        record.get("status") == "complete_pairwise_model_form_r_validation"
        and record.get("backend") == "R_only"
        and record.get("terminal_mode") is True
        and record.get("mechanism_id") == "M2"
        and int(record.get("check_count", 0)) >= 17
        and record.get("all_checks_passed") is True
        and source_match
        and headline_match
    ):
        raise ValueError("M2 working prose is not bound to independent R recomputation")
    return record, source_paths


def generate(root: Path) -> tuple[str, str, dict]:
    tables = root / "results/production/open_outlet_evidence/tables"
    common_age_root = root / "results/production/common_age_time_sensitivity"
    claims_path = tables / "open_outlet_audited_claims.json"
    sources_path = tables / "open_outlet_synthesis_input_provenance.json"
    formal_path = root / "results/production/formal_case_gates/formal_case_gate_audit.json"
    validation_path = root / "results/production/validation_summary/validation_results_summary.json"
    benchmark_r_path = (
        root
        / "results/production/validation_summary/"
        "completed_benchmarks_r_validation.json"
    )
    model_path = root / "results/production/model_form_physics/terminal_model_form_sensitivity.json"
    pairwise_root = root / "results/production/pairwise_model_form_interactions"
    pairwise_summary_path = pairwise_root / "pairwise_model_form_interactions_summary.json"
    pairwise_completion_path = pairwise_root / "PAIRWISE_MODEL_FORM_INTERACTIONS_COMPLETE.json"
    pairwise_r_path = pairwise_root / "pairwise_model_form_interactions_r_validation.json"
    common_age_time_path = (
        common_age_root / "summary/open_outlet_common_age_time_sensitivity.json"
    )
    pathway_score_path = (
        common_age_root
        / "pathway_score/open_outlet_common_age_pathway_score.json"
    )
    wall_geometry_path = tables / "open_outlet_wall_geometry_enrichment.json"
    wall_void_path = tables / "open_outlet_wall_void_area_enrichment.json"
    directional_wall_path = (
        tables / "open_outlet_directional_wall_enrichment.json"
    )
    top_lid_continuity_path = (
        tables / "open_outlet_top_lid_upstream_continuity.json"
    )
    top_lid_multiframe_path = (
        tables / "open_outlet_top_lid_multiframe_persistence.json"
    )
    release_position_memory_path = (
        tables / "open_outlet_release_position_memory.json"
    )
    endpoint_wall_convergence_path = (
        tables / "open_outlet_endpoint_wall_convergence.json"
    )
    wall_void_bed_sensitivity_path = (
        tables / "open_outlet_wall_void_three_bed_sensitivity.json"
    )
    cross_bed_replication_path = (
        tables / "open_outlet_cross_bed_replication_sufficiency.json"
    )
    baseline_matrix_path = tables / "open_outlet_baseline_matrix.csv"
    core_inputs = (
        claims_path,
        sources_path,
        formal_path,
        validation_path,
        model_path,
        common_age_time_path,
        pathway_score_path,
        wall_geometry_path,
        wall_void_path,
        directional_wall_path,
        top_lid_continuity_path,
        top_lid_multiframe_path,
        release_position_memory_path,
        endpoint_wall_convergence_path,
        wall_void_bed_sensitivity_path,
        cross_bed_replication_path,
        baseline_matrix_path,
    )
    (
        claims,
        sources,
        formal,
        validation,
        model,
        common_age_time,
        pathway_score,
        wall_geometry,
        wall_void,
        directional_wall,
        top_lid_continuity,
        top_lid_multiframe,
        release_position_memory,
        endpoint_wall_convergence,
        wall_void_bed_sensitivity,
        cross_bed_replication,
    ) = (read(path) for path in core_inputs[:-1])
    pairwise = read(pairwise_summary_path)
    pairwise_completion = read(pairwise_completion_path)
    pairwise_r, pairwise_r_sources = validate_pairwise_r(
        root, pairwise_r_path, pairwise_summary_path, pairwise
    )
    benchmark_r = read(benchmark_r_path)
    inputs = (
        *core_inputs,
        benchmark_r_path,
        pairwise_summary_path,
        pairwise_completion_path,
        pairwise_r_path,
        *pairwise_r_sources,
    )
    with baseline_matrix_path.open(encoding="utf-8", newline="") as handle:
        baseline_rows = list(csv.DictReader(handle))
    bed_hashes = {
        row.get("bed_data_sha256", "")
        for row in baseline_rows
        if len(row.get("bed_data_sha256", "")) == 64
    }
    if (
        claims.get("baseline_cases") != 25
        or sources.get("status") != "complete_terminal_synthesis_sources"
        or sources.get("case_count") != 35
        or formal.get("all_35_formal_case_gates_passed") is not True
        or formal.get("passed_case_count") != 35
        or validation.get("status") != "complete_quantitative_validation_summary"
        or model.get("status") != "complete"
        or pairwise.get("status") != "complete_pairwise_model_form_interactions"
        or pairwise.get("pairwise_contrast_count") != 9
        or pairwise.get("condition_count") != 3
        or pairwise.get("model_count_per_condition") != 7
        or pairwise_completion.get("status") != "complete"
        or pairwise_completion.get("artifacts", {}).get(
            pairwise_summary_path.name
        )
        != digest(pairwise_summary_path)
        or common_age_time.get("status") != "complete"
        or common_age_time.get("target_ages_s") != [0.001, 0.0025, 0.005]
        or common_age_time.get("risk_sets_nonincreasing_with_age") is not True
        or len(common_age_time.get("transition_summary", [])) != 14
        or pathway_score.get("status") != "complete"
        or pathway_score.get("schema_version") != 2
        or pathway_score.get("target_ages_s") != [0.001, 0.0025, 0.005]
        or pathway_score.get("expected_runs") != 11
        or len(pathway_score.get("particle_table_inputs", [])) != 33
        or pathway_score.get("score_definition", {}).get("fitting_or_tuning")
        != "none"
        or len(pathway_score.get("leave_one_feature_out_summary", [])) != 60
        or wall_geometry.get("status") != "complete"
        or wall_geometry.get("baseline_runs") != 25
        or wall_geometry.get("resolved_events") != 42
        or wall_geometry.get("input_sha256") != digest(baseline_matrix_path)
        or wall_void.get("status") != "complete"
        or wall_void.get("baseline_runs") != 25
        or wall_void.get("resolved_events") != 42
        or wall_void.get("matrix_sha256") != digest(baseline_matrix_path)
        or len(bed_hashes) != 1
        or wall_void.get("bed_data_sha256") != next(iter(bed_hashes))
        or wall_void.get("resolutions_um") != [10.0, 5.0, 2.5]
        or wall_void.get("primary_resolution_um") != 2.5
        or directional_wall.get("status")
        != "complete_directional_clean_outlet_wall_enrichment"
        or directional_wall.get("resolved_events") != 42
        or directional_wall.get("matrix_sha256") != digest(baseline_matrix_path)
        or directional_wall.get("bed_data_sha256") != next(iter(bed_hashes))
        or directional_wall.get("primary_resolution_um") != 2.5
        or top_lid_continuity.get("status")
        != "complete_predeclared_upstream_top_lid_continuity"
        or top_lid_continuity.get("formal_event_count") != 42
        or top_lid_continuity.get("top_lid_event_count") != 30
        or top_lid_continuity.get("top_lid_events_with_upstream_exposure")
        != 30
        or top_lid_continuity.get("other_wall_event_count") != 12
        or top_lid_continuity.get(
            "other_wall_events_with_upstream_top_lid_exposure"
        )
        != 5
        or top_lid_multiframe.get("status")
        != "complete_saved_frame_top_lid_persistence"
        or top_lid_multiframe.get("formal_event_count") != 42
        or top_lid_multiframe.get("top_lid_endpoint", {}).get(
            "events_with_at_least_4_consecutive_recent_pre_frames_within_1dp"
        )
        != 28
        or top_lid_multiframe.get("other_endpoint", {}).get(
            "events_with_at_least_4_consecutive_recent_pre_frames_within_1dp"
        )
        != 5
        or top_lid_multiframe.get("top_lid_endpoint", {}).get(
            "last_pre_frame_within_1df"
        )
        != 2
        or top_lid_multiframe.get(
            "top_lid_conditions_with_majority_at_least_4_consecutive_recent_pre_frames_within_1dp"
        )
        != 5
        or top_lid_multiframe.get(
            "leave_one_condition_out_at_least_4_consecutive_recent_pre_frames_within_1dp_fraction_min"
        )
        != 0.92
        or release_position_memory.get("status")
        != "complete_first_saved_cross_section_memory"
        or release_position_memory.get("schema_version") != 9
        or release_position_memory.get("formal_event_count") != 42
        or release_position_memory.get("matrix_sha256")
        != digest(baseline_matrix_path)
        or release_position_memory.get("events_from_upper_z_quartile") != 35
        or release_position_memory.get(
            "top_lid_events_from_upper_z_quartile"
        )
        != 30
        or release_position_memory.get("wall_identity_match_count") != 32
        or release_position_memory.get(
            "source_first_observation_lag_unique_values_s"
        )
        != [0.00081]
        or release_position_memory.get(
            "event_first_observation_lag_unique_values_s"
        )
        != [0.00081]
        or release_position_memory.get(
            "all_source_and_event_particles_share_first_observation_lag_bound"
        )
        is not True
        or release_position_memory.get(
            "z_percentile_threshold_sensitivity", {}
        ).get("event_count_invariant_from_0p50_through_0p75")
        is not True
        or release_position_memory.get(
            "z_percentile_threshold_sensitivity", {}
        ).get("events_above_each_threshold_0p50_through_0p75")
        != 35
        or release_position_memory.get(
            "z_percentile_threshold_sensitivity", {}
        ).get("events_above_0p80")
        != 34
        or release_position_memory.get(
            "z_percentile_threshold_sensitivity", {}
        ).get("top_lid_events_above_0p80")
        != 30
        or release_position_memory.get(
            "top_lid_clearance_focusing", {}
        ).get("events_moved_closer_to_top_lid")
        != 28
        or release_position_memory.get(
            "top_lid_clearance_focusing", {}
        ).get("conditions_with_majority_moving_closer")
        != 5
        or release_position_memory.get(
            "top_lid_clearance_focusing", {}
        ).get("leave_one_condition_out_moved_closer_fraction_range")
        != [0.92, 1.0]
        or release_position_memory.get(
            "top_lid_clearance_focusing", {}
        ).get("first_crossing_within_0p25dp_of_top_lid")
        != 22
        or release_position_memory.get(
            "top_lid_clearance_focusing", {}
        ).get("first_crossing_within_0p5dp_of_top_lid")
        != 26
        or release_position_memory.get(
            "wall_classification_margin_sensitivity", {}
        ).get("top_lid_margin_median_over_dp")
        != 0.7393519410999996
        or release_position_memory.get(
            "wall_classification_margin_sensitivity", {}
        ).get("threshold_rows", [{}, {}, {}, {}])[2].get("retained_event_count")
        != 31
        or release_position_memory.get(
            "wall_classification_margin_sensitivity", {}
        ).get("threshold_rows", [{}, {}, {}, {}])[2].get(
            "retained_top_lid_event_count"
        )
        != 24
        or release_position_memory.get(
            "wall_classification_margin_sensitivity", {}
        ).get("threshold_rows", [{}, {}, {}, {}])[3].get("retained_event_count")
        != 27
        or release_position_memory.get(
            "wall_classification_margin_sensitivity", {}
        ).get("threshold_rows", [{}, {}, {}, {}])[3].get(
            "retained_top_lid_event_count"
        )
        != 23
        or release_position_memory.get(
            "crossing_time_stratification", {}
        ).get("earliest_quartile_inclusive", {}).get("event_count")
        != 8
        or release_position_memory.get(
            "crossing_time_stratification", {}
        ).get("earliest_quartile_inclusive", {}).get("events_moved_closer")
        != 8
        or release_position_memory.get(
            "crossing_time_stratification", {}
        ).get("latest_quartile_inclusive", {}).get("event_count")
        != 10
        or release_position_memory.get(
            "crossing_time_stratification", {}
        ).get("latest_quartile_inclusive", {}).get("events_moved_closer")
        != 9
        or release_position_memory.get("finite_source_randomization", {})
        .get("upper_z_quartile", {})
        .get("exact_one_sided_tail_probability", 1.0)
        >= 1.0e-12
        or release_position_memory.get("finite_source_randomization", {})
        .get("wall_identity_match", {})
        .get("exact_one_sided_tail_probability", 1.0)
        >= 1.0e-8
        or release_position_memory.get("finite_source_randomization", {})
        .get("arbitrary_cross_condition_dependence_bounds", {})
        .get("upper_z_quartile", {})
        .get("sharp_maximum_one_sided_tail_probability", 1.0)
        >= 3.0e-6
        or release_position_memory.get("finite_source_randomization", {})
        .get("arbitrary_cross_condition_dependence_bounds", {})
        .get("wall_identity_match", {})
        .get("sharp_maximum_one_sided_tail_probability", 1.0)
        >= 5.0e-4
        or endpoint_wall_convergence.get("status")
        != "complete_endpoint_conditioned_wall_convergence_control"
        or endpoint_wall_convergence.get("event_count") != 42
        or endpoint_wall_convergence.get("overall", {}).get(
            "events_moved_closer_to_endpoint_wall"
        )
        != 40
        or endpoint_wall_convergence.get("top_lid", {}).get("event_count")
        != 30
        or endpoint_wall_convergence.get("top_lid", {}).get(
            "events_moved_closer_to_endpoint_wall"
        )
        != 28
        or endpoint_wall_convergence.get("other_walls", {}).get("event_count")
        != 12
        or endpoint_wall_convergence.get("other_walls", {}).get(
            "events_moved_closer_to_endpoint_wall"
        )
        != 12
        or wall_void_bed_sensitivity.get("status")
        != "complete_three_bed_clean_outlet_reference_sensitivity"
        or wall_void_bed_sensitivity.get("matrix_sha256")
        != digest(baseline_matrix_path)
        or wall_void_bed_sensitivity.get("bed_count") != 3
        or wall_void_bed_sensitivity.get("resolved_events_from_b401") != 42
        or cross_bed_replication.get("status")
        != "insufficient_for_cross_bed_pathway_replication"
        or cross_bed_replication.get("reporting_horizon_s") != 0.04
        or cross_bed_replication.get("independent_repeat_case_count") != 6
        or cross_bed_replication.get("independent_repeat_particle_count")
        != 18000
        or cross_bed_replication.get(
            "independent_repeat_first_passage_count"
        )
        != 1
        or cross_bed_replication.get(
            "diameters_with_positive_passage_in_two_or_more_beds"
        )
        != 0
    ):
        raise ValueError("Working front/back matter requires terminal P1/P2/M1 evidence")
    core_middle_to_late = [
        row
        for row in common_age_time["transition_summary"]
        if row["metric_family"] == "core"
        and row["earlier_target_age_s"] == 0.0025
        and row["later_target_age_s"] == 0.005
    ]
    if len(core_middle_to_late) != 5 or any(
        row["lost_expected_direction"] != 0 for row in core_middle_to_late
    ):
        raise ValueError("Common-age core directions do not retain their sign")
    pathway_early = pathway_score_row(pathway_score["summary"], 0.001)
    pathway_middle = pathway_score_row(pathway_score["summary"], 0.0025)
    pathway_late = pathway_score_row(pathway_score["summary"], 0.005)
    pathway_middle_omissions = pathway_score_omission_rows(
        pathway_score["leave_one_feature_out_summary"], 0.0025, 1
    )
    pathway_late_omissions = pathway_score_omission_rows(
        pathway_score["leave_one_feature_out_summary"], 0.005, 1
    )
    pathway_middle_threshold_5_omissions = pathway_score_omission_rows(
        pathway_score["leave_one_feature_out_summary"], 0.0025, 5
    )
    pathway_late_threshold_5_omissions = pathway_score_omission_rows(
        pathway_score["leave_one_feature_out_summary"], 0.005, 5
    )

    response = claims["baseline_response_range"]
    monotonic = claims["monotonicity"]
    verdict = claims["fdw_descriptor_robustness"]["verdict"]
    fdw_ranking, fdw_mode_ranks = fdw_rank_sentence(
        claims["fdw_descriptor_robustness"]["modes"]
    )
    verdict_sentence = {
        "uniform_winner": (
            "The predeclared four-mode assessment supported $F_d/W$ within "
            "the tested domain, but not as a universal law."
        ),
        "competitive_not_uniform": (
            "The predeclared four-mode assessment found $F_d/W$ competitive "
            "but not uniformly best."
        ),
        "not_supported_as_robust_index": (
            "The predeclared four-mode assessment did not support $F_d/W$ "
            "as a robust standalone index."
        ),
    }.get(verdict)
    if verdict_sentence is None:
        raise ValueError(f"Unknown Fd/W robustness verdict: {verdict}")
    wall = claims["top_wall_proximity_diagnostic"]
    wall_one = wall_band_row(wall_geometry["bands"], 1.0)
    wall_void_one = wall_band_row(wall_void["primary_bands"], 1.0)
    directional_top_half = next(
        row
        for row in directional_wall["primary"]
        if row["wall"] == "z_high" and row["wall_band_dp"] == 0.5
    )
    directional_top_one = next(
        row
        for row in directional_wall["primary"]
        if row["wall"] == "z_high" and row["wall_band_dp"] == 1.0
    )
    other_wall_prior_exposure_ratio = (
        f"{top_lid_continuity['other_wall_events_with_upstream_top_lid_exposure']}"
        f"/{top_lid_continuity['other_wall_event_count']}"
    )
    wall_void_convergence = wall_band_row(
        wall_void["resolution_convergence"], 1.0
    )
    wall_void_condition_half = wall_band_row(
        wall_void["condition_consistency"], 0.5
    )
    wall_void_condition_one = wall_band_row(
        wall_void["condition_consistency"], 1.0
    )
    wall_void_bed_one = wall_band_row(
        wall_void_bed_sensitivity["bands"], 1.0
    )
    if (
        int(wall_one["resolved_events"])
        != int(wall["resolved_first_crossing_positions"])
        or int(wall_one["observed_wall_events"])
        != int(wall["crossings_within_1dp_of_any_wall"])
        or float(wall_one["geometry_normalized_enrichment"]) <= 1.0
        or int(wall_void_one["resolved_events"])
        != int(wall["resolved_first_crossing_positions"])
        or int(wall_void_one["observed_wall_events"])
        != int(wall["crossings_within_1dp_of_any_wall"])
        or float(wall_void_one["clean_bed_void_normalized_enrichment"]) <= 1.0
        or int(
            wall_void_condition_half[
                "conditions_with_enrichment_above_one"
            ]
        )
        != 7
        or int(
            wall_void_condition_one[
                "conditions_with_enrichment_above_one"
            ]
        )
        != 7
        or float(
            wall_void_bed_one["reference_substitution_enrichment_min"]
        )
        <= 1.0
    ):
        raise ValueError("Wall-event counts and void-normalized result disagree")
    contrasts = claims["within_run_outcome_contrasts"]
    windows = claims["realization_and_window_sensitivity"]["observation_window"]
    release = claims["realization_and_window_sensitivity"]["release_seed"][0]
    levels = claims["operational_criterion_sensitivity"]["reporting_level_summary"]
    headline = validation.get("headline_metrics")
    if not isinstance(headline, dict):
        raise ValueError("Validation summary lacks structured headline metrics")
    orifice = headline["single_orifice"]
    packed = headline["packed_bed_dispersion"]
    r_orifice = benchmark_r.get("recomputed", {}).get("single_orifice", {})
    r_packed = benchmark_r.get("recomputed", {}).get("packed_bed_dispersion", {})
    r_pairs = (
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
    if not (
        benchmark_r.get("status") == "complete_benchmarks_r_validation"
        and benchmark_r.get("backend") == "R_only"
        and benchmark_r.get("terminal_mode") is True
        and int(benchmark_r.get("check_count", 0)) >= 27
        and benchmark_r.get("all_checks_passed") is True
        and all(
            left is not None
            and right is not None
            and abs(float(left) - float(right)) <= 1.0e-12
            for left, right in r_pairs
        )
        and bool(packed.get("amplitude_criterion_met"))
        is bool(r_packed.get("amplitude_criterion_met"))
    ):
        raise ValueError(
            "Working front/back benchmark values differ from the independent R recomputation"
        )
    packed_rmse = float(packed["range_normalized_rmse"])
    packed_limit = float(packed["range_normalized_rmse_limit"])
    packed_met = bool(packed["amplitude_criterion_met"])
    if packed_met != (packed_rmse <= packed_limit):
        raise ValueError("Packed-bed benchmark decision does not close numerically")
    packed_limit_wording = "meeting" if packed_met else "exceeding"

    abstract = rf"""Fine-particle release and resolved pore-structure change are distinct packed-bed
risks, obscured by opaque beds and finite windows. The discrete element method
(DEM) experiments used three independent 10,000-particle beds, particle-ID
first passage, an open outlet, Hertz contact with an unsoftened
\SI{{90}}{{GPa}} modulus, and matched model-form tests. Six-position throat passage averaged
\SI{{{float(orifice['predicted_mean_s']):.4f}}}{{s}} numerically versus
\SI{{{float(orifice['observed_mean_s']):.4f}}}{{s}} experimentally; a gravity-fed
packed-bed comparison gave $r={float(packed['correlation']):.4f}$ and
range-normalized root-mean-square error (RMSE) {packed_rmse:.4f},
{packed_limit_wording} the predefined {packed_limit:.2f} limit. Neither
comparison validates absolute gas-swept \BTC{{}}. All 35 transport trajectories
passed the terminal checks;
{response['cases_with_nonzero_btc']} of 25 baseline cases had non-zero
\BTC{{}} at \SI{{0.04}}{{s}} (maximum {response['btc_max']:.4f}).
{fdw_ranking}: a mobility coordinate, not a robust predictor. In
    {contrasts['runs_with_both_outcomes']} mixed-outcome runs, common-age
pathway separation strengthened over \SI{{1.62}}{{ms}}--\SI{{5.67}}{{ms}}:
axial advance and near-bed exposure separated first, followed by tortuosity
and transverse travel. Mean \BTC{{}} over three matched
realizations rose from
{windows[0]['btc_mean']:.6f} at \SI{{0.04}}{{s}} to
{windows[2]['btc_mean']:.6f} at \SI{{0.12}}{{s}}. Across the completed model-form matrix, nine two-factor contrasts had a maximum {int(pairwise['maximum_absolute_btc_interaction_particle_count'])}-event interaction; {int(pairwise['interactions_exceeding_one_particle_btc_resolution'])} exceeded one-event resolution and {int(pairwise['rmst_interactions_with_resolved_direction'])} restricted mean survival time (RMST) intervals excluded zero, without population or three-factor inference. High-loading computed tomography (CT) results are
excluded; this is not the submission abstract."""

    conclusions = rf"""\begin{{enumerate}}
\item The complete 35-trajectory campaign passed particle accounting and the
formal numerical checks. At \SI{{0.04}}{{s}},
{response['cases_with_nonzero_btc']} of 25 baseline cases had non-zero
\BTC{{}}, with a maximum of {response['btc_max']:.4f}. Velocity ordering was
monotonic in {monotonic['velocity_monotonic_sequences']}/
{monotonic['velocity_sequences']} sequences and size ordering in
{monotonic['size_monotonic_sequences']}/{monotonic['size_sequences']}; the
single exception is retained rather than smoothed.

\item {verdict_sentence} $F_d/W$ is therefore retained as a
physically interpretable mobility coordinate, not a new law or sufficient
general predictor. Predictive sufficiency depends on whether complete cases,
size levels, velocity levels or independent beds are withheld.

\item Static access alone did not identify finite-window passage; the resolved
trajectories instead showed progressive pathway selection. At
\SI{{1.62}}{{ms}}, later-crossed particles already had
greater axial displacement and lower bed-proximity exposure in 9/11 runs, but
tortuosity and transverse-path directions occurred in only 7/11 and 5/11. By
\SI{{3.24}}{{ms}}, the five core directions occurred in 9--10/11 runs; at
\SI{{5.67}}{{ms}}, no core metric lost its expected direction. This supports
progressive early pathway selection, not instantaneous separation. A fixed,
untuned five-feature rank score increased from median within-run AUC
{pathway_early['median_auc']:.3f} to {pathway_middle['median_auc']:.3f} and
{pathway_late['median_auc']:.3f}; leave-one-feature-out results showed that no
single chosen direction explains the middle-to-late separation. These are
within-run concordances, not population-level predictive performance.

Of {wall['resolved_first_crossing_positions']} resolved first outlet events,
{wall['crossings_within_1dp_of_any_wall']} occurred within $1d_p$ of a wall,
whereas a clean-bed outlet-plane mask assigned
{wall_void_one['clean_bed_accessible_void_area_fraction']:.3f} of accessible
void to that band; the void-normalized enrichment was
{wall_void_one['clean_bed_void_normalized_enrichment']:.2f}-fold. The signal
was directional: {directional_wall['top_wall_summary']['nearest_top_wall_event_count']}/42
events were nearest the physical $z_\mathrm{{high}}$ lid, including
{directional_top_half['observed_wall_events']}/42 within $0.5d_p$ versus a
{directional_top_half['clean_bed_accessible_void_area_fraction']:.4f}
clean-bed void fraction
({directional_top_half['clean_bed_void_normalized_enrichment']:.2f}-fold).
Complete histories showed a persistent bed-scale near-lid pathway: 28/30
top-lid events, versus 5/12 other-wall events, remained within $1d_p$ for at
least four consecutive pre-passage frames, with a top-lid median of 37 frames
spanning \SI{{29.16}}{{ms}}. Only 2/30, however, remained within one
fine-particle diameter at the last pre-passage frame. The result therefore
does not imply continuous fine-scale wall contact, a force history or resolved
gas flux.

The first-frame check showed that all
{release_position_memory['source_particle_row_count']:,} supplied-particle
rows and all {release_position_memory['formal_event_count']} events shared the
same lag bound, so unequal first-observation age cannot create this comparison.
{release_position_memory['events_from_upper_z_quartile']}/42
passages, including all
{release_position_memory['top_lid_events_from_upper_z_quartile']}/30 top-lid
passages, came from the upper within-condition $z$ quartile, and
{release_position_memory['wall_identity_match_count']}/42 retained their
first-saved nearest-wall identity versus
{release_position_memory['expected_wall_identity_match_count']:.2f} expected.
The same endpoint-conditioned calculation found generic endpoint-wall
convergence for
{endpoint_wall_convergence['overall']['events_moved_closer_to_endpoint_wall']}/42
events, including
{endpoint_wall_convergence['other_walls']['events_moved_closer_to_endpoint_wall']}/12
other-wall events. Together, these observations indicate release-position
memory with a persistent bed-scale near-lid pathway and generic endpoint-wall
convergence, not lid-specific outlet focusing or an isotropic, bed-generated
universal wall channel. The six independent b501/b601 packing-repeat runs
supplied {cross_bed_replication['independent_repeat_particle_count']:,}
particle trajectories but only
{cross_bed_replication['independent_repeat_first_passage_count']} first passage
by \SI{{0.04}}{{s}}. This is consistent with, but does not independently
replicate, the wall-pathway result; it is not a hydrodynamic wall-channeling
coefficient or a universal artificial bypass.

\item Realization and observation duration must accompany \BTC{{}}. Five
release realizations at the central \SI{{0.04}}{{s}} condition spanned
{release['btc_min']:.6f}--{release['btc_max']:.6f}; across three matched long
trajectories, mean \BTC{{}} increased from {windows[0]['btc_mean']:.6f} at
\SI{{0.04}}{{s}} to {windows[1]['btc_mean']:.6f} at \SI{{0.08}}{{s}} and
{windows[2]['btc_mean']:.6f} at \SI{{0.12}}{{s}}. The 0.5\%, 1\% and 2\%
levels correspond to {levels[0]['minimum_unique_outlet_crossings']},
{levels[1]['minimum_unique_outlet_crossings']} and
{levels[2]['minimum_unique_outlet_crossings']} unique outlet crossings among
3,000 supplied particles; they remain finite-count reporting markers, not
material thresholds.

\item The completed single-factor tests support the axial-Stokes frozen-bed
baseline within the predeclared aggregate bounds, while retaining the
full-vector high-drive leading-tail change as a model limitation. The largest
single-factor absolute \BTC{{}} change and endpoint-bounded relative RMST change were
{model['max_abs_delta_btc']:.5f} and
{model['max_abs_relative_rmst_change_endpoint_bound']:.5f}; the largest 95th-percentile bed
displacement was {model['max_q95_bed_displacement_over_dp']:.5f}$d_p$.
The high-drive fast tail was model-sensitive but not devoid of
geometry-conditioned recurrence: crossing-ID overlap was 0.0426--0.1739 by Jaccard index,
while observed intersections were 9.77--33.3 times their random-label expectations.
Across \RescuePairwiseInteractionCount{{}} predeclared two-factor contrasts, the
maximum interaction was \RescuePairwiseMaxInteractionParticles{{}} outlet events;
\RescuePairwiseInteractionsAboveOneParticle{{}} contrasts exceeded one-event
resolution and \RescuePairwiseResolvedRMSTDirections{{}} RMST intervals excluded
zero. {cardinal(int(pairwise['btc_contrasts_with_condition_sign_reversal'])).capitalize()} model pairs
reversed their \BTC{{}}-interaction sign across the three fixed states, so the
result does not support a condition-invariant interaction direction. These
fixed-state contrasts do not provide population or three-factor inference.
\end{{enumerate}}

% INTERNAL HOLD: the final system-level Conclusions still require the remaining
% high-loading numerical-CT endpoint and the dependent K5 synthesis.
{{\small\itshape\raggedright
No final conclusion relating breakthrough to resolved structural response is released from this
working fragment.\par}}"""

    record = {
        "schema_version": 8,
        "status": "complete_working_front_back_for_terminal_p1_p2_m1_m2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "formal_case_count": 35,
        "baseline_case_count": 25,
        "fdw_verdict": verdict,
        "fdw_mode_ranks": fdw_mode_ranks,
        "benchmark_headline_metrics": headline,
        "benchmark_r_validation": {
            "path": str(benchmark_r_path),
            "sha256": digest(benchmark_r_path),
            "status": benchmark_r["status"],
            "check_count": int(benchmark_r["check_count"]),
        },
        "pairwise_model_form": {
            "pairwise_contrast_count": int(pairwise["pairwise_contrast_count"]),
            "maximum_interaction_events": int(
                pairwise["maximum_absolute_btc_interaction_particle_count"]
            ),
            "interactions_above_one_event": int(
                pairwise["interactions_exceeding_one_particle_btc_resolution"]
            ),
            "resolved_rmst_directions": int(
                pairwise["rmst_interactions_with_resolved_direction"]
            ),
            "condition_sign_reversals": int(
                pairwise["btc_contrasts_with_condition_sign_reversal"]
            ),
            "r_check_count": int(pairwise_r["check_count"]),
            "r_first_passage_source_count": len(
                pairwise_r["input_sha256"]["first_passage"]
            ),
        },
        "remaining_terminal_dependencies": ["P4", "K5"],
        "inputs": {
            str(path.relative_to(root)): {"sha256": digest(path)} for path in inputs
        },
    }
    return abstract, conclusions, record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-abstract", type=Path, required=True)
    parser.add_argument("--out-conclusions", type=Path, required=True)
    parser.add_argument("--out-provenance", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    abstract, conclusions, record = generate(root)
    args.out_abstract.parent.mkdir(parents=True, exist_ok=True)
    args.out_abstract.write_text(abstract + "\n", encoding="utf-8")
    args.out_conclusions.write_text(conclusions + "\n", encoding="utf-8")
    record["outputs"] = {
        "abstract": {
            "path": str(args.out_abstract.resolve()),
            "sha256": digest(args.out_abstract),
        },
        "conclusions": {
            "path": str(args.out_conclusions.resolve()),
            "sha256": digest(args.out_conclusions),
        },
    }
    args.out_provenance.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
