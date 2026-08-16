#!/usr/bin/env python3
"""Generate a traced Results fragment from the terminal 35-case evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def named(rows: list[dict], model: str) -> dict:
    return next(row for row in rows if row["model"] == model)


MODEL_DISPLAY_NAMES = {
    "intercept_only": "the intercept-only null model",
    "size_only": "the size-only model",
    "velocity_only": "the velocity-only model",
    "force_ratio_only": "the $F_d/W$-only model",
    "pore_transit_stokes_only": "the pore-transit Stokes model",
    "force_plus_geometry": "the force-plus-geometry model",
    "size_velocity_interaction": "the size--velocity interaction model",
}


def model_display_name(value: str) -> str:
    """Return a manuscript-readable name for a machine model identifier."""
    try:
        return MODEL_DISPLAY_NAMES[value]
    except KeyError as error:
        raise ValueError(f"Unknown descriptor model: {value}") from error


def summary_row(summary: list[dict], threshold: int, metric: str) -> dict:
    """Return one unique common-age threshold--metric row."""

    rows = [
        row
        for row in summary
        if row["minimum_later_crossed_particles"] == threshold
        and row["metric"] == metric
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected one common-age summary row for threshold={threshold}, "
            f"metric={metric}; got {len(rows)}"
        )
    return rows[0]


def time_summary_row(
    summary: list[dict], target_age_s: float, threshold: int, metric: str
) -> dict:
    """Return one unique target-age, threshold and metric row."""

    rows = [
        row
        for row in summary
        if row["target_age_s"] == target_age_s
        and row["minimum_later_crossed_particles"] == threshold
        and row["metric"] == metric
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected one multi-age row for age={target_age_s}, "
            f"threshold={threshold}, metric={metric}; got {len(rows)}"
        )
    return rows[0]


def pathway_score_summary_row(
    summary: list[dict], target_age_s: float, threshold: int
) -> dict:
    """Return one unique fixed-score age and event-threshold row."""

    rows = [
        row
        for row in summary
        if row["target_age_s"] == target_age_s
        and row["minimum_later_crossed_particles"] == threshold
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected one pathway-score row for age={target_age_s}, "
            f"threshold={threshold}; got {len(rows)}"
        )
    return rows[0]


def pathway_score_leave_one_out_rows(
    summary: list[dict], target_age_s: float, threshold: int
) -> list[dict]:
    """Return the five feature-omission rows for one age and event threshold."""

    rows = [
        row
        for row in summary
        if row["target_age_s"] == target_age_s
        and row["minimum_later_crossed_particles"] == threshold
    ]
    expected = set(FEATURE_NAMES)
    observed = {str(row["omitted_feature"]) for row in rows}
    if len(rows) != len(expected) or observed != expected:
        raise ValueError(
            f"Expected five pathway-score omissions for age={target_age_s}, "
            f"threshold={threshold}; got {sorted(observed)}"
        )
    return rows


FEATURE_NAMES = (
    "net_axial_displacement",
    "axial_transport_efficiency",
    "sampled_tortuosity",
    "sampled_transverse_to_axial_path",
    "sampled_bed_proximity_fraction",
)


def wall_band_row(bands: list[dict], band_dp: float) -> dict:
    """Return one unique geometry-normalized wall-band row."""

    rows = [row for row in bands if row["wall_band_dp"] == band_dp]
    if len(rows) != 1:
        raise ValueError(
            f"Expected one wall-enrichment row for band={band_dp}; got {len(rows)}"
        )
    return rows[0]


def generate(root: Path) -> tuple[str, dict]:
    tables = root / "results/production/open_outlet_evidence/tables"
    common_age_root = root / "results/production/common_age_time_sensitivity"
    claims_path = tables / "open_outlet_audited_claims.json"
    model_path = tables / "mechanistic_model_comparison.json"
    sources_path = tables / "open_outlet_synthesis_input_provenance.json"
    formal_path = root / "results/production/formal_case_gates/formal_case_gate_audit.json"
    interval_path = tables / "open_outlet_interval_monotonicity.json"
    common_age_path = tables / "open_outlet_common_age_pathway_robustness.json"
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
    count_sensitivity_path = (
        tables / "open_outlet_decomposition_count_sensitivity.json"
    )
    inputs = (
        claims_path,
        model_path,
        sources_path,
        formal_path,
        interval_path,
        common_age_path,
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
        count_sensitivity_path,
    )
    (
        claims,
        _,
        sources,
        formal,
        interval,
        common_age,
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
        _,
        count_sensitivity,
    ) = (
        read_json(path) if path.suffix == ".json" else None for path in inputs
    )
    with baseline_matrix_path.open(encoding="utf-8", newline="") as handle:
        baseline_rows = list(csv.DictReader(handle))
    bed_hashes = {
        row.get("bed_data_sha256", "")
        for row in baseline_rows
        if len(row.get("bed_data_sha256", "")) == 64
    }

    if claims.get("baseline_cases") != 25:
        raise ValueError("Expected 25 terminal baseline cases")
    if (
        formal.get("all_35_formal_case_gates_passed") is not True
        or formal.get("passed_case_count") != 35
        or formal.get("case_count") != 35
    ):
        raise ValueError("Expected 35/35 formal transport checks")
    if (
        sources.get("status") != "complete_terminal_synthesis_sources"
        or sources.get("case_count") != 35
        or len(sources.get("cases", {})) != 35
    ):
        raise ValueError("Terminal synthesis provenance does not bind 35 cases")
    if (
        interval.get("status") != "complete"
        or interval.get("matrix_cells") != 25
        or interval.get("adjacent_comparisons") != 40
    ):
        raise ValueError("Interval-aware monotonicity summary is incomplete")
    if (
        common_age.get("status") != "complete"
        or common_age.get("mixed_outcome_runs") != 11
        or common_age.get("landmark", {}).get("observed_age_min_s") != 0.00567
        or common_age.get("landmark", {}).get("observed_age_max_s") != 0.00567
    ):
        raise ValueError("Common-age pathway summary is incomplete")
    if (
        common_age_time.get("status") != "complete"
        or common_age_time.get("target_ages_s") != [0.001, 0.0025, 0.005]
        or common_age_time.get("expected_runs") != 11
        or len(common_age_time.get("particle_table_inputs", [])) != 33
        or common_age_time.get("risk_sets_nonincreasing_with_age") is not True
        or [
            row.get("observed_age_min_s")
            for row in common_age_time.get("age_records", [])
        ]
        != [0.00162, 0.00324, 0.00567]
        or len(common_age_time.get("transition_summary", [])) != 14
    ):
        raise ValueError("Multi-age pathway summary is incomplete")
    if (
        pathway_score.get("status") != "complete"
        or pathway_score.get("schema_version") != 2
        or pathway_score.get("target_ages_s") != [0.001, 0.0025, 0.005]
        or pathway_score.get("expected_runs") != 11
        or len(pathway_score.get("particle_table_inputs", [])) != 33
        or pathway_score.get("risk_sets_nonincreasing_with_age") is not True
        or pathway_score.get("score_definition", {}).get("fitting_or_tuning")
        != "none"
        or len(pathway_score.get("score_definition", {}).get("features", [])) != 5
        or len(pathway_score.get("leave_one_feature_out_summary", [])) != 60
        or "No omission is selected using the outcome"
        not in pathway_score.get("leave_one_feature_out_definition", "")
    ):
        raise ValueError("Fixed common-age pathway score is incomplete")
    middle_to_late_core_transitions = [
        row
        for row in common_age_time["transition_summary"]
        if row["metric_family"] == "core"
        and row["earlier_target_age_s"] == 0.0025
        and row["later_target_age_s"] == 0.005
    ]
    if (
        len(middle_to_late_core_transitions) != 5
        or any(
            row["lost_expected_direction"] != 0
            for row in middle_to_late_core_transitions
        )
    ):
        raise ValueError("Core pathway directions revert after the middle landmark")
    if (
        wall_geometry.get("status") != "complete"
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
        or top_lid_multiframe.get("top_lid_endpoint", {}).get("event_count")
        != 30
        or top_lid_multiframe.get("other_endpoint", {}).get("event_count")
        != 12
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
    ):
        raise ValueError("Void-normalized wall-event summary is incomplete")
    wall_void_bed_bands = {
        float(row["wall_band_dp"]): row
        for row in wall_void_bed_sensitivity.get("bands", [])
    }
    if (
        wall_void_bed_sensitivity.get("status")
        != "complete_three_bed_clean_outlet_reference_sensitivity"
        or wall_void_bed_sensitivity.get("matrix_sha256")
        != digest(baseline_matrix_path)
        or wall_void_bed_sensitivity.get("bed_count") != 3
        or wall_void_bed_sensitivity.get("crossing_condition_count") != 7
        or wall_void_bed_sensitivity.get("resolved_events_from_b401") != 42
        or wall_void_bed_sensitivity.get("resolution_um") != 2.5
        or set(wall_void_bed_bands) != {0.5, 1.0}
    ):
        raise ValueError("Three-bed clean-outlet sensitivity is incomplete")
    if (
        cross_bed_replication.get("status")
        != "insufficient_for_cross_bed_pathway_replication"
        or cross_bed_replication.get("reporting_horizon_s") != 0.04
        or cross_bed_replication.get("case_count_all_three_beds") != 9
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
        raise ValueError("Cross-bed first-passage sufficiency result is incomplete")
    if (
        count_sensitivity.get("status") != "complete"
        or count_sensitivity.get("baseline_event_count") != 42
        or count_sensitivity.get("perturbation_count") != 32
        or count_sensitivity.get("nonadditive_remainder_largest_perturbations")
        != 32
        or count_sensitivity.get("event_concentration", {})
        .get("largest_cell", {})
        .get("event_count")
        != 24
        or count_sensitivity.get("event_concentration", {}).get(
            "two_largest_cells_event_count"
        )
        != 32
        or count_sensitivity.get("nonzero_cell_erasure", {}).get(
            "stress_test_count"
        )
        != 7
        or count_sensitivity.get("nonzero_cell_erasure", {}).get(
            "nonadditive_remainder_largest_stress_tests"
        )
        != 7
    ):
        raise ValueError("Count and cell-erasure decomposition sensitivity is incomplete")

    response = claims["baseline_response_range"]
    monotonic = claims["monotonicity"]
    decomposition = claims["controlled_effect_scale_audit"][
        "two_factor_descriptive_decomposition"
    ]
    wall = claims["top_wall_proximity_diagnostic"]
    contrast = claims["within_run_outcome_contrasts"]
    verdict = claims["fdw_descriptor_robustness"]
    near = claims["near_equal_fdw_pair_comparison"]
    sensitivity = claims["realization_and_window_sensitivity"]
    levels = claims["operational_criterion_sensitivity"]["reporting_level_summary"]
    case_rows = claims["model_ranking_by_case_loocv_rmse"]
    size_rows = claims["model_ranking_by_held_out_size_level_rmse"]
    velocity_best = claims["model_ranking_by_held_out_velocity_level_rmse"][0]
    packing_best = claims["model_ranking_by_independent_packing_transfer_rmse"][0]
    case_best, case_fdw = case_rows[0], named(case_rows, "force_ratio_only")
    size_best, size_fdw = size_rows[0], named(size_rows, "force_ratio_only")
    release = sensitivity["release_seed"][0]
    windows = sensitivity["observation_window"]
    age_summary = common_age["summary"]
    age_tortuosity = summary_row(age_summary, 1, "sampled_tortuosity")
    age_transverse = summary_row(
        age_summary, 1, "sampled_transverse_to_axial_path"
    )
    age_proximity = summary_row(
        age_summary, 1, "sampled_bed_proximity_fraction"
    )
    age_displacement = summary_row(age_summary, 1, "net_axial_displacement")
    age_efficiency = summary_row(age_summary, 1, "axial_transport_efficiency")
    age_backtracking = summary_row(
        age_summary, 1, "sampled_backtracking_fraction"
    )
    age_velocity = summary_row(age_summary, 1, "mean_axial_velocity")
    age_threshold_2 = summary_row(age_summary, 2, "sampled_tortuosity")
    age_threshold_5 = summary_row(age_summary, 5, "sampled_tortuosity")
    age_threshold_10 = summary_row(age_summary, 10, "sampled_tortuosity")
    time_summary = common_age_time["summary"]
    early_displacement = time_summary_row(
        time_summary, 0.001, 1, "net_axial_displacement"
    )
    early_efficiency = time_summary_row(
        time_summary, 0.001, 1, "axial_transport_efficiency"
    )
    early_tortuosity = time_summary_row(
        time_summary, 0.001, 1, "sampled_tortuosity"
    )
    early_transverse = time_summary_row(
        time_summary, 0.001, 1, "sampled_transverse_to_axial_path"
    )
    early_proximity = time_summary_row(
        time_summary, 0.001, 1, "sampled_bed_proximity_fraction"
    )
    middle_core = [
        time_summary_row(time_summary, 0.0025, 1, metric)
        for metric in (
            "net_axial_displacement",
            "axial_transport_efficiency",
            "sampled_tortuosity",
            "sampled_transverse_to_axial_path",
            "sampled_bed_proximity_fraction",
        )
    ]
    middle_core_threshold_5 = [
        time_summary_row(time_summary, 0.0025, 5, metric)
        for metric in (
            "net_axial_displacement",
            "axial_transport_efficiency",
            "sampled_tortuosity",
            "sampled_transverse_to_axial_path",
            "sampled_bed_proximity_fraction",
        )
    ]
    pathway_score_early = pathway_score_summary_row(
        pathway_score["summary"], 0.001, 1
    )
    pathway_score_middle = pathway_score_summary_row(
        pathway_score["summary"], 0.0025, 1
    )
    pathway_score_late = pathway_score_summary_row(
        pathway_score["summary"], 0.005, 1
    )
    pathway_score_early_threshold_5 = pathway_score_summary_row(
        pathway_score["summary"], 0.001, 5
    )
    pathway_score_middle_threshold_5 = pathway_score_summary_row(
        pathway_score["summary"], 0.0025, 5
    )
    pathway_score_late_threshold_5 = pathway_score_summary_row(
        pathway_score["summary"], 0.005, 5
    )
    pathway_score_middle_omissions = pathway_score_leave_one_out_rows(
        pathway_score["leave_one_feature_out_summary"], 0.0025, 1
    )
    pathway_score_late_omissions = pathway_score_leave_one_out_rows(
        pathway_score["leave_one_feature_out_summary"], 0.005, 1
    )
    pathway_score_middle_threshold_5_omissions = (
        pathway_score_leave_one_out_rows(
            pathway_score["leave_one_feature_out_summary"], 0.0025, 5
        )
    )
    pathway_score_late_threshold_5_omissions = (
        pathway_score_leave_one_out_rows(
            pathway_score["leave_one_feature_out_summary"], 0.005, 5
        )
    )
    wall_half = wall_band_row(wall_geometry["bands"], 0.5)
    wall_one = wall_band_row(wall_geometry["bands"], 1.0)
    wall_void_half = wall_band_row(wall_void["primary_bands"], 0.5)
    wall_void_one = wall_band_row(wall_void["primary_bands"], 1.0)
    wall_void_one_convergence = wall_band_row(
        wall_void["resolution_convergence"], 1.0
    )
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
    directional_top_half_resolution = next(
        row
        for row in directional_wall["resolution_sensitivity"]
        if row["wall"] == "z_high" and row["wall_band_dp"] == 0.5
    )
    other_wall_prior_exposure_ratio = (
        f"{top_lid_continuity['other_wall_events_with_upstream_top_lid_exposure']}"
        f"/{top_lid_continuity['other_wall_event_count']}"
    )
    top_lid_condition_continuity_ratio = (
        f"{top_lid_continuity['conditions_with_all_top_lid_events_preexposed']}"
        f"/{top_lid_continuity['conditions_with_top_lid_event']}"
    )
    wall_void_condition_half = wall_band_row(
        wall_void["condition_consistency"], 0.5
    )
    wall_void_condition_one = wall_band_row(
        wall_void["condition_consistency"], 1.0
    )
    wall_void_bed_half = wall_void_bed_bands[0.5]
    wall_void_bed_one = wall_void_bed_bands[1.0]
    count_ranges = count_sensitivity["single_event_ranges"]
    event_concentration = count_sensitivity["event_concentration"]
    erasure = count_sensitivity["nonzero_cell_erasure"]
    erasure_ranges = erasure["ranges"]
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
    }.get(str(verdict["verdict"]))
    if verdict_sentence is None:
        raise ValueError(f"Unknown Fd/W robustness verdict: {verdict['verdict']}")

    text = rf"""% Auto-generated from terminal 35-case transport evidence.

\subsection{{Finite-time size--velocity response and pathway selection}}

All 25 baseline size--velocity cases reached the common \SI{{0.04}}{{s}}
horizon and all 35 trajectories passed the terminal particle-accounting and
numerical checks. Seven baseline cases had non-zero \BTC{{}}, with a maximum
of {response['btc_max']:.4f} ({response['outlet_count_max']} of 3,000 supplied
particles). \BTC{{}} was non-decreasing with velocity in all
{monotonic['velocity_monotonic_sequences']} size sequences, whereas
{monotonic['size_monotonic_sequences']} of {monotonic['size_sequences']} size
sequences were non-increasing. The sole exception occurred at
\SI{{2.5}}{{m/s}}, where \BTC{{}} changed from zero at $d_f/d_p=0.0225$ to
$3.33\times10^{{-4}}$ at 0.025. Propagating the last-before and first-after
\SI{{0.04}}{{s}} saved-frame bounds left all
{interval['velocity_nondecreasing']['robust_expected']} adjacent velocity
comparisons and {interval['size_nonincreasing']['robust_expected']} of
20 adjacent size comparisons directionally resolved, with no overlapping
interval that made the direction ambiguous. The sole size reversal was itself
resolved by these bounds and represented one of 3,000 particles. An exact
descriptive decomposition of the
$5\times5$ grid assigned {100*decomposition['size_main_effect_fraction']:.2f}\%,
{100*decomposition['velocity_main_effect_fraction']:.2f}\% and
{100*decomposition['nonadditive_remainder_fraction']:.2f}\% of the case-grid
sum of squares to size, velocity and the non-additive remainder. Across all
{count_sensitivity['perturbation_count']} unique changes obtained by adding one
event to each cell or removing one from each non-zero cell, the corresponding
ranges were
{100*count_ranges['size_main_effect_fraction']['minimum']:.2f}--{100*count_ranges['size_main_effect_fraction']['maximum']:.2f}\%,
{100*count_ranges['velocity_main_effect_fraction']['minimum']:.2f}--{100*count_ranges['velocity_main_effect_fraction']['maximum']:.2f}\% and
{100*count_ranges['nonadditive_remainder_fraction']['minimum']:.2f}--{100*count_ranges['nonadditive_remainder_fraction']['maximum']:.2f}\%.
The non-additive remainder remained the largest component in all
{count_sensitivity['nonadditive_remainder_largest_perturbations']} changes.
The events themselves were concentrated: the most mobile cell supplied
{event_concentration['largest_cell']['event_count']} of
{count_sensitivity['baseline_event_count']} events
({100*event_concentration['largest_cell']['event_fraction']:.2f}\%), and the
two largest cells supplied
{event_concentration['two_largest_cells_event_count']} events
({100*event_concentration['two_largest_cells_event_fraction']:.2f}\%).
An extreme stress test then set all crossings in each non-zero cell to zero in
turn. The non-additive remainder was still largest in all
{erasure['stress_test_count']} tests and ranged from
{100*erasure_ranges['nonadditive_remainder_fraction']['minimum']:.2f} to
{100*erasure_ranges['nonadditive_remainder_fraction']['maximum']:.2f}\%.
These are descriptive count-sensitivity tests. With one trajectory per cell,
they are not confidence intervals, inferential interaction tests or population
variance decompositions.

\begin{{figure*}}[!htbp]
\centering
\includegraphics[width=0.92\textwidth]{{../../../paper1_rescue_revision/results/production/open_outlet_evidence/figures/open_outlet_btc_matrix.pdf}}
\caption{{Terminal \BTC{{}} of the complete 25-case matrix at
\SI{{0.04}}{{s}}. Rows are the five size ratios and columns are the five gas
velocities; cell labels report \BTC{{}} to four decimal places. An exact
0.0000 denotes no observed crossing within the finite window, not permanent
retention.}}
\label{{fig:terminal-open-outlet-btc-matrix}}
\end{{figure*}}

Whole-trajectory summaries in all {contrast['runs_with_both_outcomes']} runs
containing crossed and censored particles gave lower median tortuosity,
backtracking, transverse-to-axial path ratio and bed-proximity sampling for
the crossed cohort, together with higher axial velocity. These summaries use
each particle's available follow-up and therefore do not isolate early pathway
differences.

Three fixed common-age comparisons removed this unequal follow-up and resolved
how the separation developed. At the first available landmark,
\SI{{1.62}}{{ms}}, axial displacement and bed-proximity exposure followed the
later-crossed direction in {early_displacement['expected_direction']} and
{early_proximity['expected_direction']} of 11 runs, respectively, while
efficiency did so in {early_efficiency['expected_direction']}. Tortuosity and
transverse-to-axial path ratio did so in only
{early_tortuosity['expected_direction']} and
{early_transverse['expected_direction']} runs, with case-median Cliff's deltas
of {early_tortuosity['median_cliffs_delta']:.3f} and
{early_transverse['median_cliffs_delta']:.3f}. By \SI{{3.24}}{{ms}}, the five
core directions occurred in
{min(row['expected_direction'] for row in middle_core)}--{max(row['expected_direction'] for row in middle_core)}
of 11 runs and in all
{middle_core_threshold_5[0]['runs']} runs containing at least five later
crossings. From \SI{{3.24}}{{ms}} to \SI{{5.67}}{{ms}}, none of the five core
metrics lost the expected direction in any run; tortuosity and transverse
travel each gained two. At \SI{{5.67}}{{ms}}, Cliff's delta was negative for tortuosity in
{age_tortuosity['expected_direction']} of {age_tortuosity['runs']} runs
(case median {age_tortuosity['median_cliffs_delta']:.3f}),
transverse-to-axial path ratio in {age_transverse['expected_direction']} of
{age_transverse['runs']} ({age_transverse['median_cliffs_delta']:.3f}) and
bed-proximity sampling in {age_proximity['expected_direction']} of
{age_proximity['runs']} ({age_proximity['median_cliffs_delta']:.3f}).
It was positive for axial displacement in
{age_displacement['expected_direction']} of {age_displacement['runs']} runs
({age_displacement['median_cliffs_delta']:.3f}) and
unobstructed-Stokes-normalized transport efficiency in
{age_efficiency['expected_direction']} of {age_efficiency['runs']}
({age_efficiency['median_cliffs_delta']:.3f}).
A count-sensitivity calculation at \SI{{5.67}}{{ms}} removed runs with fewer
than 5 later-crossed particles; all five directions remained in all
{age_threshold_5['runs']} eligible runs. The four displacement, efficiency,
tortuosity and transverse-path directions also remained in all
{age_threshold_2['runs']} runs with at least 2 crossings and all
{age_threshold_10['runs']} runs with at least 10. Early backtracking and mean
axial velocity followed the expected direction in only
{age_backtracking['expected_direction']} and
{age_velocity['expected_direction']} of 11 runs, respectively, so neither is
treated as a universal early predictor. These casewise effect sizes are
descriptive because particles within a DEM run are correlated and the fixed
design cases are not independent population replicates. The ordered contrast
therefore supports progressive pathway selection over the first few
milliseconds, rather than complete path-geometry separation at the earliest
resolvable age.

A fixed five-feature score tested the same interpretation without fitting a
classifier or choosing weights from the outcomes. Within each run, axial
displacement and Stokes-normalized efficiency ranks were oriented upward,
whereas tortuosity, transverse-to-axial travel and bed-proximity ranks were
oriented downward; their equal-weight mean was compared with later crossing.
Its median within-run concordance (AUC) increased from
{pathway_score_early['median_auc']:.3f} at \SI{{1.62}}{{ms}} to
{pathway_score_middle['median_auc']:.3f} at \SI{{3.24}}{{ms}} and
{pathway_score_late['median_auc']:.3f} at \SI{{5.67}}{{ms}}. The score exceeded
chance in {pathway_score_early['auc_above_chance']}/11,
{pathway_score_middle['auc_above_chance']}/11 and
{pathway_score_late['auc_above_chance']}/11 runs, respectively. Requiring at
least five later crossings reduced the comparison to
{pathway_score_early_threshold_5['runs']} runs: the corresponding medians were
{pathway_score_early_threshold_5['median_auc']:.3f},
{pathway_score_middle_threshold_5['median_auc']:.3f} and
{pathway_score_late_threshold_5['median_auc']:.3f}, with above-chance counts
{pathway_score_early_threshold_5['auc_above_chance']},
{pathway_score_middle_threshold_5['auc_above_chance']} and
{pathway_score_late_threshold_5['auc_above_chance']}. AUC here is a
within-run descriptive concordance probability, not an independently trained
predictor or a population-level uncertainty estimate.
Omitting each feature in turn left the four-feature median AUC between
{min(row['median_auc'] for row in pathway_score_middle_omissions):.3f} and
{max(row['median_auc'] for row in pathway_score_middle_omissions):.3f} at
\SI{{3.24}}{{ms}}, and between
{min(row['median_auc'] for row in pathway_score_late_omissions):.3f} and
{max(row['median_auc'] for row in pathway_score_late_omissions):.3f} at
\SI{{5.67}}{{ms}}. All five omissions remained above chance in 11/11 runs at
\SI{{3.24}}{{ms}}. At \SI{{5.67}}{{ms}}, four omissions did so in 11/11 runs
and omitting bed proximity did so in
{next(row['auc_above_chance'] for row in pathway_score_late_omissions if row['omitted_feature'] == 'sampled_bed_proximity_fraction')}/11.
After requiring at least five later crossings, every omission remained above
chance in all
{pathway_score_middle_threshold_5_omissions[0]['runs']} retained runs at both
ages; the median ranges were
{min(row['median_auc'] for row in pathway_score_middle_threshold_5_omissions):.3f}--{max(row['median_auc'] for row in pathway_score_middle_threshold_5_omissions):.3f}
and
{min(row['median_auc'] for row in pathway_score_late_threshold_5_omissions):.3f}--{max(row['median_auc'] for row in pathway_score_late_threshold_5_omissions):.3f}.
This check excludes dominance by any one of the five chosen directions; it is
not outcome-driven feature selection or external predictive validation.

Of {wall['resolved_first_crossing_positions']} resolved
first outlet events, {wall['crossings_within_0p5dp_of_any_wall']} occurred
within $0.5d_p$ and {wall['crossings_within_1dp_of_any_wall']} within $1d_p$
of a wall; {wall['crossings_core_beyond_1dp_from_any_wall']} were farther than
$1d_p$ from every wall. A clean-bed outlet-plane mask that excluded bed
spheres assigned {wall_void_half['clean_bed_accessible_void_area_fraction']:.3f}
and {wall_void_one['clean_bed_accessible_void_area_fraction']:.3f} of
centre-accessible void to these bands. The observed fractions were
{wall_half['observed_wall_fraction']:.3f} and
{wall_one['observed_wall_fraction']:.3f}, giving void-normalized enrichments
of {wall_void_half['clean_bed_void_normalized_enrichment']:.2f} and
{wall_void_one['clean_bed_void_normalized_enrichment']:.2f}. Their
leave-one-crossing-run-out ranges were
{wall_void_half['leave_one_crossing_run_out_enrichment_min']:.2f}--{wall_void_half['leave_one_crossing_run_out_enrichment_max']:.2f}
and {wall_void_one['leave_one_crossing_run_out_enrichment_min']:.2f}--{wall_void_one['leave_one_crossing_run_out_enrichment_max']:.2f};
the latter was {wall_void_one_convergence['clean_bed_void_normalized_enrichment_min']:.3f}--{wall_void_one_convergence['clean_bed_void_normalized_enrichment_max']:.3f}
over 2.5--10~\si{{\micro\metre}} masks. With each crossing condition weighted
once, both bands exceeded their clean-bed reference in
{wall_void_condition_half['conditions_with_enrichment_above_one']}/{wall_void_condition_half['crossing_condition_count']}
conditions; condition-level enrichment ranges were
{wall_void_condition_half['condition_enrichment_min']:.2f}--{wall_void_condition_half['condition_enrichment_max']:.2f}
and
{wall_void_condition_one['condition_enrichment_min']:.2f}--{wall_void_condition_one['condition_enrichment_max']:.2f}.
The aggregate signal was strongly directional:
{directional_wall['top_wall_summary']['nearest_top_wall_event_count']} of 42
events were nearest the physical $z_\mathrm{{high}}$ lid. Within $0.5d_p$ of
that lid, {directional_top_half['observed_wall_events']}/42 events occurred
versus a {directional_top_half['clean_bed_accessible_void_area_fraction']:.4f}
clean-bed accessible-void fraction, giving
{directional_top_half['clean_bed_void_normalized_enrichment']:.2f}-fold
enrichment
({directional_top_half['leave_one_crossing_run_out_enrichment_min']:.2f}--{directional_top_half['leave_one_crossing_run_out_enrichment_max']:.2f}
after leaving out one crossing condition;
{directional_top_half_resolution['enrichment_min']:.3f}--{directional_top_half_resolution['enrichment_max']:.3f}
over 2.5--10~\si{{\micro\metre}} masks). At $1d_p$, the corresponding result
was {directional_top_one['observed_wall_events']}/42 versus
{directional_top_one['clean_bed_accessible_void_area_fraction']:.4f}, or
{directional_top_one['clean_bed_void_normalized_enrichment']:.2f}-fold.
All {top_lid_continuity['top_lid_event_count']} $z_\mathrm{{high}}$ events
had already entered the predeclared upstream top-lid layer before passage,
whereas this occurred for only
{other_wall_prior_exposure_ratio} events assigned to the other walls. All
{top_lid_condition_continuity_ratio} conditions containing a top-lid event
retained this correspondence; leaving out one crossing condition
gave a top-minus-other exposure-fraction difference of
{top_lid_continuity['leave_one_condition_out_exposure_fraction_difference_min']:.3f}--{top_lid_continuity['leave_one_condition_out_exposure_fraction_difference_max']:.3f}.
Thus the directional concentration is not confined to the first saved outlet
frame. The full saved histories resolved the scale of that continuity. At the
bed-particle scale, 28/30 top-lid events, versus 5/12 other-wall events, were
observed within $1d_p$ of the lid for at least four consecutive pre-passage
frames. The top-lid median was 37 frames spanning \SI{{29.16}}{{ms}} between
saved times; all 5 contributing conditions retained a majority and the
leave-one-condition-out fraction was 0.92--1.00. At the much tighter
fine-particle scale, however, only 2/30 top-lid events were within one fine
diameter at the last pre-passage frame, and none retained that band for four
consecutive frames. The evidence therefore supports a persistent bed-scale
near-lid pathway, not continuous fine-scale wall contact, a force history or
a resolved gas-flux channel.
The directional result was nevertheless already strongly organized at the
first saved state, no later than
\SI{{{1000 * release_position_memory['first_observation_lag_upper_bound_s']:.2f}}}{{ms}}
after insertion. All
{release_position_memory['source_particle_row_count']:,} supplied-particle rows
and all {release_position_memory['formal_event_count']} events shared that
same upper-bound lag, excluding unequal first-observation age as the source of
the comparison, but not particle motion within the interval. Of the 42 passages,
{release_position_memory['events_from_upper_z_quartile']}/42 came from the
upper within-condition quartile of first-saved $z$ position
({release_position_memory['event_upper_z_quartile_enrichment']:.2f}-fold
relative to its 0.25 supplied-particle fraction), including all
{release_position_memory['top_lid_events_from_upper_z_quartile']}/30
$z_\mathrm{{high}}$ passages. On the fixed cutoff-sensitivity grid, the
50th--75th percentiles all selected the same 35/42 events; even the 80th
percentile retained 34/42, including all 30 $z_\mathrm{{high}}$ passages.
These secondary cutoffs are descriptive checks rather than additional
significance tests. Among the 30 $z_\mathrm{{high}}$ passages,
{release_position_memory['top_lid_clearance_focusing']['events_moved_closer_to_top_lid']}/30
moved closer to the lid between the first saved and first post-crossing
frames. Median particle-surface clearance decreased from
{release_position_memory['top_lid_clearance_focusing']['first_saved_top_lid_clearance_median_over_dp']:.3f}
to
{release_position_memory['top_lid_clearance_focusing']['first_crossing_top_lid_clearance_median_over_dp']:.3f}$d_p$,
with a paired median contraction of
{release_position_memory['top_lid_clearance_focusing']['paired_clearance_contraction_median_over_dp']:.3f}$d_p$.
At that crossing frame, 22/30 were within $0.25d_p$ and 26/30 within
$0.5d_p$ of the lid; the paired-contraction interquartile range was
{release_position_memory['top_lid_clearance_focusing']['paired_clearance_contraction_quartiles_over_dp'][0]:.3f}--{release_position_memory['top_lid_clearance_focusing']['paired_clearance_contraction_quartiles_over_dp'][1]:.3f}$d_p$,
so the median change was not produced by a few extreme trajectories.
This contraction is not lid-specific: the endpoint-conditioned control found
movement towards the eventual nearest outlet wall for
{endpoint_wall_convergence['overall']['events_moved_closer_to_endpoint_wall']}/42
events, including
{endpoint_wall_convergence['other_walls']['events_moved_closer_to_endpoint_wall']}/12
other-wall events. Their median contraction was
{endpoint_wall_convergence['other_walls']['clearance_contraction_median_over_dp']:.3f}$d_p$,
larger than the
{endpoint_wall_convergence['top_lid']['clearance_contraction_median_over_dp']:.3f}$d_p$
top-lid value. The paired decrease is therefore an endpoint-conditioned
wall-convergence description, not independent evidence for lid-specific
outlet focusing.
Nearest-wall assignment was also not sustained by geometric near-ties:
requiring first-to-second wall-clearance margins of at least $0.10d_p$ and
$0.25d_p$ increased the top-lid shares from 30/42 to 24/31 and 23/27,
respectively.
The top-lid contraction spanned passage times: 8/8 events in the inclusive
earliest crossing-time quartile and 9/10 in the inclusive latest quartile
moved closer. Within the largest contributing condition the corresponding
counts were 5/5 and 6/7; across all 30 events the descriptive Spearman
correlation between crossing time and fractional clearance reduction was
0.122.
All 5/5 contributing conditions had a majority moving closer, and the
leave-one-condition-out fraction was
{release_position_memory['top_lid_clearance_focusing']['leave_one_condition_out_moved_closer_fraction_range'][0]:.2f}--{release_position_memory['top_lid_clearance_focusing']['leave_one_condition_out_moved_closer_fraction_range'][1]:.2f}.
This paired saved-frame result does not reconstruct continuous wall following,
force histories, local gas flux or motion before the first frame. The
first-saved nearest-wall identity matched
the outlet nearest wall for
{release_position_memory['wall_identity_match_count']}/42 events, compared
with {release_position_memory['expected_wall_identity_match_count']:.2f}
expected from the four within-condition supplied-particle wall shares
({release_position_memory['wall_identity_match_enrichment']:.2f}-fold;
{release_position_memory['leave_one_condition_out_wall_identity_enrichment_min']:.2f}--{release_position_memory['leave_one_condition_out_wall_identity_enrichment_max']:.2f}
after leaving out one crossing condition).
Under a finite-source randomization that fixed each condition's event count
and endpoint-wall composition but sampled event identities without replacement
from its 3,000 supplied particles, factorizing condition assignments gave
one-sided tails of
\num{{{release_position_memory['finite_source_randomization']['upper_z_quartile']['exact_one_sided_tail_probability']:.3e}}}
and
\num{{{release_position_memory['finite_source_randomization']['wall_identity_match']['exact_one_sided_tail_probability']:.3e}}}.
To avoid treating the shared-seed conditions as independent, a linear program
then retained the exact per-condition finite-source marginals while allowing
arbitrary cross-condition dependence. The sharp maximum tails over all such
joint distributions were
\num{{{release_position_memory['finite_source_randomization']['arbitrary_cross_condition_dependence_bounds']['upper_z_quartile']['sharp_maximum_one_sided_tail_probability']:.3e}}}
and
\num{{{release_position_memory['finite_source_randomization']['arbitrary_cross_condition_dependence_bounds']['wall_identity_match']['sharp_maximum_one_sided_tail_probability']:.3e}}}.
Both calculations are conditional reference measures, not population-level
$p$ values.
Accordingly, the top-lid concentration is best described as first-state
release-position memory with a persistent bed-scale near-lid pathway and
generic endpoint-wall convergence, rather than lid-specific outlet focusing
or a bed-generated universal wall channel.
Replacing the static denominator with each of the three accepted clean beds
gave only {wall_void_bed_half['reference_substitution_enrichment_min']:.2f}--{wall_void_bed_half['reference_substitution_enrichment_max']:.2f}
and {wall_void_bed_one['reference_substitution_enrichment_min']:.2f}--{wall_void_bed_one['reference_substitution_enrichment_max']:.2f}.
The seven conditions share one packed bed and are not independent packing
replicates; only b401 is event-paired, so the other beds test denominator
sensitivity rather than independent passage replication. In the separate
frozen packing-repeat subset, the six b501/b601 runs contained only
{cross_bed_replication['independent_repeat_first_passage_count']} first
passage among {cross_bed_replication['independent_repeat_particle_count']:,}
particle trajectories by \SI{{0.04}}{{s}}; that single resolved event was
within $0.5d_p$ of a wall, but no diameter produced passages in two or more
beds. It is therefore spatially consistent with the wall-pathway
interpretation but cannot establish cross-bed replication. This clean-bed
reference includes
near-wall porosity at the outlet plane but not local gas-flux redistribution
or transient fine-particle blockage. It therefore shows geometric enrichment
of outlet events near the boundary relative to clean-bed void area, not a
hydrodynamic wall-channeling coefficient or universal wall-bypass criterion.
More specifically, it is a release-position-conditioned near-lid pathway
rather than an isotropic wall effect or a bulk-bed transport law.

\begin{{figure*}}[!htbp]
\centering
\includegraphics[width=0.94\textwidth]{{../../../paper1_rescue_revision/results/production/open_outlet_evidence/figures/open_outlet_wall_void_mechanism.pdf}}
\caption{{Clean-bed outlet geometry and 42 resolved first passages.
(a) Crossing coordinates; dashed lines mark the $1d_p$ wall band.
(b) Event fractions versus size-weighted accessible-void fractions
at \SI{{2.5}}{{\micro\metre}} resolution. Small pairs: seven same-bed
conditions; large markers: event-weighted totals. Ratios show geometric
enrichment, not gas flux. (c) Mutually exclusive nearest-wall normalization
shows that the enrichment is dominated by the physical
$z_\mathrm{{high}}$ lid. (d) First-saved nearest-wall identity versus outlet
nearest-wall identity for the same 42 event trajectories; diagonal cells
denote retained wall identity. The 11.57 reference matches are obtained from
the four supplied-particle wall shares within each condition, not from
independent particle replicates. (e) Fraction of top-lid and other-wall
endpoint events retained within one bed-particle or fine-particle diameter
for at least four consecutive pre-passage saved frames. These are descriptive
saved-frame counts; they do not establish continuous contact between frames.}}
\label{{fig:terminal-wall-void-mechanism}}
\end{{figure*}}

\begin{{figure*}}[!htbp]
\centering
\includegraphics[width=0.94\textwidth]{{../../../paper1_rescue_revision/results/production/open_outlet_evidence/figures/open_outlet_first_passage_survival.pdf}}
\caption{{Finite-window first passage and pathway selection. (a) Kaplan--Meier
not-yet-crossed fractions for representative retained-side, intermediate and
mobile-side conditions; right-censored particles remain in the risk sets.
(b) Within-run Cliff's $\delta$ at \SI{{5.67}}{{ms}} for later-crossed versus
censored cohorts in 11 runs. (c) Within-run Spearman $\rho$ between axial
efficiency $\eta_x$ and four path descriptors across the complete
35-trajectory design at the same age. (d) Cumulative terminal depth fractions
in two zero-\BTC{{}} cases with different $F_d/W$. Points and boxes in (b,c)
summarize run-level effects; correlated particles are not independent
replicates.}}
\label{{fig:terminal-open-outlet-first-passage}}
\end{{figure*}}

\subsection{{Descriptor sufficiency, realizations and observation window}}

The seven-model comparison rejects a universal standalone interpretation of
$F_d/W$. In case leave-one-out prediction, {model_display_name(case_best['model'])}
was best ($\mathrm{{RMSE}}={case_best['rmse_loocv_btc']:.6g}$), while the
force-ratio model ranked {case_fdw['rank']}
($\mathrm{{RMSE}}={case_fdw['rmse_loocv_btc']:.6g}$). Holding out complete
size levels selected {model_display_name(size_best['model'])}
($\mathrm{{RMSE}}={size_best['rmse_btc']:.6g}$), ahead of the third-ranked
force-ratio model ($\mathrm{{RMSE}}={size_fdw['rmse_btc']:.6g}$). In contrast,
the force-ratio model was best for complete-velocity holdout
($\mathrm{{RMSE}}={velocity_best['rmse_btc']:.6g}$) and transfer to b501 and
b601 ($\mathrm{{RMSE}}={packing_best['rmse_btc']:.6g}$). {verdict_sentence}
It remains a useful mobility coordinate, but not a sufficient general
predictor. Among {near['pair_count']}
pairs matched within {100*near['maximum_relative_fdw_mismatch']:.2f}\% in
$F_d/W$, {near['btc_nonzero_state_discordant_pairs']} differed in whether any
crossing occurred, and the median absolute difference in the 99th-percentile
front was {near['median_absolute_x99_difference_over_dp']:.3f}$d_p$.

\begin{{figure*}}[!htbp]
\centering
\includegraphics[width=0.92\textwidth]{{../../../paper1_rescue_revision/results/production/open_outlet_evidence/figures/mechanistic_descriptor_comparison.pdf}}
\caption{{Descriptor sufficiency across held-out designs. (a) Observed versus
case-LOOCV predicted \BTC{{}} for four representative candidates; the dashed
line denotes equality. (b) RMSE of all seven models under case, complete-size,
complete-velocity and independent-bed holdout; the ordinate is logarithmic.
(c) Larger-minus-smaller \BTC{{}} versus $x_{{99}}/d_p$ for eight case pairs
matched within 2.84\% in $F_d/W$; colour denotes pair-mean $F_d/W$ and dashed
lines denote zero difference. The comparison evaluates transfer, not a
universal scalar threshold or population uncertainty.}}
\label{{fig:terminal-descriptor-comparison}}
\end{{figure*}}

At $d_f/d_p=0.0225$, $u_g=\SI{{2.0}}{{m/s}}$ and \SI{{0.04}}{{s}}, five release
realizations gave \BTC{{}} from {release['btc_min']:.6f} to
{release['btc_max']:.6f} (mean {release['btc_mean']:.6f}), whereas three
independent packings all gave zero. These samples bound realization
sensitivity but do not estimate a population distribution. Observation
duration had a larger effect: mean \BTC{{}} across three matched realizations
increased from {windows[0]['btc_mean']:.6f} at \SI{{0.04}}{{s}} to
{windows[1]['btc_mean']:.6f} at \SI{{0.08}}{{s}} and
{windows[2]['btc_mean']:.6f} at \SI{{0.12}}{{s}}. All three reached the
0.5\%, 1\% and 2\% count levels---respectively
{levels[0]['minimum_unique_outlet_crossings']},
{levels[1]['minimum_unique_outlet_crossings']} and
{levels[2]['minimum_unique_outlet_crossings']} unique outlet crossings among
3,000 supplied particles---by \SI{{0.12}}{{s}}, with median first
attainment at \SI{{{levels[0]['first_reached_time_median_s']:.5f}}}{{s}},
\SI{{{levels[1]['first_reached_time_median_s']:.5f}}}{{s}} and
\SI{{{levels[2]['first_reached_time_median_s']:.5f}}}{{s}}. Saved-frame
intervals were no wider than
\SI{{{max(row['first_reached_time_interval_width_max_s'] for row in levels):.5f}}}{{s}}.
These are finite-count reporting markers, not critical material thresholds.

\begin{{figure*}}[!htbp]
\centering
\includegraphics[width=0.88\textwidth]{{../../../paper1_rescue_revision/results/production/open_outlet_evidence/figures/open_outlet_reporting_sensitivity.pdf}}
\caption{{Release-realization and observation-window sensitivity, including
saved-frame first-attainment intervals for the 0.5\%, 1\% and 2\% reporting
levels (15, 30 and 60 unique outlet crossings among 3,000 supplied particles).
Open downward symbols denote right censoring at the run endpoint;
these levels are reporting markers, not critical thresholds.}}
\label{{fig:terminal-reporting-sensitivity}}
\end{{figure*}}
"""
    record = {
        "schema_version": 1,
        "status": "complete_terminal_transport_manuscript_fragment",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "formal_case_count": 35,
        "baseline_case_count": 25,
        "fdw_verdict": verdict["verdict"],
        "inputs": {
            str(path.relative_to(root)): {"sha256": digest(path)} for path in inputs
        },
        "claim_boundary": (
            "Terminal P1/P2 evidence only; excludes unfinished high-loading CT "
            "and two-factor model-form interaction results."
        ),
    }
    return text, record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-tex", type=Path, required=True)
    parser.add_argument("--out-provenance", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    text, record = generate(root)
    args.out_tex.parent.mkdir(parents=True, exist_ok=True)
    args.out_tex.write_text(text, encoding="utf-8")
    record["output"] = {
        "path": str(args.out_tex.resolve()),
        "sha256": digest(args.out_tex),
    }
    args.out_provenance.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
