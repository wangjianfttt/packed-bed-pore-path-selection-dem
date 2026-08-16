#!/usr/bin/env python3
"""Populate Paper 1 prose placeholders from hash-verified audited evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


MODEL_DISPLAY_NAMES = {
    "intercept_only": "the intercept-only null model",
    "size_only": "the size-only model",
    "velocity_only": "the velocity-only model",
    "force_ratio_only": "the $F_d/W$-only model",
    "pore_transit_stokes_only": "the pore-transit Stokes model",
    "force_plus_geometry": "the force-plus-geometry model",
    "size_velocity_interaction": "the size--velocity interaction model",
}
EXPECTED_MODELS = set(MODEL_DISPLAY_NAMES)
K5_EQUAL_COUNT_CLASSIFICATIONS = {
    "same_direction_realized_stronger",
    "same_direction_realized_not_stronger",
    "opposite_directions",
    "one_or_both_unchanged",
}
PAIRWISE_ABSTRACT_TOKEN = "@@INSERT_PAIRWISE_MODEL_FORM_ABSTRACT_RESULT@@"
HIGH_LOADING_ABSTRACT_TOKEN = (
    "@@INSERT_HIGH_LOADING_POSTFEED_MECHANISM_ABSTRACT@@"
)
K5_DIRECTION_ABSTRACT_TOKEN = "@@INSERT_K5_EQUAL_COUNT_DIRECTION_ABSTRACT@@"

STAGE_TRANSITION_DISPLAY = {
    "passable static route -> entry": "nominal static-route availability to realized entry",
    "entry -> 0.25 dp": "entry to a penetration depth of $0.25d_p$",
    "0.25 dp -> 0.5 dp": "$0.25d_p$ to $0.5d_p$",
    "0.5 dp -> 1 dp": "$0.5d_p$ to $1d_p$",
    "1 dp -> 2 dp": "$1d_p$ to $2d_p$",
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


EXPECTED_PLACEHOLDERS = {
    "@@INSERT_STATIC_ACCESS_DYNAMIC_PASSAGE_CONCLUSION@@",
    "@@INSERT_AUDITED_MATRIX_TREND_CONCLUSION@@",
    "@@REPORT_MONOTONICITY_WITH_EXCEPTIONS@@",
    "@@REPORT_RESPONSE_SURFACE_AND_OPERATIONAL_REGIMES_WITHOUT_UNIVERSAL_THRESHOLD@@",
    "@@INSERT_FIRST_PASSAGE_KM_AND_RMST_COMPARISON@@",
    "@@INSERT_CROSSED_VS_CENSORED_RETARDATION_TORTUOSITY_BACKTRACKING_COMPARISON@@",
    "@@INSERT_CROSSED_VS_CENSORED_BED_PROXIMITY_AND_CLEARANCE_COMPARISON@@",
    "@@INSERT_COMMON_AGE_LANDMARK_MECHANISM_COMPARISON@@",
    "@@INSERT_TOP_WALL_PROXIMITY_WHOLE_POPULATION_AND_CROSSED_FRACTIONS@@",
    "@@INSERT_FORCE_ONLY_VS_FORCE_PLUS_GEOMETRY_VS_INTERACTION_ERRORS@@",
    "@@INTERPRET_WHAT_FDW_CAPTURES_AND_WHAT_IT_MISSES@@",
    "@@INSERT_RELEASE_SEED_STATISTICS@@",
    "@@INSERT_PACKING_REALIZATION_STATISTICS@@",
    "@@INSERT_CONTROLLED_EFFECT_SCALE_COMPARISON@@",
    "@@INSERT_CONTROLLED_EFFECT_SCALE_CONCLUSION@@",
    "@@INSERT_OBSERVATION_WINDOW_AND_0P5_1_2_PERCENT_REPORTING_LEVEL_STATISTICS@@",
    "@@INSERT_ACHIEVED_LOADING_AND_INSERTION_SHORTFALL_AUDIT@@",
    "@@INSERT_LOADING_ENTRY_SATURATION_COMPARISON@@",
    "@@INSERT_LOADING_ENTRY_SATURATION_CONCLUSION@@",
    "@@INSERT_LOCAL_POROSITY_LOSS_AND_CONNECTED_VOID_LOSS@@",
    "@@INSERT_DIRECT_OCCUPATION_CONTRIBUTION_RANGE@@",
    "@@INSERT_DISCONNECTED_VOID_CHANGE_RANGE@@",
    "@@INSERT_CONNECTED_VOID_DECOMPOSITION_RESIDUAL@@",
    "@@INSERT_CONNECTED_AREA_CONSTRICTION_COMPARISON@@",
    "@@INSERT_HIGH_LOADING_TOPOLOGY_RESOLUTION_INTERPRETATION@@",
    "@@INSERT_HIGH_LOADING_POSTFEED_VOLUME_BALANCE@@",
    "@@INSERT_SCREENING_CLOGGING_PATHWAY@@",
    "@@INSERT_FIVE_CASE_LOADING_BRANCH_SYNTHESIS@@",
    "@@INSERT_EQUAL_COUNT_STATIC_ACCESS_AND_REALIZED_OCCUPANCY_COMPARISON@@",
    "@@INSERT_EQUAL_COUNT_FIRST_ENTRY_AND_UPSTREAM_RETURN_DYNAMICS@@",
    "@@INSERT_INLET_GEOMETRIC_SELECTION_AND_ROUTE_UTILIZATION@@",
    "@@INSERT_STAGEWISE_PENETRATION_SELECTION@@",
    "@@INSERT_EXACT_EQUAL_VOLUME_SIZE_CONTROL@@",
    "@@INSERT_NEAR_MATCHED_SOLID_LOADING_SIZE_COMPARISON@@",
    "@@INSERT_KOZENY_CARMAN_RESISTANCE_RATIO_AND_RELATION_TO_CONNECTIVITY_LOSS@@",
    "@@INSERT_CONDITIONAL_OPERATIONAL_MAP_AND_DUAL_MONITORING_GUIDANCE@@",
    "@@INSERT_REQUESTED_AND_REALIZED_BENCHMARK_FEED_RATE_CALIBRATION@@",
    "@@INSERT_KIKUCHI_BENCHMARK_DESIGN@@",
    "@@INSERT_KIKUCHI_SOURCE_COUNT_VALIDATION_AND_SENSITIVITY_RESULTS@@",
    "@@INSERT_KIKUCHI_BENCHMARK_CONCLUSION@@",
    "@@INSERT_KIKUCHI_FIGURE_CAPTION@@",
    "@@INSERT_FINITE_RE_PAIRED_SENSITIVITY_RESULTS@@",
    "@@INSERT_FULL_VECTOR_STOKES_PAIRED_SENSITIVITY_RESULTS@@",
    "@@INSERT_DYNAMIC_BED_PAIRED_SENSITIVITY_RESULTS@@",
    "@@INSERT_MODEL_FORM_SENSITIVITY_TABLE@@",
    "@@INSERT_PAIRWISE_MODEL_FORM_INTERACTIONS@@",
    "@@INSERT_MODEL_FORM_ROUTE_INTERPRETATION@@",
    "@@INSERT_MODEL_FORM_SENSITIVITY_CONCLUSION@@",
    "@@INSERT_HIGH_LOADING_TOPOLOGY_CONCLUSION@@",
    "@@INSERT_FIVE_CASE_LOADING_BRANCH_CONCLUSION@@",
    "@@INSERT_HIGH_LOADING_POSTFEED_MECHANISM_CONCLUSION@@",
    "@@INSERT_AUDITED_FIRST_PASSAGE_AND_TRAJECTORY_CONCLUSION@@",
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one evidence artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_p4_terminal_process_evidence(
    completion_path: Path,
    kinematics_path: Path,
    results_fragment: Path,
    conclusions_fragment: Path,
    abstract_fragment: Path,
) -> dict[str, Any]:
    """Bind the three P4 manuscript fragments to the terminal 84-frame result."""
    paths = {
        "kinematics": kinematics_path.resolve(),
        "results_fragment": results_fragment.resolve(),
        "conclusions_fragment": conclusions_fragment.resolve(),
        "abstract_fragment": abstract_fragment.resolve(),
    }
    if not completion_path.is_file() or any(
        not path.is_file() or path.stat().st_size == 0 for path in paths.values()
    ):
        raise ValueError("P4 terminal process evidence is incomplete")
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    artifacts = completion.get("artifacts", {})
    valid_completion = bool(
        completion.get("status")
        == "complete_terminal_high_loading_temporal_mechanism"
        and completion.get("manuscript_claims_allowed") is True
        and int(completion.get("postfeed_particle_frame_count", -1)) == 84
        and int(completion.get("postfeed_particle_row_count", -1)) == 2_520_000
        and isinstance(artifacts, dict)
    )
    if not valid_completion:
        raise ValueError("P4 terminal process completion record is invalid")
    for label, path in paths.items():
        digest = sha256(path)
        matches = [
            key
            for key, recorded_digest in artifacts.items()
            if Path(key).name == path.name and recorded_digest == digest
        ]
        if not matches:
            raise ValueError(
                f"P4 terminal completion record does not match {label}"
            )
    kinematics = json.loads(kinematics_path.read_text(encoding="utf-8"))
    if not (
        kinematics.get("status")
        == "complete_terminal_postfeed_particle_kinematics"
        and kinematics.get("manuscript_claims_allowed") is True
        and int(kinematics.get("source_frame_count", -1)) == 84
        and int(kinematics.get("source_particle_rows", -1)) == 2_520_000
        and kinematics.get("all_frames_have_30000_unique_particles") is True
    ):
        raise ValueError("P4 terminal particle statistics are invalid")
    return {
        "completion": {
            "path": str(completion_path.resolve()),
            "sha256": sha256(completion_path),
        },
        **{
            label: {"path": str(path), "sha256": sha256(path)}
            for label, path in paths.items()
        },
        "postfeed_particle_frame_count": 84,
        "postfeed_particle_row_count": 2_520_000,
    }


def load_provenance(
    path: Path, search_roots: tuple[Path, ...] = ()
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Load a passing provenance record and verify every recorded input hash."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("all_predeclared_gates_passed") is not True:
        raise ValueError("Provenance does not certify all predeclared gates")
    inputs: dict[str, Path] = {}
    for name, record in data.get("inputs", {}).items():
        recorded = Path(str(record.get("path", "")))
        source = recorded.resolve()
        expected = str(record.get("sha256", ""))
        if not source.is_file() and len(expected) == 64:
            candidates = [
                candidate.resolve()
                for root in search_roots
                for candidate in root.rglob(recorded.name)
                if candidate.is_file() and sha256(candidate) == expected
            ]
            unique = sorted(set(candidates))
            if len(unique) == 1:
                source = unique[0]
            elif len(unique) > 1:
                recorded_parts = recorded.parts

                def common_suffix_length(candidate: Path) -> int:
                    count = 0
                    for left, right in zip(
                        reversed(candidate.parts), reversed(recorded_parts)
                    ):
                        if left != right:
                            break
                        count += 1
                    return count

                resolved_roots = [root.resolve() for root in search_roots]

                def root_preference(candidate: Path) -> int:
                    for index, root in enumerate(resolved_roots):
                        if candidate.is_relative_to(root):
                            return -index
                    return -len(resolved_roots)

                ranked = sorted(
                    (
                        (
                            common_suffix_length(candidate),
                            root_preference(candidate),
                            candidate,
                        )
                        for candidate in unique
                    ),
                    reverse=True,
                )
                if len(ranked) == 1 or ranked[0][:2] > ranked[1][:2]:
                    source = ranked[0][2]
                else:
                    raise ValueError(f"Ambiguous local provenance input: {name}")
        if not source.is_file() or len(expected) != 64 or sha256(source) != expected:
            raise ValueError(f"Provenance input mismatch: {name}")
        inputs[str(name)] = source
    required = {
        "baseline", "claims", "clogging", "separation", "benchmark",
        "finite_re", "vector_stokes", "dynamic_bed", "geometry_interplay",
        "finite_re_landmark", "vector_stokes_landmark", "dynamic_bed_landmark",
        "common_age_time_sensitivity", "common_age_pathway_score",
        "common_age_pathway_score_lofo",
        "wall_geometry_enrichment",
        "wall_void_area_enrichment",
        "wall_void_bed_sensitivity",
        "entry_dynamics", "loading_entry_saturation", "bed_proximity", "inlet_selection",
        "stagewise_penetration", "equal_volume_size_control",
        "equal_volume_independent_beds",
        "equal_volume_independent_ct",
        "static_geometry_transfer",
        "cross_bed_entry_mechanisms",
        "screening_clogging_pathway",
        "high_loading_topology",
    }
    if not required.issubset(inputs):
        raise ValueError(f"Provenance lacks inputs: {sorted(required - inputs.keys())}")
    return data, inputs


def finite(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    """Require named numeric columns to exist and contain finite values."""
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"{label} lacks columns: {sorted(missing)}")
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} contains non-finite values")


def fmt(value: Any, digits: int = 4) -> str:
    """Format one finite manuscript-facing number compactly."""
    number = float(value)
    if not np.isfinite(number):
        raise ValueError("Cannot render a non-finite manuscript value")
    return f"{number:.{digits}g}"


def equal_count_direction_from_changes(
    static_change: float,
    realized_change: float,
    *,
    tolerance: float = 1.0e-12,
) -> dict[str, object]:
    """Independently classify the K5 equal-count response direction."""

    if not np.isfinite([static_change, realized_change]).all():
        raise ValueError("K5 equal-count relative changes are non-finite")

    def direction(value: float) -> str:
        if abs(value) <= tolerance:
            return "unchanged"
        return "increase" if value > 0 else "decrease"

    static_direction = direction(static_change)
    realized_direction = direction(realized_change)
    if "unchanged" in {static_direction, realized_direction}:
        classification = "one_or_both_unchanged"
    elif static_direction != realized_direction:
        classification = "opposite_directions"
    elif abs(realized_change) > abs(static_change) + tolerance:
        classification = "same_direction_realized_stronger"
    else:
        classification = "same_direction_realized_not_stronger"
    return {
        "classification": classification,
        "static_direction": static_direction,
        "realized_direction": realized_direction,
        "absolute_realized_to_static_change_ratio": (
            None
            if abs(static_change) <= tolerance
            else abs(realized_change) / abs(static_change)
        ),
    }


def k5_direction_summary_sentences(classification: str) -> dict[str, str]:
    """Render concise cross-document statements without presuming the K5 direction."""

    variants = {
        "same_direction_realized_stronger": (
            "Finite-time equal-count size separation exceeded its static-access "
            "counterpart."
        ),
        "same_direction_realized_not_stronger": (
            "Finite-time equal-count size separation did not exceed its "
            "static-access counterpart."
        ),
        "opposite_directions": (
            "Finite-time and static-access equal-count size responses had opposite "
            "directions."
        ),
        "one_or_both_unchanged": (
            "The equal-count pair did not establish two directional responses."
        ),
    }
    if classification not in variants:
        raise ValueError("K5 equal-count direction classification is invalid")
    sentence = variants[classification]
    return {"abstract": sentence, "conclusion": sentence}


def k5_equal_count_results_interpretation(classification: str) -> str:
    """Describe the measured K5 ordering without implying causal separation."""

    variants = {
        "same_direction_realized_stronger": (
            "The static and realized responses changed in the same direction, "
            "but the finite-time in-bed fractional change was larger in magnitude; "
            "the observed finite-time size separation therefore exceeded the "
            "static-access separation in this pair."
        ),
        "same_direction_realized_not_stronger": (
            "The static and realized responses changed in the same direction, "
            "but the finite-time in-bed fractional change was not larger in magnitude; "
            "the observed finite-time size separation therefore did not exceed the "
            "static-access separation in this pair."
        ),
        "opposite_directions": (
            "The static and realized responses changed in opposite directions, so "
            "this pair is discordant with a common directional ordering of static "
            "access and finite-time occupation."
        ),
        "one_or_both_unchanged": (
            "At least one response was unchanged within numerical tolerance, so "
            "this pair does not establish an ordered directional difference."
        ),
    }
    if classification not in variants:
        raise ValueError("K5 equal-count direction classification is invalid")
    return variants[classification]


def relative_change_words(value: float) -> tuple[str, str, float]:
    """Return direction-aware verb, noun and magnitude for manuscript prose."""

    if not math.isfinite(value):
        raise ValueError("Cannot describe a non-finite relative change")
    if abs(value) <= 1.0e-12:
        return "remained effectively unchanged", "change", abs(value)
    if value > 0:
        return "increased", "increase", value
    return "decreased", "reduction", -value


def benchmark_terminal_interpretation(status: str) -> str:
    """Return the declared manuscript interpretation of one terminal state."""
    if status == "terminal_complete":
        return "The terminal record satisfied both the collection and recent-arrival conditions."
    if status == "terminal_cap_reached":
        return (
            "The maximum observation window was reached before both terminal conditions; "
            "the result is therefore retained as a bounded external comparison rather than validation."
        )
    if status == "source_terminal_collection_fraction_unreported":
        return (
            "The source reports a normalized radial distribution but not a terminal "
            "collection fraction; absolute passage is therefore reported only for the present run."
        )
    raise ValueError("Benchmark terminal status is not a declared final state")


def replicate_sentence(
    label: str, rows: list[dict[str, Any]], include_internal_front: bool = False
) -> str:
    """Render one small-sample realization or observation-window summary."""
    if not rows:
        raise ValueError(f"Missing {label} summary")
    parts = []
    for row in rows:
        n = int(row.get("n", 0))
        if n < 2:
            raise ValueError(f"{label} summary has fewer than two repeats")
        prefix = ""
        if row.get("window_s") is not None:
            prefix = f"at {fmt(row['window_s'], 3)} s, "
        parts.append(
            f"{prefix}$n={n}$, mean $\\mathit{{BTC}}={fmt(row['btc_mean'])}$, "
            f"SD={fmt(row['btc_sd'])}, and range {fmt(row['btc_min'])}--{fmt(row['btc_max'])}"
        )
    sentence = f"For {label}, " + "; ".join(parts) + "."
    if not include_internal_front:
        return sentence
    required = {
        "mean_x_not_yet_crossed_m_min",
        "mean_x_not_yet_crossed_m_max",
        "x99_not_yet_crossed_m_min",
        "x99_not_yet_crossed_m_max",
    }
    central = [
        row
        for row in rows
        if row.get("df_over_dp") is not None
        and np.isclose(float(row["df_over_dp"]), 0.0225)
    ]
    front_row = central[0] if central else rows[0]
    missing = required.difference(front_row)
    if missing:
        raise ValueError(
            f"{label} summary lacks internal-front values: {sorted(missing)}"
        )
    return sentence + (
        " At the central condition, uncrossed mean-position/$x_{99}$ ranges were "
        f"{fmt(1000.0 * front_row['mean_x_not_yet_crossed_m_min'])}--"
        f"{fmt(1000.0 * front_row['mean_x_not_yet_crossed_m_max'])}/"
        f"{fmt(1000.0 * front_row['x99_not_yet_crossed_m_min'])}--"
        f"{fmt(1000.0 * front_row['x99_not_yet_crossed_m_max'])} mm."
    )


def has_independent_transfer_mode(rows: list[dict[str, Any]]) -> bool:
    """Return whether every descriptor model reports independent-bed transfer error."""
    independent_flags = [
        row.get("rmse_independent_packing_transfer_btc") is not None for row in rows
    ]
    if any(independent_flags) and not all(independent_flags):
        raise ValueError(
            "Independent-packing transfer RMSE must be present for every model or none"
        )
    return all(independent_flags)


def model_paragraph(claims: dict[str, Any]) -> str:
    """Render all predeclared descriptor errors without selecting by correlation."""
    rows = sorted(claims["model_ranking_by_case_loocv_rmse"], key=lambda x: int(x["rank"]))
    observed = {str(row.get("model")) for row in rows}
    expected_ranks = set(range(1, len(EXPECTED_MODELS) + 1))
    if observed != EXPECTED_MODELS or len(rows) != len(EXPECTED_MODELS):
        raise ValueError(f"Expected seven predeclared models, observed {sorted(observed)}")
    if {int(row.get("rank", -1)) for row in rows} != expected_ranks:
        raise ValueError("Expected unique model ranks 1--7")
    rmse_order = [float(row["rmse_loocv_btc"]) for row in rows]
    if any(right < left for left, right in zip(rmse_order, rmse_order[1:])):
        raise ValueError("Model ranks are inconsistent with case-LOOCV RMSE")
    has_independent = has_independent_transfer_mode(rows)
    statements = [
        f"{MODEL_DISPLAY_NAMES[str(row['model'])]}: "
        f"{fmt(row['rmse_loocv_btc'])}/"
        f"{fmt(row['rmse_held_out_size_level_btc'])}/"
        f"{fmt(row['rmse_held_out_velocity_level_btc'])}"
        + (
            f"/{fmt(row['rmse_independent_packing_transfer_btc'])}"
            if has_independent
            else ""
        )
        for row in rows
    ]
    order = "Case LOOCV/held-out size/held-out velocity"
    if has_independent:
        order += "/independent-bed transfer"
    grouped = [f"{order} RMSE values were as follows."]
    for index in range(0, len(statements), 2):
        sentence_items = statements[index : index + 2]
        sentence_items[0] = sentence_items[0][0].upper() + sentence_items[0][1:]
        grouped.append(" and ".join(sentence_items) + ".")
    return " ".join(grouped)


def force_ratio_interpretation(claims: dict[str, Any]) -> str:
    """Render a null-referenced, outcome-dependent interpretation of $F_d/W$."""
    rows = claims["model_ranking_by_case_loocv_rmse"]
    by_name = {str(row["model"]): row for row in rows}
    if set(by_name) != EXPECTED_MODELS:
        raise ValueError("Cannot interpret an incomplete descriptor comparison")
    validation_mode_count = 4 if has_independent_transfer_mode(rows) else 3
    validation_mode_label = "four-mode" if validation_mode_count == 4 else "three-mode"
    force_rmse = float(by_name["force_ratio_only"]["rmse_loocv_btc"])
    null_rmse = float(by_name["intercept_only"]["rmse_loocv_btc"])
    if not np.isfinite([force_rmse, null_rmse]).all():
        raise ValueError("Descriptor comparison contains non-finite RMSE")
    tolerance = 1e-12
    if force_rmse < null_rmse - tolerance:
        null_comparison = (
            f"The $F_d/W$-only model reduced case-LOOCV RMSE from "
            f"{fmt(null_rmse)} for the intercept-only null model to {fmt(force_rmse)}"
        )
    elif force_rmse > null_rmse + tolerance:
        null_comparison = (
            f"The $F_d/W$-only model did not improve on the intercept-only null model: "
            f"their case-LOOCV RMSE values were {fmt(force_rmse)} and {fmt(null_rmse)}, respectively"
        )
    else:
        null_comparison = (
            f"The $F_d/W$-only and intercept-only null models had the same case-LOOCV "
            f"RMSE to the reported precision ({fmt(force_rmse)})"
        )
    best = min(rows, key=lambda row: float(row["rmse_loocv_btc"]))
    best_name = MODEL_DISPLAY_NAMES[str(best["model"])]
    robustness = claims.get("fdw_descriptor_robustness")
    if not isinstance(robustness, dict):
        raise ValueError("Claims lack the predeclared Fd/W robustness verdict")
    verdict = str(robustness.get("verdict", ""))
    verdict_text = {
        "uniform_winner": (
            f"The {validation_mode_label} comparison classified $F_d/W$ as the uniform winner, "
            "supporting its use within the tested domain but not as a universal law."
        ),
        "competitive_not_uniform": (
            f"The {validation_mode_label} comparison found $F_d/W$ competitive but not uniformly "
            "best; it remains a compact, non-unique coordinate rather than a "
            "standalone law."
        ),
        "not_supported_as_robust_index": (
            f"The {validation_mode_label} comparison did not support $F_d/W$ as a robust "
            "standalone evaluation index; it remains only an organizing coordinate."
        ),
    }.get(verdict)
    if verdict_text is None:
        raise ValueError(f"Unknown Fd/W robustness verdict: {verdict}")
    pair_summary = claims.get("near_equal_fdw_pair_comparison")
    pair_text = ""
    if isinstance(pair_summary, dict):
        pair_count = int(pair_summary.get("pair_count", 0))
        if pair_count <= 0:
            raise ValueError("Near-equal Fd/W comparison has no pairs")
        pair_count_text = {
            1: "One",
            2: "Two",
            3: "Three",
            4: "Four",
            5: "Five",
            6: "Six",
            7: "Seven",
            8: "Eight",
            9: "Nine",
            10: "Ten",
        }.get(pair_count, str(pair_count))
        pair_text = (
            f" {pair_count_text} cross-size, cross-velocity pairs differed by at most "
            f"{fmt(100.0 * pair_summary['maximum_relative_fdw_mismatch'], 3)}\\% in $F_d/W$. "
            "Median and maximum absolute $\\mathit{BTC}$ differences were "
            f"{fmt(pair_summary['median_absolute_btc_difference'])} and "
            f"{fmt(pair_summary['maximum_absolute_btc_difference'])}; "
            f"{int(pair_summary['btc_nonzero_state_discordant_pairs'])} pairs differed in whether any crossing "
            "occurred. Median and maximum 99th-percentile axial-position differences were "
            f"{fmt(pair_summary['median_absolute_x99_difference_over_dp'])}$d_p$ and "
            f"{fmt(pair_summary['maximum_absolute_x99_difference_over_dp'])}$d_p$. From smaller to larger "
            f"particles, $\\mathit{{BTC}}$ decreased, was equal and increased in "
            f"{int(pair_summary['larger_btc_lower_pairs'])}, {int(pair_summary['larger_btc_equal_pairs'])} and "
            f"{int(pair_summary['larger_btc_higher_pairs'])} pairs (median signed difference "
            f"{fmt(pair_summary['median_larger_minus_smaller_btc'])}). These within-bed contrasts are descriptive."
        )
    return (
        f"{null_comparison}. The lowest case-LOOCV RMSE among the seven tested descriptions was "
        f"{fmt(best['rmse_loocv_btc'])} for {best_name}. "
        f"Physical interpretability does not establish predictive sufficiency. "
        f"{verdict_text}{pair_text} Residual size dependence may reflect pore geometry, contact-mediated transport, "
        "realization variability or descriptor misspecification; this comparison does not identify "
        "a unique residual mechanism."
    )


def select_nominal_benchmark(
    benchmark: pd.DataFrame, source_bed_mode: str, particle_count: int
) -> pd.DataFrame:
    """Select the source-mode case at the declared comparison particle count."""
    if source_bed_mode not in {"frozen", "dynamic"}:
        raise ValueError("benchmark_source_bed_mode must be frozen or dynamic")
    if particle_count <= 0:
        raise ValueError("benchmark nominal particle count must be positive")
    required = {
        "status",
        "bed_seed",
        "fine_particles",
        "restitution",
        "characteristic_velocity_m_s",
        "bed_mode",
    }
    missing = required.difference(benchmark.columns)
    if missing:
        raise ValueError(f"Published benchmark lacks columns: {sorted(missing)}")
    nominal = benchmark[
        (benchmark["status"] == "complete")
        & (benchmark["bed_seed"] == 401)
        & (benchmark["fine_particles"] == particle_count)
        & np.isclose(benchmark["restitution"], 0.5)
        & np.isclose(benchmark["characteristic_velocity_m_s"], 1.0)
        & (benchmark["bed_mode"] == source_bed_mode)
    ]
    if len(nominal) != 1:
        raise ValueError(
            "Published benchmark lacks exactly one complete nominal "
            f"{source_bed_mode}-bed {particle_count}-particle case"
        )
    return nominal


def build_replacements(
    provenance: dict[str, Any],
    inputs: dict[str, Path],
    *,
    compact: bool = False,
) -> dict[str, str]:
    """Build every Results and Conclusions replacement from audited inputs."""
    values = provenance.get("values", {})
    claims = json.loads(inputs["claims"].read_text(encoding="utf-8"))
    baseline = pd.read_csv(inputs["baseline"])
    clogging = pd.read_csv(inputs["clogging"])
    benchmark = pd.read_csv(inputs["benchmark"])
    finite_re = pd.read_csv(inputs["finite_re"])
    vector = pd.read_csv(inputs["vector_stokes"])
    dynamic = pd.read_csv(inputs["dynamic_bed"])
    common_age_time = json.loads(
        inputs["common_age_time_sensitivity"].read_text(encoding="utf-8")
    )
    common_age_score = json.loads(
        inputs["common_age_pathway_score"].read_text(encoding="utf-8")
    )
    common_age_lofo = pd.read_csv(inputs["common_age_pathway_score_lofo"])
    wall_geometry = json.loads(
        inputs["wall_geometry_enrichment"].read_text(encoding="utf-8")
    )
    wall_void = json.loads(
        inputs["wall_void_area_enrichment"].read_text(encoding="utf-8")
    )
    wall_void_bed_sensitivity = json.loads(
        inputs["wall_void_bed_sensitivity"].read_text(encoding="utf-8")
    )
    geometry_interplay = json.loads(
        inputs["geometry_interplay"].read_text(encoding="utf-8")
    )
    entry_dynamics = json.loads(inputs["entry_dynamics"].read_text(encoding="utf-8"))
    loading_entry = json.loads(
        inputs["loading_entry_saturation"].read_text(encoding="utf-8")
    )
    bed_proximity = json.loads(inputs["bed_proximity"].read_text(encoding="utf-8"))
    inlet_selection = json.loads(inputs["inlet_selection"].read_text(encoding="utf-8"))
    stagewise = json.loads(inputs["stagewise_penetration"].read_text(encoding="utf-8"))
    equal_volume = json.loads(
        inputs["equal_volume_size_control"].read_text(encoding="utf-8")
    )
    independent_equal_volume = json.loads(
        inputs["equal_volume_independent_beds"].read_text(encoding="utf-8")
    )
    static_transfer = json.loads(
        inputs["static_geometry_transfer"].read_text(encoding="utf-8")
    )
    cross_bed_entry = json.loads(
        inputs["cross_bed_entry_mechanisms"].read_text(encoding="utf-8")
    )
    pathway = json.loads(
        inputs["screening_clogging_pathway"].read_text(encoding="utf-8")
    )
    high_loading_topology = json.loads(
        inputs["high_loading_topology"].read_text(encoding="utf-8")
    )
    topology_decisions = {
        "report_both_as_secondary_resolution_stable_descriptors",
        "report_interface_exponent_only_euler_resolution_sensitive",
        "omit_quantitative_topology_claim_resolution_sensitive",
    }
    topology_rows = high_loading_topology.get("case_comparisons", [])
    topology_phase_provenance = high_loading_topology.get(
        "grid_phase_provenance", {}
    )
    if not (
        high_loading_topology.get("status")
        == "complete_terminal_high_loading_topology_interpretation"
        and int(high_loading_topology.get("case_count", 0)) == 2
        and high_loading_topology.get("manuscript_decision") in topology_decisions
        and len(topology_rows) == 2
        and set(topology_phase_provenance)
        == {"b401_df0p1_n30000", "b401_df0p2_n30000"}
        and all(
            all(
                key in row
                for key in (
                    "interface_resolution_stable",
                    "interface_grid_phase_stable",
                    "interface_numerically_stable",
                    "euler_resolution_stable",
                    "euler_grid_phase_stable",
                    "euler_numerically_stable",
                )
            )
            and bool(row["interface_numerically_stable"])
            == (
                bool(row["interface_resolution_stable"])
                and bool(row["interface_grid_phase_stable"])
            )
            and bool(row["euler_numerically_stable"])
            == (
                bool(row["euler_resolution_stable"])
                and bool(row["euler_grid_phase_stable"])
            )
            for row in topology_rows
        )
    ):
        raise ValueError("High-loading CT topology interpretation is incomplete")
    topology_interface_differences = np.asarray(
        [row["interface_relative_difference_50_vs_25"] for row in topology_rows],
        dtype=float,
    )
    topology_euler_differences = np.asarray(
        [row["euler_absolute_difference_50_vs_25_pp"] for row in topology_rows],
        dtype=float,
    )
    topology_interface_phase_passes = sum(
        bool(row["interface_grid_phase_stable"]) for row in topology_rows
    )
    topology_euler_phase_passes = sum(
        bool(row["euler_grid_phase_stable"]) for row in topology_rows
    )
    if not np.isfinite(topology_interface_differences).all() or not np.isfinite(
        topology_euler_differences
    ).all():
        raise ValueError("High-loading CT topology comparison contains non-finite values")
    topology_decision = str(high_loading_topology["manuscript_decision"])
    if topology_decision == "report_both_as_secondary_resolution_stable_descriptors":
        topology_result_sentence = (
            "Both met the numerical-stability limits, but neither alone establishes a "
            "topological phase transition."
        )
    elif topology_decision == "report_interface_exponent_only_euler_resolution_sensitive":
        topology_result_sentence = (
            "Only the interface-exponent increment met its stability limit; the Euler response is "
            "not used to infer a topological transition."
        )
    else:
        topology_result_sentence = (
            "The interface response did not meet its stability limit; no quantitative fractal or "
            "Euler-based topology transition is inferred."
        )
    pathway_states = pathway.get("final_states", [])
    pathway_associations = pathway.get("associations", {})
    pathway_required = {
        "observed_inventory_ratio_vs_mean_porosity_loss",
        "mean_porosity_loss_vs_connectivity_loss",
        "mean_porosity_loss_vs_resistance_increase",
    }
    if (
        len(pathway_states) != 6
        or any(state.get("trajectory_status") != "complete" for state in pathway_states)
        or set(pathway_associations) != pathway_required
    ):
        raise ValueError("Screening-to-clogging pathway result is incomplete")
    pathway_entry = np.asarray(
        [state["centre_based_bed_entry_fraction"] for state in pathway_states], dtype=float
    )
    pathway_localization = np.asarray(
        [state["localization_factor"] for state in pathway_states], dtype=float
    )
    pathway_rho = {
        name: float(record["rho"]) for name, record in pathway_associations.items()
    }
    pathway_n = int(
        pathway_associations["observed_inventory_ratio_vs_mean_porosity_loss"]["n"]
    )
    if not (
        pathway_n >= 18
        and np.isfinite(pathway_entry).all()
        and np.isfinite(pathway_localization).all()
        and np.isfinite(list(pathway_rho.values())).all()
    ):
        raise ValueError("Screening-to-clogging pathway values are invalid")
    independent_metrics = independent_equal_volume.get("metrics", {})
    required_independent_metrics = {
        "larger_to_smaller_static_route_fraction_ratio",
        "larger_to_smaller_entry_fraction_ratio",
        "larger_to_smaller_one_dp_fraction_ratio",
        "larger_to_smaller_two_dp_fraction_ratio",
        "smaller_age_corrected_entry_fraction",
        "larger_age_corrected_entry_fraction",
        "fraction_total_log_discrimination_static_route",
        "fraction_total_log_discrimination_route_to_entry",
        "fraction_total_log_discrimination_post_entry",
        "fraction_log_discrimination_after_static_route",
        "total_log_discrimination_to_one_dp",
        "fraction_half_dp_log_discrimination_static_route",
        "fraction_half_dp_log_discrimination_route_to_entry",
        "fraction_half_dp_log_discrimination_post_entry",
        "total_log_discrimination_to_half_dp",
        "larger_half_dp_count",
        "larger_one_dp_count",
    }
    if (
        int(independent_equal_volume.get("bed_count", 0)) != 3
        or len(set(independent_equal_volume.get("bed_seeds", []))) != 3
        or not required_independent_metrics.issubset(independent_metrics)
    ):
        raise ValueError("Independent-bed equal-volume comparison is incomplete")
    for metric in required_independent_metrics:
        record = independent_metrics[metric]
        range_values = np.asarray(
            [record.get("minimum"), record.get("median"), record.get("maximum")],
            dtype=float,
        )
        if not np.isfinite(range_values).all() or np.any(np.diff(range_values) < 0.0):
            raise ValueError(f"Invalid independent-bed range for {metric}")
    independent_age_contrast = bool(
        independent_equal_volume.get(
            "all_beds_preserve_age_corrected_size_contrast", False
        )
    )
    independent_serial_selection = bool(
        independent_equal_volume.get("all_beds_show_serial_penetration_selection", False)
    )
    independent_distributed_selection = bool(
        independent_equal_volume.get(
            "all_beds_show_distributed_positive_size_discrimination", False
        )
    )
    if independent_equal_volume.get("all_beds_exact_log_decomposition_closes") is not True:
        raise ValueError("Independent-bed exact log decompositions do not close")
    independent_largest_median_stage = str(
        independent_equal_volume.get("largest_median_log_discrimination_stage", "")
    )
    if independent_largest_median_stage not in STAGE_TRANSITION_DISPLAY:
        raise ValueError("Independent-bed comparison lacks the median dominant stage")
    independent_largest_median_stage_text = STAGE_TRANSITION_DISPLAY[
        independent_largest_median_stage
    ]
    transfer_beds = static_transfer.get("bed_results", {})
    transfer_auc = np.asarray(
        [
            static_transfer.get("combined_static_geometry_held_out_auc_min"),
            static_transfer.get("combined_static_geometry_held_out_auc_mean"),
            static_transfer.get("combined_static_geometry_held_out_auc_max"),
        ],
        dtype=float,
    )
    if not (
        static_transfer.get("train_bed") == "b401"
        and np.isclose(float(static_transfer.get("df_over_dp", np.nan)), 0.20)
        and int(static_transfer.get("bed_count", 0)) == 3
        and set(transfer_beds) == {"b401", "b501", "b601"}
        and all(int(record.get("particle_count", 0)) == 375 for record in transfer_beds.values())
        and np.isfinite(transfer_auc).all()
        and 0.0 <= transfer_auc[0] <= transfer_auc[1] <= transfer_auc[2] <= 1.0
        and static_transfer.get("all_combined_held_out_auc_within_0p1_of_chance") is True
    ):
        raise ValueError("Static-geometry transfer comparison is incomplete")
    transfer_passable = np.asarray(
        [record["nominally_passable_fraction"] for record in transfer_beds.values()],
        dtype=float,
    )
    transfer_entry = np.asarray(
        [record["entry_fraction"] for record in transfer_beds.values()], dtype=float
    )
    transfer_brier_skill = np.asarray(
        [
            static_transfer.get("combined_static_geometry_held_out_brier_skill_min"),
            static_transfer.get("combined_static_geometry_held_out_brier_skill_mean"),
            static_transfer.get("combined_static_geometry_held_out_brier_skill_max"),
        ],
        dtype=float,
    )
    if not (
        np.isfinite(transfer_passable).all()
        and np.isfinite(transfer_entry).all()
        and np.all(transfer_entry < transfer_passable)
        and np.isfinite(transfer_brier_skill).all()
        and transfer_brier_skill[0] <= transfer_brier_skill[1] <= transfer_brier_skill[2]
        and static_transfer.get("all_combined_held_out_brier_skill_nonpositive") is True
    ):
        raise ValueError("Static-geometry transfer fractions are invalid")
    cross_entry_ranges = cross_bed_entry.get("cross_bed_ranges", {})
    required_cross_ranges = {
        "delayed_despite_contact_free_arrival_fraction",
        "returned_upstream_fraction_of_entered",
    }
    if (
        not np.isclose(float(cross_bed_entry.get("df_over_dp", np.nan)), 0.20)
        or int(cross_bed_entry.get("bed_count", 0)) != 3
        or not required_cross_ranges.issubset(cross_entry_ranges)
    ):
        raise ValueError("Cross-bed entry-mechanism comparison is incomplete")
    cross_delay = np.asarray(
        [
            cross_entry_ranges["delayed_despite_contact_free_arrival_fraction"].get(key)
            for key in ("minimum", "median", "maximum")
        ],
        dtype=float,
    )
    cross_return = np.asarray(
        [
            cross_entry_ranges["returned_upstream_fraction_of_entered"].get(key)
            for key in ("minimum", "median", "maximum")
        ],
        dtype=float,
    )
    cross_transverse = np.asarray(
        [
            cross_bed_entry.get("median_transverse_to_axial_path_ratio_min"),
            cross_bed_entry.get("median_transverse_to_axial_path_ratio_max"),
        ],
        dtype=float,
    )
    if not (
        np.isfinite(cross_delay).all()
        and np.isfinite(cross_return).all()
        and np.isfinite(cross_transverse).all()
        and np.all(np.diff(cross_delay) >= 0.0)
        and np.all(np.diff(cross_return) >= 0.0)
        and cross_transverse[0] <= cross_transverse[1]
    ):
        raise ValueError("Cross-bed entry-mechanism ranges are invalid")
    conditional = stagewise.get("conditional_transitions", {})
    conditional_pair = conditional.get("pair_comparison", {})
    conditional_runs = conditional.get("runs", {})
    small_conditional_id = conditional_pair.get("smaller_run_id")
    large_conditional_id = conditional_pair.get("larger_run_id")
    if small_conditional_id not in conditional_runs or large_conditional_id not in conditional_runs:
        raise ValueError("Stagewise evidence lacks the two conditional-transition runs")
    small_transitions = conditional_runs[small_conditional_id]["transitions"]
    large_transitions = conditional_runs[large_conditional_id]["transitions"]
    route_association = stagewise.get("static_route_entry_association", {})
    route_association_runs = route_association.get("runs", {})
    if large_conditional_id not in route_association_runs:
        raise ValueError("Stagewise evidence lacks static-route entry association")
    large_route_association = route_association_runs[large_conditional_id]
    equal_pair = equal_volume.get("pair_comparison", {})
    if (
        equal_pair.get("comparison_basis") != "equal_supplied_fine_solid_volume"
        or not np.isclose(
            float(equal_pair.get("relative_supplied_volume_difference", np.nan)),
            0.0,
            atol=1.0e-12,
            rtol=0.0,
        )
    ):
        raise ValueError("Exact equal-volume size control is incomplete")
    equal_small_id = equal_pair.get("smaller_run_id")
    equal_large_id = equal_pair.get("larger_run_id")
    if equal_small_id not in equal_volume or equal_large_id not in equal_volume:
        raise ValueError("Exact equal-volume size control lacks both size cases")
    equal_small = equal_volume[equal_small_id]
    equal_large = equal_volume[equal_large_id]
    equal_large_stage_counts = {
        str(row["stage"]): int(row["particle_count"])
        for row in equal_large.get("stages", [])
    }
    required_large_count_stages = {
        "maximum depth >= 0.5 dp",
        "maximum depth >= 1 dp",
    }
    if not required_large_count_stages.issubset(equal_large_stage_counts):
        raise ValueError("Exact equal-volume size control lacks large-particle stage counts")
    equal_reference = equal_volume.get("upstream_stokes_reference", {})
    if set(equal_reference) != {equal_small_id, equal_large_id}:
        raise ValueError("Exact equal-volume size control lacks upstream Stokes references")
    equal_small_reference = equal_reference[equal_small_id]
    equal_large_reference = equal_reference[equal_large_id]
    equal_stage_ratios = equal_pair["larger_to_smaller_stage_fraction_ratio"]
    equal_conditional = equal_volume.get("conditional_transitions", {})
    equal_conditional_runs = equal_conditional.get("runs", {})
    equal_association_runs = equal_volume.get("static_route_entry_association", {}).get(
        "runs", {}
    )
    if (
        equal_large_id not in equal_conditional_runs
        or equal_large_id not in equal_association_runs
    ):
        raise ValueError(
            "Exact equal-volume size control lacks conditional entry evidence"
        )
    equal_large_transitions = equal_conditional_runs[equal_large_id]["transitions"]
    equal_small_transitions = equal_conditional_runs[equal_small_id]["transitions"]
    equal_large_association = equal_association_runs[equal_large_id]
    cumulative_ratio_stages = (
        ("static route availability", "static route nominally passable"),
        ("static route -> entry", "entered packed section"),
        ("entry -> 0.25 dp", "maximum depth >= 0.25 dp"),
        ("0.25 dp -> 0.5 dp", "maximum depth >= 0.5 dp"),
        ("0.5 dp -> 1 dp", "maximum depth >= 1 dp"),
    )
    cumulative_discrimination = []
    for display_stage, cumulative_stage in cumulative_ratio_stages:
        ratio = float(equal_stage_ratios.get(cumulative_stage, np.nan))
        if not np.isfinite(ratio) or ratio <= 0.0:
            raise ValueError(
                f"Exact equal-volume control lacks positive survival at {cumulative_stage}"
            )
        cumulative_discrimination.append((display_stage, -math.log(ratio)))
    exact_increments = []
    previous = 0.0
    for (display_stage, cumulative_value) in cumulative_discrimination:
        exact_increments.append((display_stage, cumulative_value - previous))
        previous = cumulative_value
    total_discrimination_to_one_dp = cumulative_discrimination[-1][1]
    if total_discrimination_to_one_dp <= 0.0:
        raise ValueError("Exact equal-volume size discrimination at 1 dp is not positive")
    equal_discrimination = sorted(
        exact_increments, key=lambda item: item[1], reverse=True
    )
    total_discrimination_to_half_dp = cumulative_discrimination[-2][1]
    if total_discrimination_to_half_dp <= 0.0:
        raise ValueError("Exact equal-volume size discrimination at 0.5 dp is not positive")
    half_dp_discrimination_shares = {
        stage: increment / total_discrimination_to_half_dp
        for stage, increment in exact_increments[:-1]
    }
    half_dp_post_entry_share = sum(
        half_dp_discrimination_shares[stage]
        for stage in ("entry -> 0.25 dp", "0.25 dp -> 0.5 dp")
    )
    if bed_proximity.get("both_cases_zero_outlet_crossings") is not True:
        raise ValueError("Bed-proximity evidence does not match the completed equal-count cases")
    if len(entry_dynamics) != 2 or len(inlet_selection) != 2:
        raise ValueError("Entry-dynamics and inlet-selection evidence must each contain two size cases")
    required_loading_entry = {
        "matched_elapsed_time_s",
        "supplied_count_low",
        "supplied_count_high",
        "supplied_count_ratio",
        "current_in_bed_count_low",
        "current_in_bed_count_high",
        "current_in_bed_count_high_to_low",
        "current_in_bed_fraction_low",
        "current_in_bed_fraction_high",
        "current_upstream_fraction_low",
        "current_upstream_fraction_high",
        "current_downstream_count_low",
        "current_downstream_count_high",
        "cumulative_entered_count_low",
        "cumulative_entered_count_high",
        "returned_upstream_fraction_of_entered_low",
        "returned_upstream_fraction_of_entered_high",
        "in_bed_x90_low_m",
        "in_bed_x90_high_m",
        "bed_occupancy_loading_exponent",
        "low_loading_supply_milestone",
        "high_loading_supply_milestone",
    }
    missing_loading_entry = required_loading_entry.difference(loading_entry)
    if missing_loading_entry:
        raise ValueError(
            "Loading-entry comparison lacks metrics: "
            f"{sorted(missing_loading_entry)}"
        )
    required_milestone = {
        "supply_95pct_time_s",
        "first_entry_time_s",
        "first_entry_time_relative_to_supply_95pct_s",
        "in_bed_count_at_supply_95pct",
        "post_supply_max_in_bed_count",
        "post_supply_max_time_s",
        "terminal_to_post_supply_max_ratio",
        "post_supply_net_in_bed_count_change",
    }
    for label in ("low_loading_supply_milestone", "high_loading_supply_milestone"):
        missing = required_milestone.difference(loading_entry[label])
        if missing:
            raise ValueError(f"{label} lacks metrics: {sorted(missing)}")
    entry_rows = sorted(entry_dynamics.values(), key=lambda row: float(row["df_over_dp"]))
    inlet_rows = sorted(inlet_selection.values(), key=lambda row: float(row["df_over_dp"]))
    if [float(row["df_over_dp"]) for row in entry_rows] != [0.1, 0.2]:
        raise ValueError("Entry-dynamics evidence does not contain the 0.10/0.20 size pair")
    if [float(row["df_over_dp"]) for row in inlet_rows] != [0.1, 0.2]:
        raise ValueError("Inlet-selection evidence does not contain the 0.10/0.20 size pair")
    entry_rate_maps = []
    for row in entry_rows:
        rates = row.get("entry_window_rates", [])
        if not rates:
            raise ValueError("Entry-dynamics evidence lacks conditional entry rates")
        entry_rate_maps.append(
            {
                (float(rate["window_start_s"]), float(rate["window_end_s"])): float(
                    rate["conditional_entry_rate_s-1"]
                )
                for rate in rates
            }
        )
    common_entry_windows = sorted(set(entry_rate_maps[0]).intersection(entry_rate_maps[1]))
    if not common_entry_windows:
        raise ValueError("Entry-dynamics size cases have no common entry-rate windows")
    entry_rate_parts = []
    for start_s, end_s in common_entry_windows:
        small_rate = entry_rate_maps[0][(start_s, end_s)]
        large_rate = entry_rate_maps[1][(start_s, end_s)]
        ratio_text = "not defined" if small_rate == 0.0 else fmt(large_rate / small_rate, 3)
        entry_rate_parts.append(
            f"From {fmt(start_s, 3)} to {fmt(end_s, 4)} s, the rates were "
            f"{fmt(small_rate, 3)} and {fmt(large_rate, 3)} s$^{{-1}}$, respectively "
            f"(large/small ratio {ratio_text})"
        )
    entry_rate_sentence = ". ".join(entry_rate_parts)
    near_matched = geometry_interplay.get("near_matched_solid_loading_pair", {})
    expected_loading_pairs = {
        (0.10, 3000),
        (0.10, 30000),
        (0.20, 3000),
        (0.20, 10000),
        (0.20, 30000),
    }
    observed_loading_pairs = {
        (
            round(float(row.get("df_over_dp", math.nan)), 10),
            int(row.get("fine_particle_count", -1)),
        )
        for row in geometry_interplay.get("observed_size_count_pairs", [])
    }
    loading_response = geometry_interplay.get("loading_response_by_size", {})
    loading_metrics = (
        "in_bed_centre_fraction_of_inserted",
        "max_local_porosity_loss",
        "connectivity_loss",
        "kozeny_carman_viscous_resistance_increase",
    )
    if not (
        geometry_interplay.get("status")
        == "complete_loading_branch_geometry_transport_interplay"
        and geometry_interplay.get("loading_branch_design_complete") is True
        and int(geometry_interplay.get("completed_case_count", 0)) == 5
        and int(geometry_interplay.get("expected_case_count", 0)) == 5
        and observed_loading_pairs == expected_loading_pairs
        and set(loading_response) == {"0.10", "0.20"}
    ):
        raise ValueError(
            "Geometry--transport evidence is not the complete five-case loading branch"
        )
    pair_records = {
        "static": geometry_interplay.get("static_accessible_volume_fraction", {}),
        "realized": geometry_interplay.get("realized_in_bed_fraction", {}),
        "porosity": geometry_interplay.get("maximum_local_porosity_loss", {}),
    }
    pair_changes: dict[str, float] = {}
    for label, record in pair_records.items():
        small_value = float(record.get("small", math.nan))
        large_value = float(record.get("large", math.nan))
        recorded_change = float(record.get("relative_change", math.nan))
        if (
            not np.isfinite([small_value, large_value, recorded_change]).all()
            or small_value == 0.0
        ):
            raise ValueError(f"K5 equal-count {label} comparison is invalid")
        expected_change = large_value / small_value - 1.0
        if not math.isclose(
            recorded_change, expected_change, rel_tol=0.0, abs_tol=1.0e-12
        ):
            raise ValueError(f"K5 equal-count {label} relative change is inconsistent")
        pair_changes[label] = recorded_change
    equal_count_direction = equal_count_direction_from_changes(
        pair_changes["static"], pair_changes["realized"]
    )
    recorded_direction = geometry_interplay.get("equal_count_direction", {})
    if not isinstance(recorded_direction, dict):
        raise ValueError("K5 equal-count direction classification is missing")
    for key in ("classification", "static_direction", "realized_direction"):
        if recorded_direction.get(key) != equal_count_direction[key]:
            raise ValueError("K5 equal-count direction classification is inconsistent")
    expected_ratio = equal_count_direction[
        "absolute_realized_to_static_change_ratio"
    ]
    recorded_ratio = recorded_direction.get(
        "absolute_realized_to_static_change_ratio"
    )
    if expected_ratio is None:
        if recorded_ratio is not None:
            raise ValueError("K5 equal-count magnitude ratio should be undefined")
    elif not math.isclose(
        float(recorded_ratio), float(expected_ratio), rel_tol=0.0, abs_tol=1.0e-12
    ):
        raise ValueError("K5 equal-count magnitude ratio is inconsistent")
    static_verb, static_noun, static_magnitude = relative_change_words(
        pair_changes["static"]
    )
    realized_verb, realized_noun, realized_magnitude = relative_change_words(
        pair_changes["realized"]
    )
    porosity_verb, porosity_noun, porosity_magnitude = relative_change_words(
        pair_changes["porosity"]
    )
    equal_count_interpretation = k5_equal_count_results_interpretation(
        str(equal_count_direction["classification"])
    )
    k5_direction_summary = k5_direction_summary_sentences(
        str(equal_count_direction["classification"])
    )
    static_path_interpretation = (
        "A static inlet-to-outlet path remained available for both sizes."
        if geometry_interplay.get(
            "all_tested_sizes_have_static_inlet_to_outlet_path"
        ) is True
        else "A static inlet-to-outlet path was not available for every tested size."
    )
    expected_counts = {"0.10": [3000, 30000], "0.20": [3000, 10000, 30000]}
    three_point_shapes: dict[str, str] = {}
    three_point_maximum_interval_shares: dict[str, float] = {}
    for size, counts in expected_counts.items():
        record = loading_response[size]
        if record.get("fine_particle_counts") != counts:
            raise ValueError(
                f"Five-case loading response has incorrect counts at df/dp={size}"
            )
        for metric in loading_metrics:
            metric_record = record.get(metric, {})
            metric_values = np.asarray(
                metric_record.get("values", []), dtype=float
            )
            if (
                metric_values.size != len(counts)
                or not np.isfinite(metric_values).all()
                or not math.isfinite(
                    float(metric_record.get("highest_minus_lowest_loading", math.nan))
                )
                or not math.isclose(
                    float(metric_record["highest_minus_lowest_loading"]),
                    float(metric_values[-1] - metric_values[0]),
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
            ):
                raise ValueError(
                    f"Five-case loading response lacks a closed {metric} contrast "
                    f"at df/dp={size}"
                )
            changes = np.diff(metric_values)
            tolerance = 1.0e-15
            nondecreasing = bool(np.all(changes >= -tolerance))
            nonincreasing = bool(np.all(changes <= tolerance))
            expected_direction = (
                "constant"
                if nondecreasing and nonincreasing
                else (
                    "nondecreasing"
                    if nondecreasing
                    else (
                        "nonincreasing"
                        if nonincreasing
                        else "nonmonotonic"
                    )
                )
            )
            total_absolute_change = float(np.abs(changes).sum())
            expected_maximum_share = (
                0.0
                if total_absolute_change == 0.0
                else float(np.abs(changes).max()) / total_absolute_change
            )
            if (
                np.asarray(
                    metric_record.get("consecutive_changes", []),
                    dtype=float,
                ).size
                != len(changes)
                or not np.allclose(
                    np.asarray(
                        metric_record.get("consecutive_changes", []),
                        dtype=float,
                    ),
                    changes,
                    rtol=0.0,
                    atol=1.0e-12,
                )
                or metric_record.get("monotonic_direction")
                != expected_direction
                or not math.isclose(
                    float(
                        metric_record.get(
                            "maximum_single_interval_share_of_total_absolute_change",
                            math.nan,
                        )
                    ),
                    expected_maximum_share,
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
                or "post-specified descriptive shape"
                not in str(metric_record.get("scope", ""))
                or "not a fitted loading law" not in str(
                    metric_record.get("scope", "")
                )
            ):
                raise ValueError(
                    f"Five-case loading response lacks a closed descriptive "
                    f"shape check for {metric} at df/dp={size}"
                )
            if size == "0.20":
                three_point_shapes[metric] = expected_direction
                three_point_maximum_interval_shares[metric] = (
                    expected_maximum_share
                )
    if (
        set(three_point_shapes) != set(loading_metrics)
        or "post-specified" not in str(
            geometry_interplay.get("loading_shape_scope", "")
        )
        or "not fitted loading laws" not in str(
            geometry_interplay.get("loading_shape_scope", "")
        )
    ):
        raise ValueError("Five-case loading-shape scope is incomplete")
    loading_change_ranges = {
        metric: (
            min(
                float(loading_response[size][metric]["highest_minus_lowest_loading"])
                for size in expected_counts
            ),
            max(
                float(loading_response[size][metric]["highest_minus_lowest_loading"])
                for size in expected_counts
            ),
        )
        for metric in loading_metrics
    }
    if near_matched.get("status") != "near_matched":
        raise ValueError("Near-matched solid-loading size comparison is incomplete")
    for field in (
        "intended_relative_loading_difference",
        "achieved_relative_loading_difference",
        "maximum_relative_loading_difference",
    ):
        value = float(near_matched.get(field, math.nan))
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"Near-matched comparison lacks {field}")
    if (
        float(near_matched["intended_relative_loading_difference"])
        > float(near_matched["maximum_relative_loading_difference"])
        or float(near_matched["achieved_relative_loading_difference"])
        > float(near_matched["maximum_relative_loading_difference"])
    ):
        raise ValueError(
            "Near-matched comparison exceeds its intended or achieved tolerance"
        )
    near_cases = sorted(
        [near_matched["case_a"], near_matched["case_b"]],
        key=lambda row: float(row["df_over_dp"]),
    )
    for row in near_cases:
        missing = {
            "df_over_dp", "fine_particle_count", "supplied_fine_solid_loading",
            "intended_fine_solid_loading", "achieved_fine_solid_loading",
            "insertion_completion_fraction",
            "btc_final", "in_bed_centre_fraction_of_inserted",
            "max_local_porosity_loss", "connectivity_loss",
            "kozeny_carman_viscous_resistance_ratio",
        }.difference(row)
        if missing:
            raise ValueError(f"Near-matched comparison lacks metrics: {sorted(missing)}")
    if len(baseline) != 25 or int(claims.get("baseline_cases", 0)) != 25:
        raise ValueError("Baseline evidence is not the complete 25-case matrix")
    finite(baseline, ["btc_at_0p04", "df_over_dp", "gas_velocity_m_s"], "baseline")
    complete_clog = clogging[clogging["status"].astype(str).str.startswith("complete")]
    if len(complete_clog) != 5:
        raise ValueError("Geometric-clogging evidence is not five complete cases")
    finite(
        complete_clog,
        [
            "insertion_completion_fraction",
            "baseline_voxel_porosity",
            "combined_voxel_porosity",
            "max_local_porosity_loss",
            "mean_local_porosity_loss",
            "connectivity_loss",
            "max_axial_connected_area_loss",
            "maximum_connected_area_loss_x_m",
            "clean_bottleneck_connected_area_fraction",
            "loaded_bottleneck_connected_area_fraction",
            "bottleneck_connected_area_loss",
            "clean_bottleneck_x_m",
            "loaded_bottleneck_x_m",
            "direct_void_occupation_contribution_to_connected_loss",
            "disconnected_void_change_contribution_to_connected_loss",
            "connected_void_loss_decomposition_residual",
            "kozeny_carman_viscous_resistance_ratio",
            "fine_particles_intersecting_bed_final",
            "in_domain_fine_count_final",
            "final_frame_fine_particle_count",
            "fine_particle_centres_upstream_final",
            "fine_particle_centres_in_bed_final",
            "fine_particle_centres_downstream_buffer_final",
            "inserted_count_final",
            "removed_count_final",
            "upstream_centre_fraction_of_inserted",
            "in_bed_centre_fraction_of_inserted",
            "downstream_buffer_centre_fraction_of_inserted",
            "removed_outlet_fraction_of_inserted",
            "final_location_and_removal_fraction_sum",
            "intended_fine_to_bed_solid_volume_ratio",
            "intersecting_fine_to_bed_solid_volume_ratio",
            "porosity_loss_axial_centroid_m",
            "porosity_loss_axial_centroid_over_bed_length",
            "porosity_loss_x50_m",
            "porosity_loss_x90_m",
            "porosity_loss_x90_over_bed_length",
            "porosity_loss_x95_m",
            "peak_to_mean_local_porosity_loss_ratio",
            "maximum_local_porosity_loss_position_m",
            "porosity_loss_fraction_within_1mm",
            "porosity_loss_fraction_within_2mm",
            "porosity_loss_fraction_within_5mm",
            "porosity_loss_fraction_within_10mm",
        ],
        "clogging",
    )
    if not complete_clog["insertion_completion_fraction"].between(0.95, 1.0).all():
        raise ValueError("Geometric-clogging cases do not meet the 95% insertion gate")
    inventory_counts = complete_clog[
        [
            "fine_particles_intersecting_bed_final",
            "in_domain_fine_count_final",
            "final_frame_fine_particle_count",
            "fine_particle_centres_upstream_final",
            "fine_particle_centres_in_bed_final",
            "fine_particle_centres_downstream_buffer_final",
            "inserted_count_final",
            "removed_count_final",
        ]
    ].apply(pd.to_numeric, errors="coerce")
    if "final_inventory_partition_closed" not in complete_clog.columns:
        raise ValueError("Geometric-clogging evidence lacks the inventory closure flag")
    if (inventory_counts < 0).any().any() or not np.allclose(
        inventory_counts, np.rint(inventory_counts), rtol=0.0, atol=0.0
    ):
        raise ValueError("Geometric-clogging inventory counts must be non-negative integers")
    if (inventory_counts["inserted_count_final"] <= 0).any():
        raise ValueError("Geometric-clogging inserted counts must be positive")
    if (
        inventory_counts["fine_particles_intersecting_bed_final"]
        > inventory_counts["final_frame_fine_particle_count"]
    ).any():
        raise ValueError("Bed-intersecting fine-particle count exceeds the final in-domain count")
    in_domain_partition = inventory_counts[
        [
            "fine_particle_centres_upstream_final",
            "fine_particle_centres_in_bed_final",
            "fine_particle_centres_downstream_buffer_final",
        ]
    ].sum(axis=1)
    if not (
        np.array_equal(
            inventory_counts["final_frame_fine_particle_count"].to_numpy(),
            inventory_counts["in_domain_fine_count_final"].to_numpy(),
        )
        and np.array_equal(
            in_domain_partition.to_numpy(),
            inventory_counts["final_frame_fine_particle_count"].to_numpy(),
        )
        and np.array_equal(
            (in_domain_partition + inventory_counts["removed_count_final"]).to_numpy(),
            inventory_counts["inserted_count_final"].to_numpy(),
        )
    ):
        raise ValueError("Geometric-clogging terminal inventory does not close by particle count")
    inventory_fractions = complete_clog[
        [
            "upstream_centre_fraction_of_inserted",
            "in_bed_centre_fraction_of_inserted",
            "downstream_buffer_centre_fraction_of_inserted",
            "removed_outlet_fraction_of_inserted",
        ]
    ].apply(pd.to_numeric, errors="coerce")
    expected_fractions = pd.DataFrame(
        {
            "upstream_centre_fraction_of_inserted": inventory_counts[
                "fine_particle_centres_upstream_final"
            ] / inventory_counts["inserted_count_final"],
            "in_bed_centre_fraction_of_inserted": inventory_counts[
                "fine_particle_centres_in_bed_final"
            ] / inventory_counts["inserted_count_final"],
            "downstream_buffer_centre_fraction_of_inserted": inventory_counts[
                "fine_particle_centres_downstream_buffer_final"
            ] / inventory_counts["inserted_count_final"],
            "removed_outlet_fraction_of_inserted": inventory_counts[
                "removed_count_final"
            ] / inventory_counts["inserted_count_final"],
        }
    )
    closed_flags = complete_clog["final_inventory_partition_closed"].astype(str).str.lower()
    if not (
        inventory_fractions.ge(0.0).all().all()
        and inventory_fractions.le(1.0).all().all()
        and np.allclose(
            inventory_fractions.to_numpy(),
            expected_fractions.to_numpy(),
            rtol=0.0,
            atol=1.0e-12,
        )
        and np.allclose(
            inventory_fractions.sum(axis=1), 1.0, rtol=0.0, atol=1.0e-12
        )
        and np.allclose(
            complete_clog["final_location_and_removal_fraction_sum"],
            1.0,
            rtol=0.0,
            atol=1.0e-12,
        )
        and closed_flags.eq("true").all()
    ):
        raise ValueError("Geometric-clogging terminal inventory fractions do not close")
    monotonic = claims["monotonicity"]
    response = claims["baseline_response_range"]
    velocity_sequences = int(monotonic["velocity_sequences"])
    size_sequences = int(monotonic["size_sequences"])
    velocity_monotonic = int(monotonic["velocity_monotonic_sequences"])
    size_monotonic = int(monotonic["size_monotonic_sequences"])
    nonzero_btc_cases = int(response["cases_with_nonzero_btc"])
    if (
        velocity_sequences != 5
        or size_sequences != 5
        or not 0 <= velocity_monotonic <= velocity_sequences
        or not 0 <= size_monotonic <= size_sequences
        or not 0 <= nonzero_btc_cases <= 25
    ):
        raise ValueError("Claims contain invalid matrix monotonicity or response counts")
    near_fdw = claims.get("near_equal_fdw_pair_comparison", {})
    near_fdw_values = np.asarray(
        [
            near_fdw.get("maximum_relative_fdw_mismatch", np.nan),
            near_fdw.get("median_absolute_btc_difference", np.nan),
            near_fdw.get("maximum_absolute_btc_difference", np.nan),
            near_fdw.get("median_absolute_x99_difference_over_dp", np.nan),
            near_fdw.get("maximum_absolute_x99_difference_over_dp", np.nan),
            near_fdw.get("median_larger_minus_smaller_btc", np.nan),
            near_fdw.get("median_larger_minus_smaller_x99_over_dp", np.nan),
        ],
        dtype=float,
    )
    if (
        int(near_fdw.get("pair_count", 0)) != 8
        or not np.isfinite(near_fdw_values).all()
        or not 0.0 <= near_fdw_values[0] <= 0.03 + 1.0e-12
        or np.any(near_fdw_values[1:5] < 0.0)
        or not 0 <= int(near_fdw.get("btc_nonzero_state_discordant_pairs", -1)) <= 8
        or sum(
            int(near_fdw.get(name, -99))
            for name in (
                "larger_btc_lower_pairs",
                "larger_btc_equal_pairs",
                "larger_btc_higher_pairs",
            )
        )
        != 8
        or sum(
            int(near_fdw.get(name, -99))
            for name in (
                "larger_x99_lower_pairs",
                "larger_x99_equal_pairs",
                "larger_x99_higher_pairs",
            )
        )
        != 8
    ):
        raise ValueError("Claims lack the complete direct near-equal Fd/W comparison")
    fp = claims.get("first_passage_case_level_range", {})
    if (
        int(fp.get("case_count", 0)) != 25
        or fp.get("particle_age_origin_definition") != "first_saved_state"
        or not np.isfinite(float(fp.get("maximum_first_observation_lag_s", np.nan)))
    ):
        raise ValueError("Claims lack complete first-passage range")
    contrasts = claims["within_run_outcome_contrasts"]
    top = claims.get("top_wall_proximity_diagnostic", {})
    if (
        int(top.get("audited_cases", 0)) != 25
        or top.get("horizon_bounded_common_window") is not True
    ):
        raise ValueError(
            "Claims lack complete common-window top-wall diagnostics"
        )
    wall_bands = {
        float(row["wall_band_dp"]): row
        for row in wall_geometry.get("bands", [])
    }
    if not (
        wall_geometry.get("status") == "complete"
        and int(wall_geometry.get("baseline_runs", 0)) == 25
        and int(wall_geometry.get("resolved_events", 0))
        == int(top.get("resolved_first_crossing_positions", -1))
        and wall_geometry.get("input_sha256") == sha256(inputs["baseline"])
        and set(wall_bands) == {0.5, 1.0}
    ):
        raise ValueError("Geometry-normalized wall-event evidence is incomplete")
    wall_one = wall_bands[1.0]
    if not (
        int(wall_one.get("resolved_events", 0))
        == int(top["resolved_first_crossing_positions"])
        and int(wall_one.get("observed_wall_events", -1))
        == int(top["crossings_within_1dp_of_any_wall"])
        and np.isclose(
            float(wall_one.get("observed_wall_fraction", np.nan)),
            float(top["fraction_within_1dp_of_any_wall"]),
        )
        and 0.0
        < float(wall_one.get("uniform_accessible_area_fraction", np.nan))
        < 1.0
        and float(wall_one.get("geometry_normalized_enrichment", np.nan)) > 1.0
        and float(
            wall_one.get(
                "leave_one_crossing_run_out_enrichment_min", np.nan
            )
        )
        <= float(wall_one["geometry_normalized_enrichment"])
        <= float(
            wall_one.get(
                "leave_one_crossing_run_out_enrichment_max", np.nan
            )
        )
    ):
        raise ValueError("Wall-event counts and normalized enrichment disagree")
    wall_void_bands = {
        float(row["wall_band_dp"]): row
        for row in wall_void.get("primary_bands", [])
    }
    wall_void_convergence = {
        float(row["wall_band_dp"]): row
        for row in wall_void.get("resolution_convergence", [])
    }
    wall_void_conditions = {
        float(row["wall_band_dp"]): row
        for row in wall_void.get("condition_consistency", [])
    }
    wall_void_bed_bands = {
        float(row["wall_band_dp"]): row
        for row in wall_void_bed_sensitivity.get("bands", [])
    }
    bed_hashes = {
        str(value)
        for value in baseline.get("bed_data_sha256", pd.Series(dtype=str))
        if isinstance(value, str) and len(value) == 64
    }
    if not (
        wall_void.get("status") == "complete"
        and int(wall_void.get("baseline_runs", 0)) == 25
        and int(wall_void.get("crossing_runs", 0)) > 1
        and int(wall_void.get("resolved_events", 0))
        == int(top.get("resolved_first_crossing_positions", -1))
        and wall_void.get("matrix_sha256") == sha256(inputs["baseline"])
        and len(bed_hashes) == 1
        and wall_void.get("bed_data_sha256") == next(iter(bed_hashes))
        and [float(value) for value in wall_void.get("resolutions_um", [])]
        == [10.0, 5.0, 2.5]
        and np.isclose(float(wall_void.get("primary_resolution_um", np.nan)), 2.5)
        and set(wall_void_bands) == {0.5, 1.0}
        and set(wall_void_convergence) == {0.5, 1.0}
        and set(wall_void_conditions) == {0.5, 1.0}
        and all(
            int(row.get("crossing_condition_count", 0)) == 7
            and int(
                row.get("conditions_with_enrichment_above_one", 0)
            )
            == 7
            and float(row.get("condition_enrichment_min", 0.0)) > 1.0
            for row in wall_void_conditions.values()
        )
    ):
        raise ValueError("Clean-bed outlet void-area wall evidence is incomplete")
    if not (
        wall_void_bed_sensitivity.get("status")
        == "complete_three_bed_clean_outlet_reference_sensitivity"
        and wall_void_bed_sensitivity.get("matrix_sha256")
        == sha256(inputs["baseline"])
        and int(wall_void_bed_sensitivity.get("bed_count", 0)) == 3
        and int(
            wall_void_bed_sensitivity.get("crossing_condition_count", 0)
        )
        == 7
        and int(
            wall_void_bed_sensitivity.get("resolved_events_from_b401", 0)
        )
        == int(top.get("resolved_first_crossing_positions", -1))
        and np.isclose(
            float(wall_void_bed_sensitivity.get("resolution_um", np.nan)),
            2.5,
        )
        and set(wall_void_bed_bands) == {0.5, 1.0}
        and all(
            int(row.get("bed_count", 0)) == 3
            and float(
                row.get("reference_substitution_enrichment_min", 0.0)
            )
            > 1.0
            for row in wall_void_bed_bands.values()
        )
    ):
        raise ValueError("Three-bed clean-outlet sensitivity is incomplete")
    wall_void_half = wall_void_bands[0.5]
    wall_void_one = wall_void_bands[1.0]
    wall_void_one_convergence = wall_void_convergence[1.0]
    if not (
        int(wall_void_half.get("resolved_events", 0))
        == int(top["resolved_first_crossing_positions"])
        and int(wall_void_half.get("observed_wall_events", -1))
        == int(top["crossings_within_0p5dp_of_any_wall"])
        and np.isclose(
            float(wall_void_half.get("observed_wall_fraction", np.nan)),
            float(top["fraction_within_0p5dp_of_any_wall"]),
        )
        and 0.0
        < float(
            wall_void_half.get(
                "clean_bed_accessible_void_area_fraction", np.nan
            )
        )
        < 1.0
        and float(
            wall_void_half.get(
                "clean_bed_void_normalized_enrichment", np.nan
            )
        )
        > 1.0
        and float(
            wall_void_half.get(
                "leave_one_crossing_run_out_enrichment_min", np.nan
            )
        )
        <= float(wall_void_half["clean_bed_void_normalized_enrichment"])
        <= float(
            wall_void_half.get(
                "leave_one_crossing_run_out_enrichment_max", np.nan
            )
        )
        and
        int(wall_void_one.get("resolved_events", 0))
        == int(top["resolved_first_crossing_positions"])
        and int(wall_void_one.get("observed_wall_events", -1))
        == int(top["crossings_within_1dp_of_any_wall"])
        and np.isclose(
            float(wall_void_one.get("observed_wall_fraction", np.nan)),
            float(top["fraction_within_1dp_of_any_wall"]),
        )
        and 0.0
        < float(
            wall_void_one.get(
                "clean_bed_accessible_void_area_fraction", np.nan
            )
        )
        < 1.0
        and float(
            wall_void_one.get("clean_bed_void_normalized_enrichment", np.nan)
        )
        > 1.0
        and float(
            wall_void_one.get(
                "leave_one_crossing_run_out_enrichment_min", np.nan
            )
        )
        <= float(wall_void_one["clean_bed_void_normalized_enrichment"])
        <= float(
            wall_void_one.get(
                "leave_one_crossing_run_out_enrichment_max", np.nan
            )
        )
        and float(
            wall_void_one_convergence.get(
                "clean_bed_accessible_void_area_fraction_range", np.nan
            )
        )
        >= 0.0
        and float(
            wall_void_one_convergence.get(
                "clean_bed_void_normalized_enrichment_min", np.nan
            )
        )
        <= float(wall_void_one["clean_bed_void_normalized_enrichment"])
        <= float(
            wall_void_one_convergence.get(
                "clean_bed_void_normalized_enrichment_max", np.nan
            )
        )
    ):
        raise ValueError("Clean-bed outlet void-area wall result disagrees")
    sensitivity = claims["realization_and_window_sensitivity"]
    effect_scale = claims["controlled_effect_scale_audit"]
    effect_decomposition = effect_scale["two_factor_descriptive_decomposition"]
    criteria = claims["operational_criterion_sensitivity"]
    if not (
        np.isclose(
            float(criteria.get("common_observation_window_s", np.nan)), 0.12
        )
        and int(criteria.get("supplied_particles_per_realization", 0)) == 3000
        and criteria.get("all_insertions_complete") is True
        and criteria.get("final_btc_unique_count_closure") is True
        and criteria.get("saved_frame_interval_censoring_complete") is True
    ):
        raise ValueError(
            "Operational BTC criteria lack matched finite-window count closure"
        )
    reached = criteria["reached_counts"]
    criterion_levels = criteria.get("reporting_level_summary", [])
    if len(criterion_levels) != 3:
        raise ValueError("Claims lack the three operational BTC reporting levels")
    criterion_levels = sorted(
        criterion_levels, key=lambda item: float(item["btc_reporting_level"])
    )
    expected_criterion_counts = [
        int(reached["first_btc_0p005_s"]),
        int(reached["first_btc_0p01_s"]),
        int(reached["first_btc_0p02_s"]),
    ]
    release_realizations = int(criteria["release_realizations"])
    criterion_interval_phrases = []
    for item, expected_count in zip(criterion_levels, expected_criterion_counts):
        count = int(item["realizations_reaching_level"])
        total = int(item["release_realizations"])
        low = float(item["realizations_reaching_fraction_wilson_low"])
        high = float(item["realizations_reaching_fraction_wilson_high"])
        if (
            count != expected_count
            or total != release_realizations
            or item.get("reporting_level_nesting_passed") is not True
            or not 0.0 <= low <= high <= 1.0
        ):
            raise ValueError("Operational BTC reporting-level summary is inconsistent")
        criterion_interval_phrases.append(
            f"{count}/{total} ({100.0 * low:.1f}--{100.0 * high:.1f}\\%)"
        )
    target_ages = [0.001, 0.0025, 0.005]
    if not (
        common_age_time.get("schema_version") == 1
        and common_age_time.get("status") == "complete"
        and common_age_time.get("target_ages_s") == target_ages
        and common_age_time.get("expected_runs") == 11
        and len(common_age_time.get("particle_table_inputs", [])) == 33
        and common_age_time.get("risk_sets_nonincreasing_with_age") is True
        and len(common_age_time.get("summary", [])) == 84
        and common_age_score.get("schema_version") == 2
        and common_age_score.get("status") == "complete"
        and common_age_score.get("target_ages_s") == target_ages
        and common_age_score.get("expected_runs") == 11
        and len(common_age_score.get("particle_table_inputs", [])) == 33
        and common_age_score.get("particle_table_input_set_sha256")
        == common_age_time.get("particle_table_input_set_sha256")
        and common_age_score.get("score_definition", {}).get(
            "fitting_or_tuning"
        )
        == "none"
        and len(common_age_score.get("summary", [])) == 12
        and len(common_age_score.get("leave_one_feature_out_summary", []))
        == 60
        and "No omission is selected using the outcome"
        in common_age_score.get("leave_one_feature_out_definition", "")
        and sha256(inputs["common_age_pathway_score_lofo"])
        == common_age_score.get("leave_one_feature_out_csv_sha256")
        and len(common_age_lofo) == 60
    ):
        raise ValueError("Multi-age pathway evidence is incomplete or inconsistent")

    lofo_required_columns = {
        "target_age_s",
        "minimum_later_crossed_particles",
        "omitted_feature",
        "runs",
        "auc_above_chance",
        "median_auc",
    }
    if not lofo_required_columns.issubset(common_age_lofo.columns):
        raise ValueError("Leave-one-feature-out table lacks required columns")
    lofo_features = {
        str(item["name"])
        for item in common_age_score["score_definition"]["features"]
    }
    if not (
        set(common_age_lofo["omitted_feature"]) == lofo_features
        and set(common_age_lofo["minimum_later_crossed_particles"])
        == {1, 2, 5, 10}
        and set(common_age_lofo["target_age_s"]) == set(target_ages)
    ):
        raise ValueError("Leave-one-feature-out design is not the fixed 3x4x5 grid")

    def unique_row(
        rows: list[dict[str, Any]],
        *,
        target_age: float,
        minimum_crossings: int,
        metric: str | None = None,
    ) -> dict[str, Any]:
        selected = [
            row
            for row in rows
            if np.isclose(float(row["target_age_s"]), target_age)
            and int(row["minimum_later_crossed_particles"])
            == minimum_crossings
            and (metric is None or row.get("metric") == metric)
        ]
        if len(selected) != 1:
            raise ValueError(
                "Multi-age pathway summary lacks one required row: "
                f"age={target_age}, threshold={minimum_crossings}, metric={metric}"
            )
        return selected[0]

    age_records = {
        float(row["target_age_s"]): row
        for row in common_age_time.get("age_records", [])
    }
    if set(age_records) != set(target_ages):
        raise ValueError("Multi-age pathway evidence lacks the three age records")
    actual_age_ms = {
        age: 1000.0 * float(age_records[age]["observed_age_min_s"])
        for age in target_ages
    }
    if any(
        not np.isclose(
            float(age_records[age]["observed_age_min_s"]),
            float(age_records[age]["observed_age_max_s"]),
        )
        for age in target_ages
    ):
        raise ValueError("Multi-age pathway runs do not share one saved age")

    core_metrics = (
        "net_axial_displacement",
        "axial_transport_efficiency",
        "sampled_tortuosity",
        "sampled_transverse_to_axial_path",
        "sampled_bed_proximity_fraction",
    )
    common_age_direction_counts = {
        age: {
            metric: int(
                unique_row(
                    common_age_time["summary"],
                    target_age=age,
                    minimum_crossings=1,
                    metric=metric,
                )["expected_direction"]
            )
            for metric in core_metrics
        }
        for age in target_ages
    }
    pathway_score_rows = {
        age: unique_row(
            common_age_score["summary"],
            target_age=age,
            minimum_crossings=1,
        )
        for age in target_ages
    }
    lofo_rows = {
        (age, threshold): [
            row
            for row in common_age_score["leave_one_feature_out_summary"]
            if np.isclose(float(row["target_age_s"]), age)
            and int(row["minimum_later_crossed_particles"]) == threshold
        ]
        for age in target_ages
        for threshold in (1, 2, 5, 10)
    }
    if any(len(rows) != 5 for rows in lofo_rows.values()):
        raise ValueError("Leave-one-feature-out summary does not contain five omissions")
    for record in common_age_score["leave_one_feature_out_summary"]:
        matched = common_age_lofo[
            np.isclose(
                common_age_lofo["target_age_s"].astype(float),
                float(record["target_age_s"]),
            )
            & (
                common_age_lofo["minimum_later_crossed_particles"].astype(int)
                == int(record["minimum_later_crossed_particles"])
            )
            & (
                common_age_lofo["omitted_feature"].astype(str)
                == str(record["omitted_feature"])
            )
        ]
        if (
            len(matched) != 1
            or int(matched.iloc[0]["runs"]) != int(record["runs"])
            or int(matched.iloc[0]["auc_above_chance"])
            != int(record["auc_above_chance"])
            or not np.isclose(
                float(matched.iloc[0]["median_auc"]),
                float(record["median_auc"]),
            )
        ):
            raise ValueError("Leave-one-feature-out CSV and JSON disagree")
    for age in (0.0025, 0.005):
        threshold_five = lofo_rows[(age, 5)]
        if not all(
            int(row["runs"]) == 6 and int(row["auc_above_chance"]) == 6
            for row in threshold_five
        ):
            raise ValueError(
                "Leave-one-feature-out threshold-five result is not 6/6"
            )

    landmark = claims["common_age_landmark_mechanisms"]
    landmark_directions = landmark["direction_counts"]
    landmark_effects = landmark["distribution_effect_sizes"]
    geometry_coupling = claims["common_age_geometry_transport_coupling"]
    geometry_coupling_metrics = geometry_coupling["metrics"]
    if int(landmark_effects["runs_with_both_later_outcomes"]) != int(
        landmark["runs_with_both_later_outcomes"]
    ):
        raise ValueError("Landmark median contrasts and distribution effect sizes use different runs")
    landmark_effect_metrics = landmark_effects["metrics"]
    for metric in (
        "landmark_net_axial_displacement_m",
        "landmark_axial_transport_efficiency_vs_unobstructed_stokes",
        "landmark_sampled_backtracking_fraction",
        "landmark_sampled_tortuosity",
    ):
        if metric not in landmark_effect_metrics:
            raise ValueError(f"Landmark effect-size evidence lacks {metric}")
        median_delta = float(landmark_effect_metrics[metric]["median_cliffs_delta"])
        if not np.isfinite(median_delta) or not -1.0 <= median_delta <= 1.0:
            raise ValueError(f"Landmark Cliff's delta is outside [-1, 1] for {metric}")
    for metric in (
        "efficiency_vs_clearance_over_df",
        "efficiency_vs_bed_proximity_fraction",
        "efficiency_vs_backtracking_fraction",
        "efficiency_vs_tortuosity",
    ):
        if metric not in geometry_coupling_metrics:
            raise ValueError(f"Geometry-transport evidence lacks {metric}")
        item = geometry_coupling_metrics[metric]
        median_rho = float(item["median_spearman_rho"])
        if int(item["finite_runs"]) <= 0 or not np.isfinite(median_rho):
            raise ValueError(f"Geometry-transport relation is undefined for {metric}")
        if not -1.0 <= median_rho <= 1.0:
            raise ValueError(f"Geometry-transport Spearman rho is outside [-1, 1] for {metric}")
    landmark_axial = landmark_directions[
        "landmark_net_axial_displacement_m_median_difference_later_crossed_minus_censored"
    ]
    landmark_efficiency = landmark_directions[
        "landmark_axial_transport_efficiency_vs_unobstructed_stokes_median_difference_later_crossed_minus_censored"
    ]
    landmark_backtracking = landmark_directions[
        "landmark_sampled_backtracking_fraction_median_difference_later_crossed_minus_censored"
    ]
    landmark_tortuosity = landmark_directions[
        "landmark_sampled_tortuosity_median_difference_later_crossed_minus_censored"
    ]
    landmark_proximity = landmark_directions[
        "landmark_sampled_bed_proximity_fraction_median_difference_later_crossed_minus_censored"
    ]
    nominal = select_nominal_benchmark(
        benchmark,
        str(values.get("benchmark_source_bed_mode", "")),
        int(values.get("benchmark_nominal_particle_count", 0)),
    )
    source_bed_mode = str(values["benchmark_source_bed_mode"])
    benchmark_nominal_count = int(values["benchmark_nominal_particle_count"])
    benchmark_matched_count = int(values["benchmark_matched_mode_particle_count"])
    benchmark_terminal_text = benchmark_terminal_interpretation(
        str(values["benchmark_terminal_status"])
    )
    benchmark_corrected = bool(values.get("benchmark_corrected_kikuchi_route", False))
    benchmark_profile_status = str(
        values.get("benchmark_external_profile_evidence_status", "")
    )
    if benchmark_corrected and not benchmark_profile_status:
        if bool(values.get("benchmark_profile_stability_passed", False)):
            benchmark_profile_status = (
                "stable_shape_agreement"
                if bool(values.get("benchmark_validation_claim_allowed", False))
                else "stable_bounded_disagreement"
            )
        else:
            benchmark_profile_status = "inconclusive_unstable_profile"
    corrected_profile_interpretation = {
        "stable_shape_agreement": (
            "The cumulative profile satisfied the predeclared temporal-stability "
            "and experimental-shape agreement bounds before this comparison was admitted."
        ),
        "stable_bounded_disagreement": (
            "The cumulative profile satisfied the temporal-stability bounds but did not "
            "meet the predeclared experimental-shape agreement bounds; the mismatch is "
            "retained as a bounded disagreement."
        ),
        "inconclusive_insufficient_crossings": (
            "Too few collector crossings occurred by the predeclared observation cap to "
            "evaluate the radial shape; the external comparison remained inconclusive."
        ),
        "inconclusive_unstable_profile": (
            "The cumulative radial profile remained time dependent at the predeclared "
            "observation cap; the external comparison remained inconclusive."
        ),
    }.get(benchmark_profile_status)
    if benchmark_corrected and corrected_profile_interpretation is None:
        raise ValueError("Corrected Kikuchi profile-evidence status is missing or invalid")
    benchmark_is_bounded = not bool(
        values.get("benchmark_validation_claim_allowed", True)
    )
    counterpart_bed_mode = "dynamic" if source_bed_mode == "frozen" else "frozen"
    source_counts = sorted(
        set(
            benchmark.loc[
                benchmark["status"].eq("complete")
                & benchmark["bed_mode"].eq(source_bed_mode)
                & benchmark["bed_seed"].eq(401)
                & np.isclose(benchmark["restitution"], 0.5)
                & np.isclose(benchmark["characteristic_velocity_m_s"], 1.0),
                "fine_particles",
            ].astype(int)
        )
    )
    if benchmark_nominal_count not in source_counts:
        raise ValueError("Benchmark source-count series lacks its nominal case")
    path_counts = contrasts["metric_direction_counts"]
    path_proximity = path_counts[
        "sampled_bed_proximity_fraction_median_difference_crossed_minus_censored"
    ]
    path_labels = {
        "mean_vx_m_s_median_difference_crossed_minus_censored": "Mean axial velocity",
        "minimum_sampled_bed_surface_clearance_over_df_median_difference_crossed_minus_censored": "normalized minimum bed clearance",
        "positive_vx_sample_fraction_median_difference_crossed_minus_censored": "positive-velocity fraction",
        "sampled_backtracking_fraction_median_difference_crossed_minus_censored": "backtracking fraction",
        "sampled_bed_overlap_fraction_median_difference_crossed_minus_censored": "bed-overlap fraction",
        "sampled_bed_proximity_fraction_median_difference_crossed_minus_censored": "bed-proximity fraction",
        "sampled_tortuosity_median_difference_crossed_minus_censored": "tortuosity",
        "sampled_transverse_to_axial_path_median_difference_crossed_minus_censored": "transverse-to-axial path ratio",
    }
    path_statements = [
        f"{path_labels[name]}: {item['positive']} positive and {item['negative']} negative contrasts"
        for name, item in sorted(path_counts.items())
    ]
    path_summary = ". ".join(
        "; ".join(path_statements[index : index + 2])
        for index in range(0, len(path_statements), 2)
    )
    completed_loading = complete_clog["insertion_completion_fraction"]
    upstream_fraction = complete_clog["upstream_centre_fraction_of_inserted"]
    packed_fraction = complete_clog["in_bed_centre_fraction_of_inserted"]
    downstream_fraction = complete_clog[
        "downstream_buffer_centre_fraction_of_inserted"
    ]
    removed_fraction = complete_clog["removed_outlet_fraction_of_inserted"]
    supplied_solid_loading = complete_clog[
        "intended_fine_to_bed_solid_volume_ratio"
    ]
    intersecting_solid_loading = complete_clog[
        "intersecting_fine_to_bed_solid_volume_ratio"
    ]
    maximum_area_loss = complete_clog["max_axial_connected_area_loss"]
    bottleneck_area_loss = complete_clog["bottleneck_connected_area_loss"]
    strongest_area_case = complete_clog.loc[maximum_area_loss.idxmax()]
    if "combined_reaches_outlet" not in complete_clog.columns:
        raise ValueError("Geometric-clogging evidence lacks outlet connectivity")
    connected_outlet_count = int(
        complete_clog["combined_reaches_outlet"]
        .astype(str)
        .str.lower()
        .eq("true")
        .sum()
    )
    def identity_sensitivity_sentence(prefix: str) -> str:
        """Describe whether paired outlet-event identities can be compared."""
        informative = int(values[f"{prefix}_identity_informative_cases"])
        timed = int(values[f"{prefix}_common_time_informative_cases"])
        if informative == 0:
            return (
                " None of the three pairs produced an outlet event within the common "
                "horizon, so crossed-particle identity stability was not estimable."
            )
        sentence = (
            f" Among the {informative} pairs with at least one outlet event, the minimum "
            f"particle-ID Jaccard coefficient was "
            f"{fmt(values[f'{prefix}_min_crossing_id_jaccard'])}."
        )
        if timed == 0:
            return sentence + (
                " No pair shared a crossed particle ID, so a within-particle first-passage "
                "time difference was not estimable."
            )
        return sentence + (
            f" Across the {timed} pairs with common crossed IDs, the largest median "
            f"absolute within-particle first-passage-time difference was "
            f"{fmt(values[f'{prefix}_max_common_crossing_time_median_abs_s'])} s."
        )

    def sensitivity_outcome(prefix: str) -> str:
        """Classify a paired model comparison against predeclared bounds."""
        delta_btc = abs(float(values[f"{prefix}_max_abs_delta_btc"]))
        relative_rmst = abs(float(values[f"{prefix}_max_abs_relative_rmst"]))
        if delta_btc <= 0.05 and relative_rmst <= 0.15:
            return "Within bounds"
        return "Bound exceeded"

    def landmark_sensitivity_sentence(
        prefix: str, alternative: str, reference: str
    ) -> str:
        """Render signed common-age path ranges for one paired model change."""
        count = int(values[f"{prefix}_landmark_paired_particle_count"])
        target_ms = 1000.0 * float(values[f"{prefix}_landmark_target_age_s"])
        observed_ms = 1000.0 * float(values[f"{prefix}_landmark_observed_age_s"])

        def signed_range(key: str, scale: float = 1.0) -> str:
            low = scale * float(values[f"{prefix}_{key}_min"])
            high = scale * float(values[f"{prefix}_{key}_max"])
            return f"{fmt(low)} to {fmt(high)}"

        return (
            f" At the common {fmt(target_ms, 3)} ms post-release landmark "
            f"(first available matched frame at {fmt(observed_ms, 3)} ms), all "
            f"three pairs retained {count:,} common particle IDs. For {alternative} "
            f"minus {reference}, the paired median axial-advance difference ranged "
            f"from {signed_range('landmark_axial_median_difference_m', 1000.0)} mm, "
            "and the paired median transverse-to-axial path-ratio difference ranged "
            f"from {signed_range('landmark_transverse_median_difference')}. The mean "
            "backtracking and bed-proximity differences ranged from "
            f"{signed_range('landmark_backtracking_mean_difference', 100.0)} and "
            f"{signed_range('landmark_proximity_mean_difference', 100.0)} percentage "
            "points, respectively. These particle-paired intervals describe within-case "
            "finite-particle variation and not independent-bed uncertainty."
        )

    def model_form_route_paragraph() -> str:
        """Explain how paired tests determine the principal 35-case model."""
        replacements = list(values["model_form_required_replacements"])
        drag_model = str(values["principal_drag_model"])
        bed_treatment = str(values["principal_bed_treatment"])
        if not replacements:
            decision = (
                "All three paired replacements satisfied both predeclared bounds."
            )
        elif len(replacements) == 1:
            label = {
                "finite_re_drag": "the finite-Reynolds-number drag correction",
                "full_vector_drag": "the transverse components of the drag force",
                "dynamic_bed": "bed-particle motion",
            }[replacements[0]]
            decision = (
                f"The comparison for {label} exceeded at least one predeclared bound."
            )
        else:
            labels = {
                "finite_re_drag": "finite-Reynolds-number drag",
                "full_vector_drag": "full-vector drag",
                "dynamic_bed": "bed motion",
            }
            selected = ", ".join(labels[item] for item in replacements)
            decision = (
                f"Multiple comparisons exceeded a predeclared bound ({selected}); "
                "the principal matrix therefore used the combined model rather than "
                "selecting a one-factor matrix post hoc."
            )
        return (
            decision
            + f" The principal 35-trajectory analysis used {drag_model} with a "
            f"{bed_treatment}. Particle-ID overlap was retained as a trajectory-level "
            "sensitivity measure."
        )

    replacements = {
        "@@INSERT_STATIC_ACCESS_DYNAMIC_PASSAGE_CONCLUSION@@": (
            "The Delaunay graph connected all formal sizes, but "
            f"{25 - nonzero_btc_cases}/25 cases had no crossing at the common "
            "horizon. With exactly matched supplied fine-solid volume across three "
            "independently packed beds, static access contributed "
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_static_route']['minimum'], 3)}--"
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_static_route']['maximum'], 3)}\\% "
            "of $0.5d_p$ log separation, inlet utilization contributed "
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_route_to_entry']['minimum'], 3)}--"
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_route_to_entry']['maximum'], 3)}\\%, "
            "and post-entry penetration contributed "
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_post_entry']['minimum'], 3)}--"
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_post_entry']['maximum'], 3)}\\%. "
            f"For $d_f/d_p=0.20$, {fmt(100.0 * cross_delay[0], 3)}--"
            f"{fmt(100.0 * cross_delay[2], 3)}\\% did not enter; among entrants, "
            f"{fmt(100.0 * cross_return[0], 3)}--{fmt(100.0 * cross_return[2], 3)}\\% "
            "later returned upstream. Selection was serial rather than a static-throat cutoff; "
            "numerical CT evaluates macroscopic pore-space degradation separately."
        ),
        "@@INSERT_AUDITED_MATRIX_TREND_CONCLUSION@@": (
            f"At the common horizon, breakthrough increased monotonically with carrier velocity in "
            f"{velocity_monotonic} of {velocity_sequences} size sequences "
            f"and decreased monotonically with size ratio in {size_monotonic} of "
            f"{size_sequences} velocity sequences."
        ),
        "@@REPORT_MONOTONICITY_WITH_EXCEPTIONS@@": (
            f"Breakthrough increased monotonically with carrier velocity in "
            f"{velocity_monotonic} of {velocity_sequences} size sequences "
            f"and decreased monotonically with size ratio in {size_monotonic} of "
            f"{size_sequences} velocity sequences. All recorded exceptions are listed in the "
            "result table rather than removed as stochastic outliers."
        ),
        "@@REPORT_RESPONSE_SURFACE_AND_OPERATIONAL_REGIMES_WITHOUT_UNIVERSAL_THRESHOLD@@": (
            f"At 0.04 s, final $\\mathit{{BTC}}$ ranged from {fmt(response['btc_min'])} to "
            f"{fmt(response['btc_max'])}; {nonzero_btc_cases} of 25 cases had at least "
            "one outlet crossing. This response surface defines finite-window lower-, intermediate-, "
            "and higher-release conditions for the present specimen, not a universal size or velocity threshold."
        ),
        "@@INSERT_FIRST_PASSAGE_KM_AND_RMST_COMPARISON@@": (
            f"Across the 25 baseline cases, the restricted mean survival time ranged from "
            f"{fmt(fp['rmst_min_s'])} to {fmt(fp['rmst_max_s'])} s, while the Kaplan--Meier "
            f"not-yet-crossed fraction at the common horizon ranged from {fmt(fp['survival_min'])} to "
            f"{fmt(fp['survival_max'])}. These right-censored measures retain information from particles "
            "that had not crossed by 0.04 s and therefore avoid equating a small leading-fraction signal with bulk passage. "
            "Particle age began at the first saved state; the maximum insertion-to-first-frame lag was "
            f"{fmt(1000.0 * fp['maximum_first_observation_lag_s'], 3)} ms."
        ),
        "@@INSERT_CROSSED_VS_CENSORED_RETARDATION_TORTUOSITY_BACKTRACKING_COMPARISON@@": (
            f"Both crossed and right-censored populations occurred in {int(contrasts['runs_with_both_outcomes'])} runs. "
            f"Crossed-minus-censored direction counts were {path_summary}. Because each record ends at its first crossing or terminal "
            "censoring, these whole-record contrasts combine path differences with outcome-dependent observation "
            "duration. They are descriptive only; mechanism interpretation relies on the common-age contrasts and "
            "is not treated as an independent-particle significance test."
        ),
        "@@INSERT_CROSSED_VS_CENSORED_BED_PROXIMITY_AND_CLEARANCE_COMPARISON@@": (
            f"The crossed-minus-censored median saved-frame bed-proximity fraction was positive in "
            f"{int(path_proximity['positive'])} runs and negative in "
            f"{int(path_proximity['negative'])} runs. At the matched particle age, the later-crossed "
            f"minus censored contrast was positive in {int(landmark_proximity['positive'])} runs and "
            f"negative in {int(landmark_proximity['negative'])} runs. This direction audit reports "
            "steric exposure without converting sparse saved-frame overlap into a collision count."
        ),
        "@@INSERT_COMMON_AGE_LANDMARK_MECHANISM_COMPARISON@@": (
            "Three comparisons used saved states at "
            f"\\SI{{{fmt(actual_age_ms[0.001], 3)}}}{{ms}}, "
            f"\\SI{{{fmt(actual_age_ms[0.0025], 3)}}}{{ms}} and "
            f"\\SI{{{fmt(actual_age_ms[0.005], 3)}}}{{ms}}. At earliest age, "
            "axial displacement and bed proximity pointed toward later crossing in "
            f"{common_age_direction_counts[0.001]['net_axial_displacement']}/11 and "
            f"{common_age_direction_counts[0.001]['sampled_bed_proximity_fraction']}/11 runs, "
            "versus only "
            f"{common_age_direction_counts[0.001]['sampled_tortuosity']}/11 and "
            f"{common_age_direction_counts[0.001]['sampled_transverse_to_axial_path']}/11. "
            f"By \\SI{{{fmt(actual_age_ms[0.0025], 3)}}}{{ms}}, the five core directions occurred in "
            f"{min(common_age_direction_counts[0.0025].values())}--"
            f"{max(common_age_direction_counts[0.0025].values())}/11 runs; at "
            f"\\SI{{{fmt(actual_age_ms[0.005], 3)}}}{{ms}}, tortuosity and transverse travel were both 11/11. "
            "An untuned equal-weight five-feature score gave median within-run AUC "
            f"{float(pathway_score_rows[0.001]['median_auc']):.3f} to "
            f"{float(pathway_score_rows[0.0025]['median_auc']):.3f} and "
            f"{float(pathway_score_rows[0.005]['median_auc']):.3f}, exceeding chance in "
            f"{int(pathway_score_rows[0.001]['auc_above_chance'])}/11, "
            f"{int(pathway_score_rows[0.0025]['auc_above_chance'])}/11 and "
            f"{int(pathway_score_rows[0.005]['auc_above_chance'])}/11 runs. "
            "Omitting each feature in turn retained four-feature median AUC ranges "
            f"{min(float(row['median_auc']) for row in lofo_rows[(0.0025, 1)]):.3f}--"
            f"{max(float(row['median_auc']) for row in lofo_rows[(0.0025, 1)]):.3f} and "
            f"{min(float(row['median_auc']) for row in lofo_rows[(0.005, 1)]):.3f}--"
            f"{max(float(row['median_auc']) for row in lofo_rows[(0.005, 1)]):.3f} "
            "at middle and late ages. At the five-crossing threshold, every omission was "
            "above chance in 6/6 runs at both ages. This excludes single-feature dominance but is "
            "not outcome-driven feature selection or external prediction. "
            f"Across {int(geometry_coupling_metrics['efficiency_vs_clearance_over_df']['finite_runs'])} finite-variation "
            f"runs, the median within-run Spearman $\\rho$ between Stokes-normalized efficiency and minimum "
            f"clearance normalized by fine-particle diameter was "
            f"{fmt(geometry_coupling_metrics['efficiency_vs_clearance_over_df']['median_spearman_rho'])}. "
            f"The corresponding median $\\rho$ values were "
            f"{fmt(geometry_coupling_metrics['efficiency_vs_bed_proximity_fraction']['median_spearman_rho'])} for "
            f"bed-proximity fraction, {fmt(geometry_coupling_metrics['efficiency_vs_backtracking_fraction']['median_spearman_rho'])} "
            f"for backtracking and {fmt(geometry_coupling_metrics['efficiency_vs_tortuosity']['median_spearman_rho'])} "
            "for tortuosity. All comparisons are within-run descriptive contrasts, not independent-particle "
            "significance or causal tests."
        ),
        "@@INSERT_TOP_WALL_PROXIMITY_WHOLE_POPULATION_AND_CROSSED_FRACTIONS@@": (
            (
                f"Of {int(top['resolved_first_crossing_positions'])} "
                f"events, {int(top['crossings_within_0p5dp_of_any_wall'])} "
                f"and {int(top['crossings_within_1dp_of_any_wall'])} were "
                "within $0.5d_p$ and $1.0d_p$. The corresponding clean-bed "
                "void fractions were "
                f"{float(wall_void_half['clean_bed_accessible_void_area_fraction']):.3f} "
                f"and {float(wall_void_one['clean_bed_accessible_void_area_fraction']):.3f}, "
                "giving "
                f"{float(wall_void_half['clean_bed_void_normalized_enrichment']):.2f}- "
                f"and {float(wall_void_one['clean_bed_void_normalized_enrichment']):.2f}-fold "
                "enrichment (run-omission ranges "
                f"{float(wall_void_half['leave_one_crossing_run_out_enrichment_min']):.2f}--"
                f"{float(wall_void_half['leave_one_crossing_run_out_enrichment_max']):.2f} "
                "and "
                f"{float(wall_void_one['leave_one_crossing_run_out_enrichment_min']):.2f}--"
                f"{float(wall_void_one['leave_one_crossing_run_out_enrichment_max']):.2f}). "
                "Both bands exceeded their clean-bed references in "
                f"{int(wall_void_conditions[0.5]['conditions_with_enrichment_above_one'])}/"
                f"{int(wall_void_conditions[0.5]['crossing_condition_count'])} "
                "crossing conditions; condition-level enrichment ranged "
                f"{float(wall_void_conditions[0.5]['condition_enrichment_min']):.2f}--"
                f"{float(wall_void_conditions[0.5]['condition_enrichment_max']):.2f} "
                "and "
                f"{float(wall_void_conditions[1.0]['condition_enrichment_min']):.2f}--"
                f"{float(wall_void_conditions[1.0]['condition_enrichment_max']):.2f}. "
                "Replacing the static denominator with each of the three "
                "accepted clean beds gave enrichment ranges "
                f"{float(wall_void_bed_bands[0.5]['reference_substitution_enrichment_min']):.2f}--"
                f"{float(wall_void_bed_bands[0.5]['reference_substitution_enrichment_max']):.2f} "
                "and "
                f"{float(wall_void_bed_bands[1.0]['reference_substitution_enrichment_min']):.2f}--"
                f"{float(wall_void_bed_bands[1.0]['reference_substitution_enrichment_max']):.2f}. "
                "These conditions share one bed and are not independent "
                "packing replicates; only b401 is event-paired, so b501 and "
                "b601 test denominator sensitivity rather than independent "
                "passage replication. "
                "Not a hydrodynamic wall-channeling estimate."
                if "resolved_first_crossing_positions" in top
                else (
                    f"The minimum sampled fine-particle surface clearance from the lid was "
                    f"{fmt(top['minimum_sampled_surface_clearance_m'])} m. The maximum case-level "
                    f"fractions with prior lid proximity were "
                    f"{fmt(top['maximum_population_fraction'])} for all particles and "
                    f"{fmt(top['maximum_outlet_crossing_fraction'])} for outlet crossings."
                )
            )
        ),
        "@@INSERT_FORCE_ONLY_VS_FORCE_PLUS_GEOMETRY_VS_INTERACTION_ERRORS@@": model_paragraph(claims),
        "@@INTERPRET_WHAT_FDW_CAPTURES_AND_WHAT_IT_MISSES@@": force_ratio_interpretation(claims),
        "@@INSERT_RELEASE_SEED_STATISTICS@@": replicate_sentence(
            "release realizations",
            sensitivity["release_seed"],
            include_internal_front=True,
        ),
        "@@INSERT_PACKING_REALIZATION_STATISTICS@@": replicate_sentence(
            "independent packing realizations",
            sensitivity["packing_realization"],
            include_internal_front=True,
        ),
        "@@INSERT_CONTROLLED_EFFECT_SCALE_COMPARISON@@": (
            f"For scale only, the median $\\mathit{{BTC}}$ span across the five velocity levels at fixed size was "
            f"{fmt(effect_scale['median_velocity_span'])}, and the median span across the five size levels at fixed "
            f"velocity was {fmt(effect_scale['median_size_span'])}. At the central transition condition, the range was "
            f"{fmt(effect_scale['release_realization_range'])} across {int(effect_scale['release_realizations'])} release "
            f"realizations and {fmt(effect_scale['packing_realization_range'])} across "
            f"{int(effect_scale['packing_realizations'])} independent packings. This is a descriptive effect-scale "
            "comparison, not a population-level uncertainty estimate. An exact additive decomposition of the complete "
            f"$5\\times5$ case grid assigned {fmt(effect_decomposition['size_main_effect_fraction'])}, "
            f"{fmt(effect_decomposition['velocity_main_effect_fraction'])}, and "
            f"{fmt(effect_decomposition['nonadditive_remainder_fraction'])} of the total $\\mathit{{BTC}}$ sum of "
            "squares to the size main effect, velocity main effect, and nonadditive remainder, respectively. Because "
            "each matrix cell contains one realization, the remainder is descriptive and is not an inferential "
            "interaction or variance component."
        ),
        "@@INSERT_CONTROLLED_EFFECT_SCALE_CONCLUSION@@": (
            f"Median controlled $\\mathit{{BTC}}$ spans were "
            f"{fmt(effect_scale['median_velocity_span'])} across velocity and "
            f"{fmt(effect_scale['median_size_span'])} across size, versus "
            f"{fmt(effect_scale['release_realization_range'])} across five release realizations and "
            f"{fmt(effect_scale['packing_realization_range'])} across three packings "
            "at the central condition."
        ),
        "@@INSERT_OBSERVATION_WINDOW_AND_0P5_1_2_PERCENT_REPORTING_LEVEL_STATISTICS@@": (
            replicate_sentence("observation windows", sensitivity["observation_window"])
            + f" Across {int(criteria['release_realizations'])} release realizations, 0.5\\%, 1\\%, and 2\\% "
            f"$\\mathit{{BTC}}$ were reached in {int(reached['first_btc_0p005_s'])}, "
            f"{int(reached['first_btc_0p01_s'])}, and {int(reached['first_btc_0p02_s'])} cases; "
            f"descriptive 95\\% Wilson intervals were "
            f"{criterion_interval_phrases[0]}, {criterion_interval_phrases[1]}, and "
            f"{criterion_interval_phrases[2]}. All three runs used the same 0.12~s window, "
            "completed all 3,000 insertions, and closed final $\\mathit{BTC}$ against unique outlet IDs. "
            "Reached times were ordered and interval-censored between saved frames. "
            "They are duration-dependent, not physical critical points."
        ),
        "@@INSERT_ACHIEVED_LOADING_AND_INSERTION_SHORTFALL_AUDIT@@": (
            f"All five loading cases met the predeclared 95\\% insertion requirement. Their achieved insertion "
            f"fractions ranged from {fmt(completed_loading.min())} to {fmt(completed_loading.max())}; nominal-loading "
            "interpretations use the realized count and volume recorded for each case. The intended supplied "
            f"fine-solid loading $\\Phi_f$ ranged from {fmt(supplied_solid_loading.min())} to "
            f"{fmt(supplied_solid_loading.max())}, while the terminal nominal volume of fine-particle spheres "
            f"intersecting the CT bed domain corresponded to {fmt(intersecting_solid_loading.min())}--"
            f"{fmt(intersecting_solid_loading.max())} of the bed-particle solid volume. At the terminal frame, "
            f"the fractions of inserted particles with centres upstream, inside the packed section, and in the "
            f"downstream buffer ranged from {fmt(upstream_fraction.min())} to {fmt(upstream_fraction.max())}, "
            f"{fmt(packed_fraction.min())} to {fmt(packed_fraction.max())}, and "
            f"{fmt(downstream_fraction.min())} to {fmt(downstream_fraction.max())}, respectively. The physically "
            f"removed fraction ranged from {fmt(removed_fraction.min())} to {fmt(removed_fraction.max())}. These "
            "four outcomes closed exactly to the realized inserted count. The supplied count was therefore not "
            "treated as packed-section occupancy; numerical CT included only fine-particle spheres intersecting "
            "the physical bed domain."
        ),
        "@@INSERT_LOADING_ENTRY_SATURATION_COMPARISON@@": (
            f"At the latest common saved time of {fmt(loading_entry['matched_elapsed_time_s'])} s for the "
            f"$d_f/d_p=0.20$ loading pair, increasing the supplied count from "
            f"{int(loading_entry['supplied_count_low']):,} to {int(loading_entry['supplied_count_high']):,} "
            f"particles ({fmt(loading_entry['supplied_count_ratio'], 3)}-fold) increased the number currently "
            f"inside the packed section from {int(loading_entry['current_in_bed_count_low']):,} to "
            f"{int(loading_entry['current_in_bed_count_high']):,}, only a "
            f"{fmt(loading_entry['current_in_bed_count_high_to_low'], 3)}-fold increase. The corresponding "
            f"fractions of the supplied batches decreased from "
            f"{fmt(100.0 * loading_entry['current_in_bed_fraction_low'], 3)}\\% to "
            f"{fmt(100.0 * loading_entry['current_in_bed_fraction_high'], 3)}\\%. The corresponding two-point "
            f"logarithmic slope of bed occupancy against supplied count was "
            f"{fmt(loading_entry['bed_occupancy_loading_exponent'], 3)}; it quantifies this pairwise sublinearity "
            "and is not interpreted as a fitted power law. "
            f"At the matched terminal frame, {fmt(100.0 * loading_entry['current_upstream_fraction_low'], 3)}\\% "
            f"and {fmt(100.0 * loading_entry['current_upstream_fraction_high'], 3)}\\% of the lower- and "
            f"higher-loading batches remained upstream, respectively. Their downstream counts were "
            f"{int(loading_entry['current_downstream_count_low']):,} and "
            f"{int(loading_entry['current_downstream_count_high']):,}. The first saved bed-entry events occurred "
            f"{fmt(loading_entry['low_loading_supply_milestone']['first_entry_time_relative_to_supply_95pct_s'], 3)} "
            f"and {fmt(loading_entry['high_loading_supply_milestone']['first_entry_time_relative_to_supply_95pct_s'], 3)} s "
            "after 95\\% of the respective batches had appeared, separating upstream waiting from subsequent "
            "pore entry. "
            f"Cumulative first-entry counts increased from {int(loading_entry['cumulative_entered_count_low']):,} "
            f"to {int(loading_entry['cumulative_entered_count_high']):,}, while the saved-frame fractions of "
            f"entered particles that later returned upstream were "
            f"{fmt(100.0 * loading_entry['returned_upstream_fraction_of_entered_low'], 3)}\\% and "
            f"{fmt(100.0 * loading_entry['returned_upstream_fraction_of_entered_high'], 3)}\\%. The in-bed "
            f"90th-percentile positions were {fmt(1000.0 * loading_entry['in_bed_x90_low_m'], 3)} and "
            f"{fmt(1000.0 * loading_entry['in_bed_x90_high_m'], 3)} mm. Higher supply therefore increased "
            "absolute entrance occupancy but not in proportion to the supplied population, with no comparable "
            "increase in penetration depth. This identifies entrance crowding and upstream accumulation; it "
            "does not by itself establish bed-wide pore blockage, which is assessed separately by the numerical-CT metrics."
        ),
        "@@INSERT_LOADING_ENTRY_SATURATION_CONCLUSION@@": (
            f"For the $d_f/d_p=0.20$ pair, a "
            f"{fmt(loading_entry['supplied_count_ratio'], 3)}-fold supply increase produced "
            f"only a {fmt(loading_entry['current_in_bed_count_high_to_low'], 3)}-fold "
            "occupancy increase, while the in-bed fraction fell from "
            f"{fmt(100.0 * loading_entry['current_in_bed_fraction_low'], 3)}\\% to "
            f"{fmt(100.0 * loading_entry['current_in_bed_fraction_high'], 3)}\\%. "
            "Entrance use was therefore sublinear and distinct from bed-wide degradation."
        ),
        "@@INSERT_LOCAL_POROSITY_LOSS_AND_CONNECTED_VOID_LOSS@@": (
            f"Combined-domain porosity ranged from {fmt(complete_clog['combined_voxel_porosity'].min())} to "
            f"{fmt(complete_clog['combined_voxel_porosity'].max())}, compared with a clean-bed value of "
            f"{fmt(complete_clog['baseline_voxel_porosity'].mean())}. Maximum local porosity loss reached "
            f"{fmt(complete_clog['max_local_porosity_loss'].max())}, mean local loss reached "
            f"{fmt(complete_clog['mean_local_porosity_loss'].max())}, and inlet-connected void-volume loss reached "
            f"{fmt(complete_clog['connectivity_loss'].max())}. The axial centroid of absolute porosity loss ranged from "
            f"{fmt(1000.0 * complete_clog['porosity_loss_axial_centroid_m'].min())} to "
            f"{fmt(1000.0 * complete_clog['porosity_loss_axial_centroid_m'].max())} mm, while $x_{{90}}$ ranged from "
            f"{fmt(1000.0 * complete_clog['porosity_loss_x90_m'].min())} to "
            f"{fmt(1000.0 * complete_clog['porosity_loss_x90_m'].max())} mm. The fraction of integrated pore loss "
            f"within the first millimetre ranged from {fmt(complete_clog['porosity_loss_fraction_within_1mm'].min())} "
            f"to {fmt(complete_clog['porosity_loss_fraction_within_1mm'].max())}. The local-loss peak was "
            f"{fmt(complete_clog['peak_to_mean_local_porosity_loss_ratio'].min(), 2)}--"
            f"{fmt(complete_clog['peak_to_mean_local_porosity_loss_ratio'].max(), 2)} times the full-bed axial "
            f"mean, while $x_{{90}}/L$ ranged from "
            f"{fmt(complete_clog['porosity_loss_x90_over_bed_length'].min())} to "
            f"{fmt(complete_clog['porosity_loss_x90_over_bed_length'].max())}. These length scales distinguish "
            "entrance-localized occupation from deeper distributed penetration."
        ),
        "@@INSERT_DIRECT_OCCUPATION_CONTRIBUTION_RANGE@@": (
            f"{fmt(complete_clog['direct_void_occupation_contribution_to_connected_loss'].min(), 5)}--"
            f"{fmt(complete_clog['direct_void_occupation_contribution_to_connected_loss'].max(), 5)}"
        ),
        "@@INSERT_DISCONNECTED_VOID_CHANGE_RANGE@@": (
            f"{fmt(complete_clog['disconnected_void_change_contribution_to_connected_loss'].min(), 5)}--"
            f"{fmt(complete_clog['disconnected_void_change_contribution_to_connected_loss'].max(), 5)}"
        ),
        "@@INSERT_CONNECTED_VOID_DECOMPOSITION_RESIDUAL@@": (
            f"{fmt(complete_clog['connected_void_loss_decomposition_residual'].abs().max(), 5)}"
        ),
        "@@INSERT_CONNECTED_AREA_CONSTRICTION_COMPARISON@@": (
            "Plane-wise connected-area loss spanned "
            f"{fmt(100.0 * maximum_area_loss.min(), 3)}\\% to "
            f"{fmt(100.0 * maximum_area_loss.max(), 3)}\\%; bottleneck loss was "
            f"{fmt(100.0 * bottleneck_area_loss.min(), 3)}\\% to "
            f"{fmt(100.0 * bottleneck_area_loss.max(), 3)}\\%. The strongest case had "
            f"{fmt(100.0 * strongest_area_case['bottleneck_connected_area_loss'], 3)}\\% bottleneck loss; "
            f"all {connected_outlet_count} remained outlet-connected; inlet filling did not imply bed-scale "
            "constriction."
        ),
        "@@INSERT_HIGH_LOADING_TOPOLOGY_RESOLUTION_INTERPRETATION@@": (
            "Across two 30,000-particle cases, 50-to-25~\\si{\\micro m} differences were "
            f"{fmt(100.0 * topology_interface_differences.min(), 3)}--"
            f"{fmt(100.0 * topology_interface_differences.max(), 3)}\\% for the apparent "
            "interface-exponent increment and "
            f"{fmt(topology_euler_differences.min(), 3)}--"
            f"{fmt(topology_euler_differences.max(), 3)} percentage points for the Euler response. "
            f"The nine-phase 50~\\si{{\\micro m}} grid-origin check was passed by "
            f"{topology_interface_phase_passes}/2 interface responses and "
            f"{topology_euler_phase_passes}/2 Euler responses. "
            + topology_result_sentence
            + " Box-counting value is finite-range, not intrinsic fractal dimension."
        ),
        "@@INSERT_HIGH_LOADING_POSTFEED_VOLUME_BALANCE@@": (
            "\\input{main_high_loading_postfeed_volume_balance.tex}"
        ),
        "@@INSERT_SCREENING_CLOGGING_PATHWAY@@": (
            f"Across {pathway_n} nonzero saved states from the six completed loading trajectories, "
            "the descriptive Spearman coefficient between the observed in-domain fine-solid inventory, "
            "normalized by bed-particle solid volume, and mean bed porosity loss was "
            f"{fmt(pathway_rho['observed_inventory_ratio_vs_mean_porosity_loss'], 3)}. "
            "Saved states within one trajectory are not independent replicates, so no significance test "
            "or population-level inference is attached to this pooled coefficient. The terminal "
            "centre-based bed-entry fraction ranged from "
            f"{fmt(100.0 * pathway_entry.min(), 3)}\\% to {fmt(100.0 * pathway_entry.max(), 3)}\\%, "
            "and the ratio of maximum local to mean bed porosity loss ranged from "
            f"{fmt(pathway_localization.min(), 3)} to {fmt(pathway_localization.max(), 3)}. "
            "The current in-domain inventory therefore did not provide a direct measure of distributed bed occupation when "
            "upstream screening varied strongly. Once particles occupied the CT domain, the descriptive "
            "coefficients between mean porosity loss and connected-void loss and between mean porosity loss "
            f"and the porosity-only Kozeny--Carman estimate were {fmt(pathway_rho['mean_porosity_loss_vs_connectivity_loss'], 3)} "
            f"and {fmt(pathway_rho['mean_porosity_loss_vs_resistance_increase'], 3)}, respectively. The latter "
            "association is partly structural by construction and is not an independent pressure validation."
        ),
        "@@INSERT_FIVE_CASE_LOADING_BRANCH_SYNTHESIS@@": (
            "The complete five-case loading branch retained all prescribed size--count "
            "combinations. At $d_f/d_p=0.10$, signed 3,000-to-30,000-particle changes in "
            "in-bed fraction, maximum local porosity loss, connected-void loss and "
            "porosity-only resistance increase were "
            f"{fmt(loading_response['0.10']['in_bed_centre_fraction_of_inserted']['highest_minus_lowest_loading'])}, "
            f"{fmt(loading_response['0.10']['max_local_porosity_loss']['highest_minus_lowest_loading'])}, "
            f"{fmt(loading_response['0.10']['connectivity_loss']['highest_minus_lowest_loading'])} and "
            f"{fmt(loading_response['0.10']['kozeny_carman_viscous_resistance_increase']['highest_minus_lowest_loading'])}. "
            "Across 3,000, 10,000 and 30,000 particles at $d_f/d_p=0.20$, the "
            "corresponding lowest-to-highest signed changes were "
            f"{fmt(loading_response['0.20']['in_bed_centre_fraction_of_inserted']['highest_minus_lowest_loading'])}, "
            f"{fmt(loading_response['0.20']['max_local_porosity_loss']['highest_minus_lowest_loading'])}, "
            f"{fmt(loading_response['0.20']['connectivity_loss']['highest_minus_lowest_loading'])} and "
            f"{fmt(loading_response['0.20']['kozeny_carman_viscous_resistance_increase']['highest_minus_lowest_loading'])}. "
            "The three-point loading-shape check at $d_f/d_p=0.20$ classified "
            "in-bed fraction, local porosity loss, connected-void loss and porosity-only resistance "
            "increase as "
            f"{three_point_shapes['in_bed_centre_fraction_of_inserted']}, "
            f"{three_point_shapes['max_local_porosity_loss']}, "
            f"{three_point_shapes['connectivity_loss']} and "
            f"{three_point_shapes['kozeny_carman_viscous_resistance_increase']}; "
            "their largest single-interval shares of total absolute change were "
            f"{fmt(three_point_maximum_interval_shares['in_bed_centre_fraction_of_inserted'])}, "
            f"{fmt(three_point_maximum_interval_shares['max_local_porosity_loss'])}, "
            f"{fmt(three_point_maximum_interval_shares['connectivity_loss'])} and "
            f"{fmt(three_point_maximum_interval_shares['kozeny_carman_viscous_resistance_increase'])}. "
            "These within-size controlled loading contrasts are post-specified "
            "fixed-point descriptions, not fitted loading laws or independent "
            "population replicates."
        ),
        "@@INSERT_EQUAL_COUNT_STATIC_ACCESS_AND_REALIZED_OCCUPANCY_COMPARISON@@": (
            f"At the equal supplied count of {int(geometry_interplay['fine_particle_count']):,}, the static "
            f"inlet-accessible bulk-volume fraction {static_verb} from "
            f"{fmt(geometry_interplay['static_accessible_volume_fraction']['small'])} at "
            f"$d_f/d_p={fmt(geometry_interplay['small_df_over_dp'])}$ to "
            f"{fmt(geometry_interplay['static_accessible_volume_fraction']['large'])} at "
            f"$d_f/d_p={fmt(geometry_interplay['large_df_over_dp'])}$, a relative {static_noun} of "
            f"{fmt(100.0 * static_magnitude, 3)}\\%. "
            f"The corresponding terminal in-bed fractions {realized_verb} from "
            f"{fmt(geometry_interplay['realized_in_bed_fraction']['small'])} to "
            f"{fmt(geometry_interplay['realized_in_bed_fraction']['large'])}, a relative {realized_noun} of "
            f"{fmt(100.0 * realized_magnitude, 3)}\\%. "
            f"Meanwhile, the maximum local porosity-loss ratio {porosity_verb} from "
            f"{fmt(geometry_interplay['maximum_local_porosity_loss']['small'])} to "
            f"{fmt(geometry_interplay['maximum_local_porosity_loss']['large'])}, a relative {porosity_noun} of "
            f"{fmt(100.0 * porosity_magnitude, 3)}\\%, and its axial centroid "
            f"moved from {fmt(geometry_interplay['porosity_loss_centroid_mm']['small'])} to "
            f"{fmt(geometry_interplay['porosity_loss_centroid_mm']['large'])} mm. "
            f"{static_path_interpretation} {equal_count_interpretation} This equal-count "
            "comparison does not isolate size from supplied fine-solid volume."
        ),
        "@@INSERT_EQUAL_COUNT_FIRST_ENTRY_AND_UPSTREAM_RETURN_DYNAMICS@@": (
            f"Both equal-count cases completed their feed by "
            f"{fmt(max(float(row['all_particles_first_observed_time_s']) for row in entry_rows))} s. "
            f"For $d_f/d_p=0.10$, {int(entry_rows[0]['ever_entered_count'])} of "
            f"{int(entry_rows[0]['final_observed_unique_particles'])} particles "
            f"({fmt(100.0 * entry_rows[0]['ever_entered_fraction'], 3)}\\%) entered the packed section "
            f"at least once, compared with {int(entry_rows[1]['ever_entered_count'])} of "
            f"{int(entry_rows[1]['final_observed_unique_particles'])} "
            f"({fmt(100.0 * entry_rows[1]['ever_entered_fraction'], 3)}\\%) for $d_f/d_p=0.20$. "
            f"The median particle age to first entry increased from "
            f"{fmt(entry_rows[0]['particle_age_to_first_entry_median_s'])} to "
            f"{fmt(entry_rows[1]['particle_age_to_first_entry_median_s'])} s. Among particles that entered, "
            f"the saved-frame upstream-return fractions were "
            f"{fmt(100.0 * entry_rows[0]['returned_upstream_fraction_of_entered'], 3)}\\% and "
            f"{fmt(100.0 * entry_rows[1]['returned_upstream_fraction_of_entered'], 3)}\\%, respectively. "
            "The much larger upstream population at the larger size therefore results mainly from failure "
            "to enter during the finite observation window, not from a higher post-entry return fraction. "
            "The conditional first-entry rates among particles not yet inside were evaluated over three matched intervals. "
            f"{entry_rate_sentence}. "
            "The persistent rate difference shows that the size effect is not only a shift in the first-entry "
            "time distribution; the larger particles continued to utilize inlet routes less frequently over "
            "each matched interval. "
            "Entry and return events are saved-frame observations and do not reconstruct sub-output excursions."
        ),
        "@@INSERT_INLET_GEOMETRIC_SELECTION_AND_ROUTE_UTILIZATION@@": (
            f"Mapping each first saved transverse position to the nearest inlet Delaunay pore cell showed "
            f"that {fmt(100.0 * inlet_rows[0]['nominally_passable_nearest_route_fraction'], 3)}\\% and "
            f"{fmt(100.0 * inlet_rows[1]['nominally_passable_nearest_route_fraction'], 3)}\\% of the nearest "
            f"routes were nominally passable at $d_f/d_p=0.10$ and 0.20, whereas only "
            f"{fmt(100.0 * inlet_rows[0]['entry_fraction'], 3)}\\% and "
            f"{fmt(100.0 * inlet_rows[1]['entry_fraction'], 3)}\\% of particles entered. The resulting "
            f"static-route utilization fractions were "
            f"{fmt(100.0 * inlet_rows[0]['static_route_utilization_fraction'], 3)}\\% and "
            f"{fmt(100.0 * inlet_rows[1]['static_route_utilization_fraction'], 3)}\\%. Across the four "
            f"initial-alignment quartiles, entry fractions spanned "
            f"{fmt(100.0 * min(row['entry_fraction'] for row in inlet_rows[0]['entry_fraction_by_alignment_quartile']), 3)}--"
            f"{fmt(100.0 * max(row['entry_fraction'] for row in inlet_rows[0]['entry_fraction_by_alignment_quartile']), 3)}\\% "
            f"and {fmt(100.0 * min(row['entry_fraction'] for row in inlet_rows[1]['entry_fraction_by_alignment_quartile']), 3)}--"
            f"{fmt(100.0 * max(row['entry_fraction'] for row in inlet_rows[1]['entry_fraction_by_alignment_quartile']), 3)}\\%, "
            "respectively. Binary static accessibility and initial transverse alignment therefore do not "
            "explain the large-particle entry deficit. The nearest-cell mapping is a geometric diagnostic, "
            "not a reconstruction of the exact pore-throat trajectory."
        ),
        "@@INSERT_STAGEWISE_PENETRATION_SELECTION@@": (
            f"The stagewise reduction sharpened this separation. The larger-to-smaller "
            f"fraction ratio was {fmt(stagewise['pair_comparison']['larger_to_smaller_stage_fraction_ratio']['static route nominally passable'])} "
            f"for nominal static route availability, but only "
            f"{fmt(stagewise['pair_comparison']['larger_to_smaller_stage_fraction_ratio']['entered packed section'])} "
            f"for realized bed entry. It decreased further to "
            f"{fmt(stagewise['pair_comparison']['larger_to_smaller_stage_fraction_ratio']['maximum depth >= 1 dp'])} "
            f"for particles reaching at least $1d_p$ and "
            f"{fmt(stagewise['pair_comparison']['larger_to_smaller_stage_fraction_ratio']['maximum depth >= 2 dp'])} "
            f"for particles reaching at least $2d_p$ into the packed section. Thus, the "
            "conditional probability of entry given a nominally passable nearest route was "
            f"{fmt(100.0 * small_transitions['passable static route -> entry']['conditional_probability'], 3)}\\% "
            f"for $d_f/d_p=0.10$ and {fmt(100.0 * large_transitions['passable static route -> entry']['conditional_probability'], 3)}\\% "
            "for $d_f/d_p=0.20$. For the larger particles, the corresponding entry probability "
            f"among routes classified as non-passable was {fmt(100.0 * large_transitions['non-passable static route -> entry']['conditional_probability'], 3)}\\%, "
            f"with 95\\% Wilson intervals of "
            f"{fmt(100.0 * large_transitions['passable static route -> entry']['wilson_lower'], 3)}--"
            f"{fmt(100.0 * large_transitions['passable static route -> entry']['wilson_upper'], 3)}\\% and "
            f"{fmt(100.0 * large_transitions['non-passable static route -> entry']['wilson_lower'], 3)}--"
            f"{fmt(100.0 * large_transitions['non-passable static route -> entry']['wilson_upper'], 3)}\\%, respectively. "
            "The overlapping intervals show that this binary nearest-route label had little predictive power for actual entry. "
            f"The particle-level $2\\times2$ comparison gave an odds ratio of "
            f"{fmt(large_route_association['fisher_odds_ratio'], 3)}, a two-sided Fisher exact "
            f"$p$ value of {fmt(large_route_association['fisher_two_sided_p'], 3)}, and a Matthews "
            f"correlation coefficient of {fmt(large_route_association['matthews_correlation'], 3)}. "
            "They describe finite particles within one bed realization, not independent packing-level uncertainty. "
            "After entry, the larger-to-smaller conditional-probability ratios were "
            f"{fmt(conditional_pair['larger_to_smaller_conditional_probability_ratio']['entry -> 0.25 dp'])}, "
            f"{fmt(conditional_pair['larger_to_smaller_conditional_probability_ratio']['0.25 dp -> 0.5 dp'])}, "
            f"{fmt(conditional_pair['larger_to_smaller_conditional_probability_ratio']['0.5 dp -> 1 dp'])}, and "
            f"{fmt(conditional_pair['larger_to_smaller_conditional_probability_ratio']['1 dp -> 2 dp'])} "
            "over the four successive depth transitions. The dominant size discrimination therefore "
            "occurred during finite-time entry and again during penetration beyond the first bed-particle "
            "diameter, rather than through loss of binary static connectivity alone. These fractions use "
            "all supplied particles as the denominator and "
            "remain descriptive because equal counts imply unequal fine-solid volumes."
        ),
        "@@INSERT_EXACT_EQUAL_VOLUME_SIZE_CONTROL@@": (
            f"At exactly matched supplied fine-solid volume, the $d_f/d_p="
            f"{fmt(equal_small['df_over_dp'])}$ case contained "
            f"$N_f={int(equal_small['supplied_count']):,}$ particles and the "
            f"$d_f/d_p={fmt(equal_large['df_over_dp'])}$ case contained "
            f"$N_f={int(equal_large['supplied_count']):,}$. The larger-to-smaller "
            f"fraction ratio decreased from {fmt(equal_stage_ratios['static route nominally passable'])} "
            f"for nominal static-route availability to {fmt(equal_stage_ratios['entered packed section'])} "
            f"for bed entry and {fmt(equal_stage_ratios['maximum depth >= 0.5 dp'])} for "
            f"reaching $0.5d_p$. It fell further to {fmt(equal_stage_ratios['maximum depth >= 1 dp'])} "
            f"at $1d_p$ and {fmt(equal_stage_ratios['maximum depth >= 2 dp'])} at $2d_p$; "
            "these deeper values are retained as the sparse leading tail rather than the primary comparison. "
            "This exact-volume, common-bed comparison removes "
            "the eightfold supplied-volume difference in the equal-count pair while "
            "retaining the physical changes in particle count, Stokes response and "
            "collision geometry caused by particle size. The contact-free Stokes "
            "reference reached the inlet within the available observed age for "
            f"{int(equal_small_reference['reference_reaches_inlet_by_final_count']):,}/"
            f"{int(equal_small_reference['particle_count']):,} smaller particles and "
            f"{int(equal_large_reference['reference_reaches_inlet_by_final_count']):,}/"
            f"{int(equal_large_reference['particle_count']):,} larger particles. "
            "Among those reference-reachable populations, "
            f"{int(equal_small_reference['observed_entry_among_reference_reachable_count']):,} and "
            f"{int(equal_large_reference['observed_entry_among_reference_reachable_count']):,} particles entered, while "
            f"{int(equal_small_reference['censored_despite_reference_arrival_count']):,} and "
            f"{int(equal_large_reference['censored_despite_reference_arrival_count']):,} remained upstream despite reference arrival. "
            "After restricting both populations to particles whose contact-free "
            "reference reached the inlet, the observed entry fractions were "
            f"{fmt(100.0 * equal_small_reference['observed_entry_fraction_among_reference_reachable'], 3)}\\% and "
            f"{fmt(100.0 * equal_large_reference['observed_entry_fraction_among_reference_reachable'], 3)}\\%. "
            "The finite-time size contrast therefore remained after separating particles "
            "that had insufficient physical age to arrive at the inlet. For the larger "
            "particles, the nearest binary route proxy gave entry probabilities of "
            f"{fmt(100.0 * equal_large_transitions['passable static route -> entry']['conditional_probability'], 3)}\\% "
            "for nominally passable routes and "
            f"{fmt(100.0 * equal_large_transitions['non-passable static route -> entry']['conditional_probability'], 3)}\\% "
            "otherwise. The corresponding Fisher exact $p$ value was "
            f"{fmt(equal_large_association['fisher_two_sided_p'], 3)} and the Matthews "
            f"correlation was {fmt(equal_large_association['matthews_correlation'], 3)}, "
            "so the nearest static-route label was not a deterministic predictor of entry. "
            "Using successive increments in $\\ln(S_{0.10}/S_{0.20})$, where $S$ is the "
            "fraction of all supplied particles surviving each stage, the largest "
            "increments occurred from "
            f"$0.5d_p$ to $1d_p$ ({fmt(dict(exact_increments)['0.5 dp -> 1 dp'], 4)}) and from nominally "
            f"passable static routes to realized entry ({fmt(dict(exact_increments)['static route -> entry'], 4)}). "
            "The former is interpreted only as a low-count deep-penetration tail; the three-bed "
            "$0.5d_p$ decomposition provides the primary mechanism comparison. "
            "The entry-to-$0.25d_p$ increment remained substantial at "
            f"{fmt(dict(equal_discrimination)['entry -> 0.25 dp'], 4)}, whereas the "
            "$0.25d_p$-to-$0.5d_p$ increment was "
            f"{fmt(dict(equal_discrimination)['0.25 dp -> 0.5 dp'], 4)}. No larger particle "
            "reached $2d_p$, so that final transition is reported as zero observed survival "
            "rather than assigned an infinite logarithmic value. The primary decomposition "
            "was evaluated at $0.5d_p$, which was reached by "
            f"{equal_large_stage_counts['maximum depth >= 0.5 dp']} larger particles. "
            f"The total logarithmic size separation there was {fmt(total_discrimination_to_half_dp, 4)}. "
            "Static route availability contributed "
            f"{fmt(100.0 * half_dp_discrimination_shares['static route availability'], 3)}\\%, "
            "realized inlet utilization contributed "
            f"{fmt(100.0 * half_dp_discrimination_shares['static route -> entry'], 3)}\\%, and "
            "post-entry penetration contributed "
            f"{fmt(100.0 * half_dp_post_entry_share, 3)}\\%. Thus, "
            f"{fmt(100.0 * (1.0 - half_dp_discrimination_shares['static route availability']), 3)}\\% "
            "of the resolved log separation arose after static route availability. This decomposition shows "
            "that the size contrast accumulates at several serial bottlenecks instead of "
            "originating from one binary pore-size cutoff. At $1d_p$, the total log separation "
            f"increased to {fmt(total_discrimination_to_one_dp, 4)}, but only "
            f"{equal_large_stage_counts['maximum depth >= 1 dp']} larger particles reached that depth. "
            "This deeper result is therefore treated as a low-count tail rather than the primary decomposition. "
            "Across the three independently "
            "packed beds, the larger-to-smaller supplied-fraction ratio ranged from "
            f"{fmt(independent_metrics['larger_to_smaller_static_route_fraction_ratio']['minimum'], 4)} to "
            f"{fmt(independent_metrics['larger_to_smaller_static_route_fraction_ratio']['maximum'], 4)} "
            "for nominal static-route availability, from "
            f"{fmt(independent_metrics['larger_to_smaller_entry_fraction_ratio']['minimum'], 4)} to "
            f"{fmt(independent_metrics['larger_to_smaller_entry_fraction_ratio']['maximum'], 4)} "
            "for realized entry, and from "
            f"{fmt(independent_metrics['larger_to_smaller_one_dp_fraction_ratio']['minimum'], 4)} to "
            f"{fmt(independent_metrics['larger_to_smaller_one_dp_fraction_ratio']['maximum'], 4)} "
            "for reaching $1d_p$. "
            "Across the three beds, the primary decomposition was evaluated at $0.5d_p$, "
            "where the larger-particle survivor count ranged from "
            f"{int(independent_metrics['larger_half_dp_count']['minimum'])} to "
            f"{int(independent_metrics['larger_half_dp_count']['maximum'])} per bed. "
            "The static-route contribution to this log separation ranged from "
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_static_route']['minimum'], 3)}\\% to "
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_static_route']['maximum'], 3)}\\%, "
            "the inlet-utilization contribution ranged from "
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_route_to_entry']['minimum'], 3)}\\% to "
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_route_to_entry']['maximum'], 3)}\\%, and "
            "post-entry penetration contributed "
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_post_entry']['minimum'], 3)}\\% to "
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_post_entry']['maximum'], 3)}\\%. "
            "The $1d_p$ decomposition was retained only as a deep-penetration tail because "
            "the larger-particle count there ranged from "
            f"{int(independent_metrics['larger_one_dp_count']['minimum'])} to "
            f"{int(independent_metrics['larger_one_dp_count']['maximum'])} per bed. "
            + (
                "The age-corrected entry contrast persisted in all three beds, "
                if independent_age_contrast
                else "The age-corrected entry contrast did not persist in every bed, "
            )
            + (
                "and every bed showed serial penetration selection. "
                if independent_serial_selection
                else "and serial penetration selection was not observed in every bed. "
            )
            + (
                "Positive size discrimination was distributed across at least two finite "
                "transitions in every bed. "
                if independent_distributed_selection
                else "Distributed positive size discrimination was not present in every bed. "
            )
            + f"The largest median finite-stage increment occurred from {independent_largest_median_stage_text}. "
            "These ranges are descriptive bed-level variation from three independent packings, "
            "not population confidence limits. "
            "For the $d_f/d_p=0.20$ cases, a logistic classifier fitted to static "
            "route capacity and inlet-pore distance in b401 was transferred without "
            "refitting to b501 and b601. Its held-out ROC AUC ranged from "
            f"{fmt(transfer_auc[0], 4)} to {fmt(transfer_auc[2], 4)} "
            f"(mean {fmt(transfer_auc[1], 4)}). "
            "Its Brier skill relative to the b401 mean-entry baseline was nonpositive "
            f"in both held-out beds ({fmt(transfer_brier_skill[0], 4)} to "
            f"{fmt(transfer_brier_skill[2], 4)}). Across the same beds, nominally "
            "passable-route fractions ranged from "
            f"{fmt(transfer_passable.min(), 4)} to {fmt(transfer_passable.max(), 4)}, "
            "whereas realized entry fractions ranged from "
            f"{fmt(transfer_entry.min(), 4)} to {fmt(transfer_entry.max(), 4)}. "
            "The nearest static inlet descriptors therefore provided little ranking "
            "skill for particle entry across independent packings, consistent with "
            "additional dynamic selection by contacts and finite residence time. "
            "This interpretation is supported directly by the particle trajectories. "
            "Among particles whose contact-free Stokes reference reached the inlet, "
            f"{fmt(100.0 * cross_delay[0], 3)}--{fmt(100.0 * cross_delay[2], 3)}\\% "
            "still did not enter the packed section. For particles that entered, the "
            "bed-level median transverse-to-axial path ratio ranged from "
            f"{fmt(cross_transverse[0], 3)} to {fmt(cross_transverse[1], 3)}, and "
            f"{fmt(100.0 * cross_return[0], 3)}--{fmt(100.0 * cross_return[2], 3)}\\% "
            "subsequently returned upstream. Contact-free arrival time alone was therefore "
            "not sufficient to predict entry; realized entry involved non-axial pore searching and "
            "reversible shallow penetration. "
            "The median contact-free inlet times were "
            f"\\SI{{{fmt(equal_small_reference['median_contact_free_time_to_inlet_s'], 6)}}}{{s}} and "
            f"\\SI{{{fmt(equal_large_reference['median_contact_free_time_to_inlet_s'], 6)}}}{{s}}, respectively. "
            "Particles whose reference trajectory had not reached the inlet were "
            "classified as upstream age-limited rather than pore-retained."
        ),
        "@@INSERT_NEAR_MATCHED_SOLID_LOADING_SIZE_COMPARISON@@": (
            f"In the near-matched-loading comparison, the $d_f/d_p={fmt(near_cases[0]['df_over_dp'])}$, "
            f"$N_f={int(near_cases[0]['fine_particle_count']):,}$ case had $\\Phi_f="
            f"{fmt(near_cases[0]['supplied_fine_solid_loading'])}$, while the "
            f"$d_f/d_p={fmt(near_cases[1]['df_over_dp'])}$, $N_f={int(near_cases[1]['fine_particle_count']):,}$ "
            f"case had $\\Phi_f={fmt(near_cases[1]['supplied_fine_solid_loading'])}$. Intended and achieved "
            f"loading differences were {fmt(100.0 * near_matched['intended_relative_loading_difference'], 3)}\\% "
            f"and {fmt(100.0 * near_matched['achieved_relative_loading_difference'], 3)}\\%, respectively. "
            "The "
            f"final $\\mathit{{BTC}}$ values were {fmt(near_cases[0]['btc_final'])} and "
            f"{fmt(near_cases[1]['btc_final'])}; in-bed fractions were "
            f"{fmt(near_cases[0]['in_bed_centre_fraction_of_inserted'])} and "
            f"{fmt(near_cases[1]['in_bed_centre_fraction_of_inserted'])}; maximum local porosity losses were "
            f"{fmt(near_cases[0]['max_local_porosity_loss'])} and "
            f"{fmt(near_cases[1]['max_local_porosity_loss'])}; connected-void losses were "
            f"{fmt(near_cases[0]['connectivity_loss'])} and {fmt(near_cases[1]['connectivity_loss'])}; and "
            f"Axial-porosity-only Kozeny--Carman resistance ratios were "
            f"{fmt(near_cases[0]['kozeny_carman_viscous_resistance_ratio'])} and "
            f"{fmt(near_cases[1]['kozeny_carman_viscous_resistance_ratio'])}. Both meet the predeclared "
            "25\\% tolerance; loading differences remain, and size still changes geometry and dynamics."
        ),
        "@@INSERT_KOZENY_CARMAN_RESISTANCE_RATIO_AND_RELATION_TO_CONNECTIVITY_LOSS@@": (
            f"The axial porosity-only Kozeny--Carman resistance ratio ranged from "
            f"{fmt(complete_clog['kozeny_carman_viscous_resistance_ratio'].min())} to "
            f"{fmt(complete_clog['kozeny_carman_viscous_resistance_ratio'].max())}. It is reported beside, rather "
            "than substituted for, connected-void loss because they are different transformations of the same "
            "structure and need not vary proportionally. Fixed length makes this porosity-only: "
            "specific-surface, tortuosity and pore-flow effects are excluded. It is neither "
            "a solved pressure drop nor a complete permeability prediction."
        ),
        "@@INSERT_CONDITIONAL_OPERATIONAL_MAP_AND_DUAL_MONITORING_GUIDANCE@@": (
            "Within the investigated parameter window, the response map motivates paired monitoring: "
            "outlet particle counts for retention failure, pressure or permeability for flow-capacity loss, "
            "and validated connectivity for network-scale path loss. No absolute intervention boundary "
            "is inferred from the DEM map alone."
        ),
        "@@INSERT_REQUESTED_AND_REALIZED_BENCHMARK_FEED_RATE_CALIBRATION@@": (
            f"The nominal published-benchmark case realized {fmt(values['benchmark_nominal_realized_mass_rate_kg_s'], 6)} kg/s, "
            f"an absolute relative error of {fmt(values['benchmark_nominal_feed_rate_relative_error'])} from the "
            "reported 0.015 kg/s source. All sensitivity cases retained their individually audited realized rates."
        ),
        "@@INSERT_KIKUCHI_BENCHMARK_DESIGN@@": (
            (
                f"The corrected comparison used one 6,000-particle dynamic-bed calculation with the "
                "source rolling-resistance equation implemented directly. Its collection-conditional "
                "radial profile was evaluated only after the predeclared event-count and temporal-stability "
                "conditions were applied. No parameter was adjusted to improve profile agreement. "
                "This external comparison tests gravity- and contact-driven radial dispersion, not "
                "absolute packed-bed breakthrough or pressure drop."
            )
            if benchmark_corrected
            else (
            (
                f"The bounded comparison used matched {benchmark_nominal_count:,}-particle dynamic "
                "and frozen beds. The former preserves the source moving-bed treatment; the latter "
                "tests fixed-matrix sensitivity. The route followed the predeclared 3 s limit, not "
                "profile agreement."
            )
            if benchmark_is_bounded
            else (
                f"The selected {source_bed_mode}-bed series used "
                f"{', '.join(f'{count:,}' for count in source_counts)} fine particles. "
                f"The {benchmark_nominal_count:,}-particle case matches the source count; smaller cases test "
                f"finite-count convergence. A matched {benchmark_matched_count:,}-particle "
                f"{counterpart_bed_mode}-bed case tests bed treatment. The route follows the completed "
                "bed-mode comparison, not profile agreement."
            )
            )
        ),
        "@@INSERT_KIKUCHI_SOURCE_COUNT_VALIDATION_AND_SENSITIVITY_RESULTS@@": (
            (
                f"For the collection-conditional radial profile, the corrected "
                f"{benchmark_nominal_count:,}-particle dynamic-bed calculation gave a range-normalized "
                f"RMSE of {fmt(values['benchmark_nominal_range_normalized_rmse'])}, a correlation of "
                f"{fmt(values['benchmark_nominal_correlation'])}. The radial total-variation and Wasserstein distances "
                f"were {fmt(values['benchmark_nominal_radial_total_variation_distance'])}/"
                f"{fmt(values['benchmark_nominal_radial_wasserstein_distance_mm'])} mm. "
                f"{corrected_profile_interpretation} The present finite-window crossing fraction was "
                f"{fmt(values['benchmark_nominal_crossing_fraction'])}; it is not treated as a source "
                "validation target because the reference does not report the corresponding terminal "
                f"collection fraction. After {fmt(values['benchmark_post_feed_observation_time_s'])} s "
                f"of post-feed observation, the latest 0.1 s contained "
                f"{fmt(values['benchmark_terminal_recent_crossing_fraction'])} of the supplied population. "
                "The equation-form rolling law was used without profile-based "
                "parameter adjustment. Every admitted crossing was interpolated between saved states "
                "bracketing the collection plane."
            )
            if benchmark_corrected
            else (
            f"For the collection-conditional normalized radial profile, the "
            f"{benchmark_nominal_count:,}-particle {source_bed_mode}-bed case gave normalized/raw RMSE of "
            f"{fmt(values['benchmark_nominal_range_normalized_rmse'])}/"
            f"{fmt(values['benchmark_nominal_rmse'])}; the deterministic digitization envelope was "
            f"{fmt(values['benchmark_nominal_rmse_digitization_lower'])}--"
            f"{fmt(values['benchmark_nominal_rmse_digitization_upper'])} (not a confidence interval). "
            "Correlation was "
            f"{fmt(values['benchmark_nominal_correlation'])}. The radial total-variation and Wasserstein distances were "
            f"{fmt(values['benchmark_nominal_radial_total_variation_distance'])}/"
            f"{fmt(values['benchmark_nominal_radial_wasserstein_distance_mm'])} mm. "
            "Against the uniform-areal reference, RMSE/total-variation/Wasserstein "
            "skill was "
            f"{fmt(100.0 * values['benchmark_nominal_rmse_skill_vs_uniform'])}\\%/"
            f"{fmt(100.0 * values['benchmark_nominal_tv_skill_vs_uniform'])}\\%/"
            f"{fmt(100.0 * values['benchmark_nominal_wasserstein_skill_vs_uniform'])}\\%. "
            "Source-paper DEM normalized RMSE/total variation/Wasserstein distance was "
            f"{fmt(values['benchmark_published_calculation_nrmse'])}, "
            f"{fmt(values['benchmark_published_calculation_tv'])} and "
            f"{fmt(values['benchmark_published_calculation_wasserstein_mm'])} mm. "
            "Present/experimental/source-DEM mean radii were "
            f"{fmt(values['benchmark_nominal_mean_radius_mm'])}/"
            f"{fmt(values['benchmark_experimental_mean_radius_mm'])}/"
            f"{fmt(values['benchmark_published_calculation_mean_radius_mm'])} mm. "
            "Residual shape bias is retained; correlation alone is not validation. "
            f"Separately, the present calculation's absolute crossing fraction, normalized by its realized inserted count, "
            f"was {fmt(values['benchmark_nominal_crossing_fraction'])}. The source figure does not report a terminal "
            "collection fraction, so it cannot validate this absolute passage quantity. "
            f"After {fmt(values['benchmark_post_feed_observation_time_s'])} s of post-feed observation, "
            f"the latest 0.1 s contained {fmt(values['benchmark_terminal_recent_crossing_fraction'])} "
            f"of the supplied population. {benchmark_terminal_text} "
            + (
                "Radial-shape agreement is not used to infer collection completeness or source-count convergence. "
                if benchmark_is_bounded
                else (
                    f"The maximum reduced-count profile RMSE normalized by the "
                    f"{benchmark_nominal_count:,}-particle reference range was "
                    f"{fmt(values['benchmark_sample_convergence_nrmse'])}. "
                )
            )
            + f"The matched "
            f"{benchmark_matched_count:,}-particle {counterpart_bed_mode}-bed profile quantifies bed-treatment "
            "sensitivity without replacing the selected source-count comparison. "
            "Every admitted crossing was linearly interpolated between saved states bracketing the collection plane; "
            "no first-observation fallback event entered the comparison profile."
            )
        ),
        "@@INSERT_KIKUCHI_BENCHMARK_CONCLUSION@@": (
            f"The Kikuchi comparison used the selected "
            f"{benchmark_nominal_count:,}-particle {source_bed_mode}-bed "
            "collection-conditional profile. Range-normalized RMSE and correlation were "
            f"{fmt(values['benchmark_nominal_range_normalized_rmse'])} and "
            f"{fmt(values['benchmark_nominal_correlation'])}. "
            + (
                "The profile met the predeclared agreement bounds. "
                if benchmark_profile_status == "stable_shape_agreement"
                else (
                    "The profile did not meet the predeclared experimental-agreement bounds. "
                    if benchmark_profile_status == "stable_bounded_disagreement"
                    else "The comparison remained inconclusive at the observation cap. "
                )
            )
            + "It tests gravity/contact-driven radial dispersion after collection, "
            "not absolute passage, gas-swept $\\mathit{BTC}$ or two-way coupling."
        ),
        "@@INSERT_KIKUCHI_FIGURE_CAPTION@@": (
            "Corrected gravity-fed packed-bed comparison: (a) collection-conditional "
            "radial profile against the digitized experiment and published DEM result; "
            "(b) cumulative radial distributions; (c) temporal profile-stability test; "
            "and (d) present-run cumulative crossing history."
            if benchmark_corrected
            else (
            "Gravity-fed packed-bed finite-window comparison: (a) radial collection "
            "profile against the digitized experiment and published DEM result; (b) "
            "radial cumulative distributions of collected particles; (c) matched "
            "frozen- and dynamic-bed profiles; and (d) cumulative collection relative "
            "to feed completion."
            if benchmark_is_bounded
            else (
                "Gravity-fed packed-bed dispersion comparison: (a) radial collection "
                "profile against the digitized experiment and published DEM result; "
                "(b) source-count convergence; (c) matched frozen- and dynamic-bed "
                "profiles; and (d) cumulative collection relative to feed completion."
            )
            )
        ),
        "@@INSERT_FINITE_RE_PAIRED_SENSITIVITY_RESULTS@@": (
            (
                identity_sensitivity_sentence("finite_re")
                + landmark_sensitivity_sentence(
                    "finite_re", "Schiller--Naumann", "axial Stokes"
                )
            ).lstrip()
        ),
        "@@INSERT_FULL_VECTOR_STOKES_PAIRED_SENSITIVITY_RESULTS@@": (
            (
                identity_sensitivity_sentence("vector_stokes")
                + landmark_sensitivity_sentence(
                    "vector_stokes", "full-vector Stokes", "axial-component Stokes"
                )
            ).lstrip()
        ),
        "@@INSERT_DYNAMIC_BED_PAIRED_SENSITIVITY_RESULTS@@": (
            "The largest case-level RMS, 95th-percentile and individual "
            "bed-particle displacements in the dynamic branch were "
            f"{fmt(values['dynamic_bed_max_rms_displacement_over_dp'])}$d_p$, "
            f"{fmt(values['dynamic_bed_max_q95_displacement_over_dp'])}$d_p$ and "
            f"{fmt(values['dynamic_bed_max_displacement_over_dp'])}$d_p$, respectively. "
            "The largest absolute bed-centre shift and directional RMS "
            "displacement were "
            f"{fmt(values['dynamic_bed_max_abs_center_of_mass_shift_over_dp'])}$d_p$ "
            f"and {fmt(values['dynamic_bed_max_component_rms_displacement_over_dp'])}$d_p$. "
            "This separates bulk drift from localized bed rearrangement."
            + identity_sensitivity_sentence("dynamic_bed")
            + landmark_sensitivity_sentence(
                "dynamic_bed", "the dynamic bed", "the frozen bed"
            )
        ),
        "@@INSERT_MODEL_FORM_SENSITIVITY_TABLE@@": (
            "Tables~\\ref{tab:model-form-sensitivity} and "
            "\\ref{tab:pairwise-model-form-interactions} report the paired "
            "replacements and the nine two-factor contrasts.\n\n"
            "\\begin{table*}[!htbp]\n"
            "\\centering\n"
            "\\caption{Paired tests of three controlled model simplifications against the predeclared bounds $|\\Delta\\mathit{BTC}|\\leq0.05$ and $|\\Delta\\mathrm{RMST}|/\\mathrm{RMST}\\leq0.15$.}\n"
            "\\label{tab:model-form-sensitivity}\n"
            "\\begin{tabular}{L{0.32\\textwidth}L{0.16\\textwidth}L{0.24\\textwidth}L{0.14\\textwidth}}\n"
            "\\toprule\n"
            "Paired replacement & Max. $|\\Delta\\mathit{BTC}|$ & Max. relative RMST change & Result \\\\\n"
            "\\midrule\n"
            f"Schiller--Naumann for axial Stokes & {fmt(values['finite_re_max_abs_delta_btc'])} & {fmt(values['finite_re_max_abs_relative_rmst'])} & {sensitivity_outcome('finite_re')} \\\\\n"
            f"Full-vector for axial Stokes & {fmt(values['vector_stokes_max_abs_delta_btc'])} & {fmt(values['vector_stokes_max_abs_relative_rmst'])} & {sensitivity_outcome('vector_stokes')} \\\\\n"
            f"Dynamic for frozen bed & {fmt(values['dynamic_bed_max_abs_delta_btc'])} & {fmt(values['dynamic_bed_max_abs_relative_rmst'])} & {sensitivity_outcome('dynamic_bed')} \\\\\n"
            "\\bottomrule\n"
            "\\end{tabular}\n"
            "\\end{table*}"
        ),
        "@@INSERT_PAIRWISE_MODEL_FORM_INTERACTIONS@@": (
            "\\input{main_pairwise_model_form_interactions.tex}"
        ),
        "@@INSERT_MODEL_FORM_ROUTE_INTERPRETATION@@": model_form_route_paragraph(),
        "@@INSERT_MODEL_FORM_SENSITIVITY_CONCLUSION@@": (
            "Finite-$Re_f$, full-vector-drag and dynamic-bed replacements gave maximum "
            "absolute $\\mathit{BTC}$ changes of "
            f"{fmt(values['finite_re_max_abs_delta_btc'])}, "
            f"{fmt(values['vector_stokes_max_abs_delta_btc'])} and "
            f"{fmt(values['dynamic_bed_max_abs_delta_btc'])}, with relative RMST changes of "
            f"{fmt(values['finite_re_max_abs_relative_rmst'])}, "
            f"{fmt(values['vector_stokes_max_abs_relative_rmst'])} and "
            f"{fmt(values['dynamic_bed_max_abs_relative_rmst'])}. "
            + model_form_route_paragraph().replace(
                " Particle-ID overlap was retained as a trajectory-level "
                "sensitivity measure.",
                "",
            )
        ),
        "@@INSERT_HIGH_LOADING_TOPOLOGY_CONCLUSION@@": (
            "The high-loading numerical-CT topology comparison followed the predeclared "
            "25--50~\\si{\\micro m} resolution and nine-phase grid-origin stability checks. "
            + topology_result_sentence
        ),
        "@@INSERT_HIGH_LOADING_POSTFEED_MECHANISM_CONCLUSION@@": (
            "\\input{main_high_loading_postfeed_mechanism_conclusion.tex}"
        ),
        "@@INSERT_FIVE_CASE_LOADING_BRANCH_CONCLUSION@@": (
            "Across five size--loading cases, within-size changes in in-bed fraction, "
            "maximum local porosity loss, connected-void loss and porosity-only resistance spanned "
            f"{fmt(loading_change_ranges['in_bed_centre_fraction_of_inserted'][0])}--"
            f"{fmt(loading_change_ranges['in_bed_centre_fraction_of_inserted'][1])}, "
            f"{fmt(loading_change_ranges['max_local_porosity_loss'][0])}--"
            f"{fmt(loading_change_ranges['max_local_porosity_loss'][1])}, "
            f"{fmt(loading_change_ranges['connectivity_loss'][0])}--"
            f"{fmt(loading_change_ranges['connectivity_loss'][1])} and "
            f"{fmt(loading_change_ranges['kozeny_carman_viscous_resistance_increase'][0])}--"
            f"{fmt(loading_change_ranges['kozeny_carman_viscous_resistance_increase'][1])}, "
            "respectively; the two size sequences are not replicated population slopes. "
            + k5_direction_summary["conclusion"]
        ),
        "@@INSERT_AUDITED_FIRST_PASSAGE_AND_TRAJECTORY_CONCLUSION@@": (
            f"RMST was {fmt(fp['rmst_min_s'])}--{fmt(fp['rmst_max_s'])} s; "
            f"{int(contrasts['runs_with_both_outcomes'])} runs had both outcomes. "
            "Later-crossed particles showed higher matched-age axial efficiency in "
            f"{int(landmark_efficiency['positive'])} runs "
            f"($\\delta={fmt(landmark_effect_metrics['landmark_axial_transport_efficiency_vs_unobstructed_stokes']['median_cliffs_delta'])}$), "
            f"less backtracking in {int(landmark_backtracking['negative'])} and tortuosity in "
            f"{int(landmark_tortuosity['negative'])} "
            f"($\\delta={fmt(landmark_effect_metrics['landmark_sampled_backtracking_fraction']['median_cliffs_delta'])}/"
            f"{fmt(landmark_effect_metrics['landmark_sampled_tortuosity']['median_cliffs_delta'])}$). "
            "This supports leading-tail selection without forcing one mechanism when "
            "case-level directions are mixed."
        ),
    }
    if compact:
        # The long evidence component retains every diagnostic value.  The
        # submission component keeps the discriminating comparisons and their
        # interpretation bounds, while detailed per-case values remain in the
        # tables, figures and reproducibility package.
        replacements["@@INSERT_COMMON_AGE_LANDMARK_MECHANISM_COMPARISON@@"] = (
            "At matched ages of "
            f"\\SI{{{fmt(actual_age_ms[0.001], 3)}}}{{ms}}, "
            f"\\SI{{{fmt(actual_age_ms[0.0025], 3)}}}{{ms}} and "
            f"\\SI{{{fmt(actual_age_ms[0.005], 3)}}}{{ms}}, the five-feature score "
            "gave median within-run AUC values of "
            f"{float(pathway_score_rows[0.001]['median_auc']):.3f}, "
            f"{float(pathway_score_rows[0.0025]['median_auc']):.3f} and "
            f"{float(pathway_score_rows[0.005]['median_auc']):.3f}. Leave-one-feature-out "
            "scores remained above chance in all 6/6 informative runs at the two later "
            "ages, excluding single-feature dominance without constituting external "
            "prediction. Across the 35 finite-variation runs, median within-run Spearman "
            f"$\\rho$ was {fmt(geometry_coupling_metrics['efficiency_vs_clearance_over_df']['median_spearman_rho'])} "
            "for normalized clearance, "
            f"{fmt(geometry_coupling_metrics['efficiency_vs_backtracking_fraction']['median_spearman_rho'])} "
            "for backtracking and "
            f"{fmt(geometry_coupling_metrics['efficiency_vs_tortuosity']['median_spearman_rho'])} "
            "for tortuosity. These are within-run descriptive contrasts, not causal or "
            "independent-particle tests."
        )
        descriptor_by_name = {
            str(row["model"]): row
            for row in claims["model_ranking_by_case_loocv_rmse"]
        }
        replacements["@@INTERPRET_WHAT_FDW_CAPTURES_AND_WHAT_IT_MISSES@@"] = (
            "The $F_d/W$-only and null-model case-LOOCV RMSE values were "
            f"{fmt(descriptor_by_name['force_ratio_only']['rmse_loocv_btc'])} and "
            f"{fmt(descriptor_by_name['intercept_only']['rmse_loocv_btc'])}; $F_d/W$ was "
            "therefore retained as an organizing coordinate, not a standalone index. "
            f"Across {int(near_fdw['pair_count'])} near-equal-$F_d/W$ pairs, median/maximum "
            f"absolute $\\mathit{{BTC}}$ differences were {fmt(near_fdw['median_absolute_btc_difference'])}/"
            f"{fmt(near_fdw['maximum_absolute_btc_difference'])}, and "
            f"{int(near_fdw['btc_nonzero_state_discordant_pairs'])} pairs disagreed on "
            "whether any crossing occurred."
        )
        replacements["@@INSERT_CONTROLLED_EFFECT_SCALE_COMPARISON@@"] = (
            "Median controlled $\\mathit{BTC}$ spans were "
            f"{fmt(effect_scale['median_velocity_span'])} across velocity and "
            f"{fmt(effect_scale['median_size_span'])} across size, versus "
            f"{fmt(effect_scale['release_realization_range'])} across five releases and "
            f"{fmt(effect_scale['packing_realization_range'])} across three packings. "
            "The complete $5\\times5$ grid assigned "
            f"{fmt(effect_decomposition['size_main_effect_fraction'])}/"
            f"{fmt(effect_decomposition['velocity_main_effect_fraction'])}/"
            f"{fmt(effect_decomposition['nonadditive_remainder_fraction'])} of the "
            "descriptive sum of squares to size, velocity and the nonadditive remainder; "
            "one realization per cell precludes inferential variance attribution."
        )
        replacements[
            "@@INSERT_OBSERVATION_WINDOW_AND_0P5_1_2_PERCENT_REPORTING_LEVEL_STATISTICS@@"
        ] = (
            replicate_sentence("observation windows", sensitivity["observation_window"])
            + f" Across {int(criteria['release_realizations'])} releases, 0.5\\%, 1\\%, "
            f"and 2\\% $\\mathit{{BTC}}$ were reached in "
            f"{int(reached['first_btc_0p005_s'])}, {int(reached['first_btc_0p01_s'])} "
            f"and {int(reached['first_btc_0p02_s'])} cases. Attainment was saved-frame "
            "bracketed and duration dependent, not a physical threshold."
        )
        replacements["@@INSERT_LOADING_ENTRY_SATURATION_COMPARISON@@"] = (
            "For the $d_f/d_p=0.20$ pair, a "
            f"{fmt(loading_entry['supplied_count_ratio'], 3)}-fold supply increase raised "
            "the in-bed count only "
            f"{fmt(loading_entry['current_in_bed_count_high_to_low'], 3)}-fold, while its "
            "batch fraction fell from "
            f"{fmt(100.0 * loading_entry['current_in_bed_fraction_low'], 3)}\\% to "
            f"{fmt(100.0 * loading_entry['current_in_bed_fraction_high'], 3)}\\%. "
            "Upstream fractions were "
            f"{fmt(100.0 * loading_entry['current_upstream_fraction_low'], 3)}\\% and "
            f"{fmt(100.0 * loading_entry['current_upstream_fraction_high'], 3)}\\%, and "
            f"$x_{{90}}$ was {fmt(1000.0 * loading_entry['in_bed_x90_low_m'], 3)}/"
            f"{fmt(1000.0 * loading_entry['in_bed_x90_high_m'], 3)} mm. Supply therefore "
            "increased entrance occupancy sublinearly without comparable penetration, "
            "indicating upstream accumulation rather than bed-wide blockage."
        )
        replacements["@@INSERT_STAGEWISE_PENETRATION_SELECTION@@"] = (
            "The larger-to-smaller fraction ratio fell from "
            f"{fmt(stagewise['pair_comparison']['larger_to_smaller_stage_fraction_ratio']['static route nominally passable'])} for nominal "
            f"static access to {fmt(stagewise['pair_comparison']['larger_to_smaller_stage_fraction_ratio']['entered packed section'])} at "
            f"entry, {fmt(stagewise['pair_comparison']['larger_to_smaller_stage_fraction_ratio']['maximum depth >= 1 dp'])} at $1d_p$ and "
            f"{fmt(stagewise['pair_comparison']['larger_to_smaller_stage_fraction_ratio']['maximum depth >= 2 dp'])} at $2d_p$. For larger "
            "particles, passable and non-passable nearest-route labels gave entry "
            "probabilities of "
            f"{fmt(100.0 * large_transitions['passable static route -> entry']['conditional_probability'], 3)}\\% and "
            f"{fmt(100.0 * large_transitions['non-passable static route -> entry']['conditional_probability'], 3)}\\% "
            f"($\\mathrm{{MCC}}={fmt(large_route_association['matthews_correlation'], 3)}$). "
            "Size selection therefore accumulated during entry and post-entry "
            "penetration rather than at a binary throat cutoff."
        )
        replacements["@@INSERT_EXACT_EQUAL_VOLUME_SIZE_CONTROL@@"] = (
            "At exactly matched supplied fine-solid volume, the "
            f"$d_f/d_p={fmt(equal_small['df_over_dp'])}$ and "
            f"$d_f/d_p={fmt(equal_large['df_over_dp'])}$ cases used "
            f"{int(equal_small['supplied_count']):,} and "
            f"{int(equal_large['supplied_count']):,} particles. Across three independent "
            "beds, larger-to-smaller ratios were "
            f"{fmt(independent_metrics['larger_to_smaller_static_route_fraction_ratio']['minimum'], 4)}--"
            f"{fmt(independent_metrics['larger_to_smaller_static_route_fraction_ratio']['maximum'], 4)} "
            "for static access and "
            f"{fmt(independent_metrics['larger_to_smaller_entry_fraction_ratio']['minimum'], 4)}--"
            f"{fmt(independent_metrics['larger_to_smaller_entry_fraction_ratio']['maximum'], 4)} "
            "for entry. At $0.5d_p$, static access, inlet utilization and post-entry "
            "penetration contributed "
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_static_route']['minimum'], 3)}--"
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_static_route']['maximum'], 3)}\\%, "
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_route_to_entry']['minimum'], 3)}--"
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_route_to_entry']['maximum'], 3)}\\% and "
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_post_entry']['minimum'], 3)}--"
            f"{fmt(100.0 * independent_metrics['fraction_half_dp_log_discrimination_post_entry']['maximum'], 3)}\\%, "
            "respectively. The larger-particle count was "
            f"{int(independent_metrics['larger_half_dp_count']['minimum'])}--"
            f"{int(independent_metrics['larger_half_dp_count']['maximum'])} per bed; the "
            "$1d_p$ result was retained only as a sparse tail. A b401 static-geometry "
            "classifier transferred without refitting gave held-out ROC AUC "
            f"{fmt(transfer_auc[0], 4)}--{fmt(transfer_auc[2], 4)} and nonpositive "
            f"Brier skill ({fmt(transfer_brier_skill[0], 4)}--"
            f"{fmt(transfer_brier_skill[2], 4)}). Moreover, "
            f"{fmt(100.0 * cross_delay[0], 3)}--{fmt(100.0 * cross_delay[2], 3)}\\% "
            "of contact-free reference arrivals still did not enter, and "
            f"{fmt(100.0 * cross_return[0], 3)}--{fmt(100.0 * cross_return[2], 3)}\\% "
            "of entrants returned upstream. Serial dynamic selection therefore persisted "
            "across packings; ranges are descriptive, not population confidence limits."
        )
    return replacements


def populate(template: Path, replacements: dict[str, str], out: Path) -> None:
    """Replace every declared token exactly once and reject unresolved tokens."""
    text = template.read_text(encoding="utf-8")
    for token, paragraph in replacements.items():
        count = text.count(token)
        if count not in (0, 1):
            raise ValueError(f"Expected at most one occurrence of {token}, found {count}")
        if count == 1:
            text = text.replace(token, paragraph)
    if "@@" in text:
        raise ValueError(f"Unresolved audited placeholder in {template}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def load_r_terminal_validations(
    p4_path: Path, k5_path: Path, k5_summary_path: Path
) -> dict[str, dict[str, Any]]:
    """Require independent terminal R checks and the same K5 outcome as Python."""
    k5_summary_path = Path(k5_summary_path).resolve()
    if not k5_summary_path.is_file() or k5_summary_path.stat().st_size == 0:
        raise ValueError("K5 terminal summary is missing")
    k5_summary = json.loads(k5_summary_path.read_text(encoding="utf-8"))
    k5_classification = str(
        k5_summary.get("equal_count_direction", {}).get("classification", "")
    )
    if not (
        k5_summary.get("status")
        == "complete_loading_branch_geometry_transport_interplay"
        and int(k5_summary.get("completed_case_count", 0)) == 5
        and k5_summary.get("loading_branch_design_complete") is True
        and k5_classification in K5_EQUAL_COUNT_CLASSIFICATIONS
    ):
        raise ValueError("K5 terminal summary is incomplete")
    specifications = {
        "P4": {
            "path": p4_path,
            "status": "complete_terminal_p4_r_validation",
            "count_field": "check_count",
            "minimum_count": 11,
            "pass_field": "all_checks_passed",
        },
        "K5": {
            "path": k5_path,
            "status": "complete_terminal_k5_r_validation",
            "count_field": "loading_shape_check_count",
            "minimum_count": 10,
            "pass_field": "all_loading_shape_checks_passed",
        },
    }
    result: dict[str, dict[str, Any]] = {}
    for label, specification in specifications.items():
        path = Path(specification["path"]).resolve()
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"{label} terminal R validation is missing")
        record = json.loads(path.read_text(encoding="utf-8"))
        count_field = str(specification["count_field"])
        valid = bool(
            isinstance(record, dict)
            and record.get("backend") == "R_only"
            and record.get("terminal_mode") is True
            and record.get("status") == specification["status"]
            and record.get(str(specification["pass_field"])) is True
            and int(record.get(count_field, 0)) >= int(specification["minimum_count"])
        )
        if label == "K5":
            valid = bool(
                valid
                and record.get("equal_count_direction_passed") is True
                and str(
                    record.get("equal_count_direction", {}).get(
                        "classification", ""
                    )
                )
                == k5_classification
            )
        if not valid:
            raise ValueError(f"{label} terminal R validation is incomplete")
        result[label] = {
            "path": str(path),
            "sha256": sha256(path),
            "status": str(record["status"]),
            "check_count": int(record[count_field]),
        }
        if label == "K5":
            result[label].update(
                {
                    "summary_path": str(k5_summary_path),
                    "summary_sha256": sha256(k5_summary_path),
                    "equal_count_direction_classification": k5_classification,
                }
            )
    return result


def load_r_parameter_scan_validation(path: Path) -> dict[str, Any]:
    """Require the independent R check of the complete 5 x 5 baseline scan."""
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("Baseline parameter-scan R validation is missing")
    record = json.loads(path.read_text(encoding="utf-8"))
    valid = bool(
        isinstance(record, dict)
        and record.get("backend") == "R_only"
        and record.get("terminal_mode") is True
        and record.get("status")
        == "complete_baseline_parameter_scan_r_validation"
        and int(record.get("case_count", 0)) == 25
        and int(record.get("check_count", 0)) >= 18
        and record.get("all_checks_passed") is True
    )
    if not valid:
        raise ValueError("Baseline parameter-scan R validation is incomplete")
    return {
        "path": str(path),
        "sha256": sha256(path),
        "status": str(record["status"]),
        "case_count": int(record["case_count"]),
        "check_count": int(record["check_count"]),
    }


def load_r_completed_benchmark_validation(
    path: Path,
    provenance: dict[str, Any],
    prose_path: Path,
) -> dict[str, Any]:
    """Require R-recomputed benchmark values in both provenance and prose."""
    path = Path(path).resolve()
    prose_path = Path(prose_path).resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("Completed benchmark R validation is missing")
    record = json.loads(path.read_text(encoding="utf-8"))
    orifice = record.get("recomputed", {}).get("single_orifice", {})
    packed = record.get("recomputed", {}).get("packed_bed_dispersion", {})
    values = provenance.get("values", {})
    numeric_matches = (
        math.isclose(
            float(values.get("benchmark_nominal_range_normalized_rmse", math.nan)),
            float(packed.get("range_normalized_rmse", math.nan)),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        and math.isclose(
            float(values.get("benchmark_nominal_correlation", math.nan)),
            float(packed.get("correlation", math.nan)),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
    )
    if not (
        record.get("status") == "complete_benchmarks_r_validation"
        and record.get("backend") == "R_only"
        and record.get("terminal_mode") is True
        and int(record.get("check_count", 0)) >= 27
        and record.get("all_checks_passed") is True
        and numeric_matches
    ):
        raise ValueError(
            "Completed benchmark prose differs from the independent R recomputation"
        )
    normalized = " ".join(prose_path.read_text(encoding="utf-8").split())
    expected_tokens = [
        "Siahaan",
        "Kikuchi",
        f"{float(orifice['predicted_mean_s']):.4f}",
        f"{float(orifice['observed_mean_s']):.4f}",
        f"{abs(float(orifice['bias_s'])):.4f}",
        f"{float(orifice['mae_s']):.4f}",
        f"{float(orifice['rmse_s']):.4f}",
        f"{float(orifice['pearson_r']):.3f}",
    ]
    if "@@INSERT_KIKUCHI" not in normalized:
        expected_tokens.extend(
            [
                f"{float(packed['correlation']):.4f}",
                f"{float(packed['range_normalized_rmse']):.4f}",
            ]
        )
    missing = [token for token in expected_tokens if token not in normalized]
    if missing:
        raise ValueError(
            "Completed benchmark prose lacks R-recomputed values: "
            + ", ".join(missing)
        )
    return {
        "path": str(path),
        "sha256": sha256(path),
        "status": str(record["status"]),
        "check_count": int(record["check_count"]),
        "prose_path": str(prose_path),
        "prose_sha256": sha256(prose_path),
    }


def load_r_completed_mechanism_validation(
    path: Path,
    terminal_pair_path: Path,
    provenance: dict[str, Any],
    inputs: dict[str, Path],
    prose_paths: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Require K1--K4 source values and generated prose to agree with R."""
    path = Path(path).resolve()
    terminal_pair_path = Path(terminal_pair_path).resolve()
    if not path.is_file() or not terminal_pair_path.is_file():
        raise ValueError("Completed mechanism R validation or K4 source is missing")
    record = json.loads(path.read_text(encoding="utf-8"))
    terminal = json.loads(terminal_pair_path.read_text(encoding="utf-8"))
    stagewise = json.loads(inputs["stagewise_penetration"].read_text(encoding="utf-8"))
    static = json.loads(inputs["static_geometry_transfer"].read_text(encoding="utf-8"))
    ct = json.loads(inputs["equal_volume_independent_ct"].read_text(encoding="utf-8"))
    recomputed = record.get("recomputed", {})
    values = provenance.get("values", {})

    stage_ratios = [
        float(value)
        for value in stagewise["pair_comparison"][
            "larger_to_smaller_stage_fraction_ratio"
        ].values()
        if value is not None
    ]
    r_stage_ratios = [float(value) for value in recomputed.get("k1_finite_stage_ratio", [])]
    r_auc = sorted(
        float(value)
        for value in recomputed.get("k2_combined_static_geometry_held_out_auc", [])
    )
    ct_means = {
        name: float(summary["mean"])
        for name, summary in ct["paired_ratio_statistics"].items()
    }
    r_ct_means = {
        name: float(value)
        for name, value in recomputed.get("k3_paired_ratio_means", {}).items()
    }
    ct_value_keys = {
        "small_to_large_in_bed_supplied_volume_fraction_ratio": "equal_volume_ct_in_bed_ratio_mean",
        "small_to_large_connectivity_loss_ratio": "equal_volume_ct_connectivity_ratio_mean",
        "small_to_large_kozeny_carman_resistance_increase_ratio": "equal_volume_ct_resistance_ratio_mean",
        "small_to_large_porosity_loss_x90_m_ratio": "equal_volume_ct_x90_ratio_mean",
    }
    r_survival = recomputed.get("k4_survival", [])
    r_pathways = recomputed.get("k4_pathway_ratios", [])
    project_root = path.parents[3]
    input_records = record.get("input_sha256", {})
    source_hashes_match = bool(
        set(input_records) == set(MECHANISM_R_SOURCE_PATHS)
        and all(
            isinstance(input_records[name], dict)
            and input_records[name].get("path") == relative
            and (source_path := project_root / relative).is_file()
            and int(input_records[name].get("bytes", -1))
            == source_path.stat().st_size
            and input_records[name].get("sha256") == sha256(source_path)
            for name, relative in MECHANISM_R_SOURCE_PATHS.items()
        )
    )

    valid = bool(
        record.get("status") == "complete_mechanisms_r_validation"
        and record.get("backend") == "R_only"
        and record.get("terminal_mode") is True
        and record.get("mechanism_ids") == ["K1", "K2", "K3", "K4"]
        and int(record.get("check_count", 0)) >= 25
        and record.get("all_checks_passed") is True
        and source_hashes_match
        and len(stage_ratios) == len(r_stage_ratios) == 7
        and np.allclose(stage_ratios, r_stage_ratios, atol=1.0e-12, rtol=0.0)
        and len(r_auc) == 2
        and np.isclose(min(r_auc), float(static["combined_static_geometry_held_out_auc_min"]), atol=1.0e-12, rtol=0.0)
        and np.isclose(max(r_auc), float(static["combined_static_geometry_held_out_auc_max"]), atol=1.0e-12, rtol=0.0)
        and np.isclose(float(values.get("static_geometry_transfer_auc_min", np.nan)), min(r_auc), atol=1.0e-12, rtol=0.0)
        and np.isclose(float(values.get("static_geometry_transfer_auc_max", np.nan)), max(r_auc), atol=1.0e-12, rtol=0.0)
        and ct_means.keys() == r_ct_means.keys()
        and all(
            np.isclose(ct_means[name], r_ct_means[name], atol=1.0e-12, rtol=0.0)
            and np.isclose(float(values.get(ct_value_keys[name], np.nan)), r_ct_means[name], atol=1.0e-12, rtol=0.0)
            for name in ct_means
        )
        and len(r_survival) == len(terminal["stage_survival"]) == 10
        and len(r_pathways) == len(terminal["deep_pathway_metrics"]) == 8
        and all(
            str(left["case"]) == str(right["case"])
            and np.isclose(float(left["threshold_m"]), float(right["threshold_m"]), atol=1.0e-12, rtol=0.0)
            and int(left["particle_count_at_or_beyond"]) == int(right["particle_count_at_or_beyond"])
            and np.isclose(float(left["cumulative_fraction"]), float(right["cumulative_fraction"]), atol=1.0e-12, rtol=0.0)
            and np.isclose(float(left["conditional_fraction_from_previous_stage"]), float(right["conditional_fraction_from_previous_stage"]), atol=1.0e-12, rtol=0.0)
            for left, right in zip(terminal["stage_survival"], r_survival)
        )
        and all(
            str(left["case"]) == str(right["case"])
            and str(left["metric"]) == str(right["metric"])
            and int(left["deep_particle_count"]) == int(right["deep_particle_count"])
            and int(left["shallow_particle_count"]) == int(right["shallow_particle_count"])
            and np.isclose(float(left["deep_to_shallow_median_ratio"]), float(right["deep_to_shallow_median_ratio"]), atol=1.0e-12, rtol=0.0)
            for left, right in zip(terminal["deep_pathway_metrics"], r_pathways)
        )
    )
    if not valid:
        raise ValueError(
            "Completed K1--K4 prose values differ from the independent R recomputation"
        )

    if prose_paths:
        normalized = " ".join(
            " ".join(Path(prose).read_text(encoding="utf-8").split())
            for prose in prose_paths
        )
        ratios = stagewise["pair_comparison"]["larger_to_smaller_stage_fraction_ratio"]
        expected = [
            fmt(ratios["static route nominally passable"]),
            fmt(ratios["entered packed section"]),
            fmt(ratios["maximum depth >= 1 dp"]),
            fmt(ratios["maximum depth >= 2 dp"]),
            "zero-\\BTC{} terminal cases",
            "11.48\\%",
        ]
        missing = [token for token in expected if token not in normalized]
        if missing:
            raise ValueError(
                "Completed mechanism prose lacks R-recomputed values: "
                + ", ".join(missing)
            )
    return {
        "path": str(path),
        "sha256": sha256(path),
        "status": str(record["status"]),
        "check_count": int(record["check_count"]),
        "terminal_pair": {
            "path": str(terminal_pair_path),
            "sha256": sha256(terminal_pair_path),
        },
    }


def load_pairwise_abstract_result(
    summary_path: Path, completion_path: Path
) -> tuple[str, dict[str, Any]]:
    """Render the abstract interaction result from completed hash-bound evidence."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    expected_sha = completion.get("artifacts", {}).get(summary_path.name)
    required_fields = (
        "maximum_absolute_btc_interaction_particle_count",
        "interactions_exceeding_one_particle_btc_resolution",
        "rmst_interactions_with_resolved_direction",
    )
    valid = bool(
        completion.get("status") == "complete"
        and expected_sha == sha256(summary_path)
        and summary.get("status") == "complete_pairwise_model_form_interactions"
        and int(summary.get("condition_count", -1)) == 3
        and int(summary.get("model_count_per_condition", -1)) == 7
        and int(summary.get("pairwise_contrast_count", -1)) == 9
        and all(field in summary for field in required_fields)
        and "not a population-level statistical interaction test"
        in str(summary.get("scope", ""))
        and "not estimated" in str(summary.get("three_factor_scope", ""))
    )
    if not valid:
        raise ValueError("Pairwise abstract result is not bound to complete evidence")
    maximum_events = int(
        summary["maximum_absolute_btc_interaction_particle_count"]
    )
    above_resolution = int(
        summary["interactions_exceeding_one_particle_btc_resolution"]
    )
    resolved_rmst = int(summary["rmst_interactions_with_resolved_direction"])
    if (
        maximum_events < 0
        or not 0 <= above_resolution <= 9
        or not 0 <= resolved_rmst <= 9
    ):
        raise ValueError("Pairwise abstract result has invalid counts")
    sentence = (
        "nine two-factor contrasts had a maximum "
        f"{maximum_events}-event interaction; {above_resolution} exceeded "
        f"one-event resolution and {resolved_rmst} RMST intervals excluded zero, "
        "without population or three-factor inference"
    )
    return sentence, summary


def load_r_pairwise_validation(
    path: Path, summary_path: Path
) -> dict[str, Any]:
    """Require M2 headline values and 21 particle tables to agree with R."""
    path = Path(path).resolve()
    summary_path = Path(summary_path).resolve()
    if not path.is_file() or not summary_path.is_file():
        raise ValueError("M2 R validation or pairwise summary is missing")
    record = json.loads(path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    project_root = path.parents[3]
    inputs = record.get("input_sha256", {})
    primary_names = {
        "metrics",
        "interactions",
        "condition_robustness",
        "summary",
    }
    first_passage = inputs.get("first_passage", {}) if isinstance(inputs, dict) else {}
    flat_records = {
        name: inputs.get(name) for name in primary_names
    } if isinstance(inputs, dict) else {}
    if isinstance(first_passage, dict):
        flat_records.update(
            {f"first_passage::{name}": value for name, value in first_passage.items()}
        )
    source_hashes_match = bool(
        isinstance(inputs, dict)
        and set(inputs) == primary_names | {"first_passage"}
        and isinstance(first_passage, dict)
        and len(first_passage) == 21
        and isinstance(inputs.get("summary"), dict)
        and inputs["summary"].get("path")
        == summary_path.relative_to(project_root).as_posix()
        and all(
            isinstance(value, dict)
            and isinstance(value.get("path"), str)
            and (source_path := project_root / value["path"]).is_file()
            and source_path.stat().st_size == int(value.get("bytes", -1))
            and value.get("sha256") == sha256(source_path)
            for value in flat_records.values()
        )
    )
    headline = record.get("recomputed", {}).get("headline", {})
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
    headlines_match = all(
        name in headline
        and name in summary
        and math.isclose(
            float(headline[name]),
            float(summary[name]),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        for name in fields
    )
    valid = bool(
        record.get("status") == "complete_pairwise_model_form_r_validation"
        and record.get("backend") == "R_only"
        and record.get("terminal_mode") is True
        and record.get("mechanism_id") == "M2"
        and int(record.get("check_count", 0)) >= 17
        and record.get("all_checks_passed") is True
        and source_hashes_match
        and headlines_match
    )
    if not valid:
        raise ValueError(
            "M2 prose values differ from the independent R recomputation"
        )
    return {
        "path": str(path),
        "sha256": sha256(path),
        "status": str(record["status"]),
        "check_count": int(record["check_count"]),
        "first_passage_source_count": len(first_passage),
        "summary": {"path": str(summary_path), "sha256": sha256(summary_path)},
    }


def populate_audited_abstract(
    template: Path,
    pairwise_sentence: str,
    k5_direction_sentence: str,
    out: Path,
) -> None:
    """Insert the completed pairwise and terminal P4 results into the abstract."""
    text = template.read_text(encoding="utf-8")
    if text.count(PAIRWISE_ABSTRACT_TOKEN) != 1:
        raise ValueError("Abstract lacks its single pairwise result placeholder")
    if text.count(HIGH_LOADING_ABSTRACT_TOKEN) != 1:
        raise ValueError("Abstract lacks its single terminal P4 mechanism placeholder")
    if text.count(K5_DIRECTION_ABSTRACT_TOKEN) != 1:
        raise ValueError("Abstract lacks its single terminal K5 direction placeholder")
    text = text.replace(PAIRWISE_ABSTRACT_TOKEN, pairwise_sentence)
    text = text.replace(K5_DIRECTION_ABSTRACT_TOKEN, k5_direction_sentence)
    text = text.replace(
        HIGH_LOADING_ABSTRACT_TOKEN,
        "\\input{main_high_loading_postfeed_mechanism_abstract.tex}",
    )
    if "@@" in text:
        raise ValueError(f"Unresolved audited placeholder in {template}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse provenance, template, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", required=True)
    parser.add_argument("--abstract-template", required=True)
    parser.add_argument("--results-template", required=True)
    parser.add_argument("--conclusions-template", required=True)
    parser.add_argument("--out-abstract", required=True)
    parser.add_argument("--out-results", required=True)
    parser.add_argument("--out-conclusions", required=True)
    parser.add_argument("--out-provenance", required=True)
    parser.add_argument("--pairwise-summary", required=True)
    parser.add_argument("--pairwise-completion", required=True)
    parser.add_argument("--pairwise-r-validation", required=True)
    parser.add_argument("--p4-r-validation", required=True)
    parser.add_argument("--p4-temporal-completion", required=True)
    parser.add_argument("--p4-kinematics", required=True)
    parser.add_argument("--p4-results-fragment", required=True)
    parser.add_argument("--p4-conclusions-fragment", required=True)
    parser.add_argument("--p4-abstract-fragment", required=True)
    parser.add_argument("--k5-r-validation", required=True)
    parser.add_argument("--baseline-r-validation", required=True)
    parser.add_argument("--benchmark-r-validation", required=True)
    parser.add_argument("--mechanism-r-validation", required=True)
    parser.add_argument("--terminal-zero-pair", required=True)
    parser.add_argument(
        "--evidence-root",
        action="append",
        default=[],
        help="Local synchronized root used to resolve remote provenance paths.",
    )
    return parser.parse_args()


def main() -> int:
    """Generate fully populated audited Results and Conclusions components."""
    args = parse_args()
    provenance, inputs = load_provenance(
        Path(args.provenance).resolve(),
        tuple(Path(root).resolve() for root in args.evidence_root),
    )
    replacements = build_replacements(provenance, inputs, compact=True)
    abstract_template = Path(args.abstract_template).resolve()
    results_template = Path(args.results_template).resolve()
    conclusions_template = Path(args.conclusions_template).resolve()
    template_text = results_template.read_text(encoding="utf-8") + conclusions_template.read_text(encoding="utf-8")
    present = {token for token in EXPECTED_PLACEHOLDERS if token in template_text}
    if present != EXPECTED_PLACEHOLDERS or set(replacements) != EXPECTED_PLACEHOLDERS:
        raise ValueError("Template and audited replacement-token inventories differ")
    out_abstract = Path(args.out_abstract).resolve()
    out_results = Path(args.out_results).resolve()
    out_conclusions = Path(args.out_conclusions).resolve()
    pairwise_summary_path = Path(args.pairwise_summary).resolve()
    pairwise_completion_path = Path(args.pairwise_completion).resolve()
    r_terminal_validations = load_r_terminal_validations(
        Path(args.p4_r_validation),
        Path(args.k5_r_validation),
        inputs["geometry_interplay"],
    )
    p4_terminal_process_evidence = load_p4_terminal_process_evidence(
        Path(args.p4_temporal_completion),
        Path(args.p4_kinematics),
        Path(args.p4_results_fragment),
        Path(args.p4_conclusions_fragment),
        Path(args.p4_abstract_fragment),
    )
    r_parameter_scan_validation = load_r_parameter_scan_validation(
        Path(args.baseline_r_validation)
    )
    r_completed_benchmark_validation = load_r_completed_benchmark_validation(
        Path(args.benchmark_r_validation), provenance, results_template
    )
    pairwise_sentence, _ = load_pairwise_abstract_result(
        pairwise_summary_path, pairwise_completion_path
    )
    r_pairwise_validation = load_r_pairwise_validation(
        Path(args.pairwise_r_validation), pairwise_summary_path
    )
    k5_direction_sentence = k5_direction_summary_sentences(
        str(r_terminal_validations["K5"]["equal_count_direction_classification"])
    )["abstract"]
    populate_audited_abstract(
        abstract_template,
        pairwise_sentence,
        k5_direction_sentence,
        out_abstract,
    )
    populate(results_template, replacements, out_results)
    populate(conclusions_template, replacements, out_conclusions)
    r_completed_mechanism_validation = load_r_completed_mechanism_validation(
        Path(args.mechanism_r_validation),
        Path(args.terminal_zero_pair),
        provenance,
        inputs,
        (out_results, out_conclusions),
    )
    out_provenance = Path(args.out_provenance).resolve()
    out_provenance.parent.mkdir(parents=True, exist_ok=True)
    prose_provenance = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generator": str(Path(__file__).resolve()),
        "upstream_provenance": {
            "path": str(Path(args.provenance).resolve()),
            "sha256": sha256(Path(args.provenance).resolve()),
        },
        "templates": {
            "abstract": {"path": str(abstract_template), "sha256": sha256(abstract_template)},
            "results": {"path": str(results_template), "sha256": sha256(results_template)},
            "conclusions": {"path": str(conclusions_template), "sha256": sha256(conclusions_template)},
        },
        "outputs": {
            "abstract": {"path": str(out_abstract), "sha256": sha256(out_abstract)},
            "results": {"path": str(out_results), "sha256": sha256(out_results)},
            "conclusions": {"path": str(out_conclusions), "sha256": sha256(out_conclusions)},
        },
        "pairwise_interaction_evidence": {
            "summary": {
                "path": str(pairwise_summary_path),
                "sha256": sha256(pairwise_summary_path),
            },
            "completion": {
                "path": str(pairwise_completion_path),
                "sha256": sha256(pairwise_completion_path),
            },
            "abstract_sentence": pairwise_sentence,
        },
        "r_terminal_validation_evidence": r_terminal_validations,
        "p4_terminal_process_evidence": p4_terminal_process_evidence,
        "r_parameter_scan_validation_evidence": r_parameter_scan_validation,
        "r_completed_benchmark_validation_evidence": (
            r_completed_benchmark_validation
        ),
        "r_completed_mechanism_validation_evidence": (
            r_completed_mechanism_validation
        ),
        "r_pairwise_validation_evidence": r_pairwise_validation,
        "replacement_tokens": sorted(replacements),
        "all_prose_components_generated_from_audited_evidence": True,
    }
    out_provenance.write_text(json.dumps(prose_provenance, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
