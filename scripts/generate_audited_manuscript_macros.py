#!/usr/bin/env python3
"""Generate traceable LaTeX result macros from complete audited evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_MODELS = {
    "intercept_only",
    "size_only",
    "velocity_only",
    "force_ratio_only",
    "pore_transit_stokes_only",
    "force_plus_geometry",
    "size_velocity_interaction",
}
MODEL_DISPLAY_NAMES = {
    "intercept_only": "intercept-only null model",
    "size_only": "size-only model",
    "velocity_only": "velocity-only model",
    "force_ratio_only": "force-ratio-only model",
    "pore_transit_stokes_only": "pore-transit Stokes model",
    "force_plus_geometry": "force-plus-geometry model",
    "size_velocity_interaction": "size--velocity interaction model",
}
SENSITIVITY_BTC_LIMIT = 0.05
SENSITIVITY_RMST_LIMIT = 0.15
MODEL_REPLACEMENTS = {
    "finite_re_drag",
    "full_vector_drag",
    "dynamic_bed",
}


def parse_args() -> argparse.Namespace:
    """Parse audited evidence inputs and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--claims", required=True)
    parser.add_argument("--clogging", required=True)
    parser.add_argument("--separation", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--validation-summary", required=True)
    parser.add_argument("--benchmark-convergence", required=True)
    parser.add_argument("--benchmark-terminal-decision", required=True)
    parser.add_argument("--bed-equilibrium", required=True)
    parser.add_argument("--bed-structure", required=True)
    parser.add_argument("--delaunay-metrics", required=True)
    parser.add_argument("--delaunay-accessibility", required=True)
    parser.add_argument("--ct-convergence", required=True)
    parser.add_argument("--finite-re", required=True)
    parser.add_argument("--finite-re-terms", required=True)
    parser.add_argument("--finite-re-landmark", required=True)
    parser.add_argument("--vector-stokes", required=True)
    parser.add_argument("--vector-stokes-terms", required=True)
    parser.add_argument("--vector-stokes-landmark", required=True)
    parser.add_argument("--dynamic-bed", required=True)
    parser.add_argument("--dynamic-bed-motion", required=True)
    parser.add_argument("--dynamic-bed-landmark", required=True)
    parser.add_argument("--common-age-time-sensitivity", required=True)
    parser.add_argument("--common-age-pathway-score", required=True)
    parser.add_argument("--common-age-pathway-score-lofo", required=True)
    parser.add_argument("--wall-geometry-enrichment", required=True)
    parser.add_argument("--wall-void-area-enrichment", required=True)
    parser.add_argument("--wall-void-bed-sensitivity")
    parser.add_argument("--model-form-route", required=True)
    parser.add_argument("--geometry-interplay", required=True)
    parser.add_argument("--entry-dynamics", required=True)
    parser.add_argument("--loading-entry-saturation", required=True)
    parser.add_argument("--bed-proximity", required=True)
    parser.add_argument("--inlet-selection", required=True)
    parser.add_argument("--stagewise-penetration", required=True)
    parser.add_argument("--equal-volume-size-control", required=True)
    parser.add_argument("--equal-volume-independent-beds", required=True)
    parser.add_argument("--equal-volume-independent-ct", required=True)
    parser.add_argument("--equal-volume-ct-resolution", required=True)
    parser.add_argument("--static-geometry-transfer", required=True)
    parser.add_argument("--cross-bed-entry-mechanisms", required=True)
    parser.add_argument("--screening-clogging-pathway", required=True)
    parser.add_argument("--high-loading-topology", required=True)
    parser.add_argument("--formal-gates", required=True)
    parser.add_argument("--out-tex", required=True)
    parser.add_argument("--out-json", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one evidence file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    """Raise a clear error when an evidence table lacks required columns."""
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} lacks columns: {sorted(missing)}")


def finite_values(frame: pd.DataFrame, columns: list[str], label: str) -> np.ndarray:
    """Return numeric values after enforcing finiteness."""
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} contains non-finite values in {columns}")
    return values


def require_exact_particle_id_pairing(frame: pd.DataFrame, label: str) -> None:
    """Require an explicit exact-ID flag and equal SHA-256 values."""
    columns = {
        "particle_id_sets_identical",
        "reference_particle_id_sha256",
        "alternative_particle_id_sha256",
    }
    require_columns(frame, columns, label)
    flags = frame["particle_id_sets_identical"]
    if pd.api.types.is_bool_dtype(flags):
        valid_flags = flags.astype(bool)
    else:
        normalized = flags.astype(str).str.strip().str.lower()
        if not normalized.isin(["true", "false"]).all():
            raise ValueError(f"{label} particle-ID match flags are not boolean")
        valid_flags = normalized.eq("true")
    reference = frame["reference_particle_id_sha256"].astype(str).str.lower()
    alternative = frame["alternative_particle_id_sha256"].astype(str).str.lower()
    hexadecimal = set("0123456789abcdef")
    valid_hashes = reference.map(
        lambda value: len(value) == 64 and set(value).issubset(hexadecimal)
    ) & alternative.map(
        lambda value: len(value) == 64 and set(value).issubset(hexadecimal)
    )
    if not valid_flags.all() or not valid_hashes.all() or not reference.eq(alternative).all():
        raise ValueError(f"{label} does not prove exact particle-ID pairing")


def validate_landmark_summary(
    frame: pd.DataFrame, label: str, prefix: str
) -> dict[str, float | int]:
    """Validate three common-age paired cases and return manuscript ranges."""
    required_metrics = {
        "landmark_net_axial_displacement_m",
        "landmark_sampled_tortuosity",
        "landmark_sampled_backtracking_fraction",
        "landmark_sampled_transverse_to_axial_path",
        "landmark_mean_vx_m_s",
        "landmark_sampled_bed_proximity_fraction",
        "landmark_minimum_sampled_bed_surface_clearance_m",
    }
    required = {
        "df_over_dp",
        "gas_velocity_m_s",
        "metric",
        "landmark_target_age_s",
        "landmark_observed_age_s",
        "paired_particle_count",
        "particle_id_sets_identical",
        "reference_particle_id_sha256",
        "alternative_particle_id_sha256",
        "observed",
        "ci95_lower",
        "ci95_upper",
        "mean_observed",
        "mean_ci95_lower",
        "mean_ci95_upper",
    }
    require_columns(frame, required, label)
    require_exact_particle_id_pairing(frame, label)
    if not (
        len(frame) == 3 * len(required_metrics)
        and set(frame["metric"].astype(str)) == required_metrics
        and frame[["df_over_dp", "gas_velocity_m_s"]].drop_duplicates().shape[0] == 3
        and pd.to_numeric(frame["paired_particle_count"], errors="coerce").eq(3000).all()
    ):
        raise ValueError(f"{label} must contain seven metrics for three 3000-particle pairs")
    numeric = finite_values(
        frame,
        [
            "landmark_target_age_s",
            "landmark_observed_age_s",
            "observed",
            "ci95_lower",
            "ci95_upper",
            "mean_observed",
            "mean_ci95_lower",
            "mean_ci95_upper",
        ],
        label,
    )
    if not (
        np.all(numeric[:, 2] >= numeric[:, 3] - 1.0e-15)
        and np.all(numeric[:, 2] <= numeric[:, 4] + 1.0e-15)
        and np.all(numeric[:, 5] >= numeric[:, 6] - 1.0e-15)
        and np.all(numeric[:, 5] <= numeric[:, 7] + 1.0e-15)
    ):
        raise ValueError(f"{label} point estimates fall outside their paired intervals")

    def range_for(metric: str, column: str, suffix: str) -> dict[str, float]:
        values = pd.to_numeric(
            frame.loc[frame["metric"].eq(metric), column], errors="raise"
        ).to_numpy(dtype=float)
        if len(values) != 3 or not np.isfinite(values).all():
            raise ValueError(f"{label} lacks three finite values for {metric}")
        return {
            f"{prefix}_{suffix}_min": float(np.min(values)),
            f"{prefix}_{suffix}_max": float(np.max(values)),
        }

    return {
        f"{prefix}_landmark_target_age_s": float(np.median(numeric[:, 0])),
        f"{prefix}_landmark_observed_age_s": float(np.median(numeric[:, 1])),
        f"{prefix}_landmark_paired_particle_count": 3000,
        **range_for(
            "landmark_net_axial_displacement_m",
            "observed",
            "landmark_axial_median_difference_m",
        ),
        **range_for(
            "landmark_sampled_backtracking_fraction",
            "mean_observed",
            "landmark_backtracking_mean_difference",
        ),
        **range_for(
            "landmark_sampled_transverse_to_axial_path",
            "observed",
            "landmark_transverse_median_difference",
        ),
        **range_for(
            "landmark_sampled_bed_proximity_fraction",
            "mean_observed",
            "landmark_proximity_mean_difference",
        ),
    }


def latex_text(value: str) -> str:
    """Escape a short identifier for safe LaTeX text output."""
    return value.replace("\\", r"\textbackslash{}").replace("_", r"\_")


def model_display_name(identifier: str) -> str:
    """Return a manuscript-ready label for a predeclared model identifier."""
    try:
        return MODEL_DISPLAY_NAMES[identifier]
    except KeyError as exc:
        raise ValueError(f"Unknown model identifier: {identifier}") from exc


def require_rank_metric_order(
    rows: list[dict[str, object]], metric: str, label: str
) -> list[dict[str, object]]:
    """Return rank-sorted rows after proving the ranked error is nondecreasing."""
    ranked = sorted(rows, key=lambda item: int(item["rank"]))
    values = np.asarray([float(item[metric]) for item in ranked], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} contains non-finite {metric}")
    if np.any(np.diff(values) < -1.0e-15):
        raise ValueError(f"{label} ranks are inconsistent with {metric}")
    return ranked


def validate_fdw_robustness_record(
    robustness: dict[str, object],
    mode_rows: dict[str, tuple[list[dict[str, object]], str]],
) -> str:
    """Recompute and validate the four-mode $F_d/W$ robustness verdict."""
    expected_modes = {
        "case_loocv",
        "held_out_size_level",
        "held_out_velocity_level",
        "independent_bed_transfer",
    }
    if set(mode_rows) != expected_modes:
        raise ValueError("Internal Fd/W mode mapping is incomplete")
    observed_modes = robustness.get("modes", {})
    if not isinstance(observed_modes, dict) or set(observed_modes) != expected_modes:
        raise ValueError("claims lack the four predeclared Fd/W modes")
    limit = float(robustness.get("competitive_excess_rmse_limit", float("nan")))
    if not np.isclose(limit, 0.10):
        raise ValueError("claims changed the predeclared Fd/W competitive limit")
    uniform_winner = True
    competitive = True
    for mode, (rows, metric) in mode_rows.items():
        values = {str(row["model"]): float(row[metric]) for row in rows}
        best = min(values.values())
        force = values["force_ratio_only"]
        tolerance = max(1.0e-12, abs(best) * 1.0e-12)
        force_is_best = force <= best + tolerance
        excess = 0.0 if force_is_best else (force - best) / max(best, 1.0e-12)
        rank = 1 + sum(value < force - tolerance for value in values.values())
        best_models = sorted(
            name for name, value in values.items() if value <= best + tolerance
        )
        observed = observed_modes[mode]
        if not isinstance(observed, dict):
            raise ValueError(f"claims Fd/W mode {mode} is not an object")
        numeric_match = np.isclose(
            [
                float(observed.get("force_ratio_rmse", float("nan"))),
                float(observed.get("best_rmse", float("nan"))),
                float(observed.get("relative_excess_over_best", float("nan"))),
            ],
            [force, best, excess],
            atol=1.0e-12,
            rtol=0.0,
        ).all()
        if not (
            numeric_match
            and int(observed.get("force_ratio_rank", 0)) == rank
            and sorted(str(value) for value in observed.get("best_models", []))
            == best_models
        ):
            raise ValueError(f"claims Fd/W mode {mode} does not close against RMSE")
        uniform_winner = uniform_winner and force_is_best
        competitive = competitive and excess <= limit + 1.0e-12
    expected_verdict = (
        "uniform_winner"
        if uniform_winner
        else "competitive_not_uniform" if competitive else "not_supported_as_robust_index"
    )
    if str(robustness.get("verdict", "")) != expected_verdict:
        raise ValueError("claims Fd/W verdict does not close against four-mode RMSE")
    if robustness.get("uniform_winner_required_for_reliable_index_claim") is not True:
        raise ValueError("claims weakened the reliable-index interpretation rule")
    return expected_verdict


def validate_sensitivity(
    frame: pd.DataFrame,
    label: str,
) -> tuple[float, float, int, float | None, int, float | None]:
    """Validate paired sensitivity and return population and particle-ID changes."""
    required = {
        "delta_event_fraction",
        "relative_rmst_change_lower_endpoint",
        "relative_rmst_change_upper_endpoint",
        "max_abs_relative_rmst_change",
        "predeclared_role",
        "crossing_id_union_count",
        "common_crossing_id_count",
        "crossing_id_jaccard",
        "common_crossing_time_median_absolute_difference_s",
        "paired_particle_count",
        "particle_id_sets_identical",
        "reference_particle_id_sha256",
        "alternative_particle_id_sha256",
    }
    require_columns(frame, required, label)
    if len(frame) != 3 or frame["predeclared_role"].nunique() != 3:
        raise ValueError(f"{label} must contain three distinct predeclared cases")
    if not pd.to_numeric(
        frame["paired_particle_count"], errors="coerce"
    ).eq(3000).all():
        raise ValueError(f"{label} must contain 3000 paired particle IDs per case")
    require_exact_particle_id_pairing(frame, label)
    values = finite_values(
        frame, ["delta_event_fraction", "max_abs_relative_rmst_change"], label
    )
    recomputed_worst = frame[
        ["relative_rmst_change_lower_endpoint", "relative_rmst_change_upper_endpoint"]
    ].abs().max(axis=1)
    if not np.isclose(
        frame["max_abs_relative_rmst_change"].to_numpy(dtype=float),
        recomputed_worst.to_numpy(dtype=float),
        atol=1.0e-12,
        rtol=0.0,
    ).all():
        raise ValueError(f"{label} RMST endpoint maximum does not close")
    max_btc = float(np.max(np.abs(values[:, 0])))
    max_rmst = float(np.max(np.abs(values[:, 1])))
    union = pd.to_numeric(frame["crossing_id_union_count"], errors="coerce")
    common = pd.to_numeric(frame["common_crossing_id_count"], errors="coerce")
    if (
        union.isna().any()
        or common.isna().any()
        or (union < 0).any()
        or (common < 0).any()
        or (common > union).any()
    ):
        raise ValueError(f"{label} particle-ID event counts are invalid")
    informative = union > 0
    jaccard = pd.to_numeric(frame["crossing_id_jaccard"], errors="coerce")
    if informative.any() and (
        jaccard.loc[informative].isna().any()
        or (jaccard.loc[informative] < 0).any()
        or (jaccard.loc[informative] > 1).any()
    ):
        raise ValueError(f"{label} particle-ID Jaccard values are invalid")
    common_time = pd.to_numeric(
        frame["common_crossing_time_median_absolute_difference_s"],
        errors="coerce",
    )
    timed = common > 0
    if timed.any() and (
        common_time.loc[timed].isna().any() or (common_time.loc[timed] < 0).any()
    ):
        raise ValueError(f"{label} common crossing-time differences are invalid")
    return (
        max_btc,
        max_rmst,
        int(informative.sum()),
        None if not informative.any() else float(jaccard.loc[informative].min()),
        int(timed.sum()),
        None if not timed.any() else float(common_time.loc[timed].max()),
    )


def validate_model_form_route(path: Path) -> dict[str, object]:
    """Validate the predeclared model route and derive manuscript descriptions."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("status") != "selected":
        raise ValueError("model-form route is not selected")
    replacements = data.get("required_replacements")
    if not isinstance(replacements, list) or len(replacements) != len(set(replacements)):
        raise ValueError("model-form route has invalid replacement entries")
    replacement_set = {str(item) for item in replacements}
    if not replacement_set.issubset(MODEL_REPLACEMENTS):
        raise ValueError("model-form route contains an unknown replacement")
    route = str(data.get("route", ""))
    expected_route = {
        frozenset(): "retain_axial_stokes_frozen_baseline",
        frozenset({"finite_re_drag"}): "use_finite_re_matrix",
        frozenset({"full_vector_drag"}): "use_full_vector_matrix",
        frozenset({"dynamic_bed"}): "use_dynamic_bed_matrix",
    }.get(frozenset(replacement_set), "combined_model_form_matrix_required")
    if route != expected_route:
        raise ValueError("model-form route disagrees with its required replacements")
    combined = len(replacement_set) >= 2
    if bool(data.get("combined_matrix_required")) is not combined:
        raise ValueError("model-form combined-matrix flag is inconsistent")

    finite_re = "finite_re_drag" in replacement_set
    full_vector = "full_vector_drag" in replacement_set
    dynamic_bed = "dynamic_bed" in replacement_set
    if finite_re and full_vector:
        drag_model = "one-way full-vector Schiller--Naumann drag"
        title_drag = "full-vector finite-Reynolds-number drag"
    elif finite_re:
        drag_model = "one-way axial Schiller--Naumann drag"
        title_drag = "finite-Reynolds-number drag"
    elif full_vector:
        drag_model = "one-way full-vector Stokes drag"
        title_drag = "full-vector Stokes drag"
    else:
        drag_model = "one-way axial Stokes drag"
        title_drag = "Stokes drag"
    bed_treatment = "dynamic bed skeleton" if dynamic_bed else "frozen bed skeleton"
    return {
        "model_form_route": route,
        "model_form_required_replacements": sorted(replacement_set),
        "principal_drag_model": drag_model,
        "principal_bed_treatment": bed_treatment,
        "title_drag_phrase": title_drag,
    }


def build_values(paths: dict[str, Path]) -> dict[str, object]:
    """Validate complete evidence and derive manuscript-facing scalar values."""
    stagewise = json.loads(paths["stagewise_penetration"].read_text(encoding="utf-8"))
    pair = stagewise.get("pair_comparison", {})
    stage_ratios = pair.get("larger_to_smaller_stage_fraction_ratio", {})
    required_stages = {
        "static route nominally passable",
        "entered packed section",
        "maximum depth >= 1 dp",
        "maximum depth >= 2 dp",
    }
    if not required_stages.issubset(stage_ratios):
        raise ValueError("stagewise penetration lacks required serial-selection stages")
    ratio_values = np.asarray(
        [float(stage_ratios[stage]) for stage in sorted(required_stages)], dtype=float
    )
    if not (
        np.isfinite(ratio_values).all()
        and np.all((ratio_values >= 0.0) & (ratio_values <= 1.0))
        and float(stage_ratios["entered packed section"])
        < float(stage_ratios["static route nominally passable"])
        and float(stage_ratios["maximum depth >= 1 dp"])
        < float(stage_ratios["entered packed section"])
        and float(stage_ratios["maximum depth >= 2 dp"])
        < float(stage_ratios["maximum depth >= 1 dp"])
    ):
        raise ValueError("stagewise penetration does not support serial amplification")
    equal_volume = json.loads(
        paths["equal_volume_size_control"].read_text(encoding="utf-8")
    )
    equal_pair = equal_volume.get("pair_comparison", {})
    equal_ratios = equal_pair.get("larger_to_smaller_stage_fraction_ratio", {})
    if (
        equal_pair.get("comparison_basis") != "equal_supplied_fine_solid_volume"
        or not np.isclose(
            float(equal_pair.get("relative_supplied_volume_difference", np.nan)),
            0.0,
            atol=1.0e-12,
            rtol=0.0,
        )
        or not required_stages.issubset(equal_ratios)
    ):
        raise ValueError("equal-volume size control is incomplete or not volume matched")
    equal_reference = equal_volume.get("upstream_stokes_reference", {})
    equal_small_id = equal_pair.get("smaller_run_id")
    equal_large_id = equal_pair.get("larger_run_id")
    if set(equal_reference) != {equal_small_id, equal_large_id}:
        raise ValueError("equal-volume size control lacks upstream Stokes references")
    for run_id in (equal_small_id, equal_large_id):
        reference = equal_reference[run_id]
        required_reference = (
            "particle_count",
            "reference_reaches_inlet_by_final_count",
            "observed_entry_count",
            "observed_entry_among_reference_reachable_count",
            "observed_entry_fraction_among_reference_reachable",
            "censored_despite_reference_arrival_count",
            "median_contact_free_time_to_inlet_s",
        )
        if any(key not in reference for key in required_reference):
            raise ValueError(f"upstream Stokes reference is incomplete for {run_id}")
        reference_values = np.asarray(
            [float(reference[key]) for key in required_reference], dtype=float
        )
        if not np.isfinite(reference_values).all():
            raise ValueError(f"upstream Stokes reference is non-finite for {run_id}")
    independent_equal_volume = json.loads(
        paths["equal_volume_independent_beds"].read_text(encoding="utf-8")
    )
    independent_seeds = independent_equal_volume.get("bed_seeds", [])
    independent_metrics = independent_equal_volume.get("metrics", {})
    required_independent_metrics = {
        "smaller_entry_fraction",
        "larger_entry_fraction",
        "larger_to_smaller_static_route_fraction_ratio",
        "larger_to_smaller_entry_fraction_ratio",
        "larger_to_smaller_half_dp_fraction_ratio",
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
        or len(set(int(seed) for seed in independent_seeds)) != 3
        or not required_independent_metrics.issubset(independent_metrics)
    ):
        raise ValueError("independent-bed equal-volume summary is incomplete")
    for metric in required_independent_metrics:
        record = independent_metrics[metric]
        values = np.asarray(
            [record.get("minimum"), record.get("median"), record.get("maximum")],
            dtype=float,
        )
        if not np.isfinite(values).all() or np.any(np.diff(values) < 0.0):
            raise ValueError(f"invalid independent-bed range for {metric}")
    if not isinstance(
        independent_equal_volume.get("all_beds_preserve_age_corrected_size_contrast"),
        bool,
    ) or not isinstance(
        independent_equal_volume.get("all_beds_show_serial_penetration_selection"),
        bool,
    ):
        raise ValueError("independent-bed equal-volume mechanism flags are missing")
    if independent_equal_volume.get("all_beds_exact_log_decomposition_closes") is not True:
        raise ValueError("independent-bed exact log decompositions do not close")
    independent_ct = json.loads(
        paths["equal_volume_independent_ct"].read_text(encoding="utf-8")
    )
    ct_ratio_records = independent_ct.get("paired_ratio_statistics", {})
    required_ct_ratios = {
        "small_to_large_in_bed_supplied_volume_fraction_ratio",
        "small_to_large_connectivity_loss_ratio",
        "small_to_large_kozeny_carman_resistance_increase_ratio",
        "small_to_large_porosity_loss_x90_m_ratio",
    }
    ct_localization = independent_ct.get("entrance_localization", {})
    ct_decomposition = independent_ct.get(
        "connected_void_loss_decomposition", {}
    )
    required_ct_localization = {
        "small_fraction_within_1mm",
        "large_fraction_within_1mm",
    }
    if (
        int(independent_ct.get("bed_count", 0)) != 3
        or independent_ct.get("all_beds_same_response_direction") is not True
        or not required_ct_ratios.issubset(ct_ratio_records)
        or not required_ct_localization.issubset(ct_localization)
        or "direct_occupation_share_of_total" not in ct_decomposition
        or ct_decomposition.get("all_loaded_masks_reach_outlet") is not True
    ):
        raise ValueError("independent-bed equal-volume CT summary is incomplete")
    for label, records in (
        ("ratio", {key: ct_ratio_records[key] for key in required_ct_ratios}),
        (
            "localization",
            {key: ct_localization[key] for key in required_ct_localization},
        ),
    ):
        for metric, record in records.items():
            record_values = np.asarray(
                [
                    record.get("minimum"),
                    record.get("mean"),
                    record.get("maximum"),
                    record.get("sample_standard_deviation"),
                ],
                dtype=float,
            )
            if (
                not np.isfinite(record_values).all()
                or record_values[0] > record_values[1]
                or record_values[1] > record_values[2]
                or record_values[3] < 0.0
            ):
                raise ValueError(
                    f"invalid independent-bed CT {label} record for {metric}"
                )
            if label == "ratio" and record_values[0] <= 1.0:
                raise ValueError(
                    f"independent-bed CT ratio does not exceed unity: {metric}"
                )
            if label == "localization" and (
                record_values[0] < 0.0 or record_values[2] > 1.0
            ):
                raise ValueError(
                    f"independent-bed CT localization is outside [0, 1]: {metric}"
                )
    ct_direct_share = ct_decomposition["direct_occupation_share_of_total"]
    ct_direct_values = np.asarray(
        [
            ct_direct_share.get("minimum"),
            ct_direct_share.get("mean"),
            ct_direct_share.get("maximum"),
            ct_direct_share.get("sample_standard_deviation"),
        ],
        dtype=float,
    )
    if (
        not np.isfinite(ct_direct_values).all()
        or not 0.0 <= ct_direct_values[0] <= ct_direct_values[1]
        <= ct_direct_values[2] <= 1.0
        or ct_direct_values[3] < 0.0
    ):
        raise ValueError("invalid connected-void direct-occupation share")
    equal_volume_ct_resolution = json.loads(
        paths["equal_volume_ct_resolution"].read_text(encoding="utf-8")
    )
    resolution_records = equal_volume_ct_resolution.get("resolution_records", [])
    if (
        equal_volume_ct_resolution.get("status")
        != "complete_terminal_resolution_comparison"
        or int(equal_volume_ct_resolution.get("case_count", 0)) != 2
        or sorted(equal_volume_ct_resolution.get("voxel_sizes_um", []))
        != [25.0, 50.0, 100.0]
        or len(resolution_records) != 6
    ):
        raise ValueError("equal-volume CT resolution comparison is incomplete")
    resolution_lookup: dict[tuple[float, float], dict[str, object]] = {}
    for record in resolution_records:
        key = (float(record["size_ratio"]), float(record["voxel_size_um"]))
        if key in resolution_lookup:
            raise ValueError(f"duplicate equal-volume CT resolution record: {key}")
        values = np.asarray(
            [
                record.get("connectivity_loss"),
                record.get("direct_occupation_share_of_total"),
                record.get("newly_isolated_share_of_total"),
            ],
            dtype=float,
        )
        if (
            not np.isfinite(values).all()
            or values[0] <= 0.0
            or not 0.0 <= values[1] <= 1.0 + 1.0e-10
            or not 0.0 <= values[2] <= 1.0 + 1.0e-10
            or not np.isclose(values[1] + values[2], 1.0, atol=1.0e-8)
            or record.get("baseline_reaches_outlet") is not True
            or record.get("combined_reaches_outlet") is not True
        ):
            raise ValueError(f"invalid equal-volume CT resolution record: {key}")
        resolution_lookup[key] = record
    required_resolution_keys = {
        (ratio, voxel)
        for ratio in (0.1, 0.2)
        for voxel in (100.0, 50.0, 25.0)
    }
    if set(resolution_lookup) != required_resolution_keys:
        raise ValueError("equal-volume CT resolution grid is incomplete")
    resolution_differences = equal_volume_ct_resolution.get(
        "maximum_50um_absolute_difference_vs_25um", {}
    )
    required_resolution_differences = {
        "absolute_difference_vs_25um_connectivity_loss",
        "absolute_difference_vs_25um_direct_occupation_share_of_total",
    }
    if not required_resolution_differences.issubset(resolution_differences):
        raise ValueError("equal-volume CT resolution differences are incomplete")
    resolution_difference_values = np.asarray(
        [resolution_differences[key] for key in required_resolution_differences],
        dtype=float,
    )
    if not np.isfinite(resolution_difference_values).all() or np.any(
        resolution_difference_values < 0.0
    ):
        raise ValueError("equal-volume CT resolution differences are invalid")
    static_transfer = json.loads(
        paths["static_geometry_transfer"].read_text(encoding="utf-8")
    )
    transfer_beds = static_transfer.get("bed_results", {})
    transfer_values = np.asarray(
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
        and np.isfinite(transfer_values).all()
        and np.all((transfer_values >= 0.0) & (transfer_values <= 1.0))
        and transfer_values[0] <= transfer_values[1] <= transfer_values[2]
        and static_transfer.get("all_combined_held_out_auc_within_0p1_of_chance") is True
    ):
        raise ValueError("static-geometry transfer comparison is incomplete")
    transfer_passable = np.asarray(
        [record.get("nominally_passable_fraction") for record in transfer_beds.values()],
        dtype=float,
    )
    transfer_entry = np.asarray(
        [record.get("entry_fraction") for record in transfer_beds.values()], dtype=float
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
        and np.all((transfer_passable >= 0.0) & (transfer_passable <= 1.0))
        and np.all((transfer_entry >= 0.0) & (transfer_entry <= 1.0))
        and np.all(transfer_entry < transfer_passable)
        and np.isfinite(transfer_brier_skill).all()
        and transfer_brier_skill[0] <= transfer_brier_skill[1] <= transfer_brier_skill[2]
        and static_transfer.get("all_combined_held_out_brier_skill_nonpositive") is True
    ):
        raise ValueError("static-geometry transfer fractions are invalid")
    cross_bed_entry = json.loads(
        paths["cross_bed_entry_mechanisms"].read_text(encoding="utf-8")
    )
    cross_entry_ranges = cross_bed_entry.get("cross_bed_ranges", {})
    required_cross_entry_ranges = {
        "contact_free_reachable_fraction",
        "entered_fraction",
        "entered_fraction_among_contact_free_reachable",
        "delayed_despite_contact_free_arrival_fraction",
        "returned_upstream_fraction_of_entered",
    }
    cross_entry_valid = (
        np.isclose(float(cross_bed_entry.get("df_over_dp", np.nan)), 0.20)
        and int(cross_bed_entry.get("bed_count", 0)) == 3
        and required_cross_entry_ranges.issubset(cross_entry_ranges)
    )
    for metric in required_cross_entry_ranges:
        record = cross_entry_ranges.get(metric, {})
        range_values = np.asarray(
            [record.get("minimum"), record.get("median"), record.get("maximum")],
            dtype=float,
        )
        cross_entry_valid = bool(
            cross_entry_valid
            and np.isfinite(range_values).all()
            and np.all(np.diff(range_values) >= 0.0)
            and np.all((range_values >= 0.0) & (range_values <= 1.0))
        )
    transverse_range = np.asarray(
        [
            cross_bed_entry.get("median_transverse_to_axial_path_ratio_min"),
            cross_bed_entry.get("median_transverse_to_axial_path_ratio_max"),
        ],
        dtype=float,
    )
    backtracking_range = np.asarray(
        [
            cross_bed_entry.get("median_inbed_backtracking_fraction_min"),
            cross_bed_entry.get("median_inbed_backtracking_fraction_max"),
        ],
        dtype=float,
    )
    cross_entry_valid = bool(
        cross_entry_valid
        and np.isfinite(transverse_range).all()
        and np.isfinite(backtracking_range).all()
        and transverse_range[0] <= transverse_range[1]
        and backtracking_range[0] <= backtracking_range[1]
    )
    if not cross_entry_valid:
        raise ValueError("cross-bed entry-mechanism evidence is incomplete")
    equal_small_reference = equal_reference[equal_small_id]
    equal_large_reference = equal_reference[equal_large_id]
    bed_proximity = json.loads(paths["bed_proximity"].read_text(encoding="utf-8"))
    bed_proximity_keys = [
        "smaller_df_over_dp",
        "larger_df_over_dp",
        "smaller_entry_fraction",
        "larger_entry_fraction",
        "smaller_median_maximum_penetration_mm",
        "larger_median_maximum_penetration_mm",
        "smaller_median_common_age_proximity_fraction",
        "larger_median_common_age_proximity_fraction",
        "smaller_median_common_age_overlap_fraction",
        "larger_median_common_age_overlap_fraction",
        "smaller_median_common_age_minimum_clearance_over_df",
        "larger_median_common_age_minimum_clearance_over_df",
        "smaller_median_inbed_backtracking_fraction",
        "larger_median_inbed_backtracking_fraction",
    ]
    try:
        bed_proximity_values = np.asarray(
            [float(bed_proximity[key]) for key in bed_proximity_keys], dtype=float
        )
    except KeyError as exc:
        raise ValueError(f"bed-proximity comparison lacks {exc.args[0]}") from exc
    if not np.isfinite(bed_proximity_values).all():
        raise ValueError("bed-proximity comparison contains non-finite values")
    if not (
        np.isclose(float(bed_proximity["smaller_df_over_dp"]), 0.10)
        and np.isclose(float(bed_proximity["larger_df_over_dp"]), 0.20)
        and bed_proximity.get("both_cases_zero_outlet_crossings") is True
        and 0.0 <= float(bed_proximity["smaller_entry_fraction"]) <= 1.0
        and 0.0 <= float(bed_proximity["larger_entry_fraction"]) <= 1.0
        and float(bed_proximity["larger_entry_fraction"])
        < float(bed_proximity["smaller_entry_fraction"])
        and float(bed_proximity["larger_median_maximum_penetration_mm"])
        < float(bed_proximity["smaller_median_maximum_penetration_mm"])
        and float(bed_proximity["larger_median_common_age_proximity_fraction"])
        > float(bed_proximity["smaller_median_common_age_proximity_fraction"])
        and np.isclose(
            float(bed_proximity["smaller_median_common_age_overlap_fraction"]), 0.0
        )
        and np.isclose(
            float(bed_proximity["larger_median_common_age_overlap_fraction"]), 0.0
        )
    ):
        raise ValueError("bed-proximity comparison does not support the stated completed-case contrast")
    baseline = pd.read_csv(paths["baseline"])
    require_columns(
        baseline,
        {
            "btc_at_0p04", "drag_to_weight", "df_over_dp", "gas_velocity_m_s",
            "inserted_count_final", "thermo_atom_conservation_passed",
            "first_observed_beyond_outlet_count",
            "sample_lag_before_s", "sample_lag_after_s",
            "sample_bracket_width_s", "btc_sampling_interval_width",
        },
        "baseline",
    )
    if len(baseline) != 25:
        raise ValueError(f"baseline must contain 25 cases, found {len(baseline)}")
    if not baseline["inserted_count_final"].eq(3000).all():
        raise ValueError("baseline contains incomplete insertion counts")
    if not baseline["thermo_atom_conservation_passed"].eq(True).all():
        raise ValueError("baseline contains a failed thermo atom-conservation audit")
    if not baseline["first_observed_beyond_outlet_count"].eq(0).all():
        raise ValueError("baseline contains unresolved pre-observation outlet crossings")
    baseline_values = finite_values(
        baseline, ["btc_at_0p04", "drag_to_weight"], "baseline"
    )
    sampling_values = finite_values(
        baseline,
        [
            "sample_lag_before_s",
            "sample_lag_after_s",
            "sample_bracket_width_s",
            "btc_sampling_interval_width",
        ],
        "baseline observation bracket",
    )
    if np.max(sampling_values[:, 2]) > 0.001 + 1.0e-12:
        raise ValueError("baseline observation bracket exceeds 0.001 s")

    claims = json.loads(paths["claims"].read_text(encoding="utf-8"))
    if int(claims.get("baseline_cases", -1)) != 25:
        raise ValueError("claims do not certify 25 baseline cases")
    sampling_claim = claims.get("observation_window_sampling_audit", {})
    sampling_claim_values = np.asarray(
        [
            float(sampling_claim.get("maximum_lag_before_s", float("nan"))),
            float(sampling_claim.get("maximum_lag_after_s", float("nan"))),
            float(sampling_claim.get("maximum_bracket_width_s", float("nan"))),
            float(sampling_claim.get("maximum_btc_interval_width", float("nan"))),
        ],
        dtype=float,
    )
    if not (
        int(sampling_claim.get("case_count", 0)) == 25
        and np.isclose(
            float(sampling_claim.get("requested_horizon_s", float("nan"))), 0.04
        )
        and np.isfinite(sampling_claim_values).all()
        and np.all(sampling_claim_values >= 0.0)
        and np.isclose(
            sampling_claim_values,
            np.max(sampling_values, axis=0),
            atol=1.0e-12,
            rtol=0.0,
        ).all()
    ):
        raise ValueError("claims observation-window sampling audit does not close")
    ranking = claims.get("model_ranking_by_case_loocv_rmse", [])
    observed_models = {str(item.get("model")) for item in ranking}
    model_count = len(EXPECTED_MODELS)
    expected_ranks = set(range(1, model_count + 1))
    if observed_models != EXPECTED_MODELS or len(ranking) != model_count:
        raise ValueError(f"claims model set is incomplete: {sorted(observed_models)}")
    if {int(item.get("rank", -1)) for item in ranking} != expected_ranks:
        raise ValueError(f"claims case-level model ranks must be unique 1--{model_count}")
    if not np.isfinite(
        [
            float(item.get(metric, float("nan")))
            for item in ranking
            for metric in (
                "rmse_loocv_btc",
                "mae_loocv_btc",
                "rmse_held_out_size_level_btc",
                "rmse_held_out_velocity_level_btc",
            )
        ]
    ).all():
        raise ValueError("claims case-level model ranking contains non-finite metrics")
    ranked = require_rank_metric_order(
        ranking, "rmse_loocv_btc", "claims case-level model ranking"
    )
    best = ranked[0]
    best_rmse = float(best["rmse_loocv_btc"])
    best_size_level_rmse = float(best["rmse_held_out_size_level_btc"])
    best_velocity_level_rmse = float(best["rmse_held_out_velocity_level_btc"])
    grouped_best: dict[str, tuple[str, float]] = {}
    robustness_rows: dict[str, tuple[list[dict[str, object]], str]] = {
        "case_loocv": (ranked, "rmse_loocv_btc")
    }
    for label, key in (
        ("size", "model_ranking_by_held_out_size_level_rmse"),
        ("velocity", "model_ranking_by_held_out_velocity_level_rmse"),
        ("independent packing", "model_ranking_by_independent_packing_transfer_rmse"),
    ):
        grouped_ranking = claims.get(key, [])
        grouped_models = {str(item.get("model")) for item in grouped_ranking}
        if grouped_models != EXPECTED_MODELS or len(grouped_ranking) != model_count:
            raise ValueError(f"claims {label} grouped model set is incomplete")
        if {int(item.get("rank", -1)) for item in grouped_ranking} != expected_ranks:
            raise ValueError(
                f"claims {label} grouped ranks must be unique 1--{model_count}"
            )
        if not np.isfinite(
            [
                float(item.get(metric, float("nan")))
                for item in grouped_ranking
                for metric in ("rmse_btc", "mae_btc")
            ]
        ).all():
            raise ValueError(f"claims {label} grouped ranking contains non-finite metrics")
        grouped_ranked = require_rank_metric_order(
            grouped_ranking, "rmse_btc", f"claims {label} grouped ranking"
        )
        mode_name = {
            "size": "held_out_size_level",
            "velocity": "held_out_velocity_level",
            "independent packing": "independent_bed_transfer",
        }[label]
        robustness_rows[mode_name] = (grouped_ranked, "rmse_btc")
        if label in {"size", "velocity"}:
            grouped_best[label] = (
                str(grouped_ranked[0]["model"]),
                float(grouped_ranked[0]["rmse_btc"]),
            )
    robustness = claims.get("fdw_descriptor_robustness", {})
    robustness_verdict = str(robustness.get("verdict", ""))
    robustness_modes = robustness.get("modes", {})
    expected_robustness_modes = {
        "case_loocv",
        "held_out_size_level",
        "held_out_velocity_level",
        "independent_bed_transfer",
    }
    if not (
        robustness_verdict
        in {
            "uniform_winner",
            "competitive_not_uniform",
            "not_supported_as_robust_index",
        }
        and np.isclose(
            float(robustness.get("competitive_excess_rmse_limit", float("nan"))),
            0.10,
        )
        and robustness.get("uniform_winner_required_for_reliable_index_claim")
        is True
        and set(robustness_modes) == expected_robustness_modes
        and all(
            np.isfinite(
                [
                    float(item.get("force_ratio_rmse", float("nan"))),
                    float(item.get("best_rmse", float("nan"))),
                    float(item.get("relative_excess_over_best", float("nan"))),
                ]
            ).all()
            and 1 <= int(item.get("force_ratio_rank", 0)) <= model_count
            for item in robustness_modes.values()
        )
    ):
        raise ValueError("claims lack the predeclared four-mode Fd/W verdict")
    robustness_verdict = validate_fdw_robustness_record(
        robustness, robustness_rows
    )
    rho = float(
        claims["descriptor_correlations"]["drag_to_weight_vs_btc"]["rho"]
    )
    speed_diagnostic = claims.get("sampled_speed_diagnostic", {})
    maximum_sampled_speed = float(
        speed_diagnostic.get("maximum_speed_m_s", float("nan"))
    )
    maximum_speed_ratio = float(
        speed_diagnostic.get("maximum_speed_to_carrier_ratio", float("nan"))
    )
    maximum_speed_run_id = str(speed_diagnostic.get("maximum_ratio_run_id", ""))
    cases_speed_above_carrier = int(
        speed_diagnostic.get("cases_with_maximum_speed_above_carrier", -1)
    )
    if not (
        int(speed_diagnostic.get("audited_cases", 0)) == 25
        and np.isfinite([maximum_sampled_speed, maximum_speed_ratio]).all()
        and maximum_sampled_speed >= 0.0
        and maximum_speed_ratio >= 0.0
        and maximum_speed_run_id
        and 0 <= cases_speed_above_carrier <= 25
    ):
        raise ValueError("claims lack a complete 25-case sampled-speed diagnostic")
    slip_reynolds = claims.get("sampled_axial_slip_reynolds_diagnostic", {})
    slip_values = np.asarray(
        [
            slip_reynolds.get("nominal_reynolds_min", float("nan")),
            slip_reynolds.get("nominal_reynolds_max", float("nan")),
            slip_reynolds.get("maximum_sampled_slip_reynolds", float("nan")),
        ],
        dtype=float,
    )
    if not (
        int(slip_reynolds.get("audited_cases", 0)) == 25
        and np.isfinite(slip_values).all()
        and np.all(slip_values >= 0.0)
        and str(slip_reynolds.get("maximum_run_id", ""))
        and "not a collision-scale continuous-time maximum"
        in str(slip_reynolds.get("scope", ""))
    ):
        raise ValueError("claims lack a complete 25-case slip-Reynolds diagnostic")
    if not np.isfinite(
        [
            best_rmse,
            best_size_level_rmse,
            best_velocity_level_rmse,
            grouped_best["size"][1],
            grouped_best["velocity"][1],
            rho,
        ]
    ).all():
        raise ValueError("claims contain non-finite model or correlation values")

    clogging = pd.read_csv(paths["clogging"])
    require_columns(
        clogging,
        {
            "status",
            "connectivity_loss",
            "kozeny_carman_viscous_resistance_ratio",
            "insertion_completion_fraction",
        },
        "clogging",
    )
    complete_clogging = clogging[
        clogging["status"].astype(str).str.startswith("complete")
    ]
    if len(complete_clogging) != 5:
        raise ValueError(f"clogging must contain five complete cases, found {len(complete_clogging)}")
    if not complete_clogging["insertion_completion_fraction"].ge(0.95).all():
        raise ValueError("clogging contains a case below 95% insertion completion")
    clog_values = finite_values(
        complete_clogging,
        ["connectivity_loss", "kozeny_carman_viscous_resistance_ratio"],
        "clogging",
    )
    if np.any(clog_values[:, 1] < 1.0 - 1.0e-12):
        raise ValueError("clogging hydraulic resistance ratio is below unity")

    separation = json.loads(paths["separation"].read_text(encoding="utf-8"))
    if int(separation.get("case_count", 0)) != 5 or len(
        separation.get("case_records", [])
    ) != 5:
        raise ValueError("observable separation must preserve five loading cases")
    separation_values: dict[str, tuple[int, int]] = {}
    for label, key in (
        ("connectivity", "btc_vs_connectivity_loss"),
        ("local_porosity", "btc_vs_max_local_porosity_loss"),
        ("hydraulic", "btc_vs_viscous_resistance_increase"),
    ):
        item = separation.get(key, {})
        comparable = int(item.get("comparable_case_pairs", -1))
        discordant = int(item.get("rank_discordant_case_pairs", -1))
        if not 0 <= discordant <= comparable <= 10:
            raise ValueError(f"invalid {label} observable-separation pair counts")
        separation_values[label] = (discordant, comparable)

    ct_convergence = pd.read_csv(paths["ct_convergence"])
    ct_required = {
        "voxel_size_m",
        "absolute_error_vs_25um_baseline_porosity",
        "absolute_error_vs_25um_combined_porosity",
        "absolute_error_vs_25um_connectivity_loss",
        "absolute_error_vs_25um_mean_local_porosity_loss",
        "absolute_error_vs_25um_max_local_porosity_loss",
        "absolute_error_vs_25um_max_axial_connected_area_loss",
        "absolute_error_vs_25um_bottleneck_connected_area_loss",
        "absolute_error_vs_25um_kozeny_carman_viscous_resistance_ratio",
    }
    require_columns(ct_convergence, ct_required, "CT convergence")
    if len(ct_convergence) != 6 or ct_convergence.get(
        "run_id", pd.Series(dtype=str)
    ).nunique() != 2:
        raise ValueError(
            "CT convergence must contain 100, 50 and 25 micrometre rows for "
            "both envelope cases"
        )
    row_50 = ct_convergence[np.isclose(ct_convergence["voxel_size_m"], 5.0e-5)]
    if len(row_50) != 2:
        raise ValueError("CT convergence lacks one 50 micrometre row per envelope case")
    ct_limits = {
        "absolute_error_vs_25um_baseline_porosity": 0.01,
        "absolute_error_vs_25um_combined_porosity": 0.01,
        "absolute_error_vs_25um_connectivity_loss": 0.01,
        "absolute_error_vs_25um_mean_local_porosity_loss": 0.01,
        "absolute_error_vs_25um_max_local_porosity_loss": 0.05,
        "absolute_error_vs_25um_max_axial_connected_area_loss": 0.05,
        "absolute_error_vs_25um_bottleneck_connected_area_loss": 0.05,
        "absolute_error_vs_25um_kozeny_carman_viscous_resistance_ratio": 0.05,
    }
    for column, limit in ct_limits.items():
        values = pd.to_numeric(row_50[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values > limit):
            raise ValueError(
                f"CT convergence exceeds {column} bound: {values.tolist()}"
            )
    ct_worst_errors = {
        "ct_max_global_porosity_error": float(
            max(
                row_50["absolute_error_vs_25um_baseline_porosity"].max(),
                row_50["absolute_error_vs_25um_combined_porosity"].max(),
            )
        ),
        "ct_max_connectivity_loss_error": float(
            row_50["absolute_error_vs_25um_connectivity_loss"].max()
        ),
        "ct_max_mean_local_porosity_loss_error": float(
            row_50["absolute_error_vs_25um_mean_local_porosity_loss"].max()
        ),
        "ct_max_local_porosity_loss_error": float(
            row_50["absolute_error_vs_25um_max_local_porosity_loss"].max()
        ),
        "ct_max_axial_connected_area_loss_error": float(
            row_50[
                "absolute_error_vs_25um_max_axial_connected_area_loss"
            ].max()
        ),
        "ct_bottleneck_connected_area_loss_error": float(
            row_50[
                "absolute_error_vs_25um_bottleneck_connected_area_loss"
            ].max()
        ),
        "ct_max_kc_resistance_ratio_error": float(
            row_50[
                "absolute_error_vs_25um_kozeny_carman_viscous_resistance_ratio"
            ].max()
        ),
    }

    benchmark = pd.read_csv(paths["benchmark"])
    require_columns(
        benchmark,
        {
            "run_id",
            "status",
            "bed_seed",
            "fine_particles",
            "restitution",
            "characteristic_velocity_m_s",
            "bed_mode",
            "rmse_normalized_by_experimental_range",
            "correlation",
                "crossing_fraction",
                "realized_mass_rate_kg_s",
            "radial_total_variation_distance",
            "radial_wasserstein_distance_m",
            "rmse_skill_vs_uniform_areal",
            "total_variation_skill_vs_uniform_areal",
            "wasserstein_skill_vs_uniform_areal",
            "published_calculation_vs_experiment_rmse_normalized_by_experimental_range",
            "published_calculation_vs_experiment_radial_total_variation_distance",
            "published_calculation_vs_experiment_radial_wasserstein_distance_m",
            "collected_mean_radius_mm",
            "experimental_mean_radius_mm",
            "published_calculation_mean_radius_mm",
            "inserted_final",
            "thermo_atom_conservation_passed",
            "solver_fatal_signature",
        },
        "benchmark",
    )
    complete_benchmark = benchmark[
        benchmark["status"].eq("complete")
        & benchmark["run_id"].astype(str).str.startswith("kikuchi2015_disp_")
        & ~benchmark["run_id"].astype(str).str.contains("monitoring")
    ]
    frozen_benchmark = complete_benchmark[complete_benchmark["bed_mode"] == "frozen"]
    dynamic_benchmark = complete_benchmark[complete_benchmark["bed_mode"] == "dynamic"]
    corrected_route_path = paths["benchmark"].parent / "kikuchi_corrected_route.json"
    corrected_route = (
        json.loads(corrected_route_path.read_text(encoding="utf-8"))
        if corrected_route_path.is_file()
        else {}
    )
    corrected_kikuchi_route = bool(
        corrected_route.get("status") == "complete"
        and corrected_route.get("source_terminal_collection_fraction_reported") is False
        and corrected_route.get("absolute_crossing_fraction_is_source_validation_target") is False
        and corrected_route.get("profile_based_parameter_tuning_used") is False
    )
    benchmark_profile_evidence_status = str(
        corrected_route.get("external_profile_evidence_status", "")
    )
    if corrected_kikuchi_route and not benchmark_profile_evidence_status:
        if (
            corrected_route.get("profile_stability_passed") is True
            and corrected_route.get("experiment_shape_agreement_passed") is True
        ):
            benchmark_profile_evidence_status = "stable_shape_agreement"
        elif corrected_route.get("profile_stability_passed") is True:
            benchmark_profile_evidence_status = "stable_bounded_disagreement"
        else:
            benchmark_profile_evidence_status = "inconclusive_unstable_profile"
    allowed_profile_statuses = {
        "",
        "stable_shape_agreement",
        "stable_bounded_disagreement",
        "inconclusive_insufficient_crossings",
        "inconclusive_unstable_profile",
    }
    if benchmark_profile_evidence_status not in allowed_profile_statuses:
        raise ValueError(
            "corrected Kikuchi route has an unsupported profile-evidence status"
        )
    if corrected_kikuchi_route:
        expected_support = benchmark_profile_evidence_status == "stable_shape_agreement"
        reported_support = corrected_route.get("external_profile_validation_supported")
        if reported_support is not None and bool(reported_support) != expected_support:
            raise ValueError(
                "corrected Kikuchi profile status conflicts with its validation flag"
            )
    terminal = (
        {}
        if corrected_kikuchi_route
        else json.loads(paths["benchmark_terminal_decision"].read_text(encoding="utf-8"))
    )
    terminal_status = (
        "source_terminal_collection_fraction_unreported"
        if corrected_kikuchi_route
        else str(terminal.get("status", ""))
    )
    bounded_external_comparison = terminal_status == "terminal_cap_reached"
    if corrected_kikuchi_route:
        complete_benchmark = complete_benchmark[
            complete_benchmark["run_id"].astype(str).eq(
                str(corrected_route["selected_run_id"])
            )
            & complete_benchmark["bed_mode"].eq("dynamic")
            & complete_benchmark["fine_particles"].eq(6000)
        ]
        frozen_benchmark = complete_benchmark.iloc[0:0]
        dynamic_benchmark = complete_benchmark
    elif bounded_external_comparison:
        complete_benchmark = complete_benchmark[
            (complete_benchmark["bed_seed"] == 401)
            & (complete_benchmark["fine_particles"] == 6000)
            & np.isclose(complete_benchmark["restitution"], 0.5)
            & np.isclose(complete_benchmark["characteristic_velocity_m_s"], 1.0)
            & complete_benchmark["bed_mode"].isin(["frozen", "dynamic"])
        ]
        frozen_benchmark = complete_benchmark[
            complete_benchmark["bed_mode"] == "frozen"
        ]
        dynamic_benchmark = complete_benchmark[
            complete_benchmark["bed_mode"] == "dynamic"
        ]
    benchmark_audit_path = (
        paths["benchmark"].parent / "published_dispersion_validation_audit.json"
    )
    source_bed_mode = "dynamic"
    benchmark_audit: dict[str, object] = {}
    if benchmark_audit_path.is_file():
        benchmark_audit = json.loads(
            benchmark_audit_path.read_text(encoding="utf-8")
        )
        source_bed_mode = str(
            benchmark_audit.get("source_count_bed_mode", "dynamic")
        )
    if source_bed_mode not in {"frozen", "dynamic"}:
        raise ValueError("the formal benchmark source bed mode must be frozen or dynamic")
    declared_total = int(benchmark_audit.get("total_cases", len(complete_benchmark)))
    legacy_reduced_dynamic = source_bed_mode == "dynamic" and declared_total == 3
    if corrected_kikuchi_route:
        source_bed_mode = "dynamic"
        expected_total = 1
        source_counts_required = {6000}
        matched_mode_count = 6000
        nominal_count = 6000
        declared_total = 1
    elif bounded_external_comparison:
        source_bed_mode = "dynamic"
        expected_total = 2
        source_counts_required = {6000}
        matched_mode_count = 6000
        nominal_count = 6000
    elif source_bed_mode == "frozen":
        expected_total = 11
        source_counts_required = {6000, 12000, 60000}
        matched_mode_count = 6000
        nominal_count = 60000
    elif legacy_reduced_dynamic:
        # Retained only so old reduced-formal test fixtures remain readable.
        expected_total = 3
        source_counts_required = {3000, 6000}
        matched_mode_count = 3000
        nominal_count = 6000
    else:
        expected_total = 13
        source_counts_required = {6000, 12000, 60000}
        matched_mode_count = 6000
        nominal_count = 60000
    source_rows = complete_benchmark[
        (complete_benchmark["bed_seed"] == 401)
        & np.isclose(complete_benchmark["restitution"], 0.5)
        & np.isclose(complete_benchmark["characteristic_velocity_m_s"], 1.0)
        & (complete_benchmark["bed_mode"] == source_bed_mode)
    ]
    counterpart_mode = "dynamic" if source_bed_mode == "frozen" else "frozen"
    counterpart_rows = complete_benchmark[
        (complete_benchmark["bed_seed"] == 401)
        & (complete_benchmark["fine_particles"] == matched_mode_count)
        & np.isclose(complete_benchmark["restitution"], 0.5)
        & np.isclose(complete_benchmark["characteristic_velocity_m_s"], 1.0)
        & (complete_benchmark["bed_mode"] == counterpart_mode)
    ]
    if (
        len(complete_benchmark) != expected_total
        or declared_total != expected_total
        or not source_counts_required.issubset(
            set(source_rows["fine_particles"].astype(int))
        )
        or (not corrected_kikuchi_route and len(counterpart_rows) != 1)
    ):
        raise ValueError(
            "benchmark selected-route cases are incomplete: "
            f"source={source_bed_mode}, required_source_counts={sorted(source_counts_required)}, "
            f"observed_source_counts={sorted(set(source_rows['fine_particles'].astype(int)))}, "
            f"counterpart_n={matched_mode_count}, total={len(complete_benchmark)}/{expected_total}"
        )
    if not complete_benchmark["inserted_final"].eq(complete_benchmark["fine_particles"]).all():
        raise ValueError("benchmark contains incomplete insertion")
    if not complete_benchmark["thermo_atom_conservation_passed"].eq(True).all():
        raise ValueError("benchmark contains failed thermo atom conservation")
    if not complete_benchmark["solver_fatal_signature"].eq(False).all():
        raise ValueError("benchmark contains a solver fatal signature")
    nominal = complete_benchmark[
        (complete_benchmark["bed_seed"] == 401)
        & (complete_benchmark["fine_particles"] == nominal_count)
        & np.isclose(complete_benchmark["restitution"], 0.5)
        & np.isclose(complete_benchmark["characteristic_velocity_m_s"], 1.0)
        & (complete_benchmark["bed_mode"] == source_bed_mode)
    ]
    if len(nominal) != 1:
        raise ValueError(
            f"benchmark {source_bed_mode} N={nominal_count} case is not unique"
        )
    nominal_values = finite_values(
        nominal,
        [
            "rmse_normalized_by_experimental_range",
            "correlation",
            "crossing_fraction",
            "realized_mass_rate_kg_s",
            "radial_total_variation_distance",
            "radial_wasserstein_distance_m",
            "rmse",
            "rmse_lower_bound_digitization",
            "rmse_upper_bound_digitization",
            "rmse_skill_vs_uniform_areal",
            "total_variation_skill_vs_uniform_areal",
            "wasserstein_skill_vs_uniform_areal",
            "published_calculation_vs_experiment_rmse_normalized_by_experimental_range",
            "published_calculation_vs_experiment_radial_total_variation_distance",
            "published_calculation_vs_experiment_radial_wasserstein_distance_m",
            "collected_mean_radius_mm",
            "experimental_mean_radius_mm",
            "published_calculation_mean_radius_mm",
        ],
        "benchmark nominal",
    )[0]
    validation_summary = json.loads(
        paths["validation_summary"].read_text(encoding="utf-8")
    )
    validation_headlines = validation_summary.get("headline_metrics", {})
    single_orifice = validation_headlines.get("single_orifice", {})
    packed_bed_dispersion = validation_headlines.get("packed_bed_dispersion", {})
    validation_values = np.asarray(
        [
            single_orifice.get("predicted_mean_s", np.nan),
            single_orifice.get("observed_mean_s", np.nan),
            packed_bed_dispersion.get("correlation", np.nan),
            packed_bed_dispersion.get("range_normalized_rmse", np.nan),
            packed_bed_dispersion.get("range_normalized_rmse_limit", np.nan),
        ],
        dtype=float,
    )
    source_hashes = validation_summary.get("source_sha256", {})
    required_validation_sources = {"single_orifice", "packed_bed_dispersion"}
    valid_source_hashes = all(
        isinstance(source_hashes.get(name), dict)
        and len(str(source_hashes[name].get("sha256", ""))) == 64
        and set(str(source_hashes[name]["sha256"]).lower()).issubset(
            set("0123456789abcdef")
        )
        for name in required_validation_sources
    )
    amplitude_met = bool(packed_bed_dispersion.get("amplitude_criterion_met"))
    expected_amplitude_met = bool(validation_values[3] <= validation_values[4])
    if not (
        validation_summary.get("status") == "complete_quantitative_validation_summary"
        and int(validation_summary.get("row_count", 0)) == 6
        and np.isfinite(validation_values).all()
        and np.all(validation_values[:2] > 0.0)
        and -1.0 <= validation_values[2] <= 1.0
        and validation_values[3] >= 0.0
        and validation_values[4] > 0.0
        and amplitude_met == expected_amplitude_met
        and np.isclose(validation_values[2], nominal_values[1], atol=5.0e-13)
        and np.isclose(validation_values[3], nominal_values[0], atol=5.0e-13)
        and valid_source_hashes
    ):
        raise ValueError(
            "validation summary is incomplete or conflicts with benchmark evidence"
        )
    feed_relative_error = abs(float(nominal_values[3]) - 0.015) / 0.015
    if not (0.0 <= float(nominal_values[4]) <= 1.0) or float(nominal_values[5]) < 0.0:
        raise ValueError("benchmark nominal radial-shape distances are invalid")
    if not np.all((nominal_values[9:12] >= 0.0) & (nominal_values[9:12] <= 1.0)):
        raise ValueError("benchmark uniform-baseline skill values are invalid")
    if not (
        float(nominal_values[12]) >= 0.0
        and 0.0 <= float(nominal_values[13]) <= 1.0
        and float(nominal_values[14]) >= 0.0
        and np.all(nominal_values[15:18] >= 0.0)
    ):
        raise ValueError("benchmark source-comparison shape values are invalid")
    if feed_relative_error > 0.10:
        raise ValueError(
            f"benchmark {source_bed_mode} N={nominal_count} feed rate differs by more than 10%"
        )
    normalization_path = (
        paths["benchmark"].parent
        / "kikuchi_profile_normalization_semantics.json"
    )
    rolling_resolution_path = (
        paths["benchmark"].parent / "kikuchi_rolling_law_resolution.json"
    )
    if not normalization_path.is_file() or not rolling_resolution_path.is_file():
        raise ValueError(
            "benchmark source-normalization or rolling-law evidence is missing"
        )
    normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
    rolling_resolution = json.loads(
        rolling_resolution_path.read_text(encoding="utf-8")
    )
    normalization_bounded = bool(
        normalization.get("status") == "source_normalization_semantics_bounded"
        and normalization.get(
            "terminal_collection_fraction_identifiable_from_source"
        )
        is False
        and normalization.get("terminal_collection_fraction_reported") is False
    )
    rolling_law_resolved = bool(
        rolling_resolution.get("status") == "resolved"
        and rolling_resolution.get("single_contact_torque_verification_passed")
        is True
        and rolling_resolution.get("profile_based_parameter_tuning_used") is False
        and rolling_resolution.get("artifacts_sha256_verified_at_creation") is True
        and int(rolling_resolution.get("artifact_count", 0))
        == len(rolling_resolution.get("artifacts_sha256", {}))
        and int(rolling_resolution.get("artifact_count", 0)) >= 10
    )
    benchmark_uses_resolved_rolling_law = bool(
        "rolling_model" in benchmark.columns
        and "rolling_coefficient" in benchmark.columns
        and benchmark["rolling_model"].astype(str).str.lower().eq("kikuchi").all()
        and np.isclose(
            pd.to_numeric(benchmark["rolling_coefficient"], errors="coerce"),
            0.1,
        ).all()
    )
    experiment_agreement_passed = bool(
        normalization_bounded
        and rolling_law_resolved
        and benchmark_uses_resolved_rolling_law
        and nominal_values[0] <= 0.20
        and nominal_values[1] >= 0.80
        and (
            (
                corrected_kikuchi_route
                and corrected_route.get("profile_stability_passed") is True
                and corrected_route.get("experiment_shape_agreement_passed") is True
            )
            or terminal_status in {"terminal_complete", "terminal_cap_reached"}
        )
    )

    expected_terminal_run = str(nominal.iloc[0]["run_id"])
    if corrected_kikuchi_route:
        if expected_terminal_run != str(corrected_route["selected_run_id"]):
            raise ValueError("corrected Kikuchi selected run is inconsistent")
        terminal_crossing = float(nominal_values[2])
        terminal_recent = 0.0
        terminal_post_feed = float(corrected_route["selected_observation_end_time_s"])
        convergence_available = False
        convergence_nrmse = 0.0
    else:
        terminal_crossing = float(terminal.get("crossing_fraction", float("nan")))
        terminal_recent = float(terminal.get("recent_crossing_fraction", float("nan")))
        terminal_post_feed = float(
            terminal.get("post_feed_observation_time_s", float("nan"))
        )
        terminal_identity_ok = (
            terminal.get("run_id") == expected_terminal_run
            and int(terminal.get("inserted_particles", -1)) == nominal_count
            and float(terminal.get("recent_window_s", float("nan"))) == 0.1
            and int(terminal.get("extra_steps", -1)) == 0
            and np.isfinite([terminal_crossing, terminal_recent, terminal_post_feed]).all()
            and np.isclose(terminal_crossing, float(nominal_values[2]), atol=1.0e-12)
        )
        terminal_complete_ok = (
            terminal_status == "terminal_complete"
            and terminal_crossing >= 0.95
            and terminal_recent <= 0.005
            and terminal_post_feed <= 3.0
        )
        terminal_cap_ok = (
            terminal_status == "terminal_cap_reached"
            and terminal_post_feed >= 3.0
        )
        if not terminal_identity_ok or not (terminal_complete_ok or terminal_cap_ok):
            raise ValueError("benchmark terminal state is incomplete or inconsistent")

        benchmark_convergence = pd.read_csv(paths["benchmark_convergence"])
        require_columns(
            benchmark_convergence,
            {"fine_particles", "profile_rmse_normalized_by_reference_range"},
            "benchmark convergence",
        )
        convergence_candidates = source_counts_required.difference({nominal_count})
        convergence_rows = benchmark_convergence[
            benchmark_convergence["fine_particles"].isin(convergence_candidates)
        ]
        if set(convergence_rows["fine_particles"].astype(int)) != convergence_candidates:
            raise ValueError(
                "benchmark convergence lacks the required reduced source counts"
            )
        convergence_values = convergence_rows[
            "profile_rmse_normalized_by_reference_range"
        ].to_numpy(dtype=float)
        if not np.isfinite(convergence_values).all():
            raise ValueError("benchmark source-count convergence contains non-finite values")
        convergence_available = bool(len(convergence_values))
        convergence_nrmse = (
            float(np.max(convergence_values)) if convergence_available else 0.0
        )

    bed_equilibrium = json.loads(paths["bed_equilibrium"].read_text(encoding="utf-8"))
    bed_cases = bed_equilibrium.get("cases", [])
    strict_bed_checks = {
        "target_step", "terminal_frames_consecutive", "particle_count",
        "rms_speed", "max_speed", "q95_incremental_displacement",
        "max_incremental_displacement", "height_stability", "overlap",
        "packing_fraction", "fatal_absent", "restart_nonempty",
        "data_nonempty", "data_matches_final_dump",
    }
    if not (
        bed_equilibrium.get("all_three_beds_passed") is True
        and int(bed_equilibrium.get("case_count", 0)) == 3
        and int(bed_equilibrium.get("passed_count", 0)) == 3
        and len(bed_cases) == 3
        and all(
            case.get("passed") is True
            and set(case.get("checks", {})).issuperset(strict_bed_checks)
            and all(case["checks"].get(name) is True for name in strict_bed_checks)
            and case.get("terminal_six_frame_steps")
            == [9_500_000, 9_600_000, 9_700_000, 9_800_000, 9_900_000, 10_000_000]
            and np.isclose(
                float(case.get("data_dump_position_tolerance_m", float("nan"))),
                1.0e-7,
                rtol=0.0,
                atol=1.0e-15,
            )
            and float(case.get("data_dump_max_position_difference_m", float("inf")))
            <= float(case.get("data_dump_position_tolerance_m", float("nan")))
            for case in bed_cases
        )
    ):
        raise ValueError("90 GPa bed-equilibrium audit does not certify three beds")
    bed_metrics = np.asarray(
        [
            [
                float(case.get("bulk_packing_fraction", float("nan"))),
                float(case.get("final_max_overlap_over_dp", float("nan"))),
                float(case.get("late_q95_incremental_displacement_over_dp", float("nan"))),
                float(case.get("final_rms_speed_m_s", float("nan"))),
            ]
            for case in bed_cases
        ],
        dtype=float,
    )
    if not np.isfinite(bed_metrics).all():
        raise ValueError("bed-equilibrium audit contains non-finite metrics")

    bed_structure = pd.read_csv(paths["bed_structure"])
    require_columns(
        bed_structure,
        {
            "bed_label", "data_path", "particle_count",
            "packing_fraction_occupied_height", "coordination_estimate",
            "coordinate_sha256", "rdf_first_peak_r_over_dp",
            "fabric_anisotropy",
        },
        "stage-2 bed structure",
    )
    if not (
        len(bed_structure) == 3
        and set(bed_structure["bed_label"].astype(str)) == {"b401", "b501", "b601"}
        and bed_structure["particle_count"].eq(10000).all()
        and bed_structure["coordinate_sha256"].astype(str).str.len().eq(64).all()
        and bed_structure["data_path"].astype(str).str.endswith(
            "_reequilibrated_stage2_90gpa.data"
        ).all()
    ):
        raise ValueError("stage-2 bed-structure table is incomplete or not accepted")
    bed_structure_values = finite_values(
        bed_structure,
        [
            "packing_fraction_occupied_height",
            "coordination_estimate",
            "rdf_first_peak_r_over_dp",
            "fabric_anisotropy",
        ],
        "stage-2 bed structure",
    )
    if not np.allclose(
        np.sort(bed_structure_values[:, 0]),
        np.sort(bed_metrics[:, 0]),
        rtol=0.0,
        atol=2.0e-6,
    ):
        raise ValueError("bed packing fractions disagree between mechanical and structure audits")

    delaunay = json.loads(paths["delaunay_metrics"].read_text(encoding="utf-8"))
    accessibility = pd.read_csv(paths["delaunay_accessibility"])
    require_columns(
        accessibility,
        {
            "df_over_dp", "bulk_face_passable_fraction",
            "inlet_accessible_bulk_volume_fraction",
            "inlet_to_outlet_connected",
        },
        "stage-2 Delaunay accessibility",
    )
    transport_access = accessibility[
        accessibility["df_over_dp"].isin([0.0175, 0.02, 0.0225, 0.025, 0.03])
    ]
    if not (
        int(delaunay.get("bed_particles", 0)) == 10000
        and int(delaunay.get("face_resolution", 0)) == 30
        and int(delaunay.get("delaunay_tetrahedra", 0)) > 0
        and int(delaunay.get("bulk_faces", 0)) > 0
        and len(transport_access) == 5
        and transport_access["inlet_to_outlet_connected"]
        .astype(str).str.lower().eq("true").all()
    ):
        raise ValueError("stage-2 Delaunay evidence is incomplete")
    throat_quantiles = delaunay.get("bulk_throat_radius_quantiles_over_dp", {})
    try:
        p01_throat_diameter_ratio = 2.0 * float(throat_quantiles["0.01"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("stage-2 Delaunay 1% throat quantile is missing") from error
    if not np.isfinite(p01_throat_diameter_ratio) or p01_throat_diameter_ratio <= 0.0:
        raise ValueError("stage-2 Delaunay 1% throat diameter is invalid")
    transport_access_values = finite_values(
        transport_access,
        ["bulk_face_passable_fraction", "inlet_accessible_bulk_volume_fraction"],
        "stage-2 Delaunay accessibility",
    )

    finite_re = pd.read_csv(paths["finite_re"])
    finite_terms = pd.read_csv(paths["finite_re_terms"])
    finite_landmark = pd.read_csv(paths["finite_re_landmark"])
    vector = pd.read_csv(paths["vector_stokes"])
    vector_terms = pd.read_csv(paths["vector_stokes_terms"])
    vector_landmark = pd.read_csv(paths["vector_stokes_landmark"])
    dynamic = pd.read_csv(paths["dynamic_bed"])
    dynamic_motion = pd.read_csv(paths["dynamic_bed_motion"])
    dynamic_landmark = pd.read_csv(paths["dynamic_bed_landmark"])
    finite_sensitivity = validate_sensitivity(finite_re, "finite-Re")
    vector_sensitivity = validate_sensitivity(vector, "vector Stokes")
    dynamic_sensitivity = validate_sensitivity(dynamic, "dynamic bed")
    landmark_values = {
        **validate_landmark_summary(finite_landmark, "finite-Re landmark", "finite_re"),
        **validate_landmark_summary(
            vector_landmark, "vector-Stokes landmark", "vector_stokes"
        ),
        **validate_landmark_summary(
            dynamic_landmark, "dynamic-bed landmark", "dynamic_bed"
        ),
    }
    require_columns(
        finite_terms,
        {
            "correction_in_bed_median",
            "correction_in_bed_q90",
            "timestep",
        },
        "terminal finite-Re force terms",
    )
    require_columns(
        vector_terms,
        {
            "transverse_to_axial_drag_in_bed_median",
            "transverse_to_axial_drag_in_bed_q90",
            "fraction_transverse_drag_gt_axial_drag_in_bed",
            "transverse_drag_to_weight_in_bed_median",
            "fraction_transverse_drag_gt_weight_in_bed",
            "timestep",
        },
        "terminal vector-drag force terms",
    )
    if not (
        len(finite_terms) == 3
        and len(vector_terms) == 3
        and pd.to_numeric(finite_terms["timestep"], errors="coerce").eq(81000000).all()
        and pd.to_numeric(vector_terms["timestep"], errors="coerce").eq(81000000).all()
    ):
        raise ValueError("terminal force-term tables must contain three 81-million-step cases")
    finite_term_values = finite_values(
        finite_terms,
        ["correction_in_bed_median", "correction_in_bed_q90"],
        "terminal finite-Re force terms",
    )
    vector_term_values = finite_values(
        vector_terms,
        [
            "transverse_to_axial_drag_in_bed_median",
            "transverse_to_axial_drag_in_bed_q90",
            "fraction_transverse_drag_gt_axial_drag_in_bed",
            "transverse_drag_to_weight_in_bed_median",
            "fraction_transverse_drag_gt_weight_in_bed",
        ],
        "terminal vector-drag force terms",
    )
    finite_btc, finite_rmst = finite_sensitivity[:2]
    vector_btc, vector_rmst = vector_sensitivity[:2]
    dynamic_btc, dynamic_rmst = dynamic_sensitivity[:2]
    route_values = validate_model_form_route(paths["model_form_route"])
    expected_replacements = {
        replacement
        for replacement, delta_btc, relative_rmst in (
            ("finite_re_drag", finite_btc, finite_rmst),
            ("full_vector_drag", vector_btc, vector_rmst),
            ("dynamic_bed", dynamic_btc, dynamic_rmst),
        )
        if delta_btc > SENSITIVITY_BTC_LIMIT
        or relative_rmst > SENSITIVITY_RMST_LIMIT
    }
    if set(route_values["model_form_required_replacements"]) != expected_replacements:
        raise ValueError(
            "model-form route does not match the paired BTC/RMST sensitivity results"
        )
    require_columns(
        dynamic_motion,
        {
            "bed_particle_count", "bed_rms_displacement_over_dp",
            "bed_q95_displacement_over_dp", "bed_max_displacement_over_dp",
            "bed_center_of_mass_shift_x_over_dp",
            "bed_center_of_mass_shift_y_over_dp",
            "bed_center_of_mass_shift_z_over_dp",
            "bed_rms_displacement_x_over_dp",
            "bed_rms_displacement_y_over_dp",
            "bed_rms_displacement_z_over_dp",
            "initial_state", "initial_data_path", "initial_timestep",
            "first_periodic_dump_step", "final_dump_step",
        },
        "dynamic-bed motion",
    )
    if not (
        len(dynamic_motion) == 3
        and dynamic_motion["bed_particle_count"].eq(10000).all()
        and dynamic_motion["initial_state"].eq("read_data").all()
        and dynamic_motion["initial_data_path"].astype(str).str.len().gt(0).all()
        and pd.to_numeric(dynamic_motion["initial_timestep"], errors="coerce").eq(0).all()
        and pd.to_numeric(
            dynamic_motion["first_periodic_dump_step"], errors="coerce"
        ).ge(0).all()
        and pd.to_numeric(dynamic_motion["final_dump_step"], errors="coerce")
        .eq(81000000).all()
    ):
        raise ValueError("dynamic-bed motion must contain three 10,000-particle cases")
    dynamic_motion_values = finite_values(
        dynamic_motion,
        ["bed_rms_displacement_over_dp", "bed_q95_displacement_over_dp", "bed_max_displacement_over_dp"],
        "dynamic-bed motion",
    )
    dynamic_component_rms_values = finite_values(
        dynamic_motion,
        [
            "bed_rms_displacement_x_over_dp",
            "bed_rms_displacement_y_over_dp",
            "bed_rms_displacement_z_over_dp",
        ],
        "dynamic-bed component motion",
    )
    dynamic_center_of_mass_values = finite_values(
        dynamic_motion,
        [
            "bed_center_of_mass_shift_x_over_dp",
            "bed_center_of_mass_shift_y_over_dp",
            "bed_center_of_mass_shift_z_over_dp",
        ],
        "dynamic-bed centre-of-mass motion",
    )

    formal = json.loads(paths["formal_gates"].read_text(encoding="utf-8"))
    max_rayleigh = float(formal.get("maximum_rayleigh_fraction", float("nan")))
    max_hertz = float(formal.get("maximum_hertz_fraction", float("nan")))
    timestep_limit = float(formal.get("runtime_timestep_safety_limit", float("nan")))
    if not (
        formal.get("all_35_formal_case_gates_passed") is True
        and int(formal.get("case_count", 0)) == 35
        and int(formal.get("passed_case_count", 0)) == 35
        and np.isfinite([max_rayleigh, max_hertz, timestep_limit]).all()
        and np.isclose(timestep_limit, 0.1)
        and max_rayleigh <= timestep_limit
        and max_hertz <= timestep_limit
    ):
        raise ValueError("formal runtime time-step matrix gate failed")

    return {
        "baseline_cases": 25,
        "bed_proximity_smaller_size_ratio": float(
            bed_proximity["smaller_df_over_dp"]
        ),
        "bed_proximity_larger_size_ratio": float(
            bed_proximity["larger_df_over_dp"]
        ),
        "bed_proximity_smaller_entry_fraction": float(
            bed_proximity["smaller_entry_fraction"]
        ),
        "bed_proximity_larger_entry_fraction": float(
            bed_proximity["larger_entry_fraction"]
        ),
        "bed_proximity_smaller_penetration_mm": float(
            bed_proximity["smaller_median_maximum_penetration_mm"]
        ),
        "bed_proximity_larger_penetration_mm": float(
            bed_proximity["larger_median_maximum_penetration_mm"]
        ),
        "bed_proximity_smaller_exposure_fraction": float(
            bed_proximity["smaller_median_common_age_proximity_fraction"]
        ),
        "bed_proximity_larger_exposure_fraction": float(
            bed_proximity["larger_median_common_age_proximity_fraction"]
        ),
        "bed_proximity_smaller_clearance_over_df": float(
            bed_proximity["smaller_median_common_age_minimum_clearance_over_df"]
        ),
        "bed_proximity_larger_clearance_over_df": float(
            bed_proximity["larger_median_common_age_minimum_clearance_over_df"]
        ),
        "bed_proximity_smaller_backtracking_fraction": float(
            bed_proximity["smaller_median_inbed_backtracking_fraction"]
        ),
        "bed_proximity_larger_backtracking_fraction": float(
            bed_proximity["larger_median_inbed_backtracking_fraction"]
        ),
        "equal_volume_static_route_ratio": float(
            equal_ratios["static route nominally passable"]
        ),
        "equal_volume_entry_ratio": float(equal_ratios["entered packed section"]),
        "equal_volume_one_dp_ratio": float(equal_ratios["maximum depth >= 1 dp"]),
        "equal_volume_two_dp_ratio": float(equal_ratios["maximum depth >= 2 dp"]),
        "equal_volume_small_reference_reachable_count": int(
            equal_small_reference["reference_reaches_inlet_by_final_count"]
        ),
        "equal_volume_large_reference_reachable_count": int(
            equal_large_reference["reference_reaches_inlet_by_final_count"]
        ),
        "equal_volume_small_age_corrected_entry_fraction": float(
            equal_small_reference["observed_entry_fraction_among_reference_reachable"]
        ),
        "equal_volume_large_age_corrected_entry_fraction": float(
            equal_large_reference["observed_entry_fraction_among_reference_reachable"]
        ),
        "equal_volume_independent_bed_count": int(
            independent_equal_volume["bed_count"]
        ),
        "equal_volume_independent_smaller_entry_percent_min": 100.0 * float(
            independent_metrics["smaller_entry_fraction"]["minimum"]
        ),
        "equal_volume_independent_smaller_entry_percent_max": 100.0 * float(
            independent_metrics["smaller_entry_fraction"]["maximum"]
        ),
        "equal_volume_independent_larger_entry_percent_min": 100.0 * float(
            independent_metrics["larger_entry_fraction"]["minimum"]
        ),
        "equal_volume_independent_larger_entry_percent_max": 100.0 * float(
            independent_metrics["larger_entry_fraction"]["maximum"]
        ),
        "equal_volume_independent_static_route_ratio_min": float(
            independent_metrics["larger_to_smaller_static_route_fraction_ratio"]["minimum"]
        ),
        "equal_volume_independent_static_route_ratio_max": float(
            independent_metrics["larger_to_smaller_static_route_fraction_ratio"]["maximum"]
        ),
        "equal_volume_independent_entry_ratio_min": float(
            independent_metrics["larger_to_smaller_entry_fraction_ratio"]["minimum"]
        ),
        "equal_volume_independent_entry_ratio_max": float(
            independent_metrics["larger_to_smaller_entry_fraction_ratio"]["maximum"]
        ),
        "equal_volume_independent_half_dp_ratio_min": float(
            independent_metrics["larger_to_smaller_half_dp_fraction_ratio"]["minimum"]
        ),
        "equal_volume_independent_half_dp_ratio_max": float(
            independent_metrics["larger_to_smaller_half_dp_fraction_ratio"]["maximum"]
        ),
        "equal_volume_independent_one_dp_ratio_min": float(
            independent_metrics["larger_to_smaller_one_dp_fraction_ratio"]["minimum"]
        ),
        "equal_volume_independent_one_dp_ratio_max": float(
            independent_metrics["larger_to_smaller_one_dp_fraction_ratio"]["maximum"]
        ),
        "equal_volume_independent_static_share_min": float(
            independent_metrics["fraction_total_log_discrimination_static_route"]["minimum"]
        ),
        "equal_volume_independent_static_share_max": float(
            independent_metrics["fraction_total_log_discrimination_static_route"]["maximum"]
        ),
        "equal_volume_independent_static_share_percent_min": 100.0 * float(
            independent_metrics["fraction_total_log_discrimination_static_route"]["minimum"]
        ),
        "equal_volume_independent_static_share_percent_max": 100.0 * float(
            independent_metrics["fraction_total_log_discrimination_static_route"]["maximum"]
        ),
        "equal_volume_independent_inlet_share_min": float(
            independent_metrics["fraction_total_log_discrimination_route_to_entry"]["minimum"]
        ),
        "equal_volume_independent_inlet_share_max": float(
            independent_metrics["fraction_total_log_discrimination_route_to_entry"]["maximum"]
        ),
        "equal_volume_independent_post_entry_share_min": float(
            independent_metrics["fraction_total_log_discrimination_post_entry"]["minimum"]
        ),
        "equal_volume_independent_post_entry_share_max": float(
            independent_metrics["fraction_total_log_discrimination_post_entry"]["maximum"]
        ),
        "equal_volume_independent_post_entry_share_percent_min": 100.0 * float(
            independent_metrics["fraction_total_log_discrimination_post_entry"]["minimum"]
        ),
        "equal_volume_independent_post_entry_share_percent_max": 100.0 * float(
            independent_metrics["fraction_total_log_discrimination_post_entry"]["maximum"]
        ),
        "equal_volume_independent_half_dp_static_share_percent_min": 100.0 * float(
            independent_metrics["fraction_half_dp_log_discrimination_static_route"]["minimum"]
        ),
        "equal_volume_independent_half_dp_static_share_percent_max": 100.0 * float(
            independent_metrics["fraction_half_dp_log_discrimination_static_route"]["maximum"]
        ),
        "equal_volume_independent_half_dp_inlet_share_percent_min": 100.0 * float(
            independent_metrics["fraction_half_dp_log_discrimination_route_to_entry"]["minimum"]
        ),
        "equal_volume_independent_half_dp_inlet_share_percent_max": 100.0 * float(
            independent_metrics["fraction_half_dp_log_discrimination_route_to_entry"]["maximum"]
        ),
        "equal_volume_independent_half_dp_post_entry_share_percent_min": 100.0 * float(
            independent_metrics["fraction_half_dp_log_discrimination_post_entry"]["minimum"]
        ),
        "equal_volume_independent_half_dp_post_entry_share_percent_max": 100.0 * float(
            independent_metrics["fraction_half_dp_log_discrimination_post_entry"]["maximum"]
        ),
        "equal_volume_independent_half_dp_total_log_min": float(
            independent_metrics["total_log_discrimination_to_half_dp"]["minimum"]
        ),
        "equal_volume_independent_half_dp_total_log_max": float(
            independent_metrics["total_log_discrimination_to_half_dp"]["maximum"]
        ),
        "equal_volume_independent_larger_half_dp_count_min": int(
            independent_metrics["larger_half_dp_count"]["minimum"]
        ),
        "equal_volume_independent_larger_half_dp_count_max": int(
            independent_metrics["larger_half_dp_count"]["maximum"]
        ),
        "equal_volume_independent_larger_one_dp_count_min": int(
            independent_metrics["larger_one_dp_count"]["minimum"]
        ),
        "equal_volume_independent_larger_one_dp_count_max": int(
            independent_metrics["larger_one_dp_count"]["maximum"]
        ),
        "equal_volume_ct_in_bed_ratio_min": float(
            ct_ratio_records[
                "small_to_large_in_bed_supplied_volume_fraction_ratio"
            ]["minimum"]
        ),
        "equal_volume_ct_in_bed_ratio_mean": float(
            ct_ratio_records[
                "small_to_large_in_bed_supplied_volume_fraction_ratio"
            ]["mean"]
        ),
        "equal_volume_ct_in_bed_ratio_max": float(
            ct_ratio_records[
                "small_to_large_in_bed_supplied_volume_fraction_ratio"
            ]["maximum"]
        ),
        "equal_volume_ct_in_bed_ratio_sd": float(
            ct_ratio_records[
                "small_to_large_in_bed_supplied_volume_fraction_ratio"
            ]["sample_standard_deviation"]
        ),
        "equal_volume_ct_connectivity_ratio_min": float(
            ct_ratio_records["small_to_large_connectivity_loss_ratio"]["minimum"]
        ),
        "equal_volume_ct_connectivity_ratio_mean": float(
            ct_ratio_records["small_to_large_connectivity_loss_ratio"]["mean"]
        ),
        "equal_volume_ct_connectivity_ratio_max": float(
            ct_ratio_records["small_to_large_connectivity_loss_ratio"]["maximum"]
        ),
        "equal_volume_ct_connectivity_ratio_sd": float(
            ct_ratio_records["small_to_large_connectivity_loss_ratio"]
            ["sample_standard_deviation"]
        ),
        "equal_volume_ct_resistance_ratio_min": float(
            ct_ratio_records[
                "small_to_large_kozeny_carman_resistance_increase_ratio"
            ]["minimum"]
        ),
        "equal_volume_ct_resistance_ratio_mean": float(
            ct_ratio_records[
                "small_to_large_kozeny_carman_resistance_increase_ratio"
            ]["mean"]
        ),
        "equal_volume_ct_resistance_ratio_max": float(
            ct_ratio_records[
                "small_to_large_kozeny_carman_resistance_increase_ratio"
            ]["maximum"]
        ),
        "equal_volume_ct_resistance_ratio_sd": float(
            ct_ratio_records[
                "small_to_large_kozeny_carman_resistance_increase_ratio"
            ]["sample_standard_deviation"]
        ),
        "equal_volume_ct_x90_ratio_min": float(
            ct_ratio_records["small_to_large_porosity_loss_x90_m_ratio"]["minimum"]
        ),
        "equal_volume_ct_x90_ratio_mean": float(
            ct_ratio_records["small_to_large_porosity_loss_x90_m_ratio"]["mean"]
        ),
        "equal_volume_ct_x90_ratio_max": float(
            ct_ratio_records["small_to_large_porosity_loss_x90_m_ratio"]["maximum"]
        ),
        "equal_volume_ct_x90_ratio_sd": float(
            ct_ratio_records["small_to_large_porosity_loss_x90_m_ratio"]
            ["sample_standard_deviation"]
        ),
        "equal_volume_ct_small_within_one_mm_percent_mean": 100.0
        * float(ct_localization["small_fraction_within_1mm"]["mean"]),
        "equal_volume_ct_small_within_one_mm_percent_sd": 100.0
        * float(
            ct_localization["small_fraction_within_1mm"]
            ["sample_standard_deviation"]
        ),
        "equal_volume_ct_large_within_one_mm_percent_mean": 100.0
        * float(ct_localization["large_fraction_within_1mm"]["mean"]),
        "equal_volume_ct_large_within_one_mm_percent_sd": 100.0
        * float(
            ct_localization["large_fraction_within_1mm"]
            ["sample_standard_deviation"]
        ),
        "equal_volume_ct_direct_occupation_percent_min": 100.0
        * float(ct_direct_share["minimum"]),
        "equal_volume_ct_direct_occupation_percent_max": 100.0
        * float(ct_direct_share["maximum"]),
        "equal_volume_ct_isolated_void_percent_min": 100.0
        * (1.0 - float(ct_direct_share["maximum"])),
        "equal_volume_ct_isolated_void_percent_max": 100.0
        * (1.0 - float(ct_direct_share["minimum"])),
        "equal_volume_ct_resolution_small_direct_100_percent": 100.0
        * float(resolution_lookup[(0.1, 100.0)]["direct_occupation_share_of_total"]),
        "equal_volume_ct_resolution_small_direct_50_percent": 100.0
        * float(resolution_lookup[(0.1, 50.0)]["direct_occupation_share_of_total"]),
        "equal_volume_ct_resolution_small_direct_25_percent": 100.0
        * float(resolution_lookup[(0.1, 25.0)]["direct_occupation_share_of_total"]),
        "equal_volume_ct_resolution_large_direct_100_percent": 100.0
        * float(resolution_lookup[(0.2, 100.0)]["direct_occupation_share_of_total"]),
        "equal_volume_ct_resolution_large_direct_50_percent": 100.0
        * float(resolution_lookup[(0.2, 50.0)]["direct_occupation_share_of_total"]),
        "equal_volume_ct_resolution_large_direct_25_percent": 100.0
        * float(resolution_lookup[(0.2, 25.0)]["direct_occupation_share_of_total"]),
        "equal_volume_ct_resolution_max_connectivity_difference": float(
            resolution_differences[
                "absolute_difference_vs_25um_connectivity_loss"
            ]
        ),
        "equal_volume_ct_resolution_max_direct_share_pp": 100.0
        * float(
            resolution_differences[
                "absolute_difference_vs_25um_direct_occupation_share_of_total"
            ]
        ),
        "static_geometry_transfer_auc_min": float(transfer_values[0]),
        "static_geometry_transfer_auc_mean": float(transfer_values[1]),
        "static_geometry_transfer_auc_max": float(transfer_values[2]),
        "static_geometry_transfer_passable_min": float(transfer_passable.min()),
        "static_geometry_transfer_passable_max": float(transfer_passable.max()),
        "static_geometry_transfer_entry_min": float(transfer_entry.min()),
        "static_geometry_transfer_entry_max": float(transfer_entry.max()),
        "static_geometry_transfer_brier_skill_min": float(transfer_brier_skill[0]),
        "static_geometry_transfer_brier_skill_max": float(transfer_brier_skill[2]),
        "cross_bed_entry_delay_min": float(
            cross_entry_ranges["delayed_despite_contact_free_arrival_fraction"]["minimum"]
        ),
        "cross_bed_entry_delay_max": float(
            cross_entry_ranges["delayed_despite_contact_free_arrival_fraction"]["maximum"]
        ),
        "cross_bed_entry_delay_percent_min": 100.0 * float(
            cross_entry_ranges["delayed_despite_contact_free_arrival_fraction"]["minimum"]
        ),
        "cross_bed_entry_delay_percent_max": 100.0 * float(
            cross_entry_ranges["delayed_despite_contact_free_arrival_fraction"]["maximum"]
        ),
        "cross_bed_reference_reachable_percent_min": 100.0 * float(
            cross_entry_ranges["contact_free_reachable_fraction"]["minimum"]
        ),
        "cross_bed_reference_reachable_percent_max": 100.0 * float(
            cross_entry_ranges["contact_free_reachable_fraction"]["maximum"]
        ),
        "cross_bed_entered_percent_min": 100.0 * float(
            cross_entry_ranges["entered_fraction"]["minimum"]
        ),
        "cross_bed_entered_percent_max": 100.0 * float(
            cross_entry_ranges["entered_fraction"]["maximum"]
        ),
        "cross_bed_transverse_path_min": float(transverse_range[0]),
        "cross_bed_transverse_path_max": float(transverse_range[1]),
        "cross_bed_upstream_return_min": float(
            cross_entry_ranges["returned_upstream_fraction_of_entered"]["minimum"]
        ),
        "cross_bed_upstream_return_max": float(
            cross_entry_ranges["returned_upstream_fraction_of_entered"]["maximum"]
        ),
        "cross_bed_upstream_return_percent_min": 100.0 * float(
            cross_entry_ranges["returned_upstream_fraction_of_entered"]["minimum"]
        ),
        "cross_bed_upstream_return_percent_max": 100.0 * float(
            cross_entry_ranges["returned_upstream_fraction_of_entered"]["maximum"]
        ),
        "baseline_btc_min": float(np.min(baseline_values[:, 0])),
        "baseline_btc_max": float(np.max(baseline_values[:, 0])),
        "fdw_btc_spearman_rho": rho,
        "maximum_snapshot_bracket_s": float(np.max(sampling_values[:, 2])),
        "maximum_snapshot_btc_interval_width": float(
            np.max(sampling_values[:, 3])
        ),
        "best_descriptor_model": str(best["model"]),
        "best_descriptor_loocv_rmse": best_rmse,
        "best_descriptor_held_out_size_rmse": best_size_level_rmse,
        "best_descriptor_held_out_velocity_rmse": best_velocity_level_rmse,
        "best_size_transfer_model": grouped_best["size"][0],
        "best_size_transfer_rmse": grouped_best["size"][1],
        "best_velocity_transfer_model": grouped_best["velocity"][0],
        "best_velocity_transfer_rmse": grouped_best["velocity"][1],
        "fdw_descriptor_robustness_verdict": robustness_verdict,
        "max_connectivity_loss": float(np.max(clog_values[:, 0])),
        "max_kc_resistance_increase": float(np.max(clog_values[:, 1] - 1.0)),
        **ct_worst_errors,
        "btc_connectivity_discordant_pairs": separation_values["connectivity"][0],
        "btc_connectivity_comparable_pairs": separation_values["connectivity"][1],
        "btc_local_porosity_discordant_pairs": separation_values["local_porosity"][0],
        "btc_local_porosity_comparable_pairs": separation_values["local_porosity"][1],
        "btc_hydraulic_discordant_pairs": separation_values["hydraulic"][0],
        "btc_hydraulic_comparable_pairs": separation_values["hydraulic"][1],
        "benchmark_nominal_range_normalized_rmse": float(nominal_values[0]),
        "single_orifice_predicted_mean_s": float(validation_values[0]),
        "single_orifice_observed_mean_s": float(validation_values[1]),
        "benchmark_nrmse_limit": float(validation_values[4]),
        "benchmark_nominal_correlation": float(nominal_values[1]),
        "benchmark_nominal_crossing_fraction": float(nominal_values[2]),
        "benchmark_nominal_realized_mass_rate_kg_s": float(nominal_values[3]),
        "benchmark_nominal_radial_total_variation_distance": float(nominal_values[4]),
        "benchmark_nominal_radial_wasserstein_distance_mm": 1000.0
        * float(nominal_values[5]),
        "benchmark_nominal_rmse": float(nominal_values[6]),
        "benchmark_nominal_rmse_digitization_lower": float(nominal_values[7]),
        "benchmark_nominal_rmse_digitization_upper": float(nominal_values[8]),
        "benchmark_nominal_rmse_skill_vs_uniform": float(nominal_values[9]),
        "benchmark_nominal_tv_skill_vs_uniform": float(nominal_values[10]),
        "benchmark_nominal_wasserstein_skill_vs_uniform": float(nominal_values[11]),
        "benchmark_published_calculation_nrmse": float(nominal_values[12]),
        "benchmark_published_calculation_tv": float(nominal_values[13]),
        "benchmark_published_calculation_wasserstein_mm": 1000.0
        * float(nominal_values[14]),
        "benchmark_nominal_mean_radius_mm": float(nominal_values[15]),
        "benchmark_experimental_mean_radius_mm": float(nominal_values[16]),
        "benchmark_published_calculation_mean_radius_mm": float(nominal_values[17]),
        "benchmark_nominal_feed_rate_relative_error": feed_relative_error,
        "benchmark_experiment_agreement_passed": experiment_agreement_passed,
        "benchmark_validation_claim_allowed": experiment_agreement_passed,
        "benchmark_source_normalization_bounded": normalization_bounded,
        "benchmark_rolling_law_resolved": rolling_law_resolved,
        "benchmark_uses_resolved_rolling_law": benchmark_uses_resolved_rolling_law,
        "benchmark_terminal_status": terminal_status,
        "benchmark_corrected_kikuchi_route": corrected_kikuchi_route,
        "benchmark_corrected_route_action": str(corrected_route.get("route", "")),
        "benchmark_external_profile_evidence_status": benchmark_profile_evidence_status,
        "benchmark_profile_stability_passed": bool(
            corrected_route.get("profile_stability_passed", False)
        ),
        "benchmark_bed_treatment_sensitivity_available": bool(
            corrected_route.get("bed_treatment_sensitivity_available", False)
        ),
        "benchmark_post_feed_observation_time_s": terminal_post_feed,
        "benchmark_terminal_recent_crossing_fraction": terminal_recent,
        "benchmark_sample_convergence_nrmse": convergence_nrmse,
        "benchmark_sample_convergence_available": convergence_available,
        "benchmark_source_bed_mode": source_bed_mode,
        "benchmark_nominal_particle_count": nominal_count,
        "benchmark_matched_mode_particle_count": matched_mode_count,
        "benchmark_selected_route_case_count": expected_total,
        "bed_packing_fraction_mean": float(np.mean(bed_metrics[:, 0])),
        "bed_packing_fraction_min": float(np.min(bed_metrics[:, 0])),
        "bed_packing_fraction_max": float(np.max(bed_metrics[:, 0])),
        "bed_packing_fraction_relative_range_pct": float(
            100.0 * np.ptp(bed_metrics[:, 0]) / np.mean(bed_metrics[:, 0])
        ),
        "bed_max_overlap_over_dp": float(np.max(bed_metrics[:, 1])),
        "bed_max_late_q95_incremental_displacement_over_dp": float(np.max(bed_metrics[:, 2])),
        "bed_max_final_rms_speed_m_s": float(np.max(bed_metrics[:, 3])),
        "bed_coordination_mean": float(np.mean(bed_structure_values[:, 1])),
        "bed_coordination_min": float(np.min(bed_structure_values[:, 1])),
        "bed_coordination_max": float(np.max(bed_structure_values[:, 1])),
        "bed_coordination_relative_range_pct": float(
            100.0 * np.ptp(bed_structure_values[:, 1]) / np.mean(bed_structure_values[:, 1])
        ),
        "bed_rdf_first_peak_mean": float(np.mean(bed_structure_values[:, 2])),
        "bed_rdf_first_peak_min": float(np.min(bed_structure_values[:, 2])),
        "bed_rdf_first_peak_max": float(np.max(bed_structure_values[:, 2])),
        "bed_fabric_anisotropy_mean": float(np.mean(bed_structure_values[:, 3])),
        "bed_fabric_anisotropy_min": float(np.min(bed_structure_values[:, 3])),
        "bed_fabric_anisotropy_max": float(np.max(bed_structure_values[:, 3])),
        "delaunay_tetrahedra": int(delaunay["delaunay_tetrahedra"]),
        "delaunay_bulk_faces": int(delaunay["bulk_faces"]),
        "delaunay_p01_throat_diameter_ratio": p01_throat_diameter_ratio,
        "delaunay_transport_passable_fraction_min": float(
            np.min(transport_access_values[:, 0])
        ),
        "delaunay_transport_passable_fraction_max": float(
            np.max(transport_access_values[:, 0])
        ),
        "delaunay_transport_accessible_volume_min": float(
            np.min(transport_access_values[:, 1])
        ),
        "finite_re_max_abs_delta_btc": finite_btc,
        "finite_re_correction_median_min": float(np.min(finite_term_values[:, 0])),
        "finite_re_correction_median_max": float(np.max(finite_term_values[:, 0])),
        "finite_re_correction_q90_max": float(np.max(finite_term_values[:, 1])),
        "finite_re_max_abs_relative_rmst": finite_rmst,
        "finite_re_identity_informative_cases": finite_sensitivity[2],
        "finite_re_min_crossing_id_jaccard": finite_sensitivity[3],
        "finite_re_common_time_informative_cases": finite_sensitivity[4],
        "finite_re_max_common_crossing_time_median_abs_s": finite_sensitivity[5],
        "vector_stokes_max_abs_delta_btc": vector_btc,
        "vector_drag_ratio_median_min": float(np.min(vector_term_values[:, 0])),
        "vector_drag_ratio_median_max": float(np.max(vector_term_values[:, 0])),
        "vector_drag_ratio_q90_max": float(np.max(vector_term_values[:, 1])),
        "vector_fraction_transverse_gt_axial_max": float(
            np.max(vector_term_values[:, 2])
        ),
        "vector_drag_weight_median_min": float(np.min(vector_term_values[:, 3])),
        "vector_drag_weight_median_max": float(np.max(vector_term_values[:, 3])),
        "vector_fraction_transverse_gt_weight_min": float(
            np.min(vector_term_values[:, 4])
        ),
        "vector_fraction_transverse_gt_weight_max": float(
            np.max(vector_term_values[:, 4])
        ),
        "vector_stokes_max_abs_relative_rmst": vector_rmst,
        "vector_stokes_identity_informative_cases": vector_sensitivity[2],
        "vector_stokes_min_crossing_id_jaccard": vector_sensitivity[3],
        "vector_stokes_common_time_informative_cases": vector_sensitivity[4],
        "vector_stokes_max_common_crossing_time_median_abs_s": vector_sensitivity[5],
        "dynamic_bed_max_abs_delta_btc": dynamic_btc,
        "dynamic_bed_max_abs_relative_rmst": dynamic_rmst,
        "dynamic_bed_identity_informative_cases": dynamic_sensitivity[2],
        "dynamic_bed_min_crossing_id_jaccard": dynamic_sensitivity[3],
        "dynamic_bed_common_time_informative_cases": dynamic_sensitivity[4],
        "dynamic_bed_max_common_crossing_time_median_abs_s": dynamic_sensitivity[5],
        "dynamic_bed_max_rms_displacement_over_dp": float(np.max(dynamic_motion_values[:, 0])),
        "dynamic_bed_max_q95_displacement_over_dp": float(np.max(dynamic_motion_values[:, 1])),
        "dynamic_bed_max_displacement_over_dp": float(np.max(dynamic_motion_values[:, 2])),
        "dynamic_bed_max_component_rms_displacement_over_dp": float(
            np.max(dynamic_component_rms_values)
        ),
        "dynamic_bed_max_abs_center_of_mass_shift_over_dp": float(
            np.max(np.abs(dynamic_center_of_mass_values))
        ),
        **landmark_values,
        "maximum_runtime_rayleigh_fraction": max_rayleigh,
        "maximum_runtime_hertz_fraction": max_hertz,
        "maximum_sampled_speed_m_s": maximum_sampled_speed,
        "maximum_speed_to_carrier_ratio": maximum_speed_ratio,
        "maximum_speed_run_id": maximum_speed_run_id,
        "cases_speed_above_carrier": cases_speed_above_carrier,
        "nominal_axial_slip_reynolds_min": float(slip_values[0]),
        "nominal_axial_slip_reynolds_max": float(slip_values[1]),
        "maximum_dump_sampled_axial_slip_reynolds": float(slip_values[2]),
        "maximum_slip_reynolds_run_id": str(slip_reynolds["maximum_run_id"]),
        **route_values,
    }


def render_macros(values: dict[str, object]) -> str:
    """Render deterministic LaTeX commands for audited scalar results."""
    numeric_formats = {
        "RescueBaselineCases": ("baseline_cases", "d"),
        "RescueBedProximitySmallerSizeRatio": ("bed_proximity_smaller_size_ratio", ".2f"),
        "RescueBedProximityLargerSizeRatio": ("bed_proximity_larger_size_ratio", ".2f"),
        "RescueBedProximitySmallerEntryFraction": ("bed_proximity_smaller_entry_fraction", ".3f"),
        "RescueBedProximityLargerEntryFraction": ("bed_proximity_larger_entry_fraction", ".3f"),
        "RescueBedProximitySmallerPenetration": ("bed_proximity_smaller_penetration_mm", ".3f"),
        "RescueBedProximityLargerPenetration": ("bed_proximity_larger_penetration_mm", ".3f"),
        "RescueBedProximitySmallerExposure": ("bed_proximity_smaller_exposure_fraction", ".3f"),
        "RescueBedProximityLargerExposure": ("bed_proximity_larger_exposure_fraction", ".3f"),
        "RescueBedProximitySmallerClearance": ("bed_proximity_smaller_clearance_over_df", ".3f"),
        "RescueBedProximityLargerClearance": ("bed_proximity_larger_clearance_over_df", ".3f"),
        "RescueBedProximitySmallerBacktracking": ("bed_proximity_smaller_backtracking_fraction", ".4f"),
        "RescueBedProximityLargerBacktracking": ("bed_proximity_larger_backtracking_fraction", ".5f"),
        "RescueEqualVolumeStaticRouteRatio": ("equal_volume_static_route_ratio", ".5f"),
        "RescueEqualVolumeEntryRatio": ("equal_volume_entry_ratio", ".5f"),
        "RescueEqualVolumeOneDpRatio": ("equal_volume_one_dp_ratio", ".5f"),
        "RescueEqualVolumeTwoDpRatio": ("equal_volume_two_dp_ratio", ".5f"),
        "RescueEqualVolumeSmallReferenceReachable": ("equal_volume_small_reference_reachable_count", "d"),
        "RescueEqualVolumeLargeReferenceReachable": ("equal_volume_large_reference_reachable_count", "d"),
        "RescueEqualVolumeSmallAgeCorrectedEntry": ("equal_volume_small_age_corrected_entry_fraction", ".5f"),
        "RescueEqualVolumeLargeAgeCorrectedEntry": ("equal_volume_large_age_corrected_entry_fraction", ".5f"),
        "RescueEqualVolumeIndependentBedCount": ("equal_volume_independent_bed_count", "d"),
        "RescueEqualVolumeIndependentSmallerEntryPercentMin": ("equal_volume_independent_smaller_entry_percent_min", ".2f"),
        "RescueEqualVolumeIndependentSmallerEntryPercentMax": ("equal_volume_independent_smaller_entry_percent_max", ".2f"),
        "RescueEqualVolumeIndependentLargerEntryPercentMin": ("equal_volume_independent_larger_entry_percent_min", ".2f"),
        "RescueEqualVolumeIndependentLargerEntryPercentMax": ("equal_volume_independent_larger_entry_percent_max", ".2f"),
        "RescueEqualVolumeIndependentStaticRouteRatioMin": ("equal_volume_independent_static_route_ratio_min", ".5f"),
        "RescueEqualVolumeIndependentStaticRouteRatioMax": ("equal_volume_independent_static_route_ratio_max", ".5f"),
        "RescueEqualVolumeIndependentEntryRatioMin": ("equal_volume_independent_entry_ratio_min", ".5f"),
        "RescueEqualVolumeIndependentEntryRatioMax": ("equal_volume_independent_entry_ratio_max", ".5f"),
        "RescueEqualVolumeIndependentHalfDpRatioMin": ("equal_volume_independent_half_dp_ratio_min", ".5f"),
        "RescueEqualVolumeIndependentHalfDpRatioMax": ("equal_volume_independent_half_dp_ratio_max", ".5f"),
        "RescueEqualVolumeIndependentOneDpRatioMin": ("equal_volume_independent_one_dp_ratio_min", ".5f"),
        "RescueEqualVolumeIndependentOneDpRatioMax": ("equal_volume_independent_one_dp_ratio_max", ".5f"),
        "RescueEqualVolumeIndependentStaticShareMin": ("equal_volume_independent_static_share_min", ".5f"),
        "RescueEqualVolumeIndependentStaticShareMax": ("equal_volume_independent_static_share_max", ".5f"),
        "RescueEqualVolumeIndependentStaticSharePercentMin": ("equal_volume_independent_static_share_percent_min", ".2f"),
        "RescueEqualVolumeIndependentStaticSharePercentMax": ("equal_volume_independent_static_share_percent_max", ".2f"),
        "RescueEqualVolumeIndependentInletShareMin": ("equal_volume_independent_inlet_share_min", ".5f"),
        "RescueEqualVolumeIndependentInletShareMax": ("equal_volume_independent_inlet_share_max", ".5f"),
        "RescueEqualVolumeIndependentPostEntryShareMin": ("equal_volume_independent_post_entry_share_min", ".5f"),
        "RescueEqualVolumeIndependentPostEntryShareMax": ("equal_volume_independent_post_entry_share_max", ".5f"),
        "RescueEqualVolumeIndependentPostEntrySharePercentMin": ("equal_volume_independent_post_entry_share_percent_min", ".2f"),
        "RescueEqualVolumeIndependentPostEntrySharePercentMax": ("equal_volume_independent_post_entry_share_percent_max", ".2f"),
        "RescueEqualVolumeIndependentHalfDpStaticSharePercentMin": ("equal_volume_independent_half_dp_static_share_percent_min", ".2f"),
        "RescueEqualVolumeIndependentHalfDpStaticSharePercentMax": ("equal_volume_independent_half_dp_static_share_percent_max", ".2f"),
        "RescueEqualVolumeIndependentHalfDpInletSharePercentMin": ("equal_volume_independent_half_dp_inlet_share_percent_min", ".2f"),
        "RescueEqualVolumeIndependentHalfDpInletSharePercentMax": ("equal_volume_independent_half_dp_inlet_share_percent_max", ".2f"),
        "RescueEqualVolumeIndependentHalfDpPostEntrySharePercentMin": ("equal_volume_independent_half_dp_post_entry_share_percent_min", ".2f"),
        "RescueEqualVolumeIndependentHalfDpPostEntrySharePercentMax": ("equal_volume_independent_half_dp_post_entry_share_percent_max", ".2f"),
        "RescueEqualVolumeIndependentHalfDpTotalLogMin": ("equal_volume_independent_half_dp_total_log_min", ".4f"),
        "RescueEqualVolumeIndependentHalfDpTotalLogMax": ("equal_volume_independent_half_dp_total_log_max", ".4f"),
        "RescueEqualVolumeIndependentLargerHalfDpCountMin": ("equal_volume_independent_larger_half_dp_count_min", "d"),
        "RescueEqualVolumeIndependentLargerHalfDpCountMax": ("equal_volume_independent_larger_half_dp_count_max", "d"),
        "RescueEqualVolumeIndependentLargerOneDpCountMin": ("equal_volume_independent_larger_one_dp_count_min", "d"),
        "RescueEqualVolumeIndependentLargerOneDpCountMax": ("equal_volume_independent_larger_one_dp_count_max", "d"),
        "RescueEqualVolumeCTInBedRatioMin": ("equal_volume_ct_in_bed_ratio_min", ".3f"),
        "RescueEqualVolumeCTInBedRatioMean": ("equal_volume_ct_in_bed_ratio_mean", ".3f"),
        "RescueEqualVolumeCTInBedRatioMax": ("equal_volume_ct_in_bed_ratio_max", ".3f"),
        "RescueEqualVolumeCTInBedRatioSD": ("equal_volume_ct_in_bed_ratio_sd", ".3f"),
        "RescueEqualVolumeCTConnectivityRatioMin": ("equal_volume_ct_connectivity_ratio_min", ".3f"),
        "RescueEqualVolumeCTConnectivityRatioMean": ("equal_volume_ct_connectivity_ratio_mean", ".3f"),
        "RescueEqualVolumeCTConnectivityRatioMax": ("equal_volume_ct_connectivity_ratio_max", ".3f"),
        "RescueEqualVolumeCTConnectivityRatioSD": ("equal_volume_ct_connectivity_ratio_sd", ".3f"),
        "RescueEqualVolumeCTResistanceRatioMin": ("equal_volume_ct_resistance_ratio_min", ".3f"),
        "RescueEqualVolumeCTResistanceRatioMean": ("equal_volume_ct_resistance_ratio_mean", ".3f"),
        "RescueEqualVolumeCTResistanceRatioMax": ("equal_volume_ct_resistance_ratio_max", ".3f"),
        "RescueEqualVolumeCTResistanceRatioSD": ("equal_volume_ct_resistance_ratio_sd", ".3f"),
        "RescueEqualVolumeCTXNinetyRatioMin": ("equal_volume_ct_x90_ratio_min", ".3f"),
        "RescueEqualVolumeCTXNinetyRatioMean": ("equal_volume_ct_x90_ratio_mean", ".3f"),
        "RescueEqualVolumeCTXNinetyRatioMax": ("equal_volume_ct_x90_ratio_max", ".3f"),
        "RescueEqualVolumeCTXNinetyRatioSD": ("equal_volume_ct_x90_ratio_sd", ".3f"),
        "RescueEqualVolumeCTSmallWithinOneMmPercentMean": ("equal_volume_ct_small_within_one_mm_percent_mean", ".2f"),
        "RescueEqualVolumeCTSmallWithinOneMmPercentSD": ("equal_volume_ct_small_within_one_mm_percent_sd", ".2f"),
        "RescueEqualVolumeCTLargeWithinOneMmPercentMean": ("equal_volume_ct_large_within_one_mm_percent_mean", ".2f"),
        "RescueEqualVolumeCTLargeWithinOneMmPercentSD": ("equal_volume_ct_large_within_one_mm_percent_sd", ".2f"),
        "RescueEqualVolumeCTDirectOccupationPercentMin": (
            "equal_volume_ct_direct_occupation_percent_min", ".2f"
        ),
        "RescueEqualVolumeCTDirectOccupationPercentMax": (
            "equal_volume_ct_direct_occupation_percent_max", ".2f"
        ),
        "RescueEqualVolumeCTIsolatedVoidPercentMin": (
            "equal_volume_ct_isolated_void_percent_min", ".2f"
        ),
        "RescueEqualVolumeCTIsolatedVoidPercentMax": (
            "equal_volume_ct_isolated_void_percent_max", ".2f"
        ),
        "RescueEqualVolumeCTResolutionSmallDirectOneHundredPercent": (
            "equal_volume_ct_resolution_small_direct_100_percent", ".2f"
        ),
        "RescueEqualVolumeCTResolutionSmallDirectFiftyPercent": (
            "equal_volume_ct_resolution_small_direct_50_percent", ".2f"
        ),
        "RescueEqualVolumeCTResolutionSmallDirectTwentyFivePercent": (
            "equal_volume_ct_resolution_small_direct_25_percent", ".2f"
        ),
        "RescueEqualVolumeCTResolutionLargeDirectOneHundredPercent": (
            "equal_volume_ct_resolution_large_direct_100_percent", ".2f"
        ),
        "RescueEqualVolumeCTResolutionLargeDirectFiftyPercent": (
            "equal_volume_ct_resolution_large_direct_50_percent", ".2f"
        ),
        "RescueEqualVolumeCTResolutionLargeDirectTwentyFivePercent": (
            "equal_volume_ct_resolution_large_direct_25_percent", ".2f"
        ),
        "RescueEqualVolumeCTResolutionMaxConnectivityDifference": (
            "equal_volume_ct_resolution_max_connectivity_difference", ".2e"
        ),
        "RescueEqualVolumeCTResolutionMaxDirectSharePP": (
            "equal_volume_ct_resolution_max_direct_share_pp", ".3f"
        ),
        "RescueStaticGeometryTransferAUCMin": ("static_geometry_transfer_auc_min", ".5f"),
        "RescueStaticGeometryTransferAUCMean": ("static_geometry_transfer_auc_mean", ".5f"),
        "RescueStaticGeometryTransferAUCMax": ("static_geometry_transfer_auc_max", ".5f"),
        "RescueStaticGeometryTransferPassableMin": ("static_geometry_transfer_passable_min", ".5f"),
        "RescueStaticGeometryTransferPassableMax": ("static_geometry_transfer_passable_max", ".5f"),
        "RescueStaticGeometryTransferEntryMin": ("static_geometry_transfer_entry_min", ".5f"),
        "RescueStaticGeometryTransferEntryMax": ("static_geometry_transfer_entry_max", ".5f"),
        "RescueStaticGeometryTransferBrierSkillMin": ("static_geometry_transfer_brier_skill_min", ".5f"),
        "RescueStaticGeometryTransferBrierSkillMax": ("static_geometry_transfer_brier_skill_max", ".5f"),
        "RescueCrossBedEntryDelayMin": ("cross_bed_entry_delay_min", ".5f"),
        "RescueCrossBedEntryDelayMax": ("cross_bed_entry_delay_max", ".5f"),
        "RescueCrossBedEntryDelayPercentMin": ("cross_bed_entry_delay_percent_min", ".2f"),
        "RescueCrossBedEntryDelayPercentMax": ("cross_bed_entry_delay_percent_max", ".2f"),
        "RescueCrossBedReferenceReachablePercentMin": ("cross_bed_reference_reachable_percent_min", ".2f"),
        "RescueCrossBedReferenceReachablePercentMax": ("cross_bed_reference_reachable_percent_max", ".2f"),
        "RescueCrossBedEnteredPercentMin": ("cross_bed_entered_percent_min", ".2f"),
        "RescueCrossBedEnteredPercentMax": ("cross_bed_entered_percent_max", ".2f"),
        "RescueCrossBedTransversePathMin": ("cross_bed_transverse_path_min", ".5f"),
        "RescueCrossBedTransversePathMax": ("cross_bed_transverse_path_max", ".5f"),
        "RescueCrossBedUpstreamReturnMin": ("cross_bed_upstream_return_min", ".5f"),
        "RescueCrossBedUpstreamReturnMax": ("cross_bed_upstream_return_max", ".5f"),
        "RescueCrossBedUpstreamReturnPercentMin": ("cross_bed_upstream_return_percent_min", ".2f"),
        "RescueCrossBedUpstreamReturnPercentMax": ("cross_bed_upstream_return_percent_max", ".2f"),
        "RescueBaselineBTCMin": ("baseline_btc_min", ".5f"),
        "RescueBaselineBTCMax": ("baseline_btc_max", ".5f"),
        "RescueFdWBTCSpearman": ("fdw_btc_spearman_rho", ".4f"),
        "RescueMaxSnapshotBracket": ("maximum_snapshot_bracket_s", ".6f"),
        "RescueMaxSnapshotBTCInterval": (
            "maximum_snapshot_btc_interval_width",
            ".5f",
        ),
        "RescueBestDescriptorLOOCVRMSE": ("best_descriptor_loocv_rmse", ".5f"),
        "RescueBestDescriptorHeldOutSizeRMSE": ("best_descriptor_held_out_size_rmse", ".5f"),
        "RescueBestDescriptorHeldOutVelocityRMSE": ("best_descriptor_held_out_velocity_rmse", ".5f"),
        "RescueBestSizeTransferRMSE": ("best_size_transfer_rmse", ".5f"),
        "RescueBestVelocityTransferRMSE": ("best_velocity_transfer_rmse", ".5f"),
        "RescueMaxConnectivityLoss": ("max_connectivity_loss", ".5f"),
        "RescueMaxKCResistanceIncrease": ("max_kc_resistance_increase", ".5f"),
        "RescueCTMaxGlobalPorosityError": ("ct_max_global_porosity_error", ".5f"),
        "RescueCTMaxConnectivityLossError": ("ct_max_connectivity_loss_error", ".5f"),
        "RescueCTMaxMeanLocalPorosityLossError": ("ct_max_mean_local_porosity_loss_error", ".5f"),
        "RescueCTMaxLocalPorosityLossError": ("ct_max_local_porosity_loss_error", ".5f"),
        "RescueCTMaxAxialConnectedAreaLossError": ("ct_max_axial_connected_area_loss_error", ".5f"),
        "RescueCTBottleneckConnectedAreaLossError": ("ct_bottleneck_connected_area_loss_error", ".5f"),
        "RescueCTMaxKCResistanceRatioError": ("ct_max_kc_resistance_ratio_error", ".5f"),
        "RescueBTCConnectivityDiscordantPairs": ("btc_connectivity_discordant_pairs", "d"),
        "RescueBTCConnectivityComparablePairs": ("btc_connectivity_comparable_pairs", "d"),
        "RescueBTCLocalPorosityDiscordantPairs": ("btc_local_porosity_discordant_pairs", "d"),
        "RescueBTCLocalPorosityComparablePairs": ("btc_local_porosity_comparable_pairs", "d"),
        "RescueBTCHydraulicDiscordantPairs": ("btc_hydraulic_discordant_pairs", "d"),
        "RescueBTCHydraulicComparablePairs": ("btc_hydraulic_comparable_pairs", "d"),
        "RescueBenchmarkNRMSE": ("benchmark_nominal_range_normalized_rmse", ".4f"),
        "RescueSingleOrificePredictedMeanS": (
            "single_orifice_predicted_mean_s", ".4f"
        ),
        "RescueSingleOrificeObservedMeanS": (
            "single_orifice_observed_mean_s", ".4f"
        ),
        "RescueBenchmarkNRMSELimit": ("benchmark_nrmse_limit", ".2f"),
        "RescueBenchmarkRMSE": ("benchmark_nominal_rmse", ".4f"),
        "RescueBenchmarkRMSEDigitizationLower": (
            "benchmark_nominal_rmse_digitization_lower",
            ".4f",
        ),
        "RescueBenchmarkRMSEDigitizationUpper": (
            "benchmark_nominal_rmse_digitization_upper",
            ".4f",
        ),
        "RescueBenchmarkCorrelation": ("benchmark_nominal_correlation", ".4f"),
        "RescueBenchmarkCrossingFraction": ("benchmark_nominal_crossing_fraction", ".4f"),
        "RescueBenchmarkRealizedMassRate": ("benchmark_nominal_realized_mass_rate_kg_s", ".6f"),
        "RescueBenchmarkRadialTotalVariation": (
            "benchmark_nominal_radial_total_variation_distance",
            ".4f",
        ),
        "RescueBenchmarkRadialWassersteinMM": (
            "benchmark_nominal_radial_wasserstein_distance_mm",
            ".4f",
        ),
        "RescueBenchmarkFeedRateRelativeError": ("benchmark_nominal_feed_rate_relative_error", ".4f"),
        "RescueBenchmarkPostFeedTime": (
            "benchmark_post_feed_observation_time_s",
            ".4f",
        ),
        "RescueBenchmarkRecentCrossingFraction": (
            "benchmark_terminal_recent_crossing_fraction",
            ".4f",
        ),
        "RescueBenchmarkRMSESkillVsUniform": (
            "benchmark_nominal_rmse_skill_vs_uniform",
            ".4f",
        ),
        "RescueBenchmarkTVSkillVsUniform": (
            "benchmark_nominal_tv_skill_vs_uniform",
            ".4f",
        ),
        "RescueBenchmarkWassersteinSkillVsUniform": (
            "benchmark_nominal_wasserstein_skill_vs_uniform",
            ".4f",
        ),
        "RescueBenchmarkPublishedCalculationNRMSE": (
            "benchmark_published_calculation_nrmse",
            ".4f",
        ),
        "RescueBenchmarkPublishedCalculationTV": (
            "benchmark_published_calculation_tv",
            ".4f",
        ),
        "RescueBenchmarkPublishedCalculationWassersteinMM": (
            "benchmark_published_calculation_wasserstein_mm",
            ".4f",
        ),
        "RescueBenchmarkMeanRadiusMM": (
            "benchmark_nominal_mean_radius_mm",
            ".4f",
        ),
        "RescueBenchmarkExperimentalMeanRadiusMM": (
            "benchmark_experimental_mean_radius_mm",
            ".4f",
        ),
        "RescueBenchmarkPublishedCalculationMeanRadiusMM": (
            "benchmark_published_calculation_mean_radius_mm",
            ".4f",
        ),
        "RescueBenchmarkPostFeedTime": ("benchmark_post_feed_observation_time_s", ".4f"),
        "RescueBenchmarkSampleConvergenceNRMSE": ("benchmark_sample_convergence_nrmse", ".4f"),
        "RescueBedPackingFractionMean": ("bed_packing_fraction_mean", ".5f"),
        "RescueBedPackingFractionMin": ("bed_packing_fraction_min", ".5f"),
        "RescueBedPackingFractionMax": ("bed_packing_fraction_max", ".5f"),
        "RescueBedPackingRelativeRangePct": (
            "bed_packing_fraction_relative_range_pct", ".4f"
        ),
        "RescueBedMaxOverlap": ("bed_max_overlap_over_dp", ".6f"),
        "RescueBedMaxLateQNinetyFiveIncrement": ("bed_max_late_q95_incremental_displacement_over_dp", ".6f"),
        "RescueBedMaxFinalRMSSpeed": ("bed_max_final_rms_speed_m_s", ".6f"),
        "RescueBedCoordinationMean": ("bed_coordination_mean", ".5f"),
        "RescueBedCoordinationMin": ("bed_coordination_min", ".5f"),
        "RescueBedCoordinationMax": ("bed_coordination_max", ".5f"),
        "RescueBedCoordinationRelativeRangePct": (
            "bed_coordination_relative_range_pct", ".3f"
        ),
        "RescueBedRDFFirstPeakMean": ("bed_rdf_first_peak_mean", ".4f"),
        "RescueBedRDFFirstPeakMin": ("bed_rdf_first_peak_min", ".4f"),
        "RescueBedRDFFirstPeakMax": ("bed_rdf_first_peak_max", ".4f"),
        "RescueBedFabricAnisotropyMean": ("bed_fabric_anisotropy_mean", ".4f"),
        "RescueBedFabricAnisotropyMin": ("bed_fabric_anisotropy_min", ".4f"),
        "RescueBedFabricAnisotropyMax": ("bed_fabric_anisotropy_max", ".4f"),
        "RescueDelaunayTetrahedra": ("delaunay_tetrahedra", "d"),
        "RescueDelaunayBulkFaces": ("delaunay_bulk_faces", "d"),
        "RescueDelaunayPOneThroatDiameter": (
            "delaunay_p01_throat_diameter_ratio",
            ".4f",
        ),
        "RescueDelaunayPassableMin": ("delaunay_transport_passable_fraction_min", ".5f"),
        "RescueDelaunayPassableMax": ("delaunay_transport_passable_fraction_max", ".5f"),
        "RescueDelaunayAccessibleVolumeMin": ("delaunay_transport_accessible_volume_min", ".5f"),
        "RescueFiniteReMaxDeltaBTC": ("finite_re_max_abs_delta_btc", ".5f"),
        "RescueFiniteReCorrectionMedianMin": ("finite_re_correction_median_min", ".4f"),
        "RescueFiniteReCorrectionMedianMax": ("finite_re_correction_median_max", ".4f"),
        "RescueFiniteReCorrectionQNinetyMax": ("finite_re_correction_q90_max", ".4f"),
        "RescueFiniteReMaxRelativeRMST": ("finite_re_max_abs_relative_rmst", ".5f"),
        "RescueVectorMaxDeltaBTC": ("vector_stokes_max_abs_delta_btc", ".5f"),
        "RescueVectorDragRatioMedianMin": ("vector_drag_ratio_median_min", ".4f"),
        "RescueVectorDragRatioMedianMax": ("vector_drag_ratio_median_max", ".4f"),
        "RescueVectorDragRatioQNinetyMax": ("vector_drag_ratio_q90_max", ".4f"),
        "RescueVectorFractionTransverseGtAxialMax": ("vector_fraction_transverse_gt_axial_max", ".4f"),
        "RescueVectorDragWeightMedianMin": ("vector_drag_weight_median_min", ".4f"),
        "RescueVectorDragWeightMedianMax": ("vector_drag_weight_median_max", ".4f"),
        "RescueVectorFractionTransverseGtWeightMin": (
            "vector_fraction_transverse_gt_weight_min", ".4f"
        ),
        "RescueVectorFractionTransverseGtWeightMax": (
            "vector_fraction_transverse_gt_weight_max", ".4f"
        ),
        "RescueVectorMaxRelativeRMST": ("vector_stokes_max_abs_relative_rmst", ".5f"),
        "RescueDynamicBedMaxDeltaBTC": ("dynamic_bed_max_abs_delta_btc", ".5f"),
        "RescueDynamicBedMaxRelativeRMST": ("dynamic_bed_max_abs_relative_rmst", ".5f"),
        "RescueDynamicBedMaxRMSDisplacement": ("dynamic_bed_max_rms_displacement_over_dp", ".5f"),
        "RescueDynamicBedMaxQNinetyFiveDisplacement": ("dynamic_bed_max_q95_displacement_over_dp", ".5f"),
        "RescueDynamicBedMaxDisplacement": ("dynamic_bed_max_displacement_over_dp", ".5f"),
        "RescueDynamicBedMaxComponentRMSDisplacement": ("dynamic_bed_max_component_rms_displacement_over_dp", ".5f"),
        "RescueDynamicBedMaxCOMShift": ("dynamic_bed_max_abs_center_of_mass_shift_over_dp", ".5f"),
        "RescueMaxRuntimeRayleighFraction": ("maximum_runtime_rayleigh_fraction", ".6f"),
        "RescueMaxRuntimeHertzFraction": ("maximum_runtime_hertz_fraction", ".6f"),
        "RescueMaxSampledSpeed": ("maximum_sampled_speed_m_s", ".5f"),
        "RescueMaxSpeedToCarrierRatio": ("maximum_speed_to_carrier_ratio", ".5f"),
        "RescueNominalSlipReMin": ("nominal_axial_slip_reynolds_min", ".4f"),
        "RescueNominalSlipReMax": ("nominal_axial_slip_reynolds_max", ".4f"),
        "RescueMaxSampledSlipRe": ("maximum_dump_sampled_axial_slip_reynolds", ".4f"),
        "RescueCasesSpeedAboveCarrier": ("cases_speed_above_carrier", "d"),
    }
    lines = ["% Auto-generated from audited Paper 1 evidence. Do not edit manually."]
    for macro, (key, spec) in numeric_formats.items():
        lines.append(f"\\newcommand{{\\{macro}}}{{{format(values[key], spec)}}}")
    model = model_display_name(str(values["best_descriptor_model"]))
    lines.append(f"\\newcommand{{\\RescueBestDescriptorModel}}{{{model}}}")
    size_model = model_display_name(str(values["best_size_transfer_model"]))
    velocity_model = model_display_name(str(values["best_velocity_transfer_model"]))
    lines.append(f"\\newcommand{{\\RescueBestSizeTransferModel}}{{{size_model}}}")
    lines.append(f"\\newcommand{{\\RescueBestVelocityTransferModel}}{{{velocity_model}}}")
    verdict_text = {
        "uniform_winner": "a uniform four-mode winner",
        "competitive_not_uniform": "competitive but not uniformly best",
        "not_supported_as_robust_index": (
            "insufficient to support a robust standalone index"
        ),
    }[str(values["fdw_descriptor_robustness_verdict"])]
    lines.append(
        f"\\newcommand{{\\RescueFdWRobustnessVerdict}}{{{verdict_text}}}"
    )
    benchmark_mode = latex_text(str(values["benchmark_source_bed_mode"]))
    lines.append(
        f"\\newcommand{{\\RescueBenchmarkSourceBedMode}}{{{benchmark_mode}}}"
    )
    benchmark_agreement = (
        "yes" if bool(values["benchmark_experiment_agreement_passed"]) else "no"
    )
    terminal_status = latex_text(str(values["benchmark_terminal_status"]))
    lines.append(
        f"\\newcommand{{\\RescueBenchmarkAgreementPassed}}{{{benchmark_agreement}}}"
    )
    lines.append(
        f"\\newcommand{{\\RescueBenchmarkTerminalStatus}}{{{terminal_status}}}"
    )
    profile_status = latex_text(
        str(values.get("benchmark_external_profile_evidence_status", ""))
    )
    lines.append(
        f"\\newcommand{{\\RescueBenchmarkProfileEvidenceStatus}}{{{profile_status}}}"
    )
    lines.append(
        "\\newcommand{\\RescuePrincipalDragModel}{"
        + latex_text(str(values["principal_drag_model"]))
        + "}"
    )
    lines.append(
        "\\newcommand{\\RescuePrincipalBedTreatment}{"
        + latex_text(str(values["principal_bed_treatment"]))
        + "}"
    )
    lines.append(
        "\\newcommand{\\RescueModelFormRoute}{"
        + latex_text(str(values["model_form_route"]).replace("_", " "))
        + "}"
    )
    speed_run = latex_text(str(values["maximum_speed_run_id"]))
    lines.append(f"\\newcommand{{\\RescueMaxSpeedRunID}}{{\\texttt{{{speed_run}}}}}")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Validate evidence, write macros, and record cryptographic provenance."""
    args = parse_args()
    wall_void_bed_sensitivity = (
        Path(args.wall_void_bed_sensitivity).resolve()
        if args.wall_void_bed_sensitivity
        else Path(args.wall_void_area_enrichment).resolve().with_name(
            "open_outlet_wall_void_three_bed_sensitivity.json"
        )
    )
    paths = {
        "baseline": Path(args.baseline).resolve(),
        "claims": Path(args.claims).resolve(),
        "clogging": Path(args.clogging).resolve(),
        "separation": Path(args.separation).resolve(),
        "benchmark": Path(args.benchmark).resolve(),
        "validation_summary": Path(args.validation_summary).resolve(),
        "benchmark_convergence": Path(args.benchmark_convergence).resolve(),
        "benchmark_terminal_decision": Path(args.benchmark_terminal_decision).resolve(),
        "bed_equilibrium": Path(args.bed_equilibrium).resolve(),
        "bed_structure": Path(args.bed_structure).resolve(),
        "delaunay_metrics": Path(args.delaunay_metrics).resolve(),
        "delaunay_accessibility": Path(args.delaunay_accessibility).resolve(),
        "ct_convergence": Path(args.ct_convergence).resolve(),
        "finite_re": Path(args.finite_re).resolve(),
        "finite_re_terms": Path(args.finite_re_terms).resolve(),
        "finite_re_landmark": Path(args.finite_re_landmark).resolve(),
        "vector_stokes": Path(args.vector_stokes).resolve(),
        "vector_stokes_terms": Path(args.vector_stokes_terms).resolve(),
        "vector_stokes_landmark": Path(args.vector_stokes_landmark).resolve(),
        "dynamic_bed": Path(args.dynamic_bed).resolve(),
        "dynamic_bed_motion": Path(args.dynamic_bed_motion).resolve(),
        "dynamic_bed_landmark": Path(args.dynamic_bed_landmark).resolve(),
        "common_age_time_sensitivity": Path(
            args.common_age_time_sensitivity
        ).resolve(),
        "common_age_pathway_score": Path(
            args.common_age_pathway_score
        ).resolve(),
        "common_age_pathway_score_lofo": Path(
            args.common_age_pathway_score_lofo
        ).resolve(),
        "wall_geometry_enrichment": Path(
            args.wall_geometry_enrichment
        ).resolve(),
        "wall_void_area_enrichment": Path(
            args.wall_void_area_enrichment
        ).resolve(),
        "wall_void_bed_sensitivity": wall_void_bed_sensitivity,
        "model_form_route": Path(args.model_form_route).resolve(),
        "geometry_interplay": Path(args.geometry_interplay).resolve(),
        "entry_dynamics": Path(args.entry_dynamics).resolve(),
        "loading_entry_saturation": Path(args.loading_entry_saturation).resolve(),
        "bed_proximity": Path(args.bed_proximity).resolve(),
        "inlet_selection": Path(args.inlet_selection).resolve(),
        "stagewise_penetration": Path(args.stagewise_penetration).resolve(),
        "equal_volume_size_control": Path(args.equal_volume_size_control).resolve(),
        "equal_volume_independent_beds": Path(args.equal_volume_independent_beds).resolve(),
        "equal_volume_independent_ct": Path(args.equal_volume_independent_ct).resolve(),
        "equal_volume_ct_resolution": Path(args.equal_volume_ct_resolution).resolve(),
        "static_geometry_transfer": Path(args.static_geometry_transfer).resolve(),
        "cross_bed_entry_mechanisms": Path(args.cross_bed_entry_mechanisms).resolve(),
        "screening_clogging_pathway": Path(args.screening_clogging_pathway).resolve(),
        "high_loading_topology": Path(args.high_loading_topology).resolve(),
        "formal_gates": Path(args.formal_gates).resolve(),
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    values = build_values(paths)
    out_tex = Path(args.out_tex).resolve()
    out_json = Path(args.out_json).resolve()
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text(render_macros(values), encoding="utf-8")
    provenance = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generator": str(Path(__file__).resolve()),
        "inputs": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in paths.items()
        },
        "outputs": {
            "macros": {"path": str(out_tex), "sha256": sha256(out_tex)},
        },
        "values": values,
        "all_predeclared_gates_passed": True,
    }
    out_json.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Wrote {out_tex}")
    print(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
