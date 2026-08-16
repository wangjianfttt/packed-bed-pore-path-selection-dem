#!/usr/bin/env python3
"""Relate static pore accessibility to realized fine-particle penetration."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_LOADING_CASES = {
    (0.10, 3_000),
    (0.10, 30_000),
    (0.20, 3_000),
    (0.20, 10_000),
    (0.20, 30_000),
}


def classify_equal_count_direction(
    static_relative_change: float,
    realized_relative_change: float,
    *,
    tolerance: float = 1.0e-12,
) -> dict[str, object]:
    """Classify rather than presume the equal-count size-response direction."""

    if not np.isfinite([static_relative_change, realized_relative_change]).all():
        raise ValueError("equal-count relative changes must be finite")

    def direction(value: float) -> str:
        if abs(value) <= tolerance:
            return "unchanged"
        return "increase" if value > 0.0 else "decrease"

    static_direction = direction(static_relative_change)
    realized_direction = direction(realized_relative_change)
    if static_direction == "unchanged" or realized_direction == "unchanged":
        classification = "one_or_both_unchanged"
    elif static_direction != realized_direction:
        classification = "opposite_directions"
    elif abs(realized_relative_change) > abs(static_relative_change) + tolerance:
        classification = "same_direction_realized_stronger"
    else:
        classification = "same_direction_realized_not_stronger"
    ratio = (
        None
        if abs(static_relative_change) <= tolerance
        else abs(realized_relative_change) / abs(static_relative_change)
    )
    return {
        "classification": classification,
        "static_direction": static_direction,
        "realized_direction": realized_direction,
        "absolute_realized_to_static_change_ratio": ratio,
        "scope": (
            "directional comparison of one equal-count size pair; not an "
            "independent causal decomposition of size, volume and dynamics"
        ),
    }


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest for one scientific input."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bind_source_provenance(
    summary: dict[str, object],
    accessibility_path: Path,
    ct_results_path: Path,
    *,
    accessibility_rows: int,
    ct_result_rows: int,
) -> dict[str, object]:
    """Bind the K5 summary directly to its two terminal source tables."""

    return {
        **summary,
        "source_provenance": {
            "static_accessibility": {
                "path": str(accessibility_path.resolve()),
                "sha256": sha256(accessibility_path),
                "rows": int(accessibility_rows),
            },
            "terminal_ct_results": {
                "path": str(ct_results_path.resolve()),
                "sha256": sha256(ct_results_path),
                "rows": int(ct_result_rows),
            },
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line paths for the coupled geometry-transport analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accessibility", required=True)
    parser.add_argument("--ct-results", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def build_all_case_interplay_table(
    accessibility: pd.DataFrame,
    ct_results: pd.DataFrame,
) -> pd.DataFrame:
    """Merge static pore accessibility with every completed loading case.

    Static accessibility is repeated across loading levels only as a geometric
    reference. It is not treated as an independently replicated observation.
    """
    access_required = {
        "df_over_dp",
        "bulk_face_passable_fraction",
        "inlet_to_outlet_connected",
        "inlet_accessible_bulk_volume_fraction",
    }
    ct_required = {
        "run_id",
        "df_over_dp",
        "debris_total_number",
        "status",
        "upstream_centre_fraction_of_inserted",
        "in_bed_centre_fraction_of_inserted",
        "max_local_porosity_loss",
        "connectivity_loss",
        "kozeny_carman_viscous_resistance_increase",
        "porosity_loss_axial_centroid_m",
        "porosity_loss_x90_m",
    }
    missing_access = access_required.difference(accessibility.columns)
    missing_ct = ct_required.difference(ct_results.columns)
    if missing_access or missing_ct:
        raise ValueError(
            f"missing accessibility columns={sorted(missing_access)}; "
            f"missing CT columns={sorted(missing_ct)}"
        )

    accessibility = accessibility.copy()
    access_numeric = (
        "df_over_dp",
        "bulk_face_passable_fraction",
        "inlet_accessible_bulk_volume_fraction",
    )
    for column in access_numeric:
        accessibility[column] = pd.to_numeric(
            accessibility[column], errors="raise"
        )
    if (
        not np.isfinite(accessibility[list(access_numeric)].to_numpy(dtype=float)).all()
        or (accessibility["df_over_dp"] <= 0.0).any()
        or not accessibility["bulk_face_passable_fraction"].between(0.0, 1.0).all()
        or not accessibility["inlet_accessible_bulk_volume_fraction"]
        .between(0.0, 1.0)
        .all()
    ):
        raise ValueError("static accessibility contains invalid fractions or size ratios")
    if accessibility["df_over_dp"].duplicated().any():
        raise ValueError("static accessibility contains duplicate size ratios")

    def strict_boolean(value: object) -> bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
            return value.strip().lower() == "true"
        raise ValueError("inlet_to_outlet_connected must contain strict booleans")

    accessibility["inlet_to_outlet_connected"] = accessibility[
        "inlet_to_outlet_connected"
    ].map(strict_boolean)

    completed = ct_results[
        ct_results["status"].astype(str).str.startswith("complete")
    ].copy()
    if completed.empty:
        raise ValueError("no completed CT cases are available")
    numeric_ct = (
        "df_over_dp",
        "debris_total_number",
        "upstream_centre_fraction_of_inserted",
        "in_bed_centre_fraction_of_inserted",
        "max_local_porosity_loss",
        "connectivity_loss",
        "kozeny_carman_viscous_resistance_increase",
        "porosity_loss_axial_centroid_m",
        "porosity_loss_x90_m",
    )
    for column in numeric_ct:
        completed[column] = pd.to_numeric(completed[column], errors="raise")
    numeric_values = completed[list(numeric_ct)].to_numpy(dtype=float)
    counts = completed["debris_total_number"].to_numpy(dtype=float)
    if (
        not np.isfinite(numeric_values).all()
        or (completed["df_over_dp"] <= 0.0).any()
        or (counts <= 0.0).any()
        or not np.isclose(counts, np.rint(counts), rtol=0.0, atol=0.0).all()
        or not completed["upstream_centre_fraction_of_inserted"]
        .between(0.0, 1.0)
        .all()
        or not completed["in_bed_centre_fraction_of_inserted"]
        .between(0.0, 1.0)
        .all()
        or not completed["max_local_porosity_loss"].between(0.0, 1.0).all()
        or not completed["connectivity_loss"].between(0.0, 1.0).all()
        or (completed["kozeny_carman_viscous_resistance_increase"] < 0.0).any()
        or (completed["porosity_loss_axial_centroid_m"] < 0.0).any()
        or (completed["porosity_loss_x90_m"] < 0.0).any()
    ):
        raise ValueError("completed CT cases contain invalid physical values")
    if completed["run_id"].astype(str).duplicated().any():
        raise ValueError("completed CT cases contain duplicate run IDs")
    if completed.duplicated(["df_over_dp", "debris_total_number"]).any():
        raise ValueError("completed CT cases contain duplicate size-loading combinations")
    merged = completed.merge(
        accessibility[list(access_required)],
        on="df_over_dp",
        how="left",
        validate="many_to_one",
    )
    if merged["inlet_accessible_bulk_volume_fraction"].isna().any():
        missing = merged.loc[
            merged["inlet_accessible_bulk_volume_fraction"].isna(), "df_over_dp"
        ].tolist()
        raise ValueError(f"static accessibility is missing for size ratios {missing}")
    merged = merged.sort_values("df_over_dp").reset_index(drop=True)
    merged["fine_particle_count"] = merged["debris_total_number"].astype(int)
    merged["porosity_loss_axial_centroid_mm"] = (
        1000.0 * merged["porosity_loss_axial_centroid_m"].astype(float)
    )
    merged["porosity_loss_x90_mm"] = 1000.0 * merged["porosity_loss_x90_m"].astype(float)
    return merged


def build_interplay_table(
    accessibility: pd.DataFrame,
    ct_results: pd.DataFrame,
) -> pd.DataFrame:
    """Return the lowest common-count cross-size pair for the main figure."""
    all_cases = build_all_case_interplay_table(accessibility, ct_results)
    common_counts = [
        int(count)
        for count, group in all_cases.groupby("debris_total_number")
        if group["df_over_dp"].nunique() >= 2
    ]
    if not common_counts:
        raise ValueError("at least two completed size ratios at equal count are required")
    selected_count = min(common_counts)
    return all_cases[
        all_cases["debris_total_number"].astype(int) == selected_count
    ].copy()


def summarize_size_pair(table: pd.DataFrame) -> dict[str, object]:
    """Quantify how static access and realized penetration change with size."""
    if len(table) < 2:
        raise ValueError("at least two size-ratio rows are required")
    small = table.sort_values("df_over_dp").iloc[0]
    large = table.sort_values("df_over_dp").iloc[-1]

    def relative_change(new: float, reference: float) -> float:
        if reference == 0.0:
            raise ValueError("reference value cannot be zero for a relative change")
        return new / reference - 1.0

    all_connected = bool(table["inlet_to_outlet_connected"].astype(bool).all())
    static_change = relative_change(
        float(large["inlet_accessible_bulk_volume_fraction"]),
        float(small["inlet_accessible_bulk_volume_fraction"]),
    )
    realized_change = relative_change(
        float(large["in_bed_centre_fraction_of_inserted"]),
        float(small["in_bed_centre_fraction_of_inserted"]),
    )
    direction = classify_equal_count_direction(static_change, realized_change)
    interpretation_by_class = {
        "same_direction_realized_stronger": (
            "Static accessibility and realized in-bed occupation change in the "
            "same direction, with the realized fractional change larger in "
            "magnitude. Within this equal-count pair, the finite-time realized "
            "size separation therefore exceeds the static-access separation; "
            "the comparison alone does not assign that difference to one cause."
        ),
        "same_direction_realized_not_stronger": (
            "Static accessibility and realized in-bed occupation change in the "
            "same direction, but the realized fractional change is not larger in "
            "magnitude. The realized separation therefore does not exceed the "
            "static-access separation in this equal-count pair."
        ),
        "opposite_directions": (
            "Static accessibility and realized in-bed occupation change in opposite "
            "directions. The equal-count pair is therefore discordant with a single "
            "directional ordering of the two descriptors."
        ),
        "one_or_both_unchanged": (
            "At least one equal-count response is unchanged within tolerance, so "
            "the pair does not establish an ordered directional difference."
        ),
    }
    return {
        "status": "partial_equal_count_size_pair",
        "fine_particle_count": int(small["fine_particle_count"]),
        "small_df_over_dp": float(small["df_over_dp"]),
        "large_df_over_dp": float(large["df_over_dp"]),
        "all_tested_sizes_have_static_inlet_to_outlet_path": all_connected,
        "static_accessible_volume_fraction": {
            "small": float(small["inlet_accessible_bulk_volume_fraction"]),
            "large": float(large["inlet_accessible_bulk_volume_fraction"]),
            "relative_change": static_change,
        },
        "realized_in_bed_fraction": {
            "small": float(small["in_bed_centre_fraction_of_inserted"]),
            "large": float(large["in_bed_centre_fraction_of_inserted"]),
            "relative_change": realized_change,
        },
        "maximum_local_porosity_loss": {
            "small": float(small["max_local_porosity_loss"]),
            "large": float(large["max_local_porosity_loss"]),
            "relative_change": relative_change(
                float(large["max_local_porosity_loss"]),
                float(small["max_local_porosity_loss"]),
            ),
        },
        "porosity_loss_centroid_mm": {
            "small": float(small["porosity_loss_axial_centroid_mm"]),
            "large": float(large["porosity_loss_axial_centroid_mm"]),
        },
        "equal_count_direction": direction,
        "interpretation": interpretation_by_class[str(direction["classification"])],
        "scope": (
            "Descriptive comparison of two completed cases. Size changes static "
            "accessibility, Stokes response time, and fine-particle volume together; "
            "the present pair does not isolate their independent causal effects."
        ),
    }


def find_near_matched_solid_loading_pair(
    ct_results: pd.DataFrame,
    max_relative_difference: float = 0.25,
    bed_particle_count: int = 10000,
) -> dict[str, object]:
    """Find the closest completed cross-size pair in supplied solid loading.

    The supplied loading coordinate is
    ``Phi_f=(N_f/N_b)*(d_f/d_p)^3``. A pair is labeled near matched only when
    its absolute difference divided by the pair mean does not exceed the
    declared tolerance.
    """
    if max_relative_difference < 0.0 or bed_particle_count <= 0:
        raise ValueError("loading tolerance must be nonnegative and bed count positive")
    required = {
        "run_id",
        "df_over_dp",
        "debris_total_number",
        "status",
        "bed_particle_count",
        "intended_fine_to_bed_solid_volume_ratio",
        "achieved_fine_to_bed_solid_volume_ratio",
        "insertion_completion_fraction",
    }
    missing = required.difference(ct_results.columns)
    if missing:
        raise ValueError(f"CT results lack loading columns {sorted(missing)}")
    completed = ct_results[
        ct_results["status"].astype(str).str.startswith("complete")
    ].copy()
    completed["recomputed_intended_fine_solid_loading"] = (
        completed["debris_total_number"].astype(float)
        / bed_particle_count
        * completed["df_over_dp"].astype(float) ** 3
    )
    if not completed["bed_particle_count"].astype(int).eq(bed_particle_count).all():
        raise ValueError("CT loading cases do not use the declared bed particle count")
    intended = completed["intended_fine_to_bed_solid_volume_ratio"].astype(float)
    achieved = completed["achieved_fine_to_bed_solid_volume_ratio"].astype(float)
    insertion = completed["insertion_completion_fraction"].astype(float)
    if (
        not np.isfinite(
            np.column_stack(
                [
                    completed["recomputed_intended_fine_solid_loading"],
                    intended,
                    achieved,
                    insertion,
                ]
            )
        ).all()
        or (intended <= 0.0).any()
        or (achieved <= 0.0).any()
        or (insertion <= 0.0).any()
        or (insertion > 1.0 + 1.0e-12).any()
        or not np.allclose(
            intended,
            completed["recomputed_intended_fine_solid_loading"],
            rtol=0.0,
            atol=1.0e-15,
        )
        or not np.allclose(achieved / intended, insertion, rtol=0.0, atol=1.0e-12)
    ):
        raise ValueError("CT intended and achieved loading coordinates do not close")
    candidates: list[tuple[float, float, pd.Series, pd.Series]] = []
    for left_index, left in completed.iterrows():
        for right_index, right in completed.iterrows():
            if right_index <= left_index or left["df_over_dp"] == right["df_over_dp"]:
                continue
            intended_left = float(
                left["intended_fine_to_bed_solid_volume_ratio"]
            )
            intended_right = float(
                right["intended_fine_to_bed_solid_volume_ratio"]
            )
            achieved_left = float(
                left["achieved_fine_to_bed_solid_volume_ratio"]
            )
            achieved_right = float(
                right["achieved_fine_to_bed_solid_volume_ratio"]
            )
            intended_mismatch = abs(intended_left - intended_right) / (
                0.5 * (intended_left + intended_right)
            )
            achieved_mismatch = abs(achieved_left - achieved_right) / (
                0.5 * (achieved_left + achieved_right)
            )
            candidates.append(
                (intended_mismatch, achieved_mismatch, left, right)
            )
    if not candidates:
        return {
            "status": "unavailable",
            "reason": "fewer than two completed particle sizes",
            "maximum_relative_loading_difference": max_relative_difference,
        }
    intended_mismatch, achieved_mismatch, left, right = min(
        candidates, key=lambda item: (item[0], item[1])
    )

    def record(row: pd.Series) -> dict[str, object]:
        result: dict[str, object] = {
            "run_id": str(row["run_id"]),
            "df_over_dp": float(row["df_over_dp"]),
            "fine_particle_count": int(row["debris_total_number"]),
            "supplied_fine_solid_loading": float(
                row["intended_fine_to_bed_solid_volume_ratio"]
            ),
            "intended_fine_solid_loading": float(
                row["intended_fine_to_bed_solid_volume_ratio"]
            ),
            "achieved_fine_solid_loading": float(
                row["achieved_fine_to_bed_solid_volume_ratio"]
            ),
            "insertion_completion_fraction": float(
                row["insertion_completion_fraction"]
            ),
        }
        for column in (
            "btc_final",
            "in_bed_centre_fraction_of_inserted",
            "max_local_porosity_loss",
            "connectivity_loss",
            "kozeny_carman_viscous_resistance_ratio",
            "porosity_loss_axial_centroid_m",
            "porosity_loss_x90_m",
        ):
            if column in row.index and pd.notna(row[column]):
                result[column] = float(row[column])
        return result

    return {
        "status": (
            "near_matched"
            if max(intended_mismatch, achieved_mismatch)
            <= max_relative_difference
            else "unavailable"
        ),
        "relative_loading_difference": float(intended_mismatch),
        "intended_relative_loading_difference": float(intended_mismatch),
        "achieved_relative_loading_difference": float(achieved_mismatch),
        "maximum_relative_loading_difference": max_relative_difference,
        "case_a": record(left),
        "case_b": record(right),
        "interpretation_boundary": (
            "Near matching requires both intended and achieved fine-solid loading "
            "differences to satisfy the declared tolerance. This reduces, but does "
            "not eliminate, collective-loading differences; particle size still "
            "changes geometry and dynamics."
        ),
    }


def summarize_loading_branch(
    all_cases: pd.DataFrame,
    equal_count_pair: pd.DataFrame,
    ct_results: pd.DataFrame,
) -> dict[str, object]:
    """Summarize all five loading cases without inventing replication."""
    pair_summary = summarize_size_pair(equal_count_pair)
    observed = {
        (round(float(row.df_over_dp), 10), int(row.debris_total_number))
        for row in all_cases.itertuples()
    }
    design_complete = (
        observed == EXPECTED_LOADING_CASES
        and len(all_cases) == len(EXPECTED_LOADING_CASES)
    )
    metrics = (
        "in_bed_centre_fraction_of_inserted",
        "max_local_porosity_loss",
        "connectivity_loss",
        "kozeny_carman_viscous_resistance_increase",
    )

    def metric_shape(
        counts: list[int],
        values: list[float],
    ) -> dict[str, object]:
        """Describe fixed-point loading shape without fitting a loading law."""
        changes = np.diff(np.asarray(values, dtype=float))
        tolerance = 1.0e-15
        nondecreasing = bool(np.all(changes >= -tolerance))
        nonincreasing = bool(np.all(changes <= tolerance))
        if nondecreasing and nonincreasing:
            direction = "constant"
        elif nondecreasing:
            direction = "nondecreasing"
        elif nonincreasing:
            direction = "nonincreasing"
        else:
            direction = "nonmonotonic"
        total_absolute_change = float(np.abs(changes).sum())
        maximum_absolute_change = float(
            np.abs(changes).max() if len(changes) else 0.0
        )
        maximum_share = (
            0.0
            if total_absolute_change == 0.0
            else maximum_absolute_change / total_absolute_change
        )
        dominant_intervals = [
            {
                "lower_fine_particle_count": int(counts[index]),
                "upper_fine_particle_count": int(counts[index + 1]),
            }
            for index, value in enumerate(np.abs(changes))
            if np.isclose(
                float(value),
                maximum_absolute_change,
                rtol=0.0,
                atol=1.0e-15,
            )
        ]
        return {
            "consecutive_changes": [float(value) for value in changes],
            "monotonic_direction": direction,
            "total_absolute_consecutive_change": total_absolute_change,
            "maximum_absolute_single_interval_change": maximum_absolute_change,
            "maximum_single_interval_share_of_total_absolute_change": (
                maximum_share
            ),
            "dominant_loading_intervals": dominant_intervals,
            "scope": (
                "post-specified descriptive shape over fixed loading points; "
                "not a fitted loading law, population trend or independent "
                "replication"
            ),
        }

    by_size: dict[str, object] = {}
    for size, group in all_cases.groupby("df_over_dp"):
        ordered = group.sort_values("debris_total_number")
        counts = [int(value) for value in ordered["debris_total_number"]]
        record: dict[str, object] = {
            "fine_particle_counts": counts
        }
        for metric in metrics:
            values = [float(value) for value in ordered[metric]]
            record[metric] = {
                "values": values,
                "highest_minus_lowest_loading": values[-1] - values[0],
                **metric_shape(counts, values),
            }
        by_size[f"{float(size):.2f}"] = record
    return {
        **pair_summary,
        "status": (
            "complete_loading_branch_geometry_transport_interplay"
            if design_complete
            else "partial_loading_branch_geometry_transport_interplay"
        ),
        "completed_case_count": len(all_cases),
        "expected_case_count": len(EXPECTED_LOADING_CASES),
        "loading_branch_design_complete": design_complete,
        "observed_size_count_pairs": [
            {"df_over_dp": size, "fine_particle_count": count}
            for size, count in sorted(observed)
        ],
        "loading_response_by_size": by_size,
        "equal_count_size_pair": pair_summary,
        "near_matched_solid_loading_pair": find_near_matched_solid_loading_pair(
            ct_results
        ),
        "full_branch_scope": (
            "Five predeclared size-loading cases are retained as controlled DEM "
            "trajectories, not independent population replicates. Static accessibility "
            "has only two size levels and is not replicated by repeated loading rows."
        ),
        "loading_shape_scope": (
            "Consecutive changes and monotonic labels are post-specified "
            "descriptions of fixed loading points. They are not fitted loading "
            "laws, population trends or independent replication."
        ),
    }


def main() -> int:
    """Write numerical K5 tables; the selected R backend renders figures locally."""
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    accessibility = pd.read_csv(args.accessibility)
    ct_results = pd.read_csv(args.ct_results)
    all_cases = build_all_case_interplay_table(accessibility, ct_results)
    table = build_interplay_table(accessibility, ct_results)
    summary = bind_source_provenance(
        summarize_loading_branch(all_cases, table, ct_results),
        Path(args.accessibility),
        Path(args.ct_results),
        accessibility_rows=len(accessibility),
        ct_result_rows=len(ct_results),
    )
    all_cases.to_csv(
        out_dir / "geometry_transport_interplay_all_cases.csv", index=False
    )
    table.to_csv(out_dir / "geometry_transport_interplay.csv", index=False)
    (out_dir / "geometry_transport_interplay.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
