#!/usr/bin/env python3
"""Resolve clean-outlet first-passage enrichment by individual wall."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_outlet_wall_void_area_enrichment import (
    BANDS_DP,
    read_liggghts_spheres,
    sha256,
)


WALLS = ("y_low", "y_high", "z_low", "z_high")
DEFAULT_RESOLUTIONS_UM = (10.0, 5.0, 2.5)


def directional_void_fractions(
    spheres: np.ndarray,
    *,
    outlet_plane_m: float,
    width_m: float,
    height_m: float,
    fine_radius_m: float,
    bed_diameter_m: float,
    target_resolution_m: float,
) -> dict[tuple[str, float], float]:
    """Partition accessible wall-band void by the nearest confining wall."""

    accessible_width = width_m - 2.0 * fine_radius_m
    accessible_height = height_m - 2.0 * fine_radius_m
    if min(accessible_width, accessible_height, target_resolution_m) <= 0.0:
        raise ValueError("Invalid outlet dimensions, particle size or resolution")
    ny = int(np.ceil(accessible_width / target_resolution_m))
    nz = int(np.ceil(accessible_height / target_resolution_m))
    dy = accessible_width / ny
    dz = accessible_height / nz
    y = fine_radius_m + (np.arange(ny) + 0.5) * dy
    z = fine_radius_m + (np.arange(nz) + 0.5) * dz
    void = np.ones((nz, ny), dtype=bool)

    expanded_radius = spheres[:, 3] + fine_radius_m
    outlet_spheres = spheres[
        np.abs(spheres[:, 0] - outlet_plane_m) < expanded_radius
    ]
    for x0, y0, z0, radius in outlet_spheres:
        cross_section_radius_sq = (
            (radius + fine_radius_m) ** 2 - (x0 - outlet_plane_m) ** 2
        )
        if cross_section_radius_sq <= 0.0:
            continue
        cross_section_radius = float(np.sqrt(cross_section_radius_sq))
        iy = np.flatnonzero(
            (y >= y0 - cross_section_radius)
            & (y <= y0 + cross_section_radius)
        )
        iz = np.flatnonzero(
            (z >= z0 - cross_section_radius)
            & (z <= z0 + cross_section_radius)
        )
        if len(iy) == 0 or len(iz) == 0:
            continue
        local = void[np.ix_(iz, iy)]
        local &= (
            (z[iz, None] - z0) ** 2 + (y[None, iy] - y0) ** 2
            >= cross_section_radius_sq
        )
        void[np.ix_(iz, iy)] = local

    y_grid = np.broadcast_to(y[None, :], void.shape)
    z_grid = np.broadcast_to(z[:, None], void.shape)
    clearances = np.stack(
        [
            y_grid - fine_radius_m,
            width_m - fine_radius_m - y_grid,
            z_grid - fine_radius_m,
            height_m - fine_radius_m - z_grid,
        ]
    )
    nearest_wall = np.argmin(clearances, axis=0)
    nearest_clearance = np.min(clearances, axis=0)
    void_count = int(void.sum())
    if void_count == 0:
        raise ValueError("No accessible outlet void remains")

    return {
        (wall, band_dp): float(
            (
                void
                & (nearest_wall == wall_index)
                & (nearest_clearance <= band_dp * bed_diameter_m)
            ).sum()
            / void_count
        )
        for wall_index, wall in enumerate(WALLS)
        for band_dp in BANDS_DP
    }


def summarize_subset(
    events: pd.DataFrame,
    fractions_by_size: dict[float, dict[tuple[str, float], float]],
    wall: str,
    band_dp: float,
) -> dict[str, float | int]:
    """Compare observed events with a size-weighted directional void reference."""

    if events.empty:
        raise ValueError("Directional wall subset has no resolved events")
    observed = int(
        (
            (events["first_crossing_nearest_confining_wall"] == wall)
            & (
                events["first_crossing_nearest_wall_clearance_over_dp"]
                <= band_dp
            )
        ).sum()
    )
    expected = float(
        sum(
            fractions_by_size[float(row.df_over_dp)][(wall, band_dp)]
            for row in events.itertuples(index=False)
        )
    )
    return {
        "resolved_events": int(len(events)),
        "observed_wall_events": observed,
        "observed_wall_fraction": observed / len(events),
        "clean_bed_accessible_void_expected_events": expected,
        "clean_bed_accessible_void_area_fraction": expected / len(events),
        "clean_bed_void_normalized_enrichment": observed / expected,
    }


def analyze(
    matrix_path: Path,
    event_path: Path,
    bed_path: Path,
    out_dir: Path,
    *,
    outlet_plane_m: float = 0.045,
    resolutions_um: tuple[float, ...] = DEFAULT_RESOLUTIONS_UM,
) -> dict[str, object]:
    """Build a wall-resolved, resolution-tested first-passage comparison."""

    matrix = pd.read_csv(matrix_path)
    events = pd.read_csv(event_path)
    required_event_columns = {
        "run_id",
        "df_over_dp",
        "first_crossing_nearest_confining_wall",
        "first_crossing_nearest_wall_clearance_over_dp",
        "source_particle_first_passage_sha256",
    }
    if not required_event_columns.issubset(events.columns):
        raise ValueError(
            f"Event table lacks {sorted(required_event_columns - set(events))}"
        )
    bed_digest = sha256(bed_path)
    if not (
        len(matrix) == 25
        and set(matrix["status"]) == {"complete"}
        and set(matrix["bed_data_sha256"]) == {bed_digest}
        and len(events) == 42
        and set(events["first_crossing_nearest_confining_wall"]).issubset(WALLS)
        and events["source_particle_first_passage_sha256"].str.len().eq(64).all()
    ):
        raise ValueError("Matrix, event table or accepted bed is inconsistent")

    spheres = read_liggghts_spheres(bed_path)
    width_m = float(matrix["profile_domain_y_m"].iloc[0])
    height_m = float(matrix["profile_domain_z_m"].iloc[0])
    bed_diameter_m = float(matrix["actual_bed_particle_diameter_m"].iloc[0])
    diameter_ratios = sorted(float(value) for value in events["df_over_dp"].unique())
    detail_rows: list[dict[str, object]] = []
    primary_rows: list[dict[str, object]] = []

    for resolution_um in resolutions_um:
        fractions_by_size = {
            ratio: directional_void_fractions(
                spheres,
                outlet_plane_m=outlet_plane_m,
                width_m=width_m,
                height_m=height_m,
                fine_radius_m=ratio * bed_diameter_m / 2.0,
                bed_diameter_m=bed_diameter_m,
                target_resolution_m=resolution_um * 1.0e-6,
            )
            for ratio in diameter_ratios
        }
        for band_dp in BANDS_DP:
            partition_sum = sum(
                sum(
                    fractions_by_size[float(row.df_over_dp)][(wall, band_dp)]
                    for row in events.itertuples(index=False)
                )
                for wall in WALLS
            ) / len(events)
            for wall in WALLS:
                row = {
                    "target_resolution_um": resolution_um,
                    "wall": wall,
                    "wall_band_dp": band_dp,
                    **summarize_subset(
                        events, fractions_by_size, wall, band_dp
                    ),
                    "directional_reference_partition_sum": partition_sum,
                }
                detail_rows.append(row)
                if resolution_um == min(resolutions_um):
                    omitted = [
                        summarize_subset(
                            events[events["run_id"] != run_id],
                            fractions_by_size,
                            wall,
                            band_dp,
                        )["clean_bed_void_normalized_enrichment"]
                        for run_id in sorted(events["run_id"].unique())
                    ]
                    positive_conditions = int(
                        events[
                            (events["first_crossing_nearest_confining_wall"] == wall)
                            & (
                                events[
                                    "first_crossing_nearest_wall_clearance_over_dp"
                                ]
                                <= band_dp
                            )
                        ]["run_id"].nunique()
                    )
                    primary_rows.append(
                        {
                            **row,
                            "crossing_condition_count": int(
                                events["run_id"].nunique()
                            ),
                            "conditions_with_directional_wall_event": (
                                positive_conditions
                            ),
                            "leave_one_crossing_run_out_enrichment_min": min(
                                omitted
                            ),
                            "leave_one_crossing_run_out_enrichment_max": max(
                                omitted
                            ),
                        }
                    )

    detail = pd.DataFrame(detail_rows)
    primary = pd.DataFrame(primary_rows)
    resolution_summary: list[dict[str, object]] = []
    for (wall, band_dp), frame in detail.groupby(
        ["wall", "wall_band_dp"], sort=True
    ):
        resolution_summary.append(
            {
                "wall": wall,
                "wall_band_dp": float(band_dp),
                "resolution_count": int(len(frame)),
                "enrichment_min": float(
                    frame["clean_bed_void_normalized_enrichment"].min()
                ),
                "enrichment_max": float(
                    frame["clean_bed_void_normalized_enrichment"].max()
                ),
            }
        )

    top_half = primary[
        (primary["wall"] == "z_high") & (primary["wall_band_dp"] == 0.5)
    ].iloc[0]
    top_one = primary[
        (primary["wall"] == "z_high") & (primary["wall_band_dp"] == 1.0)
    ].iloc[0]
    result: dict[str, object] = {
        "schema_version": 1,
        "status": "complete_directional_clean_outlet_wall_enrichment",
        "scope": (
            "Wall-resolved descriptive first-passage comparison for the 42 "
            "resolved b401 events. Nearest-wall classes are mutually "
            "exclusive; conditions share one packed bed."
        ),
        "matrix_sha256": sha256(matrix_path),
        "event_table_sha256": sha256(event_path),
        "bed_data_sha256": bed_digest,
        "resolved_events": int(len(events)),
        "crossing_condition_count": int(events["run_id"].nunique()),
        "outlet_plane_m": outlet_plane_m,
        "resolutions_um": sorted(float(value) for value in resolutions_um),
        "primary_resolution_um": min(resolutions_um),
        "primary": primary.to_dict(orient="records"),
        "resolution_sensitivity": resolution_summary,
        "top_wall_summary": {
            "nearest_top_wall_event_count": int(
                (
                    events["first_crossing_nearest_confining_wall"] == "z_high"
                ).sum()
            ),
            "within_0p5dp_event_count": int(
                top_half["observed_wall_events"]
            ),
            "within_0p5dp_expected_fraction": float(
                top_half["clean_bed_accessible_void_area_fraction"]
            ),
            "within_0p5dp_enrichment": float(
                top_half["clean_bed_void_normalized_enrichment"]
            ),
            "within_1dp_event_count": int(top_one["observed_wall_events"]),
            "within_1dp_expected_fraction": float(
                top_one["clean_bed_accessible_void_area_fraction"]
            ),
            "within_1dp_enrichment": float(
                top_one["clean_bed_void_normalized_enrichment"]
            ),
        },
        "interpretation": (
            "The aggregate boundary bias is strongly directional and is "
            "dominated by the physical z-high lid. This is a finite-channel "
            "near-lid pathway result, not evidence for an isotropic wall "
            "effect, a bulk-bed transport law or a universal bypass length."
        ),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(
        out_dir / "open_outlet_directional_wall_enrichment_resolution.csv",
        index=False,
    )
    primary.to_csv(
        out_dir / "open_outlet_directional_wall_enrichment_primary.csv",
        index=False,
    )
    (
        out_dir / "open_outlet_directional_wall_enrichment.json"
    ).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    """Parse explicit evidence paths."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-table", type=Path, required=True)
    parser.add_argument("--event-table", type=Path, required=True)
    parser.add_argument("--bed-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--outlet-plane-m", type=float, default=0.045)
    parser.add_argument(
        "--resolution-um",
        type=float,
        action="append",
        dest="resolutions_um",
    )
    return parser.parse_args()


def main() -> None:
    """Run and report the directional wall comparison."""

    args = parse_args()
    result = analyze(
        args.matrix_table.resolve(),
        args.event_table.resolve(),
        args.bed_data.resolve(),
        args.out.resolve(),
        outlet_plane_m=float(args.outlet_plane_m),
        resolutions_um=tuple(args.resolutions_um or DEFAULT_RESOLUTIONS_UM),
    )
    top = result["top_wall_summary"]
    print(
        "DIRECTIONAL_WALL_ENRICHMENT_COMPLETE "
        f"events={result['resolved_events']} "
        f"top_half_events={top['within_0p5dp_event_count']} "
        f"top_half_enrichment={top['within_0p5dp_enrichment']:.6f}"
    )


if __name__ == "__main__":
    main()
