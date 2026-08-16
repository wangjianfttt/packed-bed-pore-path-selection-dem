#!/usr/bin/env python3
"""Normalize outlet wall events by the clean-bed accessible void area."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


BANDS_DP = (0.5, 1.0)
DEFAULT_RESOLUTIONS_UM = (10.0, 5.0, 2.5)


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_liggghts_spheres(path: Path) -> np.ndarray:
    """Read x, y, z and radius from a LIGGGHTS ``Atoms`` section."""

    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        start = lines.index("Atoms") + 2
    except ValueError as exc:
        raise ValueError("LIGGGHTS data file lacks an Atoms section") from exc
    spheres: list[tuple[float, float, float, float]] = []
    for line in lines[start:]:
        fields = line.split()
        if not fields:
            continue
        if len(fields) < 7:
            break
        try:
            atom_type = int(fields[1])
            radius = float(fields[2]) / 2.0
            x, y, z = map(float, fields[4:7])
        except ValueError:
            break
        if atom_type == 1:
            spheres.append((x, y, z, radius))
    result = np.asarray(spheres, dtype=float)
    if result.shape != (10000, 4):
        raise ValueError(f"Expected 10,000 type-1 bed spheres; got {result.shape}")
    if not np.allclose(result[:, 3], 5.0e-4, rtol=0.0, atol=1.0e-12):
        raise ValueError("Accepted bed does not contain 1 mm diameter spheres")
    return result


def rasterize_outlet_void(
    spheres: np.ndarray,
    *,
    outlet_plane_m: float,
    width_m: float,
    height_m: float,
    fine_radius_m: float,
    bed_diameter_m: float,
    target_resolution_m: float,
) -> dict[str, object]:
    """Rasterize centre-accessible clean-bed void at the physical outlet."""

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
    intersects = np.abs(spheres[:, 0] - outlet_plane_m) < expanded_radius
    outlet_spheres = spheres[intersects]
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
        squared_distance = (
            (z[iz, None] - z0) ** 2 + (y[None, iy] - y0) ** 2
        )
        local = void[np.ix_(iz, iy)]
        local &= squared_distance >= cross_section_radius_sq
        void[np.ix_(iz, iy)] = local

    y_grid = y[None, :]
    z_grid = z[:, None]
    clearance = np.minimum.reduce(
        [
            np.broadcast_to(y_grid - fine_radius_m, void.shape),
            np.broadcast_to(width_m - fine_radius_m - y_grid, void.shape),
            np.broadcast_to(z_grid - fine_radius_m, void.shape),
            np.broadcast_to(height_m - fine_radius_m - z_grid, void.shape),
        ]
    )
    void_count = int(void.sum())
    if void_count == 0:
        raise ValueError("No accessible outlet void remains")
    bands: list[dict[str, float]] = []
    for band_dp in BANDS_DP:
        wall_mask = clearance <= band_dp * bed_diameter_m
        uniform_fraction = float(wall_mask.mean())
        wall_void_fraction = float((void & wall_mask).sum() / void_count)
        bands.append(
            {
                "wall_band_dp": band_dp,
                "uniform_accessible_area_fraction": uniform_fraction,
                "clean_bed_accessible_void_area_fraction": wall_void_fraction,
                "wall_void_to_uniform_area_ratio": (
                    wall_void_fraction / uniform_fraction
                ),
            }
        )
    return {
        "target_resolution_um": target_resolution_m * 1.0e6,
        "actual_resolution_y_um": dy * 1.0e6,
        "actual_resolution_z_um": dz * 1.0e6,
        "grid_shape": [nz, ny],
        "outlet_intersecting_bed_spheres": int(len(outlet_spheres)),
        "centre_accessible_void_fraction": float(void_count / void.size),
        "bands": bands,
    }


def aggregate_events(
    crossing_runs: pd.DataFrame,
    size_results: dict[float, dict[str, object]],
    band_dp: float,
    omitted_run: str | None = None,
) -> dict[str, float | int]:
    """Aggregate observed events against size-specific outlet void fractions."""

    observed = 0
    resolved = 0
    expected = 0.0
    for row in crossing_runs.itertuples(index=False):
        if row.run_id == omitted_run:
            continue
        count = int(row.outlet_crossings_with_resolved_position)
        observed_column = (
            "outlet_crossings_within_0p5dp_of_any_confining_wall"
            if band_dp == 0.5
            else "outlet_crossings_within_1dp_of_any_confining_wall"
        )
        observed += int(getattr(row, observed_column))
        resolved += count
        size_result = size_results[float(row.actual_fine_particle_diameter_m)]
        band = next(
            item for item in size_result["bands"]
            if float(item["wall_band_dp"]) == band_dp
        )
        expected += count * float(
            band["clean_bed_accessible_void_area_fraction"]
        )
    if resolved == 0 or expected == 0.0:
        raise ValueError("Wall-event aggregation has no resolved reference")
    observed_fraction = observed / resolved
    expected_fraction = expected / resolved
    return {
        "resolved_events": resolved,
        "observed_wall_events": observed,
        "observed_wall_fraction": observed_fraction,
        "clean_bed_accessible_void_expected_events": expected,
        "clean_bed_accessible_void_area_fraction": expected_fraction,
        "clean_bed_void_normalized_enrichment": (
            observed_fraction / expected_fraction
        ),
    }


def analyze(
    matrix_path: Path,
    bed_path: Path,
    out_dir: Path,
    outlet_plane_m: float,
    resolutions_um: tuple[float, ...],
) -> dict[str, object]:
    """Build size-resolved, resolution-tested clean-bed outlet references."""

    matrix = pd.read_csv(matrix_path)
    required = {
        "run_id",
        "status",
        "actual_fine_particle_diameter_m",
        "actual_bed_particle_diameter_m",
        "profile_domain_y_m",
        "profile_domain_z_m",
        "bed_data_sha256",
        "outlet_crossings_with_resolved_position",
        "outlet_crossings_within_0p5dp_of_any_confining_wall",
        "outlet_crossings_within_1dp_of_any_confining_wall",
    }
    if not required.issubset(matrix.columns):
        raise ValueError(f"Baseline matrix lacks {sorted(required - set(matrix))}")
    bed_digest = sha256(bed_path)
    if not (
        len(matrix) == 25
        and matrix["run_id"].nunique() == 25
        and set(matrix["status"]) == {"complete"}
        and set(matrix["bed_data_sha256"]) == {bed_digest}
        and matrix["profile_domain_y_m"].nunique() == 1
        and matrix["profile_domain_z_m"].nunique() == 1
        and matrix["actual_bed_particle_diameter_m"].nunique() == 1
    ):
        raise ValueError("Baseline matrix and clean-bed source are inconsistent")
    crossing_runs = matrix[
        matrix["outlet_crossings_with_resolved_position"] > 0
    ].copy()
    if not (
        len(crossing_runs) == 7
        and int(crossing_runs["outlet_crossings_with_resolved_position"].sum())
        == 42
    ):
        raise ValueError("Expected 42 resolved events in seven baseline runs")

    spheres = read_liggghts_spheres(bed_path)
    width_m = float(matrix["profile_domain_y_m"].iloc[0])
    height_m = float(matrix["profile_domain_z_m"].iloc[0])
    bed_diameter_m = float(matrix["actual_bed_particle_diameter_m"].iloc[0])
    fine_diameters = sorted(
        float(value) for value in matrix["actual_fine_particle_diameter_m"].unique()
    )
    if len(fine_diameters) != 5:
        raise ValueError("Expected five fine-particle sizes")

    detail_rows: list[dict[str, object]] = []
    resolution_summaries: list[dict[str, object]] = []
    size_results_by_resolution: dict[
        float, dict[float, dict[str, object]]
    ] = {}
    for resolution_um in resolutions_um:
        size_results: dict[float, dict[str, object]] = {}
        for diameter in fine_diameters:
            raster = rasterize_outlet_void(
                spheres,
                outlet_plane_m=outlet_plane_m,
                width_m=width_m,
                height_m=height_m,
                fine_radius_m=diameter / 2.0,
                bed_diameter_m=bed_diameter_m,
                target_resolution_m=resolution_um * 1.0e-6,
            )
            size_results[diameter] = raster
            for band in raster["bands"]:
                detail_rows.append(
                    {
                        "target_resolution_um": resolution_um,
                        "fine_particle_diameter_m": diameter,
                        "outlet_intersecting_bed_spheres": raster[
                            "outlet_intersecting_bed_spheres"
                        ],
                        "centre_accessible_void_fraction": raster[
                            "centre_accessible_void_fraction"
                        ],
                        **band,
                    }
                )
        size_results_by_resolution[float(resolution_um)] = size_results
        aggregate_bands: list[dict[str, object]] = []
        for band_dp in BANDS_DP:
            full = aggregate_events(crossing_runs, size_results, band_dp)
            leave_one_out = [
                aggregate_events(crossing_runs, size_results, band_dp, run_id)
                for run_id in crossing_runs["run_id"]
            ]
            aggregate_bands.append(
                {
                    "wall_band_dp": band_dp,
                    **full,
                    "leave_one_crossing_run_out_enrichment_min": min(
                        float(item["clean_bed_void_normalized_enrichment"])
                        for item in leave_one_out
                    ),
                    "leave_one_crossing_run_out_enrichment_max": max(
                        float(item["clean_bed_void_normalized_enrichment"])
                        for item in leave_one_out
                    ),
                }
            )
        resolution_summaries.append(
            {
                "target_resolution_um": resolution_um,
                "fine_particle_size_count": len(size_results),
                "bands": aggregate_bands,
            }
        )

    primary_resolution_um = min(resolutions_um)
    primary = next(
        item for item in resolution_summaries
        if float(item["target_resolution_um"]) == primary_resolution_um
    )
    primary_size_results = size_results_by_resolution[primary_resolution_um]
    condition_rows: list[dict[str, object]] = []
    for row in crossing_runs.sort_values("run_id").itertuples(index=False):
        resolved = int(row.outlet_crossings_with_resolved_position)
        size_result = primary_size_results[
            float(row.actual_fine_particle_diameter_m)
        ]
        for band_dp in BANDS_DP:
            observed_column = (
                "outlet_crossings_within_0p5dp_of_any_confining_wall"
                if band_dp == 0.5
                else "outlet_crossings_within_1dp_of_any_confining_wall"
            )
            observed = int(getattr(row, observed_column))
            band = next(
                item for item in size_result["bands"]
                if float(item["wall_band_dp"]) == band_dp
            )
            reference = float(
                band["clean_bed_accessible_void_area_fraction"]
            )
            observed_fraction = observed / resolved
            condition_rows.append(
                {
                    "run_id": row.run_id,
                    "df_over_dp": float(row.df_over_dp),
                    "gas_velocity_m_s": float(row.gas_velocity_m_s),
                    "fine_particle_diameter_m": float(
                        row.actual_fine_particle_diameter_m
                    ),
                    "wall_band_dp": band_dp,
                    "resolved_events": resolved,
                    "observed_wall_events": observed,
                    "observed_wall_fraction": observed_fraction,
                    "clean_bed_accessible_void_area_fraction": reference,
                    "condition_enrichment": observed_fraction / reference,
                    "condition_enrichment_above_one": (
                        observed_fraction > reference
                    ),
                }
            )
    condition_frame = pd.DataFrame(condition_rows)
    condition_summaries: list[dict[str, object]] = []
    for band_dp, frame in condition_frame.groupby(
        "wall_band_dp", sort=True
    ):
        enrichments = frame["condition_enrichment"].to_numpy(dtype=float)
        condition_summaries.append(
            {
                "wall_band_dp": float(band_dp),
                "crossing_condition_count": int(len(frame)),
                "conditions_with_enrichment_above_one": int(
                    frame["condition_enrichment_above_one"].sum()
                ),
                "condition_enrichment_min": float(enrichments.min()),
                "condition_enrichment_median": float(
                    np.median(enrichments)
                ),
                "condition_enrichment_max": float(enrichments.max()),
                "interpretation": (
                    "Equal-condition descriptive consistency; the seven "
                    "conditions share one packed bed and are not independent "
                    "packing replicates."
                ),
            }
        )
    convergence: list[dict[str, object]] = []
    for band_dp in BANDS_DP:
        rows = [
            next(
                band for band in item["bands"]
                if float(band["wall_band_dp"]) == band_dp
            )
            for item in resolution_summaries
        ]
        fractions = [
            float(item["clean_bed_accessible_void_area_fraction"])
            for item in rows
        ]
        enrichments = [
            float(item["clean_bed_void_normalized_enrichment"])
            for item in rows
        ]
        convergence.append(
            {
                "wall_band_dp": band_dp,
                "clean_bed_accessible_void_area_fraction_min": min(fractions),
                "clean_bed_accessible_void_area_fraction_max": max(fractions),
                "clean_bed_accessible_void_area_fraction_range": (
                    max(fractions) - min(fractions)
                ),
                "clean_bed_void_normalized_enrichment_min": min(enrichments),
                "clean_bed_void_normalized_enrichment_max": max(enrichments),
                "clean_bed_void_normalized_enrichment_range": (
                    max(enrichments) - min(enrichments)
                ),
            }
        )

    result: dict[str, object] = {
        "schema_version": 1,
        "status": "complete",
        "scope": (
            "Resolved first outlet events in the completed 25-case baseline "
            "matrix, normalized by the centre-accessible clean-bed void area "
            "at the physical outlet plane."
        ),
        "outlet_plane_m": outlet_plane_m,
        "matrix_sha256": sha256(matrix_path),
        "bed_data_sha256": bed_digest,
        "baseline_runs": 25,
        "crossing_runs": 7,
        "resolved_events": 42,
        "fine_particle_diameters_m": fine_diameters,
        "resolutions_um": list(resolutions_um),
        "primary_resolution_um": primary_resolution_um,
        "primary_bands": primary["bands"],
        "condition_consistency": condition_summaries,
        "resolution_summaries": resolution_summaries,
        "resolution_convergence": convergence,
        "interpretation": (
            "The clean-bed outlet mask includes confining-wall clearance and "
            "bed-sphere exclusion at x=45 mm. It does not resolve local gas "
            "flux, a hydrodynamic wall-channeling coefficient, or transient "
            "fine-particle obstruction."
        ),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "open_outlet_wall_void_area_enrichment.json"
    csv_path = out_dir / "open_outlet_wall_void_area_resolution.csv"
    condition_path = (
        out_dir / "open_outlet_wall_void_condition_consistency.csv"
    )
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(detail_rows).to_csv(csv_path, index=False)
    condition_frame.to_csv(condition_path, index=False)
    return result


def parse_args() -> argparse.Namespace:
    """Parse explicit formal inputs and output location."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-table", type=Path, required=True)
    parser.add_argument("--bed-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--outlet-plane-m", type=float, default=0.045)
    parser.add_argument(
        "--resolutions-um",
        type=float,
        nargs="+",
        default=list(DEFAULT_RESOLUTIONS_UM),
    )
    return parser.parse_args()


def main() -> None:
    """Run the outlet clean-bed void-area analysis."""

    args = parse_args()
    result = analyze(
        args.matrix_table.resolve(),
        args.bed_data.resolve(),
        args.out.resolve(),
        float(args.outlet_plane_m),
        tuple(float(value) for value in args.resolutions_um),
    )
    primary = next(
        item for item in result["primary_bands"]
        if float(item["wall_band_dp"]) == 1.0
    )
    print(
        "WALL_VOID_AREA_COMPLETE "
        f"resolution_um={result['primary_resolution_um']} "
        f"enrichment={primary['clean_bed_void_normalized_enrichment']:.6f}"
    )


if __name__ == "__main__":
    main()
