#!/usr/bin/env python3
"""Test clean-outlet wall-area normalization across three accepted beds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_outlet_wall_void_area_enrichment import (
    BANDS_DP,
    rasterize_outlet_void,
    read_liggghts_spheres,
    sha256,
)


def parse_bed_argument(value: str) -> tuple[str, Path]:
    """Parse one ``BED_ID=PATH`` command-line value."""

    if "=" not in value:
        raise argparse.ArgumentTypeError("Bed input must use BED_ID=PATH")
    bed_id, raw_path = value.split("=", 1)
    if not bed_id or not raw_path:
        raise argparse.ArgumentTypeError("Bed input must use BED_ID=PATH")
    return bed_id, Path(raw_path).resolve()


def accepted_bed_hashes(summary_path: Path) -> dict[str, str]:
    """Return the three bed-file hashes bound by the accepted CT analysis."""

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    raw_hashes = summary.get("raw_input_files", {})
    result = {
        Path(path).name.split("_reequilibrated", 1)[0].rsplit("_", 1)[-1]: digest
        for path, digest in raw_hashes.items()
        if path.startswith("beds/") and path.endswith(".data")
    }
    if not (
        {"b501", "b601"}.issubset(result)
        and set(result).issubset({"b401", "b501", "b601"})
    ):
        raise ValueError("Accepted CT summary does not bind b501 and b601")
    return result


def analyze(
    matrix_path: Path,
    accepted_ct_summary_path: Path,
    beds: dict[str, Path],
    out_dir: Path,
    *,
    outlet_plane_m: float = 0.045,
    resolution_um: float = 2.5,
) -> dict[str, object]:
    """Recalculate size-weighted outlet references for each accepted bed."""

    matrix = pd.read_csv(matrix_path)
    required = {
        "run_id",
        "status",
        "actual_fine_particle_diameter_m",
        "actual_bed_particle_diameter_m",
        "profile_domain_y_m",
        "profile_domain_z_m",
        "outlet_crossings_with_resolved_position",
        "outlet_crossings_within_0p5dp_of_any_confining_wall",
        "outlet_crossings_within_1dp_of_any_confining_wall",
    }
    if not required.issubset(matrix.columns):
        raise ValueError(f"Baseline matrix lacks {sorted(required - set(matrix))}")
    if not (
        len(matrix) == 25
        and matrix["run_id"].nunique() == 25
        and set(matrix["status"]) == {"complete"}
        and matrix["profile_domain_y_m"].nunique() == 1
        and matrix["profile_domain_z_m"].nunique() == 1
        and matrix["actual_bed_particle_diameter_m"].nunique() == 1
    ):
        raise ValueError("Baseline matrix is not the completed frozen design")
    crossing = matrix[
        matrix["outlet_crossings_with_resolved_position"] > 0
    ].copy()
    if not (
        len(crossing) == 7
        and int(crossing["outlet_crossings_with_resolved_position"].sum()) == 42
    ):
        raise ValueError("Expected 42 resolved events in seven crossing conditions")

    expected_hashes = accepted_bed_hashes(accepted_ct_summary_path)
    baseline_bed_hashes = {
        str(value)
        for value in matrix.get("bed_data_sha256", pd.Series(dtype=str))
        if isinstance(value, str) and len(value) == 64
    }
    if len(baseline_bed_hashes) != 1:
        raise ValueError("Baseline matrix does not bind one b401 bed")
    baseline_b401_hash = next(iter(baseline_bed_hashes))
    if (
        "b401" in expected_hashes
        and expected_hashes["b401"] != baseline_b401_hash
    ):
        raise ValueError("Accepted CT and baseline b401 hashes disagree")
    expected_hashes["b401"] = baseline_b401_hash
    if set(beds) != set(expected_hashes):
        raise ValueError("Exactly b401, b501 and b601 are required")
    bed_hashes = {bed_id: sha256(path) for bed_id, path in beds.items()}
    if bed_hashes != expected_hashes:
        raise ValueError("Bed files do not match the accepted CT provenance")

    width_m = float(matrix["profile_domain_y_m"].iloc[0])
    height_m = float(matrix["profile_domain_z_m"].iloc[0])
    bed_diameter_m = float(matrix["actual_bed_particle_diameter_m"].iloc[0])
    diameters = sorted(
        float(value) for value in matrix["actual_fine_particle_diameter_m"].unique()
    )
    if len(diameters) != 5:
        raise ValueError("Expected five fine-particle diameters")

    detail_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for bed_id, bed_path in sorted(beds.items()):
        spheres = read_liggghts_spheres(bed_path)
        by_size: dict[float, dict[str, object]] = {}
        for diameter in diameters:
            raster = rasterize_outlet_void(
                spheres,
                outlet_plane_m=outlet_plane_m,
                width_m=width_m,
                height_m=height_m,
                fine_radius_m=diameter / 2.0,
                bed_diameter_m=bed_diameter_m,
                target_resolution_m=resolution_um * 1.0e-6,
            )
            by_size[diameter] = raster
            for band in raster["bands"]:
                detail_rows.append(
                    {
                        "bed_id": bed_id,
                        "bed_data_sha256": bed_hashes[bed_id],
                        "fine_particle_diameter_m": diameter,
                        "target_resolution_um": resolution_um,
                        "outlet_intersecting_bed_spheres": raster[
                            "outlet_intersecting_bed_spheres"
                        ],
                        "centre_accessible_void_fraction": raster[
                            "centre_accessible_void_fraction"
                        ],
                        **band,
                    }
                )

        for band_dp in BANDS_DP:
            observed_column = (
                "outlet_crossings_within_0p5dp_of_any_confining_wall"
                if band_dp == 0.5
                else "outlet_crossings_within_1dp_of_any_confining_wall"
            )
            observed = int(crossing[observed_column].sum())
            resolved = int(
                crossing["outlet_crossings_with_resolved_position"].sum()
            )
            expected_events = 0.0
            for row in crossing.itertuples(index=False):
                band = next(
                    item
                    for item in by_size[
                        float(row.actual_fine_particle_diameter_m)
                    ]["bands"]
                    if float(item["wall_band_dp"]) == band_dp
                )
                expected_events += int(
                    row.outlet_crossings_with_resolved_position
                ) * float(band["clean_bed_accessible_void_area_fraction"])
            expected_fraction = expected_events / resolved
            observed_fraction = observed / resolved
            summaries.append(
                {
                    "bed_id": bed_id,
                    "wall_band_dp": band_dp,
                    "resolved_events_from_b401": resolved,
                    "observed_wall_events_from_b401": observed,
                    "observed_wall_fraction_from_b401": observed_fraction,
                    "size_weighted_clean_bed_reference_fraction": expected_fraction,
                    "reference_substitution_enrichment": (
                        observed_fraction / expected_fraction
                    ),
                }
            )

    summary_frame = pd.DataFrame(summaries)
    band_summaries: list[dict[str, object]] = []
    for band_dp, frame in summary_frame.groupby("wall_band_dp", sort=True):
        references = frame[
            "size_weighted_clean_bed_reference_fraction"
        ].to_numpy(dtype=float)
        enrichments = frame["reference_substitution_enrichment"].to_numpy(
            dtype=float
        )
        b401 = frame.loc[frame["bed_id"] == "b401"].iloc[0]
        band_summaries.append(
            {
                "wall_band_dp": float(band_dp),
                "bed_count": int(len(frame)),
                "reference_fraction_min": float(references.min()),
                "reference_fraction_max": float(references.max()),
                "reference_fraction_cv": float(
                    references.std(ddof=1) / references.mean()
                ),
                "reference_substitution_enrichment_min": float(enrichments.min()),
                "reference_substitution_enrichment_max": float(enrichments.max()),
                "physically_paired_b401_enrichment": float(
                    b401["reference_substitution_enrichment"]
                ),
            }
        )

    result: dict[str, object] = {
        "schema_version": 1,
        "status": "complete_three_bed_clean_outlet_reference_sensitivity",
        "scope": (
            "Static denominator sensitivity across the three accepted clean "
            "beds. First-passage events occurred in b401; b501 and b601 are "
            "reference substitutions, not replicated crossing experiments."
        ),
        "matrix_sha256": sha256(matrix_path),
        "accepted_ct_summary_sha256": sha256(accepted_ct_summary_path),
        "bed_data_sha256": bed_hashes,
        "bed_count": len(beds),
        "crossing_condition_count": len(crossing),
        "resolved_events_from_b401": int(
            crossing["outlet_crossings_with_resolved_position"].sum()
        ),
        "resolution_um": resolution_um,
        "outlet_plane_m": outlet_plane_m,
        "bands": band_summaries,
        "interpretation": (
            "The calculation tests whether the clean-bed outlet-area "
            "denominator is unusually specific to b401. It does not show "
            "first-passage replication across independent beds or local gas "
            "flux redistribution."
        ),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(detail_rows).to_csv(
        out_dir / "open_outlet_wall_void_three_bed_detail.csv", index=False
    )
    summary_frame.to_csv(
        out_dir / "open_outlet_wall_void_three_bed_summary.csv", index=False
    )
    (out_dir / "open_outlet_wall_void_three_bed_sensitivity.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    """Parse explicit source and output paths."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-table", type=Path, required=True)
    parser.add_argument("--accepted-ct-summary", type=Path, required=True)
    parser.add_argument(
        "--bed-data",
        action="append",
        type=parse_bed_argument,
        required=True,
        help="Repeat as b401=PATH, b501=PATH and b601=PATH.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--outlet-plane-m", type=float, default=0.045)
    parser.add_argument("--resolution-um", type=float, default=2.5)
    return parser.parse_args()


def main() -> None:
    """Run and report the three-bed denominator sensitivity."""

    args = parse_args()
    beds = dict(args.bed_data)
    if len(beds) != len(args.bed_data):
        raise ValueError("Duplicate bed identifiers are not allowed")
    result = analyze(
        args.matrix_table.resolve(),
        args.accepted_ct_summary.resolve(),
        beds,
        args.out.resolve(),
        outlet_plane_m=float(args.outlet_plane_m),
        resolution_um=float(args.resolution_um),
    )
    print(
        "WALL_VOID_THREE_BED_SENSITIVITY_COMPLETE "
        f"beds={result['bed_count']} "
        f"events={result['resolved_events_from_b401']}"
    )


if __name__ == "__main__":
    main()
