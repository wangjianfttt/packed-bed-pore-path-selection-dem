#!/usr/bin/env python3
"""Normalize resolved outlet wall events by accessible cross-sectional area."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


BANDS_DP = (0.5, 1.0)
BAND_COLUMNS = {
    0.5: "outlet_crossings_within_0p5dp_of_any_confining_wall",
    1.0: "outlet_crossings_within_1dp_of_any_confining_wall",
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of the formal matrix table."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def uniform_accessible_wall_fraction(
    width_m: float,
    height_m: float,
    particle_radius_m: float,
    wall_band_m: float,
) -> float:
    """Return the wall-band fraction for uniformly distributed sphere centres."""

    accessible_width = width_m - 2.0 * particle_radius_m
    accessible_height = height_m - 2.0 * particle_radius_m
    if accessible_width <= 0.0 or accessible_height <= 0.0:
        raise ValueError("Particle does not fit within the cross-section")
    if wall_band_m < 0.0:
        raise ValueError("Wall-band width must be non-negative")
    core_width = max(accessible_width - 2.0 * wall_band_m, 0.0)
    core_height = max(accessible_height - 2.0 * wall_band_m, 0.0)
    return 1.0 - core_width * core_height / (
        accessible_width * accessible_height
    )


def _read_matrix(source: Path) -> list[dict[str, str]]:
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 25 or len({row["run_id"] for row in rows}) != 25:
        raise ValueError("Expected 25 unique baseline-matrix runs")
    if any(row["status"] != "complete" for row in rows):
        raise ValueError("Every baseline run must be complete")
    return rows


def _band_summary(
    crossing_rows: list[dict[str, str]],
    band_dp: float,
    omitted_run: str | None = None,
) -> dict[str, float | int]:
    observed = 0
    resolved = 0
    expected = 0.0
    for row in crossing_rows:
        if row["run_id"] == omitted_run:
            continue
        events = int(row["outlet_crossings_with_resolved_position"])
        radius = float(row["actual_fine_particle_diameter_m"]) / 2.0
        bed_diameter = float(row["bed_particle_diameter_m_for_wall_bands"])
        area_fraction = uniform_accessible_wall_fraction(
            float(row["profile_domain_y_m"]),
            float(row["profile_domain_z_m"]),
            radius,
            band_dp * bed_diameter,
        )
        resolved += events
        observed += int(row[BAND_COLUMNS[band_dp]])
        expected += events * area_fraction
    if resolved == 0 or expected == 0.0:
        raise ValueError("Wall enrichment requires resolved crossing events")
    observed_fraction = observed / resolved
    expected_fraction = expected / resolved
    return {
        "resolved_events": resolved,
        "observed_wall_events": observed,
        "observed_wall_fraction": observed_fraction,
        "uniform_accessible_area_expected_events": expected,
        "uniform_accessible_area_fraction": expected_fraction,
        "geometry_normalized_enrichment": observed_fraction / expected_fraction,
    }


def analyze(source: Path, out_dir: Path) -> dict[str, object]:
    """Write area-normalized wall-event summaries and leave-one-run sensitivity."""

    rows = _read_matrix(source)
    crossing_rows = [
        row for row in rows if int(row["outlet_crossings_with_resolved_position"]) > 0
    ]
    if len(crossing_rows) != 7:
        raise ValueError("Expected seven baseline runs with resolved outlet events")
    if sum(int(row["outlet_crossings_with_resolved_position"]) for row in rows) != 42:
        raise ValueError("Expected 42 resolved baseline outlet events")

    summaries: list[dict[str, object]] = []
    for band_dp in BANDS_DP:
        full = _band_summary(crossing_rows, band_dp)
        leave_one_out = [
            _band_summary(crossing_rows, band_dp, row["run_id"])
            for row in crossing_rows
        ]
        summaries.append(
            {
                "wall_band_dp": band_dp,
                **full,
                "leave_one_crossing_run_out_observed_fraction_min": min(
                    row["observed_wall_fraction"] for row in leave_one_out
                ),
                "leave_one_crossing_run_out_observed_fraction_max": max(
                    row["observed_wall_fraction"] for row in leave_one_out
                ),
                "leave_one_crossing_run_out_enrichment_min": min(
                    row["geometry_normalized_enrichment"] for row in leave_one_out
                ),
                "leave_one_crossing_run_out_enrichment_max": max(
                    row["geometry_normalized_enrichment"] for row in leave_one_out
                ),
            }
        )

    result: dict[str, object] = {
        "schema_version": 1,
        "status": "complete",
        "scope": (
            "Resolved first outlet events in the completed 25-case baseline "
            "matrix, normalized by the rectangular area accessible to a sphere "
            "centre of the corresponding fine-particle diameter."
        ),
        "input_csv": str(source.resolve()),
        "input_sha256": sha256(source),
        "baseline_runs": len(rows),
        "runs_with_resolved_events": len(crossing_rows),
        "resolved_events": 42,
        "bands": summaries,
        "interpretation": (
            "This is a geometry-only uniform-centre reference. It demonstrates "
            "boundary-biased outlet pathways relative to available area, but it "
            "does not represent the packed-bed void-area distribution, local gas "
            "flux, or a hydrodynamic wall-channeling coefficient."
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "open_outlet_wall_geometry_enrichment.json"
    csv_path = out_dir / "open_outlet_wall_geometry_enrichment.csv"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    result["json"] = str(json_path.resolve())
    result["csv"] = str(csv_path.resolve())
    return result


def parse_args() -> argparse.Namespace:
    """Parse the formal matrix table and output directory."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Run the geometry-normalized wall-event calculation."""

    args = parse_args()
    print(json.dumps(analyze(args.matrix_table, args.out), indent=2))


if __name__ == "__main__":
    main()
