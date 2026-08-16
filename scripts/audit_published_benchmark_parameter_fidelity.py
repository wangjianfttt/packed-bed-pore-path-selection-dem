#!/usr/bin/env python3
"""Audit source-reported, adapted, and unreported Kikuchi benchmark controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


EXACT_SOURCE_VALUES = {
    "source.doi": "10.2355/isijinternational.55.1313",
    "source.figure": 4,
    "particles.bed_number": 813,
    "particles.bed_diameter_m": 0.01,
    "particles.fine_diameter_m": 0.0005,
    "particles.density_kg_m3": 3950.0,
    "contact.youngs_modulus_pa": 400.0e9,
    "contact.poisson_ratio": 0.24,
    "contact.friction": 0.5,
    "contact.rolling_friction": 0.1,
    "feeding.mass_rate_kg_s": 0.015,
    "geometry.bed_height_target_m": 0.1,
}

SOURCE_TIMESTEPS_S = {
    "integration.transport_dt_s": 1.0e-6,
    "integration.bed_dt_s": 1.0e-5,
}


def nested_value(data: dict[str, object], dotted: str) -> object:
    """Return a value from a nested mapping using a dotted key."""
    current: object = data
    for key in dotted.split("."):
        if not isinstance(current, dict) or key not in current:
            raise KeyError(dotted)
        current = current[key]
    return current


def equal_value(observed: object, expected: object) -> bool:
    """Compare numeric controls tightly and text controls exactly."""
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            return abs(float(observed) - float(expected)) <= max(
                1.0e-15, 1.0e-12 * abs(float(expected))
            )
        except (TypeError, ValueError):
            return False
    return observed == expected


def audit(config: dict[str, object]) -> dict[str, object]:
    """Classify benchmark controls and enforce source-fidelity boundaries."""
    exact_rows = []
    for key, expected in EXACT_SOURCE_VALUES.items():
        try:
            observed = nested_value(config, key)
        except KeyError:
            observed = None
        exact_rows.append(
            {
                "parameter": key,
                "source_value": expected,
                "model_value": observed,
                "classification": "source_reported_exact_match",
                "passed": equal_value(observed, expected),
            }
        )

    timestep_rows = []
    for key, source_value in SOURCE_TIMESTEPS_S.items():
        try:
            observed = float(nested_value(config, key))
        except (KeyError, TypeError, ValueError):
            observed = float("nan")
        timestep_rows.append(
            {
                "parameter": key,
                "source_value_s": source_value,
                "model_value_s": observed,
                "classification": "declared_conservative_numerical_refinement",
                "reason": "The source timestep is reduced for the present solver and stiff-contact stability audit.",
                "passed": observed > 0.0 and observed <= source_value,
            }
        )

    restitution = set(float(value) for value in nested_value(config, "contact.restitution_values"))
    characteristic_velocity = set(
        float(value)
        for value in nested_value(config, "contact.characteristic_velocity_values_m_s")
    )
    source_derived_rows = [
        {
            "parameter": "geometry.feed_radius_m",
            "source_status": "derived from the reported 7 mm funnel-stem inner diameter",
            "source_value": 0.0035,
            "model_value": nested_value(config, "geometry.feed_radius_m"),
            "classification": "source_derived_geometric_scale",
            "passed": equal_value(nested_value(config, "geometry.feed_radius_m"), 0.0035),
        },
        {
            "parameter": "geometry.source_outlet_clearance_m",
            "source_status": "reported tube outlet 10 mm above the packed-bed top",
            "source_value": 0.01,
            "model_value": nested_value(config, "geometry.source_outlet_clearance_m"),
            "classification": "source_reported_exact_match",
            "passed": equal_value(
                nested_value(config, "geometry.source_outlet_clearance_m"), 0.01
            ),
        },
    ]

    unreported_rows = [
        {
            "parameter": "contact.restitution_values",
            "source_status": "not reported",
            "model_values": sorted(restitution),
            "classification": "predeclared_sensitivity_not_source_match",
            "passed": restitution == {0.3, 0.5, 0.7},
        },
        {
            "parameter": "contact.characteristic_velocity_values_m_s",
            "source_status": "not reported for the Hooke implementation",
            "model_values": sorted(characteristic_velocity),
            "classification": "predeclared_sensitivity_not_source_match",
            "passed": characteristic_velocity == {0.5, 1.0, 2.0},
        },
        {
            "parameter": "feeding.insertion_algorithm_velocity_and_funnel_wall",
            "source_status": (
                "The source reports a funnel-shaped DEM wall and apparatus dimensions, "
                "but not the DEM insertion algorithm, insertion-region height, or initial velocity."
            ),
            "model_values": {
                "algorithm": nested_value(config, "feeding.insertion_algorithm"),
                "initial_velocity_m_s": nested_value(config, "feeding.initial_velocity_m_s"),
                "feed_region_height_m": nested_value(config, "geometry.feed_region_height_m"),
                "funnel_wall_implemented": nested_value(config, "geometry.funnel_wall_implemented"),
            },
            "classification": "declared_source_geometry_approximation_requiring_sensitivity",
            "passed": bool(
                nested_value(config, "feeding.insertion_algorithm")
                == "liggghts_insert_rate_region"
                and len(nested_value(config, "feeding.initial_velocity_m_s")) == 3
                and float(nested_value(config, "geometry.feed_region_height_m")) > 0.0
                and nested_value(config, "geometry.funnel_wall_implemented") is False
            ),
        },
        {
            "parameter": "geometry.collection_boundary",
            "source_status": (
                "The source counts particles that passed the bed bottom; the "
                "post-crossing numerical boundary treatment is not reported."
            ),
            "model_values": {
                "counting_plane_m": nested_value(config, "geometry.counting_plane_m"),
                "domain_z_min_m": nested_value(config, "geometry.domain_z_min_m"),
                "open_collector": nested_value(config, "geometry.open_collector"),
            },
            "classification": "declared_collection_boundary_interpretation",
            "reason": (
                "First passage is counted at z=0 and crossed particles leave "
                "without a rebound wall that could alter later arrivals."
            ),
            "passed": bool(
                equal_value(nested_value(config, "geometry.counting_plane_m"), 0.0)
                and float(nested_value(config, "geometry.domain_z_min_m")) < 0.0
                and nested_value(config, "geometry.open_collector") is True
            ),
        },
    ]

    geometry_note = {
        "parameter": "geometry.cylinder_radius_m",
        "source_experimental_tube_radius_m": 0.05,
        "source_dem_radius_m": 0.05,
        "source_glass_funnel_radius_m": 0.045,
        "source_figure_outer_marker_radius_m": 0.05,
        "model_radius_m": nested_value(config, "geometry.cylinder_radius_m"),
        "classification": "source_reported_exact_match",
        "handling": (
            "Use the reported 0.05 m experimental-tube and DEM radius and retain "
            "all nine Figure 4 collection radii. The separate 0.045 m radius "
            "describes the glass funnel, not the packed-bed tube."
        ),
        "passed": equal_value(nested_value(config, "geometry.cylinder_radius_m"), 0.05),
    }
    bed_top_rows = nested_value(config, "geometry.bed_top_by_seed_m")
    realized_clearance_note = {
        "parameter": "geometry.bed_top_by_seed_m",
        "source_status": "measured from each settled benchmark bed",
        "model_values": bed_top_rows,
        "classification": "realized_bed_geometry_used_for_source_clearance",
        "passed": bool(
            isinstance(bed_top_rows, dict)
            and set(bed_top_rows) == {"401", "501", "601"}
            and all(float(value) > 0.0 for value in bed_top_rows.values())
        ),
    }
    rows = [
        *exact_rows,
        *source_derived_rows,
        *timestep_rows,
        *unreported_rows,
        geometry_note,
        realized_clearance_note,
    ]
    return {
        "source_doi": EXACT_SOURCE_VALUES["source.doi"],
        "source_table": "Kikuchi et al. (2015), Tables 1 and 2 and Section 3",
        "exact_source_match_count": sum(bool(row["passed"]) for row in exact_rows),
        "exact_source_match_required": len(exact_rows),
        "rows": rows,
        "passed": all(bool(row["passed"]) for row in rows),
        "scope": (
            "A passing audit proves transparent parameter transcription and "
            "declared adaptations; it does not prove agreement with the experiment."
        ),
    }


def main() -> int:
    """Read YAML, write the fidelity audit, and fail on any mismatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    result = audit(config)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
