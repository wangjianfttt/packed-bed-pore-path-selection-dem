#!/usr/bin/env python3
"""Quantify the rolling-torque mismatch in the Kikuchi benchmark mapping."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    """Parse the translation configuration and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", required=True)
    return parser.parse_args()


def effective_radius(radius_i_m: float, radius_j_m: float) -> float:
    """Return the reduced radius for a two-sphere contact."""
    if radius_i_m <= 0.0 or radius_j_m <= 0.0:
        raise ValueError("Particle radii must be positive")
    return radius_i_m * radius_j_m / (radius_i_m + radius_j_m)


def equivalent_cdt_coefficient(alpha: float, overlap_ratio: float) -> float:
    """Return the CDT coefficient matching the source torque at one overlap.

    With ``b = sqrt(Reff * overlap)``, equality between
    ``(3/8) alpha b Fn`` and ``mu_r Fn Reff`` gives
    ``mu_r = (3/8) alpha sqrt(overlap/Reff)``.
    """
    if alpha < 0.0:
        raise ValueError("Source rolling coefficient must be nonnegative")
    if overlap_ratio < 0.0:
        raise ValueError("Overlap ratio must be nonnegative")
    return 3.0 / 8.0 * alpha * math.sqrt(overlap_ratio)


def hooke_stiffness(
    radius_i_m: float,
    radius_j_m: float,
    density_kg_m3: float,
    youngs_modulus_pa: float,
    poisson_ratio: float,
    characteristic_velocity_m_s: float,
) -> float:
    """Return the LIGGGHTS linear-Hooke normal stiffness for two spheres."""
    values = (
        radius_i_m,
        radius_j_m,
        density_kg_m3,
        youngs_modulus_pa,
        characteristic_velocity_m_s,
    )
    if any(value <= 0.0 for value in values):
        raise ValueError("Hooke-contact radii and material values must be positive")
    if not 0.0 <= poisson_ratio < 0.5:
        raise ValueError("Poisson ratio must lie in [0, 0.5)")
    reff = effective_radius(radius_i_m, radius_j_m)
    mass_i = 4.0 / 3.0 * math.pi * radius_i_m**3 * density_kg_m3
    mass_j = 4.0 / 3.0 * math.pi * radius_j_m**3 * density_kg_m3
    meff = mass_i * mass_j / (mass_i + mass_j)
    yeff = youngs_modulus_pa / (2.0 * (1.0 - poisson_ratio**2))
    sqrt_reff = math.sqrt(reff)
    return (
        16.0
        / 15.0
        * sqrt_reff
        * yeff
        * (
            15.0
            * meff
            * characteristic_velocity_m_s**2
            / (16.0 * sqrt_reff * yeff)
        )
        ** 0.2
    )


def build_translation(config: dict[str, object]) -> tuple[pd.DataFrame, dict[str, object]]:
    """Return overlap-dependent torque translation rows and an interpretation."""
    source = config["source_model"]
    cdt = config["liggghts_cdt_model"]
    alpha = float(source["rolling_coefficient_alpha"])
    current = float(cdt["rolling_coefficient"])
    if current < 0.0:
        raise ValueError("LIGGGHTS rolling coefficient must be nonnegative")
    overlap_ratios = [float(value) for value in config["overlap_to_effective_radius"]]
    if not overlap_ratios:
        raise ValueError("At least one overlap ratio is required")

    pair_radii = {
        name: effective_radius(
            float(values["radius_i_m"]), float(values["radius_j_m"])
        )
        for name, values in config["particle_pairs"].items()
    }
    material = config["hooke_contact"]
    fine_radius = float(config["particle_pairs"]["fine_fine"]["radius_i_m"])
    fine_mass = (
        4.0
        / 3.0
        * math.pi
        * fine_radius**3
        * float(material["density_kg_m3"])
    )
    fine_weight = fine_mass * float(material["gravity_m_s2"])
    rows = []
    for pair_name, reff in pair_radii.items():
        for overlap_ratio in overlap_ratios:
            equivalent = equivalent_cdt_coefficient(alpha, overlap_ratio)
            rows.append(
                {
                    "particle_pair": pair_name,
                    "effective_radius_m": reff,
                    "overlap_to_effective_radius": overlap_ratio,
                    "overlap_m": overlap_ratio * reff,
                    "source_alpha": alpha,
                    "equivalent_liggghts_cdt_coefficient": equivalent,
                    "current_liggghts_cdt_coefficient": current,
                    "current_to_source_torque_ratio": (
                        math.inf if equivalent == 0.0 else current / equivalent
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    force_rows = []
    for pair_name, values in config["particle_pairs"].items():
        radius_i = float(values["radius_i_m"])
        radius_j = float(values["radius_j_m"])
        reff = pair_radii[pair_name]
        stiffness = hooke_stiffness(
            radius_i,
            radius_j,
            float(material["density_kg_m3"]),
            float(material["youngs_modulus_pa"]),
            float(material["poisson_ratio"]),
            float(material["characteristic_velocity_m_s"]),
        )
        for multiplier in material["fine_weight_multipliers"]:
            force = float(multiplier) * fine_weight
            overlap = force / stiffness
            ratio = overlap / reff
            equivalent = equivalent_cdt_coefficient(alpha, ratio)
            force_rows.append(
                {
                    "particle_pair": pair_name,
                    "fine_weight_multiplier": float(multiplier),
                    "normal_force_n": force,
                    "hooke_stiffness_n_m": stiffness,
                    "overlap_m": overlap,
                    "overlap_to_effective_radius": ratio,
                    "equivalent_liggghts_cdt_coefficient": equivalent,
                    "current_to_source_torque_ratio": current / equivalent,
                }
            )
    force_frame = pd.DataFrame(force_rows)
    finite_ratio = frame["current_to_source_torque_ratio"].replace(
        [math.inf, -math.inf], pd.NA
    ).dropna()
    summary = {
        "status": "model_law_mismatch_quantified",
        "source_torque_law": str(source["torque_law"]),
        "liggghts_cdt_torque_law": str(cdt["torque_law"]),
        "contact_radius_approximation": str(source["contact_radius_approximation"]),
        "source_alpha": alpha,
        "source_pdf_sha256": str(source["source_pdf_sha256"]),
        "current_liggghts_cdt_coefficient": current,
        "liggghts_cdt_implementation": {
            "file": str(cdt["implementation_file"]),
            "lines": list(cdt["implementation_lines"]),
            "sha256": str(cdt["implementation_sha256"]),
        },
        "liggghts_hooke_implementation": {
            "file": str(material["implementation_file"]),
            "lines": list(material["implementation_lines"]),
            "sha256": str(material["implementation_sha256"]),
            "solver_binary_sha256": str(material["solver_binary_sha256"]),
        },
        "minimum_current_to_source_torque_ratio": float(finite_ratio.min()),
        "maximum_current_to_source_torque_ratio": float(finite_ratio.max()),
        "hooke_force_scale_translation": force_frame.to_dict(orient="records"),
        "scientific_interpretation": (
            "The numerical value 0.1 is not transferable between the two rolling "
            "laws. The current CDT benchmark applies a larger rolling torque over "
            "the declared small-overlap range. This can increase pore-throat "
            "retention and must be resolved independently of radial-profile fitting."
        ),
        "required_next_evidence": [
            "source-law rolling implementation or independent angle-of-repose calibration",
            "single-contact torque verification",
            "rerun of the published packed-bed comparison without profile-based tuning",
        ],
    }
    return frame, summary


def main() -> int:
    """Write the rolling-law translation table and strict JSON summary."""
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    frame, summary = build_translation(config)
    out_csv = Path(args.out_csv)
    out_json = Path(args.out_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False)
    summary["table_path"] = str(out_csv.resolve())
    out_json.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
