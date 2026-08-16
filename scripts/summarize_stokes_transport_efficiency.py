#!/usr/bin/env python3
"""Compare saved axial transport with matched contact-free Stokes motion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from synthesize_open_outlet_evidence import unobstructed_stokes_displacement


REQUIRED_COLUMNS = {
    "particle_id",
    "first_observed_x_m",
    "first_observed_vx_m_s",
    "residence_or_censor_time_s",
    "net_axial_displacement_m",
}


def response_time_s(diameter_m: float, density_kg_m3: float, viscosity_pa_s: float) -> float:
    """Return the Stokes particle response time ``rho*d**2/(18*mu)``."""
    if diameter_m <= 0.0 or density_kg_m3 <= 0.0 or viscosity_pa_s <= 0.0:
        raise ValueError("diameter, density and viscosity must be positive")
    return density_kg_m3 * diameter_m**2 / (18.0 * viscosity_pa_s)


def add_transport_efficiency(
    particles: pd.DataFrame,
    diameter_m: float,
    density_kg_m3: float,
    viscosity_pa_s: float,
    gas_velocity_m_s: float,
) -> pd.DataFrame:
    """Add free-Stokes displacement and actual-to-free displacement ratio.

    The analytical reference starts from each particle's first saved position
    and axial velocity and is evaluated at its observed age. It therefore
    separates insufficient travel time from contact- and geometry-induced
    retardation without assuming that a censored particle is permanently
    retained.
    """
    missing = REQUIRED_COLUMNS.difference(particles.columns)
    if missing:
        raise ValueError(f"particle table lacks columns: {sorted(missing)}")
    if gas_velocity_m_s <= 0.0:
        raise ValueError("gas velocity must be positive")

    output = particles.copy()
    tau_s = response_time_s(diameter_m, density_kg_m3, viscosity_pa_s)
    age_s = pd.to_numeric(
        output["residence_or_censor_time_s"], errors="coerce"
    ).to_numpy(dtype=float)
    initial_velocity = pd.to_numeric(
        output["first_observed_vx_m_s"], errors="coerce"
    ).to_numpy(dtype=float)
    actual = pd.to_numeric(
        output["net_axial_displacement_m"], errors="coerce"
    ).to_numpy(dtype=float)
    free = unobstructed_stokes_displacement(
        age_s, initial_velocity, gas_velocity_m_s, tau_s
    )
    efficiency = np.divide(
        actual,
        free,
        out=np.full_like(actual, np.nan),
        where=np.isfinite(actual) & np.isfinite(free) & (free > 0.0),
    )
    output["stokes_response_time_s"] = tau_s
    output["unobstructed_stokes_displacement_m"] = free
    output["axial_transport_efficiency_vs_unobstructed_stokes"] = efficiency
    output["final_observed_x_m"] = pd.to_numeric(
        output["first_observed_x_m"], errors="coerce"
    ) + actual
    output["unobstructed_final_x_m"] = pd.to_numeric(
        output["first_observed_x_m"], errors="coerce"
    ) + free
    return output


def finite_quantiles(values: pd.Series) -> dict[str, float]:
    """Return fixed quantiles after dropping nonfinite values."""
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        raise ValueError("cannot summarize a column without finite values")
    probabilities = (0.0, 0.1, 0.5, 0.9, 0.99, 1.0)
    names = ("minimum", "q10", "median", "q90", "q99", "maximum")
    return {
        name: float(value)
        for name, value in zip(names, np.quantile(array, probabilities))
    }


def summarize_efficiency(particles: pd.DataFrame) -> dict[str, object]:
    """Summarize whole-cloud transport and identify the leading particle."""
    if particles.empty:
        raise ValueError("particle table is empty")
    leading_index = pd.to_numeric(
        particles["final_observed_x_m"], errors="coerce"
    ).idxmax()
    leading = particles.loc[leading_index]
    return {
        "particle_count": int(len(particles)),
        "stokes_response_time_s": float(leading["stokes_response_time_s"]),
        "observed_age_s": finite_quantiles(particles["residence_or_censor_time_s"]),
        "actual_axial_displacement_m": finite_quantiles(
            particles["net_axial_displacement_m"]
        ),
        "unobstructed_stokes_displacement_m": finite_quantiles(
            particles["unobstructed_stokes_displacement_m"]
        ),
        "axial_transport_efficiency_vs_unobstructed_stokes": finite_quantiles(
            particles["axial_transport_efficiency_vs_unobstructed_stokes"]
        ),
        "leading_particle": {
            "particle_id": int(leading["particle_id"]),
            "observed_age_s": float(leading["residence_or_censor_time_s"]),
            "final_observed_x_m": float(leading["final_observed_x_m"]),
            "unobstructed_final_x_m": float(leading["unobstructed_final_x_m"]),
            "actual_axial_displacement_m": float(leading["net_axial_displacement_m"]),
            "unobstructed_stokes_displacement_m": float(
                leading["unobstructed_stokes_displacement_m"]
            ),
            "axial_transport_efficiency_vs_unobstructed_stokes": float(
                leading["axial_transport_efficiency_vs_unobstructed_stokes"]
            ),
        },
        "interpretation_scope": (
            "Snapshot-specific comparison with contact-free one-way Stokes motion; "
            "it does not classify censored particles as permanently retained."
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", required=True, type=Path)
    parser.add_argument("--diameter", required=True, type=float, help="Fine-particle diameter (m).")
    parser.add_argument("--density", required=True, type=float, help="Fine-particle density (kg/m3).")
    parser.add_argument("--viscosity", required=True, type=float, help="Gas dynamic viscosity (Pa s).")
    parser.add_argument("--gas-velocity", required=True, type=float, help="Prescribed axial gas velocity (m/s).")
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--out-particles", type=Path)
    return parser.parse_args()


def main() -> int:
    """Run the transport-efficiency comparison and save reproducible outputs."""
    args = parse_args()
    particles = pd.read_csv(args.particles)
    enriched = add_transport_efficiency(
        particles,
        args.diameter,
        args.density,
        args.viscosity,
        args.gas_velocity,
    )
    summary = summarize_efficiency(enriched)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.out_particles is not None:
        args.out_particles.parent.mkdir(parents=True, exist_ok=True)
        enriched.to_csv(args.out_particles, index=False)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
