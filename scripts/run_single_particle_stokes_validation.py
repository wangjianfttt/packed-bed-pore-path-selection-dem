#!/usr/bin/env python3
"""Run and analyse a single-particle LIGGGHTS Stokes-drag benchmark."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Validation YAML configuration.")
    parser.add_argument("--case-dir", required=True, help="Generated LIGGGHTS case directory.")
    parser.add_argument("--out-dir", required=True, help="Directory for CSV, JSON, and figures.")
    parser.add_argument("--liggghts-bin", help="Run the case with this executable; omit for generation only.")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate the benchmark configuration."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    required = {
        "particle_diameter_m",
        "particle_density_kg_m3",
        "gas_viscosity_pa_s",
        "gas_velocity_m_s",
        "time_step_s",
        "simulation_time_s",
        "output_interval_steps",
        "domain_size_m",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"Missing validation parameter(s): {', '.join(missing)}")
    return config


def particle_relaxation_time(config: dict[str, Any]) -> float:
    """Return the Stokes particle relaxation time rho*d^2/(18*mu)."""
    return (
        float(config["particle_density_kg_m3"])
        * float(config["particle_diameter_m"]) ** 2
        / (18.0 * float(config["gas_viscosity_pa_s"]))
    )


def render_input(config: dict[str, Any]) -> str:
    """Render a contact-free periodic single-particle validation input."""
    diameter = float(config["particle_diameter_m"])
    density = float(config["particle_density_kg_m3"])
    viscosity = float(config["gas_viscosity_pa_s"])
    gas_velocity = float(config["gas_velocity_m_s"])
    dt = float(config["time_step_s"])
    steps = int(round(float(config["simulation_time_s"]) / dt))
    output = int(config["output_interval_steps"])
    domain = float(config["domain_size_m"])
    center = 0.5 * domain
    reference_position = 0.2 * domain
    coefficient = 3.0 * math.pi * viscosity * diameter
    youngs = float(config.get("youngs_modulus_pa", 9.0e10))
    poisson = float(config.get("poissons_ratio", 0.25))
    restitution = float(config.get("restitution", 0.5))
    friction = float(config.get("friction", 0.3))
    return f"""# Solver-level verification of the velocity-dependent Stokes addforce implementation.
units si
atom_style granular
boundary p p p
newton off
communicate mode single vel yes
hard_particles yes

region domain block 0 {domain:.12g} 0 {domain:.12g} 0 {domain:.12g} units box
create_box 2 domain
create_atoms 1 single {reference_position:.12g} {reference_position:.12g} {reference_position:.12g} units box
create_atoms 2 single {center:.12g} {center:.12g} {center:.12g} units box
set group all diameter {diameter:.12g}
set group all density {density:.12g}
velocity all set 0.0 0.0 0.0

fix youngs all property/global youngsModulus peratomtype {youngs:.12g} {youngs:.12g}
fix poissons all property/global poissonsRatio peratomtype {poisson:.12g} {poisson:.12g}
fix restitution all property/global coefficientRestitution peratomtypepair 2 {restitution:.12g} {restitution:.12g} {restitution:.12g} {restitution:.12g}
fix friction all property/global coefficientFriction peratomtypepair 2 {friction:.12g} {friction:.12g} {friction:.12g} {friction:.12g}
pair_style gran model hertz tangential history
pair_coeff * *
neigh_modify delay 0

fix integrator all nve/sphere
variable stokes_drag atom (type==2)*{coefficient:.12g}*({gas_velocity:.12g}-vx)
fix drag all addforce v_stokes_drag 0.0 0.0

timestep {dt:.12g}
thermo {output}
thermo_style custom step time atoms ke
group tracer type 2
dump trajectory tracer custom {output} single_particle_stokes.dump id type x y z vx vy vz radius
dump_modify trajectory sort id
run {steps}
"""


def read_single_particle_dump(path: Path, dt: float) -> pd.DataFrame:
    """Read timestep and velocity from a one-particle LIGGGHTS custom dump."""
    lines = path.read_text(encoding="utf-8").splitlines()
    records: list[dict[str, float]] = []
    i = 0
    while i < len(lines):
        if lines[i] != "ITEM: TIMESTEP":
            i += 1
            continue
        step = int(lines[i + 1])
        atom_header_index = i + 8
        fields = lines[atom_header_index].split()[2:]
        values = lines[atom_header_index + 1].split()
        row = dict(zip(fields, values))
        records.append({"step": step, "time_s": step * dt, "vx_dem_m_s": float(row["vx"])})
        i = atom_header_index + 2
    if not records:
        raise ValueError(f"No particle records found in {path}")
    return pd.DataFrame(records)


def analyse(config: dict[str, Any], dump_path: Path, out_dir: Path) -> dict[str, float]:
    """Compare DEM velocity history with the exact Stokes relaxation solution."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = read_single_particle_dump(dump_path, float(config["time_step_s"]))
    tau = particle_relaxation_time(config)
    gas_velocity = float(config["gas_velocity_m_s"])
    data["vx_analytical_m_s"] = gas_velocity * (1.0 - np.exp(-data["time_s"] / tau))
    data["absolute_error_m_s"] = np.abs(data["vx_dem_m_s"] - data["vx_analytical_m_s"])
    rmse = float(np.sqrt(np.mean((data["vx_dem_m_s"] - data["vx_analytical_m_s"]) ** 2)))
    max_error = float(data["absolute_error_m_s"].max())
    metrics = {
        "particle_relaxation_time_s": tau,
        "rmse_m_s": rmse,
        "normalized_rmse": rmse / gas_velocity,
        "max_absolute_error_m_s": max_error,
        "final_dem_velocity_m_s": float(data["vx_dem_m_s"].iloc[-1]),
        "final_analytical_velocity_m_s": float(data["vx_analytical_m_s"].iloc[-1]),
        "sample_count": int(len(data)),
    }
    data.to_csv(out_dir / "single_particle_stokes_velocity.csv", index=False)
    (out_dir / "single_particle_stokes_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    plt.rcParams.update({"font.family": "Arial", "font.size": 9})
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    time_ms = data["time_s"].to_numpy(dtype=float) * 1.0e3
    analytical_velocity = data["vx_analytical_m_s"].to_numpy(dtype=float)
    dem_velocity = data["vx_dem_m_s"].to_numpy(dtype=float)
    ax.plot(time_ms, analytical_velocity, "k-", lw=1.2, label="Analytical")
    ax.plot(
        time_ms,
        dem_velocity,
        linestyle="none",
        marker="o",
        ms=2.4,
        markerfacecolor="white",
        markeredgecolor="0.35",
        markeredgewidth=0.6,
        label="LIGGGHTS",
    )
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Particle velocity (m/s)")
    ax.tick_params(direction="in", width=0.75)
    for spine in ax.spines.values():
        spine.set_linewidth(0.75)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "single_particle_stokes_validation.png", dpi=500)
    fig.savefig(out_dir / "single_particle_stokes_validation.pdf")
    plt.close(fig)
    return metrics


def main() -> int:
    """Generate, optionally execute, and analyse the validation case."""
    args = parse_args()
    config = load_config(Path(args.config).resolve())
    case_dir = Path(args.case_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    case_dir.mkdir(parents=True, exist_ok=True)
    input_path = case_dir / "in.single_particle_stokes"
    input_path.write_text(render_input(config), encoding="utf-8")
    if not args.liggghts_bin:
        print(f"Generated {input_path}")
        return 0
    with (case_dir / "run_stdout.log").open("w", encoding="utf-8") as stdout, (
        case_dir / "run_stderr.log"
    ).open("w", encoding="utf-8") as stderr:
        subprocess.run(
            [args.liggghts_bin, "-in", input_path.name],
            cwd=case_dir,
            stdout=stdout,
            stderr=stderr,
            check=True,
        )
    metrics = analyse(config, case_dir / "single_particle_stokes.dump", out_dir)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
