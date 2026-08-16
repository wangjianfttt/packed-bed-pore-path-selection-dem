#!/usr/bin/env python3
"""Verify orthogonal axial Stokes forcing and transverse gravity in LIGGGHTS."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


REQUIRED = {
    "particle_diameter_m",
    "particle_density_kg_m3",
    "gas_viscosity_pa_s",
    "gas_velocity_m_s",
    "gravity_m_s2",
    "time_step_s",
    "simulation_time_s",
    "output_interval_steps",
    "domain_size_m",
}


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate the orthogonal-force benchmark configuration."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    missing = sorted(REQUIRED - config.keys())
    if missing:
        raise ValueError(f"Missing validation parameter(s): {', '.join(missing)}")
    return config


def analytical_scales(config: dict[str, Any]) -> tuple[float, float]:
    """Return the Stokes relaxation time and initial drag-to-weight ratio."""
    diameter = float(config["particle_diameter_m"])
    density = float(config["particle_density_kg_m3"])
    viscosity = float(config["gas_viscosity_pa_s"])
    velocity = float(config["gas_velocity_m_s"])
    gravity = float(config["gravity_m_s2"])
    tau = density * diameter**2 / (18.0 * viscosity)
    return tau, velocity / (gravity * tau)


def render_input(config: dict[str, Any]) -> str:
    """Render a contact-free benchmark with axial drag and transverse gravity."""
    diameter = float(config["particle_diameter_m"])
    density = float(config["particle_density_kg_m3"])
    viscosity = float(config["gas_viscosity_pa_s"])
    velocity = float(config["gas_velocity_m_s"])
    gravity = float(config["gravity_m_s2"])
    dt = float(config["time_step_s"])
    steps = int(round(float(config["simulation_time_s"]) / dt))
    output = int(config["output_interval_steps"])
    domain = float(config["domain_size_m"])
    center = 0.5 * domain
    coefficient = 3.0 * math.pi * viscosity * diameter
    return f"""# Analytical verification of orthogonal Stokes drag and gravity.
units si
atom_style granular
atom_modify map array sort 0 0.0
boundary p p p
newton off
communicate mode single vel yes
region domain block 0 {domain:.12g} 0 {domain:.12g} 0 {domain:.12g} units box
create_box 1 domain
create_atoms 1 single {center:.12g} {center:.12g} {center:.12g} units box
set group all diameter {diameter:.12g}
set group all density {density:.12g}
velocity all set 0.0 0.0 0.0
fix integrator all nve/sphere
variable stokes_drag atom {coefficient:.12g}*({velocity:.12g}-vx)
fix drag all addforce v_stokes_drag 0.0 0.0
fix weight all gravity {gravity:.12g} vector 0.0 0.0 -1.0
timestep {dt:.12g}
thermo {output}
thermo_style custom step time atoms ke
dump trajectory all custom {output} orthogonal_forces.dump id x y z vx vy vz
dump_modify trajectory sort id
run {steps}
"""


def read_dump(path: Path, dt: float) -> pd.DataFrame:
    """Read the single-particle position and velocity history."""
    lines = path.read_text(encoding="utf-8").splitlines()
    records: list[dict[str, float]] = []
    index = 0
    while index < len(lines):
        if lines[index] != "ITEM: TIMESTEP":
            index += 1
            continue
        step = int(lines[index + 1])
        header_index = index + 8
        fields = lines[header_index].split()[2:]
        values = lines[header_index + 1].split()
        row = dict(zip(fields, values))
        records.append(
            {
                "step": step,
                "time_s": step * dt,
                **{name: float(row[name]) for name in ("x", "z", "vx", "vz")},
            }
        )
        index = header_index + 2
    if not records:
        raise ValueError(f"No particle records found in {path}")
    return pd.DataFrame(records)


def normalized_rmse(observed: np.ndarray, expected: np.ndarray, scale: float) -> float:
    """Return RMSE normalized by a declared nonzero physical scale."""
    if scale <= 0.0:
        raise ValueError("Normalization scale must be positive")
    return float(np.sqrt(np.mean((observed - expected) ** 2)) / scale)


def analyse(config: dict[str, Any], dump_path: Path, out_dir: Path) -> dict[str, Any]:
    """Compare all four DEM histories with their contact-free exact solutions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = read_dump(dump_path, float(config["time_step_s"]))
    tau, force_ratio = analytical_scales(config)
    velocity = float(config["gas_velocity_m_s"])
    gravity = float(config["gravity_m_s2"])
    time = data["time_s"].to_numpy(dtype=float)
    x0 = float(data["x"].iloc[0])
    z0 = float(data["z"].iloc[0])
    exponential = np.exp(-time / tau)
    data["vx_analytical_m_s"] = velocity * (1.0 - exponential)
    data["vz_analytical_m_s"] = -gravity * time
    data["x_analytical_m"] = x0 + velocity * (time - tau * (1.0 - exponential))
    data["z_analytical_m"] = z0 - 0.5 * gravity * time**2
    duration = float(time[-1])
    metrics: dict[str, Any] = {
        "schema_version": 1,
        "particle_relaxation_time_s": tau,
        "stokes_drag_to_weight_ratio": force_ratio,
        "force_ratio_identity_u_over_g_tau": velocity / (gravity * tau),
        "vx_normalized_rmse": normalized_rmse(
            data["vx"].to_numpy(), data["vx_analytical_m_s"].to_numpy(), velocity
        ),
        "vz_normalized_rmse": normalized_rmse(
            data["vz"].to_numpy(), data["vz_analytical_m_s"].to_numpy(), gravity * duration
        ),
        "x_normalized_rmse": normalized_rmse(
            data["x"].to_numpy(), data["x_analytical_m"].to_numpy(), velocity * duration
        ),
        "z_normalized_rmse": normalized_rmse(
            data["z"].to_numpy(), data["z_analytical_m"].to_numpy(), 0.5 * gravity * duration**2
        ),
        "sample_count": int(len(data)),
    }
    metrics["passed"] = bool(
        metrics["sample_count"] >= 100
        and max(
            metrics["vx_normalized_rmse"],
            metrics["vz_normalized_rmse"],
            metrics["x_normalized_rmse"],
            metrics["z_normalized_rmse"],
        )
        <= 1.0e-4
    )
    metrics["interpretation"] = (
        "Implementation and scale-identity check only; not packed-bed or gas-phase validation."
    )
    data.to_csv(out_dir / "single_particle_orthogonal_forces.csv", index=False)
    (out_dir / "single_particle_orthogonal_forces_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> int:
    """Materialize, optionally run, and analyse the orthogonal-force benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--liggghts-bin")
    args = parser.parse_args()
    config = load_config(Path(args.config).resolve())
    case_dir = Path(args.case_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    case_dir.mkdir(parents=True, exist_ok=True)
    input_path = case_dir / "in.orthogonal_forces"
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
    metrics = analyse(config, case_dir / "orthogonal_forces.dump", out_dir)
    print(json.dumps(metrics, indent=2))
    return 0 if metrics["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
