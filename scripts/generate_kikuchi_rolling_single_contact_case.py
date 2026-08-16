#!/usr/bin/env python3
"""Generate a one-particle wall contact for the Kikuchi rolling law."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def load_config(path: Path) -> dict:
    """Load and minimally validate the single-contact YAML configuration."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("contact"), dict):
        raise ValueError("Configuration must contain a contact mapping")
    required = {
        "particle_radius_m",
        "overlap_m",
        "density_kg_m3",
        "youngs_modulus_pa",
        "poisson_ratio",
        "restitution",
        "sliding_friction",
        "rolling_coefficient_alpha",
        "characteristic_velocity_m_s",
        "initial_angular_velocity_rad_s",
    }
    missing = sorted(required.difference(data["contact"]))
    if missing:
        raise ValueError(f"Missing contact parameters: {', '.join(missing)}")
    return data


def render_input(config: dict) -> str:
    """Render a LIGGGHTS input that exposes wall force and particle torque."""
    contact = config["contact"]
    solver = config.get("solver", {})
    radius = float(contact["particle_radius_m"])
    overlap = float(contact["overlap_m"])
    if not 0.0 < overlap < radius:
        raise ValueError("overlap_m must be positive and smaller than the radius")
    omega = [float(value) for value in contact["initial_angular_velocity_rad_s"]]
    if len(omega) != 3 or sum(value * value for value in omega) <= 0.0:
        raise ValueError("initial_angular_velocity_rad_s must be a nonzero 3-vector")
    z_center = radius - overlap
    upper = 4.0 * radius
    return f"""# Single-contact verification of M_r = (3/8) alpha b F_n
units si
hard_particles yes
atom_style sphere
boundary f f f
newton off
communicate single vel yes

region domain block {-upper:.12g} {upper:.12g} {-upper:.12g} {upper:.12g} 0.0 {upper:.12g} units box
create_box 1 domain
create_atoms 1 single 0.0 0.0 {z_center:.12g} units box
set atom 1 diameter {2.0 * radius:.12g}
set atom 1 density {float(contact['density_kg_m3']):.12g}
set atom 1 omegax {omega[0]:.12g}
set atom 1 omegay {omega[1]:.12g}
set atom 1 omegaz {omega[2]:.12g}

fix mat_young all property/global youngsModulus peratomtype {float(contact['youngs_modulus_pa']):.12g}
fix mat_poisson all property/global poissonsRatio peratomtype {float(contact['poisson_ratio']):.12g}
fix mat_restitution all property/global coefficientRestitution peratomtypepair 1 {float(contact['restitution']):.12g}
fix mat_friction all property/global coefficientFriction peratomtypepair 1 {float(contact['sliding_friction']):.12g}
fix mat_rolling all property/global coefficientRollingFriction peratomtypepair 1 {float(contact['rolling_coefficient_alpha']):.12g}
fix mat_characteristic_velocity all property/global characteristicVelocity scalar {float(contact['characteristic_velocity_m_s']):.12g}

pair_style gran model hooke tangential off rolling_friction kikuchi
pair_coeff * *
fix floor all wall/gran model hooke tangential off rolling_friction kikuchi primitive type 1 zplane 0.0
fix integrate all nve/sphere

neighbor {0.2 * radius:.12g} bin
neigh_modify delay 0 every 1 check yes
timestep {float(solver.get('timestep_s', 1.0e-8)):.12g}
thermo 1
thermo_style custom step atoms
dump verification all custom 1 single_contact.dump id type x y z radius omegax omegay omegaz fx fy fz tqx tqy tqz
dump_modify verification sort id format "%d %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g"
run {int(solver.get('run_steps', 0))}
write_restart single_contact.restart
"""


def main() -> None:
    """Generate the verification input and preserve the exact configuration."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "in.kikuchi_single_contact").write_text(
        render_input(config), encoding="utf-8"
    )
    (args.out / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
