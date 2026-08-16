#!/usr/bin/env python3
"""Generate LIGGGHTS cases for the Siahaan et al. (2020) orifice experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Sequence


def parse_args() -> argparse.Namespace:
    """Parse configuration and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Siahaan-2020 benchmark JSON.")
    parser.add_argument("--out", required=True, help="Output root for generated cases.")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, object]:
    """Load and minimally validate the benchmark configuration."""
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"source", "reported", "unreported_sensitivity", "numerics", "interpretation"}
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Missing top-level configuration entries: {sorted(missing)}")
    return config


def damping_ratio_from_restitution(restitution: float) -> float:
    """Return the linear dashpot damping ratio that gives a target restitution."""
    if not 0.0 < restitution <= 1.0:
        raise ValueError("Restitution must lie in (0, 1].")
    logarithm = math.log(restitution)
    return -logarithm / math.sqrt(math.pi**2 + logarithm**2)


def absolute_damping(kn: float, effective_mass: float, restitution: float) -> float:
    """Return the absolute linear dashpot coefficient in kg/s."""
    if kn <= 0.0 or effective_mass <= 0.0:
        raise ValueError("Spring stiffness and effective mass must be positive.")
    return 2.0 * damping_ratio_from_restitution(restitution) * math.sqrt(kn * effective_mass)


def sphere_mass(diameter: float, density: float) -> float:
    """Return the mass of a solid sphere."""
    if diameter <= 0.0 or density <= 0.0:
        raise ValueError("Diameter and density must be positive.")
    return density * math.pi * diameter**3 / 6.0


def _normal(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> tuple[float, float, float]:
    ab = tuple(b[i] - a[i] for i in range(3))
    ac = tuple(c[i] - a[i] for i in range(3))
    cross = (
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    )
    length = math.sqrt(sum(value * value for value in cross))
    return tuple(value / length for value in cross)


def write_ascii_stl(path: Path, triangles: Iterable[Sequence[Sequence[float]]]) -> None:
    """Write triangular facets as an ASCII STL mesh."""
    lines = ["solid triangular_prism_walls"]
    for triangle in triangles:
        a, b, c = triangle
        normal = _normal(a, b, c)
        lines.append("  facet normal " + " ".join(f"{value:.12g}" for value in normal))
        lines.append("    outer loop")
        for vertex in triangle:
            lines.append("      vertex " + " ".join(f"{value:.12g}" for value in vertex))
        lines.extend(["    endloop", "  endfacet"])
    lines.append("endsolid triangular_prism_walls")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def prism_wall_triangles(side: float, height: float) -> list[tuple[tuple[float, float, float], ...]]:
    """Return two facets for each wall of an equilateral triangular prism."""
    vertices = ((0.0, 0.0), (side, 0.0), (0.5 * side, 0.5 * math.sqrt(3.0) * side))
    triangles: list[tuple[tuple[float, float, float], ...]] = []
    for index in range(3):
        x0, y0 = vertices[index]
        x1, y1 = vertices[(index + 1) % 3]
        a = (x0, y0, 0.0)
        b = (x1, y1, 0.0)
        c = (x1, y1, height)
        d = (x0, y0, height)
        triangles.extend([(a, b, c), (a, c, d)])
    return triangles


def write_data_file(
    path: Path,
    position_xy_m: Sequence[float],
    density: float,
    reported: dict[str, object],
    numerics: dict[str, object],
) -> None:
    """Write three fixed coarse spheres and one released fine sphere."""
    side = float(reported["prism_side_m"])
    z_coarse = float(reported["coarse_center_height_m"])
    z_fine = float(numerics["upper_sensor_height_m"])
    coarse_diameter = float(reported["coarse_diameter_m"])
    fine_diameter = float(reported["fine_diameter_m"])
    triangle_height = 0.5 * math.sqrt(3.0) * side
    atoms = [
        (1, 1, coarse_diameter, density, 0.0, 0.0, z_coarse),
        (2, 1, coarse_diameter, density, side, 0.0, z_coarse),
        (3, 1, coarse_diameter, density, 0.5 * side, triangle_height, z_coarse),
        (4, 2, fine_diameter, density, float(position_xy_m[0]), float(position_xy_m[1]), z_fine),
    ]
    margin = 0.015
    lines = [
        "Siahaan-2020 single-orifice benchmark",
        "",
        "4 atoms",
        "2 atom types",
        "",
        f"{-margin:.12g} {side + margin:.12g} xlo xhi",
        f"{-margin:.12g} {triangle_height + margin:.12g} ylo yhi",
        f"{-0.010:.12g} {float(reported['prism_height_m']) + 0.010:.12g} zlo zhi",
        "",
        "Atoms",
        "",
    ]
    lines.extend(" ".join(f"{value:.12g}" if isinstance(value, float) else str(value) for value in atom) for atom in atoms)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def render_input(
    density: float,
    kt_over_kn: float,
    reported: dict[str, object],
    numerics: dict[str, object],
) -> str:
    """Render a LIGGGHTS input with the reported linear spring contact law."""
    kn = float(reported["normal_spring_stiffness_N_per_m"])
    kt = kt_over_kn * kn
    restitution = float(reported["normal_restitution"])
    coarse_mass = sphere_mass(float(reported["coarse_diameter_m"]), density)
    fine_mass = sphere_mass(float(reported["fine_diameter_m"]), density)
    masses = {1: coarse_mass, 2: fine_mass}
    gamma: list[float] = []
    for itype in (1, 2):
        for jtype in (1, 2):
            reduced = masses[itype] * masses[jtype] / (masses[itype] + masses[jtype])
            gamma.append(absolute_damping(kn, reduced, restitution))
    run_steps = round(float(numerics["duration_s"]) / float(numerics["timestep_s"]))
    return f"""# Siahaan et al. (2020), DOI 10.2355/isijinternational.ISIJINT-2020-066
units si
atom_style granular
boundary f f f
newton off
communicate single vel yes

read_data particles.data

fix kn_all all property/global kn peratomtypepair 2 {kn:.12g} {kn:.12g} {kn:.12g} {kn:.12g}
fix kt_all all property/global kt peratomtypepair 2 {kt:.12g} {kt:.12g} {kt:.12g} {kt:.12g}
fix gn_all all property/global gamman_abs peratomtypepair 2 {' '.join(f'{value:.12g}' for value in gamma)}
fix gt_all all property/global gammat_abs peratomtypepair 2 0.0 0.0 0.0 0.0
fix mu_all all property/global coefficientFriction peratomtypepair 2 0.2 0.2 0.2 0.2

pair_style gran model hooke/stiffness tangential history absolute_damping on tangential_damping off limitForce off
pair_coeff * *

fix prism_mesh all mesh/surface file prism_walls.stl type 1
fix prism_wall all wall/gran model hooke/stiffness tangential history mesh n_meshes 1 meshes prism_mesh absolute_damping on tangential_damping off limitForce off

group coarse type 1
group fine type 2
fix hold_coarse coarse freeze
fix integrate_fine fine nve/sphere
fix gravity_fine fine gravity {float(numerics['gravity_m_per_s2']):.12g} vector 0.0 0.0 -1.0
velocity fine set 0.0 0.0 0.0

neighbor {float(numerics['neighbor_skin_m']):.12g} bin
neigh_modify delay 0 every 1 check yes
timestep {float(numerics['timestep_s']):.12g}

thermo {int(numerics['thermo_interval_steps'])}
thermo_style custom step time atoms ke
thermo_modify lost ignore flush yes
dump trajectory fine custom {int(numerics['dump_interval_steps'])} trajectory.dump id type x y z vx vy vz radius
dump_modify trajectory sort id

run {run_steps}
write_dump fine custom trajectory_final.dump id type x y z vx vy vz radius modify sort id
"""


def write_restitution_check(
    case_dir: Path,
    density: float,
    kt_over_kn: float,
    reported: dict[str, object],
    numerics: dict[str, object],
) -> None:
    """Write a head-on collision that measures the implemented restitution."""
    coarse_diameter = float(reported["coarse_diameter_m"])
    fine_diameter = float(reported["fine_diameter_m"])
    kn = float(reported["normal_spring_stiffness_N_per_m"])
    kt = kt_over_kn * kn
    restitution = float(reported["normal_restitution"])
    coarse_mass = sphere_mass(coarse_diameter, density)
    fine_mass = sphere_mass(fine_diameter, density)
    masses = {1: coarse_mass, 2: fine_mass}
    gamma: list[float] = []
    for itype in (1, 2):
        for jtype in (1, 2):
            reduced = masses[itype] * masses[jtype] / (masses[itype] + masses[jtype])
            gamma.append(absolute_damping(kn, reduced, restitution))
    contact_distance = 0.5 * (coarse_diameter + fine_diameter)
    fine_z = contact_distance + 0.005
    data = f"""Siahaan-2020 restitution verification

2 atoms
2 atom types

-0.02 0.02 xlo xhi
-0.02 0.02 ylo yhi
-0.02 0.05 zlo zhi

Atoms

1 1 {coarse_diameter:.12g} {density:.12g} 0.0 0.0 0.0
2 2 {fine_diameter:.12g} {density:.12g} 0.0 0.0 {fine_z:.12g}
"""
    input_text = f"""units si
atom_style granular
boundary f f f
newton off
communicate single vel yes
read_data particles.data
fix kn_all all property/global kn peratomtypepair 2 {kn:.12g} {kn:.12g} {kn:.12g} {kn:.12g}
fix kt_all all property/global kt peratomtypepair 2 {kt:.12g} {kt:.12g} {kt:.12g} {kt:.12g}
fix gn_all all property/global gamman_abs peratomtypepair 2 {' '.join(f'{value:.12g}' for value in gamma)}
fix gt_all all property/global gammat_abs peratomtypepair 2 0.0 0.0 0.0 0.0
fix mu_all all property/global coefficientFriction peratomtypepair 2 0.2 0.2 0.2 0.2
pair_style gran model hooke/stiffness tangential history absolute_damping on tangential_damping off limitForce off
pair_coeff * *
group coarse type 1
group fine type 2
fix hold_coarse coarse freeze
fix integrate_fine fine nve/sphere
velocity fine set 0.0 0.0 -0.2
neighbor {float(numerics['neighbor_skin_m']):.12g} bin
neigh_modify delay 0 every 1 check yes
timestep {float(numerics['timestep_s']):.12g}
thermo 1000
thermo_style custom step time atoms ke
dump trajectory fine custom 10 restitution_trajectory.dump id type x y z vx vy vz radius
dump_modify trajectory sort id
run 10000
"""
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "particles.data").write_text(data, encoding="ascii")
    (case_dir / "in.restitution").write_text(input_text, encoding="ascii")
    (case_dir / "run.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "LIGGGHTS_BIN=${LIGGGHTS_BIN:-lmp_mpi}\n"
        '"$LIGGGHTS_BIN" -in in.restitution > run_stdout.log 2> run_stderr.log\n',
        encoding="ascii",
    )
    (case_dir / "run.sh").chmod(0o755)


def build_cases(config_path: Path, output_root: Path) -> dict[str, object]:
    """Generate all release-position and missing-parameter sensitivity cases."""
    config = load_config(config_path)
    reported = config["reported"]
    sensitivity = config["unreported_sensitivity"]
    numerics = config["numerics"]
    assert isinstance(reported, dict) and isinstance(sensitivity, dict) and isinstance(numerics, dict)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    positions = reported["release_positions_mm"]
    assert isinstance(positions, dict)
    for density in sensitivity["glass_density_kg_per_m3"]:
        for kt_over_kn in sensitivity["tangential_to_normal_stiffness_ratio"]:
            for label, position_mm in positions.items():
                case_id = f"rho{int(float(density))}_kt{float(kt_over_kn):.6g}_{label}".replace(".", "p")
                case_dir = output_root / case_id
                case_dir.mkdir(parents=True, exist_ok=True)
                position_m = [float(value) * 1e-3 for value in position_mm]
                write_data_file(case_dir / "particles.data", position_m, float(density), reported, numerics)
                write_ascii_stl(
                    case_dir / "prism_walls.stl",
                    prism_wall_triangles(float(reported["prism_side_m"]), float(reported["prism_height_m"])),
                )
                (case_dir / "in.orifice").write_text(
                    render_input(float(density), float(kt_over_kn), reported, numerics), encoding="ascii"
                )
                (case_dir / "run.sh").write_text(
                    "#!/usr/bin/env bash\nset -euo pipefail\n"
                    "LIGGGHTS_BIN=${LIGGGHTS_BIN:-lmp_mpi}\n"
                    '"$LIGGGHTS_BIN" -in in.orifice > run_stdout.log 2> run_stderr.log\n',
                    encoding="ascii",
                )
                (case_dir / "run.sh").chmod(0o755)
                manifest.append(
                    {
                        "case_id": case_id,
                        "release_position": label,
                        "x_mm": float(position_mm[0]),
                        "y_mm": float(position_mm[1]),
                        "density_kg_per_m3": float(density),
                        "kt_over_kn": float(kt_over_kn),
                    }
                )
    manifest_path = output_root / "manifest.json"
    write_restitution_check(
        output_root / "_restitution_check",
        2500.0,
        2.0 / 7.0,
        reported,
        numerics,
    )
    manifest_payload = {
        "source_config": str(config_path.resolve()),
        "source_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "case_count": len(manifest),
        "restitution_check": "_restitution_check",
        "cases": manifest,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return manifest_payload


def main() -> int:
    """Generate the complete benchmark matrix."""
    args = parse_args()
    manifest = build_cases(Path(args.config), Path(args.out))
    print(f"Generated {manifest['case_count']} Siahaan-2020 benchmark cases in {Path(args.out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
