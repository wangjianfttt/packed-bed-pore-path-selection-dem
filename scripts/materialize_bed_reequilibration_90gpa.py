#!/usr/bin/env python3
"""Materialize 90 GPa mechanical re-equilibration cases for three beds."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import yaml


def highest_surface(path: Path) -> float:
    """Return the highest type-1 sphere surface in a granular data file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines.index("Atoms")
    surfaces = []
    for line in lines[header + 1 :]:
        if not line.strip():
            continue
        values = line.split()
        if len(values) < 7 or not values[0].isdigit():
            if surfaces:
                break
            continue
        if int(values[1]) == 1:
            diameter = float(values[2])
            z = float(values[6])
            surfaces.append(z + diameter / 2.0)
    if len(surfaces) != 10000:
        raise ValueError(f"Expected 10,000 bed particles in {path}, found {len(surfaces)}")
    return max(surfaces)


def render_input(data_relative: str, run_id: str, lid_m: float, config: dict) -> str:
    """Render one damped-then-physical bed relaxation input."""
    return f"""# 90 GPa bed re-equilibration after piston compaction.
units si
atom_style granular
boundary f f f
newton off
communicate mode single vel yes
read_data {data_relative}
hard_particles yes

fix youngs all property/global youngsModulus peratomtype {float(config['youngs_modulus_pa']):.12g} {float(config['youngs_modulus_pa']):.12g}
fix poissons all property/global poissonsRatio peratomtype {float(config['poisson_ratio']):.12g} {float(config['poisson_ratio']):.12g}
fix restitution all property/global coefficientRestitution peratomtypepair 2 {float(config['damping_stage_restitution_input']):.12g} {float(config['damping_stage_restitution_input']):.12g} {float(config['damping_stage_restitution_input']):.12g} {float(config['damping_stage_restitution_input']):.12g}
fix friction all property/global coefficientFriction peratomtypepair 2 {float(config['friction']):.12g} {float(config['friction']):.12g} {float(config['friction']):.12g} {float(config['friction']):.12g}
pair_style gran model hertz tangential history limitForce on
pair_coeff * *
neighbor 0.0002 bin
neigh_modify delay 0 every 1 check yes

fix gravity all gravity 9.81 vector 0.0 0.0 -1.0
fix integrator all nve/sphere
fix wall_x0 all wall/gran model hertz tangential history primitive type 1 xplane 0.0 limitForce on
fix wall_x1 all wall/gran model hertz tangential history primitive type 1 xplane 0.045 limitForce on
fix wall_y0 all wall/gran model hertz tangential history primitive type 1 yplane 0.0 limitForce on
fix wall_y1 all wall/gran model hertz tangential history primitive type 1 yplane 0.015 limitForce on
fix wall_z0 all wall/gran model hertz tangential history primitive type 1 zplane 0.0 limitForce on
fix wall_z1 all wall/gran model hertz tangential history primitive type 1 zplane {lid_m:.12g} limitForce on

timestep {float(config['time_step_s']):.12g}
fix timestep_check all check/timestep/gran 1000 0.1 0.1
thermo {int(config['thermo_interval_steps'])}
thermo_style custom step atoms ke f_timestep_check[1] f_timestep_check[2]
thermo_modify lost error norm no
log {run_id}.log
dump bed_dump all custom {int(config['dump_interval_steps'])} {run_id}_all_*.dump id type x y z vx vy vz radius
dump_modify bed_dump sort id

# High-dissipation stage releases piston-compaction residual energy.
run {int(config['damping_steps'])}
unfix restitution
fix restitution all property/global coefficientRestitution peratomtypepair 2 {float(config['physical_restitution_input']):.12g} {float(config['physical_restitution_input']):.12g} {float(config['physical_restitution_input']):.12g} {float(config['physical_restitution_input']):.12g}

# Final convergence is assessed only in this physical-contact stage.
run {int(config['physical_relaxation_steps'])}
write_restart {run_id}.restart
write_data {run_id}.data
"""


def materialize(
    rescue_root: Path,
    config: dict,
    out: Path,
    source_stage_root: Path | None = None,
) -> pd.DataFrame:
    """Write three re-equilibration cases and their manifest."""
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label in config["bed_labels"]:
        label = int(label)
        if source_stage_root is None:
            source = rescue_root / f"bed_data_b{label}" / f"paper1_rescue_bed_b{label}_buffered_open.data"
            run_id = f"paper1_bed_b{label}_reequilibrated_90gpa"
        else:
            previous_run_id = f"paper1_bed_b{label}_reequilibrated_90gpa"
            source = source_stage_root / previous_run_id / f"{previous_run_id}.data"
            run_id = f"paper1_bed_b{label}_reequilibrated_stage2_90gpa"
        surface = highest_surface(source)
        lid = surface + float(config["lid_clearance_m"])
        case_dir = out / run_id
        case_dir.mkdir(parents=True, exist_ok=True)
        relative = Path("../..") / source.relative_to(rescue_root)
        (case_dir / "in.reequilibrate_bed").write_text(
            render_input(str(relative), run_id, lid, config), encoding="utf-8"
        )
        launcher = case_dir / "run.sh"
        launcher.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"\n"
            "mpirun -np ${NP:-8} ${LIGGGHTS_BIN:?} -in in.reequilibrate_bed "
            "> run_stdout.log 2> run_stderr.log\n",
            encoding="utf-8",
        )
        launcher.chmod(0o755)
        rows.append(
            {
                "run_id": run_id,
                "bed_label": label,
                "case_dir": str(case_dir),
                "source_data": str(source),
                "initial_highest_surface_m": surface,
                "physical_lid_m": lid,
                "target_final_step": int(config["damping_steps"])
                + int(config["physical_relaxation_steps"]),
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "bed_reequilibration_manifest.csv", index=False)
    return frame


def parse_args() -> argparse.Namespace:
    """Parse rescue root, configuration, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescue-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--source-stage-root",
        help="Optional completed stage-1 root used as the source for a continuation stage.",
    )
    return parser.parse_args()


def main() -> int:
    """Materialize all configured bed cases."""
    args = parse_args()
    frame = materialize(
        Path(args.rescue_root).resolve(),
        yaml.safe_load(Path(args.config).read_text(encoding="utf-8")),
        Path(args.out).resolve(),
        None if args.source_stage_root is None else Path(args.source_stage_root).resolve(),
    )
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
