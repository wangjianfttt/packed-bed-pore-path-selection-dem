#!/usr/bin/env python3
"""Run a fine-particle/bed-particle collision time-step convergence audit."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import pandas as pd

from analyze_two_particle_collision import analyze_collision


YOUNGS_MODULUS_PA = 9.0e10
POISSON_RATIO = 0.25
DENSITY_KG_M3 = 2390.0
BED_DIAMETER_M = 1.0e-3
FINE_DIAMETER_M = 1.75e-5


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--liggghts-bin", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit-force", action="store_true")
    parser.add_argument("--input-restitution", type=float, default=0.5)
    parser.add_argument("--fine-diameter-m", type=float, default=FINE_DIAMETER_M)
    parser.add_argument(
        "--dt-levels",
        type=float,
        nargs="+",
        default=[1.0e-9, 5.0e-10, 2.5e-10],
    )
    parser.add_argument("--selected-dt", type=float, default=5.0e-10)
    parser.add_argument("--reference-dt", type=float, default=2.5e-10)
    return parser.parse_args()


def rayleigh_time(radius_m: float) -> float:
    """Return the standard DEM Rayleigh-wave time estimate for one sphere."""
    shear_modulus = YOUNGS_MODULUS_PA / (2.0 * (1.0 + POISSON_RATIO))
    denominator = 0.1631 * POISSON_RATIO + 0.8766
    return math.pi * radius_m * math.sqrt(DENSITY_KG_M3 / shear_modulus) / denominator


def render_input(
    dt_s: float,
    steps: int,
    dump_every: int,
    limit_force: bool = False,
    input_restitution: float = 0.5,
    fine_diameter_m: float = FINE_DIAMETER_M,
) -> str:
    """Render a disparate-size head-on collision at the formal stiffness."""
    bed_radius = BED_DIAMETER_M / 2.0
    fine_radius = fine_diameter_m / 2.0
    fine_x = bed_radius + fine_radius + 1.0e-7
    normal_model = "model hertz tangential history"
    if limit_force:
        normal_model += " limitForce on"
    return f"""# Fine-particle/bed-particle time-step audit.
units si
atom_style granular
boundary f f f
newton off
communicate mode single vel yes
region domain block -0.002 0.002 -0.001 0.001 -0.001 0.001 units box
create_box 1 domain
create_atoms 1 single 0.0 0.0 0.0 units box
create_atoms 1 single {fine_x:.12g} 0.0 0.0 units box
set atom 1 diameter {BED_DIAMETER_M:.12g} density {DENSITY_KG_M3:.12g}
set atom 2 diameter {fine_diameter_m:.12g} density {DENSITY_KG_M3:.12g}
hard_particles yes
fix youngs all property/global youngsModulus peratomtype {YOUNGS_MODULUS_PA:.12g}
fix poissons all property/global poissonsRatio peratomtype {POISSON_RATIO:.12g}
fix restitution all property/global coefficientRestitution peratomtypepair 1 {input_restitution:.12g}
fix friction all property/global coefficientFriction peratomtypepair 1 0.0
pair_style gran {normal_model}
pair_coeff * *
neighbor 0.00005 bin
neigh_modify delay 0 every 1 check yes
group bed id 1
group fine id 2
velocity fine set -0.2 0.0 0.0
fix integrate all nve/sphere
timestep {dt_s:.12g}
fix timestep_check all check/timestep/gran 10 0.1 0.1
thermo {max(1, steps // 10)}
thermo_style custom step atoms ke
dump trajectory all custom {dump_every} collision_*.dump id type x y z vx vy vz radius
dump_modify trajectory sort id
run {steps}
write_restart fine_bed_collision.restart
"""


def run_case(
    liggghts_bin: Path,
    case_dir: Path,
    dt_s: float,
    limit_force: bool = False,
    input_restitution: float = 0.5,
    fine_diameter_m: float = FINE_DIAMETER_M,
) -> dict[str, float | int | str | bool]:
    """Execute and analyze one time-step level."""
    duration_s = 3.0e-6 * fine_diameter_m / FINE_DIAMETER_M
    steps = int(round(duration_s / dt_s))
    dump_every = max(1, int(round(1.0e-9 / dt_s)))
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "in.collision").write_text(
        render_input(
            dt_s,
            steps,
            dump_every,
            limit_force,
            input_restitution,
            fine_diameter_m,
        ),
        encoding="utf-8",
    )
    with (case_dir / "run_stdout.log").open("w", encoding="utf-8") as stdout, (
        case_dir / "run_stderr.log"
    ).open("w", encoding="utf-8") as stderr:
        completed = subprocess.run(
            [str(liggghts_bin), "-in", "in.collision"],
            cwd=case_dir,
            stdout=stdout,
            stderr=stderr,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"LIGGGHTS failed for dt={dt_s:g}; inspect {case_dir}")
    trajectory, metrics = analyze_collision(case_dir, 0.5)
    metrics.update(
        {
            "limit_force": limit_force,
            "input_restitution": input_restitution,
            "dt_s": dt_s,
        }
    )
    trajectory.to_csv(case_dir / "trajectory.csv", index=False)
    (case_dir / "collision_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    fine_rayleigh = rayleigh_time(fine_diameter_m / 2.0)
    return {
        "dt_s": dt_s,
        "steps": steps,
        "dump_every_steps": dump_every,
        "fine_rayleigh_time_s": fine_rayleigh,
        "dt_over_fine_rayleigh": dt_s / fine_rayleigh,
        "measured_restitution": float(metrics["measured_restitution"]),
        "restitution_absolute_error": float(metrics["absolute_error"]),
        "limit_force": limit_force,
        "input_restitution": input_restitution,
        "fine_diameter_m": fine_diameter_m,
        "case_dir": str(case_dir),
    }


def main() -> int:
    """Run three levels and enforce the selected-step convergence gate."""
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.fine_diameter_m <= 0.0:
        raise ValueError("fine-diameter-m must be positive")
    if args.selected_dt not in args.dt_levels or args.reference_dt not in args.dt_levels:
        raise ValueError("selected-dt and reference-dt must both occur in dt-levels")
    for dt_s in args.dt_levels:
        label = f"dt{dt_s:.1e}".replace(".", "p").replace("-", "m")
        rows.append(
            run_case(
                Path(args.liggghts_bin).resolve(),
                out_dir / label,
                dt_s,
                args.limit_force,
                args.input_restitution,
                args.fine_diameter_m,
            )
        )
    table = pd.DataFrame(rows)
    selected = table.loc[table["dt_s"] == args.selected_dt].iloc[0]
    reference = table.loc[table["dt_s"] == args.reference_dt].iloc[0]
    relative_change = abs(selected["measured_restitution"] - reference["measured_restitution"]) / abs(reference["measured_restitution"])
    summary = {
        "selected_dt_s": args.selected_dt,
        "reference_dt_s": args.reference_dt,
        "fine_diameter_m": args.fine_diameter_m,
        "limit_force": args.limit_force,
        "input_restitution": args.input_restitution,
        "selected_measured_restitution": float(selected["measured_restitution"]),
        "reference_measured_restitution": float(reference["measured_restitution"]),
        "selected_absolute_error_from_target_0p5": abs(
            float(selected["measured_restitution"]) - 0.5
        ),
        "selected_dt_over_minimum_rayleigh": float(selected["dt_over_fine_rayleigh"]),
        "restitution_relative_change_vs_reference": float(relative_change),
        "gate_dt_over_rayleigh_lt_0p1": bool(selected["dt_over_fine_rayleigh"] < 0.1),
        "gate_restitution_change_lt_0p01": bool(relative_change < 0.01),
    }
    table.to_csv(out_dir / "fine_bed_collision_timestep_audit.csv", index=False)
    (out_dir / "fine_bed_collision_timestep_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print(json.dumps(summary, indent=2))
    if not all(value for key, value in summary.items() if key.startswith("gate_")):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
