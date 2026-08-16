#!/usr/bin/env python3
"""Materialize a physical-friction, 1-micrometre-step 90 GPa compaction fallback."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml


def parse_source(value: str) -> tuple[int, Path]:
    """Parse one LABEL=RESTART source mapping."""
    if "=" not in value:
        raise ValueError(f"Expected LABEL=PATH, got {value}")
    label, path = value.split("=", 1)
    return int(label), Path(path).resolve()


def compression_heights(config: dict) -> list[float]:
    """Return monotonically descending lid heights including the target."""
    start = float(config["start_lid_m"])
    target = float(config["target_lid_m"])
    increment = float(config["lid_increment_m"])
    if not start > target or increment <= 0.0:
        raise ValueError("Require start_lid_m > target_lid_m and positive increment")
    count_float = (start - target) / increment
    count = int(round(count_float))
    if abs(count_float - count) > 1.0e-8:
        raise ValueError("Lid travel must be an integer number of increments")
    heights = [start - increment * index for index in range(1, count + 1)]
    heights[-1] = target
    return heights


def render_input(source: Path, run_id: str, config: dict) -> str:
    """Render one quasi-static compaction input without stiffness/friction annealing."""
    heights = compression_heights(config)
    steps = int(config["steps_per_increment"])
    blocks = []
    for index, height in enumerate(heights, start=1):
        blocks.extend(
            [
                "unfix wall_z1",
                (
                    "fix wall_z1 all wall/gran model hertz tangential history "
                    f"primitive type 1 zplane {height:.12g} limitForce on"
                ),
                *( ["reset_timestep 0"] if index == 1 else [] ),
                f"run {steps}",
            ]
        )
    return f"""# Quasi-static 90 GPa bed compaction with 1-micrometre lid increments.
units si
atom_style granular
boundary f f f
newton off
communicate mode single vel yes
read_restart {source}
hard_particles yes

fix youngs all property/global youngsModulus peratomtype {float(config['youngs_modulus_pa']):.12g} {float(config['youngs_modulus_pa']):.12g}
fix poissons all property/global poissonsRatio peratomtype {float(config['poisson_ratio']):.12g} {float(config['poisson_ratio']):.12g}
fix restitution all property/global coefficientRestitution peratomtypepair 2 {float(config['physical_restitution_input']):.12g} {float(config['physical_restitution_input']):.12g} {float(config['physical_restitution_input']):.12g} {float(config['physical_restitution_input']):.12g}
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
fix wall_z1 all wall/gran model hertz tangential history primitive type 1 zplane {float(config['start_lid_m']):.12g} limitForce on

timestep {float(config['time_step_s']):.12g}
fix timestep_check all check/timestep/gran {int(config.get('timestep_check_interval_steps', 1000))} 0.1 0.1
thermo {int(config['thermo_interval_steps'])}
thermo_style custom step atoms ke f_timestep_check[1] f_timestep_check[2]
thermo_modify lost error norm no
log {run_id}.log
dump bed_dump all custom {int(config['dump_interval_steps'])} {run_id}_all_*.dump id type x y z vx vy vz radius
dump_modify bed_dump sort id

{chr(10).join(blocks)}

# Physical-contact relaxation at the target height.
run {int(config['physical_relaxation_steps'])}
write_restart {run_id}.restart
write_data {run_id}.data
"""


def materialize(sources: dict[int, Path], config: dict, out: Path) -> pd.DataFrame:
    """Write three quasi-static fallback cases and their manifest."""
    labels = [int(value) for value in config["bed_labels"]]
    if set(sources) != set(labels):
        raise ValueError("Source restart labels do not match configured bed labels")
    compression_steps = len(compression_heights(config)) * int(
        config["steps_per_increment"]
    )
    target_steps = compression_steps + int(config["physical_relaxation_steps"])
    if target_steps != int(config["target_steps"]):
        raise ValueError("Configured target_steps does not match rendered protocol")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label in labels:
        source = sources[label]
        if not source.is_file():
            raise FileNotFoundError(source)
        run_id = f"paper1_bed_b{label}_reequilibrated_stage2_90gpa"
        case_dir = out / run_id
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "in.quasistatic_compaction").write_text(
            render_input(source, run_id, config), encoding="utf-8"
        )
        launcher = case_dir / "run.sh"
        launcher.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"\n"
            "mpirun -np ${NP:-8} ${LIGGGHTS_BIN:?} -in in.quasistatic_compaction "
            "> run_stdout.log 2> run_stderr.log\n",
            encoding="utf-8",
        )
        launcher.chmod(0o755)
        rows.append(
            {
                "run_id": run_id,
                "bed_label": label,
                "case_dir": str(case_dir),
                "source_restart": str(source),
                "target_final_step": target_steps,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "bed_reequilibration_manifest.csv", index=False)
    return frame


def parse_args() -> argparse.Namespace:
    """Parse source restarts, config, and output root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Materialize all configured quasi-static fallback cases."""
    args = parse_args()
    sources = dict(parse_source(value) for value in args.source)
    frame = materialize(
        sources,
        yaml.safe_load(Path(args.config).read_text(encoding="utf-8")),
        Path(args.out).resolve(),
    )
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
