#!/usr/bin/env python3
"""Create a checkpoint continuation that restores an unfinished insertion fix."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


DROP_PREFIXES = (
    "change_box ",
    "restart ",
    "dump dump_all ",
    "dump dump_debris ",
    "dump_modify dump_all ",
    "dump_modify dump_debris ",
    "thermo ",
    "thermo_style ",
    "thermo_modify ",
    "log ",
    "run ",
    "unfix insert_debris",
    "write_dump ",
    "write_restart ",
)


def build_continuation(
    source_text: str,
    checkpoint: Path,
    checkpoint_step: int,
    target_step: int,
    run_id: str,
    output_interval: int,
    restart_interval: int,
    benchmark: bool,
    processor_grid: tuple[int, int, int] | None = None,
    require_frozen_bed: bool = True,
) -> str:
    """Return an input that redefines the original insertion fix after restart."""
    if checkpoint_step < 0 or target_step <= checkpoint_step:
        raise ValueError("target_step must be greater than checkpoint_step")
    if output_interval <= 0 or restart_interval <= 0:
        raise ValueError("output and restart intervals must be positive")
    if processor_grid is not None and any(value <= 0 for value in processor_grid):
        raise ValueError("processor-grid values must be positive")
    required = [
        "read_data ",
        "fix insert_debris all insert/rate/region",
        "fix debris_template all particletemplate/sphere",
        "fix debris_distribution all particledistribution/discrete",
        "fix integrator all nve/sphere",
    ]
    if require_frozen_bed:
        required.append("fix freeze_bed bed freeze")
    missing = [token for token in required if token not in source_text]
    if missing:
        raise ValueError(f"Source input lacks required definitions: {missing}")
    thermo_styles = [
        line.strip()
        for line in source_text.splitlines()
        if line.strip().startswith("thermo_style ")
    ]
    if len(thermo_styles) != 1:
        raise ValueError("Expected exactly one thermo_style command")

    output: list[str] = []
    replaced_reader = False
    for line in source_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("read_data "):
            if processor_grid is not None:
                output.append("processors " + " ".join(map(str, processor_grid)))
            output.append(f"read_restart {checkpoint.resolve()}")
            replaced_reader = True
            continue
        if stripped.startswith(DROP_PREFIXES):
            continue
        output.append(line)
    if not replaced_reader:
        raise ValueError("Source input does not contain read_data")

    remaining = target_step - checkpoint_step
    tag = "mpi_scaling_benchmark" if benchmark else "mpi_accelerated_resume"
    output.extend(
        [
            "",
            "# The same fix ID/style restores ninserted, RNG state, and next insertion step.",
            "variable checkpoint_step equal step",
            f'if "${{checkpoint_step}} != {checkpoint_step}" then "quit 1"',
            f"thermo {output_interval}",
            "thermo_style custom step atoms ke" if benchmark else thermo_styles[0],
            "thermo_modify lost ignore norm no",
            f"log {run_id}_{tag}.log",
        ]
    )
    if not benchmark:
        output.extend(
            [
                f"restart {restart_interval} "
                f"{run_id}_checkpoint_a.restart {run_id}_checkpoint_b.restart",
                f"dump dump_all all custom {output_interval} "
                f"{run_id}_all_*.dump id type x y z vx vy vz radius",
                "dump_modify dump_all sort id",
                f"dump dump_debris all custom {output_interval} "
                f"{run_id}_type2_*.dump id type x y z vx vy vz radius",
                "dump_modify dump_debris sort id",
            ]
        )
    output.extend([f"run {remaining}", "unfix insert_debris"])
    if benchmark:
        output.append(
            f"write_dump all custom {run_id}_{tag}_all_{target_step}.dump "
            "id type x y z vx vy vz radius modify sort id"
        )
    else:
        output.extend(
            [
                f"write_dump all custom {run_id}_all_{target_step}.dump "
                "id type x y z vx vy vz radius modify sort id",
                f"write_dump all custom {run_id}_type2_{target_step}.dump "
                "id type x y z vx vy vz radius modify sort id",
                f"write_restart {run_id}.restart",
            ]
        )
    text = "\n".join(output) + "\n"
    if text.count("fix insert_debris all insert/rate/region") != 1:
        raise ValueError("Continuation must contain exactly one insertion fix")
    return text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-step", required=True, type=int)
    parser.add_argument("--target-step", required=True, type=int)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-interval", required=True, type=int)
    parser.add_argument("--restart-interval", required=True, type=int)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument(
        "--processor-grid",
        nargs=3,
        type=int,
        metavar=("PX", "PY", "PZ"),
    )
    parser.add_argument("--allow-mobile-bed", action="store_true")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = Path(args.input).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    if not source.is_file() or not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise FileNotFoundError(source if not source.is_file() else checkpoint)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        build_continuation(
            source.read_text(encoding="utf-8"),
            checkpoint,
            args.checkpoint_step,
            args.target_step,
            args.run_id,
            args.output_interval,
            args.restart_interval,
            args.benchmark,
            tuple(args.processor_grid) if args.processor_grid else None,
            not args.allow_mobile_bed,
        ),
        encoding="utf-8",
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
