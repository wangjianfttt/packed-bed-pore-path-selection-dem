#!/usr/bin/env python3
"""Derive a restart-based diagnostic that aborts on the first lost particle."""

from __future__ import annotations

import argparse
from pathlib import Path


SKIP_PREFIXES = (
    "region debris_inlet ",
    "fix debris_template ",
    "fix debris_distribution ",
    "fix insert_debris ",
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
    "write_restart ",
)


def parse_args() -> argparse.Namespace:
    """Parse source input, checkpoint, output, and diagnostic run length."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--restart", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--run-steps", type=int, default=6_000_000)
    parser.add_argument("--interval", type=int, default=100_000)
    parser.add_argument("--box-margin", type=float, default=0.0)
    parser.add_argument("--state-mode", choices=("restart", "data"), default="restart")
    parser.add_argument("--probe-id", type=int)
    parser.add_argument("--probe-velocity", nargs=3, type=float, metavar=("VX", "VY", "VZ"))
    return parser.parse_args()


def derive_diagnostic(
    source_text: str,
    restart: Path,
    run_steps: int,
    interval: int,
    box_margin: float = 0.0,
    state_mode: str = "restart",
    probe_id: int | None = None,
    probe_velocity: tuple[float, float, float] | None = None,
) -> str:
    """Return a no-insertion continuation with strict atom-loss diagnostics."""
    if run_steps <= 0 or interval <= 0 or box_margin < 0.0 or state_mode not in {"restart", "data"}:
        raise ValueError("run_steps and interval must be positive and box_margin nonnegative")
    if (probe_id is None) != (probe_velocity is None):
        raise ValueError("probe_id and probe_velocity must be provided together")
    if probe_id is not None and probe_id <= 0:
        raise ValueError("probe_id must be positive")
    output: list[str] = []
    replaced_read = False
    added_fine_group = False
    for line in source_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("read_data "):
            output.append(f"read_{state_mode} {restart.resolve()}")
            if state_mode == "restart" and box_margin > 0.0:
                output.append(
                    "change_box all "
                    f"x final {-box_margin:.12g} {0.05 + box_margin:.12g} "
                    f"y final {-box_margin:.12g} {0.015 + box_margin:.12g} "
                    f"z final {-box_margin:.12g} {0.028 + box_margin:.12g} units box"
                )
            replaced_read = True
            continue
        if stripped.startswith(SKIP_PREFIXES):
            continue
        output.append(line)
        if stripped == "group bed type 1":
            output.append("group fine type 2")
            added_fine_group = True
    if not replaced_read:
        raise ValueError("Source input does not contain read_data")
    if not added_fine_group:
        raise ValueError("Source input does not define the bed group")
    diagnostics = [
            "",
            "# Strict lost-particle continuation diagnostics.",
    ]
    if probe_id is not None and probe_velocity is not None:
        vx, vy, vz = probe_velocity
        diagnostics.extend(
            [
                "# Numerical boundary probe; not a physical production condition.",
                f"group boundary_probe id {probe_id}",
                f"set group boundary_probe vx {vx:.12g} vy {vy:.12g} vz {vz:.12g}",
            ]
        )
    diagnostics.extend(
        [
            "compute fine_xmin fine reduce min x",
            "compute fine_xmax fine reduce max x",
            "compute fine_ymin fine reduce min y",
            "compute fine_ymax fine reduce max y",
            "compute fine_zmin fine reduce min z",
            "compute fine_zmax fine reduce max z",
            f"thermo {interval}",
            "thermo_style custom step atoms c_fine_xmin c_fine_xmax c_fine_ymin c_fine_ymax c_fine_zmin c_fine_zmax ke",
            "thermo_modify lost error norm no",
            "log lost_particle_diagnostic.log",
            f"dump diagnostic fine custom {interval} lost_particle_diagnostic_type2_*.dump id type x y z vx vy vz radius",
            "dump_modify diagnostic sort id",
            f"run {run_steps}",
            "write_restart lost_particle_diagnostic_final.restart",
            "",
        ]
    )
    output.extend(diagnostics)
    return "\n".join(output)


def main() -> int:
    """Write one isolated diagnostic input file."""
    args = parse_args()
    source = Path(args.input).resolve()
    restart = Path(args.restart).resolve()
    if not source.is_file() or not restart.is_file():
        raise FileNotFoundError(source if not source.is_file() else restart)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        derive_diagnostic(
            source.read_text(encoding="utf-8"),
            restart,
            args.run_steps,
            args.interval,
            args.box_margin,
            args.state_mode,
            args.probe_id,
            tuple(args.probe_velocity) if args.probe_velocity is not None else None,
        ),
        encoding="utf-8",
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
