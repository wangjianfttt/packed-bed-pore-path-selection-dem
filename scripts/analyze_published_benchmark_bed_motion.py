#!/usr/bin/env python3
"""Extract and quantify bed-particle motion in the published DEM benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compare_dynamic_bed_sensitivity import (
    dump_step,
    read_bed_positions,
    read_data_bed_positions,
)


def render_restart_extraction_input(restart: Path, dump: Path) -> str:
    """Return a minimal LIGGGHTS input that exports all atoms from a restart."""

    return "\n".join(
        [
            "# Export a published-benchmark restart for bed-motion analysis.",
            "units si",
            "atom_style granular",
            "atom_modify map array",
            "boundary f f f",
            "newton off",
            "communicate single vel yes",
            f"read_restart {restart}",
            (
                f"write_dump all custom {dump} "
                "id type x y z vx vy vz radius modify sort id"
            ),
            "",
        ]
    )


def bed_motion_metrics(
    initial_data: Path,
    final_dump: Path,
    *,
    bed_diameter_m: float,
    expected_bed_particles: int,
) -> dict[str, object]:
    """Compare type-1 coordinates and return displacement statistics."""

    if bed_diameter_m <= 0:
        raise ValueError("bed_diameter_m must be positive")
    ids0, xyz0 = read_data_bed_positions(initial_data)
    ids1, xyz1 = read_bed_positions(final_dump)
    if len(ids0) != expected_bed_particles:
        raise ValueError(
            f"Expected {expected_bed_particles} initial bed particles, found {len(ids0)}"
        )
    if not np.array_equal(ids0, ids1):
        raise ValueError("Initial and final bed-particle IDs do not match")

    delta = xyz1 - xyz0
    displacement = np.linalg.norm(delta, axis=1)
    displacement_over_dp = displacement / bed_diameter_m
    drift = delta.mean(axis=0)
    return {
        "status": "complete",
        "bed_particle_count": int(len(ids0)),
        "restart_dump_step": int(dump_step(final_dump)),
        "bed_diameter_m": float(bed_diameter_m),
        "rms_displacement_m": float(np.sqrt(np.mean(displacement**2))),
        "q50_displacement_m": float(np.quantile(displacement, 0.50)),
        "q95_displacement_m": float(np.quantile(displacement, 0.95)),
        "maximum_displacement_m": float(displacement.max()),
        "rms_displacement_over_dp": float(np.sqrt(np.mean(displacement_over_dp**2))),
        "q95_displacement_over_dp": float(np.quantile(displacement_over_dp, 0.95)),
        "maximum_displacement_over_dp": float(displacement_over_dp.max()),
        "fraction_moved_above_0p01_dp": float(np.mean(displacement_over_dp > 0.01)),
        "fraction_moved_above_0p1_dp": float(np.mean(displacement_over_dp > 0.1)),
        "fraction_moved_above_1_dp": float(np.mean(displacement_over_dp > 1.0)),
        "mean_drift_x_m": float(drift[0]),
        "mean_drift_y_m": float(drift[1]),
        "mean_drift_z_m": float(drift[2]),
        "initial_z_min_m": float(xyz0[:, 2].min()),
        "initial_z_max_m": float(xyz0[:, 2].max()),
        "final_z_min_m": float(xyz1[:, 2].min()),
        "final_z_max_m": float(xyz1[:, 2].max()),
        "interpretation_scope": (
            "Bed-particle coordinate change only; it does not by itself establish "
            "the cause of the fine-particle radial distribution."
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse restart-export or displacement-analysis arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--restart", required=True)
    prepare.add_argument("--dump", required=True)
    prepare.add_argument("--out-input", required=True)

    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--initial-data", required=True)
    analyze.add_argument("--final-dump", required=True)
    analyze.add_argument("--bed-diameter", type=float, required=True)
    analyze.add_argument("--expected-bed-particles", type=int, required=True)
    analyze.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Prepare the restart exporter or write bed-displacement metrics."""

    args = parse_args()
    if args.command == "prepare":
        out = Path(args.out_input).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            render_restart_extraction_input(
                Path(args.restart).resolve(), Path(args.dump).resolve()
            ),
            encoding="utf-8",
        )
        print(out)
        return 0

    report = bed_motion_metrics(
        Path(args.initial_data).resolve(),
        Path(args.final_dump).resolve(),
        bed_diameter_m=args.bed_diameter,
        expected_bed_particles=args.expected_bed_particles,
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
