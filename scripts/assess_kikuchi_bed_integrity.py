#!/usr/bin/env python3
"""Quantify whether the corrected Kikuchi benchmark bed is mechanically settled."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import yaml


STEP_RE = re.compile(r"_(\d+)\.dump$")


def read_dump_snapshot(path: Path) -> tuple[int, dict[str, np.ndarray]]:
    """Read the single snapshot stored in one LIGGGHTS custom dump file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        timestep = int(lines[1])
        particle_count = int(lines[3])
        atom_header = next(i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS "))
    except (IndexError, StopIteration, ValueError) as exc:
        raise ValueError(f"Malformed LIGGGHTS dump: {path}") from exc
    columns = lines[atom_header].split()[2:]
    required = {"id", "x", "y", "z", "vx", "vy", "vz", "radius"}
    missing = sorted(required.difference(columns))
    if missing:
        raise ValueError(f"Dump {path} lacks columns: {', '.join(missing)}")
    rows = lines[atom_header + 1 : atom_header + 1 + particle_count]
    if len(rows) != particle_count:
        raise ValueError(f"Dump {path} contains fewer rows than declared")
    values = np.asarray([[float(value) for value in row.split()] for row in rows])
    if values.shape != (particle_count, len(columns)):
        raise ValueError(f"Dump {path} has an inconsistent atom table")
    return timestep, {name: values[:, index] for index, name in enumerate(columns)}


def default_criteria() -> dict[str, float | int]:
    """Return conservative, dimensionless criteria for a settled benchmark bed."""
    return {
        "expected_particle_count": 813,
        "minimum_late_snapshots": 5,
        "wall_radius_m": 0.05,
        "floor_z_m": 0.0,
        "bed_particle_diameter_m": 0.01,
        "gravity_m_s2": 9.81,
        "minimum_packing_fraction": 0.45,
        "maximum_packing_fraction": 0.68,
        "maximum_rms_velocity_over_sqrt_gdp": 0.01,
        "maximum_peak_velocity_over_sqrt_gdp": 0.05,
        "maximum_relative_bed_height_span": 0.01,
        "maximum_mean_displacement_over_dp": 0.01,
        "boundary_tolerance_m": 1.0e-6,
        "maximum_boundary_violation_fraction": 0.0,
    }


def load_criteria(config_path: Path | None) -> dict[str, float | int]:
    """Load optional ``bed_integrity`` overrides from the staged YAML file."""
    criteria = default_criteria()
    if config_path is None:
        return criteria
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    overrides = config.get("bed_integrity", {})
    if not isinstance(overrides, dict):
        raise ValueError("bed_integrity must be a YAML mapping")
    unknown = sorted(set(overrides).difference(criteria))
    if unknown:
        raise ValueError(f"Unknown bed-integrity criteria: {', '.join(unknown)}")
    criteria.update(overrides)
    return criteria


def assess_bed(dump_paths: list[Path], criteria: dict[str, float | int]) -> dict:
    """Calculate particle conservation, settling and packing metrics from late dumps."""
    minimum = int(criteria["minimum_late_snapshots"])
    if len(dump_paths) < minimum:
        raise ValueError(f"At least {minimum} late bed snapshots are required")
    selected = sorted(dump_paths, key=lambda path: int(STEP_RE.search(path.name).group(1)))[-minimum:]
    snapshots = [read_dump_snapshot(path) for path in selected]
    expected = int(criteria["expected_particle_count"])
    dp = float(criteria["bed_particle_diameter_m"])
    gravity = float(criteria["gravity_m_s2"])
    velocity_scale = math.sqrt(gravity * dp)
    wall_radius = float(criteria["wall_radius_m"])
    floor_z = float(criteria["floor_z_m"])
    tolerance = float(criteria["boundary_tolerance_m"])

    frame_metrics = []
    for path, (step, data) in zip(selected, snapshots):
        speed = np.sqrt(data["vx"] ** 2 + data["vy"] ** 2 + data["vz"] ** 2)
        radial_extent = np.sqrt(data["x"] ** 2 + data["y"] ** 2) + data["radius"]
        bottom_extent = data["z"] - data["radius"]
        top = float(np.max(data["z"] + data["radius"]))
        height = top - floor_z
        solid_volume = float(np.sum((4.0 / 3.0) * math.pi * data["radius"] ** 3))
        packing = solid_volume / (math.pi * wall_radius**2 * height)
        violations = (radial_extent > wall_radius + tolerance) | (bottom_extent < floor_z - tolerance)
        frame_metrics.append(
            {
                "file": path.name,
                "timestep": step,
                "particle_count": int(len(data["id"])),
                "bed_height_m": height,
                "packing_fraction": packing,
                "rms_velocity_m_s": float(np.sqrt(np.mean(speed**2))),
                "peak_velocity_m_s": float(np.max(speed)),
                "boundary_violation_fraction": float(np.mean(violations)),
            }
        )

    previous = snapshots[-2][1]
    final = snapshots[-1][1]
    previous_by_id = {
        int(pid): np.array([previous[axis][index] for axis in ("x", "y", "z")])
        for index, pid in enumerate(previous["id"])
    }
    displacements = []
    for index, pid in enumerate(final["id"]):
        old = previous_by_id.get(int(pid))
        if old is None:
            continue
        new = np.array([final[axis][index] for axis in ("x", "y", "z")])
        displacements.append(float(np.linalg.norm(new - old)))
    if len(displacements) != len(final["id"]):
        raise ValueError("Particle IDs differ between the two final bed snapshots")

    heights = np.asarray([item["bed_height_m"] for item in frame_metrics])
    final_metrics = frame_metrics[-1]
    height_span = float(np.ptp(heights) / np.mean(heights))
    mean_displacement_over_dp = float(np.mean(displacements) / dp)
    rms_ratio = float(final_metrics["rms_velocity_m_s"] / velocity_scale)
    peak_ratio = float(final_metrics["peak_velocity_m_s"] / velocity_scale)
    checks = {
        "particle_count_conserved": all(item["particle_count"] == expected for item in frame_metrics),
        "packing_fraction_plausible": float(criteria["minimum_packing_fraction"])
        <= final_metrics["packing_fraction"]
        <= float(criteria["maximum_packing_fraction"]),
        "rms_velocity_settled": rms_ratio
        <= float(criteria["maximum_rms_velocity_over_sqrt_gdp"]),
        "peak_velocity_settled": peak_ratio
        <= float(criteria["maximum_peak_velocity_over_sqrt_gdp"]),
        "bed_height_stable": height_span
        <= float(criteria["maximum_relative_bed_height_span"]),
        "late_displacement_small": mean_displacement_over_dp
        <= float(criteria["maximum_mean_displacement_over_dp"]),
        "particles_inside_container": final_metrics["boundary_violation_fraction"]
        <= float(criteria["maximum_boundary_violation_fraction"]),
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "passed": bool(all(checks.values())),
        "scope": "mechanical settling and geometric integrity of the corrected Kikuchi benchmark bed",
        "criteria": criteria,
        "checks": checks,
        "late_snapshot_count": len(frame_metrics),
        "late_snapshots": frame_metrics,
        "final_particle_count": final_metrics["particle_count"],
        "final_bed_height_m": final_metrics["bed_height_m"],
        "final_packing_fraction": final_metrics["packing_fraction"],
        "final_rms_velocity_over_sqrt_gdp": rms_ratio,
        "final_peak_velocity_over_sqrt_gdp": peak_ratio,
        "late_relative_bed_height_span": height_span,
        "final_interval_mean_displacement_over_dp": mean_displacement_over_dp,
        "interpretation": "Passing establishes a settled, conserved benchmark matrix; it does not validate the subsequent fine-particle transport model.",
    }


def write_json(path: Path, payload: dict) -> None:
    """Atomically write the bed-integrity result."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bed-dir", required=True)
    parser.add_argument("--config")
    parser.add_argument("--out", required=True)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=120)
    return parser.parse_args()


def main() -> int:
    """Wait for a completed bed when requested, then write its integrity result."""
    args = parse_args()
    bed_dir = Path(args.bed_dir).resolve()
    output = Path(args.out).resolve()
    criteria = load_criteria(Path(args.config).resolve() if args.config else None)
    data_path = bed_dir / f"{bed_dir.name}.data"
    while args.wait and not data_path.is_file():
        time.sleep(args.poll_seconds)
    if not data_path.is_file():
        raise FileNotFoundError(f"Completed bed data is missing: {data_path}")
    dumps = list(bed_dir.glob(f"{bed_dir.name}_bed_*.dump"))
    result = assess_bed(dumps, criteria)
    result["bed_data_file"] = str(data_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
