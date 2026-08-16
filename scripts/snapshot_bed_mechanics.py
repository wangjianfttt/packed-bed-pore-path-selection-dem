#!/usr/bin/env python3
"""Snapshot live bed speed, overlap and packing without granting acceptance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from analyze_bed_reequilibration_90gpa import overlap_statistics, read_frame


STEP_RE = re.compile(r"_all_(\d+)\.dump$")


def latest_dump(case_dir: Path, run_id: str) -> Path:
    """Return the highest-step dump for one running bed case."""
    candidates = []
    for path in case_dir.glob(f"{run_id}_all_*.dump"):
        match = STEP_RE.search(path.name)
        if match is not None:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No bed dump found in {case_dir}")
    return max(candidates, key=lambda item: item[0])[1]


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a snapshot input."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def physical_lid(case_dir: Path) -> float:
    """Return the physical top-wall coordinate from the running input."""
    input_path = case_dir / "in.extended_physical_relaxation"
    text = input_path.read_text(encoding="utf-8")
    match = re.search(r"^fix wall_z1 .* zplane ([-+0-9.eE]+) limitForce on$", text, re.MULTILINE)
    if match is None:
        raise ValueError(f"Cannot parse physical lid from {input_path}")
    return float(match.group(1))


def snapshot_case(case_dir: Path) -> dict[str, object]:
    """Compute instantaneous metrics from the latest complete dump."""
    run_id = case_dir.name
    dump = latest_dump(case_dir, run_id)
    step, ids, xyz, velocity, radii = read_frame(dump)
    if len(ids) != 10_000 or len(np.unique(ids)) != 10_000:
        raise ValueError(f"Expected 10,000 unique particle IDs in {dump}")
    speed = np.linalg.norm(velocity, axis=1)
    overlap = overlap_statistics(xyz, radii)
    height = float(np.max(xyz[:, 2] + radii))
    packing = float(np.sum(4.0 * np.pi * radii**3 / 3.0) / (0.045 * 0.015 * height))
    maximum_index = int(np.argmax(speed))
    maximum_position = xyz[maximum_index]
    maximum_velocity = velocity[maximum_index]
    maximum_radius = float(radii[maximum_index])
    lid = physical_lid(case_dir)
    wall_clearances = {
        "x0": float(maximum_position[0] - maximum_radius),
        "x1": float(0.045 - maximum_position[0] - maximum_radius),
        "y0": float(maximum_position[1] - maximum_radius),
        "y1": float(0.015 - maximum_position[1] - maximum_radius),
        "z0": float(maximum_position[2] - maximum_radius),
        "z1": float(lid - maximum_position[2] - maximum_radius),
        "z1_relative_to_highest_surface": float(height - maximum_position[2] - maximum_radius),
    }
    return {
        "run_id": run_id,
        "step": int(step),
        "particle_count": int(len(ids)),
        "rms_speed_m_s": float(np.sqrt(np.mean(speed**2))),
        "q99_speed_m_s": float(np.quantile(speed, 0.99)),
        "maximum_speed_m_s": float(speed.max()),
        "maximum_speed_particle_id": int(ids[maximum_index]),
        "maximum_speed_position_m": maximum_position.tolist(),
        "maximum_speed_velocity_m_s": maximum_velocity.tolist(),
        "maximum_speed_particle_radius_m": maximum_radius,
        "maximum_speed_surface_clearance_m": wall_clearances,
        "maximum_overlap_over_dp": overlap["max_overlap_over_dp"],
        "q99_overlap_over_dp": overlap["q99_overlap_over_dp"],
        "positive_overlap_contact_count": overlap["positive_overlap_contact_count"],
        "instantaneous_bed_height_m": height,
        "instantaneous_bulk_packing_fraction": packing,
        "dump_path": str(dump.resolve()),
        "dump_sha256": sha256(dump),
        "mechanical_equilibrium_assessed": False,
    }


def main() -> int:
    """Write a non-accepting live mechanics snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--expected-count",
        type=int,
        default=3,
        metavar="BED_CASES",
        help="Expected number of running bed case directories, not particles.",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    case_dirs = [
        path
        for path in sorted(root.glob("paper1_bed_*"))
        if path.is_dir() and (path / "in.extended_physical_relaxation").is_file()
    ]
    cases = [snapshot_case(path) for path in case_dirs]
    if args.expected_count <= 0 or len(cases) != args.expected_count:
        raise ValueError(
            f"Expected {args.expected_count} running beds, found {len(cases)}"
        )
    result = {
        "case_count": len(cases),
        "mechanical_equilibrium_assessed": False,
        "scope": "Instantaneous screening snapshot; only the completed late-window audit can accept beds.",
        "cases": cases,
    }
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
