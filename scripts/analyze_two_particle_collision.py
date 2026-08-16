#!/usr/bin/env python3
"""Measure the restitution ratio in the two-particle LIGGGHTS benchmark."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


STEP_RE = re.compile(r"collision_(\d+)\.dump$")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--target-restitution", type=float, default=0.5)
    return parser.parse_args()


def read_pair(path: Path) -> dict[str, float]:
    """Read the two particle x positions and velocities from one dump."""
    lines = path.read_text(encoding="utf-8").splitlines()
    atom_index = next(index for index, line in enumerate(lines) if line.startswith("ITEM: ATOMS"))
    columns = lines[atom_index].split()[2:]
    index = {name: columns.index(name) for name in ("id", "x", "vx", "radius")}
    particles: dict[int, list[str]] = {}
    for line in lines[atom_index + 1 :]:
        values = line.split()
        particles[int(values[index["id"]])] = values
    if set(particles) != {1, 2}:
        raise ValueError(f"Expected particle IDs 1 and 2 in {path}")
    left, right = particles[1], particles[2]
    return {
        "timestep": int(STEP_RE.search(path.name).group(1)),
        "x_left_m": float(left[index["x"]]),
        "x_right_m": float(right[index["x"]]),
        "vx_left_m_s": float(left[index["vx"]]),
        "vx_right_m_s": float(right[index["vx"]]),
        "centre_distance_m": float(right[index["x"]]) - float(left[index["x"]]),
        "diameter_m": float(left[index["radius"]]) + float(right[index["radius"]]),
        "relative_velocity_m_s": float(right[index["vx"]]) - float(left[index["vx"]]),
    }


def analyze_collision(case_dir: Path, target_restitution: float) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute measured restitution from approach and separated rebound states."""
    paths = sorted(case_dir.glob("collision_*.dump"), key=lambda path: int(STEP_RE.search(path.name).group(1)))
    if not paths:
        raise FileNotFoundError(f"No collision dumps in {case_dir}")
    trajectory = pd.DataFrame(read_pair(path) for path in paths)
    contact = trajectory["centre_distance_m"] <= trajectory["diameter_m"]
    if not contact.any():
        raise RuntimeError("No particle contact was resolved.")
    first_contact = int(np.flatnonzero(contact.to_numpy())[0])
    last_contact = int(np.flatnonzero(contact.to_numpy())[-1])
    pre = trajectory.iloc[max(0, first_contact - 1)]
    if last_contact + 1 >= len(trajectory):
        raise RuntimeError("The trajectory ends before post-collision separation.")
    post = trajectory.iloc[last_contact + 1]
    approach_speed = abs(float(pre["relative_velocity_m_s"]))
    rebound_speed = float(post["relative_velocity_m_s"])
    measured = rebound_speed / approach_speed
    metrics = {
        "target_restitution": target_restitution,
        "measured_restitution": measured,
        "absolute_error": abs(measured - target_restitution),
        "relative_error": abs(measured - target_restitution) / target_restitution,
        "approach_relative_speed_m_s": approach_speed,
        "rebound_relative_speed_m_s": rebound_speed,
        "first_contact_timestep": int(pre["timestep"]),
        "last_contact_timestep": int(trajectory.iloc[last_contact]["timestep"]),
        "samples": len(trajectory),
    }
    return trajectory, metrics


def main() -> int:
    """Analyze the benchmark and write traceable outputs."""
    args = parse_args()
    case_dir = Path(args.case_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    trajectory, metrics = analyze_collision(case_dir, args.target_restitution)
    trajectory.to_csv(out_dir / "two_particle_collision_trajectory.csv", index=False)
    (out_dir / "two_particle_collision_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
