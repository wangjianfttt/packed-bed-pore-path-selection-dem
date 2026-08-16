#!/usr/bin/env python3
"""Audit exactness and speed of excluding frozen bed-bed contact pairs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-dir", required=True)
    parser.add_argument("--excluded-dir", required=True)
    parser.add_argument("--timestep", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--position-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--velocity-tolerance", type=float, default=1.0e-10)
    return parser.parse_args()


def find_dump(directory: Path, timestep: int) -> Path:
    """Find the unique all-particle dump for a requested timestep."""
    matches = sorted(directory.glob(f"*_all_{timestep}.dump"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one all-particle dump at step {timestep} in {directory}; found {len(matches)}")
    return matches[0]


def read_custom_dump(path: Path) -> pd.DataFrame:
    """Read one LIGGGHTS custom dump into an ID-indexed table."""
    lines = path.read_text(encoding="utf-8").splitlines()
    atom_index = next((index for index, line in enumerate(lines) if line.startswith("ITEM: ATOMS")), None)
    if atom_index is None:
        raise ValueError(f"Missing atom header: {path}")
    columns = lines[atom_index].split()[2:]
    required = {"id", "type", "x", "y", "z", "vx", "vy", "vz"}
    if not required.issubset(columns):
        raise ValueError(f"Dump lacks fields {sorted(required.difference(columns))}: {path}")
    rows = [line.split() for line in lines[atom_index + 1 :] if line.strip()]
    frame = pd.DataFrame(rows, columns=columns).apply(pd.to_numeric, errors="raise")
    if frame["id"].duplicated().any():
        raise ValueError(f"Duplicate particle IDs in {path}")
    return frame.set_index("id").sort_index()


def parse_wall_time(path: Path) -> float:
    """Parse POSIX ``time -p`` wall time from a mixed stderr file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"^real\s+([0-9.eE+-]+)\s*$", text, flags=re.MULTILINE)
    if len(matches) != 1:
        raise ValueError(f"Expected one real-time entry in {path}; found {len(matches)}")
    return float(matches[0])


def solver_error(directory: Path) -> bool:
    """Return whether run logs contain a fatal solver marker."""
    markers = ("ERROR:", "MPI_ABORT", "Segmentation fault", "Lost atoms")
    for path in directory.glob("*.log"):
        text = path.read_text(encoding="utf-8", errors="replace")
        if any(marker in text for marker in markers):
            return True
    return False


def compare_frames(control: pd.DataFrame, excluded: pd.DataFrame) -> dict[str, object]:
    """Compare positions and velocities by particle type and ID."""
    if not control.index.equals(excluded.index):
        raise ValueError("Control and excluded runs do not contain identical particle IDs.")
    if not np.array_equal(control["type"].to_numpy(), excluded["type"].to_numpy()):
        raise ValueError("Particle types differ between runs.")
    result: dict[str, object] = {"particle_count": len(control)}
    for particle_type, label in ((1, "bed"), (2, "fine")):
        mask = control["type"].to_numpy(dtype=int) == particle_type
        position_difference = np.abs(
            control.loc[mask, ["x", "y", "z"]].to_numpy(dtype=float)
            - excluded.loc[mask, ["x", "y", "z"]].to_numpy(dtype=float)
        )
        velocity_difference = np.abs(
            control.loc[mask, ["vx", "vy", "vz"]].to_numpy(dtype=float)
            - excluded.loc[mask, ["vx", "vy", "vz"]].to_numpy(dtype=float)
        )
        result[f"{label}_particle_count"] = int(np.sum(mask))
        result[f"{label}_max_abs_position_difference_m"] = float(np.max(position_difference, initial=0.0))
        result[f"{label}_max_abs_velocity_difference_m_s"] = float(np.max(velocity_difference, initial=0.0))
    return result


def main() -> int:
    """Run the reproducible frozen-bed exclusion audit."""
    args = parse_args()
    control_dir = Path(args.control_dir).resolve()
    excluded_dir = Path(args.excluded_dir).resolve()
    comparison = compare_frames(
        read_custom_dump(find_dump(control_dir, args.timestep)),
        read_custom_dump(find_dump(excluded_dir, args.timestep)),
    )
    control_time = parse_wall_time(control_dir / "run_time.log")
    excluded_time = parse_wall_time(excluded_dir / "run_time.log")
    comparison.update(
        {
            "timestep": args.timestep,
            "control_wall_time_s": control_time,
            "excluded_wall_time_s": excluded_time,
            "speedup": control_time / excluded_time,
            "control_solver_error": solver_error(control_dir),
            "excluded_solver_error": solver_error(excluded_dir),
            "position_tolerance_m": args.position_tolerance,
            "velocity_tolerance_m_s": args.velocity_tolerance,
        }
    )
    comparison["equivalent_within_tolerance"] = bool(
        not comparison["control_solver_error"]
        and not comparison["excluded_solver_error"]
        and comparison["bed_max_abs_position_difference_m"] <= args.position_tolerance
        and comparison["fine_max_abs_position_difference_m"] <= args.position_tolerance
        and comparison["bed_max_abs_velocity_difference_m_s"] <= args.velocity_tolerance
        and comparison["fine_max_abs_velocity_difference_m_s"] <= args.velocity_tolerance
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))
    return 0 if comparison["equivalent_within_tolerance"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
