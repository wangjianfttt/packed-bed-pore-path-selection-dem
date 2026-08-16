#!/usr/bin/env python3
"""Verify that every type-1 bed particle remains exactly frozen in DEM dumps."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


STEP_RE = re.compile(r"_all_(\d+)\.dump$")


def parse_args() -> argparse.Namespace:
    """Parse a case directory and output JSON path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected-bed", type=int, default=10_000)
    return parser.parse_args()


def read_bed_states(path: Path) -> dict[int, tuple[float, ...]]:
    """Return type-1 position and velocity states keyed by particle ID."""
    lines = path.read_text(encoding="utf-8").splitlines()
    number_header = next(
        (
            index
            for index, line in enumerate(lines)
            if line.startswith("ITEM: NUMBER OF ATOMS")
        ),
        None,
    )
    header = next(
        (index for index, line in enumerate(lines) if line.startswith("ITEM: ATOMS")),
        None,
    )
    if number_header is None or number_header + 1 >= len(lines):
        raise ValueError(f"{path} has an incomplete NUMBER OF ATOMS header")
    if header is None:
        raise ValueError(f"{path} has an incomplete ATOMS header")
    try:
        atom_count = int(lines[number_header + 1])
    except ValueError as error:
        raise ValueError(f"{path} has an invalid atom count") from error
    if atom_count < 0:
        raise ValueError(f"{path} has a negative atom count")
    particle_lines = lines[header + 1 : header + 1 + atom_count]
    if len(particle_lines) != atom_count:
        raise ValueError(
            f"{path} is incomplete: expected {atom_count} particle rows, "
            f"found {len(particle_lines)}"
        )
    columns = lines[header].split()[2:]
    required = ("id", "type", "x", "y", "z", "vx", "vy", "vz")
    if missing := set(required).difference(columns):
        raise ValueError(f"{path} lacks columns: {sorted(missing)}")
    index = {name: columns.index(name) for name in required}
    states = {}
    maximum_index = max(index.values())
    for row_number, line in enumerate(particle_lines, start=1):
        values = line.split()
        if len(values) <= maximum_index:
            raise ValueError(f"{path} has an incomplete particle row {row_number}")
        try:
            if int(float(values[index["type"]])) != 1:
                continue
            identifier = int(float(values[index["id"]]))
            states[identifier] = tuple(
                float(values[index[name]])
                for name in ("x", "y", "z", "vx", "vy", "vz")
            )
        except ValueError as error:
            raise ValueError(
                f"{path} has invalid numeric data in particle row {row_number}"
            ) from error
    return states


def audit_case(case_dir: Path, expected_bed: int) -> dict[str, object]:
    """Compare every saved type-1 state with the first frame."""
    paths = sorted(
        (path for path in case_dir.glob("*_all_*.dump") if STEP_RE.search(path.name)),
        key=lambda path: int(STEP_RE.search(path.name).group(1)),  # type: ignore[union-attr]
    )
    if not paths:
        raise FileNotFoundError(f"No all-particle dumps in {case_dir}")
    reference = read_bed_states(paths[0])
    if len(reference) != expected_bed:
        raise ValueError(f"Expected {expected_bed} bed particles, found {len(reference)}")
    max_displacement = 0.0
    max_speed = 0.0
    changed_ids: set[int] = set()
    last_step = None
    for path in paths:
        current = read_bed_states(path)
        if set(current) != set(reference):
            raise ValueError(f"Bed ID set changed in {path}")
        last_step = int(STEP_RE.search(path.name).group(1))  # type: ignore[union-attr]
        for identifier, state in current.items():
            initial = reference[identifier]
            displacement = math.dist(state[:3], initial[:3])
            speed = math.sqrt(sum(value * value for value in state[3:]))
            max_displacement = max(max_displacement, displacement)
            max_speed = max(max_speed, speed)
            if state != initial:
                changed_ids.add(identifier)
    passed = not changed_ids and max_displacement == 0.0 and max_speed == 0.0
    return {
        "case_dir": str(case_dir),
        "frames": len(paths),
        "last_timestep": last_step,
        "bed_particle_count": len(reference),
        "changed_bed_particle_count": len(changed_ids),
        "maximum_bed_displacement_m": max_displacement,
        "maximum_bed_speed_m_s": max_speed,
        "exact_bed_immutability_passed": passed,
    }


def main() -> int:
    """Write a machine-readable frozen-bed immutability audit."""
    args = parse_args()
    result = audit_case(Path(args.case_dir).resolve(), args.expected_bed)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["exact_bed_immutability_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
