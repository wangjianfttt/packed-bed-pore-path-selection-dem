#!/usr/bin/env python3
"""Verify the measured LIGGGHTS wall torque against the Kikuchi equation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import yaml


def read_last_dump_row(path: Path) -> dict[str, float]:
    """Read the sole particle from the final frame of a custom dump."""
    lines = path.read_text(encoding="utf-8").splitlines()
    headers = [i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS ")]
    if not headers:
        raise ValueError("No ITEM: ATOMS frame found in the dump")
    index = headers[-1]
    columns = lines[index].split()[2:]
    if index + 1 >= len(lines):
        raise ValueError("The final dump frame has no particle row")
    values = lines[index + 1].split()
    if len(values) != len(columns):
        raise ValueError("Dump column and value counts differ")
    return {name: float(value) for name, value in zip(columns, values)}


def verify(config: dict, row: dict[str, float]) -> dict[str, object]:
    """Compare the measured torque with (3/8) alpha sqrt(R delta) F_n."""
    contact = config["contact"]
    radius = float(contact["particle_radius_m"])
    overlap = float(contact["overlap_m"])
    alpha = float(contact["rolling_coefficient_alpha"])
    omega = [float(value) for value in contact["initial_angular_velocity_rad_s"]]
    force = [row["fx"], row["fy"], row["fz"]]
    torque = [row["tqx"], row["tqy"], row["tqz"]]
    normal_force = max(0.0, force[2])
    contact_radius = math.sqrt(radius * overlap)
    expected_magnitude = 0.375 * alpha * contact_radius * normal_force
    omega_magnitude = math.sqrt(sum(value * value for value in omega))
    expected = [
        -expected_magnitude * value / omega_magnitude for value in omega
    ]
    error = math.sqrt(sum((a - b) ** 2 for a, b in zip(torque, expected)))
    denominator = max(expected_magnitude, 1.0e-300)
    relative_error = error / denominator
    tolerance = float(config.get("solver", {}).get("relative_tolerance", 1.0e-8))
    return {
        "status": "passed" if relative_error <= tolerance else "failed",
        "equation": "M_r = (3/8) alpha b F_n",
        "contact_radius_definition": "b = sqrt(R_eff * overlap)",
        "normal_force_n": normal_force,
        "contact_radius_m": contact_radius,
        "measured_torque_n_m": torque,
        "expected_torque_n_m": expected,
        "relative_error": relative_error,
        "relative_tolerance": tolerance,
        "single_contact_torque_verification_passed": relative_error <= tolerance,
    }


def main() -> None:
    """Run the single-contact comparison and write strict JSON evidence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    result = verify(config, read_last_dump_row(args.dump))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if result["status"] != "passed":
        raise SystemExit("Kikuchi single-contact torque verification failed")


if __name__ == "__main__":
    main()
