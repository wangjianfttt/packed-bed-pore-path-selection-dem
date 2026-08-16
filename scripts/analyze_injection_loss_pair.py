#!/usr/bin/env python3
"""Compare coarse- and fine-batch injection loss diagnostics."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


STEP_RE = re.compile(r"_type2_(\d+)\.dump$")
THERMO_RE = re.compile(
    r"(?m)^\s*(\d+)\s+(\d+)\s+([-+0-9.eE]+)\s+"
    r"([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*$"
)


def parse_args() -> argparse.Namespace:
    """Parse paired diagnostic directories and output JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse", required=True)
    parser.add_argument("--fine", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def read_type2(path: Path) -> dict[int, dict[str, float]]:
    """Read type-2 particle states keyed by ID from one custom dump."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header = next(index for index, line in enumerate(lines) if line.startswith("ITEM: ATOMS"))
    columns = lines[header].split()[2:]
    required = {"id", "type", "x", "y", "z", "vx", "vy", "vz", "radius"}
    if missing := required.difference(columns):
        raise ValueError(f"{path} lacks columns: {sorted(missing)}")
    index = {name: columns.index(name) for name in required}
    states: dict[int, dict[str, float]] = {}
    for line in lines[header + 1 :]:
        values = line.split()
        if not values or int(float(values[index["type"]])) != 2:
            continue
        particle_id = int(float(values[index["id"]]))
        states[particle_id] = {
            name: float(values[index[name]])
            for name in ("x", "y", "z", "vx", "vy", "vz", "radius")
        }
    return states


def read_runtime_timestep_metrics(path: Path) -> dict[str, object]:
    """Summarize the two values emitted by ``fix check/timestep/gran``."""
    if not path.is_file():
        return {"samples": 0, "maximum_value_1": None, "maximum_value_2": None}
    rows = [
        (int(step), float(value_1), float(value_2))
        for step, _atoms, _ke, value_1, value_2 in THERMO_RE.findall(
            path.read_text(encoding="utf-8", errors="ignore")
        )
    ]
    if not rows:
        return {"samples": 0, "maximum_value_1": None, "maximum_value_2": None}
    return {
        "samples": len(rows),
        "first_step": rows[0][0],
        "last_step": rows[-1][0],
        "maximum_value_1": max(row[1] for row in rows),
        "maximum_value_2": max(row[2] for row in rows),
    }


def linear_quantile(values: list[float], probability: float) -> float:
    """Return a linearly interpolated quantile without an external dependency."""
    if not values or not 0.0 <= probability <= 1.0:
        raise ValueError("values must be non-empty and probability must be in [0, 1]")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def audit_disappearances(case_dir: Path) -> dict[str, object]:
    """Return every ID that disappears between consecutive saved frames."""
    paths = sorted(
        (path for path in case_dir.glob("*_type2_*.dump") if STEP_RE.search(path.name)),
        key=lambda path: int(STEP_RE.search(path.name).group(1)),  # type: ignore[union-attr]
    )
    disappearances: list[dict[str, object]] = []
    frame_extrema: list[dict[str, object]] = []
    previous: dict[int, dict[str, float]] = {}
    previous_step: int | None = None
    for path in paths:
        step = int(STEP_RE.search(path.name).group(1))  # type: ignore[union-attr]
        current = read_type2(path)
        if current:
            speed_rows = [
                (
                    math.sqrt(state["vx"] ** 2 + state["vy"] ** 2 + state["vz"] ** 2),
                    particle_id,
                    state,
                )
                for particle_id, state in current.items()
            ]
            max_speed, max_speed_id, max_speed_state = max(speed_rows)
            speeds = [row[0] for row in speed_rows]
            signed_distances = {
                particle_id: min(
                    state["x"], 0.05 - state["x"],
                    state["y"], 0.015 - state["y"],
                    state["z"], 0.028 - state["z"],
                )
                for particle_id, state in current.items()
            }
            minimum_distance_id = min(signed_distances, key=signed_distances.get)
            frame_extrema.append(
                {
                    "step": step,
                    "type2_count": len(current),
                    "maximum_speed_m_s": max_speed,
                    "maximum_speed_particle_id": max_speed_id,
                    "maximum_speed_state": max_speed_state,
                    "speed_p95_m_s": linear_quantile(speeds, 0.95),
                    "speed_p99_m_s": linear_quantile(speeds, 0.99),
                    "speed_p999_m_s": linear_quantile(speeds, 0.999),
                    "minimum_signed_center_to_physical_plane_m": signed_distances[
                        minimum_distance_id
                    ],
                    "minimum_distance_particle_id": minimum_distance_id,
                    "outside_physical_plane_center_count": sum(
                        distance < 0.0 for distance in signed_distances.values()
                    ),
                }
            )
        for particle_id in sorted(set(previous).difference(current)):
            disappearances.append(
                {
                    "particle_id": particle_id,
                    "last_observed_step": previous_step,
                    "first_missing_step": step,
                    "last_state": previous[particle_id],
                }
            )
        previous = current
        previous_step = step
    gate_path = case_dir / "injection_loss_gate.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.is_file() else {}
    maximum_speed = (
        max(frame_extrema, key=lambda row: float(row["maximum_speed_m_s"]))
        if frame_extrema
        else None
    )
    minimum_plane_distance = (
        min(
            frame_extrema,
            key=lambda row: float(row["minimum_signed_center_to_physical_plane_m"]),
        )
        if frame_extrema
        else None
    )
    return {
        "case_dir": str(case_dir),
        "frames": len(paths),
        "last_frame_step": previous_step,
        "last_frame_type2_count": len(previous),
        "gate_verdict": gate.get("verdict", "missing"),
        "all_sampled_atom_conservation": gate.get("all_sampled_atom_conservation"),
        "disappearance_count": len(disappearances),
        "disappearances": disappearances,
        "global_maximum_speed": maximum_speed,
        "global_minimum_plane_distance": minimum_plane_distance,
        "runtime_timestep_metrics": read_runtime_timestep_metrics(
            case_dir / "run_stdout.log"
        ),
        "frame_extrema": frame_extrema,
    }


def compare_pair(coarse: Path, fine: Path) -> dict[str, object]:
    """Return paired evidence for or against a batch-pulse mechanism."""
    coarse_audit = audit_disappearances(coarse)
    fine_audit = audit_disappearances(fine)
    coarse_failed = coarse_audit["gate_verdict"] == "failed_atom_conservation"
    fine_passed = fine_audit["gate_verdict"] == "passed_campaign_launched"
    return {
        "coarse_batch": coarse_audit,
        "fine_batch": fine_audit,
        "supports_batch_pulse_hypothesis": bool(coarse_failed and fine_passed),
        "interpretation": (
            "Support requires coarse-batch conservation failure and completion of the "
            "same-rate fine-batch case with exact sampled conservation."
        ),
    }


def main() -> int:
    """Write paired injection-loss evidence."""
    args = parse_args()
    result = compare_pair(Path(args.coarse).resolve(), Path(args.fine).resolve())
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
