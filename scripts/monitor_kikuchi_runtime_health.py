#!/usr/bin/env python3
"""Check particle accounting and boundaries in a running Kikuchi trajectory."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


FATAL_PATTERN = re.compile(
    r"ERROR:|Lost atoms|Segmentation fault|floating point exception", re.IGNORECASE
)
MAX_WALL_OVERLAP_OVER_DIAMETER = 0.005
GEOMETRY_TOLERANCE_M = 1.0e-10


def read_dump(path: Path) -> dict[str, object]:
    """Read one LIGGGHTS custom dump into a compact field dictionary."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 9 or lines[0] != "ITEM: TIMESTEP":
        raise ValueError(f"Invalid LIGGGHTS dump: {path}")
    step = int(lines[1])
    count = int(lines[3])
    columns = lines[8].split()[2:]
    required = {"id", "type", "x", "y", "z", "radius"}
    missing = required.difference(columns)
    if missing:
        raise ValueError(f"Dump lacks fields {sorted(missing)}: {path}")
    if count == 0:
        data = np.empty((0, len(columns)), dtype=float)
    else:
        data = np.asarray(
            [[float(value) for value in line.split()] for line in lines[9 : 9 + count]],
            dtype=float,
        )
    if data.shape != (count, len(columns)):
        raise ValueError(f"Dump atom count does not match payload: {path}")
    fields = {name: data[:, index] for index, name in enumerate(columns)}
    return {"step": step, "count": count, "fields": fields}


def sorted_runtime_dumps(case_dir: Path) -> list[Path]:
    """Return numeric saved-frame dumps while excluding named final files."""
    pattern = re.compile(r"_fine_(\d+)\.dump$")
    pairs = []
    for path in case_dir.glob("*_fine_*.dump"):
        match = pattern.search(path.name)
        if match:
            pairs.append((int(match.group(1)), path))
    pairs.sort()
    if not pairs:
        raise FileNotFoundError(f"No numeric fine-particle dumps in {case_dir}")
    steps = [step for step, _ in pairs]
    if len(steps) != len(set(steps)):
        raise ValueError("Duplicate numeric dump timesteps")
    return [path for _, path in pairs]


def insertion_history(log_text: str) -> list[tuple[int, int]]:
    """Return cumulative inserted counts aligned with their insertion steps."""
    matches = re.findall(
        r"at step\s+(\d+)\s*\n\s*- a total of\s+(\d+) particle templates",
        log_text,
    )
    history = [(int(step), int(total)) for step, total in matches]
    if not history:
        raise ValueError("LIGGGHTS log contains no insertion history")
    if any(b[0] <= a[0] or b[1] < a[1] for a, b in zip(history, history[1:])):
        raise ValueError("Insertion history is not ordered")
    return history


def thermo_history(log_text: str) -> dict[int, int]:
    """Return the last reported total atom count at each thermo timestep."""
    history: dict[int, int] = {}
    for step, atoms in re.findall(r"^\s*(\d+)\s+(\d+)\s+[-+0-9.eE]+", log_text, re.MULTILINE):
        history[int(step)] = int(atoms)
    if not history:
        raise ValueError("LIGGGHTS log contains no thermo rows")
    return history


def input_geometry(input_text: str) -> tuple[float, float, float, int]:
    """Read cylinder geometry and dump interval from the staged input."""
    cylinder = re.search(
        r"wall/gran[^\n]*zcylinder\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)",
        input_text,
    )
    interval = re.search(r"dump\s+\S+\s+fine\s+custom\s+(\d+)", input_text)
    if cylinder is None or interval is None:
        raise ValueError("Staged input lacks the cylindrical wall or fine dump interval")
    return (
        float(cylinder.group(1)),
        float(cylinder.group(2)),
        float(cylinder.group(3)),
        int(interval.group(1)),
    )


def input_schedule(input_text: str) -> tuple[int, float]:
    """Return the planned final timestep and physical timestep from the input."""
    reset = re.search(r"(?m)^\s*reset_timestep\s+(\d+)\s*(?:#.*)?$", input_text)
    timestep = re.search(
        r"(?m)^\s*timestep\s+([-+0-9.eE]+)\s*(?:#.*)?$", input_text
    )
    run_steps = [
        int(value)
        for value in re.findall(r"(?m)^\s*run\s+(\d+)\s*(?:#.*)?$", input_text)
    ]
    if timestep is None or not run_steps:
        raise ValueError("Staged input lacks a timestep or fixed-step run command")
    start_step = int(reset.group(1)) if reset is not None else 0
    timestep_s = float(timestep.group(1))
    if timestep_s <= 0.0:
        raise ValueError("Staged input timestep must be positive")
    return start_step + sum(run_steps), timestep_s


def intended_insertion_count(input_text: str) -> int:
    """Return the fixed particle count requested by the insertion command."""
    match = re.search(
        r"(?m)^\s*fix\s+\S+\s+fine\s+insert/rate/region\b[^\n]*"
        r"\bnparticles\s+(\d+)\b",
        input_text,
    )
    if match is None:
        raise ValueError("Staged input lacks a fixed fine-particle insertion count")
    count = int(match.group(1))
    if count <= 0:
        raise ValueError("Staged insertion count must be positive")
    return count


def select_runtime_log(case_dir: Path, requested_log: Path) -> tuple[Path, str]:
    """Select the newest nonempty solver log to avoid buffered-log lag."""
    candidates = [requested_log, case_dir / "run_stdout.log"]
    available = [
        path for path in candidates if path.is_file() and path.stat().st_size > 0
    ]
    if not available:
        raise FileNotFoundError(
            f"No nonempty runtime log among {[str(path) for path in candidates]}"
        )
    selected = max(available, key=lambda path: (path.stat().st_mtime_ns, str(path)))
    return selected, selected.read_text(encoding="utf-8", errors="replace")


def assess(case_dir: Path, input_path: Path, log_path: Path) -> dict[str, object]:
    """Assess one nonterminal runtime snapshot without claiming validation."""
    input_text = input_path.read_text(encoding="utf-8", errors="replace")
    selected_log, log_text = select_runtime_log(case_dir, log_path)
    dump_paths = sorted_runtime_dumps(case_dir)
    frames = [read_dump(path) for path in dump_paths]
    thermo = thermo_history(log_text)
    aligned_indices = [
        index for index, frame in enumerate(frames) if int(frame["step"]) in thermo
    ]
    if not aligned_indices:
        raise ValueError("No dump timestep has a matching thermo atom count")
    latest_index = aligned_indices[-1]
    latest = frames[latest_index]
    assessed_frames = frames[: latest_index + 1]
    newer_unaligned_steps = [
        int(frame["step"]) for frame in frames[latest_index + 1 :]
    ]
    latest_step = int(latest["step"])
    fields = latest["fields"]
    ids = np.asarray(fields["id"], dtype=np.int64)
    types = np.asarray(fields["type"], dtype=np.int64)
    x = np.asarray(fields["x"], dtype=float)
    y = np.asarray(fields["y"], dtype=float)
    radii = np.asarray(fields["radius"], dtype=float)

    insertions = insertion_history(log_text)
    aligned_inserted = max(
        (total for step, total in insertions if step <= latest_step), default=0
    )
    intended_inserted = intended_insertion_count(input_text)
    feed_completion_steps = [
        step
        for step, total in insertions
        if step <= latest_step and total >= intended_inserted
    ]
    feed_completion_step = (
        min(feed_completion_steps) if feed_completion_steps else None
    )
    bed_count = thermo[min(thermo)]
    cylinder_radius, centre_x, centre_y, dump_interval = input_geometry(input_text)
    planned_final_step, timestep_s = input_schedule(input_text)
    if latest_step > planned_final_step:
        raise ValueError("Latest saved step exceeds the staged input endpoint")
    radial_centres = np.sqrt((x - centre_x) ** 2 + (y - centre_y) ** 2)
    radial_surface = radial_centres + radii
    wall_overlap = np.maximum(radial_surface - cylinder_radius, 0.0)
    wall_overlap_over_diameter = np.divide(
        wall_overlap,
        2.0 * radii,
        out=np.full_like(wall_overlap, np.inf),
        where=radii > 0.0,
    )

    disappeared: set[int] = set()
    previous: set[int] = set()
    reappeared: set[int] = set()
    for frame in assessed_frames:
        current = set(np.asarray(frame["fields"]["id"], dtype=np.int64).tolist())
        reappeared.update(current.intersection(disappeared))
        disappeared.update(previous.difference(current))
        previous = current

    dangerous = [int(value) for value in re.findall(r"Dangerous builds\s*=\s*(\d+)", log_text)]
    checks = {
        "equation_form_kikuchi_only": (
            "rolling_friction kikuchi" in input_text
            and "rolling_friction cdt" not in input_text
        ),
        "no_fatal_log_signature": FATAL_PATTERN.search(log_text) is None,
        "latest_ids_unique": len(ids) == len(np.unique(ids)),
        "latest_particles_are_type_2": bool(len(types) == 0 or np.all(types == 2)),
        "thermo_matches_bed_plus_latest_fines": thermo[latest_step]
        == bed_count + int(latest["count"]),
        "aligned_inserted_count_not_below_current": aligned_inserted
        >= int(latest["count"]),
        "aligned_inserted_count_not_above_intended": aligned_inserted
        <= intended_inserted,
        "no_particle_id_reappearance": not reappeared,
        "side_wall_containment": bool(
            len(radial_surface) == 0
            or (
                np.max(radial_centres) <= cylinder_radius + GEOMETRY_TOLERANCE_M
                and np.max(wall_overlap_over_diameter)
                <= MAX_WALL_OVERLAP_OVER_DIAMETER
            )
        ),
        "zero_dangerous_builds_reported": bool(not dangerous or max(dangerous) == 0),
    }
    passed = all(checks.values())
    return {
        "status": "passed_runtime_snapshot" if passed else "failed_runtime_snapshot",
        "passed": passed,
        "scope": "nonterminal runtime health; not radial-profile validation",
        "case_dir": str(case_dir),
        "runtime_log": str(selected_log),
        "latest_dump": str(dump_paths[latest_index]),
        "latest_step": latest_step,
        "planned_final_step": planned_final_step,
        "saved_step_fraction": latest_step / planned_final_step,
        "timestep_s": timestep_s,
        "latest_saved_time_s": latest_step * timestep_s,
        "planned_end_time_s": planned_final_step * timestep_s,
        "newer_unaligned_dump_steps": newer_unaligned_steps,
        "dump_interval_steps": dump_interval,
        "saved_frame_count": len(frames),
        "assessed_saved_frame_count": len(assessed_frames),
        "inferred_bed_particle_count": bed_count,
        "aligned_inserted_count": aligned_inserted,
        "intended_inserted_count": intended_inserted,
        "feed_completed": feed_completion_step is not None,
        "feed_completion_step": feed_completion_step,
        "feed_completion_time_s": (
            None if feed_completion_step is None else feed_completion_step * timestep_s
        ),
        "post_feed_observation_s": (
            None
            if feed_completion_step is None
            else max(0.0, (latest_step - feed_completion_step) * timestep_s)
        ),
        "planned_post_feed_observation_s": (
            None
            if feed_completion_step is None
            else max(0.0, (planned_final_step - feed_completion_step) * timestep_s)
        ),
        "latest_fine_particle_count": int(latest["count"]),
        "removed_or_unsaved_after_insertion_count": aligned_inserted
        - int(latest["count"]),
        "thermo_total_atoms": thermo[latest_step],
        "maximum_radial_surface_m": float(np.max(radial_surface)) if len(radial_surface) else None,
        "maximum_radial_centre_m": float(np.max(radial_centres)) if len(radial_centres) else None,
        "maximum_wall_overlap_m": float(np.max(wall_overlap)) if len(wall_overlap) else None,
        "maximum_wall_overlap_over_particle_diameter": (
            float(np.max(wall_overlap_over_diameter))
            if len(wall_overlap_over_diameter)
            else None
        ),
        "maximum_allowed_wall_overlap_over_particle_diameter": (
            MAX_WALL_OVERLAP_OVER_DIAMETER
        ),
        "cylinder_radius_m": cylinder_radius,
        "disappeared_saved_id_count": len(disappeared),
        "reappeared_id_count": len(reappeared),
        "checks": checks,
    }


def parse_args() -> argparse.Namespace:
    """Parse runtime paths and one JSON output destination."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Run the snapshot assessment and save its machine-readable result."""
    args = parse_args()
    result = assess(Path(args.case_dir), Path(args.input), Path(args.log))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
