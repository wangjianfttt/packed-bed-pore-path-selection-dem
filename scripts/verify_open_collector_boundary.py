#!/usr/bin/env python3
"""Materialize and audit a one-particle open-collector boundary test."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


FATAL_RE = re.compile(r"ERROR:|MPI_ABORT|Segmentation fault|\bKilled\b", re.IGNORECASE)


def input_text(run_id: str = "open_collector_boundary_smoke") -> str:
    """Return a force-free downward first-passage test input."""
    return f"""# One-particle open-collector boundary verification
atom_style granular
atom_modify map array sort 0 0.0
boundary f f f
newton off
communicate mode single vel yes
units si
hard_particles yes
region domain block -0.005 0.005 -0.005 0.005 -0.02 0.005 units box
create_box 1 domain
create_atoms 1 single 0.0 0.0 0.001 units box
set atom 1 diameter 0.0005
set atom 1 density 3950
group fine type 1
velocity fine set 0.0 0.0 -1.0
fix integrate fine nve/sphere
timestep 1e-6
thermo 1000
thermo_style custom step atoms
thermo_modify lost ignore norm no
dump trajectory fine custom 1000 {run_id}_fine_*.dump id type x y z vx vy vz radius
dump_modify trajectory sort id
run 30000
write_dump fine custom {run_id}_fine_final.dump id type x y z vx vy vz radius modify sort id
write_restart {run_id}.restart
"""


def materialize(out: Path) -> tuple[Path, Path]:
    """Write the smoke input and launcher without running the solver."""
    out.mkdir(parents=True, exist_ok=True)
    run_id = "open_collector_boundary_smoke"
    input_path = out / "in.open_collector_boundary"
    input_path.write_text(input_text(run_id), encoding="utf-8")
    launcher = out / "run.sh"
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "cd \"$(dirname \"$0\")\"\n"
        "mpirun -np ${NP:-1} ${LIGGGHTS_BIN:?} -in in.open_collector_boundary "
        "> run_stdout.log 2> run_stderr.log\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    return input_path, launcher


def read_dump(path: Path) -> tuple[int, dict[int, tuple[float, float]]]:
    """Read timestep and per-ID vertical position and velocity."""
    step = None
    columns = None
    rows: list[list[str]] = []
    with path.open("r", encoding="utf-8") as handle:
        iterator = iter(handle)
        for line in iterator:
            if line.startswith("ITEM: TIMESTEP"):
                step = int(next(iterator).strip())
            elif line.startswith("ITEM: ATOMS"):
                columns = line.split()[2:]
                rows = [entry.split() for entry in iterator if entry.strip()]
                break
    if step is None or columns is None or not {"id", "z", "vz"}.issubset(columns):
        raise ValueError(f"Incomplete smoke dump: {path}")
    index = {name: columns.index(name) for name in ("id", "z", "vz")}
    values = {
        int(float(row[index["id"]])): (
            float(row[index["z"]]),
            float(row[index["vz"]]),
        )
        for row in rows
    }
    return step, values


def audit(out: Path) -> dict[str, object]:
    """Verify one downward crossing, no rebound, and final domain exit."""
    dumps = sorted(
        out.glob("open_collector_boundary_smoke_fine_*.dump"),
        key=lambda path: read_dump(path)[0],
    )
    if len(dumps) < 3:
        raise FileNotFoundError("At least three trajectory dumps are required")
    frames = [read_dump(path) for path in dumps]
    crossing_step = float("nan")
    post_crossing_states: list[tuple[float, float]] = []
    previous = None
    for step, particles in frames:
        current = particles.get(1)
        if previous is not None and current is not None:
            previous_step, previous_z = previous
            if previous_z > 0.0 and current[0] <= 0.0 and not np.isfinite(crossing_step):
                fraction = previous_z / (previous_z - current[0])
                crossing_step = previous_step + fraction * (step - previous_step)
        if np.isfinite(crossing_step) and current is not None:
            post_crossing_states.append(current)
        if current is not None:
            previous = (step, current[0])
    stdout = (out / "run_stdout.log").read_text(errors="replace") if (out / "run_stdout.log").is_file() else ""
    stderr = (out / "run_stderr.log").read_text(errors="replace") if (out / "run_stderr.log").is_file() else ""
    final_step, final_particles = frames[-1]
    upward_after_crossing = any(vz > 0.0 for _, vz in post_crossing_states)
    result = {
        "schema_version": 1,
        "status": "passed" if (
            np.isfinite(crossing_step)
            and 1 not in final_particles
            and not upward_after_crossing
            and not FATAL_RE.search(stdout + "\n" + stderr)
        ) else "failed",
        "crossing_count": 1 if np.isfinite(crossing_step) else 0,
        "interpolated_crossing_step": None if not np.isfinite(crossing_step) else crossing_step,
        "final_timestep": final_step,
        "particle_absent_at_final": 1 not in final_particles,
        "post_crossing_saved_state_count": len(post_crossing_states),
        "upward_velocity_after_crossing": upward_after_crossing,
        "solver_fatal_signature": bool(FATAL_RE.search(stdout + "\n" + stderr)),
        "interpretation": (
            "Solver-level boundary verification only; it verifies one-way collection "
            "and does not validate packed-bed dispersion."
        ),
    }
    result["passed"] = result["status"] == "passed"
    return result


def parse_args() -> argparse.Namespace:
    """Parse output directory and materialize/audit mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--audit", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Materialize or audit the boundary test."""
    args = parse_args()
    out = Path(args.out).resolve()
    if not args.audit:
        input_path, launcher = materialize(out)
        print(input_path)
        print(launcher)
        return 0
    result = audit(out)
    metrics = out / "open_collector_boundary_metrics.json"
    metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
