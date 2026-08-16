#!/usr/bin/env python3
"""Materialize and audit an axial gas-swept open-outlet solver test."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


RUN_ID = "gas_swept_open_outlet_smoke"
OUTLET_M = 0.045
FATAL_RE = re.compile(r"ERROR:|MPI_ABORT|Segmentation fault|\bKilled\b", re.I)


def input_text() -> str:
    """Return a one-particle Stokes-drag test with no downstream wall."""
    coefficient = 3.0 * np.pi * 1.96e-5 * 2.25e-5
    return f"""# Axial gas-swept open-outlet boundary verification
atom_style granular
atom_modify map array sort 0 0.0
boundary f f f
newton off
communicate mode single vel yes
units si
hard_particles yes
region domain block -0.001 0.0505 0.0 0.015 0.0 0.013 units box
create_box 2 domain
create_atoms 2 single 0.044 0.0075 0.0065 units box
set atom 1 diameter 2.25e-5
set atom 1 density 2390
group fine type 2
velocity fine set 0.5 0.0 0.0
variable drag atom (type==2)*{coefficient:.12g}*(1.5-vx)
fix drag fine addforce v_drag 0.0 0.0
fix integrate fine nve/sphere
timestep 1e-6
thermo 100
thermo_style custom step atoms
thermo_modify lost ignore norm no
dump trajectory fine custom 100 {RUN_ID}_fine_*.dump id type x y z vx vy vz radius
dump_modify trajectory sort id
run 10000
write_dump fine custom {RUN_ID}_fine_final.dump id type x y z vx vy vz radius modify sort id
write_restart {RUN_ID}.restart
"""


def materialize(out: Path) -> tuple[Path, Path]:
    """Write the solver input and launcher."""
    out.mkdir(parents=True, exist_ok=True)
    input_path = out / "in.gas_swept_open_outlet"
    input_path.write_text(input_text(), encoding="utf-8")
    launcher = out / "run.sh"
    launcher.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"\n"
        "mpirun -np ${NP:-1} ${LIGGGHTS_BIN:?} -in in.gas_swept_open_outlet "
        "> run_stdout.log 2> run_stderr.log\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    return input_path, launcher


def read_dump(path: Path) -> tuple[int, dict[int, tuple[float, float]]]:
    """Read timestep and per-ID axial position and velocity."""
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
    if step is None or columns is None or not {"id", "x", "vx"}.issubset(columns):
        raise ValueError(f"Incomplete smoke dump: {path}")
    index = {name: columns.index(name) for name in ("id", "x", "vx")}
    return step, {
        int(float(row[index["id"]])): (
            float(row[index["x"]]),
            float(row[index["vx"]]),
        )
        for row in rows
    }


def audit(out: Path) -> dict[str, object]:
    """Verify first passage, downstream motion, and final open-boundary exit."""
    paths = sorted(
        out.glob(f"{RUN_ID}_fine_*.dump"), key=lambda path: read_dump(path)[0]
    )
    if len(paths) < 3:
        raise FileNotFoundError("At least three trajectory dumps are required")
    frames = [read_dump(path) for path in paths]
    crossing_step = float("nan")
    post_crossing: list[tuple[float, float]] = []
    previous = None
    for step, particles in frames:
        current = particles.get(1)
        if previous is not None and current is not None:
            previous_step, previous_x = previous
            if previous_x < OUTLET_M <= current[0] and not np.isfinite(crossing_step):
                fraction = (OUTLET_M - previous_x) / (current[0] - previous_x)
                crossing_step = previous_step + fraction * (step - previous_step)
        if np.isfinite(crossing_step) and current is not None:
            post_crossing.append(current)
        if current is not None:
            previous = (step, current[0])
    stdout = (out / "run_stdout.log").read_text(errors="replace") if (out / "run_stdout.log").is_file() else ""
    stderr = (out / "run_stderr.log").read_text(errors="replace") if (out / "run_stderr.log").is_file() else ""
    final_step, final_particles = frames[-1]
    backward = any(vx < 0.0 for _, vx in post_crossing)
    passed = bool(
        np.isfinite(crossing_step)
        and 1 not in final_particles
        and post_crossing
        and not backward
        and not FATAL_RE.search(stdout + "\n" + stderr)
    )
    return {
        "schema_version": 1,
        "status": "passed" if passed else "failed",
        "passed": passed,
        "crossing_count": 1 if np.isfinite(crossing_step) else 0,
        "interpolated_crossing_step": None if not np.isfinite(crossing_step) else crossing_step,
        "final_timestep": final_step,
        "particle_absent_at_final": 1 not in final_particles,
        "post_crossing_saved_state_count": len(post_crossing),
        "backward_velocity_after_crossing": backward,
        "solver_fatal_signature": bool(FATAL_RE.search(stdout + "\n" + stderr)),
        "interpretation": (
            "Solver-level axial boundary verification only; it does not validate "
            "packed-bed breakthrough magnitude."
        ),
    }


def main() -> int:
    """Materialize or audit the test case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if not args.audit:
        materialize(out)
        return 0
    result = audit(out)
    (out / "gas_swept_open_outlet_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
