#!/usr/bin/env python3
"""Materialize and audit a type-1-only packed-bed outlet support test."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


RUN_ID = "type_selective_outlet_support_smoke"
OUTLET_M = 0.004
BED_ID = 1
FINE_ID = 2
BED_DIAMETER_M = 0.001
BED_INITIAL_VELOCITY_M_S = 0.2
FINE_INITIAL_VELOCITY_M_S = 2.0
MAXIMUM_BED_OVERLAP_M = 0.001 * BED_DIAMETER_M
TIMESTEP_SAFETY_LIMIT = 0.1
FATAL_RE = re.compile(r"ERROR:|MPI_ABORT|Lost atoms|Segmentation fault|\bKilled\b", re.I)


def input_text() -> str:
    """Return a two-particle test with a support acting only on type 1."""
    return f"""# Type-selective outlet-support verification
atom_style granular
atom_modify map array sort 0 0.0
boundary f f f
newton off
communicate mode single vel yes
units si
hard_particles yes
region domain block 0.0 0.0048 0.0 0.006 0.0 0.004 units box
create_box 2 domain
create_atoms 1 single 0.00349 0.002 0.002 units box
create_atoms 2 single 0.00395 0.004 0.002 units box
set atom {BED_ID} diameter 0.001
set atom {BED_ID} density 2390
set atom {FINE_ID} diameter 0.0002
set atom {FINE_ID} density 2390
group bed type 1
group fine type 2
velocity bed set {BED_INITIAL_VELOCITY_M_S} 0.0 0.0
velocity fine set {FINE_INITIAL_VELOCITY_M_S} 0.0 0.0
fix youngs all property/global youngsModulus peratomtype 9.0e10 9.0e10
fix poissons all property/global poissonsRatio peratomtype 0.25 0.25
fix restitution all property/global coefficientRestitution peratomtypepair 2 0.5 0.5 0.5 0.5
fix friction all property/global coefficientFriction peratomtypepair 2 0.0 0.0 0.0 0.0
pair_style gran model hertz tangential history limitForce on
pair_coeff * *
fix integrate all nve/sphere
fix wall_x1_bed bed wall/gran model hertz tangential history primitive type 1 xplane {OUTLET_M} limitForce on
timestep 5e-10
fix timestep_check all check/timestep/gran 10000 {TIMESTEP_SAFETY_LIMIT} {TIMESTEP_SAFETY_LIMIT}
thermo 10000
thermo_style custom step atoms f_timestep_check[1] f_timestep_check[2]
thermo_modify lost ignore norm no
dump trajectory all custom 10000 {RUN_ID}_all_*.dump id type x y z vx vy vz radius
dump_modify trajectory sort id
run 1000000
write_dump all custom {RUN_ID}_all_final.dump id type x y z vx vy vz radius modify sort id
write_restart {RUN_ID}.restart
"""


def materialize(out: Path) -> tuple[Path, Path]:
    """Write the solver input and launcher."""
    out.mkdir(parents=True, exist_ok=True)
    input_path = out / "in.type_selective_outlet_support"
    input_path.write_text(input_text(), encoding="utf-8")
    launcher = out / "run.sh"
    launcher.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"\n"
        "mpirun -np ${NP:-1} ${LIGGGHTS_BIN:?} -in in.type_selective_outlet_support "
        "> run_stdout.log 2> run_stderr.log\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    return input_path, launcher


def read_dump(path: Path) -> tuple[int, dict[int, tuple[int, float, float]]]:
    """Read timestep and per-ID type, axial position, and axial velocity."""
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
    required = {"id", "type", "x", "vx"}
    if step is None or columns is None or not required.issubset(columns):
        raise ValueError(f"Incomplete support-test dump: {path}")
    index = {name: columns.index(name) for name in required}
    return step, {
        int(float(row[index["id"]])): (
            int(float(row[index["type"]])),
            float(row[index["x"]]),
            float(row[index["vx"]]),
        )
        for row in rows
    }


def audit(out: Path) -> dict[str, object]:
    """Verify bed retention, fine-particle passage, and one-way removal."""
    paths = sorted(
        out.glob(f"{RUN_ID}_all_*.dump"), key=lambda path: read_dump(path)[0]
    )
    if len(paths) < 3:
        raise FileNotFoundError("At least three trajectory dumps are required")
    frames = [read_dump(path) for path in paths]
    bed_states = [particles[BED_ID] for _, particles in frames if BED_ID in particles]
    fine_states = [particles[FINE_ID] for _, particles in frames if FINE_ID in particles]
    downstream_fine = [state for state in fine_states if state[1] >= OUTLET_M]
    final_step, final_particles = frames[-1]
    stdout = (out / "run_stdout.log").read_text(errors="replace")
    stderr = (out / "run_stderr.log").read_text(errors="replace")
    dangerous = [
        int(value)
        for value in re.findall(r"Dangerous builds\s*=\s*(\d+)", stdout, re.I)
    ]
    safety_samples = []
    for line in stdout.splitlines():
        fields = line.split()
        if len(fields) < 4 or not fields[0].isdigit():
            continue
        try:
            safety_samples.append((float(fields[2]), float(fields[3])))
        except ValueError:
            continue
    bed_maximum_x = max((state[1] for state in bed_states), default=float("nan"))
    bed_final = final_particles.get(BED_ID)
    bed_retained = bool(
        bed_final is not None
        and bed_states
        and bed_maximum_x < OUTLET_M
        and bed_final[2] <= 0.0
    )
    fine_passed_without_reversal = bool(
        downstream_fine and all(state[2] > 0.0 for state in downstream_fine)
    )
    fine_removed = FINE_ID not in final_particles
    fatal = bool(FATAL_RE.search(stdout + "\n" + stderr))
    bed_overlap = (
        float("nan")
        if not np.isfinite(bed_maximum_x)
        else max(0.0, bed_maximum_x + 0.5 * BED_DIAMETER_M - OUTLET_M)
    )
    timestep_safe = bool(
        safety_samples
        and max(max(rayleigh, hertz) for rayleigh, hertz in safety_samples)
        <= TIMESTEP_SAFETY_LIMIT
    )
    overlap_safe = bool(
        np.isfinite(bed_overlap) and bed_overlap <= MAXIMUM_BED_OVERLAP_M
    )
    passed = bool(
        bed_retained
        and fine_passed_without_reversal
        and fine_removed
        and overlap_safe
        and timestep_safe
        and dangerous
        and sum(dangerous) == 0
        and not fatal
    )
    return {
        "schema_version": 1,
        "status": "passed" if passed else "failed",
        "passed": passed,
        "final_timestep": final_step,
        "bed_particle_retained": bed_retained,
        "bed_maximum_x_m": None if not np.isfinite(bed_maximum_x) else bed_maximum_x,
        "bed_initial_axial_velocity_m_s": BED_INITIAL_VELOCITY_M_S,
        "fine_initial_axial_velocity_m_s": FINE_INITIAL_VELOCITY_M_S,
        "bed_maximum_wall_overlap_m": None if not np.isfinite(bed_overlap) else bed_overlap,
        "bed_maximum_wall_overlap_basis": (
            "maximum over saved trajectory frames; continuous contact severity is "
            "bounded independently by fix check/timestep/gran"
        ),
        "maximum_allowed_bed_overlap_m": MAXIMUM_BED_OVERLAP_M,
        "production_scale_overlap_passed": overlap_safe,
        "bed_final_axial_velocity_m_s": None if bed_final is None else bed_final[2],
        "fine_particle_crossed_support_plane": bool(downstream_fine),
        "fine_particle_backward_after_crossing": any(
            state[2] <= 0.0 for state in downstream_fine
        ),
        "fine_particle_absent_at_final": fine_removed,
        "dangerous_neighbor_builds_total": sum(dangerous) if dangerous else None,
        "maximum_rayleigh_fraction": max((item[0] for item in safety_samples), default=None),
        "maximum_hertz_fraction": max((item[1] for item in safety_samples), default=None),
        "timestep_safety_limit": TIMESTEP_SAFETY_LIMIT,
        "runtime_timestep_safety": timestep_safe,
        "solver_fatal_signature": fatal,
        "interpretation": (
            "Solver-level group-selectivity and boundary-direction test only; it "
            "does not validate packed-bed breakthrough magnitude."
        ),
    }


def main() -> int:
    """Materialize or audit the solver test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if not args.audit:
        materialize(out)
        return 0
    result = audit(out)
    metrics = out / "type_selective_outlet_support_metrics.json"
    metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
