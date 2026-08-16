#!/usr/bin/env python3
"""Materialize an unsoftened physical-relaxation contingency for three beds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one source data file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def highest_surface(path: Path) -> float:
    """Return the highest type-1 sphere surface in a granular data file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        header = lines.index("Atoms")
    except ValueError as error:
        raise ValueError(f"Missing Atoms section in {path}") from error
    surfaces: list[float] = []
    for line in lines[header + 1 :]:
        if not line.strip():
            continue
        values = line.split()
        if len(values) < 7 or not values[0].isdigit():
            if surfaces:
                break
            continue
        if int(values[1]) == 1:
            surfaces.append(float(values[6]) + float(values[2]) / 2.0)
    if len(surfaces) != 10000:
        raise ValueError(f"Expected 10,000 bed particles in {path}, found {len(surfaces)}")
    return max(surfaces)


def render_input(source: Path, run_id: str, lid_m: float, config: dict) -> str:
    """Render one 90 GPa physical-only relaxation input."""
    youngs = float(config["youngs_modulus_pa"])
    poisson = float(config["poisson_ratio"])
    restitution = float(config["physical_restitution_input"])
    friction = float(config["friction"])
    step = float(config["time_step_s"])
    thermo = int(config["thermo_interval_steps"])
    dump = int(config["dump_interval_steps"])
    relaxation = int(config["physical_relaxation_steps"])
    return f"""# Extended physical relaxation; no stiffness softening or damping stage.
units si
atom_style granular
boundary f f f
newton off
communicate mode single vel yes
read_data {source}
hard_particles yes

fix youngs all property/global youngsModulus peratomtype {youngs:.12g} {youngs:.12g}
fix poissons all property/global poissonsRatio peratomtype {poisson:.12g} {poisson:.12g}
fix restitution all property/global coefficientRestitution peratomtypepair 2 {restitution:.12g} {restitution:.12g} {restitution:.12g} {restitution:.12g}
fix friction all property/global coefficientFriction peratomtypepair 2 {friction:.12g} {friction:.12g} {friction:.12g} {friction:.12g}
pair_style gran model hertz tangential history limitForce on
pair_coeff * *
neighbor 0.0002 bin
neigh_modify delay 0 every 1 check yes

fix gravity all gravity 9.81 vector 0.0 0.0 -1.0
fix integrator all nve/sphere
fix wall_x0 all wall/gran model hertz tangential history primitive type 1 xplane 0.0 limitForce on
fix wall_x1 all wall/gran model hertz tangential history primitive type 1 xplane 0.045 limitForce on
fix wall_y0 all wall/gran model hertz tangential history primitive type 1 yplane 0.0 limitForce on
fix wall_y1 all wall/gran model hertz tangential history primitive type 1 yplane 0.015 limitForce on
fix wall_z0 all wall/gran model hertz tangential history primitive type 1 zplane 0.0 limitForce on
fix wall_z1 all wall/gran model hertz tangential history primitive type 1 zplane {lid_m:.12g} limitForce on

timestep {step:.12g}
fix timestep_check all check/timestep/gran 1000 0.1 0.1
thermo {thermo}
thermo_style custom step atoms ke f_timestep_check[1] f_timestep_check[2]
thermo_modify lost error norm no
log {run_id}.log
dump bed_dump all custom {dump} {run_id}_all_*.dump id type x y z vx vy vz radius
dump_modify bed_dump sort id

run {relaxation}
write_restart {run_id}.restart
write_data {run_id}.data
"""


def source_cases(audit: dict, labels: list[int]) -> dict[int, dict]:
    """Select exactly one SHA-traced source case for every requested bed label."""
    selected: dict[int, dict] = {}
    for case in audit.get("cases", []):
        run_id = str(case.get("run_id", ""))
        for label in labels:
            if f"b{label}_" in run_id:
                if label in selected:
                    raise ValueError(f"Duplicate source case for b{label}")
                selected[label] = case
    missing = sorted(set(labels).difference(selected))
    if missing:
        raise ValueError(f"Missing source cases for bed labels: {missing}")
    return selected


def resolve_source(source_audit: Path, record: dict, label: int) -> tuple[Path, str]:
    """Resolve an archived source by digest rather than trusting a stale path."""
    expected_digest = str(record.get("final_data_sha256", ""))
    if len(expected_digest) != 64:
        raise ValueError(f"Missing SHA-traced source data for b{label}")
    recorded = Path(str(record.get("final_data_path", ""))).expanduser()
    run_id = str(record.get("run_id", ""))
    archived = source_audit.parent.parent / run_id / f"{run_id}.data"
    candidates = list(dict.fromkeys(path.resolve() for path in (recorded, archived)))
    mismatches: list[str] = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        observed = sha256(candidate)
        if observed == expected_digest:
            return candidate, observed
        mismatches.append(str(candidate))
    detail = f"; digest mismatches: {mismatches}" if mismatches else ""
    raise ValueError(f"No digest-matched source data for b{label}{detail}")


def materialize(source_audit: Path, config: dict, out: Path) -> pd.DataFrame:
    """Create three physical-only cases after verifying source-file digests."""
    labels = [int(value) for value in config["bed_labels"]]
    audit = json.loads(source_audit.read_text(encoding="utf-8"))
    selected = source_cases(audit, labels)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for label in labels:
        source_record = selected[label]
        source, observed_digest = resolve_source(source_audit, source_record, label)
        run_id = f"paper1_bed_b{label}_extended_physical_90gpa"
        surface = highest_surface(source)
        lid = surface + float(config["lid_release_m"])
        case_dir = out / run_id
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "in.extended_physical_relaxation").write_text(
            render_input(source, run_id, lid, config), encoding="utf-8"
        )
        launcher = case_dir / "run.sh"
        launcher.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"\n"
            "mpirun -np ${NP:-8} ${LIGGGHTS_BIN:?} "
            "-in in.extended_physical_relaxation > run_stdout.log 2> run_stderr.log\n",
            encoding="utf-8",
        )
        launcher.chmod(0o755)
        rows.append(
            {
                "run_id": run_id,
                "bed_label": label,
                "case_dir": str(case_dir),
                "source_data": str(source),
                "source_data_sha256": observed_digest,
                "source_audit": str(source_audit.resolve()),
                "initial_highest_surface_m": surface,
                "physical_lid_m": lid,
                "lid_release_m": float(config["lid_release_m"]),
                "target_final_step": int(config["physical_relaxation_steps"]),
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "bed_extended_physical_manifest.csv", index=False)
    return frame


def parse_args() -> argparse.Namespace:
    """Parse source audit, configuration and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-audit", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Materialize the configured contingency cases."""
    args = parse_args()
    frame = materialize(
        Path(args.source_audit).resolve(),
        yaml.safe_load(Path(args.config).read_text(encoding="utf-8")),
        Path(args.out).resolve(),
    )
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
