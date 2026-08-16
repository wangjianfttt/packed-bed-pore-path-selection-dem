#!/usr/bin/env python3
"""Audit packing-specific physical-lid geometry for the three formal beds."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    """Parse project root, formal manifest, and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def read_granular_spheres(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return sphere centres and diameters from a LIGGGHTS granular data file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        atom_start = lines.index("Atoms") + 1
    except ValueError as error:
        raise ValueError(f"Missing Atoms section in {path}") from error
    centres: list[list[float]] = []
    diameters: list[float] = []
    for line in lines[atom_start:]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped[0].isalpha():
            break
        values = stripped.split()
        if len(values) < 7:
            raise ValueError(f"Malformed granular atom row in {path}: {line}")
        diameters.append(float(values[2]))
        centres.append([float(values[4]), float(values[5]), float(values[6])])
    if not centres:
        raise ValueError(f"No spheres found in {path}")
    return np.asarray(centres, dtype=float), np.asarray(diameters, dtype=float)


def physical_lid_from_input(path: Path) -> float:
    """Return the top Hertz-wall coordinate from one formal transport input."""
    match = re.search(
        r"(?m)^fix wall_z1 .* zplane ([-+0-9.eE]+) limitForce on\s*$",
        path.read_text(encoding="utf-8"),
    )
    if match is None:
        raise ValueError(f"Missing limited top wall in {path}")
    return float(match.group(1))


def bed_data_from_input(path: Path) -> Path:
    """Return the exact bed data path declared by a formal transport input."""
    match = re.search(
        r"(?m)^read_data\s+(.+?)\s*$",
        path.read_text(encoding="utf-8"),
    )
    if match is None:
        raise ValueError(f"Missing read_data in {path}")
    value = Path(match.group(1))
    return value if value.is_absolute() else (path.parent / value).resolve()


def audit_bed(
    bed_seed: int,
    data_path: Path,
    input_path: Path,
    minimum_fine_diameter_m: float = 17.5e-6,
) -> dict[str, float | int | bool | str]:
    """Return traceable top-surface and lid-clearance metrics for one bed."""
    centres, diameters = read_granular_spheres(data_path)
    surfaces = centres[:, 2] + 0.5 * diameters
    surface_top = float(np.max(surfaces))
    lid = physical_lid_from_input(input_path)
    clearance = lid - surface_top
    near5 = surface_top - surfaces <= 5.0e-6
    near10 = surface_top - surfaces <= 10.0e-6
    xy5 = centres[near5, :2]
    return {
        "bed_seed": bed_seed,
        "bed_data": str(data_path.resolve()),
        "representative_input": str(input_path.resolve()),
        "bed_particle_count": len(centres),
        "highest_bed_surface_m": surface_top,
        "physical_lid_m": lid,
        "lid_clearance_m": clearance,
        "minimum_fine_diameter_m": minimum_fine_diameter_m,
        "clearance_over_minimum_fine_diameter": clearance / minimum_fine_diameter_m,
        "particles_within_5um_of_top": int(np.sum(near5)),
        "particles_within_10um_of_top": int(np.sum(near10)),
        "top5um_x_span_m": float(np.ptp(xy5[:, 0])),
        "top5um_y_span_m": float(np.ptp(xy5[:, 1])),
        "positive_clearance": clearance > 0.0,
        "clearance_not_above_2um": clearance <= 2.0e-6,
        "clearance_below_minimum_fine_diameter": clearance < minimum_fine_diameter_m,
    }


def main() -> int:
    """Audit all formal packing seeds and save CSV plus summary JSON."""
    args = parse_args()
    project = Path(args.project_root).resolve()
    manifest = pd.read_csv(Path(args.manifest).resolve())
    rows: list[dict[str, object]] = []
    for bed_seed in (401, 501, 601):
        selected = manifest[pd.to_numeric(manifest["bed_seed"], errors="coerce") == bed_seed]
        if selected.empty:
            raise ValueError(f"Manifest has no formal case for bed seed {bed_seed}")
        case_dir = project / str(selected.iloc[0]["case_dir"])
        input_path = case_dir / "in.debris_injection"
        data_path = bed_data_from_input(input_path)
        if f"_b{bed_seed}_reequilibrated_stage2_90gpa.data" not in data_path.name:
            raise ValueError(f"Formal case for b{bed_seed} does not use the accepted stage-2 bed")
        rows.append(
            audit_bed(
                bed_seed,
                data_path,
                input_path,
            )
        )
    frame = pd.DataFrame(rows)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    gates = frame[
        [
            "positive_clearance",
            "clearance_not_above_2um",
            "clearance_below_minimum_fine_diameter",
        ]
    ].all(axis=1)
    summary = {
        "beds": len(frame),
        "all_lid_geometry_gates_passed": bool(len(frame) == 3 and gates.all()),
        "minimum_clearance_m": float(frame["lid_clearance_m"].min()),
        "maximum_clearance_m": float(frame["lid_clearance_m"].max()),
        "minimum_top5um_particles": int(frame["particles_within_5um_of_top"].min()),
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(frame.to_string(index=False))
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_lid_geometry_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
