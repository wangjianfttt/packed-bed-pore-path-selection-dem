#!/usr/bin/env python3
"""Extract first saved fine-particle coordinates from existing DEM dumps."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_open_outlet_transport import read_type2_frame, sorted_dump_paths  # noqa: E402


SEED_PATTERN = re.compile(r"_b(?P<bed>\d+)_r(?P<release>\d+)_")


def parse_args() -> argparse.Namespace:
    """Parse case directories and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        required=True,
        help="Existing case directory; repeat this option for each realization.",
    )
    parser.add_argument("--expected-particles", type=int, default=3000)
    parser.add_argument("--dt", type=float, default=5.0e-10)
    parser.add_argument("--out", required=True)
    parser.add_argument("--provenance", required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one source file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_seeds(run_id: str) -> tuple[int, int]:
    """Extract bed and release seeds from a canonical Paper 1 run ID."""
    match = SEED_PATTERN.search(run_id)
    if match is None:
        raise ValueError(f"run ID does not contain bed/release seeds: {run_id}")
    return int(match.group("bed")), int(match.group("release"))


def extract_case(
    case_dir: Path, expected_particles: int, dt: float
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Return each type-2 particle's first saved state and source-frame hashes."""
    if expected_particles <= 0 or dt <= 0.0:
        raise ValueError("expected_particles and dt must be positive")
    case_dir = case_dir.resolve()
    run_id = case_dir.name
    bed_seed, release_seed = parse_seeds(run_id)
    paths = sorted_dump_paths(case_dir)
    if not paths:
        raise FileNotFoundError(f"no type-2 dump files found in {case_dir}")
    first: dict[int, dict[str, object]] = {}
    sources: list[dict[str, object]] = []
    for path in paths:
        frame = read_type2_frame(path)
        digest = file_sha256(path)
        new_count = 0
        for particle_id, x, y, z, vx, vy, vz in zip(
            frame.ids, frame.x, frame.y, frame.z, frame.vx, frame.vy, frame.vz
        ):
            pid = int(particle_id)
            if pid in first:
                continue
            first[pid] = {
                "run_id": run_id,
                "bed_seed": bed_seed,
                "release_seed": release_seed,
                "particle_id": pid,
                "first_timestep": int(frame.timestep),
                "first_time_s": float(frame.timestep * dt),
                "initial_x_m": float(x),
                "initial_y_m": float(y),
                "initial_z_m": float(z),
                "initial_vx_m_s": float(vx),
                "initial_vy_m_s": float(vy),
                "initial_vz_m_s": float(vz),
                "source_dump": str(path),
                "source_dump_sha256": digest,
            }
            new_count += 1
        sources.append(
            {
                "path": str(path),
                "sha256": digest,
                "timestep": int(frame.timestep),
                "new_particle_count": new_count,
                "cumulative_particle_count": len(first),
            }
        )
        if len(first) == expected_particles:
            break
        if len(first) > expected_particles:
            raise ValueError(f"{run_id} exceeds expected particle count")
    if len(first) != expected_particles:
        raise ValueError(
            f"{run_id} has {len(first)} first observations; expected {expected_particles}"
        )
    table = pd.DataFrame(first.values()).sort_values("particle_id").reset_index(drop=True)
    if table["particle_id"].duplicated().any():
        raise ValueError(f"duplicate particle IDs found in {run_id}")
    return table, sources


def main() -> int:
    """Extract all requested cases and write a source-traced compact table."""
    args = parse_args()
    tables = []
    case_records = []
    run_ids: set[str] = set()
    for raw_case in args.case:
        case_dir = Path(raw_case)
        if case_dir.name in run_ids:
            raise ValueError(f"duplicate case requested: {case_dir.name}")
        table, sources = extract_case(case_dir, args.expected_particles, args.dt)
        run_ids.add(case_dir.name)
        tables.append(table)
        case_records.append(
            {
                "run_id": case_dir.name,
                "case_dir": str(case_dir.resolve()),
                "particle_count": len(table),
                "source_frames": sources,
            }
        )
    combined = pd.concat(tables, ignore_index=True)
    out = Path(args.out).resolve()
    provenance = Path(args.provenance).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    provenance.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out, index=False)
    record = {
        "status": "complete_derived_initial_positions",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "case_count": len(case_records),
        "expected_particles_per_case": args.expected_particles,
        "dt_s": args.dt,
        "cases": case_records,
        "output": {"path": str(out), "sha256": file_sha256(out)},
        "scope": "Derived first-saved type-2 states only; no DEM solver was started.",
    }
    provenance.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
