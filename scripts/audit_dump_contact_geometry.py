#!/usr/bin/env python3
"""Check contact degree and overlap severity in one LAMMPS custom dump."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


REQUIRED_COLUMNS = ("id", "type", "x", "y", "z", "radius")


def read_custom_dump(path: Path) -> tuple[int, list[str], np.ndarray]:
    """Read the first snapshot from a LAMMPS custom dump."""
    with path.open(encoding="utf-8") as handle:
        if handle.readline().strip() != "ITEM: TIMESTEP":
            raise ValueError("missing TIMESTEP header")
        timestep = int(handle.readline().strip())
        if handle.readline().strip() != "ITEM: NUMBER OF ATOMS":
            raise ValueError("missing NUMBER OF ATOMS header")
        atom_count = int(handle.readline().strip())
        if not handle.readline().startswith("ITEM: BOX BOUNDS"):
            raise ValueError("missing BOX BOUNDS header")
        for _ in range(3):
            handle.readline()
        atom_header = handle.readline().strip().split()
        if atom_header[:2] != ["ITEM:", "ATOMS"]:
            raise ValueError("missing ATOMS header")
        columns = atom_header[2:]
        missing = sorted(set(REQUIRED_COLUMNS) - set(columns))
        if missing:
            raise ValueError(f"missing atom columns: {missing}")
        data = np.loadtxt(handle, max_rows=atom_count)
    data = np.atleast_2d(data)
    if data.shape != (atom_count, len(columns)):
        raise ValueError(
            f"atom table shape {data.shape} does not match "
            f"({atom_count}, {len(columns)})"
        )
    return timestep, columns, data


def summarize_contact_geometry(
    path: Path,
    *,
    skin_m: float,
    severe_overlap_fraction: float,
) -> dict[str, object]:
    """Return conservative neighbour-search and physical-contact statistics."""
    if skin_m < 0:
        raise ValueError("skin_m must be non-negative")
    if not 0 < severe_overlap_fraction < 1:
        raise ValueError("severe_overlap_fraction must lie between zero and one")

    timestep, columns, data = read_custom_dump(path)
    index = {name: columns.index(name) for name in REQUIRED_COLUMNS}
    particle_id = data[:, index["id"]].astype(np.int64)
    particle_type = data[:, index["type"]].astype(np.int64)
    xyz = data[:, [index["x"], index["y"], index["z"]]]
    radius = data[:, index["radius"]]
    if np.any(radius <= 0) or not np.all(np.isfinite(xyz)):
        raise ValueError("coordinates and radii must be finite and radii positive")
    if len(np.unique(particle_id)) != len(particle_id):
        raise ValueError("particle IDs are not unique")

    search_radius = float(2.0 * radius.max() + skin_m)
    candidate_lists = cKDTree(xyz).query_ball_point(
        xyz, r=search_radius, workers=-1
    )
    candidate_degree = np.zeros(len(data), dtype=np.int64)
    contact_degree = np.zeros(len(data), dtype=np.int64)
    maximum_overlap_fraction = np.zeros(len(data), dtype=float)
    severe_pairs = 0
    contact_pairs = 0

    for row, candidates in enumerate(candidate_lists):
        neighbours = np.asarray(candidates, dtype=np.int64)
        neighbours = neighbours[neighbours != row]
        candidate_degree[row] = len(neighbours)
        if not len(neighbours):
            continue
        distance = np.linalg.norm(xyz[neighbours] - xyz[row], axis=1)
        overlap = radius[row] + radius[neighbours] - distance
        in_contact = overlap >= 0
        contact_degree[row] = int(np.count_nonzero(in_contact))
        if np.any(in_contact):
            normalized = overlap[in_contact] / np.minimum(
                radius[row], radius[neighbours[in_contact]]
            )
            maximum_overlap_fraction[row] = float(normalized.max())
            forward = neighbours[in_contact] > row
            contact_pairs += int(np.count_nonzero(forward))
            severe_pairs += int(
                np.count_nonzero(
                    forward
                    & (normalized >= severe_overlap_fraction)
                )
            )

    def group_summary(mask: np.ndarray) -> dict[str, object]:
        return {
            "particle_count": int(np.count_nonzero(mask)),
            "candidate_degree_max": int(candidate_degree[mask].max()),
            "candidate_degree_p99_9": float(
                np.quantile(candidate_degree[mask], 0.999)
            ),
            "contact_degree_max": int(contact_degree[mask].max()),
            "contact_degree_p99_9": float(np.quantile(contact_degree[mask], 0.999)),
            "maximum_overlap_fraction_of_smaller_radius": float(
                maximum_overlap_fraction[mask].max()
            ),
        }

    groups = {"all": group_summary(np.ones(len(data), dtype=bool))}
    for kind in sorted(np.unique(particle_type)):
        groups[f"type_{kind}"] = group_summary(particle_type == kind)

    return {
        "schema_version": 1,
        "source_dump": str(path.resolve()),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "timestep": timestep,
        "particle_count": len(data),
        "search_radius_m": search_radius,
        "skin_assumption_m": skin_m,
        "contact_pair_count": contact_pairs,
        "severe_overlap_fraction_threshold": severe_overlap_fraction,
        "severe_overlap_pair_count": severe_pairs,
        "groups": groups,
        "interpretation_boundary": (
            "Candidate degree is a conservative geometric count within twice "
            "the largest radius plus the stated skin; it is not the internal "
            "LIGGGHTS neighbour-list length. Contact degree uses sphere overlap. "
            "Neither quantity alone proves pore blockage or transport failure."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dump", type=Path)
    parser.add_argument("--skin-m", type=float, default=1.0e-4)
    parser.add_argument("--severe-overlap-fraction", type=float, default=0.1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = summarize_contact_geometry(
        args.dump,
        skin_m=args.skin_m,
        severe_overlap_fraction=args.severe_overlap_fraction,
    )
    rendered = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
