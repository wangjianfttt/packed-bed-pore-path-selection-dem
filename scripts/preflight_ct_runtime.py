#!/usr/bin/env python3
"""Measure full-scale numerical-CT runtime and memory on an accepted clean bed."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np

from analyze_delaunay_pore_throats import read_liggghts_centres
from analyze_geometric_clogging_branch import (
    BED_RADIUS_M,
    physical_domain_from_bed_centres,
    void_connectivity_metrics,
    voxel_shape,
    voxelize_spheres,
)
from analyze_open_outlet_transport import file_sha256


def peak_rss_bytes() -> int:
    """Return process peak resident memory in bytes on Linux or macOS."""
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if platform.system() == "Darwin" else value * 1024


def evaluate_clean_bed(
    bed_centres: np.ndarray,
    voxel_size_m: float,
    bed_radius_m: float = BED_RADIUS_M,
    execute: bool = True,
) -> dict[str, object]:
    """Estimate array scale and optionally execute clean-bed CT connectivity."""
    if bed_centres.ndim != 2 or bed_centres.shape[1] != 3 or len(bed_centres) == 0:
        raise ValueError("bed_centres must be a nonempty (n, 3) array")
    if voxel_size_m <= 0.0:
        raise ValueError("voxel_size_m must be positive")
    physical_domain = physical_domain_from_bed_centres(
        bed_centres, bed_radius_m=bed_radius_m
    )
    domain_upper = np.asarray(physical_domain, dtype=float)
    intersecting = bed_centres[
        np.all(bed_centres + bed_radius_m > 0.0, axis=1)
        & np.all(bed_centres - bed_radius_m < domain_upper, axis=1)
    ]
    shape = voxel_shape(physical_domain, voxel_size_m)
    voxel_count = int(np.prod(shape, dtype=np.int64))
    report: dict[str, object] = {
        "schema_version": 1,
        "status": "estimated" if not execute else "running",
        "interpretation_scope": (
            "computational preflight only; not a manuscript CT or clogging result"
        ),
        "voxel_size_m": voxel_size_m,
        "physical_domain_m": list(physical_domain),
        "shape_xyz": list(shape),
        "voxel_count": voxel_count,
        "bed_particle_count_input": int(len(bed_centres)),
        "bed_particle_count_intersecting_domain": int(len(intersecting)),
        "one_boolean_array_bytes": voxel_count,
        "four_boolean_arrays_lower_bound_bytes": 4 * voxel_count,
    }
    if not execute:
        return report
    rss_before = peak_rss_bytes()
    start = time.perf_counter()
    solid = voxelize_spheres(
        intersecting,
        np.full(len(intersecting), bed_radius_m),
        domain=physical_domain,
        voxel_size=voxel_size_m,
    )
    voxelization_seconds = time.perf_counter() - start
    connectivity_start = time.perf_counter()
    connectivity = void_connectivity_metrics(solid)
    connectivity_seconds = time.perf_counter() - connectivity_start
    report.update(
        {
            "status": "complete",
            "voxelization_wall_seconds": voxelization_seconds,
            "connectivity_wall_seconds": connectivity_seconds,
            "total_wall_seconds": time.perf_counter() - start,
            "peak_rss_before_bytes": rss_before,
            "peak_rss_after_bytes": peak_rss_bytes(),
            "solid_fraction": float(np.mean(solid)),
            "porosity": float(np.mean(~solid)),
            **connectivity,
        }
    )
    return report


def parse_args() -> argparse.Namespace:
    """Parse accepted-bed, resolution, execution and output arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bed-data", required=True)
    parser.add_argument("--voxel-size", type=float, default=2.5e-5)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Report array dimensions without allocating the CT volume.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the clean-bed computational preflight and write JSON evidence."""
    args = parse_args()
    bed_data = Path(args.bed_data).resolve()
    report = evaluate_clean_bed(
        read_liggghts_centres(bed_data),
        voxel_size_m=args.voxel_size,
        execute=not args.estimate_only,
    )
    report["bed_data_path"] = str(bed_data)
    report["bed_data_sha256"] = file_sha256(bed_data)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
