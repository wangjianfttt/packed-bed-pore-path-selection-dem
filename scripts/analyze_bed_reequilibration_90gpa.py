#!/usr/bin/env python3
"""Audit mechanical convergence of re-equilibrated 90 GPa beds."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree


STEP_RE = re.compile(r"_(\d+)\.dump$")
FATAL_RE = re.compile(r"ERROR|Lost atoms|MPI_ABORT|Segmentation fault|\bKilled\b", re.I)
DATA_DUMP_POSITION_TOLERANCE_M = 1.0e-7


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one accepted bed artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_frame(path: Path) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read IDs, positions, velocities, and radii from one custom dump."""
    lines = path.read_text(encoding="utf-8").splitlines()
    step_index = lines.index("ITEM: TIMESTEP")
    step = int(lines[step_index + 1])
    header = next(i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS"))
    columns = lines[header].split()[2:]
    index = {name: columns.index(name) for name in ("id", "type", "x", "y", "z", "vx", "vy", "vz", "radius")}
    rows = []
    for line in lines[header + 1 :]:
        values = line.split()
        if int(float(values[index["type"]])) == 1:
            rows.append(
                (
                    int(float(values[index["id"]])),
                    *[float(values[index[name]]) for name in ("x", "y", "z")],
                    *[float(values[index[name]]) for name in ("vx", "vy", "vz")],
                    float(values[index["radius"]]),
                )
            )
    rows.sort()
    data = np.asarray(rows, dtype=float)
    return step, data[:, 0].astype(np.int64), data[:, 1:4], data[:, 4:7], data[:, 7]


def read_data_state(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read sorted type-1 IDs, positions, and radii from granular data."""
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        header = lines.index("Atoms")
    except ValueError as exc:
        raise ValueError(f"Missing Atoms section in {path}") from exc
    rows = []
    for line in lines[header + 1 :]:
        values = line.split()
        if not values:
            continue
        if len(values) < 7 or not values[0].isdigit():
            if rows:
                break
            continue
        if int(values[1]) == 1:
            rows.append(
                (
                    int(values[0]),
                    float(values[4]),
                    float(values[5]),
                    float(values[6]),
                    float(values[2]) / 2.0,
                )
            )
    rows.sort()
    data = np.asarray(rows, dtype=float)
    if data.shape != (10_000, 5):
        raise ValueError(f"Expected 10,000 type-1 particles in {path}, found {len(rows)}")
    return data[:, 0].astype(np.int64), data[:, 1:4], data[:, 4]


def terminal_steps_are_consecutive(
    steps: list[int], expected_final_step: int, dump_interval: int
) -> bool:
    """Return whether the final six frames form the declared terminal window."""
    if dump_interval <= 0 or len(steps) < 6:
        return False
    expected = list(
        range(expected_final_step - 5 * dump_interval, expected_final_step + 1, dump_interval)
    )
    return steps[-6:] == expected


def overlap_statistics(
    positions: np.ndarray, radii: np.ndarray, dp_m: float = 1e-3
) -> dict[str, float | int]:
    """Return positive bed--bed overlap count and normalized quantiles."""
    pairs = np.asarray(list(cKDTree(positions).query_pairs(2.0 * float(radii.max()))), dtype=int)
    if pairs.size == 0:
        return {
            "positive_overlap_contact_count": 0,
            "median_overlap_over_dp": 0.0,
            "q95_overlap_over_dp": 0.0,
            "q99_overlap_over_dp": 0.0,
            "max_overlap_over_dp": 0.0,
        }
    distances = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)
    overlaps = radii[pairs[:, 0]] + radii[pairs[:, 1]] - distances
    positive = overlaps[overlaps > 0.0] / dp_m
    if positive.size == 0:
        return {
            "positive_overlap_contact_count": 0,
            "median_overlap_over_dp": 0.0,
            "q95_overlap_over_dp": 0.0,
            "q99_overlap_over_dp": 0.0,
            "max_overlap_over_dp": 0.0,
        }
    return {
        "positive_overlap_contact_count": int(positive.size),
        "median_overlap_over_dp": float(np.median(positive)),
        "q95_overlap_over_dp": float(np.quantile(positive, 0.95)),
        "q99_overlap_over_dp": float(np.quantile(positive, 0.99)),
        "max_overlap_over_dp": float(positive.max()),
    }


def final_overlap_over_dp(
    positions: np.ndarray, radii: np.ndarray, dp_m: float = 1e-3
) -> float:
    """Return the maximum positive sphere overlap normalized by bed diameter."""
    return float(overlap_statistics(positions, radii, dp_m)["max_overlap_over_dp"])


def analyze_case(case_dir: Path, run_id: str, config: dict) -> dict[str, object]:
    """Compute convergence metrics and acceptance for one relaxed bed."""
    dumps = sorted(case_dir.glob(f"{run_id}_all_*.dump"), key=lambda p: int(STEP_RE.search(p.name).group(1)))
    if len(dumps) < 6:
        raise ValueError(f"Need at least six frames in {case_dir}")
    frames = [read_frame(path) for path in dumps]
    ids0 = frames[0][1]
    if len(ids0) != 10000 or any(not np.array_equal(ids0, frame[1]) for frame in frames):
        raise ValueError(f"Bed ID mismatch in {run_id}")
    final_step, _, final_xyz, final_v, radii = frames[-1]
    speeds = np.linalg.norm(final_v, axis=1)
    overlap = overlap_statistics(final_xyz, radii)
    late = frames[-6:]
    q95_increments = []
    max_increments = []
    heights = []
    for frame in late:
        heights.append(float(np.max(frame[2][:, 2] + frame[4])))
    for left, right in zip(late[:-1], late[1:]):
        displacement = np.linalg.norm(right[2] - left[2], axis=1) / 1e-3
        q95_increments.append(float(np.quantile(displacement, 0.95)))
        max_increments.append(float(displacement.max()))
    height_mean = float(np.mean(heights))
    packing = float(np.sum(4.0 * np.pi * radii**3 / 3.0) / (0.045 * 0.015 * height_mean))
    logs = "\n".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for pattern in ("*.log",)
        for path in case_dir.glob(pattern)
    )
    limits = config["acceptance"]
    data_path = case_dir / f"{run_id}.data"
    restart_path = case_dir / f"{run_id}.restart"
    expected_final_step = int(
        config.get(
            "target_steps",
            int(config.get("damping_steps", 0))
            + int(config.get("physical_relaxation_steps", 0)),
        )
    )
    dump_interval = int(config["dump_interval_steps"])
    data_nonempty = data_path.is_file() and data_path.stat().st_size > 0
    restart_nonempty = restart_path.is_file() and restart_path.stat().st_size > 0
    data_ids_match = False
    data_radii_match = False
    data_max_position_difference_m = float("inf")
    if data_nonempty:
        data_ids, data_xyz, data_radii = read_data_state(data_path)
        data_ids_match = np.array_equal(data_ids, frames[-1][1])
        data_radii_match = bool(np.allclose(data_radii, radii, rtol=0.0, atol=1.0e-12))
        if data_ids_match:
            data_max_position_difference_m = float(np.max(np.abs(data_xyz - final_xyz)))
    metrics = {
        "run_id": run_id,
        "final_step": final_step,
        "particle_count": len(ids0),
        "final_rms_speed_m_s": float(np.sqrt(np.mean(speeds**2))),
        "final_max_speed_m_s": float(speeds.max()),
        "final_q99_speed_m_s": float(np.quantile(speeds, 0.99)),
        "late_q95_incremental_displacement_over_dp": float(max(q95_increments)),
        "late_max_incremental_displacement_over_dp": float(max(max_increments)),
        "late_height_relative_range": float((max(heights) - min(heights)) / height_mean),
        "final_max_overlap_over_dp": overlap["max_overlap_over_dp"],
        "final_q99_overlap_over_dp": overlap["q99_overlap_over_dp"],
        "final_q95_overlap_over_dp": overlap["q95_overlap_over_dp"],
        "final_median_overlap_over_dp": overlap["median_overlap_over_dp"],
        "final_positive_overlap_contact_count": overlap["positive_overlap_contact_count"],
        "bulk_packing_fraction": packing,
        "fatal_signature": bool(FATAL_RE.search(logs)),
        "final_data_path": str(data_path.resolve()),
        "final_data_sha256": sha256(data_path) if data_path.is_file() else None,
        "final_restart_path": str(restart_path.resolve()),
        "final_restart_sha256": sha256(restart_path) if restart_path.is_file() else None,
        "terminal_six_frame_steps": [int(frame[0]) for frame in late],
        "data_dump_ids_match": data_ids_match,
        "data_dump_radii_match": data_radii_match,
        "data_dump_max_position_difference_m": data_max_position_difference_m,
        "data_dump_position_tolerance_m": DATA_DUMP_POSITION_TOLERANCE_M,
    }
    checks = {
        "target_step": final_step == expected_final_step,
        "terminal_frames_consecutive": terminal_steps_are_consecutive(
            [int(frame[0]) for frame in frames], expected_final_step, dump_interval
        ),
        "particle_count": len(ids0) == int(limits["particle_count"]),
        "rms_speed": metrics["final_rms_speed_m_s"] <= float(limits["maximum_final_rms_speed_m_s"]),
        "max_speed": metrics["final_max_speed_m_s"] <= float(limits["maximum_final_speed_m_s"]),
        "q95_incremental_displacement": metrics["late_q95_incremental_displacement_over_dp"] <= float(limits["maximum_late_q95_incremental_displacement_over_dp"]),
        "max_incremental_displacement": metrics["late_max_incremental_displacement_over_dp"] <= float(limits["maximum_late_max_incremental_displacement_over_dp"]),
        "height_stability": metrics["late_height_relative_range"] <= float(limits["maximum_late_height_relative_range"]),
        "overlap": metrics["final_max_overlap_over_dp"] <= float(limits["maximum_overlap_over_dp"]),
        "packing_fraction": float(limits["packing_fraction_min"]) <= packing <= float(limits["packing_fraction_max"]),
        "fatal_absent": not metrics["fatal_signature"],
        "restart_nonempty": restart_nonempty,
        "data_nonempty": data_nonempty,
        "data_matches_final_dump": data_ids_match
        and data_radii_match
        and data_max_position_difference_m <= DATA_DUMP_POSITION_TOLERANCE_M,
    }
    return {**metrics, "checks": checks, "passed": all(checks.values())}


def parse_args() -> argparse.Namespace:
    """Parse manifest, configuration, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Audit all three beds and write JSON/CSV evidence."""
    args = parse_args()
    manifest = pd.read_csv(args.manifest)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    records = [analyze_case(Path(row.case_dir), row.run_id, config) for row in manifest.itertuples(index=False)]
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    flat = pd.DataFrame([{k: v for k, v in record.items() if k != "checks"} for record in records])
    flat.to_csv(out / "bed_reequilibration_metrics.csv", index=False)
    audit = {"case_count": len(records), "passed_count": sum(bool(r["passed"]) for r in records), "all_three_beds_passed": len(records) == 3 and all(bool(r["passed"]) for r in records), "cases": records}
    (out / "bed_reequilibration_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0 if audit["all_three_beds_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
