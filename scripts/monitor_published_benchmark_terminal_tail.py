#!/usr/bin/env python3
"""Audit the live low-mobility tail of a published-benchmark scout."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_analyzer(path: Path):
    """Load the published-benchmark analyzer module."""
    spec = importlib.util.spec_from_file_location("benchmark_analysis", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_state(path: Path) -> tuple[int, np.ndarray, np.ndarray]:
    """Read timestep, vertical coordinates and speed from one fine dump."""
    timestep: int | None = None
    columns: list[str] | None = None
    rows: list[list[str]] = []
    with path.open("r", encoding="utf-8") as handle:
        iterator = iter(handle)
        for line in iterator:
            if line.startswith("ITEM: TIMESTEP"):
                timestep = int(next(iterator).strip())
            elif line.startswith("ITEM: ATOMS"):
                columns = line.split()[2:]
                rows = [entry.split() for entry in iterator if entry.strip()]
                break
    required = {"id", "z", "vx", "vy", "vz"}
    if timestep is None or columns is None or required.difference(columns):
        raise ValueError(f"Dump lacks the required state columns: {path}")
    index = {name: columns.index(name) for name in required}
    ids = np.asarray([int(float(row[index["id"]])) for row in rows], dtype=int)
    z = np.asarray([float(row[index["z"]]) for row in rows], dtype=float)
    velocity = np.asarray(
        [[float(row[index[name]]) for name in ("vx", "vy", "vz")] for row in rows],
        dtype=float,
    )
    if len(np.unique(ids)) != len(ids) or not np.isfinite(velocity).all():
        raise ValueError("Dump contains duplicate IDs or non-finite velocities")
    return timestep, z, np.linalg.norm(velocity, axis=1)


def summarize_tail(
    z_m: np.ndarray,
    speed_m_s: np.ndarray,
    crossed_particles: int,
    intended_particles: int,
    counting_plane_m: float = 0.0,
) -> dict[str, object]:
    """Summarize the not-yet-crossed population without claiming arrest."""
    z = np.asarray(z_m, dtype=float)
    speed = np.asarray(speed_m_s, dtype=float)
    if z.shape != speed.shape or z.ndim != 1:
        raise ValueError("z_m and speed_m_s must be equal-length vectors")
    if crossed_particles < 0 or intended_particles <= 0:
        raise ValueError("Particle counts must be physically valid")
    not_crossed = z >= counting_plane_m
    remaining_speed = speed[not_crossed]
    remaining_z = z[not_crossed]
    unresolved = intended_particles - crossed_particles - int(np.sum(not_crossed))
    if unresolved != 0:
        raise ValueError(
            "First-passage and latest-state particle accounting does not close: "
            f"unresolved={unresolved}"
        )
    quantiles = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
    return {
        "intended_particles": intended_particles,
        "crossed_particles": crossed_particles,
        "not_yet_crossed_particles": int(np.sum(not_crossed)),
        "crossed_but_still_in_dump": int(np.sum(~not_crossed)),
        "particle_accounting_unresolved": unresolved,
        "not_yet_crossed_speed_quantiles_m_s": {
            str(q): float(np.quantile(remaining_speed, q)) for q in quantiles
        },
        "not_yet_crossed_z_quantiles_m": {
            str(q): float(np.quantile(remaining_z, q)) for q in quantiles
        },
        "not_yet_crossed_fraction_speed_below_1e_5_m_s": float(
            np.mean(remaining_speed < 1.0e-5)
        ),
        "not_yet_crossed_fraction_speed_below_1e_4_m_s": float(
            np.mean(remaining_speed < 1.0e-4)
        ),
    }


def summarize_terminal_state(
    crossing_steps: np.ndarray,
    final_step: int,
    intended_particles: int,
    timestep_s: float,
    recent_window_s: float = 0.1,
    minimum_collection_fraction: float = 0.95,
    maximum_recent_fraction: float = 0.005,
) -> dict[str, object]:
    """Evaluate the declared collection and recent-arrival conditions read-only."""
    steps = np.asarray(crossing_steps, dtype=float)
    if intended_particles <= 0 or final_step < 0 or timestep_s <= 0.0:
        raise ValueError("Terminal-state inputs must be physically valid")
    if recent_window_s <= 0.0 or not np.isfinite(steps).all():
        raise ValueError("Crossing steps and the recent window must be finite")
    recent_cutoff = final_step - recent_window_s / timestep_s
    recent_count = int(np.sum((steps > recent_cutoff) & (steps <= final_step)))
    collection_fraction = len(steps) / intended_particles
    recent_fraction = recent_count / intended_particles
    return {
        "collection_fraction": collection_fraction,
        "minimum_collection_fraction": minimum_collection_fraction,
        "recent_window_s": recent_window_s,
        "recent_crossing_count": recent_count,
        "recent_crossing_fraction": recent_fraction,
        "maximum_recent_crossing_fraction": maximum_recent_fraction,
        "terminal_conditions_met": bool(
            collection_fraction >= minimum_collection_fraction
            and recent_fraction <= maximum_recent_fraction
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse live case, analyzer, intended count and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--analyzer", required=True)
    parser.add_argument("--intended", type=int, default=3000)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write a hash-bound monitoring-only terminal-tail report."""
    args = parse_args()
    case_dir = Path(args.case_dir).resolve()
    analyzer = load_analyzer(Path(args.analyzer).resolve())
    events, maximum_observed, _ = analyzer.first_crossing_events(case_dir)
    conservation = analyzer.audit_transport_log_conservation(case_dir)
    inserted = analyzer.realized_supplied_count(conservation, maximum_observed)
    if inserted != args.intended or conservation["insertion_final_count"] != args.intended:
        raise RuntimeError("Terminal-tail audit requires complete source insertion")
    latest = analyzer.unique_fine_dump_paths(case_dir)[-1]
    timestep, z, speed = read_state(latest)
    report = {
        "schema_version": 1,
        "status": "monitoring_only",
        "formal_benchmark_eligible": False,
        "run_id": case_dir.name,
        "latest_dump_path": str(latest),
        "latest_dump_sha256": sha256(latest),
        "latest_dump_timestep": timestep,
        "interpretation_scope": (
            "dump-sampled low speed does not establish permanent retention; "
            "the predeclared terminal collection and recent-flux criteria remain unchanged"
        ),
        "terminal_state_monitor": summarize_terminal_state(
            (
                np.asarray([], dtype=float)
                if events.empty
                else events["crossing_step"].to_numpy(dtype=float)
            ),
            timestep,
            args.intended,
            analyzer.BENCHMARK_DT_S,
        ),
        **summarize_tail(z, speed, len(events), args.intended),
    }
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
