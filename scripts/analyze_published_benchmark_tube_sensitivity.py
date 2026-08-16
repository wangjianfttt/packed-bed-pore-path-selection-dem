#!/usr/bin/env python3
"""Compare source-exit kinematics with and without a finite tube wall."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_published_dispersion_benchmark import unique_fine_dump_paths


def read_state(path: Path) -> tuple[int, np.ndarray, np.ndarray]:
    """Read timestep, particle IDs and position/velocity state from one dump."""

    step: int | None = None
    columns: list[str] | None = None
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
    required = ("id", "x", "y", "z", "vx", "vy", "vz")
    if step is None or columns is None or set(required).difference(columns):
        raise ValueError(f"Incomplete source-flight dump: {path}")
    index = {name: columns.index(name) for name in required}
    ids = np.asarray([int(float(row[index["id"]])) for row in rows], dtype=np.int64)
    state = np.asarray(
        [[float(row[index[name]]) for name in required[1:]] for row in rows],
        dtype=float,
    )
    if len(np.unique(ids)) != len(ids) or not np.isfinite(state).all():
        raise ValueError(f"Invalid source-flight particle state: {path}")
    return step, ids, state


def first_downward_crossings(case_dir: Path, plane_z_m: float) -> pd.DataFrame:
    """Interpolate each particle's first downward crossing of a horizontal plane."""

    previous: dict[int, tuple[int, np.ndarray]] = {}
    events: dict[int, dict[str, object]] = {}
    for path in unique_fine_dump_paths(case_dir):
        step, ids, states = read_state(path)
        for particle_id_raw, current in zip(ids, states):
            particle_id = int(particle_id_raw)
            if particle_id in events:
                continue
            prior_record = previous.get(particle_id)
            if current[2] <= plane_z_m:
                if (
                    prior_record is not None
                    and prior_record[1][2] > plane_z_m
                    and prior_record[1][2] != current[2]
                ):
                    prior_step, prior = prior_record
                    fraction = (prior[2] - plane_z_m) / (prior[2] - current[2])
                    crossing = prior + fraction * (current - prior)
                    crossing_step = prior_step + fraction * (step - prior_step)
                    interpolated = True
                else:
                    crossing = current
                    crossing_step = float(step)
                    interpolated = False
                events[particle_id] = {
                    "particle_id": particle_id,
                    "crossing_step": float(crossing_step),
                    "crossing_radius_m": float(np.hypot(crossing[0], crossing[1])),
                    "crossing_vx_m_s": float(crossing[3]),
                    "crossing_vy_m_s": float(crossing[4]),
                    "crossing_vz_m_s": float(crossing[5]),
                    "crossing_radial_speed_m_s": float(np.hypot(crossing[3], crossing[4])),
                    "interpolated": interpolated,
                }
            previous[particle_id] = (step, current)
    columns = [
        "particle_id",
        "crossing_step",
        "crossing_radius_m",
        "crossing_vx_m_s",
        "crossing_vy_m_s",
        "crossing_vz_m_s",
        "crossing_radial_speed_m_s",
        "interpolated",
    ]
    return pd.DataFrame(events.values(), columns=columns).sort_values(
        ["crossing_step", "particle_id"], ignore_index=True
    )


def quantile_wasserstein(first: np.ndarray, second: np.ndarray) -> float:
    """Approximate the one-dimensional Wasserstein distance on a dense quantile grid."""

    if len(first) == 0 or len(second) == 0:
        return float("nan")
    probabilities = np.linspace(0.0, 1.0, 2001)
    return float(
        np.trapz(
            np.abs(np.quantile(first, probabilities) - np.quantile(second, probabilities)),
            probabilities,
        )
    )


def compare_cases(
    no_wall_dir: Path,
    tube_wall_dir: Path,
    *,
    plane_z_m: float,
    expected_particles: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Return source-exit distribution differences for the matched pair."""

    if expected_particles <= 0:
        raise ValueError("expected_particles must be positive")
    events_by_mode = {
        "no_tube_wall": first_downward_crossings(no_wall_dir, plane_z_m),
        "finite_tube_wall": first_downward_crossings(tube_wall_dir, plane_z_m),
    }
    summaries: list[dict[str, object]] = []
    for mode, frame in events_by_mode.items():
        if frame.empty:
            raise ValueError(f"No source-exit crossings for {mode}")
        summaries.append(
            {
                "mode": mode,
                "crossed_count": int(len(frame)),
                "crossed_fraction": float(len(frame) / expected_particles),
                "mean_radius_m": float(frame["crossing_radius_m"].mean()),
                "q95_radius_m": float(frame["crossing_radius_m"].quantile(0.95)),
                "maximum_radius_m": float(frame["crossing_radius_m"].max()),
                "mean_radial_speed_m_s": float(frame["crossing_radial_speed_m_s"].mean()),
                "q95_radial_speed_m_s": float(frame["crossing_radial_speed_m_s"].quantile(0.95)),
                "mean_downward_speed_m_s": float(-frame["crossing_vz_m_s"].mean()),
                "interpolated_fraction": float(frame["interpolated"].mean()),
            }
        )
    summary = pd.DataFrame(summaries).set_index("mode")
    no_wall = events_by_mode["no_tube_wall"]
    tube = events_by_mode["finite_tube_wall"]
    report = {
        "status": "complete",
        "source_exit_plane_m": float(plane_z_m),
        "expected_particles_per_case": int(expected_particles),
        "case_summaries": summaries,
        "tube_minus_no_wall_mean_radius_m": float(
            summary.loc["finite_tube_wall", "mean_radius_m"]
            - summary.loc["no_tube_wall", "mean_radius_m"]
        ),
        "tube_minus_no_wall_q95_radius_m": float(
            summary.loc["finite_tube_wall", "q95_radius_m"]
            - summary.loc["no_tube_wall", "q95_radius_m"]
        ),
        "radius_wasserstein_distance_m": quantile_wasserstein(
            no_wall["crossing_radius_m"].to_numpy(),
            tube["crossing_radius_m"].to_numpy(),
        ),
        "radial_speed_wasserstein_distance_m_s": quantile_wasserstein(
            no_wall["crossing_radial_speed_m_s"].to_numpy(),
            tube["crossing_radial_speed_m_s"].to_numpy(),
        ),
        "interpretation_scope": (
            "The matched pair bounds source-exit kinematics only. It does not "
            "replace the full packed-bed radial collection comparison."
        ),
    }
    joined = pd.concat(
        [frame.assign(mode=mode) for mode, frame in events_by_mode.items()],
        ignore_index=True,
    )
    return report, joined


def parse_args() -> argparse.Namespace:
    """Parse matched source-flight analysis inputs."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-wall-dir", required=True)
    parser.add_argument("--tube-wall-dir", required=True)
    parser.add_argument("--plane-z", type=float, required=True)
    parser.add_argument("--expected-particles", type=int, required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", required=True)
    return parser.parse_args()


def main() -> int:
    """Write source-flight comparison metrics and crossing events."""

    args = parse_args()
    report, events = compare_cases(
        Path(args.no_wall_dir),
        Path(args.tube_wall_dir),
        plane_z_m=args.plane_z,
        expected_particles=args.expected_particles,
    )
    out_json = Path(args.out_json)
    out_csv = Path(args.out_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    events.to_csv(out_csv, index=False)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
