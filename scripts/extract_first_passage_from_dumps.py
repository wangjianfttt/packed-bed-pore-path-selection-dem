#!/usr/bin/env python3
"""Reconstruct interval-censored outlet first passage from saved type-2 dumps."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_open_outlet_transport import read_type2_frame, sorted_dump_paths


def parse_args() -> argparse.Namespace:
    """Parse the dump directory, outlet plane, time step, and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-dir", required=True)
    parser.add_argument("--outlet", type=float, default=0.045)
    parser.add_argument("--dt", type=float, default=5.0e-10)
    parser.add_argument("--max-step", type=int, default=None)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def extract_first_passage(
    dump_dir: Path,
    outlet_m: float = 0.045,
    dt_s: float = 5.0e-10,
    max_step: int | None = None,
) -> pd.DataFrame:
    """Return one interval-censored first-passage row per observed particle.

    A particle present at or beyond ``outlet_m`` is counted at that saved
    frame. A particle that disappears between consecutive frames is also
    treated as an outlet passage. This latter interpretation is valid only
    for cases whose input independently establishes x-high as the sole removal
    boundary.
    """
    if outlet_m <= 0.0 or dt_s <= 0.0:
        raise ValueError("outlet_m and dt_s must be positive")
    paths = sorted_dump_paths(dump_dir)
    if max_step is not None:
        paths = [path for path in paths if read_type2_frame(path).timestep <= max_step]
    if not paths:
        raise ValueError(f"No eligible type-2 dumps found in {dump_dir}")

    first_seen: dict[int, int] = {}
    first_seen_lower: dict[int, int] = {}
    first_crossing: dict[int, int] = {}
    first_crossing_lower: dict[int, int] = {}
    last_seen: dict[int, int] = {}
    last_below: dict[int, int] = {}
    first_seen_beyond: set[int] = set()
    inferred_from_removal: set[int] = set()
    previous_ids: set[int] = set()
    previous_step: int | None = None
    final_step: int | None = None

    for path in paths:
        frame = read_type2_frame(path)
        final_step = frame.timestep
        current_ids = {int(value) for value in frame.ids}
        for particle_id in previous_ids.difference(current_ids):
            if particle_id not in first_crossing:
                first_crossing[particle_id] = frame.timestep
                first_crossing_lower[particle_id] = last_seen[particle_id]
                inferred_from_removal.add(particle_id)

        for index, raw_id in enumerate(frame.ids):
            particle_id = int(raw_id)
            if particle_id not in first_seen:
                first_seen[particle_id] = frame.timestep
                first_seen_lower[particle_id] = (
                    frame.timestep if previous_step is None else previous_step
                )
                if frame.x[index] >= outlet_m:
                    first_seen_beyond.add(particle_id)
            if frame.x[index] < outlet_m:
                last_below[particle_id] = frame.timestep
            elif particle_id not in first_crossing:
                first_crossing[particle_id] = frame.timestep
                first_crossing_lower[particle_id] = last_below.get(
                    particle_id, first_seen[particle_id]
                )
            last_seen[particle_id] = frame.timestep

        previous_ids = current_ids
        previous_step = frame.timestep

    assert final_step is not None
    rows: list[dict[str, object]] = []
    for particle_id, observed_step in sorted(first_seen.items()):
        crossing_step = first_crossing.get(particle_id)
        lower_step = first_crossing_lower.get(particle_id)
        rows.append(
            {
                "particle_id": particle_id,
                "first_observed_step": observed_step,
                "first_observation_interval_lower_step": first_seen_lower[particle_id],
                "first_observation_lag_upper_bound_s": (
                    observed_step - first_seen_lower[particle_id]
                )
                * dt_s,
                "particle_age_origin_definition": "first_saved_state",
                "first_observed_time_s": observed_step * dt_s,
                "crossed_outlet": crossing_step is not None,
                "first_observed_beyond_outlet": particle_id in first_seen_beyond,
                "crossing_inferred_from_xhigh_removal": (
                    particle_id in inferred_from_removal
                ),
                "first_crossing_step": (
                    np.nan if crossing_step is None else crossing_step
                ),
                "first_crossing_time_s": (
                    np.nan if crossing_step is None else crossing_step * dt_s
                ),
                "first_crossing_interval_lower_step": (
                    np.nan if lower_step is None else lower_step
                ),
                "first_crossing_interval_lower_time_s": (
                    np.nan if lower_step is None else lower_step * dt_s
                ),
                "first_crossing_observation_interval_s": (
                    np.nan
                    if crossing_step is None or lower_step is None
                    else (crossing_step - lower_step) * dt_s
                ),
                "residence_lower_endpoint_s": (
                    (final_step - observed_step) * dt_s
                    if crossing_step is None
                    else (int(lower_step) - observed_step) * dt_s
                ),
                "residence_or_censor_time_s": (
                    (final_step - observed_step) * dt_s
                    if crossing_step is None
                    else (crossing_step - observed_step) * dt_s
                ),
                "censor_step": final_step,
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    """Extract and save the first-passage table."""
    args = parse_args()
    frame = extract_first_passage(
        Path(args.dump_dir).resolve(),
        outlet_m=args.outlet,
        dt_s=args.dt,
        max_step=args.max_step,
    )
    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(
        f"particles={len(frame)} crossings={int(frame['crossed_outlet'].sum())} "
        f"censor_step={int(frame['censor_step'].iloc[0])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
