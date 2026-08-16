#!/usr/bin/env python3
"""Summarize terminal entry, return, and shallow-retention mechanisms."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "particle_id",
    "entered_bed",
    "returned_upstream_after_entry",
    "crossed_outlet",
    "final_state",
    "maximum_x_m",
    "common_age_proximity_fraction",
    "common_age_overlap_fraction",
    "common_age_minimum_clearance_over_df",
    "sampled_inbed_backtracking_fraction",
    "sampled_inbed_transverse_to_axial_path",
}


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one input file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_terminal_retention(table: pd.DataFrame) -> dict[str, object]:
    """Return particle-count and trajectory diagnostics for a terminal case.

    The input contains one row per supplied fine particle. ``entered_bed`` and
    the return flag describe events over the saved trajectory, whereas
    ``final_state`` describes only the prescribed endpoint.
    """
    missing = sorted(REQUIRED_COLUMNS.difference(table.columns))
    if missing:
        raise ValueError(f"particle table is missing columns: {', '.join(missing)}")
    if table.empty:
        raise ValueError("particle table must not be empty")
    if table["particle_id"].duplicated().any():
        raise ValueError("particle_id values must be unique")

    entered = table[table["entered_bed"].astype(bool)].copy()
    if entered.empty:
        raise ValueError("at least one fine particle must have entered the bed")
    returned = entered[entered["returned_upstream_after_entry"].astype(bool)]
    final_in_bed = entered[entered["final_state"] == "in_bed"]
    final_upstream = entered[entered["final_state"] == "upstream"]
    returned_then_in_bed = returned[returned["final_state"] == "in_bed"]
    supplied_count = int(len(table))
    entered_count = int(len(entered))
    penetration_mm = pd.to_numeric(entered["maximum_x_m"], errors="raise") * 1000.0

    def finite_median(column: str) -> float:
        """Return the median of finite values in one entered-particle column."""
        values = pd.to_numeric(entered[column], errors="raise").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if not len(values):
            raise ValueError(f"no finite values found for {column}")
        return float(np.median(values))

    if int(table["crossed_outlet"].astype(bool).sum()) != 0:
        raise ValueError("this terminal retention summary requires zero outlet crossings")
    if entered_count != len(final_in_bed) + len(final_upstream):
        raise ValueError("entered-particle terminal states are not fully reconciled")

    return {
        "status": "terminal_completed_case",
        "interpretation_scope": (
            "One completed prescribed-window trajectory in one packed-bed realization; "
            "saved-frame proximity is a lower-bound exposure diagnostic, not contact duration."
        ),
        "supplied_count": supplied_count,
        "never_entered_count": int(supplied_count - entered_count),
        "entered_count": entered_count,
        "entered_fraction": float(entered_count / supplied_count),
        "final_in_bed_count": int(len(final_in_bed)),
        "final_in_bed_fraction_of_supplied": float(len(final_in_bed) / supplied_count),
        "final_in_bed_fraction_of_entered": float(len(final_in_bed) / entered_count),
        "final_upstream_after_entry_count": int(len(final_upstream)),
        "final_upstream_fraction_of_entered": float(len(final_upstream) / entered_count),
        "ever_returned_upstream_count": int(len(returned)),
        "ever_returned_upstream_fraction_of_entered": float(len(returned) / entered_count),
        "returned_then_final_in_bed_count": int(len(returned_then_in_bed)),
        "returned_then_final_in_bed_fraction_of_returned": float(
            len(returned_then_in_bed) / len(returned)
        ),
        "crossed_outlet_count": 0,
        "median_maximum_penetration_mm": float(penetration_mm.median()),
        "p90_maximum_penetration_mm": float(penetration_mm.quantile(0.90)),
        "maximum_penetration_mm": float(penetration_mm.max()),
        "median_common_age_proximity_fraction": finite_median(
            "common_age_proximity_fraction"
        ),
        "median_common_age_overlap_fraction": finite_median(
            "common_age_overlap_fraction"
        ),
        "median_common_age_minimum_clearance_over_df": finite_median(
            "common_age_minimum_clearance_over_df"
        ),
        "median_sampled_inbed_backtracking_fraction": finite_median(
            "sampled_inbed_backtracking_fraction"
        ),
        "median_sampled_transverse_to_axial_path": finite_median(
            "sampled_inbed_transverse_to_axial_path"
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    """Read a particle table and write a provenance-bearing JSON summary."""
    args = parse_args()
    particles_path = args.particles.resolve()
    if not particles_path.is_file():
        raise FileNotFoundError(f"particle table not found: {particles_path}")
    summary = summarize_terminal_retention(pd.read_csv(particles_path))
    summary["source_particles_csv"] = str(particles_path)
    summary["source_particles_sha256"] = file_sha256(particles_path)
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
