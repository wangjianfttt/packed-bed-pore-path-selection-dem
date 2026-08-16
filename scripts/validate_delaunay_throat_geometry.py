#!/usr/bin/env python3
"""Compare sampled Delaunay face clearance with an exact three-sphere throat."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_delaunay_pore_throats import estimate_throat_radii  # noqa: E402


def equilateral_centres(diameter_m: float) -> np.ndarray:
    """Return centres of three mutually touching spheres in one plane."""
    if diameter_m <= 0.0:
        raise ValueError("diameter_m must be positive")
    return np.asarray(
        [
            [0.0, 0.0, 0.0],
            [diameter_m, 0.0, 0.0],
            [0.5 * diameter_m, np.sqrt(3.0) * diameter_m / 2.0, 0.0],
        ],
        dtype=float,
    )


def evaluate_resolutions(
    resolutions: list[int],
    diameter_m: float = 1.0e-3,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Evaluate sampled throat radius and relative error at each resolution."""
    if not resolutions or any(value < 1 for value in resolutions):
        raise ValueError("resolutions must contain positive integers")
    centres = equilateral_centres(diameter_m)
    face = np.asarray([[0, 1, 2]], dtype=int)
    exact_radius_m = diameter_m * (1.0 / np.sqrt(3.0) - 0.5)
    rows = []
    for resolution in sorted(set(resolutions)):
        sampled = float(
            estimate_throat_radii(
                centres,
                face,
                resolution=resolution,
                bed_radius_m=diameter_m / 2.0,
            )[0]
        )
        rows.append(
            {
                "face_resolution": resolution,
                "exact_throat_radius_m": exact_radius_m,
                "sampled_throat_radius_m": sampled,
                "exact_throat_radius_over_dp": exact_radius_m / diameter_m,
                "sampled_throat_radius_over_dp": sampled / diameter_m,
                "relative_error": abs(sampled - exact_radius_m) / exact_radius_m,
                "barycentre_sampled_exactly": resolution % 3 == 0,
            }
        )
    table = pd.DataFrame(rows)
    selected = table[table["face_resolution"].isin([15, 30])]
    if len(selected) != 2:
        raise ValueError("resolutions 15 and 30 are required for the reported check")
    maximum_selected_error = float(selected["relative_error"].max())
    summary = {
        "geometry": "three mutually touching equal spheres on an equilateral face",
        "diameter_m": diameter_m,
        "exact_throat_radius_m": exact_radius_m,
        "exact_throat_radius_over_dp": exact_radius_m / diameter_m,
        "reported_resolutions": [15, 30],
        "maximum_relative_error_at_reported_resolutions": maximum_selected_error,
        "analytic_geometry_check_passed": maximum_selected_error <= 1.0e-10,
        "interpretation": (
            "Resolutions divisible by three sample the equilateral-face barycentre; "
            "the separate random-bed convergence study bounds aggregate sensitivity."
        ),
    }
    return table, summary


def parse_args() -> argparse.Namespace:
    """Parse geometric dimensions, resolutions and output files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diameter", type=float, default=1.0e-3)
    parser.add_argument("--resolution", type=int, action="append", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the analytic comparison table and summary."""
    args = parse_args()
    table, summary = evaluate_resolutions(args.resolution, args.diameter)
    out_csv = Path(args.out_csv).resolve()
    out_json = Path(args.out_json).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print(json.dumps(summary, indent=2))
    return 0 if summary["analytic_geometry_check_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
