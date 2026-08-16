#!/usr/bin/env python3
"""Audit Delaunay throat-accessibility convergence across face resolutions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


FORMAL_RATIOS = (0.0175, 0.0200, 0.0225, 0.0250, 0.0300)


def parse_result(value: str) -> tuple[int, Path]:
    """Parse one RESOLUTION=DIRECTORY argument."""
    if "=" not in value:
        raise ValueError(f"Expected RESOLUTION=DIRECTORY, got {value}")
    resolution, directory = value.split("=", 1)
    return int(resolution), Path(directory).resolve()


def load_result(resolution: int, directory: Path) -> tuple[dict, pd.DataFrame]:
    """Load and validate one Delaunay metrics/accessibility pair."""
    metrics = json.loads(
        (directory / "delaunay_pore_throat_metrics.json").read_text(encoding="utf-8")
    )
    access = pd.read_csv(directory / "delaunay_size_accessibility.csv")
    if int(metrics.get("face_resolution", -1)) != resolution:
        raise ValueError(f"Face-resolution mismatch in {directory}")
    required = {
        "df_over_dp",
        "bulk_face_passable_fraction",
        "inlet_accessible_bulk_volume_fraction",
        "inlet_to_outlet_connected",
    }
    if not required.issubset(access.columns):
        raise ValueError(f"Accessibility columns missing in {directory}")
    ratios = pd.to_numeric(access["df_over_dp"], errors="coerce").to_numpy(float)
    formal_mask = np.logical_or.reduce(
        [np.isclose(ratios, ratio, rtol=0.0, atol=1.0e-12) for ratio in FORMAL_RATIOS]
    )
    selected = access.loc[formal_mask].sort_values("df_over_dp")
    if len(selected) != len(FORMAL_RATIOS):
        raise ValueError(f"Formal size ratios incomplete in {directory}")
    values = selected[
        ["bulk_face_passable_fraction", "inlet_accessible_bulk_volume_fraction"]
    ].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(values).all() or not selected["inlet_to_outlet_connected"].astype(str).str.lower().eq("true").all():
        raise ValueError(f"Invalid accessibility values in {directory}")
    return metrics, selected


def analyze(results: dict[int, Path]) -> tuple[pd.DataFrame, dict[str, object]]:
    """Compare 10, 15 and 30 subdivisions using 30 as the reference."""
    if set(results) != {10, 15, 30}:
        raise ValueError("Delaunay convergence requires resolutions 10, 15 and 30")
    loaded = {resolution: load_result(resolution, path) for resolution, path in results.items()}
    reference_metrics, reference_access = loaded[30]
    rows = []
    for resolution in (10, 15, 30):
        metrics, access = loaded[resolution]
        merged = access.merge(
            reference_access,
            on="df_over_dp",
            suffixes=("", "_reference"),
            validate="one_to_one",
        )
        widest = float(metrics["widest_bulk_path_diameter_ratio"])
        widest_reference = float(reference_metrics["widest_bulk_path_diameter_ratio"])
        rows.append(
            {
                "face_resolution": resolution,
                "widest_path_diameter_ratio": widest,
                "relative_widest_path_error_vs_30": abs(widest - widest_reference) / abs(widest_reference),
                "max_abs_passable_fraction_error_vs_30": float(
                    np.max(np.abs(merged["bulk_face_passable_fraction"] - merged["bulk_face_passable_fraction_reference"]))
                ),
                "max_abs_accessible_volume_error_vs_30": float(
                    np.max(np.abs(merged["inlet_accessible_bulk_volume_fraction"] - merged["inlet_accessible_bulk_volume_fraction_reference"]))
                ),
                "all_formal_sizes_outlet_connected": bool(
                    access["inlet_to_outlet_connected"].astype(str).str.lower().eq("true").all()
                ),
            }
        )
    table = pd.DataFrame(rows)
    selected = table[table["face_resolution"] == 15].iloc[0]
    limits = {
        "maximum_relative_widest_path_error": 0.02,
        "maximum_absolute_passable_fraction_error": 0.005,
        "maximum_absolute_accessible_volume_error": 0.005,
    }
    passed = bool(
        selected["relative_widest_path_error_vs_30"] <= limits["maximum_relative_widest_path_error"]
        and selected["max_abs_passable_fraction_error_vs_30"] <= limits["maximum_absolute_passable_fraction_error"]
        and selected["max_abs_accessible_volume_error_vs_30"] <= limits["maximum_absolute_accessible_volume_error"]
        and table["all_formal_sizes_outlet_connected"].all()
    )
    audit = {
        "delaunay_resolution_convergence_passed": passed,
        "resolutions": [10, 15, 30],
        "reference_resolution": 30,
        "acceptance_resolution": 15,
        "predeclared_limits": limits,
        "resolution_15_metrics": table[table["face_resolution"] == 15].iloc[0].to_dict(),
    }
    return table, audit


def parse_args() -> argparse.Namespace:
    """Parse result directories and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", action="append", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    return parser.parse_args()


def main() -> int:
    """Write Delaunay convergence table and strict audit."""
    args = parse_args()
    results = dict(parse_result(value) for value in args.result)
    table, audit = analyze(results)
    out_csv = Path(args.out_csv).resolve()
    out_json = Path(args.out_json).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print(json.dumps(audit, indent=2))
    return 0 if audit["delaunay_resolution_convergence_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
