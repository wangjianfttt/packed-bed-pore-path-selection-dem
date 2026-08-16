#!/usr/bin/env python3
"""Bound what Kikuchi Eq. (5) can identify from the published profile."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    """Parse the source-semantics configuration and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one local source file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def annular_area_weights(outer_radii: np.ndarray) -> np.ndarray:
    """Return concentric-annulus area fractions from outer radii."""
    radii = np.asarray(outer_radii, dtype=float)
    if radii.ndim != 1 or radii.size == 0 or np.any(radii <= 0.0):
        raise ValueError("Outer radii must be a positive one-dimensional array")
    if np.any(np.diff(radii) <= 0.0):
        raise ValueError("Outer radii must be strictly increasing")
    squared = radii**2
    return np.diff(np.r_[0.0, squared]) / squared[-1]


def integrated_profile(
    frame: pd.DataFrame, radius_column: str, value_column: str
) -> float:
    """Return the annular-area integral of one published ratio profile."""
    required = {radius_column, value_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Profile lacks columns: {sorted(missing)}")
    weights = annular_area_weights(frame[radius_column].to_numpy(dtype=float))
    values = frame[value_column].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Profile values must be finite")
    return float(np.dot(weights, values))


def build_audit(config: dict[str, object], root: Path) -> dict[str, object]:
    """Return a conservative identifiability statement for Eq. (5)."""
    source = config["source"]
    profiles = config["profiles"]
    pdf = root / str(source["pdf"])
    if sha256(pdf) != str(source["pdf_sha256"]):
        raise ValueError("Kikuchi source PDF hash does not match the declared copy")
    experiment_path = root / str(profiles["experiment"])
    calculation_path = root / str(profiles["published_dem"])
    experiment = pd.read_csv(experiment_path)
    calculation = pd.read_csv(calculation_path)
    radius = str(profiles["radius_column"])
    tolerance = str(profiles["tolerance_column"])
    experiment_integral = integrated_profile(
        experiment, radius, str(profiles["experiment_value_column"])
    )
    calculation_integral = integrated_profile(
        calculation, radius, str(profiles["published_dem_value_column"])
    )
    experiment_tolerance = integrated_profile(experiment, radius, tolerance)
    calculation_tolerance = integrated_profile(calculation, radius, tolerance)
    terminal_reported = bool(source["terminal_collection_fraction_reported"])
    observation_reported = bool(source["post_feed_observation_time_reported"])
    identifiable = terminal_reported and observation_reported
    return {
        "status": "source_normalization_semantics_bounded",
        "doi": str(source["doi"]),
        "equation": int(source["equation"]),
        "reported_denominator_phrase": str(source["reported_denominator_phrase"]),
        "experimental_profile_area_integral": experiment_integral,
        "experimental_profile_area_integral_digitization_range": [
            experiment_integral - experiment_tolerance,
            experiment_integral + experiment_tolerance,
        ],
        "published_dem_profile_area_integral": calculation_integral,
        "published_dem_profile_area_integral_digitization_range": [
            calculation_integral - calculation_tolerance,
            calculation_integral + calculation_tolerance,
        ],
        "terminal_collection_fraction_reported": terminal_reported,
        "post_feed_observation_time_reported": observation_reported,
        "terminal_collection_fraction_identifiable_from_source": identifiable,
        "mathematical_alternatives": {
            "total_collected_denominator": (
                "The area integral is unity by definition apart from digitization."
            ),
            "total_supplied_denominator": (
                "The area integral equals the fraction recovered on the reported collection sites."
            ),
        },
        "required_interpretation": (
            "Because the source does not identify the denominator as supplied mass and "
            "does not report terminal recovery or observation time, Eq. (5) cannot be "
            "used to infer a 95% breakthrough fraction. The published curve supports a "
            "comparison of radial dispersion conditional on collection. Present-run "
            "crossing and retained fractions must be reported separately and cannot be "
            "externally validated from this figure."
        ),
        "source_files": {
            "pdf": str(pdf.resolve()),
            "pdf_sha256": sha256(pdf),
            "experiment_profile": str(experiment_path.resolve()),
            "experiment_profile_sha256": sha256(experiment_path),
            "published_dem_profile": str(calculation_path.resolve()),
            "published_dem_profile_sha256": sha256(calculation_path),
        },
    }


def main() -> int:
    """Write strict JSON describing the source normalization boundary."""
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = config_path.parents[1]
    result = build_audit(config, root)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

