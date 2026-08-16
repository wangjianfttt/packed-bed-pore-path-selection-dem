#!/usr/bin/env python3
"""Audit the mass balance implied by the digitized Kikuchi profile."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def annular_area_weights(outer_radii: np.ndarray) -> np.ndarray:
    """Return normalized areas for concentric sites defined by outer radii."""
    radii = np.asarray(outer_radii, dtype=float)
    if radii.ndim != 1 or len(radii) == 0:
        raise ValueError("outer_radii must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(radii)) or np.any(radii <= 0.0):
        raise ValueError("outer_radii must contain finite positive values")
    if np.any(np.diff(radii) <= 0.0):
        raise ValueError("outer_radii must be strictly increasing")
    edges = np.concatenate(([0.0], radii))
    areas = np.pi * np.diff(edges**2)
    return areas / np.sum(areas)


def audit_profile(profile: pd.DataFrame, minimum_terminal_fraction: float = 0.95) -> dict[str, object]:
    """Integrate the Eq. (5) profile and assess the terminal-fraction rationale."""
    required = {
        "radius_mm",
        "experimental_collection_ratio",
        "digitization_tolerance_collection_ratio",
    }
    missing = sorted(required.difference(profile.columns))
    if missing:
        raise ValueError(f"Profile is missing columns: {missing}")
    if not 0.0 < minimum_terminal_fraction <= 1.0:
        raise ValueError("minimum_terminal_fraction must lie in (0, 1]")

    weights = annular_area_weights(profile["radius_mm"].to_numpy(dtype=float))
    ratio = profile["experimental_collection_ratio"].to_numpy(dtype=float)
    tolerance = profile["digitization_tolerance_collection_ratio"].to_numpy(dtype=float)
    if not np.all(np.isfinite(ratio)) or not np.all(np.isfinite(tolerance)):
        raise ValueError("Collection ratios and tolerances must be finite")
    if np.any(ratio < 0.0) or np.any(tolerance < 0.0):
        raise ValueError("Collection ratios and tolerances must be nonnegative")

    central = float(np.dot(weights, ratio))
    lower = float(np.dot(weights, np.maximum(ratio - tolerance, 0.0)))
    upper = float(np.dot(weights, ratio + tolerance))
    return {
        "schema_version": 1,
        "status": "passed" if central >= minimum_terminal_fraction else "failed",
        "source_equation": "Kikuchi et al. (2015), Eq. (5)",
        "annular_interpretation": (
            "digitized radius values are treated as concentric collection-site outer radii"
        ),
        "collection_site_count": int(len(profile)),
        "outer_radii_mm": profile["radius_mm"].astype(float).tolist(),
        "annular_area_weights": weights.tolist(),
        "integrated_collected_fraction_central": central,
        "integrated_collected_fraction_lower": lower,
        "integrated_collected_fraction_upper": upper,
        "minimum_terminal_fraction": minimum_terminal_fraction,
        "central_profile_supports_terminal_fraction": bool(
            central >= minimum_terminal_fraction
        ),
        "interpretation_scope": (
            "source-target normalization audit only; it does not assess DEM agreement "
            "and does not alter the predeclared benchmark acceptance criteria"
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse the digitized profile, threshold and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--minimum-terminal-fraction", type=float, default=0.95)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the traceable source-target mass-balance audit."""
    args = parse_args()
    profile_path = Path(args.profile).resolve()
    report = audit_profile(
        pd.read_csv(profile_path),
        minimum_terminal_fraction=args.minimum_terminal_fraction,
    )
    report["profile_path"] = str(profile_path)
    report["profile_sha256"] = file_sha256(profile_path)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
