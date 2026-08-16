#!/usr/bin/env python3
"""Assess time convergence of a collection-conditional radial profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


EDGES_M = np.asarray([0.0, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050])


def radial_shape(radii_m: np.ndarray) -> dict[str, object]:
    """Return a normalized radial mass vector and compact shape descriptors."""
    radii = np.asarray(radii_m, dtype=float)
    if radii.ndim != 1 or not np.isfinite(radii).all() or np.any(radii < 0.0):
        raise ValueError("Crossing radii must be a finite nonnegative vector")
    inside = radii <= EDGES_M[-1]
    counts, _ = np.histogram(radii[inside], bins=EDGES_M)
    if counts.sum() == 0:
        raise ValueError("No collected particles lie within the reported 50 mm radius")
    mass = counts.astype(float) / counts.sum()
    centers_m = 0.5 * (EDGES_M[:-1] + EDGES_M[1:])
    return {
        "mass": mass,
        "mean_radius_mm": float(np.sum(mass * centers_m) * 1000.0),
        "outside_50mm_fraction": float(np.mean(~inside)),
        "within_50mm_count": int(inside.sum()),
    }


def compare_radial_shapes(earlier_radii_m: np.ndarray, final_radii_m: np.ndarray) -> dict[str, float]:
    """Compare an earlier cumulative profile with the final cumulative profile."""
    earlier = radial_shape(earlier_radii_m)
    final = radial_shape(final_radii_m)
    earlier_mass = np.asarray(earlier.pop("mass"), dtype=float)
    final_mass = np.asarray(final.pop("mass"), dtype=float)
    centers_m = 0.5 * (EDGES_M[:-1] + EDGES_M[1:])
    return {
        "total_variation_distance": float(0.5 * np.abs(final_mass - earlier_mass).sum()),
        "wasserstein_distance_mm": float(
            np.sum(np.abs(np.cumsum(final_mass)[:-1] - np.cumsum(earlier_mass)[:-1]) * np.diff(centers_m))
            * 1000.0
        ),
        "mean_radius_change_mm": float(final["mean_radius_mm"] - earlier["mean_radius_mm"]),
        "outside_50mm_fraction_change": float(
            final["outside_50mm_fraction"] - earlier["outside_50mm_fraction"]
        ),
        "earlier_mean_radius_mm": float(earlier["mean_radius_mm"]),
        "final_mean_radius_mm": float(final["mean_radius_mm"]),
        "earlier_outside_50mm_fraction": float(earlier["outside_50mm_fraction"]),
        "final_outside_50mm_fraction": float(final["outside_50mm_fraction"]),
    }


def finite_or_none(value: float) -> float | None:
    """Return a finite float or a strict-JSON-compatible missing value."""
    return float(value) if np.isfinite(value) else None


def assess(events: pd.DataFrame, metrics: pd.DataFrame, config: dict, run_id: str) -> dict[str, object]:
    """Apply predeclared profile-stability and source-agreement bounds."""
    settings = config["profile_stability"]
    selected = events.loc[events["run_id"].astype(str).eq(run_id)].sort_values(
        ["crossing_step", "particle_id"]
    )
    metric_rows = metrics.loc[metrics["run_id"].astype(str).eq(run_id)]
    if len(metric_rows) != 1:
        raise ValueError(f"Expected one metric row for {run_id}, found {len(metric_rows)}")
    event_count = len(selected)
    minimum_events = int(settings["minimum_crossing_events"])
    fraction = float(settings["earlier_cumulative_fraction"])
    if not 0.5 <= fraction < 1.0:
        raise ValueError("earlier_cumulative_fraction must lie in [0.5, 1)")
    earlier_count = int(np.floor(fraction * event_count))
    enough_events = event_count >= minimum_events and earlier_count > 0
    drift: dict[str, float] | None = None
    if enough_events:
        radii = selected["crossing_radius_m"].to_numpy(dtype=float)
        drift = compare_radial_shapes(radii[:earlier_count], radii)
    bounds = {
        "total_variation_distance": float(settings["maximum_total_variation_distance"]),
        "wasserstein_distance_mm": float(settings["maximum_wasserstein_distance_mm"]),
        "absolute_mean_radius_change_mm": float(settings["maximum_mean_radius_change_mm"]),
        "absolute_outside_50mm_fraction_change": float(
            settings["maximum_outside_50mm_fraction_change"]
        ),
    }
    profile_stable = bool(
        enough_events
        and drift is not None
        and drift["total_variation_distance"] <= bounds["total_variation_distance"]
        and drift["wasserstein_distance_mm"] <= bounds["wasserstein_distance_mm"]
        and abs(drift["mean_radius_change_mm"]) <= bounds["absolute_mean_radius_change_mm"]
        and abs(drift["outside_50mm_fraction_change"])
        <= bounds["absolute_outside_50mm_fraction_change"]
    )
    metric = metric_rows.iloc[0]
    nrmse = float(metric["rmse_normalized_by_experimental_range"])
    correlation = float(metric["correlation"])
    source_agreement = bool(
        np.isfinite([nrmse, correlation]).all()
        and nrmse <= float(settings["maximum_experiment_nrmse"])
        and correlation >= float(settings["minimum_experiment_correlation"])
    )
    if not enough_events:
        action_reason = "fewer_than_minimum_crossing_events"
    elif not profile_stable:
        action_reason = "late_cumulative_radial_profile_not_stable"
    elif source_agreement:
        action_reason = "stable_profile_agrees_with_experimental_shape"
    else:
        action_reason = "stable_profile_disagrees_with_experimental_shape"
    if not profile_stable:
        action = "extend_dynamic_observation_only"
    elif source_agreement:
        action = "run_frozen_bed_sensitivity_without_profile_tuning"
    else:
        action = "stop_parameter_matrix_and_report_bounded_disagreement"
    return {
        "status": "complete",
        "scope": "collection-conditional radial-shape convergence; not absolute recovery validation",
        "run_id": run_id,
        "crossing_event_count": event_count,
        "minimum_crossing_events": minimum_events,
        "enough_crossing_events": enough_events,
        "earlier_cumulative_fraction": fraction,
        "earlier_crossing_event_count": earlier_count,
        "profile_drift": drift,
        "stability_bounds": bounds,
        "profile_stability_passed": profile_stable,
        "experiment_shape_nrmse": finite_or_none(nrmse),
        "experiment_shape_correlation": finite_or_none(correlation),
        "experiment_shape_agreement_passed": source_agreement,
        "recommended_next_action": action,
        "recommended_next_action_reason": action_reason,
        "profile_based_parameter_tuning_allowed": False,
    }


def parse_args() -> argparse.Namespace:
    """Parse evidence and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Read evidence, apply the declared bounds and write strict JSON."""
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    result = assess(
        pd.read_csv(args.events), pd.read_csv(args.metrics), config, str(args.run_id)
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(out)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
