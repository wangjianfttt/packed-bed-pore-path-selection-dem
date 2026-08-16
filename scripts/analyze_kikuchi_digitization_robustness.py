#!/usr/bin/env python3
"""Bound Kikuchi-profile NRMSE under the declared digitization tolerances."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_RUN_ID = "kikuchi2015_disp_b401_n6000_e0p5_cv1p0_dynamicbed"
ACCEPTANCE_LIMIT = 0.20


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(
    experiment_path: Path,
    profile_path: Path,
    metrics_path: Path,
    run_id: str = EXPECTED_RUN_ID,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Return a rigorous, deliberately conservative NRMSE lower bound."""

    experiment = pd.read_csv(experiment_path)
    profiles = pd.read_csv(profile_path)
    metrics = pd.read_csv(metrics_path)
    required_experiment = {
        "radius_mm",
        "experimental_collection_ratio",
        "digitization_tolerance_collection_ratio",
    }
    required_profile = {"run_id", "radius_mm", "collection_ratio"}
    if not required_experiment.issubset(experiment):
        raise ValueError("Experimental digitization table is incomplete")
    if not required_profile.issubset(profiles):
        raise ValueError("Radial-profile table is incomplete")

    selected_profile = profiles[profiles["run_id"] == run_id].copy()
    selected_metric = metrics[metrics["run_id"] == run_id]
    if len(selected_metric) != 1 or len(selected_profile) != len(experiment):
        raise ValueError("Exactly one complete selected benchmark run is required")
    joined = experiment.merge(
        selected_profile[["radius_mm", "collection_ratio"]],
        on="radius_mm",
        how="inner",
        validate="one_to_one",
    ).sort_values("radius_mm")
    if len(joined) != len(experiment):
        raise ValueError("Experimental and DEM radii do not match exactly")

    observed = joined["experimental_collection_ratio"].to_numpy(dtype=float)
    tolerance = joined[
        "digitization_tolerance_collection_ratio"
    ].to_numpy(dtype=float)
    predicted = joined["collection_ratio"].to_numpy(dtype=float)
    if (
        not np.isfinite(observed).all()
        or not np.isfinite(tolerance).all()
        or not np.isfinite(predicted).all()
        or (tolerance <= 0.0).any()
    ):
        raise ValueError("Digitization inputs must be finite with positive tolerances")

    lower = observed - tolerance
    upper = observed + tolerance
    minimum_absolute_error = np.maximum(
        np.maximum(lower - predicted, predicted - upper),
        0.0,
    )
    centre_rmse = float(np.sqrt(np.mean((predicted - observed) ** 2)))
    centre_range = float(observed.max() - observed.min())
    minimum_rmse = float(np.sqrt(np.mean(minimum_absolute_error**2)))
    maximum_possible_range = float(upper.max() - lower.min())
    conservative_nrmse_lower = minimum_rmse / maximum_possible_range
    centre_nrmse = centre_rmse / centre_range

    metric = selected_metric.iloc[0]
    if not (
        bool(metric["corrected_evidence_verified"])
        and abs(float(metric["rmse"]) - centre_rmse) < 1.0e-12
        and abs(
            float(metric["rmse_normalized_by_experimental_range"])
            - centre_nrmse
        )
        < 1.0e-12
        and abs(
            float(metric["rmse_lower_bound_digitization"]) - minimum_rmse
        )
        < 1.0e-12
    ):
        raise ValueError("Published benchmark metrics do not match recomputation")

    joined["digitization_lower_collection_ratio"] = lower
    joined["digitization_upper_collection_ratio"] = upper
    joined["minimum_absolute_error_within_tolerance"] = minimum_absolute_error
    result: dict[str, object] = {
        "schema_version": 1,
        "status": "complete_conservative_digitization_robustness_bound",
        "run_id": run_id,
        "point_count": int(len(joined)),
        "acceptance_limit_nrmse": ACCEPTANCE_LIMIT,
        "centre_value_rmse": centre_rmse,
        "centre_value_experimental_range": centre_range,
        "centre_value_nrmse": centre_nrmse,
        "minimum_pointwise_rmse_within_digitization_boxes": minimum_rmse,
        "maximum_possible_experimental_range_within_digitization_boxes": (
            maximum_possible_range
        ),
        "conservative_nrmse_lower_bound": conservative_nrmse_lower,
        "lower_bound_margin_above_acceptance_limit": (
            conservative_nrmse_lower - ACCEPTANCE_LIMIT
        ),
        "amplitude_acceptance_impossible_within_digitization_boxes": bool(
            conservative_nrmse_lower > ACCEPTANCE_LIMIT
        ),
        "bound_construction": (
            "Each experimental ordinate is independently moved anywhere inside "
            "its declared digitization interval to minimize pointwise DEM error, "
            "while the normalization range is independently enlarged to the "
            "largest value permitted by all intervals. Combining these separately "
            "favourable choices gives a rigorous but deliberately non-tight lower "
            "bound on range-normalized RMSE."
        ),
        "interpretation_boundary": (
            "The bound addresses marker-centre digitization resolution only. It "
            "does not represent experimental uncertainty, model-form uncertainty, "
            "independent-bed variability, or particles uncollected at the finite "
            "observation horizon."
        ),
        "inputs": {
            "experiment": {
                "path": str(experiment_path.resolve()),
                "sha256": sha256(experiment_path),
            },
            "profile": {
                "path": str(profile_path.resolve()),
                "sha256": sha256(profile_path),
            },
            "metrics": {
                "path": str(metrics_path.resolve()),
                "sha256": sha256(metrics_path),
            },
        },
    }
    return result, joined


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--run-id", default=EXPECTED_RUN_ID)
    return parser.parse_args()


def main() -> None:
    """Run the analysis and save its hash-bound products."""

    args = parse_args()
    result, table = analyze(
        args.experiment.resolve(),
        args.profile.resolve(),
        args.metrics.resolve(),
        args.run_id,
    )
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_csv, index=False)
    result["point_table"] = {
        "path": str(args.out_csv.resolve()),
        "rows": int(len(table)),
        "sha256": sha256(args.out_csv),
    }
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        "KIKUCHI_DIGITIZATION_ROBUSTNESS_COMPLETE "
        f"lower_nrmse={result['conservative_nrmse_lower_bound']:.6f}"
    )


if __name__ == "__main__":
    main()
