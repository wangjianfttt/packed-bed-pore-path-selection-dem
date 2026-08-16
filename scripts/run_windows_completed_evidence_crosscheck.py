#!/usr/bin/env python3
"""Recompute selected Paper 1 claims from immutable completed CSV snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED = {
    "bed_packing_min": (0.5934085797679330, 1e-12),
    "bed_packing_max": (0.5937575743728826, 1e-12),
    "bed_coordination_min": (5.4798, 1e-10),
    "bed_coordination_max": (5.5142, 1e-10),
    "siahaan_predicted_mean_s": (0.36230932078662487, 1e-12),
    "siahaan_experimental_mean_s": (0.3983333333333334, 1e-12),
    "siahaan_mean_error_percent": (-9.043685158169499, 1e-10),
    "siahaan_rmse_s": (0.05336566924089542, 1e-12),
    "siahaan_pearson_r": (0.39420350511094226, 1e-12),
    "kikuchi_correlation": (0.9556063912641354, 1e-12),
    "kikuchi_range_normalized_rmse": (0.2359219666494894, 1e-12),
    "ct_internal_volume_ratio_min": (2.4451530612244903, 1e-10),
    "ct_internal_volume_ratio_max": (3.2534722222222223, 1e-10),
    "ct_connected_void_loss_ratio_min": (2.5786770170377635, 1e-10),
    "ct_connected_void_loss_ratio_max": (3.4363632288370930, 1e-10),
    "ct_resistance_ratio_min": (3.3506177352664550, 1e-10),
    "ct_resistance_ratio_max": (6.3155976461573220, 1e-10),
    "ct_depth_ratio_min": (2.3142857142857140, 1e-10),
    "ct_depth_ratio_max": (2.7037037037037037, 1e-10),
    "ct_direct_occupation_percent_min": (99.66611089693215, 1e-8),
    "ct_direct_occupation_percent_max": (99.92251494354660, 1e-8),
    "zero_btc_reach_10mm_high_drive": (0.7026666666666667, 1e-12),
    "zero_btc_reach_10mm_low_drive": (0.15966666666666668, 1e-12),
    "zero_btc_conditional_10_to_15mm_high_drive": (0.11480075901328272, 1e-12),
    "zero_btc_conditional_10_to_15mm_low_drive": (0.11482254697286012, 1e-12),
    "low_loading_fine_to_bed_volume_ratio_max": (8.1e-6, 1e-15),
    "low_loading_global_porosity_loss_bound_max": (4.806915449304894e-6, 1e-15),
    "low_loading_1mm_porosity_loss_bound_max": (2.1631119521872021e-4, 1e-14),
    "low_loading_1mm_void_occupation_bound_max": (5.320606423244721e-4, 1e-14),
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_inputs(bundle_root: Path) -> dict[str, object]:
    """Verify every immutable input against the package manifest."""
    manifest_path = bundle_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in manifest["inputs"]:
        path = bundle_root / record["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing packaged input: {record['path']}")
        observed = sha256(path)
        if observed != record["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {record['path']}: "
                f"expected {record['sha256']}, observed {observed}"
            )
    return manifest


def pearson(x: pd.Series, y: pd.Series) -> float:
    """Return the Pearson correlation of two finite vectors."""
    values = np.corrcoef(x.to_numpy(dtype=float), y.to_numpy(dtype=float))
    return float(values[0, 1])


def recompute(bundle_root: Path) -> dict[str, float]:
    """Recompute manuscript-facing metrics from the packaged CSV snapshots."""
    inputs = bundle_root / "inputs"

    beds = pd.read_csv(inputs / "independent_bed_structure_metrics.csv")
    if len(beds) != 3 or beds["coordinate_sha256"].nunique() != 3:
        raise ValueError("Expected three distinct completed packed beds")

    siahaan = pd.read_csv(inputs / "siahaan2020_transit_times.csv")
    reference = siahaan[
        np.isclose(siahaan["density_kg_per_m3"], 2500.0)
        & np.isclose(siahaan["kt_over_kn"], 2.0 / 7.0)
    ].copy()
    if len(reference) != 6 or not (reference["status"] == "crossed").all():
        raise ValueError("The predefined six-position Siahaan group is incomplete")
    difference = reference["transit_time_s"] - reference["experimental_time_s"]

    kikuchi = pd.read_csv(inputs / "published_dispersion_validation_metrics.csv")
    if len(kikuchi) != 1 or not bool(kikuchi.iloc[0]["corrected_evidence_verified"]):
        raise ValueError("Expected one verified corrected Kikuchi comparison")
    kikuchi_row = kikuchi.iloc[0]

    ct = pd.read_csv(inputs / "equal_volume_independent_ct_metrics.csv")
    ratio_rows = []
    for bed_seed, group in ct.groupby("bed_seed", sort=True):
        indexed = group.set_index("size_ratio")
        if set(np.round(indexed.index.to_numpy(dtype=float), 8)) != {0.1, 0.2}:
            raise ValueError(f"Bed {bed_seed} does not contain the matched size pair")
        small = indexed.loc[0.1]
        large = indexed.loc[0.2]
        ratio_rows.append(
            {
                "internal": small["in_bed_supplied_volume_fraction"]
                / large["in_bed_supplied_volume_fraction"],
                "connected": small["connectivity_loss"] / large["connectivity_loss"],
                "resistance": small["kozeny_carman_resistance_increase"]
                / large["kozeny_carman_resistance_increase"],
                "depth": small["porosity_loss_x90_m"] / large["porosity_loss_x90_m"],
            }
        )
    ratios = pd.DataFrame(ratio_rows)
    direct_percent = (
        100.0
        * ct["direct_void_occupation_contribution_to_connected_loss"]
        / ct["connectivity_loss"]
    )
    if len(ratios) != 3 or not ct["combined_reaches_outlet"].astype(bool).all():
        raise ValueError("Expected six connected masks from three independent beds")

    survival = pd.read_csv(inputs / "terminal_zero_breakthrough_pair_stage_survival.csv")
    case_names = list(dict.fromkeys(survival["case"].tolist()))
    if len(case_names) != 2:
        raise ValueError("Expected two completed terminal zero-BTC cases")
    at_10 = survival[np.isclose(survival["threshold_m"], 0.010)].set_index("case")
    at_15 = survival[np.isclose(survival["threshold_m"], 0.015)].set_index("case")
    high, low = case_names

    loading = pd.read_csv(inputs / "formal_low_loading_volume_bounds.csv")

    return {
        "bed_packing_min": float(beds["packing_fraction_occupied_height"].min()),
        "bed_packing_max": float(beds["packing_fraction_occupied_height"].max()),
        "bed_coordination_min": float(beds["coordination_estimate"].min()),
        "bed_coordination_max": float(beds["coordination_estimate"].max()),
        "siahaan_predicted_mean_s": float(reference["transit_time_s"].mean()),
        "siahaan_experimental_mean_s": float(reference["experimental_time_s"].mean()),
        "siahaan_mean_error_percent": float(
            100.0 * difference.mean() / reference["experimental_time_s"].mean()
        ),
        "siahaan_rmse_s": float(np.sqrt(np.mean(np.square(difference)))),
        "siahaan_pearson_r": pearson(
            reference["transit_time_s"], reference["experimental_time_s"]
        ),
        "kikuchi_correlation": float(kikuchi_row["correlation"]),
        "kikuchi_range_normalized_rmse": float(
            kikuchi_row["rmse_normalized_by_experimental_range"]
        ),
        "ct_internal_volume_ratio_min": float(ratios["internal"].min()),
        "ct_internal_volume_ratio_max": float(ratios["internal"].max()),
        "ct_connected_void_loss_ratio_min": float(ratios["connected"].min()),
        "ct_connected_void_loss_ratio_max": float(ratios["connected"].max()),
        "ct_resistance_ratio_min": float(ratios["resistance"].min()),
        "ct_resistance_ratio_max": float(ratios["resistance"].max()),
        "ct_depth_ratio_min": float(ratios["depth"].min()),
        "ct_depth_ratio_max": float(ratios["depth"].max()),
        "ct_direct_occupation_percent_min": float(direct_percent.min()),
        "ct_direct_occupation_percent_max": float(direct_percent.max()),
        "zero_btc_reach_10mm_high_drive": float(
            at_10.loc[high, "cumulative_fraction"]
        ),
        "zero_btc_reach_10mm_low_drive": float(
            at_10.loc[low, "cumulative_fraction"]
        ),
        "zero_btc_conditional_10_to_15mm_high_drive": float(
            at_15.loc[high, "conditional_fraction_from_previous_stage"]
        ),
        "zero_btc_conditional_10_to_15mm_low_drive": float(
            at_15.loc[low, "conditional_fraction_from_previous_stage"]
        ),
        "low_loading_fine_to_bed_volume_ratio_max": float(
            loading["fine_to_bed_solid_volume_ratio"].max()
        ),
        "low_loading_global_porosity_loss_bound_max": float(
            loading["global_absolute_porosity_loss_upper_bound"].max()
        ),
        "low_loading_1mm_porosity_loss_bound_max": float(
            loading["slab_absolute_porosity_loss_upper_bound"].max()
        ),
        "low_loading_1mm_void_occupation_bound_max": float(
            loading["slab_void_volume_occupation_upper_bound"].max()
        ),
    }


def evaluate(metrics: dict[str, float]) -> pd.DataFrame:
    """Compare recomputed metrics with frozen expected values."""
    rows = []
    for name, (expected, tolerance) in EXPECTED.items():
        observed = metrics[name]
        error = abs(observed - expected)
        rows.append(
            {
                "metric": name,
                "observed": observed,
                "expected": expected,
                "absolute_error": error,
                "tolerance": tolerance,
                "passed": bool(np.isfinite(observed) and error <= tolerance),
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    return parser.parse_args()


def main() -> int:
    """Verify inputs, recompute metrics and write deterministic result files."""
    args = parse_args()
    bundle_root = args.bundle_root.resolve()
    output_dir = args.out
    if not output_dir.is_absolute():
        output_dir = bundle_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = verify_inputs(bundle_root)
    metrics = recompute(bundle_root)
    table = evaluate(metrics)
    passed = bool(table["passed"].all())

    table.to_csv(output_dir / "crosscheck_metrics.csv", index=False)
    summary = {
        "status": "PASSED" if passed else "FAILED",
        "metric_count": int(len(table)),
        "passed_metric_count": int(table["passed"].sum()),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "package_name": manifest["package_name"],
        "input_sha256_verified": True,
        "scope": (
            "Independent cross-platform recomputation from completed immutable "
            "CSV snapshots; no DEM execution and no live run-directory access."
        ),
        "metrics": metrics,
    }
    (output_dir / "crosscheck_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    marker = output_dir / ("PASSED.txt" if passed else "FAILED.txt")
    marker.write_text(f"{summary['status']}: {table['passed'].sum()}/{len(table)}\n")
    print(f"{summary['status']}: {table['passed'].sum()}/{len(table)} metrics")
    print(f"Output: {output_dir}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
