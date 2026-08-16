#!/usr/bin/env python3
"""Quantify how strongly the saved release radius predicts outlet radius."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_published_dispersion_benchmark import (
    first_crossing_events,
    read_fine_dump,
    unique_fine_dump_paths,
)


def first_observed_states(case_dir: Path) -> pd.DataFrame:
    """Return the first saved position of every observed fine-particle ID."""

    records: dict[int, dict[str, float | int]] = {}
    for path in unique_fine_dump_paths(case_dir):
        step, ids, x, y, z = read_fine_dump(path)
        for particle_id, x_i, y_i, z_i in zip(ids, x, y, z):
            key = int(particle_id)
            if key in records:
                continue
            records[key] = {
                "particle_id": key,
                "first_observed_step": int(step),
                "first_observed_x_m": float(x_i),
                "first_observed_y_m": float(y_i),
                "first_observed_z_m": float(z_i),
                "first_observed_radius_m": float(np.hypot(x_i, y_i)),
            }
    columns = [
        "particle_id",
        "first_observed_step",
        "first_observed_x_m",
        "first_observed_y_m",
        "first_observed_z_m",
        "first_observed_radius_m",
    ]
    return pd.DataFrame(records.values(), columns=columns).sort_values(
        "particle_id", ignore_index=True
    )


def _correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Return Pearson correlation, or NaN for degenerate samples."""

    if len(x) < 3 or np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _bootstrap_mean_difference(
    inner: np.ndarray,
    outer: np.ndarray,
    *,
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    """Return a percentile interval for outer-minus-inner outlet mean radius."""

    if len(inner) == 0 or len(outer) == 0 or resamples <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    differences = np.empty(resamples, dtype=float)
    for index in range(resamples):
        differences[index] = (
            rng.choice(outer, len(outer), replace=True).mean()
            - rng.choice(inner, len(inner), replace=True).mean()
        )
    low, high = np.quantile(differences, [0.025, 0.975])
    return float(low), float(high)


def source_imprint_metrics(
    case_dir: Path,
    *,
    expected_inserted: int,
    feed_radius_m: float,
    realized_bed_top_m: float,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 20260715,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Relate first saved radial position to first-passage outlet radius.

    The first saved state is a diagnostic of source memory, not the exact
    insertion coordinate. Results are conditional on particles observed in
    saved frames and, for outlet-radius statistics, on particles that crossed.
    """

    if expected_inserted <= 0:
        raise ValueError("expected_inserted must be positive")
    if feed_radius_m <= 0.0 or realized_bed_top_m <= 0.0:
        raise ValueError("feed radius and bed top must be positive")
    first = first_observed_states(case_dir)
    crossings, inserted_in_domain_max, final_step = first_crossing_events(case_dir)
    if first.empty:
        raise ValueError(f"No fine-particle states found in {case_dir}")
    table = first.merge(crossings, how="left", on="particle_id")
    table["crossed"] = table["crossing_radius_m"].notna()
    paired = table.loc[table["crossed"]].copy()

    first_r = paired["first_observed_radius_m"].to_numpy(dtype=float)
    outlet_r = paired["crossing_radius_m"].to_numpy(dtype=float)
    pearson = _correlation(first_r, outlet_r)
    rank_pearson = _correlation(
        pd.Series(first_r).rank(method="average").to_numpy(dtype=float),
        pd.Series(outlet_r).rank(method="average").to_numpy(dtype=float),
    )
    if len(paired) >= 3 and np.ptp(first_r) > 0.0:
        slope, intercept = np.polyfit(first_r, outlet_r, 1)
        prediction = slope * first_r + intercept
        denominator = float(np.sum((outlet_r - outlet_r.mean()) ** 2))
        r_squared = (
            float(1.0 - np.sum((outlet_r - prediction) ** 2) / denominator)
            if denominator > 0.0
            else float("nan")
        )
    else:
        slope = intercept = r_squared = float("nan")

    median_release = float(table["first_observed_radius_m"].median())
    table["release_radial_group"] = np.where(
        table["first_observed_radius_m"] <= median_release, "inner", "outer"
    )
    group_rows: list[dict[str, object]] = []
    for name, group in table.groupby("release_radial_group", sort=True):
        crossed_group = group.loc[group["crossed"], "crossing_radius_m"]
        group_rows.append(
            {
                "group": str(name),
                "observed_count": int(len(group)),
                "crossed_count": int(group["crossed"].sum()),
                "crossing_fraction": float(group["crossed"].mean()),
                "mean_outlet_radius_m": (
                    float(crossed_group.mean()) if len(crossed_group) else float("nan")
                ),
            }
        )
    groups = pd.DataFrame(group_rows).set_index("group")
    inner_outlet = paired.loc[
        paired["first_observed_radius_m"] <= median_release, "crossing_radius_m"
    ].to_numpy(dtype=float)
    outer_outlet = paired.loc[
        paired["first_observed_radius_m"] > median_release, "crossing_radius_m"
    ].to_numpy(dtype=float)
    difference = (
        float(outer_outlet.mean() - inner_outlet.mean())
        if len(inner_outlet) and len(outer_outlet)
        else float("nan")
    )
    difference_low, difference_high = _bootstrap_mean_difference(
        inner_outlet,
        outer_outlet,
        resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )

    report: dict[str, object] = {
        "status": "complete",
        "case_dir": str(case_dir.resolve()),
        "expected_inserted_count": int(expected_inserted),
        "maximum_simultaneously_observed_count": int(inserted_in_domain_max),
        "unique_first_observed_count": int(len(first)),
        "unobserved_expected_id_count": int(max(0, expected_inserted - len(first))),
        "crossed_count": int(len(paired)),
        "crossing_fraction_of_expected": float(len(paired) / expected_inserted),
        "final_saved_step": None if final_step is None else int(final_step),
        "configured_feed_radius_m": float(feed_radius_m),
        "realized_bed_top_m": float(realized_bed_top_m),
        "first_observed_radius_mean_m": float(first["first_observed_radius_m"].mean()),
        "first_observed_radius_q95_m": float(first["first_observed_radius_m"].quantile(0.95)),
        "first_observed_radius_max_m": float(first["first_observed_radius_m"].max()),
        "fraction_first_observed_within_configured_feed_radius": float(
            (first["first_observed_radius_m"] <= feed_radius_m).mean()
        ),
        "fraction_first_observed_above_realized_bed_top": float(
            (first["first_observed_z_m"] > realized_bed_top_m).mean()
        ),
        "paired_release_outlet_count": int(len(paired)),
        "release_outlet_radius_pearson": pearson,
        "release_outlet_radius_spearman": rank_pearson,
        "linear_slope_outlet_over_release_radius": float(slope),
        "linear_intercept_m": float(intercept),
        "linear_r_squared": float(r_squared),
        "release_radius_median_split_m": median_release,
        "outer_minus_inner_mean_outlet_radius_m": difference,
        "outer_minus_inner_mean_outlet_radius_ci95_m": [
            difference_low,
            difference_high,
        ],
        "release_group_summary": group_rows,
        "interpretation_scope": (
            "The first saved coordinate is not the exact insertion coordinate. "
            "Correlations quantify retained source-position memory among observed "
            "particles; they do not by themselves validate or invalidate the source model."
        ),
    }
    return report, table


def parse_args() -> argparse.Namespace:
    """Parse source-imprint analysis inputs."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--expected-inserted", type=int, required=True)
    parser.add_argument("--feed-radius", type=float, required=True)
    parser.add_argument("--bed-top", type=float, required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260715)
    return parser.parse_args()


def main() -> int:
    """Write source-imprint metrics and the particle-level joined table."""

    args = parse_args()
    report, table = source_imprint_metrics(
        Path(args.case_dir),
        expected_inserted=args.expected_inserted,
        feed_radius_m=args.feed_radius,
        realized_bed_top_m=args.bed_top,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
    )
    out_json = Path(args.out_json)
    out_csv = Path(args.out_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    table.to_csv(out_csv, index=False)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
