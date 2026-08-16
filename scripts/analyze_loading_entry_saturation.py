#!/usr/bin/env python3
"""Compare inlet use at two fine-particle loadings and matched saved times."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_entry_dynamics import summarize_entry_dynamics  # noqa: E402


MATCH_COLUMNS = [
    "timestep",
    "elapsed_time_s",
    "observed_unique_particles",
    "current_upstream_count",
    "current_in_bed_count",
    "current_downstream_count",
    "cumulative_entered_count",
    "cumulative_returned_upstream_count",
    "current_in_bed_fraction_of_observed",
    "cumulative_entry_fraction_of_observed",
    "in_bed_x90_m",
    "in_bed_xmax_m",
]


def compare_loading_histories(
    low: pd.DataFrame,
    high: pd.DataFrame,
    intended_count_low: int,
    intended_count_high: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Return a matched-time comparison for two intended particle loadings.

    The function distinguishes absolute bed occupancy from the fraction of the
    intended batch that uses the bed entrance. ``observed_unique_particles`` is
    cumulative and may be smaller than the intended count while a run is still
    being written. Keeping these quantities separate prevents an incomplete run
    from being interpreted as a completed lower-loading run.
    """
    if intended_count_low <= 0 or intended_count_high <= intended_count_low:
        raise ValueError("intended high loading must exceed intended low loading")
    for name, table in (("low", low), ("high", high)):
        missing = set(MATCH_COLUMNS).difference(table.columns)
        if missing:
            raise ValueError(f"{name} loading table lacks columns: {sorted(missing)}")
        if table.empty:
            raise ValueError(f"{name} loading table is empty")
    merged = low[MATCH_COLUMNS].merge(
        high[MATCH_COLUMNS], on="timestep", suffixes=("_low", "_high"), validate="one_to_one"
    )
    if merged.empty:
        raise ValueError("loading histories have no common saved timestep")
    elapsed_difference = np.abs(
        merged["elapsed_time_s_low"].to_numpy(dtype=float)
        - merged["elapsed_time_s_high"].to_numpy(dtype=float)
    )
    if np.any(elapsed_difference > 1.0e-12):
        raise ValueError("common timesteps do not represent matched elapsed times")

    low_observed = int(low["observed_unique_particles"].max())
    high_observed = int(high["observed_unique_particles"].max())
    if low_observed <= 0 or high_observed <= 0:
        raise ValueError("both loading histories must contain observed particles")
    if low_observed > intended_count_low or high_observed > intended_count_high:
        raise ValueError("observed particle count exceeds the intended loading")
    low_supplied = intended_count_low
    high_supplied = intended_count_high
    supplied_ratio = intended_count_high / intended_count_low
    merged.insert(2, "supplied_count_low", intended_count_low)
    merged.insert(3, "supplied_count_high", intended_count_high)
    merged.insert(4, "supplied_count_ratio", supplied_ratio)

    def ratio(high_values: pd.Series, low_values: pd.Series) -> np.ndarray:
        high_array = high_values.to_numpy(dtype=float)
        low_array = low_values.to_numpy(dtype=float)
        return np.divide(
            high_array,
            low_array,
            out=np.full_like(high_array, np.nan),
            where=low_array > 0.0,
        )

    merged["current_in_bed_count_high_to_low"] = ratio(
        merged["current_in_bed_count_high"], merged["current_in_bed_count_low"]
    )
    merged["observed_count_high_to_low"] = ratio(
        merged["observed_unique_particles_high"],
        merged["observed_unique_particles_low"],
    )
    for suffix in ("low", "high"):
        observed = merged[f"observed_unique_particles_{suffix}"].to_numpy(dtype=float)
        occupied = merged[f"current_in_bed_count_{suffix}"].to_numpy(dtype=float)
        entered = merged[f"cumulative_entered_count_{suffix}"].to_numpy(dtype=float)
        merged[f"current_in_bed_per_1000_observed_{suffix}"] = np.divide(
            1000.0 * occupied,
            observed,
            out=np.full_like(occupied, np.nan),
            where=observed > 0.0,
        )
        merged[f"cumulative_entered_per_1000_observed_{suffix}"] = np.divide(
            1000.0 * entered,
            observed,
            out=np.full_like(entered, np.nan),
            where=observed > 0.0,
        )
    merged["current_in_bed_fraction_high_to_low"] = ratio(
        merged["current_in_bed_fraction_of_observed_high"],
        merged["current_in_bed_fraction_of_observed_low"],
    )
    merged["cumulative_entered_count_high_to_low"] = ratio(
        merged["cumulative_entered_count_high"],
        merged["cumulative_entered_count_low"],
    )
    merged["cumulative_entry_fraction_high_to_low"] = ratio(
        merged["cumulative_entry_fraction_of_observed_high"],
        merged["cumulative_entry_fraction_of_observed_low"],
    )
    merged["in_bed_x90_high_minus_low_m"] = (
        merged["in_bed_x90_m_high"] - merged["in_bed_x90_m_low"]
    )
    observed_ratio = merged["observed_count_high_to_low"].to_numpy(dtype=float)
    occupancy_ratio = merged["current_in_bed_count_high_to_low"].to_numpy(dtype=float)
    valid_elasticity = (
        np.isfinite(observed_ratio)
        & np.isfinite(occupancy_ratio)
        & (observed_ratio > 1.0)
        & (occupancy_ratio > 0.0)
    )
    elasticity = np.full_like(observed_ratio, np.nan)
    elasticity[valid_elasticity] = np.log(occupancy_ratio[valid_elasticity]) / np.log(
        observed_ratio[valid_elasticity]
    )
    merged["instantaneous_bed_occupancy_loading_elasticity"] = elasticity

    def loading_milestone(suffix: str, final_supplied: int) -> dict[str, float | int | None]:
        """Summarize bed occupancy after 95% of a batch has appeared."""
        observed_column = f"observed_unique_particles_{suffix}"
        occupancy_column = f"current_in_bed_count_{suffix}"
        milestone_rows = merged[merged[observed_column] >= 0.95 * final_supplied]
        if milestone_rows.empty:
            return {
                "supply_95pct_time_s": None,
                "first_entry_time_s": None,
                "first_entry_time_relative_to_supply_95pct_s": None,
                "in_bed_count_at_supply_95pct": None,
                "post_supply_max_in_bed_count": None,
                "post_supply_max_time_s": None,
                "terminal_to_post_supply_max_ratio": None,
                "post_supply_net_in_bed_count_change": None,
            }
        first = milestone_rows.iloc[0]
        occupancy = milestone_rows[occupancy_column].to_numpy(dtype=float)
        maximum_index = int(np.nanargmax(occupancy))
        maximum_row = milestone_rows.iloc[maximum_index]
        maximum = int(maximum_row[occupancy_column])
        terminal = int(merged.iloc[-1][occupancy_column])
        entry_rows = merged[merged[f"cumulative_entered_count_{suffix}"] > 0]
        first_entry_time = (
            None
            if entry_rows.empty
            else float(entry_rows.iloc[0][f"elapsed_time_s_{suffix}"])
        )
        supply_time = float(first[f"elapsed_time_s_{suffix}"])
        return {
            "supply_95pct_time_s": supply_time,
            "first_entry_time_s": first_entry_time,
            "first_entry_time_relative_to_supply_95pct_s": (
                None if first_entry_time is None else first_entry_time - supply_time
            ),
            "in_bed_count_at_supply_95pct": int(first[occupancy_column]),
            "post_supply_max_in_bed_count": maximum,
            "post_supply_max_time_s": float(maximum_row[f"elapsed_time_s_{suffix}"]),
            "terminal_to_post_supply_max_ratio": (
                None if maximum == 0 else terminal / maximum
            ),
            "post_supply_net_in_bed_count_change": (
                terminal - int(first[occupancy_column])
            ),
        }

    final = merged.iloc[-1]
    bed_count_ratio = float(final["current_in_bed_count_high_to_low"])
    scaling_exponent = (
        None
        if not np.isfinite(bed_count_ratio) or bed_count_ratio <= 0.0
        else float(np.log(bed_count_ratio) / np.log(supplied_ratio))
    )
    low_entered = int(final["cumulative_entered_count_low"])
    high_entered = int(final["cumulative_entered_count_high"])
    low_returned = int(final["cumulative_returned_upstream_count_low"])
    high_returned = int(final["cumulative_returned_upstream_count_high"])
    low_milestone = loading_milestone("low", low_supplied)
    high_milestone = loading_milestone("high", high_supplied)
    summary = {
        "matched_timestep": int(final["timestep"]),
        "matched_elapsed_time_s": float(final["elapsed_time_s_low"]),
        "supplied_count_low": low_supplied,
        "supplied_count_high": high_supplied,
        "supplied_count_ratio": supplied_ratio,
        "loading_count_definition": "intended configured particle count",
        "final_observed_unique_particles_low": low_observed,
        "final_observed_unique_particles_high": high_observed,
        "observed_completion_fraction_low": low_observed / low_supplied,
        "observed_completion_fraction_high": high_observed / high_supplied,
        "current_in_bed_count_low": int(final["current_in_bed_count_low"]),
        "current_in_bed_count_high": int(final["current_in_bed_count_high"]),
        "current_in_bed_count_high_to_low": bed_count_ratio,
        "current_in_bed_fraction_low": float(
            final["current_in_bed_fraction_of_observed_low"]
        ),
        "current_in_bed_fraction_high": float(
            final["current_in_bed_fraction_of_observed_high"]
        ),
        "current_in_bed_fraction_high_to_low": float(
            final["current_in_bed_fraction_high_to_low"]
        ),
        "current_upstream_fraction_low": (
            float(final["current_upstream_count_low"]) / low_supplied
        ),
        "current_upstream_fraction_high": (
            float(final["current_upstream_count_high"]) / high_supplied
        ),
        "current_upstream_fraction_of_observed_low": (
            float(final["current_upstream_count_low"]) / low_observed
        ),
        "current_upstream_fraction_of_observed_high": (
            float(final["current_upstream_count_high"]) / high_observed
        ),
        "current_downstream_count_low": int(final["current_downstream_count_low"]),
        "current_downstream_count_high": int(final["current_downstream_count_high"]),
        "cumulative_entered_count_low": low_entered,
        "cumulative_entered_count_high": high_entered,
        "cumulative_entered_count_high_to_low": float(
            final["cumulative_entered_count_high_to_low"]
        ),
        "returned_upstream_fraction_of_entered_low": (
            None if low_entered == 0 else low_returned / low_entered
        ),
        "returned_upstream_fraction_of_entered_high": (
            None if high_entered == 0 else high_returned / high_entered
        ),
        "in_bed_x90_low_m": float(final["in_bed_x90_m_low"]),
        "in_bed_x90_high_m": float(final["in_bed_x90_m_high"]),
        "bed_occupancy_loading_exponent": scaling_exponent,
        "low_loading_supply_milestone": low_milestone,
        "high_loading_supply_milestone": high_milestone,
        "interpretation": (
            "A count ratio below the supplied-count ratio indicates sublinear "
            "entrance use at the matched time. Post-supply occupancy and the "
            "terminal-to-maximum ratio show whether particles continue to "
            "accumulate inside the bed after release is nearly complete or "
            "instead return upstream. Neither measure alone establishes "
            "bed-wide pore blockage or permanent deposition. The reported "
            "loading exponent is a two-point logarithmic slope, not a fitted "
            "power law or a transferable material constant."
        ),
    }
    return merged, summary


def configure_style() -> None:
    """Set compact colour-first figure defaults with redundant encodings."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "lines.linewidth": 1.1,
            "savefig.bbox": "tight",
        }
    )


def plot_loading_comparison(table: pd.DataFrame, out_dir: Path) -> None:
    """Plot bed occupancy, upstream fraction, entry fraction and penetration depth."""
    configure_style()
    time = table["elapsed_time_s_low"].to_numpy(dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)
    axes = axes.ravel()
    markevery = max(1, len(table) // 9)
    styles = (
        ("low", "-", "o", "#2F5597", r"$N_f=3{,}000$"),
        ("high", "--", "s", "#D55E00", r"$N_f=10{,}000$"),
    )
    for suffix, linestyle, marker, color, label in styles:
        axes[0].plot(
            time,
            table[f"current_in_bed_count_{suffix}"].to_numpy(dtype=float),
            color=color,
            linestyle=linestyle,
            marker=marker,
            markevery=markevery,
            markersize=2.8,
            markerfacecolor="white",
            label=label,
        )
        axes[1].plot(
            time,
            np.divide(
                table[f"current_upstream_count_{suffix}"].to_numpy(dtype=float),
                table[f"observed_unique_particles_{suffix}"].to_numpy(dtype=float),
                out=np.full(len(table), np.nan),
                where=table[f"observed_unique_particles_{suffix}"].to_numpy(dtype=float) > 0.0,
            ),
            color=color,
            linestyle=linestyle,
            marker=marker,
            markevery=markevery,
            markersize=2.8,
            markerfacecolor="white",
            label=label,
        )
        axes[2].plot(
            time,
            table[f"cumulative_entry_fraction_of_observed_{suffix}"].to_numpy(dtype=float),
            color=color,
            linestyle=linestyle,
            marker=marker,
            markevery=markevery,
            markersize=2.8,
            markerfacecolor="white",
            label=label,
        )
        axes[3].plot(
            time,
            1000.0 * table[f"in_bed_x90_m_{suffix}"].to_numpy(dtype=float),
            color=color,
            linestyle=linestyle,
            marker=marker,
            markevery=markevery,
            markersize=2.8,
            markerfacecolor="white",
            label=label,
        )
    axes[0].set_ylabel("Fine particles currently in bed")
    axes[0].set_xlabel("Elapsed time (s)")
    axes[1].set_xlabel("Elapsed time (s)")
    axes[1].set_ylabel("Current upstream fraction")
    axes[2].set_ylabel("Cumulative entry fraction")
    axes[2].set_xlabel("Elapsed time (s)")
    axes[3].set_ylabel("In-bed 90th-percentile position (mm)")
    axes[3].set_xlabel("Elapsed time (s)")
    axes[0].legend(loc="best")
    for axis, label in zip(axes, ("(a)", "(b)", "(c)", "(d)")):
        axis.text(-0.16, 1.03, label, transform=axis.transAxes, fontweight="bold", va="bottom", clip_on=False)
    for suffix, kwargs in {
        "pdf": {},
        "eps": {"format": "eps"},
        "tiff": {"dpi": 500},
        "png": {"dpi": 500},
    }.items():
        fig.savefig(out_dir / f"loading_entry_saturation.{suffix}", **kwargs)
    plt.close(fig)
    tiff = out_dir / "loading_entry_saturation.tiff"
    with Image.open(tiff) as rendered:
        rendered.convert("RGB").save(tiff, dpi=(500, 500), compression="tiff_lzw")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--low-case", required=True, type=Path)
    parser.add_argument("--high-case", required=True, type=Path)
    parser.add_argument("--low-intended-count", required=True, type=int)
    parser.add_argument("--high-intended-count", required=True, type=int)
    parser.add_argument("--dt", required=True, type=float)
    parser.add_argument("--bed-length", default=0.045, type=float)
    parser.add_argument("--out-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    """Analyze both loading cases and save matched-time outputs."""
    args = parse_args()
    low, _ = summarize_entry_dynamics(args.low_case, args.dt, args.bed_length)
    high, _ = summarize_entry_dynamics(args.high_case, args.dt, args.bed_length)
    comparison, summary = compare_loading_histories(
        low,
        high,
        intended_count_low=args.low_intended_count,
        intended_count_high=args.high_intended_count,
    )
    summary["low_case_dir"] = str(args.low_case.resolve())
    summary["high_case_dir"] = str(args.high_case.resolve())
    summary["time_matching_basis"] = (
        "Common saved solver timesteps with identical dt; the final reported row "
        "is the latest timestep present in both trajectories."
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.out_dir / "loading_entry_saturation_time_series.csv", index=False)
    (args.out_dir / "loading_entry_saturation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_loading_comparison(comparison, args.out_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
