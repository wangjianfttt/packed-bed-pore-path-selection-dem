#!/usr/bin/env python3
"""Quantify near-wall and interior contributions to outlet breakthrough."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


DEFAULT_BANDS_DP = (0.5, 1.0, 2.0)
COLORS = {
    "all_initial": "#A7ADB4",
    "crossed_initial": "#D9792B",
    "crossing_location": "#087E8B",
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis-dir",
        required=True,
        help="Directory containing rescue_open_transport_results.csv and cases/.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Case to analyze; defaults to the completed case with largest final BTC.",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    return parser.parse_args()


def nearest_wall_surface_clearance(
    y: np.ndarray,
    z: np.ndarray,
    radii: np.ndarray,
    domain_y_m: float,
    domain_z_m: float,
) -> np.ndarray:
    """Return the nearest y/z confining-wall surface clearance for each sphere."""
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if y.shape != z.shape or y.shape != radii.shape:
        raise ValueError("y, z, and radii must have identical shapes")
    if domain_y_m <= 0.0 or domain_z_m <= 0.0:
        raise ValueError("domain dimensions must be positive")
    return np.minimum.reduce(
        (
            y - radii,
            domain_y_m - (y + radii),
            z - radii,
            domain_z_m - (z + radii),
        )
    )


def summarize_wall_pathways(
    passage: pd.DataFrame,
    bed_diameter_m: float,
    fine_diameter_m: float,
    domain_y_m: float,
    domain_z_m: float,
    bands_dp: tuple[float, ...] = DEFAULT_BANDS_DP,
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    """Summarize initial-position enrichment and saved outlet-crossing locations."""
    required = {
        "particle_id",
        "crossed_outlet",
        "first_observed_y_m",
        "first_observed_z_m",
        "first_crossing_position_resolved",
        "first_crossing_upper_y_m",
        "first_crossing_upper_z_m",
        "first_crossing_particle_radius_m",
    }
    missing = required.difference(passage.columns)
    if missing:
        raise ValueError(f"First-passage table lacks columns: {sorted(missing)}")
    if bed_diameter_m <= 0.0 or fine_diameter_m <= 0.0:
        raise ValueError("particle diameters must be positive")
    if not bands_dp or any(value <= 0.0 for value in bands_dp):
        raise ValueError("wall bands must be positive")

    data = passage.copy()
    crossed = data["crossed_outlet"].astype(bool).to_numpy()
    initial_y = pd.to_numeric(data["first_observed_y_m"], errors="coerce").to_numpy()
    initial_z = pd.to_numeric(data["first_observed_z_m"], errors="coerce").to_numpy()
    initial_valid = np.isfinite(initial_y) & np.isfinite(initial_z)
    initial_clearance = nearest_wall_surface_clearance(
        initial_y,
        initial_z,
        np.full(len(data), fine_diameter_m / 2.0),
        domain_y_m,
        domain_z_m,
    )

    crossing_y = pd.to_numeric(
        data["first_crossing_upper_y_m"], errors="coerce"
    ).to_numpy()
    crossing_z = pd.to_numeric(
        data["first_crossing_upper_z_m"], errors="coerce"
    ).to_numpy()
    crossing_radii = pd.to_numeric(
        data["first_crossing_particle_radius_m"], errors="coerce"
    ).to_numpy()
    crossing_valid = (
        data["first_crossing_position_resolved"].astype(bool).to_numpy()
        & np.isfinite(crossing_y)
        & np.isfinite(crossing_z)
        & np.isfinite(crossing_radii)
        & (crossing_radii > 0.0)
    )
    crossing_clearance = nearest_wall_surface_clearance(
        crossing_y,
        crossing_z,
        crossing_radii,
        domain_y_m,
        domain_z_m,
    )

    group_masks = {
        "all_initial": initial_valid,
        "crossed_initial": initial_valid & crossed,
        "crossing_location": crossing_valid & crossed,
    }
    group_clearance = {
        "all_initial": initial_clearance,
        "crossed_initial": initial_clearance,
        "crossing_location": crossing_clearance,
    }
    rows: list[dict[str, object]] = []
    for group, mask in group_masks.items():
        denominator = int(mask.sum())
        for band_dp in bands_dp:
            count = int(
                (mask & (group_clearance[group] <= band_dp * bed_diameter_m)).sum()
            )
            rows.append(
                {
                    "group": group,
                    "wall_band_dp": band_dp,
                    "count_within_band": count,
                    "group_count": denominator,
                    "fraction_within_band": (
                        float("nan") if denominator == 0 else count / denominator
                    ),
                }
            )
    band_table = pd.DataFrame(rows)

    fisher_results: dict[str, object] = {}
    for band_dp in bands_dp:
        near_initial = initial_valid & (
            initial_clearance <= band_dp * bed_diameter_m
        )
        table = [
            [
                int((near_initial & crossed).sum()),
                int((initial_valid & ~near_initial & crossed).sum()),
            ],
            [
                int((near_initial & ~crossed).sum()),
                int((initial_valid & ~near_initial & ~crossed).sum()),
            ],
        ]
        odds_ratio, p_value = fisher_exact(table, alternative="greater")
        fisher_results[f"{band_dp:g}dp"] = {
            "contingency_table": table,
            "odds_ratio": (
                None if not math.isfinite(float(odds_ratio)) else float(odds_ratio)
            ),
            "one_sided_p_value": float(p_value),
            "interpretation": (
                "enrichment of breakthrough among particles first observed "
                "within the stated geometric wall band; particle trajectories "
                "from one realization are correlated, so this Fisher result is "
                "descriptive and not a population-level significance test"
            ),
        }

    crossing_detail_columns = [
        "particle_id",
        "first_observed_y_m",
        "first_observed_z_m",
        "first_crossing_upper_y_m",
        "first_crossing_upper_z_m",
        "first_crossing_particle_radius_m",
    ]
    crossing_detail_columns.extend(
        column
        for column in (
            "first_crossing_time_s",
            "top_wall_proximity_before_crossing_or_censoring",
            "first_crossing_in_top_wall_band",
            "first_crossing_nearest_confining_wall",
            "first_crossing_wall_region_class",
        )
        if column in data.columns
    )
    crossing_details = data.loc[
        crossing_valid,
        crossing_detail_columns,
    ].copy()
    crossing_details["initial_nearest_wall_clearance_over_dp"] = (
        initial_clearance[crossing_valid] / bed_diameter_m
    )
    crossing_details["crossing_nearest_wall_clearance_over_dp"] = (
        crossing_clearance[crossing_valid] / bed_diameter_m
    )

    summary = {
        "observed_particle_count": int(initial_valid.sum()),
        "breakthrough_particle_count": int(crossed.sum()),
        "resolved_crossing_position_count": int((crossing_valid & crossed).sum()),
        "bed_particle_diameter_m": bed_diameter_m,
        "fine_particle_diameter_m": fine_diameter_m,
        "domain_y_m": domain_y_m,
        "domain_z_m": domain_z_m,
        "wall_bands_dp": list(bands_dp),
        "fisher_exact_initial_position_enrichment": fisher_results,
        "interpretation_scope": (
            "Geometric sensitivity analysis of saved positions. The 0.5, 1.0, "
            "and 2.0 dp bands are not universal wall-effect boundaries. "
            "Particle-level enrichment within one bed/release realization is "
            "descriptive and is not an independent-replicate inference."
        ),
    }
    top_columns = {
        "top_wall_proximity_before_crossing_or_censoring",
        "first_crossing_in_top_wall_band",
        "first_crossing_nearest_confining_wall",
    }
    if top_columns.issubset(data.columns):
        top_proximity = data[
            "top_wall_proximity_before_crossing_or_censoring"
        ].astype(bool).to_numpy()
        top_crossing_band = data["first_crossing_in_top_wall_band"].astype(
            bool
        ).to_numpy()
        nearest_wall = (
            data.loc[crossing_valid & crossed, "first_crossing_nearest_confining_wall"]
            .astype(str)
            .value_counts()
            .to_dict()
        )
        crossed_count = int(crossed.sum())
        resolved_count = int((crossing_valid & crossed).sum())
        summary["top_wall_diagnostic"] = {
            "whole_population_prior_top_proximity_count": int(
                (initial_valid & top_proximity).sum()
            ),
            "whole_population_prior_top_proximity_fraction": (
                float("nan")
                if int(initial_valid.sum()) == 0
                else float((initial_valid & top_proximity).sum())
                / int(initial_valid.sum())
            ),
            "crossed_prior_top_proximity_count": int(
                (crossed & top_proximity).sum()
            ),
            "crossed_prior_top_proximity_fraction": (
                float("nan")
                if crossed_count == 0
                else float((crossed & top_proximity).sum()) / crossed_count
            ),
            "direct_top_wall_band_crossing_count": int(
                (crossing_valid & crossed & top_crossing_band).sum()
            ),
            "direct_top_wall_band_crossing_fraction": (
                float("nan")
                if resolved_count == 0
                else float(
                    (crossing_valid & crossed & top_crossing_band).sum()
                )
                / resolved_count
            ),
            "nearest_wall_counts_at_resolved_crossing": {
                str(key): int(value) for key, value in nearest_wall.items()
            },
            "interpretation_scope": (
                "Prior top-wall proximity and the nearest wall at the first "
                "saved crossing are distinct diagnostics. A minority direct "
                "top-wall-band fraction does not prove absence of wall-guided "
                "transport, and a high prior-proximity fraction does not by "
                "itself establish an artificial bypass."
            ),
        }
    return band_table, summary, crossing_details


def build_wall_conditioned_btc_timeseries(
    passage: pd.DataFrame,
    supplied_particle_count: int,
    reporting_levels: tuple[float, ...] = (0.005, 0.01, 0.02),
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Return cumulative first passage split by saved crossing-wall region."""

    required = {
        "crossed_outlet",
        "first_crossing_time_s",
        "first_crossing_position_resolved",
        "first_crossing_within_0p5dp_of_any_wall",
        "first_crossing_within_1dp_of_any_wall",
    }
    missing = required.difference(passage.columns)
    if missing:
        raise ValueError(
            f"Wall-conditioned BTC lacks columns: {sorted(missing)}"
        )
    if supplied_particle_count <= 0:
        raise ValueError("supplied_particle_count must be positive")
    if not reporting_levels or any(
        level <= 0.0 or level > 1.0 for level in reporting_levels
    ):
        raise ValueError("reporting_levels must lie in (0, 1]")

    data = passage.copy()
    crossed = data["crossed_outlet"].astype(bool)
    times = pd.to_numeric(data["first_crossing_time_s"], errors="coerce")
    if times[crossed].isna().any():
        raise ValueError("Every crossed particle needs a first-crossing time")
    resolved = data["first_crossing_position_resolved"].astype(bool)
    within_half = data["first_crossing_within_0p5dp_of_any_wall"].astype(bool)
    within_one = data["first_crossing_within_1dp_of_any_wall"].astype(bool)
    if bool((within_half & ~within_one).any()):
        raise ValueError("The 0.5dp wall band must be nested in the 1dp band")

    categories = {
        "within_0p5dp_count": crossed & resolved & within_half,
        "between_0p5dp_and_1dp_count": (
            crossed & resolved & ~within_half & within_one
        ),
        "core_beyond_1dp_count": crossed & resolved & ~within_one,
        "unresolved_crossing_count": crossed & ~resolved,
    }
    sample_times = [0.0, *sorted(set(float(value) for value in times[crossed]))]
    rows: list[dict[str, object]] = []
    for time_s in sample_times:
        reached = crossed & (times <= time_s + 1.0e-12)
        row: dict[str, object] = {
            "time_s": time_s,
            "total_first_passage_count": int(reached.sum()),
        }
        for name, mask in categories.items():
            row[name] = int((reached & mask).sum())
        row["within_1dp_count"] = int(
            row["within_0p5dp_count"]
            + row["between_0p5dp_and_1dp_count"]
        )
        for name in (
            "total_first_passage_count",
            "within_0p5dp_count",
            "within_1dp_count",
            "core_beyond_1dp_count",
            "unresolved_crossing_count",
        ):
            row[name.replace("_count", "_btc")] = (
                int(row[name]) / supplied_particle_count
            )
        if (
            int(row["within_1dp_count"])
            + int(row["core_beyond_1dp_count"])
            + int(row["unresolved_crossing_count"])
            != int(row["total_first_passage_count"])
        ):
            raise ValueError("Wall-conditioned first-passage counts do not close")
        rows.append(row)
    result = pd.DataFrame(rows)

    threshold_summary: list[dict[str, object]] = []
    count_columns = {
        "total": "total_first_passage_count",
        "within_0p5dp": "within_0p5dp_count",
        "within_1dp": "within_1dp_count",
        "core_beyond_1dp": "core_beyond_1dp_count",
    }
    for level in reporting_levels:
        required_count = max(1, int(round(level * supplied_particle_count)))
        record: dict[str, object] = {
            "btc_reporting_level": level,
            "required_first_passage_count": required_count,
        }
        for label, column in count_columns.items():
            reached = result[result[column] >= required_count]
            record[f"{label}_first_reached_time_s"] = (
                None if reached.empty else float(reached.iloc[0]["time_s"])
            )
        threshold_summary.append(record)
    summary = {
        "supplied_particle_count": supplied_particle_count,
        "terminal_total_first_passage_count": int(
            result.iloc[-1]["total_first_passage_count"]
        ),
        "terminal_within_0p5dp_count": int(
            result.iloc[-1]["within_0p5dp_count"]
        ),
        "terminal_within_1dp_count": int(result.iloc[-1]["within_1dp_count"]),
        "terminal_core_beyond_1dp_count": int(
            result.iloc[-1]["core_beyond_1dp_count"]
        ),
        "terminal_unresolved_crossing_count": int(
            result.iloc[-1]["unresolved_crossing_count"]
        ),
        "reporting_levels": threshold_summary,
        "core_btc_scope": (
            "Resolved first-crossing positions farther than 1dp from every y/z "
            "confining wall. If unresolved crossings exist this is a lower bound."
        ),
    }
    return result, summary


def plot_wall_pathways(
    passage: pd.DataFrame,
    band_table: pd.DataFrame,
    bed_diameter_m: float,
    fine_diameter_m: float,
    domain_y_m: float,
    domain_z_m: float,
    output_stem: Path,
) -> None:
    """Plot initial and outlet locations together with wall-band fractions."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "legend.frameon": False,
        }
    )
    crossed = passage["crossed_outlet"].astype(bool)
    resolved = passage["first_crossing_position_resolved"].astype(bool)
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.15))

    ax = axes[0]
    ax.axhspan(
        0.0,
        1.0,
        color="#DCEEF0",
        alpha=0.65,
        linewidth=0.0,
    )
    ax.axhspan(
        domain_z_m / bed_diameter_m - 1.0,
        domain_z_m / bed_diameter_m,
        color="#DCEEF0",
        alpha=0.65,
        linewidth=0.0,
    )
    ax.axvspan(0.0, 1.0, color="#DCEEF0", alpha=0.65, linewidth=0.0)
    ax.axvspan(
        domain_y_m / bed_diameter_m - 1.0,
        domain_y_m / bed_diameter_m,
        color="#DCEEF0",
        alpha=0.65,
        linewidth=0.0,
    )
    ax.scatter(
        passage["first_observed_y_m"] / bed_diameter_m,
        passage["first_observed_z_m"] / bed_diameter_m,
        s=5,
        color=COLORS["all_initial"],
        alpha=0.30,
        linewidths=0.0,
        label="All particles: first saved position",
        rasterized=True,
    )
    ax.scatter(
        passage.loc[crossed, "first_observed_y_m"] / bed_diameter_m,
        passage.loc[crossed, "first_observed_z_m"] / bed_diameter_m,
        s=25,
        facecolors="none",
        edgecolors=COLORS["crossed_initial"],
        linewidths=1.0,
        label="Breakthrough particles: first saved position",
    )
    ax.scatter(
        passage.loc[resolved, "first_crossing_upper_y_m"] / bed_diameter_m,
        passage.loc[resolved, "first_crossing_upper_z_m"] / bed_diameter_m,
        s=30,
        marker="^",
        color=COLORS["crossing_location"],
        edgecolors="white",
        linewidths=0.35,
        label="First saved outlet-crossing position",
    )
    ax.set(
        xlabel=r"Transverse position, $y/d_p$",
        ylabel=r"Vertical position, $z/d_p$",
        xlim=(0.0, domain_y_m / bed_diameter_m),
        ylim=(0.0, domain_z_m / bed_diameter_m),
    )
    ax.legend(loc="lower center", fontsize=7.1)

    ax = axes[1]
    groups = ("all_initial", "crossed_initial", "crossing_location")
    labels = (
        "All particles,\ninitial",
        "Breakthrough particles,\ninitial",
        "Breakthrough particles,\noutlet",
    )
    x = np.arange(len(DEFAULT_BANDS_DP), dtype=float)
    width = 0.24
    for index, (group, label) in enumerate(zip(groups, labels)):
        subset = (
            band_table[band_table["group"] == group]
            .set_index("wall_band_dp")
            .reindex(DEFAULT_BANDS_DP)
        )
        ax.bar(
            x + (index - 1) * width,
            subset["fraction_within_band"].to_numpy(dtype=float),
            width=width,
            color=COLORS[group],
            edgecolor="#30343B",
            linewidth=0.45,
            label=label,
        )
    ax.set_xticks(x, [r"$0.5d_p$", r"$1.0d_p$", r"$2.0d_p$"])
    ax.set(
        xlabel="Distance from nearest confining wall",
        ylabel="Fraction within wall band",
        ylim=(0.0, 1.05),
    )
    ax.legend(loc="upper left", fontsize=7.1)

    for label, ax in zip(("(a)", "(b)"), axes):
        ax.text(
            0.02,
            0.98,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(False)
    fig.tight_layout(w_pad=2.1)
    for suffix, options in (
        (".png", {"dpi": 500}),
        (".pdf", {}),
        (".eps", {"dpi": 600}),
    ):
        fig.savefig(output_stem.with_suffix(suffix), bbox_inches="tight", **options)
    plt.close(fig)


def strict_json_value(value: object) -> object:
    """Convert NumPy values and non-finite floats to strict JSON values."""
    if isinstance(value, dict):
        return {str(key): strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_json_value(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def file_sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest for one source file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    """Run wall-pathway decomposition for one completed transport case."""
    args = parse_args()
    analysis_dir = Path(args.analysis_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(analysis_dir / "rescue_open_transport_results.csv")
    if args.run_id is None:
        completed = results[results["status"] == "complete"]
        if completed.empty:
            raise ValueError("No completed case is available")
        selected = completed.sort_values("btc_final", ascending=False).iloc[0]
    else:
        matches = results[results["run_id"] == args.run_id]
        if len(matches) != 1:
            raise ValueError(f"Expected one summary row for {args.run_id}")
        selected = matches.iloc[0]
    run_id = str(selected["run_id"])
    passage_path = analysis_dir / "cases" / run_id / "particle_first_passage.csv"
    passage = pd.read_csv(passage_path)
    band_table, summary, details = summarize_wall_pathways(
        passage,
        bed_diameter_m=float(selected["actual_bed_particle_diameter_m"]),
        fine_diameter_m=float(selected["actual_fine_particle_diameter_m"]),
        domain_y_m=float(selected["profile_domain_y_m"]),
        domain_z_m=float(selected["profile_domain_z_m"]),
    )
    wall_btc, wall_btc_summary = build_wall_conditioned_btc_timeseries(
        passage,
        supplied_particle_count=int(selected["inserted_count_final"]),
    )
    summary.update(
        {
            "run_id": run_id,
            "source_first_passage_csv": str(passage_path.relative_to(analysis_dir)),
            "source_first_passage_sha256": file_sha256(passage_path),
            "source_transport_results_csv": "rescue_open_transport_results.csv",
            "source_transport_results_sha256": file_sha256(
                analysis_dir / "rescue_open_transport_results.csv"
            ),
            "preterminal_status": (
                "completed-case diagnostic; not a substitute for the final "
                "35-case matrix"
            ),
            "wall_conditioned_btc": wall_btc_summary,
        }
    )
    band_table.to_csv(out_dir / "wall_pathway_band_fractions.csv", index=False)
    details.to_csv(out_dir / "wall_pathway_crossing_details.csv", index=False)
    wall_btc.to_csv(out_dir / "wall_conditioned_btc_timeseries.csv", index=False)
    (out_dir / "wall_pathway_summary.json").write_text(
        json.dumps(strict_json_value(summary), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    plot_wall_pathways(
        passage,
        band_table,
        bed_diameter_m=float(selected["actual_bed_particle_diameter_m"]),
        fine_diameter_m=float(selected["actual_fine_particle_diameter_m"]),
        domain_y_m=float(selected["profile_domain_y_m"]),
        domain_z_m=float(selected["profile_domain_z_m"]),
        output_stem=out_dir / "outlet_wall_pathways",
    )
    print(f"Wrote {out_dir / 'wall_pathway_summary.json'}")


if __name__ == "__main__":
    main()
