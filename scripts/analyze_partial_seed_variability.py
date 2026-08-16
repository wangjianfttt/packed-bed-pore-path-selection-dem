#!/usr/bin/env python3
"""Compare release- and packing-seed variability at one common physical age."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_partial_common_age_matrix import (  # noqa: E402
    file_sha256,
    select_exact_frame,
    summarize_frame,
)
from analyze_open_outlet_transport import (  # noqa: E402
    read_type2_frame,
    sorted_dump_paths,
    timestep_from_name,
)

FRONT_METRICS = (
    "in_bed_x50_m",
    "in_bed_x90_m",
    "in_bed_x99_m",
    "in_bed_xmax_m",
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the seed-variability diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--analysis-time", required=True, type=float)
    parser.add_argument("--dt", type=float, default=5.0e-10)
    parser.add_argument("--bed-length", type=float, default=0.045)
    parser.add_argument("--df-over-dp", type=float, default=0.0225)
    parser.add_argument("--gas-velocity", type=float, default=2.0)
    parser.add_argument("--reference-bed-seed", type=int, default=401)
    parser.add_argument("--reference-release-seed", type=int, default=401)
    parser.add_argument(
        "--evolution",
        action="store_true",
        help="Also analyze every dump time shared by all selected repeat cases.",
    )
    parser.add_argument(
        "--supply-end-time",
        type=float,
        default=0.006,
        help="Fine-particle supply completion time used only as a plot marker (s).",
    )
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def descriptive_variability(values: pd.Series) -> dict[str, float | int | None]:
    """Return transparent small-sample spread statistics for one response."""
    array = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(array) == 0:
        return {
            "n": 0,
            "mean": None,
            "sample_sd": None,
            "coefficient_of_variation": None,
            "minimum": None,
            "maximum": None,
            "range": None,
            "relative_range": None,
        }
    mean = float(np.mean(array))
    minimum = float(np.min(array))
    maximum = float(np.max(array))
    sample_sd = float(np.std(array, ddof=1)) if len(array) > 1 else None
    return {
        "n": int(len(array)),
        "mean": mean,
        "sample_sd": sample_sd,
        "coefficient_of_variation": (
            None if sample_sd is None or mean == 0.0 else sample_sd / abs(mean)
        ),
        "minimum": minimum,
        "maximum": maximum,
        "range": maximum - minimum,
        "relative_range": None if mean == 0.0 else (maximum - minimum) / abs(mean),
    }


def leading_cohort(
    frame, bed_length_m: float, fraction: float = 0.01
) -> tuple[int | None, set[int]]:
    """Return the leading particle ID and top axial fraction inside the bed."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("leading-cohort fraction must lie in (0, 1]")
    mask = (frame.x >= 0.0) & (frame.x < bed_length_m)
    ids = frame.ids[mask].astype(int)
    x = frame.x[mask]
    if len(ids) == 0:
        return None, set()
    order = np.argsort(x)
    count = max(1, int(np.ceil(fraction * len(ids))))
    return int(ids[order[-1]]), set(ids[order[-count:]].tolist())


def leading_cohort_members(
    frame, bed_length_m: float, fraction: float = 0.01
) -> list[dict[str, float | int]]:
    """Return ranked particle members of the leading in-bed axial cohort."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("leading-cohort fraction must lie in (0, 1]")
    mask = (frame.x >= 0.0) & (frame.x < bed_length_m)
    ids = frame.ids[mask].astype(int)
    x = frame.x[mask]
    if len(ids) == 0:
        return []
    order = np.argsort(x)[::-1]
    count = max(1, int(np.ceil(fraction * len(ids))))
    return [
        {
            "particle_id": int(ids[index]),
            "axial_position_m": float(x[index]),
            "descending_axial_rank": rank,
            "cohort_size": count,
            "in_bed_population": int(len(ids)),
        }
        for rank, index in enumerate(order[:count], start=1)
    ]


def cohort_jaccard(left: set[int], right: set[int]) -> float | None:
    """Return Jaccard overlap, leaving two empty cohorts undefined."""
    union = left | right
    return None if not union else len(left & right) / len(union)


def build_persistence_table(
    history: dict[str, list[dict[str, object]]],
    selected: pd.DataFrame,
    supply_end_time_s: float,
) -> pd.DataFrame:
    """Build post-supply leader-switch and top-cohort overlap records."""
    selected_by_run = selected.set_index("run_id")
    rows = []
    for run_id, records in history.items():
        post = sorted(
            [r for r in records if float(r["elapsed_time_s"]) >= supply_end_time_s],
            key=lambda r: int(r["timestep"]),
        )
        if not post:
            continue
        first = post[0]
        previous = None
        for record in post:
            item = selected_by_run.loc[run_id]
            current_ids = set(record["cohort_ids"])
            previous_ids = set() if previous is None else set(previous["cohort_ids"])
            rows.append(
                {
                    "run_id": run_id,
                    "bed_seed": int(item["bed_seed"]),
                    "release_seed": int(item["release_seed"]),
                    "timestep": int(record["timestep"]),
                    "elapsed_time_s": float(record["elapsed_time_s"]),
                    "leader_id": record["leader_id"],
                    "cohort_size": len(current_ids),
                    "leader_changed_from_previous": (
                        None
                        if previous is None
                        else int(record["leader_id"] != previous["leader_id"])
                    ),
                    "adjacent_cohort_jaccard": (
                        None
                        if previous is None
                        else cohort_jaccard(previous_ids, current_ids)
                    ),
                    "first_post_supply_cohort_jaccard": cohort_jaccard(
                        set(first["cohort_ids"]), current_ids
                    ),
                    "same_leader_as_first_post_supply": int(
                        record["leader_id"] == first["leader_id"]
                    ),
                }
            )
            previous = record
    return pd.DataFrame(rows).sort_values(["run_id", "timestep"])


def summarize_persistence_groups(
    persistence: pd.DataFrame,
    reference_bed_seed: int,
    reference_release_seed: int,
) -> dict[str, object]:
    """Summarize leader persistence at case level for the two repeat groups."""
    run_rows = []
    for run_id, group in persistence.groupby("run_id"):
        group = group.sort_values("timestep")
        adjacent = pd.to_numeric(
            group["adjacent_cohort_jaccard"], errors="coerce"
        ).dropna()
        run_rows.append(
            {
                "run_id": run_id,
                "bed_seed": int(group.iloc[0]["bed_seed"]),
                "release_seed": int(group.iloc[0]["release_seed"]),
                "post_supply_interval_count": int(max(0, len(group) - 1)),
                "leader_switch_count": int(
                    pd.to_numeric(
                        group["leader_changed_from_previous"], errors="coerce"
                    )
                    .fillna(0)
                    .sum()
                ),
                "median_adjacent_cohort_jaccard": (
                    None if adjacent.empty else float(adjacent.median())
                ),
                "first_to_final_cohort_jaccard": float(
                    group.iloc[-1]["first_post_supply_cohort_jaccard"]
                ),
                "same_leader_first_to_final": bool(
                    group.iloc[-1]["same_leader_as_first_post_supply"]
                ),
            }
        )
    runs = pd.DataFrame(run_rows)
    output: dict[str, object] = {"runs": run_rows}
    masks = {
        "release_seed": runs["bed_seed"] == reference_bed_seed,
        "packing_seed": runs["release_seed"] == reference_release_seed,
    }
    for source, mask in masks.items():
        group = runs[mask]
        output[source] = {
            "case_count": int(len(group)),
            "median_leader_switch_count": float(
                group["leader_switch_count"].median()
            ),
            "leader_switch_count_range": [
                int(group["leader_switch_count"].min()),
                int(group["leader_switch_count"].max()),
            ],
            "median_adjacent_cohort_jaccard": float(
                group["median_adjacent_cohort_jaccard"].median()
            ),
            "median_first_to_final_cohort_jaccard": float(
                group["first_to_final_cohort_jaccard"].median()
            ),
            "same_leader_first_to_final_fraction": float(
                group["same_leader_first_to_final"].mean()
            ),
        }
    return output


def summarize_seed_groups(
    table: pd.DataFrame,
    reference_bed_seed: int,
    reference_release_seed: int,
) -> dict[str, object]:
    """Separate release repeats from independent packed-bed repeats."""
    release = table[table["bed_seed"] == reference_bed_seed].copy()
    packing = table[table["release_seed"] == reference_release_seed].copy()
    if len(release) < 2 or release["release_seed"].nunique() != len(release):
        raise ValueError("release-seed comparison requires distinct release seeds on one bed")
    if len(packing) < 2 or packing["bed_seed"].nunique() != len(packing):
        raise ValueError("packing-seed comparison requires distinct beds for one release seed")
    groups = {"release_seed": release, "packing_seed": packing}
    output: dict[str, object] = {}
    for name, group in groups.items():
        metrics = {
            metric: descriptive_variability(group[metric]) for metric in FRONT_METRICS
        }
        x90_range = metrics["in_bed_x90_m"]["relative_range"]
        xmax_range = metrics["in_bed_xmax_m"]["relative_range"]
        output[name] = {
            "case_count": int(len(group)),
            "bed_seeds": sorted(group["bed_seed"].astype(int).unique().tolist()),
            "release_seeds": sorted(group["release_seed"].astype(int).unique().tolist()),
            "metrics": metrics,
            "leading_front_relative_range_exceeds_x90": bool(
                x90_range is not None and xmax_range is not None and xmax_range > x90_range
            ),
        }
    return output


def select_central_repeats(manifest: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Return all manifest rows at the requested size and gas velocity."""
    selected = manifest[
        np.isclose(manifest["df_over_dp"].astype(float), args.df_over_dp)
        & np.isclose(manifest["gas_velocity_m_s"].astype(float), args.gas_velocity)
    ].copy()
    if selected.empty:
        raise ValueError("manifest has no cases at the requested central condition")
    return selected


def analyze(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, object]]:
    """Read exact-age repeat frames and return case and group summaries."""
    if args.analysis_time < 0.0 or args.dt <= 0.0:
        raise ValueError("analysis time must be nonnegative and dt must be positive")
    target_float = args.analysis_time / args.dt
    target_step = int(round(target_float))
    if not np.isclose(target_float, target_step, rtol=0.0, atol=1.0e-6):
        raise ValueError("analysis time must correspond to an integer DEM timestep")
    manifest_path = Path(args.manifest).resolve()
    project_root = Path(args.project_root).resolve()
    manifest = pd.read_csv(manifest_path)
    selected = select_central_repeats(manifest, args)
    rows = []
    for item in selected.itertuples(index=False):
        case_dir = project_root / str(item.case_dir)
        source_path, frame = select_exact_frame(case_dir, target_step)
        rows.append(
            {
                "run_id": str(item.run_id),
                "df_over_dp": float(item.df_over_dp),
                "gas_velocity_m_s": float(item.gas_velocity_m_s),
                "bed_seed": int(item.bed_seed),
                "release_seed": int(item.release_seed),
                "analysis_time_s": args.analysis_time,
                "timestep": target_step,
                "source_dump": str(source_path),
                "source_dump_sha256": file_sha256(source_path),
                **summarize_frame(frame, args.bed_length),
            }
        )
    table = pd.DataFrame(rows).sort_values(["bed_seed", "release_seed"])
    groups = summarize_seed_groups(
        table, args.reference_bed_seed, args.reference_release_seed
    )
    summary = {
        "status": "diagnostic_only_not_terminal",
        "scope": (
            "Small-sample common-age seed diagnostic; not terminal BTC uncertainty, "
            "not an independent-particle confidence interval, and not eligible for "
            "automatic manuscript claims."
        ),
        "analysis_time_s": args.analysis_time,
        "target_step": target_step,
        "df_over_dp": args.df_over_dp,
        "gas_velocity_m_s": args.gas_velocity,
        "case_count": int(len(table)),
        "all_particle_counts_equal_3000": bool(
            (table["observed_particle_count"] == 3000).all()
        ),
        "all_region_counts_close": bool(
            (
                table["upstream_count"]
                + table["in_bed_count"]
                + table["downstream_count"]
                == table["observed_particle_count"]
            ).all()
        ),
        "seed_groups": groups,
        "manifest": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
    }
    return table, summary


def build_seed_evolution(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Read all exact dump steps shared by the selected repeat cases."""
    if args.supply_end_time < 0.0:
        raise ValueError("supply-end time must be nonnegative")
    target_float = args.analysis_time / args.dt
    target_step = int(round(target_float))
    if not np.isclose(target_float, target_step, rtol=0.0, atol=1.0e-6):
        raise ValueError("analysis time must correspond to an integer DEM timestep")
    manifest = pd.read_csv(args.manifest)
    selected = select_central_repeats(manifest, args)
    project_root = Path(args.project_root).resolve()
    path_maps: dict[str, dict[int, Path]] = {}
    common_steps: set[int] | None = None
    for item in selected.itertuples(index=False):
        case_dir = project_root / str(item.case_dir)
        mapping = {
            timestep_from_name(path): path for path in sorted_dump_paths(case_dir)
        }
        path_maps[str(item.run_id)] = mapping
        available = {step for step in mapping if step <= target_step}
        common_steps = available if common_steps is None else common_steps & available
    steps = sorted(common_steps or set())
    if not steps or target_step not in steps:
        raise ValueError("requested endpoint is not an exact dump time shared by all repeats")

    rows = []
    cohort_history: dict[str, list[dict[str, object]]] = {
        str(run_id): [] for run_id in selected["run_id"]
    }
    membership_rows = []
    selected_by_run = selected.set_index("run_id")
    for step in steps:
        for run_id, mapping in path_maps.items():
            item = selected_by_run.loc[run_id]
            source_path = mapping[step]
            frame = read_type2_frame(source_path)
            leader_id, cohort_ids = leading_cohort(frame, args.bed_length)
            for member in leading_cohort_members(frame, args.bed_length):
                membership_rows.append(
                    {
                        "run_id": run_id,
                        "bed_seed": int(item["bed_seed"]),
                        "release_seed": int(item["release_seed"]),
                        "timestep": step,
                        "elapsed_time_s": step * args.dt,
                        **member,
                    }
                )
            cohort_history[run_id].append(
                {
                    "timestep": step,
                    "elapsed_time_s": step * args.dt,
                    "leader_id": leader_id,
                    "cohort_ids": cohort_ids,
                }
            )
            rows.append(
                {
                    "run_id": run_id,
                    "bed_seed": int(item["bed_seed"]),
                    "release_seed": int(item["release_seed"]),
                    "timestep": step,
                    "elapsed_time_s": step * args.dt,
                    "source_dump": str(source_path),
                    "source_dump_sha256": file_sha256(source_path),
                    **summarize_frame(frame, args.bed_length),
                }
            )
    cases = pd.DataFrame(rows).sort_values(
        ["timestep", "bed_seed", "release_seed"]
    )
    metrics_rows = []
    for (step, time_s), group in cases.groupby(["timestep", "elapsed_time_s"]):
        groups = summarize_seed_groups(
            group, args.reference_bed_seed, args.reference_release_seed
        )
        for seed_source, source_result in groups.items():
            for metric, values in source_result["metrics"].items():
                metrics_rows.append(
                    {
                        "timestep": int(step),
                        "elapsed_time_s": float(time_s),
                        "seed_source": seed_source,
                        "metric": metric,
                        **values,
                    }
                )
    metrics = pd.DataFrame(metrics_rows).sort_values(
        ["seed_source", "metric", "timestep"]
    )
    persistence = build_persistence_table(
        cohort_history, selected, args.supply_end_time
    )
    membership = pd.DataFrame(membership_rows).sort_values(
        ["run_id", "timestep", "descending_axial_rank"]
    )
    post_supply: dict[str, dict[str, object]] = {}
    for seed_source in ("release_seed", "packing_seed"):
        post_supply[seed_source] = {}
        for metric in FRONT_METRICS:
            curve = metrics[
                (metrics["seed_source"] == seed_source)
                & (metrics["metric"] == metric)
                & (metrics["elapsed_time_s"] >= args.supply_end_time)
            ].dropna(subset=["coefficient_of_variation"])
            if curve.empty:
                post_supply[seed_source][metric] = None
                continue
            maximum = curve.loc[curve["coefficient_of_variation"].idxmax()]
            final = curve.sort_values("elapsed_time_s").iloc[-1]
            post_supply[seed_source][metric] = {
                "maximum_coefficient_of_variation": float(
                    maximum["coefficient_of_variation"]
                ),
                "maximum_time_s": float(maximum["elapsed_time_s"]),
                "final_coefficient_of_variation": float(
                    final["coefficient_of_variation"]
                ),
            }
    metadata = {
        "status": "diagnostic_only_not_terminal",
        "common_step_count": len(steps),
        "first_common_step": int(steps[0]),
        "last_common_step": int(steps[-1]),
        "first_common_time_s": float(steps[0] * args.dt),
        "last_common_time_s": float(steps[-1] * args.dt),
        "supply_end_time_s": args.supply_end_time,
        "case_count": int(len(selected)),
        "all_region_counts_close": bool(
            (
                cases["upstream_count"]
                + cases["in_bed_count"]
                + cases["downstream_count"]
                == cases["observed_particle_count"]
            ).all()
        ),
        "any_downstream_particle_observed": bool((cases["downstream_count"] > 0).any()),
        "post_supply_variability": post_supply,
        "leading_one_percent_persistence": summarize_persistence_groups(
            persistence, args.reference_bed_seed, args.reference_release_seed
        ),
    }
    return cases, metrics, persistence, membership, metadata


def plot_seed_evolution(
    metrics: pd.DataFrame,
    out_dir: Path,
    supply_end_time_s: float,
) -> None:
    """Plot the evolution of x90 and leading-front coefficients of variation."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
    labels = {"release_seed": "Release seeds", "packing_seed": "Packed-bed seeds"}
    styles = {
        "in_bed_x90_m": ("#0072B2", "o", r"$x_{90}$"),
        "in_bed_xmax_m": ("#D55E00", "s", r"$x_{\max}$"),
    }
    for panel, seed_source in enumerate(("release_seed", "packing_seed")):
        subset = metrics[metrics["seed_source"] == seed_source]
        for metric, (color, marker, label) in styles.items():
            curve = subset[subset["metric"] == metric].dropna(
                subset=["coefficient_of_variation"]
            )
            axes[panel].plot(
                1000.0 * curve["elapsed_time_s"].to_numpy(dtype=float),
                100.0
                * curve["coefficient_of_variation"].to_numpy(dtype=float),
                color=color,
                marker=marker,
                markersize=4,
                linewidth=1.15,
                label=label,
            )
        axes[panel].axvline(
            1000.0 * supply_end_time_s,
            color="#555555",
            linestyle="--",
            linewidth=0.9,
            label="Supply complete",
        )
        axes[panel].set_xlabel("Elapsed time (ms)")
        axes[panel].set_ylabel("Coefficient of variation (%)")
        axes[panel].set_title(labels[seed_source])
        axes[panel].text(
            0.02,
            0.98,
            f"({chr(97 + panel)})",
            transform=axes[panel].transAxes,
            va="top",
            ha="left",
            fontweight="bold",
        )
        axes[panel].spines["top"].set_visible(False)
        axes[panel].spines["right"].set_visible(False)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
    )
    fig.suptitle("Evolution of nonterminal seed variability", y=0.97)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.24, top=0.78, wspace=0.28)
    for suffix, kwargs in (("pdf", {}), ("eps", {"format": "eps"}), ("png", {"dpi": 500})):
        fig.savefig(out_dir / f"partial_seed_variability_evolution.{suffix}", **kwargs)
    plt.close(fig)


def plot_cohort_persistence(
    persistence: pd.DataFrame,
    out_dir: Path,
    reference_bed_seed: int,
    reference_release_seed: int,
) -> None:
    """Plot gradual exchange of the leading one-percent particle cohort."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
    panels = (
        (persistence["bed_seed"] == reference_bed_seed, "Release seeds"),
        (persistence["release_seed"] == reference_release_seed, "Packed-bed seeds"),
    )
    styles = {
        "adjacent_cohort_jaccard": ("#009E73", "o", "Adjacent-time overlap"),
        "first_post_supply_cohort_jaccard": (
            "#CC79A7",
            "s",
            "First-to-current overlap",
        ),
    }
    for panel, (mask, title) in enumerate(panels):
        subset = persistence[mask]
        for metric, (color, marker, label) in styles.items():
            grouped = (
                subset.groupby("elapsed_time_s")[metric]
                .median()
                .dropna()
                .sort_index()
            )
            axes[panel].plot(
                1000.0 * grouped.index.to_numpy(dtype=float),
                grouped.to_numpy(dtype=float),
                color=color,
                marker=marker,
                markersize=4,
                linewidth=1.15,
                label=label,
            )
        axes[panel].set_xlabel("Elapsed time (ms)")
        axes[panel].set_ylabel("Leading-cohort Jaccard overlap")
        axes[panel].set_ylim(-0.03, 1.03)
        axes[panel].set_title(title)
        axes[panel].text(
            0.02,
            0.98,
            f"({chr(97 + panel)})",
            transform=axes[panel].transAxes,
            va="top",
            ha="left",
            fontweight="bold",
        )
        axes[panel].spines["top"].set_visible(False)
        axes[panel].spines["right"].set_visible(False)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
    )
    fig.suptitle("Persistence of the leading 1% particle cohort", y=0.97)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.24, top=0.78, wspace=0.28)
    for suffix, kwargs in (("pdf", {}), ("eps", {"format": "eps"}), ("png", {"dpi": 500})):
        fig.savefig(out_dir / f"partial_leading_cohort_persistence.{suffix}", **kwargs)
    plt.close(fig)


def plot_seed_variability(
    table: pd.DataFrame,
    out_dir: Path,
    time_s: float,
    reference_bed_seed: int,
    reference_release_seed: int,
) -> None:
    """Plot x90 and leading-front values for release and packing repeats."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    panels = (
        (
            table[table["bed_seed"] == reference_bed_seed],
            "release_seed",
            "Release seed",
        ),
        (
            table[table["release_seed"] == reference_release_seed],
            "bed_seed",
            "Packed-bed seed",
        ),
    )
    colors = {"in_bed_x90_m": "#0072B2", "in_bed_xmax_m": "#D55E00"}
    labels = {"in_bed_x90_m": r"$x_{90}$", "in_bed_xmax_m": r"$x_{\max}$"}
    for panel, (group, seed_column, xlabel) in enumerate(panels):
        group = group.sort_values(seed_column)
        x = np.arange(len(group))
        for offset, metric in ((-0.09, "in_bed_x90_m"), (0.09, "in_bed_xmax_m")):
            axes[panel].scatter(
                x + offset,
                1000.0 * group[metric],
                s=36,
                color=colors[metric],
                edgecolor="white",
                linewidth=0.5,
                label=labels[metric],
                zorder=3,
            )
        axes[panel].set_xticks(x, labels=group[seed_column].astype(int).astype(str))
        axes[panel].set_xlabel(xlabel)
        axes[panel].set_ylabel("Axial position (mm)")
        axes[panel].text(
            0.02,
            0.98,
            f"({chr(97 + panel)})",
            transform=axes[panel].transAxes,
            va="top",
            ha="left",
            fontweight="bold",
        )
        axes[panel].legend(frameon=False, loc="best")
        axes[panel].spines["top"].set_visible(False)
        axes[panel].spines["right"].set_visible(False)
    fig.suptitle(f"Nonterminal seed diagnostic at {1000.0 * time_s:.2f} ms")
    for suffix, kwargs in (("pdf", {}), ("eps", {"format": "eps"}), ("png", {"dpi": 500})):
        fig.savefig(out_dir / f"partial_seed_variability.{suffix}", **kwargs)
    plt.close(fig)


def main() -> int:
    """Run the seed diagnostic and save tables, metadata and figures."""
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    table, summary = analyze(args)
    if args.evolution:
        cases, metrics, persistence, membership, evolution = build_seed_evolution(args)
        cases.to_csv(out_dir / "partial_seed_evolution_cases.csv", index=False)
        metrics.to_csv(out_dir / "partial_seed_evolution_metrics.csv", index=False)
        persistence.to_csv(
            out_dir / "partial_leading_cohort_persistence.csv", index=False
        )
        membership.to_csv(
            out_dir / "partial_leading_cohort_membership.csv", index=False
        )
        plot_seed_evolution(metrics, out_dir, args.supply_end_time)
        plot_cohort_persistence(
            persistence,
            out_dir,
            args.reference_bed_seed,
            args.reference_release_seed,
        )
        summary["evolution"] = evolution
    table.to_csv(out_dir / "partial_seed_variability.csv", index=False)
    (out_dir / "partial_seed_variability_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_seed_variability(
        table,
        out_dir,
        args.analysis_time,
        args.reference_bed_seed,
        args.reference_release_seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
