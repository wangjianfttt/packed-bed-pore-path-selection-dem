#!/usr/bin/env python3
"""Compare dynamic- and frozen-bed dispersion at matched DEM timesteps."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9,
        "axes.linewidth": 0.75,
        "lines.linewidth": 1.1,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


STEP_RE = re.compile(r"_fine_(\d+)\.dump$")


def read_single_dump(path: Path) -> pd.DataFrame:
    """Read one LIGGGHTS custom dump containing a single saved timestep."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 9 or not lines[8].startswith("ITEM: ATOMS "):
        raise ValueError(f"Unsupported or incomplete dump: {path}")
    columns = lines[8].split()[2:]
    required = {"id", "x", "y", "z"}
    if not required.issubset(columns):
        raise ValueError(f"Dump lacks required columns {sorted(required)}: {path}")
    rows = [line.split() for line in lines[9:] if line.strip()]
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame = frame.astype({column: float for column in columns})
    frame["id"] = frame["id"].astype(int)
    return frame


def indexed_dumps(case_dir: Path, run_id: str) -> dict[int, Path]:
    """Return available fine-particle dumps indexed by timestep."""
    indexed: dict[int, Path] = {}
    for path in case_dir.glob(f"{run_id}_fine_*.dump"):
        match = STEP_RE.search(path.name)
        if match:
            indexed[int(match.group(1))] = path
    if not indexed:
        raise FileNotFoundError(f"No fine-particle dumps found in {case_dir}")
    return indexed


def summarize_matched_frames(
    frozen: pd.DataFrame,
    dynamic: pd.DataFrame,
    *,
    timestep: int,
    insertion_final_step: int,
    dt_s: float,
    bed_top_m: float,
    deep_plane_m: float,
    bed_particle_diameter_m: float,
) -> dict[str, float | int]:
    """Calculate distribution and particle-matched differences for two frames."""
    if dt_s <= 0.0 or bed_particle_diameter_m <= 0.0 or timestep < insertion_final_step:
        raise ValueError("Timestep must be post-feed and dt_s must be positive.")
    if frozen.empty or dynamic.empty:
        raise ValueError("Both matched frames must contain particles.")

    def augment(frame: pd.DataFrame) -> pd.DataFrame:
        result = frame[["id", "x", "y", "z"]].copy()
        result["radius_m"] = np.hypot(result["x"], result["y"])
        return result

    f = augment(frozen)
    d = augment(dynamic)
    paired = f.merge(d, on="id", suffixes=("_frozen", "_dynamic"), validate="one_to_one")
    if paired.empty:
        raise ValueError("Dynamic and frozen frames contain no common particle IDs.")

    lateral_separation = np.hypot(
        paired["x_dynamic"] - paired["x_frozen"],
        paired["y_dynamic"] - paired["y_frozen"],
    )
    axial_separation = paired["z_dynamic"] - paired["z_frozen"]
    radial_f = f["radius_m"].to_numpy(dtype=float)
    radial_d = d["radius_m"].to_numpy(dtype=float)

    row: dict[str, float | int] = {
        "timestep": timestep,
        "post_feed_age_s": (timestep - insertion_final_step) * dt_s,
        "particle_count": len(paired),
        "frozen_particle_count": len(f),
        "dynamic_particle_count": len(d),
        "matched_particle_count": len(paired),
        "frozen_only_particle_count": len(f) - len(paired),
        "dynamic_only_particle_count": len(d) - len(paired),
        "bed_top_m": bed_top_m,
        "deep_plane_m": deep_plane_m,
        "radial_wasserstein_dynamic_vs_frozen_mm": float(
            wasserstein_distance(radial_d, radial_f) * 1e3
        ),
        "paired_lateral_separation_median_mm": float(np.median(lateral_separation) * 1e3),
        "paired_lateral_separation_q90_mm": float(np.quantile(lateral_separation, 0.90) * 1e3),
        "dynamic_minus_frozen_axial_position_mean_mm": float(np.mean(axial_separation) * 1e3),
        "dynamic_minus_frozen_axial_position_median_mm": float(np.median(axial_separation) * 1e3),
    }
    row["radial_wasserstein_dynamic_vs_frozen_over_dp"] = (
        float(row["radial_wasserstein_dynamic_vs_frozen_mm"]) * 1e-3
        / bed_particle_diameter_m
    )
    row["paired_lateral_separation_median_over_dp"] = (
        float(row["paired_lateral_separation_median_mm"]) * 1e-3
        / bed_particle_diameter_m
    )
    row["paired_lateral_separation_q90_over_dp"] = (
        float(row["paired_lateral_separation_q90_mm"]) * 1e-3
        / bed_particle_diameter_m
    )
    for label, frame in (("frozen", f), ("dynamic", d)):
        radius = frame["radius_m"].to_numpy(dtype=float)
        z = frame["z"].to_numpy(dtype=float)
        row.update(
            {
                f"{label}_radial_mean_mm": float(np.mean(radius) * 1e3),
                f"{label}_radial_q50_mm": float(np.quantile(radius, 0.50) * 1e3),
                f"{label}_radial_q90_mm": float(np.quantile(radius, 0.90) * 1e3),
                f"{label}_radial_q99_mm": float(np.quantile(radius, 0.99) * 1e3),
                f"{label}_axial_q01_mm": float(np.quantile(z, 0.01) * 1e3),
                f"{label}_axial_q10_mm": float(np.quantile(z, 0.10) * 1e3),
                f"{label}_axial_median_mm": float(np.median(z) * 1e3),
                f"{label}_below_bed_top_count": int(np.count_nonzero(z < bed_top_m)),
                f"{label}_below_deep_plane_count": int(np.count_nonzero(z < deep_plane_m)),
            }
        )
    return row


def analyze_case_pair(
    frozen_dir: Path,
    dynamic_dir: Path,
    frozen_run_id: str,
    dynamic_run_id: str,
    *,
    insertion_final_step: int,
    dt_s: float,
    bed_top_m: float,
    deep_plane_m: float,
    bed_particle_diameter_m: float,
) -> pd.DataFrame:
    """Analyze every common post-feed dump from a matched case pair."""
    frozen_dumps = indexed_dumps(frozen_dir, frozen_run_id)
    dynamic_dumps = indexed_dumps(dynamic_dir, dynamic_run_id)
    common_steps = sorted(
        step
        for step in set(frozen_dumps).intersection(dynamic_dumps)
        if step >= insertion_final_step
    )
    if not common_steps:
        raise ValueError("No common post-feed dump timestep is available.")
    rows = [
        summarize_matched_frames(
            read_single_dump(frozen_dumps[step]),
            read_single_dump(dynamic_dumps[step]),
            timestep=step,
            insertion_final_step=insertion_final_step,
            dt_s=dt_s,
            bed_top_m=bed_top_m,
            deep_plane_m=deep_plane_m,
            bed_particle_diameter_m=bed_particle_diameter_m,
        )
        for step in common_steps
    ]
    return pd.DataFrame(rows)


def summarize_late_trends(metrics: pd.DataFrame, n_frames: int = 20) -> dict[str, object]:
    """Report recent changes in ensemble spread and particle-matched separation."""
    columns = (
        "radial_wasserstein_dynamic_vs_frozen_over_dp",
        "paired_lateral_separation_median_over_dp",
        "paired_lateral_separation_q90_over_dp",
        "dynamic_minus_frozen_axial_position_median_mm",
    )
    required = {"post_feed_age_s", *columns}
    missing = required.difference(metrics.columns)
    if missing:
        raise ValueError(f"Transient metrics lack columns: {sorted(missing)}")
    if n_frames < 2:
        raise ValueError("n_frames must be at least two")
    ordered = metrics.sort_values("post_feed_age_s").tail(n_frames)
    if len(ordered) < 2:
        return {"status": "insufficient_common_frames", "frame_count": len(ordered)}
    age = ordered["post_feed_age_s"].to_numpy(dtype=float)
    if not np.isfinite(age).all() or np.ptp(age) <= 0.0:
        raise ValueError("Late-window ages must be finite and increasing")
    result: dict[str, object] = {
        "status": "descriptive_running_window",
        "frame_count": int(len(ordered)),
        "start_post_feed_age_s": float(age[0]),
        "end_post_feed_age_s": float(age[-1]),
    }
    for column in columns:
        values = ordered[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in {column}")
        result[column] = {
            "start": float(values[0]),
            "end": float(values[-1]),
            "change": float(values[-1] - values[0]),
            "linear_slope_per_s": float(np.polyfit(age, values, 1)[0]),
        }
    result["interpretation"] = (
        "Recent transient changes only; terminal bed-treatment sensitivity requires "
        "completed collection profiles."
    )
    return result


def summarize_common_horizon_first_passage(
    frozen_events: pd.DataFrame,
    dynamic_events: pd.DataFrame,
    *,
    cutoff_step: int,
    insertion_final_step: int,
    dt_s: float,
    inserted_particles: int,
    bed_particle_diameter_m: float,
) -> dict[str, float | int]:
    """Compare outlet first-passage events at the latest common saved timestep."""
    required = {"particle_id", "crossing_step", "crossing_radius_m"}
    for label, events in (("frozen", frozen_events), ("dynamic", dynamic_events)):
        missing = required.difference(events.columns)
        if missing:
            raise ValueError(f"{label} first-passage events lack {sorted(missing)}")
        if events["particle_id"].duplicated().any():
            raise ValueError(f"{label} first-passage events contain duplicate particle IDs")
    if cutoff_step < insertion_final_step or dt_s <= 0.0:
        raise ValueError("Common cutoff must be post-feed and dt_s must be positive")
    if inserted_particles <= 0 or bed_particle_diameter_m <= 0.0:
        raise ValueError("Particle count and bed-particle diameter must be positive")

    def truncate(events: pd.DataFrame) -> pd.DataFrame:
        selected = events.loc[events["crossing_step"] <= cutoff_step].copy()
        selected["particle_id"] = selected["particle_id"].astype(int)
        return selected.set_index("particle_id", drop=False)

    frozen = truncate(frozen_events)
    dynamic = truncate(dynamic_events)
    frozen_ids = set(frozen.index)
    dynamic_ids = set(dynamic.index)
    common_ids = sorted(frozen_ids & dynamic_ids)
    union_ids = frozen_ids | dynamic_ids

    radius_wasserstein = float("nan")
    if len(frozen) and len(dynamic):
        radius_wasserstein = float(
            wasserstein_distance(
                frozen["crossing_radius_m"], dynamic["crossing_radius_m"]
            )
        )
    time_difference_median = float("nan")
    if common_ids:
        differences = (
            dynamic.loc[common_ids, "crossing_step"].to_numpy(dtype=float)
            - frozen.loc[common_ids, "crossing_step"].to_numpy(dtype=float)
        ) * dt_s
        time_difference_median = float(np.median(differences))

    def elapsed_statistics(events: pd.DataFrame) -> tuple[float, float]:
        if events.empty:
            return float("nan"), float("nan")
        elapsed = (
            events["crossing_step"].to_numpy(dtype=float) - insertion_final_step
        ) * dt_s
        return float(np.min(elapsed)), float(np.median(elapsed))

    frozen_first, frozen_median = elapsed_statistics(frozen)
    dynamic_first, dynamic_median = elapsed_statistics(dynamic)
    return {
        "common_cutoff_step": int(cutoff_step),
        "common_post_feed_age_s": float(
            (cutoff_step - insertion_final_step) * dt_s
        ),
        "frozen_crossed_count": int(len(frozen)),
        "dynamic_crossed_count": int(len(dynamic)),
        "frozen_crossing_fraction": float(len(frozen) / inserted_particles),
        "dynamic_crossing_fraction": float(len(dynamic) / inserted_particles),
        "common_crossed_particle_count": int(len(common_ids)),
        "frozen_only_crossed_particle_count": int(len(frozen_ids - dynamic_ids)),
        "dynamic_only_crossed_particle_count": int(len(dynamic_ids - frozen_ids)),
        "crossed_particle_set_jaccard": float(
            len(common_ids) / len(union_ids) if union_ids else 1.0
        ),
        "frozen_first_crossing_post_feed_s": frozen_first,
        "dynamic_first_crossing_post_feed_s": dynamic_first,
        "frozen_median_crossing_post_feed_s": frozen_median,
        "dynamic_median_crossing_post_feed_s": dynamic_median,
        "shared_particle_dynamic_minus_frozen_crossing_time_median_s": (
            time_difference_median
        ),
        "crossing_radius_wasserstein_mm": float(radius_wasserstein * 1.0e3),
        "crossing_radius_wasserstein_over_dp": float(
            radius_wasserstein / bed_particle_diameter_m
        ),
    }


def paired_first_passage_bootstrap(
    frozen_events: pd.DataFrame,
    dynamic_events: pd.DataFrame,
    *,
    cutoff_step: int,
    dt_s: float,
    inserted_particles: int,
    n_resamples: int = 2000,
    seed: int = 401,
) -> dict[str, object]:
    """Bootstrap paired crossing-state differences at one common horizon.

    The four particle-ID states (crossed in both, frozen only, dynamic only,
    and neither) are resampled as one multinomial population. Crossing-time
    differences are resampled only among IDs that crossed in both cases.
    These intervals quantify finite-particle sampling, not variation among
    independently prepared beds.
    """
    required = {"particle_id", "crossing_step"}
    for label, events in (("frozen", frozen_events), ("dynamic", dynamic_events)):
        missing = required.difference(events.columns)
        if missing:
            raise ValueError(f"{label} first-passage events lack {sorted(missing)}")
        if events["particle_id"].duplicated().any():
            raise ValueError(f"{label} first-passage events contain duplicate particle IDs")
    if cutoff_step < 0 or dt_s <= 0.0 or inserted_particles <= 0:
        raise ValueError("Bootstrap horizon, timestep and particle count are invalid")
    if n_resamples < 100:
        raise ValueError("At least 100 bootstrap resamples are required")

    def truncate(events: pd.DataFrame) -> pd.DataFrame:
        selected = events.loc[events["crossing_step"] <= cutoff_step].copy()
        selected["particle_id"] = selected["particle_id"].astype(int)
        return selected.set_index("particle_id", drop=False)

    frozen = truncate(frozen_events)
    dynamic = truncate(dynamic_events)
    frozen_ids = set(frozen.index)
    dynamic_ids = set(dynamic.index)
    common_ids = sorted(frozen_ids & dynamic_ids)
    counts = np.asarray(
        [
            len(common_ids),
            len(frozen_ids - dynamic_ids),
            len(dynamic_ids - frozen_ids),
            inserted_particles - len(frozen_ids | dynamic_ids),
        ],
        dtype=int,
    )
    if np.any(counts < 0) or int(counts.sum()) != inserted_particles:
        raise ValueError("Paired crossing-state counts do not close")

    rng = np.random.default_rng(seed)
    draws = rng.multinomial(
        inserted_particles,
        counts / inserted_particles,
        size=n_resamples,
    )
    delta = (draws[:, 2] - draws[:, 1]) / inserted_particles
    union = draws[:, :3].sum(axis=1)
    jaccard = np.divide(
        draws[:, 0],
        union,
        out=np.ones(n_resamples, dtype=float),
        where=union > 0,
    )

    def interval(values: np.ndarray) -> dict[str, float]:
        return {
            "median": float(np.median(values)),
            "ci95_lower": float(np.quantile(values, 0.025)),
            "ci95_upper": float(np.quantile(values, 0.975)),
        }

    result: dict[str, object] = {
        "resamples": int(n_resamples),
        "seed": int(seed),
        "inserted_particles": int(inserted_particles),
        "paired_state_counts": {
            "crossed_both": int(counts[0]),
            "frozen_only": int(counts[1]),
            "dynamic_only": int(counts[2]),
            "neither": int(counts[3]),
        },
        "dynamic_minus_frozen_crossing_fraction": {
            "observed": float((counts[2] - counts[1]) / inserted_particles),
            **interval(delta),
        },
        "crossed_particle_set_jaccard": {
            "observed": float(counts[0] / counts[:3].sum())
            if counts[:3].sum()
            else 1.0,
            **interval(jaccard),
        },
        "interpretation_scope": (
            "Paired finite-particle uncertainty at one common horizon; this is "
            "not uncertainty among independently prepared packed beds."
        ),
    }
    if common_ids:
        differences = (
            dynamic.loc[common_ids, "crossing_step"].to_numpy(dtype=float)
            - frozen.loc[common_ids, "crossing_step"].to_numpy(dtype=float)
        ) * dt_s
        indices = rng.integers(
            0,
            len(differences),
            size=(n_resamples, len(differences)),
        )
        medians = np.median(differences[indices], axis=1)
        result["shared_particle_crossing_time_difference_s"] = {
            "observed_median": float(np.median(differences)),
            **interval(medians),
            "conditioning": "particle IDs that crossed in both calculations",
        }
    else:
        result["shared_particle_crossing_time_difference_s"] = None
    return result


def plot_transient_comparison(metrics: pd.DataFrame, out: Path) -> None:
    """Save a colorblind-safe, print-compatible transient comparison figure."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True)
    age = metrics["post_feed_age_s"].to_numpy(dtype=float)
    styles = (
        ("frozen", "#2F5597", "-", "o"),
        ("dynamic", "#009E73", "--", "s"),
    )
    marker_interval = max(1, len(age) // 6)
    for label, color, line, marker in styles:
        radial_q90 = metrics[f"{label}_radial_q90_mm"].to_numpy(dtype=float)
        axial_q10 = metrics[f"{label}_axial_q10_mm"].to_numpy(dtype=float)
        axes[0].plot(
            age, radial_q90, color=color, linestyle=line, marker=marker,
            markevery=marker_interval, linewidth=1.1, markersize=3, label=label,
        )
        axes[1].plot(
            age, axial_q10, color=color, linestyle=line, marker=marker,
            markevery=marker_interval, linewidth=1.1, markersize=3, label=label,
        )
    lateral_median = metrics["paired_lateral_separation_median_mm"].to_numpy(dtype=float)
    lateral_q90 = metrics["paired_lateral_separation_q90_mm"].to_numpy(dtype=float)
    axes[2].plot(
        age, lateral_median, color="#D55E00", linestyle="-", marker="o",
        markevery=marker_interval, linewidth=1.1, markersize=3, label="median",
    )
    axes[2].plot(
        age, lateral_q90, color="#E69F00", linestyle="--", marker="s",
        markevery=marker_interval, linewidth=1.1, markersize=3,
        label="90th percentile",
    )
    axes[0].set_ylabel("Radial 90th percentile (mm)")
    axes[1].set_ylabel("Axial 10th percentile (mm)")
    axes[2].set_ylabel("Paired lateral separation (mm)")
    legend_locations = ("lower right", "upper right", "lower right")
    for index, axis in enumerate(axes):
        axis.set_xlabel("Post-feed age (s)")
        axis.tick_params(direction="in", width=0.75)
        for spine in axis.spines.values():
            spine.set_linewidth(0.75)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False, fontsize=8, loc=legend_locations[index])
        axis.text(
            -0.12,
            1.03,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            va="bottom",
            fontweight="bold",
            clip_on=False,
        )
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".eps"), format="eps")
    fig.savefig(out.with_suffix(".tiff"), dpi=500)
    fig.savefig(out.with_suffix(".png"), dpi=220)
    plt.close(fig)


def plot_first_passage_and_path_comparison(
    metrics: pd.DataFrame,
    frozen_events: pd.DataFrame,
    dynamic_events: pd.DataFrame,
    *,
    insertion_final_step: int,
    dt_s: float,
    inserted_particles: int,
    cutoff_step: int,
    out: Path,
) -> None:
    """Plot ensemble dispersion, first passage and particle-path separation."""
    if dt_s <= 0.0 or inserted_particles <= 0:
        raise ValueError("dt_s and inserted_particles must be positive")
    required = {"crossing_step", "crossing_radius_m"}
    if not required.issubset(frozen_events.columns) or not required.issubset(
        dynamic_events.columns
    ):
        raise ValueError("First-passage tables lack crossing step or radius")

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)
    axes = axes.ravel()
    age = metrics["post_feed_age_s"].to_numpy(dtype=float)
    marker_interval = max(1, len(age) // 6)
    styles = (
        ("frozen", "#2F5597", "-", "o"),
        ("dynamic", "#009E73", "--", "s"),
    )

    for label, color, line, marker in styles:
        axes[0].plot(
            age,
            metrics[f"{label}_radial_q90_mm"].to_numpy(dtype=float),
            color=color,
            linestyle=line,
            marker=marker,
            markevery=marker_interval,
            linewidth=1.1,
            markersize=3,
            label=label,
        )

    for events, (label, color, line, marker) in zip(
        (frozen_events, dynamic_events), styles
    ):
        selected = events.loc[events["crossing_step"] <= cutoff_step].sort_values(
            "crossing_step"
        )
        crossing_age = (
            selected["crossing_step"].to_numpy(dtype=float) - insertion_final_step
        ) * dt_s
        cumulative = np.arange(1, len(selected) + 1, dtype=float) / inserted_particles
        axes[1].step(
            crossing_age,
            cumulative,
            where="post",
            color=color,
            linestyle=line,
            linewidth=1.1,
            label=label,
        )
        radii = np.sort(selected["crossing_radius_m"].to_numpy(dtype=float) * 1.0e3)
        if len(radii):
            cdf = np.arange(1, len(radii) + 1, dtype=float) / len(radii)
            axes[2].step(
                radii,
                cdf,
                where="post",
                color=color,
                linestyle=line,
                linewidth=1.1,
                label=label,
            )

    axes[3].plot(
        age,
        metrics["paired_lateral_separation_median_mm"].to_numpy(dtype=float),
        color="#D55E00",
        linestyle="-",
        marker="o",
        markevery=marker_interval,
        linewidth=1.1,
        markersize=3,
        label="median",
    )
    axes[3].plot(
        age,
        metrics["paired_lateral_separation_q90_mm"].to_numpy(dtype=float),
        color="#E69F00",
        linestyle="--",
        marker="s",
        markevery=marker_interval,
        linewidth=1.1,
        markersize=3,
        label="90th percentile",
    )

    axes[0].set(xlabel="Post-feed age (s)", ylabel="Radial 90th percentile (mm)")
    axes[1].set(xlabel="Post-feed age (s)", ylabel="Cumulative crossing fraction")
    axes[2].set(xlabel="Outlet radius (mm)", ylabel="Conditional cumulative fraction")
    axes[3].set(xlabel="Post-feed age (s)", ylabel="Paired lateral separation (mm)")
    legend_locations = ("lower right", "upper left", "lower right", "lower right")
    for index, axis in enumerate(axes):
        axis.tick_params(direction="in", width=0.75)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False, fontsize=8, loc=legend_locations[index])
        axis.text(
            -0.10,
            1.03,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            va="bottom",
            fontweight="bold",
            clip_on=False,
        )
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".eps"), format="eps")
    fig.savefig(out.with_suffix(".tiff"), dpi=500)
    fig.savefig(out.with_suffix(".png"), dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse matched case paths and physical timing parameters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-dir", required=True)
    parser.add_argument("--dynamic-dir", required=True)
    parser.add_argument("--frozen-run-id", required=True)
    parser.add_argument("--dynamic-run-id", required=True)
    parser.add_argument("--insertion-final-step", required=True, type=int)
    parser.add_argument("--dt", required=True, type=float)
    parser.add_argument("--bed-top", required=True, type=float)
    parser.add_argument("--bed-particle-diameter", required=True, type=float)
    parser.add_argument("--deep-plane", type=float, default=0.08)
    parser.add_argument("--frozen-events")
    parser.add_argument("--dynamic-events")
    parser.add_argument("--inserted-particles", type=int, default=3000)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=401)
    parser.add_argument(
        "--declared-common-end-step",
        type=int,
        help=(
            "Predeclared common comparison endpoint. The result is labelled as a "
            "fixed-horizon comparison only when both trajectories reach this step."
        ),
    )
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def classify_common_horizon_status(
    latest_common_step: int, declared_common_end_step: int | None
) -> str:
    """Classify whether a matched comparison reached its declared common endpoint."""
    if declared_common_end_step is None:
        return "running_snapshot"
    if declared_common_end_step <= 0:
        raise ValueError("--declared-common-end-step must be positive")
    if latest_common_step >= declared_common_end_step:
        return "fixed_horizon_complete"
    return "running_snapshot"


def main() -> None:
    """Run the matched-time analysis and write tabular and graphical results."""
    args = parse_args()
    if args.dt <= 0.0:
        raise ValueError("--dt must be positive")
    if args.bed_particle_diameter <= 0.0:
        raise ValueError("--bed-particle-diameter must be positive")
    if args.bed_top <= 0.0:
        raise ValueError("--bed-top must be positive")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = analyze_case_pair(
        Path(args.frozen_dir),
        Path(args.dynamic_dir),
        args.frozen_run_id,
        args.dynamic_run_id,
        insertion_final_step=args.insertion_final_step,
        dt_s=args.dt,
        bed_top_m=args.bed_top,
        deep_plane_m=args.deep_plane,
        bed_particle_diameter_m=args.bed_particle_diameter,
    )
    metrics.to_csv(out / "dynamic_frozen_transient_metrics.csv", index=False)
    latest = metrics.iloc[-1].to_dict()
    latest_common_step = int(latest["timestep"])
    status = classify_common_horizon_status(
        latest_common_step, args.declared_common_end_step
    )
    summary = {
        "status": status,
        "declared_common_end_step": args.declared_common_end_step,
        "declared_common_endpoint_reached": status == "fixed_horizon_complete",
        "bed_particle_diameter_m": float(args.bed_particle_diameter),
        "bed_top_m": float(args.bed_top),
        "deep_plane_m": float(args.deep_plane),
        "time_step_s": float(args.dt),
        "insertion_final_step": int(args.insertion_final_step),
        "common_frame_count": len(metrics),
        "latest_common_timestep": latest_common_step,
        "latest_common_post_feed_age_s": float(latest["post_feed_age_s"]),
        "latest_metrics": latest,
        "late_window_trends": summarize_late_trends(metrics),
        "interpretation_scope": (
            "Fixed-common-horizon bed-mobility sensitivity comparison; it does not "
            "replace terminal collection-profile validation."
            if status == "fixed_horizon_complete"
            else "Matched-bed running comparison; the declared common endpoint has "
            "not yet been reached."
        ),
    }
    if bool(args.frozen_events) != bool(args.dynamic_events):
        raise ValueError("--frozen-events and --dynamic-events must be supplied together")
    if args.frozen_events:
        frozen_events = pd.read_csv(args.frozen_events)
        dynamic_events = pd.read_csv(args.dynamic_events)
        summary["common_horizon_first_passage"] = (
            summarize_common_horizon_first_passage(
                frozen_events,
                dynamic_events,
                cutoff_step=int(latest["timestep"]),
                insertion_final_step=args.insertion_final_step,
                dt_s=args.dt,
                inserted_particles=args.inserted_particles,
                bed_particle_diameter_m=args.bed_particle_diameter,
            )
        )
        summary["common_horizon_paired_bootstrap"] = paired_first_passage_bootstrap(
            frozen_events,
            dynamic_events,
            cutoff_step=int(latest["timestep"]),
            dt_s=args.dt,
            inserted_particles=args.inserted_particles,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        )
    (out / "dynamic_frozen_transient_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_transient_comparison(metrics, out / "dynamic_frozen_transient_comparison")
    if args.frozen_events:
        plot_first_passage_and_path_comparison(
            metrics,
            frozen_events,
            dynamic_events,
            insertion_final_step=args.insertion_final_step,
            dt_s=args.dt,
            inserted_particles=args.inserted_particles,
            cutoff_step=int(latest["timestep"]),
            out=out / "dynamic_frozen_first_passage_path_comparison",
        )


if __name__ == "__main__":
    main()
