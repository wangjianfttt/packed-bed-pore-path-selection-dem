#!/usr/bin/env python3
"""Plot the selected corrected Kikuchi comparison as a four-panel figure."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {
    "experiment": "#214E8A",
    "published": "#68717D",
    "present": "#008C72",
    "criterion": "#C58A18",
    "negative": "#C44E52",
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one input or output file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure_style() -> None:
    """Apply compact Powder Technology figure typography and line settings."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.labelsize": 8.5,
            "axes.linewidth": 0.75,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "legend.fontsize": 8.0,
            "legend.frameon": False,
            "lines.linewidth": 1.15,
            "lines.markersize": 4.0,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def annular_area_from_reported_radii(radius_mm: np.ndarray) -> np.ndarray:
    """Return annular areas using midpoints between reported radial markers."""
    radius = np.asarray(radius_mm, dtype=float) / 1000.0
    if radius.ndim != 1 or len(radius) < 2 or np.any(np.diff(radius) <= 0.0):
        raise ValueError("Reported radii must be a strictly increasing vector")
    edges = np.empty(len(radius) + 1, dtype=float)
    edges[1:-1] = 0.5 * (radius[:-1] + radius[1:])
    edges[0] = max(0.0, radius[0] - 0.5 * (radius[1] - radius[0]))
    edges[-1] = radius[-1] + 0.5 * (radius[-1] - radius[-2])
    return np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)


def weighted_radial_cdf(
    radius_mm: np.ndarray, collection_ratio: np.ndarray, annular_area: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert an area-normalized annular profile to a radial CDF."""
    radius = np.asarray(radius_mm, dtype=float)
    ratio = np.asarray(collection_ratio, dtype=float)
    area = np.asarray(annular_area, dtype=float)
    if not (radius.shape == ratio.shape == area.shape):
        raise ValueError("Radii, collection ratios, and annular areas must align")
    weights = ratio * area
    if not np.isfinite(weights).all() or np.any(weights < 0.0) or weights.sum() <= 0.0:
        raise ValueError("Radial profile weights must be finite and non-negative")
    return radius, np.cumsum(weights) / weights.sum()


def stability_ratios(stability: dict[str, object]) -> tuple[list[str], np.ndarray]:
    """Return four terminal profile drifts normalized by their declared bounds."""
    drift = stability["profile_drift"]
    bounds = stability["stability_bounds"]
    if not isinstance(drift, dict) or not isinstance(bounds, dict):
        raise ValueError("Stability record lacks drift values or bounds")
    observed = np.asarray(
        [
            float(drift["total_variation_distance"]),
            float(drift["wasserstein_distance_mm"]),
            abs(float(drift["mean_radius_change_mm"])),
            abs(float(drift["outside_50mm_fraction_change"])),
        ]
    )
    limits = np.asarray(
        [
            float(bounds["total_variation_distance"]),
            float(bounds["wasserstein_distance_mm"]),
            float(bounds["absolute_mean_radius_change_mm"]),
            float(bounds["absolute_outside_50mm_fraction_change"]),
        ]
    )
    if not np.isfinite(observed).all() or not np.isfinite(limits).all() or np.any(limits <= 0.0):
        raise ValueError("Stability values and bounds must be finite and positive")
    return ["TV", r"$W_1$", r"$|\Delta\bar{r}|$", r"$|\Delta f_{>50}|$"], observed / limits


def require_single_run(frame: pd.DataFrame, label: str) -> str:
    """Return the sole run ID represented by a selected evidence table."""
    if "run_id" not in frame.columns or frame["run_id"].nunique() != 1:
        raise ValueError(f"{label} must contain exactly one selected run")
    return str(frame["run_id"].iloc[0])


def plot(
    profiles_path: Path,
    events_path: Path,
    metrics_path: Path,
    stability_path: Path,
    experiment_path: Path,
    published_path: Path,
    out_dir: Path,
) -> dict[str, object]:
    """Create and save the four-panel bounded external-comparison figure."""
    profiles = pd.read_csv(profiles_path)
    events = pd.read_csv(events_path)
    metrics = pd.read_csv(metrics_path)
    experiment = pd.read_csv(experiment_path)
    published = pd.read_csv(published_path)
    stability = json.loads(stability_path.read_text(encoding="utf-8"))
    run_id = require_single_run(profiles, "Radial profiles")
    if require_single_run(events, "First-passage events") != run_id:
        raise ValueError("Profile and event run IDs differ")
    if require_single_run(metrics, "Benchmark metrics") != run_id:
        raise ValueError("Profile and metric run IDs differ")
    metric = metrics.iloc[0]
    if stability.get("run_id") != run_id:
        raise ValueError("Stability record run ID differs from selected evidence")
    if stability.get("profile_stability_passed") is not True:
        raise ValueError("Selected corrected profile has not passed temporal stability")
    if stability.get("experiment_shape_agreement_passed") is not False:
        raise ValueError("This figure route requires the recorded bounded disagreement")

    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.25))

    exp_x = experiment["radius_mm"].to_numpy(dtype=float)
    exp_y = experiment["experimental_collection_ratio"].to_numpy(dtype=float)
    pub_x = published["radius_mm"].to_numpy(dtype=float)
    pub_y = published["published_calculation_collection_ratio"].to_numpy(dtype=float)
    cur_x = profiles["radius_mm"].to_numpy(dtype=float)
    cur_y = profiles["collection_ratio"].to_numpy(dtype=float)

    ax = axes[0, 0]
    ax.errorbar(
        exp_x,
        exp_y,
        yerr=experiment["digitization_tolerance_collection_ratio"].to_numpy(dtype=float),
        color=COLORS["experiment"],
        marker="D",
        linestyle="-",
        capsize=2.0,
        elinewidth=0.75,
        label="Kikuchi et al. experiment",
    )
    ax.plot(
        pub_x,
        pub_y,
        color=COLORS["published"],
        marker="s",
        markerfacecolor="white",
        linestyle="--",
        label="Kikuchi et al. DEM",
    )
    ax.plot(
        cur_x,
        cur_y,
        color=COLORS["present"],
        marker="o",
        linestyle="-.",
        label="Present DEM",
    )
    ax.axhline(1.0, color=COLORS["criterion"], linestyle=":", label="Uniform areal profile")
    ax.set_xlabel("Collection radius (mm)")
    ax.set_ylabel("Area-normalized collection ratio")
    ax.legend(loc="upper right")
    ax.text(
        0.97,
        0.22,
        rf"NRMSE = {float(metric['rmse_normalized_by_experimental_range']):.3f}"
        "\n"
        rf"$r$ = {float(metric['correlation']):.3f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color=COLORS["negative"],
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )

    ax = axes[0, 1]
    current_area = profiles["annular_area_m2"].to_numpy(dtype=float)
    for x, y, area, style in (
        (exp_x, exp_y, annular_area_from_reported_radii(exp_x), (COLORS["experiment"], "D", "-", "Experiment")),
        (pub_x, pub_y, annular_area_from_reported_radii(pub_x), (COLORS["published"], "s", "--", "Published DEM")),
        (cur_x, cur_y, current_area, (COLORS["present"], "o", "-.", "Present DEM")),
    ):
        radius, cdf = weighted_radial_cdf(x, y, area)
        color, marker, line, label = style
        ax.plot(radius, cdf, color=color, marker=marker, linestyle=line, label=label)
    ax.set_xlabel("Collection radius (mm)")
    ax.set_ylabel("Radial cumulative fraction")
    ax.set_ylim(0.0, 1.03)
    ax.legend(loc="lower right")

    ax = axes[1, 0]
    labels, ratios = stability_ratios(stability)
    bars = ax.bar(
        np.arange(len(labels)),
        ratios,
        width=0.62,
        color=["#2E6F9E", "#008C72", "#C58A18", "#A65C85"],
        edgecolor="black",
        linewidth=0.45,
    )
    ax.axhline(1.0, color=COLORS["negative"], linestyle="--", label="Stability limit")
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_ylabel("Observed drift / stability limit")
    ax.set_ylim(0.0, max(1.12, float(ratios.max()) * 1.18))
    ax.legend(loc="upper right")
    for bar, value in zip(bars, ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.025,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )

    ax = axes[1, 1]
    ordered = events.sort_values("elapsed_after_final_insertion_s")
    x = ordered["elapsed_after_final_insertion_s"].to_numpy(dtype=float)
    y = ordered["cumulative_crossing_fraction_of_inserted"].to_numpy(dtype=float)
    x = np.concatenate(([min(0.0, float(x[0]))], x))
    y = np.concatenate(([0.0], y))
    ax.plot(
        x,
        y,
        color=COLORS["present"],
        linestyle="-",
        drawstyle="steps-post",
        label="Present DEM",
    )
    marker_index = np.linspace(0, len(x) - 1, 10, dtype=int)
    ax.plot(
        x[marker_index],
        y[marker_index],
        linestyle="none",
        marker="o",
        color=COLORS["present"],
    )
    final_fraction = float(metric["crossing_fraction"])
    ax.axhline(final_fraction, color=COLORS["published"], linestyle=":")
    ax.set_xlabel("Time after feed completion (s)")
    ax.set_ylabel("Cumulative first-passage fraction")
    ax.set_ylim(0.0, max(0.52, final_fraction * 1.10))
    ax.text(
        0.97,
        0.08,
        f"Finite-window value = {final_fraction:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
    )

    for label, axis in zip(("(a)", "(b)", "(c)", "(d)"), axes.flat):
        axis.text(
            0.0,
            1.02,
            label,
            transform=axis.transAxes,
            fontweight="bold",
            ha="left",
            va="bottom",
            clip_on=False,
        )
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.105, top=0.965, wspace=0.30, hspace=0.34)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {}
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 500}),
    ):
        target = out_dir / f"published_dispersion_validation.{suffix}"
        fig.savefig(target, **kwargs)
        output_paths[suffix] = target
    plt.close(fig)

    inputs = [
        profiles_path,
        events_path,
        metrics_path,
        stability_path,
        experiment_path,
        published_path,
    ]
    metadata = {
        "schema_version": 1,
        "status": "complete_bounded_disagreement",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "panel_count": 4,
        "panels": {
            "a": "collection-conditional radial profiles",
            "b": "area-weighted radial cumulative distributions",
            "c": "terminal profile-drift ratios relative to predeclared stability limits",
            "d": "finite-window particle-ID first-passage history",
        },
        "profile_stability_passed": True,
        "experiment_shape_agreement_passed": False,
        "finite_window_crossing_fraction": float(metric["crossing_fraction"]),
        "input_sha256": {str(path.resolve()): sha256(path) for path in inputs},
        "output_sha256": {suffix: sha256(path) for suffix, path in output_paths.items()},
    }
    metadata_path = out_dir / "published_dispersion_validation_figure.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    """Parse selected benchmark evidence and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", required=True)
    parser.add_argument("--events", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--stability", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--published", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def main() -> int:
    """Generate the corrected four-panel benchmark figure."""
    args = parse_args()
    metadata = plot(
        Path(args.profiles).resolve(),
        Path(args.events).resolve(),
        Path(args.metrics).resolve(),
        Path(args.stability).resolve(),
        Path(args.experiment).resolve(),
        Path(args.published).resolve(),
        Path(args.out_dir).resolve(),
    )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
