#!/usr/bin/env python3
"""Aggregate partial common-horizon model-form diagnostics across conditions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STYLES = {
    "Finite-Re drag": ("#C44E52", "o", "-"),
    "Full-vector Stokes": ("#008C95", "s", "--"),
    "Dynamic bed": ("#7A5195", "^", "-."),
}
REQUIRED_MODELS = {"Finite-Re drag", "Full-vector Stokes"}


def parse_args() -> argparse.Namespace:
    """Parse labeled result directories and aggregate output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        required=True,
        help="Condition label and result directory in LABEL=PATH form.",
    )
    parser.add_argument("--bed-particle-diameter", type=float, default=1.0e-3)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def parse_case(value: str) -> tuple[str, Path]:
    """Parse one ``LABEL=PATH`` argument without guessing missing fields."""
    if "=" not in value:
        raise ValueError("Each --case must use LABEL=PATH")
    label, raw_path = value.split("=", 1)
    if not label.strip() or not raw_path.strip():
        raise ValueError("Each --case requires a nonempty label and path")
    return label.strip().replace(r"\n", "\n"), Path(raw_path).resolve()


def load_case(label: str, directory: Path, order: int) -> pd.DataFrame:
    """Load one metrics table and require its explicit partial-status marker."""
    metrics_path = directory / "common_horizon_model_form_metrics.csv"
    status_path = directory / "common_horizon_status.json"
    if not metrics_path.is_file() or not status_path.is_file():
        raise FileNotFoundError(f"Missing common-horizon outputs in {directory}")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("status") != "partial_common_horizon_diagnostic":
        raise ValueError(f"Unexpected common-horizon status in {status_path}")
    if status.get("eligible_for_manuscript_terminal_claim") is not False:
        raise ValueError(f"Partial result is not explicitly excluded from terminal claims: {status_path}")
    frame = pd.read_csv(metrics_path)
    models = set(frame["candidate_model"].astype(str))
    if not REQUIRED_MODELS.issubset(models) or not models.issubset(STYLES):
        raise ValueError(
            f"Model set must contain {sorted(REQUIRED_MODELS)} and no unknown models "
            f"in {metrics_path}; received {sorted(models)}"
        )
    frame.insert(0, "condition_order", order)
    frame.insert(1, "condition_label", label)
    frame["elapsed_time_s"] = float(status["elapsed_time_s"])
    frame["completion_fraction"] = float(status["completion_fraction"])
    return frame


def aggregate_cases(cases: list[tuple[str, Path]]) -> pd.DataFrame:
    """Combine labeled partial diagnostics while preserving declared order."""
    if len(cases) < 2:
        raise ValueError("At least two physical conditions are required")
    labels = [label for label, _ in cases]
    if len(labels) != len(set(labels)):
        raise ValueError("Condition labels must be unique")
    frames = [load_case(label, directory, order) for order, (label, directory) in enumerate(cases)]
    model_sets = [set(frame["candidate_model"].astype(str)) for frame in frames]
    if any(models != model_sets[0] for models in model_sets[1:]):
        raise ValueError("All physical conditions must contain the same candidate models")
    return pd.concat(
        frames,
        ignore_index=True,
    ).sort_values(["condition_order", "candidate_model"])


def add_scale_separation_metrics(
    table: pd.DataFrame, bed_particle_diameter_m: float
) -> pd.DataFrame:
    """Contrast ensemble displacement with paired particle-path separation."""

    if bed_particle_diameter_m <= 0.0:
        raise ValueError("bed_particle_diameter_m must be positive")
    output = table.copy()
    output["axial_wasserstein_over_dp"] = (
        output["axial_wasserstein_distance_m"].to_numpy(dtype=float)
        / bed_particle_diameter_m
    )
    ensemble = output["axial_wasserstein_over_dp"].to_numpy(dtype=float)
    paired_axial = output[
        "absolute_axial_difference_over_dp_median"
    ].to_numpy(dtype=float)
    paired_transverse = output[
        "lateral_separation_over_dp_median"
    ].to_numpy(dtype=float)
    if not (
        np.isfinite(ensemble).all()
        and np.isfinite(paired_axial).all()
        and np.isfinite(paired_transverse).all()
    ):
        raise ValueError("Scale-separation inputs must be finite")
    if (ensemble <= 0.0).any() or (paired_axial <= 0.0).any():
        raise ValueError("Scale-separation ratios require positive denominators")
    output["paired_axial_to_ensemble_separation_ratio"] = paired_axial / ensemble
    output["paired_transverse_to_axial_separation_ratio"] = (
        paired_transverse / paired_axial
    )
    return output


def configure_style() -> None:
    """Apply color-first, compact journal plotting defaults."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "lines.linewidth": 1.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def plot_quantile_metric(
    axis,
    table: pd.DataFrame,
    *,
    prefix: str,
    ylabel: str,
) -> None:
    """Plot model-specific medians and 10th--90th percentile intervals."""
    for model in STYLES:
        group = table[table["candidate_model"] == model]
        if group.empty:
            continue
        group = group.sort_values("condition_order")
        color, marker, line = STYLES[model]
        median = group[f"{prefix}_median"].to_numpy(dtype=float)
        low = group[f"{prefix}_q10"].to_numpy(dtype=float)
        high = group[f"{prefix}_q90"].to_numpy(dtype=float)
        axis.errorbar(
            group["condition_order"].to_numpy(dtype=float),
            median,
            yerr=np.vstack((median - low, high - median)),
            color=color,
            marker=marker,
            linestyle=line,
            markerfacecolor="white",
            markeredgecolor=color,
            markersize=4.8,
            capsize=2.8,
            label=model,
        )
    axis.set_yscale("log")
    axis.set_ylabel(ylabel)


def plot_aggregate(table: pd.DataFrame, out_base: Path, bed_particle_diameter_m: float) -> None:
    """Plot ensemble and particle-identity differences across all conditions."""
    if bed_particle_diameter_m <= 0.0:
        raise ValueError("bed_particle_diameter_m must be positive")
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.65), sharex=True)
    for model in STYLES:
        group = table[table["candidate_model"] == model]
        if group.empty:
            continue
        group = group.sort_values("condition_order")
        color, marker, line = STYLES[model]
        axes[0].plot(
            group["condition_order"].to_numpy(dtype=float),
            group["axial_wasserstein_distance_m"].to_numpy(dtype=float)
            / bed_particle_diameter_m,
            color=color,
            marker=marker,
            linestyle=line,
            markerfacecolor="white",
            markeredgecolor=color,
            markersize=4.8,
            label=model,
        )
    axes[0].set_ylabel(r"Axial Wasserstein distance, $W_x/d_p$")
    plot_quantile_metric(
        axes[1],
        table,
        prefix="absolute_axial_difference_over_dp",
        ylabel=r"Paired axial separation, $|\Delta x|/d_p$",
    )
    plot_quantile_metric(
        axes[2],
        table,
        prefix="lateral_separation_over_dp",
        ylabel=r"Paired transverse separation, $\Delta r_\perp/d_p$",
    )
    labels = (
        table[["condition_order", "condition_label"]]
        .drop_duplicates()
        .sort_values("condition_order")["condition_label"]
        .tolist()
    )
    ticks = np.arange(len(labels))
    for axis in axes:
        axis.set_xticks(ticks, labels)
        axis.tick_params(axis="x", rotation=0)
    axes[1].set_xlabel(r"Condition $(d_f/d_p, u_g\ [\mathrm{m\,s^{-1}}])$")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=len(handles),
    )
    for panel, axis in zip(("(a)", "(b)", "(c)"), axes):
        axis.text(
            0.0,
            1.02,
            panel,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            clip_on=False,
        )
    fig.tight_layout(w_pad=1.4, rect=(0.0, 0.0, 1.0, 0.91))
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".eps"), format="eps")
    fig.savefig(out_base.with_suffix(".tiff"), dpi=500)
    fig.savefig(out_base.with_suffix(".png"), dpi=500)
    plt.close(fig)


def main() -> int:
    """Build the combined partial table, status marker, and color figure."""
    args = parse_args()
    cases = [parse_case(value) for value in args.case]
    table = add_scale_separation_metrics(
        aggregate_cases(cases), args.bed_particle_diameter
    )
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "common_horizon_model_form_matrix.csv", index=False)
    model_ranges: dict[str, dict[str, list[float]]] = {}
    for model, group in table.groupby("candidate_model", sort=True):
        model_ranges[model] = {
            "axial_wasserstein_over_dp": [
                float(group["axial_wasserstein_distance_m"].min() / args.bed_particle_diameter),
                float(group["axial_wasserstein_distance_m"].max() / args.bed_particle_diameter),
            ],
            "median_absolute_axial_separation_over_dp": [
                float(group["absolute_axial_difference_over_dp_median"].min()),
                float(group["absolute_axial_difference_over_dp_median"].max()),
            ],
            "median_lateral_separation_over_dp": [
                float(group["lateral_separation_over_dp_median"].min()),
                float(group["lateral_separation_over_dp_median"].max()),
            ],
            "q90_lateral_separation_over_dp": [
                float(group["lateral_separation_over_dp_q90"].min()),
                float(group["lateral_separation_over_dp_q90"].max()),
            ],
            "paired_axial_to_ensemble_separation_ratio": [
                float(group["paired_axial_to_ensemble_separation_ratio"].min()),
                float(group["paired_axial_to_ensemble_separation_ratio"].max()),
            ],
            "paired_transverse_to_axial_separation_ratio": [
                float(group["paired_transverse_to_axial_separation_ratio"].min()),
                float(group["paired_transverse_to_axial_separation_ratio"].max()),
            ],
        }
    status = {
        "status": "partial_multi_condition_common_horizon_diagnostic",
        "condition_count": len(cases),
        "model_count": int(table["candidate_model"].nunique()),
        "elapsed_time_range_s": [float(table["elapsed_time_s"].min()), float(table["elapsed_time_s"].max())],
        "all_conditions_have_exactly_matched_saved_id_sets": bool(
            (table["reference_only_particle_count"] == 0).all()
            and (table["candidate_only_particle_count"] == 0).all()
        ),
        "comparison_count": int(len(table)),
        "paired_axial_exceeds_ensemble_count": int(
            (table["paired_axial_to_ensemble_separation_ratio"] > 1.0).sum()
        ),
        "maximum_q90_transverse_separation_over_dp": float(
            table["lateral_separation_over_dp_q90"].max()
        ),
        "model_ranges": model_ranges,
        "eligible_for_manuscript_terminal_claim": False,
        "interpretation": (
            "Ensemble and paired-ID migration differences at condition-specific shared "
            "saved times; terminal BTC and RMST comparisons remain pending."
        ),
    }
    (out / "common_horizon_model_form_matrix_status.json").write_text(
        json.dumps(status, indent=2) + "\n", encoding="utf-8"
    )
    plot_aggregate(table, out / "common_horizon_model_form_matrix", args.bed_particle_diameter)
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
