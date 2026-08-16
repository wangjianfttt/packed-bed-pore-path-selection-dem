#!/usr/bin/env python3
"""Combine static accessibility and realized entry evidence in one main figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NAVY = "#2F5597"
TEAL = "#009E73"
SKY = "#56B4E9"
AMBER = "#E69F00"
VERMILION = "#D55E00"
PURPLE = "#7A5195"
INK = "#24303B"
LIGHT_BLUE = "#DCE8F5"


def configure_style() -> None:
    """Apply the color-first Powder Technology figure style."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.1,
            "legend.frameon": False,
            "axes.grid": False,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def _require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    """Raise a clear error when an input table lacks required columns."""
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} lacks required columns: {missing}")


def plot_mechanism_figure(
    equal_volume: pd.DataFrame,
    static_transfer: pd.DataFrame,
    dynamic_entry: pd.DataFrame,
    out_dir: Path,
) -> dict[str, object]:
    """Plot four linked tests of static accessibility and dynamic pore entry."""
    _require_columns(
        equal_volume,
        {
            "bed_seed",
            "larger_to_smaller_static_route_fraction_ratio",
            "larger_to_smaller_entry_fraction_ratio",
            "larger_to_smaller_half_dp_fraction_ratio",
            "larger_to_smaller_one_dp_fraction_ratio",
            "larger_static_route_fraction",
            "larger_entry_fraction",
        },
        "equal-volume table",
    )
    _require_columns(
        static_transfer,
        {"model", "test_bed", "is_held_out_bed", "roc_auc"},
        "static-transfer table",
    )
    _require_columns(
        dynamic_entry,
        {
            "bed",
            "delayed_despite_contact_free_arrival_fraction",
            "returned_upstream_fraction_of_entered",
            "transverse_to_axial_path_ratio_median",
            "inbed_backtracking_fraction_median",
        },
        "dynamic-entry table",
    )
    equal_volume = equal_volume.sort_values("bed_seed").reset_index(drop=True)
    dynamic_entry = dynamic_entry.copy()
    dynamic_entry["bed_seed"] = (
        dynamic_entry["bed"].astype(str).str.extract(r"(\d+)")[0].astype(int)
    )
    dynamic_entry = dynamic_entry.sort_values("bed_seed").reset_index(drop=True)
    seeds = equal_volume["bed_seed"].astype(int).tolist()
    if seeds != dynamic_entry["bed_seed"].astype(int).tolist():
        raise ValueError("Packed-bed seeds do not match between mechanism tables")

    configure_style()
    figure_size_inches = (7.25, 6.00)
    figure, axes = plt.subplots(2, 2, figsize=figure_size_inches)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()
    bed_styles = {
        seed: style
        for seed, style in zip(
            seeds,
            ((NAVY, "o", "-"), (TEAL, "s", "--"), (VERMILION, "^", ":")),
        )
    }

    stage_columns = (
        "larger_to_smaller_static_route_fraction_ratio",
        "larger_to_smaller_entry_fraction_ratio",
        "larger_to_smaller_half_dp_fraction_ratio",
        "larger_to_smaller_one_dp_fraction_ratio",
    )
    for _, row in equal_volume.iterrows():
        seed = int(row["bed_seed"])
        color, marker, linestyle = bed_styles[seed]
        ax_a.plot(
            np.arange(4),
            row[list(stage_columns)].to_numpy(dtype=float),
            color=color,
            marker=marker,
            linestyle=linestyle,
            markersize=4.6,
            label=f"{seed}",
        )
    ax_a.set_xticks(np.arange(4))
    ax_a.set_xticklabels(["Static\nroute", "Bed\nentry", r"$0.5d_p$", r"$1d_p$"])
    ax_a.set_ylabel(r"Relative survival, $S_{0.20}/S_{0.10}$")
    ax_a.set_ylim(0.0, 1.06)
    ax_a.legend(
        title="Bed seed",
        ncol=3,
        loc="upper right",
        fontsize=8,
        title_fontsize=8,
        handlelength=1.7,
        columnspacing=0.9,
    )

    x_pair = np.array([0.0, 1.0])
    for offset, (_, row) in zip(np.linspace(-0.08, 0.08, len(seeds)), equal_volume.iterrows()):
        seed = int(row["bed_seed"])
        color, marker, _ = bed_styles[seed]
        values = np.array(
            [row["larger_static_route_fraction"], row["larger_entry_fraction"]],
            dtype=float,
        )
        ax_b.plot(x_pair + offset, values, color=color, linewidth=1.0)
        ax_b.scatter(
            x_pair + offset,
            values,
            s=35,
            marker=marker,
            facecolor=color,
            edgecolor="white",
            linewidth=0.55,
            zorder=3,
            label=f"{seed}",
        )
    ax_b.set_xticks(x_pair)
    ax_b.set_xticklabels(["Nominally\npassable", "Realized\nentry"])
    ax_b.set_ylabel(r"Particle fraction, $d_f/d_p=0.20$")
    ax_b.set_xlim(-0.35, 1.35)
    ax_b.set_ylim(0.0, 1.02)

    held_out = static_transfer.loc[static_transfer["is_held_out_bed"].astype(bool)].copy()
    model_order = ["route_capacity", "inlet_pore_distance", "combined_static_geometry"]
    model_labels = ["Route capacity", "Inlet-pore distance", "Combined geometry"]
    model_colors = [NAVY, AMBER, PURPLE]
    model_markers = ["o", "s", "^"]
    for index, (model, label, color, marker) in enumerate(
        zip(model_order, model_labels, model_colors, model_markers)
    ):
        subset = held_out.loc[held_out["model"] == model].copy()
        if subset.empty:
            raise ValueError(f"No held-out static-transfer rows for {model}")
        jitter = np.linspace(-0.07, 0.07, len(subset))
        ax_c.scatter(
            np.full(len(subset), index, dtype=float) + jitter,
            subset["roc_auc"].to_numpy(dtype=float),
            s=38,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=0.55,
            label=label,
            zorder=3,
        )
    ax_c.axhspan(0.48, 0.52, color=LIGHT_BLUE, zorder=0)
    ax_c.axhline(0.5, color=INK, linewidth=0.8, linestyle="--")
    ax_c.set_xticks(np.arange(3))
    ax_c.set_xticklabels(["Route\ncapacity", "Inlet-pore\ndistance", "Combined\ngeometry"])
    ax_c.set_ylabel("Held-out entry-classification ROC AUC")
    ax_c.set_ylim(0.43, 0.58)
    ax_c.text(2.47, 0.502, "chance", ha="right", va="bottom", fontsize=8, color=INK)

    metric_specs = (
        (
            "delayed_despite_contact_free_arrival_fraction",
            "Delayed",
            SKY,
        ),
        ("returned_upstream_fraction_of_entered", "Returned", AMBER),
        ("inbed_backtracking_fraction_median", "Backtracking", VERMILION),
        ("transverse_to_axial_path_ratio_median", "Transverse/\naxial path", TEAL),
    )
    for index, (column, _, metric_color) in enumerate(metric_specs):
        values = dynamic_entry[column].to_numpy(dtype=float)
        ax_d.vlines(index, values.min(), values.max(), color=metric_color, linewidth=1.5)
        for jitter, (_, row) in zip(np.linspace(-0.075, 0.075, len(seeds)), dynamic_entry.iterrows()):
            seed = int(row["bed_seed"])
            _, marker, _ = bed_styles[seed]
            ax_d.scatter(
                index + jitter,
                float(row[column]),
                s=35,
                marker=marker,
                facecolor=metric_color,
                edgecolor=INK,
                linewidth=0.45,
                zorder=3,
            )
    ax_d.set_yscale("log")
    ax_d.set_xticks(np.arange(len(metric_specs)))
    ax_d.set_xticklabels([label for _, label, _ in metric_specs], fontsize=8)
    ax_d.set_ylabel("Dimensionless dynamic metric")
    ax_d.set_ylim(0.025, 2.5)

    for label, axis in zip(("(a)", "(b)", "(c)", "(d)"), axes.ravel()):
        axis.text(
            -0.02,
            1.035,
            label,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            fontsize=9.5,
            clip_on=False,
        )
    figure.subplots_adjust(
        left=0.09,
        right=0.99,
        bottom=0.10,
        top=0.955,
        wspace=0.31,
        hspace=0.36,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / "static_dynamic_entry_mechanism"
    figure.savefig(base.with_suffix(".pdf"))
    figure.savefig(base.with_suffix(".eps"), format="eps")
    figure.savefig(base.with_suffix(".png"), dpi=500)
    figure.savefig(base.with_suffix(".tiff"), dpi=500, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(figure)

    summary = {
        "figure_size_inches": list(figure_size_inches),
        "panel_layout": "2x2 quantitative mechanism grid",
        "export_dpi": 500,
        "bed_seeds": seeds,
        "larger_static_route_fraction_range": [
            float(equal_volume["larger_static_route_fraction"].min()),
            float(equal_volume["larger_static_route_fraction"].max()),
        ],
        "larger_realized_entry_fraction_range": [
            float(equal_volume["larger_entry_fraction"].min()),
            float(equal_volume["larger_entry_fraction"].max()),
        ],
        "held_out_auc_range": [
            float(held_out["roc_auc"].min()),
            float(held_out["roc_auc"].max()),
        ],
        "dynamic_metric_ranges": {
            column: [float(dynamic_entry[column].min()), float(dynamic_entry[column].max())]
            for column, _, _ in metric_specs
        },
        "interpretive_scope": (
            "The figure compares three completed independent beds. It demonstrates "
            "serial size selection and the insufficiency of static inlet geometry; "
            "it does not estimate population uncertainty or a universal threshold."
        ),
    }
    base.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    """Parse input tables and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equal-volume", required=True)
    parser.add_argument("--static-transfer", required=True)
    parser.add_argument("--dynamic-entry", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def main() -> int:
    """Load completed evidence tables and write the consolidated figure."""
    args = parse_args()
    plot_mechanism_figure(
        pd.read_csv(args.equal_volume),
        pd.read_csv(args.static_transfer),
        pd.read_csv(args.dynamic_entry),
        Path(args.out_dir).resolve(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
