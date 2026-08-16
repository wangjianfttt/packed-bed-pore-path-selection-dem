#!/usr/bin/env python3
"""Combine the two completed matched drag-model conditions for the manuscript."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_terminal_low_drive_model_form import (
    MODEL_ORDER,
    MODEL_STYLES,
    configure_style,
)


CONDITIONS = (
    ("Low drive", 0.025, 1.0),
    ("Central", 0.0225, 2.0),
)


def parse_args() -> argparse.Namespace:
    """Parse low-drive and central-condition result directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--low-drive", required=True)
    parser.add_argument("--central", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def assemble_summary(low_dir: Path, central_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return population/passage rows and paired terminal contrasts."""
    low_population = pd.read_csv(
        low_dir / "terminal_model_form_population_metrics.csv"
    )
    low_pairs = pd.read_csv(low_dir / "terminal_model_form_paired_metrics.csv")
    central_population = pd.read_csv(central_dir / "central_population_metrics.csv")
    central_pairs = pd.read_csv(central_dir / "central_terminal_paired_metrics.csv")
    central_passage = pd.read_csv(central_dir / "central_first_passage_metrics.csv")

    low_population["condition"] = "Low drive"
    low_population["event_fraction"] = 0.0
    central_population["condition"] = "Central"
    central_population = central_population.merge(
        central_passage[["model", "event_fraction"]],
        on="model",
        validate="one_to_one",
    )
    population = pd.concat(
        [low_population, central_population], ignore_index=True
    )

    low_pairs["condition"] = "Low drive"
    central_pairs["condition"] = "Central"
    pairs = pd.concat([low_pairs, central_pairs], ignore_index=True)
    return population, pairs


def plot_summary(population: pd.DataFrame, pairs: pd.DataFrame, out_base: Path) -> None:
    """Create a four-panel, color-first summary of both matched conditions."""
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.2))
    condition_labels = [
        r"$d_f/d_p=0.025,\ u_g=1$",
        r"$d_f/d_p=0.0225,\ u_g=2$",
    ]
    x_positions = np.arange(2, dtype=float)
    width = 0.23

    for offset, model in zip((-width, 0.0, width), MODEL_ORDER):
        style = MODEL_STYLES[model]
        subset = population.set_index(["condition", "model"])
        btc_percent = [
            100.0 * subset.loc[(condition, model), "event_fraction"]
            for condition, _, _ in CONDITIONS
        ]
        axes[0, 0].bar(
            x_positions + offset,
            btc_percent,
            width,
            color=style["color"],
            edgecolor="black",
            linewidth=0.4,
            label=model,
        )
        mean_x = [
            subset.loc[(condition, model), "mean_x_mm"]
            for condition, _, _ in CONDITIONS
        ]
        axes[0, 1].plot(
            x_positions,
            mean_x,
            color=style["color"],
            linestyle=style["line"],
            marker=style["marker"],
            markersize=4.5,
            label=model,
        )

    axes[0, 0].axhline(0.5, color="#666666", linestyle=":", linewidth=0.8)
    axes[0, 0].text(
        1.30,
        0.49,
        "0.5% reporting marker",
        ha="right",
        va="top",
        fontsize=7,
        color="#555555",
    )
    axes[0, 0].set_ylim(0.0, 0.55)
    axes[0, 0].set_ylabel(r"$\mathit{BTC}$ at 40 ms (%)")
    axes[0, 0].legend(loc="upper left")
    axes[0, 0].text(
        1.0 + width,
        0.067 + 0.012,
        "0.067",
        ha="center",
        va="bottom",
        fontsize=7,
    )
    axes[0, 1].set_ylabel("Mean axial position (mm)")

    pair_index = pairs.set_index(["condition", "candidate_model"])
    for model in MODEL_ORDER[1:]:
        style = MODEL_STYLES[model]
        mean_abs = [
            pair_index.loc[(condition, model), "mean_absolute_delta_x_mm"]
            for condition, _, _ in CONDITIONS
        ]
        axes[1, 0].plot(
            x_positions,
            mean_abs,
            color=style["color"],
            linestyle=style["line"],
            marker=style["marker"],
            markersize=4.5,
            label=model,
        )
        rank = [
            pair_index.loc[(condition, model), "axial_rank_spearman"]
            for condition, _, _ in CONDITIONS
        ]
        overlap = [
            pair_index.loc[
                (condition, model), "deepest_10_percent_overlap_fraction"
            ]
            for condition, _, _ in CONDITIONS
        ]
        axes[1, 1].plot(
            x_positions,
            rank,
            color=style["color"],
            linestyle=style["line"],
            marker=style["marker"],
            markersize=4.5,
            label=f"{model}: rank",
        )
        axes[1, 1].plot(
            x_positions,
            overlap,
            color=style["color"],
            linestyle=":",
            marker=style["marker"],
            markerfacecolor="white",
            markersize=4.5,
            label=f"{model}: deepest 10%",
        )
    axes[1, 0].set_ylabel(r"Mean particle-wise $|\Delta x|$ (mm)")
    axes[1, 0].legend(loc="upper left")
    axes[1, 1].set_ylabel("Particle-route agreement")
    axes[1, 1].set_ylim(0.0, 0.5)
    axes[1, 1].legend(loc="upper right", fontsize=6.8)

    for axis in axes.flat:
        axis.set_xticks(x_positions, condition_labels)
        axis.tick_params(axis="x", labelsize=7)
    for label, axis in zip(("(a)", "(b)", "(c)", "(d)"), axes.flat):
        axis.text(
            0.0,
            1.02,
            label,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            clip_on=False,
        )
    fig.tight_layout(pad=1.1, w_pad=1.5, h_pad=1.6)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".eps"), format="eps")
    tiff_path = out_base.with_suffix(".tiff")
    fig.savefig(tiff_path, dpi=500)
    fig.savefig(out_base.with_suffix(".png"), dpi=500)
    plt.close(fig)
    with Image.open(tiff_path) as image:
        image.convert("RGB").save(
            tiff_path, dpi=(500, 500), compression="tiff_lzw"
        )


def main() -> int:
    """Assemble, save, and plot the two-condition comparison."""
    args = parse_args()
    population, pairs = assemble_summary(
        Path(args.low_drive).resolve(), Path(args.central).resolve()
    )
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    population.to_csv(output / "two_condition_population.csv", index=False)
    pairs.to_csv(output / "two_condition_terminal_pairs.csv", index=False)
    plot_summary(population, pairs, output / "two_condition_model_form")
    print(population[["condition", "model", "event_fraction", "mean_x_mm"]].to_string(index=False))
    print(pairs[["condition", "candidate_model", "mean_absolute_delta_x_mm", "axial_rank_spearman", "deepest_10_percent_overlap_fraction"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
