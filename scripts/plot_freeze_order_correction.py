#!/usr/bin/env python3
"""Plot numerical-integrity evidence for the corrected frozen-bed fix ordering."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


NAVY = "#2F5597"
VERMILION = "#D55E00"
INK = "#24303B"


def main() -> int:
    """Create vector and 500-dpi before/after integrity figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.data)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "lines.linewidth": 1.1,
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.55))
    styles = {
        "Incorrect fix order": ("--", VERMILION, "s", "white"),
        "Corrected fix order": ("-", NAVY, "o", NAVY),
    }
    for label, group in data.groupby("case", sort=False):
        line, color, marker, marker_face = styles[label]
        time_ms = group["time_s"] * 1.0e3
        markevery = max(1, len(group) // 8)
        axes[0].plot(
            time_ms,
            group["maximum_bed_displacement_m"] * 1.0e3,
            color=color,
            linestyle=line,
            marker=marker,
            markevery=markevery,
            markersize=3.6,
            markerfacecolor=marker_face,
            markeredgecolor=color,
            label=label,
        )
        valid = group["maximum_fine_particle_speed_m_s"].notna()
        axes[1].plot(
            time_ms[valid],
            group.loc[valid, "maximum_fine_particle_speed_m_s"],
            color=color,
            linestyle=line,
            marker=marker,
            markevery=max(1, int(valid.sum()) // 8),
            markersize=3.6,
            markerfacecolor=marker_face,
            markeredgecolor=color,
            label=label,
        )
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Maximum bed displacement (mm)")
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_ylabel("Maximum fine-particle speed (m/s)")
    axes[1].set_yscale("symlog", linthresh=0.1)
    for label, axis in zip(("(a)", "(b)"), axes):
        axis.text(
            0.0,
            1.02,
            label,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            color=INK,
            fontweight="bold",
            fontsize=9,
            clip_on=False,
        )
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.12, 0.98))
    fig.subplots_adjust(wspace=0.3)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".eps"), format="eps", bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=500, bbox_inches="tight")
    fig.savefig(
        out.with_suffix(".tiff"),
        dpi=500,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
