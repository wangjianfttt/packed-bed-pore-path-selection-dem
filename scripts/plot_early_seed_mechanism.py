#!/usr/bin/env python3
"""Plot publication-ready pre-breakthrough realization sensitivity."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from generate_early_seed_mechanism_fragment import sha256, summarize_inputs  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse the six evidence tables and figure output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--endpoint-cases", required=True)
    parser.add_argument("--evolution-cases", required=True)
    parser.add_argument("--evolution-metrics", required=True)
    parser.add_argument("--persistence", required=True)
    parser.add_argument("--membership", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def plot(
    metrics: pd.DataFrame,
    persistence: pd.DataFrame,
    out_dir: Path,
    input_paths: dict[str, Path],
) -> dict[str, object]:
    """Render four linked panels and write PDF, EPS, TIFF and PNG outputs."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.5,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.1,
            "axes.grid": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.35), sharex=True, sharey="row")
    columns = (
        ("release_seed", "Release-seed repeats", 5),
        ("packing_seed", "Packed-bed repeats", 3),
    )
    cv_styles = {
        "in_bed_x90_m": ("#0072B2", "-", "o", r"Population front, $x_{90}$"),
        "in_bed_xmax_m": ("#D55E00", "--", "s", r"Leading position, $x_{\max}$"),
    }
    overlap_styles = {
        "adjacent_cohort_jaccard": (
            "#009E73",
            "-",
            "o",
            "Adjacent-frame overlap",
        ),
        "first_post_supply_cohort_jaccard": (
            "#CC79A7",
            "--",
            "s",
            "First-to-current overlap",
        ),
    }
    for column, (seed_source, title, count) in enumerate(columns):
        top = axes[0, column]
        subset = metrics[
            (metrics["seed_source"] == seed_source)
            & (pd.to_numeric(metrics["elapsed_time_s"], errors="coerce") >= 0.006)
        ]
        for metric, (color, linestyle, marker, label) in cv_styles.items():
            curve = subset[subset["metric"] == metric].dropna(
                subset=["coefficient_of_variation"]
            )
            top.plot(
                1000.0 * curve["elapsed_time_s"].to_numpy(dtype=float),
                100.0 * curve["coefficient_of_variation"].to_numpy(dtype=float),
                color=color,
                linestyle=linestyle,
                marker=marker,
                markerfacecolor="white" if marker == "s" else color,
                markeredgecolor=color,
                markeredgewidth=0.8,
                markersize=3.7,
                linewidth=1.2,
                label=label,
            )
        top.set_title(f"{title} ($n={count}$)", pad=5)

        bottom = axes[1, column]
        mask = (
            persistence["bed_seed"].astype(int) == 401
            if seed_source == "release_seed"
            else persistence["release_seed"].astype(int) == 401
        )
        selected = persistence[mask]
        for metric, (color, linestyle, marker, label) in overlap_styles.items():
            grouped = (
                selected.groupby("elapsed_time_s")[metric]
                .median()
                .dropna()
                .sort_index()
            )
            bottom.plot(
                1000.0 * grouped.index.to_numpy(dtype=float),
                grouped.to_numpy(dtype=float),
                color=color,
                linestyle=linestyle,
                marker=marker,
                markerfacecolor="white" if marker == "s" else color,
                markeredgecolor=color,
                markeredgewidth=0.8,
                markersize=3.7,
                linewidth=1.2,
                label=label,
            )
        bottom.set_ylim(-0.03, 1.03)
        bottom.set_xlabel("Elapsed time (ms)")

    axes[0, 0].set_ylabel("Coefficient of variation (%)")
    axes[1, 0].set_ylabel("Leading-cohort Jaccard overlap")
    axes[0, 0].set_ylim(0.0, 20.5)
    for panel, axis in enumerate(axes.flat):
        axis.set_xlim(5.7, 19.8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.text(
            0.015,
            0.98,
            f"({chr(97 + panel)})",
            transform=axis.transAxes,
            va="top",
            ha="left",
            fontweight="bold",
        )
    cv_handles, cv_labels = axes[0, 0].get_legend_handles_labels()
    overlap_handles, overlap_labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        cv_handles,
        cv_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        handlelength=2.8,
    )
    fig.legend(
        overlap_handles,
        overlap_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        handlelength=2.8,
    )
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.15, top=0.88, hspace=0.16, wspace=0.16)

    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / "early_seed_mechanism"
    outputs = {}
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500, "pil_kwargs": {"compression": "tiff_lzw"}}),
        ("png", {"dpi": 300}),
    ):
        path = base.with_suffix(f".{suffix}")
        fig.savefig(path, **kwargs)
        outputs[suffix] = sha256(path)
    plt.close(fig)
    metadata = {
        "status": "complete_bounded_prebreakthrough_mechanism",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "panel_count": 4,
        "case_count": 7,
        "release_seed_case_count": 5,
        "packed_bed_case_count": 3,
        "common_frame_count": 25,
        "outlet_event_observed": False,
        "input_sha256": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in input_paths.items()
        },
        "output_sha256": outputs,
        "scope": (
            "Pre-breakthrough case-level path-selection evidence; not terminal BTC "
            "uncertainty and not an independent-particle confidence interval."
        ),
    }
    (out_dir / "early_seed_mechanism_figure.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> int:
    """Validate the analysis inputs and create the manuscript figure."""
    args = parse_args()
    paths = {
        "summary": Path(args.summary).resolve(),
        "endpoint_cases": Path(args.endpoint_cases).resolve(),
        "evolution_cases": Path(args.evolution_cases).resolve(),
        "evolution_metrics": Path(args.evolution_metrics).resolve(),
        "persistence": Path(args.persistence).resolve(),
        "membership": Path(args.membership).resolve(),
    }
    summarize_inputs(paths)
    metadata = plot(
        pd.read_csv(paths["evolution_metrics"]),
        pd.read_csv(paths["persistence"]),
        Path(args.out_dir).resolve(),
        paths,
    )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
