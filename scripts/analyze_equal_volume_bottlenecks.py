#!/usr/bin/env python3
"""Quantify where particle-size discrimination accumulates across bed-entry stages."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


STAGE_ORDER = (
    "passable static route -> entry",
    "entry -> 0.25 dp",
    "0.25 dp -> 0.5 dp",
    "0.5 dp -> 1 dp",
    "1 dp -> 2 dp",
)

CUMULATIVE_TO_ONE_DP = (
    "static route nominally passable",
    "entered packed section",
    "maximum depth >= 0.25 dp",
    "maximum depth >= 0.5 dp",
    "maximum depth >= 1 dp",
)


def decompose_stage_discrimination(summary: dict[str, Any]) -> dict[str, Any]:
    """Return stagewise survival losses and finite size-discrimination increments.

    The discrimination increment is ``ln(p_small / p_large)`` for a transition.
    A positive value means that the larger particles are filtered more strongly at
    that stage. Transitions with zero survival are retained but not assigned an
    infinite numerical value.
    """
    pair = summary.get("pair_comparison", {})
    small_id = pair.get("smaller_run_id")
    large_id = pair.get("larger_run_id")
    runs = summary.get("conditional_transitions", {}).get("runs", {})
    if small_id not in runs or large_id not in runs:
        raise ValueError("Summary lacks the two equal-volume transition records")
    if pair.get("comparison_basis") != "equal_supplied_fine_solid_volume":
        raise ValueError("Comparison is not based on equal supplied fine-solid volume")

    small = runs[small_id].get("transitions", {})
    large = runs[large_id].get("transitions", {})
    rows: list[dict[str, Any]] = []
    for stage in STAGE_ORDER:
        if stage not in small or stage not in large:
            raise ValueError(f"Missing transition: {stage}")
        p_small = float(small[stage]["conditional_probability"])
        p_large = float(large[stage]["conditional_probability"])
        if not (0.0 <= p_small <= 1.0 and 0.0 <= p_large <= 1.0):
            raise ValueError(f"Invalid conditional probability for {stage}")
        finite = p_small > 0.0 and p_large > 0.0
        rows.append(
            {
                "stage": stage,
                "small_probability": p_small,
                "large_probability": p_large,
                "small_wilson_lower": float(small[stage]["wilson_lower"]),
                "small_wilson_upper": float(small[stage]["wilson_upper"]),
                "large_wilson_lower": float(large[stage]["wilson_lower"]),
                "large_wilson_upper": float(large[stage]["wilson_upper"]),
                "small_loss_fraction": 1.0 - p_small,
                "large_loss_fraction": 1.0 - p_large,
                "large_to_small_probability_ratio": (
                    p_large / p_small if p_small > 0.0 else None
                ),
                "log_size_discrimination_increment": (
                    math.log(p_small / p_large) if finite else None
                ),
                "zero_survival_observed": not finite,
            }
        )

    finite_rows = [
        row for row in rows if row["log_size_discrimination_increment"] is not None
    ]
    ranked = sorted(
        finite_rows,
        key=lambda row: float(row["log_size_discrimination_increment"]),
        reverse=True,
    )
    cumulative_rows: list[dict[str, Any]] = []
    previous_discrimination = 0.0
    for stage in CUMULATIVE_TO_ONE_DP:
        cumulative = {}
        for label, run_id in (("small", small_id), ("large", large_id)):
            stage_map = {
                row["stage"]: float(row["fraction_of_supplied"])
                for row in summary[run_id].get("stages", [])
            }
            if stage not in stage_map or not 0.0 < stage_map[stage] <= 1.0:
                raise ValueError(f"Missing positive cumulative survival at {stage}")
            cumulative[label] = stage_map[stage]
        discrimination = math.log(cumulative["small"] / cumulative["large"])
        increment = discrimination - previous_discrimination
        cumulative_rows.append(
            {
                "stage": stage,
                "small_fraction_of_supplied": cumulative["small"],
                "large_fraction_of_supplied": cumulative["large"],
                "cumulative_log_size_discrimination": discrimination,
                "incremental_log_size_discrimination": increment,
            }
        )
        previous_discrimination = discrimination
    total_to_one_dp = cumulative_rows[-1]["cumulative_log_size_discrimination"]
    if total_to_one_dp <= 0.0:
        raise ValueError("Cumulative size discrimination at 1 dp must be positive")
    for row in cumulative_rows:
        row["fraction_of_total_log_discrimination_to_one_dp"] = (
            row["incremental_log_size_discrimination"] / total_to_one_dp
        )
    phase_contributions = {
        "static_route_availability": cumulative_rows[0][
            "fraction_of_total_log_discrimination_to_one_dp"
        ],
        "realized_inlet_utilization": cumulative_rows[1][
            "fraction_of_total_log_discrimination_to_one_dp"
        ],
        "post_entry_penetration_to_one_dp": sum(
            row["fraction_of_total_log_discrimination_to_one_dp"]
            for row in cumulative_rows[2:]
        ),
    }
    closure_error = abs(
        sum(row["incremental_log_size_discrimination"] for row in cumulative_rows)
        - total_to_one_dp
    )
    return {
        "comparison_basis": "equal_supplied_fine_solid_volume",
        "smaller_run_id": small_id,
        "larger_run_id": large_id,
        "metric_definition": "ln(p_small/p_large) for each conditional transition",
        "stages": rows,
        "finite_stage_ranking": [
            {
                "rank": rank,
                "stage": row["stage"],
                "log_size_discrimination_increment": row[
                    "log_size_discrimination_increment"
                ],
            }
            for rank, row in enumerate(ranked, start=1)
        ],
        "exact_cumulative_decomposition_to_one_dp": {
            "definition": (
                "Successive increments in ln(S_small/S_large), where S is the "
                "fraction of all supplied particles surviving each cumulative stage."
            ),
            "stages": cumulative_rows,
            "total_log_size_discrimination_to_one_dp": total_to_one_dp,
            "phase_contribution_fractions": phase_contributions,
            "fraction_arising_after_static_route_availability": (
                1.0 - phase_contributions["static_route_availability"]
            ),
            "additive_closure_error": closure_error,
        },
        "interpretation": (
            "Particle-size discrimination is distributed across serial entry and "
            "penetration stages rather than being reducible to one binary pore-route test."
        ),
        "scope": (
            "Descriptive comparison for one common bed; independent-bed repeats are "
            "required before assigning packing-level uncertainty."
        ),
    }


def configure_style() -> None:
    """Apply compact colour-first Elsevier plotting defaults."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "legend.frameon": False,
            "savefig.bbox": "tight",
        }
    )


def plot_decomposition(
    summary: dict[str, Any], result: dict[str, Any], out_dir: Path
) -> None:
    """Plot cumulative survival, transition probabilities, and size discrimination."""
    configure_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    small_id = result["smaller_run_id"]
    large_id = result["larger_run_id"]
    stage_labels = ["Route", "Entry", r"$0.25d_p$", r"$0.5d_p$", r"$1d_p$", r"$2d_p$"]
    transition_labels = ["R-E", "E-0.25", "0.25-0.5", "0.5-1", "1-2"]

    def cumulative(run_id: str) -> np.ndarray:
        stages = sorted(summary[run_id]["stages"], key=lambda row: row["stage_order"])
        selected = stages[:6]
        if len(selected) != 6:
            raise ValueError(f"Incomplete cumulative stage sequence for {run_id}")
        return np.asarray([row["fraction_of_supplied"] for row in selected], dtype=float)

    figure, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    x_values = np.arange(6)
    for run_id, color, marker, line_style in (
        (small_id, "#2F5597", "o", "-"),
        (large_id, "#D55E00", "s", "--"),
    ):
        ratio = float(summary[run_id]["df_over_dp"])
        axes[0].plot(
            x_values,
            cumulative(run_id),
            color=color,
            marker=marker,
            linestyle=line_style,
            linewidth=1.15,
            markersize=4,
            label=rf"$d_f/d_p={ratio:g}$",
        )
    axes[0].set_xticks(x_values)
    axes[0].set_xticklabels(stage_labels, rotation=35, ha="right")
    axes[0].set_ylabel("Fraction of supplied particles")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].legend(loc="upper right")

    tx = np.arange(len(result["stages"]))
    for prefix, color, marker, line_style, label in (
        ("small", "#2F5597", "o", "-", r"$d_f/d_p=0.10$"),
        ("large", "#D55E00", "s", "--", r"$d_f/d_p=0.20$"),
    ):
        probability = np.asarray(
            [row[f"{prefix}_probability"] for row in result["stages"]], dtype=float
        )
        lower = np.asarray(
            [row[f"{prefix}_wilson_lower"] for row in result["stages"]], dtype=float
        )
        upper = np.asarray(
            [row[f"{prefix}_wilson_upper"] for row in result["stages"]], dtype=float
        )
        axes[1].errorbar(
            tx,
            probability,
            yerr=np.vstack([probability - lower, upper - probability]),
            color=color,
            marker=marker,
            linestyle=line_style,
            linewidth=1.15,
            markersize=4,
            capsize=2,
            label=label,
        )
    axes[1].set_xticks(tx)
    axes[1].set_xticklabels(transition_labels, rotation=35, ha="right")
    axes[1].set_ylabel("Conditional passage probability")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend(loc="upper right")

    exact_rows = result["exact_cumulative_decomposition_to_one_dp"]["stages"]
    finite_x = np.arange(len(exact_rows))
    finite_y = [row["incremental_log_size_discrimination"] for row in exact_rows]
    bars = axes[2].bar(
        finite_x,
        finite_y,
        width=0.68,
        facecolor="#E69F00",
        edgecolor="#5B6573",
        linewidth=0.75,
    )
    for bar, row in zip(bars, exact_rows):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.025,
            f"{100.0 * row['fraction_of_total_log_discrimination_to_one_dp']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.5,
        )
    axes[2].set_xticks(finite_x)
    axes[2].set_xticklabels(
        ["S-R", "R-E", "E-0.25", "0.25-0.5", "0.5-1"],
        rotation=35,
        ha="right",
    )
    axes[2].set_ylabel(r"Increment in $\ln(S_{0.10}/S_{0.20})$")
    axes[2].set_ylim(0.0, 1.20)

    for label, axis in zip(("(a)", "(b)", "(c)"), axes):
        axis.text(
            0.0,
            1.03,
            label,
            transform=axis.transAxes,
            va="bottom",
            fontweight="bold",
        )
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    figure.tight_layout()
    base = out_dir / "equal_volume_serial_filtering"
    figure.savefig(base.with_suffix(".pdf"))
    figure.savefig(base.with_suffix(".eps"))
    figure.savefig(base.with_suffix(".tiff"), dpi=500)
    figure.savefig(base.with_suffix(".png"), dpi=300)
    plt.close(figure)


def write_outputs(result: dict[str, Any], json_path: Path, csv_path: Path) -> None:
    """Write strict JSON and a flat stage table."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    fields = list(result["stages"][0])
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result["stages"])
    cumulative_path = csv_path.with_name("cumulative_log_discrimination_to_one_dp.csv")
    cumulative_rows = result["exact_cumulative_decomposition_to_one_dp"]["stages"]
    with cumulative_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cumulative_rows[0]))
        writer.writeheader()
        writer.writerows(cumulative_rows)


def main() -> int:
    """Run the equal-volume stage decomposition from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    result = decompose_stage_discrimination(summary)
    write_outputs(result, args.out_json, args.out_csv)
    plot_decomposition(summary, result, args.figure_dir or args.out_json.parent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
