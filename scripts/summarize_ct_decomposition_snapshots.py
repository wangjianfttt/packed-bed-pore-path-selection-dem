#!/usr/bin/env python3
"""Summarize connected-void-loss decomposition from numerical-CT snapshots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def read_snapshot(label: str, path: Path) -> dict[str, object]:
    """Read one CT summary and return validated decomposition metrics."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    latest = payload.get("latest", {})
    required = {
        "solver_completion_fraction",
        "time_s",
        "fine_particles_in_frame",
        "fine_centres_in_packed_section",
        "connectivity_loss",
        "direct_void_occupation_contribution_to_connected_loss",
        "disconnected_void_change_contribution_to_connected_loss",
        "connected_void_loss_decomposition_residual",
        "combined_reaches_outlet",
        "kozeny_carman_resistance_increase",
    }
    missing = required.difference(latest)
    if missing:
        raise ValueError(f"{path} lacks CT fields: {sorted(missing)}")
    total = float(latest["connectivity_loss"])
    direct = float(
        latest["direct_void_occupation_contribution_to_connected_loss"]
    )
    isolated = float(
        latest["disconnected_void_change_contribution_to_connected_loss"]
    )
    residual = float(latest["connected_void_loss_decomposition_residual"])
    values = np.asarray([total, direct, isolated, residual], dtype=float)
    if not np.isfinite(values).all() or total <= 0.0:
        raise ValueError(f"{path} has invalid decomposition values")
    closure_tolerance = 5.0e-10
    if (
        abs(total - direct - isolated) > closure_tolerance
        or abs(residual) > closure_tolerance
    ):
        raise ValueError(f"{path} does not close the connected-void identity")
    completion = float(latest["solver_completion_fraction"])
    if not 0.0 < completion <= 1.0:
        raise ValueError(f"{path} has invalid solver completion")
    return {
        "label": label,
        "trajectory_status": str(payload.get("status", "unknown")),
        "solver_completion_fraction": completion,
        "time_s": float(latest["time_s"]),
        "fine_particles_in_frame": int(latest["fine_particles_in_frame"]),
        "fine_centres_in_packed_section": int(
            latest["fine_centres_in_packed_section"]
        ),
        "connectivity_loss": total,
        "direct_void_occupation_contribution": direct,
        "disconnected_void_change_contribution": isolated,
        "direct_occupation_share_of_total": direct / total,
        "newly_isolated_share_of_total": isolated / total,
        "decomposition_residual": residual,
        "combined_reaches_outlet": bool(latest["combined_reaches_outlet"]),
        "kozeny_carman_resistance_increase": float(
            latest["kozeny_carman_resistance_increase"]
        ),
        "source_path": str(path.resolve()),
    }


def configure_style() -> None:
    """Apply compact color-first journal plotting settings."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_summary(table: pd.DataFrame, out_base: Path) -> None:
    """Plot absolute connected-void loss and the isolated-void share."""
    configure_style()
    x = np.arange(len(table), dtype=float)
    total = 100.0 * table["connectivity_loss"].to_numpy(dtype=float)
    direct = 100.0 * table[
        "direct_void_occupation_contribution"
    ].to_numpy(dtype=float)
    isolated_share = 100.0 * table[
        "newly_isolated_share_of_total"
    ].to_numpy(dtype=float)
    colors = ("#2F5597", "#009E73", "#D55E00", "#E69F00")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.25))
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.24, top=0.84, wspace=0.20)
    axes[0].bar(
        x,
        direct,
        color="#79BCE8",
        edgecolor="#2F5597",
        hatch="///",
        linewidth=0.75,
        label="Direct void occupation",
    )
    axes[0].plot(
        x,
        total,
        linestyle="none",
        marker="D",
        color="#009E73",
        markersize=4.5,
        label="Total connected-void loss",
    )
    axes[0].set_ylabel("Contribution to clean connected void (%)")

    for index, value in enumerate(isolated_share):
        axes[1].bar(
            x[index],
            value,
            color=colors[index % len(colors)],
            edgecolor="#333333",
            linewidth=0.75,
            hatch=("", "//", "..", "xx")[index % 4],
        )
    axes[1].set_ylabel("Newly isolated share of total loss (%)")
    axes[1].set_ylim(bottom=0.0)

    labels = [
        label.replace("df/dp", r"$d_f/d_p$").replace(", N", "\n$N$")
        for label in table["label"].astype(str)
    ]
    for index, axis in enumerate(axes):
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=12, ha="right")
        axis.text(
            0.0,
            1.02,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            va="bottom",
            fontweight="bold",
        )
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        handletextpad=0.5,
        columnspacing=1.4,
    )
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out_base.with_suffix(f".{suffix}"), **kwargs)
    plt.close(fig)


def parse_case(value: str) -> tuple[str, Path]:
    """Parse one ``LABEL=summary.json`` command-line case specification."""
    if "=" not in value:
        raise argparse.ArgumentTypeError("--case must use LABEL=summary.json")
    label, path = value.rsplit("=", 1)
    if not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("--case label and path must be nonempty")
    return label.strip(), Path(path).expanduser()


def main() -> int:
    """Read CT summaries and save a table, metadata and publication exports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", type=parse_case, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if len(args.case) < 2:
        parser.error("at least two --case values are required")
    rows = [read_snapshot(label, path.resolve()) for label, path in args.case]
    table = pd.DataFrame(rows)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "ct_decomposition_snapshots.csv", index=False)
    summary = {
        "case_count": len(table),
        "all_terminal": bool(
            table["trajectory_status"].eq("complete_trajectory").all()
        ),
        "all_loaded_masks_reach_outlet": bool(
            table["combined_reaches_outlet"].to_numpy(dtype=bool).all()
        ),
        "direct_occupation_share_range": {
            "minimum": float(table["direct_occupation_share_of_total"].min()),
            "maximum": float(table["direct_occupation_share_of_total"].max()),
        },
        "newly_isolated_share_range": {
            "minimum": float(table["newly_isolated_share_of_total"].min()),
            "maximum": float(table["newly_isolated_share_of_total"].max()),
        },
        "interpretation_scope": (
            "Nonterminal rows are progress diagnostics only and must not be used "
            "as final manuscript evidence."
        ),
    }
    (out / "ct_decomposition_snapshots.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_summary(table, out / "ct_decomposition_snapshots")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
