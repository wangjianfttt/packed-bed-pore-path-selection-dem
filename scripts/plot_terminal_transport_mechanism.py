#!/usr/bin/env python3
"""Plot finite-window migration mechanisms for one completed transport case."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NAVY = "#2F5597"
SKY = "#56B4E9"
TEAL = "#009E73"
AMBER = "#E69F00"
VERMILION = "#D55E00"
INK = "#24303B"


def configure_style() -> None:
    """Apply the colour-first Powder Technology figure style."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "legend.frameon": False,
            "axes.grid": False,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def percentile_interval(values: pd.Series) -> tuple[float, float, float, float, float]:
    """Return the 5th, 25th, 50th, 75th and 95th percentiles."""
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if clean.size == 0:
        raise ValueError("Cannot summarize an empty trajectory metric")
    return tuple(float(value) for value in np.quantile(clean, [0.05, 0.25, 0.5, 0.75, 0.95]))


def plot_terminal_case(
    summary: pd.DataFrame,
    time_series: pd.DataFrame,
    axial_profile: pd.DataFrame,
    particles: pd.DataFrame,
    out_dir: Path,
    dpi: int = 500,
) -> dict[str, object]:
    """Create a four-panel migration figure and return its numerical summary."""
    if len(summary) != 1:
        raise ValueError("Exactly one completed summary row is required")
    row = summary.iloc[0]
    if str(row["status"]) != "complete":
        raise ValueError("The mechanism figure requires a completed transport case")
    required_time = {"time_s", "mean_x_m", "x99_m", "max_x_m", "btc_total"}
    required_profile = {"x_center_m", "fine_particle_count"}
    required_particles = {
        "net_axial_displacement_m",
        "sampled_transverse_path_m",
        "sampled_backward_path_m",
        "sampled_axial_path_m",
        "sampled_bed_proximity_fraction",
    }
    for frame, required, label in (
        (time_series, required_time, "time series"),
        (axial_profile, required_profile, "axial profile"),
        (particles, required_particles, "particle table"),
    ):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} lacks columns: {sorted(missing)}")

    dp_m = float(row["actual_bed_particle_diameter_m"])
    if not np.isfinite(dp_m) or dp_m <= 0.0:
        raise ValueError("Actual bed-particle diameter must be positive")
    outlet_m = 0.045
    if "outlet_definition" in row and isinstance(row["outlet_definition"], str):
        numeric = [
            float(token)
            for token in re.findall(
                r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?",
                row["outlet_definition"],
            )
        ]
        if numeric:
            outlet_m = numeric[-1]

    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.7), constrained_layout=True)

    ax = axes[0, 0]
    time_ms = time_series["time_s"].to_numpy(dtype=float) * 1.0e3
    series = (
        ("mean_x_m", "Mean", NAVY, "-", None),
        ("x99_m", "99th percentile", TEAL, "--", "s"),
        ("max_x_m", "Leading particle", VERMILION, "-.", "^"),
    )
    marker_every = max(1, len(time_series) // 7)
    for column, label, color, linestyle, marker in series:
        ax.plot(
            time_ms,
            time_series[column].to_numpy(dtype=float) * 1.0e3,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markevery=marker_every,
            markerfacecolor="white" if marker else color,
            linewidth=1.2,
            markersize=4.0,
            label=label,
        )
    ax.axhline(outlet_m * 1.0e3, color=AMBER, linestyle=":", linewidth=1.1, label="Outlet")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Axial position, $x$ (mm)")
    ax.set_ylim(bottom=0.0)
    ax.legend(loc="upper left", bbox_to_anchor=(0.12, 0.995), ncol=2, fontsize=7.5)

    ax = axes[0, 1]
    width_mm = float(np.median(axial_profile["x_center_m"].diff().dropna())) * 1.0e3
    ax.bar(
        axial_profile["x_center_m"].to_numpy(dtype=float) * 1.0e3,
        axial_profile["fine_particle_count"].to_numpy(dtype=float),
        width=0.88 * width_mm,
        color="#B9D8EA",
        edgecolor=NAVY,
        linewidth=0.65,
    )
    ax.axvline(outlet_m * 1.0e3, color=AMBER, linestyle="--", linewidth=1.1)
    ax.text(
        outlet_m * 1.0e3,
        0.97,
        "outlet",
        color="#8A5B00",
        ha="right",
        va="top",
        transform=ax.get_xaxis_transform(),
    )
    ax.set_xlabel("Axial position, $x$ (mm)")
    ax.set_ylabel("Fine-particle count")
    ax.set_xlim(0.0, outlet_m * 1.0e3 * 1.02)

    ax = axes[1, 0]
    proximity = particles["sampled_bed_proximity_fraction"].to_numpy(dtype=float)
    scatter = ax.scatter(
        particles["net_axial_displacement_m"].to_numpy(dtype=float) / dp_m,
        particles["sampled_transverse_path_m"].to_numpy(dtype=float) / dp_m,
        c=proximity,
        cmap="cividis",
        vmin=0.0,
        vmax=1.0,
        s=8,
        alpha=0.58,
        linewidths=0.0,
        rasterized=True,
    )
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.02, fraction=0.055)
    colorbar.set_label("Near-bed exposure fraction")
    colorbar.outline.set_linewidth(0.6)
    ax.set_xlabel(r"Net axial displacement, $\Delta x/d_p$")
    ax.set_ylabel(r"Transverse path, $L_\perp/d_p$")

    ax = axes[1, 1]
    metrics = (
        ("sampled_axial_path_m", "Axial path", NAVY),
        ("sampled_transverse_path_m", "Transverse path", TEAL),
        ("sampled_backward_path_m", "Backward path", VERMILION),
    )
    y_positions = np.arange(len(metrics), dtype=float)
    for y, (column, label, color) in zip(y_positions, metrics):
        q05, q25, q50, q75, q95 = percentile_interval(particles[column] / dp_m)
        ax.plot([q05, q95], [y, y], color=color, linewidth=1.1)
        ax.plot([q25, q75], [y, y], color=color, linewidth=5.0, solid_capstyle="butt")
        ax.plot(q50, y, marker="o", color=color, markerfacecolor="white", markersize=4.5)
    ax.set_yticks(y_positions, [label for _, label, _ in metrics])
    ax.set_xscale("symlog", linthresh=0.05)
    ax.set_xlim(0.0, 19.0)
    ax.set_xticks([0.0, 0.1, 1.0, 10.0], ["0", r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$"])
    ax.set_xlabel("Saved-frame path length, $L/d_p$")
    ax.set_ylim(-0.6, len(metrics) - 0.4)
    ax.invert_yaxis()
    ax.text(0.98, 0.05, "lines: 5th--95th\nthick bars: IQR", ha="right", va="bottom", transform=ax.transAxes, fontsize=7.3, color=INK)

    for label, ax in zip(("(a)", "(b)", "(c)", "(d)"), axes.flat):
        ax.text(0.01, 0.99, label, transform=ax.transAxes, ha="left", va="top", weight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "terminal_transport_mechanism"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".eps"))
    fig.savefig(stem.with_suffix(".png"), dpi=dpi)
    fig.savefig(stem.with_suffix(".tiff"), dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    final_time = float(time_series["time_s"].iloc[-1])
    result = {
        "schema_version": 1,
        "run_id": str(row["run_id"]),
        "status": "complete_terminal_case",
        "observation_time_s": final_time,
        "btc_final": float(row["btc_final"]),
        "outlet_count_final": int(row["outlet_count_final"]),
        "inserted_count_final": int(row["inserted_count_final"]),
        "mean_x_final_mm": float(time_series["mean_x_m"].iloc[-1] * 1.0e3),
        "x99_final_mm": float(time_series["x99_m"].iloc[-1] * 1.0e3),
        "max_x_final_mm": float(time_series["max_x_m"].iloc[-1] * 1.0e3),
        "median_sampled_path_over_dp": float(np.median(particles["sampled_path_length_m"] / dp_m)),
        "median_transverse_path_over_dp": float(np.median(particles["sampled_transverse_path_m"] / dp_m)),
        "median_backward_path_over_dp": float(np.median(particles["sampled_backward_path_m"] / dp_m)),
        "interpretation_scope": (
            "single completed finite-window case; mechanism illustration only, "
            "not a matrix-wide transport conclusion"
        ),
    }
    (stem.with_suffix(".json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    """Parse completed analysis inputs and output controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        required=True,
        help="One-row completed transport summary CSV.",
    )
    parser.add_argument(
        "--time-series",
        required=True,
        help="Completed-case breakthrough and axial-position time-series CSV.",
    )
    parser.add_argument("--axial-profile", required=True, help="Final axial-profile CSV.")
    parser.add_argument("--particles", required=True, help="Particle-level trajectory CSV.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dpi", type=int, default=500)
    return parser.parse_args()


def main() -> int:
    """Generate the mechanism figure and machine-readable summary."""
    args = parse_args()
    summary_path = Path(args.summary)
    if summary_path.suffix.lower() != ".csv":
        raise ValueError("--summary must be a one-row completed transport summary CSV")
    result = plot_terminal_case(
        pd.read_csv(summary_path),
        pd.read_csv(args.time_series),
        pd.read_csv(args.axial_profile),
        pd.read_csv(args.particles),
        Path(args.out_dir),
        dpi=args.dpi,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
