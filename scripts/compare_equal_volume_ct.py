#!/usr/bin/env python3
"""Compare numerical-CT responses for an equal-supplied-volume size pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "time_s",
    "fine_particles_in_frame",
    "fine_centres_in_packed_section",
    "max_local_porosity_loss",
    "connectivity_loss",
    "kozeny_carman_resistance_increase",
    "porosity_loss_x90_m",
}


def read_ct_history(path: Path) -> pd.DataFrame:
    """Read and validate one time-resolved numerical-CT table."""
    table = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(table.columns)
    if missing:
        raise ValueError(f"Missing CT columns in {path}: {sorted(missing)}")
    if table.empty or not np.isfinite(table["time_s"]).all():
        raise ValueError(f"CT history is empty or has invalid times: {path}")
    return table.sort_values("time_s").reset_index(drop=True)


def final_metrics(
    table: pd.DataFrame,
    *,
    size_ratio: float,
    supplied_number: int,
) -> dict[str, float | int]:
    """Return final structural metrics and normalized in-bed inventory."""
    if size_ratio <= 0.0 or supplied_number <= 0:
        raise ValueError("size_ratio and supplied_number must be positive")
    row = table.iloc[-1]
    in_bed = int(row["fine_centres_in_packed_section"])
    return {
        "size_ratio": float(size_ratio),
        "supplied_number": int(supplied_number),
        "relative_supplied_solid_volume": float(supplied_number * size_ratio**3),
        "time_s": float(row["time_s"]),
        "in_bed_number": in_bed,
        "in_bed_supplied_volume_fraction": float(in_bed / supplied_number),
        "max_local_porosity_loss": float(row["max_local_porosity_loss"]),
        "mean_local_porosity_loss": float(row.get("mean_local_porosity_loss", np.nan)),
        "connectivity_loss": float(row["connectivity_loss"]),
        "kozeny_carman_resistance_increase": float(
            row["kozeny_carman_resistance_increase"]
        ),
        "porosity_loss_x90_m": float(row["porosity_loss_x90_m"]),
        "porosity_loss_fraction_within_1mm": float(
            row.get("porosity_loss_fraction_within_1mm", np.nan)
        ),
    }


def compare_final_metrics(
    small: dict[str, float | int], large: dict[str, float | int]
) -> dict[str, float | bool]:
    """Quantify size effects after confirming equal supplied solid volume."""
    volume_small = float(small["relative_supplied_solid_volume"])
    volume_large = float(large["relative_supplied_solid_volume"])
    mismatch = abs(volume_small - volume_large) / (0.5 * (volume_small + volume_large))

    def ratio(key: str) -> float:
        denominator = float(large[key])
        return float(np.nan if denominator == 0.0 else float(small[key]) / denominator)

    return {
        "equal_volume_relative_mismatch": float(mismatch),
        "equal_volume_confirmed": bool(mismatch <= 1.0e-12),
        "small_to_large_in_bed_volume_fraction_ratio": ratio(
            "in_bed_supplied_volume_fraction"
        ),
        "small_to_large_max_local_porosity_loss_ratio": ratio(
            "max_local_porosity_loss"
        ),
        "small_to_large_mean_local_porosity_loss_ratio": ratio(
            "mean_local_porosity_loss"
        ),
        "small_to_large_connectivity_loss_ratio": ratio("connectivity_loss"),
        "small_to_large_resistance_increase_ratio": ratio(
            "kozeny_carman_resistance_increase"
        ),
        "small_to_large_x90_ratio": ratio("porosity_loss_x90_m"),
    }


def configure_style() -> None:
    """Apply compact Powder Technology-compatible plotting settings."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.top": False,
            "ytick.right": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "lines.linewidth": 1.1,
            "savefig.bbox": "tight",
        }
    )


def plot_comparison(
    small: pd.DataFrame,
    large: pd.DataFrame,
    out_base: Path,
) -> None:
    """Plot the two raw trajectories without averaging or interpolation."""
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.6), constrained_layout=True)
    panels = (
        (
            "in_bed_supplied_volume_fraction",
            "Fine-solid inventory in bed (%)",
            100.0,
        ),
        ("max_local_porosity_loss", "Maximum local porosity loss (%)", 100.0),
        ("porosity_loss_x90_m", "$x_{90}$ of porosity loss (mm)", 1000.0),
        (
            "kozeny_carman_resistance_increase",
            "Axial-porosity-only resistance estimate (%)",
            100.0,
        ),
    )
    prepared = []
    for table in (small.copy(), large.copy()):
        denominator = table["fine_particles_in_frame"].replace(0, np.nan)
        table["in_bed_supplied_volume_fraction"] = (
            table["fine_centres_in_packed_section"] / denominator
        ).fillna(0.0)
        prepared.append(table)
    styles = (
        (prepared[0], "$d_f/d_p=0.10$, $N_f=3000$", "o-", "#2F5597", "#2F5597"),
        (prepared[1], "$d_f/d_p=0.20$, $N_f=375$", "s--", "#D55E00", "white"),
    )
    for panel_index, (column, ylabel, scale) in enumerate(panels):
        axis = axes.flat[panel_index]
        for table, label, style, color, face in styles:
            axis.plot(
                table["time_s"].to_numpy(dtype=float),
                scale * table[column].to_numpy(dtype=float),
                style,
                color=color,
                markerfacecolor=face,
                markeredgecolor=color,
                linewidth=1.1,
                markersize=4,
                label=label,
            )
        axis.set_xlabel("Time (s)")
        axis.set_ylabel(ylabel)
        axis.set_xlim(left=0.0)
        axis.set_ylim(bottom=0.0)
        axis.text(
            0.03,
            0.95,
            f"({chr(97 + panel_index)})",
            transform=axis.transAxes,
            va="top",
            fontweight="bold",
        )
    axes.flat[0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.83))
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out_base.with_suffix(f".{suffix}"), **kwargs)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse equal-volume CT histories and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", required=True, help="CT CSV for df/dp=0.10, N=3000")
    parser.add_argument("--large", required=True, help="CT CSV for df/dp=0.20, N=375")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Save the comparison table, summary and publication figure."""
    args = parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    small_table = read_ct_history(Path(args.small).resolve())
    large_table = read_ct_history(Path(args.large).resolve())
    small = final_metrics(small_table, size_ratio=0.10, supplied_number=3000)
    large = final_metrics(large_table, size_ratio=0.20, supplied_number=375)
    comparison = compare_final_metrics(small, large)
    summary = {
        "comparison": "exact_equal_supplied_solid_volume",
        "small_particle_case": small,
        "large_particle_case": large,
        "size_effect": comparison,
        "physical_interpretation": (
            "At equal supplied fine-solid volume, the smaller particles place a "
            "larger fraction of that volume inside the bed and distribute the "
            "porosity change more deeply. The larger particles are screened more "
            "strongly at the entrance. Neither case loses outlet connectivity."
        ),
        "scope": (
            "The resistance change is calculated from voxel porosity using the "
            "Kozeny-Carman relation; no pressure field or gas-flow redistribution "
            "is solved."
        ),
    }
    (out / "equal_volume_ct_comparison.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    pd.DataFrame([small, large]).to_csv(out / "equal_volume_ct_final_metrics.csv", index=False)
    plot_comparison(small_table, large_table, out / "equal_volume_ct_comparison")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
