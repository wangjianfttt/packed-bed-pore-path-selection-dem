#!/usr/bin/env python3
"""Summarize resolution sensitivity of terminal numerical-CT topology metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "voxel_size_um",
    "clean_pore_euler_characteristic",
    "loaded_pore_euler_characteristic",
    "delta_pore_euler_density_m3",
    "clean_interface_box_dimension",
    "loaded_interface_box_dimension",
    "delta_interface_box_dimension",
    "clean_interface_fit_r2",
    "loaded_interface_fit_r2",
}


def prepare_resolution_summary(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Calculate resolution comparisons without treating voxel metrics as invariants."""
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"topology table lacks columns: {sorted(missing)}")
    table = frame.copy().sort_values("voxel_size_um", ascending=False)
    if len(table) < 3 or table["voxel_size_um"].duplicated().any():
        raise ValueError("at least three unique voxel resolutions are required")
    numeric = table[list(REQUIRED_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("topology table contains non-finite values")
    clean_chi = table["clean_pore_euler_characteristic"].to_numpy(dtype=float)
    loaded_chi = table["loaded_pore_euler_characteristic"].to_numpy(dtype=float)
    if np.any(clean_chi == 0.0):
        raise ValueError("relative Euler changes require nonzero clean-bed values")
    table["relative_abs_euler_change_percent"] = (
        (np.abs(loaded_chi) - np.abs(clean_chi)) / np.abs(clean_chi) * 100.0
    )
    table["delta_interface_box_dimension_x1e4"] = (
        table["delta_interface_box_dimension"] * 1.0e4
    )
    finest = table.iloc[-1]
    middle = table.iloc[-2]
    coarse = table.iloc[0]

    def relative_difference(reference: float, value: float) -> float:
        """Return the absolute relative difference from a nonzero reference."""
        if reference == 0.0:
            raise ValueError("relative comparison requires a nonzero reference")
        return abs(value - reference) / abs(reference)

    delta_fine = float(finest["delta_interface_box_dimension"])
    result = {
        "status": "complete_terminal_topology_resolution_interpretation",
        "resolution_count": int(len(table)),
        "voxel_sizes_um": table["voxel_size_um"].astype(float).tolist(),
        "interface_fit_r2_minimum": float(
            min(table["clean_interface_fit_r2"].min(), table["loaded_interface_fit_r2"].min())
        ),
        "interface_delta_range": {
            "minimum": float(table["delta_interface_box_dimension"].min()),
            "maximum": float(table["delta_interface_box_dimension"].max()),
        },
        "interface_delta_50_vs_25_relative_difference": relative_difference(
            delta_fine, float(middle["delta_interface_box_dimension"])
        ),
        "interface_delta_100_vs_25_relative_difference": relative_difference(
            delta_fine, float(coarse["delta_interface_box_dimension"])
        ),
        "relative_abs_euler_change_percent": {
            str(float(row.voxel_size_um)): float(row.relative_abs_euler_change_percent)
            for row in table.itertuples()
        },
        "interpretation": (
            "The loaded-minus-clean apparent interface-exponent increment is small "
            "and similar at 25 and 50 um. In contrast, the Euler response remains "
            "strongly resolution dependent. Euler number is therefore retained only "
            "as an exploratory descriptor and is not used as evidence of a topology "
            "transition or as an independent clogging criterion."
        ),
    }
    return table, result


def configure_style() -> None:
    """Apply the colour-first journal plotting style used by Paper 1."""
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


def plot_resolution_summary(table: pd.DataFrame, output_stem: Path) -> None:
    """Plot clean-loaded topology values and their resolution dependence."""
    configure_style()
    ordered = table.sort_values("voxel_size_um", ascending=False)
    x = ordered["voxel_size_um"].to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.55))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.23, top=0.80, wspace=0.42)
    axes[0].plot(
        x,
        ordered["clean_interface_box_dimension"],
        color="#2F5597",
        marker="o",
        linewidth=1.15,
        markersize=4.5,
        label="Clean bed",
    )
    axes[0].plot(
        x,
        ordered["loaded_interface_box_dimension"],
        color="#D55E00",
        marker="s",
        markerfacecolor="white",
        linewidth=1.15,
        linestyle="--",
        markersize=4.5,
        label="Loaded bed",
    )
    axes[1].plot(
        x,
        ordered["delta_interface_box_dimension_x1e4"],
        color="#009E73",
        marker="D",
        linewidth=1.15,
        markersize=4.5,
    )
    axes[2].plot(
        x,
        ordered["relative_abs_euler_change_percent"],
        color="#CC79A7",
        marker="^",
        linewidth=1.15,
        linestyle="-.",
        markersize=4.8,
    )
    axes[0].set_ylabel(r"Apparent interface exponent, $D_I$")
    axes[1].set_ylabel(r"Interface change, $10^4\Delta D_I$")
    axes[2].set_ylabel(r"Relative change in $|\chi|$ (%)")
    for index, axis in enumerate(axes):
        axis.set_xlabel(r"Voxel size ($\mu$m)")
        axis.set_xticks([25, 50, 100])
        axis.set_xlim(105, 20)
        axis.text(
            0.0,
            1.08,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            fontweight="bold",
            clip_on=False,
        )
    axes[0].legend(loc="best")
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500, "pil_kwargs": {"compression": "tiff_lzw"}}),
        ("png", {"dpi": 300}),
    ):
        fig.savefig(output_stem.with_suffix(f".{suffix}"), bbox_inches="tight", **kwargs)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse the topology table and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology-csv", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write derived metrics, interpretation and publication figure."""
    args = parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    table, summary = prepare_resolution_summary(
        pd.read_csv(Path(args.topology_csv).resolve())
    )
    table.to_csv(out / "terminal_ct_topology_resolution_summary.csv", index=False)
    (out / "terminal_ct_topology_resolution_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_resolution_summary(table, out / "terminal_ct_topology_resolution")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
