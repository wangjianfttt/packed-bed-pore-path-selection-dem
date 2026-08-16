#!/usr/bin/env python3
"""Plot force, contact, and numerical-CT component verification benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-dir", required=True)
    parser.add_argument(
        "--voxel-csv",
        help=(
            "Voxel-geometry validation CSV. By default, use the production "
            "validation table next to the validation-results directory."
        ),
    )
    parser.add_argument("--out", required=True, help="Output path without extension.")
    return parser.parse_args()


def configure_style() -> None:
    """Apply compact, colorblind-safe publication defaults."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.3,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "lines.linewidth": 1.1,
            "legend.frameon": False,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one source-data file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    """Raise a clear error when an input table lacks required columns."""
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} lacks required columns: {missing}")


def plot(validation_dir: Path, voxel_csv: Path, out: Path) -> dict[str, object]:
    """Create and export a four-panel component-verification figure."""
    stokes_path = validation_dir / "single_particle_stokes_velocity.csv"
    orthogonal_path = validation_dir / "single_particle_orthogonal_forces.csv"
    stokes = pd.read_csv(stokes_path)
    orthogonal = pd.read_csv(
        orthogonal_path
    )
    collision_dir = (
        validation_dir
        / "fine_bed_collision_limitforce_calibrated"
        / "dt5p0em10"
    )
    collision_path = collision_dir / "trajectory.csv"
    collision_metrics_path = collision_dir / "collision_metrics.json"
    collision = pd.read_csv(collision_path)
    collision_metrics = json.loads(
        collision_metrics_path.read_text(encoding="utf-8")
    )
    voxel = pd.read_csv(voxel_csv)
    require_columns(
        voxel,
        {
            "geometry",
            "voxel_size_over_radius",
            "absolute_relative_volume_error",
        },
        "voxel-geometry table",
    )
    configure_style()
    figure_size_inches = (7.20, 5.05)
    fig, axes = plt.subplots(2, 2, figsize=figure_size_inches)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    ax_a.plot(stokes["time_s"] * 1000.0, stokes["vx_analytical_m_s"], color="#2F5597", linestyle="-", label="Analytical")
    ax_a.plot(stokes["time_s"] * 1000.0, stokes["vx_dem_m_s"], color="#D55E00", linestyle="--", label="LIGGGHTS")
    ax_a.set_xlabel("Time (ms)")
    ax_a.set_ylabel(r"Particle velocity, $v_x$ (m/s)")
    ax_a.legend(loc="lower right")

    x0 = float(orthogonal["x"].iloc[0])
    z0 = float(orthogonal["z"].iloc[0])
    ax_b.plot(
        (orthogonal["x_analytical_m"] - x0) * 1000.0,
        (z0 - orthogonal["z_analytical_m"]) * 1000.0,
        color="#2F5597",
        linestyle="-",
        label="Analytical",
    )
    ax_b.plot(
        (orthogonal["x"] - x0) * 1000.0,
        (z0 - orthogonal["z"]) * 1000.0,
        color="#D55E00",
        linestyle="none",
        marker="o",
        markerfacecolor="white",
        markeredgecolor="#D55E00",
        markersize=2.0,
        markevery=8,
        label="LIGGGHTS",
    )
    ax_b.set_xlabel(r"Axial displacement, $\Delta x$ (mm)")
    ax_b.set_ylabel(r"Downward displacement, $-\Delta z$ (mm)")
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.15, 1.0))

    dt_s = float(collision_metrics["dt_s"])
    time_us = collision["timestep"] * dt_s * 1.0e6
    ax_c.plot(time_us, collision["vx_left_m_s"], color="#009E73", linestyle="-", label="Bed particle")
    ax_c.plot(time_us, collision["vx_right_m_s"], color="#D55E00", linestyle="--", label="Fine particle")
    ax_c.axvspan(
        collision_metrics["first_contact_timestep"] * dt_s * 1.0e6,
        collision_metrics["last_contact_timestep"] * dt_s * 1.0e6,
        color="#FBF2D8",
        linewidth=0,
    )
    ax_c.text(
        0.98,
        0.06,
        rf"$e_{{\rm target}}=0.500$" + "\n" + rf"$e_{{\rm DEM}}={collision_metrics['measured_restitution']:.6f}$",
        transform=ax_c.transAxes,
        ha="right",
        va="bottom",
    )
    ax_c.set_xlabel(r"Time ($\mu$s)")
    ax_c.set_ylabel(r"Particle velocity, $v_x$ (m/s)")
    ax_c.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.01),
        ncol=2,
        borderaxespad=0.0,
        columnspacing=0.9,
        handlelength=2.2,
    )

    geometry_styles = {
        "single_sphere": ("#2F5597", "o", "-", "Single sphere"),
        "overlapping_equal_spheres": (
            "#7A5195",
            "s",
            "--",
            "Overlapping-sphere union",
        ),
    }
    for geometry, (color, marker, linestyle, label) in geometry_styles.items():
        subset = voxel.loc[voxel["geometry"] == geometry].sort_values(
            "voxel_size_over_radius", ascending=False
        )
        if subset.empty:
            raise ValueError(f"Missing voxel geometry: {geometry}")
        ax_d.plot(
            subset["voxel_size_over_radius"],
            100.0 * subset["absolute_relative_volume_error"],
            color=color,
            marker=marker,
            markerfacecolor="white",
            markeredgecolor=color,
            markersize=4.2,
            linestyle=linestyle,
            label=label,
        )
    guide_x = np.array([0.05, 0.20])
    ax_d.plot(guide_x, 0.45 * guide_x / 0.05, color="#6E7781", linestyle=":", linewidth=0.8, label=r"$O(h)$ guide")
    ax_d.plot(guide_x, 0.45 * (guide_x / 0.05) ** 2, color="#9A6A03", linestyle="-.", linewidth=0.8, label=r"$O(h^2)$ guide")
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.invert_xaxis()
    ax_d.set_xlabel(r"Voxel size/radius, $h/r$")
    ax_d.set_ylabel("Absolute solid-volume error (%)")
    ax_d.legend(loc="lower left", fontsize=8.0)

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

    fig.subplots_adjust(left=0.095, right=0.99, bottom=0.10, top=0.95, wspace=0.30, hspace=0.38)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".eps"), format="eps")
    fig.savefig(out.with_suffix(".png"), dpi=500)
    fig.savefig(
        out.with_suffix(".tiff"),
        dpi=500,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)
    source_paths = (
        stokes_path,
        orthogonal_path,
        collision_path,
        collision_metrics_path,
        voxel_csv,
    )
    summary = {
        "status": "complete",
        "panel_count": 4,
        "panel_layout": "2x2 component-verification grid",
        "figure_size_inches": list(figure_size_inches),
        "export_dpi": 500,
        "collision_target_restitution": 0.5,
        "collision_measured_restitution": float(
            collision_metrics["measured_restitution"]
        ),
        "maximum_voxel_volume_error_at_h_over_r_0p1_percent": float(
            100.0
            * voxel.loc[
                np.isclose(voxel["voxel_size_over_radius"], 0.1),
                "absolute_relative_volume_error",
            ].max()
        ),
        "maximum_voxel_volume_error_at_h_over_r_0p05_percent": float(
            100.0
            * voxel.loc[
                np.isclose(voxel["voxel_size_over_radius"], 0.05),
                "absolute_relative_volume_error",
            ].max()
        ),
        "scope": (
            "Analytical checks of prescribed force integration, contact response, "
            "and centre-sampled voxel geometry; not experimental validation of "
            "gas-swept packed-bed transport or CT segmentation."
        ),
        "input_sha256": {
            str(path.resolve()): sha256(path) for path in source_paths
        },
    }
    metadata_path = out.parent / f"{out.name}_figure.json"
    metadata_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    """Generate PDF/EPS vectors and 500 dpi PNG/TIFF review outputs."""
    args = parse_args()
    validation_dir = Path(args.validation_dir).resolve()
    voxel_csv = (
        Path(args.voxel_csv).resolve()
        if args.voxel_csv
        else validation_dir.parent
        / "production"
        / "voxel_geometry_validation"
        / "voxel_geometry_validation.csv"
    )
    plot(validation_dir, voxel_csv, Path(args.out).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
