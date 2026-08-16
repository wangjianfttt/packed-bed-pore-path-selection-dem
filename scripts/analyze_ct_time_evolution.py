#!/usr/bin/env python3
"""Track numerical-CT deposition and pore-connectivity responses over time."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from analyze_delaunay_pore_throats import read_liggghts_centres  # noqa: E402
from analyze_geometric_clogging_branch import (  # noqa: E402
    BED_RADIUS_M,
    VOXEL_SIZE_M,
    axial_connected_void_area_profile,
    axial_connected_void_area_metrics,
    axial_porosity,
    connected_void_loss_decomposition,
    kozeny_carman_resistance_ratio,
    physical_domain_from_bed_centres,
    porosity_loss_spatial_extent,
    void_connectivity_metrics,
    voxelize_spheres,
)
from analyze_open_outlet_transport import read_type2_frame, sorted_dump_paths  # noqa: E402


def select_snapshot_paths(paths: list[Path], count: int) -> list[Path]:
    """Select approximately uniform saved-frame indices including both endpoints."""
    if count < 2:
        raise ValueError("Snapshot count must be at least two")
    if not paths:
        raise ValueError("No type-2 dump paths were supplied")
    indices = np.unique(np.rint(np.linspace(0, len(paths) - 1, min(count, len(paths)))).astype(int))
    return [paths[index] for index in indices]


def intersecting_spheres(frame, domain: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Return fine-particle spheres intersecting the fixed physical packed section."""
    centres = np.column_stack((frame.x, frame.y, frame.z)).astype(float)
    radii = np.asarray(frame.radii, dtype=float)
    if len(centres) != len(radii) or not np.isfinite(centres).all():
        raise ValueError("Fine-particle frame contains invalid sphere data")
    upper = np.asarray(domain, dtype=float)
    mask = np.all(centres + radii[:, None] > 0.0, axis=1) & np.all(
        centres - radii[:, None] < upper, axis=1
    )
    return centres[mask], radii[mask]


def snapshot_metrics(
    frame,
    bed_solid: np.ndarray,
    baseline_porosity: np.ndarray,
    baseline_connectivity: dict[str, float | bool | int],
    domain: tuple[float, float, float],
    *,
    dt_s: float,
    final_step: int,
    voxel_size_m: float = VOXEL_SIZE_M,
) -> dict[str, float | int | bool]:
    """Calculate local and bed-scale CT responses for one saved particle frame."""
    if dt_s <= 0.0 or final_step <= 0:
        raise ValueError("dt_s and final_step must be positive")
    centres, radii = intersecting_spheres(frame, domain)
    combined = voxelize_spheres(
        centres,
        radii,
        domain=domain,
        voxel_size=voxel_size_m,
        initial=bed_solid,
    )
    current_porosity = axial_porosity(combined)
    local_loss = np.clip(
        (baseline_porosity - current_porosity) / np.maximum(baseline_porosity, 1.0e-12),
        0.0,
        1.0,
    )
    current_connectivity = void_connectivity_metrics(combined)
    connected_area = axial_connected_void_area_metrics(
        bed_solid, combined, voxel_size_m=voxel_size_m
    )
    connectivity_decomposition = connected_void_loss_decomposition(
        baseline_connectivity, current_connectivity
    )
    clean_connected = float(baseline_connectivity["connected_void_volume_fraction"])
    loaded_connected = float(current_connectivity["connected_void_volume_fraction"])
    connectivity_loss = (
        0.0 if clean_connected == 0.0 else (clean_connected - loaded_connected) / clean_connected
    )
    resistance_ratio = kozeny_carman_resistance_ratio(
        baseline_porosity, current_porosity
    )
    x = (np.arange(len(local_loss), dtype=float) + 0.5) * voxel_size_m
    extent = porosity_loss_spatial_extent(x, baseline_porosity, current_porosity)
    all_x = np.asarray(frame.x, dtype=float)
    return {
        "timestep": int(frame.timestep),
        "time_s": float(frame.timestep * dt_s),
        "solver_completion_fraction": float(frame.timestep / final_step),
        "fine_particles_in_frame": int(len(all_x)),
        "fine_particles_intersecting_ct_domain": int(len(centres)),
        "fine_centres_upstream": int(np.count_nonzero(all_x < 0.0)),
        "fine_centres_in_packed_section": int(
            np.count_nonzero((all_x >= 0.0) & (all_x < domain[0]))
        ),
        "fine_centres_downstream": int(np.count_nonzero(all_x >= domain[0])),
        "max_local_porosity_loss": float(np.max(local_loss)),
        "mean_local_porosity_loss": float(np.mean(local_loss)),
        "baseline_voxel_porosity": float(np.mean(~bed_solid)),
        "combined_voxel_porosity": float(np.mean(~combined)),
        "baseline_inlet_connected_void_volume_fraction": clean_connected,
        "combined_inlet_connected_void_volume_fraction": loaded_connected,
        "connectivity_loss": float(connectivity_loss),
        **connectivity_decomposition,
        "combined_reaches_outlet": bool(current_connectivity["reaches_outlet"]),
        **connected_area,
        "kozeny_carman_resistance_increase": float(resistance_ratio - 1.0),
        **extent,
    }


def temporal_response_summary(table: pd.DataFrame) -> dict[str, object]:
    """Summarize monotonicity and connected-void decomposition over saved CT states.

    The calculation is descriptive for the selected saved frames.  It does not
    define a clogging threshold or infer behavior between frames.
    """
    required = {
        "fine_particles_intersecting_ct_domain",
        "connectivity_loss",
        "direct_void_occupation_contribution_to_connected_loss",
        "disconnected_void_change_contribution_to_connected_loss",
        "mean_local_porosity_loss",
        "max_axial_connected_area_loss",
        "bottleneck_connected_area_loss",
        "kozeny_carman_resistance_increase",
        "combined_reaches_outlet",
    }
    missing = required.difference(table.columns)
    if missing or table.empty:
        raise ValueError(f"CT time table lacks fields: {sorted(missing)}")
    loaded = table.loc[
        (table["fine_particles_intersecting_ct_domain"] > 0)
        & (table["connectivity_loss"] > 0.0)
    ].copy()
    if loaded.empty:
        return {
            "loaded_snapshot_count": 0,
            "all_loaded_masks_reach_outlet": True,
            "direct_occupation_share_range": None,
            "newly_isolated_share_range": None,
            "monotonic_non_decreasing": {},
            "latest_relative_increment": {},
            "interpretation": "No selected snapshot contains a positive connected-void response.",
        }
    total = loaded["connectivity_loss"].to_numpy(dtype=float)
    direct = loaded[
        "direct_void_occupation_contribution_to_connected_loss"
    ].to_numpy(dtype=float)
    isolated = loaded[
        "disconnected_void_change_contribution_to_connected_loss"
    ].to_numpy(dtype=float)
    direct_share = np.clip(direct / total, 0.0, 1.0)
    isolated_share = np.clip(isolated / total, 0.0, 1.0)
    metrics = (
        "mean_local_porosity_loss",
        "connectivity_loss",
        "max_axial_connected_area_loss",
        "bottleneck_connected_area_loss",
        "kozeny_carman_resistance_increase",
    )
    monotonic = {
        metric: bool(np.all(np.diff(loaded[metric].to_numpy(dtype=float)) >= -1.0e-12))
        for metric in metrics
    }
    latest_increment: dict[str, float | None] = {}
    for metric in metrics:
        values = loaded[metric].to_numpy(dtype=float)
        latest_increment[metric] = (
            None
            if len(values) < 2 or values[-2] == 0.0
            else float((values[-1] - values[-2]) / values[-2])
        )
    return {
        "loaded_snapshot_count": int(len(loaded)),
        "all_loaded_masks_reach_outlet": bool(
            loaded["combined_reaches_outlet"].to_numpy(dtype=bool).all()
        ),
        "direct_occupation_share_range": [
            float(np.min(direct_share)),
            float(np.max(direct_share)),
        ],
        "newly_isolated_share_range": [
            float(np.min(isolated_share)),
            float(np.max(isolated_share)),
        ],
        "monotonic_non_decreasing": monotonic,
        "latest_relative_increment": latest_increment,
        "interpretation": (
            "Saved-frame geometry only; monotonicity does not establish a constitutive "
            "law, and the increment between the last two saved frames does not "
            "establish a deposition plateau."
        ),
    }


def configure_style() -> None:
    """Apply compact, colorblind-safe journal-figure settings."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_time_evolution(table: pd.DataFrame, out_base: Path) -> None:
    """Plot local occlusion, connectivity, resistance and axial localization."""
    configure_style()
    if "time_s" not in table.columns:
        raise ValueError("CT time-evolution table lacks physical observation time, time_s")
    x = 1000.0 * table["time_s"].to_numpy(dtype=float)
    series = (
        ("max_local_porosity_loss", "Maximum local porosity loss (%)", "o-", 100.0, "#C44E52"),
        ("connectivity_loss", "Connected-void loss (%)", "s--", 100.0, "#008C95"),
        (
            "kozeny_carman_resistance_increase",
            "Axial-porosity-only resistance estimate (%)",
            "^-.",
            100.0,
            "#244B74",
        ),
        ("porosity_loss_x90_m", "$x_{90}$ of porosity loss (mm)", "D:", 1000.0, "#D89B2B"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.6), constrained_layout=True)
    for index, (column, ylabel, style, scale, color) in enumerate(series):
        axis = axes.flat[index]
        axis.plot(
            x,
            scale * table[column].to_numpy(dtype=float),
            style,
            color=color,
            markerfacecolor="white" if index % 2 else color,
            markeredgecolor=color,
            linewidth=1.1,
            markersize=4,
        )
        axis.set_xlabel(r"Observation time, $t$ (ms)")
        axis.set_ylabel(ylabel)
        axis.text(0.03, 0.95, f"({chr(97 + index)})", transform=axis.transAxes,
                  va="top", fontweight="bold")
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out_base.with_suffix(f".{suffix}"), **kwargs)
    plt.close(fig)


def plot_connected_area_profile(table: pd.DataFrame, out_base: Path) -> None:
    """Plot clean/loaded connected areas and their axial relative loss."""
    required = {
        "x_m",
        "clean_connected_area_fraction",
        "loaded_connected_area_fraction",
        "connected_area_loss_fraction",
    }
    missing = required.difference(table.columns)
    if missing or table.empty:
        raise ValueError(f"Connected-area profile lacks fields: {sorted(missing)}")
    configure_style()
    x_mm = 1000.0 * table["x_m"].to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), constrained_layout=True)
    axes[0].plot(
        x_mm,
        100.0 * table["clean_connected_area_fraction"].to_numpy(dtype=float),
        color="#244B74",
        linestyle="-",
        label="Clean bed",
    )
    axes[0].plot(
        x_mm,
        100.0 * table["loaded_connected_area_fraction"].to_numpy(dtype=float),
        color="#008C95",
        linestyle="--",
        label="Loaded bed",
    )
    axes[0].set_xlabel("Axial position, $x$ (mm)")
    axes[0].set_ylabel("Inlet-connected area fraction (%)")
    axes[0].legend(loc="best")
    axes[1].plot(
        x_mm,
        100.0 * table["connected_area_loss_fraction"].to_numpy(dtype=float),
        color="#C44E52",
        linestyle="-",
    )
    axes[1].set_xlabel("Axial position, $x$ (mm)")
    axes[1].set_ylabel("Connected-area loss (%)")
    for label, axis in zip(("(a)", "(b)"), axes):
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
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out_base.with_suffix(f".{suffix}"), **kwargs)
    plt.close(fig)


def plot_terminal_ct_structure(
    bed_solid: np.ndarray,
    loaded_solid: np.ndarray,
    connected_area_profile: pd.DataFrame,
    *,
    voxel_size_m: float,
    out_base: Path,
) -> None:
    """Plot clean-bed structure and terminal fine-solid localization.

    The x--z maps are width-averaged voxel projections.  They preserve axial
    and vertical coordinates but do not represent a single tomographic slice.
    Fine-solid voxels are defined by the loaded mask minus the clean bed mask.
    """
    if bed_solid.ndim != 3 or bed_solid.shape != loaded_solid.shape:
        raise ValueError("bed_solid and loaded_solid must be matching 3D arrays")
    if bed_solid.size == 0 or voxel_size_m <= 0.0:
        raise ValueError("voxel arrays and voxel_size_m must be positive")
    if np.any(bed_solid & ~loaded_solid):
        raise ValueError("loaded_solid cannot remove clean-bed solid voxels")
    required = {"x_m", "connected_area_loss_fraction"}
    missing = required.difference(connected_area_profile.columns)
    if missing:
        raise ValueError(f"Connected-area profile lacks fields: {sorted(missing)}")

    fine_solid = loaded_solid & ~bed_solid
    if not np.any(fine_solid):
        raise ValueError("loaded_solid contains no added fine-solid voxels")
    clean_projection = 100.0 * np.mean(bed_solid, axis=1).T
    fine_projection = 100.0 * np.mean(fine_solid, axis=1).T
    baseline_porosity = axial_porosity(bed_solid)
    loaded_porosity = axial_porosity(loaded_solid)
    local_loss = np.clip(
        (baseline_porosity - loaded_porosity) / np.maximum(baseline_porosity, 1.0e-12),
        0.0,
        1.0,
    )
    x_mm = 1000.0 * (np.arange(len(local_loss), dtype=float) + 0.5) * voxel_size_m
    cumulative = np.cumsum(local_loss)
    x90_mm = float(
        x_mm[np.searchsorted(cumulative, 0.9 * cumulative[-1], side="left")]
    )
    extent = (
        0.0,
        1000.0 * bed_solid.shape[0] * voxel_size_m,
        0.0,
        1000.0 * bed_solid.shape[2] * voxel_size_m,
    )
    fine_masked = np.ma.masked_less_equal(fine_projection, 0.0)
    positive_fine = fine_projection[fine_projection > 0.0]
    fine_vmax = float(np.percentile(positive_fine, 99.0))

    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)
    clean_map = axes[0, 0].imshow(
        clean_projection,
        origin="lower",
        extent=extent,
        aspect="auto",
        interpolation="nearest",
        cmap="cividis",
        vmin=0.0,
        vmax=100.0,
    )
    axes[0, 0].set_title("Clean-bed solid projection")
    clean_bar = fig.colorbar(clean_map, ax=axes[0, 0], pad=0.02, fraction=0.045)
    clean_bar.set_label("Projected bed-solid fraction (%)")

    fine_map = None
    for axis, zoom in ((axes[0, 1], False), (axes[1, 0], True)):
        axis.imshow(
            clean_projection,
            origin="lower",
            extent=extent,
            aspect="auto" if not zoom else "equal",
            interpolation="nearest",
            cmap="Greys",
            vmin=0.0,
            vmax=100.0,
            alpha=0.42,
        )
        fine_map = axis.imshow(
            fine_masked,
            origin="lower",
            extent=extent,
            aspect="auto" if not zoom else "equal",
            interpolation="nearest",
            cmap="magma",
            vmin=0.0,
            vmax=fine_vmax,
        )
        axis.axvline(x90_mm, color="#008C95", linestyle="--", linewidth=1.0)
        if zoom:
            axis.set_xlim(0.0, min(5.0, extent[1]))
            axis.set_ylim(0.0, min(3.0, extent[3]))
            axis.set_title("Inlet-region detail ($z\\leq3$ mm)")
            axis.text(
                x90_mm,
                0.96 * min(3.0, extent[3]),
                "$x_{90}$",
                color="#006D73",
                ha="center",
                va="top",
            )
        else:
            axis.set_title("Terminal fine-solid localization")
    assert fine_map is not None
    fine_bar = fig.colorbar(
        fine_map, ax=(axes[0, 1], axes[1, 0]), pad=0.02, fraction=0.045
    )
    fine_bar.set_label("Projected fine-solid fraction (%)")

    profile_x_mm = 1000.0 * connected_area_profile["x_m"].to_numpy(dtype=float)
    axes[1, 1].plot(
        x_mm,
        100.0 * local_loss,
        color="#C44E52",
        linestyle="-",
        linewidth=1.15,
        label="Local porosity loss",
    )
    axes[1, 1].plot(
        profile_x_mm,
        100.0
        * connected_area_profile["connected_area_loss_fraction"].to_numpy(dtype=float),
        color="#008C95",
        linestyle="--",
        linewidth=1.15,
        label="Connected-area loss",
    )
    axes[1, 1].axvline(x90_mm, color="#D89B2B", linestyle=":", linewidth=1.0)
    axes[1, 1].set_title("Axial structural response")
    axes[1, 1].set_ylabel("Relative loss (%)")
    axes[1, 1].legend(loc="upper right")

    for index, axis in enumerate(axes.flat):
        axis.set_xlabel("Axial position, $x$ (mm)")
        if index != 3:
            axis.set_ylabel("Vertical position, $z$ (mm)")
        axis.text(
            0.02,
            0.96,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            color="black",
        )
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out_base.with_suffix(f".{suffix}"), **kwargs)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse one case, bed geometry and output settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--bed-data", required=True)
    parser.add_argument("--dt", required=True, type=float)
    parser.add_argument("--final-step", required=True, type=int)
    parser.add_argument("--snapshots", type=int, default=6)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Reconstruct selected snapshots and save reproducible tables and figures."""
    args = parse_args()
    case_dir = Path(args.case_dir).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = select_snapshot_paths(sorted_dump_paths(case_dir), args.snapshots)
    bed_centres = read_liggghts_centres(Path(args.bed_data).resolve())
    domain = physical_domain_from_bed_centres(bed_centres)
    upper = np.asarray(domain, dtype=float)
    bed_centres = bed_centres[
        np.all(bed_centres + BED_RADIUS_M > 0.0, axis=1)
        & np.all(bed_centres - BED_RADIUS_M < upper, axis=1)
    ]
    bed_solid = voxelize_spheres(
        bed_centres,
        np.full(len(bed_centres), BED_RADIUS_M),
        domain=domain,
    )
    baseline_porosity = axial_porosity(bed_solid)
    baseline_connectivity = void_connectivity_metrics(bed_solid)
    rows = [
        snapshot_metrics(
            read_type2_frame(path),
            bed_solid,
            baseline_porosity,
            baseline_connectivity,
            domain,
            dt_s=args.dt,
            final_step=args.final_step,
        )
        for path in paths
    ]
    table = pd.DataFrame(rows).sort_values("timestep")
    table.to_csv(out / "ct_time_evolution.csv", index=False)
    latest_frame = read_type2_frame(paths[-1])
    latest_centres, latest_radii = intersecting_spheres(latest_frame, domain)
    latest_solid = voxelize_spheres(
        latest_centres,
        latest_radii,
        domain=domain,
        initial=bed_solid,
    )
    connected_area_profile = pd.DataFrame(
        axial_connected_void_area_profile(bed_solid, latest_solid)
    )
    connected_area_profile.to_csv(out / "axial_connected_area_profile.csv", index=False)
    summary = {
        "status": (
            "complete_trajectory" if int(table.iloc[-1]["timestep"]) >= args.final_step
            else "incomplete_running_trajectory"
        ),
        "snapshot_count": len(table),
        "latest": json.loads(table.iloc[-1].to_json()),
        "temporal_response": temporal_response_summary(table),
        "interpretation": (
            "Numerical-CT geometry and porosity-derived resistance only; no solved "
            "pressure field or two-way gas feedback."
        ),
    }
    (out / "ct_time_evolution_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_time_evolution(table, out / "ct_time_evolution")
    plot_connected_area_profile(
        connected_area_profile, out / "axial_connected_area_profile"
    )
    plot_terminal_ct_structure(
        bed_solid,
        latest_solid,
        connected_area_profile,
        voxel_size_m=VOXEL_SIZE_M,
        out_base=out / "terminal_ct_structure",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
