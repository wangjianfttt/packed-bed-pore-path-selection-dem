#!/usr/bin/env python3
"""Compare inlet-region numerical-CT metrics at several voxel sizes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from analyze_delaunay_pore_throats import read_liggghts_centres  # noqa: E402
from analyze_geometric_clogging_branch import (  # noqa: E402
    axial_porosity,
    physical_domain_from_bed_centres,
    porosity_loss_spatial_extent,
    voxelize_spheres,
)
from analyze_open_outlet_transport import read_type2_frame  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse configuration, coordinate input, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--bed-data", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, object]:
    """Load and validate the inlet numerical-CT configuration."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = {
        "crop",
        "voxel_sizes_m",
        "comparison",
        "bed_particle_radius_m",
        "cases",
    }
    missing = required.difference(config or {})
    if missing:
        raise ValueError(f"Inlet CT configuration lacks: {sorted(missing)}")
    crop = config["crop"]
    if not isinstance(crop, dict) or not {
        "axial_length_m",
        "transverse_width_m",
        "lid_clearance_m",
    }.issubset(crop):
        raise ValueError("crop must define axial length, transverse width, and lid clearance")
    voxel_sizes = np.asarray(config["voxel_sizes_m"], dtype=float)
    if len(voxel_sizes) < 2 or np.any(~np.isfinite(voxel_sizes)) or np.any(voxel_sizes <= 0.0):
        raise ValueError("voxel_sizes_m must contain at least two positive finite values")
    if np.any(np.diff(voxel_sizes) >= 0.0):
        raise ValueError("voxel_sizes_m must be ordered from coarse to fine")
    comparison = config["comparison"]
    if not isinstance(comparison, dict) or not {
        "nominal_voxel_size_m",
        "finest_voxel_size_m",
        "relative_difference_limit",
    }.issubset(comparison):
        raise ValueError("comparison must define nominal, finest, and difference limit")
    nominal = float(comparison["nominal_voxel_size_m"])
    finest = float(comparison["finest_voxel_size_m"])
    limit = float(comparison["relative_difference_limit"])
    if nominal not in voxel_sizes or finest not in voxel_sizes or not 0.0 < limit < 1.0:
        raise ValueError("comparison sizes must be declared and the limit must lie in (0, 1)")
    cases = config["cases"]
    if not isinstance(cases, list) or len(cases) < 1:
        raise ValueError("cases must be a nonempty list")
    for case in cases:
        if not {"run_id", "df_over_dp", "supplied_particles"}.issubset(case):
            raise ValueError("Each case must define run_id, df_over_dp, and supplied_particles")
    return config


def latest_case_dump(input_dir: Path, run_id: str) -> Path:
    """Return the highest-timestep type-2 dump for one named case."""
    candidates = list(input_dir.glob(f"{run_id}_type2_*.dump"))
    if not candidates:
        raise FileNotFoundError(f"No type-2 dump found for {run_id} in {input_dir}")
    timed = [(read_type2_frame(path).timestep, path) for path in candidates]
    timed.sort(key=lambda item: (item[0], item[1].name))
    if len(timed) > 1 and timed[-1][0] == timed[-2][0]:
        raise ValueError(f"Duplicate final timestep for {run_id}: {timed[-1][0]}")
    return timed[-1][1]


def intersecting_spheres(
    centres: np.ndarray,
    radii: np.ndarray,
    domain: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Retain spheres whose volume intersects an axis-aligned crop domain."""
    coordinates = np.asarray(centres, dtype=float)
    sphere_radii = np.asarray(radii, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("centres must have shape (n, 3)")
    if len(coordinates) != len(sphere_radii):
        raise ValueError("centres and radii must have equal lengths")
    upper = np.asarray(domain, dtype=float)
    mask = np.all(coordinates + sphere_radii[:, None] > 0.0, axis=1) & np.all(
        coordinates - sphere_radii[:, None] < upper,
        axis=1,
    )
    return coordinates[mask], sphere_radii[mask]


def inlet_resolution_metrics(
    clean_solid: np.ndarray,
    fine_centres: np.ndarray,
    fine_radii: np.ndarray,
    domain: tuple[float, float, float],
    voxel_size_m: float,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Return inlet porosity-loss metrics and the corresponding axial profile."""
    combined = voxelize_spheres(
        fine_centres,
        fine_radii,
        domain=domain,
        voxel_size=voxel_size_m,
        initial=clean_solid,
    )
    baseline_porosity = axial_porosity(clean_solid)
    combined_porosity = axial_porosity(combined)
    x_m = (np.arange(len(baseline_porosity), dtype=float) + 0.5) * voxel_size_m
    absolute_loss = np.clip(baseline_porosity - combined_porosity, 0.0, None)
    relative_loss = np.divide(
        absolute_loss,
        np.maximum(baseline_porosity, 1.0e-12),
        out=np.zeros_like(absolute_loss),
        where=baseline_porosity > 0.0,
    )
    extent = porosity_loss_spatial_extent(
        x_m,
        baseline_porosity,
        combined_porosity,
    )
    added_voxels = int(np.sum(combined & ~clean_solid))
    metrics: dict[str, float | int] = {
        "voxel_size_m": float(voxel_size_m),
        "nx": int(clean_solid.shape[0]),
        "ny": int(clean_solid.shape[1]),
        "nz": int(clean_solid.shape[2]),
        "fine_particles_intersecting_crop": int(len(fine_centres)),
        "baseline_porosity": float(np.mean(~clean_solid)),
        "combined_porosity": float(np.mean(~combined)),
        "added_solid_volume_m3": float(added_voxels * voxel_size_m**3),
        "maximum_local_porosity_loss": float(np.max(relative_loss)),
        "mean_local_porosity_loss": float(np.mean(relative_loss)),
        **extent,
    }
    profile = pd.DataFrame(
        {
            "x_m": x_m,
            "baseline_porosity": baseline_porosity,
            "combined_porosity": combined_porosity,
            "absolute_porosity_loss": absolute_loss,
            "relative_porosity_loss": relative_loss,
        }
    )
    return metrics, profile


def configure_style() -> None:
    """Apply compact colour-first plotting defaults with print-safe styling."""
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
            "savefig.bbox": "tight",
        }
    )


def summarize_nominal_resolution(
    metrics: pd.DataFrame,
    nominal_voxel_size_m: float,
    finest_voxel_size_m: float,
    relative_difference_limit: float,
) -> dict[str, object]:
    """Summarize nominal-grid differences from the finest inlet reconstruction."""
    compared_metrics = (
        "added_solid_volume_m3",
        "maximum_local_porosity_loss",
        "porosity_loss_axial_centroid_m",
        "porosity_loss_x90_m",
    )
    rows = []
    for run_id, group in metrics.groupby("run_id", sort=False):
        nominal = group[np.isclose(group["voxel_size_m"], nominal_voxel_size_m)]
        finest = group[np.isclose(group["voxel_size_m"], finest_voxel_size_m)]
        if len(nominal) != 1 or len(finest) != 1:
            raise ValueError(f"Missing unique nominal/finest rows for {run_id}")
        case = {
            "run_id": str(run_id),
            "df_over_dp": float(nominal["df_over_dp"].iloc[0]),
        }
        for metric in compared_metrics:
            reference = float(finest[metric].iloc[0])
            difference = abs(float(nominal[metric].iloc[0]) - reference) / max(
                abs(reference), 1.0e-15
            )
            case[f"relative_difference_{metric}"] = difference
        spatial_differences = [
            case["relative_difference_maximum_local_porosity_loss"],
            case["relative_difference_porosity_loss_axial_centroid_m"],
            case["relative_difference_porosity_loss_x90_m"],
        ]
        case["spatial_metrics_within_limit"] = bool(
            max(spatial_differences) <= relative_difference_limit
        )
        rows.append(case)
    return {
        "nominal_voxel_size_m": float(nominal_voxel_size_m),
        "finest_voxel_size_m": float(finest_voxel_size_m),
        "relative_difference_limit": float(relative_difference_limit),
        "cases": rows,
        "all_spatial_metrics_within_limit": all(
            bool(row["spatial_metrics_within_limit"]) for row in rows
        ),
        "scope": (
            "This comparison supports inlet-layer spatial metrics only; full-bed "
            "connected-void convergence is evaluated separately."
        ),
    }


def plot_results(metrics: pd.DataFrame, profiles: pd.DataFrame, out_dir: Path) -> None:
    """Plot axial profiles and resolution trends for all configured cases."""
    configure_style()
    cases = list(metrics["run_id"].drop_duplicates())
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    line_styles = {1.0e-4: ":", 5.0e-5: "--", 2.5e-5: "-"}
    resolution_colors = {1.0e-4: "#56B4E9", 5.0e-5: "#009E73", 2.5e-5: "#2F5597"}
    for ax, run_id, label in zip(axes[0], cases[:2], ("(a)", "(b)")):
        subset = profiles[profiles["run_id"] == run_id]
        ratio = float(metrics.loc[metrics["run_id"] == run_id, "df_over_dp"].iloc[0])
        for voxel_size, group in subset.groupby("voxel_size_m", sort=False):
            ax.plot(
                group["x_m"] * 1000.0,
                group["relative_porosity_loss"],
                linestyle=line_styles.get(float(voxel_size), "-"),
                color=resolution_colors.get(float(voxel_size), "#5B6573"),
                label=f"{float(voxel_size) * 1.0e6:.0f} $\\mu$m",
            )
        ax.set_xlabel("Axial position, $x$ (mm)")
        ax.set_ylabel("Local porosity-loss ratio")
        ax.set_title(rf"$d_f/d_p={ratio:.2f}$", fontsize=9)
        ax.text(0.01, 0.98, label, transform=ax.transAxes, va="top", fontweight="bold")
        ax.legend()

    markers = {cases[0]: "o", cases[-1]: "s"}
    case_colors = {cases[0]: "#2F5597", cases[-1]: "#D55E00"}
    for run_id in cases:
        subset = metrics[metrics["run_id"] == run_id].sort_values("voxel_size_m")
        ratio = float(subset["df_over_dp"].iloc[0])
        x_um = subset["voxel_size_m"] * 1.0e6
        axes[1, 0].plot(
            x_um,
            subset["porosity_loss_axial_centroid_m"] * 1000.0,
            marker=markers[run_id],
            color=case_colors[run_id],
            linestyle="-" if run_id == cases[0] else "--",
            label=rf"$d_f/d_p={ratio:.2f}$",
        )
        axes[1, 1].plot(
            x_um,
            subset["maximum_local_porosity_loss"],
            marker=markers[run_id],
            color=case_colors[run_id],
            linestyle="-" if run_id == cases[0] else "--",
            label=rf"$d_f/d_p={ratio:.2f}$",
        )
    axes[1, 0].set_xlabel("Voxel size ($\\mu$m)")
    axes[1, 0].set_ylabel("Porosity-loss centroid (mm)")
    axes[1, 0].text(0.01, 0.98, "(c)", transform=axes[1, 0].transAxes, va="top", fontweight="bold")
    axes[1, 0].legend()
    axes[1, 1].set_xlabel("Voxel size ($\\mu$m)")
    axes[1, 1].set_ylabel("Maximum local porosity-loss ratio")
    axes[1, 1].text(0.01, 0.98, "(d)", transform=axes[1, 1].transAxes, va="top", fontweight="bold")
    axes[1, 1].legend()
    fig.tight_layout()
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out_dir / f"inlet_ct_resolution.{suffix}", **kwargs)
    plt.close(fig)


def main() -> int:
    """Run the inlet-region resolution comparison and save reproducible outputs."""
    args = parse_args()
    config = load_config(Path(args.config).resolve())
    bed_radius = float(config["bed_particle_radius_m"])
    crop = config["crop"]
    bed_centres = read_liggghts_centres(Path(args.bed_data).resolve())
    full_domain = physical_domain_from_bed_centres(
        bed_centres,
        bed_radius_m=bed_radius,
        lid_clearance_m=float(crop["lid_clearance_m"]),
    )
    domain = (
        float(crop["axial_length_m"]),
        float(crop["transverse_width_m"]),
        float(full_domain[2]),
    )
    bed_centres, bed_radii = intersecting_spheres(
        bed_centres,
        np.full(len(bed_centres), bed_radius),
        domain,
    )
    input_dir = Path(args.input_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, object]] = []
    profile_rows: list[pd.DataFrame] = []
    clean_states: dict[float, np.ndarray] = {}
    for voxel_size in config["voxel_sizes_m"]:
        size = float(voxel_size)
        clean_states[size] = voxelize_spheres(
            bed_centres,
            bed_radii,
            domain=domain,
            voxel_size=size,
        )
    for case in config["cases"]:
        run_id = str(case["run_id"])
        dump_path = latest_case_dump(input_dir, run_id)
        frame = read_type2_frame(dump_path)
        fine_centres, fine_radii = intersecting_spheres(
            np.column_stack((frame.x, frame.y, frame.z)),
            frame.radii,
            domain,
        )
        for voxel_size in config["voxel_sizes_m"]:
            size = float(voxel_size)
            metrics, profile = inlet_resolution_metrics(
                clean_states[size],
                fine_centres,
                fine_radii,
                domain,
                size,
            )
            metric_rows.append(
                {
                    "run_id": run_id,
                    "df_over_dp": float(case["df_over_dp"]),
                    "supplied_particles": int(case["supplied_particles"]),
                    "final_timestep": int(frame.timestep),
                    "dump_path": str(dump_path),
                    **metrics,
                }
            )
            profile.insert(0, "voxel_size_m", size)
            profile.insert(0, "run_id", run_id)
            profile_rows.append(profile)
    metrics_frame = pd.DataFrame(metric_rows)
    finest = float(min(config["voxel_sizes_m"]))
    for metric in (
        "added_solid_volume_m3",
        "maximum_local_porosity_loss",
        "porosity_loss_axial_centroid_m",
        "porosity_loss_x90_m",
    ):
        reference = metrics_frame.loc[
            np.isclose(metrics_frame["voxel_size_m"], finest),
            ["run_id", metric],
        ].set_index("run_id")[metric]
        denominator = metrics_frame["run_id"].map(reference).abs().clip(lower=1.0e-15)
        metrics_frame[f"relative_difference_vs_finest_{metric}"] = (
            metrics_frame[metric] - metrics_frame["run_id"].map(reference)
        ).abs() / denominator
    profiles_frame = pd.concat(profile_rows, ignore_index=True)
    metrics_frame.to_csv(out_dir / "inlet_ct_resolution_metrics.csv", index=False)
    profiles_frame.to_csv(out_dir / "inlet_ct_resolution_profiles.csv", index=False)
    metadata = {
        "crop_domain_m": domain,
        "voxel_sizes_m": [float(value) for value in config["voxel_sizes_m"]],
        "bed_particles_intersecting_crop": int(len(bed_centres)),
        "interpretation": (
            "Local inlet-layer resolution comparison only. It does not replace "
            "the full-bed connected-void calculation."
        ),
    }
    (out_dir / "inlet_ct_resolution_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    comparison = config["comparison"]
    summary = summarize_nominal_resolution(
        metrics_frame,
        float(comparison["nominal_voxel_size_m"]),
        float(comparison["finest_voxel_size_m"]),
        float(comparison["relative_difference_limit"]),
    )
    (out_dir / "inlet_ct_resolution_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    plot_results(metrics_frame, profiles_frame, out_dir)
    print(metrics_frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
