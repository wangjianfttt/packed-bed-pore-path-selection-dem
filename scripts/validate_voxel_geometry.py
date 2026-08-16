#!/usr/bin/env python3
"""Validate numerical-CT sphere voxelization against analytic solid volumes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

from analyze_geometric_clogging_branch import voxelize_spheres


RADIUS_M = 0.5e-3
DOMAIN_M = (2.0e-3, 2.0e-3, 2.0e-3)
VOXEL_SIZES_M = (200.0e-6, 100.0e-6, 50.0e-6, 25.0e-6)
ERROR_LIMITS = {50.0e-6: 0.01, 25.0e-6: 0.002}


def sphere_volume(radius_m: float) -> float:
    """Return the analytic volume of a sphere."""
    if radius_m <= 0.0:
        raise ValueError("radius_m must be positive")
    return 4.0 * math.pi * radius_m**3 / 3.0


def equal_sphere_overlap_volume(radius_m: float, separation_m: float) -> float:
    """Return the analytic overlap volume of two equal spheres."""
    if radius_m <= 0.0 or separation_m < 0.0:
        raise ValueError("radius_m must be positive and separation_m nonnegative")
    if separation_m == 0.0:
        return sphere_volume(radius_m)
    if separation_m >= 2.0 * radius_m:
        return 0.0
    return (
        math.pi
        * (4.0 * radius_m + separation_m)
        * (2.0 * radius_m - separation_m) ** 2
        / 12.0
    )


def validation_scenarios(radius_m: float = RADIUS_M) -> list[dict[str, object]]:
    """Return the fully contained single- and overlapping-sphere cases."""
    separation_m = 0.6e-3
    single_centres = np.asarray([[1.0e-3, 1.0e-3, 1.0e-3]])
    pair_centres = np.asarray(
        [[0.7e-3, 1.0e-3, 1.0e-3], [1.3e-3, 1.0e-3, 1.0e-3]]
    )
    single_volume = sphere_volume(radius_m)
    pair_volume = (
        2.0 * single_volume
        - equal_sphere_overlap_volume(radius_m, separation_m)
    )
    return [
        {
            "geometry": "single_sphere",
            "centres": single_centres,
            "radii": np.full(1, radius_m),
            "analytic_solid_volume_m3": single_volume,
            "sphere_count": 1,
            "centre_separation_m": None,
        },
        {
            "geometry": "overlapping_equal_spheres",
            "centres": pair_centres,
            "radii": np.full(2, radius_m),
            "analytic_solid_volume_m3": pair_volume,
            "sphere_count": 2,
            "centre_separation_m": separation_m,
        },
    ]


def evaluate_voxel_geometry(
    voxel_sizes_m: tuple[float, ...] = VOXEL_SIZES_M,
    radius_m: float = RADIUS_M,
    domain_m: tuple[float, float, float] = DOMAIN_M,
) -> pd.DataFrame:
    """Evaluate voxelized volume error for each analytic geometry and grid."""
    if not voxel_sizes_m or any(size <= 0.0 for size in voxel_sizes_m):
        raise ValueError("voxel_sizes_m must contain positive values")
    rows: list[dict[str, object]] = []
    for scenario in validation_scenarios(radius_m):
        exact = float(scenario["analytic_solid_volume_m3"])
        for voxel_size_m in voxel_sizes_m:
            solid = voxelize_spheres(
                np.asarray(scenario["centres"], dtype=float),
                np.asarray(scenario["radii"], dtype=float),
                domain=domain_m,
                voxel_size=voxel_size_m,
            )
            voxelized = float(np.sum(solid) * voxel_size_m**3)
            relative_error = (voxelized - exact) / exact
            rows.append(
                {
                    "geometry": scenario["geometry"],
                    "sphere_count": scenario["sphere_count"],
                    "radius_m": radius_m,
                    "centre_separation_m": scenario["centre_separation_m"],
                    "voxel_size_m": voxel_size_m,
                    "voxel_size_over_radius": voxel_size_m / radius_m,
                    "grid_nx": solid.shape[0],
                    "grid_ny": solid.shape[1],
                    "grid_nz": solid.shape[2],
                    "solid_voxel_count": int(np.sum(solid)),
                    "analytic_solid_volume_m3": exact,
                    "voxelized_solid_volume_m3": voxelized,
                    "relative_volume_error": relative_error,
                    "absolute_relative_volume_error": abs(relative_error),
                }
            )
    return pd.DataFrame(rows)


def summarize_validation(frame: pd.DataFrame) -> dict[str, object]:
    """Return predeclared error and convergence checks for the validation table."""
    required = {
        "geometry",
        "voxel_size_m",
        "absolute_relative_volume_error",
    }
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError("validation frame is empty or incomplete")
    checks: dict[str, bool] = {}
    for voxel_size_m, limit in ERROR_LIMITS.items():
        selected = frame[np.isclose(frame["voxel_size_m"], voxel_size_m)]
        if len(selected) != frame["geometry"].nunique():
            raise ValueError(f"missing validation rows for {voxel_size_m:g} m")
        checks[f"max_error_at_{voxel_size_m * 1e6:.0f}um_within_limit"] = bool(
            selected["absolute_relative_volume_error"].max() <= limit
        )
    convergence_checks = {}
    for geometry, group in frame.groupby("geometry"):
        selected = group[group["voxel_size_m"] <= 100.0e-6].sort_values(
            "voxel_size_m", ascending=False
        )
        errors = selected["absolute_relative_volume_error"].to_numpy(dtype=float)
        passed = len(errors) == 3 and bool(np.all(np.diff(errors) < 0.0))
        convergence_checks[str(geometry)] = passed
    checks["absolute_error_decreases_from_100_to_25um"] = all(
        convergence_checks.values()
    )
    return {
        "status": (
            "analytic_voxel_geometry_validation_passed"
            if all(checks.values())
            else "analytic_voxel_geometry_validation_failed"
        ),
        "all_predeclared_checks_passed": all(checks.values()),
        "geometry_count": int(frame["geometry"].nunique()),
        "voxel_sizes_um": sorted(
            (frame["voxel_size_m"].unique() * 1.0e6).tolist(), reverse=True
        ),
        "predeclared_absolute_relative_error_limits": {
            f"{size * 1e6:.0f}um": limit for size, limit in ERROR_LIMITS.items()
        },
        "checks": checks,
        "geometry_convergence_checks": convergence_checks,
        "maximum_absolute_relative_error_at_50um": float(
            frame.loc[
                np.isclose(frame["voxel_size_m"], 50.0e-6),
                "absolute_relative_volume_error",
            ].max()
        ),
        "maximum_absolute_relative_error_at_25um": float(
            frame.loc[
                np.isclose(frame["voxel_size_m"], 25.0e-6),
                "absolute_relative_volume_error",
            ].max()
        ),
        "scope": (
            "Analytic verification of centre-sampled sphere volume and overlap "
            "union handling; not validation of experimental CT segmentation."
        ),
    }


def plot_validation(frame: pd.DataFrame, output_base: Path) -> None:
    """Save a color-first, marker-redundant volume-error convergence figure."""
    styles = {
        "single_sphere": ("#2166ac", "o", "-", "Single sphere"),
        "overlapping_equal_spheres": (
            "#b2182b",
            "s",
            "--",
            "Overlapping sphere pair",
        ),
    }
    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    for geometry in styles:
        group = frame[frame["geometry"] == geometry]
        if group.empty:
            continue
        ordered = group.sort_values("voxel_size_over_radius")
        color, marker, line, label = styles[str(geometry)]
        ax.plot(
            ordered["voxel_size_over_radius"],
            100.0 * ordered["absolute_relative_volume_error"],
            color=color,
            marker=marker,
            linestyle=line,
            linewidth=1.25,
            markersize=4.5,
            markerfacecolor="white",
            markeredgewidth=0.9,
            label=label,
        )
    ax.axhline(1.0, color="#555555", linewidth=0.9, linestyle=":", label="1% error")
    ax.axhline(0.2, color="#777777", linewidth=0.9, linestyle="-.", label="0.2% error")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.05, 0.10, 0.20, 0.40])
    ax.set_xticklabels(["0.05", "0.10", "0.20", "0.40"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Voxel size, $h/r$")
    ax.set_ylabel("Absolute solid-volume error (%)")
    ax.tick_params(direction="in", width=0.75, length=3.0)
    for spine in ax.spines.values():
        spine.set_linewidth(0.75)
    ax.grid(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".eps"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".tiff"), dpi=500, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse output-directory arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    """Run the analytic validation and write tabular and graphical outputs."""
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = evaluate_voxel_geometry()
    summary = summarize_validation(frame)
    frame.to_csv(out_dir / "voxel_geometry_validation.csv", index=False)
    (out_dir / "voxel_geometry_validation.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    plot_validation(frame, out_dir / "voxel_geometry_validation")
    artifact_names = [
        "voxel_geometry_validation.csv",
        "voxel_geometry_validation.json",
        "voxel_geometry_validation.pdf",
        "voxel_geometry_validation.eps",
        "voxel_geometry_validation.tiff",
        "voxel_geometry_validation.png",
    ]
    script_path = Path(__file__).resolve()
    provenance = {
        "status": "complete_analytic_voxel_geometry_validation",
        "script_path": str(script_path),
        "script_sha256": file_sha256(script_path),
        "parameters": {
            "radius_m": RADIUS_M,
            "domain_m": DOMAIN_M,
            "voxel_sizes_m": VOXEL_SIZES_M,
            "error_limits": ERROR_LIMITS,
        },
        "artifact_sha256": {
            name: file_sha256(out_dir / name) for name in artifact_names
        },
        "scope": summary["scope"],
    }
    (out_dir / "voxel_geometry_validation_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_predeclared_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
