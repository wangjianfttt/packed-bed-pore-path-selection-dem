#!/usr/bin/env python3
"""Test equal-volume connected-void decomposition at three voxel sizes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_ct_resolution_convergence import (  # noqa: E402
    BED_RADIUS_M,
    build_clean_resolution_state,
    physical_domain_from_bed_centres,
    read_final_type2_spheres,
    read_liggghts_centres,
    resolution_metrics,
)


VOXEL_SIZES_M = (1.0e-4, 5.0e-5, 2.5e-5)


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one source file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_decomposition_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    """Add direct and isolated shares plus 50-to-25 micrometre differences."""
    required = {
        "size_ratio",
        "voxel_size_m",
        "connectivity_loss",
        "direct_void_occupation_contribution_to_connected_loss",
        "disconnected_void_change_contribution_to_connected_loss",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Resolution table lacks fields: {sorted(missing)}")
    result = frame.copy()
    total = result["connectivity_loss"].to_numpy(dtype=float)
    if not np.isfinite(total).all() or np.any(total <= 0.0):
        raise ValueError("Every resolution must have positive connectivity loss")
    direct = result[
        "direct_void_occupation_contribution_to_connected_loss"
    ].to_numpy(dtype=float)
    isolated = result[
        "disconnected_void_change_contribution_to_connected_loss"
    ].to_numpy(dtype=float)
    if not np.allclose(total, direct + isolated, atol=5.0e-10, rtol=0.0):
        raise ValueError("Connected-void decomposition does not close")
    result["direct_occupation_share_of_total"] = direct / total
    result["newly_isolated_share_of_total"] = isolated / total
    for ratio, group in result.groupby("size_ratio", sort=True):
        resolutions = set(np.round(group["voxel_size_m"].to_numpy(dtype=float), 10))
        expected = set(np.round(np.asarray(VOXEL_SIZES_M), 10))
        if resolutions != expected or len(group) != len(VOXEL_SIZES_M):
            raise ValueError(
                f"Size ratio {ratio} does not contain 100/50/25 micrometre rows"
            )
        reference = group.loc[np.isclose(group["voxel_size_m"], 2.5e-5)].iloc[0]
        mask = np.isclose(result["size_ratio"], ratio)
        for metric in (
            "connectivity_loss",
            "direct_occupation_share_of_total",
            "newly_isolated_share_of_total",
        ):
            result.loc[mask, f"absolute_difference_vs_25um_{metric}"] = np.abs(
                result.loc[mask, metric].to_numpy(dtype=float)
                - float(reference[metric])
            )
    return result.sort_values(
        ["size_ratio", "voxel_size_m"], ascending=[True, False]
    ).reset_index(drop=True)


def summarize(frame: pd.DataFrame) -> dict[str, object]:
    """Summarize resolution dependence without introducing a fitted threshold."""
    row_50 = frame[np.isclose(frame["voxel_size_m"], 5.0e-5)]
    resolution_records = []
    for row in frame.sort_values(
        ["size_ratio", "voxel_size_m"], ascending=[True, False]
    ).itertuples(index=False):
        resolution_records.append(
            {
                "size_ratio": float(row.size_ratio),
                "voxel_size_um": float(1.0e6 * row.voxel_size_m),
                "connectivity_loss": float(row.connectivity_loss),
                "direct_occupation_share_of_total": float(
                    row.direct_occupation_share_of_total
                ),
                "newly_isolated_share_of_total": float(
                    row.newly_isolated_share_of_total
                ),
                "baseline_reaches_outlet": bool(row.baseline_reaches_outlet),
                "combined_reaches_outlet": bool(row.combined_reaches_outlet),
            }
        )
    return {
        "status": "complete_terminal_resolution_comparison",
        "case_count": int(frame["size_ratio"].nunique()),
        "voxel_sizes_um": sorted(
            (1.0e6 * frame["voxel_size_m"].unique()).tolist(), reverse=True
        ),
        "direct_occupation_share_range_all_resolutions": {
            "minimum": float(frame["direct_occupation_share_of_total"].min()),
            "maximum": float(frame["direct_occupation_share_of_total"].max()),
        },
        "newly_isolated_share_range_all_resolutions": {
            "minimum": float(frame["newly_isolated_share_of_total"].min()),
            "maximum": float(frame["newly_isolated_share_of_total"].max()),
        },
        "maximum_50um_absolute_difference_vs_25um": {
            metric: float(row_50[metric].max())
            for metric in (
                "absolute_difference_vs_25um_connectivity_loss",
                "absolute_difference_vs_25um_direct_occupation_share_of_total",
                "absolute_difference_vs_25um_newly_isolated_share_of_total",
            )
        },
        "resolution_records": resolution_records,
        "interpretation_scope": (
            "This completed b401 pair tests voxel-size dependence of the "
            "equal-volume decomposition. It is not a substitute for the "
            "separate high-loading resolution-envelope calculation."
        ),
    }


def configure_style() -> None:
    """Apply the colour-first manuscript plotting style."""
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


def plot_resolution(frame: pd.DataFrame, out_base: Path) -> None:
    """Plot absolute loss and the small isolated-void contribution by resolution."""
    configure_style()
    styles = {
        0.1: ("#2F5597", "o", "-", "Fine size, $d_f/d_p=0.1$"),
        0.2: ("#D55E00", "s", "--", "Coarse size, $d_f/d_p=0.2$"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.19, top=0.82, wspace=0.22)
    for ratio, group in frame.groupby("size_ratio", sort=True):
        color, marker, linestyle, label = styles[float(ratio)]
        group = group.sort_values("voxel_size_m", ascending=False)
        x = 1.0e6 * group["voxel_size_m"].to_numpy(dtype=float)
        axes[0].plot(
            x,
            100.0 * group["connectivity_loss"].to_numpy(dtype=float),
            color=color,
            marker=marker,
            linestyle=linestyle,
            markerfacecolor=color if np.isclose(ratio, 0.1) else "white",
            markeredgecolor=color,
            linewidth=1.1,
            markersize=4.5,
            label=label,
        )
        axes[1].plot(
            x,
            100.0 * group["newly_isolated_share_of_total"].to_numpy(dtype=float),
            color=color,
            marker=marker,
            linestyle=linestyle,
            markerfacecolor=color if np.isclose(ratio, 0.1) else "white",
            markeredgecolor=color,
            linewidth=1.1,
            markersize=4.5,
        )
    axes[0].set_ylabel("Connected-void loss (%)")
    axes[1].set_ylabel("Newly isolated share of total loss (%)")
    for index, axis in enumerate(axes):
        axis.set_xlabel(r"Voxel size ($\mu$m)")
        axis.set_xticks([25, 50, 100])
        axis.set_xlim(105, 20)
        axis.text(
            0.0,
            1.025,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            va="bottom",
            fontweight="bold",
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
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
    """Parse accepted-bed, completed-case and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bed-data", required=True)
    parser.add_argument("--fine-case", required=True)
    parser.add_argument("--coarse-case", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Reconstruct both completed b401 size states on three voxel grids."""
    args = parse_args()
    bed_path = Path(args.bed_data).resolve()
    case_paths = {
        0.1: Path(args.fine_case).resolve(),
        0.2: Path(args.coarse_case).resolve(),
    }
    bed_centres = read_liggghts_centres(bed_path)
    domain = physical_domain_from_bed_centres(bed_centres)
    upper = np.asarray(domain, dtype=float)
    bed_centres = bed_centres[
        np.all(bed_centres + BED_RADIUS_M > 0.0, axis=1)
        & np.all(bed_centres - BED_RADIUS_M < upper, axis=1)
    ]
    clean_states = {
        voxel_size: build_clean_resolution_state(
            bed_centres,
            voxel_size,
            domain=domain,
        )
        for voxel_size in VOXEL_SIZES_M
    }
    rows: list[dict[str, object]] = []
    source_files: dict[str, dict[str, str]] = {
        "bed_data": {"path": str(bed_path), "sha256": sha256(bed_path)}
    }
    for ratio, case_path in case_paths.items():
        centres, radii, final_step = read_final_type2_spheres(case_path, domain=domain)
        dumps = sorted(case_path.glob("*.dump"))
        if not dumps:
            raise ValueError(f"No terminal dump found in {case_path}")
        source_files[f"case_{ratio:.1f}"] = {
            "path": str(dumps[-1]),
            "sha256": sha256(dumps[-1]),
        }
        for voxel_size in VOXEL_SIZES_M:
            rows.append(
                {
                    "bed_seed": 401,
                    "size_ratio": ratio,
                    "terminal_dump_step": final_step,
                    "fine_particles_intersecting_bed": len(centres),
                    **resolution_metrics(
                        bed_centres,
                        centres,
                        radii,
                        voxel_size,
                        domain=domain,
                        clean_state=clean_states[voxel_size],
                    ),
                }
            )
    frame = add_decomposition_ratios(pd.DataFrame(rows))
    result = summarize(frame)
    result["source_files"] = source_files
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "equal_volume_ct_decomposition_resolution.csv", index=False)
    (out / "equal_volume_ct_decomposition_resolution.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    plot_resolution(frame, out / "equal_volume_ct_decomposition_resolution")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
