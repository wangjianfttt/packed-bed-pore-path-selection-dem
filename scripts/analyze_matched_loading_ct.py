#!/usr/bin/env python3
"""Compare numerical-CT responses for two loadings at one saved timestep."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from analyze_ct_time_evolution import snapshot_metrics  # noqa: E402
from analyze_delaunay_pore_throats import read_liggghts_centres  # noqa: E402
from analyze_geometric_clogging_branch import (  # noqa: E402
    BED_RADIUS_M,
    axial_porosity,
    physical_domain_from_bed_centres,
    void_connectivity_metrics,
    voxelize_spheres,
)
from analyze_open_outlet_transport import read_type2_frame, sorted_dump_paths  # noqa: E402


STRUCTURAL_METRICS = (
    "max_local_porosity_loss",
    "mean_local_porosity_loss",
    "connectivity_loss",
    "max_axial_connected_area_loss",
    "kozeny_carman_resistance_increase",
)


def frame_at_step(case_dir: Path, timestep: int):
    """Return the unique type-2 frame saved at ``timestep``."""
    matches = []
    for path in sorted_dump_paths(case_dir):
        frame = read_type2_frame(path)
        if frame.timestep == timestep:
            matches.append(frame)
    if len(matches) != 1:
        raise ValueError(
            f"expected one type-2 frame at step {timestep} in {case_dir}, "
            f"found {len(matches)}"
        )
    return matches[0]


def summarize_matched_ct(
    rows: pd.DataFrame,
    intended_count_low: int,
    intended_count_high: int,
) -> dict[str, object]:
    """Summarize loading and structural-response ratios for two CT states."""
    if list(rows.index) != ["low", "high"]:
        raise ValueError("matched CT rows must use low and high indices")
    if intended_count_low <= 0 or intended_count_high <= intended_count_low:
        raise ValueError("intended high loading must exceed intended low loading")
    missing = {
        "timestep",
        "time_s",
        "fine_centres_in_packed_section",
        "combined_reaches_outlet",
        *STRUCTURAL_METRICS,
    }.difference(rows.columns)
    if missing:
        raise ValueError(f"matched CT rows lack columns: {sorted(missing)}")
    if int(rows.loc["low", "timestep"]) != int(rows.loc["high", "timestep"]):
        raise ValueError("CT states do not share one solver timestep")
    if not np.isclose(rows.loc["low", "time_s"], rows.loc["high", "time_s"]):
        raise ValueError("CT states do not share one physical time")

    low_in_bed = int(rows.loc["low", "fine_centres_in_packed_section"])
    high_in_bed = int(rows.loc["high", "fine_centres_in_packed_section"])
    if low_in_bed <= 0 or high_in_bed <= 0:
        raise ValueError("both matched states must contain in-bed fine particles")

    metric_ratios: dict[str, float | None] = {}
    metric_per_particle_ratios: dict[str, float | None] = {}
    for metric in STRUCTURAL_METRICS:
        low_value = float(rows.loc["low", metric])
        high_value = float(rows.loc["high", metric])
        if low_value < 0.0 or high_value < 0.0:
            raise ValueError(f"negative structural response: {metric}")
        metric_ratios[metric] = None if low_value == 0.0 else high_value / low_value
        low_specific = low_value / low_in_bed
        high_specific = high_value / high_in_bed
        metric_per_particle_ratios[metric] = (
            None if low_specific == 0.0 else high_specific / low_specific
        )

    supplied_ratio = intended_count_high / intended_count_low
    occupancy_ratio = high_in_bed / low_in_bed
    return {
        "status": "matched_completed_trajectory_states",
        "matched_timestep": int(rows.loc["low", "timestep"]),
        "matched_time_s": float(rows.loc["low", "time_s"]),
        "intended_count_low": intended_count_low,
        "intended_count_high": intended_count_high,
        "supplied_count_ratio": supplied_ratio,
        "fine_centres_in_bed_low": low_in_bed,
        "fine_centres_in_bed_high": high_in_bed,
        "in_bed_fraction_of_supply_low": low_in_bed / intended_count_low,
        "in_bed_fraction_of_supply_high": high_in_bed / intended_count_high,
        "in_bed_count_ratio_high_to_low": occupancy_ratio,
        "structural_response_ratio_high_to_low": metric_ratios,
        "structural_response_per_in_bed_particle_ratio_high_to_low": (
            metric_per_particle_ratios
        ),
        "inlet_to_outlet_path_present_low": bool(
            rows.loc["low", "combined_reaches_outlet"]
        ),
        "inlet_to_outlet_path_present_high": bool(
            rows.loc["high", "combined_reaches_outlet"]
        ),
        "interpretation_boundary": (
            "The ratios compare one bed and one common saved time. Per-particle "
            "normalization is descriptive and does not assign independent pore "
            "damage to individual particles or establish a loading law."
        ),
    }


def configure_style() -> None:
    """Apply compact colour-first publication defaults."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "savefig.bbox": "tight",
        }
    )


def plot_matched_ct(rows: pd.DataFrame, summary: dict[str, object], out: Path) -> None:
    """Plot matched occupancy and numerical-CT structural responses."""
    configure_style()
    colors = ("#2F5597", "#D55E00")
    labels = (r"$N_f=3{,}000$", r"$N_f=10{,}000$")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), constrained_layout=True)

    admitted = 100.0 * np.asarray(
        [
            summary["in_bed_fraction_of_supply_low"],
            summary["in_bed_fraction_of_supply_high"],
        ],
        dtype=float,
    )
    axes[0].bar(labels, admitted, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_ylabel("In-bed fraction of supply (%)")

    local = 100.0 * rows["max_local_porosity_loss"].to_numpy(dtype=float)
    axes[1].bar(labels, local, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].set_ylabel("Maximum local porosity loss (%)")

    metrics = (
        ("connectivity_loss", "Connected void"),
        ("max_axial_connected_area_loss", "Connected area"),
        ("kozeny_carman_resistance_increase", "Resistance"),
    )
    x = np.arange(len(metrics), dtype=float)
    width = 0.34
    for offset, index, color, label, hatch in (
        (-width / 2, "low", colors[0], labels[0], ""),
        (width / 2, "high", colors[1], labels[1], "//"),
    ):
        values = [100.0 * float(rows.loc[index, metric]) for metric, _ in metrics]
        axes[2].bar(
            x + offset,
            values,
            width,
            color=color,
            edgecolor="black",
            linewidth=0.6,
            hatch=hatch,
            label=label,
        )
    axes[2].set_xticks(x, [label for _, label in metrics], rotation=18, ha="right")
    axes[2].set_ylabel("Bed-scale response (%)")
    axes[2].set_yscale("log")
    axes[2].set_ylim(0.02, 10.0)
    axes[2].legend(loc="upper left")

    for axis, label in zip(axes, ("(a)", "(b)", "(c)")):
        axis.text(
            0.01,
            1.03,
            label,
            transform=axis.transAxes,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out.with_suffix(f".{suffix}"), **kwargs)
    plt.close(fig)
    with Image.open(out.with_suffix(".tiff")) as rendered:
        rendered.convert("RGB").save(
            out.with_suffix(".tiff"), dpi=(500, 500), compression="tiff_lzw"
        )


def parse_args() -> argparse.Namespace:
    """Parse the matched cases, bed source and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--low-case", required=True, type=Path)
    parser.add_argument("--high-case", required=True, type=Path)
    parser.add_argument("--bed-data", required=True, type=Path)
    parser.add_argument("--timestep", required=True, type=int)
    parser.add_argument("--dt", required=True, type=float)
    parser.add_argument("--low-intended-count", required=True, type=int)
    parser.add_argument("--high-intended-count", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    """Reconstruct both matched states and save tables, summary and figures."""
    args = parse_args()
    if args.timestep <= 0 or args.dt <= 0.0:
        raise ValueError("timestep and dt must be positive")
    bed_centres = read_liggghts_centres(args.bed_data.resolve())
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
    states = {}
    for label, case_dir in (("low", args.low_case), ("high", args.high_case)):
        frame = frame_at_step(case_dir.resolve(), args.timestep)
        states[label] = snapshot_metrics(
            frame,
            bed_solid,
            baseline_porosity,
            baseline_connectivity,
            domain,
            dt_s=args.dt,
            final_step=args.timestep,
        )
    rows = pd.DataFrame.from_dict(states, orient="index")
    summary = summarize_matched_ct(
        rows,
        intended_count_low=args.low_intended_count,
        intended_count_high=args.high_intended_count,
    )
    summary.update(
        {
            "low_case_dir": str(args.low_case.resolve()),
            "high_case_dir": str(args.high_case.resolve()),
            "bed_data": str(args.bed_data.resolve()),
        }
    )
    args.out.mkdir(parents=True, exist_ok=True)
    rows.rename_axis("loading").to_csv(args.out / "matched_loading_ct_metrics.csv")
    (args.out / "matched_loading_ct_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    plot_matched_ct(rows, summary, args.out / "matched_loading_ct_response")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
