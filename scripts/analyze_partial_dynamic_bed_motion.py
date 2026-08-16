#!/usr/bin/env python3
"""Quantify dynamic-bed motion at the latest common saved timestep."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_dynamic_module():
    """Load shared bed-position and displacement functions."""
    path = Path(__file__).with_name("compare_dynamic_bed_sensitivity.py")
    spec = importlib.util.spec_from_file_location("dynamic_bed_comparison", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def available_all_dump_steps(case_dir: Path, run_id: str, module) -> set[int]:
    """Return saved all-particle timesteps for one dynamic-bed case."""
    paths = list(case_dir.glob(f"{run_id}_all_*.dump"))
    if not paths:
        raise FileNotFoundError(f"No all-particle dumps in {case_dir}")
    return {module.dump_step(path) for path in paths}


def analyze_common_step(
    manifest: pd.DataFrame,
    project_root: Path,
    *,
    dt_s: float,
    final_step: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Calculate bed displacement for every case at one common timestep."""
    if dt_s <= 0.0 or final_step <= 0:
        raise ValueError("dt_s and final_step must be positive")
    required = {"run_id", "case_dir", "df_over_dp", "gas_velocity_m_s"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest lacks columns: {sorted(missing)}")
    module = load_dynamic_module()
    records = manifest.to_dict(orient="records")
    step_sets = []
    for record in records:
        case_dir = project_root / str(record["case_dir"])
        step_sets.append(
            available_all_dump_steps(case_dir, str(record["run_id"]), module)
        )
    common = set.intersection(*step_sets)
    if not common:
        raise ValueError("Dynamic-bed cases have no common saved timestep")
    selected_step = max(common)
    rows = []
    for record in records:
        case_dir = project_root / str(record["case_dir"])
        metrics = module.bed_displacement_metrics(
            case_dir,
            str(record["run_id"]),
            selected_step=selected_step,
        )
        rows.append(
            {
                **record,
                **metrics,
                "elapsed_time_s": selected_step * dt_s,
                "solver_completion_fraction": selected_step / final_step,
            }
        )
    table = pd.DataFrame(rows).sort_values(["df_over_dp", "gas_velocity_m_s"])
    terminal = selected_step >= final_step
    component_rms_ranges = {
        axis: [
            float(table[f"bed_rms_displacement_{axis}_over_dp"].min()),
            float(table[f"bed_rms_displacement_{axis}_over_dp"].max()),
        ]
        for axis in ("x", "y", "z")
    }
    maximum_com_shift = max(
        float(table[f"bed_center_of_mass_shift_{axis}_over_dp"].abs().max())
        for axis in ("x", "y", "z")
    )
    summary = {
        "status": (
            "completed_matched_terminal_snapshot"
            if terminal
            else "matched_time_running_snapshot"
        ),
        "common_timestep": selected_step,
        "elapsed_time_s": selected_step * dt_s,
        "solver_completion_fraction": selected_step / final_step,
        "case_count": len(table),
        "bed_rms_displacement_over_dp_range": [
            float(table["bed_rms_displacement_over_dp"].min()),
            float(table["bed_rms_displacement_over_dp"].max()),
        ],
        "bed_q95_displacement_over_dp_range": [
            float(table["bed_q95_displacement_over_dp"].min()),
            float(table["bed_q95_displacement_over_dp"].max()),
        ],
        "bed_max_displacement_over_dp_range": [
            float(table["bed_max_displacement_over_dp"].min()),
            float(table["bed_max_displacement_over_dp"].max()),
        ],
        "maximum_fraction_above_0p01_dp": float(
            table["bed_fraction_displacement_gt_1e-2_dp"].max()
        ),
        "component_rms_displacement_over_dp_ranges": component_rms_ranges,
        "maximum_abs_center_of_mass_shift_over_dp": maximum_com_shift,
        "scope": (
            "Completed terminal bed-motion response; transport consequences are "
            "reported by the paired frozen/dynamic comparison."
            if terminal
            else "Matched-time intermediate bed motion only; transport sensitivity "
            "requires completed dynamic and frozen trajectories."
        ),
    }
    return table, summary


def configure_style() -> None:
    """Apply compact color-first journal settings."""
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


def plot_motion(table: pd.DataFrame, out_base: Path) -> None:
    """Plot raw bed-displacement summaries for all three cases."""
    configure_style()
    labels = [
        f"{ratio:g}, {velocity:g}"
        for ratio, velocity in zip(table["df_over_dp"], table["gas_velocity_m_s"])
    ]
    x = np.arange(len(table))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), constrained_layout=True)
    for column, label, marker, color in (
        ("bed_rms_displacement_over_dp", "RMS", "o", "#2F5597"),
        ("bed_q95_displacement_over_dp", "95th percentile", "s", "#009E73"),
        ("bed_max_displacement_over_dp", "Maximum", "^", "#D55E00"),
    ):
        axes[0].plot(
            x,
            table[column].to_numpy(dtype=float),
            linestyle="none",
            marker=marker,
            color=color,
            markerfacecolor="white" if marker != "o" else color,
            markersize=5,
            label=label,
        )
    for axis_name, marker, color in (
        ("x", "o", "#2F5597"),
        ("y", "s", "#009E73"),
        ("z", "^", "#D55E00"),
    ):
        axes[1].plot(
            x,
            table[f"bed_rms_displacement_{axis_name}_over_dp"].to_numpy(
                dtype=float
            ),
            linestyle="none",
            marker=marker,
            color=color,
            markerfacecolor="white" if marker != "o" else color,
            markersize=5,
            label=rf"${axis_name}$ component",
        )
    axes[2].plot(
        x,
        100.0 * table["bed_fraction_displacement_gt_1e-3_dp"].to_numpy(dtype=float),
        "o",
        color="#2F5597",
        label=r"$\Delta>10^{-3}d_p$",
    )
    axes[2].plot(
        x,
        100.0 * table["bed_fraction_displacement_gt_1e-2_dp"].to_numpy(dtype=float),
        "s",
        color="#D55E00",
        markerfacecolor="white",
        label=r"$\Delta>10^{-2}d_p$",
    )
    axes[0].set_ylabel(r"Bed-particle displacement, $\Delta/d_p$")
    axes[0].set_yscale("log")
    axes[1].set_ylabel(r"Component RMS displacement, $\Delta_i/d_p$")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("Fraction of bed particles (%)")
    axes[2].set_ylim(bottom=0.0)
    for index, axis in enumerate(axes):
        axis.set_xticks(x, labels)
        axis.set_xlabel(r"$(d_f/d_p,\ u_g\ [\mathrm{m\,s^{-1}}])$")
        axis.legend(loc="best")
        axis.text(
            0.0,
            1.02,
            f"({chr(97 + index)})",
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


def parse_args() -> argparse.Namespace:
    """Parse the dynamic manifest, project root and timing settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--dt", type=float, default=5.0e-10)
    parser.add_argument("--final-step", type=int, default=81_000_000)
    parser.add_argument(
        "--artifact-prefix",
        default="partial",
        choices=("partial", "terminal"),
        help="Label outputs as intermediate or completed terminal evidence.",
    )
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the matched-time table, summary and journal figure."""
    args = parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    table, summary = analyze_common_step(
        pd.read_csv(Path(args.manifest).resolve()),
        Path(args.project_root).resolve(),
        dt_s=args.dt,
        final_step=args.final_step,
    )
    if args.artifact_prefix == "terminal" and not summary["status"].startswith("completed"):
        raise RuntimeError("Terminal bed-motion analysis requested before final-step")
    prefix = args.artifact_prefix
    table.to_csv(out / f"{prefix}_dynamic_bed_motion.csv", index=False)
    (out / f"{prefix}_dynamic_bed_motion_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_motion(table, out / f"{prefix}_dynamic_bed_motion")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
