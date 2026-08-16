#!/usr/bin/env python3
"""Quantify finite-Re and transverse-drag terms at matched running snapshots."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_open_outlet_transport import read_type2_frame  # noqa: E402


STEP_RE = re.compile(r"_type2_(\d+)\.dump$")


def indexed_type2_dumps(case_dir: Path, run_id: str) -> dict[int, Path]:
    """Return periodic type-2 dump paths indexed by timestep."""
    result: dict[int, Path] = {}
    for path in case_dir.glob(f"{run_id}_type2_*.dump"):
        match = STEP_RE.search(path.name)
        if match:
            result[int(match.group(1))] = path
    if not result:
        raise FileNotFoundError(f"No type-2 dumps found in {case_dir}")
    return result


def latest_common_step(manifest: pd.DataFrame, project_root: Path) -> int:
    """Return the latest dump timestep shared by every declared case."""
    sets = []
    for record in manifest.to_dict(orient="records"):
        case_dir = project_root / str(record["case_dir"])
        sets.append(set(indexed_type2_dumps(case_dir, str(record["run_id"]))))
    common = set.intersection(*sets)
    if not common:
        raise ValueError("Cases have no common type-2 dump timestep")
    return max(common)


def sampled_common_steps(
    manifest: pd.DataFrame,
    project_root: Path,
    *,
    maximum_samples: int = 8,
    require_particles: bool = False,
) -> list[int]:
    """Return evenly distributed common dump steps, including valid endpoints."""
    if maximum_samples < 2:
        raise ValueError("maximum_samples must be at least two")
    dump_maps = []
    for record in manifest.to_dict(orient="records"):
        case_dir = project_root / str(record["case_dir"])
        dump_maps.append(indexed_type2_dumps(case_dir, str(record["run_id"])))
    common = sorted(set.intersection(*(set(mapping) for mapping in dump_maps)))
    if not common:
        raise ValueError("Cases have no common type-2 dump timestep")
    if require_particles:
        common = [
            step
            for step in common
            if all(len(read_type2_frame(mapping[step]).x) > 0 for mapping in dump_maps)
        ]
        if not common:
            raise ValueError("Cases have no common dump timestep containing fine particles")
    if len(common) <= maximum_samples:
        return common
    indices = np.linspace(0, len(common) - 1, maximum_samples)
    selected = sorted({common[int(round(index))] for index in indices})
    if selected[0] != common[0] or selected[-1] != common[-1]:
        raise RuntimeError("Common-step sampling failed to retain both endpoints")
    return selected


def finite_re_terms(
    vx: np.ndarray,
    *,
    gas_velocity_m_s: float,
    fine_diameter_m: float,
    gas_density_kg_m3: float,
    gas_viscosity_pa_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return instantaneous axial particle Reynolds number and drag correction."""
    if min(gas_velocity_m_s, fine_diameter_m, gas_density_kg_m3, gas_viscosity_pa_s) <= 0.0:
        raise ValueError("Gas and particle parameters must be positive")
    reynolds = (
        gas_density_kg_m3
        * fine_diameter_m
        * np.abs(gas_velocity_m_s - np.asarray(vx, dtype=float))
        / gas_viscosity_pa_s
    )
    return reynolds, 1.0 + 0.15 * reynolds**0.687


def transverse_drag_to_weight(
    vy: np.ndarray,
    vz: np.ndarray,
    *,
    fine_diameter_m: float,
    gas_viscosity_pa_s: float,
    particle_density_kg_m3: float,
    gravity_m_s2: float,
) -> np.ndarray:
    """Return transverse Stokes-drag magnitude divided by particle weight."""
    if min(
        fine_diameter_m,
        gas_viscosity_pa_s,
        particle_density_kg_m3,
        gravity_m_s2,
    ) <= 0.0:
        raise ValueError("Particle and force parameters must be positive")
    speed = np.hypot(np.asarray(vy, dtype=float), np.asarray(vz, dtype=float))
    drag = 3.0 * np.pi * gas_viscosity_pa_s * fine_diameter_m * speed
    weight = np.pi * particle_density_kg_m3 * gravity_m_s2 * fine_diameter_m**3 / 6.0
    return drag / weight


def transverse_to_axial_drag_ratio(
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    *,
    gas_velocity_m_s: float,
) -> np.ndarray:
    """Return the transverse-to-axial Stokes-drag magnitude ratio.

    The common Stokes coefficient cancels, leaving
    ``hypot(vy, vz) / abs(gas_velocity_m_s - vx)``. A machine-scale floor is
    applied only to avoid division by numerical zero when axial slip vanishes.
    """
    if gas_velocity_m_s <= 0.0:
        raise ValueError("gas_velocity_m_s must be positive")
    vx = np.asarray(vx, dtype=float)
    vy = np.asarray(vy, dtype=float)
    vz = np.asarray(vz, dtype=float)
    if vx.shape != vy.shape or vx.shape != vz.shape:
        raise ValueError("velocity components must have identical shapes")
    transverse_speed = np.hypot(vy, vz)
    axial_slip = np.abs(gas_velocity_m_s - vx)
    floor = np.finfo(float).eps * max(1.0, gas_velocity_m_s)
    return transverse_speed / np.maximum(axial_slip, floor)


def distribution_summary(values: np.ndarray, prefix: str) -> dict[str, float]:
    """Return transparent distribution quantiles without treating particles as replicates."""
    values = np.asarray(values, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"No finite values for {prefix}")
    return {
        f"{prefix}_q10": float(np.quantile(values, 0.10)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_q90": float(np.quantile(values, 0.90)),
        f"{prefix}_max": float(np.max(values)),
    }


def analyze_branch(
    manifest: pd.DataFrame,
    project_root: Path,
    *,
    branch: str,
    common_step: int,
    bed_length_m: float,
    bed_diameter_m: float,
    gas_density_kg_m3: float,
    gas_viscosity_pa_s: float,
    particle_density_kg_m3: float,
    gravity_m_s2: float,
) -> pd.DataFrame:
    """Calculate model-term distributions for one three-case branch."""
    rows = []
    for record in manifest.to_dict(orient="records"):
        run_id = str(record["run_id"])
        case_dir = project_root / str(record["case_dir"])
        path = indexed_type2_dumps(case_dir, run_id)[common_step]
        frame = read_type2_frame(path)
        diameter = float(record["df_over_dp"]) * bed_diameter_m
        in_bed = (frame.x >= 0.0) & (frame.x < bed_length_m)
        row: dict[str, object] = {
            **record,
            "branch": branch,
            "timestep": common_step,
            "fine_particles_in_frame": int(len(frame.x)),
            "fine_particles_in_bed": int(np.count_nonzero(in_bed)),
        }
        if branch == "finite_re":
            re_all, correction_all = finite_re_terms(
                frame.vx,
                gas_velocity_m_s=float(record["gas_velocity_m_s"]),
                fine_diameter_m=diameter,
                gas_density_kg_m3=gas_density_kg_m3,
                gas_viscosity_pa_s=gas_viscosity_pa_s,
            )
            row.update(distribution_summary(re_all, "re_all"))
            row.update(distribution_summary(correction_all, "correction_all"))
            if np.any(in_bed):
                row.update(distribution_summary(re_all[in_bed], "re_in_bed"))
                row.update(distribution_summary(correction_all[in_bed], "correction_in_bed"))
        elif branch == "vector_stokes":
            ratio_all = transverse_drag_to_weight(
                frame.vy,
                frame.vz,
                fine_diameter_m=diameter,
                gas_viscosity_pa_s=gas_viscosity_pa_s,
                particle_density_kg_m3=particle_density_kg_m3,
                gravity_m_s2=gravity_m_s2,
            )
            row.update(distribution_summary(ratio_all, "transverse_drag_to_weight_all"))
            row["fraction_transverse_drag_gt_0p1_weight_all"] = float(
                np.mean(ratio_all > 0.1)
            )
            row["fraction_transverse_drag_gt_weight_all"] = float(np.mean(ratio_all > 1.0))
            relative_all = transverse_to_axial_drag_ratio(
                frame.vx,
                frame.vy,
                frame.vz,
                gas_velocity_m_s=float(record["gas_velocity_m_s"]),
            )
            row.update(distribution_summary(relative_all, "transverse_to_axial_drag_all"))
            row["fraction_transverse_drag_gt_axial_drag_all"] = float(
                np.mean(relative_all > 1.0)
            )
            if np.any(in_bed):
                ratio_bed = ratio_all[in_bed]
                row.update(
                    distribution_summary(ratio_bed, "transverse_drag_to_weight_in_bed")
                )
                row["fraction_transverse_drag_gt_0p1_weight_in_bed"] = float(
                    np.mean(ratio_bed > 0.1)
                )
                row["fraction_transverse_drag_gt_weight_in_bed"] = float(
                    np.mean(ratio_bed > 1.0)
                )
                relative_bed = relative_all[in_bed]
                row.update(
                    distribution_summary(
                        relative_bed,
                        "transverse_to_axial_drag_in_bed",
                    )
                )
                row["fraction_transverse_drag_gt_axial_drag_in_bed"] = float(
                    np.mean(relative_bed > 1.0)
                )
        else:
            raise ValueError(f"Unsupported branch: {branch}")
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["df_over_dp", "gas_velocity_m_s"])


def analyze_branch_history(
    manifest: pd.DataFrame,
    project_root: Path,
    *,
    branch: str,
    common_steps: list[int],
    **kwargs,
) -> pd.DataFrame:
    """Calculate force-term distributions at several shared saved times."""
    if not common_steps or common_steps != sorted(set(common_steps)):
        raise ValueError("common_steps must be a nonempty, sorted unique list")
    frames = [
        analyze_branch(
            manifest,
            project_root,
            branch=branch,
            common_step=step,
            **kwargs,
        )
        for step in common_steps
    ]
    return pd.concat(frames, ignore_index=True).sort_values(
        ["run_id", "timestep"]
    )


def temporal_median_summary(
    history: pd.DataFrame,
    *,
    metric: str,
) -> pd.DataFrame:
    """Summarize the saved-time range of one per-frame particle median."""
    required = {"run_id", "df_over_dp", "gas_velocity_m_s", "timestep", metric}
    missing = required.difference(history.columns)
    if missing or history.empty:
        raise ValueError(f"Force-term history lacks columns: {sorted(missing)}")
    rows = []
    for run_id, group in history.groupby("run_id", sort=True):
        group = group.sort_values("timestep").reset_index(drop=True)
        values = group[metric].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite temporal force term for {run_id}")
        minimum = float(np.min(values))
        maximum = float(np.max(values))
        first = float(values[0])
        latest = float(values[-1])
        peak_index = int(np.argmax(values))
        post_peak = values[peak_index:]
        post_peak_nonincreasing = bool(np.all(np.diff(post_peak) <= 1.0e-12))
        rows.append(
            {
                "run_id": str(run_id),
                "df_over_dp": float(group.iloc[0]["df_over_dp"]),
                "gas_velocity_m_s": float(group.iloc[0]["gas_velocity_m_s"]),
                "sampled_frame_count": int(len(group)),
                "first_timestep": int(group["timestep"].min()),
                "last_timestep": int(group["timestep"].max()),
                "metric": metric,
                "temporal_median_min": minimum,
                "temporal_median_max": maximum,
                "temporal_median_first": first,
                "temporal_median_latest": latest,
                "temporal_median_peak_timestep": int(
                    group.iloc[peak_index]["timestep"]
                ),
                "temporal_median_latest_to_peak_ratio": (
                    0.0 if maximum == 0.0 else latest / maximum
                ),
                "temporal_median_post_peak_nonincreasing": post_peak_nonincreasing,
                "temporal_median_span": maximum - minimum,
                "temporal_median_relative_span": (
                    0.0 if latest == 0.0 else (maximum - minimum) / abs(latest)
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(["df_over_dp", "gas_velocity_m_s"])


def configure_style() -> None:
    """Apply compact, colorblind-safe plotting settings."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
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
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def quantile_plot(
    axis,
    table: pd.DataFrame,
    *,
    prefix: str,
    ylabel: str,
    color: str,
) -> None:
    """Plot median and 10th--90th percentile ranges for each condition."""
    x = np.arange(len(table))
    median = table[f"{prefix}_median"].to_numpy(dtype=float)
    low = table[f"{prefix}_q10"].to_numpy(dtype=float)
    high = table[f"{prefix}_q90"].to_numpy(dtype=float)
    axis.errorbar(
        x,
        median,
        yerr=np.vstack((median - low, high - median)),
        fmt="o",
        color=color,
        markerfacecolor="white",
        markeredgecolor=color,
        capsize=3,
        linewidth=1.0,
    )
    labels = [
        f"{ratio:g}, {velocity:g}"
        for ratio, velocity in zip(table["df_over_dp"], table["gas_velocity_m_s"])
    ]
    axis.set_xticks(x, labels)
    axis.set_xlabel(r"$(d_f/d_p,\ u_g\ [\mathrm{m\,s^{-1}}])$")
    axis.set_ylabel(ylabel)


def plot_terms(finite: pd.DataFrame, vector: pd.DataFrame, out_base: Path) -> None:
    """Plot finite-Re correction and transverse-to-axial drag distributions."""
    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), constrained_layout=True)
    quantile_plot(
        axes[0],
        finite,
        prefix="correction_in_bed",
        ylabel="Schiller--Naumann correction",
        color="#D55E00",
    )
    quantile_plot(
        axes[1],
        vector,
        prefix="transverse_to_axial_drag_in_bed",
        ylabel=r"Drag-component ratio, $F_\perp/|F_x|$",
        color="#009E73",
    )
    axes[0].axhline(1.0, color="#7B8491", linestyle="--", linewidth=0.9)
    axes[1].set_yscale("log")
    for index, axis in enumerate(axes):
        axis.text(
            0.0,
            1.02,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            clip_on=False,
            zorder=10,
        )
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out_base.with_suffix(f".{suffix}"), **kwargs)
    plt.close(fig)


def plot_time_evolution(
    finite_history: pd.DataFrame,
    vector_history: pd.DataFrame,
    out_base: Path,
    *,
    dt_s: float = 5.0e-10,
) -> None:
    """Plot saved-time evolution of finite-Re and transverse-force medians."""
    if dt_s <= 0.0:
        raise ValueError("dt_s must be positive")
    configure_style()
    fig = plt.figure(figsize=(6.8, 5.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 2)
    axes = (
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, :]),
    )
    styles = (
        ("#2F5597", "o", "-"),
        ("#009E73", "s", "--"),
        ("#D55E00", "^", "-."),
    )
    panels = (
        (
            axes[0],
            finite_history,
            "correction_in_bed_median",
            "Median Schiller--Naumann correction",
        ),
        (
            axes[1],
            vector_history,
            "transverse_to_axial_drag_in_bed_median",
            r"Median drag-component ratio, $F_\perp/|F_x|$",
        ),
        (
            axes[2],
            vector_history,
            "transverse_drag_to_weight_in_bed_median",
            r"Median transverse drag-to-weight ratio, $F_\perp/W$",
        ),
    )
    for axis, table, metric, ylabel in panels:
        groups = list(table.groupby("run_id", sort=False))
        if not 1 <= len(groups) <= len(styles):
            raise ValueError("Time-evolution plot supports one to three matched cases")
        for (_, group), (color, marker, linestyle) in zip(groups, styles):
            group = group.sort_values("timestep")
            ratio = float(group.iloc[0]["df_over_dp"])
            velocity = float(group.iloc[0]["gas_velocity_m_s"])
            axis.plot(
                1.0e3 * dt_s * group["timestep"].to_numpy(dtype=float),
                group[metric].to_numpy(dtype=float),
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1.15,
                markersize=4.0,
                markerfacecolor="white",
                markeredgecolor=color,
                label=rf"$d_f/d_p={ratio:g}$, $u_g={velocity:g}$ m/s",
            )
        axis.set_xlabel("Simulation time (ms)")
        axis.set_ylabel(ylabel)
        axis.set_xlim(left=0.0)
    axes[0].legend(loc="best", fontsize=8)
    axes[2].axhline(1.0, color="#7B8491", linestyle=":", linewidth=0.9)
    for index, axis in enumerate(axes):
        axis.text(
            0.0,
            1.02,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            fontweight="bold",
        )
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out_base.with_suffix(f".{suffix}"), **kwargs)
    plt.close(fig)


def validate_manifest_pair(
    finite_manifest: pd.DataFrame, vector_manifest: pd.DataFrame
) -> int:
    """Validate matching physical conditions and return their declared count."""
    required = {"run_id", "df_over_dp", "gas_velocity_m_s"}
    for frame, label in (
        (finite_manifest, "finite-Re manifest"),
        (vector_manifest, "vector-Stokes manifest"),
    ):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} lacks columns: {sorted(missing)}")
        if not 1 <= len(frame) <= 3:
            raise ValueError(f"{label} must declare one to three cases")
    finite_conditions = set(
        zip(finite_manifest["df_over_dp"], finite_manifest["gas_velocity_m_s"])
    )
    vector_conditions = set(
        zip(vector_manifest["df_over_dp"], vector_manifest["gas_velocity_m_s"])
    )
    if finite_conditions != vector_conditions:
        raise ValueError("Finite-Re and vector-Stokes manifests do not match")
    return len(finite_manifest)


def result_status(*, terminal: bool, declared_case_count: int) -> str:
    """Distinguish a completed subset from the full three-condition design."""
    if not 1 <= declared_case_count <= 3:
        raise ValueError("declared_case_count must lie between one and three")
    if terminal and declared_case_count == 3:
        return "completed_matched_terminal_snapshots"
    if terminal:
        return "completed_terminal_subset"
    return "matched_step_running_snapshots"


def parse_args() -> argparse.Namespace:
    """Parse branch manifests, physical constants and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finite-manifest", required=True)
    parser.add_argument("--vector-manifest", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--bed-length", type=float, default=0.045)
    parser.add_argument("--bed-diameter", type=float, default=1.0e-3)
    parser.add_argument("--gas-density", type=float, default=0.164)
    parser.add_argument("--gas-viscosity", type=float, default=1.96e-5)
    parser.add_argument("--particle-density", type=float, default=2390.0)
    parser.add_argument("--gravity", type=float, default=9.81)
    parser.add_argument("--final-step", type=int, default=81_000_000)
    parser.add_argument(
        "--artifact-prefix",
        default="partial",
        choices=("partial", "terminal"),
        help="Label outputs as intermediate or completed terminal evidence.",
    )
    return parser.parse_args()


def main() -> int:
    """Write matched-step model-term tables, summary and figure."""
    args = parse_args()
    if args.final_step <= 0:
        raise ValueError("final-step must be positive")
    project_root = Path(args.project_root).resolve()
    finite_manifest = pd.read_csv(Path(args.finite_manifest).resolve())
    vector_manifest = pd.read_csv(Path(args.vector_manifest).resolve())
    declared_case_count = validate_manifest_pair(finite_manifest, vector_manifest)
    finite_step = latest_common_step(finite_manifest, project_root)
    vector_step = latest_common_step(vector_manifest, project_root)
    finite_steps = sampled_common_steps(
        finite_manifest,
        project_root,
        require_particles=True,
    )
    vector_steps = sampled_common_steps(
        vector_manifest,
        project_root,
        require_particles=True,
    )
    common = dict(
        bed_length_m=args.bed_length,
        bed_diameter_m=args.bed_diameter,
        gas_density_kg_m3=args.gas_density,
        gas_viscosity_pa_s=args.gas_viscosity,
        particle_density_kg_m3=args.particle_density,
        gravity_m_s2=args.gravity,
    )
    finite = analyze_branch(
        finite_manifest,
        project_root,
        branch="finite_re",
        common_step=finite_step,
        **common,
    )
    vector = analyze_branch(
        vector_manifest,
        project_root,
        branch="vector_stokes",
        common_step=vector_step,
        **common,
    )
    finite_history = analyze_branch_history(
        finite_manifest,
        project_root,
        branch="finite_re",
        common_steps=finite_steps,
        **common,
    )
    vector_history = analyze_branch_history(
        vector_manifest,
        project_root,
        branch="vector_stokes",
        common_steps=vector_steps,
        **common,
    )
    finite_temporal = temporal_median_summary(
        finite_history,
        metric="correction_in_bed_median",
    )
    vector_temporal = temporal_median_summary(
        vector_history,
        metric="transverse_to_axial_drag_in_bed_median",
    )
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prefix = args.artifact_prefix
    terminal = finite_step >= args.final_step and vector_step >= args.final_step
    if prefix == "terminal" and not terminal:
        raise RuntimeError(
            "Terminal force-term analysis requested before both branches reached final-step"
        )
    finite.to_csv(out / f"{prefix}_finite_re_terms.csv", index=False)
    vector.to_csv(out / f"{prefix}_vector_stokes_terms.csv", index=False)
    finite_history.to_csv(out / f"{prefix}_finite_re_terms_time_series.csv", index=False)
    vector_history.to_csv(out / f"{prefix}_vector_stokes_terms_time_series.csv", index=False)
    finite_temporal.to_csv(out / f"{prefix}_finite_re_temporal_stability.csv", index=False)
    vector_temporal.to_csv(out / f"{prefix}_vector_stokes_temporal_stability.csv", index=False)
    summary = {
        "status": result_status(
            terminal=terminal,
            declared_case_count=declared_case_count,
        ),
        "declared_case_count": declared_case_count,
        "full_three_condition_design": declared_case_count == 3,
        "finite_re_common_step": finite_step,
        "vector_stokes_common_step": vector_step,
        "finite_re_sampled_common_steps": finite_steps,
        "vector_stokes_sampled_common_steps": vector_steps,
        "finite_re_in_bed_correction_median_range": [
            float(finite["correction_in_bed_median"].min()),
            float(finite["correction_in_bed_median"].max()),
        ],
        "finite_re_in_bed_correction_q90_range": [
            float(finite["correction_in_bed_q90"].min()),
            float(finite["correction_in_bed_q90"].max()),
        ],
        "vector_in_bed_transverse_drag_to_weight_median_range": [
            float(vector["transverse_drag_to_weight_in_bed_median"].min()),
            float(vector["transverse_drag_to_weight_in_bed_median"].max()),
        ],
        "vector_in_bed_transverse_drag_to_weight_q90_range": [
            float(vector["transverse_drag_to_weight_in_bed_q90"].min()),
            float(vector["transverse_drag_to_weight_in_bed_q90"].max()),
        ],
        "vector_in_bed_transverse_to_axial_drag_median_range": [
            float(vector["transverse_to_axial_drag_in_bed_median"].min()),
            float(vector["transverse_to_axial_drag_in_bed_median"].max()),
        ],
        "vector_in_bed_transverse_to_axial_drag_q90_range": [
            float(vector["transverse_to_axial_drag_in_bed_q90"].min()),
            float(vector["transverse_to_axial_drag_in_bed_q90"].max()),
        ],
        "vector_fraction_transverse_drag_gt_axial_drag_in_bed_range": [
            float(vector["fraction_transverse_drag_gt_axial_drag_in_bed"].min()),
            float(vector["fraction_transverse_drag_gt_axial_drag_in_bed"].max()),
        ],
        "vector_fraction_transverse_drag_gt_weight_in_bed_range": [
            float(vector["fraction_transverse_drag_gt_weight_in_bed"].min()),
            float(vector["fraction_transverse_drag_gt_weight_in_bed"].max()),
        ],
        "finite_re_max_temporal_relative_span_of_median": float(
            finite_temporal["temporal_median_relative_span"].max()
        ),
        "vector_max_temporal_relative_span_of_median": float(
            vector_temporal["temporal_median_relative_span"].max()
        ),
        "vector_latest_to_peak_ratio_range": [
            float(vector_temporal["temporal_median_latest_to_peak_ratio"].min()),
            float(vector_temporal["temporal_median_latest_to_peak_ratio"].max()),
        ],
        "vector_all_post_peak_medians_nonincreasing": bool(
            vector_temporal["temporal_median_post_peak_nonincreasing"].all()
        ),
        "final_step": args.final_step,
        "scope": (
            "Completed matched-terminal force-term distributions for the full "
            "three-condition design; transport consequences are reported by the "
            "paired sensitivity comparisons."
            if terminal and declared_case_count == 3
            else "Completed terminal force-term distributions for a declared "
            "subset; no matrix-wide or paired transport conclusion is drawn."
            if terminal
            else "Saved-time force-term distributions from running cases; final "
            "transport consequences require completed matched baseline pairs."
        ),
    }
    (out / f"{prefix}_drag_model_terms_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_terms(finite, vector, out / f"{prefix}_drag_model_terms")
    plot_time_evolution(
        finite_history,
        vector_history,
        out / f"{prefix}_drag_model_terms_time_evolution",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
