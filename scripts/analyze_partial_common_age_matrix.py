#!/usr/bin/env python3
"""Analyze nonterminal axial migration at one common physical time."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_open_outlet_transport import (  # noqa: E402
    read_type2_frame,
    sorted_dump_paths,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the common-age diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--analysis-time", required=True, type=float)
    parser.add_argument("--dt", type=float, default=5.0e-10)
    parser.add_argument("--bed-length", type=float, default=0.045)
    parser.add_argument("--bed-particle-diameter", type=float, default=1.0e-3)
    parser.add_argument("--particle-density", type=float, default=2390.0)
    parser.add_argument("--gas-viscosity", type=float, default=1.96e-5)
    parser.add_argument("--gravity", type=float, default=9.81)
    parser.add_argument("--group-token", default="baseline_matrix")
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one input file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stokes_drag_to_weight_ratio(
    diameter_m: float,
    gas_velocity_m_s: float,
    gas_viscosity_pa_s: float,
    particle_density_kg_m3: float,
    gravity_m_s2: float,
) -> float:
    """Return ``3*pi*mu*d*u`` divided by spherical particle weight."""
    values = np.asarray(
        [
            diameter_m,
            gas_velocity_m_s,
            gas_viscosity_pa_s,
            particle_density_kg_m3,
            gravity_m_s2,
        ],
        dtype=float,
    )
    if not np.isfinite(values).all() or np.any(values <= 0.0):
        raise ValueError("Stokes drag-to-weight inputs must be finite and positive")
    return float(
        18.0
        * gas_viscosity_pa_s
        * gas_velocity_m_s
        / (particle_density_kg_m3 * diameter_m**2 * gravity_m_s2)
    )


def select_exact_frame(case_dir: Path, target_step: int):
    """Read the type-2 frame saved exactly at ``target_step``."""
    matches = []
    for path in sorted_dump_paths(case_dir):
        frame = read_type2_frame(path)
        if frame.timestep == target_step:
            matches.append((path, frame))
    if len(matches) != 1:
        raise ValueError(
            f"expected one type-2 frame at step {target_step} in {case_dir}; "
            f"found {len(matches)}"
        )
    return matches[0]


def summarize_frame(frame, bed_length_m: float) -> dict[str, float | int]:
    """Summarize upstream, in-bed and downstream populations in one frame."""
    if bed_length_m <= 0.0:
        raise ValueError("bed_length_m must be positive")
    if len(frame.ids) != len(np.unique(frame.ids)):
        raise ValueError("type-2 particle IDs must be unique within a frame")
    if not np.isfinite(frame.x).all():
        raise ValueError("type-2 axial coordinates must be finite")
    upstream = frame.x < 0.0
    in_bed = (frame.x >= 0.0) & (frame.x < bed_length_m)
    downstream = frame.x >= bed_length_m
    x = frame.x[in_bed]
    quantile = lambda q: float(np.quantile(x, q)) if len(x) else float("nan")
    return {
        "observed_particle_count": int(len(frame.ids)),
        "upstream_count": int(np.sum(upstream)),
        "in_bed_count": int(np.sum(in_bed)),
        "downstream_count": int(np.sum(downstream)),
        "in_bed_x50_m": quantile(0.50),
        "in_bed_x90_m": quantile(0.90),
        "in_bed_x99_m": quantile(0.99),
        "in_bed_xmax_m": float(np.max(x)) if len(x) else float("nan"),
    }


def count_expected_trend_violations(
    table: pd.DataFrame, metric: str = "in_bed_x90_m"
) -> dict[str, int]:
    """Count adjacent reversals for one axial-position statistic."""
    if metric not in table.columns:
        raise ValueError(f"trend metric is absent from table: {metric}")
    velocity_violations = 0
    velocity_pairs = 0
    for _, group in table.groupby("df_over_dp"):
        values = group.sort_values("gas_velocity_m_s")[metric].to_numpy(float)
        finite = np.isfinite(values[:-1]) & np.isfinite(values[1:])
        velocity_pairs += int(np.sum(finite))
        velocity_violations += int(np.sum((np.diff(values) < 0.0) & finite))

    size_violations = 0
    size_pairs = 0
    for _, group in table.groupby("gas_velocity_m_s"):
        values = group.sort_values("df_over_dp")[metric].to_numpy(float)
        finite = np.isfinite(values[:-1]) & np.isfinite(values[1:])
        size_pairs += int(np.sum(finite))
        size_violations += int(np.sum((np.diff(values) > 0.0) & finite))
    return {
        "velocity_adjacent_pairs": velocity_pairs,
        "velocity_trend_violations": velocity_violations,
        "size_adjacent_pairs": size_pairs,
        "size_trend_violations": size_violations,
    }


def plot_matrix(table: pd.DataFrame, out_dir: Path, analysis_time_s: float) -> None:
    """Save color heatmaps of the common-age 90th percentile and leading front."""
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 9,
        "axes.linewidth": 0.75,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
    for panel, (column, title) in enumerate(
        (("in_bed_x90_m", r"90th-percentile front, $x_{90}$ (mm)"),
         ("in_bed_xmax_m", r"Leading front, $x_{\max}$ (mm)"))
    ):
        pivot = table.pivot(
            index="df_over_dp", columns="gas_velocity_m_s", values=column
        ).sort_index(ascending=False)
        image = axes[panel].imshow(1000.0 * pivot.to_numpy(), cmap="viridis", aspect="auto")
        axes[panel].set_xticks(np.arange(len(pivot.columns)), labels=[f"{v:g}" for v in pivot.columns])
        axes[panel].set_yticks(np.arange(len(pivot.index)), labels=[f"{v:g}" for v in pivot.index])
        axes[panel].set_xlabel(r"Gas velocity, $u_g$ (m/s)")
        axes[panel].set_ylabel(r"Size ratio, $d_f/d_p$")
        axes[panel].set_title(title)
        axes[panel].text(0.02, 0.98, f"({chr(97 + panel)})", transform=axes[panel].transAxes,
                         va="top", ha="left", fontweight="bold", color="white")
        colorbar = fig.colorbar(image, ax=axes[panel], pad=0.02)
        colorbar.set_label("Axial position (mm)")
    fig.suptitle(f"Nonterminal common-age diagnostic at {1000.0 * analysis_time_s:.2f} ms")
    for suffix, kwargs in (("pdf", {}), ("eps", {"format": "eps"}), ("png", {"dpi": 500})):
        fig.savefig(out_dir / f"partial_common_age_matrix.{suffix}", **kwargs)
    plt.close(fig)


def analyze(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, object]]:
    """Analyze all selected baseline cases and return table plus diagnostic summary."""
    if args.analysis_time < 0.0 or args.dt <= 0.0:
        raise ValueError("analysis time must be nonnegative and dt must be positive")
    target_step_float = args.analysis_time / args.dt
    target_step = int(round(target_step_float))
    if not np.isclose(target_step_float, target_step, rtol=0.0, atol=1.0e-6):
        raise ValueError("analysis time must correspond to an integer DEM timestep")
    manifest_path = Path(args.manifest).resolve()
    project_root = Path(args.project_root).resolve()
    manifest = pd.read_csv(manifest_path)
    selected = manifest[
        manifest["groups"].fillna("").map(
            lambda value: args.group_token in str(value).split(";")
        )
    ].copy()
    if selected.empty:
        raise ValueError(f"manifest contains no cases with group token {args.group_token!r}")
    rows = []
    for item in selected.itertuples(index=False):
        case_dir = project_root / str(item.case_dir)
        source_path, frame = select_exact_frame(case_dir, target_step)
        diameter_m = float(item.df_over_dp) * args.bed_particle_diameter
        rows.append(
            {
                "run_id": str(item.run_id),
                "df_over_dp": float(item.df_over_dp),
                "gas_velocity_m_s": float(item.gas_velocity_m_s),
                "bed_seed": int(item.bed_seed),
                "release_seed": int(item.release_seed),
                "analysis_time_s": args.analysis_time,
                "timestep": target_step,
                "stokes_drag_to_weight_ratio": stokes_drag_to_weight_ratio(
                    diameter_m,
                    float(item.gas_velocity_m_s),
                    args.gas_viscosity,
                    args.particle_density,
                    args.gravity,
                ),
                "source_dump": str(source_path),
                "source_dump_sha256": file_sha256(source_path),
                **summarize_frame(frame, args.bed_length),
            }
        )
    table = pd.DataFrame(rows).sort_values(["df_over_dp", "gas_velocity_m_s"])
    baseline_levels = table.groupby(["df_over_dp", "gas_velocity_m_s"]).size()
    if len(table) != 25 or len(baseline_levels) != 25 or not (baseline_levels == 1).all():
        raise ValueError("baseline common-age diagnostic requires one case in each 5 x 5 cell")
    front_metrics = (
        "in_bed_x50_m",
        "in_bed_x90_m",
        "in_bed_x99_m",
        "in_bed_xmax_m",
    )
    correlations = {
        metric: float(
            table[["stokes_drag_to_weight_ratio", metric]]
            .corr(method="spearman")
            .iloc[0, 1]
        )
        for metric in front_metrics
    }
    trend_checks = {
        metric: count_expected_trend_violations(table, metric)
        for metric in front_metrics
    }
    summary = {
        "status": "diagnostic_only_not_terminal",
        "scope": (
            "Common-age in-bed migration diagnostic for pipeline checking; "
            "not final BTC evidence and not eligible for manuscript claims."
        ),
        "analysis_time_s": args.analysis_time,
        "target_step": target_step,
        "case_count": int(len(table)),
        "all_particle_counts_equal_3000": bool((table["observed_particle_count"] == 3000).all()),
        "total_downstream_particles": int(table["downstream_count"].sum()),
        "spearman_fdw_vs_front_metrics": correlations,
        "front_metric_trend_checks": trend_checks,
        "population_fronts_monotone_but_leading_particle_not_required": bool(
            all(
                trend_checks[metric]["velocity_trend_violations"] == 0
                and trend_checks[metric]["size_trend_violations"] == 0
                for metric in front_metrics[:-1]
            )
            and (
                trend_checks["in_bed_xmax_m"]["velocity_trend_violations"] > 0
                or trend_checks["in_bed_xmax_m"]["size_trend_violations"] > 0
            )
        ),
        "manifest": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
    }
    return table, summary


def main() -> int:
    """Run the diagnostic and save reproducible tabular and graphical outputs."""
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    table, summary = analyze(args)
    table.to_csv(out_dir / "partial_common_age_matrix.csv", index=False)
    (out_dir / "partial_common_age_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_matrix(table, out_dir, args.analysis_time)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
