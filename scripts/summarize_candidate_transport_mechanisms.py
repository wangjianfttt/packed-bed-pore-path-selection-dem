#!/usr/bin/env python3
"""Summarize complete candidate drag-model trajectories before paired comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from compare_finite_re_drag_sensitivity import event_array, load_metrics


def parse_args() -> argparse.Namespace:
    """Parse labeled candidate roots, comparison horizon, and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        metavar="LABEL=ANALYSIS_ROOT",
        help="Repeat for each completed candidate model.",
    )
    parser.add_argument("--time", type=float, default=0.04)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def parse_candidate(value: str) -> tuple[str, Path]:
    """Return a nonempty model label and resolved analysis root."""
    if "=" not in value:
        raise ValueError("--candidate must have the form LABEL=ANALYSIS_ROOT")
    label, path = value.split("=", maxsplit=1)
    if not label.strip() or not path.strip():
        raise ValueError("Candidate label and analysis root must both be nonempty")
    return label.strip(), Path(path).expanduser().resolve()


def finite_quantile(series: pd.Series, probability: float) -> float | None:
    """Return one finite quantile, or None when no finite observation exists."""
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    return None if not len(values) else float(np.quantile(values, probability))


def summarize_case(
    model: str,
    root: Path,
    record: dict[str, object],
    horizon_s: float,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Summarize first passage and trajectory geometry for one complete case."""
    run_id = str(record["run_id"])
    case_root = root / "cases" / run_id
    first_passage = pd.read_csv(case_root / "particle_first_passage.csv")
    profile = pd.read_csv(case_root / "final_axial_profile.csv")
    metrics = load_metrics(root, run_id, horizon_s)

    crossing_times = pd.to_numeric(
        first_passage.loc[event_array(first_passage["crossed_outlet"]), "first_crossing_time_s"],
        errors="coerce",
    )
    crossing_times = crossing_times[
        np.isfinite(crossing_times) & (crossing_times <= horizon_s + 1.0e-12)
    ]
    counts = pd.to_numeric(profile["fine_particle_count"], errors="coerce").fillna(0.0)
    centers = pd.to_numeric(profile["x_center_m"], errors="raise")
    profile_count = float(counts.sum())
    centroid = None if profile_count <= 0.0 else float(np.sum(counts * centers) / profile_count)

    trajectory_columns = {
        "net_axial_displacement_m": ("net_axial_displacement_median_m", 0.50),
        "sampled_axial_path_m": ("sampled_axial_path_median_m", 0.50),
        "sampled_tortuosity": ("sampled_tortuosity_median", 0.50),
        "sampled_backtracking_fraction": ("backtracking_fraction_median", 0.50),
        "sampled_transverse_to_axial_path": (
            "transverse_to_axial_path_median",
            0.50,
        ),
    }
    summary: dict[str, object] = {
        "candidate_model": model,
        "run_id": run_id,
        "df_over_dp": float(record["df_over_dp"]),
        "gas_velocity_m_s": float(record["gas_velocity_m_s"]),
        "comparison_horizon_s": horizon_s,
        **metrics,
        "first_crossing_time_q10_s": finite_quantile(crossing_times, 0.10),
        "first_crossing_time_median_s": finite_quantile(crossing_times, 0.50),
        "first_crossing_time_q90_s": finite_quantile(crossing_times, 0.90),
        "net_axial_displacement_q90_m": finite_quantile(
            first_passage["net_axial_displacement_m"], 0.90
        ),
        "net_axial_displacement_q99_m": finite_quantile(
            first_passage["net_axial_displacement_m"], 0.99
        ),
        "final_profile_centroid_x_m": centroid,
    }
    for column, (name, probability) in trajectory_columns.items():
        summary[name] = finite_quantile(first_passage[column], probability)

    particles = first_passage.copy()
    particles.insert(0, "candidate_model", model)
    particles.insert(1, "run_id", run_id)
    particles.insert(2, "df_over_dp", float(record["df_over_dp"]))
    particles.insert(3, "gas_velocity_m_s", float(record["gas_velocity_m_s"]))
    return summary, particles


def strict_json_value(value: object) -> object:
    """Convert NumPy and nonfinite values to strict JSON-compatible values."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_json_value(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    return value


def configure_plot_style() -> None:
    """Apply a color-first, print-readable journal plotting style."""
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
            "lines.linewidth": 1.1,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_summary(summary: pd.DataFrame, out_dir: Path) -> None:
    """Plot candidate BTC, RMST, and axial-advance descriptors."""
    configure_plot_style()
    colors = ["#157A8A", "#D55E00", "#6A4C93", "#2A9D6F"]
    markers = ["o", "s", "^", "D"]
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.45))
    for index, (model, group) in enumerate(summary.groupby("candidate_model", sort=False)):
        ordered = group.sort_values("df_over_dp", ascending=False)
        label = [f"{d:.4g}, {u:.3g}" for d, u in zip(ordered.df_over_dp, ordered.gas_velocity_m_s)]
        x = np.arange(len(ordered)) + (index - 0.5) * 0.08
        style = {
            "color": colors[index % len(colors)],
            "marker": markers[index % len(markers)],
            "label": model,
        }
        axes[0].plot(x, 100.0 * ordered["event_fraction"], **style)
        axes[1].plot(x, 1000.0 * ordered["rmst_s"], **style)
        axes[2].plot(x, 1000.0 * ordered["net_axial_displacement_q90_m"], **style)
        for axis in axes:
            axis.set_xticks(np.arange(len(label)))
            axis.set_xticklabels(label, rotation=25, ha="right")
    axes[0].set_ylabel(r"Breakthrough, $\mathit{BTC}$ (%)")
    axes[1].set_ylabel("Restricted mean residence time (ms)")
    axes[2].set_ylabel("90th-percentile axial advance (mm)")
    for tag, axis in zip(("(a)", "(b)", "(c)"), axes):
        axis.text(0.02, 0.98, tag, transform=axis.transAxes, va="top", fontweight="bold")
        axis.set_xlabel(r"$d_f/d_p$, $u_g$ (m/s)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.86))
    fig.tight_layout(w_pad=1.25)
    fig.savefig(out_dir / "candidate_transport_mechanisms.png", dpi=500)
    fig.savefig(out_dir / "candidate_transport_mechanisms.eps")
    plt.close(fig)


def main() -> int:
    """Write candidate-only tables, strict JSON, and a diagnostic figure."""
    args = parse_args()
    if args.time <= 0.0:
        raise ValueError("--time must be positive")
    summaries: list[dict[str, object]] = []
    particles: list[pd.DataFrame] = []
    for candidate in args.candidate:
        model, root = parse_candidate(candidate)
        results = pd.read_csv(root / "rescue_open_transport_results.csv")
        complete = results.loc[results["status"].eq("complete")]
        if complete.empty:
            raise ValueError(f"No complete cases found for candidate {model!r}")
        for record in complete.to_dict(orient="records"):
            summary, particle_rows = summarize_case(model, root, record, args.time)
            summaries.append(summary)
            particles.append(particle_rows)

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_frame = pd.DataFrame(summaries).sort_values(
        ["candidate_model", "df_over_dp", "gas_velocity_m_s"]
    )
    summary_frame.to_csv(out_dir / "candidate_transport_mechanism_summary.csv", index=False)
    pd.concat(particles, ignore_index=True).to_csv(
        out_dir / "candidate_particle_trajectory_metrics.csv", index=False
    )
    payload = {
        "evidence_status": "candidate_only_awaiting_matched_axial_stokes",
        "manuscript_model_difference_claim_allowed": False,
        "comparison_horizon_s": args.time,
        "case_count": len(summary_frame),
        "cases": summary_frame.to_dict(orient="records"),
    }
    (out_dir / "candidate_transport_mechanism_summary.json").write_text(
        json.dumps(strict_json_value(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    plot_summary(summary_frame, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
