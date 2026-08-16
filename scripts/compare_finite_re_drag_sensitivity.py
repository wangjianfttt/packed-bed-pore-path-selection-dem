#!/usr/bin/env python3
"""Compare matched Stokes and Schiller-Naumann first passage at 0.04 s."""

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
from compare_vector_stokes_drag_sensitivity import (
    flatten_bootstrap_intervals,
    load_first_passage,
    paired_first_passage_bootstrap,
    paired_particle_id_metrics,
    plot_paired_bootstrap_intervals,
)


def parse_args() -> argparse.Namespace:
    """Parse manifests, analysis roots, observation time, and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--stokes-analysis", required=True)
    parser.add_argument("--finite-re-analysis", required=True)
    parser.add_argument("--time", type=float, default=0.04)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=401)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def event_array(series: pd.Series) -> np.ndarray:
    """Parse a boolean event column robustly after CSV serialization."""
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    normalized = series.astype(str).str.strip().str.lower()
    if not normalized.isin(["true", "false"]).all():
        raise ValueError("crossed_outlet contains non-boolean values")
    return normalized.eq("true").to_numpy(dtype=bool)


def truncate_first_passage(
    frame: pd.DataFrame, horizon_s: float, endpoint: str = "upper"
) -> tuple[np.ndarray, np.ndarray]:
    """Right-censor residence times using one crossing-interval endpoint."""
    if horizon_s <= 0.0:
        raise ValueError("horizon_s must be positive")
    if endpoint not in {"lower", "upper"}:
        raise ValueError("endpoint must be 'lower' or 'upper'")
    first_seen = frame["first_observed_time_s"].to_numpy(dtype=float)
    eligible = first_seen <= horizon_s + 1.0e-12
    frame = frame.loc[eligible].copy()
    first_seen = frame["first_observed_time_s"].to_numpy(dtype=float)
    raw_events = event_array(frame["crossed_outlet"])
    crossing_time = pd.to_numeric(frame["first_crossing_time_s"], errors="coerce").to_numpy(dtype=float)
    events = raw_events & np.isfinite(crossing_time) & (crossing_time <= horizon_s + 1.0e-12)
    if endpoint == "lower":
        endpoint_time = pd.to_numeric(
            frame["first_crossing_interval_lower_time_s"], errors="coerce"
        ).to_numpy(dtype=float)
        if np.any(events & ~np.isfinite(endpoint_time)):
            raise ValueError("Observed crossing is missing its interval lower endpoint")
    else:
        endpoint_time = crossing_time
    end_time = np.where(events, endpoint_time, horizon_s)
    durations = np.maximum(0.0, end_time - first_seen)
    return durations, events


def km_metrics(durations: np.ndarray, events: np.ndarray) -> dict[str, float | int]:
    """Return event fraction, Kaplan-Meier survival, median, and RMST."""
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=bool)
    if len(durations) == 0:
        raise ValueError("No particles are eligible at the comparison horizon.")
    survival = 1.0
    previous = 0.0
    rmst = 0.0
    median = float("nan")
    for time in np.unique(np.sort(durations)):
        rmst += survival * (float(time) - previous)
        at_risk = int(np.sum(durations >= time))
        deaths = int(np.sum(events & np.isclose(durations, time, atol=1.0e-15, rtol=0.0)))
        if at_risk and deaths:
            survival *= 1.0 - deaths / at_risk
            if not np.isfinite(median) and survival <= 0.5:
                median = float(time)
        previous = float(time)
    return {
        "particle_count": len(durations),
        "crossing_events": int(events.sum()),
        "event_fraction": float(events.mean()),
        "km_survival": float(survival),
        "km_median_residence_s": median,
        "rmst_s": float(rmst),
    }


def load_metrics(root: Path, run_id: str, horizon_s: float) -> dict[str, float | int]:
    """Load first passage and compute common-horizon interval-endpoint RMST."""
    path = root / "cases" / run_id / "particle_first_passage.csv"
    frame = pd.read_csv(path)
    upper_durations, upper_events = truncate_first_passage(frame, horizon_s, "upper")
    lower_durations, lower_events = truncate_first_passage(frame, horizon_s, "lower")
    if not np.array_equal(lower_events, upper_events):
        raise ValueError("Crossing-event sets differ between interval endpoints")
    upper = km_metrics(upper_durations, upper_events)
    lower = km_metrics(lower_durations, lower_events)
    return {
        **upper,
        "rmst_s": upper["rmst_s"],
        "rmst_lower_s": lower["rmst_s"],
        "rmst_upper_s": upper["rmst_s"],
    }


def configure_plot_style() -> None:
    """Apply compact color-first Elsevier-compatible styling."""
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
            "lines.linewidth": 1.1,
            "legend.frameon": False,
            "axes.grid": False,
            "savefig.bbox": "tight",
        }
    )


def main() -> int:
    """Build the matched drag-law sensitivity table and figure."""
    args = parse_args()
    manifest = pd.read_csv(Path(args.manifest).resolve())
    stokes_root = Path(args.stokes_analysis).resolve()
    finite_root = Path(args.finite_re_analysis).resolve()
    rows: list[dict[str, object]] = []
    paired_id_rows: list[dict[str, object]] = []
    bootstrap_records: list[dict[str, object]] = []
    for case_index, record in enumerate(manifest.to_dict(orient="records")):
        for model, root, run_id in (
            ("Stokes", stokes_root, str(record["matched_stokes_run_id"])),
            ("Schiller-Naumann", finite_root, str(record["run_id"])),
        ):
            rows.append(
                {
                    **record,
                    "drag_model": model,
                    "comparison_horizon_s": args.time,
                    **load_metrics(root, run_id, args.time),
                }
            )
        reference_first_passage = load_first_passage(
            stokes_root, str(record["matched_stokes_run_id"])
        )
        alternative_first_passage = load_first_passage(
            finite_root, str(record["run_id"])
        )
        bootstrap = paired_first_passage_bootstrap(
            reference_first_passage,
            alternative_first_passage,
            args.time,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed + case_index,
        )
        paired_id_rows.append(
            {
                "df_over_dp": record["df_over_dp"],
                "gas_velocity_m_s": record["gas_velocity_m_s"],
                "predeclared_role": record["predeclared_role"],
                **paired_particle_id_metrics(
                    reference_first_passage,
                    alternative_first_passage,
                    args.time,
                ),
                **flatten_bootstrap_intervals(bootstrap),
            }
        )
        bootstrap_records.append(
            {
                "df_over_dp": record["df_over_dp"],
                "gas_velocity_m_s": record["gas_velocity_m_s"],
                "predeclared_role": record["predeclared_role"],
                **bootstrap,
            }
        )
    table = pd.DataFrame(rows)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "finite_re_drag_sensitivity.csv", index=False)
    pivot = table.pivot(
        index=["df_over_dp", "gas_velocity_m_s", "predeclared_role"],
        columns="drag_model",
        values=[
            "comparison_horizon_s",
            "particle_count",
            "crossing_events",
            "event_fraction",
            "rmst_s",
            "rmst_lower_s",
            "rmst_upper_s",
        ],
    ).reset_index()
    pivot.columns = ["_".join(value).strip("_") if isinstance(value, tuple) else value for value in pivot.columns]
    pivot["delta_event_fraction"] = pivot["event_fraction_Schiller-Naumann"] - pivot["event_fraction_Stokes"]
    pivot["relative_rmst_change"] = (pivot["rmst_s_Schiller-Naumann"] - pivot["rmst_s_Stokes"]) / pivot["rmst_s_Stokes"]
    pivot["relative_rmst_change_lower_endpoint"] = (
        pivot["rmst_lower_s_Schiller-Naumann"] - pivot["rmst_lower_s_Stokes"]
    ) / pivot["rmst_lower_s_Stokes"]
    pivot["relative_rmst_change_upper_endpoint"] = (
        pivot["rmst_upper_s_Schiller-Naumann"] - pivot["rmst_upper_s_Stokes"]
    ) / pivot["rmst_upper_s_Stokes"]
    pivot["max_abs_relative_rmst_change"] = pivot[
        ["relative_rmst_change_lower_endpoint", "relative_rmst_change_upper_endpoint"]
    ].abs().max(axis=1)
    pivot = pivot.merge(
        pd.DataFrame(paired_id_rows),
        on=["df_over_dp", "gas_velocity_m_s", "predeclared_role"],
        validate="one_to_one",
    )
    pivot.to_csv(out_dir / "finite_re_drag_paired_differences.csv", index=False)
    (out_dir / "finite_re_drag_paired_bootstrap.json").write_text(
        json.dumps(bootstrap_records, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.65))
    x = np.arange(len(pivot))
    width = 0.34
    axes[0].bar(x - width / 2, pivot["event_fraction_Stokes"].to_numpy(dtype=float), width, facecolor="#DCE6F1", edgecolor="#2F5597", hatch="//", label="Stokes")
    axes[0].bar(x + width / 2, pivot["event_fraction_Schiller-Naumann"].to_numpy(dtype=float), width, color="#D55E00", edgecolor="#8F3C00", label="Schiller-Naumann")
    axes[0].set_ylabel(r"$\mathit{BTC}$ at 0.04 s")
    axes[1].bar(x - width / 2, pivot["rmst_s_Stokes"].to_numpy(dtype=float), width, facecolor="#DCE6F1", edgecolor="#2F5597", hatch="//")
    axes[1].bar(x + width / 2, pivot["rmst_s_Schiller-Naumann"].to_numpy(dtype=float), width, color="#D55E00", edgecolor="#8F3C00")
    axes[1].set_ylabel("Restricted mean residence time (s)")
    labels = [f"{ratio:g}, {velocity:g}" for ratio, velocity in zip(pivot["df_over_dp"], pivot["gas_velocity_m_s"])]
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.set_xlabel(r"$(d_f/d_p,\ u_g\ [\mathrm{m\,s^{-1}}])$")
    for label, axis in zip(("(a)", "(b)"), axes):
        axis.text(
            0.0, 1.02, label, transform=axis.transAxes, ha="left", va="bottom",
            fontweight="bold", clip_on=False,
        )
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "finite_re_drag_sensitivity.pdf")
    fig.savefig(out_dir / "finite_re_drag_sensitivity.eps", format="eps")
    fig.savefig(out_dir / "finite_re_drag_sensitivity.tiff", dpi=500)
    fig.savefig(out_dir / "finite_re_drag_sensitivity.png", dpi=500)
    plt.close(fig)
    plot_paired_bootstrap_intervals(
        pivot,
        out_dir,
        "finite_re_drag_paired_uncertainty",
    )
    print(pivot.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
