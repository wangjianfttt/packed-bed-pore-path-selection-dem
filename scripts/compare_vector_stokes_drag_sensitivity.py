#!/usr/bin/env python3
"""Compare matched axial-only and full-vector Stokes first passage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    """Parse manifests, analysis roots, horizon, and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--axial-analysis", required=True)
    parser.add_argument("--vector-analysis", required=True)
    parser.add_argument("--time", type=float, default=0.04)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=401)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def event_array(series: pd.Series) -> np.ndarray:
    """Parse a serialized boolean event column robustly."""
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
    crossing_time = pd.to_numeric(
        frame["first_crossing_time_s"], errors="coerce"
    ).to_numpy(dtype=float)
    events = raw_events & np.isfinite(crossing_time) & (
        crossing_time <= horizon_s + 1.0e-12
    )
    if endpoint == "lower":
        endpoint_time = pd.to_numeric(
            frame["first_crossing_interval_lower_time_s"], errors="coerce"
        ).to_numpy(dtype=float)
        if np.any(events & ~np.isfinite(endpoint_time)):
            raise ValueError("Observed crossing is missing its interval lower endpoint")
    else:
        endpoint_time = crossing_time
    end_time = np.where(events, endpoint_time, horizon_s)
    return np.maximum(0.0, end_time - first_seen), events


def km_metrics(durations: np.ndarray, events: np.ndarray) -> dict[str, float | int]:
    """Return event fraction and restricted mean residence time."""
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=bool)
    if len(durations) == 0:
        raise ValueError("No particles are eligible at the comparison horizon.")
    survival = 1.0
    previous = 0.0
    rmst = 0.0
    for time in np.unique(np.sort(durations)):
        rmst += survival * (float(time) - previous)
        at_risk = int(np.sum(durations >= time))
        deaths = int(
            np.sum(events & np.isclose(durations, time, atol=1.0e-15, rtol=0.0))
        )
        if at_risk and deaths:
            survival *= 1.0 - deaths / at_risk
        previous = float(time)
    return {
        "particle_count": len(durations),
        "crossing_events": int(events.sum()),
        "event_fraction": float(events.mean()),
        "km_survival": float(survival),
        "rmst_s": float(rmst),
    }


def load_metrics(root: Path, run_id: str, horizon_s: float) -> dict[str, float | int]:
    """Load first passage and compute common-horizon interval-endpoint RMST."""
    frame = pd.read_csv(root / "cases" / run_id / "particle_first_passage.csv")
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


def load_first_passage(root: Path, run_id: str) -> pd.DataFrame:
    """Load one particle-ID first-passage table and reject duplicate IDs."""
    frame = pd.read_csv(root / "cases" / run_id / "particle_first_passage.csv")
    required = {
        "particle_id",
        "first_observed_time_s",
        "crossed_outlet",
        "first_crossing_time_s",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"First-passage table lacks columns: {sorted(missing)}")
    if frame["particle_id"].duplicated().any():
        raise ValueError("First-passage table contains duplicate particle IDs")
    return frame


def matched_eligible_particle_ids(
    reference: pd.DataFrame,
    alternative: pd.DataFrame,
    horizon_s: float,
) -> tuple[np.ndarray, str]:
    """Return exactly matched eligible IDs and their reproducible SHA-256.

    A paired model-form comparison is valid only when both trajectories contain
    the same unique particle IDs by the common observation horizon. Equal row
    counts or a non-empty intersection are insufficient for particle pairing.
    """
    if horizon_s <= 0.0:
        raise ValueError("horizon_s must be positive")

    def eligible_ids(frame: pd.DataFrame, label: str) -> np.ndarray:
        required = {"particle_id", "first_observed_time_s"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} first-passage table lacks columns: {sorted(missing)}")
        if frame["particle_id"].duplicated().any():
            raise ValueError(f"{label} first-passage table contains duplicate particle IDs")
        first_seen = pd.to_numeric(
            frame["first_observed_time_s"], errors="coerce"
        ).to_numpy(dtype=float)
        if not np.isfinite(first_seen).all():
            raise ValueError(f"{label} first-passage table contains invalid first-observed times")
        eligible = first_seen <= horizon_s + 1.0e-12
        return np.sort(frame.loc[eligible, "particle_id"].to_numpy(dtype=np.int64))

    reference_ids = eligible_ids(reference, "Reference")
    alternative_ids = eligible_ids(alternative, "Alternative")
    if not len(reference_ids):
        raise ValueError("No particle IDs are eligible at the comparison horizon")
    if not np.array_equal(reference_ids, alternative_ids):
        reference_only = np.setdiff1d(reference_ids, alternative_ids)
        alternative_only = np.setdiff1d(alternative_ids, reference_ids)
        raise ValueError(
            "Eligible particle ID sets differ at the comparison horizon: "
            f"reference_only={reference_only[:10].tolist()}, "
            f"alternative_only={alternative_only[:10].tolist()}"
        )
    digest = hashlib.sha256(reference_ids.astype("<i8", copy=False).tobytes()).hexdigest()
    return reference_ids, digest


def paired_particle_id_metrics(
    reference: pd.DataFrame,
    alternative: pd.DataFrame,
    horizon_s: float,
) -> dict[str, float | int]:
    """Compare crossed-particle identities and first-passage times by particle ID."""
    paired_ids_array, particle_id_sha256 = matched_eligible_particle_ids(
        reference, alternative, horizon_s
    )

    def crossing_map(frame: pd.DataFrame) -> tuple[set[int], dict[int, float]]:
        eligible = frame["first_observed_time_s"].to_numpy(dtype=float) <= horizon_s + 1e-12
        subset = frame.loc[eligible]
        ids = subset["particle_id"].to_numpy(dtype=int)
        crossed = event_array(subset["crossed_outlet"])
        times = pd.to_numeric(subset["first_crossing_time_s"], errors="coerce").to_numpy(dtype=float)
        events = crossed & np.isfinite(times) & (times <= horizon_s + 1e-12)
        return set(ids), {int(pid): float(time) for pid, time in zip(ids[events], times[events])}

    eligible_reference, events_reference = crossing_map(reference)
    eligible_alternative, events_alternative = crossing_map(alternative)
    paired_ids = set(paired_ids_array.tolist())
    reference_ids = set(events_reference) & paired_ids
    alternative_ids = set(events_alternative) & paired_ids
    common = reference_ids & alternative_ids
    union = reference_ids | alternative_ids
    differences = np.asarray(
        [events_alternative[pid] - events_reference[pid] for pid in sorted(common)],
        dtype=float,
    )
    return {
        "paired_particle_count": len(paired_ids),
        "particle_id_sets_identical": True,
        "reference_particle_id_sha256": particle_id_sha256,
        "alternative_particle_id_sha256": particle_id_sha256,
        "crossing_id_union_count": len(union),
        "common_crossing_id_count": len(common),
        "reference_only_crossing_id_count": len(reference_ids - alternative_ids),
        "alternative_only_crossing_id_count": len(alternative_ids - reference_ids),
        "crossing_id_jaccard": float("nan") if not union else len(common) / len(union),
        "common_crossing_time_signed_median_difference_s": (
            float("nan") if not len(differences) else float(np.median(differences))
        ),
        "common_crossing_time_median_absolute_difference_s": (
            float("nan") if not len(differences) else float(np.median(np.abs(differences)))
        ),
        "common_crossing_time_q90_absolute_difference_s": (
            float("nan") if not len(differences) else float(np.quantile(np.abs(differences), 0.90))
        ),
    }


def paired_first_passage_bootstrap(
    reference: pd.DataFrame,
    alternative: pd.DataFrame,
    horizon_s: float,
    n_resamples: int = 2000,
    seed: int = 401,
) -> dict[str, object]:
    """Bootstrap paired-ID transport differences at one censoring horizon.

    Particle IDs are sampled as matched units, preserving each particle's
    reference and alternative event states. The intervals quantify finite-
    particle variation within one matched case pair, not variation among
    independently prepared packed beds.
    """
    if horizon_s <= 0.0:
        raise ValueError("horizon_s must be positive")
    if n_resamples < 100:
        raise ValueError("At least 100 bootstrap resamples are required")

    def states(frame: pd.DataFrame) -> dict[int, tuple[float, bool, float]]:
        required = {
            "particle_id",
            "first_observed_time_s",
            "crossed_outlet",
            "first_crossing_time_s",
        }
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"First-passage table lacks columns: {sorted(missing)}")
        if frame["particle_id"].duplicated().any():
            raise ValueError("First-passage table contains duplicate particle IDs")
        first_seen = frame["first_observed_time_s"].to_numpy(dtype=float)
        eligible = first_seen <= horizon_s + 1.0e-12
        subset = frame.loc[eligible]
        first_seen = subset["first_observed_time_s"].to_numpy(dtype=float)
        crossed = event_array(subset["crossed_outlet"])
        crossing_time = pd.to_numeric(
            subset["first_crossing_time_s"], errors="coerce"
        ).to_numpy(dtype=float)
        events = crossed & np.isfinite(crossing_time) & (
            crossing_time <= horizon_s + 1.0e-12
        )
        end_time = np.where(events, crossing_time, horizon_s)
        durations = np.maximum(0.0, end_time - first_seen)
        return {
            int(pid): (float(duration), bool(event), float(time))
            for pid, duration, event, time in zip(
                subset["particle_id"].to_numpy(dtype=int),
                durations,
                events,
                crossing_time,
            )
        }

    paired_ids, particle_id_sha256 = matched_eligible_particle_ids(
        reference, alternative, horizon_s
    )
    reference_states = states(reference)
    alternative_states = states(alternative)

    reference_duration = np.asarray(
        [reference_states[int(pid)][0] for pid in paired_ids], dtype=float
    )
    reference_event = np.asarray(
        [reference_states[int(pid)][1] for pid in paired_ids], dtype=bool
    )
    reference_time = np.asarray(
        [reference_states[int(pid)][2] for pid in paired_ids], dtype=float
    )
    alternative_duration = np.asarray(
        [alternative_states[int(pid)][0] for pid in paired_ids], dtype=float
    )
    alternative_event = np.asarray(
        [alternative_states[int(pid)][1] for pid in paired_ids], dtype=bool
    )
    alternative_time = np.asarray(
        [alternative_states[int(pid)][2] for pid in paired_ids], dtype=float
    )

    def statistics(index: np.ndarray) -> tuple[float, float, float, float]:
        ref_event = reference_event[index]
        alt_event = alternative_event[index]
        delta_event = float(np.mean(alt_event) - np.mean(ref_event))
        union = ref_event | alt_event
        jaccard = float(np.mean(ref_event & alt_event) / np.mean(union)) if union.any() else float("nan")
        ref_rmst = float(km_metrics(reference_duration[index], ref_event)["rmst_s"])
        alt_rmst = float(km_metrics(alternative_duration[index], alt_event)["rmst_s"])
        relative_rmst = (
            float((alt_rmst - ref_rmst) / ref_rmst)
            if ref_rmst > 0.0
            else float("nan")
        )
        shared = ref_event & alt_event
        time_difference = (
            float(np.median(alternative_time[index][shared] - reference_time[index][shared]))
            if shared.any()
            else float("nan")
        )
        return delta_event, relative_rmst, jaccard, time_difference

    def interval(values: list[float], observed: float) -> dict[str, float | None]:
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        return {
            "observed": observed if np.isfinite(observed) else None,
            "median": float(np.median(finite)) if len(finite) else None,
            "ci95_lower": float(np.quantile(finite, 0.025)) if len(finite) else None,
            "ci95_upper": float(np.quantile(finite, 0.975)) if len(finite) else None,
            "finite_resamples": int(len(finite)),
        }

    observed = statistics(np.arange(len(paired_ids)))
    rng = np.random.default_rng(seed)
    sampled: list[tuple[float, float, float, float]] = []
    for _ in range(n_resamples):
        sampled.append(statistics(rng.integers(0, len(paired_ids), len(paired_ids))))
    columns = list(zip(*sampled))
    return {
        "resamples": n_resamples,
        "seed": seed,
        "paired_particle_count": int(len(paired_ids)),
        "particle_id_sets_identical": True,
        "reference_particle_id_sha256": particle_id_sha256,
        "alternative_particle_id_sha256": particle_id_sha256,
        "alternative_minus_reference_event_fraction": interval(list(columns[0]), observed[0]),
        "alternative_vs_reference_relative_rmst_change": interval(list(columns[1]), observed[1]),
        "crossing_id_jaccard": interval(list(columns[2]), observed[2]),
        "common_crossing_time_signed_median_difference_s": interval(
            list(columns[3]), observed[3]
        ),
        "interpretation_scope": (
            "Paired finite-particle uncertainty within one matched case pair; "
            "not uncertainty among independently prepared packed beds."
        ),
    }


def flatten_bootstrap_intervals(result: dict[str, object]) -> dict[str, object]:
    """Flatten paired-bootstrap intervals for one row-oriented CSV table."""
    flat: dict[str, object] = {
        "bootstrap_resamples": result["resamples"],
        "bootstrap_seed": result["seed"],
        "bootstrap_paired_particle_count": result["paired_particle_count"],
    }
    for metric in (
        "alternative_minus_reference_event_fraction",
        "alternative_vs_reference_relative_rmst_change",
        "crossing_id_jaccard",
        "common_crossing_time_signed_median_difference_s",
    ):
        values = result[metric]
        assert isinstance(values, dict)
        for statistic in ("observed", "median", "ci95_lower", "ci95_upper", "finite_resamples"):
            flat[f"bootstrap_{metric}_{statistic}"] = values[statistic]
    return flat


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


def plot_paired_bootstrap_intervals(
    table: pd.DataFrame,
    out_dir: Path,
    stem: str,
) -> None:
    """Plot estimates with descriptive paired-ID 2.5--97.5% bands."""
    configure_plot_style()
    metrics = (
        (
            "alternative_minus_reference_event_fraction",
            r"$\Delta\mathit{BTC}$ (alternative $-$ reference)",
            1.0,
        ),
        (
            "alternative_vs_reference_relative_rmst_change",
            "Relative RMST change (%)",
            100.0,
        ),
        (
            "crossing_id_jaccard",
            "Crossed-particle Jaccard overlap",
            1.0,
        ),
    )
    colors = ("#2F5597", "#009E73", "#D55E00", "#E69F00", "#56B4E9")
    markers = ("o", "s", "^", "D", "P")
    x = np.arange(len(table), dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65))
    for panel_index, (metric, ylabel, scale) in enumerate(metrics):
        axis = axes[panel_index]
        observed = pd.to_numeric(
            table[f"bootstrap_{metric}_observed"], errors="coerce"
        ).to_numpy(dtype=float) * scale
        lower = pd.to_numeric(
            table[f"bootstrap_{metric}_ci95_lower"], errors="coerce"
        ).to_numpy(dtype=float) * scale
        upper = pd.to_numeric(
            table[f"bootstrap_{metric}_ci95_upper"], errors="coerce"
        ).to_numpy(dtype=float) * scale
        for index, position in enumerate(x):
            if not np.isfinite(observed[index]):
                continue
            interval_available = np.isfinite(lower[index]) and np.isfinite(upper[index])
            yerr = (
                np.asarray(
                    [
                        [max(0.0, observed[index] - lower[index])],
                        [max(0.0, upper[index] - observed[index])],
                    ]
                )
                if interval_available
                else None
            )
            axis.errorbar(
                position,
                observed[index],
                yerr=yerr,
                fmt=markers[index % len(markers)],
                markersize=5.2,
                color=colors[index % len(colors)],
                markerfacecolor=colors[index % len(colors)],
                markeredgecolor="white",
                markeredgewidth=0.6,
                elinewidth=1.1,
                capsize=2.5,
                capthick=0.9,
                zorder=3,
            )
        if panel_index < 2:
            axis.axhline(0.0, color="#777777", linestyle="--", linewidth=0.8, zorder=1)
        else:
            axis.set_ylim(0.0, 1.05)
        axis.set_ylabel(ylabel)
        axis.text(
            0.0,
            1.02,
            f"({chr(ord('a') + panel_index)})",
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            clip_on=False,
        )
    labels = [
        f"{ratio:g}\n{velocity:g}"
        for ratio, velocity in zip(table["df_over_dp"], table["gas_velocity_m_s"])
    ]
    for axis in axes:
        axis.set_xticks(x, labels)
        axis.set_xlabel(r"$d_f/d_p$; $u_g$ ($\mathrm{m\,s^{-1}}$)")
    fig.tight_layout(w_pad=1.2)
    base = out_dir / stem
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".eps"), format="eps")
    fig.savefig(base.with_suffix(".tiff"), dpi=500)
    fig.savefig(base.with_suffix(".png"), dpi=500)
    plt.close(fig)


def main() -> int:
    """Build paired full-vector Stokes sensitivity tables and figures."""
    args = parse_args()
    manifest = pd.read_csv(Path(args.manifest).resolve())
    axial_root = Path(args.axial_analysis).resolve()
    vector_root = Path(args.vector_analysis).resolve()
    rows: list[dict[str, object]] = []
    paired_id_rows: list[dict[str, object]] = []
    bootstrap_records: list[dict[str, object]] = []
    for case_index, record in enumerate(manifest.to_dict(orient="records")):
        for model, root, run_id in (
            ("Axial component", axial_root, str(record["matched_axial_stokes_run_id"])),
            ("Full vector", vector_root, str(record["run_id"])),
        ):
            rows.append(
                {
                    **record,
                    "force_components": model,
                    "comparison_horizon_s": args.time,
                    **load_metrics(root, run_id, args.time),
                }
            )
        reference_first_passage = load_first_passage(
            axial_root,
            str(record["matched_axial_stokes_run_id"]),
        )
        alternative_first_passage = load_first_passage(
            vector_root, str(record["run_id"])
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
    table.to_csv(out_dir / "vector_stokes_drag_sensitivity.csv", index=False)
    pivot = table.pivot(
        index=["df_over_dp", "gas_velocity_m_s", "predeclared_role"],
        columns="force_components",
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
    pivot.columns = [
        "_".join(value).strip("_") if isinstance(value, tuple) else value
        for value in pivot.columns
    ]
    pivot["delta_event_fraction"] = (
        pivot["event_fraction_Full vector"] - pivot["event_fraction_Axial component"]
    )
    pivot["relative_rmst_change"] = (
        pivot["rmst_s_Full vector"] - pivot["rmst_s_Axial component"]
    ) / pivot["rmst_s_Axial component"]
    pivot["relative_rmst_change_lower_endpoint"] = (
        pivot["rmst_lower_s_Full vector"] - pivot["rmst_lower_s_Axial component"]
    ) / pivot["rmst_lower_s_Axial component"]
    pivot["relative_rmst_change_upper_endpoint"] = (
        pivot["rmst_upper_s_Full vector"] - pivot["rmst_upper_s_Axial component"]
    ) / pivot["rmst_upper_s_Axial component"]
    pivot["max_abs_relative_rmst_change"] = pivot[
        ["relative_rmst_change_lower_endpoint", "relative_rmst_change_upper_endpoint"]
    ].abs().max(axis=1)
    pivot = pivot.merge(
        pd.DataFrame(paired_id_rows),
        on=["df_over_dp", "gas_velocity_m_s", "predeclared_role"],
        validate="one_to_one",
    )
    pivot.to_csv(out_dir / "vector_stokes_drag_paired_differences.csv", index=False)
    (out_dir / "vector_stokes_drag_paired_bootstrap.json").write_text(
        json.dumps(bootstrap_records, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.65))
    x = np.arange(len(pivot))
    width = 0.34
    axes[0].bar(
        x - width / 2,
        pivot["event_fraction_Axial component"].to_numpy(dtype=float),
        width,
        facecolor="#DCE6F1",
        edgecolor="#2F5597",
        hatch="//",
        label="Axial component",
    )
    axes[0].bar(
        x + width / 2,
        pivot["event_fraction_Full vector"].to_numpy(dtype=float),
        width,
        color="#009E73",
        edgecolor="#006B4F",
        label="Full vector",
    )
    axes[0].set_ylabel(r"$\mathit{BTC}$ at 0.04 s")
    axes[1].bar(
        x - width / 2,
        pivot["rmst_s_Axial component"].to_numpy(dtype=float),
        width,
        facecolor="#DCE6F1",
        edgecolor="#2F5597",
        hatch="//",
    )
    axes[1].bar(
        x + width / 2,
        pivot["rmst_s_Full vector"].to_numpy(dtype=float),
        width,
        color="#009E73",
        edgecolor="#006B4F",
    )
    axes[1].set_ylabel("Restricted mean residence time (s)")
    labels = [
        f"{ratio:g}, {velocity:g}"
        for ratio, velocity in zip(pivot["df_over_dp"], pivot["gas_velocity_m_s"])
    ]
    for axis in axes:
        axis.set_xticks(x, labels)
        axis.set_xlabel(r"$(d_f/d_p,\ u_g\ [\mathrm{m\,s^{-1}}])$")
    for label, axis in zip(("(a)", "(b)"), axes):
        axis.text(
            0.0, 1.02, label, transform=axis.transAxes, ha="left", va="bottom",
            fontweight="bold", clip_on=False,
        )
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "vector_stokes_drag_sensitivity.pdf")
    fig.savefig(out_dir / "vector_stokes_drag_sensitivity.eps", format="eps")
    fig.savefig(out_dir / "vector_stokes_drag_sensitivity.tiff", dpi=500)
    fig.savefig(out_dir / "vector_stokes_drag_sensitivity.png", dpi=500)
    plt.close(fig)
    plot_paired_bootstrap_intervals(
        pivot,
        out_dir,
        "vector_stokes_drag_paired_uncertainty",
    )
    print(pivot.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
