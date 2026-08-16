#!/usr/bin/env python3
"""Quantify finite-time entry, return, and penetration-front dynamics."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_open_outlet_transport import read_type2_frame, sorted_dump_paths  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse case directories and physical timing parameters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        required=True,
        help="run_id=case_dir@dt_s; @dt_s may be omitted when --dt is supplied",
    )
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--bed-length", type=float, default=0.045)
    parser.add_argument("--gas-velocity", type=float, default=None)
    parser.add_argument("--gas-viscosity", type=float, default=None)
    parser.add_argument("--particle-density", type=float, default=None)
    parser.add_argument(
        "--entry-window-end",
        action="append",
        type=float,
        default=None,
        help="Intermediate elapsed-time boundary in seconds; may be repeated",
    )
    parser.add_argument(
        "--analysis-end-time",
        type=float,
        default=None,
        help="Ignore saved frames after this elapsed physical time in seconds.",
    )
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def parse_case_spec(value: str) -> tuple[str, Path, float | None]:
    """Return run ID, path, and optional time step from one case argument."""
    if "=" not in value:
        raise ValueError("case must use run_id=case_dir syntax")
    run_id, raw_path = value.split("=", 1)
    case_dt: float | None = None
    if "@" in raw_path:
        raw_path, raw_dt = raw_path.rsplit("@", 1)
        case_dt = float(raw_dt)
        if case_dt <= 0.0:
            raise ValueError("case-specific dt_s must be positive")
    if not run_id.strip() or not raw_path.strip():
        raise ValueError("case run_id and path must both be nonempty")
    return run_id.strip(), Path(raw_path).resolve(), case_dt


def solve_stokes_time_to_plane(
    x0_m: float,
    vx0_m_s: float,
    plane_x_m: float,
    gas_velocity_m_s: float,
    relaxation_time_s: float,
) -> float:
    """Return the contact-free Stokes time from one state to an axial plane.

    The analytical trajectory is
    ``x(t)=x0+ug*t+(vx0-ug)*tau*(1-exp(-t/tau))``. The positive root is
    obtained by bracketing and bisection so the calculation remains stable
    when the initial axial velocity differs strongly from the carrier speed.
    """
    values = np.asarray(
        [x0_m, vx0_m_s, plane_x_m, gas_velocity_m_s, relaxation_time_s],
        dtype=float,
    )
    if not np.isfinite(values).all():
        raise ValueError("Stokes reference inputs must be finite")
    if gas_velocity_m_s <= 0.0 or relaxation_time_s <= 0.0:
        raise ValueError("gas velocity and relaxation time must be positive")
    if x0_m >= plane_x_m:
        return 0.0

    def residual(time_s: float) -> float:
        """Return analytical position minus target-plane position."""
        return (
            x0_m
            - plane_x_m
            + gas_velocity_m_s * time_s
            + (vx0_m_s - gas_velocity_m_s)
            * relaxation_time_s
            * (1.0 - np.exp(-time_s / relaxation_time_s))
        )

    upper = max(
        relaxation_time_s,
        (plane_x_m - x0_m) / gas_velocity_m_s,
        1.0e-12,
    )
    for _ in range(80):
        if residual(upper) >= 0.0:
            break
        upper *= 2.0
    else:
        raise ValueError("failed to bracket contact-free Stokes arrival time")
    lower = 0.0
    for _ in range(100):
        midpoint = 0.5 * (lower + upper)
        if residual(midpoint) >= 0.0:
            upper = midpoint
        else:
            lower = midpoint
    return 0.5 * (lower + upper)


def compute_upstream_stokes_reference(
    case_dir: Path,
    dt_s: float,
    gas_velocity_m_s: float,
    gas_viscosity_pa_s: float,
    particle_density_kg_m3: float,
    bed_inlet_x_m: float = 0.0,
    analysis_end_time_s: float | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Compare observed bed entry with contact-free upstream Stokes motion.

    Each particle starts from its first saved position and velocity. The
    reference predicts when that state would reach the bed inlet without
    particle contacts or walls. A particle that remains upstream even though
    its reference trajectory reaches the inlet within the observed age shows
    additional finite-time delay. A particle whose reference time exceeds its
    observed age does not yet provide evidence of pore-scale entry resistance.
    """
    if min(dt_s, gas_velocity_m_s, gas_viscosity_pa_s, particle_density_kg_m3) <= 0.0:
        raise ValueError("time step, gas properties, and particle density must be positive")
    if analysis_end_time_s is not None and analysis_end_time_s < 0.0:
        raise ValueError("analysis_end_time_s must be nonnegative")
    paths = sorted_dump_paths(case_dir)
    if not paths:
        raise FileNotFoundError(f"no type-2 dumps found in {case_dir}")
    first_step = read_type2_frame(paths[0]).timestep
    first_state: dict[int, tuple[float, float, float, float]] = {}
    final_time: dict[int, float] = {}
    first_entry_time: dict[int, float] = {}
    for path in paths:
        frame = read_type2_frame(path)
        elapsed_s = (frame.timestep - first_step) * dt_s
        if analysis_end_time_s is not None and elapsed_s > analysis_end_time_s + 1.0e-12:
            break
        for index, raw_id in enumerate(frame.ids):
            particle_id = int(raw_id)
            if not np.isfinite(frame.vx[index]):
                raise ValueError(
                    f"axial velocity is required for Stokes entry reference: {path}"
                )
            first_state.setdefault(
                particle_id,
                (
                    float(elapsed_s),
                    float(frame.x[index]),
                    float(frame.vx[index]),
                    float(frame.radii[index]),
                ),
            )
            final_time[particle_id] = float(elapsed_s)
            if frame.x[index] >= bed_inlet_x_m:
                first_entry_time.setdefault(particle_id, float(elapsed_s))

    rows: list[dict[str, object]] = []
    for particle_id, (first_time_s, x0_m, vx0_m_s, radius_m) in first_state.items():
        diameter_m = 2.0 * radius_m
        relaxation_time_s = (
            particle_density_kg_m3 * diameter_m**2 / (18.0 * gas_viscosity_pa_s)
        )
        reference_time_s = solve_stokes_time_to_plane(
            x0_m,
            vx0_m_s,
            bed_inlet_x_m,
            gas_velocity_m_s,
            relaxation_time_s,
        )
        observed_age_s = final_time[particle_id] - first_time_s
        entry_time_s = first_entry_time.get(particle_id)
        actual_entry_age_s = (
            None if entry_time_s is None else entry_time_s - first_time_s
        )
        reference_reachable = reference_time_s <= observed_age_s
        entered = entry_time_s is not None
        rows.append(
            {
                "particle_id": particle_id,
                "first_observed_time_s": first_time_s,
                "first_observed_x_m": x0_m,
                "first_observed_vx_m_s": vx0_m_s,
                "particle_diameter_m": diameter_m,
                "stokes_relaxation_time_s": relaxation_time_s,
                "contact_free_time_to_inlet_s": reference_time_s,
                "final_observed_age_s": observed_age_s,
                "reference_reaches_inlet_by_final": reference_reachable,
                "observed_to_enter": entered,
                "actual_entry_age_s": actual_entry_age_s,
                "actual_to_reference_entry_time_ratio": (
                    None
                    if actual_entry_age_s is None or reference_time_s <= 0.0
                    else actual_entry_age_s / reference_time_s
                ),
                "censored_despite_reference_arrival": (
                    reference_reachable and not entered
                ),
                "reference_time_margin_at_final_s": observed_age_s
                - reference_time_s,
            }
        )
    table = pd.DataFrame(rows).sort_values("particle_id").reset_index(drop=True)
    reachable = table["reference_reaches_inlet_by_final"].to_numpy(dtype=bool)
    entered = table["observed_to_enter"].to_numpy(dtype=bool)
    delayed = table["censored_despite_reference_arrival"].to_numpy(dtype=bool)
    ratios = pd.to_numeric(
        table["actual_to_reference_entry_time_ratio"], errors="coerce"
    ).dropna()
    reachable_count = int(np.sum(reachable))
    summary = {
        "particle_count": len(table),
        "gas_velocity_m_s": gas_velocity_m_s,
        "gas_viscosity_pa_s": gas_viscosity_pa_s,
        "particle_density_kg_m3": particle_density_kg_m3,
        "reference_reaches_inlet_by_final_count": reachable_count,
        "reference_reaches_inlet_by_final_fraction": (
            0.0 if table.empty else reachable_count / len(table)
        ),
        "observed_entry_count": int(np.sum(entered)),
        "observed_entry_among_reference_reachable_count": int(
            np.sum(entered & reachable)
        ),
        "observed_entry_fraction_among_reference_reachable": (
            None if reachable_count == 0 else float(np.sum(entered & reachable)) / reachable_count
        ),
        "censored_despite_reference_arrival_count": int(np.sum(delayed)),
        "censored_despite_reference_arrival_fraction_of_reachable": (
            None if reachable_count == 0 else float(np.sum(delayed)) / reachable_count
        ),
        "median_contact_free_time_to_inlet_s": float(
            table["contact_free_time_to_inlet_s"].median()
        ),
        "median_actual_to_reference_entry_time_ratio": (
            None if ratios.empty else float(ratios.median())
        ),
        "interpretation": (
            "Reference-unreachable particles have not had enough saved physical age "
            "to reach the inlet under contact-free Stokes motion. Censoring after "
            "reference arrival indicates additional delay from collective upstream "
            "motion, boundaries, inlet contacts, or pore geometry; it does not by "
            "itself identify which of these mechanisms dominates."
        ),
    }
    return table, summary


def summarize_entry_dynamics(
    case_dir: Path,
    dt_s: float,
    bed_length_m: float = 0.045,
    analysis_end_time_s: float | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Summarize first bed entry and subsequent axial states over saved frames.

    Entry is defined by the particle centre first reaching ``x >= 0``. A return
    is recorded when an already-entered particle is later observed at ``x < 0``.
    Both quantities are saved-frame observations and can miss excursions that
    occur entirely between dump times.
    """
    if dt_s <= 0.0 or bed_length_m <= 0.0:
        raise ValueError("dt_s and bed_length_m must be positive")
    if analysis_end_time_s is not None and analysis_end_time_s < 0.0:
        raise ValueError("analysis_end_time_s must be nonnegative")
    paths = sorted_dump_paths(case_dir)
    if not paths:
        raise FileNotFoundError(f"no type-2 dumps found in {case_dir}")
    first_step = read_type2_frame(paths[0]).timestep
    seen: set[int] = set()
    entered: set[int] = set()
    returned_upstream: set[int] = set()
    first_observed_time_s: dict[int, float] = {}
    first_entry_time_s: dict[int, float] = {}
    rows: list[dict[str, float | int]] = []
    for path in paths:
        frame = read_type2_frame(path)
        elapsed_s = (frame.timestep - first_step) * dt_s
        if analysis_end_time_s is not None and elapsed_s > analysis_end_time_s + 1.0e-12:
            break
        ids = frame.ids.astype(int)
        for particle_id in ids:
            first_observed_time_s.setdefault(int(particle_id), elapsed_s)
        seen.update(ids.tolist())
        in_bed = (frame.x >= 0.0) & (frame.x < bed_length_m)
        upstream = frame.x < 0.0
        downstream = frame.x >= bed_length_m
        for particle_id in ids[in_bed | downstream]:
            pid = int(particle_id)
            if pid not in entered:
                entered.add(pid)
                first_entry_time_s[pid] = elapsed_s
        returned_upstream.update(int(pid) for pid in ids[upstream] if int(pid) in entered)
        bed_x = frame.x[in_bed]
        supplied = len(seen)
        rows.append(
            {
                "timestep": int(frame.timestep),
                "elapsed_time_s": float(elapsed_s),
                "observed_unique_particles": supplied,
                "current_upstream_count": int(np.sum(upstream)),
                "current_in_bed_count": int(np.sum(in_bed)),
                "current_downstream_count": int(np.sum(downstream)),
                "cumulative_entered_count": len(entered),
                "cumulative_returned_upstream_count": len(returned_upstream),
                "current_in_bed_fraction_of_observed": (
                    0.0 if supplied == 0 else float(np.sum(in_bed)) / supplied
                ),
                "cumulative_entry_fraction_of_observed": (
                    0.0 if supplied == 0 else len(entered) / supplied
                ),
                "in_bed_x50_m": float(np.quantile(bed_x, 0.50)) if len(bed_x) else np.nan,
                "in_bed_x90_m": float(np.quantile(bed_x, 0.90)) if len(bed_x) else np.nan,
                "in_bed_x99_m": float(np.quantile(bed_x, 0.99)) if len(bed_x) else np.nan,
                "in_bed_xmax_m": float(np.max(bed_x)) if len(bed_x) else np.nan,
            }
        )
    table = pd.DataFrame(rows)
    final_seen = len(seen)
    entry_times = np.asarray(list(first_entry_time_s.values()), dtype=float)
    entry_delays = np.asarray(
        [
            first_entry_time_s[particle_id] - first_observed_time_s[particle_id]
            for particle_id in first_entry_time_s
        ],
        dtype=float,
    )
    supplied_time = max(first_observed_time_s.values()) if first_observed_time_s else None
    post_supply_slopes = fit_post_supply_axial_quantile_slopes(table)
    summary = {
        "case_dir": str(case_dir),
        "saved_frames": len(table),
        "final_observed_unique_particles": final_seen,
        "ever_entered_count": len(entered),
        "ever_entered_fraction": 0.0 if final_seen == 0 else len(entered) / final_seen,
        "never_entered_count": final_seen - len(entered),
        "returned_upstream_after_entry_count": len(returned_upstream),
        "returned_upstream_fraction_of_entered": (
            0.0 if not entered else len(returned_upstream) / len(entered)
        ),
        "first_entry_time_median_s": (
            None if len(entry_times) == 0 else float(np.median(entry_times))
        ),
        "first_entry_time_90th_percentile_s": (
            None if len(entry_times) == 0 else float(np.quantile(entry_times, 0.90))
        ),
        "all_particles_first_observed_time_s": supplied_time,
        "particle_age_to_first_entry_median_s": (
            None if len(entry_delays) == 0 else float(np.median(entry_delays))
        ),
        "particle_age_to_first_entry_90th_percentile_s": (
            None if len(entry_delays) == 0 else float(np.quantile(entry_delays, 0.90))
        ),
        "final_current_upstream_count": int(table.iloc[-1]["current_upstream_count"]),
        "final_current_in_bed_count": int(table.iloc[-1]["current_in_bed_count"]),
        "final_in_bed_x50_mm": (
            None
            if pd.isna(table.iloc[-1]["in_bed_x50_m"])
            else 1000.0 * float(table.iloc[-1]["in_bed_x50_m"])
        ),
        "final_in_bed_x90_mm": (
            None
            if pd.isna(table.iloc[-1]["in_bed_x90_m"])
            else 1000.0 * float(table.iloc[-1]["in_bed_x90_m"])
        ),
        "final_in_bed_x99_mm": (
            None
            if pd.isna(table.iloc[-1]["in_bed_x99_m"])
            else 1000.0 * float(table.iloc[-1]["in_bed_x99_m"])
        ),
        "final_in_bed_xmax_mm": (
            None
            if pd.isna(table.iloc[-1]["in_bed_xmax_m"])
            else 1000.0 * float(table.iloc[-1]["in_bed_xmax_m"])
        ),
        "post_supply_axial_quantile_slopes": post_supply_slopes,
        "sampling_scope": (
            "Saved-frame centre crossings only; entry and return excursions between "
            "output frames are not reconstructed."
        ),
    }
    return table, summary


def fit_post_supply_axial_quantile_slopes(
    table: pd.DataFrame,
) -> dict[str, object]:
    """Fit descriptive post-supply slopes of current in-bed axial quantiles.

    The fit begins at the first saved frame containing the full observed batch.
    Each slope describes the finite-window movement of a current in-bed
    population quantile and is not an individual-particle velocity. It should
    not be extrapolated to predict outlet arrival when the quantile population
    changes because of return or breakthrough.
    """
    required = {
        "elapsed_time_s",
        "observed_unique_particles",
        "in_bed_x50_m",
        "in_bed_x90_m",
        "in_bed_x99_m",
        "in_bed_xmax_m",
    }
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"axial-quantile table is missing columns: {sorted(missing)}")
    if table.empty:
        raise ValueError("axial-quantile table must not be empty")
    final_supplied = int(table["observed_unique_particles"].max())
    complete = table[table["observed_unique_particles"] >= final_supplied]
    if complete.empty or final_supplied <= 0:
        return {
            "status": "unavailable_no_complete_supplied_batch",
            "fits": {},
        }
    fits: dict[str, object] = {}
    for quantile, column in {
        "x50": "in_bed_x50_m",
        "x90": "in_bed_x90_m",
        "x99": "in_bed_x99_m",
        "xmax": "in_bed_xmax_m",
    }.items():
        finite = complete[["elapsed_time_s", column]].dropna()
        if len(finite) < 3 or finite["elapsed_time_s"].nunique() < 2:
            fits[quantile] = {"status": "insufficient_saved_frames"}
            continue
        times = finite["elapsed_time_s"].to_numpy(dtype=float)
        positions = finite[column].to_numpy(dtype=float)
        slope, intercept = np.polyfit(times, positions, 1)
        predicted = intercept + slope * times
        residual_sum = float(np.sum((positions - predicted) ** 2))
        total_sum = float(np.sum((positions - np.mean(positions)) ** 2))
        r2 = 1.0 if total_sum == 0.0 and residual_sum == 0.0 else (
            None if total_sum == 0.0 else 1.0 - residual_sum / total_sum
        )
        fits[quantile] = {
            "status": "available",
            "saved_frames": len(finite),
            "slope_m_s": float(slope),
            "intercept_m": float(intercept),
            "fit_r2": None if r2 is None else float(r2),
        }
    return {
        "status": "available",
        "fit_start_time_s": float(complete.iloc[0]["elapsed_time_s"]),
        "fit_end_time_s": float(complete.iloc[-1]["elapsed_time_s"]),
        "fits": fits,
        "interpretation_scope": (
            "Finite-window slopes of current in-bed position quantiles; these are "
            "not individual-particle velocities and are not outlet-arrival predictions."
        ),
    }


def configure_style() -> None:
    """Apply compact colour-first publication plotting defaults."""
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
            "lines.linewidth": 1.1,
            "savefig.bbox": "tight",
        }
    )


def compute_entry_window_rates(
    table: pd.DataFrame,
    intermediate_end_times_s: list[float] | None = None,
) -> pd.DataFrame:
    """Calculate interval first-entry probabilities among not-yet-entered particles.

    The first interval begins when the full supplied batch has first appeared in
    the saved trajectory. Intermediate boundaries are sampled conservatively at
    the last saved frame not later than the requested time. The final saved
    frame closes the last interval.
    """
    required = {
        "elapsed_time_s",
        "observed_unique_particles",
        "cumulative_entered_count",
    }
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"entry-rate table is missing columns: {sorted(missing)}")
    if table.empty:
        raise ValueError("entry-rate table must not be empty")
    ordered = table.sort_values("elapsed_time_s").reset_index(drop=True)
    final_supplied = int(ordered["observed_unique_particles"].max())
    complete = ordered[ordered["observed_unique_particles"] >= final_supplied]
    if complete.empty or final_supplied <= 0:
        raise ValueError("the supplied particle batch was not observed")
    supply_complete_s = float(complete.iloc[0]["elapsed_time_s"])
    final_time_s = float(ordered.iloc[-1]["elapsed_time_s"])
    requested = intermediate_end_times_s or [0.02, 0.04]
    if any(value <= 0.0 for value in requested):
        raise ValueError("entry-window times must be positive")
    boundaries = [supply_complete_s]
    boundaries.extend(
        sorted(
            {
                float(value)
                for value in requested
                if supply_complete_s < float(value) < final_time_s
            }
        )
    )
    boundaries.append(final_time_s)
    times = ordered["elapsed_time_s"].to_numpy(dtype=float)

    def row_not_later_than(value: float) -> pd.Series:
        index = int(np.searchsorted(times, value, side="right") - 1)
        if index < 0:
            raise ValueError("entry-window boundary precedes the first saved frame")
        return ordered.iloc[index]

    rows: list[dict[str, float | int]] = []
    for requested_start, requested_end in zip(boundaries[:-1], boundaries[1:]):
        start = row_not_later_than(requested_start)
        end = row_not_later_than(requested_end)
        start_time = float(start["elapsed_time_s"])
        end_time = float(end["elapsed_time_s"])
        duration = end_time - start_time
        if duration <= 0.0:
            continue
        entered_start = int(start["cumulative_entered_count"])
        entered_end = int(end["cumulative_entered_count"])
        at_risk = final_supplied - entered_start
        newly_entered = entered_end - entered_start
        probability = 0.0 if at_risk == 0 else newly_entered / at_risk
        rows.append(
            {
                "window_start_s": start_time,
                "window_end_s": end_time,
                "window_duration_s": duration,
                "at_risk_count": at_risk,
                "newly_entered_count": newly_entered,
                "conditional_entry_probability": probability,
                "conditional_entry_rate_s-1": probability / duration,
            }
        )
    return pd.DataFrame(rows)


def compare_entry_window_rates(window_rates: pd.DataFrame) -> list[dict[str, object]]:
    """Compare large- and small-particle entry rates over matched time windows."""
    if window_rates["run_id"].nunique() < 2:
        raise ValueError("at least two runs are required for an entry-rate comparison")
    ordered_ids = (
        window_rates[["run_id", "df_over_dp"]]
        .drop_duplicates()
        .sort_values("df_over_dp")
    )
    small_id = str(ordered_ids.iloc[0]["run_id"])
    large_id = str(ordered_ids.iloc[-1]["run_id"])
    small = window_rates[window_rates["run_id"] == small_id]
    large = window_rates[window_rates["run_id"] == large_id]
    merged = small.merge(
        large,
        on=["window_start_s", "window_end_s"],
        suffixes=("_small", "_large"),
        validate="one_to_one",
    )
    comparisons: list[dict[str, object]] = []
    for _, row in merged.iterrows():
        small_rate = float(row["conditional_entry_rate_s-1_small"])
        large_rate = float(row["conditional_entry_rate_s-1_large"])
        comparisons.append(
            {
                "window_start_s": float(row["window_start_s"]),
                "window_end_s": float(row["window_end_s"]),
                "small_entry_rate_s-1": small_rate,
                "large_entry_rate_s-1": large_rate,
                "large_to_small_entry_rate_ratio": (
                    None if small_rate == 0.0 else large_rate / small_rate
                ),
            }
        )
    return comparisons


def compare_size_pair(summaries: dict[str, dict[str, object]]) -> dict[str, object]:
    """Compare the smallest and largest size ratios with explicit loading scope.

    Equal particle count and equal supplied fine-solid volume answer different
    physical questions. The comparison basis is therefore inferred from the
    observed count and ``N_f (d_f/d_p)^3`` rather than requiring equal counts.
    """
    if len(summaries) < 2:
        raise ValueError("at least two entry-dynamics summaries are required")
    ordered = sorted(summaries.items(), key=lambda item: float(item[1]["df_over_dp"]))
    small_id, small = ordered[0]
    large_id, large = ordered[-1]
    small_count = int(small["final_observed_unique_particles"])
    large_count = int(large["final_observed_unique_particles"])
    if small_count <= 0 or large_count <= 0:
        raise ValueError("entry-dynamics comparison requires positive supplied counts")
    small_size = float(small["df_over_dp"])
    large_size = float(large["df_over_dp"])
    small_volume_proxy = small_count * small_size**3
    large_volume_proxy = large_count * large_size**3
    volume_relative_difference = abs(large_volume_proxy - small_volume_proxy) / (
        0.5 * (large_volume_proxy + small_volume_proxy)
    )
    if small_count == large_count:
        comparison_basis = "equal_particle_count"
        scope = (
            "Equal-count comparison in one common bed; particle size also changes "
            "fine-solid volume, Stokes response, and collective inlet interactions."
        )
    elif volume_relative_difference <= 1.0e-12:
        comparison_basis = "equal_supplied_fine_solid_volume"
        scope = (
            "Exact supplied-fine-solid-volume comparison in one common bed; particle "
            "size still changes Stokes response, collision geometry, particle count, "
            "and the number of possible fine-particle interactions."
        )
    else:
        comparison_basis = "unequal_count_and_volume"
        scope = (
            "One-bed comparison with unequal particle counts and supplied fine-solid "
            "volumes; both differences remain part of the interpretation."
        )
    small_entry = float(small["ever_entered_fraction"])
    large_entry = float(large["ever_entered_fraction"])
    if small_entry <= 0.0:
        raise ValueError("small-size entry fraction must be positive")

    def optional_difference(key: str) -> float | None:
        """Return large minus small when both summary values are available."""
        small_value = small.get(key)
        large_value = large.get(key)
        if small_value is None or large_value is None:
            return None
        return float(large_value) - float(small_value)

    return {
        "small_run_id": small_id,
        "large_run_id": large_id,
        "supplied_count": small_count if small_count == large_count else None,
        "small_supplied_count": small_count,
        "large_supplied_count": large_count,
        "small_df_over_dp": small_size,
        "large_df_over_dp": large_size,
        "small_supplied_fine_solid_volume_proxy": small_volume_proxy,
        "large_supplied_fine_solid_volume_proxy": large_volume_proxy,
        "relative_supplied_volume_difference": volume_relative_difference,
        "comparison_basis": comparison_basis,
        "ever_entered_fraction_relative_change": large_entry / small_entry - 1.0,
        "particle_age_to_first_entry_median_difference_s": optional_difference(
            "particle_age_to_first_entry_median_s"
        ),
        "returned_upstream_fraction_of_entered_difference": optional_difference(
            "returned_upstream_fraction_of_entered"
        ),
        "mechanism_interpretation": (
            "Entry fractions are compared using each supplied population as its own "
            "denominator. A lower entry fraction represents failure to enter within "
            "the finite window; post-entry return is reported separately so that it "
            "is not combined with later upstream return."
        ),
        "scope": scope,
    }


def plot_entry_dynamics(
    table: pd.DataFrame,
    window_rates: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot cumulative entry, interval entry rate, and penetration fronts."""
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), constrained_layout=True)
    styles = [
        ("#2F5597", "o"),
        ("#009E73", "s"),
        ("#D55E00", "^"),
        ("#E69F00", "D"),
    ]
    for (run_id, group), (color, marker) in zip(
        table.groupby("run_id", sort=True), styles
    ):
        label = str(group["case_label"].iloc[0])
        elapsed = group["elapsed_time_s"].to_numpy(dtype=float)
        axes[0].plot(
            elapsed,
            group["cumulative_entry_fraction_of_observed"].to_numpy(dtype=float),
            color=color,
            linestyle="-",
            label=label,
        )
        axes[0].plot(
            elapsed,
            group["current_in_bed_fraction_of_observed"].to_numpy(dtype=float),
            color=color,
            linestyle=":",
        )
        rate_group = window_rates[window_rates["run_id"] == run_id]
        rate_midpoint = 0.5 * (
            rate_group["window_start_s"].to_numpy(dtype=float)
            + rate_group["window_end_s"].to_numpy(dtype=float)
        )
        axes[1].plot(
            rate_midpoint,
            rate_group["conditional_entry_rate_s-1"].to_numpy(dtype=float),
            color=color,
            linestyle="-",
            marker=marker,
            markersize=3.2,
            markerfacecolor="white",
            label=label,
        )
        axes[2].plot(
            elapsed,
            1000.0 * group["in_bed_x90_m"].to_numpy(dtype=float),
            color=color,
            linestyle="-",
            marker=marker,
            markevery=max(1, len(elapsed) // 7),
            markersize=3.0,
            markerfacecolor="white",
            label=label,
        )
    axes[0].set_xlabel("Elapsed time (s)")
    axes[0].set_ylabel("Fraction of observed particles")
    axes[0].text(
        0.03,
        0.97,
        "solid: ever entered\ndotted: currently in bed",
        transform=axes[0].transAxes,
        va="top",
        fontsize=6.2,
    )
    axes[1].set_xlabel("Elapsed time (s)")
    axes[1].set_ylabel(r"Conditional first-entry rate (s$^{-1}$)")
    finite_rates = window_rates["conditional_entry_rate_s-1"].to_numpy(dtype=float)
    if len(finite_rates) and np.allclose(finite_rates, 0.0):
        axes[1].text(
            0.5,
            0.52,
            "No particles remained at risk\nafter supply completion",
            transform=axes[1].transAxes,
            ha="center",
            va="center",
            fontsize=6.5,
        )
    axes[2].set_xlabel("Elapsed time (s)")
    axes[2].set_ylabel("In-bed 90th-percentile position (mm)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.055),
        ncol=2,
        fontsize=6.8,
        handlelength=2.8,
    )
    for axis, label in zip(axes, ("(a)", "(b)", "(c)")):
        axis.text(
            -0.16,
            1.03,
            label,
            transform=axis.transAxes,
            fontweight="bold",
            va="bottom",
            clip_on=False,
        )
    for suffix, kwargs in {
        "pdf": {},
        "eps": {"format": "eps"},
        "tiff": {"dpi": 500},
        "png": {"dpi": 500},
    }.items():
        fig.savefig(out_dir / f"entry_dynamics.{suffix}", **kwargs)
    plt.close(fig)
    tiff_path = out_dir / "entry_dynamics.tiff"
    with Image.open(tiff_path) as rendered:
        if rendered.mode == "RGBA":
            white = Image.new("RGB", rendered.size, "white")
            white.paste(rendered, mask=rendered.getchannel("A"))
        else:
            white = rendered.convert("RGB")
        white.save(tiff_path, dpi=(500, 500), compression="tiff_lzw")


def main() -> int:
    """Analyze all requested cases and write combined outputs."""
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tables: list[pd.DataFrame] = []
    window_tables: list[pd.DataFrame] = []
    stokes_reference_tables: list[pd.DataFrame] = []
    summaries: dict[str, object] = {}
    stokes_parameters = (
        args.gas_velocity,
        args.gas_viscosity,
        args.particle_density,
    )
    if any(value is not None for value in stokes_parameters) and not all(
        value is not None for value in stokes_parameters
    ):
        raise ValueError(
            "--gas-velocity, --gas-viscosity, and --particle-density must be supplied together"
        )
    for spec in args.case:
        run_id, case_dir, case_dt = parse_case_spec(spec)
        effective_dt = case_dt if case_dt is not None else args.dt
        if effective_dt is None:
            raise ValueError("each case must specify @dt_s or a common --dt")
        table, summary = summarize_entry_dynamics(
            case_dir, effective_dt, args.bed_length, args.analysis_end_time
        )
        ratio = float(run_id.split("df", 1)[1].split("_", 1)[0].replace("p", "."))
        table.insert(0, "run_id", run_id)
        table.insert(1, "df_over_dp", ratio)
        table.insert(2, "case_label", rf"$d_f/d_p={ratio:.4g}$")
        tables.append(table)
        window_table = compute_entry_window_rates(table, args.entry_window_end)
        window_table.insert(0, "run_id", run_id)
        window_table.insert(1, "df_over_dp", ratio)
        window_tables.append(window_table)
        summaries[run_id] = {
            "df_over_dp": ratio,
            "dt_s": effective_dt,
            **summary,
            "entry_window_rates": window_table.to_dict(orient="records"),
        }
        if all(value is not None for value in stokes_parameters):
            reference_table, reference_summary = compute_upstream_stokes_reference(
                case_dir,
                effective_dt,
                float(args.gas_velocity),
                float(args.gas_viscosity),
                float(args.particle_density),
                analysis_end_time_s=args.analysis_end_time,
            )
            reference_table.insert(0, "run_id", run_id)
            reference_table.insert(1, "df_over_dp", ratio)
            stokes_reference_tables.append(reference_table)
            summaries[run_id]["upstream_stokes_reference"] = reference_summary
    combined = pd.concat(tables, ignore_index=True)
    combined.to_csv(out_dir / "entry_dynamics_time_series.csv", index=False)
    (out_dir / "entry_dynamics_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    if len(summaries) >= 2:
        comparison = compare_size_pair(summaries)
        comparison["status"] = "pair_comparison_available"
    else:
        only_run_id = next(iter(summaries))
        comparison = {
            "status": "single_case_no_pair_comparison",
            "available_run_ids": [only_run_id],
            "reason": (
                "Per-case entry dynamics are complete, but at least two completed "
                "size cases are required for a matched size comparison."
            ),
        }
    if stokes_reference_tables:
        comparison["upstream_stokes_reference"] = {
            run_id: summaries[run_id]["upstream_stokes_reference"]
            for run_id in summaries
        }
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The behavior of DataFrame concatenation with empty or all-NA entries",
                category=FutureWarning,
            )
            combined_reference = pd.concat(
                stokes_reference_tables, ignore_index=True
            )
        combined_reference.to_csv(
            out_dir / "upstream_stokes_reference_particles.csv", index=False
        )
    combined_windows = pd.concat(window_tables, ignore_index=True)
    combined_windows.to_csv(out_dir / "entry_dynamics_window_rates.csv", index=False)
    comparison["matched_window_entry_rates"] = (
        compare_entry_window_rates(combined_windows)
        if len(summaries) >= 2
        else []
    )
    (out_dir / "entry_dynamics_pair_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    plot_entry_dynamics(combined, combined_windows, out_dir)
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
