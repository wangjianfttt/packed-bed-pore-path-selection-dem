#!/usr/bin/env python3
"""Quantify sequential loss from static route access to finite bed penetration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


REQUIRED_TRAJECTORY_COLUMNS = {
    "run_id",
    "df_over_dp",
    "particle_id",
    "entered_bed",
    "maximum_x_m",
    "final_state",
    "crossed_outlet",
}
REQUIRED_ROUTE_COLUMNS = {
    "run_id",
    "particle_id",
    "nearest_route_nominally_passable",
}


def finite_or_none(value: object) -> float | None:
    """Return a finite float or ``None`` for an undefined numerical result."""
    if value is None:
        return None
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def wilson_interval(successes: int, total: int, z_value: float = 1.959963984540054) -> tuple[float, float]:
    """Return a Wilson finite-count interval for one observed proportion."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError("Wilson counts must satisfy 0 <= successes <= total")
    if total == 0:
        return float("nan"), float("nan")
    proportion = successes / total
    denominator = 1.0 + z_value**2 / total
    center = (proportion + z_value**2 / (2.0 * total)) / denominator
    half_width = (
        z_value
        * np.sqrt(proportion * (1.0 - proportion) / total + z_value**2 / (4.0 * total**2))
        / denominator
    )
    return center - half_width, center + half_width


def parse_args() -> argparse.Namespace:
    """Parse trajectory, static-route, threshold, and output arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", required=True)
    parser.add_argument("--routes", required=True)
    parser.add_argument(
        "--depth-over-dp",
        nargs="+",
        type=float,
        default=[0.25, 0.5, 1.0, 2.0],
    )
    parser.add_argument("--dp", type=float, default=1.0e-3)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def merge_particle_histories(
    trajectories: pd.DataFrame,
    routes: pd.DataFrame,
) -> pd.DataFrame:
    """Join dynamic trajectory outcomes to each particle's static route state."""
    missing_trajectory = REQUIRED_TRAJECTORY_COLUMNS.difference(trajectories.columns)
    missing_route = REQUIRED_ROUTE_COLUMNS.difference(routes.columns)
    if missing_trajectory:
        raise ValueError(f"trajectory table lacks columns: {sorted(missing_trajectory)}")
    if missing_route:
        raise ValueError(f"route table lacks columns: {sorted(missing_route)}")
    if trajectories.duplicated(["run_id", "particle_id"]).any():
        raise ValueError("trajectory table contains duplicate particle identities")
    if routes.duplicated(["run_id", "particle_id"]).any():
        raise ValueError("route table contains duplicate particle identities")
    merged = trajectories.merge(
        routes[["run_id", "particle_id", "nearest_route_nominally_passable"]],
        on=["run_id", "particle_id"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(trajectories) or len(merged) != len(routes):
        raise ValueError("trajectory and route tables do not contain identical particles")
    return merged


def compute_stagewise_penetration(
    particles: pd.DataFrame,
    depth_over_dp: list[float],
    dp_m: float,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Return stage fractions and a bounded serial-selection interpretation.

    Fractions use all supplied particles in each run as the denominator. A
    depth stage records whether the maximum saved centre coordinate reached the
    requested distance beyond the physical bed inlet. It is not a pore-scale
    continuous-trajectory reconstruction.
    """
    if dp_m <= 0.0:
        raise ValueError("dp_m must be positive")
    depths = sorted(set(float(value) for value in depth_over_dp))
    if not depths or any(value <= 0.0 for value in depths):
        raise ValueError("positive penetration depths are required")
    rows: list[dict[str, object]] = []
    summaries: dict[str, object] = {}
    for run_id, group in particles.groupby("run_id", sort=True):
        ratios = group["df_over_dp"].drop_duplicates().to_numpy(dtype=float)
        if len(ratios) != 1:
            raise ValueError(f"{run_id} does not have one df_over_dp value")
        n = len(group)
        if n == 0:
            raise ValueError(f"{run_id} has no particles")
        stages = [
            ("static route nominally passable", group["nearest_route_nominally_passable"].astype(bool)),
            ("entered packed section", group["entered_bed"].astype(bool)),
        ]
        for depth in depths:
            stages.append(
                (
                    f"maximum depth >= {depth:g} dp",
                    pd.to_numeric(group["maximum_x_m"], errors="coerce") >= depth * dp_m,
                )
            )
        stages.extend(
            [
                ("inside bed at terminal frame", group["final_state"].eq("in_bed")),
                ("crossed physical outlet", group["crossed_outlet"].astype(bool)),
            ]
        )
        run_rows = []
        for order, (stage, mask) in enumerate(stages):
            count = int(mask.sum())
            row = {
                "run_id": str(run_id),
                "df_over_dp": float(ratios[0]),
                "stage_order": order,
                "stage": stage,
                "particle_count": count,
                "fraction_of_supplied": count / n,
                "supplied_count": n,
            }
            rows.append(row)
            run_rows.append(row)
        summaries[str(run_id)] = {
            "df_over_dp": float(ratios[0]),
            "supplied_count": n,
            "stages": run_rows,
        }
    frame = pd.DataFrame(rows)
    ordered = sorted(summaries, key=lambda key: summaries[key]["df_over_dp"])
    if len(ordered) == 2:
        small, large = ordered
        small_frame = frame[frame["run_id"].eq(small)].set_index("stage")
        large_frame = frame[frame["run_id"].eq(large)].set_index("stage")
        ratios = {}
        for stage in small_frame.index.intersection(large_frame.index):
            denominator = float(small_frame.loc[stage, "fraction_of_supplied"])
            numerator = float(large_frame.loc[stage, "fraction_of_supplied"])
            ratios[stage] = None if denominator == 0.0 else numerator / denominator
        small_count = int(summaries[small]["supplied_count"])
        large_count = int(summaries[large]["supplied_count"])
        small_size = float(summaries[small]["df_over_dp"])
        large_size = float(summaries[large]["df_over_dp"])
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
                "size still changes Stokes response, collision geometry, and particle count."
            )
        else:
            comparison_basis = "unequal_count_and_volume"
            scope = (
                "One-bed comparison with unequal particle counts and supplied fine-solid "
                "volumes; both differences remain part of the interpretation."
            )
        summaries["pair_comparison"] = {
            "smaller_run_id": small,
            "larger_run_id": large,
            "larger_to_smaller_stage_fraction_ratio": ratios,
            "comparison_basis": comparison_basis,
            "smaller_supplied_fine_solid_volume_proxy": small_volume_proxy,
            "larger_supplied_fine_solid_volume_proxy": large_volume_proxy,
            "relative_supplied_volume_difference": volume_relative_difference,
            "interpretation": (
                "The size contrast amplifies sequentially from static route availability "
                "to realized entry and finite penetration depth."
            ),
            "scope": scope,
        }
    summaries["sampling_scope"] = (
        "Maximum depth and entry are based on saved particle-centre frames; "
        "between-frame excursions are not reconstructed."
    )
    return frame, summaries


def compute_conditional_transitions(
    particles: pd.DataFrame,
    depth_over_dp: list[float],
    dp_m: float,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Quantify loss conditional on reaching each preceding transport stage.

    The intervals describe finite particle counts within one DEM realization;
    they are not confidence intervals over independently prepared beds.
    """
    if dp_m <= 0.0:
        raise ValueError("dp_m must be positive")
    depths = sorted(set(float(value) for value in depth_over_dp))
    if not depths or any(value <= 0.0 for value in depths):
        raise ValueError("positive penetration depths are required")
    rows: list[dict[str, object]] = []
    for run_id, group in particles.groupby("run_id", sort=True):
        size_values = group["df_over_dp"].drop_duplicates().to_numpy(dtype=float)
        if len(size_values) != 1:
            raise ValueError(f"{run_id} does not have one df_over_dp value")
        passable = group["nearest_route_nominally_passable"].astype(bool)
        entered = group["entered_bed"].astype(bool)
        depth_masks = [
            pd.to_numeric(group["maximum_x_m"], errors="coerce") >= depth * dp_m
            for depth in depths
        ]
        transitions: list[tuple[str, pd.Series, pd.Series, bool]] = [
            ("passable static route -> entry", passable, entered, True),
            ("non-passable static route -> entry", ~passable, entered, False),
            (f"entry -> {depths[0]:g} dp", entered, depth_masks[0], True),
        ]
        transitions.extend(
            (
                f"{previous:g} dp -> {current:g} dp",
                depth_masks[index - 1],
                depth_masks[index],
                True,
            )
            for index, (previous, current) in enumerate(zip(depths[:-1], depths[1:]), start=1)
        )
        for order, (label, source, target, serial_stage) in enumerate(transitions):
            source_count = int(source.sum())
            success_count = int((source & target).sum())
            low, high = wilson_interval(success_count, source_count)
            rows.append(
                {
                    "run_id": str(run_id),
                    "df_over_dp": float(size_values[0]),
                    "transition_order": order,
                    "transition": label,
                    "serial_stage": serial_stage,
                    "source_count": source_count,
                    "success_count": success_count,
                    "conditional_probability": (
                        float("nan") if source_count == 0 else success_count / source_count
                    ),
                    "wilson_lower": low,
                    "wilson_upper": high,
                }
            )
    frame = pd.DataFrame(rows)
    summary: dict[str, object] = {
        "interval_scope": (
            "Wilson intervals describe finite particles in one DEM realization, "
            "not independent packed-bed replication."
        )
    }
    summary["runs"] = {
        str(run_id): {
            "df_over_dp": float(group["df_over_dp"].iloc[0]),
            "transitions": {
                str(row["transition"]): {
                    "source_count": int(row["source_count"]),
                    "success_count": int(row["success_count"]),
                    "conditional_probability": finite_or_none(
                        row["conditional_probability"]
                    ),
                    "wilson_lower": finite_or_none(row["wilson_lower"]),
                    "wilson_upper": finite_or_none(row["wilson_upper"]),
                }
                for _, row in group.iterrows()
            },
        }
        for run_id, group in frame.groupby("run_id", sort=True)
    }
    run_order = (
        frame[["run_id", "df_over_dp"]]
        .drop_duplicates()
        .sort_values("df_over_dp")["run_id"]
        .tolist()
    )
    if len(run_order) == 2:
        small, large = run_order
        small_frame = frame[frame["run_id"].eq(small)].set_index("transition")
        large_frame = frame[frame["run_id"].eq(large)].set_index("transition")
        ratios: dict[str, float | None] = {}
        for transition in small_frame.index.intersection(large_frame.index):
            denominator = float(small_frame.loc[transition, "conditional_probability"])
            numerator = float(large_frame.loc[transition, "conditional_probability"])
            ratios[transition] = (
                None
                if denominator == 0.0
                or not np.isfinite(denominator)
                or not np.isfinite(numerator)
                else numerator / denominator
            )
        summary["pair_comparison"] = {
            "smaller_run_id": small,
            "larger_run_id": large,
            "larger_to_smaller_conditional_probability_ratio": ratios,
        }
    return frame, summary


def compute_static_route_entry_association(
    particles: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Test whether the nearest static-route label predicts realized bed entry.

    The 2x2 analysis is particle-level and conditional on one DEM realization.
    It quantifies association within a run; it does not represent uncertainty
    across independently generated packed beds.
    """
    rows: list[dict[str, object]] = []
    for run_id, group in particles.groupby("run_id", sort=True):
        size_values = group["df_over_dp"].drop_duplicates().to_numpy(dtype=float)
        if len(size_values) != 1:
            raise ValueError(f"{run_id} does not have one df_over_dp value")
        passable = group["nearest_route_nominally_passable"].astype(bool)
        entered = group["entered_bed"].astype(bool)
        a = int((passable & entered).sum())
        b = int((passable & ~entered).sum())
        c = int((~passable & entered).sum())
        d = int((~passable & ~entered).sum())
        passable_total = a + b
        nonpassable_total = c + d
        passable_probability = (
            float("nan") if passable_total == 0 else a / passable_total
        )
        nonpassable_probability = (
            float("nan") if nonpassable_total == 0 else c / nonpassable_total
        )
        odds_ratio, p_value = fisher_exact([[a, b], [c, d]], alternative="two-sided")
        denominator = np.sqrt(float((a + b) * (a + c) * (b + d) * (c + d)))
        matthews = float("nan") if denominator == 0.0 else (a * d - b * c) / denominator
        rows.append(
            {
                "run_id": str(run_id),
                "df_over_dp": float(size_values[0]),
                "passable_and_entered": a,
                "passable_and_not_entered": b,
                "nonpassable_and_entered": c,
                "nonpassable_and_not_entered": d,
                "entry_probability_if_passable": passable_probability,
                "entry_probability_if_nonpassable": nonpassable_probability,
                "entry_probability_difference": (
                    passable_probability - nonpassable_probability
                    if np.isfinite(passable_probability)
                    and np.isfinite(nonpassable_probability)
                    else float("nan")
                ),
                "fisher_odds_ratio": float(odds_ratio),
                "fisher_two_sided_p": float(p_value),
                "matthews_correlation": matthews,
            }
        )
    frame = pd.DataFrame(rows)
    count_columns = {
        "passable_and_entered",
        "passable_and_not_entered",
        "nonpassable_and_entered",
        "nonpassable_and_not_entered",
    }
    summary = {
        "scope": (
            "Particle-level association within each fixed bed and release; "
            "not replication uncertainty across independently packed beds."
        ),
        "interpretation": (
            "A small entry-probability difference, odds ratio near one, and "
            "Matthews correlation near zero indicate that the nearest binary "
            "static-route label alone does not predict realized entry."
        ),
        "runs": {
            str(row["run_id"]): {
                key: (
                    int(row[key])
                    if key in count_columns
                    else finite_or_none(row[key])
                )
                for key in frame.columns
                if key not in {"run_id", "df_over_dp"}
            }
            for _, row in frame.iterrows()
        },
    }
    return frame, summary


def configure_style() -> None:
    """Apply compact, colorblind-safe journal plotting defaults."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "legend.frameon": False,
            "savefig.bbox": "tight",
        }
    )


def plot_stagewise_penetration(
    frame: pd.DataFrame,
    out_dir: Path,
    transitions: pd.DataFrame | None = None,
) -> None:
    """Plot serial stage fractions and maximum-penetration exceedance curves."""
    configure_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_count = 3 if transitions is not None else 2
    figure, axes = plt.subplots(1, panel_count, figsize=(7.4 if panel_count == 3 else 7.1, 2.8))
    styles = [("#2F5597", "o", "-"), ("#D55E00", "s", "--")]
    for (run_id, group), (color, marker, line_style) in zip(
        frame.groupby("run_id", sort=True), styles
    ):
        ratio = float(group["df_over_dp"].iloc[0])
        selected = group[
            group["stage"].isin(
                ["static route nominally passable", "entered packed section"]
            )
        ].copy()
        depth = group[group["stage"].str.startswith("maximum depth")].copy()
        depth["depth_over_dp"] = depth["stage"].str.extract(
            r">= ([0-9.]+) dp"
        )[0].astype(float)
        axes[0].plot(
            selected["stage_order"].to_numpy(dtype=float),
            selected["fraction_of_supplied"].to_numpy(dtype=float),
            color=color,
            marker=marker,
            linestyle=line_style,
            linewidth=1.15,
            markersize=4,
            label=rf"$d_f/d_p={ratio:g}$",
        )
        axes[1].plot(
            depth["depth_over_dp"].to_numpy(dtype=float),
            depth["fraction_of_supplied"].to_numpy(dtype=float),
            color=color,
            marker=marker,
            linestyle=line_style,
            linewidth=1.15,
            markersize=4,
            label=rf"$d_f/d_p={ratio:g}$",
        )
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["Static route\npassable", "Entered packed\nsection"])
    axes[0].set_ylabel("Fraction of supplied particles")
    axes[0].set_ylim(0.0, 1.05)
    axes[1].set_xlabel(r"Maximum penetration depth, $x_{max}/d_p$")
    axes[1].set_ylabel("Exceedance fraction")
    axes[1].set_ylim(0.0, 0.68)
    axes[1].set_xlim(0.2, 2.05)
    if transitions is not None:
        serial = transitions[transitions["serial_stage"]].copy()
        labels = ["1", "2", "3", "4", "5"]
        for (run_id, group), (color, marker, line_style) in zip(
            serial.groupby("run_id", sort=True), styles
        ):
            group = group.sort_values("transition_order")
            ratio = float(group["df_over_dp"].iloc[0])
            x_values = np.arange(len(group))
            probability = group["conditional_probability"].to_numpy(dtype=float)
            lower = group["wilson_lower"].to_numpy(dtype=float)
            upper = group["wilson_upper"].to_numpy(dtype=float)
            axes[2].errorbar(
                x_values,
                probability,
                yerr=np.vstack([probability - lower, upper - probability]),
                color=color,
                marker=marker,
                linestyle=line_style,
                linewidth=1.15,
                markersize=4,
                capsize=2,
                label=rf"$d_f/d_p={ratio:g}$",
            )
        axes[2].set_xticks(np.arange(len(labels)))
        axes[2].set_xticklabels(labels)
        axes[2].set_xlabel("Sequential transition index")
        axes[2].set_ylabel("Conditional passage probability")
        axes[2].set_ylim(0.0, 1.05)
    for label, axis in zip(("(a)", "(b)", "(c)"), axes):
        axis.text(
            0.0,
            1.02,
            label,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            clip_on=False,
        )
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(loc="best")
    figure.tight_layout()
    base = out_dir / "stagewise_penetration_selection"
    figure.savefig(base.with_suffix(".pdf"))
    figure.savefig(base.with_suffix(".eps"))
    figure.savefig(base.with_suffix(".tiff"), dpi=500)
    figure.savefig(base.with_suffix(".png"), dpi=300)
    plt.close(figure)


def main() -> None:
    """Run stagewise analysis and save tables, metadata, and journal figures."""
    args = parse_args()
    trajectories = pd.read_csv(args.trajectories)
    routes = pd.read_csv(args.routes)
    particles = merge_particle_histories(trajectories, routes)
    frame, summary = compute_stagewise_penetration(
        particles, args.depth_over_dp, args.dp
    )
    transitions, transition_summary = compute_conditional_transitions(
        particles, args.depth_over_dp, args.dp
    )
    summary["conditional_transitions"] = transition_summary
    association, association_summary = compute_static_route_entry_association(particles)
    summary["static_route_entry_association"] = association_summary
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "stagewise_penetration_selection.csv", index=False)
    transitions.to_csv(out_dir / "stagewise_conditional_transitions.csv", index=False)
    association.to_csv(out_dir / "static_route_entry_association.csv", index=False)
    (out_dir / "stagewise_penetration_selection.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    plot_stagewise_penetration(frame, out_dir, transitions)


if __name__ == "__main__":
    main()
