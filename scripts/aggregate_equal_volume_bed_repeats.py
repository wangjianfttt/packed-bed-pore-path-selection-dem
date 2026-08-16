#!/usr/bin/env python3
"""Aggregate exact equal-volume size controls across independent packed beds."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


STAGES = (
    "static route nominally passable",
    "entered packed section",
    "maximum depth >= 0.25 dp",
    "maximum depth >= 0.5 dp",
    "maximum depth >= 1 dp",
    "maximum depth >= 2 dp",
)
TRANSITIONS = (
    ("passable static route -> entry", "route_to_entry"),
    ("entry -> 0.25 dp", "entry_to_0p25dp"),
    ("0.25 dp -> 0.5 dp", "0p25dp_to_0p5dp"),
    ("0.5 dp -> 1 dp", "0p5dp_to_1dp"),
)
EXACT_INCREMENT_STAGES = (
    ("supplied -> passable static route", "static_route", "static route nominally passable"),
    ("passable static route -> entry", "route_to_entry", "entered packed section"),
    ("entry -> 0.25 dp", "entry_to_0p25dp", "maximum depth >= 0.25 dp"),
    ("0.25 dp -> 0.5 dp", "0p25dp_to_0p5dp", "maximum depth >= 0.5 dp"),
    ("0.5 dp -> 1 dp", "0p5dp_to_1dp", "maximum depth >= 1 dp"),
)
HALF_DP_INCREMENT_STAGES = EXACT_INCREMENT_STAGES[:-1]


def parse_bed_spec(value: str) -> tuple[int, Path]:
    """Parse one ``BED_SEED=summary.json`` command-line value."""
    try:
        seed_text, path_text = value.split("=", 1)
        seed = int(seed_text)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(
            "Bed specification must be BED_SEED=summary.json"
        ) from exc
    if seed <= 0 or not path_text:
        raise argparse.ArgumentTypeError("Bed seed and summary path must be non-empty")
    return seed, Path(path_text)


def stage_fractions(record: dict[str, object]) -> dict[str, float]:
    """Return required supplied-particle fractions from one run record."""
    rows = record.get("stages", [])
    values = {str(row["stage"]): float(row["fraction_of_supplied"]) for row in rows}
    missing = [stage for stage in STAGES if stage not in values]
    if missing:
        raise ValueError(f"Stage record is incomplete: {missing}")
    return values


def stage_counts(record: dict[str, object]) -> dict[str, int]:
    """Return required particle counts from one run record."""
    rows = record.get("stages", [])
    values = {str(row["stage"]): int(row["particle_count"]) for row in rows}
    missing = [stage for stage in STAGES if stage not in values]
    if missing:
        raise ValueError(f"Stage count record is incomplete: {missing}")
    return values


def finite_log_ratio(numerator: float | None, denominator: float | None) -> float | None:
    """Return a log ratio only when both observed probabilities are positive."""
    if numerator is None or denominator is None:
        return None
    if numerator <= 0.0 or denominator <= 0.0:
        return None
    return math.log(numerator / denominator)


def summarize_bed(seed: int, payload: dict[str, object]) -> dict[str, object]:
    """Extract one independent-bed row from a strict combined summary."""
    pair = payload.get("pair_comparison", {})
    if pair.get("comparison_basis") != "equal_supplied_fine_solid_volume":
        raise ValueError(f"Bed {seed} is not an equal-volume comparison")
    if not np.isclose(
        float(pair.get("relative_supplied_volume_difference", np.nan)),
        0.0,
        atol=1.0e-12,
        rtol=0.0,
    ):
        raise ValueError(f"Bed {seed} has unequal supplied solid volume")
    small_id = str(pair["smaller_run_id"])
    large_id = str(pair["larger_run_id"])
    if small_id not in payload or large_id not in payload:
        raise ValueError(f"Bed {seed} lacks both size records")
    references = payload.get("upstream_stokes_reference", {})
    if set(references) != {small_id, large_id}:
        raise ValueError(f"Bed {seed} lacks both contact-free reference records")
    small = stage_fractions(payload[small_id])
    large = stage_fractions(payload[large_id])
    small_counts = stage_counts(payload[small_id])
    large_counts = stage_counts(payload[large_id])
    small_ref = references[small_id]
    large_ref = references[large_id]
    transition_runs = payload.get("conditional_transitions", {}).get("runs", {})
    if small_id not in transition_runs or large_id not in transition_runs:
        raise ValueError(f"Bed {seed} lacks both conditional-transition records")
    small_transitions = transition_runs[small_id]["transitions"]
    large_transitions = transition_runs[large_id]["transitions"]
    row: dict[str, object] = {
        "bed_seed": seed,
        "smaller_run_id": small_id,
        "larger_run_id": large_id,
        "smaller_supplied_count": int(payload[small_id]["supplied_count"]),
        "larger_supplied_count": int(payload[large_id]["supplied_count"]),
        "smaller_reference_reachable_count": int(
            small_ref["reference_reaches_inlet_by_final_count"]
        ),
        "larger_reference_reachable_count": int(
            large_ref["reference_reaches_inlet_by_final_count"]
        ),
        "smaller_age_corrected_entry_fraction": float(
            small_ref["observed_entry_fraction_among_reference_reachable"]
        ),
        "larger_age_corrected_entry_fraction": float(
            large_ref["observed_entry_fraction_among_reference_reachable"]
        ),
    }
    labels = {
        "static route nominally passable": "static_route_fraction",
        "entered packed section": "entry_fraction",
        "maximum depth >= 0.25 dp": "quarter_dp_fraction",
        "maximum depth >= 0.5 dp": "half_dp_fraction",
        "maximum depth >= 1 dp": "one_dp_fraction",
        "maximum depth >= 2 dp": "two_dp_fraction",
    }
    for stage, label in labels.items():
        row[f"smaller_{label}"] = small[stage]
        row[f"larger_{label}"] = large[stage]
        row[f"larger_to_smaller_{label}_ratio"] = (
            None if small[stage] == 0.0 else large[stage] / small[stage]
        )
    for stage, label in (
        ("maximum depth >= 0.5 dp", "half_dp_count"),
        ("maximum depth >= 1 dp", "one_dp_count"),
    ):
        row[f"smaller_{label}"] = small_counts[stage]
        row[f"larger_{label}"] = large_counts[stage]
    row["size_contrast_persists_after_age_correction"] = bool(
        row["larger_age_corrected_entry_fraction"]
        < row["smaller_age_corrected_entry_fraction"]
    )
    row["serial_penetration_selection"] = bool(
        row["larger_to_smaller_entry_fraction_ratio"]
        < row["larger_to_smaller_static_route_fraction_ratio"]
        and row["larger_to_smaller_one_dp_fraction_ratio"]
        < row["larger_to_smaller_entry_fraction_ratio"]
    )
    discrimination: dict[str, float] = {}
    for stage, label in TRANSITIONS:
        if stage not in small_transitions or stage not in large_transitions:
            raise ValueError(f"Bed {seed} lacks transition {stage}")
        p_small = small_transitions[stage]["conditional_probability"]
        p_large = large_transitions[stage]["conditional_probability"]
        value = finite_log_ratio(p_small, p_large)
        row[f"log_discrimination_{label}"] = value
        if value is not None:
            discrimination[stage] = value
    exact_discrimination: dict[str, float | None] = {}
    previous_cumulative: float | None = 0.0
    for stage, label, cumulative_stage in EXACT_INCREMENT_STAGES:
        small_survival = small[cumulative_stage]
        large_survival = large[cumulative_stage]
        cumulative = finite_log_ratio(small_survival, large_survival)
        increment = (
            None
            if cumulative is None or previous_cumulative is None
            else cumulative - previous_cumulative
        )
        row[f"exact_log_discrimination_{label}"] = increment
        exact_discrimination[stage] = increment
        previous_cumulative = cumulative
    row["total_log_discrimination_to_one_dp"] = previous_cumulative
    for stage, label, _ in EXACT_INCREMENT_STAGES:
        value = exact_discrimination[stage]
        row[f"fraction_total_log_discrimination_{label}"] = (
            None
            if value is None or previous_cumulative in (None, 0.0)
            else value / previous_cumulative
        )
    total_share_values = [
        row[f"fraction_total_log_discrimination_{label}"]
        for label in ("entry_to_0p25dp", "0p25dp_to_0p5dp", "0p5dp_to_1dp")
    ]
    row["fraction_total_log_discrimination_post_entry"] = (
        None if any(value is None for value in total_share_values) else sum(total_share_values)
    )
    static_share = row["fraction_total_log_discrimination_static_route"]
    row["fraction_log_discrimination_after_static_route"] = (
        None if static_share is None else 1.0 - float(static_share)
    )
    finite_exact = [value for value in exact_discrimination.values() if value is not None]
    row["exact_log_discrimination_closure_error"] = (
        None
        if previous_cumulative is None or len(finite_exact) != len(exact_discrimination)
        else abs(sum(finite_exact) - previous_cumulative)
    )
    half_dp_values = [
        exact_discrimination[stage] for stage, _, _ in HALF_DP_INCREMENT_STAGES
    ]
    half_dp_total = None if any(value is None for value in half_dp_values) else sum(half_dp_values)
    row["total_log_discrimination_to_half_dp"] = half_dp_total
    for stage, label, _ in HALF_DP_INCREMENT_STAGES:
        value = exact_discrimination[stage]
        row[f"fraction_half_dp_log_discrimination_{label}"] = (
            None if value is None or half_dp_total in (None, 0.0) else value / half_dp_total
        )
    half_share_values = [
        row[f"fraction_half_dp_log_discrimination_{label}"]
        for label in ("entry_to_0p25dp", "0p25dp_to_0p5dp")
    ]
    row["fraction_half_dp_log_discrimination_post_entry"] = (
        None if any(value is None for value in half_share_values) else sum(half_share_values)
    )
    row["half_dp_log_discrimination_closure_error"] = (
        None
        if half_dp_total is None
        else abs(sum(half_dp_values) - half_dp_total)
    )
    finite_stage_values = {
        stage: value for stage, value in exact_discrimination.items() if value is not None
    }
    row["dominant_finite_discrimination_stage"] = (
        max(finite_stage_values, key=finite_stage_values.get) if finite_stage_values else None
    )
    row["positive_discrimination_stage_count"] = sum(
        value is not None and value > 0.0 for value in exact_discrimination.values()
    )
    final_stage = "1 dp -> 2 dp"
    final_small = small_transitions[final_stage]["conditional_probability"]
    final_large = large_transitions[final_stage]["conditional_probability"]
    row["one_to_two_dp_smaller_probability"] = final_small
    row["one_to_two_dp_larger_probability"] = final_large
    row["one_to_two_dp_larger_zero_survival"] = final_large == 0.0
    return row


def aggregate_beds(specs: list[tuple[int, Path]]) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load bed summaries and return bed-level rows plus cross-bed statistics."""
    if len(specs) < 2:
        raise ValueError("At least two independent beds are required")
    if len({seed for seed, _ in specs}) != len(specs):
        raise ValueError("Bed seeds must be unique")
    rows = []
    for seed, path in specs:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
        )
        rows.append(summarize_bed(seed, payload))
    frame = pd.DataFrame(rows).sort_values("bed_seed").reset_index(drop=True)
    metric_columns = [
        "smaller_entry_fraction",
        "larger_entry_fraction",
        "smaller_age_corrected_entry_fraction",
        "larger_age_corrected_entry_fraction",
        "larger_to_smaller_static_route_fraction_ratio",
        "larger_to_smaller_entry_fraction_ratio",
        "larger_to_smaller_half_dp_fraction_ratio",
        "larger_to_smaller_one_dp_fraction_ratio",
        "larger_to_smaller_two_dp_fraction_ratio",
        "smaller_half_dp_count",
        "larger_half_dp_count",
        "smaller_one_dp_count",
        "larger_one_dp_count",
        *[f"log_discrimination_{label}" for _, label in TRANSITIONS],
        *[f"exact_log_discrimination_{label}" for _, label, _ in EXACT_INCREMENT_STAGES],
        *[
            f"fraction_total_log_discrimination_{label}"
            for _, label, _ in EXACT_INCREMENT_STAGES
        ],
        "fraction_total_log_discrimination_post_entry",
        "fraction_log_discrimination_after_static_route",
        "total_log_discrimination_to_one_dp",
        "exact_log_discrimination_closure_error",
        *[
            f"fraction_half_dp_log_discrimination_{label}"
            for _, label, _ in HALF_DP_INCREMENT_STAGES
        ],
        "fraction_half_dp_log_discrimination_post_entry",
        "total_log_discrimination_to_half_dp",
        "half_dp_log_discrimination_closure_error",
    ]
    def describe(column: str) -> dict[str, float | int | None]:
        """Summarize finite bed values while preserving missing finite-log terms."""
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        result: dict[str, float | int | None] = {"finite_bed_count": int(len(values))}
        for name, value in (
            ("minimum", values.min()),
            ("mean", values.mean()),
            ("median", values.median()),
            ("maximum", values.max()),
            ("sample_standard_deviation", values.std(ddof=1)),
        ):
            result[name] = None if pd.isna(value) else float(value)
        return result

    statistics = {column: describe(column) for column in metric_columns}
    median_candidates = [
        item
        for item in EXACT_INCREMENT_STAGES
        if statistics[f"exact_log_discrimination_{item[1]}"]["median"] is not None
    ]
    summary: dict[str, object] = {
        "bed_count": len(frame),
        "bed_seeds": frame["bed_seed"].astype(int).tolist(),
        "all_beds_preserve_age_corrected_size_contrast": bool(
            frame["size_contrast_persists_after_age_correction"].all()
        ),
        "all_beds_show_serial_penetration_selection": bool(
            frame["serial_penetration_selection"].all()
        ),
        "all_beds_show_distributed_positive_size_discrimination": bool(
            (frame["positive_discrimination_stage_count"] >= 2).all()
        ),
        "dominant_finite_discrimination_stage_by_bed": {
            str(int(row["bed_seed"])): str(row["dominant_finite_discrimination_stage"])
            for _, row in frame.iterrows()
        },
        "largest_median_log_discrimination_stage": (
            max(
                median_candidates,
                key=lambda item: statistics[f"exact_log_discrimination_{item[1]}"]["median"],
            )[0]
            if median_candidates
            else None
        ),
        "all_beds_exact_log_decomposition_closes": bool(
            frame["exact_log_discrimination_closure_error"].notna().all()
            and (frame["exact_log_discrimination_closure_error"] <= 1.0e-12).all()
        ),
        "all_beds_half_dp_log_decomposition_closes": bool(
            frame["half_dp_log_discrimination_closure_error"].notna().all()
            and (frame["half_dp_log_discrimination_closure_error"] <= 1.0e-12).all()
        ),
        "beds_with_zero_larger_survival_by_half_dp": frame.loc[
            frame["larger_half_dp_count"] == 0, "bed_seed"
        ].astype(int).tolist(),
        "metrics": statistics,
        "scope": (
            "Variation across independently packed beds; each bed contains one "
            "release realization for each size at equal supplied solid volume. "
            "The sample standard deviation describes variation among these beds "
            "and is not a population confidence interval. A finite log-ratio is "
            "left undefined after an observed zero-survival stage; no arbitrary "
            "continuity correction is imposed."
        ),
    }
    return frame, summary


def configure_style() -> None:
    """Apply compact colorblind-safe plotting defaults."""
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


def plot_bed_comparison(frame: pd.DataFrame, out_dir: Path) -> None:
    """Plot serial size selection and age-corrected entry across packed beds."""
    configure_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(7.25, 3.25),
        gridspec_kw={"width_ratios": [0.95, 1.55, 0.95]},
    )
    styles = (
        ("#2F5597", "o", "-"),
        ("#009E73", "s", "--"),
        ("#D55E00", "^", ":"),
    )
    ratio_columns = (
        "larger_to_smaller_static_route_fraction_ratio",
        "larger_to_smaller_entry_fraction_ratio",
        "larger_to_smaller_half_dp_fraction_ratio",
        "larger_to_smaller_one_dp_fraction_ratio",
    )
    discrimination_columns = tuple(
        f"exact_log_discrimination_{label}" for _, label, _ in EXACT_INCREMENT_STAGES
    )
    for (_, row), (color, marker, line_style) in zip(
        frame.sort_values("bed_seed").iterrows(), styles
    ):
        label = f"{int(row['bed_seed'])}"
        axes[0].plot(
            np.arange(len(ratio_columns)),
            [row[column] for column in ratio_columns],
            color=color,
            marker=marker,
            linestyle=line_style,
            linewidth=1.15,
            markersize=4,
            label=label,
        )
        axes[1].plot(
            np.arange(len(discrimination_columns)),
            [row[column] for column in discrimination_columns],
            color=color,
            marker=marker,
            linestyle=line_style,
            linewidth=1.15,
            markersize=4,
            label=label,
        )
    axes[0].set_xticks(np.arange(4))
    axes[0].set_xticklabels(
        ["Static\nroute", "Bed\nentry", r"$0.5d_p$", r"$1d_p$"],
        fontsize=8,
    )
    axes[0].set_ylabel("Large/small survival ratio")
    axes[0].set_ylim(bottom=0.0)
    axes[0].legend(title="Bed seed", loc="upper right", fontsize=8, title_fontsize=8)
    axes[1].set_xticks(np.arange(5))
    axes[1].set_xticklabels(
        [
            "Supply\n$\\downarrow$\nroute",
            "Route\n$\\downarrow$\nentry",
            "Entry\n$\\downarrow$\n$0.25d_p$",
            "$0.25d_p$\n$\\downarrow$\n$0.5d_p$",
            "$0.5d_p$\n$\\downarrow$\n$1d_p$",
        ],
        fontsize=8,
    )
    axes[1].set_ylabel(r"Stage discrimination, $\Delta\Lambda_j$")
    axes[1].axhline(0.0, color="#7A7A7A", linewidth=0.75)
    axes[1].axvspan(
        3.5,
        4.5,
        facecolor="#FBF3D6",
        edgecolor="none",
        zorder=-1,
    )
    axes[1].text(
        4.0,
        1.01,
        "low count",
        transform=axes[1].get_xaxis_transform(),
        ha="center",
        va="bottom",
        color="#8A6700",
        fontsize=8,
    )

    beds = frame["bed_seed"].astype(int).to_numpy()
    bed_positions = np.arange(len(beds), dtype=float)
    axes[2].scatter(
        bed_positions - 0.08,
        frame["smaller_age_corrected_entry_fraction"].to_numpy(dtype=float),
        color="#2F5597",
        marker="o",
        s=22,
        label=r"$d_f/d_p=0.10$",
    )
    axes[2].scatter(
        bed_positions + 0.08,
        frame["larger_age_corrected_entry_fraction"].to_numpy(dtype=float),
        color="#D55E00",
        marker="s",
        s=22,
        label=r"$d_f/d_p=0.20$",
    )
    axes[2].set_xticks(bed_positions, beds)
    axes[2].set_xlabel("Packed-bed seed")
    axes[2].set_ylabel("Age-corrected entry fraction")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].legend(loc="best")
    for label, axis in zip(("(a)", "(b)", "(c)"), axes):
        axis.text(
            -0.02,
            1.03,
            label,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
        )
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    figure.tight_layout()
    base = out_dir / "equal_volume_independent_beds"
    figure.savefig(base.with_suffix(".pdf"))
    figure.savefig(base.with_suffix(".eps"), format="eps")
    figure.savefig(base.with_suffix(".png"), dpi=300)
    figure.savefig(base.with_suffix(".tiff"), dpi=500)
    plt.close(figure)
    tiff = base.with_suffix(".tiff")
    with Image.open(tiff) as rendered:
        rendered.convert("RGB").save(tiff, dpi=(500, 500), compression="tiff_lzw")


def parse_args() -> argparse.Namespace:
    """Parse independent-bed summaries and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bed", action="append", required=True, type=parse_bed_spec)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def main() -> int:
    """Write cross-bed CSV and strict JSON results."""
    args = parse_args()
    frame, summary = aggregate_beds(args.bed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "equal_volume_independent_beds.csv", index=False)
    (out / "equal_volume_independent_beds_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    plot_bed_comparison(frame, out)
    print(frame.to_string(index=False))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
