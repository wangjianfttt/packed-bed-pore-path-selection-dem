#!/usr/bin/env python3
"""Compare age limitation and non-axial entry motion across packed beds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_bed_argument(value: str) -> tuple[str, Path, Path, str]:
    """Parse ``label=proximity_csv@reference_csv@run_id``."""
    label, separator, payload = value.partition("=")
    fields = payload.split("@")
    if not separator or not label.strip() or len(fields) != 3 or not all(fields):
        raise argparse.ArgumentTypeError(
            "--bed must use label=proximity_csv@reference_csv@run_id"
        )
    return (
        label.strip(),
        Path(fields[0]).expanduser().resolve(),
        Path(fields[1]).expanduser().resolve(),
        fields[2].strip(),
    )


def _boolean(series: pd.Series, label: str) -> pd.Series:
    """Convert common serialized Boolean values and reject invalid entries."""
    converted = series.astype(str).str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    if converted.isna().any():
        raise ValueError(f"Invalid Boolean values in {label}")
    return converted.astype(bool)


def load_bed_data(
    proximity_path: Path,
    reference_path: Path,
    run_id: str,
    df_over_dp: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one bed's trajectory-contact and contact-free reference records."""
    proximity_required = {
        "run_id",
        "df_over_dp",
        "particle_id",
        "entered_bed",
        "returned_upstream_after_entry",
        "sampled_bed_proximity_fraction",
        "sampled_inbed_backtracking_fraction",
        "sampled_inbed_transverse_to_axial_path",
    }
    reference_required = {
        "run_id",
        "particle_id",
        "reference_reaches_inlet_by_final",
        "observed_to_enter",
        "censored_despite_reference_arrival",
        "actual_to_reference_entry_time_ratio",
    }
    proximity = pd.read_csv(proximity_path)
    reference = pd.read_csv(reference_path)
    missing_proximity = proximity_required.difference(proximity.columns)
    missing_reference = reference_required.difference(reference.columns)
    if missing_proximity:
        raise ValueError(f"{proximity_path} lacks columns: {sorted(missing_proximity)}")
    if missing_reference:
        raise ValueError(f"{reference_path} lacks columns: {sorted(missing_reference)}")

    proximity = proximity[
        proximity["run_id"].eq(run_id)
        & np.isclose(pd.to_numeric(proximity["df_over_dp"]), df_over_dp)
    ].copy()
    reference = reference[reference["run_id"].eq(run_id)].copy()
    if proximity.empty or reference.empty:
        raise ValueError(f"No matching records for {run_id} at df/dp={df_over_dp}")
    if proximity["particle_id"].duplicated().any() or reference["particle_id"].duplicated().any():
        raise ValueError(f"Duplicate particle IDs for {run_id}")
    if set(proximity["particle_id"]) != set(reference["particle_id"]):
        raise ValueError(f"Particle-ID mismatch between inputs for {run_id}")

    for column in ("entered_bed", "returned_upstream_after_entry"):
        proximity[column] = _boolean(proximity[column], column)
    for column in (
        "reference_reaches_inlet_by_final",
        "observed_to_enter",
        "censored_despite_reference_arrival",
    ):
        reference[column] = _boolean(reference[column], column)
    numeric = [
        "sampled_bed_proximity_fraction",
        "sampled_inbed_backtracking_fraction",
        "sampled_inbed_transverse_to_axial_path",
    ]
    proximity[numeric] = proximity[numeric].apply(pd.to_numeric, errors="coerce")
    reference["actual_to_reference_entry_time_ratio"] = pd.to_numeric(
        reference["actual_to_reference_entry_time_ratio"], errors="coerce"
    )
    return proximity, reference


def summarize_bed(
    label: str, proximity: pd.DataFrame, reference: pd.DataFrame
) -> dict[str, object]:
    """Calculate count-based and path-based entry descriptors for one bed."""
    entered = proximity[proximity["entered_bed"]].copy()
    reachable = reference[reference["reference_reaches_inlet_by_final"]].copy()
    delayed = reachable[reachable["censored_despite_reference_arrival"]]
    entry_ratio = reference["actual_to_reference_entry_time_ratio"].dropna()

    def distribution(column: str) -> dict[str, float | int]:
        values = entered[column].dropna().to_numpy(dtype=float)
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError(f"No finite {column} values for entered particles in {label}")
        return {
            "count": int(values.size),
            "median": float(np.median(values)),
            "q25": float(np.quantile(values, 0.25)),
            "q75": float(np.quantile(values, 0.75)),
            "q90": float(np.quantile(values, 0.90)),
        }

    return {
        "bed": label,
        "particle_count": int(len(proximity)),
        "contact_free_reachable_count": int(len(reachable)),
        "contact_free_reachable_fraction": float(len(reachable) / len(reference)),
        "entered_count": int(len(entered)),
        "entered_fraction": float(len(entered) / len(proximity)),
        "entered_among_contact_free_reachable_count": int(
            (reachable["observed_to_enter"]).sum()
        ),
        "entered_fraction_among_contact_free_reachable": float(
            reachable["observed_to_enter"].mean()
        ),
        "delayed_despite_contact_free_arrival_count": int(len(delayed)),
        "delayed_despite_contact_free_arrival_fraction_of_all": float(
            len(delayed) / len(reference)
        ),
        "delayed_despite_contact_free_arrival_fraction": float(
            len(delayed) / len(reachable)
        ),
        "returned_upstream_fraction_of_entered": float(
            entered["returned_upstream_after_entry"].mean()
        ),
        "actual_to_contact_free_entry_time_ratio_median": float(
            np.median(entry_ratio)
        ),
        "bed_proximity_fraction": distribution("sampled_bed_proximity_fraction"),
        "inbed_backtracking_fraction": distribution(
            "sampled_inbed_backtracking_fraction"
        ),
        "transverse_to_axial_path_ratio": distribution(
            "sampled_inbed_transverse_to_axial_path"
        ),
    }


def summarize_all(rows: list[dict[str, object]], df_over_dp: float) -> dict[str, object]:
    """Return cross-bed ranges while preserving the three individual-bed results."""
    if len(rows) < 2:
        raise ValueError("At least two independent beds are required")

    def value_range(key: str) -> dict[str, float]:
        values = np.asarray([float(row[key]) for row in rows], dtype=float)
        return {
            "minimum": float(values.min()),
            "median": float(np.median(values)),
            "maximum": float(values.max()),
        }

    transverse = np.asarray(
        [float(row["transverse_to_axial_path_ratio"]["median"]) for row in rows]
    )
    backtracking = np.asarray(
        [float(row["inbed_backtracking_fraction"]["median"]) for row in rows]
    )
    return {
        "df_over_dp": df_over_dp,
        "bed_count": len(rows),
        "beds": {str(row["bed"]): row for row in rows},
        "cross_bed_ranges": {
            key: value_range(key)
            for key in (
                "contact_free_reachable_fraction",
                "entered_fraction",
                "entered_fraction_among_contact_free_reachable",
                "delayed_despite_contact_free_arrival_fraction_of_all",
                "delayed_despite_contact_free_arrival_fraction",
                "returned_upstream_fraction_of_entered",
            )
        },
        "median_transverse_to_axial_path_ratio_min": float(transverse.min()),
        "median_transverse_to_axial_path_ratio_max": float(transverse.max()),
        "median_inbed_backtracking_fraction_min": float(backtracking.min()),
        "median_inbed_backtracking_fraction_max": float(backtracking.max()),
        "interpretation": (
            "Contact-free arrival time alone is not sufficient to predict realized entry. "
            "Entered trajectories are strongly non-axial and include backtracking and "
            "upstream return, consistent with dynamic pore searching rather than direct "
            "passage through the nearest static throat."
        ),
        "scope": (
            "Descriptive comparison of three bed realizations at one size ratio, gas "
            "velocity, particle loading and finite observation time."
        ),
    }


def plot_summary(summary: dict[str, object], base: Path) -> None:
    """Save a color-first three-panel figure of entry limitation and path geometry."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "axes.facecolor": "white",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "legend.frameon": False,
            "axes.grid": False,
            "savefig.bbox": "tight",
        }
    )
    beds = list(summary["beds"])
    records = [summary["beds"][bed] for bed in beds]
    x = np.arange(len(beds), dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.65), constrained_layout=True)

    fractions = (
        (
            "contact_free_reachable_fraction",
            "Free-Stokes arrival",
            "#DCE6F1",
            "#2F5597",
            "//",
        ),
        ("entered_fraction", "Realized bed entry", "#B8DEC9", "#009E73", ""),
        (
            "delayed_despite_contact_free_arrival_fraction_of_all",
            "Delayed after free arrival",
            "#F5D99A",
            "#B27600",
            "..",
        ),
    )
    width = 0.24
    for index, (key, label, facecolor, edgecolor, hatch) in enumerate(fractions):
        axes[0].bar(
            x + (index - 1) * width,
            [record[key] for record in records],
            width,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=0.75,
            hatch=hatch,
            label=label,
        )
    axes[0].set_xticks(x, beds)
    axes[0].set_ylim(0.0, 0.76)
    axes[0].set_ylabel("Particle fraction")
    axes[0].legend(fontsize=6.6, loc="upper center")

    for axis, key, ylabel, color, marker in (
        (
            axes[1],
            "transverse_to_axial_path_ratio",
            "Transverse-to-axial path ratio",
            "#2F5597",
            "o",
        ),
        (
            axes[2],
            "inbed_backtracking_fraction",
            "Backtracking fraction",
            "#D55E00",
            "s",
        ),
    ):
        medians = np.asarray([record[key]["median"] for record in records])
        lower = medians - np.asarray([record[key]["q25"] for record in records])
        upper = np.asarray([record[key]["q75"] for record in records]) - medians
        axis.errorbar(
            x,
            medians,
            yerr=np.vstack([lower, upper]),
            color=color,
            marker=marker,
            markerfacecolor="white",
            markeredgecolor=color,
            linestyle="none",
            linewidth=1.0,
            capsize=3,
        )
        axis.set_xticks(x, beds)
        axis.set_ylabel(ylabel)
        axis.set_ylim(bottom=0.0)
    axes[2].set_ylim(0.0, 0.56)
    for label, axis in zip(("(a)", "(b)", "(c)"), axes):
        axis.text(
            0.02,
            0.96,
            label,
            transform=axis.transAxes,
            va="top",
            fontweight="bold",
        )
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".eps"), format="eps")
    fig.savefig(base.with_suffix(".png"), dpi=300)
    fig.savefig(base.with_suffix(".tiff"), dpi=500)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bed", action="append", required=True)
    parser.add_argument("--df-over-dp", type=float, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--figure-base", type=Path, required=True)
    return parser


def main() -> int:
    """Run cross-bed entry-mechanism analysis and save tables and figures."""
    args = build_parser().parse_args()
    rows: list[dict[str, object]] = []
    for raw in args.bed:
        label, proximity_path, reference_path, run_id = parse_bed_argument(raw)
        proximity, reference = load_bed_data(
            proximity_path, reference_path, run_id, args.df_over_dp
        )
        rows.append(summarize_bed(label, proximity, reference))
    summary = summarize_all(rows, args.df_over_dp)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    flat_rows = []
    for row in rows:
        flat = {key: value for key, value in row.items() if not isinstance(value, dict)}
        for key in (
            "bed_proximity_fraction",
            "inbed_backtracking_fraction",
            "transverse_to_axial_path_ratio",
        ):
            for statistic, value in row[key].items():
                flat[f"{key}_{statistic}"] = value
        flat_rows.append(flat)
    pd.DataFrame(flat_rows).to_csv(args.out_csv, index=False)
    plot_summary(summary, args.figure_base)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
