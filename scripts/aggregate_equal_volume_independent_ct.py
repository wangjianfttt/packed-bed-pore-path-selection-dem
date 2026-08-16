#!/usr/bin/env python3
"""Aggregate equal-volume numerical-CT responses across independent beds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = (
    "in_bed_supplied_volume_fraction",
    "connectivity_loss",
    "kozeny_carman_resistance_increase",
    "porosity_loss_x90_m",
    "porosity_loss_fraction_within_1mm",
)

DECOMPOSITION_METRICS = (
    "direct_void_occupation_contribution_to_connected_loss",
    "disconnected_void_change_contribution_to_connected_loss",
    "connected_void_loss_decomposition_residual",
)


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one input file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_reference_bed(path: Path) -> list[dict[str, float | int]]:
    """Read the two accepted b401 rows from the existing CT comparison."""
    frame = pd.read_csv(path)
    required = {
        "size_ratio",
        "supplied_number",
        "in_bed_supplied_volume_fraction",
        *METRICS[1:],
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Reference CT table lacks columns: {sorted(missing)}")
    rows: list[dict[str, float | int]] = []
    for ratio in (0.1, 0.2):
        selected = frame.loc[np.isclose(frame["size_ratio"], ratio)]
        if len(selected) != 1:
            raise ValueError(f"Expected one b401 row for size ratio {ratio}")
        source = selected.iloc[0]
        row: dict[str, float | int] = {
            "bed_seed": 401,
            "size_ratio": ratio,
            "supplied_number": int(source["supplied_number"]),
        }
        row.update({metric: float(source[metric]) for metric in METRICS})
        rows.append(row)
    return rows


def read_ct_summary(path: Path, *, bed_seed: int, size_ratio: float) -> dict[str, float | int]:
    """Read one complete numerical-CT endpoint and normalize its fields."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete_trajectory":
        raise ValueError(f"CT trajectory is not complete: {path}")
    latest = payload.get("latest", {})
    supplied = int(latest.get("fine_particles_in_frame", 0))
    in_bed = int(latest.get("fine_centres_in_packed_section", -1))
    if supplied <= 0 or in_bed < 0 or in_bed > supplied:
        raise ValueError(f"Invalid particle inventory in {path}")
    row: dict[str, float | int] = {
        "bed_seed": int(bed_seed),
        "size_ratio": float(size_ratio),
        "supplied_number": supplied,
        "in_bed_supplied_volume_fraction": in_bed / supplied,
    }
    for metric in METRICS[1:]:
        value = float(latest[metric])
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"Invalid {metric} in {path}")
        row[metric] = value
    for metric in DECOMPOSITION_METRICS:
        value = float(latest[metric])
        if not np.isfinite(value):
            raise ValueError(f"Invalid {metric} in {path}")
        row[metric] = value
    for metric in (
        "baseline_voxel_porosity",
        "combined_voxel_porosity",
        "baseline_inlet_connected_void_volume_fraction",
        "combined_inlet_connected_void_volume_fraction",
    ):
        value = float(latest[metric])
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"Invalid {metric} in {path}")
        row[metric] = value
    row["combined_reaches_outlet"] = bool(latest["combined_reaches_outlet"])
    return row


def paired_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate within-bed small-to-large response ratios and direction checks."""
    required = {"bed_seed", "size_ratio", *METRICS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"CT frame lacks columns: {sorted(missing)}")
    rows: list[dict[str, float | int | bool]] = []
    for seed, group in frame.groupby("bed_seed", sort=True):
        small = group.loc[np.isclose(group["size_ratio"], 0.1)]
        large = group.loc[np.isclose(group["size_ratio"], 0.2)]
        if len(small) != 1 or len(large) != 1:
            raise ValueError(f"Bed {seed} must contain one row for each size")
        small = small.iloc[0]
        large = large.iloc[0]
        row: dict[str, float | int | bool] = {"bed_seed": int(seed)}
        for metric in METRICS[:-1]:
            denominator = float(large[metric])
            row[f"small_to_large_{metric}_ratio"] = (
                float(small[metric]) / denominator if denominator > 0.0 else np.nan
            )
            row[f"small_exceeds_large_{metric}"] = bool(
                float(small[metric]) > denominator
            )
        row["small_porosity_loss_fraction_within_1mm"] = float(
            small["porosity_loss_fraction_within_1mm"]
        )
        row["large_porosity_loss_fraction_within_1mm"] = float(
            large["porosity_loss_fraction_within_1mm"]
        )
        row["large_more_entrance_localized"] = bool(
            float(large["porosity_loss_fraction_within_1mm"])
            > float(small["porosity_loss_fraction_within_1mm"])
        )
        internal_loading_ratio = float(
            row["small_to_large_in_bed_supplied_volume_fraction_ratio"]
        )
        if not np.isfinite(internal_loading_ratio) or internal_loading_ratio <= 0.0:
            raise ValueError(f"Bed {seed} has an invalid internal-loading ratio")
        row["connectivity_loss_amplification_beyond_internal_loading"] = (
            float(row["small_to_large_connectivity_loss_ratio"])
            / internal_loading_ratio
        )
        row["resistance_increase_amplification_beyond_internal_loading"] = (
            float(
                row[
                    "small_to_large_kozeny_carman_resistance_increase_ratio"
                ]
            )
            / internal_loading_ratio
        )
        rows.append(row)
    return pd.DataFrame(rows)


def describe(values: pd.Series) -> dict[str, float]:
    """Return transparent descriptive statistics across the three beds."""
    array = values.to_numpy(dtype=float)
    if not np.isfinite(array).all() or len(array) < 2:
        raise ValueError("At least two finite bed values are required")
    return {
        "minimum": float(np.min(array)),
        "mean": float(np.mean(array)),
        "maximum": float(np.max(array)),
        "sample_standard_deviation": float(np.std(array, ddof=1)),
    }


def summarize(frame: pd.DataFrame, paired: pd.DataFrame) -> dict[str, object]:
    """Summarize repeatability and retain the numerical-CT interpretation boundary."""
    ratio_columns = [
        column for column in paired.columns if column.startswith("small_to_large_")
    ]
    direction_columns = [
        column
        for column in paired.columns
        if column.startswith("small_exceeds_large_") or column == "large_more_entrance_localized"
    ]
    total = frame["connectivity_loss"].to_numpy(dtype=float)
    direct = frame[
        "direct_void_occupation_contribution_to_connected_loss"
    ].to_numpy(dtype=float)
    if np.any(total <= 0.0):
        raise ValueError("Positive connected-void loss is required for decomposition")
    direct_share = pd.Series(direct / total)
    return {
        "bed_count": int(frame["bed_seed"].nunique()),
        "bed_seeds": sorted(int(value) for value in frame["bed_seed"].unique()),
        "all_beds_same_response_direction": bool(
            paired[direction_columns].to_numpy(dtype=bool).all()
        ),
        "paired_ratio_statistics": {
            column: describe(paired[column]) for column in ratio_columns
        },
        "entrance_localization": {
            "small_fraction_within_1mm": describe(
                paired["small_porosity_loss_fraction_within_1mm"]
            ),
            "large_fraction_within_1mm": describe(
                paired["large_porosity_loss_fraction_within_1mm"]
            ),
        },
        "internal_loading_normalized_response": {
            "connectivity_loss_amplification": describe(
                paired[
                    "connectivity_loss_amplification_beyond_internal_loading"
                ]
            ),
            "resistance_increase_amplification": describe(
                paired[
                    "resistance_increase_amplification_beyond_internal_loading"
                ]
            ),
            "definition": (
                "Within each bed, the small-to-large structural-response ratio "
                "is divided by the corresponding small-to-large ratio of supplied "
                "fine-solid volume whose particle centres are inside the packed "
                "section."
            ),
        },
        "connected_void_loss_decomposition": {
            "direct_void_occupation_contribution": describe(
                frame["direct_void_occupation_contribution_to_connected_loss"]
            ),
            "disconnected_void_change_contribution": describe(
                frame["disconnected_void_change_contribution_to_connected_loss"]
            ),
            "direct_occupation_share_of_total": describe(direct_share),
            "maximum_absolute_closure_residual": float(
                np.max(
                    np.abs(
                        frame[
                            "connected_void_loss_decomposition_residual"
                        ].to_numpy(dtype=float)
                    )
                )
            ),
            "all_loaded_masks_reach_outlet": bool(
                frame["combined_reaches_outlet"].to_numpy(dtype=bool).all()
            ),
            "identity": (
                "connected_void_loss = direct_void_occupation + "
                "disconnected_void_change"
            ),
            "sign_convention": (
                "A positive disconnected-void change denotes newly isolated "
                "retained void; a negative value denotes preferential occupation "
                "of void that was already disconnected in the clean mask."
            ),
        },
        "uncertainty_scope": (
            "Sample standard deviations describe variation among three independent "
            "packed beds and are not population confidence intervals."
        ),
        "physical_scope": (
            "Numerical-CT geometry and porosity-derived Kozeny-Carman resistance "
            "only; no pressure field, adhesion law or two-way gas feedback is solved."
        ),
    }


def configure_style() -> None:
    """Apply the manuscript colour system and compact journal typography."""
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
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_responses(frame: pd.DataFrame, out_base: Path) -> None:
    """Plot paired size responses for every independently packed bed."""
    configure_style()
    panels = (
        ("in_bed_supplied_volume_fraction", "Fine-solid volume in bed (%)", 100.0),
        ("connectivity_loss", "Connected-void loss (%)", 100.0),
        (
            "kozeny_carman_resistance_increase",
            "Axial-porosity-only resistance estimate (%)",
            100.0,
        ),
        ("porosity_loss_x90_m", "$x_{90}$ of porosity loss (mm)", 1000.0),
    )
    styles = {
        401: ("#2F5597", "o", "-"),
        501: ("#009E73", "s", "--"),
        601: ("#D55E00", "^", ":"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.6), constrained_layout=True)
    for index, (metric, ylabel, scale) in enumerate(panels):
        axis = axes.flat[index]
        for seed, group in frame.groupby("bed_seed", sort=True):
            group = group.sort_values("size_ratio")
            color, marker, linestyle = styles[int(seed)]
            axis.plot(
                group["size_ratio"],
                scale * group[metric],
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1.1,
                markersize=4.5,
                markerfacecolor=color if int(seed) == 401 else "white",
                markeredgecolor=color,
                label=f"Bed seed {int(seed)}",
            )
        axis.set_xticks([0.1, 0.2])
        axis.set_xlabel(r"Fine-particle-to-bed-particle size ratio, $d_f/d_p$")
        axis.set_ylabel(ylabel)
        axis.text(
            0.0,
            1.025,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            va="bottom",
            ha="left",
            fontweight="bold",
            clip_on=False,
        )
    axes.flat[0].legend(loc="best")
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 600}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out_base.with_suffix(f".{suffix}"), **kwargs)
    plt.close(fig)


def plot_connected_void_decomposition(frame: pd.DataFrame, out_base: Path) -> None:
    """Plot occupation and isolation contributions for all six loaded masks."""
    configure_style()
    ordered = frame.sort_values(["bed_seed", "size_ratio"]).reset_index(drop=True)
    direct = 100.0 * ordered[
        "direct_void_occupation_contribution_to_connected_loss"
    ].to_numpy(dtype=float)
    disconnected = 100.0 * ordered[
        "disconnected_void_change_contribution_to_connected_loss"
    ].to_numpy(dtype=float)
    total = 100.0 * ordered["connectivity_loss"].to_numpy(dtype=float)

    isolation_share = 100.0 * disconnected / total
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.35),
        gridspec_kw={"width_ratios": (1.65, 1.0)},
    )
    fig.subplots_adjust(
        left=0.08,
        right=0.985,
        bottom=0.23,
        top=0.82,
        wspace=0.22,
    )
    axis = axes[0]
    bed_seeds = np.asarray(sorted(ordered["bed_seed"].unique()), dtype=int)
    group_x = np.arange(len(bed_seeds), dtype=float)
    width = 0.32
    size_styles = {
        0.1: ("#79BCE8", "#2F5597", "///", -width / 2.0),
        0.2: ("#F3B37A", "#D55E00", "..", width / 2.0),
    }
    for ratio, (face, edge, hatch, offset) in size_styles.items():
        selected = ordered[np.isclose(ordered["size_ratio"], ratio)].sort_values(
            "bed_seed"
        )
        if selected["bed_seed"].astype(int).tolist() != bed_seeds.tolist():
            raise ValueError("Every packed bed must contain both size ratios")
        direct_ratio = 100.0 * selected[
            "direct_void_occupation_contribution_to_connected_loss"
        ].to_numpy(dtype=float)
        disconnected_ratio = 100.0 * selected[
            "disconnected_void_change_contribution_to_connected_loss"
        ].to_numpy(dtype=float)
        total_ratio = 100.0 * selected["connectivity_loss"].to_numpy(dtype=float)
        positions = group_x + offset
        axis.bar(
            positions,
            direct_ratio,
            width=width,
            color=face,
            edgecolor=edge,
            linewidth=0.75,
            hatch=hatch,
            label=rf"Direct occupation, $d_f/d_p={ratio:.1f}$",
            zorder=2,
        )
        axis.bar(
            positions,
            np.clip(disconnected_ratio, 0.0, None),
            bottom=direct_ratio,
            width=width,
            color="#009E73",
            edgecolor="#005B42",
            linewidth=0.55,
            label="_nolegend_",
            zorder=3,
        )
        axis.bar(
            positions,
            np.clip(disconnected_ratio, None, 0.0),
            width=width,
            color="#E69F00",
            edgecolor="#8A5A00",
            linewidth=0.55,
            hatch="\\\\",
            label="_nolegend_",
            zorder=3,
        )
        axis.plot(
            positions,
            total_ratio,
            linestyle="none",
            marker="D",
            markersize=4.2,
            markerfacecolor="#009E73",
            markeredgecolor="#005B42",
            label=(
                "Total connected-void loss"
                if np.isclose(ratio, 0.1)
                else "_nolegend_"
            ),
            zorder=4,
        )
    axis.axhline(0.0, color="#4D4D4D", linewidth=0.75, zorder=1)
    axis.set_xticks(group_x)
    axis.set_xticklabels([str(seed) for seed in bed_seeds])
    axis.set_xlabel("Packed-bed realization")
    axis.set_ylabel("Contribution to clean connected void (%)")
    decomposition_handles, decomposition_labels = axis.get_legend_handles_labels()
    axis.text(
        0.0,
        1.025,
        "(a)",
        transform=axis.transAxes,
        va="bottom",
        ha="left",
        fontweight="bold",
        clip_on=False,
    )

    axis = axes[1]
    styles = {
        0.1: ("#2F5597", "o", "Fine size, $d_f/d_p=0.1$"),
        0.2: ("#D55E00", "s", "Coarse size, $d_f/d_p=0.2$"),
    }
    for ratio, group in ordered.assign(isolation_share=isolation_share).groupby(
        "size_ratio", sort=True
    ):
        color, marker, label = styles[float(ratio)]
        axis.plot(
            group["bed_seed"],
            group["isolation_share"],
            color=color,
            marker=marker,
            linestyle="-" if np.isclose(ratio, 0.1) else "--",
            linewidth=1.1,
            markersize=4.5,
            markerfacecolor=color if np.isclose(ratio, 0.1) else "white",
            markeredgecolor=color,
            label=label,
        )
    axis.set_xticks([401, 501, 601])
    axis.set_xlabel("Packed-bed realization")
    axis.set_ylabel("Newly isolated share of total loss (%)")
    axis.set_ylim(bottom=0.0)
    axis.legend(loc="best")
    axis.text(
        0.0,
        1.025,
        "(b)",
        transform=axis.transAxes,
        va="bottom",
        ha="left",
        fontweight="bold",
        clip_on=False,
    )
    fig.legend(
        decomposition_handles,
        decomposition_labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.985),
        ncol=3,
        handletextpad=0.5,
        columnspacing=1.2,
    )
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 600}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out_base.with_suffix(f".{suffix}"), **kwargs)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse six CT result sources and one output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b401")
    parser.add_argument("--b401-small")
    parser.add_argument("--b401-large")
    for seed in (501, 601):
        parser.add_argument(f"--b{seed}-small", required=True)
        parser.add_argument(f"--b{seed}-large", required=True)
    parser.add_argument("--raw-input-root")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Aggregate the completed CT endpoints and save tables, metadata and figures."""
    args = parse_args()
    sources: dict[str, Path] = {}
    if args.b401_small and args.b401_large:
        rows = []
        for label, ratio in (("small", 0.1), ("large", 0.2)):
            path = Path(getattr(args, f"b401_{label}")).resolve()
            sources[f"b401_{label}"] = path
            rows.append(read_ct_summary(path, bed_seed=401, size_ratio=ratio))
    elif args.b401:
        sources["b401"] = Path(args.b401).resolve()
        rows = read_reference_bed(sources["b401"])
        raise ValueError(
            "Legacy --b401 tables do not contain the connected-void decomposition; "
            "supply --b401-small and --b401-large CT summaries."
        )
    else:
        raise ValueError("Supply --b401-small and --b401-large CT summaries")
    for seed in (501, 601):
        for label, ratio in (("small", 0.1), ("large", 0.2)):
            path = Path(getattr(args, f"b{seed}_{label}")).resolve()
            sources[f"b{seed}_{label}"] = path
            rows.append(read_ct_summary(path, bed_seed=seed, size_ratio=ratio))
    frame = pd.DataFrame(rows).sort_values(["bed_seed", "size_ratio"])
    paired = paired_metrics(frame)
    summary = summarize(frame, paired)
    summary["source_files"] = {
        name: {"path": str(path), "sha256": sha256(path)}
        for name, path in sources.items()
    }
    if args.raw_input_root:
        raw_root = Path(args.raw_input_root).resolve()
        summary["raw_input_files"] = {
            str(path.relative_to(raw_root)): sha256(path)
            for path in sorted(raw_root.rglob("*"))
            if path.is_file()
        }
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "equal_volume_independent_ct_metrics.csv", index=False)
    paired.to_csv(out / "equal_volume_independent_ct_paired.csv", index=False)
    (out / "equal_volume_independent_ct_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_responses(frame, out / "equal_volume_independent_ct")
    plot_connected_void_decomposition(
        frame, out / "equal_volume_connected_void_decomposition"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
