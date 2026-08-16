#!/usr/bin/env python3
"""Create a color-first summary of completed model-form sensitivity evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODELS = (
    ("Finite $Re_f$", "#D55E00", "o", "-"),
    ("Full-vector drag", "#009E73", "s", "--"),
    ("Dynamic bed", "#2F5597", "^", "-."),
)
LANDMARK_PANEL_METRICS = (
    "landmark_net_axial_displacement_m",
    "landmark_sampled_transverse_to_axial_path",
    "landmark_sampled_bed_proximity_fraction",
)
EXPECTED_ROLES = {
    "low_drive_large_fine",
    "central_parameter_point",
    "high_drive_small_fine",
}
COMPARISON_HORIZON_S = 0.04


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one terminal figure input."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    """Raise a clear error when a terminal input lacks required columns."""
    missing = columns.difference(frame.columns)
    if missing or len(frame) != 3:
        raise ValueError(f"{label} lacks a complete three-case schema: {sorted(missing)}")


def condition_keys(frame: pd.DataFrame, label: str) -> set[tuple[float, float]]:
    """Return three unique physical-condition keys from one terminal input."""
    required = {"df_over_dp", "gas_velocity_m_s"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} lacks condition columns: {sorted(missing)}")
    keys = frame[["df_over_dp", "gas_velocity_m_s"]].drop_duplicates()
    if len(keys) != 3:
        raise ValueError(f"{label} must contain exactly three physical conditions")
    return {
        (float(row.df_over_dp), float(row.gas_velocity_m_s))
        for row in keys.itertuples(index=False)
    }


def require_exact_particle_id_pairing(frame: pd.DataFrame, label: str) -> None:
    """Require complete identity-set equality for a paired summary."""
    required = {
        "particle_id_sets_identical",
        "reference_particle_id_sha256",
        "alternative_particle_id_sha256",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} lacks exact particle-ID evidence: {sorted(missing)}")
    flags = frame["particle_id_sets_identical"]
    normalized = flags.astype(str).str.strip().str.lower()
    reference = frame["reference_particle_id_sha256"].astype(str).str.lower()
    alternative = frame["alternative_particle_id_sha256"].astype(str).str.lower()
    hexadecimal = set("0123456789abcdef")
    valid_hashes = reference.map(
        lambda value: len(value) == 64 and set(value).issubset(hexadecimal)
    ) & alternative.map(
        lambda value: len(value) == 64 and set(value).issubset(hexadecimal)
    )
    if (
        not normalized.eq("true").all()
        or not valid_hashes.all()
        or not reference.eq(alternative).all()
    ):
        raise ValueError(f"{label} does not prove exact particle-ID pairing")


def require_paired_summary(frame: pd.DataFrame, label: str) -> None:
    """Require the predeclared roles and common 0.04 s comparison horizon."""
    require_columns(
        frame,
        {
            "df_over_dp",
            "gas_velocity_m_s",
            "predeclared_role",
            "delta_event_fraction",
            "relative_rmst_change",
            "relative_rmst_change_lower_endpoint",
            "relative_rmst_change_upper_endpoint",
            "max_abs_relative_rmst_change",
        },
        label,
    )
    if set(frame["predeclared_role"].astype(str)) != EXPECTED_ROLES:
        raise ValueError(f"{label} does not contain the three predeclared roles")
    require_exact_particle_id_pairing(frame, label)
    horizon_columns = [
        column
        for column in frame.columns
        if column == "comparison_horizon_s"
        or column.startswith("comparison_horizon_s_")
    ]
    if not horizon_columns:
        raise ValueError(f"{label} lacks a comparison horizon")
    for column in horizon_columns:
        horizon = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(horizon).all() or not np.allclose(
            horizon, COMPARISON_HORIZON_S, atol=1.0e-12, rtol=0.0
        ):
            raise ValueError(f"{label} is not evaluated at the common 0.04 s horizon")
    endpoints = frame[
        ["relative_rmst_change_lower_endpoint", "relative_rmst_change_upper_endpoint"]
    ].apply(pd.to_numeric, errors="coerce")
    stored_bound = pd.to_numeric(
        frame["max_abs_relative_rmst_change"], errors="coerce"
    )
    recomputed_bound = endpoints.abs().max(axis=1)
    if (
        endpoints.isna().any().any()
        or stored_bound.isna().any()
        or not np.allclose(
            stored_bound.to_numpy(dtype=float),
            recomputed_bound.to_numpy(dtype=float),
            atol=1.0e-12,
            rtol=0.0,
        )
    ):
        raise ValueError(f"{label} RMST endpoint bound does not close")


def require_landmark_summary(
    frame: pd.DataFrame,
    label: str,
    reference_label: str,
    alternative_label: str,
) -> None:
    """Require seven paired trajectory metrics at each of three conditions."""
    required = {
        "df_over_dp",
        "gas_velocity_m_s",
        "predeclared_role",
        "reference_label",
        "alternative_label",
        "landmark_target_age_s",
        "landmark_observed_age_s",
        "metric",
        "paired_particle_count",
        "particle_id_sets_identical",
        "reference_particle_id_sha256",
        "alternative_particle_id_sha256",
        "observed",
        "ci95_lower",
        "ci95_upper",
        "mean_observed",
        "mean_ci95_lower",
        "mean_ci95_upper",
    }
    missing = required.difference(frame.columns)
    if missing or len(frame) != 21:
        raise ValueError(f"{label} lacks a complete landmark schema: {sorted(missing)}")
    if frame[["df_over_dp", "gas_velocity_m_s"]].drop_duplicates().shape[0] != 3:
        raise ValueError(f"{label} must contain three matched conditions")
    if set(frame["predeclared_role"].astype(str)) != EXPECTED_ROLES:
        raise ValueError(f"{label} does not contain the three predeclared roles")
    if set(frame["reference_label"].astype(str)) != {reference_label}:
        raise ValueError(f"{label} has the wrong reference-model label")
    if set(frame["alternative_label"].astype(str)) != {alternative_label}:
        raise ValueError(f"{label} has the wrong alternative-model label")
    if not pd.to_numeric(frame["paired_particle_count"], errors="coerce").eq(3000).all():
        raise ValueError(f"{label} must contain 3000 paired particle IDs per metric")
    require_exact_particle_id_pairing(frame, label)
    per_condition = frame.groupby(["df_over_dp", "gas_velocity_m_s"], sort=False)
    for age_column in ("landmark_target_age_s", "landmark_observed_age_s"):
        if not per_condition[age_column].nunique(dropna=False).eq(1).all():
            raise ValueError(f"{label} has inconsistent {age_column} within a condition")


def require_common_landmark_ages(landmarks: list[pd.DataFrame]) -> None:
    """Require every model branch to compare paths at the same saved particle age."""
    reference: dict[tuple[float, float], tuple[float, float]] | None = None
    for frame, (label, *_style) in zip(landmarks, MODELS):
        ages = (
            frame[
                [
                    "df_over_dp",
                    "gas_velocity_m_s",
                    "landmark_target_age_s",
                    "landmark_observed_age_s",
                ]
            ]
            .drop_duplicates()
            .sort_values(["df_over_dp", "gas_velocity_m_s"])
        )
        current = {
            (float(row.df_over_dp), float(row.gas_velocity_m_s)): (
                float(row.landmark_target_age_s),
                float(row.landmark_observed_age_s),
            )
            for row in ages.itertuples(index=False)
        }
        if reference is None:
            reference = current
            continue
        if current.keys() != reference.keys() or any(
            not np.allclose(current[key], reference[key], atol=1.0e-12, rtol=0.0)
            for key in reference
        ):
            raise ValueError(f"{label} does not use the common landmark ages")


def condition_labels(frame: pd.DataFrame) -> list[str]:
    """Return compact size-ratio and velocity labels in a stable order."""
    return [
        f"{ratio:g}, {velocity:g}"
        for ratio, velocity in zip(frame["df_over_dp"], frame["gas_velocity_m_s"])
    ]


def sorted_conditions(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort the three predeclared model-sensitivity conditions consistently."""
    return frame.sort_values(["df_over_dp", "gas_velocity_m_s"]).reset_index(drop=True)


def configure_style() -> None:
    """Apply color-first Powder Technology figure settings."""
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
            "savefig.bbox": "tight",
        }
    )


def errorbar_panel(
    axis,
    frame: pd.DataFrame,
    *,
    prefix: str,
    ylabel: str,
    color: str,
    marker: str,
) -> None:
    """Plot particle-level median and 10th--90th percentile ranges."""
    frame = sorted_conditions(frame)
    x = np.arange(len(frame))
    median = frame[f"{prefix}_median"].to_numpy(dtype=float)
    low = frame[f"{prefix}_q10"].to_numpy(dtype=float)
    high = frame[f"{prefix}_q90"].to_numpy(dtype=float)
    axis.errorbar(
        x,
        median,
        yerr=np.vstack((median - low, high - median)),
        color=color,
        marker=marker,
        markerfacecolor="white",
        capsize=3,
        linestyle="none",
    )
    axis.set_xticks(x, condition_labels(frame))
    axis.set_xlabel(r"$(d_f/d_p,\ u_g\ [\mathrm{m\,s^{-1}}])$")
    axis.set_ylabel(ylabel)


def landmark_panel(
    axis,
    landmarks: list[pd.DataFrame],
    *,
    metric: str,
    value_column: str,
    lower_column: str,
    upper_column: str,
    scale: float,
    ylabel: str,
) -> None:
    """Plot paired common-age differences for all three model alternatives."""
    offsets = (-0.12, 0.0, 0.12)
    base_x = np.arange(3, dtype=float)
    labels: list[str] | None = None
    for frame, (label, color, marker, linestyle), offset in zip(
        landmarks, MODELS, offsets
    ):
        selected = sorted_conditions(frame.loc[frame["metric"].eq(metric)].copy())
        if len(selected) != 3:
            raise ValueError(f"{label} lacks three landmark values for {metric}")
        values = scale * selected[value_column].to_numpy(dtype=float)
        low = scale * selected[lower_column].to_numpy(dtype=float)
        high = scale * selected[upper_column].to_numpy(dtype=float)
        axis.errorbar(
            base_x + offset,
            values,
            yerr=np.vstack((values - low, high - values)),
            color=color,
            marker=marker,
            markerfacecolor="white",
            linestyle=linestyle,
            linewidth=1.0,
            capsize=2.5,
            label=label,
        )
        labels = condition_labels(selected)
    axis.axhline(0.0, color="#4A4A4A", linewidth=0.75)
    axis.set_xticks(base_x, labels)
    axis.set_xlabel(r"$(d_f/d_p,\ u_g\ [\mathrm{m\,s^{-1}}])$")
    axis.set_ylabel(ylabel)


def plot_summary(
    finite_terms: pd.DataFrame,
    vector_terms: pd.DataFrame,
    motion: pd.DataFrame,
    paired: list[pd.DataFrame],
    landmarks: list[pd.DataFrame],
    out_base: Path,
) -> dict[str, float]:
    """Plot endpoint, force and common-age mechanisms in nine linked panels."""
    term_keys = {"df_over_dp", "gas_velocity_m_s"}
    require_columns(
        finite_terms,
        term_keys
        | {
            "correction_in_bed_q10",
            "correction_in_bed_median",
            "correction_in_bed_q90",
        },
        "finite-Re terms",
    )
    require_columns(
        vector_terms,
        term_keys
        | {
            "transverse_to_axial_drag_in_bed_q10",
            "transverse_to_axial_drag_in_bed_median",
            "transverse_to_axial_drag_in_bed_q90",
        },
        "vector-drag terms",
    )
    require_columns(
        motion,
        term_keys
        | {
            "bed_q95_displacement_over_dp",
            "bed_max_displacement_over_dp",
        },
        "dynamic-bed motion",
    )
    for frame, (label, *_style) in zip(paired, MODELS):
        require_paired_summary(frame, label)
    if len(landmarks) != len(MODELS):
        raise ValueError("Three model-form landmark summaries are required")
    landmark_labels = (
        ("Axial Stokes", "Schiller--Naumann"),
        ("Axial Stokes", "Full-vector Stokes"),
        ("Frozen bed", "Dynamic bed"),
    )
    for frame, (label, *_style), (reference, alternative) in zip(
        landmarks, MODELS, landmark_labels
    ):
        require_landmark_summary(frame, label, reference, alternative)
    require_common_landmark_ages(landmarks)

    named_inputs = {
        "finite-Re terms": finite_terms,
        "vector-drag terms": vector_terms,
        "dynamic-bed motion": motion,
        **{f"{label} paired": frame for frame, (label, *_rest) in zip(paired, MODELS)},
        **{
            f"{label} landmarks": frame
            for frame, (label, *_rest) in zip(landmarks, MODELS)
        },
    }
    expected_conditions = condition_keys(finite_terms, "finite-Re terms")
    for label, frame in named_inputs.items():
        if condition_keys(frame, label) != expected_conditions:
            raise ValueError(f"{label} does not match the common physical conditions")

    configure_style()
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.55), constrained_layout=True)
    errorbar_panel(
        axes[0, 0],
        finite_terms,
        prefix="correction_in_bed",
        ylabel="Schiller--Naumann correction",
        color="#D55E00",
        marker="o",
    )
    axes[0, 0].axhline(1.0, color="#7B8491", linestyle=":", linewidth=0.9)
    errorbar_panel(
        axes[0, 1],
        vector_terms,
        prefix="transverse_to_axial_drag_in_bed",
        ylabel=r"Drag-component ratio, $F_\perp/|F_x|$",
        color="#009E73",
        marker="s",
    )
    motion = sorted_conditions(motion)
    x = np.arange(len(motion))
    axes[0, 2].plot(
        x,
        motion["bed_q95_displacement_over_dp"].to_numpy(dtype=float),
        color="#2F5597",
        marker="o",
        label="95th percentile",
    )
    axes[0, 2].plot(
        x,
        motion["bed_max_displacement_over_dp"].to_numpy(dtype=float),
        color="#E69F00",
        marker="^",
        linestyle="--",
        markerfacecolor="white",
        label="Maximum",
    )
    axes[0, 2].set_yscale("log")
    axes[0, 2].set_xticks(x, condition_labels(motion))
    axes[0, 2].set_xlabel(r"$(d_f/d_p,\ u_g\ [\mathrm{m\,s^{-1}}])$")
    axes[0, 2].set_ylabel(r"Bed displacement, $\Delta/d_p$")
    axes[0, 2].legend(fontsize=8)

    for frame, (label, color, marker, linestyle) in zip(paired, MODELS):
        frame = sorted_conditions(frame)
        axes[1, 0].plot(
            x,
            frame["delta_event_fraction"].to_numpy(dtype=float),
            color=color,
            marker=marker,
            linestyle=linestyle,
            markerfacecolor="white",
            label=label,
        )
        axes[1, 1].plot(
            x,
            100.0 * frame["relative_rmst_change"].to_numpy(dtype=float),
            color=color,
            marker=marker,
            linestyle=linestyle,
            markerfacecolor="white",
        )
        axes[1, 2].scatter(
            frame["delta_event_fraction"].to_numpy(dtype=float),
            100.0 * frame["relative_rmst_change"].to_numpy(dtype=float),
            color=color,
            marker=marker,
            facecolors="white",
            linewidths=1.1,
            label=label,
        )
    for bound in (-0.05, 0.05):
        axes[1, 0].axhline(bound, color="#7B8491", linestyle=":", linewidth=0.9)
        axes[1, 2].axvline(bound, color="#7B8491", linestyle=":", linewidth=0.9)
    for bound in (-15.0, 15.0):
        axes[1, 1].axhline(bound, color="#7B8491", linestyle=":", linewidth=0.9)
        axes[1, 2].axhline(bound, color="#7B8491", linestyle=":", linewidth=0.9)
    axes[1, 0].axhline(0.0, color="#4A4A4A", linewidth=0.75)
    axes[1, 1].axhline(0.0, color="#4A4A4A", linewidth=0.75)
    axes[1, 0].set_xticks(x, condition_labels(sorted_conditions(paired[0])))
    axes[1, 1].set_xticks(x, condition_labels(sorted_conditions(paired[0])))
    axes[1, 0].set_xlabel(r"$(d_f/d_p,\ u_g\ [\mathrm{m\,s^{-1}}])$")
    axes[1, 1].set_xlabel(r"$(d_f/d_p,\ u_g\ [\mathrm{m\,s^{-1}}])$")
    axes[1, 0].set_ylabel(r"Change in $\mathit{BTC}$")
    axes[1, 1].set_ylabel("Relative RMST change (%)")
    axes[1, 2].set_xlabel(r"Change in $\mathit{BTC}$")
    axes[1, 2].set_ylabel("Relative RMST change (%)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 2].legend(fontsize=8)

    landmark_panel(
        axes[2, 0],
        landmarks,
        metric="landmark_net_axial_displacement_m",
        value_column="observed",
        lower_column="ci95_lower",
        upper_column="ci95_upper",
        scale=1000.0,
        ylabel="Axial-advance difference (mm)",
    )
    landmark_panel(
        axes[2, 1],
        landmarks,
        metric="landmark_sampled_transverse_to_axial_path",
        value_column="observed",
        lower_column="ci95_lower",
        upper_column="ci95_upper",
        scale=1.0,
        ylabel="Path-ratio difference",
    )
    landmark_panel(
        axes[2, 2],
        landmarks,
        metric="landmark_sampled_bed_proximity_fraction",
        value_column="mean_observed",
        lower_column="mean_ci95_lower",
        upper_column="mean_ci95_upper",
        scale=100.0,
        ylabel="Bed-proximity difference (percentage points)",
    )
    axes[2, 0].legend(fontsize=8, ncol=1)
    for index, axis in enumerate(axes.flat):
        axis.text(
            0.0,
            1.02,
            f"({chr(97 + index)})",
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            clip_on=False,
        )
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out_base.with_suffix(f".{suffix}"), **kwargs)
    plt.close(fig)
    all_btc = np.concatenate(
        [frame["delta_event_fraction"].to_numpy(dtype=float) for frame in paired]
    )
    all_rmst = np.concatenate(
        [frame["relative_rmst_change"].to_numpy(dtype=float) for frame in paired]
    )
    all_rmst_endpoint_bounds = np.concatenate(
        [
            frame["max_abs_relative_rmst_change"].to_numpy(dtype=float)
            for frame in paired
        ]
    )
    return {
        "max_abs_delta_btc": float(np.max(np.abs(all_btc))),
        "max_abs_relative_rmst_change_point_estimate": float(
            np.max(np.abs(all_rmst))
        ),
        "max_abs_relative_rmst_change_endpoint_bound": float(
            np.max(all_rmst_endpoint_bounds)
        ),
        "max_q95_bed_displacement_over_dp": float(
            motion["bed_q95_displacement_over_dp"].max()
        ),
        "max_bed_displacement_over_dp": float(
            motion["bed_max_displacement_over_dp"].max()
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse terminal sensitivity tables and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finite-terms", required=True)
    parser.add_argument("--vector-terms", required=True)
    parser.add_argument("--dynamic-motion", required=True)
    parser.add_argument("--finite-paired", required=True)
    parser.add_argument("--vector-paired", required=True)
    parser.add_argument("--dynamic-paired", required=True)
    parser.add_argument("--finite-landmark", required=True)
    parser.add_argument("--vector-landmark", required=True)
    parser.add_argument("--dynamic-landmark", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Read completed tables and export the combined terminal figure."""
    args = parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    input_paths = {
        name: Path(getattr(args, name)).resolve()
        for name in (
            "finite_terms",
            "vector_terms",
            "dynamic_motion",
            "finite_paired",
            "vector_paired",
            "dynamic_paired",
            "finite_landmark",
            "vector_landmark",
            "dynamic_landmark",
        )
    }
    summary = plot_summary(
        pd.read_csv(input_paths["finite_terms"]),
        pd.read_csv(input_paths["vector_terms"]),
        pd.read_csv(input_paths["dynamic_motion"]),
        [
            pd.read_csv(input_paths["finite_paired"]),
            pd.read_csv(input_paths["vector_paired"]),
            pd.read_csv(input_paths["dynamic_paired"]),
        ],
        [
            pd.read_csv(input_paths["finite_landmark"]),
            pd.read_csv(input_paths["vector_landmark"]),
            pd.read_csv(input_paths["dynamic_landmark"]),
        ],
        out / "terminal_model_form_sensitivity",
    )
    payload = {
        "status": "complete",
        "panel_count": 9,
        "common_age_mechanism_panel_count": 3,
        "common_age_mechanism_metrics": list(LANDMARK_PANEL_METRICS),
        "input_sha256": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in input_paths.items()
        },
        "output_sha256": {
            suffix: sha256(out / f"terminal_model_form_sensitivity.{suffix}")
            for suffix in ("pdf", "eps", "tiff", "png")
        },
        **summary,
    }
    (out / "terminal_model_form_sensitivity.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
