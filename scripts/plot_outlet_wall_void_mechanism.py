#!/usr/bin/env python3
"""Plot formal outlet crossing locations against the clean-bed void geometry."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from analyze_outlet_wall_void_area_enrichment import read_liggghts_spheres


NAVY = "#2F5597"
SKY = "#56B4E9"
TEAL = "#009E73"
AMBER = "#E69F00"
VERMILION = "#D55E00"
INK = "#24303B"
PALE_VOID = "#EAF4F8"
BED_SOLID = "#747B83"


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_style() -> None:
    """Apply the manuscript figure style."""

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "legend.frameon": False,
            "axes.grid": False,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def outlet_void_mask(
    spheres: np.ndarray,
    *,
    outlet_plane_m: float,
    width_m: float,
    height_m: float,
    fine_radius_m: float,
    resolution_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Rasterize a centre-accessible outlet mask for visualization."""

    accessible_width = width_m - 2.0 * fine_radius_m
    accessible_height = height_m - 2.0 * fine_radius_m
    ny = int(np.ceil(accessible_width / resolution_m))
    nz = int(np.ceil(accessible_height / resolution_m))
    dy = accessible_width / ny
    dz = accessible_height / nz
    y = fine_radius_m + (np.arange(ny) + 0.5) * dy
    z = fine_radius_m + (np.arange(nz) + 0.5) * dz
    void = np.ones((nz, ny), dtype=bool)

    expanded_radius = spheres[:, 3] + fine_radius_m
    intersects = np.abs(spheres[:, 0] - outlet_plane_m) < expanded_radius
    outlet_spheres = spheres[intersects]
    for x0, y0, z0, radius in outlet_spheres:
        cross_section_radius_sq = (
            (radius + fine_radius_m) ** 2 - (x0 - outlet_plane_m) ** 2
        )
        if cross_section_radius_sq <= 0.0:
            continue
        cross_section_radius = float(np.sqrt(cross_section_radius_sq))
        iy = np.flatnonzero(
            (y >= y0 - cross_section_radius)
            & (y <= y0 + cross_section_radius)
        )
        iz = np.flatnonzero(
            (z >= z0 - cross_section_radius)
            & (z <= z0 + cross_section_radius)
        )
        if len(iy) == 0 or len(iz) == 0:
            continue
        distance_sq = (
            (z[iz, None] - z0) ** 2 + (y[None, iy] - y0) ** 2
        )
        local = void[np.ix_(iz, iy)]
        local &= distance_sq >= cross_section_radius_sq
        void[np.ix_(iz, iy)] = local
    return y, z, void, int(intersects.sum())


def read_formal_events(
    matrix_path: Path,
    provenance_path: Path,
    passage_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Read and validate the 42 resolved baseline events."""

    matrix = pd.read_csv(matrix_path)
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if not (
        len(matrix) == 25
        and matrix["run_id"].nunique() == 25
        and set(matrix["status"]) == {"complete"}
        and provenance.get("case_count") == 35
    ):
        raise ValueError("Formal matrix or synthesis provenance is incomplete")
    crossing = matrix[
        matrix["outlet_crossings_with_resolved_position"] > 0
    ].copy()
    if not (
        len(crossing) == 7
        and int(crossing["outlet_crossings_with_resolved_position"].sum()) == 42
    ):
        raise ValueError("Expected seven crossing runs and 42 resolved events")

    event_tables: list[pd.DataFrame] = []
    source_records: list[dict[str, object]] = []
    for row in crossing.itertuples(index=False):
        source = passage_root / row.run_id / "particle_first_passage.csv"
        if not source.is_file():
            raise FileNotFoundError(source)
        digest = sha256(source)
        expected = provenance["cases"][row.run_id]["artifacts_sha256"][
            "particle_first_passage"
        ]
        if digest != expected:
            raise ValueError(
                f"First-passage digest mismatch for {row.run_id}: {digest}"
            )
        passage = pd.read_csv(source)
        required = {
            "particle_id",
            "first_crossing_time_s",
            "first_crossing_position_resolved",
            "first_crossing_upper_y_m",
            "first_crossing_upper_z_m",
            "first_crossing_particle_radius_m",
            "first_crossing_nearest_confining_wall",
            "first_crossing_nearest_wall_surface_clearance_m",
            "first_crossing_nearest_wall_clearance_over_dp",
            "first_crossing_within_0p5dp_of_any_wall",
            "first_crossing_within_1dp_of_any_wall",
        }
        if not required.issubset(passage.columns):
            raise ValueError(
                f"{source} lacks {sorted(required - set(passage.columns))}"
            )
        resolved = passage[
            passage["first_crossing_position_resolved"].fillna(False).astype(bool)
        ].copy()
        resolved = resolved[
            pd.to_numeric(resolved["first_crossing_time_s"], errors="coerce")
            <= float(row.window_s)
        ].copy()
        expected_count = int(row.outlet_crossings_with_resolved_position)
        if len(resolved) != expected_count:
            raise ValueError(
                f"{row.run_id} has {len(resolved)} rather than "
                f"{expected_count} resolved events"
            )
        resolved.insert(0, "run_id", row.run_id)
        resolved.insert(1, "df_over_dp", float(row.df_over_dp))
        resolved.insert(2, "gas_velocity_m_s", float(row.gas_velocity_m_s))
        resolved["source_particle_first_passage_sha256"] = digest
        event_tables.append(resolved)
        source_records.append(
            {
                "run_id": row.run_id,
                "path": str(source.resolve()),
                "sha256": digest,
                "resolved_events": len(resolved),
            }
        )

    events = pd.concat(event_tables, ignore_index=True)
    if not (
        len(events) == 42
        and int(events["first_crossing_within_0p5dp_of_any_wall"].sum()) == 38
        and int(events["first_crossing_within_1dp_of_any_wall"].sum()) == 40
        and events[["first_crossing_upper_y_m", "first_crossing_upper_z_m"]]
        .notna()
        .all()
        .all()
    ):
        raise ValueError("Formal event totals do not reproduce 38/42 and 40/42")
    source_info: dict[str, object] = {
        "matrix_path": str(matrix_path.resolve()),
        "matrix_sha256": sha256(matrix_path),
        "provenance_path": str(provenance_path.resolve()),
        "provenance_sha256": sha256(provenance_path),
        "particle_first_passage_sources": source_records,
    }
    return matrix, events, source_info


def _band_row(rows: list[dict[str, object]], band_dp: float) -> dict[str, object]:
    return next(row for row in rows if float(row["wall_band_dp"]) == band_dp)


def plot_figure(
    matrix: pd.DataFrame,
    events: pd.DataFrame,
    condition_frame: pd.DataFrame,
    wall_result: dict[str, object],
    directional_primary: pd.DataFrame,
    spheres: np.ndarray,
    out_dir: Path,
    dpi: int,
    release_memory_events: pd.DataFrame | None = None,
    release_memory_result: dict[str, object] | None = None,
    multiframe_result: dict[str, object] | None = None,
) -> dict[str, object]:
    """Create the mechanism figure and export all journal formats."""

    width_m = float(matrix["profile_domain_y_m"].iloc[0])
    height_m = float(matrix["profile_domain_z_m"].iloc[0])
    bed_diameter_m = float(matrix["actual_bed_particle_diameter_m"].iloc[0])
    outlet_plane_m = float(wall_result["outlet_plane_m"])
    representative_diameter_m = 2.0e-5
    visual_resolution_m = 1.0e-5
    y, z, void, intersecting_count = outlet_void_mask(
        spheres,
        outlet_plane_m=outlet_plane_m,
        width_m=width_m,
        height_m=height_m,
        fine_radius_m=representative_diameter_m / 2.0,
        resolution_m=visual_resolution_m,
    )

    configure_style()
    if release_memory_events is None:
        fig, axes = plt.subplots(
            1,
            3,
            figsize=(7.25, 3.20),
            constrained_layout=True,
            gridspec_kw={"width_ratios": [1.16, 0.86, 0.98]},
        )
        axes = np.asarray(axes).ravel()
    else:
        fig = plt.figure(figsize=(7.25, 6.35), constrained_layout=True)
        outer = fig.add_gridspec(
            2,
            2,
            width_ratios=[1.08, 0.92],
            height_ratios=[1.0, 1.0],
        )
        axes = [
            fig.add_subplot(outer[0, 0]),
            fig.add_subplot(outer[0, 1]),
            fig.add_subplot(outer[1, 0]),
        ]
        if multiframe_result is None:
            axes.append(fig.add_subplot(outer[1, 1]))
        else:
            right_lower = outer[1, 1].subgridspec(
                2, 1, height_ratios=[1.28, 0.72], hspace=0.34
            )
            axes.extend(
                [
                    fig.add_subplot(right_lower[0, 0]),
                    fig.add_subplot(right_lower[1, 0]),
                ]
            )
        axes = np.asarray(axes, dtype=object)

    ax = axes[0]
    image = np.where(void, 0, 1)
    extent = [
        (y[0] - (y[1] - y[0]) / 2.0) * 1.0e3,
        (y[-1] + (y[1] - y[0]) / 2.0) * 1.0e3,
        (z[0] - (z[1] - z[0]) / 2.0) * 1.0e3,
        (z[-1] + (z[1] - z[0]) / 2.0) * 1.0e3,
    ]
    ax.imshow(
        image,
        origin="lower",
        extent=extent,
        interpolation="nearest",
        cmap=ListedColormap([PALE_VOID, BED_SOLID]),
        vmin=0,
        vmax=1,
        rasterized=True,
        aspect="equal",
    )
    wall_band_mm = bed_diameter_m * 1.0e3
    ax.add_patch(
        Rectangle(
            (0.0, 0.0),
            width_m * 1.0e3,
            height_m * 1.0e3,
            fill=False,
            edgecolor=AMBER,
            linewidth=1.15,
            linestyle="--",
        )
    )
    ax.add_patch(
        Rectangle(
            (wall_band_mm, wall_band_mm),
            width_m * 1.0e3 - 2.0 * wall_band_mm,
            height_m * 1.0e3 - 2.0 * wall_band_mm,
            fill=False,
            edgecolor=AMBER,
            linewidth=1.15,
            linestyle="--",
        )
    )
    size_values = sorted(events["df_over_dp"].unique())
    colors = dict(zip(size_values, [NAVY, SKY, TEAL, AMBER, VERMILION]))
    for size in size_values:
        subset = events[np.isclose(events["df_over_dp"], size)]
        ax.scatter(
            subset["first_crossing_upper_y_m"] * 1.0e3,
            subset["first_crossing_upper_z_m"] * 1.0e3,
            s=22,
            facecolor=colors[size],
            edgecolor="white",
            linewidth=0.55,
            alpha=1.0,
            label=rf"$d_f/d_p={size:.4g}$",
            zorder=4,
        )
    ax.set_xlim(0.0, width_m * 1.0e3)
    ax.set_ylim(0.0, height_m * 1.0e3)
    ax.set_xlabel("Outlet coordinate, $y$ (mm)")
    ax.set_ylabel("Outlet coordinate, $z$ (mm)")
    ax.legend(
        loc="center",
        bbox_to_anchor=(0.51, 0.51),
        ncol=2,
        fontsize=6.8,
        handletextpad=0.25,
        columnspacing=0.7,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1.0,
    )
    ax.text(
        0.985,
        0.985,
        r"dashed: $1d_p$ wall band",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color="#8A5B00",
        fontsize=7.2,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        zorder=6,
    )

    ax = axes[1]
    primary = {
        float(row["wall_band_dp"]): row for row in wall_result["primary_bands"]
    }
    band_labels = [r"$0.5d_p$", r"$1d_p$"]
    void_fraction = np.array(
        [
            float(primary[band]["clean_bed_accessible_void_area_fraction"])
            for band in (0.5, 1.0)
        ]
    )
    observed_fraction = np.array(
        [float(primary[band]["observed_wall_fraction"]) for band in (0.5, 1.0)]
    )
    enrich = observed_fraction / void_fraction
    y_position = np.array([1.0, 0.0])
    condition_jitter = np.linspace(-0.15, 0.15, 7)
    for band_index, band_dp in enumerate((0.5, 1.0)):
        condition = condition_frame[
            np.isclose(condition_frame["wall_band_dp"], band_dp)
        ].sort_values("run_id")
        if len(condition) != 7:
            raise ValueError(
                f"Expected seven crossing conditions for {band_dp}dp"
            )
        condition_y = y_position[band_index] + condition_jitter
        for y_value, row in zip(
            condition_y, condition.itertuples(index=False)
        ):
            ax.plot(
                [
                    row.clean_bed_accessible_void_area_fraction,
                    row.observed_wall_fraction,
                ],
                [y_value, y_value],
                color="#CDD2D6",
                linewidth=0.65,
                zorder=1,
            )
        ax.scatter(
            condition["clean_bed_accessible_void_area_fraction"],
            condition_y,
            marker="s",
            s=13,
            facecolor="white",
            edgecolor="#8EAAC4",
            linewidth=0.55,
            zorder=2,
        )
        ax.scatter(
            condition["observed_wall_fraction"],
            condition_y,
            marker="o",
            s=13,
            facecolor="white",
            edgecolor="#75B9A4",
            linewidth=0.55,
            zorder=2,
        )
    for y_value, expected, observed in zip(
        y_position, void_fraction, observed_fraction
    ):
        ax.plot(
            [expected, observed],
            [y_value, y_value],
            color="#7A838A",
            linewidth=1.2,
            zorder=1,
        )
    ax.scatter(
        void_fraction,
        y_position,
        marker="s",
        s=55,
        facecolor="#B9D8EA",
        edgecolor=NAVY,
        linewidth=0.9,
        label="Clean-bed accessible void",
        zorder=3,
    )
    ax.scatter(
        observed_fraction,
        y_position,
        marker="o",
        s=55,
        facecolor=TEAL,
        edgecolor="#006B4F",
        linewidth=0.9,
        label="Observed first passages",
        zorder=3,
    )
    for i, (expected, observed, ratio) in enumerate(
        zip(void_fraction, observed_fraction, enrich)
    ):
        ax.text(
            0.5 * (expected + observed),
            y_position[i] + 0.14,
            f"{int(round(observed * 42))}/42; {ratio:.2f}×",
            ha="center",
            va="center",
            fontsize=7.6,
            color=INK,
        )
    ax.set_yticks(y_position, band_labels)
    ax.set_ylim(-0.45, 1.45)
    ax.set_xlim(0.0, 1.02)
    ax.set_xlabel("Fraction of accessible outlet void or first passages")
    ax.set_ylabel("Distance from any confining wall")
    ax.legend(loc="lower center", fontsize=7.2, ncol=1)
    ax.text(
        0.02,
        0.98,
        "thin pairs: 7 crossing conditions",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        color="#626B72",
    )

    ax = axes[2]
    wall_order = ["z_high", "z_low", "y_high", "y_low"]
    wall_labels = [r"$z_{\rm high}$", r"$z_{\rm low}$", r"$y_{\rm high}$", r"$y_{\rm low}$"]
    y_wall = np.arange(len(wall_order), dtype=float)
    for band_dp, color, marker, offset in (
        (0.5, VERMILION, "o", -0.10),
        (1.0, NAVY, "s", 0.10),
    ):
        subset = (
            directional_primary[
                np.isclose(directional_primary["wall_band_dp"], band_dp)
            ]
            .set_index("wall")
            .loc[wall_order]
        )
        values = subset["clean_bed_void_normalized_enrichment"].to_numpy(
            dtype=float
        )
        ax.scatter(
            values,
            y_wall + offset,
            s=31,
            marker=marker,
            facecolor=color,
            edgecolor="white",
            linewidth=0.55,
            label=rf"${band_dp:g}d_p$",
            zorder=3,
        )
        for value, y_value in zip(values, y_wall + offset):
            ax.text(
                value * 1.06,
                y_value,
                f"{value:.1f}×",
                ha="left",
                va="center",
                fontsize=6.7,
                color=color,
            )
    ax.axvline(1.0, color="#7A838A", linewidth=0.8, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlim(0.8, 24.0)
    ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax.set_yticks(y_wall, wall_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Directional enrichment")
    ax.set_ylabel("Nearest confining wall")
    ax.legend(
        loc="center",
        bbox_to_anchor=(0.55, 0.50),
        fontsize=6.8,
        ncol=1,
        handletextpad=0.35,
    )
    ax.text(
        0.02,
        0.98,
        "nearest-wall classes",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        color="#626B72",
    )

    if release_memory_events is not None:
        if release_memory_result is None:
            raise ValueError("Release-memory summary is required with its events")
        ax = axes[3]
        wall_order = ["z_high", "z_low", "y_high", "y_low"]
        wall_labels = [
            r"$z^+$",
            r"$z^-$",
            r"$y^+$",
            r"$y^-$",
        ]
        transition = pd.crosstab(
            release_memory_events["first_saved_nearest_wall"],
            release_memory_events["first_crossing_nearest_confining_wall"],
        ).reindex(index=wall_order, columns=wall_order, fill_value=0)
        values = transition.to_numpy(dtype=int)
        ax.imshow(
            values,
            cmap="Blues",
            vmin=0,
            vmax=max(1, int(values.max())),
            interpolation="nearest",
            aspect=0.85,
        )
        for row_index in range(4):
            for column_index in range(4):
                value = int(values[row_index, column_index])
                ax.text(
                    column_index,
                    row_index,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    color="white" if value > 0.55 * values.max() else INK,
                    weight="bold" if row_index == column_index else "normal",
                )
            ax.add_patch(
                Rectangle(
                    (row_index - 0.5, row_index - 0.5),
                    1.0,
                    1.0,
                    fill=False,
                    edgecolor=VERMILION,
                    linewidth=1.1,
                )
            )
        ax.set_xticks(range(4), wall_labels)
        ax.set_yticks(range(4), wall_labels)
        ax.set_xlabel(
            "Outlet wall; "
            f"{release_memory_result['wall_identity_match_count']}/42 vs "
            f"{release_memory_result['expected_wall_identity_match_count']:.2f} "
            f"({release_memory_result['wall_identity_match_enrichment']:.2f}×)",
            fontsize=6.2,
        )
        ax.set_ylabel("First-saved wall", fontsize=6.2)
        ax.tick_params(axis="both", labelsize=6.2)
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)

    if multiframe_result is not None:
        ax = axes[4]
        top = multiframe_result["top_lid_endpoint"]
        other = multiframe_result["other_endpoint"]
        categories = [
            r"$\geq4$ frames within $1d_p$",
            r"$\geq4$ frames within $1d_f$",
        ]
        top_values = np.array(
            [
                top[
                    "events_with_at_least_4_consecutive_recent_pre_frames_within_1dp"
                ]
                / top["event_count"],
                top[
                    "events_with_at_least_4_consecutive_recent_pre_frames_within_1df"
                ]
                / top["event_count"],
            ],
            dtype=float,
        )
        other_values = np.array(
            [
                other[
                    "events_with_at_least_4_consecutive_recent_pre_frames_within_1dp"
                ]
                / other["event_count"],
                other[
                    "events_with_at_least_4_consecutive_recent_pre_frames_within_1df"
                ]
                / other["event_count"],
            ],
            dtype=float,
        )
        x = np.arange(len(categories), dtype=float)
        width = 0.32
        ax.bar(
            x - width / 2,
            top_values,
            width,
            color=AMBER,
            edgecolor="#8A5B00",
            linewidth=0.65,
            label=r"$z_{\rm high}$ endpoint",
        )
        ax.bar(
            x + width / 2,
            other_values,
            width,
            color="#B9D8EA",
            edgecolor=NAVY,
            linewidth=0.65,
            label="other endpoint",
        )
        count_pairs = [
            (
                int(
                    top[
                        "events_with_at_least_4_consecutive_recent_pre_frames_within_1dp"
                    ]
                ),
                int(top["event_count"]),
                int(
                    other[
                        "events_with_at_least_4_consecutive_recent_pre_frames_within_1dp"
                    ]
                ),
                int(other["event_count"]),
            ),
            (
                int(
                    top[
                        "events_with_at_least_4_consecutive_recent_pre_frames_within_1df"
                    ]
                ),
                int(top["event_count"]),
                int(
                    other[
                        "events_with_at_least_4_consecutive_recent_pre_frames_within_1df"
                    ]
                ),
                int(other["event_count"]),
            ),
        ]
        for index, (top_count, top_total, other_count, other_total) in enumerate(
            count_pairs
        ):
            ax.text(
                index - width / 2,
                max(top_values[index], 0.025) + 0.035,
                f"{top_count}/{top_total}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color="#8A5B00",
            )
            ax.text(
                index + width / 2,
                max(other_values[index], 0.025) + 0.035,
                f"{other_count}/{other_total}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color=NAVY,
            )
        ax.set_xticks(x, categories)
        ax.set_ylim(0.0, 1.08)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_ylabel("Event fraction")
        ax.legend(
            loc="upper right",
            fontsize=6.2,
            ncol=1,
            handlelength=1.0,
            handletextpad=0.35,
        )
    panel_labels = ("(a)", "(b)", "(c)", "(d)", "(e)")[: len(axes)]
    for label, panel in zip(panel_labels, axes):
        panel.text(
            0.0,
            1.035,
            label,
            transform=panel.transAxes,
            ha="left",
            va="bottom",
            weight="bold",
            clip_on=False,
        )
        if label != "(d)":
            panel.spines["top"].set_visible(False)
            panel.spines["right"].set_visible(False)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "open_outlet_wall_void_mechanism"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".eps"))
    fig.savefig(stem.with_suffix(".png"), dpi=dpi)
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=dpi,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)
    return {
        "representative_visualization_fine_diameter_m": representative_diameter_m,
        "visualization_resolution_um": visual_resolution_m * 1.0e6,
        "visualization_outlet_intersecting_bed_spheres": intersecting_count,
        "panel_count": len(axes),
        "figure_stem": str(stem.resolve()),
    }


def analyze_and_plot(
    matrix_path: Path,
    provenance_path: Path,
    wall_result_path: Path,
    bed_path: Path,
    passage_root: Path,
    table_dir: Path,
    figure_dir: Path,
    release_memory_result_path: Path | None = None,
    release_memory_events_path: Path | None = None,
    multiframe_result_path: Path | None = None,
    dpi: int = 500,
) -> dict[str, object]:
    """Validate formal sources, write the event table and generate the figure."""

    matrix, events, source_info = read_formal_events(
        matrix_path, provenance_path, passage_root
    )
    wall_result = json.loads(wall_result_path.read_text(encoding="utf-8"))
    condition_path = wall_result_path.with_name(
        "open_outlet_wall_void_condition_consistency.csv"
    )
    condition_frame = pd.read_csv(condition_path)
    condition_above_reference = condition_frame[
        "condition_enrichment_above_one"
    ].map(lambda value: value is True or str(value).lower() == "true")
    bed_digest = sha256(bed_path)
    if not (
        wall_result.get("status") == "complete"
        and wall_result.get("resolved_events") == 42
        and wall_result.get("matrix_sha256") == sha256(matrix_path)
        and wall_result.get("bed_data_sha256") == bed_digest
        and wall_result.get("primary_resolution_um") == 2.5
        and len(condition_frame) == 14
        and condition_frame["run_id"].nunique() == 7
        and set(condition_frame["wall_band_dp"].astype(float)) == {0.5, 1.0}
        and condition_above_reference.all()
    ):
        raise ValueError("Wall-void result does not match the formal sources")
    spheres = read_liggghts_spheres(bed_path)

    event_columns = [
        "run_id",
        "particle_id",
        "df_over_dp",
        "gas_velocity_m_s",
        "first_crossing_time_s",
        "first_crossing_upper_y_m",
        "first_crossing_upper_z_m",
        "first_crossing_particle_radius_m",
        "first_crossing_nearest_confining_wall",
        "first_crossing_nearest_wall_surface_clearance_m",
        "first_crossing_nearest_wall_clearance_over_dp",
        "first_crossing_within_0p5dp_of_any_wall",
        "first_crossing_within_1dp_of_any_wall",
        "source_particle_first_passage_sha256",
    ]
    event_table = events[event_columns].sort_values(
        ["df_over_dp", "gas_velocity_m_s", "run_id", "particle_id"]
    ).copy()
    numeric_columns = event_table.select_dtypes(include=[np.number]).columns
    event_table[numeric_columns] = event_table[numeric_columns].round(12)
    table_dir.mkdir(parents=True, exist_ok=True)
    event_path = table_dir / "open_outlet_wall_void_first_passage_events.csv"
    event_table.to_csv(event_path, index=False)

    directional_result_path = wall_result_path.with_name(
        "open_outlet_directional_wall_enrichment.json"
    )
    directional_primary_path = wall_result_path.with_name(
        "open_outlet_directional_wall_enrichment_primary.csv"
    )
    directional_result = json.loads(
        directional_result_path.read_text(encoding="utf-8")
    )
    directional_primary = pd.read_csv(directional_primary_path)
    if not (
        directional_result.get("status")
        == "complete_directional_clean_outlet_wall_enrichment"
        and directional_result.get("matrix_sha256") == sha256(matrix_path)
        and directional_result.get("event_table_sha256") == sha256(event_path)
        and directional_result.get("bed_data_sha256") == bed_digest
        and directional_result.get("resolved_events") == 42
        and directional_result.get("primary_resolution_um") == 2.5
        and len(directional_primary) == 8
        and set(directional_primary["wall"]) == {
            "y_low",
            "y_high",
            "z_low",
            "z_high",
        }
        and set(directional_primary["wall_band_dp"].astype(float))
        == {0.5, 1.0}
    ):
        raise ValueError("Directional wall result does not match formal events")

    release_memory_result: dict[str, object] | None = None
    release_memory_events: pd.DataFrame | None = None
    release_memory_binding: dict[str, object] | None = None
    if (release_memory_result_path is None) != (
        release_memory_events_path is None
    ):
        raise ValueError("Both release-memory inputs must be supplied together")
    if release_memory_result_path is not None:
        assert release_memory_events_path is not None
        release_memory_result = json.loads(
            release_memory_result_path.read_text(encoding="utf-8")
        )
        release_memory_events = pd.read_csv(release_memory_events_path)
        event_keys = event_table[
            [
                "run_id",
                "particle_id",
                "first_crossing_nearest_confining_wall",
            ]
        ].sort_values(["run_id", "particle_id"]).reset_index(drop=True)
        memory_keys = release_memory_events[
            [
                "run_id",
                "particle_id",
                "first_crossing_nearest_confining_wall",
            ]
        ].sort_values(["run_id", "particle_id"]).reset_index(drop=True)
        if not (
            release_memory_result.get("status")
            == "complete_first_saved_cross_section_memory"
            and release_memory_result.get("formal_event_count") == 42
            and release_memory_result.get("wall_identity_match_count") == 32
            and release_memory_result.get("event_table_sha256")
            == sha256(event_path)
            and release_memory_result.get("outputs", {})
            .get("events", {})
            .get("sha256")
            == sha256(release_memory_events_path)
            and len(release_memory_events) == 42
            and event_keys.equals(memory_keys)
        ):
            raise ValueError(
                "Release-position memory does not match the formal events"
            )
        release_memory_binding = {
            "result_path": str(release_memory_result_path.resolve()),
            "result_sha256": sha256(release_memory_result_path),
            "events_path": str(release_memory_events_path.resolve()),
            "events_sha256": sha256(release_memory_events_path),
            "rows": len(release_memory_events),
            "finite_source_randomization_tail_probabilities": {
                "upper_z_quartile": release_memory_result[
                    "finite_source_randomization"
                ]["upper_z_quartile"]["exact_one_sided_tail_probability"],
                "wall_identity_match": release_memory_result[
                    "finite_source_randomization"
                ]["wall_identity_match"]["exact_one_sided_tail_probability"],
            },
            "arbitrary_cross_condition_dependence_tail_bounds": {
                "upper_z_quartile": release_memory_result[
                    "finite_source_randomization"
                ]["arbitrary_cross_condition_dependence_bounds"][
                    "upper_z_quartile"
                ]["sharp_maximum_one_sided_tail_probability"],
                "wall_identity_match": release_memory_result[
                    "finite_source_randomization"
                ]["arbitrary_cross_condition_dependence_bounds"][
                    "wall_identity_match"
                ]["sharp_maximum_one_sided_tail_probability"],
            },
        }

    multiframe_result: dict[str, object] | None = None
    multiframe_binding: dict[str, object] | None = None
    if multiframe_result_path is not None:
        multiframe_result = json.loads(
            multiframe_result_path.read_text(encoding="utf-8")
        )
        top = multiframe_result.get("top_lid_endpoint", {})
        other = multiframe_result.get("other_endpoint", {})
        if not (
            multiframe_result.get("status")
            == "complete_saved_frame_top_lid_persistence"
            and multiframe_result.get("formal_event_count") == 42
            and multiframe_result.get("event_table", {}).get("sha256")
            == sha256(event_path)
            and top.get("event_count") == 30
            and other.get("event_count") == 12
            and top.get(
                "events_with_at_least_4_consecutive_recent_pre_frames_within_1dp"
            )
            == 28
            and other.get(
                "events_with_at_least_4_consecutive_recent_pre_frames_within_1dp"
            )
            == 5
            and top.get(
                "events_with_at_least_4_consecutive_recent_pre_frames_within_1df"
            )
            == 0
            and other.get(
                "events_with_at_least_4_consecutive_recent_pre_frames_within_1df"
            )
            == 0
        ):
            raise ValueError(
                "Top-lid multiframe result does not match the formal events"
            )
        multiframe_binding = {
            "path": str(multiframe_result_path.resolve()),
            "sha256": sha256(multiframe_result_path),
            "top_lid_at_least_4_frames_within_1dp": 28,
            "other_wall_at_least_4_frames_within_1dp": 5,
            "top_lid_at_least_4_frames_within_1df": 0,
            "other_wall_at_least_4_frames_within_1df": 0,
            "top_lid_median_consecutive_frames_within_1dp": float(
                top["median_consecutive_recent_pre_frames_within_1dp"]
            ),
            "top_lid_median_span_within_1dp_s": float(
                top["median_consecutive_recent_pre_span_within_1dp_s"]
            ),
        }

    figure_info = plot_figure(
        matrix,
        events,
        condition_frame,
        wall_result,
        directional_primary,
        spheres,
        figure_dir,
        dpi,
        release_memory_events,
        release_memory_result,
        multiframe_result,
    )
    stem = Path(figure_info["figure_stem"])
    outputs = {
        suffix: {
            "path": str(stem.with_suffix(f".{suffix}").resolve()),
            "sha256": sha256(stem.with_suffix(f".{suffix}")),
        }
        for suffix in ("pdf", "eps", "png", "tiff")
    }
    primary_half = _band_row(wall_result["primary_bands"], 0.5)
    primary_one = _band_row(wall_result["primary_bands"], 1.0)
    result: dict[str, object] = {
        "schema_version": 1,
        "status": "complete_formal_baseline_mechanism_figure",
        "scope": (
            "The completed 25-case baseline matrix only; the outlet map contains "
            "the 42 resolved first-passage coordinates from seven crossing runs."
        ),
        **source_info,
        "wall_result_path": str(wall_result_path.resolve()),
        "wall_result_sha256": sha256(wall_result_path),
        "bed_path": str(bed_path.resolve()),
        "bed_sha256": bed_digest,
        "event_table": {
            "path": str(event_path.resolve()),
            "sha256": sha256(event_path),
            "rows": len(event_table),
        },
        "condition_table": {
            "path": str(condition_path.resolve()),
            "sha256": sha256(condition_path),
            "rows": len(condition_frame),
            "crossing_conditions": int(condition_frame["run_id"].nunique()),
        },
        "directional_wall_result": {
            "path": str(directional_result_path.resolve()),
            "sha256": sha256(directional_result_path),
        },
        "directional_wall_primary_table": {
            "path": str(directional_primary_path.resolve()),
            "sha256": sha256(directional_primary_path),
            "rows": len(directional_primary),
        },
        "resolved_events": len(event_table),
        "release_position_memory": release_memory_binding,
        "top_lid_multiframe_persistence": multiframe_binding,
        "events_within_0p5dp": int(
            event_table["first_crossing_within_0p5dp_of_any_wall"].sum()
        ),
        "events_within_1dp": int(
            event_table["first_crossing_within_1dp_of_any_wall"].sum()
        ),
        "clean_bed_void_fraction_0p5dp": float(
            primary_half["clean_bed_accessible_void_area_fraction"]
        ),
        "clean_bed_void_fraction_1dp": float(
            primary_one["clean_bed_accessible_void_area_fraction"]
        ),
        "enrichment_0p5dp": float(
            primary_half["clean_bed_void_normalized_enrichment"]
        ),
        "enrichment_1dp": float(
            primary_one["clean_bed_void_normalized_enrichment"]
        ),
        **figure_info,
        "figure_contract": {
            "core_conclusion": (
                "Outlet direction retains release-position memory and a "
                "persistent bed-particle-scale near-lid pathway, while "
                "endpoint-wall convergence is generic rather than lid-specific."
            ),
            "archetype": (
                "five-panel quantitative mechanism figure"
                if multiframe_result is not None
                else "four-panel quantitative mechanism figure"
            ),
            "panel_map": {
                "a": "outlet void geometry and formal crossings",
                "b": "observed versus accessible-void wall-band fractions",
                "c": "directional clean-bed-void-normalized enrichment",
                "d": "first-saved to outlet nearest-wall transition counts",
                **(
                    {
                        "e": (
                            "four-frame pre-passage persistence at bed- and "
                            "fine-particle scales"
                        )
                    }
                    if multiframe_result is not None
                    else {}
                ),
            },
            "statistical_treatment": (
                "Descriptive event counts, leave-one-condition ranges and exact "
                "finite-source conditional randomization tails, plus sharp "
                "maximum tails over arbitrary cross-condition dependence; all "
                "are reference measures rather than population-level p-values."
            ),
            "reviewer_risk": (
                "Panels d and e use descriptive shared-bed event counts; they "
                "do not imply continuous wall contact, independent particle "
                "replicates or a population probability law."
            ),
        },
        "figure_outputs": outputs,
        "interpretation_scope": (
            "Panel (a) uses a 20 um representative centre-accessible mask at "
            "10 um only for visual legibility. Panel (b) uses the formal "
            "size-specific 2.5 um calculation. Panel (c) partitions that "
            "reference into mutually exclusive nearest-wall classes and shows "
            "that the result is dominated by the z-high lid. When present, "
            "panel (d) shows that endpoint wall identity usually retains the "
            "first-saved identity. When present, panel (e) distinguishes "
            "persistent bed-particle-scale proximity from absent persistent "
            "fine-particle-scale contact. The figure supports release-position "
            "memory followed by a persistent near-lid pathway and outlet "
            "focusing, not an isotropic wall effect, continuous wall-contact "
            "trajectory, local gas-flux field or transient blockage map."
        ),
    }
    result_path = figure_dir / "open_outlet_wall_void_mechanism.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    """Parse explicit formal inputs and output locations."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-table", type=Path, required=True)
    parser.add_argument("--synthesis-provenance", type=Path, required=True)
    parser.add_argument("--wall-result", type=Path, required=True)
    parser.add_argument("--bed-data", type=Path, required=True)
    parser.add_argument("--passage-root", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--release-memory-result", type=Path)
    parser.add_argument("--release-memory-events", type=Path)
    parser.add_argument("--top-lid-multiframe-result", type=Path)
    parser.add_argument("--dpi", type=int, default=500)
    return parser.parse_args()


def main() -> int:
    """Generate the formal mechanism figure and print its compact summary."""

    args = parse_args()
    result = analyze_and_plot(
        args.matrix_table.resolve(),
        args.synthesis_provenance.resolve(),
        args.wall_result.resolve(),
        args.bed_data.resolve(),
        args.passage_root.resolve(),
        args.table_dir.resolve(),
        args.figure_dir.resolve(),
        None
        if args.release_memory_result is None
        else args.release_memory_result.resolve(),
        None
        if args.release_memory_events is None
        else args.release_memory_events.resolve(),
        None
        if args.top_lid_multiframe_result is None
        else args.top_lid_multiframe_result.resolve(),
        dpi=args.dpi,
    )
    print(
        "OUTLET_WALL_VOID_FIGURE_COMPLETE "
        f"events={result['resolved_events']} "
        f"within_1dp={result['events_within_1dp']} "
        f"enrichment_1dp={result['enrichment_1dp']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
