#!/usr/bin/env python3
"""Test whether static inlet geometry predicts terminal deep migration."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_early_cohort_geometry import binary_auc  # noqa: E402
from analyze_delaunay_pore_throats import read_liggghts_centres  # noqa: E402
from analyze_inlet_geometric_selection import (  # noqa: E402
    build_inlet_route_map,
    map_particles_to_inlet_pores,
)

DP_M = 1.0e-3


def parse_args() -> argparse.Namespace:
    """Parse terminal particle tables, route map, bed provenance, and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        required=True,
        help="label=particle_first_passage.csv@df_over_dp",
    )
    parser.add_argument("--route-map", required=True)
    parser.add_argument("--bed-data", required=True)
    parser.add_argument("--expected-bed-sha256", required=True)
    parser.add_argument("--face-resolution", type=int, default=15)
    parser.add_argument("--bed-length", type=float, default=0.045)
    parser.add_argument("--front-depth", type=float, default=0.010)
    parser.add_argument("--deep-depth", type=float, default=0.015)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_case(value: str) -> tuple[str, Path, float]:
    """Parse ``label=table.csv@df_over_dp`` and validate the source table."""
    if "=" not in value or "@" not in value:
        raise ValueError("case must use label=table.csv@df_over_dp syntax")
    label, raw = value.split("=", 1)
    raw_path, raw_ratio = raw.rsplit("@", 1)
    path = Path(raw_path).resolve()
    ratio = float(raw_ratio)
    if not label.strip() or not path.is_file() or ratio <= 0.0:
        raise ValueError(f"invalid case specification: {value}")
    return label.strip(), path, ratio


def verify_route_map_provenance(
    bed_path: Path,
    route_path: Path,
    face_resolution: int,
    bed_length_m: float,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Rebuild the inlet route map and require identity with the supplied table."""
    if face_resolution < 5 or bed_length_m <= 0.0:
        raise ValueError("face resolution >= 5 and positive bed length are required")
    route_map = pd.read_csv(route_path)
    bed_centres = read_liggghts_centres(bed_path)
    regenerated = build_inlet_route_map(
        bed_centres, face_resolution, bed_length_m
    )
    required = {
        "pore_node",
        "x_m",
        "y_m",
        "z_m",
        "widest_route_diameter_over_dp",
    }
    if (
        set(route_map.columns) != required
        or list(regenerated.columns) != list(route_map.columns)
        or regenerated.shape != route_map.shape
    ):
        raise ValueError("route-map schema or shape differs from bed regeneration")
    node_identity = np.array_equal(
        regenerated["pore_node"].to_numpy(dtype=int),
        route_map["pore_node"].to_numpy(dtype=int),
    )
    numeric_columns = ["x_m", "y_m", "z_m", "widest_route_diameter_over_dp"]
    max_abs_difference = max(
        float(
            np.max(
                np.abs(
                    regenerated[column].to_numpy(dtype=float)
                    - route_map[column].to_numpy(dtype=float)
                )
            )
        )
        for column in numeric_columns
    )
    numeric_identity = bool(
        np.allclose(
            regenerated[numeric_columns].to_numpy(dtype=float),
            route_map[numeric_columns].to_numpy(dtype=float),
            rtol=0.0,
            atol=5.0e-15,
        )
    )
    buffer = io.StringIO()
    regenerated.to_csv(buffer, index=False)
    regenerated_sha = hashlib.sha256(buffer.getvalue().encode("utf-8")).hexdigest()
    route_sha = file_sha256(route_path)
    passed = bool(node_identity and numeric_identity and regenerated_sha == route_sha)
    record = {
        "passed": passed,
        "bed_particle_count": len(bed_centres),
        "face_resolution": face_resolution,
        "bed_length_m": bed_length_m,
        "route_row_count": len(route_map),
        "pore_node_identity": node_identity,
        "numeric_identity_atol": 5.0e-15,
        "maximum_absolute_numeric_difference": max_abs_difference,
        "recorded_route_map_sha256": route_sha,
        "regenerated_route_map_sha256": regenerated_sha,
        "byte_serialization_identity": regenerated_sha == route_sha,
    }
    if not passed:
        raise ValueError(f"route map does not regenerate from accepted bed: {record}")
    return route_map, record


def load_and_map_case(
    label: str,
    path: Path,
    df_over_dp: float,
    route_map: pd.DataFrame,
    front_depth_m: float,
    deep_depth_m: float,
) -> pd.DataFrame:
    """Map first saved transverse positions to static inlet-route descriptors."""
    particles = pd.read_csv(path)
    required = {
        "particle_id",
        "first_observed_x_m",
        "first_observed_y_m",
        "first_observed_z_m",
        "net_axial_displacement_m",
    }
    if not required.issubset(particles) or particles[list(required)].isna().any().any():
        raise ValueError(f"incomplete terminal particle table: {path}")
    work = particles.rename(
        columns={
            "first_observed_y_m": "initial_y_m",
            "first_observed_z_m": "initial_z_m",
        }
    ).copy()
    work["ever_entered"] = True
    mapped = map_particles_to_inlet_pores(work, route_map, df_over_dp)
    mapped["case"] = label
    mapped["df_over_dp"] = df_over_dp
    mapped["terminal_x_m"] = (
        mapped["first_observed_x_m"] + mapped["net_axial_displacement_m"]
    )
    mapped["reached_front_depth"] = mapped["terminal_x_m"] >= front_depth_m
    mapped["reached_deep_depth"] = mapped["terminal_x_m"] >= deep_depth_m
    mapped["depth_class"] = np.select(
        [
            mapped["terminal_x_m"] >= deep_depth_m,
            mapped["terminal_x_m"] >= front_depth_m,
        ],
        [f">= {deep_depth_m * 1e3:g} mm", f"{front_depth_m * 1e3:g}-{deep_depth_m * 1e3:g} mm"],
        default=f"< {front_depth_m * 1e3:g} mm",
    )
    return mapped


def outcome_metrics(
    group: pd.DataFrame,
    outcome_column: str,
    eligible: pd.Series | None = None,
) -> dict[str, float | int | str]:
    """Return descriptive discrimination metrics for one binary depth outcome."""
    subset = group if eligible is None else group.loc[eligible]
    outcome = subset[outcome_column].astype(bool).to_numpy()
    if outcome.sum() == 0 or (~outcome).sum() == 0:
        raise ValueError(f"{outcome_column} requires both outcome classes")
    distance = subset["nearest_inlet_pore_distance_over_dp"].to_numpy(float)
    capacity = subset["route_capacity_over_fine_diameter"].to_numpy(float)
    positives = subset.loc[outcome]
    negatives = subset.loc[~outcome]
    count = int(outcome.sum())

    def top_overlap(column: str, ascending: bool) -> tuple[int, float, float]:
        selected = set(
            subset.sort_values(column, ascending=ascending)
            .head(count)["particle_id"]
            .astype(int)
        )
        actual = set(positives["particle_id"].astype(int))
        overlap = len(selected & actual)
        expected = count * count / len(subset)
        enrichment = overlap / expected if expected else np.nan
        return overlap, expected, enrichment

    alignment_overlap, alignment_expected, alignment_enrichment = top_overlap(
        "nearest_inlet_pore_distance_over_dp", True
    )
    capacity_overlap, capacity_expected, capacity_enrichment = top_overlap(
        "route_capacity_over_fine_diameter", False
    )
    return {
        "eligible_particles": int(len(subset)),
        "positive_particles": count,
        "positive_fraction": float(outcome.mean()),
        "alignment_auc": binary_auc(-distance, outcome),
        "route_capacity_auc": binary_auc(capacity, outcome),
        "positive_alignment_median_over_dp": float(
            positives["nearest_inlet_pore_distance_over_dp"].median()
        ),
        "negative_alignment_median_over_dp": float(
            negatives["nearest_inlet_pore_distance_over_dp"].median()
        ),
        "alignment_median_difference_positive_minus_negative_over_dp": float(
            positives["nearest_inlet_pore_distance_over_dp"].median()
            - negatives["nearest_inlet_pore_distance_over_dp"].median()
        ),
        "positive_route_capacity_median_over_df": float(
            positives["route_capacity_over_fine_diameter"].median()
        ),
        "negative_route_capacity_median_over_df": float(
            negatives["route_capacity_over_fine_diameter"].median()
        ),
        "route_capacity_median_difference_positive_minus_negative_over_df": float(
            positives["route_capacity_over_fine_diameter"].median()
            - negatives["route_capacity_over_fine_diameter"].median()
        ),
        "best_alignment_overlap": alignment_overlap,
        "best_alignment_overlap_expected_random": alignment_expected,
        "best_alignment_overlap_enrichment": alignment_enrichment,
        "best_capacity_overlap": capacity_overlap,
        "best_capacity_overlap_expected_random": capacity_expected,
        "best_capacity_overlap_enrichment": capacity_enrichment,
    }


def summarize_cases(mapped: pd.DataFrame) -> pd.DataFrame:
    """Summarize front reach, deep reach, and conditional deep progression."""
    rows: list[dict[str, object]] = []
    for label, group in mapped.groupby("case", sort=False):
        definitions = (
            ("reach_front", "reached_front_depth", None),
            ("reach_deep", "reached_deep_depth", None),
            (
                "front_to_deep",
                "reached_deep_depth",
                group["reached_front_depth"].astype(bool),
            ),
        )
        for outcome_name, outcome_column, eligible in definitions:
            row: dict[str, object] = {
                "case": label,
                "df_over_dp": float(group["df_over_dp"].iloc[0]),
                "outcome": outcome_name,
            }
            row.update(outcome_metrics(group, outcome_column, eligible))
            rows.append(row)
    return pd.DataFrame(rows)


def format_case_label(case: str) -> str:
    """Format a compact case ID as a publication-style mathematical label."""
    match = re.fullmatch(r"df([0-9]+p[0-9]+)_ug([0-9]+p[0-9]+)", case)
    if match is None:
        return case
    ratio = match.group(1).replace("p", ".")
    velocity = match.group(2).replace("p", ".")
    return rf"$d_f/d_p={ratio}$, $u_g={velocity}$ m/s"


def plot_results(mapped: pd.DataFrame, metrics: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Create a color, print-compatible four-panel mechanism figure."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    colors = ["#0072B2", "#D55E00"]
    hatches = ["///", "\\\\\\"]
    cases = list(mapped["case"].drop_duplicates())
    outcomes = ["reach_front", "reach_deep", "front_to_deep"]
    outcome_labels = ["Reach 10 mm", "Reach 15 mm", "10 to 15 mm"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.1), constrained_layout=True)

    for axis, metric, ylabel in (
        (axes[0, 0], "alignment_auc", "Initial-alignment AUC"),
        (axes[0, 1], "route_capacity_auc", "Static-route-capacity AUC"),
    ):
        x = np.arange(len(outcomes), dtype=float)
        width = 0.34
        for index, case in enumerate(cases):
            subset = metrics.set_index(["case", "outcome"]).loc[case]
            bars = axis.bar(
                x + (index - 0.5) * width,
                subset.loc[outcomes, metric],
                width,
                color=colors[index],
                edgecolor="black",
                linewidth=0.55,
                label=format_case_label(case),
            )
            for patch in bars:
                patch.set_hatch(hatches[index])
        axis.axhline(0.5, color="0.35", linewidth=0.9, linestyle="--")
        axis.set_xticks(x, outcome_labels)
        axis.set_ylim(0.0, 0.7)
        axis.set_ylabel(ylabel)

    classes = list(mapped["depth_class"].drop_duplicates())
    class_order = sorted(
        classes,
        key=lambda value: (
            0 if value.startswith("<") else 1 if "-" in value else 2
        ),
    )
    x = np.arange(len(class_order), dtype=float)
    width = 0.32
    for index, case in enumerate(cases):
        case_data = mapped[mapped["case"] == case]
        positions = x + (index - 0.5) * width
        values = [
            case_data.loc[
                case_data["depth_class"] == depth_class,
                "nearest_inlet_pore_distance_over_dp",
            ].to_numpy()
            for depth_class in class_order
        ]
        boxes = axes[1, 0].boxplot(
            values,
            positions=positions,
            widths=width * 0.78,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.0},
            whiskerprops={"linewidth": 0.75},
            capprops={"linewidth": 0.75},
            boxprops={"linewidth": 0.75},
        )
        for patch in boxes["boxes"]:
            patch.set_facecolor(colors[index])
            patch.set_hatch(hatches[index])
    axes[1, 0].set_xticks(x, class_order)
    axes[1, 0].set_ylabel(r"Nearest inlet-cell distance, $\delta_{\rm in}/d_p$")

    conditional = metrics[metrics["outcome"] == "front_to_deep"]
    bars = axes[1, 1].bar(
        np.arange(len(cases)),
        conditional["positive_fraction"],
        color=colors,
        edgecolor="black",
        linewidth=0.55,
    )
    for patch, hatch in zip(bars, hatches):
        patch.set_hatch(hatch)
    axes[1, 1].set_xticks(
        np.arange(len(cases)), [format_case_label(case) for case in cases]
    )
    axes[1, 1].set_ylabel("Conditional 10-to-15 mm progression")
    axes[1, 1].set_ylim(0.0, max(0.15, conditional["positive_fraction"].max() * 1.3))

    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper right")
    for label, axis in zip(("(a)", "(b)", "(c)", "(d)"), axes.flat):
        axis.text(
            0.02,
            0.98,
            label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
        )
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(width=0.75)
    outputs: list[Path] = []
    for suffix in ("pdf", "eps", "png", "tiff"):
        path = out_dir / f"terminal_deep_geometry.{suffix}"
        kwargs: dict[str, object] = {"bbox_inches": "tight"}
        if suffix in {"png", "tiff"}:
            kwargs["dpi"] = 500
        fig.savefig(path, **kwargs)
        outputs.append(path)
    plt.close(fig)
    return outputs


def main() -> None:
    """Run provenance-checked terminal-depth geometry analysis."""
    args = parse_args()
    front_depth = float(args.front_depth)
    deep_depth = float(args.deep_depth)
    if front_depth <= 0.0 or deep_depth <= front_depth:
        raise ValueError("depths must satisfy 0 < front-depth < deep-depth")
    bed_path = Path(args.bed_data).resolve()
    route_path = Path(args.route_map).resolve()
    if not bed_path.is_file() or not route_path.is_file():
        raise FileNotFoundError("bed data and route map must exist")
    bed_hash = file_sha256(bed_path)
    if bed_hash != args.expected_bed_sha256.lower():
        raise ValueError(
            f"bed SHA-256 mismatch: expected {args.expected_bed_sha256}, got {bed_hash}"
        )
    route_map, route_provenance = verify_route_map_provenance(
        bed_path,
        route_path,
        int(args.face_resolution),
        float(args.bed_length),
    )
    cases = [parse_case(value) for value in args.case]
    mapped = pd.concat(
        [
            load_and_map_case(
                label,
                path,
                ratio,
                route_map,
                front_depth,
                deep_depth,
            )
            for label, path, ratio in cases
        ],
        ignore_index=True,
    )
    metrics = summarize_cases(mapped)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    particle_output = out_dir / "terminal_deep_geometry_particles.csv"
    metrics_output = out_dir / "terminal_deep_geometry_metrics.csv"
    mapped.to_csv(particle_output, index=False)
    metrics.to_csv(metrics_output, index=False)
    figure_outputs = plot_results(mapped, metrics, out_dir)
    input_paths = [bed_path, route_path, *(path for _, path, _ in cases)]
    output_paths = [particle_output, metrics_output, *figure_outputs]
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_scope": (
            "Descriptive analysis of two completed cases sharing one accepted b401 "
            "bed and one release realization; no particle-level inferential claims."
        ),
        "static_geometry_definition": (
            "Nearest Delaunay inlet-cell centroid and that cell's widest static "
            "bottleneck route to the outlet."
        ),
        "interpretation_boundary": (
            "The proxy does not reconstruct the actual entry pore, transient contacts, "
            "between-frame motion, or the sequence of pore-throat choices."
        ),
        "front_depth_m": front_depth,
        "deep_depth_m": deep_depth,
        "accepted_bed_sha256": bed_hash,
        "route_map_regeneration": route_provenance,
        "input_sha256": {str(path): file_sha256(path) for path in input_paths},
        "case_metrics": metrics.to_dict(orient="records"),
        "output_sha256": {path.name: file_sha256(path) for path in output_paths},
    }
    summary_path = out_dir / "terminal_deep_geometry_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
