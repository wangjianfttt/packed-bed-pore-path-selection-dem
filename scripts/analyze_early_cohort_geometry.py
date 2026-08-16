#!/usr/bin/env python3
"""Test whether early leading particles are selected by inlet geometry alone."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_inlet_geometric_selection import map_particles_to_inlet_pores  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse source tables, one route map per bed seed, and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-positions", required=True)
    parser.add_argument("--membership", required=True)
    parser.add_argument(
        "--route-map", action="append", required=True, help="bed_seed=route_map.csv"
    )
    parser.add_argument("--reference-time", type=float, default=0.00648)
    parser.add_argument("--df-over-dp", type=float, default=0.0225)
    parser.add_argument("--reference-bed-seed", type=int, default=401)
    parser.add_argument("--reference-release-seed", type=int, default=401)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one input or output file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_route_maps(values: list[str]) -> dict[int, Path]:
    """Parse unique ``bed_seed=path`` route-map specifications."""
    result: dict[int, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("route-map must use bed_seed=path syntax")
        raw_seed, raw_path = value.split("=", 1)
        seed = int(raw_seed)
        path = Path(raw_path).resolve()
        if seed in result or not path.is_file():
            raise ValueError(f"invalid or duplicate route map: {value}")
        result[seed] = path
    return result


def binary_auc(scores: np.ndarray, outcome: np.ndarray) -> float:
    """Return rank-based ROC AUC without fitting a particle-level model."""
    scores = np.asarray(scores, dtype=float)
    outcome = np.asarray(outcome, dtype=bool)
    if len(scores) != len(outcome) or not np.isfinite(scores).all():
        raise ValueError("finite equal-length scores and outcomes are required")
    positive = int(outcome.sum())
    negative = int((~outcome).sum())
    if positive == 0 or negative == 0:
        raise ValueError("both leading and nonleading particles are required")
    ranks = rankdata(scores, method="average")
    rank_sum = float(ranks[outcome].sum())
    return (rank_sum - positive * (positive + 1) / 2.0) / (positive * negative)


def select_reference_membership(
    membership: pd.DataFrame, reference_time_s: float, tolerance: float = 1.0e-12
) -> pd.DataFrame:
    """Select one exact common-age leading cohort and validate its IDs."""
    required = {
        "run_id", "bed_seed", "release_seed", "elapsed_time_s", "particle_id",
        "cohort_size", "in_bed_population",
    }
    if not required.issubset(membership):
        raise ValueError("membership table lacks required columns")
    selected = membership[
        np.isclose(membership["elapsed_time_s"], reference_time_s, atol=tolerance, rtol=0.0)
    ].copy()
    if selected.empty:
        raise ValueError("reference time is absent from membership table")
    for run_id, group in selected.groupby("run_id"):
        expected = int(group["cohort_size"].iloc[0])
        if len(group) != expected or group["particle_id"].duplicated().any():
            raise ValueError(f"incomplete or duplicate leading cohort for {run_id}")
    return selected


def build_mapped_table(
    initial: pd.DataFrame,
    membership: pd.DataFrame,
    route_maps: dict[int, pd.DataFrame],
    reference_time_s: float,
    df_over_dp: float,
) -> pd.DataFrame:
    """Map initial transverse positions and label the common-age leading cohort."""
    required = {
        "run_id", "bed_seed", "release_seed", "particle_id", "initial_y_m", "initial_z_m"
    }
    if not required.issubset(initial) or initial[list(required)].isna().any().any():
        raise ValueError("initial-position table is incomplete")
    selected = select_reference_membership(membership, reference_time_s)
    if set(initial["run_id"].unique()) != set(selected["run_id"].unique()):
        raise ValueError("initial-position and membership run sets differ")
    rows = []
    for run_id, particles in initial.groupby("run_id", sort=True):
        bed_seed = int(particles["bed_seed"].iloc[0])
        if bed_seed not in route_maps:
            raise ValueError(f"missing route map for bed seed {bed_seed}")
        work = particles.copy()
        work["ever_entered"] = True
        mapped = map_particles_to_inlet_pores(work, route_maps[bed_seed], df_over_dp)
        leading_ids = set(
            selected.loc[selected["run_id"] == run_id, "particle_id"].astype(int)
        )
        mapped["leading_cohort"] = mapped["particle_id"].astype(int).isin(leading_ids)
        if int(mapped["leading_cohort"].sum()) != len(leading_ids):
            raise ValueError(f"leading IDs missing from initial positions for {run_id}")
        rows.append(mapped)
    return pd.concat(rows, ignore_index=True)


def summarize_cases(mapped: pd.DataFrame) -> pd.DataFrame:
    """Return case-level geometry contrasts and descriptive discrimination."""
    rows = []
    for run_id, group in mapped.groupby("run_id", sort=True):
        leading = group[group["leading_cohort"]]
        other = group[~group["leading_cohort"]]
        distance = group["nearest_inlet_pore_distance_over_dp"].to_numpy(float)
        capacity = group["route_capacity_over_fine_diameter"].to_numpy(float)
        outcome = group["leading_cohort"].to_numpy(bool)
        best_count = len(leading)
        best_alignment_ids = set(
            group.nsmallest(best_count, "nearest_inlet_pore_distance_over_dp")["particle_id"].astype(int)
        )
        leading_ids = set(leading["particle_id"].astype(int))
        overlap = len(best_alignment_ids & leading_ids)
        expected_overlap = best_count * best_count / len(group)
        rows.append(
            {
                "run_id": run_id,
                "bed_seed": int(group["bed_seed"].iloc[0]),
                "release_seed": int(group["release_seed"].iloc[0]),
                "particle_count": len(group),
                "leading_count": len(leading),
                "leading_distance_median_over_dp": float(leading["nearest_inlet_pore_distance_over_dp"].median()),
                "nonleading_distance_median_over_dp": float(other["nearest_inlet_pore_distance_over_dp"].median()),
                "distance_median_difference_leading_minus_nonleading_over_dp": float(
                    leading["nearest_inlet_pore_distance_over_dp"].median()
                    - other["nearest_inlet_pore_distance_over_dp"].median()
                ),
                "leading_route_capacity_median_over_df": float(leading["route_capacity_over_fine_diameter"].median()),
                "nonleading_route_capacity_median_over_df": float(other["route_capacity_over_fine_diameter"].median()),
                "route_capacity_median_difference_leading_minus_nonleading_over_df": float(
                    leading["route_capacity_over_fine_diameter"].median()
                    - other["route_capacity_over_fine_diameter"].median()
                ),
                "alignment_auc_for_leading": binary_auc(-distance, outcome),
                "route_capacity_auc_for_leading": binary_auc(capacity, outcome),
                "best_alignment_top_cohort_overlap": overlap,
                "best_alignment_overlap_expected_random": expected_overlap,
                "best_alignment_overlap_enrichment": overlap / expected_overlap if expected_overlap else np.nan,
            }
        )
    return pd.DataFrame(rows)


def summarize_groups(
    cases: pd.DataFrame, reference_bed_seed: int, reference_release_seed: int
) -> dict[str, object]:
    """Summarize case-level values separately for release and packing repeats."""
    metrics = [
        "distance_median_difference_leading_minus_nonleading_over_dp",
        "route_capacity_median_difference_leading_minus_nonleading_over_df",
        "alignment_auc_for_leading",
        "route_capacity_auc_for_leading",
        "best_alignment_overlap_enrichment",
    ]
    masks = {
        "release_seed": cases["bed_seed"].astype(int) == reference_bed_seed,
        "packing_seed": cases["release_seed"].astype(int) == reference_release_seed,
    }
    result: dict[str, object] = {}
    for name, mask in masks.items():
        subset = cases[mask]
        result[name] = {
            "case_count": len(subset),
            "metrics": {
                metric: {
                    "median": float(subset[metric].median()),
                    "minimum": float(subset[metric].min()),
                    "maximum": float(subset[metric].max()),
                }
                for metric in metrics
            },
        }
    return result


def plot_cases(cases: pd.DataFrame, out_dir: Path) -> None:
    """Plot case-level geometry contrasts without particle-level error bars."""
    plt.rcParams.update({"font.family": "Arial", "font.size": 8})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True)
    x = np.arange(len(cases))
    colors = np.where(cases["bed_seed"].to_numpy() == 401, "#0072B2", "#D55E00")
    axes[0].scatter(x, cases["distance_median_difference_leading_minus_nonleading_over_dp"], c=colors, s=25, edgecolor="black", linewidth=0.45)
    axes[0].axhline(0.0, color="0.45", lw=0.8, ls="--")
    axes[0].set_ylabel(r"Leading minus others, $\Delta\delta_{in}/d_p$")
    axes[1].scatter(x, cases["alignment_auc_for_leading"], c=colors, s=25, edgecolor="black", linewidth=0.45)
    axes[1].axhline(0.5, color="0.45", lw=0.8, ls="--")
    axes[1].set_ylabel("Initial-alignment AUC")
    axes[2].scatter(x, cases["best_alignment_overlap_enrichment"], c=colors, s=25, edgecolor="black", linewidth=0.45)
    axes[2].axhline(1.0, color="0.45", lw=0.8, ls="--")
    axes[2].set_ylabel("Top-1% overlap / random")
    for label, axis in zip(("(a)", "(b)", "(c)"), axes):
        axis.text(0.02, 0.98, label, transform=axis.transAxes, ha="left", va="top", fontweight="bold")
        axis.set_xticks(x)
        axis.set_xticklabels([f"b{b}/r{r}" for b, r in zip(cases["bed_seed"], cases["release_seed"])], rotation=55, ha="right")
        axis.tick_params(direction="in", width=0.75)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_linewidth(0.75)
        axis.spines["bottom"].set_linewidth(0.75)
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "eps", "png", "tiff"):
        kwargs = {"bbox_inches": "tight"}
        if suffix in {"png", "tiff"}:
            kwargs["dpi"] = 500
        fig.savefig(out_dir / f"early_cohort_inlet_geometry.{suffix}", **kwargs)
    plt.close(fig)


def main() -> int:
    """Run the source-traced early-cohort geometry comparison."""
    args = parse_args()
    initial_path = Path(args.initial_positions).resolve()
    membership_path = Path(args.membership).resolve()
    route_paths = parse_route_maps(args.route_map)
    initial = pd.read_csv(initial_path)
    membership = pd.read_csv(membership_path)
    route_tables = {seed: pd.read_csv(path) for seed, path in route_paths.items()}
    mapped = build_mapped_table(initial, membership, route_tables, args.reference_time, args.df_over_dp)
    cases = summarize_cases(mapped)
    groups = summarize_groups(cases, args.reference_bed_seed, args.reference_release_seed)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mapped_path = out_dir / "early_cohort_inlet_geometry_particles.csv"
    cases_path = out_dir / "early_cohort_inlet_geometry_cases.csv"
    mapped.to_csv(mapped_path, index=False)
    cases.to_csv(cases_path, index=False)
    plot_cases(cases, out_dir)
    record = {
        "status": "complete_bounded_prebreakthrough_geometry_test",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "reference_time_s": args.reference_time,
        "df_over_dp": args.df_over_dp,
        "case_count": len(cases),
        "particle_count": len(mapped),
        "groups": groups,
        "inputs": {
            "initial_positions": {"path": str(initial_path), "sha256": file_sha256(initial_path)},
            "membership": {"path": str(membership_path), "sha256": file_sha256(membership_path)},
            "route_maps": {str(seed): {"path": str(path), "sha256": file_sha256(path)} for seed, path in route_paths.items()},
        },
        "outputs": {
            "cases": {"path": str(cases_path), "sha256": file_sha256(cases_path)},
            "particles": {"path": str(mapped_path), "sha256": file_sha256(mapped_path)},
        },
        "interpretation_boundary": (
            "Nearest-inlet-cell geometry uses first saved transverse positions and does not reconstruct "
            "between-frame contacts or the realized three-dimensional pore path. Particle-level AUC and "
            "overlap are descriptive; the two repeat designs are summarized at case level."
        ),
    }
    summary_path = out_dir / "early_cohort_inlet_geometry_summary.json"
    summary_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
