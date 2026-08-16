#!/usr/bin/env python3
"""Relate saved-frame bed entry to static inlet-pore alignment and capacity."""

from __future__ import annotations

import argparse
import heapq
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, cKDTree

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_delaunay_pore_throats import (  # noqa: E402
    DP_M,
    estimate_throat_radii,
    interior_faces,
    read_liggghts_centres,
)
from analyze_open_outlet_transport import read_type2_frame, sorted_dump_paths  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse the bed file, completed trajectory cases, and output location."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bed-data", required=True)
    parser.add_argument(
        "--case",
        action="append",
        required=True,
        help="run_id=case_dir@df_over_dp",
    )
    parser.add_argument("--face-resolution", type=int, default=15)
    parser.add_argument("--bed-length", type=float, default=0.045)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def parse_case_spec(value: str) -> tuple[str, Path, float]:
    """Return the run ID, case directory, and size ratio from one case spec."""
    if "=" not in value or "@" not in value:
        raise ValueError("case must use run_id=case_dir@df_over_dp syntax")
    run_id, raw = value.split("=", 1)
    raw_path, raw_ratio = raw.rsplit("@", 1)
    ratio = float(raw_ratio)
    if not run_id.strip() or not raw_path.strip() or ratio <= 0.0:
        raise ValueError("run ID, case path, and positive df_over_dp are required")
    return run_id.strip(), Path(raw_path).resolve(), ratio


def widest_capacities_to_outlet(
    n_nodes: int,
    adjacency: np.ndarray,
    throat_radii: np.ndarray,
    active: np.ndarray,
    outlet: np.ndarray,
) -> np.ndarray:
    """Return the maximum bottleneck radius from each active node to an outlet.

    The result is a static graph capacity. It contains no drag, collision
    residence time, lateral trajectory, or transient crowding information.
    """
    if n_nodes <= 0 or len(active) != n_nodes or len(outlet) != n_nodes:
        raise ValueError("node masks must match a positive graph size")
    if len(adjacency) != len(throat_radii):
        raise ValueError("each graph edge requires one throat radius")
    graph: list[list[tuple[int, float]]] = [[] for _ in range(n_nodes)]
    for (left, right), radius in zip(adjacency, throat_radii):
        left_i, right_i = int(left), int(right)
        if active[left_i] and active[right_i]:
            graph[left_i].append((right_i, float(radius)))
            graph[right_i].append((left_i, float(radius)))
    capacity = np.zeros(n_nodes, dtype=float)
    queue: list[tuple[float, int]] = []
    for node in np.flatnonzero(active & outlet):
        capacity[node] = np.inf
        heapq.heappush(queue, (-capacity[node], int(node)))
    while queue:
        negative_value, node = heapq.heappop(queue)
        value = -negative_value
        if value < capacity[node]:
            continue
        for neighbor, radius in graph[node]:
            candidate = min(value, radius)
            if candidate > capacity[neighbor]:
                capacity[neighbor] = candidate
                heapq.heappush(queue, (-candidate, neighbor))
    return capacity


def build_inlet_route_map(
    bed_centres: np.ndarray,
    face_resolution: int,
    bed_length_m: float,
) -> pd.DataFrame:
    """Build inlet pore locations and their widest static routes to the outlet."""
    if bed_centres.ndim != 2 or bed_centres.shape[1] != 3:
        raise ValueError("bed_centres must have shape (n, 3)")
    if face_resolution < 5 or bed_length_m <= 0.0:
        raise ValueError("face_resolution >= 5 and a positive bed length are required")
    triangulation = Delaunay(bed_centres)
    faces, adjacency = interior_faces(triangulation)
    throats = estimate_throat_radii(bed_centres, faces, face_resolution)
    centroids = np.mean(bed_centres[triangulation.simplices], axis=1)
    active = (
        (centroids[:, 1] >= 0.001)
        & (centroids[:, 1] <= 0.014)
        & (centroids[:, 2] >= 0.001)
        & (centroids[:, 2] <= 0.012)
    )
    inlet = active & (centroids[:, 0] <= 0.0015)
    outlet = active & (centroids[:, 0] >= bed_length_m - 0.0015)
    capacities = widest_capacities_to_outlet(
        len(centroids), adjacency, throats, active, outlet
    )
    inlet_nodes = np.flatnonzero(inlet)
    if len(inlet_nodes) == 0:
        raise ValueError("no active inlet pore cells were identified")
    return pd.DataFrame(
        {
            "pore_node": inlet_nodes,
            "x_m": centroids[inlet_nodes, 0],
            "y_m": centroids[inlet_nodes, 1],
            "z_m": centroids[inlet_nodes, 2],
            "widest_route_diameter_over_dp": 2.0 * capacities[inlet_nodes] / DP_M,
        }
    )


def read_initial_positions_and_entry(
    case_dir: Path,
    bed_length_m: float,
) -> pd.DataFrame:
    """Return first saved positions and whether each particle later entered."""
    paths = sorted_dump_paths(case_dir)
    if not paths:
        raise FileNotFoundError(f"no type-2 dumps found in {case_dir}")
    initial: dict[int, tuple[float, float, float, int]] = {}
    entered: set[int] = set()
    for path in paths:
        frame = read_type2_frame(path)
        for particle_id, x, y, z in zip(frame.ids, frame.x, frame.y, frame.z):
            pid = int(particle_id)
            initial.setdefault(pid, (float(x), float(y), float(z), int(frame.timestep)))
            if 0.0 <= x < bed_length_m or x >= bed_length_m:
                entered.add(pid)
    return pd.DataFrame(
        [
            {
                "particle_id": particle_id,
                "initial_x_m": values[0],
                "initial_y_m": values[1],
                "initial_z_m": values[2],
                "first_observed_step": values[3],
                "ever_entered": particle_id in entered,
            }
            for particle_id, values in initial.items()
        ]
    )


def map_particles_to_inlet_pores(
    particles: pd.DataFrame,
    inlet_pores: pd.DataFrame,
    df_over_dp: float,
) -> pd.DataFrame:
    """Attach nearest inlet-pore alignment and static route capacity to particles."""
    required_particles = {"initial_y_m", "initial_z_m", "ever_entered"}
    required_pores = {"y_m", "z_m", "widest_route_diameter_over_dp"}
    if not required_particles.issubset(particles) or not required_pores.issubset(inlet_pores):
        raise ValueError("particle or inlet-pore table lacks required columns")
    if len(inlet_pores) == 0 or df_over_dp <= 0.0:
        raise ValueError("nonempty inlet pores and positive df_over_dp are required")
    tree = cKDTree(inlet_pores[["y_m", "z_m"]].to_numpy(dtype=float))
    distance, index = tree.query(
        particles[["initial_y_m", "initial_z_m"]].to_numpy(dtype=float), k=1
    )
    result = particles.copy()
    route = inlet_pores.iloc[np.asarray(index, dtype=int)][
        "widest_route_diameter_over_dp"
    ].to_numpy(dtype=float)
    result["nearest_inlet_pore_distance_over_dp"] = np.asarray(distance) / DP_M
    result["nearest_route_diameter_over_dp"] = route
    result["route_capacity_over_fine_diameter"] = route / df_over_dp
    result["nearest_route_nominally_passable"] = route >= df_over_dp
    return result


def summarize_selection(table: pd.DataFrame) -> dict[str, object]:
    """Summarize alignment and route-capacity contrasts by observed entry outcome."""
    if len(table) == 0 or "ever_entered" not in table:
        raise ValueError("a nonempty mapped particle table is required")
    entered = table[table["ever_entered"].astype(bool)]
    not_entered = table[~table["ever_entered"].astype(bool)]

    def median(frame: pd.DataFrame, column: str) -> float | None:
        return None if len(frame) == 0 else float(frame[column].median())

    quartile = pd.qcut(
        table["nearest_inlet_pore_distance_over_dp"],
        q=4,
        labels=False,
        duplicates="drop",
    )
    by_alignment = (
        table.assign(alignment_quartile=quartile)
        .groupby("alignment_quartile", observed=True)
        .agg(
            particle_count=("particle_id", "size"),
            entry_fraction=("ever_entered", "mean"),
            median_distance_over_dp=("nearest_inlet_pore_distance_over_dp", "median"),
        )
        .reset_index()
        .to_dict(orient="records")
    )
    entry_fraction = float(table["ever_entered"].mean())
    passable_fraction = float(table["nearest_route_nominally_passable"].mean())
    entered_distance = median(entered, "nearest_inlet_pore_distance_over_dp")
    not_entered_distance = median(not_entered, "nearest_inlet_pore_distance_over_dp")
    return {
        "particles": int(len(table)),
        "entered_particles": int(len(entered)),
        "entry_fraction": entry_fraction,
        "nominally_passable_nearest_route_fraction": passable_fraction,
        "static_route_utilization_fraction": (
            None if passable_fraction == 0.0 else entry_fraction / passable_fraction
        ),
        "entry_minus_passable_fraction": entry_fraction - passable_fraction,
        "entered_median_alignment_distance_over_dp": entered_distance,
        "not_entered_median_alignment_distance_over_dp": not_entered_distance,
        "alignment_median_difference_entered_minus_not_entered_over_dp": (
            None
            if entered_distance is None or not_entered_distance is None
            else entered_distance - not_entered_distance
        ),
        "entered_median_route_capacity_over_fine_diameter": median(
            entered, "route_capacity_over_fine_diameter"
        ),
        "not_entered_median_route_capacity_over_fine_diameter": median(
            not_entered, "route_capacity_over_fine_diameter"
        ),
        "entry_fraction_by_alignment_quartile": by_alignment,
        "interpretation_boundary": (
            "Nearest-inlet-cell Delaunay proxy based on first saved transverse position; "
            "it does not reconstruct the actual entry path or between-frame contacts."
        ),
    }


def configure_style() -> None:
    """Apply compact Powder Technology-compatible plotting defaults."""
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
            "savefig.bbox": "tight",
        }
    )


def plot_selection(table: pd.DataFrame, out_dir: Path) -> None:
    """Plot entry fractions against inlet alignment for all completed cases."""
    configure_style()
    run_ids = list(dict.fromkeys(table["run_id"].tolist()))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    styles = [
        ("o", "-", "#2F5597"),
        ("s", "--", "#009E73"),
        ("^", ":", "#D55E00"),
    ]
    for run_id, (marker, line, color) in zip(run_ids, styles):
        subset = table[table["run_id"] == run_id].copy()
        subset["alignment_bin"] = pd.qcut(
            subset["nearest_inlet_pore_distance_over_dp"],
            4,
            labels=False,
            duplicates="drop",
        )
        grouped = subset.groupby("alignment_bin", observed=True).agg(
            distance=("nearest_inlet_pore_distance_over_dp", "median"),
            entry=("ever_entered", "mean"),
        )
        ratio = float(subset["df_over_dp"].iloc[0])
        axes[0].plot(
            grouped["distance"].to_numpy(dtype=float),
            grouped["entry"].to_numpy(dtype=float), marker=marker,
            linestyle=line, color=color, label=fr"$d_f/d_p={ratio:g}$"
        )
    axes[0].set_xlabel(r"Nearest inlet-pore distance, $\delta_{in}/d_p$")
    axes[0].set_ylabel("Ever-entered fraction")
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].legend()
    case_summary = (
        table.groupby(["run_id", "df_over_dp"], observed=True)
        .agg(
            static_passable_fraction=("nearest_route_nominally_passable", "mean"),
            observed_entry_fraction=("ever_entered", "mean"),
        )
        .reset_index()
        .sort_values("df_over_dp")
    )
    ratios = case_summary["df_over_dp"].to_numpy(dtype=float)
    axes[1].plot(
        ratios,
        case_summary["static_passable_fraction"].to_numpy(dtype=float),
        marker="o",
        color="#2F5597",
        markerfacecolor="#2F5597",
        linestyle="-",
        label="Static nearest-route passable",
    )
    axes[1].plot(
        ratios,
        case_summary["observed_entry_fraction"].to_numpy(dtype=float),
        marker="s",
        color="#009E73",
        markerfacecolor="white",
        markeredgecolor="#009E73",
        linestyle="--",
        label="Observed bed entry",
    )
    axes[1].set_xlabel(r"Fine-particle-to-bed-particle size ratio, $d_f/d_p$")
    axes[1].set_ylabel("Particle fraction")
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].set_xticks(ratios)
    axes[1].legend(loc="lower left")
    for label, axis in zip(("(a)", "(b)"), axes):
        axis.text(
            -0.08, 1.03, label, transform=axis.transAxes,
            va="bottom", fontweight="bold", clip_on=False
        )
    fig.tight_layout()
    for suffix, kwargs in (
        ("pdf", {}), ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}), ("png", {"dpi": 500}),
    ):
        fig.savefig(out_dir / f"inlet_geometric_selection.{suffix}", **kwargs)
    plt.close(fig)


def main() -> int:
    """Build the inlet map, classify completed trajectories, and save outputs."""
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    centres = read_liggghts_centres(Path(args.bed_data).resolve())
    inlet_pores = build_inlet_route_map(centres, args.face_resolution, args.bed_length)
    inlet_pores.to_csv(out_dir / "inlet_pore_route_map.csv", index=False)
    tables: list[pd.DataFrame] = []
    summaries: dict[str, object] = {}
    for raw_case in args.case:
        run_id, case_dir, ratio = parse_case_spec(raw_case)
        particles = read_initial_positions_and_entry(case_dir, args.bed_length)
        mapped = map_particles_to_inlet_pores(particles, inlet_pores, ratio)
        mapped.insert(0, "run_id", run_id)
        mapped.insert(1, "df_over_dp", ratio)
        tables.append(mapped)
        summaries[run_id] = {"df_over_dp": ratio, **summarize_selection(mapped)}
    combined = pd.concat(tables, ignore_index=True)
    combined.to_csv(out_dir / "inlet_geometric_selection_particles.csv", index=False)
    (out_dir / "inlet_geometric_selection_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    plot_selection(combined, out_dir)
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
