#!/usr/bin/env python3
"""Estimate bulk pore-throat accessibility from a packed-bed Delaunay graph.

The throat radius on each shared triangular face is estimated as the largest
sampled minimum distance to its three bed-particle centres, minus the common
bed-particle radius. This is a geometric accessibility model, not a flow or
transport solver. It is used to determine whether the formal transport sizes
are nominally excluded by static pore throats or are instead dynamically
retained by contacts, gravity, and finite residence time. Larger ratios are
retained only as an extended geometric screening range and are not described
as transport simulations.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle
from scipy.spatial import Delaunay


DP_M = 1.0e-3
BED_RADIUS_M = 0.5e-3
FORMAL_SIZE_RATIO_RANGE = (0.0175, 0.03)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="LIGGGHTS data file containing the frozen bed.")
    parser.add_argument(
        "--expected-data-sha256",
        default="",
        help="Optional accepted-bed SHA-256; analysis stops if the input differs.",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--face-resolution", type=int, default=30, help="Barycentric subdivisions per face edge.")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one accepted-bed data file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_liggghts_centres(path: Path) -> np.ndarray:
    """Read bed-particle centres from a LIGGGHTS granular data file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    atom_count = int(next(line.split()[0] for line in lines if line.strip().endswith(" atoms")))
    header = lines.index("Atoms")
    rows = []
    for line in lines[header + 1 :]:
        if not line.strip():
            continue
        values = line.split()
        if len(values) < 7 or not values[0].isdigit():
            if rows:
                break
            continue
        if int(values[1]) == 1:
            rows.append([float(values[4]), float(values[5]), float(values[6])])
        if len(rows) == atom_count:
            break
    centres = np.asarray(rows, dtype=float)
    if centres.shape != (atom_count, 3):
        raise ValueError(f"Expected {atom_count} bed centres, found {centres.shape}")
    return centres


def barycentric_weights(resolution: int) -> np.ndarray:
    """Return a triangular lattice of nonnegative barycentric coordinates."""
    if resolution < 3:
        raise ValueError("face resolution must be at least 3")
    weights = []
    for i in range(resolution + 1):
        for j in range(resolution + 1 - i):
            k = resolution - i - j
            weights.append([i / resolution, j / resolution, k / resolution])
    return np.asarray(weights, dtype=float)


def interior_faces(triangulation: Delaunay) -> tuple[np.ndarray, np.ndarray]:
    """Return unique shared face vertices and adjacent tetrahedron indices."""
    face_vertices: list[np.ndarray] = []
    adjacency: list[tuple[int, int]] = []
    for tetra_index, neighbors in enumerate(triangulation.neighbors):
        simplex = triangulation.simplices[tetra_index]
        for opposite, neighbor in enumerate(neighbors):
            if neighbor <= tetra_index:
                continue
            face_vertices.append(np.delete(simplex, opposite))
            adjacency.append((tetra_index, int(neighbor)))
    return np.asarray(face_vertices, dtype=np.int32), np.asarray(adjacency, dtype=np.int32)


def estimate_throat_radii(
    centres: np.ndarray,
    faces: np.ndarray,
    resolution: int,
    chunk_size: int = 500,
    bed_radius_m: float = BED_RADIUS_M,
) -> np.ndarray:
    """Estimate the largest free radius on each triangular Delaunay face."""
    if bed_radius_m <= 0.0:
        raise ValueError("bed_radius_m must be positive")
    weights = barycentric_weights(resolution)
    radii = np.empty(len(faces), dtype=float)
    for start in range(0, len(faces), chunk_size):
        stop = min(start + chunk_size, len(faces))
        vertices = centres[faces[start:stop]]
        points = np.einsum("sk,bkj->bsj", weights, vertices, optimize=True)
        distances = np.linalg.norm(points[:, :, None, :] - vertices[:, None, :, :], axis=-1)
        clearance = np.max(np.min(distances, axis=2), axis=1) - bed_radius_m
        radii[start:stop] = np.maximum(clearance, 0.0)
    return radii


def tetra_volumes(centres: np.ndarray, simplices: np.ndarray) -> np.ndarray:
    """Return Delaunay tetrahedron volumes."""
    points = centres[simplices]
    matrices = np.stack([points[:, 1] - points[:, 0], points[:, 2] - points[:, 0], points[:, 3] - points[:, 0]], axis=1)
    return np.abs(np.linalg.det(matrices)) / 6.0


class UnionFind:
    """Minimal disjoint-set structure for accessibility components."""

    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int32)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, value: int) -> int:
        """Return root with path compression."""
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = int(self.parent[value])
        return value

    def union(self, left: int, right: int) -> None:
        """Merge two components."""
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def accessibility_for_radius(
    n_tetra: int,
    adjacency: np.ndarray,
    throat_radii: np.ndarray,
    active_tetra: np.ndarray,
    inlet_tetra: np.ndarray,
    outlet_tetra: np.ndarray,
    volumes: np.ndarray,
    particle_radius: float,
) -> dict[str, float | bool]:
    """Compute bulk inlet/outlet connectivity for one fine-particle radius."""
    union_find = UnionFind(n_tetra)
    for (left, right), throat in zip(adjacency, throat_radii):
        if active_tetra[left] and active_tetra[right] and throat >= particle_radius:
            union_find.union(int(left), int(right))
    inlet_roots = {union_find.find(int(value)) for value in np.flatnonzero(inlet_tetra)}
    outlet_roots = {union_find.find(int(value)) for value in np.flatnonzero(outlet_tetra)}
    connected = bool(inlet_roots.intersection(outlet_roots))
    accessible = np.asarray(
        [active_tetra[index] and union_find.find(index) in inlet_roots for index in range(n_tetra)],
        dtype=bool,
    )
    active_volume = float(np.sum(volumes[active_tetra]))
    fraction = 0.0 if active_volume == 0.0 else float(np.sum(volumes[accessible]) / active_volume)
    return {"inlet_to_outlet_connected": connected, "inlet_accessible_bulk_volume_fraction": fraction}


def widest_path_radius(
    n_tetra: int,
    adjacency: np.ndarray,
    throat_radii: np.ndarray,
    active_tetra: np.ndarray,
    inlet_tetra: np.ndarray,
    outlet_tetra: np.ndarray,
) -> float:
    """Return the maximum bottleneck radius on any bulk inlet-outlet path."""
    graph: list[list[tuple[int, float]]] = [[] for _ in range(n_tetra)]
    for (left, right), throat in zip(adjacency, throat_radii):
        if active_tetra[left] and active_tetra[right]:
            graph[int(left)].append((int(right), float(throat)))
            graph[int(right)].append((int(left), float(throat)))
    capacity = np.full(n_tetra, -1.0)
    heap: list[tuple[float, int]] = []
    for node in np.flatnonzero(inlet_tetra):
        capacity[node] = np.inf
        heapq.heappush(heap, (-np.inf, int(node)))
    outlet_set = set(int(value) for value in np.flatnonzero(outlet_tetra))
    while heap:
        negative, node = heapq.heappop(heap)
        current = -negative
        if current < capacity[node]:
            continue
        if node in outlet_set:
            return float(current)
        for neighbor, throat in graph[node]:
            candidate = min(current, throat)
            if candidate > capacity[neighbor]:
                capacity[neighbor] = candidate
                heapq.heappush(heap, (-candidate, neighbor))
    return 0.0


def configure_style() -> None:
    """Apply compact Powder Technology plotting defaults."""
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


def main() -> int:
    """Build the pore-throat graph, evaluate sizes, and write evidence."""
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = Path(args.data).resolve()
    data_sha256 = file_sha256(data_path)
    expected_sha256 = args.expected_data_sha256.strip().lower()
    if expected_sha256 and data_sha256 != expected_sha256:
        raise ValueError(
            "Accepted-bed SHA-256 mismatch: "
            f"expected {expected_sha256}, observed {data_sha256} for {data_path}"
        )
    centres = read_liggghts_centres(data_path)
    triangulation = Delaunay(centres)
    faces, adjacency = interior_faces(triangulation)
    throat_radii = estimate_throat_radii(centres, faces, args.face_resolution)
    simplices = triangulation.simplices
    centroids = np.mean(centres[simplices], axis=1)
    volumes = tetra_volumes(centres, simplices)

    # One bed-particle diameter is removed from lateral/free-surface boundaries
    # to suppress unconstrained wall and convex-hull bypasses in the bulk graph.
    active = (
        (centroids[:, 1] >= 0.001)
        & (centroids[:, 1] <= 0.014)
        & (centroids[:, 2] >= 0.001)
        & (centroids[:, 2] <= 0.012)
    )
    inlet = active & (centroids[:, 0] <= 0.0015)
    outlet = active & (centroids[:, 0] >= 0.0435)
    candidate_ratios = np.asarray([0.0175, 0.02, 0.0225, 0.025, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25])
    rows = []
    bulk_faces = active[adjacency[:, 0]] & active[adjacency[:, 1]]
    for ratio in candidate_ratios:
        result = accessibility_for_radius(
            len(simplices), adjacency, throat_radii, active, inlet, outlet, volumes, ratio * DP_M / 2.0
        )
        rows.append(
            {
                "df_over_dp": ratio,
                "fine_radius_m": ratio * DP_M / 2.0,
                "bulk_face_passable_fraction": float(np.mean(throat_radii[bulk_faces] >= ratio * DP_M / 2.0)),
                **result,
            }
        )
    accessibility = pd.DataFrame(rows)
    widest = widest_path_radius(len(simplices), adjacency, throat_radii, active, inlet, outlet)
    metrics = {
        "bed_data_path": str(data_path),
        "bed_data_sha256": data_sha256,
        "bed_particles": len(centres),
        "delaunay_tetrahedra": len(simplices),
        "interior_faces": len(faces),
        "bulk_faces": int(np.sum(bulk_faces)),
        "face_resolution": args.face_resolution,
        "bulk_throat_radius_quantiles_over_dp": {
            str(q): float(np.quantile(throat_radii[bulk_faces] / DP_M, q))
            for q in (0.01, 0.05, 0.5, 0.95, 0.99)
        },
        "widest_bulk_path_radius_over_dp": widest / DP_M,
        "widest_bulk_path_diameter_ratio": 2.0 * widest / DP_M,
        "method_boundary": "Delaunay-face geometric accessibility proxy; no flow, drag, contact residence time, or wall channels.",
    }
    pd.DataFrame(
        {
            "throat_radius_m": throat_radii[bulk_faces],
            "throat_radius_over_dp": throat_radii[bulk_faces] / DP_M,
            "throat_diameter_over_dp": 2.0 * throat_radii[bulk_faces] / DP_M,
        }
    ).to_csv(out_dir / "delaunay_bulk_throat_distribution.csv", index=False)
    accessibility.to_csv(out_dir / "delaunay_size_accessibility.csv", index=False)
    (out_dir / "delaunay_pore_throat_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    configure_style()
    fig = plt.figure(figsize=(7.05, 4.55))
    grid = fig.add_gridspec(2, 2, height_ratios=[0.86, 1.25])
    axes = np.asarray(
        [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
    )
    mid_y = 0.5 * (float(np.min(centres[:, 1])) + float(np.max(centres[:, 1])))
    distance_to_plane = np.abs(centres[:, 1] - mid_y)
    intersects = distance_to_plane < BED_RADIUS_M
    section_radii = np.sqrt(BED_RADIUS_M**2 - distance_to_plane[intersects] ** 2)
    section_particles = [
        Circle((x * 1e3, z * 1e3), radius * 1e3)
        for (x, _, z), radius in zip(centres[intersects], section_radii)
    ]
    collection = PatchCollection(
        section_particles,
        facecolor="#DCE6F1",
        edgecolor="#5B6573",
        linewidth=0.35,
    )
    axes[0].add_collection(collection)
    axes[0].set_xlim(0.0, 45.0)
    axes[0].set_ylim(0.0, max(13.0, float(np.max(centres[:, 2] + BED_RADIUS_M) * 1e3)))
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel(r"Axial position, $x$ (mm)")
    axes[0].set_ylabel(r"Vertical position, $z$ (mm)")
    axes[0].text(
        0.005,
        1.04,
        "(a)",
        transform=axes[0].transAxes,
        ha="left",
        va="bottom",
        fontweight="bold",
        clip_on=False,
    )

    sorted_diameter = np.sort(2.0 * throat_radii[bulk_faces] / DP_M)
    cumulative = np.arange(1, len(sorted_diameter) + 1) / len(sorted_diameter)
    axes[1].plot(sorted_diameter, cumulative, color="#2F5597")
    axes[1].axvspan(
        *FORMAL_SIZE_RATIO_RANGE,
        color="#F7EDC8",
        linewidth=0,
        label="Transport-matrix range",
    )
    axes[1].set_xlim(0.0, min(0.35, float(np.quantile(sorted_diameter, 0.995))))
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_xlabel(r"Geometric throat diameter, $d_t/d_p$")
    axes[1].set_ylabel("Cumulative fraction")
    axes[1].legend(loc="lower right")
    axes[1].text(0.02, 0.96, "(b)", transform=axes[1].transAxes, ha="left", va="top", fontweight="bold")

    size_ratios = accessibility["df_over_dp"].to_numpy(dtype=float)
    passable_faces = accessibility["bulk_face_passable_fraction"].to_numpy(dtype=float)
    accessible_volume = accessibility[
        "inlet_accessible_bulk_volume_fraction"
    ].to_numpy(dtype=float)
    axes[2].plot(
        size_ratios,
        passable_faces,
        marker="o",
        color="#2F5597",
        markerfacecolor="#2F5597",
        label="Passable-face fraction",
    )
    axes[2].plot(
        size_ratios,
        accessible_volume,
        marker="s",
        linestyle="--",
        color="#D55E00",
        markerfacecolor="white",
        markeredgecolor="#D55E00",
        label="Accessible-volume fraction",
    )
    axes[2].axvspan(
        *FORMAL_SIZE_RATIO_RANGE,
        color="#F7EDC8",
        linewidth=0,
        zorder=0,
        label="Transport-matrix range",
    )
    axes[2].set_xlabel(r"Fine-particle size ratio, $d_f/d_p$")
    axes[2].set_ylabel("Geometric accessibility")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].legend(loc="lower center", fontsize=8.0)
    axes[2].text(0.02, 0.96, "(c)", transform=axes[2].transAxes, ha="left", va="top", fontweight="bold")
    fig.subplots_adjust(hspace=0.36, wspace=0.34)
    fig.savefig(out_dir / "delaunay_pore_throat_accessibility.pdf")
    fig.savefig(out_dir / "delaunay_pore_throat_accessibility.eps", format="eps")
    fig.savefig(out_dir / "delaunay_pore_throat_accessibility.tiff", dpi=500)
    fig.savefig(out_dir / "delaunay_pore_throat_accessibility.png", dpi=500)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))
    print(accessibility.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
