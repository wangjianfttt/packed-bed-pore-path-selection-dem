#!/usr/bin/env python3
"""Audit structural comparability of the three independent packed beds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay, cKDTree

from analyze_delaunay_pore_throats import (
    DP_M,
    accessibility_for_radius,
    configure_style,
    estimate_throat_radii,
    interior_faces,
    read_liggghts_centres,
    tetra_volumes,
    widest_path_radius,
)


PARTICLE_VOLUME_M3 = (4.0 / 3.0) * np.pi * (0.5e-3) ** 3
DOMAIN_X_M = 0.045
DOMAIN_Y_M = 0.015


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bed",
        action="append",
        required=True,
        help="Bed label and data path as LABEL=PATH; repeat for b401/b501/b601.",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--face-resolution", type=int, default=30)
    return parser.parse_args()


def coordinate_hash(centres: np.ndarray) -> str:
    """Return a stable hash after sorting and rounding bed coordinates."""
    order = np.lexsort((centres[:, 2], centres[:, 1], centres[:, 0]))
    canonical = np.round(centres[order], decimals=12).astype("<f8", copy=False)
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def coordination_estimate(centres: np.ndarray, relative_tolerance: float) -> float:
    """Estimate coordination within ``dp * (1 + relative_tolerance)``."""
    if centres.ndim != 2 or centres.shape[1] != 3 or len(centres) == 0:
        raise ValueError("centres must be a non-empty (n, 3) array")
    if relative_tolerance < 0.0:
        raise ValueError("relative_tolerance must be non-negative")
    pairs = cKDTree(centres).query_pairs(
        DP_M * (1.0 + relative_tolerance), output_type="ndarray"
    )
    return 2.0 * len(pairs) / len(centres)


def radial_distribution_function(
    centres: np.ndarray,
    domain: tuple[float, float, float],
    r_max: float = 3.0 * DP_M,
    n_bins: int = 120,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Estimate an edge-corrected radial distribution function.

    Reference particles are at least ``r_max`` from every domain face, so each
    sampled spherical shell is fully contained in the occupied bed volume.
    Neighbours are drawn from the complete particle set. This avoids the
    leading wall bias without assuming periodic boundaries.
    """
    if centres.ndim != 2 or centres.shape[1] != 3 or len(centres) < 2:
        raise ValueError("centres must contain at least two xyz coordinates")
    if r_max <= 0.0 or n_bins < 4:
        raise ValueError("r_max must be positive and n_bins must be at least four")
    lengths = np.asarray(domain, dtype=float)
    if lengths.shape != (3,) or np.any(lengths <= 2.0 * r_max):
        raise ValueError("each domain length must exceed twice r_max")
    if np.any(centres < 0.0) or np.any(centres > lengths):
        raise ValueError("particle centres must lie inside the supplied domain")

    bulk = np.all((centres >= r_max) & (centres <= lengths - r_max), axis=1)
    references = centres[bulk]
    if len(references) == 0:
        raise ValueError("no edge-safe reference particles remain for the RDF")
    edges = np.linspace(0.0, r_max, n_bins + 1)
    tree = cKDTree(centres)
    counts = np.zeros(n_bins, dtype=float)
    for reference in references:
        indices = tree.query_ball_point(reference, r_max)
        distances = np.linalg.norm(centres[indices] - reference, axis=1)
        counts += np.histogram(distances[distances > 0.0], bins=edges)[0]
    shell_volumes = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    number_density = len(centres) / float(np.prod(lengths))
    expected = len(references) * number_density * shell_volumes
    g_r = np.divide(counts, expected, out=np.zeros_like(counts), where=expected > 0.0)
    return 0.5 * (edges[:-1] + edges[1:]), g_r, len(references)


def fabric_tensor_metrics(
    centres: np.ndarray, relative_tolerance: float = 0.01
) -> dict[str, float | int]:
    """Return the normalized near-contact fabric tensor and anisotropy index.

    The tensor is the mean dyadic product of unit branch vectors for pairs no
    farther apart than ``dp * (1 + relative_tolerance)``. Its trace is one. The
    scalar anisotropy is zero for an isotropic orientation distribution and one
    for perfectly aligned branches.
    """
    if centres.ndim != 2 or centres.shape[1] != 3 or len(centres) < 2:
        raise ValueError("centres must contain at least two xyz coordinates")
    if relative_tolerance < 0.0:
        raise ValueError("relative_tolerance must be non-negative")
    pairs = cKDTree(centres).query_pairs(
        DP_M * (1.0 + relative_tolerance), output_type="ndarray"
    )
    if len(pairs) == 0:
        raise ValueError("no near-contact pairs are available for fabric analysis")
    branches = centres[pairs[:, 1]] - centres[pairs[:, 0]]
    lengths = np.linalg.norm(branches, axis=1)
    valid = lengths > 0.0
    if not np.any(valid):
        raise ValueError("all near-contact branch vectors have zero length")
    unit = branches[valid] / lengths[valid, None]
    tensor = np.einsum("ni,nj->ij", unit, unit) / len(unit)
    eigenvalues = np.linalg.eigvalsh(tensor)
    anisotropy = float(np.sqrt(1.5 * np.sum((eigenvalues - 1.0 / 3.0) ** 2)))
    return {
        "fabric_pair_count": int(len(unit)),
        "fabric_xx": float(tensor[0, 0]),
        "fabric_yy": float(tensor[1, 1]),
        "fabric_zz": float(tensor[2, 2]),
        "fabric_xy": float(tensor[0, 1]),
        "fabric_xz": float(tensor[0, 2]),
        "fabric_yz": float(tensor[1, 2]),
        "fabric_eigenvalue_min": float(eigenvalues[0]),
        "fabric_eigenvalue_mid": float(eigenvalues[1]),
        "fabric_eigenvalue_max": float(eigenvalues[2]),
        "fabric_anisotropy": anisotropy,
    }


def basic_bed_metrics(centres: np.ndarray) -> dict[str, float | int | str]:
    """Compute bed height, packing, and tolerance-resolved coordination."""
    if centres.shape != (10000, 3):
        raise ValueError(f"Expected 10,000 xyz centres, got {centres.shape}")
    bed_height = float(np.max(centres[:, 2]) + 0.5e-3)
    occupied_volume = 0.045 * 0.015 * bed_height
    packing = len(centres) * PARTICLE_VOLUME_M3 / occupied_volume
    coordination_0pct = coordination_estimate(centres, 0.0)
    coordination_1pct = coordination_estimate(centres, 0.01)
    coordination_5pct = coordination_estimate(centres, 0.05)
    return {
        "particle_count": len(centres),
        "bed_height_m": bed_height,
        "packing_fraction_occupied_height": packing,
        "porosity_occupied_height": 1.0 - packing,
        "contact_coordination_estimate_0pct": coordination_0pct,
        "coordination_estimate": coordination_1pct,
        "near_contact_coordination_estimate_1pct": coordination_1pct,
        "near_contact_coordination_estimate_5pct": coordination_5pct,
        "coordinate_sha256": coordinate_hash(centres),
    }


def pore_graph_metrics(centres: np.ndarray, resolution: int) -> dict[str, float | int | bool]:
    """Compute bulk throat and representative finite-size accessibility metrics."""
    triangulation = Delaunay(centres)
    faces, adjacency = interior_faces(triangulation)
    throats = estimate_throat_radii(centres, faces, resolution)
    simplices = triangulation.simplices
    centroids = np.mean(centres[simplices], axis=1)
    volumes = tetra_volumes(centres, simplices)
    active = (
        (centroids[:, 1] >= 0.001)
        & (centroids[:, 1] <= 0.014)
        & (centroids[:, 2] >= 0.001)
        & (centroids[:, 2] <= 0.012)
    )
    inlet = active & (centroids[:, 0] <= 0.0015)
    outlet = active & (centroids[:, 0] >= 0.0435)
    bulk_faces = active[adjacency[:, 0]] & active[adjacency[:, 1]]
    metrics: dict[str, float | int | bool] = {
        "delaunay_tetrahedra": len(simplices),
        "bulk_faces": int(np.sum(bulk_faces)),
        "throat_radius_q01_over_dp": float(np.quantile(throats[bulk_faces] / DP_M, 0.01)),
        "throat_radius_q50_over_dp": float(np.quantile(throats[bulk_faces] / DP_M, 0.50)),
        "widest_path_diameter_ratio": 2.0
        * widest_path_radius(len(simplices), adjacency, throats, active, inlet, outlet)
        / DP_M,
    }
    for ratio in (0.02, 0.0225, 0.025):
        access = accessibility_for_radius(
            len(simplices), adjacency, throats, active, inlet, outlet, volumes, ratio * DP_M / 2.0
        )
        label = str(ratio).replace(".", "p")
        metrics[f"inlet_accessible_volume_df{label}"] = float(access["inlet_accessible_bulk_volume_fraction"])
        metrics[f"outlet_connected_df{label}"] = bool(access["inlet_to_outlet_connected"])
    return metrics


def parse_bed_argument(value: str) -> tuple[str, Path]:
    """Parse one LABEL=PATH argument with a clear error."""
    if "=" not in value:
        raise ValueError(f"Expected LABEL=PATH, got {value}")
    label, path = value.split("=", 1)
    return label, Path(path).resolve()


def plot_structure_descriptors(
    table: pd.DataFrame, rdf_table: pd.DataFrame, out_dir: Path
) -> None:
    """Plot short-range order and fabric components for independent beds."""
    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    line_styles = ["-", "--", ":"]
    markers = ["o", "s", "^"]
    colors = ["#2F5597", "#009E73", "#D55E00"]
    for index, (label, group) in enumerate(rdf_table.groupby("bed_label", sort=True)):
        axes[0].plot(
            group["r_over_dp"],
            group["g_r"],
            linestyle=line_styles[index],
            marker=markers[index],
            markevery=8,
            markersize=3.0,
            color=colors[index],
            label=label,
        )
    axes[0].set_xlim(0.8, 3.0)
    axes[0].set_ylim(bottom=0.0)
    axes[0].set_xlabel(r"Normalized separation, $r/d_p$")
    axes[0].set_ylabel(r"Radial distribution, $g(r)$")
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].text(0.02, 0.96, "(a)", transform=axes[0].transAxes, fontweight="bold", va="top")

    positions = np.arange(len(table))
    components = [
        ("fabric_xx", r"$F_{xx}$", "o", "-", "#2F5597"),
        ("fabric_yy", r"$F_{yy}$", "s", "--", "#009E73"),
        ("fabric_zz", r"$F_{zz}$", "^", ":", "#D55E00"),
    ]
    for column, label, marker, line_style, color in components:
        axes[1].plot(
            positions,
            table[column],
            marker=marker,
            linestyle=line_style,
            color=color,
            markersize=4.0,
            label=label,
        )
    axes[1].axhline(1.0 / 3.0, color="0.75", linewidth=0.8, linestyle="-.")
    axes[1].set_xticks(positions, table["bed_label"])
    axes[1].set_ylabel("Fabric-tensor diagonal component")
    axes[1].legend(frameon=False, loc="best")
    axes[1].text(0.02, 0.96, "(b)", transform=axes[1].transAxes, fontweight="bold", va="top")
    fig.tight_layout()
    for suffix, options in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
    ):
        fig.savefig(out_dir / f"independent_bed_rdf_fabric.{suffix}", **options)
    plt.close(fig)


def main() -> int:
    """Analyze three beds and enforce uniqueness/comparability gates."""
    args = parse_args()
    rows = []
    rdf_frames = []
    for value in args.bed:
        label, path = parse_bed_argument(value)
        centres = read_liggghts_centres(path)
        basic = basic_bed_metrics(centres)
        rdf_radius, rdf, reference_count = radial_distribution_function(
            centres,
            (DOMAIN_X_M, DOMAIN_Y_M, float(basic["bed_height_m"])),
        )
        first_shell = (rdf_radius >= 0.9 * DP_M) & (rdf_radius <= 1.3 * DP_M)
        first_peak_index = np.flatnonzero(first_shell)[np.argmax(rdf[first_shell])]
        rows.append(
            {
                "bed_label": label,
                "data_path": str(path),
                **basic,
                **fabric_tensor_metrics(centres),
                "rdf_reference_particle_count": reference_count,
                "rdf_first_peak_r_over_dp": float(rdf_radius[first_peak_index] / DP_M),
                "rdf_first_peak_g": float(rdf[first_peak_index]),
                **pore_graph_metrics(centres, args.face_resolution),
            }
        )
        rdf_frames.append(
            pd.DataFrame(
                {
                    "bed_label": label,
                    "r_over_dp": rdf_radius / DP_M,
                    "g_r": rdf,
                    "reference_particle_count": reference_count,
                }
            )
        )
    table = pd.DataFrame(rows)
    hashes_unique = table["coordinate_sha256"].nunique() == len(table)
    access_columns = [f"inlet_accessible_volume_df{str(ratio).replace('.', 'p')}" for ratio in (0.02, 0.0225, 0.025)]
    connection_columns = [f"outlet_connected_df{str(ratio).replace('.', 'p')}" for ratio in (0.02, 0.0225, 0.025)]
    pore_metrics_finite = np.isfinite(
        table[["throat_radius_q01_over_dp", "throat_radius_q50_over_dp", "widest_path_diameter_ratio", *access_columns]].to_numpy(dtype=float)
    ).all()
    pore_network_comparable = bool(
        pore_metrics_finite
        and table[access_columns].ge(0.99).all().all()
        and table[connection_columns].astype(bool).all().all()
    )
    comparable = bool(
        table["packing_fraction_occupied_height"].between(0.55, 0.65).all()
        and table["coordination_estimate"].between(4.0, 10.0).all()
        and (
            table["contact_coordination_estimate_0pct"]
            <= table["near_contact_coordination_estimate_1pct"]
        ).all()
        and (
            table["near_contact_coordination_estimate_1pct"]
            <= table["near_contact_coordination_estimate_5pct"]
        ).all()
        and table["particle_count"].eq(10000).all()
        and pore_network_comparable
    )
    summary = {
        "bed_count": len(table),
        "coordinate_hashes_unique": hashes_unique,
        "macroscopic_structure_comparable": comparable,
        "pore_network_comparable": pore_network_comparable,
        "packing_fraction_mean": float(table["packing_fraction_occupied_height"].mean()),
        "packing_fraction_sd": float(table["packing_fraction_occupied_height"].std(ddof=1)),
        "coordination_mean": float(table["coordination_estimate"].mean()),
        "coordination_sd": float(table["coordination_estimate"].std(ddof=1)),
        "coordination_definition": "centre distance <= 1.01 dp",
        "contact_coordination_0pct_mean": float(
            table["contact_coordination_estimate_0pct"].mean()
        ),
        "near_contact_coordination_5pct_mean": float(
            table["near_contact_coordination_estimate_5pct"].mean()
        ),
        "widest_path_diameter_ratio_mean": float(table["widest_path_diameter_ratio"].mean()),
        "widest_path_diameter_ratio_sd": float(table["widest_path_diameter_ratio"].std(ddof=1)),
        "rdf_first_peak_r_over_dp_mean": float(table["rdf_first_peak_r_over_dp"].mean()),
        "rdf_first_peak_r_over_dp_sd": float(table["rdf_first_peak_r_over_dp"].std(ddof=1)),
        "fabric_anisotropy_mean": float(table["fabric_anisotropy"].mean()),
        "fabric_anisotropy_sd": float(table["fabric_anisotropy"].std(ddof=1)),
        "rdf_definition": "edge-safe reference particles; shell counts normalized by occupied-bed number density",
        "fabric_definition": "unit branch-vector dyads for centre distance <= 1.01 dp",
        "face_resolution": args.face_resolution,
    }
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "independent_bed_structure_metrics.csv", index=False)
    rdf_table = pd.concat(rdf_frames, ignore_index=True)
    rdf_table.to_csv(out_dir / "independent_bed_radial_distribution.csv", index=False)
    plot_structure_descriptors(table, rdf_table, out_dir)
    (out_dir / "independent_bed_structure_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print(json.dumps(summary, indent=2))
    return 0 if len(table) == 3 and hashes_unique and comparable else 2


if __name__ == "__main__":
    raise SystemExit(main())
