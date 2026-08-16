#!/usr/bin/env python3
"""Analyze the separate size-loading branch with 50 micrometre numerical CT."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_open_outlet_transport import (  # noqa: E402
    analyze_case,
    file_sha256,
    load_clean_domain_metrics,
    read_type2_frame,
    sorted_dump_paths,
    verify_unique_xhigh_removal_input,
    write_case_outputs,
)
from analyze_delaunay_pore_throats import read_liggghts_centres  # noqa: E402


VOXEL_SIZE_M = 5.0e-5
DOMAIN = (0.045, 0.015, 0.01325)
BED_RADIUS_M = 5.0e-4
EXPECTED_LOADING_CASES = {
    (0.10, 3000),
    (0.10, 30000),
    (0.20, 3000),
    (0.20, 10000),
    (0.20, 30000),
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--bed-data", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--include-incomplete-ct",
        action="store_true",
        help=(
            "Voxelize the latest saved frame of incomplete cases for research "
            "monitoring. These rows retain their incomplete status and remain "
            "excluded from final figures and manuscript conclusions."
        ),
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Write numerical tables and metadata only; defer formal figures to R.",
    )
    return parser.parse_args()


def ct_snapshot_scope(status: str, include_incomplete: bool) -> str | None:
    """Return the permitted CT snapshot scope without upgrading case status."""
    if str(status).startswith("complete"):
        return "complete_terminal_frame"
    if include_incomplete:
        return "incomplete_latest_saved_frame"
    return None


def read_final_type2_spheres(
    case_dir: Path,
    domain: tuple[float, float, float] = DOMAIN,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Read the last unambiguous type-2 frame and retain intersecting spheres."""
    paths = sorted_dump_paths(case_dir)
    if not paths:
        raise FileNotFoundError(f"No trajectory dumps in {case_dir}")
    path = paths[-1]
    frame = read_type2_frame(path)
    centres = np.column_stack((frame.x, frame.y, frame.z))
    if not np.isfinite(centres).all():
        raise ValueError(f"CT dump lacks finite x/y/z coordinates: {path}")
    domain_upper = np.asarray(domain, dtype=float)
    intersects = np.all(centres + frame.radii[:, None] > 0.0, axis=1) & np.all(
        centres - frame.radii[:, None] < domain_upper, axis=1
    )
    return centres[intersects], frame.radii[intersects], frame.timestep


def classify_final_type2_inventory(
    case_dir: Path,
    physical_bed_length_m: float = DOMAIN[0],
) -> dict[str, int | bool]:
    """Partition the final in-domain fine particles by axial centre position.

    Centre-based upstream, packed-section and downstream-buffer categories are
    mutually exclusive. CT inclusion remains sphere-intersection based and is
    reported separately because particles straddling a physical plane can
    contribute solid volume to the packed section from either side.
    """
    if physical_bed_length_m <= 0.0:
        raise ValueError("physical_bed_length_m must be positive")
    paths = sorted_dump_paths(case_dir)
    if not paths:
        raise FileNotFoundError(f"No trajectory dumps in {case_dir}")
    frame = read_type2_frame(paths[-1])
    x = np.asarray(frame.x, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError(f"Final type-2 frame lacks finite x coordinates: {paths[-1]}")
    upstream = int(np.sum(x < 0.0))
    packed = int(np.sum((x >= 0.0) & (x < physical_bed_length_m)))
    downstream = int(np.sum(x >= physical_bed_length_m))
    total = len(x)
    return {
        "final_frame_fine_particle_count": total,
        "fine_particle_centres_upstream_final": upstream,
        "fine_particle_centres_in_bed_final": packed,
        "fine_particle_centres_downstream_buffer_final": downstream,
        "final_inventory_partition_closed": upstream + packed + downstream == total,
    }


def voxel_shape(domain: tuple[float, float, float] = DOMAIN, voxel_size: float = VOXEL_SIZE_M) -> tuple[int, int, int]:
    """Return counts of voxel centres lying strictly inside the physical domain."""
    if voxel_size <= 0.0 or any(length <= 0.0 for length in domain):
        raise ValueError("domain lengths and voxel_size must be positive")
    counts = []
    for length in domain:
        candidates = np.arange(int(np.ceil(length / voxel_size)), dtype=float)
        count = int(np.sum((candidates + 0.5) * voxel_size < length))
        if count <= 0:
            raise ValueError("physical domain is too small to contain a voxel centre")
        counts.append(count)
    return tuple(counts)


def physical_domain_from_bed_centres(
    bed_centres: np.ndarray,
    bed_radius_m: float = BED_RADIUS_M,
    lid_clearance_m: float = 1.0e-6,
) -> tuple[float, float, float]:
    """Return the fixed CT domain bounded by the packing-specific physical lid."""
    if bed_centres.ndim != 2 or bed_centres.shape[1] != 3 or len(bed_centres) == 0:
        raise ValueError("bed_centres must be a nonempty (n, 3) array")
    top = float(np.max(bed_centres[:, 2] + bed_radius_m) + lid_clearance_m)
    return (DOMAIN[0], DOMAIN[1], top)


def voxelize_spheres(
    centres: np.ndarray,
    radii: np.ndarray,
    domain: tuple[float, float, float] = DOMAIN,
    voxel_size: float = VOXEL_SIZE_M,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    """Voxelize spheres by visiting only each sphere's axis-aligned bounding box."""
    shape = voxel_shape(domain, voxel_size)
    solid = np.zeros(shape, dtype=bool) if initial is None else initial.copy()
    if len(centres) != len(radii):
        raise ValueError("centres and radii must have equal lengths")
    for centre, radius in zip(centres, radii):
        lower = np.maximum(0, np.floor((centre - radius) / voxel_size).astype(int))
        upper = np.minimum(shape, np.ceil((centre + radius) / voxel_size).astype(int) + 1)
        if np.any(upper <= lower):
            continue
        x = (np.arange(lower[0], upper[0]) + 0.5) * voxel_size - centre[0]
        y = (np.arange(lower[1], upper[1]) + 0.5) * voxel_size - centre[1]
        z = (np.arange(lower[2], upper[2]) + 0.5) * voxel_size - centre[2]
        inside = x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None, :] ** 2 <= radius**2
        solid[lower[0] : upper[0], lower[1] : upper[1], lower[2] : upper[2]] |= inside
    return solid


def void_connectivity_metrics(solid: np.ndarray) -> dict[str, float | bool | int]:
    """Return fixed-domain and void-normalized 6-connected pore metrics.

    The fixed-domain connected-void volume fraction is the appropriate basis
    for clean-to-loaded connectivity loss because its denominator does not
    change as solids are added. The fraction of current void that remains inlet
    connected is retained as a separate topological descriptor.
    """
    if solid.ndim != 3 or solid.size == 0:
        raise ValueError("solid must be a nonempty 3D array")
    void = ~solid
    connected = inlet_connected_void_mask(solid)
    void_count = int(np.sum(void))
    connected_count = int(np.sum(connected))
    return {
        "void_voxel_count": void_count,
        "connected_void_voxel_count": connected_count,
        "void_volume_fraction": void_count / solid.size,
        "connected_void_volume_fraction": connected_count / solid.size,
        "connected_fraction_of_void": (
            0.0 if void_count == 0 else connected_count / void_count
        ),
        "reaches_outlet": bool(np.any(connected[-1, :, :])),
    }


def inlet_connected_void_mask(solid: np.ndarray) -> np.ndarray:
    """Return the 6-connected void mask propagated from the inlet plane."""
    if solid.ndim != 3 or solid.size == 0:
        raise ValueError("solid must be a nonempty 3D array")
    void = ~solid
    seed = np.zeros_like(void)
    seed[0, :, :] = void[0, :, :]
    structure = ndimage.generate_binary_structure(3, 1)
    return ndimage.binary_propagation(seed, structure=structure, mask=void)


def axial_connected_void_area_metrics(
    baseline_solid: np.ndarray,
    current_solid: np.ndarray,
    voxel_size_m: float = VOXEL_SIZE_M,
) -> dict[str, float]:
    """Quantify the strongest axial constriction of inlet-connected void.

    Connected area is evaluated on every cross-section normal to the flow
    direction. The maximum clean-to-loaded relative loss identifies a local
    constriction that can be obscured by a domain-averaged connected-volume
    metric. This remains a voxel-geometric measure, not a solved flow area.
    """
    profile = axial_connected_void_area_profile(
        baseline_solid, current_solid, voxel_size_m=voxel_size_m
    )
    clean_fraction = profile["clean_connected_area_fraction"]
    loaded_fraction = profile["loaded_connected_area_fraction"]
    relative_loss = profile["connected_area_loss_fraction"]
    valid = clean_fraction > 0.0
    maximum_loss_index = int(np.argmax(relative_loss))
    clean_bottleneck_index = int(np.argmin(np.where(valid, clean_fraction, np.inf)))
    loaded_bottleneck_index = int(np.argmin(np.where(valid, loaded_fraction, np.inf)))
    clean_bottleneck = float(clean_fraction[clean_bottleneck_index])
    loaded_bottleneck = float(loaded_fraction[loaded_bottleneck_index])
    plane_area_m2 = baseline_solid.shape[1] * baseline_solid.shape[2] * voxel_size_m**2
    return {
        "max_axial_connected_area_loss": float(relative_loss[maximum_loss_index]),
        "maximum_connected_area_loss_x_m": float(
            (maximum_loss_index + 0.5) * voxel_size_m
        ),
        "maximum_loss_clean_connected_area_m2": float(
            clean_fraction[maximum_loss_index] * plane_area_m2
        ),
        "maximum_loss_loaded_connected_area_m2": float(
            loaded_fraction[maximum_loss_index] * plane_area_m2
        ),
        "clean_bottleneck_connected_area_fraction": clean_bottleneck,
        "loaded_bottleneck_connected_area_fraction": loaded_bottleneck,
        "bottleneck_connected_area_loss": float(
            np.clip(
                (clean_bottleneck - loaded_bottleneck) / clean_bottleneck,
                0.0,
                1.0,
            )
        ),
        "clean_bottleneck_x_m": float((clean_bottleneck_index + 0.5) * voxel_size_m),
        "loaded_bottleneck_x_m": float((loaded_bottleneck_index + 0.5) * voxel_size_m),
    }


def axial_connected_void_area_profile(
    baseline_solid: np.ndarray,
    current_solid: np.ndarray,
    voxel_size_m: float = VOXEL_SIZE_M,
) -> dict[str, np.ndarray]:
    """Return clean and loaded inlet-connected cross-sectional area profiles."""
    if baseline_solid.shape != current_solid.shape or baseline_solid.ndim != 3:
        raise ValueError("baseline_solid and current_solid must be matching 3D arrays")
    if baseline_solid.size == 0 or voxel_size_m <= 0.0:
        raise ValueError("solid arrays and voxel_size_m must be positive")
    if np.any(baseline_solid & ~current_solid):
        raise ValueError("current_solid cannot remove baseline solid voxels")
    clean = inlet_connected_void_mask(baseline_solid)
    loaded = inlet_connected_void_mask(current_solid)
    clean_fraction = np.mean(clean, axis=(1, 2))
    loaded_fraction = np.mean(loaded, axis=(1, 2))
    valid = clean_fraction > 0.0
    if not np.any(valid):
        raise ValueError("baseline has no inlet-connected axial cross-section")
    relative_loss = np.zeros_like(clean_fraction)
    relative_loss[valid] = np.clip(
        (clean_fraction[valid] - loaded_fraction[valid]) / clean_fraction[valid],
        0.0,
        1.0,
    )
    return {
        "x_m": (np.arange(len(clean_fraction), dtype=float) + 0.5) * voxel_size_m,
        "clean_connected_area_fraction": clean_fraction,
        "loaded_connected_area_fraction": loaded_fraction,
        "connected_area_loss_fraction": relative_loss,
    }


def inlet_connected_void_fraction(solid: np.ndarray) -> tuple[float, bool]:
    """Return the inlet-connected share of current void and outlet reachability."""
    metrics = void_connectivity_metrics(solid)
    return float(metrics["connected_fraction_of_void"]), bool(metrics["reaches_outlet"])


def connected_void_loss_decomposition(
    baseline: dict[str, float | bool | int],
    current: dict[str, float | bool | int],
) -> dict[str, float | int]:
    """Decompose connected-void loss into occupation and isolation terms.

    In voxel counts, ``C0 - Ct = (V0 - Vt) + [(Vt - Ct) - (V0 - C0)]``,
    where ``V`` is total void and ``C`` is inlet-connected void. The first
    contribution is direct solid occupation. The second is the change in void
    that remains present but is disconnected from the inlet. A negative second
    term means that added solid occupied previously disconnected void.
    """
    required = {"void_voxel_count", "connected_void_voxel_count"}
    for name, metrics in (("baseline", baseline), ("current", current)):
        missing = required.difference(metrics)
        if missing:
            raise ValueError(f"{name} connectivity metrics lack {sorted(missing)}")
    v0 = int(baseline["void_voxel_count"])
    c0 = int(baseline["connected_void_voxel_count"])
    vt = int(current["void_voxel_count"])
    ct = int(current["connected_void_voxel_count"])
    if min(v0, c0, vt, ct) < 0 or c0 > v0 or ct > vt:
        raise ValueError("Connectivity voxel counts are inconsistent")
    if c0 == 0:
        raise ValueError("Baseline has no inlet-connected void voxels")
    total = (c0 - ct) / c0
    occupation = (v0 - vt) / c0
    disconnected_change = ((vt - ct) - (v0 - c0)) / c0
    return {
        "baseline_disconnected_void_voxel_count": v0 - c0,
        "combined_disconnected_void_voxel_count": vt - ct,
        "connected_void_loss_fraction": total,
        "direct_void_occupation_contribution_to_connected_loss": occupation,
        "disconnected_void_change_contribution_to_connected_loss": disconnected_change,
        "connected_void_loss_decomposition_residual": (
            total - occupation - disconnected_change
        ),
    }


def axial_porosity(solid: np.ndarray) -> np.ndarray:
    """Return yz-averaged porosity for every axial voxel plane."""
    return np.mean(~solid, axis=(1, 2))


def kozeny_carman_resistance_ratio(
    baseline_porosity: np.ndarray,
    current_porosity: np.ndarray,
) -> float:
    """Return the integrated viscous-resistance ratio from axial porosity.

    The common Kozeny constant, characteristic hydraulic length, fluid
    viscosity, velocity, and axial voxel width cancel in the dirty-to-clean
    ratio. The calculation therefore isolates the axial-porosity contribution
    while holding size-distribution-dependent specific surface and tortuosity
    fixed. It is a porosity-only resistance estimate, not a solved pressure
    drop or a complete permeability prediction.
    """
    baseline = np.asarray(baseline_porosity, dtype=float)
    current = np.asarray(current_porosity, dtype=float)
    if baseline.shape != current.shape or baseline.ndim != 1 or baseline.size == 0:
        raise ValueError("baseline_porosity and current_porosity must be nonempty matching 1D arrays")
    if not (np.isfinite(baseline).all() and np.isfinite(current).all()):
        raise ValueError("porosity profiles must contain only finite values")
    if np.any((baseline < 0.0) | (baseline > 1.0) | (current < 0.0) | (current > 1.0)):
        raise ValueError("porosity values must lie in [0, 1]")

    def resistance_density(epsilon: np.ndarray) -> np.ndarray:
        bounded = np.clip(epsilon, 1.0e-6, 1.0)
        return (1.0 - bounded) ** 2 / bounded**3

    clean_resistance = float(np.sum(resistance_density(baseline)))
    if clean_resistance <= 0.0:
        raise ValueError("baseline profile has zero Kozeny-Carman resistance")
    return float(np.sum(resistance_density(current)) / clean_resistance)


def configure_style() -> None:
    """Apply compact publication plotting defaults."""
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


def porosity_loss_spatial_extent(
    x_m: np.ndarray,
    baseline_porosity: np.ndarray,
    combined_porosity: np.ndarray,
) -> dict[str, float]:
    """Return axial concentration depths of fine-particle-induced pore loss."""
    x = np.asarray(x_m, dtype=float)
    baseline = np.asarray(baseline_porosity, dtype=float)
    combined = np.asarray(combined_porosity, dtype=float)
    if x.ndim != 1 or baseline.shape != x.shape or combined.shape != x.shape:
        raise ValueError("x and porosity profiles must be matching 1D arrays")
    if not np.isfinite(x).all() or not np.isfinite(baseline).all() or not np.isfinite(combined).all():
        raise ValueError("spatial pore-loss profiles must be finite")
    absolute_loss = np.clip(baseline - combined, 0.0, None)
    total_loss = float(np.sum(absolute_loss))
    relative_loss = np.divide(
        absolute_loss,
        np.maximum(baseline, 1.0e-12),
        out=np.zeros_like(absolute_loss),
        where=baseline > 0.0,
    )
    result = {
        "porosity_loss_axial_centroid_m": float("nan"),
        "porosity_loss_x50_m": float("nan"),
        "porosity_loss_x90_m": float("nan"),
        "porosity_loss_x95_m": float("nan"),
        "porosity_loss_furthest_occupied_x_m": float("nan"),
        "maximum_local_porosity_loss_position_m": float("nan"),
    }
    for limit_m in (0.001, 0.002, 0.005, 0.010):
        result[f"porosity_loss_fraction_within_{int(limit_m * 1000)}mm"] = 0.0
    if total_loss <= 0.0:
        return result
    cumulative = np.cumsum(absolute_loss) / total_loss
    result["porosity_loss_axial_centroid_m"] = float(
        np.sum(x * absolute_loss) / total_loss
    )
    for fraction, name in ((0.50, "x50"), (0.90, "x90"), (0.95, "x95")):
        index = min(
            int(np.searchsorted(cumulative + 1.0e-12, fraction, side="left")),
            len(x) - 1,
        )
        result[f"porosity_loss_{name}_m"] = float(x[index])
    occupied = np.flatnonzero(absolute_loss > 0.0)
    result["porosity_loss_furthest_occupied_x_m"] = float(x[occupied[-1]])
    result["maximum_local_porosity_loss_position_m"] = float(
        x[int(np.argmax(relative_loss))]
    )
    for limit_m in (0.001, 0.002, 0.005, 0.010):
        result[f"porosity_loss_fraction_within_{int(limit_m * 1000)}mm"] = float(
            np.sum(absolute_loss[x <= limit_m]) / total_loss
        )
    return result


def format_case_label(df_over_dp: float, supplied_count: int) -> str:
    """Return a publication-facing size-ratio and loading label."""
    return rf"$d_f/d_p={float(df_over_dp):.2f}$, $N_f={int(supplied_count)}$"


def fine_to_bed_solid_volume_ratio(
    df_over_dp: float,
    fine_particle_count: int,
    bed_particle_count: int,
) -> float:
    """Return supplied fine-solid volume divided by bed-particle solid volume."""
    ratio = float(df_over_dp)
    n_fine = int(fine_particle_count)
    n_bed = int(bed_particle_count)
    if not np.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("df_over_dp must be finite and positive")
    if n_fine < 0 or n_bed <= 0:
        raise ValueError(
            "fine_particle_count must be nonnegative and bed_particle_count positive"
        )
    return (n_fine / n_bed) * ratio**3


def observable_separation_summary(completed: pd.DataFrame) -> dict[str, object]:
    """Pair breakthrough and structural responses without assuming independence."""
    columns = [
        "run_id",
        "df_over_dp",
        "debris_total_number",
        "btc_final",
        "connectivity_loss",
        "direct_void_occupation_contribution_to_connected_loss",
        "disconnected_void_change_contribution_to_connected_loss",
        "connected_void_loss_decomposition_residual",
        "max_local_porosity_loss",
        "max_axial_connected_area_loss",
        "bottleneck_connected_area_loss",
        "kozeny_carman_viscous_resistance_increase",
    ]
    if len(completed) != 5 or not set(columns).issubset(completed.columns):
        raise ValueError("observable separation requires five complete loading cases")
    observed_design = {
        (round(float(ratio), 8), int(count))
        for ratio, count in zip(
            completed["df_over_dp"], completed["debris_total_number"]
        )
    }
    if observed_design != EXPECTED_LOADING_CASES:
        raise ValueError(
            "observable separation does not match the declared five size-loading cases"
        )
    paired = completed[columns].copy().sort_values(
        ["df_over_dp", "debris_total_number"]
    )
    numeric = columns[1:]
    if not np.isfinite(paired[numeric].to_numpy(dtype=float)).all():
        raise ValueError("observable separation inputs must be finite")
    if "intended_fine_to_bed_solid_volume_ratio" in completed.columns:
        loading_by_run = completed.set_index("run_id")[
            "intended_fine_to_bed_solid_volume_ratio"
        ]
        paired["intended_fine_to_bed_solid_volume_ratio"] = paired["run_id"].map(
            loading_by_run
        )
    else:
        paired["intended_fine_to_bed_solid_volume_ratio"] = [
            fine_to_bed_solid_volume_ratio(ratio, count, 10000)
            for ratio, count in zip(
                paired["df_over_dp"], paired["debris_total_number"]
            )
        ]
    if not np.isfinite(
        paired["intended_fine_to_bed_solid_volume_ratio"].to_numpy(dtype=float)
    ).all():
        raise ValueError("fine-solid loading ratios must be finite")

    def association(response: str) -> dict[str, object]:
        x = paired["btc_final"].to_numpy(dtype=float)
        y = paired[response].to_numpy(dtype=float)
        statistic = spearmanr(x, y)
        discordant = 0
        comparable = 0
        pair_records: list[dict[str, object]] = []
        for left in range(len(x)):
            for right in range(left + 1, len(x)):
                x_delta = x[right] - x[left]
                y_delta = y[right] - y[left]
                if x_delta == 0.0 or y_delta == 0.0:
                    pair_records.append(
                        {
                            "left_run_id": str(paired.iloc[left]["run_id"]),
                            "right_run_id": str(paired.iloc[right]["run_id"]),
                            "btc_difference_right_minus_left": float(x_delta),
                            "response_difference_right_minus_left": float(y_delta),
                            "comparison": "tied_or_noncomparable",
                        }
                    )
                    continue
                comparable += 1
                is_discordant = bool(np.sign(x_delta) != np.sign(y_delta))
                discordant += int(is_discordant)
                pair_records.append(
                    {
                        "left_run_id": str(paired.iloc[left]["run_id"]),
                        "right_run_id": str(paired.iloc[right]["run_id"]),
                        "btc_difference_right_minus_left": float(x_delta),
                        "response_difference_right_minus_left": float(y_delta),
                        "comparison": "discordant" if is_discordant else "concordant",
                    }
                )
        rho = float(statistic.statistic)
        concordant = comparable - discordant
        return {
            "spearman_rho_descriptive": rho if np.isfinite(rho) else None,
            "spearman_p_value_descriptive": (
                float(statistic.pvalue) if np.isfinite(statistic.pvalue) else None
            ),
            "comparable_case_pairs": comparable,
            "rank_concordant_case_pairs": concordant,
            "rank_discordant_case_pairs": discordant,
            "rank_discordant_fraction_of_comparable_pairs": (
                None if comparable == 0 else discordant / comparable
            ),
            "pair_records": pair_records,
        }

    def loading_association(response: str) -> dict[str, float | int | None]:
        """Return a descriptive five-case rank relation with fine-solid loading."""
        statistic = spearmanr(
            paired["intended_fine_to_bed_solid_volume_ratio"].to_numpy(
                dtype=float
            ),
            paired[response].to_numpy(dtype=float),
        )
        return {
            "case_count": len(paired),
            "spearman_rho_descriptive": (
                float(statistic.statistic)
                if np.isfinite(statistic.statistic)
                else None
            ),
            "spearman_p_value_descriptive": (
                float(statistic.pvalue) if np.isfinite(statistic.pvalue) else None
            ),
        }

    return {
        "scope": (
            "five-case paired descriptive comparison; distinct observables do not imply "
            "statistical or causal independence"
        ),
        "case_count": 5,
        "case_records": paired.to_dict(orient="records"),
        "btc_vs_connectivity_loss": association("connectivity_loss"),
        "btc_vs_disconnected_void_change": association(
            "disconnected_void_change_contribution_to_connected_loss"
        ),
        "btc_vs_max_local_porosity_loss": association("max_local_porosity_loss"),
        "btc_vs_max_axial_connected_area_loss": association(
            "max_axial_connected_area_loss"
        ),
        "btc_vs_bottleneck_connected_area_loss": association(
            "bottleneck_connected_area_loss"
        ),
        "btc_vs_viscous_resistance_increase": association(
            "kozeny_carman_viscous_resistance_increase"
        ),
        "fine_solid_loading_response": {
            "coordinate": "(N_f/N_b)*(d_f/d_p)^3",
            "scope": (
                "five-case descriptive ordering; size ratio and supplied solid "
                "volume are not independently varied over a factorial design"
            ),
            "btc": loading_association("btc_final"),
            "connectivity_loss": loading_association("connectivity_loss"),
            "direct_void_occupation": loading_association(
                "direct_void_occupation_contribution_to_connected_loss"
            ),
            "disconnected_void_change": loading_association(
                "disconnected_void_change_contribution_to_connected_loss"
            ),
            "max_local_porosity_loss": loading_association(
                "max_local_porosity_loss"
            ),
            "max_axial_connected_area_loss": loading_association(
                "max_axial_connected_area_loss"
            ),
            "bottleneck_connected_area_loss": loading_association(
                "bottleneck_connected_area_loss"
            ),
            "viscous_resistance_increase": loading_association(
                "kozeny_carman_viscous_resistance_increase"
            ),
        },
        "connected_void_loss_decomposition": {
            "identity": (
                "connected_void_loss = direct_void_occupation + "
                "disconnected_void_change"
            ),
            "maximum_absolute_closure_residual": float(
                np.max(
                    np.abs(
                        paired[
                            "connected_void_loss_decomposition_residual"
                        ].to_numpy(dtype=float)
                    )
                )
            ),
            "scope": (
                "direct occupation and retained-void isolation are separated; "
                "a negative disconnected-void change denotes occupation of "
                "void that was already disconnected in the clean voxel mask"
            ),
        },
    }


def add_porosity_loss_localization_metrics(
    summary: pd.DataFrame,
    bed_length_m: float = DOMAIN[0],
) -> pd.DataFrame:
    """Add dimensionless measures of axial porosity-loss localization."""
    if bed_length_m <= 0.0:
        raise ValueError("bed_length_m must be positive")
    required = {
        "max_local_porosity_loss",
        "mean_local_porosity_loss",
        "porosity_loss_axial_centroid_m",
        "porosity_loss_x90_m",
    }
    missing = required.difference(summary.columns)
    if missing:
        raise ValueError(f"porosity-loss table lacks columns: {sorted(missing)}")
    enriched = summary.copy()
    maximum = pd.to_numeric(enriched["max_local_porosity_loss"], errors="coerce").to_numpy(dtype=float)
    mean = pd.to_numeric(enriched["mean_local_porosity_loss"], errors="coerce").to_numpy(dtype=float)
    enriched["peak_to_mean_local_porosity_loss_ratio"] = np.divide(
        maximum,
        mean,
        out=np.full_like(maximum, np.nan),
        where=np.isfinite(maximum) & np.isfinite(mean) & (mean > 0.0),
    )
    enriched["porosity_loss_axial_centroid_over_bed_length"] = (
        pd.to_numeric(
            enriched["porosity_loss_axial_centroid_m"], errors="coerce"
        )
        / bed_length_m
    )
    enriched["porosity_loss_x90_over_bed_length"] = (
        pd.to_numeric(enriched["porosity_loss_x90_m"], errors="coerce")
        / bed_length_m
    )
    return enriched


def snapshot_loading_pair_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    """Compare each same-size loading snapshot with its lowest-loading case.

    Incomplete rows remain explicitly labelled. Ratios from this table describe
    only the latest saved frames and cannot be substituted for terminal loading
    responses.
    """
    required = {
        "run_id",
        "status",
        "ct_snapshot_scope",
        "df_over_dp",
        "debris_total_number",
        "inserted_count_final",
        "fine_particle_centres_in_bed_final",
        "intersecting_fine_to_bed_solid_volume_ratio",
        "max_local_porosity_loss",
        "mean_local_porosity_loss",
        "connectivity_loss",
        "kozeny_carman_viscous_resistance_increase",
        "porosity_loss_x90_m",
        "peak_to_mean_local_porosity_loss_ratio",
        "porosity_loss_axial_centroid_over_bed_length",
        "porosity_loss_x90_over_bed_length",
        "porosity_loss_fraction_within_1mm",
    }
    missing = required.difference(summary.columns)
    if missing:
        raise ValueError(f"CT snapshot table lacks columns: {sorted(missing)}")

    def finite_ratio(numerator: float, denominator: float) -> float:
        if not np.isfinite(numerator) or not np.isfinite(denominator):
            return float("nan")
        return float("nan") if denominator == 0.0 else numerator / denominator

    rows: list[dict[str, object]] = []
    available = summary.dropna(subset=["ct_snapshot_scope"]).copy()
    for ratio, group in available.groupby("df_over_dp", sort=True):
        ordered = group.sort_values("debris_total_number").reset_index(drop=True)
        if len(ordered) < 2:
            continue
        baseline = ordered.iloc[0]
        for _, candidate in ordered.iloc[1:].iterrows():
            row: dict[str, object] = {
                "df_over_dp": float(ratio),
                "baseline_run_id": str(baseline["run_id"]),
                "candidate_run_id": str(candidate["run_id"]),
                "baseline_status": str(baseline["status"]),
                "candidate_status": str(candidate["status"]),
                "baseline_ct_snapshot_scope": str(baseline["ct_snapshot_scope"]),
                "candidate_ct_snapshot_scope": str(candidate["ct_snapshot_scope"]),
                "intended_count_ratio": finite_ratio(
                    float(candidate["debris_total_number"]),
                    float(baseline["debris_total_number"]),
                ),
            }
            for column in (
                "inserted_count_final",
                "fine_particle_centres_in_bed_final",
                "intersecting_fine_to_bed_solid_volume_ratio",
                "max_local_porosity_loss",
                "mean_local_porosity_loss",
                "connectivity_loss",
                "kozeny_carman_viscous_resistance_increase",
                "porosity_loss_x90_m",
                "peak_to_mean_local_porosity_loss_ratio",
                "porosity_loss_axial_centroid_over_bed_length",
                "porosity_loss_x90_over_bed_length",
                "porosity_loss_fraction_within_1mm",
            ):
                row[f"{column}_candidate_to_baseline"] = finite_ratio(
                    float(candidate[column]), float(baseline[column])
                )
            row["comparison_scope"] = (
                "latest saved CT frames; incomplete candidates are not terminal responses"
            )
            rows.append(row)
    return pd.DataFrame(rows)


def plot_geometric_clogging_summary(
    completed: pd.DataFrame,
    profile_table: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot the CT-derived axial, connectivity, and inventory responses."""
    configure_style()
    fig, axes_grid = plt.subplots(
        2,
        2,
        figsize=(7.2, 6.1),
        constrained_layout=True,
    )
    axes = axes_grid.ravel()
    styles = ["-", "--", ":", "-.", (0, (5, 2))]
    colors = ["#2F5597", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]
    ordered = completed.sort_values(["df_over_dp", "debris_total_number"])
    case_labels = {
        str(row.run_id): format_case_label(
            float(row.df_over_dp), int(row.debris_total_number)
        )
        for row in completed.itertuples()
    }
    for row, style, color in zip(ordered.itertuples(), styles, colors):
        run_id = str(row.run_id)
        group = profile_table.loc[profile_table["run_id"].astype(str) == run_id]
        axes[0].plot(
            group["x_m"].to_numpy(dtype=float) * 1000.0,
            group["local_porosity_loss"].to_numpy(dtype=float),
            linestyle=style,
            color=color,
            label=case_labels[run_id],
        )
    axes[0].set_xlabel("Axial position, $x$ (mm)")
    axes[0].set_ylabel("Local porosity-loss ratio")
    axes[0].legend(fontsize=8, loc="upper right")

    markers = ["o", "s", "^", "D", "v"]
    for (_, row), marker, color in zip(ordered.iterrows(), markers, colors):
        axes[1].scatter(
            row["max_local_porosity_loss"],
            row["connectivity_loss"],
            marker=marker,
            facecolors="none",
            edgecolors=color,
            s=28,
            label=case_labels[str(row["run_id"])],
        )
    axes[1].set_xlabel("Maximum local porosity-loss ratio")
    axes[1].set_ylabel("Inlet-connected void loss")
    axes[1].legend(fontsize=8, loc="lower right")

    for position, (_, row) in enumerate(ordered.iterrows()):
        local = 100.0 * float(row["max_axial_connected_area_loss"])
        bottleneck = 100.0 * float(row["bottleneck_connected_area_loss"])
        axes[2].plot(
            [position, position],
            [bottleneck, local],
            color="#B8C2CC",
            linewidth=0.9,
            zorder=1,
        )
        axes[2].scatter(
            position, local, marker="o", s=28, color="#C44E52",
            edgecolor="white", linewidth=0.5, zorder=3,
        )
        axes[2].scatter(
            position, bottleneck, marker="D", s=24, color="#008C95",
            edgecolor="white", linewidth=0.5, zorder=3,
        )

    labels = [
        rf"${float(row.df_over_dp):.2f}$"
        + "\n"
        + rf"${int(row.debris_total_number):,}$"
        for row in ordered.itertuples()
    ]
    locations = [
        ("upstream_centre_fraction_of_inserted", "Upstream", "#DCE6F1", ""),
        ("in_bed_centre_fraction_of_inserted", "Bed", "#008C95", ".."),
        ("downstream_buffer_centre_fraction_of_inserted", "Buffer", "#D89B2B", "//"),
        ("removed_outlet_fraction_of_inserted", "Removed", "#C44E52", "xx"),
    ]
    bottom = np.zeros(len(ordered), dtype=float)
    positions = np.arange(len(ordered))
    for column, label, color, hatch in locations:
        values = ordered[column].to_numpy(dtype=float)
        axes[3].bar(
            positions,
            values,
            bottom=bottom,
            color=color,
            edgecolor="black",
            linewidth=0.6,
            hatch=hatch,
            label=label,
        )
        bottom += values
    axes[2].set_xticks(positions, labels)
    axes[2].set_ylim(bottom=0.0)
    axes[2].set_xlabel(r"$d_f/d_p$ (top); supplied count, $N_f$ (bottom)")
    axes[2].set_ylabel("Connected-area loss (%)")
    axes[2].scatter([], [], marker="o", color="#C44E52", label="Maximum plane-wise")
    axes[2].scatter([], [], marker="D", color="#008C95", label="Bottleneck area")
    axes[2].legend(fontsize=8, loc="upper left")

    axes[3].set_xticks(positions, labels)
    axes[3].set_ylim(0.0, 1.0)
    axes[3].set_xlabel(r"$d_f/d_p$ (top); supplied count, $N_f$ (bottom)")
    axes[3].set_ylabel("Fraction of inserted particles")
    axes[3].legend(
        fontsize=8,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.20),
        columnspacing=0.8,
        handlelength=1.6,
    )
    for axis, label in zip(axes, ("(a)", "(b)", "(c)", "(d)")):
        axis.text(
            -0.16,
            1.04,
            label,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            clip_on=False,
        )
    fig.savefig(out_dir / "geometric_clogging_ct_summary.pdf")
    fig.savefig(out_dir / "geometric_clogging_ct_summary.eps", format="eps")
    fig.savefig(out_dir / "geometric_clogging_ct_summary.tiff", dpi=500)
    fig.savefig(out_dir / "geometric_clogging_ct_summary.png", dpi=500)
    plt.close(fig)


def plot_connected_void_loss_decomposition(
    completed: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot direct pore occupation and retained-void isolation contributions."""
    required = {
        "df_over_dp",
        "debris_total_number",
        "connected_void_loss_fraction",
        "direct_void_occupation_contribution_to_connected_loss",
        "disconnected_void_change_contribution_to_connected_loss",
    }
    missing = required.difference(completed.columns)
    if missing or completed.empty:
        raise ValueError(f"Connected-void decomposition lacks columns: {sorted(missing)}")
    ordered = completed.sort_values(["df_over_dp", "debris_total_number"])
    direct = 100.0 * ordered[
        "direct_void_occupation_contribution_to_connected_loss"
    ].to_numpy(dtype=float)
    disconnected = 100.0 * ordered[
        "disconnected_void_change_contribution_to_connected_loss"
    ].to_numpy(dtype=float)
    total = 100.0 * ordered["connected_void_loss_fraction"].to_numpy(dtype=float)
    if not np.isfinite(np.column_stack([direct, disconnected, total])).all():
        raise ValueError("Connected-void decomposition contains non-finite values")

    configure_style()
    fig, axis = plt.subplots(figsize=(6.8, 3.2))
    positions = np.arange(len(ordered), dtype=float)
    axis.bar(
        positions,
        direct,
        width=0.62,
        color="#56B4E9",
        edgecolor="#2F5597",
        linewidth=0.7,
        hatch="//",
        label="Direct void occupation",
    )
    axis.bar(
        positions,
        disconnected,
        width=0.62,
        bottom=direct,
        color="#D55E00",
        edgecolor="#8F3C00",
        linewidth=0.7,
        label="Change in disconnected retained void",
    )
    axis.scatter(
        positions,
        total,
        marker="D",
        s=24,
        color="#009E73",
        edgecolor="white",
        linewidth=0.6,
        zorder=4,
        label="Total inlet-connected void loss",
    )
    axis.axhline(0.0, color="#777777", linewidth=0.75)
    labels = [
        rf"{float(row.df_over_dp):.2f}" + "\n" + f"{int(row.debris_total_number)}"
        for row in ordered.itertuples()
    ]
    axis.set_xticks(positions, labels)
    axis.set_xlabel(r"$d_f/d_p$; supplied particle count, $N_f$")
    axis.set_ylabel("Contribution (% of clean inlet-connected void)")
    axis.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.20))
    fig.tight_layout()
    base = out_dir / "connected_void_loss_decomposition"
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".eps"), format="eps")
    fig.savefig(base.with_suffix(".tiff"), dpi=500)
    fig.savefig(base.with_suffix(".png"), dpi=500)
    plt.close(fig)


def plot_connected_area_constriction_summary(
    completed: pd.DataFrame,
    profile_table: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot local connected-area loss against the controlling bottleneck loss."""
    required_summary = {
        "run_id",
        "df_over_dp",
        "debris_total_number",
        "max_axial_connected_area_loss",
        "bottleneck_connected_area_loss",
    }
    required_profile = {"run_id", "x_m", "connected_area_loss_fraction"}
    if missing := required_summary.difference(completed.columns):
        raise ValueError(f"connected-area summary lacks columns: {sorted(missing)}")
    if missing := required_profile.difference(profile_table.columns):
        raise ValueError(f"connected-area profiles lack columns: {sorted(missing)}")
    ordered = completed.sort_values(["df_over_dp", "debris_total_number"])
    if ordered.empty:
        raise ValueError("at least one completed connected-area case is required")
    numeric = ordered[
        ["max_axial_connected_area_loss", "bottleneck_connected_area_loss"]
    ].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or np.any((numeric < 0.0) | (numeric > 1.0)):
        raise ValueError("connected-area losses must be finite fractions in [0, 1]")

    configure_style()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.35),
        gridspec_kw={"width_ratios": [0.95, 1.35]},
        constrained_layout=True,
    )
    positions = np.arange(len(ordered), dtype=float)
    local_loss = 100.0 * numeric[:, 0]
    bottleneck_loss = 100.0 * numeric[:, 1]
    for position, local, bottleneck in zip(positions, local_loss, bottleneck_loss):
        axes[0].plot(
            [position, position],
            [bottleneck, local],
            color="#B8C2CC",
            linewidth=0.9,
            zorder=1,
        )
    axes[0].scatter(
        positions,
        local_loss,
        marker="o",
        s=34,
        color="#C44E52",
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
        label="Maximum plane-wise loss",
    )
    axes[0].scatter(
        positions,
        bottleneck_loss,
        marker="D",
        s=30,
        color="#008C95",
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
        label="Bottleneck-area loss",
    )
    labels = [
        rf"{float(row.df_over_dp):.2f}" + "\n" + f"{int(row.debris_total_number)}"
        for row in ordered.itertuples()
    ]
    axes[0].set_xticks(positions, labels)
    axes[0].set_xlabel(r"$d_f/d_p$; supplied count, $N_f$")
    axes[0].set_ylabel("Connected-area loss (%)")
    axes[0].set_ylim(bottom=0.0)
    axes[0].legend(loc="upper left", fontsize=8)

    colors = ["#244B74", "#008C95", "#C44E52", "#D89B2B", "#6F7C8E"]
    styles = ["-", "--", "-.", ":", (0, (5, 2))]
    labels_by_run = {
        str(row.run_id): format_case_label(
            float(row.df_over_dp), int(row.debris_total_number)
        )
        for row in ordered.itertuples()
    }
    profiles = profile_table[
        profile_table["run_id"].astype(str).isin(labels_by_run)
    ]
    for (run_id, group), color, style in zip(
        profiles.groupby("run_id", sort=True), colors, styles
    ):
        x_mm = 1000.0 * group["x_m"].to_numpy(dtype=float)
        loss = 100.0 * group["connected_area_loss_fraction"].to_numpy(dtype=float)
        axes[1].plot(
            x_mm,
            loss,
            color=color,
            linestyle=style,
            label=labels_by_run[str(run_id)],
        )
    axes[1].axvspan(0.0, 1.0, color="#D89B2B", alpha=0.09, linewidth=0.0)
    axes[1].set_xlim(0.0, 5.0)
    axes[1].set_ylim(bottom=0.0)
    axes[1].set_xlabel("Axial distance from inlet (mm)")
    axes[1].set_ylabel("Plane-wise connected-area loss (%)")
    axes[1].legend(loc="upper right", fontsize=8, ncol=2)
    for axis, label in zip(axes, ("(a)", "(b)")):
        axis.text(
            -0.15,
            1.04,
            label,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            clip_on=False,
        )
    base = out_dir / "connected_area_constriction_summary"
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".eps"), format="eps")
    fig.savefig(base.with_suffix(".tiff"), dpi=500)
    fig.savefig(base.with_suffix(".png"), dpi=500)
    plt.close(fig)


def plot_incomplete_snapshot_axial_loss(
    summary: pd.DataFrame,
    profile_table: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot entrance-region porosity loss with incomplete cases labelled."""
    required_summary = {"run_id", "df_over_dp", "debris_total_number", "status"}
    required_profile = {"run_id", "x_m", "local_porosity_loss"}
    if missing := required_summary.difference(summary.columns):
        raise ValueError(f"snapshot summary lacks columns: {sorted(missing)}")
    if missing := required_profile.difference(profile_table.columns):
        raise ValueError(f"snapshot profiles lack columns: {sorted(missing)}")
    configure_style()
    fig, axis = plt.subplots(figsize=(7.1, 3.35), constrained_layout=True)
    styles = [
        ("#2F5597", "-"),
        ("#56B4E9", "--"),
        ("#009E73", ":"),
        ("#E69F00", "-."),
        ("#D55E00", (0, (5, 2))),
    ]
    records = summary.set_index("run_id")
    groups = list(profile_table.groupby("run_id", sort=True))
    if len(groups) > len(styles):
        raise ValueError("snapshot plot supports at most five loading cases")
    for (run_id, group), (color, line_style) in zip(groups, styles):
        row = records.loc[str(run_id)]
        suffix = "" if str(row["status"]).startswith("complete") else " (incomplete snapshot)"
        label = (
            format_case_label(float(row["df_over_dp"]), int(row["debris_total_number"]))
            + suffix
        )
        axis.plot(
            1000.0 * group["x_m"].to_numpy(dtype=float),
            100.0 * group["local_porosity_loss"].to_numpy(dtype=float),
            color=color,
            linestyle=line_style,
            linewidth=1.1,
            label=label,
        )
    axis.set_xlim(0.0, 5.0)
    axis.set_xlabel("Axial distance from bed inlet (mm)")
    axis.set_ylabel("Local porosity loss (%)")
    axis.legend(loc="upper right", ncol=2, fontsize=8)
    for suffix, kwargs in {
        "pdf": {},
        "eps": {"format": "eps"},
        "png": {"dpi": 500},
        "tiff": {"dpi": 500},
    }.items():
        fig.savefig(out_dir / f"incomplete_snapshot_axial_porosity_loss.{suffix}", **kwargs)
    plt.close(fig)


def main() -> int:
    """Audit trajectories, reconstruct CT volumes, and quantify geometric occlusion."""
    args = parse_args()
    project = Path(args.project_root).resolve()
    manifest = pd.read_csv(args.manifest)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bed_data_path = Path(args.bed_data).resolve()
    bed_data_sha256 = file_sha256(bed_data_path)
    bed_centres = read_liggghts_centres(bed_data_path)
    physical_domain = physical_domain_from_bed_centres(bed_centres)
    domain_upper = np.asarray(physical_domain, dtype=float)
    bed_centres = bed_centres[
        np.all(bed_centres + BED_RADIUS_M > 0.0, axis=1)
        & np.all(bed_centres - BED_RADIUS_M < domain_upper, axis=1)
    ]
    bed_solid = voxelize_spheres(
        bed_centres,
        np.full(len(bed_centres), BED_RADIUS_M),
        domain=physical_domain,
    )
    baseline_porosity = axial_porosity(bed_solid)
    baseline_connectivity = void_connectivity_metrics(bed_solid)
    bed_particle_count = len(bed_centres)
    nominal_bed_particle_solid_volume = (
        bed_particle_count * (4.0 / 3.0) * np.pi * BED_RADIUS_M**3
    )
    clean_void_voxels = int(np.sum(~bed_solid))
    rows = []
    profiles = []
    for record in manifest.to_dict(orient="records"):
        run_id = str(record["run_id"])
        case_dir = project / str(record["case_dir"])
        clean_domain_metrics = load_clean_domain_metrics(
            case_dir,
            physical_domain[0],
            physical_domain[1],
            physical_domain[2],
        )
        if (
            Path(str(clean_domain_metrics["accepted_bed_data_path"])).resolve()
            != bed_data_path
            or clean_domain_metrics["accepted_bed_data_sha256"] != bed_data_sha256
        ):
            raise ValueError(f"Clogging case {run_id} does not use the declared canonical bed")
        audit, time_series, coarse_profile, first_passage = analyze_case(
            case_dir=case_dir,
            run_id=run_id,
            outlet_m=0.045,
            total_injected=int(record["debris_total_number"]),
            dt_s=float(record["dt_s"]),
            expected_time_s=float(record["observation_time_s"]) + 0.0005,
            n_bins=45,
            initial_porosity=float(clean_domain_metrics["porosity"]),
            domain_y_m=physical_domain[1],
            domain_z_m=physical_domain[2],
            clean_domain_metadata={
                f"profile_clean_domain_{key}": value
                for key, value in clean_domain_metrics.items()
                if key != "porosity"
            },
            unique_xhigh_removal_verified=verify_unique_xhigh_removal_input(
                case_dir / "in.debris_injection"
            )["unique_xhigh_removal_verified"],
        )
        write_case_outputs(out_dir, run_id, audit, time_series, coarse_profile, first_passage)
        snapshot_scope = ct_snapshot_scope(
            str(audit["status"]), args.include_incomplete_ct
        )
        if snapshot_scope is None:
            rows.append({**record, **audit})
            continue
        fine_centres, fine_radii, final_step = read_final_type2_spheres(
            case_dir, domain=physical_domain
        )
        final_inventory = classify_final_type2_inventory(
            case_dir, physical_bed_length_m=physical_domain[0]
        )
        if (
            not final_inventory["final_inventory_partition_closed"]
            or int(final_inventory["final_frame_fine_particle_count"])
            != int(audit["in_domain_fine_count_final"])
        ):
            raise ValueError(f"Final fine-particle inventory does not close for {run_id}")
        combined = voxelize_spheres(
            fine_centres,
            fine_radii,
            domain=physical_domain,
            initial=bed_solid,
        )
        current_porosity = axial_porosity(combined)
        denominator = np.maximum(baseline_porosity, 1.0e-12)
        local_loss = np.clip((baseline_porosity - current_porosity) / denominator, 0.0, 1.0)
        current_connectivity = void_connectivity_metrics(combined)
        connected_area_metrics = axial_connected_void_area_metrics(
            bed_solid, combined, voxel_size_m=VOXEL_SIZE_M
        )
        connected_area_profile = axial_connected_void_area_profile(
            bed_solid, combined, voxel_size_m=VOXEL_SIZE_M
        )
        connectivity_decomposition = connected_void_loss_decomposition(
            baseline_connectivity, current_connectivity
        )
        baseline_connected_volume = float(
            baseline_connectivity["connected_void_volume_fraction"]
        )
        current_connected_volume = float(
            current_connectivity["connected_void_volume_fraction"]
        )
        connectivity_loss = (
            0.0
            if baseline_connected_volume == 0.0
            else (baseline_connected_volume - current_connected_volume)
            / baseline_connected_volume
        )
        hydraulic_resistance_ratio = kozeny_carman_resistance_ratio(
            baseline_porosity, current_porosity
        )
        achieved = int(audit["inserted_count_final"])
        intended = int(record["debris_total_number"])
        if achieved <= 0 or intended <= 0:
            raise ValueError(f"Positive inserted and intended counts are required for {run_id}")
        removed = int(audit["removed_count_final"])
        upstream_centres = int(final_inventory["fine_particle_centres_upstream_final"])
        bed_centres_final = int(final_inventory["fine_particle_centres_in_bed_final"])
        downstream_centres = int(
            final_inventory["fine_particle_centres_downstream_buffer_final"]
        )
        accounting_total = upstream_centres + bed_centres_final + downstream_centres + removed
        if accounting_total != achieved:
            raise ValueError(
                f"Inserted/location/removed particle balance does not close for {run_id}: "
                f"{accounting_total}/{achieved}"
            )
        configured_radius = float(record["df_over_dp"]) * 1.0e-3 / 2.0
        achieved_volume = achieved * (4.0 / 3.0) * np.pi * configured_radius**3
        nominal_intersecting_particle_volume = float(
            np.sum((4.0 / 3.0) * np.pi * fine_radii**3)
        )
        added_solid_voxels = int(np.sum(combined & ~bed_solid))
        voxelized_added_solid_volume = added_solid_voxels * VOXEL_SIZE_M**3
        x = (np.arange(len(local_loss)) + 0.5) * VOXEL_SIZE_M
        spatial_extent = porosity_loss_spatial_extent(
            x, baseline_porosity, current_porosity
        )
        row = {
            **record,
            **audit,
            "ct_snapshot_scope": snapshot_scope,
            "eligible_for_final_ct_interpretation": (
                snapshot_scope == "complete_terminal_frame"
            ),
            **final_inventory,
            "final_dump_timestep": final_step,
            "fine_particles_intersecting_bed_final": len(fine_centres),
            "insertion_completion_fraction": achieved / intended,
            "upstream_centre_fraction_of_inserted": upstream_centres / achieved,
            "in_bed_centre_fraction_of_inserted": bed_centres_final / achieved,
            "downstream_buffer_centre_fraction_of_inserted": downstream_centres
            / achieved,
            "removed_outlet_fraction_of_inserted": removed / achieved,
            "final_location_and_removal_fraction_sum": accounting_total / achieved,
            "achieved_fine_volume_m3": achieved_volume,
            "bed_particle_count": bed_particle_count,
            "nominal_bed_particle_solid_volume_m3": nominal_bed_particle_solid_volume,
            "intended_fine_to_bed_solid_volume_ratio": fine_to_bed_solid_volume_ratio(
                float(record["df_over_dp"]), intended, bed_particle_count
            ),
            "achieved_fine_to_bed_solid_volume_ratio": fine_to_bed_solid_volume_ratio(
                float(record["df_over_dp"]), achieved, bed_particle_count
            ),
            "nominal_volume_of_intersecting_particles_m3": nominal_intersecting_particle_volume,
            "intersecting_fine_to_bed_solid_volume_ratio": (
                nominal_intersecting_particle_volume
                / nominal_bed_particle_solid_volume
            ),
            "nominal_intersecting_particle_volume_fraction_of_injected": (
                0.0
                if achieved_volume == 0.0
                else nominal_intersecting_particle_volume / achieved_volume
            ),
            "voxelized_added_solid_volume_m3": voxelized_added_solid_volume,
            "voxelized_added_solid_fraction_of_domain": added_solid_voxels
            / combined.size,
            "voxelized_added_solid_fraction_of_clean_void": (
                0.0 if clean_void_voxels == 0 else added_solid_voxels / clean_void_voxels
            ),
            "voxelized_to_nominal_intersecting_volume_ratio": (
                float("nan")
                if nominal_intersecting_particle_volume == 0.0
                else voxelized_added_solid_volume
                / nominal_intersecting_particle_volume
            ),
            "baseline_voxel_porosity": float(np.mean(~bed_solid)),
            "combined_voxel_porosity": float(np.mean(~combined)),
            "baseline_inlet_connected_fraction_of_void": float(
                baseline_connectivity["connected_fraction_of_void"]
            ),
            "combined_inlet_connected_fraction_of_void": float(
                current_connectivity["connected_fraction_of_void"]
            ),
            "baseline_inlet_connected_void_volume_fraction": baseline_connected_volume,
            "combined_inlet_connected_void_volume_fraction": current_connected_volume,
            "connectivity_loss": connectivity_loss,
            **connectivity_decomposition,
            **connected_area_metrics,
            "baseline_reaches_outlet": bool(baseline_connectivity["reaches_outlet"]),
            "combined_reaches_outlet": bool(current_connectivity["reaches_outlet"]),
            "max_local_porosity_loss": float(np.max(local_loss)),
            "mean_local_porosity_loss": float(np.mean(local_loss)),
            "kozeny_carman_viscous_resistance_ratio": hydraulic_resistance_ratio,
            "kozeny_carman_viscous_resistance_increase": hydraulic_resistance_ratio - 1.0,
            "voxel_size_m": VOXEL_SIZE_M,
            **spatial_extent,
        }
        rows.append(row)
        profiles.extend(
            {
                "run_id": run_id,
                "x_m": x_value,
                "baseline_porosity": eps0,
                "combined_porosity": eps,
                "local_porosity_loss": loss,
                "clean_connected_area_fraction": clean_area,
                "loaded_connected_area_fraction": loaded_area,
                "connected_area_loss_fraction": area_loss,
            }
            for x_value, eps0, eps, loss, clean_area, loaded_area, area_loss in zip(
                x,
                baseline_porosity,
                current_porosity,
                local_loss,
                connected_area_profile["clean_connected_area_fraction"],
                connected_area_profile["loaded_connected_area_fraction"],
                connected_area_profile["connected_area_loss_fraction"],
            )
        )
        projection = np.mean(combined.astype(float) - bed_solid.astype(float), axis=1).T
        np.savez_compressed(
            out_dir / "cases" / run_id / "ct_profiles_and_projection.npz",
            x_m=x,
            baseline_porosity=baseline_porosity,
            combined_porosity=current_porosity,
            local_porosity_loss=local_loss,
            clean_connected_area_fraction=connected_area_profile[
                "clean_connected_area_fraction"
            ],
            loaded_connected_area_fraction=connected_area_profile[
                "loaded_connected_area_fraction"
            ],
            connected_area_loss_fraction=connected_area_profile[
                "connected_area_loss_fraction"
            ],
            fine_projection_xz=projection,
        )

    summary = add_porosity_loss_localization_metrics(pd.DataFrame(rows))
    profile_table = pd.DataFrame(profiles)
    summary.to_csv(out_dir / "geometric_clogging_results.csv", index=False)
    if args.include_incomplete_ct:
        snapshot_loading_pair_comparison(summary).to_csv(
            out_dir / "geometric_clogging_snapshot_loading_pairs.csv", index=False
        )
    profile_table.to_csv(out_dir / "geometric_clogging_axial_profiles.csv", index=False)
    spatial_columns = [
        "run_id",
        "df_over_dp",
        "debris_total_number",
        "porosity_loss_axial_centroid_m",
        "porosity_loss_x50_m",
        "porosity_loss_x90_m",
        "porosity_loss_x95_m",
        "porosity_loss_furthest_occupied_x_m",
        "maximum_local_porosity_loss_position_m",
        "porosity_loss_fraction_within_1mm",
        "porosity_loss_fraction_within_2mm",
        "porosity_loss_fraction_within_5mm",
        "porosity_loss_fraction_within_10mm",
    ]
    spatial_table = summary.loc[
        summary["status"].astype(str).str.startswith("complete")
    ].reindex(columns=spatial_columns)
    spatial_table.to_csv(
        out_dir / "geometric_clogging_spatial_extent.csv", index=False
    )
    metadata = {
        "voxel_size_m": VOXEL_SIZE_M,
        "physical_domain_m": list(physical_domain),
        "accepted_bed_data_path": str(bed_data_path),
        "accepted_bed_data_sha256": bed_data_sha256,
        "shape_xyz": list(bed_solid.shape),
        "baseline_inlet_connected_fraction_of_void": float(
            baseline_connectivity["connected_fraction_of_void"]
        ),
        "baseline_inlet_connected_void_volume_fraction": float(
            baseline_connectivity["connected_void_volume_fraction"]
        ),
        "baseline_reaches_outlet": bool(baseline_connectivity["reaches_outlet"]),
        "connectivity_loss_definition": "Relative loss of inlet-connected void voxel volume, normalized by the clean-bed inlet-connected void voxel volume in the same fixed domain.",
        "connectivity_loss_decomposition": "Connected-void loss equals direct void occupation plus the change in void that remains present but is disconnected from the inlet; all terms are normalized by clean-bed inlet-connected void volume.",
        "disconnected_void_change_sign": "A positive value denotes newly isolated retained void; a negative value denotes preferential occupation of void that was already disconnected in the clean voxel mask.",
        "void_connectivity_stencil": "6-neighbour face connectivity",
        "axial_connected_area_definition": "Fraction of each yz plane occupied by void voxels connected to the inlet through 6-neighbour paths.",
        "bottleneck_connected_area_loss_definition": "Relative change between the minimum loaded and minimum clean inlet-connected cross-sectional area fractions; the minimizing axial location may shift after loading.",
        "maximum_connected_area_loss_definition": "Maximum plane-wise relative loss of inlet-connected cross-sectional area at the same axial location.",
        "hydraulic_proxy": "Axially integrated Kozeny-Carman resistance estimate derived only from the resolved axial porosity profile; common dimensional factors cancel against the clean bed.",
        "fine_solid_loading_coordinate": "Phi_f=(N_f/N_b)*(d_f/d_p)^3, supplied fine-solid volume divided by bed-particle solid volume.",
        "interpretation_boundary": "Resolved geometric occupation and an axial-porosity-only resistance estimate; no solved pressure field, complete permeability prediction or two-way gas feedback.",
        "include_incomplete_ct": bool(args.include_incomplete_ct),
        "incomplete_snapshot_boundary": (
            "Rows labelled incomplete_latest_saved_frame are research-monitoring "
            "snapshots. They are excluded from final figures and manuscript conclusions."
        ),
    }
    (out_dir / "geometric_clogging_ct_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    completed = summary[summary["status"].astype(str).str.startswith("complete")]
    if len(completed) == 5:
        separation = observable_separation_summary(completed)
        (out_dir / "breakthrough_clogging_observable_separation.json").write_text(
            json.dumps(separation, indent=2), encoding="utf-8"
        )
    if not args.no_plot and not completed.empty and not profile_table.empty:
        configure_style()
        completed_profiles = profile_table[
            profile_table["run_id"].isin(completed["run_id"])
        ]
        plot_geometric_clogging_summary(completed, completed_profiles, out_dir)
        plot_connected_void_loss_decomposition(completed, out_dir)
        plot_connected_area_constriction_summary(
            completed, completed_profiles, out_dir
        )

        fig, axis = plt.subplots(figsize=(3.45, 3.1))
        marker_by_ratio = {0.10: "o", 0.20: "s"}
        color_by_ratio = {0.10: "#2F5597", 0.20: "#D55E00"}
        for ratio, group in completed.groupby("df_over_dp", sort=True):
            axis.scatter(
                group["btc_final"],
                100.0 * group["kozeny_carman_viscous_resistance_increase"],
                marker=marker_by_ratio.get(float(ratio), "D"),
                facecolors="none",
                edgecolors=color_by_ratio.get(float(ratio), "#009E73"),
                s=34,
                label=rf"$d_f/d_p={float(ratio):g}$",
            )
            for _, row in group.iterrows():
                axis.annotate(
                    f"{int(row['debris_total_number'])}",
                    (
                        float(row["btc_final"]),
                        100.0 * float(row["kozeny_carman_viscous_resistance_increase"]),
                    ),
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=8,
                )
        axis.set_xlabel(r"Final breakthrough, $\mathit{BTC}$")
        axis.set_ylabel("Axial-porosity-only resistance estimate (%)")
        axis.legend(title="Size ratio", fontsize=8, title_fontsize=8)
        fig.savefig(out_dir / "breakthrough_vs_hydraulic_degradation.pdf")
        fig.savefig(out_dir / "breakthrough_vs_hydraulic_degradation.eps", format="eps")
        fig.savefig(out_dir / "breakthrough_vs_hydraulic_degradation.tiff", dpi=500)
        fig.savefig(out_dir / "breakthrough_vs_hydraulic_degradation.png", dpi=500)
        plt.close(fig)
    if not args.no_plot and args.include_incomplete_ct and not profile_table.empty:
        plot_incomplete_snapshot_axial_loss(summary, profile_table, out_dir)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
