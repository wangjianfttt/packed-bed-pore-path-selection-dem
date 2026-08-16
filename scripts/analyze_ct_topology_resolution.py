#!/usr/bin/env python3
"""Evaluate Euler density and interface box dimension across CT resolutions."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.measure import euler_number


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_ct_resolution_convergence import (  # noqa: E402
    BED_RADIUS_M,
    build_clean_resolution_state,
    physical_domain_from_bed_centres,
)
from analyze_delaunay_pore_throats import read_liggghts_centres  # noqa: E402
from analyze_geometric_clogging_branch import voxelize_spheres  # noqa: E402
from analyze_open_outlet_transport import read_type2_frame  # noqa: E402


DEFAULT_VOXEL_SIZES_UM = (100.0, 50.0, 25.0)
DEFAULT_PHYSICAL_BOX_SIZES_MM = (0.2, 0.4, 0.8, 1.6, 3.2)
VOID_CONNECTIVITY = 1
VOID_CONNECTIVITY_DESCRIPTION = (
    "6-neighbour face connectivity for foreground void with complementary "
    "26-neighbour connectivity for the non-void phase"
)
DOMAIN_BOUNDARY_CONVENTION = (
    "Finite clipped physical domain; exterior voxels are not added and domain "
    "faces are not counted as pore-solid interface"
)
BOX_PARTITION_CONVENTION = (
    "At each scale, nonempty-box counts are averaged over the eight Cartesian "
    "combinations of zero and half-box origin shifts; incomplete domain-edge "
    "boxes are padded only with false exterior values"
)


def pore_solid_interface(void_mask: np.ndarray) -> np.ndarray:
    """Return void voxels sharing a face with the solid phase.

    Domain boundaries are not counted as pore--solid interface because the
    dilation starts only from solid voxels represented inside the CT domain.
    """
    if not isinstance(void_mask, np.ndarray) or void_mask.ndim != 3:
        raise ValueError("void_mask must be a three-dimensional numpy array")
    if void_mask.size == 0:
        raise ValueError("void_mask must not be empty")
    void = void_mask.astype(bool, copy=False)
    structure = ndimage.generate_binary_structure(3, 1)
    return void & ndimage.binary_dilation(~void, structure=structure)


def physical_sizes_to_voxel_counts(
    physical_box_sizes_m: np.ndarray, voxel_size_m: float
) -> np.ndarray:
    """Convert common physical box sizes to exact integer voxel counts."""
    scales = np.asarray(physical_box_sizes_m, dtype=float)
    if voxel_size_m <= 0.0 or scales.ndim != 1 or len(scales) < 3:
        raise ValueError("positive voxel size and at least three box sizes are required")
    if not np.isfinite(scales).all() or np.any(scales <= 0.0):
        raise ValueError("physical box sizes must be finite and positive")
    counts = np.rint(scales / voxel_size_m).astype(int)
    if np.any(counts < 1) or not np.allclose(
        counts * voxel_size_m, scales, rtol=0.0, atol=1.0e-12
    ):
        raise ValueError("every physical box size must be an integer voxel multiple")
    if len(np.unique(counts)) != len(counts):
        raise ValueError("physical box sizes collapse to duplicate voxel counts")
    return counts


def count_nonempty_boxes(
    mask: np.ndarray,
    box_voxels: int,
    lower_padding_voxels: tuple[int, int, int] = (0, 0, 0),
) -> int:
    """Count boxes at one origin, padding outside the finite domain as false."""
    if mask.ndim != 3 or mask.size == 0 or box_voxels <= 0:
        raise ValueError("a nonempty 3D mask and positive box size are required")
    lower = np.asarray(lower_padding_voxels, dtype=int)
    if (
        lower.shape != (3,)
        or np.any(lower < 0)
        or np.any(lower >= box_voxels)
    ):
        raise ValueError("lower padding must contain three offsets within one box")
    padded_shape = tuple(
        int(np.ceil((length + int(before)) / box_voxels)) * box_voxels
        for length, before in zip(mask.shape, lower)
    )
    padded = np.zeros(padded_shape, dtype=bool)
    slices = tuple(
        slice(int(before), int(before) + length)
        for before, length in zip(lower, mask.shape)
    )
    padded[slices] = mask
    blocks = padded.reshape(
        padded_shape[0] // box_voxels,
        box_voxels,
        padded_shape[1] // box_voxels,
        box_voxels,
        padded_shape[2] // box_voxels,
        box_voxels,
    )
    return int(blocks.any(axis=(1, 3, 5)).sum())


def translated_box_counts(mask: np.ndarray, box_voxels: int) -> np.ndarray:
    """Return eight counts from zero/half-box shifts along each axis."""
    if box_voxels < 2:
        raise ValueError("translated box counting requires at least two voxels per box")
    half = box_voxels // 2
    offsets = [
        (x, y, z)
        for x in (0, half)
        for y in (0, half)
        for z in (0, half)
    ]
    return np.asarray(
        [
            count_nonempty_boxes(
                mask, box_voxels, lower_padding_voxels=offset
            )
            for offset in offsets
        ],
        dtype=int,
    )


def interface_box_dimension(
    void_mask: np.ndarray,
    voxel_size_m: float,
    physical_box_sizes_m: np.ndarray,
) -> dict[str, object]:
    """Fit an apparent finite-range box exponent for the pore--solid interface.

    The fit uses the same physical box sizes at every voxel resolution. This
    prevents a nominally identical voxel-count range from representing
    different physical length scales.
    """
    interface = pore_solid_interface(void_mask)
    counts_voxel = physical_sizes_to_voxel_counts(
        np.asarray(physical_box_sizes_m, dtype=float), voxel_size_m
    )
    if np.any(counts_voxel > min(interface.shape)):
        raise ValueError("a physical box size exceeds the smallest CT dimension")
    counts_by_origin = [
        translated_box_counts(interface, int(size)) for size in counts_voxel
    ]
    counts = np.asarray(
        [float(np.mean(values)) for values in counts_by_origin], dtype=float
    )
    if np.any(counts <= 0.0):
        raise ValueError("every selected scale must contain interface voxels")
    scales = np.asarray(physical_box_sizes_m, dtype=float)
    x = np.log(1.0 / scales)
    y = np.log(counts)
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    residual = float(np.sum((y - predicted) ** 2))
    total = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 if total == 0.0 else 1.0 - residual / total
    return {
        "interface_box_dimension": float(slope),
        "interface_box_fit_r2": float(r2),
        "physical_box_sizes_m": scales.tolist(),
        "box_sizes_voxels": counts_voxel.tolist(),
        "interface_box_counts_mean": counts.tolist(),
        "interface_box_counts_by_origin": [
            values.tolist() for values in counts_by_origin
        ],
        "box_origin_count_per_scale": 8,
        "interface_voxel_count": int(interface.sum()),
        "box_counting_scope": (
            "Apparent exponent over the listed finite physical scales; not a "
            "scale-invariant material fractal dimension."
        ),
    }


def topology_metrics(
    solid: np.ndarray,
    voxel_size_m: float,
    physical_box_sizes_m: np.ndarray,
) -> dict[str, object]:
    """Return pore Euler density and interface box-counting quantities."""
    if not isinstance(solid, np.ndarray) or solid.ndim != 3 or solid.size == 0:
        raise ValueError("solid must be a nonempty three-dimensional numpy array")
    if voxel_size_m <= 0.0:
        raise ValueError("voxel_size_m must be positive")
    void = ~solid.astype(bool, copy=False)
    physical_volume_m3 = float(solid.size * voxel_size_m**3)
    chi = int(euler_number(void, connectivity=VOID_CONNECTIVITY))
    result = {
        "pore_euler_characteristic": chi,
        "pore_euler_density_m3": chi / physical_volume_m3,
        "physical_voxel_volume_m3": physical_volume_m3,
        "void_fraction": float(void.mean()),
        "void_connectivity_definition": VOID_CONNECTIVITY_DESCRIPTION,
        "domain_boundary_convention": DOMAIN_BOUNDARY_CONVENTION,
        "box_partition_convention": BOX_PARTITION_CONVENTION,
    }
    result.update(interface_box_dimension(void, voxel_size_m, physical_box_sizes_m))
    return result


def compare_clean_loaded(
    clean_solid: np.ndarray,
    loaded_solid: np.ndarray,
    voxel_size_m: float,
    physical_box_sizes_m: np.ndarray,
) -> dict[str, object]:
    """Return clean, loaded and signed topology changes at one resolution."""
    if clean_solid.shape != loaded_solid.shape:
        raise ValueError("clean and loaded CT arrays must have identical shapes")
    if np.any(clean_solid & ~loaded_solid):
        raise ValueError("loaded solid must contain the complete clean solid mask")
    clean = topology_metrics(clean_solid, voxel_size_m, physical_box_sizes_m)
    loaded = topology_metrics(loaded_solid, voxel_size_m, physical_box_sizes_m)
    return {
        "voxel_size_m": float(voxel_size_m),
        "nx": int(clean_solid.shape[0]),
        "ny": int(clean_solid.shape[1]),
        "nz": int(clean_solid.shape[2]),
        "clean": clean,
        "loaded": loaded,
        "delta_pore_euler_characteristic": int(
            loaded["pore_euler_characteristic"] - clean["pore_euler_characteristic"]
        ),
        "delta_pore_euler_density_m3": float(
            loaded["pore_euler_density_m3"] - clean["pore_euler_density_m3"]
        ),
        "delta_interface_box_dimension": float(
            loaded["interface_box_dimension"] - clean["interface_box_dimension"]
        ),
    }


def read_intersecting_fine_spheres(
    dump_path: Path, domain: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Read type-2 spheres intersecting the physical packed section."""
    frame = read_type2_frame(dump_path)
    centres = np.column_stack((frame.x, frame.y, frame.z)).astype(float)
    radii = np.asarray(frame.radii, dtype=float)
    upper = np.asarray(domain, dtype=float)
    intersects = np.all(centres + radii[:, None] > 0.0, axis=1) & np.all(
        centres - radii[:, None] < upper, axis=1
    )
    return (
        centres[intersects],
        radii[intersects],
        int(frame.timestep),
        int(len(frame.ids)),
    )


def file_sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest for one provenance source."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_terminal_transport_audit(
    audit_path: Path,
    *,
    expected_timestep: int,
    expected_injected_particles: int,
    frame_particle_count: int,
) -> dict[str, object]:
    """Bind one terminal CT frame to the completed transport particle balance."""
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    issues = audit.get("issues", "")
    issues_empty = issues in ("", [], None)
    inserted = int(audit.get("inserted_count_final", -1))
    in_domain = int(audit.get("in_domain_fine_count_final", -1))
    removed = int(audit.get("removed_count_final", -1))
    checks = {
        "status_complete": str(audit.get("status", "")).startswith("complete"),
        "issues_empty": issues_empty,
        "terminal_timestep_matches": int(audit.get("last_timestep", -1))
        == expected_timestep,
        "inserted_count_matches": inserted == expected_injected_particles,
        "frame_count_matches_in_domain": frame_particle_count == in_domain,
        "inventory_balance_closes": in_domain + removed == inserted,
        "open_collector_accounting_passed": audit.get(
            "open_collector_particle_accounting_passed"
        )
        is True,
        "unique_xhigh_removal_verified": audit.get(
            "unique_xhigh_removal_verified"
        )
        is True,
        "thermo_atom_conservation_passed": audit.get(
            "thermo_atom_conservation_passed"
        )
        is True,
        "never_observed_inserted_zero": int(
            audit.get("never_observed_inserted_count", -1)
        )
        == 0,
        "reappeared_after_removal_zero": int(
            audit.get("reappeared_after_removal_count", -1)
        )
        == 0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(
            f"Terminal transport audit does not support CT frame: {failed}"
        )
    return {
        "transport_audit_sha256": file_sha256(audit_path),
        "inserted_count_final": inserted,
        "in_domain_fine_count_final": in_domain,
        "removed_count_final": removed,
        "inventory_balance_closed": True,
    }


def parse_args() -> argparse.Namespace:
    """Parse CT sources, common scales and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bed-data", required=True)
    parser.add_argument("--fine-dump", required=True)
    parser.add_argument("--transport-audit")
    parser.add_argument("--expected-timestep", type=int)
    parser.add_argument("--expected-injected-particles", type=int)
    parser.add_argument("--case-label", required=True)
    parser.add_argument(
        "--voxel-sizes-um", nargs="+", type=float, default=DEFAULT_VOXEL_SIZES_UM
    )
    parser.add_argument(
        "--box-sizes-mm",
        nargs="+",
        type=float,
        default=DEFAULT_PHYSICAL_BOX_SIZES_MM,
    )
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Reconstruct clean and loaded CT masks and save topology comparisons."""
    args = parse_args()
    bed_path = Path(args.bed_data).resolve()
    dump_path = Path(args.fine_dump).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    bed_centres = read_liggghts_centres(bed_path)
    domain = physical_domain_from_bed_centres(bed_centres)
    upper = np.asarray(domain, dtype=float)
    bed_centres = bed_centres[
        np.all(bed_centres + BED_RADIUS_M > 0.0, axis=1)
        & np.all(bed_centres - BED_RADIUS_M < upper, axis=1)
    ]
    fine_centres, fine_radii, timestep, frame_particle_count = read_intersecting_fine_spheres(
        dump_path, domain
    )
    if (args.transport_audit is None) != (
        args.expected_timestep is None or args.expected_injected_particles is None
    ):
        raise ValueError(
            "transport audit, expected timestep and expected injected particles "
            "must be supplied together"
        )
    provenance: dict[str, object] = {}
    if args.transport_audit is not None:
        if timestep != args.expected_timestep:
            raise ValueError(
                f"CT dump timestep {timestep} does not match {args.expected_timestep}"
            )
        provenance = validate_terminal_transport_audit(
            Path(args.transport_audit).resolve(),
            expected_timestep=args.expected_timestep,
            expected_injected_particles=args.expected_injected_particles,
            frame_particle_count=frame_particle_count,
        )
    source_metadata = {
        "source_dump_sha256": file_sha256(dump_path),
        "accepted_bed_data_sha256": file_sha256(bed_path),
        "source_frame_fine_particle_count": frame_particle_count,
        "fine_particles_intersecting_physical_ct_domain": int(len(fine_centres)),
        "physical_domain_x_m": float(domain[0]),
        "physical_domain_y_m": float(domain[1]),
        "physical_domain_z_m": float(domain[2]),
        "physical_box_sizes_mm": ",".join(
            f"{float(value):g}" for value in args.box_sizes_mm
        ),
        "void_connectivity_definition": VOID_CONNECTIVITY_DESCRIPTION,
        "domain_boundary_convention": DOMAIN_BOUNDARY_CONVENTION,
        "box_partition_convention": BOX_PARTITION_CONVENTION,
        **provenance,
    }
    physical_scales = 1.0e-3 * np.asarray(args.box_sizes_mm, dtype=float)
    rows: list[dict[str, object]] = []
    nested: list[dict[str, object]] = []
    for voxel_size_um in args.voxel_sizes_um:
        print(
            f"Starting CT topology reconstruction at {voxel_size_um:g} um...",
            flush=True,
        )
        voxel_size_m = float(voxel_size_um) * 1.0e-6
        state = build_clean_resolution_state(
            bed_centres, voxel_size_m, domain=domain, bed_radius_m=BED_RADIUS_M
        )
        clean_solid = np.asarray(state["solid"], dtype=bool)
        loaded_solid = voxelize_spheres(
            fine_centres,
            fine_radii,
            domain=domain,
            voxel_size=voxel_size_m,
            initial=clean_solid,
        )
        comparison = compare_clean_loaded(
            clean_solid, loaded_solid, voxel_size_m, physical_scales
        )
        nested.append(comparison)
        rows.append(
            {
                "case_label": args.case_label,
                "timestep": timestep,
                **source_metadata,
                "voxel_size_um": voxel_size_um,
                "clean_pore_euler_characteristic": comparison["clean"][
                    "pore_euler_characteristic"
                ],
                "loaded_pore_euler_characteristic": comparison["loaded"][
                    "pore_euler_characteristic"
                ],
                "delta_pore_euler_density_m3": comparison[
                    "delta_pore_euler_density_m3"
                ],
                "clean_interface_box_dimension": comparison["clean"][
                    "interface_box_dimension"
                ],
                "loaded_interface_box_dimension": comparison["loaded"][
                    "interface_box_dimension"
                ],
                "delta_interface_box_dimension": comparison[
                    "delta_interface_box_dimension"
                ],
                "clean_interface_fit_r2": comparison["clean"][
                    "interface_box_fit_r2"
                ],
                "loaded_interface_fit_r2": comparison["loaded"][
                    "interface_box_fit_r2"
                ],
            }
        )
        partial_table = pd.DataFrame(rows).sort_values(
            "voxel_size_um", ascending=False
        )
        partial_table.to_csv(out / "ct_topology_resolution.partial.csv", index=False)
        (out / "ct_topology_resolution.partial.json").write_text(
            json.dumps(
                {
                    "status": "partial_resolution_comparison",
                    "case_label": args.case_label,
                    "source_timestep": timestep,
                    "completed_resolutions": nested,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"Completed {voxel_size_um:g} um: shape={clean_solid.shape}, "
            f"delta_chi={comparison['delta_pore_euler_characteristic']}, "
            "partial results saved.",
            flush=True,
        )
        del state, clean_solid, loaded_solid, comparison
        gc.collect()
    table = pd.DataFrame(rows).sort_values("voxel_size_um", ascending=False)
    table.to_csv(out / "ct_topology_resolution.csv", index=False)
    summary = {
        "status": "exploratory_resolution_comparison",
        "case_label": args.case_label,
        "source_timestep": timestep,
        "bed_data": str(bed_path),
        "fine_dump": str(dump_path),
        "source_provenance": source_metadata,
        "physical_box_sizes_mm": [float(value) for value in args.box_sizes_mm],
        "void_connectivity_definition": VOID_CONNECTIVITY_DESCRIPTION,
        "domain_boundary_convention": DOMAIN_BOUNDARY_CONVENTION,
        "box_partition_convention": BOX_PARTITION_CONVENTION,
        "physical_domain_basis": (
            "Fixed x/y packed section with the packing-specific physical lid "
            "derived from the accepted bed top plus 1 micrometre clearance."
        ),
        "resolutions": nested,
        "interpretation_scope": (
            "Euler density and the apparent finite-range pore-solid-interface box "
            "exponent are exploratory topology descriptors. They enter the manuscript "
            "only if their clean-to-loaded changes are numerically resolved across "
            "common physical scales. The box exponent is not treated as an intrinsic "
            "material fractal dimension."
        ),
    }
    (out / "ct_topology_resolution.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
