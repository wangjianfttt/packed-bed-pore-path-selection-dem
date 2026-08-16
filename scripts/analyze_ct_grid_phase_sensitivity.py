#!/usr/bin/env python3
"""Test 50 micrometre CT topology against sub-voxel grid phase."""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_ct_resolution_convergence import (  # noqa: E402
    BED_RADIUS_M,
    physical_domain_from_bed_centres,
)
from analyze_ct_topology_resolution import (  # noqa: E402
    BOX_PARTITION_CONVENTION,
    DOMAIN_BOUNDARY_CONVENTION,
    VOID_CONNECTIVITY_DESCRIPTION,
    compare_clean_loaded,
    read_intersecting_fine_spheres,
    validate_terminal_transport_audit,
)
from analyze_delaunay_pore_throats import read_liggghts_centres  # noqa: E402
from analyze_geometric_clogging_branch import (  # noqa: E402
    voxel_shape,
    voxelize_spheres,
)


DEFAULT_VOXEL_SIZE_UM = 50.0
DEFAULT_PHYSICAL_BOX_SIZES_MM = (0.2, 0.4, 0.8, 1.6, 3.2)
INTERFACE_RELATIVE_SPREAD_MAX = 0.15
EULER_ABSOLUTE_SPREAD_PP_MAX = 0.5
EULER_RELATIVE_SPREAD_MAX = 0.25
INTERFACE_FIT_R2_MINIMUM = 0.99


def file_sha256(path: Path) -> str:
    """Return one file SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_quarter_voxel_shift(
    domain: tuple[float, float, float], voxel_size_m: float
) -> np.ndarray:
    """Return axis-wise shifts that keep every phased voxel centre in-domain."""
    if voxel_size_m <= 0.0:
        raise ValueError("voxel_size_m must be positive")
    shape = np.asarray(voxel_shape(domain, voxel_size_m), dtype=int)
    upper = np.asarray(domain, dtype=float)
    first = np.full(3, 0.5 * voxel_size_m)
    last = (shape.astype(float) - 0.5) * voxel_size_m
    margins = np.minimum(first, upper - last)
    if np.any(margins <= 0.0):
        raise ValueError("nominal voxel centres do not lie inside the domain")
    shifts = np.minimum(0.25 * voxel_size_m, 0.5 * margins)
    if np.any(shifts <= 0.0):
        raise ValueError("domain does not support a nonzero phase shift")
    return shifts


def grid_phases(
    domain: tuple[float, float, float], voxel_size_m: float
) -> list[tuple[str, np.ndarray]]:
    """Return nominal plus eight corner phases at safe quarter-voxel shifts."""
    shifts = safe_quarter_voxel_shift(domain, voxel_size_m)
    phases = [("nominal", np.zeros(3, dtype=float))]
    for signs in itertools.product((-1, 1), repeat=3):
        label = "phase_" + "".join("m" if sign < 0 else "p" for sign in signs)
        phases.append((label, shifts * np.asarray(signs, dtype=float)))
    return phases


def phase_metrics(
    bed_centres: np.ndarray,
    fine_centres: np.ndarray,
    fine_radii: np.ndarray,
    *,
    offset_m: np.ndarray,
    domain: tuple[float, float, float],
    voxel_size_m: float,
    physical_box_sizes_m: np.ndarray,
) -> dict[str, Any]:
    """Voxelize one grid phase and return clean-to-loaded topology changes."""
    offset = np.asarray(offset_m, dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("offset_m must be a finite three-vector")
    bed = voxelize_spheres(
        bed_centres - offset,
        np.full(len(bed_centres), BED_RADIUS_M),
        domain=domain,
        voxel_size=voxel_size_m,
    )
    loaded = voxelize_spheres(
        fine_centres - offset,
        fine_radii,
        domain=domain,
        voxel_size=voxel_size_m,
        initial=bed,
    )
    comparison = compare_clean_loaded(
        bed, loaded, voxel_size_m, physical_box_sizes_m
    )
    clean_chi = float(comparison["clean"]["pore_euler_characteristic"])
    loaded_chi = float(comparison["loaded"]["pore_euler_characteristic"])
    if abs(clean_chi) < 1.0e-15:
        raise ValueError("clean pore Euler characteristic is zero")
    result = {
        "nx": int(bed.shape[0]),
        "ny": int(bed.shape[1]),
        "nz": int(bed.shape[2]),
        "clean_pore_euler_characteristic": int(clean_chi),
        "loaded_pore_euler_characteristic": int(loaded_chi),
        "delta_pore_euler_characteristic": int(
            comparison["delta_pore_euler_characteristic"]
        ),
        "relative_abs_euler_change_percent": float(
            100.0 * (abs(loaded_chi) - abs(clean_chi)) / abs(clean_chi)
        ),
        "clean_interface_box_dimension": float(
            comparison["clean"]["interface_box_dimension"]
        ),
        "loaded_interface_box_dimension": float(
            comparison["loaded"]["interface_box_dimension"]
        ),
        "delta_interface_box_dimension": float(
            comparison["delta_interface_box_dimension"]
        ),
        "clean_interface_fit_r2": float(
            comparison["clean"]["interface_box_fit_r2"]
        ),
        "loaded_interface_fit_r2": float(
            comparison["loaded"]["interface_box_fit_r2"]
        ),
        "clean_void_fraction": float(comparison["clean"]["void_fraction"]),
        "loaded_void_fraction": float(comparison["loaded"]["void_fraction"]),
    }
    del bed, loaded, comparison
    gc.collect()
    return result


def same_nonzero_sign(values: np.ndarray) -> bool:
    """Return whether all finite responses have one nonzero sign."""
    data = np.asarray(values, dtype=float)
    if data.size == 0 or not np.isfinite(data).all():
        raise ValueError("responses must be finite and nonempty")
    return bool(np.all(data > 0.0) or np.all(data < 0.0))


def relative_spread(values: np.ndarray) -> float:
    """Return full range normalized by the absolute mean."""
    data = np.asarray(values, dtype=float)
    if data.size == 0 or not np.isfinite(data).all():
        raise ValueError("responses must be finite and nonempty")
    mean = float(np.mean(data))
    span = float(np.max(data) - np.min(data))
    return 0.0 if abs(mean) < 1.0e-15 and span < 1.0e-15 else (
        1.0 if abs(mean) < 1.0e-15 else span / abs(mean)
    )


def summarize_phase_table(
    table: pd.DataFrame,
    *,
    interface_relative_spread_max: float = INTERFACE_RELATIVE_SPREAD_MAX,
    euler_absolute_spread_pp_max: float = EULER_ABSOLUTE_SPREAD_PP_MAX,
    euler_relative_spread_max: float = EULER_RELATIVE_SPREAD_MAX,
    interface_fit_r2_minimum: float = INTERFACE_FIT_R2_MINIMUM,
) -> dict[str, Any]:
    """Apply predeclared phase-stability limits to a complete nine-phase table."""
    required = {
        "phase_label",
        "clean_pore_euler_characteristic",
        "loaded_pore_euler_characteristic",
        "delta_interface_box_dimension",
        "relative_abs_euler_change_percent",
        "clean_interface_fit_r2",
        "loaded_interface_fit_r2",
    }
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Phase table lacks columns: {sorted(missing)}")
    if len(table) != 9 or table["phase_label"].nunique() != 9:
        raise ValueError("Grid-phase comparison requires nine unique phases")
    interface = pd.to_numeric(
        table["delta_interface_box_dimension"], errors="raise"
    ).to_numpy(dtype=float)
    euler = pd.to_numeric(
        table["relative_abs_euler_change_percent"], errors="raise"
    ).to_numpy(dtype=float)
    clean_euler = pd.to_numeric(
        table["clean_pore_euler_characteristic"], errors="raise"
    ).to_numpy(dtype=float)
    loaded_euler = pd.to_numeric(
        table["loaded_pore_euler_characteristic"], errors="raise"
    ).to_numpy(dtype=float)
    clean_loaded_same_sign = bool(np.all(clean_euler * loaded_euler > 0.0))
    fit_min = float(
        table[["clean_interface_fit_r2", "loaded_interface_fit_r2"]]
        .to_numpy(dtype=float)
        .min()
    )
    interface_spread = relative_spread(interface)
    euler_absolute_spread = float(np.max(euler) - np.min(euler))
    euler_relative_spread = relative_spread(euler)
    interface_stable = bool(
        same_nonzero_sign(interface)
        and interface_spread <= interface_relative_spread_max
        and fit_min >= interface_fit_r2_minimum
    )
    euler_stable = bool(
        clean_loaded_same_sign
        and same_nonzero_sign(euler)
        and euler_absolute_spread <= euler_absolute_spread_pp_max
        and euler_relative_spread <= euler_relative_spread_max
    )
    if interface_stable and euler_stable:
        decision = "both_secondary_topology_responses_grid_phase_stable"
    elif interface_stable:
        decision = "interface_response_grid_phase_stable_euler_phase_sensitive"
    else:
        decision = "quantitative_topology_response_grid_phase_sensitive"
    return {
        "phase_count": 9,
        "predeclared_grid_phase_stability_limits": {
            "interface_relative_spread_max": interface_relative_spread_max,
            "euler_absolute_spread_max_percentage_points": euler_absolute_spread_pp_max,
            "euler_relative_spread_max": euler_relative_spread_max,
            "interface_fit_r2_minimum": interface_fit_r2_minimum,
        },
        "interface_same_sign_all_phases": same_nonzero_sign(interface),
        "interface_relative_spread": interface_spread,
        "minimum_interface_fit_r2": fit_min,
        "interface_grid_phase_stable": interface_stable,
        "euler_same_sign_all_phases": same_nonzero_sign(euler),
        "clean_loaded_euler_same_nonzero_sign_all_phases": clean_loaded_same_sign,
        "euler_absolute_spread_percentage_points": euler_absolute_spread,
        "euler_relative_spread": euler_relative_spread,
        "euler_grid_phase_stable": euler_stable,
        "decision": decision,
    }


def nominal_reference_check(
    nominal: pd.Series, reference_json: Path, voxel_size_m: float
) -> dict[str, Any]:
    """Confirm that the nominal phase reproduces the existing formal CT row."""
    payload = json.loads(reference_json.read_text(encoding="utf-8"))
    matches = [
        record
        for record in payload.get("resolutions", [])
        if np.isclose(float(record["voxel_size_m"]), voxel_size_m)
    ]
    if len(matches) != 1:
        raise ValueError("Reference JSON lacks one matching voxel resolution")
    reference = matches[0]
    checks = {
        "shape_matches": bool(
            (
                int(nominal["nx"]),
                int(nominal["ny"]),
                int(nominal["nz"]),
            )
            == (
                int(reference["nx"]),
                int(reference["ny"]),
                int(reference["nz"]),
            )
        ),
        "clean_euler_matches": bool(
            int(nominal["clean_pore_euler_characteristic"])
            == int(reference["clean"]["pore_euler_characteristic"])
        ),
        "loaded_euler_matches": bool(
            int(nominal["loaded_pore_euler_characteristic"])
            == int(reference["loaded"]["pore_euler_characteristic"])
        ),
        "interface_delta_matches": bool(
            np.isclose(
                float(nominal["delta_interface_box_dimension"]),
                float(reference["delta_interface_box_dimension"]),
                rtol=0.0,
                atol=1.0e-12,
            )
        ),
    }
    if not all(checks.values()):
        raise ValueError(f"Nominal phase does not reproduce reference: {checks}")
    return {
        "reference_json": str(reference_json.resolve()),
        "reference_json_sha256": file_sha256(reference_json),
        "checks": checks,
        "all_checks_passed": True,
    }


def parse_args() -> argparse.Namespace:
    """Parse terminal CT sources and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bed-data", required=True, type=Path)
    parser.add_argument("--fine-dump", required=True, type=Path)
    parser.add_argument("--case-label", required=True)
    parser.add_argument("--transport-audit", type=Path)
    parser.add_argument("--expected-timestep", type=int)
    parser.add_argument("--expected-injected-particles", type=int)
    parser.add_argument("--voxel-size-um", type=float, default=DEFAULT_VOXEL_SIZE_UM)
    parser.add_argument(
        "--box-sizes-mm",
        nargs="+",
        type=float,
        default=DEFAULT_PHYSICAL_BOX_SIZES_MM,
    )
    parser.add_argument("--reference-json", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def evidence_status(has_terminal_audit: bool) -> str:
    """Label terminal-bound and interim CT calculations without ambiguity."""
    if has_terminal_audit:
        return "complete_terminal_ct_grid_phase_sensitivity"
    return "complete_exploratory_preterminal_ct_grid_phase_sensitivity"


def main() -> int:
    """Run the nine-phase terminal CT comparison."""
    args = parse_args()
    bed_path = args.bed_data.resolve()
    dump_path = args.fine_dump.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    voxel_size_m = float(args.voxel_size_um) * 1.0e-6
    physical_scales = 1.0e-3 * np.asarray(args.box_sizes_mm, dtype=float)
    bed_centres = read_liggghts_centres(bed_path)
    domain = physical_domain_from_bed_centres(
        bed_centres, bed_radius_m=BED_RADIUS_M
    )
    fine_centres, fine_radii, timestep, frame_particle_count = (
        read_intersecting_fine_spheres(dump_path, domain)
    )
    audit_arguments = (
        args.transport_audit,
        args.expected_timestep,
        args.expected_injected_particles,
    )
    if any(value is not None for value in audit_arguments) and not all(
        value is not None for value in audit_arguments
    ):
        raise ValueError(
            "transport-audit, expected-timestep and expected-injected-particles "
            "must be provided together"
        )
    transport_provenance: dict[str, Any] = {}
    if args.transport_audit is not None:
        if int(timestep) != int(args.expected_timestep):
            raise ValueError(
                f"Fine dump timestep {timestep} does not match "
                f"{args.expected_timestep}"
            )
        transport_provenance = validate_terminal_transport_audit(
            args.transport_audit.resolve(),
            expected_timestep=int(args.expected_timestep),
            expected_injected_particles=int(args.expected_injected_particles),
            frame_particle_count=int(frame_particle_count),
        )
    rows: list[dict[str, Any]] = []
    for label, offset in grid_phases(domain, voxel_size_m):
        print(f"Starting grid phase {label}: {offset.tolist()}", flush=True)
        metrics = phase_metrics(
            bed_centres,
            fine_centres,
            fine_radii,
            offset_m=offset,
            domain=domain,
            voxel_size_m=voxel_size_m,
            physical_box_sizes_m=physical_scales,
        )
        rows.append(
            {
                "case_label": args.case_label,
                "source_timestep": int(timestep),
                "phase_label": label,
                "offset_x_m": float(offset[0]),
                "offset_y_m": float(offset[1]),
                "offset_z_m": float(offset[2]),
                **metrics,
            }
        )
        pd.DataFrame(rows).to_csv(out / "ct_grid_phase_sensitivity.partial.csv", index=False)
        print(
            f"Completed {label}: delta_chi={metrics['delta_pore_euler_characteristic']} "
            f"delta_interface={metrics['delta_interface_box_dimension']:.8g}",
            flush=True,
        )
    table = pd.DataFrame(rows)
    table.to_csv(out / "ct_grid_phase_sensitivity.csv", index=False)
    summary = {
        "schema_version": 1,
        "status": evidence_status(args.transport_audit is not None),
        "case_label": args.case_label,
        "source_timestep": int(timestep),
        "source_frame_fine_particle_count": int(frame_particle_count),
        "fine_particles_intersecting_physical_ct_domain": int(len(fine_centres)),
        "voxel_size_um": float(args.voxel_size_um),
        "physical_box_sizes_mm": [float(value) for value in args.box_sizes_mm],
        "physical_domain_m": [float(value) for value in domain],
        "grid_phase_definition": (
            "Nominal voxel centres plus the eight Cartesian combinations of "
            "safe axis-wise +/- one-quarter-voxel shifts. Clean and loaded "
            "masks share the same phase and voxel count."
        ),
        "phase_offsets_m": {
            str(row["phase_label"]): [
                float(row["offset_x_m"]),
                float(row["offset_y_m"]),
                float(row["offset_z_m"]),
            ]
            for row in rows
        },
        "void_connectivity_definition": VOID_CONNECTIVITY_DESCRIPTION,
        "domain_boundary_convention": DOMAIN_BOUNDARY_CONVENTION,
        "box_partition_convention": BOX_PARTITION_CONVENTION,
        "source_provenance": {
            "bed_data": str(bed_path),
            "bed_data_sha256": file_sha256(bed_path),
            "fine_dump": str(dump_path),
            "fine_dump_sha256": file_sha256(dump_path),
            "analysis_script_sha256": file_sha256(Path(__file__).resolve()),
            **transport_provenance,
        },
        **summarize_phase_table(table),
        "interpretation_scope": (
            (
                "Terminal numerical grid-phase sensitivity bound to a completed "
                "particle-balance record."
                if args.transport_audit is not None
                else "Interim numerical grid-phase diagnostic from a non-terminal "
                "trajectory snapshot; it must not be used as a terminal manuscript result."
            )
            + " It complements, but does not replace, the 25/50/100 micrometre "
            "resolution comparison."
        ),
    }
    if args.reference_json is not None:
        summary["nominal_reference_check"] = nominal_reference_check(
            table.loc[table["phase_label"] == "nominal"].iloc[0],
            args.reference_json.resolve(),
            voxel_size_m,
        )
    (out / "ct_grid_phase_sensitivity.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
