#!/usr/bin/env python3
"""Assess resolution stability of high-loading numerical-CT topology metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_RESOLUTIONS_UM = {25.0, 50.0, 100.0}
REQUIRED_CASE_LABELS = {"b401_df0p1_n30000", "b401_df0p2_n30000"}
EXPECTED_TIMESTEPS = {
    "b401_df0p1_n30000": 25_125_000,
    "b401_df0p2_n30000": 12_562_500,
}
SHA256_COLUMNS = {
    "source_dump_sha256",
    "accepted_bed_data_sha256",
    "transport_audit_sha256",
}
EXPECTED_PHYSICAL_BOX_SIZES_MM = [0.2, 0.4, 0.8, 1.6, 3.2]
EXPECTED_VOID_CONNECTIVITY = (
    "6-neighbour face connectivity for foreground void with complementary "
    "26-neighbour connectivity for the non-void phase"
)
EXPECTED_DOMAIN_BOUNDARY_CONVENTION = (
    "Finite clipped physical domain; exterior voxels are not added and domain "
    "faces are not counted as pore-solid interface"
)
EXPECTED_BOX_PARTITION_CONVENTION = (
    "At each scale, nonempty-box counts are averaged over the eight Cartesian "
    "combinations of zero and half-box origin shifts; incomplete domain-edge "
    "boxes are padded only with false exterior values"
)
EXPECTED_PHASE_LIMITS = {
    "interface_relative_spread_max": 0.15,
    "euler_absolute_spread_max_percentage_points": 0.5,
    "euler_relative_spread_max": 0.25,
    "interface_fit_r2_minimum": 0.99,
}
NUMERIC_COLUMNS = {
    "voxel_size_um",
    "clean_pore_euler_characteristic",
    "loaded_pore_euler_characteristic",
    "delta_interface_box_dimension",
    "clean_interface_fit_r2",
    "loaded_interface_fit_r2",
    "timestep",
    "source_frame_fine_particle_count",
    "fine_particles_intersecting_physical_ct_domain",
    "inserted_count_final",
    "in_domain_fine_count_final",
    "removed_count_final",
    "physical_domain_x_m",
    "physical_domain_y_m",
    "physical_domain_z_m",
}


def strict_true(value: object) -> bool:
    """Accept only an actual true value or its unambiguous CSV spelling."""
    return value is True or isinstance(value, np.bool_) and bool(value) or (
        isinstance(value, str) and value.strip().lower() == "true"
    )


def load_cases(paths: list[Path]) -> pd.DataFrame:
    """Load two high-loading topology tables and validate their identities."""
    if len(paths) != 2:
        raise ValueError("Exactly two high-loading topology tables are required")
    table = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    required = {
        "case_label",
        "voxel_size_um",
        "clean_pore_euler_characteristic",
        "loaded_pore_euler_characteristic",
        "delta_interface_box_dimension",
        "clean_interface_fit_r2",
        "loaded_interface_fit_r2",
        "timestep",
        "source_frame_fine_particle_count",
        "fine_particles_intersecting_physical_ct_domain",
        "inserted_count_final",
        "in_domain_fine_count_final",
        "removed_count_final",
        "inventory_balance_closed",
        "physical_domain_x_m",
        "physical_domain_y_m",
        "physical_domain_z_m",
        "physical_box_sizes_mm",
        "void_connectivity_definition",
        "domain_boundary_convention",
        "box_partition_convention",
        *SHA256_COLUMNS,
    }
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Topology tables lack columns: {sorted(missing)}")
    labels = table["case_label"].astype(str).unique()
    if len(labels) != 2:
        raise ValueError("High-loading topology evidence must contain two distinct cases")
    if set(labels) != REQUIRED_CASE_LABELS:
        raise ValueError(
            "High-loading topology evidence must contain the declared 30,000-particle cases"
        )
    for label, group in table.groupby("case_label"):
        resolutions = set(pd.to_numeric(group["voxel_size_um"]).astype(float))
        if resolutions != REQUIRED_RESOLUTIONS_UM or len(group) != 3:
            raise ValueError(f"Case {label} lacks the 25/50/100 um resolution triplet")
        for column in required - {"case_label", "voxel_size_um"}:
            if group[column].nunique(dropna=False) != 1 and column not in {
                "clean_pore_euler_characteristic",
                "loaded_pore_euler_characteristic",
                "delta_interface_box_dimension",
                "clean_interface_fit_r2",
                "loaded_interface_fit_r2",
            }:
                raise ValueError(f"Case {label} has inconsistent source provenance: {column}")
        first = group.iloc[0]
        inserted = int(first["inserted_count_final"])
        in_domain = int(first["in_domain_fine_count_final"])
        removed = int(first["removed_count_final"])
        if (
            int(first["timestep"]) != EXPECTED_TIMESTEPS[str(label)]
            or inserted != 30_000
            or int(first["source_frame_fine_particle_count"]) != in_domain
            or in_domain + removed != inserted
            or not strict_true(first["inventory_balance_closed"])
            or int(first["fine_particles_intersecting_physical_ct_domain"]) > in_domain
        ):
            raise ValueError(f"Case {label} lacks a closed terminal 30,000-particle inventory")
        for column in SHA256_COLUMNS:
            value = str(first[column])
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError(f"Case {label} has invalid SHA-256 provenance: {column}")
        if (
            str(first["physical_box_sizes_mm"]) != "0.2,0.4,0.8,1.6,3.2"
            or str(first["void_connectivity_definition"])
            != EXPECTED_VOID_CONNECTIVITY
            or str(first["domain_boundary_convention"])
            != EXPECTED_DOMAIN_BOUNDARY_CONVENTION
            or str(first["box_partition_convention"])
            != EXPECTED_BOX_PARTITION_CONVENTION
        ):
            raise ValueError(
                f"Case {label} has an unsupported topology-domain convention"
            )
    if table.duplicated(["case_label", "voxel_size_um"]).any():
        raise ValueError("Duplicate case-resolution topology rows")
    numeric = table[list(NUMERIC_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Topology evidence contains non-finite values")
    return table.sort_values(["case_label", "voxel_size_um"]).reset_index(drop=True)


def load_grid_phase_summaries(paths: list[Path]) -> dict[str, dict[str, object]]:
    """Load phase checks for the same two terminal 30,000-particle cases."""
    if len(paths) != 2:
        raise ValueError("Exactly two high-loading grid-phase summaries are required")
    loaded: dict[str, dict[str, object]] = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        label = str(payload.get("case_label", ""))
        provenance = payload.get("source_provenance", {})
        limits = payload.get("predeclared_grid_phase_stability_limits", {})
        physical_domain = np.asarray(payload.get("physical_domain_m", []), dtype=float)
        physical_box_sizes = np.asarray(
            payload.get("physical_box_sizes_mm", []), dtype=float
        )
        phase_offsets = payload.get("phase_offsets_m", {})
        hashes = {
            key: str(provenance.get(key, ""))
            for key in (
                "bed_data_sha256",
                "fine_dump_sha256",
                "transport_audit_sha256",
            )
        }
        if (
            payload.get("status") != "complete_terminal_ct_grid_phase_sensitivity"
            or label not in REQUIRED_CASE_LABELS
            or int(payload.get("phase_count", 0)) != 9
            or not np.isclose(float(payload.get("voxel_size_um", np.nan)), 50.0)
            or int(payload.get("source_timestep", -1)) != EXPECTED_TIMESTEPS[label]
            or int(provenance.get("inserted_count_final", -1)) != 30_000
            or int(provenance.get("in_domain_fine_count_final", -1))
            + int(provenance.get("removed_count_final", -1))
            != 30_000
            or provenance.get("inventory_balance_closed") is not True
            or payload.get("interface_grid_phase_stable") not in (True, False)
            or payload.get("euler_grid_phase_stable") not in (True, False)
            or payload.get(
                "clean_loaded_euler_same_nonzero_sign_all_phases"
            )
            not in (True, False)
            or (
                payload.get("clean_loaded_euler_same_nonzero_sign_all_phases")
                is False
                and payload.get("euler_grid_phase_stable") is not False
            )
            or set(limits) != set(EXPECTED_PHASE_LIMITS)
            or any(
                not np.isclose(float(limits[name]), expected)
                for name, expected in EXPECTED_PHASE_LIMITS.items()
            )
            or physical_domain.shape != (3,)
            or not np.isfinite(physical_domain).all()
            or np.any(physical_domain <= 0.0)
            or physical_box_sizes.shape != (5,)
            or not np.allclose(
                physical_box_sizes,
                np.asarray(EXPECTED_PHYSICAL_BOX_SIZES_MM),
                rtol=0.0,
                atol=1.0e-12,
            )
            or payload.get("void_connectivity_definition")
            != EXPECTED_VOID_CONNECTIVITY
            or payload.get("domain_boundary_convention")
            != EXPECTED_DOMAIN_BOUNDARY_CONVENTION
            or payload.get("box_partition_convention")
            != EXPECTED_BOX_PARTITION_CONVENTION
        ):
            raise ValueError(f"Grid-phase summary is not terminal for {label or path}")
        expected_phase_labels = {
            "nominal",
            "phase_mmm",
            "phase_mmp",
            "phase_mpm",
            "phase_mpp",
            "phase_pmm",
            "phase_pmp",
            "phase_ppm",
            "phase_ppp",
        }
        if set(phase_offsets) != expected_phase_labels:
            raise ValueError(f"Grid-phase offsets are incomplete for {label}")
        nominal = np.asarray(phase_offsets["nominal"], dtype=float)
        nonnominal = {
            name: np.asarray(values, dtype=float)
            for name, values in phase_offsets.items()
            if name != "nominal"
        }
        if (
            nominal.shape != (3,)
            or not np.array_equal(nominal, np.zeros(3))
            or any(
                values.shape != (3,) or not np.isfinite(values).all()
                for values in nonnominal.values()
            )
        ):
            raise ValueError(f"Grid-phase offsets are invalid for {label}")
        absolute_offsets = np.vstack([np.abs(values) for values in nonnominal.values()])
        if (
            np.any(absolute_offsets <= 0.0)
            or np.any(absolute_offsets > 0.25 * 50.0e-6 + 1.0e-15)
            or not np.allclose(
                absolute_offsets,
                absolute_offsets[0],
                rtol=0.0,
                atol=1.0e-15,
            )
        ):
            raise ValueError(f"Grid-phase shifts are not the declared safe offsets for {label}")
        for phase_name, values in nonnominal.items():
            declared_signs = np.asarray(
                [-1.0 if character == "m" else 1.0 for character in phase_name[-3:]]
            )
            if not np.array_equal(np.sign(values), declared_signs):
                raise ValueError(f"Grid-phase offset signs disagree for {label}")
        for name, value in hashes.items():
            if len(value) != 64 or any(
                character not in "0123456789abcdef" for character in value
            ):
                raise ValueError(
                    f"Grid-phase summary has invalid SHA-256 provenance: {name}"
                )
        if label in loaded:
            raise ValueError(f"Duplicate grid-phase case label: {label}")
        payload["summary_path"] = str(path.resolve())
        payload["summary_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        loaded[label] = payload
    if set(loaded) != REQUIRED_CASE_LABELS:
        raise ValueError("Grid-phase summaries lack the declared high-loading cases")
    return loaded


def relative_difference(value: float, reference: float) -> float:
    """Return a finite relative difference, including a zero-response boundary."""
    if not np.isfinite(value) or not np.isfinite(reference):
        raise ValueError("Resolution comparison has a non-finite value")
    if abs(reference) < 1.0e-15:
        return 0.0 if abs(value) < 1.0e-15 else 1.0
    return abs(value - reference) / abs(reference)


def same_response_sign(value: float, reference: float) -> bool:
    """Return true for matching nonzero signs or two numerically zero responses."""
    both_zero = abs(value) < 1.0e-15 and abs(reference) < 1.0e-15
    return bool(both_zero or value * reference > 0.0)


def summarize(
    table: pd.DataFrame,
    interface_relative_tolerance: float = 0.15,
    euler_absolute_tolerance_pp: float = 0.5,
    euler_relative_tolerance: float = 0.25,
    fit_r2_minimum: float = 0.99,
    grid_phase_summaries: dict[str, dict[str, object]] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Evaluate 50-to-25 um stability without treating morphology as a transition."""
    if min(
        interface_relative_tolerance,
        euler_absolute_tolerance_pp,
        euler_relative_tolerance,
        fit_r2_minimum,
    ) <= 0.0:
        raise ValueError("All numerical-stability limits must be positive")
    rows: list[dict[str, object]] = []
    for label, group in table.groupby("case_label", sort=True):
        phase = (
            None
            if grid_phase_summaries is None
            else grid_phase_summaries.get(str(label))
        )
        if grid_phase_summaries is not None and phase is None:
            raise ValueError(f"Missing grid-phase summary for {label}")
        source = group.iloc[0]
        if phase is not None:
            phase_source = phase["source_provenance"]
            source_hash_pairs = {
                "bed_data_sha256": "accepted_bed_data_sha256",
                "fine_dump_sha256": "source_dump_sha256",
                "transport_audit_sha256": "transport_audit_sha256",
            }
            mismatched_hashes = [
                phase_key
                for phase_key, resolution_key in source_hash_pairs.items()
                if str(phase_source.get(phase_key, ""))
                != str(source[resolution_key])
            ]
            resolution_domain = np.asarray(
                [
                    source["physical_domain_x_m"],
                    source["physical_domain_y_m"],
                    source["physical_domain_z_m"],
                ],
                dtype=float,
            )
            phase_domain = np.asarray(phase.get("physical_domain_m", []), dtype=float)
            source_counts_match = bool(
                int(phase.get("source_frame_fine_particle_count", -1))
                == int(source["source_frame_fine_particle_count"])
                and int(
                    phase.get(
                        "fine_particles_intersecting_physical_ct_domain", -1
                    )
                )
                == int(source["fine_particles_intersecting_physical_ct_domain"])
                and int(phase_source.get("inserted_count_final", -1))
                == int(source["inserted_count_final"])
                and int(phase_source.get("in_domain_fine_count_final", -1))
                == int(source["in_domain_fine_count_final"])
                and int(phase_source.get("removed_count_final", -1))
                == int(source["removed_count_final"])
            )
            if (
                mismatched_hashes
                or phase_domain.shape != (3,)
                or not np.allclose(
                    phase_domain, resolution_domain, rtol=0.0, atol=1.0e-15
                )
                or not source_counts_match
            ):
                raise ValueError(
                    f"Grid-phase and resolution topology sources differ for {label}: "
                    f"hashes={mismatched_hashes}, counts_match={source_counts_match}"
                )
        indexed = group.set_index(group["voxel_size_um"].astype(float))
        fine = indexed.loc[25.0]
        medium = indexed.loc[50.0]
        interface_25 = float(fine["delta_interface_box_dimension"])
        interface_50 = float(medium["delta_interface_box_dimension"])
        interface_relative = relative_difference(interface_50, interface_25)
        interface_same_sign = same_response_sign(interface_50, interface_25)
        minimum_r2 = float(
            group[["clean_interface_fit_r2", "loaded_interface_fit_r2"]]
            .to_numpy(dtype=float)
            .min()
        )
        euler_by_resolution: dict[float, float] = {}
        euler_state_signs: list[bool] = []
        for record in group.itertuples(index=False):
            clean = float(record.clean_pore_euler_characteristic)
            loaded = float(record.loaded_pore_euler_characteristic)
            if abs(clean) < 1.0e-15:
                raise ValueError(f"Case {label} has zero clean Euler characteristic")
            euler_state_signs.append(clean * loaded > 0.0)
            euler_by_resolution[float(record.voxel_size_um)] = (
                100.0 * (abs(loaded) - abs(clean)) / abs(clean)
            )
        euler_clean_loaded_same_sign = bool(all(euler_state_signs))
        euler_25 = euler_by_resolution[25.0]
        euler_50 = euler_by_resolution[50.0]
        euler_absolute = abs(euler_50 - euler_25)
        euler_relative = relative_difference(euler_50, euler_25)
        euler_same_sign = same_response_sign(euler_50, euler_25)
        interface_stable = bool(
            interface_same_sign
            and minimum_r2 >= fit_r2_minimum
            and interface_relative <= interface_relative_tolerance
        )
        euler_stable = bool(
            euler_clean_loaded_same_sign
            and euler_same_sign
            and euler_absolute <= euler_absolute_tolerance_pp
            and euler_relative <= euler_relative_tolerance
        )
        interface_phase_stable = (
            True if phase is None else phase.get("interface_grid_phase_stable") is True
        )
        euler_phase_stable = (
            True if phase is None else phase.get("euler_grid_phase_stable") is True
        )
        interface_numerically_stable = bool(
            interface_stable and interface_phase_stable
        )
        euler_numerically_stable = bool(euler_stable and euler_phase_stable)
        rows.append(
            {
                "case_label": str(label),
                "interface_delta_25um": interface_25,
                "interface_delta_50um": interface_50,
                "interface_relative_difference_50_vs_25": interface_relative,
                "minimum_interface_fit_r2": minimum_r2,
                "interface_resolution_stable": interface_stable,
                "interface_grid_phase_stable": interface_phase_stable,
                "interface_numerically_stable": interface_numerically_stable,
                "relative_abs_euler_change_25um_percent": euler_25,
                "relative_abs_euler_change_50um_percent": euler_50,
                "euler_absolute_difference_50_vs_25_pp": euler_absolute,
                "euler_relative_difference_50_vs_25": euler_relative,
                "clean_loaded_euler_same_nonzero_sign_all_resolutions": (
                    euler_clean_loaded_same_sign
                ),
                "euler_resolution_stable": euler_stable,
                "euler_grid_phase_stable": euler_phase_stable,
                "euler_numerically_stable": euler_numerically_stable,
            }
        )
    comparisons = pd.DataFrame(rows)
    interface_resolution_all = bool(
        comparisons["interface_resolution_stable"].all()
    )
    euler_resolution_all = bool(comparisons["euler_resolution_stable"].all())
    interface_phase_all = bool(comparisons["interface_grid_phase_stable"].all())
    euler_phase_all = bool(comparisons["euler_grid_phase_stable"].all())
    interface_all = bool(comparisons["interface_numerically_stable"].all())
    euler_all = bool(comparisons["euler_numerically_stable"].all())
    if interface_all and euler_all:
        decision = "report_both_as_secondary_resolution_stable_descriptors"
        interpretation = (
            "Both the apparent pore-solid-interface exponent increment and the Euler response "
            "meet the predeclared 25-to-50 um resolution and 50 um grid-phase stability limits. "
            "They remain secondary morphological descriptors and do not by themselves establish "
            "a topology transition."
        )
    elif interface_all:
        decision = "report_interface_exponent_only_euler_resolution_sensitive"
        interpretation = (
            "The apparent pore-solid-interface exponent increment meets the predeclared "
            "resolution and grid-phase stability limits, whereas the Euler response does not. "
            "Euler characteristic is therefore retained only as a numerical-sensitivity result "
            "and is not used to infer a topology transition."
        )
    else:
        decision = "omit_quantitative_topology_claim_resolution_sensitive"
        interpretation = (
            "The apparent interface-exponent response does not meet the predeclared resolution "
            "and grid-phase stability limits. No quantitative fractal or Euler topology claim "
            "is used for the high-loading cases."
        )
    summary = {
        "schema_version": 1,
        "status": "complete_terminal_high_loading_topology_interpretation",
        "case_count": int(len(comparisons)),
        "resolution_triplet_um": [25.0, 50.0, 100.0],
        "predeclared_numerical_stability_limits": {
            "interface_relative_difference_50_vs_25_max": interface_relative_tolerance,
            "euler_absolute_difference_50_vs_25_max_percentage_points": euler_absolute_tolerance_pp,
            "euler_relative_difference_50_vs_25_max": euler_relative_tolerance,
            "interface_fit_r2_minimum": fit_r2_minimum,
        },
        "interface_resolution_stable_all_cases": interface_resolution_all,
        "euler_resolution_stable_all_cases": euler_resolution_all,
        "interface_grid_phase_stable_all_cases": interface_phase_all,
        "euler_grid_phase_stable_all_cases": euler_phase_all,
        "interface_numerically_stable_all_cases": interface_all,
        "euler_numerically_stable_all_cases": euler_all,
        "manuscript_decision": decision,
        "interpretation": interpretation,
        "case_comparisons": comparisons.replace({np.nan: None}).to_dict(orient="records"),
        "source_provenance": {
            str(label): {
                column: (
                    bool(group.iloc[0][column])
                    if column == "inventory_balance_closed"
                    else int(group.iloc[0][column])
                    if column
                    in {
                        "timestep",
                        "source_frame_fine_particle_count",
                        "fine_particles_intersecting_physical_ct_domain",
                        "inserted_count_final",
                        "in_domain_fine_count_final",
                        "removed_count_final",
                    }
                    else float(group.iloc[0][column])
                    if column
                    in {
                        "physical_domain_x_m",
                        "physical_domain_y_m",
                        "physical_domain_z_m",
                    }
                    else str(group.iloc[0][column])
                )
                for column in (
                    "timestep",
                    "source_frame_fine_particle_count",
                    "fine_particles_intersecting_physical_ct_domain",
                    "inserted_count_final",
                    "in_domain_fine_count_final",
                    "removed_count_final",
                    "inventory_balance_closed",
                    "physical_domain_x_m",
                    "physical_domain_y_m",
                    "physical_domain_z_m",
                    "physical_box_sizes_mm",
                    "void_connectivity_definition",
                    "domain_boundary_convention",
                    "box_partition_convention",
                    "source_dump_sha256",
                    "accepted_bed_data_sha256",
                    "transport_audit_sha256",
                )
            }
            for label, group in table.groupby("case_label", sort=True)
        },
        "grid_phase_provenance": (
            {}
            if grid_phase_summaries is None
            else {
                label: {
                    "summary_path": payload["summary_path"],
                    "summary_sha256": payload["summary_sha256"],
                    "interface_grid_phase_stable": payload[
                        "interface_grid_phase_stable"
                    ],
                    "euler_grid_phase_stable": payload[
                        "euler_grid_phase_stable"
                    ],
                    "clean_loaded_euler_same_nonzero_sign_all_phases": payload[
                        "clean_loaded_euler_same_nonzero_sign_all_phases"
                    ],
                    "source_matches_resolution_topology": True,
                    "bed_data_sha256": payload["source_provenance"][
                        "bed_data_sha256"
                    ],
                    "fine_dump_sha256": payload["source_provenance"][
                        "fine_dump_sha256"
                    ],
                    "transport_audit_sha256": payload["source_provenance"][
                        "transport_audit_sha256"
                    ],
                }
                for label, payload in sorted(grid_phase_summaries.items())
            }
        ),
        "scope": (
            "Numerical-CT morphology over a finite box-counting range; not an intrinsic material "
            "fractal dimension, experimental CT validation, or proof of a clogging phase transition."
        ),
    }
    return comparisons, summary


def main() -> int:
    """Write high-loading topology comparisons and an interpretation decision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology-csv", type=Path, action="append", required=True)
    parser.add_argument(
        "--grid-phase-json", type=Path, action="append", required=True
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interface-relative-tolerance", type=float, default=0.15)
    parser.add_argument("--euler-absolute-tolerance-pp", type=float, default=0.5)
    parser.add_argument("--euler-relative-tolerance", type=float, default=0.25)
    parser.add_argument("--fit-r2-minimum", type=float, default=0.99)
    args = parser.parse_args()
    table = load_cases([path.resolve() for path in args.topology_csv])
    grid_phase = load_grid_phase_summaries(
        [path.resolve() for path in args.grid_phase_json]
    )
    comparisons, summary = summarize(
        table,
        args.interface_relative_tolerance,
        args.euler_absolute_tolerance_pp,
        args.euler_relative_tolerance,
        args.fit_r2_minimum,
        grid_phase,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    comparisons.to_csv(args.out / "high_loading_topology_resolution_comparison.csv", index=False)
    (args.out / "high_loading_topology_interpretation.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
