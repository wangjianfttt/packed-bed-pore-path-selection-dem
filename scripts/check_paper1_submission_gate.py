#!/usr/bin/env python3
"""Enforce the scientific evidence gate for the rebuilt Paper 1 manuscript."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def digest_matches_cloud_file(
    path: Path, expected_sha256: str, attempts: int = 3
) -> bool:
    """Verify a source digest despite a transient cloud-placeholder read.

    Every successful attempt still requires an exact SHA-256 match.  Repeating
    the read only prevents a SynologyDrive hydration/replacement instant from
    being mistaken for changed scientific evidence.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        return False
    for attempt in range(attempts):
        try:
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha256:
                return True
        except OSError:
            pass
        if attempt + 1 < attempts:
            time.sleep(0.02)
    return False


def atomic_write_text(path: Path, text: str) -> None:
    """Replace a report without opening a cloud-placeholder destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


FORBIDDEN_TEXT = {
    "internal_gate": "INTERNAL EVIDENCE GATE",
    "unfilled_token": "@@",
    "legacy_size_figure": "paper1_fig2_size_controlled_breakthrough",
    "legacy_velocity_figure": "paper1_fig4_velocity_size_mechanism",
    "legacy_loading_figure": "paper1_fig5_loading_clogging_boundary",
    "unclear_weak_condition": "finite-window weak-breakthrough condition",
    "unclear_same_seed": "completed same-seed frozen matrix",
    "unclear_formal_statement": "current formal statement",
    "overclaim_universal": "new universal criterion",
    "legacy_btc_triplet_ug2": "0.02733, 0.01833 and 0.00633",
    "legacy_btc_triplet_ug3": "0.08200, 0.06233 and 0.04200",
    "legacy_fdw_correlation": "Pearson correlation approximately 0.964",
    "legacy_standard_window": "0.03969",
    "legacy_3x3_matrix": "3 \\times 3",
    "legacy_standard_window_phrase": "standard observation window",
    "unverified_fdw_reliable_index": "reliable dimensionless evaluation index",
    "overclaim_distinct_physical_processes": "distinct physical processes",
    "overclaim_independent_physical_processes": "independent physical processes",
    "axial_only_terminal_velocity_identity": "u_g/v_s",
}

ORIGINAL_TITLE = (
    r"\title{\texorpdfstring{Pore access, breakthrough and bed response in a "
    r"gas-swept packed bed: particle-resolved DEM of fine-particle transport}"
    r"{Pore access, breakthrough and bed response in a gas-swept packed bed: "
    r"particle-resolved DEM of fine-particle transport}}"
)
ORIGINAL_KEYWORDS = (
    "packed bed; discrete element method; fine-particle transport; "
    "breakthrough curve; pore accessibility; pore-network connectivity"
)
STANDARD_CREDIT_ROLES = {
    "Conceptualization",
    "Data curation",
    "Formal analysis",
    "Funding acquisition",
    "Investigation",
    "Methodology",
    "Project administration",
    "Resources",
    "Software",
    "Supervision",
    "Validation",
    "Visualization",
    "Writing -- original draft",
    "Writing -- review and editing",
}
EXPECTED_DESCRIPTOR_MODELS = {
    "intercept_only",
    "size_only",
    "velocity_only",
    "force_ratio_only",
    "pore_transit_stokes_only",
    "force_plus_geometry",
    "size_velocity_interaction",
}


def resolve_recorded_file(
    recorded: object,
    *,
    context: Path | None = None,
    alternates: tuple[Path, ...] = (),
) -> Path:
    """Resolve a recorded file path after moving the project to another platform.

    Result files retain the original absolute path for traceability.  When that
    path is unavailable, this function reconstructs only paths rooted below the
    current ``project`` or ``paper1_rescue_revision`` directory.  Callers still
    verify the recorded SHA-256 digest, so relocation cannot make altered data
    pass.
    """

    original = Path(str(recorded))
    candidates = [original, *alternates]
    script = Path(__file__).resolve()
    paper_root = script.parents[1]
    project_root = script.parents[4]
    parts = original.parts
    for marker, root in (
        ("project", project_root),
        ("paper1_rescue_revision", paper_root),
    ):
        indices = [index for index, part in enumerate(parts) if part == marker]
        if indices:
            candidates.append(root.joinpath(*parts[indices[-1] + 1 :]))
    if context is not None and original.name:
        candidates.append(context.resolve().parent / original.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return original


def is_unmaterialized_cloud_file(path: Path) -> bool:
    """Return whether a nonempty file has metadata but no local data blocks.

    macOS File Provider services expose an undownloaded cloud file with its
    logical size but zero allocated blocks. Some readable Synology files retain
    that sparse-file report, so a bounded child process confirms byte access.
    Treat the file as unavailable only when that probe fails or times out.
    """
    stat = path.stat()
    zero_block_hint = bool(
        stat.st_size > 0 and getattr(stat, "st_blocks", 1) == 0
    )
    if not zero_block_hint:
        return False
    if not isinstance(path, Path):
        return True
    try:
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "from pathlib import Path; import sys; Path(sys.argv[1]).read_bytes()",
                str(path),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
    except subprocess.TimeoutExpired:
        return True
    return probe.returncode != 0

REQUIRED_AUDITED_MACROS = {
    "baseline_case_count": r"\RescueBaselineCases",
    "snapshot_time_bracket": r"\RescueMaxSnapshotBracket",
    "snapshot_btc_bracket": r"\RescueMaxSnapshotBTCInterval",
    "delaunay_external_scale": r"\RescueDelaunayPOneThroatDiameter",
    "descriptor_model": r"\RescueBestDescriptorModel",
    "descriptor_size_level_transfer": r"\RescueBestDescriptorHeldOutSizeRMSE",
    "descriptor_velocity_level_transfer": r"\RescueBestDescriptorHeldOutVelocityRMSE",
    "best_size_transfer_model": r"\RescueBestSizeTransferModel",
    "best_velocity_transfer_model": r"\RescueBestVelocityTransferModel",
    "fdw_robustness_verdict": r"\RescueFdWRobustnessVerdict",
    "runtime_rayleigh_fraction": r"\RescueMaxRuntimeRayleighFraction",
    "runtime_hertz_fraction": r"\RescueMaxRuntimeHertzFraction",
    "maximum_sampled_speed": r"\RescueMaxSampledSpeed",
    "maximum_speed_to_carrier_ratio": r"\RescueMaxSpeedToCarrierRatio",
    "cases_speed_above_carrier": r"\RescueCasesSpeedAboveCarrier",
    "maximum_speed_run_id": r"\RescueMaxSpeedRunID",
    "sampled_slip_reynolds": r"\RescueMaxSampledSlipRe",
    "hydraulic_response": r"\RescueMaxKCResistanceIncrease",
    "ct_global_porosity_convergence": r"\RescueCTMaxGlobalPorosityError",
    "ct_connectivity_convergence": r"\RescueCTMaxConnectivityLossError",
    "ct_mean_local_convergence": r"\RescueCTMaxMeanLocalPorosityLossError",
    "ct_max_local_convergence": r"\RescueCTMaxLocalPorosityLossError",
    "ct_hydraulic_proxy_convergence": r"\RescueCTMaxKCResistanceRatioError",
    "btc_connectivity_discordant_pairs": r"\RescueBTCConnectivityDiscordantPairs",
    "btc_connectivity_comparable_pairs": r"\RescueBTCConnectivityComparablePairs",
    "btc_local_porosity_discordant_pairs": r"\RescueBTCLocalPorosityDiscordantPairs",
    "btc_local_porosity_comparable_pairs": r"\RescueBTCLocalPorosityComparablePairs",
    "btc_hydraulic_discordant_pairs": r"\RescueBTCHydraulicDiscordantPairs",
    "btc_hydraulic_comparable_pairs": r"\RescueBTCHydraulicComparablePairs",
    "published_benchmark": r"\RescueBenchmarkNRMSE",
    "finite_re_sensitivity": r"\RescueFiniteReMaxDeltaBTC",
    "vector_sensitivity": r"\RescueVectorMaxDeltaBTC",
    "dynamic_bed_rms_displacement": r"\RescueDynamicBedMaxRMSDisplacement",
    "dynamic_bed_component_rms_displacement": r"\RescueDynamicBedMaxComponentRMSDisplacement",
    "dynamic_bed_center_of_mass_shift": r"\RescueDynamicBedMaxCOMShift",
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", required=True)
    parser.add_argument("--open-results", required=True)
    parser.add_argument("--clogging-results", required=True)
    parser.add_argument("--benchmark-results", required=True)
    parser.add_argument("--kikuchi-duplicate-comparison", required=True)
    parser.add_argument("--finite-re-results", required=True)
    parser.add_argument("--vector-stokes-results", required=True)
    parser.add_argument("--dynamic-bed-results", required=True)
    parser.add_argument("--bed-audit", required=True)
    parser.add_argument("--bed-equilibrium-audit", required=True)
    parser.add_argument("--bed-preparation-provenance", required=True)
    parser.add_argument("--delaunay-convergence", required=True)
    parser.add_argument("--voxel-geometry-validation", required=True)
    parser.add_argument("--buffered-bed-audit", required=True)
    parser.add_argument("--performance-audit", required=True)
    parser.add_argument("--immutability-audit", required=True)
    parser.add_argument("--formal-gate-audit", required=True)
    parser.add_argument("--numerical-integrity-audit", required=True)
    parser.add_argument("--stokes-validation", required=True)
    parser.add_argument("--single-orifice-validation", required=True)
    parser.add_argument("--collision-validation", required=True)
    parser.add_argument("--timestep-validation", required=True)
    parser.add_argument("--input-audit", required=True)
    parser.add_argument("--bibliography", required=True)
    parser.add_argument("--reference-audit", required=True)
    parser.add_argument("--literature-source-audit", required=True)
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--manuscript-macros", required=True)
    parser.add_argument("--manuscript-provenance", required=True)
    parser.add_argument("--raw-data-inventory", required=True)
    parser.add_argument("--scientific-evidence-coverage", required=True)
    parser.add_argument("--language-audit", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--compile", action="store_true")
    return parser.parse_args()


def json_compatible(value: object) -> object:
    """Recursively convert NumPy and pandas scalars into JSON-native values."""
    if value is pd.NA:
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [json_compatible(item) for item in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    return value


def pending_source_checks(
    path: Path,
    exists_name: str,
    downstream_names: tuple[str, ...],
) -> list[dict[str, object]]:
    """Return explicit failed checks when an upstream evidence file is absent."""
    detail = f"pending upstream evidence: {path}"
    return [
        {"name": exists_name, "passed": False, "detail": str(path)},
        *(
            {"name": name, "passed": False, "detail": detail}
            for name in downstream_names
        ),
    ]


def check_open_results(path: Path) -> list[dict[str, object]]:
    """Check matrix, release, packing, and solver-audit completeness."""
    checks: list[dict[str, object]] = []
    if not path.exists():
        return pending_source_checks(
            path,
            "open_results_exist",
            (
                "open_runs_35_complete",
                "open_exact_sensitivity_design_35",
                "open_insertion_counts",
                "open_first_passage_has_no_unresolved_preobservation_crossings",
                "open_thermo_atom_conservation_35_passed",
                "open_outlet_particle_accounting_35_passed",
                "open_dangerous_neighbor_builds_zero",
                "open_top_wall_bypass_diagnostic_audited",
            ),
        )
    frame = pd.read_csv(path)
    complete = frame[frame["status"] == "complete"]
    checks.append({"name": "open_runs_35_complete", "passed": len(complete) == 35, "detail": f"{len(complete)}/35"})

    def has_group(label: str) -> pd.Series:
        """Return exact membership in the semicolon-delimited evidence groups."""
        return complete["groups"].fillna("").astype(str).map(
            lambda value: label in {item.strip() for item in value.split(";") if item.strip()}
        )

    observation_time = pd.to_numeric(
        complete.get(
            "observation_time_s",
            pd.Series(np.nan, index=complete.index, dtype=float),
        ),
        errors="coerce",
    )

    release = complete[
        has_group("release_seed")
        & np.isclose(complete["df_over_dp"], 0.0225)
        & np.isclose(complete["gas_velocity_m_s"], 2.0)
        & complete["bed_seed"].eq(401)
    ]
    packing_exact = complete[
        has_group("packing_seed")
        & np.isclose(complete["gas_velocity_m_s"], 2.0)
        & complete["release_seed"].eq(401)
    ]
    window = complete[
        has_group("observation_window")
        & np.isclose(complete["df_over_dp"], 0.0225)
        & np.isclose(complete["gas_velocity_m_s"], 2.0)
        & complete["bed_seed"].eq(401)
        & np.isclose(observation_time, 0.12)
    ]
    criterion = complete[
        has_group("criterion_sensitivity")
        & np.isclose(complete["df_over_dp"], 0.0225)
        & np.isclose(complete["gas_velocity_m_s"], 2.0)
        & complete["bed_seed"].eq(401)
    ]
    release_keys = {
        (int(row.bed_seed), int(row.release_seed))
        for row in release.itertuples(index=False)
    }
    packing_keys = {
        (round(float(row.df_over_dp), 4), int(row.bed_seed), int(row.release_seed))
        for row in packing_exact.itertuples(index=False)
    }
    window_keys = {
        (int(row.bed_seed), int(row.release_seed), round(float(row.observation_time_s), 2))
        for row in window.itertuples(index=False)
    }
    criterion_keys = {
        (int(row.bed_seed), int(row.release_seed))
        for row in criterion.itertuples(index=False)
    }
    expected_release = {(401, seed) for seed in (401, 501, 601, 701, 801)}
    expected_packing = {
        (ratio, bed_seed, 401)
        for ratio in (0.0200, 0.0225, 0.0250)
        for bed_seed in (401, 501, 601)
    }
    expected_window = {(401, seed, 0.12) for seed in (401, 501, 601)}
    expected_criterion = {(401, seed) for seed in (401, 501, 601)}
    exact_design_passed = bool(
        len(release) == 5
        and release_keys == expected_release
        and len(packing_exact) == 9
        and packing_keys == expected_packing
        and len(window) == 3
        and window_keys == expected_window
        and len(criterion) == 3
        and criterion_keys == expected_criterion
    )
    checks.append(
        {
            "name": "open_exact_sensitivity_design_35",
            "passed": exact_design_passed,
            "detail": {
                "release": {"rows": len(release), "keys": sorted(release_keys)},
                "packing": {"rows": len(packing_exact), "keys": sorted(packing_keys)},
                "window": {"rows": len(window), "keys": sorted(window_keys)},
                "criterion": {"rows": len(criterion), "keys": sorted(criterion_keys)},
            },
        }
    )
    baseline = complete[
        has_group("baseline_matrix")
        & (complete["bed_seed"] == 401)
        & (complete["release_seed"] == 401)
    ]
    checks.append({"name": "baseline_5x5_complete", "passed": len(baseline) == 25, "detail": f"{len(baseline)}/25"})
    transition_release = complete[
        np.isclose(complete["df_over_dp"], 0.0225)
        & np.isclose(complete["gas_velocity_m_s"], 2.0)
        & (complete["bed_seed"] == 401)
    ]
    release_count = transition_release["release_seed"].nunique()
    checks.append({"name": "five_release_realizations", "passed": release_count == 5, "detail": int(release_count)})
    packing = complete[complete["bed_seed"].isin([401, 501, 601]) & has_group("packing_seed")]
    counts = packing.groupby("df_over_dp")["bed_seed"].nunique().to_dict()
    packing_pass = all(counts.get(value, 0) == 3 for value in (0.02, 0.0225, 0.025))
    checks.append({"name": "three_packings_three_regimes", "passed": packing_pass, "detail": counts})
    insertion_pass = bool(
        "inserted_count_final" in complete.columns
        and len(complete) == 35
        and complete["inserted_count_final"].eq(3000).all()
    )
    checks.append(
        {
            "name": "open_insertion_counts",
            "passed": insertion_pass,
            "detail": (
                complete["inserted_count_final"].value_counts().to_dict()
                if "inserted_count_final" in complete.columns
                else "missing inserted_count_final"
            ),
        }
    )
    unobserved_crossing_pass = bool(
        "first_observed_beyond_outlet_count" in complete.columns
        and len(complete) == 35
        and pd.to_numeric(
            complete["first_observed_beyond_outlet_count"], errors="coerce"
        ).eq(0).all()
    )
    checks.append(
        {
            "name": "open_first_passage_has_no_unresolved_preobservation_crossings",
            "passed": unobserved_crossing_pass,
            "detail": "no particle is first observed only after it has already crossed the outlet",
        }
    )
    thermo_conservation_pass = bool(
        "thermo_atom_conservation_passed" in complete.columns
        and len(complete) == 35
        and complete["thermo_atom_conservation_passed"].eq(True).all()
    )
    checks.append(
        {
            "name": "open_thermo_atom_conservation_35_passed",
            "passed": thermo_conservation_pass,
            "detail": "every complete case reconciles thermo atoms with saved in-domain particles",
        }
    )
    open_accounting_columns = {
        "open_collector_particle_accounting_passed",
        "removed_count_nonnegative",
        "removed_count_monotone",
        "removed_id_set_matches_count",
        "reappeared_after_removal_count",
        "never_observed_inserted_count",
        "unique_xhigh_removal_verified",
    }
    open_accounting_pass = bool(
        len(complete) == 35
        and open_accounting_columns.issubset(complete.columns)
        and complete["open_collector_particle_accounting_passed"].eq(True).all()
        and complete["removed_count_nonnegative"].eq(True).all()
        and complete["removed_count_monotone"].eq(True).all()
        and complete["removed_id_set_matches_count"].eq(True).all()
        and complete["reappeared_after_removal_count"].eq(0).all()
        and complete["never_observed_inserted_count"].eq(0).all()
        and complete["unique_xhigh_removal_verified"].eq(True).all()
    )
    checks.append(
        {
            "name": "open_outlet_particle_accounting_35_passed",
            "passed": open_accounting_pass,
            "detail": sorted(open_accounting_columns.difference(complete.columns)),
        }
    )
    dangerous_builds_pass = bool(
        len(complete) == 35
        and complete.get(
            "dangerous_neighbor_builds_audited", pd.Series(dtype=bool)
        ).astype(str).str.lower().eq("true").all()
        and complete.get(
            "dangerous_neighbor_builds_passed", pd.Series(dtype=bool)
        ).astype(str).str.lower().eq("true").all()
        and pd.to_numeric(
            complete.get("dangerous_neighbor_builds_total", pd.Series(dtype=float)),
            errors="coerce",
        ).eq(0).all()
    )
    checks.append(
        {
            "name": "open_dangerous_neighbor_builds_zero",
            "passed": dangerous_builds_pass,
            "detail": "all 35 formal trajectories explicitly report zero dangerous neighbor builds",
        }
    )
    boundary_columns = {
        "top_wall_proximity_unique_count",
        "outlet_crossings_with_top_wall_proximity",
        "outlet_crossing_top_wall_proximity_fraction",
        "minimum_sampled_top_wall_clearance_m",
    }
    if boundary_columns.issubset(complete.columns) and len(complete) == 35:
        top_count = pd.to_numeric(
            complete["top_wall_proximity_unique_count"], errors="coerce"
        )
        crossed_top = pd.to_numeric(
            complete["outlet_crossings_with_top_wall_proximity"], errors="coerce"
        )
        outlet_count = pd.to_numeric(complete["outlet_count_final"], errors="coerce")
        fraction = pd.to_numeric(
            complete["outlet_crossing_top_wall_proximity_fraction"], errors="coerce"
        )
        crossing_cases = outlet_count > 0
        boundary_pass = bool(
            top_count.between(0, 3000).all()
            and (crossed_top >= 0).all()
            and (crossed_top <= outlet_count).all()
            and fraction[crossing_cases].between(0.0, 1.0).all()
        )
    else:
        boundary_pass = False
    checks.append(
        {
            "name": "open_top_wall_bypass_diagnostic_audited",
            "passed": boundary_pass,
            "detail": sorted(boundary_columns.difference(complete.columns)),
        }
    )
    return checks


def check_clogging_results(path: Path) -> list[dict[str, object]]:
    """Check the five-case size-loading and numerical-CT branch."""
    if not path.exists():
        return pending_source_checks(
            path,
            "clogging_results_exist",
            (
                "clogging_ct_metrics_present",
                "clogging_insertion_fraction_minimum_0p95",
                "clogging_final_inventory_partition_closed",
                "clogging_hydraulic_proxy_audited",
                "clogging_ct_internal_consistency",
                "clogging_dangerous_neighbor_builds_zero",
                "clogging_ct_domain_matches_physical_lid",
                "clogging_ct_canonical_bed_provenance",
                "clogging_ct_face_connectivity_defined",
                "ct_resolution_canonical_bed_provenance",
                "ct_resolution_50um_converged",
                "ct_resolution_envelope_cases",
                "clogging_breakthrough_hydraulic_figure_exists",
                "breakthrough_clogging_observable_separation_audited",
            ),
        )
    frame = pd.read_csv(path)
    completed = frame[frame["status"].astype(str).str.startswith("complete")]
    required = {
        "baseline_inlet_connected_fraction_of_void",
        "combined_inlet_connected_fraction_of_void",
        "baseline_inlet_connected_void_volume_fraction",
        "combined_inlet_connected_void_volume_fraction",
        "connectivity_loss",
        "max_axial_connected_area_loss",
        "maximum_connected_area_loss_x_m",
        "clean_bottleneck_connected_area_fraction",
        "loaded_bottleneck_connected_area_fraction",
        "bottleneck_connected_area_loss",
        "clean_bottleneck_x_m",
        "loaded_bottleneck_x_m",
        "baseline_voxel_porosity",
        "combined_voxel_porosity",
        "max_local_porosity_loss",
        "mean_local_porosity_loss",
        "insertion_completion_fraction",
        "fine_particles_intersecting_bed_final",
        "in_domain_fine_count_final",
        "final_frame_fine_particle_count",
        "fine_particle_centres_upstream_final",
        "fine_particle_centres_in_bed_final",
        "fine_particle_centres_downstream_buffer_final",
        "final_inventory_partition_closed",
        "upstream_centre_fraction_of_inserted",
        "in_bed_centre_fraction_of_inserted",
        "downstream_buffer_centre_fraction_of_inserted",
        "removed_outlet_fraction_of_inserted",
        "final_location_and_removal_fraction_sum",
        "nominal_volume_of_intersecting_particles_m3",
        "voxelized_added_solid_volume_m3",
        "voxelized_added_solid_fraction_of_domain",
        "voxelized_to_nominal_intersecting_volume_ratio",
        "kozeny_carman_viscous_resistance_ratio",
        "kozeny_carman_viscous_resistance_increase",
        "voxel_size_m",
        "profile_domain_z_m",
        "dangerous_neighbor_builds_audited",
        "dangerous_neighbor_builds_total",
        "dangerous_neighbor_builds_passed",
    }
    insertion_columns = {
        "insertion_completion_fraction",
        "inserted_count_final",
        "debris_total_number",
    }
    insertion_audited = False
    insertion_values = pd.Series(np.nan, index=frame.index, dtype=float)
    if insertion_columns.issubset(frame.columns):
        insertion_values = pd.to_numeric(
            frame["insertion_completion_fraction"], errors="coerce"
        )
        inserted_values = pd.to_numeric(
            frame["inserted_count_final"], errors="coerce"
        )
        intended_values = pd.to_numeric(
            frame["debris_total_number"], errors="coerce"
        )
        insertion_audited = bool(
            np.isfinite(insertion_values.to_numpy(dtype=float)).all()
            and np.isfinite(inserted_values.to_numpy(dtype=float)).all()
            and np.isfinite(intended_values.to_numpy(dtype=float)).all()
            and insertion_values.between(0.0, 1.0).all()
            and (insertion_values > 0.0).all()
            and (inserted_values >= 0.0).all()
            and (intended_values > 0.0).all()
            and (inserted_values <= intended_values).all()
            and np.allclose(
                insertion_values,
                inserted_values / intended_values,
                rtol=0.0,
                atol=1.0e-12,
            )
        )
    insertion_sufficient = (
        insertion_audited
        and len(completed) == 5
        and insertion_values.loc[completed.index].ge(0.95).all()
    )
    inventory_columns = {
        "in_domain_fine_count_final",
        "final_frame_fine_particle_count",
        "fine_particle_centres_upstream_final",
        "fine_particle_centres_in_bed_final",
        "fine_particle_centres_downstream_buffer_final",
        "final_inventory_partition_closed",
        "inserted_count_final",
        "removed_count_final",
        "upstream_centre_fraction_of_inserted",
        "in_bed_centre_fraction_of_inserted",
        "downstream_buffer_centre_fraction_of_inserted",
        "removed_outlet_fraction_of_inserted",
        "final_location_and_removal_fraction_sum",
    }
    inventory_closed = False
    inventory_detail: object = sorted(inventory_columns.difference(completed.columns))
    if len(completed) == 5 and inventory_columns.issubset(completed.columns):
        inventory = completed[
            [
                "in_domain_fine_count_final",
                "final_frame_fine_particle_count",
                "fine_particle_centres_upstream_final",
                "fine_particle_centres_in_bed_final",
                "fine_particle_centres_downstream_buffer_final",
                "inserted_count_final",
                "removed_count_final",
                "upstream_centre_fraction_of_inserted",
                "in_bed_centre_fraction_of_inserted",
                "downstream_buffer_centre_fraction_of_inserted",
                "removed_outlet_fraction_of_inserted",
                "final_location_and_removal_fraction_sum",
            ]
        ].apply(pd.to_numeric, errors="coerce")
        categories = inventory[
            [
                "fine_particle_centres_upstream_final",
                "fine_particle_centres_in_bed_final",
                "fine_particle_centres_downstream_buffer_final",
            ]
        ].sum(axis=1)
        location_and_removal = categories + inventory["removed_count_final"]
        fractions = inventory[
            [
                "upstream_centre_fraction_of_inserted",
                "in_bed_centre_fraction_of_inserted",
                "downstream_buffer_centre_fraction_of_inserted",
                "removed_outlet_fraction_of_inserted",
            ]
        ]
        flags = completed["final_inventory_partition_closed"].astype(str).str.lower()
        inventory_closed = bool(
            np.isfinite(inventory.to_numpy(dtype=float)).all()
            and (inventory >= 0).all().all()
            and np.allclose(
                inventory["final_frame_fine_particle_count"],
                inventory["in_domain_fine_count_final"],
                rtol=0.0,
                atol=0.0,
            )
            and np.allclose(
                categories,
                inventory["final_frame_fine_particle_count"],
                rtol=0.0,
                atol=0.0,
            )
            and np.allclose(
                location_and_removal,
                inventory["inserted_count_final"],
                rtol=0.0,
                atol=0.0,
            )
            and fractions.ge(0.0).all().all()
            and fractions.le(1.0).all().all()
            and np.allclose(fractions.sum(axis=1), 1.0, rtol=0.0, atol=1.0e-12)
            and np.allclose(
                inventory["final_location_and_removal_fraction_sum"],
                1.0,
                rtol=0.0,
                atol=1.0e-12,
            )
            and flags.eq("true").all()
        )
        inventory_detail_frame = completed[
            [
                "fine_particle_centres_upstream_final",
                "fine_particle_centres_in_bed_final",
                "fine_particle_centres_downstream_buffer_final",
            ]
        ].copy()
        inventory_detail_frame.insert(
            0,
            "run_id",
            (
                completed["run_id"].astype(str)
                if "run_id" in completed
                else completed.index.map(str)
            ),
        )
        inventory_detail = inventory_detail_frame.to_dict(orient="records")
    hydraulic_proxy_audited = (
        "kozeny_carman_viscous_resistance_ratio" in completed.columns
        and len(completed) == 5
        and np.isfinite(
            pd.to_numeric(
                completed["kozeny_carman_viscous_resistance_ratio"], errors="coerce"
            ).to_numpy(dtype=float)
        ).all()
        and (
            pd.to_numeric(
                completed["kozeny_carman_viscous_resistance_ratio"], errors="coerce"
            )
            >= 1.0 - 1.0e-12
        ).all()
    )
    consistency_columns = {
        "baseline_voxel_porosity",
        "combined_voxel_porosity",
        "baseline_inlet_connected_void_volume_fraction",
        "combined_inlet_connected_void_volume_fraction",
        "connectivity_loss",
        "max_axial_connected_area_loss",
        "maximum_connected_area_loss_x_m",
        "clean_bottleneck_connected_area_fraction",
        "loaded_bottleneck_connected_area_fraction",
        "bottleneck_connected_area_loss",
        "clean_bottleneck_x_m",
        "loaded_bottleneck_x_m",
        "max_local_porosity_loss",
        "mean_local_porosity_loss",
        "kozeny_carman_viscous_resistance_ratio",
        "kozeny_carman_viscous_resistance_increase",
    }
    internal_consistency = False
    consistency_detail: object = sorted(consistency_columns.difference(completed.columns))
    if len(completed) == 5 and consistency_columns.issubset(completed.columns):
        numeric = completed[list(consistency_columns)].apply(
            pd.to_numeric, errors="coerce"
        )
        baseline_connected = numeric[
            "baseline_inlet_connected_void_volume_fraction"
        ].to_numpy(dtype=float)
        combined_connected = numeric[
            "combined_inlet_connected_void_volume_fraction"
        ].to_numpy(dtype=float)
        reported_loss = numeric["connectivity_loss"].to_numpy(dtype=float)
        expected_loss = 1.0 - combined_connected / baseline_connected
        clean_bottleneck = numeric[
            "clean_bottleneck_connected_area_fraction"
        ].to_numpy(dtype=float)
        loaded_bottleneck = numeric[
            "loaded_bottleneck_connected_area_fraction"
        ].to_numpy(dtype=float)
        reported_bottleneck_loss = numeric[
            "bottleneck_connected_area_loss"
        ].to_numpy(dtype=float)
        expected_bottleneck_loss = 1.0 - loaded_bottleneck / clean_bottleneck
        domain_length = 0.045
        internal_consistency = bool(
            np.isfinite(numeric.to_numpy(dtype=float)).all()
            and np.all(baseline_connected > 0.0)
            and np.all(clean_bottleneck > 0.0)
            and np.all(
                numeric["combined_voxel_porosity"].to_numpy(dtype=float)
                <= numeric["baseline_voxel_porosity"].to_numpy(dtype=float)
                + 1.0e-12
            )
            and np.all(combined_connected <= baseline_connected + 1.0e-12)
            and np.allclose(reported_loss, expected_loss, rtol=0.0, atol=1.0e-12)
            and np.all(loaded_bottleneck <= clean_bottleneck + 1.0e-12)
            and np.allclose(
                reported_bottleneck_loss,
                expected_bottleneck_loss,
                rtol=0.0,
                atol=1.0e-12,
            )
            and np.all((reported_loss >= -1.0e-12) & (reported_loss <= 1.0 + 1.0e-12))
            and numeric["max_axial_connected_area_loss"].between(0.0, 1.0).all()
            and numeric["bottleneck_connected_area_loss"].between(0.0, 1.0).all()
            and numeric["maximum_connected_area_loss_x_m"].between(0.0, domain_length).all()
            and numeric["clean_bottleneck_x_m"].between(0.0, domain_length).all()
            and numeric["loaded_bottleneck_x_m"].between(0.0, domain_length).all()
            and numeric["mean_local_porosity_loss"].between(0.0, 1.0).all()
            and numeric["max_local_porosity_loss"].between(0.0, 1.0).all()
            and np.all(
                numeric["mean_local_porosity_loss"].to_numpy(dtype=float)
                <= numeric["max_local_porosity_loss"].to_numpy(dtype=float)
                + 1.0e-12
            )
            and np.allclose(
                numeric["kozeny_carman_viscous_resistance_increase"],
                numeric["kozeny_carman_viscous_resistance_ratio"] - 1.0,
                rtol=0.0,
                atol=1.0e-12,
            )
        )
        consistency_detail = {
            "completed_cases": len(completed),
            "maximum_connectivity_identity_error": float(
                np.max(np.abs(reported_loss - expected_loss))
            ),
            "maximum_bottleneck_identity_error": float(
                np.max(
                    np.abs(reported_bottleneck_loss - expected_bottleneck_loss)
                )
            ),
            "maximum_hydraulic_identity_error": float(
                np.max(
                    np.abs(
                        numeric["kozeny_carman_viscous_resistance_increase"]
                        - (numeric["kozeny_carman_viscous_resistance_ratio"] - 1.0)
                    )
                )
            ),
        }
    checks = [
        {"name": "clogging_runs_5_complete", "passed": len(completed) == 5, "detail": f"{len(completed)}/5"},
        {"name": "clogging_ct_metrics_present", "passed": required.issubset(frame.columns), "detail": sorted(required.difference(frame.columns))},
        {"name": "clogging_insertion_fraction_audited", "passed": bool(insertion_audited), "detail": "achieved/intended insertion is finite, explicit and count-consistent"},
        {"name": "clogging_insertion_fraction_minimum_0p95", "passed": bool(insertion_sufficient), "detail": "every loading case achieves at least 95% of intended fine-particle count"},
        {
            "name": "clogging_final_inventory_partition_closed",
            "passed": inventory_closed,
            "detail": inventory_detail,
        },
        {"name": "clogging_hydraulic_proxy_audited", "passed": bool(hydraulic_proxy_audited), "detail": "finite dirty/clean Kozeny-Carman resistance ratio >= 1 for every completed case"},
        {
            "name": "clogging_ct_internal_consistency",
            "passed": internal_consistency,
            "detail": consistency_detail,
        },
        {
            "name": "clogging_dangerous_neighbor_builds_zero",
            "passed": bool(
                len(completed) == 5
                and completed.get("dangerous_neighbor_builds_audited", pd.Series(dtype=bool)).astype(str).str.lower().eq("true").all()
                and completed.get("dangerous_neighbor_builds_passed", pd.Series(dtype=bool)).astype(str).str.lower().eq("true").all()
                and pd.to_numeric(completed.get("dangerous_neighbor_builds_total", pd.Series(dtype=float)), errors="coerce").eq(0).all()
            ),
            "detail": "all five formal loading cases explicitly report zero dangerous neighbor builds",
        },
    ]
    metadata_path = path.parent / "geometric_clogging_ct_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        physical_domain = metadata.get("physical_domain_m", [])
        metadata_height = (
            float(physical_domain[2]) if len(physical_domain) == 3 else float("nan")
        )
        result_heights = pd.to_numeric(
            completed.get("profile_domain_z_m", pd.Series(dtype=float)),
            errors="coerce",
        )
        domain_consistent = bool(
            len(completed) == 5
            and np.isfinite(metadata_height)
            and len(result_heights) == 5
            and np.isclose(result_heights.to_numpy(dtype=float), metadata_height).all()
        )
        metadata_bed_path = str(metadata.get("accepted_bed_data_path", ""))
        metadata_bed_sha = str(metadata.get("accepted_bed_data_sha256", ""))
        connectivity_stencil = str(metadata.get("void_connectivity_stencil", ""))
        result_bed_sha = completed.get(
            "profile_clean_domain_accepted_bed_data_sha256",
            pd.Series(dtype=str),
        ).astype(str)
        canonical_bed_provenance = bool(
            len(completed) == 5
            and "bed_reequilibration_stage2_90gpa" in metadata_bed_path
            and metadata_bed_path.endswith("paper1_bed_b401_reequilibrated_stage2_90gpa.data")
            and len(metadata_bed_sha) == 64
            and len(result_bed_sha) == 5
            and result_bed_sha.eq(metadata_bed_sha).all()
        )
        face_connectivity_defined = connectivity_stencil == "6-neighbour face connectivity"
    else:
        metadata_height = float("nan")
        result_heights = pd.Series(dtype=float)
        domain_consistent = False
        metadata_bed_path = ""
        metadata_bed_sha = ""
        result_bed_sha = pd.Series(dtype=str)
        canonical_bed_provenance = False
        connectivity_stencil = ""
        face_connectivity_defined = False
    checks.append(
        {
            "name": "clogging_ct_domain_matches_physical_lid",
            "passed": domain_consistent,
            "detail": {
                "metadata": str(metadata_path),
                "metadata_height_m": metadata_height,
                "result_heights_m": result_heights.tolist(),
            },
        }
    )
    checks.append(
        {
            "name": "clogging_ct_canonical_bed_provenance",
            "passed": canonical_bed_provenance,
            "detail": {
                "metadata_bed_path": metadata_bed_path,
                "metadata_bed_sha256": metadata_bed_sha,
                "result_bed_sha256": result_bed_sha.tolist(),
            },
        }
    )
    checks.append(
        {
            "name": "clogging_ct_face_connectivity_defined",
            "passed": face_connectivity_defined,
            "detail": connectivity_stencil,
        }
    )
    convergence_path = path.parent / "ct_resolution_convergence.csv"
    if not convergence_path.exists():
        checks.append({"name": "ct_resolution_convergence_exists", "passed": False, "detail": str(convergence_path)})
        return checks
    convergence = pd.read_csv(convergence_path)
    convergence_bed_paths = convergence.get(
        "accepted_bed_data_path", pd.Series(dtype=str)
    ).astype(str)
    convergence_bed_shas = convergence.get(
        "accepted_bed_data_sha256", pd.Series(dtype=str)
    ).astype(str)
    resolution_bed_provenance = bool(
        len(convergence) == 6
        and len(convergence_bed_paths) == 6
        and convergence_bed_paths.eq(metadata_bed_path).all()
        and len(convergence_bed_shas) == 6
        and convergence_bed_shas.eq(metadata_bed_sha).all()
    )
    checks.append(
        {
            "name": "ct_resolution_canonical_bed_provenance",
            "passed": resolution_bed_provenance,
            "detail": {
                "metadata_bed_path": metadata_bed_path,
                "metadata_bed_sha256": metadata_bed_sha,
                "resolution_bed_paths": convergence_bed_paths.tolist(),
                "resolution_bed_sha256": convergence_bed_shas.tolist(),
            },
        }
    )
    expected_sizes = {1.0e-4, 5.0e-5, 2.5e-5}
    observed_sizes = set(pd.to_numeric(convergence.get("voxel_size_m", pd.Series(dtype=float)), errors="coerce").dropna())
    checks.append(
        {
            "name": "ct_resolution_100_50_25um_complete",
            "passed": len(convergence) == 6
            and convergence.get("run_id", pd.Series(dtype=str)).nunique() == 2
            and all(
                any(np.isclose(value, observed) for observed in observed_sizes)
                for value in expected_sizes
            )
            and all(
                len(group) == 3
                and all(
                    any(np.isclose(value, observed) for observed in group["voxel_size_m"])
                    for value in expected_sizes
                )
                for _, group in convergence.groupby("run_id")
            ),
            "detail": {
                "observed_sizes_m": sorted(observed_sizes),
                "rows": len(convergence),
                "case_count": convergence.get(
                    "run_id", pd.Series(dtype=str)
                ).nunique(),
            },
        }
    )
    row_50 = convergence[
        np.isclose(pd.to_numeric(convergence["voxel_size_m"], errors="coerce"), 5.0e-5)
    ]
    tolerance = {
        "absolute_error_vs_25um_baseline_porosity": 0.01,
        "absolute_error_vs_25um_combined_porosity": 0.01,
        "absolute_error_vs_25um_connectivity_loss": 0.01,
        "absolute_error_vs_25um_mean_local_porosity_loss": 0.01,
        "absolute_error_vs_25um_max_local_porosity_loss": 0.05,
        "absolute_error_vs_25um_max_axial_connected_area_loss": 0.05,
        "absolute_error_vs_25um_bottleneck_connected_area_loss": 0.05,
        "absolute_error_vs_25um_kozeny_carman_viscous_resistance_ratio": 0.05,
    }
    values = {
        column: (
            pd.to_numeric(row_50[column], errors="coerce").tolist()
            if column in row_50
            else []
        )
        for column in tolerance
    }
    converged = len(row_50) == 2 and all(
        len(values[column]) == 2
        and np.isfinite(np.asarray(values[column], dtype=float)).all()
        and np.all(np.asarray(values[column], dtype=float) <= limit)
        for column, limit in tolerance.items()
    )
    checks.append(
        {
            "name": "ct_resolution_50um_converged",
            "passed": bool(converged),
            "detail": {"absolute_errors": values, "predeclared_tolerances": tolerance},
        }
    )
    selected_run_ids = set(convergence.get("run_id", pd.Series(dtype=str)).astype(str))
    selection_rules = set(
        convergence.get("selection_rule", pd.Series(dtype=str)).astype(str)
    )
    selection_roles = set(
        convergence.get("selection_role", pd.Series(dtype=str)).astype(str)
    )
    checks.append(
        {
            "name": "ct_resolution_envelope_cases",
            "passed": selected_run_ids
            == {
                "paper1_clogging_df0p1_ug0p5_n30000",
                "paper1_clogging_df0p2_ug0p5_n30000",
            }
            and selection_rules
            == {
                "maximum intended fine-solid volume and smallest particle at maximum available loading"
            }
            and selection_roles
            == {
                "maximum_intended_fine_solid_volume",
                "smallest_particle_at_maximum_available_loading",
            },
            "detail": {
                "run_ids": sorted(selected_run_ids),
                "selection_rules": sorted(selection_rules),
                "selection_roles": sorted(selection_roles),
            },
        }
    )
    diagnostic_figure = path.parent / "breakthrough_vs_hydraulic_degradation.pdf"
    checks.append(
        {
            "name": "clogging_breakthrough_hydraulic_figure_exists",
            "passed": diagnostic_figure.exists() and diagnostic_figure.stat().st_size > 1000,
            "detail": {
                "path": str(diagnostic_figure),
                "bytes": diagnostic_figure.stat().st_size if diagnostic_figure.exists() else 0,
            },
        }
    )
    separation_path = path.parent / "breakthrough_clogging_observable_separation.json"
    separation_passed = False
    separation_detail: object = str(separation_path)
    if separation_path.exists():
        try:
            separation = json.loads(separation_path.read_text(encoding="utf-8"))
            records = separation.get("case_records", [])
            associations = [
                separation.get("btc_vs_connectivity_loss", {}),
                separation.get("btc_vs_max_local_porosity_loss", {}),
                separation.get("btc_vs_max_axial_connected_area_loss", {}),
                separation.get("btc_vs_bottleneck_connected_area_loss", {}),
                separation.get("btc_vs_viscous_resistance_increase", {}),
            ]
            record_ids = {str(record.get("run_id")) for record in records}
            completed_ids = set(completed["run_id"].astype(str))
            required_record_values = {
                "btc_final",
                "connectivity_loss",
                "max_local_porosity_loss",
                "max_axial_connected_area_loss",
                "bottleneck_connected_area_loss",
                "kozeny_carman_viscous_resistance_increase",
            }
            separation_passed = bool(
                int(separation.get("case_count", 0)) == 5
                and len(records) == 5
                and record_ids == completed_ids
                and all(
                    required_record_values.issubset(record)
                    and np.isfinite(
                        [float(record[key]) for key in required_record_values]
                    ).all()
                    for record in records
                )
                and all(
                    0 <= int(item.get("rank_discordant_case_pairs", -1))
                    <= int(item.get("comparable_case_pairs", -1))
                    <= 10
                    for item in associations
                )
                and "do not imply statistical or causal independence"
                in str(separation.get("scope", ""))
            )
            separation_detail = {
                "path": str(separation_path),
                "case_count": len(records),
                "run_ids": sorted(record_ids),
            }
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            separation_detail = str(error)
    checks.append(
        {
            "name": "breakthrough_clogging_observable_separation_audited",
            "passed": separation_passed,
            "detail": separation_detail,
        }
    )
    return checks


def check_high_loading_topology_interpretation(
    clogging_results: Path,
) -> list[dict[str, object]]:
    """Require bounded resolution- and grid-phase-aware terminal CT topology."""
    root = clogging_results.parent / "high_loading_topology_interpretation"
    summary_path = root / "high_loading_topology_interpretation.json"
    comparison_path = root / "high_loading_topology_resolution_comparison.csv"
    completion_path = root / "high_loading_topology_interpretation_complete.json"
    binding_path = clogging_results.parent / "ct_resolution_convergence_binding.json"
    required_paths = (
        summary_path,
        comparison_path,
        binding_path,
        completion_path,
    )
    if not all(path.exists() for path in required_paths):
        return [
            {
                "name": "high_loading_topology_interpretation_present",
                "passed": False,
                "detail": {
                    str(path): path.exists()
                    for path in required_paths
                },
            },
            {
                "name": "high_loading_topology_scope_bounded",
                "passed": False,
                "detail": "pending terminal high-loading CT topology interpretation",
            },
        ]
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        binding = json.loads(binding_path.read_text(encoding="utf-8"))
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        comparison = pd.read_csv(comparison_path)
        limits = summary.get("predeclared_numerical_stability_limits", {})
        expected_labels = {"b401_df0p1_n30000", "b401_df0p2_n30000"}
        allowed_decisions = {
            "report_both_as_secondary_resolution_stable_descriptors",
            "report_interface_exponent_only_euler_resolution_sensitive",
            "omit_quantitative_topology_claim_resolution_sensitive",
        }
        expected_timesteps = {
            "b401_df0p1_n30000": 25_125_000,
            "b401_df0p2_n30000": 12_562_500,
        }
        source_provenance = summary.get("source_provenance", {})
        grid_phase_provenance = summary.get("grid_phase_provenance", {})
        provenance_closed = bool(
            set(source_provenance) == expected_labels
            and all(
                int(source_provenance[label].get("timestep", -1))
                == expected_timesteps[label]
                and int(source_provenance[label].get("inserted_count_final", -1))
                == 30_000
                and int(
                    source_provenance[label].get(
                        "source_frame_fine_particle_count", -1
                    )
                )
                == int(
                    source_provenance[label].get(
                        "in_domain_fine_count_final", -2
                    )
                )
                and int(
                    source_provenance[label].get(
                        "in_domain_fine_count_final", -1
                    )
                )
                + int(source_provenance[label].get("removed_count_final", -1))
                == 30_000
                and source_provenance[label].get("inventory_balance_closed") is True
                and all(
                    float(source_provenance[label].get(key, 0.0)) > 0.0
                    for key in (
                        "physical_domain_x_m",
                        "physical_domain_y_m",
                        "physical_domain_z_m",
                    )
                )
                and source_provenance[label].get("physical_box_sizes_mm")
                == "0.2,0.4,0.8,1.6,3.2"
                and "6-neighbour" in str(
                    source_provenance[label].get(
                        "void_connectivity_definition", ""
                    )
                )
                and "26-neighbour" in str(
                    source_provenance[label].get(
                        "void_connectivity_definition", ""
                    )
                )
                and "exterior voxels are not added" in str(
                    source_provenance[label].get(
                        "domain_boundary_convention", ""
                    )
                )
                and "half-box origin shifts" in str(
                    source_provenance[label].get(
                        "box_partition_convention", ""
                    )
                )
                and all(
                    len(str(source_provenance[label].get(key, ""))) == 64
                    for key in (
                        "source_dump_sha256",
                        "accepted_bed_data_sha256",
                        "transport_audit_sha256",
                    )
                )
                for label in expected_labels
            )
        )
        phase_provenance_closed = bool(
            set(grid_phase_provenance) == expected_labels
            and all(
                len(str(grid_phase_provenance[label].get("summary_sha256", "")))
                == 64
                and all(
                    character in "0123456789abcdef"
                    for character in str(
                        grid_phase_provenance[label].get("summary_sha256", "")
                    )
                )
                and str(grid_phase_provenance[label].get("summary_path", "")).endswith(
                    "/ct_grid_phase_sensitivity.json"
                )
                and isinstance(
                    grid_phase_provenance[label].get(
                        "interface_grid_phase_stable"
                    ),
                    bool,
                )
                and isinstance(
                    grid_phase_provenance[label].get("euler_grid_phase_stable"),
                    bool,
                )
                and isinstance(
                    grid_phase_provenance[label].get(
                        "clean_loaded_euler_same_nonzero_sign_all_phases"
                    ),
                    bool,
                )
                and (
                    grid_phase_provenance[label].get(
                        "clean_loaded_euler_same_nonzero_sign_all_phases"
                    )
                    is True
                    or grid_phase_provenance[label].get(
                        "euler_grid_phase_stable"
                    )
                    is False
                )
                and grid_phase_provenance[label].get(
                    "source_matches_resolution_topology"
                )
                is True
                and grid_phase_provenance[label].get("bed_data_sha256")
                == source_provenance[label].get("accepted_bed_data_sha256")
                and grid_phase_provenance[label].get("fine_dump_sha256")
                == source_provenance[label].get("source_dump_sha256")
                and grid_phase_provenance[label].get("transport_audit_sha256")
                == source_provenance[label].get("transport_audit_sha256")
                for label in expected_labels
            )
        )
        required_comparison_columns = {
            "case_label",
            "interface_resolution_stable",
            "interface_grid_phase_stable",
            "interface_numerically_stable",
            "euler_resolution_stable",
            "clean_loaded_euler_same_nonzero_sign_all_resolutions",
            "euler_grid_phase_stable",
            "euler_numerically_stable",
        }
        comparison_logic_closed = False
        if required_comparison_columns.issubset(comparison.columns):
            rows = comparison.set_index("case_label")
            comparison_logic_closed = bool(
                set(rows.index.astype(str)) == expected_labels
                and all(
                    bool(rows.loc[label, "interface_numerically_stable"])
                    == (
                        bool(rows.loc[label, "interface_resolution_stable"])
                        and bool(rows.loc[label, "interface_grid_phase_stable"])
                    )
                    and bool(rows.loc[label, "euler_numerically_stable"])
                    == (
                        bool(rows.loc[label, "euler_resolution_stable"])
                        and bool(rows.loc[label, "euler_grid_phase_stable"])
                    )
                    and (
                        not bool(rows.loc[label, "euler_resolution_stable"])
                        or bool(
                            rows.loc[
                                label,
                                "clean_loaded_euler_same_nonzero_sign_all_resolutions",
                            ]
                        )
                    )
                    and bool(rows.loc[label, "interface_grid_phase_stable"])
                    == bool(
                        grid_phase_provenance[label].get(
                            "interface_grid_phase_stable"
                        )
                    )
                    and bool(rows.loc[label, "euler_grid_phase_stable"])
                    == bool(
                        grid_phase_provenance[label].get(
                            "euler_grid_phase_stable"
                        )
                    )
                    for label in expected_labels
                )
            )
        interface_combined = bool(
            comparison_logic_closed
            and comparison["interface_numerically_stable"].astype(bool).all()
        )
        euler_combined = bool(
            comparison_logic_closed
            and comparison["euler_numerically_stable"].astype(bool).all()
        )
        expected_decision = (
            "report_both_as_secondary_resolution_stable_descriptors"
            if interface_combined and euler_combined
            else "report_interface_exponent_only_euler_resolution_sensitive"
            if interface_combined
            else "omit_quantitative_topology_claim_resolution_sensitive"
        )
        completion_artifacts = completion.get("artifacts", {})
        completion_hashes_match = bool(
            isinstance(completion_artifacts, dict)
            and all(
                any(
                    str(key).endswith(f"/{path.name}")
                    and value
                    == hashlib.sha256(path.read_bytes()).hexdigest()
                    for key, value in completion_artifacts.items()
                )
                for path in (summary_path, comparison_path)
            )
        )
        ct_root = clogging_results.parent
        binding_inputs = (
            ct_root / "ct_resolution_convergence.csv",
            ct_root
            / "high_loading_topology_resolution"
            / "df0p1_n30000"
            / "ct_topology_resolution.csv",
            ct_root
            / "high_loading_topology_resolution"
            / "df0p2_n30000"
            / "ct_topology_resolution.csv",
        )
        figure_metadata = ct_root / "ct_resolution_convergence_figure.json"
        resolution_summary = ct_root / "ct_resolution_convergence.json"
        binding_input_hashes = binding.get("input_sha256", {})
        binding_closed = bool(
            binding.get("status")
            == "verified_final_eight_panel_ct_resolution_figure"
            and int(binding.get("panel_count", 0)) == 8
            and set(binding.get("topology_case_labels", [])) == expected_labels
            and all(path.is_file() for path in binding_inputs)
            and isinstance(binding_input_hashes, dict)
            and sorted(binding_input_hashes.values())
            == sorted(
                hashlib.sha256(path.read_bytes()).hexdigest()
                for path in binding_inputs
            )
            and figure_metadata.is_file()
            and binding.get("metadata_sha256")
            == hashlib.sha256(figure_metadata.read_bytes()).hexdigest()
            and resolution_summary.is_file()
            and binding.get("resolution_summary_sha256")
            == hashlib.sha256(resolution_summary.read_bytes()).hexdigest()
            and binding.get("output_sha256")
            == {
                suffix: hashlib.sha256(
                    (ct_root / f"ct_resolution_convergence.{suffix}").read_bytes()
                ).hexdigest()
                for suffix in ("pdf", "eps", "tiff", "png")
                if (ct_root / f"ct_resolution_convergence.{suffix}").is_file()
            }
            and len(binding.get("output_sha256", {})) == 4
        )
        present = bool(
            summary.get("status")
            == "complete_terminal_high_loading_topology_interpretation"
            and completion.get("status") == "complete"
            and int(summary.get("case_count", -1)) == 2
            and len(comparison) == 2
            and set(comparison.get("case_label", pd.Series(dtype=str)).astype(str))
            == expected_labels
            and provenance_closed
            and phase_provenance_closed
            and comparison_logic_closed
            and completion_hashes_match
            and binding_closed
            and completion.get("manuscript_decision")
            == summary.get("manuscript_decision")
            and summary.get("manuscript_decision") == expected_decision
            and summary.get("interface_numerically_stable_all_cases")
            is interface_combined
            and summary.get("euler_numerically_stable_all_cases") is euler_combined
        )
        scope = str(summary.get("scope", "")).lower()
        bounded = bool(
            present
            and summary.get("manuscript_decision") in allowed_decisions
            and summary.get("resolution_triplet_um") == [25.0, 50.0, 100.0]
            and math.isclose(
                float(limits.get("interface_relative_difference_50_vs_25_max", math.nan)),
                0.15,
            )
            and math.isclose(
                float(
                    limits.get(
                        "euler_absolute_difference_50_vs_25_max_percentage_points",
                        math.nan,
                    )
                ),
                0.5,
            )
            and math.isclose(
                float(limits.get("euler_relative_difference_50_vs_25_max", math.nan)),
                0.25,
            )
            and math.isclose(
                float(limits.get("interface_fit_r2_minimum", math.nan)), 0.99
            )
            and "not an intrinsic material fractal dimension" in scope
            and "not" in scope
            and ("topology" in scope or "morphology" in scope)
            and "transition" in scope
        )
        detail: object = {
            "summary": str(summary_path),
            "comparison": str(comparison_path),
            "completion": str(completion_path),
            "decision": summary.get("manuscript_decision"),
            "limits": limits,
            "scope": summary.get("scope"),
            "terminal_particle_inventory_closed": provenance_closed,
            "terminal_grid_phase_provenance_closed": phase_provenance_closed,
            "resolution_and_grid_phase_logic_closed": comparison_logic_closed,
            "completion_hashes_match": completion_hashes_match,
        }
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        present = False
        bounded = False
        detail = str(error)
    return [
        {
            "name": "high_loading_topology_interpretation_present",
            "passed": present,
            "detail": detail,
        },
        {
            "name": "high_loading_topology_scope_bounded",
            "passed": bounded,
            "detail": detail,
        },
    ]


def check_benchmark_terminal_collection(
    path: Path,
    expected_run_id: str = "kikuchi2015_disp_b401_n6000_e0p5_cv1p0_dynamicbed",
) -> dict[str, object]:
    """Require a complete or explicitly time-limited terminal state."""
    passed = False
    detail: object = str(path)
    if path.exists():
        try:
            terminal = json.loads(path.read_text(encoding="utf-8"))
            status = str(terminal.get("status", ""))
            terminal_complete = status == "terminal_complete"
            terminal_cap = status == "terminal_cap_reached"
            post_feed = float(
                terminal.get("post_feed_observation_time_s", float("nan"))
            )
            passed = bool(
                (terminal_complete or terminal_cap)
                and terminal.get("run_id") == expected_run_id
                and int(terminal.get("inserted_particles", -1)) == 6000
                and float(terminal.get("recent_window_s", float("nan"))) == 0.1
                and float(terminal.get("minimum_crossing_fraction", float("nan"))) == 0.95
                and float(terminal.get("maximum_recent_crossing_fraction", float("nan"))) == 0.005
                and np.isfinite(post_feed)
                and post_feed <= 3.0 + 1.0e-8
                and float(terminal.get("maximum_post_feed_observation_time_s", float("nan"))) == 3.0
                and int(terminal.get("extra_steps", -1)) == 0
                and (
                    (
                        terminal_complete
                        and float(terminal.get("crossing_fraction", float("nan"))) >= 0.95
                        and float(terminal.get("recent_crossing_fraction", float("nan"))) <= 0.005
                    )
                    or (terminal_cap and post_feed >= 3.0 - 1.0e-8)
                )
            )
            detail = terminal
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            detail = str(error)
    return {
        "name": "published_benchmark_terminal_state_recorded",
        "passed": passed,
        "detail": detail,
    }


def external_validation_claim_supported(
    terminal_status: str,
    profile_agreement_passed: bool,
    rolling_law_resolved: bool = True,
    source_normalization_bounded: bool = True,
) -> bool:
    """Allow a radial-validation claim only after a declared final endpoint."""
    return (
        terminal_status in {"terminal_complete", "terminal_cap_reached"}
        and profile_agreement_passed
        and rolling_law_resolved
        and source_normalization_bounded
    )


def check_open_collector_boundary_smoke(path: Path) -> dict[str, object]:
    """Require direct solver evidence that counted particles cannot rebound."""
    passed = False
    detail: object = str(path)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            crossing_step = float(data.get("interpolated_crossing_step", float("nan")))
            passed = bool(
                data.get("passed") is True
                and data.get("status") == "passed"
                and int(data.get("crossing_count", -1)) == 1
                and np.isfinite(crossing_step)
                and int(data.get("post_crossing_saved_state_count", 0)) >= 1
                and data.get("particle_absent_at_final") is True
                and data.get("upward_velocity_after_crossing") is False
                and data.get("solver_fatal_signature") is False
            )
            detail = data
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            detail = str(error)
    return {
        "name": "published_benchmark_open_collector_boundary_smoke_passed",
        "passed": passed,
        "detail": detail,
    }


def check_gas_swept_open_outlet_smoke(path: Path) -> dict[str, object]:
    """Require axial solver evidence for the gas-swept open outlet."""
    passed = False
    detail: object = str(path)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            crossing_step = float(
                data.get("interpolated_crossing_step", float("nan"))
            )
            passed = bool(
                data.get("passed") is True
                and data.get("status") == "passed"
                and int(data.get("crossing_count", -1)) == 1
                and np.isfinite(crossing_step)
                and int(data.get("post_crossing_saved_state_count", 0)) >= 1
                and data.get("particle_absent_at_final") is True
                and data.get("backward_velocity_after_crossing") is False
                and data.get("solver_fatal_signature") is False
            )
            detail = data
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            detail = str(error)
    return {
        "name": "gas_swept_open_outlet_boundary_smoke_passed",
        "passed": passed,
        "detail": detail,
    }


def check_type_selective_outlet_support(path: Path) -> dict[str, object]:
    """Require a low-impact solver test of type-1-only outlet support."""
    passed = False
    detail: object = str(path)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            overlap = float(data.get("bed_maximum_wall_overlap_m", float("nan")))
            overlap_limit = float(
                data.get("maximum_allowed_bed_overlap_m", float("nan"))
            )
            bed_velocity = float(
                data.get("bed_initial_axial_velocity_m_s", float("nan"))
            )
            fine_velocity = float(
                data.get("fine_initial_axial_velocity_m_s", float("nan"))
            )
            passed = bool(
                data.get("passed") is True
                and data.get("status") == "passed"
                and data.get("bed_particle_retained") is True
                and np.isfinite(overlap)
                and overlap >= 0.0
                and np.isfinite(overlap_limit)
                and overlap_limit == 1.0e-6
                and overlap <= overlap_limit
                and data.get("production_scale_overlap_passed") is True
                and data.get("bed_maximum_wall_overlap_basis")
                == (
                    "maximum over saved trajectory frames; continuous contact severity is "
                    "bounded independently by fix check/timestep/gran"
                )
                and np.isfinite(bed_velocity)
                and np.isclose(bed_velocity, 0.2, rtol=0.0, atol=1.0e-12)
                and np.isfinite(fine_velocity)
                and np.isclose(fine_velocity, 2.0, rtol=0.0, atol=1.0e-12)
                and data.get("fine_particle_crossed_support_plane") is True
                and data.get("fine_particle_backward_after_crossing") is False
                and data.get("fine_particle_absent_at_final") is True
                and data.get("runtime_timestep_safety") is True
                and int(data.get("dangerous_neighbor_builds_total", -1)) == 0
                and data.get("solver_fatal_signature") is False
            )
            detail = data
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            detail = str(error)
    return {
        "name": "type_selective_outlet_support_smoke_passed",
        "passed": passed,
        "detail": detail,
    }


def check_open_sensitivity_input_audit(path: Path) -> dict[str, object]:
    """Require all frozen and dynamic sensitivity inputs to preserve fine passage."""
    passed = False
    detail: object = str(path)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            cases = data.get("cases", [])
            expected_branches = {
                "finite_re_drag_sensitivity",
                "vector_stokes_drag_sensitivity",
                "geometric_clogging_branch",
                "dynamic_bed_sensitivity",
            }
            passed = bool(
                data.get("schema_version") == 1
                and set(data.get("branches", [])) == expected_branches
                and int(data.get("case_count", -1)) == 14
                and int(data.get("passed_count", -1)) == 14
                and data.get("all_selected_inputs_passed") is True
                and len(cases) == 14
                and all(case.get("passed") is True for case in cases)
                and all(case.get("fine_particle_open_outlet") is True for case in cases)
                and all(case.get("one_open_loss_policy") is True for case in cases)
                and all(case.get("no_closed_loss_policy") is True for case in cases)
                and all(case.get("final_dump_steps_match_run") is True for case in cases)
                and all(
                    case.get("outlet_wall_groups")
                    == ("bed" if case.get("bed_mode") == "dynamic" else "")
                    for case in cases
                )
            )
            detail = data
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            detail = str(error)
    return {
        "name": "open_sensitivity_inputs_14_passed",
        "passed": passed,
        "detail": detail,
    }


def check_exact_sensitivity_input_audit(
    path: Path, branch: str, expected_count: int
) -> dict[str, object]:
    """Require exact source transformations and an identical packed-bed data source."""
    name = f"{branch}_exact_transform_{expected_count}_passed"
    passed = False
    detail: object = str(path)
    if path.exists():
        try:
            frame = pd.read_csv(path)
            required = {
                "run_id",
                "source_run_id",
                "source_input_sha256",
                "generated_input_sha256",
                "bed_data_path",
                "bed_data_sha256",
                "exact_predeclared_text_transform",
                "same_bed_data_path",
                "passed",
            }
            if branch == "drag_sensitivity":
                required.add("branch")
            if branch == "dynamic_bed":
                required.update(
                    {
                        "bed_only_outlet_support",
                        "fine_particle_open_outlet",
                    }
                )
            missing = required.difference(frame.columns)
            truth = lambda column: frame[column].astype(str).str.lower().eq("true")
            branch_composition_valid = True
            if branch == "drag_sensitivity" and not missing:
                branch_counts = frame.groupby("branch").size().to_dict()
                branch_composition_valid = branch_counts == {
                    "finite_re": 3,
                    "vector_stokes": 3,
                }
            passed = bool(
                len(frame) == expected_count
                and not missing
                and frame["run_id"].nunique() == expected_count
                and branch_composition_valid
                and truth("exact_predeclared_text_transform").all()
                and truth("same_bed_data_path").all()
                and truth("passed").all()
                and frame["source_input_sha256"].astype(str).str.fullmatch(r"[0-9a-f]{64}").all()
                and frame["generated_input_sha256"].astype(str).str.fullmatch(r"[0-9a-f]{64}").all()
                and frame["bed_data_sha256"].astype(str).str.fullmatch(r"[0-9a-f]{64}").all()
                and (
                    branch != "dynamic_bed"
                    or (
                        truth("bed_only_outlet_support").all()
                        and truth("fine_particle_open_outlet").all()
                    )
                )
            )
            detail = {
                "rows": len(frame),
                "expected_rows": expected_count,
                "missing_columns": sorted(missing),
                "branch_composition_valid": branch_composition_valid,
            }
        except (OSError, TypeError, ValueError, KeyError) as error:
            detail = str(error)
    return {"name": name, "passed": passed, "detail": detail}


def check_gas_swept_packed_bed_preflight(
    gate_path: Path, audit_path: Path
) -> dict[str, object]:
    """Require one real-bed execution of the formal open-outlet protocol."""
    passed = False
    detail: object = {"gate": str(gate_path), "audit": str(audit_path)}
    if gate_path.exists() and audit_path.exists():
        try:
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            passed = bool(
                gate.get("passed") is True
                and gate.get("verdict") == "passed_audit_only"
                and gate.get("particle_accounting_mode")
                == "open_outlet_saved_domain_reconciliation"
                and gate.get("all_sampled_atom_conservation") is True
                and gate.get("runtime_timestep_safety") is True
                and gate.get("dangerous_neighbor_builds_passed") is True
                and gate.get("frozen_bed_immutable") is True
                and int(gate.get("frozen_bed_particle_count", -1)) == 10_000
                and int(gate.get("latest_step", -1))
                == int(gate.get("target_step", -2))
                and audit.get("status") == "complete"
                and int(audit.get("inserted_count_final", -1)) == 10
                and int(audit.get("in_domain_fine_count_final", -1))
                + int(audit.get("removed_count_final", -1))
                == 10
                and audit.get("open_collector_particle_accounting_passed") is True
                and audit.get("unique_xhigh_removal_verified") is True
                and audit.get("thermo_atom_conservation_passed") is True
                and audit.get("dangerous_neighbor_builds_passed") is True
                and int(audit.get("reappeared_after_removal_count", -1)) == 0
                and int(audit.get("never_observed_inserted_count", -1)) == 0
            )
            detail = {"gate": gate, "audit": audit}
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            detail = str(error)
    return {
        "name": "gas_swept_open_outlet_packed_bed_preflight_passed",
        "passed": passed,
        "detail": detail,
    }


def evaluate_benchmark_bed_mode_substitution(
    bed_mode: pd.DataFrame,
) -> tuple[bool, bool]:
    """Return reporting and frozen-for-dynamic substitution decisions."""
    required = {
        "reference_bed_mode",
        "candidate_bed_mode",
        "profile_rmse_normalized_by_reference_range",
        "profile_correlation",
    }
    valid = bool(
        len(bed_mode) == 1
        and required.issubset(bed_mode.columns)
        and bed_mode.iloc[0]["reference_bed_mode"] == "frozen"
        and bed_mode.iloc[0]["candidate_bed_mode"] == "dynamic"
        and np.isfinite(
            bed_mode.iloc[0][
                [
                    "profile_rmse_normalized_by_reference_range",
                    "profile_correlation",
                ]
            ].to_numpy(dtype=float)
        ).all()
    )
    bounded = bool(
        valid
        and float(
            bed_mode.iloc[0]["profile_rmse_normalized_by_reference_range"]
        )
        <= 0.10
        and float(bed_mode.iloc[0]["profile_correlation"]) >= 0.90
    )
    return valid, bounded


def benchmark_open_collector_audit(
    completed: pd.DataFrame, expected_rows: int = 3
) -> bool:
    """Return whether every benchmark crossing has an audited open-boundary bracket."""
    required = {
        "collector_mode",
        "counting_plane_m",
        "open_collector",
        "thermo_particle_accounting_mode",
        "unresolved_removed_without_crossing",
        "interpolated_crossing_count",
        "fallback_crossing_count",
        "crossing_fraction",
        "inserted_final",
    }
    if len(completed) != expected_rows or not required.issubset(completed.columns):
        return False
    crossing_count = np.rint(
        completed["crossing_fraction"].to_numpy(dtype=float)
        * completed["inserted_final"].to_numpy(dtype=float)
    ).astype(int)
    return bool(
        completed["collector_mode"].eq("open_lower_boundary").all()
        and np.allclose(completed["counting_plane_m"].to_numpy(dtype=float), 0.0)
        and completed["open_collector"].eq(True).all()
        and completed["thermo_particle_accounting_mode"]
        .eq("open_collector_monotone_removal")
        .all()
        and completed["unresolved_removed_without_crossing"].eq(0).all()
        and completed["fallback_crossing_count"].eq(0).all()
        and np.array_equal(
            completed["interpolated_crossing_count"].to_numpy(dtype=int),
            crossing_count,
        )
    )


def benchmark_reference_metric_semantics(completed: pd.DataFrame) -> bool:
    """Require unambiguous present/source/experiment radial-comparison fields."""
    present_to_source = {
        "published_calculation_rmse_normalized_by_experimental_range",
        "published_calculation_radial_total_variation_distance",
        "published_calculation_radial_wasserstein_distance_m",
    }
    source_to_experiment = {
        "published_calculation_vs_experiment_rmse_normalized_by_experimental_range",
        "published_calculation_vs_experiment_radial_total_variation_distance",
        "published_calculation_vs_experiment_radial_wasserstein_distance_m",
    }
    shape_fields = {
        "collected_mean_radius_mm",
        "experimental_mean_radius_mm",
        "published_calculation_mean_radius_mm",
    }
    required = present_to_source | source_to_experiment | shape_fields
    if completed.empty or not required.issubset(completed.columns):
        return False
    values = completed[sorted(required)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        return False
    for name in present_to_source | source_to_experiment:
        series = values[name].to_numpy(dtype=float)
        if np.any(series < 0.0):
            return False
        if "total_variation" in name and np.any(series > 1.0):
            return False
    for name in source_to_experiment | {
        "experimental_mean_radius_mm",
        "published_calculation_mean_radius_mm",
    }:
        if not np.allclose(
            values[name].to_numpy(dtype=float),
            float(values[name].iloc[0]),
            rtol=0.0,
            atol=1.0e-12,
        ):
            return False
    return bool((values[list(shape_fields)] >= 0.0).all().all())


PUBLISHED_BENCHMARK_REVIEWER_CHECK_NAMES = (
    "published_benchmark_all_case_feed_rates_matched",
    "published_benchmark_source_equation_normalization",
    "published_benchmark_radial_mass_balance",
    "published_benchmark_reference_metric_semantics_audited",
    "published_benchmark_particle_accounting",
    "published_benchmark_open_collector_audited",
    "published_benchmark_post_feed_window_complete",
    "published_benchmark_parameter_fidelity_passed",
    "published_benchmark_source_count_profile_agreement",
    "published_benchmark_validation_claim_supported",
    "published_benchmark_source_normalization_ambiguity_bounded",
    "published_benchmark_rolling_law_translation_resolved",
    "published_benchmark_source_count_feed_rate_matched",
    "published_benchmark_feed_rate_calibration_passed",
    "published_benchmark_selected_source_feed_rates_matched",
    "published_benchmark_dynamic_bed_sensitivity_reported",
    "published_benchmark_dynamic_bed_frozen_substitution_bounded",
    "published_benchmark_matched_bed_mode_comparison_reported",
    "published_benchmark_three_stable_beds",
    "published_benchmark_bed_source_geometry",
    "published_benchmark_bed_realization_comparability",
    "published_benchmark_open_collector_boundary_smoke_passed",
    "published_benchmark_terminal_state_recorded",
)

CORRECTED_KIKUCHI_REVIEWER_CHECK_NAMES = (
    "corrected_kikuchi_artifacts_hash_verified",
    "corrected_kikuchi_selected_run_complete",
    "corrected_kikuchi_equation_form_rolling_law_verified",
    "corrected_kikuchi_profile_stability_passed",
    "corrected_kikuchi_radial_shape_outcome_recorded",
    "corrected_kikuchi_source_observable_bounded",
    "corrected_kikuchi_no_profile_tuning",
    "corrected_kikuchi_particle_accounting",
    "corrected_kikuchi_feed_realization_matched",
    "corrected_kikuchi_post_feed_window_complete",
    "corrected_kikuchi_radial_mass_balance",
    "corrected_kikuchi_source_normalization_consistent",
    "corrected_kikuchi_reference_metric_semantics_audited",
    "corrected_kikuchi_open_collector_audited",
    "corrected_kikuchi_open_boundary_input_verified",
    "corrected_kikuchi_bed_integrity_recorded",
    "corrected_kikuchi_bed_treatment_sensitivity_reported",
    "corrected_kikuchi_bounded_comparison_scope_supported",
)


def missing_benchmark_checks(
    names: tuple[str, ...], detail: object
) -> list[dict[str, object]]:
    """Return named failed benchmark checks without changing their identities."""
    return [
        {"name": name, "passed": False, "detail": detail}
        for name in names
    ]


KIKUCHI_REGENERABLE_FIGURE_ARTIFACTS = {
    "published_dispersion_validation_figure.json",
    "published_dispersion_validation.pdf",
    "published_dispersion_validation.eps",
    "published_dispersion_validation.tiff",
    "published_dispersion_validation.png",
}


def verify_kikuchi_publication_figure(
    root: Path, selected_run: str
) -> tuple[bool, dict[str, object]]:
    """Verify a regenerated benchmark figure against immutable scientific inputs."""

    metadata_path = root / "published_dispersion_validation_figure.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        return False, {"metadata": str(metadata_path), "error": str(error)}

    input_hashes = metadata.get("input_sha256", {})
    output_hashes = metadata.get("output_sha256", {})
    input_results: dict[str, object] = {}
    inputs_verified = isinstance(input_hashes, dict) and len(input_hashes) >= 4
    if isinstance(input_hashes, dict):
        for recorded, expected in input_hashes.items():
            if isinstance(expected, dict):
                recorded_path = Path(str(expected.get("path", recorded)))
                expected_sha256 = str(expected.get("sha256", ""))
            else:
                recorded_path = Path(str(recorded))
                expected_sha256 = str(expected)
            candidates = (recorded_path, root / recorded_path.name)
            source = next((candidate for candidate in candidates if candidate.is_file()), None)
            actual = None if source is None else hashlib.sha256(source.read_bytes()).hexdigest()
            matched = source is not None and actual == expected_sha256
            inputs_verified = inputs_verified and matched
            input_results[str(recorded)] = {
                "resolved": None if source is None else str(source),
                "matched": matched,
                "expected_sha256": expected_sha256,
                "actual_sha256": actual,
            }

    required_outputs = {"pdf", "eps", "tiff", "png"}
    outputs_verified = (
        isinstance(output_hashes, dict)
        and required_outputs.issubset(output_hashes)
    )
    output_results: dict[str, object] = {}
    if isinstance(output_hashes, dict):
        for suffix in sorted(required_outputs):
            output = root / f"published_dispersion_validation.{suffix}"
            actual = hashlib.sha256(output.read_bytes()).hexdigest() if output.is_file() else None
            expected = output_hashes.get(suffix)
            expected_sha256 = (
                str(expected.get("sha256", ""))
                if isinstance(expected, dict)
                else str(expected)
            )
            matched = actual is not None and actual == expected_sha256
            outputs_verified = outputs_verified and matched
            output_results[suffix] = {
                "matched": matched,
                "expected_sha256": None if expected is None else expected_sha256,
                "actual_sha256": actual,
            }

    metadata_scope_verified = bool(
        metadata.get("status") == "complete_bounded_disagreement"
        and str(metadata.get("run_id", "")) == selected_run
        and metadata.get("profile_stability_passed") is True
        and metadata.get("experiment_shape_agreement_passed") is False
        and int(metadata.get("panel_count", 0)) == 4
    )
    passed = bool(inputs_verified and outputs_verified and metadata_scope_verified)
    return passed, {
        "metadata": str(metadata_path),
        "metadata_scope_verified": metadata_scope_verified,
        "inputs_verified": inputs_verified,
        "outputs_verified": outputs_verified,
        "inputs": input_results,
        "outputs": output_results,
    }


def check_corrected_kikuchi_benchmark(
    path: Path, frame: pd.DataFrame, route: dict[str, object]
) -> list[dict[str, object]]:
    """Check the bounded equation-form Kikuchi radial-profile comparison."""
    selected_run = str(route.get("selected_run_id", ""))
    selected = frame[
        frame["status"].eq("complete")
        & frame["run_id"].astype(str).eq(selected_run)
    ]
    one_selected = len(selected) == 1
    row = selected.iloc[0] if one_selected else None

    completion_candidates = (
        path.parent / "KIKUCHI_CORRECTED_EVIDENCE_COMPLETE.json",
        path.parent.parent / "KIKUCHI_CORRECTED_EVIDENCE_COMPLETE.json",
    )
    completion_path = next(
        (candidate for candidate in completion_candidates if candidate.is_file()),
        completion_candidates[0],
    )
    artifacts_verified = False
    completion_detail: object = str(completion_path)
    if completion_path.is_file():
        try:
            completion = json.loads(completion_path.read_text(encoding="utf-8"))
            hashes = completion.get("artifacts_sha256", {})
            completion_structure_valid = bool(
                completion.get("status") == "complete"
                and int(completion.get("artifact_count", -1)) == len(hashes)
                and len(hashes) >= 10
            )
            mismatched_artifacts = []
            for name, expected in hashes.items():
                artifact = path.parent / name
                if (
                    not artifact.is_file()
                    or hashlib.sha256(artifact.read_bytes()).hexdigest()
                    != str(expected)
                ):
                    mismatched_artifacts.append(str(name))
            immutable_mismatches = sorted(
                set(mismatched_artifacts).difference(
                    KIKUCHI_REGENERABLE_FIGURE_ARTIFACTS
                )
            )
            figure_provenance_verified = True
            figure_detail: dict[str, object] = {
                "status": "original_figure_artifacts_unchanged"
            }
            if mismatched_artifacts:
                figure_provenance_verified, figure_detail = (
                    verify_kikuchi_publication_figure(path.parent, selected_run)
                )
            artifacts_verified = bool(
                completion_structure_valid
                and not immutable_mismatches
                and figure_provenance_verified
            )
            completion_detail = {
                "completion": completion,
                "mismatched_artifacts": sorted(mismatched_artifacts),
                "immutable_mismatches": immutable_mismatches,
                "figure_provenance": figure_detail,
            }
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            completion_detail = str(error)

    normalization_path = path.parent / "kikuchi_profile_normalization_semantics.json"
    rolling_path = path.parent / "kikuchi_rolling_law_resolution.json"
    stability_path = path.parent / "kikuchi_profile_stability.json"
    try:
        normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
        rolling = json.loads(rolling_path.read_text(encoding="utf-8"))
        stability = json.loads(stability_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        normalization, rolling, stability = {}, {}, {}

    source_observable_bounded = bool(
        normalization.get("status") == "source_normalization_semantics_bounded"
        and normalization.get("terminal_collection_fraction_identifiable_from_source")
        is False
        and normalization.get("terminal_collection_fraction_reported") is False
        and route.get("source_terminal_collection_fraction_reported") is False
        and route.get("absolute_crossing_fraction_is_source_validation_target") is False
    )
    rolling_law_verified = bool(
        rolling.get("status") == "resolved"
        and rolling.get("single_contact_torque_verification_passed") is True
        and rolling.get("profile_based_parameter_tuning_used") is False
        and one_selected
        and str(row.get("rolling_model", "")).lower() == "kikuchi"
        and np.isclose(float(row.get("rolling_coefficient", float("nan"))), 0.1)
    )
    profile_stable = bool(
        stability.get("profile_stability_passed") is True
        and route.get("profile_stability_passed") is True
        and int(stability.get("crossing_event_count", 0))
        >= int(stability.get("minimum_crossing_events", 1))
    )
    shape_agreement = bool(
        profile_stable
        and stability.get("experiment_shape_agreement_passed") is True
        and route.get("experiment_shape_agreement_passed") is True
        and float(stability.get("experiment_shape_nrmse", float("inf"))) <= 0.20
        and float(stability.get("experiment_shape_correlation", float("-inf"))) >= 0.80
    )
    shape_threshold_outcome = bool(
        profile_stable
        and np.isfinite(float(stability.get("experiment_shape_nrmse", float("nan"))))
        and np.isfinite(float(stability.get("experiment_shape_correlation", float("nan"))))
        and float(stability["experiment_shape_nrmse"]) <= 0.20
        and float(stability["experiment_shape_correlation"]) >= 0.80
    )
    shape_outcome_recorded = bool(
        one_selected
        and "experiment_shape_agreement_passed" in stability
        and "experiment_shape_agreement_passed" in route
        and "experiment_shape_agreement_passed" in selected.columns
        and bool(stability["experiment_shape_agreement_passed"])
        == shape_threshold_outcome
        and bool(route["experiment_shape_agreement_passed"])
        == shape_threshold_outcome
        and bool(row["experiment_shape_agreement_passed"])
        == shape_threshold_outcome
        and (
            shape_threshold_outcome
            or (
                stability.get("recommended_next_action")
                == "stop_parameter_matrix_and_report_bounded_disagreement"
                and stability.get("recommended_next_action_reason")
                == "stable_profile_disagrees_with_experimental_shape"
                and stability.get("profile_based_parameter_tuning_allowed") is False
            )
        )
    )
    no_tuning = bool(
        route.get("profile_based_parameter_tuning_used") is False
        and stability.get("profile_based_parameter_tuning_allowed") is False
    )
    accounting = bool(
        one_selected
        and int(row["inserted_final"]) == int(row["fine_particles"])
        and bool(row.get("thermo_atom_conservation_passed", False))
        and not bool(row.get("solver_fatal_signature", True))
    )
    feed_matched = bool(
        one_selected
        and abs(float(row["realized_mass_rate_kg_s"]) - 0.015) / 0.015 <= 0.10
        and abs(float(row["realized_particle_rate_s"]) - float(row["requested_particle_rate_s"]))
        / float(row["requested_particle_rate_s"])
        <= 0.05
    )
    post_feed_complete = bool(
        one_selected
        and bool(row["feed_complete"])
        and bool(row["post_feed_window_complete"])
        and float(row["post_feed_observation_time_s"])
        >= float(row["required_post_feed_observation_time_s"])
    )
    radial_mass_balance = bool(
        one_selected
        and np.isclose(float(row["profile_mass_balance_error"]), 0.0, atol=1.0e-12)
        and np.isclose(
            float(row["profile_integrated_collection_fraction"]),
            float(row["profile_count_based_collection_fraction"]),
            atol=1.0e-12,
        )
    )
    normalization_consistent = bool(
        one_selected
        and int(row["profile_normalization_count"])
        == int(row["within_collection_radius_count"])
        and str(row["profile_normalization_basis"])
        == "particles_collected_within_reported_50mm_radius"
    )
    open_collector = bool(
        one_selected and benchmark_open_collector_audit(selected, expected_rows=1)
    )
    selected_input = path.parent / "selected_dynamic_in.dispersion"
    input_text = selected_input.read_text(encoding="utf-8") if selected_input.is_file() else ""
    open_boundary = bool(
        "boundary f f f" in input_text
        and ("open" in input_text.lower() or "outlet" in input_text.lower())
    )
    bed_integrity_path = path.parent / "kikuchi_bed_integrity.json"
    try:
        bed_integrity_result = json.loads(bed_integrity_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        bed_integrity_result = {}
    bed_integrity = bool(
        (path.parent / "kikuchi2015_bed_b401.data").is_file()
        and (path.parent / "selected_bed_in.generate_bed").is_file()
        and bed_integrity_result.get("status") == "passed"
        and bed_integrity_result.get("passed") is True
        and all(bool(value) for value in bed_integrity_result.get("checks", {}).values())
        and int(bed_integrity_result.get("final_particle_count", -1)) == 813
    )
    comparison_path = path.parent / "kikuchi_dynamic_frozen_profile_sensitivity.json"
    comparison: dict[str, object] = {}
    if comparison_path.is_file():
        try:
            comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            comparison = {}
    bed_sensitivity_reported = bool(
        route.get("bed_treatment_sensitivity_available") is False
        or comparison.get("status") == "complete"
    )

    common = {
        "selected_run_id": selected_run,
        "scope": "collection-conditional radial shape; not terminal recovery",
    }
    shape_detail = {
        **common,
        "profile_stability_passed": profile_stable,
        "predeclared_nrmse_limit": 0.20,
        "predeclared_correlation_minimum": 0.80,
        "observed_nrmse": stability.get("experiment_shape_nrmse"),
        "observed_correlation": stability.get("experiment_shape_correlation"),
        "experiment_shape_agreement_passed": shape_agreement,
        "interpretation": (
            "radial-shape agreement"
            if shape_agreement
            else "stable bounded disagreement; not external validation success"
        ),
    }
    bounded_scope_supported = bool(
        artifacts_verified
        and rolling_law_verified
        and profile_stable
        and shape_outcome_recorded
        and source_observable_bounded
        and no_tuning
        and accounting
        and feed_matched
        and post_feed_complete
        and radial_mass_balance
        and normalization_consistent
        and open_collector
        and open_boundary
        and bed_integrity
    )
    return [
        {"name": "published_benchmark_columns_present", "passed": True, "detail": "corrected-route columns present"},
        {"name": "corrected_kikuchi_artifacts_hash_verified", "passed": artifacts_verified, "detail": completion_detail},
        {"name": "corrected_kikuchi_selected_run_complete", "passed": one_selected, "detail": common},
        {"name": "corrected_kikuchi_equation_form_rolling_law_verified", "passed": rolling_law_verified, "detail": rolling},
        {"name": "corrected_kikuchi_profile_stability_passed", "passed": profile_stable, "detail": stability},
        {"name": "corrected_kikuchi_radial_shape_outcome_recorded", "passed": shape_outcome_recorded, "detail": shape_detail},
        {"name": "corrected_kikuchi_source_observable_bounded", "passed": source_observable_bounded, "detail": normalization},
        {"name": "corrected_kikuchi_no_profile_tuning", "passed": no_tuning, "detail": common},
        {"name": "corrected_kikuchi_particle_accounting", "passed": accounting, "detail": common},
        {"name": "corrected_kikuchi_feed_realization_matched", "passed": feed_matched, "detail": common},
        {"name": "corrected_kikuchi_post_feed_window_complete", "passed": post_feed_complete, "detail": common},
        {"name": "corrected_kikuchi_radial_mass_balance", "passed": radial_mass_balance, "detail": common},
        {"name": "corrected_kikuchi_source_normalization_consistent", "passed": normalization_consistent, "detail": common},
        {"name": "corrected_kikuchi_reference_metric_semantics_audited", "passed": bool(one_selected and benchmark_reference_metric_semantics(selected)), "detail": common},
        {"name": "corrected_kikuchi_open_collector_audited", "passed": open_collector, "detail": common},
        {"name": "corrected_kikuchi_open_boundary_input_verified", "passed": open_boundary, "detail": str(selected_input)},
        {"name": "corrected_kikuchi_bed_integrity_recorded", "passed": bed_integrity, "detail": bed_integrity_result or common},
        {"name": "corrected_kikuchi_bed_treatment_sensitivity_reported", "passed": bed_sensitivity_reported, "detail": comparison or common},
        {"name": "corrected_kikuchi_bounded_comparison_scope_supported", "passed": bounded_scope_supported, "detail": shape_detail},
    ]


def check_published_benchmark(path: Path) -> list[dict[str, object]]:
    """Require complete, untuned reporting of the independent cold-model benchmark."""
    if not path.exists():
        return pending_source_checks(
            path,
            "published_benchmark_results_exist",
            PUBLISHED_BENCHMARK_REVIEWER_CHECK_NAMES
            + CORRECTED_KIKUCHI_REVIEWER_CHECK_NAMES,
        )
    frame = pd.read_csv(path)
    required = {
        "status",
        "bed_seed",
        "fine_particles",
        "inserted_final",
        "insertion_final_count",
        "feed_complete",
        "required_post_feed_observation_time_s",
        "post_feed_window_complete",
        "profile_normalization_count",
        "profile_normalization_basis",
        "bed_mode",
        "restitution",
        "characteristic_velocity_m_s",
        "rmse",
        "mae",
        "rmse_normalized_by_experimental_range",
        "correlation",
        "crossing_fraction",
        "within_collection_radius_count",
        "outside_collection_radius_count",
        "profile_integrated_collection_fraction",
        "profile_count_based_collection_fraction",
        "profile_mass_balance_error",
        "requested_particle_rate_s",
        "realized_feed_duration_s",
        "realized_particle_rate_s",
        "realized_mass_rate_kg_s",
        "post_feed_observation_time_s",
        "radial_total_variation_distance",
        "radial_wasserstein_distance_m",
        "rmse_lower_bound_digitization",
        "rmse_upper_bound_digitization",
    }
    missing = required.difference(frame.columns)
    if missing:
        return [
            {
                "name": "published_benchmark_columns_present",
                "passed": False,
                "detail": sorted(missing),
            },
            *missing_benchmark_checks(
                PUBLISHED_BENCHMARK_REVIEWER_CHECK_NAMES
                + CORRECTED_KIKUCHI_REVIEWER_CHECK_NAMES,
                f"pending required benchmark columns: {sorted(missing)}",
            ),
        ]
    run_id_present = "run_id" in frame.columns
    if not run_id_present:
        frame = frame.copy()
        frame["run_id"] = ""
    corrected_route_path = path.parent / "kikuchi_corrected_route.json"
    if corrected_route_path.is_file():
        try:
            corrected_route = json.loads(corrected_route_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            corrected_route = {}
        if corrected_route.get("status") == "complete":
            return check_corrected_kikuchi_benchmark(path, frame, corrected_route)
    completed = frame[
        (frame["status"] == "complete")
        & frame["run_id"].astype(str).str.startswith("kikuchi2015_disp_")
        & ~frame["run_id"].astype(str).str.contains("monitoring", case=False)
    ]
    frozen_completed = completed[completed["bed_mode"] == "frozen"]
    dynamic_completed = completed[completed["bed_mode"] == "dynamic"]
    terminal_candidates = (
        path.parent / "terminal_collection_decision.json",
        path.parent.parent / "terminal_collection_decision.json",
    )
    terminal_path = next(
        (candidate for candidate in terminal_candidates if candidate.exists()),
        terminal_candidates[0],
    )
    terminal_record: dict[str, object] = {}
    if terminal_path.exists():
        try:
            terminal_record = json.loads(terminal_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            terminal_record = {}
    bounded_external_comparison = (
        terminal_record.get("status") == "terminal_cap_reached"
    )
    if bounded_external_comparison:
        completed = completed[
            (completed["bed_seed"] == 401)
            & (completed["fine_particles"] == 6000)
            & np.isclose(completed["restitution"], 0.5)
            & np.isclose(completed["characteristic_velocity_m_s"], 1.0)
            & completed["bed_mode"].isin(["frozen", "dynamic"])
        ]
        frozen_completed = completed[completed["bed_mode"] == "frozen"]
        dynamic_completed = completed[completed["bed_mode"] == "dynamic"]
    benchmark_audit_path = path.parent / "published_dispersion_validation_audit.json"
    source_bed_mode = "dynamic"
    benchmark_audit_for_route: dict[str, object] = {}
    if benchmark_audit_path.exists():
        try:
            benchmark_audit_for_route = json.loads(
                benchmark_audit_path.read_text(encoding="utf-8")
            )
            source_bed_mode = str(
                benchmark_audit_for_route.get("source_count_bed_mode", "dynamic")
            )
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            source_bed_mode = "invalid"
    declared_total = int(
        benchmark_audit_for_route.get("total_cases", len(completed))
    )
    legacy_reduced_dynamic = source_bed_mode == "dynamic" and declared_total == 3
    if bounded_external_comparison:
        source_bed_mode = "dynamic"
        declared_total = len(completed)
        expected_case_count = 2
        source_counts_required = {6000}
        matched_mode_count = 6000
        nominal_count = 6000
    elif source_bed_mode == "frozen":
        expected_case_count = 11
        source_counts_required = {6000, 12000, 60000}
        matched_mode_count = 6000
        nominal_count = 60000
    elif legacy_reduced_dynamic:
        expected_case_count = 3
        source_counts_required = {3000, 6000}
        matched_mode_count = 3000
        nominal_count = 6000
    elif source_bed_mode == "dynamic":
        expected_case_count = 13
        source_counts_required = {6000, 12000, 60000}
        matched_mode_count = 6000
        nominal_count = 60000
    else:
        expected_case_count = -1
        source_counts_required = set()
        matched_mode_count = -1
        nominal_count = -1
    selected_source = completed[
        (completed["bed_seed"] == 401)
        & np.isclose(completed["restitution"], 0.5)
        & np.isclose(completed["characteristic_velocity_m_s"], 1.0)
        & (completed["bed_mode"] == source_bed_mode)
    ]
    counterpart_mode = "dynamic" if source_bed_mode == "frozen" else "frozen"
    matched_counterpart = completed[
        (completed["bed_seed"] == 401)
        & (completed["fine_particles"] == matched_mode_count)
        & np.isclose(completed["restitution"], 0.5)
        & np.isclose(completed["characteristic_velocity_m_s"], 1.0)
        & (completed["bed_mode"] == counterpart_mode)
    ]
    selected_route_valid = bool(
        source_bed_mode in {"frozen", "dynamic"}
        and declared_total == expected_case_count
        and source_counts_required.issubset(
            set(selected_source["fine_particles"].astype(int))
        )
        and len(matched_counterpart) == 1
    )
    base_matrix_complete = bool(
        len(completed) == expected_case_count
        and selected_route_valid
    )
    finite_metrics = np.isfinite(
        completed[
            [
                "rmse",
                "mae",
                "correlation",
                "radial_total_variation_distance",
                "radial_wasserstein_distance_m",
                "rmse_lower_bound_digitization",
                "rmse_upper_bound_digitization",
            ]
        ].to_numpy(dtype=float)
    ).all()
    insertion_complete = bool(
        len(completed) == expected_case_count
        and (completed["inserted_final"] == completed["fine_particles"]).all()
    )
    feed_columns = {
        "realized_mass_rate_kg_s",
        "realized_particle_rate_s",
        "requested_particle_rate_s",
    }
    all_case_feed_rates_matched = False
    maximum_all_case_mass_rate_error = None
    maximum_all_case_requested_rate_loss = None
    if len(completed) == expected_case_count and feed_columns.issubset(completed.columns):
        realized_mass = completed["realized_mass_rate_kg_s"].to_numpy(dtype=float)
        realized_rate = completed["realized_particle_rate_s"].to_numpy(dtype=float)
        requested_rate = completed["requested_particle_rate_s"].to_numpy(dtype=float)
        mass_error = np.abs(realized_mass - 0.015) / 0.015
        request_loss = np.abs(realized_rate - requested_rate) / requested_rate
        finite = np.isfinite(realized_mass).all() and np.isfinite(realized_rate).all() and np.isfinite(requested_rate).all()
        positive_requested = bool((requested_rate > 0.0).all())
        maximum_all_case_mass_rate_error = float(np.max(mass_error))
        maximum_all_case_requested_rate_loss = float(np.max(request_loss))
        all_case_feed_rates_matched = bool(
            finite
            and positive_requested
            and (mass_error <= 0.10).all()
            and (request_loss <= 0.05).all()
        )
    source_normalization_columns = {
        "supplied_profile_normalization_count",
        "supplied_profile_normalization_basis",
        "source_profile_integrated_fraction",
    }
    source_normalization = bool(
        source_normalization_columns.issubset(completed.columns)
        and
        len(completed) == expected_case_count
        and (
            completed["profile_normalization_count"]
            == completed["within_collection_radius_count"]
        ).all()
        and (completed["insertion_final_count"] == completed["inserted_final"]).all()
        and (
            completed["profile_normalization_basis"]
            == "particles_collected_within_reported_50mm_radius"
        ).all()
        and (
            completed["supplied_profile_normalization_count"]
            == completed["inserted_final"]
        ).all()
        and (
            completed["supplied_profile_normalization_basis"]
            == "realized_inserted_particle_count"
        ).all()
        and np.allclose(
            completed["source_profile_integrated_fraction"].to_numpy(dtype=float),
            1.0,
            rtol=0.0,
            atol=1.0e-12,
        )
    )
    radial_mass_balance = bool(
        len(completed) == expected_case_count
        and np.isfinite(completed["profile_mass_balance_error"].to_numpy(dtype=float)).all()
        and np.allclose(
            completed["profile_integrated_collection_fraction"].to_numpy(dtype=float),
            completed["profile_count_based_collection_fraction"].to_numpy(dtype=float),
            rtol=0.0,
            atol=1.0e-12,
        )
        and np.allclose(
            completed["profile_mass_balance_error"].to_numpy(dtype=float),
            0.0,
            rtol=0.0,
            atol=1.0e-12,
        )
        and (
            completed["within_collection_radius_count"]
            + completed["outside_collection_radius_count"]
            == np.rint(
                completed["crossing_fraction"] * completed["inserted_final"]
            ).astype(int)
        ).all()
    )
    thermo_conservation = bool(
        "thermo_atom_conservation_passed" in completed.columns
        and len(completed) == expected_case_count
        and completed["thermo_atom_conservation_passed"].eq(True).all()
        and "solver_fatal_signature" in completed.columns
        and completed["solver_fatal_signature"].eq(False).all()
    )
    open_collector_audited = benchmark_open_collector_audit(completed)
    post_feed_window_complete = bool(
        len(completed) == expected_case_count
        and completed["feed_complete"].eq(True).all()
        and completed["post_feed_window_complete"].eq(True).all()
        and completed["required_post_feed_observation_time_s"].nunique() == 1
        and float(completed["required_post_feed_observation_time_s"].iloc[0]) >= 0.8
        and np.isfinite(completed["post_feed_observation_time_s"].to_numpy(dtype=float)).all()
        and (
            completed["post_feed_observation_time_s"]
            >= completed["required_post_feed_observation_time_s"]
        ).all()
    )
    reference_metric_semantics = benchmark_reference_metric_semantics(completed)
    checks = [
        {
            "name": "published_benchmark_run_ids_present",
            "passed": run_id_present,
            "detail": "run_id is required to exclude monitoring calculations",
        },
        {
            "name": "published_benchmark_selected_route_cases_complete",
            "passed": bool(
                selected_route_valid
                and base_matrix_complete
                and len(completed) == expected_case_count
            ),
            "detail": {
                "base_matrix_complete": base_matrix_complete,
                "selected_source_bed_mode": source_bed_mode,
                "completed_selected_route_cases": len(completed),
                "expected_selected_route_cases": expected_case_count,
            },
        },
        {"name": "published_benchmark_matched_bed_mode_case_complete", "passed": len(matched_counterpart) == 1, "detail": {"selected_mode": source_bed_mode, "counterpart_mode": counterpart_mode, "particle_count": matched_mode_count, "observed": len(matched_counterpart)}},
        {
            "name": "published_benchmark_source_count_series_complete",
            "passed": source_counts_required.issubset(set(selected_source["fine_particles"].astype(int))),
            "detail": {"source_mode": source_bed_mode, "required": sorted(source_counts_required), "observed": sorted(set(selected_source["fine_particles"].astype(int)))},
        },
        {"name": "published_benchmark_insertion_complete", "passed": insertion_complete, "detail": "inserted_final equals intended count"},
        {
            "name": "published_benchmark_all_case_feed_rates_matched",
            "passed": all_case_feed_rates_matched,
            "detail": {
                "case_count_required": expected_case_count,
                "experimental_mass_rate_kg_s": 0.015,
                "maximum_relative_mass_rate_error_observed": maximum_all_case_mass_rate_error,
                "maximum_relative_requested_rate_loss_observed": maximum_all_case_requested_rate_loss,
                "maximum_relative_mass_rate_error_allowed": 0.10,
                "maximum_relative_requested_rate_loss_allowed": 0.05,
            },
        },
        {
            "name": "published_benchmark_source_equation_normalization",
            "passed": source_normalization,
            "detail": (
                "The source comparison is normalized by particles collected within "
                "the reported 50 mm radius; a separate supplied-normalized profile "
                "retains absolute present-run particle accounting."
            ),
        },
        {
            "name": "published_benchmark_radial_mass_balance",
            "passed": radial_mass_balance,
            "detail": (
                "The supplied-normalized profile integrates to the within-radius "
                "crossing fraction; the source-comparison profile integrates to one, "
                "and outside-radius crossings are explicit."
            ),
        },
        {
            "name": "published_benchmark_reference_metric_semantics_audited",
            "passed": reference_metric_semantics,
            "detail": (
                "present-DEM-to-source-DEM and source-DEM-to-experiment metrics "
                "use separate finite columns; source-reference metrics and reference "
                "mean radii are invariant across benchmark cases"
            ),
        },
        {"name": "published_benchmark_metrics_finite", "passed": bool(finite_metrics), "detail": "RMSE, MAE, correlation, total variation, radial Wasserstein distance, digitization-error bounds, and the reported-90-mm-apparatus sensitivity are finite for every completed case"},
        {
            "name": "published_benchmark_particle_accounting",
            "passed": thermo_conservation,
            "detail": (
                f"all {expected_case_count} selected-route cases reconcile closed "
                "conservation or audited open-boundary removal and contain no fatal signature"
            ),
        },
        {
            "name": "published_benchmark_open_collector_audited",
            "passed": open_collector_audited,
            "detail": (
                "all cases use z=0 first passage, an open lower boundary, monotone "
                "removal accounting, zero removals without a crossing, and zero "
                "first-observation fallback events lacking a saved crossing bracket"
            ),
        },
        {
            "name": "published_benchmark_post_feed_window_complete",
            "passed": post_feed_window_complete,
            "detail": {
                "required_minimum_s": (
                    None if completed.empty else
                    float(completed["required_post_feed_observation_time_s"].iloc[0])
                ),
                "observed_minimum_s": (
                    None if completed.empty else
                    float(completed["post_feed_observation_time_s"].min())
                ),
                "basis": "final dump timestep minus the logged final insertion timestep",
            },
        },
    ]
    fidelity_path = path.parent / "published_benchmark_parameter_fidelity.json"
    fidelity_passed = False
    fidelity_detail: object = str(fidelity_path)
    if fidelity_path.exists():
        try:
            fidelity = json.loads(fidelity_path.read_text(encoding="utf-8"))
            rows = fidelity.get("rows", [])
            classifications = {
                str(row.get("classification")) for row in rows
                if isinstance(row, dict)
            }
            fidelity_passed = bool(
                fidelity.get("passed") is True
                and int(fidelity.get("exact_source_match_count", -1))
                == int(fidelity.get("exact_source_match_required", -2))
                and len(rows) >= 18
                and {
                    "source_reported_exact_match",
                    "declared_conservative_numerical_refinement",
                    "predeclared_sensitivity_not_source_match",
                }.issubset(classifications)
                and all(bool(row.get("passed")) for row in rows)
            )
            fidelity_detail = fidelity
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            fidelity_detail = str(error)
    checks.append(
        {
            "name": "published_benchmark_parameter_fidelity_passed",
            "passed": fidelity_passed,
            "detail": fidelity_detail,
        }
    )
    nominal = completed[
        (completed["bed_seed"] == 401)
        & (completed["fine_particles"] == nominal_count)
        & np.isclose(completed["restitution"], 0.5)
        & np.isclose(completed["characteristic_velocity_m_s"], 1.0)
        & (completed["bed_mode"] == source_bed_mode)
    ]
    nominal_pass = bool(
        len(nominal) == 1
        and float(nominal.iloc[0]["rmse_normalized_by_experimental_range"]) <= 0.20
        and float(nominal.iloc[0]["correlation"]) >= 0.80
    )
    checks.append(
        {
            "name": "published_benchmark_source_count_profile_agreement",
            "passed": nominal_pass,
            "detail": {
                "validation_claim_allowed": False,
                "interpretation": (
                    "Collection-normalized radial-profile agreement was evaluated; "
                    "absolute passage and retention are outside the source observable."
                ),
                "predeclared": {
                    "range_normalized_rmse_max": 0.20,
                    "correlation_min": 0.80,
                },
                "observed": None if len(nominal) != 1 else {
                    "crossing_fraction": float(nominal.iloc[0]["crossing_fraction"]),
                    "range_normalized_rmse": float(nominal.iloc[0]["rmse_normalized_by_experimental_range"]),
                    "correlation": float(nominal.iloc[0]["correlation"]),
                },
            },
        }
    )
    normalization_audit_path = path.parent / "kikuchi_profile_normalization_semantics.json"
    normalization_ambiguity_bounded = False
    normalization_detail: object = str(normalization_audit_path)
    if normalization_audit_path.exists():
        try:
            normalization_audit = json.loads(
                normalization_audit_path.read_text(encoding="utf-8")
            )
            normalization_ambiguity_bounded = bool(
                normalization_audit.get("status")
                == "source_normalization_semantics_bounded"
                and normalization_audit.get(
                    "terminal_collection_fraction_identifiable_from_source"
                )
                is False
                and normalization_audit.get(
                    "terminal_collection_fraction_reported"
                )
                is False
                and normalization_audit.get("post_feed_observation_time_reported")
                is False
            )
            normalization_detail = normalization_audit
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            normalization_detail = str(error)
    checks.append(
        {
            "name": "published_benchmark_source_normalization_ambiguity_bounded",
            "passed": normalization_ambiguity_bounded,
            "detail": normalization_detail,
        }
    )
    rolling_resolution_path = path.parent / "kikuchi_rolling_law_resolution.json"
    rolling_law_resolved = False
    rolling_detail: object = str(rolling_resolution_path)
    if rolling_resolution_path.exists():
        try:
            rolling = json.loads(rolling_resolution_path.read_text(encoding="utf-8"))
            rolling_law_resolved = bool(
                rolling.get("status") == "resolved"
                and rolling.get("single_contact_torque_verification_passed") is True
                and rolling.get("profile_based_parameter_tuning_used") is False
                and rolling.get("artifacts_sha256_verified_at_creation") is True
                and int(rolling.get("artifact_count", 0))
                == len(rolling.get("artifacts_sha256", {}))
                and int(rolling.get("artifact_count", 0)) >= 10
            )
            rolling_detail = rolling
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            rolling_detail = str(error)
    checks.append(
        {
            "name": "published_benchmark_rolling_law_translation_resolved",
            "passed": rolling_law_resolved,
            "detail": rolling_detail,
        }
    )
    checks.append(
        {
            "name": "published_benchmark_validation_claim_supported",
            "passed": external_validation_claim_supported(
                str(terminal_record.get("status", "")),
                nominal_pass,
                rolling_law_resolved,
                normalization_ambiguity_bounded,
            ),
            "detail": {
                "validation_claim_allowed": external_validation_claim_supported(
                    str(terminal_record.get("status", "")),
                    nominal_pass,
                    rolling_law_resolved,
                    normalization_ambiguity_bounded,
                ),
                "terminal_status": terminal_record.get("status"),
                "interpretation": (
                    "The declared endpoint, radial-profile agreement, and rolling-law conditions were satisfied."
                    if external_validation_claim_supported(
                        str(terminal_record.get("status", "")),
                        nominal_pass,
                        rolling_law_resolved,
                        normalization_ambiguity_bounded,
                    )
                    else (
                        "The comparison remains reportable, but the declared endpoint, "
                        "radial-profile agreement, or rolling-law equivalence condition "
                        "is not yet satisfied."
                    )
                ),
            },
        }
    )
    expected_terminal_run = (
        ""
        if len(nominal) != 1
        else str(nominal.iloc[0]["run_id"])
    )
    checks.append(
        check_benchmark_terminal_collection(terminal_path, expected_terminal_run)
    )
    boundary_candidates = (
        path.parent / "open_collector_boundary_metrics.json",
        path.parent.parent
        / "open_collector_boundary_smoke"
        / "open_collector_boundary_metrics.json",
    )
    boundary_path = next(
        (candidate for candidate in boundary_candidates if candidate.exists()),
        boundary_candidates[0],
    )
    checks.append(check_open_collector_boundary_smoke(boundary_path))
    nominal_realized_mass_rate = (
        float("nan") if len(nominal) != 1 else float(nominal.iloc[0]["realized_mass_rate_kg_s"])
    )
    nominal_feed_relative_error = (
        float("nan")
        if not np.isfinite(nominal_realized_mass_rate)
        else abs(nominal_realized_mass_rate - 0.015) / 0.015
    )
    nominal_requested_rate_loss = (
        float("nan")
        if len(nominal) != 1
        else abs(
            float(nominal.iloc[0]["realized_particle_rate_s"])
            - float(nominal.iloc[0]["requested_particle_rate_s"])
        )
        / float(nominal.iloc[0]["requested_particle_rate_s"])
    )
    checks.append(
        {
            "name": "published_benchmark_source_count_feed_rate_matched",
            "passed": bool(
                np.isfinite(nominal_feed_relative_error)
                and nominal_feed_relative_error <= 0.10
                and np.isfinite(nominal_requested_rate_loss)
                and nominal_requested_rate_loss <= 0.05
            ),
            "detail": {
                "experimental_mass_rate_kg_s": 0.015,
                "realized_mass_rate_kg_s": (
                    None if not np.isfinite(nominal_realized_mass_rate) else nominal_realized_mass_rate
                ),
                "relative_error": (
                    None if not np.isfinite(nominal_feed_relative_error) else nominal_feed_relative_error
                ),
                "predeclared_max_relative_error": 0.10,
                "relative_requested_rate_loss": (
                    None
                    if not np.isfinite(nominal_requested_rate_loss)
                    else nominal_requested_rate_loss
                ),
                "predeclared_max_relative_requested_rate_loss": 0.05,
            },
        }
    )
    calibration_candidates = [
        path.parent / "feed_rate_calibration_audit.json",
        path.parent.parent
        / "feed_rate_calibration"
        / "analysis_results"
        / "feed_rate_calibration_audit.json",
    ]
    calibration_path = next(
        (candidate for candidate in calibration_candidates if candidate.exists()),
        calibration_candidates[0],
    )
    calibration_passed = False
    calibration_detail: object = str(calibration_path)
    if calibration_path.exists():
        try:
            calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
            multiplier = calibration.get("recommended_rate_multiplier")
            height = calibration.get("recommended_feed_region_height_m")
            request_loss = calibration.get(
                "recommended_relative_requested_rate_loss"
            )
            calibration_passed = bool(
                calibration.get("passed") is True
                and multiplier is not None
                and np.isfinite(float(multiplier))
                and height is not None
                and np.isfinite(float(height))
                and request_loss is not None
                and np.isfinite(float(request_loss))
                and float(request_loss) <= 0.05
            )
            calibration_detail = calibration
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            calibration_detail = str(error)
    checks.append(
        {
            "name": "published_benchmark_feed_rate_calibration_passed",
            "passed": calibration_passed,
            "detail": calibration_detail,
        }
    )
    formal_feed_path = path.parent / "n3000_formal_feed_realization.json"
    formal_feed_passed = bool(not legacy_reduced_dynamic and all_case_feed_rates_matched)
    formal_feed_detail: object = {
        "basis": "all selected-route realized feed rates in the completed metrics",
        "selected_case_count": len(completed),
    }
    if legacy_reduced_dynamic and formal_feed_path.exists():
        try:
            formal_feed = json.loads(formal_feed_path.read_text(encoding="utf-8"))
            mass_error = formal_feed.get("relative_mass_rate_error")
            request_loss = formal_feed.get("relative_requested_rate_loss")
            formal_feed_passed = bool(
                formal_feed.get("status") == "passed"
                and formal_feed.get("passed") is True
                and formal_feed.get("insertion_complete") is True
                and int(formal_feed.get("observed_insertion_count", -1)) == 3000
                and formal_feed.get("fatal_signature") is False
                and mass_error is not None
                and np.isfinite(float(mass_error))
                and float(mass_error) <= 0.10
                and request_loss is not None
                and np.isfinite(float(request_loss))
                and float(request_loss) <= 0.05
            )
            formal_feed_detail = formal_feed
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            formal_feed_detail = str(error)
    checks.append(
        {
            "name": "published_benchmark_selected_source_feed_rates_matched",
            "passed": formal_feed_passed,
            "detail": formal_feed_detail,
        }
    )
    convergence_path = path.parent / "published_dispersion_sample_size_convergence.csv"
    if not convergence_path.exists():
        checks.append({"name": "published_benchmark_sample_convergence_exists", "passed": False, "detail": str(convergence_path)})
    else:
        convergence = pd.read_csv(convergence_path)
        required_reduced_counts = source_counts_required.difference({nominal_count})
        selected_convergence = convergence[
            convergence["fine_particles"].isin(required_reduced_counts)
        ]
        values = selected_convergence[
            "profile_rmse_normalized_by_reference_range"
        ].to_numpy(dtype=float)
        convergence_complete = bool(
            set(selected_convergence["fine_particles"].astype(int))
            == required_reduced_counts
            and np.isfinite(values).all()
        )
        checks.append(
            {
                "name": "published_benchmark_source_count_convergence_reported",
                "passed": bounded_external_comparison or convergence_complete,
                "detail": {
                    "convergence_claim_allowed": not bounded_external_comparison,
                    "interpretation": (
                        "Not claimed for the bounded finite-window comparison."
                        if bounded_external_comparison
                        else "Reduced source counts were compared with the nominal source count."
                    ),
                    "reference_particle_count": nominal_count,
                    "required_reduced_counts": sorted(required_reduced_counts),
                    "observed_reduced_counts": sorted(
                        set(selected_convergence["fine_particles"].astype(int))
                    ),
                    "range_normalized_rmse": values.tolist(),
                },
            }
        )
    bed_mode_path = path.parent / "published_dispersion_bed_mode_sensitivity.csv"
    bed_mode_valid = False
    bed_mode_substitution_bounded = False
    bed_mode_detail: object = str(bed_mode_path)
    if bed_mode_path.exists():
        bed_mode = pd.read_csv(bed_mode_path)
        bed_mode_valid, bed_mode_substitution_bounded = (
            evaluate_benchmark_bed_mode_substitution(bed_mode)
        )
        bed_mode_detail = bed_mode.iloc[0].to_dict() if len(bed_mode) == 1 else f"{len(bed_mode)}/1 rows"
    checks.append(
        {
            "name": "published_benchmark_dynamic_bed_sensitivity_reported",
            "passed": bed_mode_valid,
            "detail": bed_mode_detail,
        }
    )
    checks.append(
        {
            "name": "published_benchmark_dynamic_bed_frozen_substitution_bounded",
            "passed": bed_mode_valid
            and (bounded_external_comparison or bed_mode_substitution_bounded),
            "detail": {
                "comparison": bed_mode_detail,
                "predeclared_limits": {
                    "profile_rmse_normalized_by_reference_range_max": 0.10,
                    "profile_correlation_min": 0.90,
                },
                "interpretation": (
                    "No frozen-for-dynamic substitution is claimed in the bounded "
                    "finite-window comparison."
                    if bounded_external_comparison
                    else (
                        "The frozen-bed benchmark can represent the matched dynamic-bed "
                        "case only when both predeclared profile-difference limits are met."
                    )
                ),
            },
        }
    )
    checks.append(
        {
            "name": "published_benchmark_matched_bed_mode_comparison_reported",
            "passed": bed_mode_valid,
            "detail": {
                "comparison": bed_mode_detail,
                "selected_source_bed_mode": source_bed_mode,
                "matched_particle_count": matched_mode_count,
                "interpretation": (
                    f"The {source_bed_mode} source-count profile is primary; the matched "
                    f"{counterpart_mode} profile quantifies bed-treatment sensitivity "
                    "without replacing the selected source-count comparison."
                ),
            },
        }
    )
    bed_path = path.parent / "published_benchmark_bed_structure.csv"
    if not bed_path.exists():
        checks.append({"name": "published_benchmark_bed_audit_exists", "passed": False, "detail": str(bed_path)})
        checks.extend(
            missing_benchmark_checks(
                (
                    "published_benchmark_three_stable_beds",
                    "published_benchmark_bed_source_geometry",
                    "published_benchmark_bed_realization_comparability",
                ),
                f"pending benchmark bed structure: {bed_path}",
            )
        )
        return checks
    beds = pd.read_csv(bed_path)
    required_bed = {
        "status",
        "particle_count",
        "bed_height_m",
        "bulk_packing_fraction",
        "rms_speed_m_s",
        "late_height_relative_range",
    }
    missing_bed = required_bed.difference(beds.columns)
    if missing_bed:
        checks.append({"name": "published_benchmark_bed_columns_present", "passed": False, "detail": sorted(missing_bed)})
        checks.extend(
            missing_benchmark_checks(
                (
                    "published_benchmark_three_stable_beds",
                    "published_benchmark_bed_source_geometry",
                    "published_benchmark_bed_realization_comparability",
                ),
                f"pending required bed columns: {sorted(missing_bed)}",
            )
        )
        return checks
    stable = beds[
        (beds["status"] == "complete")
        & (beds["particle_count"] == 813)
        & (beds["rms_speed_m_s"] < 1.0e-3)
        & (beds["late_height_relative_range"] < 1.0e-3)
    ]
    checks.append(
        {
            "name": "published_benchmark_three_stable_beds",
            "passed": len(stable) == 3,
            "detail": f"{len(stable)}/3 with 813 particles, RMS speed < 1e-3 m/s, and late height range < 0.1%",
        }
    )
    source_geometry = beds[
        beds["bed_height_m"].between(0.08, 0.12)
        & beds["bulk_packing_fraction"].between(0.50, 0.66)
    ]
    height_mean = float(beds["bed_height_m"].mean())
    packing_mean = float(beds["bulk_packing_fraction"].mean())
    height_relative_range = (
        float(beds["bed_height_m"].max() - beds["bed_height_m"].min()) / height_mean
        if height_mean > 0.0
        else float("nan")
    )
    packing_relative_range = (
        float(
            beds["bulk_packing_fraction"].max()
            - beds["bulk_packing_fraction"].min()
        )
        / packing_mean
        if packing_mean > 0.0
        else float("nan")
    )
    checks.extend(
        [
            {
                "name": "published_benchmark_bed_source_geometry",
                "passed": len(source_geometry) == 3,
                "detail": "3/3 beds require height 0.08-0.12 m and packing fraction 0.50-0.66",
            },
            {
                "name": "published_benchmark_bed_realization_comparability",
                "passed": bool(
                    np.isfinite(height_relative_range)
                    and np.isfinite(packing_relative_range)
                    and height_relative_range <= 0.02
                    and packing_relative_range <= 0.02
                ),
                "detail": {
                    "height_relative_range": height_relative_range,
                    "packing_fraction_relative_range": packing_relative_range,
                    "predeclared_max": 0.02,
                },
            },
        ]
    )
    return checks


def check_sensitivity_runtime(path: Path, prefix: str, require_frozen: bool) -> dict[str, object]:
    """Require a three-case conservation and timestep audit beside paired results."""
    audit_path = path.parent / "sensitivity_runtime_audit.csv"
    if not audit_path.exists():
        return {"name": f"{prefix}_runtime_audit_passed", "passed": False, "detail": str(audit_path)}
    frame = pd.read_csv(audit_path)
    required = {
        "passed", "all_sampled_atom_conservation", "post_insertion_atom_conservation",
        "runtime_timestep_safety", "maximum_rayleigh_fraction", "maximum_hertz_fraction",
        "fatal_signature", "frozen_bed_immutable",
        "dangerous_neighbor_builds_audited", "dangerous_neighbor_builds_total",
        "dangerous_neighbor_builds_passed",
    }
    missing = required.difference(frame.columns)
    valid = False
    if not missing and len(frame) == 3:
        frozen_ok = (
            frame["frozen_bed_immutable"].astype(str).str.lower().eq("true").all()
            if require_frozen else True
        )
        valid = bool(
            frame["passed"].astype(str).str.lower().eq("true").all()
            and frame["all_sampled_atom_conservation"].astype(str).str.lower().eq("true").all()
            and frame["post_insertion_atom_conservation"].astype(str).str.lower().eq("true").all()
            and frame["runtime_timestep_safety"].astype(str).str.lower().eq("true").all()
            and frame["fatal_signature"].astype(str).str.lower().eq("false").all()
            and frame["dangerous_neighbor_builds_audited"].astype(str).str.lower().eq("true").all()
            and frame["dangerous_neighbor_builds_passed"].astype(str).str.lower().eq("true").all()
            and pd.to_numeric(frame["dangerous_neighbor_builds_total"], errors="coerce").eq(0).all()
            and (frame["maximum_rayleigh_fraction"] <= 0.1).all()
            and (frame["maximum_hertz_fraction"] <= 0.1).all()
            and frozen_ok
        )
    return {
        "name": f"{prefix}_runtime_audit_passed",
        "passed": valid,
        "detail": {
            "rows": len(frame), "missing_columns": sorted(missing),
            "frozen_bed_required": require_frozen,
        },
    }


def check_model_form_route(
    path: Path, decision_paths: dict[str, Path]
) -> list[dict[str, object]]:
    """Require a consistent model route and any activated full-matrix result."""
    names = (
        "model_form_route_selected",
        "model_form_route_source_hashes_match",
        "model_form_required_matrix_complete",
    )
    if not path.is_file():
        return missing_benchmark_checks(names, f"pending model-form route: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        decisions = data.get("decisions", {})
        replacements = data.get("required_replacements", [])
        route = str(data.get("route", ""))
        valid_routes = {
            "retain_axial_stokes_frozen_baseline",
            "use_finite_re_matrix",
            "use_full_vector_matrix",
            "use_dynamic_bed_matrix",
            "combined_model_form_matrix_required",
        }
        decision_rules = {
            "finite_re": (
                "retain_axial_stokes_baseline",
                "activate_finite_re_matrix",
                "finite_re_drag",
            ),
            "full_vector": (
                "retain_axial_baseline",
                "activate_full_vector_matrix",
                "full_vector_drag",
            ),
            "dynamic_bed": (
                "retain_frozen_bed",
                "activate_dynamic_bed_matrix",
                "dynamic_bed",
            ),
        }
        decisions_valid = bool(
            isinstance(decisions, dict)
            and set(decisions) == set(decision_rules)
            and all(
                decisions[branch] in {rule[0], rule[1]}
                for branch, rule in decision_rules.items()
            )
        )
        expected_replacements = (
            [
                rule[2]
                for branch, rule in decision_rules.items()
                if decisions.get(branch) == rule[1]
            ]
            if decisions_valid
            else []
        )
        if not expected_replacements:
            expected_route = "retain_axial_stokes_frozen_baseline"
        elif len(expected_replacements) > 1:
            expected_route = "combined_model_form_matrix_required"
        else:
            expected_route = {
                "finite_re_drag": "use_finite_re_matrix",
                "full_vector_drag": "use_full_vector_matrix",
                "dynamic_bed": "use_dynamic_bed_matrix",
            }[expected_replacements[0]]
        route_selected = bool(
            data.get("status") == "selected"
            and route in valid_routes
            and decisions_valid
            and isinstance(replacements, list)
            and replacements == expected_replacements
            and route == expected_route
            and int(data.get("replacement_count", -1)) == len(replacements)
            and data.get("automatic_solver_launch_authorized") is False
            and bool(data.get("combined_matrix_required")) == (len(replacements) > 1)
            and (
                (not replacements and route == "retain_axial_stokes_frozen_baseline")
                or (len(replacements) == 1 and route.startswith("use_"))
                or (len(replacements) > 1 and route == "combined_model_form_matrix_required")
            )
        )
        recorded_sources = data.get("sources", {})
        source_detail: dict[str, object] = {}
        source_hashes_match = bool(
            isinstance(recorded_sources, dict)
            and set(recorded_sources) == set(decision_paths)
        )
        for branch, decision_path in decision_paths.items():
            recorded = (
                recorded_sources.get(branch, {})
                if isinstance(recorded_sources, dict)
                else {}
            )
            observed = (
                hashlib.sha256(decision_path.read_bytes()).hexdigest()
                if decision_path.is_file()
                else None
            )
            expected = str(recorded.get("sha256", "")) if isinstance(recorded, dict) else ""
            matched = observed is not None and observed == expected
            source_hashes_match = source_hashes_match and matched
            source_detail[branch] = {
                "path": str(decision_path),
                "recorded_sha256": expected,
                "observed_sha256": observed,
                "matched": matched,
            }

        completion_path = path.parent / "formal_model_replacement_complete.json"
        if not replacements:
            replacement_complete = route_selected
            completion_detail: object = (
                "all three paired bounds passed; no replacement matrix required"
            )
        elif not completion_path.is_file():
            replacement_complete = False
            completion_detail = str(completion_path)
        else:
            completion = json.loads(completion_path.read_text(encoding="utf-8"))
            replacement_complete = bool(
                completion.get("status") == "formal_model_replacement_complete"
                and completion.get("route") == route
                and int(completion.get("case_count", -1)) == 35
                and completion.get("all_case_results_complete") is True
                and completion.get("selected_model_analysis_complete") is True
            )
            completion_detail = completion
        return [
            {
                "name": "model_form_route_selected",
                "passed": route_selected,
                "detail": {
                    "route": route,
                    "expected_route": expected_route,
                    "required_replacements": replacements,
                    "expected_replacements": expected_replacements,
                },
            },
            {
                "name": "model_form_route_source_hashes_match",
                "passed": source_hashes_match,
                "detail": source_detail,
            },
            {
                "name": "model_form_required_matrix_complete",
                "passed": replacement_complete,
                "detail": completion_detail,
            },
        ]
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        return missing_benchmark_checks(names, str(error))


def check_paired_sensitivity_samples(
    frame: pd.DataFrame,
    pairs: tuple[tuple[str, str, str], ...],
    horizon_columns: tuple[str, ...],
) -> tuple[bool, dict[str, object]]:
    """Verify complete paired populations, event arithmetic, and common horizon."""
    required = set(horizon_columns)
    for count_column, event_column, fraction_column in pairs:
        required.update((count_column, event_column, fraction_column))
    missing = sorted(required.difference(frame.columns))
    if missing or len(frame) != 3:
        return False, {"missing_columns": missing, "rows": len(frame)}
    horizons = frame[list(horizon_columns)].apply(pd.to_numeric, errors="coerce")
    complete = bool(np.isclose(horizons.to_numpy(dtype=float), 0.04).all())
    pair_detail: dict[str, object] = {}
    for count_column, event_column, fraction_column in pairs:
        counts = pd.to_numeric(frame[count_column], errors="coerce")
        events = pd.to_numeric(frame[event_column], errors="coerce")
        fractions = pd.to_numeric(frame[fraction_column], errors="coerce")
        pair_ok = bool(
            counts.eq(3000).all()
            and events.notna().all()
            and (events >= 0).all()
            and (events <= counts).all()
            and fractions.notna().all()
            and np.isclose(
                fractions.to_numpy(dtype=float),
                (events / counts).to_numpy(dtype=float),
                atol=1.0e-12,
                rtol=0.0,
            ).all()
        )
        complete = complete and pair_ok
        pair_detail[count_column] = {
            "counts": sorted(counts.dropna().astype(int).unique().tolist()),
            "event_range": [
                int(events.min()) if events.notna().any() else None,
                int(events.max()) if events.notna().any() else None,
            ],
        }
    return complete, {
        "comparison_horizon_s": sorted(
            np.unique(horizons.to_numpy(dtype=float)).tolist()
        ),
        "paired_populations": pair_detail,
    }


def check_rmst_interval_arithmetic(
    frame: pd.DataFrame,
    reference_lower: str,
    reference_upper: str,
    comparison_lower: str,
    comparison_upper: str,
) -> bool:
    """Recompute paired RMST endpoint changes and the conservative magnitude."""
    reference_lower_values = pd.to_numeric(frame[reference_lower], errors="coerce")
    reference_upper_values = pd.to_numeric(frame[reference_upper], errors="coerce")
    comparison_lower_values = pd.to_numeric(frame[comparison_lower], errors="coerce")
    comparison_upper_values = pd.to_numeric(frame[comparison_upper], errors="coerce")
    numeric = np.column_stack(
        (
            reference_lower_values,
            reference_upper_values,
            comparison_lower_values,
            comparison_upper_values,
        )
    )
    if not np.isfinite(numeric).all() or np.any(numeric <= 0.0):
        return False
    calculated_lower = (
        comparison_lower_values - reference_lower_values
    ) / reference_lower_values
    calculated_upper = (
        comparison_upper_values - reference_upper_values
    ) / reference_upper_values
    stored_lower = pd.to_numeric(
        frame["relative_rmst_change_lower_endpoint"], errors="coerce"
    )
    stored_upper = pd.to_numeric(
        frame["relative_rmst_change_upper_endpoint"], errors="coerce"
    )
    stored_worst = pd.to_numeric(
        frame["max_abs_relative_rmst_change"], errors="coerce"
    )
    calculated_worst = pd.concat(
        (calculated_lower.abs(), calculated_upper.abs()), axis=1
    ).max(axis=1)
    return bool(
        (reference_lower_values <= reference_upper_values).all()
        and (comparison_lower_values <= comparison_upper_values).all()
        and np.isclose(stored_lower, calculated_lower, atol=1.0e-12, rtol=0.0).all()
        and np.isclose(stored_upper, calculated_upper, atol=1.0e-12, rtol=0.0).all()
        and np.isclose(stored_worst, calculated_worst, atol=1.0e-12, rtol=0.0).all()
    )


def check_exact_particle_id_pairing(
    frame: pd.DataFrame, branch: str
) -> dict[str, object]:
    """Check that a paired result explicitly proves identical particle IDs."""
    columns = {
        "particle_id_sets_identical",
        "reference_particle_id_sha256",
        "alternative_particle_id_sha256",
    }
    missing = columns.difference(frame.columns)
    if missing:
        return {
            "name": f"{branch}_particle_id_sets_identical",
            "passed": False,
            "detail": {"missing_columns": sorted(missing)},
        }
    flags = frame["particle_id_sets_identical"].astype(str).str.strip().str.lower()
    reference = frame["reference_particle_id_sha256"].astype(str).str.lower()
    alternative = frame["alternative_particle_id_sha256"].astype(str).str.lower()
    hexadecimal = set("0123456789abcdef")
    valid_hashes = reference.map(
        lambda value: len(value) == 64 and set(value).issubset(hexadecimal)
    ) & alternative.map(
        lambda value: len(value) == 64 and set(value).issubset(hexadecimal)
    )
    passed = bool(
        len(frame) == 3
        and flags.eq("true").all()
        and valid_hashes.all()
        and reference.eq(alternative).all()
    )
    return {
        "name": f"{branch}_particle_id_sets_identical",
        "passed": passed,
        "detail": {
            "case_count": len(frame),
            "all_flags_true": bool(flags.eq("true").all()),
            "all_hashes_valid": bool(valid_hashes.all()),
            "reference_candidate_hashes_equal": bool(reference.eq(alternative).all()),
        },
    }


def check_finite_re_sensitivity(path: Path) -> list[dict[str, object]]:
    """Require all three predeclared common-window drag-law comparisons."""
    if not path.exists():
        return pending_source_checks(
            path,
            "finite_re_sensitivity_exists",
            ("finite_re_stokes_bias_bounded", "finite_re_particle_id_sets_identical"),
        ) + [check_sensitivity_runtime(path, "finite_re", True)]
    frame = pd.read_csv(path)
    required = {
        "df_over_dp",
        "gas_velocity_m_s",
        "predeclared_role",
        "delta_event_fraction",
        "relative_rmst_change",
        "comparison_horizon_s_Stokes",
        "comparison_horizon_s_Schiller-Naumann",
        "particle_count_Stokes",
        "particle_count_Schiller-Naumann",
        "crossing_events_Stokes",
        "crossing_events_Schiller-Naumann",
        "rmst_lower_s_Stokes",
        "rmst_upper_s_Stokes",
        "rmst_lower_s_Schiller-Naumann",
        "rmst_upper_s_Schiller-Naumann",
        "relative_rmst_change_lower_endpoint",
        "relative_rmst_change_upper_endpoint",
        "max_abs_relative_rmst_change",
    }
    missing = required.difference(frame.columns)
    if missing:
        return [{"name": "finite_re_sensitivity_columns_present", "passed": False, "detail": sorted(missing)}]
    finite = np.isfinite(
        frame[
            [
                "delta_event_fraction",
                "relative_rmst_change",
                "relative_rmst_change_lower_endpoint",
                "relative_rmst_change_upper_endpoint",
                "max_abs_relative_rmst_change",
            ]
        ].to_numpy(dtype=float)
    ).all()
    interval_valid = check_rmst_interval_arithmetic(
        frame,
        "rmst_lower_s_Stokes",
        "rmst_upper_s_Stokes",
        "rmst_lower_s_Schiller-Naumann",
        "rmst_upper_s_Schiller-Naumann",
    )
    sample_complete, sample_detail = check_paired_sensitivity_samples(
        frame,
        (
            ("particle_count_Stokes", "crossing_events_Stokes", "event_fraction_Stokes"),
            (
                "particle_count_Schiller-Naumann",
                "crossing_events_Schiller-Naumann",
                "event_fraction_Schiller-Naumann",
            ),
        ),
        (
            "comparison_horizon_s_Stokes",
            "comparison_horizon_s_Schiller-Naumann",
        ),
    )
    identity_check = check_exact_particle_id_pairing(frame, "finite_re")
    bounded = bool(
        len(frame) == 3
        and finite
        and (frame["delta_event_fraction"].abs() <= 0.05).all()
        and interval_valid
        and identity_check["passed"]
        and (frame["max_abs_relative_rmst_change"] <= 0.15).all()
    )
    return [
        {"name": "finite_re_three_predeclared_cases", "passed": len(frame) == 3 and frame["predeclared_role"].nunique() == 3, "detail": f"{len(frame)}/3"},
        {
            "name": "finite_re_paired_samples_complete",
            "passed": sample_complete,
            "detail": sample_detail,
        },
        identity_check,
        {"name": "finite_re_paired_metrics_finite", "passed": bool(finite), "detail": "matched 0.04 s BTC and RMST differences"},
        {
            "name": "finite_re_rmst_interval_bounds_valid",
            "passed": interval_valid,
            "detail": "lower <= upper RMST and stored worst-case relative change closes",
        },
        {
            "name": "finite_re_stokes_bias_bounded",
            "passed": bounded,
            "detail": {
                "predeclared": {"max_abs_delta_btc": 0.05, "max_abs_relative_rmst_change": 0.15},
                "observed_max_abs_delta_btc": float(frame["delta_event_fraction"].abs().max()) if len(frame) else None,
                "observed_max_abs_relative_rmst_change": float(frame["max_abs_relative_rmst_change"].max()) if len(frame) else None,
            },
        },
        check_sensitivity_runtime(path, "finite_re", True),
    ]


def check_vector_stokes_sensitivity(path: Path) -> list[dict[str, object]]:
    """Require three paired axial-only versus full-vector Stokes comparisons."""
    if not path.exists():
        return pending_source_checks(
            path,
            "vector_stokes_sensitivity_exists",
            (
                "vector_stokes_axial_component_bias_bounded",
                "vector_stokes_particle_id_sets_identical",
            ),
        ) + [check_sensitivity_runtime(path, "vector_stokes", True)]
    frame = pd.read_csv(path)
    required = {
        "df_over_dp",
        "gas_velocity_m_s",
        "predeclared_role",
        "delta_event_fraction",
        "relative_rmst_change",
        "comparison_horizon_s_Axial component",
        "comparison_horizon_s_Full vector",
        "particle_count_Axial component",
        "particle_count_Full vector",
        "crossing_events_Axial component",
        "crossing_events_Full vector",
        "rmst_lower_s_Axial component",
        "rmst_upper_s_Axial component",
        "rmst_lower_s_Full vector",
        "rmst_upper_s_Full vector",
        "relative_rmst_change_lower_endpoint",
        "relative_rmst_change_upper_endpoint",
        "max_abs_relative_rmst_change",
    }
    missing = required.difference(frame.columns)
    if missing:
        return [{"name": "vector_stokes_sensitivity_columns_present", "passed": False, "detail": sorted(missing)}]
    finite = np.isfinite(
        frame[
            [
                "delta_event_fraction",
                "relative_rmst_change",
                "relative_rmst_change_lower_endpoint",
                "relative_rmst_change_upper_endpoint",
                "max_abs_relative_rmst_change",
            ]
        ].to_numpy(dtype=float)
    ).all()
    interval_valid = check_rmst_interval_arithmetic(
        frame,
        "rmst_lower_s_Axial component",
        "rmst_upper_s_Axial component",
        "rmst_lower_s_Full vector",
        "rmst_upper_s_Full vector",
    )
    sample_complete, sample_detail = check_paired_sensitivity_samples(
        frame,
        (
            (
                "particle_count_Axial component",
                "crossing_events_Axial component",
                "event_fraction_Axial component",
            ),
            (
                "particle_count_Full vector",
                "crossing_events_Full vector",
                "event_fraction_Full vector",
            ),
        ),
        (
            "comparison_horizon_s_Axial component",
            "comparison_horizon_s_Full vector",
        ),
    )
    identity_check = check_exact_particle_id_pairing(frame, "vector_stokes")
    bounded = bool(
        len(frame) == 3
        and finite
        and (frame["delta_event_fraction"].abs() <= 0.05).all()
        and interval_valid
        and identity_check["passed"]
        and (frame["max_abs_relative_rmst_change"] <= 0.15).all()
    )
    return [
        {
            "name": "vector_stokes_three_predeclared_cases",
            "passed": len(frame) == 3 and frame["predeclared_role"].nunique() == 3,
            "detail": f"{len(frame)}/3",
        },
        identity_check,
        {
            "name": "vector_stokes_paired_metrics_finite",
            "passed": bool(finite),
            "detail": "matched 0.04 s BTC and RMST differences",
        },
        {
            "name": "vector_stokes_paired_samples_complete",
            "passed": sample_complete,
            "detail": sample_detail,
        },
        {
            "name": "vector_stokes_rmst_interval_bounds_valid",
            "passed": interval_valid,
            "detail": "lower <= upper RMST and stored worst-case relative change closes",
        },
        {
            "name": "vector_stokes_axial_component_bias_bounded",
            "passed": bounded,
            "detail": {
                "predeclared": {
                    "max_abs_delta_btc": 0.05,
                    "max_abs_relative_rmst_change": 0.15,
                },
                "observed_max_abs_delta_btc": (
                    float(frame["delta_event_fraction"].abs().max()) if len(frame) else None
                ),
                "observed_max_abs_relative_rmst_change": (
                    float(frame["max_abs_relative_rmst_change"].max()) if len(frame) else None
                ),
            },
        },
        check_sensitivity_runtime(path, "vector_stokes", True),
    ]


def check_dynamic_bed_sensitivity(path: Path) -> list[dict[str, object]]:
    """Require three paired frozen-versus-dynamic transport comparisons."""
    if not path.exists():
        return pending_source_checks(
            path,
            "dynamic_bed_sensitivity_exists",
            (
                "dynamic_bed_motion_audited",
                "dynamic_bed_frozen_bias_bounded",
                "dynamic_bed_particle_id_sets_identical",
            ),
        ) + [check_sensitivity_runtime(path, "dynamic_bed", False)]
    frame = pd.read_csv(path)
    required = {
        "df_over_dp", "gas_velocity_m_s", "predeclared_role",
        "delta_event_fraction", "relative_rmst_change",
        "comparison_horizon_s",
        "particle_count_frozen", "particle_count_dynamic",
        "crossing_events_frozen", "crossing_events_dynamic",
        "rmst_lower_s_frozen", "rmst_upper_s_frozen",
        "rmst_lower_s_dynamic", "rmst_upper_s_dynamic",
        "relative_rmst_change_lower_endpoint",
        "relative_rmst_change_upper_endpoint",
        "max_abs_relative_rmst_change",
    }
    missing = required.difference(frame.columns)
    if missing:
        return [{"name": "dynamic_bed_sensitivity_columns_present", "passed": False, "detail": sorted(missing)}]
    finite = np.isfinite(
        frame[
            [
                "delta_event_fraction",
                "relative_rmst_change",
                "relative_rmst_change_lower_endpoint",
                "relative_rmst_change_upper_endpoint",
                "max_abs_relative_rmst_change",
            ]
        ].to_numpy(dtype=float)
    ).all()
    interval_valid = check_rmst_interval_arithmetic(
        frame,
        "rmst_lower_s_frozen",
        "rmst_upper_s_frozen",
        "rmst_lower_s_dynamic",
        "rmst_upper_s_dynamic",
    )
    sample_complete, sample_detail = check_paired_sensitivity_samples(
        frame,
        (
            ("particle_count_frozen", "crossing_events_frozen", "event_fraction_frozen"),
            ("particle_count_dynamic", "crossing_events_dynamic", "event_fraction_dynamic"),
        ),
        ("comparison_horizon_s",),
    )
    identity_check = check_exact_particle_id_pairing(frame, "dynamic_bed")
    bounded = bool(
        len(frame) == 3 and finite
        and (frame["delta_event_fraction"].abs() <= 0.05).all()
        and interval_valid
        and identity_check["passed"]
        and (frame["max_abs_relative_rmst_change"] <= 0.15).all()
    )
    motion_path = path.parent / "dynamic_bed_motion.csv"
    motion_valid = False
    motion_detail: object = str(motion_path)
    if motion_path.exists():
        motion = pd.read_csv(motion_path)
        columns = {
            "bed_particle_count", "bed_rms_displacement_over_dp",
            "bed_q95_displacement_over_dp", "bed_max_displacement_over_dp",
            "initial_state", "initial_data_path", "initial_timestep",
            "first_periodic_dump_step", "final_dump_step",
        }
        if len(motion) == 3 and columns.issubset(motion.columns):
            numeric_columns = {
                "bed_rms_displacement_over_dp",
                "bed_q95_displacement_over_dp",
                "bed_max_displacement_over_dp",
                "initial_timestep",
                "first_periodic_dump_step",
                "final_dump_step",
            }
            motion_valid = bool(
                motion["bed_particle_count"].eq(10000).all()
                and np.isfinite(motion[list(numeric_columns)].to_numpy(dtype=float)).all()
                and motion["initial_state"].eq("read_data").all()
                and motion["initial_data_path"].astype(str).str.len().gt(0).all()
                and pd.to_numeric(motion["initial_timestep"], errors="coerce").eq(0).all()
                and pd.to_numeric(motion["first_periodic_dump_step"], errors="coerce").ge(0).all()
                and pd.to_numeric(motion["final_dump_step"], errors="coerce").eq(81000000).all()
            )
            motion_detail = {
                "cases": len(motion),
                "maximum_q95_displacement_over_dp": float(
                    motion["bed_q95_displacement_over_dp"].max()
                ),
                "maximum_displacement_over_dp": float(
                    motion["bed_max_displacement_over_dp"].max()
                ),
            }
    return [
        {
            "name": "dynamic_bed_three_predeclared_cases",
            "passed": len(frame) == 3 and frame["predeclared_role"].nunique() == 3,
            "detail": f"{len(frame)}/3",
        },
        identity_check,
        {
            "name": "dynamic_bed_paired_metrics_finite",
            "passed": bool(finite),
            "detail": "matched 0.04 s BTC and RMST differences",
        },
        {
            "name": "dynamic_bed_paired_samples_complete",
            "passed": sample_complete,
            "detail": sample_detail,
        },
        {
            "name": "dynamic_bed_rmst_interval_bounds_valid",
            "passed": interval_valid,
            "detail": "lower <= upper RMST and stored worst-case relative change closes",
        },
        {
            "name": "dynamic_bed_motion_audited",
            "passed": motion_valid,
            "detail": motion_detail,
        },
        {
            "name": "dynamic_bed_frozen_bias_bounded",
            "passed": bounded,
            "detail": {
                "predeclared": {
                    "max_abs_delta_btc": 0.05,
                    "max_abs_relative_rmst_change": 0.15,
                },
                "observed_max_abs_delta_btc": (
                    float(frame["delta_event_fraction"].abs().max()) if len(frame) else None
                ),
                "observed_max_abs_relative_rmst_change": (
                    float(frame["max_abs_relative_rmst_change"].max()) if len(frame) else None
                ),
            },
        },
        check_sensitivity_runtime(path, "dynamic_bed", False),
    ]


def check_bed_equilibrium_audit(path: Path) -> list[dict[str, object]]:
    """Require all three 90 GPa beds to pass mechanical convergence."""
    if not path.exists():
        return [{"name": "bed_reequilibration_audit_exists", "passed": False, "detail": str(path)}]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        cases = data.get("cases", [])
        required = {
            "particle_count", "final_rms_speed_m_s", "final_max_speed_m_s",
            "late_q95_incremental_displacement_over_dp",
            "late_max_incremental_displacement_over_dp",
            "late_height_relative_range", "final_max_overlap_over_dp",
            "bulk_packing_fraction", "passed",
        }
        finite_columns = required.difference({"passed"})
        strict_checks = {
            "target_step", "terminal_frames_consecutive", "particle_count",
            "rms_speed", "max_speed", "q95_incremental_displacement",
            "max_incremental_displacement", "height_stability", "overlap",
            "packing_fraction", "fatal_absent", "restart_nonempty",
            "data_nonempty", "data_matches_final_dump",
        }
        valid = bool(
            data.get("all_three_beds_passed") is True
            and int(data.get("case_count", 0)) == 3
            and int(data.get("passed_count", 0)) == 3
            and len(cases) == 3
            and all(
                required.issubset(case)
                and case.get("passed") is True
                and set(case.get("checks", {})).issuperset(strict_checks)
                and all(case["checks"].get(name) is True for name in strict_checks)
                and case.get("terminal_six_frame_steps")
                == [9_500_000, 9_600_000, 9_700_000, 9_800_000, 9_900_000, 10_000_000]
                and np.isclose(
                    float(case.get("data_dump_position_tolerance_m", float("nan"))),
                    1.0e-7,
                    rtol=0.0,
                    atol=1.0e-15,
                )
                and float(case.get("data_dump_max_position_difference_m", float("inf")))
                <= float(case.get("data_dump_position_tolerance_m", float("nan")))
                and np.isfinite([float(case[name]) for name in finite_columns]).all()
                for case in cases
            )
        )
        return [
            {
                "name": "bed_reequilibration_all_three_passed",
                "passed": valid,
                "detail": {"case_count": len(cases), "passed_count": data.get("passed_count")},
            }
        ]
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        return [{"name": "bed_reequilibration_audit_readable", "passed": False, "detail": str(error)}]


def check_bed_preparation_provenance(
    path: Path, equilibrium_path: Path
) -> list[dict[str, object]]:
    """Require three source-to-promoted bed chains consistent with final hashes."""
    if not path.exists() or not equilibrium_path.exists():
        return [
            {
                "name": "bed_preparation_provenance_passed",
                "passed": False,
                "detail": {"provenance": str(path), "equilibrium": str(equilibrium_path)},
            }
        ]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        equilibrium = json.loads(equilibrium_path.read_text(encoding="utf-8"))
        cases = data.get("cases", [])
        final_cases = {
            str(case.get("run_id")): case for case in equilibrium.get("cases", [])
        }
        mixed = data.get("promotion_type") == "mixed_original_and_hash_traced_physical_continuations"
        valid_cases = []
        for case in cases:
            final = final_cases.get(str(case.get("promoted_run_id")), {})
            checks = case.get("input_checks", {})
            label = int(case.get("bed_label", -1))
            continuation = case.get("continuation_chain")
            continuation_valid = not mixed
            if mixed and label == 501:
                continuation_valid = continuation is None
            elif mixed and label in {401, 601} and isinstance(continuation, dict):
                continuation_checks = continuation.get("continuation_input_checks", {})
                continuation_valid = bool(
                    len(str(continuation.get("predecessor_terminal_audit_sha256", ""))) == 64
                    and len(str(continuation.get("continuation_provenance_sha256", ""))) == 64
                    and len(str(continuation.get("continuation_terminal_audit_sha256", ""))) == 64
                    and isinstance(continuation_checks, dict)
                    and continuation_checks
                    and all(value is True for value in continuation_checks.values())
                )
            valid_cases.append(
                bool(
                    len(str(case.get("source_data_sha256", ""))) == 64
                    and len(str(case.get("source_audit_sha256", ""))) == 64
                    and len(str(case.get("final_physical_input_sha256", ""))) == 64
                    and len(str(case.get("promoted_data_sha256", ""))) == 64
                    and len(str(case.get("promoted_restart_sha256", ""))) == 64
                    and int(case.get("target_final_step", 0)) == 10_000_000
                    and np.isclose(float(case.get("lid_release_m", float("nan"))), 5.0e-5)
                    and isinstance(checks, dict)
                    and checks
                    and all(value is True for value in checks.values())
                    and continuation_valid
                    and case.get("promoted_data_sha256") == final.get("final_data_sha256")
                    and case.get("promoted_restart_sha256") == final.get("final_restart_sha256")
                )
            )
        valid = bool(
            data.get("preparation_chain_passed") is True
            and int(data.get("case_count", 0)) == 3
            and (not mixed or len(str(data.get("original_strict_terminal_audit_sha256", ""))) == 64)
            and len(cases) == 3
            and len(final_cases) == 3
            and all(valid_cases)
        )
        return [
            {
                "name": "bed_preparation_provenance_passed",
                "passed": valid,
                "detail": {"case_count": len(cases), "valid_cases": sum(valid_cases)},
            }
        ]
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        return [
            {
                "name": "bed_preparation_provenance_passed",
                "passed": False,
                "detail": str(error),
            }
        ]


def check_delaunay_resolution_convergence(path: Path) -> list[dict[str, object]]:
    """Require accepted-bed Delaunay accessibility convergence at 10/15/30."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        metrics = data.get("resolution_15_metrics", {})
        limits = data.get("predeclared_limits", {})
        valid = bool(
            data.get("delaunay_resolution_convergence_passed") is True
            and data.get("resolutions") == [10, 15, 30]
            and int(data.get("reference_resolution", 0)) == 30
            and int(data.get("acceptance_resolution", 0)) == 15
            and float(metrics.get("relative_widest_path_error_vs_30", float("inf")))
            <= float(limits.get("maximum_relative_widest_path_error", float("-inf")))
            and float(metrics.get("max_abs_passable_fraction_error_vs_30", float("inf")))
            <= float(limits.get("maximum_absolute_passable_fraction_error", float("-inf")))
            and float(metrics.get("max_abs_accessible_volume_error_vs_30", float("inf")))
            <= float(limits.get("maximum_absolute_accessible_volume_error", float("-inf")))
            and metrics.get("all_formal_sizes_outlet_connected") is True
        )
        return [
            {
                "name": "delaunay_resolution_convergence_passed",
                "passed": valid,
                "detail": metrics,
            }
        ]
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        return [
            {
                "name": "delaunay_resolution_convergence_passed",
                "passed": False,
                "detail": str(error),
            }
        ]


def check_voxel_geometry_validation(
    provenance_path: Path, manuscript_path: Path
) -> list[dict[str, object]]:
    """Require hash-bound analytic sphere-volume verification in the main text."""
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        root = provenance_path.parent
        artifacts = provenance.get("artifact_sha256", {})
        expected_artifacts = {
            "voxel_geometry_validation.csv",
            "voxel_geometry_validation.json",
            "voxel_geometry_validation.pdf",
            "voxel_geometry_validation.eps",
            "voxel_geometry_validation.tiff",
            "voxel_geometry_validation.png",
        }
        artifact_hashes_match = set(artifacts) == expected_artifacts and all(
            (root / name).is_file()
            and hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
            for name, digest in artifacts.items()
        )
        script_path = resolve_recorded_file(
            provenance.get("script_path", ""),
            context=provenance_path,
        )
        script_hash_matches = bool(
            script_path.is_file()
            and hashlib.sha256(script_path.read_bytes()).hexdigest()
            == provenance.get("script_sha256")
        )
        summary = json.loads(
            (root / "voxel_geometry_validation.json").read_text(encoding="utf-8")
        )
        manuscript = expanded_latex_source(manuscript_path)
        compact_manuscript = re.sub(r"\s+", " ", manuscript)
        valid = bool(
            provenance.get("status")
            == "complete_analytic_voxel_geometry_validation"
            and artifact_hashes_match
            and script_hash_matches
            and summary.get("status")
            == "analytic_voxel_geometry_validation_passed"
            and summary.get("all_predeclared_checks_passed") is True
            and int(summary.get("geometry_count", 0)) == 2
            and summary.get("voxel_sizes_um") == [200.0, 100.0, 50.0, 25.0]
            and float(
                summary.get("maximum_absolute_relative_error_at_50um", math.inf)
            )
            <= 0.01
            and float(
                summary.get("maximum_absolute_relative_error_at_25um", math.inf)
            )
            <= 0.002
            and "Numerical-CT voxelization & Analytical geometry verification"
            in manuscript
            and (
                "solid-volume error was 0.8406\\%" in manuscript
                or "maximum absolute volume error decreased to 0.8406\\%" in manuscript
            )
            and "0.1244\\% at" in manuscript
            and "not validation of experimental CT segmentation" in manuscript
        )
        return [
            {
                "name": "analytic_voxel_geometry_validation_passed",
                "passed": valid,
                "detail": {
                    "artifact_hashes_match": artifact_hashes_match,
                    "script_hash_matches": script_hash_matches,
                    "maximum_absolute_relative_error_at_50um": summary.get(
                        "maximum_absolute_relative_error_at_50um"
                    ),
                    "maximum_absolute_relative_error_at_25um": summary.get(
                        "maximum_absolute_relative_error_at_25um"
                    ),
                },
            }
        ]
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        return [
            {
                "name": "analytic_voxel_geometry_validation_passed",
                "passed": False,
                "detail": str(error),
            }
        ]


def check_kikuchi_duplicate_repeatability(
    comparison_path: Path, manuscript_path: Path
) -> list[dict[str, object]]:
    """Require a fresh same-seed rerun with unchanged scientific artifacts."""
    try:
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        records = comparison.get("files", [])
        portable_root = comparison_path.parent / "kikuchi_duplicate_portable"
        manifest = resolve_recorded_file(
            comparison.get("archive_manifest", ""),
            context=comparison_path,
            alternates=(portable_root / "archive_manifest.json",),
        )
        resolved_records: list[tuple[dict[str, object], Path, Path]] = []
        for record in records if isinstance(records, list) else []:
            if not isinstance(record, dict):
                continue
            source = resolve_recorded_file(
                record.get("source", ""),
                context=comparison_path,
                alternates=(portable_root / "source" / Path(str(record.get("source", ""))).name,),
            )
            archived = resolve_recorded_file(
                record.get("archived", ""),
                context=comparison_path,
                alternates=(portable_root / "archive" / Path(str(record.get("archived", ""))).name,),
            )
            resolved_records.append((record, source, archived))
        record_hashes_match = bool(
            isinstance(records, list)
            and len(records) == 6
            and all(
                source.is_file()
                and archived.is_file()
                and hashlib.sha256(source.read_bytes()).hexdigest()
                == record.get("current_sha256")
                and hashlib.sha256(archived.read_bytes()).hexdigest()
                == record.get("archived_sha256")
                and (
                    source == Path(str(record.get("source", "")))
                    and source.stat().st_mtime_ns
                    == int(record.get("source_mtime_ns", -1))
                    or source != Path(str(record.get("source", "")))
                    and record.get("fresh_after_archive") is True
                )
                for record, source, archived in resolved_records
            )
        )
        manifest_hash_matches = bool(
            manifest.is_file()
            and hashlib.sha256(manifest.read_bytes()).hexdigest()
            == comparison.get("archive_manifest_sha256")
        )
        health_path = comparison_path.parent / "kikuchi_runtime_health.json"
        health = json.loads(health_path.read_text(encoding="utf-8"))
        runtime_passed = bool(
            health.get("passed") is True
            and int(health.get("latest_step", -1))
            == int(health.get("planned_final_step", -2))
            == 80_000_000
            and health.get("feed_completed") is True
            and int(health.get("reappeared_id_count", -1)) == 0
            and all(bool(value) for value in health.get("checks", {}).values())
        )
        manuscript = expanded_latex_source(manuscript_path)
        compact_manuscript = re.sub(r"\s+", " ", manuscript)
        valid = bool(
            comparison.get("terminal_sources_fresh") is True
            and comparison.get("scientific_artifacts_identical") is True
            and comparison.get("completion_record_semantically_consistent") is True
            and comparison.get("duplicate_scientific_result_reproduced") is True
            and comparison.get("status")
            in {
                "duplicate_terminal_identical",
                "duplicate_scientific_outputs_identical_metadata_extended",
            }
            and int(comparison.get("file_count", -1)) == 6
            and int(comparison.get("identical_file_count", -1)) >= 5
            and record_hashes_match
            and manifest_hash_matches
            and runtime_passed
            and (
                "were byte-identical to those from the first execution" in manuscript
                or "reproduced five scientific outputs byte-for-byte" in manuscript
            )
            and "not an additional packing realization" in compact_manuscript
            and (
                "does not establish experimental validity" in manuscript
                or "or experimental validation" in manuscript
            )
        )
        return [
            {
                "name": "corrected_kikuchi_exact_rerun_reproduced",
                "passed": valid,
                "detail": {
                    "status": comparison.get("status"),
                    "identical_file_count": comparison.get("identical_file_count"),
                    "file_count": comparison.get("file_count"),
                    "record_hashes_match": record_hashes_match,
                    "manifest_hash_matches": manifest_hash_matches,
                    "runtime_passed": runtime_passed,
                    "scope": "same-input deterministic repeatability; not an independent bed or experimental validation",
                },
            }
        ]
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        return [
            {
                "name": "corrected_kikuchi_exact_rerun_reproduced",
                "passed": False,
                "detail": str(error),
            }
        ]
def check_independent_bed_audit(path: Path) -> list[dict[str, object]]:
    """Require three unique beds with comparable macro- and pore structure."""
    if not path.exists():
        return [{"name": "independent_bed_audit_exists", "passed": False, "detail": str(path)}]
    data = json.loads(path.read_text(encoding="utf-8"))
    rdf_peak = float(data.get("rdf_first_peak_r_over_dp_mean", float("nan")))
    fabric = float(data.get("fabric_anisotropy_mean", float("nan")))
    return [
        {"name": "independent_beds_three", "passed": data.get("bed_count") == 3, "detail": data.get("bed_count")},
        {"name": "independent_bed_hashes_unique", "passed": bool(data.get("coordinate_hashes_unique")), "detail": data.get("coordinate_hashes_unique")},
        {"name": "independent_bed_macro_comparable", "passed": bool(data.get("macroscopic_structure_comparable")), "detail": data.get("macroscopic_structure_comparable")},
        {"name": "independent_bed_pore_comparable", "passed": bool(data.get("pore_network_comparable")), "detail": data.get("pore_network_comparable")},
        {
            "name": "independent_bed_rdf_characterized",
            "passed": bool(np.isfinite(rdf_peak) and 0.9 <= rdf_peak <= 1.1),
            "detail": rdf_peak,
        },
        {
            "name": "independent_bed_fabric_characterized",
            "passed": bool(np.isfinite(fabric) and 0.0 <= fabric <= 1.0),
            "detail": fabric,
        },
    ]


def check_buffered_bed_equivalence(path: Path) -> list[dict[str, object]]:
    """Require box-margin preparation to preserve all three particle states."""
    if not path.exists():
        return [{"name": "buffered_bed_audit_exists", "passed": False, "detail": str(path)}]
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [{"name": "buffered_bed_audit_readable", "passed": False, "detail": str(error)}]
    labels = {int(row.get("bed", -1)) for row in rows if isinstance(row, dict)}
    identical = bool(
        len(rows) == 3
        and labels == {401, 501, 601}
        and all(
            row.get("identical") is True
            and row.get("particle_state_sha_old")
            == row.get("particle_state_sha_buffered")
            for row in rows
        )
    )
    return [
        {
            "name": "buffered_bed_particle_states_identical",
            "passed": identical,
            "detail": {"beds": sorted(labels), "rows": len(rows)},
        }
    ]


def check_solver_validation(
    stokes_path: Path,
    collision_path: Path,
    timestep_path: Path,
) -> list[dict[str, object]]:
    """Require direct force, contact, and minimum-particle time-step evidence."""
    paths = {
        "stokes": stokes_path,
        "collision": collision_path,
        "timestep": timestep_path,
    }
    missing = {name: str(path) for name, path in paths.items() if not path.exists()}
    if missing:
        return [{"name": "solver_validation_files_exist", "passed": False, "detail": missing}]
    try:
        stokes = json.loads(stokes_path.read_text(encoding="utf-8"))
        collision = json.loads(collision_path.read_text(encoding="utf-8"))
        timestep = json.loads(timestep_path.read_text(encoding="utf-8"))
        return [
            {
                "name": "single_particle_stokes_verification_passed",
                "passed": bool(
                    int(stokes.get("sample_count", 0)) >= 100
                    and np.isfinite(float(stokes.get("normalized_rmse", float("nan"))))
                    and float(stokes["normalized_rmse"]) <= 1.0e-4
                ),
                "detail": {
                    "sample_count": stokes.get("sample_count"),
                    "normalized_rmse": stokes.get("normalized_rmse"),
                    "maximum_normalized_rmse": 1.0e-4,
                },
            },
            {
                "name": "hertz_collision_verification_passed",
                "passed": bool(
                    np.isclose(float(collision.get("target_restitution", float("nan"))), 0.5)
                    and collision.get("limit_force") is True
                    and np.isclose(
                        float(collision.get("input_restitution", float("nan"))),
                        0.43624,
                        rtol=0.0,
                        atol=1.0e-12,
                    )
                    and np.isfinite(float(collision.get("relative_error", float("nan"))))
                    and float(collision["relative_error"]) <= 0.01
                ),
                "detail": {
                    "target_restitution": collision.get("target_restitution"),
                    "measured_restitution": collision.get("measured_restitution"),
                    "relative_error": collision.get("relative_error"),
                    "limit_force": collision.get("limit_force"),
                    "input_restitution": collision.get("input_restitution"),
                    "maximum_relative_error": 0.01,
                },
            },
            {
                "name": "minimum_particle_timestep_verification_passed",
                "passed": bool(
                    np.isclose(float(timestep.get("selected_dt_s", float("nan"))), 5.0e-10)
                    and timestep.get("limit_force") is True
                    and np.isclose(
                        float(timestep.get("input_restitution", float("nan"))),
                        0.43624,
                        rtol=0.0,
                        atol=1.0e-12,
                    )
                    and abs(
                        float(timestep.get("selected_measured_restitution", float("nan")))
                        - 0.5
                    ) <= 0.005
                    and timestep.get("gate_dt_over_rayleigh_lt_0p1") is True
                    and timestep.get("gate_restitution_change_lt_0p01") is True
                    and float(timestep.get("selected_dt_over_minimum_rayleigh", float("inf"))) < 0.1
                    and float(timestep.get("restitution_relative_change_vs_reference", float("inf"))) < 0.01
                ),
                "detail": timestep,
            },
        ]
    except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError) as error:
        return [{"name": "solver_validation_readable", "passed": False, "detail": str(error)}]


def check_single_orifice_validation(path: Path) -> list[dict[str, object]]:
    """Require the completed external single-orifice passage comparison."""
    names = (
        "single_orifice_validation_complete",
        "single_orifice_source_identity_matches",
        "single_orifice_restitution_matches",
        "single_orifice_transit_metrics_present",
        "single_orifice_scope_bounded",
    )
    if not path.exists():
        return [
            {"name": name, "passed": False, "detail": {"missing": str(path)}}
            for name in names
        ]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        restitution = data.get("linear_contact_restitution_check", {})
        reference = data.get("predefined_reference_group", {})
        metrics = reference.get("metrics", {})
        metric_names = (
            "mae_s",
            "rmse_s",
            "bias_s",
            "pearson_r",
            "predicted_mean_s",
            "observed_mean_s",
        )
        metric_values = {
            name: float(metrics.get(name, float("nan"))) for name in metric_names
        }
        scope = str(data.get("validation_scope", ""))
        return [
            {
                "name": names[0],
                "passed": bool(
                    data.get("status") == "complete"
                    and int(data.get("case_count", 0)) == 36
                    and int(data.get("complete_parameter_groups", 0)) == 6
                ),
                "detail": {
                    "status": data.get("status"),
                    "case_count": data.get("case_count"),
                    "complete_parameter_groups": data.get("complete_parameter_groups"),
                },
            },
            {
                "name": names[1],
                "passed": data.get("source_doi")
                == "10.2355/isijinternational.ISIJINT-2020-066",
                "detail": {"source_doi": data.get("source_doi")},
            },
            {
                "name": names[2],
                "passed": bool(
                    restitution.get("status") == "complete"
                    and np.isclose(
                        float(restitution.get("target", float("nan"))),
                        0.92,
                        rtol=0.0,
                        atol=1.0e-12,
                    )
                    and np.isfinite(
                        float(restitution.get("measured", float("nan")))
                    )
                    and float(
                        restitution.get("relative_error_percent", float("inf"))
                    )
                    <= 1.0
                ),
                "detail": restitution,
            },
            {
                "name": names[3],
                "passed": bool(
                    np.isclose(
                        float(reference.get("density_kg_per_m3", float("nan"))),
                        2500.0,
                    )
                    and np.isclose(
                        float(reference.get("kt_over_kn", float("nan"))),
                        2.0 / 7.0,
                    )
                    and all(np.isfinite(value) for value in metric_values.values())
                    and np.isclose(
                        metric_values["predicted_mean_s"],
                        0.36230932078662487,
                    )
                    and np.isclose(
                        metric_values["observed_mean_s"],
                        0.3983333333333334,
                    )
                    and metric_values["rmse_s"] <= 0.07
                ),
                "detail": {
                    "density_kg_per_m3": reference.get("density_kg_per_m3"),
                    "kt_over_kn": reference.get("kt_over_kn"),
                    "metrics": metrics,
                    "maximum_rmse_s": 0.07,
                },
            },
            {
                "name": names[4],
                "passed": "not a validation of gas-swept" in scope.lower(),
                "detail": {"validation_scope": scope},
            },
        ]
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        return [
            {"name": name, "passed": False, "detail": {"error": str(error)}}
            for name in names
        ]


def check_orthogonal_force_validation(path: Path) -> dict[str, object]:
    """Require analytical verification of axial drag and transverse gravity."""
    passed = False
    detail: object = str(path)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            errors = [
                float(data.get(name, float("nan")))
                for name in (
                    "vx_normalized_rmse",
                    "vz_normalized_rmse",
                    "x_normalized_rmse",
                    "z_normalized_rmse",
                )
            ]
            ratio = float(data.get("stokes_drag_to_weight_ratio", float("nan")))
            identity = float(data.get("force_ratio_identity_u_over_g_tau", float("nan")))
            passed = bool(
                data.get("passed") is True
                and int(data.get("sample_count", 0)) >= 100
                and all(np.isfinite(value) and value <= 1.0e-4 for value in errors)
                and np.isfinite(ratio)
                and np.isfinite(identity)
                and np.isclose(ratio, identity, rtol=1.0e-12, atol=0.0)
                and "not packed-bed or gas-phase validation"
                in str(data.get("interpretation", ""))
            )
            detail = data
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            detail = str(error)
    return {
        "name": "single_particle_orthogonal_force_verification_passed",
        "passed": passed,
        "detail": detail,
    }


def active_manuscript_tex(text: str) -> str:
    """Remove explicitly inactive revision-history blocks from source checks."""

    return re.sub(r"\\iffalse.*?\\fi", "\n", text, flags=re.DOTALL)


def expanded_latex_source(path: Path, stack: tuple[Path, ...] = ()) -> str:
    """Return active LaTeX with local ``\\input`` files recursively expanded."""

    resolved = path.resolve()
    if resolved in stack:
        chain = " -> ".join(str(item) for item in (*stack, resolved))
        raise ValueError(f"Cyclic LaTeX input chain: {chain}")
    text = active_manuscript_tex(resolved.read_text(encoding="utf-8"))
    pattern = re.compile(r"\\input\s*\{([^{}]+)\}")

    def replace(match: re.Match[str]) -> str:
        input_path = Path(match.group(1).strip())
        if input_path.suffix == "":
            input_path = input_path.with_suffix(".tex")
        if not input_path.is_absolute():
            input_path = resolved.parent / input_path
        if not input_path.is_file():
            raise FileNotFoundError(
                f"LaTeX input referenced by {resolved} does not exist: {input_path}"
            )
        return expanded_latex_source(input_path, (*stack, resolved))

    return pattern.sub(replace, text)


def check_early_seed_mechanism(
    provenance_path: Path,
    fragment_path: Path,
    manuscript_path: Path,
) -> list[dict[str, object]]:
    """Verify the bounded early-cohort mechanism evidence and its main-text use."""

    names = (
        "early_seed_mechanism_provenance_complete",
        "early_seed_mechanism_input_hashes_match",
        "early_cohort_geometry_case_design_audited",
        "early_cohort_static_alignment_nonpredictive_audited",
        "early_seed_mechanism_scope_bounded",
        "early_seed_mechanism_main_text_present",
    )
    if not provenance_path.is_file() or not fragment_path.is_file() or not manuscript_path.is_file():
        missing = [
            str(path)
            for path in (provenance_path, fragment_path, manuscript_path)
            if not path.is_file()
        ]
        return [
            {"name": name, "passed": False, "detail": {"missing": missing}}
            for name in names
        ]

    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        fragment = fragment_path.read_text(encoding="utf-8")
        manuscript = expanded_latex_source(manuscript_path)
        inputs = provenance.get("inputs", {})
        expected_inputs = {
            "summary",
            "endpoint_cases",
            "evolution_cases",
            "evolution_metrics",
            "persistence",
            "membership",
            "geometry_summary",
            "geometry_cases",
        }
        input_hash_rows = []
        for name in sorted(expected_inputs):
            record = inputs.get(name, {})
            source = resolve_recorded_file(
                record.get("path", ""),
                context=provenance_path,
            )
            expected_sha = str(record.get("sha256", ""))
            observed_sha = (
                hashlib.sha256(source.read_bytes()).hexdigest()
                if source.is_file()
                else None
            )
            input_hash_rows.append(
                {
                    "name": name,
                    "path": str(source),
                    "expected_sha256": expected_sha,
                    "observed_sha256": observed_sha,
                    "passed": observed_sha == expected_sha and len(expected_sha) == 64,
                }
            )

        output = provenance.get("output", {})
        fragment_sha = hashlib.sha256(fragment_path.read_bytes()).hexdigest()
        output_hash_matches = (
            fragment_sha == str(output.get("sha256", ""))
            and len(fragment_sha) == 64
        )
        values = provenance.get("values", {})
        cohort = values.get("cohort", {})
        geometry = values.get("geometry", {})
        release_cohort = cohort.get("release_seed", {})
        packing_cohort = cohort.get("packing_seed", {})
        release_geometry = geometry.get("release_seed", {})
        packing_geometry = geometry.get("packing_seed", {})

        design_passed = bool(
            values.get("common_frame_count") == 25
            and np.isclose(float(values.get("supply_end_time_s", math.nan)), 0.006)
            and np.isclose(float(values.get("endpoint_time_s", math.nan)), 0.01944)
            and int(release_cohort.get("case_count", 0)) == 5
            and int(packing_cohort.get("case_count", 0)) == 3
            and int(release_geometry.get("case_count", 0)) == 5
            and int(packing_geometry.get("case_count", 0)) == 3
            and int(release_cohort.get("same_leader_count", -1)) == 0
            and int(packing_cohort.get("same_leader_count", -1)) == 0
        )

        auc_values = [
            float(release_geometry.get("median_alignment_auc", math.nan)),
            float(packing_geometry.get("median_alignment_auc", math.nan)),
            float(release_geometry.get("maximum_alignment_auc", math.nan)),
            float(packing_geometry.get("maximum_alignment_auc", math.nan)),
            float(release_geometry.get("median_route_capacity_auc", math.nan)),
            float(packing_geometry.get("median_route_capacity_auc", math.nan)),
        ]
        static_nonpredictive = bool(
            np.isfinite(auc_values).all()
            and max(auc_values[2:4]) <= 0.5
            and abs(auc_values[4] - 0.5) <= 0.04
            and abs(auc_values[5] - 0.5) <= 0.04
            and np.isclose(
                float(release_geometry.get("median_route_capacity_difference", math.nan)),
                0.0,
            )
            and np.isclose(
                float(packing_geometry.get("median_route_capacity_difference", math.nan)),
                0.0,
            )
            and int(geometry.get("zero_best_alignment_overlap_cases", -1)) == 5
            and int(geometry.get("one_best_alignment_overlap_cases", -1)) == 2
            and np.isclose(float(geometry.get("random_expected_overlap", math.nan)), 0.3)
        )

        scope = str(provenance.get("claim_boundary", "")).lower()
        scope_passed = all(
            phrase in scope
            for phrase in (
                "pre-breakthrough",
                "not terminal btc uncertainty",
                "not an independent-particle confidence interval",
            )
        )
        compact_fragment = re.sub(r"\s+", " ", fragment).lower()
        compact_manuscript = re.sub(r"\s+", " ", manuscript).lower()
        main_text_passed = all(
            phrase in compact_fragment
            for phrase in (
                "initial transverse position did not preselect this leading cohort",
                "favorable inlet alignment was insufficient to identify the early front",
                "do not identify a unique post-release cause",
                "do not estimate population-level uncertainty or terminal",
            )
        ) and all(
            phrase in compact_manuscript
            for phrase in (
                "initial transverse position did not preselect this leading cohort",
                "random selection would give 0.3 member on average",
                r"\label{fig:prebreakthrough-seed-mechanism}",
            )
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        return [
            {"name": name, "passed": False, "detail": str(error)}
            for name in names
        ]

    return [
        {
            "name": "early_seed_mechanism_provenance_complete",
            "passed": provenance.get("status") == "complete_bounded_prebreakthrough_mechanism"
            and set(inputs) == expected_inputs
            and output_hash_matches,
            "detail": {
                "status": provenance.get("status"),
                "input_names": sorted(inputs),
                "fragment_sha256": fragment_sha,
                "output_hash_matches": output_hash_matches,
            },
        },
        {
            "name": "early_seed_mechanism_input_hashes_match",
            "passed": all(row["passed"] for row in input_hash_rows),
            "detail": input_hash_rows,
        },
        {
            "name": "early_cohort_geometry_case_design_audited",
            "passed": design_passed,
            "detail": {
                "common_frame_count": values.get("common_frame_count"),
                "release_seed_cases": release_cohort.get("case_count"),
                "packing_seed_cases": packing_cohort.get("case_count"),
            },
        },
        {
            "name": "early_cohort_static_alignment_nonpredictive_audited",
            "passed": static_nonpredictive,
            "detail": geometry,
        },
        {
            "name": "early_seed_mechanism_scope_bounded",
            "passed": scope_passed,
            "detail": provenance.get("claim_boundary"),
        },
        {
            "name": "early_seed_mechanism_main_text_present",
            "passed": main_text_passed,
            "detail": "method definition, quantitative result, limitation and colour figure are in the expanded main manuscript",
        },
    ]


def check_terminal_zero_breakthrough_pair(
    summary_path: Path,
    manuscript_path: Path,
) -> list[dict[str, object]]:
    """Verify the bounded terminal serial-depth mechanism and its source data."""

    names = (
        "terminal_zero_pair_provenance_complete",
        "terminal_zero_pair_input_hashes_match",
        "terminal_zero_pair_output_hashes_match",
        "terminal_zero_pair_comparability_audited",
        "terminal_zero_pair_serial_selection_audited",
        "terminal_zero_pair_pathway_selection_audited",
        "terminal_zero_pair_scope_bounded",
        "terminal_zero_pair_main_text_present",
        "terminal_zero_pair_figure_exports_present",
    )
    if not summary_path.is_file() or not manuscript_path.is_file():
        missing = [
            str(path)
            for path in (summary_path, manuscript_path)
            if not path.is_file()
        ]
        return [
            {"name": name, "passed": False, "detail": {"missing": missing}}
            for name in names
        ]

    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        manuscript = expanded_latex_source(manuscript_path)
        compact_manuscript = re.sub(r"\s+", " ", manuscript).lower()

        hash_rows = []
        for source_name, expected_sha in data.get("input_sha256", {}).items():
            source = resolve_recorded_file(
                source_name,
                context=summary_path,
            )
            observed_sha = (
                hashlib.sha256(source.read_bytes()).hexdigest()
                if source.is_file()
                else None
            )
            hash_rows.append(
                {
                    "path": str(source),
                    "expected_sha256": expected_sha,
                    "observed_sha256": observed_sha,
                    "passed": observed_sha == expected_sha and len(str(expected_sha)) == 64,
                }
            )
        output_hash_rows = []
        for output_name, expected_sha in data.get("output_sha256", {}).items():
            output = resolve_recorded_file(
                output_name,
                context=summary_path,
            )
            observed_sha = (
                hashlib.sha256(output.read_bytes()).hexdigest()
                if output.is_file()
                else None
            )
            output_hash_rows.append(
                {
                    "path": str(output),
                    "expected_sha256": expected_sha,
                    "observed_sha256": observed_sha,
                    "passed": observed_sha == expected_sha and len(str(expected_sha)) == 64,
                }
            )

        comparability = data.get("comparability", {})
        cases = data.get("cases", [])
        comparable = bool(
            len(cases) == 2
            and comparability.get("same_bed_sha256") is True
            and comparability.get("same_particle_ids") is True
            and comparability.get("same_saved_timesteps") is True
            and comparability.get("same_particle_count") is True
            and comparability.get("same_terminal_step") is True
            and int(comparability.get("particle_count", 0)) == 3000
            and int(comparability.get("frame_count", 0)) == 51
            and int(comparability.get("terminal_step", 0)) == 81000000
            and all(np.isclose(float(case.get("terminal_time_s", math.nan)), 0.0405) for case in cases)
            and all(np.isclose(float(case.get("btc_final", math.nan)), 0.0) for case in cases)
            and all(np.isclose(float(case.get("retention_final", math.nan)), 1.0) for case in cases)
        )

        stage_rows = {
            (
                round(float(row.get("threshold_mm", math.nan)), 6),
                str(row.get("case", "")),
            ): row
            for row in data.get("stage_survival", [])
        }
        case_labels = [str(case.get("label", "")) for case in cases]
        ten_mm = [stage_rows.get((10.0, label), {}) for label in case_labels]
        fifteen_mm = [stage_rows.get((15.0, label), {}) for label in case_labels]
        serial_selection = bool(
            len(case_labels) == 2
            and all(ten_mm)
            and all(fifteen_mm)
            and np.allclose(
                [float(row.get("cumulative_fraction", math.nan)) for row in ten_mm],
                [0.7026666666666667, 0.15966666666666668],
                rtol=0.0,
                atol=1.0e-12,
            )
            and np.allclose(
                [
                    float(row.get("conditional_fraction_from_previous_stage", math.nan))
                    for row in fifteen_mm
                ],
                [0.11480075901328272, 0.11482254697286012],
                rtol=0.0,
                atol=1.0e-12,
            )
        )

        pathway_rows = data.get("deep_pathway_metrics", [])
        expected_metrics = {
            "sampled_tortuosity",
            "sampled_backtracking_fraction",
            "sampled_transverse_to_axial_path",
            "sampled_bed_proximity_fraction",
        }
        pathway_selection = bool(
            len(pathway_rows) == 8
            and {str(row.get("metric", "")) for row in pathway_rows} == expected_metrics
            and all(int(row.get("deep_particle_count", 0)) > 0 for row in pathway_rows)
            and all(
                0.0 < float(row.get("deep_to_shallow_median_ratio", math.nan)) < 1.0
                for row in pathway_rows
            )
        )

        scope = " ".join(
            (
                str(data.get("interpretation_scope", "")),
                str(comparability.get("scope", "")),
            )
        ).lower()
        scope_bounded = all(
            phrase in scope
            for phrase in (
                "one bed",
                "one release",
                "distributional",
                "do not establish the complete size-velocity response",
            )
        )

        main_text_present = all(
            phrase in compact_manuscript
            for phrase in (
                "serial pore-path selection",
                r"70.27\% and 15.97\%",
                r"only 11.48\% of each reached",
                "less tortuosity, backtracking, transverse travel and near-bed exposure",
                "descriptive, not matrix-wide",
                r"\label{fig:rescue-first-passage}",
            )
        )

        stem = summary_path.parent / "terminal_zero_breakthrough_pair"
        export_rows = []
        for suffix in (".pdf", ".eps", ".tiff", ".png"):
            path = stem.with_suffix(suffix)
            export_rows.append(
                {
                    "path": str(path),
                    "size": path.stat().st_size if path.is_file() else 0,
                    "passed": path.is_file()
                    and path.stat().st_size > 1000
                    and not is_unmaterialized_cloud_file(path),
                }
            )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        return [
            {"name": name, "passed": False, "detail": str(error)}
            for name in names
        ]

    return [
        {
            "name": "terminal_zero_pair_provenance_complete",
            "passed": data.get("status") == "complete_terminal_pair"
            and len(data.get("input_sha256", {})) == 6
            and len(data.get("output_sha256", {})) == 7
            and len(data.get("stage_survival", [])) == 10
            and len(data.get("deep_pathway_metrics", [])) == 8,
            "detail": {
                "status": data.get("status"),
                "input_count": len(data.get("input_sha256", {})),
                "output_count": len(data.get("output_sha256", {})),
                "stage_rows": len(data.get("stage_survival", [])),
                "pathway_rows": len(data.get("deep_pathway_metrics", [])),
            },
        },
        {
            "name": "terminal_zero_pair_input_hashes_match",
            "passed": len(hash_rows) == 6 and all(row["passed"] for row in hash_rows),
            "detail": hash_rows,
        },
        {
            "name": "terminal_zero_pair_output_hashes_match",
            "passed": len(output_hash_rows) == 7
            and all(row["passed"] for row in output_hash_rows),
            "detail": output_hash_rows,
        },
        {
            "name": "terminal_zero_pair_comparability_audited",
            "passed": comparable,
            "detail": comparability,
        },
        {
            "name": "terminal_zero_pair_serial_selection_audited",
            "passed": serial_selection,
            "detail": {"ten_mm": ten_mm, "fifteen_mm": fifteen_mm},
        },
        {
            "name": "terminal_zero_pair_pathway_selection_audited",
            "passed": pathway_selection,
            "detail": pathway_rows,
        },
        {
            "name": "terminal_zero_pair_scope_bounded",
            "passed": scope_bounded,
            "detail": scope,
        },
        {
            "name": "terminal_zero_pair_main_text_present",
            "passed": main_text_present,
            "detail": "quantitative serial-depth result, pathway interpretation, scope and figure are present",
        },
        {
            "name": "terminal_zero_pair_figure_exports_present",
            "passed": all(row["passed"] for row in export_rows),
            "detail": export_rows,
        },
    ]


def check_terminal_deep_geometry(
    summary_path: Path,
    manuscript_path: Path,
) -> list[dict[str, object]]:
    """Verify the bounded test of static inlet geometry against terminal depth."""

    names = (
        "terminal_deep_geometry_provenance_complete",
        "terminal_deep_geometry_input_hashes_match",
        "terminal_deep_geometry_output_hashes_match",
        "terminal_deep_geometry_same_bed_verified",
        "terminal_deep_geometry_metrics_audited",
        "terminal_deep_geometry_scope_bounded",
        "terminal_deep_geometry_main_text_present",
        "terminal_deep_geometry_figure_exports_present",
    )
    if not summary_path.is_file() or not manuscript_path.is_file():
        missing = [
            str(path)
            for path in (summary_path, manuscript_path)
            if not path.is_file()
        ]
        return [
            {"name": name, "passed": False, "detail": {"missing": missing}}
            for name in names
        ]
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        compact_manuscript = re.sub(
            r"\s+", " ", expanded_latex_source(manuscript_path)
        ).lower()
        expected_bed_sha = str(data.get("accepted_bed_sha256", ""))
        route_regeneration = data.get("route_map_regeneration", {})

        input_rows = []
        terminal_audit_shas = []
        for source_name, expected_sha in data.get("input_sha256", {}).items():
            source = resolve_recorded_file(
                source_name,
                context=summary_path,
            )
            observed_sha = (
                hashlib.sha256(source.read_bytes()).hexdigest()
                if source.is_file()
                else None
            )
            input_rows.append(
                {
                    "path": str(source),
                    "expected_sha256": expected_sha,
                    "observed_sha256": observed_sha,
                    "passed": observed_sha == expected_sha
                    and len(str(expected_sha)) == 64,
                }
            )
            if source.name == "particle_first_passage.csv":
                audit_path = source.parent / "audit.json"
                if audit_path.is_file():
                    audit = json.loads(audit_path.read_text(encoding="utf-8"))
                    terminal_audit_shas.append(
                        str(
                            audit.get(
                                "profile_clean_domain_accepted_bed_data_sha256",
                                "",
                            )
                        )
                    )

        output_rows = []
        for output_name, expected_sha in data.get("output_sha256", {}).items():
            output = summary_path.parent / str(output_name)
            observed_sha = (
                hashlib.sha256(output.read_bytes()).hexdigest()
                if output.is_file()
                else None
            )
            output_rows.append(
                {
                    "path": str(output),
                    "expected_sha256": expected_sha,
                    "observed_sha256": observed_sha,
                    "passed": observed_sha == expected_sha
                    and len(str(expected_sha)) == 64,
                }
            )

        metrics = pd.DataFrame(data.get("case_metrics", []))
        expected = {
            ("df0p0225_ug1p5", "reach_front"): (0.4755081006798785, 0.5117744913675003),
            ("df0p0225_ug1p5", "reach_deep"): (0.34428919027442334, 0.4280335492841261),
            ("df0p0225_ug1p5", "front_to_deep"): (0.34588282710176893, 0.4215330002745963),
            ("df0p025_ug1p0", "reach_front"): (0.4569134924256289, 0.48197645001196626),
            ("df0p025_ug1p0", "reach_deep"): (0.21260070998610897, 0.36968668004321653),
            ("df0p025_ug1p0", "front_to_deep"): (0.2285591766723842, 0.37412092624356774),
        }
        observed = {}
        if {"case", "outcome", "alignment_auc", "route_capacity_auc"}.issubset(
            metrics
        ):
            observed = {
                (str(row["case"]), str(row["outcome"])): (
                    float(row["alignment_auc"]),
                    float(row["route_capacity_auc"]),
                )
                for _, row in metrics.iterrows()
            }
        metrics_passed = bool(
            len(metrics) == 6
            and set(observed) == set(expected)
            and all(
                np.allclose(observed[key], value, rtol=0.0, atol=1.0e-12)
                for key, value in expected.items()
            )
            and np.allclose(
                metrics.loc[
                    metrics["outcome"] == "front_to_deep", "positive_fraction"
                ].to_numpy(float),
                [0.11480075901328274, 0.11482254697286012],
                rtol=0.0,
                atol=1.0e-12,
            )
        )

        scope = " ".join(
            (
                str(data.get("analysis_scope", "")),
                str(data.get("interpretation_boundary", "")),
            )
        ).lower()
        scope_bounded = all(
            phrase in scope
            for phrase in (
                "two completed cases",
                "one accepted b401 bed",
                "one release realization",
                "no particle-level inferential claims",
                "does not reconstruct the actual entry pore",
                "transient contacts",
            )
        )
        main_text_present = all(
            phrase in compact_manuscript
            for phrase in (
                "nearest inlet delaunay pore cell",
                "static-route utilization fractions",
                "binary static accessibility and initial transverse alignment therefore do not explain",
                "nearest-cell mapping is a geometric diagnostic",
                "not a reconstruction of the exact pore-throat trajectory",
            )
        )
        export_rows = []
        for suffix in (".pdf", ".eps", ".tiff", ".png"):
            path = summary_path.parent / f"terminal_deep_geometry{suffix}"
            export_rows.append(
                {
                    "path": str(path),
                    "size": path.stat().st_size if path.is_file() else 0,
                    "passed": path.is_file()
                    and path.stat().st_size > 1000
                    and not is_unmaterialized_cloud_file(path),
                }
            )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        return [
            {"name": name, "passed": False, "detail": str(error)}
            for name in names
        ]

    return [
        {
            "name": "terminal_deep_geometry_provenance_complete",
            "passed": len(expected_bed_sha) == 64
            and len(data.get("input_sha256", {})) == 4
            and len(data.get("output_sha256", {})) == 6
            and len(data.get("case_metrics", [])) == 6,
            "detail": {
                "bed_sha256": expected_bed_sha,
                "input_count": len(data.get("input_sha256", {})),
                "output_count": len(data.get("output_sha256", {})),
                "metric_rows": len(data.get("case_metrics", [])),
            },
        },
        {
            "name": "terminal_deep_geometry_input_hashes_match",
            "passed": len(input_rows) == 4 and all(row["passed"] for row in input_rows),
            "detail": input_rows,
        },
        {
            "name": "terminal_deep_geometry_output_hashes_match",
            "passed": len(output_rows) == 6
            and all(row["passed"] for row in output_rows),
            "detail": output_rows,
        },
        {
            "name": "terminal_deep_geometry_same_bed_verified",
            "passed": len(terminal_audit_shas) == 2
            and all(value == expected_bed_sha for value in terminal_audit_shas)
            and route_regeneration.get("passed") is True
            and int(route_regeneration.get("bed_particle_count", 0)) == 10000
            and int(route_regeneration.get("route_row_count", 0)) == 1370
            and route_regeneration.get("pore_node_identity") is True
            and route_regeneration.get("byte_serialization_identity") is True
            and route_regeneration.get("recorded_route_map_sha256")
            == route_regeneration.get("regenerated_route_map_sha256"),
            "detail": {
                "analysis_bed_sha256": expected_bed_sha,
                "terminal_case_bed_sha256": terminal_audit_shas,
                "route_map_regeneration": route_regeneration,
            },
        },
        {
            "name": "terminal_deep_geometry_metrics_audited",
            "passed": metrics_passed,
            "detail": observed,
        },
        {
            "name": "terminal_deep_geometry_scope_bounded",
            "passed": scope_bounded,
            "detail": scope,
        },
        {
            "name": "terminal_deep_geometry_main_text_present",
            "passed": main_text_present,
            "detail": "AUC values, negative result and nearest-cell limitation are in the main text",
        },
        {
            "name": "terminal_deep_geometry_figure_exports_present",
            "passed": all(row["passed"] for row in export_rows),
            "detail": export_rows,
        },
    ]


def check_loading_branch_geometry_interplay(
    root: Path, manuscript: Path | None = None
) -> dict[str, object]:
    """Require a hash-bound five-case geometry--transport loading synthesis."""
    summary_path = root / "geometry_transport_interplay.json"
    table_path = root / "geometry_transport_interplay_all_cases.csv"
    completion_path = root / "geometry_transport_interplay_complete.json"
    required = [
        table_path,
        root / "geometry_transport_interplay.csv",
        summary_path,
        root / "geometry_transport_interplay.pdf",
        root / "geometry_transport_interplay.eps",
        root / "geometry_transport_interplay.tiff",
        root / "geometry_transport_interplay.png",
        root / "geometry_transport_interplay.svg",
        root / "geometry_transport_interplay_figure_source_data.csv",
        root / "geometry_transport_interplay_qa.txt",
        root / "geometry_transport_interplay_r_validation.json",
    ]
    missing = [
        str(path)
        for path in [*required, completion_path]
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        return {
            "name": "loading_branch_geometry_interplay_complete",
            "passed": False,
            "detail": {"missing": missing},
        }
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    table = pd.read_csv(table_path)
    source_provenance = summary.get("source_provenance", {})
    expected_upstream_sources = {
        "static_accessibility": (
            root.parent / "delaunay_stage2/delaunay_size_accessibility.csv"
        ),
        "terminal_ct_results": (
            root.parent / "geometric_clogging/geometric_clogging_results.csv"
        ),
    }
    upstream_source_rows: list[dict[str, object]] = []
    for source_name, fallback_path in expected_upstream_sources.items():
        record = source_provenance.get(source_name, {})
        recorded_path = Path(str(record.get("path", "")))
        resolved_path = (
            recorded_path if recorded_path.is_file() else fallback_path
        )
        observed_sha = (
            hashlib.sha256(resolved_path.read_bytes()).hexdigest()
            if resolved_path.is_file()
            else None
        )
        try:
            observed_rows = (
                len(pd.read_csv(resolved_path)) if resolved_path.is_file() else None
            )
        except (OSError, ValueError, pd.errors.ParserError):
            observed_rows = None
        expected_sha = str(record.get("sha256", ""))
        expected_rows = record.get("rows")
        source_passed = bool(
            isinstance(record, dict)
            and recorded_path.name == fallback_path.name
            and len(expected_sha) == 64
            and observed_sha == expected_sha
            and observed_rows is not None
            and isinstance(expected_rows, (int, float))
            and int(expected_rows) == observed_rows
        )
        upstream_source_rows.append(
            {
                "source": source_name,
                "recorded_path": str(recorded_path),
                "resolved_path": str(resolved_path),
                "expected_sha256": expected_sha,
                "observed_sha256": observed_sha,
                "expected_rows": expected_rows,
                "observed_rows": observed_rows,
                "passed": source_passed,
            }
        )
    upstream_sources_passed = bool(
        isinstance(source_provenance, dict)
        and set(source_provenance) == set(expected_upstream_sources)
        and all(row["passed"] for row in upstream_source_rows)
    )
    loading_metrics = (
        "in_bed_centre_fraction_of_inserted",
        "max_local_porosity_loss",
        "connectivity_loss",
        "kozeny_carman_viscous_resistance_increase",
    )
    required_columns = {
        "df_over_dp",
        "debris_total_number",
        "run_id",
        *loading_metrics,
    }
    observed = (
        {
            (round(float(row.df_over_dp), 10), int(row.debris_total_number))
            for row in table.itertuples()
        }
        if required_columns.issubset(table.columns)
        else set()
    )
    expected = {
        (0.10, 3_000),
        (0.10, 30_000),
        (0.20, 3_000),
        (0.20, 10_000),
        (0.20, 30_000),
    }
    completion_hashes = {
        Path(name).name: str(digest)
        for name, digest in completion.get("artifacts", {}).items()
    }
    hashes_passed = bool(
        set(completion_hashes) == {path.name for path in required}
        and all(
            completion_hashes[path.name]
            == hashlib.sha256(path.read_bytes()).hexdigest()
            for path in required
        )
    )
    qa_path = root / "geometry_transport_interplay_qa.txt"
    qa = dict(
        line.split("=", 1)
        for line in qa_path.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    r_validation = json.loads(
        (root / "geometry_transport_interplay_r_validation.json").read_text(
            encoding="utf-8"
        )
    )
    r_render = completion.get("local_figure_render", {})
    r_backend_passed = bool(
        qa.get("status") == "complete_terminal_k5_figure"
        and qa.get("manuscript_claims_allowed") == "true"
        and qa.get("backend") == "R_only"
        and qa.get("case_count") == "5"
        and qa.get("static_size_level_count") == "2"
        and qa.get("r_loading_shape_validation_passed") == "true"
        and qa.get("r_loading_shape_check_count") == "10"
        and qa.get("r_equal_count_direction_passed") == "true"
        and qa.get("equal_count_direction_classification")
        == summary.get("equal_count_direction", {}).get("classification")
        and math.isclose(
            float(qa.get("near_matched_pair_intended_relative_loading_mismatch", math.nan)),
            2.0 / 9.0,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        and math.isclose(
            float(qa.get("near_matched_pair_achieved_relative_loading_mismatch", math.nan)),
            2.0 / 9.0,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        and qa.get("near_matched_pair_insertion_completion_fraction") == "1,1"
        and r_render.get("backend") == "R_only"
        and r_render.get("terminal_mode") is True
        and int(r_render.get("source_data_row_count", 0)) == 5
        and int(r_render.get("loading_shape_check_count", 0)) == 10
        and r_render.get("equal_count_direction_passed") is True
        and r_render.get("equal_count_direction_classification")
        == summary.get("equal_count_direction", {}).get("classification")
        and r_validation.get("status") == "complete_terminal_k5_r_validation"
        and r_validation.get("backend") == "R_only"
        and r_validation.get("terminal_mode") is True
        and r_validation.get("all_loading_shape_checks_passed") is True
        and r_validation.get("equal_count_direction_passed") is True
        and r_validation.get("equal_count_direction", {}).get("classification")
        == summary.get("equal_count_direction", {}).get("classification")
        and int(r_validation.get("loading_shape_check_count", 0)) == 10
        and r_render.get("independent_r_validation_sha256")
        == hashlib.sha256(
            (root / "geometry_transport_interplay_r_validation.json").read_bytes()
        ).hexdigest()
    )
    loading_shape_passed = False
    loading_response = summary.get("loading_response_by_size", {})
    expected_counts = {"0.10": [3000, 30000], "0.20": [3000, 10000, 30000]}
    if (
        required_columns.issubset(table.columns)
        and set(loading_response) == set(expected_counts)
    ):
        shape_checks: list[bool] = []
        for size, counts in expected_counts.items():
            source = table.loc[
                np.isclose(
                    pd.to_numeric(table["df_over_dp"], errors="coerce"),
                    float(size),
                    rtol=0.0,
                    atol=1.0e-12,
                )
            ].sort_values("debris_total_number")
            record = loading_response[size]
            shape_checks.append(
                source["debris_total_number"].astype(int).tolist() == counts
                and record.get("fine_particle_counts") == counts
            )
            for metric in loading_metrics:
                values = pd.to_numeric(
                    source[metric], errors="coerce"
                ).to_numpy(float)
                metric_record = record.get(metric, {})
                recorded_values = np.asarray(
                    metric_record.get("values", []), dtype=float
                )
                changes = np.diff(values)
                recorded_changes = np.asarray(
                    metric_record.get("consecutive_changes", []),
                    dtype=float,
                )
                tolerance = 1.0e-15
                nondecreasing = bool(np.all(changes >= -tolerance))
                nonincreasing = bool(np.all(changes <= tolerance))
                direction = (
                    "constant"
                    if nondecreasing and nonincreasing
                    else (
                        "nondecreasing"
                        if nondecreasing
                        else (
                            "nonincreasing"
                            if nonincreasing
                            else "nonmonotonic"
                        )
                    )
                )
                total_absolute = float(np.abs(changes).sum())
                maximum_absolute = float(
                    np.abs(changes).max() if len(changes) else 0.0
                )
                maximum_share = (
                    0.0
                    if total_absolute == 0.0
                    else maximum_absolute / total_absolute
                )
                expected_intervals = [
                    {
                        "lower_fine_particle_count": int(counts[index]),
                        "upper_fine_particle_count": int(counts[index + 1]),
                    }
                    for index, value in enumerate(np.abs(changes))
                    if np.isclose(
                        float(value),
                        maximum_absolute,
                        rtol=0.0,
                        atol=1.0e-15,
                    )
                ]
                shape_checks.append(
                    bool(
                        len(values) == len(counts)
                        and np.isfinite(values).all()
                        and recorded_values.shape == values.shape
                        and np.allclose(
                            recorded_values,
                            values,
                            rtol=0.0,
                            atol=1.0e-12,
                        )
                        and math.isclose(
                            float(
                                metric_record.get(
                                    "highest_minus_lowest_loading",
                                    math.nan,
                                )
                            ),
                            float(values[-1] - values[0]),
                            rel_tol=0.0,
                            abs_tol=1.0e-12,
                        )
                        and recorded_changes.shape == changes.shape
                        and np.allclose(
                            recorded_changes,
                            changes,
                            rtol=0.0,
                            atol=1.0e-12,
                        )
                        and metric_record.get("monotonic_direction")
                        == direction
                        and math.isclose(
                            float(
                                metric_record.get(
                                    "total_absolute_consecutive_change",
                                    math.nan,
                                )
                            ),
                            total_absolute,
                            rel_tol=0.0,
                            abs_tol=1.0e-12,
                        )
                        and math.isclose(
                            float(
                                metric_record.get(
                                    "maximum_absolute_single_interval_change",
                                    math.nan,
                                )
                            ),
                            maximum_absolute,
                            rel_tol=0.0,
                            abs_tol=1.0e-12,
                        )
                        and math.isclose(
                            float(
                                metric_record.get(
                                    "maximum_single_interval_share_of_total_absolute_change",
                                    math.nan,
                                )
                            ),
                            maximum_share,
                            rel_tol=0.0,
                            abs_tol=1.0e-12,
                        )
                        and metric_record.get("dominant_loading_intervals")
                        == expected_intervals
                        and "not a fitted loading law"
                        in str(metric_record.get("scope", ""))
                    )
                )
        loading_shape_passed = bool(
            all(shape_checks)
            and "not fitted loading laws"
            in str(summary.get("loading_shape_scope", ""))
            and "not independent population replicates"
            in str(summary.get("full_branch_scope", ""))
        )
    manuscript_markers = (
        "complete five-case loading branch retained",
        "across five size--loading cases",
        "within-size controlled loading contrasts",
        "not fitted loading laws",
        "three-point loading-shape check",
    )
    manuscript_passed = True
    if manuscript is not None:
        manuscript_text = (
            " ".join(manuscript.read_text(encoding="utf-8").split()).lower()
            if manuscript.is_file()
            else ""
        )
        manuscript_passed = all(
            marker in manuscript_text for marker in manuscript_markers
        )
    passed = bool(
        summary.get("status")
        == "complete_loading_branch_geometry_transport_interplay"
        and summary.get("loading_branch_design_complete") is True
        and int(summary.get("completed_case_count", 0)) == 5
        and int(summary.get("expected_case_count", 0)) == 5
        and len(table) == 5
        and table["run_id"].nunique() == 5
        and observed == expected
        and completion.get("status") == "complete"
        and upstream_sources_passed
        and hashes_passed
        and r_backend_passed
        and loading_shape_passed
        and manuscript_passed
    )
    return {
        "name": "loading_branch_geometry_interplay_complete",
        "passed": passed,
        "detail": {
            "case_count": len(table),
            "observed_size_count_pairs": sorted(observed),
            "source_hashes_passed": hashes_passed,
            "upstream_source_hashes_passed": upstream_sources_passed,
            "upstream_sources": upstream_source_rows,
            "r_only_terminal_figure_passed": r_backend_passed,
            "r_loading_shape_validation_passed": bool(
                r_validation.get("all_loading_shape_checks_passed") is True
            ),
            "summary_status": summary.get("status"),
            "loading_shape_values_recomputed": loading_shape_passed,
            "manuscript_five_case_synthesis_present": manuscript_passed,
        },
    }


def check_manuscript(path: Path) -> list[dict[str, object]]:
    """Reject legacy figures, placeholders, unclear terms, and known overclaims."""
    if not path.exists():
        return [{"name": "manuscript_exists", "passed": False, "detail": str(path)}]
    try:
        text = expanded_latex_source(path)
    except (OSError, ValueError) as error:
        return [
            {
                "name": "manuscript_inputs_resolved",
                "passed": False,
                "detail": str(error),
            }
        ]
    # LaTeX source may wrap a hyphenated compound across lines. Normalize that
    # layout-only distinction before evaluating required scientific wording.
    normalized_text = re.sub(r"-\s*\n\s*", "-", text)
    compact_text = re.sub(r"\s+", " ", normalized_text)
    compact_lower = compact_text.lower()
    uncommented_text = re.sub(r"(?m)(?<!\\)%.*$", "", text)
    narrative_text = re.sub(
        r"\\begin\{(?:figure|table)\*?\}.*?\\end\{(?:figure|table)\*?\}",
        " ",
        uncommented_text,
        flags=re.DOTALL,
    )
    referenced_labels: set[str] = set()
    for reference_group in re.findall(
        r"\\(?:ref|pageref|autoref|cref|Cref)\*?\{([^}]+)\}", narrative_text
    ):
        referenced_labels.update(
            label.strip() for label in reference_group.split(",") if label.strip()
        )
    figure_labels = sorted(
        set(re.findall(r"\\label\{(fig:[^}]+)\}", uncommented_text))
    )
    table_labels = sorted(
        set(re.findall(r"\\label\{(tab:[^}]+)\}", uncommented_text))
    )
    missing_figure_references = sorted(set(figure_labels) - referenced_labels)
    missing_table_references = sorted(set(table_labels) - referenced_labels)
    checks = [
        {"name": f"manuscript_absent_{name}", "passed": token.lower() not in text.lower(), "detail": token}
        for name, token in FORBIDDEN_TEXT.items()
    ]
    checks.extend(
        (
            {
                "name": "manuscript_reporting_figure_references_complete",
                "passed": bool(figure_labels) and not missing_figure_references,
                "detail": {
                    "figure_count": len(figure_labels),
                    "missing_references": missing_figure_references,
                },
            },
            {
                "name": "manuscript_reporting_table_references_complete",
                "passed": bool(table_labels) and not missing_table_references,
                "detail": {
                    "table_count": len(table_labels),
                    "missing_references": missing_table_references,
                },
            },
        )
    )
    absolute_transport_threshold_phrases = (
        "any-particle penetration threshold",
        r"1\% \btc threshold",
        "near-threshold penetration",
        "low-load threshold scan",
        "critical size range",
    )
    checks.append(
        {
            "name": "manuscript_absent_absolute_transport_threshold_phrases",
            "passed": not any(
                phrase in text.lower() for phrase in absolute_transport_threshold_phrases
            ),
            "detail": list(absolute_transport_threshold_phrases),
        }
    )
    checks.extend(
        {
            "name": f"manuscript_uses_audited_macro_{name}",
            "passed": token in text,
            "detail": token,
        }
        for name, token in REQUIRED_AUDITED_MACROS.items()
    )
    checks.append(
        {
            "name": "original_title_unchanged",
            "passed": ORIGINAL_TITLE in normalized_text,
            "detail": ORIGINAL_TITLE,
        }
    )
    abstract_match = re.search(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, flags=re.DOTALL
    )
    abstract_words: list[str] = []
    if abstract_match:
        abstract_body = re.sub(r"(?m)^%.*$", "", abstract_match.group(1))
        abstract_body = re.sub(r"\\[A-Za-z]+\{?\}?", " VALUE ", abstract_body)
        abstract_words = re.findall(
            r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", abstract_body
        )
    checks.append(
        {
            "name": "abstract_word_count_at_most_250",
            "passed": abstract_match is not None and len(abstract_words) <= 250,
            "detail": {"word_count": len(abstract_words), "maximum": 250},
        }
    )
    abstract_normalized = (
        re.sub(r"\s+", " ", abstract_match.group(1)).strip().lower()
        if abstract_match is not None
        else ""
    )
    abstract_validation_phrases = (
        "six-position throat test",
        "gravity-fed packed-bed profile",
        r"$r=\rescuebenchmarkcorrelation{}$",
        r"range-normalized root-mean-square error \rescuebenchmarknrmse{}",
        r"exceeded the \rescuebenchmarknrmselimit{} limit",
    )
    checks.append(
        {
            "name": "abstract_reports_bounded_external_comparisons",
            "passed": all(
                phrase in abstract_normalized
                for phrase in abstract_validation_phrases
            ),
            "detail": list(abstract_validation_phrases),
        }
    )
    reynolds_checks = []
    for symbol, definition in (
        ("Re_f", "fine-particle Reynolds number, $Re_f="),
        ("Re_p", "bed-particle Reynolds number"),
    ):
        first_symbol = text.find(symbol)
        first_definition = text.find(definition)
        reynolds_checks.append(
            first_symbol < 0 or (first_definition >= 0 and first_definition <= first_symbol)
        )
    checks.append(
        {
            "name": "reynolds_symbols_defined_at_first_appearance",
            "passed": all(reynolds_checks),
            "detail": "Re_f and Re_p, when present, require their scale-specific full names before or at first use",
        }
    )
    keyword_match = re.search(
        r"\\begin\{keyword\}(.*?)\\end\{keyword\}", text, flags=re.DOTALL
    )
    keyword_text = (
        re.sub(r"\s+", " ", keyword_match.group(1)).strip()
        if keyword_match is not None
        else ""
    )
    checks.append(
        {
            "name": "author_approved_keywords_unchanged",
            "passed": keyword_text == ORIGINAL_KEYWORDS
            and keyword_text.count(";") == 5
            and "particle bed" not in keyword_text.lower(),
            "detail": {"observed": keyword_text, "expected": ORIGINAL_KEYWORDS},
        }
    )
    manuscript_authors = [
        re.sub(r"\s+", " ", re.sub(r"\\(?:corref|fnref)\{[^{}]*\}", "", value)).strip()
        for value in re.findall(r"\\author(?:\[[^\]]*\])?\s*\{([^{}]*(?:\\corref\{[^{}]*\})?[^{}]*)\}", text)
    ]
    credit_section = re.search(
        r"\\section\*\{CRediT authorship contribution statement\}(.*?)(?=\\section\*?\{|\\end\{document\})",
        text,
        flags=re.DOTALL,
    )
    credit_authors = (
        [
            re.sub(r"\s+", " ", match.group(1)).strip()
            for match in re.finditer(
                r"(?:^|\.\s+)([^.:]+):", credit_section.group(1).strip()
            )
        ]
        if credit_section is not None
        else []
    )
    credit_entries: list[tuple[str, list[str]]] = []
    if credit_section is not None:
        credit_body = credit_section.group(1).strip()
        entry_matches = list(re.finditer(r"(?:^|\.\s+)([^.:]+):", credit_body))
        for index, match in enumerate(entry_matches):
            roles_start = match.end()
            roles_end = (
                entry_matches[index + 1].start()
                if index + 1 < len(entry_matches)
                else len(credit_body)
            )
            roles = [
                re.sub(r"\s+", " ", role).strip(" .\n\t")
                for role in credit_body[roles_start:roles_end].split(",")
                if role.strip(" .\n\t")
            ]
            credit_entries.append(
                (re.sub(r"\s+", " ", match.group(1)).strip(), roles)
            )
    missing_credit = [name for name in manuscript_authors if name not in credit_authors]
    extra_credit = [name for name in credit_authors if name not in manuscript_authors]
    checks.append(
        {
            "name": "credit_authors_match_frontmatter",
            "passed": bool(manuscript_authors)
            and len(manuscript_authors) == len(set(manuscript_authors))
            and len(credit_authors) == len(set(credit_authors))
            and not missing_credit
            and not extra_credit,
            "detail": {
                "frontmatter": manuscript_authors,
                "credit": credit_authors,
                "missing": missing_credit,
                "extras": extra_credit,
            },
        }
    )
    allowed_credit_roles = {
        re.sub(r"\s+", " ", role.replace("\u2013", "--").replace("\u2014", "--")).casefold()
        for role in STANDARD_CREDIT_ROLES
    }
    invalid_credit_roles = [
        {"author": author, "role": role}
        for author, roles in credit_entries
        for role in roles
        if re.sub(
            r"\s+", " ", role.replace("\u2013", "--").replace("\u2014", "--")
        ).casefold()
        not in allowed_credit_roles
    ]
    checks.append(
        {
            "name": "credit_roles_use_standard_taxonomy",
            "passed": bool(credit_entries) and not invalid_credit_roles,
            "detail": {
                "invalid": invalid_credit_roles,
                "allowed": sorted(STANDARD_CREDIT_ROLES),
            },
        }
    )
    checks.append(
        {
            "name": "physical_outlet_defined",
            "passed": all(
                phrase in text.lower()
                for phrase in (
                    "downstream observation buffer",
                    "open x-high boundary",
                    "no granular contact wall",
                )
            )
            and "45" in text
            and "50" in text,
            "detail": "physical outlet, downstream observation buffer, and nonreflecting x-high removal",
        }
    )
    checks.append(
        {
            "name": "unique_removal_inference_scope_present",
            "passed": all(
                phrase in compact_lower
                for phrase in (
                    "x-high is the unique particle-removal direction",
                    "without this proof, a disappearing id is not interpreted as downstream passage",
                    "the analyser stops with an error",
                )
            ),
            "detail": (
                "disappearing IDs require manuscript-visible proof that x-high "
                "is the sole removal direction"
            ),
        }
    )
    checks.append(
        {
            "name": "fdw_velocity_scale_identity_present",
            "passed": "f_d/w=u_g/(g\\tau_p)" in re.sub(r"\s+", "", text).lower()
            and "acquired under gravity over one axial stokes relaxation time"
            in compact_lower
            and "terminal stokes settling speed only when" in compact_lower
            and "full-vector force" in compact_lower
            and "not a new force law" in compact_lower,
            "detail": (
                "Fd/W = ug/(g tau_p); g tau_p is a gravity-over-relaxation "
                "scale and is terminal only under full-vector Stokes damping"
            ),
        }
    )
    checks.append(
        {
            "name": "literature_gap_narrowly_positioned",
            "passed": all(
                phrase in compact_lower
                for phrase in (
                    "packed-bed fine-particle transport is not a new problem",
                    "cannot by themselves constitute the contribution of another parameter scan",
                    "the unresolved issue addressed here is narrower",
                    "an outlet breakthrough curve and a bed-scale structural metric answer different questions",
                )
            ),
            "detail": (
                "Introduction must concede established size/forcing/clogging results "
                "and state the narrower co-measured-observable gap"
            ),
        }
    )
    checks.append(
        {
            "name": "literature_positioning_table_present",
            "passed": all(
                phrase in compact_lower
                for phrase in (
                    r"\label{tab:literature-positioning}",
                    "updraft packed-bed experiments",
                    "coupled packed-bed calculations",
                    "pore-resolved clogging studies",
                    "packed-bed geometry studies",
                    "present controlled study",
                    "particle-id first passage",
                    "axial-porosity-only resistance estimates",
                    "controlling packing, release, criterion and observation window",
                    "scope comparison rather than a priority claim",
                )
            ),
            "detail": (
                "representative prior outputs and the matched present observables "
                "must be compared without an absolute priority claim"
            ),
        }
    )
    checks.append(
        {
            "name": "numerical_design_table_present",
            "passed": all(
                phrase in compact_lower
                for phrase in (
                    r"\label{tab:numerical-design}",
                    "factorial transport matrix",
                    "packing transfer",
                    "release stochasticity",
                    "observation window",
                    "model form",
                    "loading and numerical ct",
                    "25+6+4",
                    "does not treat saved times or individual fine particles as additional independent simulations",
                )
            ),
            "detail": (
                "Methods separates the 35-trajectory factorial/realization design "
                "from model-form and numerical-CT branches and states the independent unit"
            ),
        }
    )
    checks.append(
        {
            "name": "validation_evidence_hierarchy_present",
            "passed": all(
                phrase in compact_lower
                for phrase in (
                    "analytical force, contact and voxel calculations passed their numerical tests",
                    "single-orifice comparison reproduced the ensemble passage time scale",
                    "release-position ordering was weak",
                    "did not meet the specified profile-amplitude criterion",
                    "do not validate the absolute gas-swept",
                )
            ),
            "detail": (
                "Results distinguishes implementation, component, external and "
                "model-form evidence without claiming absolute BTC validation"
            ),
        }
    )
    checks.append(
        {
            "name": "confined_bed_cross_section_defined",
            "passed": "highest bed-particle surface" in text.lower()
            and "1" in text
            and "prevents an unintended freeboard bypass" in text.lower()
            and "does not define the physical top" in text.lower(),
            "detail": "physical top wall closes the occupied bed; data box is only a buffer",
        }
    )
    checks.append(
        {
            "name": "top_wall_boundary_diagnostic_defined",
            "passed": "surface-to-wall clearance" in compact_lower
            and "fraction of outlet-crossing particles" in compact_lower
            and "wall-adjacent layer" in compact_lower
            and "upstream of the physical outlet" in compact_lower,
            "detail": "particle-level top-wall proximity is defined and bounded",
        }
    )
    checks.append(
        {
            "name": "first_passage_common_rmst_horizon_defined",
            "passed": "same case-specific observation horizon" in compact_lower
            and "unequal integration limits" in compact_lower,
            "detail": "interval-endpoint RMST estimates must share one observation horizon",
        }
    )
    checks.append(
        {
            "name": "common_age_landmark_predeclared_physical_scale",
            "passed": "one third of the nominal" in compact_lower
            and r"\si{15}{ms}" in compact_lower
            and "carrier traverse time" in compact_lower
            and (
                "rather than fitting the landmark to an observed outlet time"
                in compact_lower
                or "it was not fitted to an observed outlet time" in compact_lower
            ),
            "detail": "the 5 ms early-path landmark is fixed relative to the fastest carrier traverse scale",
        }
    )
    checks.append(
        {
            "name": "voxel_grid_respects_physical_top_wall",
            "passed": "only voxels whose centres lie strictly inside the physical domain"
            in compact_lower
            and "artificial void layer above the physical top wall" in compact_lower,
            "detail": "voxel shape cannot create a ceiling-rounded void layer above the lid",
        }
    )
    checks.append(
        {
            "name": "bed_proximity_diagnostic_defined",
            "passed": "nearest bed-particle surface clearance" in compact_lower
            and "sampled bed proximity" in compact_lower
            and "lower-bound exposure diagnostics" in compact_lower
            and (
                "rather than collision frequencies or contact durations" in compact_lower
                or "not interpreted as collision frequencies or contact durations"
                in compact_lower
            ),
            "detail": "saved-frame steric exposure is defined without claiming continuous contact history",
        }
    )
    checks.append(
        {
            "name": "time_step_evidence_present",
            "passed": "5e-10" in text and "Rayleigh" in text,
            "detail": "formal dt and minimum-particle Rayleigh audit",
        }
    )
    checks.extend(
        [
            {
                "name": "specific_research_question_present",
                "passed": "first measurable outlet signal" in compact_lower
                and (
                    "still-connected pore network" in compact_lower
                    or "still traverse a connected pore network" in compact_lower
                    or (
                        "inlet-to-outlet pore path remains connected" in compact_lower
                        and (
                            "geometry-derived resistance change remains small"
                            in compact_lower
                            or "axial-porosity-only resistance estimate remains small"
                            in compact_lower
                        )
                    )
                )
                and (
                    "this study addresses three questions" in compact_lower
                    or "these correspond to three questions" in compact_lower
                ),
                "detail": "explicit question separating first outlet signal from structural failure",
            },
            {
                "name": "ct_resolution_envelope_method_defined",
                "passed": "two resolution-envelope cases" in compact_lower
                and "maximum intended fine-solid-volume proxy" in compact_lower
                and "highest-loading case at the smallest reconstructed fine-particle diameter"
                in compact_lower
                and "convergence for a larger particle cannot establish voxel resolution for a smaller particle"
                in compact_lower,
                "detail": "CT convergence covers both obstruction magnitude and least-resolved particle size",
            },
            {
                "name": "ct_snapshot_occupancy_scope_present",
                "passed": "finite-window occupancy snapshot" in compact_lower
                and "does not by itself classify particles as permanently deposited or mechanically bridged"
                in compact_lower,
                "detail": "terminal voxel occupancy is not mislabeled as permanent deposition or bridging",
            },
            {
                "name": "ct_euler_definition_and_scope_present",
                "passed": r"$\chi=\beta_0-\beta_1+\beta_2$" in text
                and "connected void components, independent loops and enclosed void cavities"
                in compact_lower
                and "sensitive to voxel resolution" in compact_lower
                and "not used alone to infer a clogging transition" in compact_lower,
                "detail": (
                    "the 3D pore Euler characteristic is physically defined and cannot "
                    "be used without the declared resolution comparison"
                ),
            },
            {
                "name": "li4sio4_case_study_scope_present",
                "passed": "representative mechanically stiff ceramic packed bed" in compact_lower
                and (
                    "rather than as the scope-defining application" in compact_lower
                    or "rather than a condition unique" in compact_lower
                )
                and "density and stiffness still enter" in compact_lower
                and (
                    "fine-particle inertia" in compact_lower
                    or "particle inertia" in compact_lower
                )
                and "transfer to another powder therefore requires comparable geometry"
                in compact_lower
                and "not implied by replacing the material name alone" in compact_lower,
                "detail": (
                    "Li4SiO4 is a reproducible ceramic case; transfer requires matched "
                    "geometry and dimensionless transport/contact regimes"
                ),
            },
            {
                "name": "operational_btc_criterion_scope_present",
                "passed": (
                    (
                        "used only as an operational reporting criterion" in compact_lower
                        and "not treated as a universal physical threshold" in compact_lower
                        and "central count-based reporting level" in compact_lower
                    )
                    or (
                        "secondary finite-count reporting markers" in compact_lower
                        and "factor-of-two sensitivity range" in compact_lower
                        and "neither physical thresholds nor experimental detection limits"
                        in compact_lower
                    )
                )
                and "experimental detection limit" in compact_lower
                and "15, 30 and 60 crossings" in text
                and r"$\mathit{btc}(t_{\mathrm{obs}})$" in compact_lower
                and "critical particle-size ratio" in compact_lower
                and "change point in the underlying transport process" in compact_lower,
                "detail": (
                    "0.5%, 1%, and 2% BTC reporting levels have particle-count, "
                    "observation-time, non-critical-size and non-change-point scope"
                ),
            },
            {
                "name": "manuscript_reporting_sensitivity_figure_present",
                "passed": (
                    (
                        "paper1_rescue_fig5_reporting_sensitivity.pdf" in text
                        or "open_outlet_reporting_sensitivity.pdf" in text
                    )
                    and "right censoring at the run endpoint" in compact_lower
                    and "reporting markers, not critical thresholds"
                    in compact_lower
                ),
                "detail": (
                    "the main manuscript directly plots observation-window and "
                    "count-level sensitivity with right censoring"
                ),
            },
            {
                "name": "finite_observation_window_scope_present",
                "passed": "should not be interpreted as permanently non-penetrating" in compact_lower
                and "should not be interpreted as asymptotic outlet fluxes" in compact_lower,
                "detail": "finite-window outcomes are not permanent retention or asymptotic flux",
            },
            {
                "name": "fractional_tail_identifiability_scope_present",
                "passed": all(
                    phrase in compact_lower
                    for phrase in (
                        "not for asymptotic tail-order identification",
                        "no fractional transport order or power-law residence-time exponent is fitted",
                        "longer pulse-response records",
                        "stability across nested terminal windows",
                        "competing classical or tempered-tail models",
                    )
                ),
                "detail": (
                    "finite first-passage windows are not used to identify a "
                    "fractional order or asymptotic residence-time law"
                ),
            },
            {
                "name": "mechanism_evidence_chain_table_present",
                "passed": all(
                    phrase in compact_lower
                    for phrase in (
                        r"\label{tab:mechanism-evidence-chain}",
                        "h1: static access is insufficient",
                        "equal-volume size pair across three independent beds",
                        "h2: $f_d/w$ must predict beyond its fitting cases",
                        "near-equal-$f_d/w$ pairs",
                        (
                            "h3: outlet release and resolved structure are distinct"
                            if "h3: outlet release and resolved structure are distinct"
                            in compact_lower
                            else "h3: outlet release and resolved structural response are distinct observables"
                        ),
                        "serial selection replaced a single pore-throat cutoff",
                        "outlet and structural responses require paired monitoring",
                    )
                ),
                "detail": (
                    "Results map H1--H3 to discriminating comparisons, quantitative "
                    "observations and bounded mechanism interpretations"
                ),
            },
            {
                "name": "serial_dynamic_selection_engineering_implication_present",
                "passed": (
                    all(
                        phrase in compact_lower
                        for phrase in (
                            "cannot by itself define a breakthrough limit",
                            "inlet-route utilization",
                            "contact-induced deflection",
                            "available residence time",
                            "successive transport stages",
                            "before a bed-scale structural response is interpreted",
                        )
                    )
                    or all(
                        phrase in compact_lower
                        for phrase in (
                            "cannot by itself define a breakthrough limit",
                            "inlet-route utilization",
                            "contact-induced deflection",
                            "available residence time",
                            "serial pore-path selection",
                            "resolved structural response",
                        )
                    )
                )
                and r"0.9118\pm0.0130" in text
                and r"0.1030\pm0.0285" in text,
                "detail": (
                    "the manuscript distinguishes serial size selection from the "
                    "interpretation of a bed-scale structural response and states its "
                    "design consequence"
                ),
            },
            {
                "name": "engineering_four_state_framework_present",
                "passed": any(
                    phrase in compact_lower
                    for phrase in (
                        "four-state operating interpretation",
                        "conditional four-state interpretation",
                        "four conditional operating states",
                        "four-state monitoring interpretation",
                        "four monitoring states",
                    )
                )
                and "downstream capture or emission control" in compact_lower
                and (
                    (
                        "inspect bed occupation" in compact_lower
                        and "pressure or permeability evidence before flow restoration"
                        in compact_lower
                    )
                    or (
                        "deposit inspection" in compact_lower
                        and "when supported by pressure or permeability, flow restoration"
                        in compact_lower
                    )
                )
                and "prioritize deposit removal or flow restoration"
                not in compact_lower
                and (
                    "equipment-specific action levels" in compact_lower
                    or "equipment-specific level" in compact_lower
                )
                and r"\label{tab:operational-four-state}" in text
                and (
                    "retention failure and flow-capacity deterioration jointly"
                    in compact_lower
                    or "treat both responses jointly" in compact_lower
                ),
                "detail": "a formal conditional release/degradation decision table maps four states to paired monitoring actions without invented limits",
            },
            {
                "name": "particle_level_pseudoreplication_disclaimer_present",
                "passed": "particle outcomes within a realization are correlated" in compact_lower
                and "do not represent independent-particle or ensemble uncertainty" in compact_lower
                and "leave-one-case-out" in compact_lower
                and "independent b501 and b601 packed beds" in compact_lower,
                "detail": "particle counts are not treated as independent replicates; generalization uses case, grouped-level, and independent-bed tests",
            },
            {
                "name": "component_validation_coverage_table_present",
                "passed": "tab:validation-coverage" in text
                and "evidence level and interpretation scope for each component of the controlled dem model" in compact_lower
                and "analytical verification" in compact_lower
                and "numerical component verification" in compact_lower
                and "component experiment" in compact_lower
                and "finite-window external comparison" in compact_lower
                and "contextual experiment" in compact_lower
                and "resolved gas phase" in compact_lower
                and "not provided in the present study" in compact_lower
                and "no validation claim" in compact_lower,
                "detail": "component evidence and unresolved gas-phase boundary are tabulated",
            },
            {
                "name": "controlled_model_scope_table_present",
                "passed": "tab:model-scope" in text
                and "controlled-model scope, excluded physics" in text.lower()
                and "interpretation that is not supported" in text.lower()
                and "required extension or sensitivity evidence" in text.lower()
                and "permanent retention, asymptotic outlet flux" in text.lower(),
                "detail": "each controlled simplification is paired with excluded claims and required extension evidence",
            },
            {
                "name": "paired_model_sensitivity_table_present",
                "passed": r"\label{tab:model-form-sensitivity}" in text
                and "paired tests of three controlled model simplifications" in compact_lower
                and "schiller--naumann for axial stokes" in compact_lower
                and "full-vector for axial stokes" in compact_lower
                and "dynamic for frozen bed" in compact_lower
                and "predeclared bounds" in compact_lower
                and "95th-percentile and individual bed-particle" in compact_lower,
                "detail": (
                    "the final main text reports all three paired model replacements, "
                    "their predeclared BTC/RMST comparison, and dynamic-bed motion"
                ),
            },
            {
                "name": "model_form_common_age_mechanism_figure_present",
                "passed": (
                    "paper1_rescue_fig10_model_form_sensitivity.pdf" in text
                    or "terminal_model_form_sensitivity.pdf" in text
                )
                and (
                    "common-age paired differences" in compact_lower
                    or "common saved particle age" in compact_lower
                    or "common 5 ms post-release landmark" in compact_lower
                )
                and "axial advance" in compact_lower
                and (
                    "transverse/axial path" in compact_lower
                    or "transverse-to-axial path" in compact_lower
                )
                and (
                    "bed proximity" in compact_lower
                    or "bed-proximity" in compact_lower
                )
                and (
                    "paired-particle intervals" in compact_lower
                    or "descriptive paired-id 2.5--97.5\\% resampling bands"
                    in compact_lower
                    or "within-case finite-particle variation" in compact_lower
                )
                and "independent-particle" in compact_lower
                and "independent-bed" in compact_lower
                and "population uncertainty" in compact_lower,
                "detail": (
                    "Figure 10 reports the three paired common-age trajectory mechanisms "
                    "and distinguishes within-case particle intervals from bed uncertainty"
                ),
            },
            {
                "name": "stagewise_size_discrimination_defined",
                "passed": r"\label{eq:cumulative-size-discrimination}" in text
                and r"\label{eq:stagewise-size-discrimination}" in text
                and r"S_0^{(s)}=S_0^{(l)}=1" in text
                and r"\Delta\Lambda_j=\Lambda_j-\Lambda_{j-1}" in text
                and r"\sum_{j=1}^{m}w_j=1" in text
                and "zero survival is reported by its particle count" in compact_lower,
                "detail": (
                    "serial size selection has an explicit cumulative, incremental "
                    "and additive definition with a zero-count boundary"
                ),
            },
            {
                "name": "pore_structure_dem_section_present",
                "passed": "fig:rescue-pore-accessibility" in text
                and "central $y$-plane sphere intersection" in compact_lower
                and (
                    "accepted dem coordinates" in compact_lower
                    or "accepted dem bed" in compact_lower
                )
                and (
                    "cumulative bulk delaunay throat-diameter distribution" in compact_lower
                    or "cumulative bulk throat-diameter distribution" in compact_lower
                ),
                "detail": "Figure 1 must show accepted-coordinate bed geometry as well as Delaunay statistics",
            },
            {
                "name": "delaunay_external_scale_comparison_bounded",
                "passed": (
                    r"\RescueDelaunayPOneThroatDiameter" in text
                    or "first-percentile geometric throat diameter was $0.1398d_p$"
                    in compact_lower
                )
                and (
                    (
                        "apparatus-specific critical diameter ratio of 0.11--0.12"
                        in compact_lower
                        and "external structural-scale consistency check" in compact_lower
                        and "does not validate the present gas-swept" in compact_lower
                    )
                    or (
                        "apparatus-specific $d_f/d_p=0.11$--0.12 range"
                        in compact_lower
                        and "neither validates gas-swept" in compact_lower
                        and "nor defines a universal threshold" in compact_lower
                    )
                ),
                "detail": (
                    "experimental diameter-ratio agreement is limited to a structural "
                    "scale check and is not presented as BTC validation"
                ),
            },
        ]
    )
    checks.append(
        {
            "name": "published_benchmark_scope_present",
            "passed": "Kikuchi" in text and "gravity" in text.lower() and "gas-solid coupling" in text.lower(),
            "detail": "independent gravity-driven dispersion benchmark and its non-coupling boundary",
        }
    )
    checks.append(
        {
            "name": "finite_re_sensitivity_scope_present",
            "passed": "Schiller--Naumann" in text and "sensitivity" in text.lower(),
            "detail": "finite-Re drag-law sensitivity and common-window comparison",
        }
    )
    checks.append(
        {
            "name": "carrier_velocity_scope_present",
            "passed": "prescribed spatially uniform axial carrier velocity" in compact_lower
            and "not a dem-resolved pore velocity" in compact_lower
            and "superficial-to-interstitial" in compact_lower
            and "cannot be transferred directly" in compact_lower
            and "experimental superficial velocity" in compact_lower
            and "no ergun pressure-drop estimate is used to validate or calibrate" in compact_lower,
            "detail": "prescribed carrier velocity is separated from superficial and local pore velocity and is not calibrated by an Ergun estimate",
        }
    )
    checks.append(
        {
            "name": "vector_stokes_sensitivity_scope_present",
            "passed": "full one-way stokes vector" in compact_lower
            and "transverse viscous damping" in compact_lower
            and "full-vector force must replace it" in compact_lower,
            "detail": "axial-component approximation has a predeclared full-vector falsification test",
        }
    )
    checks.append(
        {
            "name": "dynamic_bed_sensitivity_scope_present",
            "passed": "frozen-skeleton assumption is tested" in compact_lower
            and "bed-particle rms" in compact_lower
            and "requires a dynamic-bed treatment" in compact_lower,
            "detail": "frozen-bed approximation has a predeclared gas-swept dynamic-bed falsification test",
        }
    )
    return checks


def check_equal_volume_independent_ct(
    path: Path, manuscript: Path
) -> list[dict[str, object]]:
    """Require the completed three-bed equal-volume numerical-CT comparison."""
    names = (
        "equal_volume_independent_ct_three_beds_complete",
        "equal_volume_independent_ct_response_ratios_valid",
        "equal_volume_independent_ct_provenance_hashes_match",
        "equal_volume_independent_ct_publication_exports_complete",
        "manuscript_uses_equal_volume_independent_ct",
    )
    if not path.exists():
        return pending_source_checks(path, names[0], names[1:])
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        ratio_statistics = data.get("paired_ratio_statistics", {})
        expected_ratios = {
            "small_to_large_in_bed_supplied_volume_fraction_ratio",
            "small_to_large_connectivity_loss_ratio",
            "small_to_large_kozeny_carman_resistance_increase_ratio",
            "small_to_large_porosity_loss_x90_m_ratio",
        }
        ratio_valid = set(ratio_statistics) == expected_ratios
        for record in ratio_statistics.values():
            values = np.asarray(
                [
                    record.get("minimum", np.nan),
                    record.get("mean", np.nan),
                    record.get("maximum", np.nan),
                    record.get("sample_standard_deviation", np.nan),
                ],
                dtype=float,
            )
            ratio_valid = bool(
                ratio_valid
                and np.isfinite(values).all()
                and values[0] > 1.0
                and values[0] <= values[1] <= values[2]
                and values[3] >= 0.0
            )

        mismatches: list[str] = []
        source_files = data.get("source_files", {})
        for name, record in source_files.items():
            source = resolve_recorded_file(
                record.get("path", ""),
                context=path,
            )
            if not source.is_file():
                mismatches.append(f"source:{name}:missing")
            elif is_unmaterialized_cloud_file(source):
                mismatches.append(f"source:{name}:not_materialized")
            elif hashlib.sha256(source.read_bytes()).hexdigest() != str(
                record.get("sha256", "")
            ):
                mismatches.append(f"source:{name}:sha256")
        raw_root = path.parents[1] / "raw_inputs"
        raw_files = data.get("raw_input_files", {})
        for relative, expected in raw_files.items():
            source = raw_root / str(relative)
            if not source.is_file():
                mismatches.append(f"raw:{relative}:missing")
            elif is_unmaterialized_cloud_file(source):
                mismatches.append(f"raw:{relative}:not_materialized")
            elif hashlib.sha256(source.read_bytes()).hexdigest() != str(expected):
                mismatches.append(f"raw:{relative}:sha256")
        raw_mismatches = [item for item in mismatches if item.startswith("raw:")]
        source_declarations_valid = bool(
            len(source_files) == 6
            and all(
                len(str(record.get("sha256", ""))) == 64
                for record in source_files.values()
            )
        )
        provenance_passed = bool(
            source_declarations_valid
            and len(raw_files) == 13
            and not raw_mismatches
        )

        invalid_exports: list[str] = []
        for stem in (
            "equal_volume_independent_ct",
            "equal_volume_connected_void_decomposition",
        ):
            figure_base = path.parent / stem
            for suffix in (".pdf", ".eps", ".png", ".tiff"):
                figure = figure_base.with_suffix(suffix)
                if not figure.exists() or figure.stat().st_size <= 1000:
                    invalid_exports.append(f"{figure}:missing_or_small")
                    continue
                if is_unmaterialized_cloud_file(figure):
                    invalid_exports.append(f"{figure}:not_materialized")
                    continue
                if suffix == ".eps" and not figure.read_bytes()[:16].startswith(b"%!PS-Adobe"):
                    invalid_exports.append(f"{figure}:invalid_eps_header")
                if suffix == ".tiff":
                    with Image.open(figure) as image:
                        dpi = image.info.get("dpi", (0.0, 0.0))
                        if image.format != "TIFF" or min(float(dpi[0]), float(dpi[1])) < 499.0:
                            invalid_exports.append(f"{figure}:format={image.format},dpi={dpi}")

        text = re.sub(r"\s+", " ", expanded_latex_source(manuscript))
        manuscript_passed = bool(
            (
                "equal_volume_independent_ct.pdf" in text
                or "paper1_rescue_fig6b_equal_volume_ct.pdf" in text
            )
            and (
                "2.445--3.253" in text
                or "\\RescueEqualVolumeCTInBedRatioMin" in text
            )
            and (
                "2.579--3.436" in text
                or "\\RescueEqualVolumeCTConnectivityRatioMin" in text
            )
            and (
                "3.351--6.316" in text
                or "\\RescueEqualVolumeCTResistanceRatioMin" in text
            )
            and "not a solved pressure drop" in text
            and "not population confidence intervals" in text
            and (
                "equal_volume_connected_void_decomposition.pdf" in text
                or "direct occupation contributed" in text.lower()
            )
            and (
                "99.67--99.92\\%" in text
                or "\\RescueEqualVolumeCTDirectOccupationPercentMin" in text
            )
            and (
                "0.08--0.33\\%" in text
                or "\\RescueEqualVolumeCTIsolatedVoidPercentMin" in text
            )
        )
        common_detail = {
            "bed_count": data.get("bed_count"),
            "bed_seeds": data.get("bed_seeds"),
            "same_direction": data.get("all_beds_same_response_direction"),
            "ratio_keys": sorted(ratio_statistics),
        }
        return [
            {
                "name": names[0],
                "passed": bool(
                    data.get("bed_count") == 3
                    and data.get("bed_seeds") == [401, 501, 601]
                    and data.get("all_beds_same_response_direction") is True
                ),
                "detail": common_detail,
            },
            {"name": names[1], "passed": ratio_valid, "detail": common_detail},
            {
                "name": names[2],
                "passed": provenance_passed,
                "detail": {
                    "source_files": len(source_files),
                    "raw_input_files": len(raw_files),
                    "mismatches": mismatches,
                    "raw_mismatches": raw_mismatches,
                    "source_declarations_valid": source_declarations_valid,
                },
            },
            {
                "name": names[3],
                "passed": not invalid_exports,
                "detail": {"invalid": invalid_exports},
            },
            {
                "name": names[4],
                "passed": manuscript_passed,
                "detail": "three-bed ratios, figure and interpretation boundary",
            },
        ]
    except (json.JSONDecodeError, OSError, TypeError, ValueError) as error:
        return [
            {"name": name, "passed": False, "detail": str(error)} for name in names
        ]


def check_frozen_bed_performance_audit(path: Path) -> list[dict[str, object]]:
    """Require a state-equivalent A/B audit for frozen bed-bed exclusion."""
    if not path.exists():
        return [{"name": "frozen_bed_exclusion_audit_exists", "passed": False, "detail": str(path)}]
    data = json.loads(path.read_text(encoding="utf-8"))
    equivalent = bool(data.get("equivalent_within_tolerance", False))
    speedup = float(data.get("speedup", float("nan")))
    return [
        {
            "name": "frozen_bed_exclusion_state_equivalent",
            "passed": equivalent,
            "detail": {
                "bed_dx_max_m": data.get("bed_max_abs_position_difference_m"),
                "fine_dx_max_m": data.get("fine_max_abs_position_difference_m"),
            },
        },
        {
            "name": "frozen_bed_exclusion_speedup_measured",
            "passed": bool(np.isfinite(speedup) and speedup > 1.0),
            "detail": speedup,
        },
    ]


def check_frozen_bed_immutability(path: Path) -> list[dict[str, object]]:
    """Require exact type-1 immutability over all 35 formal runs."""
    if not path.exists():
        return [{"name": "frozen_bed_immutability_audit_exists", "passed": False, "detail": str(path)}]
    data = json.loads(path.read_text(encoding="utf-8"))
    passed = bool(
        data.get("all_cases_exactly_immutable") is True
        and int(data.get("case_count", 0)) == 35
        and int(data.get("passed_case_count", 0)) == 35
        and float(data.get("maximum_bed_displacement_m", float("nan"))) == 0.0
        and float(data.get("maximum_bed_speed_m_s", float("nan"))) == 0.0
    )
    return [
        {
            "name": "frozen_bed_exact_immutability",
            "passed": passed,
            "detail": data,
        }
    ]


def check_formal_case_gate_audit(path: Path) -> list[dict[str, object]]:
    """Require all 35 live conservation/freeze monitors to pass."""
    if not path.exists():
        return pending_source_checks(
            path,
            "formal_case_gate_audit_exists",
            (
                "all_35_formal_case_gates_passed",
                "transport_log_sequence_monotonic_35_passed",
                "transport_duplicate_executors_absent_35_passed",
            ),
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    limit = float(data.get("runtime_timestep_safety_limit", float("nan")))
    max_rayleigh = float(data.get("maximum_rayleigh_fraction", float("nan")))
    max_hertz = float(data.get("maximum_hertz_fraction", float("nan")))
    passed = bool(
        data.get("all_35_formal_case_gates_passed") is True
        and data.get("all_35_log_sequences_monotonic") is True
        and data.get("all_35_duplicate_executors_absent") is True
        and int(data.get("case_count", 0)) == 35
        and int(data.get("passed_case_count", 0)) == 35
        and np.isfinite([limit, max_rayleigh, max_hertz]).all()
        and np.isclose(limit, 0.1)
        and max_rayleigh <= limit
        and max_hertz <= limit
        and bool(data.get("maximum_rayleigh_fraction_run_id"))
        and bool(data.get("maximum_hertz_fraction_run_id"))
    )
    return [
        {"name": "all_35_formal_case_gates_passed", "passed": passed, "detail": data},
        {
            "name": "transport_log_sequence_monotonic_35_passed",
            "passed": data.get("all_35_log_sequences_monotonic") is True,
            "detail": "all 35 formal solver logs have nondecreasing thermo steps and cumulative insertion histories",
        },
        {
            "name": "transport_duplicate_executors_absent_35_passed",
            "passed": data.get("all_35_duplicate_executors_absent") is True,
            "detail": "all 35 formal case monitors report no concurrent mpirun executor in the same working directory",
        },
    ]


def check_three_regime_packing_repeat_audit(path: Path) -> dict[str, object]:
    """Require terminal integrity for the three-size by three-bed repeat set."""
    if not path.is_file():
        return {
            "name": "three_regime_packing_repeats_terminal_integrity",
            "passed": False,
            "detail": f"missing {path}",
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases", [])
    expected = {
        (size, bed)
        for size in (0.0200, 0.0225, 0.0250)
        for bed in (401, 501, 601)
    }
    observed = {
        (float(case.get("df_over_dp", -1.0)), int(case.get("bed_seed", -1)))
        for case in cases
    }
    hashes_bound = all(
        len(str(case.get("formal_case_gate_sha256", ""))) == 64
        and len(str(case.get("input_sha256", ""))) == 64
        and int(case.get("final_restart_size_bytes", 0)) > 0
        for case in cases
    )
    passed = bool(
        data.get("status")
        == "complete_three_regime_packing_repeat_terminal_audit"
        and data.get("all_terminal_integrity_checks_passed") is True
        and int(data.get("case_count", 0)) == 9
        and int(data.get("passed_case_count", 0)) == 9
        and observed == expected
        and hashes_bound
        and all(case.get("passed") is True for case in cases)
    )
    return {
        "name": "three_regime_packing_repeats_terminal_integrity",
        "passed": passed,
        "detail": {
            "path": str(path),
            "case_count": len(cases),
            "observed_size_bed_pairs": sorted(observed),
            "source_hashes_bound": hashes_bound,
            "scope": data.get("manuscript_claim_scope"),
        },
    }


def check_numerical_integrity_audit(path: Path) -> list[dict[str, object]]:
    """Require the hash-bound correction audit to pass every declared gate."""
    if not path.exists():
        return [{"name": "numerical_integrity_audit_exists", "passed": False, "detail": str(path)}]
    data = json.loads(path.read_text(encoding="utf-8"))
    gates = data.get("gates", {})
    required = {
        "former_freeze_defect_reproduced",
        "corrected_bed_exactly_immutable",
        "calibrated_effective_restitution_0p5",
        "packed_bed_timestep_converged",
        "all_35_inputs_audited",
        "all_35_neighbor_lists_audited_zero",
    }
    passed = bool(
        data.get("all_gates_passed") is True
        and set(gates) == required
        and all(gates.get(name) is True for name in required)
        and len(data.get("sources", {})) == 6
    )
    return [
        {
            "name": "numerical_integrity_correction_gates",
            "passed": passed,
            "detail": {
                "observed_gates": gates,
                "missing_gates": sorted(required.difference(gates)),
                "unexpected_gates": sorted(set(gates).difference(required)),
                "source_count": len(data.get("sources", {})),
                "required_source_count": 6,
            },
        }
    ]


def audit_transport_campaign_design(frame: pd.DataFrame) -> dict[str, object]:
    """Verify that 35 rows encode the predeclared matrix and repeat structure."""
    required = {
        "run_id", "case_dir", "df_over_dp", "gas_velocity_m_s", "bed_seed",
        "release_seed", "observation_time_s", "groups",
    }
    missing = required.difference(frame.columns)
    if missing:
        return {"passed": False, "missing_columns": sorted(missing)}

    def tagged(name: str) -> pd.DataFrame:
        return frame[
            frame["groups"].astype(str).str.split(";").apply(lambda tags: name in tags)
        ]

    ratios = {0.0175, 0.02, 0.0225, 0.025, 0.03}
    velocities = {1.0, 1.5, 2.0, 2.5, 3.0}
    baseline = tagged("baseline_matrix")
    release = tagged("release_seed")
    windows = tagged("observation_window")
    packing = tagged("packing_seed")
    physical_columns = [
        "df_over_dp", "gas_velocity_m_s", "bed_seed", "release_seed",
        "observation_time_s",
    ]
    checks = {
        "rows_35": len(frame) == 35,
        "unique_run_ids_35": frame["run_id"].nunique() == 35,
        "unique_case_dirs_35": frame["case_dir"].nunique() == 35,
        "unique_physical_combinations_35": not frame.duplicated(physical_columns).any(),
        "baseline_cartesian_25": (
            len(baseline) == 25
            and set(baseline["df_over_dp"].astype(float)) == ratios
            and set(baseline["gas_velocity_m_s"].astype(float)) == velocities
            and set(zip(baseline["df_over_dp"].astype(float), baseline["gas_velocity_m_s"].astype(float)))
            == {(ratio, velocity) for ratio in ratios for velocity in velocities}
            and baseline["bed_seed"].eq(401).all()
            and baseline["release_seed"].eq(401).all()
            and baseline["observation_time_s"].ge(0.04).all()
        ),
        "release_realizations_5": (
            len(release) == 5
            and set(release["release_seed"].astype(int)) == {401, 501, 601, 701, 801}
            and release["df_over_dp"].eq(0.0225).all()
            and release["gas_velocity_m_s"].eq(2.0).all()
            and release["bed_seed"].eq(401).all()
            and release["observation_time_s"].ge(0.04).all()
        ),
        "observation_window_trajectories_3": (
            len(windows) == 3
            and set(windows["release_seed"].astype(int)) == {401, 501, 601}
            and windows["observation_time_s"].eq(0.12).all()
            and windows["df_over_dp"].eq(0.0225).all()
            and windows["gas_velocity_m_s"].eq(2.0).all()
            and windows["bed_seed"].eq(401).all()
        ),
        "packing_realizations_3x3": (
            len(packing) == 9
            and set(zip(packing["df_over_dp"].astype(float), packing["bed_seed"].astype(int)))
            == {(ratio, seed) for ratio in {0.02, 0.0225, 0.025} for seed in {401, 501, 601}}
            and packing["gas_velocity_m_s"].eq(2.0).all()
            and packing["release_seed"].eq(401).all()
            and packing["observation_time_s"].ge(0.04).all()
        ),
    }
    return {"passed": all(checks.values()), "checks": checks}


def check_transport_input_audit(path: Path) -> list[dict[str, object]]:
    """Require exact YAML/manifest mapping for all 35 formal transport inputs."""
    if not path.exists():
        return [{"name": "transport_input_audit_exists", "passed": False, "detail": str(path)}]
    frame = pd.read_csv(path)
    required = {
        "run_id",
        "numeric_mapping_passed",
        "structural_controls_passed",
        "case_input_audit_passed",
        "confined_bed_top_valid",
        "injection_region_inside_physical_cross_section",
        "injection_minimum_wall_clearance_m",
        "insertion_controls_valid",
        "input_debris_total_number",
        "expected_debris_total_number",
        "input_debris_injection_rate_s_1",
        "expected_debris_injection_rate_s_1",
        "bed_source_provenance_passed",
        "bed_data_path",
        "bed_data_sha256",
        "observed_bed_data_sha256",
        "neighbor_rebuild_check_present",
        "final_dump_steps_match_run",
        "fixed_nonperiodic_boundaries",
        "removal_direction_uniquely_xhigh",
        "open_downstream_boundary_present",
    }
    if not required.issubset(frame.columns):
        return [{"name": "transport_input_audit_columns", "passed": False, "detail": sorted(required.difference(frame.columns))}]
    passed = frame["case_input_audit_passed"].astype(str).str.lower().eq("true")
    confined = frame["confined_bed_top_valid"].astype(str).str.lower().eq("true")
    injection_inside = (
        frame["injection_region_inside_physical_cross_section"]
        .astype(str)
        .str.lower()
        .eq("true")
    )
    injection_clearance = pd.to_numeric(
        frame["injection_minimum_wall_clearance_m"], errors="coerce"
    )
    insertion_controls = frame["insertion_controls_valid"].astype(str).str.lower().eq("true")
    input_total = pd.to_numeric(frame["input_debris_total_number"], errors="coerce")
    expected_total = pd.to_numeric(frame["expected_debris_total_number"], errors="coerce")
    input_rate = pd.to_numeric(frame["input_debris_injection_rate_s_1"], errors="coerce")
    expected_rate = pd.to_numeric(
        frame["expected_debris_injection_rate_s_1"], errors="coerce"
    )
    bed_provenance = frame["bed_source_provenance_passed"].astype(str).str.lower().eq("true")
    bed_digest = frame["bed_data_sha256"].astype(str)
    observed_bed_digest = frame["observed_bed_data_sha256"].astype(str)
    accepted_bed_name = frame["bed_data_path"].astype(str).str.endswith(
        "_reequilibrated_stage2_90gpa.data"
    )
    neighbor_rebuild = (
        frame["neighbor_rebuild_check_present"].astype(str).str.lower().eq("true")
    )
    final_dump_steps_match = (
        frame["final_dump_steps_match_run"].astype(str).str.lower().eq("true")
    )
    fixed_boundaries = (
        frame["fixed_nonperiodic_boundaries"].astype(str).str.lower().eq("true")
    )
    unique_xhigh_removal = (
        frame["removal_direction_uniquely_xhigh"]
        .astype(str)
        .str.lower()
        .eq("true")
    )
    open_downstream = (
        frame["open_downstream_boundary_present"]
        .astype(str)
        .str.lower()
        .eq("true")
    )
    campaign_design = audit_transport_campaign_design(frame)
    return [
        {
            "name": "transport_inputs_35_audited",
            "passed": len(frame) == 35,
            "detail": f"{len(frame)}/35 materialized inputs",
        },
        {
            "name": "transport_campaign_design_predeclared_passed",
            "passed": bool(campaign_design["passed"]),
            "detail": campaign_design,
        },
        {
            "name": "transport_input_mapping_all_passed",
            "passed": bool(len(frame) == 35 and passed.all()),
            "detail": f"{int(passed.sum())}/{len(frame)} passed",
        },
        {
            "name": "transport_neighbor_rebuild_check_35_passed",
            "passed": bool(len(frame) == 35 and neighbor_rebuild.all()),
            "detail": f"{int(neighbor_rebuild.sum())}/{len(frame)} use delay 0 every 1 check yes",
        },
        {
            "name": "transport_final_dump_steps_match_run_35_passed",
            "passed": bool(len(frame) == 35 and final_dump_steps_match.all()),
            "detail": (
                f"{int(final_dump_steps_match.sum())}/{len(frame)} final all/type2 "
                "dump labels equal the unique run step"
            ),
        },
        {
            "name": "transport_unique_removal_direction_35_passed",
            "passed": bool(
                len(frame) == 35
                and fixed_boundaries.all()
                and unique_xhigh_removal.all()
                and open_downstream.all()
            ),
            "detail": (
                f"{int(unique_xhigh_removal.sum())}/{len(frame)} inputs confine "
                "x-low/y/z and leave only x-high open"
            ),
        },
        {
            "name": "transport_accepted_bed_provenance_35_passed",
            "passed": bool(
                len(frame) == 35
                and bed_provenance.all()
                and accepted_bed_name.all()
                and bed_digest.str.len().eq(64).all()
                and bed_digest.eq(observed_bed_digest).all()
            ),
            "detail": f"{int(bed_provenance.sum())}/{len(frame)} digest-matched accepted beds",
        },
        {
            "name": "transport_inputs_confined_bed_top_35_passed",
            "passed": bool(len(frame) == 35 and confined.all()),
            "detail": (
                f"{int(confined.sum())}/{len(frame)} use a packing-specific physical lid "
                "within the audited clearance bound"
            ),
        },
        {
            "name": "transport_injection_region_35_passed",
            "passed": bool(
                len(frame) == 35
                and injection_inside.all()
                and np.isfinite(injection_clearance).all()
                and (injection_clearance > 0.0).all()
            ),
            "detail": {
                "passed": f"{int(injection_inside.sum())}/{len(frame)}",
                "minimum_wall_clearance_m": (
                    float(injection_clearance.min()) if len(frame) else float("nan")
                ),
            },
        },
        {
            "name": "transport_injection_controls_35_passed",
            "passed": bool(
                len(frame) == 35
                and insertion_controls.all()
                and np.isfinite(input_total).all()
                and np.isfinite(expected_total).all()
                and np.isfinite(input_rate).all()
                and np.isfinite(expected_rate).all()
                and np.array_equal(input_total.to_numpy(), expected_total.to_numpy())
                and np.allclose(input_rate.to_numpy(), expected_rate.to_numpy(), rtol=0.0, atol=0.0)
            ),
            "detail": {
                "controls_passed": f"{int(insertion_controls.sum())}/{len(frame)}",
                "target_particle_counts": sorted(input_total.dropna().unique().tolist()),
                "injection_rates_s_1": sorted(input_rate.dropna().unique().tolist()),
            },
        },
    ]


def check_packed_bed_lid_geometry(path: Path) -> list[dict[str, object]]:
    """Require three independently reconstructed physical-lid clearances."""
    if not path.exists():
        return [{"name": "packed_bed_lid_geometry_audit_exists", "passed": False, "detail": str(path)}]
    frame = pd.read_csv(path)
    required = {
        "bed_seed",
        "bed_particle_count",
        "highest_bed_surface_m",
        "physical_lid_m",
        "lid_clearance_m",
        "minimum_fine_diameter_m",
        "clearance_over_minimum_fine_diameter",
        "particles_within_5um_of_top",
        "top5um_x_span_m",
        "top5um_y_span_m",
        "positive_clearance",
        "clearance_not_above_2um",
        "clearance_below_minimum_fine_diameter",
    }
    if not required.issubset(frame.columns):
        return [
            {
                "name": "packed_bed_lid_geometry_columns",
                "passed": False,
                "detail": sorted(required.difference(frame.columns)),
            }
        ]
    clearances = pd.to_numeric(frame["lid_clearance_m"], errors="coerce")
    ratios = pd.to_numeric(
        frame["clearance_over_minimum_fine_diameter"], errors="coerce"
    )
    booleans = frame[
        [
            "positive_clearance",
            "clearance_not_above_2um",
            "clearance_below_minimum_fine_diameter",
        ]
    ].astype(str).apply(lambda column: column.str.lower().eq("true"))
    passed = bool(
        len(frame) == 3
        and set(pd.to_numeric(frame["bed_seed"], errors="coerce")) == {401, 501, 601}
        and pd.to_numeric(frame["bed_particle_count"], errors="coerce").eq(10000).all()
        and np.isfinite(clearances.to_numpy(dtype=float)).all()
        and np.isfinite(ratios.to_numpy(dtype=float)).all()
        and booleans.all(axis=None)
    )
    return [
        {
            "name": "packed_bed_lid_geometry_3_passed",
            "passed": passed,
            "detail": {
                "beds": len(frame),
                "clearance_range_m": [float(clearances.min()), float(clearances.max())],
                "clearance_ratio_range": [float(ratios.min()), float(ratios.max())],
                "top5um_particles": pd.to_numeric(
                    frame["particles_within_5um_of_top"], errors="coerce"
                ).tolist(),
            },
        }
    ]


def check_reference_audit(
    path: Path, manuscript: Path, bibliography: Path
) -> list[dict[str, object]]:
    """Require current-input provenance, resolved citations, and matching DOIs."""
    if not path.exists():
        return [{"name": "reference_audit_exists", "passed": False, "detail": str(path)}]
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = data.get("cited_keys_missing_from_bib", [])
    mismatches = data.get("doi_metadata_mismatches", [])
    errors = data.get("doi_lookup_errors", [])
    doi_entries = int(data.get("doi_entries", 0))
    doi_matches = int(data.get("doi_matches", 0))
    expected_manuscript_sha = hashlib.sha256(manuscript.read_bytes()).hexdigest()
    expected_expanded_manuscript_sha = hashlib.sha256(
        expanded_latex_source(manuscript).encode("utf-8")
    ).hexdigest()
    expected_bibliography_sha = hashlib.sha256(bibliography.read_bytes()).hexdigest()
    provenance_passed = bool(
        int(data.get("schema_version", 0)) >= 3
        and data.get("manuscript_sha256") == expected_manuscript_sha
        and data.get("expanded_manuscript_sha256")
        == expected_expanded_manuscript_sha
        and data.get("bibliography_sha256") == expected_bibliography_sha
    )
    return [
        {
            "name": "reference_audit_provenance_current",
            "passed": provenance_passed,
            "detail": {
                "expected_manuscript_sha256": expected_manuscript_sha,
                "audited_manuscript_sha256": data.get("manuscript_sha256"),
                "expected_expanded_manuscript_sha256": expected_expanded_manuscript_sha,
                "audited_expanded_manuscript_sha256": data.get(
                    "expanded_manuscript_sha256"
                ),
                "expected_bibliography_sha256": expected_bibliography_sha,
                "audited_bibliography_sha256": data.get("bibliography_sha256"),
            },
        },
        {
            "name": "reference_citation_keys_resolved",
            "passed": not missing,
            "detail": missing,
        },
        {
            "name": "reference_dois_all_match",
            "passed": doi_entries > 0 and doi_matches == doi_entries and not mismatches and not errors,
            "detail": {
                "matches": f"{doi_matches}/{doi_entries}",
                "metadata_mismatches": mismatches,
                "lookup_errors": errors,
            },
        },
    ]


def check_literature_source_audit(path: Path) -> list[dict[str, object]]:
    """Require hash-bound primary sources and conservative novelty language."""
    if not path.exists():
        return [
            {
                "name": "literature_primary_source_audit_passed",
                "passed": False,
                "detail": str(path),
            }
        ]
    data = json.loads(path.read_text(encoding="utf-8"))
    sources = data.get("sources", [])
    passed = bool(
        data.get("source_count", 0) >= 2
        and data.get("all_primary_sources_passed") is True
        and data.get("allowed_gap_statement_is_bounded") is True
        and sources
        and all(item.get("passed") is True for item in sources)
    )
    return [
        {
            "name": "literature_primary_source_audit_passed",
            "passed": passed,
            "detail": {
                "source_count": data.get("source_count", 0),
                "keys": [item.get("key") for item in sources],
            },
        }
    ]


def check_reporting_sensitivity_figure_provenance(
    directory: Path,
) -> dict[str, object]:
    """Verify that the count/window figure is bound to its exact source tables."""
    metadata_path = (
        directory / "figures/open_outlet_reporting_sensitivity_figure.json"
    )
    detail: object = str(metadata_path)
    passed = False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected_inputs = {
            "observation_window_realizations": (
                directory
                / "tables/open_outlet_observation_window_realizations.csv"
            ),
            "criterion_sensitivity": (
                directory / "tables/open_outlet_criterion_sensitivity.csv"
            ),
        }
        expected_outputs = {
            suffix.lstrip("."): (
                directory
                / f"figures/open_outlet_reporting_sensitivity{suffix}"
            )
            for suffix in (".pdf", ".eps", ".tiff", ".png")
        }
        input_records = metadata.get("input_sha256", {})
        output_records = metadata.get("output_sha256", {})
        input_hashes_match = set(input_records) == set(expected_inputs) and all(
            isinstance(input_records[name], dict)
            and Path(str(input_records[name].get("path", ""))).name == path.name
            and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest()
            == str(input_records[name].get("sha256", ""))
            for name, path in expected_inputs.items()
        )
        output_hashes_match = set(expected_outputs).issubset(output_records) and all(
            path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest()
            == (
                str(output_records[name].get("sha256", ""))
                if isinstance(output_records[name], dict)
                else str(output_records[name])
            )
            for name, path in expected_outputs.items()
        )
        passed = bool(
            metadata.get("status") == "complete"
            and metadata.get("panel_count") == 2
            and metadata.get("release_realization_count") == 3
            and metadata.get("observation_windows_s") == [0.04, 0.08, 0.12]
            and metadata.get("count_based_btc_reporting_levels")
            == [0.005, 0.01, 0.02]
            and np.isclose(
                float(metadata.get("criterion_observation_window_s", float("nan"))),
                0.12,
            )
            and int(metadata.get("supplied_particles_per_realization", 0)) == 3000
            and metadata.get("all_insertions_complete") is True
            and metadata.get("final_btc_unique_count_closure") is True
            and metadata.get("saved_frame_interval_censoring_complete") is True
            and metadata.get("first_attainment_intervals_explicit") is True
            and metadata.get("right_censoring_explicit") is True
            and input_hashes_match
            and output_hashes_match
            and "not physical critical thresholds"
            in str(metadata.get("scope", ""))
        )
        detail = {
            "metadata": str(metadata_path),
            "input_hashes_match": input_hashes_match,
            "output_hashes_match": output_hashes_match,
        }
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        detail = {"metadata": str(metadata_path), "error": str(error)}
    return {
        "name": "open_reporting_sensitivity_figure_provenance",
        "passed": passed,
        "detail": detail,
    }


def criterion_sensitivity_is_count_closed(frame: pd.DataFrame) -> bool:
    """Require matched 0.12 s first-passage evidence for 15/30/60 crossings."""
    levels = (
        (0.005, "first_btc_0p005_s"),
        (0.01, "first_btc_0p01_s"),
        (0.02, "first_btc_0p02_s"),
    )
    required = {
        "release_seed", "observation_time_s", "inserted_count_final",
        "outlet_count_final", "btc_final",
    }
    for _, column in levels:
        required.update(
            {
                column,
                f"{column[:-2]}_interval_lower_s",
                f"{column[:-2]}_interval_upper_s",
                f"{column[:-2]}_interval_width_s",
            }
        )
    if len(frame) != 3 or not required.issubset(frame.columns):
        return False
    numeric = frame[list(required)].apply(pd.to_numeric, errors="coerce")
    context = numeric[
        ["release_seed", "observation_time_s", "inserted_count_final", "outlet_count_final", "btc_final"]
    ]
    if not np.isfinite(context.to_numpy(dtype=float)).all():
        return False
    if set(context["release_seed"].astype(int)) != {401, 501, 601}:
        return False
    if not np.isclose(context["observation_time_s"], 0.12, atol=1.0e-12, rtol=0.0).all():
        return False
    if not context["inserted_count_final"].eq(3000).all():
        return False
    counts = context["outlet_count_final"]
    if not (
        np.isclose(counts, np.round(counts), atol=0.0, rtol=0.0).all()
        and (counts >= 0).all()
        and (counts <= 3000).all()
        and np.isclose(context["btc_final"], counts / 3000.0, atol=1.0e-12, rtol=0.0).all()
    ):
        return False
    times = [numeric[column] for _, column in levels]
    for lower_time, upper_time in zip(times, times[1:]):
        if bool((upper_time.notna() & lower_time.isna()).any()):
            return False
        both = lower_time.notna() & upper_time.notna()
        if bool((upper_time[both] < lower_time[both] - 1.0e-12).any()):
            return False
    for level, column in levels:
        time = numeric[column]
        lower = numeric[f"{column[:-2]}_interval_lower_s"]
        upper = numeric[f"{column[:-2]}_interval_upper_s"]
        width = numeric[f"{column[:-2]}_interval_width_s"]
        reached = time.notna()
        if not (lower.notna() & upper.notna() & width.notna()).eq(reached).all():
            return False
        if reached.any() and not (
            np.isclose(time[reached], upper[reached], atol=1.0e-12, rtol=0.0).all()
            and (lower[reached] >= 0.0).all()
            and (lower[reached] < upper[reached]).all()
            and (upper[reached] <= 0.12 + 1.0e-12).all()
            and np.isclose(width[reached], upper[reached] - lower[reached], atol=1.0e-12, rtol=0.0).all()
        ):
            return False
        required_count = int(math.ceil(level * 3000 - 1.0e-12))
        if not (
            (counts[reached] >= required_count).all()
            and (counts[~reached] < required_count).all()
        ):
            return False
    return True


def operational_reporting_levels_are_count_closed(frame: pd.DataFrame) -> bool:
    """Require the declared reporting levels and their finite-window scope."""
    required = {
        "btc_reporting_level", "minimum_unique_outlet_crossings",
        "injected_particles_per_realization", "observation_window_s",
        "release_realizations", "reporting_level_nesting_passed",
        "first_reached_time_interval_censoring_complete",
        "all_insertions_complete", "final_btc_unique_count_closure", "interpretation",
    }
    if len(frame) != 3 or not required.issubset(frame.columns):
        return False
    ordered = frame.sort_values("btc_reporting_level")
    return bool(
        np.isclose(ordered["btc_reporting_level"], [0.005, 0.01, 0.02], atol=1.0e-12, rtol=0.0).all()
        and ordered["minimum_unique_outlet_crossings"].tolist() == [15, 30, 60]
        and pd.to_numeric(ordered["injected_particles_per_realization"], errors="coerce").eq(3000).all()
        and np.isclose(pd.to_numeric(ordered["observation_window_s"], errors="coerce"), 0.12, atol=1.0e-12, rtol=0.0).all()
        and pd.to_numeric(ordered["release_realizations"], errors="coerce").eq(3).all()
        and ordered["reporting_level_nesting_passed"].eq(True).all()
        and ordered["first_reached_time_interval_censoring_complete"].eq(True).all()
        and ordered["all_insertions_complete"].eq(True).all()
        and ordered["final_btc_unique_count_closure"].eq(True).all()
        and ordered["interpretation"].astype(str).str.contains("not a universal").all()
    )


def check_evidence_files(directory: Path) -> list[dict[str, object]]:
    """Check required synthesis outputs and reject empty partial packages."""
    checks: list[dict[str, object]] = []

    source_path = directory / "tables/open_outlet_synthesis_input_provenance.json"
    source_passed = False
    source_detail: object = str(source_path)
    if source_path.is_file():
        try:
            source = json.loads(source_path.read_text(encoding="utf-8"))
            cases = source.get("cases", {})
            hashes_valid = isinstance(cases, dict) and all(
                set(record.get("artifacts_sha256", {}))
                == {
                    "transport_audit",
                    "breakthrough_timeseries",
                    "particle_first_passage",
                }
                and all(
                    re.fullmatch(r"[0-9a-f]{64}", str(digest))
                    for digest in record["artifacts_sha256"].values()
                )
                and int(record.get("inserted_count_final", -1)) == 3000
                and int(record.get("in_domain_fine_count_final", -1))
                + int(record.get("removed_count_final", -1))
                == 3000
                and int(record.get("particle_id_count", -1)) == 3000
                and record.get("particle_id_unique") is True
                for record in cases.values()
            )
            source_summary = source.get("source_summary", {})
            source_passed = bool(
                source.get("status") == "complete_terminal_synthesis_sources"
                and int(source.get("case_count", -1)) == 35
                and int(source.get("expected_case_count", -1)) == 35
                and len(cases) == 35
                and hashes_valid
                and re.fullmatch(
                    r"[0-9a-f]{64}", str(source_summary.get("sha256", ""))
                )
                and re.fullmatch(
                    r"[0-9a-f]{64}",
                    str(source.get("synthesis_script_sha256", "")),
                )
            )
            source_detail = {
                "case_count": source.get("case_count"),
                "expected_case_count": source.get("expected_case_count"),
                "all_case_sources_hashed_and_count_closed": hashes_valid,
            }
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
            source_detail = str(error)
    checks.append(
        {
            "name": "open_outlet_synthesis_sources_complete",
            "passed": source_passed,
            "detail": source_detail,
        }
    )
    file_results: dict[str, bool] = {}

    def csv_check(
        relative: str,
        expected_rows: int | None = None,
        minimum_rows: int | None = None,
        predicate: Callable[[pd.DataFrame], bool] | None = None,
    ) -> None:
        path = directory / relative
        passed = False
        detail: object = relative
        if path.exists():
            try:
                frame = pd.read_csv(path)
                passed = (
                    (expected_rows is None or len(frame) == expected_rows)
                    and (minimum_rows is None or len(frame) >= minimum_rows)
                    and (predicate is None or bool(predicate(frame)))
                )
                detail = {"path": relative, "rows": len(frame)}
            except (pd.errors.EmptyDataError, ValueError) as error:
                detail = {"path": relative, "error": str(error)}
        checks.append(
            {"name": f"evidence_{Path(relative).name}", "passed": passed, "detail": detail}
        )
        file_results[relative] = passed

    def baseline_snapshot_brackets_pass(frame: pd.DataFrame) -> bool:
        """Require a conservative horizon snapshot and bounded later-state bracket."""
        outlet_count_column = (
            "outlet_count_at_0p04"
            if "outlet_count_at_0p04" in frame.columns
            else "outlet_count"
        )
        btc_column = (
            "btc_at_0p04" if "btc_at_0p04" in frame.columns else "btc"
        )
        required = {
            "window_s",
            "sample_time_lower_s",
            "sample_time_upper_s",
            "sample_bracket_width_s",
            outlet_count_column,
            "outlet_count_upper",
            btc_column,
            "btc_upper",
            "btc_sampling_interval_width",
            "maximum_sampled_speed_m_s",
        }
        if not required.issubset(frame.columns):
            return False
        numeric = frame[list(required)].apply(pd.to_numeric, errors="coerce")
        return bool(
            np.isfinite(numeric.to_numpy(dtype=float)).all()
            and (numeric["sample_time_lower_s"] <= numeric["window_s"]).all()
            and (numeric["window_s"] <= numeric["sample_time_upper_s"]).all()
            and (numeric["sample_bracket_width_s"] <= 0.001).all()
            and (
                numeric[outlet_count_column] <= numeric["outlet_count_upper"]
            ).all()
            and (numeric[btc_column] <= numeric["btc_upper"] + 1.0e-15).all()
            and np.isclose(
                numeric["btc_sampling_interval_width"],
                numeric["btc_upper"] - numeric[btc_column],
                atol=1.0e-12,
                rtol=0.0,
            ).all()
        )

    csv_check(
        "tables/open_outlet_baseline_matrix.csv",
        expected_rows=25,
        predicate=baseline_snapshot_brackets_pass,
    )
    csv_check(
        "tables/open_outlet_release_seed_uncertainty.csv",
        expected_rows=1,
        predicate=lambda frame: "n" in frame and int(frame.iloc[0]["n"]) == 5,
    )
    csv_check(
        "tables/open_outlet_packing_uncertainty.csv",
        expected_rows=3,
        predicate=lambda frame: "n" in frame and frame["n"].eq(3).all(),
    )
    csv_check(
        "tables/open_outlet_stochastic_source_comparison.csv",
        expected_rows=2,
        predicate=lambda frame: (
            {"release_realization", "packing_realization"}
            == set(frame.get("stochastic_source", []))
            and sorted(pd.to_numeric(frame.get("n"), errors="coerce").tolist()) == [3, 5]
            and np.isfinite(
                frame[
                    ["btc_sd", "btc_range", "btc_mean_absolute_deviation"]
                ].to_numpy(dtype=float)
            ).all()
        ),
    )
    effect_scale_relative = "tables/open_outlet_controlled_effect_scale.json"
    effect_scale_path = directory / effect_scale_relative
    effect_scale_file_passed = False
    effect_scale_file_detail: object = effect_scale_relative
    if effect_scale_path.exists():
        try:
            effect_scale_data = json.loads(effect_scale_path.read_text(encoding="utf-8"))
            velocity_spans = np.asarray(
                effect_scale_data.get("velocity_span_across_five_levels_by_size", []),
                dtype=float,
            )
            size_spans = np.asarray(
                effect_scale_data.get("size_span_across_five_levels_by_velocity", []),
                dtype=float,
            )
            scalar_spans = np.asarray(
                [
                    effect_scale_data.get("median_velocity_span", np.nan),
                    effect_scale_data.get("median_size_span", np.nan),
                    effect_scale_data.get("release_realization_range", np.nan),
                    effect_scale_data.get("packing_realization_range", np.nan),
                ],
                dtype=float,
            )
            decomposition = effect_scale_data.get(
                "two_factor_descriptive_decomposition", {}
            )
            decomposition_values = np.asarray(
                [
                    decomposition.get("size_main_effect_fraction", np.nan),
                    decomposition.get("velocity_main_effect_fraction", np.nan),
                    decomposition.get("nonadditive_remainder_fraction", np.nan),
                    decomposition.get("maximum_absolute_nonadditive_btc", np.nan),
                    decomposition.get("sum_of_squares_closure_error", np.nan),
                ],
                dtype=float,
            )
            effect_scale_file_passed = bool(
                velocity_spans.shape == (5,)
                and size_spans.shape == (5,)
                and np.isfinite(velocity_spans).all()
                and np.isfinite(size_spans).all()
                and np.isfinite(scalar_spans).all()
                and (velocity_spans >= 0.0).all()
                and (size_spans >= 0.0).all()
                and (scalar_spans >= 0.0).all()
                and np.isfinite(decomposition_values).all()
                and (decomposition_values >= 0.0).all()
                and np.isclose(np.sum(decomposition_values[:3]), 1.0)
                and decomposition_values[4] <= 1.0e-12
                and "not an inferential interaction"
                in str(decomposition.get("scope", ""))
                and int(effect_scale_data.get("release_realizations", 0)) == 5
                and int(effect_scale_data.get("packing_realizations", 0)) == 3
                and "not a population variance decomposition"
                in str(effect_scale_data.get("scope", ""))
            )
            effect_scale_file_detail = {
                "path": effect_scale_relative,
                "velocity_spans": len(velocity_spans),
                "size_spans": len(size_spans),
            }
        except (json.JSONDecodeError, OSError, TypeError, ValueError) as error:
            effect_scale_file_detail = {
                "path": effect_scale_relative,
                "error": str(error),
            }
    checks.append(
        {
            "name": "evidence_open_outlet_controlled_effect_scale.json",
            "passed": effect_scale_file_passed,
            "detail": effect_scale_file_detail,
        }
    )
    file_results[effect_scale_relative] = effect_scale_file_passed
    csv_check(
        "tables/open_outlet_observation_window_sensitivity.csv",
        expected_rows=3,
        predicate=lambda frame: "n" in frame and frame["n"].eq(3).all(),
    )
    csv_check(
        "tables/open_outlet_observation_window_realizations.csv",
        expected_rows=9,
        predicate=lambda frame: (
            {401, 501, 601}
            == set(pd.to_numeric(frame.get("release_seed"), errors="coerce"))
            and {0.04, 0.08, 0.12}
            == set(pd.to_numeric(frame.get("window_s"), errors="coerce"))
            and np.isfinite(
                pd.to_numeric(frame.get("btc"), errors="coerce").to_numpy(
                    dtype=float
                )
            ).all()
        ),
    )
    csv_check(
        "tables/open_outlet_criterion_sensitivity.csv",
        expected_rows=3,
        predicate=criterion_sensitivity_is_count_closed,
    )
    csv_check(
        "tables/open_outlet_operational_reporting_levels.csv",
        expected_rows=3,
        predicate=operational_reporting_levels_are_count_closed,
    )
    checks.append(check_reporting_sensitivity_figure_provenance(directory))
    csv_check("tables/open_outlet_first_passage_summary.csv", expected_rows=35)
    proximity_columns = {
        "sampled_bed_overlap_fraction_median",
        "sampled_bed_proximity_fraction_median",
        "minimum_sampled_bed_surface_clearance_over_df_median",
    }
    csv_check(
        "tables/open_outlet_trajectory_mechanisms.csv",
        minimum_rows=35,
        predicate=lambda frame: proximity_columns.issubset(frame.columns)
        and np.isfinite(
            frame[list(proximity_columns)]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=float)
        ).all(),
    )
    csv_check("tables/open_outlet_crossed_censored_contrasts.csv", minimum_rows=1)
    landmark_proximity_columns = {
        "landmark_sampled_bed_overlap_fraction_median",
        "landmark_sampled_bed_proximity_fraction_median",
        "landmark_minimum_sampled_bed_surface_clearance_m_median",
    }
    csv_check(
        "tables/open_outlet_landmark_mechanisms.csv",
        minimum_rows=35,
        predicate=lambda frame: landmark_proximity_columns.issubset(frame.columns),
    )
    csv_check("tables/open_outlet_landmark_outcome_contrasts.csv", minimum_rows=1)
    landmark_delta_columns = {
        "landmark_net_axial_displacement_m_cliffs_delta_later_crossed_vs_censored",
        "landmark_axial_transport_efficiency_vs_unobstructed_stokes_cliffs_delta_later_crossed_vs_censored",
        "landmark_sampled_backtracking_fraction_cliffs_delta_later_crossed_vs_censored",
        "landmark_sampled_tortuosity_cliffs_delta_later_crossed_vs_censored",
    }
    csv_check(
        "tables/open_outlet_landmark_distribution_effect_sizes.csv",
        minimum_rows=1,
        predicate=lambda frame: landmark_delta_columns.issubset(frame.columns)
        and {"later_crossed_particles", "right_censored_particles"}.issubset(
            frame.columns
        )
        and np.isfinite(
            frame[list(landmark_delta_columns)]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=float)
        ).all()
        and (
            frame[list(landmark_delta_columns)]
            .apply(pd.to_numeric, errors="coerce")
            .abs()
            .le(1.0)
            .all()
            .all()
        )
        and (
            frame[["later_crossed_particles", "right_censored_particles"]]
            .apply(pd.to_numeric, errors="coerce")
            .gt(0)
            .all()
            .all()
        ),
    )
    geometry_coupling_columns = {
        "efficiency_vs_clearance_over_df_spearman_rho",
        "efficiency_vs_bed_proximity_fraction_spearman_rho",
        "efficiency_vs_backtracking_fraction_spearman_rho",
        "efficiency_vs_tortuosity_spearman_rho",
    }
    csv_check(
        "tables/open_outlet_landmark_geometry_coupling.csv",
        minimum_rows=35,
        predicate=lambda frame: geometry_coupling_columns.issubset(frame.columns)
        and "landmark_eligible_particles" in frame.columns
        and pd.to_numeric(
            frame["landmark_eligible_particles"], errors="coerce"
        ).gt(0).all()
        and all(
            pd.to_numeric(frame[column], errors="coerce").notna().any()
            and pd.to_numeric(frame[column], errors="coerce")
            .dropna()
            .abs()
            .le(1.0)
            .all()
            for column in geometry_coupling_columns
        ),
    )
    csv_check("tables/open_outlet_leading_tail_separation.csv", expected_rows=25)
    near_fdw_columns = {
        "left_run_id",
        "right_run_id",
        "relative_fdw_mismatch",
        "absolute_btc_difference",
        "btc_nonzero_state_discordant",
        "absolute_x99_difference_over_dp",
        "smaller_run_id",
        "larger_run_id",
        "larger_minus_smaller_btc",
        "larger_minus_smaller_x99_over_dp",
    }
    csv_check(
        "tables/open_outlet_near_equal_fdw_pairs.csv",
        expected_rows=8,
        predicate=lambda frame: near_fdw_columns.issubset(frame.columns)
        and pd.to_numeric(frame["relative_fdw_mismatch"], errors="coerce")
        .between(0.0, 0.03 + 1.0e-12)
        .all()
        and pd.to_numeric(frame["absolute_btc_difference"], errors="coerce")
        .ge(0.0)
        .all()
        and pd.to_numeric(
            frame["absolute_x99_difference_over_dp"], errors="coerce"
        )
        .ge(0.0)
        .all()
        and np.isfinite(
            pd.to_numeric(frame["larger_minus_smaller_btc"], errors="coerce")
        ).all()
        and np.isfinite(
            pd.to_numeric(
                frame["larger_minus_smaller_x99_over_dp"], errors="coerce"
            )
        ).all()
        and np.allclose(
            pd.to_numeric(frame["absolute_btc_difference"], errors="coerce"),
            np.abs(
                pd.to_numeric(
                    frame["larger_minus_smaller_btc"], errors="coerce"
                )
            ),
            rtol=0.0,
            atol=1.0e-12,
        )
        and np.allclose(
            pd.to_numeric(
                frame["absolute_x99_difference_over_dp"], errors="coerce"
            ),
            np.abs(
                pd.to_numeric(
                    frame["larger_minus_smaller_x99_over_dp"], errors="coerce"
                )
            ),
            rtol=0.0,
            atol=1.0e-12,
        ),
    )

    claims_path = directory / "tables/open_outlet_audited_claims.json"
    claims_passed = False
    claims_detail: object = str(claims_path)
    if claims_path.exists():
        try:
            claims = json.loads(claims_path.read_text(encoding="utf-8"))
            ranking = claims.get("model_ranking_by_case_loocv_rmse", [])
            size_ranking = claims.get("model_ranking_by_held_out_size_level_rmse", [])
            velocity_ranking = claims.get("model_ranking_by_held_out_velocity_level_rmse", [])
            packing_transfer_ranking = claims.get(
                "model_ranking_by_independent_packing_transfer_rmse", []
            )
            speed_diagnostic = claims.get("sampled_speed_diagnostic", {})
            sensitivity_claims = claims.get("realization_and_window_sensitivity", {})
            criterion_claims = claims.get("operational_criterion_sensitivity", {})
            response_range = claims.get("baseline_response_range", {})
            landmark_claims = claims.get("common_age_landmark_mechanisms", {})
            landmark_effect_claims = landmark_claims.get(
                "distribution_effect_sizes", {}
            )
            landmark_effect_metrics = landmark_effect_claims.get("metrics", {})
            geometry_coupling_claims = claims.get(
                "common_age_geometry_transport_coupling", {}
            )
            geometry_coupling_metrics = geometry_coupling_claims.get(
                "metrics", {}
            )
            required_geometry_coupling_metrics = {
                "efficiency_vs_clearance_over_df",
                "efficiency_vs_bed_proximity_fraction",
                "efficiency_vs_backtracking_fraction",
                "efficiency_vs_tortuosity",
            }
            geometry_coupling_claims_passed = bool(
                int(geometry_coupling_claims.get("case_count", 0)) >= 35
                and required_geometry_coupling_metrics.issubset(
                    geometry_coupling_metrics
                )
                and all(
                    int(geometry_coupling_metrics[metric].get("finite_runs", 0))
                    > 0
                    and np.isfinite(
                        float(
                            geometry_coupling_metrics[metric].get(
                                "median_spearman_rho", float("nan")
                            )
                        )
                    )
                    and abs(
                        float(
                            geometry_coupling_metrics[metric][
                                "median_spearman_rho"
                            ]
                        )
                    )
                    <= 1.0
                    for metric in required_geometry_coupling_metrics
                )
                and "within-run" in str(geometry_coupling_claims.get("scope", ""))
            )
            required_landmark_effect_metrics = {
                "landmark_net_axial_displacement_m",
                "landmark_axial_transport_efficiency_vs_unobstructed_stokes",
                "landmark_sampled_backtracking_fraction",
                "landmark_sampled_tortuosity",
            }
            landmark_effect_claims_passed = bool(
                int(
                    landmark_effect_claims.get(
                        "runs_with_both_later_outcomes", -1
                    )
                )
                == int(landmark_claims.get("runs_with_both_later_outcomes", -2))
                and required_landmark_effect_metrics.issubset(
                    landmark_effect_metrics
                )
                and all(
                    np.isfinite(
                        float(
                            landmark_effect_metrics[metric].get(
                                "median_cliffs_delta", float("nan")
                            )
                        )
                    )
                    and abs(
                        float(
                            landmark_effect_metrics[metric]["median_cliffs_delta"]
                        )
                    )
                    <= 1.0
                    for metric in required_landmark_effect_metrics
                )
                and "no independent-particle p-values"
                in str(landmark_effect_claims.get("scope", ""))
            )
            sampling_claims = claims.get("observation_window_sampling_audit", {})
            robustness = claims.get("fdw_descriptor_robustness", {})
            near_fdw_claims = claims.get("near_equal_fdw_pair_comparison", {})
            effect_scale_claims = claims.get("controlled_effect_scale_audit", {})
            robustness_modes = robustness.get("modes", {})
            robustness_claim_passed = bool(
                robustness.get("verdict")
                in {
                    "uniform_winner",
                    "competitive_not_uniform",
                    "not_supported_as_robust_index",
                }
                and np.isclose(
                    float(
                        robustness.get(
                            "competitive_excess_rmse_limit", float("nan")
                        )
                    ),
                    0.10,
                )
                and robustness.get(
                    "uniform_winner_required_for_reliable_index_claim"
                )
                is True
                and set(robustness_modes)
                == {
                    "case_loocv",
                    "held_out_size_level",
                    "held_out_velocity_level",
                    "independent_bed_transfer",
                }
                and all(
                    1 <= int(item.get("force_ratio_rank", 0)) <= 7
                    and np.isfinite(
                        [
                            float(item.get("force_ratio_rmse", float("nan"))),
                            float(item.get("best_rmse", float("nan"))),
                            float(
                                item.get(
                                    "relative_excess_over_best", float("nan")
                                )
                            ),
                        ]
                    ).all()
                    for item in robustness_modes.values()
                )
            )
            near_fdw_claims_passed = bool(
                int(near_fdw_claims.get("pair_count", 0)) == 8
                and 0.0
                <= float(
                    near_fdw_claims.get(
                        "maximum_relative_fdw_mismatch", float("nan")
                    )
                )
                <= 0.03 + 1.0e-12
                and 0
                <= int(
                    near_fdw_claims.get(
                        "btc_nonzero_state_discordant_pairs", -1
                    )
                )
                <= 8
                and np.isfinite(
                    [
                        float(
                            near_fdw_claims.get(
                                "median_absolute_btc_difference", float("nan")
                            )
                        ),
                        float(
                            near_fdw_claims.get(
                                "maximum_absolute_btc_difference", float("nan")
                            )
                        ),
                        float(
                            near_fdw_claims.get(
                                "median_absolute_x99_difference_over_dp",
                                float("nan"),
                            )
                        ),
                        float(
                            near_fdw_claims.get(
                                "maximum_absolute_x99_difference_over_dp",
                                float("nan"),
                            )
                        ),
                        float(
                            near_fdw_claims.get(
                                "median_larger_minus_smaller_btc", float("nan")
                            )
                        ),
                        float(
                            near_fdw_claims.get(
                                "median_larger_minus_smaller_x99_over_dp",
                                float("nan"),
                            )
                        ),
                    ]
                ).all()
                and sum(
                    int(near_fdw_claims.get(name, -99))
                    for name in (
                        "larger_btc_lower_pairs",
                        "larger_btc_equal_pairs",
                        "larger_btc_higher_pairs",
                    )
                )
                == 8
                and sum(
                    int(near_fdw_claims.get(name, -99))
                    for name in (
                        "larger_x99_lower_pairs",
                        "larger_x99_equal_pairs",
                        "larger_x99_higher_pairs",
                    )
                )
                == 8
            )
            sensitivity_claims_passed = bool(
                len(sensitivity_claims.get("release_seed", [])) == 1
                and len(sensitivity_claims.get("packing_realization", [])) == 3
                and len(sensitivity_claims.get("observation_window", [])) == 3
                and int(criterion_claims.get("release_realizations", 0)) == 3
                and np.isclose(
                    float(criterion_claims.get("common_observation_window_s", float("nan"))),
                    0.12,
                )
                and int(criterion_claims.get("supplied_particles_per_realization", 0)) == 3000
                and criterion_claims.get("all_insertions_complete") is True
                and criterion_claims.get("final_btc_unique_count_closure") is True
                and criterion_claims.get("saved_frame_interval_censoring_complete") is True
                and set(criterion_claims.get("reached_counts", {}))
                == {"first_btc_0p005_s", "first_btc_0p01_s", "first_btc_0p02_s"}
                and all(
                    0 <= int(value) <= 3
                    for value in criterion_claims.get("reached_counts", {}).values()
                )
                and len(criterion_claims.get("first_crossing_records", [])) == 3
                and np.isfinite(
                    [
                        float(response_range.get("btc_min", float("nan"))),
                        float(response_range.get("btc_max", float("nan"))),
                    ]
                ).all()
                and 0 <= int(response_range.get("cases_with_nonzero_btc", -1)) <= 25
            )
            effect_scale_claims_passed = bool(
                len(effect_scale_claims.get("velocity_span_across_five_levels_by_size", [])) == 5
                and len(effect_scale_claims.get("size_span_across_five_levels_by_velocity", [])) == 5
                and int(effect_scale_claims.get("release_realizations", 0)) == 5
                and int(effect_scale_claims.get("packing_realizations", 0)) == 3
                and np.isfinite(
                    [
                        float(effect_scale_claims.get("median_velocity_span", float("nan"))),
                        float(effect_scale_claims.get("median_size_span", float("nan"))),
                        float(effect_scale_claims.get("release_realization_range", float("nan"))),
                        float(effect_scale_claims.get("packing_realization_range", float("nan"))),
                    ]
                ).all()
                and np.isfinite(
                    [
                        float(
                            effect_scale_claims.get(
                                "two_factor_descriptive_decomposition", {}
                            ).get("size_main_effect_fraction", float("nan"))
                        ),
                        float(
                            effect_scale_claims.get(
                                "two_factor_descriptive_decomposition", {}
                            ).get("velocity_main_effect_fraction", float("nan"))
                        ),
                        float(
                            effect_scale_claims.get(
                                "two_factor_descriptive_decomposition", {}
                            ).get("nonadditive_remainder_fraction", float("nan"))
                        ),
                    ]
                ).all()
                and np.isclose(
                    sum(
                        float(
                            effect_scale_claims["two_factor_descriptive_decomposition"][key]
                        )
                        for key in (
                            "size_main_effect_fraction",
                            "velocity_main_effect_fraction",
                            "nonadditive_remainder_fraction",
                        )
                    ),
                    1.0,
                )
                and "not an inferential interaction"
                in str(
                    effect_scale_claims.get(
                        "two_factor_descriptive_decomposition", {}
                    ).get("scope", "")
                )
                and "not a population variance decomposition"
                in str(effect_scale_claims.get("scope", ""))
            )
            speed_diagnostic_passed = bool(
                int(speed_diagnostic.get("audited_cases", 0)) == 25
                and bool(speed_diagnostic.get("maximum_ratio_run_id"))
                and np.isfinite(
                    [
                        float(speed_diagnostic.get("maximum_speed_m_s", float("nan"))),
                        float(
                            speed_diagnostic.get(
                                "maximum_speed_to_carrier_ratio", float("nan")
                            )
                        ),
                    ]
                ).all()
                and int(
                    speed_diagnostic.get(
                        "cases_with_maximum_speed_above_carrier", -1
                    )
                )
                >= 0
            )
            landmark_claims_passed = bool(
                np.isclose(
                    float(
                        landmark_claims.get(
                            "target_age_since_first_observation_s", float("nan")
                        )
                    ),
                    0.005,
                )
                and int(landmark_claims.get("eligible_particle_group_total", 0)) > 0
                and int(landmark_claims.get("run_particle_total", 0))
                == int(landmark_claims.get("eligible_particle_group_total", 0))
                + int(
                    landmark_claims.get(
                        "crossed_before_landmark_snapshot_total", -1
                    )
                )
                + int(
                    landmark_claims.get(
                        "insufficient_observation_for_landmark_total", -1
                    )
                )
                and 0.005
                <= float(landmark_claims.get("observed_age_min_s", float("nan")))
                <= float(landmark_claims.get("observed_age_max_s", float("nan")))
                <= 0.006
                and int(landmark_claims.get("case_outcome_rows", 0)) >= 35
                and int(landmark_claims.get("runs_with_both_later_outcomes", 0)) > 0
                and {
                    "landmark_net_axial_displacement_m_median_difference_later_crossed_minus_censored",
                    "landmark_axial_transport_efficiency_vs_unobstructed_stokes_median_difference_later_crossed_minus_censored",
                    "landmark_sampled_tortuosity_median_difference_later_crossed_minus_censored",
                    "landmark_sampled_backtracking_fraction_median_difference_later_crossed_minus_censored",
                    "landmark_sampled_bed_proximity_fraction_median_difference_later_crossed_minus_censored",
                }.issubset(landmark_claims.get("direction_counts", {}))
                and landmark_effect_claims_passed
                and geometry_coupling_claims_passed
                and "correlated particles" in str(landmark_claims.get("scope", ""))
            )
            sampling_claims_passed = bool(
                int(sampling_claims.get("case_count", 0)) == 25
                and np.isclose(
                    float(sampling_claims.get("requested_horizon_s", float("nan"))),
                    0.04,
                )
                and 0.0
                <= float(sampling_claims.get("maximum_lag_before_s", float("nan")))
                <= 0.001
                and 0.0
                <= float(sampling_claims.get("maximum_lag_after_s", float("nan")))
                <= 0.001
                and 0.0
                <= float(sampling_claims.get("maximum_bracket_width_s", float("nan")))
                <= 0.001
                and float(
                    sampling_claims.get("maximum_btc_interval_width", float("nan"))
                )
                >= 0.0
                and "sampling-discretization upper bound"
                in str(sampling_claims.get("scope", ""))
            )
            expected_models = EXPECTED_DESCRIPTOR_MODELS
            claims_passed = (
                claims.get("baseline_cases") == 25
                and len(ranking) == len(expected_models)
                and {str(item.get("model")) for item in ranking} == expected_models
                and {int(item.get("rank", -1)) for item in ranking}
                == set(range(1, len(expected_models) + 1))
                and len(size_ranking) == len(expected_models)
                and {str(item.get("model")) for item in size_ranking} == expected_models
                and {int(item.get("rank", -1)) for item in size_ranking}
                == set(range(1, len(expected_models) + 1))
                and len(velocity_ranking) == len(expected_models)
                and {str(item.get("model")) for item in velocity_ranking} == expected_models
                and {int(item.get("rank", -1)) for item in velocity_ranking}
                == set(range(1, len(expected_models) + 1))
                and len(packing_transfer_ranking) == len(expected_models)
                and {str(item.get("model")) for item in packing_transfer_ranking}
                == expected_models
                and {int(item.get("rank", -1)) for item in packing_transfer_ranking}
                == set(range(1, len(expected_models) + 1))
                and all(
                    np.isfinite(
                        [
                            float(item.get("rmse_held_out_size_level_btc", float("nan"))),
                            float(item.get("rmse_held_out_velocity_level_btc", float("nan"))),
                        ]
                    ).all()
                    for item in ranking
                )
                and all(
                    np.isfinite(
                        [
                            float(item.get("rmse_btc", float("nan"))),
                            float(item.get("mae_btc", float("nan"))),
                        ]
                    ).all()
                    for item in size_ranking + velocity_ranking + packing_transfer_ranking
                )
                and all(
                    int(item.get("test_cases", 0)) == 6
                    and item.get("independent_bed_seeds") == [501, 601]
                    for item in packing_transfer_ranking
                )
                and speed_diagnostic_passed
                and landmark_claims_passed
                and sensitivity_claims_passed
                and effect_scale_claims_passed
                and effect_scale_file_passed
                and sampling_claims_passed
                and robustness_claim_passed
                and near_fdw_claims_passed
            )
            claims_detail = {
                "baseline_cases": claims.get("baseline_cases"),
                "ranked_models": len(ranking),
                "sampled_speed_diagnostic_passed": speed_diagnostic_passed,
                "sensitivity_claims_passed": sensitivity_claims_passed,
                "controlled_effect_scale_claims_passed": effect_scale_claims_passed,
                "independent_packing_transfer_models": len(packing_transfer_ranking),
                "common_age_landmark_mechanisms_passed": landmark_claims_passed,
                "common_age_landmark_effect_sizes_passed": landmark_effect_claims_passed,
                "common_age_geometry_transport_coupling_passed": geometry_coupling_claims_passed,
                "observation_window_sampling_audit_passed": sampling_claims_passed,
                "fdw_descriptor_robustness_passed": robustness_claim_passed,
                "fdw_descriptor_robustness_verdict": robustness.get("verdict"),
                "near_equal_fdw_pair_comparison_passed": near_fdw_claims_passed,
            }
        except (json.JSONDecodeError, OSError) as error:
            claims_detail = str(error)
    checks.append(
        {
            "name": "evidence_open_outlet_audited_claims.json",
            "passed": claims_passed,
            "detail": claims_detail,
        }
    )
    checks.append(
        {
            "name": "open_near_equal_fdw_comparison_audited",
            "passed": bool(
                isinstance(claims_detail, dict)
                and claims_detail.get("near_equal_fdw_pair_comparison_passed")
                is True
            ),
            "detail": claims_detail,
        }
    )
    checks.append(
        {
            "name": "open_controlled_effect_scale_audited",
            "passed": bool(
                effect_scale_file_passed
                and isinstance(claims_detail, dict)
                and claims_detail.get("controlled_effect_scale_claims_passed") is True
            ),
            "detail": {
                "standalone_effect_scale": effect_scale_file_detail,
                "claims": claims_detail,
            },
        }
    )
    checks.append(
        {
            "name": "open_bed_proximity_mechanism_audited",
            "passed": bool(
                file_results.get("tables/open_outlet_trajectory_mechanisms.csv")
                and file_results.get("tables/open_outlet_landmark_mechanisms.csv")
                and file_results.get(
                    "tables/open_outlet_landmark_distribution_effect_sizes.csv"
                )
                and file_results.get(
                    "tables/open_outlet_landmark_geometry_coupling.csv"
                )
                and isinstance(claims_detail, dict)
                and claims_detail.get("common_age_landmark_mechanisms_passed") is True
            ),
            "detail": "saved-frame nearest-bed clearance and proximity fractions",
        }
    )
    checks.append(
        {
            "name": "open_independent_packing_descriptor_transfer_audited",
            "passed": bool(
                claims_path.exists()
                and file_results.get(
                    "tables/open_outlet_landmark_distribution_effect_sizes.csv"
                )
                and isinstance(claims_detail, dict)
                and claims_detail.get("independent_packing_transfer_models")
                == len(expected_models)
            ),
            "detail": claims_detail,
        }
    )
    checks.append(
        {
            "name": "open_common_age_landmark_mechanisms_audited",
            "passed": bool(
                claims_path.exists()
                and isinstance(claims_detail, dict)
                and claims_detail.get("common_age_landmark_mechanisms_passed") is True
            ),
            "detail": claims_detail,
        }
    )
    checks.append(
        {
            "name": "open_observation_horizon_sampling_bracket_audited",
            "passed": bool(
                claims_path.exists()
                and file_results.get("tables/open_outlet_baseline_matrix.csv")
                and isinstance(claims_detail, dict)
                and claims_detail.get("observation_window_sampling_audit_passed")
                is True
            ),
            "detail": claims_detail,
        }
    )
    checks.append(
        {
            "name": "open_audited_sensitivity_claims_complete",
            "passed": bool(
                claims_path.exists()
                and isinstance(claims_detail, dict)
                and claims_detail.get("sensitivity_claims_passed") is True
            ),
            "detail": claims_detail,
        }
    )
    checks.append(
        {
            "name": "open_sampled_speed_diagnostic_audited",
            "passed": bool(
                claims_path.exists()
                and isinstance(claims_detail, dict)
                and claims_detail.get("sampled_speed_diagnostic_passed") is True
            ),
            "detail": claims_detail,
        }
    )

    models_path = directory / "tables/mechanistic_model_comparison.json"
    models_passed = False
    models_detail: object = str(models_path)
    if models_path.exists():
        try:
            models = json.loads(models_path.read_text(encoding="utf-8"))
            expected_models = EXPECTED_DESCRIPTOR_MODELS
            observed_models = {str(item.get("model")) for item in models}
            models_passed = observed_models == expected_models and all(
                np.isfinite(
                    [
                        float(item.get("rmse_loocv_btc", float("nan"))),
                        float(item.get("held_out_size_level_cv", {}).get("rmse_btc", float("nan"))),
                        float(item.get("held_out_velocity_level_cv", {}).get("rmse_btc", float("nan"))),
                        float(item.get("independent_packing_transfer", {}).get("rmse_btc", float("nan"))),
                    ]
                ).all()
                for item in models
            )
            models_passed = models_passed and all(
                int(item.get("independent_packing_transfer", {}).get("test_cases", 0)) == 6
                and item.get("independent_packing_transfer", {}).get("independent_bed_seeds")
                == [501, 601]
                and "no b501/b601 outcome used for fitting"
                in str(item.get("independent_packing_transfer", {}).get("scope", ""))
                for item in models
            )
            models_detail = {"models": sorted(observed_models)}
        except (json.JSONDecodeError, OSError, TypeError, ValueError) as error:
            models_detail = str(error)
    checks.append(
        {
            "name": "evidence_mechanistic_model_comparison.json",
            "passed": models_passed,
            "detail": models_detail,
        }
    )

    report_path = directory / "reports/open_outlet_evidence_report.md"
    report_text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    checks.append(
        {
            "name": "evidence_open_outlet_evidence_report.md",
            "passed": len(report_text) > 500 and "Complete 5 x 5 baseline cases: 25/25" in report_text,
            "detail": {"path": str(report_path), "characters": len(report_text)},
        }
    )
    figure_path = directory / "figures/open_outlet_first_passage_survival.pdf"
    checks.append(
        {
            "name": "evidence_open_outlet_first_passage_survival.pdf",
            "passed": figure_path.exists() and figure_path.stat().st_size > 1000,
            "detail": {
                "path": str(figure_path),
                "bytes": figure_path.stat().st_size if figure_path.exists() else 0,
            },
        }
    )
    return checks


def compile_manuscript(path: Path) -> dict[str, object]:
    """Compile a clean isolated copy and report the real latexmk exit status."""
    with tempfile.TemporaryDirectory(prefix="paper1_latex_gate_") as directory:
        # macOS exposes the same temporary tree through /var and /private/var.
        # Resolve once so containment checks compare canonical paths.
        sandbox_root = Path(directory).resolve()
        # Preserve the final source-directory levels so paths such as
        # ../../../paper1_rescue_revision/results/... resolve as in the project.
        sandbox_source = sandbox_root.joinpath(*path.parent.parts[-3:])
        # Submission folders may contain historical builds or cloud-backed
        # temporary trees. They are not LaTeX inputs and copying them can block
        # while the file provider downloads unrelated generated artifacts.
        shutil.copytree(
            path.parent,
            sandbox_source,
            ignore=shutil.ignore_patterns(
                "build*",
                "tmp",
                ".pytest_cache",
                "__pycache__",
                "*.spl",
                "*.aux",
                "*.bbl",
                "*.blg",
                "*.fdb_latexmk",
                "*.fls",
                "*.log",
                "*.out",
                "*.synctex.gz",
            ),
        )
        try:
            source_text = expanded_latex_source(path)
        except (OSError, ValueError) as error:
            return {"name": "latex_compile", "passed": False, "detail": str(error)}
        figure_pattern = re.compile(
            r"\\includegraphics(?:\[[^]]*\])?\s*\{([^{}]+)\}"
        )
        for raw_reference in figure_pattern.findall(source_text):
            source_figure = (path.parent / raw_reference).resolve()
            if not source_figure.suffix:
                source_figure = next(
                    (
                        source_figure.with_suffix(suffix)
                        for suffix in (".pdf", ".png", ".jpg", ".jpeg", ".eps")
                        if source_figure.with_suffix(suffix).is_file()
                    ),
                    source_figure,
                )
            if not source_figure.is_file():
                # A missing path can be the false branch of \IfFileExists.
                # Stage every available figure and let LaTeX evaluate the
                # conditional; an unconditional missing figure still makes
                # the isolated compilation fail with the actual TeX error.
                continue
            staged_figure = (sandbox_source / raw_reference).resolve()
            try:
                staged_figure.relative_to(sandbox_root)
            except ValueError:
                return {
                    "name": "latex_compile",
                    "passed": False,
                    "detail": f"Figure path escapes isolated build tree: {raw_reference}",
                }
            if not staged_figure.suffix:
                staged_figure = staged_figure.with_suffix(source_figure.suffix)
            staged_figure.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_figure, staged_figure)
        subprocess.run(
            ["latexmk", "-C", path.name],
            cwd=sandbox_source,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        completed = subprocess.run(
            ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", path.name],
            cwd=sandbox_source,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        log_path = sandbox_source / f"{path.stem}.log"
        log_text = (
            log_path.read_text(encoding="utf-8", errors="replace")
            if log_path.is_file()
            else completed.stdout
        )
        unresolved_patterns = (
            re.compile(r"Package \S+ Warning: Citation .* undefined"),
            re.compile(r"LaTeX Warning: Citation .* undefined"),
            re.compile(r"LaTeX Warning: Reference .* undefined"),
            re.compile(r"Warning: There were undefined citations"),
            re.compile(r"LaTeX Warning: There were undefined references"),
            re.compile(r"LaTeX Warning: Label .* multiply defined"),
            re.compile(r"LaTeX Warning: There were multiply-defined labels"),
        )
        unresolved_warnings = [
            line.strip()
            for line in log_text.splitlines()
            if any(pattern.search(line) for pattern in unresolved_patterns)
        ]
        oversized_float_warnings = [
            line.strip()
            for line in log_text.splitlines()
            if "LaTeX Warning: Float too large for page" in line
        ]
    log_tail = "\n".join(completed.stdout.splitlines()[-20:])
    return {
        "name": "latex_compile",
        "passed": (
            completed.returncode == 0
            and not unresolved_warnings
            and not oversized_float_warnings
        ),
        "detail": {
            "latexmk_tail": log_tail,
            "unresolved_reference_or_citation_warnings": unresolved_warnings,
            "oversized_float_warnings": oversized_float_warnings,
        },
    }


def check_manuscript_macro_provenance(
    macro_path: Path,
    provenance_path: Path,
    expected_inputs: dict[str, Path] | None = None,
) -> list[dict[str, object]]:
    """Require generated result macros and verify every recorded input digest."""
    if not macro_path.exists() or not provenance_path.exists():
        return [
            {
                "name": "audited_manuscript_macros_exist",
                "passed": False,
                "detail": {"macros": str(macro_path), "provenance": str(provenance_path)},
            }
        ]
    try:
        data = json.loads(provenance_path.read_text(encoding="utf-8"))
        macro_text = macro_path.read_text(encoding="utf-8")
        required_macros = {
            "RescueBaselineCases",
            "RescueMaxSnapshotBracket",
            "RescueMaxSnapshotBTCInterval",
            "RescueFdWBTCSpearman",
            "RescueBestDescriptorModel",
            "RescueBestDescriptorHeldOutSizeRMSE",
            "RescueBestDescriptorHeldOutVelocityRMSE",
            "RescueBestSizeTransferModel",
            "RescueBestSizeTransferRMSE",
            "RescueBestVelocityTransferModel",
            "RescueBestVelocityTransferRMSE",
            "RescueFdWRobustnessVerdict",
            "RescueMaxRuntimeRayleighFraction",
            "RescueMaxRuntimeHertzFraction",
            "RescueMaxSampledSpeed",
            "RescueMaxSpeedToCarrierRatio",
            "RescueCasesSpeedAboveCarrier",
            "RescueMaxSpeedRunID",
            "RescueMaxKCResistanceIncrease",
            "RescueBTCConnectivityDiscordantPairs",
            "RescueBTCConnectivityComparablePairs",
            "RescueBTCLocalPorosityDiscordantPairs",
            "RescueBTCLocalPorosityComparablePairs",
            "RescueBTCHydraulicDiscordantPairs",
            "RescueBTCHydraulicComparablePairs",
            "RescueBenchmarkNRMSE",
            "RescueBenchmarkRMSE",
            "RescueBenchmarkRMSEDigitizationLower",
            "RescueBenchmarkRMSEDigitizationUpper",
            "RescueBenchmarkCorrelation",
            "RescueBenchmarkCrossingFraction",
            "RescueBenchmarkRealizedMassRate",
            "RescueBenchmarkRadialTotalVariation",
            "RescueBenchmarkRadialWassersteinMM",
            "RescueBenchmarkFeedRateRelativeError",
            "RescueBenchmarkPostFeedTime",
            "RescueBenchmarkRecentCrossingFraction",
            "RescueBenchmarkSampleConvergenceNRMSE",
            "RescueBenchmarkSourceBedMode",
            "RescueBenchmarkTerminalStatus",
            "RescueBenchmarkAgreementPassed",
            "RescueBedPackingFractionMean",
            "RescueBedPackingFractionMin",
            "RescueBedPackingFractionMax",
            "RescueBedMaxOverlap",
            "RescueBedMaxLateQNinetyFiveIncrement",
            "RescueBedMaxFinalRMSSpeed",
            "RescueBedCoordinationMean",
            "RescueBedCoordinationMin",
            "RescueBedCoordinationMax",
            "RescueDelaunayTetrahedra",
            "RescueDelaunayBulkFaces",
            "RescueDelaunayPOneThroatDiameter",
            "RescueDelaunayPassableMin",
            "RescueDelaunayPassableMax",
            "RescueDelaunayAccessibleVolumeMin",
            "RescueFiniteReMaxDeltaBTC",
            "RescueVectorMaxDeltaBTC",
            "RescueEqualVolumeCTInBedRatioMin",
            "RescueEqualVolumeCTInBedRatioMean",
            "RescueEqualVolumeCTInBedRatioMax",
            "RescueEqualVolumeCTInBedRatioSD",
            "RescueEqualVolumeCTConnectivityRatioMin",
            "RescueEqualVolumeCTConnectivityRatioMean",
            "RescueEqualVolumeCTConnectivityRatioMax",
            "RescueEqualVolumeCTConnectivityRatioSD",
            "RescueEqualVolumeCTResistanceRatioMin",
            "RescueEqualVolumeCTResistanceRatioMean",
            "RescueEqualVolumeCTResistanceRatioMax",
            "RescueEqualVolumeCTResistanceRatioSD",
            "RescueEqualVolumeCTXNinetyRatioMin",
            "RescueEqualVolumeCTXNinetyRatioMean",
            "RescueEqualVolumeCTXNinetyRatioMax",
            "RescueEqualVolumeCTXNinetyRatioSD",
            "RescueEqualVolumeCTSmallWithinOneMmPercentMean",
            "RescueEqualVolumeCTSmallWithinOneMmPercentSD",
            "RescueEqualVolumeCTLargeWithinOneMmPercentMean",
            "RescueEqualVolumeCTLargeWithinOneMmPercentSD",
            "RescueEqualVolumeCTDirectOccupationPercentMin",
            "RescueEqualVolumeCTDirectOccupationPercentMax",
            "RescueEqualVolumeCTIsolatedVoidPercentMin",
            "RescueEqualVolumeCTIsolatedVoidPercentMax",
        }
        missing_macros = sorted(
            name for name in required_macros if f"\\newcommand{{\\{name}}}" not in macro_text
        )
        digest_mismatches: list[str] = []
        for name, record in data.get("inputs", {}).items():
            path = (
                expected_inputs[name]
                if expected_inputs is not None and name in expected_inputs
                else Path(str(record.get("path", "")))
            )
            if not path.is_file():
                digest_mismatches.append(f"{name}:missing")
                continue
            observed = hashlib.sha256(path.read_bytes()).hexdigest()
            if observed != str(record.get("sha256", "")):
                digest_mismatches.append(f"{name}:sha256")
        inputs = data.get("inputs", {})
        recorded_macro_hash = str(
            data.get("outputs", {}).get("macros", {}).get("sha256", "")
        )
        observed_macro_hash = hashlib.sha256(macro_path.read_bytes()).hexdigest()
        if expected_inputs is not None:
            recorded_names = set(inputs)
            expected_names = set(expected_inputs)
            digest_mismatches.extend(
                f"{name}:unrecorded" for name in sorted(expected_names - recorded_names)
            )
            digest_mismatches.extend(
                f"{name}:unexpected" for name in sorted(recorded_names - expected_names)
            )
        checks = [
            {
                "name": "audited_manuscript_macros_complete",
                "passed": not missing_macros,
                "detail": {"missing": missing_macros},
            },
            {
                "name": "audited_manuscript_provenance_gate_passed",
                "passed": data.get("all_predeclared_gates_passed") is True,
                "detail": data.get("all_predeclared_gates_passed"),
            },
            {
                "name": "audited_manuscript_macro_hash_matches_provenance",
                "passed": recorded_macro_hash == observed_macro_hash,
                "detail": {
                    "recorded": recorded_macro_hash,
                    "observed": observed_macro_hash,
                },
            },
            {
                "name": "audited_manuscript_input_hashes_match",
                "passed": (
                    len(inputs) == len(expected_inputs)
                    if expected_inputs is not None
                    else bool(inputs)
                ) and not digest_mismatches,
                "detail": {"inputs": len(inputs), "mismatches": digest_mismatches},
            },
        ]
        return checks
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        return [
            {
                "name": "audited_manuscript_provenance_readable",
                "passed": False,
                "detail": str(error),
            }
        ]


def check_language_audit(path: Path, manuscript: Path) -> list[dict[str, object]]:
    """Require a passing language audit tied to the current manuscript digest."""
    if not path.exists():
        return [{"name": "manuscript_language_audit_exists", "passed": False, "detail": str(path)}]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        observed = hashlib.sha256(
            expanded_latex_source(manuscript).encode("utf-8")
        ).hexdigest()
        return [
            {
                "name": "manuscript_language_audit_passed",
                "passed": data.get("passed") is True
                and int(data.get("long_sentence_count", -1)) == 0
                and not any(int(value) for value in data.get("reviewer_phrase_hits", {}).values()),
                "detail": {
                    "passed": data.get("passed"),
                    "long_sentence_count": data.get("long_sentence_count"),
                    "reviewer_phrase_hits": data.get("reviewer_phrase_hits"),
                },
            },
            {
                "name": "manuscript_language_audit_hash_matches",
                "passed": data.get("manuscript_sha256") == observed,
                "detail": {
                    "recorded": data.get("manuscript_sha256"),
                    "observed": observed,
                },
            },
        ]
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        return [{"name": "manuscript_language_audit_readable", "passed": False, "detail": str(error)}]


def check_publication_figure_exports(
    evidence_dir: Path,
    clogging_results: Path,
    benchmark_results: Path,
    finite_re_results: Path,
    vector_stokes_results: Path,
    dynamic_bed_results: Path,
) -> list[dict[str, object]]:
    """Require EPS and 500 dpi TIFF deliverables for every production figure."""
    stems = [
        evidence_dir / "figures/open_outlet_btc_matrix",
        evidence_dir / "figures/open_outlet_reporting_sensitivity",
        evidence_dir / "figures/mechanistic_descriptor_comparison",
        evidence_dir / "figures/open_outlet_first_passage_survival",
        clogging_results.parent / "geometric_clogging_ct_summary",
        clogging_results.parent / "ct_resolution_convergence",
        clogging_results.parent / "breakthrough_vs_hydraulic_degradation",
        benchmark_results.parent / "published_dispersion_validation",
        finite_re_results.parent.parent
        / "model_form_physics/terminal_model_form_sensitivity",
    ]
    required = [stem.with_suffix(suffix) for stem in stems for suffix in (".eps", ".tiff")]
    invalid: list[str] = []
    for path in required:
        if not path.exists() or path.stat().st_size <= 1000:
            invalid.append(f"{path}:missing_or_small")
            continue
        if is_unmaterialized_cloud_file(path):
            invalid.append(f"{path}:not_materialized")
            continue
        if path.suffix == ".eps" and not path.read_bytes()[:16].startswith(b"%!PS-Adobe"):
            invalid.append(f"{path}:invalid_eps_header")
        if path.suffix == ".tiff":
            try:
                with Image.open(path) as image:
                    dpi = image.info.get("dpi", (0.0, 0.0))
                    if image.format != "TIFF" or min(float(dpi[0]), float(dpi[1])) < 499.0:
                        invalid.append(f"{path}:format={image.format},dpi={dpi}")
            except (OSError, TypeError, ValueError) as error:
                invalid.append(f"{path}:unreadable:{error}")
    return [
        {
            "name": "publication_figure_eps_tiff_exports_complete",
            "passed": not invalid,
            "detail": {
                "required_files": len(required),
                "invalid_files": invalid,
            },
        }
    ]


def check_pairwise_model_form_interactions(
    root: Path, config_path: Path, manuscript: Path
) -> list[dict[str, object]]:
    """Require the predeclared nine contrasts and their manuscript fragment."""
    names = (
        "pairwise_model_form_analysis_predeclared",
        "pairwise_model_form_methods_defined",
        "pairwise_model_form_interactions_complete",
        "pairwise_model_form_exact_particle_accounting",
        "pairwise_model_form_particle_ids_hash_bound",
        "pairwise_model_form_scope_bounded",
        "manuscript_uses_pairwise_model_form_interactions",
    )
    lock_passed = False
    lock_detail: object = str(config_path)
    config: dict[str, object] = {}
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        lock = config.get("lock_state", {})
        condition_count = len(config.get("conditions", []))
        model_count = len(config.get("models", {}))
        contrast_count = len(config.get("pairwise_contrasts", []))
        lock_passed = bool(
            config.get("status") == "outcome_blind_analysis_locked"
            and float(config.get("comparison_horizon_s", 0.0)) == 0.04
            and int(config.get("expected_particle_count", 0)) == 3000
            and condition_count == 3
            and model_count == 7
            and contrast_count == 3
            and isinstance(lock, dict)
            and lock.get("outlet_or_terminal_result_seen") is False
            and int(lock.get("maximum_new_case_step_observed", -1))
            < int(lock.get("first_scheduled_transport_dump_step", -1))
        )
        lock_detail = {
            "status": config.get("status"),
            "conditions": condition_count,
            "models": model_count,
            "contrasts": contrast_count,
            "lock_state": lock,
        }
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        lock_detail = str(error)
    methods_path = manuscript.parent / "main_methods_compact.tex"
    methods_text = (
        methods_path.read_text(encoding="utf-8") if methods_path.is_file() else ""
    )
    methods_normalized = " ".join(methods_text.split())
    methods_markers = (
        r"$9+9$ additional (single-factor + two-factor)",
        r"\label{eq:pairwise-model-form-interaction}",
        r"\mathcal{I}_{AB}(Y)=Y_{AB}-Y_A-Y_B+Y_0",
        r"\label{eq:pairwise-model-form-rmst-bound}",
        "same 3,000 particle IDs within each state",
        "one event out of",
        r"z_i=I_{AB,i}-I_{A,i}-I_{B,i}+I_{0,i}",
        "cancellation fraction",
        "interacting particles are not independent replicates",
        "not population-level significance tests",
        "three-factor interaction is not",
        "(0.0175,\\SI{3}{m/s})",
        "(0.0225,\\SI{2}{m/s})",
        "(0.025,\\SI{1}{m/s})",
    )
    methods_defined = bool(
        methods_text and all(marker in methods_normalized for marker in methods_markers)
    )
    if manuscript.name == "main_audited_final.tex":
        final_text = (
            manuscript.read_text(encoding="utf-8") if manuscript.is_file() else ""
        )
        methods_defined = bool(
            methods_defined
            and all(
                marker in " ".join(final_text.split())
                for marker in methods_markers[1:]
            )
        )
    checks: list[dict[str, object]] = [
        {
            "name": names[0],
            "passed": lock_passed,
            "detail": lock_detail,
        },
        {
            "name": names[1],
            "passed": methods_defined,
            "detail": {
                "methods": str(methods_path),
                "required_marker_count": len(methods_markers),
                "final_source_inlined": manuscript.name == "main_audited_final.tex",
            },
        },
    ]
    metrics_path = root / "pairwise_model_form_metrics.csv"
    interactions_path = root / "pairwise_model_form_interactions.csv"
    robustness_path = root / "pairwise_model_form_condition_robustness.csv"
    summary_path = root / "pairwise_model_form_interactions_summary.json"
    fragment_path = root / "pairwise_model_form_interactions_fragment.tex"
    completion_path = root / "PAIRWISE_MODEL_FORM_INTERACTIONS_COMPLETE.json"
    terminal_audit_paths = {
        "finite_re_full_vector": (
            root
            / "analysis/combined_finite_re_full_vector/sensitivity_runtime_audit.csv"
        ),
        "finite_re_dynamic_bed": (
            root
            / "analysis/combined_finite_re_dynamic_bed/sensitivity_runtime_audit.csv"
        ),
        "full_vector_dynamic_bed": (
            root
            / "analysis/combined_full_vector_dynamic_bed/sensitivity_runtime_audit.csv"
        ),
    }
    terminal_integrity_path = root / "PAIRWISE_PARENT_TERMINAL_INTEGRITY.json"
    required = (
        metrics_path,
        interactions_path,
        robustness_path,
        summary_path,
        fragment_path,
    )
    terminal_required = (
        *terminal_audit_paths.values(),
        terminal_integrity_path,
    )
    if not all(
        path.is_file() and path.stat().st_size > 0
        for path in (*required, *terminal_required)
    ):
        return checks + missing_benchmark_checks(
            names[2:],
            {
                "root": str(root),
                "missing": [
                    str(path)
                    for path in (*required, *terminal_required, completion_path)
                    if not path.is_file() or path.stat().st_size == 0
                ],
            },
        )
    try:
        metrics = pd.read_csv(metrics_path)
        interactions = pd.read_csv(interactions_path)
        robustness = pd.read_csv(robustness_path)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        expected_parent_run_ids = {
            str(condition["run_ids"][model])
            for condition in config.get("conditions", [])
            for model in terminal_audit_paths
        }
        terminal_frames = []
        for model, path in terminal_audit_paths.items():
            frame = pd.read_csv(path)
            frame["pairwise_model"] = model
            terminal_frames.append(frame)
        terminal_parents = pd.concat(terminal_frames, ignore_index=True)
        terminal_integrity = json.loads(
            terminal_integrity_path.read_text(encoding="utf-8")
        )
        required_terminal_columns = {
            "run_id",
            "passed",
            "latest_step",
            "target_step",
            "all_sampled_atom_conservation",
            "post_insertion_atom_conservation",
            "runtime_timestep_safety",
            "fatal_signature",
            "dangerous_neighbor_builds_total",
            "dangerous_neighbor_builds_passed",
            "checkpoint_continuation_count",
            "solver_stdout_sources",
            "solver_stderr_source",
        }
        terminal_parent_ok = False
        if required_terminal_columns.issubset(terminal_parents.columns):
            terminal_latest = pd.to_numeric(
                terminal_parents["latest_step"], errors="coerce"
            )
            terminal_target = pd.to_numeric(
                terminal_parents["target_step"], errors="coerce"
            )
            terminal_dangerous = pd.to_numeric(
                terminal_parents["dangerous_neighbor_builds_total"],
                errors="coerce",
            )
            terminal_parent_ok = bool(
                len(terminal_parents) == 9
                and terminal_parents["run_id"].astype(str).nunique() == 9
                and set(terminal_parents["run_id"].astype(str))
                == expected_parent_run_ids
                and terminal_latest.notna().all()
                and terminal_target.gt(0).all()
                and terminal_latest.eq(terminal_target).all()
                and terminal_dangerous.eq(0).all()
                and terminal_parents[
                    [
                        "passed",
                        "all_sampled_atom_conservation",
                        "post_insertion_atom_conservation",
                        "runtime_timestep_safety",
                        "dangerous_neighbor_builds_passed",
                    ]
                ]
                .astype(str)
                .apply(lambda column: column.str.lower().eq("true"))
                .all()
                .all()
                and terminal_parents["fatal_signature"]
                .astype(str)
                .str.lower()
                .eq("false")
                .all()
                and terminal_parents["solver_stdout_sources"]
                .fillna("")
                .astype(str)
                .str.strip()
                .ne("")
                .all()
                and terminal_parents["solver_stderr_source"]
                .fillna("")
                .astype(str)
                .str.strip()
                .ne("")
                .all()
            )
        expected_terminal_artifacts = {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in terminal_audit_paths.values()
        }
        terminal_integrity_ok = bool(
            terminal_integrity.get("status")
            == "complete_pairwise_parent_terminal_integrity"
            and terminal_integrity.get("all_parent_endpoints_complete") is True
            and int(terminal_integrity.get("parent_count", -1)) == 9
            and terminal_integrity.get("issues") == []
            and terminal_integrity.get("artifacts") == expected_terminal_artifacts
            and terminal_integrity.get("config_sha256")
            == hashlib.sha256(config_path.read_bytes()).hexdigest()
            and len(terminal_integrity.get("records", [])) == 9
        )
        expected_artifacts = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in required
        }
        completion_ok = bool(
            completion.get("status") == "complete"
            and int(completion.get("artifact_count", -1)) == len(required)
            and completion.get("artifacts") == expected_artifacts
            and summary.get("status") == "complete_pairwise_model_form_interactions"
            and summary.get("analysis_lock_status")
            == "outcome_blind_analysis_locked"
            and summary.get("config_sha256")
            == hashlib.sha256(config_path.read_bytes()).hexdigest()
            and int(summary.get("condition_count", -1)) == 3
            and int(summary.get("model_count_per_condition", -1)) == 7
            and int(summary.get("pairwise_contrast_count", -1)) == 9
            and int(summary.get("condition_robustness_contrast_count", -1))
            == 3
            and summary.get("condition_robustness_status")
            == "complete_postspecified_descriptive_condition_robustness"
            and summary.get(
                "all_transport_audits_dangerous_neighbor_builds_passed_zero"
            )
            is True
            and int(
                summary.get(
                    "transport_audits_with_dangerous_neighbor_builds_passed_zero",
                    -1,
                )
            )
            == 21
            and terminal_parent_ok
            and terminal_integrity_ok
        )
        required_metric_columns = {
            "predeclared_role",
            "model",
            "run_id",
            "particle_count",
            "particle_id_sha256",
            "first_passage_sha256",
            "comparison_horizon_s",
            "transport_audit_status",
            "transport_audit_sha256",
            "transport_audit_particle_accounting_passed",
            "transport_audit_unique_xhigh_removal_verified",
            "transport_audit_thermo_conservation_passed",
            "transport_audit_inserted_count",
            "transport_audit_issues",
            "transport_audit_dangerous_neighbor_state",
        }
        required_interaction_columns = {
            "predeclared_role",
            "contrast",
            "btc_interaction",
            "btc_interaction_particle_count",
            "particle_interaction_positive_contributor_count",
            "particle_interaction_negative_contributor_count",
            "particle_interaction_nonzero_contributor_count",
            "particle_interaction_positive_score_sum",
            "particle_interaction_negative_score_abs_sum",
            "particle_interaction_absolute_score_sum",
            "particle_interaction_cancellation_fraction",
            "net_zero_with_particle_identity_rearrangement",
            "particle_interaction_score_minimum",
            "particle_interaction_score_maximum",
            "rmst_interaction_lower_s",
            "rmst_interaction_upper_s",
            "rmst_interaction_interval_contains_zero",
            "inference_scope",
        }
        required_robustness_columns = {
            "contrast",
            "condition_count",
            "pooled_btc_interaction_particle_count",
            "pooled_btc_interaction",
            "positive_condition_count",
            "negative_condition_count",
            "zero_condition_count",
            "same_nonzero_btc_sign_all_conditions",
            "btc_sign_reversal_across_conditions",
            "total_absolute_condition_interaction_particle_count",
            "maximum_absolute_single_condition_particle_count",
            "maximum_single_condition_share_of_total_absolute_count",
            "maximum_absolute_condition_roles",
            "leave_one_condition_out_pooled_btc_minimum",
            "leave_one_condition_out_pooled_btc_minimum_omitted_role",
            "leave_one_condition_out_pooled_btc_maximum",
            "leave_one_condition_out_pooled_btc_maximum_omitted_role",
            "rmst_positive_resolved_condition_count",
            "rmst_negative_resolved_condition_count",
            "rmst_unresolved_condition_count",
            "same_resolved_rmst_direction_all_conditions",
            "scope",
        }
        exact_accounting = False
        robustness_accounting = False
        id_bound = False
        scope_bounded = False
        if (
            required_metric_columns.issubset(metrics.columns)
            and required_interaction_columns.issubset(interactions.columns)
            and required_robustness_columns.issubset(robustness.columns)
            and len(metrics) == 21
            and len(interactions) == 9
            and len(robustness) == 3
        ):
            btc = pd.to_numeric(
                interactions["btc_interaction"], errors="coerce"
            ).to_numpy(float)
            counts = pd.to_numeric(
                interactions["btc_interaction_particle_count"], errors="coerce"
            ).to_numpy(float)
            lower = pd.to_numeric(
                interactions["rmst_interaction_lower_s"], errors="coerce"
            ).to_numpy(float)
            upper = pd.to_numeric(
                interactions["rmst_interaction_upper_s"], errors="coerce"
            ).to_numpy(float)
            positive_count = pd.to_numeric(
                interactions[
                    "particle_interaction_positive_contributor_count"
                ],
                errors="coerce",
            ).to_numpy(float)
            negative_count = pd.to_numeric(
                interactions[
                    "particle_interaction_negative_contributor_count"
                ],
                errors="coerce",
            ).to_numpy(float)
            nonzero_count = pd.to_numeric(
                interactions[
                    "particle_interaction_nonzero_contributor_count"
                ],
                errors="coerce",
            ).to_numpy(float)
            positive_score = pd.to_numeric(
                interactions["particle_interaction_positive_score_sum"],
                errors="coerce",
            ).to_numpy(float)
            negative_score = pd.to_numeric(
                interactions[
                    "particle_interaction_negative_score_abs_sum"
                ],
                errors="coerce",
            ).to_numpy(float)
            absolute_score = pd.to_numeric(
                interactions["particle_interaction_absolute_score_sum"],
                errors="coerce",
            ).to_numpy(float)
            cancellation = pd.to_numeric(
                interactions[
                    "particle_interaction_cancellation_fraction"
                ],
                errors="coerce",
            ).to_numpy(float)
            score_minimum = pd.to_numeric(
                interactions["particle_interaction_score_minimum"],
                errors="coerce",
            ).to_numpy(float)
            score_maximum = pd.to_numeric(
                interactions["particle_interaction_score_maximum"],
                errors="coerce",
            ).to_numpy(float)
            net_zero_rearranged = (
                interactions[
                    "net_zero_with_particle_identity_rearrangement"
                ]
                .astype(str)
                .str.lower()
                .eq("true")
                .to_numpy(bool)
            )
            expected_cancellation = np.divide(
                np.abs(counts),
                absolute_score,
                out=np.ones_like(absolute_score),
                where=absolute_score > 0,
            )
            expected_cancellation = 1.0 - expected_cancellation
            cancellation_contrasts = int(
                ((positive_count > 0) & (negative_count > 0)).sum()
            )
            net_zero_rearranged_contrasts = int(
                ((counts == 0) & (nonzero_count > 0)).sum()
            )
            exact_accounting = bool(
                np.isfinite(
                    np.concatenate(
                        [
                            btc,
                            counts,
                            lower,
                            upper,
                            positive_count,
                            negative_count,
                            nonzero_count,
                            positive_score,
                            negative_score,
                            absolute_score,
                            cancellation,
                            score_minimum,
                            score_maximum,
                        ]
                    )
                ).all()
                and np.allclose(btc * 3000.0, counts, atol=1.0e-10, rtol=0.0)
                and np.all(lower <= upper)
                and np.all(positive_count >= 0)
                and np.all(negative_count >= 0)
                and np.all(nonzero_count == positive_count + negative_count)
                and np.all(nonzero_count <= 3000)
                and np.all(absolute_score == positive_score + negative_score)
                and np.all(counts == positive_score - negative_score)
                and np.all(absolute_score >= np.abs(counts))
                and np.allclose(
                    cancellation,
                    expected_cancellation,
                    atol=1.0e-12,
                    rtol=0.0,
                )
                and np.all((cancellation >= 0.0) & (cancellation <= 1.0))
                and np.array_equal(
                    net_zero_rearranged,
                    (counts == 0) & (nonzero_count > 0),
                )
                and np.all(
                    (score_minimum >= -2)
                    & (score_minimum <= score_maximum)
                    & (score_maximum <= 2)
                )
                and int(
                    summary.get(
                        "btc_interactions_with_particle_level_cancellation",
                        -1,
                    )
                )
                == cancellation_contrasts
                and int(
                    summary.get(
                        "net_zero_btc_interactions_with_particle_identity_rearrangement",
                        -1,
                    )
                )
                == net_zero_rearranged_contrasts
                and int(
                    summary.get(
                        "maximum_particle_interaction_nonzero_contributor_count",
                        -1,
                    )
                )
                == int(nonzero_count.max())
                and math.isclose(
                    float(
                        summary.get(
                            "maximum_particle_interaction_cancellation_fraction",
                            float("nan"),
                        )
                    ),
                    float(cancellation.max()),
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
                and pd.to_numeric(
                    metrics["particle_count"], errors="coerce"
                ).eq(3000).all()
                and np.isclose(
                    pd.to_numeric(
                        metrics["comparison_horizon_s"], errors="coerce"
                    ).to_numpy(float),
                    0.04,
                ).all()
                and metrics["transport_audit_status"].isin(
                    {"complete", "complete_at_analysis_horizon"}
                ).all()
                and pd.to_numeric(
                    metrics["transport_audit_inserted_count"], errors="coerce"
                ).eq(3000).all()
                and metrics[
                    [
                        "transport_audit_particle_accounting_passed",
                        "transport_audit_unique_xhigh_removal_verified",
                        "transport_audit_thermo_conservation_passed",
                    ]
                ]
                .astype(str)
                .apply(lambda column: column.str.lower().eq("true"))
                .all()
                .all()
                and metrics["transport_audit_issues"].fillna("").astype(str)
                .str.strip().eq("").all()
                and metrics["transport_audit_dangerous_neighbor_state"]
                .eq("passed_zero")
                .all()
            )
            robustness_checks: list[bool] = []
            robustness_same_sign: list[bool] = []
            robustness_reversal: list[bool] = []
            robustness_shares: list[float] = []
            robustness_max_abs_loo: list[float] = []
            robustness_same_rmst: list[bool] = []
            for robust_row in robustness.itertuples(index=False):
                contrast_rows = interactions.loc[
                    interactions["contrast"].astype(str)
                    == str(robust_row.contrast)
                ]
                condition_counts = pd.to_numeric(
                    contrast_rows["btc_interaction_particle_count"],
                    errors="coerce",
                ).astype(int)
                positive_conditions = int((condition_counts > 0).sum())
                negative_conditions = int((condition_counts < 0).sum())
                zero_conditions = int((condition_counts == 0).sum())
                total_count = int(condition_counts.sum())
                total_absolute = int(condition_counts.abs().sum())
                maximum_absolute = int(condition_counts.abs().max())
                maximum_share = (
                    0.0
                    if total_absolute == 0
                    else maximum_absolute / total_absolute
                )
                dominant_roles = ";".join(
                    sorted(
                        contrast_rows.loc[
                            condition_counts.abs() == maximum_absolute,
                            "predeclared_role",
                        ].astype(str)
                    )
                )
                omission = []
                for omitted_role in sorted(
                    contrast_rows["predeclared_role"].astype(str)
                ):
                    retained_count = int(
                        contrast_rows.loc[
                            contrast_rows["predeclared_role"].astype(str)
                            != omitted_role,
                            "btc_interaction_particle_count",
                        ].sum()
                    )
                    omission.append(
                        (retained_count / 6000.0, omitted_role)
                    )
                minimum_loo = min(omission)
                maximum_loo = max(omission)
                directions = contrast_rows[
                    "rmst_interaction_direction"
                ].astype(str)
                positive_rmst = int(
                    directions.eq("positive_slower_than_additive").sum()
                )
                negative_rmst = int(
                    directions.eq("negative_faster_than_additive").sum()
                )
                unresolved_rmst = int(
                    directions.eq(
                        "unresolved_at_saved_frame_resolution"
                    ).sum()
                )
                same_sign = bool(
                    positive_conditions == 3 or negative_conditions == 3
                )
                reversal = bool(
                    positive_conditions > 0 and negative_conditions > 0
                )
                same_rmst = bool(
                    positive_rmst == 3 or negative_rmst == 3
                )
                robustness_checks.append(
                    bool(
                        len(contrast_rows) == 3
                        and int(robust_row.condition_count) == 3
                        and int(
                            robust_row.pooled_btc_interaction_particle_count
                        )
                        == total_count
                        and math.isclose(
                            float(robust_row.pooled_btc_interaction),
                            total_count / 9000.0,
                            rel_tol=0.0,
                            abs_tol=1.0e-12,
                        )
                        and int(robust_row.positive_condition_count)
                        == positive_conditions
                        and int(robust_row.negative_condition_count)
                        == negative_conditions
                        and int(robust_row.zero_condition_count)
                        == zero_conditions
                        and str(
                            robust_row.same_nonzero_btc_sign_all_conditions
                        ).lower()
                        == str(same_sign).lower()
                        and str(
                            robust_row.btc_sign_reversal_across_conditions
                        ).lower()
                        == str(reversal).lower()
                        and int(
                            robust_row.total_absolute_condition_interaction_particle_count
                        )
                        == total_absolute
                        and int(
                            robust_row.maximum_absolute_single_condition_particle_count
                        )
                        == maximum_absolute
                        and math.isclose(
                            float(
                                robust_row.maximum_single_condition_share_of_total_absolute_count
                            ),
                            maximum_share,
                            rel_tol=0.0,
                            abs_tol=1.0e-12,
                        )
                        and str(
                            robust_row.maximum_absolute_condition_roles
                        )
                        == dominant_roles
                        and math.isclose(
                            float(
                                robust_row.leave_one_condition_out_pooled_btc_minimum
                            ),
                            minimum_loo[0],
                            rel_tol=0.0,
                            abs_tol=1.0e-12,
                        )
                        and str(
                            robust_row.leave_one_condition_out_pooled_btc_minimum_omitted_role
                        )
                        == minimum_loo[1]
                        and math.isclose(
                            float(
                                robust_row.leave_one_condition_out_pooled_btc_maximum
                            ),
                            maximum_loo[0],
                            rel_tol=0.0,
                            abs_tol=1.0e-12,
                        )
                        and str(
                            robust_row.leave_one_condition_out_pooled_btc_maximum_omitted_role
                        )
                        == maximum_loo[1]
                        and int(
                            robust_row.rmst_positive_resolved_condition_count
                        )
                        == positive_rmst
                        and int(
                            robust_row.rmst_negative_resolved_condition_count
                        )
                        == negative_rmst
                        and int(
                            robust_row.rmst_unresolved_condition_count
                        )
                        == unresolved_rmst
                        and str(
                            robust_row.same_resolved_rmst_direction_all_conditions
                        ).lower()
                        == str(same_rmst).lower()
                    )
                )
                robustness_same_sign.append(same_sign)
                robustness_reversal.append(reversal)
                robustness_shares.append(maximum_share)
                robustness_max_abs_loo.append(
                    max(abs(minimum_loo[0]), abs(maximum_loo[0]))
                )
                robustness_same_rmst.append(same_rmst)
            robustness_accounting = bool(
                all(robustness_checks)
                and int(
                    summary.get(
                        "btc_contrasts_same_nonzero_sign_all_conditions",
                        -1,
                    )
                )
                == sum(robustness_same_sign)
                and int(
                    summary.get(
                        "btc_contrasts_with_condition_sign_reversal",
                        -1,
                    )
                )
                == sum(robustness_reversal)
                and math.isclose(
                    float(
                        summary.get(
                            "maximum_single_condition_share_of_total_absolute_btc_count",
                            float("nan"),
                        )
                    ),
                    max(robustness_shares),
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
                and math.isclose(
                    float(
                        summary.get(
                            "maximum_absolute_leave_one_condition_out_pooled_btc",
                            float("nan"),
                        )
                    ),
                    max(robustness_max_abs_loo),
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
                and int(
                    summary.get(
                        "rmst_contrasts_same_resolved_direction_all_conditions",
                        -1,
                    )
                )
                == sum(robustness_same_rmst)
            )
            exact_accounting = bool(
                exact_accounting and robustness_accounting
            )
            audit_hash = metrics["transport_audit_sha256"].astype(str)
            audit_hashes = {
                str(row.run_id): str(row.transport_audit_sha256)
                for row in metrics.itertuples()
            }
            exact_accounting = bool(
                exact_accounting
                and audit_hash.map(
                    lambda value: len(value) == 64
                    and set(value.lower()).issubset(set("0123456789abcdef"))
                ).all()
                and summary.get("input_transport_audit_sha256") == audit_hashes
            )
            id_hash = metrics["particle_id_sha256"].astype(str)
            first_passage_hash = metrics["first_passage_sha256"].astype(str)
            first_passage_hashes = {
                str(row.run_id): str(row.first_passage_sha256)
                for row in metrics.itertuples()
            }
            hexadecimal = set("0123456789abcdef")
            id_bound = bool(
                id_hash.map(
                    lambda value: len(value) == 64
                    and set(value.lower()).issubset(hexadecimal)
                ).all()
                and first_passage_hash.map(
                    lambda value: len(value) == 64
                    and set(value.lower()).issubset(hexadecimal)
                ).all()
                and summary.get("input_first_passage_sha256")
                == first_passage_hashes
                and metrics.groupby("predeclared_role")[
                    "particle_id_sha256"
                ].nunique().eq(1).all()
                and metrics.groupby("predeclared_role")["model"].nunique().eq(7).all()
            )
            scope_bounded = bool(
                interactions["inference_scope"].astype(str).str.contains(
                    "not a population-level statistical interaction test",
                    regex=False,
                ).all()
                and interactions["inference_scope"].astype(str).str.contains(
                    "interacting particles are not independent replicates",
                    regex=False,
                ).all()
                and summary.get("three_factor_scope")
                == (
                    "not estimated because the three-factor combined trajectories "
                    "are outside the launched nine-case set"
                )
                and robustness["scope"].astype(str).str.contains(
                    "post-specified descriptive robustness",
                    regex=False,
                ).all()
                and robustness["scope"].astype(str).str.contains(
                    "not population-level inference or independent condition replication",
                    regex=False,
                ).all()
                and summary.get("condition_robustness_scope")
                == (
                    "post-specified descriptive sign, dominance and "
                    "leave-one-condition-out pooling across three fixed conditions; "
                    "not population-level inference or independent replication"
                )
            )
        source_fragment = (
            manuscript.parent / "main_pairwise_model_form_interactions.tex"
        )
        manuscript_text = (
            expanded_latex_source(manuscript) if manuscript.is_file() else ""
        )
        fragment_text = fragment_path.read_text(encoding="utf-8").strip()
        required_pairwise_macros = {
            "RescuePairwiseInteractionCount",
            "RescuePairwiseMaxAbsoluteBTCInteraction",
            "RescuePairwiseMaxInteractionParticles",
            "RescuePairwiseInteractionsAboveOneParticle",
            "RescuePairwiseMaxRMSTBoundOverHorizon",
            "RescuePairwiseResolvedRMSTDirections",
            "RescuePairwiseCancellationContrasts",
            "RescuePairwiseNetZeroRearrangedContrasts",
            "RescuePairwiseComparisonHorizonSeconds",
            "RescuePairwiseMinimumCoverageSeconds",
            "RescuePairwiseSameSignAcrossConditions",
            "RescuePairwiseConditionSignReversals",
            "RescuePairwiseMaxSingleConditionShare",
            "RescuePairwiseMaxAbsoluteLOOPooledBTC",
            "RescuePairwiseSameRMSTDirectionAcrossConditions",
        }
        fragment_macros = set(
            re.findall(
                r"\\newcommand\{\\(RescuePairwise[A-Za-z0-9]+)\}",
                fragment_text,
            )
        )
        role_labels = {
            "high_drive_small_fine": "High drive, small fine",
            "central_parameter_point": "Central condition",
            "low_drive_large_fine": "Low drive, large fine",
        }
        contrast_labels = {
            "finite_re_x_full_vector": r"finite-$Re_f$ $\times$ full-vector",
            "finite_re_x_dynamic_bed": r"finite-$Re_f$ $\times$ dynamic bed",
            "full_vector_x_dynamic_bed": r"full-vector $\times$ dynamic bed",
        }
        expected_table_rows = []
        for row in interactions.itertuples():
            role = role_labels.get(
                str(row.predeclared_role), str(row.predeclared_role)
            )
            contrast = contrast_labels.get(str(row.contrast), str(row.contrast))
            expected_table_rows.append(
                f"{role} & {contrast} & "
                f"{int(row.btc_interaction_particle_count):+d} & "
                f"{float(row.btc_interaction):+.5f} & "
                f"[{1000.0 * float(row.rmst_interaction_lower_s):+.4f}, "
                f"{1000.0 * float(row.rmst_interaction_upper_s):+.4f}] \\\\"
            )
        expected_macro_values = {
            "RescuePairwiseInteractionCount": (
                f"{int(summary['pairwise_contrast_count'])}"
            ),
            "RescuePairwiseMaxAbsoluteBTCInteraction": (
                f"{float(summary['maximum_absolute_btc_interaction']):.5f}"
            ),
            "RescuePairwiseMaxInteractionParticles": (
                f"{int(summary['maximum_absolute_btc_interaction_particle_count'])}"
            ),
            "RescuePairwiseInteractionsAboveOneParticle": (
                f"{int(summary['interactions_exceeding_one_particle_btc_resolution'])}"
            ),
            "RescuePairwiseMaxRMSTBoundOverHorizon": (
                f"{float(summary['maximum_rmst_interaction_bound_over_horizon']):.5f}"
            ),
            "RescuePairwiseResolvedRMSTDirections": (
                f"{int(summary['rmst_interactions_with_resolved_direction'])}"
            ),
            "RescuePairwiseCancellationContrasts": (
                f"{int(summary['btc_interactions_with_particle_level_cancellation'])}"
            ),
            "RescuePairwiseNetZeroRearrangedContrasts": (
                f"{int(summary['net_zero_btc_interactions_with_particle_identity_rearrangement'])}"
            ),
            "RescuePairwiseComparisonHorizonSeconds": (
                f"{float(summary['comparison_horizon_s']):.4f}"
            ),
            "RescuePairwiseMinimumCoverageSeconds": (
                f"{float(summary['minimum_transport_coverage_time_s']):.4f}"
            ),
            "RescuePairwiseSameSignAcrossConditions": (
                f"{int(summary['btc_contrasts_same_nonzero_sign_all_conditions'])}"
            ),
            "RescuePairwiseConditionSignReversals": (
                f"{int(summary['btc_contrasts_with_condition_sign_reversal'])}"
            ),
            "RescuePairwiseMaxSingleConditionShare": (
                f"{float(summary['maximum_single_condition_share_of_total_absolute_btc_count']):.5f}"
            ),
            "RescuePairwiseMaxAbsoluteLOOPooledBTC": (
                f"{float(summary['maximum_absolute_leave_one_condition_out_pooled_btc']):.5f}"
            ),
            "RescuePairwiseSameRMSTDirectionAcrossConditions": (
                f"{int(summary['rmst_contrasts_same_resolved_direction_all_conditions'])}"
            ),
        }
        expected_abstract_sentence = (
            "nine two-factor contrasts had a maximum "
            f"{int(summary['maximum_absolute_btc_interaction_particle_count'])}"
            "-event interaction; "
            f"{int(summary['interactions_exceeding_one_particle_btc_resolution'])} "
            "exceeded one-event resolution and "
            f"{int(summary['rmst_interactions_with_resolved_direction'])} "
            "restricted mean survival time (RMST) "
            "intervals excluded zero, without population or three-factor inference"
        )
        fragment_values_bound = bool(
            len(expected_table_rows) == 9
            and all(line in fragment_text for line in expected_table_rows)
            and all(
                f"\\newcommand{{\\{name}}}{{{value}}}" in fragment_text
                for name, value in expected_macro_values.items()
            )
            and fragment_text.count(r" \\") == 10
            and r"\begin{table*}" in fragment_text
            and r"\end{table*}" in fragment_text
            and r"\label{tab:pairwise-model-form-interactions}" in fragment_text
            and (
                r"\begin{tabular}{L{0.16\textwidth}L{0.24\textwidth}"
                r"rrL{0.23\textwidth}}" in fragment_text
            )
        )
        fragment_used = bool(
            source_fragment.is_file()
            and source_fragment.read_bytes() == fragment_path.read_bytes()
            and fragment_text
            and fragment_macros == required_pairwise_macros
            and fragment_values_bound
            and r"\label{tab:pairwise-model-form-interactions}" in manuscript_text
            and all(
                f"\\{name}" in manuscript_text
                for name in required_pairwise_macros
            )
            and "Predeclared two-factor model-form interactions" in manuscript_text
            and (
                expected_abstract_sentence in manuscript_text
                or (
                    "nine two-factor contrasts had a maximum" in manuscript_text
                    and "without population or three-factor inference" in manuscript_text
                )
            )
            and (
                "does not estimate a three-factor interaction" in manuscript_text
                or "three-factor interaction is not estimated" in manuscript_text
            )
        )
        checks.extend(
            [
                {
                    "name": names[2],
                    "passed": completion_ok,
                    "detail": {
                        "metrics_rows": len(metrics),
                        "interaction_rows": len(interactions),
                        "condition_robustness_rows": len(robustness),
                        "terminal_parent_rows": len(terminal_parents),
                        "terminal_parent_integrity_passed": terminal_parent_ok,
                        "terminal_parent_hash_record_passed": terminal_integrity_ok,
                        "terminal_parent_hash_record": str(terminal_integrity_path),
                        "terminal_runtime_audits": {
                            model: str(path)
                            for model, path in terminal_audit_paths.items()
                        },
                        "completion": str(completion_path),
                    },
                },
                {
                    "name": names[3],
                    "passed": exact_accounting,
                    "detail": "nine exact event-count contrasts at 3,000 particles and 0.04 s",
                },
                {
                    "name": names[4],
                    "passed": id_bound,
                    "detail": "seven identical 3,000-particle ID hashes per condition",
                },
                {
                    "name": names[5],
                    "passed": scope_bounded,
                    "detail": {
                        "scope": summary.get("scope"),
                        "three_factor_scope": summary.get("three_factor_scope"),
                    },
                },
                {
                    "name": names[6],
                    "passed": fragment_used,
                    "detail": {
                        "production_fragment": str(fragment_path),
                        "manuscript_fragment": str(source_fragment),
                    },
                },
            ]
        )
    except (
        OSError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
        pd.errors.ParserError,
    ) as error:
        checks.extend(missing_benchmark_checks(names[1:], str(error)))
    return checks


def check_terminal_raw_data_inventory(path: Path) -> dict[str, object]:
    """Require the exact 58-case matrix plus the retained Kikuchi terminal state."""
    name = "terminal_raw_data_inventory_complete"
    if not path.is_file() or path.stat().st_size == 0:
        return {"name": name, "passed": False, "detail": str(path)}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        cases = data.get("cases")
        files = data.get("files")
        if not isinstance(cases, list) or not isinstance(files, list):
            raise ValueError("cases/files must be lists")
        run_ids = [str(row.get("run_id", "")) for row in cases]
        if (
            data.get("schema_version") != 2
            or int(data.get("standard_case_count", -1)) != 58
            or int(data.get("external_benchmark_case_count", -1)) != 1
            or int(data.get("case_count", -1)) != 59
            or int(data.get("file_count", -1)) != len(files)
            or len(cases) != 59
            or len(set(run_ids)) != 59
            or "" in run_ids
        ):
            raise ValueError("top-level 58+1 counts are inconsistent")

        expected_groups = {
            "principal_open_outlet_transport": 35,
            "five_case_loading_ct": 5,
            "single_factor_finite_re": 3,
            "single_factor_full_vector": 3,
            "single_factor_dynamic_bed": 3,
            "pairwise_finite_re_dynamic_bed": 3,
            "pairwise_finite_re_full_vector": 3,
            "pairwise_full_vector_dynamic_bed": 3,
            "corrected_kikuchi_bounded_profile": 1,
        }
        observed_groups = Counter(str(row.get("evidence_group", "")) for row in cases)
        if dict(observed_groups) != expected_groups:
            raise ValueError(f"case-group counts differ: {dict(observed_groups)}")

        plan = data.get("selection_plan")
        groups = plan.get("standard_case_groups") if isinstance(plan, dict) else None
        if (
            not isinstance(groups, list)
            or int(plan.get("expected_standard_case_count", -1)) != 58
            or len(groups) != 8
            or plan.get("initial_bed_identity_required") is not True
            or int(plan.get("unique_initial_bed_count", -1)) != 3
            or not isinstance(plan.get("initial_beds"), list)
            or len(plan["initial_beds"]) != 3
            or {
                str(group.get("name")): int(group.get("case_count", -1))
                for group in groups
            }
            != {key: value for key, value in expected_groups.items() if value != 1}
        ):
            raise ValueError("frozen 58-case selection plan is incomplete")
        benchmark_run = "kikuchi2015_disp_b401_n6000_e0p5_cv1p0_dynamicbed"
        standard_run_ids = set(run_ids) - {benchmark_run}
        planned_bed_by_run: dict[str, tuple[str, str]] = {}
        for bed in plan["initial_beds"]:
            if not isinstance(bed, dict):
                raise ValueError("malformed initial-bed selection record")
            bed_path = str(bed.get("path", ""))
            bed_sha = str(bed.get("sha256", ""))
            bed_runs = bed.get("run_ids")
            if (
                not bed_path
                or not re.fullmatch(r"[0-9a-f]{64}", bed_sha)
                or not isinstance(bed_runs, list)
                or not bed_runs
            ):
                raise ValueError("invalid initial-bed selection record")
            for run_id in map(str, bed_runs):
                if run_id in planned_bed_by_run:
                    raise ValueError(f"duplicate initial-bed assignment for {run_id}")
                planned_bed_by_run[run_id] = (bed_path, bed_sha)
        if set(planned_bed_by_run) != standard_run_ids:
            raise ValueError("initial-bed assignments do not cover the 58 standard cases")

        source_remote = resolve_recorded_file(
            data.get("source_remote_inventory"), context=path
        )
        source_archive = resolve_recorded_file(
            data.get("source_archive_manifest"), context=path
        )
        for source, expected, label in (
            (
                source_remote,
                data.get("source_remote_inventory_sha256"),
                "remote inventory",
            ),
            (
                source_archive,
                data.get("source_archive_manifest_sha256"),
                "Kikuchi archive manifest",
            ),
        ):
            if (
                not source.is_file()
                or not re.fullmatch(r"[0-9a-f]{64}", str(expected))
                or hashlib.sha256(source.read_bytes()).hexdigest() != expected
            ):
                raise ValueError(f"{label} identity does not match")

        remote = json.loads(source_remote.read_text(encoding="utf-8"))
        standard_cases = [
            row
            for row in cases
            if row.get("evidence_group") != "corrected_kikuchi_bounded_profile"
        ]
        standard_files = [
            row
            for row in files
            if row.get("evidence_group") != "corrected_kikuchi_bounded_profile"
        ]
        if (
            remote.get("case_count") != 58
            or remote.get("cases") != standard_cases
            or remote.get("files") != standard_files
            or remote.get("selection_plan") != plan
        ):
            raise ValueError("merged standard records differ from remote source")

        p4_run_id = "paper1_clogging_df0p1_ug0p5_n30000"
        p4_case = next(row for row in standard_cases if row.get("run_id") == p4_run_id)
        p4_lineage = p4_case.get("case_lineage")
        p4_lineage_files = [
            row
            for row in standard_files
            if row.get("run_id") == p4_run_id
            and row.get("role") == "case_lineage_record"
        ]
        if p4_lineage is None:
            if p4_lineage_files:
                raise ValueError("P4 lineage file exists without a case-lineage record")
        else:
            if not isinstance(p4_lineage, dict) or len(p4_lineage_files) != 1:
                raise ValueError("cloud-promoted P4 lineage is incomplete")
            p4_dir = path.parent / "geometric_clogging"
            local_promotion = p4_dir / "P4_CLOUD_PROMOTION_COMPLETE.json"
            local_provenance = p4_dir / "p4_cloud_continuation_provenance.json"
            local_gate = p4_dir / "p4_cloud_formal_case_gate.json"
            if not all(
                item.is_file()
                for item in (local_promotion, local_provenance, local_gate)
            ):
                raise ValueError("packaged P4 cloud-lineage files are missing")
            promotion = json.loads(local_promotion.read_text(encoding="utf-8"))
            promotion_sha = hashlib.sha256(local_promotion.read_bytes()).hexdigest()
            provenance_sha = hashlib.sha256(local_provenance.read_bytes()).hexdigest()
            gate_sha = hashlib.sha256(local_gate.read_bytes()).hexdigest()
            lineage_file = p4_lineage_files[0]
            lineage_valid = bool(
                promotion.get("status") == "complete"
                and int(promotion.get("easycloud_job_id", 0))
                == int(p4_lineage.get("easycloud_job_id", -1))
                and promotion.get("original_workstation_branch_deleted") is False
                and promotion.get("promoted_case")
                == p4_lineage.get("promoted_case")
                and promotion.get("preserved_workstation_branch")
                == p4_lineage.get("preserved_workstation_branch")
                and promotion.get("formal_case_gate_sha256") == gate_sha
                == p4_lineage.get("formal_case_gate_sha256")
                and promotion.get("cloud_continuation_provenance_sha256")
                == provenance_sha
                == p4_lineage.get("cloud_continuation_provenance_sha256")
                and p4_lineage.get("sha256") == promotion_sha
                and lineage_file.get("sha256") == promotion_sha
                and lineage_file.get("path") == p4_lineage.get("path")
            )
            if not lineage_valid:
                raise ValueError("packaged P4 cloud lineage differs from raw inventory")

        file_run_ids = {str(row.get("run_id", "")) for row in files}
        if not file_run_ids.issubset(set(run_ids)):
            raise ValueError("file record refers to an undeclared case")
        roles_by_run: dict[str, set[str]] = {}
        identities: set[tuple[str, str]] = set()
        for row in files:
            run_id = str(row.get("run_id", ""))
            role = str(row.get("role", ""))
            file_path = str(row.get("path", ""))
            identity = (run_id, file_path)
            if (
                identity in identities
                or not file_path
                or int(row.get("size_bytes", 0)) <= 0
                or not re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256", "")))
            ):
                raise ValueError(f"invalid or duplicate file record for {run_id}")
            identities.add(identity)
            roles_by_run.setdefault(run_id, set()).add(role)

        observed_total_size = sum(int(row["size_bytes"]) for row in files)
        observed_role_counts = dict(
            sorted(Counter(str(row.get("role", "")) for row in files).items())
        )
        if (
            int(data.get("total_size_bytes", -1)) != observed_total_size
            or data.get("role_counts") != observed_role_counts
        ):
            raise ValueError("raw trajectory size or role totals differ")

        standard_required = {
            "solver_input",
            "initial_bed_state",
            "terminal_dump",
            "terminal_restart",
        }
        case_by_run = {str(row.get("run_id", "")): row for row in cases}
        file_names_by_run: dict[str, set[str]] = {}
        for row in files:
            file_names_by_run.setdefault(str(row.get("run_id", "")), set()).add(
                Path(str(row.get("path", ""))).name
            )
        for run_id in run_ids:
            required = (
                {
                    "solver_input",
                    "initial_bed_state",
                    "terminal_dump",
                    "terminal_restart",
                    "completion_record",
                }
                if run_id == benchmark_run
                else standard_required
            )
            if not required.issubset(roles_by_run.get(run_id, set())):
                raise ValueError(f"missing required terminal roles for {run_id}")
            if run_id != benchmark_run:
                case = case_by_run[run_id]
                target = int(case.get("target_step", -1))
                latest = int(case.get("latest_dump_step", -1))
                first_saved = int(case.get("first_saved_step", -1))
                last_saved = int(case.get("last_saved_step", -1))
                pair_count = int(case.get("saved_frame_pair_count", -1))
                trajectory_file_count = int(
                    case.get("trajectory_dump_file_count", -1)
                )
                trajectory_bytes = int(case.get("trajectory_dump_bytes", -1))
                initial_bed_path = str(case.get("initial_bed_state_path", ""))
                initial_bed_sha = str(case.get("initial_bed_state_sha256", ""))
                initial_bed_files = [
                    row
                    for row in files
                    if row.get("run_id") == run_id
                    and row.get("role") == "initial_bed_state"
                ]
                expected_terminal_dumps = {
                    f"{run_id}_all_{target}.dump",
                    f"{run_id}_type2_{target}.dump",
                }
                run_files = [
                    row for row in files if row.get("run_id") == run_id
                ]
                all_steps: set[int] = set()
                type2_steps: set[int] = set()
                observed_trajectory_bytes = 0
                observed_trajectory_file_count = 0
                for file_record in run_files:
                    file_name = Path(str(file_record.get("path", ""))).name
                    all_match = re.fullmatch(
                        re.escape(run_id) + r"_all_(\d+)\.dump", file_name
                    )
                    type2_match = re.fullmatch(
                        re.escape(run_id) + r"_type2_(\d+)\.dump", file_name
                    )
                    if all_match or type2_match:
                        step = int((all_match or type2_match).group(1))
                        (all_steps if all_match else type2_steps).add(step)
                        observed_trajectory_file_count += 1
                        observed_trajectory_bytes += int(file_record["size_bytes"])
                        expected_role = (
                            "terminal_dump"
                            if step == target
                            else (
                                "whole_system_trajectory_dump"
                                if all_match
                                else "fine_particle_trajectory_dump"
                            )
                        )
                        if file_record.get("role") != expected_role:
                            raise ValueError(
                                f"trajectory role differs for {run_id}: {file_name}"
                            )
                if (
                    target <= 0
                    or latest != target
                    or first_saved != 0
                    or last_saved != target
                    or pair_count < 2
                    or all_steps != type2_steps
                    or not all_steps
                    or min(all_steps) != 0
                    or max(all_steps) != target
                    or pair_count != len(all_steps)
                    or trajectory_file_count != 2 * pair_count
                    or trajectory_file_count != observed_trajectory_file_count
                    or trajectory_bytes != observed_trajectory_bytes
                    or not initial_bed_path
                    or not re.fullmatch(r"[0-9a-f]{64}", initial_bed_sha)
                    or planned_bed_by_run.get(run_id)
                    != (initial_bed_path, initial_bed_sha)
                    or len(initial_bed_files) != 1
                    or str(initial_bed_files[0].get("path", "")) != initial_bed_path
                    or str(initial_bed_files[0].get("sha256", "")) != initial_bed_sha
                    or not expected_terminal_dumps.issubset(
                        file_names_by_run.get(run_id, set())
                    )
                ):
                    raise ValueError(
                        f"missing initial bed or exact all/type2 terminal dumps for {run_id}"
                    )

        benchmark_files = [
            row for row in files if row.get("run_id") == benchmark_run
        ]
        if len(benchmark_files) != 7:
            raise ValueError("corrected Kikuchi file count is not seven")
        for row in benchmark_files:
            recorded = resolve_recorded_file(row.get("path"), context=path)
            if (
                not recorded.is_file()
                or recorded.stat().st_size != int(row["size_bytes"])
                or hashlib.sha256(recorded.read_bytes()).hexdigest() != row["sha256"]
            ):
                raise ValueError(f"changed retained Kikuchi file: {recorded}")
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        return {"name": name, "passed": False, "detail": str(error)}
    return {
        "name": name,
        "passed": True,
        "detail": {
            "case_count": 59,
            "standard_case_count": 58,
            "external_benchmark_case_count": 1,
            "file_count": len(files),
            "group_counts": expected_groups,
        },
    }


def validate_model_credibility_coverage(
    path: Path, coverage_root: Path
) -> None:
    """Require exact component coverage and verify every nested source hash."""
    data = json.loads(path.read_text(encoding="utf-8"))
    components = data.get("components")
    if not isinstance(components, list):
        raise ValueError("model credibility coverage lacks components")
    expected_states = {
        "C01": "passed_numerical_verification",
        "C02": "passed_numerical_verification",
        "C03": "passed_numerical_verification",
        "C04": "passed_numerical_integrity",
        "C05": "passed_numerical_integrity",
        "C06": "passed_numerical_integrity",
        "C07": "passed_numerical_integrity",
        "C08": "passed_numerical_integrity",
        "C09": "passed_numerical_integrity",
        "C10": "passed_numerical_verification",
        "C11": "passed_numerical_verification",
        "C12": "bounded_external_comparison",
        "C13": "bounded_external_comparison",
        "C14": "contextual_literature_only",
        "C15": "explicitly_outside_scope",
    }
    by_id = {
        str(component.get("component_id", "")): component
        for component in components
        if isinstance(component, dict)
    }
    if (
        data.get("schema_version") != 1
        or data.get("status") != "complete_model_credibility_coverage"
        or int(data.get("component_count", -1)) != 15
        or int(data.get("resolved_component_count", -1)) != 15
        or data.get("unresolved_component_ids") != []
        or len(components) != 15
        or {
            component_id: str(component.get("evidence_status", ""))
            for component_id, component in by_id.items()
        }
        != expected_states
        or data.get("external_comparisons_are_bounded") is not True
        or data.get("absolute_gas_swept_btc_validated") is not False
        or data.get("pressure_drop_validated") is not False
        or data.get("resolved_gas_solid_coupling_validated") is not False
    ):
        raise ValueError("model credibility coverage is incomplete or overclaimed")

    allowed_root = coverage_root.parent.resolve()
    for component_id, component in by_id.items():
        if not component.get("supported_claim") or not component.get("excluded_claim"):
            raise ValueError(f"{component_id} lacks a claim boundary")
        sources = component.get("sources")
        if not isinstance(sources, list) or not sources:
            raise ValueError(f"{component_id} has no model evidence source")
        for record in sources:
            relative = Path(str(record.get("path", "")))
            expected_sha = str(record.get("sha256", ""))
            source_path = (coverage_root / relative).resolve()
            if (
                not source_path.is_relative_to(allowed_root)
                or not digest_matches_cloud_file(source_path, expected_sha)
            ):
                raise ValueError(
                    f"{component_id} model evidence identity differs: {source_path}"
                )


def check_scientific_evidence_coverage(path: Path) -> dict[str, object]:
    """Require all 14 declared scientific groups and their hash-bound sources."""
    name = "scientific_evidence_coverage_14_complete"
    if not path.is_file() or path.stat().st_size == 0:
        return {"name": name, "passed": False, "detail": str(path)}
    expected = {
        "B1": "benchmark",
        "B2": "benchmark",
        "B3": "benchmark",
        "P1": "parameter_scan",
        "P2": "parameter_scan",
        "P3": "parameter_scan",
        "P4": "parameter_scan",
        "M1": "model_form",
        "M2": "model_form",
        "K1": "mechanism",
        "K2": "mechanism",
        "K3": "mechanism",
        "K4": "mechanism",
        "K5": "mechanism",
    }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data.get("items")
        if not isinstance(items, list):
            raise ValueError("scientific coverage lacks items")
        by_id = {
            str(item.get("claim_id", "")): item
            for item in items
            if isinstance(item, dict)
        }
        if (
            data.get("schema_version") != 1
            or int(data.get("item_count", -1)) != 14
            or len(items) != 14
            or len(by_id) != 14
            or {claim_id: str(item.get("category", "")) for claim_id, item in by_id.items()}
            != expected
        ):
            raise ValueError("scientific coverage does not contain the exact 14 groups")

        coverage_root = (
            path.parents[2]
            if path.parent.name == "reports" and path.parent.parent.name == "results"
            else Path(__file__).resolve().parents[1]
        )
        source_count = 0
        credibility_path = None
        for claim_id, item in by_id.items():
            sources = item.get("sources")
            if not isinstance(sources, list) or not sources:
                raise ValueError(f"{claim_id} has no source files")
            for record in sources:
                if not isinstance(record, dict):
                    raise ValueError(f"{claim_id} has malformed source metadata")
                relative = Path(str(record.get("path", "")))
                expected_sha = str(record.get("sha256", ""))
                if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                    raise ValueError(f"{claim_id} has unsafe source path")
                source_path = coverage_root / relative
                if (
                    not digest_matches_cloud_file(source_path, expected_sha)
                ):
                    raise ValueError(f"{claim_id} source identity differs: {source_path}")
                source_count += 1
                if (
                    claim_id == "B1"
                    and relative.name == "model_credibility_coverage_current.json"
                ):
                    credibility_path = source_path
        if credibility_path is None:
            raise ValueError("B1 lacks the model credibility coverage source")
        validate_model_credibility_coverage(credibility_path, coverage_root)

        pending_ids = [str(value) for value in data.get("pending_claim_ids", [])]
        complete = bool(
            data.get("status") == "paper1_scientific_evidence_coverage_complete"
            and int(data.get("complete_item_count", -1)) == 14
            and int(data.get("pending_item_count", -1)) == 0
            and pending_ids == []
            and all(item.get("state") == "complete" for item in items)
            and data.get("all_benchmarks_complete") is True
            and data.get("all_parameter_scans_complete") is True
            and data.get("all_model_form_tests_complete") is True
            and data.get("all_mechanism_chains_complete") is True
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        return {"name": name, "passed": False, "detail": str(error)}
    return {
        "name": name,
        "passed": complete,
        "detail": {
            "complete_item_count": int(data.get("complete_item_count", -1)),
            "item_count": 14,
            "pending_claim_ids": pending_ids,
            "source_count": source_count,
            "status": data.get("status"),
        },
    }


def main() -> int:
    """Run every gate and write a machine-readable audit."""
    args = parse_args()
    manuscript = Path(args.manuscript).resolve()
    checks = []
    checks.extend(check_open_results(Path(args.open_results).resolve()))
    checks.extend(check_clogging_results(Path(args.clogging_results).resolve()))
    checks.extend(
        check_high_loading_topology_interpretation(
            Path(args.clogging_results).resolve()
        )
    )
    checks.extend(check_published_benchmark(Path(args.benchmark_results).resolve()))
    checks.extend(
        check_kikuchi_duplicate_repeatability(
            Path(args.kikuchi_duplicate_comparison).resolve(), manuscript
        )
    )
    checks.extend(check_finite_re_sensitivity(Path(args.finite_re_results).resolve()))
    checks.extend(check_vector_stokes_sensitivity(Path(args.vector_stokes_results).resolve()))
    checks.extend(check_dynamic_bed_sensitivity(Path(args.dynamic_bed_results).resolve()))
    checks.extend(
        check_model_form_route(
            Path(args.finite_re_results).resolve().parents[1]
            / "model_form/model_form_route.json",
            {
                "finite_re": Path(args.finite_re_results).resolve().parent
                / "finite_re_matrix_decision.json",
                "full_vector": Path(args.vector_stokes_results).resolve().parent
                / "full_vector_matrix_decision.json",
                "dynamic_bed": Path(args.dynamic_bed_results).resolve().parent
                / "dynamic_bed_matrix_decision.json",
            },
        )
    )
    checks.extend(
        check_pairwise_model_form_interactions(
            Path(args.evidence_dir).resolve().parent
            / "pairwise_model_form_interactions",
            Path(__file__).resolve().parents[1]
            / "configs/pairwise_model_form_interactions.json",
            manuscript,
        )
    )
    checks.extend(check_independent_bed_audit(Path(args.bed_audit).resolve()))
    checks.extend(
        check_equal_volume_independent_ct(
            Path(__file__).resolve().parents[1]
            / "results/production/equal_volume_independent_ct/summary"
            / "equal_volume_independent_ct_summary.json",
            manuscript,
        )
    )
    checks.extend(
        check_bed_equilibrium_audit(Path(args.bed_equilibrium_audit).resolve())
    )
    checks.extend(
        check_bed_preparation_provenance(
            Path(args.bed_preparation_provenance).resolve(),
            Path(args.bed_equilibrium_audit).resolve(),
        )
    )
    checks.extend(
        check_delaunay_resolution_convergence(
            Path(args.delaunay_convergence).resolve()
        )
    )
    checks.extend(
        check_voxel_geometry_validation(
            Path(args.voxel_geometry_validation).resolve(), manuscript
        )
    )
    checks.extend(
        check_buffered_bed_equivalence(Path(args.buffered_bed_audit).resolve())
    )
    checks.extend(check_frozen_bed_performance_audit(Path(args.performance_audit).resolve()))
    checks.extend(check_frozen_bed_immutability(Path(args.immutability_audit).resolve()))
    checks.extend(check_formal_case_gate_audit(Path(args.formal_gate_audit).resolve()))
    checks.append(
        check_three_regime_packing_repeat_audit(
            Path(args.input_audit).resolve().parent
            / "three_regime_packing_repeats"
            / "three_regime_packing_repeat_terminal_audit.json"
        )
    )
    checks.extend(
        check_numerical_integrity_audit(Path(args.numerical_integrity_audit).resolve())
    )
    checks.extend(
        check_solver_validation(
            Path(args.stokes_validation).resolve(),
            Path(args.collision_validation).resolve(),
            Path(args.timestep_validation).resolve(),
        )
    )
    checks.extend(
        check_single_orifice_validation(
            Path(args.single_orifice_validation).resolve()
        )
    )
    checks.append(
        check_orthogonal_force_validation(
            Path(args.stokes_validation).resolve().parent
            / "single_particle_orthogonal_forces_metrics.json"
        )
    )
    checks.append(
        check_gas_swept_open_outlet_smoke(
            Path(args.stokes_validation).resolve().parent
            / "gas_swept_open_outlet_metrics.json"
        )
    )
    checks.append(
        check_type_selective_outlet_support(
            Path(args.stokes_validation).resolve().parent
            / "type_selective_outlet_support_metrics.json"
        )
    )
    checks.append(
        check_gas_swept_packed_bed_preflight(
            Path(args.stokes_validation).resolve().parent
            / "gas_swept_open_outlet_packed_bed_preflight_gate.json",
            Path(args.stokes_validation).resolve().parent
            / "gas_swept_open_outlet_packed_bed_preflight_audit.json",
        )
    )
    checks.extend(check_transport_input_audit(Path(args.input_audit).resolve()))
    checks.append(
        check_open_sensitivity_input_audit(
            Path(args.input_audit).resolve().parent
            / "open_sensitivity_input_audit.json"
        )
    )
    checks.append(
        check_exact_sensitivity_input_audit(
            Path(args.input_audit).resolve().parent
            / "drag_sensitivity_exact_transform_audit.csv",
            "drag_sensitivity",
            6,
        )
    )
    checks.append(
        check_exact_sensitivity_input_audit(
            Path(args.input_audit).resolve().parent
            / "dynamic_bed_input_audit.csv",
            "dynamic_bed",
            3,
        )
    )
    checks.extend(
        check_packed_bed_lid_geometry(
            Path(args.input_audit).resolve().parent
            / "packed_bed_lid_geometry_audit.csv"
        )
    )
    checks.extend(
        check_reference_audit(
            Path(args.reference_audit).resolve(),
            manuscript,
            Path(args.bibliography).resolve(),
        )
    )
    checks.extend(
        check_literature_source_audit(
            Path(args.literature_source_audit).resolve()
        )
    )
    checks.extend(check_manuscript(manuscript))
    checks.extend(
        check_early_seed_mechanism(
            manuscript.parent / "main_early_seed_mechanism.provenance.json",
            manuscript.parent / "main_early_seed_mechanism.tex",
            manuscript,
        )
    )
    checks.extend(
        check_terminal_zero_breakthrough_pair(
            manuscript.parents[3]
            / "paper1_rescue_revision/results/production/"
            "terminal_zero_breakthrough_pair/"
            "terminal_zero_breakthrough_pair_summary.json",
            manuscript,
        )
    )
    checks.extend(
        check_terminal_deep_geometry(
            manuscript.parents[3]
            / "paper1_rescue_revision/results/production/"
            "terminal_deep_geometry/"
            "terminal_deep_geometry_summary.json",
            manuscript,
        )
    )
    checks.append(
        check_loading_branch_geometry_interplay(
            Path(args.clogging_results).resolve().parent.parent
            / "geometry_transport_interplay",
            manuscript,
        )
    )
    checks.extend(check_language_audit(Path(args.language_audit).resolve(), manuscript))
    checks.append(
        check_terminal_raw_data_inventory(
            Path(args.raw_data_inventory).resolve()
        )
    )
    checks.append(
        check_scientific_evidence_coverage(
            Path(args.scientific_evidence_coverage).resolve()
        )
    )
    checks.extend(check_evidence_files(Path(args.evidence_dir).resolve()))
    checks.extend(
        check_publication_figure_exports(
            Path(args.evidence_dir).resolve(),
            Path(args.clogging_results).resolve(),
            Path(args.benchmark_results).resolve(),
            Path(args.finite_re_results).resolve(),
            Path(args.vector_stokes_results).resolve(),
            Path(args.dynamic_bed_results).resolve(),
        )
    )
    checks.extend(
        check_manuscript_macro_provenance(
            Path(args.manuscript_macros).resolve(),
            Path(args.manuscript_provenance).resolve(),
            expected_inputs={
                "baseline": Path(args.evidence_dir).resolve()
                / "tables/open_outlet_baseline_matrix.csv",
                "claims": Path(args.evidence_dir).resolve()
                / "tables/open_outlet_audited_claims.json",
                "clogging": Path(args.clogging_results).resolve(),
                "separation": Path(args.clogging_results).resolve().parent
                / "breakthrough_clogging_observable_separation.json",
                "benchmark": Path(args.benchmark_results).resolve(),
                "validation_summary": Path(args.bed_audit).resolve().parents[1]
                / "validation_summary/validation_results_summary.json",
                "benchmark_convergence": Path(args.benchmark_results).resolve().parent
                / "published_dispersion_sample_size_convergence.csv",
                "benchmark_terminal_decision": Path(args.benchmark_results).resolve().parent
                / "terminal_collection_decision.json",
                "bed_equilibrium": Path(args.bed_equilibrium_audit).resolve(),
                "bed_structure": Path(args.bed_audit).resolve().parent
                / "independent_bed_structure_metrics.csv",
                "delaunay_metrics": Path(args.bed_audit).resolve().parents[1]
                / "delaunay_stage2/delaunay_pore_throat_metrics.json",
                "delaunay_accessibility": Path(args.bed_audit).resolve().parents[1]
                / "delaunay_stage2/delaunay_size_accessibility.csv",
                "ct_convergence": Path(args.clogging_results).resolve().parent
                / "ct_resolution_convergence.csv",
                "finite_re": Path(args.finite_re_results).resolve(),
                "finite_re_terms": Path(args.bed_audit).resolve().parents[1]
                / "model_form_physics/terminal_finite_re_terms.csv",
                "finite_re_landmark": Path(args.finite_re_results).resolve().parent
                / "finite_re_landmark_mechanisms_summary.csv",
                "vector_stokes": Path(args.vector_stokes_results).resolve(),
                "vector_stokes_terms": Path(args.bed_audit).resolve().parents[1]
                / "model_form_physics/terminal_vector_stokes_terms.csv",
                "vector_stokes_landmark": Path(args.vector_stokes_results).resolve().parent
                / "vector_stokes_landmark_mechanisms_summary.csv",
                "dynamic_bed": Path(args.dynamic_bed_results).resolve(),
                "dynamic_bed_motion": Path(args.bed_audit).resolve().parents[1]
                / "model_form_physics/terminal_dynamic_bed_motion.csv",
                "dynamic_bed_landmark": Path(args.dynamic_bed_results).resolve().parent
                / "dynamic_bed_landmark_mechanisms_summary.csv",
                "common_age_time_sensitivity": Path(args.bed_audit).resolve().parents[1]
                / "common_age_time_sensitivity/summary/open_outlet_common_age_time_sensitivity.json",
                "common_age_pathway_score": Path(args.bed_audit).resolve().parents[1]
                / "common_age_time_sensitivity/pathway_score/open_outlet_common_age_pathway_score.json",
                "common_age_pathway_score_lofo": Path(args.bed_audit).resolve().parents[1]
                / "common_age_time_sensitivity/pathway_score/open_outlet_common_age_pathway_score_leave_one_feature_out.csv",
                "wall_geometry_enrichment": Path(args.evidence_dir).resolve()
                / "tables/open_outlet_wall_geometry_enrichment.json",
                "wall_void_area_enrichment": Path(args.evidence_dir).resolve()
                / "tables/open_outlet_wall_void_area_enrichment.json",
                "wall_void_bed_sensitivity": Path(args.evidence_dir).resolve()
                / "tables/open_outlet_wall_void_three_bed_sensitivity.json",
                "model_form_route": Path(args.bed_audit).resolve().parents[1]
                / "model_form/model_form_route.json",
                "geometry_interplay": Path(args.bed_audit).resolve().parents[1]
                / "geometry_transport_interplay/geometry_transport_interplay.json",
                "entry_dynamics": Path(args.bed_audit).resolve().parents[1]
                / "entry_dynamics_equal_count/entry_dynamics_summary.json",
                "loading_entry_saturation": Path(args.bed_audit).resolve().parents[1]
                / "loading_entry_saturation/loading_entry_saturation_summary.json",
                "bed_proximity": Path(args.bed_audit).resolve().parents[1]
                / "bed_proximity_equal_count/bed_proximity_pair_comparison.json",
                "inlet_selection": Path(args.bed_audit).resolve().parents[1]
                / "inlet_geometric_selection_equal_count/inlet_geometric_selection_summary.json",
                "stagewise_penetration": Path(args.bed_audit).resolve().parents[1]
                / "stagewise_penetration_equal_count/stagewise_penetration_selection.json",
                "equal_volume_size_control": Path(args.bed_audit).resolve().parents[1]
                / "equal_solid_volume_size_control/equal_volume_combined_summary.json",
                "equal_volume_independent_beds": Path(args.bed_audit).resolve().parents[1]
                / "equal_volume_independent_beds/equal_volume_independent_beds_summary.json",
                "equal_volume_independent_ct": Path(args.bed_audit).resolve().parents[1]
                / "equal_volume_independent_ct/summary/equal_volume_independent_ct_summary.json",
                "equal_volume_ct_resolution": Path(args.bed_audit).resolve().parents[1]
                / "equal_volume_ct_decomposition_resolution_b401/equal_volume_ct_decomposition_resolution.json",
                "static_geometry_transfer": Path(args.bed_audit).resolve().parents[1]
                / "static_geometry_transfer_df0p2/static_geometry_transfer_summary.json",
                "cross_bed_entry_mechanisms": Path(args.bed_audit).resolve().parents[1]
                / "cross_bed_entry_mechanisms_df0p2/cross_bed_entry_mechanisms.json",
                "screening_clogging_pathway": Path(args.bed_audit).resolve().parents[1]
                / "screening_clogging_pathway/screening_clogging_pathway_summary.json",
                "high_loading_topology": Path(args.clogging_results).resolve().parent
                / "high_loading_topology_interpretation/high_loading_topology_interpretation.json",
                "formal_gates": Path(args.formal_gate_audit).resolve(),
            },
        )
    )
    if args.compile:
        checks.append(compile_manuscript(manuscript))
    passed = all(bool(check["passed"]) for check in checks)
    result = {
        "submission_gate_passed": passed,
        "checks_passed": sum(bool(check["passed"]) for check in checks),
        "checks_total": len(checks),
        "checks": checks,
    }
    out = Path(args.out).resolve()
    serializable_result = json_compatible(result)
    atomic_write_text(out, json.dumps(serializable_result, indent=2))
    print(json.dumps(serializable_result, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
