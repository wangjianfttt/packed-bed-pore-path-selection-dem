#!/usr/bin/env python3
"""Build a hash-bound component evidence and claim-boundary matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RESOLVED_STATES = {
    "passed_numerical_verification",
    "passed_numerical_integrity",
    "bounded_external_comparison",
    "contextual_literature_only",
    "explicitly_outside_scope",
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one evidence file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(root: Path, relative: str) -> tuple[Path, dict[str, Any]]:
    """Load one required JSON object below the project root."""
    path = root / relative
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return path, payload


def evidence_source(path: Path, root: Path) -> dict[str, str]:
    """Describe one local evidence source relative to the project root."""
    return {
        "path": Path(os.path.relpath(path, root)).as_posix(),
        "sha256": sha256(path),
    }


def require(condition: bool, message: str) -> None:
    """Reject an incomplete or contradictory evidence source."""
    if not condition:
        raise ValueError(message)


def build_coverage(root: Path, methods_path: Path) -> dict[str, Any]:
    """Build the complete model-component evidence matrix."""
    methods_path = methods_path.resolve()
    methods = " ".join(methods_path.read_text(encoding="utf-8").split())

    stokes_path, stokes = load_json(
        root, "results/validation/single_particle_stokes_metrics.json"
    )
    require(
        int(stokes.get("sample_count", 0)) >= 100
        and float(stokes.get("normalized_rmse", 1.0)) <= 1.0e-4,
        "Axial Stokes verification is incomplete",
    )

    orthogonal_path, orthogonal = load_json(
        root,
        "results/validation/single_particle_orthogonal_forces_metrics.json",
    )
    require(
        orthogonal.get("passed") is True
        and int(orthogonal.get("sample_count", 0)) >= 100,
        "Orthogonal drag-gravity verification is incomplete",
    )
    max_orthogonal_rmse = max(
        float(orthogonal[key])
        for key in (
            "vx_normalized_rmse",
            "vz_normalized_rmse",
            "x_normalized_rmse",
            "z_normalized_rmse",
        )
    )

    collision_path, collision = load_json(
        root,
        "results/validation/fine_bed_collision_limitforce_calibrated/"
        "fine_bed_collision_timestep_audit.json",
    )
    require(
        collision.get("gate_dt_over_rayleigh_lt_0p1") is True
        and collision.get("gate_restitution_change_lt_0p01") is True,
        "Hertz collision or time-step refinement did not pass",
    )

    equilibrium_path, equilibrium = load_json(
        root, "results/validation/bed_reequilibration_audit.json"
    )
    require(
        equilibrium.get("all_three_beds_passed") is True
        and int(equilibrium.get("case_count", 0)) == 3
        and int(equilibrium.get("passed_count", 0)) == 3,
        "Three-bed equilibration evidence is incomplete",
    )

    bed_path, beds = load_json(
        root,
        "results/production/bed_realizations_stage2/"
        "independent_bed_structure_audit.json",
    )
    require(
        int(beds.get("bed_count", 0)) == 3
        and beds.get("coordinate_hashes_unique") is True
        and beds.get("macroscopic_structure_comparable") is True
        and beds.get("pore_network_comparable") is True,
        "Independent-bed structural repeatability is incomplete",
    )

    immutable_path, immutable = load_json(
        root, "results/validation/frozen_bed_immutability_audit.json"
    )
    exclusion_path, exclusion = load_json(
        root, "results/validation/frozen_bed_pair_exclusion_audit.json"
    )
    require(
        immutable.get("exact_bed_immutability_passed") is True
        and int(immutable.get("changed_bed_particle_count", -1)) == 0
        and exclusion.get("equivalent_within_tolerance") is True
        and exclusion.get("control_solver_error") is False
        and exclusion.get("excluded_solver_error") is False,
        "Frozen-bed implementation evidence is incomplete",
    )

    outlet_path, outlet = load_json(
        root, "results/validation/type_selective_outlet_support_metrics.json"
    )
    require(
        outlet.get("passed") is True
        and outlet.get("bed_particle_retained") is True
        and outlet.get("fine_particle_crossed_support_plane") is True
        and outlet.get("fine_particle_backward_after_crossing") is False
        and outlet.get("fine_particle_absent_at_final") is True,
        "Type-selective open-outlet verification is incomplete",
    )

    lid_path, lid = load_json(
        root, "results/validation/packed_bed_lid_geometry_audit.json"
    )
    require(
        lid.get("all_lid_geometry_gates_passed") is True
        and int(lid.get("beds", 0)) == 3,
        "Physical packed-section lid verification is incomplete",
    )

    formal_path, formal = load_json(
        root,
        "results/production/formal_case_gates/formal_case_gate_audit.json",
    )
    synthesis_path, synthesis = load_json(
        root,
        "results/production/open_outlet_evidence/tables/"
        "open_outlet_synthesis_input_provenance.json",
    )
    require(
        formal.get("all_35_formal_case_gates_passed") is True
        and int(formal.get("case_count", 0)) == 35
        and int(formal.get("passed_case_count", 0)) == 35
        and formal.get("dangerous_neighbor_builds_all_35_audited_zero") is True
        and formal.get("all_35_log_sequences_monotonic") is True
        and formal.get("all_35_duplicate_executors_absent") is True
        and synthesis.get("status") == "complete_terminal_synthesis_sources"
        and int(synthesis.get("case_count", 0)) == 35
        and len(synthesis.get("cases", {})) == 35,
        "The 35-trajectory terminal integrity chain is incomplete",
    )

    delaunay_path, delaunay = load_json(
        root,
        "results/production/delaunay_stage2/"
        "delaunay_resolution_convergence.json",
    )
    require(
        delaunay.get("delaunay_resolution_convergence_passed") is True
        and delaunay.get("resolution_15_metrics", {}).get(
            "all_formal_sizes_outlet_connected"
        )
        is True,
        "Delaunay resolution convergence is incomplete",
    )

    voxel_path, voxel = load_json(
        root,
        "results/production/voxel_geometry_validation/"
        "voxel_geometry_validation.json",
    )
    require(
        voxel.get("all_predeclared_checks_passed") is True,
        "Voxel-geometry verification is incomplete",
    )

    orifice_path, orifice = load_json(
        root,
        "results/production/siahaan2020_single_orifice/"
        "siahaan2020_validation_summary.json",
    )
    require(
        orifice.get("status") == "complete"
        and int(orifice.get("case_count", 0)) == 36
        and int(orifice.get("complete_parameter_groups", 0)) == 6,
        "Siahaan single-orifice comparison is incomplete",
    )
    orifice_metrics = orifice["predefined_reference_group"]["metrics"]
    position_path, position_response = load_json(
        root,
        "results/production/siahaan2020_single_orifice/"
        "siahaan2020_position_response.json",
    )
    require(
        position_response.get("status") == "complete"
        and position_response.get("release_positions") == list("ABCDEF"),
        "Siahaan release-position response is incomplete",
    )
    position_metrics = position_response["present_dem"]
    experiment_position_metrics = position_response["experiment"]

    benchmark_r_path, benchmark_r = load_json(
        root,
        "results/production/validation_summary/"
        "completed_benchmarks_r_validation.json",
    )
    require(
        benchmark_r.get("status") == "complete_benchmarks_r_validation"
        and benchmark_r.get("backend") == "R_only"
        and benchmark_r.get("terminal_mode") is True
        and int(benchmark_r.get("check_count", 0)) >= 27
        and benchmark_r.get("all_checks_passed") is True,
        "Independent R recomputation of completed benchmarks is incomplete",
    )

    dispersion_path = (
        root
        / "results/production/published_benchmark/"
        "published_dispersion_validation_metrics.csv"
    )
    with dispersion_path.open(encoding="utf-8", newline="") as handle:
        dispersion_rows = list(csv.DictReader(handle))
    require(len(dispersion_rows) == 1, "Expected one selected Kikuchi result")
    dispersion = dispersion_rows[0]
    require(
        dispersion.get("status") == "complete"
        and dispersion.get("corrected_evidence_verified") == "True"
        and dispersion.get("profile_stability_passed") == "True",
        "Corrected Kikuchi comparison is incomplete",
    )
    dispersion_digitization_path, dispersion_digitization = load_json(
        root,
        "results/production/published_benchmark/"
        "kikuchi_digitization_robustness.json",
    )
    require(
        dispersion_digitization.get("status")
        == "complete_conservative_digitization_robustness_bound"
        and dispersion_digitization.get(
            "amplitude_acceptance_impossible_within_digitization_boxes"
        )
        is True
        and float(
            dispersion_digitization.get(
                "conservative_nrmse_lower_bound", 0.0
            )
        )
        > 0.20,
        "Kikuchi digitization-robustness bound is incomplete",
    )

    literature_path, literature = load_json(
        root, "results/literature_evidence/primary_source_audit.json"
    )
    require(
        literature.get("all_primary_sources_passed") is True
        and literature.get("allowed_gap_statement_is_bounded") is True,
        "Primary-source context is incomplete or unbounded",
    )

    bibliography_path = methods_path.parent / "paper1_references.bib"
    manuscript_path = methods_path.parent / "main_rescue_working.tex"
    crushing_scope_path, crushing_scope = load_json(
        root, "results/literature_evidence/crushing_dem_scope_record.json"
    )
    require(bibliography_path.is_file(), f"Missing bibliography: {bibliography_path}")
    require(manuscript_path.is_file(), f"Missing working manuscript: {manuscript_path}")
    bibliography = bibliography_path.read_text(encoding="utf-8")
    manuscript = " ".join(manuscript_path.read_text(encoding="utf-8").split())
    require(
        "10.1016/j.fusengdes.2021.112606" in bibliography
        and "10.1016/j.fusengdes.2023.113929" in bibliography
        and "10.1007/s41365-025-01806-0" in bibliography
        and "Wang2021CrushableCeramicBed" in manuscript
        and "Wang2023PebbleCrushingTheory" in manuscript
        and "Wang2026CrushingEvolution" in manuscript
        and "particles are unbreakable" in manuscript
        and "fracture-generated fines" in manuscript
        and "crushing-mediated structural evolution are outside scope" in manuscript,
        "Crushable-DEM prior art or the unbreakable-particle boundary is incomplete",
    )
    require(
        crushing_scope.get("status") == "complete_crushable_dem_scope_record"
        and crushing_scope.get("doi") == "10.1007/s41365-025-01806-0"
        and len(crushing_scope.get("foundational_context", [])) == 2
        and "unbreakable particles" in crushing_scope.get("paper1_boundary", ""),
        "Crushable-DEM scientific scope record is incomplete",
    )

    def row(
        component_id: str,
        component: str,
        evidence_class: str,
        evidence_status: str,
        quantitative_check: str,
        supported_claim: str,
        excluded_claim: str,
        anchors: list[str],
        paths: list[Path],
    ) -> dict[str, Any]:
        require(
            evidence_status in RESOLVED_STATES,
            f"Unresolved evidence state for {component_id}",
        )
        missing = [anchor for anchor in anchors if anchor not in methods]
        require(not missing, f"Missing manuscript anchors for {component_id}: {missing}")
        return {
            "component_id": component_id,
            "component": component,
            "evidence_class": evidence_class,
            "evidence_status": evidence_status,
            "quantitative_check": quantitative_check,
            "supported_claim": supported_claim,
            "excluded_claim": excluded_claim,
            "manuscript_anchors": anchors,
            "sources": [evidence_source(path, root) for path in paths],
        }

    rows = [
        row(
            "C01",
            "Velocity-dependent axial Stokes force",
            "analytical_verification",
            "passed_numerical_verification",
            (
                f"normalized RMSE={float(stokes['normalized_rmse']):.3g}; "
                f"n={int(stokes['sample_count'])}"
            ),
            "The prescribed one-way axial Stokes force is implemented correctly.",
            "This does not resolve pore-scale gas velocity or pressure feedback.",
            ["single-particle relaxation solution"],
            [stokes_path, benchmark_r_path],
        ),
        row(
            "C02",
            "Orthogonal drag and gravity",
            "analytical_verification",
            "passed_numerical_verification",
            f"maximum normalized RMSE={max_orthogonal_rmse:.3g}",
            "Force direction, integration and drag-to-weight scale identity are correct.",
            "This does not validate packed-bed transport magnitude.",
            ["contact-free case combined axial", "Orthogonal drag and gravity"],
            [orthogonal_path, benchmark_r_path],
        ),
        row(
            "C03",
            "Hertz contact and production time step",
            "numerical_component_verification",
            "passed_numerical_verification",
            (
                f"e_n={float(collision['selected_measured_restitution']):.6f}; "
                f"dt/t_R={float(collision['selected_dt_over_minimum_rayleigh']):.5f}"
            ),
            "The selected dry normal-contact response and fine-particle time step are resolved.",
            (
                "Particles are unbreakable; cohesion, wear, roughness, irregular shape, "
                "fracture-generated fines and crushing-mediated structural evolution "
                "are outside scope."
            ),
            ["head-on Hertz collision", "transport time step is selected"],
            [
                collision_path,
                benchmark_r_path,
                crushing_scope_path,
                bibliography_path,
                methods_path,
            ],
        ),
        row(
            "C04",
            "Packed-bed preparation and equilibration",
            "numerical_integrity",
            "passed_numerical_integrity",
            "3/3 independently generated 10,000-particle beds passed terminal settling checks",
            "The retained beds are mechanically settled under the production stiffness.",
            "They are numerical realizations, not experimental packing replicas.",
            ["Three independent insertion seeds generate beds that are settled"],
            [equilibrium_path],
        ),
        row(
            "C05",
            "Independent packed-bed structure",
            "repeatability_check",
            "passed_numerical_integrity",
            (
                f"packing fraction mean={float(beds['packing_fraction_mean']):.6f}; "
                f"SD={float(beds['packing_fraction_sd']):.3g}"
            ),
            "Bulk structure and pore-network descriptors are repeatable across three unique beds.",
            "Three beds do not establish population-wide packing uncertainty.",
            ["independent b501 and b601 packed beds"],
            [bed_path],
        ),
        row(
            "C06",
            "Frozen-bed implementation",
            "solver_implementation_check",
            "passed_numerical_integrity",
            (
                f"changed bed particles={int(immutable['changed_bed_particle_count'])}; "
                f"pair-exclusion speedup={float(exclusion['speedup']):.3f}"
            ),
            "The baseline skeleton is exactly immobile and pair exclusion preserves trajectories.",
            "The baseline does not represent bed rearrangement or stress evolution.",
            ["Frozen bed skeleton (baseline)"],
            [immutable_path, exclusion_path],
        ),
        row(
            "C07",
            "Type-selective open outlet",
            "solver_boundary_check",
            "passed_numerical_integrity",
            "bed retained; fine particle crossed without reversal and was removed",
            "The outlet support retains type-1 bed particles while permitting type-2 passage.",
            "This does not validate the absolute packed-bed breakthrough curve.",
            ["type-1-only outlet support"],
            [outlet_path],
        ),
        row(
            "C08",
            "Physical packed section and lid",
            "geometry_boundary_check",
            "passed_numerical_integrity",
            (
                f"clearance={1e6 * float(lid['minimum_clearance_m']):.3f}--"
                f"{1e6 * float(lid['maximum_clearance_m']):.3f} um"
            ),
            "The simulated packed section excludes an unintended freeboard bypass.",
            "Near-wall porosity and wall-adjacent paths remain physical parts of the geometry.",
            ["prevents an unintended freeboard bypass"],
            [lid_path],
        ),
        row(
            "C09",
            "Terminal trajectory integrity and particle accounting",
            "campaign_integrity",
            "passed_numerical_integrity",
            (
                f"{int(formal['passed_case_count'])}/{int(formal['case_count'])} "
                "formal trajectories passed"
            ),
            "All principal trajectories have monotone logs, unique execution and hash-bound particle-ID accounting.",
            "Numerical integrity does not provide external validation of BTC magnitude.",
            ["baseline 35-trajectory transport design"],
            [formal_path, synthesis_path],
        ),
        row(
            "C10",
            "Delaunay pore accessibility",
            "numerical_resolution_check",
            "passed_numerical_verification",
            (
                "15-vs-30 relative widest-path error="
                f"{float(delaunay['resolution_15_metrics']['relative_widest_path_error_vs_30']):.4g}"
            ),
            "The reported static accessibility metrics are converged to the declared face resolution.",
            "Static accessibility alone does not determine finite-time passage.",
            ["Delaunay tessellation"],
            [delaunay_path],
        ),
        row(
            "C11",
            "Numerical-CT voxelization",
            "analytical_geometry_verification",
            "passed_numerical_verification",
            (
                "maximum volume error="
                f"{100 * float(voxel['maximum_absolute_relative_error_at_50um']):.4f}% "
                "at 50 um and "
                f"{100 * float(voxel['maximum_absolute_relative_error_at_25um']):.4f}% "
                "at 25 um"
            ),
            "Sphere rasterization and overlap-union volume handling satisfy declared errors.",
            "No experimental CT segmentation or solved pressure field is validated.",
            ["Numerical-CT voxelization"],
            [voxel_path, benchmark_r_path],
        ),
        row(
            "C12",
            "Single pore-throat passage",
            "external_component_comparison",
            "bounded_external_comparison",
            (
                f"mean error={float(orifice_metrics['mean_relative_error_percent']):.2f}%; "
                f"RMSE={float(orifice_metrics['rmse_s']):.4f} s; "
                f"position r={float(orifice_metrics['pearson_r']):.3f}; "
                f"position range={float(position_metrics['position_range_s']):.5f}/"
                f"{float(experiment_position_metrics['position_range_s']):.3f} s "
                f"({100 * float(position_metrics['position_range_ratio_vs_experiment']):.2f}%)"
            ),
            "The ensemble gravity/contact passage-time scale is reproduced.",
            "The observed release-position response and gas-swept BTC remain unvalidated.",
            ["Siahaan et al."],
            [orifice_path, position_path, benchmark_r_path],
        ),
        row(
            "C13",
            "Packed-bed radial dispersion",
            "external_packed_bed_comparison",
            "bounded_external_comparison",
            (
                f"r={float(dispersion['correlation']):.4f}; "
                "range-normalized RMSE="
                f"{float(dispersion['rmse_normalized_by_experimental_range']):.4f}; "
                "digitization-robust lower bound="
                f"{float(dispersion_digitization['conservative_nrmse_lower_bound']):.4f}"
            ),
            (
                "The collection-conditional radial-profile shape is highly "
                "correlated with the experiment."
            ),
            "The amplitude criterion, absolute recovery and gas-solid coupling are not validated.",
            ["Kikuchi et al.", "absolute recovery and gas-solid coupling remain unvalidated"],
            [dispersion_path, dispersion_digitization_path, benchmark_r_path],
        ),
        row(
            "C14",
            "Transient outlet and bed-state literature",
            "contextual_experimental_comparison",
            "contextual_literature_only",
            f"{int(literature['source_count'])} primary sources passed source checks",
            "Published transient discharge, recovery, holdup and pressure responses establish engineering context.",
            "Their observables and operating conditions are not transferred as the present cumulative BTC.",
            ["Transient outlet response and bed state"],
            [literature_path],
        ),
        row(
            "C15",
            "Resolved gas phase and pressure",
            "declared_model_boundary",
            "explicitly_outside_scope",
            "No resolved gas-phase solver or pressure-drop validation claim",
            "The paper reports controlled within-design DEM contrasts and a porosity-only resistance estimate.",
            "Local pore flow, pressure feedback, turbulence and absolute pressure drop are outside scope.",
            ["Resolved gas phase", "No validation claim"],
            [methods_path],
        ),
    ]

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete_model_credibility_coverage",
        "component_count": len(rows),
        "resolved_component_count": sum(
            row["evidence_status"] in RESOLVED_STATES for row in rows
        ),
        "unresolved_component_ids": [
            row["component_id"]
            for row in rows
            if row["evidence_status"] not in RESOLVED_STATES
        ],
        "external_comparisons_are_bounded": all(
            row["evidence_status"] == "bounded_external_comparison"
            for row in rows
            if row["evidence_class"].startswith("external_")
        ),
        "independent_r_benchmark_checks": int(benchmark_r["check_count"]),
        "independent_r_benchmark_checks_passed": True,
        "absolute_gas_swept_btc_validated": False,
        "pressure_drop_validated": False,
        "resolved_gas_solid_coupling_validated": False,
        "interpretation": (
            "Every represented model component has direct numerical evidence, "
            "a bounded external comparison, contextual literature, or an explicit "
            "outside-scope declaration. No component row validates absolute "
            "gas-swept BTC, pressure drop, or resolved gas-solid coupling."
        ),
        "components": rows,
    }


def render_markdown(coverage: dict[str, Any]) -> str:
    """Render the compact human-readable coverage matrix."""
    lines = [
        "# Paper 1 model credibility coverage",
        "",
        (
            f"Resolved components: {coverage['resolved_component_count']}/"
            f"{coverage['component_count']}."
        ),
        "",
        "| ID | Model component | Evidence state | Supported claim | Excluded claim |",
        "|---|---|---|---|---|",
    ]
    for row in coverage["components"]:
        lines.append(
            f"| {row['component_id']} | {row['component']} | "
            f"{row['evidence_status']} | {row['supported_claim']} | "
            f"{row['excluded_claim']} |"
        )
    lines.extend(["", coverage["interpretation"], ""])
    return "\n".join(lines)


def main() -> None:
    """Parse paths and write JSON, CSV and Markdown outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--methods", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()

    coverage = build_coverage(args.root.resolve(), args.methods.resolve())
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(coverage, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    fields = [
        "component_id",
        "component",
        "evidence_class",
        "evidence_status",
        "quantitative_check",
        "supported_claim",
        "excluded_claim",
    ]
    with args.out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in coverage["components"])
    args.out_md.write_text(render_markdown(coverage), encoding="utf-8")
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()
