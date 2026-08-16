#!/usr/bin/env python3
"""Bind four completed R-rendered validation figures to frozen numerical inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path


FORMATS = ("pdf", "eps", "tiff", "png", "svg")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one input or output artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(path: Path, retries: int = 0) -> Path:
    """Require one nonempty artifact and return its resolved path."""
    resolved = path.resolve()
    for _ in range(retries):
        if resolved.is_file() and resolved.stat().st_size > 0:
            return resolved
        time.sleep(0.25)
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise ValueError(f"Missing or empty artifact: {resolved}")
    return resolved


def input_records(paths: dict[str, Path]) -> dict[str, dict[str, object]]:
    """Build named input records with absolute paths, sizes, and hashes."""
    records: dict[str, dict[str, object]] = {}
    for name, path in paths.items():
        source = require(path)
        records[name] = {
            "path": str(source),
            "bytes": source.stat().st_size,
            "sha256": sha256(source),
        }
    return records


def output_records(stem: Path) -> dict[str, dict[str, object]]:
    """Build output records for all formal and review formats."""
    records: dict[str, dict[str, object]] = {}
    for suffix in FORMATS:
        # Synology Drive can expose a newly closed render a few seconds after
        # R returns. Wait only for formal render outputs, never for inputs.
        output = require(stem.with_suffix(f".{suffix}"), retries=120)
        records[suffix] = {
            "path": str(output),
            "bytes": output.stat().st_size,
            "sha256": sha256(output),
        }
    return records


def write(path: Path, payload: dict[str, object]) -> None:
    """Write one stable, human-readable JSON record."""
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def bind(root: Path) -> list[Path]:
    """Create the four R-only figure records and return their paths."""
    root = root.resolve()
    production = root / "results" / "production"
    validation = root / "results" / "validation"
    renderer = require(root / "scripts" / "render_completed_validation_figures.R")
    renderer_record = {
        "path": str(renderer),
        "bytes": renderer.stat().st_size,
        "sha256": sha256(renderer),
    }
    created = datetime.now(timezone.utc).isoformat()
    written: list[Path] = []
    benchmark_validation_path = require(
        production / "validation_summary" / "completed_benchmarks_r_validation.json"
    )
    benchmark_validation = json.loads(
        benchmark_validation_path.read_text(encoding="utf-8")
    )
    if not (
        benchmark_validation.get("status") == "complete_benchmarks_r_validation"
        and benchmark_validation.get("backend") == "R_only"
        and benchmark_validation.get("terminal_mode") is True
        and int(benchmark_validation.get("check_count", 0)) >= 27
        and benchmark_validation.get("all_checks_passed") is True
    ):
        raise ValueError("Completed benchmark R validation is incomplete")
    benchmark_validation_record = {
        "path": str(benchmark_validation_path),
        "sha256": sha256(benchmark_validation_path),
        "status": benchmark_validation["status"],
        "check_count": int(benchmark_validation["check_count"]),
    }

    solver_dir = production / "solver_verification"
    collision_dir = validation / "fine_bed_collision_limitforce_calibrated" / "dt5p0em10"
    collision_metrics = json.loads(
        require(collision_dir / "collision_metrics.json").read_text(encoding="utf-8")
    )
    voxel_path = require(
        production / "voxel_geometry_validation" / "voxel_geometry_validation.csv"
    )
    import csv

    with voxel_path.open(encoding="utf-8", newline="") as stream:
        voxel_rows = list(csv.DictReader(stream))
    error_at = lambda ratio: max(
        100.0 * float(row["absolute_relative_volume_error"])
        for row in voxel_rows
        if abs(float(row["voxel_size_over_radius"]) - ratio) < 1.0e-12
    )
    solver_metadata = {
        "schema_version": 2,
        "status": "complete",
        "backend": "R_only",
        "created_at_utc": created,
        "r_script": renderer_record,
        "panel_count": 4,
        "panel_layout": "2x2 component-verification grid",
        "figure_size_mm": [183, 128],
        "collision_target_restitution": 0.5,
        "collision_measured_restitution": float(
            collision_metrics["measured_restitution"]
        ),
        "maximum_voxel_volume_error_at_h_over_r_0p1_percent": error_at(0.1),
        "maximum_voxel_volume_error_at_h_over_r_0p05_percent": error_at(0.05),
        "scope": (
            "Analytical checks of prescribed force integration, contact response, "
            "and centre-sampled voxel geometry; not experimental validation of "
            "gas-swept packed-bed transport or CT segmentation."
        ),
        "benchmark_r_validation": benchmark_validation_record,
        "input_sha256": input_records(
            {
                "stokes_velocity": validation / "single_particle_stokes_velocity.csv",
                "orthogonal_forces": validation / "single_particle_orthogonal_forces.csv",
                "collision_trajectory": collision_dir / "trajectory.csv",
                "collision_metrics": collision_dir / "collision_metrics.json",
                "voxel_geometry": voxel_path,
                "benchmark_r_validation": benchmark_validation_path,
            }
        ),
        "output_sha256": output_records(
            solver_dir / "paper1_solver_verification"
        ),
    }
    solver_path = solver_dir / "paper1_solver_verification_figure.json"
    write(solver_path, solver_metadata)
    written.append(solver_path)

    sia_dir = production / "siahaan2020_single_orifice"
    sia_summary = json.loads(
        require(sia_dir / "siahaan2020_validation_summary.json").read_text(
            encoding="utf-8"
        )
    )
    sia_metadata = {
        "schema_version": 1,
        "status": "complete",
        "backend": "R_only",
        "created_at_utc": created,
        "r_script": renderer_record,
        "panel_count": 2,
        "figure_size_mm": [183, 83],
        "source_doi": sia_summary["source_doi"],
        "predefined_reference_group": sia_summary["predefined_reference_group"],
        "scope": sia_summary["validation_scope"],
        "benchmark_r_validation": benchmark_validation_record,
        "input_sha256": input_records(
            {
                "transit_times": sia_dir / "siahaan2020_transit_times.csv",
                "parameter_sensitivity": sia_dir
                / "siahaan2020_parameter_sensitivity.csv",
                "validation_summary": sia_dir / "siahaan2020_validation_summary.json",
                "benchmark_r_validation": benchmark_validation_path,
            }
        ),
        "output_sha256": output_records(
            sia_dir / "siahaan2020_single_orifice_validation"
        ),
    }
    sia_path = sia_dir / "siahaan2020_single_orifice_validation_figure.json"
    write(sia_path, sia_metadata)
    written.append(sia_path)

    delaunay_dir = production / "delaunay_stage2"
    delaunay_metrics_path = require(
        delaunay_dir / "delaunay_pore_throat_metrics.json"
    )
    delaunay_metrics = json.loads(delaunay_metrics_path.read_text(encoding="utf-8"))
    if delaunay_metrics.get("bed_data_path"):
        bed_path = require(Path(str(delaunay_metrics["bed_data_path"])))
        expected_bed_hash = str(delaunay_metrics["bed_data_sha256"])
    else:
        bed_path = require(
            root
            / "results/partial/inlet_ct_resolution_inputs/"
            "paper1_bed_b401_reequilibrated_stage2_90gpa.data"
        )
        ct_metadata = json.loads(
            (
                production
                / "geometric_clogging/geometric_clogging_ct_metadata.json"
            ).read_text(encoding="utf-8")
        )
        expected_bed_hash = str(ct_metadata["accepted_bed_data_sha256"])
    if sha256(bed_path) != expected_bed_hash:
        raise ValueError("Accepted-bed data differ from the Delaunay metrics record")
    delaunay_metadata = {
        "schema_version": 1,
        "status": "complete",
        "backend": "R_only",
        "created_at_utc": created,
        "r_script": renderer_record,
        "panel_count": 3,
        "figure_size_mm": [179, 116],
        "bed_particles": int(delaunay_metrics["bed_particles"]),
        "method_boundary": delaunay_metrics["method_boundary"],
        "scope": (
            "Delaunay-face geometric accessibility proxy; not a flow, drag, "
            "contact-residence-time, or wall-channel calculation."
        ),
        "input_sha256": input_records(
            {
                "accepted_bed": bed_path,
                "throat_distribution": delaunay_dir
                / "delaunay_bulk_throat_distribution.csv",
                "size_accessibility": delaunay_dir / "delaunay_size_accessibility.csv",
                "pore_throat_metrics": delaunay_metrics_path,
            }
        ),
        "output_sha256": output_records(
            delaunay_dir / "delaunay_pore_throat_accessibility"
        ),
    }
    delaunay_path = delaunay_dir / "delaunay_pore_throat_accessibility_figure.json"
    write(delaunay_path, delaunay_metadata)
    written.append(delaunay_path)

    kikuchi_dir = production / "published_benchmark"
    stability_path = require(kikuchi_dir / "kikuchi_profile_stability.json")
    stability = json.loads(stability_path.read_text(encoding="utf-8"))
    with require(
        kikuchi_dir / "published_dispersion_validation_metrics.csv"
    ).open(encoding="utf-8", newline="") as stream:
        metric_rows = list(csv.DictReader(stream))
    if len(metric_rows) != 1:
        raise ValueError("Kikuchi metric table must contain one selected run")
    metric = metric_rows[0]
    kikuchi_metadata = {
        "schema_version": 2,
        "status": "complete_bounded_disagreement",
        "backend": "R_only",
        "created_at_utc": created,
        "r_script": renderer_record,
        "run_id": stability["run_id"],
        "panel_count": 4,
        "figure_size_mm": [183, 133],
        "panels": {
            "a": "collection-conditional radial profiles",
            "b": "area-weighted radial cumulative distributions",
            "c": "terminal profile-drift ratios relative to predeclared stability limits",
            "d": "finite-window particle-ID first-passage history",
        },
        "profile_stability_passed": bool(stability["profile_stability_passed"]),
        "experiment_shape_agreement_passed": bool(
            stability["experiment_shape_agreement_passed"]
        ),
        "finite_window_crossing_fraction": float(metric["crossing_fraction"]),
        "scope": stability["scope"],
        "benchmark_r_validation": benchmark_validation_record,
        "input_sha256": input_records(
            {
                "radial_profiles": kikuchi_dir / "radial_collection_profiles.csv",
                "first_passage_events": kikuchi_dir
                / "published_dispersion_first_passage_events.csv",
                "validation_metrics": kikuchi_dir
                / "published_dispersion_validation_metrics.csv",
                "profile_stability": stability_path,
                "digitized_experiment": root
                / "results"
                / "published_benchmark"
                / "kikuchi2015_digitized_profile.csv",
                "digitized_published_dem": root
                / "results"
                / "published_benchmark"
                / "kikuchi2015_digitized_calculation_profile.csv",
                "benchmark_r_validation": benchmark_validation_path,
            }
        ),
        "output_sha256": output_records(
            kikuchi_dir / "published_dispersion_validation"
        ),
    }
    kikuchi_path = kikuchi_dir / "published_dispersion_validation_figure.json"
    write(kikuchi_path, kikuchi_metadata)
    written.append(kikuchi_path)
    return written


def main() -> int:
    """Parse the project root and write all four bindings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    args = parser.parse_args()
    paths = bind(Path(args.project_root))
    print(json.dumps({"status": "complete", "metadata": [str(p) for p in paths]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
