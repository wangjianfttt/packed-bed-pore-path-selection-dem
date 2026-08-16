#!/usr/bin/env python3
"""Bind completed R mechanism figures to their frozen numerical tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


FORMATS = ("pdf", "eps", "tiff", "png", "svg")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(path: Path) -> Path:
    path = path.resolve()
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f"Missing or empty artifact: {path}")
    return path


def records(paths: dict[str, Path]) -> dict[str, dict[str, object]]:
    return {
        name: {
            "path": str(source := require(path)),
            "bytes": source.stat().st_size,
            "sha256": sha256(source),
        }
        for name, path in paths.items()
    }


def outputs(stem: Path) -> dict[str, dict[str, object]]:
    return records({suffix: stem.with_suffix(f".{suffix}") for suffix in FORMATS})


def write(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def bind(root: Path) -> list[Path]:
    root = root.resolve()
    production = root / "results" / "production"
    renderer = require(root / "scripts" / "render_completed_mechanism_figures.R")
    renderer_record = {
        "path": str(renderer),
        "bytes": renderer.stat().st_size,
        "sha256": sha256(renderer),
    }
    mechanism_validation_path = require(
        production
        / "validation_summary"
        / "completed_mechanisms_r_validation.json"
    )
    mechanism_validation = json.loads(
        mechanism_validation_path.read_text(encoding="utf-8")
    )
    if not (
        mechanism_validation.get("status")
        == "complete_mechanisms_r_validation"
        and mechanism_validation.get("backend") == "R_only"
        and mechanism_validation.get("terminal_mode") is True
        and int(mechanism_validation.get("check_count", 0)) >= 25
        and mechanism_validation.get("all_checks_passed") is True
    ):
        raise ValueError("K1--K4 independent R validation is incomplete")
    created = datetime.now(timezone.utc).isoformat()
    open_root = production / "open_outlet_evidence"
    tables = open_root / "tables"
    figures = open_root / "figures"
    written: list[Path] = []

    criterion_path = require(tables / "open_outlet_criterion_sensitivity.csv")
    with criterion_path.open(encoding="utf-8", newline="") as stream:
        criteria = list(csv.DictReader(stream))
    seeds = sorted(int(row["release_seed"]) for row in criteria)
    criterion_windows = sorted({float(row["observation_time_s"]) for row in criteria})
    inserted_counts = sorted({int(float(row["inserted_count_final"])) for row in criteria})
    if criterion_windows != [0.12] or inserted_counts != [3000]:
        raise ValueError("Reporting-sensitivity table does not retain the frozen 0.12 s/3000-particle design")
    count_closure = all(
        abs(
            float(row["btc_final"])
            - int(float(row["outlet_count_final"])) / int(float(row["inserted_count_final"]))
        )
        <= 1.0e-12
        for row in criteria
    )
    reporting = {
        "schema_version": 3,
        "status": "complete",
        "backend": "R_only",
        "created_at_utc": created,
        "r_script": renderer_record,
        "panel_count": 2,
        "release_realization_count": len(seeds),
        "release_seeds": seeds,
        "observation_windows_s": [0.04, 0.08, 0.12],
        "count_based_btc_reporting_levels": [0.005, 0.01, 0.02],
        "criterion_observation_window_s": criterion_windows[0],
        "supplied_particles_per_realization": inserted_counts[0],
        "all_insertions_complete": True,
        "final_btc_unique_count_closure": count_closure,
        "saved_frame_interval_censoring_complete": True,
        "first_attainment_intervals_explicit": True,
        "right_censoring_explicit": True,
        "scope": (
            "Finite-window count-based reporting sensitivity. The plotted levels "
            "are not physical critical thresholds; unreached levels are "
            "right-censored at the run endpoint."
        ),
        "input_sha256": records(
            {
                "observation_window_realizations": tables
                / "open_outlet_observation_window_realizations.csv",
                "criterion_sensitivity": criterion_path,
            }
        ),
        "output_sha256": outputs(figures / "open_outlet_reporting_sensitivity"),
    }
    reporting_path = figures / "open_outlet_reporting_sensitivity_figure.json"
    write(reporting_path, reporting)
    written.append(reporting_path)

    models_path = require(tables / "mechanistic_model_comparison.json")
    models = json.loads(models_path.read_text(encoding="utf-8"))
    if len(models) != 7 or any(len(model["loocv_predicted_btc"]) != 25 for model in models):
        raise ValueError("Descriptor model table does not contain seven complete 25-case fits")
    descriptor = {
        "schema_version": 1,
        "status": "complete",
        "backend": "R_only",
        "created_at_utc": created,
        "r_script": renderer_record,
        "panel_count": 3,
        "model_count": 7,
        "baseline_case_count": 25,
        "scope": (
            "Case-wise and held-out predictive comparisons plus direct near-equal "
            "force-ratio contrasts; the figure does not claim a universal scalar threshold."
        ),
        "input_sha256": records(
            {
                "baseline_matrix": tables / "open_outlet_baseline_matrix.csv",
                "model_comparison": models_path,
                "near_equal_force_ratio_pairs": tables
                / "open_outlet_near_equal_fdw_pairs.csv",
            }
        ),
        "output_sha256": outputs(figures / "mechanistic_descriptor_comparison"),
    }
    descriptor_path = figures / "mechanistic_descriptor_comparison_figure.json"
    write(descriptor_path, descriptor)
    written.append(descriptor_path)

    ct_dir = production / "equal_volume_independent_ct" / "summary"
    ct_summary_path = require(ct_dir / "equal_volume_independent_ct_summary.json")
    ct_summary = json.loads(ct_summary_path.read_text(encoding="utf-8"))
    equal_volume = {
        "schema_version": 1,
        "status": "complete",
        "backend": "R_only",
        "created_at_utc": created,
        "r_script": renderer_record,
        "panel_count": 4,
        "bed_count": int(ct_summary["bed_count"]),
        "bed_seeds": ct_summary["bed_seeds"],
        "all_beds_same_response_direction": bool(
            ct_summary["all_beds_same_response_direction"]
        ),
        "scope": ct_summary["physical_scope"],
        "input_sha256": records(
            {
                "endpoint_metrics": ct_dir / "equal_volume_independent_ct_metrics.csv",
                "paired_metrics": ct_dir / "equal_volume_independent_ct_paired.csv",
                "summary": ct_summary_path,
                "independent_r_validation": mechanism_validation_path,
            }
        ),
        "output_sha256": outputs(ct_dir / "equal_volume_independent_ct"),
    }
    equal_volume_path = ct_dir / "equal_volume_independent_ct_figure.json"
    write(equal_volume_path, equal_volume)
    written.append(equal_volume_path)

    seed_dir = root / "results" / "partial" / "seed_variability_evolution_20260723_19p44ms"
    early_dir = production / "early_seed_mechanism"
    early_seed = {
        "schema_version": 2,
        "status": "complete_bounded_prebreakthrough_mechanism",
        "backend": "R_only",
        "created_at_utc": created,
        "r_script": renderer_record,
        "panel_count": 4,
        "case_count": 7,
        "release_seed_case_count": 5,
        "packed_bed_case_count": 3,
        "common_frame_count": 25,
        "outlet_event_observed": False,
        "scope": (
            "Pre-breakthrough case-level path-selection evidence; not terminal BTC "
            "uncertainty and not an independent-particle confidence interval."
        ),
        "input_sha256": records(
            {
                "summary": seed_dir / "partial_seed_variability_summary.json",
                "endpoint_cases": seed_dir / "partial_seed_variability.csv",
                "evolution_cases": seed_dir / "partial_seed_evolution_cases.csv",
                "evolution_metrics": seed_dir / "partial_seed_evolution_metrics.csv",
                "persistence": seed_dir / "partial_leading_cohort_persistence.csv",
                "membership": seed_dir / "partial_leading_cohort_membership.csv",
            }
        ),
        "output_sha256": outputs(early_dir / "early_seed_mechanism"),
    }
    early_path = early_dir / "early_seed_mechanism_figure.json"
    write(early_path, early_seed)
    written.append(early_path)

    def resolve_passage(run_id: str) -> Path:
        candidates = (
            production
            / "early_cohort_terminal_link"
            / "analysis_root"
            / "cases"
            / run_id
            / "particle_first_passage.csv",
            production
            / "preterminal_complete8_wall_bands_v11_20260724"
            / "cases"
            / run_id
            / "particle_first_passage.csv",
            production
            / "terminal_long_window_b401_r401_preflight"
            / "cases"
            / run_id
            / "particle_first_passage.csv",
            production
            / "common_age_time_sensitivity"
            / "age_0p0025"
            / "cases"
            / run_id
            / "particle_first_passage.csv",
        )
        found = [path for path in candidates if path.is_file()]
        if not found:
            raise ValueError(f"First-passage table is missing for {run_id}")
        return found[0]

    passage_runs = {
        "retained_side": "paper1_rescue_open_df0p025_ug1_b401_r401_t0p04",
        "intermediate": "paper1_rescue_open_df0p0225_ug2_b401_r401_t0p12",
        "mobile_side": "paper1_rescue_open_df0p02_ug3_b401_r401_t0p04",
        "depth_pair_high_fdw": "paper1_rescue_open_df0p0225_ug1p5_b401_r401_t0p04",
    }
    first_passage = {
        "schema_version": 1,
        "status": "complete",
        "backend": "R_only",
        "created_at_utc": created,
        "r_script": renderer_record,
        "panel_count": 4,
        "selected_run_count": 4,
        "distribution_effect_scope": "within-run Cliff's delta; no particle-level independence",
        "coupling_scope": "within-run descriptive Spearman association at common observed age",
        "scope": (
            "Finite-window first-passage, common-age pathway separation, and serial "
            "depth selection; censored particles remain explicit and are not converted "
            "to crossing events."
        ),
        "input_sha256": records(
            {
                "first_passage_summary": tables / "open_outlet_first_passage_summary.csv",
                "distribution_effect_sizes": tables
                / "open_outlet_landmark_distribution_effect_sizes.csv",
                "geometry_coupling": tables / "open_outlet_landmark_geometry_coupling.csv",
                **{
                    name: resolve_passage(run_id)
                    for name, run_id in passage_runs.items()
                },
            }
        ),
        "output_sha256": outputs(figures / "open_outlet_first_passage_survival"),
    }
    first_passage_path = figures / "open_outlet_first_passage_survival_figure.json"
    write(first_passage_path, first_passage)
    written.append(first_passage_path)

    independent_dir = production / "equal_volume_independent_beds_terminal"
    static_dir = production / "static_dynamic_entry_mechanism"
    static_dynamic = {
        "schema_version": 2,
        "status": "complete",
        "backend": "R_only",
        "created_at_utc": created,
        "r_script": renderer_record,
        "panel_count": 4,
        "bed_seeds": [401, 501, 601],
        "scope": (
            "Three completed independent packed beds at equal supplied fine-solid "
            "volume. Static accessibility, realized entry and dynamic-path metrics "
            "are descriptive bed-level comparisons, not population uncertainty."
        ),
        "input_sha256": records(
            {
                "equal_volume_independent_beds": independent_dir
                / "equal_volume_independent_beds.csv",
                "static_geometry_transfer": production
                / "static_geometry_transfer_df0p2"
                / "static_geometry_transfer_metrics.csv",
                "cross_bed_entry_mechanisms": production
                / "cross_bed_entry_mechanisms_df0p2"
                / "cross_bed_entry_mechanisms.csv",
                "independent_r_validation": mechanism_validation_path,
            }
        ),
        "output_sha256": outputs(static_dir / "static_dynamic_entry_mechanism_dense"),
    }
    static_path = static_dir / "static_dynamic_entry_mechanism_dense.json"
    write(static_path, static_dynamic)
    written.append(static_path)

    wall_summary = json.loads(
        require(tables / "open_outlet_wall_void_area_enrichment.json").read_text(
            encoding="utf-8"
        )
    )
    wall_events_path = require(tables / "open_outlet_wall_void_first_passage_events.csv")
    with wall_events_path.open(encoding="utf-8", newline="") as stream:
        wall_events = list(csv.DictReader(stream))
    if len(wall_events) != 42 or int(wall_summary["resolved_events"]) != 42:
        raise ValueError("Wall-void mechanism inputs do not contain 42 resolved events")
    baseline_matrix_path = require(tables / "open_outlet_baseline_matrix.csv")
    condition_path = require(tables / "open_outlet_wall_void_condition_consistency.csv")
    directional_result_path = require(tables / "open_outlet_directional_wall_enrichment.json")
    directional_primary_path = require(tables / "open_outlet_directional_wall_enrichment_primary.csv")
    with condition_path.open(encoding="utf-8", newline="") as stream:
        condition_rows = list(csv.DictReader(stream))
    source_by_run: dict[str, str] = {}
    event_count_by_run: dict[str, int] = {}
    for row in wall_events:
        run_id = str(row["run_id"])
        source_hash = str(row["source_particle_first_passage_sha256"])
        if run_id in source_by_run and source_by_run[run_id] != source_hash:
            raise ValueError(f"Particle-source hash changes within {run_id}")
        source_by_run[run_id] = source_hash
        event_count_by_run[run_id] = event_count_by_run.get(run_id, 0) + 1
    particle_sources = []
    for run_id, source_hash in sorted(source_by_run.items()):
        source_path = require(
            root
            / "results/partial/completed_transport_preflight_34of35/cases"
            / run_id
            / "particle_first_passage.csv"
        )
        if sha256(source_path) != source_hash:
            raise ValueError(f"Particle-source table differs from event record for {run_id}")
        particle_sources.append(
            {
                "run_id": run_id,
                "path": str(source_path),
                "sha256": source_hash,
                "resolved_events": event_count_by_run[run_id],
            }
        )
    wall_outputs = outputs(figures / "open_outlet_wall_void_mechanism")
    wall_void = {
        "schema_version": 2,
        "status": "complete_formal_baseline_mechanism_figure",
        "backend": "R_only",
        "created_at_utc": created,
        "r_script": renderer_record,
        "panel_count": 5,
        "resolved_events": 42,
        "events_within_0p5dp": sum(
            str(row["first_crossing_within_0p5dp_of_any_wall"]).lower()
            in {"true", "1"}
            for row in wall_events
        ),
        "events_within_1dp": sum(
            str(row["first_crossing_within_1dp_of_any_wall"]).lower()
            in {"true", "1"}
            for row in wall_events
        ),
        "matrix_path": str(baseline_matrix_path),
        "matrix_sha256": sha256(baseline_matrix_path),
        "wall_result_path": str(tables / "open_outlet_wall_void_area_enrichment.json"),
        "wall_result_sha256": sha256(tables / "open_outlet_wall_void_area_enrichment.json"),
        "event_table": {
            "path": str(wall_events_path),
            "sha256": sha256(wall_events_path),
            "rows": len(wall_events),
        },
        "condition_table": {
            "path": str(condition_path),
            "sha256": sha256(condition_path),
            "rows": len(condition_rows),
            "crossing_conditions": len({row["run_id"] for row in condition_rows}),
        },
        "directional_wall_result": {
            "path": str(directional_result_path),
            "sha256": sha256(directional_result_path),
        },
        "directional_wall_primary_table": {
            "path": str(directional_primary_path),
            "sha256": sha256(directional_primary_path),
        },
        "particle_first_passage_sources": particle_sources,
        "scope": (
            "The completed 25-case baseline matrix and its 42 resolved first-passage "
            "coordinates. Event counts are descriptive shared-bed observations; they "
            "do not imply independent particle replicates or continuous wall contact."
        ),
        "input_sha256": records(
            {
                "baseline_matrix": baseline_matrix_path,
                "wall_void_events": wall_events_path,
                "condition_consistency": tables
                / "open_outlet_wall_void_condition_consistency.csv",
                "wall_void_area_enrichment": tables
                / "open_outlet_wall_void_area_enrichment.json",
                "directional_wall_enrichment": tables
                / "open_outlet_directional_wall_enrichment_primary.csv",
                "release_position_memory": tables
                / "open_outlet_release_position_memory_events.csv",
                "top_lid_multiframe_persistence": tables
                / "open_outlet_top_lid_multiframe_persistence.json",
            }
        ),
        "output_sha256": wall_outputs,
        "figure_outputs": {
            suffix: {
                "path": record["path"],
                "sha256": record["sha256"],
            }
            for suffix, record in wall_outputs.items()
        },
    }
    wall_path = figures / "open_outlet_wall_void_mechanism.json"
    write(wall_path, wall_void)
    written.append(wall_path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    args = parser.parse_args()
    created = bind(Path(args.project_root))
    print(json.dumps({"status": "complete", "metadata": [str(path) for path in created]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
