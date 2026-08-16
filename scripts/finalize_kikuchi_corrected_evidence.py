#!/usr/bin/env python3
"""Select and hash-lock the corrected Kikuchi evidence for manuscript use."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

import pandas as pd

from run_kikuchi_rolling_stage1 import load_config, sha256, write_json


def verify_hash(path: Path, expected: str, label: str) -> None:
    """Require one materialized file to match its recorded SHA-256 digest."""
    if not path.is_file() or not expected or sha256(path) != expected:
        raise ValueError(f"Corrected Kikuchi evidence failed hash check: {label}")


def select_source(root: Path, stage1: dict, post: dict) -> tuple[Path, dict, str]:
    """Return the selected analysis directory, stability result and route."""
    route = str(post["route"])
    if route == "extend_dynamic_observation_only":
        source = root / "analysis_results_stage2_dynamic_1p2s"
        stability = dict(post["profile_stability"])
    elif route in {
        "run_frozen_bed_sensitivity_without_profile_tuning",
        "stop_parameter_matrix_and_report_bounded_disagreement",
    }:
        source = root / "analysis_results_stage1_dynamic"
        stability_path = Path(stage1["profile_stability"])
        verify_hash(stability_path, str(stage1["profile_stability_sha256"]), "stage1 stability")
        stability = json.loads(stability_path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported corrected Kikuchi route: {route}")
    return source, stability, route


def profile_evidence_status(stability: dict) -> str:
    """Describe the external radial-profile result without overstating validation."""
    stable = bool(stability.get("profile_stability_passed"))
    agreement = bool(stability.get("experiment_shape_agreement_passed"))
    enough = bool(stability.get("enough_crossing_events"))
    if stable and agreement:
        return "stable_shape_agreement"
    if stable:
        return "stable_bounded_disagreement"
    if not enough:
        return "inconclusive_insufficient_crossings"
    return "inconclusive_unstable_profile"


def finalize(config_path: Path) -> dict:
    """Create a self-contained selected evidence directory from completed runs."""
    config = load_config(config_path)
    root = Path(config["benchmark_root"])
    paper_root = Path(config["paper_root"])
    stage1_path = root / "KIKUCHI_ROLLING_STAGE1_COMPLETE.json"
    post_path = root / "KIKUCHI_ROLLING_POST_STAGE1_COMPLETE.json"
    stage1 = json.loads(stage1_path.read_text(encoding="utf-8"))
    post = json.loads(post_path.read_text(encoding="utf-8"))
    if stage1.get("status") != "complete" or post.get("status") != "complete":
        raise ValueError("Corrected Kikuchi staged route is incomplete")
    if stage1.get("config_sha256") != sha256(config_path):
        raise ValueError("Corrected Kikuchi stage configuration changed")
    if stage1.get("profile_based_parameter_tuning_used") is not None:
        raise ValueError("Unexpected stage-1 tuning field")
    if post.get("profile_based_parameter_tuning_used") is not False:
        raise ValueError("Corrected Kikuchi route used profile-based tuning")

    bed_case = root / str(config["bed_case"])
    bed_data = bed_case / f"{bed_case.name}.data"
    verify_hash(bed_data, str(stage1["bed_data_sha256"]), "corrected bed data")
    bed_integrity_path = root / "KIKUCHI_BED_INTEGRITY.json"
    bed_integrity = json.loads(bed_integrity_path.read_text(encoding="utf-8"))
    if bed_integrity.get("status") != "passed" or bed_integrity.get("passed") is not True:
        raise ValueError("Corrected Kikuchi benchmark bed did not pass the settling criteria")

    source, stability, route = select_source(root, stage1, post)
    dynamic_case = root / str(config["transport_case"])
    metrics_path = source / "published_dispersion_validation_metrics.csv"
    events_path = source / "published_dispersion_first_passage_events.csv"
    if route == "extend_dynamic_observation_only":
        verify_hash(
            dynamic_case / f"{dynamic_case.name}_fine_final.dump",
            str(post["final_dump_sha256"]),
            "extended dynamic dump",
        )
        verify_hash(
            dynamic_case / f"{dynamic_case.name}.restart",
            str(post["final_restart_sha256"]),
            "extended dynamic restart",
        )
        verify_hash(metrics_path, str(post["analysis_metrics_sha256"]), "extended metrics")
        verify_hash(events_path, str(post["analysis_events_sha256"]), "extended events")
        verify_hash(
            source / "kikuchi_profile_stability.json",
            str(post["profile_stability_sha256"]),
            "extended stability",
        )
        selected_end_time_s = float(config["dynamic_extension_end_time_s"])
    else:
        verify_hash(
            dynamic_case / f"{dynamic_case.name}_fine_stage1.dump",
            str(stage1["final_dump_sha256"]),
            "stage1 dynamic dump",
        )
        verify_hash(
            dynamic_case / f"{dynamic_case.name}_stage1.restart",
            str(stage1["final_restart_sha256"]),
            "stage1 dynamic restart",
        )
        verify_hash(metrics_path, str(stage1["analysis_metrics_sha256"]), "stage1 metrics")
        verify_hash(events_path, str(stage1["analysis_events_sha256"]), "stage1 events")
        selected_end_time_s = float(config["transport_stage_end_time_s"])

    metrics = pd.read_csv(metrics_path)
    run_id = str(config["transport_case"])
    selected = metrics.loc[metrics["run_id"].astype(str).eq(run_id)].copy()
    if len(selected) != 1:
        raise ValueError("Corrected selected metrics lack one dynamic nominal row")
    selected["status"] = "complete"
    selected["corrected_evidence_verified"] = True
    selected["corrected_route"] = route
    selected["profile_stability_passed"] = bool(stability["profile_stability_passed"])
    selected["experiment_shape_agreement_passed"] = bool(
        stability["experiment_shape_agreement_passed"]
    )
    selected["source_terminal_collection_fraction_reported"] = False
    selected["selected_observation_end_time_s"] = selected_end_time_s

    out = root / "analysis_results_corrected_selected"
    out.mkdir(parents=True, exist_ok=True)
    selected_metrics = out / "published_dispersion_validation_metrics.csv"
    selected.to_csv(selected_metrics, index=False)
    shutil.copy2(events_path, out / events_path.name)
    shutil.copy2(source / "radial_collection_profiles.csv", out / "radial_collection_profiles.csv")
    stability_out = out / "kikuchi_profile_stability.json"
    write_json(stability_out, stability)
    for name in (
        "preliminary_single_case_profile.pdf",
        "preliminary_single_case_profile.eps",
        "preliminary_single_case_profile.tiff",
        "preliminary_single_case_profile.png",
        "preliminary_single_case_radial_shape_bootstrap.json",
        "preliminary_single_case_radial_shape_evolution.csv",
    ):
        candidate = source / name
        if candidate.is_file():
            shutil.copy2(candidate, out / name)

    normalization = paper_root / "results/validation/kikuchi_profile_normalization_semantics.json"
    rolling = paper_root / "results/validation/kikuchi_rolling_law_resolution.json"
    shutil.copy2(normalization, out / normalization.name)
    shutil.copy2(rolling, out / rolling.name)
    fidelity = paper_root / "results/validation/published_benchmark_parameter_fidelity.json"
    shutil.copy2(fidelity, out / fidelity.name)
    provenance_files = {
        root / "KIKUCHI_ROLLING_BENCHMARK_MATERIALIZED.json": "kikuchi_benchmark_materialized.json",
        root / "KIKUCHI_ROLLING_STAGE1_INPUT.json": "kikuchi_stage1_input.json",
        root / "benchmark_manifest.csv": "benchmark_manifest.csv",
        dynamic_case / "in.dispersion": "selected_dynamic_in.dispersion",
        dynamic_case / "in.dispersion_stage1": "selected_dynamic_stage1.liggghts",
        bed_case / "in.generate_bed": "selected_bed_in.generate_bed",
        bed_data: bed_data.name,
        bed_integrity_path: "kikuchi_bed_integrity.json",
    }
    for source_path, destination_name in provenance_files.items():
        if not source_path.is_file():
            raise ValueError(f"Corrected Kikuchi provenance is missing: {source_path}")
        shutil.copy2(source_path, out / destination_name)
    route_payload = {
        "status": "complete",
        "route": route,
        "selected_run_id": run_id,
        "selected_bed_mode": "dynamic",
        "selected_particle_count": 6000,
        "selected_observation_end_time_s": selected_end_time_s,
        "selected_observation_kind": "bounded_collection_conditional_radial_profile",
        "source_terminal_collection_fraction_reported": False,
        "absolute_crossing_fraction_is_source_validation_target": False,
        "profile_stability_passed": bool(stability["profile_stability_passed"]),
        "experiment_shape_agreement_passed": bool(
            stability["experiment_shape_agreement_passed"]
        ),
        "external_profile_evidence_status": profile_evidence_status(stability),
        "external_profile_validation_supported": bool(
            stability["profile_stability_passed"]
            and stability["experiment_shape_agreement_passed"]
        ),
        "profile_based_parameter_tuning_used": False,
        "bed_treatment_sensitivity_available": route
        == "run_frozen_bed_sensitivity_without_profile_tuning",
    }
    if route_payload["bed_treatment_sensitivity_available"]:
        frozen_case = root / "kikuchi2015_disp_b401_n6000_e0p5_cv1p0"
        frozen_out = root / "analysis_results_stage1_frozen"
        verify_hash(
            frozen_case / f"{frozen_case.name}_fine_stage1.dump",
            str(post["frozen_final_dump_sha256"]),
            "stage1 frozen dump",
        )
        verify_hash(
            frozen_case / f"{frozen_case.name}_stage1.restart",
            str(post["frozen_final_restart_sha256"]),
            "stage1 frozen restart",
        )
        verify_hash(
            frozen_out / "published_dispersion_validation_metrics.csv",
            str(post["frozen_analysis_metrics_sha256"]),
            "stage1 frozen metrics",
        )
        verify_hash(
            frozen_out / "published_dispersion_first_passage_events.csv",
            str(post["frozen_analysis_events_sha256"]),
            "stage1 frozen events",
        )
        comparison_path = root / "kikuchi_dynamic_frozen_profile_sensitivity.json"
        verify_hash(
            comparison_path,
            str(post["dynamic_frozen_comparison_sha256"]),
            "dynamic-frozen comparison",
        )
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        route_payload["bed_treatment_sensitivity_bounded"] = comparison.get(
            "bed_treatment_sensitivity_bounded"
        )
        write_json(out / comparison_path.name, comparison)
    route_path = out / "kikuchi_corrected_route.json"
    write_json(route_path, route_payload)
    pd.DataFrame(
        columns=["fine_particles", "profile_rmse_normalized_by_reference_range"]
    ).to_csv(out / "published_dispersion_sample_size_convergence.csv", index=False)
    write_json(
        out / "terminal_collection_decision.json",
        {
            "status": "source_terminal_collection_fraction_unreported",
            "run_id": run_id,
            "source_terminal_collection_fraction_reported": False,
            "absolute_crossing_fraction_is_source_validation_target": False,
            "selected_observation_end_time_s": selected_end_time_s,
        },
    )

    artifacts = {
        path.name: sha256(path)
        for path in sorted(out.iterdir())
        if path.is_file()
    }
    completion = {
        "status": "complete",
        "route": route,
        "artifact_count": len(artifacts),
        "artifacts_sha256": artifacts,
        "selected_evidence_directory": out.name,
        "selected_metrics": selected_metrics.name,
        "selected_route": route_path.name,
    }
    write_json(root / "KIKUCHI_CORRECTED_EVIDENCE_COMPLETE.json", completion)
    return completion


def parse_args() -> argparse.Namespace:
    """Parse the shared configuration path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> int:
    """Wait for the staged route and finalize its selected evidence."""
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    root = Path(config["benchmark_root"])
    lock_handle = (root / ".kikuchi_corrected_evidence_finalizer.lock").open(
        "w", encoding="utf-8"
    )
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SystemExit("Corrected Kikuchi evidence finalizer is already active") from exc
    pid_path = root / "kikuchi_corrected_evidence_finalizer.pid"
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    try:
        while not (
            (root / "KIKUCHI_ROLLING_POST_STAGE1_COMPLETE.json").is_file()
            and (root / "KIKUCHI_BED_INTEGRITY.json").is_file()
        ):
            time.sleep(int(config["poll_seconds"]))
        result = finalize(config_path)
        print(json.dumps(result, indent=2))
        return 0
    finally:
        if pid_path.exists() and pid_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            pid_path.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
