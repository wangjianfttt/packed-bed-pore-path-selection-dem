#!/usr/bin/env python3
"""Continue the corrected Kikuchi route from its predeclared stage-1 decision."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parent))
from assess_kikuchi_profile_stability import assess, compare_radial_shapes  # noqa: E402
from run_kikuchi_rolling_stage1 import (  # noqa: E402
    active_liggghts_jobs,
    load_config,
    materialize_stage_input,
    run_solver,
    sha256,
    write_json,
)


def continuation_steps(stage_end_s: float, extension_end_s: float, timestep_s: float) -> int:
    """Return the exact positive step increment for one bounded extension."""
    if not 0.0 < stage_end_s < extension_end_s or timestep_s <= 0.0:
        raise ValueError("Extension times and timestep must be positive and ordered")
    steps = int(round((extension_end_s - stage_end_s) / timestep_s))
    if steps <= 0:
        raise ValueError("Dynamic extension contains no timesteps")
    return steps


def interpret_extended_profile(result: dict) -> dict[str, object]:
    """State what the predeclared extension can support without adding another run."""
    stable = bool(result.get("profile_stability_passed"))
    agreement = bool(result.get("experiment_shape_agreement_passed"))
    enough = bool(result.get("enough_crossing_events"))
    if stable and agreement:
        status = "stable_shape_agreement"
        supports_validation = True
    elif stable:
        status = "stable_bounded_disagreement"
        supports_validation = False
    elif not enough:
        status = "inconclusive_insufficient_crossings_at_predeclared_cap"
        supports_validation = False
    else:
        status = "inconclusive_unstable_profile_at_predeclared_cap"
        supports_validation = False
    return {
        "extended_profile_evidence_status": status,
        "external_profile_validation_supported": supports_validation,
        "additional_extension_authorized": False,
    }


def wait_for_capacity(config: dict, log_path: Path) -> None:
    """Wait until the declared job-count and one-minute-load bounds are met."""
    while True:
        jobs = active_liggghts_jobs()
        load = os.getloadavg()[0]
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} active_jobs={jobs} load1={load:.3f}\n")
        if jobs <= int(config["maximum_active_liggghts_jobs"]) and load <= float(
            config["maximum_one_minute_load"]
        ):
            return
        time.sleep(int(config["poll_seconds"]))


def run_analysis(config: dict, config_path: Path, root: Path, case_dir: Path, out: Path, source_mode: str) -> dict:
    """Analyze one bounded trajectory and apply the profile-stability decision."""
    run_id = case_dir.name
    experiment = Path(config["paper_root"]) / "results/published_benchmark/kikuchi2015_digitized_profile.csv"
    subprocess.run(
        [
            "python3",
            str(config["analysis_script"]),
            "--manifest",
            str(root / "benchmark_manifest.csv"),
            "--experiment",
            str(experiment),
            "--out",
            str(out),
            "--run-id",
            run_id,
            "--required-postfeed-s",
            str(config["minimum_post_feed_time_s"]),
            "--source-bed-mode",
            source_mode,
            "--comparison-mode",
            "bounded",
        ],
        check=True,
    )
    events = pd.read_csv(out / "published_dispersion_first_passage_events.csv")
    metrics = pd.read_csv(out / "published_dispersion_validation_metrics.csv")
    result = assess(events, metrics, config, run_id)
    write_json(out / "kikuchi_profile_stability.json", result)
    return result


def compare_bed_treatments(dynamic_events: pd.DataFrame, frozen_events: pd.DataFrame, config: dict) -> dict:
    """Compare matched-time dynamic- and frozen-bed radial profiles."""
    dynamic_radii = dynamic_events["crossing_radius_m"].to_numpy(dtype=float)
    frozen_radii = frozen_events["crossing_radius_m"].to_numpy(dtype=float)
    if len(dynamic_radii) < 3 or len(frozen_radii) < 3:
        return {
            "status": "insufficient_crossings",
            "dynamic_crossings": int(len(dynamic_radii)),
            "frozen_crossings": int(len(frozen_radii)),
            "bed_treatment_sensitivity_bounded": False,
        }
    difference = compare_radial_shapes(dynamic_radii, frozen_radii)
    bounds = config["bed_treatment_sensitivity"]
    bounded = bool(
        difference["total_variation_distance"] <= float(bounds["maximum_total_variation_distance"])
        and difference["wasserstein_distance_mm"] <= float(bounds["maximum_wasserstein_distance_mm"])
        and abs(difference["mean_radius_change_mm"]) <= float(bounds["maximum_mean_radius_change_mm"])
    )
    return {
        "status": "complete",
        "scope": "matched 0.8 s collection-conditional radial profiles",
        "dynamic_crossings": int(len(dynamic_radii)),
        "frozen_crossings": int(len(frozen_radii)),
        "frozen_minus_dynamic_profile_difference": difference,
        "bounds": bounds,
        "bed_treatment_sensitivity_bounded": bounded,
    }


def parse_args() -> argparse.Namespace:
    """Parse the common corrected-benchmark configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> int:
    """Wait for stage 1 and execute exactly one evidence-driven next branch."""
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    root = Path(config["benchmark_root"])
    stage1_completion = root / "KIKUCHI_ROLLING_STAGE1_COMPLETE.json"
    completion = root / "KIKUCHI_ROLLING_POST_STAGE1_COMPLETE.json"
    log_path = root / "kikuchi_rolling_post_stage1.log"
    lock_handle = (root / ".kikuchi_rolling_post_stage1.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SystemExit("Kikuchi post-stage-1 runner is already active") from exc
    pid_path = root / "kikuchi_rolling_post_stage1.pid"
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    try:
        while not stage1_completion.is_file():
            time.sleep(int(config["poll_seconds"]))
        stage1 = json.loads(stage1_completion.read_text(encoding="utf-8"))
        if stage1.get("status") != "complete" or stage1.get("config_sha256") != sha256(config_path):
            raise ValueError("Stage-1 completion does not match the active configuration")
        action = str(stage1["recommended_next_action"])
        if action == "stop_parameter_matrix_and_report_bounded_disagreement":
            write_json(
                completion,
                {
                    "status": "complete",
                    "route": action,
                    "additional_solver_runs": 0,
                    "profile_based_parameter_tuning_used": False,
                },
            )
            return 0

        wait_for_capacity(config, log_path)
        binary = Path(config["liggghts_binary"])
        if sha256(binary) != str(config["liggghts_binary_sha256"]):
            raise ValueError("Corrected LIGGGHTS binary digest changed")

        if action == "extend_dynamic_observation_only":
            case_dir = root / str(config["transport_case"])
            timestep_s = float(
                json.loads((root / "KIKUCHI_ROLLING_STAGE1_INPUT.json").read_text(encoding="utf-8"))["timestep_s"]
            )
            extra_steps = continuation_steps(
                float(config["transport_stage_end_time_s"]),
                float(config["dynamic_extension_end_time_s"]),
                timestep_s,
            )
            restart = case_dir / f"{case_dir.name}_stage1.restart"
            subprocess.run(
                [
                    "python3",
                    str(Path(config["analysis_script"]).with_name("materialize_published_benchmark_extension.py")),
                    "--case-dir",
                    str(case_dir),
                    "--extra-steps",
                    str(extra_steps),
                    "--tag",
                    "kikuchi_stage2_1p2s",
                    "--restart",
                    restart.name,
                ],
                check=True,
            )
            launcher = case_dir / "run_extension_kikuchi_stage2_1p2s.sh"
            env = dict(os.environ, LIGGGHTS_BIN=str(binary), NP=str(config["transport_mpi_ranks"]))
            subprocess.run(
                ["nice", "-n", str(config["nice_level"]), "bash", str(launcher)],
                cwd=case_dir,
                env=env,
                check=True,
            )
            analysis_dir = root / "analysis_results_stage2_dynamic_1p2s"
            result = run_analysis(config, config_path, root, case_dir, analysis_dir, "dynamic")
            interpretation = interpret_extended_profile(result)
            final_dump = case_dir / f"{case_dir.name}_fine_final.dump"
            final_restart = case_dir / f"{case_dir.name}.restart"
            write_json(
                completion,
                {
                    "status": "complete",
                    "route": action,
                    "additional_solver_runs": 1,
                    "extended_end_time_s": float(config["dynamic_extension_end_time_s"]),
                    "profile_stability": result,
                    **interpretation,
                    "final_dump_sha256": sha256(final_dump),
                    "final_restart_sha256": sha256(final_restart),
                    "analysis_metrics_sha256": sha256(
                        analysis_dir / "published_dispersion_validation_metrics.csv"
                    ),
                    "analysis_events_sha256": sha256(
                        analysis_dir / "published_dispersion_first_passage_events.csv"
                    ),
                    "profile_stability_sha256": sha256(
                        analysis_dir / "kikuchi_profile_stability.json"
                    ),
                    "profile_based_parameter_tuning_used": False,
                },
            )
            return 0

        if action != "run_frozen_bed_sensitivity_without_profile_tuning":
            raise ValueError(f"Unsupported stage-1 action: {action}")
        frozen_dir = root / "kikuchi2015_disp_b401_n6000_e0p5_cv1p0"
        frozen_input = frozen_dir / "in.dispersion_stage1"
        materialize_stage_input(
            frozen_dir / "in.dispersion",
            frozen_input,
            float(config["transport_stage_end_time_s"]),
        )
        run_solver(
            frozen_dir,
            frozen_input.name,
            binary,
            int(config["transport_mpi_ranks"]),
            int(config["nice_level"]),
        )
        frozen_out = root / "analysis_results_stage1_frozen"
        frozen_stability = run_analysis(config, config_path, root, frozen_dir, frozen_out, "frozen")
        dynamic_out = root / "analysis_results_stage1_dynamic"
        comparison = compare_bed_treatments(
            pd.read_csv(dynamic_out / "published_dispersion_first_passage_events.csv"),
            pd.read_csv(frozen_out / "published_dispersion_first_passage_events.csv"),
            config,
        )
        comparison_path = root / "kikuchi_dynamic_frozen_profile_sensitivity.json"
        write_json(comparison_path, comparison)
        frozen_dump = frozen_dir / f"{frozen_dir.name}_fine_stage1.dump"
        frozen_restart = frozen_dir / f"{frozen_dir.name}_stage1.restart"
        write_json(
            completion,
            {
                "status": "complete",
                "route": action,
                "additional_solver_runs": 1,
                "frozen_profile_stability": frozen_stability,
                "dynamic_frozen_comparison": comparison,
                "frozen_final_dump_sha256": sha256(frozen_dump),
                "frozen_final_restart_sha256": sha256(frozen_restart),
                "frozen_analysis_metrics_sha256": sha256(
                    frozen_out / "published_dispersion_validation_metrics.csv"
                ),
                "frozen_analysis_events_sha256": sha256(
                    frozen_out / "published_dispersion_first_passage_events.csv"
                ),
                "dynamic_frozen_comparison_sha256": sha256(comparison_path),
                "profile_based_parameter_tuning_used": False,
            },
        )
        return 0
    finally:
        if pid_path.exists() and pid_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            pid_path.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
