#!/usr/bin/env python3
"""Run a capacity-aware first stage of the corrected Kikuchi comparison."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import yaml


FATAL_RE = re.compile(r"ERROR:|Lost atoms|MPI_ABORT|Segmentation fault|\bKilled\b", re.I)


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config(path: Path) -> dict:
    """Load and validate the staged-execution YAML configuration."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = {
        "benchmark_root",
        "paper_root",
        "analysis_script",
        "stability_script",
        "liggghts_binary",
        "liggghts_binary_sha256",
        "bed_case",
        "transport_case",
        "transport_stage_end_time_s",
        "minimum_post_feed_time_s",
        "bed_mpi_ranks",
        "transport_mpi_ranks",
        "maximum_active_liggghts_jobs",
        "maximum_one_minute_load",
        "poll_seconds",
        "nice_level",
        "profile_stability",
    }
    missing = sorted(required.difference(data or {}))
    if missing:
        raise ValueError(f"Stage configuration lacks: {', '.join(missing)}")
    return data


def materialize_stage_input(source: Path, target: Path, end_time_s: float) -> dict:
    """Create a bounded first-stage input without masquerading as a full run."""
    text = source.read_text(encoding="utf-8")
    if "rolling_friction kikuchi" not in text or "rolling_friction cdt" in text:
        raise ValueError("Transport input does not exclusively use the Kikuchi rolling law")
    timestep_match = re.search(r"(?m)^timestep\s+([-+0-9.eE]+)\s*$", text)
    run_matches = list(re.finditer(r"(?m)^run\s+(\d+)\s*$", text))
    if timestep_match is None or len(run_matches) < 2:
        raise ValueError("Transport input lacks the expected timestep and run commands")
    timestep_s = float(timestep_match.group(1))
    final_step = int(round(float(end_time_s) / timestep_s))
    production_run_steps = final_step - int(run_matches[0].group(1))
    if production_run_steps <= 0:
        raise ValueError("Requested stage end time is too short")
    last = run_matches[-1]
    text = text[: last.start()] + f"run {production_run_steps}" + text[last.end() :]
    text = text.replace("_checkpoint_a.restart", "_stage1_checkpoint_a.restart")
    text = text.replace("_checkpoint_b.restart", "_stage1_checkpoint_b.restart")
    text = text.replace("_fine_final.dump", "_fine_stage1.dump")
    text = re.sub(r"(?m)^(write_restart\s+\S+)\.restart\s*$", r"\1_stage1.restart", text)
    target.write_text(text, encoding="utf-8")
    return {
        "source_input": str(source),
        "source_input_sha256": sha256(source),
        "stage_input": str(target),
        "stage_input_sha256": sha256(target),
        "timestep_s": timestep_s,
        "target_final_step": final_step,
        "production_run_steps": production_run_steps,
        "stage_end_time_s": float(end_time_s),
        "full_run_completion_files_preserved": False,
    }


def active_liggghts_jobs() -> int:
    """Count active mpirun owners whose command launches LIGGGHTS."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        result = subprocess.run(
            ["ps", "-axo", "command="],
            check=True,
            capture_output=True,
            text=True,
        )
        launchers = ("mpirun ", "mpiexec ", "prterun ")
        return sum(
            command.lstrip().startswith(launchers) and "lmp_" in command
            for command in result.stdout.splitlines()
        )
    count = 0
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if command.startswith(("mpirun ", "mpiexec ", "prterun ")) and "lmp_" in command:
            count += 1
    return count


def run_solver(case_dir: Path, input_name: str, binary: Path, ranks: int, nice: int) -> None:
    """Run one LIGGGHTS input and require a normal solver termination."""
    stdout = case_dir / "run_stdout.log"
    stderr = case_dir / "run_stderr.log"
    command = ["nice", "-n", str(nice), "mpirun", "-np", str(ranks), str(binary), "-in", input_name]
    with stdout.open("w", encoding="utf-8") as out, stderr.open("w", encoding="utf-8") as err:
        result = subprocess.run(command, cwd=case_dir, stdout=out, stderr=err, check=False)
    combined = stdout.read_text(encoding="utf-8", errors="ignore") + stderr.read_text(
        encoding="utf-8", errors="ignore"
    )
    if result.returncode != 0 or "Loop time of" not in combined or FATAL_RE.search(combined):
        raise RuntimeError(f"LIGGGHTS failed for {case_dir.name}; see {stdout} and {stderr}")


def write_json(path: Path, payload: dict) -> None:
    """Atomically write one JSON record."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def verify_existing_completion(
    completion: Path,
    config_path: Path,
    binary: Path,
    stage_input: Path,
    bed_data: Path,
    bed_integrity_path: Path,
    case_dir: Path,
) -> bool:
    """Verify a completed stage and prevent an automatic duplicate rerun."""
    if not completion.is_file() or completion.stat().st_size == 0:
        return False
    try:
        record = json.loads(completion.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(f"Unreadable existing completion record: {completion}") from exc
    if record.get("status") != "complete":
        raise RuntimeError("Existing Kikuchi completion record is not complete")

    run_id = case_dir.name
    final_dump = case_dir / f"{run_id}_fine_stage1.dump"
    final_restart = case_dir / f"{run_id}_stage1.restart"
    metrics_path = Path(str(record.get("analysis_metrics", "")))
    events_path = metrics_path.parent / "published_dispersion_first_passage_events.csv"
    stability_path = Path(str(record.get("profile_stability", "")))
    files_and_hashes = {
        "config_sha256": config_path,
        "binary_sha256": binary,
        "stage_input_sha256": stage_input,
        "bed_data_sha256": bed_data,
        "bed_integrity_sha256": bed_integrity_path,
        "final_dump_sha256": final_dump,
        "final_restart_sha256": final_restart,
        "analysis_metrics_sha256": metrics_path,
        "analysis_events_sha256": events_path,
        "profile_stability_sha256": stability_path,
    }
    failures: list[str] = []
    for key, path in files_and_hashes.items():
        expected = str(record.get(key, ""))
        if not path.is_file() or path.stat().st_size == 0:
            failures.append(f"missing {key} file {path}")
        elif not re.fullmatch(r"[0-9a-f]{64}", expected):
            failures.append(f"invalid stored {key}")
        elif sha256(path) != expected:
            failures.append(f"hash mismatch for {key}")
    if failures:
        raise RuntimeError(
            "Existing Kikuchi completion cannot be reused: " + "; ".join(failures)
        )
    return True


def parse_args() -> argparse.Namespace:
    """Parse the staged-execution configuration path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--materialize-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Wait for capacity, run the bed and one bounded dynamic-bed trajectory."""
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    root = Path(config["benchmark_root"])
    bed_dir = root / str(config["bed_case"])
    case_dir = root / str(config["transport_case"])
    binary = Path(config["liggghts_binary"])
    if not binary.is_file() or sha256(binary) != str(config["liggghts_binary_sha256"]):
        raise ValueError("Corrected LIGGGHTS binary is missing or has the wrong SHA-256")
    stage_input = case_dir / "in.dispersion_stage1"
    stage_metadata = materialize_stage_input(
        case_dir / "in.dispersion", stage_input, float(config["transport_stage_end_time_s"])
    )
    write_json(root / "KIKUCHI_ROLLING_STAGE1_INPUT.json", stage_metadata)
    if args.materialize_only:
        print(json.dumps(stage_metadata, indent=2))
        return 0

    lock_path = root / ".kikuchi_rolling_stage1.lock"
    lock_handle = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SystemExit("Kikuchi rolling stage-1 runner is already active") from exc
    pid_path = root / "kikuchi_rolling_stage1.pid"
    log_path = root / "kikuchi_rolling_stage1.log"
    completion = root / "KIKUCHI_ROLLING_STAGE1_COMPLETE.json"
    bed_data = bed_dir / f"{bed_dir.name}.data"
    bed_integrity_path = root / "KIKUCHI_BED_INTEGRITY.json"
    if verify_existing_completion(
        completion,
        config_path,
        binary,
        stage_input,
        bed_data,
        bed_integrity_path,
        case_dir,
    ):
        with log_path.open("a", encoding="utf-8") as log:
            log.write(
                f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} "
                "existing_completion_verified_no_solver_launch\n"
            )
        print(f"Verified existing completion; no solver launched: {completion}")
        return 0
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    try:
        while True:
            jobs = active_liggghts_jobs()
            load = os.getloadavg()[0]
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} active_jobs={jobs} load1={load:.3f}\n")
            if jobs <= int(config["maximum_active_liggghts_jobs"]) and load <= float(
                config["maximum_one_minute_load"]
            ):
                break
            time.sleep(int(config["poll_seconds"]))

        if not bed_data.is_file():
            run_solver(
                bed_dir,
                "in.generate_bed",
                binary,
                int(config["bed_mpi_ranks"]),
                int(config["nice_level"]),
            )
        if not bed_data.is_file():
            raise RuntimeError("Corrected rolling-law bed generation produced no data file")

        bed_integrity_script = config.get("bed_integrity_script")
        if bed_integrity_script:
            subprocess.run(
                [
                    "python3",
                    str(bed_integrity_script),
                    "--bed-dir",
                    str(bed_dir),
                    "--config",
                    str(config_path),
                    "--out",
                    str(bed_integrity_path),
                ],
                check=True,
            )
        if not bed_integrity_path.is_file():
            raise RuntimeError("Corrected benchmark bed lacks a quantitative integrity result")
        bed_integrity = json.loads(bed_integrity_path.read_text(encoding="utf-8"))
        if bed_integrity.get("status") != "passed" or bed_integrity.get("passed") is not True:
            raise RuntimeError("Corrected benchmark bed failed the settling criteria")

        while active_liggghts_jobs() > int(config["maximum_active_liggghts_jobs"]):
            time.sleep(int(config["poll_seconds"]))
        run_solver(
            case_dir,
            stage_input.name,
            binary,
            int(config["transport_mpi_ranks"]),
            int(config["nice_level"]),
        )
        run_id = case_dir.name
        final_dump = case_dir / f"{run_id}_fine_stage1.dump"
        final_restart = case_dir / f"{run_id}_stage1.restart"
        if not final_dump.is_file() or not final_restart.is_file():
            raise RuntimeError("Stage-1 transport did not produce its bounded endpoint files")

        analysis_dir = root / "analysis_results_stage1_dynamic"
        experiment = Path(config["paper_root"]) / "results/published_benchmark/kikuchi2015_digitized_profile.csv"
        command = [
            "python3",
            str(config["analysis_script"]),
            "--manifest",
            str(root / "benchmark_manifest.csv"),
            "--experiment",
            str(experiment),
            "--out",
            str(analysis_dir),
            "--run-id",
            run_id,
            "--required-postfeed-s",
            str(config["minimum_post_feed_time_s"]),
            "--source-bed-mode",
            "dynamic",
            "--comparison-mode",
            "bounded",
        ]
        subprocess.run(command, check=True)
        stability_path = analysis_dir / "kikuchi_stage1_profile_stability.json"
        subprocess.run(
            [
                "python3",
                str(config["stability_script"]),
                "--events",
                str(analysis_dir / "published_dispersion_first_passage_events.csv"),
                "--metrics",
                str(analysis_dir / "published_dispersion_validation_metrics.csv"),
                "--config",
                str(config_path),
                "--run-id",
                run_id,
                "--out",
                str(stability_path),
            ],
            check=True,
        )
        stability = json.loads(stability_path.read_text(encoding="utf-8"))
        payload = {
            "status": "complete",
            "scope": "bounded stage-1 dynamic-bed profile; not terminal validation",
            "config": str(config_path),
            "config_sha256": sha256(config_path),
            "binary_sha256": sha256(binary),
            "stage_input_sha256": sha256(stage_input),
            "bed_data_sha256": sha256(bed_data),
            "bed_integrity_sha256": sha256(bed_integrity_path),
            "final_dump_sha256": sha256(final_dump),
            "final_restart_sha256": sha256(final_restart),
            "analysis_metrics": str(analysis_dir / "published_dispersion_validation_metrics.csv"),
            "analysis_metrics_sha256": sha256(
                analysis_dir / "published_dispersion_validation_metrics.csv"
            ),
            "analysis_events_sha256": sha256(
                analysis_dir / "published_dispersion_first_passage_events.csv"
            ),
            "profile_stability": str(stability_path),
            "profile_stability_sha256": sha256(stability_path),
            "recommended_next_action": stability["recommended_next_action"],
        }
        write_json(completion, payload)
        return 0
    finally:
        if pid_path.exists() and pid_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            pid_path.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
