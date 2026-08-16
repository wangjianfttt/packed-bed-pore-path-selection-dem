#!/usr/bin/env python3
"""Launch the corrected campaign only after one representative run passes."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from analyze_open_outlet_transport import (
    current_solver_stderr_path,
    normalize_recovered_solver_stdout,
    read_type2_frame,
    solver_stdout_text,
    sorted_dump_paths,
)
from audit_frozen_bed_immutability import read_bed_states


THERMO_RE = re.compile(
    r"(?m)^\s*(\d+)\s+(\d+)\s+[-+0-9.eE]+\s+"
    r"([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*$"
)
TIMESTEP_SAFETY_LIMIT = 0.1
RUN_RE = re.compile(r"(?m)^\s*run\s+(\d+)\s*$")
INSERTION_RE = re.compile(
    r"a total of\s+(\d+)\s+particle templates.*?inserted so far.*?",
    re.IGNORECASE,
)
INSERTION_STEP_RE = re.compile(
    r"inserted\s+\d+\s+particle templates.*?at step\s+(\d+).*?"
    r"a total of\s+(\d+)\s+particle templates",
    re.IGNORECASE | re.DOTALL,
)
FATAL_RE = re.compile(r"Lost atoms|ERROR:|MPI_ABORT|Segmentation fault|\bKilled\b")
DANGEROUS_BUILDS_RE = re.compile(
    r"Dangerous builds\s*=\s*(\d+)", re.IGNORECASE
)
RECOVERY_MARKER_RE = re.compile(
    r"(?m)^(?:CHECKPOINT|POWER_INTERRUPTION)_CONTINUATION_START step=(\d+)\s*$"
)


def regression_count(values: list[int]) -> int:
    """Return strict decreases in a time-ordered solver-log sequence."""
    return sum(current < previous for previous, current in zip(values, values[1:]))


def normalize_checkpoint_stdout(stdout_text: str) -> tuple[str, dict[str, object]]:
    """Return one monotonic evidence stream across checkpoint recovery."""
    return normalize_recovered_solver_stdout(stdout_text)


def parse_args() -> argparse.Namespace:
    """Parse representative case, queue, and monitoring controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--queue", required=True)
    parser.add_argument("--input-name", default="in.debris_injection")
    parser.add_argument("--pid-file", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected-bed", type=int, default=10_000)
    parser.add_argument("--expected-fine", type=int, default=3_000)
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--max-jobs", type=int, default=8)
    parser.add_argument("--mpi-np", type=int, default=3)
    parser.add_argument(
        "--reserve-cpus",
        type=int,
        default=4,
        help="Logical CPUs kept free when the downstream queue starts.",
    )
    parser.add_argument("--require-frozen-bed", action="store_true")
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Write a passing verdict without launching the downstream queue.",
    )
    return parser.parse_args()


def capacity_limited_jobs(
    max_jobs: int,
    mpi_np: int,
    reserve_cpus: int,
    *,
    cpu_count: int | None = None,
    load_one: float | None = None,
) -> int:
    """Return queue concurrency allowed by the current one-minute system load."""

    if max_jobs < 1 or mpi_np < 1 or reserve_cpus < 0:
        raise ValueError("Queue limits require max_jobs >= 1, mpi_np >= 1 and reserve_cpus >= 0")
    observed_cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    observed_load = load_one if load_one is not None else os.getloadavg()[0]
    available_cpus = max(0, math.floor(observed_cpus - reserve_cpus - observed_load))
    return min(max_jobs, available_cpus // mpi_np)


def inspect_recovery_case(
    input_text: str,
    stdout_text: str,
    stderr_text: str,
    expected_bed: int,
    expected_fine: int,
    in_domain_fine_by_step: dict[int, int] | None = None,
) -> dict[str, object]:
    """Return a strict, machine-readable recovery-gate state."""
    targets = [int(value) for value in RUN_RE.findall(input_text)]
    if len(targets) != 1:
        raise ValueError("Representative input must contain exactly one run command")
    target = targets[0]
    thermo = [
        (int(step), int(atoms), float(rayleigh), float(hertz))
        for step, atoms, rayleigh, hertz in THERMO_RE.findall(stdout_text)
    ]
    insertion = [(int(step), int(total)) for step, total in INSERTION_STEP_RE.findall(stdout_text)]
    thermo_step_regressions = regression_count([item[0] for item in thermo])
    insertion_step_regressions = regression_count([item[0] for item in insertion])
    insertion_count_regressions = regression_count([item[1] for item in insertion])
    log_sequence_monotonic = (
        thermo_step_regressions == 0
        and insertion_step_regressions == 0
        and insertion_count_regressions == 0
    )
    insertion_step = next((step for step, total in insertion if total == expected_fine), None)
    post_insertion = [
        (step, atoms)
        for step, atoms, _, _ in thermo
        if insertion_step is not None and step >= insertion_step
    ]
    expected_total = expected_bed + expected_fine
    conservation_samples: list[dict[str, int | bool]] = []
    unmatched_thermo_steps: list[int] = []
    for thermo_step, atoms, _, _ in thermo:
        inserted_at_step = max(
            (total for step, total in insertion if step <= thermo_step),
            default=0,
        )
        if in_domain_fine_by_step is None:
            expected_atoms = expected_bed + inserted_at_step
        elif thermo_step in in_domain_fine_by_step:
            expected_atoms = expected_bed + in_domain_fine_by_step[thermo_step]
        else:
            unmatched_thermo_steps.append(thermo_step)
            continue
        conservation_samples.append(
            {
                "step": thermo_step,
                "observed_atoms": atoms,
                "expected_atoms": expected_atoms,
                "passed": atoms == expected_atoms,
            }
        )
    all_sampled_conserved = bool(conservation_samples) and all(
        bool(sample["passed"]) for sample in conservation_samples
    )
    timestep_samples = [
        {
            "step": step,
            "rayleigh_fraction": rayleigh,
            "hertz_fraction": hertz,
            "passed": (
                rayleigh <= TIMESTEP_SAFETY_LIMIT
                and hertz <= TIMESTEP_SAFETY_LIMIT
            ),
        }
        for step, _, rayleigh, hertz in thermo
    ]
    runtime_timestep_safety = bool(timestep_samples) and all(
        bool(sample["passed"]) for sample in timestep_samples
    )
    latest_step = max((step for step, _, _, _ in thermo), default=-1)
    fatal = bool(FATAL_RE.search(stdout_text + "\n" + stderr_text))
    dangerous_build_counts = [
        int(value) for value in DANGEROUS_BUILDS_RE.findall(stdout_text)
    ]
    dangerous_builds_audited = bool(dangerous_build_counts)
    dangerous_builds_total = sum(dangerous_build_counts)
    dangerous_builds_passed = (
        dangerous_builds_audited and dangerous_builds_total == 0
    )
    if in_domain_fine_by_step is None:
        conserved = bool(post_insertion) and all(
            atoms == expected_total for _, atoms in post_insertion
        )
        particle_accounting_mode = "closed_domain_insertion_conservation"
    else:
        matched_post_insertion = [
            (step, atoms)
            for step, atoms in post_insertion
            if step in in_domain_fine_by_step
        ]
        conserved = bool(matched_post_insertion) and all(
            atoms == expected_bed + in_domain_fine_by_step[step]
            for step, atoms in matched_post_insertion
        )
        particle_accounting_mode = "open_outlet_saved_domain_reconciliation"
    passed = bool(
        insertion_step is not None
        and latest_step >= target
        and all_sampled_conserved
        and conserved
        and runtime_timestep_safety
        and dangerous_builds_passed
        and log_sequence_monotonic
        and (in_domain_fine_by_step is None or not unmatched_thermo_steps)
        and not fatal
    )
    return {
        "target_step": target,
        "latest_step": latest_step,
        "expected_fine": expected_fine,
        "insertion_complete_step": insertion_step,
        "expected_total_atoms": expected_total,
        "particle_accounting_mode": particle_accounting_mode,
        "thermo_steps_unmatched_to_saved_frame": unmatched_thermo_steps,
        "post_insertion_samples": len(post_insertion),
        "post_insertion_atom_conservation": conserved,
        "all_sampled_atom_conservation": all_sampled_conserved,
        "thermo_conservation_samples": conservation_samples,
        "timestep_safety_limit": TIMESTEP_SAFETY_LIMIT,
        "runtime_timestep_safety": runtime_timestep_safety,
        "timestep_safety_samples": timestep_samples,
        "fatal_signature": fatal,
        "thermo_step_regression_count": thermo_step_regressions,
        "insertion_step_regression_count": insertion_step_regressions,
        "insertion_count_regression_count": insertion_count_regressions,
        "log_sequence_monotonic": log_sequence_monotonic,
        "dangerous_neighbor_builds_audited": dangerous_builds_audited,
        "dangerous_neighbor_builds_counts": dangerous_build_counts,
        "dangerous_neighbor_builds_total": dangerous_builds_total if dangerous_builds_audited else None,
        "dangerous_neighbor_builds_passed": dangerous_builds_passed,
        "passed": passed,
    }


def saved_type2_counts(case: Path) -> dict[int, int]:
    """Return counts, deferring only the newest frame while it is being written."""
    paths = sorted_dump_paths(case)
    active = active_case_executor_count(case) > 0
    counts: dict[int, int] = {}
    for index, path in enumerate(paths):
        try:
            frame = read_type2_frame(path)
        except (IndexError, ValueError):
            if active and index == len(paths) - 1:
                continue
            raise
        counts[frame.timestep] = int(frame.ids.size)
    return counts


def process_alive(pid: int) -> bool:
    """Return whether a local process still exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def active_case_executor_count(case: Path) -> int:
    """Count live ``mpirun`` executors whose exact working directory is ``case``."""
    proc = Path("/proc")
    if not proc.is_dir():
        return 0
    target = case.resolve()
    count = 0
    for process in proc.iterdir():
        if not process.name.isdigit():
            continue
        try:
            command = (process / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            )
            executable = Path(command.split(maxsplit=1)[0]).name if command.strip() else ""
            cwd = Path(os.path.realpath(process / "cwd"))
            if (
                executable == "mpirun"
                and "-in in." in command
                and cwd == target
            ):
                count += 1
        except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
            continue
    return count


def terminate_process(pid: int) -> None:
    """Request termination of a failed representative run."""
    try:
        os.kill(pid, 15)
    except ProcessLookupError:
        pass


def write_state(path: Path, state: dict[str, object]) -> None:
    """Atomically persist one recovery-gate snapshot."""
    state["observed_at_utc"] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def completion_ready(state: dict[str, object]) -> bool:
    """Return whether numerical checks pass and the solver has exited."""
    return bool(
        state.get("passed") is True
        and state.get("representative_process_alive") is False
    )


def inspect_latest_frozen_bed(case: Path, expected_bed: int) -> dict[str, object]:
    """Compare every saved type-1 state exactly with the first frame."""
    paths = sorted(
        case.glob("*_all_*.dump"),
        key=lambda path: int(path.stem.rsplit("_", 1)[1]),
    )
    if not paths:
        return {"frozen_bed_frames": 0, "frozen_bed_immutable": None}
    active = active_case_executor_count(case) > 0
    readable_paths: list[Path] = []
    frame_states: list[dict[int, tuple[float, ...]]] = []
    incomplete_newest_skipped = False
    for index, path in enumerate(paths):
        try:
            states = read_bed_states(path)
        except (IndexError, ValueError):
            if active and index == len(paths) - 1:
                incomplete_newest_skipped = True
                continue
            raise
        readable_paths.append(path)
        frame_states.append(states)
    if not readable_paths:
        return {"frozen_bed_frames": 0, "frozen_bed_immutable": None}
    reference = frame_states[0]
    mismatched_frames = [
        path.name
        for path, states in zip(readable_paths, frame_states)
        if not (
            len(reference) == expected_bed
            and set(reference) == set(states)
            and all(reference[identifier] == states[identifier] for identifier in reference)
        )
    ]
    latest = frame_states[-1]
    identical = bool(
        len(reference) == expected_bed
        and not mismatched_frames
    )
    return {
        "frozen_bed_frames": len(readable_paths),
        "frozen_bed_discovered_frames": len(paths),
        "frozen_bed_latest_dump": readable_paths[-1].name,
        "frozen_bed_incomplete_newest_skipped": incomplete_newest_skipped,
        "frozen_bed_particle_count": len(latest),
        "frozen_bed_immutable": identical,
        "frozen_bed_mismatched_frames": mismatched_frames,
    }


def main() -> int:
    """Monitor the representative run and conditionally launch the queue."""
    args = parse_args()
    case = Path(args.case_dir).resolve()
    queue = Path(args.queue).resolve()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    pid = int(Path(args.pid_file).read_text(encoding="utf-8").strip())
    while True:
        input_text = (case / args.input_name).read_text(encoding="utf-8")
        open_boundary = bool(
            "thermo_modify lost ignore norm no" in input_text
            and not re.search(r"(?m)^fix wall_x1 ", input_text)
        )
        combined_stdout, stdout_sources = solver_stdout_text(case)
        stdout_text, checkpoint_state = normalize_checkpoint_stdout(combined_stdout)
        current_stderr = current_solver_stderr_path(case)
        state = inspect_recovery_case(
            input_text,
            stdout_text,
            (
                current_stderr.read_text(encoding="utf-8", errors="ignore")
                if current_stderr.is_file()
                else ""
            ),
            args.expected_bed,
            args.expected_fine,
            saved_type2_counts(case) if open_boundary else None,
        )
        state.update(checkpoint_state)
        state["solver_stdout_sources"] = stdout_sources
        state["solver_stderr_source"] = current_stderr.name
        state["representative_pid"] = pid
        state["representative_process_alive"] = process_alive(pid)
        state["active_executor_count"] = active_case_executor_count(case)
        state["duplicate_executor"] = state["active_executor_count"] > 1
        if state["duplicate_executor"]:
            terminate_process(pid)
            state["verdict"] = "failed_duplicate_case_executor"
            write_state(out, state)
            return 9
        if args.require_frozen_bed:
            state.update(inspect_latest_frozen_bed(case, args.expected_bed))
            if state.get("frozen_bed_immutable") is False:
                terminate_process(pid)
                state["verdict"] = "failed_frozen_bed_immutability"
                write_state(out, state)
                return 5
        if state["fatal_signature"]:
            terminate_process(pid)
            state["verdict"] = "failed_fatal_signature"
            write_state(out, state)
            return 2
        if not state["log_sequence_monotonic"]:
            terminate_process(pid)
            state["verdict"] = "failed_nonmonotonic_solver_log"
            write_state(out, state)
            return 8
        if (
            state["dangerous_neighbor_builds_audited"]
            and not state["dangerous_neighbor_builds_passed"]
        ):
            terminate_process(pid)
            state["verdict"] = "failed_dangerous_neighbor_builds"
            write_state(out, state)
            return 7
        if (
            state["thermo_conservation_samples"]
            and not state["all_sampled_atom_conservation"]
        ):
            terminate_process(pid)
            state["verdict"] = "failed_atom_conservation"
            write_state(out, state)
            return 4
        if state["timestep_safety_samples"] and not state["runtime_timestep_safety"]:
            terminate_process(pid)
            state["verdict"] = "failed_runtime_timestep_safety"
            write_state(out, state)
            return 6
        if state["passed"]:
            if not completion_ready(state):
                state["verdict"] = "numerically_complete_waiting_for_process_exit"
                write_state(out, state)
                time.sleep(args.poll_seconds)
                continue
            if args.audit_only:
                state["verdict"] = "passed_audit_only"
                write_state(out, state)
                return 0
            selected_jobs = capacity_limited_jobs(
                args.max_jobs,
                args.mpi_np,
                args.reserve_cpus,
            )
            state.update(
                {
                    "system_cpu_count": os.cpu_count() or 1,
                    "system_load_one_minute": os.getloadavg()[0],
                    "reserved_logical_cpus": args.reserve_cpus,
                    "selected_queue_concurrency": selected_jobs,
                }
            )
            if selected_jobs < 1:
                state["verdict"] = "numerically_complete_waiting_for_compute_capacity"
                write_state(out, state)
                time.sleep(args.poll_seconds)
                continue
            env = os.environ.copy()
            env.update(
                {
                    "SKIP_RUN_ID": args.run_id,
                    "MAX_JOBS": str(args.max_jobs),
                    "LIGGGHTS_MPI_NP": str(args.mpi_np),
                    "RESERVE_CPUS": str(args.reserve_cpus),
                }
            )
            stdout = out.with_name("corrected_campaign_stdout.log").open("w", encoding="utf-8")
            stderr = out.with_name("corrected_campaign_stderr.log").open("w", encoding="utf-8")
            process = subprocess.Popen(
                ["bash", str(queue)],
                cwd=queue.parent,
                env=env,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )
            state.update(
                {
                    "verdict": "passed_campaign_launched",
                    "campaign_pid": process.pid,
                    "queue_concurrency_cap": args.max_jobs,
                }
            )
            write_state(out, state)
            return 0
        if not state["representative_process_alive"]:
            state["verdict"] = "failed_incomplete_process_exit"
            write_state(out, state)
            return 3
        state["verdict"] = "running"
        write_state(out, state)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
