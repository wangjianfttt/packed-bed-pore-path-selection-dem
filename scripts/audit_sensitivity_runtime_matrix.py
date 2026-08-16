#!/usr/bin/env python3
"""Audit atom conservation and runtime timestep safety for sensitivity cases."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import re

import pandas as pd


def load_monitor(path: Path):
    """Load the authoritative formal-case runtime inspection functions."""
    spec = importlib.util.spec_from_file_location("runtime_monitor", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def transport_input_path(case_dir: Path) -> Path:
    """Return the unambiguous LIGGGHTS transport input in a case directory."""
    standard = case_dir / "in.debris_injection"
    if standard.is_file():
        return standard
    candidates = sorted(
        path for path in case_dir.glob("in.*") if path.is_file()
    )
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one transport input in {case_dir}; found {len(candidates)}"
        )
    return candidates[0]


def audit(
    manifest: pd.DataFrame,
    project_root: Path,
    monitor,
    require_frozen: bool,
    fine_count_column: str | None = None,
    require_open_outlet: bool = True,
    required_step: int | None = None,
) -> pd.DataFrame:
    """Return one strict runtime-audit row per manifest case."""
    rows = []
    for record in manifest.to_dict(orient="records"):
        case_dir = project_root / str(record["case_dir"])
        expected_fine = (
            int(record[fine_count_column])
            if fine_count_column is not None
            else 3000
        )
        input_text = transport_input_path(case_dir).read_text(encoding="utf-8")
        has_open_outlet = bool(
            input_text.count("thermo_modify lost ignore norm no") == 1
            and "thermo_modify lost error norm no" not in input_text
            and not re.search(r"(?m)^fix wall_x1 ", input_text)
        )
        in_domain_fine_by_step = (
            monitor.saved_type2_counts(case_dir) if has_open_outlet else None
        )
        stdout_path = case_dir / "run_stdout.log"
        stdout_exists = stdout_path.is_file()
        if hasattr(monitor, "solver_stdout_text"):
            stdout_text, stdout_sources = monitor.solver_stdout_text(case_dir)
        else:
            stdout_text = (
                stdout_path.read_text(encoding="utf-8", errors="ignore")
                if stdout_exists
                else ""
            )
            stdout_sources = [stdout_path.name] if stdout_exists else []
        stderr_path = (
            monitor.current_solver_stderr_path(case_dir)
            if hasattr(monitor, "current_solver_stderr_path")
            else (
                case_dir / "accelerated_run_stderr.log"
                if (case_dir / "accelerated_run_stdout.log").is_file()
                else case_dir / "run_stderr.log"
            )
        )
        stderr_exists = stderr_path.is_file()
        recovery_metadata: dict[str, object] = {}
        if hasattr(monitor, "normalize_checkpoint_stdout"):
            stdout_text, recovery_metadata = monitor.normalize_checkpoint_stdout(
                stdout_text
            )
        state = monitor.inspect_recovery_case(
            input_text,
            stdout_text,
            (
                stderr_path.read_text(encoding="utf-8", errors="ignore")
                if stderr_exists
                else ""
            ),
            10000,
            expected_fine,
            in_domain_fine_by_step,
        )
        frozen_immutable = None
        if require_frozen:
            frozen = monitor.inspect_latest_frozen_bed(case_dir, 10000)
            frozen_immutable = frozen.get("frozen_bed_immutable")
        timestep = state["timestep_safety_samples"]
        if required_step is None:
            numerical_checks_passed = bool(state["passed"])
            completion_basis = "declared_case_endpoint"
            dangerous_builds_deferred = False
        else:
            # LIGGGHTS prints ``Dangerous builds`` only after a run segment
            # finishes. A longer parent run can therefore provide a complete
            # saved trajectory at the requested comparison horizon before its
            # segment-end neighbour summary exists. Preserve that distinction:
            # any available summary must pass, while an unavailable summary is
            # explicitly deferred to the strict endpoint audit.
            parent_extends_past_horizon = (
                int(state["target_step"]) > required_step
            )
            dangerous_builds_deferred = bool(
                not state["dangerous_neighbor_builds_audited"]
                and parent_extends_past_horizon
            )
            dangerous_builds_acceptable = bool(
                dangerous_builds_deferred
                or state["dangerous_neighbor_builds_passed"]
            )
            numerical_checks_passed = bool(
                state["insertion_complete_step"] is not None
                and int(state["latest_step"]) >= required_step
                and state["all_sampled_atom_conservation"]
                and state["post_insertion_atom_conservation"]
                and state["runtime_timestep_safety"]
                and dangerous_builds_acceptable
                and not state["thermo_steps_unmatched_to_saved_frame"]
                and not state["fatal_signature"]
                and state.get("log_sequence_monotonic", True)
            )
            completion_basis = f"completed_common_horizon_step_{required_step}"
        passed = bool(
            numerical_checks_passed
            and (not require_open_outlet or has_open_outlet)
            and (not require_frozen or frozen_immutable is True)
        )
        rows.append(
            {
                "run_id": record["run_id"],
                "passed": passed,
                "runtime_status": (
                    "started" if stdout_exists or stderr_exists else "not_started"
                ),
                "stdout_exists": stdout_exists,
                "stderr_exists": stderr_exists,
                "solver_stdout_sources": ";".join(stdout_sources),
                "solver_stderr_source": stderr_path.name,
                "checkpoint_continuation_count": recovery_metadata.get(
                    "checkpoint_continuation_count", 0
                ),
                "checkpoint_continuation_step": recovery_metadata.get(
                    "checkpoint_continuation_step"
                ),
                "target_step": state["target_step"],
                "required_step": (
                    state["target_step"] if required_step is None else required_step
                ),
                "completion_basis": completion_basis,
                "expected_fine_particles": expected_fine,
                "open_outlet_required": require_open_outlet,
                "open_outlet_detected": has_open_outlet,
                "particle_accounting_mode": state["particle_accounting_mode"],
                "thermo_steps_unmatched_to_saved_frame": ";".join(
                    str(value)
                    for value in state["thermo_steps_unmatched_to_saved_frame"]
                ),
                "latest_step": state["latest_step"],
                "insertion_complete_step": state["insertion_complete_step"],
                "post_insertion_samples": state["post_insertion_samples"],
                "all_sampled_atom_conservation": state["all_sampled_atom_conservation"],
                "post_insertion_atom_conservation": state["post_insertion_atom_conservation"],
                "runtime_timestep_safety": state["runtime_timestep_safety"],
                "maximum_rayleigh_fraction": max((x["rayleigh_fraction"] for x in timestep), default=float("nan")),
                "maximum_hertz_fraction": max((x["hertz_fraction"] for x in timestep), default=float("nan")),
                "fatal_signature": state["fatal_signature"],
                "dangerous_neighbor_builds_audited": state[
                    "dangerous_neighbor_builds_audited"
                ],
                "dangerous_neighbor_builds_total": state[
                    "dangerous_neighbor_builds_total"
                ],
                "dangerous_neighbor_builds_passed": state[
                    "dangerous_neighbor_builds_passed"
                ],
                "dangerous_neighbor_builds_deferred_to_endpoint": (
                    dangerous_builds_deferred
                ),
                "parent_trajectory_extends_past_required_step": (
                    required_step is not None
                    and int(state["target_step"]) > required_step
                ),
                "frozen_bed_required": require_frozen,
                "frozen_bed_immutable": frozen_immutable,
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    """Parse project, manifest, monitor, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--monitor", required=True)
    parser.add_argument("--require-frozen", action="store_true")
    parser.add_argument(
        "--fine-count-column",
        help="Manifest column containing the target fine-particle count; default is 3000.",
    )
    parser.add_argument("--expected-case-count", type=int, default=3)
    parser.add_argument(
        "--required-step",
        type=int,
        default=None,
        help=(
            "Accept a completed common horizon at this step while retaining all "
            "conservation, timestep, neighbour and frozen-bed checks."
        ),
    )
    parser.add_argument(
        "--allow-closed-domain",
        action="store_true",
        help="Permit legacy closed-domain accounting; sensitivity branches are open by default.",
    )
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the matrix audit and fail unless all cases pass."""
    args = parse_args()
    frame = audit(
        pd.read_csv(Path(args.manifest).resolve()),
        Path(args.project_root).resolve(),
        load_monitor(Path(args.monitor).resolve()),
        args.require_frozen,
        args.fine_count_column,
        not args.allow_closed_domain,
        args.required_step,
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print(frame.to_string(index=False))
    return 0 if len(frame) == args.expected_case_count and frame["passed"].eq(True).all() else 2


if __name__ == "__main__":
    raise SystemExit(main())
