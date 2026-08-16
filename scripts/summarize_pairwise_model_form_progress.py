#!/usr/bin/env python3
"""Summarize saved-frame coverage of the locked pairwise analysis horizon."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

import pandas as pd


MODEL_FAMILIES = {
    "finite_re_full_vector": "combined_finite_re_full_vector",
    "finite_re_dynamic_bed": "combined_finite_re_dynamic_bed",
    "full_vector_dynamic_bed": "combined_full_vector_dynamic_bed",
}
RUN_PATTERN = re.compile(r"^\s*run\s+(\d+)\s*(?:#.*)?$", re.MULTILINE)
TIMESTEP_PATTERN = re.compile(
    r"^\s*timestep\s+([-+0-9.eE]+)\s*(?:#.*)?$", re.MULTILINE
)
DUMP_INTERVAL_PATTERN = re.compile(
    r"^\s*dump\s+\S+\s+all\s+custom\s+(\d+)\s+\S+_(?:all|type2)_\*\.dump",
    re.MULTILINE,
)
STEP_PATTERN = re.compile(r"_(\d+)\.dump$")


def parse_schedule(input_path: Path) -> tuple[int, float, int]:
    """Return target step, timestep and common dump interval."""
    text = input_path.read_text(encoding="utf-8")
    runs = RUN_PATTERN.findall(text)
    timesteps = TIMESTEP_PATTERN.findall(text)
    intervals = {int(value) for value in DUMP_INTERVAL_PATTERN.findall(text)}
    if len(runs) != 1:
        raise ValueError(f"Expected one fixed run command: {input_path}")
    if len(timesteps) != 1:
        raise ValueError(f"Expected one fixed timestep: {input_path}")
    if len(intervals) != 1:
        raise ValueError(f"Expected one common saved-frame interval: {input_path}")
    target = int(runs[0])
    timestep_s = float(timesteps[0])
    dump_interval = intervals.pop()
    if target <= 0:
        raise ValueError(f"Non-positive run target: {input_path}")
    if timestep_s <= 0.0 or dump_interval <= 0:
        raise ValueError(f"Non-positive timestep or dump interval: {input_path}")
    return target, timestep_s, dump_interval


def latest_saved_step(case_dir: Path, run_id: str) -> int:
    """Return the latest nonempty type-2 dump step."""
    steps = []
    for path in case_dir.glob(f"{run_id}_type2_*.dump"):
        match = STEP_PATTERN.search(path.name)
        if match and path.stat().st_size > 0:
            steps.append(int(match.group(1)))
    return max(steps, default=0)


def process_is_alive(pid_path: Path) -> bool:
    """Return whether the recorded mpirun owner is alive."""
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
    except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError):
        return False
    return True


def load_gate(case_dir: Path) -> dict[str, object]:
    """Read the current per-case runtime check when present."""
    path = case_dir / "formal_case_gate.json"
    if not path.is_file() or path.stat().st_size == 0:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(
    rescue_root: Path,
    config_path: Path,
    coverage_step: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build the exact nine-case horizon-coverage progress table."""
    if coverage_step <= 0:
        raise ValueError("Coverage step must be positive")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    analysis_horizon_s = float(config.get("comparison_horizon_s", 0.0))
    if analysis_horizon_s <= 0.0:
        raise ValueError("Analysis horizon must be positive")
    lock = config.get("lock_state", {})
    if config.get("status") != "outcome_blind_analysis_locked":
        raise ValueError("Pairwise analysis is not locked")
    if lock.get("outlet_or_terminal_result_seen") is not False:
        raise ValueError("Pairwise design was not locked before outcomes")

    rows: list[dict[str, object]] = []
    for condition in config.get("conditions", []):
        for model, family in MODEL_FAMILIES.items():
            run_id = condition["run_ids"][model]
            case_dir = (
                rescue_root
                / "combined_model_form_contingencies"
                / family
                / run_id
            )
            input_path = case_dir / "in.debris_injection"
            target, timestep_s, dump_interval = parse_schedule(input_path)
            if coverage_step > target:
                raise ValueError(
                    f"Coverage step exceeds declared target for {run_id}"
                )
            if coverage_step % dump_interval != 0:
                raise ValueError(f"Coverage step is not a saved frame for {run_id}")
            coverage_time_s = coverage_step * timestep_s
            preceding_saved_time_s = (
                coverage_step - dump_interval
            ) * timestep_s
            if not (
                preceding_saved_time_s
                < analysis_horizon_s
                <= coverage_time_s
            ):
                raise ValueError(
                    f"Saved frames do not bracket the analysis horizon for {run_id}"
                )
            latest = latest_saved_step(case_dir, run_id)
            if latest > target:
                raise ValueError(f"Saved step exceeds declared target for {run_id}")
            credited = min(latest, coverage_step)
            exact_all = case_dir / f"{run_id}_all_{coverage_step}.dump"
            exact_type2 = case_dir / f"{run_id}_type2_{coverage_step}.dump"
            gate = load_gate(case_dir)
            rows.append(
                {
                    "family": family,
                    "model": model,
                    "role": condition["role"],
                    "run_id": run_id,
                    "df_over_dp": float(condition["df_over_dp"]),
                    "gas_velocity_m_s": float(condition["gas_velocity_m_s"]),
                    "latest_saved_step": latest,
                    "analysis_horizon_s": analysis_horizon_s,
                    "required_coverage_step": coverage_step,
                    "required_coverage_time_s": coverage_time_s,
                    "preceding_saved_time_s": preceding_saved_time_s,
                    "saved_frame_interval_steps": dump_interval,
                    "credited_coverage_step": credited,
                    "coverage_fraction": credited / coverage_step,
                    "declared_target_step": target,
                    "declared_target_fraction": latest / target,
                    "horizon_coverage_frame_ready": bool(
                        exact_all.is_file()
                        and exact_all.stat().st_size > 0
                        and exact_type2.is_file()
                        and exact_type2.stat().st_size > 0
                    ),
                    "solver_alive": process_is_alive(
                        case_dir / "formal_case.pid"
                    ),
                    "runtime_check_latest_step": gate.get("latest_step"),
                    "runtime_check_passed": gate.get("passed"),
                    "runtime_check_verdict": gate.get("verdict"),
                    "case_dir": str(case_dir),
                }
            )

    table = pd.DataFrame(rows)
    if len(table) != 9 or table["run_id"].nunique() != 9:
        raise ValueError("Locked pairwise design must contain exactly nine cases")
    for column in (
        "analysis_horizon_s",
        "required_coverage_time_s",
        "preceding_saved_time_s",
        "saved_frame_interval_steps",
    ):
        if table[column].nunique() != 1:
            raise ValueError(f"Pairwise cases disagree on {column}")
    credited_total = int(table["credited_coverage_step"].sum())
    target_total = int(9 * coverage_step)
    parent_saved_total = int(table["latest_saved_step"].sum())
    parent_target_total = int(table["declared_target_step"].sum())
    parent_step_ready_count = int(
        (table["latest_saved_step"] >= table["declared_target_step"]).sum()
    )
    ready_count = int(table["horizon_coverage_frame_ready"].sum())
    coverage_time_s = float(table["required_coverage_time_s"].iloc[0])
    preceding_time_s = float(table["preceding_saved_time_s"].iloc[0])
    summary = {
        "schema_version": 3,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": (
            "analysis_horizon_coverage_frames_complete"
            if ready_count == 9
            else "running_toward_analysis_horizon_coverage"
        ),
        "manuscript_claims_allowed": False,
        "case_count": 9,
        "analysis_horizon_s": analysis_horizon_s,
        "required_coverage_step": coverage_step,
        "required_coverage_time_s": coverage_time_s,
        "preceding_saved_time_s": preceding_time_s,
        "lower_bracketing_margin_s": analysis_horizon_s - preceding_time_s,
        "upper_bracketing_margin_s": coverage_time_s - analysis_horizon_s,
        "credited_coverage_step_total": credited_total,
        "coverage_step_total": target_total,
        "coverage_fraction": credited_total / target_total,
        "horizon_coverage_frame_ready_case_count": ready_count,
        "active_solver_count": int(table["solver_alive"].sum()),
        "minimum_case_coverage_fraction": float(
            table["coverage_fraction"].min()
        ),
        "maximum_case_coverage_fraction": float(
            table["coverage_fraction"].max()
        ),
        "parent_trajectory_saved_step_total": parent_saved_total,
        "parent_trajectory_target_step_total": parent_target_total,
        "parent_trajectory_step_fraction": (
            parent_saved_total / parent_target_total
        ),
        "parent_trajectory_step_ready_case_count": parent_step_ready_count,
        "minimum_parent_trajectory_step_fraction": float(
            table["declared_target_fraction"].min()
        ),
        "maximum_parent_trajectory_step_fraction": float(
            table["declared_target_fraction"].max()
        ),
        "manuscript_release_requires_parent_trajectory_end": True,
        "parent_terminal_stability_scope": (
            "The 0.04 s interaction contrast uses the common bracketing "
            "frames, but formal manuscript release also waits for each "
            "parent trajectory's declared endpoint, final restart and "
            "terminal dangerous-neighbor-build summary."
        ),
        "outcome_blind_lock_verified": True,
        "all_latest_steps_within_declared_targets": True,
        "scope": (
            "Operational progress toward the 81,000,000-step saved frame "
            "needed to bracket the predeclared 0.04 s analysis horizon for "
            "the nine pairwise model-form trajectories; not terminal "
            "interaction evidence"
        ),
    }
    return table, summary


def parse_args() -> argparse.Namespace:
    """Parse explicit project inputs and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescue-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--coverage-step", type=int, default=81_000_000)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    """Write the current common-horizon progress files."""
    args = parse_args()
    table, summary = summarize(
        args.rescue_root.resolve(),
        args.config.resolve(),
        args.coverage_step,
    )
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_csv, index=False)
    args.out_json.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
