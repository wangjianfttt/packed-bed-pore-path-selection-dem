#!/usr/bin/env python3
"""Summarize saved-step progress for the Paper 1 transport matrix."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


RUN_PATTERN = re.compile(r"^\s*run\s+(\d+)\s*(?:#.*)?$", re.MULTILINE)
STEP_PATTERN = re.compile(r"_(\d+)\.dump$")


def parse_target_step(input_path: Path) -> int:
    """Return the final fixed integer run length declared by a case input."""
    if not input_path.is_file():
        raise FileNotFoundError(f"missing LIGGGHTS input: {input_path}")
    matches = RUN_PATTERN.findall(input_path.read_text(encoding="utf-8"))
    if len(matches) != 1:
        raise ValueError(
            f"expected one fixed integer run command in {input_path}, found {len(matches)}"
        )
    target = int(matches[0])
    if target <= 0:
        raise ValueError(f"non-positive target step in {input_path}: {target}")
    return target


def latest_saved_step(case_dir: Path, run_id: str) -> int:
    """Return the greatest saved dump step for one case, or zero if absent."""
    steps: list[int] = []
    for pattern in (f"{run_id}_all_*.dump", f"{run_id}_type2_*.dump"):
        for path in case_dir.glob(pattern):
            match = STEP_PATTERN.search(path.name)
            if match and path.stat().st_size > 0:
                steps.append(int(match.group(1)))
    return max(steps, default=0)


def process_is_alive(pid_path: Path) -> bool:
    """Return whether the PID stored by the case currently exists."""
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
    except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError):
        return False
    return True


def classify_case(case_dir: Path, run_id: str, latest: int, target: int) -> str:
    """Classify a case from terminal files, saved progress and live PID."""
    final_restart = case_dir / f"{run_id}.restart"
    if latest >= target and final_restart.is_file() and final_restart.stat().st_size > 0:
        return "completed"
    if process_is_alive(case_dir / "formal_case.pid"):
        return "running"
    if latest > 0 or any(case_dir.glob(f"{run_id}*checkpoint*.restart")):
        return "partial_inactive"
    logs = [case_dir / "run_stdout.log", case_dir / "run_stderr.log"]
    if any(path.is_file() and path.stat().st_size > 0 for path in logs):
        return "started_no_dump"
    return "pristine"


def summarize_manifest(project_root: Path, manifest_path: Path) -> pd.DataFrame:
    """Build one progress row per unique manifest case."""
    manifest = pd.read_csv(manifest_path)
    required = {"run_id", "case_dir"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"manifest lacks columns: {sorted(missing)}")
    if manifest["run_id"].duplicated().any():
        raise ValueError("manifest contains duplicate run IDs")

    rows: list[dict[str, object]] = []
    for source in manifest.itertuples(index=False):
        run_id = str(source.run_id)
        case_dir = Path(str(source.case_dir))
        if not case_dir.is_absolute():
            case_dir = project_root / case_dir
        if not case_dir.is_dir():
            raise FileNotFoundError(f"missing case directory: {case_dir}")
        target = parse_target_step(case_dir / "in.debris_injection")
        latest = latest_saved_step(case_dir, run_id)
        credited = min(latest, target)
        state = classify_case(case_dir, run_id, latest, target)
        rows.append(
            {
                "run_id": run_id,
                "case_dir": str(case_dir),
                "target_step": target,
                "latest_saved_step": latest,
                "credited_step": credited,
                "remaining_step": target - credited,
                "fraction_complete": credited / target,
                "state": state,
            }
        )
    return pd.DataFrame(rows)


def append_history(history_path: Path, summary: dict[str, object]) -> pd.DataFrame:
    """Append an aggregate snapshot and return the updated history table."""
    row = pd.DataFrame([summary])
    if history_path.is_file() and history_path.stat().st_size > 0:
        history = pd.read_csv(history_path)
        history = pd.concat([history, row], ignore_index=True)
    else:
        history = row
    history = history.drop_duplicates(subset=["timestamp_utc"], keep="last")
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(history_path, index=False)
    return history


def estimate_rate(history: pd.DataFrame) -> tuple[float | None, float | None]:
    """Estimate aggregate steps per hour and remaining days from saved snapshots."""
    if len(history) < 2:
        return None, None
    table = history.copy()
    table["timestamp_utc"] = pd.to_datetime(table["timestamp_utc"], utc=True)
    table = table.sort_values("timestamp_utc")
    end = table.iloc[-1]
    candidates = table[
        table["timestamp_utc"] <= end["timestamp_utc"] - pd.Timedelta(hours=1)
    ]
    if candidates.empty:
        return None, None
    start = candidates.iloc[-1]
    hours = (end["timestamp_utc"] - start["timestamp_utc"]).total_seconds() / 3600
    delta = float(end["credited_step_total"] - start["credited_step_total"])
    if hours <= 0 or delta <= 0:
        return None, None
    rate = delta / hours
    days = float(end["remaining_step_total"]) / rate / 24
    return rate, days


def current_workload_history(history: pd.DataFrame) -> pd.DataFrame:
    """Keep snapshots with the same active-case composition as the latest row.

    Aggregate throughput from an earlier many-case stage must not be reused
    after the campaign has narrowed to fewer running cases.  Older history
    files without state-count columns retain their previous behaviour.
    """
    workload_columns = [
        name
        for name in (
            "completed_case_count",
            "running_case_count",
            "partial_inactive_case_count",
            "started_no_dump_case_count",
            "pristine_case_count",
        )
        if name in history.columns
    ]
    if not workload_columns or history.empty:
        return history.copy()
    latest = history.sort_values("timestamp_utc").iloc[-1]
    selected = pd.Series(True, index=history.index)
    for name in workload_columns:
        selected &= history[name] == latest[name]
    return history.loc[selected].copy()


def estimate_rate_details(history: pd.DataFrame) -> dict[str, object]:
    """Return a dump-spacing-resistant rate estimate and its observed range.

    A scheduling estimate is withheld until at least three non-overlapping
    same-workload intervals of at least 0.75 h are available.  Greedy
    interval construction prevents extra manual snapshots between hourly
    monitor records from destroying otherwise usable intervals.  Once the
    minimum is met, the median interval rate becomes the scheduling estimate.
    Quartiles describe observed throughput variation only; they are not
    statistical confidence limits.
    """
    rate_history = current_workload_history(history)
    result: dict[str, object] = {
        "measured_steps_per_hour": None,
        "estimated_remaining_days": None,
        "workload_state_sample_count": int(len(rate_history)),
        "hourly_rate_sample_count": 0,
        "measured_steps_per_hour_p25": None,
        "measured_steps_per_hour_p75": None,
        "estimated_remaining_days_fast": None,
        "estimated_remaining_days_slow": None,
        "schedule_estimate_eligible": False,
        "projection_status": "insufficient_observed_intervals",
        "estimate_basis": (
            "insufficient same-workload history; require three non-overlapping "
            "intervals of at least 0.75 h before reporting an ETA"
        ),
    }
    if len(rate_history) < 2:
        return result

    table = rate_history.copy()
    table["timestamp_utc"] = pd.to_datetime(table["timestamp_utc"], utc=True)
    table = table.sort_values("timestamp_utc").drop_duplicates(
        subset=["timestamp_utc"], keep="last"
    )
    rows = list(table.itertuples(index=False))
    interval_rates: list[float] = []
    start_index = 0
    while start_index < len(rows) - 1:
        start = rows[start_index]
        end_index = next(
            (
                index
                for index in range(start_index + 1, len(rows))
                if (rows[index].timestamp_utc - start.timestamp_utc).total_seconds()
                >= 0.75 * 3600.0
            ),
            None,
        )
        if end_index is None:
            break
        end = rows[end_index]
        elapsed_hours = (
            end.timestamp_utc - start.timestamp_utc
        ).total_seconds() / 3600.0
        step_delta = float(end.credited_step_total) - float(start.credited_step_total)
        if step_delta >= 0:
            rate = step_delta / elapsed_hours
            if math.isfinite(rate):
                interval_rates.append(rate)
        start_index = end_index
    finite_rates = pd.Series(interval_rates, dtype=float)
    result["hourly_rate_sample_count"] = int(len(finite_rates))
    if finite_rates.empty:
        return result

    if len(finite_rates) >= 3:
        p25 = float(finite_rates.quantile(0.25))
        p75 = float(finite_rates.quantile(0.75))
        result["measured_steps_per_hour_p25"] = p25
        result["measured_steps_per_hour_p75"] = p75
        remaining = float(table.iloc[-1]["remaining_step_total"])
        if p75 > 0:
            result["estimated_remaining_days_fast"] = remaining / p75 / 24.0
        if p25 > 0:
            result["estimated_remaining_days_slow"] = remaining / p25 / 24.0
        median_rate = float(finite_rates.median())
        if median_rate > 0:
            result["measured_steps_per_hour"] = median_rate
            result["estimated_remaining_days"] = remaining / median_rate / 24.0
            result["estimate_basis"] = (
                f"median of {len(finite_rates)} same-workload saved-step intervals "
                "of at least 0.75 h; "
                "quartiles are observed throughput variation"
            )
            result["schedule_estimate_eligible"] = True
            result["projection_status"] = "stable_observed_interval_median"
    else:
        result["projection_status"] = (
            f"provisional_{len(finite_rates)}_of_3_required_intervals"
        )
        result["estimate_basis"] = (
            f"{len(finite_rates)} of 3 required non-overlapping same-workload "
            "intervals observed; ETA withheld"
        )
    return result


def main() -> None:
    """Write detailed CSV, compact JSON and append-only progress history."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    args = parser.parse_args()

    details = summarize_manifest(args.project_root.resolve(), args.manifest.resolve())
    args.details.parent.mkdir(parents=True, exist_ok=True)
    details.to_csv(args.details, index=False)

    timestamp = datetime.now(timezone.utc).isoformat()
    counts = details["state"].value_counts().to_dict()
    aggregate: dict[str, object] = {
        "timestamp_utc": timestamp,
        "case_count": int(len(details)),
        "target_step_total": int(details["target_step"].sum()),
        "credited_step_total": int(details["credited_step"].sum()),
        "remaining_step_total": int(details["remaining_step"].sum()),
        "fraction_complete": float(
            details["credited_step"].sum() / details["target_step"].sum()
        ),
        "completed_case_count": int(counts.get("completed", 0)),
        "running_case_count": int(counts.get("running", 0)),
        "partial_inactive_case_count": int(counts.get("partial_inactive", 0)),
        "started_no_dump_case_count": int(counts.get("started_no_dump", 0)),
        "pristine_case_count": int(counts.get("pristine", 0)),
    }
    history = append_history(args.history, aggregate)
    aggregate.update(estimate_rate_details(history))
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
