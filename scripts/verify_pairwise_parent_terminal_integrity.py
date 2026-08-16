#!/usr/bin/env python3
"""Verify and hash-bind the nine pairwise parent trajectory endpoints."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pandas as pd


FAMILIES = {
    "finite_re_full_vector": "combined_finite_re_full_vector",
    "finite_re_dynamic_bed": "combined_finite_re_dynamic_bed",
    "full_vector_dynamic_bed": "combined_full_vector_dynamic_bed",
}
BOOLEAN_TRUE_COLUMNS = (
    "passed",
    "all_sampled_atom_conservation",
    "post_insertion_atom_conservation",
    "runtime_timestep_safety",
    "dangerous_neighbor_builds_passed",
)
REQUIRED_COLUMNS = {
    "run_id",
    "passed",
    "latest_step",
    "target_step",
    "all_sampled_atom_conservation",
    "post_insertion_atom_conservation",
    "runtime_timestep_safety",
    "fatal_signature",
    "dangerous_neighbor_builds_total",
    "dangerous_neighbor_builds_passed",
    "checkpoint_continuation_count",
    "checkpoint_continuation_step",
    "solver_stdout_sources",
    "solver_stderr_source",
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_true(series: pd.Series) -> pd.Series:
    """Return a strict case-insensitive Boolean-true mask."""

    return series.astype(str).str.lower().eq("true")


def verify(root: Path, config_path: Path) -> dict[str, object]:
    """Return a complete, hash-bound parent-endpoint record."""

    root = root.resolve()
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {
        str(condition["run_ids"][model])
        for condition in config.get("conditions", [])
        for model in FAMILIES
    }
    if len(expected) != 9:
        raise ValueError(f"Expected nine locked parent run IDs; found {len(expected)}")

    artifacts: dict[str, str] = {}
    frames = []
    for model, family in FAMILIES.items():
        path = root / "analysis" / family / "sensitivity_runtime_audit.csv"
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
        if missing:
            raise ValueError(f"{path} lacks columns: {missing}")
        frame["pairwise_model"] = model
        frames.append(frame)
        artifacts[str(path.relative_to(root))] = sha256(path)

    parents = pd.concat(frames, ignore_index=True)
    run_ids = parents["run_id"].astype(str)
    latest = pd.to_numeric(parents["latest_step"], errors="coerce")
    target = pd.to_numeric(parents["target_step"], errors="coerce")
    dangerous = pd.to_numeric(
        parents["dangerous_neighbor_builds_total"], errors="coerce"
    )
    checkpoint_count = pd.to_numeric(
        parents["checkpoint_continuation_count"], errors="coerce"
    )
    checkpoint_step = pd.to_numeric(
        parents["checkpoint_continuation_step"], errors="coerce"
    )
    continued = checkpoint_count.fillna(0).gt(0)
    issues = []
    if len(parents) != 9 or run_ids.nunique() != 9 or set(run_ids) != expected:
        issues.append("locked_nine_parent_run_ids_mismatch")
    if not latest.notna().all() or not target.gt(0).all() or not latest.eq(target).all():
        issues.append("one_or_more_parent_trajectories_not_at_declared_endpoint")
    if not parents[list(BOOLEAN_TRUE_COLUMNS)].apply(as_true).all().all():
        issues.append("one_or_more_parent_numerical_checks_failed")
    if not parents["fatal_signature"].astype(str).str.lower().eq("false").all():
        issues.append("fatal_solver_signature_present")
    if not dangerous.eq(0).all():
        issues.append("dangerous_neighbor_builds_nonzero_or_missing")
    for column in ("solver_stdout_sources", "solver_stderr_source"):
        if not parents[column].fillna("").astype(str).str.strip().ne("").all():
            issues.append(f"{column}_missing")
    if not checkpoint_count.fillna(0).ge(0).all():
        issues.append("invalid_checkpoint_continuation_count")
    if continued.any() and not checkpoint_step.loc[continued].notna().all():
        issues.append("checkpoint_continuation_step_missing")

    records = []
    for row in parents.sort_values(["pairwise_model", "run_id"]).itertuples():
        count = (
            0
            if pd.isna(row.checkpoint_continuation_count)
            else int(float(row.checkpoint_continuation_count))
        )
        step = row.checkpoint_continuation_step
        records.append(
            {
                "pairwise_model": str(row.pairwise_model),
                "run_id": str(row.run_id),
                "latest_step": int(row.latest_step),
                "target_step": int(row.target_step),
                "dangerous_neighbor_builds_total": int(
                    row.dangerous_neighbor_builds_total
                ),
                "checkpoint_continuation_count": count,
                "checkpoint_continuation_step": (
                    None if pd.isna(step) else int(step)
                ),
                "solver_stdout_sources": str(row.solver_stdout_sources),
                "solver_stderr_source": str(row.solver_stderr_source),
            }
        )
    return {
        "schema_version": 1,
        "status": (
            "complete_pairwise_parent_terminal_integrity"
            if not issues
            else "failed_pairwise_parent_terminal_integrity"
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "parent_count": len(parents),
        "all_parent_endpoints_complete": not issues,
        "issues": issues,
        "artifacts": artifacts,
        "records": records,
        "scope": (
            "nine predeclared pairwise parent trajectories at their individual "
            "solver endpoints, including checkpoint-continuation log sources"
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse pairwise output and destination paths."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    """Write one atomic parent-endpoint integrity record."""

    args = parse_args()
    try:
        payload = verify(args.root, args.config)
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as error:
        payload = {
            "schema_version": 1,
            "status": "failed_pairwise_parent_terminal_integrity",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "all_parent_endpoints_complete": False,
            "issues": [str(error)],
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(json.dumps(payload, indent=2))
    return 0 if payload.get("all_parent_endpoints_complete") is True else 2


if __name__ == "__main__":
    raise SystemExit(main())
