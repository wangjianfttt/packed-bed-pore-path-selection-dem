#!/usr/bin/env python3
"""Summarize input-derived progress for active Paper 1 LIGGGHTS cases."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import pandas as pd


def parse_input_schedule(input_path: Path) -> tuple[int, float]:
    """Return total fixed run steps and timestep from one original case input."""
    text = input_path.read_text(encoding="utf-8", errors="replace")
    timestep = re.search(
        r"(?m)^\s*timestep\s+([-+0-9.eE]+)\s*(?:#.*)?$", text
    )
    runs = [
        int(value)
        for value in re.findall(r"(?m)^\s*run\s+(\d+)\s*(?:#.*)?$", text)
    ]
    if timestep is None or not runs:
        raise ValueError(f"Input lacks a timestep or fixed-step run: {input_path}")
    timestep_s = float(timestep.group(1))
    if timestep_s <= 0.0:
        raise ValueError(f"Input timestep is not positive: {input_path}")
    return sum(runs), timestep_s


def latest_numeric_dump_step(case_dir: Path) -> int:
    """Return the largest numeric type-2 dump step, or zero before first output."""
    steps = []
    for path in case_dir.glob("*_type2_*.dump"):
        match = re.search(r"_(\d+)\.dump$", path.name)
        if match:
            steps.append(int(match.group(1)))
    return max(steps, default=0)


def active_case_dirs(
    proc_root: Path, project_root: Path, solver_token: str
) -> list[Path]:
    """Return unique solver-owner working directories beneath the project root."""
    project_root = project_root.resolve()
    cases: set[Path] = set()
    if not proc_root.is_dir():
        raise FileNotFoundError(f"Process directory does not exist: {proc_root}")
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            )
            cwd = (entry / "cwd").resolve()
        except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
            continue
        if not command.lstrip().startswith("mpirun ") or solver_token not in command:
            continue
        try:
            cwd.relative_to(project_root)
        except ValueError:
            continue
        cases.add(cwd)
    return sorted(cases)


def summarize_case(case_dir: Path, project_root: Path) -> dict[str, object]:
    """Summarize one active case from its original input and saved dumps."""
    input_path = case_dir / "in.debris_injection"
    target_step, timestep_s = parse_input_schedule(input_path)
    latest_step = latest_numeric_dump_step(case_dir)
    if latest_step > target_step:
        raise ValueError(f"Saved step exceeds the declared endpoint: {case_dir}")
    return {
        "case": str(case_dir.relative_to(project_root)),
        "latest_saved_step": latest_step,
        "target_step": target_step,
        "saved_step_fraction": latest_step / target_step,
        "timestep_s": timestep_s,
        "latest_saved_time_s": latest_step * timestep_s,
        "target_time_s": target_step * timestep_s,
        "input_path": str(input_path),
    }


def parse_args() -> argparse.Namespace:
    """Parse Linux process, project and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--proc-root", default="/proc")
    parser.add_argument("--solver-token", default="lmp_mpi_ubuntu-22.04")
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    return parser.parse_args()


def main() -> int:
    """Write one active-case table and compact summary."""
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    cases = active_case_dirs(Path(args.proc_root), project_root, args.solver_token)
    rows = [summarize_case(case, project_root) for case in cases]
    table = pd.DataFrame(rows)
    out_csv = Path(args.out_csv)
    out_json = Path(args.out_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "active_case_count": len(rows),
        "all_latest_steps_within_targets": True,
        "cases": rows,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
