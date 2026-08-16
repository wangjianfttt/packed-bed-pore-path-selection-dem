#!/usr/bin/env python3
"""Check nonterminal accounting for active DEM transport trajectories."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from analyze_open_outlet_transport import (
    SOLVER_FATAL_RE,
    THERMO_ATOMS_RE,
    cumulative_inserted_at,
    current_solver_attempt_text,
    load_insertion_history,
    normalize_recovered_solver_stdout,
    read_type2_frame,
    solver_stdout_text,
    sorted_dump_paths,
)


def parse_case_spec(value: str) -> tuple[Path, int]:
    """Parse ``CASE_DIRECTORY@TARGET_STEP`` from the command line."""
    raw_path, separator, raw_target = value.rpartition("@")
    if not separator or not raw_path:
        raise argparse.ArgumentTypeError(
            f"case specification must be CASE_DIRECTORY@TARGET_STEP: {value}"
        )
    try:
        target = int(raw_target)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid target step: {value}") from error
    if target <= 0:
        raise argparse.ArgumentTypeError(f"target step must be positive: {value}")
    return Path(raw_path), target


def intended_fine_count(case_dir: Path) -> int:
    """Return the configured total number of inserted fine particles."""
    config_path = case_dir / "debris.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing debris configuration: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    count = int(config["debris_total_number"])
    if count <= 0:
        raise ValueError(f"invalid debris_total_number in {config_path}: {count}")
    return count


def latest_thermo_atom_count(case_dir: Path, step: int) -> tuple[int | None, bool]:
    """Return the atom count at one saved step from the current recovery stream."""
    stdout_text, _ = solver_stdout_text(case_dir)
    if not stdout_text:
        return None, False
    normalized, _ = normalize_recovered_solver_stdout(stdout_text)
    values = [
        int(atoms)
        for thermo_step, atoms in THERMO_ATOMS_RE.findall(normalized)
        if int(thermo_step) == step
    ]
    return (values[-1], True) if values else (None, False)


def monitor_case(case_dir: Path, target_step: int) -> dict[str, object]:
    """Summarize the latest fully saved state of one active loading case."""
    case_dir = case_dir.resolve()
    paths = sorted_dump_paths(case_dir)
    if not paths:
        raise FileNotFoundError(f"no type-2 trajectory dump in {case_dir}")
    frame = read_type2_frame(paths[-1])
    inserted = cumulative_inserted_at(
        load_insertion_history(case_dir), frame.timestep, len(frame.ids)
    )
    expected_fines = intended_fine_count(case_dir)
    thermo_atoms, thermo_aligned = latest_thermo_atom_count(case_dir, frame.timestep)
    atom_delta = (
        None if thermo_atoms is None else int(thermo_atoms - (10_000 + len(frame.ids)))
    )
    stdout_text, stdout_sources = solver_stdout_text(case_dir)
    current_text = current_solver_attempt_text(stdout_text)
    checks = {
        "saved_step_within_target": frame.timestep <= target_step,
        "inserted_count_within_intended_count": inserted <= expected_fines,
        "in_domain_count_not_above_inserted": len(frame.ids) <= inserted,
        "latest_ids_unique": len(set(map(int, frame.ids))) == len(frame.ids),
        "current_attempt_has_no_fatal_signature": not bool(
            SOLVER_FATAL_RE.search(current_text)
        ),
        "latest_dump_has_aligned_thermo": thermo_aligned,
        "latest_thermo_atom_count_matches_dump": atom_delta == 0,
    }
    return {
        "run_id": case_dir.name,
        "case_dir": str(case_dir),
        "latest_dump": str(paths[-1]),
        "latest_step": int(frame.timestep),
        "target_step": int(target_step),
        "saved_step_fraction": float(frame.timestep / target_step),
        "intended_fine_count": expected_fines,
        "inserted_count_at_latest_step": int(inserted),
        "in_domain_fine_count": int(len(frame.ids)),
        "removed_or_crossed_count_lower_bound": int(inserted - len(frame.ids)),
        "thermo_atom_count": thermo_atoms,
        "thermo_atom_delta": atom_delta,
        "solver_stdout_sources": stdout_sources,
        "checks": checks,
        "passed": all(checks.values()),
    }


def build_report(case_specs: list[tuple[Path, int]]) -> dict[str, object]:
    """Build one health report without upgrading nonterminal scientific status."""
    cases = [monitor_case(path, target) for path, target in case_specs]
    return {
        "status": (
            "passed_runtime_snapshot"
            if cases and all(bool(case["passed"]) for case in cases)
            else "failed_runtime_snapshot"
        ),
        "passed": bool(cases) and all(bool(case["passed"]) for case in cases),
        "scope": (
            "nonterminal runtime health; not terminal transport, paired "
            "sensitivity or numerical-CT evidence"
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_count": len(cases),
        "cases": cases,
    }


def main() -> int:
    """Write the current high-loading runtime-health report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", type=parse_case_spec, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.case)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
