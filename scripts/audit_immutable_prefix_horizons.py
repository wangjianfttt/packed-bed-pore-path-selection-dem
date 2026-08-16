#!/usr/bin/env python3
"""Audit completed observation windows inside a still-running DEM trajectory."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any


STEP_RE = re.compile(r"_(\d+)\.dump$")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_input(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    timestep_match = re.search(r"(?m)^\s*timestep\s+([0-9.eE+-]+)\s*$", text)
    fine_match = re.search(
        r"(?m)^\s*fix\s+\S+\s+\S+\s+insert/rate/region\b.*\bnparticles\s+(\d+)\b",
        text,
    )
    run_match = re.search(r"(?m)^\s*run\s+(\d+)\s*$", text)
    dump_match = re.search(
        r"(?m)^\s*dump\s+\S+\s+\S+\s+custom\s+(\d+)\s+",
        text,
    )
    if not (timestep_match and fine_match and run_match and dump_match):
        raise ValueError(
            "input must define timestep, insert nparticles, dump interval, and run"
        )
    return {
        "timestep_s": float(timestep_match.group(1)),
        "intended_fine_particles": int(fine_match.group(1)),
        "dump_interval_steps": int(dump_match.group(1)),
        "target_step": int(run_match.group(1)),
    }


def parse_dump(path: Path) -> dict[str, Any]:
    match = STEP_RE.search(path.name)
    if match is None:
        raise ValueError(f"dump filename has no terminal step: {path.name}")
    filename_step = int(match.group(1))
    with path.open(encoding="utf-8") as handle:
        if handle.readline().strip() != "ITEM: TIMESTEP":
            raise ValueError(f"missing timestep header: {path}")
        header_step = int(handle.readline().strip())
        if handle.readline().strip() != "ITEM: NUMBER OF ATOMS":
            raise ValueError(f"missing atom-count header: {path}")
        declared_atoms = int(handle.readline().strip())
        if not handle.readline().startswith("ITEM: BOX BOUNDS"):
            raise ValueError(f"missing box header: {path}")
        for _ in range(3):
            handle.readline()
        columns_line = handle.readline().strip()
        if not columns_line.startswith("ITEM: ATOMS "):
            raise ValueError(f"missing atom columns: {path}")
        columns = columns_line.split()[2:]
        required = {"id", "type", "x", "y", "z"}
        if not required.issubset(columns):
            raise ValueError(f"required columns absent in {path.name}: {sorted(required)}")
        index = {name: columns.index(name) for name in required}
        type1: dict[int, tuple[str, str, str]] = {}
        type2_ids: set[int] = set()
        all_ids: set[int] = set()
        rows = 0
        for line in handle:
            fields = line.split()
            if not fields:
                continue
            rows += 1
            particle_id = int(fields[index["id"]])
            particle_type = int(fields[index["type"]])
            if particle_id in all_ids:
                raise ValueError(f"duplicate particle ID {particle_id} in {path.name}")
            all_ids.add(particle_id)
            if particle_type == 1:
                type1[particle_id] = (
                    fields[index["x"]],
                    fields[index["y"]],
                    fields[index["z"]],
                )
            elif particle_type == 2:
                type2_ids.add(particle_id)
    if filename_step != header_step:
        raise ValueError(
            f"filename/header step mismatch in {path.name}: "
            f"{filename_step} != {header_step}"
        )
    if rows != declared_atoms:
        raise ValueError(
            f"declared/parsed atom mismatch in {path.name}: {declared_atoms} != {rows}"
        )
    if len(type1) + len(type2_ids) != rows:
        raise ValueError(f"unexpected particle type in {path.name}")
    return {
        "path": path,
        "step": header_step,
        "declared_atoms": declared_atoms,
        "type1": type1,
        "type2_ids": type2_ids,
        "sha256": sha256(path),
    }


def audit(
    case_dir: Path,
    input_path: Path,
    horizons_s: list[float],
    expected_bed: int,
    expected_fine: int,
    max_bracket_s: float,
    case_id: str | None = None,
    reporting_levels: list[float] | None = None,
) -> dict[str, Any]:
    input_values = parse_input(input_path)
    dump_paths = sorted(case_dir.glob("*_type2_*.dump"))
    if not dump_paths:
        raise ValueError(f"no *_type2_*.dump files in {case_dir}")
    dumps = sorted((parse_dump(path) for path in dump_paths), key=lambda row: row["step"])
    if len({row["step"] for row in dumps}) != len(dumps):
        raise ValueError("duplicate dump steps")

    checks: dict[str, bool] = {
        "input_fine_count_matches": input_values["intended_fine_particles"]
        == expected_fine,
        "all_frames_have_expected_bed_count": all(
            len(row["type1"]) == expected_bed for row in dumps
        ),
        "bed_ids_and_coordinates_immutable": all(
            row["type1"] == dumps[0]["type1"] for row in dumps[1:]
        ),
        "all_frames_have_at_most_expected_fines": all(
            len(row["type2_ids"]) <= expected_fine for row in dumps
        ),
    }

    windows: list[dict[str, Any]] = []
    for horizon_s in sorted(horizons_s):
        target_step_float = horizon_s / input_values["timestep_s"]
        target_step = int(round(target_step_float))
        if not math.isclose(target_step_float, target_step, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"horizon {horizon_s} s is not an integer timestep")
        before = [row for row in dumps if row["step"] <= target_step]
        after = [row for row in dumps if row["step"] >= target_step]
        if not before or not after:
            raise ValueError(f"horizon {horizon_s} s is not bracketed")
        left = before[-1]
        right = after[0]
        bracket_s = (right["step"] - left["step"]) * input_values["timestep_s"]
        removed_left = expected_fine - len(left["type2_ids"])
        removed_right = expected_fine - len(right["type2_ids"])
        subset_passed = right["type2_ids"].issubset(left["type2_ids"])
        window_checks = {
            "time_ordered": left["step"] <= target_step <= right["step"],
            "bracket_within_limit": bracket_s <= max_bracket_s + 1e-15,
            "fine_ids_only_disappear_across_bracket": subset_passed,
            "removed_count_monotone": 0 <= removed_left <= removed_right <= expected_fine,
        }
        checks.update(
            {
                f"{horizon_s:g}s_{name}": passed
                for name, passed in window_checks.items()
            }
        )
        windows.append(
            {
                "horizon_s": horizon_s,
                "target_step": target_step,
                "before": {
                    "step": left["step"],
                    "time_s": left["step"] * input_values["timestep_s"],
                    "remaining_fine_particles": len(left["type2_ids"]),
                    "removed_fine_particles": removed_left,
                    "path": str(left["path"]),
                    "sha256": left["sha256"],
                },
                "after": {
                    "step": right["step"],
                    "time_s": right["step"] * input_values["timestep_s"],
                    "remaining_fine_particles": len(right["type2_ids"]),
                    "removed_fine_particles": removed_right,
                    "path": str(right["path"]),
                    "sha256": right["sha256"],
                },
                "bracket_width_s": bracket_s,
                "btc_interval": [
                    removed_left / expected_fine,
                    removed_right / expected_fine,
                ],
                "interval_is_point_value": removed_left == removed_right,
                "resolved_btc_at_horizon": (
                    removed_left / expected_fine
                    if removed_left == removed_right
                    else None
                ),
                "exact_btc_at_horizon": (
                    removed_left / expected_fine
                    if left["step"] == right["step"]
                    else None
                ),
                "checks": window_checks,
            }
        )

    reporting_results: list[dict[str, Any]] = []
    if reporting_levels:
        full_frames = [
            row for row in dumps if len(row["type2_ids"]) == expected_fine
        ]
        checks["full_insertion_observed_before_reporting_levels"] = bool(full_frames)
        for level in sorted(reporting_levels):
            if not (0.0 < level <= 1.0):
                raise ValueError(f"invalid reporting level: {level}")
            threshold = math.ceil(level * expected_fine - 1e-12)
            candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for left, right in zip(dumps, dumps[1:]):
                removed_left = expected_fine - len(left["type2_ids"])
                removed_right = expected_fine - len(right["type2_ids"])
                adjacent = (
                    right["step"] - left["step"]
                    == input_values["dump_interval_steps"]
                )
                full_seen = any(frame["step"] <= left["step"] for frame in full_frames)
                if (
                    full_seen
                    and adjacent
                    and 0 <= removed_left < threshold <= removed_right
                ):
                    candidates.append((left, right))
            key = f"reporting_{level:g}"
            unique_pair = len(candidates) == 1
            checks[f"{key}_unique_adjacent_crossing_pair"] = unique_pair
            if not unique_pair:
                continue
            left, right = candidates[0]
            removed_left = expected_fine - len(left["type2_ids"])
            removed_right = expected_fine - len(right["type2_ids"])
            ids_only_disappear = right["type2_ids"].issubset(left["type2_ids"])
            bracket_s = (
                right["step"] - left["step"]
            ) * input_values["timestep_s"]
            checks[f"{key}_fine_ids_only_disappear"] = ids_only_disappear
            checks[f"{key}_bracket_within_limit"] = (
                bracket_s <= max_bracket_s + 1e-15
            )
            reporting_results.append(
                {
                    "btc_reporting_level": level,
                    "minimum_unique_outlet_crossings": threshold,
                    "first_reached_time_interval_s": [
                        left["step"] * input_values["timestep_s"],
                        right["step"] * input_values["timestep_s"],
                    ],
                    "interval_width_s": bracket_s,
                    "before": {
                        "step": left["step"],
                        "removed_fine_particles": removed_left,
                        "path": str(left["path"]),
                        "sha256": left["sha256"],
                    },
                    "after": {
                        "step": right["step"],
                        "removed_fine_particles": removed_right,
                        "path": str(right["path"]),
                        "sha256": right["sha256"],
                    },
                    "fine_ids_only_disappear": ids_only_disappear,
                }
            )

    passed = all(checks.values())
    return {
        "schema_version": 1,
        "status": (
            "complete_immutable_prefix_horizon_audit"
            if passed
            else "failed_immutable_prefix_horizon_audit"
        ),
        "all_checks_passed": passed,
        "manuscript_claims_allowed": False,
        "formal_terminal_pending": True,
        "case_id": case_id or case_dir.name,
        "input": {
            "path": str(input_path),
            "sha256": sha256(input_path),
            **input_values,
        },
        "expected_bed_particles": expected_bed,
        "expected_fine_particles": expected_fine,
        "maximum_allowed_bracket_s": max_bracket_s,
        "audited_dump_count": len(dumps),
        "windows": windows,
        "reporting_levels": reporting_results,
        "checks": checks,
        "scope": (
            "Read-only audit of observation windows already bracketed by immutable "
            "saved frames in a still-running trajectory. It fixes finite-window BTC "
            "intervals only; it does not replace the terminal dump, formal particle "
            "balance, 35/35 synthesis, or authorize manuscript claims."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--horizon-s", type=float, action="append", required=True)
    parser.add_argument("--expected-bed", type=int, default=10000)
    parser.add_argument("--expected-fine", type=int, default=3000)
    parser.add_argument("--max-bracket-s", type=float, default=0.001)
    parser.add_argument("--case-id")
    parser.add_argument("--reporting-level", type=float, action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(
        args.case_dir,
        args.input,
        args.horizon_s,
        args.expected_bed,
        args.expected_fine,
        args.max_bracket_s,
        args.case_id,
        args.reporting_level,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["all_checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
