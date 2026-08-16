#!/usr/bin/env python3
"""Verify and optionally isolate-copy two corrective high-loading cases.

The default mode is read-only.  Even materialization only copies the frozen
input and metadata into new directories; this program contains no solver
launch path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any


NPARTICLES_RE = re.compile(
    r"(?m)^fix\s+insert_debris\s+all\s+insert/rate/region\b[^\n]*"
    r"\bnparticles\s+(\d+)\b"
)
RUN_RE = re.compile(r"(?m)^run\s+(\d+)\s*$")
READ_DATA_RE = re.compile(r"(?m)^read_data\s+(\S+)\s*$")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unique_integer_match(pattern: re.Pattern[str], text: str, label: str) -> int:
    """Read one required positive integer input contract."""
    matches = pattern.findall(text)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {label} contract")
    value = int(matches[0])
    if value <= 0:
        raise ValueError(f"{label} must be positive")
    return value


def verify_plan(plan_path: Path) -> dict[str, Any]:
    """Verify frozen sources, bed data, destinations and physical contracts."""
    plan_path = plan_path.resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("purpose") != (
        "prepare_but_do_not_launch_two_full_high_loading_corrective_reruns"
    ):
        raise ValueError("Unexpected corrective-rerun plan purpose")
    if int(plan.get("mpi_ranks_per_case", 0)) != 3:
        raise ValueError("Corrective cases must retain three MPI ranks")
    cases = plan.get("cases")
    if not isinstance(cases, list) or len(cases) != 2:
        raise ValueError("Corrective plan must contain exactly two cases")

    bed = Path(plan["shared_bed_data"]["path"]).resolve()
    if not bed.is_file() or bed.stat().st_size == 0:
        raise FileNotFoundError(bed)
    actual_bed_sha = sha256(bed)
    if actual_bed_sha != plan["shared_bed_data"]["sha256"]:
        raise ValueError("Shared frozen-bed SHA-256 differs from the plan")

    destinations: set[Path] = set()
    records: list[dict[str, Any]] = []
    for case in cases:
        source = Path(case["source_case_dir"]).resolve()
        destination = Path(case["proposed_isolated_case_dir"]).resolve()
        if source == destination or source in destination.parents:
            raise ValueError("Corrective destination must be isolated from its source")
        if destination in destinations:
            raise ValueError("Corrective destinations must be unique")
        destinations.add(destination)

        input_path = source / "in.debris_injection"
        metadata_path = source / "debris.yaml"
        for required in (input_path, metadata_path):
            if not required.is_file() or required.stat().st_size == 0:
                raise FileNotFoundError(required)
        actual_input_sha = sha256(input_path)
        actual_metadata_sha = sha256(metadata_path)
        if actual_input_sha != case["input_sha256"]:
            raise ValueError(f"Input SHA-256 differs for {case['run_id']}")
        if actual_metadata_sha != case["metadata_sha256"]:
            raise ValueError(f"Metadata SHA-256 differs for {case['run_id']}")

        input_text = input_path.read_text(encoding="utf-8")
        planned_particles = unique_integer_match(
            NPARTICLES_RE, input_text, "insert_debris nparticles"
        )
        target_step = unique_integer_match(RUN_RE, input_text, "run")
        read_data_matches = READ_DATA_RE.findall(input_text)
        if len(read_data_matches) != 1:
            raise ValueError("Expected exactly one read_data contract")
        if Path(read_data_matches[0]).resolve() != bed:
            raise ValueError("Corrective input does not use the planned frozen bed")
        if "read_restart " in input_text:
            raise ValueError("Corrective full rerun input must not read a restart")
        if planned_particles != int(case["planned_fine_particles"]):
            raise ValueError("Planned fine count differs from the frozen input")
        if target_step != int(case["target_step"]):
            raise ValueError("Target step differs from the frozen input")

        records.append(
            {
                "run_id": case["run_id"],
                "source_case_dir": str(source),
                "destination_case_dir": str(destination),
                "destination_exists": destination.exists(),
                "input_sha256": actual_input_sha,
                "metadata_sha256": actual_metadata_sha,
                "bed_sha256": actual_bed_sha,
                "planned_fine_particles": planned_particles,
                "target_step": target_step,
                "mpi_ranks": 3,
            }
        )
    return {
        "schema_version": 1,
        "status": "verified_read_only",
        "plan_path": str(plan_path),
        "authorization_status": plan.get("authorization_status"),
        "solver_launch_available": False,
        "case_count": len(records),
        "cases": records,
    }


def materialize(plan_path: Path, verification: dict[str, Any]) -> dict[str, Any]:
    """Copy verified inputs into new empty directories without launching them."""
    plan = json.loads(plan_path.resolve().read_text(encoding="utf-8"))
    if plan.get("authorization_status") != "explicitly_authorized":
        raise PermissionError(
            "Materialization requires authorization_status=explicitly_authorized"
        )
    created: list[Path] = []
    try:
        for case, record in zip(plan["cases"], verification["cases"], strict=True):
            source = Path(record["source_case_dir"])
            destination = Path(record["destination_case_dir"])
            if destination.exists():
                raise FileExistsError(destination)
            destination.mkdir(parents=True, exist_ok=False)
            created.append(destination)
            shutil.copy2(
                source / "in.debris_injection",
                destination / "in.debris_injection",
            )
            shutil.copy2(source / "debris.yaml", destination / "debris.yaml")
            provenance = {
                "schema_version": 1,
                "status": "materialized_not_launched",
                "run_id": case["run_id"],
                "source_case_dir": str(source),
                "input_sha256": record["input_sha256"],
                "metadata_sha256": record["metadata_sha256"],
                "bed_sha256": record["bed_sha256"],
                "planned_fine_particles": record["planned_fine_particles"],
                "target_step": record["target_step"],
                "mpi_ranks": record["mpi_ranks"],
                "solver_launched": False,
            }
            (destination / "CORRECTIVE_RERUN_PROVENANCE.json").write_text(
                json.dumps(provenance, indent=2) + "\n",
                encoding="utf-8",
            )
            if sha256(destination / "in.debris_injection") != record["input_sha256"]:
                raise ValueError("Copied corrective input SHA-256 mismatch")
            if sha256(destination / "debris.yaml") != record["metadata_sha256"]:
                raise ValueError("Copied corrective metadata SHA-256 mismatch")
    except Exception:
        for destination in reversed(created):
            shutil.rmtree(destination)
        raise
    result = dict(verification)
    result["status"] = "materialized_not_launched"
    result["solver_launch_available"] = False
    return result


def parse_args() -> argparse.Namespace:
    """Parse the frozen plan and explicit copy-only option."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument(
        "--materialize",
        action="store_true",
        help="Copy verified inputs only; never launches a solver.",
    )
    parser.add_argument("--out", help="Optional verification result JSON.")
    return parser.parse_args()


def main() -> int:
    """Verify by default and copy only after explicit plan authorization."""
    args = parse_args()
    plan_path = Path(args.plan)
    result = verify_plan(plan_path)
    if args.materialize:
        result = materialize(plan_path, result)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
