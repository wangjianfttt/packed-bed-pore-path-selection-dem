#!/usr/bin/env python3
"""Inventory reconstructive DEM inputs, saved trajectories and terminal states."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


RUN_PATTERN = re.compile(r"^\s*run\s+(\d+)\s*(?:#.*)?$", re.MULTILINE)
STEP_PATTERN = re.compile(r"_(\d+)\.dump$")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file using bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path) -> list[dict[str, str]]:
    """Read case records from one CSV manifest."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"run_id", "case_dir"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest lacks run_id/case_dir rows: {path}")
    return rows


def validate_promoted_case_lineage(
    root: Path,
    source_case: Path,
    resolved_case: Path,
    run_id: str,
    record_text: str,
) -> dict[str, object]:
    """Accept a cloud-promoted case only through its complete handoff record."""
    record_path = Path(record_text)
    if not record_path.is_absolute():
        record_path = root / record_path
    record_path = record_path.resolve()
    if not record_path.is_file() or not source_case.is_symlink():
        raise ValueError(f"Verified promoted-case lineage is missing for {run_id}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    promoted = Path(str(record.get("promoted_case", ""))).resolve()
    backup = Path(str(record.get("preserved_workstation_branch", ""))).resolve()
    gate = promoted / "formal_case_gate.json"
    provenance = promoted / "CLOUD_CONTINUATION_PROVENANCE.json"
    valid = bool(
        record.get("status") == "complete"
        and int(record.get("easycloud_job_id", 0)) > 0
        and record.get("original_workstation_branch_deleted") is False
        and promoted.name == run_id
        and promoted.is_dir()
        and resolved_case == promoted
        and source_case.resolve() == promoted
        and backup.is_dir()
        and gate.is_file()
        and provenance.is_file()
        and record.get("formal_case_gate_sha256") == sha256(gate)
        and record.get("cloud_continuation_provenance_sha256")
        == sha256(provenance)
    )
    if not valid:
        raise ValueError(f"Promoted-case lineage record is invalid for {run_id}")
    return {
        "path": str(record_path),
        "sha256": sha256(record_path),
        "easycloud_job_id": int(record["easycloud_job_id"]),
        "promoted_case": str(promoted),
        "preserved_workstation_branch": str(backup),
        "formal_case_gate_sha256": str(record["formal_case_gate_sha256"]),
        "cloud_continuation_provenance_sha256": str(
            record["cloud_continuation_provenance_sha256"]
        ),
    }


def initial_bed_identity(
    root: Path,
    row: dict[str, str],
    bed_by_seed: dict[str, dict[str, str]] | None = None,
) -> tuple[Path, str]:
    """Resolve and verify the exact packed-bed state used to start one case."""
    run_id = str(row.get("run_id", ""))
    path_text = str(row.get("bed_data_path", "")).strip()
    expected_sha = str(row.get("bed_data_sha256", "")).strip()
    seed = str(row.get("bed_seed", "")).strip()
    planned = (bed_by_seed or {}).get(seed)
    if planned is not None:
        planned_path = str(planned["path"]).strip()
        planned_sha = str(planned["sha256"]).strip()
        if path_text and expected_sha:
            row_path = Path(path_text)
            plan_path = Path(planned_path)
            if not row_path.is_absolute():
                row_path = root / row_path
            if not plan_path.is_absolute():
                plan_path = root / plan_path
            if row_path.resolve() != plan_path.resolve() or expected_sha != planned_sha:
                raise ValueError(
                    f"Manifest and plan initial beds differ for {run_id}"
                )
        else:
            path_text = planned_path
            expected_sha = planned_sha
    if not path_text or not SHA256_PATTERN.fullmatch(expected_sha):
        raise ValueError(f"Missing initial bed path/SHA-256 for {run_id}")
    bed_path = Path(path_text)
    if not bed_path.is_absolute():
        bed_path = root / bed_path
    bed_path = bed_path.resolve()
    if not bed_path.is_file() or bed_path.stat().st_size <= 0:
        raise ValueError(f"Missing initial bed state for {run_id}: {bed_path}")
    observed_sha = sha256(bed_path)
    if observed_sha != expected_sha:
        raise ValueError(
            f"Initial bed SHA-256 differs for {run_id}: "
            f"{observed_sha} != {expected_sha}"
        )
    return bed_path, observed_sha


def planned_cases(root: Path, plan_path: Path) -> tuple[list[dict[str, str]], dict[str, object]]:
    """Select the exact standard DEM cases declared by one frozen inventory plan."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        raise ValueError(f"Unsupported terminal raw-inventory plan: {plan_path}")
    groups = plan.get("standard_case_groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"Raw-inventory plan has no standard case groups: {plan_path}")

    selected: list[dict[str, str]] = []
    group_records: list[dict[str, object]] = []
    selected_run_ids: set[str] = set()
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError(f"Malformed raw-inventory group: {plan_path}")
        name = str(group.get("name", "")).strip()
        if not name:
            raise ValueError(f"Raw-inventory group lacks a name: {plan_path}")
        manifest = (root / str(group.get("manifest", ""))).resolve()
        rows = read_manifest(manifest)
        eligible = [
            row
            for row in rows
            if not row.get("status")
            or row["status"] in {"materialized", "complete", "completed"}
        ]
        requested = group.get("run_ids")
        if requested is not None:
            if not isinstance(requested, list) or not requested:
                raise ValueError(f"Invalid run_ids selection for {name}")
            requested_ids = [str(value) for value in requested]
            if len(requested_ids) != len(set(requested_ids)):
                raise ValueError(f"Duplicate selected run_id within {name}")
            by_id = {row["run_id"]: row for row in eligible}
            missing = sorted(set(requested_ids) - set(by_id))
            if missing:
                raise ValueError(f"Planned run_ids absent from {name}: {missing}")
            group_rows = [by_id[run_id] for run_id in requested_ids]
        else:
            group_rows = eligible
        required_fragments = group.get("required_resolved_case_dir_fragments", {})
        if not isinstance(required_fragments, dict):
            raise ValueError(f"Invalid resolved case-directory requirements for {name}")
        unknown_fragment_ids = sorted(set(required_fragments) - {row["run_id"] for row in group_rows})
        if unknown_fragment_ids:
            raise ValueError(
                f"Resolved case-directory requirements select absent run_ids in "
                f"{name}: {unknown_fragment_ids}"
            )
        lineage_records = group.get("resolved_case_lineage_records", {})
        if not isinstance(lineage_records, dict):
            raise ValueError(f"Invalid resolved case-lineage records for {name}")
        unknown_lineage_ids = sorted(
            set(lineage_records) - {row["run_id"] for row in group_rows}
        )
        if unknown_lineage_ids:
            raise ValueError(
                f"Resolved case-lineage records select absent run_ids in "
                f"{name}: {unknown_lineage_ids}"
            )
        for row in group_rows:
            fragment = required_fragments.get(row["run_id"])
            if fragment is None:
                continue
            fragment = str(fragment).strip()
            if not fragment:
                raise ValueError(
                    f"Empty resolved case-directory requirement for {row['run_id']}"
                )
            case_dir = Path(row["case_dir"])
            if not case_dir.is_absolute():
                case_dir = root / case_dir
            resolved_case_dir = case_dir.resolve()
            if fragment not in resolved_case_dir.as_posix():
                lineage_record = lineage_records.get(row["run_id"])
                if lineage_record is None:
                    raise ValueError(
                        f"Resolved case directory for {row['run_id']} does not contain "
                        f"the required fragment {fragment!r}: {resolved_case_dir}"
                    )
                row["_case_lineage"] = validate_promoted_case_lineage(
                    root,
                    case_dir,
                    resolved_case_dir,
                    row["run_id"],
                    str(lineage_record),
                )
        expected = int(group.get("expected_case_count", -1))
        if expected <= 0 or len(group_rows) != expected:
            raise ValueError(
                f"Raw-inventory group count mismatch for {name}: "
                f"{len(group_rows)} != {expected}"
            )
        overlap = sorted({row["run_id"] for row in group_rows} & selected_run_ids)
        if overlap:
            raise ValueError(f"Duplicate run_id across raw-inventory groups: {overlap}")
        selected_run_ids.update(row["run_id"] for row in group_rows)
        for row in group_rows:
            selected.append(
                {
                    **row,
                    "_evidence_group": name,
                    "_manifest": str(manifest),
                }
            )
        group_records.append(
            {
                "name": name,
                "manifest": str(manifest),
                "manifest_sha256": sha256(manifest),
                "case_count": len(group_rows),
                "run_ids": [row["run_id"] for row in group_rows],
            }
        )

    expected_total = int(plan.get("expected_standard_case_count", -1))
    if expected_total <= 0 or len(selected) != expected_total:
        raise ValueError(
            f"Raw-inventory total case count mismatch: {len(selected)} != {expected_total}"
        )
    require_initial_bed = plan.get("require_initial_bed_identity") is True
    bed_by_seed: dict[str, dict[str, str]] = {}
    declared_beds = plan.get("initial_beds", [])
    if not isinstance(declared_beds, list):
        raise ValueError("Raw-inventory initial_beds must be a list")
    for bed in declared_beds:
        if not isinstance(bed, dict):
            raise ValueError("Malformed raw-inventory initial-bed record")
        seed = str(bed.get("bed_seed", "")).strip()
        path = str(bed.get("path", "")).strip()
        digest = str(bed.get("sha256", "")).strip()
        if not seed or not path or not SHA256_PATTERN.fullmatch(digest):
            raise ValueError("Invalid raw-inventory initial-bed plan record")
        if seed in bed_by_seed:
            raise ValueError(f"Duplicate initial-bed seed in plan: {seed}")
        bed_by_seed[seed] = {"path": path, "sha256": digest}
    initial_bed_records: dict[tuple[str, str], dict[str, object]] = {}
    if require_initial_bed:
        for row in selected:
            bed_path, bed_sha = initial_bed_identity(root, row, bed_by_seed)
            row["bed_data_path"] = str(bed_path)
            row["bed_data_sha256"] = bed_sha
            key = (str(bed_path), bed_sha)
            record = initial_bed_records.setdefault(
                key,
                {
                    "path": str(bed_path),
                    "sha256": bed_sha,
                    "run_ids": [],
                },
            )
            record["run_ids"].append(row["run_id"])
        expected_beds = int(plan.get("expected_unique_initial_bed_count", -1))
        if expected_beds <= 0 or len(initial_bed_records) != expected_beds:
            raise ValueError(
                "Raw-inventory unique initial-bed count mismatch: "
                f"{len(initial_bed_records)} != {expected_beds}"
            )
    metadata = {
        "plan": str(plan_path.resolve()),
        "plan_sha256": sha256(plan_path),
        "expected_standard_case_count": expected_total,
        "standard_case_groups": group_records,
        "initial_bed_identity_required": require_initial_bed,
        "unique_initial_bed_count": len(initial_bed_records),
        "initial_beds": list(initial_bed_records.values()),
    }
    return selected, metadata


def target_step(input_path: Path) -> int:
    """Return the unique production run length declared by a LIGGGHTS input."""
    matches = [int(value) for value in RUN_PATTERN.findall(input_path.read_text(encoding="utf-8"))]
    if len(matches) != 1 or matches[0] <= 0:
        raise ValueError(f"Expected one positive run command: {input_path}")
    return matches[0]


def dump_step(path: Path) -> int | None:
    """Return a dump's terminal step, or None for a non-step filename."""
    match = STEP_PATTERN.search(path.name)
    return int(match.group(1)) if match else None


def case_files(case_dir: Path, run_id: str, target: int) -> list[Path]:
    """Return defining inputs, every paired saved frame and terminal restart."""
    all_pattern = re.compile(re.escape(run_id) + r"_all_(\d+)\.dump$")
    type2_pattern = re.compile(re.escape(run_id) + r"_type2_(\d+)\.dump$")
    all_dumps = {
        int(match.group(1)): path
        for path in sorted(case_dir.glob(f"{run_id}_all_*.dump"))
        if path.is_file()
        and path.stat().st_size > 0
        and (match := all_pattern.match(path.name))
        and int(match.group(1)) <= target
    }
    type2_dumps = {
        int(match.group(1)): path
        for path in sorted(case_dir.glob(f"{run_id}_type2_*.dump"))
        if path.is_file()
        and path.stat().st_size > 0
        and (match := type2_pattern.match(path.name))
        and int(match.group(1)) <= target
    }
    if set(all_dumps) != set(type2_dumps):
        raise ValueError(
            f"Unpaired all/type2 saved frames for {run_id}: "
            f"all_only={sorted(set(all_dumps) - set(type2_dumps))}, "
            f"type2_only={sorted(set(type2_dumps) - set(all_dumps))}"
        )
    if target not in all_dumps:
        raise ValueError(f"Missing all/type2 terminal dumps for {run_id}")
    trajectory_files = [
        path
        for step in sorted(all_dumps)
        for path in (all_dumps[step], type2_dumps[step])
    ]
    defining_files = [
        path
        for path in sorted(case_dir.iterdir())
        if path.is_file()
        and path.stat().st_size > 0
        and (
            path.name == f"{run_id}.restart"
            or path.name.startswith("in.")
            or path.suffix.lower() in {".yaml", ".yml", ".json"}
        )
    ]
    files = defining_files + trajectory_files
    if not any(path.name == "in.debris_injection" for path in defining_files):
        raise ValueError(f"Missing in.debris_injection: {case_dir}")
    if not any(path.name == f"{run_id}.restart" for path in defining_files):
        raise ValueError(f"Missing terminal restart for {run_id}")
    required_terminal_dumps = {
        f"{run_id}_all_{target}.dump",
        f"{run_id}_type2_{target}.dump",
    }
    available_names = {path.name for path in files}
    missing_terminal_dumps = sorted(required_terminal_dumps - available_names)
    if missing_terminal_dumps:
        raise ValueError(
            f"Missing all/type2 terminal dumps for {run_id}: "
            f"{missing_terminal_dumps}"
        )
    return files


def file_role(path: Path, run_id: str, target: int) -> str:
    """Classify one inventoried file by its legacy reproducibility role."""
    if path.suffix.lower() == ".dump":
        step = dump_step(path)
        if step == target:
            return "terminal_dump"
        if f"{run_id}_all_" in path.name:
            return "whole_system_trajectory_dump"
        if f"{run_id}_type2_" in path.name:
            return "fine_particle_trajectory_dump"
        raise ValueError(f"Unclassified trajectory dump for {run_id}: {path}")
    if path.name == f"{run_id}.restart":
        return "terminal_restart"
    if path.name.startswith("in."):
        return "solver_input"
    return "case_configuration"


def trajectory_content_scope(path: Path, run_id: str) -> str | None:
    """Describe dump contents independently of the historical filename label."""
    if path.suffix.lower() != ".dump":
        return None
    if f"{run_id}_all_" in path.name:
        return "whole_system_all_particle_types"
    if f"{run_id}_type2_" in path.name:
        return "whole_system_all_particle_types_type2_named_companion"
    raise ValueError(f"Unclassified trajectory dump for {run_id}: {path}")


def build_inventory_from_rows(
    root: Path,
    rows: list[dict[str, str]],
    *,
    plan_metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build a hash inventory from selected rows and reject incomplete cases."""
    records: list[dict[str, object]] = []
    run_ids: set[str] = set()
    manifest_records: list[dict[str, object]] = []
    for row in rows:
        if row.get("status") and row["status"] not in {"materialized", "complete", "completed"}:
            continue
        run_id = row["run_id"]
        if run_id in run_ids:
            raise ValueError(f"Duplicate run_id across manifests: {run_id}")
        run_ids.add(run_id)
        case_dir = Path(row["case_dir"])
        if not case_dir.is_absolute():
            case_dir = root / case_dir
        case_dir = case_dir.resolve()
        input_path = case_dir / "in.debris_injection"
        target = target_step(input_path)
        files = case_files(case_dir, run_id, target)
        trajectory_files = [path for path in files if path.suffix.lower() == ".dump"]
        trajectory_steps = sorted({dump_step(path) for path in trajectory_files})
        if (
            not trajectory_steps
            or trajectory_steps[-1] != target
            or len(trajectory_files) != 2 * len(trajectory_steps)
        ):
            raise ValueError(f"Incomplete paired trajectory for {run_id}")
        trajectory_bytes = sum(path.stat().st_size for path in trajectory_files)
        bed_path: Path | None = None
        bed_sha = ""
        if plan_metadata is not None and plan_metadata.get("initial_bed_identity_required") is True:
            bed_path, bed_sha = initial_bed_identity(root, row)
        latest = max((dump_step(path) or 0 for path in files), default=0)
        if latest < target:
            raise ValueError(f"Terminal dump absent for {run_id}: {latest} < {target}")
        manifest_records.append(
            {
                "evidence_group": row.get("_evidence_group", "unspecified"),
                "manifest": row.get("_manifest", ""),
                "run_id": run_id,
                "case_dir": str(case_dir),
                "target_step": target,
                "latest_dump_step": latest,
                "first_saved_step": trajectory_steps[0],
                "last_saved_step": trajectory_steps[-1],
                "saved_frame_pair_count": len(trajectory_steps),
                "trajectory_dump_file_count": len(trajectory_files),
                "trajectory_dump_bytes": trajectory_bytes,
                "initial_bed_state_path": str(bed_path) if bed_path else "",
                "initial_bed_state_sha256": bed_sha,
                "file_count": len(files) + (1 if bed_path else 0),
                "case_lineage": row.get("_case_lineage"),
            }
        )
        for path in files:
            record = {
                "evidence_group": row.get("_evidence_group", "unspecified"),
                "run_id": run_id,
                "path": str(path),
                "role": file_role(path, run_id, target),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            content_scope = trajectory_content_scope(path, run_id)
            if content_scope is not None:
                record["content_scope"] = content_scope
                record["type2_selection"] = "filter_rows_where_type_equals_2"
            records.append(record)
        if bed_path is not None:
            records.append(
                {
                    "evidence_group": row.get("_evidence_group", "unspecified"),
                    "run_id": run_id,
                    "path": str(bed_path),
                    "role": "initial_bed_state",
                    "size_bytes": bed_path.stat().st_size,
                    "sha256": bed_sha,
                }
            )
        lineage = row.get("_case_lineage")
        if isinstance(lineage, dict):
            lineage_path = Path(str(lineage["path"]))
            records.append(
                {
                    "evidence_group": row.get("_evidence_group", "unspecified"),
                    "run_id": run_id,
                    "path": str(lineage_path),
                    "role": "case_lineage_record",
                    "size_bytes": lineage_path.stat().st_size,
                    "sha256": str(lineage["sha256"]),
                }
            )
            manifest_records[-1]["file_count"] += 1
    if not records:
        raise ValueError("No terminal DEM files were selected")
    result = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": (
            "Raw DEM files remain at the solver/repository location; this inventory "
            "records every paired whole-system/all-named and whole-system/type2-named "
            "companion frame, terminal restart, defining input and initial bed needed "
            "for reanalysis. Type-2 particles are selected from the type column."
        ),
        "trajectory_naming_note": (
            "Both historical all-named and type2-named production dumps contain all "
            "particle types because both were written from the LIGGGHTS all group; "
            "the type2-named companion is not a type-2-only file."
        ),
        "case_count": len(manifest_records),
        "file_count": len(records),
        "total_size_bytes": sum(int(record["size_bytes"]) for record in records),
        "role_counts": {
            role: sum(record["role"] == role for record in records)
            for role in sorted({str(record["role"]) for record in records})
        },
        "cases": manifest_records,
        "files": records,
    }
    if plan_metadata is not None:
        result["selection_plan"] = plan_metadata
    return result


def build_inventory(root: Path, manifests: list[Path]) -> dict[str, object]:
    """Build a hash inventory from legacy manifest arguments."""
    rows: list[dict[str, str]] = []
    for manifest in manifests:
        for row in read_manifest(manifest):
            rows.append(
                {
                    **row,
                    "_evidence_group": manifest.stem,
                    "_manifest": str(manifest.resolve()),
                }
            )
    return build_inventory_from_rows(root, rows)


def build_inventory_from_plan(
    root: Path, plan_path: Path
) -> dict[str, object]:
    """Build the terminal inventory for the exact frozen Paper 1 case plan."""
    rows, metadata = planned_cases(root, plan_path)
    return build_inventory_from_rows(root, rows, plan_metadata=metadata)


def plan_summary(root: Path, plan_path: Path) -> dict[str, object]:
    """Validate case selection without reading active dump/restart contents."""
    rows, metadata = planned_cases(root, plan_path)
    return {
        "status": "selection_plan_valid",
        "case_count": len(rows),
        "unique_run_id_count": len({row["run_id"] for row in rows}),
        "group_count": len(metadata["standard_case_groups"]),
        "groups": [
            {
                "name": group["name"],
                "case_count": group["case_count"],
                "manifest_sha256": group["manifest_sha256"],
            }
            for group in metadata["standard_case_groups"]
        ],
        "selection_plan": metadata,
    }


def main() -> int:
    """Write one terminal-only raw-data identity inventory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--manifest", type=Path, action="append")
    selection.add_argument("--plan", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--check-plan-only",
        action="store_true",
        help="validate the frozen selection without hashing active case files",
    )
    args = parser.parse_args()
    if args.check_plan_only:
        if args.plan is None:
            parser.error("--check-plan-only requires --plan")
        if args.out is not None:
            parser.error("--out is not used with --check-plan-only")
        print(
            json.dumps(
                plan_summary(args.root.resolve(), args.plan.resolve()),
                indent=2,
            )
        )
        return 0
    if args.out is None:
        parser.error("--out is required unless --check-plan-only is used")
    if args.plan is not None:
        inventory = build_inventory_from_plan(
            args.root.resolve(), args.plan.resolve()
        )
    else:
        inventory = build_inventory(args.root.resolve(), args.manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: inventory[key] for key in ("case_count", "file_count")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
