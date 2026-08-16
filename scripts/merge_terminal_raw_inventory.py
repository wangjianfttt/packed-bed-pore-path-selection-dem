#!/usr/bin/env python3
"""Merge the 58-case trajectory inventory with the retained Kikuchi run."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


BENCHMARK_RUN_ID = "kikuchi2015_disp_b401_n6000_e0p5_cv1p0_dynamicbed"
ARCHIVE_REQUIRED = {
    "KIKUCHI_ROLLING_STAGE1_COMPLETE.json": "completion_record",
    f"{BENCHMARK_RUN_ID}_fine_stage1.dump": "terminal_dump",
    f"{BENCHMARK_RUN_ID}_stage1.restart": "terminal_restart",
}
PRODUCTION_REQUIRED = {
    "selected_dynamic_stage1.liggghts": "solver_input",
    "selected_dynamic_in.dispersion": "source_solver_input",
    "selected_bed_in.generate_bed": "bed_generation_input",
    "kikuchi2015_bed_b401.data": "initial_bed_state",
}


def sha256(path: Path) -> str:
    """Return one file's SHA-256 digest using bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_archive_files(manifest_path: Path, archive_dir: Path) -> dict[str, Path]:
    """Verify every portable archive file against its preserved manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Kikuchi portable archive manifest has no files")
    verified: dict[str, Path] = {}
    for row in rows:
        name = Path(str(row.get("archived", ""))).name
        path = archive_dir / name
        if not path.is_file():
            raise ValueError(f"Missing portable Kikuchi archive file: {path}")
        expected_size = int(row.get("size_bytes", -1))
        expected_sha = str(row.get("sha256", ""))
        if path.stat().st_size != expected_size or sha256(path) != expected_sha:
            raise ValueError(f"Changed portable Kikuchi archive file: {path}")
        if name in verified:
            raise ValueError(f"Duplicate portable Kikuchi archive basename: {name}")
        verified[name] = path
    missing = sorted(set(ARCHIVE_REQUIRED) - set(verified))
    if missing:
        raise ValueError(f"Portable Kikuchi archive lacks terminal files: {missing}")
    return verified


def benchmark_records(
    archive_manifest: Path,
    archive_dir: Path,
    production_dir: Path,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Build the retained benchmark case and file records."""
    archive = verified_archive_files(archive_manifest, archive_dir)
    completion = json.loads(
        archive["KIKUCHI_ROLLING_STAGE1_COMPLETE.json"].read_text(encoding="utf-8")
    )
    if (
        completion.get("status") != "complete"
        or completion.get("final_dump_sha256")
        != sha256(archive[f"{BENCHMARK_RUN_ID}_fine_stage1.dump"])
        or completion.get("final_restart_sha256")
        != sha256(archive[f"{BENCHMARK_RUN_ID}_stage1.restart"])
    ):
        raise ValueError("Portable Kikuchi completion record does not bind terminal state")

    selected: list[tuple[Path, str, str]] = [
        (archive[name], role, "portable_local_archive")
        for name, role in ARCHIVE_REQUIRED.items()
    ]
    for name, role in PRODUCTION_REQUIRED.items():
        path = production_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing corrected Kikuchi defining input: {path}")
        selected.append((path, role, "production_evidence"))

    stage_input = production_dir / "selected_dynamic_stage1.liggghts"
    bed_state = production_dir / "kikuchi2015_bed_b401.data"
    if (
        sha256(stage_input) != completion.get("stage_input_sha256")
        or sha256(bed_state) != completion.get("bed_data_sha256")
    ):
        raise ValueError("Corrected Kikuchi defining inputs differ from completion record")

    files = [
        {
            "evidence_group": "corrected_kikuchi_bounded_profile",
            "run_id": BENCHMARK_RUN_ID,
            "path": str(path.resolve()),
            "role": role,
            "storage_scope": storage_scope,
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path, role, storage_scope in selected
    ]
    case = {
        "evidence_group": "corrected_kikuchi_bounded_profile",
        "run_id": BENCHMARK_RUN_ID,
        "case_dir": "portable archive plus corrected production inputs",
        "target_step": 80_000_000,
        "terminal_time_s": 0.8,
        "file_count": len(files),
        "interpretation": "stable_bounded_disagreement_without_parameter_tuning",
    }
    return case, files


def merge_inventory(
    remote_inventory: Path,
    archive_manifest: Path,
    archive_dir: Path,
    production_dir: Path,
) -> dict[str, object]:
    """Return one 59-case identity list without copying large raw files."""
    remote = json.loads(remote_inventory.read_text(encoding="utf-8"))
    cases = list(remote.get("cases", []))
    files = list(remote.get("files", []))
    if (
        remote.get("schema_version") != 2
        or int(remote.get("case_count", -1)) != 58
        or len(cases) != 58
        or len({row.get("run_id") for row in cases}) != 58
    ):
        raise ValueError("Remote trajectory inventory is not the frozen 58-case matrix")
    if any(row.get("run_id") == BENCHMARK_RUN_ID for row in cases):
        raise ValueError("Corrected Kikuchi run is duplicated in remote inventory")

    benchmark_case, benchmark_files = benchmark_records(
        archive_manifest, archive_dir, production_dir
    )
    cases.append(benchmark_case)
    files.extend(benchmark_files)
    role_counts = {
        role: sum(row.get("role") == role for row in files)
        for role in sorted({str(row.get("role", "")) for row in files})
    }
    return {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": (
            "Large paired DEM trajectory frames and terminal states remain at their "
            "verified solver or portable archive locations; this inventory records "
            "identity and does not copy them."
        ),
        "standard_case_count": 58,
        "external_benchmark_case_count": 1,
        "case_count": 59,
        "file_count": len(files),
        "total_size_bytes": sum(int(row["size_bytes"]) for row in files),
        "role_counts": role_counts,
        "source_remote_inventory": str(remote_inventory.resolve()),
        "source_remote_inventory_sha256": sha256(remote_inventory),
        "source_archive_manifest": str(archive_manifest.resolve()),
        "source_archive_manifest_sha256": sha256(archive_manifest),
        "selection_plan": remote.get("selection_plan"),
        "cases": cases,
        "files": files,
    }


def main() -> int:
    """Validate, merge and write the final raw-data identity inventory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-inventory", type=Path, required=True)
    parser.add_argument("--archive-manifest", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--benchmark-production-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = merge_inventory(
        args.remote_inventory.resolve(),
        args.archive_manifest.resolve(),
        args.archive_dir.resolve(),
        args.benchmark_production_dir.resolve(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "case_count": result["case_count"],
                "standard_case_count": result["standard_case_count"],
                "external_benchmark_case_count": result["external_benchmark_case_count"],
                "file_count": result["file_count"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
