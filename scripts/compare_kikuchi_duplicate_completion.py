#!/usr/bin/env python3
"""Compare a completed duplicate Kikuchi run with its archived first result."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


COMPLETION_RECORD_NAME = "KIKUCHI_ROLLING_STAGE1_COMPLETE.json"
ALLOWED_ADDITIONAL_COMPLETION_FIELDS = {"bed_integrity_sha256"}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_completion_records(archived: Path, current: Path) -> dict[str, object]:
    """Compare completion metadata while allowing named added evidence fields."""
    archived_record = json.loads(archived.read_text(encoding="utf-8"))
    current_record = json.loads(current.read_text(encoding="utf-8"))
    if not isinstance(archived_record, dict) or not isinstance(current_record, dict):
        raise ValueError("Kikuchi completion records must be JSON objects")
    changed_common_fields = sorted(
        key
        for key in archived_record.keys() & current_record.keys()
        if archived_record[key] != current_record[key]
    )
    removed_fields = sorted(archived_record.keys() - current_record.keys())
    added_fields = sorted(current_record.keys() - archived_record.keys())
    unexpected_added_fields = sorted(
        set(added_fields) - ALLOWED_ADDITIONAL_COMPLETION_FIELDS
    )
    consistent = not changed_common_fields and not removed_fields and not unexpected_added_fields
    return {
        "semantically_consistent": consistent,
        "changed_common_fields": changed_common_fields,
        "removed_fields": removed_fields,
        "added_fields": added_fields,
        "allowed_additional_fields": sorted(ALLOWED_ADDITIONAL_COMPLETION_FIELDS),
        "unexpected_added_fields": unexpected_added_fields,
    }


def compare(archive_manifest: Path) -> dict[str, object]:
    """Compare archived artifacts with fresh terminal outputs from the rerun."""
    if not archive_manifest.is_file() or archive_manifest.stat().st_size == 0:
        raise FileNotFoundError(archive_manifest)
    archive = json.loads(archive_manifest.read_text(encoding="utf-8"))
    archive_mtime_ns = archive_manifest.stat().st_mtime_ns
    files = archive.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Archive manifest contains no terminal files")
    comparisons: list[dict[str, object]] = []
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("Archive file record is not an object")
        source = Path(str(item.get("source", "")))
        archived = Path(str(item.get("archived", "")))
        stored_hash = str(item.get("sha256", ""))
        if not archived.is_file() or archived.stat().st_size == 0:
            raise FileNotFoundError(archived)
        archived_hash = sha256(archived)
        if archived_hash != stored_hash:
            raise ValueError(f"Archived file hash changed: {archived}")
        source_exists = source.is_file() and source.stat().st_size > 0
        source_mtime_ns = source.stat().st_mtime_ns if source_exists else None
        fresh_after_archive = bool(
            source_exists
            and source_mtime_ns is not None
            and source_mtime_ns > archive_mtime_ns
        )
        current_hash = sha256(source) if source_exists else None
        record: dict[str, object] = {
                "source": str(source),
                "archived": str(archived),
                "archived_sha256": archived_hash,
                "current_sha256": current_hash,
                "source_mtime_ns": source_mtime_ns,
                "fresh_after_archive": fresh_after_archive,
                "identical": bool(
                    source_exists and fresh_after_archive and current_hash == archived_hash
                ),
            }
        if (
            source_exists
            and fresh_after_archive
            and source.name == COMPLETION_RECORD_NAME
            and archived.name == COMPLETION_RECORD_NAME
        ):
            record["completion_record_comparison"] = compare_completion_records(
                archived, source
            )
        comparisons.append(record)
    all_sources_fresh = all(bool(item["fresh_after_archive"]) for item in comparisons)
    identical = all_sources_fresh and all(bool(item["identical"]) for item in comparisons)
    scientific_records = [
        item
        for item in comparisons
        if Path(str(item["source"])).name != COMPLETION_RECORD_NAME
    ]
    scientific_identical = bool(
        scientific_records
        and all_sources_fresh
        and all(bool(item["identical"]) for item in scientific_records)
    )
    completion_records = [
        item
        for item in comparisons
        if Path(str(item["source"])).name == COMPLETION_RECORD_NAME
    ]
    completion_consistent = bool(
        len(completion_records) == 1
        and isinstance(
            completion_records[0].get("completion_record_comparison"), dict
        )
        and completion_records[0]["completion_record_comparison"].get(
            "semantically_consistent"
        )
        is True
    )
    reproduced = bool(
        all_sources_fresh and scientific_identical and completion_consistent
    )
    if not all_sources_fresh:
        status = "duplicate_terminal_sources_stale_or_missing"
    elif identical:
        status = "duplicate_terminal_identical"
    elif reproduced:
        status = "duplicate_scientific_outputs_identical_metadata_extended"
    else:
        status = "duplicate_terminal_differs"
    return {
        "schema_version": 1,
        "status": status,
        "terminal_sources_fresh": all_sources_fresh,
        "terminal_artifacts_identical": identical,
        "scientific_artifacts_identical": scientific_identical,
        "completion_record_semantically_consistent": completion_consistent,
        "duplicate_scientific_result_reproduced": reproduced,
        "compared_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_manifest": str(archive_manifest.resolve()),
        "archive_manifest_sha256": sha256(archive_manifest),
        "file_count": len(comparisons),
        "identical_file_count": sum(bool(item["identical"]) for item in comparisons),
        "files": comparisons,
        "interpretation": (
            "Byte-identical terminal state and analysis establish computational "
            "repeatability for this rerun; they do not establish experimental validity."
            if identical
            else (
                "The rerun has not produced a complete fresh terminal artifact set; old "
                "files must not be interpreted as rerun output."
                if not all_sources_fresh
                else (
                    "The trajectory, restart and analysis artifacts are byte-identical; "
                    "the rerun completion record differs only by an explicitly allowed "
                    "added bed-integrity digest. This establishes computational "
                    "repeatability, not experimental validity."
                    if reproduced
                    else "At least one repeated scientific artifact or required completion "
                    "field differs; the newer trajectory must be investigated before any "
                    "benchmark statement is used."
                )
            )
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse archive-manifest and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-manifest", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Compare terminal artifacts and atomically write the result."""
    args = parse_args()
    result = compare(Path(args.archive_manifest).resolve())
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(out)
    print(json.dumps(result, indent=2))
    if not result["terminal_sources_fresh"]:
        return 2
    return 0 if result["duplicate_scientific_result_reproduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
