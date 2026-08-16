#!/usr/bin/env python3
"""Build one deterministic tar.zst archive per standard DEM case."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path


SAFE_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
ARCHIVE_MANIFEST_NAME = "RAW_ARCHIVE_MANIFEST.json"
TYPE2_SELECTION = "filter_rows_where_type_equals_2"
ALL_CONTENT_SCOPE = "whole_system_all_particle_types"
TYPE2_CONTENT_SCOPE = "whole_system_all_particle_types_type2_named_companion"
TRAJECTORY_NAMING_NOTE = (
    "Both historical all-named and type2-named production dumps contain all "
    "particle types; the type2-named companion is not a type-2-only file."
)


def sha256(path: Path) -> str:
    """Return one file's SHA-256 digest using bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scrub_tarinfo(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """Remove machine-specific ownership and time metadata."""
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    info.mode = 0o644
    return info


def load_inventory(
    path: Path, expected_case_count: int, selected_run_ids: set[str] | None = None
) -> tuple[dict[str, object], list[tuple[dict[str, object], list[dict[str, object]]]]]:
    """Validate a 58-case trajectory inventory and group files by case."""
    inventory = json.loads(path.read_text(encoding="utf-8"))
    cases = inventory.get("cases")
    files = inventory.get("files")
    if (
        inventory.get("schema_version") != 2
        or not isinstance(cases, list)
        or not isinstance(files, list)
        or int(inventory.get("case_count", -1)) != len(cases)
        or len(cases) != expected_case_count
    ):
        raise ValueError("Raw trajectory inventory is not the expected case matrix")
    run_ids = [str(case.get("run_id", "")) for case in cases]
    if len(run_ids) != len(set(run_ids)) or any(
        not SAFE_RUN_ID.fullmatch(run_id) for run_id in run_ids
    ):
        raise ValueError("Raw trajectory inventory has unsafe or duplicate run IDs")
    requested = selected_run_ids or set(run_ids)
    missing_requested = sorted(requested - set(run_ids))
    if missing_requested:
        raise ValueError(f"Requested run IDs are absent: {missing_requested}")

    grouped: dict[str, list[dict[str, object]]] = {run_id: [] for run_id in run_ids}
    if "not a type-2-only file" not in str(inventory.get("trajectory_naming_note", "")):
        raise ValueError("Raw trajectory inventory does not define type2-named dump contents")
    for record in files:
        if not isinstance(record, dict):
            raise ValueError("Raw trajectory inventory has a malformed file record")
        run_id = str(record.get("run_id", ""))
        if run_id not in grouped:
            raise ValueError(f"Raw file selects an unknown run ID: {run_id}")
        name = Path(str(record.get("path", ""))).name
        if name.endswith(".dump"):
            expected_scope = (
                TYPE2_CONTENT_SCOPE if "_type2_" in name else ALL_CONTENT_SCOPE
            )
            if (
                str(record.get("content_scope", "")) != expected_scope
                or str(record.get("type2_selection", "")) != TYPE2_SELECTION
            ):
                raise ValueError(
                    f"Raw trajectory content scope is missing or wrong: {name}"
                )
        grouped[run_id].append(record)

    selected: list[tuple[dict[str, object], list[dict[str, object]]]] = []
    for case in cases:
        run_id = str(case["run_id"])
        records = grouped[run_id]
        if int(case.get("file_count", -1)) != len(records) or not records:
            raise ValueError(f"Raw case file count differs for {run_id}")
        names = [Path(str(record.get("path", ""))).name for record in records]
        if any(not name or name in {".", ".."} for name in names):
            raise ValueError(f"Raw case has an unsafe member name: {run_id}")
        if len(names) != len(set(names)):
            raise ValueError(f"Raw case has duplicate member basenames: {run_id}")
        if run_id in requested:
            selected.append((case, records))
    if not selected:
        raise ValueError("No raw trajectory cases were selected")
    return inventory, selected


def verified_sources(records: list[dict[str, object]]) -> list[tuple[dict[str, object], Path]]:
    """Resolve each source and require its recorded size and digest."""
    verified: list[tuple[dict[str, object], Path]] = []
    for record in records:
        source = Path(str(record.get("path", ""))).resolve()
        expected_size = int(record.get("size_bytes", -1))
        expected_sha = str(record.get("sha256", ""))
        if not source.is_file() or source.stat().st_size != expected_size:
            raise ValueError(f"Raw source is missing or changed in size: {source}")
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha) or sha256(source) != expected_sha:
            raise ValueError(f"Raw source digest differs: {source}")
        verified.append((record, source))
    return verified


def archive_metadata(
    inventory_sha: str,
    case: dict[str, object],
    verified: list[tuple[dict[str, object], Path]],
) -> tuple[bytes, list[str]]:
    """Return a portable in-archive manifest and exact member order."""
    run_id = str(case["run_id"])
    rows = []
    member_names = []
    for record, source in sorted(verified, key=lambda item: item[1].name):
        member = f"{run_id}/{source.name}"
        member_names.append(member)
        rows.append(
            {
                "member": member,
                "role": str(record.get("role", "")),
                "size_bytes": int(record["size_bytes"]),
                "sha256": str(record["sha256"]),
                **(
                    {
                        "content_scope": str(record["content_scope"]),
                        "type2_selection": str(record["type2_selection"]),
                    }
                    if source.suffix.lower() == ".dump"
                    else {}
                ),
            }
        )
    manifest_member = f"{run_id}/{ARCHIVE_MANIFEST_NAME}"
    payload = {
        "schema_version": 1,
        "run_id": run_id,
        "source_inventory_sha256": inventory_sha,
        "trajectory_naming_note": TRAJECTORY_NAMING_NOTE,
        "source_member_count": len(rows),
        "source_total_size_bytes": sum(row["size_bytes"] for row in rows),
        "members": rows,
    }
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return data, member_names + [manifest_member]


def write_archive(
    destination: Path,
    inventory_sha: str,
    case: dict[str, object],
    records: list[dict[str, object]],
    zstd: str,
    compression_level: int,
    zstd_threads: int,
) -> dict[str, object]:
    """Create, test and atomically publish one case archive."""
    run_id = str(case["run_id"])
    verified = verified_sources(records)
    metadata, expected_members = archive_metadata(inventory_sha, case, verified)
    temporary = destination.with_name(destination.name + ".part")
    temporary.unlink(missing_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("wb") as output:
            process = subprocess.Popen(
                [zstd, "-q", f"-T{zstd_threads}", f"-{compression_level}", "-c"],
                stdin=subprocess.PIPE,
                stdout=output,
            )
            assert process.stdin is not None
            try:
                with tarfile.open(fileobj=process.stdin, mode="w|", format=tarfile.PAX_FORMAT) as archive:
                    for record, source in sorted(verified, key=lambda item: item[1].name):
                        info = scrub_tarinfo(
                            archive.gettarinfo(str(source), arcname=f"{run_id}/{source.name}")
                        )
                        with source.open("rb") as handle:
                            archive.addfile(info, handle)
                    info = tarfile.TarInfo(f"{run_id}/{ARCHIVE_MANIFEST_NAME}")
                    info.size = len(metadata)
                    archive.addfile(scrub_tarinfo(info), io.BytesIO(metadata))
            finally:
                process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f"zstd failed for {run_id}")
        subprocess.run([zstd, "-q", "-t", str(temporary)], check=True)
        decoder = subprocess.Popen([zstd, "-q", "-dc", str(temporary)], stdout=subprocess.PIPE)
        assert decoder.stdout is not None
        listing = subprocess.run(
            ["tar", "-tf", "-"],
            stdin=decoder.stdout,
            check=True,
            text=True,
            capture_output=True,
        )
        decoder.stdout.close()
        if decoder.wait() != 0:
            raise RuntimeError(f"zstd decode failed for {run_id}")
        observed_members = [line for line in listing.stdout.splitlines() if line]
        if observed_members != expected_members:
            raise ValueError(f"Archive member list differs for {run_id}")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return {
        "run_id": run_id,
        "archive": destination.name,
        "archive_size_bytes": destination.stat().st_size,
        "archive_sha256": sha256(destination),
        "source_member_count": len(verified),
        "source_total_size_bytes": sum(int(record["size_bytes"]) for record, _ in verified),
    }


def build_archives(
    inventory_path: Path,
    output_dir: Path,
    *,
    expected_case_count: int = 58,
    selected_run_ids: set[str] | None = None,
    compression_level: int = 8,
    zstd_threads: int = 4,
) -> dict[str, object]:
    """Build every selected case archive plus repository-level checksums."""
    zstd = shutil.which("zstd")
    if zstd is None:
        raise RuntimeError("zstd is required to build raw trajectory archives")
    inventory_path = inventory_path.resolve()
    inventory, selected = load_inventory(
        inventory_path, expected_case_count, selected_run_ids
    )
    inventory_sha = sha256(inventory_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_rows = []
    for case, records in selected:
        run_id = str(case["run_id"])
        archive_rows.append(
            write_archive(
                output_dir / f"{run_id}.tar.zst",
                inventory_sha,
                case,
                records,
                zstd,
                compression_level,
                zstd_threads,
            )
        )
    manifest = {
        "schema_version": 1,
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_inventory": str(inventory_path),
        "source_inventory_sha256": inventory_sha,
        "source_inventory_case_count": int(inventory["case_count"]),
        "archive_count": len(archive_rows),
        "archive_total_size_bytes": sum(row["archive_size_bytes"] for row in archive_rows),
        "source_total_size_bytes": sum(row["source_total_size_bytes"] for row in archive_rows),
        "repository_file_count_with_lightweight_package": len(archive_rows) + 3,
        "repository_file_limit": 100,
        "archives": archive_rows,
    }
    if manifest["repository_file_count_with_lightweight_package"] > 100:
        raise ValueError("Planned upload exceeds the 100-file repository limit")
    manifest_path = output_dir / "raw_trajectory_archive_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    checksum_path = output_dir / "SHA256SUMS"
    checksum_path.write_text(
        "".join(f"{row['archive_sha256']}  {row['archive']}\n" for row in archive_rows),
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    """Parse arguments and build upload-ready raw trajectory archives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-case-count", type=int, default=58)
    parser.add_argument("--run-id", action="append")
    parser.add_argument("--compression-level", type=int, default=8)
    parser.add_argument("--zstd-threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.compression_level <= 19:
        parser.error("--compression-level must be between 1 and 19")
    if not 1 <= args.zstd_threads <= 32:
        parser.error("--zstd-threads must be between 1 and 32")
    result = build_archives(
        args.inventory,
        args.output_dir,
        expected_case_count=args.expected_case_count,
        selected_run_ids=set(args.run_id) if args.run_id else None,
        compression_level=args.compression_level,
        zstd_threads=args.zstd_threads,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
