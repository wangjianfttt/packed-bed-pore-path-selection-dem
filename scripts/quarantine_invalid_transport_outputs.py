#!/usr/bin/env python3
"""Move invalid transport outputs aside and write a hash audit manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd


OUTPUT_NAMES = {"run_stdout.log", "run_stderr.log", "warnings.liggghts", "log.liggghts"}
OUTPUT_SUFFIXES = {".dump", ".restart", ".log"}


def parse_args() -> argparse.Namespace:
    """Parse project, run manifest, archive label, and exclusions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--archive-label", required=True)
    parser.add_argument("--skip-run-id", action="append", default=[])
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def is_output(path: Path) -> bool:
    """Return whether a top-level case file is generated solver output."""
    return path.is_file() and (
        path.name in OUTPUT_NAMES
        or path.suffix in OUTPUT_SUFFIXES
        or "_type2_" in path.name
        or "_all_" in path.name
    )


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quarantine_case(case_dir: Path, archive_label: str) -> list[dict[str, object]]:
    """Move all recognized top-level outputs into one immutable archive folder."""
    archive = case_dir / archive_label
    candidates = sorted(path for path in case_dir.iterdir() if is_output(path))
    if not candidates:
        return []
    archive.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for source in candidates:
        destination = archive / source.name
        if destination.exists():
            raise FileExistsError(destination)
        size = source.stat().st_size
        digest = sha256(source)
        shutil.move(str(source), str(destination))
        rows.append(
            {
                "case_dir": str(case_dir),
                "original_name": source.name,
                "archive_path": str(destination),
                "bytes": size,
                "sha256": digest,
            }
        )
    return rows


def main() -> int:
    """Quarantine all manifest cases except explicit active-run exclusions."""
    args = parse_args()
    project = Path(args.project_root).resolve()
    manifest = pd.read_csv(Path(args.manifest).resolve())
    skipped = set(args.skip_run_id)
    rows: list[dict[str, object]] = []
    audited_cases = 0
    for record in manifest.to_dict(orient="records"):
        if str(record["run_id"]) in skipped:
            continue
        case_dir = project / str(record["case_dir"])
        if not case_dir.is_dir():
            continue
        audited_cases += 1
        rows.extend(quarantine_case(case_dir, args.archive_label))
    result = {
        "archive_label": args.archive_label,
        "audited_cases": audited_cases,
        "skipped_run_ids": sorted(skipped),
        "moved_file_count": len(rows),
        "moved_bytes": sum(int(row["bytes"]) for row in rows),
        "files": rows,
    }
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in result if key != "files"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
