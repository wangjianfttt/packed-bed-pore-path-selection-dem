#!/usr/bin/env python3
"""Quarantine stale outputs newer than a selected transport checkpoint."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


def quarantine(
    case_dir: Path,
    run_id: str,
    selection_audit: Path,
    archive_root: Path | None = None,
) -> dict[str, object]:
    """Move post-checkpoint dumps and stale terminal artifacts out of a case."""
    selection = json.loads(selection_audit.read_text(encoding="utf-8"))
    if selection.get("selection_passed") is not True:
        raise ValueError("Checkpoint selection has not passed")
    checkpoint_step = int(selection["checkpoint_step"])
    if checkpoint_step <= 0:
        raise ValueError("checkpoint_step must be positive")
    case_dir = case_dir.resolve()
    archive = (
        archive_root.resolve()
        if archive_root is not None
        else case_dir
        / (
            "pre_resume_outputs_after_step_"
            f"{checkpoint_step}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        )
    )
    dump_pattern = re.compile(
        rf"^{re.escape(run_id)}_(?:all|type2)_(\d+)\.dump$"
    )
    candidates: list[Path] = []
    for path in case_dir.iterdir():
        match = dump_pattern.fullmatch(path.name)
        if match and int(match.group(1)) > checkpoint_step:
            candidates.append(path)
    for name in (f"{run_id}.restart", "formal_case_gate.json"):
        path = case_dir / name
        if path.exists():
            candidates.append(path)
    moved: list[dict[str, object]] = []
    if candidates:
        archive.mkdir(parents=True, exist_ok=False)
        for source in sorted(set(candidates)):
            destination = archive / source.name
            shutil.move(str(source), destination)
            moved.append(
                {
                    "source": str(source),
                    "destination": str(destination),
                    "bytes": destination.stat().st_size,
                }
            )
    return {
        "schema_version": 1,
        "run_id": run_id,
        "checkpoint_step": checkpoint_step,
        "archive": str(archive) if moved else None,
        "moved_count": len(moved),
        "moved": moved,
        "passed": True,
    }


def parse_args() -> argparse.Namespace:
    """Parse case, selected checkpoint audit, and output report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--selection-audit", required=True)
    parser.add_argument("--archive-root")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Quarantine stale outputs and write a machine-readable audit."""
    args = parse_args()
    result = quarantine(
        Path(args.case_dir),
        args.run_id,
        Path(args.selection_audit),
        Path(args.archive_root) if args.archive_root else None,
    )
    out = Path(args.out)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
