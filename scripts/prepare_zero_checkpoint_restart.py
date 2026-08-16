#!/usr/bin/env python3
"""Archive an explicitly approved pre-checkpoint transport attempt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


STEP_RE = re.compile(r"(?m)^\s*(\d+)\s+[-+0-9.eE]+")
INSERT_STEP_RE = re.compile(r"\bat step\s+(\d+)\b")
FATAL_RE = re.compile(r"ERROR:|Segmentation fault|MPI_ABORT|\bKilled\b")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def active_solver_in_case(case_dir: Path, proc_root: Path = Path("/proc")) -> bool:
    """Return whether a LIGGGHTS solver currently owns the case directory."""
    if not proc_root.is_dir():
        return False
    target = case_dir.resolve()
    for process in proc_root.glob("[0-9]*"):
        try:
            cwd = Path(os.path.realpath(process / "cwd")).resolve()
            command = (process / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                errors="ignore"
            )
        except (FileNotFoundError, PermissionError, OSError):
            continue
        tokens = command.split()
        is_solver = "-in" in tokens and any(
            Path(token).name.lower().startswith("lmp")
            or "liggghts" in Path(token).name.lower()
            for token in tokens
        )
        if cwd == target and is_solver:
            return True
    return False


def dump_steps(case_dir: Path, run_id: str) -> list[int]:
    """Return all saved all/type2 dump suffixes for one run identifier."""
    pattern = re.compile(rf"^{re.escape(run_id)}_(?:all|type2)_(\d+)\.dump$")
    values = []
    for path in case_dir.iterdir():
        match = pattern.fullmatch(path.name)
        if match:
            values.append(int(match.group(1)))
    return sorted(values)


def latest_logged_step(case_dir: Path) -> int:
    """Return the largest thermo or insertion step in the original stdout."""
    stdout = case_dir / "run_stdout.log"
    if not stdout.is_file():
        return -1
    text = stdout.read_text(encoding="utf-8", errors="ignore")
    values = [int(value) for value in STEP_RE.findall(text)]
    values.extend(int(value) for value in INSERT_STEP_RE.findall(text))
    return max(values, default=-1)


def prepare_restart(
    case_dir: Path,
    run_id: str,
    request_path: Path,
    proc_root: Path = Path("/proc"),
) -> dict[str, object]:
    """Validate and archive one early attempt that has no usable checkpoint."""
    case_dir = case_dir.resolve()
    request_path = request_path.resolve()
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("approved_for_fresh_restart") is not True:
        raise ValueError("fresh restart request is not explicitly approved")
    if request.get("run_id") != run_id or case_dir.name != run_id:
        raise ValueError("fresh restart request does not match the case")
    source = case_dir / "in.debris_injection"
    if not source.is_file() or sha256(source) != request.get("input_sha256"):
        raise ValueError("transport input hash does not match the approved request")
    if active_solver_in_case(case_dir, proc_root):
        raise ValueError("a LIGGGHTS solver is still active in the case directory")

    steps = dump_steps(case_dir, run_id)
    if not steps or set(steps) != {0}:
        raise ValueError(f"fresh restart requires only step-zero dumps, found {steps}")
    restart_files = sorted(
        path for path in case_dir.iterdir() if "restart" in path.name.lower() and path.is_file()
    )
    restart_files = [path for path in restart_files if path != request_path]
    if restart_files:
        raise ValueError("a restart-bearing file exists; checkpoint recovery is required")
    observed_step = latest_logged_step(case_dir)
    expected_step = int(request["expected_latest_logged_step"])
    if observed_step != expected_step:
        raise ValueError(
            f"latest logged step changed after approval: expected {expected_step}, found {observed_step}"
        )
    combined_logs = "\n".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in (case_dir / "run_stdout.log", case_dir / "run_stderr.log")
        if path.is_file()
    )
    if FATAL_RE.search(combined_logs):
        raise ValueError("fatal solver signature found in the interrupted attempt")

    names = {
        "run_stdout.log",
        "run_stderr.log",
        "log.liggghts",
        "warnings.liggghts",
        f"{run_id}.log",
        "formal_case.pid",
        "formal_case_gate.json",
        "checkpoint_selection_audit.json",
        "checkpoint_output_quarantine_audit.json",
        "queue_case_passed.marker",
        request_path.name,
    }
    candidates = [
        path
        for path in case_dir.iterdir()
        if path.is_file()
        and (path.name in names or re.fullmatch(rf"{re.escape(run_id)}_(?:all|type2)_0\.dump", path.name))
    ]
    if not candidates:
        raise ValueError("no interrupted outputs were found to archive")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive = case_dir / f"pre_checkpoint_attempt_{timestamp}"
    archive.mkdir()
    moved = []
    for source_path in sorted(candidates):
        destination = archive / source_path.name
        digest = sha256(source_path)
        size = source_path.stat().st_size
        shutil.move(str(source_path), destination)
        moved.append(
            {
                "name": source_path.name,
                "bytes": size,
                "sha256": digest,
                "destination": str(destination),
            }
        )
    return {
        "schema_version": 1,
        "status": "prepared_for_fresh_restart",
        "run_id": run_id,
        "approved_latest_logged_step": expected_step,
        "archived_dump_steps": steps,
        "archive": str(archive),
        "moved_count": len(moved),
        "moved": moved,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def parse_args() -> argparse.Namespace:
    """Parse the approved case, request, and output report paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    """Archive the attempt and write a preparation report outside the archive."""
    args = parse_args()
    result = prepare_restart(args.case_dir, args.run_id, args.request)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
