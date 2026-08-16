#!/usr/bin/env python3
"""Audit feed completion and realized post-feed windows for benchmark cases."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import re
from pathlib import Path


TARGET_RE = re.compile(r"_n(?P<count>\d+)_")
THERMO_RE = re.compile(r"^\s*(?P<step>\d+)\s+\d+\s+[-+0-9.eE]+")
INSERTED_RE = re.compile(r"a total of\s+(?P<count>\d+)\s+particle templates")
INSERT_STEP_RE = re.compile(r"at step\s+(?P<step>\d+)")
TIMESTEP_RE = re.compile(r"(?m)^\s*timestep\s+(?P<dt>[-+0-9.eE]+)\s*$")
FATAL_RE = re.compile(r"ERROR:|MPI_ABORT|Segmentation fault", re.IGNORECASE)
SCHEMA_VERSION = 3


def sha256_bytes(payload: bytes) -> str:
    """Return the SHA-256 digest of an evidence snapshot."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for one trajectory file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump_timestep(path: Path) -> int:
    """Read the declared timestep from a LIGGGHTS custom dump header."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("ITEM: TIMESTEP"):
                return int(next(handle).strip())
    raise ValueError(f"Missing timestep header: {path}")


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically replace a text report so readers never see a partial file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def regression_count(values: list[int]) -> int:
    """Return the number of strict decreases in an ordered log sequence."""
    return sum(current < previous for previous, current in zip(values, values[1:]))


def active_executor_counts(root: Path) -> dict[Path, int]:
    """Count live benchmark ``mpirun`` executors by exact working directory."""
    counts: dict[Path, int] = {}
    proc = Path("/proc")
    if not proc.is_dir():
        return counts
    resolved_root = root.resolve()
    for process in proc.iterdir():
        if not process.name.isdigit():
            continue
        try:
            command = (process / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            )
            executable = Path(command.split(maxsplit=1)[0]).name if command.strip() else ""
            if executable != "mpirun" or "-in in." not in command:
                continue
            cwd = Path(os.path.realpath(process / "cwd"))
            if cwd.parent != resolved_root:
                continue
            counts[cwd] = counts.get(cwd, 0) + 1
        except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
            continue
    return counts


def audit_case(case_dir: Path, required_postfeed_s: float) -> dict[str, object]:
    """Return log-derived insertion and post-feed status for one case."""
    match = TARGET_RE.search(case_dir.name)
    if match is None:
        raise ValueError(f"Cannot infer target particle count from {case_dir.name}")
    target = int(match.group("count"))
    log_path = case_dir / "run_stdout.log"
    input_path = case_dir / "in.dispersion"
    stdout_paths = [log_path, *sorted(case_dir.glob("extension_stdout_*.log"))]
    stdout_snapshots = [(path, path.read_bytes()) for path in stdout_paths]
    log_bytes = b"\n".join(payload for _, payload in stdout_snapshots)
    log = log_bytes.decode("utf-8", errors="ignore")
    log_stat = log_path.stat()
    stderr_path = case_dir / "run_stderr.log"
    stderr_paths = [
        path
        for path in [stderr_path, *sorted(case_dir.glob("extension_stderr_*.log"))]
        if path.is_file()
    ]
    stderr_snapshots = [(path, path.read_bytes()) for path in stderr_paths]
    stderr_bytes = b"\n".join(payload for _, payload in stderr_snapshots)
    stderr = stderr_bytes.decode("utf-8", errors="ignore")
    input_bytes = input_path.read_bytes()
    input_text = input_bytes.decode("utf-8")
    fine_dump_paths = sorted(
        case_dir.glob("*_fine_*.dump"), key=lambda path: (dump_timestep(path), path.name)
    )
    fine_dump_steps = {path.name: dump_timestep(path) for path in fine_dump_paths}
    fine_dump_hashes = {path.name: sha256_file(path) for path in fine_dump_paths}
    timestep_match = TIMESTEP_RE.search(input_text)
    if timestep_match is None:
        raise ValueError(f"No timestep in {input_path}")
    timestep_s = float(timestep_match.group("dt"))
    thermo_steps = [int(item.group("step")) for item in map(THERMO_RE.match, log.splitlines()) if item]
    inserted_counts = [int(value) for value in INSERTED_RE.findall(log)]
    insertion_steps = [int(value) for value in INSERT_STEP_RE.findall(log)]
    thermo_step_regressions = regression_count(thermo_steps)
    inserted_count_regressions = regression_count(inserted_counts)
    log_current_step = max(thermo_steps) if thermo_steps else None
    latest_dump_step = max(fine_dump_steps.values(), default=None)
    progress_steps = [step for step in (log_current_step, latest_dump_step) if step is not None]
    current_step = max(progress_steps, default=None)
    inserted = max(inserted_counts) if inserted_counts else 0
    last_insert_step = max(insertion_steps) if insertion_steps else None
    feed_complete = inserted >= target
    postfeed_s = (
        (current_step - last_insert_step) * timestep_s
        if feed_complete and current_step is not None and last_insert_step is not None
        else None
    )
    return {
        "run_id": case_dir.name,
        "run_stdout_size_bytes": log_stat.st_size,
        "run_stdout_mtime_ns": log_stat.st_mtime_ns,
        "run_stdout_sha256": sha256_bytes(log_bytes),
        "run_stderr_sha256": sha256_bytes(stderr_bytes),
        "input_sha256": sha256_bytes(input_bytes),
        "audited_stdout_logs": [path.name for path, _ in stdout_snapshots],
        "audited_stdout_sha256": {
            path.name: sha256_bytes(payload) for path, payload in stdout_snapshots
        },
        "audited_stderr_logs": [path.name for path, _ in stderr_snapshots],
        "audited_stderr_sha256": {
            path.name: sha256_bytes(payload) for path, payload in stderr_snapshots
        },
        "audited_fine_dumps": [path.name for path in fine_dump_paths],
        "audited_fine_dump_sha256": fine_dump_hashes,
        "audited_fine_dump_steps": fine_dump_steps,
        "target_particles": target,
        "inserted_particles": inserted,
        "feed_complete": feed_complete,
        "current_step": current_step,
        "log_current_step": log_current_step,
        "latest_dump_step": latest_dump_step,
        "last_insert_step": last_insert_step,
        "thermo_step_regression_count": thermo_step_regressions,
        "inserted_count_regression_count": inserted_count_regressions,
        "log_sequence_monotonic": thermo_step_regressions == 0
        and inserted_count_regressions == 0,
        "timestep_s": timestep_s,
        "realized_postfeed_s": postfeed_s,
        "required_postfeed_s": required_postfeed_s,
        "postfeed_window_complete": postfeed_s is not None
        and postfeed_s >= required_postfeed_s,
        "fatal_signature": bool(FATAL_RE.search(log + "\n" + stderr)),
    }


def audit_root(
    root: Path,
    required_postfeed_s: float,
    manifest: Path | None = None,
    executor_counts: dict[Path, int] | None = None,
) -> dict[str, object]:
    """Audit formal Kikuchi cases selected by manifest or directory pattern."""
    if manifest is None:
        case_dirs = [
            path
            for path in sorted(root.glob("kikuchi2015_disp_*"))
            if path.is_dir() and (path / "run_stdout.log").is_file()
        ]
    else:
        with manifest.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows or "run_id" not in rows[0]:
            raise ValueError(f"Manifest has no run_id records: {manifest}")
        run_ids = [row["run_id"] for row in rows]
        if len(run_ids) != len(set(run_ids)):
            raise ValueError(f"Manifest contains duplicate run_id values: {manifest}")
        case_dirs = [root / run_id for run_id in run_ids]
        missing = [path.name for path in case_dirs if not (path / "run_stdout.log").is_file()]
        if missing:
            raise FileNotFoundError(f"Missing benchmark logs: {', '.join(missing)}")
    counts = active_executor_counts(root) if executor_counts is None else executor_counts
    records = [audit_case(path, required_postfeed_s) for path in case_dirs]
    for case_dir, record in zip(case_dirs, records):
        record["active_executor_count"] = int(counts.get(case_dir.resolve(), 0))
        record["duplicate_executor"] = record["active_executor_count"] > 1
    duplicate_ids = [
        str(item["run_id"]) for item in records if item["duplicate_executor"]
    ]
    nonmonotonic_ids = [
        str(item["run_id"]) for item in records if not item["log_sequence_monotonic"]
    ]
    result = {
        "schema_version": SCHEMA_VERSION,
        "observed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "case_count": len(records),
        "feed_complete_count": sum(bool(item["feed_complete"]) for item in records),
        "postfeed_complete_count": sum(
            bool(item["postfeed_window_complete"]) for item in records
        ),
        "fatal_case_count": sum(bool(item["fatal_signature"]) for item in records),
        "fatal_case_ids": [
            str(item["run_id"]) for item in records if item["fatal_signature"]
        ],
        "duplicate_executor_case_count": len(duplicate_ids),
        "duplicate_executor_case_ids": duplicate_ids,
        "nonmonotonic_log_case_count": len(nonmonotonic_ids),
        "nonmonotonic_log_case_ids": nonmonotonic_ids,
        "all_postfeed_windows_complete": bool(records)
        and all(bool(item["postfeed_window_complete"]) for item in records),
        "cases": records,
    }
    if manifest is not None:
        result["manifest_path"] = str(manifest.resolve())
        result["manifest_sha256"] = sha256_bytes(manifest.read_bytes())
    return result


def parse_args() -> argparse.Namespace:
    """Parse benchmark root and report destinations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--required-postfeed-s", type=float, default=0.8)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", required=True)
    return parser.parse_args()


def main() -> int:
    """Write machine-readable benchmark runtime-window reports."""
    args = parse_args()
    result = audit_root(
        Path(args.root).resolve(),
        args.required_postfeed_s,
        Path(args.manifest).resolve() if args.manifest else None,
    )
    out_json = Path(args.out_json).resolve()
    out_csv = Path(args.out_csv).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_json, json.dumps(result, indent=2))
    csv_buffer = io.StringIO(newline="")
    cases = result["cases"]
    if cases:
        writer = csv.DictWriter(csv_buffer, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    atomic_write_text(out_csv, csv_buffer.getvalue())
    print(json.dumps(result, indent=2))
    if result["duplicate_executor_case_count"]:
        return 4
    if result["nonmonotonic_log_case_count"]:
        return 5
    if result["fatal_case_count"]:
        return 3
    return 0 if result["all_postfeed_windows_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
