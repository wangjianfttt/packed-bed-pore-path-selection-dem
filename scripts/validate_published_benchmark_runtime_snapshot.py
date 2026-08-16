#!/usr/bin/env python3
"""Validate a published-benchmark runtime snapshot against current evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def digest(payload: bytes) -> str:
    """Return a SHA-256 digest for one evidence payload."""
    return hashlib.sha256(payload).hexdigest()


def live_executor_counts(root: Path) -> dict[Path, int]:
    """Count live benchmark mpirun executors by exact case directory."""
    counts: dict[Path, int] = {}
    proc = Path("/proc")
    if not proc.is_dir():
        return counts
    benchmark_root = root.resolve()
    for process in proc.iterdir():
        if not process.name.isdigit():
            continue
        try:
            command = (process / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            )
            executable = Path(command.split(maxsplit=1)[0]).name if command.strip() else ""
            cwd = Path(os.path.realpath(process / "cwd"))
            if executable == "mpirun" and "-in in." in command and cwd.parent == benchmark_root:
                counts[cwd] = counts.get(cwd, 0) + 1
        except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
            continue
    return counts


def evidence_paths(case_dir: Path, prefix: str) -> list[Path]:
    """Return the primary and ordered continuation logs for one stream."""
    primary = case_dir / f"run_{prefix}.log"
    paths = [primary, *sorted(case_dir.glob(f"extension_{prefix}_*.log"))]
    return [path for path in paths if path.is_file()]


def validate_snapshot(
    snapshot_path: Path,
    benchmark_root: Path,
    manifest_path: Path,
    require_complete: bool = False,
    require_idle: bool = False,
) -> dict[str, object]:
    """Validate snapshot schema, digests, file sets, completion, and executor state."""
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    root = benchmark_root.resolve()
    manifest = manifest_path.resolve()
    errors: list[str] = []
    if snapshot.get("schema_version") != 3:
        errors.append("runtime snapshot schema_version is not 3")
    if snapshot.get("manifest_sha256") != digest(manifest.read_bytes()):
        errors.append("benchmark manifest SHA-256 mismatch")
    with manifest.open(encoding="utf-8", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    manifest_run_ids = [str(row.get("run_id", "")) for row in manifest_rows]
    if not manifest_run_ids or any(not run_id for run_id in manifest_run_ids):
        errors.append("benchmark manifest lacks valid run_id records")
    cases = snapshot.get("cases", [])
    if not isinstance(cases, list) or len(cases) != 11:
        errors.append(f"runtime snapshot case count is {len(cases) if isinstance(cases, list) else 'invalid'}")
        cases = []
    snapshot_run_ids = [str(record.get("run_id", "")) for record in cases]
    if snapshot_run_ids != manifest_run_ids:
        errors.append("runtime snapshot run_id sequence differs from benchmark manifest")
    live_counts = live_executor_counts(root)
    for record in cases:
        run_id = str(record.get("run_id", ""))
        case_dir = root / run_id
        input_path = case_dir / "in.dispersion"
        if not input_path.is_file():
            errors.append(f"{run_id}: missing input")
            continue
        if record.get("input_sha256") != digest(input_path.read_bytes()):
            errors.append(f"{run_id}: input SHA-256 mismatch")
        for prefix in ("stdout", "stderr"):
            paths = evidence_paths(case_dir, prefix)
            names = [path.name for path in paths]
            recorded_names = record.get(f"audited_{prefix}_logs")
            if names != recorded_names:
                errors.append(f"{run_id}: audited {prefix} log set mismatch")
                continue
            recorded_hashes = record.get(f"audited_{prefix}_sha256", {})
            for path in paths:
                if recorded_hashes.get(path.name) != digest(path.read_bytes()):
                    errors.append(f"{run_id}: {path.name} SHA-256 mismatch")
            combined = b"\n".join(path.read_bytes() for path in paths)
            if record.get(f"run_{prefix}_sha256") != digest(combined):
                errors.append(f"{run_id}: combined {prefix} SHA-256 mismatch")
        dump_paths = sorted(
            case_dir.glob("*_fine_*.dump"),
            key=lambda path: (dump_timestep(path), path.name),
        )
        dump_names = [path.name for path in dump_paths]
        if dump_names != record.get("audited_fine_dumps"):
            errors.append(f"{run_id}: audited fine-dump set mismatch")
        else:
            recorded_hashes = record.get("audited_fine_dump_sha256", {})
            recorded_steps = record.get("audited_fine_dump_steps", {})
            for path in dump_paths:
                observed_step = dump_timestep(path)
                if recorded_hashes.get(path.name) != digest(path.read_bytes()):
                    errors.append(f"{run_id}: {path.name} SHA-256 mismatch")
                if recorded_steps.get(path.name) != observed_step:
                    errors.append(f"{run_id}: {path.name} timestep mismatch")
            latest_step = max((dump_timestep(path) for path in dump_paths), default=None)
            if record.get("latest_dump_step") != latest_step:
                errors.append(f"{run_id}: latest dump timestep mismatch")
        main_stdout = case_dir / "run_stdout.log"
        if main_stdout.is_file():
            stat = main_stdout.stat()
            if (
                record.get("run_stdout_size_bytes"),
                record.get("run_stdout_mtime_ns"),
            ) != (stat.st_size, stat.st_mtime_ns):
                errors.append(f"{run_id}: main stdout size/mtime mismatch")
        if require_idle:
            recorded_active = int(record.get("active_executor_count", -1))
            current_active = int(live_counts.get(case_dir.resolve(), 0))
            if recorded_active != 0 or current_active != 0:
                errors.append(
                    f"{run_id}: executor not idle (recorded={recorded_active}, current={current_active})"
                )
    if require_complete:
        expected = {
            "case_count": 11,
            "feed_complete_count": 11,
            "postfeed_complete_count": 11,
            "fatal_case_count": 0,
            "duplicate_executor_case_count": 0,
            "nonmonotonic_log_case_count": 0,
            "all_postfeed_windows_complete": True,
        }
        observed = {key: snapshot.get(key) for key in expected}
        if observed != expected:
            errors.append(f"incomplete runtime windows: {observed}")
        if any(
            record.get("feed_complete") is not True
            or record.get("postfeed_window_complete") is not True
            or record.get("fatal_signature") is not False
            or record.get("log_sequence_monotonic") is not True
            for record in cases
        ):
            errors.append("one or more case-level completion checks failed")
    result = {
        "passed": not errors,
        "schema_version": snapshot.get("schema_version"),
        "case_count": len(cases),
        "require_complete": require_complete,
        "require_idle": require_idle,
        "errors": errors,
    }
    if errors:
        raise ValueError("; ".join(errors))
    return result


def dump_timestep(path: Path) -> int:
    """Read one LIGGGHTS custom-dump timestep for trajectory provenance."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("ITEM: TIMESTEP"):
                return int(next(handle).strip())
    raise ValueError(f"Missing timestep header: {path}")


def parse_args() -> argparse.Namespace:
    """Parse snapshot and evidence-root paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--require-idle", action="store_true")
    return parser.parse_args()


def main() -> int:
    """Validate one runtime snapshot and print its compact verdict."""
    args = parse_args()
    result = validate_snapshot(
        Path(args.snapshot).resolve(),
        Path(args.root).resolve(),
        Path(args.manifest).resolve(),
        args.require_complete,
        args.require_idle,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
