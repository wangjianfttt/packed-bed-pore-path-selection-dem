#!/usr/bin/env python3
"""Refresh terminal case checks that ended during their final file write."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


STALE_TERMINAL_VERDICT = "failed_incomplete_process_exit"


def resolve_case_dir(rescue_root: Path, recorded_case_dir: str) -> Path:
    """Resolve one manifest case directory against the project root."""

    path = Path(recorded_case_dir)
    if path.is_absolute():
        return path
    return rescue_root.parents[2] / path


def terminal_artifacts_complete(
    case_dir: Path, run_id: str, target_step: int
) -> bool:
    """Return whether a stopped case has all required terminal solver files."""

    required = (
        case_dir / f"{run_id}_all_{target_step}.dump",
        case_dir / f"{run_id}_type2_{target_step}.dump",
        case_dir / f"{run_id}.restart",
        case_dir / "run_stdout.log",
        case_dir / "formal_case.pid",
        case_dir / "run.sh",
    )
    return all(path.is_file() and path.stat().st_size > 0 for path in required)


def find_refresh_candidates(
    rescue_root: Path,
    manifest: pd.DataFrame,
    representative_run_id: str,
) -> list[dict[str, Any]]:
    """Select only stopped terminal cases carrying the known preterminal verdict."""

    candidates: list[dict[str, Any]] = []
    selected = manifest[manifest["status"] == "materialized"]
    for record in selected.to_dict(orient="records"):
        run_id = str(record["run_id"])
        if run_id == representative_run_id:
            continue
        case_dir = resolve_case_dir(rescue_root, str(record["case_dir"]))
        gate_path = case_dir / "formal_case_gate.json"
        if not gate_path.is_file():
            continue
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        if gate.get("verdict") != STALE_TERMINAL_VERDICT:
            continue
        if gate.get("representative_process_alive") is not False:
            continue
        if int(gate.get("active_executor_count", -1)) != 0:
            continue
        target_step = int(gate.get("target_step", 0))
        if target_step <= 0 or not terminal_artifacts_complete(
            case_dir, run_id, target_step
        ):
            continue
        candidates.append(
            {
                "run_id": run_id,
                "case_dir": case_dir,
                "gate_path": gate_path,
                "target_step": target_step,
            }
        )
    return candidates


def refresh_gate(
    candidate: dict[str, Any], monitor: Path, timestamp: str
) -> dict[str, Any]:
    """Rerun the existing checker in analysis-only mode for one terminal case."""

    run_id = str(candidate["run_id"])
    case_dir = Path(candidate["case_dir"])
    gate_path = Path(candidate["gate_path"])
    backup = case_dir / f"formal_case_gate.preterminal_race_{timestamp}.json"
    shutil.copy2(gate_path, backup)
    command = [
        "python3",
        str(monitor),
        "--case-dir",
        str(case_dir),
        "--run-id",
        run_id,
        "--queue",
        str(case_dir / "run.sh"),
        "--input-name",
        "in.debris_injection",
        "--pid-file",
        str(case_dir / "formal_case.pid"),
        "--out",
        str(gate_path),
        "--expected-bed",
        "10000",
        "--expected-fine",
        "3000",
        "--poll-seconds",
        "1",
        "--require-frozen-bed",
        "--audit-only",
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    refreshed = json.loads(gate_path.read_text(encoding="utf-8"))
    passed = bool(
        completed.returncode == 0
        and refreshed.get("verdict") == "passed_audit_only"
        and refreshed.get("passed") is True
        and int(refreshed.get("latest_step", -1))
        >= int(refreshed.get("target_step", 0))
        and refreshed.get("dangerous_neighbor_builds_passed") is True
    )
    return {
        "run_id": run_id,
        "passed": passed,
        "returncode": completed.returncode,
        "backup": str(backup),
        "gate": str(gate_path),
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def parse_args() -> argparse.Namespace:
    """Parse formal-matrix paths."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescue-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--monitor", type=Path, required=True)
    parser.add_argument("--representative-run-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    """Refresh eligible stale terminal records and write a compact result file."""

    args = parse_args()
    rescue_root = args.rescue_root.resolve()
    monitor = args.monitor.resolve()
    if not monitor.is_file():
        raise FileNotFoundError(monitor)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidates = find_refresh_candidates(
        rescue_root,
        pd.read_csv(args.manifest.resolve()),
        args.representative_run_id,
    )
    results = [
        refresh_gate(candidate, monitor, timestamp) for candidate in candidates
    ]
    payload = {
        "status": "complete",
        "scope": (
            "analysis-only refresh of stopped cases with complete terminal files; "
            "no solver launch, stop, or restart"
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_count": len(candidates),
        "refreshed_count": sum(bool(item["passed"]) for item in results),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(args.out)
    print(json.dumps(payload, indent=2))
    return 0 if all(bool(item["passed"]) for item in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
