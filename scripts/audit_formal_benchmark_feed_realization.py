#!/usr/bin/env python3
"""Audit realized feed rate in a completed formal benchmark injection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import yaml


INSERTION_RE = re.compile(
    r"INFO: Particle insertion insert_fine: inserted\s+(\d+) particle "
    r"templates.*?at step\s+(\d+).*?a total of\s+(\d+) particle templates",
    re.DOTALL,
)
REQUEST_RE = re.compile(r"\bparticlerate\s+([-+0-9.eE]+)\s+insert_every")
FATAL_RE = re.compile(
    r"(?im)^\s*(?:ERROR(?:\s+on proc|:)|Lost atoms:|MPI_ABORT|"
    r"Segmentation fault|Killed\b)"
)


def audit_case(
    case_dir: Path,
    config: dict,
    expected_count: int,
    mass_error_limit: float = 0.10,
    request_loss_limit: float = 0.05,
) -> dict[str, object]:
    """Return a pending or final dual-gate source-rate audit."""
    stdout_candidates = (
        case_dir / "run_stdout.log",
        case_dir / "run_formal_stdout.log",
    )
    stdout_path = next((path for path in stdout_candidates if path.is_file()), None)
    if stdout_path is None:
        raise FileNotFoundError(
            f"No initial benchmark stdout log in {case_dir}; expected one of "
            f"{[path.name for path in stdout_candidates]}"
        )
    input_path = case_dir / "in.dispersion"
    stdout = stdout_path.read_text(encoding="utf-8", errors="ignore")
    stdout_stat = stdout_path.stat()
    stderr_path = (
        case_dir / "run_stderr.log"
        if (case_dir / "run_stderr.log").is_file()
        else case_dir / "run_formal_stderr.log"
    )
    stderr = (
        stderr_path.read_text(encoding="utf-8", errors="ignore")
        if stderr_path.exists()
        else ""
    )
    input_text = input_path.read_text(encoding="utf-8")
    records = [
        (int(inserted), int(step), int(total))
        for inserted, step, total in INSERTION_RE.findall(stdout)
    ]
    insertion_history_sha256 = hashlib.sha256(
        json.dumps(records, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    request_match = REQUEST_RE.search(input_text)
    if request_match is None:
        raise ValueError("Missing requested particle rate in formal input")
    requested_rate = float(request_match.group(1))
    final_count = max((record[2] for record in records), default=0)
    completion = [record for record in records if record[2] == expected_count]
    fatal = bool(FATAL_RE.search(stdout + "\n" + stderr))
    base = {
        "run_id": case_dir.name,
        "run_stdout_size_bytes": stdout_stat.st_size,
        "run_stdout_mtime_ns": stdout_stat.st_mtime_ns,
        "run_stdout_sha256": hashlib.sha256(stdout_path.read_bytes()).hexdigest(),
        "insertion_history_sha256": insertion_history_sha256,
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "expected_insertion_count": expected_count,
        "observed_insertion_count": final_count,
        "requested_particle_rate_s": requested_rate,
        "maximum_relative_mass_rate_error": mass_error_limit,
        "maximum_relative_requested_rate_loss": request_loss_limit,
        "fatal_signature": fatal,
    }
    if not completion:
        return {
            **base,
            "status": "failed_fatal" if fatal else "pending_insertion",
            "insertion_complete": False,
            "passed": False,
        }
    completion_step = min(record[1] for record in completion)
    dt = float(config["integration"]["transport_dt_s"])
    duration = completion_step * dt
    diameter = float(config["particles"]["fine_diameter_m"])
    density = float(config["particles"]["density_kg_m3"])
    particle_mass = math.pi * density * diameter**3 / 6.0
    realized_particle_rate = expected_count / duration
    realized_mass_rate = realized_particle_rate * particle_mass
    target_mass_rate = float(config["feeding"]["mass_rate_kg_s"])
    mass_error = abs(realized_mass_rate - target_mass_rate) / target_mass_rate
    request_loss = abs(realized_particle_rate - requested_rate) / requested_rate
    passed = bool(
        not fatal
        and final_count == expected_count
        and mass_error <= mass_error_limit
        and request_loss <= request_loss_limit
    )
    return {
        **base,
        "status": "passed" if passed else "failed_dual_rate_gate",
        "insertion_complete": True,
        "completion_step": completion_step,
        "realized_feed_duration_s": duration,
        "particle_mass_kg": particle_mass,
        "target_mass_rate_kg_s": target_mass_rate,
        "realized_particle_rate_s": realized_particle_rate,
        "realized_mass_rate_kg_s": realized_mass_rate,
        "relative_mass_rate_error": mass_error,
        "relative_requested_rate_loss": request_loss,
        "passed": passed,
    }


def parse_args() -> argparse.Namespace:
    """Parse formal case, calibrated YAML, expected count, and JSON output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write one formal feed-realization audit JSON."""
    args = parse_args()
    audit = audit_case(
        Path(args.case_dir).resolve(),
        yaml.safe_load(Path(args.config).read_text(encoding="utf-8")),
        args.expected_count,
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    if audit["status"] == "pending_insertion":
        return 3
    return 0 if audit["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
