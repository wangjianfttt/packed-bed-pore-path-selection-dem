#!/usr/bin/env python3
"""Audit particle identity across a transport checkpoint continuation smoke test."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def read_id_types(path: Path) -> list[tuple[int, int]]:
    """Return sorted ``(particle id, type)`` pairs from one custom dump frame."""
    lines = path.read_text(encoding="utf-8").splitlines()
    headers = [i for i, line in enumerate(lines) if line.startswith("ITEM: ATOMS ")]
    if len(headers) != 1:
        raise ValueError(f"Expected exactly one dump frame in {path}")
    header = headers[0]
    columns = lines[header].split()[2:]
    if "id" not in columns or "type" not in columns:
        raise ValueError(f"Dump lacks id/type columns: {path}")
    id_index = columns.index("id")
    type_index = columns.index("type")
    pairs: list[tuple[int, int]] = []
    for line in lines[header + 1 :]:
        if line.startswith("ITEM:"):
            break
        if not line.strip():
            continue
        fields = line.split()
        pairs.append((int(fields[id_index]), int(fields[type_index])))
    if not pairs or len({particle_id for particle_id, _ in pairs}) != len(pairs):
        raise ValueError(f"Dump is empty or contains duplicate particle IDs: {path}")
    return sorted(pairs)


def summarize(pairs: list[tuple[int, int]]) -> dict[str, int | str]:
    """Summarize particle identity and return a stable provenance digest."""
    payload = "\n".join(f"{particle_id},{particle_type}" for particle_id, particle_type in pairs)
    return {
        "particle_count": len(pairs),
        "fine_particle_count": sum(particle_type == 2 for _, particle_type in pairs),
        "maximum_particle_id": max(particle_id for particle_id, _ in pairs),
        "id_type_sha256": hashlib.sha256(payload.encode("ascii")).hexdigest(),
    }


def audit(
    source_dump: Path,
    resumed_initial_dump: Path,
    resumed_final_dump: Path,
    stdout_log: Path,
    checkpoint_step: int,
    final_step: int,
) -> dict[str, object]:
    """Verify timestep provenance and unchanged particle identities after restart."""
    datasets = {
        "source_checkpoint_frame": read_id_types(source_dump),
        "resumed_initial_frame": read_id_types(resumed_initial_dump),
        "resumed_final_frame": read_id_types(resumed_final_dump),
    }
    log_text = stdout_log.read_text(encoding="utf-8")
    observed_steps = {
        int(match.group(1))
        for match in re.finditer(r"(?m)^\s*(\d+)\s+\d+\s+[-+0-9.eE]+\s*$", log_text)
    }
    identity_equal = (
        datasets["source_checkpoint_frame"]
        == datasets["resumed_initial_frame"]
        == datasets["resumed_final_frame"]
    )
    timestep_passed = {checkpoint_step, final_step}.issubset(observed_steps)
    summaries = {name: summarize(pairs) for name, pairs in datasets.items()}
    particle_count = summaries["source_checkpoint_frame"]["particle_count"]
    fine_count = summaries["source_checkpoint_frame"]["fine_particle_count"]
    passed = bool(identity_equal and timestep_passed and particle_count > 0 and fine_count > 0)
    return {
        "schema_version": 1,
        "evidence_role": "checkpoint_recovery_mechanism_smoke_test_not_physical_validation",
        "checkpoint_step_expected": checkpoint_step,
        "final_step_expected": final_step,
        "observed_thermo_steps": sorted(observed_steps),
        "frames": summaries,
        "id_type_sets_identical": identity_equal,
        "timestep_provenance_passed": timestep_passed,
        "no_particle_insertion_or_loss": identity_equal,
        "passed": passed,
    }


def parse_args() -> argparse.Namespace:
    """Parse three dump frames, solver log, and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dump", required=True)
    parser.add_argument("--resumed-initial-dump", required=True)
    parser.add_argument("--resumed-final-dump", required=True)
    parser.add_argument("--stdout-log", required=True)
    parser.add_argument("--checkpoint-step", required=True, type=int)
    parser.add_argument("--final-step", required=True, type=int)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write a machine-readable checkpoint-continuation audit."""
    args = parse_args()
    result = audit(
        Path(args.source_dump),
        Path(args.resumed_initial_dump),
        Path(args.resumed_final_dump),
        Path(args.stdout_log),
        args.checkpoint_step,
        args.final_step,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(out)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
