#!/usr/bin/env python3
"""Select a timestep-proven transport checkpoint and materialize queue recovery."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from materialize_transport_checkpoint_continuation import build_continuation


RESTART_RE = re.compile(r"(?m)^restart\s+(\d+)\s+(\S+)\s+(\S+)\s*$")
RUN_RE = re.compile(r"(?m)^run\s+(\d+)\s*$")
DUMP_RE = re.compile(r"(?m)^dump\s+dump_all\s+all\s+custom\s+(\d+)\s+(\S+)_all_\*\.dump\b")
NPARTICLES_RE = re.compile(
    r"(?m)^fix\s+insert_debris\s+all\s+insert/rate/region\b[^\n]*"
    r"\bnparticles\s+(\d+)\b"
)


def parse_contract(source_text: str) -> dict[str, object]:
    """Parse target, output interval, and alternating restart names."""
    restart = RESTART_RE.findall(source_text)
    runs = RUN_RE.findall(source_text)
    dumps = DUMP_RE.findall(source_text)
    if len(restart) != 1 or len(runs) != 1 or len(dumps) != 1:
        raise ValueError("Expected one restart, production run, and dump_all contract")
    restart_interval, file_a, file_b = restart[0]
    output_interval, dump_stem = dumps[0]
    return {
        "target_step": int(runs[0]),
        "restart_interval": int(restart_interval),
        "restart_files": (file_a, file_b),
        "output_interval": int(output_interval),
        "dump_stem": dump_stem,
    }


def expected_inserted_particles(source_text: str) -> int:
    """Return the unique planned fine-particle count from the insertion fix."""
    matches = NPARTICLES_RE.findall(source_text)
    if len(matches) != 1:
        raise ValueError("Expected one insert_debris nparticles contract")
    expected = int(matches[0])
    if expected <= 0:
        raise ValueError("insert_debris nparticles must be positive")
    return expected


def count_dump_particle_type(path: Path, particle_type: int = 2) -> int:
    """Count one particle type in a single-frame LIGGGHTS custom dump."""
    lines = path.read_text(encoding="utf-8").splitlines()
    atom_headers = [
        (index, line.split()[2:])
        for index, line in enumerate(lines)
        if line.startswith("ITEM: ATOMS ")
    ]
    if len(atom_headers) != 1:
        raise ValueError(f"Expected one ITEM: ATOMS block in {path}")
    header_index, columns = atom_headers[0]
    if "type" not in columns:
        raise ValueError(f"Dump lacks a type column: {path}")
    type_index = columns.index("type")
    count = 0
    for line in lines[header_index + 1 :]:
        if line.startswith("ITEM:"):
            break
        fields = line.split()
        if fields and int(float(fields[type_index])) == particle_type:
            count += 1
    return count


def select_checkpoint(
    case_dir: Path,
    source_text: str,
    maximum_mtime_delta_s: float = 120.0,
) -> dict[str, object] | None:
    """Match rolling restart files to same-step dump provenance.

    A continuation restarts the alternating-file sequence, so a rolling file
    cannot be assigned permanently to odd or even global checkpoint numbers.
    A candidate is therefore accepted only when a nonempty interval-aligned
    dump exists and its modification time closely matches the restart. The
    continuation independently asserts the binary restart timestep before any
    positive-length run.
    """
    if maximum_mtime_delta_s < 0.0:
        raise ValueError("maximum_mtime_delta_s must be nonnegative")
    contract = parse_contract(source_text)
    interval = int(contract["restart_interval"])
    target = int(contract["target_step"])
    dump_stem = str(contract["dump_stem"])
    candidates: list[dict[str, object]] = []
    for restart_name in contract["restart_files"]:
        restart = case_dir / str(restart_name)
        if not restart.is_file() or restart.stat().st_size == 0:
            continue
        pattern = re.compile(rf"^{re.escape(dump_stem)}_all_(\d+)\.dump$")
        for dump in case_dir.glob(f"{dump_stem}_all_*.dump"):
            match = pattern.fullmatch(dump.name)
            if not match or dump.stat().st_size == 0:
                continue
            step = int(match.group(1))
            _, remainder = divmod(step, interval)
            if remainder or not 0 < step < target:
                continue
            delta = abs(restart.stat().st_mtime - dump.stat().st_mtime)
            if delta <= maximum_mtime_delta_s:
                candidates.append(
                    {
                        "checkpoint": restart.resolve(),
                        "checkpoint_step": step,
                        "paired_dump": dump.resolve(),
                        "mtime_delta_s": delta,
                    }
                )
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda row: (
            int(row["checkpoint_step"]),
            -float(row["mtime_delta_s"]),
        ),
    )


def parse_args() -> argparse.Namespace:
    """Parse a formal case directory and recovery outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out-input", required=True)
    parser.add_argument("--out-audit", required=True)
    parser.add_argument("--maximum-mtime-delta-s", type=float, default=120.0)
    parser.add_argument(
        "--neighbor-one",
        type=int,
        default=None,
        help="Optional per-atom neighbor storage capacity for overflow recovery.",
    )
    parser.add_argument(
        "--neighbor-page",
        type=int,
        default=None,
        help="Optional neighbor page capacity; requires --neighbor-one.",
    )
    parser.add_argument(
        "--allow-mobile-bed",
        action="store_true",
        help="Permit recovery of an explicitly dynamic bed without freeze_bed.",
    )
    return parser.parse_args()


def main() -> int:
    """Write a production continuation when a proven checkpoint is available."""
    args = parse_args()
    case_dir = Path(args.case_dir).resolve()
    source = case_dir / "in.debris_injection"
    source_text = source.read_text(encoding="utf-8")
    contract = parse_contract(source_text)
    selected = select_checkpoint(case_dir, source_text, args.maximum_mtime_delta_s)
    if (args.neighbor_one is None) != (args.neighbor_page is None):
        raise ValueError("--neighbor-one and --neighbor-page must be supplied together")
    audit: dict[str, object] = {
        "schema_version": 1,
        "run_id": args.run_id,
        "target_step": contract["target_step"],
        "selection_passed": selected is not None,
    }
    if selected is None:
        Path(args.out_audit).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        return 1
    expected_fine = expected_inserted_particles(source_text)
    saved_fine = count_dump_particle_type(Path(selected["paired_dump"]))
    audit.update(
        {
            "checkpoint_provenance_passed": True,
            "expected_inserted_particles": expected_fine,
            "saved_inserted_particles": saved_fine,
            "insertion_complete_at_checkpoint": saved_fine >= expected_fine,
        }
    )
    if saved_fine < expected_fine:
        audit.update(
            {
                "selection_passed": False,
                "rejection_reason": "insertion_incomplete_at_checkpoint",
            }
        )
        Path(args.out_audit).write_text(
            json.dumps(audit, indent=2) + "\n", encoding="utf-8"
        )
        return 2
    checkpoint_step = int(selected["checkpoint_step"])
    out_input = Path(args.out_input)
    out_input.write_text(
        build_continuation(
            source_text,
            Path(selected["checkpoint"]),
            checkpoint_step,
            int(contract["target_step"]),
            args.run_id,
            int(contract["output_interval"]),
            f"step{checkpoint_step}",
            production_outputs=True,
            require_frozen_bed=not args.allow_mobile_bed,
            neighbor_one=args.neighbor_one,
            neighbor_page=args.neighbor_page,
        ),
        encoding="utf-8",
    )
    audit.update(
        {
            "checkpoint": str(selected["checkpoint"]),
            "checkpoint_step": checkpoint_step,
            "paired_dump": str(selected["paired_dump"]),
            "mtime_delta_s": selected["mtime_delta_s"],
            "continuation_input": str(out_input.resolve()),
            "neighbor_one": args.neighbor_one,
            "neighbor_page": args.neighbor_page,
        }
    )
    Path(args.out_audit).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(out_input)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
