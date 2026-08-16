#!/usr/bin/env python3
"""Build the exact terminal post-feed type-2 dump manifest for the two P4 cases."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


CASE_SPECS = (
    (
        "paper1_clogging_df0p1_ug0p5_n30000",
        15_000_000,
        25_000_000,
        250_000,
        25_125_000,
    ),
    (
        "paper1_clogging_df0p2_ug0p5_n30000",
        7_500_000,
        12_500_000,
        125_000,
        12_562_500,
    ),
)


def manifest_rows() -> list[dict[str, str | int]]:
    """Return the frozen 42-frame terminal sequence for each high-loading case."""
    rows: list[dict[str, str | int]] = []
    for case_id, start, regular_end, spacing, terminal in CASE_SPECS:
        steps = [*range(start, regular_end + 1, spacing), terminal]
        if len(steps) != 42 or len(set(steps)) != len(steps):
            raise RuntimeError(f"Unexpected terminal step sequence for {case_id}")
        for step in steps:
            relative = (
                f"corrective_full_rerun_20260730/{case_id}/"
                f"{case_id}_type2_{step}.dump"
            )
            rows.append(
                {
                    "case_id": case_id,
                    "source_timestep": step,
                    "remote_relative_path": relative,
                }
            )
    return rows


def write_manifest(path: Path) -> None:
    """Write the deterministic 84-row manifest."""
    rows = manifest_rows()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    write_manifest(Path(args.out).resolve())
    print(f"TERMINAL_POSTFEED_MANIFEST rows=84 out={Path(args.out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
