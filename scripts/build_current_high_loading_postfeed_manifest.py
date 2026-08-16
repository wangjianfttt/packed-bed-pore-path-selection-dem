#!/usr/bin/env python3
"""Build a contiguous preterminal P4 manifest from locally available dumps."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_terminal_high_loading_postfeed_manifest import manifest_rows


STEP_RE = re.compile(r"_type2_(\d+)\.dump$")
MINIMUM_COUNTS = {
    "paper1_clogging_df0p1_ug0p5_n30000": 6,
    "paper1_clogging_df0p2_ug0p5_n30000": 19,
}


def available_rows(raw_root: Path) -> list[dict[str, str | int]]:
    """Return only complete contiguous prefixes of the frozen 84-frame design."""
    expected = manifest_rows()
    by_case: dict[str, list[dict[str, str | int]]] = {}
    for row in expected:
        by_case.setdefault(str(row["case_id"]), []).append(row)

    selected: list[dict[str, str | int]] = []
    for case_id, rows in by_case.items():
        present = {
            int(match.group(1))
            for path in (raw_root / "corrective_full_rerun_20260730" / case_id).glob(
                f"{case_id}_type2_*.dump"
            )
            if (match := STEP_RE.search(path.name)) and path.stat().st_size > 0
        }
        expected_steps = [int(row["source_timestep"]) for row in rows]
        unexpected = present.difference(expected_steps)
        if unexpected:
            raise ValueError(f"Unexpected post-feed steps for {case_id}: {sorted(unexpected)}")

        prefix: list[dict[str, str | int]] = []
        gap_seen = False
        for row in rows:
            exists = int(row["source_timestep"]) in present
            if exists and gap_seen:
                raise ValueError(f"Noncontiguous post-feed prefix for {case_id}")
            if exists:
                prefix.append(row)
            else:
                gap_seen = True
        if len(prefix) < MINIMUM_COUNTS[case_id]:
            raise ValueError(
                f"Insufficient post-feed frames for {case_id}: {len(prefix)}"
            )
        selected.extend(prefix)
    return selected


def write_manifest(raw_root: Path, out: Path) -> int:
    """Validate and write the current deterministic prefix manifest."""
    rows = available_rows(raw_root)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    count = write_manifest(args.raw_root.resolve(), args.out.resolve())
    print(f"CURRENT_POSTFEED_MANIFEST rows={count} out={args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
