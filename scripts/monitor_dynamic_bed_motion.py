#!/usr/bin/env python3
"""Record partial dynamic-bed displacement without judging final sensitivity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_dynamic_bed_sensitivity import bed_displacement_metrics


def summarize_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    """Return bounded monitoring maxima for nonempty dynamic-bed rows."""
    if not rows:
        raise ValueError("No dynamic-bed cases were found")
    return {
        "schema_version": 1,
        "status": "monitoring_only",
        "interpretation_scope": (
            "partial bed-motion health check; not final frozen/dynamic BTC or RMST evidence"
        ),
        "case_count": len(rows),
        "minimum_final_dump_step": min(int(row["final_dump_step"]) for row in rows),
        "maximum_final_dump_step": max(int(row["final_dump_step"]) for row in rows),
        "maximum_bed_rms_displacement_over_dp": max(
            float(row["bed_rms_displacement_over_dp"]) for row in rows
        ),
        "maximum_bed_q95_displacement_over_dp": max(
            float(row["bed_q95_displacement_over_dp"]) for row in rows
        ),
        "maximum_bed_max_displacement_over_dp": max(
            float(row["bed_max_displacement_over_dp"]) for row in rows
        ),
        "cases": rows,
    }


def collect(root: Path, pattern: str) -> dict[str, object]:
    """Read the latest complete dump in each matching dynamic-bed case."""
    rows = []
    for case in sorted(root.glob(pattern)):
        if not case.is_dir():
            continue
        rows.append(
            {
                "run_id": case.name,
                **bed_displacement_metrics(case, case.name),
            }
        )
    return summarize_rows(rows)


def parse_args() -> argparse.Namespace:
    """Parse dynamic-case root, glob and monitoring output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--pattern", default="paper1_dynamic_bed_*")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the partial dynamic-bed displacement monitor."""
    args = parse_args()
    report = collect(Path(args.root).resolve(), args.pattern)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
