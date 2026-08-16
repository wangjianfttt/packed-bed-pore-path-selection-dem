#!/usr/bin/env python3
"""Audit one completed physical-only bed continuation with unchanged gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from analyze_bed_reequilibration_90gpa import analyze_case


def parse_args() -> argparse.Namespace:
    """Parse continuation case, configuration and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write a one-case terminal audit and return its gate status."""
    args = parse_args()
    record = analyze_case(
        Path(args.case_dir).resolve(),
        args.run_id,
        yaml.safe_load(Path(args.config).read_text(encoding="utf-8")),
    )
    result = {
        "case_count": 1,
        "passed_count": int(bool(record["passed"])),
        "all_requested_beds_passed": bool(record["passed"]),
        "cases": [record],
    }
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if record["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
