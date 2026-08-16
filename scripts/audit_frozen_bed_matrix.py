#!/usr/bin/env python3
"""Apply exact frozen-bed immutability checks to every formal transport run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from audit_frozen_bed_immutability import audit_case


def parse_args() -> argparse.Namespace:
    """Parse project root, run manifest, and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def audit_matrix(project: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    """Return one exact immutability row for every materialized run."""
    selected = manifest[manifest["status"] == "materialized"]
    rows = []
    for record in selected.to_dict(orient="records"):
        result = audit_case(project / str(record["case_dir"]), expected_bed=10_000)
        rows.append({"run_id": record["run_id"], **result})
    return pd.DataFrame(rows)


def main() -> int:
    """Write per-case and aggregate matrix audits."""
    args = parse_args()
    frame = audit_matrix(
        Path(args.project_root).resolve(), pd.read_csv(Path(args.manifest).resolve())
    )
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "frozen_bed_immutability_matrix.csv", index=False)
    all_passed = bool(len(frame) == 35 and frame["exact_bed_immutability_passed"].all())
    summary = {
        "case_count": len(frame),
        "passed_case_count": int(frame["exact_bed_immutability_passed"].sum()),
        "maximum_bed_displacement_m": float(frame["maximum_bed_displacement_m"].max()),
        "maximum_bed_speed_m_s": float(frame["maximum_bed_speed_m_s"].max()),
        "all_cases_exactly_immutable": all_passed,
    }
    (out_dir / "frozen_bed_immutability_matrix.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
