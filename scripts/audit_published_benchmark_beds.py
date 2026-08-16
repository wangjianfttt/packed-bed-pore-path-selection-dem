#!/usr/bin/env python3
"""Audit the three independently generated beds for the published benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_published_dispersion_benchmark import audit_benchmark_beds


def evaluate(table) -> dict[str, object]:
    """Evaluate predeclared bed bounds and between-realization comparability."""
    height = table["bed_height_m"]
    packing = table["bulk_packing_fraction"]
    height_relative_range = float((height.max() - height.min()) / height.mean())
    packing_relative_range = float(
        (packing.max() - packing.min()) / packing.mean()
    )
    rows_pass = (
        table["status"].eq("complete")
        & table["particle_count"].eq(813)
        & table["bed_height_m"].between(0.08, 0.12)
        & table["bulk_packing_fraction"].between(0.50, 0.66)
        & table["late_height_relative_range"].le(0.02)
    )
    passed = bool(
        len(table) == 3
        and rows_pass.all()
        and height_relative_range <= 0.02
        and packing_relative_range <= 0.02
    )
    return {
        "case_count": len(table),
        "passed_count": int(rows_pass.sum()),
        "particle_count_required": 813,
        "bed_height_bounds_m": [0.08, 0.12],
        "packing_fraction_bounds": [0.50, 0.66],
        "maximum_between_bed_relative_range": 0.02,
        "bed_height_relative_range": height_relative_range,
        "packing_fraction_relative_range": packing_relative_range,
        "all_three_benchmark_beds_passed": passed,
        "scope": (
            "Validates benchmark-bed realization stability and comparability; "
            "does not validate transport-profile agreement."
        ),
        "cases": table.to_dict(orient="records"),
    }


def parse_args() -> argparse.Namespace:
    """Parse benchmark root and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write benchmark-bed metrics and gate JSON."""
    args = parse_args()
    table = audit_benchmark_beds(Path(args.root).resolve(), [401, 501, 601])
    audit = evaluate(table)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "published_benchmark_bed_metrics.csv", index=False)
    (out / "published_benchmark_bed_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))
    return 0 if audit["all_three_benchmark_beds_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
