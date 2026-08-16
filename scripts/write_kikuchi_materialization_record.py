#!/usr/bin/env python3
"""Write a path-correct record for a materialized Kikuchi benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_record(root: Path) -> dict[str, object]:
    """Validate generated inputs and return their materialization record."""
    bed_inputs = sorted(root.glob("kikuchi2015_bed_*/in.generate_bed"))
    transport_inputs = sorted(root.glob("kikuchi2015_disp_*/in.dispersion"))
    if len(bed_inputs) != 1 or len(transport_inputs) != 6:
        raise ValueError(
            "Corrected benchmark must contain one bed input and six transport inputs"
        )
    inputs = bed_inputs + transport_inputs
    for path in inputs:
        text = path.read_text(encoding="utf-8")
        if "rolling_friction kikuchi" not in text:
            raise ValueError(f"Kikuchi rolling model is missing from {path}")
        if "rolling_friction cdt" in text:
            raise ValueError(f"Retired CDT rolling model is present in {path}")
    return {
        "status": "materialized_not_started",
        "case_count": len(transport_inputs),
        "bed_case_count": len(bed_inputs),
        "rolling_model": "kikuchi",
        "profile_based_parameter_tuning_used": False,
        "inputs_sha256": {str(path.resolve()): sha256(path) for path in inputs},
    }


def main() -> None:
    """Write the strict JSON record beside the generated benchmark cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    record = build_record(root)
    output = root / "KIKUCHI_ROLLING_BENCHMARK_MATERIALIZED.json"
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
