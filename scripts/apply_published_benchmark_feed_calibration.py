#!/usr/bin/env python3
"""Create a formal Kikuchi benchmark config from a passing feed audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def apply_calibration(base: dict, audit: dict, table: pd.DataFrame) -> dict:
    """Return a calibrated config only when the selected row is complete and passing."""
    if audit.get("passed") is not True:
        raise ValueError("Feed-rate calibration audit has not passed")
    multiplier = float(audit["recommended_rate_multiplier"])
    height = float(audit["recommended_feed_region_height_m"])
    selected = table[
        table["rate_multiplier"].astype(float).eq(multiplier)
        & table["feed_region_height_m"].astype(float).eq(height)
    ]
    if len(selected) != 1:
        raise ValueError("Recommended feed calibration row is not unique")
    row = selected.iloc[0]
    as_bool = lambda value: str(value).strip().lower() == "true"
    if not (
        as_bool(row["within_target_tolerance"])
        and as_bool(row["request_rate_realization_passed"])
        and as_bool(row["complete_3000_insertion"])
        and not as_bool(row["fatal_signature"])
    ):
        raise ValueError("Recommended feed calibration row is not eligible")
    result = yaml.safe_load(yaml.safe_dump(base))
    z_min = float(result["geometry"]["feed_z_min_m"])
    result["geometry"]["feed_z_max_m"] = z_min + height
    result["feeding"]["request_rate_multiplier"] = multiplier
    result["feeding"]["calibration_realized_mass_rate_kg_s"] = float(
        row["realized_mass_rate_kg_s"]
    )
    result["feeding"]["calibration_relative_error"] = float(
        row["relative_mass_rate_error"]
    )
    result["feeding"]["calibration_relative_requested_rate_loss"] = float(
        row["relative_requested_rate_loss"]
    )
    result["feeding"]["calibration_run_id"] = str(row["run_id"])
    return result


def parse_args() -> argparse.Namespace:
    """Parse base config, calibration evidence, and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--table", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Validate calibration evidence and write the formal YAML configuration."""
    args = parse_args()
    out = Path(args.out).resolve()
    calibrated = apply_calibration(
        yaml.safe_load(Path(args.base_config).read_text(encoding="utf-8")),
        json.loads(Path(args.audit).read_text(encoding="utf-8")),
        pd.read_csv(args.table),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(calibrated, sort_keys=False), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
