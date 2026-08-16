#!/usr/bin/env python3
"""Audit realized feed rates in Kikuchi benchmark calibration cases."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd


DT_S = 1.0e-8
INSERTION_PATTERN = re.compile(
    r"INFO: Particle insertion insert_fine: inserted\s+(\d+) particle templates.*?at step\s+(\d+)"
)
TOTAL_PATTERN = re.compile(r"a total of\s+(\d+) particle templates")
FATAL_PATTERN = re.compile(
    r"(?m)^\s*(?:ERROR(?:\s+on proc|:)|Lost atoms:|MPI_ABORT|Segmentation fault|Killed\b)",
    re.I,
)


def parse_insertion_log(case_dir: Path) -> dict[str, int | bool]:
    """Return final cumulative insertion count and step from solver logs."""
    stdout_text = "\n".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in sorted(case_dir.glob("*stdout*.log"))
    )
    all_log_text = "\n".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for pattern in ("*stdout*.log", "*stderr*.log", "log.liggghts")
        for path in sorted(case_dir.glob(pattern))
    )
    insertions = [
        (int(count), int(step)) for count, step in INSERTION_PATTERN.findall(stdout_text)
    ]
    totals = [int(value) for value in TOTAL_PATTERN.findall(stdout_text)]
    if not insertions or not totals:
        raise ValueError(f"Missing insertion records in {case_dir}")
    return {
        "final_insertion_step": max(step for _, step in insertions),
        "inserted_count": max(totals),
        "fatal_signature": bool(FATAL_PATTERN.search(all_log_text)),
    }


def analyze(root: Path, manifest: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict]:
    """Compute realized particle and mass rates for all calibration cases."""
    radius = float(config["fine_particle_radius_m"])
    density = float(config["fine_particle_density_kg_m3"])
    mass = 4.0 * math.pi * radius**3 * density / 3.0
    target = float(config["target_mass_rate_kg_s"])
    limit = float(config["acceptance"]["maximum_relative_realized_mass_rate_error"])
    request_loss_limit = float(
        config["acceptance"]["maximum_relative_requested_rate_loss"]
    )
    rows = []
    for record in manifest.to_dict(orient="records"):
        parsed = parse_insertion_log(root / str(record["run_id"]))
        duration = int(parsed["final_insertion_step"]) * DT_S
        count = int(parsed["inserted_count"])
        particle_rate = count / duration
        mass_rate = particle_rate * mass
        relative_error = abs(mass_rate - target) / target
        requested_rate = float(record["requested_particle_rate_s"])
        relative_requested_rate_loss = abs(particle_rate - requested_rate) / requested_rate
        rows.append(
            {
                **record,
                **parsed,
                "realized_feed_duration_s": duration,
                "realized_particle_rate_s": particle_rate,
                "realized_mass_rate_kg_s": mass_rate,
                "relative_mass_rate_error": relative_error,
                "relative_requested_rate_loss": relative_requested_rate_loss,
                "request_rate_realization_passed": bool(
                    relative_requested_rate_loss <= request_loss_limit
                ),
                "within_target_tolerance": bool(relative_error <= limit),
                "complete_3000_insertion": count == 3000,
            }
        )
    frame = pd.DataFrame(rows)
    eligible = frame[
        (frame["within_target_tolerance"])
        & (frame["request_rate_realization_passed"])
        & (frame["complete_3000_insertion"])
        & (~frame["fatal_signature"])
    ]
    recommended = (
        None if eligible.empty else eligible.sort_values("relative_mass_rate_error").iloc[0]
    )
    audit = {
        "target_mass_rate_kg_s": target,
        "maximum_relative_error": limit,
        "maximum_relative_requested_rate_loss": request_loss_limit,
        "case_count": len(frame),
        "eligible_case_count": len(eligible),
        "recommended_rate_multiplier": (
            None if recommended is None else float(recommended["rate_multiplier"])
        ),
        "recommended_feed_region_height_m": (
            None if recommended is None else float(recommended["feed_region_height_m"])
        ),
        "recommended_realized_mass_rate_kg_s": (
            None if recommended is None else float(recommended["realized_mass_rate_kg_s"])
        ),
        "recommended_relative_mass_rate_error": (
            None if recommended is None else float(recommended["relative_mass_rate_error"])
        ),
        "recommended_relative_requested_rate_loss": (
            None
            if recommended is None
            else float(recommended["relative_requested_rate_loss"])
        ),
        "passed": not eligible.empty,
        "source_boundary": "The source article reports the experimental mass rate but not its DEM insertion rate or algorithm.",
    }
    return frame, audit


def parse_args() -> argparse.Namespace:
    """Parse calibration root, manifest, configuration, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write feed-rate calibration table and audit JSON."""
    import yaml

    args = parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frame, audit = analyze(
        Path(args.root).resolve(),
        pd.read_csv(Path(args.manifest).resolve()),
        yaml.safe_load(Path(args.config).read_text(encoding="utf-8")),
    )
    frame.to_csv(out / "feed_rate_calibration.csv", index=False)
    (out / "feed_rate_calibration_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))
    return 0 if audit["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
