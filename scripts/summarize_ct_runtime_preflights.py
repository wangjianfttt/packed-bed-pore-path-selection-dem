#!/usr/bin/env python3
"""Summarize clean-bed CT scalability runs without promoting scientific claims."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = (
    "porosity",
    "connected_void_volume_fraction",
    "connected_fraction_of_void",
)


def summarize(paths: list[Path]) -> tuple[pd.DataFrame, dict[str, object]]:
    """Validate compatible preflights and return a finest-grid error table."""
    if len(paths) < 2:
        raise ValueError("At least two CT preflight files are required")
    records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if any(record.get("status") != "complete" for record in records):
        raise ValueError("Every CT preflight must be complete")
    if any(record.get("reaches_outlet") is not True for record in records):
        raise ValueError("Every clean-bed preflight must reach the outlet")
    hashes = {str(record.get("bed_data_sha256")) for record in records}
    domains = {tuple(record.get("physical_domain_m", [])) for record in records}
    if len(hashes) != 1 or len(domains) != 1:
        raise ValueError("CT preflights do not share one bed hash and physical domain")
    frame = pd.DataFrame(records).sort_values("voxel_size_m", ascending=False)
    if frame["voxel_size_m"].duplicated().any():
        raise ValueError("CT preflight voxel sizes must be unique")
    finest = frame.iloc[-1]
    for metric in METRICS:
        values = pd.to_numeric(frame[metric], errors="raise")
        frame[f"absolute_error_vs_finest_{metric}"] = np.abs(
            values - float(finest[metric])
        )
    summary = {
        "schema_version": 1,
        "status": "computational_preflight",
        "interpretation_scope": (
            "clean-bed grid/runtime check only; loaded CT convergence remains required"
        ),
        "bed_data_sha256": next(iter(hashes)),
        "physical_domain_m": list(next(iter(domains))),
        "resolutions": int(len(frame)),
        "finest_voxel_size_m": float(finest["voxel_size_m"]),
        "maximum_peak_rss_bytes": int(frame["peak_rss_after_bytes"].max()),
        "maximum_total_wall_seconds": float(frame["total_wall_seconds"].max()),
        "maximum_absolute_error_vs_finest": {
            metric: float(frame[f"absolute_error_vs_finest_{metric}"].max())
            for metric in METRICS
        },
    }
    return frame, summary


def parse_args() -> argparse.Namespace:
    """Parse preflight input files and CSV/JSON output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the validated clean-bed CT preflight summary."""
    args = parse_args()
    frame, summary = summarize([Path(value).resolve() for value in args.inputs])
    csv_path = Path(args.out_csv).resolve()
    json_path = Path(args.out_json).resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
