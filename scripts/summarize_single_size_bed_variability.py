#!/usr/bin/env python3
"""Summarize one fine-particle size across independently packed beds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


STAGES = (
    "static route nominally passable",
    "entered packed section",
    "maximum depth >= 0.25 dp",
    "maximum depth >= 0.5 dp",
    "maximum depth >= 1 dp",
    "maximum depth >= 2 dp",
)
TRANSITIONS = (
    "passable static route -> entry",
    "entry -> 0.25 dp",
    "0.25 dp -> 0.5 dp",
    "0.5 dp -> 1 dp",
    "1 dp -> 2 dp",
)


def parse_bed(value: str) -> tuple[int, Path]:
    """Parse ``BED_SEED=stagewise_summary.json``."""
    try:
        raw_seed, raw_path = value.split("=", 1)
        seed = int(raw_seed)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("bed must use BED_SEED=summary.json") from exc
    if seed <= 0 or not raw_path:
        raise argparse.ArgumentTypeError("bed seed and summary path must be non-empty")
    return seed, Path(raw_path)


def extract_bed(
    seed: int, payload: dict[str, Any], target_df_over_dp: float
) -> dict[str, Any]:
    """Extract stage fractions and transition probabilities from one single-size bed."""
    runs = [
        (run_id, record)
        for run_id, record in payload.items()
        if isinstance(record, dict)
        and "stages" in record
        and "df_over_dp" in record
        and np.isclose(float(record["df_over_dp"]), target_df_over_dp)
    ]
    if len(runs) != 1:
        raise ValueError(f"Bed {seed} must contain exactly one particle-size run")
    run_id, record = runs[0]
    stage_values = {
        str(row["stage"]): float(row["fraction_of_supplied"])
        for row in record["stages"]
    }
    missing_stages = set(STAGES).difference(stage_values)
    transition_runs = payload.get("conditional_transitions", {}).get("runs", {})
    if run_id not in transition_runs:
        raise ValueError(f"Bed {seed} lacks transition probabilities for {run_id}")
    transition_values = {
        name: float(value["conditional_probability"])
        for name, value in transition_runs[run_id]["transitions"].items()
    }
    missing_transitions = set(TRANSITIONS).difference(transition_values)
    if missing_stages or missing_transitions:
        raise ValueError(
            f"Bed {seed} is incomplete: stages={sorted(missing_stages)}, "
            f"transitions={sorted(missing_transitions)}"
        )
    row: dict[str, Any] = {
        "bed_seed": seed,
        "run_id": run_id,
        "df_over_dp": float(record["df_over_dp"]),
        "supplied_count": int(record["supplied_count"]),
    }
    for index, stage in enumerate(STAGES):
        row[f"stage_{index}_fraction"] = stage_values[stage]
    for index, transition in enumerate(TRANSITIONS):
        row[f"transition_{index}_probability"] = transition_values[transition]
    return row


def summarize(
    specs: list[tuple[int, Path]], target_df_over_dp: float
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return per-bed values and descriptive variation across independent beds."""
    if len(specs) < 3 or len({seed for seed, _ in specs}) != len(specs):
        raise ValueError("At least three unique packed beds are required")
    rows = []
    for seed, path in specs:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(extract_bed(seed, payload, target_df_over_dp))
    frame = pd.DataFrame(rows).sort_values("bed_seed").reset_index(drop=True)
    if frame["df_over_dp"].nunique() != 1 or frame["supplied_count"].nunique() != 1:
        raise ValueError("All beds must use the same size ratio and supplied count")
    metric_columns = [
        column
        for column in frame.columns
        if column.endswith("_fraction") or column.endswith("_probability")
    ]
    metrics: dict[str, Any] = {}
    for column in metric_columns:
        values = frame[column].to_numpy(dtype=float)
        mean = float(np.mean(values))
        metrics[column] = {
            "mean": mean,
            "sample_sd": float(np.std(values, ddof=1)),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "relative_range_over_mean": (
                None if mean == 0.0 else float((np.max(values) - np.min(values)) / mean)
            ),
        }
    return frame, {
        "bed_count": len(frame),
        "bed_seeds": frame["bed_seed"].astype(int).tolist(),
        "df_over_dp": float(frame["df_over_dp"].iloc[0]),
        "supplied_count_per_bed": int(frame["supplied_count"].iloc[0]),
        "metrics": metrics,
        "scope": (
            "Descriptive variation across three independently packed beds for one "
            "particle size and one release realization per bed; no population-level "
            "inference is assigned."
        ),
    }


def main() -> int:
    """Write per-bed CSV and strict JSON summaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bed", action="append", required=True, type=parse_bed)
    parser.add_argument("--df-over-dp", type=float, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.df_over_dp <= 0.0:
        raise ValueError("--df-over-dp must be positive")
    frame, summary = summarize(args.bed, args.df_over_dp)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out_dir / "single_size_bed_variability.csv", index=False)
    (args.out_dir / "single_size_bed_variability.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(frame.to_string(index=False))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
