#!/usr/bin/env python3
"""Stress-test descriptor rankings over a bounded missing baseline outcome.

This is a precompletion diagnostic. It does not replace the missing terminal
trajectory and never emits a manuscript verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


METRICS = {
    "case_loocv": ("rmse_loocv_btc",),
    "held_out_size_level": ("held_out_size_level_cv", "rmse_btc"),
    "held_out_velocity_level": ("held_out_velocity_level_cv", "rmse_btc"),
}


def load_module(path: Path):
    """Load the deployed synthesis implementation."""
    spec = importlib.util.spec_from_file_location(
        "paper1_missing_case_synthesis", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load synthesis module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def nested_float(record: dict[str, Any], keys: tuple[str, ...]) -> float:
    """Read one nested finite metric."""
    value: Any = record
    for key in keys:
        value = value[key]
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"Non-finite metric at {keys}: {result}")
    return result


def validate_incomplete_grid(
    frame: pd.DataFrame,
    *,
    missing_size: float,
    missing_velocity: float,
) -> None:
    """Require an exact 5 x 5 grid with only the declared cell absent."""
    required = {
        "run_id",
        "df_over_dp",
        "gas_velocity_m_s",
        "outlet_count_at_0p04",
        "btc_at_0p04",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Baseline table lacks columns: {sorted(missing)}")
    if len(frame) != 24:
        raise ValueError(f"Expected 24 completed baseline rows, found {len(frame)}")
    sizes = sorted(float(value) for value in frame["df_over_dp"].unique())
    velocities = sorted(
        float(value) for value in frame["gas_velocity_m_s"].unique()
    )
    if len(sizes) != 5 or len(velocities) != 5:
        raise ValueError("Incomplete baseline must retain five size and velocity levels")
    observed = {
        (round(float(row.df_over_dp), 12), round(float(row.gas_velocity_m_s), 12))
        for row in frame.itertuples()
    }
    expected = {
        (round(size, 12), round(velocity, 12))
        for size in sizes
        for velocity in velocities
    }
    absent = expected.difference(observed)
    declared = {(round(missing_size, 12), round(missing_velocity, 12))}
    if absent != declared:
        raise ValueError(
            f"Absent grid cell {sorted(absent)} does not match declared {sorted(declared)}"
        )
    counts = pd.to_numeric(frame["outlet_count_at_0p04"], errors="raise")
    btc = pd.to_numeric(frame["btc_at_0p04"], errors="raise")
    if not np.allclose(btc, counts / 3000.0, rtol=0.0, atol=1.0e-15):
        raise ValueError("BTC is not exactly outlet_count / 3000")


def missing_row(
    frame: pd.DataFrame,
    *,
    missing_size: float,
    missing_velocity: float,
    outlet_count: int,
) -> pd.DataFrame:
    """Return the declared missing design cell."""
    row = {
        column: np.nan for column in frame.columns
    }
    row.update(
        {
            "run_id": "precompletion_missing_baseline_cell",
            "df_over_dp": float(missing_size),
            "gas_velocity_m_s": float(missing_velocity),
            "outlet_count_at_0p04": int(outlet_count),
            "btc_at_0p04": float(outlet_count / 3000.0),
        }
    )
    return pd.DataFrame([row], columns=frame.columns)


def rank_models(values: dict[str, float]) -> dict[str, int]:
    """Rank finite RMSE values, retaining exact numerical ties."""
    tolerance = max(1.0e-12, min(abs(value) for value in values.values()) * 1.0e-12)
    return {
        model: 1 + sum(
            other < value - tolerance for other in values.values()
        )
        for model, value in values.items()
    }


def contiguous_intervals(items: list[tuple[int, Any]]) -> list[dict[str, Any]]:
    """Compress consecutive integer counts sharing the same value."""
    if not items:
        return []
    ordered = sorted(items, key=lambda item: item[0])
    intervals: list[dict[str, Any]] = []
    start = previous = int(ordered[0][0])
    value = ordered[0][1]
    for raw_count, next_value in ordered[1:]:
        count = int(raw_count)
        if count == previous + 1 and next_value == value:
            previous = count
            continue
        intervals.append(
            {"count_min": start, "count_max": previous, "value": value}
        )
        start = previous = count
        value = next_value
    intervals.append({"count_min": start, "count_max": previous, "value": value})
    return intervals


def analyze(
    baseline: pd.DataFrame,
    synthesis: Any,
    *,
    missing_size: float,
    missing_velocity: float,
    candidate_counts: list[int],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Refit every predeclared baseline model for each candidate count."""
    validate_incomplete_grid(
        baseline,
        missing_size=missing_size,
        missing_velocity=missing_velocity,
    )
    if not candidate_counts:
        raise ValueError("At least one candidate outlet count is required")
    if min(candidate_counts) < 0 or max(candidate_counts) > 3000:
        raise ValueError("Candidate outlet counts must lie in [0, 3000]")
    rows: list[dict[str, Any]] = []
    ranking_orders: dict[str, list[tuple[str, ...]]] = {
        metric: [] for metric in METRICS
    }
    for count in candidate_counts:
        completed = pd.concat(
            [
                baseline.copy(),
                missing_row(
                    baseline,
                    missing_size=missing_size,
                    missing_velocity=missing_velocity,
                    outlet_count=count,
                ),
            ],
            ignore_index=True,
        )
        completed = synthesis.add_dimensionless_groups(completed)
        models = [
            synthesis.fit_and_loocv(completed, model_name)
            for model_name in synthesis.CANDIDATE_MODELS
        ]
        by_model = {str(model["model"]): model for model in models}
        for metric_name, key_path in METRICS.items():
            values = {
                model_name: nested_float(model, key_path)
                for model_name, model in by_model.items()
            }
            ranks = rank_models(values)
            order = tuple(
                sorted(values, key=lambda name: (values[name], name))
            )
            ranking_orders[metric_name].append(order)
            best = min(values.values())
            tolerance = max(1.0e-12, abs(best) * 1.0e-12)
            for model_name in synthesis.CANDIDATE_MODELS:
                value = values[model_name]
                rows.append(
                    {
                        "candidate_outlet_count": int(count),
                        "candidate_btc": float(count / 3000.0),
                        "metric": metric_name,
                        "model": model_name,
                        "rmse_btc": value,
                        "rank": int(ranks[model_name]),
                        "is_best": bool(value <= best + tolerance),
                        "relative_excess_over_best": float(
                            0.0
                            if value <= best + tolerance
                            else (value - best) / max(best, 1.0e-12)
                        ),
                    }
                )
    table = pd.DataFrame(rows)
    metrics: dict[str, Any] = {}
    for metric_name in METRICS:
        subset = table[table["metric"] == metric_name]
        force = subset[subset["model"] == "force_ratio_only"]
        best_by_count = (
            subset[subset["is_best"]]
            .groupby("candidate_outlet_count")["model"]
            .apply(lambda values: sorted(str(value) for value in values))
        )
        best_items = [
            (int(count), tuple(models))
            for count, models in best_by_count.items()
        ]
        force_by_count = force.sort_values("candidate_outlet_count")
        metrics[metric_name] = {
            "ranking_order_stable": len(set(ranking_orders[metric_name])) == 1,
            "distinct_ranking_orders": int(len(set(ranking_orders[metric_name]))),
            "best_model_sets": sorted(
                {tuple(values) for values in best_by_count.tolist()}
            ),
            "best_model_intervals": contiguous_intervals(best_items),
            "force_ratio_rank_min": int(force["rank"].min()),
            "force_ratio_rank_max": int(force["rank"].max()),
            "force_ratio_rank_intervals": contiguous_intervals(
                [
                    (int(row.candidate_outlet_count), int(row.rank))
                    for row in force_by_count.itertuples()
                ]
            ),
            "force_ratio_best_candidate_count": int(force["is_best"].sum()),
            "force_ratio_within_10pct_candidate_count": int(
                (force["relative_excess_over_best"] <= 0.10).sum()
            ),
            "force_ratio_within_10pct_intervals": contiguous_intervals(
                [
                    (
                        int(row.candidate_outlet_count),
                        bool(row.relative_excess_over_best <= 0.10),
                    )
                    for row in force_by_count.itertuples()
                ]
            ),
        }
    summary = {
        "schema_version": 1,
        "status": "precompletion_missing_case_sensitivity",
        "manuscript_claims_allowed": False,
        "scope": (
            "Bounded stress test over one unfinished baseline outcome. "
            "It does not replace the terminal trajectory, the two independent-bed "
            "transfer cases, or the four-mode final descriptor verdict."
        ),
        "completed_baseline_rows": int(len(baseline)),
        "missing_cell": {
            "df_over_dp": float(missing_size),
            "gas_velocity_m_s": float(missing_velocity),
        },
        "candidate_outlet_count_min": int(min(candidate_counts)),
        "candidate_outlet_count_max": int(max(candidate_counts)),
        "candidate_outlet_count_count": int(len(candidate_counts)),
        "completed_observed_outlet_count_max": int(
            pd.to_numeric(
                baseline["outlet_count_at_0p04"], errors="raise"
            ).max()
        ),
        "candidate_count_basis": "caller-specified exact integer scan",
        "metrics": metrics,
    }
    case_best_for_any_candidate = (
        metrics["case_loocv"]["force_ratio_best_candidate_count"] > 0
    )
    full_outcome_space = candidate_counts == list(range(3001))
    summary["force_ratio_case_loocv_best_for_any_candidate"] = bool(
        case_best_for_any_candidate
    )
    summary["uniform_winner_ruled_out_within_scan"] = bool(
        not case_best_for_any_candidate
    )
    summary["full_integer_outcome_space_scanned"] = bool(full_outcome_space)
    summary["uniform_winner_mathematically_ruled_out"] = bool(
        full_outcome_space and not case_best_for_any_candidate
    )
    summary["remaining_possible_final_verdicts"] = (
        [
            "competitive_not_uniform",
            "not_supported_as_robust_index",
        ]
        if full_outcome_space and not case_best_for_any_candidate
        else [
            "uniform_winner",
            "competitive_not_uniform",
            "not_supported_as_robust_index",
        ]
    )
    return table, summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-csv",
        required=True,
        help="24-row baseline CSV, or '-' to read CSV bytes from stdin.",
    )
    parser.add_argument("--synthesis-script", required=True, type=Path)
    parser.add_argument("--missing-size", type=float, default=0.0225)
    parser.add_argument("--missing-velocity", type=float, default=2.0)
    parser.add_argument(
        "--count-max",
        default="observed",
        help="'observed' or an inclusive integer upper bound.",
    )
    parser.add_argument("--out-csv", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    """Run the bounded missing-cell stress test."""
    args = parse_args()
    if args.baseline_csv == "-":
        raw = sys.stdin.buffer.read()
    else:
        raw = Path(args.baseline_csv).read_bytes()
    baseline = pd.read_csv(pd.io.common.BytesIO(raw))
    observed_max = int(
        pd.to_numeric(baseline["outlet_count_at_0p04"], errors="raise").max()
    )
    count_max = observed_max if args.count_max == "observed" else int(args.count_max)
    if count_max < 0 or count_max > 3000:
        raise ValueError("count-max must lie in [0, 3000]")
    candidate_counts = list(range(count_max + 1))
    synthesis_path = args.synthesis_script.resolve()
    synthesis = load_module(synthesis_path)
    table, summary = analyze(
        baseline,
        synthesis,
        missing_size=args.missing_size,
        missing_velocity=args.missing_velocity,
        candidate_counts=candidate_counts,
    )
    summary["candidate_count_basis"] = (
        "exact integer scan from zero through the maximum outlet count "
        "observed among the 24 completed baseline cells"
        if args.count_max == "observed"
        else "exact caller-specified integer scan"
    )
    summary["baseline_csv_sha256"] = hashlib.sha256(raw).hexdigest()
    summary["synthesis_script_sha256"] = hashlib.sha256(
        synthesis_path.read_bytes()
    ).hexdigest()
    summary["result_row_count"] = int(len(table))
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_csv, index=False)
    args.out_json.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
