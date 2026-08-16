#!/usr/bin/env python3
"""Stress-test the descriptor verdict at one-particle count resolution."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    """Return one file digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_summary_float(value: object) -> float:
    """Round numerical summaries beyond any manuscript-relevant precision."""
    return round(float(value), 10)


def load_synthesis(path: Path):
    """Load the frozen model definitions and verdict function."""
    spec = importlib.util.spec_from_file_location("paper1_count_resolution", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_independent_cases(results: pd.DataFrame) -> pd.DataFrame:
    """Return the exact six b501/b601 transfer cases."""
    selected = results[
        results["bed_seed"].isin([501, 601])
        & results["df_over_dp"].isin([0.02, 0.0225, 0.025])
        & np.isclose(results["gas_velocity_m_s"], 2.0)
        & results["status"].eq("complete")
    ].copy()
    expected = {
        (bed, ratio)
        for bed in (501, 601)
        for ratio in (0.02, 0.0225, 0.025)
    }
    realized = {
        (int(row.bed_seed), float(row.df_over_dp))
        for row in selected.itertuples()
    }
    if len(selected) != 6 or realized != expected:
        raise ValueError("Independent-bed transfer design is incomplete")
    return selected.rename(
        columns={"outlet_count_final": "outlet_count_at_0p04"}
    )


def validate_baseline(baseline: pd.DataFrame) -> None:
    """Require the exact complete 5 x 5 count matrix."""
    required = {
        "run_id",
        "df_over_dp",
        "gas_velocity_m_s",
        "outlet_count_at_0p04",
        "btc_at_0p04",
    }
    missing = required.difference(baseline.columns)
    if missing:
        raise ValueError(f"Baseline lacks columns: {sorted(missing)}")
    if len(baseline) != 25:
        raise ValueError("Count-resolution analysis requires 25 baseline cases")
    counts = pd.to_numeric(
        baseline["outlet_count_at_0p04"], errors="raise"
    ).to_numpy(dtype=float)
    if not np.equal(counts, np.round(counts)).all():
        raise ValueError("Baseline outlet counts are not integers")
    if np.any(counts < 0) or np.any(counts > 3000):
        raise ValueError("Baseline outlet counts lie outside [0, 3000]")
    btc = pd.to_numeric(baseline["btc_at_0p04"], errors="raise").to_numpy()
    if not np.allclose(btc, counts / 3000.0, rtol=0.0, atol=1.0e-15):
        raise ValueError("Baseline BTC does not equal outlet count / 3000")
    grid = {
        (float(row.df_over_dp), float(row.gas_velocity_m_s))
        for row in baseline.itertuples()
    }
    expected = {
        (ratio, velocity)
        for ratio in (0.0175, 0.02, 0.0225, 0.025, 0.03)
        for velocity in (1.0, 1.5, 2.0, 2.5, 3.0)
    }
    if grid != expected:
        raise ValueError("Baseline is not the frozen 5 x 5 design")


def fit_verdict(
    synthesis,
    baseline: pd.DataFrame,
    independent: pd.DataFrame,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Refit all seven models and evaluate the four frozen modes."""
    models = [
        synthesis.fit_and_loocv(baseline, name)
        for name in synthesis.CANDIDATE_MODELS
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for model in models:
            model["independent_packing_transfer"] = (
                synthesis.evaluate_independent_packing_transfer(
                    independent, model
                )
            )
    return models, synthesis.descriptor_robustness_verdict(models)


def analyze(
    baseline_path: Path,
    results_path: Path,
    synthesis_script: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Enumerate every legal single-cell, one-particle count perturbation."""
    synthesis = load_synthesis(synthesis_script)
    baseline = pd.read_csv(baseline_path)
    results = pd.read_csv(results_path)
    validate_baseline(baseline)
    independent = select_independent_cases(results)
    _, nominal = fit_verdict(synthesis, baseline, independent)

    records: list[dict[str, object]] = []
    for index, case in baseline.iterrows():
        original_count = int(case["outlet_count_at_0p04"])
        deltas = []
        if original_count > 0:
            deltas.append(-1)
        if original_count < 3000:
            deltas.append(1)
        for delta in deltas:
            perturbed = baseline.copy()
            perturbed_count = original_count + delta
            perturbed.loc[index, "outlet_count_at_0p04"] = perturbed_count
            perturbed.loc[index, "btc_at_0p04"] = perturbed_count / 3000.0
            _, verdict = fit_verdict(synthesis, perturbed, independent)
            row: dict[str, object] = {
                "run_id": str(case["run_id"]),
                "df_over_dp": float(case["df_over_dp"]),
                "gas_velocity_m_s": float(case["gas_velocity_m_s"]),
                "original_outlet_count": original_count,
                "count_delta": delta,
                "perturbed_outlet_count": perturbed_count,
                "verdict": str(verdict["verdict"]),
            }
            for mode, values in verdict["modes"].items():
                row[f"{mode}_force_ratio_rank"] = int(
                    values["force_ratio_rank"]
                )
                row[f"{mode}_force_ratio_relative_excess"] = float(
                    values["relative_excess_over_best"]
                )
                row[f"{mode}_best_models"] = "|".join(values["best_models"])
            records.append(row)

    table = pd.DataFrame(records)
    rank_columns = [
        column for column in table if column.endswith("_force_ratio_rank")
    ]
    excess_columns = [
        column
        for column in table
        if column.endswith("_force_ratio_relative_excess")
    ]
    summary = {
        "schema_version": 1,
        "status": "complete_single_cell_one_particle_resolution_stress_test",
        "manuscript_claims_allowed": False,
        "scope": (
            "Deterministic numerical-resolution stress test. Each scenario "
            "changes one case by exactly one outlet particle and refits all "
            "models. It is not a confidence interval, bootstrap or assumption "
            "that particles are statistically independent."
        ),
        "baseline_case_count": 25,
        "supplied_particles_per_case": 3000,
        "baseline_zero_count_cases": int(
            (baseline["outlet_count_at_0p04"] == 0).sum()
        ),
        "baseline_nonzero_count_cases": int(
            (baseline["outlet_count_at_0p04"] > 0).sum()
        ),
        "scenario_count": int(len(table)),
        "nominal_verdict": str(nominal["verdict"]),
        "scenario_verdict_counts": {
            str(key): int(value)
            for key, value in table["verdict"].value_counts().items()
        },
        "all_scenarios_preserve_nominal_verdict": bool(
            table["verdict"].eq(nominal["verdict"]).all()
        ),
        "force_ratio_rank_ranges": {
            column.removesuffix("_force_ratio_rank"): {
                "min": int(table[column].min()),
                "max": int(table[column].max()),
            }
            for column in rank_columns
        },
        "force_ratio_relative_excess_ranges": {
            column.removesuffix("_force_ratio_relative_excess"): {
                "min": stable_summary_float(table[column].min()),
                "max": stable_summary_float(table[column].max()),
            }
            for column in excess_columns
        },
        "minimum_case_loocv_relative_excess": stable_summary_float(
            table["case_loocv_force_ratio_relative_excess"].min()
        ),
        "competitive_relative_excess_limit": stable_summary_float(
            nominal["competitive_excess_rmse_limit"]
        ),
        "sources_sha256": {
            "baseline": sha256(baseline_path),
            "completed_results": sha256(results_path),
            "synthesis_script": sha256(synthesis_script),
        },
        "result_row_count": int(len(table)),
    }
    return table, summary


def parse_args() -> argparse.Namespace:
    """Parse explicit inputs and outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--completed-results", required=True)
    parser.add_argument("--synthesis-script", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    return parser.parse_args()


def main() -> int:
    """Run and save the resolution stress test."""
    args = parse_args()
    table, summary = analyze(
        Path(args.baseline),
        Path(args.completed_results),
        Path(args.synthesis_script),
    )
    out_csv = Path(args.out_csv)
    out_json = Path(args.out_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    out_json.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
