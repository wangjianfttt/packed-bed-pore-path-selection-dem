#!/usr/bin/env python3
"""Evaluate the corrected three-case Kikuchi comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_CASES = {
    (3000, "frozen"),
    (3000, "dynamic"),
    (6000, "dynamic"),
}


def finite_le(value: object, limit: float) -> bool:
    """Return whether a scalar is finite and no greater than a limit."""

    number = float(value)
    return bool(np.isfinite(number) and number <= limit)


def finite_ge(value: object, limit: float) -> bool:
    """Return whether a scalar is finite and no smaller than a limit."""

    number = float(value)
    return bool(np.isfinite(number) and number >= limit)


def evaluate(
    manifest: pd.DataFrame,
    metrics: pd.DataFrame,
    sample_convergence: pd.DataFrame,
    bed_mode: pd.DataFrame,
    terminal: dict[str, object],
    *,
    experimental_nrmse_max: float = 0.20,
    experimental_correlation_min: float = 0.80,
    sample_nrmse_max: float = 0.10,
    sample_correlation_min: float = 0.90,
    collection_fraction_min: float = 0.95,
) -> dict[str, object]:
    """Return a bounded decision for the corrected dynamic-bed comparison."""

    observed_cases = set(
        zip(
            manifest["fine_particles"].astype(int),
            manifest["bed_mode"].astype(str),
        )
    )
    manifest_ok = bool(
        len(manifest) == 3
        and manifest["run_id"].nunique() == 3
        and observed_cases == EXPECTED_CASES
    )
    complete_metrics = metrics[metrics["status"].eq("complete")]
    metrics_ok = bool(
        len(metrics) == 3
        and len(complete_metrics) == 3
        and complete_metrics["feed_complete"].eq(True).all()
        and complete_metrics["post_feed_window_complete"].eq(True).all()
        and complete_metrics["thermo_atom_conservation_passed"].eq(True).all()
        and complete_metrics["unresolved_removed_without_crossing"].eq(0).all()
    )
    selected = metrics[
        metrics["fine_particles"].eq(6000)
        & metrics["bed_mode"].eq("dynamic")
    ]
    dynamic_result_ok = len(selected) == 1
    if dynamic_result_ok:
        selected_row = selected.iloc[0]
        experimental_nrmse = float(
            selected_row["rmse_normalized_by_experimental_range"]
        )
        experimental_correlation = float(selected_row["correlation"])
        collected_fraction = float(selected_row["crossing_fraction"])
    else:
        experimental_nrmse = float("nan")
        experimental_correlation = float("nan")
        collected_fraction = float("nan")
    experiment_ok = bool(
        dynamic_result_ok
        and finite_le(experimental_nrmse, experimental_nrmse_max)
        and finite_ge(experimental_correlation, experimental_correlation_min)
        and finite_ge(collected_fraction, collection_fraction_min)
    )

    convergence = sample_convergence[
        sample_convergence["fine_particles"].eq(3000)
    ]
    convergence_ok = len(convergence) == 1
    if convergence_ok:
        convergence_row = convergence.iloc[0]
        sample_nrmse = float(
            convergence_row["profile_rmse_normalized_by_reference_range"]
        )
        sample_correlation = float(convergence_row["profile_correlation"])
        convergence_ok = bool(
            finite_le(sample_nrmse, sample_nrmse_max)
            and finite_ge(sample_correlation, sample_correlation_min)
            and int(convergence_row["reference_value"]) == 6000
        )
    else:
        sample_nrmse = float("nan")
        sample_correlation = float("nan")

    bed_mode_available = bool(
        len(bed_mode) == 1
        and bed_mode.iloc[0]["reference_bed_mode"] == "frozen"
        and bed_mode.iloc[0]["candidate_bed_mode"] == "dynamic"
        and np.isfinite(
            float(
                bed_mode.iloc[0][
                    "profile_rmse_normalized_by_reference_range"
                ]
            )
        )
    )
    terminal_ok = terminal.get("status") == "terminal_complete"
    passed = bool(
        manifest_ok
        and metrics_ok
        and terminal_ok
        and experiment_ok
        and convergence_ok
        and bed_mode_available
    )
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "manifest_complete": manifest_ok,
        "three_cases_complete_and_count_conserving": metrics_ok,
        "terminal_collection_complete": terminal_ok,
        "dynamic_n6000_experiment_agreement_passed": experiment_ok,
        "dynamic_n3000_to_n6000_convergence_passed": convergence_ok,
        "frozen_dynamic_n3000_comparison_available": bed_mode_available,
        "dynamic_n6000_crossing_fraction": collected_fraction,
        "dynamic_n6000_experimental_nrmse": experimental_nrmse,
        "dynamic_n6000_experimental_correlation": experimental_correlation,
        "dynamic_n3000_to_n6000_nrmse": sample_nrmse,
        "dynamic_n3000_to_n6000_correlation": sample_correlation,
        "limits": {
            "minimum_crossing_fraction": collection_fraction_min,
            "maximum_experimental_nrmse": experimental_nrmse_max,
            "minimum_experimental_correlation": experimental_correlation_min,
            "maximum_sample_convergence_nrmse": sample_nrmse_max,
            "minimum_sample_convergence_correlation": sample_correlation_min,
        },
        "interpretation": (
            "A pass supports gravity/contact-driven radial dispersion for the "
            "corrected dynamic-bed setup. It does not validate the gas-swept BTC "
            "model or two-way gas-solid coupling."
        ),
    }


def main() -> int:
    """Load completed outputs, write the decision JSON, and return its status."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--analysis-dir", required=True)
    parser.add_argument("--terminal-decision", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    analysis = Path(args.analysis_dir).resolve()
    result = evaluate(
        pd.read_csv(args.manifest),
        pd.read_csv(analysis / "published_dispersion_validation_metrics.csv"),
        pd.read_csv(analysis / "published_dispersion_sample_size_convergence.csv"),
        pd.read_csv(analysis / "published_dispersion_bed_mode_sensitivity.csv"),
        json.loads(Path(args.terminal_decision).read_text(encoding="utf-8")),
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
