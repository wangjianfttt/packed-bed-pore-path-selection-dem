#!/usr/bin/env python3
"""Verify the observation-window/count-level figure against its source tables."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SEEDS = {401, 501, 601}
WINDOWS_S = [0.04, 0.08, 0.12]
LEVEL_COLUMNS = (
    "first_btc_0p005_s",
    "first_btc_0p01_s",
    "first_btc_0p02_s",
)


def sha256(path: Path) -> str:
    """Return one file's SHA-256 digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_window_table(path: Path) -> pd.DataFrame:
    """Require three release realizations at all three declared horizons."""
    frame = pd.read_csv(path)
    required = {"release_seed", "window_s", "btc"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Observation-window table lacks columns: {sorted(missing)}")
    if len(frame) != 9:
        raise ValueError("Observation-window table must contain nine states")
    frame = frame.copy()
    frame["release_seed"] = pd.to_numeric(
        frame["release_seed"], errors="raise"
    ).astype(int)
    frame["window_s"] = pd.to_numeric(frame["window_s"], errors="raise")
    frame["btc"] = pd.to_numeric(frame["btc"], errors="raise")
    if set(frame["release_seed"]) != SEEDS:
        raise ValueError("Unexpected observation-window release realizations")
    for seed, group in frame.groupby("release_seed"):
        values = sorted(group["window_s"].tolist())
        if not np.allclose(values, WINDOWS_S, atol=1.0e-12, rtol=0.0):
            raise ValueError(f"Release realization {seed} lacks a declared horizon")
    if not np.isfinite(frame["btc"]).all() or not frame["btc"].between(0.0, 1.0).all():
        raise ValueError("Observation-window BTC values must be finite fractions")
    return frame


def validate_criterion_table(path: Path) -> pd.DataFrame:
    """Require count closure, saved-frame brackets, and explicit censoring."""
    frame = pd.read_csv(path)
    required = {"release_seed", "observation_time_s"}
    for column in LEVEL_COLUMNS:
        prefix = column[:-2]
        required.update(
            {
                column,
                f"{prefix}_interval_lower_s",
                f"{prefix}_interval_upper_s",
                f"{prefix}_interval_width_s",
            }
        )
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Criterion table lacks columns: {sorted(missing)}")
    if len(frame) != 3:
        raise ValueError("Criterion table must contain three release realizations")
    frame = frame.copy()
    frame["release_seed"] = pd.to_numeric(
        frame["release_seed"], errors="raise"
    ).astype(int)
    if set(frame["release_seed"]) != SEEDS:
        raise ValueError("Unexpected criterion release realizations")
    observation = pd.to_numeric(frame["observation_time_s"], errors="raise")
    if not np.allclose(observation, 0.12, atol=1.0e-12, rtol=0.0):
        raise ValueError("Count-level sensitivity must use the common 0.12 s horizon")

    for _, row in frame.iterrows():
        endpoint = float(row["observation_time_s"])
        for column in LEVEL_COLUMNS:
            prefix = column[:-2]
            value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
            lower = pd.to_numeric(
                pd.Series([row[f"{prefix}_interval_lower_s"]]), errors="coerce"
            ).iloc[0]
            upper = pd.to_numeric(
                pd.Series([row[f"{prefix}_interval_upper_s"]]), errors="coerce"
            ).iloc[0]
            width = pd.to_numeric(
                pd.Series([row[f"{prefix}_interval_width_s"]]), errors="coerce"
            ).iloc[0]
            if np.isfinite(value):
                if not (
                    np.isfinite(lower)
                    and np.isfinite(upper)
                    and np.isfinite(width)
                    and 0.0 <= lower < upper <= endpoint + 1.0e-12
                    and np.isclose(value, upper, atol=1.0e-12, rtol=0.0)
                    and np.isclose(width, upper - lower, atol=1.0e-12, rtol=0.0)
                ):
                    raise ValueError(f"{column} lacks a valid saved-frame bracket")
            elif any(np.isfinite(item) for item in (lower, upper, width)):
                raise ValueError(
                    f"{column} is right-censored but retains attainment bounds"
                )
    return frame


def validate_binding(evidence_dir: Path) -> dict[str, object]:
    """Validate both tables, four renders, and the recorded hashes."""
    evidence_dir = evidence_dir.resolve()
    tables = evidence_dir / "tables"
    figures = evidence_dir / "figures"
    inputs = {
        "observation_window_realizations": (
            tables / "open_outlet_observation_window_realizations.csv"
        ),
        "criterion_sensitivity": tables / "open_outlet_criterion_sensitivity.csv",
    }
    outputs = {
        suffix: figures / f"open_outlet_reporting_sensitivity.{suffix}"
        for suffix in ("pdf", "eps", "tiff", "png")
    }
    metadata_path = figures / "open_outlet_reporting_sensitivity_figure.json"
    for path in (*inputs.values(), *outputs.values(), metadata_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    window = validate_window_table(inputs["observation_window_realizations"])
    criterion = validate_criterion_table(inputs["criterion_sensitivity"])
    if set(window["release_seed"]) != set(criterion["release_seed"]):
        raise ValueError("Window and criterion release realizations differ")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_input_hashes = {
        name: {"path": str(path), "sha256": sha256(path)}
        for name, path in inputs.items()
    }
    expected_output_hashes = {
        name: sha256(path) for name, path in outputs.items()
    }
    recorded_inputs = metadata.get("input_sha256", {})
    recorded_outputs = metadata.get("output_sha256", {})
    input_hashes_match = set(recorded_inputs) == set(expected_input_hashes) and all(
        isinstance(recorded_inputs[name], dict)
        and Path(str(recorded_inputs[name].get("path", ""))).name == inputs[name].name
        and str(recorded_inputs[name].get("sha256", "")) == sha256(inputs[name])
        for name in inputs
    )
    output_hashes_match = set(expected_output_hashes).issubset(recorded_outputs) and all(
        (
            str(recorded_outputs[name].get("sha256", ""))
            if isinstance(recorded_outputs[name], dict)
            else str(recorded_outputs[name])
        )
        == expected_output_hashes[name]
        for name in expected_output_hashes
    )
    if (
        metadata.get("schema_version") not in {2, 3}
        or metadata.get("status") != "complete"
        or metadata.get("panel_count") != 2
        or metadata.get("release_realization_count") != 3
        or metadata.get("observation_windows_s") != WINDOWS_S
        or metadata.get("count_based_btc_reporting_levels")
        != [0.005, 0.01, 0.02]
        or not np.isclose(
            float(metadata.get("criterion_observation_window_s", np.nan)),
            0.12,
            atol=1.0e-12,
            rtol=0.0,
        )
        or int(metadata.get("supplied_particles_per_realization", 0)) != 3000
        or metadata.get("all_insertions_complete") is not True
        or metadata.get("final_btc_unique_count_closure") is not True
        or metadata.get("saved_frame_interval_censoring_complete") is not True
        or metadata.get("first_attainment_intervals_explicit") is not True
        or metadata.get("right_censoring_explicit") is not True
        or not input_hashes_match
        or not output_hashes_match
        or "not physical critical thresholds" not in str(metadata.get("scope", ""))
    ):
        raise ValueError("Reporting-sensitivity metadata is not bound to final inputs")

    return {
        "schema_version": 1,
        "status": "verified_reporting_sensitivity_figure",
        "release_realizations": sorted(SEEDS),
        "observation_windows_s": WINDOWS_S,
        "count_based_btc_reporting_levels": [0.005, 0.01, 0.02],
        "input_sha256": expected_input_hashes,
        "output_sha256": expected_output_hashes,
        "metadata_path": str(metadata_path),
        "metadata_sha256": sha256(metadata_path),
        "scope": (
            "Source and render integrity for finite-window count-based reporting "
            "sensitivity; reporting levels are not physical critical thresholds."
        ),
    }


def main() -> int:
    """Validate one reporting-sensitivity figure and optionally save the result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        help="Optional binding-record output. Omit for a read-only validation.",
    )
    args = parser.parse_args()
    result = validate_binding(args.evidence_dir)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
