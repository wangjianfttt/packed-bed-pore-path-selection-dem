#!/usr/bin/env python3
"""Generate a reproducible report for partial common-horizon model comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


CONDITIONS = ("low_drive", "central", "high_drive")
MODELS = {"Dynamic bed", "Finite-Re drag", "Full-vector Stokes"}
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one local result file."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_condition_status(root: Path, condition: str) -> dict[str, Any]:
    """Verify one shared-time condition and its four recorded input dumps."""

    path = root / condition / "common_horizon_status.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing common-horizon status: {path}")
    status = json.loads(path.read_text(encoding="utf-8"))
    if status.get("status") != "partial_common_horizon_diagnostic":
        raise ValueError(f"Unexpected status for {condition}: {status.get('status')!r}")
    if status.get("eligible_for_manuscript_terminal_claim") is not False:
        raise ValueError(f"{condition} is not explicitly excluded from terminal claims")
    inputs = status.get("input_dumps")
    expected_inputs = {"Axial Stokes", *MODELS}
    if not isinstance(inputs, dict) or set(inputs) != expected_inputs:
        raise ValueError(f"{condition} must record the four model input dumps")
    for model, record in inputs.items():
        if not isinstance(record, dict) or not SHA256_PATTERN.fullmatch(
            str(record.get("sha256", ""))
        ):
            raise ValueError(f"{condition}/{model} lacks a valid dump SHA-256")
        if not str(record.get("path", "")).startswith("/"):
            raise ValueError(f"{condition}/{model} dump path is not absolute")
    return status


def verify_matrix(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify the nine-row scale-separation matrix and its partial status."""

    combined = root / "combined"
    matrix_path = combined / "common_horizon_model_form_matrix.csv"
    status_path = combined / "common_horizon_model_form_matrix_status.json"
    if not matrix_path.is_file() or not status_path.is_file():
        raise FileNotFoundError(f"Missing combined common-horizon outputs in {combined}")
    matrix = pd.read_csv(matrix_path)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("status") != "partial_multi_condition_common_horizon_diagnostic":
        raise ValueError("Combined common-horizon status is not partial diagnostic")
    if status.get("eligible_for_manuscript_terminal_claim") is not False:
        raise ValueError("Combined result is not excluded from terminal claims")
    if len(matrix) != 9 or set(matrix["candidate_model"].astype(str)) != MODELS:
        raise ValueError("Combined matrix must contain three models at three conditions")
    if not (pd.to_numeric(matrix["paired_particle_count"]) == 3000).all():
        raise ValueError("Every comparison must contain 3,000 paired particle IDs")
    if not (
        (pd.to_numeric(matrix["reference_only_particle_count"]) == 0).all()
        and (pd.to_numeric(matrix["candidate_only_particle_count"]) == 0).all()
    ):
        raise ValueError("Common-horizon comparison contains unmatched particle IDs")
    ratio = pd.to_numeric(matrix["paired_axial_to_ensemble_separation_ratio"])
    if not (ratio > 1.0).all():
        raise ValueError("Not every paired axial separation exceeds the ensemble distance")
    if int(status.get("paired_axial_exceeds_ensemble_count", -1)) != len(matrix):
        raise ValueError("Combined status and matrix disagree on scale separation")
    return matrix, status


def bounds(frame: pd.DataFrame, column: str) -> tuple[float, float]:
    """Return finite minimum and maximum values for one required metric."""

    values = pd.to_numeric(frame[column], errors="raise")
    if values.isna().any():
        raise ValueError(f"Metric {column} contains undefined values")
    return float(values.min()), float(values.max())


def build_report(root: Path) -> tuple[str, dict[str, Any]]:
    """Verify all inputs and render the deterministic Markdown report text."""

    condition_status = {
        condition: verify_condition_status(root, condition) for condition in CONDITIONS
    }
    matrix, combined_status = verify_matrix(root)
    ensemble = bounds(matrix, "axial_wasserstein_over_dp")
    paired_axial = bounds(matrix, "absolute_axial_difference_over_dp_median")
    paired_transverse = bounds(matrix, "lateral_separation_over_dp_median")
    paired_ratio = bounds(matrix, "paired_axial_to_ensemble_separation_ratio")
    transverse_ratio = bounds(matrix, "paired_transverse_to_axial_separation_ratio")
    maximum_q90 = float(pd.to_numeric(matrix["lateral_separation_over_dp_q90"]).max())
    elapsed = {
        condition: float(status["elapsed_time_s"])
        for condition, status in condition_status.items()
    }
    steps = {
        condition: int(status["timestep"])
        for condition, status in condition_status.items()
    }

    report = f"""# Common-horizon model-form comparison (partial result)

## Purpose

This analysis compares the same 3,000 fine-particle IDs under axial Stokes,
finite-Re drag, full-vector Stokes and dynamic-bed treatments. Each comparison
uses an exactly shared saved timestep within one physical condition. It tests
whether similar ensemble clouds can conceal model-sensitive particle paths.

## Data status

- Conditions `(d_f/d_p, u_g)=(0.025,1.0)` and `(0.0225,2.0)` are compared at
  {steps['low_drive']:,} steps, corresponding to {elapsed['low_drive']:.5f} s.
- Condition `(0.0175,3.0)` is compared at {steps['high_drive']:,} steps,
  corresponding to {elapsed['high_drive']:.5f} s.
- All nine model-to-reference comparisons contain 3,000 matched particle IDs,
  with no reference-only or candidate-only IDs.
- The 12 selected input dumps are recorded by absolute path and SHA-256 in the
  three `common_horizon_status.json` files.

## Quantitative observation

Across the nine comparisons, the ensemble axial Wasserstein distance is
{ensemble[0]:.4f}--{ensemble[1]:.4f} bed-particle diameters. The median same-ID
axial separation spans {paired_axial[0]:.4f}--{paired_axial[1]:.4f} diameters.
The median transverse separation spans
{paired_transverse[0]:.4f}--{paired_transverse[1]:.4f} diameters. The 90th
percentile of transverse
separation reaches {maximum_q90:.4f} diameters. In all nine comparisons, the
median same-ID axial separation exceeds the ensemble axial Wasserstein
distance; their ratio ranges from {paired_ratio[0]:.2f} to {paired_ratio[1]:.2f}.

The result shows a scale separation between cloud-level similarity and
particle-level path divergence. A small shift in the cumulative axial cloud
does not imply that individual particles follow similar pore-throat sequences.
Transverse path selection is at least as model-sensitive as axial migration:
the median transverse-to-axial separation ratio spans
{transverse_ratio[0]:.2f}--{transverse_ratio[1]:.2f}.

## Interpretation boundary

This is an intermediate mechanism diagnostic, not a terminal model-selection
result. The high-drive condition has a shorter shared observation time than the
other two conditions, so cross-condition ranking is descriptive only. No
terminal BTC, RMST or model-bias claim is released from this result. The final
paper comparison requires all matched trajectories at the predeclared 0.04 s
window.

## Outputs

- `results/partial/common_horizon_model_form_20260721/combined/common_horizon_model_form_matrix.csv`
- `results/partial/common_horizon_model_form_20260721/combined/common_horizon_model_form_matrix_status.json`
- `results/partial/common_horizon_model_form_20260721/combined/common_horizon_model_form_matrix.pdf`
- `results/partial/common_horizon_model_form_20260721/combined/common_horizon_model_form_matrix.eps`
- `results/partial/common_horizon_model_form_20260721/combined/common_horizon_model_form_matrix.png`

The 500 dpi TIFF files remain on the remote workstation under the corresponding
`results/partial/common_horizon_model_form_20260721` directory.
"""
    provenance = {
        "schema_version": 1,
        "status": "verified_partial_common_horizon_report",
        "eligible_for_manuscript_terminal_claim": False,
        "condition_count": len(condition_status),
        "comparison_count": len(matrix),
        "recorded_input_dump_count": sum(
            len(status["input_dumps"]) for status in condition_status.values()
        ),
        "matrix_sha256": sha256(
            root / "combined" / "common_horizon_model_form_matrix.csv"
        ),
        "combined_status_sha256": sha256(
            root / "combined" / "common_horizon_model_form_matrix_status.json"
        ),
        "combined_status": combined_status["status"],
    }
    return report, provenance


def write_report(root: Path, out: Path, provenance_out: Path) -> dict[str, Any]:
    """Verify the partial analysis and write its report and provenance record."""

    report, provenance = build_report(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    provenance_out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    provenance = {**provenance, "report_sha256": sha256(out)}
    provenance_out.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return provenance


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provenance-out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Generate the verified partial common-horizon report."""

    args = parse_args()
    result = write_report(
        args.root.resolve(), args.out.resolve(), args.provenance_out.resolve()
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
