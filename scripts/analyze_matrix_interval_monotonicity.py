#!/usr/bin/env python3
"""Test 25-case BTC trends against the saved-frame sampling intervals."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


EXPECTED_SIZES = (0.0175, 0.02, 0.0225, 0.025, 0.03)
EXPECTED_VELOCITIES = (1.0, 1.5, 2.0, 2.5, 3.0)


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one source table."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify_nondecreasing(
    lower_a: float, upper_a: float, lower_b: float, upper_b: float
) -> str:
    """Classify whether interval B is non-decreasing relative to interval A."""

    if lower_b >= upper_a:
        return "robust_expected"
    if upper_b < lower_a:
        return "robust_violation"
    return "ambiguous_overlap"


def classify_nonincreasing(
    lower_a: float, upper_a: float, lower_b: float, upper_b: float
) -> str:
    """Classify whether interval B is non-increasing relative to interval A."""

    if upper_b <= lower_a:
        return "robust_expected"
    if lower_b > upper_a:
        return "robust_violation"
    return "ambiguous_overlap"


def _read_matrix(source: Path) -> dict[tuple[float, float], dict[str, str]]:
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 25:
        raise ValueError("Expected exactly 25 baseline-matrix rows")

    matrix: dict[tuple[float, float], dict[str, str]] = {}
    for row in rows:
        if row["status"] != "complete":
            raise ValueError("All baseline-matrix rows must be complete")
        key = (float(row["df_over_dp"]), float(row["gas_velocity_m_s"]))
        if key in matrix:
            raise ValueError(f"Duplicate matrix cell: {key}")
        lower = float(row["btc_at_0p04"])
        upper = float(row["btc_upper"])
        if not 0.0 <= lower <= upper <= 1.0:
            raise ValueError(f"Invalid BTC interval at {key}: [{lower}, {upper}]")
        matrix[key] = row

    expected = {(size, velocity) for size in EXPECTED_SIZES for velocity in EXPECTED_VELOCITIES}
    if set(matrix) != expected:
        raise ValueError("Baseline table is not the expected 5-by-5 Cartesian matrix")
    return matrix


def _comparison(
    direction: str,
    fixed_value: float,
    value_a: float,
    value_b: float,
    row_a: dict[str, str],
    row_b: dict[str, str],
) -> dict[str, object]:
    lower_a, upper_a = float(row_a["btc_at_0p04"]), float(row_a["btc_upper"])
    lower_b, upper_b = float(row_b["btc_at_0p04"]), float(row_b["btc_upper"])
    if direction == "velocity_nondecreasing":
        classification = classify_nondecreasing(lower_a, upper_a, lower_b, upper_b)
    else:
        classification = classify_nonincreasing(lower_a, upper_a, lower_b, upper_b)
    return {
        "direction": direction,
        "fixed_value": fixed_value,
        "value_a": value_a,
        "value_b": value_b,
        "btc_lower_a": lower_a,
        "btc_upper_a": upper_a,
        "btc_lower_b": lower_b,
        "btc_upper_b": upper_b,
        "classification": classification,
    }


def analyze(source: Path, out_dir: Path) -> dict[str, object]:
    """Classify all 40 adjacent comparisons and write formal outputs."""

    matrix = _read_matrix(source)
    comparisons: list[dict[str, object]] = []
    for size in EXPECTED_SIZES:
        for velocity_a, velocity_b in zip(EXPECTED_VELOCITIES, EXPECTED_VELOCITIES[1:]):
            comparisons.append(
                _comparison(
                    "velocity_nondecreasing",
                    size,
                    velocity_a,
                    velocity_b,
                    matrix[(size, velocity_a)],
                    matrix[(size, velocity_b)],
                )
            )
    for velocity in EXPECTED_VELOCITIES:
        for size_a, size_b in zip(EXPECTED_SIZES, EXPECTED_SIZES[1:]):
            comparisons.append(
                _comparison(
                    "size_nonincreasing",
                    velocity,
                    size_a,
                    size_b,
                    matrix[(size_a, velocity)],
                    matrix[(size_b, velocity)],
                )
            )

    def counts(direction: str) -> dict[str, int]:
        selected = [row for row in comparisons if row["direction"] == direction]
        return {
            name: sum(row["classification"] == name for row in selected)
            for name in ("robust_expected", "ambiguous_overlap", "robust_violation")
        }

    maximum_bracket_width = max(
        float(row["sample_bracket_width_s"]) for row in matrix.values()
    )
    violations = [
        row for row in comparisons if row["classification"] == "robust_violation"
    ]
    result: dict[str, object] = {
        "schema_version": 1,
        "status": "complete",
        "scope": (
            "Adjacent comparisons in the fixed 5-by-5 size--velocity matrix, "
            "using the last saved BTC before 0.04 s as the lower bound and the "
            "first saved BTC after 0.04 s as the upper bound."
        ),
        "input_csv": str(source.resolve()),
        "input_sha256": sha256(source),
        "matrix_cells": len(matrix),
        "adjacent_comparisons": len(comparisons),
        "maximum_sample_bracket_width_s": maximum_bracket_width,
        "velocity_nondecreasing": counts("velocity_nondecreasing"),
        "size_nonincreasing": counts("size_nonincreasing"),
        "robust_violations": violations,
        "interpretation": (
            "These are descriptive case-level comparisons in a fixed matrix, "
            "not independent replicates or a universal monotonicity law."
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "open_outlet_interval_monotonicity.json"
    csv_path = out_dir / "open_outlet_interval_monotonicity.csv"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    result["json"] = str(json_path.resolve())
    result["csv"] = str(csv_path.resolve())
    return result


def parse_args() -> argparse.Namespace:
    """Parse the formal matrix table and output directory."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Run the interval-aware monotonicity analysis."""

    args = parse_args()
    print(json.dumps(analyze(args.matrix_table, args.out), indent=2))


if __name__ == "__main__":
    main()
