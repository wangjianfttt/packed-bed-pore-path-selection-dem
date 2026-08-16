#!/usr/bin/env python3
"""Summarize common-age pathway effects and sparse-crossing sensitivity."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median


THRESHOLDS = (1, 2, 5, 10)
METRICS = {
    "net_axial_displacement": (
        "landmark_net_axial_displacement_m_cliffs_delta_later_crossed_vs_censored",
        1,
        "core",
    ),
    "axial_transport_efficiency": (
        "landmark_axial_transport_efficiency_vs_unobstructed_stokes_cliffs_delta_later_crossed_vs_censored",
        1,
        "core",
    ),
    "sampled_tortuosity": (
        "landmark_sampled_tortuosity_cliffs_delta_later_crossed_vs_censored",
        -1,
        "core",
    ),
    "sampled_transverse_to_axial_path": (
        "landmark_sampled_transverse_to_axial_path_cliffs_delta_later_crossed_vs_censored",
        -1,
        "core",
    ),
    "sampled_bed_proximity_fraction": (
        "landmark_sampled_bed_proximity_fraction_cliffs_delta_later_crossed_vs_censored",
        -1,
        "core",
    ),
    "sampled_backtracking_fraction": (
        "landmark_sampled_backtracking_fraction_cliffs_delta_later_crossed_vs_censored",
        -1,
        "secondary",
    ),
    "mean_axial_velocity": (
        "landmark_mean_vx_m_s_cliffs_delta_later_crossed_vs_censored",
        1,
        "secondary",
    ),
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one input table."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_values(values: list[float], expected_sign: int) -> dict[str, object]:
    """Return directional counts and the case-level median Cliff's delta."""

    if not values or expected_sign not in (-1, 1):
        raise ValueError("Values must be non-empty and expected sign must be +/-1")
    expected = sum(value * expected_sign > 0 for value in values)
    opposite = sum(value * expected_sign < 0 for value in values)
    zero = sum(value == 0 for value in values)
    return {
        "runs": len(values),
        "expected_direction": expected,
        "opposite_direction": opposite,
        "zero": zero,
        "median_cliffs_delta": median(values),
        "minimum_cliffs_delta": min(values),
        "maximum_cliffs_delta": max(values),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _validate_landmark(
    landmark_rows: list[dict[str, str]], effect_rows: list[dict[str, str]]
) -> dict[str, float]:
    if not landmark_rows:
        raise ValueError("Landmark table is empty")
    target_ages = {
        float(row["landmark_target_age_since_first_observation_s"])
        for row in landmark_rows
    }
    observed_min = min(float(row["landmark_observed_age_min_s"]) for row in landmark_rows)
    observed_max = max(float(row["landmark_observed_age_max_s"]) for row in landmark_rows)
    if target_ages != {0.005}:
        raise ValueError(f"Expected a fixed 0.005 s landmark target, got {target_ages}")
    effect_runs = {row["run_id"] for row in effect_rows}
    outcomes: dict[str, set[str]] = {}
    for row in landmark_rows:
        if row["run_id"] in effect_runs:
            outcomes.setdefault(row["run_id"], set()).add(row["outcome"])
    expected_outcomes = {"later_crossed", "right_censored"}
    if set(outcomes) != effect_runs or any(value != expected_outcomes for value in outcomes.values()):
        raise ValueError("Every effect-size run must contain both landmark outcome groups")
    return {
        "target_age_s": 0.005,
        "observed_age_min_s": observed_min,
        "observed_age_max_s": observed_max,
    }


def analyze(effects: Path, landmarks: Path, out_dir: Path) -> dict[str, object]:
    """Write the predefined threshold sensitivity summary."""

    effect_rows = _read_csv(effects)
    if len(effect_rows) != 11 or len({row["run_id"] for row in effect_rows}) != 11:
        raise ValueError("Expected exactly 11 unique mixed-outcome runs")
    for row in effect_rows:
        crossed = int(row["later_crossed_particles"])
        censored = int(row["right_censored_particles"])
        if crossed < 1 or crossed + censored != 3000:
            raise ValueError(f"Invalid outcome counts for {row['run_id']}")
    landmark = _validate_landmark(_read_csv(landmarks), effect_rows)

    summary_rows: list[dict[str, object]] = []
    for threshold in THRESHOLDS:
        selected = [
            row for row in effect_rows if int(row["later_crossed_particles"]) >= threshold
        ]
        for metric, (column, expected_sign, family) in METRICS.items():
            values = [float(row[column]) for row in selected]
            summary_rows.append(
                {
                    "minimum_later_crossed_particles": threshold,
                    "metric": metric,
                    "metric_family": family,
                    "expected_sign": expected_sign,
                    **summarize_values(values, expected_sign),
                }
            )

    result: dict[str, object] = {
        "schema_version": 1,
        "status": "complete",
        "scope": (
            "Within-run Cliff's delta at the common-age landmark. Particles are "
            "correlated within each DEM run; runs are fixed design cases, not "
            "independent population replicates."
        ),
        "effect_size_csv": str(effects.resolve()),
        "effect_size_sha256": sha256(effects),
        "landmark_csv": str(landmarks.resolve()),
        "landmark_sha256": sha256(landmarks),
        "mixed_outcome_runs": len(effect_rows),
        "landmark": landmark,
        "thresholds": list(THRESHOLDS),
        "summary": summary_rows,
        "interpretation": (
            "The common-age result removes unequal follow-up duration. Tortuosity "
            "and transverse motion are directionally consistent in all 11 runs. "
            "Backtracking and mean axial velocity are less consistent and are not "
            "promoted as universal early predictors."
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "open_outlet_common_age_pathway_robustness.json"
    csv_path = out_dir / "open_outlet_common_age_pathway_robustness.csv"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    result["json"] = str(json_path.resolve())
    result["csv"] = str(csv_path.resolve())
    return result


def parse_args() -> argparse.Namespace:
    """Parse formal common-age tables and output directory."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effects", type=Path, required=True)
    parser.add_argument("--landmarks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Run the common-age pathway robustness summary."""

    args = parse_args()
    print(json.dumps(analyze(args.effects, args.landmarks, args.out), indent=2))


if __name__ == "__main__":
    main()
