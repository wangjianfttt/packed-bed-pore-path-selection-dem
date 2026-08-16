#!/usr/bin/env python3
"""Quantify release-position response in the completed Siahaan benchmark."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, pstdev


POSITIONS = tuple("ABCDEF")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one source table."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def pearson(x: list[float], y: list[float]) -> float:
    """Return the Pearson coefficient for two non-constant vectors."""

    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Pearson inputs must have equal length greater than one")
    xc = [value - fmean(x) for value in x]
    yc = [value - fmean(y) for value in y]
    denominator = math.sqrt(sum(value**2 for value in xc) * sum(value**2 for value in yc))
    if denominator == 0.0:
        raise ValueError("Pearson coefficient is undefined for a constant vector")
    return sum(a * b for a, b in zip(xc, yc)) / denominator


def response_metrics(prediction: list[float], observation: list[float]) -> dict[str, float]:
    """Return scale, spread and mean-removed position-response diagnostics."""

    if len(prediction) != len(observation) or not prediction:
        raise ValueError("Prediction and observation must be non-empty and equally sized")
    predicted_centered = [value - fmean(prediction) for value in prediction]
    observed_centered = [value - fmean(observation) for value in observation]
    predicted_range = max(prediction) - min(prediction)
    observed_range = max(observation) - min(observation)
    if observed_range <= 0.0:
        raise ValueError("Observed release-position range must be positive")
    return {
        "mean_s": fmean(prediction),
        "position_range_s": predicted_range,
        "population_standard_deviation_s": pstdev(prediction),
        "pearson_r_vs_experiment": pearson(prediction, observation),
        "centered_rmse_s_vs_experiment": math.sqrt(
            fmean(
                (predicted - observed) ** 2
                for predicted, observed in zip(predicted_centered, observed_centered)
            )
        ),
        "position_range_ratio_vs_experiment": predicted_range / observed_range,
    }


def analyze(source: Path, out_dir: Path) -> dict[str, object]:
    """Read the predefined reference group and write its position diagnostics."""

    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected = [
        row
        for row in rows
        if row["status"] == "crossed"
        and math.isclose(float(row["density_kg_per_m3"]), 2500.0)
        and math.isclose(float(row["kt_over_kn"]), 2.0 / 7.0)
    ]
    by_position = {row["release_position"]: row for row in selected}
    if len(selected) != len(POSITIONS) or tuple(sorted(by_position)) != POSITIONS:
        raise ValueError("Expected exactly one crossed predefined-reference row at A--F")

    experiment = [float(by_position[label]["experimental_time_s"]) for label in POSITIONS]
    present = [float(by_position[label]["transit_time_s"]) for label in POSITIONS]
    source_dem = [float(by_position[label]["source_dem_time_s"]) for label in POSITIONS]
    experiment_range = max(experiment) - min(experiment)
    result: dict[str, object] = {
        "schema_version": 1,
        "status": "complete",
        "scope": (
            "Six fixed release positions in the predefined 2500 kg/m3, "
            "kt/kn=2/7 Siahaan single-orifice comparison."
        ),
        "input_csv": str(source.resolve()),
        "input_sha256": sha256(source),
        "release_positions": list(POSITIONS),
        "experiment": {
            "mean_s": fmean(experiment),
            "position_range_s": experiment_range,
            "population_standard_deviation_s": pstdev(experiment),
        },
        "present_dem": response_metrics(present, experiment),
        "source_dem": response_metrics(source_dem, experiment),
        "interpretation": (
            "The present DEM reproduces the ensemble transit-time scale but not "
            "the experimental release-position spread. These six fixed positions "
            "are a descriptive component comparison, not independent population replicates."
        ),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "siahaan2020_position_response.json"
    csv_path = out_dir / "siahaan2020_position_response.csv"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "series",
                "mean_s",
                "position_range_s",
                "population_standard_deviation_s",
                "pearson_r_vs_experiment",
                "centered_rmse_s_vs_experiment",
                "position_range_ratio_vs_experiment",
            ),
        )
        writer.writeheader()
        for name in ("present_dem", "source_dem"):
            writer.writerow({"series": name, **result[name]})
        writer.writerow(
            {
                "series": "experiment",
                **result["experiment"],
                "pearson_r_vs_experiment": 1.0,
                "centered_rmse_s_vs_experiment": 0.0,
                "position_range_ratio_vs_experiment": 1.0,
            }
        )
    result["json"] = str(json_path.resolve())
    result["csv"] = str(csv_path.resolve())
    return result


def parse_args() -> argparse.Namespace:
    """Parse the completed transit table and output directory."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transit-table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Run the release-position analysis."""

    args = parse_args()
    print(json.dumps(analyze(args.transit_table, args.out), indent=2))


if __name__ == "__main__":
    main()

