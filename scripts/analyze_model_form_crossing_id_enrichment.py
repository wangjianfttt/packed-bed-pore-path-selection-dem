#!/usr/bin/env python3
"""Compare observed fast-tail particle-ID overlap with a random-label reference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from math import comb
from pathlib import Path
from typing import Any


COMPARISONS = (
    {
        "comparison": "finite_Re",
        "reference_field": "crossing_events_Stokes",
        "alternative_field": "crossing_events_Schiller-Naumann",
    },
    {
        "comparison": "full_vector",
        "reference_field": "crossing_events_Axial component",
        "alternative_field": "crossing_events_Full vector",
    },
    {
        "comparison": "dynamic_bed",
        "reference_field": "crossing_events_frozen",
        "alternative_field": "crossing_events_dynamic",
    },
)


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_int(value: str) -> int:
    """Read an integer-valued CSV field that may be serialized as a float."""

    number = float(value)
    if not number.is_integer():
        raise ValueError(f"Expected an integer-valued field, got {value!r}")
    return int(number)


def hypergeometric_upper_tail(
    population: int,
    reference_selected: int,
    alternative_selected: int,
    observed_overlap: int,
) -> float:
    """Return P(X >= observed) for random selection without replacement."""

    maximum = min(reference_selected, alternative_selected)
    if not 0 <= observed_overlap <= maximum:
        raise ValueError("Observed overlap is outside the feasible range")
    numerator = sum(
        comb(reference_selected, overlap)
        * comb(population - reference_selected, alternative_selected - overlap)
        for overlap in range(observed_overlap, maximum + 1)
        if 0 <= alternative_selected - overlap <= population - reference_selected
    )
    return numerator / comb(population, alternative_selected)


def read_high_drive_row(path: Path) -> dict[str, str]:
    """Read the unique high-drive matched comparison row."""

    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected = [
        row for row in rows if row.get("predeclared_role") == "high_drive_small_fine"
    ]
    if len(selected) != 1:
        raise ValueError(f"Expected one high-drive row in {path}, found {len(selected)}")
    return selected[0]


def analyze_row(
    row: dict[str, str],
    specification: dict[str, str],
) -> dict[str, Any]:
    """Validate one paired row and calculate its random-label reference."""

    population = as_int(row["paired_particle_count"])
    reference = as_int(row[specification["reference_field"]])
    alternative = as_int(row[specification["alternative_field"]])
    common = as_int(row["common_crossing_id_count"])
    union = as_int(row["crossing_id_union_count"])
    reference_only = as_int(row["reference_only_crossing_id_count"])
    alternative_only = as_int(row["alternative_only_crossing_id_count"])
    identical = str(row["particle_id_sets_identical"]).strip().lower() == "true"
    if not (
        population == 3000
        and identical
        and union == reference + alternative - common
        and reference_only == reference - common
        and alternative_only == alternative - common
        and common > 0
    ):
        raise ValueError(
            f"Inconsistent high-drive crossing-ID accounting for "
            f"{specification['comparison']}"
        )
    observed_jaccard = common / union
    recorded_jaccard = float(row["crossing_id_jaccard"])
    if abs(observed_jaccard - recorded_jaccard) > 1e-12:
        raise ValueError(
            f"Recorded Jaccard is inconsistent for {specification['comparison']}"
        )
    expected = reference * alternative / population
    return {
        "comparison": specification["comparison"],
        "particle_count": population,
        "reference_crossing_count": reference,
        "alternative_crossing_count": alternative,
        "observed_common_crossing_ids": common,
        "crossing_id_union_count": union,
        "crossing_id_jaccard": observed_jaccard,
        "random_label_expected_common_ids": expected,
        "observed_to_random_overlap_ratio": common / expected,
        "random_label_upper_tail_probability": hypergeometric_upper_tail(
            population,
            reference,
            alternative,
            common,
        ),
    }


def analyze(
    finite_re: Path,
    full_vector: Path,
    dynamic_bed: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Write the three-comparison table and its provenance record."""

    paths = (finite_re.resolve(), full_vector.resolve(), dynamic_bed.resolve())
    rows = [
        analyze_row(read_high_drive_row(path), specification)
        for path, specification in zip(paths, COMPARISONS)
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "terminal_model_form_crossing_id_enrichment.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "schema_version": 1,
        "status": "complete",
        "scope": (
            "High-drive 0.04 s fast-tail particle-ID overlap in three matched "
            "3000-particle model-form comparisons."
        ),
        "random_label_reference": (
            "Exact hypergeometric overlap when the alternative crossing set is "
            "randomly selected from the same 3000 IDs while both set sizes are fixed."
        ),
        "interpretation_boundary": (
            "The tail probability is a descriptive random-label reference, not a "
            "population p value: DEM particles interact and are not independent replicates."
        ),
        "input_sha256": {str(path): sha256(path) for path in paths},
        "rows": rows,
        "csv": str(csv_path.resolve()),
        "csv_sha256": sha256(csv_path),
    }
    json_path = out_dir / "terminal_model_form_crossing_id_enrichment.json"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return {**result, "json": str(json_path.resolve())}


def parse_args() -> argparse.Namespace:
    """Parse the three paired tables and output directory."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finite-re", type=Path, required=True)
    parser.add_argument("--full-vector", type=Path, required=True)
    parser.add_argument("--dynamic-bed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Run the analysis."""

    args = parse_args()
    result = analyze(args.finite_re, args.full_vector, args.dynamic_bed, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
