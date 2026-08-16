#!/usr/bin/env python3
"""Quantify whether existing independent beds replicate outlet pathways."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


RUNS = (
    ("0.0200", "b401", "paper1_rescue_open_df0p02_ug2_b401_r401_t0p04"),
    ("0.0200", "b501", "paper1_rescue_open_df0p02_ug2_b501_r401_t0p04"),
    ("0.0200", "b601", "paper1_rescue_open_df0p02_ug2_b601_r401_t0p04"),
    (
        "0.0225",
        "b401",
        "paper1_rescue_open_df0p0225_ug2_b401_r401_t0p12",
    ),
    ("0.0225", "b501", "paper1_rescue_open_df0p0225_ug2_b501_r401_t0p04"),
    ("0.0225", "b601", "paper1_rescue_open_df0p0225_ug2_b601_r401_t0p04"),
    ("0.0250", "b401", "paper1_rescue_open_df0p025_ug2_b401_r401_t0p04"),
    ("0.0250", "b501", "paper1_rescue_open_df0p025_ug2_b501_r401_t0p04"),
    ("0.0250", "b601", "paper1_rescue_open_df0p025_ug2_b601_r401_t0p04"),
)


def sha256(path: Path) -> str:
    """Return one file's SHA-256 digest."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def truth(value: str) -> bool:
    """Parse the explicit booleans written by the trajectory analysis."""

    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"Unexpected Boolean value: {value!r}")


def analyze(
    case_root: Path,
    provenance_path: Path,
    out_dir: Path,
    *,
    reporting_horizon_s: float = 0.04,
) -> dict[str, object]:
    """Summarize first passages in the frozen three-size, three-bed subset."""

    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if not (
        provenance.get("status") == "complete_terminal_synthesis_sources"
        and provenance.get("case_count") == 35
        and provenance.get("expected_case_count") == 35
    ):
        raise ValueError("Synthesis provenance is not the complete 35-case record")
    provenance_cases = provenance.get("cases", {})

    run_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    for diameter, bed_id, run_id in RUNS:
        passage_path = case_root / run_id / "particle_first_passage.csv"
        if not passage_path.is_file():
            raise FileNotFoundError(passage_path)
        digest = sha256(passage_path)
        expected = (
            provenance_cases.get(run_id, {})
            .get("artifacts_sha256", {})
            .get("particle_first_passage")
        )
        if digest != expected:
            raise ValueError(f"First-passage hash mismatch for {run_id}")

        with passage_path.open(newline="", encoding="utf-8") as handle:
            particles = list(csv.DictReader(handle))
        particle_ids = [row["particle_id"] for row in particles]
        if len(particles) != 3000 or len(set(particle_ids)) != 3000:
            raise ValueError(f"Expected 3,000 unique particles in {run_id}")

        events = []
        for row in particles:
            if not truth(row["crossed_outlet"]):
                continue
            crossing_time = float(row["first_crossing_time_s"])
            if crossing_time <= reporting_horizon_s + 1.0e-12:
                events.append(row)
        resolved = [
            row for row in events if truth(row["first_crossing_position_resolved"])
        ]
        within_half = [
            row
            for row in resolved
            if truth(row["first_crossing_within_0p5dp_of_any_wall"])
        ]
        within_one = [
            row
            for row in resolved
            if truth(row["first_crossing_within_1dp_of_any_wall"])
        ]
        run_rows.append(
            {
                "run_id": run_id,
                "fine_particle_diameter_over_bed_diameter": float(diameter),
                "gas_velocity_m_s": 2.0,
                "bed_id": bed_id,
                "independent_bed_repeat": bed_id in {"b501", "b601"},
                "reporting_horizon_s": reporting_horizon_s,
                "particle_count": len(particles),
                "first_passage_count": len(events),
                "resolved_first_passage_count": len(resolved),
                "within_0p5dp_of_wall_count": len(within_half),
                "within_1dp_of_wall_count": len(within_one),
                "particle_first_passage_sha256": digest,
            }
        )
        for row in events:
            event_rows.append(
                {
                    "run_id": run_id,
                    "fine_particle_diameter_over_bed_diameter": float(diameter),
                    "bed_id": bed_id,
                    "particle_id": row["particle_id"],
                    "first_crossing_time_s": float(row["first_crossing_time_s"]),
                    "first_crossing_position_resolved": truth(
                        row["first_crossing_position_resolved"]
                    ),
                    "nearest_confining_wall": row[
                        "first_crossing_nearest_confining_wall"
                    ],
                    "nearest_wall_clearance_over_dp": (
                        float(row["first_crossing_nearest_wall_clearance_over_dp"])
                        if row["first_crossing_nearest_wall_clearance_over_dp"]
                        else None
                    ),
                    "within_0p5dp_of_wall": truth(
                        row["first_crossing_within_0p5dp_of_any_wall"]
                    ),
                    "within_1dp_of_wall": truth(
                        row["first_crossing_within_1dp_of_any_wall"]
                    ),
                }
            )

    repeat_rows = [row for row in run_rows if row["independent_bed_repeat"]]
    positive_beds_by_diameter = {
        diameter: sorted(
            {
                str(row["bed_id"])
                for row in run_rows
                if row["fine_particle_diameter_over_bed_diameter"] == diameter
                and int(row["first_passage_count"]) > 0
            }
        )
        for diameter in (0.02, 0.0225, 0.025)
    }
    repeat_events = sum(int(row["first_passage_count"]) for row in repeat_rows)
    result: dict[str, object] = {
        "schema_version": 1,
        "status": "insufficient_for_cross_bed_pathway_replication",
        "scope": (
            "Frozen Ug=2 m/s packing-repeat subset at df/dp=0.0200, "
            "0.0225 and 0.0250, evaluated at the common 0.04 s horizon."
        ),
        "reporting_horizon_s": reporting_horizon_s,
        "synthesis_provenance_sha256": sha256(provenance_path),
        "case_count_all_three_beds": len(run_rows),
        "particle_count_all_three_beds": sum(
            int(row["particle_count"]) for row in run_rows
        ),
        "first_passage_count_all_three_beds": sum(
            int(row["first_passage_count"]) for row in run_rows
        ),
        "independent_repeat_case_count": len(repeat_rows),
        "independent_repeat_particle_count": sum(
            int(row["particle_count"]) for row in repeat_rows
        ),
        "independent_repeat_first_passage_count": repeat_events,
        "independent_repeat_positive_case_count": sum(
            int(row["first_passage_count"]) > 0 for row in repeat_rows
        ),
        "independent_repeat_resolved_first_passage_count": sum(
            int(row["resolved_first_passage_count"]) for row in repeat_rows
        ),
        "independent_repeat_within_0p5dp_of_wall_count": sum(
            int(row["within_0p5dp_of_wall_count"]) for row in repeat_rows
        ),
        "positive_beds_by_diameter": positive_beds_by_diameter,
        "diameters_with_positive_passage_in_two_or_more_beds": sum(
            len(beds) >= 2 for beds in positive_beds_by_diameter.values()
        ),
        "interpretation": (
            "The one independent-bed event is spatially consistent with a "
            "wall-adjacent route, but one event in one of six repeat runs "
            "cannot establish cross-bed replication or a population event "
            "frequency. The three-bed clean-outlet calculation therefore "
            "remains a static denominator-sensitivity test."
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    run_path = out_dir / "open_outlet_cross_bed_replication_runs.csv"
    event_path = out_dir / "open_outlet_cross_bed_replication_events.csv"
    result_path = out_dir / "open_outlet_cross_bed_replication_sufficiency.json"
    with run_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(run_rows[0]))
        writer.writeheader()
        writer.writerows(run_rows)
    with event_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "run_id",
            "fine_particle_diameter_over_bed_diameter",
            "bed_id",
            "particle_id",
            "first_crossing_time_s",
            "first_crossing_position_resolved",
            "nearest_confining_wall",
            "nearest_wall_clearance_over_dp",
            "within_0p5dp_of_wall",
            "within_1dp_of_wall",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(event_rows)
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    """Parse explicit evidence paths."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-root", type=Path, required=True)
    parser.add_argument("--synthesis-provenance", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reporting-horizon-s", type=float, default=0.04)
    return parser.parse_args()


def main() -> None:
    """Run the cross-bed event sufficiency calculation."""

    args = parse_args()
    result = analyze(
        args.case_root.resolve(),
        args.synthesis_provenance.resolve(),
        args.out.resolve(),
        reporting_horizon_s=float(args.reporting_horizon_s),
    )
    print(
        "CROSS_BED_FIRST_PASSAGE_REPLICATION_CHECK_COMPLETE "
        f"repeat_cases={result['independent_repeat_case_count']} "
        f"repeat_events={result['independent_repeat_first_passage_count']} "
        f"status={result['status']}"
    )


if __name__ == "__main__":
    main()
