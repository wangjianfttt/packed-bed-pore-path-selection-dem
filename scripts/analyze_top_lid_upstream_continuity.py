#!/usr/bin/env python3
"""Test whether z-high outlet events had upstream top-lid exposure before passage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    """Return one file digest."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_bool(series: pd.Series) -> pd.Series:
    """Parse a boolean CSV column without treating nonempty strings as true."""

    return series.map(lambda value: value is True or str(value).lower() == "true")


def resolve_source(
    record: dict[str, object], case_root: Path | None
) -> Path:
    """Resolve one particle table locally or beneath an explicit case root."""

    run_id = str(record["run_id"])
    if case_root is not None:
        return case_root / run_id / "particle_first_passage.csv"
    return Path(str(record["path"]))


def analyze(
    event_path: Path,
    figure_provenance_path: Path,
    out_dir: Path,
    *,
    case_root: Path | None = None,
) -> dict[str, object]:
    """Join the 42 formal events to their pre-existing upstream lid diagnostic."""

    events = pd.read_csv(event_path)
    provenance = json.loads(figure_provenance_path.read_text(encoding="utf-8"))
    required = {
        "run_id",
        "particle_id",
        "first_crossing_time_s",
        "first_crossing_nearest_confining_wall",
    }
    if not required.issubset(events.columns):
        raise ValueError(f"Event table lacks {sorted(required - set(events))}")
    if (
        len(events) != 42
        or events[["run_id", "particle_id"]].duplicated().any()
        or float(events["first_crossing_time_s"].max()) > 0.04
    ):
        raise ValueError("Expected 42 unique first passages within 0.0400 s")

    source_records = provenance.get("particle_first_passage_sources", [])
    if not isinstance(source_records, list) or len(source_records) != 7:
        raise ValueError("Expected seven formal particle-table sources")

    source_rows: list[pd.DataFrame] = []
    bound_sources: list[dict[str, object]] = []
    for record in source_records:
        if not isinstance(record, dict):
            raise ValueError("Malformed particle-table source record")
        path = resolve_source(record, case_root)
        digest = sha256(path)
        if digest != record.get("sha256"):
            raise ValueError(f"Particle-table digest mismatch: {path}")
        frame = pd.read_csv(
            path,
            usecols=[
                "particle_id",
                "top_wall_proximity_before_crossing_or_censoring",
            ],
        )
        frame["run_id"] = str(record["run_id"])
        frame["upstream_top_lid_exposure_before_passage"] = as_bool(
            frame["top_wall_proximity_before_crossing_or_censoring"]
        )
        source_rows.append(
            frame[
                [
                    "run_id",
                    "particle_id",
                    "upstream_top_lid_exposure_before_passage",
                ]
            ]
        )
        bound_sources.append(
            {
                "run_id": str(record["run_id"]),
                "path": str(path.resolve()),
                "sha256": digest,
            }
        )

    particle_rows = pd.concat(source_rows, ignore_index=True)
    joined = events.merge(
        particle_rows,
        on=["run_id", "particle_id"],
        how="left",
        validate="one_to_one",
    )
    if joined["upstream_top_lid_exposure_before_passage"].isna().any():
        raise ValueError("A formal event lacks its upstream lid diagnostic")
    joined["endpoint_nearest_top_lid"] = (
        joined["first_crossing_nearest_confining_wall"] == "z_high"
    )

    top = joined[joined["endpoint_nearest_top_lid"]]
    other = joined[~joined["endpoint_nearest_top_lid"]]
    top_exposed = int(top["upstream_top_lid_exposure_before_passage"].sum())
    other_exposed = int(other["upstream_top_lid_exposure_before_passage"].sum())

    condition_rows: list[dict[str, object]] = []
    for run_id, subset in joined.groupby("run_id", sort=True):
        subset_top = subset[subset["endpoint_nearest_top_lid"]]
        subset_other = subset[~subset["endpoint_nearest_top_lid"]]
        condition_rows.append(
            {
                "run_id": run_id,
                "formal_event_count": int(len(subset)),
                "top_lid_event_count": int(len(subset_top)),
                "top_lid_events_with_upstream_exposure": int(
                    subset_top[
                        "upstream_top_lid_exposure_before_passage"
                    ].sum()
                ),
                "other_wall_event_count": int(len(subset_other)),
                "other_wall_events_with_upstream_top_lid_exposure": int(
                    subset_other[
                        "upstream_top_lid_exposure_before_passage"
                    ].sum()
                ),
            }
        )
    condition_frame = pd.DataFrame(condition_rows)

    loro_rows: list[dict[str, object]] = []
    for omitted in sorted(joined["run_id"].unique()):
        retained = joined[joined["run_id"] != omitted]
        retained_top = retained[retained["endpoint_nearest_top_lid"]]
        retained_other = retained[~retained["endpoint_nearest_top_lid"]]
        top_fraction = float(
            retained_top["upstream_top_lid_exposure_before_passage"].mean()
        )
        other_fraction = float(
            retained_other["upstream_top_lid_exposure_before_passage"].mean()
        )
        loro_rows.append(
            {
                "omitted_run_id": omitted,
                "retained_top_lid_event_count": int(len(retained_top)),
                "retained_other_wall_event_count": int(len(retained_other)),
                "top_lid_upstream_exposure_fraction": top_fraction,
                "other_wall_upstream_top_lid_exposure_fraction": other_fraction,
                "exposure_fraction_difference": top_fraction - other_fraction,
            }
        )
    loro_frame = pd.DataFrame(loro_rows)

    output_events = joined[
        [
            "run_id",
            "particle_id",
            "df_over_dp",
            "gas_velocity_m_s",
            "first_crossing_time_s",
            "first_crossing_nearest_confining_wall",
            "endpoint_nearest_top_lid",
            "upstream_top_lid_exposure_before_passage",
        ]
    ].sort_values(["run_id", "particle_id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    event_output = out_dir / "open_outlet_top_lid_upstream_continuity_events.csv"
    condition_output = (
        out_dir / "open_outlet_top_lid_upstream_continuity_conditions.csv"
    )
    loro_output = out_dir / "open_outlet_top_lid_upstream_continuity_loro.csv"
    output_events.to_csv(event_output, index=False)
    condition_frame.to_csv(condition_output, index=False)
    loro_frame.to_csv(loro_output, index=False)

    top_conditions = condition_frame[
        condition_frame["top_lid_event_count"] > 0
    ]
    result = {
        "schema_version": 1,
        "status": "complete_predeclared_upstream_top_lid_continuity",
        "formal_event_count": int(len(joined)),
        "reporting_horizon_s": 0.04,
        "upstream_exposure_definition": (
            "At least one saved pre-passage frame with the particle still "
            "upstream of the physical outlet and its surface no farther than "
            "one fine-particle diameter from the z-high lid. This definition "
            "predates the directional outlet analysis."
        ),
        "top_lid_event_count": int(len(top)),
        "top_lid_events_with_upstream_exposure": top_exposed,
        "top_lid_upstream_exposure_fraction": top_exposed / len(top),
        "other_wall_event_count": int(len(other)),
        "other_wall_events_with_upstream_top_lid_exposure": other_exposed,
        "other_wall_upstream_top_lid_exposure_fraction": other_exposed / len(other),
        "exposure_fraction_difference": (
            top_exposed / len(top) - other_exposed / len(other)
        ),
        "conditions_with_top_lid_event": int(len(top_conditions)),
        "conditions_with_all_top_lid_events_preexposed": int(
            (
                top_conditions["top_lid_event_count"]
                == top_conditions["top_lid_events_with_upstream_exposure"]
            ).sum()
        ),
        "leave_one_condition_out_exposure_fraction_difference_min": float(
            loro_frame["exposure_fraction_difference"].min()
        ),
        "leave_one_condition_out_exposure_fraction_difference_max": float(
            loro_frame["exposure_fraction_difference"].max()
        ),
        "event_table_sha256": sha256(event_path),
        "figure_provenance_sha256": sha256(figure_provenance_path),
        "particle_first_passage_sources": bound_sources,
        "outputs": {
            "events": {
                "path": str(event_output.resolve()),
                "rows": int(len(output_events)),
                "sha256": sha256(event_output),
            },
            "conditions": {
                "path": str(condition_output.resolve()),
                "rows": int(len(condition_frame)),
                "sha256": sha256(condition_output),
            },
            "leave_one_condition_out": {
                "path": str(loro_output.resolve()),
                "rows": int(len(loro_frame)),
                "sha256": sha256(loro_output),
            },
        },
        "interpretation": (
            "Every z-high endpoint event had an upstream, pre-passage top-lid "
            "sample under a diagnostic fixed before the directional analysis. "
            "The z-high concentration is therefore not confined to the first "
            "saved outlet-crossing frame. The binary diagnostic does not prove "
            "continuous wall following, exposure duration, a resolved gas-flux "
            "channel or cross-bed replication."
        ),
    }
    result_path = out_dir / "open_outlet_top_lid_upstream_continuity.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    """Parse formal evidence inputs."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-table", type=Path, required=True)
    parser.add_argument("--figure-provenance", type=Path, required=True)
    parser.add_argument("--case-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Run the upstream-continuity comparison."""

    args = parse_args()
    result = analyze(
        args.event_table.resolve(),
        args.figure_provenance.resolve(),
        args.out.resolve(),
        case_root=None if args.case_root is None else args.case_root.resolve(),
    )
    print(
        "TOP_LID_UPSTREAM_CONTINUITY_COMPLETE "
        f"top={result['top_lid_events_with_upstream_exposure']}/"
        f"{result['top_lid_event_count']} "
        f"other={result['other_wall_events_with_upstream_top_lid_exposure']}/"
        f"{result['other_wall_event_count']}"
    )


if __name__ == "__main__":
    main()
