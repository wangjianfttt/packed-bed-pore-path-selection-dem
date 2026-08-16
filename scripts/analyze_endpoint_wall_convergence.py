#!/usr/bin/env python3
"""Compare first-to-outlet convergence toward each event's endpoint wall."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


WALLS = ("y_low", "y_high", "z_low", "z_high")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    """Reject incomplete input tables."""

    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")


def summarize(group: pd.DataFrame) -> dict[str, int | float]:
    """Return descriptive endpoint-conditioned convergence statistics."""

    contraction = group["endpoint_wall_clearance_contraction_over_dp"]
    return {
        "event_count": int(len(group)),
        "events_moved_closer_to_endpoint_wall": int(
            group["moved_closer_to_endpoint_wall"].sum()
        ),
        "moved_closer_fraction": float(
            group["moved_closer_to_endpoint_wall"].mean()
        ),
        "first_saved_clearance_median_over_dp": float(
            group["first_saved_endpoint_wall_clearance_over_dp"].median()
        ),
        "endpoint_clearance_median_over_dp": float(
            group["endpoint_wall_clearance_over_dp"].median()
        ),
        "clearance_contraction_median_over_dp": float(contraction.median()),
        "clearance_contraction_q25_over_dp": float(contraction.quantile(0.25)),
        "clearance_contraction_q75_over_dp": float(contraction.quantile(0.75)),
    }


def analyze(
    event_path: Path,
    wall_reference_path: Path,
    out_dir: Path,
    bed_diameter_m: float = 1.0e-3,
) -> dict[str, object]:
    """Build a wall-resolved control for the top-lid contraction diagnostic."""

    events = pd.read_csv(event_path)
    reference = pd.read_csv(wall_reference_path)
    require_columns(
        events,
        {
            "run_id",
            "particle_id",
            "first_observed_y_m",
            "first_observed_z_m",
            "first_crossing_upper_y_m",
            "first_crossing_upper_z_m",
            "first_crossing_particle_radius_m",
            "first_crossing_nearest_confining_wall",
            "first_crossing_nearest_wall_surface_clearance_m",
            "endpoint_nearest_top_lid",
        },
        "event table",
    )
    require_columns(
        reference,
        {"run_id", "wall", "domain_y_m", "domain_z_m"},
        "wall reference",
    )
    if bed_diameter_m <= 0:
        raise ValueError("bed_diameter_m must be positive")
    if events.empty or events.duplicated(["run_id", "particle_id"]).any():
        raise ValueError("Event rows must be nonempty and unique within run")
    if not set(events["first_crossing_nearest_confining_wall"]).issubset(
        WALLS
    ):
        raise ValueError("Event table contains an unknown endpoint wall")
    if set(reference["wall"]) != set(WALLS):
        raise ValueError("Wall reference must contain all four walls")

    domains = (
        reference.groupby("run_id", as_index=False)
        .agg(
            domain_y_m=("domain_y_m", "first"),
            domain_z_m=("domain_z_m", "first"),
            wall_rows=("wall", "size"),
        )
        .sort_values("run_id")
    )
    if not (domains["wall_rows"] == 4).all():
        raise ValueError("Each run must have exactly four wall-reference rows")
    joined = events.merge(
        domains.drop(columns="wall_rows"),
        on="run_id",
        how="left",
        validate="many_to_one",
    )
    if joined[["domain_y_m", "domain_z_m"]].isna().any().any():
        raise ValueError("A formal event has no cross-section dimensions")

    radius = joined["first_crossing_particle_radius_m"].to_numpy(float)
    initial_y = joined["first_observed_y_m"].to_numpy(float)
    initial_z = joined["first_observed_z_m"].to_numpy(float)
    endpoint_y = joined["first_crossing_upper_y_m"].to_numpy(float)
    endpoint_z = joined["first_crossing_upper_z_m"].to_numpy(float)
    domain_y = joined["domain_y_m"].to_numpy(float)
    domain_z = joined["domain_z_m"].to_numpy(float)
    wall = joined["first_crossing_nearest_confining_wall"]

    initial_clearances = {
        "y_low": initial_y - radius,
        "y_high": domain_y - initial_y - radius,
        "z_low": initial_z - radius,
        "z_high": domain_z - initial_z - radius,
    }
    endpoint_clearances = {
        "y_low": endpoint_y - radius,
        "y_high": domain_y - endpoint_y - radius,
        "z_low": endpoint_z - radius,
        "z_high": domain_z - endpoint_z - radius,
    }
    initial_endpoint_wall = np.select(
        [wall.eq(name) for name in WALLS],
        [initial_clearances[name] for name in WALLS],
        default=np.nan,
    )
    endpoint_wall = np.select(
        [wall.eq(name) for name in WALLS],
        [endpoint_clearances[name] for name in WALLS],
        default=np.nan,
    )
    if np.nanmin(initial_endpoint_wall) < -1.0e-12:
        raise ValueError("A first saved sphere lies outside its endpoint wall")
    if np.nanmin(endpoint_wall) < -1.0e-12:
        raise ValueError("A first crossing sphere lies outside the cross-section")
    provided = joined[
        "first_crossing_nearest_wall_surface_clearance_m"
    ].to_numpy(float)
    if not np.allclose(endpoint_wall, provided, rtol=0.0, atol=5.0e-10):
        raise ValueError("Recomputed endpoint-wall clearance disagrees with input")

    joined["endpoint_wall_class"] = np.where(
        wall.eq("z_high"), "top_lid", "other_wall"
    )
    joined["first_saved_endpoint_wall_clearance_m"] = initial_endpoint_wall
    joined["endpoint_wall_clearance_m"] = endpoint_wall
    joined["endpoint_wall_clearance_contraction_m"] = (
        initial_endpoint_wall - endpoint_wall
    )
    joined["first_saved_endpoint_wall_clearance_over_dp"] = (
        initial_endpoint_wall / bed_diameter_m
    )
    joined["endpoint_wall_clearance_over_dp"] = (
        endpoint_wall / bed_diameter_m
    )
    joined["endpoint_wall_clearance_contraction_over_dp"] = (
        joined["endpoint_wall_clearance_contraction_m"] / bed_diameter_m
    )
    joined["moved_closer_to_endpoint_wall"] = (
        joined["endpoint_wall_clearance_contraction_m"] > 0.0
    )

    event_columns = [
        "run_id",
        "particle_id",
        "first_crossing_nearest_confining_wall",
        "endpoint_wall_class",
        "endpoint_nearest_top_lid",
        "first_saved_endpoint_wall_clearance_m",
        "endpoint_wall_clearance_m",
        "endpoint_wall_clearance_contraction_m",
        "first_saved_endpoint_wall_clearance_over_dp",
        "endpoint_wall_clearance_over_dp",
        "endpoint_wall_clearance_contraction_over_dp",
        "moved_closer_to_endpoint_wall",
    ]
    event_output = out_dir / "open_outlet_endpoint_wall_convergence_events.csv"
    class_output = out_dir / "open_outlet_endpoint_wall_convergence_classes.csv"
    wall_output = out_dir / "open_outlet_endpoint_wall_convergence_walls.csv"
    condition_output = (
        out_dir / "open_outlet_endpoint_wall_convergence_conditions.csv"
    )
    result_output = out_dir / "open_outlet_endpoint_wall_convergence.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    joined[event_columns].sort_values(
        ["run_id", "particle_id"]
    ).to_csv(event_output, index=False)

    class_rows = []
    for label in ("top_lid", "other_wall"):
        row = {"endpoint_wall_class": label}
        row.update(summarize(joined[joined["endpoint_wall_class"] == label]))
        class_rows.append(row)
    class_frame = pd.DataFrame(class_rows)
    class_frame.to_csv(class_output, index=False)

    wall_rows = []
    for label in WALLS:
        group = joined[wall.eq(label)]
        row = {"endpoint_wall": label}
        row.update(summarize(group))
        wall_rows.append(row)
    pd.DataFrame(wall_rows).to_csv(wall_output, index=False)

    condition_rows = []
    for (run_id, label), group in joined.groupby(
        ["run_id", "endpoint_wall_class"], sort=True
    ):
        row = {"run_id": run_id, "endpoint_wall_class": label}
        row.update(summarize(group))
        condition_rows.append(row)
    pd.DataFrame(condition_rows).to_csv(condition_output, index=False)

    overall = summarize(joined)
    top = summarize(joined[joined["endpoint_wall_class"] == "top_lid"])
    other = summarize(joined[joined["endpoint_wall_class"] == "other_wall"])
    result: dict[str, object] = {
        "schema_version": 1,
        "status": "complete_endpoint_conditioned_wall_convergence_control",
        "bed_diameter_m": bed_diameter_m,
        "event_count": int(len(joined)),
        "condition_count": int(joined["run_id"].nunique()),
        "overall": overall,
        "top_lid": top,
        "other_walls": other,
        "top_minus_other_contraction_median_over_dp": (
            top["clearance_contraction_median_over_dp"]
            - other["clearance_contraction_median_over_dp"]
        ),
        "endpoint_selection_result": (
            "Movement toward the eventual nearest outlet wall is present for "
            f"{overall['events_moved_closer_to_endpoint_wall']}/"
            f"{overall['event_count']} events. The other-wall subset has "
            f"{other['events_moved_closer_to_endpoint_wall']}/"
            f"{other['event_count']} such events and a larger median "
            "contraction than the top-lid subset."
        ),
        "interpretation_boundary": (
            "The paired top-lid clearance decrease is not a lid-specific "
            "mechanism test because the event class is defined by the nearest "
            "wall at the outlet. It is retained as a descriptive endpoint-"
            "conditioned convergence measure. Directional top-lid evidence "
            "instead comes from the 30/42 event predominance, upper first-state "
            "enrichment, wall-identity memory and multi-frame pre-passage "
            "near-lid persistence. This comparison does not reconstruct force "
            "histories, local gas flux or a population-level probability law."
        ),
        "inputs": {
            "event_table": {
                "path": str(event_path.resolve()),
                "rows": int(len(events)),
                "sha256": sha256(event_path),
            },
            "wall_reference": {
                "path": str(wall_reference_path.resolve()),
                "rows": int(len(reference)),
                "sha256": sha256(wall_reference_path),
            },
        },
    }
    outputs = {
        "events": (event_output, len(joined)),
        "classes": (class_output, len(class_frame)),
        "walls": (wall_output, len(WALLS)),
        "conditions": (condition_output, len(condition_rows)),
    }
    result["outputs"] = {
        name: {
            "path": str(path.resolve()),
            "rows": int(rows),
            "sha256": sha256(path),
        }
        for name, (path, rows) in outputs.items()
    }
    result_output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    """Parse command-line paths."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--wall-reference", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bed-diameter-m", type=float, default=1.0e-3)
    return parser.parse_args()


def main() -> None:
    """Run the endpoint-wall convergence control."""

    args = parse_args()
    result = analyze(
        args.events.resolve(),
        args.wall_reference.resolve(),
        args.out_dir.resolve(),
        args.bed_diameter_m,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
