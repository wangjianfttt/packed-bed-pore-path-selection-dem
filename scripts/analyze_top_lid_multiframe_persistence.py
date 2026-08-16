#!/usr/bin/env python3
"""Quantify repeated saved-frame top-lid proximity before formal outlet passage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_open_outlet_transport import read_type2_frame, sorted_dump_paths


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest without loading a full dump in memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_events(events: pd.DataFrame, dt_s: float) -> pd.DataFrame:
    """Validate and enrich the fixed 42-event formal first-passage table."""

    required = {
        "run_id",
        "particle_id",
        "df_over_dp",
        "first_crossing_time_s",
        "first_crossing_upper_y_m",
        "first_crossing_upper_z_m",
        "first_crossing_particle_radius_m",
        "first_crossing_nearest_confining_wall",
    }
    if not required.issubset(events.columns):
        raise ValueError(f"Event table lacks {sorted(required - set(events))}")
    if (
        len(events) != 42
        or events[["run_id", "particle_id"]].duplicated().any()
        or events["run_id"].nunique() != 7
        or float(events["first_crossing_time_s"].max()) > 0.04
    ):
        raise ValueError("Expected 42 unique formal events in seven runs by 0.0400 s")
    frame = events.copy()
    frame["particle_id"] = frame["particle_id"].astype(int)
    frame["first_crossing_step"] = np.rint(
        frame["first_crossing_time_s"].astype(float) / dt_s
    ).astype(np.int64)
    reconstructed = frame["first_crossing_step"] * dt_s
    if not np.allclose(
        reconstructed,
        frame["first_crossing_time_s"],
        rtol=0.0,
        atol=max(1.0e-15, dt_s * 1.0e-6),
    ):
        raise ValueError("A crossing time is not aligned to the declared timestep")
    if (
        (frame["df_over_dp"].astype(float) <= 0.0).any()
        or (frame["first_crossing_particle_radius_m"].astype(float) <= 0.0).any()
    ):
        raise ValueError("Particle size fields must be positive")
    frame["endpoint_nearest_top_lid"] = (
        frame["first_crossing_nearest_confining_wall"] == "z_high"
    )
    if int(frame["endpoint_nearest_top_lid"].sum()) != 30:
        raise ValueError("Expected 30 formal z-high endpoint events")
    return frame


def extract_histories(
    events: pd.DataFrame,
    case_root: Path,
    *,
    domain_z_m: float,
    outlet_m: float,
    dt_s: float,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Extract only the formal event particles from immutable saved dump frames."""

    history_rows: list[dict[str, object]] = []
    source_rows: list[dict[str, object]] = []
    for run_id, event_subset in events.groupby("run_id", sort=True):
        case_dir = case_root / str(run_id)
        if not case_dir.is_dir():
            raise FileNotFoundError(f"Formal case directory is missing: {case_dir}")
        maximum_step = int(event_subset["first_crossing_step"].max())
        paths = sorted_dump_paths(case_dir, maximum_timestep=maximum_step)
        if not paths:
            raise ValueError(f"No saved frames found for {run_id}")
        requested = {
            int(row.particle_id): row
            for row in event_subset.itertuples(index=False)
        }
        source_files: list[dict[str, object]] = []
        for path in paths:
            frame = read_type2_frame(path)
            source_files.append(
                {
                    "name": path.name,
                    "timestep": int(frame.timestep),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
            index_by_id = {
                int(particle_id): index
                for index, particle_id in enumerate(frame.ids)
                if int(particle_id) in requested
            }
            for particle_id, record in requested.items():
                crossing_step = int(record.first_crossing_step)
                if frame.timestep > crossing_step or particle_id not in index_by_id:
                    continue
                index = index_by_id[particle_id]
                radius_m = float(frame.radii[index])
                expected_radius = float(record.first_crossing_particle_radius_m)
                if not np.isclose(radius_m, expected_radius, rtol=0.0, atol=1.0e-12):
                    raise ValueError(f"Radius changed for {run_id} particle {particle_id}")
                fine_diameter_m = 2.0 * radius_m
                bed_diameter_m = fine_diameter_m / float(record.df_over_dp)
                clearance_m = domain_z_m - float(frame.z[index]) - radius_m
                if clearance_m < -0.1 * fine_diameter_m:
                    raise ValueError(
                        f"Top-lid overlap exceeds 0.1 fine diameter for {run_id} "
                        f"particle {particle_id} at step {frame.timestep}"
                    )
                history_rows.append(
                    {
                        "run_id": str(run_id),
                        "particle_id": particle_id,
                        "endpoint_nearest_top_lid": bool(
                            record.endpoint_nearest_top_lid
                        ),
                        "first_crossing_step": crossing_step,
                        "first_crossing_time_s": crossing_step * dt_s,
                        "timestep": int(frame.timestep),
                        "time_s": frame.timestep * dt_s,
                        "lag_to_crossing_s": (crossing_step - frame.timestep) * dt_s,
                        "x_m": float(frame.x[index]),
                        "y_m": float(frame.y[index]),
                        "z_m": float(frame.z[index]),
                        "radius_m": radius_m,
                        "top_lid_surface_clearance_m": clearance_m,
                        "top_lid_clearance_over_df": clearance_m / fine_diameter_m,
                        "top_lid_clearance_over_dp": clearance_m / bed_diameter_m,
                        "top_lid_overlap_over_df": max(
                            0.0, -clearance_m / fine_diameter_m
                        ),
                        "upstream_of_outlet": bool(float(frame.x[index]) < outlet_m),
                        "within_0p5df_top_lid": bool(
                            clearance_m <= 0.5 * fine_diameter_m
                        ),
                        "within_1df_top_lid": bool(
                            clearance_m <= fine_diameter_m
                        ),
                        "within_0p5dp_top_lid": bool(
                            clearance_m <= 0.5 * bed_diameter_m
                        ),
                        "within_1dp_top_lid": bool(
                            clearance_m <= bed_diameter_m
                        ),
                    }
                )
        source_rows.append(
            {
                "run_id": str(run_id),
                "case_dir": str(case_dir.resolve()),
                "frame_count": len(source_files),
                "maximum_read_timestep": maximum_step,
                "files": source_files,
            }
        )

    history = pd.DataFrame(history_rows).sort_values(
        ["run_id", "particle_id", "timestep"]
    )
    expected_keys = set(
        zip(events["run_id"].astype(str), events["particle_id"].astype(int))
    )
    observed_keys = set(zip(history["run_id"], history["particle_id"]))
    if observed_keys != expected_keys:
        raise ValueError("One or more formal events lack saved-frame histories")

    for record in events.itertuples(index=False):
        subset = history[
            (history["run_id"] == str(record.run_id))
            & (history["particle_id"] == int(record.particle_id))
        ]
        crossing = subset[subset["timestep"] == int(record.first_crossing_step)]
        if len(crossing) != 1:
            raise ValueError(
                f"Expected one resolved crossing frame for {record.run_id} "
                f"particle {record.particle_id}"
            )
        row = crossing.iloc[0]
        if not np.isclose(
            float(row["y_m"]),
            float(record.first_crossing_upper_y_m),
            rtol=0.0,
            atol=1.0e-10,
        ) or not np.isclose(
            float(row["z_m"]),
            float(record.first_crossing_upper_z_m),
            rtol=0.0,
            atol=1.0e-10,
        ):
            raise ValueError("Raw crossing coordinate does not match the formal table")
    return history, source_rows


def consecutive_recent_true(pre: pd.DataFrame, field: str) -> tuple[int, float]:
    """Return recent consecutive true frames and their saved-time span."""

    ordered = pre.sort_values("timestep", ascending=False)
    count = 0
    times: list[float] = []
    for row in ordered.itertuples(index=False):
        if not bool(getattr(row, field)):
            break
        count += 1
        times.append(float(row.time_s))
    span_s = 0.0
    if len(times) >= 2:
        span_s = max(times) - min(times)
    return count, span_s


def summarize_histories(
    events: pd.DataFrame,
    history: pd.DataFrame,
    *,
    dt_s: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Build event and fixed-lag summaries from extracted formal histories."""

    event_rows: list[dict[str, object]] = []
    history = history.copy()
    history["saved_frame_index_before_crossing"] = history.groupby(
        ["run_id", "particle_id"]
    )["timestep"].rank(method="dense", ascending=False).astype(int) - 1
    for record in events.itertuples(index=False):
        subset = history[
            (history["run_id"] == str(record.run_id))
            & (history["particle_id"] == int(record.particle_id))
        ].sort_values("timestep")
        pre = subset[
            (subset["timestep"] < int(record.first_crossing_step))
            & subset["upstream_of_outlet"]
        ]
        if pre.empty:
            raise ValueError("A resolved formal event lacks a saved upstream frame")
        count_1df, span_1df_s = consecutive_recent_true(pre, "within_1df_top_lid")
        count_0p5df, span_0p5df_s = consecutive_recent_true(
            pre, "within_0p5df_top_lid"
        )
        count_1dp, span_1dp_s = consecutive_recent_true(pre, "within_1dp_top_lid")
        count_0p5dp, span_0p5dp_s = consecutive_recent_true(
            pre, "within_0p5dp_top_lid"
        )
        last_pre = pre.iloc[-1]
        event_rows.append(
            {
                "run_id": str(record.run_id),
                "particle_id": int(record.particle_id),
                "endpoint_nearest_top_lid": bool(
                    record.endpoint_nearest_top_lid
                ),
                "saved_frame_count_through_crossing": int(len(subset)),
                "saved_upstream_frame_count": int(len(pre)),
                "saved_frame_interval_median_s": float(
                    np.median(np.diff(subset["time_s"]))
                ),
                "ever_within_1df_before_crossing": bool(
                    pre["within_1df_top_lid"].any()
                ),
                "ever_within_0p5df_before_crossing": bool(
                    pre["within_0p5df_top_lid"].any()
                ),
                "ever_within_1dp_before_crossing": bool(
                    pre["within_1dp_top_lid"].any()
                ),
                "ever_within_0p5dp_before_crossing": bool(
                    pre["within_0p5dp_top_lid"].any()
                ),
                "last_pre_frame_within_1df": bool(last_pre["within_1df_top_lid"]),
                "last_pre_frame_within_0p5df": bool(
                    last_pre["within_0p5df_top_lid"]
                ),
                "last_pre_frame_within_1dp": bool(last_pre["within_1dp_top_lid"]),
                "last_pre_frame_within_0p5dp": bool(
                    last_pre["within_0p5dp_top_lid"]
                ),
                "last_pre_clearance_over_df": float(
                    last_pre["top_lid_clearance_over_df"]
                ),
                "last_pre_clearance_over_dp": float(
                    last_pre["top_lid_clearance_over_dp"]
                ),
                "minimum_pre_clearance_over_df": float(
                    pre["top_lid_clearance_over_df"].min()
                ),
                "pre_frames_within_1df": int(pre["within_1df_top_lid"].sum()),
                "pre_frames_within_0p5df": int(
                    pre["within_0p5df_top_lid"].sum()
                ),
                "consecutive_recent_pre_frames_within_1df": count_1df,
                "consecutive_recent_pre_span_within_1df_s": span_1df_s,
                "consecutive_recent_pre_frames_within_0p5df": count_0p5df,
                "consecutive_recent_pre_span_within_0p5df_s": span_0p5df_s,
                "consecutive_recent_pre_frames_within_1dp": count_1dp,
                "consecutive_recent_pre_span_within_1dp_s": span_1dp_s,
                "consecutive_recent_pre_frames_within_0p5dp": count_0p5dp,
                "consecutive_recent_pre_span_within_0p5dp_s": span_0p5dp_s,
            }
        )
    event_summary = pd.DataFrame(event_rows).sort_values(
        ["run_id", "particle_id"]
    )

    lag_rows: list[dict[str, object]] = []
    for label, endpoint_top in (("top_lid_endpoint", True), ("other_endpoint", False)):
        group = history[history["endpoint_nearest_top_lid"] == endpoint_top]
        for frame_index in (0, 1, 2, 4, 8):
            subset = group[
                group["saved_frame_index_before_crossing"] == frame_index
            ]
            lag_rows.append(
                {
                    "endpoint_group": label,
                    "saved_frame_index_before_crossing": frame_index,
                    "available_event_count": int(len(subset)),
                    "median_lag_to_crossing_s": (
                        float(subset["lag_to_crossing_s"].median())
                        if len(subset)
                        else float("nan")
                    ),
                    "within_1df_top_lid_count": int(
                        subset["within_1df_top_lid"].sum()
                    ),
                    "within_0p5df_top_lid_count": int(
                        subset["within_0p5df_top_lid"].sum()
                    ),
                    "within_1dp_top_lid_count": int(
                        subset["within_1dp_top_lid"].sum()
                    ),
                    "within_0p5dp_top_lid_count": int(
                        subset["within_0p5dp_top_lid"].sum()
                    ),
                    "median_top_lid_clearance_over_df": (
                        float(subset["top_lid_clearance_over_df"].median())
                        if len(subset)
                        else float("nan")
                    ),
                    "median_top_lid_clearance_over_dp": (
                        float(subset["top_lid_clearance_over_dp"].median())
                        if len(subset)
                        else float("nan")
                    ),
                }
            )
    lag_summary = pd.DataFrame(lag_rows)

    top_events = event_summary[event_summary["endpoint_nearest_top_lid"]]
    condition_rows: list[dict[str, object]] = []
    for run_id, group in top_events.groupby("run_id", sort=True):
        four_frame_count = int(
            (group["consecutive_recent_pre_frames_within_1dp"] >= 4).sum()
        )
        condition_rows.append(
            {
                "run_id": str(run_id),
                "top_lid_event_count": int(len(group)),
                "last_pre_frame_within_1dp_count": int(
                    group["last_pre_frame_within_1dp"].sum()
                ),
                "at_least_4_consecutive_recent_pre_frames_within_1dp_count": (
                    four_frame_count
                ),
                "at_least_4_consecutive_recent_pre_frames_within_1dp_fraction": (
                    four_frame_count / len(group)
                ),
                "median_consecutive_recent_pre_frames_within_1dp": float(
                    group["consecutive_recent_pre_frames_within_1dp"].median()
                ),
                "median_consecutive_recent_pre_span_within_1dp_s": float(
                    group["consecutive_recent_pre_span_within_1dp_s"].median()
                ),
            }
        )
    condition_summary = pd.DataFrame(condition_rows)
    loro_fractions: list[float] = []
    for omitted in condition_summary["run_id"]:
        retained = top_events[top_events["run_id"] != omitted]
        if len(retained):
            loro_fractions.append(
                float(
                    (
                        retained["consecutive_recent_pre_frames_within_1dp"] >= 4
                    ).mean()
                )
            )

    def group_result(endpoint_top: bool) -> dict[str, object]:
        group = event_summary[
            event_summary["endpoint_nearest_top_lid"] == endpoint_top
        ]
        return {
            "event_count": int(len(group)),
            "ever_within_1df_before_crossing": int(
                group["ever_within_1df_before_crossing"].sum()
            ),
            "ever_within_0p5df_before_crossing": int(
                group["ever_within_0p5df_before_crossing"].sum()
            ),
            "last_pre_frame_within_1df": int(
                group["last_pre_frame_within_1df"].sum()
            ),
            "last_pre_frame_within_0p5df": int(
                group["last_pre_frame_within_0p5df"].sum()
            ),
            "ever_within_1dp_before_crossing": int(
                group["ever_within_1dp_before_crossing"].sum()
            ),
            "ever_within_0p5dp_before_crossing": int(
                group["ever_within_0p5dp_before_crossing"].sum()
            ),
            "last_pre_frame_within_1dp": int(
                group["last_pre_frame_within_1dp"].sum()
            ),
            "last_pre_frame_within_0p5dp": int(
                group["last_pre_frame_within_0p5dp"].sum()
            ),
            "events_with_at_least_2_consecutive_recent_pre_frames_within_1df": int(
                (
                    group["consecutive_recent_pre_frames_within_1df"] >= 2
                ).sum()
            ),
            "events_with_at_least_4_consecutive_recent_pre_frames_within_1df": int(
                (
                    group["consecutive_recent_pre_frames_within_1df"] >= 4
                ).sum()
            ),
            "median_consecutive_recent_pre_frames_within_1df": float(
                group["consecutive_recent_pre_frames_within_1df"].median()
            ),
            "median_consecutive_recent_pre_span_within_1df_s": float(
                group["consecutive_recent_pre_span_within_1df_s"].median()
            ),
            "events_with_at_least_2_consecutive_recent_pre_frames_within_1dp": int(
                (
                    group["consecutive_recent_pre_frames_within_1dp"] >= 2
                ).sum()
            ),
            "events_with_at_least_4_consecutive_recent_pre_frames_within_1dp": int(
                (
                    group["consecutive_recent_pre_frames_within_1dp"] >= 4
                ).sum()
            ),
            "median_consecutive_recent_pre_frames_within_1dp": float(
                group["consecutive_recent_pre_frames_within_1dp"].median()
            ),
            "median_consecutive_recent_pre_span_within_1dp_s": float(
                group["consecutive_recent_pre_span_within_1dp_s"].median()
            ),
            "median_last_pre_clearance_over_df": float(
                group["last_pre_clearance_over_df"].median()
            ),
            "median_last_pre_clearance_over_dp": float(
                group["last_pre_clearance_over_dp"].median()
            ),
        }

    result = {
        "schema_version": 1,
        "status": "complete_saved_frame_top_lid_persistence",
        "formal_event_count": int(len(event_summary)),
        "top_lid_endpoint": group_result(True),
        "other_endpoint": group_result(False),
        "top_lid_condition_count": int(len(condition_summary)),
        "top_lid_conditions_with_majority_at_least_4_consecutive_recent_pre_frames_within_1dp": int(
            (
                condition_summary[
                    "at_least_4_consecutive_recent_pre_frames_within_1dp_fraction"
                ]
                > 0.5
            ).sum()
        ),
        "top_lid_conditions_with_all_events_at_least_4_consecutive_recent_pre_frames_within_1dp": int(
            (
                condition_summary[
                    "at_least_4_consecutive_recent_pre_frames_within_1dp_fraction"
                ]
                == 1.0
            ).sum()
        ),
        "leave_one_condition_out_at_least_4_consecutive_recent_pre_frames_within_1dp_fraction_min": min(
            loro_fractions
        ) if loro_fractions else None,
        "leave_one_condition_out_at_least_4_consecutive_recent_pre_frames_within_1dp_fraction_max": max(
            loro_fractions
        ) if loro_fractions else None,
        "sampling_scope": (
            "Repeated saved-frame positions from first observation through the "
            "resolved first outlet-crossing frame. Consecutive spans are lower "
            "bounds between discrete saved times and do not prove continuous "
            "wall contact or resolve forces or local gas flux."
        ),
        "clearance_sign_convention": (
            "Surface clearance is signed. Small negative values are retained as "
            "resolved soft-contact overlap; overlaps larger than 0.1 fine-particle "
            "diameter are rejected."
        ),
        "maximum_saved_top_lid_overlap_over_df": float(
            history["top_lid_overlap_over_df"].max()
        ),
        "dt_s": dt_s,
    }
    return event_summary, lag_summary, condition_summary, result


def analyze(
    event_path: Path,
    case_root: Path,
    out_dir: Path,
    *,
    domain_z_m: float,
    outlet_m: float,
    dt_s: float,
) -> dict[str, object]:
    """Run extraction, summarize persistence and write bound evidence files."""

    events = validate_events(pd.read_csv(event_path), dt_s)
    history, sources = extract_histories(
        events,
        case_root,
        domain_z_m=domain_z_m,
        outlet_m=outlet_m,
        dt_s=dt_s,
    )
    event_summary, lag_summary, condition_summary, result = summarize_histories(
        events, history, dt_s=dt_s
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "history": out_dir / "open_outlet_top_lid_multiframe_history.csv",
        "events": out_dir / "open_outlet_top_lid_multiframe_events.csv",
        "fixed_lags": out_dir / "open_outlet_top_lid_multiframe_fixed_lags.csv",
        "conditions": out_dir / "open_outlet_top_lid_multiframe_conditions.csv",
    }
    history.to_csv(paths["history"], index=False)
    event_summary.to_csv(paths["events"], index=False)
    lag_summary.to_csv(paths["fixed_lags"], index=False)
    condition_summary.to_csv(paths["conditions"], index=False)
    result.update(
        {
            "event_table": {
                "path": str(event_path.resolve()),
                "sha256": sha256(event_path),
            },
            "domain_z_m": domain_z_m,
            "outlet_m": outlet_m,
            "raw_sources": sources,
            "outputs": {
                name: {
                    "path": str(path.resolve()),
                    "rows": int(
                        {
                            "history": len(history),
                            "events": len(event_summary),
                            "fixed_lags": len(lag_summary),
                            "conditions": len(condition_summary),
                        }[name]
                    ),
                    "sha256": sha256(path),
                }
                for name, path in paths.items()
            },
        }
    )
    result_path = out_dir / "open_outlet_top_lid_multiframe_persistence.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        "TOP_LID_MULTIFRAME_COMPLETE "
        f"top_last_pre={result['top_lid_endpoint']['last_pre_frame_within_1df']}/"
        f"{result['top_lid_endpoint']['event_count']} "
        f"top_four_frames_1dp="
        f"{result['top_lid_endpoint']['events_with_at_least_4_consecutive_recent_pre_frames_within_1dp']}/"
        f"{result['top_lid_endpoint']['event_count']}"
    )
    return result


def parse_args() -> argparse.Namespace:
    """Parse immutable formal event, case-root and geometry inputs."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-table", type=Path, required=True)
    parser.add_argument("--case-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--domain-z-m", type=float, default=0.0130721375589)
    parser.add_argument("--outlet-m", type=float, default=0.045)
    parser.add_argument("--dt-s", type=float, default=5.0e-10)
    return parser.parse_args()


def main() -> None:
    """Execute the saved-frame persistence analysis."""

    args = parse_args()
    analyze(
        args.event_table.resolve(),
        args.case_root.resolve(),
        args.out.resolve(),
        domain_z_m=args.domain_z_m,
        outlet_m=args.outlet_m,
        dt_s=args.dt_s,
    )


if __name__ == "__main__":
    main()
