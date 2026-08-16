#!/usr/bin/env python3
"""Plan one terminal-collection extension for the nominal published benchmark."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import pandas as pd


def load(path: Path, name: str):
    """Load a sibling analysis module."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(
    case_dir: Path,
    intended: int,
    analyzer,
    builder,
    iteration: int,
    minimum_fraction: float = 0.95,
    recent_window_s: float = 0.1,
    maximum_recent_fraction: float = 0.005,
    chunk_s: float = 0.5,
    maximum_post_feed_s: float = 3.0,
    materialize: bool = True,
) -> dict[str, object]:
    """Evaluate terminal collection and optionally write one bounded continuation."""
    events, maximum_observed_in_domain, final_step = analyzer.first_crossing_events(case_dir)
    conservation = analyzer.audit_transport_log_conservation(case_dir)
    inserted = analyzer.realized_supplied_count(
        conservation, maximum_observed_in_domain
    )
    insertion_step = conservation["insertion_final_step"]
    if inserted != intended or conservation["insertion_final_count"] != intended:
        raise RuntimeError("Nominal terminal extension requires complete insertion")
    if final_step is None or insertion_step is None:
        raise RuntimeError("Nominal terminal extension lacks timestep evidence")
    post_feed_s = (final_step - int(insertion_step)) * analyzer.BENCHMARK_DT_S
    crossing_fraction = len(events) / intended
    recent_cutoff = final_step - recent_window_s / analyzer.BENCHMARK_DT_S
    recent_count = int((events["crossing_step"] > recent_cutoff).sum()) if not events.empty else 0
    recent_fraction = recent_count / intended
    complete = crossing_fraction >= minimum_fraction and recent_fraction <= maximum_recent_fraction
    result: dict[str, object] = {
        "status": "terminal_complete" if complete else "extension_required",
        "run_id": case_dir.name,
        "iteration": iteration,
        "inserted_particles": inserted,
        "maximum_observed_in_domain": maximum_observed_in_domain,
        "crossed_particles": len(events),
        "crossing_fraction": crossing_fraction,
        "recent_window_s": recent_window_s,
        "recent_crossing_count": recent_count,
        "recent_crossing_fraction": recent_fraction,
        "minimum_crossing_fraction": minimum_fraction,
        "maximum_recent_crossing_fraction": maximum_recent_fraction,
        "post_feed_observation_time_s": post_feed_s,
        "maximum_post_feed_observation_time_s": maximum_post_feed_s,
        "final_timestep": final_step,
        "final_insertion_timestep": insertion_step,
        "extra_steps": 0,
        "launcher": "",
    }
    if complete:
        return result
    remaining_s = maximum_post_feed_s - post_feed_s
    if remaining_s <= 0.0:
        result.update(
            {
                "status": "terminal_cap_reached",
                "failure_reason": (
                    f"Terminal collection failed by {maximum_post_feed_s:g} s: "
                    f"crossing={crossing_fraction:g}, recent={recent_fraction:g}"
                ),
            }
        )
        return result
    extension_s = min(chunk_s, remaining_s)
    extra_steps = int(math.ceil(extension_s / analyzer.BENCHMARK_DT_S))
    tag = f"terminal_{iteration:02d}"
    if materialize:
        _, launcher = builder.materialize_extension(case_dir, extra_steps, tag)
    else:
        _, launcher = builder.extension_paths(case_dir, tag)
    result.update({"extra_steps": extra_steps, "launcher": str(launcher)})
    return result


def parse_args() -> argparse.Namespace:
    """Parse case, modules, iteration, and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--intended", type=int, default=6000)
    parser.add_argument("--analyzer", required=True)
    parser.add_argument("--extension-builder", required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Evaluate and report deterministic extension paths without writing them.",
    )
    return parser.parse_args()


def main() -> int:
    """Write one terminal-state decision."""
    args = parse_args()
    result = evaluate(
        Path(args.case_dir).resolve(),
        args.intended,
        load(Path(args.analyzer).resolve(), "benchmark_analysis"),
        load(Path(args.extension_builder).resolve(), "benchmark_extension"),
        args.iteration,
        materialize=not args.audit_only,
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
