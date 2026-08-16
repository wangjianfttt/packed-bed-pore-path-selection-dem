#!/usr/bin/env python3
"""Plan restart continuations from realized benchmark insertion completion."""

from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path

import pandas as pd


def load_module(path: Path, name: str):
    """Load a local analysis module from an explicit path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plan(
    manifest: pd.DataFrame,
    analyzer,
    extension_builder,
    minimum_post_feed_s: float,
    safety_steps: int,
) -> pd.DataFrame:
    """Audit every case and materialize only necessary no-insertion extensions."""
    if minimum_post_feed_s <= 0.0 or safety_steps < 0:
        raise ValueError("Post-feed duration must be positive and safety steps nonnegative")
    rows = []
    incomplete_insertions = []
    for record in manifest.to_dict(orient="records"):
        case_dir = Path(str(record["case_dir"]))
        events, maximum_observed_in_domain, final_step = analyzer.first_crossing_events(case_dir)
        conservation = analyzer.audit_transport_log_conservation(case_dir)
        inserted = analyzer.realized_supplied_count(
            conservation, maximum_observed_in_domain
        )
        intended = int(record["fine_particles"])
        insertion_step = conservation["insertion_final_step"]
        if inserted != intended or conservation["insertion_final_count"] != intended:
            incomplete_insertions.append(str(record["run_id"]))
            status = "insertion_incomplete"
            post_feed_s = float("nan")
            extra_steps = 0
            launcher = ""
        elif final_step is None or insertion_step is None:
            raise ValueError(f"Missing final or insertion timestep for {record['run_id']}")
        else:
            post_feed_s = (final_step - int(insertion_step)) * analyzer.BENCHMARK_DT_S
            deficit_s = max(0.0, minimum_post_feed_s - post_feed_s)
            if deficit_s > 0.0:
                extra_steps = int(math.ceil(deficit_s / analyzer.BENCHMARK_DT_S)) + safety_steps
                _, launcher_path = extension_builder.materialize_extension(
                    case_dir, extra_steps, "postfeed_auto"
                )
                launcher = str(launcher_path)
                status = "extension_required"
            else:
                extra_steps = 0
                launcher = ""
                status = "window_complete"
        rows.append(
            {
                "run_id": record["run_id"],
                "case_dir": str(case_dir),
                "intended_particles": intended,
                "inserted_particles": inserted,
                "final_timestep": final_step,
                "final_insertion_timestep": insertion_step,
                "post_feed_observation_time_s": post_feed_s,
                "minimum_post_feed_observation_time_s": minimum_post_feed_s,
                "extra_steps": extra_steps,
                "launcher": launcher,
                "status": status,
                "crossed_count_before_extension": len(events),
            }
        )
    output = pd.DataFrame(rows)
    if incomplete_insertions:
        raise RuntimeError(
            "Cannot use a no-insertion continuation for incomplete cases: "
            + ", ".join(incomplete_insertions)
        )
    return output


def parse_args() -> argparse.Namespace:
    """Parse manifest, module, duration, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--analyzer", required=True)
    parser.add_argument("--extension-builder", required=True)
    parser.add_argument("--minimum-post-feed", type=float, default=0.8)
    parser.add_argument("--safety-steps", type=int, default=100000)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write a machine-readable extension plan."""
    args = parse_args()
    analyzer = load_module(Path(args.analyzer).resolve(), "benchmark_analysis")
    builder = load_module(Path(args.extension_builder).resolve(), "benchmark_extension")
    output = plan(
        pd.read_csv(Path(args.manifest).resolve()),
        analyzer,
        builder,
        args.minimum_post_feed,
        args.safety_steps,
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(out, index=False)
    print(output[["run_id", "post_feed_observation_time_s", "extra_steps", "status"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
