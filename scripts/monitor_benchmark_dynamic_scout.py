#!/usr/bin/env python3
"""Compare frozen and dynamic benchmark scouts at matched post-feed ages."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_analyzer(path: Path):
    """Load the published-benchmark analyzer module."""
    spec = importlib.util.spec_from_file_location("benchmark_analysis", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def counts_at_post_feed_ages(
    crossing_steps: np.ndarray,
    insertion_step: int,
    dt_s: float,
    ages_s: np.ndarray,
) -> np.ndarray:
    """Count first crossings by each requested age after final insertion."""
    steps = np.asarray(crossing_steps, dtype=float)
    ages = np.asarray(ages_s, dtype=float)
    if insertion_step < 0 or dt_s <= 0.0:
        raise ValueError("insertion_step and dt_s must be physically valid")
    if ages.ndim != 1 or np.any(ages < 0.0) or np.any(np.diff(ages) < 0.0):
        raise ValueError("ages_s must be a sorted nonnegative one-dimensional array")
    cutoffs = insertion_step + ages / dt_s
    return np.asarray([np.sum(steps <= cutoff) for cutoff in cutoffs], dtype=int)


def summarize_case(case_dir: Path, intended: int, analyzer) -> dict[str, object]:
    """Return insertion, crossing and terminal-flux state for one scout."""
    events, maximum_observed, final_step = analyzer.first_crossing_events(case_dir)
    conservation = analyzer.audit_transport_log_conservation(case_dir)
    inserted = analyzer.realized_supplied_count(conservation, maximum_observed)
    insertion_step = conservation.get("insertion_final_step")
    complete_insertion = bool(
        inserted == intended
        and conservation.get("insertion_final_count") == intended
        and insertion_step is not None
    )
    output_covers_insertion = bool(
        complete_insertion
        and final_step is not None
        and int(final_step) >= int(insertion_step)
    )
    result: dict[str, object] = {
        "run_id": case_dir.name,
        "intended_particles": intended,
        "inserted_particles": int(inserted),
        "complete_insertion": complete_insertion,
        "output_covers_insertion": output_covers_insertion,
        "crossed_particles_observed": int(len(events)),
        "final_timestep": final_step,
        "insertion_final_timestep": insertion_step,
        "crossing_steps": events["crossing_step"].astype(int).tolist(),
    }
    if output_covers_insertion:
        age = (int(final_step) - int(insertion_step)) * analyzer.BENCHMARK_DT_S
        recent_cutoff = int(final_step) - 0.1 / analyzer.BENCHMARK_DT_S
        recent = int((events["crossing_step"] > recent_cutoff).sum())
        result.update(
            {
                "post_feed_age_s": float(age),
                "crossing_fraction_observed": float(len(events) / intended),
                "recent_0p1s_crossings": recent,
                "recent_0p1s_fraction": float(recent / intended),
            }
        )
    return result


def compare_scouts(
    frozen: dict[str, object],
    dynamic: dict[str, object],
    dt_s: float,
    material_delta: float = 0.05,
) -> dict[str, object]:
    """Compare two case summaries without promoting either as validation."""
    if material_delta <= 0.0:
        raise ValueError("material_delta must be positive")
    report: dict[str, object] = {
        "schema_version": 1,
        "status": "monitoring_only",
        "formal_benchmark_eligible": False,
        "material_collection_fraction_delta": material_delta,
        "frozen": {k: v for k, v in frozen.items() if k != "crossing_steps"},
        "dynamic": {k: v for k, v in dynamic.items() if k != "crossing_steps"},
        "interpretation_scope": (
            "route-selection monitor only; formal frozen substitution remains governed "
            "by the 6,000-particle paired profiles and source-count validation"
        ),
    }
    if not frozen.get("complete_insertion") or not dynamic.get("complete_insertion"):
        report["comparison_status"] = "waiting_for_complete_insertion"
        return report
    if not frozen.get("output_covers_insertion") or not dynamic.get(
        "output_covers_insertion"
    ):
        report["comparison_status"] = "waiting_for_post_feed_output"
        return report
    common_age = min(
        float(frozen["post_feed_age_s"]), float(dynamic["post_feed_age_s"])
    )
    intended = int(frozen["intended_particles"])
    if intended != int(dynamic["intended_particles"]):
        raise ValueError("Frozen and dynamic scouts must use the same intended count")
    frozen_count = int(
        counts_at_post_feed_ages(
            np.asarray(frozen["crossing_steps"], dtype=int),
            int(frozen["insertion_final_timestep"]),
            dt_s,
            np.asarray([common_age]),
        )[0]
    )
    dynamic_count = int(
        counts_at_post_feed_ages(
            np.asarray(dynamic["crossing_steps"], dtype=int),
            int(dynamic["insertion_final_timestep"]),
            dt_s,
            np.asarray([common_age]),
        )[0]
    )
    delta = (dynamic_count - frozen_count) / intended
    report.update(
        {
            "comparison_status": "matched_age_available",
            "common_post_feed_age_s": common_age,
            "frozen_crossed_at_common_age": frozen_count,
            "dynamic_crossed_at_common_age": dynamic_count,
            "frozen_collection_fraction_at_common_age": frozen_count / intended,
            "dynamic_collection_fraction_at_common_age": dynamic_count / intended,
            "dynamic_minus_frozen_collection_fraction": delta,
            "material_dynamic_effect_signal": bool(abs(delta) > material_delta),
        }
    )
    return report


def parse_args() -> argparse.Namespace:
    """Parse the two scout cases, analyzer and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-case", required=True)
    parser.add_argument("--dynamic-case", required=True)
    parser.add_argument("--analyzer", required=True)
    parser.add_argument("--intended", type=int, default=3000)
    parser.add_argument("--material-delta", type=float, default=0.05)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the matched-age monitoring comparison."""
    args = parse_args()
    analyzer = load_analyzer(Path(args.analyzer).resolve())
    frozen = summarize_case(Path(args.frozen_case).resolve(), args.intended, analyzer)
    dynamic = summarize_case(Path(args.dynamic_case).resolve(), args.intended, analyzer)
    report = compare_scouts(
        frozen,
        dynamic,
        analyzer.BENCHMARK_DT_S,
        material_delta=args.material_delta,
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
