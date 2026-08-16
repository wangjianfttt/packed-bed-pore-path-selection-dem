#!/usr/bin/env python3
"""Audit one completed published-benchmark case without relaxing the full gate."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_benchmark_module(path: Path):
    """Load the production benchmark analyzer from an explicit file path."""
    spec = importlib.util.spec_from_file_location("published_benchmark_analysis", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load benchmark analyzer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recent_arrival_summary(
    elapsed_after_feed_s: np.ndarray,
    supplied_count: int,
    post_feed_s: float,
    windows_s: tuple[float, ...] = (0.1, 0.05, 0.01, 0.005),
) -> dict[str, dict[str, float | int]]:
    """Count collection-plane arrivals in trailing post-feed windows."""
    if supplied_count <= 0:
        raise ValueError("supplied_count must be positive")
    elapsed = np.asarray(elapsed_after_feed_s, dtype=float)
    finite = elapsed[np.isfinite(elapsed)]
    summary: dict[str, dict[str, float | int]] = {}
    for window in windows_s:
        if window <= 0.0:
            raise ValueError("arrival windows must be positive")
        count = int(np.sum((finite > post_feed_s - window) & (finite <= post_feed_s)))
        summary[f"latest_{window:g}_s"] = {
            "window_s": float(window),
            "arrival_count": count,
            "fraction_of_supplied": count / supplied_count,
        }
    return summary


def audit_case(
    case_dir: Path,
    experiment_path: Path,
    analyzer_path: Path,
    expected_fine_particles: int,
    expected_final_timestep: int,
    minimum_post_feed_s: float = 0.8,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Return a conservative single-case audit and its radial profile."""
    if expected_fine_particles <= 0 or expected_final_timestep <= 0:
        raise ValueError("Expected particle count and final timestep must be positive.")
    if not case_dir.is_dir():
        raise FileNotFoundError(f"Missing case directory: {case_dir}")
    experiment = pd.read_csv(experiment_path)
    module = load_benchmark_module(analyzer_path)
    events, maximum_observed_in_domain, final_step = module.first_crossing_events(case_dir)
    conservation = module.audit_transport_log_conservation(case_dir)
    inserted = module.realized_supplied_count(
        conservation, maximum_observed_in_domain
    )
    crossed = dict(
        zip(events["particle_id"].astype(int), events["crossing_radius_m"].astype(float))
    ) if not events.empty else {}
    interpolated = int(events["interpolated"].sum()) if not events.empty else 0
    fallback = len(events) - interpolated
    profile = module.area_normalized_collection_ratio(
        np.asarray(list(crossed.values()), dtype=float), normalization_count=inserted
    )
    comparison = module.comparison_metrics(profile, experiment)
    insertion_final_step = conservation["insertion_final_step"]
    post_feed_s = (
        float("nan") if final_step is None or insertion_final_step is None
        else (final_step - int(insertion_final_step)) * module.BENCHMARK_DT_S
    )
    events = events.copy()
    if not events.empty:
        events["cumulative_crossed_count"] = np.arange(1, len(events) + 1)
        events["cumulative_crossing_fraction_of_inserted"] = (
            events["cumulative_crossed_count"] / inserted
        )
        events["elapsed_after_final_insertion_s"] = (
            np.nan
            if insertion_final_step is None
            else (events["crossing_step"] - int(insertion_final_step))
            * module.BENCHMARK_DT_S
        )
    arrival_summary = (
        {}
        if inserted <= 0 or not np.isfinite(post_feed_s)
        else recent_arrival_summary(
            (
                np.asarray([], dtype=float)
                if events.empty
                else events["elapsed_after_final_insertion_s"].to_numpy(dtype=float)
            ),
            inserted,
            post_feed_s,
        )
    )
    run_id = case_dir.name
    requested_rate = module.requested_particle_rate(case_dir)
    realized_feed_duration = (
        float("nan")
        if insertion_final_step is None
        else int(insertion_final_step) * module.BENCHMARK_DT_S
    )
    realized_particle_rate = (
        float("nan")
        if not np.isfinite(realized_feed_duration) or realized_feed_duration <= 0.0
        else inserted / realized_feed_duration
    )
    realized_mass_rate = (
        realized_particle_rate
        * (4.0 / 3.0)
        * np.pi
        * module.FINE_RADIUS_M**3
        * module.FINE_DENSITY_KG_M3
    )
    final_dump = case_dir / f"{run_id}_fine_final.dump"
    restart = case_dir / f"{run_id}.restart"
    output_complete = final_dump.is_file() and final_dump.stat().st_size > 0 and restart.is_file() and restart.stat().st_size > 0
    checks = {
        "output_complete": output_complete,
        "inserted_count_matches": inserted == expected_fine_particles,
        "final_timestep_matches": final_step == expected_final_timestep,
        "thermo_atom_conservation_passed": bool(conservation["thermo_atom_conservation_passed"]),
        "solver_fatal_signature_absent": not bool(conservation["solver_fatal_signature"]),
        "post_feed_observation_window_complete": bool(
            np.isfinite(post_feed_s) and post_feed_s >= minimum_post_feed_s
        ),
    }
    audit = {
        "status": "single_case_complete_audit" if all(checks.values()) else "single_case_audit_failed",
        "manuscript_eligible": False,
        "eligibility_reason": "The complete eleven-case sensitivity matrix has not yet passed its production gate.",
        "run_id": run_id,
        "checks": checks,
        "expected_fine_particles": expected_fine_particles,
        "inserted_final": inserted,
        "maximum_observed_in_domain": maximum_observed_in_domain,
        "expected_final_timestep": expected_final_timestep,
        "final_timestep": final_step,
        "minimum_post_feed_observation_time_s": minimum_post_feed_s,
        "post_feed_observation_time_s": post_feed_s,
        "crossed_count": len(crossed),
        "crossing_fraction": 0.0 if inserted == 0 else len(crossed) / inserted,
        "interpolated_crossing_count": interpolated,
        "fallback_crossing_count": fallback,
        "requested_particle_rate_s": requested_rate,
        "realized_feed_duration_s": realized_feed_duration,
        "realized_particle_rate_s": realized_particle_rate,
        "realized_mass_rate_kg_s": realized_mass_rate,
        "relative_error_from_experimental_mass_rate": abs(
            realized_mass_rate - module.TARGET_EXPERIMENTAL_MASS_RATE_KG_S
        )
        / module.TARGET_EXPERIMENTAL_MASS_RATE_KG_S,
        "recent_arrivals": arrival_summary,
        "profile_normalization_basis": "realized_inserted_particle_count",
        "comparison_with_digitized_experiment": comparison,
        "conservation": conservation,
        "validation_boundary": "Gravity/contact-driven radial dispersion only; not gas-solid coupling or BTC validation.",
    }
    return audit, profile, events


def parse_args() -> argparse.Namespace:
    """Parse the completed case and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--analyzer", required=True)
    parser.add_argument("--expected-fine", required=True, type=int)
    parser.add_argument("--expected-final-timestep", required=True, type=int)
    parser.add_argument("--minimum-post-feed", default=0.8, type=float)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the single-case JSON audit and radial profile CSV."""
    args = parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    audit, profile, events = audit_case(
        Path(args.case_dir).resolve(),
        Path(args.experiment).resolve(),
        Path(args.analyzer).resolve(),
        args.expected_fine,
        args.expected_final_timestep,
        args.minimum_post_feed,
    )
    (out / "single_case_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    profile.to_csv(out / "single_case_radial_profile.csv", index=False)
    events.to_csv(out / "single_case_first_passage_events.csv", index=False)
    print(json.dumps(audit, indent=2))
    return 0 if audit["status"] == "single_case_complete_audit" else 2


if __name__ == "__main__":
    raise SystemExit(main())
