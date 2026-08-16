#!/usr/bin/env python3
"""Audit matched-physical-time packed-bed injection timestep convergence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_injection_loss_pair import audit_disappearances


def parse_args() -> argparse.Namespace:
    """Parse three case directories, their timesteps, and an output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        required=True,
        help="LABEL:CASE_DIRECTORY:TIMESTEP_S; provide from coarse to fine",
    )
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def summarize_case(label: str, directory: Path, dt_s: float) -> dict[str, object]:
    """Return conservation and robust speed extrema on a physical-time axis."""
    audit = audit_disappearances(directory)
    frames = audit["frame_extrema"]
    outside = max(
        (int(row["outside_physical_plane_center_count"]) for row in frames),
        default=0,
    )
    return {
        "label": label,
        "case_dir": str(directory),
        "dt_s": dt_s,
        "last_physical_time_s": (
            None if audit["last_frame_step"] is None else audit["last_frame_step"] * dt_s
        ),
        "gate_verdict": audit["gate_verdict"],
        "all_sampled_atom_conservation": audit["all_sampled_atom_conservation"],
        "disappearance_count": audit["disappearance_count"],
        "maximum_outside_center_count": outside,
        "maximum_speed_m_s": max(
            (float(row["maximum_speed_m_s"]) for row in frames), default=None
        ),
        "maximum_frame_p99_speed_m_s": max(
            (float(row["speed_p99_m_s"]) for row in frames), default=None
        ),
        "maximum_frame_p999_speed_m_s": max(
            (float(row["speed_p999_m_s"]) for row in frames), default=None
        ),
        "runtime_timestep_metrics": audit["runtime_timestep_metrics"],
    }


def relative_difference(left: float, right: float) -> float:
    """Return absolute difference normalized by the finer-case magnitude."""
    return abs(left - right) / max(abs(right), 1.0e-30)


def compare_cases(cases: list[dict[str, object]]) -> dict[str, object]:
    """Compare adjacent resolutions with a predeclared 10% speed-statistic gate."""
    comparisons: list[dict[str, object]] = []
    for coarse, fine in zip(cases, cases[1:]):
        metrics = {}
        for name in (
            "maximum_speed_m_s",
            "maximum_frame_p99_speed_m_s",
            "maximum_frame_p999_speed_m_s",
        ):
            left, right = coarse[name], fine[name]
            metrics[name] = (
                None
                if left is None or right is None
                else relative_difference(float(left), float(right))
            )
        comparisons.append(
            {
                "coarse": coarse["label"],
                "fine": fine["label"],
                "relative_differences": metrics,
            }
        )
    complete = all(case["gate_verdict"] == "passed_campaign_launched" for case in cases)
    integrity = all(
        case["all_sampled_atom_conservation"] is True
        and case["disappearance_count"] == 0
        and case["maximum_outside_center_count"] == 0
        for case in cases
    )
    finest = comparisons[-1] if comparisons else None
    converged = bool(
        complete
        and integrity
        and finest is not None
        and all(
            value is not None and float(value) <= 0.10
            for value in finest["relative_differences"].values()
        )
    )
    return {
        "cases": cases,
        "adjacent_resolution_comparisons": comparisons,
        "predeclared_relative_tolerance": 0.10,
        "all_cases_complete": complete,
        "all_cases_integrity_passed": integrity,
        "finest_pair_converged": converged,
        "interpretation_boundary": (
            "The gate tests numerical trajectory-speed statistics and exact particle "
            "accounting; it does not validate the physical drag model."
        ),
    }


def main() -> int:
    """Write the matched timestep-convergence audit."""
    args = parse_args()
    cases = []
    for item in args.case:
        label, raw_directory, raw_dt = item.split(":", 2)
        cases.append(summarize_case(label, Path(raw_directory).resolve(), float(raw_dt)))
    result = compare_cases(cases)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
