#!/usr/bin/env python3
"""Quantify late preterminal CT trends without promoting endpoint claims."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


REQUIRED_COLUMNS = {
    "case_id",
    "source_timestep",
    "source_frame_fine_particle_count",
    "void_fraction_loss_phase_median",
    "void_fraction_loss_phase_min",
    "void_fraction_loss_phase_max",
    "euler_grid_phase_stable",
    "interface_grid_phase_stable",
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file using bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_bool(value: str) -> bool:
    """Parse an explicit CSV boolean."""
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"Expected True or False, received {value!r}")


def linear_slope_and_r2(x: list[float], y: list[float]) -> tuple[float, float]:
    """Return ordinary least-squares slope and R-squared."""
    x_mean = sum(x) / len(x)
    y_mean = sum(y) / len(y)
    sxx = sum((value - x_mean) ** 2 for value in x)
    if sxx <= 0.0:
        raise ValueError("Late CT timesteps are not distinct")
    slope = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y)) / sxx
    fitted = [y_mean + slope * (xi - x_mean) for xi in x]
    residual = sum((yi - fi) ** 2 for yi, fi in zip(y, fitted))
    total = sum((yi - y_mean) ** 2 for yi in y)
    r2 = 1.0 if total <= 0.0 else max(0.0, 1.0 - residual / total)
    return slope, r2


def load_rows(path: Path) -> list[dict[str, object]]:
    """Load and validate the temporal CT table."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CT columns: {sorted(missing)}")
        rows = []
        for raw in reader:
            minimum = float(raw["void_fraction_loss_phase_min"])
            median = float(raw["void_fraction_loss_phase_median"])
            maximum = float(raw["void_fraction_loss_phase_max"])
            if not minimum <= median <= maximum:
                raise ValueError("Grid-phase envelope is not ordered")
            rows.append(
                {
                    "case_id": raw["case_id"],
                    "source_timestep": int(raw["source_timestep"]),
                    "fine_count": int(raw["source_frame_fine_particle_count"]),
                    "median": median,
                    "minimum": minimum,
                    "maximum": maximum,
                    "span": maximum - minimum,
                    "euler_stable": parse_bool(raw["euler_grid_phase_stable"]),
                    "interface_stable": parse_bool(
                        raw["interface_grid_phase_stable"]
                    ),
                }
            )
    if not rows:
        raise ValueError("No CT temporal rows were found")
    return rows


def analyze_case(
    rows: list[dict[str, object]],
    *,
    injected_count: int,
    late_transition_count: int,
    relative_jump_limit: float,
) -> dict[str, object]:
    """Summarize one case after the injected population first reaches its target."""
    rows = sorted(rows, key=lambda row: int(row["source_timestep"]))
    timesteps = [int(row["source_timestep"]) for row in rows]
    if len(timesteps) != len(set(timesteps)):
        raise ValueError("Duplicate CT timestep within one case")
    postfeed = [row for row in rows if int(row["fine_count"]) == injected_count]
    if len(postfeed) < late_transition_count + 1:
        raise ValueError("Insufficient post-feed CT rows for the requested late window")
    late = postfeed[-(late_transition_count + 1) :]
    medians = [float(row["median"]) for row in late]
    changes = [later - earlier for earlier, later in zip(medians, medians[1:])]
    final_median = medians[-1]
    if final_median <= 0.0:
        raise ValueError("Late final void-fraction loss must be positive")
    x = [float(row["source_timestep"]) / 1.0e6 for row in late]
    slope, r2 = linear_slope_and_r2(x, medians)
    max_abs_change = max(abs(value) for value in changes)
    max_span = max(float(row["span"]) for row in late)
    minimum_change = min(changes)
    return {
        "snapshot_count": len(rows),
        "postfeed_snapshot_count": len(postfeed),
        "postfeed_first_timestep": int(postfeed[0]["source_timestep"]),
        "postfeed_latest_timestep": int(postfeed[-1]["source_timestep"]),
        "late_transition_count": late_transition_count,
        "late_window_start_timestep": int(late[0]["source_timestep"]),
        "late_window_end_timestep": int(late[-1]["source_timestep"]),
        "late_void_loss_median_start": medians[0],
        "late_void_loss_median_end": final_median,
        "late_void_loss_median_change": final_median - medians[0],
        "late_void_loss_median_minimum_step_change": minimum_change,
        "late_void_loss_median_maximum_step_change": max(changes),
        "late_void_loss_median_maximum_absolute_step_change": max_abs_change,
        "late_maximum_step_change_fraction_of_final": max_abs_change / final_median,
        "late_linear_slope_per_million_steps": slope,
        "late_linear_fit_r_squared": r2,
        "late_maximum_grid_phase_span": max_span,
        "late_maximum_grid_phase_span_fraction_of_final_median": (
            max_span / final_median
        ),
        "late_all_phase_envelope_minima_nonnegative": all(
            float(row["minimum"]) >= 0.0 for row in late
        ),
        "late_interface_grid_phase_stable_all": all(
            bool(row["interface_stable"]) for row in late
        ),
        "late_euler_grid_phase_stable_all": all(
            bool(row["euler_stable"]) for row in late
        ),
        "late_void_loss_nondecreasing": minimum_change >= -1.0e-15,
        "late_relative_jump_within_limit": (
            max_abs_change / final_median <= relative_jump_limit
        ),
        "late_no_abrupt_or_reversing_void_loss_change": (
            minimum_change >= -1.0e-15
            and max_abs_change / final_median <= relative_jump_limit
        ),
    }


def analyze(
    path: Path,
    *,
    injected_count: int,
    late_transition_count: int,
    relative_jump_limit: float,
) -> dict[str, object]:
    """Build the complete preterminal late-trend diagnostic."""
    if injected_count <= 0 or late_transition_count <= 0:
        raise ValueError("Injected count and late transition count must be positive")
    if not 0.0 < relative_jump_limit < 1.0:
        raise ValueError("Relative jump limit must be between zero and one")
    rows = load_rows(path)
    case_ids = sorted({str(row["case_id"]) for row in rows})
    cases = {
        case_id: analyze_case(
            [row for row in rows if row["case_id"] == case_id],
            injected_count=injected_count,
            late_transition_count=late_transition_count,
            relative_jump_limit=relative_jump_limit,
        )
        for case_id in case_ids
    }
    return {
        "schema_version": 1,
        "status": "complete_preterminal_ct_late_stability_diagnostic",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_scope": "preterminal_diagnostic_not_endpoint_evidence",
        "manuscript_terminal_claims_allowed": False,
        "source_csv": str(path.resolve()),
        "source_csv_sha256": sha256(path),
        "injected_fine_particle_count": injected_count,
        "late_transition_count": late_transition_count,
        "relative_single_step_jump_limit": relative_jump_limit,
        "case_count": len(cases),
        "cases": cases,
        "all_cases_late_no_abrupt_or_reversing_void_loss_change": all(
            bool(case["late_no_abrupt_or_reversing_void_loss_change"])
            for case in cases.values()
        ),
        "all_cases_late_interface_grid_phase_stable": all(
            bool(case["late_interface_grid_phase_stable_all"])
            for case in cases.values()
        ),
        "all_cases_late_euler_grid_phase_stable": all(
            bool(case["late_euler_grid_phase_stable_all"])
            for case in cases.values()
        ),
        "interpretation": (
            "This diagnostic checks for late preterminal reversals or single-frame "
            "jumps in the nine-phase void-loss envelope. It does not replace the "
            "target-step P4 analysis, and Euler or interface phase-sensitivity flags "
            "remain independent limitations."
        ),
    }


def write_case_table(path: Path, result: dict[str, object]) -> None:
    """Write one compact case-level table."""
    rows = [dict(case_id=case_id, **values) for case_id, values in result["cases"].items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--injected-count", type=int, default=30_000)
    parser.add_argument("--late-transition-count", type=int, default=8)
    parser.add_argument("--relative-jump-limit", type=float, default=0.05)
    args = parser.parse_args()
    result = analyze(
        args.csv,
        injected_count=args.injected_count,
        late_transition_count=args.late_transition_count,
        relative_jump_limit=args.relative_jump_limit,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_case_table(args.out_csv, result)
    print(
        "PRETERMINAL_CT_LATE_STABILITY "
        f"cases={result['case_count']} "
        "no_jump="
        f"{result['all_cases_late_no_abrupt_or_reversing_void_loss_change']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

