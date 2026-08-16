#!/usr/bin/env python3
"""Combine completed and immutable-prefix BTC reporting-level times."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Any


RUN_RE = re.compile(
    r"_df(?P<df>[0-9p]+)_ug(?P<ug>[0-9p]+)_b(?P<bed>\d+)_r(?P<release>\d+)_t"
)
LEVEL_FIELDS = {
    0.005: (
        "first_btc_0p005_interval_lower_s",
        "first_btc_0p005_interval_upper_s",
    ),
    0.01: (
        "first_btc_0p01_interval_lower_s",
        "first_btc_0p01_interval_upper_s",
    ),
    0.02: (
        "first_btc_0p02_interval_lower_s",
        "first_btc_0p02_interval_upper_s",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode_number(token: str) -> float:
    return float(token.replace("p", "."))


def synthesize(
    audit_path: Path,
    completed_results_path: Path,
    required_realizations: int,
) -> dict[str, Any]:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit.get("all_checks_passed"):
        raise ValueError("immutable prefix audit did not pass")
    if audit.get("manuscript_claims_allowed") is not False:
        raise ValueError("prefix audit must remain outside manuscript evidence")
    missing_run_id = audit["case_id"]
    match = RUN_RE.search(missing_run_id)
    if match is None:
        raise ValueError(f"cannot parse case coordinates from {missing_run_id}")
    df_over_dp = decode_number(match.group("df"))
    gas_velocity = decode_number(match.group("ug"))
    bed_seed = int(match.group("bed"))
    missing_release_seed = int(match.group("release"))

    prefix_by_level: dict[float, dict[str, Any]] = {}
    for row in audit.get("reporting_levels", []):
        level = float(row["btc_reporting_level"])
        prefix_by_level[level] = {
            "run_id": missing_run_id,
            "release_seed": missing_release_seed,
            "first_reached_time_interval_s": [
                float(row["first_reached_time_interval_s"][0]),
                float(row["first_reached_time_interval_s"][1]),
            ],
            "minimum_unique_outlet_crossings": int(
                row["minimum_unique_outlet_crossings"]
            ),
            "source": "immutable_running_prefix",
        }
    if set(prefix_by_level) != set(LEVEL_FIELDS):
        raise ValueError("prefix audit must contain the 0.5%, 1%, and 2% levels")

    with completed_results_path.open(newline="", encoding="utf-8") as handle:
        completed_rows = list(csv.DictReader(handle))
    completed: list[dict[str, Any]] = []
    for row in completed_rows:
        groups = set(row["groups"].split(";"))
        if "criterion_sensitivity" not in groups:
            continue
        if abs(float(row["df_over_dp"]) - df_over_dp) > 1e-12:
            continue
        if abs(float(row["gas_velocity_m_s"]) - gas_velocity) > 1e-12:
            continue
        if int(row["bed_seed"]) != bed_seed:
            continue
        release_seed = int(row["release_seed"])
        if release_seed == missing_release_seed:
            raise ValueError("missing trajectory already exists in completed results")
        levels: dict[float, list[float]] = {}
        for level, (lower_field, upper_field) in LEVEL_FIELDS.items():
            if not row[lower_field] or not row[upper_field]:
                raise ValueError(
                    f"completed case did not reach {level:g}: {row['run_id']}"
                )
            levels[level] = [
                float(row[lower_field]),
                float(row[upper_field]),
            ]
        completed.append(
            {
                "run_id": row["run_id"],
                "release_seed": release_seed,
                "levels": levels,
                "source": "completed_34of35_transport_result",
            }
        )

    realizations: list[dict[str, Any]] = []
    for row in completed:
        realizations.append(row)
    realizations.append(
        {
            "run_id": missing_run_id,
            "release_seed": missing_release_seed,
            "levels": {
                level: value["first_reached_time_interval_s"]
                for level, value in prefix_by_level.items()
            },
            "source": "immutable_running_prefix",
        }
    )
    realizations.sort(key=lambda row: row["release_seed"])
    if len(realizations) != required_realizations:
        raise ValueError(
            f"criterion realization count {len(realizations)} "
            f"!= {required_realizations}"
        )
    if len({row["release_seed"] for row in realizations}) != len(realizations):
        raise ValueError("duplicate criterion-sensitivity release seeds")

    nesting: list[dict[str, Any]] = []
    ordered_levels = sorted(LEVEL_FIELDS)
    for row in realizations:
        pairs = zip(ordered_levels, ordered_levels[1:])
        passed = all(
            row["levels"][left][1] < row["levels"][right][0]
            for left, right in pairs
        )
        nesting.append(
            {
                "release_seed": row["release_seed"],
                "strict_level_time_nesting_under_interval_uncertainty": passed,
            }
        )

    level_summaries: list[dict[str, Any]] = []
    for level in ordered_levels:
        intervals = [row["levels"][level] for row in realizations]
        level_summaries.append(
            {
                "btc_reporting_level": level,
                "minimum_unique_outlet_crossings": round(level * 3000),
                "realizations_reaching_level": len(intervals),
                "required_realizations": required_realizations,
                "first_reached_time_lower_min_s": min(row[0] for row in intervals),
                "first_reached_time_upper_max_s": max(row[1] for row in intervals),
                "first_reached_time_median_interval_s": [
                    statistics.median(row[0] for row in intervals),
                    statistics.median(row[1] for row in intervals),
                ],
            }
        )
    return {
        "schema_version": 1,
        "status": "precompletion_reporting_levels_numerically_fixed",
        "all_checks_passed": True,
        "manuscript_claims_allowed": False,
        "formal_terminal_pending": True,
        "df_over_dp": df_over_dp,
        "gas_velocity_m_s": gas_velocity,
        "bed_seed": bed_seed,
        "release_realizations": required_realizations,
        "realizations": realizations,
        "level_summaries": level_summaries,
        "nesting_checks": nesting,
        "all_realizations_have_strict_level_time_nesting": all(
            row["strict_level_time_nesting_under_interval_uncertainty"]
            for row in nesting
        ),
        "sources": {
            "immutable_prefix_audit": {
                "path": str(audit_path),
                "sha256": sha256(audit_path),
            },
            "completed_transport_results": {
                "path": str(completed_results_path),
                "sha256": sha256(completed_results_path),
            },
        },
        "scope": (
            "All three long-window realizations have immutable first-reached "
            "intervals for the 0.5%, 1%, and 2% finite-count reporting levels. "
            "These are duration-dependent count markers, not physical transitions. "
            "Formal release still requires the r601 terminal state and 35/35 checks."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--completed-results", type=Path, required=True)
    parser.add_argument("--required-realizations", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = synthesize(
        args.audit,
        args.completed_results,
        args.required_realizations,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
