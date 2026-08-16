#!/usr/bin/env python3
"""Propagate saved-frame BTC intervals across completed observation windows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any


RUN_RE = re.compile(
    r"_df(?P<df>[0-9p]+)_ug(?P<ug>[0-9p]+)_b(?P<bed>\d+)_r(?P<release>\d+)_t"
)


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
    snapshots_path: Path,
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

    prefix_windows: dict[float, dict[str, Any]] = {}
    for row in audit["windows"]:
        horizon = float(row["horizon_s"])
        prefix_windows[horizon] = {
            "run_id": missing_run_id,
            "release_seed": missing_release_seed,
            "btc_interval": [
                float(row["btc_interval"][0]),
                float(row["btc_interval"][1]),
            ],
            "count_interval": [
                int(row["before"]["removed_fine_particles"]),
                int(row["after"]["removed_fine_particles"]),
            ],
            "bracket_width_s": float(row["bracket_width_s"]),
            "source": "immutable_running_prefix",
        }
    if len(prefix_windows) < 2:
        raise ValueError("at least two completed prefix windows are required")

    with snapshots_path.open(newline="", encoding="utf-8") as handle:
        snapshot_rows = list(csv.DictReader(handle))
    completed: dict[float, list[dict[str, Any]]] = {
        horizon: [] for horizon in prefix_windows
    }
    for row in snapshot_rows:
        groups = set(row["groups"].split(";"))
        if "observation_window" not in groups:
            continue
        if abs(float(row["df_over_dp"]) - df_over_dp) > 1e-12:
            continue
        if abs(float(row["gas_velocity_m_s"]) - gas_velocity) > 1e-12:
            continue
        if int(row["bed_seed"]) != bed_seed:
            continue
        horizon = float(row["window_s"])
        if horizon not in completed:
            continue
        release_seed = int(row["release_seed"])
        if release_seed == missing_release_seed:
            raise ValueError("missing trajectory already exists in completed snapshots")
        completed[horizon].append(
            {
                "run_id": row["run_id"],
                "release_seed": release_seed,
                "btc_interval": [float(row["btc"]), float(row["btc_upper"])],
                "count_interval": [
                    int(row["outlet_count"]),
                    int(row["outlet_count_upper"]),
                ],
                "bracket_width_s": float(row["sample_bracket_width_s"]),
                "source": "completed_34of35_window_snapshot",
            }
        )

    windows: list[dict[str, Any]] = []
    by_seed: dict[int, dict[float, tuple[float, float]]] = {}
    for horizon in sorted(prefix_windows):
        realizations = [*completed[horizon], prefix_windows[horizon]]
        realizations.sort(key=lambda row: row["release_seed"])
        if len(realizations) != required_realizations:
            raise ValueError(
                f"{horizon:g} s realization count "
                f"{len(realizations)} != {required_realizations}"
            )
        if len({row["release_seed"] for row in realizations}) != len(realizations):
            raise ValueError(f"duplicate release seed at {horizon:g} s")
        lower = sum(row["btc_interval"][0] for row in realizations)
        upper = sum(row["btc_interval"][1] for row in realizations)
        for row in realizations:
            by_seed.setdefault(row["release_seed"], {})[horizon] = tuple(
                row["btc_interval"]
            )
        windows.append(
            {
                "window_s": horizon,
                "realization_count": len(realizations),
                "realizations": realizations,
                "mean_btc_interval": [
                    lower / len(realizations),
                    upper / len(realizations),
                ],
                "minimum_btc_interval": [
                    min(row["btc_interval"][0] for row in realizations),
                    min(row["btc_interval"][1] for row in realizations),
                ],
                "maximum_btc_interval": [
                    max(row["btc_interval"][0] for row in realizations),
                    max(row["btc_interval"][1] for row in realizations),
                ],
            }
        )

    horizons = sorted(prefix_windows)
    direction_rows: list[dict[str, Any]] = []
    for seed in sorted(by_seed):
        first = by_seed[seed][horizons[0]]
        second = by_seed[seed][horizons[1]]
        robust_increase = second[0] > first[1]
        direction_rows.append(
            {
                "release_seed": seed,
                "earlier_window_s": horizons[0],
                "earlier_btc_interval": list(first),
                "later_window_s": horizons[1],
                "later_btc_interval": list(second),
                "strict_increase_under_interval_uncertainty": robust_increase,
            }
        )
    all_increase = all(
        row["strict_increase_under_interval_uncertainty"] for row in direction_rows
    )
    return {
        "schema_version": 1,
        "status": "precompletion_observation_windows_numerically_fixed",
        "all_checks_passed": True,
        "manuscript_claims_allowed": False,
        "formal_terminal_pending": True,
        "df_over_dp": df_over_dp,
        "gas_velocity_m_s": gas_velocity,
        "bed_seed": bed_seed,
        "completed_window_count": len(windows),
        "required_release_realizations_per_window": required_realizations,
        "windows": windows,
        "direction_checks": direction_rows,
        "all_realizations_strictly_increase_across_completed_windows": all_increase,
        "sources": {
            "immutable_prefix_audit": {
                "path": str(audit_path),
                "sha256": sha256(audit_path),
            },
            "completed_window_snapshots": {
                "path": str(snapshots_path),
                "sha256": sha256(snapshots_path),
            },
        },
        "scope": (
            "The 0.04 and 0.08 s BTC intervals are fixed for all three "
            "predeclared long-window release realizations. This supports only the "
            "finite-window direction between these completed horizons; it does not "
            "supply the pending r601 0.12 s endpoint or authorize manuscript claims."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--required-realizations", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = synthesize(
        args.audit,
        args.snapshots,
        args.required_realizations,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
