#!/usr/bin/env python3
"""Combine an immutable prefix BTC value with completed release realizations."""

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
    horizon_s: float,
    required_realizations: int,
) -> dict[str, Any]:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit.get("all_checks_passed"):
        raise ValueError("immutable prefix audit did not pass")
    if audit.get("manuscript_claims_allowed") is not False:
        raise ValueError("prefix audit must remain outside manuscript evidence")
    run_id = audit["case_id"]
    match = RUN_RE.search(run_id)
    if match is None:
        raise ValueError(f"cannot parse case coordinates from {run_id}")
    df_over_dp = decode_number(match.group("df"))
    gas_velocity = decode_number(match.group("ug"))
    release_seed = int(match.group("release"))

    windows = [
        row
        for row in audit["windows"]
        if abs(float(row["horizon_s"]) - horizon_s) <= 1e-12
    ]
    if len(windows) != 1:
        raise ValueError(f"expected one audited {horizon_s:g} s window")
    missing_window = windows[0]
    if not missing_window.get("interval_is_point_value"):
        raise ValueError("missing realization BTC is not resolved to a point value")
    missing_btc = float(missing_window["resolved_btc_at_horizon"])

    with snapshots_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected: list[dict[str, Any]] = []
    for row in rows:
        groups = set(row["groups"].split(";"))
        if "release_seed" not in groups:
            continue
        if abs(float(row["df_over_dp"]) - df_over_dp) > 1e-12:
            continue
        if abs(float(row["gas_velocity_m_s"]) - gas_velocity) > 1e-12:
            continue
        if abs(float(row["window_s"]) - horizon_s) > 1e-12:
            continue
        if int(row["release_seed"]) == release_seed:
            raise ValueError("missing release realization already exists in snapshots")
        btc = float(row["btc"])
        btc_upper = float(row["btc_upper"])
        if abs(btc - btc_upper) > 1e-15:
            raise ValueError(f"completed release BTC is interval-valued: {row['run_id']}")
        selected.append(
            {
                "run_id": row["run_id"],
                "release_seed": int(row["release_seed"]),
                "outlet_count": int(row["outlet_count"]),
                "btc": btc,
                "source": "completed_34of35_window_snapshot",
            }
        )
    selected.append(
        {
            "run_id": run_id,
            "release_seed": release_seed,
            "outlet_count_interval": [
                int(missing_window["before"]["removed_fine_particles"]),
                int(missing_window["after"]["removed_fine_particles"]),
            ],
            "btc": missing_btc,
            "source": "immutable_running_prefix",
        }
    )
    selected.sort(key=lambda row: row["release_seed"])
    if len({row["release_seed"] for row in selected}) != len(selected):
        raise ValueError("duplicate release seeds")
    if len(selected) != required_realizations:
        raise ValueError(
            f"release realization count {len(selected)} != {required_realizations}"
        )

    values = [float(row["btc"]) for row in selected]
    mean = statistics.fmean(values)
    return {
        "schema_version": 1,
        "status": "precompletion_release_statistics_numerically_fixed",
        "all_checks_passed": True,
        "manuscript_claims_allowed": False,
        "formal_terminal_pending": True,
        "df_over_dp": df_over_dp,
        "gas_velocity_m_s": gas_velocity,
        "window_s": horizon_s,
        "release_realizations": len(values),
        "required_release_realizations": required_realizations,
        "realizations": selected,
        "btc_statistics": {
            "mean": mean,
            "sample_standard_deviation": statistics.stdev(values),
            "minimum": min(values),
            "maximum": max(values),
            "range": max(values) - min(values),
            "mean_absolute_deviation_about_mean": statistics.fmean(
                abs(value - mean) for value in values
            ),
        },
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
            "The five 0.04 s release-realization BTC values are numerically fixed "
            "because the missing r601 window is bracketed by immutable saved frames. "
            "Formal release remains prohibited until r601 reaches 0.12 s and the "
            "terminal particle balance, 35/35 synthesis, and submission checks pass."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--horizon-s", type=float, default=0.04)
    parser.add_argument("--required-realizations", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = synthesize(
        args.audit,
        args.snapshots,
        args.horizon_s,
        args.required_realizations,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
