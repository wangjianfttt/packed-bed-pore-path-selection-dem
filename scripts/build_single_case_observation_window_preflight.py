#!/usr/bin/env python3
"""Build a count-closed, source-bound observation-window preflight for one run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from synthesize_open_outlet_evidence import horizon_bounded_wall_diagnostics


WINDOWS_S = (0.04, 0.08, 0.12)
MAXIMUM_BRACKET_S = 0.001


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def strict_json_value(value: object) -> object:
    """Convert NumPy scalars and non-finite floats to strict JSON values."""
    if isinstance(value, dict):
        return {
            str(key): strict_json_value(item) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [strict_json_value(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def snapshot_rows(
    time_series: pd.DataFrame,
    passage: pd.DataFrame,
    run_id: str,
) -> pd.DataFrame:
    """Conservatively bracket the three declared observation windows."""
    times = pd.to_numeric(time_series["time_s"], errors="raise")
    if not np.isfinite(times).all() or not times.is_monotonic_increasing:
        raise ValueError("Saved times must be finite and monotone")
    rows: list[dict[str, object]] = []
    for window_s in WINDOWS_S:
        lower = time_series.loc[times <= window_s + 1.0e-12]
        upper = time_series.loc[times >= window_s - 1.0e-12]
        if lower.empty or upper.empty:
            raise ValueError(f"Saved states do not bracket {window_s:g} s")
        lo = lower.iloc[-1]
        hi = upper.iloc[0]
        lo_time = float(lo["time_s"])
        hi_time = float(hi["time_s"])
        lo_count = int(lo["outlet_count_cumulative"])
        hi_count = int(hi["outlet_count_cumulative"])
        if hi_count < lo_count:
            raise ValueError("Cumulative outlet count decreased inside a bracket")
        wall = horizon_bounded_wall_diagnostics(
            passage,
            lo,
            lo_time,
            {},
        )
        rows.append(
            {
                "run_id": run_id,
                **wall,
                "window_s": window_s,
                "sample_time_lower_s": lo_time,
                "sample_time_upper_s": hi_time,
                "sample_lag_before_s": max(0.0, window_s - lo_time),
                "sample_lag_after_s": max(0.0, hi_time - window_s),
                "sample_bracket_width_s": hi_time - lo_time,
                "outlet_count": lo_count,
                "outlet_count_upper": hi_count,
                "btc": float(lo["btc_total"]),
                "btc_upper": float(hi["btc_total"]),
                "btc_sampling_interval_width": float(
                    hi["btc_total"] - lo["btc_total"]
                ),
                "not_yet_crossed_count": int(lo["not_yet_crossed_count"]),
            }
        )
    return pd.DataFrame(rows)


def build_preflight(
    analysis_dir: Path,
    raw_terminal_dump: Path,
    formal_case_gate: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Validate one completed run and return its window table and audit."""
    summary_path = analysis_dir / "rescue_open_transport_results.csv"
    summary = pd.read_csv(summary_path)
    if len(summary) != 1 or summary.iloc[0]["status"] != "complete":
        raise ValueError("Expected exactly one completed analysis row")
    row = summary.iloc[0]
    run_id = str(row["run_id"])
    case_dir = analysis_dir / "cases" / run_id
    time_series_path = case_dir / "breakthrough_timeseries.csv"
    passage_path = case_dir / "particle_first_passage.csv"
    time_series = pd.read_csv(time_series_path)
    passage = pd.read_csv(passage_path)
    required_time_columns = {
        "time_s",
        "inserted_count",
        "in_domain_fine_count",
        "removed_count_cumulative",
        "outlet_count_cumulative",
        "btc_total",
        "not_yet_crossed_count",
        "minimum_top_wall_clearance_m",
    }
    missing = required_time_columns.difference(time_series.columns)
    if missing:
        raise ValueError(f"Time series lacks required columns: {sorted(missing)}")
    terminal = time_series.iloc[-1]
    inserted = int(terminal["inserted_count"])
    removed = int(terminal["removed_count_cumulative"])
    in_domain = int(terminal["in_domain_fine_count"])
    outlet = int(terminal["outlet_count_cumulative"])
    crossed = passage["crossed_outlet"].astype(str).str.lower().map(
        {"true": True, "false": False}
    )
    if crossed.isna().any():
        raise ValueError("First-passage table contains an invalid crossed flag")
    if (
        inserted != 3000
        or in_domain + removed != inserted
        or int(crossed.sum()) != outlet
        or len(passage) != inserted
    ):
        raise ValueError("Terminal particle counts do not close")
    snapshots = snapshot_rows(time_series, passage, run_id)
    maximum_width = float(snapshots["sample_bracket_width_s"].max())
    if maximum_width > MAXIMUM_BRACKET_S + 1.0e-12:
        raise ValueError("Saved-frame bracket exceeds the declared 1 ms limit")
    source_paths = (
        raw_terminal_dump,
        formal_case_gate,
        summary_path,
        time_series_path,
        passage_path,
    )
    for path in source_paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    audit: dict[str, object] = {
        "status": "single_completed_realization_preflight",
        "run_id": run_id,
        "scope": (
            "One completed bed/release realization only; does not replace the "
            "three-realization observation-window synthesis or 35-case inference."
        ),
        "injected_particles": inserted,
        "terminal_outlet_first_passage_count": outlet,
        "terminal_removed_count": removed,
        "terminal_in_domain_fine_count": in_domain,
        "terminal_btc": outlet / inserted,
        "terminal_removed_fraction": removed / inserted,
        "crossed_but_not_removed_count": outlet - removed,
        "maximum_sampling_bracket_width_s": maximum_width,
        "predeclared_maximum_sampling_bracket_width_s": MAXIMUM_BRACKET_S,
        "sampling_bracket_passed": True,
        "wall_clearance_is_horizon_bounded": bool(
            snapshots["wall_metrics_horizon_bounded"].all()
        ),
        "snapshots": strict_json_value(
            snapshots.to_dict(orient="records")
        ),
        "source_sha256": {str(path): sha256(path) for path in source_paths},
    }
    return snapshots, audit


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", required=True)
    parser.add_argument("--raw-terminal-dump", required=True)
    parser.add_argument("--formal-case-gate", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the machine-readable preflight artifacts."""
    args = parse_args()
    analysis_dir = Path(args.analysis_dir).resolve()
    snapshots, audit = build_preflight(
        analysis_dir,
        Path(args.raw_terminal_dump).resolve(),
        Path(args.formal_case_gate).resolve(),
    )
    snapshots.to_csv(
        analysis_dir / "single_case_observation_window_snapshots.csv",
        index=False,
    )
    (analysis_dir / "single_case_observation_window_audit.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {len(snapshots)} windows; maximum bracket "
        f"{audit['maximum_sampling_bracket_width_s']:.6g} s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
