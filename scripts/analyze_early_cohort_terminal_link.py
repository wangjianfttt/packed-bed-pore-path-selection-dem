#!/usr/bin/env python3
"""Link early leading-cohort membership to terminal first-passage outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    """Parse early-membership and terminal first-passage inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--membership", required=True)
    parser.add_argument(
        "--analysis-root",
        required=True,
        help="Directory containing cases/<run_id>/particle_first_passage.csv.",
    )
    parser.add_argument("--early-time", action="append", required=True, type=float)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one analysis input."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def boolean_series(values: pd.Series) -> pd.Series:
    """Normalize CSV boolean values without treating nonempty strings as true."""
    if values.dtype == bool:
        return values.copy()
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }
    normalized = values.astype(str).str.strip().str.lower().map(mapping)
    if normalized.isna().any():
        bad = sorted(values[normalized.isna()].astype(str).unique().tolist())
        raise ValueError(f"unrecognized crossed_outlet values: {bad}")
    return normalized.astype(bool)


def analyze_case_link(
    cohort: pd.DataFrame,
    passage: pd.DataFrame,
    early_time_s: float,
) -> dict[str, object]:
    """Compare terminal passage between one early cohort and its complement.

    Particle outcomes within one realization are correlated. The returned
    effect sizes are descriptive and intentionally contain no particle-level
    confidence interval or significance test.
    """
    required_membership = {"particle_id", "run_id"}
    required_passage = {
        "particle_id",
        "first_observed_time_s",
        "crossed_outlet",
        "first_crossing_time_s",
    }
    if not required_membership.issubset(cohort.columns):
        raise ValueError("early cohort membership is missing required columns")
    if not required_passage.issubset(passage.columns):
        raise ValueError("first-passage table is missing required columns")
    if early_time_s < 0.0:
        raise ValueError("early time must be nonnegative")
    passage = passage.copy()
    passage["particle_id"] = pd.to_numeric(passage["particle_id"], errors="raise").astype(int)
    passage["crossed_outlet"] = boolean_series(passage["crossed_outlet"])
    if passage["particle_id"].duplicated().any():
        raise ValueError("first-passage particle IDs must be unique")
    eligible = passage[
        pd.to_numeric(passage["first_observed_time_s"], errors="coerce")
        <= early_time_s + 1.0e-12
    ].copy()
    cohort_ids = set(pd.to_numeric(cohort["particle_id"], errors="raise").astype(int))
    eligible_ids = set(eligible["particle_id"].astype(int))
    missing = sorted(cohort_ids - eligible_ids)
    if missing:
        raise ValueError(
            f"early cohort contains {len(missing)} particles not observed by early time"
        )
    crossing_time = pd.to_numeric(eligible["first_crossing_time_s"], errors="coerce")
    preclassified = eligible["crossed_outlet"] & (crossing_time <= early_time_s + 1.0e-12)
    if preclassified.any():
        raise ValueError("early cohort classification occurs after an outlet crossing")

    in_cohort = eligible["particle_id"].isin(cohort_ids)
    crossed = eligible["crossed_outlet"]
    a = int((in_cohort & crossed).sum())
    b = int((in_cohort & ~crossed).sum())
    c = int((~in_cohort & crossed).sum())
    d = int((~in_cohort & ~crossed).sum())
    cohort_n = a + b
    complement_n = c + d
    crossed_n = a + c
    cohort_rate = None if cohort_n == 0 else a / cohort_n
    complement_rate = None if complement_n == 0 else c / complement_n
    risk_difference = (
        None
        if cohort_rate is None or complement_rate is None
        else cohort_rate - complement_rate
    )
    risk_ratio = (
        None
        if cohort_rate is None or complement_rate in (None, 0.0)
        else cohort_rate / complement_rate
    )
    corrected_risk_ratio = (
        None
        if cohort_n == 0 or complement_n == 0
        else ((a + 0.5) / (cohort_n + 1.0))
        / ((c + 0.5) / (complement_n + 1.0))
    )
    expected_cohort_crossings = (
        None if len(eligible) == 0 else crossed_n * cohort_n / len(eligible)
    )
    enrichment = (
        None
        if expected_cohort_crossings in (None, 0.0)
        else a / expected_cohort_crossings
    )
    capture_fraction = None if crossed_n == 0 else a / crossed_n
    return {
        "status": (
            "informative_terminal_crossings"
            if crossed_n > 0
            else "no_terminal_crossings_not_informative"
        ),
        "eligible_particle_count": int(len(eligible)),
        "cohort_particle_count": cohort_n,
        "complement_particle_count": complement_n,
        "terminal_crossing_count": crossed_n,
        "cohort_crossing_count": a,
        "complement_crossing_count": c,
        "cohort_terminal_crossing_fraction": cohort_rate,
        "complement_terminal_crossing_fraction": complement_rate,
        "risk_difference": risk_difference,
        "risk_ratio": risk_ratio,
        "continuity_corrected_risk_ratio": corrected_risk_ratio,
        "cohort_crossing_enrichment": enrichment,
        "fraction_of_terminal_crossers_captured_by_early_cohort": capture_fraction,
    }


def analyze_links(
    membership: pd.DataFrame,
    analysis_root: Path,
    early_times_s: list[float],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Analyze each case and early time without pooling particle replicates."""
    required = {"run_id", "elapsed_time_s", "particle_id"}
    if not required.issubset(membership.columns):
        raise ValueError("membership table is missing required columns")
    if not early_times_s or any(time < 0.0 for time in early_times_s):
        raise ValueError("at least one nonnegative early time is required")
    rows = []
    sources: dict[str, str] = {}
    for early_time in sorted(set(early_times_s)):
        at_time = membership[
            np.isclose(
                pd.to_numeric(membership["elapsed_time_s"], errors="coerce"),
                early_time,
                rtol=0.0,
                atol=1.0e-12,
            )
        ]
        if at_time.empty:
            raise ValueError(f"membership has no exact cohort at {early_time:g} s")
        for run_id, cohort in at_time.groupby("run_id"):
            path = analysis_root / "cases" / str(run_id) / "particle_first_passage.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
            passage = pd.read_csv(path)
            result = analyze_case_link(cohort, passage, early_time)
            rows.append(
                {
                    "run_id": str(run_id),
                    "early_time_s": early_time,
                    **result,
                }
            )
            sources[str(path)] = file_sha256(path)
    table = pd.DataFrame(rows).sort_values(["early_time_s", "run_id"])
    informative = table[table["status"] == "informative_terminal_crossings"]
    by_time = []
    for early_time, group in table.groupby("early_time_s"):
        valid = group[group["status"] == "informative_terminal_crossings"]
        enrich = pd.to_numeric(valid["cohort_crossing_enrichment"], errors="coerce").dropna()
        by_time.append(
            {
                "early_time_s": float(early_time),
                "case_count": int(len(group)),
                "informative_case_count": int(len(valid)),
                "median_case_level_enrichment": (
                    None if enrich.empty else float(enrich.median())
                ),
                "case_level_enrichment_range": (
                    None
                    if enrich.empty
                    else [float(enrich.min()), float(enrich.max())]
                ),
            }
        )
    summary = {
        "status": (
            "terminal_link_available"
            if len(informative) > 0
            else "no_terminal_crossings_not_informative"
        ),
        "scope": (
            "Case-level descriptive linkage of early leading cohorts to later "
            "first passage; particle outcomes are correlated and no particle-level "
            "confidence interval or significance test is reported."
        ),
        "case_time_rows": int(len(table)),
        "by_early_time": by_time,
        "first_passage_sources": [
            {"path": path, "sha256": digest}
            for path, digest in sorted(sources.items())
        ],
    }
    return table, summary


def main() -> int:
    """Run the early-to-terminal linkage and save case-level evidence."""
    args = parse_args()
    membership_path = Path(args.membership).resolve()
    analysis_root = Path(args.analysis_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    membership = pd.read_csv(membership_path)
    table, summary = analyze_links(membership, analysis_root, args.early_time)
    summary["membership"] = str(membership_path)
    summary["membership_sha256"] = file_sha256(membership_path)
    table.to_csv(out_dir / "early_cohort_terminal_link.csv", index=False)
    (out_dir / "early_cohort_terminal_link_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
