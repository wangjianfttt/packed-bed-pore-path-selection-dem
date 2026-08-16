#!/usr/bin/env python3
"""Evaluate a fixed common-age pathway score across mixed-outcome DEM runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd


MU_G = 1.96e-5
RHO_FINE = 2390.0
DP_M = 1.0e-3
DEFAULT_THRESHOLDS = (1, 2, 5, 10)
FEATURES = {
    "net_axial_displacement": ("landmark_net_axial_displacement_m", 1),
    "axial_transport_efficiency": (
        "landmark_axial_transport_efficiency_vs_unobstructed_stokes",
        1,
    ),
    "sampled_tortuosity": ("landmark_sampled_tortuosity", -1),
    "sampled_transverse_to_axial_path": (
        "landmark_sampled_transverse_to_axial_path",
        -1,
    ),
    "sampled_bed_proximity_fraction": (
        "landmark_sampled_bed_proximity_fraction",
        -1,
    ),
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def event_array(series: pd.Series) -> np.ndarray:
    """Parse a strict CSV boolean column."""

    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    normalized = series.astype(str).str.strip().str.lower()
    if not normalized.isin(["true", "false"]).all():
        raise ValueError(f"Invalid boolean values in {series.name}")
    return normalized.eq("true").to_numpy(dtype=bool)


def add_stokes_efficiency(
    passage: pd.DataFrame, df_over_dp: float, gas_velocity_m_s: float
) -> pd.DataFrame:
    """Add axial advance divided by matched no-contact Stokes advance."""

    required = {
        "first_observed_vx_m_s",
        "landmark_observed_age_since_first_observation_s",
        "landmark_net_axial_displacement_m",
    }
    missing = required.difference(passage.columns)
    if missing:
        raise ValueError(f"Stokes reference lacks columns: {sorted(missing)}")
    diameter_m = float(df_over_dp) * DP_M
    response_time_s = RHO_FINE * diameter_m**2 / (18.0 * MU_G)
    age = pd.to_numeric(
        passage["landmark_observed_age_since_first_observation_s"], errors="coerce"
    ).to_numpy(dtype=float)
    initial_velocity = pd.to_numeric(
        passage["first_observed_vx_m_s"], errors="coerce"
    ).to_numpy(dtype=float)
    reference = gas_velocity_m_s * age + (
        initial_velocity - gas_velocity_m_s
    ) * response_time_s * (1.0 - np.exp(-age / response_time_s))
    observed = pd.to_numeric(
        passage["landmark_net_axial_displacement_m"], errors="coerce"
    ).to_numpy(dtype=float)
    output = passage.copy()
    output["landmark_axial_transport_efficiency_vs_unobstructed_stokes"] = np.divide(
        observed,
        reference,
        out=np.full_like(observed, np.nan),
        where=np.isfinite(observed) & np.isfinite(reference) & (reference > 0.0),
    )
    return output


def parse_analysis_spec(value: str) -> tuple[float, Path]:
    """Parse ``target_age_s=analysis_root``."""

    target, separator, root = value.partition("=")
    if not separator or not root:
        raise argparse.ArgumentTypeError(
            "--analysis must use target_age_s=analysis_root"
        )
    try:
        target_age_s = float(target)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"Invalid target age: {target}") from error
    if not math.isfinite(target_age_s) or target_age_s <= 0.0:
        raise argparse.ArgumentTypeError("Target age must be finite and positive")
    return target_age_s, Path(root)


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Return the tie-aware concordance probability for a binary outcome."""

    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    if labels.size != scores.size or not np.isfinite(scores).all():
        raise ValueError("AUC inputs must be finite arrays of equal length")
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("AUC requires both outcome groups")
    ranks = pd.Series(scores).rank(method="average").to_numpy(dtype=float)
    rank_sum = float(ranks[labels].sum())
    return (
        rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def signed_midrank(values: pd.Series, expected_sign: int) -> np.ndarray:
    """Map one feature to an oriented within-run midrank in ``(0, 1)``."""

    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite values in {values.name}")
    midrank = (numeric.rank(method="average").to_numpy(dtype=float) - 0.5) / len(
        numeric
    )
    return midrank if expected_sign > 0 else 1.0 - midrank


def _load_manifest(manifest: Path, expected_runs: int) -> pd.DataFrame:
    table = pd.read_csv(manifest)
    required = {
        "run_id",
        "df_over_dp",
        "gas_velocity_m_s",
        "bed_seed",
        "release_seed",
    }
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Manifest lacks columns: {sorted(missing)}")
    if len(table) != expected_runs or table["run_id"].nunique() != expected_runs:
        raise ValueError(f"Expected exactly {expected_runs} unique manifest runs")
    return table


def _analyze_run(
    passage_path: Path,
    record: dict[str, object],
    target_age_s: float,
    expected_particles: int,
) -> tuple[dict[str, object], set[float]]:
    passage = pd.read_csv(passage_path)
    if (
        len(passage) != expected_particles
        or "particle_id" not in passage
        or passage["particle_id"].isna().any()
        or passage["particle_id"].duplicated().any()
    ):
        raise ValueError(f"Particle population does not close for {record['run_id']}")
    required = {
        "crossed_outlet",
        "landmark_eligible",
        "landmark_target_age_since_first_observation_s",
    }
    missing = required.difference(passage.columns)
    if missing:
        raise ValueError(f"Landmark columns are missing: {sorted(missing)}")
    targets = set(
        pd.to_numeric(
            passage["landmark_target_age_since_first_observation_s"],
            errors="coerce",
        )
        .dropna()
        .unique()
    )
    if len(targets) != 1 or not np.isclose(
        next(iter(targets)), target_age_s, rtol=0.0, atol=1.0e-12
    ):
        raise ValueError(
            f"Target age mismatch for {record['run_id']}: {sorted(targets)}"
        )
    passage = add_stokes_efficiency(
        passage,
        float(record["df_over_dp"]),
        float(record["gas_velocity_m_s"]),
    )
    eligible = passage[event_array(passage["landmark_eligible"])].copy()
    labels = event_array(eligible["crossed_outlet"])
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        raise ValueError(f"Both outcome groups are required for {record['run_id']}")
    ages = set(
        pd.to_numeric(
            eligible["landmark_observed_age_since_first_observation_s"],
            errors="coerce",
        )
        .dropna()
        .astype(float)
        .unique()
    )
    if not ages or min(ages) + 1.0e-15 < target_age_s:
        raise ValueError(f"Invalid observed landmark age for {record['run_id']}")

    oriented_features: dict[str, np.ndarray] = {}
    row: dict[str, object] = {
        "target_age_s": target_age_s,
        "run_id": str(record["run_id"]),
        "df_over_dp": float(record["df_over_dp"]),
        "gas_velocity_m_s": float(record["gas_velocity_m_s"]),
        "bed_seed": int(record["bed_seed"]),
        "release_seed": int(record["release_seed"]),
        "landmark_eligible_particles": len(eligible),
        "later_crossed_particles": positives,
        "right_censored_particles": negatives,
        "observed_age_min_s": min(ages),
        "observed_age_max_s": max(ages),
    }
    for feature, (column, expected_sign) in FEATURES.items():
        if column not in eligible.columns:
            raise ValueError(f"{record['run_id']} lacks {column}")
        oriented = signed_midrank(eligible[column], expected_sign)
        oriented_features[feature] = oriented
        row[f"{feature}_auc"] = binary_auc(labels, oriented)
    score = np.mean(np.vstack(list(oriented_features.values())), axis=0)
    row["five_feature_pathway_score_auc"] = binary_auc(labels, score)
    for omitted_feature in FEATURES:
        retained = [
            values
            for feature, values in oriented_features.items()
            if feature != omitted_feature
        ]
        reduced_score = np.mean(np.vstack(retained), axis=0)
        row[
            f"pathway_score_without_{omitted_feature}_auc"
        ] = binary_auc(labels, reduced_score)
    return row, ages


def analyze(
    manifest_path: Path,
    analyses: list[tuple[float, Path]],
    out_dir: Path,
    *,
    expected_runs: int = 11,
    expected_particles: int = 3000,
    thresholds: tuple[int, ...] = DEFAULT_THRESHOLDS,
) -> dict[str, object]:
    """Calculate fixed-score discrimination at every common-age landmark."""

    if len(analyses) < 2:
        raise ValueError("At least two target ages are required")
    targets = [target for target, _root in analyses]
    if len(set(targets)) != len(targets):
        raise ValueError("Target ages must be unique")
    manifest = _load_manifest(manifest_path, expected_runs)

    rows: list[dict[str, object]] = []
    provenance: list[dict[str, str]] = []
    age_records: list[dict[str, object]] = []
    for target_age_s, analysis_root in sorted(analyses):
        observed_ages: set[float] = set()
        for record in manifest.to_dict(orient="records"):
            path = (
                analysis_root
                / "cases"
                / str(record["run_id"])
                / "particle_first_passage.csv"
            )
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(path)
            row, ages = _analyze_run(
                path, record, target_age_s, expected_particles
            )
            rows.append(row)
            observed_ages.update(ages)
            provenance.append(
                {
                    "target_age_s": f"{target_age_s:.12g}",
                    "run_id": str(record["run_id"]),
                    "path": str(path.resolve()),
                    "sha256": sha256(path),
                }
            )
        age_records.append(
            {
                "target_age_s": target_age_s,
                "analysis_root": str(analysis_root.resolve()),
                "observed_age_min_s": min(observed_ages),
                "observed_age_max_s": max(observed_ages),
            }
        )

    per_run = pd.DataFrame(rows)
    for run_id, group in per_run.groupby("run_id", sort=False):
        ordered = group.sort_values("target_age_s")
        if np.any(
            np.diff(ordered["landmark_eligible_particles"].to_numpy(dtype=int)) > 0
        ) or np.any(
            np.diff(ordered["later_crossed_particles"].to_numpy(dtype=int)) > 0
        ):
            raise ValueError(f"Landmark risk set grows with age for {run_id}")

    summary_rows: list[dict[str, object]] = []
    score_column = "five_feature_pathway_score_auc"
    for target_age_s, group in per_run.groupby("target_age_s", sort=True):
        age_record = next(
            item for item in age_records if item["target_age_s"] == target_age_s
        )
        for threshold in thresholds:
            selected = group[group["later_crossed_particles"] >= threshold]
            if selected.empty:
                continue
            values = selected[score_column].to_numpy(dtype=float)
            summary_rows.append(
                {
                    "target_age_s": target_age_s,
                    "observed_age_min_s": age_record["observed_age_min_s"],
                    "observed_age_max_s": age_record["observed_age_max_s"],
                    "minimum_later_crossed_particles": threshold,
                    "runs": len(values),
                    "auc_above_chance": int(np.sum(values > 0.5)),
                    "auc_below_chance": int(np.sum(values < 0.5)),
                    "auc_equal_chance": int(np.sum(values == 0.5)),
                    "median_auc": median(values.tolist()),
                    "mean_auc": float(np.mean(values)),
                    "minimum_auc": float(np.min(values)),
                    "maximum_auc": float(np.max(values)),
                }
            )
    summary = pd.DataFrame(summary_rows)

    robustness_rows: list[dict[str, object]] = []
    for target_age_s, group in per_run.groupby("target_age_s", sort=True):
        age_record = next(
            item for item in age_records if item["target_age_s"] == target_age_s
        )
        for threshold in thresholds:
            selected = group[group["later_crossed_particles"] >= threshold]
            if selected.empty:
                continue
            for omitted_feature in FEATURES:
                column = f"pathway_score_without_{omitted_feature}_auc"
                values = selected[column].to_numpy(dtype=float)
                robustness_rows.append(
                    {
                        "target_age_s": target_age_s,
                        "observed_age_min_s": age_record["observed_age_min_s"],
                        "observed_age_max_s": age_record["observed_age_max_s"],
                        "minimum_later_crossed_particles": threshold,
                        "omitted_feature": omitted_feature,
                        "retained_feature_count": len(FEATURES) - 1,
                        "runs": len(values),
                        "auc_above_chance": int(np.sum(values > 0.5)),
                        "auc_below_chance": int(np.sum(values < 0.5)),
                        "auc_equal_chance": int(np.sum(values == 0.5)),
                        "median_auc": median(values.tolist()),
                        "mean_auc": float(np.mean(values)),
                        "minimum_auc": float(np.min(values)),
                        "maximum_auc": float(np.max(values)),
                    }
                )
    robustness = pd.DataFrame(robustness_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    per_run_path = out_dir / "open_outlet_common_age_pathway_score_by_run.csv"
    summary_path = out_dir / "open_outlet_common_age_pathway_score_summary.csv"
    robustness_path = (
        out_dir
        / "open_outlet_common_age_pathway_score_leave_one_feature_out.csv"
    )
    json_path = out_dir / "open_outlet_common_age_pathway_score.json"
    per_run.to_csv(per_run_path, index=False)
    summary.to_csv(summary_path, index=False)
    robustness.to_csv(robustness_path, index=False)
    result: dict[str, object] = {
        "schema_version": 2,
        "status": "complete",
        "scope": (
            "Fixed, equal-weight mean of five direction-oriented within-run "
            "midranks. AUC is a descriptive within-run concordance probability; "
            "particles and fixed design cases are not population replicates."
        ),
        "score_definition": {
            "features": [
                {
                    "name": name,
                    "column": column,
                    "expected_sign": sign,
                    "weight": 0.2,
                }
                for name, (column, sign) in FEATURES.items()
            ],
            "normalization": "within-run midrank percentile",
            "outcome": "later outlet crossing among landmark-eligible particles",
            "fitting_or_tuning": "none",
        },
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "target_ages_s": sorted(targets),
        "expected_runs": expected_runs,
        "expected_particles_per_run": expected_particles,
        "age_records": age_records,
        "particle_table_inputs": provenance,
        "particle_table_input_set_sha256": hashlib.sha256(
            "\n".join(
                f"{item['target_age_s']} {item['run_id']} {item['sha256']}"
                for item in sorted(
                    provenance,
                    key=lambda item: (item["target_age_s"], item["run_id"]),
                )
            ).encode()
        ).hexdigest(),
        "risk_sets_nonincreasing_with_age": True,
        "summary": summary_rows,
        "leave_one_feature_out_definition": (
            "Each of the five predeclared features is omitted in turn and the "
            "remaining four oriented within-run midranks retain equal weight. "
            "No omission is selected using the outcome."
        ),
        "leave_one_feature_out_summary": robustness_rows,
        "per_run_csv": str(per_run_path.resolve()),
        "per_run_csv_sha256": sha256(per_run_path),
        "summary_csv": str(summary_path.resolve()),
        "summary_csv_sha256": sha256(summary_path),
        "leave_one_feature_out_csv": str(robustness_path.resolve()),
        "leave_one_feature_out_csv_sha256": sha256(robustness_path),
    }
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["json"] = str(json_path.resolve())
    return result


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--analysis",
        action="append",
        type=parse_analysis_spec,
        required=True,
        help="Repeat target_age_s=analysis_root for each saved age",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Run the fixed-score analysis."""

    args = parse_args()
    print(json.dumps(analyze(args.manifest, args.analysis, args.out), indent=2))


if __name__ == "__main__":
    main()
