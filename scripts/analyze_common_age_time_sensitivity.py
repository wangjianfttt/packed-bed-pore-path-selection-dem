#!/usr/bin/env python3
"""Test whether common-age pathway contrasts persist across saved ages."""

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
METRICS = {
    "net_axial_displacement": (
        "landmark_net_axial_displacement_m",
        1,
        "core",
    ),
    "axial_transport_efficiency": (
        "landmark_axial_transport_efficiency_vs_unobstructed_stokes",
        1,
        "core",
    ),
    "sampled_tortuosity": (
        "landmark_sampled_tortuosity",
        -1,
        "core",
    ),
    "sampled_transverse_to_axial_path": (
        "landmark_sampled_transverse_to_axial_path",
        -1,
        "core",
    ),
    "sampled_bed_proximity_fraction": (
        "landmark_sampled_bed_proximity_fraction",
        -1,
        "core",
    ),
    "sampled_backtracking_fraction": (
        "landmark_sampled_backtracking_fraction",
        -1,
        "secondary",
    ),
    "mean_axial_velocity": (
        "landmark_mean_vx_m_s",
        1,
        "secondary",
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


def cliffs_delta(first: np.ndarray, second: np.ndarray) -> float:
    """Return Cliff's delta without constructing a pairwise matrix."""

    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    first = first[np.isfinite(first)]
    second = second[np.isfinite(second)]
    if first.size == 0 or second.size == 0:
        return float("nan")
    ordered_second = np.sort(second)
    lower = np.searchsorted(ordered_second, first, side="left")
    upper = np.searchsorted(ordered_second, first, side="right")
    return float(
        np.sum(lower - (ordered_second.size - upper))
        / (first.size * ordered_second.size)
    )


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


def summarize_values(values: list[float], expected_sign: int) -> dict[str, object]:
    """Summarize direction and magnitude across fixed design cases."""

    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        raise ValueError("No finite effect sizes to summarize")
    return {
        "runs": len(finite),
        "expected_direction": sum(value * expected_sign > 0 for value in finite),
        "opposite_direction": sum(value * expected_sign < 0 for value in finite),
        "zero": sum(value == 0 for value in finite),
        "median_cliffs_delta": median(finite),
        "minimum_cliffs_delta": min(finite),
        "maximum_cliffs_delta": max(finite),
    }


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


def _analyze_age(
    manifest: pd.DataFrame,
    target_age_s: float,
    analysis_root: Path,
    expected_particles: int,
) -> tuple[pd.DataFrame, dict[str, object], list[dict[str, str]]]:
    """Build per-run effect sizes for one target age."""

    rows: list[dict[str, object]] = []
    provenance: list[dict[str, str]] = []
    observed_ages: list[float] = []
    for record in manifest.to_dict(orient="records"):
        run_id = str(record["run_id"])
        path = analysis_root / "cases" / run_id / "particle_first_passage.csv"
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        passage = pd.read_csv(path)
        if (
            len(passage) != expected_particles
            or "particle_id" not in passage
            or passage["particle_id"].isna().any()
            or passage["particle_id"].duplicated().any()
        ):
            raise ValueError(f"Particle population does not close for {run_id}")
        required = {"crossed_outlet", "landmark_eligible"}
        if not required.issubset(passage.columns):
            raise ValueError(f"Landmark columns are missing for {run_id}")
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
                f"Target age mismatch for {run_id}: {sorted(targets)} versus {target_age_s}"
            )
        passage = add_stokes_efficiency(
            passage,
            float(record["df_over_dp"]),
            float(record["gas_velocity_m_s"]),
        )
        eligible = passage[event_array(passage["landmark_eligible"])].copy()
        later = eligible[event_array(eligible["crossed_outlet"])]
        censored = eligible[~event_array(eligible["crossed_outlet"])]
        if later.empty or censored.empty:
            raise ValueError(f"Both outcome groups are required for {run_id}")
        ages = pd.to_numeric(
            eligible["landmark_observed_age_since_first_observation_s"],
            errors="coerce",
        ).dropna()
        if ages.empty or (ages + 1.0e-15 < target_age_s).any():
            raise ValueError(f"Invalid observed landmark ages for {run_id}")
        observed_ages.extend(float(value) for value in ages)
        row: dict[str, object] = {
            "target_age_s": target_age_s,
            "run_id": run_id,
            "df_over_dp": float(record["df_over_dp"]),
            "gas_velocity_m_s": float(record["gas_velocity_m_s"]),
            "bed_seed": int(record["bed_seed"]),
            "release_seed": int(record["release_seed"]),
            "landmark_eligible_particles": len(eligible),
            "later_crossed_particles": len(later),
            "right_censored_particles": len(censored),
            "observed_age_min_s": float(ages.min()),
            "observed_age_max_s": float(ages.max()),
        }
        for metric, (column, _expected_sign, _family) in METRICS.items():
            if column not in eligible.columns:
                raise ValueError(f"{run_id} lacks {column}")
            row[f"{metric}_cliffs_delta"] = cliffs_delta(
                pd.to_numeric(later[column], errors="coerce").to_numpy(dtype=float),
                pd.to_numeric(censored[column], errors="coerce").to_numpy(dtype=float),
            )
        rows.append(row)
        provenance.append(
            {
                "target_age_s": f"{target_age_s:.12g}",
                "run_id": run_id,
                "path": str(path.resolve()),
                "sha256": sha256(path),
            }
        )
    return (
        pd.DataFrame(rows),
        {
            "target_age_s": target_age_s,
            "analysis_root": str(analysis_root.resolve()),
            "observed_age_min_s": min(observed_ages),
            "observed_age_max_s": max(observed_ages),
        },
        provenance,
    )


def analyze(
    manifest_path: Path,
    analyses: list[tuple[float, Path]],
    out_dir: Path,
    *,
    expected_runs: int = 11,
    expected_particles: int = 3000,
    thresholds: tuple[int, ...] = DEFAULT_THRESHOLDS,
) -> dict[str, object]:
    """Analyze all target ages and write per-run and summary tables."""

    if len(analyses) < 2:
        raise ValueError("At least two target ages are required")
    targets = [target for target, _root in analyses]
    if len(set(targets)) != len(targets):
        raise ValueError("Target ages must be unique")
    manifest = _load_manifest(manifest_path, expected_runs)
    all_effects: list[pd.DataFrame] = []
    age_records: list[dict[str, object]] = []
    inputs: list[dict[str, str]] = []
    for target_age_s, analysis_root in sorted(analyses):
        effects, age_record, provenance = _analyze_age(
            manifest, target_age_s, analysis_root, expected_particles
        )
        all_effects.append(effects)
        age_records.append(age_record)
        inputs.extend(provenance)
    effect_table = pd.concat(all_effects, ignore_index=True)

    # As the landmark moves later, particles can leave but cannot enter the
    # future-crossing risk set.
    for run_id, group in effect_table.groupby("run_id", sort=False):
        ordered = group.sort_values("target_age_s")
        later_counts = ordered["later_crossed_particles"].to_numpy(dtype=int)
        eligible_counts = ordered["landmark_eligible_particles"].to_numpy(dtype=int)
        if np.any(np.diff(later_counts) > 0) or np.any(np.diff(eligible_counts) > 0):
            raise ValueError(f"Landmark risk set grows with age for {run_id}")

    summary_rows: list[dict[str, object]] = []
    for target_age_s, age_group in effect_table.groupby("target_age_s", sort=True):
        age_record = next(
            record for record in age_records if record["target_age_s"] == target_age_s
        )
        for threshold in thresholds:
            selected = age_group[
                age_group["later_crossed_particles"] >= threshold
            ]
            for metric, (_column, expected_sign, family) in METRICS.items():
                values = selected[f"{metric}_cliffs_delta"].tolist()
                if not values:
                    continue
                summary_rows.append(
                    {
                        "target_age_s": target_age_s,
                        "observed_age_min_s": age_record["observed_age_min_s"],
                        "observed_age_max_s": age_record["observed_age_max_s"],
                        "minimum_later_crossed_particles": threshold,
                        "metric": metric,
                        "metric_family": family,
                        "expected_sign": expected_sign,
                        **summarize_values(values, expected_sign),
                    }
                )
    summary_table = pd.DataFrame(summary_rows)

    cross_age: list[dict[str, object]] = []
    transition_rows: list[dict[str, object]] = []
    ordered_targets = sorted(targets)
    for metric, (_column, expected_sign, family) in METRICS.items():
        column = f"{metric}_cliffs_delta"
        values = effect_table[column].to_numpy(dtype=float)
        pivot = effect_table.pivot(
            index="run_id", columns="target_age_s", values=column
        )[ordered_targets]
        signed = pivot * expected_sign
        consistent_runs = 0
        for _run_id, group in effect_table.groupby("run_id"):
            run_values = group[column].to_numpy(dtype=float)
            if len(run_values) == len(analyses) and np.all(run_values * expected_sign > 0):
                consistent_runs += 1
        cross_age.append(
            {
                "metric": metric,
                "metric_family": family,
                "expected_sign": expected_sign,
                "run_age_cells": int(np.isfinite(values).sum()),
                "expected_direction_cells": int(
                    np.sum(np.isfinite(values) & (values * expected_sign > 0))
                ),
                "opposite_direction_cells": int(
                    np.sum(np.isfinite(values) & (values * expected_sign < 0))
                ),
                "zero_cells": int(np.sum(np.isfinite(values) & (values == 0))),
                "runs_expected_at_every_age": consistent_runs,
                "total_runs": expected_runs,
                "median_cliffs_delta_across_cells": float(np.nanmedian(values)),
                "runs_with_nondecreasing_signed_effect": int(
                    np.all(np.diff(signed.to_numpy(dtype=float), axis=1) >= 0.0, axis=1).sum()
                ),
                "median_expected_signed_delta_by_age": {
                    f"{age:.12g}": float(signed[age].median())
                    for age in ordered_targets
                },
            }
        )
        for earlier, later in zip(ordered_targets, ordered_targets[1:]):
            earlier_expected = signed[earlier] > 0.0
            later_expected = signed[later] > 0.0
            transition_rows.append(
                {
                    "metric": metric,
                    "metric_family": family,
                    "expected_sign": expected_sign,
                    "earlier_target_age_s": earlier,
                    "later_target_age_s": later,
                    "retained_expected_direction": int(
                        (earlier_expected & later_expected).sum()
                    ),
                    "gained_expected_direction": int(
                        (~earlier_expected & later_expected).sum()
                    ),
                    "lost_expected_direction": int(
                        (earlier_expected & ~later_expected).sum()
                    ),
                    "nonexpected_at_both_ages": int(
                        (~earlier_expected & ~later_expected).sum()
                    ),
                    "signed_effect_increased": int(
                        (signed[later] > signed[earlier]).sum()
                    ),
                    "signed_effect_decreased": int(
                        (signed[later] < signed[earlier]).sum()
                    ),
                    "total_runs": expected_runs,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    effect_path = out_dir / "open_outlet_common_age_time_effect_sizes.csv"
    summary_path = out_dir / "open_outlet_common_age_time_sensitivity.csv"
    transition_path = out_dir / "open_outlet_common_age_time_transitions.csv"
    json_path = out_dir / "open_outlet_common_age_time_sensitivity.json"
    effect_table.to_csv(effect_path, index=False)
    summary_table.to_csv(summary_path, index=False)
    pd.DataFrame(transition_rows).to_csv(transition_path, index=False)
    manifest_hash = sha256(manifest_path)
    result: dict[str, object] = {
        "schema_version": 1,
        "status": "complete",
        "scope": (
            "Within-run Cliff's delta across predefined common-age landmarks. "
            "Particles are correlated within each DEM run; design cases are not "
            "treated as independent population replicates."
        ),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": manifest_hash,
        "target_ages_s": sorted(targets),
        "expected_runs": expected_runs,
        "expected_particles_per_run": expected_particles,
        "age_records": age_records,
        "particle_table_inputs": inputs,
        "particle_table_input_set_sha256": hashlib.sha256(
            "\n".join(
                f"{item['target_age_s']} {item['run_id']} {item['sha256']}"
                for item in sorted(
                    inputs, key=lambda item: (item["target_age_s"], item["run_id"])
                )
            ).encode()
        ).hexdigest(),
        "risk_sets_nonincreasing_with_age": True,
        "summary": summary_rows,
        "cross_age_summary": cross_age,
        "transition_summary": transition_rows,
        "effect_size_csv": str(effect_path.resolve()),
        "effect_size_csv_sha256": sha256(effect_path),
        "summary_csv": str(summary_path.resolve()),
        "summary_csv_sha256": sha256(summary_path),
        "transition_csv": str(transition_path.resolve()),
        "transition_csv_sha256": sha256(transition_path),
    }
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["json"] = str(json_path.resolve())
    return result


def parse_args() -> argparse.Namespace:
    """Parse formal manifest, analysis roots and output directory."""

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
    """Run the multi-age robustness analysis."""

    args = parse_args()
    print(json.dumps(analyze(args.manifest, args.analysis, args.out), indent=2))


if __name__ == "__main__":
    main()
