#!/usr/bin/env python3
"""Synthesize reviewer-facing evidence from audited open-outlet DEM runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import gammaln, xlogy
from scipy.stats import spearmanr


MU_G = 1.96e-5
RHO_FINE = 2390.0
DP_M = 1.0e-3
GRAVITY = 9.81
TOTAL_INJECTED = 3000
OPERATIONAL_BTC_LEVELS = (
    (0.005, "first_btc_0p005_s"),
    (0.010, "first_btc_0p01_s"),
    (0.020, "first_btc_0p02_s"),
)
CANDIDATE_MODELS = (
    "intercept_only",
    "size_only",
    "velocity_only",
    "force_ratio_only",
    "pore_transit_stokes_only",
    "force_plus_geometry",
    "size_velocity_interaction",
)
FDW_COMPETITIVE_EXCESS_RMSE = 0.10
LANDMARK_EFFECT_METRICS = (
    "landmark_net_axial_displacement_m",
    "landmark_axial_transport_efficiency_vs_unobstructed_stokes",
    "landmark_sampled_tortuosity",
    "landmark_sampled_backtracking_fraction",
    "landmark_sampled_transverse_to_axial_path",
    "landmark_mean_vx_m_s",
    "landmark_positive_vx_sample_fraction",
    "landmark_sampled_bed_overlap_fraction",
    "landmark_sampled_bed_proximity_fraction",
    "landmark_minimum_sampled_bed_surface_clearance_m",
)
LANDMARK_GEOMETRY_COUPLING_METRICS = (
    "efficiency_vs_clearance_over_df",
    "efficiency_vs_bed_proximity_fraction",
    "efficiency_vs_backtracking_fraction",
    "efficiency_vs_tortuosity",
)


def strict_json_value(value: object) -> object:
    """Convert NumPy scalars and undefined numerical values to strict JSON."""
    if isinstance(value, dict):
        return {str(key): strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_json_value(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_strict_json(path: Path, payload: object) -> None:
    """Write standards-compliant JSON, mapping undefined metrics to null."""
    path.write_text(
        json.dumps(strict_json_value(payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one evidence artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def strict_boolean(value: object) -> bool:
    """Interpret only explicit true values as true."""
    return value is True or isinstance(value, np.bool_) and bool(value) or (
        isinstance(value, str) and value.strip().lower() == "true"
    )


def validate_complete_case_sources(
    complete: pd.DataFrame,
    analysis_root: Path,
    *,
    summary_path: Path,
    expected_run_count: int,
) -> dict[str, object]:
    """Validate and hash every per-case source used by terminal synthesis."""
    if len(complete) != expected_run_count:
        raise ValueError(
            f"Expected {expected_run_count} complete source cases, found {len(complete)}"
        )
    if "run_id" not in complete or complete["run_id"].astype(str).duplicated().any():
        raise ValueError("Complete source table requires unique run IDs")
    records: dict[str, object] = {}
    for row in complete.to_dict(orient="records"):
        run_id = str(row["run_id"])
        case_root = analysis_root / "cases" / run_id
        paths = {
            "transport_audit": case_root / "audit.json",
            "breakthrough_timeseries": case_root / "breakthrough_timeseries.csv",
            "particle_first_passage": case_root / "particle_first_passage.csv",
        }
        missing = [
            str(path)
            for path in paths.values()
            if not path.is_file() or path.stat().st_size == 0
        ]
        if missing:
            raise FileNotFoundError(
                f"Terminal synthesis lacks per-case sources for {run_id}: {missing}"
            )
        audit = json.loads(paths["transport_audit"].read_text(encoding="utf-8"))
        time_series = pd.read_csv(paths["breakthrough_timeseries"])
        passage = pd.read_csv(paths["particle_first_passage"])
        inserted = int(audit.get("inserted_count_final", -1))
        in_domain = int(audit.get("in_domain_fine_count_final", -1))
        removed = int(audit.get("removed_count_final", -1))
        outlet = int(audit.get("outlet_count_final", -1))
        issues_empty = audit.get("issues", "") in ("", [], None)
        terminal_checks = {
            "run_id_matches": audit.get("run_id") == run_id,
            "status_complete": audit.get("status") == "complete",
            "issues_empty": issues_empty,
            "inserted_count_3000": inserted == TOTAL_INJECTED,
            "inventory_balance_closed": in_domain + removed == inserted,
            "open_collector_accounting_passed": strict_boolean(
                audit.get("open_collector_particle_accounting_passed")
            ),
            "unique_xhigh_removal_verified": strict_boolean(
                audit.get("unique_xhigh_removal_verified")
            ),
            "thermo_atom_conservation_passed": strict_boolean(
                audit.get("thermo_atom_conservation_passed")
            ),
            "dangerous_neighbor_builds_audited": strict_boolean(
                audit.get("dangerous_neighbor_builds_audited")
            ),
            "dangerous_neighbor_builds_zero": int(
                audit.get("dangerous_neighbor_builds_total", -1)
            )
            == 0,
            "dangerous_neighbor_builds_passed": strict_boolean(
                audit.get("dangerous_neighbor_builds_passed")
            ),
            "never_observed_inserted_zero": int(
                audit.get("never_observed_inserted_count", -1)
            )
            == 0,
            "reappeared_after_removal_zero": int(
                audit.get("reappeared_after_removal_count", -1)
            )
            == 0,
        }
        failed = [name for name, passed in terminal_checks.items() if not passed]
        if failed:
            raise ValueError(f"Terminal source checks fail for {run_id}: {failed}")
        if time_series.empty or passage.empty:
            raise ValueError(f"Terminal per-case tables are empty for {run_id}")
        steps = pd.to_numeric(time_series["timestep"], errors="coerce").to_numpy(
            dtype=float
        )
        if (
            not np.isfinite(steps).all()
            or np.any(np.diff(steps) <= 0.0)
            or int(steps[-1]) != int(audit.get("last_timestep", -1))
        ):
            raise ValueError(f"Terminal time-series sequence is invalid for {run_id}")
        final = time_series.iloc[-1]
        final_checks = {
            "inserted_count": int(final["inserted_count"]) == inserted,
            "in_domain_fine_count": int(final["in_domain_fine_count"]) == in_domain,
            "removed_count_cumulative": int(final["removed_count_cumulative"])
            == removed,
            "outlet_count_cumulative": int(final["outlet_count_cumulative"])
            == outlet,
            "btc_total": np.isclose(
                float(final["btc_total"]),
                0.0 if inserted == 0 else outlet / inserted,
                rtol=0.0,
                atol=1.0e-12,
            ),
        }
        failed = [name for name, passed in final_checks.items() if not passed]
        if failed:
            raise ValueError(f"Terminal time-series closure fails for {run_id}: {failed}")
        if (
            len(passage) != inserted
            or "particle_id" not in passage
            or passage["particle_id"].isna().any()
            or passage["particle_id"].duplicated().any()
            or "crossed_outlet" not in passage
            or int(passage["crossed_outlet"].map(strict_boolean).sum()) != outlet
        ):
            raise ValueError(f"Terminal first-passage population does not close for {run_id}")
        summary_checks = {
            "last_timestep": int(row.get("last_timestep", -1))
            == int(audit["last_timestep"]),
            "inserted_count_final": int(row.get("inserted_count_final", -1))
            == inserted,
            "in_domain_fine_count_final": int(
                row.get("in_domain_fine_count_final", -1)
            )
            == in_domain,
            "removed_count_final": int(row.get("removed_count_final", -1))
            == removed,
            "outlet_count_final": int(row.get("outlet_count_final", -1)) == outlet,
            "btc_final": np.isclose(
                float(row.get("btc_final", math.nan)),
                float(audit.get("btc_final", math.nan)),
                rtol=0.0,
                atol=1.0e-12,
            ),
        }
        failed = [name for name, passed in summary_checks.items() if not passed]
        if failed:
            raise ValueError(f"Terminal summary row does not match {run_id}: {failed}")
        records[run_id] = {
            "last_timestep": int(audit["last_timestep"]),
            "inserted_count_final": inserted,
            "in_domain_fine_count_final": in_domain,
            "removed_count_final": removed,
            "outlet_count_final": outlet,
            "particle_id_count": int(len(passage)),
            "particle_id_unique": True,
            "artifacts_sha256": {
                name: sha256_file(path) for name, path in paths.items()
            },
        }
    return {
        "schema_version": 1,
        "status": (
            "complete_terminal_synthesis_sources"
            if expected_run_count == 35
            else "partial_terminal_synthesis_sources"
        ),
        "case_count": int(len(records)),
        "expected_case_count": int(expected_run_count),
        "source_summary": {
            "path": str(summary_path.resolve()),
            "sha256": sha256_file(summary_path),
        },
        "synthesis_script_sha256": sha256_file(Path(__file__).resolve()),
        "cases": records,
    }


def partial_evidence_status(
    complete_run_count: int,
    baseline_case_count: int,
    models: list[dict[str, object]],
) -> dict[str, object]:
    """Describe partial synthesis without releasing manuscript claims."""
    return {
        "schema_version": 1,
        "status": "partial_insufficient_for_manuscript_claims",
        "manuscript_claims_allowed": False,
        "complete_run_count": int(complete_run_count),
        "required_complete_run_count": 35,
        "baseline_case_count": int(baseline_case_count),
        "required_baseline_case_count": 25,
        "preflight_model_count": len(models),
        "preflight_models": [str(model.get("model", "")) for model in models],
        "scope": (
            "Pipeline preflight only. Parameter trends, descriptor ranking, "
            "thresholds and stochastic conclusions require the complete "
            "predeclared design."
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, help="Audited run summary CSV.")
    parser.add_argument("--analysis-root", required=True, help="Directory containing per-case time series.")
    parser.add_argument("--out-dir", required=True, help="Output directory for tables, figures, and report.")
    parser.add_argument("--allow-partial", action="store_true", help="Analyze completed runs without enforcing all 35 runs.")
    return parser.parse_args()


def snapshot_at_or_before(time_series: pd.DataFrame, time_s: float) -> pd.Series:
    """Return the last sampled state at or before a requested observation time."""
    eligible = time_series[pd.to_numeric(time_series["time_s"], errors="coerce") <= time_s + 1.0e-12]
    if eligible.empty:
        raise ValueError(f"No trajectory frame exists at or before {time_s:g} s.")
    return eligible.sort_values("time_s").iloc[-1]


def snapshot_bracket(
    time_series: pd.DataFrame, time_s: float
) -> tuple[pd.Series, pd.Series]:
    """Return the saved states immediately bracketing a requested horizon."""
    times = pd.to_numeric(time_series["time_s"], errors="coerce")
    if not np.isfinite(times.to_numpy(dtype=float)).all():
        raise ValueError("Time series contains a non-finite saved time.")
    ordered = time_series.assign(_audit_time=times).sort_values("_audit_time")
    lower = ordered[ordered["_audit_time"] <= time_s + 1.0e-12]
    upper = ordered[ordered["_audit_time"] >= time_s - 1.0e-12]
    if lower.empty or upper.empty:
        raise ValueError(f"Saved states do not bracket {time_s:g} s.")
    return lower.iloc[-1].drop(labels="_audit_time"), upper.iloc[0].drop(
        labels="_audit_time"
    )


def add_dimensionless_groups(frame: pd.DataFrame) -> pd.DataFrame:
    """Add force ratio and pore-transit Stokes number to a case table."""
    output = frame.copy()
    diameter = output["df_over_dp"].to_numpy(dtype=float) * DP_M
    velocity = output["gas_velocity_m_s"].to_numpy(dtype=float)
    output["drag_to_weight"] = 18.0 * MU_G * velocity / (RHO_FINE * diameter**2 * GRAVITY)
    response_time = RHO_FINE * diameter**2 / (18.0 * MU_G)
    output["particle_response_time_s"] = response_time
    output["pore_transit_stokes"] = response_time * velocity / DP_M
    output["gravity_over_relaxation_velocity_m_s"] = (
        RHO_FINE * diameter**2 * GRAVITY / (18.0 * MU_G)
    )
    return output


def build_near_equal_fdw_pairs(
    baseline: pd.DataFrame,
    max_relative_mismatch: float = 0.03,
) -> pd.DataFrame:
    """Compare cases with nearly equal drag-to-weight ratios.

    Pairs must differ in both fine-particle size and carrier velocity. The
    relative mismatch uses the symmetric difference between the two ``F_d/W``
    values. This direct comparison tests whether the force ratio collapses BTC
    and axial penetration without relying only on a fitted correlation.
    """
    required = {
        "run_id",
        "df_over_dp",
        "gas_velocity_m_s",
        "drag_to_weight",
        "btc_at_0p04",
        "x99_m",
    }
    missing = required.difference(baseline.columns)
    if missing:
        raise ValueError(f"Near-equal Fd/W comparison lacks columns: {sorted(missing)}")
    if not 0.0 < max_relative_mismatch < 1.0:
        raise ValueError("max_relative_mismatch must lie between zero and one")
    rows: list[dict[str, object]] = []
    ordered = baseline.sort_values("run_id").reset_index(drop=True)
    for left_index in range(len(ordered)):
        left = ordered.iloc[left_index]
        for right_index in range(left_index + 1, len(ordered)):
            right = ordered.iloc[right_index]
            if np.isclose(left["df_over_dp"], right["df_over_dp"]):
                continue
            if np.isclose(left["gas_velocity_m_s"], right["gas_velocity_m_s"]):
                continue
            left_fdw = float(left["drag_to_weight"])
            right_fdw = float(right["drag_to_weight"])
            mean_fdw = 0.5 * (left_fdw + right_fdw)
            if not np.isfinite(mean_fdw) or mean_fdw <= 0.0:
                raise ValueError("Near-equal Fd/W comparison requires positive finite ratios")
            mismatch = abs(left_fdw - right_fdw) / mean_fdw
            if mismatch > max_relative_mismatch + 1.0e-15:
                continue
            left_btc = float(left["btc_at_0p04"])
            right_btc = float(right["btc_at_0p04"])
            left_x99 = float(left["x99_m"])
            right_x99 = float(right["x99_m"])
            smaller, larger = sorted(
                (left, right), key=lambda row: float(row["df_over_dp"])
            )
            smaller_btc = float(smaller["btc_at_0p04"])
            larger_btc = float(larger["btc_at_0p04"])
            smaller_x99 = float(smaller["x99_m"])
            larger_x99 = float(larger["x99_m"])
            rows.append(
                {
                    "left_run_id": str(left["run_id"]),
                    "right_run_id": str(right["run_id"]),
                    "left_df_over_dp": float(left["df_over_dp"]),
                    "right_df_over_dp": float(right["df_over_dp"]),
                    "left_gas_velocity_m_s": float(left["gas_velocity_m_s"]),
                    "right_gas_velocity_m_s": float(right["gas_velocity_m_s"]),
                    "left_drag_to_weight": left_fdw,
                    "right_drag_to_weight": right_fdw,
                    "relative_fdw_mismatch": mismatch,
                    "left_btc_at_0p04": left_btc,
                    "right_btc_at_0p04": right_btc,
                    "absolute_btc_difference": abs(left_btc - right_btc),
                    "btc_nonzero_state_discordant": bool((left_btc > 0.0) != (right_btc > 0.0)),
                    "left_x99_m": left_x99,
                    "right_x99_m": right_x99,
                    "absolute_x99_difference_over_dp": abs(left_x99 - right_x99) / DP_M,
                    "smaller_run_id": str(smaller["run_id"]),
                    "larger_run_id": str(larger["run_id"]),
                    "larger_minus_smaller_btc": larger_btc - smaller_btc,
                    "larger_minus_smaller_x99_over_dp": (larger_x99 - smaller_x99)
                    / DP_M,
                }
            )
    columns = [
        "left_run_id",
        "right_run_id",
        "left_df_over_dp",
        "right_df_over_dp",
        "left_gas_velocity_m_s",
        "right_gas_velocity_m_s",
        "left_drag_to_weight",
        "right_drag_to_weight",
        "relative_fdw_mismatch",
        "left_btc_at_0p04",
        "right_btc_at_0p04",
        "absolute_btc_difference",
        "btc_nonzero_state_discordant",
        "left_x99_m",
        "right_x99_m",
        "absolute_x99_difference_over_dp",
        "smaller_run_id",
        "larger_run_id",
        "larger_minus_smaller_btc",
        "larger_minus_smaller_x99_over_dp",
    ]
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["relative_fdw_mismatch", "left_run_id", "right_run_id"]
    ).reset_index(drop=True)


def summarize_near_equal_fdw_pairs(pairs: pd.DataFrame) -> dict[str, object]:
    """Summarize direct near-equal-``F_d/W`` outcome comparisons."""
    if pairs.empty:
        raise ValueError("Near-equal Fd/W comparison produced no pairs")
    maximum_btc = pairs.loc[pairs["absolute_btc_difference"].idxmax()]
    maximum_x99 = pairs.loc[pairs["absolute_x99_difference_over_dp"].idxmax()]
    return {
        "pair_count": int(len(pairs)),
        "maximum_relative_fdw_mismatch": float(pairs["relative_fdw_mismatch"].max()),
        "median_absolute_btc_difference": float(pairs["absolute_btc_difference"].median()),
        "maximum_absolute_btc_difference": float(maximum_btc["absolute_btc_difference"]),
        "maximum_btc_difference_pair": [
            str(maximum_btc["left_run_id"]),
            str(maximum_btc["right_run_id"]),
        ],
        "btc_nonzero_state_discordant_pairs": int(pairs["btc_nonzero_state_discordant"].sum()),
        "larger_btc_lower_pairs": int((pairs["larger_minus_smaller_btc"] < 0.0).sum()),
        "larger_btc_equal_pairs": int(np.isclose(pairs["larger_minus_smaller_btc"], 0.0).sum()),
        "larger_btc_higher_pairs": int((pairs["larger_minus_smaller_btc"] > 0.0).sum()),
        "median_larger_minus_smaller_btc": float(
            pairs["larger_minus_smaller_btc"].median()
        ),
        "median_absolute_x99_difference_over_dp": float(
            pairs["absolute_x99_difference_over_dp"].median()
        ),
        "maximum_absolute_x99_difference_over_dp": float(
            maximum_x99["absolute_x99_difference_over_dp"]
        ),
        "larger_x99_lower_pairs": int(
            (pairs["larger_minus_smaller_x99_over_dp"] < 0.0).sum()
        ),
        "larger_x99_equal_pairs": int(
            np.isclose(pairs["larger_minus_smaller_x99_over_dp"], 0.0).sum()
        ),
        "larger_x99_higher_pairs": int(
            (pairs["larger_minus_smaller_x99_over_dp"] > 0.0).sum()
        ),
        "median_larger_minus_smaller_x99_over_dp": float(
            pairs["larger_minus_smaller_x99_over_dp"].median()
        ),
        "maximum_x99_difference_pair": [
            str(maximum_x99["left_run_id"]),
            str(maximum_x99["right_run_id"]),
        ],
        "scope": (
            "direct descriptive comparison of cases within 3% symmetric Fd/W mismatch; "
            "pairs share one packed bed and are not independent replicates"
        ),
    }


def logistic(value: np.ndarray) -> np.ndarray:
    """Evaluate a numerically stable logistic transform."""
    value = np.clip(value, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-value))


def wilson_interval(counts: np.ndarray, total: int, z_score: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Return Wilson score intervals for finite outlet-crossing counts."""
    if total <= 0:
        raise ValueError("total must be positive")
    counts = np.asarray(counts, dtype=float)
    proportion = counts / total
    denominator = 1.0 + z_score**2 / total
    centre = (proportion + z_score**2 / (2.0 * total)) / denominator
    half_width = (
        z_score
        * np.sqrt(proportion * (1.0 - proportion) / total + z_score**2 / (4.0 * total**2))
        / denominator
    )
    lower = np.maximum(0.0, centre - half_width)
    upper = np.minimum(1.0, centre + half_width)
    lower[counts == 0.0] = 0.0
    upper[counts == total] = 1.0
    return lower, upper


def model_matrix(frame: pd.DataFrame, model_name: str) -> np.ndarray:
    """Build one candidate mechanistic regression design matrix."""
    log_ratio = np.log(frame["df_over_dp"].to_numpy(dtype=float))
    log_velocity = np.log(frame["gas_velocity_m_s"].to_numpy(dtype=float))
    log_force = np.log(frame["drag_to_weight"].to_numpy(dtype=float))
    log_pore_stokes = np.log(frame["pore_transit_stokes"].to_numpy(dtype=float))
    ones = np.ones(len(frame))
    if model_name == "intercept_only":
        return ones[:, None]
    if model_name == "size_only":
        return np.column_stack([ones, log_ratio])
    if model_name == "velocity_only":
        return np.column_stack([ones, log_velocity])
    if model_name == "force_ratio_only":
        return np.column_stack([ones, log_force])
    if model_name == "pore_transit_stokes_only":
        return np.column_stack([ones, log_pore_stokes])
    if model_name == "force_plus_geometry":
        return np.column_stack([ones, log_force, log_ratio])
    if model_name == "size_velocity_interaction":
        return np.column_stack([ones, log_ratio, log_velocity, log_ratio * log_velocity])
    raise ValueError(f"Unknown model: {model_name}")


def fit_binomial_logistic(design: np.ndarray, successes: np.ndarray, trials: int) -> np.ndarray:
    """Fit an aggregated-binomial logistic model with negligible stabilization.

    The objective uses the exact binomial log-likelihood for outlet-crossing
    counts. A very small coefficient penalty, excluding the intercept, prevents
    numerical divergence under near-separation without materially changing the
    reported unpenalized likelihood.
    """
    if trials <= 0 or design.ndim != 2 or design.shape[0] != len(successes):
        raise ValueError("Invalid design, successes, or trial count.")
    successes = np.asarray(successes, dtype=float)
    if np.any((successes < 0.0) | (successes > trials)):
        raise ValueError("Success counts must lie between zero and trials.")
    total_successes = float(np.sum(successes))
    total_trials = float(trials * len(successes))
    if total_successes == 0.0 or total_successes == total_trials:
        # The unpenalized intercept MLE is infinite when every aggregated case
        # has the same boundary outcome. Such a training fold is possible when
        # one complete size or velocity level is held out. Use the predeclared
        # Jeffreys 0.5-count estimate with no unsupported slope.
        probability = (total_successes + 0.5) / (total_trials + 1.0)
        coefficients = np.zeros(design.shape[1], dtype=float)
        coefficients[0] = math.log(probability / (1.0 - probability))
        return coefficients
    feature_mean = np.mean(design[:, 1:], axis=0)
    feature_scale = np.std(design[:, 1:], axis=0)
    feature_scale = np.where(feature_scale > 0.0, feature_scale, 1.0)
    working_design = design.copy()
    working_design[:, 1:] = (design[:, 1:] - feature_mean) / feature_scale
    ridge = 1.0e-6

    def objective(coefficients: np.ndarray) -> tuple[float, np.ndarray]:
        eta = working_design @ coefficients
        probability = logistic(eta)
        value = float(np.sum(trials * np.logaddexp(0.0, eta) - successes * eta))
        gradient = working_design.T @ (trials * probability - successes)
        value += ridge * float(np.dot(coefficients[1:], coefficients[1:]))
        gradient[1:] += 2.0 * ridge * coefficients[1:]
        return value, gradient

    result = minimize(
        objective,
        np.zeros(working_design.shape[1], dtype=float),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 5000, "maxls": 100, "ftol": 1.0e-12, "gtol": 1.0e-8},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"Binomial logistic fit failed: {result.message}")
    standardized = np.asarray(result.x, dtype=float)
    coefficients = np.empty_like(standardized)
    coefficients[1:] = standardized[1:] / feature_scale
    coefficients[0] = standardized[0] - float(np.dot(coefficients[1:], feature_mean))
    return coefficients


def binomial_log_likelihood(design: np.ndarray, coefficients: np.ndarray, successes: np.ndarray, trials: int) -> float:
    """Return the full unpenalized aggregated-binomial log-likelihood."""
    eta = design @ coefficients
    successes = np.asarray(successes, dtype=float)
    log_combinations = (
        gammaln(trials + 1.0)
        - gammaln(successes + 1.0)
        - gammaln(trials - successes + 1.0)
    )
    return float(
        np.sum(
            log_combinations
            + successes * eta
            - trials * np.logaddexp(0.0, eta)
        )
    )


def binomial_deviance(successes: np.ndarray, predicted: np.ndarray, trials: int) -> float:
    """Return binomial deviance relative to the saturated count model."""
    successes = np.asarray(successes, dtype=float)
    failures = trials - successes
    predicted = np.clip(np.asarray(predicted, dtype=float), 1.0e-12, 1.0 - 1.0e-12)
    expected_success = trials * predicted
    expected_failure = trials * (1.0 - predicted)
    success_term = xlogy(successes, successes / expected_success)
    failure_term = xlogy(failures, failures / expected_failure)
    return float(2.0 * np.sum(success_term + failure_term))


def grouped_level_cv(
    frame: pd.DataFrame,
    model_name: str,
    group_column: str,
) -> dict[str, object]:
    """Predict each complete size or velocity level from all other levels.

    This deliberately tests extrapolation to an unobserved control-variable
    level. It is more demanding than leave-one-case-out validation, where
    neighbouring points at the same size and velocity levels remain available.
    """
    if group_column not in frame:
        raise ValueError(f"Missing grouped-CV column: {group_column}")
    groups = frame[group_column].to_numpy()
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError("Grouped level CV requires at least three distinct levels.")
    successes = frame["outlet_count_at_0p04"].to_numpy(dtype=float)
    design = model_matrix(frame, model_name)
    predicted = np.full(len(frame), np.nan, dtype=float)
    fold_rows: list[dict[str, object]] = []
    for held_out in unique_groups:
        test = groups == held_out
        train = ~test
        training_successes = float(np.sum(successes[train]))
        training_trials = float(TOTAL_INJECTED * np.sum(train))
        boundary_only = training_successes in (0.0, training_trials)
        coefficients = fit_binomial_logistic(design[train], successes[train], TOTAL_INJECTED)
        predicted[test] = logistic(design[test] @ coefficients)
        observed_fold = successes[test] / TOTAL_INJECTED
        fold_rows.append(
            {
                "held_out_level": float(held_out),
                "test_cases": int(np.sum(test)),
                "boundary_only_training_fold": boundary_only,
                "rmse_btc": float(np.sqrt(np.mean((predicted[test] - observed_fold) ** 2))),
                "mae_btc": float(np.mean(np.abs(predicted[test] - observed_fold))),
            }
        )
    if not np.all(np.isfinite(predicted)):
        raise RuntimeError(f"Grouped CV did not predict every row for {group_column}.")
    observed = successes / TOTAL_INJECTED
    return {
        "group_column": group_column,
        "rmse_btc": float(np.sqrt(np.mean((predicted - observed) ** 2))),
        "mae_btc": float(np.mean(np.abs(predicted - observed))),
        "predicted_btc": predicted.tolist(),
        "boundary_only_training_folds": int(
            sum(bool(row["boundary_only_training_fold"]) for row in fold_rows)
        ),
        "folds": fold_rows,
    }


def fit_and_loocv(frame: pd.DataFrame, model_name: str) -> dict[str, object]:
    """Fit an aggregated-binomial BTC model and return LOOCV diagnostics."""
    if len(frame) < 5:
        raise ValueError("At least five complete baseline cases are required.")
    successes = frame["outlet_count_at_0p04"].to_numpy(dtype=float)
    design = model_matrix(frame, model_name)
    coefficients = fit_binomial_logistic(design, successes, TOTAL_INJECTED)
    fitted = logistic(design @ coefficients)
    loocv = np.zeros(len(frame), dtype=float)
    boundary_loocv_folds = 0
    for index in range(len(frame)):
        mask = np.arange(len(frame)) != index
        training_successes = float(np.sum(successes[mask]))
        training_trials = float(TOTAL_INJECTED * np.sum(mask))
        boundary_loocv_folds += int(
            training_successes in (0.0, training_trials)
        )
        fold_coef = fit_binomial_logistic(design[mask], successes[mask], TOTAL_INJECTED)
        loocv[index] = logistic(np.asarray([design[index] @ fold_coef]))[0]
    observed = successes / TOTAL_INJECTED
    n = len(frame)
    k = design.shape[1]
    log_likelihood = binomial_log_likelihood(design, coefficients, successes, TOTAL_INJECTED)
    size_level_cv = grouped_level_cv(frame, model_name, "df_over_dp")
    velocity_level_cv = grouped_level_cv(frame, model_name, "gas_velocity_m_s")
    return {
        "model": model_name,
        "coefficients": coefficients.tolist(),
        "rmse_in_sample_btc": float(np.sqrt(np.mean((fitted - observed) ** 2))),
        "rmse_loocv_btc": float(np.sqrt(np.mean((loocv - observed) ** 2))),
        "mae_loocv_btc": float(np.mean(np.abs(loocv - observed))),
        "binomial_log_likelihood": log_likelihood,
        "binomial_deviance": binomial_deviance(successes, fitted, TOTAL_INJECTED),
        "aic_binomial": float(2 * k - 2.0 * log_likelihood),
        "bic_binomial": float(k * math.log(n) - 2.0 * log_likelihood),
        "predicted_btc": fitted.tolist(),
        "loocv_predicted_btc": loocv.tolist(),
        "boundary_fit_policy": (
            "Jeffreys 0.5-count intercept and zero slopes only when a training "
            "fold contains all-zero or all-one aggregated outcomes"
        ),
        "boundary_only_loocv_folds": boundary_loocv_folds,
        "held_out_size_level_cv": size_level_cv,
        "held_out_velocity_level_cv": velocity_level_cv,
    }


def evaluate_independent_packing_transfer(
    independent_cases: pd.DataFrame,
    model: dict[str, object],
) -> dict[str, object]:
    """Evaluate a b401-trained descriptor on untouched packing realizations.

    No coefficient is refitted on the independent b501/b601 outcomes. This is
    therefore a packing-transfer test, not another random split of the 5 x 5
    baseline matrix.
    """
    required = {
        "run_id",
        "df_over_dp",
        "gas_velocity_m_s",
        "bed_seed",
        "outlet_count_at_0p04",
    }
    missing = required.difference(independent_cases.columns)
    if missing:
        raise ValueError(f"Independent packing table lacks columns: {sorted(missing)}")
    if independent_cases.empty or (independent_cases["bed_seed"] == 401).any():
        raise ValueError("Packing transfer requires nonempty beds independent of b401")
    prepared = add_dimensionless_groups(independent_cases).reset_index(drop=True)
    coefficients = np.asarray(model["coefficients"], dtype=float)
    design = model_matrix(prepared, str(model["model"]))
    if design.shape[1] != len(coefficients):
        raise ValueError("Stored coefficient count does not match model design")
    predicted = logistic(design @ coefficients)
    observed = prepared["outlet_count_at_0p04"].to_numpy(dtype=float) / TOTAL_INJECTED
    rows: list[dict[str, object]] = []
    for bed_seed, indices in prepared.groupby("bed_seed", sort=True).groups.items():
        positions = prepared.index.get_indexer(indices)
        bed_observed = observed[positions]
        bed_predicted = predicted[positions]
        rank = spearmanr(bed_observed, bed_predicted).statistic if len(positions) >= 3 else np.nan
        rows.append(
            {
                "bed_seed": int(bed_seed),
                "test_cases": int(len(positions)),
                "rmse_btc": float(np.sqrt(np.mean((bed_predicted - bed_observed) ** 2))),
                "mae_btc": float(np.mean(np.abs(bed_predicted - bed_observed))),
                "spearman_size_order": None if not np.isfinite(rank) else float(rank),
            }
        )
    return {
        "training_bed_seed": 401,
        "independent_bed_seeds": sorted(int(value) for value in prepared["bed_seed"].unique()),
        "test_cases": int(len(prepared)),
        "rmse_btc": float(np.sqrt(np.mean((predicted - observed) ** 2))),
        "mae_btc": float(np.mean(np.abs(predicted - observed))),
        "observed_btc": observed.tolist(),
        "predicted_btc": predicted.tolist(),
        "case_records": prepared[
            ["run_id", "bed_seed", "df_over_dp", "gas_velocity_m_s"]
        ].assign(observed_btc=observed, predicted_btc=predicted).to_dict(orient="records"),
        "per_bed": rows,
        "scope": "coefficients fitted on b401 only; no b501/b601 outcome used for fitting",
    }


def descriptor_robustness_verdict(
    models: list[dict[str, object]],
    competitive_excess: float = FDW_COMPETITIVE_EXCESS_RMSE,
) -> dict[str, object]:
    """Classify force-ratio robustness across four predeclared validations.

    ``uniform_winner`` requires the force-ratio model to attain the unique
    minimum RMSE in every mode. A tie is classified as non-unique rather than
    as evidence for a reliable standalone index. ``competitive_not_uniform``
    allows at most 10% excess over the best RMSE in every mode. Otherwise the
    data do not support the force ratio as a robust standalone evaluation
    index.
    """
    if not 0.0 <= competitive_excess < 1.0:
        raise ValueError("competitive_excess must lie in [0, 1).")
    if {str(model.get("model")) for model in models} != set(CANDIDATE_MODELS):
        raise ValueError("Descriptor robustness requires all predeclared models.")
    if any("independent_packing_transfer" not in model for model in models):
        raise ValueError("Descriptor robustness requires independent-bed transfer.")
    metric_getters = {
        "case_loocv": lambda model: float(model["rmse_loocv_btc"]),
        "held_out_size_level": lambda model: float(
            model["held_out_size_level_cv"]["rmse_btc"]
        ),
        "held_out_velocity_level": lambda model: float(
            model["held_out_velocity_level_cv"]["rmse_btc"]
        ),
        "independent_bed_transfer": lambda model: float(
            model["independent_packing_transfer"]["rmse_btc"]
        ),
    }
    force = next(model for model in models if model["model"] == "force_ratio_only")
    modes: dict[str, object] = {}
    uniform_winner = True
    competitive = True
    for name, getter in metric_getters.items():
        values = {str(model["model"]): getter(model) for model in models}
        if not np.isfinite(list(values.values())).all():
            raise ValueError(f"Descriptor robustness has non-finite {name} RMSE.")
        best_rmse = min(values.values())
        force_rmse = getter(force)
        tolerance = max(1.0e-12, abs(best_rmse) * 1.0e-12)
        best_models = sorted(
            model for model, value in values.items() if value <= best_rmse + tolerance
        )
        force_is_best = force_rmse <= best_rmse + tolerance
        force_is_unique_best = force_is_best and best_models == ["force_ratio_only"]
        relative_excess = (
            0.0
            if force_is_best
            else (force_rmse - best_rmse) / max(best_rmse, 1.0e-12)
        )
        rank = 1 + sum(value < force_rmse - tolerance for value in values.values())
        uniform_winner = uniform_winner and force_is_unique_best
        competitive = competitive and relative_excess <= competitive_excess
        modes[name] = {
            "force_ratio_rmse": force_rmse,
            "best_rmse": best_rmse,
            "best_models": best_models,
            "force_ratio_is_best": force_is_best,
            "force_ratio_is_unique_best": force_is_unique_best,
            "force_ratio_rank": int(rank),
            "relative_excess_over_best": relative_excess,
        }
    verdict = (
        "uniform_winner"
        if uniform_winner
        else "competitive_not_uniform" if competitive else "not_supported_as_robust_index"
    )
    return {
        "verdict": verdict,
        "competitive_excess_rmse_limit": competitive_excess,
        "uniform_winner_required_for_reliable_index_claim": True,
        "modes": modes,
        "interpretation": (
            "Fd/W may be called a reliable standalone evaluation index only "
            "for the uniform_winner verdict; competitive_not_uniform denotes "
            "a compact but non-unique descriptor, and not_supported_as_robust_index "
            "requires rejection of the reliability claim"
        ),
    }


def load_timeseries(analysis_root: Path, run_id: str) -> pd.DataFrame:
    """Load one audited per-case breakthrough trajectory."""
    path = analysis_root / "cases" / run_id / "breakthrough_timeseries.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def load_first_passage(analysis_root: Path, run_id: str) -> pd.DataFrame:
    """Load one per-particle first-passage and censoring table."""
    path = analysis_root / "cases" / run_id / "particle_first_passage.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def kaplan_meier_summary(
    durations: np.ndarray,
    events: np.ndarray,
    horizon_s: float | None = None,
) -> dict[str, float | int]:
    """Summarize right-censored residence times over one explicit horizon."""
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=bool)
    if len(durations) == 0 or len(durations) != len(events) or np.any(durations < 0.0):
        raise ValueError("Durations and event indicators must be non-empty, aligned, and nonnegative.")
    observed_horizon = float(np.max(durations))
    horizon = observed_horizon if horizon_s is None else float(horizon_s)
    if not np.isfinite(horizon) or horizon + 1.0e-15 < observed_horizon:
        raise ValueError("RMST horizon must be finite and no earlier than every duration.")
    survival = 1.0
    previous_time = 0.0
    restricted_mean = 0.0
    median = float("nan")
    for time in np.unique(np.sort(durations)):
        restricted_mean += survival * (float(time) - previous_time)
        at_risk = int(np.sum(durations >= time))
        events_now = int(np.sum(events & np.isclose(durations, time, rtol=0.0, atol=1.0e-15)))
        if at_risk > 0 and events_now > 0:
            survival *= 1.0 - events_now / at_risk
            if not np.isfinite(median) and survival <= 0.5:
                median = float(time)
        previous_time = float(time)
    restricted_mean += survival * max(0.0, horizon - previous_time)
    return {
        "particles_observed": len(durations),
        "crossing_events": int(np.sum(events)),
        "right_censored": int(np.sum(~events)),
        "km_survival_at_horizon": float(survival),
        "km_median_residence_s": median,
        "rmst_to_horizon_s": float(restricted_mean),
        "rmst_horizon_s": horizon,
    }


def kaplan_meier_curve(durations: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a post-event Kaplan-Meier step curve for right-censored times."""
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=bool)
    if len(durations) == 0 or len(durations) != len(events):
        raise ValueError("Durations and events must be non-empty and aligned.")
    times = [0.0]
    survival_values = [1.0]
    survival = 1.0
    for time in np.unique(np.sort(durations[events])):
        at_risk = int(np.sum(durations >= time))
        events_now = int(np.sum(events & np.isclose(durations, time, rtol=0.0, atol=1.0e-15)))
        if at_risk > 0:
            survival *= 1.0 - events_now / at_risk
            times.append(float(time))
            survival_values.append(float(survival))
    horizon = float(np.max(durations))
    if horizon > times[-1]:
        times.append(horizon)
        survival_values.append(float(survival))
    return np.asarray(times), np.asarray(survival_values)


def event_array(series: pd.Series) -> np.ndarray:
    """Convert a CSV boolean column without treating the string 'False' as true."""
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    normalized = series.astype(str).str.strip().str.lower()
    if not normalized.isin(["true", "false"]).all():
        raise ValueError("crossed_outlet contains values other than true/false")
    return normalized.eq("true").to_numpy(dtype=bool)


def unobstructed_stokes_transit_time(distance_m: float, initial_velocity_m_s: float, gas_velocity_m_s: float, response_time_s: float) -> float:
    """Return the remaining no-contact transit time under one-way Stokes drag.

    The analytical displacement is
    ``u_g t + (v_0-u_g) tau [1-exp(-t/tau)]``. A bracketed solve is
    used because the first observed axial velocity may be negative after a
    contact, even though the long-time displacement is downstream.
    """
    if distance_m <= 0.0:
        return 0.0
    if gas_velocity_m_s <= 0.0 or response_time_s <= 0.0 or not np.isfinite(initial_velocity_m_s):
        return float("nan")

    def residual(time_s: float) -> float:
        displacement = gas_velocity_m_s * time_s + (initial_velocity_m_s - gas_velocity_m_s) * response_time_s * (
            1.0 - math.exp(-time_s / response_time_s)
        )
        return displacement - distance_m

    upper = max(distance_m / gas_velocity_m_s, response_time_s, 1.0e-12)
    for _ in range(60):
        if residual(upper) >= 0.0:
            return float(brentq(residual, 0.0, upper))
        upper *= 2.0
    return float("nan")


def unobstructed_stokes_displacement(
    time_s: np.ndarray | float,
    initial_velocity_m_s: np.ndarray | float,
    gas_velocity_m_s: float,
    response_time_s: float,
) -> np.ndarray:
    """Return contact-free axial displacement under one-way Stokes drag."""
    time = np.asarray(time_s, dtype=float)
    initial_velocity = np.asarray(initial_velocity_m_s, dtype=float)
    if gas_velocity_m_s <= 0.0 or response_time_s <= 0.0:
        raise ValueError("gas velocity and response time must be positive")
    return gas_velocity_m_s * time + (
        initial_velocity - gas_velocity_m_s
    ) * response_time_s * (1.0 - np.exp(-time / response_time_s))


def add_landmark_unobstructed_reference(
    passage: pd.DataFrame,
    df_over_dp: float,
    gas_velocity_m_s: float,
) -> pd.DataFrame:
    """Normalize common-age axial advance by the matched free Stokes motion.

    The reference starts from each particle's first saved axial velocity and is
    evaluated at that particle's actual saved landmark age. Nonpositive or
    nonfinite reference displacements are left undefined rather than clipped.
    """
    required = {
        "first_observed_vx_m_s",
        "landmark_observed_age_since_first_observation_s",
        "landmark_net_axial_displacement_m",
    }
    missing = required.difference(passage.columns)
    if missing:
        raise ValueError(f"Landmark Stokes reference lacks columns: {sorted(missing)}")
    diameter_m = float(df_over_dp) * DP_M
    response_time_s = RHO_FINE * diameter_m**2 / (18.0 * MU_G)
    age = pd.to_numeric(
        passage["landmark_observed_age_since_first_observation_s"], errors="coerce"
    ).to_numpy(dtype=float)
    initial_velocity = pd.to_numeric(
        passage["first_observed_vx_m_s"], errors="coerce"
    ).to_numpy(dtype=float)
    reference = unobstructed_stokes_displacement(
        age,
        initial_velocity,
        gas_velocity_m_s,
        response_time_s,
    )
    observed = pd.to_numeric(
        passage["landmark_net_axial_displacement_m"], errors="coerce"
    ).to_numpy(dtype=float)
    output = passage.copy()
    output["landmark_unobstructed_stokes_displacement_m"] = reference
    output["landmark_axial_transport_efficiency_vs_unobstructed_stokes"] = np.divide(
        observed,
        reference,
        out=np.full_like(observed, np.nan),
        where=np.isfinite(observed) & np.isfinite(reference) & (reference > 0.0),
    )
    return output


def add_unobstructed_transit_reference(
    passage: pd.DataFrame,
    df_over_dp: float,
    gas_velocity_m_s: float,
    outlet_m: float = 0.045,
) -> pd.DataFrame:
    """Add a no-contact Stokes transit reference and observed retardation ratio."""
    output = passage.copy()
    diameter_m = float(df_over_dp) * DP_M
    response_time_s = RHO_FINE * diameter_m**2 / (18.0 * MU_G)
    free_times = [
        unobstructed_stokes_transit_time(
            max(0.0, outlet_m - float(x_value)),
            float(vx_value),
            float(gas_velocity_m_s),
            response_time_s,
        )
        for x_value, vx_value in zip(output["first_observed_x_m"], output["first_observed_vx_m_s"])
    ]
    output["unobstructed_stokes_transit_time_s"] = free_times
    observed = pd.to_numeric(output["residence_or_censor_time_s"], errors="coerce").to_numpy(dtype=float)
    reference = np.asarray(free_times, dtype=float)
    output["observed_retardation_or_censor_ratio"] = np.divide(
        observed,
        reference,
        out=np.full_like(observed, np.nan),
        where=np.isfinite(reference) & (reference > 0.0),
    )
    output["retardation_is_lower_bound"] = ~event_array(output["crossed_outlet"])
    return output


def summarize_first_passage(complete: pd.DataFrame, analysis_root: Path) -> pd.DataFrame:
    """Create one right-censored residence-time summary per completed run."""
    rows: list[dict[str, object]] = []
    for record in complete.to_dict(orient="records"):
        passage = load_first_passage(analysis_root, str(record["run_id"]))
        if (
            "first_observed_beyond_outlet" in passage
            and event_array(passage["first_observed_beyond_outlet"]).any()
        ):
            raise ValueError(
                f"{record['run_id']} contains outlet events first observed beyond the plane; "
                "standard right-censored residence analysis is not valid for those particles"
            )
        summary = kaplan_meier_summary(
            passage["residence_or_censor_time_s"].to_numpy(dtype=float),
            event_array(passage["crossed_outlet"]),
        )
        if {
            "particle_age_origin_definition",
            "first_observation_lag_upper_bound_s",
        }.issubset(passage.columns):
            origins = set(passage["particle_age_origin_definition"].astype(str))
            if origins != {"first_saved_state"}:
                raise ValueError(
                    f"{record['run_id']} has inconsistent particle-age origins: {origins}"
                )
            summary["particle_age_origin_definition"] = "first_saved_state"
            summary["maximum_first_observation_lag_s"] = float(
                pd.to_numeric(
                    passage["first_observation_lag_upper_bound_s"], errors="raise"
                ).max()
            )
        if "residence_lower_endpoint_s" in passage:
            lower_summary = kaplan_meier_summary(
                passage["residence_lower_endpoint_s"].to_numpy(dtype=float),
                event_array(passage["crossed_outlet"]),
                horizon_s=float(summary["rmst_horizon_s"]),
            )
            summary["rmst_crossing_interval_lower_s"] = lower_summary["rmst_to_horizon_s"]
            summary["rmst_crossing_interval_upper_s"] = summary["rmst_to_horizon_s"]
            widths = pd.to_numeric(
                passage.get("first_crossing_observation_interval_s", pd.Series(dtype=float)), errors="coerce"
            ).dropna()
            summary["max_crossing_observation_interval_s"] = (
                float(widths.max()) if len(widths) else float("nan")
            )
        rows.append({**record, **summary})
    return pd.DataFrame(rows)


def summarize_trajectory_mechanisms(complete: pd.DataFrame, analysis_root: Path) -> pd.DataFrame:
    """Summarize dump-sampled trajectory geometry by run and outlet outcome.

    The saved-frame path is a lower bound on the true trajectory. Results are
    therefore reported as descriptive mechanism diagnostics, not as continuous
    collision-scale path statistics or independent-particle uncertainty.
    """
    core_metrics = [
        "sampled_tortuosity",
        "sampled_backtracking_fraction",
        "sampled_transverse_to_axial_path",
        "mean_vx_m_s",
        "positive_vx_sample_fraction",
        "observed_retardation_or_censor_ratio",
    ]
    proximity_metrics = [
        "sampled_bed_overlap_fraction",
        "sampled_bed_proximity_fraction",
        "minimum_sampled_bed_surface_clearance_over_df",
    ]
    rows: list[dict[str, object]] = []
    for record in complete.to_dict(orient="records"):
        passage = load_first_passage(analysis_root, str(record["run_id"]))
        metrics = core_metrics + [
            metric for metric in proximity_metrics if metric in passage.columns
        ]
        required_raw = set(core_metrics).difference({"observed_retardation_or_censor_ratio"}) | {
            "first_observed_x_m",
            "first_observed_vx_m_s",
            "residence_or_censor_time_s",
        }
        if not required_raw.issubset(passage.columns):
            continue
        passage = add_unobstructed_transit_reference(
            passage,
            float(record["df_over_dp"]),
            float(record["gas_velocity_m_s"]),
        )
        passage = passage.copy()
        passage["outcome"] = np.where(event_array(passage["crossed_outlet"]), "crossed", "right_censored")
        for outcome, group in passage.groupby("outcome", sort=True):
            row: dict[str, object] = {**record, "outcome": outcome, "particle_count": len(group)}
            if "top_wall_proximity_before_crossing_or_censoring" in group:
                top_near = event_array(
                    group["top_wall_proximity_before_crossing_or_censoring"]
                )
                row["top_wall_proximity_particles"] = int(np.sum(top_near))
                row["top_wall_proximity_fraction"] = float(np.mean(top_near))
            for metric in metrics:
                values = pd.to_numeric(group[metric], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                row[f"{metric}_n"] = len(values)
                row[f"{metric}_median"] = float(values.median()) if len(values) else float("nan")
                row[f"{metric}_q25"] = float(values.quantile(0.25)) if len(values) else float("nan")
                row[f"{metric}_q75"] = float(values.quantile(0.75)) if len(values) else float("nan")
            row["sampling_scope"] = "piecewise-linear segments between saved dump frames; path metrics are lower bounds"
            rows.append(row)
    return pd.DataFrame(rows)


def build_outcome_contrasts(trajectory_mechanisms: pd.DataFrame) -> pd.DataFrame:
    """Build descriptive within-run crossed-minus-censored path contrasts.

    Particle trajectories in one DEM realization are correlated, and crossed
    and censored paths have outcome-dependent observation durations. The
    returned values are therefore effect-size diagnostics, not independent
    particle tests.
    """
    metrics = [
        "sampled_tortuosity_median",
        "sampled_backtracking_fraction_median",
        "sampled_transverse_to_axial_path_median",
        "mean_vx_m_s_median",
        "positive_vx_sample_fraction_median",
        "sampled_bed_overlap_fraction_median",
        "sampled_bed_proximity_fraction_median",
        "minimum_sampled_bed_surface_clearance_over_df_median",
    ]
    if trajectory_mechanisms.empty or not {"run_id", "outcome"}.issubset(
        trajectory_mechanisms.columns
    ):
        return pd.DataFrame()
    metadata = [
        column
        for column in (
            "run_id",
            "df_over_dp",
            "gas_velocity_m_s",
            "bed_seed",
            "release_seed",
            "observation_time_s",
        )
        if column in trajectory_mechanisms
    ]
    rows: list[dict[str, object]] = []
    for _, group in trajectory_mechanisms.groupby("run_id", sort=True):
        indexed = group.set_index("outcome")
        if not {"crossed", "right_censored"}.issubset(indexed.index):
            continue
        row: dict[str, object] = {
            column: group.iloc[0][column] for column in metadata
        }
        row["crossed_particles"] = int(indexed.loc["crossed", "particle_count"])
        row["right_censored_particles"] = int(
            indexed.loc["right_censored", "particle_count"]
        )
        for metric in metrics:
            if metric not in indexed:
                continue
            crossed = float(indexed.loc["crossed", metric])
            censored = float(indexed.loc["right_censored", metric])
            row[f"{metric}_crossed"] = crossed
            row[f"{metric}_right_censored"] = censored
            row[f"{metric}_difference_crossed_minus_censored"] = crossed - censored
        row["interpretation_scope"] = (
            "within-run descriptive contrast; correlated particles and outcome-dependent observation durations"
        )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_landmark_mechanisms(
    complete: pd.DataFrame, analysis_root: Path
) -> pd.DataFrame:
    """Summarize paths 5 ms after first saved observation by later outcome."""
    core_metrics = [
        "landmark_net_axial_displacement_m",
        "landmark_axial_transport_efficiency_vs_unobstructed_stokes",
        "landmark_sampled_tortuosity",
        "landmark_sampled_backtracking_fraction",
        "landmark_sampled_transverse_to_axial_path",
        "landmark_mean_vx_m_s",
        "landmark_positive_vx_sample_fraction",
    ]
    proximity_metrics = [
        "landmark_sampled_bed_overlap_fraction",
        "landmark_sampled_bed_proximity_fraction",
        "landmark_minimum_sampled_bed_surface_clearance_m",
    ]
    rows: list[dict[str, object]] = []
    for record in complete.to_dict(orient="records"):
        passage = load_first_passage(analysis_root, str(record["run_id"]))
        passage = add_landmark_unobstructed_reference(
            passage,
            float(record["df_over_dp"]),
            float(record["gas_velocity_m_s"]),
        )
        metrics = core_metrics + [
            metric for metric in proximity_metrics if metric in passage.columns
        ]
        required = set(core_metrics) | {
            "landmark_eligible",
            "landmark_target_age_since_first_observation_s",
            "landmark_observed_age_since_first_observation_s",
            "crossed_outlet",
        }
        if not required.issubset(passage.columns):
            continue
        eligible = passage[event_array(passage["landmark_eligible"])].copy()
        crossed = event_array(passage["crossed_outlet"])
        eligible_mask = event_array(passage["landmark_eligible"])
        crossed_before_snapshot = crossed & ~eligible_mask
        insufficient_observation = ~crossed & ~eligible_mask
        run_audit = {
            "run_particle_count": len(passage),
            "run_landmark_eligible_count": int(np.sum(eligible_mask)),
            "run_crossed_before_landmark_snapshot_count": int(
                np.sum(crossed_before_snapshot)
            ),
            "run_insufficient_observation_for_landmark_count": int(
                np.sum(insufficient_observation)
            ),
        }
        if eligible.empty:
            rows.append(
                {
                    **record,
                    **run_audit,
                    "outcome": "no_landmark_risk_set",
                    "particle_count": 0,
                    "landmark_target_age_since_first_observation_s": 0.005,
                    "landmark_observed_age_min_s": float("nan"),
                    "landmark_observed_age_max_s": float("nan"),
                    "sampling_scope": (
                        "no particle remained upstream to a saved landmark frame"
                    ),
                }
            )
            continue
        eligible["outcome"] = np.where(
            event_array(eligible["crossed_outlet"]), "later_crossed", "right_censored"
        )
        for outcome, group in eligible.groupby("outcome", sort=True):
            row: dict[str, object] = {
                **record,
                **run_audit,
                "outcome": outcome,
                "particle_count": len(group),
                "landmark_target_age_since_first_observation_s": float(
                    pd.to_numeric(
                        group["landmark_target_age_since_first_observation_s"]
                    ).iloc[0]
                ),
                "landmark_observed_age_min_s": float(
                    pd.to_numeric(
                        group["landmark_observed_age_since_first_observation_s"]
                    ).min()
                ),
                "landmark_observed_age_max_s": float(
                    pd.to_numeric(
                        group["landmark_observed_age_since_first_observation_s"]
                    ).max()
                ),
            }
            for metric in metrics:
                values = (
                    pd.to_numeric(group[metric], errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna()
                )
                row[f"{metric}_n"] = len(values)
                row[f"{metric}_median"] = (
                    float(values.median()) if len(values) else float("nan")
                )
            row["sampling_scope"] = (
                "particles still upstream at first saved frame at or after 5 ms since first observation; "
                "piecewise-linear saved-frame paths"
            )
            rows.append(row)
    return pd.DataFrame(rows)


def cliffs_delta(first: np.ndarray, second: np.ndarray) -> float:
    """Return Cliff's delta for two finite samples without pairwise expansion.

    Ties contribute zero. This statistic is used only as a within-run
    descriptive effect size because particles in one DEM realization are
    correlated.
    """
    first_values = np.asarray(first, dtype=float)
    second_values = np.asarray(second, dtype=float)
    first_values = first_values[np.isfinite(first_values)]
    second_values = second_values[np.isfinite(second_values)]
    if first_values.size == 0 or second_values.size == 0:
        return float("nan")
    ordered_second = np.sort(second_values)
    lower = np.searchsorted(ordered_second, first_values, side="left")
    upper = np.searchsorted(ordered_second, first_values, side="right")
    greater_pairs = lower
    smaller_pairs = ordered_second.size - upper
    return float(
        np.sum(greater_pairs - smaller_pairs)
        / (first_values.size * ordered_second.size)
    )


def summarize_landmark_distribution_effect_sizes(
    complete: pd.DataFrame, analysis_root: Path
) -> pd.DataFrame:
    """Quantify common-age outcome separation with within-run Cliff's delta."""
    rows: list[dict[str, object]] = []
    for record in complete.to_dict(orient="records"):
        passage = load_first_passage(analysis_root, str(record["run_id"]))
        passage = add_landmark_unobstructed_reference(
            passage,
            float(record["df_over_dp"]),
            float(record["gas_velocity_m_s"]),
        )
        if not {"landmark_eligible", "crossed_outlet"}.issubset(passage.columns):
            continue
        eligible = passage[event_array(passage["landmark_eligible"])].copy()
        if eligible.empty:
            continue
        later_crossed = eligible[event_array(eligible["crossed_outlet"])]
        censored = eligible[~event_array(eligible["crossed_outlet"])]
        if later_crossed.empty or censored.empty:
            continue
        row: dict[str, object] = {
            key: record[key]
            for key in (
                "run_id",
                "df_over_dp",
                "gas_velocity_m_s",
                "bed_seed",
                "release_seed",
            )
            if key in record
        }
        row["later_crossed_particles"] = len(later_crossed)
        row["right_censored_particles"] = len(censored)
        for metric in LANDMARK_EFFECT_METRICS:
            if metric not in eligible.columns:
                continue
            crossed_values = pd.to_numeric(
                later_crossed[metric], errors="coerce"
            ).to_numpy(dtype=float)
            censored_values = pd.to_numeric(
                censored[metric], errors="coerce"
            ).to_numpy(dtype=float)
            row[f"{metric}_later_crossed_n"] = int(np.isfinite(crossed_values).sum())
            row[f"{metric}_right_censored_n"] = int(np.isfinite(censored_values).sum())
            row[f"{metric}_cliffs_delta_later_crossed_vs_censored"] = cliffs_delta(
                crossed_values, censored_values
            )
        row["inference_scope"] = (
            "within-run distributional effect size; correlated particles are not independent replicates"
        )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_landmark_geometry_coupling(
    complete: pd.DataFrame, analysis_root: Path
) -> pd.DataFrame:
    """Relate common-age transport efficiency to local geometric constraints.

    Spearman coefficients are evaluated separately within each DEM run. They
    describe monotonic particle-level association inside one realization and
    are not treated as independent experimental replicates or hypothesis tests.
    """
    rows: list[dict[str, object]] = []
    for record in complete.to_dict(orient="records"):
        passage = load_first_passage(analysis_root, str(record["run_id"]))
        passage = add_landmark_unobstructed_reference(
            passage,
            float(record["df_over_dp"]),
            float(record["gas_velocity_m_s"]),
        )
        required = {
            "landmark_eligible",
            "landmark_axial_transport_efficiency_vs_unobstructed_stokes",
            "landmark_minimum_sampled_bed_surface_clearance_m",
            "landmark_sampled_bed_proximity_fraction",
            "landmark_sampled_backtracking_fraction",
            "landmark_sampled_tortuosity",
        }
        if not required.issubset(passage.columns):
            continue
        eligible = passage[event_array(passage["landmark_eligible"])].copy()
        if eligible.empty:
            continue
        diameter_m = float(record["df_over_dp"]) * DP_M
        efficiency = pd.to_numeric(
            eligible[
                "landmark_axial_transport_efficiency_vs_unobstructed_stokes"
            ],
            errors="coerce",
        )
        descriptors = {
            "clearance_over_df": pd.to_numeric(
                eligible["landmark_minimum_sampled_bed_surface_clearance_m"],
                errors="coerce",
            )
            / diameter_m,
            "bed_proximity_fraction": pd.to_numeric(
                eligible["landmark_sampled_bed_proximity_fraction"],
                errors="coerce",
            ),
            "backtracking_fraction": pd.to_numeric(
                eligible["landmark_sampled_backtracking_fraction"],
                errors="coerce",
            ),
            "tortuosity": pd.to_numeric(
                eligible["landmark_sampled_tortuosity"], errors="coerce"
            ),
        }
        row: dict[str, object] = {
            key: record[key]
            for key in (
                "run_id",
                "df_over_dp",
                "gas_velocity_m_s",
                "bed_seed",
                "release_seed",
            )
            if key in record
        }
        row["landmark_eligible_particles"] = len(eligible)
        row["finite_efficiency_particles"] = int(np.isfinite(efficiency).sum())
        for descriptor_name, descriptor in descriptors.items():
            result = finite_spearman(efficiency, descriptor)
            prefix = f"efficiency_vs_{descriptor_name}"
            row[f"{prefix}_n"] = int(result["n"])
            row[f"{prefix}_spearman_rho"] = float(result["rho"])
        row["interpretation_scope"] = (
            "within-run descriptive rank association at common observed age; "
            "particles in one DEM realization are correlated"
        )
        rows.append(row)
    return pd.DataFrame(rows)


def build_landmark_outcome_contrasts(summary: pd.DataFrame) -> pd.DataFrame:
    """Compare common-age early paths for later-crossed and censored groups."""
    metrics = [
        "landmark_net_axial_displacement_m_median",
        "landmark_axial_transport_efficiency_vs_unobstructed_stokes_median",
        "landmark_sampled_tortuosity_median",
        "landmark_sampled_backtracking_fraction_median",
        "landmark_sampled_transverse_to_axial_path_median",
        "landmark_mean_vx_m_s_median",
        "landmark_positive_vx_sample_fraction_median",
        "landmark_sampled_bed_overlap_fraction_median",
        "landmark_sampled_bed_proximity_fraction_median",
        "landmark_minimum_sampled_bed_surface_clearance_m_median",
    ]
    if summary.empty or not {"run_id", "outcome"}.issubset(summary.columns):
        return pd.DataFrame()
    metadata = [
        column
        for column in (
            "run_id",
            "df_over_dp",
            "gas_velocity_m_s",
            "bed_seed",
            "release_seed",
        )
        if column in summary
    ]
    rows: list[dict[str, object]] = []
    for _, group in summary.groupby("run_id", sort=True):
        indexed = group.set_index("outcome")
        if not {"later_crossed", "right_censored"}.issubset(indexed.index):
            continue
        row = {column: group.iloc[0][column] for column in metadata}
        row["later_crossed_particles"] = int(
            indexed.loc["later_crossed", "particle_count"]
        )
        row["right_censored_particles"] = int(
            indexed.loc["right_censored", "particle_count"]
        )
        for metric in metrics:
            if metric not in indexed:
                continue
            crossed = float(indexed.loc["later_crossed", metric])
            censored = float(indexed.loc["right_censored", metric])
            row[f"{metric}_later_crossed"] = crossed
            row[f"{metric}_right_censored"] = censored
            row[f"{metric}_difference_later_crossed_minus_censored"] = crossed - censored
        row["inference_scope"] = (
            "within-run common-age effect size; correlated particles are not independent tests"
        )
        rows.append(row)
    return pd.DataFrame(rows)


def build_leading_tail_separation(
    baseline: pd.DataFrame, outlet_m: float = 0.045
) -> pd.DataFrame:
    """Quantify separation between the leading axial tail and particle bulk."""
    output = baseline.copy()
    output["x99_minus_mean_m"] = output["x99_m"] - output["mean_x_m"]
    output["x99_minus_mean_over_bed_length"] = output["x99_minus_mean_m"] / outlet_m
    output["x99_remaining_to_outlet_m"] = outlet_m - output["x99_m"]
    output["mean_remaining_to_outlet_m"] = outlet_m - output["mean_x_m"]
    output["all_particle_x99_minus_uncrossed_mean_m"] = (
        output["x99_m"] - output["mean_x_not_yet_crossed_m"]
    )
    output["uncrossed_x99_minus_uncrossed_mean_m"] = (
        output["x99_not_yet_crossed_m"] - output["mean_x_not_yet_crossed_m"]
    )
    output["uncrossed_x99_remaining_to_outlet_m"] = (
        outlet_m - output["x99_not_yet_crossed_m"]
    )
    output["interpretation_scope"] = (
        "case-level leading-tail descriptor; not an independent-particle uncertainty estimate"
    )
    return output


def horizon_bounded_wall_diagnostics(
    passage: pd.DataFrame,
    state: pd.Series,
    horizon_time_s: float,
    fallback_record: dict[str, object],
) -> dict[str, object]:
    """Recompute crossing-wall metrics using only passages by one saved horizon."""

    required = {
        "crossed_outlet",
        "first_crossing_time_s",
        "first_crossing_position_resolved",
        "top_wall_proximity_before_crossing_or_censoring",
        "first_crossing_in_top_wall_band",
        "first_crossing_within_0p5dp_of_any_wall",
        "first_crossing_within_1dp_of_any_wall",
    }
    missing = required.difference(passage.columns)
    if missing:
        raise ValueError(
            f"Horizon-bounded wall diagnostic lacks columns: {sorted(missing)}"
        )
    crossed = passage["crossed_outlet"].map(strict_boolean)
    crossing_time = pd.to_numeric(
        passage["first_crossing_time_s"], errors="coerce"
    )
    reached = crossed & np.isfinite(crossing_time) & (
        crossing_time <= horizon_time_s + 1.0e-12
    )
    resolved = reached & passage["first_crossing_position_resolved"].map(
        strict_boolean
    )
    unresolved = reached & ~passage[
        "first_crossing_position_resolved"
    ].astype(bool)
    within_half = resolved & passage[
        "first_crossing_within_0p5dp_of_any_wall"
    ].map(strict_boolean)
    within_one = resolved & passage[
        "first_crossing_within_1dp_of_any_wall"
    ].map(strict_boolean)
    if bool((within_half & ~within_one).any()):
        raise ValueError("The horizon 0.5dp wall band is not nested in 1dp")
    top_prior = reached & passage[
        "top_wall_proximity_before_crossing_or_censoring"
    ].map(strict_boolean)
    top_band = resolved & passage["first_crossing_in_top_wall_band"].map(
        strict_boolean
    )
    reached_count = int(reached.sum())
    resolved_count = int(resolved.sum())
    unresolved_count = int(unresolved.sum())
    within_half_count = int(within_half.sum())
    within_one_count = int(within_one.sum())
    core_count = resolved_count - within_one_count
    state_outlet_count = int(state["outlet_count_cumulative"])
    if reached_count != state_outlet_count:
        raise ValueError(
            "Horizon-bounded first-passage count does not match the saved BTC "
            f"state: {reached_count}/{state_outlet_count}"
        )
    inserted = int(state["inserted_count"])
    top_population_count = int(state["top_wall_proximity_count_cumulative"])
    minimum_column_present = "minimum_top_wall_clearance_m" in state.index
    minimum_clearance = (
        float(state["minimum_top_wall_clearance_m"])
        if minimum_column_present
        else float(
            fallback_record.get(
                "minimum_sampled_top_wall_clearance_m", float("nan")
            )
        )
    )
    return {
        "wall_metrics_horizon_bounded": bool(minimum_column_present),
        "minimum_sampled_top_wall_clearance_m": minimum_clearance,
        "top_wall_proximity_unique_count": top_population_count,
        "top_wall_proximity_fraction_of_observed": (
            float("nan")
            if inserted == 0
            else top_population_count / inserted
        ),
        "outlet_crossings_with_top_wall_proximity": int(top_prior.sum()),
        "outlet_crossing_top_wall_proximity_fraction": (
            float("nan")
            if reached_count == 0
            else int(top_prior.sum()) / reached_count
        ),
        "outlet_crossings_with_resolved_position": resolved_count,
        "outlet_crossings_position_unresolved": unresolved_count,
        "outlet_crossings_in_top_wall_band": int(top_band.sum()),
        "outlet_crossing_top_wall_band_fraction_of_resolved": (
            float("nan")
            if resolved_count == 0
            else int(top_band.sum()) / resolved_count
        ),
        "outlet_crossings_with_bed_scale_wall_classification": resolved_count,
        "outlet_crossings_within_0p5dp_of_any_confining_wall": (
            within_half_count
        ),
        "outlet_crossings_within_1dp_of_any_confining_wall": within_one_count,
        "outlet_crossings_core_beyond_1dp_from_any_wall": core_count,
        "outlet_crossing_within_0p5dp_wall_fraction_of_classified": (
            float("nan")
            if resolved_count == 0
            else within_half_count / resolved_count
        ),
        "outlet_crossing_within_1dp_wall_fraction_of_classified": (
            float("nan")
            if resolved_count == 0
            else within_one_count / resolved_count
        ),
        "btc_core_beyond_1dp_from_any_wall_resolved_lower_bound": (
            core_count / TOTAL_INJECTED
        ),
    }


def extract_snapshots(complete: pd.DataFrame, analysis_root: Path) -> pd.DataFrame:
    """Extract common 0.04, 0.08, and 0.12 s states where available."""
    rows: list[dict[str, object]] = []
    for record in complete.to_dict(orient="records"):
        time_series = load_timeseries(analysis_root, str(record["run_id"]))
        passage = load_first_passage(analysis_root, str(record["run_id"]))
        for time_s in (0.04, 0.08, 0.12):
            if float(record["observation_time_s"]) + 1.0e-12 < time_s:
                continue
            state, upper_state = snapshot_bracket(time_series, time_s)
            lower_time = float(state["time_s"])
            upper_time = float(upper_state["time_s"])
            wall_diagnostic = horizon_bounded_wall_diagnostics(
                passage,
                state,
                lower_time,
                record,
            )
            rows.append(
                {
                    **record,
                    **wall_diagnostic,
                    "window_s": time_s,
                    "sample_time_s": lower_time,
                    "sample_time_lower_s": lower_time,
                    "sample_time_upper_s": upper_time,
                    "sample_lag_before_s": max(0.0, time_s - lower_time),
                    "sample_lag_after_s": max(0.0, upper_time - time_s),
                    "sample_bracket_width_s": max(0.0, upper_time - lower_time),
                    "outlet_count": int(state["outlet_count_cumulative"]),
                    "outlet_count_upper": int(
                        upper_state["outlet_count_cumulative"]
                    ),
                    "btc": float(state["btc_total"]),
                    "btc_upper": float(upper_state["btc_total"]),
                    "btc_sampling_interval_width": float(
                        upper_state["btc_total"] - state["btc_total"]
                    ),
                    "retention": float(state["retention_of_inserted"]),
                    "mean_x_m": float(state["mean_x_m"]),
                    "x99_m": float(state["x99_m"]),
                    "not_yet_crossed_count": int(state["not_yet_crossed_count"]),
                    "mean_x_not_yet_crossed_m": float(
                        state["mean_x_not_yet_crossed_m"]
                    ),
                    "x99_not_yet_crossed_m": float(state["x99_not_yet_crossed_m"]),
                }
            )
    added_columns = [
        "wall_metrics_horizon_bounded",
        "window_s",
        "sample_time_s",
        "sample_time_lower_s",
        "sample_time_upper_s",
        "sample_lag_before_s",
        "sample_lag_after_s",
        "sample_bracket_width_s",
        "outlet_count",
        "outlet_count_upper",
        "btc",
        "btc_upper",
        "btc_sampling_interval_width",
        "retention",
        "mean_x_m",
        "x99_m",
        "not_yet_crossed_count",
        "mean_x_not_yet_crossed_m",
        "x99_not_yet_crossed_m",
    ]
    columns = list(complete.columns) + [column for column in added_columns if column not in complete.columns]
    if not rows:
        output = complete.iloc[0:0].copy()
        for column in added_columns:
            if column not in output:
                output[column] = pd.Series(dtype=float)
        return output[columns]
    return pd.DataFrame(rows, columns=columns)


def summarize_replicates(frame: pd.DataFrame, group_columns: Sequence[str]) -> pd.DataFrame:
    """Summarize outlet response and internal fronts across small replicate sets."""

    summary = (
        frame.groupby(list(group_columns), dropna=False)["btc"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
        .rename(columns={"count": "n", "mean": "btc_mean", "std": "btc_sd", "min": "btc_min", "max": "btc_max"})
    )
    front_metrics = (
        "mean_x_not_yet_crossed_m",
        "x99_not_yet_crossed_m",
    )
    missing = set(front_metrics).difference(frame.columns)
    if missing:
        raise ValueError(
            f"Replicate summary lacks internal-front columns: {sorted(missing)}"
        )
    for metric in front_metrics:
        front = (
            frame.groupby(list(group_columns), dropna=False)[metric]
            .agg(["mean", "std", "min", "max"])
            .reset_index()
            .rename(
                columns={
                    "mean": f"{metric}_mean",
                    "std": f"{metric}_sd",
                    "min": f"{metric}_min",
                    "max": f"{metric}_max",
                }
            )
        )
        summary = summary.merge(
            front, on=list(group_columns), how="left", validate="one_to_one"
        )
    return summary


def has_group_label(frame: pd.DataFrame, label: str) -> pd.Series:
    """Return exact membership in a semicolon-delimited evidence-group field."""
    if "groups" not in frame:
        raise ValueError("Sensitivity selection requires a groups column.")
    return frame["groups"].fillna("").astype(str).str.split(";").apply(
        lambda values: label in {value.strip() for value in values if value.strip()}
    )


def select_sensitivity_cases(
    snapshots: pd.DataFrame,
    complete: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Select release, packing, window and criterion cases without confounding.

    Observation-window repeats are restricted to the common b401 bed because
    b501/b601 rows quantify packing sensitivity. Release repeats are likewise
    selected by their declared evidence-group label rather than only by
    coincident parameter values.
    """
    transition = snapshots[
        np.isclose(snapshots["df_over_dp"], 0.0225)
        & np.isclose(snapshots["gas_velocity_m_s"], 2.0)
    ].copy()
    release = transition[
        (transition["bed_seed"] == 401)
        & has_group_label(transition, "release_seed")
        & np.isclose(transition["window_s"], 0.04)
    ].copy()
    packing = snapshots[
        has_group_label(snapshots, "packing_seed")
        & (snapshots["release_seed"] == 401)
        & np.isclose(snapshots["window_s"], 0.04)
    ].copy()
    window = transition[
        (transition["bed_seed"] == 401)
        & has_group_label(transition, "observation_window")
        & transition["release_seed"].isin([401, 501, 601])
    ].copy()
    criterion_mask = (
        np.isclose(complete["df_over_dp"], 0.0225)
        & np.isclose(complete["gas_velocity_m_s"], 2.0)
        & (complete["bed_seed"] == 401)
        & complete["release_seed"].isin([401, 501, 601])
        & has_group_label(complete, "criterion_sensitivity")
    )
    criterion_columns = [
        "run_id",
        "release_seed",
        "first_btc_0p005_s",
        "first_btc_0p01_s",
        "first_btc_0p02_s",
        "first_btc_0p005_interval_lower_s",
        "first_btc_0p005_interval_upper_s",
        "first_btc_0p005_interval_width_s",
        "first_btc_0p01_interval_lower_s",
        "first_btc_0p01_interval_upper_s",
        "first_btc_0p01_interval_width_s",
        "first_btc_0p02_interval_lower_s",
        "first_btc_0p02_interval_upper_s",
        "first_btc_0p02_interval_width_s",
        "observation_time_s",
        "inserted_count_final",
        "outlet_count_final",
        "btc_final",
    ]
    missing_criterion_columns = set(criterion_columns).difference(complete.columns)
    if missing_criterion_columns:
        raise ValueError(
            "Criterion sensitivity lacks required finite-window evidence: "
            f"{sorted(missing_criterion_columns)}"
        )
    criteria = complete.loc[criterion_mask, criterion_columns].copy()
    return release, packing, window, criteria


def summarize_operational_reporting_levels(
    criteria: pd.DataFrame,
    total_injected: int = TOTAL_INJECTED,
    observation_window_s: float = 0.12,
) -> pd.DataFrame:
    """Summarize count-based BTC reporting levels across release realizations.

    These levels are secondary reporting markers for a finite observation
    window. They are not estimates of a material constant or a universal
    breakthrough point.
    """
    if total_injected <= 0:
        raise ValueError("total_injected must be positive")
    if not np.isfinite(observation_window_s) or observation_window_s <= 0.0:
        raise ValueError("observation_window_s must be finite and positive")
    context_columns = {
        "observation_time_s",
        "inserted_count_final",
        "outlet_count_final",
        "btc_final",
    }
    missing_context = context_columns.difference(criteria.columns)
    if missing_context:
        raise ValueError(
            "Criterion table lacks common-window count evidence: "
            f"{sorted(missing_context)}"
        )
    context = criteria[list(context_columns)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(context.to_numpy(dtype=float)).all():
        raise ValueError("Criterion table contains non-finite common-window counts")
    if not np.isclose(
        context["observation_time_s"], observation_window_s, atol=1.0e-12, rtol=0.0
    ).all():
        raise ValueError(
            f"Criterion sensitivity must use the common {observation_window_s:g} s window"
        )
    if not context["inserted_count_final"].eq(total_injected).all():
        raise ValueError(
            f"Criterion sensitivity requires all {total_injected} supplied particles"
        )
    outlet_counts = context["outlet_count_final"]
    if (
        not np.isclose(outlet_counts, np.round(outlet_counts), atol=0.0, rtol=0.0).all()
        or (outlet_counts < 0).any()
        or (outlet_counts > total_injected).any()
    ):
        raise ValueError("Criterion outlet counts are invalid")
    if not np.isclose(
        context["btc_final"], outlet_counts / total_injected, atol=1.0e-12, rtol=0.0
    ).all():
        raise ValueError("Criterion final BTC does not close to unique outlet counts")
    missing = [
        column
        for _, column in OPERATIONAL_BTC_LEVELS
        if column not in criteria.columns
    ]
    if missing:
        raise ValueError(
            "Criterion table is missing first-passage columns: "
            + ", ".join(missing)
        )
    numeric_times = pd.DataFrame(
        {
            column: pd.to_numeric(criteria[column], errors="coerce")
            for _, column in OPERATIONAL_BTC_LEVELS
        }
    )
    ordered_columns = [column for _, column in OPERATIONAL_BTC_LEVELS]
    for lower_column, upper_column in zip(ordered_columns, ordered_columns[1:]):
        lower = numeric_times[lower_column]
        upper = numeric_times[upper_column]
        if bool((upper.notna() & lower.isna()).any()):
            raise ValueError(
                f"BTC reporting levels are not nested: {upper_column} is reached "
                f"without {lower_column}"
            )
        both = lower.notna() & upper.notna()
        if bool((upper[both] < lower[both] - 1.0e-12).any()):
            raise ValueError(
                f"BTC first-passage times are not monotone: {upper_column} occurs "
                f"before {lower_column}"
            )
    for level, column in OPERATIONAL_BTC_LEVELS:
        lower_column = f"{column[:-2]}_interval_lower_s"
        upper_column = f"{column[:-2]}_interval_upper_s"
        width_column = f"{column[:-2]}_interval_width_s"
        interval_columns = {lower_column, upper_column, width_column}
        missing_intervals = interval_columns.difference(criteria.columns)
        if missing_intervals:
            raise ValueError(
                "Criterion table lacks saved-frame interval columns: "
                f"{sorted(missing_intervals)}"
            )
        time = pd.to_numeric(criteria[column], errors="coerce")
        lower = pd.to_numeric(criteria[lower_column], errors="coerce")
        upper = pd.to_numeric(criteria[upper_column], errors="coerce")
        width = pd.to_numeric(criteria[width_column], errors="coerce")
        reached = time.notna()
        complete_interval = lower.notna() & upper.notna() & width.notna()
        if not complete_interval.eq(reached).all():
            raise ValueError(
                f"{column} attainment and saved-frame interval availability differ"
            )
        if reached.any() and not (
            np.isclose(time[reached], upper[reached], atol=1.0e-12, rtol=0.0).all()
            and (lower[reached] >= 0.0).all()
            and (lower[reached] < upper[reached]).all()
            and (upper[reached] <= observation_window_s + 1.0e-12).all()
            and np.isclose(
                width[reached],
                upper[reached] - lower[reached],
                atol=1.0e-12,
                rtol=0.0,
            ).all()
        ):
            raise ValueError(f"{column} has an invalid saved-frame attainment interval")
        required_crossings = int(math.ceil(level * total_injected - 1.0e-12))
        if not (
            (outlet_counts[reached] >= required_crossings).all()
            and (outlet_counts[~reached] < required_crossings).all()
        ):
            raise ValueError(
                f"{column} attainment does not match the final unique outlet count"
            )
    rows: list[dict[str, object]] = []
    for level, column in OPERATIONAL_BTC_LEVELS:
        times = numeric_times[column]
        reached = times.dropna()
        interval_width_column = f"{column[:-2]}_interval_width_s"
        interval_widths = (
            pd.to_numeric(criteria[interval_width_column], errors="coerce")
            if interval_width_column in criteria.columns
            else pd.Series(np.nan, index=criteria.index, dtype=float)
        )
        reached_interval_widths = interval_widths[times.notna()].dropna()
        reached_count = int(times.notna().sum())
        realization_count = int(len(criteria))
        if realization_count:
            wilson_low, wilson_high = wilson_interval(
                np.asarray([reached_count], dtype=float), realization_count
            )
            reached_fraction = reached_count / realization_count
            reached_fraction_low = float(wilson_low[0])
            reached_fraction_high = float(wilson_high[0])
        else:
            reached_fraction = float("nan")
            reached_fraction_low = float("nan")
            reached_fraction_high = float("nan")
        rows.append(
            {
                "btc_reporting_level": level,
                "btc_reporting_level_percent": 100.0 * level,
                "minimum_unique_outlet_crossings": int(
                    math.ceil(level * total_injected - 1.0e-12)
                ),
                "injected_particles_per_realization": total_injected,
                "observation_window_s": observation_window_s,
                "all_insertions_complete": True,
                "final_btc_unique_count_closure": True,
                "release_realizations": realization_count,
                "realizations_reaching_level": reached_count,
                "realizations_not_reaching_level": int(times.isna().sum()),
                "realizations_reaching_fraction": reached_fraction,
                "realizations_reaching_fraction_wilson_low": reached_fraction_low,
                "realizations_reaching_fraction_wilson_high": reached_fraction_high,
                "reporting_level_nesting_passed": True,
                "first_reached_time_min_s": (
                    float(reached.min()) if len(reached) else float("nan")
                ),
                "first_reached_time_median_s": (
                    float(reached.median()) if len(reached) else float("nan")
                ),
                "first_reached_time_max_s": (
                    float(reached.max()) if len(reached) else float("nan")
                ),
                "first_reached_time_interval_width_median_s": (
                    float(reached_interval_widths.median())
                    if len(reached_interval_widths)
                    else float("nan")
                ),
                "first_reached_time_interval_width_max_s": (
                    float(reached_interval_widths.max())
                    if len(reached_interval_widths)
                    else float("nan")
                ),
                "first_reached_time_interval_censoring_complete": bool(
                    reached_count == len(reached_interval_widths)
                ),
                "interpretation": (
                    "finite-window count-based reporting level; not a universal "
                    "critical point or material constant"
                ),
            }
        )
    return pd.DataFrame(rows)


def validate_sensitivity_design(
    release: pd.DataFrame,
    packing: pd.DataFrame,
    window: pd.DataFrame,
    criteria: pd.DataFrame,
) -> None:
    """Require the exact predeclared, non-confounded sensitivity design."""
    release_keys = release[["bed_seed", "release_seed", "window_s"]].drop_duplicates()
    if (
        len(release) != 5
        or len(release_keys) != 5
        or set(release["bed_seed"]) != {401}
        or set(release["release_seed"]) != {401, 501, 601, 701, 801}
        or not np.isclose(release["window_s"], 0.04).all()
    ):
        raise ValueError("Release sensitivity does not match the predeclared five-seed design.")
    packing_keys = packing[["df_over_dp", "bed_seed", "release_seed", "window_s"]].drop_duplicates()
    if (
        len(packing) != 9
        or len(packing_keys) != 9
        or set(packing["df_over_dp"]) != {0.0200, 0.0225, 0.0250}
        or set(packing["bed_seed"]) != {401, 501, 601}
        or set(packing["release_seed"]) != {401}
        or not np.isclose(packing["window_s"], 0.04).all()
    ):
        raise ValueError("Packing sensitivity does not match the predeclared 3 x 3 design.")
    window_keys = window[["release_seed", "window_s"]].drop_duplicates()
    if (
        len(window) != 9
        or len(window_keys) != 9
        or set(window["bed_seed"]) != {401}
        or set(window["release_seed"]) != {401, 501, 601}
        or set(window["window_s"]) != {0.04, 0.08, 0.12}
    ):
        raise ValueError("Window sensitivity does not match the predeclared 3 x 3 design.")
    if len(criteria) != 3 or set(criteria["release_seed"]) != {401, 501, 601}:
        raise ValueError("Criterion sensitivity does not match the predeclared three-seed design.")
    required_criterion_columns = {
        "observation_time_s",
        "inserted_count_final",
        "outlet_count_final",
        "btc_final",
    }
    missing_criterion_columns = required_criterion_columns.difference(criteria.columns)
    if missing_criterion_columns:
        raise ValueError(
            "Criterion sensitivity lacks common-window count evidence: "
            f"{sorted(missing_criterion_columns)}"
        )
    if not np.isclose(
        pd.to_numeric(criteria["observation_time_s"], errors="coerce"),
        0.12,
        atol=1.0e-12,
        rtol=0.0,
    ).all():
        raise ValueError("Criterion sensitivity must use three matched 0.12 s trajectories.")
    if not pd.to_numeric(
        criteria["inserted_count_final"], errors="coerce"
    ).eq(TOTAL_INJECTED).all():
        raise ValueError("Criterion sensitivity must complete all 3,000 insertions.")


def stochastic_source_comparison(
    release_cases: pd.DataFrame,
    packing_cases: pd.DataFrame,
) -> pd.DataFrame:
    """Compare small-sample BTC spread from release and packing realizations."""
    rows: list[dict[str, object]] = []
    for source, frame in (
        ("release_realization", release_cases),
        ("packing_realization", packing_cases),
    ):
        values = pd.to_numeric(frame["btc"], errors="coerce").dropna().to_numpy(dtype=float)
        if len(values) < 2:
            raise ValueError(f"{source} requires at least two finite BTC values")
        mean = float(np.mean(values))
        rows.append(
            {
                "stochastic_source": source,
                "n": len(values),
                "btc_mean": mean,
                "btc_sd": float(np.std(values, ddof=1)),
                "btc_min": float(np.min(values)),
                "btc_max": float(np.max(values)),
                "btc_range": float(np.ptp(values)),
                "btc_mean_absolute_deviation": float(np.mean(np.abs(values - mean))),
                "interpretation_scope": (
                    "small-sample descriptive spread at df/dp=0.0225, ug=2 m/s, 0.04 s; not a population variance decomposition"
                ),
            }
        )
    return pd.DataFrame(rows)


def controlled_effect_scale_audit(
    baseline: pd.DataFrame,
    release_summary: pd.DataFrame,
    packing_summary: pd.DataFrame,
) -> dict[str, object]:
    """Compare controlled BTC spans with small-sample realization spans.

    The calculation is descriptive rather than a variance decomposition. The
    controlled spans use the complete 5 x 5 baseline matrix, whereas release
    and packing spans use the predeclared central transition condition.
    """
    required = {"df_over_dp", "gas_velocity_m_s", "btc_at_0p04"}
    missing = required.difference(baseline.columns)
    if missing:
        raise ValueError(f"Baseline lacks effect-scale columns: {sorted(missing)}")
    if len(baseline) != 25:
        raise ValueError("Effect-scale audit requires the complete 25-case baseline")

    velocity_spans = (
        baseline.groupby("df_over_dp", sort=True)["btc_at_0p04"]
        .agg(lambda values: float(np.max(values) - np.min(values)))
        .to_numpy(dtype=float)
    )
    size_spans = (
        baseline.groupby("gas_velocity_m_s", sort=True)["btc_at_0p04"]
        .agg(lambda values: float(np.max(values) - np.min(values)))
        .to_numpy(dtype=float)
    )
    if len(velocity_spans) != 5 or len(size_spans) != 5:
        raise ValueError("Effect-scale audit requires five size and five velocity levels")

    if len(release_summary) != 1:
        raise ValueError("Effect-scale audit requires one five-release summary")
    central_packing = packing_summary[
        np.isclose(pd.to_numeric(packing_summary["df_over_dp"]), 0.0225)
    ]
    if len(central_packing) != 1:
        raise ValueError("Effect-scale audit requires one central packing summary")

    release = release_summary.iloc[0]
    packing = central_packing.iloc[0]
    if int(release["n"]) != 5 or int(packing["n"]) != 3:
        raise ValueError("Effect-scale realization counts do not match the predeclared design")
    release_range = float(release["btc_max"] - release["btc_min"])
    packing_range = float(packing["btc_max"] - packing["btc_min"])
    values = np.concatenate([velocity_spans, size_spans, [release_range, packing_range]])
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("Effect-scale audit produced invalid BTC spans")

    matrix = baseline.pivot(
        index="df_over_dp", columns="gas_velocity_m_s", values="btc_at_0p04"
    ).sort_index().sort_index(axis=1)
    if matrix.shape != (5, 5) or matrix.isna().any().any():
        raise ValueError("Effect-scale decomposition requires a complete 5 x 5 matrix")
    response = matrix.to_numpy(dtype=float)
    grand_mean = float(np.mean(response))
    size_effect = np.mean(response, axis=1) - grand_mean
    velocity_effect = np.mean(response, axis=0) - grand_mean
    additive_fit = grand_mean + size_effect[:, None] + velocity_effect[None, :]
    nonadditive = response - additive_fit
    ss_total = float(np.sum((response - grand_mean) ** 2))
    ss_size = float(response.shape[1] * np.sum(size_effect**2))
    ss_velocity = float(response.shape[0] * np.sum(velocity_effect**2))
    ss_nonadditive = float(np.sum(nonadditive**2))
    if ss_total <= 0.0:
        raise ValueError("Effect-scale decomposition requires a varying BTC response")
    if not np.isclose(
        ss_total, ss_size + ss_velocity + ss_nonadditive, rtol=1.0e-10, atol=1.0e-14
    ):
        raise RuntimeError("Two-factor BTC sums of squares do not close")

    return {
        "velocity_span_across_five_levels_by_size": velocity_spans.tolist(),
        "size_span_across_five_levels_by_velocity": size_spans.tolist(),
        "median_velocity_span": float(np.median(velocity_spans)),
        "median_size_span": float(np.median(size_spans)),
        "release_realization_range": release_range,
        "release_realizations": int(release["n"]),
        "packing_realization_range": packing_range,
        "packing_realizations": int(packing["n"]),
        "two_factor_descriptive_decomposition": {
            "size_main_effect_fraction": ss_size / ss_total,
            "velocity_main_effect_fraction": ss_velocity / ss_total,
            "nonadditive_remainder_fraction": ss_nonadditive / ss_total,
            "maximum_absolute_nonadditive_btc": float(np.max(np.abs(nonadditive))),
            "sum_of_squares_closure_error": float(
                abs(ss_total - ss_size - ss_velocity - ss_nonadditive)
            ),
            "scope": (
                "exact descriptive decomposition of the complete 5 x 5 case grid; "
                "the nonadditive remainder is not an inferential interaction test "
                "or a population variance component because each cell has one realization"
            ),
        },
        "condition": "df/dp=0.0225, ug=2 m/s, t=0.04 s for realization ranges",
        "scope": (
            "descriptive effect-scale comparison; not a population variance "
            "decomposition, hypothesis test, or uncertainty propagation"
        ),
    }


def partial_effect_scale_status(
    baseline: pd.DataFrame,
    release_summary: pd.DataFrame,
    packing_summary: pd.DataFrame,
) -> dict[str, object]:
    """Record why a partial synthesis cannot release the effect-scale result."""
    release_realizations = 0
    if len(release_summary) == 1 and "n" in release_summary.columns:
        release_realizations = int(release_summary.iloc[0]["n"])

    packing_realizations = 0
    if {"df_over_dp", "n"}.issubset(packing_summary.columns):
        central_packing = packing_summary[
            np.isclose(pd.to_numeric(packing_summary["df_over_dp"]), 0.0225)
        ]
        if len(central_packing) == 1:
            packing_realizations = int(central_packing.iloc[0]["n"])

    return {
        "schema_version": 1,
        "status": "partial_insufficient_for_effect_scale_claim",
        "manuscript_claims_allowed": False,
        "baseline_case_count": int(len(baseline)),
        "required_baseline_case_count": 25,
        "release_realizations": release_realizations,
        "required_release_realizations": 5,
        "packing_realizations": packing_realizations,
        "required_packing_realizations": 3,
        "scope": (
            "The complete 5 x 5 baseline may be used for precompletion model "
            "comparison, but the controlled-versus-realization effect-scale "
            "claim requires all predeclared release and packing realizations."
        ),
    }


def monotonicity_audit(baseline: pd.DataFrame) -> dict[str, object]:
    """Audit expected size and velocity ordering without hiding exceptions."""
    velocity_violations: list[dict[str, float]] = []
    size_violations: list[dict[str, float]] = []
    for ratio, group in baseline.groupby("df_over_dp"):
        ordered = group.sort_values("gas_velocity_m_s")
        values = ordered["btc_at_0p04"].to_numpy(dtype=float)
        coordinates = ordered["gas_velocity_m_s"].to_numpy(dtype=float)
        for index in np.flatnonzero(np.diff(values) < -1.0e-15):
            velocity_violations.append(
                {
                    "df_over_dp": float(ratio),
                    "u_g_low_m_s": float(coordinates[index]),
                    "u_g_high_m_s": float(coordinates[index + 1]),
                    "btc_low": float(values[index]),
                    "btc_high": float(values[index + 1]),
                }
            )
    for velocity, group in baseline.groupby("gas_velocity_m_s"):
        ordered = group.sort_values("df_over_dp")
        values = ordered["btc_at_0p04"].to_numpy(dtype=float)
        coordinates = ordered["df_over_dp"].to_numpy(dtype=float)
        for index in np.flatnonzero(np.diff(values) > 1.0e-15):
            size_violations.append(
                {
                    "gas_velocity_m_s": float(velocity),
                    "df_over_dp_low": float(coordinates[index]),
                    "df_over_dp_high": float(coordinates[index + 1]),
                    "btc_low": float(values[index]),
                    "btc_high": float(values[index + 1]),
                }
            )
    return {
        "velocity_sequences": int(baseline["df_over_dp"].nunique()),
        "velocity_monotonic_sequences": int(baseline["df_over_dp"].nunique()) - len({item["df_over_dp"] for item in velocity_violations}),
        "velocity_violations": velocity_violations,
        "size_sequences": int(baseline["gas_velocity_m_s"].nunique()),
        "size_monotonic_sequences": int(baseline["gas_velocity_m_s"].nunique()) - len({item["gas_velocity_m_s"] for item in size_violations}),
        "size_violations": size_violations,
    }


def finite_spearman(x_values: pd.Series, y_values: pd.Series) -> dict[str, float | int]:
    """Return a finite-pair Spearman statistic with explicit sample size."""
    pair = pd.DataFrame({"x": x_values, "y": y_values}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < 3 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
        return {"n": len(pair), "rho": float("nan"), "p_value_descriptive": float("nan")}
    result = spearmanr(pair["x"].to_numpy(dtype=float), pair["y"].to_numpy(dtype=float))
    return {"n": len(pair), "rho": float(result.statistic), "p_value_descriptive": float(result.pvalue)}


def build_audited_claims(
    baseline: pd.DataFrame,
    models: list[dict[str, object]],
    first_passage_summary: pd.DataFrame,
    trajectory_mechanisms: pd.DataFrame,
    outcome_contrasts: pd.DataFrame,
    release_summary: pd.DataFrame | None = None,
    packing_summary: pd.DataFrame | None = None,
    window_summary: pd.DataFrame | None = None,
    criteria: pd.DataFrame | None = None,
    landmark_summary: pd.DataFrame | None = None,
    landmark_contrasts: pd.DataFrame | None = None,
    landmark_effect_sizes: pd.DataFrame | None = None,
    landmark_geometry_coupling: pd.DataFrame | None = None,
    near_equal_fdw_pairs: pd.DataFrame | None = None,
) -> dict[str, object]:
    """Build traceable quantitative claims from case-level audited outputs."""
    release_summary = pd.DataFrame() if release_summary is None else release_summary
    packing_summary = pd.DataFrame() if packing_summary is None else packing_summary
    window_summary = pd.DataFrame() if window_summary is None else window_summary
    landmark_summary = pd.DataFrame() if landmark_summary is None else landmark_summary
    landmark_contrasts = pd.DataFrame() if landmark_contrasts is None else landmark_contrasts
    landmark_effect_sizes = (
        pd.DataFrame() if landmark_effect_sizes is None else landmark_effect_sizes
    )
    landmark_geometry_coupling = (
        pd.DataFrame()
        if landmark_geometry_coupling is None
        else landmark_geometry_coupling
    )
    near_equal_fdw_pairs = (
        pd.DataFrame() if near_equal_fdw_pairs is None else near_equal_fdw_pairs
    )
    if criteria is None:
        criteria = pd.DataFrame(
            columns=[
                "run_id",
                "release_seed",
                "first_btc_0p005_s",
                "first_btc_0p01_s",
                "first_btc_0p02_s",
            ]
        )
    claims: dict[str, object] = {
        "scope": "case-level descriptive evidence; not a universal threshold or independent-particle inference",
        "baseline_cases": len(baseline),
        "baseline_response_range": {
            "btc_min": float(baseline["btc_at_0p04"].min()),
            "btc_max": float(baseline["btc_at_0p04"].max()),
            "cases_with_nonzero_btc": int((baseline["btc_at_0p04"] > 0.0).sum()),
            "outlet_count_max": int(baseline["outlet_count_at_0p04"].max()),
        },
        "observation_window_sampling_audit": {
            "requested_horizon_s": 0.04,
            "case_count": int(len(baseline)),
            "maximum_lag_before_s": float(baseline["sample_lag_before_s"].max()),
            "maximum_lag_after_s": float(baseline["sample_lag_after_s"].max()),
            "maximum_bracket_width_s": float(
                baseline["sample_bracket_width_s"].max()
            ),
            "maximum_btc_interval_width": float(
                baseline["btc_sampling_interval_width"].max()
            ),
            "scope": (
                "BTC at the requested horizon is conservatively evaluated from "
                "the last saved state not later than the horizon; the first later "
                "saved state supplies a sampling-discretization upper bound"
            ),
        },
        "monotonicity": monotonicity_audit(baseline),
        "descriptor_correlations": {
            "drag_to_weight_vs_btc": finite_spearman(baseline["drag_to_weight"], baseline["btc_at_0p04"]),
            "drag_to_weight_vs_x99": finite_spearman(baseline["drag_to_weight"], baseline["x99_m"]),
            "drag_to_weight_vs_mean_x": finite_spearman(baseline["drag_to_weight"], baseline["mean_x_m"]),
            "drag_to_weight_vs_uncrossed_x99": finite_spearman(
                baseline["drag_to_weight"], baseline["x99_not_yet_crossed_m"]
            ),
            "drag_to_weight_vs_uncrossed_mean_x": finite_spearman(
                baseline["drag_to_weight"], baseline["mean_x_not_yet_crossed_m"]
            ),
        },
        "model_ranking_by_case_loocv_rmse": [
            {
                "rank": rank,
                "model": model["model"],
                "rmse_loocv_btc": model["rmse_loocv_btc"],
                "mae_loocv_btc": model["mae_loocv_btc"],
                "rmse_held_out_size_level_btc": model["held_out_size_level_cv"]["rmse_btc"],
                "rmse_held_out_velocity_level_btc": model["held_out_velocity_level_cv"]["rmse_btc"],
                "rmse_independent_packing_transfer_btc": model.get(
                    "independent_packing_transfer", {}
                ).get("rmse_btc"),
                "aic_binomial_conditional": model["aic_binomial"],
                "bic_binomial_conditional": model["bic_binomial"],
            }
            for rank, model in enumerate(sorted(models, key=lambda item: float(item["rmse_loocv_btc"])), start=1)
        ],
        "model_ranking_by_held_out_size_level_rmse": [
            {
                "rank": rank,
                "model": model["model"],
                "rmse_btc": model["held_out_size_level_cv"]["rmse_btc"],
                "mae_btc": model["held_out_size_level_cv"]["mae_btc"],
            }
            for rank, model in enumerate(
                sorted(models, key=lambda item: float(item["held_out_size_level_cv"]["rmse_btc"])),
                start=1,
            )
        ],
        "model_ranking_by_held_out_velocity_level_rmse": [
            {
                "rank": rank,
                "model": model["model"],
                "rmse_btc": model["held_out_velocity_level_cv"]["rmse_btc"],
                "mae_btc": model["held_out_velocity_level_cv"]["mae_btc"],
            }
            for rank, model in enumerate(
                sorted(models, key=lambda item: float(item["held_out_velocity_level_cv"]["rmse_btc"])),
                start=1,
            )
        ],
        "model_ranking_by_independent_packing_transfer_rmse": [
            {
                "rank": rank,
                "model": model["model"],
                "rmse_btc": model["independent_packing_transfer"]["rmse_btc"],
                "mae_btc": model["independent_packing_transfer"]["mae_btc"],
                "test_cases": model["independent_packing_transfer"]["test_cases"],
                "independent_bed_seeds": model["independent_packing_transfer"][
                    "independent_bed_seeds"
                ],
            }
            for rank, model in enumerate(
                sorted(
                    [item for item in models if "independent_packing_transfer" in item],
                    key=lambda item: float(item["independent_packing_transfer"]["rmse_btc"]),
                ),
                start=1,
            )
        ],
        "fdw_descriptor_robustness": descriptor_robustness_verdict(models),
    }
    if not near_equal_fdw_pairs.empty:
        claims["near_equal_fdw_pair_comparison"] = summarize_near_equal_fdw_pairs(
            near_equal_fdw_pairs
        )
    if "maximum_sampled_speed_m_s" in baseline:
        speed = pd.to_numeric(
            baseline["maximum_sampled_speed_m_s"], errors="coerce"
        )
        carrier = pd.to_numeric(baseline["gas_velocity_m_s"], errors="coerce")
        valid = np.isfinite(speed) & np.isfinite(carrier) & (carrier > 0.0)
        if bool(np.any(valid)):
            ratios = speed[valid] / carrier[valid]
            maximum_index = ratios.idxmax()
            claims["sampled_speed_diagnostic"] = {
                "scope": (
                    "dump-sampled contact-ejection diagnostic; not a trajectory "
                    "exclusion rule or a carrier-velocity cap"
                ),
                "maximum_speed_m_s": float(speed.loc[maximum_index]),
                "maximum_speed_to_carrier_ratio": float(ratios.loc[maximum_index]),
                "maximum_ratio_run_id": str(baseline.loc[maximum_index, "run_id"]),
                "cases_with_maximum_speed_above_carrier": int(np.sum(ratios > 1.0)),
                "audited_cases": int(np.sum(valid)),
            }
    slip_columns = {
        "nominal_axial_slip_reynolds",
        "maximum_dump_sampled_axial_slip_reynolds",
    }
    if slip_columns.issubset(baseline.columns):
        nominal_re = pd.to_numeric(
            baseline["nominal_axial_slip_reynolds"], errors="coerce"
        )
        sampled_re = pd.to_numeric(
            baseline["maximum_dump_sampled_axial_slip_reynolds"], errors="coerce"
        )
        valid = np.isfinite(nominal_re) & np.isfinite(sampled_re)
        if bool(np.any(valid)):
            maximum_index = sampled_re[valid].idxmax()
            claims["sampled_axial_slip_reynolds_diagnostic"] = {
                "scope": (
                    "maximum over saved pre-first-passage axial velocity extrema; "
                    "not a collision-scale continuous-time maximum"
                ),
                "nominal_reynolds_min": float(nominal_re[valid].min()),
                "nominal_reynolds_max": float(nominal_re[valid].max()),
                "maximum_sampled_slip_reynolds": float(sampled_re.loc[maximum_index]),
                "maximum_run_id": str(baseline.loc[maximum_index, "run_id"]),
                "audited_cases": int(np.sum(valid)),
            }
    wall_columns = {
        "minimum_sampled_top_wall_clearance_m",
        "top_wall_proximity_fraction_of_observed",
        "outlet_crossing_top_wall_proximity_fraction",
        "wall_metrics_horizon_bounded",
    }
    if wall_columns.issubset(baseline.columns):
        horizon_bounded = baseline["wall_metrics_horizon_bounded"].map(
            strict_boolean
        )
        if not bool(horizon_bounded.all()):
            failed_runs = baseline.loc[
                ~horizon_bounded, "run_id"
            ].astype(str).tolist()
            raise ValueError(
                "Common-window wall diagnostics are not horizon bounded for: "
                f"{failed_runs}"
            )
        claims["top_wall_proximity_diagnostic"] = {
            "horizon_bounded_common_window": True,
            "minimum_sampled_surface_clearance_m": float(
                pd.to_numeric(
                    baseline["minimum_sampled_top_wall_clearance_m"], errors="coerce"
                ).min()
            ),
            "maximum_population_fraction": float(
                pd.to_numeric(
                    baseline["top_wall_proximity_fraction_of_observed"], errors="coerce"
                ).max()
            ),
            "maximum_outlet_crossing_fraction": float(
                pd.to_numeric(
                    baseline["outlet_crossing_top_wall_proximity_fraction"], errors="coerce"
                ).max()
            ),
            "audited_cases": int(len(baseline)),
        }
        crossing_wall_columns = {
            "outlet_crossings_with_resolved_position",
            "outlet_crossings_position_unresolved",
            "outlet_crossings_within_0p5dp_of_any_confining_wall",
            "outlet_crossings_within_1dp_of_any_confining_wall",
            "outlet_crossings_core_beyond_1dp_from_any_wall",
        }
        if crossing_wall_columns.issubset(baseline.columns):
            resolved = int(
                pd.to_numeric(
                    baseline["outlet_crossings_with_resolved_position"],
                    errors="coerce",
                )
                .fillna(0)
                .sum()
            )
            unresolved = int(
                pd.to_numeric(
                    baseline["outlet_crossings_position_unresolved"],
                    errors="coerce",
                )
                .fillna(0)
                .sum()
            )
            within_half_dp = int(
                pd.to_numeric(
                    baseline[
                        "outlet_crossings_within_0p5dp_of_any_confining_wall"
                    ],
                    errors="coerce",
                )
                .fillna(0)
                .sum()
            )
            within_one_dp = int(
                pd.to_numeric(
                    baseline[
                        "outlet_crossings_within_1dp_of_any_confining_wall"
                    ],
                    errors="coerce",
                )
                .fillna(0)
                .sum()
            )
            core_beyond_one_dp = int(
                pd.to_numeric(
                    baseline[
                        "outlet_crossings_core_beyond_1dp_from_any_wall"
                    ],
                    errors="coerce",
                )
                .fillna(0)
                .sum()
            )
            claims["top_wall_proximity_diagnostic"].update(
                {
                    "resolved_first_crossing_positions": resolved,
                    "unresolved_first_crossing_positions": unresolved,
                    "crossings_within_0p5dp_of_any_wall": within_half_dp,
                    "crossings_within_1dp_of_any_wall": within_one_dp,
                    "crossings_core_beyond_1dp_from_any_wall": core_beyond_one_dp,
                    "fraction_within_0p5dp_of_any_wall": (
                        float("nan") if resolved == 0 else within_half_dp / resolved
                    ),
                    "fraction_within_1dp_of_any_wall": (
                        float("nan") if resolved == 0 else within_one_dp / resolved
                    ),
                    "fraction_core_beyond_1dp_from_any_wall": (
                        float("nan")
                        if resolved == 0
                        else core_beyond_one_dp / resolved
                    ),
                    "wall_band_scope": (
                        "nearest y/z confining-wall surface clearance at the "
                        "first saved outlet-crossing frame; 0.5 dp and 1.0 dp "
                        "are geometric sensitivity bands, not universal boundaries"
                    ),
                }
            )
    first_columns = {"run_id", "rmst_to_horizon_s", "km_survival_at_horizon"}
    if first_columns.issubset(first_passage_summary.columns):
        optional_time_columns = {
            "maximum_first_observation_lag_s",
            "particle_age_origin_definition",
        }
        available_time_columns = optional_time_columns.intersection(
            first_passage_summary.columns
        )
        merged = baseline[["run_id", "drag_to_weight"]].merge(
            first_passage_summary[list(first_columns | available_time_columns)],
            on="run_id",
            how="inner",
        )
        claims["descriptor_correlations"].update(
            {
                "drag_to_weight_vs_rmst": finite_spearman(merged["drag_to_weight"], merged["rmst_to_horizon_s"]),
                "drag_to_weight_vs_survival": finite_spearman(merged["drag_to_weight"], merged["km_survival_at_horizon"]),
            }
        )
        claims["first_passage_case_level_range"] = {
            "case_count": int(len(merged)),
            "rmst_min_s": float(merged["rmst_to_horizon_s"].min()),
            "rmst_max_s": float(merged["rmst_to_horizon_s"].max()),
            "survival_min": float(merged["km_survival_at_horizon"].min()),
            "survival_max": float(merged["km_survival_at_horizon"].max()),
            "scope": "case-level right-censored summaries over the common 0.04 s horizon",
        }
        if available_time_columns == optional_time_columns:
            origins = set(merged["particle_age_origin_definition"].astype(str))
            if origins != {"first_saved_state"}:
                raise ValueError(f"Inconsistent first-passage time origins: {origins}")
            claims["first_passage_case_level_range"].update(
                {
                    "particle_age_origin_definition": "first_saved_state",
                    "maximum_first_observation_lag_s": float(
                        merged["maximum_first_observation_lag_s"].max()
                    ),
                }
            )
    mechanism_metrics = [
        "sampled_tortuosity_median",
        "sampled_backtracking_fraction_median",
        "sampled_transverse_to_axial_path_median",
        "sampled_bed_overlap_fraction_median",
        "sampled_bed_proximity_fraction_median",
        "minimum_sampled_bed_surface_clearance_over_df_median",
        "observed_retardation_or_censor_ratio_median",
    ]
    outcome_summary: dict[str, object] = {}
    if not trajectory_mechanisms.empty:
        for outcome, group in trajectory_mechanisms.groupby("outcome"):
            outcome_summary[str(outcome)] = {
                "case_outcome_rows": len(group),
                **{
                    metric: float(pd.to_numeric(group[metric], errors="coerce").median())
                    for metric in mechanism_metrics
                    if metric in group
                },
            }
    claims["trajectory_mechanism_case_level_medians"] = outcome_summary
    contrast_metrics = [
        column
        for column in outcome_contrasts.columns
        if column.endswith("_difference_crossed_minus_censored")
    ]
    claims["within_run_outcome_contrasts"] = {
        "runs_with_both_outcomes": len(outcome_contrasts),
        "metric_direction_counts": {
            metric: {
                "positive": int(
                    (pd.to_numeric(outcome_contrasts[metric], errors="coerce") > 0.0).sum()
                ),
                "negative": int(
                    (pd.to_numeric(outcome_contrasts[metric], errors="coerce") < 0.0).sum()
                ),
                "zero": int(
                    (pd.to_numeric(outcome_contrasts[metric], errors="coerce") == 0.0).sum()
                ),
                "median_difference": float(
                    pd.to_numeric(outcome_contrasts[metric], errors="coerce").median()
                ),
            }
            for metric in contrast_metrics
        },
    }
    claims["realization_and_window_sensitivity"] = {
        "release_seed": release_summary.replace({np.nan: None}).to_dict(orient="records"),
        "packing_realization": packing_summary.replace({np.nan: None}).to_dict(orient="records"),
        "observation_window": window_summary.replace({np.nan: None}).to_dict(orient="records"),
    }
    if not release_summary.empty and not packing_summary.empty:
        claims["controlled_effect_scale_audit"] = controlled_effect_scale_audit(
            baseline, release_summary, packing_summary
        )
    criterion_summary = summarize_operational_reporting_levels(criteria)
    claims["operational_criterion_sensitivity"] = {
        "scope": (
            "0.5%, 1%, and 2% BTC are count-based finite-window reporting "
            "levels, not universal critical points"
        ),
        "release_realizations": int(len(criteria)),
        "common_observation_window_s": 0.12,
        "supplied_particles_per_realization": TOTAL_INJECTED,
        "all_insertions_complete": True,
        "final_btc_unique_count_closure": True,
        "saved_frame_interval_censoring_complete": True,
        "reached_counts": {
            column: int(
                pd.to_numeric(criteria[column], errors="coerce").notna().sum()
            )
            for _, column in OPERATIONAL_BTC_LEVELS
        },
        "reporting_level_summary": criterion_summary.replace(
            {np.nan: None}
        ).to_dict(orient="records"),
        "first_crossing_records": criteria.replace({np.nan: None}).to_dict(orient="records"),
    }
    claims["statistical_caveat"] = (
        "Spearman p-values, Wilson counting intervals, and conditional binomial AIC/BIC are descriptive; particles within one DEM run are correlated. "
        "Within-run outcome contrasts are effect sizes, not independent-particle tests. Case-level LOOCV and independent packing/release repeats carry the main generalization evidence."
    )
    landmark_difference_columns = [
        column
        for column in landmark_contrasts
        if column.endswith("_difference_later_crossed_minus_censored")
    ]
    landmark_run_audit = (
        landmark_summary.drop_duplicates("run_id")
        if "run_id" in landmark_summary
        else pd.DataFrame()
    )
    claims["common_age_landmark_mechanisms"] = {
        "target_age_since_first_observation_s": (
            None
            if landmark_summary.empty
            else float(
                landmark_summary[
                    "landmark_target_age_since_first_observation_s"
                ].iloc[0]
            )
        ),
        "observed_age_min_s": (
            None
            if landmark_summary.empty
            else float(landmark_summary["landmark_observed_age_min_s"].min())
        ),
        "observed_age_max_s": (
            None
            if landmark_summary.empty
            else float(landmark_summary["landmark_observed_age_max_s"].max())
        ),
        "eligible_particle_group_total": (
            0
            if landmark_summary.empty
            else int(pd.to_numeric(landmark_summary["particle_count"]).sum())
        ),
        "case_outcome_rows": len(landmark_summary),
        "runs_with_both_later_outcomes": len(landmark_contrasts),
        "run_particle_total": (
            0
            if landmark_run_audit.empty
            else int(pd.to_numeric(landmark_run_audit["run_particle_count"]).sum())
        ),
        "crossed_before_landmark_snapshot_total": (
            0
            if landmark_run_audit.empty
            else int(
                pd.to_numeric(
                    landmark_run_audit[
                        "run_crossed_before_landmark_snapshot_count"
                    ]
                ).sum()
            )
        ),
        "insufficient_observation_for_landmark_total": (
            0
            if landmark_run_audit.empty
            else int(
                pd.to_numeric(
                    landmark_run_audit[
                        "run_insufficient_observation_for_landmark_count"
                    ]
                ).sum()
            )
        ),
        "direction_counts": {
            column: {
                "positive": int((pd.to_numeric(landmark_contrasts[column]) > 0.0).sum()),
                "negative": int((pd.to_numeric(landmark_contrasts[column]) < 0.0).sum()),
                "zero": int((pd.to_numeric(landmark_contrasts[column]) == 0.0).sum()),
            }
            for column in landmark_difference_columns
        },
        "distribution_effect_sizes": {
            "runs_with_both_later_outcomes": len(landmark_effect_sizes),
            "metrics": {
                column.removesuffix(
                    "_cliffs_delta_later_crossed_vs_censored"
                ): {
                    "median_cliffs_delta": float(
                        pd.to_numeric(landmark_effect_sizes[column]).median()
                    ),
                    "q25_cliffs_delta": float(
                        pd.to_numeric(landmark_effect_sizes[column]).quantile(0.25)
                    ),
                    "q75_cliffs_delta": float(
                        pd.to_numeric(landmark_effect_sizes[column]).quantile(0.75)
                    ),
                    "positive_runs": int(
                        (pd.to_numeric(landmark_effect_sizes[column]) > 0.0).sum()
                    ),
                    "negative_runs": int(
                        (pd.to_numeric(landmark_effect_sizes[column]) < 0.0).sum()
                    ),
                    "zero_runs": int(
                        (pd.to_numeric(landmark_effect_sizes[column]) == 0.0).sum()
                    ),
                }
                for column in landmark_effect_sizes
                if column.endswith("_cliffs_delta_later_crossed_vs_censored")
            },
            "scope": (
                "within-run Cliff's delta in [-1, 1]; no independent-particle p-values"
            ),
        },
        "scope": (
            "descriptive within-run comparison at common age since first saved observation; particles already "
            "across the outlet by the landmark are excluded, and correlated particles are "
            "not treated as independent tests"
        ),
    }
    coupling_columns = {
        metric: f"{metric}_spearman_rho"
        for metric in LANDMARK_GEOMETRY_COUPLING_METRICS
    }
    claims["common_age_geometry_transport_coupling"] = {
        "case_count": len(landmark_geometry_coupling),
        "metrics": {
            metric: {
                "finite_runs": int(
                    pd.to_numeric(
                        landmark_geometry_coupling.get(column, pd.Series(dtype=float)),
                        errors="coerce",
                    ).notna().sum()
                ),
                "median_spearman_rho": float(
                    pd.to_numeric(
                        landmark_geometry_coupling.get(column, pd.Series(dtype=float)),
                        errors="coerce",
                    ).median()
                ),
                "q25_spearman_rho": float(
                    pd.to_numeric(
                        landmark_geometry_coupling.get(column, pd.Series(dtype=float)),
                        errors="coerce",
                    ).quantile(0.25)
                ),
                "q75_spearman_rho": float(
                    pd.to_numeric(
                        landmark_geometry_coupling.get(column, pd.Series(dtype=float)),
                        errors="coerce",
                    ).quantile(0.75)
                ),
                "positive_runs": int(
                    (
                        pd.to_numeric(
                            landmark_geometry_coupling.get(
                                column, pd.Series(dtype=float)
                            ),
                            errors="coerce",
                        )
                        > 0.0
                    ).sum()
                ),
                "negative_runs": int(
                    (
                        pd.to_numeric(
                            landmark_geometry_coupling.get(
                                column, pd.Series(dtype=float)
                            ),
                            errors="coerce",
                        )
                        < 0.0
                    ).sum()
                ),
            }
            for metric, column in coupling_columns.items()
        },
        "scope": (
            "within-run descriptive Spearman association at common observed age; "
            "no particle-level independence or causal interpretation"
        ),
    }
    return claims


def configure_plot_style() -> None:
    """Apply compact Elsevier-compatible plotting defaults."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.1,
            "legend.frameon": False,
            "axes.grid": False,
            "savefig.bbox": "tight",
        }
    )


def save_publication_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    """Save vector, print-resolution raster, and lightweight preview copies."""
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.eps", format="eps", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.tiff", dpi=500, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=500, bbox_inches="tight")


def plot_baseline_matrix(baseline: pd.DataFrame, out_dir: Path) -> None:
    """Plot the measured 5x5 BTC response surface with numeric cells."""
    pivot = baseline.pivot(index="df_over_dp", columns="gas_velocity_m_s", values="btc_at_0p04")
    pivot = pivot.sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(3.45, 2.95))
    display_max = max(0.01, float(pivot.max().max()))
    image = ax.imshow(
        pivot.to_numpy(), cmap="cividis", vmin=0.0, vmax=display_max, aspect="auto"
    )
    for row in range(pivot.shape[0]):
        for col in range(pivot.shape[1]):
            value = pivot.iloc[row, col]
            ax.text(
                col,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                color="black" if value <= 0.6 * display_max else "white",
                fontsize=8,
            )
    ax.set_xticks(range(len(pivot.columns)), [f"{value:g}" for value in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), [f"{value:g}" for value in pivot.index])
    ax.set_xlabel(r"Gas velocity, $u_g$ (m/s)")
    ax.set_ylabel(r"Size ratio, $d_f/d_p$")
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label(r"$\mathit{BTC}$ at 0.04 s")
    save_publication_figure(fig, out_dir, "open_outlet_btc_matrix")
    plt.close(fig)


def plot_reporting_sensitivity(
    window: pd.DataFrame,
    criteria: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot observation-window and count-level reporting sensitivity.

    Repeated observation times from one trajectory are connected only within
    the same release realization. Unreached count levels are shown at the run
    endpoint as right-censored observations, not as threshold-crossing times.
    """
    required_window = {"release_seed", "window_s", "btc"}
    required_criteria = {
        "release_seed",
        "observation_time_s",
        *(column for _, column in OPERATIONAL_BTC_LEVELS),
    }
    for _, column in OPERATIONAL_BTC_LEVELS:
        required_criteria.update(
            {
                f"{column[:-2]}_interval_lower_s",
                f"{column[:-2]}_interval_upper_s",
                f"{column[:-2]}_interval_width_s",
            }
        )
    missing_window = required_window.difference(window.columns)
    missing_criteria = required_criteria.difference(criteria.columns)
    if missing_window or missing_criteria:
        raise ValueError(
            "Reporting-sensitivity figure lacks columns: "
            f"window={sorted(missing_window)}, criteria={sorted(missing_criteria)}"
        )
    if len(window) != 9 or len(criteria) != 3:
        raise ValueError(
            "Reporting-sensitivity figure requires nine window states and "
            "three release realizations"
        )
    seeds = sorted(pd.to_numeric(criteria["release_seed"], errors="raise").astype(int))
    if set(pd.to_numeric(window["release_seed"], errors="raise").astype(int)) != set(seeds):
        raise ValueError("Window and criterion release realizations do not match")

    colors = ["#2F5597", "#009E73", "#D55E00"]
    markers = ["o", "s", "^"]
    line_styles = ["-", "--", ":"]
    fig, (window_ax, criterion_ax) = plt.subplots(1, 2, figsize=(7.2, 3.15))

    for seed, color, marker, line_style in zip(seeds, colors, markers, line_styles):
        group = window[
            pd.to_numeric(window["release_seed"], errors="raise").astype(int) == seed
        ].sort_values("window_s")
        window_times = pd.to_numeric(
            group["window_s"], errors="raise"
        ).to_numpy(dtype=float)
        window_btc = pd.to_numeric(
            group["btc"], errors="raise"
        ).to_numpy(dtype=float)
        window_ax.plot(
            window_times,
            window_btc,
            color=color,
            linestyle=line_style,
            marker=marker,
            markerfacecolor="white",
            label=f"Release seed {seed}",
        )
    window_ax.set_xticks([0.04, 0.08, 0.12])
    window_ax.set_xlabel("Observation time (s)")
    window_ax.set_ylabel(r"Cumulative $\mathit{BTC}$")
    window_ax.set_ylim(bottom=0.0)
    window_ax.legend(loc="upper left", fontsize=8)
    window_ax.text(
        0.0, 1.04, "(a)", transform=window_ax.transAxes,
        ha="left", va="bottom", fontweight="bold",
    )

    level_positions = np.arange(len(OPERATIONAL_BTC_LEVELS), dtype=float)
    offsets = np.linspace(-0.18, 0.18, len(seeds))
    censored_label_used = False
    for offset, seed, color, marker in zip(offsets, seeds, colors, markers):
        row = criteria[
            pd.to_numeric(criteria["release_seed"], errors="raise").astype(int) == seed
        ].iloc[0]
        endpoint = float(row["observation_time_s"])
        for position, (_, column) in enumerate(OPERATIONAL_BTC_LEVELS):
            value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
            x_value = level_positions[position] + offset
            if np.isfinite(value):
                lower_name = f"{column[:-2]}_interval_lower_s"
                upper_name = f"{column[:-2]}_interval_upper_s"
                width_name = f"{column[:-2]}_interval_width_s"
                lower = float(row[lower_name])
                upper = float(row[upper_name])
                width = float(row[width_name])
                if not (
                    np.isfinite(lower)
                    and np.isfinite(upper)
                    and np.isfinite(width)
                    and lower < upper
                    and np.isclose(float(value), upper, atol=1.0e-12, rtol=0.0)
                    and np.isclose(width, upper - lower, atol=1.0e-12, rtol=0.0)
                ):
                    raise ValueError(
                        f"{column} lacks a valid saved-frame attainment interval"
                    )
                criterion_ax.errorbar(
                    x_value,
                    float(value),
                    yerr=[[max(0.0, float(value) - lower)], [max(0.0, upper - float(value))]],
                    color=color,
                    marker=marker,
                    markerfacecolor="white",
                    linestyle="none",
                    capsize=2.0,
                    label=f"Release seed {seed}" if position == 0 else None,
                )
            else:
                interval_values = [
                    row[f"{column[:-2]}_interval_lower_s"],
                    row[f"{column[:-2]}_interval_upper_s"],
                    row[f"{column[:-2]}_interval_width_s"],
                ]
                if any(pd.notna(item) for item in interval_values):
                    raise ValueError(
                        f"{column} is right-censored but retains attainment bounds"
                    )
                criterion_ax.scatter(
                    [x_value],
                    [endpoint],
                    marker="v",
                    facecolors="white",
                    edgecolors=color,
                    linewidths=1.0,
                    label=(
                        "Right-censored at run end"
                        if not censored_label_used
                        else None
                    ),
                    zorder=3,
                )
                censored_label_used = True
    criterion_ax.set_xticks(
        level_positions,
        [f"{100.0 * level:g}" for level, _ in OPERATIONAL_BTC_LEVELS],
    )
    criterion_ax.set_xlabel(r"Count-based $\mathit{BTC}$ level (\%)")
    criterion_ax.set_ylabel("First-attainment interval or censoring time (s)")
    criterion_ax.set_ylim(bottom=0.0)
    criterion_ax.legend(loc="upper left", fontsize=8)
    criterion_ax.text(
        0.0, 1.04, "(b)", transform=criterion_ax.transAxes,
        ha="left", va="bottom", fontweight="bold",
    )

    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.19, top=0.88, wspace=0.34)
    save_publication_figure(fig, out_dir, "open_outlet_reporting_sensitivity")
    plt.close(fig)


def write_reporting_sensitivity_figure_metadata(
    window_table: Path,
    criterion_table: Path,
    figures_dir: Path,
) -> Path:
    """Record the exact tabular inputs and rendered sensitivity-figure outputs."""
    inputs = {
        "observation_window_realizations": window_table,
        "criterion_sensitivity": criterion_table,
    }
    outputs = {
        suffix.lstrip("."): figures_dir / f"open_outlet_reporting_sensitivity{suffix}"
        for suffix in (".pdf", ".eps", ".tiff", ".png")
    }
    missing = [
        str(path)
        for path in (*inputs.values(), *outputs.values())
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        raise ValueError(
            f"Reporting-sensitivity figure provenance lacks files: {missing}"
        )
    metadata = {
        "schema_version": 2,
        "status": "complete",
        "panel_count": 2,
        "release_realization_count": 3,
        "observation_windows_s": [0.04, 0.08, 0.12],
        "count_based_btc_reporting_levels": [0.005, 0.01, 0.02],
        "criterion_observation_window_s": 0.12,
        "supplied_particles_per_realization": TOTAL_INJECTED,
        "all_insertions_complete": True,
        "final_btc_unique_count_closure": True,
        "saved_frame_interval_censoring_complete": True,
        "first_attainment_intervals_explicit": True,
        "right_censoring_explicit": True,
        "input_sha256": {
            name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for name, path in inputs.items()
        },
        "generator": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "output_sha256": {
            name: sha256_file(path) for name, path in outputs.items()
        },
        "scope": (
            "Finite-window count-based reporting sensitivity. The plotted "
            "levels are not physical critical thresholds. Reached levels are "
            "shown as saved-frame first-attainment intervals, and unreached "
            "levels are right-censored at the run endpoint."
        ),
    }
    output = figures_dir / "open_outlet_reporting_sensitivity_figure.json"
    write_strict_json(output, metadata)
    return output


def plot_model_comparison(
    baseline: pd.DataFrame,
    models: list[dict[str, object]],
    near_equal_pairs: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Plot predictive tests and direct near-equal-force-ratio contrasts."""
    required_pair_columns = {
        "left_drag_to_weight",
        "right_drag_to_weight",
        "larger_minus_smaller_btc",
        "larger_minus_smaller_x99_over_dp",
    }
    missing = required_pair_columns.difference(near_equal_pairs.columns)
    if missing or near_equal_pairs.empty:
        raise ValueError(
            f"Descriptor figure lacks near-equal force-ratio data: {sorted(missing)}"
        )
    observed = baseline["btc_at_0p04"].to_numpy(dtype=float)
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    display_names = {
        "intercept_only": "Intercept only",
        "size_only": "Size only",
        "velocity_only": "Velocity only",
        "force_ratio_only": r"$F_d/W$",
        "pore_transit_stokes_only": "Pore-transit St",
        "force_plus_geometry": r"$F_d/W$ + size",
        "size_velocity_interaction": "Size x velocity",
    }
    model_colors = ["#2F5597", "#009E73", "#D55E00", "#E69F00", "#56B4E9", "#7A5195", "#5B6573"]
    fig, (ax, error_ax, pair_ax) = plt.subplots(1, 3, figsize=(10.2, 3.2))
    prediction_panel_models = {
        "intercept_only",
        "force_ratio_only",
        "force_plus_geometry",
        "size_velocity_interaction",
    }
    for model, marker, color in zip(models, markers, model_colors):
        if str(model["model"]) not in prediction_panel_models:
            continue
        predicted = np.asarray(model["loocv_predicted_btc"], dtype=float)
        label = display_names.get(str(model["model"]), str(model["model"]))
        ax.scatter(
            observed,
            predicted,
            marker=marker,
            facecolors="none",
            edgecolors=color,
            s=24,
            label=f"{label} (RMSE={model['rmse_loocv_btc']:.3f})",
        )
    limit = max(0.01, float(max(observed.max(), *(max(model["loocv_predicted_btc"]) for model in models))))
    ax.plot([0.0, limit], [0.0, limit], linestyle="--", color="0.4")
    ax.set_xlim(0.0, limit * 1.04)
    ax.set_ylim(0.0, limit * 1.04)
    ax.set_xlabel(r"Observed $\mathit{BTC}$")
    ax.set_ylabel(r"Leave-one-out predicted $\mathit{BTC}$")
    ax.legend(fontsize=8, loc="upper left")
    ax.text(0.0, 1.04, "(a)", transform=ax.transAxes, ha="left", va="bottom", fontweight="bold")

    x_values = np.arange(len(models), dtype=float)
    validation_modes = (
        ("Case LOOCV", "rmse_loocv_btc", "o", "-", "#2F5597"),
        ("Held-out size level", "held_out_size_level_cv", "s", "--", "#009E73"),
        ("Held-out velocity level", "held_out_velocity_level_cv", "^", ":", "#D55E00"),
    )
    for label, key, marker, line_style, color in validation_modes:
        values = [
            float(model[key]) if key == "rmse_loocv_btc" else float(model[key]["rmse_btc"])
            for model in models
        ]
        error_ax.plot(
            x_values,
            values,
            color=color,
            linestyle=line_style,
            marker=marker,
            markerfacecolor="white",
            label=label,
        )
    if all("independent_packing_transfer" in model for model in models):
        error_ax.plot(
            x_values,
            [float(model["independent_packing_transfer"]["rmse_btc"]) for model in models],
            color="#7A5195",
            linestyle="-.",
            marker="D",
            markerfacecolor="white",
            label="Independent bed transfer",
        )
    short_labels = [
        display_names.get(str(model["model"]), str(model["model"]))
        for model in models
    ]
    error_ax.set_xticks(x_values, short_labels, rotation=25, ha="right")
    error_ax.set_ylabel(r"Cross-validated RMSE in $\mathit{BTC}$")
    error_legend = error_ax.legend(fontsize=8, loc="lower left", frameon=True)
    error_legend.get_frame().set_facecolor("white")
    error_legend.get_frame().set_edgecolor("none")
    error_legend.get_frame().set_alpha(1.0)
    error_ax.text(0.0, 1.04, "(b)", transform=error_ax.transAxes, ha="left", va="bottom", fontweight="bold")

    signed_btc = near_equal_pairs["larger_minus_smaller_btc"].to_numpy(dtype=float)
    signed_x99 = near_equal_pairs[
        "larger_minus_smaller_x99_over_dp"
    ].to_numpy(dtype=float)
    mean_fdw = 0.5 * (
        near_equal_pairs["left_drag_to_weight"].to_numpy(dtype=float)
        + near_equal_pairs["right_drag_to_weight"].to_numpy(dtype=float)
    )
    pair_ax.axhline(0.0, color="0.65", linewidth=0.75, linestyle="--", zorder=0)
    pair_ax.axvline(0.0, color="0.65", linewidth=0.75, linestyle="--", zorder=0)
    points = pair_ax.scatter(
        signed_x99,
        signed_btc,
        c=mean_fdw,
        cmap="cividis",
        marker="o",
        s=38,
        edgecolors="#17324D",
        linewidths=0.65,
        zorder=2,
    )
    pair_ax.set_xlabel(r"Larger-minus-smaller $x_{99}/d_p$")
    pair_ax.set_ylabel(r"Larger-minus-smaller $\mathit{BTC}$")
    pair_ax.text(
        0.0,
        1.04,
        "(c)",
        transform=pair_ax.transAxes,
        ha="left",
        va="bottom",
        fontweight="bold",
    )
    colorbar = fig.colorbar(points, ax=pair_ax, pad=0.02)
    colorbar.set_label(r"Pair-mean $F_d/W$")
    save_publication_figure(fig, out_dir, "mechanistic_descriptor_comparison")
    plt.close(fig)


def terminal_depth_survival(
    passage: pd.DataFrame, thresholds_m: np.ndarray
) -> np.ndarray:
    """Return terminal fractions at or beyond ordered axial thresholds."""
    required = {"first_observed_x_m", "net_axial_displacement_m"}
    missing = required.difference(passage.columns)
    if missing:
        raise ValueError(f"First-passage table lacks terminal-position columns: {sorted(missing)}")
    thresholds = np.asarray(thresholds_m, dtype=float)
    if (
        not len(thresholds)
        or not np.isfinite(thresholds).all()
        or np.any(thresholds <= 0.0)
        or np.any(np.diff(thresholds) <= 0.0)
    ):
        raise ValueError("Depth thresholds must be finite, positive and increasing")
    terminal_x = (
        pd.to_numeric(passage["first_observed_x_m"], errors="coerce")
        + pd.to_numeric(passage["net_axial_displacement_m"], errors="coerce")
    ).to_numpy(dtype=float)
    terminal_x = terminal_x[np.isfinite(terminal_x)]
    if not len(terminal_x):
        raise ValueError("First-passage table has no finite terminal positions")
    return np.asarray(
        [
            (terminal_x >= threshold - 1.0e-12).mean()
            for threshold in thresholds
        ],
        dtype=float,
    )


def plot_representative_survival(
    complete: pd.DataFrame,
    analysis_root: Path,
    out_dir: Path,
    landmark_effect_sizes: pd.DataFrame,
    landmark_geometry_coupling: pd.DataFrame,
) -> None:
    """Plot survival, pathway separation, coupling and serial depth selection."""
    selections = [
        (0.025, 1.0, "retained-side"),
        (0.0225, 2.0, "intermediate"),
        (0.020, 3.0, "mobile-side"),
    ]
    line_styles = ["-", "--", ":"]
    line_colors = ["#2F5597", "#009E73", "#D55E00"]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4))
    ax, effect_ax, coupling_ax, depth_ax = axes.flat
    plotted = 0
    for (ratio, velocity, label), line_style, color in zip(selections, line_styles, line_colors):
        selected = complete[
            np.isclose(complete["df_over_dp"], ratio)
            & np.isclose(complete["gas_velocity_m_s"], velocity)
            & (complete["bed_seed"] == 401)
            & (complete["release_seed"] == 401)
        ]
        if selected.empty:
            continue
        passage = load_first_passage(analysis_root, str(selected.iloc[0]["run_id"]))
        time, survival = kaplan_meier_curve(
            passage["residence_or_censor_time_s"].to_numpy(dtype=float),
            event_array(passage["crossed_outlet"]),
        )
        ax.step(time, survival, where="post", linestyle=line_style, color=color, label=label)
        plotted += 1
    if plotted:
        ax.set_xlabel("Residence or censoring time (s)")
        ax.set_ylabel("Not-yet-crossed fraction")
        ax.set_ylim(0.0, 1.02)
        ax.legend()
        ax.text(
            0.0, 1.04, "(a)", transform=ax.transAxes,
            ha="left", va="bottom", fontweight="bold",
        )

    effect_columns = (
        (
            "landmark_axial_transport_efficiency_vs_unobstructed_stokes_cliffs_delta_later_crossed_vs_censored",
            "Axial efficiency",
            "o",
            "#2F5597",
        ),
        (
            "landmark_sampled_backtracking_fraction_cliffs_delta_later_crossed_vs_censored",
            "Backtracking",
            "s",
            "#D55E00",
        ),
        (
            "landmark_sampled_tortuosity_cliffs_delta_later_crossed_vs_censored",
            "Tortuosity",
            "^",
            "#009E73",
        ),
    )
    plotted_effect = False
    for position, (column, label, marker, color) in enumerate(effect_columns, start=1):
        if column not in landmark_effect_sizes:
            continue
        values = pd.to_numeric(
            landmark_effect_sizes[column], errors="coerce"
        ).dropna().to_numpy(dtype=float)
        if values.size == 0:
            continue
        plotted_effect = True
        jitter = np.linspace(-0.09, 0.09, values.size) if values.size > 1 else np.zeros(1)
        effect_ax.scatter(
            np.full(values.size, position, dtype=float) + jitter,
            values,
            marker=marker,
            facecolors="white",
            edgecolors=color,
            linewidths=0.75,
            s=22,
            zorder=3,
        )
        effect_ax.boxplot(
            values,
            positions=[position],
            widths=0.38,
            showfliers=False,
            patch_artist=True,
            medianprops={"color": "#263238", "linewidth": 1.25},
            boxprops={"edgecolor": color, "facecolor": color, "alpha": 0.16, "linewidth": 0.75},
            whiskerprops={"color": color, "linewidth": 0.75},
            capprops={"color": color, "linewidth": 0.75},
        )
    effect_ax.axhline(0.0, color="0.45", linestyle="--", linewidth=0.75, zorder=1)
    effect_ax.set_xticks(
        range(1, len(effect_columns) + 1),
        [item[1] for item in effect_columns],
        rotation=22,
        ha="right",
        fontsize=8,
    )
    effect_ax.set_ylabel(r"Within-run Cliff's $\delta$")
    effect_ax.set_ylim(-1.05, 1.05)
    effect_ax.text(
        0.0, 1.04, "(b)", transform=effect_ax.transAxes,
        ha="left", va="bottom", fontweight="bold",
    )
    coupling_columns = (
        (
            "efficiency_vs_clearance_over_df_spearman_rho",
            "Clearance",
            "o",
            "#2F5597",
        ),
        (
            "efficiency_vs_bed_proximity_fraction_spearman_rho",
            "Bed proximity",
            "s",
            "#56B4E9",
        ),
        (
            "efficiency_vs_backtracking_fraction_spearman_rho",
            "Backtracking",
            "^",
            "#D55E00",
        ),
        (
            "efficiency_vs_tortuosity_spearman_rho",
            "Tortuosity",
            "D",
            "#009E73",
        ),
    )
    plotted_coupling = False
    for position, (column, label, marker, color) in enumerate(coupling_columns, start=1):
        if column not in landmark_geometry_coupling:
            continue
        values = pd.to_numeric(
            landmark_geometry_coupling[column], errors="coerce"
        ).dropna().to_numpy(dtype=float)
        if values.size == 0:
            continue
        plotted_coupling = True
        jitter = (
            np.linspace(-0.09, 0.09, values.size)
            if values.size > 1
            else np.zeros(1)
        )
        coupling_ax.scatter(
            np.full(values.size, position, dtype=float) + jitter,
            values,
            marker=marker,
            facecolors="white",
            edgecolors=color,
            linewidths=0.75,
            s=20,
            zorder=3,
        )
        coupling_ax.boxplot(
            values,
            positions=[position],
            widths=0.38,
            showfliers=False,
            patch_artist=True,
            medianprops={"color": "#263238", "linewidth": 1.25},
            boxprops={"edgecolor": color, "facecolor": color, "alpha": 0.16, "linewidth": 0.75},
            whiskerprops={"color": color, "linewidth": 0.75},
            capprops={"color": color, "linewidth": 0.75},
        )
    coupling_ax.axhline(
        0.0, color="0.45", linestyle="--", linewidth=0.75, zorder=1
    )
    coupling_ax.set_xticks(
        range(1, len(coupling_columns) + 1),
        [item[1] for item in coupling_columns],
        rotation=22,
        ha="right",
        fontsize=8,
    )
    coupling_ax.set_ylabel(r"Within-run Spearman $\rho$ with $\eta_x$")
    coupling_ax.set_ylim(-1.05, 1.05)
    coupling_ax.text(
        0.0, 1.04, "(c)", transform=coupling_ax.transAxes,
        ha="left", va="bottom", fontweight="bold",
    )
    depth_selections = (
        (0.0225, 1.5, "#007C83", "-", "o"),
        (0.025, 1.0, "#D55E00", "--", "s"),
    )
    depth_thresholds_m = np.asarray([0.005, 0.010, 0.015, 0.020, 0.025])
    plotted_depth = 0
    for ratio, velocity, color, linestyle, marker in depth_selections:
        selected = complete[
            np.isclose(complete["df_over_dp"], ratio)
            & np.isclose(complete["gas_velocity_m_s"], velocity)
            & (complete["bed_seed"] == 401)
            & (complete["release_seed"] == 401)
        ]
        if selected.empty:
            continue
        passage = load_first_passage(analysis_root, str(selected.iloc[0]["run_id"]))
        required = {"first_observed_x_m", "net_axial_displacement_m"}
        if not required.issubset(passage.columns):
            continue
        cumulative = terminal_depth_survival(passage, depth_thresholds_m)
        positive = cumulative > 0.0
        drag_to_weight = float(
            selected.iloc[0].get(
                "drag_to_weight",
                18.0
                * MU_G
                * velocity
                / (RHO_FINE * (ratio * DP_M) ** 2 * GRAVITY),
            )
        )
        depth_ax.semilogy(
            depth_thresholds_m[positive] * 1000.0,
            cumulative[positive],
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=4.0,
            label=rf"$F_d/W={drag_to_weight:.1f}$",
        )
        plotted_depth += 1
    depth_ax.set_xlabel("Penetration threshold (mm)")
    depth_ax.set_ylabel("Cumulative fraction")
    depth_ax.set_xticks(depth_thresholds_m * 1000.0)
    depth_ax.set_ylim(1.0 / 3000.0, 1.05)
    depth_ax.text(
        0.0,
        1.04,
        "(d)",
        transform=depth_ax.transAxes,
        ha="left",
        va="bottom",
        fontweight="bold",
    )
    if plotted_depth:
        depth_ax.legend(frameon=False, fontsize=8)
    else:
        depth_ax.text(
            0.5,
            0.5,
            "terminal zero-BTC pair unavailable",
            transform=depth_ax.transAxes,
            ha="center",
            va="center",
            fontsize=8,
            color="0.45",
        )
    if plotted and plotted_effect and plotted_coupling:
        fig.subplots_adjust(
            left=0.09,
            right=0.99,
            bottom=0.12,
            top=0.94,
            wspace=0.38,
            hspace=0.52,
        )
        save_publication_figure(fig, out_dir, "open_outlet_first_passage_survival")
    plt.close(fig)


def build_report(
    baseline: pd.DataFrame,
    models: list[dict[str, object]],
    release_summary: pd.DataFrame,
    packing_summary: pd.DataFrame,
    window_summary: pd.DataFrame,
) -> str:
    """Build a conservative evidence report without inventing interpretation."""
    best = min(models, key=lambda item: float(item["rmse_loocv_btc"]))
    force = next(item for item in models if item["model"] == "force_ratio_only")
    return f"""# Open-outlet rescue evidence audit

## Evidence status

- Complete 5 x 5 baseline cases: {len(baseline)}/25.
- Breakthrough definition: cumulative unique type-2 particle centres crossing x = 45 mm.
- The downstream 5 mm region is an observation buffer ending at an open removal boundary; it is not part of the packed bed.
- BTC is normalized by the intended 3000 injected fine particles.

## Mechanistic descriptor comparison

- Force-ratio-only LOOCV RMSE: {float(force['rmse_loocv_btc']):.6g}.
- Best tested descriptor: `{best['model']}` with LOOCV RMSE {float(best['rmse_loocv_btc']):.6g}.
- Force-ratio-only held-out-size-level RMSE: {float(force['held_out_size_level_cv']['rmse_btc']):.6g}.
- Force-ratio-only held-out-velocity-level RMSE: {float(force['held_out_velocity_level_cv']['rmse_btc']):.6g}.
- Independent-bed transfer RMSE for the best model: {float(best['independent_packing_transfer']['rmse_btc']) if 'independent_packing_transfer' in best else float('nan'):.6g}.
- The comparison tests whether Fd/W alone is sufficient; it does not treat force balance as new physics.

## Stochasticity and finite-window checks

- Release-seed summary rows: {len(release_summary)}.
- Independent-packing summary rows: {len(packing_summary)}.
- Observation-window summary rows: {len(window_summary)}.
- Small replicate counts are reported as mean, standard deviation, and full range; no population-level uncertainty is claimed.

## Interpretation boundary

The coarse pore-loading ratio in the transport audit is only a geometric volume proxy. A statement about macroscopic clogging still requires voxel-connectivity or pressure-drop evidence and must not be inferred from this proxy alone.
"""


def main() -> int:
    """Create tables, model comparisons, figures, and an audited report."""
    args = parse_args()
    summary = pd.read_csv(args.results)
    complete = summary[summary["status"] == "complete"].copy()
    if not args.allow_partial and len(complete) != 35:
        raise RuntimeError(f"Expected 35 complete open-outlet runs, found {len(complete)}.")
    analysis_root = Path(args.analysis_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    reports_dir = out_dir / "reports"
    for directory in (tables_dir, figures_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)
    source_provenance = validate_complete_case_sources(
        complete,
        analysis_root,
        summary_path=Path(args.results).resolve(),
        expected_run_count=(len(complete) if args.allow_partial else 35),
    )
    write_strict_json(
        tables_dir / "open_outlet_synthesis_input_provenance.json",
        source_provenance,
    )

    snapshots = extract_snapshots(complete, analysis_root)
    snapshots.to_csv(tables_dir / "open_outlet_window_snapshots.csv", index=False)
    first_passage_summary = summarize_first_passage(complete, analysis_root)
    first_passage_summary.to_csv(tables_dir / "open_outlet_first_passage_summary.csv", index=False)
    trajectory_mechanisms = summarize_trajectory_mechanisms(complete, analysis_root)
    trajectory_mechanisms.to_csv(tables_dir / "open_outlet_trajectory_mechanisms.csv", index=False)
    outcome_contrasts = build_outcome_contrasts(trajectory_mechanisms)
    outcome_contrasts.to_csv(
        tables_dir / "open_outlet_crossed_censored_contrasts.csv", index=False
    )
    landmark_summary = summarize_landmark_mechanisms(complete, analysis_root)
    landmark_summary.to_csv(
        tables_dir / "open_outlet_landmark_mechanisms.csv", index=False
    )
    landmark_contrasts = build_landmark_outcome_contrasts(landmark_summary)
    landmark_contrasts.to_csv(
        tables_dir / "open_outlet_landmark_outcome_contrasts.csv", index=False
    )
    landmark_effect_sizes = summarize_landmark_distribution_effect_sizes(
        complete, analysis_root
    )
    landmark_effect_sizes.to_csv(
        tables_dir / "open_outlet_landmark_distribution_effect_sizes.csv", index=False
    )
    landmark_geometry_coupling = summarize_landmark_geometry_coupling(
        complete, analysis_root
    )
    landmark_geometry_coupling.to_csv(
        tables_dir / "open_outlet_landmark_geometry_coupling.csv", index=False
    )
    baseline = snapshots[
        has_group_label(snapshots, "baseline_matrix")
        & (snapshots["bed_seed"] == 401)
        & (snapshots["release_seed"] == 401)
        & np.isclose(snapshots["window_s"], 0.04)
    ].copy()
    baseline = baseline.rename(columns={"btc": "btc_at_0p04", "outlet_count": "outlet_count_at_0p04"})
    baseline = add_dimensionless_groups(baseline).sort_values(["df_over_dp", "gas_velocity_m_s"])
    interval_low, interval_high = wilson_interval(
        baseline["outlet_count_at_0p04"].to_numpy(dtype=float), TOTAL_INJECTED
    )
    baseline["conditional_binomial_wilson95_low"] = interval_low
    baseline["conditional_binomial_wilson95_high"] = interval_high
    baseline["counting_interval_scope"] = (
        "conditional binomial counting interval; not an independent-particle confidence interval"
    )
    if not args.allow_partial and len(baseline) != 25:
        raise RuntimeError(f"Expected 25 complete baseline cases, found {len(baseline)}.")
    baseline.to_csv(tables_dir / "open_outlet_baseline_matrix.csv", index=False)
    near_equal_fdw_pairs = build_near_equal_fdw_pairs(baseline)
    if not args.allow_partial and near_equal_fdw_pairs.empty:
        raise RuntimeError("The complete baseline matrix contains no near-equal Fd/W pairs.")
    near_equal_fdw_pairs.to_csv(
        tables_dir / "open_outlet_near_equal_fdw_pairs.csv", index=False
    )
    leading_tail = build_leading_tail_separation(baseline)
    leading_tail.to_csv(
        tables_dir / "open_outlet_leading_tail_separation.csv", index=False
    )

    release, packing, window, criteria = select_sensitivity_cases(
        snapshots, complete
    )
    if not args.allow_partial:
        validate_sensitivity_design(release, packing, window, criteria)
    release_summary = summarize_replicates(release, ["df_over_dp", "gas_velocity_m_s", "window_s"])
    release_summary.to_csv(tables_dir / "open_outlet_release_seed_uncertainty.csv", index=False)

    packing_summary = summarize_replicates(packing, ["df_over_dp", "gas_velocity_m_s", "window_s"])
    packing_summary.to_csv(tables_dir / "open_outlet_packing_uncertainty.csv", index=False)
    central_packing = packing[np.isclose(packing["df_over_dp"], 0.0225)]
    if len(release) >= 2 and len(central_packing) >= 2:
        source_comparison = stochastic_source_comparison(release, central_packing)
    else:
        source_comparison = pd.DataFrame(
            columns=[
                "stochastic_source",
                "n",
                "btc_mean",
                "btc_sd",
                "btc_min",
                "btc_max",
                "btc_range",
                "btc_mean_absolute_deviation",
                "interpretation_scope",
            ]
        )
    source_comparison.to_csv(
        tables_dir / "open_outlet_stochastic_source_comparison.csv", index=False
    )
    if len(baseline) == 25:
        if args.allow_partial:
            partial_effect_scale = partial_effect_scale_status(
                baseline, release_summary, packing_summary
            )
            effect_scale_ready = (
                partial_effect_scale["release_realizations"] == 5
                and partial_effect_scale["packing_realizations"] == 3
            )
            effect_scale = (
                controlled_effect_scale_audit(
                    baseline, release_summary, packing_summary
                )
                if effect_scale_ready
                else partial_effect_scale
            )
        else:
            effect_scale = controlled_effect_scale_audit(
                baseline, release_summary, packing_summary
            )
        write_strict_json(
            tables_dir / "open_outlet_controlled_effect_scale.json",
            effect_scale,
        )

    window_realizations_path = (
        tables_dir / "open_outlet_observation_window_realizations.csv"
    )
    window.to_csv(window_realizations_path, index=False)
    window_summary = summarize_replicates(window, ["df_over_dp", "gas_velocity_m_s", "window_s"])
    window_summary.to_csv(tables_dir / "open_outlet_observation_window_sensitivity.csv", index=False)

    criterion_path = tables_dir / "open_outlet_criterion_sensitivity.csv"
    criteria.to_csv(criterion_path, index=False)
    criterion_summary = summarize_operational_reporting_levels(criteria)
    criterion_summary.to_csv(
        tables_dir / "open_outlet_operational_reporting_levels.csv", index=False
    )

    models = [
        fit_and_loocv(baseline, name)
        for name in CANDIDATE_MODELS
    ] if len(baseline) >= 5 else []
    independent_packing_cases = packing[
        packing["bed_seed"].isin([501, 601])
        & np.isclose(packing["window_s"], 0.04)
    ].rename(
        columns={"btc": "btc_at_0p04", "outlet_count": "outlet_count_at_0p04"}
    )
    if models and len(independent_packing_cases) == 6:
        for model in models:
            model["independent_packing_transfer"] = evaluate_independent_packing_transfer(
                independent_packing_cases, model
            )
    write_strict_json(tables_dir / "mechanistic_model_comparison.json", models)
    if args.allow_partial:
        audited_claims = partial_evidence_status(
            len(complete), len(baseline), models
        )
    else:
        audited_claims = build_audited_claims(
            baseline,
            models,
            first_passage_summary,
            trajectory_mechanisms,
            outcome_contrasts,
            release_summary,
            packing_summary,
            window_summary,
            criteria,
            landmark_summary,
            landmark_contrasts,
            landmark_effect_sizes,
            landmark_geometry_coupling,
            near_equal_fdw_pairs,
        )
    write_strict_json(tables_dir / "open_outlet_audited_claims.json", audited_claims)

    if len(baseline) >= 5:
        configure_plot_style()
        plot_baseline_matrix(baseline, figures_dir)
        if len(window) == 9 and len(criteria) == 3:
            plot_reporting_sensitivity(window, criteria, figures_dir)
            write_reporting_sensitivity_figure_metadata(
                window_realizations_path,
                criterion_path,
                figures_dir,
            )
        plot_model_comparison(baseline, models, near_equal_fdw_pairs, figures_dir)
        plot_representative_survival(
            complete,
            analysis_root,
            figures_dir,
            landmark_effect_sizes,
            landmark_geometry_coupling,
        )
    report = build_report(baseline, models, release_summary, packing_summary, window_summary) if models else "# Open-outlet rescue evidence audit\n\nInsufficient complete baseline runs for model comparison.\n"
    (reports_dir / "open_outlet_evidence_report.md").write_text(report, encoding="utf-8")
    print(f"Complete runs: {len(complete)}")
    print(f"Baseline cases at 0.04 s: {len(baseline)}")
    print(f"Wrote evidence package to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
