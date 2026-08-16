#!/usr/bin/env python3
"""Quantify outcome-blind pairwise model-form interactions at three conditions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from compare_vector_stokes_drag_sensitivity import (  # noqa: E402
    event_array,
    load_first_passage,
    load_metrics,
    matched_eligible_particle_ids,
)


def sha256(path: Path) -> str:
    """Return one file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_transport_audit(
    root: Path,
    run_id: str,
    expected_particle_count: int,
    comparison_horizon_s: float,
) -> dict[str, object]:
    """Require a physically closed transport result before interaction analysis."""
    path = root / "cases" / run_id / "audit.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing transport audit for {run_id}: {path}")
    audit = json.loads(path.read_text(encoding="utf-8"))
    status = str(audit.get("status", ""))
    if status not in {"complete", "complete_at_analysis_horizon"}:
        raise ValueError(f"Transport audit is not complete for {run_id}: {status}")
    if str(audit.get("issues", "")).strip():
        raise ValueError(f"Transport audit contains issues for {run_id}")
    inserted = int(audit.get("inserted_count_final", -1))
    in_domain = int(audit.get("in_domain_fine_count_final", -1))
    removed = int(audit.get("removed_count_final", -1))
    if inserted != expected_particle_count or in_domain + removed != inserted:
        raise ValueError(
            f"Transport particle accounting differs for {run_id}: "
            f"inserted={inserted}, in_domain={in_domain}, removed={removed}"
        )
    required_true = (
        "open_collector_particle_accounting_passed",
        "unique_xhigh_removal_verified",
        "thermo_atom_conservation_passed",
    )
    failed = [name for name in required_true if audit.get(name) is not True]
    if failed:
        raise ValueError(
            f"Transport audit checks failed for {run_id}: {failed}"
        )
    if int(audit.get("reappeared_after_removal_count", -1)) != 0:
        raise ValueError(f"Removed particle reappeared for {run_id}")
    if int(audit.get("never_observed_inserted_count", -1)) != 0:
        raise ValueError(f"Inserted particle was never observed for {run_id}")
    last_time_s = float(audit.get("last_time_s", float("nan")))
    if not math.isfinite(last_time_s) or last_time_s + 1.0e-12 < comparison_horizon_s:
        raise ValueError(
            f"Transport audit does not cover the comparison horizon for {run_id}"
        )
    dangerous_audited = audit.get("dangerous_neighbor_builds_audited") is True
    dangerous_passed = audit.get("dangerous_neighbor_builds_passed") is True
    if dangerous_audited and not dangerous_passed:
        raise ValueError(f"Nonzero dangerous neighbor builds for {run_id}")
    dangerous_state = (
        "passed_zero"
        if dangerous_audited and dangerous_passed
        else "deferred_to_parent_trajectory_end"
    )
    if (
        dangerous_state == "deferred_to_parent_trajectory_end"
        and status != "complete_at_analysis_horizon"
    ):
        raise ValueError(
            f"Missing dangerous-build summary for terminal trajectory {run_id}"
        )
    bed_data_sha256 = str(
        audit.get("profile_clean_domain_accepted_bed_data_sha256", "")
    )
    if len(bed_data_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in bed_data_sha256
    ):
        raise ValueError(f"Accepted bed-data identity is missing for {run_id}")
    return {
        "transport_audit_status": status,
        "transport_audit_sha256": sha256(path),
        "transport_audit_particle_accounting_passed": True,
        "transport_audit_unique_xhigh_removal_verified": True,
        "transport_audit_thermo_conservation_passed": True,
        "transport_audit_inserted_count": inserted,
        "transport_audit_last_time_s": last_time_s,
        "transport_audit_issues": "",
        "transport_audit_dangerous_neighbor_state": dangerous_state,
        "transport_audit_bed_data_sha256": bed_data_sha256,
    }


def load_case_provenance(
    root: Path,
    run_id: str,
    baseline_run_id: str,
    expected_df_over_dp: float,
    expected_gas_velocity_m_s: float,
) -> dict[str, object]:
    """Load the manifest-derived seeds and baseline linkage from analysis output."""
    path = root / "rescue_open_transport_results.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing transport result provenance: {path}")
    table = pd.read_csv(path)
    required = {
        "run_id",
        "df_over_dp",
        "gas_velocity_m_s",
        "bed_seed",
        "release_seed",
    }
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(
            f"Transport result provenance lacks {sorted(missing)}: {path}"
        )
    selected = table.loc[table["run_id"].astype(str) == run_id]
    if len(selected) != 1:
        raise ValueError(
            f"Transport result provenance has {len(selected)} rows for {run_id}"
        )
    row = selected.iloc[0]
    actual_df = float(row["df_over_dp"])
    actual_velocity = float(row["gas_velocity_m_s"])
    if not math.isclose(
        actual_df, expected_df_over_dp, rel_tol=0.0, abs_tol=1.0e-12
    ) or not math.isclose(
        actual_velocity,
        expected_gas_velocity_m_s,
        rel_tol=0.0,
        abs_tol=1.0e-12,
    ):
        raise ValueError(
            f"Physical condition differs for {run_id}: "
            f"df/dp={actual_df}, ug={actual_velocity}"
        )
    linkage_columns = (
        "matched_stokes_run_id",
        "matched_axial_stokes_run_id",
        "matched_frozen_run_id",
        "matched_axial_stokes_frozen_run_id",
    )
    linked_values = [
        str(row[column])
        for column in linkage_columns
        if column in table.columns and pd.notna(row[column])
    ]
    if run_id == baseline_run_id:
        matched_baseline = baseline_run_id
    elif len(linked_values) != 1 or linked_values[0] != baseline_run_id:
        raise ValueError(
            f"Baseline input linkage differs for {run_id}: {linked_values}"
        )
    else:
        matched_baseline = linked_values[0]
    return {
        "bed_seed": int(row["bed_seed"]),
        "release_seed": int(row["release_seed"]),
        "matched_baseline_run_id": matched_baseline,
        "transport_results_path": str(path),
        "transport_results_sha256": sha256(path),
    }


def parse_root_specs(values: list[str]) -> dict[str, Path]:
    """Parse unique MODEL=PATH analysis-root declarations."""
    roots: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Analysis root must be MODEL=PATH: {value}")
        model, raw_path = value.split("=", 1)
        model = model.strip()
        if not model or model in roots:
            raise ValueError(f"Duplicate or empty analysis-root model: {model}")
        root = Path(raw_path).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(root)
        roots[model] = root
    return roots


def validate_config(config: dict[str, Any]) -> None:
    """Require the fixed seven-model, three-condition pairwise design."""
    if config.get("status") != "outcome_blind_analysis_locked":
        raise ValueError("Pairwise model-form analysis is not outcome-blind locked")
    horizon = float(config.get("comparison_horizon_s", 0.0))
    count = int(config.get("expected_particle_count", 0))
    if horizon <= 0.0 or count <= 0:
        raise ValueError("Comparison horizon and particle count must be positive")
    models = config.get("models", {})
    expected_models = {
        "baseline",
        "finite_re",
        "full_vector",
        "dynamic_bed",
        "finite_re_full_vector",
        "finite_re_dynamic_bed",
        "full_vector_dynamic_bed",
    }
    if set(models) != expected_models:
        raise ValueError("Model-form design must contain exactly seven declared models")
    conditions = config.get("conditions", [])
    if len(conditions) != 3:
        raise ValueError("Model-form interaction design requires three conditions")
    if len({str(item.get("role")) for item in conditions}) != 3:
        raise ValueError("Condition roles must be unique")
    for condition in conditions:
        if set(condition.get("run_ids", {})) != expected_models:
            raise ValueError(f"Condition lacks seven run IDs: {condition.get('role')}")
    contrasts = config.get("pairwise_contrasts", [])
    if len(contrasts) != 3 or len({item.get("label") for item in contrasts}) != 3:
        raise ValueError("Exactly three unique pairwise contrasts are required")
    for contrast in contrasts:
        needed = {
            str(contrast.get("single_a")),
            str(contrast.get("single_b")),
            str(contrast.get("combined")),
        }
        if not needed.issubset(expected_models - {"baseline"}):
            raise ValueError(f"Invalid models in contrast {contrast.get('label')}")


def build_metric_table(
    config: dict[str, Any], roots: dict[str, Path]
) -> pd.DataFrame:
    """Load seven matched first-passage tables per condition."""
    validate_config(config)
    models = list(config["models"])
    if set(roots) != set(models):
        missing = sorted(set(models) - set(roots))
        extra = sorted(set(roots) - set(models))
        raise ValueError(f"Analysis-root models differ: missing={missing}, extra={extra}")
    horizon = float(config["comparison_horizon_s"])
    expected_count = int(config["expected_particle_count"])
    rows: list[dict[str, object]] = []
    for condition in config["conditions"]:
        run_ids = condition["run_ids"]
        baseline_run_id = str(run_ids["baseline"])
        baseline = load_first_passage(roots["baseline"], baseline_run_id)
        _, baseline_id_sha = matched_eligible_particle_ids(
            baseline, baseline, horizon
        )
        for model in models:
            run_id = str(run_ids[model])
            passage = load_first_passage(roots[model], run_id)
            paired_ids, particle_id_sha = matched_eligible_particle_ids(
                baseline, passage, horizon
            )
            if particle_id_sha != baseline_id_sha or len(paired_ids) != expected_count:
                raise ValueError(
                    f"{condition['role']} {model} does not contain the expected "
                    f"{expected_count} matched particle IDs"
                )
            metrics = load_metrics(roots[model], run_id, horizon)
            if int(metrics["particle_count"]) != expected_count:
                raise ValueError(f"Metric particle count differs for {run_id}")
            transport_audit = load_transport_audit(
                roots[model], run_id, expected_count, horizon
            )
            provenance = load_case_provenance(
                roots[model],
                run_id,
                baseline_run_id,
                float(condition["df_over_dp"]),
                float(condition["gas_velocity_m_s"]),
            )
            first_passage_path = roots[model] / "cases" / run_id / "particle_first_passage.csv"
            rows.append(
                {
                    "predeclared_role": str(condition["role"]),
                    "df_over_dp": float(condition["df_over_dp"]),
                    "gas_velocity_m_s": float(condition["gas_velocity_m_s"]),
                    "model": model,
                    "active_factors": ";".join(config["models"][model]),
                    "run_id": run_id,
                    "comparison_horizon_s": horizon,
                    **metrics,
                    **transport_audit,
                    **provenance,
                    "particle_id_sha256": particle_id_sha,
                    "first_passage_path": str(first_passage_path),
                    "first_passage_sha256": sha256(first_passage_path),
                }
            )
    frame = pd.DataFrame(rows)
    if len(frame) != 21 or frame.duplicated(["predeclared_role", "model"]).any():
        raise ValueError("Expected 21 unique condition-model metric rows")
    for role, group in frame.groupby("predeclared_role", sort=False):
        for column, label in (
            ("bed_seed", "bed seed"),
            ("release_seed", "release seed"),
            ("matched_baseline_run_id", "baseline input"),
            ("transport_audit_bed_data_sha256", "accepted bed data"),
            ("particle_id_sha256", "particle identity"),
        ):
            if group[column].astype(str).nunique() != 1:
                raise ValueError(f"{role} does not share one {label}")
    numeric = frame[
        [
            "event_fraction",
            "rmst_s",
            "rmst_lower_s",
            "rmst_upper_s",
            "comparison_horizon_s",
        ]
    ].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Interaction inputs contain non-finite metrics")
    if not (
        (numeric["rmst_lower_s"] <= numeric["rmst_upper_s"]).all()
        and (numeric["event_fraction"] >= 0.0).all()
        and (numeric["event_fraction"] <= 1.0).all()
    ):
        raise ValueError("Interaction input metric bounds are invalid")
    return frame


def build_particle_event_table(
    config: dict[str, Any], roots: dict[str, Path]
) -> pd.DataFrame:
    """Return exact-horizon outlet-event indicators for every matched particle ID."""
    validate_config(config)
    horizon = float(config["comparison_horizon_s"])
    expected_count = int(config["expected_particle_count"])
    rows: list[dict[str, object]] = []
    for condition in config["conditions"]:
        role = str(condition["role"])
        run_ids = condition["run_ids"]
        baseline = load_first_passage(
            roots["baseline"], str(run_ids["baseline"])
        )
        for model in config["models"]:
            run_id = str(run_ids[model])
            passage = load_first_passage(roots[model], run_id)
            paired_ids, particle_id_sha = matched_eligible_particle_ids(
                baseline, passage, horizon
            )
            if len(paired_ids) != expected_count:
                raise ValueError(
                    f"{role} {model} particle-event table has "
                    f"{len(paired_ids)} rather than {expected_count} IDs"
                )
            first_seen = pd.to_numeric(
                passage["first_observed_time_s"], errors="coerce"
            ).to_numpy(dtype=float)
            crossing_time = pd.to_numeric(
                passage["first_crossing_time_s"], errors="coerce"
            ).to_numpy(dtype=float)
            events = (
                event_array(passage["crossed_outlet"])
                & np.isfinite(crossing_time)
                & (crossing_time <= horizon + 1.0e-12)
            )
            eligible = first_seen <= horizon + 1.0e-12
            event_by_id = pd.Series(
                events[eligible],
                index=passage.loc[eligible, "particle_id"].astype(np.int64),
            )
            if event_by_id.index.duplicated().any():
                raise ValueError(f"Duplicate particle ID in {run_id}")
            selected = event_by_id.reindex(paired_ids)
            if selected.isna().any():
                raise ValueError(f"Matched particle event is missing for {run_id}")
            rows.extend(
                {
                    "predeclared_role": role,
                    "model": str(model),
                    "run_id": run_id,
                    "particle_id": int(particle_id),
                    "particle_id_sha256": particle_id_sha,
                    "outlet_event_at_horizon": bool(event),
                }
                for particle_id, event in selected.items()
            )
    frame = pd.DataFrame(rows)
    expected_rows = (
        len(config["conditions"]) * len(config["models"]) * expected_count
    )
    if len(frame) != expected_rows or frame.duplicated(
        ["predeclared_role", "model", "particle_id"]
    ).any():
        raise ValueError("Particle-event design is incomplete or duplicated")
    return frame


def interaction_table(
    metrics: pd.DataFrame,
    particle_events: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Return aggregate and identity-resolved pairwise interactions."""
    expected_count = int(config["expected_particle_count"])
    rows: list[dict[str, object]] = []
    for condition in config["conditions"]:
        role = str(condition["role"])
        indexed = (
            metrics.loc[metrics["predeclared_role"] == role]
            .set_index("model", verify_integrity=True)
        )
        baseline = indexed.loc["baseline"]
        event_matrix = (
            particle_events.loc[
                particle_events["predeclared_role"] == role
            ]
            .pivot(
                index="particle_id",
                columns="model",
                values="outlet_event_at_horizon",
            )
            .sort_index()
        )
        if (
            len(event_matrix) != expected_count
            or set(event_matrix.columns) != set(config["models"])
            or event_matrix.isna().any().any()
        ):
            raise ValueError(f"Particle-event matrix is incomplete for {role}")
        event_matrix = event_matrix.astype(int)
        for contrast in config["pairwise_contrasts"]:
            single_a = indexed.loc[str(contrast["single_a"])]
            single_b = indexed.loc[str(contrast["single_b"])]
            combined = indexed.loc[str(contrast["combined"])]
            count_interaction = (
                int(combined["crossing_events"])
                - int(single_a["crossing_events"])
                - int(single_b["crossing_events"])
                + int(baseline["crossing_events"])
            )
            btc_interaction = (
                float(combined["event_fraction"])
                - float(single_a["event_fraction"])
                - float(single_b["event_fraction"])
                + float(baseline["event_fraction"])
            )
            if not math.isclose(
                btc_interaction * expected_count,
                count_interaction,
                rel_tol=0.0,
                abs_tol=1.0e-10,
            ):
                raise ValueError(f"BTC interaction does not close for {role}")
            particle_score = (
                event_matrix[str(contrast["combined"])]
                - event_matrix[str(contrast["single_a"])]
                - event_matrix[str(contrast["single_b"])]
                + event_matrix["baseline"]
            )
            if int(particle_score.sum()) != count_interaction:
                raise ValueError(
                    f"Particle-level BTC interaction does not close for {role}"
                )
            positive_count = int((particle_score > 0).sum())
            negative_count = int((particle_score < 0).sum())
            nonzero_count = positive_count + negative_count
            positive_score_sum = int(particle_score.clip(lower=0).sum())
            negative_score_abs_sum = int(
                -particle_score.clip(upper=0).sum()
            )
            absolute_score_sum = positive_score_sum + negative_score_abs_sum
            cancellation_fraction = (
                0.0
                if absolute_score_sum == 0
                else 1.0 - abs(count_interaction) / absolute_score_sum
            )
            rmst_point = (
                float(combined["rmst_s"])
                - float(single_a["rmst_s"])
                - float(single_b["rmst_s"])
                + float(baseline["rmst_s"])
            )
            rmst_lower = (
                float(combined["rmst_lower_s"])
                - float(single_a["rmst_upper_s"])
                - float(single_b["rmst_upper_s"])
                + float(baseline["rmst_lower_s"])
            )
            rmst_upper = (
                float(combined["rmst_upper_s"])
                - float(single_a["rmst_lower_s"])
                - float(single_b["rmst_lower_s"])
                + float(baseline["rmst_upper_s"])
            )
            if rmst_lower > rmst_upper + 1.0e-15:
                raise ValueError(f"RMST interaction interval is inverted for {role}")
            direction = (
                "positive_slower_than_additive"
                if rmst_lower > 0.0
                else "negative_faster_than_additive"
                if rmst_upper < 0.0
                else "unresolved_at_saved_frame_resolution"
            )
            horizon = float(combined["comparison_horizon_s"])
            rows.append(
                {
                    "predeclared_role": role,
                    "df_over_dp": float(condition["df_over_dp"]),
                    "gas_velocity_m_s": float(condition["gas_velocity_m_s"]),
                    "contrast": str(contrast["label"]),
                    "factor_a": str(contrast["factor_a"]),
                    "factor_b": str(contrast["factor_b"]),
                    "baseline_model": "baseline",
                    "single_a_model": str(contrast["single_a"]),
                    "single_b_model": str(contrast["single_b"]),
                    "combined_model": str(contrast["combined"]),
                    "comparison_horizon_s": horizon,
                    "baseline_crossing_events": int(baseline["crossing_events"]),
                    "single_a_crossing_events": int(single_a["crossing_events"]),
                    "single_b_crossing_events": int(single_b["crossing_events"]),
                    "combined_crossing_events": int(combined["crossing_events"]),
                    "btc_additive_prediction": (
                        float(single_a["event_fraction"])
                        + float(single_b["event_fraction"])
                        - float(baseline["event_fraction"])
                    ),
                    "btc_observed_combined": float(combined["event_fraction"]),
                    "btc_interaction": btc_interaction,
                    "btc_interaction_particle_count": count_interaction,
                    "btc_interaction_within_one_particle_resolution": bool(
                        abs(count_interaction) <= 1
                    ),
                    "particle_interaction_positive_contributor_count": positive_count,
                    "particle_interaction_negative_contributor_count": negative_count,
                    "particle_interaction_nonzero_contributor_count": nonzero_count,
                    "particle_interaction_positive_score_sum": positive_score_sum,
                    "particle_interaction_negative_score_abs_sum": negative_score_abs_sum,
                    "particle_interaction_absolute_score_sum": absolute_score_sum,
                    "particle_interaction_cancellation_fraction": cancellation_fraction,
                    "net_zero_with_particle_identity_rearrangement": bool(
                        count_interaction == 0 and nonzero_count > 0
                    ),
                    "particle_interaction_score_minimum": int(particle_score.min()),
                    "particle_interaction_score_maximum": int(particle_score.max()),
                    "rmst_additive_prediction_s": (
                        float(single_a["rmst_s"])
                        + float(single_b["rmst_s"])
                        - float(baseline["rmst_s"])
                    ),
                    "rmst_observed_combined_s": float(combined["rmst_s"]),
                    "rmst_interaction_point_s": rmst_point,
                    "rmst_interaction_lower_s": rmst_lower,
                    "rmst_interaction_upper_s": rmst_upper,
                    "rmst_interaction_point_over_horizon": rmst_point / horizon,
                    "rmst_interaction_max_abs_bound_over_horizon": max(
                        abs(rmst_lower), abs(rmst_upper)
                    )
                    / horizon,
                    "rmst_interaction_interval_contains_zero": bool(
                        rmst_lower <= 0.0 <= rmst_upper
                    ),
                    "rmst_interaction_direction": direction,
                    "inference_scope": (
                        "exact matched-trajectory and identity-resolved algebraic "
                        "decomposition; not a population-level statistical interaction "
                        "test; interacting particles are not independent replicates"
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    if len(frame) != 9 or frame.duplicated(
        ["predeclared_role", "contrast"]
    ).any():
        raise ValueError("Expected nine unique pairwise interactions")
    return frame


def condition_robustness_table(
    interactions: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Summarize descriptive cross-condition dominance and omission ranges."""

    expected_count = int(config["expected_particle_count"])
    expected_roles = {
        str(condition["role"]) for condition in config["conditions"]
    }
    rows: list[dict[str, object]] = []
    for contrast in config["pairwise_contrasts"]:
        label = str(contrast["label"])
        group = interactions.loc[
            interactions["contrast"].astype(str) == label
        ].copy()
        if (
            len(group) != len(expected_roles)
            or set(group["predeclared_role"].astype(str)) != expected_roles
        ):
            raise ValueError(
                f"Condition-robustness input is incomplete for {label}"
            )
        counts = pd.to_numeric(
            group["btc_interaction_particle_count"], errors="raise"
        ).astype(int)
        fractions = pd.to_numeric(
            group["btc_interaction"], errors="raise"
        ).astype(float)
        if not np.allclose(
            fractions.to_numpy() * expected_count,
            counts.to_numpy(),
            rtol=0.0,
            atol=1.0e-10,
        ):
            raise ValueError(
                f"Condition BTC interactions do not close for {label}"
            )
        positive = int((counts > 0).sum())
        negative = int((counts < 0).sum())
        zero = int((counts == 0).sum())
        total_count = int(counts.sum())
        total_absolute_count = int(counts.abs().sum())
        maximum_absolute_count = int(counts.abs().max())
        maximum_share = (
            0.0
            if total_absolute_count == 0
            else maximum_absolute_count / total_absolute_count
        )
        dominant_roles = sorted(
            group.loc[
                counts.abs() == maximum_absolute_count,
                "predeclared_role",
            ].astype(str)
        )

        omission_rows: list[dict[str, object]] = []
        for omitted in sorted(expected_roles):
            retained = group.loc[
                group["predeclared_role"].astype(str) != omitted
            ]
            retained_count = int(
                pd.to_numeric(
                    retained["btc_interaction_particle_count"],
                    errors="raise",
                ).sum()
            )
            omission_rows.append(
                {
                    "omitted_role": omitted,
                    "retained_particle_count_interaction": retained_count,
                    "retained_pooled_btc_interaction": (
                        retained_count
                        / (len(retained) * expected_count)
                    ),
                }
            )
        omitted_min = min(
            omission_rows,
            key=lambda row: (
                float(row["retained_pooled_btc_interaction"]),
                str(row["omitted_role"]),
            ),
        )
        omitted_max = max(
            omission_rows,
            key=lambda row: (
                float(row["retained_pooled_btc_interaction"]),
                str(row["omitted_role"]),
            ),
        )

        directions = group["rmst_interaction_direction"].astype(str)
        positive_rmst = int(
            directions.eq("positive_slower_than_additive").sum()
        )
        negative_rmst = int(
            directions.eq("negative_faster_than_additive").sum()
        )
        unresolved_rmst = int(
            directions.eq("unresolved_at_saved_frame_resolution").sum()
        )
        if positive_rmst + negative_rmst + unresolved_rmst != len(group):
            raise ValueError(f"Unexpected RMST direction for {label}")

        rows.append(
            {
                "contrast": label,
                "condition_count": len(group),
                "pooled_btc_interaction_particle_count": total_count,
                "pooled_btc_interaction": (
                    total_count / (len(group) * expected_count)
                ),
                "positive_condition_count": positive,
                "negative_condition_count": negative,
                "zero_condition_count": zero,
                "same_nonzero_btc_sign_all_conditions": bool(
                    positive == len(group) or negative == len(group)
                ),
                "btc_sign_reversal_across_conditions": bool(
                    positive > 0 and negative > 0
                ),
                "total_absolute_condition_interaction_particle_count": (
                    total_absolute_count
                ),
                "maximum_absolute_single_condition_particle_count": (
                    maximum_absolute_count
                ),
                "maximum_single_condition_share_of_total_absolute_count": (
                    maximum_share
                ),
                "maximum_absolute_condition_roles": ";".join(dominant_roles),
                "leave_one_condition_out_pooled_btc_minimum": float(
                    omitted_min["retained_pooled_btc_interaction"]
                ),
                "leave_one_condition_out_pooled_btc_minimum_omitted_role": str(
                    omitted_min["omitted_role"]
                ),
                "leave_one_condition_out_pooled_btc_maximum": float(
                    omitted_max["retained_pooled_btc_interaction"]
                ),
                "leave_one_condition_out_pooled_btc_maximum_omitted_role": str(
                    omitted_max["omitted_role"]
                ),
                "rmst_positive_resolved_condition_count": positive_rmst,
                "rmst_negative_resolved_condition_count": negative_rmst,
                "rmst_unresolved_condition_count": unresolved_rmst,
                "same_resolved_rmst_direction_all_conditions": bool(
                    positive_rmst == len(group)
                    or negative_rmst == len(group)
                ),
                "scope": (
                    "post-specified descriptive robustness over three fixed "
                    "operating conditions; leave-one-condition-out pooled "
                    "ranges are not population-level inference or independent "
                    "condition replication"
                ),
            }
        )
    frame = pd.DataFrame(rows)
    if len(frame) != 3 or frame["contrast"].nunique() != 3:
        raise ValueError("Expected three condition-robustness rows")
    return frame


def summarize(
    metrics: pd.DataFrame,
    interactions: pd.DataFrame,
    robustness: pd.DataFrame,
    config: dict[str, Any],
    config_path: Path,
) -> dict[str, object]:
    """Build a compact terminal summary without overstating inference."""
    summary: dict[str, object] = {
        "schema_version": 1,
        "status": "complete_pairwise_model_form_interactions",
        "analysis_lock_status": config["status"],
        "analysis_lock_time": config["locked_at"],
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "comparison_horizon_s": float(config["comparison_horizon_s"]),
        "minimum_transport_coverage_time_s": float(
            metrics["transport_audit_last_time_s"].min()
        ),
        "maximum_transport_coverage_time_s": float(
            metrics["transport_audit_last_time_s"].max()
        ),
        "expected_particle_count": int(config["expected_particle_count"]),
        "condition_count": int(interactions["predeclared_role"].nunique()),
        "model_count_per_condition": int(metrics["model"].nunique()),
        "pairwise_contrast_count": len(interactions),
        "maximum_absolute_btc_interaction": float(
            interactions["btc_interaction"].abs().max()
        ),
        "maximum_absolute_btc_interaction_particle_count": int(
            interactions["btc_interaction_particle_count"].abs().max()
        ),
        "interactions_exceeding_one_particle_btc_resolution": int(
            (~interactions["btc_interaction_within_one_particle_resolution"]).sum()
        ),
        "maximum_rmst_interaction_bound_over_horizon": float(
            interactions["rmst_interaction_max_abs_bound_over_horizon"].max()
        ),
        "rmst_interactions_with_resolved_direction": int(
            (~interactions["rmst_interaction_interval_contains_zero"]).sum()
        ),
        "btc_interactions_with_particle_level_cancellation": int(
            (
                (
                    interactions[
                        "particle_interaction_positive_contributor_count"
                    ]
                    > 0
                )
                & (
                    interactions[
                        "particle_interaction_negative_contributor_count"
                    ]
                    > 0
                )
            ).sum()
        ),
        "net_zero_btc_interactions_with_particle_identity_rearrangement": int(
            interactions[
                "net_zero_with_particle_identity_rearrangement"
            ].sum()
        ),
        "maximum_particle_interaction_nonzero_contributor_count": int(
            interactions[
                "particle_interaction_nonzero_contributor_count"
            ].max()
        ),
        "maximum_particle_interaction_cancellation_fraction": float(
            interactions["particle_interaction_cancellation_fraction"].max()
        ),
        "condition_robustness_status": (
            "complete_postspecified_descriptive_condition_robustness"
        ),
        "condition_robustness_contrast_count": len(robustness),
        "btc_contrasts_same_nonzero_sign_all_conditions": int(
            robustness["same_nonzero_btc_sign_all_conditions"].sum()
        ),
        "btc_contrasts_with_condition_sign_reversal": int(
            robustness["btc_sign_reversal_across_conditions"].sum()
        ),
        "maximum_single_condition_share_of_total_absolute_btc_count": float(
            robustness[
                "maximum_single_condition_share_of_total_absolute_count"
            ].max()
        ),
        "maximum_absolute_leave_one_condition_out_pooled_btc": float(
            max(
                robustness[
                    "leave_one_condition_out_pooled_btc_minimum"
                ].abs().max(),
                robustness[
                    "leave_one_condition_out_pooled_btc_maximum"
                ].abs().max(),
            )
        ),
        "rmst_contrasts_same_resolved_direction_all_conditions": int(
            robustness[
                "same_resolved_rmst_direction_all_conditions"
            ].sum()
        ),
        "condition_robustness_scope": (
            "post-specified descriptive sign, dominance and "
            "leave-one-condition-out pooling across three fixed conditions; "
            "not population-level inference or independent replication"
        ),
        "transport_audits_with_dangerous_neighbor_builds_passed_zero": int(
            metrics["transport_audit_dangerous_neighbor_state"]
            .eq("passed_zero")
            .sum()
        ),
        "all_transport_audits_dangerous_neighbor_builds_passed_zero": bool(
            metrics["transport_audit_dangerous_neighbor_state"]
            .eq("passed_zero")
            .all()
        ),
        "scope": config["interpretation"]["inference_scope"],
        "three_factor_scope": config["interpretation"]["three_factor_scope"],
        "input_first_passage_sha256": {
            str(row.run_id): str(row.first_passage_sha256)
            for row in metrics.itertuples()
        },
        "input_transport_audit_sha256": {
            str(row.run_id): str(row.transport_audit_sha256)
            for row in metrics.itertuples()
        },
        "input_transport_results_sha256": {
            str(row.run_id): str(row.transport_results_sha256)
            for row in metrics.itertuples()
        },
        "matched_input_provenance": {
            str(role): {
                "baseline_run_id": str(group["matched_baseline_run_id"].iloc[0]),
                "bed_seed": int(group["bed_seed"].iloc[0]),
                "release_seed": int(group["release_seed"].iloc[0]),
                "bed_data_sha256": str(
                    group["transport_audit_bed_data_sha256"].iloc[0]
                ),
                "particle_id_sha256": str(group["particle_id_sha256"].iloc[0]),
            }
            for role, group in metrics.groupby("predeclared_role", sort=False)
        },
    }
    summary["reviewer_response_paragraph"] = (
        "The three representative states were also evaluated as a complete "
        "seven-model matched design: the baseline, three one-factor replacements "
        "and three two-factor combinations. Across the "
        f"{int(summary['pairwise_contrast_count'])} predeclared two-factor "
        "contrasts, the largest absolute interaction was "
        f"{float(summary['maximum_absolute_btc_interaction']):.5f} in BTC, or "
        f"{int(summary['maximum_absolute_btc_interaction_particle_count'])} "
        "outlet event(s). "
        f"{int(summary['interactions_exceeding_one_particle_btc_resolution'])} "
        "contrasts exceeded the one-particle numerical resolution, and "
        f"{int(summary['rmst_interactions_with_resolved_direction'])} RMST "
        "interaction intervals excluded zero. The largest propagated absolute "
        "RMST interaction bound was "
        f"{float(summary['maximum_rmst_interaction_bound_over_horizon']):.5f} "
        f"of the common {float(summary['comparison_horizon_s']):.4f} s "
        "censoring horizon. These are exact matched-trajectory "
        "decompositions. Identity-resolved event bookkeeping found "
        f"{int(summary['btc_interactions_with_particle_level_cancellation'])} "
        "contrasts with opposing particle contributions and "
        f"{int(summary['net_zero_btc_interactions_with_particle_identity_rearrangement'])} "
        "net-zero contrasts with changed particle outcomes. Interacting particles "
        "are not independent replicates or population-level significance tests, and "
        "the design does not estimate a three-factor interaction. Across the "
        "three fixed operating states, "
        f"{int(summary['btc_contrasts_same_nonzero_sign_all_conditions'])} of "
        "three model pairs retained one nonzero BTC-interaction sign and "
        f"{int(summary['btc_contrasts_with_condition_sign_reversal'])} showed "
        "a sign reversal. The maximum single-state share of total absolute "
        "interaction was "
        f"{float(summary['maximum_single_condition_share_of_total_absolute_btc_count']):.5f}, "
        "and the maximum absolute leave-one-state-out pooled BTC interaction "
        "was "
        f"{float(summary['maximum_absolute_leave_one_condition_out_pooled_btc']):.5f}. "
        f"{int(summary['rmst_contrasts_same_resolved_direction_all_conditions'])} "
        "of three model pairs retained one resolved RMST direction in all "
        "states. This post-specified descriptive table does not treat the "
        "three operating states as independent replicates or support "
        "population-level inference."
    )
    return summary


def render_latex_fragment(
    interactions: pd.DataFrame, summary: dict[str, object]
) -> str:
    """Render the complete nine-contrast result for direct manuscript inclusion."""
    role_labels = {
        "high_drive_small_fine": "High drive, small fine",
        "central_parameter_point": "Central condition",
        "low_drive_large_fine": "Low drive, large fine",
        "high": "High drive",
        "central": "Central condition",
        "low": "Low drive",
    }
    contrast_labels = {
        "finite_re_x_full_vector": r"finite-$Re_f$ $\times$ full-vector",
        "finite_re_x_dynamic_bed": r"finite-$Re_f$ $\times$ dynamic bed",
        "full_vector_x_dynamic_bed": r"full-vector $\times$ dynamic bed",
    }
    rows = []
    for row in interactions.itertuples():
        role = role_labels.get(str(row.predeclared_role), str(row.predeclared_role))
        contrast = contrast_labels.get(str(row.contrast), str(row.contrast))
        lower_ms = 1000.0 * float(row.rmst_interaction_lower_s)
        upper_ms = 1000.0 * float(row.rmst_interaction_upper_s)
        rows.append(
            f"{role} & {contrast} & "
            f"{int(row.btc_interaction_particle_count):+d} & "
            f"{float(row.btc_interaction):+.5f} & "
            f"[{lower_ms:+.4f}, {upper_ms:+.4f}] \\\\"
        )
    maximum_count = int(summary["maximum_absolute_btc_interaction_particle_count"])
    exceeding = int(summary["interactions_exceeding_one_particle_btc_resolution"])
    maximum_rmst = float(summary["maximum_rmst_interaction_bound_over_horizon"])
    resolved = int(summary["rmst_interactions_with_resolved_direction"])
    cancellation = int(
        summary["btc_interactions_with_particle_level_cancellation"]
    )
    net_zero_rearranged = int(
        summary[
            "net_zero_btc_interactions_with_particle_identity_rearrangement"
        ]
    )
    same_sign = int(
        summary["btc_contrasts_same_nonzero_sign_all_conditions"]
    )
    sign_reversals = int(
        summary["btc_contrasts_with_condition_sign_reversal"]
    )
    maximum_condition_share = float(
        summary[
            "maximum_single_condition_share_of_total_absolute_btc_count"
        ]
    )
    maximum_loo = float(
        summary[
            "maximum_absolute_leave_one_condition_out_pooled_btc"
        ]
    )
    same_rmst = int(
        summary["rmst_contrasts_same_resolved_direction_all_conditions"]
    )
    return "\n".join(
        [
            "% Auto-generated from matched pairwise model-form trajectories.",
            (
                r"\newcommand{\RescuePairwiseInteractionCount}{"
                f"{int(summary['pairwise_contrast_count'])}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseMaxAbsoluteBTCInteraction}{"
                f"{float(summary['maximum_absolute_btc_interaction']):.5f}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseMaxInteractionParticles}{"
                f"{maximum_count}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseInteractionsAboveOneParticle}{"
                f"{exceeding}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseMaxRMSTBoundOverHorizon}{"
                f"{maximum_rmst:.5f}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseResolvedRMSTDirections}{"
                f"{resolved}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseCancellationContrasts}{"
                f"{cancellation}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseNetZeroRearrangedContrasts}{"
                f"{net_zero_rearranged}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseComparisonHorizonSeconds}{"
                f"{float(summary['comparison_horizon_s']):.4f}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseMinimumCoverageSeconds}{"
                f"{float(summary['minimum_transport_coverage_time_s']):.4f}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseSameSignAcrossConditions}{"
                f"{same_sign}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseConditionSignReversals}{"
                f"{sign_reversals}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseMaxSingleConditionShare}{"
                f"{maximum_condition_share:.5f}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseMaxAbsoluteLOOPooledBTC}{"
                f"{maximum_loo:.5f}"
                "}"
            ),
            (
                r"\newcommand{\RescuePairwiseSameRMSTDirectionAcrossConditions}{"
                f"{same_rmst}"
                "}"
            ),
            (
                "Nine contrasts: maximum "
                r"\RescuePairwiseMaxInteractionParticles{} event(s); "
                r"\RescuePairwiseInteractionsAboveOneParticle{} exceeded one-particle "
                "resolution. Maximum RMST bound/horizon was "
                r"\RescuePairwiseMaxRMSTBoundOverHorizon{}; "
                r"\RescuePairwiseResolvedRMSTDirections{} directions resolved. "
                "Identity bookkeeping found "
                r"\RescuePairwiseCancellationContrasts{} opposing-contribution "
                "contrasts and "
                r"\RescuePairwiseNetZeroRearrangedContrasts{} net-zero outcome "
                "rearrangements. A post-specified descriptive check found "
                r"\RescuePairwiseSameSignAcrossConditions{} same-sign pairs and "
                r"\RescuePairwiseConditionSignReversals{} reversals across three "
                "fixed states; maximum single-state share/leave-one-out BTC were "
                r"\RescuePairwiseMaxSingleConditionShare{}/"
                r"\RescuePairwiseMaxAbsoluteLOOPooledBTC{}. These are not "
                "population-level significance tests. Interacting particles are "
                "not independent replicates; neither are conditions."
            ),
            "",
            r"\begin{table*}[!htbp]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3pt}",
            (
                r"\caption{Predeclared two-factor model-form interactions over the "
                r"common \RescuePairwiseComparisonHorizonSeconds{} s censoring "
                r"horizon. The analyzed trajectories cover at least "
                r"\RescuePairwiseMinimumCoverageSeconds{} s, so the final saved "
                r"frame brackets that horizon. $\Delta N_{\rm out}$ and "
                r"$\Delta\mathit{BTC}$ equal combined minus both single-factor "
                r"responses plus the baseline. RMST intervals propagate the saved-frame "
                r"bounds conservatively.}"
            ),
            r"\label{tab:pairwise-model-form-interactions}",
            (
                r"\begin{tabular}{L{0.16\textwidth}L{0.24\textwidth}"
                r"rrL{0.23\textwidth}}"
            ),
            r"\toprule",
            r"State & Model pair & $\Delta N_{\rm out}$ & $\Delta\mathit{BTC}$ & $\Delta\mathrm{RMST}$ interval (ms) \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )


def analyze(
    config_path: Path, roots: dict[str, Path], out_dir: Path
) -> dict[str, object]:
    """Run the complete pairwise interaction analysis and write traced outputs."""
    config_path = config_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    metrics = build_metric_table(config, roots)
    particle_events = build_particle_event_table(config, roots)
    interactions = interaction_table(metrics, particle_events, config)
    robustness = condition_robustness_table(interactions, config)
    summary = summarize(metrics, interactions, robustness, config, config_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "pairwise_model_form_metrics.csv", index=False)
    interactions.to_csv(out_dir / "pairwise_model_form_interactions.csv", index=False)
    robustness.to_csv(
        out_dir / "pairwise_model_form_condition_robustness.csv",
        index=False,
    )
    (out_dir / "pairwise_model_form_interactions_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "pairwise_model_form_interactions_fragment.tex").write_text(
        render_latex_fragment(interactions, summary),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    """Parse the locked configuration, seven analysis roots, and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--analysis-root",
        action="append",
        default=[],
        help="Repeat exactly seven times as MODEL=PATH.",
    )
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Execute the locked interaction analysis."""
    args = parse_args()
    summary = analyze(
        Path(args.config),
        parse_root_specs(list(args.analysis_root)),
        Path(args.out).resolve(),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
