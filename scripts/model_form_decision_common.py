#!/usr/bin/env python3
"""Shared validation for terminal paired model-form decisions."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


PREDECLARED_MODEL_FORM_CASES = {
    "low_drive_large_fine": (0.025, 1.0),
    "central_parameter_point": (0.0225, 2.0),
    "high_drive_small_fine": (0.0175, 3.0),
}


@dataclass(frozen=True)
class ComparisonColumns:
    """Column names for one reference-versus-candidate comparison table."""

    reference_particle_count: str
    candidate_particle_count: str
    reference_crossing_events: str
    candidate_crossing_events: str
    reference_event_fraction: str
    candidate_event_fraction: str
    reference_rmst_lower: str
    reference_rmst_upper: str
    candidate_rmst_lower: str
    candidate_rmst_upper: str
    horizon_columns: tuple[str, ...]


def _finite_numeric(frame: pd.DataFrame, columns: list[str], label: str) -> pd.DataFrame:
    """Return finite numeric columns or raise a clear evidence error."""
    numeric = frame[columns].apply(pd.to_numeric, errors="coerce")
    if not numeric.map(math.isfinite).all().all():
        raise ValueError(f"{label} comparison contains non-finite required values")
    return numeric


def validate_terminal_comparison(
    frame: pd.DataFrame,
    columns: ComparisonColumns,
    *,
    label: str,
    expected_particle_count: int = 3000,
    expected_horizon_s: float = 0.04,
) -> dict[str, object]:
    """Validate population closure, common censoring, and paired arithmetic.

    A model form cannot be retained from three all-zero-event pairs because
    BTC and RMST then contain no information about outlet passage. Such a
    result requires a longer matched observation or an independently declared
    terminal migration criterion.
    """
    if expected_particle_count <= 0 or expected_horizon_s <= 0.0:
        raise ValueError("Expected population and horizon must be positive")
    if len(frame) != 3:
        raise ValueError(f"{label} decision requires exactly three paired cases")
    identity = ["df_over_dp", "gas_velocity_m_s", "predeclared_role"]
    arithmetic = [
        "delta_event_fraction",
        "relative_rmst_change_lower_endpoint",
        "relative_rmst_change_upper_endpoint",
        "max_abs_relative_rmst_change",
        columns.reference_particle_count,
        columns.candidate_particle_count,
        columns.reference_crossing_events,
        columns.candidate_crossing_events,
        columns.reference_event_fraction,
        columns.candidate_event_fraction,
        columns.reference_rmst_lower,
        columns.reference_rmst_upper,
        columns.candidate_rmst_lower,
        columns.candidate_rmst_upper,
        *columns.horizon_columns,
    ]
    pairing_columns = [
        "paired_particle_count",
        "particle_id_sets_identical",
        "reference_particle_id_sha256",
        "alternative_particle_id_sha256",
    ]
    required = set(identity + arithmetic + pairing_columns)
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} comparison lacks columns: {sorted(missing)}")
    if frame["predeclared_role"].nunique() != 3:
        raise ValueError(f"{label} comparison must contain three unique predeclared roles")
    if frame.duplicated(identity).any():
        raise ValueError(f"{label} comparison contains duplicate physical conditions")

    pairing_flags = frame["particle_id_sets_identical"]
    if pd.api.types.is_bool_dtype(pairing_flags):
        pairing_flags = pairing_flags.astype(bool)
    else:
        normalized_flags = pairing_flags.astype(str).str.strip().str.lower()
        if not normalized_flags.isin(["true", "false"]).all():
            raise ValueError(f"{label} particle-ID match flags are not boolean")
        pairing_flags = normalized_flags.eq("true")
    if not pairing_flags.all():
        raise ValueError(f"{label} comparison does not use identical particle-ID sets")
    reference_hashes = frame["reference_particle_id_sha256"].astype(str).str.lower()
    candidate_hashes = frame["alternative_particle_id_sha256"].astype(str).str.lower()
    valid_hash = re.compile(r"^[0-9a-f]{64}$")
    if not reference_hashes.map(lambda value: bool(valid_hash.fullmatch(value))).all():
        raise ValueError(f"{label} reference particle-ID SHA-256 values are invalid")
    if not candidate_hashes.map(lambda value: bool(valid_hash.fullmatch(value))).all():
        raise ValueError(f"{label} candidate particle-ID SHA-256 values are invalid")
    if not reference_hashes.eq(candidate_hashes).all():
        raise ValueError(f"{label} reference and candidate particle-ID SHA-256 values differ")

    design_numeric = _finite_numeric(
        frame, ["df_over_dp", "gas_velocity_m_s"], label
    )
    observed_design = {
        str(role): (float(design_numeric.iloc[index]["df_over_dp"]),
                    float(design_numeric.iloc[index]["gas_velocity_m_s"]))
        for index, role in enumerate(frame["predeclared_role"])
    }
    if set(observed_design) != set(PREDECLARED_MODEL_FORM_CASES):
        raise ValueError(f"{label} comparison does not contain the predeclared roles")
    mismatched_roles = [
        role
        for role, expected in PREDECLARED_MODEL_FORM_CASES.items()
        if not (
            math.isclose(observed_design[role][0], expected[0], rel_tol=0.0, abs_tol=1.0e-12)
            and math.isclose(
                observed_design[role][1], expected[1], rel_tol=0.0, abs_tol=1.0e-12
            )
        )
    ]
    if mismatched_roles:
        raise ValueError(
            f"{label} comparison role-to-condition mapping differs from the "
            f"predeclared design: {mismatched_roles}"
        )

    numeric = _finite_numeric(frame, arithmetic + ["paired_particle_count"], label)
    counts = numeric[
        [columns.reference_particle_count, columns.candidate_particle_count, "paired_particle_count"]
    ]
    if not counts.eq(expected_particle_count).all().all():
        raise ValueError(
            f"{label} comparison must contain {expected_particle_count} matched particles in every model"
        )
    for event_column, count_column in (
        (columns.reference_crossing_events, columns.reference_particle_count),
        (columns.candidate_crossing_events, columns.candidate_particle_count),
    ):
        events = numeric[event_column]
        if not np.isclose(events, np.round(events), atol=0.0, rtol=0.0).all():
            raise ValueError(f"{label} crossing counts must be integers")
        if ((events < 0) | (events > numeric[count_column])).any():
            raise ValueError(f"{label} crossing counts do not close to the particle population")

    expected_reference_fraction = (
        numeric[columns.reference_crossing_events] / numeric[columns.reference_particle_count]
    )
    expected_candidate_fraction = (
        numeric[columns.candidate_crossing_events] / numeric[columns.candidate_particle_count]
    )
    if not np.isclose(
        numeric[columns.reference_event_fraction],
        expected_reference_fraction,
        atol=1.0e-12,
        rtol=0.0,
    ).all() or not np.isclose(
        numeric[columns.candidate_event_fraction],
        expected_candidate_fraction,
        atol=1.0e-12,
        rtol=0.0,
    ).all():
        raise ValueError(f"{label} event fractions do not match crossing counts")
    expected_delta = expected_candidate_fraction - expected_reference_fraction
    if not np.isclose(
        numeric["delta_event_fraction"], expected_delta, atol=1.0e-12, rtol=0.0
    ).all():
        raise ValueError(f"{label} delta_event_fraction does not close arithmetically")

    for horizon_column in columns.horizon_columns:
        if not np.isclose(
            numeric[horizon_column], expected_horizon_s, atol=1.0e-12, rtol=0.0
        ).all():
            raise ValueError(f"{label} comparison does not use the {expected_horizon_s:g} s horizon")

    ref_lower = numeric[columns.reference_rmst_lower]
    ref_upper = numeric[columns.reference_rmst_upper]
    alt_lower = numeric[columns.candidate_rmst_lower]
    alt_upper = numeric[columns.candidate_rmst_upper]
    if (
        (ref_lower <= 0.0).any()
        or (alt_lower <= 0.0).any()
        or (ref_lower > ref_upper).any()
        or (alt_lower > alt_upper).any()
    ):
        raise ValueError(f"{label} RMST endpoint bounds are invalid")
    relative_lower = (alt_lower - ref_lower) / ref_lower
    relative_upper = (alt_upper - ref_upper) / ref_upper
    expected_worst = pd.concat((relative_lower.abs(), relative_upper.abs()), axis=1).max(axis=1)
    if not (
        np.isclose(
            numeric["relative_rmst_change_lower_endpoint"],
            relative_lower,
            atol=1.0e-12,
            rtol=0.0,
        ).all()
        and np.isclose(
            numeric["relative_rmst_change_upper_endpoint"],
            relative_upper,
            atol=1.0e-12,
            rtol=0.0,
        ).all()
        and np.isclose(
            numeric["max_abs_relative_rmst_change"],
            expected_worst,
            atol=1.0e-12,
            rtol=0.0,
        ).all()
    ):
        raise ValueError(f"{label} RMST differences do not close arithmetically")

    event_union = (
        numeric[columns.reference_crossing_events]
        + numeric[columns.candidate_crossing_events]
    )
    informative = event_union > 0
    if not informative.any():
        raise ValueError(
            f"{label} comparison has zero outlet events in all three pairs; "
            "BTC/RMST cannot retain or replace the baseline at this observation window"
        )

    case_diagnostics: list[dict[str, object]] = []
    for index, row in frame.reset_index(drop=True).iterrows():
        case_diagnostics.append(
            {
                "df_over_dp": float(row["df_over_dp"]),
                "gas_velocity_m_s": float(row["gas_velocity_m_s"]),
                "predeclared_role": str(row["predeclared_role"]),
                "reference_crossing_events": int(numeric.iloc[index][columns.reference_crossing_events]),
                "candidate_crossing_events": int(numeric.iloc[index][columns.candidate_crossing_events]),
                "delta_btc": float(numeric.iloc[index]["delta_event_fraction"]),
                "relative_rmst_change_lower_endpoint": float(
                    numeric.iloc[index]["relative_rmst_change_lower_endpoint"]
                ),
                "relative_rmst_change_upper_endpoint": float(
                    numeric.iloc[index]["relative_rmst_change_upper_endpoint"]
                ),
                "max_abs_relative_rmst_change": float(
                    numeric.iloc[index]["max_abs_relative_rmst_change"]
                ),
                "outlet_event_informative": bool(informative.iloc[index]),
            }
        )
    return {
        "expected_particle_count": expected_particle_count,
        "comparison_horizon_s": expected_horizon_s,
        "event_informative_case_count": int(informative.sum()),
        "zero_event_pair_count": int((~informative).sum()),
        "case_diagnostics": case_diagnostics,
    }
