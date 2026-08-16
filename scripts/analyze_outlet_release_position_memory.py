#!/usr/bin/env python3
"""Test whether outlet direction retains the first saved cross-section position."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


WALLS = ("y_low", "y_high", "z_low", "z_high")
Z_PERCENTILE_SENSITIVITY_THRESHOLDS = (
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    0.90,
    0.95,
)
WALL_CLASSIFICATION_MARGIN_THRESHOLDS_OVER_DP = (
    0.0,
    0.05,
    0.10,
    0.25,
    0.50,
    1.00,
)


def sha256(path: Path) -> str:
    """Return one file digest."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def nearest_wall(
    frame: pd.DataFrame, domain_y_m: float, domain_z_m: float
) -> pd.Series:
    """Return the nearest transverse physical wall at the first saved state."""

    clearances = pd.DataFrame(
        {
            "y_low": frame["first_observed_y_m"],
            "y_high": domain_y_m - frame["first_observed_y_m"],
            "z_low": frame["first_observed_z_m"],
            "z_high": domain_z_m - frame["first_observed_z_m"],
        },
        index=frame.index,
    )
    if (clearances < 0).any().any():
        raise ValueError("A first saved position lies outside the physical cross-section")
    return clearances.idxmin(axis=1)


def convolve_probabilities(
    left: list[float], right: list[float]
) -> list[float]:
    """Convolve two finite count distributions."""

    result = [0.0] * (len(left) + len(right) - 1)
    for left_count, left_probability in enumerate(left):
        for right_count, right_probability in enumerate(right):
            result[left_count + right_count] += (
                left_probability * right_probability
            )
    return result


def hypergeometric_count_distribution(
    population: int, successes: int, draws: int
) -> list[float]:
    """Return the exact success-count distribution without replacement."""

    if not 0 <= successes <= population or not 0 <= draws <= population:
        raise ValueError("Invalid finite-population count")
    distribution = [0.0] * (draws + 1)
    denominator = comb(population, draws)
    lower = max(0, draws - (population - successes))
    upper = min(draws, successes)
    for count in range(lower, upper + 1):
        distribution[count] = (
            comb(successes, count)
            * comb(population - successes, draws - count)
            / denominator
        )
    return distribution


def ordered_wall_match_distribution(
    population_counts: tuple[int, ...],
    endpoint_counts: tuple[int, ...],
) -> list[float]:
    """Return exact matches after ordered sampling from wall-label counts."""

    if len(population_counts) != len(WALLS) or len(endpoint_counts) != len(
        WALLS
    ):
        raise ValueError("Expected one population and endpoint count per wall")
    population = sum(population_counts)
    draws = sum(endpoint_counts)
    if min(population_counts) < 0 or min(endpoint_counts) < 0:
        raise ValueError("Wall counts cannot be negative")
    if draws > population:
        raise ValueError("Endpoint count exceeds the supplied population")

    endpoints: list[int] = []
    for wall_index, count in enumerate(endpoint_counts):
        endpoints.extend([wall_index] * count)
    state: dict[tuple[int, ...], float] = {
        (*([0] * len(WALLS)), 0): 1.0
    }
    for draw_index, endpoint_wall in enumerate(endpoints):
        updated: defaultdict[tuple[int, ...], float] = defaultdict(float)
        for key, probability in state.items():
            used = list(key[:-1])
            matches = key[-1]
            for sampled_wall, supplied_count in enumerate(population_counts):
                remaining = supplied_count - used[sampled_wall]
                if remaining <= 0:
                    continue
                next_used = used.copy()
                next_used[sampled_wall] += 1
                next_key = (
                    *next_used,
                    matches + int(sampled_wall == endpoint_wall),
                )
                updated[next_key] += (
                    probability * remaining / (population - draw_index)
                )
        state = dict(updated)

    distribution = [0.0] * (draws + 1)
    for key, probability in state.items():
        distribution[key[-1]] += probability
    return distribution


def arbitrary_dependence_tail_upper_bound(
    distributions: list[list[float]],
    observed_count: int,
) -> dict[str, object]:
    """Return the sharp tail bound over all couplings of fixed marginals."""

    if not distributions or any(not distribution for distribution in distributions):
        raise ValueError("At least one non-empty marginal distribution is required")
    if any(
        abs(sum(distribution) - 1.0) > 1.0e-12
        for distribution in distributions
    ):
        raise ValueError("Every marginal distribution must sum to one")

    states = np.asarray(
        list(
            itertools.product(
                *(range(len(distribution)) for distribution in distributions)
            )
        ),
        dtype=np.int16,
    )
    state_count = int(len(states))
    row_indices: list[int] = [0] * state_count
    column_indices: list[int] = list(range(state_count))
    values: list[float] = [1.0] * state_count
    right_hand_side = [1.0]
    constraint_row = 1

    # One category per marginal is redundant once total probability is fixed.
    for condition_index, distribution in enumerate(distributions):
        for outcome in range(len(distribution) - 1):
            columns = np.flatnonzero(
                states[:, condition_index] == outcome
            ).tolist()
            row_indices.extend([constraint_row] * len(columns))
            column_indices.extend(columns)
            values.extend([1.0] * len(columns))
            right_hand_side.append(float(distribution[outcome]))
            constraint_row += 1

    constraints = coo_matrix(
        (values, (row_indices, column_indices)),
        shape=(constraint_row, state_count),
    ).tocsr()
    objective = -(
        states.sum(axis=1) >= observed_count
    ).astype(float)
    solution = linprog(
        objective,
        A_eq=constraints,
        b_eq=np.asarray(right_hand_side),
        bounds=(0.0, None),
        method="highs",
        options={
            "primal_feasibility_tolerance": 1.0e-10,
            "dual_feasibility_tolerance": 1.0e-10,
        },
    )
    maximum_residual = float(
        np.max(np.abs(solution.eqlin.residual))
    ) if solution.success else float("inf")
    if not solution.success or maximum_residual > 1.0e-8:
        raise ValueError(
            "Arbitrary-dependence tail optimization failed: "
            f"{solution.message}; residual={maximum_residual}"
        )
    return {
        "observed_count": int(observed_count),
        "sharp_maximum_one_sided_tail_probability": float(-solution.fun),
        "joint_state_count": state_count,
        "independent_marginal_constraint_count": int(constraint_row),
        "maximum_equality_residual": maximum_residual,
        "solver": "scipy.optimize.linprog(method='highs')",
        "solver_status": str(solution.message),
    }


def finite_source_randomization_reference(
    events: pd.DataFrame,
    particles: pd.DataFrame,
    reference: pd.DataFrame,
) -> dict[str, object]:
    """Quantify event concentration under a finite supplied-particle null."""

    upper_distribution = [1.0]
    wall_match_distribution = [1.0]
    upper_condition_distributions: list[list[float]] = []
    wall_condition_distributions: list[list[float]] = []
    condition_records: list[dict[str, object]] = []
    for run_id, event_subset in events.groupby("run_id", sort=True):
        particle_subset = particles[particles["run_id"] == run_id]
        reference_subset = reference[reference["run_id"] == run_id].set_index(
            "wall"
        )
        supplied_count = int(len(particle_subset))
        upper_count = int(
            (particle_subset["first_saved_z_percentile"] > 0.75).sum()
        )
        event_count = int(len(event_subset))
        upper_null = hypergeometric_count_distribution(
            supplied_count, upper_count, event_count
        )
        upper_distribution = convolve_probabilities(
            upper_distribution, upper_null
        )
        upper_condition_distributions.append(upper_null)

        supplied_wall_counts = tuple(
            int(reference_subset.loc[wall, "supplied_particle_count"])
            for wall in WALLS
        )
        endpoint_counts = tuple(
            int(
                (
                    event_subset["first_crossing_nearest_confining_wall"]
                    == wall
                ).sum()
            )
            for wall in WALLS
        )
        wall_null = ordered_wall_match_distribution(
            supplied_wall_counts, endpoint_counts
        )
        wall_match_distribution = convolve_probabilities(
            wall_match_distribution, wall_null
        )
        wall_condition_distributions.append(wall_null)
        condition_records.append(
            {
                "run_id": run_id,
                "supplied_particle_count": supplied_count,
                "supplied_upper_z_quartile_count": upper_count,
                "fixed_event_count": event_count,
                "fixed_endpoint_wall_counts": {
                    wall: count
                    for wall, count in zip(WALLS, endpoint_counts)
                },
            }
        )

    if abs(sum(upper_distribution) - 1.0) > 1.0e-12 or abs(
        sum(wall_match_distribution) - 1.0
    ) > 1.0e-12:
        raise ValueError("A finite-source randomization distribution is invalid")
    observed_upper = int(events["first_saved_in_upper_z_quartile"].sum())
    observed_matches = int(
        events["first_saved_wall_matches_endpoint_wall"].sum()
    )
    upper_independent_tail = float(
        sum(upper_distribution[observed_upper:])
    )
    wall_independent_tail = float(
        sum(wall_match_distribution[observed_matches:])
    )
    upper_dependence_bound = arbitrary_dependence_tail_upper_bound(
        upper_condition_distributions, observed_upper
    )
    wall_dependence_bound = arbitrary_dependence_tail_upper_bound(
        wall_condition_distributions, observed_matches
    )
    upper_dependence_bound["factorized_reference_tail_probability"] = (
        upper_independent_tail
    )
    wall_dependence_bound["factorized_reference_tail_probability"] = (
        wall_independent_tail
    )
    return {
        "null_definition": (
            "Within each crossing condition, fix the observed event count and "
            "endpoint-wall composition, then sample event identities uniformly "
            "without replacement from that condition's 3,000 supplied particles. "
            "Condition assignments are factorized only to define this finite-source "
            "reference."
        ),
        "upper_z_quartile": {
            "observed_count": observed_upper,
            "null_expected_count": float(
                sum(
                    count * probability
                    for count, probability in enumerate(upper_distribution)
                )
            ),
            "exact_one_sided_tail_probability": float(
                upper_independent_tail
            ),
        },
        "wall_identity_match": {
            "observed_count": observed_matches,
            "null_expected_count": float(
                sum(
                    count * probability
                    for count, probability in enumerate(
                        wall_match_distribution
                    )
                )
            ),
            "exact_one_sided_tail_probability": float(
                wall_independent_tail
            ),
        },
        "arbitrary_cross_condition_dependence_bounds": {
            "null_definition": (
                "Retain each condition's exact finite-source count "
                "distribution, but allow their joint dependence structure to "
                "be arbitrary. A linear program maximizes each observed-or-more "
                "tail over all joint distributions with those fixed marginals. "
                "This deliberately permits more dependence than the shared-seed "
                "design and does not rely on condition independence."
            ),
            "upper_z_quartile": upper_dependence_bound,
            "wall_identity_match": wall_dependence_bound,
            "interpretation_boundary": (
                "These sharp numerical maxima are conservative conditional "
                "reference bounds, not population-level p-values or estimates "
                "of the actual cross-condition dependence."
            ),
        },
        "conditions": condition_records,
        "interpretation_boundary": (
            "The factorized exact tails and arbitrary-dependence upper bounds "
            "measure extremeness relative to the stated finite-source "
            "randomization only. Shared bed and release seed, within-run "
            "trajectory dependence and the fixed design prevent their "
            "interpretation as population-level p-values."
        ),
    }


def z_percentile_threshold_sensitivity(
    events: pd.DataFrame,
    particles: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize a fixed grid of first-saved z-percentile cutoffs."""

    rows: list[dict[str, object]] = []
    for threshold in Z_PERCENTILE_SENSITIVITY_THRESHOLDS:
        selected_events = events["first_saved_z_percentile"] > threshold
        top = events["endpoint_nearest_top_lid"]
        expected_count = 0.0
        supplied_selected_count = 0
        for run_id, event_subset in events.groupby("run_id", sort=True):
            particle_subset = particles[particles["run_id"] == run_id]
            supplied_count = int(len(particle_subset))
            selected_count = int(
                (
                    particle_subset["first_saved_z_percentile"]
                    > threshold
                ).sum()
            )
            supplied_selected_count += selected_count
            expected_count += (
                len(event_subset) * selected_count / supplied_count
            )
        expected_fraction = expected_count / len(events)
        observed_count = int(selected_events.sum())
        rows.append(
            {
                "z_percentile_threshold": threshold,
                "reference_role": (
                    "primary_upper_quartile"
                    if threshold == 0.75
                    else "fixed_grid_sensitivity_only"
                ),
                "supplied_particle_count": int(len(particles)),
                "supplied_particle_count_above_threshold": (
                    supplied_selected_count
                ),
                "event_count": int(len(events)),
                "events_above_threshold": observed_count,
                "event_fraction_above_threshold": float(
                    observed_count / len(events)
                ),
                "finite_source_expected_event_count": float(expected_count),
                "finite_source_expected_event_fraction": float(
                    expected_fraction
                ),
                "event_enrichment": float(
                    (observed_count / len(events)) / expected_fraction
                ),
                "top_lid_event_count": int(top.sum()),
                "top_lid_events_above_threshold": int(
                    (selected_events & top).sum()
                ),
                "other_wall_event_count": int((~top).sum()),
                "other_wall_events_above_threshold": int(
                    (selected_events & ~top).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def analyze(
    event_path: Path,
    synthesis_provenance_path: Path,
    matrix_path: Path,
    out_dir: Path,
    *,
    case_root: Path,
) -> dict[str, object]:
    """Compare the first saved cross-section stratum with outlet direction."""

    events = pd.read_csv(event_path)
    provenance = json.loads(
        synthesis_provenance_path.read_text(encoding="utf-8")
    )
    matrix = pd.read_csv(matrix_path)
    required_events = {
        "run_id",
        "particle_id",
        "first_crossing_time_s",
        "first_crossing_upper_y_m",
        "first_crossing_upper_z_m",
        "first_crossing_nearest_confining_wall",
    }
    if not required_events.issubset(events):
        raise ValueError(
            f"Event table lacks {sorted(required_events.difference(events))}"
        )
    if (
        len(events) != 42
        or events[["run_id", "particle_id"]].duplicated().any()
        or events["particle_id"].nunique() != 42
        or float(events["first_crossing_time_s"].max()) > 0.04
    ):
        raise ValueError("Expected 42 unique formal first passages by 0.0400 s")
    if (
        provenance.get("case_count") != 35
        or not isinstance(provenance.get("cases"), dict)
    ):
        raise ValueError("Expected the complete 35-case synthesis provenance")
    source_run_ids = set(events["run_id"])
    if not source_run_ids.issubset(provenance["cases"]):
        raise ValueError("Event conditions are missing from synthesis provenance")
    matrix_rows = matrix.set_index("run_id")

    particle_frames: list[pd.DataFrame] = []
    source_records: list[dict[str, object]] = []
    reference_rows: list[dict[str, object]] = []
    domain_y_by_run: dict[str, float] = {}
    domain_z_by_run: dict[str, float] = {}
    bed_diameter_by_run: dict[str, float] = {}
    fine_diameter_by_run: dict[str, float] = {}
    for run_id in sorted(source_run_ids):
        case_record = provenance["cases"][run_id]
        path = case_root / run_id / "particle_first_passage.csv"
        digest = sha256(path)
        expected_digest = case_record["artifacts_sha256"][
            "particle_first_passage"
        ]
        if digest != expected_digest:
            raise ValueError(f"Particle-table digest mismatch: {path}")
        frame = pd.read_csv(
            path,
            usecols=[
                "particle_id",
                "first_observation_lag_upper_bound_s",
                "first_observed_y_m",
                "first_observed_z_m",
            ],
        )
        if (
            len(frame) != 3000
            or frame["particle_id"].duplicated().any()
            or frame[
                [
                    "first_observation_lag_upper_bound_s",
                    "first_observed_y_m",
                    "first_observed_z_m",
                ]
            ].isna().any().any()
        ):
            raise ValueError(f"Expected 3,000 unique first saved states: {run_id}")
        lag_values = sorted(
            float(value)
            for value in frame[
                "first_observation_lag_upper_bound_s"
            ].unique()
        )
        if lag_values != [0.00081]:
            raise ValueError(
                "Expected one common 0.00081 s first-observation lag bound: "
                f"{run_id} has {lag_values}"
            )
        row = matrix_rows.loc[run_id]
        domain_y_m = float(row["profile_domain_y_m"])
        domain_z_m = float(row["profile_domain_z_m"])
        bed_diameter_m = float(row["actual_bed_particle_diameter_m"])
        fine_diameter_m = float(row["actual_fine_particle_diameter_m"])
        if domain_y_m != 0.015 or domain_z_m != 0.0130721375589:
            raise ValueError(f"Unexpected physical cross-section: {run_id}")
        if bed_diameter_m != 0.001 or fine_diameter_m <= 0.0:
            raise ValueError(f"Unexpected particle diameters: {run_id}")
        domain_y_by_run[run_id] = domain_y_m
        domain_z_by_run[run_id] = domain_z_m
        bed_diameter_by_run[run_id] = bed_diameter_m
        fine_diameter_by_run[run_id] = fine_diameter_m

        frame["run_id"] = run_id
        frame["first_saved_y_percentile"] = frame["first_observed_y_m"].rank(
            method="average", pct=True
        )
        frame["first_saved_z_percentile"] = frame["first_observed_z_m"].rank(
            method="average", pct=True
        )
        frame["first_saved_nearest_wall"] = nearest_wall(
            frame, domain_y_m, domain_z_m
        )
        shares = frame["first_saved_nearest_wall"].value_counts(normalize=True)
        for wall in WALLS:
            reference_rows.append(
                {
                    "run_id": run_id,
                    "wall": wall,
                    "supplied_particle_count": int(
                        (frame["first_saved_nearest_wall"] == wall).sum()
                    ),
                    "supplied_fraction": float(shares.get(wall, 0.0)),
                    "domain_y_m": domain_y_m,
                    "domain_z_m": domain_z_m,
                }
            )
        particle_frames.append(frame)
        source_records.append(
            {
                "run_id": run_id,
                "path": str(path.resolve()),
                "rows": int(len(frame)),
                "sha256": digest,
                "first_observation_lag_unique_values_s": lag_values,
            }
        )

    particles = pd.concat(particle_frames, ignore_index=True)
    reference = pd.DataFrame(reference_rows)
    joined = events.merge(
        particles,
        on=["run_id", "particle_id"],
        how="left",
        validate="one_to_one",
    )
    if joined["first_saved_z_percentile"].isna().any():
        raise ValueError("A formal event lacks its first saved state")
    source_lag_values = sorted(
        float(value)
        for value in particles[
            "first_observation_lag_upper_bound_s"
        ].unique()
    )
    event_lag_values = sorted(
        float(value)
        for value in joined[
            "first_observation_lag_upper_bound_s"
        ].unique()
    )
    if source_lag_values != [0.00081] or event_lag_values != [0.00081]:
        raise ValueError(
            "Supplied particles and formal events must share the same "
            "0.00081 s first-observation lag bound"
        )
    joined["endpoint_nearest_top_lid"] = (
        joined["first_crossing_nearest_confining_wall"] == "z_high"
    )
    joined["first_saved_in_upper_z_quartile"] = (
        joined["first_saved_z_percentile"] > 0.75
    )
    joined["first_saved_wall_matches_endpoint_wall"] = (
        joined["first_saved_nearest_wall"]
        == joined["first_crossing_nearest_confining_wall"]
    )
    joined["first_to_crossing_delta_z_m"] = (
        joined["first_crossing_upper_z_m"] - joined["first_observed_z_m"]
    )
    crossing_surface_clearances = pd.DataFrame(
        {
            "y_low": (
                joined["first_crossing_upper_y_m"]
                - joined["first_crossing_particle_radius_m"]
            ),
            "y_high": (
                joined["run_id"].map(domain_y_by_run)
                - joined["first_crossing_upper_y_m"]
                - joined["first_crossing_particle_radius_m"]
            ),
            "z_low": (
                joined["first_crossing_upper_z_m"]
                - joined["first_crossing_particle_radius_m"]
            ),
            "z_high": (
                joined["run_id"].map(domain_z_by_run)
                - joined["first_crossing_upper_z_m"]
                - joined["first_crossing_particle_radius_m"]
            ),
        },
        index=joined.index,
    )
    if (crossing_surface_clearances < 0.0).any().any():
        raise ValueError("A crossing particle surface lies outside the cross-section")
    crossing_order = np.argsort(
        crossing_surface_clearances.to_numpy(), axis=1
    )
    wall_labels = np.asarray(WALLS)
    calculated_nearest = wall_labels[crossing_order[:, 0]]
    if not np.array_equal(
        calculated_nearest,
        joined["first_crossing_nearest_confining_wall"].to_numpy(),
    ):
        raise ValueError("Stored nearest-wall labels disagree with four-wall distances")
    joined["first_crossing_second_nearest_confining_wall"] = wall_labels[
        crossing_order[:, 1]
    ]
    ordered_crossing_clearances = np.take_along_axis(
        crossing_surface_clearances.to_numpy(), crossing_order, axis=1
    )
    joined["first_crossing_wall_classification_margin_m"] = (
        ordered_crossing_clearances[:, 1]
        - ordered_crossing_clearances[:, 0]
    )
    joined["first_crossing_wall_classification_margin_over_dp"] = (
        joined["first_crossing_wall_classification_margin_m"]
        / joined["run_id"].map(bed_diameter_by_run)
    )
    joined["first_saved_top_lid_surface_clearance_m"] = (
        joined["run_id"].map(domain_z_by_run)
        - joined["first_observed_z_m"]
        - joined["first_crossing_particle_radius_m"]
    )
    joined["first_crossing_top_lid_surface_clearance_m"] = (
        joined["run_id"].map(domain_z_by_run)
        - joined["first_crossing_upper_z_m"]
        - joined["first_crossing_particle_radius_m"]
    )
    if (
        joined[
            [
                "first_saved_top_lid_surface_clearance_m",
                "first_crossing_top_lid_surface_clearance_m",
            ]
        ]
        < 0.0
    ).any().any():
        raise ValueError("A top-lid surface clearance is negative")
    joined["top_lid_clearance_contraction_m"] = (
        joined["first_saved_top_lid_surface_clearance_m"]
        - joined["first_crossing_top_lid_surface_clearance_m"]
    )
    joined["top_lid_clearance_contraction_over_dp"] = (
        joined["top_lid_clearance_contraction_m"]
        / joined["run_id"].map(bed_diameter_by_run)
    )
    joined["first_saved_top_lid_clearance_over_dp"] = (
        joined["first_saved_top_lid_surface_clearance_m"]
        / joined["run_id"].map(bed_diameter_by_run)
    )
    joined["first_crossing_top_lid_clearance_over_dp"] = (
        joined["first_crossing_top_lid_surface_clearance_m"]
        / joined["run_id"].map(bed_diameter_by_run)
    )
    joined["top_lid_clearance_fractional_reduction"] = (
        joined["top_lid_clearance_contraction_m"]
        / joined["first_saved_top_lid_surface_clearance_m"]
    )
    joined["moved_closer_to_top_lid"] = (
        joined["top_lid_clearance_contraction_m"] > 0.0
    )
    expected_event_radii = (
        joined["run_id"].map(fine_diameter_by_run) / 2.0
    )
    if not np.allclose(
        joined["first_crossing_particle_radius_m"],
        expected_event_radii,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise ValueError("Event radii disagree with the formal matrix")
    endpoint_reference = reference.rename(
        columns={
            "wall": "first_crossing_nearest_confining_wall",
            "supplied_fraction": "expected_endpoint_wall_match_fraction",
        }
    )[
        [
            "run_id",
            "first_crossing_nearest_confining_wall",
            "expected_endpoint_wall_match_fraction",
        ]
    ]
    joined = joined.merge(
        endpoint_reference,
        on=["run_id", "first_crossing_nearest_confining_wall"],
        how="left",
        validate="many_to_one",
    )

    condition_rows: list[dict[str, object]] = []
    for run_id, subset in joined.groupby("run_id", sort=True):
        top = subset[subset["endpoint_nearest_top_lid"]]
        other = subset[~subset["endpoint_nearest_top_lid"]]
        condition_rows.append(
            {
                "run_id": run_id,
                "formal_event_count": int(len(subset)),
                "events_from_upper_z_quartile": int(
                    subset["first_saved_in_upper_z_quartile"].sum()
                ),
                "top_lid_event_count": int(len(top)),
                "top_lid_events_from_upper_z_quartile": int(
                    top["first_saved_in_upper_z_quartile"].sum()
                ),
                "other_wall_event_count": int(len(other)),
                "other_wall_events_from_upper_z_quartile": int(
                    other["first_saved_in_upper_z_quartile"].sum()
                ),
                "first_saved_wall_matches_endpoint_count": int(
                    subset["first_saved_wall_matches_endpoint_wall"].sum()
                ),
                "expected_wall_match_count": float(
                    subset["expected_endpoint_wall_match_fraction"].sum()
                ),
                "top_lid_events_moved_closer_count": int(
                    top["moved_closer_to_top_lid"].sum()
                ),
                "top_lid_first_saved_clearance_median_over_dp": (
                    float(top["first_saved_top_lid_clearance_over_dp"].median())
                    if len(top)
                    else float("nan")
                ),
                "top_lid_first_crossing_clearance_median_over_dp": (
                    float(
                        top[
                            "first_crossing_top_lid_clearance_over_dp"
                        ].median()
                    )
                    if len(top)
                    else float("nan")
                ),
                "top_lid_clearance_contraction_median_over_dp": (
                    float(top["top_lid_clearance_contraction_over_dp"].median())
                    if len(top)
                    else float("nan")
                ),
            }
        )
    conditions = pd.DataFrame(condition_rows)

    loro_rows: list[dict[str, object]] = []
    for omitted in sorted(joined["run_id"].unique()):
        retained = joined[joined["run_id"] != omitted]
        retained_top = retained[retained["endpoint_nearest_top_lid"]]
        retained_other = retained[~retained["endpoint_nearest_top_lid"]]
        upper_fraction = float(
            retained["first_saved_in_upper_z_quartile"].mean()
        )
        wall_match_fraction = float(
            retained["first_saved_wall_matches_endpoint_wall"].mean()
        )
        expected_wall_match_fraction = float(
            retained["expected_endpoint_wall_match_fraction"].mean()
        )
        loro_rows.append(
            {
                "omitted_run_id": omitted,
                "retained_event_count": int(len(retained)),
                "upper_z_quartile_event_fraction": upper_fraction,
                "upper_z_quartile_enrichment": upper_fraction / 0.25,
                "top_lid_upper_quartile_fraction": float(
                    retained_top["first_saved_in_upper_z_quartile"].mean()
                ),
                "other_wall_upper_quartile_fraction": float(
                    retained_other["first_saved_in_upper_z_quartile"].mean()
                ),
                "top_minus_other_upper_quartile_fraction": float(
                    retained_top["first_saved_in_upper_z_quartile"].mean()
                    - retained_other["first_saved_in_upper_z_quartile"].mean()
                ),
                "wall_identity_match_fraction": wall_match_fraction,
                "expected_wall_identity_match_fraction": (
                    expected_wall_match_fraction
                ),
                "wall_identity_match_enrichment": (
                    wall_match_fraction / expected_wall_match_fraction
                ),
                "top_lid_moved_closer_fraction": float(
                    retained_top["moved_closer_to_top_lid"].mean()
                ),
                "top_lid_clearance_contraction_median_over_dp": float(
                    retained_top[
                        "top_lid_clearance_contraction_over_dp"
                    ].median()
                ),
            }
        )
    loro = pd.DataFrame(loro_rows)

    top = joined[joined["endpoint_nearest_top_lid"]]
    other = joined[~joined["endpoint_nearest_top_lid"]]
    wall_margin_sensitivity = []
    for threshold in WALL_CLASSIFICATION_MARGIN_THRESHOLDS_OVER_DP:
        retained = joined[
            joined["first_crossing_wall_classification_margin_over_dp"]
            >= threshold
        ]
        retained_top_count = int(
            retained["endpoint_nearest_top_lid"].sum()
        )
        wall_margin_sensitivity.append(
            {
                "minimum_first_minus_second_wall_margin_over_dp": threshold,
                "retained_event_count": int(len(retained)),
                "retained_top_lid_event_count": retained_top_count,
                "retained_top_lid_fraction": (
                    retained_top_count / len(retained)
                    if len(retained)
                    else float("nan")
                ),
            }
        )
    crossing_time_quartiles = top["first_crossing_time_s"].quantile(
        [0.25, 0.50, 0.75]
    )
    earliest_time_stratum = top[
        top["first_crossing_time_s"] <= crossing_time_quartiles.loc[0.25]
    ]
    latest_time_stratum = top[
        top["first_crossing_time_s"] >= crossing_time_quartiles.loc[0.75]
    ]
    at_or_before_median_time = top[
        top["first_crossing_time_s"] <= crossing_time_quartiles.loc[0.50]
    ]
    after_median_time = top[
        top["first_crossing_time_s"] > crossing_time_quartiles.loc[0.50]
    ]
    largest_top_lid_condition = str(top["run_id"].value_counts().idxmax())
    largest_condition_top = top[top["run_id"] == largest_top_lid_condition]
    largest_condition_time_quartiles = largest_condition_top[
        "first_crossing_time_s"
    ].quantile([0.25, 0.50, 0.75])
    largest_condition_earliest = largest_condition_top[
        largest_condition_top["first_crossing_time_s"]
        <= largest_condition_time_quartiles.loc[0.25]
    ]
    largest_condition_latest = largest_condition_top[
        largest_condition_top["first_crossing_time_s"]
        >= largest_condition_time_quartiles.loc[0.75]
    ]
    observed_wall_match_fraction = float(
        joined["first_saved_wall_matches_endpoint_wall"].mean()
    )
    expected_wall_match_fraction = float(
        joined["expected_endpoint_wall_match_fraction"].mean()
    )
    finite_source_randomization = finite_source_randomization_reference(
        joined, particles, reference
    )
    threshold_sensitivity = z_percentile_threshold_sensitivity(
        joined, particles
    )
    primary_threshold = threshold_sensitivity[
        threshold_sensitivity["z_percentile_threshold"] == 0.75
    ].iloc[0]
    half_to_quartile = threshold_sensitivity[
        threshold_sensitivity["z_percentile_threshold"].between(
            0.50, 0.75
        )
    ]
    threshold_0p80 = threshold_sensitivity[
        threshold_sensitivity["z_percentile_threshold"] == 0.80
    ].iloc[0]
    if (
        int(primary_threshold["events_above_threshold"])
        != int(joined["first_saved_in_upper_z_quartile"].sum())
    ):
        raise ValueError("Primary upper-quartile row disagrees with event table")
    top_condition_rows = conditions[conditions["top_lid_event_count"] > 0]

    out_dir.mkdir(parents=True, exist_ok=True)
    event_output = out_dir / "open_outlet_release_position_memory_events.csv"
    condition_output = (
        out_dir / "open_outlet_release_position_memory_conditions.csv"
    )
    reference_output = (
        out_dir / "open_outlet_release_position_memory_wall_reference.csv"
    )
    loro_output = out_dir / "open_outlet_release_position_memory_loro.csv"
    threshold_output = (
        out_dir
        / "open_outlet_release_position_memory_threshold_sensitivity.csv"
    )
    joined.sort_values(["run_id", "particle_id"]).to_csv(event_output, index=False)
    conditions.to_csv(condition_output, index=False)
    reference.sort_values(["run_id", "wall"]).to_csv(reference_output, index=False)
    loro.to_csv(loro_output, index=False)
    threshold_sensitivity.to_csv(threshold_output, index=False)

    outputs = {
        "events": (event_output, len(joined)),
        "conditions": (condition_output, len(conditions)),
        "wall_reference": (reference_output, len(reference)),
        "leave_one_condition_out": (loro_output, len(loro)),
        "z_percentile_threshold_sensitivity": (
            threshold_output,
            len(threshold_sensitivity),
        ),
    }
    result = {
        "schema_version": 9,
        "status": "complete_first_saved_cross_section_memory",
        "scope": (
            "The 42 formal baseline first passages by 0.0400 s. First-state "
            "percentiles are defined separately within all 3,000 supplied "
            "particles of each crossing condition."
        ),
        "first_state_definition": (
            "The first saved particle state, no later than 0.00081 s after "
            "insertion. It is the closest available release-position proxy, "
            "not the exact insertion coordinate."
        ),
        "formal_event_count": int(len(joined)),
        "formal_event_unique_particle_id_count": int(
            joined["particle_id"].nunique()
        ),
        "condition_count": int(joined["run_id"].nunique()),
        "source_particle_row_count": int(len(particles)),
        "source_unique_particle_ids_across_conditions": int(
            particles["particle_id"].nunique()
        ),
        "first_observation_lag_upper_bound_s": float(
            particles["first_observation_lag_upper_bound_s"].max()
        ),
        "source_first_observation_lag_unique_values_s": source_lag_values,
        "event_first_observation_lag_unique_values_s": event_lag_values,
        "all_source_and_event_particles_share_first_observation_lag_bound": True,
        "first_observation_lag_interpretation": (
            "All 21,000 supplied-particle rows and all 42 formal events share "
            "the same 0.00081 s upper-bound first-frame lag. Unequal "
            "first-observation age therefore cannot explain the comparison, "
            "although the first saved positions remain release-position "
            "proxies rather than exact insertion coordinates."
        ),
        "events_from_upper_z_quartile": int(
            joined["first_saved_in_upper_z_quartile"].sum()
        ),
        "event_upper_z_quartile_fraction": float(
            joined["first_saved_in_upper_z_quartile"].mean()
        ),
        "reference_upper_z_quartile_fraction": 0.25,
        "event_upper_z_quartile_enrichment": float(
            joined["first_saved_in_upper_z_quartile"].mean() / 0.25
        ),
        "leave_one_condition_out_upper_z_quartile_enrichment_min": float(
            loro["upper_z_quartile_enrichment"].min()
        ),
        "leave_one_condition_out_upper_z_quartile_enrichment_max": float(
            loro["upper_z_quartile_enrichment"].max()
        ),
        "top_lid_event_count": int(len(top)),
        "top_lid_events_from_upper_z_quartile": int(
            top["first_saved_in_upper_z_quartile"].sum()
        ),
        "top_lid_first_saved_z_percentile_median": float(
            top["first_saved_z_percentile"].median()
        ),
        "top_lid_first_saved_z_percentile_range": [
            float(top["first_saved_z_percentile"].min()),
            float(top["first_saved_z_percentile"].max()),
        ],
        "other_wall_event_count": int(len(other)),
        "other_wall_events_from_upper_z_quartile": int(
            other["first_saved_in_upper_z_quartile"].sum()
        ),
        "other_wall_first_saved_z_percentile_median": float(
            other["first_saved_z_percentile"].median()
        ),
        "top_minus_other_upper_quartile_fraction": float(
            top["first_saved_in_upper_z_quartile"].mean()
            - other["first_saved_in_upper_z_quartile"].mean()
        ),
        "leave_one_condition_out_top_minus_other_fraction_min": float(
            loro["top_minus_other_upper_quartile_fraction"].min()
        ),
        "leave_one_condition_out_top_minus_other_fraction_max": float(
            loro["top_minus_other_upper_quartile_fraction"].max()
        ),
        "z_percentile_threshold_sensitivity": {
            "thresholds": list(Z_PERCENTILE_SENSITIVITY_THRESHOLDS),
            "primary_inference_threshold": 0.75,
            "secondary_thresholds_are_sensitivity_only": True,
            "event_count_invariant_from_0p50_through_0p75": bool(
                half_to_quartile["events_above_threshold"].nunique() == 1
            ),
            "events_above_each_threshold_0p50_through_0p75": int(
                half_to_quartile["events_above_threshold"].iloc[0]
            ),
            "events_above_0p80": int(
                threshold_0p80["events_above_threshold"]
            ),
            "top_lid_events_above_0p80": int(
                threshold_0p80["top_lid_events_above_threshold"]
            ),
            "interpretation": (
                "The upper-cross-section concentration is not created by the "
                "0.75 cutoff: the same 35 of 42 events exceed every fixed "
                "threshold from 0.50 through 0.75, and 34 of 42 exceed 0.80, "
                "including all 30 top-lid events. Only the 0.75 upper-quartile "
                "row receives the finite-source tail calculation; the other "
                "rows are descriptive cutoff-sensitivity checks."
            ),
        },
        "wall_classification_margin_sensitivity": {
            "margin_definition": (
                "Difference between the second-smallest and smallest particle-"
                "surface clearance to the four physical transverse walls at "
                "the first saved post-crossing state, normalized by bed-particle "
                "diameter."
            ),
            "top_lid_margin_median_over_dp": float(
                top[
                    "first_crossing_wall_classification_margin_over_dp"
                ].median()
            ),
            "top_lid_margin_quartiles_over_dp": [
                float(
                    top[
                        "first_crossing_wall_classification_margin_over_dp"
                    ].quantile(0.25)
                ),
                float(
                    top[
                        "first_crossing_wall_classification_margin_over_dp"
                    ].quantile(0.75)
                ),
            ],
            "threshold_rows": wall_margin_sensitivity,
            "interpretation": (
                "Removing near-tie wall assignments strengthens rather than "
                "weakens the directional result: the top-lid share is 24/31 "
                "after requiring a 0.10-dp margin and 23/27 after requiring a "
                "0.25-dp margin, compared with 30/42 without exclusion."
            ),
        },
        "crossing_time_stratification": {
            "scope": (
                "Descriptive stratification of the 30 top-lid events by their "
                "first-passage time. Quantile thresholds retain all tied events "
                "and are not treated as independent-event significance tests."
            ),
            "crossing_time_quartiles_s": [
                float(crossing_time_quartiles.loc[0.25]),
                float(crossing_time_quartiles.loc[0.50]),
                float(crossing_time_quartiles.loc[0.75]),
            ],
            "earliest_quartile_inclusive": {
                "maximum_crossing_time_s": float(
                    crossing_time_quartiles.loc[0.25]
                ),
                "event_count": int(len(earliest_time_stratum)),
                "events_moved_closer": int(
                    earliest_time_stratum["moved_closer_to_top_lid"].sum()
                ),
            },
            "latest_quartile_inclusive": {
                "minimum_crossing_time_s": float(
                    crossing_time_quartiles.loc[0.75]
                ),
                "event_count": int(len(latest_time_stratum)),
                "events_moved_closer": int(
                    latest_time_stratum["moved_closer_to_top_lid"].sum()
                ),
            },
            "at_or_before_median": {
                "event_count": int(len(at_or_before_median_time)),
                "events_moved_closer": int(
                    at_or_before_median_time["moved_closer_to_top_lid"].sum()
                ),
            },
            "after_median": {
                "event_count": int(len(after_median_time)),
                "events_moved_closer": int(
                    after_median_time["moved_closer_to_top_lid"].sum()
                ),
            },
            "crossing_time_vs_fractional_reduction_spearman_rho": float(
                top["first_crossing_time_s"].corr(
                    top["top_lid_clearance_fractional_reduction"],
                    method="spearman",
                )
            ),
            "largest_contributing_condition": {
                "run_id": largest_top_lid_condition,
                "event_count": int(len(largest_condition_top)),
                "crossing_time_quartiles_s": [
                    float(largest_condition_time_quartiles.loc[0.25]),
                    float(largest_condition_time_quartiles.loc[0.50]),
                    float(largest_condition_time_quartiles.loc[0.75]),
                ],
                "earliest_quartile_inclusive_event_count": int(
                    len(largest_condition_earliest)
                ),
                "earliest_quartile_inclusive_events_moved_closer": int(
                    largest_condition_earliest[
                        "moved_closer_to_top_lid"
                    ].sum()
                ),
                "latest_quartile_inclusive_event_count": int(
                    len(largest_condition_latest)
                ),
                "latest_quartile_inclusive_events_moved_closer": int(
                    largest_condition_latest[
                        "moved_closer_to_top_lid"
                    ].sum()
                ),
            },
            "interpretation": (
                "Focusing is not confined to late first passages: all 8 events "
                "in the inclusive earliest crossing-time quartile moved closer "
                "to the lid, compared with 9 of 10 in the inclusive latest "
                "quartile. The largest contributing condition independently "
                "retains 5/5 and 6/7 in its corresponding time strata."
            ),
        },
        "top_lid_clearance_focusing": {
            "top_lid_event_count": int(len(top)),
            "events_moved_closer_to_top_lid": int(
                top["moved_closer_to_top_lid"].sum()
            ),
            "events_moved_closer_fraction": float(
                top["moved_closer_to_top_lid"].mean()
            ),
            "first_saved_top_lid_clearance_median_over_dp": float(
                top["first_saved_top_lid_clearance_over_dp"].median()
            ),
            "first_crossing_top_lid_clearance_median_over_dp": float(
                top["first_crossing_top_lid_clearance_over_dp"].median()
            ),
            "first_crossing_top_lid_clearance_quartiles_over_dp": [
                float(
                    top["first_crossing_top_lid_clearance_over_dp"].quantile(
                        0.25
                    )
                ),
                float(
                    top["first_crossing_top_lid_clearance_over_dp"].quantile(
                        0.75
                    )
                ),
            ],
            "first_crossing_within_0p25dp_of_top_lid": int(
                (
                    top["first_crossing_top_lid_clearance_over_dp"] <= 0.25
                ).sum()
            ),
            "first_crossing_within_0p5dp_of_top_lid": int(
                (
                    top["first_crossing_top_lid_clearance_over_dp"] <= 0.5
                ).sum()
            ),
            "first_crossing_within_1dp_of_top_lid": int(
                (
                    top["first_crossing_top_lid_clearance_over_dp"] <= 1.0
                ).sum()
            ),
            "paired_clearance_contraction_median_over_dp": float(
                top["top_lid_clearance_contraction_over_dp"].median()
            ),
            "paired_clearance_contraction_quartiles_over_dp": [
                float(
                    top["top_lid_clearance_contraction_over_dp"].quantile(0.25)
                ),
                float(
                    top["top_lid_clearance_contraction_over_dp"].quantile(0.75)
                ),
            ],
            "paired_clearance_fractional_reduction_median": float(
                top["top_lid_clearance_fractional_reduction"].median()
            ),
            "conditions_with_top_lid_event": int(len(top_condition_rows)),
            "conditions_with_majority_moving_closer": int(
                (
                    top_condition_rows[
                        "top_lid_events_moved_closer_count"
                    ]
                    / top_condition_rows["top_lid_event_count"]
                    > 0.5
                ).sum()
            ),
            "leave_one_condition_out_moved_closer_fraction_range": [
                float(loro["top_lid_moved_closer_fraction"].min()),
                float(loro["top_lid_moved_closer_fraction"].max()),
            ],
            "leave_one_condition_out_contraction_median_over_dp_range": [
                float(
                    loro[
                        "top_lid_clearance_contraction_median_over_dp"
                    ].min()
                ),
                float(
                    loro[
                        "top_lid_clearance_contraction_median_over_dp"
                    ].max()
                ),
            ],
            "interpretation_boundary": (
                "This paired saved-frame comparison directly supports "
                "a decrease in top-lid clearance between the first available "
                "post-insertion state and the first saved post-crossing state. "
                "Because the subset is defined by the nearest wall at the "
                "outlet, this is an endpoint-conditioned descriptive measure, "
                "not by itself a lid-specific focusing test. It does not "
                "reconstruct continuous wall following, force histories, or "
                "motion before the first frame."
            ),
        },
        "wall_identity_match_count": int(
            joined["first_saved_wall_matches_endpoint_wall"].sum()
        ),
        "wall_identity_match_fraction": observed_wall_match_fraction,
        "expected_wall_identity_match_count": float(
            joined["expected_endpoint_wall_match_fraction"].sum()
        ),
        "expected_wall_identity_match_fraction": expected_wall_match_fraction,
        "wall_identity_match_enrichment": (
            observed_wall_match_fraction / expected_wall_match_fraction
        ),
        "leave_one_condition_out_wall_identity_enrichment_min": float(
            loro["wall_identity_match_enrichment"].min()
        ),
        "leave_one_condition_out_wall_identity_enrichment_max": float(
            loro["wall_identity_match_enrichment"].max()
        ),
        "finite_source_randomization": finite_source_randomization,
        "event_table_sha256": sha256(event_path),
        "synthesis_provenance_sha256": sha256(synthesis_provenance_path),
        "matrix_sha256": sha256(matrix_path),
        "particle_first_passage_sources": source_records,
        "outputs": {
            name: {
                "path": str(path.resolve()),
                "rows": int(rows),
                "sha256": sha256(path),
            }
            for name, (path, rows) in outputs.items()
        },
        "interpretation": (
            "Finite-window first passage strongly selected the initially upper "
            "cross-section stratum, and outlet-wall identity usually retained "
            "the first saved nearest-wall identity. The z-high result is therefore "
            "best interpreted as release-position memory with a persistent "
            "bed-scale near-lid pathway, not as a bed-generated universal wall "
            "channel. "
            "Exact finite-source randomization tails quantify how extreme the "
            "two selections are under fixed within-condition event counts and "
            "endpoint-wall compositions. Sharp upper bounds that allow arbitrary "
            "cross-condition dependence remain small and remove any need to "
            "treat the shared-seed conditions as independent. "
            "All supplied-particle rows and all formal events share the same "
            "first-frame lag bound, so unequal first-observation age cannot "
            "generate the reported selection. A fixed 0.50--0.95 percentile "
            "grid also shows that the upper-position result is not an artifact "
            "of selecting the 0.75 cutoff; only the pre-existing upper-quartile "
            "row is assigned a finite-source tail reference. Among the 30 "
            "top-lid events, paired top-surface clearances decrease for 28 and "
            "their median falls from 0.780 to 0.147 bed diameters; 22 are "
            "within 0.25 bed diameters and 26 within 0.5 bed diameters at the "
            "first saved post-crossing frame. The paired-contraction "
            "interquartile range is 0.463--1.087 bed diameters, showing that "
            "the clearance change is distributed across the event set rather "
            "than created by a few extremes. Because the event subset is "
            "defined by its endpoint wall, a wall-resolved endpoint control is "
            "required before assigning lid-specific focusing, and no continuous "
            "wall-contact trajectory is implied. "
            "The same release seed and bed are shared across conditions, and the "
            "analysis does not establish a population-level probability law."
        ),
    }
    result_path = out_dir / "open_outlet_release_position_memory.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    """Parse evidence paths."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-table", type=Path, required=True)
    parser.add_argument("--synthesis-provenance", type=Path, required=True)
    parser.add_argument("--matrix-table", type=Path, required=True)
    parser.add_argument("--case-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Run the release-position memory analysis."""

    args = parse_args()
    result = analyze(
        args.event_table.resolve(),
        args.synthesis_provenance.resolve(),
        args.matrix_table.resolve(),
        args.out.resolve(),
        case_root=args.case_root.resolve(),
    )
    print(
        "RELEASE_POSITION_MEMORY_COMPLETE "
        f"upper={result['events_from_upper_z_quartile']}/42 "
        f"wall_match={result['wall_identity_match_count']}/42"
    )


if __name__ == "__main__":
    main()
