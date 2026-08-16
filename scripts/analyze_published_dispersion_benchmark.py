#!/usr/bin/env python3
"""Analyze the published gravity-fed packed-bed dispersion benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RING_REPORTED_RADII_M = np.asarray(
    [0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050]
)
RING_PRIMARY_EDGES_M = np.concatenate([[0.0], RING_REPORTED_RADII_M])
RING_CENTERED_EDGES_M = np.concatenate(
    [
        [0.0],
        0.5 * (RING_REPORTED_RADII_M[:-1] + RING_REPORTED_RADII_M[1:]),
        [RING_REPORTED_RADII_M[-1]],
    ]
)
THERMO_ATOMS_RE = re.compile(r"(?m)^\s*(\d+)\s+(\d+)\s+[-+0-9.eE]+")
INSERTION_STEP_RE = re.compile(
    r"inserted\s+\d+\s+particle templates.*?at step\s+(\d+).*?"
    r"a total of\s+(\d+)\s+particle templates",
    re.IGNORECASE | re.DOTALL,
)
FATAL_RE = re.compile(r"Lost atoms|ERROR:|MPI_ABORT|Segmentation fault|\bKilled\b", re.IGNORECASE)
BENCHMARK_DT_S = 1.0e-8
FINE_RADIUS_M = 0.00025
FINE_DENSITY_KG_M3 = 3950.0
TARGET_EXPERIMENTAL_MASS_RATE_KG_S = 0.015
PUBLISHED_SOURCE_PARTICLE_COUNT = 60000
BED_MODE_COMPARISON_PARTICLE_COUNT = 6000
PARTICLE_RATE_RE = re.compile(r"\bparticlerate\s+([-+0-9.eE]+)\s+insert_every")
RADIAL_EVOLUTION_FRACTIONS = tuple(round(0.025 * index, 3) for index in range(1, 41))


def json_compatible(value: object) -> object:
    """Convert NumPy/Pandas scalars and non-finite floats to strict JSON values."""
    if isinstance(value, dict):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    if isinstance(value, np.ndarray):
        return [json_compatible(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return json_compatible(value.item())
    if value is pd.NA:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def strict_json_dumps(value: object) -> str:
    """Serialize one result payload without non-standard NaN or Infinity tokens."""
    return json.dumps(json_compatible(value), indent=2, allow_nan=False)


def requested_particle_rate(case_dir: Path) -> float:
    """Read the requested particle feed rate from a benchmark input."""
    input_path = case_dir / "in.dispersion"
    if not input_path.is_file():
        return float("nan")
    match = PARTICLE_RATE_RE.search(input_path.read_text(encoding="utf-8"))
    return float("nan") if match is None else float(match.group(1))


def parse_args() -> argparse.Namespace:
    """Parse case manifest, experimental profile, and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Generated benchmark manifest CSV.")
    parser.add_argument("--experiment", required=True, help="Digitized experimental profile CSV.")
    parser.add_argument(
        "--published-calculation",
        help=(
            "Separately digitized source-paper calculation profile. When omitted, "
            "the analyzer uses kikuchi2015_digitized_calculation_profile.csv beside "
            "the experimental profile if that file exists."
        ),
    )
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument(
        "--run-id",
        help=(
            "Analyze one declared case without requiring the remaining sensitivity "
            "matrix to have started. Single-case output is explicitly preliminary "
            "when the selected trajectory is incomplete."
        ),
    )
    parser.add_argument(
        "--required-postfeed-s",
        type=float,
        default=0.8,
        help="Minimum realized observation time after the declared feed completes.",
    )
    parser.add_argument(
        "--source-bed-mode",
        choices=("frozen", "dynamic"),
        default="dynamic",
        help=(
            "Bed mode used for source-count agreement and sample-size "
            "convergence. Dynamic is primary because the source DEM integrates its bed."
        ),
    )
    parser.add_argument(
        "--comparison-mode",
        choices=("formal", "bounded"),
        default="formal",
        help=(
            "Use formal for terminal source-count comparison or bounded when the "
            "predeclared observation cap is reached before terminal collection."
        ),
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=2000,
        help="Particle-level resamples for single-case radial-shape uncertainty.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260715,
        help="Random seed for reproducible single-case bootstrap intervals.",
    )
    return parser.parse_args()


def select_manifest_cases(manifest: pd.DataFrame, run_id: str | None) -> pd.DataFrame:
    """Return the full manifest or exactly one requested declared case."""
    if run_id is None:
        return manifest.copy()
    if "run_id" not in manifest:
        raise ValueError("Manifest lacks required run_id column.")
    selected = manifest.loc[manifest["run_id"].astype(str) == run_id].copy()
    if len(selected) != 1:
        raise ValueError(f"Expected one declared run_id={run_id!r}, found {len(selected)}")
    return selected


def source_count_series_mask(
    manifest: pd.DataFrame,
    bed_mode: str,
    bed_seed: int = 401,
    restitution: float = 0.5,
    characteristic_velocity_m_s: float = 1.0,
) -> pd.Series:
    """Select one explicitly declared source-count convergence series."""
    if bed_mode not in {"frozen", "dynamic"}:
        raise ValueError(f"Unsupported source-count bed mode: {bed_mode}")
    required = {
        "bed_seed",
        "restitution",
        "characteristic_velocity_m_s",
        "bed_mode",
    }
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest lacks source-count columns: {sorted(missing)}")
    return (
        (manifest["bed_seed"] == bed_seed)
        & np.isclose(manifest["restitution"], restitution)
        & np.isclose(
            manifest["characteristic_velocity_m_s"],
            characteristic_velocity_m_s,
        )
        & (manifest["bed_mode"] == bed_mode)
    )


def post_feed_state(
    inserted: int,
    target: int,
    final_step: int | None,
    insertion_final_step: int | None,
    required_postfeed_s: float,
) -> tuple[bool, float, bool]:
    """Return feed completion, realized post-feed time, and window completion."""
    if target <= 0 or required_postfeed_s < 0.0:
        raise ValueError("Target count must be positive and required time nonnegative.")
    feed_complete = inserted == target
    if (
        not feed_complete
        or final_step is None
        or insertion_final_step is None
        or final_step < insertion_final_step
    ):
        return feed_complete, float("nan"), False
    elapsed = (final_step - insertion_final_step) * BENCHMARK_DT_S
    return feed_complete, elapsed, elapsed >= required_postfeed_s


def read_fine_dump(path: Path) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read timestep, IDs, and Cartesian coordinates from a fine-particle dump."""
    timestep: int | None = None
    columns: list[str] | None = None
    rows: list[list[str]] = []
    with path.open("r", encoding="utf-8") as handle:
        iterator = iter(handle)
        for line in iterator:
            if line.startswith("ITEM: TIMESTEP"):
                timestep = int(next(iterator).strip())
            elif line.startswith("ITEM: ATOMS"):
                columns = line.split()[2:]
                rows = [entry.split() for entry in iterator if entry.strip()]
                break
    if timestep is None or columns is None:
        raise ValueError(f"Incomplete dump header: {path}")
    required = {"id", "x", "y", "z"}
    missing = required.difference(columns)
    if missing:
        raise ValueError(f"Dump {path} lacks columns: {sorted(missing)}")
    index = {name: columns.index(name) for name in required}
    ids = np.asarray([int(float(row[index["id"]])) for row in rows], dtype=np.int64)
    x = np.asarray([float(row[index["x"]]) for row in rows], dtype=float)
    y = np.asarray([float(row[index["y"]]) for row in rows], dtype=float)
    z = np.asarray([float(row[index["z"]]) for row in rows], dtype=float)
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Dump {path} contains duplicate particle IDs.")
    if not np.isfinite(np.column_stack((x, y, z))).all():
        raise ValueError(f"Dump {path} contains non-finite particle coordinates.")
    return timestep, ids, x, y, z


def read_dump_timestep(path: Path) -> int:
    """Read only the timestep header without scanning particle rows."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("ITEM: TIMESTEP"):
                return int(next(handle).strip())
    raise ValueError(f"Missing timestep header: {path}")


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unique_fine_dump_paths(case_dir: Path) -> list[Path]:
    """Return one verified fine-particle dump per timestep.

    Byte-identical duplicate files are collapsed deterministically. Different
    files claiming the same timestep are rejected because their order would
    otherwise alter first-passage trajectories silently.
    """
    by_timestep: dict[int, list[Path]] = {}
    for path in sorted(case_dir.glob("*_fine_*.dump"), key=lambda item: item.name):
        by_timestep.setdefault(read_dump_timestep(path), []).append(path)

    unique_paths: list[Path] = []
    for timestep in sorted(by_timestep):
        candidates = by_timestep[timestep]
        reference = candidates[0]
        if len(candidates) > 1:
            reference_size = reference.stat().st_size
            reference_hash = file_sha256(reference)
            for candidate in candidates[1:]:
                if (
                    candidate.stat().st_size != reference_size
                    or file_sha256(candidate) != reference_hash
                ):
                    names = ", ".join(path.name for path in candidates)
                    raise ValueError(
                        f"Conflicting fine-particle dumps at timestep {timestep}: {names}"
                    )
        unique_paths.append(reference)
    return unique_paths


def bed_metrics_from_dump(path: Path, cylinder_radius_m: float = 0.05) -> dict[str, float | int]:
    """Compute bed height, bulk packing fraction, and residual RMS speed."""
    timestep: int | None = None
    columns: list[str] | None = None
    rows: list[list[str]] = []
    with path.open("r", encoding="utf-8") as handle:
        iterator = iter(handle)
        for line in iterator:
            if line.startswith("ITEM: TIMESTEP"):
                timestep = int(next(iterator).strip())
            elif line.startswith("ITEM: ATOMS"):
                columns = line.split()[2:]
                rows = [entry.split() for entry in iterator if entry.strip()]
                break
    required = {"z", "vx", "vy", "vz", "radius"}
    if timestep is None or columns is None or required.difference(columns):
        raise ValueError(f"Incomplete bed dump: {path}")
    index = {name: columns.index(name) for name in required}
    z = np.asarray([float(row[index["z"]]) for row in rows], dtype=float)
    radius = np.asarray([float(row[index["radius"]]) for row in rows], dtype=float)
    velocity = np.asarray(
        [[float(row[index[name]]) for name in ("vx", "vy", "vz")] for row in rows], dtype=float
    )
    top = float(np.max(z + radius)) if len(z) else float("nan")
    solid_volume = float(np.sum(4.0 / 3.0 * np.pi * radius**3))
    packing = solid_volume / (np.pi * cylinder_radius_m**2 * top) if top > 0.0 else float("nan")
    rms_speed = float(np.sqrt(np.mean(np.sum(velocity**2, axis=1)))) if len(velocity) else float("nan")
    return {
        "timestep": timestep,
        "particle_count": len(z),
        "bed_height_m": top,
        "bulk_packing_fraction": packing,
        "rms_speed_m_s": rms_speed,
    }


def audit_benchmark_beds(root: Path, bed_seeds: list[int]) -> pd.DataFrame:
    """Audit final structure and late-window bed-height stability for all beds."""
    rows: list[dict[str, float | int]] = []
    for seed in bed_seeds:
        case_dir = root / f"kikuchi2015_bed_b{seed}"
        dumps = sorted(case_dir.glob("*_bed_*.dump"), key=read_dump_timestep)
        if not dumps:
            rows.append({"bed_seed": seed, "status": "missing"})
            continue
        late = [bed_metrics_from_dump(path) for path in dumps[-5:]]
        final = late[-1]
        heights = np.asarray([record["bed_height_m"] for record in late], dtype=float)
        rows.append(
            {
                "bed_seed": seed,
                "status": "complete" if final["particle_count"] == 813 else "particle_count_mismatch",
                **final,
                "late_height_relative_range": float((heights.max() - heights.min()) / heights.mean()),
                "late_frames": len(late),
            }
        )
    return pd.DataFrame(rows)


def first_crossing_events(case_dir: Path) -> tuple[pd.DataFrame, int, int | None]:
    """Return linearly interpolated first-passage events at the z=0 plane.

    A crossing bracketed by consecutive saved frames is interpolated in
    space and timestep. Particles first observed below the plane use their
    first observed radius and timestep and are explicitly marked as fallback
    events.
    """
    crossed: dict[int, dict[str, float | int | bool]] = {}
    previous: dict[int, tuple[int, np.ndarray]] = {}
    inserted_final = 0
    final_timestep: int | None = None
    for path in unique_fine_dump_paths(case_dir):
        timestep = read_dump_timestep(path)
        _, ids, x, y, z = read_fine_dump(path)
        inserted_final = max(inserted_final, len(ids))
        final_timestep = timestep
        for particle_id_raw, x_now, y_now, z_now in zip(ids, x, y, z):
            particle_id = int(particle_id_raw)
            current = np.asarray([x_now, y_now, z_now], dtype=float)
            if z_now <= 0.0 and particle_id not in crossed:
                prior_record = previous.get(particle_id)
                if prior_record is not None and prior_record[1][2] > 0.0 and prior_record[1][2] != z_now:
                    prior_step, prior = prior_record
                    fraction = prior[2] / (prior[2] - z_now)
                    intersection = prior + fraction * (current - prior)
                    crossed[particle_id] = {
                        "particle_id": particle_id,
                        "crossing_step": prior_step + fraction * (timestep - prior_step),
                        "crossing_radius_m": float(np.hypot(intersection[0], intersection[1])),
                        "interpolated": True,
                    }
                else:
                    crossed[particle_id] = {
                        "particle_id": particle_id,
                        "crossing_step": float(timestep),
                        "crossing_radius_m": float(np.hypot(x_now, y_now)),
                        "interpolated": False,
                    }
            previous[particle_id] = (timestep, current)
    columns = ["particle_id", "crossing_step", "crossing_radius_m", "interpolated"]
    events = pd.DataFrame(crossed.values(), columns=columns)
    if not events.empty:
        events = events.sort_values(["crossing_step", "particle_id"]).reset_index(drop=True)
    return events, inserted_final, final_timestep


def first_crossing_radii(case_dir: Path) -> tuple[dict[int, float], int, int | None, int, int]:
    """Return the legacy radius mapping and crossing-method counts."""
    events, inserted_final, final_timestep = first_crossing_events(case_dir)
    crossed = {
        int(record.particle_id): float(record.crossing_radius_m)
        for record in events.itertuples(index=False)
    }
    interpolated_count = int(events["interpolated"].sum()) if not events.empty else 0
    fallback_count = len(events) - interpolated_count
    return crossed, inserted_final, final_timestep, interpolated_count, fallback_count


def audit_transport_log_conservation(
    case_dir: Path, expected_bed_particles: int = 813
) -> dict[str, object]:
    """Audit a closed case or an open collector with monotone particle removal."""
    stdout_paths = [
        case_dir / "run_stdout.log",
        case_dir / "run_formal_stdout.log",
        *sorted(case_dir.glob("extension_stdout_*.log")),
    ]
    stderr_paths = [
        case_dir / "run_stderr.log",
        case_dir / "run_formal_stderr.log",
        *sorted(case_dir.glob("extension_stderr_*.log")),
    ]
    stdout_text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in stdout_paths if path.is_file()
    )
    stderr_text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in stderr_paths if path.is_file()
    )
    thermo = [(int(step), int(atoms)) for step, atoms in THERMO_ATOMS_RE.findall(stdout_text)]
    insertion = [(int(step), int(total)) for step, total in INSERTION_STEP_RE.findall(stdout_text)]
    input_path = case_dir / "in.dispersion"
    input_text = input_path.read_text(encoding="utf-8") if input_path.is_file() else ""
    open_collector = (
        "Open collector" in input_text
        and "fix capture" not in input_text
        and "thermo_modify lost ignore" in input_text
    )
    deltas: list[int] = []
    inferred_removed: list[int] = []
    lower_bound_failures = 0
    for step, atoms in thermo:
        inserted = max((total for insert_step, total in insertion if insert_step <= step), default=0)
        expected_without_removal = expected_bed_particles + inserted
        delta = atoms - expected_without_removal
        deltas.append(delta)
        inferred_removed.append(-delta)
        if atoms < expected_bed_particles:
            lower_bound_failures += 1
    audited = bool(thermo)
    if open_collector:
        accounting_failures = sum(delta > 0 for delta in deltas) + lower_bound_failures
        removal_regressions = sum(
            later < earlier for earlier, later in zip(inferred_removed, inferred_removed[1:])
        )
        passed = audited and accounting_failures == 0 and removal_regressions == 0
    else:
        accounting_failures = sum(delta != 0 for delta in deltas)
        removal_regressions = 0
        passed = audited and accounting_failures == 0
    fatal_pattern = re.compile(r"ERROR:|MPI_ABORT|Segmentation fault|\bKilled\b", re.IGNORECASE)
    fatal = bool(fatal_pattern.search(stdout_text + "\n" + stderr_text))
    return {
        "thermo_atom_conservation_audited": audited,
        "thermo_atom_conservation_passed": passed,
        "thermo_particle_accounting_mode": (
            "open_collector_monotone_removal" if open_collector else "closed_exact_conservation"
        ),
        "open_collector": open_collector,
        "thermo_atom_conservation_samples": len(deltas),
        "thermo_atom_conservation_failures": accounting_failures + removal_regressions,
        "thermo_atom_count_min_delta": min(deltas) if deltas else None,
        "thermo_atom_count_max_delta": max(deltas) if deltas else None,
        "inferred_removed_final": inferred_removed[-1] if inferred_removed else None,
        "inferred_removal_regressions": removal_regressions,
        "solver_fatal_signature": fatal,
        "insertion_final_step": insertion[-1][0] if insertion else None,
        "insertion_final_count": insertion[-1][1] if insertion else 0,
        "audited_stdout_logs": [path.name for path in stdout_paths if path.is_file()],
        "audited_stderr_logs": [path.name for path in stderr_paths if path.is_file()],
    }


def realized_supplied_count(
    conservation: dict[str, object], maximum_observed_in_domain: int
) -> int:
    """Return the cumulative supplied count proven by insertion logs.

    An open collector can remove particles while feeding continues, so the
    maximum number simultaneously present in trajectory dumps is only a lower
    bound on cumulative supply. Production normalization therefore requires a
    parsed cumulative insertion record and uses the dump count solely as an
    internal consistency check.
    """
    logged = int(conservation.get("insertion_final_count") or 0)
    if logged <= 0:
        raise ValueError(
            "Published-benchmark normalization requires a cumulative insertion log; "
            "maximum in-domain particle count is not a valid open-collector denominator."
        )
    if maximum_observed_in_domain > logged:
        raise ValueError(
            "Trajectory dumps contain more simultaneous fine particles than the "
            f"cumulative insertion log ({maximum_observed_in_domain} > {logged})."
        )
    return logged


def area_normalized_collection_ratio(
    radii_m: np.ndarray,
    edges_m: np.ndarray | None = None,
    normalization_count: int | None = None,
) -> pd.DataFrame:
    """Compute the source paper's area-normalized concentric collection ratio.

    The source reports nine ``collection radius`` values but does not list the
    physical boundaries of its concentric collection sites. The primary
    convention treats the reported radii as outer edges. ``edges_m`` permits a
    centered-marker sensitivity without changing the nine reported abscissae.
    Equation (5) of Kikuchi et al. labels its denominator only as the ``total
    amount of powder``. The source does not state whether this is supplied mass
    or mass recovered on all collection sites. ``normalization_count`` is
    therefore explicit: source-profile comparisons use the collected count,
    while present-run particle accounting uses the realized inserted count.
    """
    radii = np.asarray(radii_m, dtype=float)
    edges = RING_PRIMARY_EDGES_M if edges_m is None else np.asarray(edges_m, dtype=float)
    if len(edges) != len(RING_REPORTED_RADII_M) + 1 or np.any(np.diff(edges) <= 0.0):
        raise ValueError("Collection edges must be strictly increasing and match the nine reported radii.")
    counts, _ = np.histogram(radii, bins=edges)
    annular_area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    total_area = np.pi * RING_REPORTED_RADII_M[-1] ** 2
    denominator_count = len(radii) if normalization_count is None else int(normalization_count)
    if denominator_count < len(radii):
        raise ValueError("Normalization count cannot be smaller than the number of crossings.")
    if denominator_count < 0:
        raise ValueError("Normalization count must be nonnegative.")
    if denominator_count == 0:
        ratio = np.full(len(counts), np.nan)
    else:
        ratio = (counts / annular_area) / (denominator_count / total_area)
    return pd.DataFrame(
        {
            "radius_mm": RING_REPORTED_RADII_M * 1000.0,
            "crossing_count": counts,
            "normalization_count": denominator_count,
            "annular_inner_radius_m": edges[:-1],
            "annular_outer_radius_m": edges[1:],
            "annular_area_m2": annular_area,
            "collection_ratio": ratio,
        }
    )


def finite_pearson_correlation(first: np.ndarray, second: np.ndarray) -> float:
    """Return Pearson correlation or NaN when either finite series is constant."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.shape != second.shape or first.size < 2:
        return float("nan")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        return float("nan")
    if np.ptp(first) == 0.0 or np.ptp(second) == 0.0:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def comparison_metrics_against_reference(
    profile: pd.DataFrame,
    reference: pd.DataFrame,
    value_column: str,
    tolerance_column: str = "digitization_tolerance_collection_ratio",
) -> dict[str, float]:
    """Return pointwise errors against one explicitly identified reference series."""
    reference_columns = ["radius_mm", value_column]
    if tolerance_column in reference.columns:
        reference_columns.append(tolerance_column)
    merged = profile.merge(
        reference[reference_columns], on="radius_mm", validate="one_to_one"
    )
    observed = merged[value_column].to_numpy(dtype=float)
    predicted = merged["collection_ratio"].to_numpy(dtype=float)
    valid = np.isfinite(observed) & np.isfinite(predicted)
    if valid.sum() < 3:
        return {
            "rmse": float("nan"),
            "mae": float("nan"),
            "rmse_normalized_by_experimental_range": float("nan"),
            "mae_normalized_by_experimental_range": float("nan"),
            "correlation": float("nan"),
            "radial_total_variation_distance": float("nan"),
            "radial_wasserstein_distance_m": float("nan"),
            "rmse_lower_bound_digitization": float("nan"),
            "rmse_upper_bound_digitization": float("nan"),
        }
    residual = predicted[valid] - observed[valid]
    experimental_range = float(np.ptp(observed[valid]))
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    tolerance = (
        merged.loc[valid, tolerance_column].to_numpy(dtype=float)
        if tolerance_column in merged
        else np.zeros(valid.sum(), dtype=float)
    )
    if np.any(~np.isfinite(tolerance)) or np.any(tolerance < 0.0):
        raise ValueError("Digitization tolerance must be finite and nonnegative")
    observed_valid = observed[valid]
    predicted_valid = predicted[valid]
    lower = observed_valid - tolerance
    upper = observed_valid + tolerance
    minimum_absolute_error = np.maximum.reduce(
        [lower - predicted_valid, predicted_valid - upper, np.zeros_like(lower)]
    )
    maximum_absolute_error = np.maximum(
        np.abs(predicted_valid - lower), np.abs(predicted_valid - upper)
    )
    digitization_rmse_lower = float(np.sqrt(np.mean(minimum_absolute_error**2)))
    digitization_rmse_upper = float(np.sqrt(np.mean(maximum_absolute_error**2)))
    support_m = merged.loc[valid, "radius_mm"].to_numpy(dtype=float) * 1.0e-3
    if np.any(np.diff(support_m) <= 0.0):
        raise ValueError("Radial support must be strictly increasing")
    if {
        "annular_inner_radius_m",
        "annular_outer_radius_m",
        "annular_area_m2",
    }.issubset(merged.columns):
        inner_m = merged.loc[valid, "annular_inner_radius_m"].to_numpy(dtype=float)
        outer_m = merged.loc[valid, "annular_outer_radius_m"].to_numpy(dtype=float)
        annular_area = merged.loc[valid, "annular_area_m2"].to_numpy(dtype=float)
    else:
        edges_m = np.concatenate([[0.0], support_m])
        inner_m = edges_m[:-1]
        outer_m = edges_m[1:]
        annular_area = np.pi * (outer_m**2 - inner_m**2)
    radial_centers_m = 0.5 * (inner_m + outer_m)
    observed_mass = np.maximum(0.0, observed[valid]) * annular_area
    predicted_mass = np.maximum(0.0, predicted[valid]) * annular_area
    if observed_mass.sum() <= 0.0 or predicted_mass.sum() <= 0.0:
        total_variation = float("nan")
        wasserstein = float("nan")
    else:
        observed_mass /= observed_mass.sum()
        predicted_mass /= predicted_mass.sum()
        total_variation = float(0.5 * np.sum(np.abs(predicted_mass - observed_mass)))
        cdf_difference = np.abs(
            np.cumsum(predicted_mass)[:-1] - np.cumsum(observed_mass)[:-1]
        )
        wasserstein = float(
            np.sum(cdf_difference * np.diff(radial_centers_m))
        )
    return {
        "rmse": rmse,
        "mae": mae,
        "rmse_normalized_by_experimental_range": (
            float("nan") if experimental_range == 0.0 else rmse / experimental_range
        ),
        "mae_normalized_by_experimental_range": (
            float("nan") if experimental_range == 0.0 else mae / experimental_range
        ),
        "correlation": finite_pearson_correlation(observed[valid], predicted[valid]),
        "radial_total_variation_distance": total_variation,
        "radial_wasserstein_distance_m": wasserstein,
        "rmse_lower_bound_digitization": digitization_rmse_lower,
        "rmse_upper_bound_digitization": digitization_rmse_upper,
    }


def comparison_metrics(profile: pd.DataFrame, experiment: pd.DataFrame) -> dict[str, float]:
    """Return experimental errors and skill relative to uniform areal spreading.

    A collection ratio of one in every annulus is the no-structure reference:
    particles are uniformly distributed per unit collection area. Positive
    skill means that the DEM profile is closer to the experiment than this
    reference; zero or negative skill cannot support a claim that the model
    captures the measured radial structure.
    """
    candidate = comparison_metrics_against_reference(
        profile, experiment, "experimental_collection_ratio"
    )
    uniform_profile = experiment[["radius_mm"]].copy()
    uniform_profile["collection_ratio"] = 1.0
    uniform = comparison_metrics_against_reference(
        uniform_profile, experiment, "experimental_collection_ratio"
    )

    def skill(metric: str) -> float:
        baseline = float(uniform[metric])
        value = float(candidate[metric])
        if not np.isfinite(value) or not np.isfinite(baseline) or baseline <= 0.0:
            return float("nan")
        return 1.0 - value / baseline

    return {
        **candidate,
        "uniform_areal_baseline_rmse": float(uniform["rmse"]),
        "uniform_areal_baseline_mae": float(uniform["mae"]),
        "uniform_areal_baseline_total_variation_distance": float(
            uniform["radial_total_variation_distance"]
        ),
        "uniform_areal_baseline_wasserstein_distance_m": float(
            uniform["radial_wasserstein_distance_m"]
        ),
        "rmse_skill_vs_uniform_areal": skill("rmse"),
        "mae_skill_vs_uniform_areal": skill("mae"),
        "total_variation_skill_vs_uniform_areal": skill(
            "radial_total_variation_distance"
        ),
        "wasserstein_skill_vs_uniform_areal": skill(
            "radial_wasserstein_distance_m"
        ),
    }


def integrated_collection_fraction(profile: pd.DataFrame, value_column: str) -> float:
    """Integrate an Eq. (5) area-normalized profile over collection annuli."""
    if value_column not in profile or len(profile) != len(RING_REPORTED_RADII_M):
        raise ValueError(f"Profile must contain nine {value_column} values")
    radii = profile["radius_mm"].to_numpy(dtype=float) * 1.0e-3
    if not np.allclose(radii, RING_REPORTED_RADII_M):
        raise ValueError("Profile radii do not match the published collection sites")
    if "annular_area_m2" in profile:
        annular_area = profile["annular_area_m2"].to_numpy(dtype=float)
    else:
        edges = np.concatenate([[0.0], radii])
        annular_area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    total_area = float(np.sum(annular_area))
    return float(np.sum(profile[value_column].to_numpy(dtype=float) * annular_area) / total_area)


def radial_shape_descriptors(
    profile: pd.DataFrame,
    value_column: str,
) -> dict[str, float]:
    """Describe radial distribution shape independently of collected amount."""
    if value_column not in profile or len(profile) != len(RING_REPORTED_RADII_M):
        raise ValueError(f"Profile must contain nine {value_column} values")
    radii_m = profile["radius_mm"].to_numpy(dtype=float) * 1.0e-3
    if not np.allclose(radii_m, RING_REPORTED_RADII_M):
        raise ValueError("Profile radii do not match the published collection sites")
    values = profile[value_column].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0.0):
        return {
            "mean_radius_mm": float("nan"),
            "r50_mm": float("nan"),
            "r90_mm": float("nan"),
        }
    if {
        "annular_inner_radius_m",
        "annular_outer_radius_m",
        "annular_area_m2",
    }.issubset(profile.columns):
        inner_m = profile["annular_inner_radius_m"].to_numpy(dtype=float)
        outer_m = profile["annular_outer_radius_m"].to_numpy(dtype=float)
        annular_area = profile["annular_area_m2"].to_numpy(dtype=float)
    else:
        edges_m = np.concatenate([[0.0], radii_m])
        inner_m = edges_m[:-1]
        outer_m = edges_m[1:]
        annular_area = np.pi * (outer_m**2 - inner_m**2)
    mass = values * annular_area
    if mass.sum() <= 0.0:
        return {
            "mean_radius_mm": float("nan"),
            "r50_mm": float("nan"),
            "r90_mm": float("nan"),
        }
    probability = mass / mass.sum()
    centers_m = 0.5 * (inner_m + outer_m)
    cumulative = np.cumsum(probability)

    def quantile_radius(quantile: float) -> float:
        index = min(int(np.searchsorted(cumulative, quantile, side="left")), len(centers_m) - 1)
        return float(centers_m[index] * 1000.0)

    return {
        "mean_radius_mm": float(np.sum(probability * centers_m) * 1000.0),
        "r50_mm": quantile_radius(0.5),
        "r90_mm": quantile_radius(0.9),
    }


def cumulative_radial_shape_evolution(
    events: pd.DataFrame,
    supplied_particles: int,
    experiment: pd.DataFrame,
    fractions: tuple[float, ...] = RADIAL_EVOLUTION_FRACTIONS,
) -> pd.DataFrame:
    """Track radial shape as successive first-passage events accumulate."""
    required = {"crossing_step", "crossing_radius_m"}
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"First-passage table lacks columns: {sorted(missing)}")
    if supplied_particles <= 0:
        raise ValueError("supplied_particles must be positive")
    if any(value <= 0.0 or value > 1.0 for value in fractions):
        raise ValueError("Cumulative fractions must lie in (0, 1]")
    columns = [
        "cumulative_crossed_count",
        "cumulative_fraction_of_supplied",
        "last_crossing_step",
        "mean_radius_mm",
        "r50_mm",
        "r90_mm",
        "shape_total_variation_distance_from_experiment",
        "shape_wasserstein_distance_from_experiment_mm",
        "outside_50mm_count",
    ]
    if events.empty:
        return pd.DataFrame(columns=columns)
    ordered = events.sort_values(["crossing_step", "particle_id"] if "particle_id" in events else ["crossing_step"])
    targets = {
        int(np.ceil(value * supplied_particles))
        for value in fractions
        if int(np.ceil(value * supplied_particles)) <= len(ordered)
    }
    targets.add(len(ordered))
    rows: list[dict[str, float | int]] = []
    for target in sorted(targets):
        subset = ordered.iloc[:target]
        radii = subset["crossing_radius_m"].to_numpy(dtype=float)
        profile = area_normalized_collection_ratio(radii, normalization_count=target)
        shape = radial_shape_descriptors(profile, "collection_ratio")
        metrics = comparison_metrics(profile, experiment)
        rows.append(
            {
                "cumulative_crossed_count": target,
                "cumulative_fraction_of_supplied": target / supplied_particles,
                "last_crossing_step": float(subset.iloc[-1]["crossing_step"]),
                **shape,
                "shape_total_variation_distance_from_experiment": float(
                    metrics["radial_total_variation_distance"]
                ),
                "shape_wasserstein_distance_from_experiment_mm": float(
                    metrics["radial_wasserstein_distance_m"] * 1000.0
                ),
                "outside_50mm_count": int((radii > RING_REPORTED_RADII_M[-1]).sum()),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def summarize_radial_shape_evolution(evolution: pd.DataFrame) -> dict[str, object]:
    """Summarize late-profile drift without imputing uncollected particles."""
    required = {
        "cumulative_crossed_count",
        "cumulative_fraction_of_supplied",
        "mean_radius_mm",
        "shape_total_variation_distance_from_experiment",
        "shape_wasserstein_distance_from_experiment_mm",
    }
    missing = required.difference(evolution.columns)
    if missing:
        raise ValueError(f"Radial evolution table lacks columns: {sorted(missing)}")
    if evolution.empty:
        return {"status": "no_first_passage_events"}

    ordered = evolution.sort_values("cumulative_crossed_count").reset_index(drop=True)
    latest_count = int(ordered.iloc[-1]["cumulative_crossed_count"])
    recent = ordered.loc[
        ordered["cumulative_crossed_count"] >= int(np.ceil(0.5 * latest_count))
    ]
    if len(recent) < 2:
        recent = ordered
    first = recent.iloc[0]
    last = recent.iloc[-1]

    def change_and_range(column: str) -> tuple[float, float]:
        values = recent[column].to_numpy(dtype=float)
        return float(values[-1] - values[0]), float(np.ptp(values))

    mean_change, mean_range = change_and_range("mean_radius_mm")
    tv_change, tv_range = change_and_range(
        "shape_total_variation_distance_from_experiment"
    )
    wasserstein_change, wasserstein_range = change_and_range(
        "shape_wasserstein_distance_from_experiment_mm"
    )
    return {
        "status": "descriptive_incomplete_profile",
        "evolution_rows": int(len(ordered)),
        "recent_window_start_crossed": int(first["cumulative_crossed_count"]),
        "recent_window_end_crossed": int(last["cumulative_crossed_count"]),
        "latest_fraction_of_supplied": float(
            last["cumulative_fraction_of_supplied"]
        ),
        "latest_mean_radius_mm": float(last["mean_radius_mm"]),
        "recent_mean_radius_change_mm": mean_change,
        "recent_mean_radius_range_mm": mean_range,
        "recent_total_variation_change": tv_change,
        "recent_total_variation_range": tv_range,
        "recent_wasserstein_change_mm": wasserstein_change,
        "recent_wasserstein_range_mm": wasserstein_range,
        "interpretation": (
            "Conditional on particles already collected; profile stability is not "
            "claimed until the declared collection and observation conditions are met."
        ),
    }


def terminal_profile_status(
    events: pd.DataFrame,
    *,
    final_step: int,
    supplied_particles: int,
    timestep_s: float = BENCHMARK_DT_S,
    recent_window_s: float = 0.1,
    minimum_collection_fraction: float = 0.95,
    maximum_recent_fraction: float = 0.005,
) -> dict[str, object]:
    """Classify a profile independently of whether its fixed run has ended.

    A completed input trajectory is only a bounded finite-window comparison
    until both the cumulative collection and recent-arrival conditions are
    satisfied. This distinction prevents ``trajectory_status=complete`` from
    being misread as terminal experimental validation.
    """
    if "crossing_step" not in events:
        raise ValueError("First-passage table lacks crossing_step")
    if final_step < 0 or supplied_particles <= 0 or timestep_s <= 0.0:
        raise ValueError("Terminal-profile inputs must be physically valid")
    if recent_window_s <= 0.0:
        raise ValueError("recent_window_s must be positive")
    crossing_steps = events["crossing_step"].to_numpy(dtype=float)
    if not np.isfinite(crossing_steps).all():
        raise ValueError("Crossing steps must be finite")
    recent_cutoff = final_step - recent_window_s / timestep_s
    recent_count = int(
        np.sum((crossing_steps > recent_cutoff) & (crossing_steps <= final_step))
    )
    collection_fraction = len(crossing_steps) / supplied_particles
    recent_fraction = recent_count / supplied_particles
    conditions_met = bool(
        collection_fraction >= minimum_collection_fraction
        and recent_fraction <= maximum_recent_fraction
    )
    return {
        "formal_profile_status": (
            "terminal_conditions_met"
            if conditions_met
            else "bounded_finite_window_comparison"
        ),
        "terminal_conditions_met": conditions_met,
        "collection_fraction": float(collection_fraction),
        "minimum_collection_fraction": float(minimum_collection_fraction),
        "recent_window_s": float(recent_window_s),
        "recent_crossing_count": recent_count,
        "recent_crossing_fraction": float(recent_fraction),
        "maximum_recent_crossing_fraction": float(maximum_recent_fraction),
    }


def arrival_tail_windows(
    events: pd.DataFrame,
    *,
    final_step: int,
    supplied_particles: int,
    timestep_s: float = BENCHMARK_DT_S,
    windows_s: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5),
) -> pd.DataFrame:
    """Quantify late first-passage arrivals over several physical time windows.

    The table complements the predeclared 0.1-s stopping diagnostic. It exposes
    whether a low count in that single window is part of a longer declining
    tail or only a short fluctuation. No row changes the stopping rule.
    """
    if "crossing_step" not in events:
        raise ValueError("First-passage table lacks crossing_step")
    if final_step < 0 or supplied_particles <= 0 or timestep_s <= 0.0:
        raise ValueError("Arrival-tail inputs must be physically valid")
    if not windows_s or any(value <= 0.0 for value in windows_s):
        raise ValueError("Arrival-tail windows must be positive")
    if len(set(windows_s)) != len(windows_s):
        raise ValueError("Arrival-tail windows must be unique")
    crossing_steps = events["crossing_step"].to_numpy(dtype=float)
    if not np.isfinite(crossing_steps).all():
        raise ValueError("Crossing steps must be finite")
    rows: list[dict[str, float | int]] = []
    observed_duration_s = final_step * timestep_s
    for window_s in sorted(windows_s):
        cutoff_step = final_step - window_s / timestep_s
        count = int(
            np.sum((crossing_steps > cutoff_step) & (crossing_steps <= final_step))
        )
        rows.append(
            {
                "requested_window_s": float(window_s),
                "effective_observed_window_s": float(
                    min(window_s, observed_duration_s)
                ),
                "window_start_step": float(max(0.0, cutoff_step)),
                "window_end_step": int(final_step),
                "crossing_count": count,
                "crossing_fraction_of_supplied": float(
                    count / supplied_particles
                ),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_radial_shape_uncertainty(
    crossing_radii_m: np.ndarray,
    experiment: pd.DataFrame,
    n_resamples: int = 2000,
    seed: int = 20260715,
) -> dict[str, object]:
    """Bootstrap collected-particle radial shape without imputing non-arrivals."""
    radii = np.asarray(crossing_radii_m, dtype=float)
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if radii.ndim != 1 or not np.isfinite(radii).all() or np.any(radii < 0.0):
        raise ValueError("Crossing radii must be a finite nonnegative vector")
    if len(radii) < 3:
        return {
            "status": "insufficient_crossings",
            "crossed_particles": int(len(radii)),
            "resamples": int(n_resamples),
            "seed": int(seed),
        }
    edges_m = np.concatenate([RING_PRIMARY_EDGES_M, [np.inf]])
    empirical_counts, _ = np.histogram(radii, bins=edges_m)
    probabilities = empirical_counts / empirical_counts.sum()
    experimental_values = experiment[
        "experimental_collection_ratio"
    ].to_numpy(dtype=float)
    finite_edges = RING_PRIMARY_EDGES_M
    annular_area = np.pi * (finite_edges[1:] ** 2 - finite_edges[:-1] ** 2)
    experimental_mass = np.maximum(experimental_values, 0.0) * annular_area
    experimental_mass /= experimental_mass.sum()
    centers_m = 0.5 * (finite_edges[:-1] + finite_edges[1:])
    rng = np.random.default_rng(seed)
    samples = rng.multinomial(len(radii), probabilities, size=n_resamples)
    shape_samples: dict[str, list[float]] = {
        "mean_radius_mm": [],
        "r50_mm": [],
        "r90_mm": [],
        "total_variation_distance": [],
        "wasserstein_distance_mm": [],
    }
    for sample in samples:
        inside = sample[:-1].astype(float)
        if inside.sum() <= 0.0:
            continue
        mass = inside / inside.sum()
        cumulative = np.cumsum(mass)
        shape_samples["mean_radius_mm"].append(
            float(np.sum(mass * centers_m) * 1000.0)
        )
        shape_samples["r50_mm"].append(
            float(centers_m[np.searchsorted(cumulative, 0.5, side="left")] * 1000.0)
        )
        shape_samples["r90_mm"].append(
            float(centers_m[np.searchsorted(cumulative, 0.9, side="left")] * 1000.0)
        )
        shape_samples["total_variation_distance"].append(
            float(0.5 * np.abs(mass - experimental_mass).sum())
        )
        shape_samples["wasserstein_distance_mm"].append(
            float(
                np.sum(
                    np.abs(np.cumsum(mass)[:-1] - np.cumsum(experimental_mass)[:-1])
                    * np.diff(centers_m)
                )
                * 1000.0
            )
        )
    intervals = {
        name: {
            "median": float(np.median(values)),
            "ci95_lower": float(np.quantile(values, 0.025)),
            "ci95_upper": float(np.quantile(values, 0.975)),
        }
        for name, values in shape_samples.items()
    }
    return {
        "status": "complete",
        "interpretation_scope": (
            "Finite-sample uncertainty conditional on particles already collected; "
            "uncollected particles are not imputed."
        ),
        "crossed_particles": int(len(radii)),
        "outside_50mm_particles": int(empirical_counts[-1]),
        "resamples": int(n_resamples),
        "seed": int(seed),
        "intervals": intervals,
    }


def bootstrap_radial_shape_difference(
    candidate_radii_m: np.ndarray,
    reference_radii_m: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 20260715,
) -> dict[str, object]:
    """Bootstrap the radial-shape difference between two independent runs."""
    candidate = np.asarray(candidate_radii_m, dtype=float)
    reference = np.asarray(reference_radii_m, dtype=float)
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    for label, values in (("candidate", candidate), ("reference", reference)):
        if values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0.0):
            raise ValueError(f"{label} radii must be a finite nonnegative vector")
    if len(candidate) < 3 or len(reference) < 3:
        return {
            "status": "insufficient_crossings",
            "candidate_crossed_particles": int(len(candidate)),
            "reference_crossed_particles": int(len(reference)),
            "resamples": int(n_resamples),
            "seed": int(seed),
        }

    edges_m = np.concatenate([RING_PRIMARY_EDGES_M, [np.inf]])
    centers_m = 0.5 * (
        RING_PRIMARY_EDGES_M[:-1]
        + RING_PRIMARY_EDGES_M[1:]
    )

    def probabilities(values: np.ndarray) -> np.ndarray:
        counts, _ = np.histogram(values, bins=edges_m)
        return counts / counts.sum()

    candidate_probability = probabilities(candidate)
    reference_probability = probabilities(reference)
    rng = np.random.default_rng(seed)
    candidate_samples = rng.multinomial(
        len(candidate), candidate_probability, size=n_resamples
    )
    reference_samples = rng.multinomial(
        len(reference), reference_probability, size=n_resamples
    )
    values: dict[str, list[float]] = {
        "candidate_minus_reference_mean_radius_mm": [],
        "total_variation_distance": [],
        "wasserstein_distance_mm": [],
    }
    for candidate_count, reference_count in zip(candidate_samples, reference_samples):
        candidate_inside = candidate_count[:-1].astype(float)
        reference_inside = reference_count[:-1].astype(float)
        if candidate_inside.sum() <= 0.0 or reference_inside.sum() <= 0.0:
            continue
        candidate_mass = candidate_inside / candidate_inside.sum()
        reference_mass = reference_inside / reference_inside.sum()
        values["candidate_minus_reference_mean_radius_mm"].append(
            float(np.sum((candidate_mass - reference_mass) * centers_m) * 1000.0)
        )
        values["total_variation_distance"].append(
            float(0.5 * np.abs(candidate_mass - reference_mass).sum())
        )
        values["wasserstein_distance_mm"].append(
            float(
                np.sum(
                    np.abs(
                        np.cumsum(candidate_mass)[:-1]
                        - np.cumsum(reference_mass)[:-1]
                    )
                    * np.diff(centers_m)
                )
                * 1000.0
            )
        )
    intervals = {
        name: {
            "median": float(np.median(samples)),
            "ci95_lower": float(np.quantile(samples, 0.025)),
            "ci95_upper": float(np.quantile(samples, 0.975)),
        }
        for name, samples in values.items()
    }
    return {
        "status": "complete",
        "candidate_crossed_particles": int(len(candidate)),
        "reference_crossed_particles": int(len(reference)),
        "resamples": int(n_resamples),
        "seed": int(seed),
        "outside_50mm_treatment": (
            "Outside-radius events are retained in multinomial sampling but excluded "
            "when the within-apparatus radial shape is normalized."
        ),
        "intervals": intervals,
    }


def profile_pair_metrics(profile: pd.DataFrame, reference: pd.DataFrame) -> dict[str, float]:
    """Compare two simulated radial profiles on their common radius grid."""
    merged = profile[["radius_mm", "collection_ratio"]].merge(
        reference[["radius_mm", "collection_ratio"]],
        on="radius_mm",
        suffixes=("_candidate", "_reference"),
        validate="one_to_one",
    )
    candidate = merged["collection_ratio_candidate"].to_numpy(dtype=float)
    expected = merged["collection_ratio_reference"].to_numpy(dtype=float)
    valid = np.isfinite(candidate) & np.isfinite(expected)
    if valid.sum() < 3:
        return {
            "profile_rmse": float("nan"),
            "profile_mae": float("nan"),
            "profile_rmse_normalized_by_reference_range": float("nan"),
            "profile_correlation": float("nan"),
        }
    residual = candidate[valid] - expected[valid]
    reference_range = float(np.ptp(expected[valid]))
    rmse = float(np.sqrt(np.mean(residual**2)))
    return {
        "profile_rmse": rmse,
        "profile_mae": float(np.mean(np.abs(residual))),
        "profile_rmse_normalized_by_reference_range": (
            float("nan") if reference_range == 0.0 else rmse / reference_range
        ),
        "profile_correlation": finite_pearson_correlation(
            candidate[valid], expected[valid]
        ),
    }


def sensitivity_comparison_table(
    profiles: pd.DataFrame,
    manifest: pd.DataFrame,
    subset: pd.Series,
    parameter: str,
    reference_value: float | int,
) -> pd.DataFrame:
    """Compare each selected profile with a declared reference parameter value."""
    selected_manifest = manifest.loc[subset].copy()
    reference_rows = selected_manifest[np.isclose(selected_manifest[parameter], reference_value)]
    if len(reference_rows) != 1:
        raise ValueError(f"Expected one {parameter} reference case, found {len(reference_rows)}")
    reference_run = str(reference_rows.iloc[0]["run_id"])
    reference = profiles[profiles["run_id"] == reference_run]
    rows = []
    for record in selected_manifest.to_dict(orient="records"):
        run_id = str(record["run_id"])
        candidate = profiles[profiles["run_id"] == run_id]
        rows.append(
            {
                "run_id": run_id,
                parameter: record[parameter],
                "reference_value": reference_value,
                "reference_run_id": reference_run,
                **profile_pair_metrics(candidate, reference),
            }
        )
    return pd.DataFrame(rows).sort_values(parameter).reset_index(drop=True)


def configure_plot_style() -> None:
    """Apply compact colour-first publication defaults."""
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
            "axes.grid": False,
            "legend.frameon": False,
            "savefig.bbox": "tight",
        }
    )


def ordered_benchmark_legend(ax) -> None:
    """Place benchmark legend entries in a fixed scientific reading order."""

    handles, labels = ax.get_legend_handles_labels()
    priority = {
        "Kikuchi et al. experiment": 0,
        "Kikuchi et al. DEM": 1,
        "Uniform areal baseline": 2,
    }
    ordered = sorted(
        zip(handles, labels),
        key=lambda item: priority.get(item[1], 3),
    )
    ax.legend(
        [handle for handle, _ in ordered],
        [label for _, label in ordered],
    )


def _complete_run_id(
    metrics: pd.DataFrame,
    *,
    fine_particles: int,
    bed_mode: str,
    bed_seed: int = 401,
    restitution: float = 0.5,
    characteristic_velocity_m_s: float = 1.0,
) -> str:
    """Return one uniquely completed benchmark run for declared controls."""
    selected = metrics[
        (metrics["bed_seed"] == bed_seed)
        & (metrics["fine_particles"] == fine_particles)
        & np.isclose(metrics["restitution"], restitution)
        & np.isclose(
            metrics["characteristic_velocity_m_s"],
            characteristic_velocity_m_s,
        )
        & (metrics["bed_mode"] == bed_mode)
        & (metrics["status"] == "complete")
    ]
    if len(selected) != 1:
        raise ValueError(
            "Final benchmark figure requires one completed run for "
            f"N={fine_particles}, bed_mode={bed_mode}; found {len(selected)}"
        )
    return str(selected.iloc[0]["run_id"])


def plot_final_benchmark_evidence(
    metrics: pd.DataFrame,
    profiles: pd.DataFrame,
    events: pd.DataFrame,
    experiment: pd.DataFrame,
    published_calculation: pd.DataFrame | None,
    source_bed_mode: str,
    out_dir: Path,
    comparison_mode: str = "formal",
) -> None:
    """Create the colour final figure for validation, convergence and bed mode."""
    if comparison_mode == "bounded":
        plot_bounded_benchmark_evidence(
            metrics,
            profiles,
            events,
            experiment,
            published_calculation,
            out_dir,
        )
        return
    if comparison_mode != "formal":
        raise ValueError(f"Unsupported benchmark comparison mode: {comparison_mode}")
    configure_plot_style()
    source_counts = (6000, 12000, PUBLISHED_SOURCE_PARTICLE_COUNT)
    count_styles = {
        6000: ("#56B4E9", "o", "--"),
        12000: ("#009E73", "s", "-."),
        PUBLISHED_SOURCE_PARTICLE_COUNT: ("#1B4F72", "D", "-"),
    }
    source_runs = {
        count: _complete_run_id(
            metrics,
            fine_particles=count,
            bed_mode=source_bed_mode,
        )
        for count in source_counts
    }
    mode_runs = {
        mode: _complete_run_id(
            metrics,
            fine_particles=BED_MODE_COMPARISON_PARTICLE_COUNT,
            bed_mode=mode,
        )
        for mode in ("frozen", "dynamic")
    }

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    ax = axes[0, 0]
    ax.errorbar(
        experiment["radius_mm"].to_numpy(dtype=float),
        experiment["experimental_collection_ratio"].to_numpy(dtype=float),
        yerr=experiment["digitization_tolerance_collection_ratio"].to_numpy(dtype=float),
        fmt="D-",
        color="#1B4F72",
        markerfacecolor="#1B4F72",
        capsize=2.0,
        elinewidth=0.75,
        label="Kikuchi et al. experiment",
    )
    if published_calculation is not None:
        ax.plot(
            published_calculation["radius_mm"].to_numpy(dtype=float),
            published_calculation[
                "published_calculation_collection_ratio"
            ].to_numpy(dtype=float),
            "s--",
            color="#6B7280",
            markerfacecolor="white",
            label="Kikuchi et al. DEM",
        )
    nominal_profile = profiles[
        profiles["run_id"] == source_runs[PUBLISHED_SOURCE_PARTICLE_COUNT]
    ]
    ax.plot(
        nominal_profile["radius_mm"].to_numpy(dtype=float),
        nominal_profile["collection_ratio"].to_numpy(dtype=float),
        "o-",
        color="#009E73",
        markerfacecolor="#009E73",
        label="Present DEM",
    )
    ax.axhline(
        1.0,
        color="#E69F00",
        linestyle=":",
        linewidth=1.0,
        label="Uniform areal baseline",
    )
    ax.set_xlabel("Collection radius (mm)")
    ax.set_ylabel("Area-normalized collection ratio")
    ordered_benchmark_legend(ax)

    ax = axes[0, 1]
    for count in source_counts:
        colour, marker, line = count_styles[count]
        frame = profiles[profiles["run_id"] == source_runs[count]]
        ax.plot(
            frame["radius_mm"].to_numpy(dtype=float),
            frame["collection_ratio"].to_numpy(dtype=float),
            color=colour,
            marker=marker,
            linestyle=line,
            markerfacecolor=("white" if count == 6000 else colour),
            label=rf"$N={count:,}$",
        )
    ax.set_xlabel("Collection radius (mm)")
    ax.set_ylabel("Area-normalized collection ratio")
    ax.legend(loc="best")

    ax = axes[1, 0]
    mode_styles = {
        "frozen": ("#2F5597", "o", "--", "white"),
        "dynamic": ("#D55E00", "s", "-", "#D55E00"),
    }
    for mode in ("frozen", "dynamic"):
        colour, marker, line, face = mode_styles[mode]
        frame = profiles[profiles["run_id"] == mode_runs[mode]]
        ax.plot(
            frame["radius_mm"].to_numpy(dtype=float),
            frame["collection_ratio"].to_numpy(dtype=float),
            color=colour,
            marker=marker,
            linestyle=line,
            markerfacecolor=face,
            label=f"{mode.capitalize()} bed",
        )
    ax.set_xlabel("Collection radius (mm)")
    ax.set_ylabel("Area-normalized collection ratio")
    ax.legend(loc="best")

    ax = axes[1, 1]
    for count in source_counts:
        colour, marker, line = count_styles[count]
        frame = events[events["run_id"] == source_runs[count]].sort_values(
            "elapsed_after_final_insertion_s"
        )
        if frame.empty:
            raise ValueError(f"Final benchmark figure lacks first-passage events for N={count}")
        x = np.concatenate(
            [[float(frame["elapsed_after_final_insertion_s"].iloc[0])],
             frame["elapsed_after_final_insertion_s"].to_numpy(dtype=float)]
        )
        y = np.concatenate(
            [[0.0], frame["cumulative_crossing_fraction_of_inserted"].to_numpy(dtype=float)]
        )
        ax.plot(
            x,
            y,
            color=colour,
            linestyle=line,
            marker=marker,
            markevery=max(1, len(x) // 8),
            markersize=3.5,
            markerfacecolor=("white" if count == 6000 else colour),
            drawstyle="steps-post",
            label=rf"$N={count:,}$",
        )
    ax.axhline(0.95, color="#E69F00", linestyle=":", linewidth=1.0, label="95% collection")
    ax.axvline(0.0, color="#9CA3AF", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Time from feed completion (s)")
    ax.set_ylabel("Cumulative collected fraction")
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="best")

    for label, axis in zip(("(a)", "(b)", "(c)", "(d)"), axes.flat):
        axis.text(
            0.0,
            1.02,
            label,
            transform=axis.transAxes,
            fontweight="bold",
            va="bottom",
            ha="left",
            clip_on=False,
        )
    fig.tight_layout()
    fig.savefig(out_dir / "published_dispersion_validation.pdf")
    fig.savefig(out_dir / "published_dispersion_validation.eps", format="eps")
    fig.savefig(out_dir / "published_dispersion_validation.tiff", dpi=500)
    fig.savefig(out_dir / "published_dispersion_validation.png", dpi=500)
    plt.close(fig)


def plot_bounded_benchmark_evidence(
    metrics: pd.DataFrame,
    profiles: pd.DataFrame,
    events: pd.DataFrame,
    experiment: pd.DataFrame,
    published_calculation: pd.DataFrame | None,
    out_dir: Path,
) -> None:
    """Plot a matched 6,000-particle comparison without implying terminal validation."""
    configure_plot_style()
    runs = {
        mode: _complete_run_id(
            metrics,
            fine_particles=BED_MODE_COMPARISON_PARTICLE_COUNT,
            bed_mode=mode,
        )
        for mode in ("frozen", "dynamic")
    }
    styles = {
        "frozen": ("#2F5597", "o", "--", "white"),
        "dynamic": ("#D55E00", "s", "-", "#D55E00"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))

    ax = axes[0, 0]
    ax.errorbar(
        experiment["radius_mm"].to_numpy(dtype=float),
        experiment["experimental_collection_ratio"].to_numpy(dtype=float),
        yerr=experiment["digitization_tolerance_collection_ratio"].to_numpy(dtype=float),
        fmt="D-",
        color="#1B4F72",
        markerfacecolor="#1B4F72",
        capsize=2.0,
        elinewidth=0.75,
        label="Kikuchi et al. experiment",
    )
    if published_calculation is not None:
        ax.plot(
            published_calculation["radius_mm"].to_numpy(dtype=float),
            published_calculation[
                "published_calculation_collection_ratio"
            ].to_numpy(dtype=float),
            "s--",
            color="#6B7280",
            markerfacecolor="white",
            label="Kikuchi et al. DEM",
        )
    dynamic_profile = profiles[profiles["run_id"] == runs["dynamic"]]
    dynamic_metric = metrics[metrics["run_id"] == runs["dynamic"]].iloc[0]
    ax.plot(
        dynamic_profile["radius_mm"].to_numpy(dtype=float),
        dynamic_profile["collection_ratio"].to_numpy(dtype=float),
        "o-",
        color="#009E73",
        markerfacecolor="#009E73",
        label=f"Present DEM ({float(dynamic_metric['crossing_fraction']):.1%} collected)",
    )
    ax.axhline(
        1.0,
        color="#E69F00",
        linestyle=":",
        linewidth=1.0,
        label="Uniform areal baseline",
    )
    ax.set_xlabel("Collection radius (mm)")
    ax.set_ylabel("Area-normalized collection ratio")
    ordered_benchmark_legend(ax)

    ax = axes[0, 1]
    for mode in ("frozen", "dynamic"):
        colour, marker, line, face = styles[mode]
        radial = np.sort(
            1000.0
            * events.loc[
                events["run_id"].eq(runs[mode]), "crossing_radius_m"
            ].to_numpy(dtype=float)
        )
        if radial.size == 0:
            raise ValueError(f"Bounded benchmark lacks collected particles for {mode} bed")
        ax.step(
            radial,
            np.arange(1, radial.size + 1, dtype=float) / radial.size,
            where="post",
            color=colour,
            linestyle=line,
            label=f"{mode.capitalize()} bed",
        )
        indices = np.linspace(0, radial.size - 1, min(9, radial.size), dtype=int)
        ax.plot(
            radial[indices],
            (indices + 1) / radial.size,
            linestyle="none",
            marker=marker,
            markerfacecolor=face,
            markeredgecolor=colour,
            markersize=3.5,
        )
    ax.set_xlabel("Collection radius (mm)")
    ax.set_ylabel("Collected-particle radial CDF")
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="best")

    ax = axes[1, 0]
    for mode in ("frozen", "dynamic"):
        colour, marker, line, face = styles[mode]
        frame = profiles[profiles["run_id"] == runs[mode]]
        ax.plot(
            frame["radius_mm"].to_numpy(dtype=float),
            frame["collection_ratio"].to_numpy(dtype=float),
            color=colour,
            marker=marker,
            linestyle=line,
            markerfacecolor=face,
            label=f"{mode.capitalize()} bed",
        )
    ax.set_xlabel("Collection radius (mm)")
    ax.set_ylabel("Area-normalized collection ratio")
    ax.legend(loc="best")

    ax = axes[1, 1]
    for mode in ("frozen", "dynamic"):
        colour, marker, line, face = styles[mode]
        frame = events[events["run_id"] == runs[mode]].sort_values(
            "elapsed_after_final_insertion_s"
        )
        if frame.empty:
            raise ValueError(f"Bounded benchmark lacks first-passage events for {mode} bed")
        x = np.concatenate(
            [[float(frame["elapsed_after_final_insertion_s"].iloc[0])],
             frame["elapsed_after_final_insertion_s"].to_numpy(dtype=float)]
        )
        y = np.concatenate(
            [[0.0], frame["cumulative_crossing_fraction_of_inserted"].to_numpy(dtype=float)]
        )
        ax.plot(
            x,
            y,
            color=colour,
            linestyle=line,
            marker=marker,
            markevery=max(1, len(x) // 8),
            markersize=3.5,
            markerfacecolor=face,
            drawstyle="steps-post",
            label=f"{mode.capitalize()} bed",
        )
    ax.axhline(0.95, color="#E69F00", linestyle=":", linewidth=1.0, label="95% criterion")
    ax.axvline(0.0, color="#9CA3AF", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Time from feed completion (s)")
    ax.set_ylabel("Cumulative collected fraction")
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="best")

    for label, axis in zip(("(a)", "(b)", "(c)", "(d)"), axes.flat):
        axis.text(
            0.0,
            1.02,
            label,
            transform=axis.transAxes,
            fontweight="bold",
            va="bottom",
            ha="left",
            clip_on=False,
        )
    fig.tight_layout()
    for suffix, kwargs in (
        ("pdf", {}),
        ("eps", {"format": "eps"}),
        ("tiff", {"dpi": 500}),
        ("png", {"dpi": 500}),
    ):
        fig.savefig(out_dir / f"published_dispersion_validation.{suffix}", **kwargs)
    plt.close(fig)


def main() -> int:
    """Audit all benchmark cases and create tables, metrics, and a figure."""
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    full_manifest = pd.read_csv(manifest_path)
    manifest = select_manifest_cases(full_manifest, args.run_id)
    experiment_path = Path(args.experiment).resolve()
    experiment = pd.read_csv(experiment_path)
    calculation_path = (
        Path(args.published_calculation).resolve()
        if args.published_calculation
        else experiment_path.with_name("kikuchi2015_digitized_calculation_profile.csv")
    )
    published_calculation = (
        pd.read_csv(calculation_path) if calculation_path.is_file() else None
    )
    experimental_shape = radial_shape_descriptors(
        experiment, "experimental_collection_ratio"
    )
    published_shape = (
        radial_shape_descriptors(
            published_calculation,
            "published_calculation_collection_ratio",
        )
        if published_calculation is not None
        else None
    )
    published_against_experiment = (
        comparison_metrics(
            published_calculation.rename(
                columns={
                    "published_calculation_collection_ratio": "collection_ratio"
                }
            ),
            experiment,
        )
        if published_calculation is not None
        else None
    )
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    profile_rows: list[pd.DataFrame] = []
    centered_profile_rows: list[pd.DataFrame] = []
    metric_rows: list[dict[str, object]] = []
    event_rows: list[pd.DataFrame] = []
    for record in manifest.to_dict(orient="records"):
        case_dir = Path(str(record["case_dir"]))
        if case_dir.exists():
            events, maximum_observed_in_domain, final_step = first_crossing_events(case_dir)
        else:
            events, maximum_observed_in_domain, final_step = pd.DataFrame(), 0, None
        crossed = (
            dict(zip(events["particle_id"].astype(int), events["crossing_radius_m"].astype(float)))
            if not events.empty else {}
        )
        interpolated_count = int(events["interpolated"].sum()) if not events.empty else 0
        fallback_count = len(events) - interpolated_count
        conservation = audit_transport_log_conservation(case_dir)
        inserted = realized_supplied_count(conservation, maximum_observed_in_domain)
        if not events.empty:
            case_events = events.copy()
            case_events.insert(0, "run_id", record["run_id"])
            case_events["cumulative_crossed_count"] = np.arange(1, len(case_events) + 1)
            case_events["cumulative_crossing_fraction_of_inserted"] = (
                case_events["cumulative_crossed_count"] / inserted
            )
            insertion_final_step = conservation["insertion_final_step"]
            case_events["elapsed_after_final_insertion_s"] = (
                np.nan if insertion_final_step is None else
                (case_events["crossing_step"] - float(insertion_final_step)) * BENCHMARK_DT_S
            )
            event_rows.append(case_events)
        crossing_radii = np.asarray(list(crossed.values()), dtype=float)
        supplied_profile = area_normalized_collection_ratio(
            crossing_radii, normalization_count=inserted
        )
        within_collection_count = int(supplied_profile["crossing_count"].sum())
        outside_collection_count = len(crossed) - within_collection_count
        profile = area_normalized_collection_ratio(
            crossing_radii, normalization_count=within_collection_count
        )
        profile["supplied_normalization_count"] = inserted
        profile["supplied_normalized_collection_ratio"] = supplied_profile[
            "collection_ratio"
        ].to_numpy(dtype=float)
        source_profile_integral = integrated_collection_fraction(
            profile, "collection_ratio"
        )
        integrated_profile_fraction = integrated_collection_fraction(
            profile, "supplied_normalized_collection_ratio"
        )
        count_based_profile_fraction = (
            float("nan") if inserted == 0 else within_collection_count / inserted
        )
        profile_mass_balance_error = (
            float("nan")
            if not np.isfinite(count_based_profile_fraction)
            else integrated_profile_fraction - count_based_profile_fraction
        )
        profile.insert(0, "run_id", record["run_id"])
        profile_rows.append(profile)
        collected_shape = radial_shape_descriptors(profile, "collection_ratio")
        centered_profile = area_normalized_collection_ratio(
            crossing_radii,
            RING_CENTERED_EDGES_M,
            normalization_count=within_collection_count,
        )
        centered_supplied_profile = area_normalized_collection_ratio(
            crossing_radii,
            RING_CENTERED_EDGES_M,
            normalization_count=inserted,
        )
        centered_profile["supplied_normalization_count"] = inserted
        centered_profile["supplied_normalized_collection_ratio"] = (
            centered_supplied_profile["collection_ratio"].to_numpy(dtype=float)
        )
        centered_profile.insert(0, "run_id", record["run_id"])
        centered_profile_rows.append(centered_profile)
        metrics = comparison_metrics(profile, experiment)
        published_calculation_metrics = (
            comparison_metrics_against_reference(
                profile,
                published_calculation,
                "published_calculation_collection_ratio",
            )
            if published_calculation is not None
            else {key: float("nan") for key in metrics}
        )
        centered_metrics = comparison_metrics(centered_profile, experiment)
        final_restart = case_dir / f"{record['run_id']}.restart"
        final_dump = case_dir / f"{record['run_id']}_fine_final.dump"
        feed_complete, post_feed_s, post_feed_complete = post_feed_state(
            inserted,
            int(record["fine_particles"]),
            final_step,
            conservation["insertion_final_step"],
            args.required_postfeed_s,
        )
        status = (
            "complete"
            if final_restart.is_file()
            and final_restart.stat().st_size > 0
            and final_dump.is_file()
            and final_dump.stat().st_size > 0
            and feed_complete
            and post_feed_complete
            and conservation["thermo_atom_conservation_passed"]
            and not conservation["solver_fatal_signature"]
            else "incomplete"
        )
        metric_rows.append(
            {
                **record,
                "status": status,
                "inserted_final": inserted,
                "maximum_observed_in_domain": maximum_observed_in_domain,
                "feed_complete": feed_complete,
                "required_post_feed_observation_time_s": args.required_postfeed_s,
                "post_feed_window_complete": post_feed_complete,
                "profile_normalization_count": within_collection_count,
                "profile_normalization_basis": "particles_collected_within_reported_50mm_radius",
                "supplied_profile_normalization_count": inserted,
                "supplied_profile_normalization_basis": "realized_inserted_particle_count",
                "crossed_count": len(crossed),
                "crossing_fraction": 0.0 if inserted == 0 else len(crossed) / inserted,
                "unresolved_removed_without_crossing": max(
                    0,
                    int(conservation["inferred_removed_final"] or 0) - len(crossed),
                ),
                "within_collection_radius_count": within_collection_count,
                "outside_collection_radius_count": outside_collection_count,
                "profile_integrated_collection_fraction": integrated_profile_fraction,
                "profile_count_based_collection_fraction": count_based_profile_fraction,
                "profile_mass_balance_error": profile_mass_balance_error,
                "source_profile_integrated_fraction": source_profile_integral,
                "collected_mean_radius_mm": collected_shape["mean_radius_mm"],
                "experimental_mean_radius_mm": experimental_shape["mean_radius_mm"],
                "published_calculation_mean_radius_mm": (
                    float("nan")
                    if published_shape is None
                    else published_shape["mean_radius_mm"]
                ),
                "published_calculation_vs_experiment_rmse_normalized_by_experimental_range": (
                    float("nan")
                    if published_against_experiment is None
                    else published_against_experiment[
                        "rmse_normalized_by_experimental_range"
                    ]
                ),
                "published_calculation_vs_experiment_radial_total_variation_distance": (
                    float("nan")
                    if published_against_experiment is None
                    else published_against_experiment[
                        "radial_total_variation_distance"
                    ]
                ),
                "published_calculation_vs_experiment_radial_wasserstein_distance_m": (
                    float("nan")
                    if published_against_experiment is None
                    else published_against_experiment[
                        "radial_wasserstein_distance_m"
                    ]
                ),
                "interpolated_crossing_count": interpolated_count,
                "fallback_crossing_count": fallback_count,
                "requested_particle_rate_s": requested_particle_rate(case_dir),
                "realized_feed_duration_s": (
                    float("nan")
                    if conservation["insertion_final_step"] is None
                    else int(conservation["insertion_final_step"]) * BENCHMARK_DT_S
                ),
                "realized_particle_rate_s": (
                    float("nan")
                    if conservation["insertion_final_step"] is None
                    or int(conservation["insertion_final_step"]) <= 0
                    else inserted
                    / (int(conservation["insertion_final_step"]) * BENCHMARK_DT_S)
                ),
                "realized_mass_rate_kg_s": (
                    float("nan")
                    if conservation["insertion_final_step"] is None
                    or int(conservation["insertion_final_step"]) <= 0
                    else inserted
                    / (int(conservation["insertion_final_step"]) * BENCHMARK_DT_S)
                    * (4.0 / 3.0)
                    * np.pi
                    * FINE_RADIUS_M**3
                    * FINE_DENSITY_KG_M3
                ),
                "post_feed_observation_time_s": post_feed_s,
                "interpolated_crossing_fraction": (
                    float("nan") if len(crossed) == 0 else interpolated_count / len(crossed)
                ),
                "final_timestep": final_step,
                **conservation,
                **metrics,
                **{
                    f"published_calculation_{key}": value
                    for key, value in published_calculation_metrics.items()
                },
                **{f"centered_marker_{key}": value for key, value in centered_metrics.items()},
            }
        )
    profiles = pd.concat(profile_rows, ignore_index=True)
    centered_profiles = pd.concat(centered_profile_rows, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    event_table = (
        pd.concat(event_rows, ignore_index=True)
        if event_rows else pd.DataFrame(
            columns=[
                "run_id", "particle_id", "crossing_step", "crossing_radius_m",
                "interpolated", "cumulative_crossed_count",
                "cumulative_crossing_fraction_of_inserted", "elapsed_after_final_insertion_s",
            ]
        )
    )
    profiles.to_csv(out_dir / "radial_collection_profiles.csv", index=False)
    centered_profiles.to_csv(out_dir / "radial_collection_profiles_centered_marker_sensitivity.csv", index=False)
    metrics.to_csv(out_dir / "published_dispersion_validation_metrics.csv", index=False)
    event_table.to_csv(out_dir / "published_dispersion_first_passage_events.csv", index=False)
    if args.run_id is not None:
        selected_metric = metrics.iloc[0]
        run_id = str(selected_metric["run_id"])
        measured = profiles[profiles["run_id"] == run_id]
        selected_events = event_table[event_table["run_id"] == run_id]
        evolution = cumulative_radial_shape_evolution(
            selected_events,
            int(selected_metric["inserted_final"]),
            experiment,
        )
        evolution.to_csv(
            out_dir / "preliminary_single_case_radial_shape_evolution.csv",
            index=False,
        )
        evolution_summary = summarize_radial_shape_evolution(evolution)
        bootstrap = bootstrap_radial_shape_uncertainty(
            selected_events["crossing_radius_m"].to_numpy(dtype=float),
            experiment,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        )
        (out_dir / "preliminary_single_case_radial_shape_bootstrap.json").write_text(
            strict_json_dumps(bootstrap), encoding="utf-8"
        )
        present_shape = radial_shape_descriptors(measured, "collection_ratio")
        terminal_status = terminal_profile_status(
            selected_events,
            final_step=int(selected_metric["final_timestep"]),
            supplied_particles=int(selected_metric["inserted_final"]),
        )
        tail_windows = arrival_tail_windows(
            selected_events,
            final_step=int(selected_metric["final_timestep"]),
            supplied_particles=int(selected_metric["inserted_final"]),
        )
        tail_windows.to_csv(
            out_dir / "preliminary_single_case_arrival_tail_windows.csv",
            index=False,
        )
        summary = {
            "analysis_scope": "single_case_current_output",
            "run_id": run_id,
            "trajectory_status": str(selected_metric["status"]),
            "inserted_particles": int(selected_metric["inserted_final"]),
            "crossed_particles": int(selected_metric["crossed_count"]),
            "crossing_fraction": float(selected_metric["crossing_fraction"]),
            "post_feed_observation_time_s": float(
                selected_metric["post_feed_observation_time_s"]
            ),
            **terminal_status,
            "experimental_rmse": float(selected_metric["rmse"]),
            "experimental_rmse_digitization_lower": float(
                selected_metric["rmse_lower_bound_digitization"]
            ),
            "experimental_rmse_digitization_upper": float(
                selected_metric["rmse_upper_bound_digitization"]
            ),
            "experimental_rmse_digitization_scope": (
                "Deterministic pointwise envelope from the declared digitization "
                "tolerance; not a confidence interval."
            ),
            "experimental_rmse_normalized_by_range": float(
                selected_metric["rmse_normalized_by_experimental_range"]
            ),
            "experimental_pearson_correlation": float(
                selected_metric["correlation"]
            ),
            "experimental_shape_total_variation_distance": float(
                selected_metric["radial_total_variation_distance"]
            ),
            "experimental_shape_wasserstein_distance_mm": float(
                selected_metric["radial_wasserstein_distance_m"] * 1000.0
            ),
            "rmse_skill_vs_uniform_areal": float(
                selected_metric["rmse_skill_vs_uniform_areal"]
            ),
            "total_variation_skill_vs_uniform_areal": float(
                selected_metric["total_variation_skill_vs_uniform_areal"]
            ),
            "wasserstein_skill_vs_uniform_areal": float(
                selected_metric["wasserstein_skill_vs_uniform_areal"]
            ),
            "present_collected_particle_shape": present_shape,
            "experimental_shape": experimental_shape,
            "present_vs_published_calculation_rmse": float(
                selected_metric["published_calculation_rmse"]
            ),
            "present_vs_published_calculation_pearson_correlation": float(
                selected_metric["published_calculation_correlation"]
            ),
            "published_calculation_shape": published_shape,
            "published_calculation_vs_experiment_rmse": (
                None
                if published_against_experiment is None
                else float(published_against_experiment["rmse"])
            ),
            "published_calculation_vs_experiment_rmse_normalized_by_range": (
                None
                if published_against_experiment is None
                else float(
                    published_against_experiment[
                        "rmse_normalized_by_experimental_range"
                    ]
                )
            ),
            "published_calculation_vs_experiment_pearson_correlation": (
                None
                if published_against_experiment is None
                else float(published_against_experiment["correlation"])
            ),
            "published_calculation_vs_experiment_shape_total_variation_distance": (
                None
                if published_against_experiment is None
                else float(published_against_experiment["radial_total_variation_distance"])
            ),
            "published_calculation_vs_experiment_shape_wasserstein_distance_mm": (
                None
                if published_against_experiment is None
                else float(
                    published_against_experiment["radial_wasserstein_distance_m"]
                    * 1000.0
                )
            ),
            "interpretation": (
                "A completed fixed-duration trajectory is reported as a bounded "
                "finite-window external comparison unless both predeclared terminal "
                "conditions are met; uncollected particles are not imputed."
            ),
            "radial_shape_evolution_path": (
                "preliminary_single_case_radial_shape_evolution.csv"
            ),
            "arrival_tail_windows_path": (
                "preliminary_single_case_arrival_tail_windows.csv"
            ),
            "arrival_tail_windows": tail_windows.to_dict(orient="records"),
            "radial_shape_bootstrap_path": (
                "preliminary_single_case_radial_shape_bootstrap.json"
            ),
            "radial_shape_evolution_summary": evolution_summary,
            "radial_shape_evolution_figure": (
                "preliminary_single_case_radial_shape_evolution.png"
            ),
        }
        (out_dir / "preliminary_single_case_summary.json").write_text(
            strict_json_dumps(summary), encoding="utf-8"
        )
        configure_plot_style()
        fig, ax = plt.subplots(figsize=(3.35, 2.65))
        ax.errorbar(
            experiment["radius_mm"].to_numpy(dtype=float),
            experiment["experimental_collection_ratio"].to_numpy(dtype=float),
            yerr=experiment["digitization_tolerance_collection_ratio"].to_numpy(dtype=float),
            fmt="D-",
            color="#2F5597",
            markerfacecolor="#2F5597",
            capsize=2.0,
            elinewidth=0.75,
            label="Kikuchi et al. experiment",
        )
        if published_calculation is not None:
            ax.plot(
                published_calculation["radius_mm"].to_numpy(dtype=float),
                published_calculation[
                    "published_calculation_collection_ratio"
                ].to_numpy(dtype=float),
                "s--",
                color="#5B6573",
                markerfacecolor="white",
                label="Kikuchi et al. DEM",
            )
        ax.axhline(
            1.0,
            color="#B0B0B0",
            linestyle=":",
            linewidth=1.0,
            label="Uniform areal baseline",
        )
        ax.plot(
            measured["radius_mm"].to_numpy(dtype=float),
            measured["collection_ratio"].to_numpy(dtype=float),
            "o-.",
            color="#009E73",
            markerfacecolor="#009E73",
            label=f"Present DEM ({summary['crossing_fraction']:.1%} collected)",
        )
        ax.set_xlabel("Collection radius (mm)")
        ax.set_ylabel("Area-normalized collection ratio")
        ordered_benchmark_legend(ax)
        for suffix, kwargs in (
            ("pdf", {}),
            ("eps", {"format": "eps"}),
            ("tiff", {"dpi": 500}),
            ("png", {"dpi": 500}),
        ):
            fig.savefig(out_dir / f"preliminary_single_case_profile.{suffix}", **kwargs)
        plt.close(fig)

        x_percent = (
            evolution["cumulative_fraction_of_supplied"].to_numpy(dtype=float) * 100.0
        )
        fig, axes = plt.subplots(3, 1, figsize=(3.35, 5.0), sharex=True)
        axes[0].plot(
            x_percent,
            evolution["mean_radius_mm"].to_numpy(dtype=float),
            "o-",
            color="#009E73",
            markerfacecolor="#009E73",
        )
        axes[0].axhline(
            experimental_shape["mean_radius_mm"],
            color="#2F5597",
            linestyle="--",
            label="Experiment",
        )
        axes[0].set_ylabel("Mean radius (mm)")
        axes[0].legend(loc="best")
        axes[1].plot(
            x_percent,
            evolution[
                "shape_total_variation_distance_from_experiment"
            ].to_numpy(dtype=float),
            "s--",
            color="#D55E00",
            markerfacecolor="white",
        )
        axes[1].set_ylabel("Total variation")
        axes[2].plot(
            x_percent,
            evolution[
                "shape_wasserstein_distance_from_experiment_mm"
            ].to_numpy(dtype=float),
            "^-.",
            color="#E69F00",
            markerfacecolor="#E69F00",
        )
        axes[2].set_ylabel("Wasserstein distance (mm)")
        axes[2].set_xlabel("Collected fraction of supplied particles (%)")
        for label, axis in zip(("(a)", "(b)", "(c)"), axes):
            axis.text(
                -0.10,
                1.02,
                label,
                transform=axis.transAxes,
                fontweight="bold",
                va="bottom",
                clip_on=False,
            )
        fig.tight_layout()
        for suffix, kwargs in (
            ("pdf", {}),
            ("eps", {"format": "eps"}),
            ("tiff", {"dpi": 500}),
            ("png", {"dpi": 500}),
        ):
            fig.savefig(
                out_dir / f"preliminary_single_case_radial_shape_evolution.{suffix}",
                **kwargs,
            )
        plt.close(fig)
        print(strict_json_dumps(summary))
        return 0

    nominal_cv = 1.0
    nominal_e = 0.5
    # The published source used 60,000 particles. Smaller source counts test
    # profile convergence; they do not replace the source-count comparison.
    comparison_mode = str(args.comparison_mode)
    nominal_n = (
        BED_MODE_COMPARISON_PARTICLE_COUNT
        if comparison_mode == "bounded"
        else PUBLISHED_SOURCE_PARTICLE_COUNT
    )
    bed_mode_pair_n = BED_MODE_COMPARISON_PARTICLE_COUNT
    nominal_bed = 401
    source_bed_mode = str(args.source_bed_mode)
    sample_subset = source_count_series_mask(
        manifest,
        source_bed_mode,
        bed_seed=nominal_bed,
        restitution=nominal_e,
        characteristic_velocity_m_s=nominal_cv,
    )
    sample_convergence = sensitivity_comparison_table(
        profiles, manifest, sample_subset, "fine_particles", nominal_n
    )
    sample_convergence.to_csv(
        out_dir / "published_dispersion_sample_size_convergence.csv", index=False
    )

    bed_subset = (
        (manifest["fine_particles"] == bed_mode_pair_n)
        & np.isclose(manifest["restitution"], nominal_e)
        & np.isclose(manifest["characteristic_velocity_m_s"], nominal_cv)
        & (manifest["bed_mode"] == source_bed_mode)
    )
    bed_runs = set(manifest.loc[bed_subset, "run_id"].astype(str))
    bed_profiles = profiles[profiles["run_id"].isin(bed_runs)].merge(
        manifest[["run_id", "bed_seed"]], on="run_id", validate="many_to_one"
    )
    bed_summary = (
        bed_profiles.groupby("radius_mm", as_index=False)["collection_ratio"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
        .rename(
            columns={
                "count": "bed_count",
                "mean": "collection_ratio_mean",
                "std": "collection_ratio_sd",
                "min": "collection_ratio_min",
                "max": "collection_ratio_max",
            }
        )
    )
    bed_summary.to_csv(out_dir / "published_dispersion_bed_seed_summary.csv", index=False)

    restitution_subset = (
        (manifest["bed_seed"] == nominal_bed)
        & (manifest["fine_particles"] == bed_mode_pair_n)
        & np.isclose(manifest["characteristic_velocity_m_s"], nominal_cv)
        & (manifest["bed_mode"] == source_bed_mode)
    )
    restitution_sensitivity = sensitivity_comparison_table(
        profiles, manifest, restitution_subset, "restitution", nominal_e
    )
    restitution_sensitivity.to_csv(
        out_dir / "published_dispersion_restitution_sensitivity.csv", index=False
    )

    velocity_subset = (
        (manifest["bed_seed"] == nominal_bed)
        & (manifest["fine_particles"] == bed_mode_pair_n)
        & np.isclose(manifest["restitution"], nominal_e)
        & (manifest["bed_mode"] == source_bed_mode)
    )
    velocity_sensitivity = sensitivity_comparison_table(
        profiles,
        manifest,
        velocity_subset,
        "characteristic_velocity_m_s",
        nominal_cv,
    )
    velocity_sensitivity.to_csv(
        out_dir / "published_dispersion_characteristic_velocity_sensitivity.csv",
        index=False,
    )
    mode_subset = manifest[
        (manifest["bed_seed"] == nominal_bed)
        & (manifest["fine_particles"] == bed_mode_pair_n)
        & np.isclose(manifest["restitution"], nominal_e)
        & np.isclose(manifest["characteristic_velocity_m_s"], nominal_cv)
    ]
    frozen_rows = mode_subset[mode_subset["bed_mode"] == "frozen"]
    dynamic_rows = mode_subset[mode_subset["bed_mode"] == "dynamic"]
    if len(frozen_rows) == 1 and len(dynamic_rows) == 1:
        frozen_run = str(frozen_rows.iloc[0]["run_id"])
        dynamic_run = str(dynamic_rows.iloc[0]["run_id"])
        bed_mode_sensitivity = pd.DataFrame(
            [
                {
                    "reference_run_id": frozen_run,
                    "candidate_run_id": dynamic_run,
                    "reference_bed_mode": "frozen",
                    "candidate_bed_mode": "dynamic",
                    **profile_pair_metrics(
                        profiles[profiles["run_id"] == dynamic_run],
                        profiles[profiles["run_id"] == frozen_run],
                    ),
                }
            ]
        )
    else:
        bed_mode_sensitivity = pd.DataFrame()
    bed_mode_sensitivity.to_csv(
        out_dir / "published_dispersion_bed_mode_sensitivity.csv", index=False
    )
    formal_uncertainty: dict[str, object] = {
        "status": (
            "complete"
            if len(metrics) == len(manifest) and metrics["status"].eq("complete").all()
            else "partial"
        ),
        "resamples": int(args.bootstrap_resamples),
        "seed": int(args.bootstrap_seed),
        "case_intervals": {},
        "comparisons": {},
        "interpretation": (
            "Particle-level resampling quantifies finite collected-count uncertainty "
            "conditional on each completed DEM realization. It is not a substitute "
            "for independent packed-bed realizations."
        ),
    }
    case_intervals = formal_uncertainty["case_intervals"]
    assert isinstance(case_intervals, dict)
    for run_index, run_id in enumerate(manifest["run_id"].astype(str)):
        radii = event_table.loc[
            event_table["run_id"].eq(run_id), "crossing_radius_m"
        ].to_numpy(dtype=float)
        case_intervals[run_id] = bootstrap_radial_shape_uncertainty(
            radii,
            experiment,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed + run_index,
        )

    def run_radii(run_id: str) -> np.ndarray:
        return event_table.loc[
            event_table["run_id"].eq(run_id), "crossing_radius_m"
        ].to_numpy(dtype=float)

    comparisons = formal_uncertainty["comparisons"]
    assert isinstance(comparisons, dict)
    source_rows = manifest.loc[sample_subset]
    source_reference = source_rows[source_rows["fine_particles"].eq(nominal_n)]
    if len(source_reference) == 1:
        reference_run = str(source_reference.iloc[0]["run_id"])
        candidates = source_rows[source_rows["fine_particles"].lt(nominal_n)].sort_values(
            "fine_particles"
        )
        for offset, (_, candidate) in enumerate(candidates.iterrows(), start=1):
            candidate_run = str(candidate["run_id"])
            candidate_n = int(candidate["fine_particles"])
            comparisons[
                f"{source_bed_mode}_n{candidate_n}_vs_n{nominal_n}"
            ] = {
                "candidate_run_id": candidate_run,
                "reference_run_id": reference_run,
                **bootstrap_radial_shape_difference(
                    run_radii(candidate_run),
                    run_radii(reference_run),
                    n_resamples=args.bootstrap_resamples,
                    seed=args.bootstrap_seed + 100 + offset,
                ),
            }
    if len(dynamic_rows) == 1 and len(frozen_rows) == 1:
        candidate_run = str(dynamic_rows.iloc[0]["run_id"])
        reference_run = str(frozen_rows.iloc[0]["run_id"])
        comparisons["dynamic_n6000_vs_frozen_n6000"] = {
            "candidate_run_id": candidate_run,
            "reference_run_id": reference_run,
            **bootstrap_radial_shape_difference(
                run_radii(candidate_run),
                run_radii(reference_run),
                n_resamples=args.bootstrap_resamples,
                seed=args.bootstrap_seed + 202,
            ),
        }
    formal_uncertainty_path = (
        out_dir / "published_dispersion_formal_uncertainty.json"
    )
    formal_uncertainty_path.write_text(
        strict_json_dumps(formal_uncertainty), encoding="utf-8"
    )
    bed_seeds = sorted(int(value) for value in manifest["bed_seed"].unique())
    bed_audit = audit_benchmark_beds(manifest_path.parent, bed_seeds)
    bed_audit.to_csv(out_dir / "published_benchmark_bed_structure.csv", index=False)
    summary = {
        "complete_cases": int((metrics["status"] == "complete").sum()),
        "total_cases": len(metrics),
        "frozen_transport_cases": int((manifest["bed_mode"] == "frozen").sum()),
        "dynamic_bed_sensitivity_cases": int((manifest["bed_mode"] == "dynamic").sum()),
        "source_count_bed_mode": source_bed_mode,
        "comparison_mode": comparison_mode,
        "validation_claim_allowed": comparison_mode == "formal",
        "complete_beds": int((bed_audit["status"] == "complete").sum()),
        "sample_size_cases": len(sample_convergence),
        "bed_seed_cases": len(bed_runs),
        "restitution_cases": len(restitution_sensitivity),
        "characteristic_velocity_cases": len(velocity_sensitivity),
        "binning_convention": "Published marker radius treated as the outer radius of each concentric collection site.",
        "binning_sensitivity": "Alternative boundaries place reported marker radii at annulus centers; source annular boundaries are not reported.",
        "source_geometry": "The experimental acrylic tube and the source DEM cylinder are both 100 mm in diameter. The separately reported 90 mm dimension belongs to the glass funnel. All nine Figure 4 radii are retained.",
        "validation_boundary": "Gravity/contact-driven radial dispersion only; not gas-solid coupling validation.",
        "published_calculation_comparison_reported": (
            published_calculation is not None
        ),
        "published_calculation_role": (
            "Implementation/reproduction consistency with the source paper's DEM curve; "
            "kept separate from the experimental external-validation gate."
        ),
        "published_calculation_profile_path": (
            str(calculation_path) if published_calculation is not None else None
        ),
        "formal_uncertainty_status": formal_uncertainty["status"],
        "formal_uncertainty_path": str(formal_uncertainty_path),
        "experimental_profile_area_integral": integrated_collection_fraction(
            experiment, "experimental_collection_ratio"
        ),
        "experimental_profile_area_integral_digitization_tolerance": integrated_collection_fraction(
            experiment, "digitization_tolerance_collection_ratio"
        ),
        "published_calculation_profile_area_integral": (
            integrated_collection_fraction(
                published_calculation,
                "published_calculation_collection_ratio",
            )
            if published_calculation is not None
            else None
        ),
        "profile_area_integral_interpretation": (
            "The source Eq. (5) does not identify whether total powder means "
            "total collected or total supplied. These profile-area integrals "
            "therefore cannot establish a terminal collection fraction."
        ),
    }
    (out_dir / "published_dispersion_validation_audit.json").write_text(
        strict_json_dumps(summary), encoding="utf-8"
    )

    selected = metrics[
        (metrics["bed_seed"] == 401)
        & (metrics["fine_particles"] == nominal_n)
        & np.isclose(metrics["restitution"], 0.5)
        & np.isclose(metrics["characteristic_velocity_m_s"], 1.0)
        & (metrics["bed_mode"] == source_bed_mode)
    ]
    if len(selected) == 1 and selected.iloc[0]["status"] == "complete":
        plot_final_benchmark_evidence(
            metrics,
            profiles,
            event_table,
            experiment,
            published_calculation,
            source_bed_mode,
            out_dir,
            comparison_mode=comparison_mode,
        )
    print(strict_json_dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
