#!/usr/bin/env python3
"""Audit and analyze open-outlet Paper 1 rescue trajectories.

Breakthrough is defined as the first bracketed crossing of the physical outlet
plane by a type-2 particle centre. A downstream observation buffer precedes an
open nonperiodic boundary. Saved IDs, solver insertion histories, thermo atom
counts, and monotone removals are reconciled before a case is accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree


TIMESTEP_RE = re.compile(r"_type2_(\d+)\.dump$")
SOLVER_FATAL_RE = re.compile(
    r"ERROR:|MPI_ABORT|Segmentation fault|\bKilled\b|Lost atoms",
    flags=re.IGNORECASE,
)
SOLVER_CONTINUATION_MARKER_RE = re.compile(
    r"(?m)^(?:CHECKPOINT|POWER_INTERRUPTION)_CONTINUATION_START step=(\d+)\s*$"
)
READ_RESTART_STEP_RE = re.compile(
    r"(?m)^\s*read_restart\s+\S*?(\d+)\.restart\s*$"
)
THERMO_ATOMS_RE = re.compile(r"(?m)^\s*(\d+)\s+(\d+)\s+[-+0-9.eE]+")
THERMO_EVIDENCE_RE = re.compile(
    r"(?m)^\s*(\d+)\s+(\d+)\s+([-+0-9.eE]+)\s+"
    r"([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*$"
)
INSERTION_STEP_RE = re.compile(
    r"inserted\s+\d+\s+particle templates.*?at step\s+(\d+).*?"
    r"a total of\s+(\d+)\s+particle templates",
    re.IGNORECASE | re.DOTALL,
)
DEFAULT_OUTLET_M = 0.045
DEFAULT_TOTAL_INJECTED = 3000
DEFAULT_DT_S = 5.0e-10
MAX_BOUNDARY_PENETRATION_M = 1.0e-7


def current_solver_attempt_text(text: str) -> str:
    """Return the latest explicitly marked continuation attempt.

    Recovery logs are append-only. A failed continuation can therefore remain
    before a later successful attempt in the same file. Only text after the
    latest checkpoint or power-interruption marker describes the current
    attempt for fatal-error classification.
    """
    markers = list(SOLVER_CONTINUATION_MARKER_RE.finditer(text))
    return text if not markers else text[markers[-1].start() :]


def normalize_recovered_solver_stdout(text: str) -> tuple[str, dict[str, object]]:
    """Build one monotonic evidence stream from an append-only recovery log.

    Each continuation marker rolls the trajectory back to its own selected
    checkpoint. Applying only the latest marker is insufficient when a case
    has recovered more than once: stale output after an earlier rollback can
    otherwise be mistaken for valid insertion or particle removal. Markers
    are therefore applied chronologically, truncating the accumulated
    insertion and thermo records at every rollback. The raw suffix after the
    latest marker is retained for current-attempt diagnostics.
    """
    markers = list(SOLVER_CONTINUATION_MARKER_RE.finditer(text))
    if not markers:
        return text, {
            "checkpoint_continuation_count": 0,
            "checkpoint_continuation_step": None,
        }
    insertion: list[tuple[int, int]] = []
    thermo: list[tuple[int, int, str, str, str]] = []
    segment_start = 0
    for marker in markers:
        segment = text[segment_start : marker.start()]
        insertion.extend(
            (int(step), int(total))
            for step, total in INSERTION_STEP_RE.findall(segment)
        )
        thermo.extend(
            (int(step), int(atoms), dt_value, rayleigh, hertz)
            for step, atoms, dt_value, rayleigh, hertz in THERMO_EVIDENCE_RE.findall(
                segment
            )
        )
        checkpoint_step = int(marker.group(1))
        insertion = [
            (step, total) for step, total in insertion if step <= checkpoint_step
        ]
        thermo = [
            (step, atoms, dt_value, rayleigh, hertz)
            for step, atoms, dt_value, rayleigh, hertz in thermo
            if step <= checkpoint_step
        ]
        segment_start = marker.end()

    latest_marker = markers[-1]
    checkpoint_step = int(latest_marker.group(1))
    suffix = text[latest_marker.end() :]
    retained: list[str] = []
    for step, total in insertion:
        retained.extend(
            (
                f"inserted 0 particle templates at step {step}",
                f"a total of {total} particle templates inserted so far.",
            )
        )
    retained.extend(
        f"{step} {atoms} {dt_value} {rayleigh} {hertz}"
        for step, atoms, dt_value, rayleigh, hertz in thermo
    )
    retained.append(f"CHECKPOINT_CONTINUATION_START step={checkpoint_step}")
    retained.append(suffix)
    return "\n".join(retained), {
        "checkpoint_continuation_count": len(markers),
        "checkpoint_continuation_step": checkpoint_step,
        "checkpoint_continuation_steps": [
            int(marker.group(1)) for marker in markers
        ],
        "precheckpoint_insertion_samples_retained": len(insertion),
        "precheckpoint_thermo_samples_retained": len(thermo),
    }


def solver_stdout_text(case_dir: Path) -> tuple[str, list[str]]:
    """Merge the original and accelerated checkpoint stdout streams.

    The acceleration workflow deliberately writes a separate stdout file.  A
    synthetic continuation marker makes the existing rollback normalizer
    retain only pre-checkpoint history plus the accelerated suffix.
    """
    case_dir = case_dir.resolve()
    sources: list[str] = []
    parts: list[str] = []
    original = case_dir / "run_stdout.log"
    if original.is_file():
        parts.append(original.read_text(encoding="utf-8", errors="replace"))
        sources.append(original.name)
    continuations = (
        ("accelerated_run_stdout.log", "in.accelerated_checkpoint_continuation"),
        ("cloud_run_stdout.log", "in.cloud_checkpoint_continuation"),
    )
    for stdout_name, input_name in continuations:
        continuation_stdout = case_dir / stdout_name
        if not continuation_stdout.is_file():
            continue
        continuation_input = case_dir / input_name
        if not continuation_input.is_file():
            raise FileNotFoundError(
                f"{stdout_name} exists without its continuation input: "
                f"{continuation_input}"
            )
        match = READ_RESTART_STEP_RE.search(
            continuation_input.read_text(encoding="utf-8", errors="replace")
        )
        if match is None:
            raise ValueError(
                "cannot recover accelerated restart step from "
                f"{continuation_input}"
            )
        checkpoint_step = int(match.group(1))
        parts.append(
            f"CHECKPOINT_CONTINUATION_START step={checkpoint_step}\n"
            + continuation_stdout.read_text(encoding="utf-8", errors="replace")
        )
        sources.append(continuation_stdout.name)
    return "\n".join(parts), sources


def current_solver_stderr_path(case_dir: Path) -> Path:
    """Return stderr for the latest original, local-restart, or cloud attempt."""
    case_dir = case_dir.resolve()
    if (case_dir / "cloud_run_stdout.log").is_file():
        return case_dir / "cloud_run_stderr.log"
    if (case_dir / "accelerated_run_stdout.log").is_file():
        return case_dir / "accelerated_run_stderr.log"
    return case_dir / "run_stderr.log"


@dataclass(frozen=True)
class DumpFrame:
    """Type-2 particle state extracted from one LIGGGHTS custom dump."""

    timestep: int
    ids: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    vz: np.ndarray
    radii: np.ndarray


@dataclass(frozen=True)
class BedState:
    """Static type-1 particle centres and radii used for proximity diagnostics."""

    centers: np.ndarray
    radii: np.ndarray
    source_path: Path


def file_sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest for one evidence input."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, help="Runnable DEM project root.")
    parser.add_argument("--manifest", required=True, help="Run-level rescue manifest CSV.")
    parser.add_argument(
        "--input-audit",
        default=None,
        help="Formal input audit proving that x-high is the only removal boundary.",
    )
    parser.add_argument("--out-dir", required=True, help="Directory for audited CSV/JSON outputs.")
    parser.add_argument("--outlet", type=float, default=DEFAULT_OUTLET_M, help="Physical outlet x coordinate in m.")
    parser.add_argument("--dt", type=float, default=DEFAULT_DT_S, help="DEM time step in s.")
    parser.add_argument("--n-bins", type=int, default=45, help="Number of axial deposition bins.")
    parser.add_argument(
        "--landmark-age",
        type=float,
        default=LANDMARK_AGE_SINCE_FIRST_OBSERVATION_S,
        help="Common age since first observation for pathway descriptors, in s.",
    )
    parser.add_argument(
        "--analysis-end-step",
        type=int,
        default=None,
        help="Optional absolute timestep cap for a completed common-horizon analysis.",
    )
    parser.add_argument(
        "--analysis-end-time",
        type=float,
        default=None,
        help="Expected elapsed simulation time corresponding to --analysis-end-step.",
    )
    parser.add_argument(
        "--allow-horizon-without-final-restart",
        action="store_true",
        help=(
            "Accept exact dump coverage at --analysis-end-step without requiring "
            "the longer parent trajectory to have written its final restart."
        ),
    )
    return parser.parse_args()


def timestep_from_name(path: Path) -> int:
    """Return the integer timestep encoded in a type-2 dump filename."""
    match = TIMESTEP_RE.search(path.name)
    if match is None:
        raise ValueError(f"Cannot parse timestep from dump filename: {path}")
    return int(match.group(1))


def verify_unique_xhigh_removal_input(path: Path) -> dict[str, bool]:
    """Verify that an input confines every face except nonperiodic x-high.

    This local check is deliberately independent of the campaign-wide input
    audit. It prevents a disappearing particle ID from being interpreted as a
    downstream passage when the analyzer is run on a sensitivity branch by
    itself.
    """
    text = path.read_text(encoding="utf-8")
    legacy_x_low = bool(
        re.search(
            r"(?m)^fix\s+wall_x0\s+all\s+wall/gran\b.*\bxplane\s+0(?:\.0+)?\b",
            text,
        )
    )
    upstream_plenum_x_low = bool(
        re.search(
            r"(?m)^fix\s+wall_xlow\s+all\s+wall/gran\b.*\bxplane\s+-0\.006(?:0+)?\b",
            text,
        )
        and re.search(
            r"(?m)^fix\s+wall_x0\s+bed\s+wall/gran\b.*\bxplane\s+0(?:\.0+)?\b",
            text,
        )
    )
    wall_patterns = {
        "y_low": r"(?m)^fix\s+wall_y0\b.*\byplane\s+0(?:\.0+)?\b",
        "y_high": r"(?m)^fix\s+wall_y1\b.*\byplane\s+0\.015(?:0+)?\b",
        "z_low": r"(?m)^fix\s+wall_z0\b.*\bzplane\s+0(?:\.0+)?\b",
        "z_high": r"(?m)^fix\s+wall_z1\b.*\bzplane\s+[-+0-9.eE]+\b",
    }
    walls = {name: bool(re.search(pattern, text)) for name, pattern in wall_patterns.items()}
    walls["x_low"] = legacy_x_low or upstream_plenum_x_low
    fixed = bool(re.search(r"(?m)^boundary\s+f\s+f\s+f\s*$", text))
    x_high_open = not bool(re.search(r"(?m)^fix\s+wall_x1\b", text))
    lost_accounting = bool(
        re.search(r"(?m)^thermo_modify\s+lost\s+ignore\s+norm\s+no\s*$", text)
    )
    return {
        "fixed_nonperiodic_boundaries": fixed,
        "required_confining_walls": all(walls.values()),
        "open_xhigh_without_contact_wall": x_high_open,
        "open_boundary_removal_accounting_present": lost_accounting,
        "legacy_xlow_wall": legacy_x_low,
        "upstream_plenum_xlow_wall": upstream_plenum_x_low,
        "unique_xhigh_removal_verified": bool(
            fixed and all(walls.values()) and x_high_open and lost_accounting
        ),
    }


def timestep_from_header(path: Path) -> int:
    """Return the authoritative timestep stored in a LIGGGHTS dump header."""
    with path.open("r", encoding="utf-8") as handle:
        iterator = iter(handle)
        for line in iterator:
            if line.startswith("ITEM: TIMESTEP"):
                try:
                    return int(next(iterator).strip())
                except (StopIteration, ValueError) as error:
                    raise ValueError(f"Invalid timestep header in {path}") from error
            if line.startswith("ITEM: ATOMS"):
                break
    raise ValueError(f"Missing timestep header in {path}")


def sorted_dump_paths(
    case_dir: Path, maximum_timestep: int | None = None
) -> list[Path]:
    """Return one unambiguous type-2 dump per numerical timestep.

    Identical duplicate frames from continuation bookkeeping are collapsed.
    Conflicting files at one timestep are rejected because silently choosing
    either frame would corrupt path and first-passage metrics. When a maximum
    timestep is supplied, later filenames are excluded before their headers are
    opened; this prevents a common-horizon analysis from touching a newer frame
    that an active solver may still be writing.
    """
    if maximum_timestep is not None and maximum_timestep < 0:
        raise ValueError("maximum_timestep must be nonnegative")
    paths = [
        path
        for path in case_dir.glob("*_type2_*.dump")
        if TIMESTEP_RE.search(path.name)
        and (
            maximum_timestep is None
            or timestep_from_name(path) <= maximum_timestep
        )
    ]
    candidates = [
        (timestep_from_header(path), timestep_from_name(path), path) for path in paths
    ]
    # Prefer a correctly labelled file when an identical continuation/final
    # frame carries a second bookkeeping name for the same internal timestep.
    candidates.sort(key=lambda item: (item[0], item[0] != item[1], item[2].name))
    by_step: dict[int, Path] = {}
    for step, _, path in candidates:
        existing = by_step.get(step)
        if existing is None:
            by_step[step] = path
            continue
        same_size = existing.stat().st_size == path.stat().st_size
        same_content = same_size and hashlib.sha256(existing.read_bytes()).digest() == hashlib.sha256(
            path.read_bytes()
        ).digest()
        if not same_content:
            raise ValueError(
                f"Conflicting type-2 dumps at timestep {step}: {existing.name}, {path.name}"
            )
    return [by_step[step] for step in sorted(by_step)]


def read_type2_frame(path: Path) -> DumpFrame:
    """Read type-2 positions, velocities, and radii from one custom dump.

    The generated ``*_type2_*`` files currently contain all atoms, so rows are
    filtered by the ``type`` column while streaming. This avoids loading the
    frozen 10,000-particle bed into a DataFrame for every frame.

    Older minimal test dumps may omit transverse coordinates or velocities.
    Missing optional fields are represented by NaN so outlet counting remains
    backward compatible while trajectory-mechanism metrics are omitted.
    """
    timestep: int | None = None
    columns: list[str] | None = None
    ids: list[int] = []
    x_values: list[float] = []
    y_values: list[float] = []
    z_values: list[float] = []
    vx_values: list[float] = []
    vy_values: list[float] = []
    vz_values: list[float] = []
    radii: list[float] = []
    with path.open("r", encoding="utf-8") as handle:
        iterator = iter(handle)
        for line in iterator:
            if line.startswith("ITEM: TIMESTEP"):
                timestep = int(next(iterator).strip())
            elif line.startswith("ITEM: ATOMS"):
                columns = line.split()[2:]
                break
        if timestep is None or columns is None:
            raise ValueError(f"Incomplete LIGGGHTS dump header: {path}")
        required = {"id", "type", "x", "radius"}
        missing = required.difference(columns)
        if missing:
            raise ValueError(f"Dump {path} lacks required columns: {sorted(missing)}")
        idx = {name: columns.index(name) for name in required}
        optional_idx = {name: columns.index(name) for name in ("y", "z", "vx", "vy", "vz") if name in columns}
        for line in iterator:
            values = line.split()
            if not values:
                continue
            if int(float(values[idx["type"]])) != 2:
                continue
            ids.append(int(float(values[idx["id"]])))
            x_values.append(float(values[idx["x"]]))
            y_values.append(float(values[optional_idx["y"]]) if "y" in optional_idx else float("nan"))
            z_values.append(float(values[optional_idx["z"]]) if "z" in optional_idx else float("nan"))
            vx_values.append(float(values[optional_idx["vx"]]) if "vx" in optional_idx else float("nan"))
            vy_values.append(float(values[optional_idx["vy"]]) if "vy" in optional_idx else float("nan"))
            vz_values.append(float(values[optional_idx["vz"]]) if "vz" in optional_idx else float("nan"))
            radii.append(float(values[idx["radius"]]))
    frame = DumpFrame(
        timestep=timestep,
        ids=np.asarray(ids, dtype=np.int64),
        x=np.asarray(x_values, dtype=float),
        y=np.asarray(y_values, dtype=float),
        z=np.asarray(z_values, dtype=float),
        vx=np.asarray(vx_values, dtype=float),
        vy=np.asarray(vy_values, dtype=float),
        vz=np.asarray(vz_values, dtype=float),
        radii=np.asarray(radii, dtype=float),
    )
    if len(np.unique(frame.ids)) != len(frame.ids):
        raise ValueError(f"Dump {path} contains duplicate type-2 particle IDs.")
    if not np.isfinite(frame.x).all() or not np.isfinite(frame.radii).all() or np.any(frame.radii <= 0.0):
        raise ValueError(f"Dump {path} contains invalid axial coordinates or radii.")
    return frame


def update_trajectory_accumulators(
    frame: DumpFrame,
    completed_ids: set[int],
    previous_position: dict[int, np.ndarray],
    initial_position: dict[int, np.ndarray],
    initial_velocity: dict[int, np.ndarray],
    final_position: dict[int, np.ndarray],
    accumulators: dict[int, dict[str, float]],
) -> None:
    """Accumulate dump-sampled path and velocity metrics for each fine particle.

    Path lengths use straight segments between saved frames and are therefore
    lower bounds on the true DEM trajectories. Accumulation stops after the
    first outlet-crossing frame so downstream-buffer motion is excluded. The
    function deliberately uses no mobility threshold, which avoids introducing
    an arbitrary trapped/mobile classification into the mechanism analysis.
    """
    for index, raw_id in enumerate(frame.ids):
        particle_id = int(raw_id)
        if particle_id in completed_ids:
            continue
        position = np.asarray([frame.x[index], frame.y[index], frame.z[index]], dtype=float)
        velocity = np.asarray([frame.vx[index], frame.vy[index], frame.vz[index]], dtype=float)
        accumulator = accumulators.setdefault(
            particle_id,
            {
                "sampled_path_length_m": 0.0,
                "sampled_axial_path_m": 0.0,
                "sampled_backward_path_m": 0.0,
                "sampled_transverse_path_m": 0.0,
                "velocity_samples": 0.0,
                "positive_vx_samples": 0.0,
                "sum_vx_m_s": 0.0,
                "sum_abs_vx_m_s": 0.0,
                "sum_speed_m_s": 0.0,
                "maximum_sampled_speed_m_s": float("-inf"),
                "minimum_sampled_vx_m_s": float("inf"),
                "maximum_sampled_vx_m_s": float("-inf"),
            },
        )
        if np.all(np.isfinite(position)):
            initial_position.setdefault(particle_id, position.copy())
            prior = previous_position.get(particle_id)
            if prior is not None:
                displacement = position - prior
                accumulator["sampled_path_length_m"] += float(np.linalg.norm(displacement))
                accumulator["sampled_axial_path_m"] += abs(float(displacement[0]))
                accumulator["sampled_backward_path_m"] += max(0.0, -float(displacement[0]))
                accumulator["sampled_transverse_path_m"] += float(np.linalg.norm(displacement[1:]))
            previous_position[particle_id] = position.copy()
            final_position[particle_id] = position.copy()
        if np.all(np.isfinite(velocity)):
            initial_velocity.setdefault(particle_id, velocity.copy())
            accumulator["velocity_samples"] += 1.0
            accumulator["positive_vx_samples"] += float(velocity[0] > 0.0)
            accumulator["sum_vx_m_s"] += float(velocity[0])
            accumulator["sum_abs_vx_m_s"] += abs(float(velocity[0]))
            accumulator["sum_speed_m_s"] += float(np.linalg.norm(velocity))
            accumulator["maximum_sampled_speed_m_s"] = max(
                float(accumulator["maximum_sampled_speed_m_s"]),
                float(np.linalg.norm(velocity)),
            )
            accumulator["minimum_sampled_vx_m_s"] = min(
                float(accumulator["minimum_sampled_vx_m_s"]),
                float(velocity[0]),
            )
            accumulator["maximum_sampled_vx_m_s"] = max(
                float(accumulator["maximum_sampled_vx_m_s"]),
                float(velocity[0]),
            )


def update_bed_proximity_accumulators(
    frame: DumpFrame,
    completed_ids: set[int],
    bed_tree: cKDTree,
    bed_radii: np.ndarray,
    accumulators: dict[int, dict[str, float]],
) -> None:
    """Accumulate saved-frame fine-particle clearance from the static bed.

    A nonpositive nearest surface clearance is a sampled geometric overlap.
    A second, less restrictive proximity indicator records a clearance no
    larger than one fine-particle radius. Both are lower-bound diagnostics:
    contacts occurring between saved frames are not recovered and no force or
    contact-duration claim is made.
    """
    xyz = np.column_stack((frame.x, frame.y, frame.z))
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(frame.radii)
    if not np.any(valid):
        return
    indices = np.flatnonzero(valid)
    active = np.asarray(
        [int(frame.ids[index]) not in completed_ids for index in indices], dtype=bool
    )
    indices = indices[active]
    if indices.size == 0:
        return
    k = min(8, len(bed_radii))
    distances, neighbours = bed_tree.query(xyz[indices], k=k)
    distances = np.asarray(distances, dtype=float)
    neighbours = np.asarray(neighbours, dtype=int)
    if k == 1:
        distances = distances[:, None]
        neighbours = neighbours[:, None]
    clearances = distances - (
        frame.radii[indices, None] + bed_radii[neighbours]
    )
    minimum_clearance = np.min(clearances, axis=1)
    for source_index, clearance in zip(indices, minimum_clearance):
        particle_id = int(frame.ids[source_index])
        radius = float(frame.radii[source_index])
        accumulator = accumulators.setdefault(particle_id, {})
        accumulator["bed_clearance_samples"] = accumulator.get(
            "bed_clearance_samples", 0.0
        ) + 1.0
        accumulator["sampled_bed_overlap_samples"] = accumulator.get(
            "sampled_bed_overlap_samples", 0.0
        ) + float(clearance <= 0.0)
        accumulator["sampled_bed_proximity_samples"] = accumulator.get(
            "sampled_bed_proximity_samples", 0.0
        ) + float(clearance <= radius)
        accumulator["minimum_sampled_bed_surface_clearance_m"] = min(
            float(
                accumulator.get(
                    "minimum_sampled_bed_surface_clearance_m", float("inf")
                )
            ),
            float(clearance),
        )
        accumulator["fine_particle_radius_m"] = radius


def first_threshold_interval(
    times: np.ndarray, btc: np.ndarray, threshold: float
) -> tuple[float | None, float | None]:
    """Bracket the first sampled attainment of one cumulative BTC level.

    The lower endpoint is the preceding saved time and the upper endpoint is
    the first saved time at or above ``threshold``. A missing lower endpoint
    means that the level was already reached in the first available frame.
    """
    times = np.asarray(times, dtype=float)
    btc = np.asarray(btc, dtype=float)
    if times.ndim != 1 or btc.ndim != 1 or len(times) != len(btc):
        raise ValueError("times and btc must be aligned one-dimensional arrays")
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("threshold must be finite and non-negative")
    if len(times) and (
        not np.isfinite(times).all()
        or not np.isfinite(btc).all()
        or np.any(np.diff(times) <= 0.0)
        or np.any(np.diff(btc) < -1.0e-12)
    ):
        raise ValueError("times must increase and cumulative BTC must not decrease")
    indices = np.flatnonzero(btc >= threshold)
    if indices.size == 0:
        return None, None
    index = int(indices[0])
    lower = None if index == 0 else float(times[index - 1])
    return lower, float(times[index])


def first_threshold_time(times: np.ndarray, btc: np.ndarray, threshold: float) -> float | None:
    """Return the upper endpoint of first sampled BTC-level attainment."""
    _, upper = first_threshold_interval(times, btc, threshold)
    return upper


def status_from_files(
    case_dir: Path,
    run_id: str,
    expected_steps: int,
    last_step: int | None,
    dump_lag_tolerance_steps: int = 0,
    require_final_restart: bool = True,
) -> tuple[str, list[str]]:
    """Classify completeness from logs, final restart, and dump coverage.

    A completed LIGGGHTS run need not end on an exact periodic-dump step. When
    the final restart exists, a final-dump lag no larger than one observed dump
    interval is accepted. The actual sampled time remains recorded separately.
    """
    issues: list[str] = []
    stdout_text, stdout_sources = solver_stdout_text(case_dir)
    if stdout_text and SOLVER_FATAL_RE.search(current_solver_attempt_text(stdout_text)):
        issues.append(f"solver_error:{stdout_sources[-1]}")
    current_stderr = current_solver_stderr_path(case_dir)
    log_paths = [current_stderr, case_dir / f"{run_id}.log"]
    for log_path in log_paths:
        if log_path.exists():
            text = log_path.read_text(encoding="utf-8", errors="replace")
            if SOLVER_FATAL_RE.search(text):
                issues.append(f"solver_error:{log_path.name}")
    final_restart = case_dir / f"{run_id}.restart"
    if require_final_restart and not final_restart.exists():
        issues.append("missing_final_restart")
    if last_step is None:
        issues.append("missing_dump")
    elif last_step < expected_steps and expected_steps - last_step > dump_lag_tolerance_steps:
        issues.append(f"incomplete_time_coverage:{last_step}/{expected_steps}")
    if any(issue.startswith("solver_error") for issue in issues):
        return "failed", issues
    if issues:
        return "running_or_incomplete", issues
    return (
        "complete" if require_final_restart else "complete_at_analysis_horizon"
    ), issues


DANGEROUS_BUILDS_RE = re.compile(r"Dangerous builds\s*=\s*(\d+)", re.IGNORECASE)
LANDMARK_AGE_SINCE_FIRST_OBSERVATION_S = 0.005
DEM_DIAMETER_RE = re.compile(
    r"(?m)^variable\s+(df|dp)\s+equal\s+([-+0-9.eE]+)\s*$"
)


def audit_dangerous_neighbor_builds(case_dir: Path, run_id: str) -> dict[str, object]:
    """Audit LIGGGHTS dangerous neighbor-build counts across run logs.

    A nonzero count means at least one neighbor list was rebuilt later than
    requested by the displacement check. Formal transport evidence requires
    an explicit zero rather than treating the solver summary as a warning.
    """
    stdout_text, stdout_sources = solver_stdout_text(case_dir)
    counts: list[int] = []
    sources: list[str] = []
    if stdout_text:
        normalized, _ = normalize_recovered_solver_stdout(stdout_text)
        matches = [int(value) for value in DANGEROUS_BUILDS_RE.findall(normalized)]
        if matches:
            counts.extend(matches)
            sources.extend(stdout_sources)
    log_paths = (case_dir / "run_stderr.log", case_dir / f"{run_id}.log")
    for log_path in log_paths:
        if not log_path.is_file():
            continue
        text = log_path.read_text(encoding="utf-8", errors="replace")
        matches = [int(value) for value in DANGEROUS_BUILDS_RE.findall(text)]
        if matches:
            counts.extend(matches)
            sources.append(log_path.name)
    audited = bool(counts)
    total = int(sum(counts))
    return {
        "dangerous_neighbor_builds_audited": audited,
        "dangerous_neighbor_builds_total": total if audited else None,
        "dangerous_neighbor_builds_passed": audited and total == 0,
        "dangerous_neighbor_builds_log_sources": ";".join(sources),
    }


def audit_thermo_atom_conservation(
    case_dir: Path,
    expected_bed_particles: int = 10_000,
    in_domain_fine_by_step: dict[int, int] | None = None,
    maximum_timestep: int | None = None,
) -> dict[str, object]:
    """Reconstruct expected atom counts from insertion or saved-domain counts.

    Closed-domain diagnostics use cumulative insertion. Open-boundary
    production uses the independently saved number of type-2 particles still
    in the domain at the same timestep, so intentional downstream removals do
    not masquerade as unexplained particle loss.
    """
    stdout_text, _ = solver_stdout_text(case_dir)
    if not stdout_text:
        return {
            "thermo_atom_conservation_audited": False,
            "thermo_atom_conservation_passed": False,
            "thermo_atom_conservation_samples": 0,
            "thermo_atom_conservation_failures": 0,
            "thermo_atom_count_min_delta": None,
            "thermo_atom_count_max_delta": None,
        }
    text, _ = normalize_recovered_solver_stdout(stdout_text)
    thermo = [(int(step), int(atoms)) for step, atoms in THERMO_ATOMS_RE.findall(text)]
    insertion = [(int(step), int(total)) for step, total in INSERTION_STEP_RE.findall(text)]
    if maximum_timestep is not None:
        thermo = [record for record in thermo if record[0] <= maximum_timestep]
        insertion = [
            record for record in insertion if record[0] <= maximum_timestep
        ]
    deltas: list[int] = []
    unmatched = 0
    for step, atoms in thermo:
        if in_domain_fine_by_step is not None:
            if step not in in_domain_fine_by_step:
                unmatched += 1
                continue
            expected = expected_bed_particles + int(in_domain_fine_by_step[step])
        else:
            inserted = max(
                (total for insert_step, total in insertion if insert_step <= step),
                default=0,
            )
            expected = expected_bed_particles + inserted
        deltas.append(atoms - expected)
    audited = bool(thermo)
    failures = sum(delta != 0 for delta in deltas)
    return {
        "thermo_atom_conservation_audited": audited,
        "thermo_atom_conservation_passed": audited and failures == 0,
        "thermo_atom_conservation_samples": len(deltas),
        "thermo_atom_conservation_failures": failures,
        "thermo_atom_count_min_delta": min(deltas) if deltas else None,
        "thermo_atom_count_max_delta": max(deltas) if deltas else None,
        "thermo_samples_unmatched_to_saved_frame": unmatched,
    }


def load_insertion_history(case_dir: Path) -> list[tuple[int, int]]:
    """Return monotone solver-recorded cumulative type-2 insertion events."""
    stdout_text, _ = solver_stdout_text(case_dir)
    if not stdout_text:
        return []
    text, _ = normalize_recovered_solver_stdout(stdout_text)
    records = [
        (int(step), int(total))
        for step, total in INSERTION_STEP_RE.findall(
            text
        )
    ]
    if any(
        later_step < earlier_step or later_total < earlier_total
        for (earlier_step, earlier_total), (later_step, later_total) in zip(
            records, records[1:]
        )
    ):
        raise ValueError("Nonmonotone insertion history")
    return records


def cumulative_inserted_at(
    records: list[tuple[int, int]], step: int, observed_unique: int
) -> int:
    """Return log-authoritative insertion count, with a synthetic-test fallback."""
    if not records:
        return observed_unique
    return max((total for event_step, total in records if event_step <= step), default=0)


def analyze_case(
    case_dir: Path,
    run_id: str,
    outlet_m: float,
    total_injected: int,
    dt_s: float,
    expected_time_s: float,
    n_bins: int,
    landmark_age_s: float = LANDMARK_AGE_SINCE_FIRST_OBSERVATION_S,
    initial_porosity: float = 0.5,
    domain_y_m: float = 0.015,
    domain_z_m: float = 0.028,
    clean_domain_metadata: dict[str, object] | None = None,
    bed_state: BedState | None = None,
    unique_xhigh_removal_verified: bool = False,
    maximum_timestep: int | None = None,
    require_final_restart: bool = True,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Analyze one run and return audit, BTC, profile, and first-passage data."""
    if (
        total_injected <= 0
        or dt_s <= 0.0
        or expected_time_s <= 0.0
        or landmark_age_s <= 0.0
    ):
        raise ValueError("total_injected, dt_s, and expected_time_s must be positive.")
    if not 0.0 < initial_porosity < 1.0:
        raise ValueError("initial_porosity must lie strictly between zero and one.")
    dump_paths = sorted_dump_paths(case_dir, maximum_timestep=maximum_timestep)
    insertion_history = load_insertion_history(case_dir)
    crossed_ids: set[int] = set()
    removed_ids: set[int] = set()
    inferred_crossing_from_removal_ids: set[int] = set()
    reappeared_after_removal_ids: set[int] = set()
    first_seen_step: dict[int, int] = {}
    first_seen_interval_lower_step: dict[int, int] = {}
    first_crossing_step: dict[int, int] = {}
    first_crossing_lower_step: dict[int, int] = {}
    first_crossing_upper_position: dict[int, np.ndarray] = {}
    first_crossing_lower_position: dict[int, np.ndarray] = {}
    first_crossing_radius: dict[int, float] = {}
    first_seen_beyond_outlet: set[int] = set()
    last_below_outlet_step: dict[int, int] = {}
    previous_position: dict[int, np.ndarray] = {}
    last_observed_position: dict[int, np.ndarray] = {}
    previous_frame_ids: set[int] = set()
    last_seen_step: dict[int, int] = {}
    initial_position: dict[int, np.ndarray] = {}
    initial_velocity: dict[int, np.ndarray] = {}
    final_position: dict[int, np.ndarray] = {}
    trajectory_accumulators: dict[int, dict[str, float]] = {}
    landmark_snapshots: dict[int, dict[str, float]] = {}
    landmark_age_steps = max(
        1, int(round(landmark_age_s / dt_s))
    )
    top_wall_proximity_ids: set[int] = set()
    minimum_top_wall_clearance_m = float("inf")
    bed_tree = None if bed_state is None else cKDTree(bed_state.centers)
    bed_particle_diameter_m = (
        float("nan")
        if bed_state is None or len(bed_state.radii) == 0
        else 2.0 * float(np.median(bed_state.radii))
    )
    time_rows: list[dict[str, float | int]] = []
    in_domain_fine_by_step: dict[int, int] = {}
    removed_count_history: list[int] = []
    final_frame: DumpFrame | None = None
    time_origin_step: int | None = None
    previous_frame_step: int | None = None
    for path in dump_paths:
        frame = read_type2_frame(path)
        filename_step = timestep_from_name(path)
        if frame.timestep != filename_step:
            raise ValueError(
                f"Dump timestep mismatch for {path.name}: header={frame.timestep}, filename={filename_step}"
            )
        final_frame = frame
        if time_origin_step is None:
            time_origin_step = frame.timestep
        elapsed_time_s = (frame.timestep - time_origin_step) * dt_s
        current_frame_ids = {int(value) for value in frame.ids}
        positions_before_frame = {
            identifier: last_observed_position[identifier].copy()
            for identifier in current_frame_ids
            if identifier in last_observed_position
        }
        reappeared_after_removal_ids.update(current_frame_ids.intersection(removed_ids))
        newly_removed = previous_frame_ids.difference(current_frame_ids)
        if newly_removed and not unique_xhigh_removal_verified:
            raise ValueError(
                "A disappearing particle ID cannot be interpreted as outlet "
                "passage without an audited unique x-high removal boundary."
            )
        for identifier in newly_removed:
            removed_ids.add(identifier)
            if identifier not in crossed_ids:
                crossed_ids.add(identifier)
                inferred_crossing_from_removal_ids.add(identifier)
                first_crossing_step[identifier] = frame.timestep
                first_crossing_lower_step[identifier] = last_seen_step[identifier]
                if identifier in last_observed_position:
                    first_crossing_lower_position[identifier] = last_observed_position[
                        identifier
                    ].copy()
        update_trajectory_accumulators(
            frame,
            crossed_ids,
            previous_position,
            initial_position,
            initial_velocity,
            final_position,
            trajectory_accumulators,
        )
        if bed_tree is not None and bed_state is not None:
            update_bed_proximity_accumulators(
                frame,
                crossed_ids,
                bed_tree,
                bed_state.radii,
                trajectory_accumulators,
            )
        top_clearance = domain_z_m - (frame.z + frame.radii)
        finite_top = np.isfinite(top_clearance)
        if np.any(finite_top):
            minimum_top_wall_clearance_m = min(
                minimum_top_wall_clearance_m,
                float(np.min(top_clearance[finite_top])),
            )
            top_near = (
                finite_top
                & (top_clearance <= 2.0 * frame.radii)
                & (frame.x < outlet_m)
            )
            top_wall_proximity_ids.update(
                int(particle_id)
                for particle_id in frame.ids[top_near]
                if int(particle_id) not in crossed_ids
            )
        for index, particle_id in enumerate(frame.ids):
            identifier = int(particle_id)
            if identifier not in first_seen_step:
                first_seen_step[identifier] = frame.timestep
                first_seen_interval_lower_step[identifier] = (
                    frame.timestep if previous_frame_step is None else previous_frame_step
                )
                if frame.x[index] >= outlet_m:
                    first_seen_beyond_outlet.add(identifier)
        for index, particle_id in enumerate(frame.ids):
            identifier = int(particle_id)
            observed_age_steps = frame.timestep - first_seen_step[identifier]
            if (
                identifier in landmark_snapshots
                or identifier in crossed_ids
                or frame.x[index] >= outlet_m
                or observed_age_steps < landmark_age_steps
            ):
                continue
            accumulator = trajectory_accumulators.get(identifier, {}).copy()
            initial = initial_position.get(identifier)
            current = final_position.get(identifier)
            displacement = (
                np.full(3, np.nan)
                if initial is None or current is None
                else current - initial
            )
            sampled_path = float(accumulator.get("sampled_path_length_m", float("nan")))
            axial_path = float(accumulator.get("sampled_axial_path_m", float("nan")))
            velocity_samples = int(accumulator.get("velocity_samples", 0.0))
            clearance_samples = int(
                accumulator.get("bed_clearance_samples", 0.0)
            )
            net_axial = float(displacement[0])
            landmark_snapshots[identifier] = {
                "observed_age_s": observed_age_steps * dt_s,
                "net_axial_displacement_m": net_axial,
                "sampled_tortuosity": (
                    float("nan")
                    if not np.isfinite(net_axial) or net_axial <= 0.0
                    else sampled_path / net_axial
                ),
                "sampled_backtracking_fraction": (
                    float("nan")
                    if not np.isfinite(axial_path) or axial_path <= 0.0
                    else float(accumulator.get("sampled_backward_path_m", 0.0)) / axial_path
                ),
                "sampled_transverse_to_axial_path": (
                    float("nan")
                    if not np.isfinite(axial_path) or axial_path <= 0.0
                    else float(accumulator.get("sampled_transverse_path_m", 0.0)) / axial_path
                ),
                "mean_vx_m_s": (
                    float("nan")
                    if velocity_samples == 0
                    else float(accumulator.get("sum_vx_m_s", 0.0)) / velocity_samples
                ),
                "positive_vx_sample_fraction": (
                    float("nan")
                    if velocity_samples == 0
                    else float(accumulator.get("positive_vx_samples", 0.0)) / velocity_samples
                ),
                "sampled_bed_overlap_fraction": (
                    float("nan")
                    if clearance_samples == 0
                    else float(
                        accumulator.get("sampled_bed_overlap_samples", 0.0)
                    )
                    / clearance_samples
                ),
                "sampled_bed_proximity_fraction": (
                    float("nan")
                    if clearance_samples == 0
                    else float(
                        accumulator.get("sampled_bed_proximity_samples", 0.0)
                    )
                    / clearance_samples
                ),
                "minimum_sampled_bed_surface_clearance_m": float(
                    accumulator.get(
                        "minimum_sampled_bed_surface_clearance_m", float("nan")
                    )
                ),
            }
        crossed_indices = np.flatnonzero(frame.x >= outlet_m)
        crossed_now = frame.ids[crossed_indices]
        below_now = frame.ids[frame.x < outlet_m]
        for particle_id in below_now:
            last_below_outlet_step[int(particle_id)] = frame.timestep
        for index in crossed_indices:
            identifier = int(frame.ids[index])
            crossed_ids.add(identifier)
            if identifier not in first_crossing_step:
                first_crossing_step[identifier] = frame.timestep
                first_crossing_lower_step[identifier] = last_below_outlet_step.get(
                    identifier, first_seen_step[identifier]
                )
                upper_position = np.asarray(
                    [frame.x[index], frame.y[index], frame.z[index]], dtype=float
                )
                if np.all(np.isfinite(upper_position)) and np.isfinite(
                    frame.radii[index]
                ):
                    first_crossing_upper_position[identifier] = upper_position
                    first_crossing_radius[identifier] = float(frame.radii[index])
                if identifier in positions_before_frame:
                    first_crossing_lower_position[identifier] = (
                        positions_before_frame[identifier]
                    )
        for identifier in current_frame_ids:
            last_seen_step[identifier] = frame.timestep
        for index, particle_id in enumerate(frame.ids):
            last_observed_position[int(particle_id)] = np.asarray(
                [frame.x[index], frame.y[index], frame.z[index]], dtype=float
            )
        inserted = cumulative_inserted_at(
            insertion_history, frame.timestep, len(first_seen_step)
        )
        in_domain = int(frame.ids.size)
        inferred_removed = inserted - in_domain
        removed_count_history.append(inferred_removed)
        in_domain_fine_by_step[frame.timestep] = in_domain
        nout = len(crossed_ids)
        not_yet_crossed = np.asarray(
            [int(particle_id) not in crossed_ids for particle_id in frame.ids],
            dtype=bool,
        )
        remaining_count = int(np.sum(not_yet_crossed))
        time_rows.append(
            {
                "timestep": frame.timestep,
                "raw_time_s": frame.timestep * dt_s,
                "time_s": elapsed_time_s,
                "inserted_count": inserted,
                "in_domain_fine_count": in_domain,
                "removed_count_cumulative": inferred_removed,
                "outlet_count_current": int(crossed_now.size),
                "outlet_count_cumulative": nout,
                "top_wall_proximity_count_cumulative": len(top_wall_proximity_ids),
                "minimum_top_wall_clearance_m": (
                    float("nan")
                    if not np.isfinite(minimum_top_wall_clearance_m)
                    else minimum_top_wall_clearance_m
                ),
                "btc_total": nout / total_injected,
                "retention_of_inserted": float("nan") if inserted == 0 else max(0.0, (inserted - nout) / inserted),
                "mean_x_m": float("nan") if in_domain == 0 else float(np.mean(frame.x)),
                "x99_m": float("nan") if in_domain == 0 else float(np.quantile(frame.x, 0.99)),
                "max_x_m": float("nan") if in_domain == 0 else float(np.max(frame.x)),
                "not_yet_crossed_count": remaining_count,
                "mean_x_not_yet_crossed_m": (
                    float("nan")
                    if remaining_count == 0
                    else float(np.mean(frame.x[not_yet_crossed]))
                ),
                "x99_not_yet_crossed_m": (
                    float("nan")
                    if remaining_count == 0
                    else float(np.quantile(frame.x[not_yet_crossed], 0.99))
                ),
            }
        )
        previous_frame_ids = current_frame_ids
        previous_frame_step = frame.timestep
    time_series = pd.DataFrame(time_rows)
    expected_duration_steps = int(round(expected_time_s / dt_s))
    expected_steps = (
        expected_duration_steps
        if time_origin_step is None
        else time_origin_step + expected_duration_steps
    )
    last_step = None if final_frame is None else final_frame.timestep
    sampled_steps = time_series["timestep"].to_numpy(dtype=int) if not time_series.empty else np.asarray([], dtype=int)
    observed_intervals = np.diff(np.unique(sampled_steps))
    dump_lag_tolerance_steps = int(np.max(observed_intervals)) if observed_intervals.size else 0
    status, issues = status_from_files(
        case_dir,
        run_id,
        expected_steps,
        last_step,
        dump_lag_tolerance_steps=dump_lag_tolerance_steps,
        require_final_restart=require_final_restart,
    )
    conservation = audit_thermo_atom_conservation(
        case_dir,
        in_domain_fine_by_step=in_domain_fine_by_step,
        maximum_timestep=maximum_timestep,
    )
    if conservation["thermo_atom_conservation_audited"] and not conservation[
        "thermo_atom_conservation_passed"
    ]:
        issues.append("thermo_atom_conservation_mismatch")
        status = "failed"

    edges = np.linspace(0.0, outlet_m, n_bins + 1)
    if final_frame is None:
        counts = np.zeros(n_bins, dtype=int)
        fine_volume = np.zeros(n_bins, dtype=float)
    else:
        in_bed = (final_frame.x >= 0.0) & (final_frame.x < outlet_m)
        counts, _ = np.histogram(final_frame.x[in_bed], bins=edges)
        particle_volumes = (4.0 / 3.0) * math.pi * final_frame.radii[in_bed] ** 3
        fine_volume, _ = np.histogram(final_frame.x[in_bed], bins=edges, weights=particle_volumes)
    bin_volume = np.diff(edges) * domain_y_m * domain_z_m
    fine_solid_fraction = fine_volume / bin_volume
    pore_loading_ratio = fine_solid_fraction / initial_porosity
    profile = pd.DataFrame(
        {
            "x_left_m": edges[:-1],
            "x_right_m": edges[1:],
            "x_center_m": 0.5 * (edges[:-1] + edges[1:]),
            "fine_particle_count": counts,
            "fine_solid_fraction": fine_solid_fraction,
            "pore_loading_ratio_proxy": pore_loading_ratio,
        }
    )

    censor_step = 0 if final_frame is None else final_frame.timestep
    passage_rows: list[dict[str, float | int | bool]] = []
    for particle_id, observed_step in sorted(first_seen_step.items()):
        crossing_step = first_crossing_step.get(particle_id)
        crossing_lower_step = first_crossing_lower_step.get(particle_id)
        crossing_upper_position = first_crossing_upper_position.get(particle_id)
        crossing_lower_position = first_crossing_lower_position.get(particle_id)
        crossing_radius = first_crossing_radius.get(particle_id)
        crossing_position_resolved = (
            crossing_upper_position is not None
            and crossing_radius is not None
            and np.all(np.isfinite(crossing_upper_position))
            and np.isfinite(crossing_radius)
            and crossing_radius > 0.0
        )
        crossing_top_clearance = (
            float("nan")
            if not crossing_position_resolved
            else domain_z_m
            - (float(crossing_upper_position[2]) + float(crossing_radius))
        )
        crossing_top_clearance_over_df = (
            float("nan")
            if not crossing_position_resolved
            else crossing_top_clearance / (2.0 * float(crossing_radius))
        )
        if crossing_position_resolved:
            crossing_wall_clearances = {
                "y_low": float(crossing_upper_position[1])
                - float(crossing_radius),
                "y_high": domain_y_m
                - (
                    float(crossing_upper_position[1])
                    + float(crossing_radius)
                ),
                "z_low": float(crossing_upper_position[2])
                - float(crossing_radius),
                "z_high": crossing_top_clearance,
            }
            crossing_nearest_wall = min(
                crossing_wall_clearances, key=crossing_wall_clearances.get
            )
            crossing_nearest_wall_clearance = crossing_wall_clearances[
                crossing_nearest_wall
            ]
        else:
            crossing_nearest_wall = "unresolved"
            crossing_nearest_wall_clearance = float("nan")
        crossing_nearest_wall_clearance_over_dp = (
            float("nan")
            if not crossing_position_resolved
            or not np.isfinite(bed_particle_diameter_m)
            or bed_particle_diameter_m <= 0.0
            else crossing_nearest_wall_clearance / bed_particle_diameter_m
        )
        if not crossing_position_resolved:
            crossing_wall_region_class = "unresolved"
        elif not np.isfinite(crossing_nearest_wall_clearance_over_dp):
            crossing_wall_region_class = "bed_particle_scale_unavailable"
        elif crossing_nearest_wall_clearance_over_dp <= 0.5:
            crossing_wall_region_class = "within_0p5dp_of_wall"
        elif crossing_nearest_wall_clearance_over_dp <= 1.0:
            crossing_wall_region_class = "between_0p5dp_and_1dp_from_wall"
        else:
            crossing_wall_region_class = "core_beyond_1dp_from_wall"
        end_step = censor_step if crossing_step is None else crossing_step
        accumulator = trajectory_accumulators.get(particle_id, {})
        landmark = landmark_snapshots.get(particle_id, {})
        initial = initial_position.get(particle_id)
        initial_velocity_value = initial_velocity.get(particle_id)
        final_position_value = final_position.get(particle_id)
        net_displacement = (
            np.full(3, np.nan)
            if initial is None or final_position_value is None
            else final_position_value - initial
        )
        sampled_path = float(accumulator.get("sampled_path_length_m", float("nan")))
        axial_path = float(accumulator.get("sampled_axial_path_m", float("nan")))
        velocity_samples = int(accumulator.get("velocity_samples", 0.0))
        clearance_samples = int(accumulator.get("bed_clearance_samples", 0.0))
        net_axial = float(net_displacement[0])
        passage_rows.append(
            {
                "particle_id": particle_id,
                "first_observed_step": observed_step,
                "first_observation_interval_lower_step": first_seen_interval_lower_step[
                    particle_id
                ],
                "first_observation_lag_upper_bound_s": (
                    observed_step - first_seen_interval_lower_step[particle_id]
                )
                * dt_s,
                "particle_age_origin_definition": "first_saved_state",
                "first_observed_time_s": (
                    observed_step - int(time_origin_step or 0)
                )
                * dt_s,
                "crossed_outlet": crossing_step is not None,
                "first_observed_beyond_outlet": particle_id in first_seen_beyond_outlet,
                "top_wall_proximity_before_crossing_or_censoring": (
                    particle_id in top_wall_proximity_ids
                ),
                "first_crossing_step": float("nan") if crossing_step is None else crossing_step,
                "first_crossing_time_s": (
                    float("nan")
                    if crossing_step is None
                    else (crossing_step - int(time_origin_step or 0)) * dt_s
                ),
                "first_crossing_interval_lower_step": (
                    float("nan") if crossing_lower_step is None else crossing_lower_step
                ),
                "first_crossing_interval_lower_time_s": (
                    float("nan")
                    if crossing_lower_step is None
                    else (crossing_lower_step - int(time_origin_step or 0)) * dt_s
                ),
                "first_crossing_observation_interval_s": (
                    float("nan")
                    if crossing_step is None or crossing_lower_step is None
                    else max(0, crossing_step - crossing_lower_step) * dt_s
                ),
                "first_crossing_position_resolved": crossing_position_resolved,
                "first_crossing_position_scope": (
                    "unresolved_open_boundary_removal"
                    if crossing_step is not None and not crossing_position_resolved
                    else "first_saved_frame_at_or_beyond_outlet"
                    if crossing_position_resolved
                    else "not_crossed"
                ),
                "first_crossing_lower_x_m": (
                    float("nan")
                    if crossing_lower_position is None
                    else float(crossing_lower_position[0])
                ),
                "first_crossing_lower_y_m": (
                    float("nan")
                    if crossing_lower_position is None
                    else float(crossing_lower_position[1])
                ),
                "first_crossing_lower_z_m": (
                    float("nan")
                    if crossing_lower_position is None
                    else float(crossing_lower_position[2])
                ),
                "first_crossing_upper_x_m": (
                    float("nan")
                    if not crossing_position_resolved
                    else float(crossing_upper_position[0])
                ),
                "first_crossing_upper_y_m": (
                    float("nan")
                    if not crossing_position_resolved
                    else float(crossing_upper_position[1])
                ),
                "first_crossing_upper_z_m": (
                    float("nan")
                    if not crossing_position_resolved
                    else float(crossing_upper_position[2])
                ),
                "first_crossing_particle_radius_m": (
                    float("nan")
                    if not crossing_position_resolved
                    else float(crossing_radius)
                ),
                "first_crossing_top_wall_surface_clearance_m": (
                    crossing_top_clearance
                ),
                "first_crossing_top_wall_clearance_over_df": (
                    crossing_top_clearance_over_df
                ),
                "first_crossing_in_top_wall_band": (
                    False
                    if not crossing_position_resolved
                    else crossing_top_clearance <= 2.0 * float(crossing_radius)
                ),
                "first_crossing_nearest_confining_wall": crossing_nearest_wall,
                "first_crossing_nearest_wall_surface_clearance_m": (
                    crossing_nearest_wall_clearance
                ),
                "first_crossing_nearest_wall_clearance_over_dp": (
                    crossing_nearest_wall_clearance_over_dp
                ),
                "first_crossing_wall_region_class": crossing_wall_region_class,
                "first_crossing_within_0p5dp_of_any_wall": (
                    bool(
                        np.isfinite(crossing_nearest_wall_clearance_over_dp)
                        and crossing_nearest_wall_clearance_over_dp <= 0.5
                    )
                ),
                "first_crossing_within_1dp_of_any_wall": (
                    bool(
                        np.isfinite(crossing_nearest_wall_clearance_over_dp)
                        and crossing_nearest_wall_clearance_over_dp <= 1.0
                    )
                ),
                "residence_lower_endpoint_s": (
                    max(0, censor_step - observed_step) * dt_s
                    if crossing_step is None
                    else max(0, int(crossing_lower_step) - observed_step) * dt_s
                ),
                "residence_or_censor_time_s": max(0, end_step - observed_step) * dt_s,
                "censor_step": censor_step,
                "first_observed_x_m": float("nan") if initial is None else float(initial[0]),
                "first_observed_y_m": float("nan") if initial is None else float(initial[1]),
                "first_observed_z_m": float("nan") if initial is None else float(initial[2]),
                "first_observed_vx_m_s": (
                    float("nan") if initial_velocity_value is None else float(initial_velocity_value[0])
                ),
                "sampled_path_length_m": sampled_path,
                "sampled_axial_path_m": axial_path,
                "sampled_backward_path_m": float(accumulator.get("sampled_backward_path_m", float("nan"))),
                "sampled_transverse_path_m": float(accumulator.get("sampled_transverse_path_m", float("nan"))),
                "net_axial_displacement_m": net_axial,
                "net_transverse_displacement_m": float(np.linalg.norm(net_displacement[1:])),
                "sampled_tortuosity": (
                    float("nan") if not np.isfinite(net_axial) or net_axial <= 0.0 else sampled_path / net_axial
                ),
                "sampled_backtracking_fraction": (
                    float("nan")
                    if not np.isfinite(axial_path) or axial_path <= 0.0
                    else float(accumulator.get("sampled_backward_path_m", 0.0)) / axial_path
                ),
                "sampled_transverse_to_axial_path": (
                    float("nan")
                    if not np.isfinite(axial_path) or axial_path <= 0.0
                    else float(accumulator.get("sampled_transverse_path_m", 0.0)) / axial_path
                ),
                "mean_vx_m_s": (
                    float("nan") if velocity_samples == 0 else float(accumulator["sum_vx_m_s"]) / velocity_samples
                ),
                "mean_abs_vx_m_s": (
                    float("nan")
                    if velocity_samples == 0
                    else float(accumulator["sum_abs_vx_m_s"]) / velocity_samples
                ),
                "mean_speed_m_s": (
                    float("nan") if velocity_samples == 0 else float(accumulator["sum_speed_m_s"]) / velocity_samples
                ),
                "maximum_sampled_speed_m_s": (
                    float("nan")
                    if velocity_samples == 0
                    else float(accumulator["maximum_sampled_speed_m_s"])
                ),
                "minimum_sampled_vx_m_s": (
                    float("nan")
                    if velocity_samples == 0
                    else float(accumulator["minimum_sampled_vx_m_s"])
                ),
                "maximum_sampled_vx_m_s": (
                    float("nan")
                    if velocity_samples == 0
                    else float(accumulator["maximum_sampled_vx_m_s"])
                ),
                "positive_vx_sample_fraction": (
                    float("nan")
                    if velocity_samples == 0
                    else float(accumulator["positive_vx_samples"]) / velocity_samples
                ),
                "sampled_bed_overlap_fraction": (
                    float("nan")
                    if clearance_samples == 0
                    else float(accumulator.get("sampled_bed_overlap_samples", 0.0))
                    / clearance_samples
                ),
                "sampled_bed_proximity_fraction": (
                    float("nan")
                    if clearance_samples == 0
                    else float(accumulator.get("sampled_bed_proximity_samples", 0.0))
                    / clearance_samples
                ),
                "minimum_sampled_bed_surface_clearance_m": float(
                    accumulator.get(
                        "minimum_sampled_bed_surface_clearance_m", float("nan")
                    )
                ),
                "minimum_sampled_bed_surface_clearance_over_df": (
                    float("nan")
                    if not np.isfinite(
                        float(
                            accumulator.get(
                                "minimum_sampled_bed_surface_clearance_m",
                                float("nan"),
                            )
                        )
                    )
                    or float(accumulator.get("fine_particle_radius_m", 0.0)) <= 0.0
                    else float(
                        accumulator["minimum_sampled_bed_surface_clearance_m"]
                    )
                    / (2.0 * float(accumulator["fine_particle_radius_m"]))
                ),
                "landmark_target_age_since_first_observation_s": (
                    landmark_age_s
                ),
                "landmark_eligible": particle_id in landmark_snapshots,
                "landmark_observed_age_since_first_observation_s": float(
                    landmark.get("observed_age_s", float("nan"))
                ),
                "landmark_net_axial_displacement_m": float(
                    landmark.get("net_axial_displacement_m", float("nan"))
                ),
                "landmark_sampled_tortuosity": float(
                    landmark.get("sampled_tortuosity", float("nan"))
                ),
                "landmark_sampled_backtracking_fraction": float(
                    landmark.get("sampled_backtracking_fraction", float("nan"))
                ),
                "landmark_sampled_transverse_to_axial_path": float(
                    landmark.get("sampled_transverse_to_axial_path", float("nan"))
                ),
                "landmark_mean_vx_m_s": float(
                    landmark.get("mean_vx_m_s", float("nan"))
                ),
                "landmark_positive_vx_sample_fraction": float(
                    landmark.get("positive_vx_sample_fraction", float("nan"))
                ),
                "landmark_sampled_bed_overlap_fraction": float(
                    landmark.get("sampled_bed_overlap_fraction", float("nan"))
                ),
                "landmark_sampled_bed_proximity_fraction": float(
                    landmark.get("sampled_bed_proximity_fraction", float("nan"))
                ),
                "landmark_minimum_sampled_bed_surface_clearance_m": float(
                    landmark.get(
                        "minimum_sampled_bed_surface_clearance_m", float("nan")
                    )
                ),
                "trajectory_sampling_caveat": "piecewise-linear path from saved dump frames; true path length is not smaller",
            }
        )
    first_passage = pd.DataFrame(passage_rows)
    maximum_sampled_speed_m_s = (
        float("nan")
        if first_passage.empty
        else float(
            pd.to_numeric(
                first_passage["maximum_sampled_speed_m_s"], errors="coerce"
            ).max()
        )
    )
    resolved_crossing_count = len(first_crossing_upper_position)
    crossing_top_wall_band_ids = {
        particle_id
        for particle_id, position in first_crossing_upper_position.items()
        if domain_z_m
        - (float(position[2]) + float(first_crossing_radius[particle_id]))
        <= 2.0 * float(first_crossing_radius[particle_id])
    }
    wall_scale_classified = (
        first_passage[
            first_passage["first_crossing_position_resolved"].astype(bool)
        ]
        if np.isfinite(bed_particle_diameter_m) and not first_passage.empty
        else pd.DataFrame()
    )
    crossings_within_0p5dp = (
        None
        if wall_scale_classified.empty and resolved_crossing_count > 0
        and not np.isfinite(bed_particle_diameter_m)
        else int(
            wall_scale_classified.get(
                "first_crossing_within_0p5dp_of_any_wall",
                pd.Series(dtype=bool),
            )
            .astype(bool)
            .sum()
        )
    )
    crossings_within_1dp = (
        None
        if wall_scale_classified.empty and resolved_crossing_count > 0
        and not np.isfinite(bed_particle_diameter_m)
        else int(
            wall_scale_classified.get(
                "first_crossing_within_1dp_of_any_wall",
                pd.Series(dtype=bool),
            )
            .astype(bool)
            .sum()
        )
    )
    core_crossings_beyond_1dp = (
        None
        if crossings_within_1dp is None
        else resolved_crossing_count - crossings_within_1dp
    )

    if time_series.empty:
        final = {"inserted_count": 0, "outlet_count_cumulative": 0, "btc_total": 0.0}
        times = np.asarray([], dtype=float)
        btc = np.asarray([], dtype=float)
    else:
        final = time_series.iloc[-1].to_dict()
        times = time_series["time_s"].to_numpy(dtype=float)
        btc = time_series["btc_total"].to_numpy(dtype=float)
    inserted_final = int(final["inserted_count"])
    never_observed_inserted_count = max(0, inserted_final - len(first_seen_step))
    removal_count_nonnegative = bool(
        not removed_count_history or min(removed_count_history) >= 0
    )
    removal_count_monotone = bool(
        all(
            later >= earlier
            for earlier, later in zip(
                removed_count_history, removed_count_history[1:]
            )
        )
    )
    removal_set_matches_count = bool(
        not removed_count_history
        or len(removed_ids) == removed_count_history[-1]
    )
    open_collector_accounting_passed = bool(
        removal_count_nonnegative
        and removal_count_monotone
        and removal_set_matches_count
        and not reappeared_after_removal_ids
        and never_observed_inserted_count == 0
        and (
            not conservation["thermo_atom_conservation_audited"]
            or conservation["thermo_atom_conservation_passed"]
        )
    )
    completed_statuses = {"complete", "complete_at_analysis_horizon"}
    if status in completed_statuses and inserted_final != total_injected:
        issues.append(f"insertion_shortfall:{inserted_final}/{total_injected}")
        status = (
            "complete_with_insertion_shortfall"
            if status == "complete"
            else "analysis_horizon_with_insertion_shortfall"
        )
    if status in completed_statuses and not open_collector_accounting_passed:
        issues.append("open_collector_particle_accounting_failed")
        status = "failed"
    threshold_intervals = {
        "0p005": first_threshold_interval(times, btc, 0.005),
        "0p01": first_threshold_interval(times, btc, 0.01),
        "0p02": first_threshold_interval(times, btc, 0.02),
    }
    threshold_fields: dict[str, object] = {}
    for label, (lower, upper) in threshold_intervals.items():
        threshold_fields[f"first_btc_{label}_s"] = upper
        threshold_fields[f"first_btc_{label}_interval_lower_s"] = lower
        threshold_fields[f"first_btc_{label}_interval_upper_s"] = upper
        threshold_fields[f"first_btc_{label}_interval_width_s"] = (
            None if lower is None or upper is None else upper - lower
        )

    audit: dict[str, object] = {
        "run_id": run_id,
        "status": status,
        "issues": ";".join(issues),
        "n_frames": len(dump_paths),
        "last_timestep": last_step,
        "time_origin_step": time_origin_step,
        "last_raw_time_s": None if last_step is None else last_step * dt_s,
        "last_time_s": (
            None
            if last_step is None or time_origin_step is None
            else (last_step - time_origin_step) * dt_s
        ),
        "expected_steps": expected_steps,
        "expected_duration_steps": expected_duration_steps,
        "expected_time_s": expected_time_s,
        "analysis_maximum_timestep": maximum_timestep,
        "final_restart_required": require_final_restart,
        "dump_lag_tolerance_steps": dump_lag_tolerance_steps,
        "final_dump_lag_steps": None if last_step is None else max(0, expected_steps - last_step),
        "time_coverage_ratio": (
            0.0
            if last_step is None or time_origin_step is None
            else min(
                1.0,
                max(0, last_step - time_origin_step) / expected_duration_steps,
            )
        ),
        "inserted_count_final": inserted_final,
        "in_domain_fine_count_final": int(
            final.get("in_domain_fine_count", inserted_final)
        ),
        "removed_count_final": int(final.get("removed_count_cumulative", 0)),
        "removed_count_nonnegative": removal_count_nonnegative,
        "removed_count_monotone": removal_count_monotone,
        "removed_id_set_matches_count": removal_set_matches_count,
        "inferred_crossing_from_removal_count": len(
            inferred_crossing_from_removal_ids
        ),
        "reappeared_after_removal_count": len(reappeared_after_removal_ids),
        "never_observed_inserted_count": never_observed_inserted_count,
        "open_collector_particle_accounting_passed": (
            open_collector_accounting_passed
        ),
        "unique_xhigh_removal_verified": unique_xhigh_removal_verified,
        "removal_crossing_inference_scope": (
            "disappearing IDs are interval-censored x-high passages only after "
            "the formal input audit proves fixed x-low/y/z confinement and no "
            "x-high contact wall"
        ),
        "outlet_count_final": int(final["outlet_count_cumulative"]),
        "first_observed_beyond_outlet_count": len(first_seen_beyond_outlet),
        "btc_final": float(final["btc_total"]),
        "retention_final": float("nan") if int(final["inserted_count"]) == 0 else max(0.0, 1.0 - int(final["outlet_count_cumulative"]) / int(final["inserted_count"])),
        **threshold_fields,
        "max_pore_loading_ratio_proxy": float(np.max(pore_loading_ratio)),
        "minimum_sampled_top_wall_clearance_m": (
            float("nan")
            if not np.isfinite(minimum_top_wall_clearance_m)
            else minimum_top_wall_clearance_m
        ),
        "top_wall_proximity_unique_count": len(top_wall_proximity_ids),
        "maximum_sampled_speed_m_s": maximum_sampled_speed_m_s,
        "bed_proximity_diagnostic_audited": bed_state is not None,
        "bed_proximity_sampling_scope": (
            "nearest static-bed surface clearance at saved frames before first crossing; "
            "overlap and one-fine-radius proximity fractions are lower-bound diagnostics"
        ),
        "top_wall_proximity_fraction_of_observed": (
            float("nan")
            if len(first_seen_step) == 0
            else len(top_wall_proximity_ids) / len(first_seen_step)
        ),
        "outlet_crossings_with_top_wall_proximity": len(
            crossed_ids.intersection(top_wall_proximity_ids)
        ),
        "outlet_crossing_top_wall_proximity_fraction": (
            float("nan")
            if len(crossed_ids) == 0
            else len(crossed_ids.intersection(top_wall_proximity_ids)) / len(crossed_ids)
        ),
        "outlet_crossings_with_resolved_position": resolved_crossing_count,
        "outlet_crossings_position_unresolved": (
            len(crossed_ids) - resolved_crossing_count
        ),
        "outlet_crossings_in_top_wall_band": len(crossing_top_wall_band_ids),
        "outlet_crossing_top_wall_band_fraction_of_resolved": (
            float("nan")
            if resolved_crossing_count == 0
            else len(crossing_top_wall_band_ids) / resolved_crossing_count
        ),
        "outlet_crossing_position_scope": (
            "first saved frame at or beyond the physical outlet; inferred "
            "open-boundary removals retain a time bracket but no fabricated "
            "crossing coordinate"
        ),
        "outlet_crossing_top_wall_band_definition": (
            "top-wall surface clearance at the first saved crossing frame is "
            "no larger than one fine-particle diameter"
        ),
        "bed_particle_diameter_m_for_wall_bands": (
            None
            if not np.isfinite(bed_particle_diameter_m)
            else bed_particle_diameter_m
        ),
        "outlet_crossings_with_bed_scale_wall_classification": (
            0
            if not np.isfinite(bed_particle_diameter_m)
            else resolved_crossing_count
        ),
        "outlet_crossings_within_0p5dp_of_any_confining_wall": (
            crossings_within_0p5dp
        ),
        "outlet_crossings_within_1dp_of_any_confining_wall": (
            crossings_within_1dp
        ),
        "outlet_crossings_core_beyond_1dp_from_any_wall": (
            core_crossings_beyond_1dp
        ),
        "outlet_crossing_within_0p5dp_wall_fraction_of_classified": (
            None
            if crossings_within_0p5dp is None or resolved_crossing_count == 0
            else crossings_within_0p5dp / resolved_crossing_count
        ),
        "outlet_crossing_within_1dp_wall_fraction_of_classified": (
            None
            if crossings_within_1dp is None or resolved_crossing_count == 0
            else crossings_within_1dp / resolved_crossing_count
        ),
        "btc_core_beyond_1dp_from_any_wall_resolved_lower_bound": (
            None
            if core_crossings_beyond_1dp is None
            else core_crossings_beyond_1dp / total_injected
        ),
        "bed_scale_wall_band_interpretation": (
            "geometric sensitivity bands based on nearest confining-wall "
            "surface clearance; 0.5 dp and 1.0 dp are reported together and "
            "are not asserted as universal physical boundaries"
        ),
        "profile_domain_y_m": domain_y_m,
        "profile_domain_z_m": domain_z_m,
        "profile_cross_section_area_m2": domain_y_m * domain_z_m,
        "profile_clean_domain_porosity": initial_porosity,
        "profile_clean_domain_porosity_basis": (
            "boundary-clipped type-1 sphere volume in the physical outlet-by-width-by-lid domain"
        ),
        "outlet_definition": (
            f"cumulative unique type-2 IDs observed at x >= {outlet_m:g} m or "
            "bracketed between the last upstream frame and open-boundary removal"
        ),
        "blockage_caveat": "Pore-loading ratio is a coarse volume proxy, not a voxel-connectivity clogging metric.",
        **conservation,
        **audit_dangerous_neighbor_builds(case_dir, run_id),
        **({} if clean_domain_metadata is None else clean_domain_metadata),
    }
    return audit, time_series, profile, first_passage


def load_total_injected(case_dir: Path) -> int:
    """Load the intended injected-particle count from the case YAML."""
    config_path = case_dir / "debris.yaml"
    if not config_path.exists():
        return DEFAULT_TOTAL_INJECTED
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return int(config.get("debris_total_number", DEFAULT_TOTAL_INJECTED))


def load_expected_simulation_time(case_dir: Path, fallback_time_s: float) -> float:
    """Load the configured total run duration, with a legacy fallback."""
    config_path = case_dir / "debris.yaml"
    if config_path.is_file():
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        value = float(config.get("simulation_time", float("nan")))
        if math.isfinite(value) and value > 0.0:
            return value
    if not math.isfinite(fallback_time_s) or fallback_time_s <= 0.0:
        raise ValueError(f"Invalid expected simulation time for {case_dir}")
    return fallback_time_s


def transport_input_path(case_dir: Path) -> Path:
    """Return the formal or explicitly named preflight transport input."""
    formal = case_dir / "in.debris_injection"
    preflight = case_dir / "in.preflight"
    available = [path for path in (formal, preflight) if path.is_file()]
    if len(available) != 1:
        raise ValueError(
            f"Expected exactly one transport input in {case_dir}, found {available}"
        )
    return available[0]


def load_physical_cross_section(case_dir: Path) -> tuple[float, float]:
    """Read physical width and packing-specific top wall from the DEM input."""
    input_path = transport_input_path(case_dir)
    text = input_path.read_text(encoding="utf-8")
    values: dict[str, float] = {}
    for axis in ("y", "z"):
        match = re.search(
            rf"(?m)^fix wall_{axis}1 .* {axis}plane ([-+0-9.eE]+)(?: limitForce on)?\s*$",
            text,
        )
        if match is None:
            raise ValueError(f"Missing physical wall_{axis}1 in {input_path}")
        values[axis] = float(match.group(1))
    if values["y"] <= 0.0 or values["z"] <= 0.0:
        raise ValueError(f"Invalid physical cross-section in {input_path}: {values}")
    return values["y"], values["z"]


def sphere_cap_volume(radius: np.ndarray, height: np.ndarray) -> np.ndarray:
    """Return spherical-cap volumes for nonnegative cap heights."""
    clipped = np.clip(height, 0.0, 2.0 * radius)
    return np.pi * clipped**2 * (radius - clipped / 3.0)


def load_bed_state(case_dir: Path) -> BedState:
    """Load the type-1 bed state referenced by one transport input."""
    input_path = transport_input_path(case_dir)
    text = input_path.read_text(encoding="utf-8")
    match = re.search(r"(?m)^read_data\s+(.+?)\s*$", text)
    if match is None:
        raise ValueError(f"Missing read_data in {input_path}")
    data_path = Path(match.group(1).strip())
    if not data_path.is_absolute():
        data_path = case_dir / data_path
    lines = data_path.read_text(encoding="utf-8").splitlines()
    try:
        atoms_header = lines.index("Atoms")
    except ValueError as exc:
        raise ValueError(f"Missing Atoms section in {data_path}") from exc
    particles: list[tuple[float, float, float, float]] = []
    for line in lines[atoms_header + 1 :]:
        values = line.split()
        if not values:
            continue
        if len(values) < 7 or not values[0].isdigit():
            if particles:
                break
            continue
        if int(values[1]) == 1:
            particles.append(
                (
                    float(values[4]),
                    float(values[5]),
                    float(values[6]),
                    float(values[2]) / 2.0,
                )
            )
    if not particles:
        raise ValueError(f"No type-1 particles in {data_path}")
    state = np.asarray(particles, dtype=float)
    if not np.isfinite(state).all() or np.any(state[:, 3] <= 0.0):
        raise ValueError(f"Invalid type-1 particle state in {data_path}")
    return BedState(
        centers=state[:, :3], radii=state[:, 3], source_path=data_path.resolve()
    )


def load_actual_particle_sizes(
    case_dir: Path,
    bed_state: BedState,
    configured_size_ratio: float,
) -> dict[str, float]:
    """Read the actual fine and bed diameters used by one DEM case.

    The fine diameter comes from the numerical ``df`` variable in the LIGGGHTS
    input. The input ``dp`` variable is independently checked against the
    median diameter in the accepted coordinate file. This avoids inheriting an
    unrelated project-wide ``dp`` value during post-processing.
    """
    input_text = transport_input_path(case_dir).read_text(encoding="utf-8")
    diameter_tokens = {
        name: float(value) for name, value in DEM_DIAMETER_RE.findall(input_text)
    }
    if set(diameter_tokens) != {"df", "dp"}:
        raise ValueError(
            f"Expected numerical df and dp variables in {case_dir}, found "
            f"{sorted(diameter_tokens)}"
        )
    fine_diameter_m = diameter_tokens["df"]
    input_bed_diameter_m = diameter_tokens["dp"]
    bed_diameter_m = 2.0 * float(np.median(bed_state.radii))
    if not (
        np.isfinite(fine_diameter_m)
        and np.isfinite(bed_diameter_m)
        and fine_diameter_m > 0.0
        and bed_diameter_m > 0.0
        and configured_size_ratio > 0.0
    ):
        raise ValueError(f"Invalid particle sizes for {case_dir}")
    if not np.isclose(input_bed_diameter_m, bed_diameter_m, rtol=1.0e-8, atol=0.0):
        raise ValueError(
            f"Input dp={input_bed_diameter_m:g} differs from the accepted-bed "
            f"diameter {bed_diameter_m:g} in {case_dir}"
        )
    realized_ratio = fine_diameter_m / bed_diameter_m
    if not np.isclose(realized_ratio, configured_size_ratio, rtol=1.0e-8, atol=0.0):
        raise ValueError(
            f"Configured d_f/d_p={configured_size_ratio:g} differs from the "
            f"realized ratio {realized_ratio:g} in {case_dir}"
        )
    return {
        "actual_fine_particle_diameter_m": fine_diameter_m,
        "actual_bed_particle_diameter_m": bed_diameter_m,
        "actual_fine_to_bed_size_ratio": realized_ratio,
    }


def load_clean_domain_metrics(
    case_dir: Path,
    domain_x_m: float,
    domain_y_m: float,
    domain_z_m: float,
) -> dict[str, object]:
    """Compute physical-domain porosity with boundary-overlap cap correction."""
    bed_state = load_bed_state(case_dir)
    xyz = bed_state.centers
    radii = bed_state.radii
    lower_clearance = xyz - radii[:, None]
    upper_clearance = np.asarray([domain_x_m, domain_y_m, domain_z_m]) - xyz - radii[:, None]
    penetration = np.maximum(0.0, -np.concatenate([lower_clearance, upper_clearance], axis=1))
    maximum_penetration = float(np.max(penetration))
    if maximum_penetration > MAX_BOUNDARY_PENETRATION_M:
        raise ValueError(
            f"A type-1 sphere extends outside the physical domain by "
            f"{maximum_penetration:g} m in {bed_state.source_path}"
        )
    domain_volume = domain_x_m * domain_y_m * domain_z_m
    full_solid_volume = float(np.sum((4.0 / 3.0) * np.pi * radii**3))
    cap_volume = 0.0
    for face in range(penetration.shape[1]):
        cap_volume += float(np.sum(sphere_cap_volume(radii, penetration[:, face])))
    in_domain_solid_volume = full_solid_volume - cap_volume
    porosity = 1.0 - in_domain_solid_volume / domain_volume
    if not 0.0 < porosity < 1.0:
        raise ValueError(
            f"Invalid clean-domain porosity {porosity} from {bed_state.source_path}"
        )
    return {
        "porosity": porosity,
        "type1_particle_count": len(radii),
        "maximum_boundary_penetration_m": maximum_penetration,
        "boundary_penetration_tolerance_m": MAX_BOUNDARY_PENETRATION_M,
        "boundary_cap_volume_removed_m3": cap_volume,
        "accepted_bed_data_path": str(bed_state.source_path),
        "accepted_bed_data_sha256": file_sha256(bed_state.source_path),
    }


def load_clean_domain_porosity(
    case_dir: Path,
    domain_x_m: float,
    domain_y_m: float,
    domain_z_m: float,
) -> float:
    """Return only clean-bed porosity for callers that do not need provenance."""
    return float(
        load_clean_domain_metrics(case_dir, domain_x_m, domain_y_m, domain_z_m)[
            "porosity"
        ]
    )


def write_case_outputs(
    out_dir: Path,
    run_id: str,
    audit: dict[str, object],
    time_series: pd.DataFrame,
    profile: pd.DataFrame,
    first_passage: pd.DataFrame,
) -> None:
    """Write traceable per-case outputs."""
    case_out = out_dir / "cases" / run_id
    case_out.mkdir(parents=True, exist_ok=True)
    write_strict_json(case_out / "audit.json", audit)
    time_series.to_csv(case_out / "breakthrough_timeseries.csv", index=False)
    profile.to_csv(case_out / "final_axial_profile.csv", index=False)
    first_passage.to_csv(case_out / "particle_first_passage.csv", index=False)


def strict_json_value(value: object) -> object:
    """Convert NumPy scalars and non-finite floats to strict JSON values."""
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
    """Write standards-compliant JSON with undefined numerical values as null."""
    path.write_text(
        json.dumps(strict_json_value(payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )


def sampled_axial_slip_reynolds_diagnostic(
    first_passage: pd.DataFrame,
    gas_velocity_m_s: float,
    fine_diameter_m: float,
    gas_density_kg_m3: float,
    gas_viscosity_pa_s: float,
) -> dict[str, float | str]:
    """Return nominal and dump-sampled axial slip Reynolds numbers.

    Velocity extrema are accumulated only through each particle's first outlet
    passage. The sampled maximum is therefore a saved-frame diagnostic, not a
    continuous collision-scale maximum.
    """
    scalars = np.asarray(
        [gas_velocity_m_s, fine_diameter_m, gas_density_kg_m3, gas_viscosity_pa_s],
        dtype=float,
    )
    if not np.isfinite(scalars).all() or np.any(scalars[1:] <= 0.0):
        raise ValueError("Slip-Reynolds inputs must be finite with positive diameter and gas properties")
    minima = pd.to_numeric(
        first_passage.get("minimum_sampled_vx_m_s", pd.Series(dtype=float)),
        errors="coerce",
    )
    maxima = pd.to_numeric(
        first_passage.get("maximum_sampled_vx_m_s", pd.Series(dtype=float)),
        errors="coerce",
    )
    valid = np.isfinite(minima) & np.isfinite(maxima)
    maximum_sampled_slip = (
        float("nan")
        if not valid.any()
        else float(
            np.maximum(
                np.abs(gas_velocity_m_s - minima[valid]),
                np.abs(gas_velocity_m_s - maxima[valid]),
            ).max()
        )
    )
    reynolds_factor = gas_density_kg_m3 * fine_diameter_m / gas_viscosity_pa_s
    return {
        "nominal_axial_slip_reynolds": reynolds_factor * abs(gas_velocity_m_s),
        "maximum_dump_sampled_axial_slip_m_s": maximum_sampled_slip,
        "maximum_dump_sampled_axial_slip_reynolds": reynolds_factor
        * maximum_sampled_slip,
        "sampled_slip_reynolds_scope": (
            "maximum over saved pre-first-passage axial velocity extrema; "
            "not a collision-scale continuous-time maximum"
        ),
    }


def analyze_manifest(
    project: Path,
    manifest: pd.DataFrame,
    input_audit: pd.DataFrame | None,
    out_dir: Path,
    outlet_m: float,
    dt_s: float,
    n_bins: int,
    landmark_age_s: float = LANDMARK_AGE_SINCE_FIRST_OBSERVATION_S,
    analysis_end_step: int | None = None,
    analysis_end_time_s: float | None = None,
    require_final_restart: bool = True,
) -> pd.DataFrame:
    """Analyze all materialized or running cases in a rescue run manifest."""
    base_config = yaml.safe_load((project / "configs/base.yaml").read_text(encoding="utf-8"))
    rho_g = float(base_config["rho_g"])
    mu_g = float(base_config["mu_g"])
    if rho_g <= 0.0 or mu_g <= 0.0:
        raise ValueError("rho_g and mu_g must be positive for slip-Reynolds auditing")
    audit_by_run: pd.DataFrame | None = None
    if input_audit is not None:
        required_audit_columns = {
            "run_id",
            "case_input_audit_passed",
            "fixed_nonperiodic_boundaries",
            "removal_direction_uniquely_xhigh",
            "open_downstream_boundary_present",
        }
        missing_audit_columns = required_audit_columns.difference(input_audit.columns)
        if missing_audit_columns:
            raise ValueError(
                "Input audit lacks unique-removal columns: "
                f"{sorted(missing_audit_columns)}"
            )
        if input_audit["run_id"].astype(str).duplicated().any():
            raise ValueError("Input audit contains duplicate run_id values.")
        audit_by_run = input_audit.set_index(input_audit["run_id"].astype(str))
    rows: list[dict[str, object]] = []
    for record in manifest.to_dict(orient="records"):
        run_id = str(record["run_id"])
        case_dir = project / str(record["case_dir"])
        if not case_dir.exists():
            audit = {"run_id": run_id, "status": "not_materialized", "issues": "missing_case_directory"}
            rows.append({**record, **audit})
            continue
        local_boundary_audit = verify_unique_xhigh_removal_input(
            transport_input_path(case_dir)
        )
        if not local_boundary_audit["unique_xhigh_removal_verified"]:
            raise ValueError(
                f"Run {run_id} does not locally verify a unique x-high removal boundary."
            )
        campaign_boundary_verified = audit_by_run is None
        if audit_by_run is not None:
            if run_id not in audit_by_run.index:
                raise ValueError(f"Input audit has no row for formal run {run_id}.")
            boundary_row = audit_by_run.loc[run_id]
            campaign_boundary_verified = all(
                str(boundary_row[column]).lower() == "true"
                for column in (
                    "case_input_audit_passed",
                    "fixed_nonperiodic_boundaries",
                    "removal_direction_uniquely_xhigh",
                    "open_downstream_boundary_present",
                )
            )
        if not campaign_boundary_verified:
            raise ValueError(
                f"Campaign audit does not verify a unique x-high boundary for {run_id}."
            )
        unique_xhigh_removal_verified = True
        domain_y_m, domain_z_m = load_physical_cross_section(case_dir)
        clean_domain_metrics = load_clean_domain_metrics(
            case_dir, outlet_m, domain_y_m, domain_z_m
        )
        bed_state = load_bed_state(case_dir)
        audit, time_series, profile, first_passage = analyze_case(
            case_dir=case_dir,
            run_id=run_id,
            outlet_m=outlet_m,
            total_injected=load_total_injected(case_dir),
            dt_s=dt_s,
            expected_time_s=(
                float(analysis_end_time_s)
                if analysis_end_time_s is not None
                else load_expected_simulation_time(
                    case_dir, float(record["observation_time_s"]) + 0.0005
                )
            ),
            n_bins=n_bins,
            landmark_age_s=landmark_age_s,
            initial_porosity=float(clean_domain_metrics["porosity"]),
            domain_y_m=domain_y_m,
            domain_z_m=domain_z_m,
            clean_domain_metadata={
                f"profile_clean_domain_{key}": value
                for key, value in clean_domain_metrics.items()
                if key != "porosity"
            },
            bed_state=bed_state,
            unique_xhigh_removal_verified=unique_xhigh_removal_verified,
            maximum_timestep=analysis_end_step,
            require_final_restart=require_final_restart,
        )
        case_config = yaml.safe_load((case_dir / "debris.yaml").read_text(encoding="utf-8"))
        gas_velocity = float(
            record.get("gas_velocity_m_s", case_config.get("gas_velocity"))
        )
        size_ratio = float(record.get("df_over_dp", case_config.get("df_over_dp")))
        particle_sizes = load_actual_particle_sizes(case_dir, bed_state, size_ratio)
        audit.update(particle_sizes)
        audit.update(
            sampled_axial_slip_reynolds_diagnostic(
                first_passage,
                gas_velocity,
                particle_sizes["actual_fine_particle_diameter_m"],
                rho_g,
                mu_g,
            )
        )
        write_case_outputs(out_dir, run_id, audit, time_series, profile, first_passage)
        rows.append({**record, **audit})
    return pd.DataFrame(rows)


def main() -> int:
    """Run the audited open-outlet post-processing workflow."""
    args = parse_args()
    project = Path(args.project_root).resolve()
    manifest = pd.read_csv(Path(args.manifest).resolve())
    input_audit = (
        None
        if args.input_audit is None
        else pd.read_csv(Path(args.input_audit).resolve())
    )
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    horizon_values = (args.analysis_end_step, args.analysis_end_time)
    if (horizon_values[0] is None) != (horizon_values[1] is None):
        raise ValueError(
            "--analysis-end-step and --analysis-end-time must be supplied together"
        )
    if args.allow_horizon_without_final_restart and horizon_values[0] is None:
        raise ValueError(
            "--allow-horizon-without-final-restart requires an analysis endpoint"
        )
    if horizon_values[0] is not None and (
        int(horizon_values[0]) < 0 or float(horizon_values[1]) <= 0.0
    ):
        raise ValueError("analysis endpoint step and time must be positive")
    if args.landmark_age <= 0.0:
        raise ValueError("--landmark-age must be positive")
    summary = analyze_manifest(
        project,
        manifest,
        input_audit,
        out_dir,
        args.outlet,
        args.dt,
        args.n_bins,
        landmark_age_s=args.landmark_age,
        analysis_end_step=args.analysis_end_step,
        analysis_end_time_s=args.analysis_end_time,
        require_final_restart=not args.allow_horizon_without_final_restart,
    )
    summary_path = out_dir / "rescue_open_transport_results.csv"
    summary.to_csv(summary_path, index=False)
    status_counts = summary["status"].value_counts(dropna=False).to_dict()
    write_strict_json(
        out_dir / "rescue_open_transport_audit.json",
        {"status_counts": status_counts, "outlet_m": args.outlet, "runs": len(summary)},
    )
    print(f"Wrote {summary_path}")
    print(pd.Series(status_counts).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
