#!/usr/bin/env python3
"""Fit an interim kinetic-energy decay diagnostic without accepting a bed."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np


THERMO_RE = re.compile(r"^\s*(\d+)\s+(\d+)\s+([0-9.eE+\-]+)", re.MULTILINE)


def read_thermo_energy(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unique positive-step thermo rows as step, atom count and energy."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    rows: dict[int, tuple[int, float]] = {}
    for step, atoms, energy in THERMO_RE.findall(text):
        value = float(energy)
        if int(step) > 0 and value > 0.0:
            rows[int(step)] = (int(atoms), value)
    if len(rows) < 3:
        raise ValueError(f"Need at least three positive-energy thermo rows: {path}")
    steps = np.asarray(sorted(rows), dtype=float)
    atoms = np.asarray([rows[int(step)][0] for step in steps], dtype=int)
    energy = np.asarray([rows[int(step)][1] for step in steps], dtype=float)
    return steps, atoms, energy


def fit_decay(steps: np.ndarray, energy: np.ndarray, target_step: int, tail_points: int) -> dict[str, float | int | bool]:
    """Fit log kinetic energy over the latest points and extrapolate diagnostically."""
    if len(steps) != len(energy) or len(steps) < 3:
        raise ValueError("Step and energy arrays must have equal length >= 3")
    count = min(int(tail_points), len(steps))
    x = steps[-count:]
    y = np.log(energy[-count:])
    slope, intercept = np.polyfit(x, y, 1)
    fitted = intercept + slope * x
    residual = y - fitted
    total = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum(residual**2) / total) if total > 0 else float("nan")
    decaying = bool(slope < 0.0)
    return {
        "frame_count": int(len(steps)),
        "fit_tail_point_count": int(count),
        "latest_step": int(steps[-1]),
        "latest_kinetic_energy_j": float(energy[-1]),
        "log_energy_slope_per_step": float(slope),
        "log_fit_r2": r2,
        "energy_half_life_steps": float(math.log(2.0) / -slope) if decaying else float("inf"),
        "target_step": int(target_step),
        "extrapolated_target_kinetic_energy_j": float(math.exp(intercept + slope * target_step)),
        "energy_is_decaying_over_fit_window": decaying,
        "mechanical_equilibrium_assessed": False,
    }


def main() -> int:
    """Analyze all matching case logs and write a hash-traced JSON snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--target-step", type=int, default=10_000_000)
    parser.add_argument("--tail-points", type=int, default=6)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    records = []
    for case_dir in sorted(root.glob("paper1_bed_*_extended_physical_90gpa")):
        log = case_dir / "run_stdout.log"
        steps, atoms, energy = read_thermo_energy(log)
        record = fit_decay(steps, energy, args.target_step, args.tail_points)
        record.update(
            {
                "run_id": case_dir.name,
                "atom_count_min": int(atoms.min()),
                "atom_count_max": int(atoms.max()),
                "log_path": str(log),
                "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
            }
        )
        records.append(record)
    if len(records) != 3:
        raise ValueError(f"Expected three bed logs under {root}, found {len(records)}")
    result = {
        "case_count": len(records),
        "all_atom_counts_constant_10000": all(
            r["atom_count_min"] == r["atom_count_max"] == 10_000 for r in records
        ),
        "all_energy_trends_decaying": all(r["energy_is_decaying_over_fit_window"] for r in records),
        "mechanical_equilibrium_assessed": False,
        "scope": "Interim trend diagnostic only; the terminal mechanical gate remains authoritative.",
        "cases": records,
    }
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
