#!/usr/bin/env python3
"""Audit partial runtime health of incrementally compressed DEM beds."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml


THERMO_RE = re.compile(
    r"(?m)^\s*(\d+)\s+(\d+)\s+([-+0-9.eE]+)\s+"
    r"([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*$"
)
FATAL_RE = re.compile(
    r"(?im)^\s*(?:ERROR(?:\s+on proc|:)|Lost atoms:|MPI_ABORT|"
    r"Segmentation fault|Killed\b)"
)


def inspect_case(case_dir: Path, config: dict) -> dict[str, object]:
    """Return a health snapshot without claiming mechanical equilibrium."""
    stdout = (case_dir / "run_stdout.log").read_text(
        encoding="utf-8", errors="ignore"
    )
    stderr_path = case_dir / "run_stderr.log"
    stderr = (
        stderr_path.read_text(encoding="utf-8", errors="ignore")
        if stderr_path.exists()
        else ""
    )
    samples = [
        (int(step), int(atoms), float(ke), float(rayleigh), float(hertz))
        for step, atoms, ke, rayleigh, hertz in THERMO_RE.findall(stdout)
    ]
    latest = max(samples, key=lambda row: row[0]) if samples else None
    target = int(config["target_steps"])
    compression_steps = int(
        round(
            (float(config["start_lid_m"]) - float(config["target_lid_m"]))
            / float(config["lid_increment_m"])
        )
    ) * int(config["steps_per_increment"])
    latest_step = -1 if latest is None else latest[0]
    completed_increments = min(
        max(latest_step, 0) // int(config["steps_per_increment"]),
        compression_steps // int(config["steps_per_increment"]),
    )
    lid_height = max(
        float(config["target_lid_m"]),
        float(config["start_lid_m"])
        - completed_increments * float(config["lid_increment_m"]),
    )
    expected_atoms = int(config["acceptance"]["particle_count"])
    all_atoms_conserved = bool(samples) and all(row[1] == expected_atoms for row in samples)
    runtime_limit = 0.1
    timestep_safe = bool(samples) and all(
        row[3] <= runtime_limit and row[4] <= runtime_limit for row in samples
    )
    fatal = bool(FATAL_RE.search(stdout + "\n" + stderr))
    health_passed = bool(samples and all_atoms_conserved and timestep_safe and not fatal)
    return {
        "run_id": case_dir.name,
        "latest_step": latest_step,
        "target_step": target,
        "progress_fraction": max(0.0, min(1.0, latest_step / target)),
        "phase": (
            "not_started"
            if latest_step < 0
            else "incremental_compression"
            if latest_step < compression_steps
            else "physical_contact_relaxation"
            if latest_step < target
            else "runtime_complete"
        ),
        "completed_lid_increments": completed_increments,
        "total_lid_increments": compression_steps
        // int(config["steps_per_increment"]),
        "inferred_lid_height_m": lid_height,
        "latest_atom_count": None if latest is None else latest[1],
        "latest_kinetic_energy_j": None if latest is None else latest[2],
        "maximum_runtime_rayleigh_fraction": (
            None if not samples else max(row[3] for row in samples)
        ),
        "maximum_runtime_hertz_fraction": (
            None if not samples else max(row[4] for row in samples)
        ),
        "all_sampled_atom_conservation": all_atoms_conserved,
        "runtime_timestep_safety": timestep_safe,
        "fatal_signature": fatal,
        "runtime_health_passed": health_passed,
        "mechanical_equilibrium_assessed": False,
        "mechanical_equilibrium_passed": None,
    }


def audit(root: Path, config: dict) -> tuple[pd.DataFrame, dict[str, object]]:
    """Audit all configured beds and return table plus aggregate state."""
    rows = []
    for label in config["bed_labels"]:
        case = root / f"paper1_bed_b{int(label)}_reequilibrated_stage2_90gpa"
        if not case.is_dir():
            raise FileNotFoundError(case)
        rows.append(inspect_case(case, config))
    frame = pd.DataFrame(rows)
    summary = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_count": len(frame),
        "runtime_healthy_count": int(frame["runtime_health_passed"].sum()),
        "all_runtime_healthy": bool(frame["runtime_health_passed"].all()),
        "all_runtime_complete": bool(
            (frame["latest_step"] >= frame["target_step"]).all()
        ),
        "mechanical_equilibrium_assessed": False,
        "mechanical_equilibrium_passed": None,
        "scope": (
            "Partial runtime health only; final speed, displacement, height, "
            "overlap and packing gates remain mandatory."
        ),
        "cases": rows,
    }
    return frame, summary


def parse_args() -> argparse.Namespace:
    """Parse case root, YAML configuration, and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write CSV and JSON runtime-health snapshots."""
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    frame, summary = audit(Path(args.root).resolve(), config)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "incremental_bed_runtime_health.csv", index=False)
    (out / "incremental_bed_runtime_health.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_runtime_healthy"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
