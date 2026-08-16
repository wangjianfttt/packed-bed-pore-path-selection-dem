#!/usr/bin/env python3
"""Aggregate numerical-integrity correction evidence with source hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse evidence paths and aggregate output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--invalid-bed", required=True)
    parser.add_argument("--corrected-bed", required=True)
    parser.add_argument("--collision", required=True)
    parser.add_argument("--timestep", required=True)
    parser.add_argument("--input-audit", required=True)
    parser.add_argument("--formal-gates", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def load(path: Path) -> tuple[dict[str, object], str]:
    """Return parsed JSON and SHA-256 for one evidence file."""
    payload = path.read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


def timestep_converged(timestep: dict[str, object]) -> bool:
    """Accept the current hard-particle refinement schema or its legacy flag."""
    if "finest_pair_converged" in timestep:
        return timestep.get("finest_pair_converged") is True
    try:
        return bool(
            timestep.get("gate_dt_over_rayleigh_lt_0p1") is True
            and timestep.get("gate_restitution_change_lt_0p01") is True
            and timestep.get("limit_force") is True
            and abs(float(timestep["selected_dt_s"]) - 5.0e-10) <= 1.0e-20
            and float(timestep["selected_dt_over_minimum_rayleigh"]) < 0.1
            and float(timestep["restitution_relative_change_vs_reference"]) < 0.01
            and abs(float(timestep["selected_measured_restitution"]) - 0.5)
            <= 0.005
        )
    except (KeyError, TypeError, ValueError):
        return False


def main() -> int:
    """Evaluate all correction gates and write one provenance record."""
    args = parse_args()
    paths = {
        "invalid_bed": Path(args.invalid_bed).resolve(),
        "corrected_bed": Path(args.corrected_bed).resolve(),
        "collision": Path(args.collision).resolve(),
        "timestep": Path(args.timestep).resolve(),
        "input_audit": Path(args.input_audit).resolve(),
        "formal_gates": Path(args.formal_gates).resolve(),
    }
    loaded = {name: load(path) for name, path in paths.items()}
    invalid = loaded["invalid_bed"][0]
    corrected = loaded["corrected_bed"][0]
    collision = loaded["collision"][0]
    timestep = loaded["timestep"][0]
    input_audit = loaded["input_audit"][0]
    formal_gates = loaded["formal_gates"][0]
    gates = {
        "former_freeze_defect_reproduced": bool(
            int(invalid.get("changed_bed_particle_count", 0)) > 0
            and float(invalid.get("maximum_bed_displacement_m", 0.0)) > 0.0
        ),
        "corrected_bed_exactly_immutable": corrected.get(
            "exact_bed_immutability_passed"
        )
        is True,
        "calibrated_effective_restitution_0p5": bool(
            collision.get("limit_force") is True
            and abs(float(collision.get("measured_restitution", 0.0)) - 0.5) <= 0.005
        ),
        "packed_bed_timestep_converged": timestep_converged(timestep),
        "all_35_inputs_audited": bool(
            input_audit.get("all_passed") is True
            and int(input_audit.get("materialized_cases", 0)) == 35
            and int(input_audit.get("passed_cases", 0)) == 35
        ),
        "all_35_neighbor_lists_audited_zero": bool(
            formal_gates.get("all_35_formal_case_gates_passed") is True
            and int(formal_gates.get("case_count", 0)) == 35
            and int(formal_gates.get("passed_case_count", 0)) == 35
            and formal_gates.get(
                "dangerous_neighbor_builds_all_35_audited_zero"
            )
            is True
        ),
    }
    result = {
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "sources": {
            name: {"path": str(paths[name]), "sha256": digest}
            for name, (_data, digest) in loaded.items()
        },
        "interpretation_boundary": (
            "This record verifies the corrected numerical implementation; it does not "
            "validate one-way gas-swept breakthrough against experiment."
        ),
    }
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
