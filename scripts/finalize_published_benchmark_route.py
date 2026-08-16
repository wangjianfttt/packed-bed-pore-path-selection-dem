#!/usr/bin/env python3
"""Finalize the benchmark route after the formal 6k bed-mode comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROVISIONAL_FROZEN = "formal_frozen_source_count_subject_to_6000_bed_mode_gate"
FORMAL_DYNAMIC = "formal_dynamic_source_count_required"
UNAVAILABLE = "external_profile_validation_unavailable"
BOUNDED = "bounded_external_comparison_only"


def finalize_route(
    preliminary: dict[str, object] | None,
    bed_mode: pd.DataFrame | None,
    terminal: dict[str, object] | None = None,
    maximum_nrmse: float = 0.10,
    minimum_correlation: float = 0.90,
) -> dict[str, object]:
    """Return the final source-count route without accepting frozen bias."""
    if maximum_nrmse <= 0.0 or not 0.0 < minimum_correlation <= 1.0:
        raise ValueError("Bed-mode route thresholds are invalid")
    terminal_status = str((terminal or {}).get("status", ""))
    if terminal_status == "terminal_cap_reached":
        return {
            "status": "selected",
            "route": BOUNDED,
            "route_stage": "final",
            "validation_claim_allowed": False,
            "terminal_status": terminal_status,
            "required_formal_dynamic_particle_counts": [],
            "scope": (
                "The predeclared maximum observation window was reached before "
                "the terminal collection conditions. The completed 6,000-particle "
                "frozen/dynamic comparison is retained as a bounded finite-window "
                "external comparison, not as validation of terminal collection, "
                "gas-swept breakthrough magnitude, or gas-solid coupling."
            ),
        }
    if terminal_status and terminal_status != "terminal_complete":
        raise ValueError(f"Unsupported terminal benchmark state: {terminal_status}")
    if bed_mode is None or bed_mode.empty:
        if not preliminary or preliminary.get("status") != "selected":
            return {"status": "pending", "route": "waiting_for_formal_6000_bed_mode_gate"}
        route = str(preliminary.get("route", ""))
        if route in {FORMAL_DYNAMIC, UNAVAILABLE}:
            return {
                **preliminary,
                "status": "selected",
                "route_stage": "final",
                "preliminary_route": route,
            }
        if route != PROVISIONAL_FROZEN:
            raise ValueError(f"Unsupported preliminary route: {route}")
        return {
            "status": "pending",
            "route": "waiting_for_formal_6000_bed_mode_gate",
            "preliminary_route": route,
        }
    preliminary_route = (
        str(preliminary.get("route", ""))
        if preliminary and preliminary.get("status") == "selected"
        else "formal_6000_bed_mode_pair"
    )
    required = {
        "reference_bed_mode",
        "candidate_bed_mode",
        "profile_rmse_normalized_by_reference_range",
        "profile_correlation",
    }
    missing = required.difference(bed_mode.columns)
    if missing or len(bed_mode) != 1:
        raise ValueError(
            f"Formal bed-mode comparison must have one complete row; missing={sorted(missing)}"
        )
    row = bed_mode.iloc[0]
    nrmse = float(row["profile_rmse_normalized_by_reference_range"])
    correlation = float(row["profile_correlation"])
    finite = np.isfinite([nrmse, correlation]).all()
    identity = bool(
        row["reference_bed_mode"] == "frozen"
        and row["candidate_bed_mode"] == "dynamic"
    )
    bounded = bool(
        finite
        and identity
        and nrmse <= maximum_nrmse
        and correlation >= minimum_correlation
    )
    return {
        "status": "selected",
        "route": PROVISIONAL_FROZEN if bounded else FORMAL_DYNAMIC,
        "route_stage": "final",
        "preliminary_route": preliminary_route,
        "formal_6000_bed_mode_gate_passed": bounded,
        "profile_rmse_normalized_by_reference_range": nrmse,
        "profile_correlation": correlation,
        "maximum_profile_rmse_normalized_by_reference_range": maximum_nrmse,
        "minimum_profile_correlation": minimum_correlation,
        "required_formal_dynamic_particle_counts": [] if bounded else [12000, 60000],
        "scope": (
            "The frozen 60,000-particle source-count route is retained only when "
            "the formal 6,000-particle frozen/dynamic profile substitution gate passes."
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse preliminary decision, optional bed-mode table and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preliminary")
    parser.add_argument("--bed-mode")
    parser.add_argument("--terminal")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write a hash-bound final route decision atomically."""
    args = parse_args()
    preliminary_path = Path(args.preliminary).resolve() if args.preliminary else None
    preliminary = (
        json.loads(preliminary_path.read_text(encoding="utf-8"))
        if preliminary_path and preliminary_path.is_file()
        else None
    )
    bed_path = Path(args.bed_mode).resolve() if args.bed_mode else None
    bed_mode = pd.read_csv(bed_path) if bed_path and bed_path.is_file() else None
    terminal_path = Path(args.terminal).resolve() if args.terminal else None
    terminal = (
        json.loads(terminal_path.read_text(encoding="utf-8"))
        if terminal_path and terminal_path.is_file()
        else None
    )
    result = finalize_route(preliminary, bed_mode, terminal)
    if preliminary_path and preliminary_path.is_file():
        result["preliminary_decision_path"] = str(preliminary_path)
        result["preliminary_decision_sha256"] = hashlib.sha256(
            preliminary_path.read_bytes()
        ).hexdigest()
    if bed_path and bed_path.is_file():
        result["bed_mode_evidence_path"] = str(bed_path)
        result["bed_mode_evidence_sha256"] = hashlib.sha256(
            bed_path.read_bytes()
        ).hexdigest()
    if terminal_path and terminal_path.is_file():
        result["terminal_decision_path"] = str(terminal_path)
        result["terminal_decision_sha256"] = hashlib.sha256(
            terminal_path.read_bytes()
        ).hexdigest()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
