#!/usr/bin/env python3
"""Decide whether the formal matrix must use Schiller--Naumann drag."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from model_form_decision_common import ComparisonColumns, validate_terminal_comparison


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one evidence file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decide(
    comparison_path: Path,
    contingency_root: Path,
    btc_limit: float = 0.05,
    rmst_limit: float = 0.15,
) -> dict[str, object]:
    """Return the predeclared finite-Re replacement decision."""
    if btc_limit <= 0.0 or rmst_limit <= 0.0:
        raise ValueError("Sensitivity limits must be positive")
    comparison_path = comparison_path.resolve()
    contingency_root = contingency_root.resolve()
    manifest_path = contingency_root / "finite_re_formal_manifest.csv"
    status_path = contingency_root / "CONTINGENCY_STATUS.json"
    for path in (comparison_path, manifest_path, status_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    comparison = pd.read_csv(comparison_path)
    evidence = validate_terminal_comparison(
        comparison,
        ComparisonColumns(
            reference_particle_count="particle_count_Stokes",
            candidate_particle_count="particle_count_Schiller-Naumann",
            reference_crossing_events="crossing_events_Stokes",
            candidate_crossing_events="crossing_events_Schiller-Naumann",
            reference_event_fraction="event_fraction_Stokes",
            candidate_event_fraction="event_fraction_Schiller-Naumann",
            reference_rmst_lower="rmst_lower_s_Stokes",
            reference_rmst_upper="rmst_upper_s_Stokes",
            candidate_rmst_lower="rmst_lower_s_Schiller-Naumann",
            candidate_rmst_upper="rmst_upper_s_Schiller-Naumann",
            horizon_columns=(
                "comparison_horizon_s_Stokes",
                "comparison_horizon_s_Schiller-Naumann",
            ),
        ),
        label="Finite-Re",
    )
    values = comparison[["delta_event_fraction", "max_abs_relative_rmst_change"]]

    manifest = pd.read_csv(manifest_path)
    if (
        len(manifest) != 35
        or "run_id" not in manifest
        or manifest["run_id"].duplicated().any()
    ):
        raise ValueError("Finite-Re contingency is not a 35-case unique matrix")
    missing_inputs = [
        str(contingency_root / str(run_id) / "in.debris_injection")
        for run_id in manifest["run_id"]
        if not (contingency_root / str(run_id) / "in.debris_injection").is_file()
    ]
    if missing_inputs:
        raise ValueError(f"Finite-Re contingency lacks inputs: {missing_inputs[:3]}")
    prepared = json.loads(status_path.read_text(encoding="utf-8"))
    if prepared.get("case_count") != 35:
        raise ValueError("Contingency status does not confirm 35 prepared cases")

    max_btc = float(values["delta_event_fraction"].abs().max())
    max_rmst = float(values["max_abs_relative_rmst_change"].abs().max())
    activation_required = max_btc > btc_limit or max_rmst > rmst_limit
    return {
        "schema_version": 2,
        "status": (
            "activation_required_not_launched"
            if activation_required
            else "axial_stokes_baseline_retained"
        ),
        "decision": (
            "activate_finite_re_matrix"
            if activation_required
            else "retain_axial_stokes_baseline"
        ),
        "activation_required": activation_required,
        "paired_case_count": len(comparison),
        "contingency_case_count": len(manifest),
        "limits": {
            "max_abs_delta_btc": btc_limit,
            "max_abs_relative_rmst_change": rmst_limit,
        },
        "observed": {
            "max_abs_delta_btc": max_btc,
            "max_abs_relative_rmst_change": max_rmst,
        },
        "terminal_evidence": evidence,
        "activation_reasons": [
            reason
            for reason, triggered in (
                ("absolute BTC difference exceeded 0.05 in at least one paired case", max_btc > btc_limit),
                ("absolute relative RMST difference exceeded 0.15 in at least one paired case", max_rmst > rmst_limit),
            )
            if triggered
        ],
        "comparison_path": str(comparison_path),
        "comparison_sha256": sha256(comparison_path),
        "contingency_manifest_path": str(manifest_path),
        "contingency_manifest_sha256": sha256(manifest_path),
        "decided_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def parse_args() -> argparse.Namespace:
    """Parse comparison, prepared matrix, limits, and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--contingency-root", required=True)
    parser.add_argument("--btc-limit", type=float, default=0.05)
    parser.add_argument("--rmst-limit", type=float, default=0.15)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the finite-Re model-selection decision atomically."""
    args = parse_args()
    result = decide(
        Path(args.comparison),
        Path(args.contingency_root),
        args.btc_limit,
        args.rmst_limit,
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
