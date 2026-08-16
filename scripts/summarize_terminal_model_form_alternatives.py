#!/usr/bin/env python3
"""Verify and summarize terminal drag-model alternatives before paired comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


BRANCHES = ("finite_re", "vector_stokes")
KEY_COLUMNS = ("df_over_dp", "gas_velocity_m_s", "bed_seed", "release_seed")
EXPECTED_ROLES = {
    "low_drive_large_fine",
    "central_parameter_point",
    "high_drive_small_fine",
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_boolean(series: pd.Series, expected: bool, label: str) -> None:
    """Require every value in a tabular Boolean field to equal ``expected``."""

    values = series.map(lambda value: str(value).strip().lower() == "true")
    if not bool((values == expected).all()):
        raise ValueError(f"{label} does not equal {expected} for every case")


def verify_branch(branch: str, directory: Path) -> dict[str, Any]:
    """Verify one three-case terminal alternative and return its compact summary."""

    paths = {
        "transport": directory / "rescue_open_transport_results.csv",
        "runtime": directory / "sensitivity_runtime_audit.csv",
        "audit": directory / "rescue_open_transport_audit.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {branch} artifacts: {missing}")

    transport = pd.read_csv(paths["transport"])
    runtime = pd.read_csv(paths["runtime"])
    audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
    if len(transport) != 3 or len(runtime) != 3:
        raise ValueError(f"{branch} must contain exactly three terminal cases")
    if set(transport["predeclared_role"]) != EXPECTED_ROLES:
        raise ValueError(f"{branch} does not contain the three predeclared roles")
    if set(transport["status"]) != {"complete"}:
        raise ValueError(f"{branch} transport analysis is not terminal")
    if audit.get("status_counts") != {"complete": 3} or audit.get("runs") != 3:
        raise ValueError(f"{branch} transport audit is inconsistent")
    if not (transport["last_timestep"] == transport["expected_steps"]).all():
        raise ValueError(f"{branch} has incomplete saved-step coverage")
    if not (transport["time_coverage_ratio"] == 1.0).all():
        raise ValueError(f"{branch} has incomplete physical-time coverage")
    if not (transport["inserted_count_final"] == 3000).all():
        raise ValueError(f"{branch} does not contain 3,000 inserted fine particles per case")
    require_boolean(
        transport["open_collector_particle_accounting_passed"], True,
        f"{branch} open-collector accounting",
    )
    require_boolean(runtime["passed"], True, f"{branch} runtime check")
    require_boolean(runtime["runtime_timestep_safety"], True, f"{branch} timestep safety")
    require_boolean(runtime["frozen_bed_immutable"], True, f"{branch} frozen-bed check")
    require_boolean(runtime["fatal_signature"], False, f"{branch} fatal signature")
    if not (runtime["latest_step"] == runtime["target_step"]).all():
        raise ValueError(f"{branch} runtime records are not terminal")
    if int(runtime["dangerous_neighbor_builds_total"].sum()) != 0:
        raise ValueError(f"{branch} reports dangerous neighbor-list builds")

    reference_column = (
        "matched_stokes_run_id" if branch == "finite_re" else "matched_axial_stokes_run_id"
    )
    rows = []
    for row in transport.sort_values(list(KEY_COLUMNS)).itertuples(index=False):
        rows.append(
            {
                "df_over_dp": float(row.df_over_dp),
                "gas_velocity_m_s": float(row.gas_velocity_m_s),
                "bed_seed": int(row.bed_seed),
                "release_seed": int(row.release_seed),
                "predeclared_role": str(row.predeclared_role),
                "matched_reference_run_id": str(getattr(row, reference_column)),
                "btc_final": float(row.btc_final),
                "retention_final": float(row.retention_final),
                "outlet_count_final": int(row.outlet_count_final),
            }
        )
    return {
        "case_count": 3,
        "terminal_runtime_passed": True,
        "particle_accounting_passed": True,
        "dangerous_neighbor_builds_total": 0,
        "cases": rows,
        "artifact_sha256": {name: sha256(path) for name, path in paths.items()},
    }


def summarize(finite_re_dir: Path, vector_stokes_dir: Path, out: Path) -> dict[str, Any]:
    """Write a deterministic summary without claiming an unpaired model effect."""

    branch_dirs = {"finite_re": finite_re_dir, "vector_stokes": vector_stokes_dir}
    branches = {
        branch: verify_branch(branch, branch_dirs[branch]) for branch in BRANCHES
    }
    key_sets = {
        branch: {
            tuple(case[column] for column in KEY_COLUMNS)
            for case in summary["cases"]
        }
        for branch, summary in branches.items()
    }
    if key_sets["finite_re"] != key_sets["vector_stokes"]:
        raise ValueError("The two alternative branches do not cover the same parameter points")

    result = {
        "schema_version": 1,
        "status": "terminal_alternatives_complete_reference_pairs_pending",
        "interpretation_scope": (
            "Terminal alternative-model outputs only; differences from the axial Stokes "
            "reference must not be interpreted until all matched reference cases are terminal."
        ),
        "paired_reference_status": "pending",
        "paired_effect_metrics_computed": False,
        "branches": branches,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.read_text(encoding="utf-8") != serialized:
        raise FileExistsError(f"Refusing to overwrite a different summary: {out}")
    out.write_text(serialized, encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finite-re-dir", type=Path, required=True)
    parser.add_argument("--vector-stokes-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Run terminal alternative-model verification and summarization."""

    args = parse_args()
    result = summarize(
        args.finite_re_dir.resolve(), args.vector_stokes_dir.resolve(), args.out.resolve()
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
