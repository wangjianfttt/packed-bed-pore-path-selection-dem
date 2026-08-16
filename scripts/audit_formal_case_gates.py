#!/usr/bin/env python3
"""Aggregate live conservation/frozen-bed gate records for all formal runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    """Parse rescue root, run manifest, representative gate, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescue-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--representative-run-id", required=True)
    parser.add_argument("--representative-gate", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def audit_gates(
    rescue_root: Path,
    manifest: pd.DataFrame,
    representative_run_id: str,
    representative_gate: Path,
) -> pd.DataFrame:
    """Return one strict completion row for every materialized formal case."""
    rows = []
    selected = manifest[manifest["status"] == "materialized"]
    for record in selected.to_dict(orient="records"):
        run_id = str(record["run_id"])
        case_dir = rescue_root.parents[2] / str(record["case_dir"])
        gate_path = (
            representative_gate
            if run_id == representative_run_id
            else case_dir / "formal_case_gate.json"
        )
        if not gate_path.is_file():
            rows.append({"run_id": run_id, "gate_path": str(gate_path), "passed": False})
            continue
        data = json.loads(gate_path.read_text(encoding="utf-8"))
        timestep_samples = data.get("timestep_safety_samples", [])
        rayleigh_values = [float(item["rayleigh_fraction"]) for item in timestep_samples]
        hertz_values = [float(item["hertz_fraction"]) for item in timestep_samples]
        max_rayleigh = max(rayleigh_values, default=float("nan"))
        max_hertz = max(hertz_values, default=float("nan"))
        passed = bool(
            data.get("verdict") in {"passed_campaign_launched", "passed_audit_only"}
            and data.get("passed") is True
            and data.get("all_sampled_atom_conservation") is True
            and data.get("post_insertion_atom_conservation") is True
            and data.get("fatal_signature") is False
            and data.get("dangerous_neighbor_builds_audited") is True
            and data.get("dangerous_neighbor_builds_passed") is True
            and int(data.get("dangerous_neighbor_builds_total", -1)) == 0
            and int(data.get("expected_fine", 0)) == 3_000
            and int(data.get("expected_total_atoms", 0)) == 13_000
            and data.get("particle_accounting_mode")
            == "open_outlet_saved_domain_reconciliation"
            and data.get("thermo_steps_unmatched_to_saved_frame") == []
            and int(data.get("latest_step", -1)) >= int(data.get("target_step", 0))
            and data.get("frozen_bed_immutable") is True
            and data.get("runtime_timestep_safety") is True
            and data.get("log_sequence_monotonic") is True
            and data.get("duplicate_executor") is False
            and timestep_samples
            and all(bool(item.get("passed")) for item in timestep_samples)
        )
        rows.append(
            {
                "run_id": run_id,
                "gate_path": str(gate_path),
                "latest_step": data.get("latest_step"),
                "target_step": data.get("target_step"),
                "expected_fine": data.get("expected_fine"),
                "expected_total_atoms": data.get("expected_total_atoms"),
                "particle_accounting_mode": data.get("particle_accounting_mode"),
                "thermo_steps_unmatched_to_saved_frame": data.get(
                    "thermo_steps_unmatched_to_saved_frame"
                ),
                "all_sampled_atom_conservation": data.get(
                    "all_sampled_atom_conservation"
                ),
                "post_insertion_atom_conservation": data.get(
                    "post_insertion_atom_conservation"
                ),
                "frozen_bed_immutable": data.get("frozen_bed_immutable"),
                "fatal_signature": data.get("fatal_signature"),
                "dangerous_neighbor_builds_audited": data.get(
                    "dangerous_neighbor_builds_audited"
                ),
                "dangerous_neighbor_builds_total": data.get(
                    "dangerous_neighbor_builds_total"
                ),
                "dangerous_neighbor_builds_passed": data.get(
                    "dangerous_neighbor_builds_passed"
                ),
                "runtime_timestep_safety": data.get("runtime_timestep_safety"),
                "log_sequence_monotonic": data.get("log_sequence_monotonic"),
                "duplicate_executor": data.get("duplicate_executor"),
                "active_executor_count_at_final_audit": data.get(
                    "active_executor_count"
                ),
                "thermo_step_regression_count": data.get(
                    "thermo_step_regression_count"
                ),
                "insertion_step_regression_count": data.get(
                    "insertion_step_regression_count"
                ),
                "insertion_count_regression_count": data.get(
                    "insertion_count_regression_count"
                ),
                "maximum_rayleigh_fraction": max_rayleigh,
                "maximum_hertz_fraction": max_hertz,
                "passed": passed,
            }
        )
    return pd.DataFrame(rows)


def maximum_with_run(frame: pd.DataFrame, column: str) -> tuple[float | None, str | None]:
    """Return a finite column maximum and its run ID, or two nulls."""
    if column not in frame:
        return None, None
    numeric = pd.to_numeric(frame[column], errors="coerce")
    if not numeric.notna().any():
        return None, None
    index = numeric.idxmax()
    return float(numeric.loc[index]), str(frame.loc[index, "run_id"])


def main() -> int:
    """Write per-case and aggregate formal gate audits."""
    args = parse_args()
    frame = audit_gates(
        Path(args.rescue_root).resolve(),
        pd.read_csv(Path(args.manifest).resolve()),
        args.representative_run_id,
        Path(args.representative_gate).resolve(),
    )
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "formal_case_gate_audit.csv", index=False)
    all_passed = bool(len(frame) == 35 and frame["passed"].all())
    max_rayleigh, max_rayleigh_run = maximum_with_run(
        frame, "maximum_rayleigh_fraction"
    )
    max_hertz, max_hertz_run = maximum_with_run(frame, "maximum_hertz_fraction")
    dangerous_all_zero = bool(
        len(frame) == 35
        and frame.get(
            "dangerous_neighbor_builds_audited", pd.Series(dtype=bool)
        ).astype(str).str.lower().eq("true").all()
        and frame.get(
            "dangerous_neighbor_builds_passed", pd.Series(dtype=bool)
        ).astype(str).str.lower().eq("true").all()
        and pd.to_numeric(
            frame.get("dangerous_neighbor_builds_total", pd.Series(dtype=float)),
            errors="coerce",
        ).eq(0).all()
    )
    all_logs_monotonic = bool(
        len(frame) == 35
        and frame.get("log_sequence_monotonic", pd.Series(dtype=bool))
        .astype(str)
        .str.lower()
        .eq("true")
        .all()
    )
    duplicate_executors_absent = bool(
        len(frame) == 35
        and frame.get("duplicate_executor", pd.Series(dtype=bool))
        .astype(str)
        .str.lower()
        .eq("false")
        .all()
    )
    summary = {
        "case_count": len(frame),
        "passed_case_count": int(frame["passed"].sum()),
        "all_35_formal_case_gates_passed": all_passed,
        "maximum_rayleigh_fraction": max_rayleigh,
        "maximum_rayleigh_fraction_run_id": max_rayleigh_run,
        "maximum_hertz_fraction": max_hertz,
        "maximum_hertz_fraction_run_id": max_hertz_run,
        "runtime_timestep_safety_limit": 0.1,
        "dangerous_neighbor_builds_all_35_audited_zero": dangerous_all_zero,
        "all_35_log_sequences_monotonic": all_logs_monotonic,
        "all_35_duplicate_executors_absent": duplicate_executors_absent,
    }
    (out_dir / "formal_case_gate_audit.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
