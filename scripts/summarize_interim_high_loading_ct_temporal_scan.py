#!/usr/bin/env python3
"""Summarize preterminal 25 um P4 CT evolution without releasing endpoint claims."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median


TOPOLOGY_STATUS = "exploratory_resolution_comparison"
PHASE_STATUS = "complete_exploratory_preterminal_ct_grid_phase_sensitivity"


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one source file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_snapshot(step_dir: Path, timestep_s: float) -> dict[str, object]:
    """Validate and summarize one topology/grid-phase snapshot pair."""
    topology_path = step_dir / "ct_topology_resolution.json"
    phase_path = step_dir / "ct_grid_phase_sensitivity.json"
    phase_csv_path = step_dir / "ct_grid_phase_sensitivity.csv"
    topology = json.loads(topology_path.read_text(encoding="utf-8"))
    phase = json.loads(phase_path.read_text(encoding="utf-8"))
    step = int(topology["source_timestep"])
    if int(phase["source_timestep"]) != step:
        raise ValueError(f"Topology/phase timestep mismatch in {step_dir}")
    if topology.get("status") != TOPOLOGY_STATUS:
        raise ValueError(f"Unexpected topology status in {topology_path}")
    if phase.get("status") != PHASE_STATUS:
        raise ValueError(f"Unexpected preterminal phase status in {phase_path}")
    resolutions = topology.get("resolutions", [])
    if len(resolutions) != 1 or abs(
        float(resolutions[0]["voxel_size_m"]) - 25.0e-6
    ) > 1.0e-15:
        raise ValueError(f"Expected one 25 um resolution in {topology_path}")
    reference = phase.get("nominal_reference_check", {})
    if reference.get("all_checks_passed") is not True:
        raise ValueError(f"Nominal phase does not reproduce topology in {phase_path}")
    with phase_csv_path.open(encoding="utf-8", newline="") as handle:
        phase_rows = list(csv.DictReader(handle))
    labels = {row["phase_label"] for row in phase_rows}
    if len(phase_rows) != 9 or len(labels) != 9:
        raise ValueError(f"Expected nine unique grid phases in {phase_csv_path}")
    if {int(row["source_timestep"]) for row in phase_rows} != {step}:
        raise ValueError(f"Phase CSV timestep mismatch in {phase_csv_path}")
    void_losses = [
        float(row["clean_void_fraction"]) - float(row["loaded_void_fraction"])
        for row in phase_rows
    ]
    case_id = step_dir.parent.name
    return {
        "case_id": case_id,
        "source_timestep": step,
        "physical_time_s": step * timestep_s,
        "source_frame_fine_particle_count": int(
            phase["source_frame_fine_particle_count"]
        ),
        "void_fraction_loss_phase_median": median(void_losses),
        "void_fraction_loss_phase_min": min(void_losses),
        "void_fraction_loss_phase_max": max(void_losses),
        "void_fraction_loss_phase_span": max(void_losses) - min(void_losses),
        "void_fraction_loss_nonnegative_all_phases": all(
            value >= -1.0e-15 for value in void_losses
        ),
        "euler_grid_phase_stable": phase["euler_grid_phase_stable"] is True,
        "interface_grid_phase_stable": (
            phase["interface_grid_phase_stable"] is True
        ),
        "grid_phase_decision": str(phase["decision"]),
        "topology_json_sha256": sha256(topology_path),
        "grid_phase_json_sha256": sha256(phase_path),
        "grid_phase_csv_sha256": sha256(phase_csv_path),
    }


def summarize(
    scan_root: Path,
    timestep_s: float,
    expected_snapshot_count: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Build snapshot rows and a conservative partial/complete summary."""
    if timestep_s <= 0.0 or expected_snapshot_count <= 0:
        raise ValueError("timestep and expected snapshot count must be positive")
    rows = [
        load_snapshot(path.parent, timestep_s)
        for path in sorted(scan_root.glob("cases/*/step_*/ct_grid_phase_sensitivity.json"))
    ]
    if len({(row["case_id"], row["source_timestep"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate case/timestep snapshot")
    rows.sort(key=lambda row: (str(row["case_id"]), int(row["source_timestep"])))
    case_summaries: dict[str, dict[str, object]] = {}
    for case_id in sorted({str(row["case_id"]) for row in rows}):
        subset = [row for row in rows if row["case_id"] == case_id]
        latest = subset[-1]
        positive_envelope_rows = [
            row
            for row in subset
            if float(row["void_fraction_loss_phase_min"]) > 0.0
        ]
        first_positive = positive_envelope_rows[0] if positive_envelope_rows else None
        processed_timestep_gaps = [
            int(later["source_timestep"]) - int(earlier["source_timestep"])
            for earlier, later in zip(subset, subset[1:])
        ]
        median_void_losses = [
            float(row["void_fraction_loss_phase_median"]) for row in subset
        ]
        median_void_loss_differences = [
            later - earlier
            for earlier, later in zip(median_void_losses, median_void_losses[1:])
        ]
        nondecreasing_transition_count = sum(
            difference >= -1.0e-15
            for difference in median_void_loss_differences
        )
        trailing_euler_stable_count = 0
        trailing_interface_stable_count = 0
        for row in reversed(subset):
            if row["euler_grid_phase_stable"] is not True:
                break
            trailing_euler_stable_count += 1
        for row in reversed(subset):
            if row["interface_grid_phase_stable"] is not True:
                break
            trailing_interface_stable_count += 1
        trailing_euler_start = (
            subset[-trailing_euler_stable_count]
            if trailing_euler_stable_count
            else None
        )
        trailing_interface_start = (
            subset[-trailing_interface_stable_count]
            if trailing_interface_stable_count
            else None
        )
        case_summaries[case_id] = {
            "snapshot_count": len(subset),
            "first_timestep": int(subset[0]["source_timestep"]),
            "latest_timestep": int(latest["source_timestep"]),
            "latest_physical_time_s": float(latest["physical_time_s"]),
            "latest_source_frame_fine_particle_count": int(
                latest["source_frame_fine_particle_count"]
            ),
            "latest_void_fraction_loss_phase_median": float(
                latest["void_fraction_loss_phase_median"]
            ),
            "latest_void_fraction_loss_phase_min": float(
                latest["void_fraction_loss_phase_min"]
            ),
            "latest_void_fraction_loss_phase_max": float(
                latest["void_fraction_loss_phase_max"]
            ),
            "processed_timestep_gap_min": (
                min(processed_timestep_gaps) if processed_timestep_gaps else None
            ),
            "processed_timestep_gap_max": (
                max(processed_timestep_gaps) if processed_timestep_gaps else None
            ),
            "processed_timestep_spacing_uniform": (
                len(set(processed_timestep_gaps)) == 1
                if processed_timestep_gaps
                else None
            ),
            "void_loss_phase_median_successive_processed_transition_count": len(
                median_void_loss_differences
            ),
            "void_loss_phase_median_nondecreasing_successive_processed_count": (
                nondecreasing_transition_count
            ),
            "void_loss_phase_median_nondecreasing_all_successive_processed_snapshots": (
                nondecreasing_transition_count == len(median_void_loss_differences)
            ),
            "void_loss_nonnegative_all_phase_snapshot_count": sum(
                row["void_fraction_loss_nonnegative_all_phases"] is True
                for row in subset
            ),
            "euler_grid_phase_stable_snapshot_count": sum(
                row["euler_grid_phase_stable"] is True for row in subset
            ),
            "current_trailing_euler_grid_phase_stable_snapshot_count": (
                trailing_euler_stable_count
            ),
            "current_trailing_euler_grid_phase_stable_start_timestep": (
                int(trailing_euler_start["source_timestep"])
                if trailing_euler_start is not None
                else None
            ),
            "interface_grid_phase_stable_snapshot_count": sum(
                row["interface_grid_phase_stable"] is True for row in subset
            ),
            "current_trailing_interface_grid_phase_stable_snapshot_count": (
                trailing_interface_stable_count
            ),
            "current_trailing_interface_grid_phase_stable_start_timestep": (
                int(trailing_interface_start["source_timestep"])
                if trailing_interface_start is not None
                else None
            ),
            "grid_phase_sensitive_snapshot_count": sum(
                row["grid_phase_decision"]
                == "quantitative_topology_response_grid_phase_sensitive"
                for row in subset
            ),
            "first_processed_snapshot_with_positive_phase_envelope_min_timestep": (
                int(first_positive["source_timestep"])
                if first_positive is not None
                else None
            ),
            "first_processed_snapshot_with_positive_phase_envelope_min_time_s": (
                float(first_positive["physical_time_s"])
                if first_positive is not None
                else None
            ),
            "first_processed_snapshot_with_positive_phase_envelope_min_fine_count": (
                int(first_positive["source_frame_fine_particle_count"])
                if first_positive is not None
                else None
            ),
            "first_processed_snapshot_with_positive_phase_envelope_min_value": (
                float(first_positive["void_fraction_loss_phase_min"])
                if first_positive is not None
                else None
            ),
        }
    complete = len(rows) == expected_snapshot_count
    return rows, {
        "schema_version": 2,
        "status": (
            "complete_interim_preterminal_ct_temporal_scan"
            if complete
            else "partial_interim_preterminal_ct_temporal_scan"
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_scope": "interim_preterminal_diagnostic_not_terminal_evidence",
        "manuscript_terminal_claims_allowed": False,
        "timestep_s": timestep_s,
        "expected_snapshot_count": expected_snapshot_count,
        "completed_snapshot_count": len(rows),
        "case_count": len(case_summaries),
        "case_summaries": case_summaries,
        "metric_scope": {
            "void_fraction_loss": (
                "Reported as the nine-grid-phase min/median/max envelope. The "
                "first positive-envelope record is only the first processed saved "
                "snapshot whose phase-envelope minimum exceeds zero; it is not a "
                "resolved physical onset threshold. Nondecreasing-transition counts "
                "apply only to successive processed snapshots; partial summaries "
                "may contain timestep gaps while parallel workers are active."
            ),
            "euler_and_interface_exponent": (
                "Sensitivity flags only; phase-sensitive values are excluded from "
                "quantitative mechanism claims. Trailing-stability fields describe "
                "only the currently processed suffix and may change as later "
                "snapshots complete."
            ),
        },
        "all_snapshot_checks_passed": bool(rows),
    }


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    """Write deterministic snapshot rows."""
    if not rows:
        raise ValueError("No completed CT snapshot pairs found")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-root", type=Path, required=True)
    parser.add_argument("--timestep-s", type=float, required=True)
    parser.add_argument("--expected-snapshot-count", type=int, required=True)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    rows, summary = summarize(
        args.scan_root.resolve(), args.timestep_s, args.expected_snapshot_count
    )
    write_rows(args.out_csv.resolve(), rows)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 2 if args.require_complete and summary["completed_snapshot_count"] != args.expected_snapshot_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
