#!/usr/bin/env python3
"""Audit terminal integrity of the three-bed repeats in three size regimes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


EXPECTED_SIZES = (0.0200, 0.0225, 0.0250)
EXPECTED_BEDS = (401, 501, 601)
EXPECTED_VELOCITY = 2.0
EXPECTED_RELEASE_SEED = 401


def sha256(path: Path) -> str:
    """Return a hexadecimal SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_manifest_rows(manifest: Path) -> list[dict[str, str]]:
    """Return the predeclared nine independent-packing rows."""
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row
        for row in rows
        if float(row["df_over_dp"]) in EXPECTED_SIZES
        and float(row["gas_velocity_m_s"]) == EXPECTED_VELOCITY
        and int(row["bed_seed"]) in EXPECTED_BEDS
        and int(row["release_seed"]) == EXPECTED_RELEASE_SEED
    ]
    expected = {(size, bed) for size in EXPECTED_SIZES for bed in EXPECTED_BEDS}
    observed = {(float(row["df_over_dp"]), int(row["bed_seed"])) for row in selected}
    if len(selected) != 9 or observed != expected:
        raise ValueError(
            "manifest does not contain exactly the three-size by three-bed "
            f"packing-repeat design: observed={sorted(observed)}"
        )
    return sorted(
        selected,
        key=lambda row: (float(row["df_over_dp"]), int(row["bed_seed"])),
    )


def audit_case(project_root: Path, row: dict[str, str]) -> dict[str, object]:
    """Audit one terminal case from its formal gate and final restart."""
    case_dir = Path(row["case_dir"])
    if not case_dir.is_absolute():
        case_dir = project_root / case_dir
    run_id = row["run_id"]
    gate_path = case_dir / "formal_case_gate.json"
    input_path = case_dir / "in.debris_injection"
    restart_path = case_dir / f"{run_id}.restart"
    if not gate_path.is_file():
        raise FileNotFoundError(f"missing formal gate: {gate_path}")
    if not input_path.is_file():
        raise FileNotFoundError(f"missing input: {input_path}")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    required_true = (
        "passed",
        "post_insertion_atom_conservation",
        "all_sampled_atom_conservation",
        "runtime_timestep_safety",
        "dangerous_neighbor_builds_audited",
        "dangerous_neighbor_builds_passed",
        "log_sequence_monotonic",
        "frozen_bed_immutable",
    )
    checks = {name: gate.get(name) is True for name in required_true}
    checks.update(
        {
            "declared_endpoint_reached": int(gate["latest_step"])
            >= int(gate["target_step"]),
            "no_fatal_signature": gate.get("fatal_signature") is False,
            "no_duplicate_executor": gate.get("duplicate_executor") is False,
            "final_restart_present": (
                restart_path.is_file() and restart_path.stat().st_size > 0
            ),
        }
    )
    return {
        "run_id": run_id,
        "df_over_dp": float(row["df_over_dp"]),
        "gas_velocity_m_s": float(row["gas_velocity_m_s"]),
        "bed_seed": int(row["bed_seed"]),
        "release_seed": int(row["release_seed"]),
        "observation_time_s": float(row["observation_time_s"]),
        "target_step": int(gate["target_step"]),
        "latest_step": int(gate["latest_step"]),
        "checks": checks,
        "passed": all(checks.values()),
        "formal_case_gate_sha256": sha256(gate_path),
        "input_sha256": sha256(input_path),
        "final_restart_size_bytes": (
            restart_path.stat().st_size if restart_path.is_file() else 0
        ),
    }


def build_audit(project_root: Path, manifest: Path) -> dict[str, object]:
    """Build the complete nine-case terminal audit."""
    cases = [
        audit_case(project_root, row) for row in selected_manifest_rows(manifest)
    ]
    passed = all(bool(case["passed"]) for case in cases)
    return {
        "schema_version": 1,
        "status": (
            "complete_three_regime_packing_repeat_terminal_audit"
            if passed
            else "failed_three_regime_packing_repeat_terminal_audit"
        ),
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest.resolve()),
        "manifest_sha256": sha256(manifest),
        "design": {
            "df_over_dp": list(EXPECTED_SIZES),
            "gas_velocity_m_s": EXPECTED_VELOCITY,
            "bed_seeds": list(EXPECTED_BEDS),
            "release_seed": EXPECTED_RELEASE_SEED,
            "case_count": 9,
        },
        "case_count": len(cases),
        "passed_case_count": sum(bool(case["passed"]) for case in cases),
        "all_terminal_integrity_checks_passed": passed,
        "manuscript_claim_scope": (
            "The three-regime independent-packing design and its nine terminal "
            "case-integrity checks are complete. Aggregate response values remain "
            "reserved for the complete 35-case synthesis."
        ),
        "cases": cases,
    }


def write_csv(path: Path, audit: dict[str, object]) -> None:
    """Write a compact case-level table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "run_id",
        "df_over_dp",
        "gas_velocity_m_s",
        "bed_seed",
        "release_seed",
        "observation_time_s",
        "target_step",
        "latest_step",
        "passed",
        "formal_case_gate_sha256",
        "input_sha256",
        "final_restart_size_bytes",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case in audit["cases"]:
            writer.writerow({name: case[name] for name in fields})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()
    audit = build_audit(args.project_root, args.manifest)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_csv(args.out_csv, audit)
    print(json.dumps(audit, indent=2))
    raise SystemExit(0 if audit["all_terminal_integrity_checks_passed"] else 2)


if __name__ == "__main__":
    main()
