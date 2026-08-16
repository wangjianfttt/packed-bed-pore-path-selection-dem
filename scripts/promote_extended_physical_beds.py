#!/usr/bin/env python3
"""Promote three passing contingency beds into the canonical campaign layout."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


SOURCE_RE = re.compile(r"paper1_bed_b(401|501|601)_extended_physical_90gpa")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one promoted artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_preparation_chain(source_root: Path) -> dict[int, dict[str, object]]:
    """Validate source coordinates and final physical inputs from the manifest."""
    manifest_path = source_root / "bed_extended_physical_manifest.csv"
    rows = list(csv.DictReader(manifest_path.read_text(encoding="utf-8").splitlines()))
    selected: dict[int, dict[str, object]] = {}
    source_audit_hashes: dict[str, str] = {}
    for row in rows:
        run_id = str(row.get("run_id", ""))
        match = SOURCE_RE.fullmatch(run_id)
        if match is None:
            raise ValueError(f"Unexpected preparation-manifest run ID: {run_id}")
        label = int(match.group(1))
        if label in selected:
            raise ValueError(f"Duplicate preparation manifest label b{label}")
        source_data = Path(str(row.get("source_data", ""))).resolve()
        expected_source_hash = str(row.get("source_data_sha256", ""))
        source_audit = Path(str(row.get("source_audit", ""))).resolve()
        final_input = source_root / run_id / "in.extended_physical_relaxation"
        if (
            not source_data.is_file()
            or len(expected_source_hash) != 64
            or sha256(source_data) != expected_source_hash
        ):
            raise ValueError(f"Preparation source-data digest mismatch for b{label}")
        if not source_audit.is_file():
            raise ValueError(f"Missing preparation source audit for b{label}")
        source_audit_hashes[str(source_audit)] = sha256(source_audit)
        text = final_input.read_text(encoding="utf-8")
        physical_lid = float(row["physical_lid_m"])
        initial_surface = float(row["initial_highest_surface_m"])
        checks = {
            "youngs_90gpa": "90000000000" in text,
            "physical_restitution": bool(re.search(r"coefficientRestitution peratomtypepair 2(?:\s+0\.43624){4}", text)),
            "friction_0p3": bool(re.search(r"coefficientFriction peratomtypepair 2(?:\s+0\.3){4}", text)),
            "time_step": bool(re.search(r"^timestep 1e-08$", text, re.MULTILINE)),
            "target_steps": bool(re.search(r"^run 10000000$", text, re.MULTILINE)),
            "physical_lid": bool(re.search(rf"zplane {re.escape(f'{physical_lid:.12g}')} limitForce on", text)),
            "lid_release": abs((physical_lid - initial_surface) - 5.0e-5) <= 1.0e-12,
            "limit_force": "pair_style gran model hertz tangential history limitForce on" in text,
            "no_high_dissipation_restitution": "0.06" not in text,
        }
        if not all(checks.values()):
            raise ValueError(f"Final physical-input audit failed for b{label}: {checks}")
        selected[label] = {
            "bed_label": label,
            "run_id": run_id,
            "source_data_path": str(source_data),
            "source_data_sha256": expected_source_hash,
            "source_audit_path": str(source_audit),
            "source_audit_sha256": source_audit_hashes[str(source_audit)],
            "final_physical_input_path": str(final_input.resolve()),
            "final_physical_input_sha256": sha256(final_input),
            "initial_highest_surface_m": initial_surface,
            "physical_lid_m": physical_lid,
            "lid_release_m": physical_lid - initial_surface,
            "target_final_step": int(row["target_final_step"]),
            "input_checks": checks,
        }
    if set(selected) != {401, 501, 601}:
        raise ValueError("Preparation manifest does not contain b401, b501 and b601")
    return selected


def promote(source_root: Path, canonical_root: Path, archive_parent: Path) -> dict:
    """Archive a failed canonical root and promote three digest-matched beds."""
    preparation = validate_preparation_chain(source_root)
    manifest_path = source_root / "bed_extended_physical_manifest.csv"
    audit_path = source_root / "analysis_results/bed_reequilibration_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    cases = audit.get("cases", [])
    if not (
        audit.get("all_three_beds_passed") is True
        and audit.get("passed_count") == 3
        and len(cases) == 3
        and all(case.get("passed") is True for case in cases)
    ):
        raise ValueError("Contingency audit does not certify three passing beds")
    selected: dict[int, dict] = {}
    for case in cases:
        match = SOURCE_RE.fullmatch(str(case.get("run_id", "")))
        if match is None:
            raise ValueError(f"Unexpected contingency run ID: {case.get('run_id')}")
        label = int(match.group(1))
        if label in selected:
            raise ValueError(f"Duplicate contingency bed b{label}")
        selected[label] = case
    if set(selected) != {401, 501, 601}:
        raise ValueError("Contingency audit lacks the required bed labels")

    archive_parent.mkdir(parents=True, exist_ok=True)
    archived_root: Path | None = None
    if canonical_root.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        archived_root = archive_parent / f"failed_incremental_beds_{stamp}"
        if archived_root.exists():
            raise FileExistsError(archived_root)
        shutil.move(str(canonical_root), str(archived_root))
    canonical_root.mkdir(parents=True)

    promoted_cases: list[dict] = []
    for label in (401, 501, 601):
        source_case = selected[label]
        source_run = str(source_case["run_id"])
        source_dir = source_root / source_run
        source_data = source_dir / f"{source_run}.data"
        source_restart = source_dir / f"{source_run}.restart"
        expected_data = str(source_case.get("final_data_sha256", ""))
        expected_restart = str(source_case.get("final_restart_sha256", ""))
        if sha256(source_data) != expected_data or sha256(source_restart) != expected_restart:
            raise ValueError(f"Contingency artifact digest mismatch for b{label}")

        run_id = f"paper1_bed_b{label}_reequilibrated_stage2_90gpa"
        target_dir = canonical_root / run_id
        target_dir.mkdir()
        target_data = target_dir / f"{run_id}.data"
        target_restart = target_dir / f"{run_id}.restart"
        shutil.copy2(source_data, target_data)
        shutil.copy2(source_restart, target_restart)
        if sha256(target_data) != expected_data or sha256(target_restart) != expected_restart:
            raise ValueError(f"Promoted artifact digest mismatch for b{label}")
        promoted = dict(source_case)
        promoted.update(
            {
                "run_id": run_id,
                "final_data_path": str(target_data.resolve()),
                "final_restart_path": str(target_restart.resolve()),
                "promoted_from_run_id": source_run,
                "promoted_from_audit": str(audit_path.resolve()),
            }
        )
        promoted_cases.append(promoted)

    promoted_audit = dict(audit)
    promoted_audit.update(
        {
            "cases": promoted_cases,
            "promotion_type": "digest_preserving_extended_physical_to_canonical",
            "source_audit": str(audit_path.resolve()),
            "archived_failed_canonical_root": (
                None if archived_root is None else str(archived_root.resolve())
            ),
        }
    )
    out = canonical_root / "analysis_results"
    out.mkdir()
    (out / "bed_reequilibration_audit.json").write_text(
        json.dumps(promoted_audit, indent=2), encoding="utf-8"
    )
    preparation_records = []
    for case in promoted_cases:
        label = int(re.search(r"b(401|501|601)_", str(case["run_id"])).group(1))
        record = dict(preparation[label])
        record.update(
            {
                "promoted_run_id": case["run_id"],
                "promoted_data_path": case["final_data_path"],
                "promoted_data_sha256": case["final_data_sha256"],
                "promoted_restart_path": case["final_restart_path"],
                "promoted_restart_sha256": case["final_restart_sha256"],
            }
        )
        preparation_records.append(record)
    preparation_provenance = {
        "preparation_chain_passed": True,
        "case_count": len(preparation_records),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "final_bed_audit_path": str(audit_path.resolve()),
        "final_bed_audit_sha256": sha256(audit_path),
        "cases": preparation_records,
    }
    provenance_path = out / "bed_preparation_provenance.json"
    provenance_path.write_text(
        json.dumps(preparation_provenance, indent=2), encoding="utf-8"
    )
    promoted_audit["bed_preparation_provenance_path"] = str(provenance_path.resolve())
    promoted_audit["bed_preparation_provenance_sha256"] = sha256(provenance_path)
    (out / "bed_reequilibration_audit.json").write_text(
        json.dumps(promoted_audit, indent=2), encoding="utf-8"
    )
    return promoted_audit


def parse_args() -> argparse.Namespace:
    """Parse contingency, canonical and archive roots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--canonical-root", required=True)
    parser.add_argument("--archive-parent", required=True)
    return parser.parse_args()


def main() -> int:
    """Run strict digest-preserving promotion."""
    args = parse_args()
    result = promote(
        Path(args.source_root).resolve(),
        Path(args.canonical_root).resolve(),
        Path(args.archive_parent).resolve(),
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
