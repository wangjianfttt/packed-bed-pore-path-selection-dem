#!/usr/bin/env python3
"""Promote an accepted original bed plus hash-traced physical continuations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from promote_extended_physical_beds import validate_preparation_chain


LABELS = (401, 501, 601)
REQUIRED_TERMINAL_CHECKS = {
    "target_step",
    "terminal_frames_consecutive",
    "particle_count",
    "rms_speed",
    "max_speed",
    "q95_incremental_displacement",
    "max_incremental_displacement",
    "height_stability",
    "overlap",
    "packing_fraction",
    "fatal_absent",
    "restart_nonempty",
    "data_nonempty",
    "data_matches_final_dump",
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one provenance artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_mapping(value: str) -> tuple[int, Path]:
    """Parse one BED_LABEL=PATH argument."""
    label, path = value.split("=", 1)
    return int(label), Path(path).resolve()


def validate_terminal_case(case: dict, label: int) -> tuple[Path, Path]:
    """Require the complete strict terminal gate and hash-bound artifacts."""
    checks = case.get("checks", {})
    missing = sorted(REQUIRED_TERMINAL_CHECKS.difference(checks))
    failed = sorted(name for name in REQUIRED_TERMINAL_CHECKS if checks.get(name) is not True)
    if case.get("passed") is not True or missing or failed:
        raise ValueError(
            f"Strict terminal audit failed for b{label}: missing={missing}, failed={failed}"
        )
    expected_steps = [9_500_000, 9_600_000, 9_700_000, 9_800_000, 9_900_000, 10_000_000]
    tolerance = float(case.get("data_dump_position_tolerance_m", float("nan")))
    difference = float(case.get("data_dump_max_position_difference_m", float("inf")))
    if not (
        case.get("terminal_six_frame_steps") == expected_steps
        and abs(tolerance - 1.0e-7) <= 1.0e-15
        and 0.0 <= difference <= tolerance
    ):
        raise ValueError(f"Strict terminal raw evidence is invalid for b{label}")
    data = Path(case["final_data_path"]).resolve()
    restart = Path(case["final_restart_path"]).resolve()
    if not data.is_file() or not restart.is_file() or data.stat().st_size <= 0 or restart.stat().st_size <= 0:
        raise ValueError(f"Strict terminal artifacts are missing or empty for b{label}")
    if sha256(data) != case["final_data_sha256"] or sha256(restart) != case[
        "final_restart_sha256"
    ]:
        raise ValueError(f"Continuation terminal artifact mismatch for b{label}")
    return data, restart


def load_strict_original_case(audit_path: Path, label: int) -> dict:
    """Load one independently regenerated strict audit for an original bed."""
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    cases = audit.get("cases", [])
    if audit.get("all_requested_beds_passed") is not True or len(cases) != 1:
        raise ValueError(f"Original strict terminal audit did not pass for b{label}")
    case = cases[0]
    if f"b{label}_" not in str(case.get("run_id", "")):
        raise ValueError(f"Original strict audit label mismatch for b{label}")
    validate_terminal_case(case, label)
    return case


def build_provenance_case(
    base: dict[str, object],
    chain: dict | None,
    label: int,
    run_id: str,
    data_sha256: str,
    restart_sha256: str,
) -> dict[str, object]:
    """Return one gate-compatible promoted-bed provenance record."""
    record = dict(base)
    record.update(
        {
            "bed_label": label,
            "continuation_chain": chain,
            "promoted_run_id": run_id,
            "promoted_data_sha256": data_sha256,
            "promoted_restart_sha256": restart_sha256,
        }
    )
    return record


def validate_continuation(root: Path, label: int) -> tuple[dict, dict]:
    """Validate one passing continuation and its predecessor chain."""
    provenance_path = root / "continuation_provenance.json"
    audit_path = root / "analysis_results/bed_reequilibration_audit.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if int(provenance.get("bed_label", -1)) != label:
        raise ValueError(f"Continuation label mismatch for b{label}")
    predecessor_audit = Path(provenance["predecessor_terminal_audit"]).resolve()
    source = Path(provenance["source_data"]).resolve()
    input_path = Path(provenance["continuation_input"]).resolve()
    if sha256(predecessor_audit) != provenance["predecessor_terminal_audit_sha256"]:
        raise ValueError(f"Predecessor audit digest mismatch for b{label}")
    predecessor = json.loads(predecessor_audit.read_text(encoding="utf-8"))
    if sha256(source) != provenance["source_data_sha256"] or predecessor.get(
        "final_data_sha256"
    ) != provenance["source_data_sha256"]:
        raise ValueError(f"Continuation source digest mismatch for b{label}")
    if sha256(input_path) != provenance["continuation_input_sha256"]:
        raise ValueError(f"Continuation input digest mismatch for b{label}")
    text = input_path.read_text(encoding="utf-8")
    lid = float(provenance["preserved_physical_lid_m"])
    checks = {
        "youngs_90gpa": "90000000000" in text,
        "physical_restitution": len(re.findall(r"\b0\.43624\b", text)) >= 4,
        "friction_0p3": len(re.findall(r"\b0\.3\b", text)) >= 4,
        "time_step": bool(re.search(r"(?m)^timestep 1e-08$", text)),
        "target_steps": bool(re.search(r"(?m)^run 10000000$", text)),
        "preserved_lid": f"zplane {lid:.12g} limitForce on" in text,
        "limit_force": "pair_style gran model hertz tangential history limitForce on" in text,
        "no_high_dissipation_restitution": "0.06" not in text,
        "no_parameter_changes": provenance.get("parameter_changes") == [],
        "no_threshold_changes": provenance.get("acceptance_threshold_changes") == [],
    }
    if not all(checks.values()):
        raise ValueError(f"Continuation input audit failed for b{label}: {checks}")
    cases = audit.get("cases", [])
    if not (
        audit.get("all_requested_beds_passed") is True
        and len(cases) == 1
        and cases[0].get("passed") is True
    ):
        raise ValueError(f"Continuation terminal audit did not pass for b{label}")
    case = cases[0]
    validate_terminal_case(case, label)
    chain = {
        "predecessor_terminal_audit_path": str(predecessor_audit),
        "predecessor_terminal_audit_sha256": sha256(predecessor_audit),
        "predecessor_passed": bool(predecessor.get("passed")),
        "predecessor_failed_checks": provenance["predecessor_failed_checks"],
        "continuation_provenance_path": str(provenance_path.resolve()),
        "continuation_provenance_sha256": sha256(provenance_path),
        "continuation_terminal_audit_path": str(audit_path.resolve()),
        "continuation_terminal_audit_sha256": sha256(audit_path),
        "continuation_input_checks": checks,
    }
    return case, chain


def promote(
    original_root: Path,
    original_accepted_audit: Path,
    continuation_roots: dict[int, Path],
    canonical_root: Path,
    archive_parent: Path,
) -> dict:
    """Promote b501 original and passing b401/b601 continuations."""
    if set(continuation_roots) != {401, 601}:
        raise ValueError("Mixed promotion requires b401 and b601 continuations")
    base_preparation = validate_preparation_chain(original_root)
    original_audit_path = original_root / "analysis_results/bed_reequilibration_audit.json"
    strict_original = load_strict_original_case(original_accepted_audit, 501)
    selected = {501: strict_original}
    chains: dict[int, dict | None] = {501: None}
    for label, root in continuation_roots.items():
        selected[label], chains[label] = validate_continuation(root, label)

    archive_parent.mkdir(parents=True, exist_ok=True)
    archived = None
    if canonical_root.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        archived = archive_parent / f"superseded_canonical_beds_{stamp}"
        shutil.move(str(canonical_root), str(archived))
    canonical_root.mkdir(parents=True)
    promoted_cases = []
    provenance_cases = []
    for label in LABELS:
        case = dict(selected[label])
        source_data = Path(case["final_data_path"])
        source_restart = Path(case["final_restart_path"])
        run_id = f"paper1_bed_b{label}_reequilibrated_stage2_90gpa"
        target = canonical_root / run_id
        target.mkdir()
        data = target / f"{run_id}.data"
        restart = target / f"{run_id}.restart"
        shutil.copy2(source_data, data)
        shutil.copy2(source_restart, restart)
        if sha256(data) != case["final_data_sha256"] or sha256(restart) != case[
            "final_restart_sha256"
        ]:
            raise ValueError(f"Promoted artifact mismatch for b{label}")
        case.update(
            {
                "run_id": run_id,
                "final_data_path": str(data.resolve()),
                "final_restart_path": str(restart.resolve()),
                "promoted_from_run_id": selected[label]["run_id"],
            }
        )
        promoted_cases.append(case)
        provenance_cases.append(
            build_provenance_case(
                base_preparation[label],
                chains[label],
                label,
                run_id,
                case["final_data_sha256"],
                case["final_restart_sha256"],
            )
        )
    audit = {
        "case_count": 3,
        "passed_count": 3,
        "all_three_beds_passed": True,
        "promotion_type": "mixed_original_and_hash_traced_physical_continuations",
        "archived_canonical_root": None if archived is None else str(archived.resolve()),
        "cases": promoted_cases,
    }
    out = canonical_root / "analysis_results"
    out.mkdir()
    provenance = {
        "preparation_chain_passed": True,
        "promotion_type": "mixed_original_and_hash_traced_physical_continuations",
        "case_count": 3,
        "original_terminal_audit_path": str(original_audit_path.resolve()),
        "original_terminal_audit_sha256": sha256(original_audit_path),
        "original_strict_terminal_audit_path": str(original_accepted_audit.resolve()),
        "original_strict_terminal_audit_sha256": sha256(original_accepted_audit),
        "cases": provenance_cases,
    }
    provenance_path = out / "bed_preparation_provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    audit["bed_preparation_provenance_path"] = str(provenance_path.resolve())
    audit["bed_preparation_provenance_sha256"] = sha256(provenance_path)
    (out / "bed_reequilibration_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    return audit


def parse_args() -> argparse.Namespace:
    """Parse original, continuation and canonical roots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", required=True)
    parser.add_argument("--original-accepted-audit", required=True)
    parser.add_argument("--continuation", action="append", required=True)
    parser.add_argument("--canonical-root", required=True)
    parser.add_argument("--archive-parent", required=True)
    return parser.parse_args()


def main() -> int:
    """Run strict mixed-stage promotion."""
    args = parse_args()
    result = promote(
        Path(args.original_root).resolve(),
        Path(args.original_accepted_audit).resolve(),
        dict(parse_mapping(value) for value in args.continuation),
        Path(args.canonical_root).resolve(),
        Path(args.archive_parent).resolve(),
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
