#!/usr/bin/env python3
"""Record a complete scientific manuscript while author metadata may remain."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_record(
    final_tex: Path,
    final_pdf: Path,
    science_path: Path,
    arguments_path: Path,
    structure_path: Path,
    closure_path: Path,
    gate_path: Path,
    classification_path: Path,
) -> dict[str, object]:
    required = [
        final_tex,
        final_pdf,
        science_path,
        arguments_path,
        structure_path,
        closure_path,
        gate_path,
        classification_path,
    ]
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(missing)
    science = json.loads(science_path.read_text(encoding="utf-8"))
    arguments = json.loads(arguments_path.read_text(encoding="utf-8"))
    structure = json.loads(structure_path.read_text(encoding="utf-8"))
    closure = json.loads(closure_path.read_text(encoding="utf-8"))
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    classification = json.loads(classification_path.read_text(encoding="utf-8"))
    failed = {
        str(item["name"])
        for item in gate.get("checks", [])
        if item.get("passed") is not True
    }
    allowed_author_pending = set(
        classification.get("expected_author_confirmation_checks", [])
    )
    claim_bindings = arguments.get("claim_bindings", [])
    exact_claim_ids = {
        "B1", "B2", "B3", "P1", "P2", "P3", "P4",
        "M1", "M2", "K1", "K2", "K3", "K4", "K5",
    }
    binding_ids = {str(item.get("claim_id")) for item in claim_bindings}
    conditions = {
        "all_scientific_items_complete": (
            int(science.get("complete_item_count", -1))
            == int(science.get("item_count", -2))
            and int(science.get("item_count", 0)) > 0
        ),
        "all_argument_sections_complete": (
            int(arguments.get("complete_section_count", -1))
            == int(arguments.get("section_count", -2))
            and int(arguments.get("section_count", 0)) > 0
        ),
        "all_scientific_claims_have_direct_figures": (
            binding_ids == exact_claim_ids
            and len(claim_bindings) == len(exact_claim_ids)
            and all(
                item.get("manuscript_bound") is True
                and int(item.get("claim_source_count", 0)) > 0
                and int(item.get("direct_figure_count", 0))
                == len(item.get("figures", []))
                and int(item.get("direct_figure_count", 0)) > 0
                for item in claim_bindings
            )
        ),
        "manuscript_structure_passed": structure.get("passed") is True,
        "all_reviewer_issues_closed": closure.get("all_reviewer_issues_closed") is True,
        "no_unexpected_failed_checks": (
            not classification.get("unexpected_failed_checks")
            and failed.issubset(allowed_author_pending)
        ),
    }
    if not all(conditions.values()):
        raise ValueError(
            f"Scientific manuscript is incomplete: {conditions}; failed={sorted(failed)}"
        )
    return {
        "schema_version": 1,
        "status": "complete_scientific_manuscript_author_metadata_may_remain",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "submission_package_released": False,
        "conditions": conditions,
        "remaining_author_confirmation_checks": sorted(failed),
        "artifacts": {str(path): digest(path) for path in required},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "final_tex",
        "final_pdf",
        "science",
        "arguments",
        "structure",
        "closure",
        "gate",
        "classification",
        "out",
    ):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    args = parser.parse_args()
    payload = build_record(
        args.final_tex,
        args.final_pdf,
        args.science,
        args.arguments,
        args.structure,
        args.closure,
        args.gate,
        args.classification,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
