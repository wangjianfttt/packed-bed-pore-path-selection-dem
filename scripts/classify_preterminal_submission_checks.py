#!/usr/bin/env python3
"""Separate expected terminal dependencies from unexpected submission failures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


GROUPS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "principal_transport",
        (
            "open_",
            "evidence_open_outlet",
            "evidence_mechanistic_model_comparison",
        ),
        (),
    ),
    (
        "high_loading_ct",
        (
            "clogging_",
            "ct_resolution_",
            "high_loading_",
            "breakthrough_clogging_",
            "loading_branch_geometry_",
        ),
        (),
    ),
    (
        "pairwise_model_form",
        ("pairwise_",),
        ("manuscript_uses_pairwise_model_form_interactions",),
    ),
    (
        "formal_terminal_integrity",
        ("frozen_bed_", "all_35_", "numerical_integrity_"),
        (),
    ),
    (
        "final_manuscript_artifacts",
        (
            "manuscript_uses_audited_macro",
            "manuscript_reporting_",
            "publication_figure_",
            "audited_manuscript_",
            "terminal_raw_data_",
            "scientific_evidence_coverage_",
        ),
        (),
    ),
)
UPSTREAM_CHECKS = {
    "principal_transport": "open_results_exist",
    "high_loading_ct": "clogging_results_exist",
    "pairwise_model_form": "pairwise_model_form_interactions_complete",
    "formal_terminal_integrity": "all_35_formal_case_gates_passed",
}
EXPECTED_AUTHOR_CONFIRMATION_CHECKS = {
    "credit_roles_use_standard_taxonomy",
}


def classify(name: str) -> str | None:
    """Return the declared terminal dependency group for one check name."""
    for group, prefixes, exact_names in GROUPS:
        if name in exact_names or name.startswith(prefixes):
            return group
    return None


def classify_gate(gate: dict[str, object]) -> dict[str, object]:
    """Classify every failed check and expose unexpected local blockers."""
    checks = gate.get("checks")
    if not isinstance(checks, list):
        raise ValueError("Submission report lacks a checks list")
    named_checks = {
        str(check["name"]): check
        for check in checks
        if isinstance(check, dict) and "name" in check
    }
    terminal_dependency_active = {
        group: (
            upstream in named_checks
            and named_checks[upstream].get("passed") is False
        )
        for group, upstream in UPSTREAM_CHECKS.items()
    }
    terminal_dependency_active["final_manuscript_artifacts"] = any(
        terminal_dependency_active.values()
    )

    grouped: dict[str, list[str]] = {group: [] for group, _, _ in GROUPS}
    expected_author_confirmation: list[str] = []
    unexpected: list[str] = []
    passed = 0
    for check in checks:
        if not isinstance(check, dict) or "name" not in check:
            raise ValueError("Submission report contains a malformed check")
        if check.get("passed") is True:
            passed += 1
            continue
        name = str(check["name"])
        if name in EXPECTED_AUTHOR_CONFIRMATION_CHECKS:
            expected_author_confirmation.append(name)
            continue
        group = classify(name)
        if group is None or not terminal_dependency_active.get(group, False):
            unexpected.append(name)
        else:
            grouped[group].append(name)
    failed = (
        sum(len(values) for values in grouped.values())
        + len(expected_author_confirmation)
        + len(unexpected)
    )
    reported_total = int(gate.get("checks_total", len(checks)))
    reported_passed = int(gate.get("checks_passed", passed))
    if reported_total != len(checks) or reported_passed != passed:
        raise ValueError("Submission summary counts do not match its checks")
    status = (
        "complete"
        if failed == 0 and gate.get("submission_gate_passed") is True
        else "unexpected_local_blockers"
        if unexpected
        else "expected_terminal_dependencies_only"
    )
    return {
        "status": status,
        "submission_gate_passed": gate.get("submission_gate_passed") is True,
        "checks_passed": passed,
        "checks_total": len(checks),
        "failed_check_count": failed,
        "groups": {
            group: {
                "count": len(names),
                "checks": names,
            }
            for group, names in grouped.items()
        },
        "terminal_dependency_active": terminal_dependency_active,
        "expected_author_confirmation_checks": expected_author_confirmation,
        "unexpected_failed_checks": unexpected,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    """Write the classification and fail only for unexpected blockers."""
    args = parse_args()
    gate = json.loads(args.gate.read_text(encoding="utf-8"))
    result = classify_gate(gate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    return 2 if result["unexpected_failed_checks"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
