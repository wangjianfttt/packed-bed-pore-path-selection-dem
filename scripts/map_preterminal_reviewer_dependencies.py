#!/usr/bin/env python3
"""Show exactly which terminal result chain closes each open reviewer issue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from classify_preterminal_submission_checks import classify, classify_gate


def build_mapping(closure: dict[str, object], gate: dict[str, object]) -> dict[str, object]:
    """Map every unresolved reviewer check to an active terminal dependency."""
    gate_checks = {
        str(item["name"]): item
        for item in gate.get("checks", [])
        if isinstance(item, dict) and "name" in item
    }
    classification = classify_gate(gate)
    active = classification["terminal_dependency_active"]
    issues: list[dict[str, object]] = []
    unexpected: list[dict[str, str]] = []

    for issue in closure.get("issues", []):
        if not isinstance(issue, dict) or issue.get("closed") is True:
            continue
        mappings: list[dict[str, object]] = []
        remaining = list(issue.get("failed_checks", [])) + list(
            issue.get("pending_checks", [])
        )
        for raw_name in remaining:
            name = str(raw_name)
            group = classify(name)
            observed_failed = (
                name in gate_checks and gate_checks[name].get("passed") is not True
            )
            expected = bool(
                observed_failed and group is not None and active.get(group, False)
            )
            mappings.append(
                {
                    "check": name,
                    "terminal_result_chain": group,
                    "observed_failed_in_submission_check": observed_failed,
                    "expected_terminal_dependency": expected,
                }
            )
            if not expected:
                unexpected.append(
                    {
                        "issue": str(issue.get("id", "")),
                        "check": name,
                        "reason": (
                            "missing_or_not_failed_in_submission_check"
                            if not observed_failed
                            else "no_active_terminal_result_chain"
                        ),
                    }
                )
        issues.append(
            {
                "id": str(issue.get("id", "")),
                "concern": str(issue.get("concern", "")),
                "remaining_check_count": len(mappings),
                "result_chains": sorted(
                    {str(item["terminal_result_chain"]) for item in mappings}
                ),
                "checks": mappings,
            }
        )

    return {
        "status": (
            "expected_terminal_dependencies_only"
            if issues and not unexpected
            else "all_reviewer_issues_closed"
            if not issues and closure.get("all_reviewer_issues_closed") is True
            else "unexpected_reviewer_dependency"
        ),
        "open_issue_count": len(issues),
        "open_issue_ids": [item["id"] for item in issues],
        "unexpected_dependency_count": len(unexpected),
        "unexpected_dependencies": unexpected,
        "issues": issues,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewer", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = build_mapping(
        json.loads(args.reviewer.read_text(encoding="utf-8")),
        json.loads(args.gate.read_text(encoding="utf-8")),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 2 if result["unexpected_dependencies"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
