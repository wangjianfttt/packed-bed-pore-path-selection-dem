#!/usr/bin/env python3
"""Map the submission gate to every rejection comment and report closure."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    """Parse reviewer requirements, gate result, and report outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requirements", required=True)
    parser.add_argument("--gate", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    return parser.parse_args()


def build_closure(requirements: dict[str, object], gate: dict[str, object]) -> dict[str, object]:
    """Return issue-level closure from named machine checks."""
    observed = {str(item["name"]): item for item in gate.get("checks", [])}
    issues = []
    unknown_required_checks: set[str] = set()
    for requirement in requirements.get("issues", []):
        required = [str(name) for name in requirement.get("required_checks", [])]
        passed = [name for name in required if name in observed and observed[name].get("passed") is True]
        failed = [name for name in required if name in observed and observed[name].get("passed") is not True]
        pending = [name for name in required if name not in observed]
        unknown_required_checks.update(pending)
        issues.append(
            {
                "id": str(requirement["id"]),
                "concern": str(requirement["concern"]),
                "closed": len(passed) == len(required),
                "required_checks": required,
                "passed_checks": passed,
                "failed_checks": failed,
                "pending_checks": pending,
            }
        )
    return {
        "all_reviewer_issues_closed": bool(issues) and all(item["closed"] for item in issues),
        "requirements_covered_by_gate": not unknown_required_checks,
        "unknown_required_checks": sorted(unknown_required_checks),
        "issues_closed": sum(bool(item["closed"]) for item in issues),
        "issues_total": len(issues),
        "submission_gate_passed": gate.get("submission_gate_passed") is True,
        "issues": issues,
    }


def source_metadata(path: Path) -> dict[str, str]:
    """Return immutable provenance for the submission-gate snapshot."""
    resolved = path.resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }


def render_markdown(result: dict[str, object]) -> str:
    """Render a concise reviewer-closure audit table."""
    lines = [
        "# Reviewer Closure Audit",
        "",
        f"Closed issues: **{result['issues_closed']}/{result['issues_total']}**  ",
        f"All reviewer issues closed: **{str(result['all_reviewer_issues_closed']).lower()}**  ",
        f"Requirements covered by gate: **{str(result['requirements_covered_by_gate']).lower()}**  ",
        f"Submission gate passed: **{str(result['submission_gate_passed']).lower()}**",
    ]
    source = result.get("source_gate")
    if source:
        lines.extend(
            [
                "",
                f"Source submission-gate snapshot: `{source['path']}`  ",
                f"Snapshot modified (UTC): `{source['modified_utc']}`  ",
                f"Snapshot SHA-256: `{source['sha256']}`",
            ]
        )
    lines.extend(
        [
            "",
            "| Issue | Closed | Concern | Remaining checks |",
            "| --- | --- | --- | --- |",
        ]
    )
    for issue in result["issues"]:
        remaining = issue["failed_checks"] + issue["pending_checks"]
        lines.append(
            f"| {issue['id']} | {'yes' if issue['closed'] else 'no'} | "
            f"{issue['concern']} | {', '.join(remaining) if remaining else 'none'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    """Write machine-readable and human-readable reviewer closure reports."""
    args = parse_args()
    requirements = yaml.safe_load(Path(args.requirements).read_text(encoding="utf-8"))
    gate_path = Path(args.gate)
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    result = build_closure(requirements, gate)
    result["source_gate"] = source_metadata(gate_path)
    out_json = Path(args.out_json).resolve()
    out_md = Path(args.out_md).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    out_md.write_text(render_markdown(result), encoding="utf-8")
    print(f"Reviewer closure: {result['issues_closed']}/{result['issues_total']}")
    return 0 if (
        result["requirements_covered_by_gate"]
        and result["all_reviewer_issues_closed"]
        and result["submission_gate_passed"]
    ) else 2


if __name__ == "__main__":
    raise SystemExit(main())
