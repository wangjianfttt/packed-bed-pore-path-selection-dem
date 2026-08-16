#!/usr/bin/env python3
"""Select fully completed transport cases for non-claiming preflight analysis."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def select_completed_rows(
    manifest_rows: list[dict[str, str]], health: dict[str, object]
) -> list[dict[str, str]]:
    """Return manifest rows whose health state is explicitly ``complete``."""
    states = {
        str(row["run_id"]): str(row.get("case_state", ""))
        for row in health.get("cases", [])
    }
    manifest_ids = [str(row.get("run_id", "")) for row in manifest_rows]
    if not all(manifest_ids):
        raise ValueError("Every manifest row must contain a non-empty run_id")
    if len(manifest_ids) != len(set(manifest_ids)):
        raise ValueError("Manifest run_id values must be unique")
    unknown = sorted(set(states) - set(manifest_ids))
    if unknown:
        raise ValueError(f"Health snapshot contains unknown run_id values: {unknown}")
    return [row for row in manifest_rows if states.get(str(row["run_id"])) == "complete"]


def health_from_progress_rows(
    progress_rows: list[dict[str, str]],
) -> dict[str, object]:
    """Translate matrix-progress rows to the health schema used by selection."""
    cases = []
    for row in progress_rows:
        run_id = str(row.get("run_id", ""))
        state = str(row.get("state", ""))
        if not run_id or not state:
            raise ValueError("Every progress row must contain run_id and state")
        cases.append(
            {
                "run_id": run_id,
                "case_state": "complete" if state == "completed" else state,
            }
        )
    return {"cases": cases}


def select_matching_audit_rows(
    audit_rows: list[dict[str, str]], selected_ids: set[str]
) -> list[dict[str, str]]:
    """Return one input-audit row for every selected run ID."""
    ids = [str(row.get("run_id", "")) for row in audit_rows]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("Input-audit run_id values must be non-empty and unique")
    rows = [row for row in audit_rows if str(row["run_id"]) in selected_ids]
    if {str(row["run_id"]) for row in rows} != selected_ids:
        raise ValueError("Input audit does not cover every selected run_id")
    return rows


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read one CSV while preserving its declared column order."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames
    if not fieldnames:
        raise ValueError(f"CSV has no header: {path}")
    return rows, list(fieldnames)


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    """Atomically write selected rows with the original CSV schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    """Parse manifest, health snapshot and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--health")
    source.add_argument("--progress")
    parser.add_argument("--out", required=True)
    parser.add_argument("--input-audit")
    parser.add_argument("--audit-out")
    parser.add_argument("--require-at-least", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    """Write a schema-preserving manifest containing completed cases only."""
    args = parse_args()
    manifest = Path(args.manifest)
    out = Path(args.out)
    rows, fieldnames = read_csv(manifest)
    if args.health:
        health = json.loads(Path(args.health).read_text(encoding="utf-8"))
    else:
        progress_rows, _ = read_csv(Path(args.progress))
        health = health_from_progress_rows(progress_rows)
    selected = select_completed_rows(rows, health)
    if len(selected) < args.require_at_least:
        raise ValueError(
            f"Found {len(selected)} completed cases; at least "
            f"{args.require_at_least} required"
        )
    write_csv(out, selected, fieldnames)
    if bool(args.input_audit) != bool(args.audit_out):
        raise ValueError("--input-audit and --audit-out must be supplied together")
    if args.input_audit:
        audit_rows, audit_fields = read_csv(Path(args.input_audit))
        selected_ids = {str(row["run_id"]) for row in selected}
        selected_audit = select_matching_audit_rows(audit_rows, selected_ids)
        write_csv(Path(args.audit_out), selected_audit, audit_fields)
    print(json.dumps({"selected_case_count": len(selected), "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
