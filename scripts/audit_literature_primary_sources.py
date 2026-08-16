#!/usr/bin/env python3
"""Verify archived primary sources and emit a claim-boundary audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one archived primary-source file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(config: dict[str, object], rescue_root: Path) -> dict[str, object]:
    """Validate DOI metadata, evidence fields, source files, and file digests."""
    rows: list[dict[str, object]] = []
    for record in config.get("records", []):
        pdf = rescue_root / str(record["pdf"])
        observed_hash = sha256(pdf) if pdf.is_file() else None
        evidence = record.get("evidence", [])
        passed = bool(
            str(record.get("doi", "")).startswith("10.")
            and str(record.get("source_url", "")).startswith("https://")
            and evidence
            and all(item.get("pages") and item.get("supports") for item in evidence)
            and record.get("does_not_support")
            and observed_hash == record.get("sha256")
        )
        rows.append(
            {
                "key": record.get("key"),
                "doi": record.get("doi"),
                "pdf": str(pdf),
                "expected_sha256": record.get("sha256"),
                "observed_sha256": observed_hash,
                "evidence_item_count": len(evidence),
                "passed": passed,
            }
        )
    forbidden = [str(item).lower() for item in config.get("forbidden_gap_phrases", [])]
    gap = str(config.get("allowed_gap_statement", ""))
    gap_lower = gap.lower()
    bounded_scope_marker = any(
        marker in gap_lower
        for marker in ("rarely", "studies reviewed", "reviewed for this manuscript")
    )
    all_passed = bool(rows and all(row["passed"] for row in rows))
    return {
        "schema_version": config.get("schema_version"),
        "source_count": len(rows),
        "all_primary_sources_passed": all_passed,
        "allowed_gap_statement": gap,
        "allowed_gap_statement_is_bounded": bool(
            bounded_scope_marker
            and not any(phrase in gap_lower for phrase in forbidden)
        ),
        "sources": rows,
    }


def parse_args() -> argparse.Namespace:
    """Parse configuration, rescue-root, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--rescue-root", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the audit JSON and fail when a source or claim boundary fails."""
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    result = audit(config, Path(args.rescue_root).resolve())
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if (
        result["all_primary_sources_passed"]
        and result["allowed_gap_statement_is_bounded"]
    ) else 2


if __name__ == "__main__":
    raise SystemExit(main())
