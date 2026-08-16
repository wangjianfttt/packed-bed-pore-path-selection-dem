#!/usr/bin/env python3
"""Rebind a completed DOI audit after citation-neutral manuscript edits."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

warnings.filterwarnings(
    "ignore",
    message="urllib3 v2 only supports OpenSSL 1.1.1+",
)

from audit_bibliography_dois import (
    citation_keys,
    expanded_latex_text,
    parse_bibtex,
    text_sha256,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", required=True)
    parser.add_argument("--bibliography", required=True)
    parser.add_argument("--audit-json", required=True)
    parser.add_argument("--audit-csv", required=True)
    return parser.parse_args()


def rebind(manuscript: Path, bibliography: Path, audit_json: Path, audit_csv: Path) -> dict:
    record = json.loads(audit_json.read_text(encoding="utf-8"))
    table = pd.read_csv(audit_csv)
    required_columns = {"key", "doi", "status", "cited_in_manuscript"}
    if not required_columns.issubset(table.columns):
        raise ValueError("reference audit table lacks required columns")
    if record.get("bibliography_sha256") != sha256(bibliography):
        raise ValueError("bibliography changed; rerun the DOI metadata audit")
    entries = parse_bibtex(bibliography.read_text(encoding="utf-8"))
    if set(table["key"].astype(str)) != set(entries):
        raise ValueError("reference audit rows no longer match the bibliography")
    if record.get("doi_metadata_mismatches") or record.get("doi_lookup_errors"):
        raise ValueError("prior DOI metadata audit was not complete")
    doi_rows = table[table["doi"].fillna("").astype(str).str.strip().ne("")]
    if not doi_rows["status"].eq("match").all():
        raise ValueError("prior DOI rows are not all matched")
    expanded = expanded_latex_text(manuscript)
    current_citations = citation_keys(expanded)
    audited_citations = set(
        table.loc[table["cited_in_manuscript"].astype(bool), "key"].astype(str)
    )
    if current_citations != audited_citations:
        raise ValueError("citation set changed; rerun the DOI metadata audit")
    record.update(
        {
            "manuscript_path": str(manuscript.resolve()),
            "manuscript_sha256": sha256(manuscript),
            "expanded_manuscript_sha256": text_sha256(expanded),
            "bibliography_path": str(bibliography.resolve()),
            "bibliography_sha256": sha256(bibliography),
            "bib_entries": len(entries),
            "cited_keys": len(current_citations),
            "cited_keys_missing_from_bib": sorted(current_citations - set(entries)),
            "uncited_bib_entries": sorted(set(entries) - current_citations),
            "provenance_rebound_at_utc": datetime.now(timezone.utc).isoformat(),
            "provenance_rebind_scope": (
                "citation-neutral manuscript edit; prior Crossref rows retained"
            ),
        }
    )
    if record["cited_keys_missing_from_bib"]:
        raise ValueError("current manuscript cites keys absent from the bibliography")
    temporary = audit_json.with_suffix(audit_json.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, audit_json)
    return record


def main() -> int:
    args = parse_args()
    record = rebind(
        Path(args.manuscript).resolve(),
        Path(args.bibliography).resolve(),
        Path(args.audit_json).resolve(),
        Path(args.audit_csv).resolve(),
    )
    print(
        "REFERENCE_AUDIT_PROVENANCE_REBOUND "
        f"cited_keys={record['cited_keys']} manuscript_sha256={record['manuscript_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
