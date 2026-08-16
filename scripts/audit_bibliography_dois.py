#!/usr/bin/env python3
"""Audit manuscript citations and DOI metadata against Crossref."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import requests


ENTRY_RE = re.compile(r"@(article|book)\s*\{([^,]+),(.*?)(?=\n\})\n\}", re.DOTALL | re.IGNORECASE)
FIELD_START_RE = re.compile(r"([A-Za-z]+)\s*=\s*\{")
CITE_RE = re.compile(r"\\cite[a-zA-Z]*\{([^}]+)\}")
INPUT_RE = re.compile(r"\\input\s*\{([^{}]+)\}")


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one audit input file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_sha256(text: str) -> str:
    """Return the SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bib", required=True)
    parser.add_argument("--manuscript", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mailto", default="")
    parser.add_argument("--pause", type=float, default=0.05)
    return parser.parse_args()


def parse_braced_fields(body: str) -> dict[str, str]:
    """Parse BibTeX fields while respecting nested protection braces."""
    fields: dict[str, str] = {}
    position = 0
    while match := FIELD_START_RE.search(body, position):
        depth = 1
        cursor = match.end()
        start = cursor
        while cursor < len(body) and depth:
            if body[cursor] == "{" and (cursor == 0 or body[cursor - 1] != "\\"):
                depth += 1
            elif body[cursor] == "}" and (cursor == 0 or body[cursor - 1] != "\\"):
                depth -= 1
            cursor += 1
        if depth:
            raise ValueError(f"Unbalanced braces in BibTeX field {match.group(1)}")
        fields[match.group(1).lower()] = body[start : cursor - 1].strip()
        position = cursor
    return fields


def parse_bibtex(text: str) -> dict[str, dict[str, str]]:
    """Parse the controlled braced-field BibTeX used by this manuscript."""
    entries: dict[str, dict[str, str]] = {}
    for entry_type, key, body in ENTRY_RE.findall(text):
        fields = parse_braced_fields(body)
        fields["entry_type"] = entry_type.lower()
        entries[key.strip()] = fields
    return entries


def citation_keys(text: str) -> set[str]:
    """Return all citation keys used by LaTeX citation commands."""
    return {
        key.strip()
        for group in CITE_RE.findall(text)
        for key in group.split(",")
        if key.strip()
    }


def expanded_latex_text(path: Path, stack: tuple[Path, ...] = ()) -> str:
    """Return active LaTeX text with local ``\\input`` files expanded recursively."""
    source = path.resolve()
    if source in stack:
        chain = " -> ".join(str(item) for item in (*stack, source))
        raise ValueError(f"Cyclic LaTeX input: {chain}")
    if not source.is_file():
        raise FileNotFoundError(source)
    text = re.sub(
        r"\\iffalse.*?\\fi",
        "\n",
        source.read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )

    def replace(match: re.Match[str]) -> str:
        child = Path(match.group(1).strip())
        if child.suffix == "":
            child = child.with_suffix(".tex")
        if not child.is_absolute():
            child = source.parent / child
        return expanded_latex_text(child, (*stack, source))

    return INPUT_RE.sub(replace, text)


def normalize_title(value: str) -> str:
    """Normalize a title for robust metadata comparison."""
    value = re.sub(r"\\[A-Za-z]+", " ", value)
    value = value.replace("{", "").replace("}", "")
    value = value.translate(str.maketrans({"–": "-", "—": "-", "−": "-"}))
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def crossref_record(doi: str, mailto: str = "", timeout: float = 30.0) -> dict[str, object]:
    """Fetch one DOI record from the public Crossref works endpoint."""
    headers = {"User-Agent": f"paper1-reference-audit/1.0 ({mailto or 'no-email'})"}
    response = requests.get(
        f"https://api.crossref.org/works/{requests.utils.quote(doi, safe='')}",
        headers=headers,
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()["message"]


def audit_entry(key: str, entry: dict[str, str], mailto: str = "") -> dict[str, object]:
    """Compare one BibTeX entry with its Crossref DOI metadata."""
    doi = entry.get("doi", "")
    row: dict[str, object] = {
        "key": key,
        "doi": doi,
        "bib_title": entry.get("title", ""),
        "bib_year": entry.get("year", ""),
        "status": "no_doi",
    }
    if not doi:
        return row
    try:
        record = crossref_record(doi, mailto)
    except requests.RequestException as error:
        row.update(status="lookup_error", error=str(error))
        return row
    title = str((record.get("title") or [""])[0])
    published = record.get("published-print") or record.get("published-online") or {}
    date_parts = published.get("date-parts") or [[]]
    year = str(date_parts[0][0]) if date_parts and date_parts[0] else ""
    bib_normalized = normalize_title(entry.get("title", ""))
    crossref_normalized = normalize_title(title)
    similarity = SequenceMatcher(None, bib_normalized, crossref_normalized).ratio()
    prefix_match = bool(
        bib_normalized
        and crossref_normalized
        and (
            bib_normalized.startswith(crossref_normalized)
            or crossref_normalized.startswith(bib_normalized)
        )
        and min(len(bib_normalized), len(crossref_normalized))
        / max(len(bib_normalized), len(crossref_normalized))
        >= 0.65
    )
    row.update(
        status="match" if similarity >= 0.90 or prefix_match else "metadata_mismatch",
        crossref_title=title,
        crossref_container=str((record.get("container-title") or [""])[0]),
        crossref_year=year,
        title_similarity=similarity,
        title_prefix_match=prefix_match,
        year_matches=(not year or year == entry.get("year", "")),
        crossref_type=record.get("type", ""),
    )
    return row


def main() -> int:
    """Run citation coverage and DOI metadata audits."""
    args = parse_args()
    bib_path = Path(args.bib).resolve()
    manuscript_path = Path(args.manuscript).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = parse_bibtex(bib_path.read_text(encoding="utf-8"))
    expanded_manuscript = expanded_latex_text(manuscript_path)
    cited = citation_keys(expanded_manuscript)
    rows = []
    for key, entry in entries.items():
        row = audit_entry(key, entry, args.mailto)
        row["cited_in_manuscript"] = key in cited
        rows.append(row)
        time.sleep(max(args.pause, 0.0))
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "bibliography_doi_audit.csv", index=False)
    missing = sorted(cited - set(entries))
    uncited = sorted(set(entries) - cited)
    doi_rows = table[table["doi"].astype(str).str.len() > 0]
    summary = {
        "schema_version": 3,
        "manuscript_path": str(manuscript_path),
        "manuscript_sha256": file_sha256(manuscript_path),
        "expanded_manuscript_sha256": text_sha256(expanded_manuscript),
        "bibliography_path": str(bib_path),
        "bibliography_sha256": file_sha256(bib_path),
        "bib_entries": len(entries),
        "cited_keys": len(cited),
        "cited_keys_missing_from_bib": missing,
        "uncited_bib_entries": uncited,
        "doi_entries": len(doi_rows),
        "doi_matches": int((doi_rows["status"] == "match").sum()),
        "doi_metadata_mismatches": table.loc[
            table["status"] == "metadata_mismatch", "key"
        ].tolist(),
        "doi_lookup_errors": table.loc[table["status"] == "lookup_error", "key"].tolist(),
    }
    (out_dir / "bibliography_doi_audit.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if not missing and not summary["doi_metadata_mismatches"] and not summary["doi_lookup_errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
