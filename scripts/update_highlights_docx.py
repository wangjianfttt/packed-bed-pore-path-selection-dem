#!/usr/bin/env python3
"""Synchronize Powder Technology Word highlights with the rescue template."""

from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document


def parse_args() -> argparse.Namespace:
    """Parse template and Word files to update in place."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True)
    parser.add_argument("--docx", action="append", required=True)
    return parser.parse_args()


def update(path: Path, highlights: list[str]) -> None:
    """Replace the five existing highlight paragraphs without changing layout."""
    document = Document(path)
    body = [paragraph for paragraph in document.paragraphs if paragraph.text.strip()]
    if len(body) != 7 or body[0].text.strip() != "Highlights":
        raise ValueError(f"Unexpected Highlights document structure: {path}")
    if not body[1].text.strip().startswith("Journal: Powder Technology"):
        raise ValueError(f"Unexpected journal line in {path}")
    if len(highlights) != 5:
        raise ValueError("Elsevier Highlights template must contain five lines")
    for paragraph, replacement in zip(body[2:], highlights):
        paragraph.text = replacement
    document.save(path)


def main() -> int:
    """Update every requested Word copy from one authoritative text template."""
    args = parse_args()
    highlights = [
        line.strip()
        for line in Path(args.template).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for value in args.docx:
        update(Path(value).resolve(), highlights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
