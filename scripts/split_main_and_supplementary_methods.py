#!/usr/bin/env python3
"""Move detailed Methodology subsections to a supplementary TeX fragment."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


HEADING_RE = re.compile(r"\\(?:section|subsection)\{[^}]+\}")


def subsection_span(text: str, title: str) -> tuple[int, int]:
    """Return the unique span of one subsection through the next heading."""
    marker = rf"\subsection{{{title}}}"
    if text.count(marker) != 1:
        raise ValueError(f"Expected one subsection titled {title!r}")
    start = text.index(marker)
    next_heading = HEADING_RE.search(text, start + len(marker))
    end = next_heading.start() if next_heading else len(text)
    return start, end


def split_methods(
    source: str, replacements: dict[str, str]
) -> tuple[str, str]:
    """Replace detailed subsections and return compact main and SI fragment."""
    compact = source
    extracted: list[str] = []
    for title, replacement in replacements.items():
        expected = rf"\subsection{{{title}}}"
        if replacement.count(expected) != 1 or not replacement.lstrip().startswith(expected):
            raise ValueError(f"Replacement for {title!r} must start with its subsection")
        start, end = subsection_span(compact, title)
        original = compact[start:end].strip()
        extracted.append(original)
        compact = compact[:start] + replacement.strip() + "\n\n" + compact[end:]
    supplementary = (
        "% Detailed methods moved from the Paper 1 main manuscript.\n"
        "% This fragment preserves the complete settings and explanations.\n\n"
        + "\n\n".join(extracted)
        + "\n"
    )
    return compact, supplementary


def load_replacements(map_path: Path) -> dict[str, str]:
    """Load replacement TeX files relative to the map file when needed."""
    resolved_map = map_path.resolve()
    raw = json.loads(resolved_map.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Replacement map must be a nonempty JSON object")
    replacements: dict[str, str] = {}
    for title, value in raw.items():
        replacement_path = Path(value)
        if not replacement_path.is_absolute():
            replacement_path = resolved_map.parent / replacement_path
        if not replacement_path.is_file():
            raise FileNotFoundError(f"Missing replacement for {title!r}: {replacement_path}")
        replacements[str(title)] = replacement_path.read_text(encoding="utf-8")
    return replacements


def parse_args() -> argparse.Namespace:
    """Parse source, replacement map and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", required=True)
    parser.add_argument("--replacement-map", required=True)
    parser.add_argument("--out-main", required=True)
    parser.add_argument("--out-supplementary", required=True)
    return parser.parse_args()


def main() -> int:
    """Create compact main text and a lossless supplementary methods fragment."""
    args = parse_args()
    manuscript = Path(args.manuscript)
    replacements = load_replacements(Path(args.replacement_map))
    compact, supplementary = split_methods(
        manuscript.read_text(encoding="utf-8"), replacements
    )
    out_main = Path(args.out_main)
    out_supplementary = Path(args.out_supplementary)
    out_main.parent.mkdir(parents=True, exist_ok=True)
    out_supplementary.parent.mkdir(parents=True, exist_ok=True)
    out_main.write_text(compact, encoding="utf-8")
    out_supplementary.write_text(supplementary, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
