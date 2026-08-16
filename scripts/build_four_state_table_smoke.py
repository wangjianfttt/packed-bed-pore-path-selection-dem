#!/usr/bin/env python3
"""Build an Elsevier two-column smoke document from the production table."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


LABEL = r"\label{tab:operational-four-state}"


def extract_table(source: str) -> str:
    """Extract the full table containing the operational four-state label."""
    label_index = source.find(LABEL)
    if label_index < 0:
        raise ValueError(f"Missing production table label: {LABEL}")
    start = source.rfind(r"\begin{table*}", 0, label_index)
    end_token = r"\end{table*}"
    end = source.find(end_token, label_index)
    if start < 0 or end < 0:
        raise ValueError("The operational table must use a complete table* environment.")
    table = source[start : end + len(end_token)]
    if table.count(LABEL) != 1:
        raise ValueError("The extracted operational table label is not unique.")
    return table


def build_document(table: str) -> str:
    """Wrap one production table in the Elsevier two-column document class."""
    return (
        r"\documentclass[final,5p,times,twocolumn]{elsarticle}"
        "\n"
        r"\usepackage{array}"
        "\n"
        r"\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}"
        "\n"
        r"\begin{document}"
        "\n"
        f"{table}\n"
        r"\end{document}"
        "\n"
    )


def sha256_text(text: str) -> str:
    """Return the SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    """Extract the production table and write a compilable smoke document."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--provenance")
    args = parser.parse_args()
    template = Path(args.template).resolve()
    out = Path(args.out).resolve()
    template_text = template.read_text(encoding="utf-8")
    table = extract_table(template_text)
    document = build_document(table)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(document, encoding="utf-8")
    if args.provenance:
        provenance = Path(args.provenance).resolve()
        provenance.parent.mkdir(parents=True, exist_ok=True)
        provenance.write_text(
            json.dumps(
                {
                    "template": str(template),
                    "template_sha256": sha256_text(template_text),
                    "extracted_table_sha256": sha256_text(table),
                    "smoke_tex": str(out),
                    "smoke_tex_sha256": sha256_text(document),
                    "production_label": LABEL,
                    "document_class": "elsarticle final 5p times twocolumn",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
