#!/usr/bin/env python3
"""Build a clearly non-scientific terminal-layout TeX preview.

This utility exercises the final compact manuscript topology before the real
P4/K5 endpoint exists.  It never writes into the submission source tree and
must only receive synthetic components produced by the test fixture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from assemble_audited_manuscript import inline_local_inputs, replace_between


INPUTS = {
    "abstract": "main_terminal_transport_abstract.tex",
    "results": "main_results_completed_evidence.tex",
    "conclusions": "main_terminal_transport_conclusions.tex",
}


def sha256(path: Path) -> str:
    """Return a file digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def component(path: Path) -> str:
    """Read and inline one synthetic component and reject open placeholders."""
    text = path.read_text(encoding="utf-8").strip()
    if not text or "@@" in text:
        raise ValueError(f"Synthetic layout component is incomplete: {path}")
    return inline_local_inputs(text, path.parent, stack=(path.resolve(),))


def build(
    manuscript: Path,
    abstract: Path,
    results: Path,
    conclusions: Path,
    figure_dir: Path,
    out: Path,
    record: Path,
) -> dict[str, object]:
    """Assemble a self-contained, visibly labelled layout-only TeX source."""
    source = manuscript.read_text(encoding="utf-8")
    abstract_text = component(abstract)
    results_text = component(results)
    conclusions_text = component(conclusions)

    source = replace_between(
        source,
        r"\begin{abstract}",
        r"\end{abstract}",
        r"\begin{abstract}" + "\n" + abstract_text,
    )
    source = replace_between(
        source,
        r"\section{Results and discussion}",
        r"\section{Conclusion}",
        results_text,
    )
    source = replace_between(
        source,
        r"\section{Conclusion}",
        r"\section*{Data availability}",
        conclusions_text,
    )
    source = inline_local_inputs(source, manuscript.parent, stack=(manuscript.resolve(),))

    figure_names = sorted(
        set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{\.\./figures/([^}]+)\}", source))
    )
    missing_figures = [name for name in figure_names if not (figure_dir / name).is_file()]
    if missing_figures:
        raise ValueError(f"Synthetic layout preview lacks figures: {missing_figures}")
    source = source.replace("../figures/", figure_dir.resolve().as_posix() + "/")

    referenced = set(re.findall(r"\\(Rescue[A-Za-z0-9]+)", source))
    defined = set(
        re.findall(
            r"\\(?:newcommand|renewcommand|providecommand)\s*\{\\(Rescue[A-Za-z0-9]+)\}",
            source,
        )
    )
    definitions = "\n".join(
        rf"\providecommand{{\{name}}}{{999.999}}" for name in sorted(referenced - defined)
    )
    marker = r"\begin{document}"
    source = source.replace(
        marker,
        "% SYNTHETIC TERMINAL LAYOUT PREFLIGHT -- NOT SCIENTIFIC EVIDENCE\n"
        + definitions
        + "\n\\typeout{SYNTHETIC TERMINAL LAYOUT PREFLIGHT -- NOT SCIENTIFIC EVIDENCE}\n"
        + marker,
        1,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(source, encoding="utf-8")
    bibliography = manuscript.parent / "paper1_references.bib"
    if not bibliography.is_file():
        raise ValueError("Working bibliography is missing")
    shutil.copy2(bibliography, out.parent / bibliography.name)

    result: dict[str, object] = {
        "schema_version": 1,
        "status": "complete_synthetic_terminal_layout_source",
        "scientific_evidence_allowed": False,
        "manuscript": {"path": str(manuscript), "sha256": sha256(manuscript)},
        "components": {
            label: {"path": str(path), "sha256": sha256(path)}
            for label, path in (
                ("abstract", abstract),
                ("results", results),
                ("conclusions", conclusions),
            )
        },
        "figure_count": len(figure_names),
        "figures": figure_names,
        "figure_files": {
            name: {
                "path": str((figure_dir / name).resolve()),
                "sha256": sha256(figure_dir / name),
                "size_bytes": (figure_dir / name).stat().st_size,
            }
            for name in figure_names
        },
        "bibliography": {
            "path": str(bibliography.resolve()),
            "sha256": sha256(bibliography),
        },
        "synthetic_macro_count": len(referenced - defined),
        "output": {"path": str(out), "sha256": sha256(out)},
    }
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    """Parse command-line paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manuscript", "abstract", "results", "conclusions", "figure_dir", "out", "record"):
        parser.add_argument("--" + name.replace("_", "-"), required=True)
    return parser.parse_args()


def main() -> int:
    """Build the synthetic layout source and print its compact status."""
    args = parse_args()
    result = build(
        Path(args.manuscript).resolve(),
        Path(args.abstract).resolve(),
        Path(args.results).resolve(),
        Path(args.conclusions).resolve(),
        Path(args.figure_dir).resolve(),
        Path(args.out).resolve(),
        Path(args.record).resolve(),
    )
    print(
        "SYNTHETIC_TERMINAL_LAYOUT "
        f"figures={result['figure_count']} macros={result['synthetic_macro_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
