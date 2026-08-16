#!/usr/bin/env python3
"""Check reader-facing section word counts in an assembled LaTeX manuscript."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_manuscript_language import expanded_latex_source, plain_text_from_latex


WORD_RE = re.compile(r"\b[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*\b")


def parse_args() -> argparse.Namespace:
    """Parse manuscript, target configuration and JSON output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def section_spans(text: str) -> dict[str, str]:
    """Extract the five reader-facing narrative sections from expanded LaTeX."""
    abstract = re.search(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, flags=re.DOTALL
    )
    headings = {}
    patterns = {
        "introduction": r"\\section\{Introduction\}",
        "methodology": r"\\section\{Methodology\}",
        "results_and_discussion": r"\\section\{Results and discussion\}",
        "conclusions": r"\\section\{Conclusions?\}",
    }
    for name, pattern in patterns.items():
        match = re.search(pattern, text)
        if match is None:
            raise ValueError(f"Missing manuscript section: {name}")
        headings[name] = match
    ordered = (
        "introduction",
        "methodology",
        "results_and_discussion",
        "conclusions",
    )
    positions = [headings[name].start() for name in ordered]
    if positions != sorted(positions):
        raise ValueError("Manuscript sections are not in the expected order")
    if abstract is None or abstract.start() > headings["introduction"].start():
        raise ValueError("Missing or misplaced abstract")
    next_after_conclusions = re.search(
        r"\\section\*?\{", text[headings["conclusions"].end() :]
    )
    conclusion_end = (
        headings["conclusions"].end() + next_after_conclusions.start()
        if next_after_conclusions is not None
        else text.find(r"\end{document}", headings["conclusions"].end())
    )
    if conclusion_end < 0:
        conclusion_end = len(text)
    return {
        "abstract": abstract.group(1),
        "introduction": text[
            headings["introduction"].end() : headings["methodology"].start()
        ],
        "methodology": text[
            headings["methodology"].end() : headings["results_and_discussion"].start()
        ],
        "results_and_discussion": text[
            headings["results_and_discussion"].end() : headings["conclusions"].start()
        ],
        "conclusions": text[headings["conclusions"].end() : conclusion_end],
    }


def reader_word_count(path: Path, latex: str) -> int:
    """Count words after removing non-reader-facing LaTeX controls."""
    plain = plain_text_from_latex(path, latex)
    return len(WORD_RE.findall(plain))


def results_subsection_spans(results_text: str) -> dict[str, str]:
    """Return uniquely named Results subsections in manuscript order."""
    matches = list(re.finditer(r"\\subsection\{([^{}]+)\}", results_text))
    if not matches:
        raise ValueError("Results and discussion contains no subsections")
    names = [match.group(1).strip() for match in matches]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate Results subsection names: {names}")
    return {
        name: results_text[
            match.end() : matches[index + 1].start()
            if index + 1 < len(matches)
            else len(results_text)
        ]
        for index, (name, match) in enumerate(zip(names, matches))
    }


def evaluate_counts(
    manuscript: Path,
    text: str,
    targets: dict[str, dict[str, int]],
    results_subsection_budgets: dict[str, int] | None = None,
    results_subsection_tolerance_fraction: float = 0.0,
) -> dict[str, object]:
    """Return section counts and pass/fail comparisons with declared targets."""
    spans = section_spans(text)
    counts = {
        name: reader_word_count(manuscript, section)
        for name, section in spans.items()
    }
    counts["narrative_total"] = sum(counts.values())
    checks = {}
    for name, target in targets.items():
        observed = counts[name]
        minimum = target.get("minimum")
        maximum = target.get("maximum")
        passed = (minimum is None or observed >= int(minimum)) and (
            maximum is None or observed <= int(maximum)
        )
        checks[name] = {
            "word_count": observed,
            "minimum": minimum,
            "maximum": maximum,
            "passed": passed,
        }
    subsection_checks: dict[str, dict[str, object]] = {}
    subsection_set_matches = True
    if results_subsection_budgets is not None:
        observed_spans = results_subsection_spans(spans["results_and_discussion"])
        expected_names = list(results_subsection_budgets)
        observed_names = list(observed_spans)
        subsection_set_matches = observed_names == expected_names
        for name in expected_names:
            budget = int(results_subsection_budgets[name])
            maximum = math.ceil(
                budget * (1.0 + results_subsection_tolerance_fraction)
            )
            observed = (
                reader_word_count(manuscript, observed_spans[name])
                if name in observed_spans
                else None
            )
            subsection_checks[name] = {
                "word_count": observed,
                "word_budget": budget,
                "maximum_with_tolerance": maximum,
                "passed": observed is not None and observed <= maximum,
            }
        for name in observed_names:
            if name not in results_subsection_budgets:
                subsection_checks[name] = {
                    "word_count": reader_word_count(manuscript, observed_spans[name]),
                    "word_budget": None,
                    "maximum_with_tolerance": None,
                    "passed": False,
                }
    subsection_passed = subsection_set_matches and all(
        item["passed"] for item in subsection_checks.values()
    )
    return {
        "schema_version": 1,
        "manuscript": str(manuscript.resolve()),
        "manuscript_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "counting_scope": (
            "reader-facing abstract and main-section prose after removal of "
            "LaTeX controls, citations, cross-reference keys, tables and equations"
        ),
        "sections": checks,
        "results_subsection_order_matches_config": subsection_set_matches,
        "results_subsections": subsection_checks,
        "passed": (
            all(item["passed"] for item in checks.values())
            and (not subsection_checks or subsection_passed)
        ),
    }


def main() -> int:
    """Evaluate the assembled manuscript and write a JSON report."""
    args = parse_args()
    manuscript = Path(args.manuscript).resolve()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    targets = config["section_word_targets"]
    text = expanded_latex_source(manuscript)
    subsection_budgets = {
        str(item["section"]): int(item["word_budget"])
        for item in config.get("main_text", [])
    }
    tolerance = float(config.get("results_subsection_budget_tolerance_fraction", 0.0))
    if tolerance < 0:
        raise ValueError("Results subsection budget tolerance cannot be negative")
    result = evaluate_counts(
        manuscript,
        text,
        targets,
        results_subsection_budgets=subsection_budgets or None,
        results_subsection_tolerance_fraction=tolerance,
    )
    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
