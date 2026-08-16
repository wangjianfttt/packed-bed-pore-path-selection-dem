#!/usr/bin/env python3
"""Check that every Paper 1 candidate figure has one final destination."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml


FIGURE_RE = re.compile(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}")
SUBSECTION_RE = re.compile(r"\\subsection\{([^{}]+)\}")
LABEL_RE = re.compile(r"\\label\{([^{}]+)\}")
REFERENCE_RE = re.compile(r"\\(?:ref|autoref|eqref)\{([^{}]+)\}")


def figure_names_from_tex(paths: list[Path]) -> set[str]:
    """Return figure basenames referenced by the supplied TeX sources."""
    names: set[str] = set()
    for path in paths:
        text = path.read_text(encoding="utf-8")
        names.update(Path(match).name for match in FIGURE_RE.findall(text))
    return names


def figure_occurrences(paths: list[Path]) -> list[str]:
    """Return every referenced figure basename without removing duplicates."""
    output: list[str] = []
    for path in paths:
        output.extend(
            Path(match).name
            for match in FIGURE_RE.findall(path.read_text(encoding="utf-8"))
        )
    return output


def duplicate_rendered_figures(paths: list[Path]) -> list[str]:
    """Return duplicate figure basenames, excluding one-path fallback pairs."""
    occurrences = figure_occurrences(paths)
    conditional: set[str] = set()
    for path in paths:
        text = path.read_text(encoding="utf-8")
        conditional.update(
            Path(value).name
            for value in re.findall(r"\\IfFileExists\{([^}]+)\}", text)
        )
    return sorted(
        {
            name
            for name in occurrences
            if occurrences.count(name) > 1
            and not (occurrences.count(name) == 2 and name in conditional)
        }
    )


def subsection_figures(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    """Return subsection order and figure order within each subsection."""
    text = path.read_text(encoding="utf-8")
    matches = list(SUBSECTION_RE.finditer(text))
    order: list[str] = []
    figures: dict[str, list[str]] = {}
    for index, match in enumerate(matches):
        name = match.group(1)
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end() : end]
        order.append(name)
        figures[name] = [Path(value).name for value in FIGURE_RE.findall(body)]
    return order, figures


def assigned_figures(groups: list[dict[str, object]]) -> list[str]:
    """Flatten figure names from configured manuscript section groups."""
    output: list[str] = []
    for group in groups:
        figures = group.get("figures", [])
        if not isinstance(figures, list):
            raise ValueError("Each section must contain a figure list")
        output.extend(str(value) for value in figures)
    return output


def label_reference_status(paths: list[Path]) -> dict[str, object]:
    """Check LaTeX labels and references across all supplied manuscript files."""
    labels: list[str] = []
    references: list[str] = []
    label_sources: dict[str, set[str]] = {}
    reference_sources: dict[str, set[str]] = {}
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for label in LABEL_RE.findall(text):
            labels.append(label)
            label_sources.setdefault(label, set()).add(str(path))
        for reference in REFERENCE_RE.findall(text):
            references.append(reference)
            reference_sources.setdefault(reference, set()).add(str(path))
    duplicate_labels = sorted(
        {label for label in labels if labels.count(label) > 1}
    )
    unresolved = sorted(set(references) - set(labels))
    cross_file = sorted(
        reference
        for reference in set(references).intersection(labels)
        if any(
            label_path != reference_path
            for label_path in label_sources[reference]
            for reference_path in reference_sources[reference]
        )
    )
    return {
        "label_count": len(labels),
        "reference_count": len(references),
        "duplicate_labels": duplicate_labels,
        "unresolved_references": unresolved,
        "cross_file_references": cross_file,
    }


def check_structure(config: dict[str, object], tex_paths: list[Path]) -> dict[str, object]:
    """Validate complete, nonduplicated main/SI allocation of current figures."""
    main_groups = config.get("main_text", [])
    main = assigned_figures(main_groups)
    supplementary = assigned_figures(config.get("supplementary", []))
    assigned = main + supplementary
    duplicates = sorted({name for name in assigned if assigned.count(name) > 1})
    duplicate_references = duplicate_rendered_figures(tex_paths)
    available = figure_names_from_tex(tex_paths)
    missing_assignment = sorted(available - set(assigned))
    unknown_assignment = sorted(set(assigned) - available)
    maximum = int(config["main_text_max_figure_count"])
    word_budget = sum(int(group["word_budget"]) for group in main_groups)
    word_target = config["main_results_word_target"]
    word_budget_in_range = int(word_target["minimum"]) <= word_budget <= int(
        word_target["maximum"]
    )
    expected_sections = [str(group.get("section", "")) for group in main_groups]
    external_figures: set[str] = set()
    observed_order: list[str] = []
    observed_by_section: dict[str, list[str]] = {}
    for path in tex_paths:
        path_order, path_figures = subsection_figures(path)
        matching = [name for name in path_order if name in expected_sections]
        if matching:
            observed_order.extend(matching)
            observed_by_section.update(
                {name: path_figures[name] for name in matching}
            )
        else:
            external_figures.update(figure_names_from_tex([path]))
    section_layout_checked = bool(observed_order)
    section_mismatches: dict[str, dict[str, list[str]]] = {}
    if section_layout_checked:
        for group in main_groups:
            name = str(group.get("section", ""))
            expected_figures = [
                str(value)
                for value in group.get("figures", [])
                if str(value) not in external_figures
            ]
            observed_figures = observed_by_section.get(name, [])
            if observed_figures != expected_figures:
                section_mismatches[name] = {
                    "expected": expected_figures,
                    "observed": observed_figures,
                }
    section_order_matches = (
        not section_layout_checked or observed_order == expected_sections
    )
    references = label_reference_status(tex_paths)
    passed = (
        not duplicates
        and not duplicate_references
        and not missing_assignment
        and not unknown_assignment
        and len(main) <= maximum
        and word_budget_in_range
        and section_order_matches
        and not section_mismatches
        and not references["duplicate_labels"]
        and not references["unresolved_references"]
    )
    return {
        "schema_version": 2,
        "passed": passed,
        "available_figure_count": len(available),
        "main_text_figure_count": len(main),
        "supplementary_figure_count": len(supplementary),
        "main_text_max_figure_count": maximum,
        "main_results_word_budget": word_budget,
        "main_results_word_budget_in_target_range": word_budget_in_range,
        "duplicate_assignments": duplicates,
        "duplicate_figure_references": duplicate_references,
        "unassigned_figures": missing_assignment,
        "assigned_but_unreferenced_figures": unknown_assignment,
        "section_layout_checked": section_layout_checked,
        "section_order_matches": section_order_matches,
        "observed_section_order": observed_order,
        "section_figure_mismatches": section_mismatches,
        **references,
    }


def parse_args() -> argparse.Namespace:
    """Parse configuration, TeX source and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--tex", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Run the structure check and write a machine-readable result."""
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    result = check_structure(config, [Path(value) for value in args.tex])
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["passed"]:
        raise SystemExit(
            "Manuscript figure allocation or LaTeX references are incomplete "
            "or inconsistent"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
