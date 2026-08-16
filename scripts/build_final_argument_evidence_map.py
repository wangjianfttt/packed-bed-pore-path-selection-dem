#!/usr/bin/env python3
"""Build the final Results claim--evidence--figure map from current evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


ANCHOR_REQUIRED_CLAIMS = {
    "@@INSERT_EQUAL_COUNT_STATIC_ACCESS_AND_REALIZED_OCCUPANCY_COMPARISON@@": {
        "K5"
    },
    "@@INSERT_FIVE_CASE_LOADING_BRANCH_SYNTHESIS@@": {"K5"},
    "@@INSERT_HIGH_LOADING_TOPOLOGY_RESOLUTION_INTERPRETATION@@": {"P4"},
    "@@INSERT_HIGH_LOADING_POSTFEED_VOLUME_BALANCE@@": {"P4"},
    "@@INSERT_HIGH_LOADING_TOPOLOGY_CONCLUSION@@": {"P4"},
    "@@INSERT_HIGH_LOADING_POSTFEED_MECHANISM_CONCLUSION@@": {"P4"},
    "@@INSERT_FIVE_CASE_LOADING_BRANCH_CONCLUSION@@": {"K5"},
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one local evidence file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def subsection_text(text: str, section: str) -> str:
    """Return one exact LaTeX subsection from the compact Results template."""
    marker = f"\\subsection{{{section}}}"
    start = text.find(marker)
    if start < 0:
        raise ValueError(f"compact Results template lacks subsection: {section}")
    end = text.find("\\subsection{", start + len(marker))
    return text[start:] if end < 0 else text[start:end]


def _source_records(
    root: Path, records: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """Deduplicate source records and verify every declared digest."""
    unique: dict[tuple[str, str], dict[str, str]] = {}
    for record in records:
        rel = str(record["path"])
        expected = str(record["sha256"])
        path = root / rel
        if not path.is_file():
            raise ValueError(f"missing evidence source: {rel}")
        actual = sha256(path)
        if actual != expected:
            raise ValueError(
                f"evidence digest mismatch: {rel}: {actual} != {expected}"
            )
        unique[(rel, expected)] = {"path": rel, "sha256": expected}
    return sorted(unique.values(), key=lambda item: (item["path"], item["sha256"]))


def build_argument_map(
    root: Path,
    argument_config: Path,
    manuscript_config: Path,
    scientific_coverage: Path,
    model_credibility: Path,
    manuscript_structure: Path,
) -> dict[str, Any]:
    """Bind six final Results arguments to current evidence and figure layout."""
    argument = load_json(argument_config)
    manuscript = yaml.safe_load(manuscript_config.read_text(encoding="utf-8"))
    science = load_json(scientific_coverage)
    credibility = load_json(model_credibility)
    structure = load_json(manuscript_structure)
    abstract_source = (root / str(argument.get("abstract_source", ""))).resolve()
    methods_source = (root / str(argument.get("methods_source", ""))).resolve()
    results_template = (root / str(argument.get("results_template", ""))).resolve()
    conclusions_template = (
        root / str(argument.get("conclusions_template", ""))
    ).resolve()
    response_source = (root / str(argument.get("response_source", ""))).resolve()
    manuscript_paths = (
        abstract_source,
        methods_source,
        results_template,
        conclusions_template,
        response_source,
    )
    if not all(path.is_file() for path in manuscript_paths):
        raise ValueError(
            "final argument map lacks an Abstract, Methods, Results, Conclusions "
            "or response source"
        )
    abstract_text = abstract_source.read_text(encoding="utf-8")
    methods_text = methods_source.read_text(encoding="utf-8")
    results_text = results_template.read_text(encoding="utf-8")
    conclusions_text = conclusions_template.read_text(encoding="utf-8")
    response_text = response_source.read_text(encoding="utf-8")

    declared_sections = argument.get("sections", [])
    manuscript_sections = manuscript.get("main_text", [])
    expected_names = [str(item["section"]) for item in manuscript_sections]
    declared_names = [str(item["section"]) for item in declared_sections]
    if len(declared_sections) != 6 or declared_names != expected_names:
        raise ValueError(
            "final argument sections do not exactly match the six manuscript sections"
        )
    if not structure.get("passed") or not structure.get("section_order_matches"):
        raise ValueError("manuscript structure has not passed")
    if structure.get("observed_section_order") != expected_names:
        raise ValueError("observed Results section order differs from the final route")
    if structure.get("section_figure_mismatches"):
        raise ValueError("figures are assigned to the wrong Results subsection")

    science_by_id = {str(item["claim_id"]): item for item in science["items"]}
    if set(science_by_id) != {
        "B1", "B2", "B3", "P1", "P2", "P3", "P4",
        "M1", "M2", "K1", "K2", "K3", "K4", "K5",
    }:
        raise ValueError("scientific coverage does not contain the exact 14 claims")
    credibility_by_id = {
        str(item["component_id"]): item for item in credibility["components"]
    }
    if set(credibility_by_id) != {f"C{index:02d}" for index in range(1, 16)}:
        raise ValueError("model credibility coverage does not contain C01--C15")

    claim_anchor_tokens = {
        str(claim_id): [str(token) for token in tokens]
        for claim_id, tokens in argument.get("claim_anchor_tokens", {}).items()
    }
    if set(claim_anchor_tokens) != set(science_by_id):
        raise ValueError(
            "claim-level manuscript anchors do not contain the exact 14 claims"
        )
    if any(not tokens for tokens in claim_anchor_tokens.values()):
        raise ValueError("every scientific claim requires a manuscript anchor")
    claim_figures = {
        str(claim_id): [str(figure) for figure in figures]
        for claim_id, figures in argument.get("claim_figures", {}).items()
    }
    if set(claim_figures) != set(science_by_id):
        raise ValueError("claim-level figures do not contain the exact 14 claims")
    if any(not figures for figures in claim_figures.values()):
        raise ValueError("every scientific claim requires at least one direct figure")
    manuscript_texts = {
        str(argument["abstract_source"]): abstract_text,
        str(argument["methods_source"]): methods_text,
        str(argument["results_template"]): results_text,
        str(argument["conclusions_template"]): conclusions_text,
        str(argument["response_source"]): response_text,
    }

    rows: list[dict[str, Any]] = []
    for order, (declared, layout) in enumerate(
        zip(declared_sections, manuscript_sections), start=1
    ):
        required_science = [str(value) for value in declared["scientific_claim_ids"]]
        required_components = [
            str(value) for value in declared["model_component_ids"]
        ]
        unknown_science = sorted(set(required_science) - set(science_by_id))
        unknown_components = sorted(
            set(required_components) - set(credibility_by_id)
        )
        if unknown_science or unknown_components:
            raise ValueError(
                f"unknown evidence IDs in {declared['section']}: "
                f"{unknown_science + unknown_components}"
            )
        abstract_tokens = [
            str(value) for value in declared.get("abstract_tokens", [])
        ]
        results_tokens = [str(value) for value in declared.get("results_tokens", [])]
        conclusion_tokens = [
            str(value) for value in declared.get("conclusion_tokens", [])
        ]
        methods_tokens = [str(value) for value in declared.get("methods_tokens", [])]
        response_tokens = [
            str(value) for value in declared.get("response_tokens", [])
        ]
        if not all(
            (
                abstract_tokens,
                methods_tokens,
                results_tokens,
                conclusion_tokens,
                response_tokens,
            )
        ):
            raise ValueError(
                f"manuscript anchors are missing for {declared['section']}"
            )
        declared_anchor_tokens = {
            *abstract_tokens,
            *methods_tokens,
            *results_tokens,
            *conclusion_tokens,
            *response_tokens,
        }
        missing_anchor_claims = sorted(
            {
                claim_id
                for token in declared_anchor_tokens
                for claim_id in ANCHOR_REQUIRED_CLAIMS.get(token, set())
                if claim_id not in required_science
            }
        )
        if missing_anchor_claims:
            raise ValueError(
                f"manuscript anchor evidence is incomplete for "
                f"{declared['section']}: missing scientific claims "
                f"{missing_anchor_claims}"
            )
        section_text = subsection_text(results_text, str(declared["section"]))
        missing_abstract_tokens = [
            token for token in abstract_tokens if token not in abstract_text
        ]
        missing_results_tokens = [
            token for token in results_tokens if token not in section_text
        ]
        missing_conclusion_tokens = [
            token for token in conclusion_tokens if token not in conclusions_text
        ]
        missing_methods_tokens = [
            token for token in methods_tokens if token not in methods_text
        ]
        missing_response_tokens = [
            token for token in response_tokens if token not in response_text
        ]
        if (
            missing_abstract_tokens
            or missing_methods_tokens
            or missing_results_tokens
            or missing_conclusion_tokens
            or missing_response_tokens
        ):
            raise ValueError(
                f"manuscript anchor missing for {declared['section']}: "
                f"{missing_abstract_tokens + missing_methods_tokens + missing_results_tokens + missing_conclusion_tokens + missing_response_tokens}"
            )

        pending = [
            claim_id
            for claim_id in required_science
            if science_by_id[claim_id]["state"] != "complete"
        ]
        source_input: list[dict[str, Any]] = []
        for claim_id in required_science:
            source_input.extend(science_by_id[claim_id].get("sources", []))
        for component_id in required_components:
            source_input.extend(
                credibility_by_id[component_id].get("sources", [])
            )
        sources = _source_records(root, source_input)
        figures = [str(value) for value in layout.get("figures", [])]

        rows.append(
            {
                "order": order,
                "section": str(declared["section"]),
                "scientific_question": str(layout["scientific_question"]),
                "core_claim": str(declared["core_claim"]),
                "word_budget": int(layout["word_budget"]),
                "figures": figures,
                "scientific_claim_ids": required_science,
                "model_component_ids": required_components,
                "pending_scientific_claim_ids": pending,
                "state": "complete" if not pending else "terminal_result_pending",
                "allowed_interpretation": str(declared["allowed_interpretation"]),
                "prohibited_interpretation": str(
                    declared["prohibited_interpretation"]
                ),
                "abstract_tokens": abstract_tokens,
                "methods_tokens": methods_tokens,
                "results_tokens": results_tokens,
                "conclusion_tokens": conclusion_tokens,
                "response_tokens": response_tokens,
                "manuscript_anchors_passed": True,
                "source_count": len(sources),
                "sources": sources,
            }
        )

    complete = sum(row["state"] == "complete" for row in rows)
    pending_ids = sorted(
        {
            claim_id
            for row in rows
            for claim_id in row["pending_scientific_claim_ids"]
        }
    )
    claim_bindings = []
    for claim_id in sorted(science_by_id):
        sections = [
            row["section"]
            for row in rows
            if claim_id in row["scientific_claim_ids"]
        ]
        if not sections:
            raise ValueError(
                f"scientific claim is absent from every Results section: {claim_id}"
            )
        section_figures = {
            figure
            for row in rows
            if claim_id in row["scientific_claim_ids"]
            for figure in row["figures"]
        }
        unknown_figures = sorted(set(claim_figures[claim_id]) - section_figures)
        if unknown_figures:
            raise ValueError(
                f"claim-level figure is absent from the claim's Results section: "
                f"{claim_id}: {unknown_figures}"
            )
        anchor_locations = {}
        for token in claim_anchor_tokens[claim_id]:
            locations = [
                path for path, text in manuscript_texts.items() if token in text
            ]
            if not locations:
                raise ValueError(
                    f"claim-level manuscript anchor missing for {claim_id}: {token}"
                )
            anchor_locations[token] = locations
        claim_sources = _source_records(
            root, science_by_id[claim_id].get("sources", [])
        )
        if not claim_sources:
            raise ValueError(
                f"scientific claim has no direct evidence source: {claim_id}"
            )
        claim_bindings.append(
            {
                "claim_id": claim_id,
                "state": str(science_by_id[claim_id]["state"]),
                "sections": sections,
                "anchor_tokens": claim_anchor_tokens[claim_id],
                "anchor_locations": anchor_locations,
                "figures": claim_figures[claim_id],
                "direct_figure_count": len(claim_figures[claim_id]),
                "claim_source_count": len(claim_sources),
                "claim_sources": claim_sources,
                "manuscript_bound": True,
            }
        )
    completed_claim_bindings = [
        binding for binding in claim_bindings if binding["state"] == "complete"
    ]
    return {
        "schema_version": 4,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": (
            "final_argument_evidence_complete"
            if complete == len(rows)
            else "final_argument_evidence_in_progress"
        ),
        "section_count": len(rows),
        "complete_section_count": complete,
        "pending_section_count": len(rows) - complete,
        "pending_scientific_claim_ids": pending_ids,
        "manuscript_structure_passed": True,
        "manuscript_anchors_passed": True,
        "claim_level_manuscript_anchors_passed": True,
        "all_source_digests_match": True,
        "completed_scientific_claim_count": len(completed_claim_bindings),
        "completed_scientific_claim_binding_count": sum(
            binding["manuscript_bound"] for binding in completed_claim_bindings
        ),
        "all_completed_scientific_claims_manuscript_bound": all(
            binding["manuscript_bound"] for binding in completed_claim_bindings
        ),
        "claim_bindings": claim_bindings,
        "manuscript_template_sources": [
            {
                "path": str(argument["abstract_source"]),
                "sha256": sha256(abstract_source),
            },
            {
                "path": str(argument["methods_source"]),
                "sha256": sha256(methods_source),
            },
            {
                "path": str(argument["results_template"]),
                "sha256": sha256(results_template),
            },
            {
                "path": str(argument["conclusions_template"]),
                "sha256": sha256(conclusions_template),
            },
            {
                "path": str(argument["response_source"]),
                "sha256": sha256(response_source),
            },
        ],
        "sections": rows,
    }


def write_csv(path: Path, result: dict[str, Any]) -> None:
    fields = [
        "order", "section", "state", "word_budget", "scientific_question",
        "core_claim", "scientific_claim_ids", "model_component_ids",
        "pending_scientific_claim_ids", "figures", "allowed_interpretation",
        "prohibited_interpretation", "source_count",
        "abstract_tokens", "methods_tokens", "results_tokens", "conclusion_tokens",
        "response_tokens", "manuscript_anchors_passed",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for section in result["sections"]:
            row = dict(section)
            for field in (
                "scientific_claim_ids", "model_component_ids",
                "pending_scientific_claim_ids", "figures",
                "abstract_tokens", "methods_tokens", "results_tokens", "conclusion_tokens",
                "response_tokens",
            ):
                row[field] = ";".join(row[field])
            writer.writerow({field: row[field] for field in fields})


def write_markdown(path: Path, result: dict[str, Any]) -> None:
    lines = [
        "# Final Results argument--evidence map",
        "",
        f"- Status: `{result['status']}`",
        f"- Complete sections: {result['complete_section_count']}/{result['section_count']}",
        "- Pending scientific claims: "
        + (
            ", ".join(result["pending_scientific_claim_ids"])
            if result["pending_scientific_claim_ids"]
            else "none"
        ),
        "- Manuscript structure: passed",
        "- Abstract, Methods, Results, Conclusions and reviewer-response anchors: passed",
        (
            "- Completed scientific claims individually bound to manuscript: "
            f"{result['completed_scientific_claim_binding_count']}/"
            f"{result['completed_scientific_claim_count']}"
        ),
        "- Evidence-file SHA-256 values: all matched",
        "",
        "## Claim-level manuscript bindings",
        "",
        "| Claim | State | Results section(s) | Figure(s) | Anchor(s) | Direct sources |",
        "|---|---|---|---:|---:|---:|",
    ]
    for binding in result["claim_bindings"]:
        lines.append(
            f"| {binding['claim_id']} | {binding['state']} | "
            f"{'; '.join(binding['sections'])} | "
            f"{binding['direct_figure_count']} | "
            f"{len(binding['anchor_tokens'])} | "
            f"{binding['claim_source_count']} |"
        )
    lines.append("")
    for section in result["sections"]:
        lines.extend(
            [
                f"## {section['order']}. {section['section']}",
                "",
                f"- State: `{section['state']}`",
                f"- Question: {section['scientific_question']}",
                f"- Core claim: {section['core_claim']}",
                "- Scientific evidence: "
                + ", ".join(section["scientific_claim_ids"]),
                "- Model components: " + ", ".join(section["model_component_ids"]),
                "- Pending: "
                + (
                    ", ".join(section["pending_scientific_claim_ids"])
                    if section["pending_scientific_claim_ids"]
                    else "none"
                ),
                "- Figures: " + ", ".join(section["figures"]),
                f"- Allowed interpretation: {section['allowed_interpretation']}",
                f"- Boundary: {section['prohibited_interpretation']}",
                f"- Abstract anchors: {len(section['abstract_tokens'])}",
                f"- Methods anchors: {len(section['methods_tokens'])}",
                f"- Results anchors: {len(section['results_tokens'])}",
                f"- Conclusions anchors: {len(section['conclusion_tokens'])}",
                f"- Response anchors: {len(section['response_tokens'])}",
                f"- Bound source files: {section['source_count']}",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--argument-config", type=Path, required=True)
    parser.add_argument("--manuscript-config", type=Path, required=True)
    parser.add_argument("--scientific-coverage", type=Path, required=True)
    parser.add_argument("--model-credibility", type=Path, required=True)
    parser.add_argument("--manuscript-structure", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()

    result = build_argument_map(
        args.root,
        args.argument_config,
        args.manuscript_config,
        args.scientific_coverage,
        args.model_credibility,
        args.manuscript_structure,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_csv(args.out_csv, result)
    write_markdown(args.out_md, result)
    print(
        "FINAL_ARGUMENT_EVIDENCE "
        f"status={result['status']} "
        f"complete={result['complete_section_count']}/{result['section_count']} "
        f"pending={','.join(result['pending_scientific_claim_ids']) or 'none'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
