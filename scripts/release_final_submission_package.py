#!/usr/bin/env python3
"""Atomically release final submission materials after all evidence gates pass."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from pypdf import PdfReader

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from release_final_highlights import (  # noqa: E402
    P4_ADMISSION_HIGHLIGHT,
    p4_mechanism_highlight,
)


HOLD = "INTERNAL EVIDENCE GATE - NOT FOR SUBMISSION"
TRUE_DECLARATIONS = (
    "authorship_source_conflict_resolved",
    "credit_roles_resolved",
    "corresponding_author_contact_resolved",
    "affiliation_postal_addresses_resolved",
    "funding_acknowledgements_resolved",
    "generative_ai_declaration_resolved",
    "research_process_ai_methods_disclosure_resolved",
    "competing_interests_document_confirmed",
    "submission_route_resolved",
    "original_work_confirmed",
    "all_authors_approved",
    "not_under_consideration_elsewhere",
)
STANDARD_CREDIT_ROLES = {
    "Conceptualization",
    "Data curation",
    "Formal analysis",
    "Funding acquisition",
    "Investigation",
    "Methodology",
    "Project administration",
    "Resources",
    "Software",
    "Supervision",
    "Validation",
    "Visualization",
    "Writing -- original draft",
    "Writing -- review and editing",
}
FIGURE_ENV_RE = re.compile(
    r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}",
    re.DOTALL,
)
INCLUDE_GRAPHICS_RE = re.compile(
    r"\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}"
)
P4_COVER_PLACEHOLDER = "{{P4_MECHANISM_COVER}}"
STAGEWISE_COVER_PLACEHOLDER = "{{STAGEWISE_SELECTION_COVER}}"
P4_CAPTION_PLACEHOLDER = "{{P4_MECHANISM_CAPTION}}"
P4_ADMISSION_COVER = (
    "terminal particle and exact-volume balances in the two high-loading cases "
    "distinguish continued upstream "
    "admission from fixed-inventory compaction rather than treating release as a "
    "clogging surrogate."
)
P4_NEUTRAL_COVER = (
    "terminal particle and exact-volume balances in the two high-loading cases "
    "resolve post-feed bed "
    "rearrangement without treating release as a clogging surrogate."
)
P4_ADMISSION_CAPTION = (
    "In the two terminal high-loading cases, saved-frame particle and exact-volume balances "
    "distinguish continued upstream admission from fixed-inventory compaction."
)
P4_NEUTRAL_CAPTION = (
    "In the two terminal high-loading cases, saved-frame particle and exact-volume balances "
    "resolve the direction of post-feed bed rearrangement."
)
K5_EQUAL_COUNT_CLASSIFICATIONS = {
    "same_direction_realized_stronger",
    "same_direction_realized_not_stronger",
    "opposite_directions",
    "one_or_both_unchanged",
}
K5_DIRECTION_SENTENCES = {
    "same_direction_realized_stronger": (
        "Finite-time equal-count size separation exceeded its static-access "
        "counterpart."
    ),
    "same_direction_realized_not_stronger": (
        "Finite-time equal-count size separation did not exceed its static-access "
        "counterpart."
    ),
    "opposite_directions": (
        "Finite-time and static-access equal-count size responses had opposite "
        "directions."
    ),
    "one_or_both_unchanged": (
        "The equal-count pair did not establish two directional responses."
    ),
}

STAGEWISE_COVER_MACROS = {
    "static_min": "RescueEqualVolumeIndependentHalfDpStaticSharePercentMin",
    "static_max": "RescueEqualVolumeIndependentHalfDpStaticSharePercentMax",
    "inlet_min": "RescueEqualVolumeIndependentHalfDpInletSharePercentMin",
    "inlet_max": "RescueEqualVolumeIndependentHalfDpInletSharePercentMax",
    "post_entry_min": "RescueEqualVolumeIndependentHalfDpPostEntrySharePercentMin",
    "post_entry_max": "RescueEqualVolumeIndependentHalfDpPostEntrySharePercentMax",
}


def p4_text_variant(p4_kinematics: Path, positive: str, neutral: str) -> str:
    """Select one release phrase from the same terminal evidence as Highlights."""

    highlight = p4_mechanism_highlight(p4_kinematics)
    return positive if highlight == P4_ADMISSION_HIGHLIGHT else neutral


def stagewise_cover_text(macros_path: Path) -> str:
    """Build the editor-facing stagewise result from the manuscript macros."""
    macros = parse_simple_macros(macros_path.read_text(encoding="utf-8"))
    values: dict[str, str] = {}
    for label, name in STAGEWISE_COVER_MACROS.items():
        if name not in macros:
            raise ValueError(f"Missing audited stagewise cover macro: {name}")
        value = macros[name].strip()
        if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", value):
            raise ValueError(f"Invalid audited percentage macro {name}: {value!r}")
        if not 0.0 <= float(value) <= 100.0:
            raise ValueError(f"Audited percentage macro outside 0--100: {name}={value}")
        values[label] = value
    for stage in ("static", "inlet", "post_entry"):
        if float(values[f"{stage}_min"]) > float(values[f"{stage}_max"]):
            raise ValueError(f"Audited stagewise percentage range is reversed: {stage}")
    return (
        "Across equal-volume pairs in three independently packed beds, static access "
        f"accounted for {values['static_min']}--{values['static_max']}% of logarithmic "
        "size discrimination at half a bed-particle diameter; "
        f"inlet utilization and post-entry penetration accounted for "
        f"{values['inlet_min']}--{values['inlet_max']}% and "
        f"{values['post_entry_min']}--{values['post_entry_max']}%, respectively."
    )


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_supplementary_pdf(path: Path, manuscript_title: str) -> dict[str, object]:
    """Require a readable Supplementary PDF tied to the active manuscript title."""
    if not path.is_file() or path.stat().st_size < 1000:
        raise ValueError("Declared supplementary PDF is missing or empty")
    try:
        reader = PdfReader(path, strict=False)
        page_count = len(reader.pages)
        metadata_title = str((reader.metadata or {}).get("/Title", ""))
    except Exception as exc:
        raise ValueError("Declared supplementary PDF is unreadable") from exc
    normalized_title = " ".join(metadata_title.split())
    expected_title = f"Supplementary information for ``{manuscript_title}''"
    if page_count < 1:
        raise ValueError("Declared supplementary PDF contains no pages")
    if normalized_title != expected_title:
        raise ValueError(
            "Supplementary PDF title does not match the active manuscript: "
            f"expected={expected_title!r}, observed={normalized_title!r}"
        )
    return {
        "path": f"supplementary/{path.name}",
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "page_count": page_count,
        "pdf_title": normalized_title,
        "manuscript_title_match": True,
    }


def validate_release(gate_path: Path, closure_path: Path) -> dict[str, str]:
    """Require passing scientific and reviewer-closure reports and bind hashes."""
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    closure = json.loads(closure_path.read_text(encoding="utf-8"))
    if gate.get("submission_gate_passed") is not True:
        raise ValueError("Submission gate has not passed")
    if closure.get("all_reviewer_issues_closed") is not True:
        raise ValueError("Reviewer closure is incomplete")
    return {"submission_gate_sha256": sha256(gate_path), "reviewer_closure_sha256": sha256(closure_path)}


def validate_manuscript_assembly(
    manuscript_path: Path,
    provenance_path: Path,
    abstract_path: Path,
    expected_p4_kinematics_sha256: str,
    expected_k5_summary_sha256: str,
    expected_k5_classification: str,
) -> dict[str, str]:
    """Require the final TeX and reviewer response to use the same P4/K5 results."""
    if not manuscript_path.is_file() or not provenance_path.is_file():
        raise ValueError("Final manuscript assembly provenance is missing")
    record = json.loads(provenance_path.read_text(encoding="utf-8"))
    output = record.get("output", {})
    valid = bool(
        record.get("status") == "complete_audited_manuscript_assembly"
        and output.get("sha256") == sha256(manuscript_path)
        and record.get("p4_kinematics_sha256")
        == expected_p4_kinematics_sha256
        and record.get("k5_summary_sha256") == expected_k5_summary_sha256
        and record.get("k5_equal_count_classification")
        == expected_k5_classification
        and expected_k5_classification in K5_EQUAL_COUNT_CLASSIFICATIONS
        and record.get("inputs", {}).get("abstract_sha256")
        == sha256(abstract_path)
        and all(
            len(str(value)) == 64
            for value in record.get("inputs", {}).values()
        )
        and len(record.get("inputs", {})) == 7
    )
    if not valid:
        raise ValueError(
            "Final manuscript is not bound to the same P4/K5 terminal results"
        )
    return {
        "manuscript_assembly_provenance_sha256": sha256(provenance_path),
        "manuscript_p4_kinematics_sha256": expected_p4_kinematics_sha256,
        "manuscript_k5_summary_sha256": expected_k5_summary_sha256,
        "manuscript_k5_equal_count_classification": expected_k5_classification,
    }


def validate_k5_direction_prose(
    manuscript_source: str,
    abstract_plain: str,
    classification: str,
) -> dict[str, str]:
    """Require the measured K5 class in every terminal reader-facing summary."""

    expected = K5_DIRECTION_SENTENCES.get(classification)
    abstract_blocks = re.findall(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}",
        manuscript_source,
        flags=re.DOTALL,
    )
    conclusion_blocks = re.findall(
        r"\\section\{Conclusions\}(.*?)\\section\*\{Data availability\}",
        manuscript_source,
        flags=re.DOTALL,
    )
    normalize = lambda value: re.sub(r"\s+", " ", value).strip()
    valid = bool(
        expected
        and len(abstract_blocks) == 1
        and len(conclusion_blocks) == 1
        and expected in normalize(abstract_plain)
        and expected in normalize(abstract_blocks[0])
        and expected in normalize(conclusion_blocks[0])
    )
    if not valid:
        raise ValueError(
            "Final Abstract and Conclusions do not report the measured K5 direction"
        )
    return {
        "k5_direction_prose_classification": classification,
        "k5_direction_sentence_sha256": hashlib.sha256(
            expected.encode("utf-8")
        ).hexdigest(),
    }


def validate_reviewer_response(
    response_path: Path,
    provenance_path: Path,
    p4_kinematics_path: Path,
) -> dict[str, str]:
    """Require the evidence-bound final response and reject draft placeholders."""
    response = response_path.read_text(encoding="utf-8")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    recorded = provenance.get("output", {})
    pairwise = provenance.get("pairwise_interaction_evidence", {})
    response_sources = provenance.get("response_source_tokens", {})
    ct_response_sources = set(
        response_sources.get(
            "@@INSERT_COMPLETED_BREAKTHROUGH_VS_CT_AND_HYDRAULIC_RESULTS@@",
            [],
        )
    )
    required_terminal_ct_sources = {
        "@@INSERT_HIGH_LOADING_TOPOLOGY_RESOLUTION_INTERPRETATION@@",
        "@@INSERT_HIGH_LOADING_POSTFEED_VOLUME_BALANCE@@",
        "@@INSERT_FIVE_CASE_LOADING_BRANCH_SYNTHESIS@@",
        "@@INSERT_EQUAL_COUNT_STATIC_ACCESS_AND_REALIZED_OCCUPANCY_COMPARISON@@",
        "@@INSERT_NEAR_MATCHED_SOLID_LOADING_SIZE_COMPARISON@@",
    }
    temporal = provenance.get("high_loading_temporal_evidence", {})
    temporal_kinematics = temporal.get("kinematics", {})
    temporal_kinematics_path = Path(
        str(temporal_kinematics.get("path", ""))
    )
    geometry_interplay = provenance.get(
        "geometry_transport_interplay_evidence", {}
    )
    geometry_summary = geometry_interplay.get("summary", {})
    geometry_path = Path(str(geometry_summary.get("path", "")))
    geometry_hash = str(geometry_summary.get("sha256", ""))
    locations = provenance.get("manuscript_change_locations", {})
    r_validations = provenance.get("r_terminal_validation_evidence", {})
    expected_r = {
        "P4": ("complete_terminal_p4_r_validation", 11),
        "K5": ("complete_terminal_k5_r_validation", 10),
    }
    r_valid = isinstance(r_validations, dict) and set(r_validations) == set(expected_r)
    p4_record_valid = False
    if r_valid:
        for label, (status, minimum_count) in expected_r.items():
            item = r_validations.get(label, {})
            path = Path(str(item.get("path", ""))) if isinstance(item, dict) else Path("")
            r_valid = bool(
                isinstance(item, dict)
                and path.is_file()
                and item.get("status") == status
                and int(item.get("check_count", 0)) >= minimum_count
                and item.get("sha256") == sha256(path)
            )
            if not r_valid:
                break
        if r_valid:
            try:
                p4_path = Path(str(r_validations["P4"]["path"]))
                p4_payload = json.loads(p4_path.read_text(encoding="utf-8"))
                p4_checks = p4_payload.get("checks", {})
                p4_record_valid = bool(
                    p4_payload.get("backend") == "R_only"
                    and p4_payload.get("terminal_mode") is True
                    and p4_payload.get("status")
                    == "complete_terminal_p4_r_validation"
                    and int(p4_payload.get("check_count", 0)) >= 11
                    and p4_payload.get("all_checks_passed") is True
                    and isinstance(p4_checks, dict)
                    and len(p4_checks) >= 11
                    and all(value is True for value in p4_checks.values())
                )
            except (json.JSONDecodeError, OSError, TypeError, ValueError):
                p4_record_valid = False
    k5_outcome_valid = False
    k5_classification = ""
    if geometry_path.is_file() and r_valid:
        try:
            geometry_payload = json.loads(geometry_path.read_text(encoding="utf-8"))
            k5_validation_item = r_validations["K5"]
            k5_validation_path = Path(str(k5_validation_item["path"]))
            k5_validation_payload = json.loads(
                k5_validation_path.read_text(encoding="utf-8")
            )
            k5_loading_shape_checks = k5_validation_payload.get(
                "loading_shape_checks", {}
            )
            k5_classification = str(
                geometry_payload.get("equal_count_direction", {}).get(
                    "classification", ""
                )
            )
            k5_outcome_valid = bool(
                geometry_payload.get("status")
                == "complete_loading_branch_geometry_transport_interplay"
                and int(geometry_payload.get("completed_case_count", 0)) == 5
                and geometry_payload.get("loading_branch_design_complete") is True
                and k5_classification in K5_EQUAL_COUNT_CLASSIFICATIONS
                and k5_validation_payload.get("status")
                == "complete_terminal_k5_r_validation"
                and k5_validation_payload.get("backend") == "R_only"
                and k5_validation_payload.get("terminal_mode") is True
                and int(
                    k5_validation_payload.get("loading_shape_check_count", 0)
                )
                >= 10
                and k5_validation_payload.get(
                    "all_loading_shape_checks_passed"
                )
                is True
                and isinstance(k5_loading_shape_checks, dict)
                and len(k5_loading_shape_checks) >= 10
                and all(
                    value is True for value in k5_loading_shape_checks.values()
                )
                and k5_validation_payload.get("equal_count_direction_passed")
                is True
                and str(
                    k5_validation_payload.get("equal_count_direction", {}).get(
                        "classification", ""
                    )
                )
                == k5_classification
            )
        except (json.JSONDecodeError, KeyError, OSError, TypeError, ValueError):
            k5_outcome_valid = False
    scan = provenance.get("r_parameter_scan_validation_evidence", {})
    scan_path = Path(str(scan.get("path", ""))) if isinstance(scan, dict) else Path("")
    scan_valid = bool(
        isinstance(scan, dict)
        and scan_path.is_file()
        and scan.get("status") == "complete_baseline_parameter_scan_r_validation"
        and int(scan.get("case_count", 0)) == 25
        and int(scan.get("check_count", 0)) >= 18
        and scan.get("sha256") == sha256(scan_path)
    )
    valid = bool(
        provenance.get("all_response_results_generated_from_audited_evidence") is True
        and recorded.get("sha256") == sha256(response_path)
        and isinstance(pairwise, dict)
        and isinstance(pairwise.get("summary"), dict)
        and isinstance(pairwise.get("completion"), dict)
        and required_terminal_ct_sources.issubset(ct_response_sources)
        and isinstance(temporal, dict)
        and isinstance(temporal.get("fragment"), dict)
        and len(str(temporal["fragment"].get("sha256", ""))) == 64
        and isinstance(temporal_kinematics, dict)
        and temporal_kinematics_path.is_file()
        and temporal_kinematics_path.resolve() == p4_kinematics_path.resolve()
        and temporal_kinematics.get("sha256") == sha256(p4_kinematics_path)
        and geometry_path.is_file()
        and len(geometry_hash) == 64
        and sha256(geometry_path) == geometry_hash
        and r_valid
        and p4_record_valid
        and k5_outcome_valid
        and scan_valid
        and isinstance(locations, dict)
        and len(str(locations.get("sha256", ""))) == 64
        and int(locations.get("comment_count", -1)) == 11
        and "## Manuscript change locations" in response
        and all(f"| R{reviewer}.{comment} |" in response for reviewer, count in ((1, 3), (2, 8)) for comment in range(1, count + 1))
    )
    if not valid:
        raise ValueError("Reviewer response is not bound to audited terminal evidence")
    if (
        "@@" in response
        or "Items that must be completed before this response is released" in response
        or HOLD in response
    ):
        raise ValueError("Reviewer response still contains draft or pending-work text")
    return {
        "reviewer_response_sha256": sha256(response_path),
        "reviewer_response_provenance_sha256": sha256(provenance_path),
        "reviewer_response_p4_kinematics_sha256": sha256(p4_kinematics_path),
        "reviewer_response_k5_geometry_sha256": geometry_hash,
        "reviewer_response_k5_equal_count_classification": k5_classification,
    }


def validate_audited_figure_provenance(
    provenance_path: Path,
    figure_root: Path,
) -> dict[str, object]:
    """Bind every releasable manuscript figure to its R renderer and inputs."""
    if not provenance_path.is_file() or provenance_path.stat().st_size == 0:
        raise ValueError("Audited manuscript-figure provenance is missing")
    if not figure_root.is_dir():
        raise ValueError(f"Audited manuscript figure directory is missing: {figure_root}")
    record = json.loads(provenance_path.read_text(encoding="utf-8"))
    if not (
        record.get("rendering_backend") == "R_only"
        and record.get("all_figures_directly_bound_to_numerical_inputs") is True
        and record.get("general_purpose_generative_image_model_invoked") is False
        and record.get("all_figures_digest_matched") is True
    ):
        raise ValueError("Audited manuscript figures lack the required R-only provenance")
    figures = record.get("figures", [])
    if not isinstance(figures, list) or not figures:
        raise ValueError("Audited manuscript-figure provenance contains no artifacts")
    if int(record.get("artifact_count", -1)) != len(figures):
        raise ValueError("Audited manuscript-figure artifact count is inconsistent")
    actual_names = {
        path.name
        for path in figure_root.iterdir()
        if path.is_file() and path.name != "HOLD.md"
    }
    recorded_names: set[str] = set()
    logical_names: set[str] = set()
    for item in figures:
        name = str(item.get("manuscript_name", ""))
        staged = figure_root / name
        policy = item.get("rendering_policy", {})
        generator = Path(str(item.get("generator_path", "")))
        if not (
            name
            and staged.is_file()
            and item.get("staged_sha256") == sha256(staged)
            and item.get("source_sha256") == item.get("staged_sha256")
            and generator.is_file()
            and generator.suffix == ".R"
            and item.get("generator_sha256") == sha256(generator)
            and policy.get("backend") == "R_only"
            and policy.get("directly_bound_to_numerical_inputs") is True
            and policy.get("general_purpose_generative_image_model_invoked") is False
        ):
            raise ValueError(f"Manuscript figure is not bound to its R source: {name}")
        recorded_names.add(name)
        logical_names.add(str(item.get("logical_figure", "")))
    if recorded_names != actual_names:
        raise ValueError(
            "Audited figure provenance does not match the release directory: "
            f"recorded={sorted(recorded_names)}, actual={sorted(actual_names)}"
        )
    if int(record.get("figure_count", -1)) != len(logical_names):
        raise ValueError("Audited manuscript logical-figure count is inconsistent")
    return {
        "path": provenance_path.name,
        "sha256": sha256(provenance_path),
        "figure_count": len(logical_names),
        "artifact_count": len(figures),
        "rendering_backend": "R_only",
        "all_figures_directly_bound_to_numerical_inputs": True,
        "general_purpose_generative_image_model_invoked": False,
    }


def load_config(path: Path) -> dict[str, object]:
    """Load submission metadata and reject unconfirmed author declarations."""
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Submission package config must be a mapping")
    required = {
        "journal",
        "corresponding_author",
        "authors",
        "author_affiliations",
        "affiliations",
        "keywords",
        "cover_letter",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Submission package config lacks: {missing}")
    declarations = config["cover_letter"].get("declarations", {})
    unconfirmed = [key for key in TRUE_DECLARATIONS if declarations.get(key) is not True]
    if unconfirmed:
        raise ValueError(f"Author declarations require confirmation: {unconfirmed}")
    cover = config["cover_letter"]
    route = cover.get("submission_route")
    allowed_routes = {
        "new_journal",
        "same_journal_resubmission",
        "editor_invited_resubmission",
    }
    if route not in allowed_routes:
        raise ValueError(f"Submission route requires confirmation: {route!r}")
    disclosure = str(cover.get("prior_submission_disclosure", "")).strip()
    if route != "new_journal" and not disclosure:
        raise ValueError("Same-journal resubmission requires prior-submission disclosure text")
    author = config["corresponding_author"]
    required_contact = ("name", "email", "full_postal_address", "phone")
    missing_contact = [
        key for key in required_contact if not str(author.get(key, "")).strip()
    ]
    if missing_contact:
        raise ValueError(
            f"Corresponding-author contact details are incomplete: {missing_contact}"
        )
    affiliations = config.get("affiliations")
    if not isinstance(affiliations, list) or not all(
        isinstance(value, str) and value.strip() for value in affiliations
    ):
        raise ValueError("Full postal addresses are required for every affiliation")
    policy = cover.get("submission_policy", {})
    if policy.get("funding_status") not in {
        "author_source_lists_specific_grants",
        "no_specific_funding",
    }:
        raise ValueError("Funding status requires author resolution")
    if not str(policy.get("funding_statement", "")).strip():
        raise ValueError("Funding statement requires author-approved text")
    if policy.get("generative_ai_use_status") not in {
        "disclosure_required",
        "basic_tools_only",
    }:
        raise ValueError("Generative-AI use status requires author resolution")
    if (
        policy["generative_ai_use_status"] == "disclosure_required"
        and not str(policy.get("generative_ai_declaration", "")).strip()
    ):
        raise ValueError("Generative-AI declaration requires author-approved text")
    if policy.get("research_process_ai_use_status") not in {
        "methods_disclosure_required",
        "no_ai_assisted_research_code",
    }:
        raise ValueError("Research-process AI use status requires author resolution")
    if (
        policy["research_process_ai_use_status"] == "methods_disclosure_required"
        and not str(policy.get("research_process_ai_methods_statement", "")).strip()
    ):
        raise ValueError(
            "AI-assisted research-code Methods disclosure requires "
            "author-approved text"
        )
    return config


def validate_reproducibility_release(
    path: Path,
    manuscript: str,
) -> dict[str, object]:
    """Require confirmed repository metadata and matching manuscript statements."""
    config = json.loads(path.read_text(encoding="utf-8"))
    licenses = config.get("licenses", {})
    repository = config.get("repository", {})
    raw_repository = config.get("raw_data_repository", {})
    if not isinstance(licenses, dict) or licenses.get("confirmed") is not True:
        raise ValueError("Data and code licences require confirmation")
    if not isinstance(repository, dict) or repository.get("confirmed") is not True:
        raise ValueError("Public repository record requires confirmation")
    if (
        not isinstance(raw_repository, dict)
        or raw_repository.get("confirmed") is not True
    ):
        raise ValueError("Raw trajectory repository record requires confirmation")
    values = {
        "code_license": str(licenses.get("code", "")).strip(),
        "data_license": str(licenses.get("processed_data", "")).strip(),
        "platform": str(repository.get("platform", "")).strip(),
        "identifier": str(repository.get("identifier", "")).strip(),
        "landing_page": str(repository.get("landing_page", "")).strip(),
        "raw_platform": str(raw_repository.get("platform", "")).strip(),
        "raw_identifier": str(raw_repository.get("identifier", "")).strip(),
        "raw_landing_page": str(raw_repository.get("landing_page", "")).strip(),
        "raw_access_mode": str(raw_repository.get("access_mode", "")).strip(),
    }
    unresolved = sorted(
        key
        for key, value in values.items()
        if not value or value == "TO_CONFIRM"
    )
    if unresolved:
        raise ValueError(f"Reproducibility metadata is unresolved: {unresolved}")
    if not values["landing_page"].startswith(("https://", "http://")):
        raise ValueError("Repository landing page must be an HTTP(S) URL")
    if not values["raw_landing_page"].startswith(("https://", "http://")):
        raise ValueError("Raw trajectory landing page must be an HTTP(S) URL")
    r_runtime = config.get("r_runtime")
    if not isinstance(r_runtime, dict):
        raise ValueError("Formal R runtime record is missing from reproducibility config")
    if r_runtime.get("base") != "paper_root":
        raise ValueError("Formal R runtime must be rooted at paper_root")
    root_relative = str(r_runtime.get("root_relative_to_config", "")).strip()
    if root_relative not in {".", ".."}:
        raise ValueError("Formal R runtime root relative to config is invalid")
    paper_root = (path.parent / root_relative).resolve()
    script_root = (paper_root / str(r_runtime.get("script_root", ""))).resolve()
    requirements_path = (
        paper_root / str(r_runtime.get("requirements", ""))
    ).resolve()
    checker_path = (paper_root / str(r_runtime.get("checker", ""))).resolve()
    if not script_root.is_dir():
        raise ValueError("Formal R script directory is missing")
    r_scripts = sorted(
        candidate
        for candidate in script_root.rglob("*")
        if candidate.is_file()
        and candidate.suffix.lower() == ".r"
        and candidate.stat().st_size > 0
    )
    if not r_scripts or checker_path not in r_scripts:
        raise ValueError("Formal R program set or runtime checker is incomplete")
    if not requirements_path.is_file() or requirements_path.stat().st_size == 0:
        raise ValueError("Formal R runtime requirements record is missing")
    requirements = json.loads(requirements_path.read_text(encoding="utf-8"))
    packages = requirements.get("packages")
    capabilities = requirements.get("required_capabilities")
    if (
        requirements.get("schema_version") != 1
        or not str(requirements.get("tested_r_version", "")).strip()
        or not isinstance(packages, dict)
        or not packages
        or not isinstance(capabilities, list)
        or "cairo" not in capabilities
    ):
        raise ValueError("Formal R runtime requirements record is malformed")
    script_include = next(
        (
            entry
            for entry in config.get("include_trees", [])
            if isinstance(entry, dict)
            and entry.get("base") == "paper_root"
            and entry.get("source") == str(r_runtime.get("script_root", ""))
        ),
        None,
    )
    config_include = next(
        (
            entry
            for entry in config.get("include_trees", [])
            if isinstance(entry, dict)
            and entry.get("base") == "paper_root"
            and entry.get("source") == "configs"
        ),
        None,
    )
    if (
        not isinstance(script_include, dict)
        or ".r" not in {str(value).lower() for value in script_include.get("extensions", [])}
        or not isinstance(config_include, dict)
        or ".json" not in {str(value).lower() for value in config_include.get("extensions", [])}
    ):
        raise ValueError("Formal R programs or environment record are excluded from the archive")
    checked = subprocess.run(
        ["Rscript", str(checker_path), str(requirements_path), "--strict"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if checked.returncode != 0 or "R runtime requirements passed" not in checked.stdout:
        detail = (checked.stderr or checked.stdout).strip()
        raise ValueError(f"Formal R runtime does not match the tested environment: {detail}")
    data_marker = r"\section*{Data availability}"
    code_marker = r"\section*{Code availability}"
    credit_marker = r"\section*{CRediT authorship contribution statement}"
    if (
        manuscript.count(data_marker) != 1
        or manuscript.count(code_marker) != 1
        or manuscript.count(credit_marker) != 1
    ):
        raise ValueError("Final manuscript lacks unique data/code availability sections")
    data_section = manuscript.split(data_marker, 1)[1].split(code_marker, 1)[0]
    code_section = manuscript.split(code_marker, 1)[1].split(credit_marker, 1)[0]
    required_data = (
        values["platform"],
        values["identifier"],
        values["landing_page"],
        values["data_license"],
        values["raw_platform"],
        values["raw_identifier"],
        values["raw_landing_page"],
        values["raw_access_mode"],
    )
    required_code = (
        values["code_license"],
        f"R {requirements['tested_r_version']}",
        "Cairo-capable device",
        "machine-readable tested environment record",
        "strict read-only environment checker",
    )
    if any(value not in data_section for value in required_data):
        raise ValueError(
            "Data-availability statement does not match the confirmed repository record"
        )
    if any(value not in code_section for value in required_code):
        raise ValueError(
            "Code-availability statement does not match the confirmed licence "
            "and formal R environment record"
        )
    if "upon reasonable request" in (data_section + code_section).lower():
        raise ValueError(
            "Processed data/code availability cannot remain request-only at release"
        )
    return {
        "reproducibility_config_sha256": sha256(path),
        "repository": {
            "platform": values["platform"],
            "identifier": values["identifier"],
            "landing_page": values["landing_page"],
        },
        "raw_data_repository": {
            "platform": values["raw_platform"],
            "identifier": values["raw_identifier"],
            "landing_page": values["raw_landing_page"],
            "access_mode": values["raw_access_mode"],
            "same_record_as_processed_data": (
                values["platform"] == values["raw_platform"]
                and values["identifier"] == values["raw_identifier"]
                and values["landing_page"] == values["raw_landing_page"]
            ),
        },
        "licenses": {
            "code": values["code_license"],
            "processed_data": values["data_license"],
        },
        "r_runtime": {
            "tested_r_version": str(requirements["tested_r_version"]),
            "package_count": len(packages),
            "required_capabilities": [str(value) for value in capabilities],
            "r_script_count": len(r_scripts),
            "requirements_sha256": sha256(requirements_path),
            "checker_sha256": sha256(checker_path),
            "strict_check_passed": True,
        },
    }


def _normalized_policy_text(text: str) -> str:
    """Normalize plain declaration text for exact manuscript-presence checks."""
    text = text.replace("--", "-").replace("–", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def validate_policy_statements(manuscript: str, config: dict[str, object]) -> dict[str, str]:
    """Require author-approved funding and AI statements in the released source."""
    policy = config["cover_letter"]["submission_policy"]
    normalized_manuscript = _normalized_policy_text(latex_to_plain(manuscript))
    funding = _normalized_policy_text(str(policy["funding_statement"]))
    if funding not in normalized_manuscript:
        raise ValueError("Author-approved funding statement is absent from manuscript")
    ai_statement = _normalized_policy_text(str(policy.get("generative_ai_declaration", "")))
    if policy["generative_ai_use_status"] == "disclosure_required":
        if ai_statement not in normalized_manuscript:
            raise ValueError("Author-approved generative-AI declaration is absent from manuscript")
    methods_statement = _normalized_policy_text(
        str(policy.get("research_process_ai_methods_statement", ""))
    )
    if policy["research_process_ai_use_status"] == "methods_disclosure_required":
        if methods_statement not in normalized_manuscript:
            raise ValueError(
                "Author-approved AI-assisted research-code Methods disclosure "
                "is absent from manuscript"
            )
    competing = _normalized_policy_text(
        str(config["cover_letter"]["declarations"]["competing_interests_statement"])
    )
    if competing not in normalized_manuscript:
        raise ValueError("Author-approved competing-interests statement is absent from manuscript")
    return {
        "funding_statement": str(policy["funding_statement"]).strip(),
        "generative_ai_declaration": str(policy.get("generative_ai_declaration", "")).strip(),
        "research_process_ai_methods_statement": str(
            policy.get("research_process_ai_methods_statement", "")
        ).strip(),
        "competing_interests_statement": str(
            config["cover_letter"]["declarations"]["competing_interests_statement"]
        ).strip(),
    }


def validate_competing_interests_document(
    config: dict[str, object],
    config_path: Path,
) -> Path:
    """Require the real Word file exported by Elsevier's declarations tool."""

    raw_path = str(
        config["cover_letter"].get("competing_interests_document_path", "")
    ).strip()
    if not raw_path:
        raise ValueError(
            "Elsevier declarations-tool competing-interests DOCX is missing"
        )
    source = Path(raw_path).expanduser()
    if not source.is_absolute():
        source = (config_path.parent / source).resolve()
    if source.suffix.lower() != ".docx" or not source.is_file():
        raise ValueError(
            "Elsevier declarations-tool competing-interests file must be a "
            "real DOCX"
        )
    try:
        document = Document(source)
    except Exception as exc:
        raise ValueError(
            "Elsevier declarations-tool competing-interests DOCX is unreadable"
        ) from exc
    text = " ".join(paragraph.text.strip() for paragraph in document.paragraphs)
    if len(text) < 20:
        raise ValueError(
            "Elsevier declarations-tool competing-interests DOCX is empty"
        )
    return source


def compile_packaged_source(package_root: Path) -> dict[str, object]:
    """Compile a clean copy of the exact packaged source tree."""
    latexmk = shutil.which("latexmk")
    if latexmk is None:
        raise ValueError("latexmk is required to verify the packaged LaTeX source")
    with tempfile.TemporaryDirectory(prefix="paper1_packaged_source_compile_") as temporary:
        clean_root = Path(temporary) / "submission"
        shutil.copytree(package_root, clean_root)
        source = clean_root / "source"
        main = source / "main.tex"
        if not main.is_file():
            raise ValueError("Packaged LaTeX source lacks source/main.tex")
        process = subprocess.run(
            [
                latexmk,
                "-pdf",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "main.tex",
            ],
            cwd=source,
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        combined = (process.stdout + "\n" + process.stderr).strip()
        compiled = source / "main.pdf"
        if process.returncode != 0 or not compiled.is_file() or compiled.stat().st_size < 1000:
            tail = "\n".join(combined.splitlines()[-40:])
            raise ValueError(f"Packaged LaTeX source does not compile cleanly:\n{tail}")
        return {
            "status": "clean_packaged_source_compile_passed",
            "command": "latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex",
            "source_main_sha256": sha256(main),
            "compiled_pdf_sha256": sha256(compiled),
            "compiled_pdf_bytes": compiled.stat().st_size,
            "compiler_output_tail": "\n".join(combined.splitlines()[-12:]),
        }


def _balanced_argument(text: str, start: int) -> tuple[str, int]:
    """Read one brace-delimited LaTeX argument beginning at ``start``."""
    if start >= len(text) or text[start] != "{":
        raise ValueError("Expected a LaTeX brace-delimited argument")
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{" and (index == 0 or text[index - 1] != "\\"):
            depth += 1
        elif text[index] == "}" and (index == 0 or text[index - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return text[start + 1 : index], index + 1
    raise ValueError("Unbalanced LaTeX braces")


def extract_pdf_title(manuscript: str) -> str:
    """Extract the PDF-safe second argument of the manuscript title."""
    marker = "\\title{"
    start = manuscript.find(marker)
    if start < 0:
        raise ValueError("Final manuscript lacks a title")
    title_block, _ = _balanced_argument(manuscript, start + len("\\title"))
    pdf_marker = "\\texorpdfstring"
    if pdf_marker in title_block:
        command = title_block.index(pdf_marker) + len(pdf_marker)
        _, next_index = _balanced_argument(title_block, command)
        while next_index < len(title_block) and title_block[next_index].isspace():
            next_index += 1
        pdf_title, _ = _balanced_argument(title_block, next_index)
        return pdf_title.strip()
    return latex_to_plain(title_block)


def _plain_person_name(text: str) -> str:
    """Normalize a person's name from the restricted manuscript LaTeX subset."""
    text = re.sub(r"\\(?:corref|fnref)\{[^{}]*\}", "", text)
    text = re.sub(r"\\[A-Za-z]+", "", text)
    text = text.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", text).strip()


def extract_manuscript_authors(manuscript: str) -> list[str]:
    """Extract front-matter authors in their declared order."""
    authors: list[str] = []
    pattern = re.compile(r"\\author(?:\[[^\]]*\])?\s*\{")
    cursor = 0
    while match := pattern.search(manuscript, cursor):
        value, cursor = _balanced_argument(manuscript, match.end() - 1)
        name = _plain_person_name(value)
        if name:
            authors.append(name)
    return authors


def extract_manuscript_author_affiliations(manuscript: str) -> dict[str, list[int]]:
    """Extract each front-matter author's numbered affiliation indices."""
    mapping: dict[str, list[int]] = {}
    pattern = re.compile(r"\\author(?:\[([^\]]+)\])?\s*\{")
    cursor = 0
    while match := pattern.search(manuscript, cursor):
        value, cursor = _balanced_argument(manuscript, match.end() - 1)
        name = _plain_person_name(value)
        labels = [item.strip() for item in (match.group(1) or "").split(",") if item.strip()]
        indices: list[int] = []
        for label in labels:
            label_match = re.fullmatch(r"aff([1-9][0-9]*)", label)
            if label_match is None:
                raise ValueError(f"Unsupported manuscript affiliation label: {label!r}")
            indices.append(int(label_match.group(1)))
        mapping[name] = indices
    return mapping


def extract_manuscript_affiliations(manuscript: str) -> list[str]:
    """Extract numbered affiliation text in front-matter order."""
    rows = re.findall(r"\\address\[aff([1-9][0-9]*)\]\{([^{}]+)\}", manuscript)
    indexed = sorted((int(index), text.strip()) for index, text in rows)
    if indexed and [index for index, _ in indexed] != list(range(1, len(indexed) + 1)):
        raise ValueError(f"Manuscript affiliation numbering is not contiguous: {indexed}")
    return [latex_to_plain(text) for _, text in indexed]


def extract_manuscript_corresponding_email(manuscript: str) -> str:
    """Extract the single front-matter corresponding-author email."""
    emails = re.findall(r"\\ead\{([^{}]*)\}", manuscript)
    if len(emails) != 1:
        raise ValueError(f"Expected one manuscript corresponding-author email, found {len(emails)}")
    return latex_to_plain(emails[0])


def extract_credit_authors(manuscript: str) -> list[str]:
    """Extract named contributors from the CRediT statement."""
    section = re.search(
        r"\\section\*\{CRediT authorship contribution statement\}(.*?)(?=\\section\*?\{|\\end\{document\})",
        manuscript,
        flags=re.DOTALL,
    )
    if section is None:
        return []
    return [
        _plain_person_name(match.group(1))
        for match in re.finditer(r"(?:^|\.\s+)([^.:]+):", section.group(1).strip())
    ]


def extract_credit_contributions(manuscript: str) -> dict[str, list[str]]:
    """Extract each named author's ordered CRediT roles from the manuscript."""
    section = re.search(
        r"\\section\*\{CRediT authorship contribution statement\}(.*?)(?=\\section\*?\{|\\end\{document\})",
        manuscript,
        flags=re.DOTALL,
    )
    if section is None:
        return {}
    body = section.group(1).strip()
    matches = list(re.finditer(r"(?:^|\.\s+)([^.:]+):", body))
    contributions: dict[str, list[str]] = {}
    for index, match in enumerate(matches):
        name = _plain_person_name(match.group(1))
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        roles = [
            re.sub(r"\s+", " ", value).strip(" .\n\t")
            for value in body[match.end():end].split(",")
            if value.strip(" .\n\t")
        ]
        contributions[name] = roles
    return contributions


def validate_authorship_metadata(manuscript: str, config: dict[str, object]) -> dict[str, object]:
    """Require exact agreement among config, front matter, and CRediT names."""
    configured = config.get("authors")
    if not isinstance(configured, list) or not all(
        isinstance(name, str) and name.strip() for name in configured
    ):
        raise ValueError("Submission config authors must be a non-empty list of names")
    configured_names = [name.strip() for name in configured]
    manuscript_names = extract_manuscript_authors(manuscript)
    manuscript_author_affiliations = extract_manuscript_author_affiliations(manuscript)
    manuscript_affiliations = extract_manuscript_affiliations(manuscript)
    manuscript_email = extract_manuscript_corresponding_email(manuscript)
    credit_names = extract_credit_authors(manuscript)
    manuscript_credit_contributions = extract_credit_contributions(manuscript)
    if len(manuscript_names) != len(set(manuscript_names)):
        raise ValueError(f"Duplicate manuscript authors: {manuscript_names}")
    if len(credit_names) != len(set(credit_names)):
        raise ValueError(f"Duplicate CRediT authors: {credit_names}")
    if manuscript_names != configured_names:
        raise ValueError(
            "Submission config and manuscript authors differ: "
            f"config={configured_names}, manuscript={manuscript_names}"
        )
    configured_affiliations = config.get("affiliations")
    if configured_affiliations != manuscript_affiliations:
        raise ValueError(
            "Submission config and manuscript affiliations differ: "
            f"config={configured_affiliations}, manuscript={manuscript_affiliations}"
        )
    configured_email = str(config.get("corresponding_author", {}).get("email", "")).strip()
    if configured_email != manuscript_email:
        raise ValueError(
            "Submission config and manuscript corresponding-author email differ: "
            f"config={configured_email!r}, manuscript={manuscript_email!r}"
        )
    configured_author_affiliations = config.get("author_affiliations")
    expected_author_affiliations = {
        name: manuscript_author_affiliations.get(name, []) for name in manuscript_names
    }
    if configured_author_affiliations != expected_author_affiliations:
        raise ValueError(
            "Submission config and manuscript author-affiliation mapping differ: "
            f"config={configured_author_affiliations}, "
            f"manuscript={expected_author_affiliations}"
        )
    missing = [name for name in manuscript_names if name not in credit_names]
    extras = [name for name in credit_names if name not in manuscript_names]
    if missing or extras:
        raise ValueError(f"CRediT author mismatch: missing={missing}, extras={extras}")
    credit_config = config.get("credit_contributions")
    if (
        not isinstance(credit_config, dict)
        or credit_config.get("confirmed") is not True
    ):
        raise ValueError("Per-author CRediT contributions require confirmation")
    configured_credit = credit_config.get("authors")
    if not isinstance(configured_credit, dict):
        raise ValueError("Per-author CRediT contribution mapping is missing")
    if list(configured_credit) != configured_names:
        raise ValueError(
            "CRediT configuration author order differs from submission authors: "
            f"{list(configured_credit)}"
        )
    invalid_roles: list[dict[str, object]] = []
    for name, roles in configured_credit.items():
        if not isinstance(roles, list) or not roles:
            invalid_roles.append({"author": name, "role": roles})
            continue
        invalid_roles.extend(
            {"author": name, "role": role}
            for role in roles
            if not isinstance(role, str)
            or not role.strip()
            or role.strip() not in STANDARD_CREDIT_ROLES
        )
    if invalid_roles:
        raise ValueError(f"CRediT configuration contains nonstandard roles: {invalid_roles}")
    normalized_credit = {
        name: [role.strip() for role in roles]
        for name, roles in configured_credit.items()
    }
    if manuscript_credit_contributions != normalized_credit:
        raise ValueError(
            "CRediT manuscript roles differ from the confirmed configuration: "
            f"config={normalized_credit}, manuscript={manuscript_credit_contributions}"
        )
    return {
        "configured_authors": configured_names,
        "manuscript_authors": manuscript_names,
        "credit_authors": credit_names,
        "credit_contributions": normalized_credit,
        "author_affiliations": expected_author_affiliations,
        "affiliations": manuscript_affiliations,
        "corresponding_author_email": manuscript_email,
    }


def parse_simple_macros(text: str) -> dict[str, str]:
    """Parse generated no-argument result macros with balanced values."""
    macros: dict[str, str] = {}
    cursor = 0
    pattern = re.compile(r"\\newcommand\{\\([A-Za-z0-9]+)\}")
    while match := pattern.search(text, cursor):
        index = match.end()
        while index < len(text) and text[index].isspace():
            index += 1
        value, cursor = _balanced_argument(text, index)
        macros[match.group(1)] = value
    return macros


def expand_macros(text: str, macros: dict[str, str]) -> str:
    """Expand audited no-argument result macros in one manuscript component."""
    for _ in range(4):
        prior = text
        for name, value in macros.items():
            text = re.sub(rf"\\{re.escape(name)}(?:\{{\}})?", lambda _: value, text)
        if text == prior:
            break
    unresolved = sorted(set(re.findall(r"\\(Rescue[A-Za-z0-9]+)", text)))
    if unresolved:
        raise ValueError(f"Unresolved audited abstract macros: {unresolved}")
    return text


def latex_to_plain(text: str) -> str:
    """Convert the restricted audited abstract/title LaTeX subset to plain text."""
    text = re.sub(r"(?m)^%.*$", "", text)
    text = re.sub(r"\\SI\{([^{}]+)\}\{([^{}]+)\}", r"\1 \2", text)
    text = re.sub(r"\\text(?:it|bf|rm)\{([^{}]*)\}", r"\1", text)
    text = text.replace(r"\LiSi", "Li4SiO4")
    text = (
        text.replace(r"\%", "%")
        .replace(r"\&", "&")
        .replace(r"\_", "_")
        .replace(r"\#", "#")
        .replace(r"\$", "$")
        .replace(r"\,", " ")
    )
    text = text.replace("$", "").replace("~", " ")
    text = text.replace("--", "-")
    text = re.sub(r"\\(?:mathrm|mathit)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[A-Za-z]+", "", text)
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _braced_argument(text: str, open_brace: int) -> tuple[str, int]:
    """Return one balanced LaTeX braced argument and its exclusive end."""
    if open_brace >= len(text) or text[open_brace] != "{":
        raise ValueError("Expected a braced LaTeX argument")
    depth = 0
    for index in range(open_brace, len(text)):
        character = text[index]
        if character == "{" and (index == 0 or text[index - 1] != "\\"):
            depth += 1
        elif character == "}" and (index == 0 or text[index - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return text[open_brace + 1 : index], index + 1
    raise ValueError("Unclosed LaTeX braced argument")


def _caption_argument(figure_environment: str) -> str:
    """Extract the single full caption from one figure environment."""
    starts = [match.end() for match in re.finditer(r"\\caption\b", figure_environment)]
    if len(starts) != 1:
        raise ValueError("Every final figure must have exactly one caption")
    position = starts[0]
    while position < len(figure_environment) and figure_environment[position].isspace():
        position += 1
    if position < len(figure_environment) and figure_environment[position] == "[":
        close = figure_environment.find("]", position + 1)
        if close < 0:
            raise ValueError("Unclosed optional short figure caption")
        position = close + 1
        while (
            position < len(figure_environment)
            and figure_environment[position].isspace()
        ):
            position += 1
    caption, _ = _braced_argument(figure_environment, position)
    return caption


def latex_caption_to_plain(text: str) -> str:
    """Convert the restricted final-caption LaTeX subset to editable plain text."""
    text = re.sub(r"(?m)(?<!\\)%.*$", "", text)
    replacements = {
        r"\BTC{}": "BTC",
        r"\LiSi": "Li4SiO4",
        r"\Delta": "Δ",
        r"\delta": "δ",
        r"\rho": "ρ",
        r"\eta": "η",
        r"\chi": "χ",
        r"\perp": "⊥",
        r"\max": "max",
        r"\geq": "≥",
        r"\leq": "≤",
        r"\times": "×",
        r"\pm": "±",
        r"\%": "%",
        r"\,": " ",
        r"\micro": "µ",
        r"\metre": "m",
        r"\second": "s",
    }
    for source, replacement in replacements.items():
        text = text.replace(source, replacement)
    text = re.sub(
        r"\\SI\{([^{}]+)\}\{([^{}]+)\}",
        lambda match: f"{match.group(1)} {latex_to_plain(match.group(2))}",
        text,
    )
    text = re.sub(
        r"\\si\{([^{}]+)\}",
        lambda match: latex_to_plain(match.group(1)),
        text,
    )
    for _ in range(4):
        prior = text
        text = re.sub(
            r"\\(?:textit|textbf|textrm|mathrm|mathit|mathbf)\{([^{}]*)\}",
            r"\1",
            text,
        )
        if text == prior:
            break
    text = re.sub(r"\\(?:label|ref|citep|citet)\{[^{}]*\}", "", text)
    text = text.replace("$", "").replace("~", " ").replace("--", "–")
    text = re.sub(r"\\micro\b", "µ", text)
    text = re.sub(r"\\[A-Za-z@]+", "", text)
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"\s+", " ", text).strip()
    if not text or "\\" in text:
        raise ValueError("Figure caption could not be converted to clean plain text")
    return text


def extract_figure_captions(manuscript: str) -> list[dict[str, str]]:
    """Return ordered image sources and clean captions from an inlined manuscript."""
    environments = FIGURE_ENV_RE.findall(manuscript)
    if not environments:
        raise ValueError("Final manuscript contains no figure environments")
    records: list[dict[str, str]] = []
    for index, environment in enumerate(environments, start=1):
        graphics = INCLUDE_GRAPHICS_RE.findall(environment)
        logical_sources = {Path(source).name for source in graphics}
        if not graphics or len(logical_sources) != 1:
            raise ValueError(
                f"Figure {index} must resolve to exactly one staged image basename"
            )
        records.append(
            {
                "number": str(index),
                "source": graphics[0],
                "caption": latex_caption_to_plain(_caption_argument(environment)),
            }
        )
    return records


def audited_abstract(abstract_path: Path, macros_path: Path) -> str:
    """Return a plain-text abstract expanded from hash-gated result macros."""
    component = abstract_path.read_text(encoding="utf-8")
    macros = parse_simple_macros(macros_path.read_text(encoding="utf-8"))
    plain = latex_to_plain(expand_macros(component, macros))
    if not 120 <= len(plain.split()) <= 250:
        raise ValueError(f"Final abstract must contain 120-250 words, found {len(plain.split())}")
    if HOLD in plain or "Rescue" in plain:
        raise ValueError("Final abstract contains an internal gate or unresolved macro")
    return plain


def _configure_document(document: Document) -> None:
    """Apply a restrained editable submission-document style."""
    section = document.sections[0]
    section.top_margin = section.bottom_margin = Inches(1)
    section.left_margin = section.right_margin = Inches(1)
    normal = document.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.08


def _add_title(document: Document, text: str) -> None:
    """Add a simple Arial title without decorative template residue."""
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(12)
    run = paragraph.add_run(text)
    run.bold = True
    run.font.name = "Arial"
    run.font.size = Pt(16)


def write_abstract_docx(path: Path, title: str, abstract: str, config: dict[str, object]) -> None:
    """Create the editable abstract-and-keywords Word upload."""
    document = Document()
    _configure_document(document)
    _add_title(document, title)
    heading = document.add_paragraph()
    heading.add_run("Abstract").bold = True
    document.add_paragraph(abstract)
    paragraph = document.add_paragraph()
    paragraph.add_run("Keywords: ").bold = True
    paragraph.add_run("; ".join(config["keywords"]))
    document.save(path)


def write_figure_captions_docx(
    path: Path,
    records: list[dict[str, str]],
) -> None:
    """Create the journal-requested editable standalone figure-caption file."""
    if not records:
        raise ValueError("Figure-caption upload cannot be empty")
    document = Document()
    _configure_document(document)
    _add_title(document, "Figure captions")
    for record in records:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.keep_together = True
        paragraph.add_run(f"Figure {record['number']}. ").bold = True
        paragraph.add_run(record["caption"])
    document.save(path)


def cover_letter_text(
    title: str,
    config: dict[str, object],
    p4_kinematics: Path,
    macros_path: Path,
) -> str:
    """Build a conservative cover letter from the final audited evidence."""
    cover = config["cover_letter"]
    author = config["corresponding_author"]
    contribution_points = list(cover["contribution_points"])
    if sum(P4_COVER_PLACEHOLDER in item for item in contribution_points) != 1:
        raise ValueError("Cover-letter contributions require one P4 placeholder")
    if sum(STAGEWISE_COVER_PLACEHOLDER in item for item in contribution_points) != 1:
        raise ValueError("Cover-letter contributions require one stagewise placeholder")
    p4_phrase = p4_text_variant(
        p4_kinematics, P4_ADMISSION_COVER, P4_NEUTRAL_COVER
    )
    stagewise_phrase = stagewise_cover_text(macros_path)
    contribution_points = [
        item.replace(P4_COVER_PLACEHOLDER, p4_phrase).replace(
            STAGEWISE_COVER_PLACEHOLDER, stagewise_phrase
        )
        for item in contribution_points
    ]
    points = "\n".join(f"- {item}" for item in contribution_points)
    declarations = cover["declarations"]
    disclosure = str(cover.get("prior_submission_disclosure", "")).strip()
    disclosure_paragraph = f"{disclosure}\n\n" if disclosure else ""
    return (
        f"{date.today().isoformat()}\n\n{cover['salutation']}\n\n"
        f"Please consider our manuscript entitled \"{title}\" for publication as a "
        f"{config.get('article_type', 'Research paper')} in {config['journal']}.\n\n"
        "The study asks at which transport stage size selection arises and whether fine-particle outlet "
        "release coincides with resolved pore-structure alteration. Its evidence combines "
        "analytical implementation checks, "
        "contact and time-step tests, a single-orifice experiment that reproduced the mean "
        "passage scale but not the position spread, a published gravity-driven packed-bed "
        "comparison with high radial correlation but a failed amplitude criterion, single-factor and predeclared "
        "two-factor model-form checks at three representative states, "
        "multiple packing and release realizations, particle-resolved first passage, matched "
        "voxel structural indicators, and an axial-porosity-only resistance estimate that is not "
        "a solved pressure drop or complete permeability prediction.\n\n"
        f"The main contributions are:\n{points}\n\n{cover['scope_statement']}\n\n"
        f"{disclosure_paragraph}"
        "This work is original, has not been published previously, is not under consideration "
        "elsewhere, and has been approved by all authors. "
        f"{declarations['competing_interests_statement']}\n\n"
        f"{cover['closing']}\n{author['name']}\nCorresponding author\n"
        f"{author['email']}\n{author['full_postal_address']}\n{author['phone']}\n"
    )


def write_cover_docx(path: Path, text: str) -> None:
    """Create an editable one-column Word cover letter."""
    document = Document()
    _configure_document(document)
    for block in text.split("\n\n"):
        lines = block.splitlines()
        if any(line.startswith("- ") for line in lines):
            for line in lines:
                if line.startswith("- "):
                    paragraph = document.add_paragraph(style="List Bullet")
                    paragraph.add_run(line[2:])
                else:
                    document.add_paragraph(line)
        else:
            paragraph = document.add_paragraph()
            for index, line in enumerate(lines):
                if index:
                    paragraph.add_run().add_break()
                paragraph.add_run(line)
    document.save(path)


def load_graphical_generator(script: Path):
    """Load the tracked graphical-abstract generator from an explicit path."""
    spec = importlib.util.spec_from_file_location("rescue_graphical_abstract", script)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load graphical-abstract generator: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_graphical_abstract_provenance(
    provenance_path: Path,
    generator_script: Path,
    outputs: list[Path],
) -> dict[str, object]:
    """Require deterministic-rendering provenance for the graphical abstract."""
    if not provenance_path.is_file() or provenance_path.stat().st_size == 0:
        raise ValueError("Graphical-abstract rendering provenance is missing")
    record = json.loads(provenance_path.read_text(encoding="utf-8"))
    policy = record.get("image_generation_policy", {})
    if record.get("rendering_method") != "deterministic_R_vector_and_raster_export":
        raise ValueError("Graphical-abstract rendering method is unresolved")
    if record.get("rendering_backend") != "R_only":
        raise ValueError("Graphical abstract is not bound to the R-only renderer")
    if policy.get("general_purpose_generative_image_model_invoked") is not False:
        raise ValueError("Graphical abstract may not use a general-purpose generative image model")
    if policy.get("underlying_data_or_geometry_fabricated") is not False:
        raise ValueError("Graphical-abstract provenance does not exclude fabricated geometry")
    source = record.get("source_script", {})
    if source.get("sha256") != sha256(generator_script):
        raise ValueError("Graphical-abstract generator hash does not match its provenance")
    renderer = generator_script.with_name("render_rescue_graphical_abstract.R")
    rendering_source = record.get("rendering_script", {})
    if (
        rendering_source.get("name") != renderer.name
        or not renderer.is_file()
        or rendering_source.get("sha256") != sha256(renderer)
    ):
        raise ValueError("Graphical abstract is not bound to its R rendering source")
    scientific_sources = record.get("scientific_sources", {})
    pathway_name = "open_outlet_directional_wall_enrichment.json"
    pathway = scientific_sources.get(pathway_name, {})
    paper_root = generator_script.parent.parent
    pathway_path = (
        paper_root
        / "results"
        / "production"
        / "open_outlet_evidence"
        / "tables"
        / pathway_name
    )
    if (
        not pathway_path.is_file()
        or pathway.get("sha256") != sha256(pathway_path)
        or pathway.get("extracted_values")
        != {"event_count": 42, "top_lid_count": 30}
    ):
        raise ValueError("Graphical abstract is not bound to the formal 42/30 pathway result")
    recorded_outputs = record.get("outputs", {})
    expected_names = {path.name for path in outputs}
    if set(recorded_outputs) != expected_names:
        raise ValueError("Graphical-abstract output set does not match its provenance")
    for output in outputs:
        item = recorded_outputs.get(output.name, {})
        if item.get("sha256") != sha256(output) or item.get("bytes") != output.stat().st_size:
            raise ValueError(f"Graphical-abstract output changed after rendering: {output.name}")
    return {
        "path": provenance_path.name,
        "sha256": sha256(provenance_path),
        "rendering_method": record["rendering_method"],
        "rendering_backend": record["rendering_backend"],
        "general_purpose_generative_image_model_invoked": False,
        "source_script_sha256": source["sha256"],
        "rendering_script_sha256": rendering_source["sha256"],
    }


def graphical_caption(path: Path, p4_kinematics: Path) -> str:
    """Load the internal caption while removing its release-status paragraph."""
    text = path.read_text(encoding="utf-8")
    body = text.split("**Release status:**", 1)[0]
    if body.count(P4_CAPTION_PLACEHOLDER) != 1:
        raise ValueError("Graphical-abstract caption requires one P4 placeholder")
    body = body.replace(
        P4_CAPTION_PLACEHOLDER,
        p4_text_variant(
            p4_kinematics, P4_ADMISSION_CAPTION, P4_NEUTRAL_CAPTION
        ),
    )
    body = re.sub(r"^#.*$", "", body, flags=re.MULTILINE)
    body = re.sub(r"\s+", " ", body).strip()
    if HOLD in body or "HOLD" in body:
        raise ValueError("Graphical-abstract caption still contains a hold marker")
    return body


def write_graphical_docx(path: Path, title: str, caption: str, image_path: Path) -> None:
    """Create an editable Word wrapper for the graphical abstract and caption."""
    document = Document()
    _configure_document(document)
    _add_title(document, "Graphical abstract")
    title_paragraph = document.add_paragraph(title)
    title_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture = document.add_paragraph()
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.add_run().add_picture(str(image_path), width=Inches(6.5))
    document.add_paragraph(caption)
    document.save(path)


def build_metadata(title: str, abstract: str, config: dict[str, object]) -> str:
    """Build copy-ready Elsevier submission metadata."""
    author_rows = []
    for author in config["authors"]:
        indices = ",".join(str(value) for value in config["author_affiliations"][author])
        author_rows.append(f"{author} [{indices}]")
    affiliation_rows = "\n".join(
        f"  {index}. {value}" for index, value in enumerate(config["affiliations"], start=1)
    )
    return (
        f"# Elsevier submission metadata\n\n"
        f"- Journal: {config['journal']}\n"
        f"- Article type: {config.get('article_type', 'Research paper')}\n"
        f"- Title: {title}\n"
        f"- Authors: {'; '.join(author_rows)}\n"
        f"- Affiliations:\n{affiliation_rows}\n"
        f"- Corresponding author: {config['corresponding_author']['name']} "
        f"<{config['corresponding_author']['email']}>\n"
        f"- Corresponding-author postal address: "
        f"{config['corresponding_author']['full_postal_address']}\n"
        f"- Corresponding-author phone: {config['corresponding_author']['phone']}\n"
        f"- Keywords: {'; '.join(config['keywords'])}\n\n"
        f"## Abstract\n\n{abstract}\n"
    )


def release(args: argparse.Namespace) -> Path:
    """Build every artifact in a temporary tree and publish it atomically."""
    p4_kinematics = Path(args.p4_kinematics)
    gate_hashes = validate_release(Path(args.submission_gate), Path(args.reviewer_closure))
    response_hashes = validate_reviewer_response(
        Path(args.reviewer_response),
        Path(args.reviewer_response_provenance),
        p4_kinematics,
    )
    config = load_config(Path(args.config))
    competing_interests_document = validate_competing_interests_document(
        config,
        Path(args.config),
    )
    manuscript_path = Path(args.manuscript_tex)
    manuscript_pdf = Path(args.manuscript_pdf)
    if not manuscript_pdf.is_file() or manuscript_pdf.stat().st_size < 1000:
        raise ValueError("Compiled final manuscript PDF is missing or empty")
    manuscript = manuscript_path.read_text(encoding="utf-8")
    if HOLD in manuscript or "INTERNAL EVIDENCE GATE" in manuscript:
        raise ValueError("Final manuscript still contains its internal evidence gate")
    authorship = validate_authorship_metadata(manuscript, config)
    validate_policy_statements(manuscript, config)
    figure_captions = extract_figure_captions(manuscript)
    reproducibility = validate_reproducibility_release(
        Path(args.reproducibility_config), manuscript
    )
    title = extract_pdf_title(manuscript)
    abstract = audited_abstract(Path(args.abstract_tex), Path(args.macros_tex))
    caption = graphical_caption(Path(args.graphical_caption), p4_kinematics)
    paper_figures = Path(args.paper_figures_dir)
    audited_figure_provenance = validate_audited_figure_provenance(
        Path(args.figure_provenance),
        paper_figures,
    )
    manuscript_assembly_hashes = validate_manuscript_assembly(
        manuscript_path,
        Path(args.manuscript_assembly_provenance),
        Path(args.abstract_tex),
        response_hashes["reviewer_response_p4_kinematics_sha256"],
        response_hashes["reviewer_response_k5_geometry_sha256"],
        response_hashes["reviewer_response_k5_equal_count_classification"],
    )
    manuscript_assembly_hashes.update(
        validate_k5_direction_prose(
            manuscript,
            abstract,
            response_hashes["reviewer_response_k5_equal_count_classification"],
        )
    )
    out_root = Path(args.out_root)
    mirror_word = Path(args.mirror_word_dir)
    out_root.parent.mkdir(parents=True, exist_ok=True)
    mirror_word.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=out_root.parent, prefix="paper1_submission_release_") as temporary:
        stage = Path(temporary)
        forms = stage / "forms"
        figures = stage / "figures"
        manuscript_dir = stage / "manuscript"
        source = stage / "source"
        internal_records = stage / "internal_records"
        for directory in (forms, figures, manuscript_dir, source, internal_records):
            directory.mkdir(parents=True)
        cover = cover_letter_text(
            title, config, p4_kinematics, Path(args.macros_tex)
        )
        (forms / "cover_letter_powder_technology.md").write_text(cover, encoding="utf-8")
        (forms / "elsevier_submission_metadata.md").write_text(
            build_metadata(title, abstract, config), encoding="utf-8"
        )
        (forms / "graphical_abstract_caption.md").write_text(caption + "\n", encoding="utf-8")
        write_cover_docx(forms / "cover_letter_powder_technology.docx", cover)
        write_abstract_docx(forms / "abstract_keywords_powder_technology.docx", title, abstract, config)
        write_figure_captions_docx(
            forms / "figure_captions_powder_technology.docx",
            figure_captions,
        )
        shutil.copy2(
            competing_interests_document,
            forms / "declaration_of_competing_interests.docx",
        )
        copied_figures = 0
        for item in paper_figures.iterdir():
            if item.is_file() and item.name != "HOLD.md":
                shutil.copy2(item, figures / item.name)
                copied_figures += 1
        if copied_figures == 0:
            raise ValueError("Audited manuscript figure directory contains no releasable figures")
        caption_sources = {Path(record["source"]).name for record in figure_captions}
        staged_pdf_sources = {path.name for path in paper_figures.glob("*.pdf")}
        if caption_sources != staged_pdf_sources:
            raise ValueError(
                "Standalone captions do not match the staged PDF figure set: "
                f"captions={sorted(caption_sources)}, "
                f"figures={sorted(staged_pdf_sources)}"
            )

        graphical_script = Path(args.graphical_script)
        generator = load_graphical_generator(graphical_script)
        graphical_outputs = generator.build_graphical_abstract(figures / "graphical_abstract_paper1")
        graphical_provenance = validate_graphical_abstract_provenance(
            figures / "graphical_abstract_paper1.provenance.json",
            graphical_script,
            graphical_outputs,
        )
        tiff = next(path for path in graphical_outputs if path.suffix == ".tiff")
        write_graphical_docx(
            forms / "graphical_abstract_powder_technology.docx", title, caption, tiff
        )
        shutil.copy2(manuscript_path, source / "main.tex")
        shutil.copy2(Path(args.macros_tex), source / "audited_results_macros.tex")
        shutil.copy2(manuscript_pdf, manuscript_dir / "main.pdf")
        shutil.copy2(Path(args.highlights_tex), source / "highlights.tex")
        shutil.copy2(Path(args.highlights_docx), forms / "highlights_powder_technology.docx")
        shutil.copy2(Path(args.bibliography), source / Path(args.bibliography).name)
        shutil.copy2(
            Path(args.reviewer_response),
            internal_records / "response_to_previous_reviewers.md",
        )
        shutil.copy2(
            Path(args.reviewer_response_provenance),
            internal_records / "response_to_previous_reviewers_provenance.json",
        )
        shutil.copy2(
            Path(args.figure_provenance),
            internal_records / "audited_figure_provenance.json",
        )
        shutil.copy2(
            Path(args.manuscript_assembly_provenance),
            internal_records / "audited_manuscript_assembly_provenance.json",
        )
        supplementary_record = None
        if args.supplementary_pdf:
            supplementary_pdf = Path(args.supplementary_pdf)
            supplementary_record = validate_supplementary_pdf(
                supplementary_pdf,
                title,
            )
            supplementary = stage / "supplementary"
            supplementary.mkdir()
            shutil.copy2(supplementary_pdf, supplementary / supplementary_pdf.name)

        compile_record = compile_packaged_source(stage)
        (internal_records / "packaged_source_compile.json").write_text(
            json.dumps(compile_record, indent=2) + "\n",
            encoding="utf-8",
        )

        manifest = {
            "schema_version": 1,
            "release_date": date.today().isoformat(),
            "journal": config["journal"],
            "authorship": authorship,
            **gate_hashes,
            **response_hashes,
            **manuscript_assembly_hashes,
            "reproducibility": reproducibility,
            "audited_figure_provenance": audited_figure_provenance,
            "graphical_abstract_provenance": graphical_provenance,
            "supplementary": supplementary_record,
            "competing_interests_document": {
                "path": "forms/declaration_of_competing_interests.docx",
                "sha256": sha256(
                    forms / "declaration_of_competing_interests.docx"
                ),
            },
            "files": {},
        }
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                manifest["files"][str(path.relative_to(stage))] = {
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                }
        manifest_path = stage / "SUBMISSION_RELEASE_MANIFEST.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        backup = out_root.with_name(out_root.name + ".pre_release_hold")
        if backup.exists():
            shutil.rmtree(backup)
        if out_root.exists():
            out_root.replace(backup)
        try:
            shutil.copytree(stage, out_root)
        except Exception:
            if out_root.exists():
                shutil.rmtree(out_root)
            if backup.exists():
                backup.replace(out_root)
            raise
        for name in (
            "cover_letter_powder_technology.docx",
            "abstract_keywords_powder_technology.docx",
            "graphical_abstract_powder_technology.docx",
            "highlights_powder_technology.docx",
            "figure_captions_powder_technology.docx",
            "declaration_of_competing_interests.docx",
        ):
            shutil.copy2(out_root / "forms" / name, mirror_word / name)
    return out_root / "SUBMISSION_RELEASE_MANIFEST.json"


def parse_args() -> argparse.Namespace:
    """Parse gated evidence, final-manuscript and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-gate", required=True)
    parser.add_argument("--reviewer-closure", required=True)
    parser.add_argument("--reviewer-response", required=True)
    parser.add_argument("--reviewer-response-provenance", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--reproducibility-config", required=True)
    parser.add_argument("--manuscript-tex", required=True)
    parser.add_argument("--manuscript-assembly-provenance", required=True)
    parser.add_argument("--manuscript-pdf", required=True)
    parser.add_argument("--abstract-tex", required=True)
    parser.add_argument("--macros-tex", required=True)
    parser.add_argument("--highlights-tex", required=True)
    parser.add_argument("--highlights-docx", required=True)
    parser.add_argument("--bibliography", required=True)
    parser.add_argument("--paper-figures-dir", required=True)
    parser.add_argument("--figure-provenance", required=True)
    parser.add_argument("--supplementary-pdf")
    parser.add_argument("--graphical-script", required=True)
    parser.add_argument("--graphical-caption", required=True)
    parser.add_argument("--p4-kinematics", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--mirror-word-dir", required=True)
    return parser.parse_args()


def main() -> int:
    """Release the complete final package after every declared gate passes."""
    manifest = release(parse_args())
    print(f"Released submission package: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
