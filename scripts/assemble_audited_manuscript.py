#!/usr/bin/env python3
"""Assemble the audited abstract, Results, and Conclusions into Paper 1."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path


LEGACY_FRAGMENTS = {
    "legacy 3 x 3 BTC triplet": "0.02733, 0.01833 and 0.00633",
    "legacy 3 x 3 high-velocity triplet": "0.08200, 0.06233 and 0.04200",
    "legacy force-ratio correlation": "Pearson correlation approximately 0.964",
    "legacy observation-window phrase": "standard observation window",
    "legacy size-scan figure": "paper1_fig2_size_controlled_breakthrough",
    "legacy velocity-size figure": "paper1_fig4_velocity_size_mechanism",
    "legacy loading figure": "paper1_fig5_loading_clogging_boundary",
}
INPUT_RE = re.compile(r"\\input\s*\{([^{}]+)\}")
FORBIDDEN_EXTERNAL_EVIDENCE_REFERENCES = (
    "supplementary information",
    "supplementary material",
    "supporting information",
    "supporting material",
    "see the appendix",
)
REQUIRED_MAIN_TEXT_BENCHMARK_PHRASES = (
    "radial total-variation and Wasserstein distances",
    "the latest 0.1 s contained",
    "tests gravity- and contact-driven radial dispersion",
)
REQUIRED_CRUSHING_BOUNDARY_PHRASES = (
    r"\citep{Wang2026CrushingEvolution}",
    "particles are unbreakable",
    "fracture-generated fines",
    "crushing-mediated structural evolution are outside scope",
)
EARLY_SEED_FRAGMENT = "main_early_seed_mechanism.tex"
EARLY_SEED_PROVENANCE = "main_early_seed_mechanism.provenance.json"
K5_EQUAL_COUNT_CLASSIFICATIONS = {
    "same_direction_realized_stronger",
    "same_direction_realized_not_stronger",
    "opposite_directions",
    "one_or_both_unchanged",
}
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


def parse_args() -> argparse.Namespace:
    """Parse manuscript components and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", required=True)
    parser.add_argument("--abstract", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--conclusions", required=True)
    parser.add_argument("--macros", required=True)
    parser.add_argument("--provenance", required=True)
    parser.add_argument("--prose-provenance", required=True)
    parser.add_argument("--reproducibility-config", required=True)
    parser.add_argument("--submission-config")
    parser.add_argument("--out", required=True)
    parser.add_argument("--out-provenance")
    return parser.parse_args()


def replace_between(text: str, start: str, end: str, replacement: str) -> str:
    """Replace one uniquely bounded manuscript block while retaining end marker."""
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Expected unique manuscript markers: {start!r}, {end!r}")
    before, remainder = text.split(start, 1)
    _, after = remainder.split(end, 1)
    return before + replacement.rstrip() + "\n\n" + end + after


def upsert_before(text: str, start: str, end: str, replacement: str) -> str:
    """Replace one optional block, or insert it immediately before its end marker."""
    start_count = text.count(start)
    if start_count > 1 or text.count(end) != 1:
        raise ValueError(f"Expected at most one start and one end marker: {start!r}, {end!r}")
    if start_count == 1:
        return replace_between(text, start, end, replacement)
    return text.replace(end, replacement.rstrip() + "\n\n" + end, 1)


def validate_component(path: Path) -> str:
    """Read one final component and reject unresolved audit placeholders."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty manuscript component: {path}")
    if "@@" in text:
        raise ValueError(f"Unresolved audited placeholder in {path}")
    return text


def render_confirmed_credit_section(config_path: Path) -> str | None:
    """Render exact per-author CRediT roles, or retain the working text."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    authors = config.get("authors")
    credit = config.get("credit_contributions")
    if not isinstance(credit, dict) or credit.get("confirmed") is not True:
        return None
    mapping = credit.get("authors")
    if not isinstance(authors, list) or not isinstance(mapping, dict):
        raise ValueError("Confirmed CRediT configuration is malformed")
    if list(mapping) != authors:
        raise ValueError("Confirmed CRediT author order differs from the manuscript")
    invalid: list[dict[str, object]] = []
    for author, roles in mapping.items():
        if not isinstance(roles, list) or not roles:
            invalid.append({"author": author, "role": roles})
            continue
        invalid.extend(
            {"author": author, "role": role}
            for role in roles
            if not isinstance(role, str)
            or role.strip() not in STANDARD_CREDIT_ROLES
        )
    if invalid:
        raise ValueError(f"Confirmed CRediT roles are unresolved or nonstandard: {invalid}")
    body = " ".join(
        f"{author}: {', '.join(role.strip() for role in mapping[author])}."
        for author in authors
    )
    return "\\section*{CRediT authorship contribution statement}\n\n" + body


def apply_confirmed_submission_metadata(source: str, config_path: Path) -> str:
    """Insert only author-confirmed contact and policy text into the manuscript."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cover = config.get("cover_letter", {})
    declarations = cover.get("declarations", {}) if isinstance(cover, dict) else {}

    if declarations.get("affiliation_postal_addresses_resolved") is True:
        affiliations = config.get("affiliations")
        if not isinstance(affiliations, list) or not affiliations or not all(
            isinstance(value, str) and value.strip() for value in affiliations
        ):
            raise ValueError("Confirmed affiliation addresses are incomplete")
        matches = list(
            re.finditer(r"\\address\[aff([1-9][0-9]*)\]\{[^{}]*\}", source)
        )
        observed_indices = [int(match.group(1)) for match in matches]
        if observed_indices != list(range(1, len(affiliations) + 1)):
            raise ValueError(
                "Confirmed affiliation count/order differs from manuscript front matter"
            )
        replacements = iter(
            f"\\address[aff{index}]{{{latex_escape(value.strip())}}}"
            for index, value in enumerate(affiliations, start=1)
        )
        source = re.sub(
            r"\\address\[aff[1-9][0-9]*\]\{[^{}]*\}",
            lambda _: next(replacements),
            source,
        )

    if declarations.get("corresponding_author_contact_resolved") is True:
        author = config.get("corresponding_author", {})
        required = {
            key: str(author.get(key, "")).strip()
            for key in ("email", "full_postal_address", "phone")
        }
        missing = [key for key, value in required.items() if not value]
        if missing:
            raise ValueError(f"Confirmed corresponding-author contact is incomplete: {missing}")
        if len(re.findall(r"\\ead\{[^{}]*\}", source)) != 1:
            raise ValueError("Manuscript lacks one corresponding-author email field")
        source = re.sub(
            r"\\ead\{[^{}]*\}",
            lambda _: f"\\ead{{{latex_escape(required['email'])}}}",
            source,
            count=1,
        )

    declaration_marker = "\\section*{Declaration of competing interest}"
    acknowledgements_marker = "\\section*{Acknowledgements}"
    if declarations.get("competing_interests_document_confirmed") is True:
        statement = str(declarations.get("competing_interests_statement", "")).strip()
        if not statement:
            raise ValueError("Confirmed competing-interests statement is empty")
        source = replace_between(
            source,
            declaration_marker,
            acknowledgements_marker,
            declaration_marker + "\n\n" + latex_escape(statement),
        )

    policy = cover.get("submission_policy", {}) if isinstance(cover, dict) else {}
    methods_flag = declarations.get("research_process_ai_methods_disclosure_resolved") is True
    if methods_flag:
        statement = str(policy.get("research_process_ai_methods_statement", "")).strip()
        if not statement:
            raise ValueError("Confirmed AI-assisted research-code Methods text is empty")
        results_marker = "\\section{Results and discussion}"
        methods_marker = "\\paragraph{AI-assisted research code.}"
        if source.count(results_marker) != 1:
            raise ValueError("Manuscript lacks one Results marker for Methods disclosure")
        source = upsert_before(
            source,
            methods_marker,
            results_marker,
            methods_marker + " " + latex_escape(statement),
        )

    if declarations.get("funding_acknowledgements_resolved") is True:
        statement = str(policy.get("funding_statement", "")).strip()
        if not statement:
            raise ValueError("Confirmed funding statement is empty")
        source = upsert_before(
            source,
            "\\section*{Funding}",
            declaration_marker,
            "\\section*{Funding}\n\n" + latex_escape(statement),
        )
    if declarations.get("generative_ai_declaration_resolved") is True:
        statement = str(policy.get("generative_ai_declaration", "")).strip()
        if not statement:
            raise ValueError("Confirmed generative-AI declaration is empty")
        ai_marker = (
            "\\section*{Declaration of generative AI and AI-assisted "
            "technologies in the manuscript preparation process}"
        )
        source = upsert_before(
            source,
            ai_marker,
            declaration_marker,
            ai_marker + "\n\n" + latex_escape(statement),
        )
    return source


def validate_r_terminal_provenance(
    provenance: dict[str, object],
) -> dict[str, str]:
    """Reject prose whose independent terminal R evidence has changed."""
    evidence = provenance.get("r_terminal_validation_evidence", {})
    expected = {
        "P4": ("complete_terminal_p4_r_validation", 11),
        "K5": ("complete_terminal_k5_r_validation", 10),
    }
    if not isinstance(evidence, dict) or set(evidence) != set(expected):
        raise ValueError("Prose provenance lacks the P4/K5 terminal R validations")
    for label, (status, minimum_count) in expected.items():
        item = evidence.get(label, {})
        if not isinstance(item, dict):
            raise ValueError(f"Invalid {label} terminal R provenance")
        path = Path(str(item.get("path", "")))
        valid = bool(
            path.is_file()
            and item.get("status") == status
            and int(item.get("check_count", 0)) >= minimum_count
            and item.get("sha256") == hashlib.sha256(path.read_bytes()).hexdigest()
        )
        if not valid:
            raise ValueError(f"{label} terminal R validation no longer matches the prose")
        record = json.loads(path.read_text(encoding="utf-8"))
        if label == "P4":
            checks = record.get("checks", {})
            valid_p4 = bool(
                record.get("backend") == "R_only"
                and record.get("terminal_mode") is True
                and record.get("status") == status
                and int(record.get("check_count", 0)) >= minimum_count
                and record.get("all_checks_passed") is True
                and isinstance(checks, dict)
                and len(checks) >= minimum_count
                and all(value is True for value in checks.values())
            )
            if not valid_p4:
                raise ValueError(
                    "P4 terminal R validation no longer matches the prose"
                )
        if label == "K5":
            summary_path = Path(str(item.get("summary_path", "")))
            classification = str(
                item.get("equal_count_direction_classification", "")
            )
            loading_shape_checks = record.get("loading_shape_checks", {})
            valid_k5 = bool(
                summary_path.is_file()
                and item.get("summary_sha256")
                == hashlib.sha256(summary_path.read_bytes()).hexdigest()
                and classification in K5_EQUAL_COUNT_CLASSIFICATIONS
                and record.get("backend") == "R_only"
                and record.get("terminal_mode") is True
                and record.get("status") == status
                and int(record.get("loading_shape_check_count", 0))
                >= minimum_count
                and record.get("all_loading_shape_checks_passed") is True
                and isinstance(loading_shape_checks, dict)
                and len(loading_shape_checks) >= minimum_count
                and all(value is True for value in loading_shape_checks.values())
                and record.get("equal_count_direction_passed") is True
                and str(
                    record.get("equal_count_direction", {}).get(
                        "classification", ""
                    )
                )
                == classification
                and str(
                    json.loads(summary_path.read_text(encoding="utf-8"))
                    .get("equal_count_direction", {})
                    .get("classification", "")
                )
                == classification
            )
            if not valid_k5:
                raise ValueError(
                    "K5 terminal direction no longer matches the prose"
                )
    scan = provenance.get("r_parameter_scan_validation_evidence", {})
    scan_path = Path(str(scan.get("path", ""))) if isinstance(scan, dict) else Path("")
    scan_valid = bool(
        isinstance(scan, dict)
        and scan_path.is_file()
        and scan.get("status") == "complete_baseline_parameter_scan_r_validation"
        and int(scan.get("case_count", 0)) == 25
        and int(scan.get("check_count", 0)) >= 18
        and scan.get("sha256") == hashlib.sha256(scan_path.read_bytes()).hexdigest()
    )
    if not scan_valid:
        raise ValueError("Baseline parameter-scan R validation no longer matches the prose")
    k5 = evidence["K5"]
    return {
        "k5_summary_sha256": str(k5["summary_sha256"]),
        "k5_equal_count_classification": str(
            k5["equal_count_direction_classification"]
        ),
    }


def validate_p4_terminal_process_provenance(
    provenance: dict[str, object], manuscript_parent: Path
) -> dict[str, str]:
    """Require the staged P4 fragments to match the terminal particle result."""
    evidence = provenance.get("p4_terminal_process_evidence", {})
    if not isinstance(evidence, dict):
        raise ValueError("Prose provenance lacks P4 terminal process evidence")
    expected_files = {
        "results_fragment": "main_high_loading_postfeed_volume_balance.tex",
        "conclusions_fragment": "main_high_loading_postfeed_mechanism_conclusion.tex",
        "abstract_fragment": "main_high_loading_postfeed_mechanism_abstract.tex",
    }
    required = {"completion", "kinematics", *expected_files}
    if not required.issubset(evidence):
        raise ValueError("P4 terminal process provenance is incomplete")
    if not (
        int(evidence.get("postfeed_particle_frame_count", -1)) == 84
        and int(evidence.get("postfeed_particle_row_count", -1)) == 2_520_000
    ):
        raise ValueError("P4 terminal process provenance has unexpected source counts")
    for label in required:
        item = evidence.get(label, {})
        path = Path(str(item.get("path", ""))) if isinstance(item, dict) else Path("")
        if not (
            path.is_file()
            and item.get("sha256") == hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError(f"P4 terminal process source changed: {label}")
    for label, filename in expected_files.items():
        staged = manuscript_parent / filename
        expected_hash = str(evidence[label]["sha256"])
        if not (
            staged.is_file()
            and hashlib.sha256(staged.read_bytes()).hexdigest() == expected_hash
        ):
            raise ValueError(f"Staged P4 manuscript fragment does not match {label}")
    return {
        "p4_kinematics_sha256": str(evidence["kinematics"]["sha256"]),
        "p4_temporal_completion_sha256": str(evidence["completion"]["sha256"]),
        **{
            f"p4_{label}_sha256": str(evidence[label]["sha256"])
            for label in expected_files
        },
    }


def latex_escape(text: str) -> str:
    """Escape repository metadata used as ordinary LaTeX text."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in text)


def render_availability_sections(config_path: Path) -> str:
    """Render honest working or confirmed public-repository statements."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    licenses = config.get("licenses", {})
    repository = config.get("repository", {})
    raw_repository = config.get("raw_data_repository", {})
    if not all(
        isinstance(item, dict)
        for item in (licenses, repository, raw_repository)
    ):
        raise ValueError(
            "Reproducibility config lacks license or repository metadata"
        )
    r_runtime = config.get("r_runtime")
    if not isinstance(r_runtime, dict) or r_runtime.get("base") != "paper_root":
        raise ValueError("Reproducibility config lacks the formal R runtime record")
    root_relative = str(r_runtime.get("root_relative_to_config", "")).strip()
    if root_relative not in {".", ".."}:
        raise ValueError("Formal R runtime root relative to config is invalid")
    paper_root = (config_path.parent / root_relative).resolve()
    requirements_path = (
        paper_root / str(r_runtime.get("requirements", ""))
    ).resolve()
    checker_path = (paper_root / str(r_runtime.get("checker", ""))).resolve()
    if not requirements_path.is_file() or not checker_path.is_file():
        raise ValueError("Formal R environment record or strict checker is missing")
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
        raise ValueError("Formal R environment record is malformed")
    r_version = latex_escape(str(requirements["tested_r_version"]))
    runtime_working = (
        f" Formal figures were generated with R {r_version} and a Cairo-capable "
        "device. The machine-readable tested environment record and strict "
        "read-only environment checker will be included in the same package."
    )
    runtime_confirmed = (
        f" Formal figures were generated with R {r_version} and a Cairo-capable "
        "device. The same repository contains the machine-readable tested "
        "environment record and strict read-only environment checker."
    )
    license_values = {
        key: str(licenses.get(key, "")).strip()
        for key in ("code", "processed_data")
    }
    repository_values = {
        key: str(repository.get(key, "")).strip()
        for key in ("platform", "identifier", "landing_page")
    }
    raw_repository_values = {
        key: str(raw_repository.get(key, "")).strip()
        for key in ("platform", "identifier", "landing_page", "access_mode")
    }
    licenses_ready = bool(licenses.get("confirmed")) and all(
        value and value != "TO_CONFIRM" for value in license_values.values()
    )
    repository_ready = bool(repository.get("confirmed")) and all(
        value and value != "TO_CONFIRM" for value in repository_values.values()
    )
    raw_repository_ready = bool(raw_repository.get("confirmed")) and all(
        value and value != "TO_CONFIRM"
        for value in raw_repository_values.values()
    )
    if repository_ready and not repository_values["landing_page"].startswith(
        ("https://", "http://")
    ):
        raise ValueError("Confirmed repository landing page must be an HTTP(S) URL")
    if raw_repository_ready and not raw_repository_values["landing_page"].startswith(
        ("https://", "http://")
    ):
        raise ValueError(
            "Confirmed raw-data repository landing page must be an HTTP(S) URL"
        )
    if len({licenses_ready, repository_ready, raw_repository_ready}) != 1:
        raise ValueError(
            "Both repository records and data/code licences must be confirmed together"
        )
    if not repository_ready:
        return (
            "\\section*{Data availability}\n\n"
            "A lightweight package containing the processed numerical tables, "
            "case manifests, numerical-verification records and a SHA-256 inventory "
            "of every paired saved DEM trajectory frame and terminal state will be "
            "deposited in a public repository before submission. The complete "
            "paired whole-system trajectory frames (historically named ``all'' and "
            "``type2'', both containing all particle types) and terminal restart "
            "files will be supplied as 58 case-level archives in that record or in a "
            "separately linked archival record. The permanent identifier(s), access "
            "route and licences are not yet assigned; this working "
            "source is therefore not submission-ready. The large files are not "
            "duplicated in the lightweight package.\n\n"
            "\\section*{Code availability}\n\n"
            "The paper-specific case-generation, verification, postprocessing and "
            "figure scripts will be released with the processed data before "
            "submission."
            + runtime_working
            + " The third-party LIGGGHTS-INL solver is not redistributed."
        )
    platform = latex_escape(repository_values["platform"])
    identifier = latex_escape(repository_values["identifier"])
    landing_page = repository_values["landing_page"]
    data_license = latex_escape(license_values["processed_data"])
    code_license = latex_escape(license_values["code"])
    raw_platform = latex_escape(raw_repository_values["platform"])
    raw_identifier = latex_escape(raw_repository_values["identifier"])
    raw_landing_page = raw_repository_values["landing_page"]
    raw_access_mode = latex_escape(raw_repository_values["access_mode"])
    same_repository_record = (
        repository_values["platform"] == raw_repository_values["platform"]
        and repository_values["identifier"] == raw_repository_values["identifier"]
        and repository_values["landing_page"]
        == raw_repository_values["landing_page"]
    )
    if same_repository_record:
        data_text = (
            "The processed numerical tables underlying the reported values and figures, "
            "case manifests, numerical-verification records, the SHA-256 inventory and "
            "the complete paired whole-system trajectory frames (historically named "
            "``all'' and ``type2'', with type 2 selected from the type column) and "
            f"terminal restart files are available in {platform} at "
            f"\\url{{{landing_page}}} (identifier: {identifier}) under the "
            f"{data_license} licence. The raw trajectories are organized as 58 "
            f"case-level archives (access: {raw_access_mode})."
        )
    else:
        data_text = (
            "The processed numerical tables underlying the reported values and figures, "
            "case manifests, numerical-verification records and a SHA-256 inventory of "
            f"every paired saved DEM trajectory frame and terminal state are publicly "
            f"available in {platform} at "
            f"\\url{{{landing_page}}} (identifier: {identifier}) under the "
            f"{data_license} licence. The complete paired whole-system trajectory frames "
            f"(historically named ``all'' and ``type2'', with type 2 selected from the "
            f"type column) and terminal restart files identified by that inventory "
            f"are available in the separate archival record {raw_platform} at "
            f"\\url{{{raw_landing_page}}} (identifier: {raw_identifier}; access: "
            f"{raw_access_mode}). The large files are not duplicated in the lightweight "
            "repository package."
        )
    return (
        "\\section*{Data availability}\n\n"
        + data_text
        + "\n\n"
        "\\section*{Code availability}\n\n"
        "The paper-specific case-generation, verification, postprocessing and "
        f"figure scripts are available in the same repository under the "
        f"{code_license} licence."
        + runtime_confirmed
        + " The third-party LIGGGHTS-INL solver is not "
        "redistributed."
    )


def verify_generated_early_seed_fragment(source_dir: Path) -> None:
    """Verify the bounded early-time paragraph and its eight evidence inputs."""
    fragment = source_dir / EARLY_SEED_FRAGMENT
    provenance = source_dir / EARLY_SEED_PROVENANCE
    if not fragment.is_file() or not provenance.is_file():
        raise FileNotFoundError(fragment if not fragment.is_file() else provenance)
    record = json.loads(provenance.read_text(encoding="utf-8"))
    if record.get("status") != "complete_bounded_prebreakthrough_mechanism":
        raise ValueError("Early-seed fragment provenance is incomplete")
    observed = hashlib.sha256(fragment.read_bytes()).hexdigest()
    if record.get("output", {}).get("sha256") != observed:
        raise ValueError("Early-seed fragment SHA-256 does not match provenance")
    inputs = record.get("inputs", {})
    if len(inputs) != 8:
        raise ValueError("Early-seed fragment provenance lacks its eight evidence tables")
    for name, item in inputs.items():
        path = Path(str(item.get("path", "")))
        expected = str(item.get("sha256", ""))
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Early-seed evidence mismatch: {name}")
    boundary = str(record.get("claim_boundary", ""))
    if "not terminal BTC uncertainty" not in boundary:
        raise ValueError("Early-seed fragment lacks its terminal-BTC interpretation bound")


def remove_internal_status_comments(text: str) -> str:
    """Remove contiguous working-status comments after final replacement.

    These warnings remain mandatory in the working source. They are removed
    only by this assembler, after every replacement component and generated
    macro file has passed the checks above.
    """
    lines = text.splitlines(keepends=True)
    markers = ("INTERNAL EVIDENCE GATE", "INTERNAL RESULT STATUS")
    for marker in markers:
        while True:
            start = next(
                (index for index, line in enumerate(lines) if marker in line),
                None,
            )
            if start is None:
                break
            if not lines[start].lstrip().startswith("%"):
                raise ValueError(f"Internal status marker is not a LaTeX comment: {marker}")
            end = start
            while end < len(lines) and lines[end].lstrip().startswith("%"):
                end += 1
            del lines[start:end]
    return "".join(lines)


def inline_local_inputs(
    text: str,
    base_dir: Path,
    *,
    excluded_names: frozenset[str] = frozenset(),
    stack: tuple[Path, ...] = (),
) -> str:
    """Inline local LaTeX inputs while retaining explicitly packaged inputs."""

    def replace(match: re.Match[str]) -> str:
        raw = match.group(1).strip()
        child = Path(raw)
        if child.suffix == "":
            child = child.with_suffix(".tex")
        if child.name in excluded_names:
            return match.group(0)
        if not child.is_absolute():
            child = base_dir / child
        child = child.resolve()
        if child in stack:
            chain = " -> ".join(str(item) for item in (*stack, child))
            raise ValueError(f"Cyclic manuscript input: {chain}")
        if not child.is_file():
            raise FileNotFoundError(child)
        return inline_local_inputs(
            child.read_text(encoding="utf-8"),
            child.parent,
            excluded_names=excluded_names,
            stack=(*stack, child),
        )

    return INPUT_RE.sub(replace, text)


def assemble(
    manuscript: Path,
    abstract: Path,
    results: Path,
    conclusions: Path,
    macros: Path,
    provenance: Path,
    prose_provenance: Path,
    reproducibility_config: Path,
    out: Path,
    submission_config: Path | None = None,
    require_early_seed_fragment: bool = False,
    out_provenance: Path | None = None,
) -> None:
    """Create a final-source candidate from fully populated audited components."""
    source = manuscript.read_text(encoding="utf-8")
    abstract_text = validate_component(abstract)
    results_text = validate_component(results)
    conclusions_text = validate_component(conclusions)
    if require_early_seed_fragment:
        if f"\\input{{{EARLY_SEED_FRAGMENT}}}" not in results_text:
            raise ValueError("Audited Results component lacks the early-seed mechanism fragment")
        verify_generated_early_seed_fragment(manuscript.parent)
    if r"\label{tab:operational-four-state}" not in results_text:
        raise ValueError("Audited Results component lacks the operational four-state table")
    macro_text = macros.read_text(encoding="utf-8")
    if "Auto-generated from audited Paper 1 evidence" not in macro_text:
        raise ValueError("Result macros are not an audited generated artifact")
    if "\\newcommand{\\RescueBaselineCases}" not in macro_text:
        raise ValueError("Audited result macros are incomplete")
    provenance_data = json.loads(provenance.read_text(encoding="utf-8"))
    macro_record = provenance_data.get("outputs", {}).get("macros", {})
    observed_macro_hash = hashlib.sha256(macros.read_bytes()).hexdigest()
    if provenance_data.get("all_predeclared_gates_passed") is not True:
        raise ValueError("Provenance does not certify all predeclared evidence gates")
    if macro_record.get("sha256") != observed_macro_hash:
        raise ValueError("Audited macro SHA-256 does not match provenance")
    if not isinstance(provenance_data.get("values"), dict) or not provenance_data["values"]:
        raise ValueError("Provenance lacks audited manuscript values")
    prose_data = json.loads(prose_provenance.read_text(encoding="utf-8"))
    if prose_data.get("all_prose_components_generated_from_audited_evidence") is not True:
        raise ValueError("Prose provenance does not certify audited generation")
    terminal_evidence = validate_r_terminal_provenance(prose_data)
    terminal_evidence.update(
        validate_p4_terminal_process_provenance(prose_data, manuscript.parent)
    )
    if prose_data.get("upstream_provenance", {}).get("sha256") != hashlib.sha256(
        provenance.read_bytes()
    ).hexdigest():
        raise ValueError("Prose provenance does not match the evidence provenance")
    for label, component in (
        ("abstract", abstract),
        ("results", results),
        ("conclusions", conclusions),
    ):
        expected = prose_data.get("outputs", {}).get(label, {}).get("sha256")
        observed = hashlib.sha256(component.read_bytes()).hexdigest()
        if expected != observed:
            raise ValueError(f"Audited {label} component SHA-256 mismatch")
    # Component hashes above bind the generated wrapper files. Expand their
    # local, separately hash-checked fragments before macro completeness is
    # evaluated, because the terminal M2 fragment defines the RescuePairwise
    # macros used by both Results and Conclusions.
    retained_inputs = frozenset({"audited_results_macros.tex"})
    abstract_text = inline_local_inputs(
        abstract_text,
        manuscript.parent,
        excluded_names=retained_inputs,
        stack=(abstract.resolve(),),
    )
    results_text = inline_local_inputs(
        results_text,
        manuscript.parent,
        excluded_names=retained_inputs,
        stack=(results.resolve(),),
    )
    conclusions_text = inline_local_inputs(
        conclusions_text,
        manuscript.parent,
        excluded_names=retained_inputs,
        stack=(conclusions.resolve(),),
    )
    referenced_macros = set(
        re.findall(r"\\(Rescue[A-Za-z0-9]+)", "\n".join(
            (abstract_text, results_text, conclusions_text)
        ))
    )
    component_defined_macros = set(
        re.findall(
            r"\\(?:newcommand|renewcommand)\s*\{\\(Rescue[A-Za-z0-9]+)\}",
            "\n".join((abstract_text, results_text, conclusions_text)),
        )
    )
    missing_macros = sorted(
        name
        for name in referenced_macros
        if (
            f"\\newcommand{{\\{name}}}" not in macro_text
            and name not in component_defined_macros
        )
    )
    if missing_macros:
        raise ValueError(f"Audited result macros lack component references: {missing_macros}")

    abstract_body = abstract_text
    if abstract_body.startswith("%"):
        abstract_body = "\n".join(
            line for line in abstract_body.splitlines() if not line.startswith("%")
        ).strip()
    source = replace_between(
        source,
        "\\begin{abstract}",
        "\\end{abstract}",
        "\\begin{abstract}\n" + abstract_body,
    )
    source = replace_between(
        source,
        "\\section{Results and discussion}",
        "\\section{Conclusion}",
        results_text,
    )
    source = replace_between(
        source,
        "\\section{Conclusion}",
        "\\section*{Data availability}",
        conclusions_text,
    )
    source = replace_between(
        source,
        "\\section*{Data availability}",
        "\\section*{CRediT authorship contribution statement}",
        render_availability_sections(reproducibility_config),
    )
    if submission_config is not None:
        confirmed_credit = render_confirmed_credit_section(submission_config)
        if confirmed_credit is not None:
            source = replace_between(
                source,
                "\\section*{CRediT authorship contribution statement}",
                "\\section*{Declaration of competing interest}",
                confirmed_credit,
            )
        source = apply_confirmed_submission_metadata(source, submission_config)
    source = remove_internal_status_comments(source)
    macro_name = "audited_results_macros.tex"
    macro_input = f"\\input{{{macro_name}}}"
    if macro_input not in source:
        marker = "\\begin{document}"
        if source.count(marker) != 1:
            raise ValueError("Manuscript lacks a unique begin-document marker")
        source = source.replace(marker, macro_input + "\n\n" + marker, 1)
    source = inline_local_inputs(
        source,
        manuscript.parent,
        excluded_names=frozenset({macro_name}),
        stack=(manuscript.resolve(),),
    )
    if "@@" in source:
        raise ValueError("Assembled manuscript still contains an unresolved placeholder")
    if "INTERNAL EVIDENCE GATE" in source:
        raise ValueError("Assembled manuscript still contains its internal evidence gate")
    if "INTERNAL RESULT STATUS" in source:
        raise ValueError("Assembled manuscript still contains its internal result status")
    if re.search(r"\\(?:iffalse|fi)(?![A-Za-z@])", source):
        raise ValueError("Assembled manuscript still contains inactive revision history")
    if source.count(r"\label{tab:operational-four-state}") != 1:
        raise ValueError("Assembled manuscript must contain one operational four-state table")
    remaining_inputs = set(INPUT_RE.findall(source))
    if remaining_inputs != {macro_name}:
        raise ValueError(f"Assembled manuscript retains unpackaged inputs: {sorted(remaining_inputs)}")
    legacy_hits = [label for label, fragment in LEGACY_FRAGMENTS.items() if fragment in source]
    if legacy_hits:
        raise ValueError(f"Assembled manuscript retains quarantined evidence: {legacy_hits}")
    source_lower = re.sub(r"\s+", " ", source).lower()
    external_references = [
        phrase
        for phrase in FORBIDDEN_EXTERNAL_EVIDENCE_REFERENCES
        if phrase in source_lower
    ]
    if external_references:
        raise ValueError(
            "Assembled manuscript delegates required evidence outside the main text: "
            f"{external_references}"
        )
    missing_benchmark_phrases = [
        phrase
        for phrase in REQUIRED_MAIN_TEXT_BENCHMARK_PHRASES
        if phrase.lower() not in source_lower
    ]
    if missing_benchmark_phrases:
        raise ValueError(
            "Assembled manuscript lacks required main-text benchmark evidence: "
            f"{missing_benchmark_phrases}"
        )
    missing_crushing_boundary = [
        phrase for phrase in REQUIRED_CRUSHING_BOUNDARY_PHRASES if phrase not in source
    ]
    if missing_crushing_boundary:
        raise ValueError(
            "Assembled manuscript lacks the crushable-DEM model boundary: "
            f"{missing_crushing_boundary}"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(source, encoding="utf-8")
    shutil.copy2(macros, out.parent / macro_name)
    if out_provenance is not None:
        out_provenance = Path(out_provenance)
        out_provenance.parent.mkdir(parents=True, exist_ok=True)
        assembly_record = {
            "status": "complete_audited_manuscript_assembly",
            "output": {
                "path": str(out.resolve()),
                "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            },
            "inputs": {
                "abstract_sha256": hashlib.sha256(abstract.read_bytes()).hexdigest(),
                "results_sha256": hashlib.sha256(results.read_bytes()).hexdigest(),
                "conclusions_sha256": hashlib.sha256(
                    conclusions.read_bytes()
                ).hexdigest(),
                "macros_sha256": observed_macro_hash,
                "evidence_provenance_sha256": hashlib.sha256(
                    provenance.read_bytes()
                ).hexdigest(),
                "prose_provenance_sha256": hashlib.sha256(
                    prose_provenance.read_bytes()
                ).hexdigest(),
                "reproducibility_config_sha256": hashlib.sha256(
                    reproducibility_config.read_bytes()
                ).hexdigest(),
                "submission_config_sha256": (
                    hashlib.sha256(submission_config.read_bytes()).hexdigest()
                    if submission_config is not None
                    else None
                ),
            },
            **terminal_evidence,
        }
        out_provenance.write_text(
            json.dumps(assembly_record, indent=2) + "\n", encoding="utf-8"
        )


def main() -> int:
    """Run strict audited manuscript assembly."""
    args = parse_args()
    assemble(
        Path(args.manuscript).resolve(),
        Path(args.abstract).resolve(),
        Path(args.results).resolve(),
        Path(args.conclusions).resolve(),
        Path(args.macros).resolve(),
        Path(args.provenance).resolve(),
        Path(args.prose_provenance).resolve(),
        Path(args.reproducibility_config).resolve(),
        Path(args.out).resolve(),
        submission_config=(
            None
            if args.submission_config is None
            else Path(args.submission_config).resolve()
        ),
        require_early_seed_fragment=True,
        out_provenance=(
            None
            if args.out_provenance is None
            else Path(args.out_provenance).resolve()
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
