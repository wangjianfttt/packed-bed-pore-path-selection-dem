#!/usr/bin/env python3
"""Build a lightweight Paper 1 reproducibility archive from terminal evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


PORTABLE_TEXT_EXTENSIONS = {
    ".csv",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".tex",
    ".yaml",
    ".yml",
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, object]:
    """Load one JSON mapping with a clear error for malformed input."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON mapping: {path}")
    return data


def assess_initial_bed_binding(
    config: dict[str, object], pairs: list[tuple[Path, Path]]
) -> dict[str, object]:
    """Match the three packaged bed files to all 58 remote inventory assignments."""
    settings = config.get("initial_bed_binding")
    if not isinstance(settings, dict) or settings.get("enabled") is not True:
        return {"enabled": False, "release_ready": True, "issues": []}
    expected_cases = int(settings.get("expected_standard_case_count", -1))
    expected_beds = int(settings.get("expected_unique_initial_bed_count", -1))
    raw_destination = Path(str(settings.get("raw_inventory_destination", "")))
    bed_destination = Path(str(settings.get("initial_bed_destination", "")))
    source_by_destination = {destination: source for source, destination in pairs}
    raw_source = source_by_destination.get(raw_destination)
    bed_sources = [
        source
        for destination, source in source_by_destination.items()
        if destination.parent == bed_destination and destination.suffix.lower() == ".data"
    ]
    if raw_source is None:
        return {
            "enabled": True,
            "release_ready": False,
            "expected_standard_case_count": expected_cases,
            "expected_unique_initial_bed_count": expected_beds,
            "packaged_initial_bed_count": len(bed_sources),
            "issues": [],
            "pending": ["terminal raw-data inventory is not available"],
        }
    issues: list[str] = []
    try:
        inventory = load_json(raw_source)
        plan = inventory.get("selection_plan")
        initial_beds = plan.get("initial_beds") if isinstance(plan, dict) else None
        if not isinstance(initial_beds, list):
            raise ValueError("terminal raw-data inventory has no initial_beds list")
        inventory_shas: set[str] = set()
        assigned_run_ids: set[str] = set()
        for bed in initial_beds:
            if not isinstance(bed, dict):
                raise ValueError("malformed initial-bed inventory record")
            digest = str(bed.get("sha256", ""))
            run_ids = bed.get("run_ids")
            if not re.fullmatch(r"[0-9a-f]{64}", digest) or not isinstance(run_ids, list):
                raise ValueError("invalid initial-bed SHA or run-ID list")
            if assigned_run_ids.intersection(map(str, run_ids)):
                raise ValueError("one standard run ID is assigned to multiple beds")
            inventory_shas.add(digest)
            assigned_run_ids.update(map(str, run_ids))
        cases = inventory.get("cases")
        if not isinstance(cases, list):
            raise ValueError("terminal raw-data inventory has no cases list")
        standard_run_ids = {
            str(case.get("run_id", ""))
            for case in cases
            if isinstance(case, dict)
            and case.get("evidence_group") != "corrected_kikuchi_bounded_profile"
        }
        if "" in standard_run_ids:
            raise ValueError("terminal raw-data inventory contains an empty run ID")
        packaged_shas = {sha256(path) for path in bed_sources}
        if len(initial_beds) != expected_beds or len(inventory_shas) != expected_beds:
            issues.append("terminal inventory does not contain the expected three unique beds")
        if len(bed_sources) != expected_beds or len(packaged_shas) != expected_beds:
            issues.append("package does not contain three unique initial-bed files")
        if len(assigned_run_ids) != expected_cases:
            issues.append("initial-bed assignments do not cover 58 unique standard run IDs")
        if len(standard_run_ids) != expected_cases:
            issues.append("terminal inventory does not contain 58 unique standard run IDs")
        if assigned_run_ids != standard_run_ids:
            issues.append("initial-bed assignments differ from the terminal standard run IDs")
        if inventory_shas != packaged_shas:
            issues.append("packaged initial-bed SHA set differs from the terminal inventory")
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        issues.append(str(error))
        inventory_shas = set()
        packaged_shas = {sha256(path) for path in bed_sources}
        assigned_run_ids = set()
        standard_run_ids = set()
    return {
        "enabled": True,
        "release_ready": not issues,
        "expected_standard_case_count": expected_cases,
        "assigned_standard_case_count": len(assigned_run_ids),
        "inventory_standard_case_count": len(standard_run_ids),
        "expected_unique_initial_bed_count": expected_beds,
        "inventory_initial_bed_count": len(inventory_shas),
        "packaged_initial_bed_count": len(packaged_shas),
        "inventory_initial_bed_sha256": sorted(inventory_shas),
        "packaged_initial_bed_sha256": sorted(packaged_shas),
        "issues": issues,
        "pending": [],
    }


def require_release_state(gate: Path, closure: Path) -> None:
    """Require complete scientific checks and all reviewer issues resolved."""
    gate_data = load_json(gate)
    closure_data = load_json(closure)
    if gate_data.get("submission_gate_passed") is not True:
        raise ValueError("The scientific submission checks are incomplete")
    if closure_data.get("all_reviewer_issues_closed") is not True:
        raise ValueError("Reviewer issues remain unresolved")


def validate_metadata(config: dict[str, object], submission: dict[str, object]) -> None:
    """Require confirmed licences, repository metadata and ordered authors."""
    licences = config.get("licenses")
    if not isinstance(licences, dict) or licences.get("confirmed") is not True:
        raise ValueError("Code and processed-data licences require confirmation")
    for key in ("code", "processed_data", "code_copyright_holder"):
        value = str(licences.get(key, "")).strip()
        if not value or value == "TO_CONFIRM":
            raise ValueError(f"Reproducibility-package licence is unresolved: {key}")
    copyright_year = str(licences.get("code_copyright_year", "")).strip()
    if not re.fullmatch(r"\d{4}", copyright_year):
        raise ValueError(
            "Reproducibility-package licence has no four-digit code copyright year"
        )
    repository = config.get("repository")
    if not isinstance(repository, dict) or repository.get("confirmed") is not True:
        raise ValueError("Public repository record requires confirmation")
    for key in ("platform", "identifier", "landing_page"):
        value = str(repository.get(key, "")).strip()
        if not value or value == "TO_CONFIRM":
            raise ValueError(f"Reproducibility-package repository is unresolved: {key}")
    if not str(repository["landing_page"]).startswith(("https://", "http://")):
        raise ValueError("Repository landing page must be an HTTP(S) URL")
    raw_repository = config.get("raw_data_repository")
    if not isinstance(raw_repository, dict) or raw_repository.get("confirmed") is not True:
        raise ValueError("Raw-data archival record requires confirmation")
    for key in ("platform", "identifier", "landing_page", "access_mode"):
        value = str(raw_repository.get(key, "")).strip()
        if not value or value == "TO_CONFIRM":
            raise ValueError(f"Raw-data archival record is unresolved: {key}")
    if not str(raw_repository["landing_page"]).startswith(("https://", "http://")):
        raise ValueError("Raw-data landing page must be an HTTP(S) URL")
    authors = config.get("authors")
    if authors != submission.get("authors"):
        raise ValueError("Reproducibility and submission author lists differ")
    paper_root_relative(config)


def paper_root_relative(config: dict[str, object]) -> Path:
    """Return the safe Paper 1 location inside the public project layout."""
    raw = str(config.get("paper_root_relative_to_project_root", "")).strip()
    relative = Path(raw)
    if not raw or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(
            "paper_root_relative_to_project_root must be a safe relative path"
        )
    return relative


def path_is_forbidden(path: Path, config: dict[str, object]) -> bool:
    """Return whether a source or destination path belongs to an excluded branch."""
    directory_parts = [part.lower() for part in path.parts[:-1]]
    terms = [str(value).lower() for value in config.get("forbidden_path_terms", [])]
    extensions = {str(value).lower() for value in config.get("forbidden_extensions", [])}
    forbidden_branch = any(
        any(
            part == term or (term.endswith("_") and part.startswith(term))
            for part in directory_parts
        )
        for term in terms
    )
    return forbidden_branch or path.suffix.lower() in extensions


def resolve_base(name: str, paper_root: Path, project_root: Path) -> Path:
    """Resolve a configured source base without accepting arbitrary roots."""
    bases = {"paper_root": paper_root, "project_root": project_root}
    try:
        return bases[name]
    except KeyError as error:
        raise ValueError(f"Unknown package source base: {name}") from error


def collect_sources(
    config: dict[str, object], paper_root: Path, project_root: Path
) -> tuple[list[tuple[Path, Path]], list[str]]:
    """Collect allowlisted source/destination pairs and report missing terminal inputs."""
    collected: list[tuple[Path, Path]] = []
    missing: list[str] = []
    for entry in config.get("required_files", []):
        base = resolve_base(str(entry["base"]), paper_root, project_root)
        source = (base / str(entry["source"])).resolve()
        destination = Path(str(entry["destination"]))
        if not source.is_file() or source.stat().st_size == 0:
            missing.append(str(source))
            continue
        collected.append((source, destination))
    for entry in config.get("include_trees", []):
        base = resolve_base(str(entry["base"]), paper_root, project_root)
        source_root = (base / str(entry["source"])).resolve()
        destination_root = Path(str(entry["destination"]))
        extensions = {str(value).lower() for value in entry.get("extensions", [])}
        exclude_globs = [str(value) for value in entry.get("exclude_globs", [])]
        if not source_root.is_dir():
            missing.append(str(source_root))
            continue
        matched = 0
        for source in sorted(source_root.rglob("*")):
            if not source.is_file() or source.stat().st_size == 0:
                continue
            if extensions and source.suffix.lower() not in extensions:
                continue
            relative = source.relative_to(source_root)
            if any(relative.match(pattern) for pattern in exclude_globs):
                continue
            collected.append((source, destination_root / relative))
            matched += 1
        if matched == 0:
            missing.append(f"{source_root}:no_matching_files")
    return collected, missing


def assess_r_runtime_coverage(
    config: dict[str, object],
    paper_root: Path,
    project_root: Path,
    pairs: Iterable[tuple[Path, Path]],
) -> dict[str, object]:
    """Bind every included R program to one tested environment record."""

    specification = config.get("r_runtime")
    if not isinstance(specification, dict):
        return {
            "enabled": False,
            "r_script_count": 0,
            "r_script_paths": [],
            "issues": [],
            "release_ready": True,
        }
    base = resolve_base(
        str(specification.get("base", "paper_root")), paper_root, project_root
    )
    script_root = (base / str(specification.get("script_root", ""))).resolve()
    requirements = (base / str(specification.get("requirements", ""))).resolve()
    checker = (base / str(specification.get("checker", ""))).resolve()
    paired = {source.resolve(): destination.as_posix() for source, destination in pairs}
    issues: list[dict[str, str]] = []

    if not script_root.is_dir():
        issues.append({"path": str(script_root), "reason": "r_script_root_missing"})
        r_scripts: list[Path] = []
    else:
        r_scripts = sorted(
            path.resolve()
            for path in script_root.rglob("*")
            if path.is_file() and path.suffix.lower() == ".r" and path.stat().st_size > 0
        )
        if not r_scripts:
            issues.append({"path": str(script_root), "reason": "no_r_scripts"})

    for path, reason in (
        (requirements, "r_requirements_not_packaged"),
        (checker, "r_checker_not_packaged"),
    ):
        if not path.is_file() or path.stat().st_size == 0:
            issues.append({"path": str(path), "reason": reason.replace("_not_packaged", "_missing")})
        elif path not in paired:
            issues.append({"path": str(path), "reason": reason})
    missing_scripts = [path for path in r_scripts if path not in paired]
    issues.extend(
        {"path": str(path), "reason": "r_script_not_packaged"}
        for path in missing_scripts
    )

    requirements_record: dict[str, object] = {}
    if requirements.is_file() and requirements.stat().st_size > 0:
        try:
            payload = load_json(requirements)
        except (OSError, json.JSONDecodeError, ValueError) as error:
            issues.append(
                {"path": str(requirements), "reason": f"invalid_r_requirements:{error}"}
            )
        else:
            packages = payload.get("packages")
            capabilities = payload.get("required_capabilities")
            if (
                payload.get("schema_version") != 1
                or not str(payload.get("tested_r_version", "")).strip()
                or not isinstance(packages, dict)
                or not packages
                or not isinstance(capabilities, list)
                or not capabilities
            ):
                issues.append(
                    {"path": str(requirements), "reason": "malformed_r_requirements"}
                )
            else:
                requirements_record = {
                    "path": paired.get(requirements, ""),
                    "sha256": sha256(requirements),
                    "tested_r_version": str(payload["tested_r_version"]),
                    "package_count": len(packages),
                    "required_capabilities": [str(value) for value in capabilities],
                }

    return {
        "enabled": True,
        "requirements": requirements_record,
        "checker_path": paired.get(checker, ""),
        "checker_sha256": sha256(checker) if checker.is_file() else "",
        "r_script_count": len(r_scripts),
        "r_script_paths": [paired[path] for path in r_scripts if path in paired],
        "issues": issues,
        "release_ready": not issues and len(r_scripts) > 0,
    }


def validate_pairs(
    pairs: Iterable[tuple[Path, Path]],
    config: dict[str, object],
    paper_root: Path,
    project_root: Path,
) -> list[tuple[Path, Path]]:
    """Reject forbidden, duplicate or escaping package-relative paths."""
    result: list[tuple[Path, Path]] = []
    seen: set[str] = set()
    for source, destination in pairs:
        if destination.is_absolute() or ".." in destination.parts:
            raise ValueError(f"Package destination escapes its root: {destination}")
        source_relative = Path(source.name)
        for root in (paper_root.resolve(), project_root.resolve()):
            try:
                source_relative = source.resolve().relative_to(root)
                break
            except ValueError:
                continue
        if path_is_forbidden(source_relative, config) or path_is_forbidden(
            destination, config
        ):
            raise ValueError(f"Forbidden reproducibility-package path: {source}")
        key = destination.as_posix().lower()
        if key in seen:
            raise ValueError(f"Duplicate package destination: {destination}")
        seen.add(key)
        result.append((source, destination))
    return result


def assess_scientific_coverage(
    config: dict[str, object],
    paper_root: Path,
    pairs: Iterable[tuple[Path, Path]],
) -> dict[str, object]:
    """Verify that every completed scientific claim retains its hashed sources."""
    specification = config.get("scientific_coverage")
    if not isinstance(specification, dict):
        return {
            "enabled": False,
            "complete_claim_count": 0,
            "completed_source_count": 0,
            "packaged_completed_source_count": 0,
            "completed_unique_source_count": 0,
            "packaged_completed_unique_source_count": 0,
            "pending_claim_ids": [],
            "source_issues": [],
            "release_ready": True,
        }

    coverage_path = (
        resolve_base(
            str(specification.get("base", "paper_root")),
            paper_root,
            paper_root,
        )
        / str(specification["source"])
    ).resolve()
    issues: list[dict[str, str]] = []
    if not coverage_path.is_file():
        issues.append(
            {
                "claim_id": "coverage",
                "path": str(coverage_path),
                "reason": "coverage_file_missing",
            }
        )
        return {
            "enabled": True,
            "complete_claim_count": 0,
            "completed_source_count": 0,
            "packaged_completed_source_count": 0,
            "completed_unique_source_count": 0,
            "packaged_completed_unique_source_count": 0,
            "pending_claim_ids": [],
            "source_issues": issues,
            "release_ready": False,
        }

    coverage = load_json(coverage_path)
    items = coverage.get("items")
    if not isinstance(items, list):
        raise ValueError(f"Scientific coverage lacks an items list: {coverage_path}")
    packaged_sources = {source.resolve() for source, _ in pairs}
    complete_claim_count = 0
    completed_source_count = 0
    packaged_completed_source_count = 0
    completed_unique_sources: set[Path] = set()
    packaged_completed_unique_sources: set[Path] = set()
    pending_claim_ids: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"Malformed scientific coverage item: {coverage_path}")
        claim_id = str(item.get("claim_id", "")).strip()
        if item.get("state") != "complete":
            pending_claim_ids.append(claim_id)
            continue
        complete_claim_count += 1
        sources = item.get("sources")
        if not isinstance(sources, list) or not sources:
            issues.append(
                {
                    "claim_id": claim_id,
                    "path": "",
                    "reason": "completed_claim_has_no_sources",
                }
            )
            continue
        for source_record in sources:
            if not isinstance(source_record, dict):
                raise ValueError(f"Malformed source for {claim_id}: {coverage_path}")
            completed_source_count += 1
            relative = Path(str(source_record.get("path", "")))
            source = (paper_root / relative).resolve()
            completed_unique_sources.add(source)
            try:
                source.relative_to(paper_root.resolve())
            except ValueError:
                issues.append(
                    {
                        "claim_id": claim_id,
                        "path": str(relative),
                        "reason": "source_escapes_paper_root",
                    }
                )
                continue
            if not source.is_file():
                issues.append(
                    {
                        "claim_id": claim_id,
                        "path": str(relative),
                        "reason": "source_missing",
                    }
                )
                continue
            expected_sha256 = str(source_record.get("sha256", "")).strip()
            if len(expected_sha256) != 64 or sha256(source) != expected_sha256:
                issues.append(
                    {
                        "claim_id": claim_id,
                        "path": str(relative),
                        "reason": "sha256_mismatch",
                    }
                )
                continue
            if source not in packaged_sources:
                issues.append(
                    {
                        "claim_id": claim_id,
                        "path": str(relative),
                        "reason": "completed_source_not_packaged",
                    }
                )
                continue
            packaged_completed_source_count += 1
            packaged_completed_unique_sources.add(source)

    require_all = specification.get("require_all_items_complete_for_release") is True
    return {
        "enabled": True,
        "complete_claim_count": complete_claim_count,
        "completed_source_count": completed_source_count,
        "packaged_completed_source_count": packaged_completed_source_count,
        "completed_unique_source_count": len(completed_unique_sources),
        "packaged_completed_unique_source_count": len(
            packaged_completed_unique_sources
        ),
        "pending_claim_ids": pending_claim_ids,
        "source_issues": issues,
        "release_ready": not issues and (not require_all or not pending_claim_ids),
    }


def assess_model_credibility_coverage(
    config: dict[str, object],
    paper_root: Path,
    project_root: Path,
    pairs: Iterable[tuple[Path, Path]],
) -> dict[str, object]:
    """Require every model-credibility source to be current and packaged."""
    specification = config.get("model_credibility_coverage")
    if not isinstance(specification, dict):
        return {
            "enabled": False,
            "component_count": 0,
            "source_count": 0,
            "packaged_source_count": 0,
            "unique_source_count": 0,
            "packaged_unique_source_count": 0,
            "source_issues": [],
            "release_ready": True,
        }
    coverage_path = (
        resolve_base(
            str(specification.get("base", "paper_root")),
            paper_root,
            project_root,
        )
        / str(specification["source"])
    ).resolve()
    issues: list[dict[str, str]] = []
    if not coverage_path.is_file():
        issues.append(
            {
                "component_id": "coverage",
                "path": str(coverage_path),
                "reason": "coverage_file_missing",
            }
        )
        return {
            "enabled": True,
            "component_count": 0,
            "source_count": 0,
            "packaged_source_count": 0,
            "unique_source_count": 0,
            "packaged_unique_source_count": 0,
            "source_issues": issues,
            "release_ready": False,
        }
    coverage = load_json(coverage_path)
    components = coverage.get("components")
    if not isinstance(components, list):
        raise ValueError(
            f"Model credibility coverage lacks a components list: {coverage_path}"
        )
    expected_count = int(specification.get("expected_component_count", 0))
    if (
        coverage.get("status") != "complete_model_credibility_coverage"
        or int(coverage.get("resolved_component_count", -1)) != expected_count
        or len(components) != expected_count
    ):
        issues.append(
            {
                "component_id": "coverage",
                "path": str(coverage_path),
                "reason": "model_credibility_coverage_incomplete",
            }
        )
    packaged_sources = {source.resolve() for source, _ in pairs}
    source_count = 0
    packaged_source_count = 0
    unique_sources: set[Path] = set()
    packaged_unique_sources: set[Path] = set()
    allowed_roots = (paper_root.resolve(), project_root.resolve())
    for component in components:
        if not isinstance(component, dict):
            raise ValueError(f"Malformed model credibility component: {coverage_path}")
        component_id = str(component.get("component_id", "")).strip()
        sources = component.get("sources")
        if not isinstance(sources, list) or not sources:
            issues.append(
                {
                    "component_id": component_id,
                    "path": "",
                    "reason": "component_has_no_sources",
                }
            )
            continue
        for source_record in sources:
            if not isinstance(source_record, dict):
                raise ValueError(
                    f"Malformed source for {component_id}: {coverage_path}"
                )
            source_count += 1
            relative = Path(str(source_record.get("path", "")))
            source = (paper_root / relative).resolve()
            unique_sources.add(source)
            if not any(
                _is_relative_to(source, allowed_root)
                for allowed_root in allowed_roots
            ):
                issues.append(
                    {
                        "component_id": component_id,
                        "path": str(relative),
                        "reason": "source_outside_project",
                    }
                )
                continue
            if not source.is_file():
                issues.append(
                    {
                        "component_id": component_id,
                        "path": str(relative),
                        "reason": "source_missing",
                    }
                )
                continue
            expected_sha256 = str(source_record.get("sha256", "")).strip()
            if len(expected_sha256) != 64 or sha256(source) != expected_sha256:
                issues.append(
                    {
                        "component_id": component_id,
                        "path": str(relative),
                        "reason": "sha256_mismatch",
                    }
                )
                continue
            if source not in packaged_sources:
                issues.append(
                    {
                        "component_id": component_id,
                        "path": str(relative),
                        "reason": "source_not_packaged",
                    }
                )
                continue
            packaged_source_count += 1
            packaged_unique_sources.add(source)
    return {
        "enabled": True,
        "component_count": len(components),
        "source_count": source_count,
        "packaged_source_count": packaged_source_count,
        "unique_source_count": len(unique_sources),
        "packaged_unique_source_count": len(packaged_unique_sources),
        "source_issues": issues,
        "release_ready": not issues,
    }


def _is_relative_to(path: Path, root: Path) -> bool:
    """Return whether path is contained by root on supported Python versions."""
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def portable_source_label(
    source: Path, paper_root: Path, project_root: Path
) -> str:
    """Return a stable non-absolute source label for the public manifest."""
    resolved = source.resolve()
    for label, root in (
        ("paper_root", paper_root.resolve()),
        ("project_root", project_root.resolve()),
    ):
        try:
            relative = resolved.relative_to(root)
        except ValueError:
            continue
        return f"{label}/{relative.as_posix()}"
    raise ValueError(f"Package source lies outside the project: {source}")


def copy_portable_source(
    source: Path,
    target: Path,
    paper_root: Path,
    project_root: Path,
) -> str:
    """Copy one source while replacing private local roots in text files."""
    if source.suffix.lower() not in PORTABLE_TEXT_EXTENSIONS:
        shutil.copy2(source, target)
        return "none"
    try:
        text = source.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        shutil.copy2(source, target)
        return "none"
    portable, transformation = portable_text(
        text, source, paper_root, project_root
    )
    if transformation == "none":
        shutil.copy2(source, target)
        return transformation
    target.write_text(portable, encoding="utf-8")
    shutil.copystat(source, target)
    return transformation


def portable_text(
    text: str,
    source: Path,
    paper_root: Path,
    project_root: Path,
) -> tuple[str, str]:
    """Replace known private roots and reject any remaining macOS home path."""
    replacements = (
        (str(paper_root.resolve()), "PAPER_ROOT"),
        (str(project_root.resolve()), "PROJECT_ROOT"),
        (str(Path.home().resolve()), "USER_HOME"),
    )
    portable = text
    applied: list[str] = []
    for private_root, token in replacements:
        if private_root in portable:
            portable = portable.replace(private_root, token)
            applied.append(token)
    if re.search(r"/Users/[A-Za-z0-9][A-Za-z0-9._-]*/", portable):
        raise ValueError(
            f"Public reproducibility file retains a private macOS path: {source}"
        )
    if not applied:
        return portable, "none"
    return portable, "replace_private_roots:" + ",".join(applied)


def assess_portable_content(
    pairs: Iterable[tuple[Path, Path]],
    paper_root: Path,
    project_root: Path,
) -> dict[str, object]:
    """Check that candidate public text can be stripped of private Mac roots."""
    transformed_files = 0
    checked_text_files = 0
    issues: list[dict[str, str]] = []
    for source, destination in pairs:
        if source.suffix.lower() not in PORTABLE_TEXT_EXTENSIONS:
            continue
        try:
            text = source.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        checked_text_files += 1
        try:
            _, transformation = portable_text(
                text, source, paper_root, project_root
            )
        except ValueError as error:
            issues.append(
                {
                    "source": str(source),
                    "destination": destination.as_posix(),
                    "reason": str(error),
                }
            )
            continue
        if transformation != "none":
            transformed_files += 1
    return {
        "checked_text_file_count": checked_text_files,
        "transformed_file_count": transformed_files,
        "issues": issues,
        "release_ready": not issues,
    }


def assess_restore_layout(
    config: dict[str, object],
    pairs: Iterable[tuple[Path, Path]],
    paper_root: Path,
    project_root: Path,
) -> dict[str, object]:
    """Check that every public source has one safe restored project location."""
    paper_relative = paper_root_relative(config)
    targets: dict[str, str] = {}
    issues: list[dict[str, str]] = []
    source_count = 0
    for source, destination in pairs:
        source_count += 1
        try:
            label = portable_source_label(source, paper_root, project_root)
        except ValueError:
            issues.append(
                {
                    "source": str(source),
                    "destination": destination.as_posix(),
                    "reason": "source_outside_project",
                }
            )
            continue
        scope, relative_raw = label.split("/", 1)
        relative = Path(relative_raw)
        if relative.is_absolute() or ".." in relative.parts:
            issues.append(
                {
                    "source": label,
                    "destination": destination.as_posix(),
                    "reason": "unsafe_source_relative_path",
                }
            )
            continue
        target = (
            paper_relative / relative
            if scope == "paper_root"
            else relative
        ).as_posix()
        previous = targets.get(target)
        if previous is not None:
            issues.append(
                {
                    "source": label,
                    "destination": destination.as_posix(),
                    "reason": "duplicate_restore_target",
                    "target": target,
                    "previous_source": previous,
                }
            )
            continue
        targets[target] = label
    return {
        "source_file_count": source_count,
        "unique_restore_target_count": len(targets),
        "paper_root_relative_to_project_root": paper_relative.as_posix(),
        "issues": issues,
        "release_ready": not issues and len(targets) == source_count,
    }


def write_manifest(
    root: Path,
    sources: dict[str, dict[str, str]],
    r_runtime: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    """Write CSV and JSON inventories for every copied and generated file."""
    rows: list[dict[str, object]] = []
    excluded = {"manifest.csv", "manifest.json", "SHA256SUMS.txt"}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative in excluded:
            continue
        provenance = sources.get(relative)
        rows.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
                "source": (
                    provenance["source"] if provenance is not None else "generated"
                ),
                "source_sha256": (
                    provenance["source_sha256"]
                    if provenance is not None
                    else ""
                ),
                "content_transformation": (
                    provenance["content_transformation"]
                    if provenance is not None
                    else "generated"
                ),
            }
        )
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "path",
                "size_bytes",
                "sha256",
                "source",
                "source_sha256",
                "content_transformation",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "r_runtime": r_runtime or {"enabled": False},
                "files": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    checksum_rows = rows + [
        {
            "path": name,
            "sha256": sha256(root / name),
        }
        for name in ("manifest.csv", "manifest.json")
    ]
    (root / "SHA256SUMS.txt").write_text(
        "".join(f"{row['sha256']}  {row['path']}\n" for row in checksum_rows),
        encoding="utf-8",
    )
    return rows


def readme_text(config: dict[str, object]) -> str:
    """Return a package description with explicit reproducibility levels."""
    authors = ", ".join(str(value) for value in config["authors"])
    licences = config["licenses"]
    repository = config["repository"]
    raw_repository = config["raw_data_repository"]
    same_repository_record = all(
        str(repository.get(key, "")).strip()
        == str(raw_repository.get(key, "")).strip()
        for key in ("platform", "identifier", "landing_page")
    )
    if same_repository_record:
        raw_scope_text = (
            "through 58 case-level archives in the same persistent record "
            "named below."
        )
        raw_record_heading = "Raw-trajectory access in the same record"
    else:
        raw_scope_text = (
            "through the separately linked raw-trajectory record named below."
        )
        raw_record_heading = "Linked raw-trajectory record"
    return f"""# Paper 1 reproducibility package

## Study

{config['title']}

Authors: {authors}

This lightweight archive contains the final DEM configurations, analysis
scripts, processed tables, figure source files, numerical checks and manuscript
provenance used for Paper 1. It contains no separate supplementary manuscript.
The scientific methods and interpretation remain in the main article.

## Start here

Run the self-contained integrity check from the package root:

```bash
python3 verify_package.py
```

The command recalculates the size and SHA-256 of every file listed in
`manifest.json`. It also checks that the scientific-coverage record reports
all 14 claim groups complete and that all 15 model-credibility components are
resolved.

Check the R plotting environment recorded for the formal figures:

```bash
Rscript scripts/check_r_runtime_requirements.R configs/r_runtime_requirements.json --strict
```

Strict mode requires the exact tested R and package versions used for
hash-level figure reproduction. Omitting `--strict` checks package and Cairo
availability without requiring identical versions.

To reconstruct the source-relative project layout used by the included scripts:

```bash
python3 restore_source_layout.py --out restored
```

This creates `restored/project_root/` and places every packaged source at the
`paper_root/...` or `project_root/...` location recorded in `manifest.json`.
It refuses a nonempty output directory and rechecks every copied SHA-256.

## Scope

The principal model uses a frozen packed-bed skeleton and prescribed one-way
Stokes drag. The archive supports reproduction of the reported postprocessing
and figures; it does not turn the model into a resolved gas-solid calculation
or experimental validation of absolute breakthrough.

Large LIGGGHTS dump and restart files are not duplicated in this lightweight
archive. The raw-data inventory retains the identity of every paired saved
whole-system/fine-particle frame and terminal restart, and the files are supplied
{raw_scope_text}

The accepted B401, B501 and B601 packed-bed data files are included under
`raw_data/initial_beds/`. In the final inventory,
`selection_plan.initial_beds` maps each of the 58 standard run IDs to one exact
bed path and SHA-256. Every standard case requires a paired whole-system `all`
and fine-particle `type2` sequence from its first saved frame through the
declared target step, together with the terminal restart.

## What can be reproduced

- **Directly verifiable here:** processed numerical tables, final figures,
  manuscript provenance, numerical checks and all file identities.
- **Source-level regeneration:** the exact paper-specific analysis and plotting
  scripts are included. Python and shell programs prepare the numerical tables
  and provenance records; the included R programs generate the formal paper
  figures. They retain their project-relative input conventions; use
  `manifest.json` to restore the recorded source layout before rerunning a
  complete figure pipeline.
- **Reanalysis of the original trajectories:** requires the complete paired
  saved `all` and `type2` sequences and terminal restart files identified in
  `raw_data/raw_data_inventory.json`; they are supplied as the case-level
  archives described by the raw-trajectory access metadata below.
- **New DEM execution from the accepted initial state:** uses the included case
  inputs and three packed-bed data files, plus a compatible third-party
  LIGGGHTS-INL build obtained independently. The original standard and Kikuchi
  executable SHA-256 identities, the unreported upstream Git commit and the
  excluded candidate build are documented in
  `verification/numerical_and_source_checks/solver_runtime_environment.json`.
  The solver executable is not distributed in this archive, so the lightweight
  archive alone is not a turnkey DEM rerun bundle.

## Licences

- Code: {licences['code']}
- Processed data and documentation: {licences['processed_data']}

Literature-derived benchmark values remain tied to their source citations;
the package does not relicense the underlying articles or figures. See
`LICENSES.md` for the exact scopes and included licence text.

## Persistent record

- Repository: {repository['platform']}
- Identifier: {repository['identifier']}
- Landing page: {repository['landing_page']}

## {raw_record_heading}

- Repository: {raw_repository['platform']}
- Identifier: {raw_repository['identifier']}
- Landing page: {raw_repository['landing_page']}
- Access mode: {raw_repository['access_mode']}

Use `manifest.csv` or `manifest.json` for source paths, file sizes and SHA-256
digests. Text records that originally contained an author-machine path use
`PAPER_ROOT`, `PROJECT_ROOT` or `USER_HOME` tokens in the public copy. The
manifest retains both the original source SHA-256 and the public-copy SHA-256,
and records whether this path-only transformation was applied.
`SHA256SUMS.txt` can be used for an independent integrity check.
Use `CITATION.cff` to cite this record. `LICENSES.md` defines which licence
applies to code and which applies to processed data and documentation.
"""


def _yaml_scalar(value: object) -> str:
    """Return one JSON-quoted scalar, which is also valid YAML."""
    return json.dumps(str(value), ensure_ascii=False)


def _citation_author(name: object) -> tuple[str, str]:
    """Split a romanized full name into given and family names."""
    parts = str(name).strip().split()
    if len(parts) < 2:
        raise ValueError(f"Citation author requires given and family names: {name}")
    return " ".join(parts[:-1]), parts[-1]


def citation_cff_text(config: dict[str, object]) -> str:
    """Return a repository-bound CFF citation record."""
    repository = config["repository"]
    identifier = str(repository["identifier"]).strip()
    lines = [
        "cff-version: 1.2.0",
        "message: "
        + _yaml_scalar(
            "If you use these data or scripts, please cite the associated article and this archive."
        ),
        "type: dataset",
        f"title: {_yaml_scalar(config['title'])}",
        f"version: {_yaml_scalar(config['version'])}",
        f"url: {_yaml_scalar(repository['landing_page'])}",
        "authors:",
    ]
    for name in config["authors"]:
        given, family = _citation_author(name)
        lines.extend(
            [
                f"  - family-names: {_yaml_scalar(family)}",
                f"    given-names: {_yaml_scalar(given)}",
            ]
        )
    if re.fullmatch(r"10\.\d{4,9}/\S+", identifier):
        lines.append(f"doi: {_yaml_scalar(identifier)}")
    lines.append("")
    return "\n".join(lines)


def licenses_text(config: dict[str, object]) -> str:
    """Return licence texts and separate author-generated from third-party work."""
    licences = config["licenses"]
    code = str(licences["code"]).strip()
    processed_data = str(licences["processed_data"]).strip()
    holder = str(licences["code_copyright_holder"]).strip()
    year = str(licences["code_copyright_year"]).strip()
    text = f"""# Licence scope

- Files under `scripts/` are released under **{code}**.
- Processed data, tables, figures, configuration records, documentation and
  package metadata created by the authors are released under
  **{processed_data}**.
- Benchmark values derived from published literature retain their source
  citations. The authors claim no rights over the underlying articles or
  figures; those source works remain subject to their publishers' terms.
- The LIGGGHTS-INL executable and third-party literature are not redistributed
  and remain under their respective upstream terms.
"""
    if code.upper() == "MIT":
        text += f"""

## MIT License for research software

Copyright (c) {year} {holder}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
    else:
        text += "\nThe complete code-licence terms are supplied by the named licence.\n"

    if processed_data.upper().replace("-", " ") == "CC BY 4.0":
        text += """

## CC BY 4.0 for author-generated processed material

The author-generated processed data and documentation named above are licensed
under the Creative Commons Attribution 4.0 International licence:
https://creativecommons.org/licenses/by/4.0/

Reuse must give appropriate credit, provide a link to the licence, and indicate
whether changes were made. This licence does not override the separate terms
of the cited literature-derived source works described above.
"""
    else:
        text += (
            "\nThe complete processed-data licence terms are supplied by the "
            "named licence.\n"
        )

    return text


def deposit_metadata(config: dict[str, object]) -> dict[str, object]:
    """Return platform-neutral metadata for a public data/software deposit."""
    repository = config["repository"]
    return {
        "schema_version": 1,
        "resource_type": "dataset_and_research_software",
        "title": config["title"],
        "version": config["version"],
        "creators": [
            {
                "name": str(name),
                "given_name": _citation_author(name)[0],
                "family_name": _citation_author(name)[1],
            }
            for name in config["authors"]
        ],
        "keywords": config["keywords"],
        "description": (
            "Processed DEM evidence, analysis scripts, numerical checks, "
            "figure sources and manuscript provenance for the associated article."
        ),
        "licenses": {
            "research_software": config["licenses"]["code"],
            "processed_data_and_documentation": config["licenses"]["processed_data"],
        },
        "repository": repository,
        "raw_data_repository": config["raw_data_repository"],
    }


def verifier_text() -> str:
    """Return a dependency-free verifier embedded in the public package."""
    return '''#!/usr/bin/env python3
"""Verify packaged files and the declared scientific-completion records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows = manifest.get("files", [])
    issues = []
    listed = {str(row.get("path", "")) for row in rows}
    expected_paths = listed | {"manifest.csv", "manifest.json", "SHA256SUMS.txt"}
    actual_paths = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    for path in sorted(actual_paths - expected_paths):
        issues.append({"path": path, "reason": "unlisted_file"})
    for path in sorted(expected_paths - actual_paths):
        issues.append({"path": path, "reason": "missing"})
    for row in rows:
        path = root / str(row.get("path", ""))
        if not path.is_file():
            continue
        if path.stat().st_size != int(row.get("size_bytes", -1)):
            issues.append({"path": row["path"], "reason": "size_mismatch"})
            continue
        if sha256(path) != str(row.get("sha256", "")):
            issues.append({"path": row["path"], "reason": "sha256_mismatch"})

    sums_path = root / "SHA256SUMS.txt"
    if sums_path.is_file():
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            expected, separator, relative = line.partition("  ")
            path = root / relative
            if (
                not separator
                or len(expected) != 64
                or not path.is_file()
                or sha256(path) != expected
            ):
                issues.append(
                    {
                        "path": relative or "SHA256SUMS.txt",
                        "reason": "checksum_list_mismatch",
                    }
                )

    r_runtime = manifest.get("r_runtime", {})
    if isinstance(r_runtime, dict) and r_runtime.get("enabled") is True:
        declared_scripts = {
            str(value) for value in r_runtime.get("r_script_paths", [])
        }
        listed_r_scripts = {
            path for path in listed if Path(path).suffix.lower() == ".r"
        }
        actual_r_scripts = {
            path for path in actual_paths if Path(path).suffix.lower() == ".r"
        }
        if (
            not declared_scripts
            or declared_scripts != listed_r_scripts
            or declared_scripts != actual_r_scripts
            or len(declared_scripts) != int(r_runtime.get("r_script_count", -1))
        ):
            issues.append(
                {"path": "manifest.json", "reason": "r_script_set_incomplete"}
            )
        checker_path = str(r_runtime.get("checker_path", ""))
        requirements_record = r_runtime.get("requirements", {})
        requirements_path = str(
            requirements_record.get("path", "")
            if isinstance(requirements_record, dict)
            else ""
        )
        for path, reason in (
            (checker_path, "r_checker_missing"),
            (requirements_path, "r_requirements_missing"),
        ):
            if not path or path not in listed or not (root / path).is_file():
                issues.append({"path": path or "manifest.json", "reason": reason})
        if requirements_path and (root / requirements_path).is_file():
            try:
                requirements = json.loads(
                    (root / requirements_path).read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                issues.append(
                    {"path": requirements_path, "reason": "r_requirements_invalid"}
                )
            else:
                packages = requirements.get("packages", {})
                capabilities = requirements.get("required_capabilities", [])
                if (
                    requirements.get("schema_version") != 1
                    or str(requirements.get("tested_r_version", ""))
                    != str(requirements_record.get("tested_r_version", ""))
                    or not isinstance(packages, dict)
                    or len(packages)
                    != int(requirements_record.get("package_count", -1))
                    or not isinstance(capabilities, list)
                    or [str(value) for value in capabilities]
                    != requirements_record.get("required_capabilities")
                ):
                    issues.append(
                        {
                            "path": requirements_path,
                            "reason": "r_requirements_manifest_mismatch",
                        }
                    )

    science_path = root / "verification/scientific_evidence_coverage.json"
    if science_path.is_file():
        science = json.loads(science_path.read_text(encoding="utf-8"))
        if (
            int(science.get("item_count", -1)) != 14
            or int(science.get("complete_item_count", -1)) != 14
            or science.get("pending_claim_ids") not in ([], None)
        ):
            issues.append(
                {
                    "path": "verification/scientific_evidence_coverage.json",
                    "reason": "scientific_coverage_incomplete",
                }
            )

    credibility_path = root / "verification/model_credibility_coverage.json"
    if credibility_path.is_file():
        credibility = json.loads(credibility_path.read_text(encoding="utf-8"))
        if (
            int(credibility.get("resolved_component_count", -1)) != 15
            or credibility.get("status") != "complete_model_credibility_coverage"
        ):
            issues.append(
                {
                    "path": "verification/model_credibility_coverage.json",
                    "reason": "model_credibility_incomplete",
                }
            )

    result = {
        "status": "passed" if not issues else "failed",
        "checked_file_count": len(rows),
        "r_runtime_checked": bool(
            isinstance(r_runtime, dict) and r_runtime.get("enabled") is True
        ),
        "issues": issues,
    }
    print(json.dumps(result, indent=2))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def restore_layout_text(config: dict[str, object]) -> str:
    """Return a dependency-free tool that reconstructs project-relative paths."""
    relative = paper_root_relative(config).as_posix()
    return f'''#!/usr/bin/env python3
"""Restore packaged source files to their recorded project-relative layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


PAPER_ROOT_RELATIVE = Path({json.dumps(relative)})


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(raw: str) -> Path:
    relative = Path(raw)
    if not raw or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe manifest source path: {{raw}}")
    return relative


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    package = Path(__file__).resolve().parent
    output = args.out.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Restore output directory is not empty: {{output}}")
    project_root = output / "project_root"
    paper_root = project_root / PAPER_ROOT_RELATIVE
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    targets = set()
    copied = 0
    for row in manifest.get("files", []):
        source_label = str(row.get("source", ""))
        if source_label == "generated":
            continue
        if source_label.startswith("paper_root/"):
            relative = safe_relative(source_label.removeprefix("paper_root/"))
            target = paper_root / relative
        elif source_label.startswith("project_root/"):
            relative = safe_relative(source_label.removeprefix("project_root/"))
            target = project_root / relative
        else:
            raise ValueError(f"Unknown manifest source scope: {{source_label}}")
        target_key = target.resolve()
        if target_key in targets:
            raise ValueError(f"Duplicate restored source target: {{target}}")
        targets.add(target_key)
        packaged = package / safe_relative(str(row.get("path", "")))
        expected = str(row.get("sha256", ""))
        if not packaged.is_file() or sha256(packaged) != expected:
            raise ValueError(f"Packaged source changed before restore: {{packaged}}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(packaged, target)
        if sha256(target) != expected:
            raise ValueError(f"Restored source hash mismatch: {{target}}")
        copied += 1
    print(
        json.dumps(
            {{
                "status": "restored",
                "copied_source_count": copied,
                "project_root": str(project_root),
                "paper_root": str(paper_root),
            }},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_package(
    config_path: Path,
    submission_config_path: Path,
    gate: Path,
    closure: Path,
    paper_root: Path,
    project_root: Path,
    out_dir: Path,
    archive: Path,
) -> dict[str, object]:
    """Validate, stage and atomically publish the lightweight archive."""
    require_release_state(gate, closure)
    config = load_json(config_path)
    submission = load_json(submission_config_path)
    validate_metadata(config, submission)
    pairs, missing = collect_sources(config, paper_root.resolve(), project_root.resolve())
    if missing:
        raise ValueError(f"Terminal package inputs are missing: {missing}")
    pairs = validate_pairs(pairs, config, paper_root, project_root)
    r_runtime = assess_r_runtime_coverage(
        config, paper_root.resolve(), project_root.resolve(), pairs
    )
    if r_runtime["release_ready"] is not True:
        raise ValueError(
            "R runtime or formal figure scripts are not reproducibly packaged: "
            f"{r_runtime['issues']}"
        )
    scientific_coverage = assess_scientific_coverage(config, paper_root, pairs)
    if scientific_coverage["source_issues"]:
        raise ValueError(
            "Completed scientific sources are not reproducibly packaged: "
            f"{scientific_coverage['source_issues']}"
        )
    if scientific_coverage["release_ready"] is not True:
        raise ValueError(
            "Scientific evidence remains incomplete: "
            f"{scientific_coverage['pending_claim_ids']}"
        )
    model_credibility_coverage = assess_model_credibility_coverage(
        config, paper_root, project_root, pairs
    )
    if model_credibility_coverage["source_issues"]:
        raise ValueError(
            "Model-credibility sources are not reproducibly packaged: "
            f"{model_credibility_coverage['source_issues']}"
        )
    portable_content = assess_portable_content(
        pairs, paper_root, project_root
    )
    if portable_content["issues"]:
        raise ValueError(
            "Public reproducibility files retain private local paths: "
            f"{portable_content['issues']}"
        )
    restore_layout = assess_restore_layout(
        config, pairs, paper_root, project_root
    )
    if restore_layout["issues"]:
        raise ValueError(
            "Public sources cannot be restored to one project layout: "
            f"{restore_layout['issues']}"
        )
    initial_bed_binding = assess_initial_bed_binding(config, pairs)
    if initial_bed_binding["release_ready"] is not True:
        raise ValueError(
            "Packaged initial beds do not match the terminal inventory: "
            f"{initial_bed_binding.get('issues') or initial_bed_binding.get('pending')}"
        )
    with tempfile.TemporaryDirectory(prefix="paper1_reproducibility_") as temporary:
        stage = Path(temporary) / str(config["package_name"])
        stage.mkdir(parents=True)
        sources: dict[str, dict[str, str]] = {}
        for source, destination in pairs:
            target = stage / destination
            target.parent.mkdir(parents=True, exist_ok=True)
            source_hash = sha256(source)
            transformation = copy_portable_source(
                source, target, paper_root, project_root
            )
            sources[destination.as_posix()] = {
                "source": portable_source_label(
                    source, paper_root, project_root
                ),
                "source_sha256": source_hash,
                "content_transformation": transformation,
            }
        (stage / "README.md").write_text(readme_text(config), encoding="utf-8")
        (stage / "CITATION.cff").write_text(
            citation_cff_text(config), encoding="utf-8"
        )
        (stage / "LICENSES.md").write_text(
            licenses_text(config), encoding="utf-8"
        )
        (stage / "deposit_metadata.json").write_text(
            json.dumps(deposit_metadata(config), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        verifier = stage / "verify_package.py"
        verifier.write_text(verifier_text(), encoding="utf-8")
        verifier.chmod(0o755)
        restorer = stage / "restore_source_layout.py"
        restorer.write_text(restore_layout_text(config), encoding="utf-8")
        restorer.chmod(0o755)
        metadata = {
            "schema_version": 1,
            "package_name": config["package_name"],
            "version": config["version"],
            "title": config["title"],
            "authors": config["authors"],
            "keywords": config["keywords"],
            "licenses": config["licenses"],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "repository": config["repository"],
            "raw_data_repository": config["raw_data_repository"],
            "raw_data_policy": "Large DEM dumps and restart files are inventoried here and supplied through the separately identified archival record.",
            "path_policy": (
                "Private author-machine roots in text files are replaced by "
                "PAPER_ROOT, PROJECT_ROOT or USER_HOME; both source and public-copy "
                "SHA-256 values are retained in the manifest."
            ),
            "restore_layout": restore_layout,
            "r_runtime": r_runtime,
            "initial_bed_binding": initial_bed_binding,
        }
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        rows = write_manifest(stage, sources, r_runtime)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(stage, out_dir)
        archive.parent.mkdir(parents=True, exist_ok=True)
        temporary_zip = archive.with_suffix(archive.suffix + ".tmp")
        if temporary_zip.exists():
            temporary_zip.unlink()
        with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(item for item in out_dir.rglob("*") if item.is_file()):
                bundle.write(path, Path(out_dir.name) / path.relative_to(out_dir))
        os.replace(temporary_zip, archive)
    return {
        "status": "complete",
        "file_count": len(rows) + 3,
        "package_directory": str(out_dir),
        "archive": str(archive),
        "archive_sha256": sha256(archive),
    }


def check_status(
    config_path: Path, paper_root: Path, project_root: Path, out: Path
) -> dict[str, object]:
    """Report missing terminal inputs without releasing a package."""
    config = load_json(config_path)
    pairs, missing = collect_sources(config, paper_root.resolve(), project_root.resolve())
    forbidden: list[str] = []
    validated_pairs = pairs
    try:
        validated_pairs = validate_pairs(pairs, config, paper_root, project_root)
    except ValueError as error:
        forbidden.append(str(error))
    scientific_coverage = assess_scientific_coverage(
        config, paper_root.resolve(), validated_pairs
    )
    r_runtime = assess_r_runtime_coverage(
        config,
        paper_root.resolve(),
        project_root.resolve(),
        validated_pairs,
    )
    model_credibility_coverage = assess_model_credibility_coverage(
        config,
        paper_root.resolve(),
        project_root.resolve(),
        validated_pairs,
    )
    portable_content = assess_portable_content(
        validated_pairs,
        paper_root.resolve(),
        project_root.resolve(),
    )
    restore_layout = assess_restore_layout(
        config,
        validated_pairs,
        paper_root.resolve(),
        project_root.resolve(),
    )
    initial_bed_binding = assess_initial_bed_binding(config, validated_pairs)
    licences = config.get("licenses", {})
    unresolved_licence_fields = [
        key
        for key in ("code", "processed_data", "code_copyright_holder")
        if not str(licences.get(key, "")).strip()
        or str(licences.get(key, "")).strip() == "TO_CONFIRM"
    ]
    if not re.fullmatch(
        r"\d{4}", str(licences.get("code_copyright_year", "")).strip()
    ):
        unresolved_licence_fields.append("code_copyright_year")
    licences_ready = (
        licences.get("confirmed") is True and not unresolved_licence_fields
    )
    repository = config.get("repository", {})
    unresolved_repository_fields = [
        key
        for key in ("platform", "identifier", "landing_page")
        if not str(repository.get(key, "")).strip()
        or str(repository.get(key, "")).strip() == "TO_CONFIRM"
    ]
    repository_ready = bool(repository.get("confirmed")) and not unresolved_repository_fields
    raw_repository = config.get("raw_data_repository", {})
    unresolved_raw_repository_fields = [
        key
        for key in ("platform", "identifier", "landing_page", "access_mode")
        if not str(raw_repository.get(key, "")).strip()
        or str(raw_repository.get(key, "")).strip() == "TO_CONFIRM"
    ]
    raw_repository_ready = bool(raw_repository.get("confirmed")) and not unresolved_raw_repository_fields
    candidate_bytes = sum(source.stat().st_size for source, _ in validated_pairs)
    result = {
        "status": (
            "ready"
            if (
                not missing
                and not forbidden
                and licences_ready
                and repository_ready
                and raw_repository_ready
                and r_runtime["release_ready"] is True
                and scientific_coverage["release_ready"] is True
                and model_credibility_coverage["release_ready"] is True
                and portable_content["release_ready"] is True
                and restore_layout["release_ready"] is True
                and initial_bed_binding["release_ready"] is True
            )
            else "pending"
        ),
        "candidate_file_count": len(validated_pairs),
        "candidate_bytes": candidate_bytes,
        "candidate_size_mib": round(candidate_bytes / (1024 * 1024), 3),
        "missing_inputs": missing,
        "forbidden_inputs": forbidden,
        "licenses_confirmed": licences_ready,
        "unresolved_license_fields": unresolved_licence_fields,
        "repository_confirmed": repository_ready,
        "unresolved_repository_fields": unresolved_repository_fields,
        "raw_data_repository_confirmed": raw_repository_ready,
        "unresolved_raw_data_repository_fields": unresolved_raw_repository_fields,
        "r_runtime": r_runtime,
        "scientific_coverage": scientific_coverage,
        "model_credibility_coverage": model_credibility_coverage,
        "portable_content": portable_content,
        "restore_layout": restore_layout,
        "initial_bed_binding": initial_bed_binding,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    """Parse package-build or non-releasing status arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--submission-config", type=Path)
    parser.add_argument("--submission-gate", type=Path)
    parser.add_argument("--reviewer-closure", type=Path)
    parser.add_argument("--paper-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--status-out", type=Path)
    return parser.parse_args()


def main() -> int:
    """Run a status check or build the release package."""
    args = parse_args()
    if args.check_only:
        if args.status_out is None:
            raise ValueError("--status-out is required with --check-only")
        result = check_status(args.config, args.paper_root, args.project_root, args.status_out)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "ready" else 2
    required = {
        "submission_config": args.submission_config,
        "submission_gate": args.submission_gate,
        "reviewer_closure": args.reviewer_closure,
        "out_dir": args.out_dir,
        "archive": args.archive,
    }
    missing_args = [name for name, value in required.items() if value is None]
    if missing_args:
        raise ValueError(f"Package build lacks arguments: {missing_args}")
    result = build_package(
        args.config,
        args.submission_config,
        args.submission_gate,
        args.reviewer_closure,
        args.paper_root,
        args.project_root,
        args.out_dir,
        args.archive,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
