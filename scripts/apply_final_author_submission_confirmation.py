#!/usr/bin/env python3
"""Validate and atomically apply one Paper 1 author-confirmation record."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any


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
AUTHOR_DECLARATIONS = (
    "credit_roles_resolved",
    "corresponding_author_contact_resolved",
    "affiliation_postal_addresses_resolved",
    "funding_acknowledgements_resolved",
    "generative_ai_declaration_resolved",
    "research_process_ai_methods_disclosure_resolved",
    "competing_interests_document_confirmed",
    "original_work_confirmed",
    "all_authors_approved",
    "not_under_consideration_elsewhere",
)
UNRESOLVED = {"", "TO_CONFIRM"}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def unresolved(value: object) -> bool:
    return value is None or (isinstance(value, str) and value.strip() in UNRESOLVED)


def source_record(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def validate(
    confirmation: dict[str, Any],
    submission: dict[str, Any],
    reproducibility: dict[str, Any],
) -> list[str]:
    """Return every unresolved or inconsistent author-confirmation field."""

    issues: list[str] = []
    if confirmation.get("schema_version") != 1:
        issues.append("schema_version must be 1")
    if confirmation.get("status") != "author_confirmed":
        issues.append("status must be author_confirmed")
    approval = confirmation.get("confirmation", {})
    if not isinstance(approval, dict):
        issues.append("confirmation must be an object")
    else:
        if unresolved(approval.get("confirmed_by")):
            issues.append("confirmation.confirmed_by is unresolved")
        raw_time = approval.get("confirmed_at")
        if unresolved(raw_time):
            issues.append("confirmation.confirmed_at is unresolved")
        else:
            try:
                datetime.fromisoformat(str(raw_time).replace("Z", "+00:00"))
            except ValueError:
                issues.append("confirmation.confirmed_at is not ISO-8601")

    incoming = confirmation.get("submission", {})
    if not isinstance(incoming, dict):
        return issues + ["submission confirmation must be an object"]
    affiliations = incoming.get("affiliations")
    expected_affiliations = submission.get("affiliations", [])
    if not isinstance(affiliations, list) or len(affiliations) != len(expected_affiliations):
        issues.append("submission.affiliations count is inconsistent")
    else:
        indices = [item.get("index") if isinstance(item, dict) else None for item in affiliations]
        if indices != list(range(1, len(expected_affiliations) + 1)):
            issues.append("submission.affiliations indices/order are inconsistent")
        for item in affiliations:
            if not isinstance(item, dict) or unresolved(item.get("full_postal_address")):
                issues.append("an affiliation full_postal_address is unresolved")

    contact = incoming.get("corresponding_author", {})
    expected_contact = submission.get("corresponding_author", {})
    if not isinstance(contact, dict):
        issues.append("submission.corresponding_author must be an object")
    else:
        if contact.get("name") != expected_contact.get("name"):
            issues.append("corresponding-author name changed")
        for key in ("email", "full_postal_address", "phone"):
            if unresolved(contact.get(key)):
                issues.append(f"corresponding_author.{key} is unresolved")
        if not unresolved(contact.get("email")) and not re.fullmatch(
            r"[^@\s]+@[^@\s]+\.[^@\s]+", str(contact["email"]).strip()
        ):
            issues.append("corresponding_author.email is invalid")

    approvals = (
        ("funding_statement", "funding_statement_approved"),
        ("generative_ai_declaration", "generative_ai_declaration_approved"),
        (
            "research_process_ai_methods_statement",
            "research_process_ai_methods_statement_approved",
        ),
    )
    for text_key, approval_key in approvals:
        if unresolved(incoming.get(text_key)):
            issues.append(f"submission.{text_key} is unresolved")
        if incoming.get(approval_key) is not True:
            issues.append(f"submission.{approval_key} must be true")

    authors = submission.get("authors", [])
    credit = incoming.get("credit_contributions")
    if not isinstance(credit, dict) or list(credit) != authors:
        issues.append("credit_contributions must follow the configured author order")
    else:
        for author, roles in credit.items():
            if not isinstance(roles, list) or not roles:
                issues.append(f"credit_contributions.{author} is empty")
                continue
            invalid = [role for role in roles if role not in STANDARD_CREDIT_ROLES]
            if invalid:
                issues.append(f"credit_contributions.{author} has invalid roles: {invalid}")

    document = incoming.get("competing_interests_document_path")
    if unresolved(document):
        issues.append("competing_interests_document_path is unresolved")
    else:
        document_path = Path(str(document)).expanduser()
        if document_path.suffix.lower() != ".docx" or not document_path.is_file():
            issues.append("competing_interests_document_path is not an existing DOCX")

    declarations = incoming.get("declarations", {})
    if not isinstance(declarations, dict):
        issues.append("submission.declarations must be an object")
    else:
        for key in AUTHOR_DECLARATIONS:
            if declarations.get(key) is not True:
                issues.append(f"submission.declarations.{key} must be true")

    repro = confirmation.get("reproducibility", {})
    if not isinstance(repro, dict):
        return issues + ["reproducibility confirmation must be an object"]
    licenses = repro.get("licenses", {})
    if not isinstance(licenses, dict):
        issues.append("reproducibility.licenses must be an object")
    else:
        for key in ("code", "processed_data", "code_copyright_holder"):
            if unresolved(licenses.get(key)):
                issues.append(f"reproducibility.licenses.{key} is unresolved")
        if not re.fullmatch(r"\d{4}", str(licenses.get("code_copyright_year", ""))):
            issues.append(
                "reproducibility.licenses.code_copyright_year must be four digits"
            )
        if licenses.get("confirmed") is not True:
            issues.append("reproducibility.licenses.confirmed must be true")

    repository = repro.get("repository", {})
    if not isinstance(repository, dict):
        issues.append("reproducibility.repository must be an object")
    else:
        for key in ("platform", "identifier", "landing_page"):
            if unresolved(repository.get(key)):
                issues.append(f"reproducibility.repository.{key} is unresolved")
        if repository.get("confirmed") is not True:
            issues.append("reproducibility.repository.confirmed must be true")
        page = str(repository.get("landing_page", ""))
        if page not in UNRESOLVED and not page.startswith(("https://", "http://")):
            issues.append("reproducibility.repository.landing_page must be HTTP(S)")

    raw = repro.get("raw_data_repository", {})
    if not isinstance(raw, dict):
        issues.append("reproducibility.raw_data_repository must be an object")
    else:
        same = raw.get("same_record_as_processed")
        if same not in (True, False):
            issues.append("raw_data_repository.same_record_as_processed must be true or false")
        for key in ("access_mode",):
            if unresolved(raw.get(key)):
                issues.append(f"reproducibility.raw_data_repository.{key} is unresolved")
        if same is False:
            for key in ("platform", "identifier", "landing_page"):
                if unresolved(raw.get(key)):
                    issues.append(f"reproducibility.raw_data_repository.{key} is unresolved")
        if raw.get("confirmed") is not True:
            issues.append("reproducibility.raw_data_repository.confirmed must be true")
        page = str(raw.get("landing_page", ""))
        if same is False and page not in UNRESOLVED and not page.startswith(("https://", "http://")):
            issues.append("reproducibility.raw_data_repository.landing_page must be HTTP(S)")

    configured_authors = reproducibility.get("authors", [])
    if configured_authors != authors:
        issues.append("submission and reproducibility author orders differ")
    return issues


def apply_values(
    confirmation: dict[str, Any],
    submission: dict[str, Any],
    reproducibility: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return updated configuration objects after successful validation."""

    incoming = confirmation["submission"]
    submission["affiliations"] = [
        item["full_postal_address"].strip() for item in incoming["affiliations"]
    ]
    submission["corresponding_author"].update(
        {
            key: str(incoming["corresponding_author"][key]).strip()
            for key in ("name", "email", "full_postal_address", "phone")
        }
    )
    cover = submission["cover_letter"]
    policy = cover["submission_policy"]
    policy["funding_statement"] = str(incoming["funding_statement"]).strip()
    policy["generative_ai_declaration"] = str(
        incoming["generative_ai_declaration"]
    ).strip()
    policy["research_process_ai_methods_statement"] = str(
        incoming["research_process_ai_methods_statement"]
    ).strip()
    cover["competing_interests_document_path"] = str(
        Path(str(incoming["competing_interests_document_path"])).expanduser().resolve()
    )
    for key in AUTHOR_DECLARATIONS:
        cover["declarations"][key] = True
    submission["credit_contributions"] = {
        "confirmed": True,
        "authors": incoming["credit_contributions"],
    }

    repro = confirmation["reproducibility"]
    licenses = repro["licenses"]
    reproducibility["licenses"] = {
        "code": str(licenses["code"]).strip(),
        "processed_data": str(licenses["processed_data"]).strip(),
        "code_copyright_holder": str(licenses["code_copyright_holder"]).strip(),
        "code_copyright_year": int(licenses["code_copyright_year"]),
        "confirmed": True,
    }
    repository = repro["repository"]
    reproducibility["repository"] = {
        key: repository[key] for key in ("platform", "identifier", "landing_page")
    } | {"confirmed": True}
    raw = repro["raw_data_repository"]
    if raw["same_record_as_processed"] is True:
        raw_values = {
            key: repository[key] for key in ("platform", "identifier", "landing_page")
        }
    else:
        raw_values = {key: raw[key] for key in ("platform", "identifier", "landing_page")}
    reproducibility["raw_data_repository"] = raw_values | {
        "access_mode": str(raw["access_mode"]).strip(),
        "confirmed": True,
    }
    return submission, reproducibility


def prepare_json_temporary(path: Path, value: dict[str, Any]) -> Path:
    """Write and return a complete same-directory temporary JSON file."""

    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", delete=False
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.chmod(mode)
    return temporary


def prepare_bytes_temporary(path: Path, value: bytes) -> Path:
    """Write and return a complete same-directory temporary byte stream."""

    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=path.name + ".restore.", delete=False
    ) as handle:
        handle.write(value)
        temporary = Path(handle.name)
    temporary.chmod(mode)
    return temporary


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    """Replace one JSON file only after the complete new document is written."""

    temporary = prepare_json_temporary(path, value)
    temporary.replace(path)


def atomic_write_config_pair(
    submission_path: Path,
    submission: dict[str, Any],
    reproducibility_path: Path,
    reproducibility: dict[str, Any],
) -> None:
    """Replace both configs together or restore both original byte streams."""

    targets = (
        (submission_path, submission),
        (reproducibility_path, reproducibility),
    )
    originals = {path: path.read_bytes() for path, _ in targets}
    temporaries: dict[Path, Path] = {}
    try:
        for path, value in targets:
            temporaries[path] = prepare_json_temporary(path, value)
        for path, _ in targets:
            temporaries[path].replace(path)
    except Exception as original_error:
        rollback_errors: list[str] = []
        for path, _ in targets:
            try:
                prepare_bytes_temporary(path, originals[path]).replace(path)
            except Exception as rollback_error:  # pragma: no cover - catastrophic FS failure
                rollback_errors.append(f"{path}: {rollback_error}")
        for temporary in temporaries.values():
            temporary.unlink(missing_ok=True)
        if rollback_errors:
            raise RuntimeError(
                "Configuration update failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from original_error
        raise


def build_status(
    confirmation_path: Path,
    submission_path: Path,
    reproducibility_path: Path,
    issues: list[str],
    applied: bool,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": "applied" if applied else ("ready_to_apply" if not issues else "pending_author_confirmation"),
        "ready_to_apply": not issues,
        "applied": applied,
        "issue_count": len(issues),
        "issues": issues,
        "sources": {
            "confirmation": source_record(confirmation_path),
            "submission_config": source_record(submission_path),
            "reproducibility_config": source_record(reproducibility_path),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--submission-config", type=Path, required=True)
    parser.add_argument("--reproducibility-config", type=Path, required=True)
    parser.add_argument("--status-out", type=Path)
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    confirmation = load_json(args.confirmation)
    submission = load_json(args.submission_config)
    reproducibility = load_json(args.reproducibility_config)
    issues = validate(confirmation, submission, reproducibility)
    applied = False
    if args.apply and not issues:
        submission, reproducibility = apply_values(
            confirmation, submission, reproducibility
        )
        atomic_write_config_pair(
            args.submission_config,
            submission,
            args.reproducibility_config,
            reproducibility,
        )
        applied = True
    status = build_status(
        args.confirmation,
        args.submission_config,
        args.reproducibility_config,
        issues,
        applied,
    )
    if args.status_out:
        args.status_out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(args.status_out, status)
    print(json.dumps({key: status[key] for key in ("status", "ready_to_apply", "applied", "issue_count")}, indent=2))
    return 0 if not issues else 2


if __name__ == "__main__":
    raise SystemExit(main())
