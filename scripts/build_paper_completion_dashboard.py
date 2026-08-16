#!/usr/bin/env python3
"""Consolidate scientific, manuscript and submission completion evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CATEGORIES = {
    "benchmarks": "benchmark",
    "parameter_scans": "parameter_scan",
    "model_form_tests": "model_form",
    "mechanism_chains": "mechanism",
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


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_dashboard(
    scientific_path: Path,
    credibility_path: Path,
    arguments_path: Path,
    structure_path: Path,
    reviewer_path: Path,
    gate_path: Path,
    classification_path: Path,
    submission_config_path: Path,
    reproducibility_config_path: Path,
) -> dict[str, Any]:
    paths = {
        "scientific_evidence": scientific_path,
        "model_credibility": credibility_path,
        "final_arguments": arguments_path,
        "manuscript_structure": structure_path,
        "reviewer_issues": reviewer_path,
        "final_file_checks": gate_path,
        "remaining_check_classification": classification_path,
        "submission_information": submission_config_path,
        "reproducibility_configuration": reproducibility_config_path,
    }
    data = {name: load_json(path) for name, path in paths.items()}
    science = data["scientific_evidence"]
    credibility = data["model_credibility"]
    arguments = data["final_arguments"]
    structure = data["manuscript_structure"]
    reviewer = data["reviewer_issues"]
    gate = data["final_file_checks"]
    classification = data["remaining_check_classification"]
    submission = data["submission_information"]
    reproducibility = data["reproducibility_configuration"]

    if science["item_count"] != 14:
        raise ValueError("scientific evidence must contain exactly 14 items")
    if credibility["component_count"] != 15:
        raise ValueError("model credibility must contain exactly 15 components")
    if arguments["section_count"] != 6:
        raise ValueError("final argument map must contain exactly six sections")
    if reviewer["issues_total"] != 11:
        raise ValueError("reviewer issue map must contain exactly 11 concerns")
    if gate["checks_total"] != classification["checks_total"]:
        raise ValueError("final-file check totals disagree")
    if gate["checks_passed"] != classification["checks_passed"]:
        raise ValueError("final-file passed counts disagree")
    if classification["unexpected_failed_checks"]:
        unexpected = list(classification["unexpected_failed_checks"])
    else:
        unexpected = []

    science_items = science["items"]
    scientific_dimensions: dict[str, dict[str, Any]] = {}
    for label, category in CATEGORIES.items():
        items = [item for item in science_items if item["category"] == category]
        complete = [item for item in items if item["state"] == "complete"]
        scientific_dimensions[label] = {
            "complete": len(complete),
            "total": len(items),
            "pending_ids": [
                item["claim_id"] for item in items if item["state"] != "complete"
            ],
            "ready": len(complete) == len(items),
        }

    declarations = {
        key: value
        for key, value in submission["cover_letter"]["declarations"].items()
        if isinstance(value, bool)
    }
    configured_authors = submission.get("authors", [])
    credit = submission.get("credit_contributions", {})
    credit_authors = credit.get("authors", {}) if isinstance(credit, dict) else {}
    credit_mapping_ready = bool(
        isinstance(configured_authors, list)
        and isinstance(credit, dict)
        and credit.get("confirmed") is True
        and isinstance(credit_authors, dict)
        and list(credit_authors) == configured_authors
        and all(
            isinstance(roles, list)
            and bool(roles)
            and all(
                isinstance(role, str) and role.strip() in STANDARD_CREDIT_ROLES
                for role in roles
            )
            for roles in credit_authors.values()
        )
    )
    declarations["credit_roles_resolved"] = bool(
        declarations.get("credit_roles_resolved") is True
        and credit_mapping_ready
    )
    unresolved_declarations = sorted(
        key for key, value in declarations.items() if value is not True
    )
    contact = submission["corresponding_author"]
    contact_fields_present = bool(
        str(contact.get("email", "")).strip()
        and str(contact.get("full_postal_address", "")).strip()
        and str(contact.get("phone", "")).strip()
    )
    author_pending = list(unresolved_declarations)
    author_ready = not author_pending and contact_fields_present

    licenses = reproducibility["licenses"]
    unresolved_licenses = sorted(
        key
        for key in ("code", "processed_data")
        if not str(licenses.get(key, "")).strip()
        or str(licenses.get(key, "")).strip() == "TO_CONFIRM"
    )
    license_ready = bool(licenses.get("confirmed")) and not unresolved_licenses
    repository = reproducibility.get("repository", {})
    unresolved_repository = sorted(
        key
        for key in ("platform", "identifier", "landing_page")
        if not str(repository.get(key, "")).strip()
        or str(repository.get(key, "")).strip() == "TO_CONFIRM"
    )
    repository_ready = (
        isinstance(repository, dict)
        and repository.get("confirmed") is True
        and not unresolved_repository
    )
    raw_repository = reproducibility.get("raw_data_repository", {})
    unresolved_raw_repository = sorted(
        f"raw.{key}"
        for key in ("platform", "identifier", "landing_page", "access_mode")
        if not str(raw_repository.get(key, "")).strip()
        or str(raw_repository.get(key, "")).strip() == "TO_CONFIRM"
    )
    raw_repository_ready = (
        isinstance(raw_repository, dict)
        and raw_repository.get("confirmed") is True
        and not unresolved_raw_repository
    )
    unresolved_repository = [
        f"processed.{key}" for key in unresolved_repository
    ] + unresolved_raw_repository

    unresolved_reviewer = [
        issue["id"] for issue in reviewer["issues"] if not issue["closed"]
    ]
    active_groups = [
        name
        for name, active in classification["terminal_dependency_active"].items()
        if active
    ]
    all_science_complete = science["complete_item_count"] == science["item_count"]
    failed_check_names = {
        str(item["name"])
        for item in gate.get("checks", [])
        if item.get("passed") is not True
    }
    allowed_author_checks = set(
        classification.get("expected_author_confirmation_checks", [])
    )
    only_author_checks_pending = failed_check_names.issubset(allowed_author_checks)
    scientific_manuscript_ready = (
        credibility["resolved_component_count"] == credibility["component_count"]
        and all_science_complete
        and arguments["complete_section_count"] == arguments["section_count"]
        and structure["passed"]
        and reviewer["issues_closed"] == reviewer["issues_total"]
        and not unexpected
        and only_author_checks_pending
    )
    fully_ready = (
        scientific_manuscript_ready
        and gate["submission_gate_passed"]
        and author_ready
        and license_ready
        and repository_ready
        and raw_repository_ready
    )
    if fully_ready:
        status = "paper_and_submission_package_complete"
    elif scientific_manuscript_ready:
        status = "scientific_manuscript_complete_author_information_pending"
    else:
        status = "paper_in_progress"

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "fully_ready": fully_ready,
        "scientific_manuscript_ready": scientific_manuscript_ready,
        "dimensions": {
            "model_credibility": {
                "complete": credibility["resolved_component_count"],
                "total": credibility["component_count"],
                "ready": (
                    credibility["resolved_component_count"]
                    == credibility["component_count"]
                ),
            },
            **scientific_dimensions,
            "final_results_arguments": {
                "complete": arguments["complete_section_count"],
                "total": arguments["section_count"],
                "pending_ids": arguments["pending_scientific_claim_ids"],
                "ready": (
                    arguments["complete_section_count"] == arguments["section_count"]
                ),
            },
            "reviewer_issues": {
                "complete": reviewer["issues_closed"],
                "total": reviewer["issues_total"],
                "pending_ids": unresolved_reviewer,
                "ready": reviewer["issues_closed"] == reviewer["issues_total"],
            },
            "final_file_checks": {
                "complete": gate["checks_passed"],
                "total": gate["checks_total"],
                "active_groups": active_groups,
                "unexpected_failures": unexpected,
                "ready": gate["submission_gate_passed"],
            },
        "author_information_and_approval": {
                "complete": sum(value is True for value in declarations.values()),
                "total": len(declarations),
                "pending_items": author_pending,
            "contact_fields_present": contact_fields_present,
            "credit_mapping_ready": credit_mapping_ready,
                "ready": author_ready,
            },
            "data_and_code_licenses": {
                "complete": 2 - len(unresolved_licenses),
                "total": 2,
                "pending_items": unresolved_licenses,
                "ready": license_ready,
            },
            "data_repository": {
                "complete": int(repository_ready) + int(raw_repository_ready),
                "total": 2,
                "pending_items": unresolved_repository,
                "ready": repository_ready and raw_repository_ready,
            },
        },
        "remaining_scientific_claim_ids": science["pending_claim_ids"],
        "remaining_reviewer_issue_ids": unresolved_reviewer,
        "remaining_calculation_or_assembly_groups": active_groups,
        "remaining_author_items": author_pending,
        "remaining_license_items": unresolved_licenses,
        "remaining_repository_items": unresolved_repository,
        "source_files": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in paths.items()
        },
    }


def write_markdown(path: Path, result: dict[str, Any]) -> None:
    labels = {
        "model_credibility": "模型组成部分",
        "benchmarks": "Benchmark",
        "parameter_scans": "参数扫描",
        "model_form_tests": "模型形式比较",
        "mechanism_chains": "机理链",
        "final_results_arguments": "最终 Results 论证",
        "reviewer_issues": "原审稿问题",
        "final_file_checks": "最终文件检查",
        "author_information_and_approval": "作者信息与确认",
        "data_and_code_licenses": "数据和代码许可",
        "data_repository": "公开数据仓库",
    }
    author_labels = {
        "affiliation_postal_addresses_resolved": "两个单位的完整邮寄地址",
        "all_authors_approved": "全体作者确认",
        "credit_roles_resolved": "两处非标准CRediT贡献描述的作者确认",
        "corresponding_author_contact_resolved": "通讯作者完整地址和电话",
        "funding_acknowledgements_resolved": "资助说明",
        "generative_ai_declaration_resolved": "生成式AI使用说明",
        "research_process_ai_methods_disclosure_resolved": "科研代码中AI辅助使用说明",
        "competing_interests_document_confirmed": "利益冲突声明独立文件",
        "not_under_consideration_elsewhere": "未一稿多投确认",
        "original_work_confirmed": "原创性确认",
    }
    group_labels = {
        "high_loading_ct": "高装载CT",
        "pairwise_model_form": "两因素模型组合",
        "final_manuscript_artifacts": "最终图稿和投稿文件",
    }
    lines = [
        "# Paper 1 论文完成度总表",
        "",
        f"- 当前状态：`{result['status']}`",
        f"- 科学稿件完成：{'是' if result['scientific_manuscript_ready'] else '否'}",
        f"- 可正式提交：{'是' if result['fully_ready'] else '否'}",
        "",
        "| 部分 | 已完成 | 总数 | 状态 |",
        "| --- | ---: | ---: | --- |",
    ]
    for key, item in result["dimensions"].items():
        lines.append(
            f"| {labels[key]} | {item['complete']} | {item['total']} | "
            f"{'完成' if item['ready'] else '未完成'} |"
        )
    lines.extend(
        [
            "",
            "## 当前剩余内容",
            "",
            "- 科学结果："
            + (
                ", ".join(result["remaining_scientific_claim_ids"])
                if result["remaining_scientific_claim_ids"]
                else "无"
            ),
            "- 原审稿问题："
            + (
                ", ".join(result["remaining_reviewer_issue_ids"])
                if result["remaining_reviewer_issue_ids"]
                else "无"
            ),
            "- 计算或组稿："
            + (
                "、".join(
                    group_labels.get(item, item)
                    for item in result["remaining_calculation_or_assembly_groups"]
                )
                if result["remaining_calculation_or_assembly_groups"]
                else "无"
            ),
            "- 作者信息与确认："
            + (
                "、".join(
                    author_labels.get(item, item)
                    for item in result["remaining_author_items"]
                )
                if result["remaining_author_items"]
                else "无"
            ),
            "- 数据和代码许可："
            + (
                ", ".join(result["remaining_license_items"])
                if result["remaining_license_items"]
                else "无"
            ),
            "- 公开数据仓库："
            + (
                ", ".join(result["remaining_repository_items"])
                if result["remaining_repository_items"]
                else "无"
            ),
            "",
            "每个数字均来自上游结果文件，并在 JSON 版本中记录来源文件的 "
            "SHA-256。",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scientific", type=Path, required=True)
    parser.add_argument("--credibility", type=Path, required=True)
    parser.add_argument("--arguments", type=Path, required=True)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--reviewer", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--classification", type=Path, required=True)
    parser.add_argument("--submission-config", type=Path, required=True)
    parser.add_argument("--reproducibility-config", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()
    result = build_dashboard(
        args.scientific,
        args.credibility,
        args.arguments,
        args.structure,
        args.reviewer,
        args.gate,
        args.classification,
        args.submission_config,
        args.reproducibility_config,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_markdown(args.out_md, result)
    print(
        "PAPER_COMPLETION "
        f"status={result['status']} "
        f"science={result['scientific_manuscript_ready']} "
        f"submission={result['fully_ready']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
