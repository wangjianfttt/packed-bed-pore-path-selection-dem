#!/usr/bin/env python3
"""Check that Paper 1 final-flow inputs are locally readable.

The Synology File Provider can leave a file with its normal logical size but
without local data blocks.  This check gathers every file declared by the
reproducibility package and the current scientific evidence maps, then reports
missing files separately from cloud-only placeholders.  It never hashes or
parses a file that is not locally materialized.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DEFAULT_REPRO_CONFIG = "configs/reproducibility_package.json"
DEFAULT_EVIDENCE_REPORTS = (
    "results/reports/scientific_evidence_coverage_current.json",
    "results/reports/final_argument_evidence_current.json",
    "results/reports/model_credibility_coverage_current.json",
)


def load_json(path: Path) -> dict[str, Any]:
    """Read a locally available JSON document."""

    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def bounded_read_probe(path: Path, timeout_seconds: float) -> bool:
    """Return whether a zero-block file can be read without waiting indefinitely."""

    try:
        result = subprocess.run(
            ["/bin/cat", str(path)],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def is_unmaterialized_cloud_file(path: Path, timeout_seconds: float = 5.0) -> bool:
    """Detect a nonempty File Provider placeholder without rejecting sparse hints."""

    stat = path.stat()
    if stat.st_size <= 0 or getattr(stat, "st_blocks", 1) != 0:
        return False
    return not bounded_read_probe(path, timeout_seconds)


def iter_source_records(value: Any) -> Iterable[dict[str, Any]]:
    """Yield every nested evidence source record containing a relative path."""

    if isinstance(value, dict):
        sources = value.get("sources")
        if isinstance(sources, list):
            for source in sources:
                if isinstance(source, dict) and isinstance(source.get("path"), str):
                    yield source
        for child in value.values():
            yield from iter_source_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_source_records(child)


def resolve_base(paper_root: Path, project_root: Path, base: str) -> Path:
    """Resolve a reproducibility-package base label."""

    if base == "paper_root":
        return paper_root
    if base == "project_root":
        return project_root
    raise ValueError(f"Unsupported reproducibility-package base: {base}")


def add_declaration(
    declarations: dict[Path, set[str]], path: Path, label: str
) -> None:
    """Add one normalized file declaration and retain all declaring sources."""

    declarations[path.resolve()].add(label)


def collect_declared_paths(
    paper_root: Path,
    project_root: Path,
    repro_config: Path,
    evidence_reports: Iterable[Path],
) -> tuple[dict[Path, set[str]], set[Path], dict[str, int]]:
    """Collect required files, included trees and evidence-map sources."""

    declarations: dict[Path, set[str]] = defaultdict(set)
    explicitly_required: set[Path] = set()
    counts = {
        "reproducibility_required_declarations": 0,
        "reproducibility_tree_files": 0,
        "evidence_source_declarations": 0,
    }

    config = load_json(repro_config)
    for item in config.get("required_files", []):
        if not isinstance(item, dict):
            continue
        base = resolve_base(paper_root, project_root, str(item["base"]))
        path = (base / str(item["source"])).resolve()
        add_declaration(declarations, path, "reproducibility_required")
        explicitly_required.add(path)
        counts["reproducibility_required_declarations"] += 1

    for tree in config.get("include_trees", []):
        if not isinstance(tree, dict):
            continue
        base = resolve_base(paper_root, project_root, str(tree["base"]))
        root = (base / str(tree["source"])).resolve()
        extensions = {str(ext) for ext in tree.get("extensions", [])}
        excluded = tuple(str(pattern) for pattern in tree.get("exclude_globs", []))
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or (extensions and path.suffix not in extensions):
                continue
            relative = path.relative_to(root)
            if any(relative.match(pattern) for pattern in excluded):
                continue
            add_declaration(declarations, path, "reproducibility_include_tree")
            counts["reproducibility_tree_files"] += 1

    for report in evidence_reports:
        data = load_json(report)
        report_label = f"evidence:{report.stem}"
        for source in iter_source_records(data):
            raw = str(source["path"])
            path = (paper_root / raw).resolve()
            add_declaration(declarations, path, report_label)
            counts["evidence_source_declarations"] += 1

    return declarations, explicitly_required, counts


def relative_display(path: Path, project_root: Path) -> str:
    """Prefer a stable project-relative path in generated reports."""

    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return str(path)


def build_report(
    paper_root: Path,
    project_root: Path,
    declarations: dict[Path, set[str]],
    explicitly_required: set[Path],
    declaration_counts: dict[str, int],
    probe_timeout: float,
) -> dict[str, Any]:
    """Classify every declared path without opening locally allocated files."""

    existing: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    unmaterialized: list[dict[str, Any]] = []

    for path in sorted(declarations, key=str):
        item = {
            "path": relative_display(path, project_root),
            "declared_by": sorted(declarations[path]),
            "explicit_reproducibility_requirement": path in explicitly_required,
        }
        try:
            stat = path.stat()
        except FileNotFoundError:
            missing.append(item)
            continue
        if not path.is_file():
            missing.append({**item, "reason": "not_a_regular_file"})
            continue
        item.update(
            {
                "bytes": stat.st_size,
                "allocated_blocks_512b": getattr(stat, "st_blocks", None),
            }
        )
        if is_unmaterialized_cloud_file(path, probe_timeout):
            unmaterialized.append(item)
        else:
            existing.append(item)

    missing_evidence = [
        item
        for item in missing
        if any(label.startswith("evidence:") for label in item["declared_by"])
    ]
    missing_required_outputs = [
        item
        for item in missing
        if item["explicit_reproducibility_requirement"]
        and not any(label.startswith("evidence:") for label in item["declared_by"])
    ]
    if unmaterialized or missing_evidence:
        status = "not_ready"
    elif missing_required_outputs:
        status = "waiting_for_declared_outputs"
    else:
        status = "ready"

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "paper_root": str(paper_root),
        "project_root": str(project_root),
        "declaration_counts": declaration_counts,
        "unique_declared_file_count": len(declarations),
        "locally_readable_file_count": len(existing),
        "unmaterialized_cloud_file_count": len(unmaterialized),
        "missing_file_count": len(missing),
        "missing_evidence_file_count": len(missing_evidence),
        "missing_declared_output_count": len(missing_required_outputs),
        "unmaterialized_cloud_files": unmaterialized,
        "missing_evidence_files": missing_evidence,
        "missing_declared_outputs": missing_required_outputs,
        "other_missing_files": [
            item
            for item in missing
            if item not in missing_evidence and item not in missing_required_outputs
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact human-readable companion report."""

    lines = [
        "# Paper 1 最终流程本地文件可读性检查",
        "",
        f"- 状态：`{report['status']}`",
        f"- 声明的唯一文件：{report['unique_declared_file_count']}",
        f"- 本地可读：{report['locally_readable_file_count']}",
        f"- 同步盘仅占位：{report['unmaterialized_cloud_file_count']}",
        f"- 科学结果清单缺失：{report['missing_evidence_file_count']}",
        f"- 尚待终点流程生成：{report['missing_declared_output_count']}",
        "",
    ]
    sections = (
        ("同步盘仅占位文件", "unmaterialized_cloud_files"),
        ("科学结果清单缺失文件", "missing_evidence_files"),
        ("尚待 P4/K5 与终稿流程生成的文件", "missing_declared_outputs"),
        ("其他缺失文件", "other_missing_files"),
    )
    for title, key in sections:
        values = report[key]
        lines.extend([f"## {title}", ""])
        if not values:
            lines.append("- 无")
        else:
            lines.extend(f"- `{item['path']}`" for item in values)
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Paper rescue root")
    parser.add_argument("--project-root", type=Path, help="Project root; inferred by default")
    parser.add_argument("--repro-config", type=Path, help="Reproducibility package config")
    parser.add_argument("--evidence-report", type=Path, action="append")
    parser.add_argument("--probe-timeout", type=float, default=5.0)
    parser.add_argument(
        "--require-ready",
        action="store_true",
        help="Also reject declared outputs that have not yet been generated",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paper_root = args.root.resolve()
    project_root = (args.project_root or paper_root.parents[2]).resolve()
    repro_config = (args.repro_config or paper_root / DEFAULT_REPRO_CONFIG).resolve()
    evidence_reports = (
        [path.resolve() for path in args.evidence_report]
        if args.evidence_report
        else [(paper_root / relative).resolve() for relative in DEFAULT_EVIDENCE_REPORTS]
    )
    declarations, required, counts = collect_declared_paths(
        paper_root, project_root, repro_config, evidence_reports
    )
    report = build_report(
        paper_root,
        project_root,
        declarations,
        required,
        counts,
        args.probe_timeout,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.out_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "status",
        "unique_declared_file_count",
        "locally_readable_file_count",
        "unmaterialized_cloud_file_count",
        "missing_evidence_file_count",
        "missing_declared_output_count",
    )}, indent=2, ensure_ascii=False))
    if report["status"] == "not_ready":
        return 66
    if args.require_ready and report["status"] != "ready":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
