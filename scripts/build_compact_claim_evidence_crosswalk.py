#!/usr/bin/env python3
"""Verify that every completed Paper 1 claim remains visible in the compact paper."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT.parent
    / "submission_ready"
    / "Powder_Technology_upload_ready"
    / "source"
)
FIGURES = SOURCE.parent / "figures"
REPORT = ROOT / "results" / "reports" / "compact_claim_evidence_crosswalk_current.json"
COVERAGE = ROOT / "results" / "reports" / "scientific_evidence_coverage_current.json"


CLAIM_BINDINGS = {
    "B1": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "Normalized RMSE remained",
        "figure": "paper1_solver_verification.pdf",
        "figure_file": "supplementary_methods_fragment.tex",
    },
    "B2": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "single-orifice comparison recovered",
        "figure": "paper1_siahaan2020_orifice_validation.pdf",
        "figure_file": "supplementary_compact_submission.tex",
    },
    "B3": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "radial-profile correlation reached",
        "figure": "paper1_rescue_fig9_published_benchmark.pdf",
        "figure_file": "main_results_journal_compact.tex",
    },
    "P1": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "All 35 transport trajectories completed",
        "figure": "paper1_rescue_fig2_btc_matrix.pdf",
        "figure_file": "main_results_journal_compact.tex",
    },
    "P2": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "Held-out tests showed that $F_d/W$ transferred conditionally",
        "figure": "paper1_rescue_fig4_descriptor_comparison.pdf",
        "figure_file": "main_results_journal_compact.tex",
    },
    "P3": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "five release repeats produced",
        "figure": "paper1_rescue_fig5_reporting_sensitivity.pdf",
        "figure_file": "supplementary_compact_submission.tex",
    },
    "P4": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "two 30,000-particle trajectories closed",
        "figure": "paper1_rescue_fig7_clogging_ct.pdf",
        "figure_file": "main_results_journal_compact.tex",
    },
    "M1": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "Schiller--Naumann multiplier ranged",
        "figure": "paper1_rescue_fig10_model_form_sensitivity.pdf",
        "figure_file": "main_results_journal_compact.tex",
    },
    "M2": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "Nine two-factor contrasts produced",
        "figure": "paper1_rescue_fig10_model_form_sensitivity.pdf",
        "figure_file": "supplementary_compact_submission.tex",
    },
    "K1": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "Static access explained",
        "figure": "paper1_rescue_fig6_stagewise_penetration.pdf",
        "figure_file": "main_results_journal_compact.tex",
    },
    "K2": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "Static entry classifiers transferred",
        "figure": "paper1_rescue_fig6_stagewise_penetration.pdf",
        "figure_file": "main_results_journal_compact.tex",
    },
    "K3": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "Numerical CT showed that equal supplied volume",
        "figure": "paper1_rescue_fig6b_equal_volume_ct.pdf",
        "figure_file": "main_results_journal_compact.tex",
    },
    "K4": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "Two zero-\\BTC{} cases separated",
        "figure": "paper1_rescue_fig3_first_passage.pdf",
        "figure_file": "main_results_journal_compact.tex",
    },
    "K5": {
        "prose_file": "main_results_journal_compact.tex",
        "prose_token": "five-case size--loading branch revealed",
        "figure": "paper1_rescue_fig8_breakthrough_hydraulic.pdf",
        "figure_file": "main_results_journal_compact.tex",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_path(name: str) -> Path:
    if name == "supplementary_methods_fragment.tex":
        return ROOT / name
    return SOURCE / name


def main() -> int:
    coverage = json.loads(COVERAGE.read_text(encoding="utf-8"))
    coverage_items = {item["claim_id"]: item for item in coverage["items"]}
    rows = []
    all_passed = True

    for claim_id, binding in CLAIM_BINDINGS.items():
        item = coverage_items.get(claim_id)
        prose_path = source_path(binding["prose_file"])
        figure_ref_path = source_path(binding["figure_file"])
        figure_path = FIGURES / binding["figure"]
        prose_present = binding["prose_token"] in prose_path.read_text(encoding="utf-8")
        figure_referenced = binding["figure"] in figure_ref_path.read_text(encoding="utf-8")
        figure_exists = figure_path.is_file() and figure_path.stat().st_size > 0
        source_checks = []
        for source in (item or {}).get("sources", []):
            path = ROOT / source["path"]
            source_checks.append(
                {
                    "path": source["path"],
                    "exists": path.is_file(),
                    "sha256_matches": path.is_file() and sha256(path) == source["sha256"],
                }
            )
        passed = bool(
            item
            and item.get("state") == "complete"
            and prose_present
            and figure_referenced
            and figure_exists
            and source_checks
            and all(check["sha256_matches"] for check in source_checks)
        )
        all_passed = all_passed and passed
        rows.append(
            {
                "claim_id": claim_id,
                "category": (item or {}).get("category"),
                "title": (item or {}).get("title"),
                "prose_file": binding["prose_file"],
                "prose_token": binding["prose_token"],
                "prose_present": prose_present,
                "figure": binding["figure"],
                "figure_file": binding["figure_file"],
                "figure_referenced": figure_referenced,
                "figure_exists": figure_exists,
                "figure_sha256": sha256(figure_path) if figure_exists else None,
                "scientific_source_count": len(source_checks),
                "all_scientific_source_hashes_match": bool(source_checks)
                and all(check["sha256_matches"] for check in source_checks),
                "scientific_source_mismatches": [
                    check for check in source_checks if not check["sha256_matches"]
                ],
                "passed": passed,
            }
        )

    expected_ids = set(CLAIM_BINDINGS)
    coverage_ids = set(coverage_items)
    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete" if all_passed and expected_ids == coverage_ids else "incomplete",
        "claim_count": len(rows),
        "passed_claim_count": sum(row["passed"] for row in rows),
        "coverage_claim_ids_match": expected_ids == coverage_ids,
        "all_benchmarks_bound": all(row["passed"] for row in rows if row["category"] == "benchmark"),
        "all_parameter_scans_bound": all(
            row["passed"] for row in rows if row["category"] == "parameter_scan"
        ),
        "all_model_form_tests_bound": all(
            row["passed"] for row in rows if row["category"] == "model_form"
        ),
        "all_mechanism_chains_bound": all(
            row["passed"] for row in rows if row["category"] == "mechanism"
        ),
        "scientific_coverage_sha256": sha256(COVERAGE),
        "compact_manuscript_sha256": {
            name: sha256(SOURCE / name)
            for name in (
                "main_compact_submission.tex",
                "main_abstract_compact.tex",
                "main_introduction_compact.tex",
                "main_methods_journal_compact.tex",
                "main_results_journal_compact.tex",
                "main_conclusions_compact.tex",
                "supplementary_compact_submission.tex",
            )
        },
        "claims": rows,
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"compact claim evidence: {report['passed_claim_count']}/{report['claim_count']} "
        f"({report['status']})"
    )
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
