#!/usr/bin/env python3
"""Generate the final concise reviewer response from verified Paper 1 evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from release_final_highlights import (  # noqa: E402
    P4_ADMISSION_HIGHLIGHT,
    p4_mechanism_highlight,
)


RESPONSE_SOURCES = {
    "@@INSERT_COMPLETED_BREAKTHROUGH_VS_CT_AND_HYDRAULIC_RESULTS@@": (
        "@@INSERT_LOCAL_POROSITY_LOSS_AND_CONNECTED_VOID_LOSS@@",
        "@@INSERT_CONNECTED_AREA_CONSTRICTION_COMPARISON@@",
        "@@INSERT_KOZENY_CARMAN_RESISTANCE_RATIO_AND_RELATION_TO_CONNECTIVITY_LOSS@@",
        "@@INSERT_HIGH_LOADING_TOPOLOGY_RESOLUTION_INTERPRETATION@@",
        "@@INSERT_HIGH_LOADING_POSTFEED_VOLUME_BALANCE@@",
        "@@INSERT_FIVE_CASE_LOADING_BRANCH_SYNTHESIS@@",
        "@@INSERT_EQUAL_COUNT_STATIC_ACCESS_AND_REALIZED_OCCUPANCY_COMPARISON@@",
        "@@INSERT_NEAR_MATCHED_SOLID_LOADING_SIZE_COMPARISON@@",
        "@@INSERT_CONDITIONAL_OPERATIONAL_MAP_AND_DUAL_MONITORING_GUIDANCE@@",
    ),
    "@@INSERT_COMPLETED_DESCRIPTOR_MODEL_COMPARISON@@": (
        "@@INSERT_FORCE_ONLY_VS_FORCE_PLUS_GEOMETRY_VS_INTERACTION_ERRORS@@",
        "@@INTERPRET_WHAT_FDW_CAPTURES_AND_WHAT_IT_MISSES@@",
    ),
    "@@INSERT_COMPLETED_35_CASE_AND_REALIZATION_STATISTICS@@": (
        "@@REPORT_MONOTONICITY_WITH_EXCEPTIONS@@",
        "@@REPORT_RESPONSE_SURFACE_AND_OPERATIONAL_REGIMES_WITHOUT_UNIVERSAL_THRESHOLD@@",
        "@@INSERT_RELEASE_SEED_STATISTICS@@",
        "@@INSERT_PACKING_REALIZATION_STATISTICS@@",
        "@@INSERT_CONTROLLED_EFFECT_SCALE_COMPARISON@@",
    ),
    "@@INSERT_COMPLETED_OBSERVATION_WINDOW_RESULTS@@": (
        "@@INSERT_OBSERVATION_WINDOW_AND_0P5_1_2_PERCENT_REPORTING_LEVEL_STATISTICS@@",
    ),
}
PAIRWISE_RESPONSE_TOKEN = "@@INSERT_COMPLETED_PAIRWISE_MODEL_FORM_INTERACTIONS@@"
RESPONSE_TOKENS = (*RESPONSE_SOURCES, PAIRWISE_RESPONSE_TOKEN)
EXPECTED_COMMENT_IDS = tuple(
    [f"R1.{index}" for index in range(1, 4)]
    + [f"R2.{index}" for index in range(1, 9)]
)
PAIRWISE_ARTIFACT_NAMES = {
    "pairwise_model_form_metrics.csv",
    "pairwise_model_form_interactions.csv",
    "pairwise_model_form_condition_robustness.csv",
    "pairwise_model_form_interactions_summary.json",
    "pairwise_model_form_interactions_fragment.tex",
}


def load_terminal_temporal_response(
    fragment_path: Path,
    p4_kinematics_path: Path,
) -> str:
    """Require the reviewer paragraph to agree with terminal P4 direction."""

    lines = fragment_path.read_text(encoding="utf-8").splitlines()
    paragraph = "\n".join(
        line for line in lines if not line.lstrip().startswith("%")
    ).strip()
    if (
        not paragraph
        or "PRELIMINARY" in paragraph
        or "completion of both high-loading trajectories" not in paragraph
    ):
        raise ValueError("High-loading temporal response is not terminal evidence")
    admission_supported = (
        p4_mechanism_highlight(p4_kinematics_path) == P4_ADMISSION_HIGHLIGHT
    )
    normalized = " ".join(paragraph.split()).lower()
    admission_claim = "continued upstream admission" in normalized
    fixed_inventory_contrast = "fixed in-bed inventory" in normalized
    if admission_supported and not (admission_claim and fixed_inventory_contrast):
        raise ValueError("Reviewer response omits the supported terminal P4 direction")
    if not admission_supported and (admission_claim or fixed_inventory_contrast):
        raise ValueError("Reviewer response contradicts the terminal P4 direction")
    if not admission_supported and not (
        "post-feed" in normalized and "rearrangement" in normalized
    ):
        raise ValueError("Reviewer response omits the terminal P4 rearrangement result")
    return paragraph


def load_manuscript_generator():
    """Load the shared evidence reader and manuscript replacement builder."""
    path = Path(__file__).with_name("populate_audited_manuscript_templates.py")
    spec = importlib.util.spec_from_file_location("paper1_audited_prose", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_response_replacements(
    manuscript_replacements: dict[str, str],
    pairwise_response: str,
) -> dict[str, str]:
    """Compose terminal reviewer blocks from hash-bound scientific evidence."""
    required = {
        token for sources in RESPONSE_SOURCES.values() for token in sources
    }
    missing = required.difference(manuscript_replacements)
    if missing:
        raise ValueError(f"Audited manuscript prose lacks response inputs: {sorted(missing)}")
    result: dict[str, str] = {}
    for response_token, source_tokens in RESPONSE_SOURCES.items():
        paragraphs = [manuscript_replacements[token].strip() for token in source_tokens]
        if any(not paragraph for paragraph in paragraphs):
            raise ValueError(f"Empty audited prose used for {response_token}")
        result[response_token] = "\n\n".join(paragraphs)
    if not pairwise_response.strip():
        raise ValueError("Pairwise reviewer-response paragraph is empty")
    result[PAIRWISE_RESPONSE_TOKEN] = pairwise_response.strip()
    return result


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one evidence file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pairwise_response(summary_path: Path, completion_path: Path) -> str:
    """Load prose only from the completed, condition-robust interaction result."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    artifact_hashes = completion.get("artifacts", {})
    artifact_paths = {
        name: summary_path.with_name(name) for name in PAIRWISE_ARTIFACT_NAMES
    }
    artifacts_valid = bool(
        isinstance(artifact_hashes, dict)
        and set(artifact_hashes) == PAIRWISE_ARTIFACT_NAMES
        and int(completion.get("artifact_count", -1))
        == len(PAIRWISE_ARTIFACT_NAMES)
        and all(
            path.is_file()
            and path.stat().st_size > 0
            and artifact_hashes.get(name) == file_sha256(path)
            for name, path in artifact_paths.items()
        )
    )
    robustness_path = artifact_paths[
        "pairwise_model_form_condition_robustness.csv"
    ]
    robustness_rows: list[dict[str, str]] = []
    if robustness_path.is_file():
        with robustness_path.open(encoding="utf-8", newline="") as handle:
            robustness_rows = list(csv.DictReader(handle))
    robustness_valid = bool(
        len(robustness_rows) == 3
        and len({row.get("contrast", "") for row in robustness_rows}) == 3
        and all(
            row.get("scope", "").startswith(
                "post-specified descriptive robustness"
            )
            and "not population-level inference" in row.get("scope", "")
            and "independent condition replication" in row.get("scope", "")
            for row in robustness_rows
        )
    )
    robustness_summary_matches = False
    if robustness_valid:
        try:
            same_sign = sum(
                row["same_nonzero_btc_sign_all_conditions"].lower() == "true"
                for row in robustness_rows
            )
            reversals = sum(
                row["btc_sign_reversal_across_conditions"].lower() == "true"
                for row in robustness_rows
            )
            maximum_share = max(
                float(
                    row[
                        "maximum_single_condition_share_of_total_absolute_count"
                    ]
                )
                for row in robustness_rows
            )
            maximum_loo = max(
                max(
                    abs(
                        float(
                            row[
                                "leave_one_condition_out_pooled_btc_minimum"
                            ]
                        )
                    ),
                    abs(
                        float(
                            row[
                                "leave_one_condition_out_pooled_btc_maximum"
                            ]
                        )
                    ),
                )
                for row in robustness_rows
            )
            same_rmst = sum(
                row[
                    "same_resolved_rmst_direction_all_conditions"
                ].lower()
                == "true"
                for row in robustness_rows
            )
            robustness_summary_matches = bool(
                int(
                    summary.get(
                        "btc_contrasts_same_nonzero_sign_all_conditions",
                        -1,
                    )
                )
                == same_sign
                and int(
                    summary.get(
                        "btc_contrasts_with_condition_sign_reversal",
                        -1,
                    )
                )
                == reversals
                and math.isclose(
                    float(
                        summary.get(
                            "maximum_single_condition_share_of_total_absolute_btc_count",
                            float("nan"),
                        )
                    ),
                    maximum_share,
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
                and math.isclose(
                    float(
                        summary.get(
                            "maximum_absolute_leave_one_condition_out_pooled_btc",
                            float("nan"),
                        )
                    ),
                    maximum_loo,
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
                and int(
                    summary.get(
                        "rmst_contrasts_same_resolved_direction_all_conditions",
                        -1,
                    )
                )
                == same_rmst
            )
        except (KeyError, TypeError, ValueError):
            robustness_summary_matches = False
    paragraph = summary.get("reviewer_response_paragraph", "")
    valid = bool(
        completion.get("status") == "complete"
        and artifacts_valid
        and robustness_valid
        and robustness_summary_matches
        and summary.get("status") == "complete_pairwise_model_form_interactions"
        and int(summary.get("condition_count", -1)) == 3
        and int(summary.get("model_count_per_condition", -1)) == 7
        and int(summary.get("pairwise_contrast_count", -1)) == 9
        and summary.get("condition_robustness_status")
        == "complete_postspecified_descriptive_condition_robustness"
        and int(summary.get("condition_robustness_contrast_count", -1)) == 3
        and "condition_robustness_scope" in summary
        and isinstance(paragraph, str)
        and paragraph.strip()
        and "does not estimate a three-factor interaction" in paragraph
        and "post-specified descriptive table" in paragraph
        and "independent replicates" in paragraph
        and (
            f"{int(summary['btc_contrasts_same_nonzero_sign_all_conditions'])} "
            "of three model pairs retained"
        )
        in paragraph
        and (
            f"{float(summary['maximum_single_condition_share_of_total_absolute_btc_count']):.5f}"
            in paragraph
        )
        and (
            f"{float(summary['maximum_absolute_leave_one_condition_out_pooled_btc']):.5f}"
            in paragraph
        )
    )
    if not valid:
        raise ValueError("Pairwise reviewer response is not bound to complete evidence")
    return paragraph


def populate_response(
    template: Path,
    replacements: dict[str, str],
    out: Path,
    location_section: str = "",
) -> None:
    """Replace pending result fields and remove the draft-only work list."""
    text = template.read_text(encoding="utf-8")
    expected = set(RESPONSE_TOKENS)
    if set(replacements) != expected:
        raise ValueError("Reviewer-response replacement inventory is incomplete")
    for token, paragraph in replacements.items():
        wrapped = f"`{token}`"
        if text.count(wrapped) != 1:
            raise ValueError(f"Expected one wrapped response token: {token}")
        text = text.replace(wrapped, paragraph)
    pending_heading = "\n## Items that must be completed before this response is released"
    if pending_heading not in text:
        raise ValueError("Reviewer-response template lacks its pending-work section")
    text = text.split(pending_heading, 1)[0].rstrip()
    if location_section:
        text += "\n\n" + location_section.strip()
    text += "\n"
    if "@@" in text:
        raise ValueError("Final reviewer response contains an unresolved placeholder")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")


def load_response_location_map(path: Path, template_text: str) -> tuple[str, int]:
    """Validate and render stable manuscript locations for all reviewer comments."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    comments = payload.get("comments", [])
    if payload.get("schema_version") != 1 or not isinstance(comments, list):
        raise ValueError("Reviewer-response location map has an invalid schema")
    observed_ids = tuple(item.get("id") for item in comments if isinstance(item, dict))
    if observed_ids != EXPECTED_COMMENT_IDS:
        raise ValueError("Reviewer-response location map does not cover all comments in order")
    lines = [
        "## Manuscript change locations",
        "",
        "Stable section names are used because final page and line numbers are assigned only after terminal assembly.",
        "",
        "| ID | Manuscript location(s) |",
        "|---|---|",
    ]
    for item in comments:
        heading = item.get("heading", "")
        locations = item.get("locations", [])
        if not isinstance(heading, str) or f"### {heading}" not in template_text:
            raise ValueError(f"Reviewer-response heading is not present: {heading}")
        if (
            not isinstance(locations, list)
            or not locations
            or any(not isinstance(value, str) or not value.strip() for value in locations)
        ):
            raise ValueError(f"Reviewer-response locations are incomplete: {item.get('id')}")
        joined = "; ".join(value.strip() for value in locations)
        if "@@" in joined or "pending" in joined.lower():
            raise ValueError(f"Reviewer-response location is not final: {item.get('id')}")
        lines.append(f"| {item['id']} | {joined} |")
    return "\n".join(lines), len(comments)


def load_original_comments(path: Path, template_text: str) -> tuple[dict[str, Any], int]:
    """Require every quoted comment to match the recovered decision record."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    comments = payload.get("comments", [])
    expected_ids = tuple(comment_id.replace(".", "-") for comment_id in EXPECTED_COMMENT_IDS)
    observed_ids = tuple(
        item.get("id") for item in comments if isinstance(item, dict)
    )
    quoted = re.findall(
        r"^> \*\*Original comment\.\*\* (.+)$",
        template_text,
        flags=re.MULTILINE,
    )
    expected_text = [
        item.get("text") for item in comments if isinstance(item, dict)
    ]
    source_record = payload.get("source_record")
    source_path = (
        (path.parent / source_record).resolve()
        if isinstance(source_record, str) and source_record.strip()
        else None
    )
    source_hash_valid = bool(
        source_path is not None
        and source_path.is_file()
        and file_sha256(source_path) == payload.get("source_excerpt_sha256")
    )
    if (
        payload.get("schema_version") != 1
        or observed_ids != expected_ids
        or len(quoted) != len(EXPECTED_COMMENT_IDS)
        or quoted != expected_text
        or not source_hash_valid
    ):
        raise ValueError("Reviewer-response comments do not match the recovered decision record")
    payload["resolved_source_record"] = str(source_path)
    return payload, len(comments)


def parse_args() -> argparse.Namespace:
    """Parse evidence, response-template and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--out-provenance", required=True)
    parser.add_argument("--pairwise-summary", required=True)
    parser.add_argument("--pairwise-completion", required=True)
    parser.add_argument("--pairwise-r-validation", required=True)
    parser.add_argument("--high-loading-temporal-fragment", required=True)
    parser.add_argument("--p4-kinematics", required=True)
    parser.add_argument("--p4-r-validation", required=True)
    parser.add_argument("--k5-r-validation", required=True)
    parser.add_argument("--k5-summary", required=True)
    parser.add_argument("--baseline-r-validation", required=True)
    parser.add_argument("--benchmark-r-validation", required=True)
    parser.add_argument("--mechanism-r-validation", required=True)
    parser.add_argument("--terminal-zero-pair", required=True)
    parser.add_argument("--location-map", required=True)
    parser.add_argument("--original-comments", required=True)
    parser.add_argument("--evidence-root", action="append", default=[])
    return parser.parse_args()


def main() -> int:
    """Write a completed response bound to the same evidence as the final manuscript."""
    args = parse_args()
    shared = load_manuscript_generator()
    provenance_path = Path(args.provenance).resolve()
    provenance, inputs = shared.load_provenance(
        provenance_path,
        tuple(Path(root).resolve() for root in args.evidence_root),
    )
    manuscript_replacements = shared.build_replacements(provenance, inputs)
    r_terminal_validations = shared.load_r_terminal_validations(
        Path(args.p4_r_validation),
        Path(args.k5_r_validation),
        Path(args.k5_summary),
    )
    r_parameter_scan_validation = shared.load_r_parameter_scan_validation(
        Path(args.baseline_r_validation)
    )
    r_completed_benchmark_validation = (
        shared.load_r_completed_benchmark_validation(
            Path(args.benchmark_r_validation), provenance, Path(args.template)
        )
    )
    r_completed_mechanism_validation = (
        shared.load_r_completed_mechanism_validation(
            Path(args.mechanism_r_validation),
            Path(args.terminal_zero_pair),
            provenance,
            inputs,
        )
    )
    temporal_fragment = Path(args.high_loading_temporal_fragment).resolve()
    p4_kinematics = Path(args.p4_kinematics).resolve()
    temporal_paragraph = load_terminal_temporal_response(
        temporal_fragment, p4_kinematics
    )
    manuscript_replacements[
        "@@INSERT_HIGH_LOADING_POSTFEED_VOLUME_BALANCE@@"
    ] = temporal_paragraph
    pairwise_summary = Path(args.pairwise_summary).resolve()
    pairwise_completion = Path(args.pairwise_completion).resolve()
    pairwise_robustness = pairwise_summary.with_name(
        "pairwise_model_form_condition_robustness.csv"
    )
    pairwise_response = load_pairwise_response(
        pairwise_summary, pairwise_completion
    )
    r_pairwise_validation = shared.load_r_pairwise_validation(
        Path(args.pairwise_r_validation), pairwise_summary
    )
    replacements = build_response_replacements(
        manuscript_replacements, pairwise_response
    )
    template = Path(args.template).resolve()
    location_map = Path(args.location_map).resolve()
    original_comments = Path(args.original_comments).resolve()
    original_comment_record, original_comment_count = load_original_comments(
        original_comments, template.read_text(encoding="utf-8")
    )
    location_section, location_count = load_response_location_map(
        location_map, template.read_text(encoding="utf-8")
    )
    out = Path(args.out).resolve()
    populate_response(template, replacements, out, location_section)

    out_provenance = Path(args.out_provenance).resolve()
    out_provenance.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generator": str(Path(__file__).resolve()),
        "upstream_provenance": {
            "path": str(provenance_path),
            "sha256": shared.sha256(provenance_path),
        },
        "pairwise_interaction_evidence": {
            "summary": {
                "path": str(pairwise_summary),
                "sha256": shared.sha256(pairwise_summary),
            },
            "completion": {
                "path": str(pairwise_completion),
                "sha256": shared.sha256(pairwise_completion),
            },
            "condition_robustness": {
                "path": str(pairwise_robustness),
                "sha256": shared.sha256(pairwise_robustness),
            },
        },
        "high_loading_temporal_evidence": {
            "fragment": {
                "path": str(temporal_fragment),
                "sha256": shared.sha256(temporal_fragment),
            },
            "kinematics": {
                "path": str(p4_kinematics),
                "sha256": shared.sha256(p4_kinematics),
            },
        },
        "geometry_transport_interplay_evidence": {
            "summary": {
                "path": str(inputs["geometry_interplay"]),
                "sha256": shared.sha256(inputs["geometry_interplay"]),
            }
        },
        "r_terminal_validation_evidence": r_terminal_validations,
        "r_parameter_scan_validation_evidence": r_parameter_scan_validation,
        "r_completed_benchmark_validation_evidence": (
            r_completed_benchmark_validation
        ),
        "r_completed_mechanism_validation_evidence": (
            r_completed_mechanism_validation
        ),
        "r_pairwise_validation_evidence": r_pairwise_validation,
        "template": {"path": str(template), "sha256": shared.sha256(template)},
        "manuscript_change_locations": {
            "path": str(location_map),
            "sha256": shared.sha256(location_map),
            "comment_count": location_count,
        },
        "original_reviewer_comments": {
            "path": str(original_comments),
            "sha256": shared.sha256(original_comments),
            "comment_count": original_comment_count,
            "source_record": original_comment_record["resolved_source_record"],
            "source_line_range": original_comment_record["source_line_range"],
            "source_excerpt_sha256": original_comment_record[
                "source_excerpt_sha256"
            ],
        },
        "output": {"path": str(out), "sha256": shared.sha256(out)},
        "replacement_tokens": sorted(replacements),
        "response_source_tokens": {
            response_token: list(source_tokens)
            for response_token, source_tokens in RESPONSE_SOURCES.items()
        },
        "all_response_results_generated_from_audited_evidence": True,
        "submission_role": (
            "Internal point-by-point record for the rebuilt manuscript; not a "
            "supplementary scientific evidence file."
        ),
    }
    out_provenance.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
