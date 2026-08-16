#!/usr/bin/env python3
"""Verify that working-manuscript descriptor claims match completed evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one source file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_tex(path: Path) -> str:
    """Collapse TeX whitespace while retaining commands and punctuation."""
    return re.sub(r"\s+", " ", path.read_text(encoding="utf-8")).strip()


def model_phrase(model: str) -> str:
    """Map evidence identifiers to the wording used in the working Results."""
    mapping = {
        "force_plus_geometry": "force-plus-geometry",
        "size_velocity_interaction": "size--velocity interaction",
        "force_ratio_only": "force-ratio",
        "velocity_only": "velocity-only",
        "size_only": "size-only",
        "intercept_only": "intercept-only",
        "pore_transit_stokes_only": "pore-transit-Stokes",
    }
    try:
        return mapping[model]
    except KeyError as exc:
        raise ValueError(f"unknown descriptor model: {model}") from exc


def fmt(value: float) -> str:
    """Use the six-significant-digit format frozen in the working manuscript."""
    return format(float(value), ".6g")


def add_check(checks: list[dict[str, Any]], name: str, expected: str, text: str) -> None:
    """Append one exact normalized-text check."""
    checks.append({"name": name, "passed": expected in text, "expected": expected})


def verify(
    claims_path: Path,
    results_path: Path,
    conclusions_path: Path,
    mechanism_path: Path,
) -> dict[str, Any]:
    """Build a machine-readable claim-to-prose consistency record."""
    claims = json.loads(claims_path.read_text(encoding="utf-8"))
    results = normalized_tex(results_path)
    conclusions = normalized_tex(conclusions_path)
    mechanism = normalized_tex(mechanism_path)

    case = claims["model_ranking_by_case_loocv_rmse"]
    size = claims["model_ranking_by_held_out_size_level_rmse"]
    velocity = claims["model_ranking_by_held_out_velocity_level_rmse"]
    packing = claims["model_ranking_by_independent_packing_transfer_rmse"]
    near = claims["near_equal_fdw_pair_comparison"]
    robustness = claims["fdw_descriptor_robustness"]

    case_fdw = next(row for row in case if row["model"] == "force_ratio_only")
    size_fdw = next(row for row in size if row["model"] == "force_ratio_only")
    velocity_fdw = next(row for row in velocity if row["model"] == "force_ratio_only")
    packing_fdw = next(row for row in packing if row["model"] == "force_ratio_only")

    checks: list[dict[str, Any]] = []
    add_check(
        checks,
        "case_holdout_best_model_and_rmse",
        f"the {model_phrase(case[0]['model'])} model was best "
        f"($\\mathrm{{RMSE}}={fmt(case[0]['rmse_loocv_btc'])}$)",
        results,
    )
    add_check(
        checks,
        "case_holdout_fdw_rank_and_rmse",
        f"force-ratio model ranked {case_fdw['rank']} "
        f"($\\mathrm{{RMSE}}={fmt(case_fdw['rmse_loocv_btc'])}$)",
        results,
    )
    add_check(
        checks,
        "size_holdout_best_model_and_rmse",
        f"selected the {model_phrase(size[0]['model'])} model "
        f"($\\mathrm{{RMSE}}={fmt(size[0]['rmse_btc'])}$)",
        results,
    )
    add_check(
        checks,
        "size_holdout_fdw_rank_and_rmse",
        f"third-ranked force-ratio model "
        f"($\\mathrm{{RMSE}}={fmt(size_fdw['rmse_btc'])}$)",
        results,
    )
    add_check(
        checks,
        "velocity_holdout_fdw_best_and_rmse",
        "force-ratio model was best for complete-velocity holdout "
        f"($\\mathrm{{RMSE}}={fmt(velocity_fdw['rmse_btc'])}$)",
        results,
    )
    add_check(
        checks,
        "independent_bed_fdw_best_and_rmse",
        "transfer to b501 and b601 "
        f"($\\mathrm{{RMSE}}={fmt(packing_fdw['rmse_btc'])}$)",
        results,
    )
    verdict = robustness["verdict"]
    expected_verdict = "not_supported_as_robust_index"
    checks.append(
        {
            "name": "predeclared_robustness_verdict",
            "passed": verdict == expected_verdict,
            "expected": expected_verdict,
            "observed": verdict,
        }
    )
    verdict_sentence = (
        "The predeclared four-mode assessment did not support $F_d/W$ as a "
        "robust standalone index."
    )
    add_check(checks, "results_uses_bounded_fdw_verdict", verdict_sentence, results)
    add_check(
        checks,
        "conclusions_uses_bounded_fdw_verdict",
        verdict_sentence,
        conclusions,
    )
    add_check(
        checks,
        "near_equal_fdw_pair_count_and_mismatch",
        f"Among {near['pair_count']} pairs matched within "
        f"{100.0 * near['maximum_relative_fdw_mismatch']:.2f}\\% in $F_d/W$",
        results,
    )
    add_check(
        checks,
        "near_equal_fdw_crossing_discordance",
        f"{near['btc_nonzero_state_discordant_pairs']} differed in whether any crossing occurred",
        results,
    )
    add_check(
        checks,
        "near_equal_fdw_front_difference",
        "median absolute difference in the 99th-percentile front was "
        f"{near['median_absolute_x99_difference_over_dp']:.3f}$d_p$",
        results,
    )
    add_check(
        checks,
        "mechanism_table_retains_nonuniversal_interpretation",
        "$F_d/W$ is a useful mobility coordinate, but not a robust standalone predictor.",
        mechanism,
    )

    failed = [row["name"] for row in checks if not row["passed"]]
    return {
        "schema_version": 1,
        "status": "passed" if not failed else "failed",
        "checks_passed": len(checks) - len(failed),
        "checks_total": len(checks),
        "failed_checks": failed,
        "checks": checks,
        "sources": {
            "claims": {"path": str(claims_path), "sha256": sha256(claims_path)},
            "results": {"path": str(results_path), "sha256": sha256(results_path)},
            "conclusions": {
                "path": str(conclusions_path),
                "sha256": sha256(conclusions_path),
            },
            "mechanism": {"path": str(mechanism_path), "sha256": sha256(mechanism_path)},
        },
        "scope": (
            "Completed seven-model descriptor comparison only; this record does not "
            "supply the pending P4 or K5 terminal evidence."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--conclusions", required=True, type=Path)
    parser.add_argument("--mechanism", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = verify(args.claims, args.results, args.conclusions, args.mechanism)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"descriptor-claim consistency: {report['checks_passed']}/"
        f"{report['checks_total']} passed"
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

