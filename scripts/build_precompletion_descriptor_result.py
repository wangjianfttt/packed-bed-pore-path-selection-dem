#!/usr/bin/env python3
"""Build a quarantined Claim 4 result from the complete descriptor inputs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pandas as pd


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(path: Path, name: str):
    """Load one sibling analysis module without changing sys.path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_json(path: Path) -> Any:
    """Read one JSON document."""
    return json.loads(path.read_text(encoding="utf-8"))


def build_model_rows(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert raw model results to the manuscript generator's claim schema."""
    return [
        {
            "rank": rank,
            "model": str(model["model"]),
            "rmse_loocv_btc": float(model["rmse_loocv_btc"]),
            "mae_loocv_btc": float(model["mae_loocv_btc"]),
            "rmse_held_out_size_level_btc": float(
                model["held_out_size_level_cv"]["rmse_btc"]
            ),
            "rmse_held_out_velocity_level_btc": float(
                model["held_out_velocity_level_cv"]["rmse_btc"]
            ),
            "rmse_independent_packing_transfer_btc": float(
                model["independent_packing_transfer"]["rmse_btc"]
            ),
            "aic_binomial_conditional": float(model["aic_binomial"]),
            "bic_binomial_conditional": float(model["bic_binomial"]),
        }
        for rank, model in enumerate(
            sorted(models, key=lambda item: float(item["rmse_loocv_btc"])),
            start=1,
        )
    ]


def build_result(
    models_path: Path,
    partial_claims_path: Path,
    effect_scale_path: Path,
    near_equal_pairs_path: Path,
    synthesis_script: Path,
    manuscript_generator: Path,
) -> tuple[dict[str, Any], str]:
    """Validate the 34/35 boundary and derive the frozen descriptor outcome."""
    models = load_json(models_path)
    partial_claims = load_json(partial_claims_path)
    effect_scale = load_json(effect_scale_path)
    near_equal_pairs = pd.read_csv(near_equal_pairs_path)
    if not isinstance(models, list):
        raise ValueError("Mechanistic model comparison must be a JSON list")

    synthesis = load_module(synthesis_script, "paper1_descriptor_synthesis")
    generator = load_module(manuscript_generator, "paper1_descriptor_prose")
    model_names = {str(model.get("model", "")) for model in models}
    if model_names != set(synthesis.CANDIDATE_MODELS):
        raise ValueError("Descriptor result does not contain all seven frozen models")
    if any("independent_packing_transfer" not in model for model in models):
        raise ValueError("Descriptor result lacks independent-bed transfer")

    expected_partial = (
        partial_claims.get("status") == "partial_insufficient_for_manuscript_claims"
        and partial_claims.get("manuscript_claims_allowed") is False
        and int(partial_claims.get("complete_run_count", -1)) == 34
        and int(partial_claims.get("baseline_case_count", -1)) == 25
        and effect_scale.get("status")
        == "partial_insufficient_for_effect_scale_claim"
        and effect_scale.get("manuscript_claims_allowed") is False
        and int(effect_scale.get("release_realizations", -1)) == 4
        and int(effect_scale.get("required_release_realizations", -1)) == 5
        and int(effect_scale.get("packing_realizations", -1)) == 3
    )
    if not expected_partial:
        raise ValueError("Inputs do not describe the expected 34/35 boundary")

    robustness = synthesis.descriptor_robustness_verdict(models)
    pair_summary = synthesis.summarize_near_equal_fdw_pairs(near_equal_pairs)
    if int(pair_summary["pair_count"]) != 8:
        raise ValueError("Complete 25-cell matrix must yield eight near-equal pairs")
    claims = {
        "model_ranking_by_case_loocv_rmse": build_model_rows(models),
        "fdw_descriptor_robustness": robustness,
        "near_equal_fdw_pair_comparison": pair_summary,
    }
    paragraph = generator.force_ratio_interpretation(claims)
    result = {
        "schema_version": 1,
        "status": "precompletion_descriptor_result",
        "manuscript_claims_allowed": False,
        "complete_run_count": 34,
        "required_complete_run_count": 35,
        "baseline_case_count": 25,
        "release_realizations": 4,
        "required_release_realizations": 5,
        "descriptor_result_is_numerically_fixed": True,
        "formal_manuscript_release_pending": True,
        "fdw_descriptor_robustness": robustness,
        "near_equal_fdw_pair_comparison": pair_summary,
        "model_ranking_by_case_loocv_rmse": claims[
            "model_ranking_by_case_loocv_rmse"
        ],
        "rendered_results_paragraph": paragraph,
        "sources_sha256": {
            "mechanistic_model_comparison": sha256(models_path),
            "partial_audited_claims": sha256(partial_claims_path),
            "partial_effect_scale_status": sha256(effect_scale_path),
            "near_equal_fdw_pairs": sha256(near_equal_pairs_path),
            "synthesis_script": sha256(synthesis_script),
            "manuscript_generator": sha256(manuscript_generator),
        },
        "scope": (
            "The four descriptor validation inputs are complete and fix the "
            "numerical outcome. The paragraph remains quarantined until the "
            "fifth release realization and formal 35/35 synthesis complete."
        ),
    }
    return result, paragraph


def parse_args() -> argparse.Namespace:
    """Parse explicit evidence and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True)
    parser.add_argument("--partial-claims", required=True)
    parser.add_argument("--effect-scale", required=True)
    parser.add_argument("--near-equal-pairs", required=True)
    parser.add_argument("--synthesis-script", required=True)
    parser.add_argument("--manuscript-generator", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-tex", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the machine result and the quarantined English paragraph."""
    args = parse_args()
    result, paragraph = build_result(
        Path(args.models),
        Path(args.partial_claims),
        Path(args.effect_scale),
        Path(args.near_equal_pairs),
        Path(args.synthesis_script),
        Path(args.manuscript_generator),
    )
    out_json = Path(args.out_json)
    out_tex = Path(args.out_tex)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    out_tex.write_text(
        "% Precompletion Claim 4 paragraph; not for formal manuscript release.\n"
        + paragraph
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
