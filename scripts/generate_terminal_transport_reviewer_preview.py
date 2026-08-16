#!/usr/bin/env python3
"""Populate completed P1/P2/M2 fields in an internal reviewer-response preview."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


TOKENS = (
    "@@INSERT_COMPLETED_DESCRIPTOR_MODEL_COMPARISON@@",
    "@@INSERT_COMPLETED_35_CASE_AND_REALIZATION_STATISTICS@@",
    "@@INSERT_COMPLETED_OBSERVATION_WINDOW_RESULTS@@",
    "@@INSERT_COMPLETED_PAIRWISE_MODEL_FORM_INTERACTIONS@@",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def named(rows: list[dict], model: str) -> dict:
    return next(row for row in rows if row["model"] == model)


def build(root: Path) -> tuple[dict[str, str], dict]:
    tables = root / "results/production/open_outlet_evidence/tables"
    claims_path = tables / "open_outlet_audited_claims.json"
    sources_path = tables / "open_outlet_synthesis_input_provenance.json"
    formal_path = root / "results/production/formal_case_gates/formal_case_gate_audit.json"
    pairwise_root = root / "results/production/pairwise_model_form_interactions"
    pairwise_path = pairwise_root / "pairwise_model_form_interactions_summary.json"
    pairwise_completion_path = pairwise_root / "PAIRWISE_MODEL_FORM_INTERACTIONS_COMPLETE.json"
    inputs = (
        claims_path,
        sources_path,
        formal_path,
        pairwise_path,
        pairwise_completion_path,
    )
    claims, sources, formal, pairwise, pairwise_completion = (
        load(path) for path in inputs
    )
    if (
        claims.get("baseline_cases") != 25
        or formal.get("all_35_formal_case_gates_passed") is not True
        or formal.get("passed_case_count") != 35
        or sources.get("status") != "complete_terminal_synthesis_sources"
        or sources.get("case_count") != 35
        or pairwise.get("status") != "complete_pairwise_model_form_interactions"
        or pairwise.get("pairwise_contrast_count") != 9
        or pairwise_completion.get("status") != "complete"
        or pairwise_completion.get("artifacts", {}).get(pairwise_path.name)
        != sha256(pairwise_path)
    ):
        raise ValueError("Reviewer preview requires complete 35/35 evidence")

    case_rows = claims["model_ranking_by_case_loocv_rmse"]
    size_rows = claims["model_ranking_by_held_out_size_level_rmse"]
    velocity_rows = claims["model_ranking_by_held_out_velocity_level_rmse"]
    packing_rows = claims["model_ranking_by_independent_packing_transfer_rmse"]
    case_best, case_fdw = case_rows[0], named(case_rows, "force_ratio_only")
    size_best, size_fdw = size_rows[0], named(size_rows, "force_ratio_only")
    verdict = claims["fdw_descriptor_robustness"]
    near = claims["near_equal_fdw_pair_comparison"]
    response = claims["baseline_response_range"]
    monotonic = claims["monotonicity"]
    effect = claims["controlled_effect_scale_audit"]
    decomposition = effect["two_factor_descriptive_decomposition"]
    sensitivity = claims["realization_and_window_sensitivity"]
    release = sensitivity["release_seed"][0]
    pack_central = next(
        row
        for row in sensitivity["packing_realization"]
        if abs(row["df_over_dp"] - 0.0225) < 1e-12
    )
    windows = sensitivity["observation_window"]
    levels = claims["operational_criterion_sensitivity"]["reporting_level_summary"]

    replacements = {
        TOKENS[0]: (
            "The complete seven-model comparison does not support $F_d/W$ as "
            "a robust standalone index. In case leave-one-out prediction, "
            f"`{case_best['model']}` was best (RMSE "
            f"{case_best['rmse_loocv_btc']:.6g}), while `force_ratio_only` "
            f"ranked {case_fdw['rank']} (RMSE {case_fdw['rmse_loocv_btc']:.6g}). "
            f"Holding out complete size levels selected `{size_best['model']}` "
            f"(RMSE {size_best['rmse_btc']:.6g}), again ahead of the "
            f"{size_fdw['rank']}-ranked force-ratio model. The force-ratio model "
            f"was instead best for complete-velocity holdout (RMSE "
            f"{velocity_rows[0]['rmse_btc']:.6g}) and independent-bed transfer "
            f"(RMSE {packing_rows[0]['rmse_btc']:.6g}). The predeclared verdict "
            f"is `{verdict['verdict']}`. Among {near['pair_count']} near-equal "
            f"$F_d/W$ pairs, {near['btc_nonzero_state_discordant_pairs']} differed "
            "in whether any crossing occurred, so equal force ratio did not imply "
            "equal finite-window transport."
        ),
        TOKENS[1]: (
            "All 35 trajectories reached their declared endpoints and passed "
            "particle accounting and the formal numerical checks. In the complete "
            f"25-case matrix, {response['cases_with_nonzero_btc']} cases had "
            f"non-zero BTC at 0.04 s and the maximum was {response['btc_max']:.4f}. "
            f"Velocity ordering was monotonic in {monotonic['velocity_monotonic_sequences']}/"
            f"{monotonic['velocity_sequences']} sequences and size ordering in "
            f"{monotonic['size_monotonic_sequences']}/{monotonic['size_sequences']}; "
            "the sole exception is reported rather than smoothed. The exact "
            f"case-grid decomposition assigned {100*decomposition['size_main_effect_fraction']:.2f}%, "
            f"{100*decomposition['velocity_main_effect_fraction']:.2f}% and "
            f"{100*decomposition['nonadditive_remainder_fraction']:.2f}% to size, "
            "velocity and the non-additive remainder, respectively; with one "
            "trajectory per cell this is descriptive, not an inferential interaction "
            f"test. Five release realizations spanned BTC {release['btc_min']:.6f}--"
            f"{release['btc_max']:.6f}, whereas the three independent packings at "
            f"the central condition spanned {pack_central['btc_min']:.6f}--"
            f"{pack_central['btc_max']:.6f}. These ranges are not population "
            "confidence intervals."
        ),
        TOKENS[2]: (
            "Observation duration materially changed the reported response. Across "
            "three matched release realizations, mean BTC increased from "
            f"{windows[0]['btc_mean']:.6f} at 0.04 s to "
            f"{windows[1]['btc_mean']:.6f} at 0.08 s and "
            f"{windows[2]['btc_mean']:.6f} at 0.12 s. All three realizations "
            "reached the 0.5%, 1% and 2% count levels by 0.12 s. Median first "
            f"attainment times were {levels[0]['first_reached_time_median_s']:.5f}, "
            f"{levels[1]['first_reached_time_median_s']:.5f} and "
            f"{levels[2]['first_reached_time_median_s']:.5f} s, with saved-frame "
            f"interval widths no larger than "
            f"{max(row['first_reached_time_interval_width_max_s'] for row in levels):.5f} s. "
            "These are finite-count reporting markers, not critical thresholds."
        ),
        TOKENS[3]: (
            f"All {pairwise['pairwise_contrast_count']} predeclared two-factor "
            "model-form contrasts reached the common 0.04 s analysis horizon. "
            "The maximum absolute BTC interaction was "
            f"{pairwise['maximum_absolute_btc_interaction']:.5f}, equivalent to "
            f"{pairwise['maximum_absolute_btc_interaction_particle_count']} outlet "
            "events; "
            f"{pairwise['interactions_exceeding_one_particle_btc_resolution']} "
            "contrasts exceeded one-event resolution and "
            f"{pairwise['rmst_interactions_with_resolved_direction']} RMST "
            "intervals excluded zero. Particle-level accounting found "
            f"{pairwise['btc_interactions_with_particle_level_cancellation']} "
            "contrasts with opposing contributions. Across the three fixed "
            f"states, {pairwise['btc_contrasts_with_condition_sign_reversal']} "
            "model pairs reversed BTC-interaction sign and none retained one "
            "non-zero sign throughout. These are descriptive fixed-state "
            "contrasts, not population-level significance tests, and the design "
            "does not estimate a three-factor interaction."
        ),
    }
    record = {
        "schema_version": 2,
        "status": "complete_terminal_transport_m2_reviewer_preview_sources",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "replaced_tokens": list(TOKENS),
        "remaining_terminal_dependencies": ["P4", "K5"],
        "inputs": {
            str(path.relative_to(root)): {"sha256": sha256(path)} for path in inputs
        },
    }
    return replacements, record


def render(template: str, replacements: dict[str, str]) -> str:
    text = (
        "# INTERNAL PRECOMPLETION REVIEWER-RESPONSE PREVIEW\n\n"
        "P1/P2/M2 terminal evidence is populated below. P4/K5-dependent fields remain "
        "explicitly unresolved; this file is not for submission.\n\n"
        + template
    )
    for token, paragraph in replacements.items():
        wrapped = f"`{token}`"
        if text.count(wrapped) != 1:
            raise ValueError(f"Expected one wrapped token: {token}")
        text = text.replace(wrapped, paragraph)
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--out-provenance", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    replacements, record = build(root)
    output = render(args.template.read_text(encoding="utf-8"), replacements)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(output, encoding="utf-8")
    record["template"] = {
        "path": str(args.template.resolve()),
        "sha256": sha256(args.template),
    }
    record["output"] = {"path": str(args.out.resolve()), "sha256": sha256(args.out)}
    args.out_provenance.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
