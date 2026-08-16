#!/usr/bin/env python3
"""Resolve the formal transport model from three paired sensitivity decisions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


DECISIONS = {
    "finite_re": {
        "retain": "retain_axial_stokes_baseline",
        "activate": "activate_finite_re_matrix",
        "replacement": "finite_re_drag",
        "single_route": "use_finite_re_matrix",
    },
    "full_vector": {
        "retain": "retain_axial_baseline",
        "activate": "activate_full_vector_matrix",
        "replacement": "full_vector_drag",
        "single_route": "use_full_vector_matrix",
    },
    "dynamic_bed": {
        "retain": "retain_frozen_bed",
        "activate": "activate_dynamic_bed_matrix",
        "replacement": "dynamic_bed",
        "single_route": "use_dynamic_bed_matrix",
    },
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one decision file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_decision(path: Path, branch: str) -> tuple[str, dict[str, object]]:
    """Load and validate one three-case model-form decision."""
    if branch not in DECISIONS:
        raise ValueError(f"Unknown model-form branch: {branch}")
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if int(data.get("schema_version", -1)) != 2:
        raise ValueError(f"{branch} decision does not use the terminal-evidence schema")
    decision = str(data.get("decision", ""))
    allowed = {DECISIONS[branch]["retain"], DECISIONS[branch]["activate"]}
    if decision not in allowed:
        raise ValueError(f"Invalid {branch} decision: {decision!r}")
    if int(data.get("paired_case_count", -1)) != 3:
        raise ValueError(f"{branch} decision does not contain three paired cases")
    if int(data.get("contingency_case_count", -1)) != 35:
        raise ValueError(f"{branch} decision does not reference a 35-case matrix")
    limits = data.get("limits", {})
    if not isinstance(limits, dict):
        raise ValueError(f"{branch} decision lacks sensitivity limits")
    if float(limits.get("max_abs_delta_btc", -1.0)) != 0.05:
        raise ValueError(f"{branch} BTC limit changed")
    if float(limits.get("max_abs_relative_rmst_change", -1.0)) != 0.15:
        raise ValueError(f"{branch} RMST limit changed")
    terminal = data.get("terminal_evidence")
    if not isinstance(terminal, dict):
        raise ValueError(f"{branch} decision lacks terminal evidence")
    if int(terminal.get("expected_particle_count", -1)) != 3000:
        raise ValueError(f"{branch} terminal population is not 3000 particles")
    if not math.isclose(
        float(terminal.get("comparison_horizon_s", -1.0)), 0.04, abs_tol=1.0e-12
    ):
        raise ValueError(f"{branch} terminal comparison horizon is not 0.04 s")
    informative = int(terminal.get("event_informative_case_count", -1))
    zero_event = int(terminal.get("zero_event_pair_count", -1))
    diagnostics = terminal.get("case_diagnostics")
    if informative < 1 or informative + zero_event != 3:
        raise ValueError(f"{branch} terminal event information is insufficient")
    if not isinstance(diagnostics, list) or len(diagnostics) != 3:
        raise ValueError(f"{branch} decision lacks three case diagnostics")

    observed = data.get("observed")
    if not isinstance(observed, dict):
        raise ValueError(f"{branch} decision lacks observed maxima")
    observed_btc = float(observed.get("max_abs_delta_btc", float("nan")))
    observed_rmst = float(
        observed.get("max_abs_relative_rmst_change", float("nan"))
    )
    if not (math.isfinite(observed_btc) and math.isfinite(observed_rmst)):
        raise ValueError(f"{branch} observed maxima are not finite")
    if observed_btc < 0.0 or observed_rmst < 0.0:
        raise ValueError(f"{branch} observed maxima must be non-negative")
    evidence_activation = observed_btc > 0.05 or observed_rmst > 0.15
    expected_activation = decision == DECISIONS[branch]["activate"]
    if bool(data.get("activation_required")) is not expected_activation:
        raise ValueError(f"{branch} activation flag disagrees with its decision")
    if evidence_activation is not expected_activation:
        raise ValueError(f"{branch} decision disagrees with its observed maxima")
    return decision, data


def resolve(paths: dict[str, Path]) -> dict[str, object]:
    """Resolve a baseline, single-replacement, or combined-model route."""
    if set(paths) != set(DECISIONS):
        raise ValueError("All three model-form decisions are required")
    loaded: dict[str, dict[str, object]] = {}
    decisions: dict[str, str] = {}
    replacements: list[str] = []
    for branch, path in paths.items():
        decision, data = load_decision(path, branch)
        decisions[branch] = decision
        loaded[branch] = data
        if decision == DECISIONS[branch]["activate"]:
            replacements.append(str(DECISIONS[branch]["replacement"]))

    if not replacements:
        route = "retain_axial_stokes_frozen_baseline"
        prepared_single_matrix = None
        combined_matrix_required = False
    elif len(replacements) == 1:
        active_branch = next(
            branch
            for branch, decision in decisions.items()
            if decision == DECISIONS[branch]["activate"]
        )
        route = str(DECISIONS[active_branch]["single_route"])
        prepared_single_matrix = active_branch
        combined_matrix_required = False
    else:
        route = "combined_model_form_matrix_required"
        prepared_single_matrix = None
        combined_matrix_required = True

    return {
        "schema_version": 1,
        "status": "selected",
        "selected_at_utc": datetime.now(timezone.utc).isoformat(),
        "route": route,
        "decisions": decisions,
        "required_replacements": replacements,
        "replacement_count": len(replacements),
        "prepared_single_matrix": prepared_single_matrix,
        "combined_matrix_required": combined_matrix_required,
        "automatic_solver_launch_authorized": False,
        "interpretation": (
            "The baseline is retained only when all three paired comparisons meet "
            "their predeclared BTC and RMST limits. Multiple failed comparisons "
            "require one combined physical model; separate one-factor matrices "
            "cannot be selected post hoc."
        ),
        "sources": {
            branch: {
                "path": str(path.resolve()),
                "sha256": sha256(path),
            }
            for branch, path in paths.items()
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse the three decision files and route output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finite-re", required=True)
    parser.add_argument("--full-vector", required=True)
    parser.add_argument("--dynamic-bed", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Resolve and atomically write the formal model route."""
    args = parse_args()
    result = resolve(
        {
            "finite_re": Path(args.finite_re).resolve(),
            "full_vector": Path(args.full_vector).resolve(),
            "dynamic_bed": Path(args.dynamic_bed).resolve(),
        }
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
