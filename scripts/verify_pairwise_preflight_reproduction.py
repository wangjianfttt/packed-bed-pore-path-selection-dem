#!/usr/bin/env python3
"""Require terminal M2 analysis to reproduce the locked 0.04 s preflight."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


COMPARE_FILES = (
    "pairwise_model_form_interactions.csv",
    "pairwise_model_form_condition_robustness.csv",
)


def sha256(path: Path) -> str:
    """Return one file's SHA-256 digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(preflight: Path, final: Path) -> dict[str, object]:
    """Verify preflight provenance and byte-identical terminal interactions."""
    preflight = preflight.resolve()
    final = final.resolve()
    if (preflight / "PAIRWISE_MODEL_FORM_INTERACTIONS_COMPLETE.json").exists():
        raise ValueError("Preflight directory contains a forbidden completion file")
    if (preflight / "pairwise_model_form_interactions_fragment.tex").exists():
        raise ValueError("Preflight directory contains a manuscript-ready fragment")

    marker_path = preflight / "PARTIAL_PAIRWISE_HORIZON_PREFLIGHT.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if (
        marker.get("status") != "partial_horizon_preflight"
        or marker.get("manuscript_claims_allowed") is not False
        or marker.get("formal_completion_marker_written") is not False
        or marker.get("parent_terminal_stability_required") is not True
    ):
        raise ValueError("Preflight marker does not preserve its nonterminal scope")
    recorded = marker.get("artifacts")
    if not isinstance(recorded, dict):
        raise ValueError("Preflight marker lacks artifact hashes")
    for name, expected in recorded.items():
        path = preflight / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Preflight artifact changed after locking: {name}")

    preflight_summary = json.loads(
        (preflight / "pairwise_model_form_interactions_summary.json").read_text(
            encoding="utf-8"
        )
    )
    if (
        preflight_summary.get("status")
        != "partial_horizon_preflight_parent_trajectories_incomplete"
        or preflight_summary.get("manuscript_claims_allowed") is not False
    ):
        raise ValueError("Preflight summary is not explicitly nonterminal")
    final_summary = json.loads(
        (final / "pairwise_model_form_interactions_summary.json").read_text(
            encoding="utf-8"
        )
    )
    if final_summary.get("status") != "complete_pairwise_model_form_interactions":
        raise ValueError("Terminal pairwise summary is not complete")

    comparisons: dict[str, dict[str, object]] = {}
    for name in COMPARE_FILES:
        preflight_path = preflight / name
        final_path = final / name
        if not preflight_path.is_file() or not final_path.is_file():
            raise FileNotFoundError(name)
        preflight_sha = sha256(preflight_path)
        final_sha = sha256(final_path)
        identical = preflight_sha == final_sha
        comparisons[name] = {
            "preflight_sha256": preflight_sha,
            "terminal_sha256": final_sha,
            "byte_identical": identical,
        }
        if not identical:
            raise ValueError(
                f"Terminal common-horizon result differs from preflight: {name}"
            )
    return {
        "schema_version": 1,
        "status": "terminal_common_horizon_reproduces_preflight",
        "analysis_horizon_s": float(marker["analysis_horizon_s"]),
        "preflight_marker_sha256": sha256(marker_path),
        "compared_file_count": len(comparisons),
        "all_compared_files_byte_identical": True,
        "comparisons": comparisons,
    }


def parse_args() -> argparse.Namespace:
    """Parse preflight, terminal result and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", required=True)
    parser.add_argument("--final", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Verify and write the reproduction record atomically."""
    args = parse_args()
    result = verify(Path(args.preflight), Path(args.final))
    out = Path(args.out)
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
