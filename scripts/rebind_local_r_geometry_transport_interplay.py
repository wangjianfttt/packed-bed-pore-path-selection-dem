#!/usr/bin/env python3
"""Bind the locally rendered R-only K5 figure to terminal numerical tables."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(path: Path) -> None:
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--r-script", required=True)
    parser.add_argument("--completion", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    r_script = Path(args.r_script).resolve()
    completion_path = Path(args.completion).resolve()
    numeric = (
        root / "geometry_transport_interplay_all_cases.csv",
        root / "geometry_transport_interplay.csv",
        root / "geometry_transport_interplay.json",
    )
    figure = tuple(
        root / f"geometry_transport_interplay.{suffix}"
        for suffix in ("pdf", "eps", "tiff", "png", "svg")
    )
    supporting = (
        root / "geometry_transport_interplay_figure_source_data.csv",
        root / "geometry_transport_interplay_qa.txt",
        root / "geometry_transport_interplay_r_validation.json",
    )
    for path in (*numeric, *figure, *supporting, r_script, completion_path):
        require(path)

    summary = json.loads(numeric[2].read_text(encoding="utf-8"))
    if not (
        summary.get("status")
        == "complete_loading_branch_geometry_transport_interplay"
        and summary.get("loading_branch_design_complete") is True
        and int(summary.get("completed_case_count", 0)) == 5
    ):
        raise ValueError("K5 numerical summary is not the terminal five-case result")
    qa = dict(
        line.split("=", 1)
        for line in supporting[1].read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    r_validation = json.loads(supporting[2].read_text(encoding="utf-8"))
    if not (
        qa.get("status") == "complete_terminal_k5_figure"
        and qa.get("manuscript_claims_allowed") == "true"
        and qa.get("backend") == "R_only"
        and qa.get("case_count") == "5"
        and qa.get("static_size_level_count") == "2"
        and qa.get("r_loading_shape_validation_passed") == "true"
        and qa.get("r_loading_shape_check_count") == "10"
        and qa.get("r_equal_count_direction_passed") == "true"
        and qa.get("equal_count_direction_classification")
        == summary.get("equal_count_direction", {}).get("classification")
        and abs(
            float(qa.get("near_matched_pair_intended_relative_loading_mismatch", "nan"))
            - 2.0 / 9.0
        )
        <= 1.0e-12
        and abs(
            float(qa.get("near_matched_pair_achieved_relative_loading_mismatch", "nan"))
            - 2.0 / 9.0
        )
        <= 1.0e-12
        and qa.get("near_matched_pair_insertion_completion_fraction") == "1,1"
        and r_validation.get("status") == "complete_terminal_k5_r_validation"
        and r_validation.get("backend") == "R_only"
        and r_validation.get("terminal_mode") is True
        and r_validation.get("all_loading_shape_checks_passed") is True
        and r_validation.get("equal_count_direction_passed") is True
        and r_validation.get("equal_count_direction", {}).get("classification")
        == summary.get("equal_count_direction", {}).get("classification")
        and int(r_validation.get("loading_shape_check_count", 0)) == 10
    ):
        raise ValueError("R-only K5 figure QA is incomplete")

    original = json.loads(completion_path.read_text(encoding="utf-8"))
    original_artifacts = original.get("artifacts", {})
    if original.get("status") != "complete" or not isinstance(original_artifacts, dict):
        raise ValueError("Remote K5 numerical completion is invalid")
    for path in numeric:
        matches = [
            digest
            for name, digest in original_artifacts.items()
            if Path(name).name == path.name
        ]
        if len(matches) != 1 or matches[0] != sha256(path):
            raise ValueError(f"Remote K5 numerical hash mismatch: {path.name}")

    all_artifacts = (*numeric, *figure, *supporting)
    record = {
        **original,
        "schema_version": max(int(original.get("schema_version", 1)), 2),
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_count": len(all_artifacts),
        "artifacts": {str(path): sha256(path) for path in all_artifacts},
        "local_figure_render": {
            "backend": "R_only",
            "r_script": str(r_script),
            "r_script_sha256": sha256(r_script),
            "terminal_mode": True,
            "source_data_row_count": 5,
            "static_size_level_count": 2,
            "loading_shape_check_count": 10,
            "equal_count_direction_passed": True,
            "equal_count_direction_classification": summary[
                "equal_count_direction"
            ]["classification"],
            "independent_r_validation": str(supporting[2]),
            "independent_r_validation_sha256": sha256(supporting[2]),
        },
    }
    temporary = completion_path.with_suffix(completion_path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(completion_path)
    print(f"K5_R_FIGURE_BINDING_COMPLETE artifacts={len(all_artifacts)}")


if __name__ == "__main__":
    main()
