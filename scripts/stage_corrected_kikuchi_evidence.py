#!/usr/bin/env python3
"""Stage verified corrected Kikuchi evidence into the production results tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd


EXPECTED_ROUTE = "stop_parameter_matrix_and_report_bounded_disagreement"
REQUIRED_ARTIFACTS = {
    "kikuchi_profile_stability.json",
    "published_dispersion_first_passage_events.csv",
    "published_dispersion_validation_metrics.csv",
    "radial_collection_profiles.csv",
    "published_dispersion_validation_figure.json",
    "published_dispersion_validation.pdf",
    "published_dispersion_validation.eps",
    "published_dispersion_validation.tiff",
    "published_dispersion_validation.png",
}
REGENERABLE_FIGURE_ARTIFACTS = {
    "published_dispersion_validation_figure.json",
    "published_dispersion_validation.pdf",
    "published_dispersion_validation.eps",
    "published_dispersion_validation.tiff",
    "published_dispersion_validation.png",
}
FIGURE_OUTPUT_SUFFIXES = {"pdf", "eps", "tiff", "png"}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_verify_completion(run_root: Path) -> tuple[dict[str, Any], Path]:
    """Load the completion record and verify every selected evidence artifact."""

    completion_path = run_root / "KIKUCHI_CORRECTED_EVIDENCE_COMPLETE.json"
    if not completion_path.is_file():
        raise FileNotFoundError(f"Missing corrected-evidence completion record: {completion_path}")
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    if completion.get("status") != "complete":
        raise ValueError("Corrected Kikuchi evidence is not marked complete")
    if completion.get("route") != EXPECTED_ROUTE:
        raise ValueError(f"Unexpected corrected Kikuchi route: {completion.get('route')!r}")

    selected = run_root / str(completion.get("selected_evidence_directory", ""))
    hashes = completion.get("artifacts_sha256")
    if not selected.is_dir() or not isinstance(hashes, dict) or not hashes:
        raise ValueError("Completion record does not define a valid selected evidence directory")
    missing_required = sorted(REQUIRED_ARTIFACTS.difference(hashes))
    if missing_required:
        raise ValueError(f"Completion record lacks required artifacts: {missing_required}")
    if completion.get("artifact_count") != len(hashes):
        raise ValueError("Completion artifact_count does not match artifacts_sha256")

    for name, expected in hashes.items():
        source = selected / name
        if not source.is_file():
            raise FileNotFoundError(f"Recorded corrected-evidence artifact is missing: {source}")
        actual = sha256(source)
        if actual != expected:
            raise ValueError(
                f"Corrected-evidence hash mismatch for {name}: expected {expected}, got {actual}"
            )
    return completion, selected


def verify_scientific_interpretation(selected: Path) -> dict[str, Any]:
    """Verify that the staged result records stable but bounded disagreement."""

    metrics = pd.read_csv(selected / "published_dispersion_validation_metrics.csv")
    if len(metrics) != 1:
        raise ValueError("Corrected Kikuchi metrics must contain exactly one selected run")
    row = metrics.iloc[0]
    required_truth = {
        "corrected_evidence_verified": True,
        "profile_stability_passed": True,
        "experiment_shape_agreement_passed": False,
    }
    for field, expected in required_truth.items():
        value = bool(row[field]) if field in row else None
        if value is not expected:
            raise ValueError(f"Unexpected {field}: expected {expected}, got {value}")
    if row.get("corrected_route") != EXPECTED_ROUTE:
        raise ValueError("Metrics and completion record select different corrected routes")

    return {
        "run_id": str(row["run_id"]),
        "crossed_count": int(row["crossed_count"]),
        "crossing_fraction": float(row["crossing_fraction"]),
        "rmse_normalized_by_experimental_range": float(
            row["rmse_normalized_by_experimental_range"]
        ),
        "correlation": float(row["correlation"]),
        "profile_stability_passed": True,
        "experiment_shape_agreement_passed": False,
    }


def verify_regenerated_figure(production: Path, selected_run: str) -> None:
    """Verify a restyled figure against its declared scientific inputs."""

    metadata_path = production / "published_dispersion_validation_figure.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not (
        metadata.get("status") == "complete_bounded_disagreement"
        and str(metadata.get("run_id", "")) == selected_run
        and metadata.get("profile_stability_passed") is True
        and metadata.get("experiment_shape_agreement_passed") is False
        and int(metadata.get("panel_count", 0)) == 4
    ):
        raise ValueError("Regenerated Kikuchi figure has inconsistent scientific scope")

    input_hashes = metadata.get("input_sha256")
    if not isinstance(input_hashes, dict) or len(input_hashes) < 4:
        raise ValueError("Regenerated Kikuchi figure lacks declared scientific inputs")
    for recorded, expected in input_hashes.items():
        recorded_path = Path(str(recorded))
        source = next(
            (
                candidate
                for candidate in (recorded_path, production / recorded_path.name)
                if candidate.is_file()
            ),
            None,
        )
        if source is None or sha256(source) != str(expected):
            raise ValueError(f"Regenerated Kikuchi figure input mismatch: {recorded}")

    output_hashes = metadata.get("output_sha256")
    if not isinstance(output_hashes, dict) or set(output_hashes) != FIGURE_OUTPUT_SUFFIXES:
        raise ValueError("Regenerated Kikuchi figure lacks a complete output declaration")
    for suffix in sorted(FIGURE_OUTPUT_SUFFIXES):
        output = production / f"published_dispersion_validation.{suffix}"
        if not output.is_file() or sha256(output) != str(output_hashes[suffix]):
            raise ValueError(f"Regenerated Kikuchi figure output mismatch: {output}")


def refresh_production_record(out_dir: Path) -> dict[str, Any]:
    """Refresh staged hashes after a verified figure-only regeneration."""

    completion_path = out_dir / "KIKUCHI_CORRECTED_EVIDENCE_COMPLETE.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    hashes = completion.get("artifacts_sha256")
    if not (
        completion.get("status") == "complete"
        and completion.get("route") == EXPECTED_ROUTE
        and isinstance(hashes, dict)
        and int(completion.get("artifact_count", -1)) == len(hashes)
    ):
        raise ValueError("Corrected Kikuchi completion record is incomplete")

    for name, expected in hashes.items():
        artifact = out_dir / name
        if not artifact.is_file():
            raise FileNotFoundError(f"Staged corrected-evidence artifact is missing: {artifact}")
        if name not in REGENERABLE_FIGURE_ARTIFACTS and sha256(artifact) != str(expected):
            raise ValueError(f"Immutable corrected-evidence artifact changed: {artifact}")

    interpretation = verify_scientific_interpretation(out_dir)
    verify_regenerated_figure(out_dir, str(interpretation["run_id"]))
    staged_names = sorted({*hashes, completion_path.name})
    staged_hashes = {name: sha256(out_dir / name) for name in staged_names}
    record = {
        "schema_version": 1,
        "status": "complete_bounded_disagreement",
        "source_completion_sha256": sha256(completion_path),
        "source_artifact_count": int(completion["artifact_count"]),
        "production_artifact_count": len(staged_hashes),
        "scientific_interpretation": interpretation,
        "staged_sha256": staged_hashes,
    }
    record_path = out_dir / "kikuchi_corrected_evidence_staging.json"
    temporary = record_path.with_suffix(record_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(record_path)
    return {**record, "record": str(record_path)}


def copy_without_overwrite(source: Path, target: Path) -> str:
    """Copy one file, refusing to replace a different existing target."""

    if target.exists():
        if sha256(source) != sha256(target):
            raise FileExistsError(f"Refusing to overwrite different production file: {target}")
        return "unchanged"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return "copied"


def stage_evidence(run_root: Path, out_dir: Path) -> dict[str, Any]:
    """Verify and stage corrected Kikuchi artifacts into a production directory."""

    completion, selected = load_and_verify_completion(run_root)
    interpretation = verify_scientific_interpretation(selected)
    out_dir.mkdir(parents=True, exist_ok=True)

    statuses: dict[str, str] = {}
    for name in sorted(completion["artifacts_sha256"]):
        statuses[name] = copy_without_overwrite(selected / name, out_dir / name)
    completion_path = run_root / "KIKUCHI_CORRECTED_EVIDENCE_COMPLETE.json"
    statuses[completion_path.name] = copy_without_overwrite(
        completion_path, out_dir / completion_path.name
    )

    staged_hashes = {
        name: sha256(out_dir / name)
        for name in sorted(statuses)
    }
    record = {
        "schema_version": 1,
        "status": "complete_bounded_disagreement",
        "source_completion_sha256": sha256(completion_path),
        "source_artifact_count": int(completion["artifact_count"]),
        "production_artifact_count": len(staged_hashes),
        "scientific_interpretation": interpretation,
        "staged_sha256": staged_hashes,
    }
    record_path = out_dir / "kikuchi_corrected_evidence_staging.json"
    serialized = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if record_path.exists() and record_path.read_text(encoding="utf-8") != serialized:
        raise FileExistsError(f"Refusing to overwrite different staging record: {record_path}")
    record_path.write_text(serialized, encoding="utf-8")
    return {**record, "copy_status": statuses, "record": str(record_path)}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--refresh-production",
        action="store_true",
        help="Refresh the staging record after verified figure-only regeneration.",
    )
    return parser.parse_args()


def main() -> None:
    """Run verified corrected-evidence staging."""

    args = parse_args()
    if args.refresh_production:
        result = refresh_production_record(args.out.resolve())
    else:
        if args.run_root is None:
            raise SystemExit("--run-root is required unless --refresh-production is used")
        result = stage_evidence(args.run_root.resolve(), args.out.resolve())
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
