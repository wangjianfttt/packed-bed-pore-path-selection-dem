#!/usr/bin/env python3
"""Verify that model-form figure and manuscript values use the same nine files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


INPUT_MAPPING = {
    "finite_terms": "finite_re_terms",
    "vector_terms": "vector_stokes_terms",
    "dynamic_motion": "dynamic_bed_motion",
    "finite_paired": "finite_re",
    "vector_paired": "vector_stokes",
    "dynamic_paired": "dynamic_bed",
    "finite_landmark": "finite_re_landmark",
    "vector_landmark": "vector_stokes_landmark",
    "dynamic_landmark": "dynamic_bed_landmark",
}
EXPECTED_MECHANISM_METRICS = {
    "landmark_net_axial_displacement_m",
    "landmark_sampled_transverse_to_axial_path",
    "landmark_sampled_bed_proximity_fraction",
}
FIGURE_SUFFIXES = ("pdf", "svg", "eps", "tiff", "png")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one evidence file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(figure_metadata: Path, manuscript_provenance: Path) -> dict[str, object]:
    """Return a complete record after matching all figure and prose inputs."""
    figure = json.loads(figure_metadata.read_text(encoding="utf-8"))
    manuscript = json.loads(manuscript_provenance.read_text(encoding="utf-8"))
    figure_inputs = figure.get("input_sha256", {})
    manuscript_inputs = manuscript.get("inputs", {})
    if (
        figure.get("status") != "complete"
        or figure.get("panel_count") != 9
        or figure.get("common_age_mechanism_panel_count") != 3
        or set(figure.get("common_age_mechanism_metrics", []))
        != EXPECTED_MECHANISM_METRICS
        or set(figure_inputs) != set(INPUT_MAPPING)
    ):
        raise ValueError("Model-form figure metadata lacks the nine declared inputs")
    if manuscript.get("all_predeclared_gates_passed") is not True:
        raise ValueError("Manuscript provenance is not complete")

    records = []
    for figure_name, manuscript_name in INPUT_MAPPING.items():
        figure_record = figure_inputs.get(figure_name, {})
        manuscript_record = manuscript_inputs.get(manuscript_name, {})
        figure_path = Path(str(figure_record.get("path", ""))).resolve()
        manuscript_path = Path(str(manuscript_record.get("path", ""))).resolve()
        if not figure_path.is_file():
            raise FileNotFoundError(figure_path)
        figure_hash = str(figure_record.get("sha256", ""))
        manuscript_hash = str(manuscript_record.get("sha256", ""))
        actual_hash = sha256(figure_path)
        if not (
            len(figure_hash) == 64
            and figure_hash == manuscript_hash
            and figure_hash == actual_hash
        ):
            raise ValueError(f"Digest mismatch for {figure_name}")
        records.append(
            {
                "figure_input": figure_name,
                "manuscript_input": manuscript_name,
                "local_figure_path": str(figure_path),
                "manuscript_source_path": str(manuscript_path),
                "sha256": actual_hash,
            }
        )
    figure_base = figure_metadata.with_suffix("")
    recorded_outputs = figure.get("output_sha256", {})
    output_records = []
    if set(recorded_outputs) != set(FIGURE_SUFFIXES):
        raise ValueError("Model-form figure metadata lacks five declared renders")
    for suffix in FIGURE_SUFFIXES:
        path = figure_base.with_suffix(f".{suffix}")
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        actual_hash = sha256(path)
        if actual_hash != str(recorded_outputs.get(suffix, "")):
            raise ValueError(f"Render digest mismatch for {suffix}")
        output_records.append(
            {
                "format": suffix,
                "path": str(path),
                "sha256": actual_hash,
            }
        )
    return {
        "status": "complete",
        "matched_input_count": len(records),
        "verified_render_count": len(output_records),
        "figure_metadata": {
            "path": str(figure_metadata.resolve()),
            "sha256": sha256(figure_metadata),
        },
        "manuscript_provenance": {
            "path": str(manuscript_provenance.resolve()),
            "sha256": sha256(manuscript_provenance),
        },
        "inputs": records,
        "outputs": output_records,
    }


def main() -> int:
    """Validate both provenance records and write their common-input record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-metadata", required=True)
    parser.add_argument("--manuscript-provenance", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = verify(
        Path(args.figure_metadata).resolve(),
        Path(args.manuscript_provenance).resolve(),
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
