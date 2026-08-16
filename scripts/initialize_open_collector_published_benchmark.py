#!/usr/bin/env python3
"""Initialize a clean open-collector benchmark from accepted bed artifacts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path


def load_materializer(path: Path):
    """Load the benchmark materializer from an explicit audited path."""
    spec = importlib.util.spec_from_file_location("published_benchmark_materializer", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def link_or_copy(source: Path, destination: Path) -> str:
    """Hard-link an immutable artifact, falling back to a metadata-preserving copy."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def initialize(config_path: Path, accepted_root: Path, out: Path, materializer_path: Path) -> dict[str, object]:
    """Materialize v4 inputs and import only accepted beds and digitized references."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    materializer = load_materializer(materializer_path)
    config = materializer.load_config(config_path)
    manifest = materializer.materialize(config, out)
    if set(manifest["collector_mode"]) != {"open_lower_boundary"}:
        raise RuntimeError("Materialized cases do not declare the open collector")

    imported: list[dict[str, object]] = []
    config_copy = out / "published_dispersion_benchmark_calibrated.yaml"
    config_method = link_or_copy(config_path, config_copy)
    imported.append(
        {
            "role": "audited_benchmark_configuration",
            "source": str(config_path.resolve()),
            "destination": str(config_copy.resolve()),
            "sha256": sha256(config_path),
            "transfer": config_method,
        }
    )
    for seed in config["seeds"]["bed"]:
        run_id = f"kikuchi2015_bed_b{int(seed)}"
        source_dir = accepted_root / run_id
        destination_dir = out / run_id
        candidates = sorted(
            {
                *source_dir.glob("*.data"),
                *source_dir.glob("*_bed_*.dump"),
                *source_dir.glob("*_bed_final.dump"),
                *source_dir.glob("*.restart"),
            }
        )
        if not any(path.name == f"{run_id}.data" for path in candidates):
            raise FileNotFoundError(source_dir / f"{run_id}.data")
        for source in candidates:
            destination = destination_dir / source.name
            method = link_or_copy(source, destination)
            source_hash = sha256(source)
            if sha256(destination) != source_hash:
                raise RuntimeError(f"Imported artifact digest mismatch: {destination}")
            imported.append(
                {
                    "role": "accepted_bed_artifact",
                    "source": str(source.resolve()),
                    "destination": str(destination.resolve()),
                    "sha256": source_hash,
                    "transfer": method,
                }
            )

    reference_names = (
        "kikuchi2015_digitized_profile.csv",
        "kikuchi2015_digitization_metadata.json",
        "kikuchi2015_digitized_calculation_profile.csv",
        "kikuchi2015_calculation_digitization_metadata.json",
    )
    for name in reference_names:
        source = accepted_root / name
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = out / name
        method = link_or_copy(source, destination)
        source_hash = sha256(source)
        if sha256(destination) != source_hash:
            raise RuntimeError(f"Imported reference digest mismatch: {destination}")
        imported.append(
            {
                "role": "digitized_source_reference",
                "source": str(source.resolve()),
                "destination": str(destination.resolve()),
                "sha256": source_hash,
                "transfer": method,
            }
        )

    provenance = {
        "schema_version": 1,
        "status": "open_collector_v4_initialized",
        "config": str(config_path.resolve()),
        "config_sha256": sha256(config_path),
        "materializer": str(materializer_path.resolve()),
        "materializer_sha256": sha256(materializer_path),
        "accepted_artifact_root": str(accepted_root.resolve()),
        "output_root": str(out.resolve()),
        "transport_case_count": len(manifest),
        "collector_mode": "open_lower_boundary",
        "counting_plane_m": 0.0,
        "imported_artifacts": imported,
        "scientific_reason": (
            "Particles must be counted at the bed-bottom plane and then leave without "
            "rebounding into the bed; the quarantined capture-wall branch violated this condition."
        ),
    }
    (out / "OPEN_COLLECTOR_V4_PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    return provenance


def parse_args() -> argparse.Namespace:
    """Parse configuration, accepted root, materializer, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--accepted-root", required=True)
    parser.add_argument("--materializer", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Initialize the corrected branch and print its provenance."""
    args = parse_args()
    result = initialize(
        Path(args.config).resolve(),
        Path(args.accepted_root).resolve(),
        Path(args.out).resolve(),
        Path(args.materializer).resolve(),
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
