#!/usr/bin/env python3
"""Verify that the final eight-panel CT-resolution figure is source-bound."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from analyze_ct_resolution_convergence import (
    load_topology_plot_metrics,
    validate_resolution_frame,
)


EXPECTED_TOPOLOGY_LABELS = {
    "b401_df0p1_n30000",
    "b401_df0p2_n30000",
}


def sha256(path: Path) -> str:
    """Return one file's SHA-256 digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_binding(
    table_path: Path,
    topology_paths: list[Path],
    metadata_path: Path,
) -> dict[str, object]:
    """Validate CT tables, figure metadata, and every recorded digest."""
    table_path = table_path.resolve()
    topology_paths = [path.resolve() for path in topology_paths]
    metadata_path = metadata_path.resolve()
    if len(topology_paths) != 2:
        raise ValueError("Exactly two terminal topology tables are required")
    for path in (table_path, *topology_paths, metadata_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    validate_resolution_frame(pd.read_csv(table_path))
    topology = load_topology_plot_metrics(topology_paths)
    labels = set(topology["case_label"].astype(str))
    if labels != EXPECTED_TOPOLOGY_LABELS:
        raise ValueError(f"Unexpected topology labels: {sorted(labels)}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_inputs = {
        str(path): sha256(path)
        for path in (table_path, *topology_paths)
    }
    if (
        metadata.get("status") != "complete"
        or int(metadata.get("panel_count", 0)) != 8
        or metadata.get("topology_panels_included") is not True
        or set(metadata.get("topology_case_labels", []))
        != EXPECTED_TOPOLOGY_LABELS
        or metadata.get("input_sha256") != expected_inputs
    ):
        raise ValueError("CT-resolution figure metadata is not bound to final inputs")

    base = table_path.with_suffix("")
    outputs = {
        suffix: base.with_suffix(f".{suffix}")
        for suffix in ("pdf", "eps", "tiff", "png")
    }
    for path in outputs.values():
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    expected_outputs = {
        suffix: sha256(path) for suffix, path in outputs.items()
    }
    if metadata.get("output_sha256") != expected_outputs:
        raise ValueError("CT-resolution figure digest differs from metadata")

    summary_path = table_path.with_suffix(".json")
    if not summary_path.is_file() or summary_path.stat().st_size == 0:
        raise FileNotFoundError(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        summary.get("status") != "complete_resolution_envelope"
        or int(summary.get("case_count", 0)) != 2
        or summary.get("voxel_sizes_um") != [100.0, 50.0, 25.0]
    ):
        raise ValueError("CT-resolution numerical summary is incomplete")

    return {
        "schema_version": 1,
        "status": "verified_final_eight_panel_ct_resolution_figure",
        "panel_count": 8,
        "topology_case_labels": sorted(labels),
        "input_sha256": expected_inputs,
        "output_sha256": expected_outputs,
        "metadata_path": str(metadata_path),
        "metadata_sha256": sha256(metadata_path),
        "resolution_summary_path": str(summary_path),
        "resolution_summary_sha256": sha256(summary_path),
        "scope": (
            "Source and render integrity for the final CT-resolution figure; "
            "scientific interpretation remains controlled by the numerical "
            "stability decisions in the source summaries."
        ),
    }


def main() -> int:
    """Validate one final CT-resolution figure and write the binding record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--topology-csv", type=Path, action="append", required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        help="Optional binding-record output. Omit for a read-only validation.",
    )
    args = parser.parse_args()
    result = validate_binding(
        args.table,
        list(args.topology_csv),
        args.metadata,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
