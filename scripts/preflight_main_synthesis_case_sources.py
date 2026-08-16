#!/usr/bin/env python3
"""Run completed formal cases through the terminal synthesis source checks."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def load_module(path: Path, name: str):
    """Load one analysis module from the deployed analysis directory."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    """Parse formal-case and isolated-output locations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--rescue-root", required=True, type=Path)
    parser.add_argument("--analysis-dir", required=True, type=Path)
    parser.add_argument("--run-id", required=True, action="append")
    parser.add_argument("--out", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    """Analyze selected terminal cases and validate every synthesis source."""
    args = parse_args()
    project_root = args.project_root.resolve()
    rescue_root = args.rescue_root.resolve()
    analysis_dir = args.analysis_dir.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    manifest_path = rescue_root / "rescue_unique_run_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    requested = [str(value) for value in args.run_id]
    if len(set(requested)) != len(requested):
        raise ValueError("Repeated run IDs are not allowed")
    selected = manifest[manifest["run_id"].astype(str).isin(requested)].copy()
    if len(selected) != len(requested):
        found = set(selected["run_id"].astype(str))
        raise ValueError(f"Missing manifest run IDs: {sorted(set(requested) - found)}")
    selected["_requested_order"] = selected["run_id"].astype(str).map(
        {run_id: index for index, run_id in enumerate(requested)}
    )
    selected = selected.sort_values("_requested_order").drop(
        columns="_requested_order"
    )
    single_manifest = out / "selected_case_manifest.csv"
    selected.to_csv(single_manifest, index=False)

    analyzer = analysis_dir / "analyze_open_outlet_transport.py"
    synthesis = analysis_dir / "synthesize_open_outlet_evidence.py"
    command = [
        "python3",
        str(analyzer),
        "--project-root",
        str(project_root),
        "--manifest",
        str(single_manifest),
        "--input-audit",
        str(rescue_root / "analysis_results/formal_transport_input_audit.csv"),
        "--out-dir",
        str(out),
        "--outlet",
        "0.045",
        "--dt",
        "5e-10",
        "--n-bins",
        "45",
    ]
    subprocess.run(command, check=True)

    summary_path = out / "rescue_open_transport_results.csv"
    summary = pd.read_csv(summary_path)
    complete = summary[summary["status"].astype(str) == "complete"].copy()
    module = load_module(synthesis, f"paper1_source_preflight_{requested[0]}")
    provenance = module.validate_complete_case_sources(
        complete,
        out,
        summary_path=summary_path,
        expected_run_count=len(requested),
    )
    payload = {
        "schema_version": 1,
        "status": "complete_real_case_source_preflight",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_ids": requested,
        "analysis_command": command,
        "source_validation": provenance,
    }
    target = out / "REAL_CASE_SOURCE_PREFLIGHT_COMPLETE.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
