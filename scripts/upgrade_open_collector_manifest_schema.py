#!/usr/bin/env python3
"""Add explicit open-boundary fields to an existing benchmark manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import yaml


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upgrade(manifest_path: Path, config_path: Path, audit_path: Path) -> dict[str, object]:
    """Verify every input and atomically add explicit open-collector metadata."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    geometry = config["geometry"]
    if not (
        geometry.get("open_collector") is True
        and float(geometry["counting_plane_m"]) == 0.0
        and float(geometry["domain_z_min_m"]) < 0.0
    ):
        raise ValueError("Configuration does not define the required open collector")
    frame = pd.read_csv(manifest_path)
    if len(frame) != 11 or frame["run_id"].nunique() != 11:
        raise ValueError("Expected eleven unique formal benchmark cases")
    before = sha256(manifest_path)
    for row in frame.itertuples(index=False):
        input_path = Path(row.case_dir) / "in.dispersion"
        text = input_path.read_text(encoding="utf-8")
        if "# Open collector" not in text or "fix capture" in text:
            raise ValueError(f"Transport input is not open-collector safe: {input_path}")
        if "fix support all" in text:
            raise ValueError(f"Support wall is not restricted to bed particles: {input_path}")
    frame["collector_mode"] = "open_lower_boundary"
    frame["open_collector"] = True
    frame["counting_plane_m"] = 0.0
    frame["lower_boundary_m"] = float(geometry["domain_z_min_m"])
    temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, manifest_path)
    result = {
        "schema_version": 1,
        "status": "passed",
        "case_count": len(frame),
        "manifest_sha256_before": before,
        "manifest_sha256_after": sha256(manifest_path),
        "config_sha256": sha256(config_path),
        "collector_mode": "open_lower_boundary",
        "open_collector": True,
        "counting_plane_m": 0.0,
        "lower_boundary_m": float(geometry["domain_z_min_m"]),
        "inputs_reverified": True,
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> int:
    """Parse paths, upgrade the manifest, and write a provenance audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = upgrade(
        Path(args.manifest).resolve(),
        Path(args.config).resolve(),
        Path(args.out).resolve(),
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
