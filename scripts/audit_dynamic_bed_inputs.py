#!/usr/bin/env python3
"""Audit exact frozen-to-dynamic bed input transformations and provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import materialize_dynamic_bed_sensitivity as dynamic_bed  # noqa: E402


def sha256(path: Path) -> str:
    """Return the streaming SHA-256 digest of one provenance artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_data_path(text: str, case_dir: Path) -> Path:
    """Resolve the unique packed-bed data path declared by an input."""
    matches = re.findall(r"(?m)^read_data\s+(.+?)\s*$", text)
    if len(matches) != 1:
        raise ValueError("Expected exactly one read_data command.")
    path = Path(matches[0])
    return path if path.is_absolute() else (case_dir / path).resolve()


def audit(
    project_root: Path,
    rescue_root: Path,
    config: dict[str, object],
    manifest_path: Path,
) -> pd.DataFrame:
    """Reconstruct and verify all three predeclared dynamic-bed inputs."""
    manifest = pd.read_csv(manifest_path)
    if len(manifest) != 3:
        raise ValueError(f"Dynamic-bed manifest has {len(manifest)} cases, expected 3.")
    config_sources = {
        str(item["source_run_id"]): item for item in config["cases"]
    }
    rows: list[dict[str, object]] = []
    for record in manifest.to_dict(orient="records"):
        run_id = str(record["run_id"])
        source_id = str(record["matched_frozen_run_id"])
        if source_id not in config_sources:
            raise ValueError(f"{run_id}: source is absent from the predeclared config.")
        case_dir = project_root / str(record["case_dir"])
        source_dir = rescue_root / source_id
        source_path = source_dir / "in.debris_injection"
        generated_path = case_dir / "in.debris_injection"
        source_text = source_path.read_text(encoding="utf-8")
        generated_text = generated_path.read_text(encoding="utf-8")
        expected = dynamic_bed.make_dynamic(
            source_text, source_id, run_id, int(config["run_steps"])
        )
        source_bed = read_data_path(source_text, source_dir)
        generated_bed = read_data_path(generated_text, case_dir)
        exact_transform = generated_text == expected
        same_bed = source_bed == generated_bed and source_bed.is_file()
        outlet_wall_groups = re.findall(
            r"(?m)^fix\s+\S+\s+(\S+)\s+wall/gran\b.*\bxplane\s+0\.045(?:0*)\b.*$",
            generated_text,
        )
        bed_only_outlet_support = outlet_wall_groups == ["bed"]
        fine_open_outlet = bool(
            generated_text.count("thermo_modify lost ignore norm no") == 1
            and "thermo_modify lost error norm no" not in generated_text
            and bed_only_outlet_support
        )
        rows.append(
            {
                "run_id": run_id,
                "source_run_id": source_id,
                "source_input_sha256": sha256(source_path),
                "generated_input_sha256": sha256(generated_path),
                "bed_data_path": str(source_bed),
                "bed_data_sha256": sha256(source_bed) if source_bed.is_file() else "",
                "exact_predeclared_text_transform": exact_transform,
                "same_bed_data_path": same_bed,
                "outlet_wall_groups": ";".join(outlet_wall_groups),
                "bed_only_outlet_support": bed_only_outlet_support,
                "fine_particle_open_outlet": fine_open_outlet,
                "passed": (
                    exact_transform
                    and same_bed
                    and bed_only_outlet_support
                    and fine_open_outlet
                ),
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    """Parse project, rescue, configuration, manifest, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--rescue-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write a three-case input-provenance audit and fail if any case differs."""
    args = parse_args()
    frame = audit(
        Path(args.project_root).resolve(),
        Path(args.rescue_root).resolve(),
        yaml.safe_load(Path(args.config).read_text(encoding="utf-8")),
        Path(args.manifest).resolve(),
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    summary = {
        "case_count": len(frame),
        "passed_count": int(frame["passed"].sum()),
        "all_three_dynamic_bed_inputs_passed": bool(
            len(frame) == 3 and frame["passed"].all()
        ),
    }
    out.with_suffix(".json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_three_dynamic_bed_inputs_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
