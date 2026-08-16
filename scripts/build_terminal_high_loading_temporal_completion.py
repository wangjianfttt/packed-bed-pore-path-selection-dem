#!/usr/bin/env python3
"""Validate and hash-bind the terminal P4 temporal mechanism products."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate(
    temporal_json: Path,
    kinematics_json: Path,
    rearrangement_json: Path,
    manifest: Path,
) -> None:
    temporal = load_json(temporal_json)
    if not (
        int(temporal.get("completed_snapshot_count", -1)) == 204
        and int(temporal.get("case_count", -1)) == 2
        and temporal.get("all_snapshot_checks_passed") is True
    ):
        raise ValueError("Terminal temporal CT summary is not the complete 204-frame set")
    expected_latest = {
        "paper1_clogging_df0p1_ug0p5_n30000": 25_125_000,
        "paper1_clogging_df0p2_ug0p5_n30000": 12_562_500,
    }
    summaries = temporal.get("case_summaries", {})
    if not isinstance(summaries, dict) or {
        key: int(value.get("latest_timestep", -1))
        for key, value in summaries.items()
        if isinstance(value, dict)
    } != expected_latest:
        raise ValueError("Terminal temporal CT summary has unexpected endpoints")

    kinematics = load_json(kinematics_json)
    if not (
        kinematics.get("status") == "complete_terminal_postfeed_particle_kinematics"
        and kinematics.get("manuscript_claims_allowed") is True
        and int(kinematics.get("source_frame_count", -1)) == 84
        and int(kinematics.get("source_particle_rows", -1)) == 2_520_000
        and kinematics.get("all_frames_have_30000_unique_particles") is True
    ):
        raise ValueError("Terminal particle-ID kinematics is incomplete")
    metrics = kinematics.get("case_metrics", {})
    if not isinstance(metrics, dict) or len(metrics) != 2:
        raise ValueError("Terminal particle-ID kinematics lacks two case records")
    for record in metrics.values():
        # jsonlite serializes each one-row data-frame split as a one-element
        # array.  Accept that native R output while retaining the strict
        # two-case and volume-closure checks below.
        if isinstance(record, list) and len(record) == 1:
            record = record[0]
        if not isinstance(record, dict):
            raise ValueError("Invalid terminal case metric record")
        ratio = float(record["observed_to_exact_slab_volume_ratio"])
        if abs(ratio - 1.0) > 0.03:
            raise ValueError("Terminal exact-volume closure exceeds 3%")

    rearrangement = load_json(rearrangement_json)
    if not (
        rearrangement.get("status")
        == "complete_terminal_postfeed_domain_occupation_evolution"
        and rearrangement.get("manuscript_claims_allowed") is True
        and rearrangement.get("analysis_mode") == "terminal"
        and int(rearrangement.get("source_frame_count", -1)) == 204
        and int(rearrangement.get("case_count", -1)) == 2
    ):
        raise ValueError("Terminal fixed-domain evolution summary is incomplete")
    rearrangement_cases = rearrangement.get("cases", {})
    if not isinstance(rearrangement_cases, dict) or len(rearrangement_cases) != 2:
        raise ValueError("Terminal fixed-domain evolution lacks two case records")
    for record in rearrangement_cases.values():
        if isinstance(record, list) and len(record) == 1:
            record = record[0]
        if not isinstance(record, dict) or not (
            int(record.get("postfeed_frame_count", -1)) == 42
            and int(record.get("postfeed_interval_count", -1)) == 41
        ):
            raise ValueError("Terminal fixed-domain sequence is not 42 frames per case")

    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 84 or len({(r["case_id"], r["source_timestep"]) for r in rows}) != 84:
        raise ValueError("Terminal post-feed manifest must contain 84 unique frames")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temporal-json", required=True)
    parser.add_argument("--kinematics-json", required=True)
    parser.add_argument("--rearrangement-json", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--artifact", action="append", default=[])
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    temporal_json = Path(args.temporal_json).resolve()
    kinematics_json = Path(args.kinematics_json).resolve()
    rearrangement_json = Path(args.rearrangement_json).resolve()
    manifest = Path(args.manifest).resolve()
    artifacts = [Path(raw).resolve() for raw in args.artifact]
    required = [
        temporal_json,
        kinematics_json,
        rearrangement_json,
        manifest,
        *artifacts,
    ]
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise ValueError(f"Missing terminal temporal artifacts: {missing}")
    validate(temporal_json, kinematics_json, rearrangement_json, manifest)
    out = Path(args.out).resolve()
    record = {
        "schema_version": 1,
        "status": "complete_terminal_high_loading_temporal_mechanism",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manuscript_claims_allowed": True,
        "ct_frame_count": 204,
        "postfeed_particle_frame_count": 84,
        "postfeed_particle_row_count": 2_520_000,
        "postfeed_domain_frame_count": 84,
        "postfeed_domain_interval_count": 82,
        "artifacts": {str(path): sha256(path) for path in required},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"TERMINAL_TEMPORAL_COMPLETE artifacts={len(required)} out={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
