#!/usr/bin/env python3
"""Validate that one completed-case preflight marker uses the current format."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ARTIFACT_FIELDS = (
    ("result_path", "result_sha256"),
    ("entry_dynamics_summary_path", "entry_dynamics_summary_sha256"),
    ("stokes_efficiency_summary_path", "stokes_efficiency_summary_sha256"),
    ("terminal_mechanism_summary_path", "terminal_mechanism_summary_sha256"),
)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of one artifact."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_marker(marker_path: Path, run_id: str) -> dict[str, object]:
    """Return a summary after validating marker scope and bound artifacts."""

    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("status") != "preflight_only":
        raise ValueError("preflight marker status is not preflight_only")
    if marker.get("manuscript_evidence") is not False:
        raise ValueError("preflight marker does not explicitly exclude manuscript use")
    if marker.get("run_id") != run_id:
        raise ValueError("preflight marker run ID does not match the requested case")

    artifacts: dict[str, str] = {}
    for path_field, sha_field in ARTIFACT_FIELDS:
        recorded_path = marker.get(path_field)
        recorded_sha = marker.get(sha_field)
        if not isinstance(recorded_path, str) or not recorded_path:
            raise ValueError(f"preflight marker lacks {path_field}")
        if not isinstance(recorded_sha, str) or len(recorded_sha) != 64:
            raise ValueError(f"preflight marker lacks {sha_field}")
        artifact = Path(recorded_path)
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise ValueError(f"preflight artifact is missing or empty: {artifact}")
        observed = sha256_file(artifact)
        if observed != recorded_sha:
            raise ValueError(f"preflight artifact SHA-256 changed: {artifact}")
        artifacts[str(artifact)] = observed

    return {
        "status": "current_preflight_marker",
        "run_id": run_id,
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }


def parse_args() -> argparse.Namespace:
    """Parse marker and expected run ID."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marker", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    return parser.parse_args()


def main() -> int:
    """Validate one marker and print its verified artifact summary."""

    args = parse_args()
    result = validate_marker(args.marker.resolve(), args.run_id)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
