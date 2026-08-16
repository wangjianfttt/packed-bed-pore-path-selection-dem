#!/usr/bin/env python3
"""Verify every artifact recorded by a completed analysis branch."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file without modifying it."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_artifact(raw: str, completion: Path) -> Path:
    """Resolve an absolute artifact path or one relative to the record."""
    path = Path(raw)
    return path if path.is_absolute() else completion.parent / path


def verify_completion_record(completion: Path) -> dict[str, Any]:
    """Validate status, artifact count, existence, and recorded SHA-256 values.

    The standard Paper 1 branch records use ``artifacts``. The function also
    accepts ``artifacts_sha256`` for older validated branches, but rejects a
    record that contains both fields because its authoritative map is unclear.
    """
    completion = completion.resolve()
    if not completion.is_file() or completion.stat().st_size == 0:
        raise FileNotFoundError(f"Missing completion record: {completion}")
    data = json.loads(completion.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("status") != "complete":
        raise ValueError(f"Completion record is not complete: {completion}")
    present = [key for key in ("artifacts", "artifacts_sha256") if key in data]
    if len(present) != 1:
        raise ValueError(
            f"Completion record must contain exactly one artifact map: {completion}"
        )
    key = present[0]
    artifacts = data[key]
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError(f"Completion record has no artifacts: {completion}")
    if "artifact_count" in data and int(data["artifact_count"]) != len(artifacts):
        raise ValueError(f"Completion artifact count differs from map: {completion}")

    verified: list[dict[str, str]] = []
    for raw, expected in artifacts.items():
        artifact = resolve_artifact(str(raw), completion)
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise FileNotFoundError(f"Missing recorded artifact: {artifact}")
        observed = sha256(artifact)
        if observed != str(expected):
            raise ValueError(f"Recorded artifact digest changed: {artifact}")
        verified.append(
            {"path": str(artifact), "sha256": observed, "record_key": key}
        )
    return {
        "status": "verified",
        "completion": str(completion),
        "artifact_map": key,
        "artifact_count": len(verified),
        "artifacts": verified,
    }


def parse_args() -> argparse.Namespace:
    """Parse one or more completion-record paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completion", action="append", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    """Verify all requested completion records and print a JSON summary."""
    args = parse_args()
    records = [verify_completion_record(path) for path in args.completion]
    print(
        json.dumps(
            {
                "status": "verified",
                "completion_count": len(records),
                "artifact_count": sum(int(item["artifact_count"]) for item in records),
                "records": records,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
