#!/usr/bin/env python3
"""Finalize traceable evidence for the Kikuchi rolling-law translation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one evidence artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finalize(
    verification_path: Path,
    source_semantics_path: Path,
    translation_path: Path,
    artifacts: list[Path],
) -> dict[str, object]:
    """Validate component evidence and return a hash-locked resolution record."""
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    source_semantics = json.loads(source_semantics_path.read_text(encoding="utf-8"))
    translation = json.loads(translation_path.read_text(encoding="utf-8"))
    if verification.get("single_contact_torque_verification_passed") is not True:
        raise ValueError("Single-contact solver torque verification did not pass")
    if (
        source_semantics.get(
            "terminal_collection_fraction_identifiable_from_source"
        )
        is not False
    ):
        raise ValueError("Source normalization ambiguity is not bounded")
    if translation.get("status") != "model_law_mismatch_quantified":
        raise ValueError("Rolling-law translation did not identify the CDT mismatch")
    required = [verification_path, source_semantics_path, translation_path, *artifacts]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing rolling-law evidence: {missing}")
    hashes = {str(path): sha256(path) for path in required}
    return {
        "status": "resolved",
        "source_equation": "M_r = (3/8) alpha b F_n",
        "contact_radius_definition": verification["contact_radius_definition"],
        "single_contact_torque_verification_passed": True,
        "single_contact_relative_error": verification["relative_error"],
        "single_contact_relative_tolerance": verification["relative_tolerance"],
        "profile_based_parameter_tuning_used": False,
        "source_terminal_collection_fraction_inferred": False,
        "artifact_count": len(hashes),
        "artifacts_sha256_verified_at_creation": True,
        "artifacts_sha256": hashes,
    }


def main() -> None:
    """Write the final rolling-law resolution JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--source-semantics", type=Path, required=True)
    parser.add_argument("--translation", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = finalize(
        args.verification,
        args.source_semantics,
        args.translation,
        args.artifact,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
