#!/usr/bin/env python3
"""Verify the machine-readable identities of the accepted Paper 1 solvers."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_source(root: Path, record: dict[str, object]) -> dict[str, object]:
    path = (root / str(record.get("path", ""))).resolve()
    expected = str(record.get("sha256", ""))
    if not path.is_file() or not SHA256_PATTERN.fullmatch(expected):
        raise ValueError(f"Missing solver-runtime source: {path}")
    observed = sha256(path)
    if observed != expected:
        raise ValueError(f"Changed solver-runtime source: {path}")
    return {"path": str(path), "sha256": observed, "size_bytes": path.stat().st_size}


def check(root: Path, requirements_path: Path) -> dict[str, object]:
    requirements = json.loads(requirements_path.read_text(encoding="utf-8"))
    if requirements.get("schema_version") != 1:
        raise ValueError("Unsupported solver-runtime requirements schema")
    if requirements.get("solver_family") != "LIGGGHTS-INL":
        raise ValueError("Unexpected solver family")
    if requirements.get("third_party_solver_redistributed") is not False:
        raise ValueError("Third-party solver redistribution status is incorrect")

    standard = requirements.get("standard_campaign")
    candidate = requirements.get("excluded_candidate")
    benchmark = requirements.get("retained_kikuchi_benchmark")
    if not all(isinstance(item, dict) for item in (standard, candidate, benchmark)):
        raise ValueError("Solver-runtime sections are incomplete")
    standard_sha = str(standard.get("executable_sha256", ""))
    candidate_sha = str(candidate.get("executable_sha256", ""))
    benchmark_sha = str(benchmark.get("executable_sha256", ""))
    if not all(SHA256_PATTERN.fullmatch(value) for value in (standard_sha, candidate_sha, benchmark_sha)):
        raise ValueError("Solver executable SHA-256 is malformed")
    if len({standard_sha, candidate_sha, benchmark_sha}) != 3:
        raise ValueError("Accepted and excluded solver builds are not distinct")
    if (
        standard.get("scope") != "58 standard DEM cases"
        or standard.get("version") != "4.0.0"
        or standard.get("git_commit") != "unknown"
        or "git commit unknown" not in str(standard.get("build_banner", ""))
        or candidate.get("state_equivalence_passed") is not True
        or candidate.get("approved_for_production") is not False
    ):
        raise ValueError("Standard or excluded solver-build status is inconsistent")

    sources = [verified_source(root, item) for item in standard.get("evidence", [])]
    if len(sources) != 2:
        raise ValueError("Standard solver build requires two retained evidence files")
    metrics = json.loads(Path(sources[0]["path"]).read_text(encoding="utf-8"))
    if (
        metrics.get("old_binary_sha256") != standard_sha
        or metrics.get("new_binary_sha256") != candidate_sha
        or metrics.get("passed_state_equivalence") is not True
    ):
        raise ValueError("Binary comparison does not match solver requirements")

    configuration = verified_source(root, benchmark.get("configuration", {}))
    completion = verified_source(root, benchmark.get("completion_record", {}))
    completion_data = json.loads(Path(completion["path"]).read_text(encoding="utf-8"))
    if (
        completion_data.get("status") != "complete"
        or completion_data.get("binary_sha256") != benchmark_sha
        or completion_data.get("config_sha256") != configuration["sha256"]
    ):
        raise ValueError("Retained Kikuchi solver identity is inconsistent")

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete_solver_runtime_identity",
        "solver_family": requirements["solver_family"],
        "standard_case_count": 58,
        "standard_version": standard["version"],
        "standard_git_commit": standard["git_commit"],
        "standard_executable_sha256": standard_sha,
        "excluded_candidate_sha256": candidate_sha,
        "excluded_candidate_approved_for_production": False,
        "retained_kikuchi_executable_sha256": benchmark_sha,
        "third_party_solver_redistributed": False,
        "sources": sources + [configuration, completion],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.root.resolve(), args.requirements.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
