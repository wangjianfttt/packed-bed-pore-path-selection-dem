#!/usr/bin/env python3
"""Build an analysis-only patch bundle for the Paper 1 finalizer chain."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BUNDLE_NAME = "paper1_analysis_integrity_patch_v7"
SOURCE_FILES = (
    "scripts/analyze_open_outlet_transport.py",
    "scripts/synthesize_open_outlet_evidence.py",
    "scripts/analyze_partial_drag_model_terms.py",
    "scripts/verify_hashed_completion_record.py",
    "scripts/compare_vector_stokes_drag_sensitivity.py",
    "scripts/compare_matched_landmark_mechanisms.py",
    "scripts/model_form_decision_common.py",
    "scripts/generate_audited_manuscript_macros.py",
    "scripts/plot_terminal_model_form_summary.py",
    "scripts/watch_remote_evidence_assembly.sh",
    "scripts/watch_sensitivity_postprocess.sh",
)
REMOTE_RESCUE = (
    "/data1/wangjian/fractional_dem_project/cases/clogging_scan/"
    "paper1_rescue_revision"
)


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one bundle file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reject_solver_controls(paths: list[Path]) -> None:
    """Reject files that can launch or terminate a DEM calculation."""
    forbidden = {
        "mpirun command": re.compile(r"(?m)^\s*(?:exec\s+)?mpirun\b"),
        "LIGGGHTS executable": re.compile(r"\blmp_mpi(?:_no_vtk)?\b"),
        "transport queue launcher": re.compile(r"\brun_transport_queue\.sh\b"),
        "kill command": re.compile(r"(?m)^\s*kill\s+"),
    }
    for path in paths:
        text = path.read_text(encoding="utf-8")
        hits = [label for label, pattern in forbidden.items() if pattern.search(text)]
        if hits:
            raise ValueError(f"Solver-control token in {path}: {hits}")


def build_bundle(paper_root: Path, out_root: Path) -> tuple[Path, Path]:
    """Create a deterministic-scope directory and gzipped tar archive."""
    paper_root = paper_root.resolve()
    out_root = out_root.resolve()
    bundle = out_root / BUNDLE_NAME
    archive = out_root / f"{BUNDLE_NAME}.tar.gz"
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)
    copied: list[Path] = []
    records: list[dict[str, Any]] = []
    for relative in SOURCE_FILES:
        source = paper_root / relative
        if not source.is_file() or source.stat().st_size == 0:
            raise FileNotFoundError(f"Missing patch source: {source}")
        destination = bundle / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied.append(destination)
        records.append(
            {
                "bundle_path": relative,
                "source_path": str(source),
                "remote_target": f"{REMOTE_RESCUE}/analysis_scripts/{source.name}",
                "sha256": sha256(destination),
                "bytes": destination.stat().st_size,
            }
        )
    reject_solver_controls(copied)
    for script in copied:
        if script.suffix == ".sh":
            subprocess.run(["bash", "-n", str(script)], check=True)
        elif script.suffix == ".py":
            compile(script.read_text(encoding="utf-8"), str(script), "exec")
    subprocess.run(
        [
            sys.executable,
            str(bundle / "scripts/verify_hashed_completion_record.py"),
            "--help",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    metadata = {
        "schema_version": 1,
        "bundle_name": BUNDLE_NAME,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "analysis-only finalizer hashes, exact particle-ID pairing, "
            "model-form design lock, and finite-window BTC interval closure"
        ),
        "remote_rescue_root": REMOTE_RESCUE,
        "starts_or_stops_solver": False,
        "deployment_authorized": False,
        "deployment_status": "prepared_locally_not_deployed",
        "files": records,
        "preconditions": [
            "explicit total-controller approval",
            "no ALL_REMOTE_EVIDENCE_COMPLETE.json terminal certificate yet",
            "copy all eleven files as one version",
            "restart only the two named analysis watchers; do not touch DEM processes",
        ],
        "post_install_checks": [
            "bash -n on both watcher scripts",
            "verify_hashed_completion_record.py --help exits 0",
            "watcher process count is one for each named watcher",
            "39 existing Paper 1 DEM work directories remain unchanged",
        ],
    }
    metadata_path = bundle / "DEPLOYMENT.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    readme = bundle / "README.md"
    readme.write_text(
        "# Paper 1 analysis-integrity patch v7\n\n"
        "This package contains analysis-only files. It does not contain DEM inputs, "
        "trajectory dumps, restart files, job launchers, or solver-control commands.\n\n"
        "Do not deploy until the total controller explicitly approves the update. "
        "Install all eleven files together under the remote `analysis_scripts/` "
        "directory. The transport analyzer now records the preceding and first "
        "attained saved frames for the 0.5%, 1%, and 2% BTC reporting levels, "
        "and the synthesis script requires count-consistent 15/30/60-particle "
        "crossings and complete interval fields. The drag-term analyzer also "
        "carries the final common figure typography and line widths. The shared first-passage "
        "comparator requires identical "
        "eligible particle-ID sets and records their SHA-256. The common-age "
        "trajectory comparison, figure builder and manuscript macro generator "
        "independently require the same identity evidence. Only the two named "
        "analysis watchers require a controlled restart. The model-form decision module is imported only when its Python "
        "decision writers run. The 39 existing DEM work directories must remain "
        "untouched.\n\n"
        "After copying, run `sha256sum -c SHA256SUMS`, `bash -n` on the two shell "
        "scripts, and `python3 scripts/verify_hashed_completion_record.py --help`.\n",
        encoding="utf-8",
    )
    hashed = copied + [metadata_path, readme]
    sums = bundle / "SHA256SUMS"
    sums.write_text(
        "".join(
            f"{sha256(path)}  {path.relative_to(bundle)}\n"
            for path in sorted(hashed, key=lambda item: str(item.relative_to(bundle)))
        ),
        encoding="utf-8",
    )
    if archive.exists():
        archive.unlink()
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(bundle, arcname=BUNDLE_NAME)
    return bundle, archive


def parse_args() -> argparse.Namespace:
    """Parse the paper root and deployment-output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-root", type=Path, default=Path(__file__).parents[1])
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    """Build the local bundle and print its paths and archive digest."""
    args = parse_args()
    bundle, archive = build_bundle(args.paper_root, args.out)
    print(
        json.dumps(
            {
                "bundle": str(bundle),
                "archive": str(archive),
                "archive_sha256": sha256(archive),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
