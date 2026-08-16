#!/usr/bin/env python3
"""Build a self-contained Windows/WSL Paper 1 evidence cross-check bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "paper1_windows_completed_evidence_crosscheck_v1"
RUNNER = ROOT / "scripts" / "run_windows_completed_evidence_crosscheck.py"
INPUTS = {
    "independent_bed_structure_metrics.csv": (
        ROOT
        / "results/production/independent_bed_structure_extended/"
        "independent_bed_structure_metrics.csv"
    ),
    "siahaan2020_transit_times.csv": (
        ROOT
        / "results/production/siahaan2020_single_orifice/"
        "siahaan2020_transit_times.csv"
    ),
    "published_dispersion_validation_metrics.csv": (
        ROOT
        / "results/production/published_benchmark/"
        "published_dispersion_validation_metrics.csv"
    ),
    "equal_volume_independent_ct_metrics.csv": (
        ROOT
        / "results/production/equal_volume_independent_ct/summary/"
        "equal_volume_independent_ct_metrics.csv"
    ),
    "terminal_zero_breakthrough_pair_stage_survival.csv": (
        ROOT
        / "results/production/terminal_zero_breakthrough_pair/"
        "terminal_zero_breakthrough_pair_stage_survival.csv"
    ),
    "formal_low_loading_volume_bounds.csv": (
        ROOT
        / "results/production/low_loading_volume_bound/"
        "formal_low_loading_volume_bounds.csv"
    ),
    "validation_results_summary.csv": (
        ROOT
        / "results/production/validation_summary/"
        "validation_results_summary.csv"
    ),
}


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_bundle(output_root: Path) -> tuple[Path, Path]:
    """Create the directory bundle and compressed archive."""
    bundle = output_root / PACKAGE_NAME
    if bundle.exists():
        shutil.rmtree(bundle)
    inputs_dir = bundle / "inputs"
    inputs_dir.mkdir(parents=True)

    shutil.copy2(RUNNER, bundle / "run_crosscheck.py")
    records = []
    for name, source in INPUTS.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = inputs_dir / name
        shutil.copy2(source, destination)
        records.append(
            {
                "path": f"inputs/{name}",
                "sha256": sha256(destination),
                "bytes": destination.stat().st_size,
            }
        )

    readme = """# Paper 1 completed-evidence cross-check

This package recomputes selected manuscript values from immutable completed
CSV snapshots. It does not read any active calculation directory and contains
no DEM input, dump, restart, bed data or solver command.

Requirements: Python 3.10+, NumPy, Pandas.

Run from the extracted package directory:

```bash
python3 run_crosscheck.py --bundle-root . --out outputs
```

Expected terminal line:

```text
PASSED: 29/29 metrics
```

Expected files:

- `outputs/crosscheck_metrics.csv`
- `outputs/crosscheck_summary.json`
- `outputs/PASSED.txt`
"""
    (bundle / "README.md").write_text(readme, encoding="utf-8")
    manifest = {
        "package_name": PACKAGE_NAME,
        "purpose": (
            "Cross-platform recomputation of completed Paper 1 validation, "
            "packed-bed, numerical-CT, transport-mechanism and loading-bound metrics."
        ),
        "allowed_activity": "offline Python postprocessing only",
        "prohibited_activity": "DEM execution or access to live run directories",
        "inputs": records,
        "expected_outputs": [
            "outputs/crosscheck_metrics.csv",
            "outputs/crosscheck_summary.json",
            "outputs/PASSED.txt",
        ],
        "expected_terminal_line": "PASSED: 29/29 metrics",
    }
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    forbidden_suffixes = {".dump", ".restart", ".data", ".liggghts", ".lmp"}
    forbidden = [
        path
        for path in bundle.rglob("*")
        if path.is_file() and path.suffix.lower() in forbidden_suffixes
    ]
    if forbidden:
        raise ValueError(f"Forbidden DEM artifacts in bundle: {forbidden}")

    archive = output_root / f"{PACKAGE_NAME}.tar.gz"
    if archive.exists():
        archive.unlink()
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(bundle, arcname=PACKAGE_NAME)
    return bundle, archive


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results/deployment",
        help="Directory receiving the bundle and tar.gz archive",
    )
    return parser.parse_args()


def main() -> int:
    """Build the package and print its exact archive digest."""
    args = parse_args()
    output_root = args.out.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    bundle, archive = build_bundle(output_root)
    print(f"Bundle: {bundle}")
    print(f"Archive: {archive}")
    print(f"SHA256: {sha256(archive)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
