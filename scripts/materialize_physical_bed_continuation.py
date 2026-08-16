#!/usr/bin/env python3
"""Materialize a hash-traced physical-only continuation for one failed bed."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import yaml

from materialize_extended_physical_bed_relaxation import render_input


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one continuation artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def materialize(
    predecessor_audit: Path,
    predecessor_manifest: Path,
    config_path: Path,
    label: int,
    out: Path,
) -> dict[str, object]:
    """Write one continuation while preserving the predecessor physical lid."""
    audit = json.loads(predecessor_audit.read_text(encoding="utf-8"))
    if int(audit.get("bed_label", label)) != label and f"b{label}_" not in str(
        audit.get("run_id", "")
    ):
        raise ValueError(f"Predecessor audit does not describe b{label}")
    source = Path(str(audit["final_data_path"])).resolve()
    if not source.is_file() or sha256(source) != audit.get("final_data_sha256"):
        raise ValueError("Predecessor data digest mismatch")
    rows = list(csv.DictReader(predecessor_manifest.open(encoding="utf-8")))
    selected = [row for row in rows if int(row["bed_label"]) == label]
    if len(selected) != 1:
        raise ValueError(f"Expected one predecessor-manifest row for b{label}")
    physical_lid = float(selected[0]["physical_lid_m"])
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if [int(value) for value in config["bed_labels"]] != [label]:
        raise ValueError("Continuation config must contain only the requested bed")
    run_id = f"paper1_bed_b{label}_physical_continuation_round1_90gpa"
    case_dir = out / run_id
    case_dir.mkdir(parents=True, exist_ok=True)
    input_path = case_dir / "in.extended_physical_relaxation"
    input_path.write_text(
        render_input(source, run_id, physical_lid, config), encoding="utf-8"
    )
    launcher = case_dir / "run.sh"
    launcher.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"\n"
        "mpirun -np ${NP:-8} ${LIGGGHTS_BIN:?} "
        "-in in.extended_physical_relaxation > run_stdout.log 2> run_stderr.log\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    provenance: dict[str, object] = {
        "run_id": run_id,
        "bed_label": label,
        "source_data": str(source),
        "source_data_sha256": audit["final_data_sha256"],
        "predecessor_terminal_audit": str(predecessor_audit.resolve()),
        "predecessor_terminal_audit_sha256": sha256(predecessor_audit),
        "predecessor_passed": bool(audit.get("passed")),
        "predecessor_failed_checks": [
            name for name, passed in audit.get("checks", {}).items() if not passed
        ],
        "preserved_physical_lid_m": physical_lid,
        "continuation_steps": int(config["physical_relaxation_steps"]),
        "continuation_input": str(input_path.resolve()),
        "continuation_input_sha256": sha256(input_path),
        "parameter_changes": [],
        "acceptance_threshold_changes": [],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "continuation_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    return provenance


def parse_args() -> argparse.Namespace:
    """Parse predecessor, configuration and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predecessor-audit", required=True)
    parser.add_argument("--predecessor-manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--bed-label", type=int, required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Create and report one physical continuation case."""
    args = parse_args()
    result = materialize(
        Path(args.predecessor_audit).resolve(),
        Path(args.predecessor_manifest).resolve(),
        Path(args.config).resolve(),
        args.bed_label,
        Path(args.out).resolve(),
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
