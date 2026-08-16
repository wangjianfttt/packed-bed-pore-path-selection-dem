#!/usr/bin/env python3
"""Prepare a dynamic-bed replacement for every formal transport case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from materialize_dynamic_bed_sensitivity import make_dynamic
from materialize_full_vector_matrix_contingency import (
    queue_text,
    source_run_steps,
    write_reproducible,
)


def parse_args() -> argparse.Namespace:
    """Parse formal-matrix paths and the inactive output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def contingency_run_id(source_id: str) -> str:
    """Derive a traceable dynamic-bed run ID without changing case factors."""
    prefix = "paper1_rescue_open_"
    if not source_id.startswith(prefix):
        raise ValueError(f"Unexpected formal source run ID: {source_id}")
    return "paper1_dynamic_open_" + source_id[len(prefix) :]


def render_case(
    source_dir: Path, source_id: str, run_id: str
) -> tuple[str, str, int]:
    """Enable bed motion in one corrected formal case and retain its duration."""
    input_path = source_dir / "in.debris_injection"
    config_path = source_dir / "debris.yaml"
    if not input_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"Incomplete source case: {source_dir}")
    source_text = input_path.read_text(encoding="utf-8")
    run_steps = source_run_steps(source_text, source_id)
    transformed = make_dynamic(source_text, source_id, run_id, run_steps)
    if source_run_steps(transformed, run_id) != run_steps:
        raise ValueError(f"Run duration changed while transforming {source_id}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.update(
        {
            "case_name": run_id,
            "restart_prefix": run_id,
            "dump_file_all": f"{run_id}_all_*.dump",
            "dump_file_debris": f"{run_id}_type2_*.dump",
            "log_file": f"{run_id}.log",
            "restart_out": f"{run_id}.restart",
            "bed_model": "dynamic_contacting_bed",
        }
    )
    config["notes"] = {
        "evidence_role": ["dynamic_bed_formal_matrix_contingency"],
        "matched_frozen_run_id": source_id,
        "activation_rule": (
            "Run only if the predeclared three-case dynamic-bed sensitivity "
            "exceeds the BTC or RMST acceptance bound."
        ),
        "duration_policy": "The source production run length is preserved exactly.",
        "controlled_difference": (
            "Bed particles are integrated and bed-bed contacts are active; a "
            "type-1-only outlet support retains the bed while type-2 fines remain open."
        ),
    }
    return transformed, yaml.safe_dump(config, sort_keys=False), run_steps


def materialize(
    project_root: Path,
    source_root: Path,
    manifest_path: Path,
    out_dir: Path,
) -> pd.DataFrame:
    """Prepare the complete inactive dynamic-bed matrix and provenance files."""
    source = pd.read_csv(manifest_path)
    required = {
        "run_id",
        "df_over_dp",
        "gas_velocity_m_s",
        "bed_seed",
        "release_seed",
        "observation_time_s",
        "groups",
    }
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"Formal manifest is missing columns: {sorted(missing)}")
    if len(source) != 35 or source["run_id"].duplicated().any():
        raise ValueError("The contingency requires exactly 35 unique formal runs")

    rows: list[dict[str, object]] = []
    run_ids: list[str] = []
    for record in source.to_dict("records"):
        source_id = str(record["run_id"])
        run_id = contingency_run_id(source_id)
        case_dir = out_dir / run_id
        input_text, config_text, run_steps = render_case(
            source_root / source_id, source_id, run_id
        )
        write_reproducible(case_dir / "in.debris_injection", input_text)
        write_reproducible(case_dir / "debris.yaml", config_text)
        runner = (
            '#!/usr/bin/env bash\nset -euo pipefail\ncd "$(dirname "$0")"\n'
            'mpirun -np "${NP:-3}" "${LIGGGHTS_BIN:?}" '
            '-in in.debris_injection > run_stdout.log 2> run_stderr.log\n'
        )
        write_reproducible(case_dir / "run.sh", runner)
        (case_dir / "run.sh").chmod(0o755)
        row = dict(record)
        row.update(
            {
                "run_id": run_id,
                "case_dir": str(case_dir.relative_to(project_root)),
                "run_steps": run_steps,
                "bed_model": "dynamic_contacting_bed",
                "matched_frozen_run_id": source_id,
                "activation_status": "prepared_not_launched",
            }
        )
        rows.append(row)
        run_ids.append(run_id)

    manifest = pd.DataFrame(rows)
    write_reproducible(
        out_dir / "dynamic_bed_formal_manifest.csv", manifest.to_csv(index=False)
    )
    launcher = out_dir / "run_dynamic_bed_formal_queue.sh"
    write_reproducible(
        launcher,
        queue_text(
            run_ids,
            branch_slug="dynamic_bed",
            display_name="dynamic-bed",
            require_frozen_bed=False,
        ),
    )
    launcher.chmod(0o755)
    status = {
        "status": "prepared_not_launched",
        "case_count": len(manifest),
        "source_manifest": str(manifest_path),
        "activation_condition": (
            "Activate only if any matched three-case dynamic-bed comparison has "
            "absolute BTC change above 0.05 or absolute relative RMST change above 0.15."
        ),
        "scientific_reason": (
            "A failed frozen-bed sensitivity requires replacement of the entire "
            "quantitative matrix, not a wording-only limitation."
        ),
    }
    write_reproducible(
        out_dir / "CONTINGENCY_STATUS.json", json.dumps(status, indent=2) + "\n"
    )
    return manifest


def main() -> int:
    """Materialize the inactive dynamic-bed formal replacement matrix."""
    args = parse_args()
    frame = materialize(
        Path(args.project_root).resolve(),
        Path(args.source_root).resolve(),
        Path(args.manifest).resolve(),
        Path(args.out).resolve(),
    )
    print(
        f"Prepared {len(frame)} dynamic-bed cases without launching them; "
        f"run steps {sorted(frame['run_steps'].unique().tolist())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
