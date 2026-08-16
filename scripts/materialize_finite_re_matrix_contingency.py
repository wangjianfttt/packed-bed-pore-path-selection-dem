#!/usr/bin/env python3
"""Prepare a Schiller--Naumann replacement for every formal transport case."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import yaml

from materialize_finite_re_drag_sensitivity import (
    replace_force_block,
    validate_audited_source_input,
)
from materialize_full_vector_matrix_contingency import (
    queue_text,
    source_run_steps,
    write_reproducible,
)


def parse_args() -> argparse.Namespace:
    """Parse formal-matrix paths, fluid properties, and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gas-density", type=float, default=0.164)
    parser.add_argument("--gas-viscosity", type=float, default=1.96e-5)
    return parser.parse_args()


def contingency_run_id(source_id: str) -> str:
    """Derive a traceable finite-Re run ID without changing case factors."""
    prefix = "paper1_rescue_open_"
    if not source_id.startswith(prefix):
        raise ValueError(f"Unexpected formal source run ID: {source_id}")
    return "paper1_finite_re_open_" + source_id[len(prefix) :]


def validate_fluid_properties(project_root: Path, rho_g: float, mu_g: float) -> None:
    """Require positive properties identical to the formal baseline values."""
    if rho_g <= 0.0 or mu_g <= 0.0:
        raise ValueError("Gas density and viscosity must be positive")
    base_path = project_root / "configs/base.yaml"
    if not base_path.is_file():
        raise FileNotFoundError(base_path)
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    expected_rho = float(base["rho_g"])
    expected_mu = float(base["mu_g"])
    if not math.isclose(rho_g, expected_rho, rel_tol=0.0, abs_tol=1.0e-15):
        raise ValueError(
            f"Finite-Re gas density {rho_g:g} does not match baseline rho_g {expected_rho:g}"
        )
    if not math.isclose(mu_g, expected_mu, rel_tol=0.0, abs_tol=1.0e-15):
        raise ValueError(
            f"Finite-Re viscosity {mu_g:g} does not match baseline mu_g {expected_mu:g}"
        )


def render_case(
    source_dir: Path,
    source_id: str,
    run_id: str,
    ratio: float,
    velocity: float,
    rho_g: float,
    mu_g: float,
) -> tuple[str, str, int]:
    """Transform one audited axial-Stokes case and preserve its duration."""
    input_path = source_dir / "in.debris_injection"
    config_path = source_dir / "debris.yaml"
    if not input_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"Incomplete source case: {source_dir}")
    source_text = input_path.read_text(encoding="utf-8")
    validate_audited_source_input(source_text, source_id)
    run_steps = source_run_steps(source_text, source_id)
    transformed = replace_force_block(
        source_text.replace(source_id, run_id),
        ratio * 1.0e-3,
        velocity,
        rho_g,
        mu_g,
    )
    if source_run_steps(transformed, run_id) != run_steps:
        raise ValueError(f"Run duration changed while transforming {source_id}")
    for suffix in ("all", "type2"):
        expected = f"{run_id}_{suffix}_{run_steps}.dump"
        if expected not in transformed:
            raise ValueError(f"Final {suffix} dump no longer matches {run_steps} steps")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.update(
        {
            "case_name": run_id,
            "restart_prefix": run_id,
            "dump_file_all": f"{run_id}_all_*.dump",
            "dump_file_debris": f"{run_id}_type2_*.dump",
            "log_file": f"{run_id}.log",
            "restart_out": f"{run_id}.restart",
            "drag_model": "schiller_naumann_addforce",
            "gas_density": rho_g,
        }
    )
    config["notes"] = {
        "evidence_role": ["finite_re_formal_matrix_contingency"],
        "matched_axial_stokes_run_id": source_id,
        "activation_rule": (
            "Run only if the predeclared three-case Schiller--Naumann sensitivity "
            "exceeds the BTC or RMST acceptance bound."
        ),
        "duration_policy": "The source production run length is preserved exactly.",
        "force_model": (
            "Instantaneous axial Schiller--Naumann correction using the matched "
            "helium density and viscosity; no constant force multiplier."
        ),
    }
    return transformed, yaml.safe_dump(config, sort_keys=False), run_steps


def materialize(
    project_root: Path,
    source_root: Path,
    manifest_path: Path,
    out_dir: Path,
    rho_g: float,
    mu_g: float,
) -> pd.DataFrame:
    """Prepare the complete inactive finite-Re matrix and provenance files."""
    validate_fluid_properties(project_root, rho_g, mu_g)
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
            source_root / source_id,
            source_id,
            run_id,
            float(record["df_over_dp"]),
            float(record["gas_velocity_m_s"]),
            rho_g,
            mu_g,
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
                "drag_model": "schiller_naumann_addforce",
                "gas_density_kg_m3": rho_g,
                "gas_viscosity_pa_s": mu_g,
                "matched_axial_stokes_run_id": source_id,
                "activation_status": "prepared_not_launched",
            }
        )
        rows.append(row)
        run_ids.append(run_id)

    manifest = pd.DataFrame(rows)
    write_reproducible(
        out_dir / "finite_re_formal_manifest.csv", manifest.to_csv(index=False)
    )
    launcher = out_dir / "run_finite_re_formal_queue.sh"
    write_reproducible(
        launcher,
        queue_text(run_ids, branch_slug="finite_re", display_name="finite-Re"),
    )
    launcher.chmod(0o755)
    status = {
        "status": "prepared_not_launched",
        "case_count": len(manifest),
        "source_manifest": str(manifest_path),
        "gas_density_kg_m3": rho_g,
        "gas_viscosity_pa_s": mu_g,
        "activation_condition": (
            "Activate only if any matched three-case Schiller--Naumann comparison "
            "has absolute BTC change above 0.05 or absolute relative RMST change above 0.15."
        ),
        "scientific_reason": (
            "A failed finite-Re sensitivity requires replacement of the entire "
            "quantitative matrix, not a wording-only limitation."
        ),
    }
    write_reproducible(
        out_dir / "CONTINGENCY_STATUS.json", json.dumps(status, indent=2) + "\n"
    )
    return manifest


def main() -> int:
    """Materialize the inactive finite-Re formal replacement matrix."""
    args = parse_args()
    frame = materialize(
        Path(args.project_root).resolve(),
        Path(args.source_root).resolve(),
        Path(args.manifest).resolve(),
        Path(args.out).resolve(),
        float(args.gas_density),
        float(args.gas_viscosity),
    )
    print(
        f"Prepared {len(frame)} finite-Re cases without launching them; "
        f"run steps {sorted(frame['run_steps'].unique().tolist())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
