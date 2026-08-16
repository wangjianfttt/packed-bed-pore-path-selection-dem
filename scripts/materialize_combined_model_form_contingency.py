#!/usr/bin/env python3
"""Prepare a combined physical-model replacement for all 35 formal cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import pandas as pd
import yaml

from materialize_dynamic_bed_sensitivity import make_dynamic
from materialize_finite_re_drag_sensitivity import (
    replace_force_block as replace_finite_re_force,
    validate_audited_source_input,
)
from materialize_full_vector_matrix_contingency import (
    queue_text,
    source_run_steps,
    write_reproducible,
)
from materialize_vector_stokes_drag_sensitivity import (
    replace_force_block as replace_vector_stokes_force,
)


REPLACEMENT_ORDER = (
    "finite_re_drag",
    "full_vector_drag",
    "dynamic_bed",
)
REPLACEMENT_LABELS = {
    "finite_re_drag": "finite_re",
    "full_vector_drag": "full_vector",
    "dynamic_bed": "dynamic_bed",
}


def parse_args() -> argparse.Namespace:
    """Parse source paths, selected replacements, and helium properties."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--replacements",
        nargs="+",
        required=True,
        choices=REPLACEMENT_ORDER,
    )
    parser.add_argument("--gas-density", type=float, default=0.164)
    parser.add_argument("--gas-viscosity", type=float, default=1.96e-5)
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one source file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_replacements(values: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Return two or three unique replacement names in canonical order."""
    selected = set(values)
    unknown = selected.difference(REPLACEMENT_ORDER)
    if unknown:
        raise ValueError(f"Unknown replacements: {sorted(unknown)}")
    if len(values) != len(selected):
        raise ValueError("Replacement names must be unique")
    if len(selected) not in (2, 3):
        raise ValueError("A combined contingency requires two or three replacements")
    return tuple(name for name in REPLACEMENT_ORDER if name in selected)


def validate_fluid_properties(project_root: Path, rho_g: float, mu_g: float) -> None:
    """Require positive helium properties equal to the formal baseline values."""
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
            f"Gas density {rho_g:g} does not match baseline rho_g {expected_rho:g}"
        )
    if not math.isclose(mu_g, expected_mu, rel_tol=0.0, abs_tol=1.0e-15):
        raise ValueError(
            f"Gas viscosity {mu_g:g} does not match baseline mu_g {expected_mu:g}"
        )


def replace_vector_finite_re_force(
    text: str,
    diameter_m: float,
    velocity: float,
    rho_g: float,
    mu_g: float,
) -> str:
    """Replace axial Stokes drag with vector Schiller--Naumann drag."""
    coefficient = 3.0 * math.pi * mu_g * diameter_m
    pattern = re.compile(
        r"# Simplified Stokes drag.*?"
        r"fix debris_drag all addforce v_debris_drag 0\.0 0\.0",
        re.DOTALL,
    )
    replacement = f"""# Full-vector Schiller-Naumann one-way drag contingency.
# Re_f uses the instantaneous magnitude of the slip vector (ug-vx,-vy,-vz).
variable debris_slip_x atom {velocity:.12g}-vx
variable debris_slip_y atom 0.0-vy
variable debris_slip_z atom 0.0-vz
variable debris_slip_mag atom sqrt(v_debris_slip_x^2+v_debris_slip_y^2+v_debris_slip_z^2)
variable debris_re atom {rho_g:.12g}*{diameter_m:.12g}*v_debris_slip_mag/{mu_g:.12g}
variable drag_correction atom 1.0+0.15*(v_debris_re^0.687)
variable debris_drag_x atom (type==2)*{coefficient:.12g}*v_debris_slip_x*v_drag_correction
variable debris_drag_y atom (type==2)*{coefficient:.12g}*v_debris_slip_y*v_drag_correction
variable debris_drag_z atom (type==2)*{coefficient:.12g}*v_debris_slip_z*v_drag_correction
fix debris_drag all addforce v_debris_drag_x v_debris_drag_y v_debris_drag_z"""
    output, count = pattern.subn(replacement, text)
    if count != 1:
        raise ValueError(f"Expected one axial Stokes force block, replaced {count}")
    return output


def combined_run_id(source_id: str, replacements: tuple[str, ...]) -> str:
    """Derive a traceable run ID while retaining all formal factor labels."""
    prefix = "paper1_rescue_open_"
    if not source_id.startswith(prefix):
        raise ValueError(f"Unexpected formal source run ID: {source_id}")
    model = "_".join(REPLACEMENT_LABELS[name] for name in replacements)
    return f"paper1_combined_{model}_open_{source_id[len(prefix):]}"


def combined_directory_name(replacements: tuple[str, ...]) -> str:
    """Return the canonical directory name for one combined replacement set."""
    selected = normalize_replacements(replacements)
    return "combined_" + "_".join(REPLACEMENT_LABELS[name] for name in selected)


def drag_model_name(replacements: tuple[str, ...]) -> str:
    """Return the exact drag model represented by the selected changes."""
    finite = "finite_re_drag" in replacements
    vector = "full_vector_drag" in replacements
    if finite and vector:
        return "full_vector_schiller_naumann_addforce"
    if finite:
        return "axial_schiller_naumann_addforce"
    if vector:
        return "full_vector_stokes_addforce"
    return "axial_stokes_addforce"


def transform_force(
    source_text: str,
    replacements: tuple[str, ...],
    diameter_m: float,
    velocity: float,
    rho_g: float,
    mu_g: float,
) -> str:
    """Apply exactly one force-law transformation to a baseline input."""
    finite = "finite_re_drag" in replacements
    vector = "full_vector_drag" in replacements
    if finite and vector:
        return replace_vector_finite_re_force(
            source_text, diameter_m, velocity, rho_g, mu_g
        )
    if finite:
        return replace_finite_re_force(
            source_text, diameter_m, velocity, rho_g, mu_g
        )
    if vector:
        return replace_vector_stokes_force(
            source_text, diameter_m, velocity, mu_g
        )
    return source_text


def render_case(
    source_dir: Path,
    source_id: str,
    run_id: str,
    ratio: float,
    velocity: float,
    replacements: tuple[str, ...],
    rho_g: float,
    mu_g: float,
) -> tuple[str, str, int, str, str]:
    """Transform one formal baseline case and preserve its exact duration."""
    input_path = source_dir / "in.debris_injection"
    config_path = source_dir / "debris.yaml"
    if not input_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"Incomplete source case: {source_dir}")
    source_text = input_path.read_text(encoding="utf-8")
    validate_audited_source_input(source_text, source_id)
    run_steps = source_run_steps(source_text, source_id)
    transformed = transform_force(
        source_text,
        replacements,
        ratio * 1.0e-3,
        velocity,
        rho_g,
        mu_g,
    )
    if "dynamic_bed" in replacements:
        transformed = make_dynamic(transformed, source_id, run_id, run_steps)
    else:
        transformed = transformed.replace(source_id, run_id)
    if source_run_steps(transformed, run_id) != run_steps:
        raise ValueError(f"Run duration changed while transforming {source_id}")
    for suffix in ("all", "type2"):
        expected = f"{run_id}_{suffix}_{run_steps}.dump"
        if transformed.count(expected) != 1:
            raise ValueError(f"Final {suffix} dump no longer matches {run_steps} steps")
    if transformed.count("fix debris_drag all addforce") != 1:
        raise ValueError(f"Combined case {run_id} does not contain exactly one drag fix")
    dynamic = "dynamic_bed" in replacements
    if dynamic and ("fix freeze_bed" in transformed or "exclude group bed bed" in transformed):
        raise ValueError(f"Frozen-bed commands remain in dynamic case {run_id}")
    if not dynamic and (
        "fix freeze_bed bed freeze" not in transformed
        or "neigh_modify exclude group bed bed" not in transformed
    ):
        raise ValueError(f"Frozen-bed controls changed in case {run_id}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.update(
        {
            "case_name": run_id,
            "restart_prefix": run_id,
            "dump_file_all": f"{run_id}_all_*.dump",
            "dump_file_debris": f"{run_id}_type2_*.dump",
            "log_file": f"{run_id}.log",
            "restart_out": f"{run_id}.restart",
            "drag_model": drag_model_name(replacements),
            "bed_model": (
                "dynamic_contacting_bed" if dynamic else "frozen_bed_matrix"
            ),
            "gas_density": rho_g,
            "gas_viscosity": mu_g,
        }
    )
    config["notes"] = {
        "evidence_role": ["combined_model_form_matrix_contingency"],
        "required_replacements": list(replacements),
        "matched_axial_stokes_frozen_run_id": source_id,
        "activation_rule": (
            "Run only when the terminal model-form resolver selects these two "
            "or three replacements together."
        ),
        "duration_policy": "The source production run length is preserved exactly.",
        "force_policy": (
            "One mutually consistent force law is applied; force corrections are "
            "not added as duplicate LIGGGHTS fixes."
        ),
    }
    return (
        transformed,
        yaml.safe_dump(config, sort_keys=False),
        run_steps,
        sha256(input_path),
        sha256(config_path),
    )


def validate_manifest(frame: pd.DataFrame) -> None:
    """Require the complete declared 35-case design and nonmissing factors."""
    required = {
        "run_id",
        "df_over_dp",
        "gas_velocity_m_s",
        "bed_seed",
        "release_seed",
        "observation_time_s",
        "groups",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Formal manifest is missing columns: {sorted(missing)}")
    if len(frame) != 35 or frame["run_id"].duplicated().any():
        raise ValueError("The combined contingency requires exactly 35 unique formal runs")
    if frame[list(required)].isna().any().any():
        raise ValueError("Formal manifest contains missing case factors")
    factors = [
        "df_over_dp",
        "gas_velocity_m_s",
        "bed_seed",
        "release_seed",
        "observation_time_s",
    ]
    if frame.duplicated(factors).any():
        raise ValueError("Formal manifest contains duplicate factor-and-seed cases")


def materialize(
    project_root: Path,
    source_root: Path,
    manifest_path: Path,
    out_dir: Path,
    replacements: list[str] | tuple[str, ...],
    rho_g: float,
    mu_g: float,
) -> pd.DataFrame:
    """Prepare one inactive 35-case combined replacement with full provenance."""
    selected = normalize_replacements(replacements)
    validate_fluid_properties(project_root, rho_g, mu_g)
    source = pd.read_csv(manifest_path)
    validate_manifest(source)

    rows: list[dict[str, object]] = []
    run_ids: list[str] = []
    for record in source.to_dict("records"):
        source_id = str(record["run_id"])
        run_id = combined_run_id(source_id, selected)
        case_dir = out_dir / run_id
        input_text, config_text, run_steps, input_hash, config_hash = render_case(
            source_root / source_id,
            source_id,
            run_id,
            float(record["df_over_dp"]),
            float(record["gas_velocity_m_s"]),
            selected,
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
                "drag_model": drag_model_name(selected),
                "bed_model": (
                    "dynamic_contacting_bed"
                    if "dynamic_bed" in selected
                    else "frozen_bed_matrix"
                ),
                "required_replacements": ";".join(selected),
                "gas_density_kg_m3": rho_g,
                "gas_viscosity_pa_s": mu_g,
                "matched_axial_stokes_frozen_run_id": source_id,
                "source_input_sha256": input_hash,
                "source_config_sha256": config_hash,
                "activation_status": "prepared_not_launched",
            }
        )
        rows.append(row)
        run_ids.append(run_id)

    manifest = pd.DataFrame(rows)
    write_reproducible(
        out_dir / "combined_model_form_manifest.csv", manifest.to_csv(index=False)
    )
    branch_slug = combined_directory_name(selected)
    launcher = out_dir / "run_combined_model_form_queue.sh"
    write_reproducible(
        launcher,
        queue_text(
            run_ids,
            branch_slug=branch_slug,
            display_name="combined-model",
            require_frozen_bed="dynamic_bed" not in selected,
        ),
    )
    launcher.chmod(0o755)
    status = {
        "schema_version": 1,
        "status": "prepared_not_launched",
        "case_count": len(manifest),
        "required_replacements": list(selected),
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": sha256(manifest_path),
        "gas_density_kg_m3": rho_g,
        "gas_viscosity_pa_s": mu_g,
        "automatic_solver_launch_authorized": False,
        "activation_condition": (
            "Activate only when the terminal model-form route requires exactly "
            "this combined set of replacements."
        ),
        "scientific_reason": (
            "When more than one baseline simplification fails its paired BTC or "
            "RMST bound, the formal matrix must use one combined physical model."
        ),
    }
    write_reproducible(
        out_dir / "CONTINGENCY_STATUS.json", json.dumps(status, indent=2) + "\n"
    )
    return manifest


def main() -> int:
    """Materialize the selected inactive combined matrix without launching it."""
    args = parse_args()
    frame = materialize(
        Path(args.project_root).resolve(),
        Path(args.source_root).resolve(),
        Path(args.manifest).resolve(),
        Path(args.out).resolve(),
        list(args.replacements),
        float(args.gas_density),
        float(args.gas_viscosity),
    )
    print(
        f"Prepared {len(frame)} combined cases without launching them; "
        f"run steps {sorted(frame['run_steps'].unique().tolist())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
