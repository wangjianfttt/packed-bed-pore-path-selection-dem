#!/usr/bin/env python3
"""Materialize Schiller-Naumann sensitivity cases from audited Stokes inputs."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import pandas as pd
import yaml


AUDITED_RESTITUTION = 0.43624


def validate_audited_source_input(text: str, source_id: str) -> None:
    """Require the corrected contact, lid, outlet, and freeze-order protocol."""
    required = {
        "limited pair contact": "pair_style gran model hertz tangential history limitForce on",
        "open-boundary removal accounting": "thermo_modify lost ignore norm no",
        "open downstream boundary": "# No wall_x1:",
        "accepted re-equilibrated bed": "_reequilibrated_stage2_90gpa.data",
        "frozen-bed pair exclusion": "neigh_modify exclude group bed bed",
    }
    missing = [label for label, token in required.items() if token not in text]
    restitution = re.search(
        r"(?m)^fix restitution .* peratomtypepair 2((?:\s+[-+0-9.eE]+){4})\s*$", text
    )
    values = [] if restitution is None else [float(value) for value in restitution.group(1).split()]
    if len(values) != 4 or any(not math.isclose(value, AUDITED_RESTITUTION, abs_tol=1e-12) for value in values):
        missing.append("calibrated restitution matrix")
    limited_walls = re.findall(r"(?m)^fix wall_.* wall/gran .* limitForce on\s*$", text)
    if len(limited_walls) != 5 or re.search(r"(?m)^fix wall_x1 ", text):
        missing.append("five limited walls and no downstream contact wall")
    if "thermo_modify lost error norm no" in text:
        missing.append("no conflicting lost-error policy")
    lid = re.search(r"(?m)^fix wall_z1 .* zplane ([-+0-9.eE]+) limitForce on\s*$", text)
    if lid is None or not 0.012 < float(lid.group(1)) < 0.014:
        missing.append("packing-specific physical lid")
    freeze = text.find("fix freeze_bed bed freeze")
    drag = text.find("fix debris_drag all addforce")
    run = re.search(r"(?m)^run\s+\d+\s*$", text)
    if freeze < 0 or drag < 0 or run is None or not drag < freeze < run.start():
        missing.append("freeze after drag and before production run")
    if missing:
        raise ValueError(f"Source input {source_id} is not audit-compatible: {', '.join(missing)}")


def parse_args() -> argparse.Namespace:
    """Parse project, source-case, configuration, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def case_label(value: float) -> str:
    """Return a filesystem-safe compact floating-point label."""
    return f"{value:g}".replace(".", "p")


def replace_force_block(text: str, diameter_m: float, velocity: float, rho_g: float, mu_g: float) -> str:
    """Replace the Stokes force line with a velocity-dependent finite-Re correction."""
    coefficient = 3.0 * math.pi * mu_g * diameter_m
    pattern = re.compile(r"# Simplified Stokes drag.*?fix debris_drag all addforce v_debris_drag 0\.0 0\.0", re.DOTALL)
    replacement = f"""# Schiller-Naumann sensitivity: Stokes drag multiplied by 1+0.15*Re_f^0.687.
# Re_f uses the instantaneous axial relative speed; no constant drag multiplier is applied.
variable debris_re atom {rho_g:.12g}*{diameter_m:.12g}*abs({velocity:.12g}-vx)/{mu_g:.12g}
variable drag_correction atom 1.0+0.15*(v_debris_re^0.687)
variable debris_drag atom (type==2)*{coefficient:.12g}*({velocity:.12g}-vx)*v_drag_correction
fix debris_drag all addforce v_debris_drag 0.0 0.0"""
    output, count = pattern.subn(replacement, text)
    if count != 1:
        raise ValueError(f"Expected one Stokes force block, replaced {count}.")
    return output


def materialize(project_root: Path, source_root: Path, config: dict, out_dir: Path) -> pd.DataFrame:
    """Generate three matched finite-Re cases and their analysis manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    rho_g = float(config["gas_density_kg_m3"])
    mu_g = float(config["gas_viscosity_pa_s"])
    base_path = project_root / "configs/base.yaml"
    if not base_path.exists():
        raise FileNotFoundError(base_path)
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    if not math.isclose(rho_g, float(base["rho_g"]), rel_tol=0.0, abs_tol=1.0e-15):
        raise ValueError(
            f"Finite-Re gas density {rho_g:g} does not match baseline rho_g {float(base['rho_g']):g}."
        )
    if not math.isclose(mu_g, float(base["mu_g"]), rel_tol=0.0, abs_tol=1.0e-15):
        raise ValueError(
            f"Finite-Re viscosity {mu_g:g} does not match baseline mu_g {float(base['mu_g']):g}."
        )
    run_steps = int(config["run_steps"])
    for index, case in enumerate(config["cases"], start=1):
        source_id = str(case["source_run_id"])
        source_dir = source_root / source_id
        if not source_dir.exists():
            raise FileNotFoundError(source_dir)
        ratio = float(case["df_over_dp"])
        velocity = float(case["gas_velocity_m_s"])
        run_id = f"paper1_drag_sn_df{case_label(ratio)}_ug{case_label(velocity)}_b401_r401_t0p04"
        case_dir = out_dir / run_id
        case_dir.mkdir(parents=True, exist_ok=True)
        input_text = (source_dir / "in.debris_injection").read_text(encoding="utf-8")
        validate_audited_source_input(input_text, source_id)
        input_text = input_text.replace(source_id, run_id)
        input_text = re.sub(r"^run\s+\d+\s*$", f"run {run_steps}", input_text, count=1, flags=re.MULTILINE)
        for suffix in ("all", "type2"):
            input_text, count = re.subn(
                rf"(?m)^write_dump all custom {re.escape(run_id)}_{suffix}_\d+\.dump ",
                f"write_dump all custom {run_id}_{suffix}_{run_steps}.dump ",
                input_text,
                count=1,
            )
            if count != 1:
                raise ValueError(f"Expected one final {suffix} dump in {source_id}")
        input_text = replace_force_block(input_text, ratio * 1.0e-3, velocity, rho_g, mu_g)
        if "neigh_modify exclude group bed bed" not in input_text:
            raise ValueError(f"Source input {source_id} lacks the audited frozen-bed pair exclusion.")
        if "thermo_modify lost ignore" not in input_text or "_reequilibrated_stage2_90gpa.data" not in input_text:
            raise ValueError(
                f"Source input {source_id} lacks open-boundary accounting or buffered box data."
            )
        (case_dir / "in.debris_injection").write_text(input_text, encoding="utf-8")
        case_config = yaml.safe_load((source_dir / "debris.yaml").read_text(encoding="utf-8"))
        case_config.update(
            {
                "case_name": run_id,
                "restart_prefix": run_id,
                "dump_file_all": f"{run_id}_all_*.dump",
                "dump_file_debris": f"{run_id}_type2_*.dump",
                "log_file": f"{run_id}.log",
                "restart_out": f"{run_id}.restart",
                "drag_model": "schiller_naumann_addforce",
                "gas_density": rho_g,
                "simulation_time": float(config["observation_time_s"]) + 0.0005,
            }
        )
        case_config["notes"] = {
            "evidence_role": ["finite_re_drag_sensitivity"],
            "matched_stokes_run_id": source_id,
            "predeclared_role": case["role"],
            "physical_constraint": "Instantaneous Schiller-Naumann correction; no constant force multiplier.",
        }
        (case_dir / "debris.yaml").write_text(yaml.safe_dump(case_config, sort_keys=False), encoding="utf-8")
        (case_dir / "run.sh").write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\nmpirun -np ${NP:-3} ${LIGGGHTS_BIN:?} -in in.debris_injection > run_stdout.log 2> run_stderr.log\n",
            encoding="utf-8",
        )
        (case_dir / "run.sh").chmod(0o755)
        rows.append(
            {
                "run_id": run_id,
                "case_dir": str(case_dir.relative_to(project_root)),
                "observation_time_s": float(config["observation_time_s"]),
                "df_over_dp": ratio,
                "gas_velocity_m_s": velocity,
                "bed_seed": 401,
                "release_seed": 401,
                "groups": "finite_re_drag_sensitivity",
                "matched_stokes_run_id": source_id,
                "predeclared_role": case["role"],
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "finite_re_drag_manifest.csv", index=False)
    return manifest


def main() -> int:
    """Materialize the configured finite-Re sensitivity branch."""
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    manifest = materialize(
        Path(args.project_root).resolve(),
        Path(args.source_root).resolve(),
        config,
        Path(args.out).resolve(),
    )
    print(manifest.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
