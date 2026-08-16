#!/usr/bin/env python3
"""Materialize matched gas-swept dynamic-bed sensitivity cases."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import pandas as pd
import yaml


BED_ONLY_OUTLET_SUPPORT = (
    "fix wall_x1_bed bed wall/gran model hertz tangential history primitive "
    "type 1 xplane 0.045 limitForce on"
)


def label(value: float) -> str:
    """Return a compact filesystem-safe value."""
    return f"{value:g}".replace(".", "p")


def validate_source(text: str, source_id: str) -> None:
    """Require the complete corrected frozen-bed source protocol."""
    tokens = [
        "pair_style gran model hertz tangential history limitForce on",
        "thermo_modify lost ignore norm no",
        "# No wall_x1:",
        "_reequilibrated_stage2_90gpa.data",
        "group bed type 1",
        "neigh_modify exclude group bed bed",
        "fix freeze_bed bed freeze",
        "fix integrator all nve/sphere",
    ]
    missing = [token for token in tokens if token not in text]
    restitution = re.search(
        r"(?m)^fix restitution .* peratomtypepair 2((?:\s+[-+0-9.eE]+){4})\s*$", text
    )
    values = [] if restitution is None else [float(v) for v in restitution.group(1).split()]
    if len(values) != 4 or any(not math.isclose(v, 0.43624, abs_tol=1e-12) for v in values):
        missing.append("calibrated restitution")
    if (
        len(re.findall(r"(?m)^fix wall_.* limitForce on\s*$", text)) != 5
        or re.search(r"(?m)^fix wall_x1 ", text)
    ):
        missing.append("five limited walls and no downstream contact wall")
    if "thermo_modify lost error norm no" in text:
        missing.append("no conflicting lost-error policy")
    lid = re.search(r"(?m)^fix wall_z1 .* zplane ([-+0-9.eE]+) limitForce on\s*$", text)
    if lid is None or not 0.012 < float(lid.group(1)) < 0.014:
        missing.append("physical lid")
    if missing:
        raise ValueError(f"Source input {source_id} is not audit-compatible: {missing}")


def make_dynamic(text: str, source_id: str, run_id: str, run_steps: int) -> str:
    """Enable bed motion while retaining type 1 behind a permeable outlet support."""
    validate_source(text, source_id)
    output = text.replace(source_id, run_id)
    output = re.sub(
        r"(?m)^# Bed-bed forces are dynamically irrelevant because type 1 is frozen\.\n"
        r"^# Fine-bed and fine-fine contact pairs remain active\.\n",
        "# Dynamic-bed sensitivity: all contact pairs remain active.\n",
        output,
    )
    output, exclusion_count = re.subn(
        r"(?m)^neigh_modify exclude group bed bed\s*\n", "", output, count=1
    )
    output, freeze_count = re.subn(
        r"(?m)^fix freeze_bed bed freeze\s*\n", "", output, count=1
    )
    output, run_count = re.subn(
        r"(?m)^run\s+\d+\s*$", f"run {run_steps}", output, count=1
    )
    if (exclusion_count, freeze_count, run_count) != (1, 1, 1):
        raise ValueError("Expected one exclusion, freeze, and production run")
    for suffix in ("all", "type2"):
        output, count = re.subn(
            rf"(?m)^write_dump all custom {re.escape(run_id)}_{suffix}_\d+\.dump ",
            f"write_dump all custom {run_id}_{suffix}_{run_steps}.dump ",
            output,
            count=1,
        )
        if count != 1:
            raise ValueError(f"Expected one final {suffix} dump in {source_id}")
    if "fix integrator all nve/sphere" not in output:
        raise ValueError("Dynamic bed requires integration of both particle types")
    if "exclude group bed bed" in output or "fix freeze_bed" in output:
        raise ValueError("Frozen-bed commands remain after transformation")
    marker = "# No wall_x1: particles leave through the nonperiodic x-high boundary."
    if output.count(marker) != 1:
        raise ValueError("Expected one open-outlet marker")
    output = output.replace(
        marker,
        marker
        + "\n# Type-1 support retains the mobile bed skeleton; type-2 fines do not contact it."
        + "\n"
        + BED_ONLY_OUTLET_SUPPORT,
        1,
    )
    support = re.findall(
        r"(?m)^fix\s+\S+\s+(\S+)\s+wall/gran\b.*\bxplane\s+0\.045(?:0*)\b.*$",
        output,
    )
    if support != ["bed"] or output.count(BED_ONLY_OUTLET_SUPPORT) != 1:
        raise ValueError("Dynamic bed requires exactly one type-1-only outlet support")
    return output


def materialize(project_root: Path, source_root: Path, config: dict, out: Path) -> pd.DataFrame:
    """Write three paired dynamic-bed cases and their manifest."""
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in config["cases"]:
        source_id = str(case["source_run_id"])
        source_dir = source_root / source_id
        ratio = float(case["df_over_dp"])
        velocity = float(case["gas_velocity_m_s"])
        run_id = (
            f"paper1_dynamic_bed_df{label(ratio)}_ug{label(velocity)}"
            "_b401_r401_t0p04"
        )
        case_dir = out / run_id
        case_dir.mkdir(parents=True, exist_ok=True)
        text = make_dynamic(
            (source_dir / "in.debris_injection").read_text(encoding="utf-8"),
            source_id,
            run_id,
            int(config["run_steps"]),
        )
        (case_dir / "in.debris_injection").write_text(text, encoding="utf-8")
        debris = yaml.safe_load((source_dir / "debris.yaml").read_text(encoding="utf-8"))
        debris.update(
            {
                "case_name": run_id,
                "restart_prefix": run_id,
                "dump_file_all": f"{run_id}_all_*.dump",
                "dump_file_debris": f"{run_id}_type2_*.dump",
                "log_file": f"{run_id}.log",
                "restart_out": f"{run_id}.restart",
                "simulation_time": float(config["observation_time_s"]) + 0.0005,
            }
        )
        debris["notes"] = {
            "evidence_role": ["dynamic_bed_sensitivity"],
            "matched_frozen_run_id": source_id,
            "predeclared_role": case["role"],
            "controlled_difference": (
                "bed particles integrated; bed-bed contacts active; type-1-only "
                "outlet support retains the skeleton while type-2 fines remain open"
            ),
        }
        (case_dir / "debris.yaml").write_text(
            yaml.safe_dump(debris, sort_keys=False), encoding="utf-8"
        )
        launcher = case_dir / "run.sh"
        launcher.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            "cd \"$(dirname \"$0\")\"\n"
            "mpirun -np ${NP:-3} ${LIGGGHTS_BIN:?} -in in.debris_injection "
            "> run_stdout.log 2> run_stderr.log\n",
            encoding="utf-8",
        )
        launcher.chmod(0o755)
        rows.append(
            {
                "run_id": run_id,
                "case_dir": str(case_dir.relative_to(project_root)),
                "observation_time_s": float(config["observation_time_s"]),
                "df_over_dp": ratio,
                "gas_velocity_m_s": velocity,
                "bed_seed": 401,
                "release_seed": 401,
                "groups": "dynamic_bed_sensitivity",
                "matched_frozen_run_id": source_id,
                "predeclared_role": case["role"],
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "dynamic_bed_manifest.csv", index=False)
    return frame


def parse_args() -> argparse.Namespace:
    """Parse project, source, config, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Materialize the configured dynamic-bed branch."""
    args = parse_args()
    frame = materialize(
        Path(args.project_root).resolve(),
        Path(args.source_root).resolve(),
        yaml.safe_load(Path(args.config).read_text(encoding="utf-8")),
        Path(args.out).resolve(),
    )
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
