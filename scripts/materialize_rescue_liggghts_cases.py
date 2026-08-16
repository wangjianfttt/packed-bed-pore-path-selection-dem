#!/usr/bin/env python3
"""Materialize deduplicated Paper 1 rescue cases in a LIGGGHTS project.

The script converts the reviewer-facing rescue manifest into real bed and
fine-particle transport cases. Multiple observation-window and BTC-criterion
rows that can use the same trajectory are deliberately collapsed into one run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


BASE_BED_SEED = 20260602
BASE_RELEASE_SEED = 20260602
BED_OUTLET_M = 0.045
OUTLET_CAPTURE_LENGTH_M = 0.005
BED_TOP_CLEARANCE_M = 1.0e-6
TRANSPORT_DT_S = 5.0e-10
TRANSPORT_OUTPUT_INTERVAL_STEPS = 1_620_000
TRANSPORT_RESTART_INTERVAL_STEPS = 16_200_000
TRANSPORT_INSERTION_INTERVAL_STEPS = 40_000
TIMESTEP_CHECK_INTERVAL_STEPS = math.gcd(
    TRANSPORT_OUTPUT_INTERVAL_STEPS, TRANSPORT_INSERTION_INTERVAL_STEPS
)
PHYSICAL_RESTITUTION_TARGET = 0.5
LIMIT_FORCE_INPUT_RESTITUTION = 0.43624


@dataclass(frozen=True)
class RunSpec:
    """Unique physical transport run derived from one or more manifest rows."""

    df_over_dp: float
    gas_velocity: float
    bed_seed: int
    release_seed: int
    observation_time: float
    covered_case_ids: tuple[str, ...]
    groups: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, help="Root of the runnable DEM project.")
    parser.add_argument("--manifest", required=True, help="Rescue case manifest CSV.")
    parser.add_argument(
        "--groups",
        default="baseline_matrix,release_seed,observation_window,criterion_sensitivity,packing_seed",
        help="Comma-separated manifest groups to materialize.",
    )
    parser.add_argument("--prepare-beds", action="store_true", help="Generate b501/b601 bed and piston cases.")
    parser.add_argument("--overwrite", action="store_true", help="Replace previously generated inputs/configs.")
    parser.add_argument(
        "--accepted-bed-root",
        help="Root containing the three mechanically accepted 90 GPa bed cases.",
    )
    parser.add_argument(
        "--bed-equilibrium-audit",
        help="Passing bed-equilibrium JSON with SHA-256 provenance for each data file.",
    )
    return parser.parse_args()


def label(value: float) -> str:
    """Return a compact filesystem-safe numeric label."""
    return f"{value:g}".replace(".", "p")


def planned_transport_rows(manifest: pd.DataFrame, groups: set[str]) -> pd.DataFrame:
    """Return transport rows that still require execution or longer windows."""
    selected = manifest[manifest["group"].isin(groups)].copy()
    selected = selected[selected["status"] == "planned"]
    for column in ["df_over_dp", "gas_velocity_m_s", "bed_seed", "release_seed", "observation_time_s"]:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")
    return selected.dropna(
        subset=["df_over_dp", "gas_velocity_m_s", "bed_seed", "release_seed", "observation_time_s"]
    )


def deduplicate_runs(rows: pd.DataFrame) -> list[RunSpec]:
    """Collapse rows sharing a trajectory and retain the longest observation time."""
    specs: list[RunSpec] = []
    keys = ["df_over_dp", "gas_velocity_m_s", "bed_seed", "release_seed"]
    for key, group in rows.groupby(keys, sort=True):
        df_ratio, gas_velocity, bed_seed, release_seed = key
        specs.append(
            RunSpec(
                df_over_dp=float(df_ratio),
                gas_velocity=float(gas_velocity),
                bed_seed=int(bed_seed),
                release_seed=int(release_seed),
                observation_time=float(group["observation_time_s"].max()),
                covered_case_ids=tuple(sorted(group["case_id"].astype(str).unique())),
                groups=tuple(sorted(group["group"].astype(str).unique())),
            )
        )
    return specs


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping with a clear error for malformed input."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return data


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    """Write reproducible human-readable YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def prepare_bed_cases(project: Path, overwrite: bool) -> dict[int, Path]:
    """Generate two independent packing and piston-compaction case definitions."""
    base_path = project / "configs/base_li4sio4_1mm_10k_axial_cuboid.yaml"
    piston_path = project / "configs/piston_compaction_li4sio4_1mm_10k_axial_cuboid.yaml"
    base_template = load_yaml(base_path)
    piston_template = load_yaml(piston_path)
    bed_map = {
        401: project
        / "cases/bed_piston_compaction_li4sio4_1mm_10k_axial_cuboid/"
        / "li4sio4_1mm_10k_axial_cuboid_piston_compacted.restart"
    }
    queue_lines = ["#!/usr/bin/env bash", "set -euo pipefail", "ROOT=$(cd \"$(dirname \"$0\")/../../..\" && pwd)", "BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}", ""]

    for bed_label, offset in [(501, 100), (601, 200)]:
        bed_name = f"paper1_rescue_bed_b{bed_label}"
        compact_name = f"paper1_rescue_piston_b{bed_label}"
        bed_dir = project / "cases/clogging_scan/paper1_rescue_revision" / bed_name
        compact_dir = project / "cases/clogging_scan/paper1_rescue_revision" / compact_name
        bed_restart = f"{bed_name}.restart"
        compact_restart = f"{compact_name}.restart"
        bed_map[bed_label] = compact_dir / compact_restart

        base_cfg = dict(base_template)
        base_cfg["seed"] = BASE_BED_SEED + offset
        base_cfg["bed_generation"] = dict(base_template["bed_generation"])
        base_cfg["bed_generation"].update(
            {
                "case_name": bed_name,
                "restart_file": bed_restart,
                "dump_file": f"{bed_name}_*.dump",
            }
        )
        base_cfg.setdefault("notes", {})["rescue_bed_seed_label"] = bed_label

        piston_cfg = dict(piston_template)
        piston_cfg.update(
            {
                "restart_file": f"../{bed_name}/{bed_restart}",
                "case_name": compact_name,
                "restart_out": compact_restart,
                "dump_file": f"{compact_name}_*.dump",
            }
        )
        base_cfg_path = bed_dir / "base.yaml"
        piston_cfg_path = compact_dir / "piston.yaml"
        if overwrite or not base_cfg_path.exists():
            write_yaml(base_cfg_path, base_cfg)
        if overwrite or not piston_cfg_path.exists():
            write_yaml(piston_cfg_path, piston_cfg)

        subprocess.run(
            [
                "python3",
                str(project / "scripts/generate_liggghts_bed_case.py"),
                "--config",
                str(base_cfg_path),
                "--out",
                str(bed_dir),
            ],
            check=True,
        )
        subprocess.run(
            [
                "python3",
                str(project / "scripts/generate_box_piston_compaction_case.py"),
                "--base-config",
                str(base_cfg_path),
                "--compaction-config",
                str(piston_cfg_path),
                "--out",
                str(compact_dir),
            ],
            check=True,
        )
        queue_lines.extend(
            [
                f'(cd "$ROOT/{bed_dir.relative_to(project)}" && mpirun -np 4 "$BIN" -in in.generate_bed > run_stdout.log 2> run_stderr.log && cd "$ROOT/{compact_dir.relative_to(project)}" && mpirun -np 4 "$BIN" -in in.piston_compact_bed > run_stdout.log 2> run_stderr.log) &',
            ]
        )

    queue_lines.extend(["wait", "echo 'All rescue bed realizations completed.'", ""])
    queue_path = project / "cases/clogging_scan/paper1_rescue_revision/run_bed_realizations.sh"
    queue_path.write_text("\n".join(queue_lines), encoding="utf-8")
    queue_path.chmod(0o755)
    map_path = project / "cases/clogging_scan/paper1_rescue_revision/bed_restart_map.json"
    map_path.write_text(json.dumps({str(k): str(v) for k, v in bed_map.items()}, indent=2), encoding="utf-8")
    return bed_map


def existing_bed_map(project: Path) -> dict[int, Path]:
    """Return expanded frozen-bed data files suitable for open-outlet transport."""
    root = project / "cases/clogging_scan/paper1_rescue_revision"
    mapping = {
        label: root
        / f"bed_data_b{label}"
        / f"paper1_rescue_bed_b{label}_buffered_open.data"
        for label in (401, 501, 601)
    }
    return mapping


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one bed data file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def accepted_bed_map(root: Path, audit_path: Path) -> dict[int, Path]:
    """Return three accepted bed files after checking gate status and digests."""
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    cases = audit.get("cases", [])
    if not (
        audit.get("all_three_beds_passed") is True
        and int(audit.get("case_count", 0)) == 3
        and int(audit.get("passed_count", 0)) == 3
        and len(cases) == 3
    ):
        raise ValueError("Bed-equilibrium audit does not certify three accepted beds")
    mapping: dict[int, Path] = {}
    strict_checks = {
        "target_step", "terminal_frames_consecutive", "particle_count",
        "rms_speed", "max_speed", "q95_incremental_displacement",
        "max_incremental_displacement", "height_stability", "overlap",
        "packing_fraction", "fatal_absent", "restart_nonempty",
        "data_nonempty", "data_matches_final_dump",
    }
    for case in cases:
        run_id = str(case.get("run_id", ""))
        match = re.fullmatch(r"paper1_bed_b(401|501|601)_reequilibrated_stage2_90gpa", run_id)
        if match is None or case.get("passed") is not True:
            raise ValueError(f"Invalid accepted-bed record: {run_id}")
        checks = case.get("checks", {})
        if not (
            set(checks).issuperset(strict_checks)
            and all(checks.get(name) is True for name in strict_checks)
            and case.get("terminal_six_frame_steps")
            == [9_500_000, 9_600_000, 9_700_000, 9_800_000, 9_900_000, 10_000_000]
            and abs(
                float(case.get("data_dump_position_tolerance_m", float("nan")))
                - 1.0e-7
            )
            <= 1.0e-15
            and float(case.get("data_dump_max_position_difference_m", float("inf")))
            <= float(case.get("data_dump_position_tolerance_m", float("nan")))
        ):
            raise ValueError(f"Accepted bed lacks strict terminal evidence for b{match.group(1)}")
        label = int(match.group(1))
        data_path = root / run_id / f"{run_id}.data"
        expected_digest = str(case.get("final_data_sha256", ""))
        if not data_path.is_file() or len(expected_digest) != 64:
            raise ValueError(f"Missing accepted bed data or digest for b{label}")
        observed_digest = sha256(data_path)
        if observed_digest != expected_digest:
            raise ValueError(f"Accepted bed data digest mismatch for b{label}")
        mapping[label] = data_path
    if set(mapping) != {401, 501, 601}:
        raise ValueError(f"Accepted bed labels are incomplete: {sorted(mapping)}")
    return mapping


def transport_config(spec: RunSpec, restart: Path, case_name: str) -> dict[str, Any]:
    """Build the controlled frozen-bed transport configuration for one run."""
    return {
        "df_over_dp": spec.df_over_dp,
        "debris_density": 2390.0,
        "debris_injection_rate": 500000.0,
        "debris_total_number": 3000,
        "injection_region": {
            "x_min": 0.0005,
            "x_max": 0.0015,
            "y_min": 0.001,
            "y_max": 0.014,
            "z_min": 0.001,
            "z_max": 0.0125,
        },
        "injection_velocity": {"vx": 0.02, "vy": 0.0, "vz": 0.0},
        "gas_velocity": spec.gas_velocity,
        "drag_axis": "x",
        "drag_model": "stokes_addforce",
        "freeze_bed": True,
        "insertion_mode": "rate_region",
        "insertion_interval_steps": TRANSPORT_INSERTION_INTERVAL_STEPS,
        "simulation_time": spec.observation_time + 0.0005,
        "output_interval": TRANSPORT_OUTPUT_INTERVAL_STEPS,
        "insertion_maxattempt": 50000,
        "restart_interval": TRANSPORT_RESTART_INTERVAL_STEPS,
        "seed": BASE_RELEASE_SEED + spec.release_seed,
        "restart_file": str(restart),
        "physical_bed_outlet_m": BED_OUTLET_M,
        "outlet_buffer_length_m": OUTLET_CAPTURE_LENGTH_M,
        "open_downstream_boundary": True,
        "case_name": case_name,
        "restart_prefix": case_name,
        "dump_file_all": f"{case_name}_all_*.dump",
        "dump_file_debris": f"{case_name}_type2_*.dump",
        "log_file": f"{case_name}.log",
        "restart_out": f"{case_name}.restart",
        "notes": {
            "evidence_role": list(spec.groups),
            "bed_seed_label": spec.bed_seed,
            "release_seed_label": spec.release_seed,
            "covered_manifest_cases": list(spec.covered_case_ids),
            "physical_constraint": "One-way Stokes drag; no artificial force multiplier.",
            "time_step_evidence": "dt=5e-10 s; <=6.48% of the minimum-particle Rayleigh time.",
        },
    }


def patch_open_outlet_input(
    input_path: Path,
    bed_outlet: float = BED_OUTLET_M,
    capture_length: float = OUTLET_CAPTURE_LENGTH_M,
) -> None:
    """Switch to an expanded data box and remove the downstream contact wall.

    The empty downstream buffer brackets outlet passage in saved dumps, while
    the nonperiodic data-box boundary removes particles without reflection.
    Intentional removals are reconciled against insertion and thermo histories
    by the postprocessor.
    """
    if capture_length <= 0.0:
        raise ValueError("capture_length must be positive.")
    text = input_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    output: list[str] = []
    replaced_reader = False
    replaced_wall = False
    for line in lines:
        if line.startswith("read_restart "):
            source = line.split(maxsplit=1)[1]
            output.extend(
                [
                    f"read_data {source}",
                    "",
                    "# Open physical outlet followed by a downstream observation buffer.",
                    f"variable physical_bed_outlet equal {bed_outlet:.12g}",
                ]
            )
            replaced_reader = True
            continue
        if line.startswith("fix wall_x1 "):
            line = "# No wall_x1: particles leave through the nonperiodic x-high boundary."
            replaced_wall = True
        if line.startswith("thermo_modify lost "):
            line = "thermo_modify lost ignore norm no"
        output.append(line)
    if not replaced_reader:
        raise ValueError(f"Could not locate read_restart in {input_path}")
    if not replaced_wall:
        raise ValueError(f"Could not locate downstream wall_x1 in {input_path}")
    run_steps = [int(value) for value in re.findall(r"(?m)^run\s+(\d+)\s*$", text)]
    if len(run_steps) != 1:
        raise ValueError(f"Expected one run command in {input_path}")
    run_id = input_path.parent.name
    final_dumps = "\n".join(
        [
            f"write_dump all custom {run_id}_all_{run_steps[0]}.dump "
            "id type x y z vx vy vz radius modify sort id",
            f"write_dump all custom {run_id}_type2_{run_steps[0]}.dump "
            "id type x y z vx vy vz radius modify sort id",
        ]
    )
    rendered = "\n".join(output) + "\n"
    rendered = rendered.replace(
        f"\nwrite_restart {run_id}.restart\n",
        f"\n{final_dumps}\nwrite_restart {run_id}.restart\n",
    )
    if final_dumps not in rendered:
        raise ValueError(f"Could not insert final dump in {input_path}")
    input_path.write_text(rendered, encoding="utf-8")


def packed_bed_surface_top(data_path: Path) -> float:
    """Return the highest spherical surface in a granular data file."""
    lines = data_path.read_text(encoding="utf-8").splitlines()
    try:
        atom_start = lines.index("Atoms") + 1
    except ValueError as error:
        raise ValueError(f"Missing Atoms section in {data_path}") from error
    surfaces: list[float] = []
    for line in lines[atom_start:]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped[0].isalpha():
            break
        values = stripped.split()
        if len(values) < 7:
            raise ValueError(f"Malformed granular atom row in {data_path}: {line}")
        surfaces.append(float(values[6]) + 0.5 * float(values[2]))
    if not surfaces:
        raise ValueError(f"No granular atoms found in {data_path}")
    return max(surfaces)


def confine_occupied_bed_height(input_path: Path, bed_top_m: float) -> None:
    """Place the top contact wall immediately above the occupied bed.

    The source compaction box extends to 28 mm, whereas the settled 10,000-
    particle layer ends near 13.0 mm. Retaining the source-box top wall would
    leave an unintended freeboard bypass above the packed section.
    """
    if bed_top_m <= 0.0:
        raise ValueError("bed_top_m must be positive")
    text = input_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"(?m)^fix wall_z1 all wall/gran model hertz tangential history "
        r"primitive type 1 zplane [-+0-9.eE]+(?: limitForce on)?$"
    )
    replacement = (
        "fix wall_z1 all wall/gran model hertz tangential history primitive "
        f"type 1 zplane {bed_top_m:.12g} limitForce on"
    )
    text, count = pattern.subn(replacement, text)
    if count != 1:
        raise ValueError(f"Expected exactly one wall_z1 definition in {input_path}")
    input_path.write_text(text, encoding="utf-8")


def add_timestep_stability_check(
    input_path: Path,
    expected_dt_s: float = TRANSPORT_DT_S,
    check_interval_steps: int = TIMESTEP_CHECK_INTERVAL_STEPS,
) -> None:
    """Add a runtime Rayleigh/Hertz check for a declared transport time step."""
    if expected_dt_s <= 0.0 or check_interval_steps <= 0:
        raise ValueError("Time step and check interval must be positive.")
    text = input_path.read_text(encoding="utf-8")
    marker = f"timestep {expected_dt_s:g}"
    if marker not in text:
        raise ValueError(f"Expected transport timestep line `{marker}` in {input_path}")
    check = (
        "fix timestep_check all check/timestep/gran "
        f"{check_interval_steps} 0.1 0.1"
    )
    if check not in text:
        text = text.replace(marker, marker + "\n" + check, 1)
    thermo = "thermo_style custom step atoms ke"
    audited_thermo = thermo + " f_timestep_check[1] f_timestep_check[2]"
    if audited_thermo not in text:
        if thermo not in text:
            raise ValueError(f"Expected thermo style in {input_path}")
        text = text.replace(thermo, audited_thermo, 1)
    input_path.write_text(text, encoding="utf-8")


def enforce_noncohesive_hertz_contact(input_path: Path) -> None:
    """Remove attractive-force artefacts while retaining effective restitution 0.5."""
    text = input_path.read_text(encoding="utf-8")
    pair = "pair_style gran model hertz tangential history"
    if pair + " limitForce on" not in text:
        if pair not in text:
            raise ValueError(f"Expected Hertz pair style in {input_path}")
        text = text.replace(pair, pair + " limitForce on", 1)
    text, wall_count = re.subn(
        r"(?m)^(fix wall_.* primitive type 1 [xyz]plane [-+0-9.eE]+)(?! limitForce on)$",
        r"\1 limitForce on",
        text,
    )
    wall_total = text.count("wall/gran model hertz tangential history primitive")
    limited_walls = len(
        re.findall(
            r"(?m)^fix wall_.* wall/gran model hertz tangential history "
            r"primitive type 1 [xyz]plane [-+0-9.eE]+ limitForce on$",
            text,
        )
    )
    if wall_total not in {5, 6} or limited_walls != wall_total:
        raise ValueError(
            f"Expected five open-outlet or six closed-box limited Hertz walls in {input_path}"
        )
    restitution = re.compile(
        r"(?m)^fix restitution all property/global coefficientRestitution "
        r"peratomtypepair 2(?:\s+[-+0-9.eE]+){4}\s*$"
    )
    replacement = (
        "fix restitution all property/global coefficientRestitution peratomtypepair 2 "
        + " ".join([f"{LIMIT_FORCE_INPUT_RESTITUTION:g}"] * 4)
    )
    text, restitution_count = restitution.subn(replacement, text)
    if restitution_count != 1:
        raise ValueError(f"Expected one 2x2 restitution matrix in {input_path}")
    input_path.write_text(text, encoding="utf-8")


def place_freeze_after_all_force_fixes(input_path: Path) -> None:
    """Ensure frozen bed particles cannot receive forces from later-defined fixes."""
    text = input_path.read_text(encoding="utf-8")
    freeze = "fix freeze_bed bed freeze"
    if text.count(freeze) != 1:
        raise ValueError(f"Expected exactly one freeze_bed fix in {input_path}")
    text = text.replace(freeze + "\n", "", 1)
    run_match = re.search(r"(?m)^run\s+\d+\s*$", text)
    if run_match is None:
        raise ValueError(f"Expected one run command in {input_path}")
    text = text[: run_match.start()] + freeze + "\n" + text[run_match.start() :]
    input_path.write_text(text, encoding="utf-8")


def enforce_open_boundary_loss_accounting(input_path: Path) -> None:
    """Declare one removal policy for a nonreflecting downstream boundary.

    LIGGGHTS must allow intentional deletion at the nonperiodic x-high box
    face. The monitor and postprocessor then reconcile every deletion against
    the insertion history and saved in-domain type-2 counts.
    """
    text = input_path.read_text(encoding="utf-8")
    text = re.sub(r"(?m)^thermo_modify\s+lost\s+\w+\s+norm\s+no\s*\n?", "", text)
    command = "thermo_modify lost ignore norm no"
    match = re.search(r"(?m)^thermo_style\s+custom\s+step\s+atoms\s+ke.*$", text)
    if match is None:
        raise ValueError(f"Expected thermo style in {input_path}")
    marker = match.group(0)
    text = text.replace(marker, marker + "\n" + command, 1)
    input_path.write_text(text, encoding="utf-8")


def enforce_neighbor_rebuild_check(input_path: Path) -> None:
    """Check neighbor displacement every step in formal transport cases."""
    text = input_path.read_text(encoding="utf-8")
    pattern = re.compile(r"(?m)^neigh_modify\s+delay\s+\d+[^\n]*$")
    replacement = "neigh_modify delay 0 every 1 check yes"
    if pattern.search(text):
        text, count = pattern.subn(replacement, text, count=1)
        if count != 1:
            raise ValueError(f"Could not normalize neighbor settings in {input_path}")
    else:
        pair_match = re.search(r"(?m)^pair_style\s+gran.*$", text)
        if pair_match is None:
            raise ValueError(f"Expected granular pair style in {input_path}")
        text = text[: pair_match.end()] + "\n" + replacement + text[pair_match.end() :]
    input_path.write_text(text, encoding="utf-8")


def add_frozen_bed_pair_exclusion(input_path: Path) -> None:
    """Exclude dynamically irrelevant bed-bed pairs in a frozen-bed run.

    ``fix freeze`` prevents every type-1 particle from translating or rotating,
    so type-1/type-1 contact forces cannot affect the state. Excluding only
    those pairs preserves fine-bed and fine-fine contacts. This optimization is
    permitted only with the tracked A/B equivalence audit.
    """
    text = input_path.read_text(encoding="utf-8")
    exclusion = "neigh_modify exclude group bed bed"
    if exclusion in text:
        return
    marker = "group bed type 1"
    if marker not in text or "fix freeze_bed bed freeze" not in text:
        raise ValueError(f"Expected frozen type-1 bed definition in {input_path}")
    note = (
        "# Bed-bed forces are dynamically irrelevant because type 1 is frozen.\n"
        "# Fine-bed and fine-fine contact pairs remain active.\n"
        f"{exclusion}"
    )
    text = text.replace(marker, marker + "\n" + note, 1)
    input_path.write_text(text, encoding="utf-8")


def materialize_transport_cases(
    project: Path,
    specs: list[RunSpec],
    bed_map: dict[int, Path],
    base_config_path: Path,
    overwrite: bool,
) -> pd.DataFrame:
    """Write YAML/input/run files and return a run-level manifest."""
    root = project / "cases/clogging_scan/paper1_rescue_revision"
    rows: list[dict[str, Any]] = []
    for spec in specs:
        case_name = (
            f"paper1_rescue_open_df{label(spec.df_over_dp)}_ug{label(spec.gas_velocity)}"
            f"_b{spec.bed_seed}_r{spec.release_seed}_t{label(spec.observation_time)}"
        )
        case_dir = root / case_name
        restart = bed_map.get(spec.bed_seed)
        status = "waiting_for_bed"
        bed_data_path = ""
        bed_data_digest = ""
        if restart is not None and restart.exists():
            status = "materialized"
            bed_data_path = str(restart.resolve())
            bed_data_digest = sha256(restart)
            case_dir.mkdir(parents=True, exist_ok=True)
            config_path = case_dir / "debris.yaml"
            if overwrite or not config_path.exists():
                write_yaml(config_path, transport_config(spec, restart.resolve(), case_name))
            subprocess.run(
                [
                    "python3",
                    str(project / "scripts/generate_debris_injection_case.py"),
                    "--base-config",
                    str(base_config_path),
                    "--debris-config",
                    str(config_path),
                    "--out",
                    str(case_dir),
                ],
                check=True,
            )
            patch_open_outlet_input(case_dir / "in.debris_injection")
            confine_occupied_bed_height(
                case_dir / "in.debris_injection",
                packed_bed_surface_top(restart) + BED_TOP_CLEARANCE_M,
            )
            enforce_noncohesive_hertz_contact(case_dir / "in.debris_injection")
            place_freeze_after_all_force_fixes(case_dir / "in.debris_injection")
            add_timestep_stability_check(case_dir / "in.debris_injection")
            enforce_open_boundary_loss_accounting(case_dir / "in.debris_injection")
            enforce_neighbor_rebuild_check(case_dir / "in.debris_injection")
            add_frozen_bed_pair_exclusion(case_dir / "in.debris_injection")
        rows.append(
            {
                "run_id": case_name,
                "status": status,
                "df_over_dp": spec.df_over_dp,
                "gas_velocity_m_s": spec.gas_velocity,
                "bed_seed": spec.bed_seed,
                "release_seed": spec.release_seed,
                "observation_time_s": spec.observation_time,
                "groups": ";".join(spec.groups),
                "covered_manifest_cases": ";".join(spec.covered_case_ids),
                "case_dir": str(case_dir.relative_to(project)),
                "bed_data_path": bed_data_path,
                "bed_data_sha256": bed_data_digest,
            }
        )
    return pd.DataFrame(rows)


def write_transport_queue(project: Path, runs: pd.DataFrame) -> Path:
    """Write a bounded-concurrency launcher for materialized transport cases."""
    root = project / "cases/clogging_scan/paper1_rescue_revision"
    root.mkdir(parents=True, exist_ok=True)
    path = root / "run_transport_queue.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "ROOT=$(cd \"$(dirname \"$0\")/../../..\" && pwd)",
        "BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}",
        "NP=${LIGGGHTS_MPI_NP:-3}",
        "MAX_JOBS=${MAX_JOBS:-12}",
        "RESERVE_CPUS=${RESERVE_CPUS:-4}",
        "CAPACITY_POLL_SECONDS=${CAPACITY_POLL_SECONDS:-60}",
        "LAUNCH_SPACING_SECONDS=${LAUNCH_SPACING_SECONDS:-65}",
        "SKIP_RUN_ID=${SKIP_RUN_ID:-}",
        "FORCE_RERUN=${FORCE_RERUN:-0}",
        "ANALYSIS=$ROOT/cases/clogging_scan/paper1_rescue_revision/analysis_scripts",
        "exec 8>\"$ROOT/cases/clogging_scan/paper1_rescue_revision/.transport_queue.lock\"",
        "if ! flock -n 8; then echo 'transport_queue_lock_busy' >&2; exit 75; fi",
        "[[ -s \"$ANALYSIS/select_transport_checkpoint.py\" ]] || { echo 'Missing checkpoint selector' >&2; exit 2; }",
        "[[ -s \"$ANALYSIS/materialize_transport_checkpoint_continuation.py\" ]] || { echo 'Missing checkpoint continuation helper' >&2; exit 2; }",
        "[[ -s \"$ANALYSIS/quarantine_transport_outputs_after_checkpoint.py\" ]] || { echo 'Missing checkpoint quarantine helper' >&2; exit 2; }",
        "",
        "additional_capacity_now() {",
        "  local active_jobs=$1",
        "  python3 - \"$MAX_JOBS\" \"$NP\" \"$RESERVE_CPUS\" \"$active_jobs\" <<'PY'",
        "import math",
        "import os",
        "import sys",
        "max_jobs, mpi_np, reserve_cpus, active_jobs = map(int, sys.argv[1:])",
        "if max_jobs < 1 or mpi_np < 1 or reserve_cpus < 0 or active_jobs < 0:",
        "    raise SystemExit('invalid dynamic queue capacity arguments')",
        "cpu_count = os.cpu_count() or 1",
        "load_one = os.getloadavg()[0]",
        "free_by_load = max(0, math.floor(cpu_count - reserve_cpus - load_one) // mpi_np)",
        "free_by_queue_cap = max(0, max_jobs - active_jobs)",
        "print(min(free_by_load, free_by_queue_cap))",
        "PY",
        "}",
        "",
        "wait_for_launch_capacity() {",
        "  while true; do",
        "    local active_jobs",
        "    active_jobs=$(jobs -rp | wc -l)",
        "    if (( active_jobs >= MAX_JOBS )); then",
        "      wait -n || true",
        "      continue",
        "    fi",
        "    if (( $(additional_capacity_now \"$active_jobs\") >= 1 )); then",
        "      return 0",
        "    fi",
        "    sleep \"$CAPACITY_POLL_SECONDS\"",
        "  done",
        "}",
        "",
        "case_already_passed() {",
        "  local rel=$1",
        "  local run_id=$2",
        "  local case_dir=\"$ROOT/$rel\"",
        "  local marker=\"$ROOT/$rel/queue_case_passed.marker\"",
        "  local gate=\"$ROOT/$rel/formal_case_gate.json\"",
        "  [[ \"$FORCE_RERUN\" != \"1\" && -s \"$marker\" && -s \"$gate\" ]] || return 1",
        "  python3 - \"$gate\" \"$case_dir\" \"$run_id\" <<'PY'",
        "import json",
        "import sys",
        "from pathlib import Path",
        "data = json.load(open(sys.argv[1], encoding='utf-8'))",
        "case_dir = Path(sys.argv[2])",
        "run_id = sys.argv[3]",
        "target = int(data.get('target_step', -1))",
        "dump = case_dir / f'{run_id}_all_{target}.dump'",
        "restart = case_dir / f'{run_id}.restart'",
        "ok = (",
        "    data.get('passed') is True",
        "    and data.get('verdict') == 'passed_audit_only'",
        "    and target >= 0",
        "    and dump.is_file() and dump.stat().st_size > 0",
        "    and restart.is_file() and restart.stat().st_size > 0",
        ")",
        "raise SystemExit(0 if ok else 1)",
        "PY",
        "}",
        "",
        "run_case() {",
        "  local run_id=$1",
        "  local rel=$2",
        "  if [[ -n \"$SKIP_RUN_ID\" && \"$run_id\" == \"$SKIP_RUN_ID\" ]]; then return 0; fi",
        "  if case_already_passed \"$rel\" \"$run_id\"; then echo \"resume_skip=$run_id\"; return 0; fi",
        "  rm -f \"$ROOT/$rel/queue_case_passed.marker\"",
        "  (",
        "    exec 9>\"$ROOT/$rel/.transport_case.lock\"",
        "    if ! flock -n 9; then echo \"transport_case_lock_busy=$run_id\" >&2; exit 75; fi",
        "    cd \"$ROOT/$rel\"",
        "    local solver_input=in.debris_injection",
        "    if [[ \"$FORCE_RERUN\" != \"1\" ]] && python3 \"$ANALYSIS/select_transport_checkpoint.py\" \\",
        "      --case-dir \"$PWD\" --run-id \"$run_id\" \\",
        "      --out-input \"$PWD/in.checkpoint_continuation\" \\",
        "      --out-audit \"$PWD/checkpoint_selection_audit.json\"; then",
        "      solver_input=in.checkpoint_continuation",
        "      python3 \"$ANALYSIS/quarantine_transport_outputs_after_checkpoint.py\" \\",
        "        --case-dir \"$PWD\" --run-id \"$run_id\" \\",
        "        --selection-audit \"$PWD/checkpoint_selection_audit.json\" \\",
        "        --out \"$PWD/checkpoint_output_quarantine_audit.json\"",
        "      echo \"checkpoint_resume=$run_id input=$solver_input\"",
        "      checkpoint_step=$(python3 -c 'import json; print(json.load(open(\"checkpoint_selection_audit.json\"))[\"checkpoint_step\"])')",
        "      printf '\\nCHECKPOINT_CONTINUATION_START step=%s\\n' \"$checkpoint_step\" >> run_stdout.log",
        "    else",
        "      selector_status=$?",
        "      if [[ \"$selector_status\" -eq 2 ]]; then",
        "        echo \"checkpoint_rejected_incomplete_insertion=$run_id\" >&2",
        "        exit 2",
        "      fi",
        "      echo \"fresh_start=$run_id input=$solver_input\"",
        "    fi",
        "    if [[ \"$solver_input\" == in.checkpoint_continuation ]]; then",
        "      mpirun -np \"$NP\" \"$BIN\" -in \"$solver_input\" >> run_stdout.log 2>> run_stderr.log &",
        "    else",
        "      mpirun -np \"$NP\" \"$BIN\" -in \"$solver_input\" > run_stdout.log 2> run_stderr.log &",
        "    fi",
        "    local solver_pid=$!",
        "    echo \"$solver_pid\" > formal_case.pid",
        "    python3 \"$ANALYSIS/monitor_corrected_recovery_gate.py\" \\",
        "      --case-dir \"$PWD\" --run-id \"$run_id\" --queue /bin/true \\",
        "      --pid-file \"$PWD/formal_case.pid\" --out \"$PWD/formal_case_gate.json\" \\",
        "      --expected-bed 10000 --expected-fine 3000 --poll-seconds 60 \\",
        "      --max-jobs 1 --mpi-np 1 --require-frozen-bed --audit-only",
        "    wait \"$solver_pid\"",
        "  )",
        "  echo passed > \"$ROOT/$rel/queue_case_passed.marker\"",
        "}",
        "",
    ]
    # Complete matched model controls first, followed by the finite-window,
    # release-realization and independent-packing cases that directly address
    # stochasticity before filling the broader response surface.
    scientific_priority = [
        "paper1_rescue_open_df0p025_ug1_b401_r401_t0p04",
        "paper1_rescue_open_df0p0225_ug2_b401_r401_t0p12",
        "paper1_rescue_open_df0p0175_ug3_b401_r401_t0p04",
        "paper1_rescue_open_df0p0225_ug2_b401_r501_t0p12",
        "paper1_rescue_open_df0p0225_ug2_b401_r601_t0p12",
        "paper1_rescue_open_df0p0225_ug2_b401_r701_t0p04",
        "paper1_rescue_open_df0p0225_ug2_b401_r801_t0p04",
        "paper1_rescue_open_df0p0225_ug2_b501_r401_t0p04",
        "paper1_rescue_open_df0p0225_ug2_b601_r401_t0p04",
        "paper1_rescue_open_df0p02_ug2_b501_r401_t0p04",
        "paper1_rescue_open_df0p02_ug2_b601_r401_t0p04",
        "paper1_rescue_open_df0p025_ug2_b501_r401_t0p04",
        "paper1_rescue_open_df0p025_ug2_b601_r401_t0p04",
    ]
    priority = {run_id: rank for rank, run_id in enumerate(scientific_priority)}
    ordered = runs.loc[runs["status"] == "materialized"].copy()
    ordered["_scientific_priority"] = (
        ordered["run_id"].map(priority).fillna(len(priority)).astype(int)
    )
    ordered = ordered.sort_values(
        [
            "_scientific_priority",
            "observation_time_s",
            "df_over_dp",
            "gas_velocity_m_s",
        ],
        ascending=[True, False, True, True],
        kind="stable",
    )
    for _, record in ordered.iterrows():
        run_id = str(record["run_id"])
        case_dir = str(record["case_dir"])
        lines.extend(
            [
                "wait_for_launch_capacity",
                f'run_case "{run_id}" "{case_dir}" &',
                'sleep "$LAUNCH_SPACING_SECONDS"',
            ]
        )
    lines.extend(["wait || true", "queue_status=0"])
    for _, record in ordered.iterrows():
        run_id = str(record["run_id"])
        case_dir = str(record["case_dir"])
        lines.extend(
            [
                f'if [[ "$SKIP_RUN_ID" != "{run_id}" && ! -f "$ROOT/{case_dir}/queue_case_passed.marker" ]]; then',
                f'  echo "Missing monitored pass marker: {run_id}" >&2',
                "  queue_status=1",
                "fi",
            ]
        )
    lines.extend(
        [
            "if (( queue_status != 0 )); then",
            "  echo 'At least one monitored rescue transport run failed.' >&2",
            "  exit 1",
            "fi",
            "echo 'All materialized rescue transport runs completed.'",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(0o755)
    return path


def main() -> int:
    """Materialize bed and transport cases from the rescue manifest."""
    args = parse_args()
    project = Path(args.project_root).resolve()
    manifest = pd.read_csv(Path(args.manifest).resolve())
    groups = {item.strip() for item in args.groups.split(",") if item.strip()}
    if args.prepare_beds:
        prepare_bed_cases(project, args.overwrite)
    if bool(args.accepted_bed_root) != bool(args.bed_equilibrium_audit):
        raise ValueError(
            "--accepted-bed-root and --bed-equilibrium-audit must be supplied together"
        )
    bed_map = (
        accepted_bed_map(
            Path(args.accepted_bed_root).resolve(),
            Path(args.bed_equilibrium_audit).resolve(),
        )
        if args.accepted_bed_root
        else existing_bed_map(project)
    )
    specs = deduplicate_runs(planned_transport_rows(manifest, groups))
    root = project / "cases/clogging_scan/paper1_rescue_revision"
    root.mkdir(parents=True, exist_ok=True)
    base_config = load_yaml(project / "configs/base_li4sio4_1mm_10k_axial_cuboid.yaml")
    base_config["dt"] = TRANSPORT_DT_S
    base_config.setdefault("notes", {})["rescue_transport_timestep"] = (
        "5e-10 s, selected from the minimum fine-particle Rayleigh-time audit"
    )
    base_config_path = root / "base_transport_hard90g_dt5e-10.yaml"
    write_yaml(base_config_path, base_config)
    runs = materialize_transport_cases(project, specs, bed_map, base_config_path, args.overwrite)
    manifest_path = root / "rescue_unique_run_manifest.csv"
    runs.to_csv(manifest_path, index=False)
    queue_path = write_transport_queue(project, runs)
    print(f"Unique runs: {len(runs)}")
    print(runs["status"].value_counts().to_string())
    print(f"Wrote {manifest_path}")
    print(f"Wrote {queue_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
