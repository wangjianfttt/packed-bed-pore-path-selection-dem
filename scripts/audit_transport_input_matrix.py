#!/usr/bin/env python3
"""Audit every formal open-outlet transport input against its YAML and manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import pandas as pd
import yaml


VARIABLE_RE = re.compile(r"^variable\s+(\w+)\s+equal\s+([^\s]+)\s*$", re.MULTILINE)
DRAG_RE = re.compile(
    r"^variable\s+debris_drag\s+atom\s+\(type==2\)\*([0-9.eE+-]+)\*\(([0-9.eE+-]+)-vx\)\s*$",
    re.MULTILINE,
)
RUN_RE = re.compile(r"^run\s+(\d+)\s*$", re.MULTILINE)
PERIODIC_RESTART_RE = re.compile(
    r"^restart\s+(\d+)\s+(\S+_checkpoint_a\.restart)\s+"
    r"(\S+_checkpoint_b\.restart)\s*$",
    re.MULTILINE,
)
DATA_BOUND_RE = re.compile(
    r"^\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([xyz])lo\s+\3hi\s*$",
    re.MULTILINE,
)
RESTITUTION_RE = re.compile(
    r"^fix restitution all property/global coefficientRestitution peratomtypepair 2"
    r"((?:\s+[-+0-9.eE]+){4})\s*$",
    re.MULTILINE,
)
INLET_REGION_RE = re.compile(
    r"^region\s+debris_inlet\s+block"
    r"((?:\s+[-+0-9.eE]+){6})\s+units\s+box\s*$",
    re.MULTILINE,
)
INSERT_FIX_RE = re.compile(
    r"^fix\s+insert_debris\s+all\s+insert/rate/region\s+.*?"
    r"insert_every\s+(\d+)\s+overlapcheck\s+(yes|no)\s+all_in\s+(yes|no)\s+"
    r"maxattempt\s+(\d+)\s+nparticles\s+(\d+)\s+"
    r"particlerate\s+([-+0-9.eE]+)\s+region\s+(\w+)\s*$",
    re.MULTILINE,
)
FINAL_ALL_DUMP_RE = re.compile(
    r"^write_dump\s+all\s+custom\s+\S+_all_(\d+)\.dump\s+", re.MULTILINE
)
FINAL_TYPE2_DUMP_RE = re.compile(
    r"^write_dump\s+all\s+custom\s+\S+_type2_(\d+)\.dump\s+", re.MULTILINE
)


def parse_args() -> argparse.Namespace:
    """Parse project, manifest, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one formal bed source."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_input(text: str) -> dict[str, float | int | bool | str]:
    """Extract force, geometry, time-step, and run settings from one input."""
    variables = {name: float(value) for name, value in VARIABLE_RE.findall(text)}
    drag = DRAG_RE.search(text)
    runs = [int(value) for value in RUN_RE.findall(text)]
    if drag is None or len(runs) != 1:
        raise ValueError("Expected one axial Stokes drag expression and one run command.")
    timestep_match = re.search(r"^timestep\s+([0-9.eE+-]+)\s*$", text, re.MULTILINE)
    if timestep_match is None:
        raise ValueError("Missing timestep.")
    read_data = re.search(r"^read_data\s+(.+?)\s*$", text, re.MULTILINE)
    if read_data is None:
        raise ValueError("Missing read_data path.")
    restitution = RESTITUTION_RE.search(text)
    thermo_match = re.search(r"(?m)^thermo\s+(\d+)\s*$", text)
    check_match = re.search(
        r"(?m)^fix timestep_check all check/timestep/gran\s+(\d+)\s+", text
    )
    thermo_interval = None if thermo_match is None else int(thermo_match.group(1))
    check_interval = None if check_match is None else int(check_match.group(1))
    freeze_position = text.find("fix freeze_bed bed freeze")
    last_force_fix_position = max(
        text.rfind("fix gravity "),
        text.rfind("fix wall_"),
        text.rfind("fix debris_drag "),
    )
    run_position = text.find("\nrun ")
    top_wall = re.search(
        r"(?m)^fix wall_z1 .* zplane ([-+0-9.eE]+) limitForce on\s*$",
        text,
    )
    inlet_region = INLET_REGION_RE.search(text)
    inlet_bounds = (
        []
        if inlet_region is None
        else [float(value) for value in inlet_region.group(1).split()]
    )
    insert_fix = INSERT_FIX_RE.search(text)
    neighbor_rebuild_lines = re.findall(
        r"(?m)^neigh_modify\s+delay\s+[^\n]+$", text
    )
    periodic_restart = PERIODIC_RESTART_RE.search(text)
    final_all_dump = FINAL_ALL_DUMP_RE.search(text)
    final_type2_dump = FINAL_TYPE2_DUMP_RE.search(text)
    final_dump_steps = {
        "all": -1 if final_all_dump is None else int(final_all_dump.group(1)),
        "type2": -1 if final_type2_dump is None else int(final_type2_dump.group(1)),
    }
    fixed_nonperiodic_boundaries = bool(
        re.search(r"(?m)^boundary\s+f\s+f\s+f\s*$", text)
    )
    required_confining_walls = {
        "x_low": bool(
            re.search(
                r"(?m)^fix wall_x0 .* xplane 0(?:\.0+)? limitForce on\s*$",
                text,
            )
        ),
        "y_low": bool(
            re.search(
                r"(?m)^fix wall_y0 .* yplane 0(?:\.0+)? limitForce on\s*$",
                text,
            )
        ),
        "y_high": bool(
            re.search(
                r"(?m)^fix wall_y1 .* yplane 0\.015(?:0+)? limitForce on\s*$",
                text,
            )
        ),
        "z_low": bool(
            re.search(
                r"(?m)^fix wall_z0 .* zplane 0(?:\.0+)? limitForce on\s*$",
                text,
            )
        ),
        "z_high": top_wall is not None,
    }
    open_x_high = not re.search(r"(?m)^fix wall_x1 ", text)
    return {
        "input_df_m": variables.get("df", float("nan")),
        "input_ug_m_s": variables.get("ug", float("nan")),
        "drag_coefficient_kg_s": float(drag.group(1)),
        "drag_expression_ug_m_s": float(drag.group(2)),
        "dt_s": float(timestep_match.group(1)),
        "run_steps": runs[0],
        "physical_outlet_present": "variable physical_bed_outlet equal 0.045" in text,
        "open_downstream_boundary_present": bool(
            "# No wall_x1: particles leave through the nonperiodic x-high boundary." in text
            and open_x_high
        ),
        "fixed_nonperiodic_boundaries": fixed_nonperiodic_boundaries,
        "required_confining_walls": required_confining_walls,
        "removal_direction_uniquely_xhigh": bool(
            fixed_nonperiodic_boundaries
            and all(required_confining_walls.values())
            and open_x_high
        ),
        "physical_bed_top_m": float("nan") if top_wall is None else float(top_wall.group(1)),
        "injection_region_bounds_m": inlet_bounds,
        "insertion_interval_steps": (
            -1 if insert_fix is None else int(insert_fix.group(1))
        ),
        "insertion_overlapcheck": (
            "" if insert_fix is None else insert_fix.group(2)
        ),
        "insertion_all_in": "" if insert_fix is None else insert_fix.group(3),
        "insertion_maxattempt": -1 if insert_fix is None else int(insert_fix.group(4)),
        "input_debris_total_number": (
            -1 if insert_fix is None else int(insert_fix.group(5))
        ),
        "input_debris_injection_rate_s_1": (
            float("nan") if insert_fix is None else float(insert_fix.group(6))
        ),
        "insertion_region_name": "" if insert_fix is None else insert_fix.group(7),
        "nonattractive_hertz_pair_present": (
            "pair_style gran model hertz tangential history limitForce on" in text
        ),
        "all_five_remaining_walls_limit_force": len(
            re.findall(r"(?m)^fix wall_.* x?y?z?plane .* limitForce on\s*$", text)
        ) == 5,
        "input_restitution_values": (
            [] if restitution is None else [float(value) for value in restitution.group(1).split()]
        ),
        "frozen_bed_present": "fix freeze_bed bed freeze" in text,
        "freeze_after_all_force_fixes": (
            last_force_fix_position >= 0
            and freeze_position > last_force_fix_position
            and run_position > freeze_position
        ),
        "bed_bed_exclusion_present": "neigh_modify exclude group bed bed" in text,
        "neighbor_rebuild_check_present": neighbor_rebuild_lines
        == ["neigh_modify delay 0 every 1 check yes"],
        "runtime_timestep_check_present": "fix timestep_check all check/timestep/gran" in text,
        "thermo_interval_steps": thermo_interval,
        "timestep_check_interval_steps": check_interval,
        "thermo_timestep_check_compatible": bool(
            thermo_interval is not None
            and check_interval is not None
            and thermo_interval % check_interval == 0
        ),
        "runtime_timestep_values_logged": (
            "f_timestep_check[1]" in text and "f_timestep_check[2]" in text
        ),
        "open_boundary_removal_accounting_present": bool(
            text.count("thermo_modify lost ignore norm no") == 1
            and "thermo_modify lost error norm no" not in text
        ),
        "final_state_dump_present": bool(
            final_all_dump is not None and final_type2_dump is not None
        ),
        "final_all_dump_step": final_dump_steps["all"],
        "final_type2_dump_step": final_dump_steps["type2"],
        "final_dump_steps_match_run": bool(
            final_dump_steps["all"] == runs[0]
            and final_dump_steps["type2"] == runs[0]
        ),
        "periodic_restart_interval_steps": (
            -1 if periodic_restart is None else int(periodic_restart.group(1))
        ),
        "periodic_restart_file_a": (
            "" if periodic_restart is None else periodic_restart.group(2)
        ),
        "periodic_restart_file_b": (
            "" if periodic_restart is None else periodic_restart.group(3)
        ),
        "read_data_path": read_data.group(1),
    }


def buffered_box_bounds_pass(data_text: str, margin_min_m: float = 5.0e-4) -> bool:
    """Return whether all nonperiodic box faces lie outside the physical walls."""
    bounds = {
        axis: (float(lo), float(hi)) for lo, hi, axis in DATA_BOUND_RE.findall(data_text)
    }
    physical = {"x": (0.0, 0.05), "y": (0.0, 0.015), "z": (0.0, 0.028)}
    return bounds.keys() == physical.keys() and all(
        bounds[axis][0] <= lo - margin_min_m
        and bounds[axis][1] >= hi + margin_min_m
        for axis, (lo, hi) in physical.items()
    )


def packed_bed_surface_top(data_text: str) -> float:
    """Return the highest sphere surface in a granular data-file string."""
    lines = data_text.splitlines()
    try:
        atom_start = lines.index("Atoms") + 1
    except ValueError as error:
        raise ValueError("Missing Atoms section") from error
    surfaces: list[float] = []
    for line in lines[atom_start:]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped[0].isalpha():
            break
        values = stripped.split()
        if len(values) < 7:
            raise ValueError(f"Malformed granular atom row: {line}")
        surfaces.append(float(values[6]) + 0.5 * float(values[2]))
    if not surfaces:
        raise ValueError("No granular atoms found")
    return max(surfaces)


def periodic_restart_matches(
    parsed: dict[str, float | int | bool | str], config: dict[str, object]
) -> bool:
    """Return whether a parsed two-file checkpoint matches its YAML contract."""

    try:
        interval = int(config["restart_interval"])
        prefix = str(config["restart_prefix"])
    except (KeyError, TypeError, ValueError):
        return False
    return bool(
        interval > 0
        and int(parsed["periodic_restart_interval_steps"]) == interval
        and parsed["periodic_restart_file_a"] == f"{prefix}_checkpoint_a.restart"
        and parsed["periodic_restart_file_b"] == f"{prefix}_checkpoint_b.restart"
    )


def audit_case(project: Path, record: dict[str, object], mu_g_pa_s: float = 1.96e-5) -> dict[str, object]:
    """Compare one generated input with its YAML and run-manifest record."""
    case_dir = project / str(record["case_dir"])
    config = yaml.safe_load((case_dir / "debris.yaml").read_text(encoding="utf-8"))
    parsed = parse_input((case_dir / "in.debris_injection").read_text(encoding="utf-8"))
    data_path = Path(str(parsed["read_data_path"]))
    if not data_path.is_absolute():
        data_path = case_dir / data_path
    data_text = data_path.read_text(encoding="utf-8") if data_path.is_file() else ""
    expected_data_path = Path(str(record.get("bed_data_path", "")))
    expected_data_digest = str(record.get("bed_data_sha256", ""))
    bed_source_provenance_passed = bool(
        data_path.is_file()
        and expected_data_path.is_absolute()
        and data_path.resolve() == expected_data_path.resolve()
        and len(expected_data_digest) == 64
        and sha256(data_path) == expected_data_digest
        and data_path.name.endswith("_reequilibrated_stage2_90gpa.data")
    )
    buffered_bounds = bool(data_text) and buffered_box_bounds_pass(data_text)
    bed_surface_top = packed_bed_surface_top(data_text) if data_text else float("nan")
    bed_top_clearance = float(parsed["physical_bed_top_m"]) - bed_surface_top
    confined_bed_top_valid = bool(0.0 < bed_top_clearance <= 2.0e-6)
    expected_df = float(record["df_over_dp"]) * 1.0e-3
    expected_ug = float(record["gas_velocity_m_s"])
    expected_coefficient = 3.0 * math.pi * mu_g_pa_s * expected_df
    fine_radius = 0.5 * expected_df
    inlet_bounds = list(parsed["injection_region_bounds_m"])
    injection_region_inside_physical_cross_section = bool(
        len(inlet_bounds) == 6
        and inlet_bounds[0] >= fine_radius
        and inlet_bounds[1] <= 0.045 - fine_radius
        and inlet_bounds[2] >= fine_radius
        and inlet_bounds[3] <= 0.015 - fine_radius
        and inlet_bounds[4] >= fine_radius
        and inlet_bounds[5] <= float(parsed["physical_bed_top_m"]) - fine_radius
    )
    injection_minimum_wall_clearance_m = (
        min(
            inlet_bounds[0] - fine_radius,
            0.045 - fine_radius - inlet_bounds[1],
            inlet_bounds[2] - fine_radius,
            0.015 - fine_radius - inlet_bounds[3],
            inlet_bounds[4] - fine_radius,
            float(parsed["physical_bed_top_m"]) - fine_radius - inlet_bounds[5],
        )
        if len(inlet_bounds) == 6
        else float("nan")
    )
    expected_steps = int(round(float(config["simulation_time"]) / float(parsed["dt_s"])))
    expected_dt_s = float(record.get("dt_s", 5.0e-10))
    expected_total_number = int(config["debris_total_number"])
    expected_injection_rate = float(config["debris_injection_rate"])
    expected_restart_interval = int(config["restart_interval"])
    expected_restart_prefix = str(config["restart_prefix"])
    periodic_restart_valid = periodic_restart_matches(parsed, config)
    insertion_controls_valid = bool(
        parsed["insertion_overlapcheck"] == "yes"
        and parsed["insertion_all_in"] == "yes"
        and int(parsed["insertion_maxattempt"]) >= 1
        and parsed["insertion_region_name"] == "debris_inlet"
    )
    numeric_pass = bool(
        math.isclose(float(parsed["input_df_m"]), expected_df, rel_tol=1.0e-12, abs_tol=0.0)
        and math.isclose(float(parsed["input_ug_m_s"]), expected_ug, rel_tol=1.0e-12, abs_tol=0.0)
        and math.isclose(float(parsed["drag_expression_ug_m_s"]), expected_ug, rel_tol=1.0e-12, abs_tol=0.0)
        and math.isclose(float(parsed["drag_coefficient_kg_s"]), expected_coefficient, rel_tol=1.0e-10, abs_tol=0.0)
        and int(parsed["run_steps"]) == expected_steps
        and int(parsed["input_debris_total_number"]) == expected_total_number
        and math.isclose(
            float(parsed["input_debris_injection_rate_s_1"]),
            expected_injection_rate,
            rel_tol=1.0e-12,
            abs_tol=0.0,
        )
        and math.isclose(
            float(parsed["dt_s"]), expected_dt_s, rel_tol=0.0, abs_tol=1.0e-20
        )
        and len(parsed["input_restitution_values"]) == 4
        and all(
            math.isclose(float(value), 0.43624, rel_tol=0.0, abs_tol=1.0e-12)
            for value in parsed["input_restitution_values"]
        )
    )
    structural_pass = all(
        bool(parsed[key])
        for key in (
            "physical_outlet_present",
            "open_downstream_boundary_present",
            "fixed_nonperiodic_boundaries",
            "removal_direction_uniquely_xhigh",
            "frozen_bed_present",
            "freeze_after_all_force_fixes",
            "bed_bed_exclusion_present",
            "neighbor_rebuild_check_present",
            "runtime_timestep_check_present",
            "runtime_timestep_values_logged",
            "thermo_timestep_check_compatible",
            "open_boundary_removal_accounting_present",
            "final_state_dump_present",
            "final_dump_steps_match_run",
            "nonattractive_hertz_pair_present",
            "all_five_remaining_walls_limit_force",
        )
    ) and buffered_bounds and confined_bed_top_valid and injection_region_inside_physical_cross_section and insertion_controls_valid and periodic_restart_valid and bed_source_provenance_passed
    return {
        **record,
        **parsed,
        "expected_df_m": expected_df,
        "expected_ug_m_s": expected_ug,
        "expected_drag_coefficient_kg_s": expected_coefficient,
        "expected_run_steps": expected_steps,
        "expected_dt_s": expected_dt_s,
        "expected_debris_total_number": expected_total_number,
        "expected_debris_injection_rate_s_1": expected_injection_rate,
        "expected_periodic_restart_interval_steps": expected_restart_interval,
        "expected_periodic_restart_prefix": expected_restart_prefix,
        "periodic_restart_valid": periodic_restart_valid,
        "computational_box_margin_present": buffered_bounds,
        "bed_source_provenance_passed": bed_source_provenance_passed,
        "observed_bed_data_sha256": sha256(data_path) if data_path.is_file() else "",
        "packed_bed_surface_top_m": bed_surface_top,
        "bed_top_clearance_m": bed_top_clearance,
        "confined_bed_top_valid": confined_bed_top_valid,
        "injection_region_inside_physical_cross_section": (
            injection_region_inside_physical_cross_section
        ),
        "injection_minimum_wall_clearance_m": injection_minimum_wall_clearance_m,
        "insertion_controls_valid": insertion_controls_valid,
        "numeric_mapping_passed": numeric_pass,
        "structural_controls_passed": structural_pass,
        "case_input_audit_passed": numeric_pass and structural_pass,
    }


def main() -> int:
    """Audit all materialized cases and write CSV/JSON evidence."""
    args = parse_args()
    project = Path(args.project_root).resolve()
    manifest = pd.read_csv(Path(args.manifest).resolve())
    selected = manifest[manifest["status"] == "materialized"]
    rows = [audit_case(project, record) for record in selected.to_dict(orient="records")]
    frame = pd.DataFrame(rows)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    summary = {
        "materialized_cases": len(frame),
        "passed_cases": int(frame["case_input_audit_passed"].sum()) if len(frame) else 0,
        "all_passed": bool(len(frame) and frame["case_input_audit_passed"].all()),
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
