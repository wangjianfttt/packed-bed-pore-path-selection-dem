#!/usr/bin/env python3
"""Materialize a physically bounded geometric-clogging branch for Paper 1."""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
from pathlib import Path

import pandas as pd

from materialize_rescue_liggghts_cases import (
    add_timestep_stability_check,
    add_frozen_bed_pair_exclusion,
    enforce_open_boundary_loss_accounting,
    confine_occupied_bed_height,
    enforce_noncohesive_hertz_contact,
    enforce_neighbor_rebuild_check,
    load_yaml,
    patch_open_outlet_input,
    packed_bed_surface_top,
    place_freeze_after_all_force_fixes,
    write_yaml,
)


GAS_VELOCITY_M_S = 0.5
DT_BY_SIZE_RATIO = {0.10: 4.0e-9, 0.20: 8.0e-9}
OUTPUT_INTERVAL_S = 1.0e-3
RESTART_INTERVAL_S = 1.0e-2
INSERTION_INTERVAL_S = 2.0e-5
TIMESTEP_CHECK_INTERVAL_S = 2.0e-4
UPSTREAM_BOX_MIN_M = -0.006
UPSTREAM_WALL_M = -0.006
UPSTREAM_INJECTION_MIN_M = -0.0055
UPSTREAM_INJECTION_MAX_M = -0.0015


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--bed-data", required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest used to bind every case to its bed source."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def branch_specs() -> list[dict[str, float | int]]:
    """Return the compact size-loading branch selected from throat geometry."""
    return [
        {"df_over_dp": 0.10, "debris_total_number": 3000, "simulation_time": 0.06},
        {"df_over_dp": 0.10, "debris_total_number": 30000, "simulation_time": 0.10},
        {"df_over_dp": 0.20, "debris_total_number": 3000, "simulation_time": 0.06},
        {"df_over_dp": 0.20, "debris_total_number": 10000, "simulation_time": 0.08},
        {"df_over_dp": 0.20, "debris_total_number": 30000, "simulation_time": 0.10},
    ]


def steps_for_interval(interval_s: float, dt_s: float) -> int:
    """Return an integer step interval that preserves a physical duration."""
    steps = int(round(interval_s / dt_s))
    if steps <= 0 or abs(steps * dt_s - interval_s) > 1.0e-15:
        raise ValueError(f"Interval {interval_s:g} s is not divisible by dt={dt_s:g} s")
    return steps


def configure_upstream_plenum(input_path: Path) -> None:
    """Add an upstream feed plenum with a bed-only support at the bed inlet."""
    text = input_path.read_text(encoding="utf-8")
    read_data = next(
        (line for line in text.splitlines() if line.startswith("read_data ")),
        None,
    )
    if read_data is None:
        raise ValueError("Cannot add upstream plenum without a read_data command")
    text = text.replace(
        read_data,
        read_data
        + f"\nchange_box all x final {UPSTREAM_BOX_MIN_M:g} 0.05 units box",
        1,
    )
    wall_pattern = re.compile(
        r"(?m)^fix wall_x0 all wall/gran model hertz tangential history primitive "
        r"type 1 xplane 0\.0(?P<limit> limitForce on)?$"
    )
    match = wall_pattern.search(text)
    if match is None or len(wall_pattern.findall(text)) != 1:
        raise ValueError("Expected exactly one all-particle wall at x=0")
    limit_force = match.group("limit") or ""
    replacement_walls = (
        "# Upstream plenum wall contains injected fine particles.\n"
        f"fix wall_xlow all wall/gran model hertz tangential history primitive "
        f"type 1 xplane {UPSTREAM_WALL_M:g}{limit_force}\n"
        "# The bed-only support retains type-1 particles while type-2 particles enter.\n"
        "fix wall_x0 bed wall/gran model hertz tangential history primitive "
        f"type 1 xplane 0.0{limit_force}"
    )
    input_path.write_text(
        wall_pattern.sub(replacement_walls, text, count=1), encoding="utf-8"
    )


def build_config(
    spec: dict[str, float | int],
    bed_data: Path,
    run_id: str,
    dt_s: float | None = None,
) -> dict[str, object]:
    """Build one controlled size-loading configuration."""
    total = int(spec["debris_total_number"])
    ratio = float(spec["df_over_dp"])
    selected_dt = DT_BY_SIZE_RATIO[ratio] if dt_s is None else float(dt_s)
    return {
        "df_over_dp": ratio,
        "debris_density": 2390.0,
        "debris_injection_rate": 500000.0,
        "debris_total_number": total,
        "injection_region": {
            "x_min": UPSTREAM_INJECTION_MIN_M,
            "x_max": UPSTREAM_INJECTION_MAX_M,
            "y_min": 0.001,
            "y_max": 0.014,
            "z_min": 0.001,
            "z_max": 0.0125,
        },
        "injection_velocity": {"vx": 0.02, "vy": 0.0, "vz": 0.0},
        "gas_velocity": GAS_VELOCITY_M_S,
        "drag_axis": "x",
        "drag_model": "stokes_addforce",
        "freeze_bed": True,
        "insertion_mode": "rate_region",
        "insertion_interval_steps": steps_for_interval(
            INSERTION_INTERVAL_S, selected_dt
        ),
        "simulation_time": float(spec["simulation_time"]) + 0.0005,
        "output_interval": steps_for_interval(OUTPUT_INTERVAL_S, selected_dt),
        "insertion_maxattempt": 100000,
        "restart_interval": steps_for_interval(RESTART_INTERVAL_S, selected_dt),
        "seed": 20261417 + total + int(round(float(spec["df_over_dp"]) * 10000)),
        "restart_file": str(bed_data),
        "physical_bed_outlet_m": 0.045,
        "outlet_buffer_length_m": 0.005,
        "open_downstream_boundary": True,
        "case_name": run_id,
        "restart_prefix": run_id,
        "dump_file_all": f"{run_id}_all_*.dump",
        "dump_file_debris": f"{run_id}_type2_*.dump",
        "log_file": f"{run_id}.log",
        "restart_out": f"{run_id}.restart",
        "notes": {
            "evidence_role": "geometric_clogging_branch",
            "physical_constraint": "No drag multiplier; one-way Stokes drag at Re_f <= 0.84.",
            "analysis_boundary": "Geometric occlusion/connectivity, not pressure-calibrated clogging.",
            "release_geometry": (
                "Fine particles are released in an upstream plenum and cross a "
                "type-1-only bed support; no particle is created inside the bed."
            ),
        },
    }


def main() -> int:
    """Generate branch inputs, manifest, and a bounded-concurrency queue."""
    args = parse_args()
    project = Path(args.project_root).resolve()
    root = project / "cases/clogging_scan/paper1_rescue_revision/geometric_clogging_branch"
    root.mkdir(parents=True, exist_ok=True)
    bed_data = Path(args.bed_data).resolve()
    if not bed_data.exists():
        raise FileNotFoundError(bed_data)
    bed_data_digest = file_sha256(bed_data)
    base_template = load_yaml(
        project / "configs/base_li4sio4_1mm_10k_axial_cuboid.yaml"
    )
    base_paths: dict[float, Path] = {}
    for ratio, dt_s in DT_BY_SIZE_RATIO.items():
        base = dict(base_template)
        base["dt"] = dt_s
        base["notes"] = dict(base_template.get("notes", {}))
        base["notes"]["geometric_clogging_branch_timestep"] = (
            f"{dt_s:g} s; approximately 9.06% of the minimum Rayleigh time "
            f"for df/dp={ratio:g}"
        )
        label = f"{ratio:g}".replace(".", "p")
        base_path = root / f"base_geometric_clogging_df{label}_hard90g.yaml"
        write_yaml(base_path, base)
        base_paths[ratio] = base_path

    rows = []
    for spec in branch_specs():
        ratio = f"{float(spec['df_over_dp']):g}".replace(".", "p")
        total = int(spec["debris_total_number"])
        dt_s = DT_BY_SIZE_RATIO[float(spec["df_over_dp"])]
        run_id = f"paper1_clogging_df{ratio}_ug0p5_n{total}"
        case_dir = root / run_id
        case_dir.mkdir(parents=True, exist_ok=True)
        config_path = case_dir / "debris.yaml"
        write_yaml(
            config_path,
            build_config(spec, bed_data.resolve(), run_id, dt_s=dt_s),
        )
        subprocess.run(
            [
                "python3",
                str(project / "scripts/generate_debris_injection_case.py"),
                "--base-config",
                str(base_paths[float(spec["df_over_dp"])]),
                "--debris-config",
                str(config_path),
                "--out",
                str(case_dir),
            ],
            check=True,
        )
        input_path = case_dir / "in.debris_injection"
        patch_open_outlet_input(input_path)
        configure_upstream_plenum(input_path)
        confine_occupied_bed_height(
            input_path,
            packed_bed_surface_top(bed_data) + 1.0e-6,
        )
        enforce_noncohesive_hertz_contact(input_path)
        place_freeze_after_all_force_fixes(input_path)
        add_timestep_stability_check(
            input_path,
            expected_dt_s=dt_s,
            check_interval_steps=steps_for_interval(
                TIMESTEP_CHECK_INTERVAL_S, dt_s
            ),
        )
        enforce_open_boundary_loss_accounting(input_path)
        enforce_neighbor_rebuild_check(input_path)
        add_frozen_bed_pair_exclusion(input_path)
        diameter = float(spec["df_over_dp"]) * 1.0e-3
        re_f = 0.164 * GAS_VELOCITY_M_S * diameter / 1.96e-5
        rows.append(
            {
                "run_id": run_id,
                "df_over_dp": float(spec["df_over_dp"]),
                "gas_velocity_m_s": GAS_VELOCITY_M_S,
                "debris_total_number": total,
                "observation_time_s": float(spec["simulation_time"]),
                "fine_particle_reynolds": re_f,
                "dt_s": dt_s,
                "release_mode": "upstream_plenum",
                "upstream_box_min_m": UPSTREAM_BOX_MIN_M,
                "bed_support_group": "bed",
                "bed_data_path": str(bed_data),
                "bed_data_sha256": bed_data_digest,
                "case_dir": str(case_dir.relative_to(project)),
                "status": "materialized",
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(root / "geometric_clogging_manifest.csv", index=False)
    queue = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)',
        'BRANCH=$(cd "$(dirname "$0")" && pwd)',
        'RESCUE_ROOT=$(dirname "$BRANCH")',
        'if [[ "${GEOMETRIC_QUEUE_LOCK_HELD:-0}" != "1" ]]; then',
        '  exec 8>"$BRANCH/.geometric_clogging_queue.lock"',
        '  flock -n 8 || { echo "geometric_clogging_queue_lock_busy" >&2; exit 75; }',
        'fi',
        'python3 "$RESCUE_ROOT/analysis_scripts/audit_open_sensitivity_input_matrix.py" '
        '--rescue-root "$RESCUE_ROOT" --include geometric_clogging_branch '
        '--out "$RESCUE_ROOT/analysis_results/geometric_clogging_input_audit.csv"',
        "BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}",
        "MAX_JOBS=${MAX_JOBS:-4}",
        "NP=${LIGGGHTS_MPI_NP:-3}",
        "run_case() {",
        "  local rel=$1 case_dir run_id",
        '  case_dir="$ROOT/$rel"',
        '  run_id=$(basename "$case_dir")',
        '  if [[ -s "$case_dir/$run_id.restart" ]] && grep -q "Loop time of" "$case_dir/run_stdout.log" 2>/dev/null; then',
        '    echo "skip_completed_geometric_case run_id=$run_id"',
        "    return 0",
        "  fi",
        '  if [[ -e "$case_dir/run_stdout.log" || -e "$case_dir/run_stderr.log" || -e "$case_dir/$run_id.restart" ]] || compgen -G "$case_dir/${run_id}_all_*.dump" >/dev/null; then',
        '    echo "refuse_partial_geometric_case run_id=$run_id" >&2',
        "    return 76",
        "  fi",
        '  (cd "$case_dir" && mpirun -np "$NP" "$BIN" -in in.debris_injection > run_stdout.log 2> run_stderr.log)',
        "}",
    ]
    for relative in manifest["case_dir"]:
        queue.extend(
            [
                "while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do wait -n; done",
                f'run_case "{relative}" &',
            ]
        )
    queue.extend(["wait", "echo geometric_clogging_branch_complete"])
    queue_path = root / "run_geometric_clogging_queue.sh"
    queue_path.write_text("\n".join(queue) + "\n", encoding="utf-8")
    queue_path.chmod(0o755)
    print(manifest.to_string(index=False))
    print(f"Wrote {queue_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
