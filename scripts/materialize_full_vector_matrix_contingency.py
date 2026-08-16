#!/usr/bin/env python3
"""Prepare a full-vector Stokes replacement for every formal transport case."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import yaml

from materialize_vector_stokes_drag_sensitivity import (
    replace_force_block,
    validate_audited_source_input,
)


def parse_args() -> argparse.Namespace:
    """Parse source matrix, project paths, and contingency output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gas-viscosity", type=float, default=1.96e-5)
    return parser.parse_args()


def source_run_steps(text: str, source_id: str) -> int:
    """Return the sole production run length declared by a source input."""
    values = [int(value) for value in re.findall(r"(?m)^run\s+(\d+)\s*$", text)]
    if len(values) != 1 or values[0] <= 0:
        raise ValueError(
            f"Source input {source_id} must contain one positive production run"
        )
    return values[0]


def contingency_run_id(source_id: str) -> str:
    """Derive a traceable full-vector run ID without changing case factors."""
    prefix = "paper1_rescue_open_"
    if not source_id.startswith(prefix):
        raise ValueError(f"Unexpected formal source run ID: {source_id}")
    return "paper1_vector_open_" + source_id[len(prefix) :]


def write_reproducible(path: Path, content: str) -> None:
    """Write a generated file or reject a conflicting pre-existing version."""
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise FileExistsError(f"Refusing to overwrite changed contingency file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def render_case(
    source_dir: Path,
    source_id: str,
    run_id: str,
    ratio: float,
    velocity: float,
    viscosity: float,
) -> tuple[str, str, int]:
    """Transform one audited axial case while preserving its run duration."""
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
        viscosity,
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
            "drag_model": "full_vector_stokes_addforce",
        }
    )
    config["notes"] = {
        "evidence_role": ["full_vector_formal_matrix_contingency"],
        "matched_axial_stokes_run_id": source_id,
        "activation_rule": (
            "Run only if the predeclared three-case full-vector sensitivity "
            "exceeds the BTC or RMST acceptance bound."
        ),
        "duration_policy": "The source production run length is preserved exactly.",
    }
    return transformed, yaml.safe_dump(config, sort_keys=False), run_steps


def queue_text(
    run_ids: list[str],
    branch_slug: str = "full_vector",
    display_name: str = "full-vector",
    require_frozen_bed: bool = True,
) -> str:
    """Return a load-aware, monitored launcher for an activated matrix."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", branch_slug):
        raise ValueError(f"Invalid queue branch slug: {branch_slug!r}")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*", display_name):
        raise ValueError(f"Invalid queue display name: {display_name!r}")
    quoted = "\n".join(f'  "{run_id}"' for run_id in run_ids)
    header = r'''#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
RESCUE_ROOT=$(cd "$ROOT/.." && pwd)
ANALYSIS=$RESCUE_ROOT/analysis_scripts
: "${LIGGGHTS_BIN:?Set LIGGGHTS_BIN before activation}"
MAX_JOBS=${MAX_JOBS:-8}
NP=${NP:-3}
RESERVE_CPUS=${RESERVE_CPUS:-4}
CAPACITY_POLL_SECONDS=${CAPACITY_POLL_SECONDS:-60}
LAUNCH_SPACING_SECONDS=${LAUNCH_SPACING_SECONDS:-65}
exec 8>"$ROOT/.__BRANCH_SLUG___formal_queue.lock"
flock -n 8 || { echo __BRANCH_SLUG___formal_queue_lock_busy >&2; exit 75; }

additional_capacity_now() {
  local active_jobs=$1
  python3 - "$MAX_JOBS" "$NP" "$RESERVE_CPUS" "$active_jobs" <<'PY'
import math
import os
import sys
max_jobs, mpi_np, reserve_cpus, active_jobs = map(int, sys.argv[1:])
if max_jobs < 1 or mpi_np < 1 or reserve_cpus < 0 or active_jobs < 0:
    raise SystemExit("invalid __DISPLAY_NAME__ queue capacity arguments")
cpu_count = os.cpu_count() or 1
load_one = os.getloadavg()[0]
free_by_load = max(0, math.floor(cpu_count - reserve_cpus - load_one) // mpi_np)
free_by_cap = max(0, max_jobs - active_jobs)
print(min(free_by_load, free_by_cap))
PY
}

wait_for_launch_capacity() {
  while true; do
    local active_jobs
    active_jobs=$(jobs -rp | wc -l)
    if (( active_jobs >= MAX_JOBS )); then
      wait -n || true
      continue
    fi
    if (( $(additional_capacity_now "$active_jobs") >= 1 )); then
      return 0
    fi
    sleep "$CAPACITY_POLL_SECONDS"
  done
}

case_already_passed() {
  local case_id=$1
  local gate=$ROOT/$case_id/formal_case_gate.json
  local marker=$ROOT/$case_id/queue_case_passed.marker
  [[ -s "$gate" && -s "$marker" ]] || return 1
  python3 - "$gate" "$ROOT/$case_id" "$case_id" <<'PY'
import json
import sys
from pathlib import Path
gate = json.load(open(sys.argv[1], encoding="utf-8"))
case = Path(sys.argv[2])
run_id = sys.argv[3]
target = int(gate.get("target_step", -1))
ok = (
    gate.get("passed") is True
    and gate.get("verdict") == "passed_audit_only"
    and target > 0
    and (case / f"{run_id}_all_{target}.dump").is_file()
    and (case / f"{run_id}.restart").is_file()
)
raise SystemExit(0 if ok else 1)
PY
}

cases=(
'''
    footer = r'''
)

run_case() {
  local case_id=$1
  if case_already_passed "$case_id"; then
    echo "resume_skip=$case_id"
    return 0
  fi
  rm -f "$ROOT/$case_id/queue_case_passed.marker"
  (
    exec 9>"$ROOT/$case_id/.transport_case.lock"
    flock -n 9 || { echo "transport_case_lock_busy=$case_id" >&2; exit 75; }
    cd "$ROOT/$case_id"
    solver_input=in.debris_injection
    if python3 "$ANALYSIS/select_transport_checkpoint.py" \
      --case-dir "$PWD" --run-id "$case_id" \
      --out-input "$PWD/in.checkpoint_continuation" \
      --out-audit "$PWD/checkpoint_selection_audit.json"; then
      solver_input=in.checkpoint_continuation
      python3 "$ANALYSIS/quarantine_transport_outputs_after_checkpoint.py" \
        --case-dir "$PWD" --run-id "$case_id" \
        --selection-audit "$PWD/checkpoint_selection_audit.json" \
        --out "$PWD/checkpoint_output_quarantine_audit.json"
      echo "checkpoint_resume=$case_id"
      checkpoint_step=$(python3 -c 'import json; print(json.load(open("checkpoint_selection_audit.json"))["checkpoint_step"])')
      printf '\nCHECKPOINT_CONTINUATION_START step=%s\n' "$checkpoint_step" >> run_stdout.log
      mpirun -np "$NP" "$LIGGGHTS_BIN" -in "$solver_input" \
        >> run_stdout.log 2>> run_stderr.log &
    else
      selector_status=$?
      if [[ "$selector_status" -eq 2 ]]; then
        echo "checkpoint_rejected_incomplete_insertion=$case_id" >&2
        exit 2
      fi
      echo "fresh_start=$case_id"
      mpirun -np "$NP" "$LIGGGHTS_BIN" -in "$solver_input" \
        > run_stdout.log 2> run_stderr.log &
    fi
    solver_pid=$!
    echo "$solver_pid" > formal_case.pid
    python3 "$ANALYSIS/monitor_corrected_recovery_gate.py" \
      --case-dir "$PWD" --run-id "$case_id" --queue /bin/true \
      --pid-file "$PWD/formal_case.pid" --out "$PWD/formal_case_gate.json" \
      --expected-bed 10000 --expected-fine 3000 --poll-seconds 60 \
      --max-jobs 1 --mpi-np 1 __FROZEN_OPTION__--audit-only
    wait "$solver_pid"
  )
  echo passed > "$ROOT/$case_id/queue_case_passed.marker"
}

for case_id in "${cases[@]}"; do
  wait_for_launch_capacity
  run_case "$case_id" &
  sleep "$LAUNCH_SPACING_SECONDS"
done
wait || true

status=0
for case_id in "${cases[@]}"; do
  if ! case_already_passed "$case_id"; then
    echo "Missing monitored __DISPLAY_NAME__ pass: $case_id" >&2
    status=1
  fi
done
(( status == 0 )) || exit 1
echo "All 35 __DISPLAY_NAME__ formal cases completed."
'''
    return (header + quoted + footer).replace(
        "__BRANCH_SLUG__", branch_slug
    ).replace("__DISPLAY_NAME__", display_name).replace(
        "__FROZEN_OPTION__", "--require-frozen-bed " if require_frozen_bed else ""
    )


def materialize(
    project_root: Path,
    source_root: Path,
    manifest_path: Path,
    out_dir: Path,
    viscosity: float,
) -> pd.DataFrame:
    """Prepare the complete inactive replacement matrix and provenance files."""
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
    if viscosity <= 0:
        raise ValueError("Gas viscosity must be positive")

    rows: list[dict[str, object]] = []
    run_ids: list[str] = []
    for record in source.to_dict("records"):
        source_id = str(record["run_id"])
        run_id = contingency_run_id(source_id)
        source_dir = source_root / source_id
        case_dir = out_dir / run_id
        input_text, config_text, run_steps = render_case(
            source_dir,
            source_id,
            run_id,
            float(record["df_over_dp"]),
            float(record["gas_velocity_m_s"]),
            viscosity,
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
                "drag_model": "full_vector_stokes_addforce",
                "matched_axial_stokes_run_id": source_id,
                "activation_status": "prepared_not_launched",
            }
        )
        rows.append(row)
        run_ids.append(run_id)

    manifest = pd.DataFrame(rows)
    manifest_csv = manifest.to_csv(index=False)
    write_reproducible(out_dir / "full_vector_formal_manifest.csv", manifest_csv)
    launcher = out_dir / "run_full_vector_formal_queue.sh"
    write_reproducible(launcher, queue_text(run_ids))
    launcher.chmod(0o755)
    decision = {
        "status": "prepared_not_launched",
        "case_count": len(manifest),
        "source_manifest": str(manifest_path),
        "activation_condition": (
            "Activate only if any matched three-case full-vector comparison has "
            "absolute BTC change above 0.05 or absolute relative RMST change above 0.15."
        ),
        "scientific_reason": (
            "A failed axial-component sensitivity requires replacement of the "
            "entire quantitative matrix, not a wording-only limitation."
        ),
    }
    write_reproducible(
        out_dir / "CONTINGENCY_STATUS.json",
        json.dumps(decision, indent=2) + "\n",
    )
    return manifest


def main() -> int:
    """Materialize the inactive full-vector formal replacement matrix."""
    args = parse_args()
    frame = materialize(
        Path(args.project_root).resolve(),
        Path(args.source_root).resolve(),
        Path(args.manifest).resolve(),
        Path(args.out).resolve(),
        float(args.gas_viscosity),
    )
    print(
        f"Prepared {len(frame)} full-vector cases without launching them; "
        f"run steps {sorted(frame['run_steps'].unique().tolist())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
