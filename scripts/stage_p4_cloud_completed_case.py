#!/usr/bin/env python3
"""Assemble one complete P4 trajectory from local history and a cloud continuation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


FATAL_RE = re.compile(
    r"ERROR:|Lost atoms|MPI_ABORT|Segmentation fault|Killed|Non-numeric|\bNaN\b",
    re.IGNORECASE,
)
DUMP_RE = re.compile(r"^(?P<case>.+)_(?P<kind>all|type2)_(?P<step>\d+)\.dump$")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump_header(path: Path) -> tuple[int, int]:
    with path.open("rt", encoding="utf-8", errors="strict") as handle:
        if handle.readline().strip() != "ITEM: TIMESTEP":
            raise ValueError(f"invalid dump header: {path}")
        step = int(handle.readline().strip())
        if handle.readline().strip() != "ITEM: NUMBER OF ATOMS":
            raise ValueError(f"missing atom-count header: {path}")
        atoms = int(handle.readline().strip())
    return step, atoms


def dump_particle_counts(path: Path) -> tuple[int, int, int]:
    """Return timestep, declared rows and actual type-2 rows from a dump."""
    step: int | None = None
    declared: int | None = None
    columns: list[str] | None = None
    total_rows = 0
    type2_rows = 0
    with path.open("rt", encoding="utf-8", errors="strict") as handle:
        iterator = iter(handle)
        for line in iterator:
            if line.startswith("ITEM: TIMESTEP"):
                step = int(next(iterator).strip())
            elif line.startswith("ITEM: NUMBER OF ATOMS"):
                declared = int(next(iterator).strip())
            elif line.startswith("ITEM: ATOMS"):
                columns = line.split()[2:]
                break
        if step is None or declared is None or columns is None or "type" not in columns:
            raise ValueError(f"incomplete particle dump: {path}")
        type_index = columns.index("type")
        for line in iterator:
            values = line.split()
            if not values:
                continue
            if len(values) != len(columns):
                raise ValueError(f"malformed particle row in {path}")
            total_rows += 1
            if int(float(values[type_index])) == 2:
                type2_rows += 1
    if total_rows != declared:
        raise ValueError(
            f"dump row count differs from declared atom count: {path}: "
            f"{total_rows} != {declared}"
        )
    return step, declared, type2_rows


def indexed_dumps(root: Path, case_name: str) -> dict[str, dict[int, Path]]:
    result: dict[str, dict[int, Path]] = {"all": {}, "type2": {}}
    for path in root.glob(f"{case_name}_*.dump"):
        match = DUMP_RE.match(path.name)
        if not match or match.group("case") != case_name:
            continue
        kind = match.group("kind")
        step = int(match.group("step"))
        if step in result[kind]:
            raise ValueError(f"duplicate {kind} dump at step {step}")
        header_step, _ = dump_header(path)
        if header_step != step:
            raise ValueError(f"filename/header step mismatch: {path}")
        result[kind][step] = path
    return result


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def expected_cloud_steps(checkpoint_step: int, target_step: int) -> list[int]:
    steps = list(range(checkpoint_step + 250_000, target_step, 250_000))
    if not steps or steps[-1] != target_step:
        steps.append(target_step)
    return steps


def verify_cloud_output_hashes(cloud_run: Path, case_name: str, checkpoint_step: int) -> None:
    """Verify the exact solver outputs recorded by the completed cloud job."""
    manifest = cloud_run / "output_hashes.sha256"
    expected_names = {
        "in.formal",
        "in.cloud_checkpoint_continuation",
        f"checkpoint_step{checkpoint_step}.restart",
        f"{case_name}.restart",
    }
    records: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            raise ValueError("invalid cloud output hash row")
        expected, raw_name = fields
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("invalid cloud output SHA-256 digest")
        name = raw_name.lstrip("* ")
        if Path(name).is_absolute() or ".." in Path(name).parts or "/" in name:
            raise ValueError(f"unsafe cloud output hash path: {name}")
        if name in records:
            raise ValueError(f"duplicate cloud output hash path: {name}")
        records[name] = expected
    if set(records) != expected_names:
        raise ValueError(
            "cloud output hash file set differs from the formal design: "
            f"{sorted(records)}"
        )
    for name, expected in records.items():
        path = cloud_run / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"cloud output hash mismatch: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workstation-case", type=Path, required=True)
    parser.add_argument("--cloud-run", type=Path, required=True)
    parser.add_argument("--bundle-manifest", type=Path, required=True)
    parser.add_argument("--out-case", type=Path, required=True)
    parser.add_argument("--checkpoint-step", type=int, required=True)
    parser.add_argument("--target-step", type=int, default=25_125_000)
    parser.add_argument("--expected-frames-per-kind", type=int, default=102)
    parser.add_argument("--case-name", default="paper1_clogging_df0p1_ug0p5_n30000")
    args = parser.parse_args()

    if args.out_case.exists() and any(args.out_case.iterdir()):
        raise FileExistsError(f"output case is not empty: {args.out_case}")
    manifest = json.loads(args.bundle_manifest.read_text())
    if int(manifest["checkpoint_step"]) != args.checkpoint_step:
        raise ValueError("bundle checkpoint does not match requested checkpoint")
    formal_rows = [
        row
        for row in manifest["formal_variants"]
        if int(row["target_step"]) == args.target_step
    ]
    if not formal_rows:
        raise ValueError("bundle has no matching formal continuation")
    expected_input_sha = {str(row["input_sha256"]) for row in formal_rows}
    expected_restart_sha = {str(row["restart_sha256"]) for row in formal_rows}
    if len(expected_input_sha) != 1 or len(expected_restart_sha) != 1:
        raise ValueError("formal variants do not share one input and restart")
    bundle_stage_sha = manifest.get("completion_staging_tool_sha256")
    actual_stage_sha = sha256(Path(__file__).resolve())

    cloud_required = [
        args.cloud_run / "PASSED",
        args.cloud_run / "solver.exit",
        args.cloud_run / "output_hashes.sha256",
        args.cloud_run / "in.formal",
        args.cloud_run / "in.cloud_checkpoint_continuation",
        args.cloud_run / f"checkpoint_step{args.checkpoint_step}.restart",
        args.cloud_run / "cloud_run_stdout.log",
        args.cloud_run / "cloud_run_stderr.log",
        args.cloud_run / f"{args.case_name}.log",
        args.cloud_run / f"{args.case_name}.restart",
    ]
    missing = [str(path) for path in cloud_required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"cloud completion lacks files: {missing}")
    if (args.cloud_run / "PASSED").read_text().strip() != "PASSED":
        raise ValueError("cloud PASSED marker is invalid")
    if (args.cloud_run / "solver.exit").read_text().strip() != "0":
        raise ValueError("cloud solver exit is not zero")
    cloud_text = "\n".join(
        (args.cloud_run / name).read_text(errors="replace")
        for name in (
            "cloud_run_stdout.log",
            "cloud_run_stderr.log",
            f"{args.case_name}.log",
        )
    )
    if FATAL_RE.search(cloud_text):
        raise ValueError("cloud continuation contains a fatal signature")
    cloud_input = args.cloud_run / "in.cloud_checkpoint_continuation"
    cloud_restart = args.cloud_run / f"checkpoint_step{args.checkpoint_step}.restart"
    if sha256(cloud_input) not in expected_input_sha:
        raise ValueError("cloud formal input SHA differs from bundle manifest")
    if sha256(args.cloud_run / "in.formal") not in expected_input_sha:
        raise ValueError("preserved cloud formal input SHA differs from bundle manifest")
    if sha256(cloud_restart) not in expected_restart_sha:
        raise ValueError("cloud source restart SHA differs from bundle manifest")
    verify_cloud_output_hashes(args.cloud_run, args.case_name, args.checkpoint_step)

    local_dumps = indexed_dumps(args.workstation_case, args.case_name)
    cloud_dumps = indexed_dumps(args.cloud_run, args.case_name)
    local_steps = list(range(0, args.checkpoint_step + 1, 250_000))
    cloud_steps = expected_cloud_steps(args.checkpoint_step, args.target_step)
    if len(local_steps) + len(cloud_steps) != args.expected_frames_per_kind:
        raise ValueError(
            "assembled frame design does not match expected count: "
            f"{len(local_steps) + len(cloud_steps)} != {args.expected_frames_per_kind}"
        )
    for kind in ("all", "type2"):
        missing_local = sorted(set(local_steps) - set(local_dumps[kind]))
        missing_cloud = sorted(set(cloud_steps) - set(cloud_dumps[kind]))
        # The cloud bundle preserves the checkpoint dump alongside the
        # continuation outputs.  It is a legitimate overlap only when it is
        # byte-identical to the workstation checkpoint; all other extra cloud
        # frames remain an error.
        cloud_overlap = set(cloud_dumps[kind]) - set(cloud_steps)
        extra_cloud = sorted(cloud_overlap - {args.checkpoint_step})
        if missing_local or missing_cloud or extra_cloud:
            raise ValueError(
                f"{kind} frame mismatch: missing_local={missing_local}, "
                f"missing_cloud={missing_cloud}, extra_cloud={extra_cloud}"
            )
        if args.checkpoint_step in cloud_overlap and sha256(
            cloud_dumps[kind][args.checkpoint_step]
        ) != sha256(local_dumps[kind][args.checkpoint_step]):
            raise ValueError(
                f"{kind} cloud checkpoint dump differs from workstation checkpoint"
            )

    type2_counts: list[int] = []
    for step in cloud_steps:
        all_step, all_count, all_type2_count = dump_particle_counts(
            cloud_dumps["all"][step]
        )
        named_step, named_count, named_type2_count = dump_particle_counts(
            cloud_dumps["type2"][step]
        )
        if all_step != step or named_step != step:
            raise ValueError(f"cloud particle dump timestep mismatch at {step}")
        if (all_count, all_type2_count) != (named_count, named_type2_count):
            raise ValueError(f"all/type2 particle counts differ at cloud step {step}")
        if all_count != 10_000 + named_type2_count:
            raise ValueError(f"particle accounting mismatch at cloud step {step}")
        if named_type2_count > 30_000:
            raise ValueError(f"type-2 count exceeds injected total at step {step}")
        type2_counts.append(named_type2_count)
    if any(current > previous for previous, current in zip(type2_counts, type2_counts[1:])):
        raise ValueError("type-2 in-domain count increases after the checkpoint")

    args.out_case.mkdir(parents=True, exist_ok=True)
    excluded = {
        "formal_case.pid",
        "formal_case_gate.json",
        "queue_case_passed.marker",
        f"{args.case_name}.restart",
        "cloud_run_stdout.log",
        "cloud_run_stderr.log",
        "in.cloud_checkpoint_continuation",
    }
    for source in args.workstation_case.iterdir():
        if not source.is_file() or source.name in excluded or DUMP_RE.match(source.name):
            continue
        link_or_copy(source, args.out_case / source.name)
    for kind in ("all", "type2"):
        for step in local_steps:
            link_or_copy(local_dumps[kind][step], args.out_case / local_dumps[kind][step].name)
        for step in cloud_steps:
            link_or_copy(cloud_dumps[kind][step], args.out_case / cloud_dumps[kind][step].name)
    for name in (
        "cloud_run_stdout.log",
        "cloud_run_stderr.log",
        "in.cloud_checkpoint_continuation",
    ):
        link_or_copy(args.cloud_run / name, args.out_case / name)
    preserved_cloud_files = {
        "in.formal": "in.cloud_formal",
        f"{args.case_name}.log": "cloud_liggghts.log",
        "output_hashes.sha256": "cloud_original_output_hashes.sha256",
        "PASSED": "cloud_PASSED",
        "solver.exit": "cloud_solver.exit",
    }
    for source_name, target_name in preserved_cloud_files.items():
        link_or_copy(args.cloud_run / source_name, args.out_case / target_name)
    link_or_copy(cloud_restart, args.out_case / cloud_restart.name)
    final_restart = args.cloud_run / f"{args.case_name}.restart"
    link_or_copy(final_restart, args.out_case / final_restart.name)
    preserved_hashed_outputs = (
        args.out_case / "in.cloud_formal",
        args.out_case / "in.cloud_checkpoint_continuation",
        args.out_case / cloud_restart.name,
        args.out_case / final_restart.name,
    )
    preserved_hash_manifest = args.out_case / "cloud_preserved_output_hashes.sha256"
    preserved_hash_manifest.write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in preserved_hashed_outputs),
        encoding="utf-8",
    )

    selected_files = [
        *[local_dumps[kind][step] for kind in ("all", "type2") for step in local_steps],
        *[cloud_dumps[kind][step] for kind in ("all", "type2") for step in cloud_steps],
        *cloud_required,
        args.bundle_manifest,
    ]
    provenance = {
        "status": "complete_cloud_assembled_trajectory_pending_runtime_reaudit",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "case_name": args.case_name,
        "checkpoint_step": args.checkpoint_step,
        "target_step": args.target_step,
        "all_frame_count": len(local_steps) + len(cloud_steps),
        "type2_frame_count": len(local_steps) + len(cloud_steps),
        "expected_frames_per_kind": args.expected_frames_per_kind,
        "local_history_last_step": args.checkpoint_step,
        "cloud_continuation_first_step": cloud_steps[0],
        "cloud_continuation_last_step": cloud_steps[-1],
        "source_restart_sha256": sha256(cloud_restart),
        "final_restart_sha256": sha256(final_restart),
        "cloud_type2_count_nonincreasing": True,
        "runtime_reaudit_required": True,
        "bundle_recorded_completion_staging_tool_sha256": bundle_stage_sha,
        "actual_completion_staging_tool_sha256": actual_stage_sha,
        "completion_staging_tool_changed_after_bundle_creation": (
            bundle_stage_sha != actual_stage_sha
        ),
        "completion_staging_tool_change_scope": (
            "postprocessing validation and provenance only; formal solver input, "
            "restart and trajectory outputs are unchanged"
            if bundle_stage_sha != actual_stage_sha
            else "none"
        ),
        "preserved_cloud_files": {
            path.name: sha256(path)
            for path in (
                *preserved_hashed_outputs,
                args.out_case / "cloud_liggghts.log",
                args.out_case / "cloud_run_stdout.log",
                args.out_case / "cloud_run_stderr.log",
                args.out_case / "cloud_PASSED",
                args.out_case / "cloud_solver.exit",
                args.out_case / "cloud_original_output_hashes.sha256",
                preserved_hash_manifest,
            )
        },
        "source_files": {
            str(path.resolve()): sha256(path) for path in selected_files
        },
    }
    (args.out_case / "CLOUD_CONTINUATION_PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(json.dumps(provenance, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
