#!/usr/bin/env python3
"""Materialize a no-insertion continuation for an interrupted benchmark run."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


RETIREMENT_MARKER = "SUPERSEDED_CDT_ROUTE_RETIRED_20260720.json"


def reject_retired_route(case_dir: Path) -> None:
    """Refuse recovery of a benchmark route already excluded from the paper."""
    marker = case_dir.parent / RETIREMENT_MARKER
    if not marker.is_file():
        return
    payload = json.loads(marker.read_text(encoding="utf-8"))
    retired = str(payload.get("status", "")).startswith("retired_")
    ineligible = payload.get("manuscript_eligible") is False
    if retired or ineligible:
        replacement = payload.get("replacement_route", "unspecified")
        raise RuntimeError(
            "Refusing to recover a retired benchmark route; "
            f"replacement={replacement}, marker={marker}"
        )


def build_recovery_input(
    source: str,
    checkpoint_name: str,
    checkpoint_step: int,
    target_step: int,
) -> str:
    """Return a checkpoint-bound continuation that reaches the original target."""
    if checkpoint_step <= 0 or target_step <= checkpoint_step:
        raise ValueError("target_step must exceed a positive checkpoint_step")
    if Path(checkpoint_name).name != checkpoint_name:
        raise ValueError("checkpoint_name must be local to the case directory")
    if "insert/rate/region" in source or "particletemplate/sphere" in source:
        raise ValueError("Benchmark recovery input must not contain particle insertion")
    text, read_count = re.subn(
        r"(?m)^read_restart\s+\S+\s*$",
        f"read_restart {checkpoint_name}",
        source,
        count=1,
    )
    if read_count != 1:
        raise ValueError("Expected exactly one read_restart command")
    remaining = target_step - checkpoint_step
    text, run_count = re.subn(
        r"(?m)^run\s+\d+\s*$", f"run {remaining}", text, count=1
    )
    if run_count != 1:
        raise ValueError("Expected exactly one production run command")
    assertion = (
        f"variable checkpoint_step equal step\n"
        f'if "${{checkpoint_step}} != {checkpoint_step}" then "quit 1"\n'
    )
    text = text.replace(
        f"read_restart {checkpoint_name}\n",
        f"read_restart {checkpoint_name}\n{assertion}",
        1,
    )
    return (
        "# Power-interruption recovery: insertion is not repeated.\n"
        "# Post-checkpoint trajectory files were archived before this continuation.\n"
        + text
    )


def archive_post_checkpoint_outputs(
    case_dir: Path, run_id: str, checkpoint_step: int
) -> tuple[Path | None, list[str]]:
    """Move stale post-checkpoint trajectories and the old final restart aside."""
    pattern = re.compile(rf"^{re.escape(run_id)}_fine_(\d+)\.dump$")
    candidates: list[Path] = []
    for path in case_dir.iterdir():
        match = pattern.fullmatch(path.name)
        if match and int(match.group(1)) > checkpoint_step:
            candidates.append(path)
    for name in (f"{run_id}_fine_final.dump", f"{run_id}.restart"):
        path = case_dir / name
        if path.exists():
            candidates.append(path)
    if not candidates:
        return None, []
    archive = case_dir / (
        f"pre_resume_outputs_after_step_{checkpoint_step}_"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    archive.mkdir(parents=True, exist_ok=False)
    moved: list[str] = []
    for source in sorted(set(candidates)):
        shutil.move(str(source), archive / source.name)
        moved.append(source.name)
    return archive, moved


def materialize(
    case_dir: Path,
    source_input: Path,
    checkpoint: Path,
    checkpoint_step: int,
    target_step: int,
    tag: str,
) -> dict[str, object]:
    """Archive stale output and write a deterministic recovery input and launcher."""
    case_dir = case_dir.resolve()
    source_input = source_input.resolve()
    checkpoint = checkpoint.resolve()
    reject_retired_route(case_dir)
    if source_input.parent != case_dir or checkpoint.parent != case_dir:
        raise ValueError("Input and checkpoint must be inside the case directory")
    if not source_input.is_file() or not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise FileNotFoundError("Nonempty source input and checkpoint are required")
    run_id = case_dir.name
    safe_tag = re.sub(r"[^A-Za-z0-9_-]", "_", tag)
    input_path = case_dir / f"in.dispersion_recovery_{safe_tag}"
    launcher = case_dir / f"run_recovery_{safe_tag}.sh"
    archive, moved = archive_post_checkpoint_outputs(case_dir, run_id, checkpoint_step)
    input_path.write_text(
        build_recovery_input(
            source_input.read_text(encoding="utf-8"),
            checkpoint.name,
            checkpoint_step,
            target_step,
        ),
        encoding="utf-8",
    )
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'cd "$(dirname "$0")"\n'
        f'RETIRED="../{RETIREMENT_MARKER}"\n'
        '[[ ! -s "$RETIRED" ]] || { '
        'echo "retired_benchmark_recovery_skipped marker=$RETIRED"; exit 0; }\n'
        f"mpirun -np ${{NP:-3}} ${{LIGGGHTS_BIN:?}} -in {input_path.name} "
        f"> recovery_stdout_{safe_tag}.log 2> recovery_stderr_{safe_tag}.log\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    return {
        "schema_version": 1,
        "run_id": run_id,
        "checkpoint": str(checkpoint),
        "checkpoint_step": checkpoint_step,
        "target_step": target_step,
        "remaining_steps": target_step - checkpoint_step,
        "source_input": str(source_input),
        "recovery_input": str(input_path),
        "launcher": str(launcher),
        "archive": None if archive is None else str(archive),
        "archived_files": moved,
        "insertion_repeated": False,
        "retirement_marker_checked": str(case_dir.parent / RETIREMENT_MARKER),
    }


def parse_args() -> argparse.Namespace:
    """Parse benchmark checkpoint recovery paths and timestep bounds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--source-input", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-step", required=True, type=int)
    parser.add_argument("--target-step", required=True, type=int)
    parser.add_argument("--tag", default="power_interruption")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the recovery artifacts and one machine-readable record."""
    args = parse_args()
    case_dir = Path(args.case_dir).resolve()
    result = materialize(
        case_dir,
        case_dir / args.source_input,
        case_dir / args.checkpoint,
        args.checkpoint_step,
        args.target_step,
        args.tag,
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
