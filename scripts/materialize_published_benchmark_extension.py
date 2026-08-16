#!/usr/bin/env python3
"""Create a restart continuation for a completed published-benchmark case."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def build_extension(
    original: str,
    run_id: str,
    extra_steps: int,
    restart_name: str | None = None,
) -> str:
    """Transform a completed insertion input into a no-new-particle continuation."""
    if extra_steps <= 0:
        raise ValueError("extra_steps must be positive")
    required = [
        f"write_restart {run_id}.restart",
        "fix insert_fine fine insert/rate/region",
        "dump trajectory fine custom",
    ]
    missing = [token for token in required if token not in original]
    if missing:
        raise ValueError(f"Original benchmark input lacks: {missing}")
    restart_name = restart_name or f"{run_id}.restart"
    if Path(restart_name).name != restart_name:
        raise ValueError("restart_name must refer to a file in the case directory")
    text, read_count = re.subn(
        r"(?m)^read_data\s+.+$", f"read_restart {restart_name}", original, count=1
    )
    if read_count != 1:
        raise ValueError("Expected one read_data command")
    text = re.sub(r"(?m)^reset_timestep\s+0\s*\n", "", text, count=1)
    text = re.sub(r"(?m)^fix fine_template .*\n", "", text, count=1)
    text = re.sub(r"(?m)^fix fine_distribution .*\n", "", text, count=1)
    text = re.sub(r"(?m)^fix insert_fine .*\n", "", text, count=1)
    text = re.sub(r"(?m)^run\s+1\s*\n", "", text, count=1)
    text, run_count = re.subn(
        r"(?m)^run\s+\d+\s*$", f"run {extra_steps}", text, count=1
    )
    if run_count != 1:
        raise ValueError("Expected one production run command after removing run 1")
    if "insert/rate/region" in text or "particletemplate/sphere" in text:
        raise ValueError("Continuation still contains a particle insertion definition")
    header = (
        "# Restart continuation: no new particles are inserted.\n"
        "# Existing timestep numbering is preserved for first-passage merging.\n"
    )
    return header + text


def parse_args() -> argparse.Namespace:
    """Parse the completed case, continuation length, and output tag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--extra-steps", required=True, type=int)
    parser.add_argument("--tag", default="001")
    parser.add_argument(
        "--restart",
        help="Optional nonempty checkpoint filename in the case directory.",
    )
    return parser.parse_args()


def extension_paths(case_dir: Path, tag_raw: str) -> tuple[Path, Path]:
    """Return deterministic continuation paths without writing any files."""
    case_dir = case_dir.resolve()
    tag = re.sub(r"[^A-Za-z0-9_-]", "_", tag_raw)
    return (
        case_dir / f"in.dispersion_extension_{tag}",
        case_dir / f"run_extension_{tag}.sh",
    )


def materialize_extension(
    case_dir: Path,
    extra_steps: int,
    tag_raw: str,
    restart_path: Path | None = None,
) -> tuple[Path, Path]:
    """Write one continuation input and launcher and return their paths."""
    case_dir = case_dir.resolve()
    run_id = case_dir.name
    original_path = case_dir / "in.dispersion"
    restart = (
        case_dir / f"{run_id}.restart"
        if restart_path is None
        else restart_path.resolve()
    )
    if restart.parent != case_dir:
        raise ValueError("Restart checkpoint must be inside the case directory")
    if not original_path.is_file() or not restart.is_file() or restart.stat().st_size == 0:
        raise FileNotFoundError("Completed input and nonempty restart are required")
    input_path, launcher = extension_paths(case_dir, tag_raw)
    input_name = input_path.name
    tag = input_path.name.removeprefix("in.dispersion_extension_")
    input_path.write_text(
        build_extension(
            original_path.read_text(encoding="utf-8"),
            run_id,
            extra_steps,
            restart.name,
        ),
        encoding="utf-8",
    )
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "cd \"$(dirname \"$0\")\"\n"
        f"mpirun -np ${{NP:-3}} ${{LIGGGHTS_BIN:?}} -in {input_name} "
        f"> extension_stdout_{tag}.log 2> extension_stderr_{tag}.log\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    return input_path, launcher


def main() -> int:
    """Write the continuation input and executable launcher."""
    args = parse_args()
    input_path, launcher = materialize_extension(
        Path(args.case_dir),
        args.extra_steps,
        args.tag,
        None if args.restart is None else Path(args.case_dir) / args.restart,
    )
    print(input_path)
    print(launcher)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
