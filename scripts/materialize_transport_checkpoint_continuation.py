#!/usr/bin/env python3
"""Create a no-injection continuation from a transport checkpoint restart."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


DROP_PREFIXES = (
    "change_box ",
    "region debris_inlet ",
    "fix debris_template ",
    "fix debris_distribution ",
    "fix insert_debris ",
    "unfix insert_debris",
    "restart ",
    "dump dump_all ",
    "dump dump_debris ",
    "dump_modify dump_all ",
    "dump_modify dump_debris ",
    "thermo ",
    "thermo_style ",
    "thermo_modify ",
    "log ",
    "run ",
    "write_dump ",
    "write_restart ",
)


def build_continuation(
    source_text: str,
    checkpoint: Path,
    checkpoint_step: int,
    target_step: int,
    run_id: str,
    output_interval: int,
    tag: str,
    production_outputs: bool = False,
    require_frozen_bed: bool = True,
    neighbor_one: int | None = None,
    neighbor_page: int | None = None,
) -> str:
    """Return an audited continuation that cannot insert new fine particles.

    The original contact, wall, gravity, frozen-bed, integration, drag, and
    open-outlet definitions are retained. Particle creation and all
    production-output commands are replaced. The checkpoint timestep is
    asserted before any positive-length run, preventing an incorrectly
    labelled restart from being used silently. Intentional x-high removals
    remain enabled and are reconciled by the production monitor.
    """
    if checkpoint_step < 0 or target_step <= checkpoint_step:
        raise ValueError("target_step must be greater than checkpoint_step")
    if output_interval <= 0:
        raise ValueError("output_interval must be positive")
    if (neighbor_one is None) != (neighbor_page is None):
        raise ValueError("neighbor_one and neighbor_page must be supplied together")
    if neighbor_one is not None:
        if neighbor_one <= 0 or neighbor_page is None or neighbor_page < 10 * neighbor_one:
            raise ValueError("neighbor_page must be at least ten times neighbor_one")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
        raise ValueError("tag may contain only letters, digits, underscores, and hyphens")
    required = [
        "read_data ",
        "fix integrator all nve/sphere",
        "fix debris_drag all addforce",
        "fix insert_debris all insert/rate/region",
    ]
    if require_frozen_bed:
        required.append("fix freeze_bed bed freeze")
    missing = [token for token in required if token not in source_text]
    if missing:
        raise ValueError(f"Source transport input lacks required definitions: {missing}")

    output: list[str] = []
    thermo_styles = [
        line.strip()
        for line in source_text.splitlines()
        if line.strip().startswith("thermo_style ")
    ]
    if production_outputs and len(thermo_styles) != 1:
        raise ValueError("Production recovery requires exactly one thermo_style")
    replaced_reader = False
    for line in source_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("read_data "):
            output.append(f"read_restart {checkpoint.resolve()}")
            replaced_reader = True
            continue
        if production_outputs and stripped.startswith("restart "):
            output.append(line)
            continue
        if stripped.startswith(DROP_PREFIXES):
            continue
        output.append(line)
    if not replaced_reader:
        raise ValueError("Source input does not contain read_data")
    if neighbor_one is not None:
        output.append(
            "# Storage-only neighbor-list capacity increase after observed overflow."
        )
        output.append(f"neigh_modify one {neighbor_one} page {neighbor_page}")

    remaining = target_step - checkpoint_step
    continuation_thermo_style = (
        thermo_styles[0]
        if production_outputs
        else "thermo_style custom step atoms ke"
    )
    dump_stem = run_id if production_outputs else f"{run_id}_continuation_{tag}"
    final_restart = (
        f"{run_id}.restart"
        if production_outputs
        else f"{run_id}_continuation_{tag}.restart"
    )
    output.extend(
        [
            "",
            "# Audited checkpoint continuation: no particle-creation fix is defined.",
            "variable checkpoint_step equal step",
            f'if "${{checkpoint_step}} != {checkpoint_step}" then "quit 1"',
            f"thermo {output_interval}",
            continuation_thermo_style,
            "thermo_modify lost ignore norm no",
            f"log {run_id}_continuation_{tag}.log",
            f"dump continuation_all all custom {output_interval} "
            f"{dump_stem}_all_*.dump id type x y z vx vy vz radius",
            "dump_modify continuation_all sort id",
            f"dump continuation_fine all custom {output_interval} "
            f"{dump_stem}_type2_*.dump id type x y z vx vy vz radius",
            "dump_modify continuation_fine sort id",
            f"run {remaining}",
            f"write_dump all custom {dump_stem}_all_{target_step}.dump "
            "id type x y z vx vy vz radius modify sort id",
            f"write_dump all custom {dump_stem}_type2_{target_step}.dump "
            "id type x y z vx vy vz radius modify sort id",
            f"write_restart {final_restart}",
            "",
        ]
    )
    text = "\n".join(output)
    forbidden = ("insert/rate/region", "particletemplate/sphere", "particledistribution/discrete")
    residue = [token for token in forbidden if token in text]
    if residue:
        raise ValueError(f"Continuation retains particle-creation commands: {residue}")
    return text


def parse_args() -> argparse.Namespace:
    """Parse source, checkpoint provenance, and continuation target."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-step", required=True, type=int)
    parser.add_argument("--target-step", required=True, type=int)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-interval", type=int, default=100_000)
    parser.add_argument("--tag", default="resume")
    parser.add_argument("--neighbor-one", type=int, default=None)
    parser.add_argument("--neighbor-page", type=int, default=None)
    parser.add_argument(
        "--production-outputs",
        action="store_true",
        help="Reuse original dump/restart names and retain rolling checkpoints.",
    )
    parser.add_argument(
        "--allow-mobile-bed",
        action="store_true",
        help="Permit a dynamic-bed source without a freeze_bed fix.",
    )
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write one no-injection continuation input."""
    args = parse_args()
    source = Path(args.input).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    if not source.is_file() or not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise FileNotFoundError(source if not source.is_file() else checkpoint)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        build_continuation(
            source.read_text(encoding="utf-8"),
            checkpoint,
            args.checkpoint_step,
            args.target_step,
            args.run_id,
            args.output_interval,
            args.tag,
            args.production_outputs,
            not args.allow_mobile_bed,
            args.neighbor_one,
            args.neighbor_page,
        ),
        encoding="utf-8",
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
