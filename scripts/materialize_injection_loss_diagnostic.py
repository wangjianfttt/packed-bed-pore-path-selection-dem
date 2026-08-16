#!/usr/bin/env python3
"""Create a high-frequency diagnostic of the formal injection-stage loss."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse source input, output, diagnostic horizon, and sampling interval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--run-steps", type=int, default=7_000_000)
    parser.add_argument("--interval", type=int, default=100_000)
    parser.add_argument("--insertion-interval", type=int)
    parser.add_argument("--timestep", type=float)
    parser.add_argument("--limit-force", action="store_true")
    return parser.parse_args()


def derive_injection_diagnostic(
    source: str,
    run_steps: int,
    interval: int,
    insertion_interval: int | None = None,
    timestep: float | None = None,
    limit_force: bool = False,
) -> str:
    """Return the same physical case with dense output and a shorter horizon."""
    if run_steps <= 0 or interval <= 0 or (
        insertion_interval is not None and insertion_interval <= 0
    ) or (timestep is not None and timestep <= 0.0):
        raise ValueError("run_steps and interval must be positive")
    text, thermo_count = re.subn(r"(?m)^thermo\s+\d+\s*$", f"thermo {interval}", source)
    if thermo_count != 1:
        raise ValueError(f"Expected one thermo command, found {thermo_count}")
    text, run_count = re.subn(r"(?m)^run\s+\d+\s*$", f"run {run_steps}", text)
    if run_count != 1:
        raise ValueError(f"Expected one run command, found {run_count}")
    text, dump_count = re.subn(
        r"(?m)^(dump\s+\S+\s+\S+\s+custom)\s+\d+\s+",
        rf"\1 {interval} ",
        text,
    )
    if dump_count < 2:
        raise ValueError("Expected both all-particle and type-2 custom dumps")
    if timestep is not None:
        text, timestep_count = re.subn(
            r"(?m)^timestep\s+[-+0-9.eE]+\s*$", f"timestep {timestep:.12g}", text
        )
        if timestep_count != 1:
            raise ValueError(f"Expected one timestep command, found {timestep_count}")
    if insertion_interval is not None:
        text, insertion_count = re.subn(
            r"(?m)(^fix\s+insert_debris\s+.*?\binsert_every\s+)\d+",
            rf"\g<1>{insertion_interval}",
            text,
        )
        if insertion_count != 1:
            raise ValueError(
                f"Expected one insert_debris insert_every setting, found {insertion_count}"
            )
    if limit_force:
        pair = "pair_style gran model hertz tangential history"
        if pair not in text:
            raise ValueError("Expected the noncohesive Hertz pair style")
        text = text.replace(pair, pair + " limitForce on", 1)
        text, wall_count = re.subn(
            r"(?m)^(fix wall_.* primitive type 1 [xyz]plane [-+0-9.eE]+)$",
            r"\1 limitForce on",
            text,
        )
        if wall_count != 6:
            raise ValueError(f"Expected six primitive walls, found {wall_count}")
    text = re.sub(
        r"(?m)^restart\s+\d+\s+.*$",
        f"restart {run_steps} injection_loss_diagnostic_*.restart",
        text,
    )
    text = re.sub(
        r"(?m)^write_restart\s+.*$",
        "write_restart injection_loss_diagnostic_final.restart",
        text,
    )
    thermo_style = "thermo_style custom step atoms ke"
    audited_style = thermo_style + " f_timestep_check[1] f_timestep_check[2]"
    if audited_style not in text:
        if thermo_style not in text:
            raise ValueError("Expected thermo_style custom step atoms ke")
        text = text.replace(thermo_style, audited_style, 1)
    return text


def main() -> int:
    """Write one isolated high-frequency injection diagnostic input."""
    args = parse_args()
    source = Path(args.input).resolve()
    out = Path(args.out).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        derive_injection_diagnostic(
            source.read_text(encoding="utf-8"),
            args.run_steps,
            args.interval,
            args.insertion_interval,
            args.timestep,
            args.limit_force,
        ),
        encoding="utf-8",
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
