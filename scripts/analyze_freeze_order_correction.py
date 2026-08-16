#!/usr/bin/env python3
"""Extract bed motion and a diagnostic fine-particle speed before/after freeze correction."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import pandas as pd

from audit_frozen_bed_immutability import read_bed_states


STEP_RE = re.compile(r"_all_(\d+)\.dump$")


def parse_args() -> argparse.Namespace:
    """Parse labelled case directories and output table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", required=True, help="LABEL:PATH:DT_S")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def read_maximum_fine_speed(path: Path) -> tuple[float | None, int | None]:
    """Return the maximum type-2 speed and corresponding particle ID."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header = next(index for index, line in enumerate(lines) if line.startswith("ITEM: ATOMS"))
    columns = lines[header].split()[2:]
    index = {name: columns.index(name) for name in ("id", "type", "vx", "vy", "vz")}
    rows = []
    for line in lines[header + 1 :]:
        values = line.split()
        if int(float(values[index["type"]])) != 2:
            continue
        rows.append(
            (
                math.sqrt(
                    sum(
                        float(values[index[name]]) ** 2
                        for name in ("vx", "vy", "vz")
                    )
                ),
                int(float(values[index["id"]])),
            )
        )
    return (None, None) if not rows else max(rows)


def extract_case(label: str, case_dir: Path, dt_s: float) -> list[dict[str, object]]:
    """Return framewise maximum bed displacement and diagnostic-particle speed."""
    paths = sorted(
        (path for path in case_dir.glob("*_all_*.dump") if STEP_RE.search(path.name)),
        key=lambda path: int(STEP_RE.search(path.name).group(1)),  # type: ignore[union-attr]
    )
    if not paths:
        raise FileNotFoundError(case_dir)
    reference = read_bed_states(paths[0])
    rows = []
    for path in paths:
        step = int(STEP_RE.search(path.name).group(1))  # type: ignore[union-attr]
        bed = read_bed_states(path)
        max_displacement = max(
            math.dist(state[:3], reference[identifier][:3])
            for identifier, state in bed.items()
        )
        maximum_fine_speed, maximum_fine_speed_id = read_maximum_fine_speed(path)
        rows.append(
            {
                "case": label,
                "timestep": step,
                "time_s": step * dt_s,
                "maximum_bed_displacement_m": max_displacement,
                "maximum_fine_particle_speed_m_s": maximum_fine_speed,
                "maximum_fine_particle_speed_id": maximum_fine_speed_id,
            }
        )
    return rows


def main() -> int:
    """Write the before/after correction trajectory table."""
    args = parse_args()
    rows = []
    for item in args.case:
        label, raw_path, raw_dt = item.split(":", 2)
        rows.extend(extract_case(label, Path(raw_path).resolve(), float(raw_dt)))
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
