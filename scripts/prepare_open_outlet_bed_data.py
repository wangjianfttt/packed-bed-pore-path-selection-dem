#!/usr/bin/env python3
"""Convert a frozen-bed restart to an expanded data file for open-outlet runs."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


X_BOUNDS = re.compile(
    r"^(?P<prefix>\s*)(?P<xlo>[-+0-9.eE]+)\s+(?P<xhi>[-+0-9.eE]+)\s+xlo\s+xhi\s*$"
)
BOX_BOUNDS = re.compile(
    r"^(?P<prefix>\s*)(?P<lo>[-+0-9.eE]+)\s+(?P<hi>[-+0-9.eE]+)\s+"
    r"(?P<axis>[xyz])lo\s+(?P=axis)hi\s*$"
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart", required=True, help="Compacted frozen-bed restart.")
    parser.add_argument("--case-dir", required=True, help="Conversion case directory.")
    parser.add_argument("--liggghts-bin", required=True, help="LIGGGHTS executable.")
    parser.add_argument("--bed-label", type=int, required=True, help="Packing realization label.")
    parser.add_argument("--bed-outlet", type=float, default=0.045, help="Physical bed outlet in m.")
    parser.add_argument("--capture-length", type=float, default=0.005, help="Downstream capture length in m.")
    parser.add_argument(
        "--boundary-margin",
        type=float,
        default=0.001,
        help="Computational-box margin outside each physical wall in m.",
    )
    return parser.parse_args()


def render_conversion_input(restart: Path, closed_data: Path) -> str:
    """Render the solver-native restart-to-data conversion input."""
    return f"""# Convert a compacted frozen-bed restart to a portable granular data file.
units si
atom_style granular
boundary f f f
newton off
communicate mode single vel yes
read_restart {restart}
hard_particles yes
fix youngs all property/global youngsModulus peratomtype 9.0e10 9.0e10
fix poissons all property/global poissonsRatio peratomtype 0.25 0.25
fix restitution all property/global coefficientRestitution peratomtypepair 2 0.5 0.5 0.5 0.5
fix friction all property/global coefficientFriction peratomtypepair 2 0.3 0.3 0.3 0.3
pair_style gran model hertz tangential history
pair_coeff * *
neigh_modify delay 0
write_data {closed_data}
"""


def expand_data_xhi(source: Path, destination: Path, expected_xhi: float, new_xhi: float) -> None:
    """Expand only the x upper bound in a LIGGGHTS/LAMMPS data file."""
    if new_xhi <= expected_xhi:
        raise ValueError("new_xhi must exceed the physical bed outlet.")
    output: list[str] = []
    replacements = 0
    for line in source.read_text(encoding="utf-8").splitlines():
        match = X_BOUNDS.match(line)
        if match:
            old_xhi = float(match.group("xhi"))
            if abs(old_xhi - expected_xhi) > 1.0e-10:
                raise ValueError(f"Unexpected xhi={old_xhi}; expected {expected_xhi}")
            line = f"{match.group('prefix')}{float(match.group('xlo')):.12g} {new_xhi:.12g} xlo xhi"
            replacements += 1
        output.append(line)
    if replacements != 1:
        raise ValueError(f"Expected exactly one xlo/xhi line, found {replacements}")
    destination.write_text("\n".join(output) + "\n", encoding="utf-8")


def expand_data_bounds(
    source: Path,
    destination: Path,
    physical_upper: dict[str, float],
    margin: float,
) -> None:
    """Place the nonperiodic box outside all six unchanged physical walls."""
    if margin <= 0.0 or set(physical_upper) != {"x", "y", "z"}:
        raise ValueError("A positive margin and x/y/z physical bounds are required")
    replacements: set[str] = set()
    output: list[str] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        match = BOX_BOUNDS.match(line)
        if match:
            axis = match.group("axis")
            expected_hi = float(physical_upper[axis])
            if abs(float(match.group("lo"))) > 1.0e-10 or abs(float(match.group("hi")) - expected_hi) > 1.0e-10:
                raise ValueError(
                    f"Unexpected {axis} bounds {match.group('lo')} {match.group('hi')}; "
                    f"expected 0 {expected_hi}"
                )
            line = (
                f"{match.group('prefix')}{-margin:.12g} "
                f"{expected_hi + margin:.12g} {axis}lo {axis}hi"
            )
            replacements.add(axis)
        output.append(line)
    if replacements != {"x", "y", "z"}:
        raise ValueError(f"Expected x/y/z bounds, replaced {sorted(replacements)}")
    destination.write_text("\n".join(output) + "\n", encoding="utf-8")


def validate_expanded_data(path: Path, expected_atoms: int, expected_xhi: float) -> None:
    """Validate atom count, atom types, and expanded x bound."""
    text = path.read_text(encoding="utf-8")
    atom_match = re.search(r"^\s*(\d+)\s+atoms\s*$", text, re.MULTILINE)
    type_match = re.search(r"^\s*(\d+)\s+atom types\s*$", text, re.MULTILINE)
    bound_match = next((X_BOUNDS.match(line) for line in text.splitlines() if X_BOUNDS.match(line)), None)
    if atom_match is None or int(atom_match.group(1)) != expected_atoms:
        raise ValueError(f"Expanded data does not contain {expected_atoms} atoms: {path}")
    if type_match is None or int(type_match.group(1)) < 2:
        raise ValueError(f"Expanded data must retain at least two atom types: {path}")
    if bound_match is None or abs(float(bound_match.group("xhi")) - expected_xhi) > 1.0e-10:
        raise ValueError(f"Expanded data has incorrect xhi: {path}")


def validate_buffered_data(
    path: Path,
    expected_atoms: int,
    physical_upper: dict[str, float],
    margin: float,
) -> None:
    """Validate atom/type counts and all three buffered box bounds."""
    text = path.read_text(encoding="utf-8")
    atom_match = re.search(r"^\s*(\d+)\s+atoms\s*$", text, re.MULTILINE)
    type_match = re.search(r"^\s*(\d+)\s+atom types\s*$", text, re.MULTILINE)
    if atom_match is None or int(atom_match.group(1)) != expected_atoms:
        raise ValueError(f"Buffered data does not contain {expected_atoms} atoms")
    if type_match is None or int(type_match.group(1)) < 2:
        raise ValueError("Buffered data must retain at least two atom types")
    observed = {
        match.group("axis"): (float(match.group("lo")), float(match.group("hi")))
        for line in text.splitlines()
        if (match := BOX_BOUNDS.match(line))
    }
    expected = {
        axis: (-margin, upper + margin) for axis, upper in physical_upper.items()
    }
    if observed.keys() != expected.keys() or any(
        not (abs(observed[axis][0] - bounds[0]) <= 1.0e-10 and abs(observed[axis][1] - bounds[1]) <= 1.0e-10)
        for axis, bounds in expected.items()
    ):
        raise ValueError(f"Incorrect buffered bounds: observed={observed}, expected={expected}")


def main() -> int:
    """Run conversion, expand the x box, and validate the resulting data file."""
    args = parse_args()
    restart = Path(args.restart).resolve()
    if not restart.exists():
        raise FileNotFoundError(f"Compacted restart does not exist: {restart}")
    case_dir = Path(args.case_dir).resolve()
    case_dir.mkdir(parents=True, exist_ok=True)
    closed_data = case_dir / f"paper1_rescue_bed_b{args.bed_label}_closed.data"
    open_data = case_dir / f"paper1_rescue_bed_b{args.bed_label}_buffered_open.data"
    input_path = case_dir / "in.restart_to_data"
    input_path.write_text(render_conversion_input(restart, closed_data), encoding="utf-8")
    with (case_dir / "conversion_stdout.log").open("w", encoding="utf-8") as stdout, (
        case_dir / "conversion_stderr.log"
    ).open("w", encoding="utf-8") as stderr:
        subprocess.run(
            [args.liggghts_bin, "-in", input_path.name],
            cwd=case_dir,
            stdout=stdout,
            stderr=stderr,
            check=True,
        )
    capture_end = args.bed_outlet + args.capture_length
    capture_data = case_dir / f"paper1_rescue_bed_b{args.bed_label}_capture.data"
    expand_data_xhi(closed_data, capture_data, args.bed_outlet, capture_end)
    physical_upper = {"x": capture_end, "y": 0.015, "z": 0.028}
    expand_data_bounds(capture_data, open_data, physical_upper, args.boundary_margin)
    validate_buffered_data(
        open_data,
        expected_atoms=10000,
        physical_upper=physical_upper,
        margin=args.boundary_margin,
    )
    print(f"Generated and validated: {open_data}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
