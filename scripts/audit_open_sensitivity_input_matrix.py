#!/usr/bin/env python3
"""Audit open-outlet geometry and final-state controls in all sensitivity inputs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


BRANCHES = {
    "finite_re_drag_sensitivity": (3, "frozen"),
    "vector_stokes_drag_sensitivity": (3, "frozen"),
    "geometric_clogging_branch": (5, "frozen"),
    "dynamic_bed_sensitivity": (3, "dynamic"),
}
BRANCH_ALIASES = {
    "geometric_clogging_corrected_branch": (5, "frozen"),
}


def outlet_wall_groups(text: str) -> list[str]:
    """Return groups of walls located at the physical outlet plane."""
    groups = []
    for line in text.splitlines():
        fields = line.split()
        if (
            len(fields) >= 8
            and fields[0] == "fix"
            and "wall/gran" in fields
            and "xplane" in fields
        ):
            coordinate = float(fields[fields.index("xplane") + 1])
            if abs(coordinate - 0.045) <= 1.0e-12:
                groups.append(fields[2])
    return groups


def audit_branch(rescue_root: Path, branch: str) -> list[dict[str, object]]:
    """Return strict per-input audit records for one declared branch."""
    expected_count, mode = (BRANCHES | BRANCH_ALIASES)[branch]
    paths = sorted((rescue_root / branch).glob("*/in.debris_injection"))
    if len(paths) != expected_count:
        raise ValueError(f"{branch}: found {len(paths)} inputs, expected {expected_count}")
    rows = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        groups = outlet_wall_groups(text)
        wall_count = len(re.findall(r"(?m)^fix wall_.* limitForce on\s*$", text))
        run_steps = [int(value) for value in re.findall(r"(?m)^run\s+(\d+)\s*$", text)]
        final_dump_steps = [
            int(value)
            for value in re.findall(
                r"(?m)^write_dump all custom .*_(?:all|type2)_(\d+)\.dump ",
                text,
            )
        ]
        expected_groups = [] if mode == "frozen" else ["bed"]
        geometric_plenum = branch in {
            "geometric_clogging_branch",
            "geometric_clogging_corrected_branch",
        }
        checks = {
            "one_open_loss_policy": text.count("thermo_modify lost ignore norm no") == 1,
            "no_closed_loss_policy": "thermo_modify lost error norm no" not in text,
            "fine_particle_open_outlet": groups == expected_groups,
            "limited_wall_count": wall_count
            == (6 if geometric_plenum or mode == "dynamic" else 5),
            "exact_final_all_and_type2": len(
                re.findall(
                    r"(?m)^write_dump all custom .*_(?:all|type2)_\d+\.dump ",
                    text,
                )
            )
            == 2,
            "one_run_command": len(re.findall(r"(?m)^run\s+\d+\s*$", text)) == 1,
            "final_dump_steps_match_run": bool(
                len(run_steps) == 1
                and len(final_dump_steps) == 2
                and all(step == run_steps[0] for step in final_dump_steps)
            ),
            "bed_control_matches_mode": (
                "fix freeze_bed bed freeze" in text
                if mode == "frozen"
                else (
                    "fix freeze_bed" not in text
                    and "neigh_modify exclude group bed bed" not in text
                    and "fix wall_x1_bed bed wall/gran" in text
                )
            ),
            "upstream_release_geometry": (
                (
                    "change_box all x final -0.006 0.05 units box" in text
                    and "fix wall_xlow all wall/gran" in text
                    and "xplane -0.006 limitForce on" in text
                    and "fix wall_x0 bed wall/gran" in text
                    and "region debris_inlet block -0.0055 -0.0015" in text
                )
                if geometric_plenum
                else True
            ),
        }
        rows.append(
            {
                "branch": branch,
                "run_id": path.parent.name,
                "bed_mode": mode,
                "outlet_wall_groups": ";".join(groups),
                "limited_wall_count_observed": wall_count,
                "run_steps": run_steps[0] if len(run_steps) == 1 else None,
                "final_dump_steps": ";".join(map(str, final_dump_steps)),
                **checks,
                "passed": all(checks.values()),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    """Parse rescue root, optional branch filters, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescue-root", required=True)
    parser.add_argument(
        "--include",
        action="append",
        choices=sorted(BRANCHES | BRANCH_ALIASES),
        help="Audit only the named branch; repeat as needed. Default: all branches.",
    )
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write CSV/JSON evidence and fail unless every selected input passes."""
    args = parse_args()
    rescue_root = Path(args.rescue_root).resolve()
    selected = args.include or list(BRANCHES)
    rows = [
        row
        for branch in selected
        for row in audit_branch(rescue_root, branch)
    ]
    frame = pd.DataFrame(rows)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    summary = {
        "schema_version": 1,
        "branches": selected,
        "case_count": len(frame),
        "passed_count": int(frame["passed"].sum()),
        "all_selected_inputs_passed": bool(frame["passed"].all()),
        "cases": frame.replace({float("nan"): None}).to_dict(orient="records"),
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "cases"}, indent=2))
    return 0 if summary["all_selected_inputs_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
