#!/usr/bin/env python3
"""Select the formal or bounded terminal route from the benchmark manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "run_id",
    "case_dir",
    "bed_seed",
    "fine_particles",
    "restitution",
    "characteristic_velocity_m_s",
    "bed_mode",
}


def select_terminal_manifest(manifest: pd.DataFrame, comparison_mode: str) -> pd.DataFrame:
    """Return the cases required by one predeclared terminal interpretation.

    The formal route retains the full declared sensitivity matrix. The bounded
    route contains only the matched 6,000-particle dynamic/frozen pair used to
    quantify bed-treatment sensitivity at the common 3 s observation cap.
    """
    missing = REQUIRED_COLUMNS.difference(manifest.columns)
    if missing:
        raise ValueError(f"benchmark manifest lacks columns: {sorted(missing)}")
    if comparison_mode not in {"formal", "bounded"}:
        raise ValueError("comparison_mode must be formal or bounded")
    if manifest.empty or manifest["run_id"].duplicated().any():
        raise ValueError("benchmark manifest must be nonempty with unique run IDs")
    if manifest["case_dir"].astype(str).duplicated().any():
        raise ValueError("benchmark manifest case directories must be unique")

    if comparison_mode == "formal":
        selected = manifest.copy()
    else:
        selected = manifest[
            manifest["bed_seed"].eq(401)
            & manifest["fine_particles"].eq(6000)
            & np.isclose(manifest["restitution"], 0.5)
            & np.isclose(manifest["characteristic_velocity_m_s"], 1.0)
            & manifest["bed_mode"].isin(["frozen", "dynamic"])
        ].copy()
        if len(selected) != 2 or set(selected["bed_mode"]) != {"frozen", "dynamic"}:
            raise ValueError(
                "bounded route requires exactly one matched frozen/dynamic 6000-particle pair"
            )
    return selected.reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    """Parse source manifest, route and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--comparison-mode", choices=("formal", "bounded"), required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Write the selected route with the original manifest columns intact."""
    args = parse_args()
    selected = select_terminal_manifest(
        pd.read_csv(Path(args.manifest).resolve()), args.comparison_mode
    )
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(out, index=False)
    print(
        selected[["run_id", "fine_particles", "bed_mode"]].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
