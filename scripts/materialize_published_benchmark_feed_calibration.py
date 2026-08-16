#!/usr/bin/env python3
"""Materialize feed-rate calibration cases for the Kikuchi benchmark."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import pandas as pd
import yaml


def label(value: float) -> str:
    """Return a compact filesystem-safe numeric label."""
    return f"{value:g}".replace(".", "p")


def transform_input(
    source: str,
    source_run_id: str,
    run_id: str,
    rate_multiplier: float,
    feed_height_m: float,
    run_steps: int,
) -> tuple[str, float]:
    """Change run identity, source rate, source height, and calibration duration."""
    if rate_multiplier <= 0.0 or feed_height_m <= 0.0 or run_steps <= 0:
        raise ValueError("rate_multiplier, feed_height_m and run_steps must be positive")
    rate_match = re.search(r"(?m)(particlerate\s+)([-+0-9.eE]+)(\s+insert_every)", source)
    if rate_match is None:
        raise ValueError("Missing particlerate in source input")
    region_pattern = (
        r"(?m)^(region feed cylinder z\s+[-+0-9.eE]+\s+[-+0-9.eE]+\s+"
        r"[-+0-9.eE]+\s+)([-+0-9.eE]+)(\s+)([-+0-9.eE]+)(\s+units box\s*)$"
    )
    region_match = re.search(region_pattern, source)
    if region_match is None:
        raise ValueError("Missing cylindrical feed region in source input")
    feed_z_min = float(region_match.group(2))
    source_rate = float(rate_match.group(2))
    output = source.replace(source_run_id, run_id)
    output, rate_count = re.subn(
        r"(?m)(particlerate\s+)([-+0-9.eE]+)(\s+insert_every)",
        lambda match: f"{match.group(1)}{source_rate * rate_multiplier:.12g}{match.group(3)}",
        output,
        count=1,
    )
    output, region_count = re.subn(
        region_pattern,
        lambda match: (
            f"{match.group(1)}{feed_z_min:.12g}{match.group(3)}"
            f"{feed_z_min + feed_height_m:.12g}{match.group(5)}"
        ),
        output,
        count=1,
    )
    output, run_count = re.subn(r"(?m)^run\s+\d+\s*$", "", output)
    marker = re.search(r"(?m)^write_dump\s", output)
    if marker is None:
        raise ValueError("Missing write_dump marker in source input")
    output = output[: marker.start()] + f"run {run_steps}\n" + output[marker.start() :]
    if rate_count != 1 or region_count != 1 or run_count < 1:
        raise ValueError("Expected one source rate, one feed region, and at least one run")
    return output, source_rate


def materialize(source_dir: Path, config: dict, out: Path) -> pd.DataFrame:
    """Write matched calibration cases and a machine-readable manifest."""
    source_run_id = str(config["source_run_id"])
    source_input = (source_dir / "in.dispersion").read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    radius = float(config["fine_particle_radius_m"])
    density = float(config["fine_particle_density_kg_m3"])
    particle_mass = 4.0 * math.pi * radius**3 * density / 3.0
    bed_name = "kikuchi2015_bed_b401"
    bed_source = source_dir.parent / bed_name / f"{bed_name}.data"
    if not bed_source.is_file():
        raise FileNotFoundError(bed_source)
    bed_target_dir = out / bed_name
    bed_target_dir.mkdir(parents=True, exist_ok=True)
    (bed_target_dir / bed_source.name).write_bytes(bed_source.read_bytes())
    rows = []
    for multiplier_value in config["request_rate_multipliers"]:
        for height_value in config["feed_region_heights_m"]:
            multiplier = float(multiplier_value)
            feed_height_m = float(height_value)
            run_id = (
                f"kikuchi2015_feedcal_m{label(multiplier)}_"
                f"h{label(feed_height_m * 1000.0)}mm"
            )
            case_dir = out / run_id
            case_dir.mkdir(parents=True, exist_ok=True)
            transformed, source_rate = transform_input(
                source_input,
                source_run_id,
                run_id,
                multiplier,
                feed_height_m,
                int(config["run_steps"]),
            )
            (case_dir / "in.dispersion").write_text(transformed, encoding="utf-8")
            launcher = case_dir / "run.sh"
            launcher.write_text(
                "#!/usr/bin/env bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"\n"
                "mpirun -np ${NP:-3} ${LIGGGHTS_BIN:?} -in in.dispersion "
                "> run_stdout.log 2> run_stderr.log\n",
                encoding="utf-8",
            )
            launcher.chmod(0o755)
            rows.append(
                {
                    "run_id": run_id,
                    "rate_multiplier": multiplier,
                    "feed_region_height_m": feed_height_m,
                    "requested_particle_rate_s": source_rate * multiplier,
                    "requested_mass_rate_kg_s": source_rate * multiplier * particle_mass,
                    "target_mass_rate_kg_s": float(config["target_mass_rate_kg_s"]),
                    "run_steps": int(config["run_steps"]),
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "feed_calibration_manifest.csv", index=False)
    return frame


def parse_args() -> argparse.Namespace:
    """Parse source, configuration, and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main() -> int:
    """Materialize configured feed-rate calibration cases."""
    args = parse_args()
    frame = materialize(
        Path(args.source_dir).resolve(),
        yaml.safe_load(Path(args.config).read_text(encoding="utf-8")),
        Path(args.out).resolve(),
    )
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
