#!/usr/bin/env python3
"""Create a size-control DEM case at matched supplied fine-solid volume."""

from __future__ import annotations

import argparse
import math
import re
import shutil
from pathlib import Path

import yaml


TEXT_FILES = ("in.debris_injection", "run.sh")


def parse_args() -> argparse.Namespace:
    """Parse the source case and matched-volume control settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-case", required=True)
    parser.add_argument("--out-case", required=True)
    parser.add_argument("--reference-df-over-dp", type=float, required=True)
    parser.add_argument("--reference-count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20266375)
    parser.add_argument("--insert-every", type=int, default=10000)
    parser.add_argument("--case-name")
    parser.add_argument("--bed-data")
    return parser.parse_args()


def matched_count(
    reference_df_over_dp: float,
    reference_count: int,
    control_df_over_dp: float,
) -> int:
    """Return the integer count that preserves total spherical solid volume."""
    if reference_df_over_dp <= 0.0 or control_df_over_dp <= 0.0:
        raise ValueError("Particle-size ratios must be positive")
    if reference_count <= 0:
        raise ValueError("Reference particle count must be positive")
    exact = reference_count * (reference_df_over_dp / control_df_over_dp) ** 3
    rounded = int(round(exact))
    if not math.isclose(exact, rounded, rel_tol=0.0, abs_tol=1.0e-10):
        raise ValueError(
            f"Matched-volume count is non-integer ({exact}); choose compatible sizes/count"
        )
    return rounded


def replace_exact(text: str, pattern: str, replacement: str, label: str) -> str:
    """Replace exactly one required input fragment and reject ambiguous templates."""
    updated, count = re.subn(pattern, replacement, text, flags=re.MULTILINE)
    if count != 1:
        raise ValueError(f"Expected one {label} field, found {count}")
    return updated


def materialize_control(
    source_case: Path,
    out_case: Path,
    reference_df_over_dp: float,
    reference_count: int,
    seed: int,
    insert_every: int,
    case_name: str | None = None,
    bed_data: Path | None = None,
) -> dict[str, float | int | str]:
    """Create one clean case while preserving geometry, contacts, and run duration."""
    source_case = source_case.resolve()
    out_case = out_case.resolve()
    config_path = source_case / "debris.yaml"
    input_path = source_case / "in.debris_injection"
    if not config_path.is_file() or not input_path.is_file():
        raise FileNotFoundError("Source case requires debris.yaml and in.debris_injection")
    if out_case.exists():
        raise FileExistsError(f"Output case already exists: {out_case}")
    if seed <= 0 or insert_every <= 0:
        raise ValueError("Seed and insertion interval must be positive")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    control_ratio = float(config["df_over_dp"])
    control_count = matched_count(
        reference_df_over_dp, reference_count, control_ratio
    )
    source_count = int(config["debris_total_number"])
    source_rate = float(config["debris_injection_rate"])
    control_rate = source_rate * control_count / source_count
    source_name = str(config["case_name"])
    control_name = case_name or (
        f"paper1_clogging_df{str(control_ratio).replace('.', 'p')}"
        f"_ug0p5_n{control_count}_equal_solid_volume"
    )
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", control_name):
        raise ValueError("case_name must contain only filename-safe characters")
    resolved_bed_data = None if bed_data is None else bed_data.resolve()
    if resolved_bed_data is not None and not resolved_bed_data.is_file():
        raise FileNotFoundError(f"Bed data file does not exist: {resolved_bed_data}")

    out_case.mkdir(parents=True)
    config.update(
        {
            "debris_injection_rate": control_rate,
            "debris_total_number": control_count,
            "insertion_interval_steps": insert_every,
            "seed": seed,
            "case_name": control_name,
            "restart_prefix": control_name,
            "dump_file_all": f"{control_name}_all_*.dump",
            "dump_file_debris": f"{control_name}_type2_*.dump",
            "log_file": f"{control_name}.log",
            "restart_out": f"{control_name}.restart",
        }
    )
    if resolved_bed_data is not None:
        config["restart_file"] = str(resolved_bed_data)
    notes = dict(config.get("notes", {}))
    notes.update(
        {
            "evidence_role": "equal_solid_volume_size_control",
            "matched_reference_df_over_dp": reference_df_over_dp,
            "matched_reference_particle_count": reference_count,
            "volume_matching_relation": "N_control*(df_control)^3 = N_reference*(df_reference)^3",
            "bed_data_override": (
                None if resolved_bed_data is None else str(resolved_bed_data)
            ),
        }
    )
    config["notes"] = notes
    (out_case / "debris.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    for filename in TEXT_FILES:
        source = source_case / filename
        if not source.is_file():
            continue
        text = source.read_text(encoding="utf-8").replace(source_name, control_name)
        if filename == "in.debris_injection":
            text = replace_exact(
                text,
                r"^(variable\s+seed\s+equal\s+)\d+\s*$",
                rf"\g<1>{seed}",
                "seed",
            )
            text = replace_exact(
                text,
                r"(insert_every\s+)\d+",
                rf"\g<1>{insert_every}",
                "insert_every",
            )
            text = replace_exact(
                text,
                r"(nparticles\s+)\d+",
                rf"\g<1>{control_count}",
                "nparticles",
            )
            text = replace_exact(
                text,
                r"(particlerate\s+)[-+0-9.eE]+",
                rf"\g<1>{control_rate:.12g}",
                "particlerate",
            )
            if resolved_bed_data is not None:
                text = replace_exact(
                    text,
                    r"^(read_data\s+)\S+\s*$",
                    rf"\g<1>{resolved_bed_data}",
                    "read_data bed path",
                )
        (out_case / filename).write_text(text, encoding="utf-8")
    if (out_case / "run.sh").is_file():
        (out_case / "run.sh").chmod(0o755)

    for auxiliary in ("base.yaml", "particles.template"):
        source = source_case / auxiliary
        if source.is_file():
            shutil.copy2(source, out_case / auxiliary)

    return {
        "case_name": control_name,
        "reference_df_over_dp": reference_df_over_dp,
        "reference_count": reference_count,
        "control_df_over_dp": control_ratio,
        "control_count": control_count,
        "control_particle_rate_s": control_rate,
        "solid_volume_ratio_control_to_reference": (
            control_count * control_ratio**3
        ) / (reference_count * reference_df_over_dp**3),
        "bed_data": "" if resolved_bed_data is None else str(resolved_bed_data),
    }


def main() -> int:
    """Materialize the requested matched-volume control case."""
    args = parse_args()
    result = materialize_control(
        Path(args.source_case),
        Path(args.out_case),
        args.reference_df_over_dp,
        args.reference_count,
        args.seed,
        args.insert_every,
        case_name=args.case_name,
        bed_data=None if args.bed_data is None else Path(args.bed_data),
    )
    print(yaml.safe_dump(result, sort_keys=False), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
