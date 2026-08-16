#!/usr/bin/env python3
"""Create a short packed-bed preflight from one audited formal transport input."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_preflight(
    source_text: str,
    source_run_id: str,
    preflight_run_id: str,
    target_step: int = 200_000,
    fine_count: int = 10,
    output_interval: int = 20_000,
) -> str:
    """Return a reduced-duration input without changing its physical model."""
    if target_step <= 0 or fine_count <= 0 or output_interval <= 0:
        raise ValueError("target_step, fine_count, and output_interval must be positive")
    if target_step % output_interval:
        raise ValueError("target_step must be divisible by output_interval")
    required = (
        "thermo_modify lost ignore norm no",
        "# No wall_x1:",
        "fix freeze_bed bed freeze",
        "fix debris_drag all addforce",
        "fix insert_debris all insert/rate/region",
    )
    missing = [token for token in required if token not in source_text]
    if missing:
        raise ValueError(f"Source input is not an audited open-outlet case: {missing}")
    if "thermo_modify lost error norm no" in source_text:
        raise ValueError("Source input contains a conflicting lost-error policy")

    text = source_text.replace(source_run_id, preflight_run_id)
    text, n_count = re.subn(r"\bnparticles\s+\d+", f"nparticles {fine_count}", text)
    text, run_count = re.subn(r"(?m)^run\s+\d+\s*$", f"run {target_step}", text)
    text, thermo_count = re.subn(
        r"(?m)^thermo\s+\d+\s*$", f"thermo {output_interval}", text
    )
    text, restart_count = re.subn(
        r"(?m)^restart\s+\d+\s+", f"restart {target_step // 2} ", text
    )
    text, dump_count = re.subn(
        r"(?m)^(dump\s+(?:dump_all|dump_debris)\s+all\s+custom)\s+\d+\s+",
        rf"\1 {output_interval} ",
        text,
    )
    text = re.sub(
        rf"(?m)^write_dump all custom {re.escape(preflight_run_id)}_all_\d+\.dump ",
        f"write_dump all custom {preflight_run_id}_all_{target_step}.dump ",
        text,
    )
    text = re.sub(
        rf"(?m)^write_dump all custom {re.escape(preflight_run_id)}_type2_\d+\.dump ",
        f"write_dump all custom {preflight_run_id}_type2_{target_step}.dump ",
        text,
    )
    if (n_count, run_count, thermo_count, restart_count, dump_count) != (1, 1, 1, 1, 2):
        raise ValueError("Source input does not have the expected unique run/output controls")
    if text.count("thermo_modify lost ignore norm no") != 1:
        raise ValueError("Preflight must contain one open-boundary removal policy")
    return text


def parse_args() -> argparse.Namespace:
    """Parse source case and preflight output settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-case", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-id", default="packed_bed_open_outlet_preflight")
    parser.add_argument("--target-step", type=int, default=200_000)
    parser.add_argument("--fine-count", type=int, default=10)
    parser.add_argument("--output-interval", type=int, default=20_000)
    return parser.parse_args()


def main() -> int:
    """Write the preflight input, launcher, and provenance audit."""
    args = parse_args()
    source_case = Path(args.source_case).resolve()
    source_input = source_case / "in.debris_injection"
    if not source_input.is_file():
        raise FileNotFoundError(source_input)
    source_text = source_input.read_text(encoding="utf-8")
    match = re.search(r"(?m)^variable case_name string (\S+)\s*$", source_text)
    if match is None:
        raise ValueError("Source case does not declare case_name")

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rendered = build_preflight(
        source_text,
        match.group(1),
        args.run_id,
        args.target_step,
        args.fine_count,
        args.output_interval,
    )
    output_input = out / "in.preflight"
    output_input.write_text(rendered, encoding="utf-8")
    source_config = source_case / "debris.yaml"
    if not source_config.is_file():
        raise FileNotFoundError(source_config)
    config = yaml.safe_load(source_config.read_text(encoding="utf-8"))
    config.update(
        {
            "debris_total_number": args.fine_count,
            "simulation_time": args.target_step * 5.0e-10,
            "output_interval": args.output_interval,
            "restart_interval": args.target_step // 2,
            "case_name": args.run_id,
            "restart_prefix": args.run_id,
            "dump_file_all": f"{args.run_id}_all_*.dump",
            "dump_file_debris": f"{args.run_id}_type2_*.dump",
            "log_file": f"{args.run_id}.log",
            "restart_out": f"{args.run_id}.restart",
        }
    )
    config["notes"] = {
        "evidence_role": ["packed_bed_open_outlet_preflight"],
        "source_case": match.group(1),
        "physics_changed": False,
        "controls_reduced": ["target_step", "fine_count", "output_interval"],
    }
    (out / "debris.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    launcher = out / "run.sh"
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "BIN=${LIGGGHTS_BIN:-/home/wangjian/LIGGGHTS-INL-inl/src/lmp_mpi_ubuntu-22.04}\n"
        "NP=${NP:-3}\n"
        "mpirun -np \"$NP\" \"$BIN\" -in in.preflight > run_stdout.log 2> run_stderr.log\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    provenance = {
        "status": "materialized_not_run",
        "evidence_role": "packed_bed_open_outlet_preflight",
        "source_case": str(source_case),
        "source_input_sha256": sha256(source_input),
        "source_config_sha256": sha256(source_config),
        "preflight_input_sha256": sha256(output_input),
        "preflight_config_sha256": sha256(out / "debris.yaml"),
        "run_id": args.run_id,
        "target_step": args.target_step,
        "fine_count": args.fine_count,
        "output_interval": args.output_interval,
        "physics_changed": False,
        "controls_reduced": ["target_step", "fine_count", "output_interval"],
    }
    (out / "preflight_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(output_input)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
