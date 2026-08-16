#!/usr/bin/env python3
"""Materialize an isolated dynamic-bed scout for benchmark contingency planning."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


RUN_ID = "kikuchi2015_monitoring_dynamic_scout_b401_n3000_e0p5_cv1p0"


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_materializer(path: Path):
    """Load the audited published-benchmark materializer module."""
    spec = importlib.util.spec_from_file_location("published_materializer", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def materialize_scout(config_path: Path, benchmark_root: Path, materializer) -> Path:
    """Write one nonformal dynamic-bed scout beside the benchmark cases."""
    config_path = config_path.resolve()
    benchmark_root = benchmark_root.resolve()
    config = materializer.load_config(config_path)
    bed_seed = int(config["seeds"]["bed"][0])
    release_seed = int(config["seeds"]["release"])
    if bed_seed != 401:
        raise ValueError("The monitoring scout is bound to the nominal b401 bed")
    bed_data = benchmark_root / "kikuchi2015_bed_b401/kikuchi2015_bed_b401.data"
    if not bed_data.exists():
        raise FileNotFoundError(bed_data)

    case_dir = benchmark_root / RUN_ID
    case_dir.mkdir(parents=True, exist_ok=True)
    input_path = case_dir / "in.dispersion"
    input_text = materializer.transport_input(
        config,
        bed_seed=bed_seed,
        release_seed=release_seed,
        sample_size=3000,
        restitution=0.5,
        characteristic_velocity=1.0,
        bed_mode="dynamic",
        run_id=RUN_ID,
    )
    if "fix integrate all nve/sphere" not in input_text or "fix freeze_bed" in input_text:
        raise RuntimeError("Generated scout is not a dynamic-bed calculation")
    input_path.write_text(input_text, encoding="utf-8")

    launcher = case_dir / "run.sh"
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "HERE=$(cd -- \"$(dirname -- \"${BASH_SOURCE[0]}\")\" && pwd)\n"
        "cd \"$HERE\"\n"
        "exec 9>.monitoring_dynamic_scout.lock\n"
        "flock -n 9 || exit 75\n"
        "echo $$ > monitoring_dynamic_scout.pid\n"
        "nice -n 10 mpirun -np ${NP:-3} ${LIGGGHTS_BIN:?} -in in.dispersion "
        "> run_stdout.log 2> run_stderr.log\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)

    provenance = {
        "schema_version": 1,
        "status": "monitoring_only",
        "run_id": RUN_ID,
        "formal_benchmark_eligible": False,
        "purpose": (
            "test whether frozen-bed arrest explains incomplete terminal collection; "
            "cannot replace the formal 60,000-particle source-count comparison"
        ),
        "bed_seed": bed_seed,
        "release_seed": release_seed,
        "fine_particles": 3000,
        "bed_mode": "dynamic",
        "restitution": 0.5,
        "characteristic_velocity_m_s": 1.0,
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "bed_data_path": str(bed_data.resolve()),
        "bed_data_sha256": sha256(bed_data),
        "input_sha256": sha256(input_path),
        "formal_glob_excluded": not RUN_ID.startswith("kikuchi2015_disp_"),
    }
    (case_dir / "MONITORING_ONLY_PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    return case_dir


def parse_args() -> argparse.Namespace:
    """Parse calibrated config, benchmark root and materializer path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--benchmark-root", required=True)
    parser.add_argument(
        "--materializer",
        default=str(Path(__file__).with_name("materialize_published_dispersion_benchmark.py")),
    )
    return parser.parse_args()


def main() -> int:
    """Materialize the isolated scout and print its path."""
    args = parse_args()
    case_dir = materialize_scout(
        Path(args.config),
        Path(args.benchmark_root),
        load_materializer(Path(args.materializer).resolve()),
    )
    print(case_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
