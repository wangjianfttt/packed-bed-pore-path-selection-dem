#!/usr/bin/env python3
"""Create the matched 6,000-particle frozen/dynamic benchmark pair."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd


FORMAL_CASES = ((6000, "dynamic"), (6000, "frozen"))


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_materializer(path: Path):
    """Load the existing published-benchmark input generator."""
    spec = importlib.util.spec_from_file_location("published_materializer", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def case_run_id(sample_size: int, bed_mode: str) -> str:
    """Return the fixed run identifier for one formal comparison case."""
    suffix = "_dynamicbed" if bed_mode == "dynamic" else ""
    return f"kikuchi2015_disp_b401_n{sample_size}_e0p5_cv1p0{suffix}"


def materialize(
    config_path: Path,
    benchmark_root: Path,
    materializer,
) -> pd.DataFrame:
    """Write the matched bed-mode cases and their formal manifest."""
    config_path = config_path.resolve()
    benchmark_root = benchmark_root.resolve()
    config = materializer.load_config(config_path)
    bed_data = benchmark_root / "kikuchi2015_bed_b401/kikuchi2015_bed_b401.data"
    if not bed_data.is_file():
        raise FileNotFoundError(bed_data)

    release_seed = int(config["seeds"]["release"])
    rows: list[dict[str, object]] = []
    for sample_size, bed_mode in FORMAL_CASES:
        run_id = case_run_id(sample_size, bed_mode)
        case_dir = benchmark_root / run_id
        case_dir.mkdir(parents=True, exist_ok=True)
        expected_input = materializer.transport_input(
            config,
            bed_seed=401,
            release_seed=release_seed,
            sample_size=sample_size,
            restitution=0.5,
            characteristic_velocity=1.0,
            bed_mode=bed_mode,
            run_id=run_id,
        )
        input_path = case_dir / "in.dispersion"
        if input_path.exists() and input_path.read_text(encoding="utf-8") != expected_input:
            raise RuntimeError(f"Existing input differs from the formal definition: {input_path}")
        input_path.write_text(expected_input, encoding="utf-8")

        launcher = case_dir / "run_formal.sh"
        launcher.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "HERE=$(cd -- \"$(dirname -- \"${BASH_SOURCE[0]}\")\" && pwd)\n"
            "cd \"$HERE\"\n"
            "exec 9>.formal_benchmark.lock\n"
            "flock -n 9 || exit 75\n"
            "nice -n ${NICE_LEVEL:-15} mpirun -np ${NP:-3} "
            "${LIGGGHTS_BIN:?} -in in.dispersion "
            "> run_formal_stdout.log 2> run_formal_stderr.log\n",
            encoding="utf-8",
        )
        launcher.chmod(0o755)

        provenance = {
            "schema_version": 1,
            "formal_benchmark_eligible": True,
            "run_id": run_id,
            "bed_mode": bed_mode,
            "fine_particles": sample_size,
            "bed_seed": 401,
            "release_seed": release_seed,
            "restitution": 0.5,
            "characteristic_velocity_m_s": 1.0,
            "maximum_post_feed_observation_time_s": 3.0,
            "config_sha256": sha256(config_path),
            "bed_data_sha256": sha256(bed_data),
            "input_sha256": sha256(input_path),
            "scope": (
                "Matched N=6000 frozen/dynamic comparison for selecting the "
                "bed treatment of the 6,000/12,000/60,000 source-count series."
            ),
        }
        (case_dir / "FORMAL_BENCHMARK_PROVENANCE.json").write_text(
            json.dumps(provenance, indent=2), encoding="utf-8"
        )
        rows.append(
            {
                "run_id": run_id,
                "case_dir": str(case_dir),
                "bed_seed": 401,
                "release_seed": release_seed,
                "fine_particles": sample_size,
                "restitution": 0.5,
                "characteristic_velocity_m_s": 1.0,
                "bed_mode": bed_mode,
                "target_mass_rate_kg_s": float(config["feeding"]["mass_rate_kg_s"]),
                "formal_benchmark_eligible": True,
                "feed_z_min_m": materializer.feed_region_bounds(config, 401)[0],
                "feed_z_max_m": materializer.feed_region_bounds(config, 401)[1],
                "feed_clearance_above_realized_bed_m": materializer.feed_region_bounds(
                    config, 401
                )[2],
                "collector_mode": "open_lower_boundary",
                "open_collector": True,
                "counting_plane_m": float(config["geometry"]["counting_plane_m"]),
                "lower_boundary_m": float(config["geometry"]["domain_z_min_m"]),
            }
        )

    manifest = pd.DataFrame(rows)
    if manifest["run_id"].duplicated().any() or len(manifest) != 2:
        raise RuntimeError("The bed-mode benchmark must contain two unique cases")
    manifest.to_csv(benchmark_root / "benchmark_manifest_bed_mode_pair.csv", index=False)
    authority_path = benchmark_root / "AUTHORITATIVE_PUBLISHED_BENCHMARK.json"
    if authority_path.is_file():
        authority = json.loads(authority_path.read_text(encoding="utf-8"))
        authority.update(
            {
                "bed_mode_pair_case_count": 2,
                "bed_mode_pair_manifest": "benchmark_manifest_bed_mode_pair.csv",
                "primary_source_bed_mode": "pending_formal_6000_pair",
                "full_contingency_input_count": int(
                    authority.get("transport_case_count", 11)
                ),
                "sample_size_strategy": (
                    "Use the matched frozen/dynamic N=6000 profiles to select "
                    "the bed treatment; compare N=6000 and N=12000 with the "
                    "N=60000 source-count profile after route selection."
                ),
            }
        )
        authority_path.write_text(json.dumps(authority, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    """Parse command-line paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--benchmark-root", required=True)
    parser.add_argument(
        "--materializer",
        default=str(
            Path(__file__).with_name("materialize_published_dispersion_benchmark.py")
        ),
    )
    return parser.parse_args()


def main() -> int:
    """Generate the formal cases and print their manifest."""
    args = parse_args()
    manifest = materialize(
        Path(args.config),
        Path(args.benchmark_root),
        load_materializer(Path(args.materializer).resolve()),
    )
    print(manifest[["run_id", "fine_particles", "bed_mode"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
