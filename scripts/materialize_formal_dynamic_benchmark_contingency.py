#!/usr/bin/env python3
"""Materialize the formal dynamic-bed source-count contingency cases."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd


REQUIRED_ROUTE = "formal_dynamic_source_count_required"
FORMAL_COUNTS = (12000, 60000)


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_materializer(path: Path):
    """Load the audited published-benchmark materializer module."""
    spec = importlib.util.spec_from_file_location("published_materializer", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_dynamic_route(path: Path) -> dict[str, object]:
    """Read and validate a route decision authorizing formal dynamic cases."""
    decision = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(decision, dict):
        raise TypeError("Benchmark route decision must be a JSON object")
    if decision.get("status") != "selected" or decision.get("route") != REQUIRED_ROUTE:
        raise RuntimeError("Formal dynamic cases are not authorized by the route decision")
    counts = sorted(int(value) for value in decision.get("required_formal_dynamic_particle_counts", []))
    if counts != list(FORMAL_COUNTS):
        raise ValueError(f"Route decision must require particle counts {FORMAL_COUNTS}")
    return decision


def dynamic_row(
    config: dict,
    case_dir: Path,
    bed_seed: int,
    release_seed: int,
    sample_size: int,
    restitution: float,
    characteristic_velocity: float,
) -> dict[str, object]:
    """Return one manifest row for a formal dynamic-bed source-count case."""
    return {
        "run_id": case_dir.name,
        "case_dir": str(case_dir.resolve()),
        "bed_seed": bed_seed,
        "release_seed": release_seed,
        "fine_particles": sample_size,
        "restitution": restitution,
        "characteristic_velocity_m_s": characteristic_velocity,
        "bed_mode": "dynamic",
        "target_mass_rate_kg_s": float(config["feeding"]["mass_rate_kg_s"]),
        "request_rate_multiplier": float(config["feeding"].get("request_rate_multiplier", 1.0)),
        "feed_region_height_m": float(config["geometry"]["feed_z_max_m"])
        - float(config["geometry"]["feed_z_min_m"]),
        "collector_mode": "open_lower_boundary",
        "open_collector": bool(config["geometry"]["open_collector"]),
        "counting_plane_m": float(config["geometry"]["counting_plane_m"]),
        "lower_boundary_m": float(config["geometry"]["domain_z_min_m"]),
    }


def materialize_contingency(
    config_path: Path,
    benchmark_root: Path,
    route_path: Path,
    materializer,
) -> pd.DataFrame:
    """Create two authorized formal dynamic cases and a combined 13-case manifest."""
    config_path = config_path.resolve()
    benchmark_root = benchmark_root.resolve()
    route_path = route_path.resolve()
    decision = require_dynamic_route(route_path)
    config = materializer.load_config(config_path)
    manifest_path = benchmark_root / "benchmark_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    original = pd.read_csv(manifest_path)
    nominal = original[
        (original["bed_seed"] == 401)
        & (original["fine_particles"] == 6000)
        & (original["restitution"] == 0.5)
        & (original["characteristic_velocity_m_s"] == 1.0)
        & (original["bed_mode"] == "dynamic")
    ]
    if len(nominal) != 1:
        raise ValueError("Expected exactly one formal dynamic 6,000-particle baseline")

    bed_seed = 401
    release_seed = int(config["seeds"]["release"])
    restitution = 0.5
    characteristic_velocity = 1.0
    bed_data = benchmark_root / "kikuchi2015_bed_b401/kikuchi2015_bed_b401.data"
    if not bed_data.is_file():
        raise FileNotFoundError(bed_data)

    rows: list[dict[str, object]] = []
    for sample_size in FORMAL_COUNTS:
        run_id = (
            f"kikuchi2015_disp_b{bed_seed}_n{sample_size}_e0p5_cv1p0_dynamicbed"
        )
        case_dir = benchmark_root / run_id
        case_dir.mkdir(parents=True, exist_ok=True)
        input_path = case_dir / "in.dispersion"
        expected = materializer.transport_input(
            config,
            bed_seed=bed_seed,
            release_seed=release_seed,
            sample_size=sample_size,
            restitution=restitution,
            characteristic_velocity=characteristic_velocity,
            bed_mode="dynamic",
            run_id=run_id,
        )
        if input_path.exists() and input_path.read_text(encoding="utf-8") != expected:
            raise RuntimeError(f"Refusing to overwrite mismatched formal input: {input_path}")
        input_path.write_text(expected, encoding="utf-8")
        launcher = case_dir / "run.sh"
        launcher.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "HERE=$(cd -- \"$(dirname -- \"${BASH_SOURCE[0]}\")\" && pwd)\n"
            "cd \"$HERE\"\n"
            "exec 9>.formal_dynamic_source_count.lock\n"
            "flock -n 9 || exit 75\n"
            "mpirun -np ${NP:-3} ${LIGGGHTS_BIN:?} -in in.dispersion "
            "> run_stdout.log 2> run_stderr.log\n",
            encoding="utf-8",
        )
        launcher.chmod(0o755)
        provenance = {
            "schema_version": 1,
            "status": "formal_dynamic_source_count_prepared",
            "formal_benchmark_eligible": True,
            "run_id": run_id,
            "bed_mode": "dynamic",
            "fine_particles": sample_size,
            "route": decision["route"],
            "route_decision_path": str(route_path),
            "route_decision_sha256": sha256(route_path),
            "config_path": str(config_path),
            "config_sha256": sha256(config_path),
            "bed_data_path": str(bed_data.resolve()),
            "bed_data_sha256": sha256(bed_data),
            "input_sha256": sha256(input_path),
            "validation_boundary": (
                "Formal source-count convergence only; the earlier 3,000-particle "
                "dynamic scout remains monitoring-only."
            ),
        }
        (case_dir / "FORMAL_DYNAMIC_SOURCE_COUNT_PROVENANCE.json").write_text(
            json.dumps(provenance, indent=2), encoding="utf-8"
        )
        rows.append(
            dynamic_row(
                config,
                case_dir,
                bed_seed,
                release_seed,
                sample_size,
                restitution,
                characteristic_velocity,
            )
        )

    contingency = pd.concat([nominal.copy(), pd.DataFrame(rows)], ignore_index=True)
    contingency = contingency.sort_values("fine_particles").reset_index(drop=True)
    if contingency["fine_particles"].tolist() != [6000, 12000, 60000]:
        raise RuntimeError("Dynamic source-count series is incomplete")
    contingency.to_csv(
        benchmark_root / "dynamic_source_count_manifest.csv", index=False
    )
    combined = pd.concat([original, pd.DataFrame(rows)], ignore_index=True)
    if combined["run_id"].duplicated().any() or len(combined) != 13:
        raise RuntimeError("Selected-route manifest must contain 13 unique cases")
    combined.to_csv(
        benchmark_root / "benchmark_manifest_selected_route.csv", index=False
    )
    return contingency


def parse_args() -> argparse.Namespace:
    """Parse calibrated config, benchmark root and route decision paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--benchmark-root", required=True)
    parser.add_argument("--route-decision", required=True)
    parser.add_argument(
        "--materializer",
        default=str(
            Path(__file__).with_name("materialize_published_dispersion_benchmark.py")
        ),
    )
    return parser.parse_args()


def main() -> int:
    """Materialize the authorized contingency and print its manifest."""
    args = parse_args()
    manifest = materialize_contingency(
        Path(args.config),
        Path(args.benchmark_root),
        Path(args.route_decision),
        load_materializer(Path(args.materializer).resolve()),
    )
    print(manifest[["run_id", "fine_particles", "bed_mode"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
