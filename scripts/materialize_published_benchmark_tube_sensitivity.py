#!/usr/bin/env python3
"""Create matched short source-flight cases with and without a finite tube wall."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_materializer(path: Path):
    """Import the shared published-benchmark materializer."""

    spec = importlib.util.spec_from_file_location("published_materializer_tube", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def open_cylinder_stl(
    *, radius_m: float, z_min_m: float, z_max_m: float, segments: int = 64
) -> str:
    """Return an ASCII STL for the side surface of a finite open cylinder."""

    if radius_m <= 0.0 or z_max_m <= z_min_m or segments < 12:
        raise ValueError("Invalid finite-cylinder geometry")
    lines = ["solid source_tube"]
    for index in range(segments):
        a0 = 2.0 * math.pi * index / segments
        a1 = 2.0 * math.pi * (index + 1) / segments
        p00 = (radius_m * math.cos(a0), radius_m * math.sin(a0), z_min_m)
        p01 = (radius_m * math.cos(a1), radius_m * math.sin(a1), z_min_m)
        p10 = (radius_m * math.cos(a0), radius_m * math.sin(a0), z_max_m)
        p11 = (radius_m * math.cos(a1), radius_m * math.sin(a1), z_max_m)
        amid = 0.5 * (a0 + a1)
        normal = (-math.cos(amid), -math.sin(amid), 0.0)
        for triangle in ((p00, p11, p01), (p00, p10, p11)):
            lines.append(
                "  facet normal " + " ".join(f"{value:.12g}" for value in normal)
            )
            lines.append("    outer loop")
            lines.extend(
                "      vertex " + " ".join(f"{value:.12g}" for value in vertex)
                for vertex in triangle
            )
            lines.extend(("    endloop", "  endfacet"))
    lines.append("endsolid source_tube")
    return "\n".join(lines) + "\n"


def add_tube_wall(input_text: str, mesh_name: str = "source_tube.stl") -> str:
    """Insert one type-2-only finite mesh wall into a benchmark input."""

    anchor = "fix side all wall/gran model hooke tangential history rolling_friction cdt primitive"
    lines = input_text.splitlines()
    indices = [index for index, line in enumerate(lines) if line.startswith(anchor)]
    if len(indices) != 1:
        raise ValueError("Expected exactly one cylindrical bed-wall anchor")
    insertion = [
        f"fix source_tube_mesh all mesh/surface file {mesh_name} type 1",
        (
            "fix source_tube_wall fine wall/gran model hooke tangential history "
            "rolling_friction cdt mesh n_meshes 1 meshes source_tube_mesh"
        ),
    ]
    lines[indices[0] + 1 : indices[0] + 1] = insertion
    return "\n".join(lines) + "\n"


def materialize(
    *,
    config_path: Path,
    benchmark_root: Path,
    materializer,
    particle_count: int = 300,
) -> pd.DataFrame:
    """Write matched no-wall and finite-tube source-flight cases."""

    if particle_count <= 0:
        raise ValueError("particle_count must be positive")
    config = materializer.load_config(config_path.resolve())
    config = copy.deepcopy(config)
    config["integration"]["post_feed_time_s"] = 0.08
    # Keep thermo output commensurate with check/timestep/gran every 100,000 steps.
    config["integration"]["dump_interval_s"] = 0.001
    benchmark_root = benchmark_root.resolve()
    bed_data = benchmark_root / "kikuchi2015_bed_b401/kikuchi2015_bed_b401.data"
    if not bed_data.is_file():
        raise FileNotFoundError(bed_data)
    z_min, z_max, clearance = materializer.feed_region_bounds(config, 401)
    tube_radius = float(config["geometry"]["source_plastic_tube_inner_diameter_m"]) / 2.0
    source_exit_plane = z_min - float(config["particles"]["fine_diameter_m"]) / 2.0
    rows: list[dict[str, object]] = []
    for mode in ("no_tube_wall", "finite_tube_wall"):
        run_id = f"kikuchi2015_sourceflight_n{particle_count}_{mode}"
        case_dir = benchmark_root / run_id
        case_dir.mkdir(parents=True, exist_ok=True)
        text = materializer.transport_input(
            config,
            bed_seed=401,
            release_seed=int(config["seeds"]["release"]),
            sample_size=particle_count,
            restitution=0.5,
            characteristic_velocity=1.0,
            bed_mode="frozen",
            run_id=run_id,
        )
        mesh_path: Path | None = None
        if mode == "finite_tube_wall":
            mesh_path = case_dir / "source_tube.stl"
            mesh_path.write_text(
                open_cylinder_stl(
                    radius_m=tube_radius,
                    z_min_m=z_min,
                    z_max_m=z_max,
                ),
                encoding="ascii",
            )
            text = add_tube_wall(text, mesh_path.name)
        input_path = case_dir / "in.source_flight"
        input_path.write_text(text, encoding="utf-8")
        launcher = case_dir / "run.sh"
        launcher.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "HERE=$(cd -- \"$(dirname -- \"${BASH_SOURCE[0]}\")\" && pwd)\n"
            "cd \"$HERE\"\n"
            "exec 9>.source_flight.lock\n"
            "flock -n 9 || exit 75\n"
            "nice -n ${NICE_LEVEL:-19} mpirun -np ${NP:-3} "
            "${LIGGGHTS_BIN:?} -in in.source_flight "
            "> run_stdout.log 2> run_stderr.log\n",
            encoding="utf-8",
        )
        launcher.chmod(0o755)
        rows.append(
            {
                "run_id": run_id,
                "case_dir": str(case_dir),
                "mode": mode,
                "particle_count": particle_count,
                "feed_radius_m": float(config["geometry"]["feed_radius_m"]),
                "tube_inner_radius_m": tube_radius,
                "feed_z_min_m": z_min,
                "feed_z_max_m": z_max,
                "source_exit_plane_m": source_exit_plane,
                "clearance_above_realized_bed_m": clearance,
                "input_sha256": sha256(input_path),
                "mesh_sha256": "" if mesh_path is None else sha256(mesh_path),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(benchmark_root / "source_flight_tube_sensitivity_manifest.csv", index=False)
    (benchmark_root / "SOURCE_FLIGHT_SCOPE.json").write_text(
        json.dumps(
            {
                "status": "designed",
                "purpose": "Bound the effect of the reported finite tube wall on particles leaving the numerical source region.",
                "source_exit_plane_m": source_exit_plane,
                "interpretation_scope": "This matched pair isolates source-flight geometry and does not validate packed-bed radial dispersion.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    """Parse source-flight case-generation arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--benchmark-root", required=True)
    parser.add_argument("--particle-count", type=int, default=300)
    parser.add_argument(
        "--materializer",
        default=str(Path(__file__).with_name("materialize_published_dispersion_benchmark.py")),
    )
    return parser.parse_args()


def main() -> int:
    """Materialize the matched source-flight pair."""

    args = parse_args()
    manifest = materialize(
        config_path=Path(args.config),
        benchmark_root=Path(args.benchmark_root),
        materializer=load_materializer(Path(args.materializer).resolve()),
        particle_count=args.particle_count,
    )
    print(manifest[["run_id", "mode", "source_exit_plane_m"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
