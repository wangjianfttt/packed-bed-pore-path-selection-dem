#!/usr/bin/env python3
"""Materialize the Kikuchi-2015 packed-bed dispersion benchmark cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    """Parse benchmark configuration and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Benchmark YAML configuration.")
    parser.add_argument("--out", required=True, help="Directory for generated LIGGGHTS cases.")
    parser.add_argument(
        "--reuse-bed-root",
        help=(
            "Optional accepted benchmark root containing the three completed bed "
            "directories. The output reuses those beds instead of regenerating them."
        ),
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    """Load and minimally validate the benchmark YAML."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = {"source", "geometry", "particles", "contact", "integration", "feeding", "seeds"}
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Missing benchmark sections: {sorted(missing)}")
    geometry = config["geometry"]
    if not bool(geometry.get("open_collector", False)):
        raise ValueError("Published benchmark requires geometry.open_collector=true")
    if float(geometry.get("counting_plane_m", float("nan"))) != 0.0:
        raise ValueError("Published benchmark counting plane must be z=0")
    if float(geometry["domain_z_min_m"]) >= 0.0:
        raise ValueError("Open collector requires a downstream domain below z=0")
    return config


def rayleigh_time(diameter_m: float, density: float, youngs: float, poisson: float) -> float:
    """Return the spherical-particle Rayleigh time used for the time-step audit."""
    shear = youngs / (2.0 * (1.0 + poisson))
    return math.pi * diameter_m / 2.0 * math.sqrt(density / shear) / (0.1631 * poisson + 0.8766)


def rolling_model_name(config: dict) -> str:
    """Return the explicitly selected rolling model without a hidden default."""
    if "rolling_model" not in config["contact"]:
        raise ValueError(
            "contact.rolling_model must be explicit; use 'kikuchi' for the "
            "source-equation benchmark"
        )
    name = str(config["contact"]["rolling_model"])
    if name not in {"cdt", "kikuchi"}:
        raise ValueError(f"Unsupported rolling model: {name}")
    return name


def contact_block(
    config: dict, restitution: float, characteristic_velocity: float | None = None
) -> str:
    """Return common two-type material properties and contact style."""
    contact = config["contact"]
    youngs = float(contact["youngs_modulus_pa"])
    poisson = float(contact["poisson_ratio"])
    friction = float(contact["friction"])
    rolling = float(contact["rolling_friction"])
    rolling_model = rolling_model_name(config)
    if characteristic_velocity is None:
        characteristic_velocity = float(contact["characteristic_velocity_m_s"])
    return f"""fix mat_young all property/global youngsModulus peratomtype {youngs:.12g} {youngs:.12g}
fix mat_poisson all property/global poissonsRatio peratomtype {poisson:.12g} {poisson:.12g}
fix mat_rest all property/global coefficientRestitution peratomtypepair 2 {restitution:.12g} {restitution:.12g} {restitution:.12g} {restitution:.12g}
fix mat_friction all property/global coefficientFriction peratomtypepair 2 {friction:.12g} {friction:.12g} {friction:.12g} {friction:.12g}
fix mat_rolling all property/global coefficientRollingFriction peratomtypepair 2 {rolling:.12g} {rolling:.12g} {rolling:.12g} {rolling:.12g}
fix mat_characteristic_velocity all property/global characteristicVelocity scalar {characteristic_velocity:.12g}
pair_style gran model hooke tangential history rolling_friction {rolling_model}
    pair_coeff * *"""


def feed_region_bounds(config: dict, bed_seed: int) -> tuple[float, float, float]:
    """Return case-specific feed bounds and clearance above the realized bed top."""

    geometry = config["geometry"]
    bed_tops = geometry.get("bed_top_by_seed_m")
    if not isinstance(bed_tops, dict) or str(bed_seed) not in bed_tops:
        raise ValueError(f"Missing realized bed top for benchmark seed {bed_seed}")
    bed_top = float(bed_tops[str(bed_seed)])
    clearance = float(geometry["source_outlet_clearance_m"])
    height = float(geometry["feed_region_height_m"])
    if bed_top <= 0.0 or clearance <= 0.0 or height <= 0.0:
        raise ValueError("Bed top, source clearance, and feed-region height must be positive")
    z_min = bed_top + clearance
    z_max = z_min + height
    if z_max >= float(geometry["domain_z_max_m"]):
        raise ValueError("Case-specific feed region extends beyond the data-box top")
    return z_min, z_max, clearance


def bed_input(config: dict, seed: int, run_id: str) -> str:
    """Return a bed-generation input matching the published cold-model scale."""
    geometry = config["geometry"]
    particles = config["particles"]
    integration = config["integration"]
    radius = float(geometry["cylinder_radius_m"])
    zmin = float(geometry["domain_z_min_m"])
    zmax = float(geometry["domain_z_max_m"])
    bed_radius = float(particles["bed_diameter_m"]) / 2.0
    dt = float(integration["bed_dt_s"])
    steps = int(round(float(integration["bed_settle_time_s"]) / dt))
    checkpoint_every = max(
        1, int(round(float(integration["checkpoint_interval_s"]) / dt))
    )
    restitution = float(config["contact"]["restitution_values"][1])
    rolling_model = rolling_model_name(config)
    return f"""# Published packed-bed dispersion benchmark: bed seed {seed}
atom_style granular
atom_modify map array
boundary f f f
newton off
communicate mode single vel yes
units si
hard_particles yes
region domain block {-radius:.12g} {radius:.12g} {-radius:.12g} {radius:.12g} {zmin:.12g} {zmax:.12g} units box
create_box 2 domain
neighbor 0.001 bin
neigh_modify delay 0
{contact_block(config, restitution)}
fix side all wall/gran model hooke tangential history rolling_friction {rolling_model} primitive type 1 zcylinder {radius:.12g} 0.0 0.0
fix support all wall/gran model hooke tangential history rolling_friction {rolling_model} primitive type 1 zplane 0.0
fix gravity all gravity 9.81 vector 0.0 0.0 -1.0
region insertion cylinder z 0.0 0.0 {radius - bed_radius:.12g} 0.12 0.145 units box
fix bed_template all particletemplate/sphere {seed * 1000 + 17} atom_type 1 density constant {float(particles['density_kg_m3']):.12g} radius constant {bed_radius:.12g}
fix bed_distribution all particledistribution/discrete {seed * 1000 + 29} 1 bed_template 1.0
fix insert_bed all insert/rate/region seed {seed * 1000 + 43} distributiontemplate bed_distribution nparticles {int(particles['bed_number'])} particlerate 1000 insert_every 5000 overlapcheck yes all_in yes vel constant 0.0 0.0 -0.1 region insertion ntry_mc 100000
fix integrate all nve/sphere
timestep {dt:.12g}
fix timestep_audit all check/timestep/gran 10000 0.1 0.1
thermo_style custom step atoms ke f_timestep_audit[1] f_timestep_audit[2]
thermo 100000
thermo_modify lost error norm no
dump bed_trajectory all custom 100000 {run_id}_bed_*.dump id type x y z vx vy vz radius
dump_modify bed_trajectory sort id
restart {checkpoint_every} {run_id}_checkpoint_a.restart {run_id}_checkpoint_b.restart
run 1
run {steps}
write_data {run_id}.data
write_restart {run_id}.restart
"""


def transport_input(
    config: dict,
    bed_seed: int,
    release_seed: int,
    sample_size: int,
    restitution: float,
    characteristic_velocity: float,
    bed_mode: str,
    run_id: str,
) -> str:
    """Return one gravity-fed fine-particle transport benchmark input."""
    if bed_mode not in {"frozen", "dynamic"}:
        raise ValueError(f"Unsupported benchmark bed mode: {bed_mode}")
    geometry = config["geometry"]
    particles = config["particles"]
    integration = config["integration"]
    feeding = config["feeding"]
    feed_z_min, feed_z_max, feed_clearance = feed_region_bounds(config, bed_seed)
    radius = float(geometry["cylinder_radius_m"])
    fine_radius = float(particles["fine_diameter_m"]) / 2.0
    density = float(particles["density_kg_m3"])
    particle_mass = 4.0 / 3.0 * math.pi * fine_radius**3 * density
    request_rate_multiplier = float(feeding.get("request_rate_multiplier", 1.0))
    if request_rate_multiplier <= 0.0:
        raise ValueError("feeding.request_rate_multiplier must be positive")
    particle_rate = (
        float(feeding["mass_rate_kg_s"]) * request_rate_multiplier / particle_mass
    )
    dt = float(integration["transport_dt_s"])
    feed_time = sample_size / particle_rate
    total_time = feed_time + float(integration["post_feed_time_s"])
    steps = int(math.ceil(total_time / dt))
    dump_every = max(1, int(round(float(integration["dump_interval_s"]) / dt)))
    checkpoint_every = max(
        1, int(round(float(integration["checkpoint_interval_s"]) / dt))
    )
    insert_every = max(1, int(round(1.0e-4 / dt)))
    bed_id = f"kikuchi2015_bed_b{bed_seed}"
    rolling_model = rolling_model_name(config)
    if bed_mode == "frozen":
        bed_dynamics = f"""# Frozen-bed reproduction used by the main benchmark matrix.
neigh_modify exclude group bed bed
fix freeze_bed bed freeze
fix support bed wall/gran model hooke tangential history rolling_friction {rolling_model} primitive type 1 zplane 0.0
fix integrate fine nve/sphere"""
    else:
        bed_dynamics = f"""# Matched dynamic-bed sensitivity; all contact pairs remain active.
# The support acts only on bed particles so that fines can cross the outlet.
fix support bed wall/gran model hooke tangential history rolling_friction {rolling_model} primitive type 1 zplane 0.0
fix integrate all nve/sphere"""
    return f"""# Kikuchi-2015 gravity-fed dispersion benchmark
atom_style granular
atom_modify map array
boundary f f f
newton off
communicate mode single vel yes
units si
hard_particles yes
read_data ../{bed_id}/{bed_id}.data
reset_timestep 0
neighbor 0.001 bin
neigh_modify delay 0
{contact_block(config, restitution, characteristic_velocity)}
group bed type 1
group fine type 2
fix side all wall/gran model hooke tangential history rolling_friction {rolling_model} primitive type 1 zcylinder {radius:.12g} 0.0 0.0
{bed_dynamics}
# Open collector: particles are counted at z=0 and then leave through the
# nonperiodic lower data-box boundary. No rebound wall acts on collected fines.
fix gravity all gravity 9.81 vector 0.0 0.0 -1.0
    # The lower feed bound follows the realized bed top so that the source-
    # reported tube-outlet clearance is retained for every packing realization.
    region feed cylinder z 0.0 0.0 {float(geometry['feed_radius_m']):.12g} {feed_z_min:.12g} {feed_z_max:.12g} units box
fix fine_template all particletemplate/sphere {release_seed * 1000 + sample_size + 17} atom_type 2 density constant {density:.12g} radius constant {fine_radius:.12g}
fix fine_distribution all particledistribution/discrete {release_seed * 1000 + sample_size + 29} 1 fine_template 1.0
fix insert_fine fine insert/rate/region seed {release_seed * 1000 + sample_size + 43} distributiontemplate fine_distribution nparticles {sample_size} particlerate {particle_rate:.12g} insert_every {insert_every} overlapcheck yes all_in yes vel constant 0.0 0.0 0.0 region feed ntry_mc 100000
timestep {dt:.12g}
fix timestep_audit all check/timestep/gran 100000 0.1 0.1
thermo_style custom step atoms ke f_timestep_audit[1] f_timestep_audit[2]
thermo {dump_every}
thermo_modify lost ignore norm no
dump trajectory fine custom {dump_every} {run_id}_fine_*.dump id type x y z vx vy vz radius
dump_modify trajectory sort id
restart {checkpoint_every} {run_id}_checkpoint_a.restart {run_id}_checkpoint_b.restart
run 1
run {steps}
write_dump fine custom {run_id}_fine_final.dump id type x y z vx vy vz radius modify sort id
write_restart {run_id}.restart
"""


def write_if_consistent(path: Path, text: str) -> None:
    """Write a generated text file, rejecting conflicting existing content."""

    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"Existing generated file differs from current definition: {path}")
        return
    path.write_text(text, encoding="utf-8")


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reuse_accepted_beds(config: dict, accepted_root: Path, out_dir: Path) -> list[dict]:
    """Link accepted benchmark beds into a corrected transport branch."""

    accepted_root = accepted_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for seed_value in config["seeds"]["bed"]:
        run_id = f"kikuchi2015_bed_b{int(seed_value)}"
        source = accepted_root / run_id
        source_data = source / f"{run_id}.data"
        if not source_data.is_file():
            raise FileNotFoundError(source_data)
        destination = out_dir / run_id
        if destination.is_symlink():
            if destination.resolve() != source.resolve():
                raise RuntimeError(f"Existing bed link points to a different source: {destination}")
        elif destination.exists():
            destination_data = destination / source_data.name
            if not destination_data.is_file() or sha256(destination_data) != sha256(source_data):
                raise RuntimeError(f"Existing output bed differs from accepted source: {destination}")
        else:
            os.symlink(source, destination, target_is_directory=True)
        records.append(
            {
                "run_id": run_id,
                "accepted_source": str(source),
                "output_path": str(destination.resolve()),
                "data_sha256": sha256(source_data),
            }
        )
    return records


def materialize(
    config: dict, out_dir: Path, *, write_bed_cases: bool = True
) -> pd.DataFrame:
    """Write bed and transport cases and return a run manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bed_seeds = [int(value) for value in config["seeds"]["bed"]]
    release_seed = int(config["seeds"]["release"])
    baseline_n = 6000
    baseline_e = 0.5
    baseline_cv = float(config["contact"]["characteristic_velocity_m_s"])
    rows: list[dict[str, object]] = []
    if write_bed_cases:
        for seed in bed_seeds:
            run_id = f"kikuchi2015_bed_b{seed}"
            case_dir = out_dir / run_id
            case_dir.mkdir(parents=True, exist_ok=True)
            write_if_consistent(
                case_dir / "in.generate_bed", bed_input(config, seed, run_id)
            )
            write_if_consistent(
                case_dir / "run.sh",
                "#!/usr/bin/env bash\nset -euo pipefail\nmpirun -np ${NP:-4} "
                "${LIGGGHTS_BIN:?} -in in.generate_bed > run_stdout.log "
                "2> run_stderr.log\n",
            )
            (case_dir / "run.sh").chmod(0o755)

    combinations = {(seed, baseline_n, baseline_e, baseline_cv, "frozen") for seed in bed_seeds}
    combinations.update(
        (bed_seeds[0], int(n), baseline_e, baseline_cv, "frozen")
        for n in config["feeding"]["sample_sizes"]
    )
    combinations.update(
        (bed_seeds[0], baseline_n, float(e), baseline_cv, "frozen")
        for e in config["contact"]["restitution_values"]
    )
    combinations.update(
        (bed_seeds[0], baseline_n, baseline_e, float(value), "frozen")
        for value in config["contact"]["characteristic_velocity_values_m_s"]
    )
    combinations.add((bed_seeds[0], baseline_n, baseline_e, baseline_cv, "dynamic"))
    for bed_seed, sample_size, restitution, characteristic_velocity, bed_mode in sorted(combinations):
        e_label = str(restitution).replace(".", "p")
        cv_label = str(characteristic_velocity).replace(".", "p")
        mode_label = "" if bed_mode == "frozen" else f"_{bed_mode}bed"
        run_id = f"kikuchi2015_disp_b{bed_seed}_n{sample_size}_e{e_label}_cv{cv_label}{mode_label}"
        case_dir = out_dir / run_id
        case_dir.mkdir(parents=True, exist_ok=True)
        text = transport_input(
            config,
            bed_seed,
            release_seed,
            sample_size,
            restitution,
            characteristic_velocity,
            bed_mode,
            run_id,
        )
        write_if_consistent(case_dir / "in.dispersion", text)
        write_if_consistent(
            case_dir / "run.sh",
            "#!/usr/bin/env bash\nset -euo pipefail\nmpirun -np ${NP:-8} "
            "${LIGGGHTS_BIN:?} -in in.dispersion > run_stdout.log "
            "2> run_stderr.log\n",
        )
        (case_dir / "run.sh").chmod(0o755)
        feed_z_min, feed_z_max, feed_clearance = feed_region_bounds(
            config, bed_seed
        )
        rows.append(
            {
                "run_id": run_id,
                "case_dir": str(case_dir),
                "bed_seed": bed_seed,
                "release_seed": release_seed,
                "fine_particles": sample_size,
                "restitution": restitution,
                "characteristic_velocity_m_s": characteristic_velocity,
                "bed_mode": bed_mode,
                "target_mass_rate_kg_s": float(config["feeding"]["mass_rate_kg_s"]),
                "request_rate_multiplier": float(
                    config["feeding"].get("request_rate_multiplier", 1.0)
                ),
                "feed_region_height_m": feed_z_max - feed_z_min,
                "feed_z_min_m": feed_z_min,
                "feed_z_max_m": feed_z_max,
                "realized_bed_top_m": float(
                    config["geometry"]["bed_top_by_seed_m"][str(bed_seed)]
                ),
                "feed_clearance_above_realized_bed_m": feed_clearance,
                "collector_mode": "open_lower_boundary",
                "open_collector": bool(config["geometry"]["open_collector"]),
                "counting_plane_m": float(config["geometry"]["counting_plane_m"]),
                "lower_boundary_m": float(config["geometry"]["domain_z_min_m"]),
                "rolling_model": rolling_model_name(config),
                "rolling_coefficient": float(
                    config["contact"]["rolling_friction"]
                ),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "benchmark_manifest.csv", index=False)
    return manifest


def main() -> int:
    """Generate benchmark cases and print the stability audit."""
    args = parse_args()
    config = load_config(Path(args.config).resolve())
    out_dir = Path(args.out).resolve()
    reused_beds: list[dict] = []
    if args.reuse_bed_root:
        reused_beds = reuse_accepted_beds(
            config, Path(args.reuse_bed_root), out_dir
        )
    manifest = materialize(
        config, out_dir, write_bed_cases=not bool(args.reuse_bed_root)
    )
    if args.reuse_bed_root:
        config_copy = out_dir / "published_dispersion_benchmark_calibrated.yaml"
        if config_copy.exists() and sha256(config_copy) != sha256(Path(args.config)):
            raise RuntimeError(f"Existing benchmark config differs: {config_copy}")
        if not config_copy.exists():
            shutil.copy2(args.config, config_copy)
        provenance = {
            "schema_version": 1,
            "status": "corrected_source_geometry_v5_materialized",
            "transport_case_count": int(len(manifest)),
            "source_outlet_clearance_m": float(
                config["geometry"]["source_outlet_clearance_m"]
            ),
            "feed_region_height_m": float(config["geometry"]["feed_region_height_m"]),
            "feed_bounds_are_bed_top_relative": True,
            "finite_funnel_or_tube_wall_in_primary_cases": False,
            "accepted_beds": reused_beds,
            "config_sha256": sha256(config_copy),
            "scope": (
                "Authoritative corrected Kikuchi comparison inputs. The finite source-"
                "wall effect is quantified separately before the radial-profile result "
                "is interpreted."
            ),
        }
        (out_dir / "AUTHORITATIVE_PUBLISHED_BENCHMARK.json").write_text(
            json.dumps(provenance, indent=2), encoding="utf-8"
        )
    p = config["particles"]
    c = config["contact"]
    t_rayleigh = rayleigh_time(float(p["fine_diameter_m"]), float(p["density_kg_m3"]), float(c["youngs_modulus_pa"]), float(c["poisson_ratio"]))
    ratio = float(config["integration"]["transport_dt_s"]) / t_rayleigh
    print(f"Materialized {len(manifest)} transport cases")
    print(f"Fine-particle Rayleigh time: {t_rayleigh:.9g} s")
    print(f"Transport dt/Rayleigh: {ratio:.6f}")
    if ratio > 0.1:
        raise RuntimeError("Transport time step exceeds 10% of the fine-particle Rayleigh time.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
