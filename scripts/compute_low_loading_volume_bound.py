#!/usr/bin/env python3
"""Compute conservative fine-solid volume bounds for the formal matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one input file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compute_volume_bounds(
    size_ratio: float,
    fine_count: int,
    bed_count: int,
    packing_fraction: float,
    bed_length_m: float,
    concentration_slab_m: float,
) -> dict[str, float]:
    """Return global and concentrated-slab fine-volume upper bounds.

    The calculation places every supplied fine particle inside the bed. The
    slab bound additionally places the complete fine-solid volume inside one
    axial slab spanning the full cross-section. These are volume-budget bounds,
    not guarantees against bridging at a strategically located pore throat.
    """
    if not 0.0 < size_ratio < 1.0:
        raise ValueError("size_ratio must lie between zero and one")
    if fine_count <= 0 or bed_count <= 0:
        raise ValueError("particle counts must be positive")
    if not 0.0 < packing_fraction < 1.0:
        raise ValueError("packing_fraction must lie between zero and one")
    if bed_length_m <= 0.0 or not 0.0 < concentration_slab_m <= bed_length_m:
        raise ValueError("slab thickness must lie within the positive bed length")

    porosity = 1.0 - packing_fraction
    fine_to_bed_solid = fine_count / bed_count * size_ratio**3
    global_absolute_porosity_loss = fine_to_bed_solid * packing_fraction
    global_void_occupation = global_absolute_porosity_loss / porosity
    concentration_factor = bed_length_m / concentration_slab_m
    slab_absolute_porosity_loss = global_absolute_porosity_loss * concentration_factor
    slab_void_occupation = slab_absolute_porosity_loss / porosity
    return {
        "fine_to_bed_solid_volume_ratio": fine_to_bed_solid,
        "global_absolute_porosity_loss_upper_bound": global_absolute_porosity_loss,
        "global_void_volume_occupation_upper_bound": global_void_occupation,
        "concentration_factor_for_slab": concentration_factor,
        "slab_absolute_porosity_loss_upper_bound": slab_absolute_porosity_loss,
        "slab_void_volume_occupation_upper_bound": slab_void_occupation,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--bed-metrics", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--fine-count", type=int, default=3000)
    parser.add_argument("--bed-length", type=float, default=0.045)
    parser.add_argument("--slab-thickness", type=float, default=0.001)
    return parser.parse_args()


def main() -> int:
    """Calculate bounds for every unique formal trajectory and save outputs."""
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    bed_metrics_path = Path(args.bed_metrics).resolve()
    manifest = pd.read_csv(manifest_path)
    bed_metrics = pd.read_csv(bed_metrics_path)
    required_manifest = {"run_id", "df_over_dp", "bed_seed"}
    required_beds = {"bed_label", "particle_count", "packing_fraction_occupied_height"}
    if missing := required_manifest.difference(manifest.columns):
        raise ValueError(f"Manifest lacks columns: {sorted(missing)}")
    if missing := required_beds.difference(bed_metrics.columns):
        raise ValueError(f"Bed metrics lack columns: {sorted(missing)}")
    if manifest["run_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate run_id values")
    bed_by_label = bed_metrics.set_index("bed_label")

    rows: list[dict[str, float | int | str]] = []
    for record in manifest.to_dict(orient="records"):
        label = f"b{int(record['bed_seed'])}"
        if label not in bed_by_label.index:
            raise ValueError(f"No bed metrics found for {label}")
        bed = bed_by_label.loc[label]
        values = compute_volume_bounds(
            size_ratio=float(record["df_over_dp"]),
            fine_count=args.fine_count,
            bed_count=int(bed["particle_count"]),
            packing_fraction=float(bed["packing_fraction_occupied_height"]),
            bed_length_m=args.bed_length,
            concentration_slab_m=args.slab_thickness,
        )
        rows.append(
            {
                "run_id": str(record["run_id"]),
                "df_over_dp": float(record["df_over_dp"]),
                "bed_label": label,
                "fine_count": args.fine_count,
                "bed_count": int(bed["particle_count"]),
                "packing_fraction": float(bed["packing_fraction_occupied_height"]),
                "porosity": 1.0 - float(bed["packing_fraction_occupied_height"]),
                "bed_length_m": args.bed_length,
                "concentration_slab_m": args.slab_thickness,
                **values,
            }
        )

    result = pd.DataFrame(rows)
    out_csv = Path(args.out_csv).resolve()
    out_json = Path(args.out_json).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_csv, index=False)
    extrema = {
        column: {"min": float(result[column].min()), "max": float(result[column].max())}
        for column in (
            "fine_to_bed_solid_volume_ratio",
            "global_absolute_porosity_loss_upper_bound",
            "global_void_volume_occupation_upper_bound",
            "slab_absolute_porosity_loss_upper_bound",
            "slab_void_volume_occupation_upper_bound",
        )
    }
    summary = {
        "case_count": int(len(result)),
        "manifest_path": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "bed_metrics_path": str(bed_metrics_path),
        "bed_metrics_sha256": file_sha256(bed_metrics_path),
        "fine_count_per_case": args.fine_count,
        "bed_length_m": args.bed_length,
        "concentration_slab_m": args.slab_thickness,
        "assumption": (
            "All supplied fine-particle solid volume is placed inside the packed bed; "
            "the slab bound further concentrates it in one full-cross-section slab."
        ),
        "interpretation_limit": (
            "A small bed-scale volume bound does not exclude a local bridge at a "
            "strategically located pore throat."
        ),
        "maximum_bound_run_ids": result.loc[
            result["slab_void_volume_occupation_upper_bound"]
            == result["slab_void_volume_occupation_upper_bound"].max(),
            "run_id",
        ].astype(str).tolist(),
        "extrema": extrema,
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
