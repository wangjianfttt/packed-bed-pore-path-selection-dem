#!/usr/bin/env python3
"""Compare particle-cloud migration across model forms at one saved timestep.

This diagnostic is intended for running calculations whose final common
observation window is not yet available.  It quantifies paired particle
positions at an exactly shared DEM timestep and explicitly marks the output as
ineligible for terminal manuscript claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_open_outlet_transport import DumpFrame, read_type2_frame  # noqa: E402
from analyze_partial_drag_model_terms import indexed_type2_dumps  # noqa: E402


MODEL_STYLES = {
    "Axial Stokes": ("#2F5597", "-"),
    "Finite-Re drag": ("#D55E00", "--"),
    "Full-vector Stokes": ("#009E73", "-."),
    "Dynamic bed": ("#CC79A7", ":"),
}


def parse_args() -> argparse.Namespace:
    """Parse matched case directories, shared timestep, and output location."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-case", required=True)
    parser.add_argument("--baseline-run-id", required=True)
    parser.add_argument("--finite-case", required=True)
    parser.add_argument("--finite-run-id", required=True)
    parser.add_argument("--vector-case", required=True)
    parser.add_argument("--vector-run-id", required=True)
    parser.add_argument("--dynamic-case")
    parser.add_argument("--dynamic-run-id")
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--dt", type=float, default=5.0e-10)
    parser.add_argument("--bed-particle-diameter", type=float, default=1.0e-3)
    parser.add_argument("--final-step", type=int, default=81_000_000)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def align_frame(reference: DumpFrame, candidate: DumpFrame) -> tuple[pd.DataFrame, int, int]:
    """Align two dump frames by particle ID and report unmatched populations."""
    reference_table = pd.DataFrame(
        {
            "id": reference.ids.astype(int),
            "x_reference": reference.x,
            "y_reference": reference.y,
            "z_reference": reference.z,
        }
    )
    candidate_table = pd.DataFrame(
        {
            "id": candidate.ids.astype(int),
            "x_candidate": candidate.x,
            "y_candidate": candidate.y,
            "z_candidate": candidate.z,
        }
    )
    if reference_table["id"].duplicated().any() or candidate_table["id"].duplicated().any():
        raise ValueError("Particle IDs must be unique within each saved frame")
    aligned = reference_table.merge(candidate_table, on="id", how="inner", validate="one_to_one")
    if aligned.empty:
        raise ValueError("The matched frames have no common particle IDs")
    return (
        aligned.sort_values("id").reset_index(drop=True),
        len(reference_table) - len(aligned),
        len(candidate_table) - len(aligned),
    )


def quantiles(values: np.ndarray, prefix: str) -> dict[str, float]:
    """Return robust location and spread statistics for one finite vector."""
    values = np.asarray(values, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"{prefix} must contain finite values")
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_q10": float(np.quantile(values, 0.10)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_q90": float(np.quantile(values, 0.90)),
        f"{prefix}_max": float(np.max(values)),
    }


def paired_cloud_metrics(
    reference: DumpFrame,
    candidate: DumpFrame,
    *,
    model: str,
    bed_particle_diameter_m: float,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Calculate paired axial and transverse cloud differences by particle ID."""
    if bed_particle_diameter_m <= 0.0:
        raise ValueError("bed_particle_diameter_m must be positive")
    aligned, reference_only, candidate_only = align_frame(reference, candidate)
    dx = aligned["x_candidate"].to_numpy() - aligned["x_reference"].to_numpy()
    dy = aligned["y_candidate"].to_numpy() - aligned["y_reference"].to_numpy()
    dz = aligned["z_candidate"].to_numpy() - aligned["z_reference"].to_numpy()
    lateral = np.hypot(dy, dz)
    displacement = np.sqrt(dx**2 + dy**2 + dz**2)
    aligned = aligned.assign(
        delta_x_m=dx,
        abs_delta_x_m=np.abs(dx),
        lateral_separation_m=lateral,
        three_dimensional_separation_m=displacement,
    )
    metrics: dict[str, object] = {
        "candidate_model": model,
        "reference_model": "Axial Stokes",
        "paired_particle_count": int(len(aligned)),
        "reference_only_particle_count": int(reference_only),
        "candidate_only_particle_count": int(candidate_only),
        "axial_wasserstein_distance_m": float(
            wasserstein_distance(reference.x, candidate.x)
        ),
        "candidate_axial_mean_m": float(np.mean(candidate.x)),
        "reference_axial_mean_m": float(np.mean(reference.x)),
        "candidate_axial_q99_m": float(np.quantile(candidate.x, 0.99)),
        "reference_axial_q99_m": float(np.quantile(reference.x, 0.99)),
    }
    metrics.update(quantiles(dx / bed_particle_diameter_m, "signed_axial_difference_over_dp"))
    metrics.update(quantiles(np.abs(dx) / bed_particle_diameter_m, "absolute_axial_difference_over_dp"))
    metrics.update(quantiles(lateral / bed_particle_diameter_m, "lateral_separation_over_dp"))
    metrics.update(quantiles(displacement / bed_particle_diameter_m, "three_dimensional_separation_over_dp"))
    return metrics, aligned


def configure_style() -> None:
    """Apply a restrained color-first Powder Technology figure style."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "lines.linewidth": 1.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def plot_comparison(
    frames: dict[str, DumpFrame],
    metrics: pd.DataFrame,
    out_base: Path,
    *,
    bed_particle_diameter_m: float,
) -> None:
    """Plot axial cloud CDFs and paired displacement quantiles."""
    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75))
    for model, frame in frames.items():
        color, line = MODEL_STYLES[model]
        x = np.sort(frame.x / bed_particle_diameter_m)
        probability = np.arange(1, len(x) + 1, dtype=float) / len(x)
        axes[0].plot(x, probability, color=color, linestyle=line, label=model)
    axes[0].set_xlabel(r"Axial position, $x/d_p$")
    axes[0].set_ylabel("Cumulative particle fraction")
    axes[0].legend(loc="lower right")

    x = np.arange(len(metrics), dtype=float)
    for offset, prefix, label, color, marker in (
        (-0.10, "absolute_axial_difference_over_dp", r"$|\Delta x|/d_p$", "#2F5597", "o"),
        (0.10, "lateral_separation_over_dp", r"$\Delta r_\perp/d_p$", "#009E73", "s"),
    ):
        median = metrics[f"{prefix}_median"].to_numpy(dtype=float)
        low = metrics[f"{prefix}_q10"].to_numpy(dtype=float)
        high = metrics[f"{prefix}_q90"].to_numpy(dtype=float)
        axes[1].errorbar(
            x + offset,
            median,
            yerr=np.vstack((median - low, high - median)),
            fmt=marker,
            color=color,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=0.9,
            markersize=5.0,
            linewidth=1.05,
            capsize=3.0,
            label=label,
        )
    axes[1].set_xticks(x, [value.replace(" Stokes", "\nStokes") for value in metrics["candidate_model"]])
    axes[1].set_ylabel("Paired separation relative to $d_p$")
    axes[1].set_yscale("log")
    axes[1].legend(loc="upper left")
    for label, axis in zip(("(a)", "(b)"), axes):
        axis.text(
            0.0,
            1.02,
            label,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            clip_on=False,
        )
    fig.tight_layout()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".eps"), format="eps")
    fig.savefig(out_base.with_suffix(".tiff"), dpi=500)
    fig.savefig(out_base.with_suffix(".png"), dpi=500)
    plt.close(fig)


def load_frame(case_dir: Path, run_id: str, step: int) -> DumpFrame:
    """Load one requested type-2 frame and fail clearly if it is unavailable."""

    path = resolve_frame_path(case_dir, run_id, step)
    frame = read_type2_frame(path)
    if frame.timestep != step:
        raise ValueError(f"Dump timestep mismatch for {run_id}: {frame.timestep} != {step}")
    return frame


def resolve_frame_path(case_dir: Path, run_id: str, step: int) -> Path:
    """Return the unique saved type-2 dump selected for one shared timestep."""

    dumps = indexed_type2_dumps(case_dir, run_id)
    if step not in dumps:
        raise ValueError(f"{run_id} has no type-2 dump at timestep {step}")
    return dumps[step].resolve()


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one selected dump file."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    """Write the partial common-horizon table, provenance marker, and figure."""
    args = parse_args()
    if args.step <= 0 or args.dt <= 0.0 or args.final_step <= 0:
        raise ValueError("step, dt, and final_step must be positive")
    if bool(args.dynamic_case) != bool(args.dynamic_run_id):
        raise ValueError("dynamic-case and dynamic-run-id must be supplied together")
    sources = {
        "Axial Stokes": (Path(args.baseline_case), args.baseline_run_id),
        "Finite-Re drag": (Path(args.finite_case), args.finite_run_id),
        "Full-vector Stokes": (Path(args.vector_case), args.vector_run_id),
    }
    if args.dynamic_case:
        sources["Dynamic bed"] = (
            Path(args.dynamic_case), args.dynamic_run_id,
        )
    input_paths = {
        model: resolve_frame_path(case_dir, run_id, args.step)
        for model, (case_dir, run_id) in sources.items()
    }
    frames = {
        model: load_frame(case_dir, run_id, args.step)
        for model, (case_dir, run_id) in sources.items()
    }
    rows = []
    paired_tables = []
    candidate_models = [model for model in frames if model != "Axial Stokes"]
    for model in candidate_models:
        row, particles = paired_cloud_metrics(
            frames["Axial Stokes"],
            frames[model],
            model=model,
            bed_particle_diameter_m=args.bed_particle_diameter,
        )
        rows.append(row)
        paired_tables.append(particles.assign(candidate_model=model))
    metrics = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "common_horizon_model_form_metrics.csv", index=False)
    pd.concat(paired_tables, ignore_index=True).to_csv(
        out / "common_horizon_paired_particles.csv", index=False
    )
    status = {
        "status": "partial_common_horizon_diagnostic",
        "timestep": args.step,
        "elapsed_time_s": args.step * args.dt,
        "predeclared_final_step": args.final_step,
        "completion_fraction": args.step / args.final_step,
        "candidate_models": candidate_models,
        "input_dumps": {
            model: {
                "run_id": str(sources[model][1]),
                "path": str(path),
                "sha256": sha256(path),
            }
            for model, path in input_paths.items()
        },
        "eligible_for_terminal_model_selection": args.step >= args.final_step,
        "eligible_for_manuscript_terminal_claim": False,
        "interpretation": (
            "Paired cloud migration at one exactly shared saved timestep; it does not "
            "replace the predeclared 0.04 s BTC and RMST comparison."
        ),
    }
    (out / "common_horizon_status.json").write_text(
        json.dumps(status, indent=2) + "\n", encoding="utf-8"
    )
    plot_comparison(
        frames,
        metrics,
        out / "common_horizon_model_form",
        bed_particle_diameter_m=args.bed_particle_diameter,
    )
    print(metrics.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
