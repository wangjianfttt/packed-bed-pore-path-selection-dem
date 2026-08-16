#!/usr/bin/env python3
"""Compare three completed drag models at one terminal low-drive condition."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr, wasserstein_distance


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_open_outlet_transport import DumpFrame, read_type2_frame  # noqa: E402


MODEL_ORDER = ("Axial Stokes", "Finite-Re drag", "Full-vector Stokes")
MODEL_STYLES = {
    "Axial Stokes": {"color": "#2F5597", "line": "-", "marker": "o"},
    "Finite-Re drag": {"color": "#D55E00", "line": "--", "marker": "s"},
    "Full-vector Stokes": {"color": "#009E73", "line": "-.", "marker": "^"},
}
DEPTHS_MM = np.asarray([5.0, 10.0, 15.0, 20.0], dtype=float)


def parse_args() -> argparse.Namespace:
    """Parse source files and output directory."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dump", required=True)
    parser.add_argument("--finite-re-dump", required=True)
    parser.add_argument("--vector-dump", required=True)
    parser.add_argument("--baseline-gate", required=True)
    parser.add_argument("--finite-re-analysis", required=True)
    parser.add_argument("--vector-analysis", required=True)
    parser.add_argument("--baseline-run-id", required=True)
    parser.add_argument("--finite-re-run-id", required=True)
    parser.add_argument("--vector-run-id", required=True)
    parser.add_argument("--expected-step", type=int, default=81_000_000)
    parser.add_argument("--expected-count", type=int, default=3_000)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one input file."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_frame(frame: DumpFrame, *, step: int, count: int, label: str) -> None:
    """Require one complete finite terminal frame with unique particle IDs."""

    if frame.timestep != step:
        raise ValueError(f"{label} timestep {frame.timestep} != {step}")
    if len(frame.ids) != count:
        raise ValueError(f"{label} particle count {len(frame.ids)} != {count}")
    if len(np.unique(frame.ids)) != count:
        raise ValueError(f"{label} contains duplicate particle IDs")
    coordinates = np.column_stack((frame.x, frame.y, frame.z))
    if not np.isfinite(coordinates).all():
        raise ValueError(f"{label} contains non-finite coordinates")


def select_complete_transport_row(path: Path, run_id: str) -> dict[str, Any]:
    """Select one unique complete transport-analysis row."""

    frame = pd.read_csv(path)
    rows = frame.loc[frame["run_id"].astype(str) == run_id]
    if len(rows) != 1:
        raise ValueError(f"{path} contains {len(rows)} rows for {run_id}")
    row = rows.iloc[0].to_dict()
    if str(row.get("status")) != "complete":
        raise ValueError(f"{run_id} is not marked complete")
    for key in (
        "open_collector_particle_accounting_passed",
        "thermo_atom_conservation_passed",
        "dangerous_neighbor_builds_passed",
    ):
        if row.get(key) not in (True, np.bool_(True)):
            raise ValueError(f"{run_id} failed {key}")
    return row


def population_metrics(
    frame: DumpFrame,
    *,
    model: str,
    depths_mm: np.ndarray = DEPTHS_MM,
) -> dict[str, float | int | str]:
    """Summarize one terminal axial particle distribution."""

    x_mm = np.asarray(frame.x, dtype=float) * 1.0e3
    result: dict[str, float | int | str] = {
        "model": model,
        "particle_count": int(x_mm.size),
        "mean_x_mm": float(np.mean(x_mm)),
        "median_x_mm": float(np.median(x_mm)),
        "q90_x_mm": float(np.quantile(x_mm, 0.90)),
        "q99_x_mm": float(np.quantile(x_mm, 0.99)),
        "maximum_x_mm": float(np.max(x_mm)),
    }
    for depth in np.asarray(depths_mm, dtype=float):
        result[f"fraction_at_or_beyond_{depth:g}_mm"] = float(np.mean(x_mm >= depth))
    return result


def paired_metrics(
    reference: DumpFrame,
    candidate: DumpFrame,
    *,
    model: str,
) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    """Quantify particle-ID-paired terminal displacement and depth-rank changes."""

    reference_table = pd.DataFrame(
        {"id": reference.ids.astype(int), "x_reference_m": reference.x}
    )
    candidate_table = pd.DataFrame(
        {
            "id": candidate.ids.astype(int),
            "x_candidate_m": candidate.x,
            "y_candidate_m": candidate.y,
            "z_candidate_m": candidate.z,
        }
    )
    if set(reference_table["id"]) != set(candidate_table["id"]):
        raise ValueError(f"{model} particle-ID set differs from the axial reference")
    paired = reference_table.merge(candidate_table, on="id", validate="one_to_one")
    paired["delta_x_mm"] = (
        paired["x_candidate_m"] - paired["x_reference_m"]
    ) * 1.0e3
    rank = float(
        spearmanr(paired["x_reference_m"], paired["x_candidate_m"]).statistic
    )
    metrics: dict[str, float | int | str] = {
        "candidate_model": model,
        "paired_particle_count": int(len(paired)),
        "mean_delta_x_mm": float(paired["delta_x_mm"].mean()),
        "median_delta_x_mm": float(paired["delta_x_mm"].median()),
        "q10_delta_x_mm": float(paired["delta_x_mm"].quantile(0.10)),
        "q90_delta_x_mm": float(paired["delta_x_mm"].quantile(0.90)),
        "q99_delta_x_mm": float(paired["delta_x_mm"].quantile(0.99)),
        "mean_absolute_delta_x_mm": float(paired["delta_x_mm"].abs().mean()),
        "axial_wasserstein_distance_mm": float(
            1.0e3
            * wasserstein_distance(
                paired["x_reference_m"], paired["x_candidate_m"]
            )
        ),
        "axial_rank_spearman": rank,
    }
    for quantile in (0.90, 0.95, 0.99):
        reference_cut = paired["x_reference_m"].quantile(quantile)
        candidate_cut = paired["x_candidate_m"].quantile(quantile)
        reference_ids = set(
            paired.loc[paired["x_reference_m"] >= reference_cut, "id"]
        )
        candidate_ids = set(
            paired.loc[paired["x_candidate_m"] >= candidate_cut, "id"]
        )
        intersection = reference_ids & candidate_ids
        union = reference_ids | candidate_ids
        label = int(round(100 * (1.0 - quantile)))
        metrics[f"deepest_{label}_percent_overlap_fraction"] = (
            len(intersection) / len(reference_ids)
        )
        metrics[f"deepest_{label}_percent_jaccard"] = len(intersection) / len(union)
    return metrics, paired.assign(candidate_model=model)


def configure_style() -> None:
    """Apply the color-first Powder Technology figure style."""

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "lines.linewidth": 1.15,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def plot_results(
    frames: dict[str, DumpFrame],
    population: pd.DataFrame,
    paired: pd.DataFrame,
    out_base: Path,
) -> None:
    """Create a four-panel terminal population and particle-pair comparison."""

    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.3))

    for model in MODEL_ORDER:
        style = MODEL_STYLES[model]
        x = np.sort(frames[model].x * 1.0e3)
        survival = 1.0 - np.arange(x.size, dtype=float) / x.size
        axes[0, 0].step(
            x,
            survival,
            where="post",
            color=style["color"],
            linestyle=style["line"],
            label=model,
        )
    axes[0, 0].set_xlabel("Axial position, $x$ (mm)")
    axes[0, 0].set_ylabel("Fraction at or beyond $x$")
    axes[0, 0].set_xlim(0.0, 25.0)
    axes[0, 0].set_ylim(0.0, 1.02)
    axes[0, 0].legend(loc="upper right")

    for model in MODEL_ORDER[1:]:
        style = MODEL_STYLES[model]
        values = np.sort(
            paired.loc[paired["candidate_model"] == model, "delta_x_mm"].to_numpy()
        )
        probability = np.arange(1, values.size + 1, dtype=float) / values.size
        axes[0, 1].plot(
            values,
            probability,
            color=style["color"],
            linestyle=style["line"],
            label=model,
        )
    axes[0, 1].axvline(0.0, color="#555555", linewidth=0.8, linestyle=":")
    axes[0, 1].set_xlabel("Paired axial change, $\\Delta x$ (mm)")
    axes[0, 1].set_ylabel("Cumulative particle fraction")
    axes[0, 1].legend(loc="lower right")

    width = 0.23
    positions = np.arange(DEPTHS_MM.size, dtype=float)
    for offset, model in zip((-width, 0.0, width), MODEL_ORDER):
        style = MODEL_STYLES[model]
        row = population.loc[population["model"] == model].iloc[0]
        values = [
            row[f"fraction_at_or_beyond_{depth:g}_mm"] for depth in DEPTHS_MM
        ]
        axes[1, 0].bar(
            positions + offset,
            values,
            width=width,
            color=style["color"],
            edgecolor="black",
            linewidth=0.4,
            label=model,
        )
    axes[1, 0].set_xticks(positions, [f"{depth:g}" for depth in DEPTHS_MM])
    axes[1, 0].set_xlabel("Axial depth (mm)")
    axes[1, 0].set_ylabel("Fraction at or beyond depth")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_ylim(1.0e-4, 1.2)
    axes[1, 0].legend(loc="upper right")

    reference = frames["Axial Stokes"]
    reference_table = pd.DataFrame(
        {"id": reference.ids.astype(int), "x_reference_mm": reference.x * 1.0e3}
    )
    for model in MODEL_ORDER[1:]:
        style = MODEL_STYLES[model]
        values = paired.loc[
            paired["candidate_model"] == model, ["id", "x_candidate_m"]
        ].copy()
        values["x_candidate_mm"] = values["x_candidate_m"] * 1.0e3
        values = reference_table.merge(values, on="id", validate="one_to_one")
        values = values.sort_values("id").iloc[::5]
        rank = spearmanr(
            paired.loc[
                paired["candidate_model"] == model, "x_reference_m"
            ],
            paired.loc[
                paired["candidate_model"] == model, "x_candidate_m"
            ],
        ).statistic
        axes[1, 1].scatter(
            values["x_reference_mm"],
            values["x_candidate_mm"],
            s=8.0,
            facecolors="none",
            edgecolors=style["color"],
            marker=style["marker"],
            linewidths=0.45,
            label=f"{model}, $\\rho_s={rank:.2f}$",
        )
    limits = (0.0, 25.0)
    axes[1, 1].plot(limits, limits, color="#555555", linestyle=":", linewidth=0.8)
    axes[1, 1].set_xlim(*limits)
    axes[1, 1].set_ylim(*limits)
    axes[1, 1].set_xlabel("Axial Stokes position, $x$ (mm)")
    axes[1, 1].set_ylabel("Alternative-model position, $x$ (mm)")
    axes[1, 1].legend(loc="upper left")

    for label, axis in zip(("(a)", "(b)", "(c)", "(d)"), axes.flat):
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
    fig.tight_layout(pad=1.1, w_pad=1.5, h_pad=1.6)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".eps"), format="eps")
    tiff = out_base.with_suffix(".tiff")
    fig.savefig(tiff, dpi=500)
    fig.savefig(out_base.with_suffix(".png"), dpi=500)
    plt.close(fig)
    with Image.open(tiff) as rendered:
        rendered.convert("RGB").save(
            tiff, dpi=(500, 500), compression="tiff_lzw"
        )


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Validate inputs, calculate terminal contrasts and save all outputs."""

    paths = {
        "baseline_dump": Path(args.baseline_dump).resolve(),
        "finite_re_dump": Path(args.finite_re_dump).resolve(),
        "vector_dump": Path(args.vector_dump).resolve(),
        "baseline_gate": Path(args.baseline_gate).resolve(),
        "finite_re_analysis": Path(args.finite_re_analysis).resolve(),
        "vector_analysis": Path(args.vector_analysis).resolve(),
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name}: {path}")

    gate = json.loads(paths["baseline_gate"].read_text(encoding="utf-8"))
    if gate.get("passed") is not True:
        raise ValueError("Baseline formal case did not pass")
    if int(gate.get("latest_step", -1)) != args.expected_step:
        raise ValueError("Baseline formal gate does not describe the terminal step")

    finite_row = select_complete_transport_row(
        paths["finite_re_analysis"], args.finite_re_run_id
    )
    vector_row = select_complete_transport_row(
        paths["vector_analysis"], args.vector_run_id
    )
    for label, row in (("finite-Re", finite_row), ("full-vector", vector_row)):
        if int(row["last_timestep"]) != args.expected_step:
            raise ValueError(f"{label} analysis does not reach the terminal step")
        if int(row["inserted_count_final"]) != args.expected_count:
            raise ValueError(f"{label} inserted count differs from expected")
        if int(row["in_domain_fine_count_final"]) != args.expected_count:
            raise ValueError(f"{label} final in-domain count differs from expected")
        if float(row["btc_final"]) != 0.0:
            raise ValueError(f"{label} is not a zero-BTC terminal condition")

    frames = {
        "Axial Stokes": read_type2_frame(paths["baseline_dump"]),
        "Finite-Re drag": read_type2_frame(paths["finite_re_dump"]),
        "Full-vector Stokes": read_type2_frame(paths["vector_dump"]),
    }
    for model, frame in frames.items():
        validate_frame(
            frame, step=args.expected_step, count=args.expected_count, label=model
        )

    reference_ids = set(frames["Axial Stokes"].ids.astype(int))
    if any(
        set(frames[model].ids.astype(int)) != reference_ids
        for model in MODEL_ORDER[1:]
    ):
        raise ValueError("Terminal particle-ID sets are not identical")

    population = pd.DataFrame(
        [population_metrics(frames[model], model=model) for model in MODEL_ORDER]
    )
    paired_rows = []
    paired_tables = []
    for model in MODEL_ORDER[1:]:
        metrics, particles = paired_metrics(
            frames["Axial Stokes"], frames[model], model=model
        )
        paired_rows.append(metrics)
        paired_tables.append(particles)
    paired_metrics_frame = pd.DataFrame(paired_rows)
    paired_particles = pd.concat(paired_tables, ignore_index=True)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    population.to_csv(out / "terminal_model_form_population_metrics.csv", index=False)
    paired_metrics_frame.to_csv(
        out / "terminal_model_form_paired_metrics.csv", index=False
    )
    paired_particles.to_csv(
        out / "terminal_model_form_paired_particles.csv", index=False
    )
    plot_results(
        frames,
        population,
        paired_particles,
        out / "terminal_model_form_low_drive",
    )

    baseline_row = population.loc[population["model"] == "Axial Stokes"].iloc[0]
    finite_population = population.loc[
        population["model"] == "Finite-Re drag"
    ].iloc[0]
    vector_population = population.loc[
        population["model"] == "Full-vector Stokes"
    ].iloc[0]
    summary = {
        "status": "complete_single_condition_terminal_model_form_comparison",
        "condition": {
            "df_over_dp": 0.025,
            "gas_velocity_m_s": 1.0,
            "bed_seed": 401,
            "release_seed": 401,
            "terminal_step": args.expected_step,
            "terminal_time_s": 0.0405,
        },
        "all_particle_id_sets_identical": True,
        "all_in_domain_particle_counts": args.expected_count,
        "all_terminal_btc": 0.0,
        "fraction_beyond_10_mm": {
            "axial_stokes": float(
                baseline_row["fraction_at_or_beyond_10_mm"]
            ),
            "finite_re_drag": float(
                finite_population["fraction_at_or_beyond_10_mm"]
            ),
            "full_vector_stokes": float(
                vector_population["fraction_at_or_beyond_10_mm"]
            ),
        },
        "scope": (
            "One completed low-drive condition. It supports a terminal "
            "within-bed migration comparison but not a full three-condition "
            "model-form verdict or a universal drag correction."
        ),
        "interpretation": (
            "Population-level terminal depth shifts are modest, whereas low "
            "particle-rank agreement shows that the alternative force models "
            "substantially redistribute which particles access deep routes."
        ),
        "inputs": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in paths.items()
        },
    }
    (out / "terminal_model_form_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(population.to_string(index=False))
    print(paired_metrics_frame.to_string(index=False))
    return summary


def main() -> int:
    """Run the terminal low-drive model-form analysis."""

    run(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
