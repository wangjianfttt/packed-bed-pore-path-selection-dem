#!/usr/bin/env python3
"""Compare three drag models at the matched central 40 ms horizon."""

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
from analyze_open_outlet_transport import DumpFrame, read_type2_frame
from analyze_terminal_low_drive_model_form import (
    DEPTHS_MM,
    MODEL_ORDER,
    MODEL_STYLES,
    configure_style,
    population_metrics,
    sha256,
)
from compare_finite_re_drag_sensitivity import km_metrics, truncate_first_passage
from compare_vector_stokes_drag_sensitivity import (
    flatten_bootstrap_intervals,
    paired_first_passage_bootstrap,
    paired_particle_id_metrics,
)


def parse_args() -> argparse.Namespace:
    """Parse matched terminal dumps, first-passage tables, and output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    for prefix in ("baseline", "finite-re", "vector"):
        parser.add_argument(f"--{prefix}-dump", required=True)
        parser.add_argument(f"--{prefix}-first-passage", required=True)
    parser.add_argument("--horizon", type=float, default=0.04)
    parser.add_argument("--expected-step", type=int, default=81_000_000)
    parser.add_argument("--expected-injected", type=int, default=3_000)
    parser.add_argument("--bootstrap-resamples", type=int, default=2_000)
    parser.add_argument("--bootstrap-seed", type=int, default=401)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def terminal_pair_metrics(
    reference: DumpFrame,
    candidate: DumpFrame,
    model: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare terminal x positions on the common surviving particle IDs."""
    reference_table = pd.DataFrame(
        {"particle_id": reference.ids.astype(int), "x_reference_m": reference.x}
    )
    candidate_table = pd.DataFrame(
        {"particle_id": candidate.ids.astype(int), "x_candidate_m": candidate.x}
    )
    paired = reference_table.merge(
        candidate_table, on="particle_id", how="inner", validate="one_to_one"
    )
    if paired.empty:
        raise ValueError(f"No terminal particle IDs are shared with {model}")
    paired["delta_x_mm"] = (
        paired["x_candidate_m"] - paired["x_reference_m"]
    ) * 1.0e3
    rank = float(
        spearmanr(paired["x_reference_m"], paired["x_candidate_m"]).statistic
    )
    reference_cut = float(paired["x_reference_m"].quantile(0.90))
    candidate_cut = float(paired["x_candidate_m"].quantile(0.90))
    reference_deep = set(
        paired.loc[paired["x_reference_m"] >= reference_cut, "particle_id"]
    )
    candidate_deep = set(
        paired.loc[paired["x_candidate_m"] >= candidate_cut, "particle_id"]
    )
    return (
        {
            "candidate_model": model,
            "reference_particle_count": int(len(reference_table)),
            "candidate_particle_count": int(len(candidate_table)),
            "paired_particle_count": int(len(paired)),
            "reference_only_terminal_ids": int(
                len(set(reference_table["particle_id"]) - set(candidate_table["particle_id"]))
            ),
            "candidate_only_terminal_ids": int(
                len(set(candidate_table["particle_id"]) - set(reference_table["particle_id"]))
            ),
            "mean_delta_x_mm": float(paired["delta_x_mm"].mean()),
            "mean_absolute_delta_x_mm": float(paired["delta_x_mm"].abs().mean()),
            "axial_wasserstein_distance_mm": float(
                1.0e3
                * wasserstein_distance(
                    paired["x_reference_m"], paired["x_candidate_m"]
                )
            ),
            "axial_rank_spearman": rank,
            "deepest_10_percent_overlap_fraction": float(
                len(reference_deep & candidate_deep) / len(reference_deep)
            ),
        },
        paired.assign(candidate_model=model),
    )


def passage_metrics(frame: pd.DataFrame, horizon_s: float) -> dict[str, Any]:
    """Compute common-horizon BTC and interval-endpoint RMST."""
    upper_duration, upper_event = truncate_first_passage(frame, horizon_s, "upper")
    lower_duration, lower_event = truncate_first_passage(frame, horizon_s, "lower")
    if not np.array_equal(upper_event, lower_event):
        raise ValueError("First-passage event sets differ between interval endpoints")
    upper = km_metrics(upper_duration, upper_event)
    lower = km_metrics(lower_duration, lower_event)
    return {
        **upper,
        "rmst_lower_s": float(lower["rmst_s"]),
        "rmst_upper_s": float(upper["rmst_s"]),
    }


def plot_results(
    frames: dict[str, DumpFrame],
    population: pd.DataFrame,
    passage: pd.DataFrame,
    paired_particles: pd.DataFrame,
    out_base: Path,
) -> None:
    """Create a color-first four-panel central-condition comparison."""
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.3))

    for model in MODEL_ORDER:
        style = MODEL_STYLES[model]
        x_values = np.sort(frames[model].x * 1.0e3)
        survival = 1.0 - np.arange(x_values.size, dtype=float) / x_values.size
        axes[0, 0].step(
            x_values,
            survival,
            where="post",
            color=style["color"],
            linestyle=style["line"],
            label=model,
        )
    axes[0, 0].axvline(
        45.0, color="#666666", linestyle=":", linewidth=0.8, label="Outlet"
    )
    axes[0, 0].set_xlim(0.0, 50.0)
    axes[0, 0].set_ylim(0.0, 1.02)
    axes[0, 0].set_xlabel("Axial position, $x$ (mm)")
    axes[0, 0].set_ylabel("Fraction at or beyond $x$")
    axes[0, 0].legend(loc="upper right")

    width = 0.23
    positions = np.arange(DEPTHS_MM.size, dtype=float)
    for offset, model in zip((-width, 0.0, width), MODEL_ORDER):
        style = MODEL_STYLES[model]
        row = population.loc[population["model"] == model].iloc[0]
        axes[0, 1].bar(
            positions + offset,
            [row[f"fraction_at_or_beyond_{depth:g}_mm"] for depth in DEPTHS_MM],
            width,
            color=style["color"],
            edgecolor="black",
            linewidth=0.4,
            label=model,
        )
    axes[0, 1].set_xticks(positions, [f"{value:g}" for value in DEPTHS_MM])
    axes[0, 1].set_xlabel("Axial depth (mm)")
    axes[0, 1].set_ylabel("Fraction at or beyond depth")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_ylim(1.0e-3, 1.2)

    values = 100.0 * passage.set_index("model").loc[list(MODEL_ORDER), "event_fraction"]
    bars = axes[1, 0].bar(
        np.arange(3),
        values,
        color=[MODEL_STYLES[model]["color"] for model in MODEL_ORDER],
        edgecolor="black",
        linewidth=0.4,
    )
    axes[1, 0].set_xticks(
        np.arange(3), ["Axial\nStokes", "Finite-Re", "Full-vector"]
    )
    axes[1, 0].set_ylabel(r"$\mathit{BTC}$ at 40 ms (%)")
    axes[1, 0].axhline(
        0.5, color="#666666", linestyle=":", linewidth=0.8
    )
    axes[1, 0].text(
        2.42,
        0.49,
        "0.5% reporting marker",
        ha="right",
        va="top",
        fontsize=7,
        color="#555555",
    )
    axes[1, 0].set_ylim(0.0, 0.55)
    for bar, value in zip(bars, values):
        axes[1, 0].text(
            bar.get_x() + bar.get_width() / 2,
            max(value, 0.001) + 0.002,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )

    for model in MODEL_ORDER[1:]:
        style = MODEL_STYLES[model]
        subset = paired_particles.loc[
            paired_particles["candidate_model"] == model, "delta_x_mm"
        ].sort_values()
        probability = np.arange(1, len(subset) + 1, dtype=float) / len(subset)
        axes[1, 1].plot(
            subset,
            probability,
            color=style["color"],
            linestyle=style["line"],
            label=model,
        )
    axes[1, 1].axvline(0.0, color="#555555", linestyle=":", linewidth=0.8)
    axes[1, 1].set_xlabel("Paired axial change, $\\Delta x$ (mm)")
    axes[1, 1].set_ylabel("Cumulative particle fraction")
    axes[1, 1].legend(loc="lower right")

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
    tiff_path = out_base.with_suffix(".tiff")
    fig.savefig(tiff_path, dpi=500)
    fig.savefig(out_base.with_suffix(".png"), dpi=500)
    plt.close(fig)
    with Image.open(tiff_path) as image:
        image.convert("RGB").save(
            tiff_path, dpi=(500, 500), compression="tiff_lzw"
        )


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Validate sources, calculate matched contrasts, and save outputs."""
    source_paths = {
        "baseline_dump": Path(args.baseline_dump).resolve(),
        "finite_re_dump": Path(args.finite_re_dump).resolve(),
        "vector_dump": Path(args.vector_dump).resolve(),
        "baseline_first_passage": Path(args.baseline_first_passage).resolve(),
        "finite_re_first_passage": Path(args.finite_re_first_passage).resolve(),
        "vector_first_passage": Path(args.vector_first_passage).resolve(),
    }
    for label, path in source_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{label}: {path}")

    frames = {
        "Axial Stokes": read_type2_frame(source_paths["baseline_dump"]),
        "Finite-Re drag": read_type2_frame(source_paths["finite_re_dump"]),
        "Full-vector Stokes": read_type2_frame(source_paths["vector_dump"]),
    }
    for model, frame in frames.items():
        if frame.timestep != args.expected_step:
            raise ValueError(f"{model} does not reach step {args.expected_step}")
        if len(np.unique(frame.ids)) != len(frame.ids):
            raise ValueError(f"{model} contains duplicate terminal IDs")
        if len(frame.ids) > args.expected_injected:
            raise ValueError(f"{model} has more particles than were injected")

    passage_frames = {
        "Axial Stokes": pd.read_csv(source_paths["baseline_first_passage"]),
        "Finite-Re drag": pd.read_csv(source_paths["finite_re_first_passage"]),
        "Full-vector Stokes": pd.read_csv(source_paths["vector_first_passage"]),
    }
    for model, frame in passage_frames.items():
        if len(frame) != args.expected_injected:
            raise ValueError(f"{model} first-passage particle count is incomplete")

    population = pd.DataFrame(
        [population_metrics(frames[model], model=model) for model in MODEL_ORDER]
    )
    passage_rows = [
        {"model": model, **passage_metrics(passage_frames[model], args.horizon)}
        for model in MODEL_ORDER
    ]
    passage = pd.DataFrame(passage_rows)

    terminal_rows: list[dict[str, Any]] = []
    terminal_tables: list[pd.DataFrame] = []
    first_passage_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    for index, model in enumerate(MODEL_ORDER[1:]):
        metrics, particles = terminal_pair_metrics(
            frames["Axial Stokes"], frames[model], model
        )
        terminal_rows.append(metrics)
        terminal_tables.append(particles)
        pair_metrics = paired_particle_id_metrics(
            passage_frames["Axial Stokes"],
            passage_frames[model],
            args.horizon,
        )
        bootstrap = paired_first_passage_bootstrap(
            passage_frames["Axial Stokes"],
            passage_frames[model],
            args.horizon,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed + index,
        )
        first_passage_rows.append(
            {
                "candidate_model": model,
                **pair_metrics,
                **flatten_bootstrap_intervals(bootstrap),
            }
        )
        bootstrap_rows.append({"candidate_model": model, **bootstrap})

    terminal_pairs = pd.DataFrame(terminal_rows)
    paired_particles = pd.concat(terminal_tables, ignore_index=True)
    first_passage_pairs = pd.DataFrame(first_passage_rows)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    population.to_csv(out / "central_population_metrics.csv", index=False)
    passage.to_csv(out / "central_first_passage_metrics.csv", index=False)
    terminal_pairs.to_csv(out / "central_terminal_paired_metrics.csv", index=False)
    paired_particles.to_csv(out / "central_terminal_paired_particles.csv", index=False)
    first_passage_pairs.to_csv(
        out / "central_first_passage_paired_metrics.csv", index=False
    )
    (out / "central_first_passage_bootstrap.json").write_text(
        json.dumps(bootstrap_rows, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    plot_results(
        frames,
        population,
        passage,
        paired_particles,
        out / "terminal_model_form_central",
    )

    summary = {
        "status": "complete_central_condition_common_horizon_comparison",
        "condition": {
            "df_over_dp": 0.0225,
            "gas_velocity_m_s": 2.0,
            "bed_seed": 401,
            "release_seed": 401,
            "terminal_step": args.expected_step,
            "terminal_snapshot_time_s": 0.0405,
            "first_passage_horizon_s": args.horizon,
        },
        "btc_by_model": dict(
            zip(passage["model"], passage["event_fraction"].astype(float))
        ),
        "scope": (
            "One matched central condition. The result quantifies rare-event "
            "and migration-depth sensitivity but does not replace the "
            "predeclared three-condition model-form comparison."
        ),
        "inputs": {
            label: {"path": str(path), "sha256": sha256(path)}
            for label, path in source_paths.items()
        },
    }
    (out / "terminal_model_form_central_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(passage.to_string(index=False))
    print(terminal_pairs.to_string(index=False))
    return summary


def main() -> int:
    """Run the central-condition model-form comparison."""
    run(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
