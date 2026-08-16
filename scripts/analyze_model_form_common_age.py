#!/usr/bin/env python3
"""Compare matched drag models at a common particle age in two conditions."""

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
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from analyze_terminal_low_drive_model_form import (
    MODEL_ORDER,
    MODEL_STYLES,
    configure_style,
)


METRICS = {
    "landmark_net_axial_displacement_m": "Net axial displacement (mm)",
    "landmark_sampled_tortuosity": "Sampled tortuosity",
    "landmark_sampled_transverse_to_axial_path": (
        "Transverse-to-axial sampled path"
    ),
}
CONDITION_ORDER = ("Low drive", "Central")


def parse_args() -> argparse.Namespace:
    """Parse six first-passage tables and the output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    for condition in ("low", "central"):
        for model in ("axial", "finite-re", "vector"):
            parser.add_argument(
                f"--{condition}-{model}-first-passage", required=True
            )
    parser.add_argument("--bootstrap-resamples", type=int, default=2_000)
    parser.add_argument("--bootstrap-seed", type=int, default=401)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of one source table."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_landmark_table(frame: pd.DataFrame, label: str) -> None:
    """Require one complete, unique-ID common-age trajectory table."""
    required = {
        "particle_id",
        "landmark_target_age_since_first_observation_s",
        "landmark_observed_age_since_first_observation_s",
        "landmark_eligible",
        *METRICS,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} lacks landmark columns: {sorted(missing)}")
    if len(frame) != 3_000 or frame["particle_id"].duplicated().any():
        raise ValueError(f"{label} must contain 3,000 unique particle IDs")
    eligible = frame["landmark_eligible"]
    if not pd.api.types.is_bool_dtype(eligible):
        eligible = eligible.astype(str).str.lower().eq("true")
    if not eligible.all():
        raise ValueError(f"{label} contains ineligible landmark particles")
    values = frame[list(METRICS)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"{label} contains invalid landmark metrics")


def bootstrap_median_interval(
    values: np.ndarray,
    *,
    n_resamples: int,
    seed: int,
) -> tuple[float, float]:
    """Return a descriptive 2.5--97.5% finite-particle resampling band."""
    values = np.asarray(values, dtype=float)
    if values.size == 0 or n_resamples < 100:
        raise ValueError("Bootstrap requires data and at least 100 resamples")
    rng = np.random.default_rng(seed)
    medians = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        sample = rng.choice(values, size=values.size, replace=True)
        medians[index] = np.median(sample)
    lower, upper = np.quantile(medians, [0.025, 0.975])
    return float(lower), float(upper)


def safe_spearman(left: np.ndarray, right: np.ndarray) -> float:
    """Return Spearman correlation or NaN when either input is constant."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if np.ptp(left) == 0.0 or np.ptp(right) == 0.0:
        return float("nan")
    return float(spearmanr(left, right).statistic)


def population_summary(
    frame: pd.DataFrame,
    *,
    condition: str,
    model: str,
    n_resamples: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Summarize common-age population distributions for one model."""
    rows: list[dict[str, Any]] = []
    for metric_index, (column, _) in enumerate(METRICS.items()):
        scale = 1.0e3 if column.endswith("_m") else 1.0
        values = frame[column].to_numpy(dtype=float) * scale
        lower, upper = bootstrap_median_interval(
            values,
            n_resamples=n_resamples,
            seed=seed + metric_index,
        )
        rows.append(
            {
                "condition": condition,
                "model": model,
                "metric": column,
                "particle_count": len(values),
                "median": float(np.median(values)),
                "q25": float(np.quantile(values, 0.25)),
                "q75": float(np.quantile(values, 0.75)),
                "bootstrap_median_ci95_lower": lower,
                "bootstrap_median_ci95_upper": upper,
            }
        )
    return rows


def paired_summary(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    condition: str,
    model: str,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Quantify particle-wise common-age changes from axial Stokes."""
    required = [
        "particle_id",
        "landmark_net_axial_displacement_m",
        "landmark_sampled_tortuosity",
        "landmark_sampled_transverse_to_axial_path",
    ]
    paired = reference[required].merge(
        candidate[required],
        on="particle_id",
        suffixes=("_reference", "_candidate"),
        validate="one_to_one",
    )
    if len(paired) != 3_000:
        raise ValueError(f"{condition} {model} particle IDs are not identical")
    delta_axial_mm = 1.0e3 * (
        paired["landmark_net_axial_displacement_m_candidate"]
        - paired["landmark_net_axial_displacement_m_reference"]
    ).to_numpy(dtype=float)
    delta_tortuosity = (
        paired["landmark_sampled_tortuosity_candidate"]
        - paired["landmark_sampled_tortuosity_reference"]
    ).to_numpy(dtype=float)
    delta_transverse = (
        paired["landmark_sampled_transverse_to_axial_path_candidate"]
        - paired["landmark_sampled_transverse_to_axial_path_reference"]
    ).to_numpy(dtype=float)
    transverse_lower, transverse_upper = bootstrap_median_interval(
        delta_transverse,
        n_resamples=n_resamples,
        seed=seed,
    )
    return {
        "condition": condition,
        "candidate_model": model,
        "paired_particle_count": len(paired),
        "median_delta_axial_displacement_mm": float(np.median(delta_axial_mm)),
        "median_delta_tortuosity": float(np.median(delta_tortuosity)),
        "median_delta_transverse_to_axial_path": float(
            np.median(delta_transverse)
        ),
        "median_delta_transverse_to_axial_path_ci95_lower": transverse_lower,
        "median_delta_transverse_to_axial_path_ci95_upper": transverse_upper,
        "fraction_with_reduced_transverse_to_axial_path": float(
            np.mean(delta_transverse < 0.0)
        ),
        "spearman_delta_transverse_path_vs_delta_axial_displacement": safe_spearman(
            delta_transverse, delta_axial_mm
        ),
    }


def plot_results(
    population: pd.DataFrame,
    paired: pd.DataFrame,
    out_base: Path,
) -> None:
    """Create a four-panel common-age mechanism figure."""
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.25))
    x_positions = np.arange(len(CONDITION_ORDER), dtype=float)
    offsets = {
        "Axial Stokes": -0.16,
        "Finite-Re drag": 0.0,
        "Full-vector Stokes": 0.16,
    }

    for axis, (metric, ylabel) in zip(axes.flat[:3], METRICS.items()):
        subset = population.loc[population["metric"] == metric].set_index(
            ["condition", "model"]
        )
        for model in MODEL_ORDER:
            style = MODEL_STYLES[model]
            medians = np.asarray(
                [subset.loc[(condition, model), "median"] for condition in CONDITION_ORDER],
                dtype=float,
            )
            lower = np.asarray(
                [
                    subset.loc[
                        (condition, model), "bootstrap_median_ci95_lower"
                    ]
                    for condition in CONDITION_ORDER
                ],
                dtype=float,
            )
            upper = np.asarray(
                [
                    subset.loc[
                        (condition, model), "bootstrap_median_ci95_upper"
                    ]
                    for condition in CONDITION_ORDER
                ],
                dtype=float,
            )
            axis.errorbar(
                x_positions + offsets[model],
                medians,
                yerr=np.vstack((medians - lower, upper - medians)),
                color=style["color"],
                linestyle="none",
                marker=style["marker"],
                markersize=5,
                capsize=2.5,
                elinewidth=0.9,
                label=model,
            )
        axis.set_ylabel(ylabel)

    pair_index = paired.set_index(["condition", "candidate_model"])
    for model in MODEL_ORDER[1:]:
        style = MODEL_STYLES[model]
        fractions = 100.0 * np.asarray(
            [
                pair_index.loc[
                    (condition, model),
                    "fraction_with_reduced_transverse_to_axial_path",
                ]
                for condition in CONDITION_ORDER
            ],
            dtype=float,
        )
        axes[1, 1].plot(
            x_positions,
            fractions,
            color=style["color"],
            linestyle=style["line"],
            marker=style["marker"],
            markersize=5,
            label=model,
        )
    axes[1, 1].axhline(50.0, color="#666666", linestyle=":", linewidth=0.8)
    axes[1, 1].set_ylabel("Particles with reduced transverse path (%)")
    axes[1, 1].set_ylim(40.0, 85.0)

    condition_labels = [
        r"$d_f/d_p=0.025,\ u_g=1$",
        r"$d_f/d_p=0.0225,\ u_g=2$",
    ]
    for axis in axes.flat:
        axis.set_xticks(x_positions, condition_labels)
        axis.tick_params(axis="x", labelsize=7)
    axes[0, 0].legend(loc="upper left", fontsize=7)
    axes[1, 1].legend(loc="upper left", fontsize=7)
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
    """Validate common-age data, compute contrasts, and export results."""
    paths = {
        ("Low drive", "Axial Stokes"): Path(args.low_axial_first_passage).resolve(),
        ("Low drive", "Finite-Re drag"): Path(args.low_finite_re_first_passage).resolve(),
        ("Low drive", "Full-vector Stokes"): Path(args.low_vector_first_passage).resolve(),
        ("Central", "Axial Stokes"): Path(args.central_axial_first_passage).resolve(),
        ("Central", "Finite-Re drag"): Path(args.central_finite_re_first_passage).resolve(),
        ("Central", "Full-vector Stokes"): Path(args.central_vector_first_passage).resolve(),
    }
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    target_ages: set[float] = set()
    observed_ages: set[float] = set()
    id_digests: dict[str, str] = {}
    for (condition, model), path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        validate_landmark_table(frame, f"{condition} {model}")
        target_ages.update(
            frame["landmark_target_age_since_first_observation_s"].unique()
        )
        observed_ages.update(
            frame["landmark_observed_age_since_first_observation_s"].unique()
        )
        ids = np.sort(frame["particle_id"].to_numpy(dtype="<i8"))
        id_digests[f"{condition}/{model}"] = hashlib.sha256(ids.tobytes()).hexdigest()
        frames[(condition, model)] = frame
    if target_ages != {0.005} or len(observed_ages) != 1:
        raise ValueError(
            f"Common-age mismatch: target={target_ages}, observed={observed_ages}"
        )
    for condition in CONDITION_ORDER:
        digests = {id_digests[f"{condition}/{model}"] for model in MODEL_ORDER}
        if len(digests) != 1:
            raise ValueError(f"{condition} particle-ID sets differ among models")

    population_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    seed = args.bootstrap_seed
    for condition_index, condition in enumerate(CONDITION_ORDER):
        for model_index, model in enumerate(MODEL_ORDER):
            population_rows.extend(
                population_summary(
                    frames[(condition, model)],
                    condition=condition,
                    model=model,
                    n_resamples=args.bootstrap_resamples,
                    seed=seed + 20 * condition_index + 4 * model_index,
                )
            )
        for model_index, model in enumerate(MODEL_ORDER[1:]):
            paired_rows.append(
                paired_summary(
                    frames[(condition, "Axial Stokes")],
                    frames[(condition, model)],
                    condition=condition,
                    model=model,
                    n_resamples=args.bootstrap_resamples,
                    seed=seed + 100 + 10 * condition_index + model_index,
                )
            )
    population = pd.DataFrame(population_rows)
    paired = pd.DataFrame(paired_rows)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    population.to_csv(out / "model_form_common_age_population.csv", index=False)
    paired.to_csv(out / "model_form_common_age_paired.csv", index=False)
    plot_results(population, paired, out / "model_form_common_age_two_condition")

    summary = {
        "status": "complete_two_condition_common_age_model_form_comparison",
        "target_age_s": 0.005,
        "common_saved_age_s": float(next(iter(observed_ages))),
        "particle_count_per_model_condition": 3_000,
        "bootstrap_resamples": args.bootstrap_resamples,
        "bootstrap_scope": (
            "Finite-particle variation within each matched condition; not "
            "independent packed-bed uncertainty."
        ),
        "input_sha256": {
            f"{condition}/{model}": sha256(path)
            for (condition, model), path in paths.items()
        },
        "particle_id_sha256": id_digests,
        "scope": (
            "Two completed matched conditions. The high-drive condition is "
            "still required for the predeclared model-form decision."
        ),
    }
    (out / "model_form_common_age_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(paired.to_string(index=False))
    return summary


def main() -> int:
    """Run the common-age model-form comparison."""
    run(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
