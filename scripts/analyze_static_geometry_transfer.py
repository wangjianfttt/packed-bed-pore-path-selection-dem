#!/usr/bin/env python3
"""Test whether inlet geometry predicts entry across independent packed beds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FEATURE_SETS = {
    "route_capacity": ["route_capacity_over_fine_diameter"],
    "inlet_pore_distance": ["nearest_inlet_pore_distance_over_dp"],
    "combined_static_geometry": [
        "route_capacity_over_fine_diameter",
        "nearest_inlet_pore_distance_over_dp",
    ],
}


def fit_standardized_logistic(
    features: np.ndarray,
    outcome: np.ndarray,
    l2_penalty: float = 1.0,
    max_iter: int = 200,
    tolerance: float = 1.0e-10,
) -> dict[str, np.ndarray]:
    """Fit an L2-regularized logistic model by damped Newton iterations.

    The feature mean and standard deviation are learned only from the training
    bed. The intercept is not penalized. This small deterministic solver avoids
    requiring scikit-learn on the remote DEM host while retaining the same
    standardized linear-logit model used for the transfer test.
    """
    x = np.asarray(features, dtype=float)
    y = np.asarray(outcome, dtype=float).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y.size or x.shape[0] < 2:
        raise ValueError("Logistic inputs must be a nonempty 2D matrix and vector")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Logistic inputs must be finite")
    if not set(np.unique(y)).issubset({0.0, 1.0}) or np.unique(y).size != 2:
        raise ValueError("Logistic outcome must contain both binary classes")
    if l2_penalty < 0.0 or max_iter <= 0 or tolerance <= 0.0:
        raise ValueError("Invalid logistic solver controls")

    mean = x.mean(axis=0)
    scale = x.std(axis=0, ddof=0)
    scale = np.where(scale > np.finfo(float).eps, scale, 1.0)
    standardized = (x - mean) / scale
    design = np.column_stack([np.ones(x.shape[0]), standardized])
    beta = np.zeros(design.shape[1], dtype=float)
    penalty = np.diag(np.r_[0.0, np.full(x.shape[1], l2_penalty)])

    for _ in range(max_iter):
        linear = np.clip(design @ beta, -35.0, 35.0)
        probability = 1.0 / (1.0 + np.exp(-linear))
        weights = np.maximum(probability * (1.0 - probability), 1.0e-12)
        gradient = design.T @ (probability - y) + penalty @ beta
        hessian = design.T @ (weights[:, None] * design) + penalty
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        beta -= step
        if np.linalg.norm(step, ord=np.inf) <= tolerance:
            break
    else:
        raise RuntimeError("Logistic model did not converge")

    return {"mean": mean, "scale": scale, "intercept": beta[:1], "coef": beta[1:]}


def predict_logistic_probability(model: dict[str, np.ndarray], features: np.ndarray) -> np.ndarray:
    """Predict entry probability with a fitted standardized logistic model."""
    x = np.asarray(features, dtype=float)
    standardized = (x - model["mean"]) / model["scale"]
    linear = np.clip(float(model["intercept"][0]) + standardized @ model["coef"], -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-linear))


def brier_score(outcome: np.ndarray, probability: np.ndarray) -> float:
    """Return the mean squared probability error for a binary outcome."""
    y = np.asarray(outcome, dtype=float)
    p = np.asarray(probability, dtype=float)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("Brier-score arrays must have equal nonzero shape")
    return float(np.mean((p - y) ** 2))


def binary_roc_auc(outcome: np.ndarray, score: np.ndarray) -> float:
    """Return tie-aware binary ROC AUC using the Mann--Whitney statistic."""
    y = np.asarray(outcome, dtype=int)
    s = np.asarray(score, dtype=float)
    if y.shape != s.shape or y.size == 0 or set(np.unique(y)) != {0, 1}:
        raise ValueError("ROC AUC requires equal arrays containing both classes")
    ranks = pd.Series(s).rank(method="average").to_numpy(dtype=float)
    positive = y == 1
    n_positive = int(positive.sum())
    n_negative = int((~positive).sum())
    return float(
        (ranks[positive].sum() - n_positive * (n_positive + 1) / 2.0)
        / (n_positive * n_negative)
    )


def parse_bed_argument(value: str) -> tuple[str, Path]:
    """Parse one ``label=csv_path`` bed specification."""
    label, separator, raw_path = value.partition("=")
    if not separator or not label.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("--bed must use label=csv_path")
    return label.strip(), Path(raw_path).expanduser().resolve()


def load_bed_particles(path: Path, df_over_dp: float) -> pd.DataFrame:
    """Load and validate particle-level static-route and entry observations."""
    required = {
        "df_over_dp",
        "particle_id",
        "ever_entered",
        "route_capacity_over_fine_diameter",
        "nearest_inlet_pore_distance_over_dp",
        "nearest_route_nominally_passable",
    }
    frame = pd.read_csv(path)
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} lacks columns: {sorted(missing)}")
    frame = frame[np.isclose(pd.to_numeric(frame["df_over_dp"]), df_over_dp)].copy()
    if frame.empty:
        raise ValueError(f"{path} contains no particles at df/dp={df_over_dp}")
    frame["entered"] = frame["ever_entered"].astype(str).str.lower().map(
        {"true": 1, "false": 0, "1": 1, "0": 0}
    )
    frame["passable"] = frame["nearest_route_nominally_passable"].astype(
        str
    ).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0})
    numeric = [column for columns in FEATURE_SETS.values() for column in columns]
    numeric = sorted(set(numeric))
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    if (
        frame["entered"].isna().any()
        or frame["passable"].isna().any()
        or not np.isfinite(frame[numeric].to_numpy(dtype=float)).all()
    ):
        raise ValueError(f"{path} contains invalid entry or geometry values")
    if frame["particle_id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate particle IDs")
    if frame["entered"].nunique() != 2:
        raise ValueError(f"{path} must contain entered and non-entered particles")
    return frame


def analyze_transfer(
    beds: dict[str, pd.DataFrame], train_bed: str
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit on one bed and evaluate unchanged entry models on every bed."""
    if train_bed not in beds or len(beds) < 2:
        raise ValueError("Training bed must exist and at least two beds are required")
    train = beds[train_bed]
    prevalence = float(train["entered"].mean())
    rows: list[dict[str, object]] = []
    for model_name, features in FEATURE_SETS.items():
        model = fit_standardized_logistic(
            train[features].to_numpy(dtype=float),
            train["entered"].to_numpy(dtype=float),
        )
        coefficients = model["coef"]
        coefficient_map = {
            feature: float(value) for feature, value in zip(features, coefficients)
        }
        for bed_name, frame in beds.items():
            probability = predict_logistic_probability(
                model, frame[features].to_numpy(dtype=float)
            )
            outcome = frame["entered"].to_numpy(dtype=float)
            brier = brier_score(outcome, probability)
            null_brier = brier_score(outcome, np.full(len(frame), prevalence))
            rows.append(
                {
                    "model": model_name,
                    "features": ";".join(features),
                    "train_bed": train_bed,
                    "test_bed": bed_name,
                    "is_held_out_bed": bed_name != train_bed,
                    "particle_count": int(len(frame)),
                    "entry_fraction": float(frame["entered"].mean()),
                    "nominally_passable_fraction": float(frame["passable"].mean()),
                    "roc_auc": binary_roc_auc(outcome, probability),
                    "brier_score": brier,
                    "null_brier_score": null_brier,
                    "brier_skill_vs_train_prevalence": 1.0 - brier / null_brier,
                    "mean_predicted_entry_probability": float(probability.mean()),
                    "standardized_coefficients": json.dumps(
                        coefficient_map, sort_keys=True
                    ),
                }
            )
    metrics = pd.DataFrame(rows)
    combined_held_out = metrics[
        metrics["model"].eq("combined_static_geometry")
        & metrics["is_held_out_bed"]
    ]
    bed_summary = {
        name: {
            "particle_count": int(len(frame)),
            "nominally_passable_fraction": float(frame["passable"].mean()),
            "entry_fraction": float(frame["entered"].mean()),
        }
        for name, frame in beds.items()
    }
    held_out_auc = combined_held_out["roc_auc"].to_numpy(dtype=float)
    held_out_brier_skill = combined_held_out[
        "brier_skill_vs_train_prevalence"
    ].to_numpy(dtype=float)
    summary: dict[str, object] = {
        "train_bed": train_bed,
        "bed_count": len(beds),
        "bed_results": bed_summary,
        "combined_static_geometry_held_out_auc_min": float(held_out_auc.min()),
        "combined_static_geometry_held_out_auc_max": float(held_out_auc.max()),
        "combined_static_geometry_held_out_auc_mean": float(held_out_auc.mean()),
        "all_combined_held_out_auc_within_0p1_of_chance": bool(
            np.all(np.abs(held_out_auc - 0.5) <= 0.1)
        ),
        "combined_static_geometry_held_out_brier_skill_min": float(
            held_out_brier_skill.min()
        ),
        "combined_static_geometry_held_out_brier_skill_max": float(
            held_out_brier_skill.max()
        ),
        "combined_static_geometry_held_out_brier_skill_mean": float(
            held_out_brier_skill.mean()
        ),
        "all_combined_held_out_brier_skill_nonpositive": bool(
            np.all(held_out_brier_skill <= 0.0)
        ),
        "interpretation_scope": (
            "Descriptive transfer across packed-bed realizations; no particle-level "
            "independence or population-level significance is assumed."
        ),
    }
    return metrics, summary


def plot_results(metrics: pd.DataFrame, summary: dict[str, object], base: Path) -> None:
    """Save a color-first two-panel transfer figure in publication formats."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "lines.linewidth": 1.1,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )
    beds = list(summary["bed_results"])
    x = np.arange(len(beds), dtype=float)
    passable = [summary["bed_results"][bed]["nominally_passable_fraction"] for bed in beds]
    entered = [summary["bed_results"][bed]["entry_fraction"] for bed in beds]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95), constrained_layout=True)
    width = 0.34
    axes[0].bar(
        x - width / 2, passable, width, facecolor="#2F5597", edgecolor="#17365D",
        linewidth=0.75, hatch="//", label="Nominally passable route"
    )
    axes[0].bar(
        x + width / 2, entered, width, facecolor="#009E73", edgecolor="#006B4F",
        linewidth=0.75, label="Realized bed entry"
    )
    axes[0].set_xticks(x, beds)
    axes[0].set_ylabel("Particle fraction")
    axes[0].set_ylim(0.0, 1.18)
    axes[0].legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.58, 0.995), fontsize=8
    )
    axes[0].text(0.02, 0.96, "(a)", transform=axes[0].transAxes, va="top", fontweight="bold")

    styles = {
        "route_capacity": ("o", -0.12, "#2F5597", "Route capacity"),
        "inlet_pore_distance": ("s", 0.0, "#D55E00", "Inlet-pore distance"),
        "combined_static_geometry": ("^", 0.12, "#7A5195", "Combined geometry"),
    }
    for model_name, (marker, offset, facecolor, label) in styles.items():
        subset = metrics[metrics["model"].eq(model_name)].set_index("test_bed").loc[beds]
        axes[1].scatter(
            x + offset, subset["roc_auc"], marker=marker, s=24,
            facecolor=facecolor, edgecolor="white", linewidth=0.55, label=label,
            zorder=3,
        )
    axes[1].axhline(0.5, color="#5B6573", linestyle=":", linewidth=0.9)
    axes[1].set_xticks(x, beds)
    axes[1].set_ylabel("Entry-classification ROC AUC")
    axes[1].set_ylim(0.35, 0.70)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    axes[1].text(0.02, 0.96, "(b)", transform=axes[1].transAxes, va="top", fontweight="bold")
    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(False)
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".eps"), format="eps", bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=500, bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=500, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse bed files and output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bed", action="append", type=parse_bed_argument)
    parser.add_argument("--train-bed")
    parser.add_argument("--df-over-dp", type=float)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--figure-base", required=True)
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Redraw from the existing CSV and JSON without refitting models.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the static-geometry transfer analysis and save all outputs."""
    args = parse_args()
    out_csv = Path(args.out_csv).resolve()
    out_json = Path(args.out_json).resolve()
    if args.plot_only:
        if not out_csv.is_file() or not out_json.is_file():
            raise FileNotFoundError("--plot-only requires existing CSV and JSON outputs")
        metrics = pd.read_csv(out_csv)
        summary = json.loads(out_json.read_text(encoding="utf-8"))
        plot_results(metrics, summary, Path(args.figure_base).resolve())
        return 0
    if not args.bed or args.train_bed is None or args.df_over_dp is None:
        raise ValueError(
            "Analysis mode requires --bed, --train-bed and --df-over-dp; "
            "use --plot-only to redraw existing results."
        )
    bed_paths = dict(args.bed)
    if len(bed_paths) != len(args.bed):
        raise ValueError("Bed labels must be unique")
    beds = {
        label: load_bed_particles(path, args.df_over_dp)
        for label, path in bed_paths.items()
    }
    metrics, summary = analyze_transfer(beds, args.train_bed)
    summary["df_over_dp"] = float(args.df_over_dp)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_results(metrics, summary, Path(args.figure_base).resolve())
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
