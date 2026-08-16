#!/usr/bin/env python3
"""Compare matched particle trajectories at a common post-release age."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = {
    "landmark_net_axial_displacement_m": "Axial advance",
    "landmark_sampled_tortuosity": "Sampled tortuosity",
    "landmark_sampled_backtracking_fraction": "Backtracking fraction",
    "landmark_sampled_transverse_to_axial_path": "Transverse/axial path",
    "landmark_mean_vx_m_s": "Mean axial velocity",
    "landmark_sampled_bed_proximity_fraction": "Bed-proximity fraction",
    "landmark_minimum_sampled_bed_surface_clearance_m": "Minimum bed clearance",
}


def parse_args() -> argparse.Namespace:
    """Parse matched manifests, analysis roots, labels, and output settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--reference-analysis", required=True)
    parser.add_argument("--alternative-analysis", required=True)
    parser.add_argument("--reference-run-column", required=True)
    parser.add_argument("--alternative-run-column", default="run_id")
    parser.add_argument("--reference-label", default="Axial Stokes")
    parser.add_argument("--alternative-label", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=401)
    parser.add_argument("--stem", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def boolean_array(series: pd.Series) -> np.ndarray:
    """Parse one serialized boolean column without treating strings as true."""
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)
    normalized = series.astype(str).str.strip().str.lower()
    if not normalized.isin(["true", "false"]).all():
        raise ValueError("landmark_eligible contains non-boolean values")
    return normalized.eq("true").to_numpy(dtype=bool)


def load_landmark(path: Path) -> pd.DataFrame:
    """Load unique eligible particle-ID descriptors at the common-age landmark."""
    frame = pd.read_csv(path)
    required = {
        "particle_id",
        "landmark_target_age_since_first_observation_s",
        "landmark_eligible",
        "landmark_observed_age_since_first_observation_s",
        *METRICS,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Landmark table lacks columns: {sorted(missing)}")
    if frame["particle_id"].duplicated().any():
        raise ValueError("Landmark table contains duplicate particle IDs")
    return frame.loc[boolean_array(frame["landmark_eligible"])].copy()


def pair_landmarks(reference: pd.DataFrame, alternative: pd.DataFrame) -> pd.DataFrame:
    """Pair common-age descriptors only for identical eligible ID sets."""
    reference_ids = np.sort(reference["particle_id"].to_numpy(dtype=np.int64))
    alternative_ids = np.sort(alternative["particle_id"].to_numpy(dtype=np.int64))
    if not len(reference_ids):
        raise ValueError("No landmark-eligible particle IDs are available")
    if not np.array_equal(reference_ids, alternative_ids):
        reference_only = np.setdiff1d(reference_ids, alternative_ids)
        alternative_only = np.setdiff1d(alternative_ids, reference_ids)
        raise ValueError(
            "Landmark-eligible particle ID sets differ: "
            f"reference_only={reference_only[:10].tolist()}, "
            f"alternative_only={alternative_only[:10].tolist()}"
        )
    particle_id_sha256 = hashlib.sha256(
        reference_ids.astype("<i8", copy=False).tobytes()
    ).hexdigest()
    columns = [
        "particle_id",
        "landmark_target_age_since_first_observation_s",
        "landmark_observed_age_since_first_observation_s",
        *METRICS,
    ]
    paired = reference[columns].merge(
        alternative[columns],
        on="particle_id",
        how="inner",
        suffixes=("_reference", "_alternative"),
        validate="one_to_one",
    )
    if len(paired) != len(reference_ids):
        raise ValueError("Exact landmark particle-ID pairing failed unexpectedly")
    paired["particle_id_sets_identical"] = True
    paired["reference_particle_id_sha256"] = particle_id_sha256
    paired["alternative_particle_id_sha256"] = particle_id_sha256
    for age in (
        "landmark_target_age_since_first_observation_s",
        "landmark_observed_age_since_first_observation_s",
    ):
        reference_age = pd.to_numeric(paired[f"{age}_reference"], errors="raise")
        alternative_age = pd.to_numeric(paired[f"{age}_alternative"], errors="raise")
        if not np.allclose(reference_age, alternative_age, atol=1.0e-12, rtol=0.0):
            raise ValueError(f"Matched trajectories use unequal {age}")
    for metric in METRICS:
        paired[f"{metric}_difference"] = (
            pd.to_numeric(paired[f"{metric}_alternative"], errors="coerce")
            - pd.to_numeric(paired[f"{metric}_reference"], errors="coerce")
        )
    return paired


def bootstrap_median_difference(
    differences: np.ndarray,
    n_resamples: int,
    seed: int,
) -> dict[str, float | int | None]:
    """Return paired mean/median differences and percentile intervals."""
    if n_resamples < 100:
        raise ValueError("At least 100 bootstrap resamples are required")
    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {
            "paired_finite_count": 0,
            "observed": None,
            "bootstrap_median": None,
            "ci95_lower": None,
            "ci95_upper": None,
            "mean_observed": None,
            "mean_bootstrap_median": None,
            "mean_ci95_lower": None,
            "mean_ci95_upper": None,
            "alternative_greater_fraction": None,
            "alternative_less_fraction": None,
            "equal_fraction": None,
        }
    rng = np.random.default_rng(seed)
    sampled_median = np.empty(n_resamples, dtype=float)
    sampled_mean = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        draw = values[rng.integers(0, len(values), len(values))]
        sampled_median[index] = np.median(draw)
        sampled_mean[index] = np.mean(draw)
    return {
        "paired_finite_count": int(len(values)),
        "observed": float(np.median(values)),
        "bootstrap_median": float(np.median(sampled_median)),
        "ci95_lower": float(np.quantile(sampled_median, 0.025)),
        "ci95_upper": float(np.quantile(sampled_median, 0.975)),
        "mean_observed": float(np.mean(values)),
        "mean_bootstrap_median": float(np.median(sampled_mean)),
        "mean_ci95_lower": float(np.quantile(sampled_mean, 0.025)),
        "mean_ci95_upper": float(np.quantile(sampled_mean, 0.975)),
        "alternative_greater_fraction": float(np.mean(values > 0.0)),
        "alternative_less_fraction": float(np.mean(values < 0.0)),
        "equal_fraction": float(np.mean(values == 0.0)),
    }


def summarize_pair(
    paired: pd.DataFrame,
    metadata: dict[str, object],
    reference_label: str,
    alternative_label: str,
    n_resamples: int,
    seed: int,
) -> list[dict[str, object]]:
    """Build long-form matched-landmark summaries for one case pair."""
    rows: list[dict[str, object]] = []
    target_age = pd.to_numeric(
        paired["landmark_target_age_since_first_observation_s_reference"],
        errors="raise",
    )
    observed_age = pd.to_numeric(
        paired["landmark_observed_age_since_first_observation_s_reference"],
        errors="raise",
    )
    for metric_index, (metric, label) in enumerate(METRICS.items()):
        reference_values = pd.to_numeric(
            paired[f"{metric}_reference"], errors="coerce"
        ).to_numpy(dtype=float)
        alternative_values = pd.to_numeric(
            paired[f"{metric}_alternative"], errors="coerce"
        ).to_numpy(dtype=float)
        interval = bootstrap_median_difference(
            paired[f"{metric}_difference"].to_numpy(dtype=float),
            n_resamples,
            seed + metric_index,
        )
        rows.append(
            {
                **metadata,
                "reference_label": reference_label,
                "alternative_label": alternative_label,
                "metric": metric,
                "metric_label": label,
                "landmark_target_age_s": float(np.median(target_age)),
                "landmark_observed_age_s": float(np.median(observed_age)),
                "paired_particle_count": int(len(paired)),
                "particle_id_sets_identical": bool(
                    paired["particle_id_sets_identical"].all()
                ),
                "reference_particle_id_sha256": str(
                    paired["reference_particle_id_sha256"].iloc[0]
                ),
                "alternative_particle_id_sha256": str(
                    paired["alternative_particle_id_sha256"].iloc[0]
                ),
                "reference_median": finite_median(reference_values),
                "alternative_median": finite_median(alternative_values),
                **interval,
                "bootstrap_resamples": n_resamples,
                "bootstrap_seed": seed + metric_index,
            }
        )
    return rows


def finite_median(values: np.ndarray) -> float | None:
    """Return the median of finite values, or None when none exist."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return None if not len(finite) else float(np.median(finite))


def configure_plot_style() -> None:
    """Apply a color-first, print-readable Powder Technology figure style."""
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "lines.linewidth": 1.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def plot_summary(summary: pd.DataFrame, stem: str, out_dir: Path) -> None:
    """Plot four matched common-age mechanism differences with intervals."""
    configure_plot_style()
    panels = (
        (
            "landmark_net_axial_displacement_m",
            1000.0,
            "Axial advance median difference (mm)",
            "median",
        ),
        (
            "landmark_sampled_backtracking_fraction",
            100.0,
            "Backtracking mean difference (percentage points)",
            "mean",
        ),
        (
            "landmark_sampled_transverse_to_axial_path",
            1.0,
            "Transverse/axial path median difference",
            "median",
        ),
        (
            "landmark_sampled_bed_proximity_fraction",
            100.0,
            "Bed-proximity mean difference (percentage points)",
            "mean",
        ),
    )
    colors = ("#157A8A", "#D55E00", "#6A4C93")
    markers = ("o", "s", "^")
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.0))
    for panel_index, (metric, scale, ylabel, statistic) in enumerate(panels):
        axis = axes.flat[panel_index]
        subset = summary.loc[summary["metric"].eq(metric)].sort_values(
            ["df_over_dp", "gas_velocity_m_s"], ascending=[False, True]
        )
        x = np.arange(len(subset), dtype=float)
        prefix = "mean_" if statistic == "mean" else ""
        observed = pd.to_numeric(
            subset[f"{prefix}observed"], errors="coerce"
        ).to_numpy() * scale
        lower = pd.to_numeric(
            subset[f"{prefix}ci95_lower"], errors="coerce"
        ).to_numpy() * scale
        upper = pd.to_numeric(
            subset[f"{prefix}ci95_upper"], errors="coerce"
        ).to_numpy() * scale
        for index, position in enumerate(x):
            if not np.isfinite(observed[index]):
                continue
            axis.errorbar(
                position,
                observed[index],
                yerr=np.asarray(
                    [
                        [max(0.0, observed[index] - lower[index])],
                        [max(0.0, upper[index] - observed[index])],
                    ]
                ),
                fmt=markers[index % len(markers)],
                color=colors[index % len(colors)],
                markerfacecolor=colors[index % len(colors)],
                markeredgecolor="white",
                markeredgewidth=0.6,
                markersize=5.5,
                capsize=2.5,
            )
        axis.axhline(0.0, color="#777777", linestyle="--", linewidth=0.8)
        axis.set_ylabel(ylabel)
        axis.set_xticks(
            x,
            [
                f"{ratio:g}\n{velocity:g}"
                for ratio, velocity in zip(subset["df_over_dp"], subset["gas_velocity_m_s"])
            ],
        )
        axis.set_xlabel(r"$d_f/d_p$; $u_g$ ($\mathrm{m\,s^{-1}}$)")
        axis.text(
            0.0,
            1.02,
            f"({chr(ord('a') + panel_index)})",
            transform=axis.transAxes,
            fontweight="bold",
        )
    fig.suptitle(
        f"{summary['alternative_label'].iloc[0]} minus {summary['reference_label'].iloc[0]}",
        y=1.01,
        fontsize=9,
    )
    fig.tight_layout(w_pad=1.2, h_pad=1.1)
    base = out_dir / stem
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".eps"), format="eps")
    fig.savefig(base.with_suffix(".tiff"), dpi=500)
    fig.savefig(base.with_suffix(".png"), dpi=500)
    plt.close(fig)


def strict_json(value: object) -> object:
    """Convert NumPy and nonfinite values to strict JSON values."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): strict_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_json(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else float(value)
    return value


def main() -> int:
    """Write matched common-age particle tables, summaries, and figures."""
    args = parse_args()
    manifest = pd.read_csv(Path(args.manifest).resolve())
    for column in (
        args.reference_run_column,
        args.alternative_run_column,
        "df_over_dp",
        "gas_velocity_m_s",
        "predeclared_role",
    ):
        if column not in manifest:
            raise ValueError(f"Manifest lacks required column {column!r}")
    reference_root = Path(args.reference_analysis).resolve()
    alternative_root = Path(args.alternative_analysis).resolve()
    summary_rows: list[dict[str, object]] = []
    particle_rows: list[pd.DataFrame] = []
    for case_index, record in enumerate(manifest.to_dict(orient="records")):
        reference_run = str(record[args.reference_run_column])
        alternative_run = str(record[args.alternative_run_column])
        reference = load_landmark(
            reference_root / "cases" / reference_run / "particle_first_passage.csv"
        )
        alternative = load_landmark(
            alternative_root / "cases" / alternative_run / "particle_first_passage.csv"
        )
        paired = pair_landmarks(reference, alternative)
        metadata = {
            "df_over_dp": float(record["df_over_dp"]),
            "gas_velocity_m_s": float(record["gas_velocity_m_s"]),
            "predeclared_role": str(record["predeclared_role"]),
            "reference_run_id": reference_run,
            "alternative_run_id": alternative_run,
        }
        summary_rows.extend(
            summarize_pair(
                paired,
                metadata,
                args.reference_label,
                args.alternative_label,
                args.bootstrap_resamples,
                args.bootstrap_seed + 100 * case_index,
            )
        )
        for key, value in reversed(list(metadata.items())):
            paired.insert(0, key, value)
        particle_rows.append(paired)

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / f"{args.stem}_summary.csv", index=False)
    pd.concat(particle_rows, ignore_index=True).to_csv(
        out_dir / f"{args.stem}_particle_differences.csv", index=False
    )
    payload = {
        "comparison": f"{args.alternative_label} minus {args.reference_label}",
        "case_count": int(len(manifest)),
        "uncertainty_scope": (
            "Paired finite-particle variation within each matched case; not "
            "variation among independently prepared packed beds."
        ),
        "rows": summary.to_dict(orient="records"),
    }
    (out_dir / f"{args.stem}_summary.json").write_text(
        json.dumps(strict_json(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    plot_summary(summary, args.stem, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
